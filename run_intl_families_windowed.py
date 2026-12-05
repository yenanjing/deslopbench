#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeSlopBench 国际三大家族跨代际演进（GPT 6 代 / Claude 5 代 / Gemini 5 代 = 16 模型 × 80 题 = 1,280 篇）
分时间窗口幂等采集与离线评估管线 (`run_intl_families_windowed.py`)
====================================================================================================
核心设计契约：
1. 跨代际纵向拉长覆盖（2024.07 — 2026.11，横跨约 2.5 年）：
   - GPT 家族（6 代）：GPT-4o-mini -> GPT-5-mini -> GPT-5.6-Sol -> GPT-6.0-Sol -> GPT-6.1-Sol -> GPT-6.2-Sol
   - Claude 家族（5 代）：Claude-Haiku-4.5 -> Claude-Opus-4.7 -> Claude-Opus-4.8 -> Claude-Sonnet-5 -> Claude-Sonnet-5.5
   - Gemini 家族（5 代，Gemini 4 系列仅评 1 款代表）：
     Gemini-2.5-Flash-Lite -> Gemini-3.1-Flash-Lite -> Gemini-3.5-Flash-Lite -> Gemini-3.8-Flash -> Gemini-4-Neon
2. 通道与成本：
   - 8 款模型走 `codex` / `antigravity` 本地反代，4 款 Claude 走按量付费的 `haoai`，优先推进；
   - 其余 4 款早期锚点走 `openrouter`；此前约 $0.45 的估算仅针对这 4 款，不含 haoai 费用。
3. 协议 100% 对齐主榜：
   - 统一通过零工具 `cslop_raw_writer` 读取 `data/formal_v1/tasks_80_blind_prompts.json`；
   - 物理隔离存储于 `data/formal_v1/raw_generations/exp2_intl_families/<slug>.jsonl`；
   - 四语域分层两半场交错（Half-A 01..10 号共 40 题对称子集 -> Half-B 11..20 号补齐 80 题）。
4. 四通道独立单并发（`codex` / `antigravity` / `haoai` / `openrouter` 各 1 线程，通道内 round-robin 轮询 + 礼貌间隔），
   遇连续配额/限流错误自动熔断当前模型桶顺延下一时间窗口，带 `flock` 单实例排他锁。
5. 每窗口收尾自动调用冻结 `OfficialCSlopBenchEvaluator` (`ReaderSim v2.1`) 刷新 JSON 与 Markdown 跨代榜单。
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

BENCH = Path(__file__).resolve().parent
BLIND_PROMPTS_PATH = BENCH / "data/formal_v1/tasks_80_blind_prompts.json"
TASKS_FULL_PATH = BENCH / "data/formal_v1/tasks_80.jsonl"
OUT_RAW_DIR = BENCH / "data/formal_v1/raw_generations/exp2_intl_families"
OUT_RES_DIR = BENCH / "results/formal_v1"
LOG_PATH = OUT_RAW_DIR / "_window_runner.log"
LOCK_PATH = OUT_RAW_DIR / "_worker.lock"

ALLOWED_PROVIDERS = {"antigravity", "codex", "haoai", "openrouter", "penguin-go", "stringink"}

# (provider, model_id, slug, display_name, family, gen_order, use_thinking_low)
INTL_MODELS: List[Tuple[str, str, str, str, str, int, bool]] = [
    # ── OpenAI GPT 家族（纵向 6 代：2024.07 -> 2026.11）──
    ("openrouter", "openai/gpt-4o-mini", "gpt_4o_mini", "GPT-4o-mini (2024.07)", "GPT", 1, False),
    ("openrouter", "openai/gpt-5-mini", "gpt_5_0_mini", "GPT-5-mini (2025.08)", "GPT", 2, True),
    ("codex", "gpt-5.6-sol", "gpt_5_6_sol", "GPT-5.6-Sol", "GPT", 3, True),
    ("codex", "gpt-6-sol", "gpt_6_0_sol", "GPT-6.0-Sol", "GPT", 4, True),
    ("codex", "gpt-6.1-sol", "gpt_6_1_sol", "GPT-6.1-Sol", "GPT", 5, True),
    ("codex", "gpt-6.2-sol", "gpt_6_2_sol", "GPT-6.2-Sol", "GPT", 6, True),
    # ── Anthropic Claude 家族（纵向 5 代：4.5 -> 5.5）──
    ("haoai", "claude-haiku-4.5", "claude_haiku_4_5", "Claude-Haiku-4.5", "Claude", 1, False),
    ("haoai", "claude-opus-4.7", "claude_opus_4_7", "Claude-Opus-4.7", "Claude", 2, True),
    ("haoai", "claude-opus-4.8", "claude_opus_4_8", "Claude-Opus-4.8", "Claude", 3, True),
    ("haoai", "claude-sonnet-5", "claude_sonnet_5_0", "Claude-Sonnet-5.0", "Claude", 4, True),
    ("antigravity", "claude-sonnet-5-5", "claude_sonnet_5_5", "Claude-Sonnet-5.5", "Claude", 5, True),
    # ── Google Gemini 家族（纵向 5 代：2.5 -> 4.0，Gemini 4 仅评 1 款）──
    ("openrouter", "google/gemini-2.5-flash-lite", "gemini_2_5_flash_lite", "Gemini-2.5-Flash-Lite", "Gemini", 1, False),
    ("openrouter", "google/gemini-3.1-flash-lite", "gemini_3_1_flash_lite", "Gemini-3.1-Flash-Lite", "Gemini", 2, False),
    ("penguin-go", "gemini-3.5-flash-lite", "gemini_3_5_flash_lite", "Gemini-3.5-Flash-Lite", "Gemini", 3, True),
    ("penguin-go", "gemini-3.8-flash", "gemini_3_8_flash", "Gemini-3.8-Flash", "Gemini", 4, False),
    ("penguin-go", "gemini-4-hydrogen", "gemini_4_hydrogen", "Gemini-4-Hydrogen", "Gemini", 5, True),
]

# 各时间窗口累计目标上限：
# - haoai 与 openrouter 通道优先提速跑完（w1 -> 20/40 篇，w2 直接放开至 80 篇满额优先完成，w3/w4 兜底）；
# - antigravity / codex 本地反代受 5 小时滚动配额约束，每窗稳步推进 +20 篇/模型（w2 达 40 题对称子集，w4 达 80 篇收官）。
def _build_window_targets() -> Dict[str, Dict[str, int]]:
    presets: Dict[str, Dict[str, int]] = {"w1": {}, "w2": {}, "w3": {}, "w4": {}, "all": {}}
    for prov, _, slug, _, _, _, _ in INTL_MODELS:
        presets["all"][slug] = 80
        if prov == "openrouter":
            presets["w1"][slug] = 40
            presets["w2"][slug] = 80
            presets["w3"][slug] = 80
            presets["w4"][slug] = 80
        elif prov == "haoai":
            presets["w1"][slug] = 30
            presets["w2"][slug] = 80
            presets["w3"][slug] = 80
            presets["w4"][slug] = 80
        else:
            presets["w1"][slug] = 20
            presets["w2"][slug] = 40
            presets["w3"][slug] = 60
            presets["w4"][slug] = 80
    return presets


WINDOW_CUMULATIVE_TARGETS = _build_window_targets()

QUOTA_ERR_PATTERNS = (
    "429",
    "rate limit",
    "rate_limit",
    "quota",
    "resource_exhausted",
    "exhausted",
    "too many requests",
    "usage limit",
    "capacity",
    "overloaded",
    "insufficient",
)

FILE_LOCKS: Dict[str, threading.Lock] = {}
GLOBAL_LOCK = threading.Lock()


def log_msg(msg: str) -> None:
    OUT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with GLOBAL_LOCK:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


def get_file_lock(path_str: str) -> threading.Lock:
    with GLOBAL_LOCK:
        if path_str not in FILE_LOCKS:
            FILE_LOCKS[path_str] = threading.Lock()
        return FILE_LOCKS[path_str]


def append_jsonl_safe(out_path: Path, record: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lk = get_file_lock(str(out_path))
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lk:
        with out_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def load_completed_ids(out_path: Path, min_chars: int = 300) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not out_path.exists():
        return done
    for ln in out_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            tid = obj.get("task_id")
            raw_out = str(obj.get("raw_output", "")).strip()
            if tid and not obj.get("error") and len(raw_out) >= min_chars:
                done[tid] = obj
        except Exception:
            continue
    return done


def build_stratified_task_order(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_g_idx: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for t in tasks:
        tid = t["task_id"]
        idx = int(tid.split("-")[-1])
        by_g_idx[(int(t["genre_id"]), idx)] = t

    ordered: List[Dict[str, Any]] = []
    for idx in range(1, 11):
        for g in (0, 1, 2, 3):
            if (g, idx) in by_g_idx:
                ordered.append(by_g_idx[(g, idx)])
    for idx in range(11, 21):
        for g in (0, 1, 2, 3):
            if (g, idx) in by_g_idx:
                ordered.append(by_g_idx[(g, idx)])
    return ordered


def is_quota_error(err_text: str) -> bool:
    low = err_text.lower()
    return any(pat in low for pat in QUOTA_ERR_PATTERNS)


def call_pure_writer(
    provider: str,
    model_id: str,
    prompt: str,
    title_tag: str,
    use_thinking_low: bool = True,
    timeout_sec: int = 240,
    max_retries: int = 2,
) -> Tuple[str, float, str]:
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"Unexpected provider: {provider}")

    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.monotonic()
        # 若第一次带 --thinking low 返回空文本，第二次重试自动去掉 --thinking 兼容非推理模型
        pass_thinking = use_thinking_low and (attempt == 1 or "len=0" not in last_err)
        cmd = [
            "penguin",
            "run",
            "--agent-id",
            "cslop_raw_writer",
            "--provider",
            provider,
            "--model-id",
            model_id,
        ]
        if pass_thinking:
            cmd += ["--thinking", "low"]
        cmd += ["--title", title_tag[:48], "-m", prompt, "--json"]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            dt = round(time.monotonic() - t0, 3)
            if proc.returncode == 0 and proc.stdout.strip():
                j = json.loads(proc.stdout)
                txt = str(j.get("text", "")).strip()
                sid = str(j.get("sessionId", ""))
                if j.get("status") == "completed" and len(txt) >= 2:
                    return txt, dt, sid
                # 若文本为空，抓一下该 session 尾部看是否上游报了 429/quota
                tail_err = ""
                if sid:
                    lp = subprocess.run(
                        ["penguin", "session", "log", sid, "--tail", "5"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    tail_err = (lp.stdout or lp.stderr or "").strip()[-220:]
                last_err = f"status={j.get('status')}, len={len(txt)}, log={tail_err}"
            else:
                last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:320]
        except subprocess.TimeoutExpired:
            last_err = f"timeout_{timeout_sec}s"
        except Exception as e:
            last_err = f"exc:{e}"

        if attempt < max_retries:
            wait_s = 10.0 * attempt if is_quota_error(last_err) else 4.0 * attempt
            time.sleep(wait_s)

    raise RuntimeError(f"model={model_id} failed after {max_retries} attempts: {last_err}")


def run_provider_channel(
    channel_name: str,
    model_queues: List[Tuple[Tuple[str, str, str, str, str, int, bool], List[Dict[str, Any]]]],
    sleep_between_sec: float = 6.0,
) -> Dict[str, Any]:
    stats = {"channel": channel_name, "ok": 0, "fail": 0, "tripped_models": []}
    active: List[Dict[str, Any]] = []
    for meta, todo_tasks in model_queues:
        if todo_tasks:
            active.append({
                "meta": meta,
                "tasks": list(todo_tasks),
                "pos": 0,
                "consec_fails": 0,
            })

    if not active:
        log_msg(f"[{channel_name}] No pending tasks in this window.")
        return stats

    total_planned = sum(len(x["tasks"]) for x in active)
    log_msg(
        f"[{channel_name}] Channel start: {len(active)} models, {total_planned} tasks queued "
        f"(workers=1, polite_sleep={sleep_between_sec}s)"
    )

    first_req = True
    while active:
        next_active = []
        for bucket in active:
            meta = bucket["meta"]
            prov, mid, slug, disp, fam, _, use_th = meta
            pos = bucket["pos"]
            tasks_list = bucket["tasks"]
            if pos >= len(tasks_list):
                continue

            if not first_req:
                time.sleep(sleep_between_sec)
            first_req = False

            task = tasks_list[pos]
            bucket["pos"] = pos + 1
            tid = task["task_id"]
            prompt = task["blind_prompt"]
            out_p = OUT_RAW_DIR / f"{slug}.jsonl"

            if tid in load_completed_ids(out_p, min_chars=300):
                if bucket["pos"] < len(tasks_list):
                    next_active.append(bucket)
                continue

            p_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            try:
                raw_txt, dt, sid = call_pure_writer(
                    prov,
                    mid,
                    prompt,
                    title_tag=f"intl-{slug}-{tid}",
                    use_thinking_low=use_th,
                    timeout_sec=240,
                    max_retries=2,
                )
                if len(raw_txt) < 300:
                    raw_txt, dt2, sid = call_pure_writer(
                        prov,
                        mid,
                        prompt + f"\n\n（请直接输出完整连贯的中文正文段落，总字数不少于 {task['target_min_chars']} 字。）",
                        title_tag=f"intlr-{slug}-{tid}",
                        use_thinking_low=use_th,
                        timeout_sec=240,
                        max_retries=2,
                    )
                    dt = round(dt + dt2, 3)

                if len(raw_txt) < 300:
                    raise RuntimeError(f"Output still too short ({len(raw_txt)} chars)")

                rec = {
                    "experiment": "exp2_intl_crossgen_16models_80tasks",
                    "task_id": tid,
                    "genre_id": task["genre_id"],
                    "genre_code": task["genre_code"],
                    "provider": prov,
                    "model_id": mid,
                    "model_slug": slug,
                    "display_name": disp,
                    "family": fam,
                    "prompt_sha256": p_sha,
                    "raw_output": raw_txt,
                    "raw_output_sha256": hashlib.sha256(raw_txt.encode("utf-8")).hexdigest(),
                    "char_len": len(raw_txt),
                    "latency_sec": dt,
                    "penguin_session_id": sid,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                append_jsonl_safe(out_p, rec)
                bucket["consec_fails"] = 0
                stats["ok"] += 1
                done_now = len(load_completed_ids(out_p, min_chars=300))
                log_msg(
                    f"[{channel_name}] OK {slug} | {tid} | len={len(raw_txt)} | {dt:.1f}s | model_progress={done_now}/80"
                )
            except Exception as e:
                err_s = str(e)
                stats["fail"] += 1
                bucket["consec_fails"] += 1
                append_jsonl_safe(
                    OUT_RAW_DIR / "_errors.jsonl",
                    {
                        "experiment": "exp2_intl_crossgen_16models_80tasks",
                        "task_id": tid,
                        "provider": prov,
                        "model_id": mid,
                        "model_slug": slug,
                        "error": err_s,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
                log_msg(f"[{channel_name}] FAIL {slug} | {tid} | {err_s[:220]}")
                # 若连续 2 次触发配额错误，或连续 3 次任意错误，熔断该模型本窗口剩余任务顺延下一窗口
                if (is_quota_error(err_s) and bucket["consec_fails"] >= 2) or bucket["consec_fails"] >= 3:
                    stats["tripped_models"].append(slug)
                    log_msg(
                        f"[{channel_name}] CIRCUIT OPEN on {slug} (consec_fails={bucket['consec_fails']}); "
                        f"deferring remaining tasks to next window."
                    )
                    continue

            if bucket["pos"] < len(tasks_list):
                next_active.append(bucket)
        active = next_active

    log_msg(
        f"[{channel_name}] Channel finished: ok={stats['ok']}, fail={stats['fail']}, tripped={stats['tripped_models']}"
    )
    return stats


def evaluate_intl_families() -> Dict[str, Any]:
    sys.path.insert(0, str(BENCH / "evaluators"))
    from readersim_v21_official import (  # noqa: E402
        OfficialCSlopBenchEvaluator,
        SENSOR_NAMES_14D,
        evaluate_factual_anchors,
    )

    tasks_list = [json.loads(x) for x in TASKS_FULL_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    tasks = {t["task_id"]: t for t in tasks_list}
    ordered_tids = sorted(tasks.keys())
    half40_tids = sorted([tid for tid in ordered_tids if int(tid.split("-")[-1]) <= 10])

    any_docs = any(
        len(load_completed_ids(OUT_RAW_DIR / f"{slug}.jsonl", min_chars=300)) > 0
        for _, _, slug, _, _, _, _ in INTL_MODELS
    )
    if not any_docs:
        log_msg("[Eval] No completed documents yet; skipping ReaderSim load.")
        return {"models": [], "updated_utc": datetime.now(timezone.utc).isoformat()}

    log_msg("[Eval] Loading frozen OfficialCSlopBenchEvaluator (ReaderSim v2.1)...")
    ev = OfficialCSlopBenchEvaluator(cache_path=OUT_RES_DIR / "official_intl_qwen_chunk_cache.pt")

    human_texts = [tasks[tid]["human_reference"] for tid in ordered_tids]
    human_ancs = [tasks[tid]["factual_anchors"] for tid in ordered_tids]
    human_sc = ev.score_batch(human_texts, human_ancs, gid=None)
    human_by_tid = dict(zip(ordered_tids, human_sc))

    rows_summary: List[Dict[str, Any]] = []
    for prov, mid, slug, disp, fam, gen_ord, _ in INTL_MODELS:
        recs_map = load_completed_ids(OUT_RAW_DIR / f"{slug}.jsonl", min_chars=300)
        valid_tids = [tid for tid in ordered_tids if tid in recs_map]
        if not valid_tids:
            rows_summary.append({
                "model_slug": slug,
                "provider": prov,
                "model_id": mid,
                "display_name": disp,
                "family": fam,
                "gen_order": gen_ord,
                "count": 0,
                "status": "pending",
            })
            continue

        texts = [recs_map[tid]["raw_output"] for tid in valid_tids]
        ancs = [tasks[tid]["factual_anchors"] for tid in valid_tids]
        sc_list = ev.score_batch(texts, ancs, gid=None)

        wins, ties = 0, 0
        per_item: List[Dict[str, Any]] = []
        for tid, sc in zip(valid_tids, sc_list):
            t_obj = tasks[tid]
            f_audit = evaluate_factual_anchors(
                recs_map[tid]["raw_output"],
                t_obj["factual_anchors"],
                target_min_chars=t_obj["target_min_chars"],
                target_max_chars=t_obj["target_max_chars"],
            )
            dsb_sc = round(f_audit["gate_mult"] * sc["readability_100"], 2)
            delta = sc["readersim_raw"] - human_by_tid[tid]["readersim_raw"]
            if delta >= 0.15:
                wins += 1
            elif abs(delta) < 0.15:
                ties += 1
            per_item.append({
                "task_id": tid,
                "genre_id": t_obj["genre_id"],
                "dsb_score": dsb_sc,
                "readability_100": sc["readability_100"],
                "readersim_raw": sc["readersim_raw"],
                "opening_win0": sc["opening_win0"],
                "fact_retention": f_audit["anchor_retention"],
                "passed_85": f_audit["passed_85_redline"],
                "clean_len": f_audit["clean_char_len"],
                "sensors_14d": sc["sensors_14d"],
            })

        n = len(per_item)
        by_g: Dict[str, Any] = {}
        for g in (0, 1, 2, 3):
            sub = [x for x in per_item if x["genre_id"] == g]
            by_g[f"G{g}"] = {
                "count": len(sub),
                "dsb_score": round(float(np.mean([x["dsb_score"] for x in sub])), 2) if sub else None,
                "readability_100": round(float(np.mean([x["readability_100"] for x in sub])), 2) if sub else None,
                "fact_retention_pct": round(100.0 * float(np.mean([x["fact_retention"] for x in sub])), 1) if sub else None,
            }

        half40_items = [x for x in per_item if x["task_id"] in set(half40_tids)]
        half40_dsb = round(float(np.mean([x["dsb_score"] for x in half40_items])), 2) if len(half40_items) == 40 else None

        entry = {
            "model_slug": slug,
            "provider": prov,
            "model_id": mid,
            "display_name": disp,
            "family": fam,
            "gen_order": gen_ord,
            "count": n,
            "status": "complete_80" if n == 80 else f"partial_{n}_of_80",
            "dsb_score": round(float(np.mean([x["dsb_score"] for x in per_item])), 2),
            "half40_symmetric_dsb": half40_dsb,
            "readability_100": round(float(np.mean([x["readability_100"] for x in per_item])), 2),
            "readersim_raw": round(float(np.mean([x["readersim_raw"] for x in per_item])), 4),
            "fact_retention_pct": round(100.0 * float(np.mean([x["fact_retention"] for x in per_item])), 1),
            "fact_pass_85_pct": round(100.0 * sum(1 for x in per_item if x["passed_85"]) / n, 1),
            "non_loss_vs_human_pct": round(100.0 * (wins + ties) / n, 1),
            "win_vs_human_pct": round(100.0 * wins / n, 1),
            "opening_win0": round(float(np.mean([x["opening_win0"] for x in per_item])), 4),
            "mean_chars": round(float(np.mean([x["clean_len"] for x in per_item])), 0),
            "by_genre": by_g,
            "sensors_14d_mean": {
                sn: round(float(np.mean([x["sensors_14d"][sn] for x in per_item])), 4)
                for sn in SENSOR_NAMES_14D
            },
        }
        rows_summary.append(entry)
        log_msg(
            f"[Eval] {fam:6s} Gen{gen_ord} | {disp:22s} | n={n:2d}/80 | DSB={entry['dsb_score']:5.2f} "
            f"(Half40={str(half40_dsb):>5s}) | Read={entry['readability_100']:5.2f} | "
            f"Fact={entry['fact_retention_pct']:5.1f}% | NonLoss={entry['non_loss_vs_human_pct']:4.1f}%"
        )

    # ── 自动防兑水网关真实性审计 (Gateway Authenticity Audit for `haoai` Claude models) ──
    haoai_rows = [r for r in rows_summary if r.get("provider") == "haoai" and r.get("count", 0) >= 1]
    ag_claude = next((r for r in rows_summary if r.get("model_slug") == "claude_sonnet_5_5" and r.get("count", 0) >= 1), None)
    auth_audit: Dict[str, Any] = {
        "scope": "输出层异常筛查，不验证上游模型身份。跨型号传感器距离未按共同题目配平；不用于判定降级。",
        "checked_models": [], "pairwise_5gram_jaccard": {},
    }

    def _ng5_set(txt: str) -> set[str]:
        s = "".join(txt.split())
        return {s[i : i + 5] for i in range(max(0, len(s) - 4))}

    loaded_haoai_docs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for hr in haoai_rows:
        sl = hr["model_slug"]
        rmap = load_completed_ids(OUT_RAW_DIR / f"{sl}.jsonl", min_chars=300)
        loaded_haoai_docs[sl] = rmap
        lats = [float(v.get("latency_sec", 0.0)) for v in rmap.values()]
        s_vec = np.array([hr["sensors_14d_mean"][sn] for sn in SENSOR_NAMES_14D], dtype=np.float64)
        dist_to_ag_claude = None
        if ag_claude is not None:
            ag_vec = np.array([ag_claude["sensors_14d_mean"][sn] for sn in SENSOR_NAMES_14D], dtype=np.float64)
            dist_to_ag_claude = round(float(np.linalg.norm(s_vec - ag_vec)), 4)
        auth_audit["checked_models"].append({
            "model_slug": sl,
            "display_name": hr["display_name"],
            "n_docs": hr["count"],
            "mean_chars": hr["mean_chars"],
            "median_latency_sec": round(float(np.median(lats)), 2) if lats else None,
            "sensor_l2_to_antigravity_claude55": dist_to_ag_claude,
            "bpc": hr["sensors_14d_mean"]["bpc"],
            "prose_glue_u": hr["sensors_14d_mean"]["prose_glue_u"],
            "sent_rhythm_cv": hr["sensors_14d_mean"]["sent_rhythm_cv"],
        })

    h_slugs = sorted(loaded_haoai_docs.keys())
    for i in range(len(h_slugs)):
        for j in range(i + 1, len(h_slugs)):
            s1, s2 = h_slugs[i], h_slugs[j]
            common_tids = sorted(set(loaded_haoai_docs[s1].keys()) & set(loaded_haoai_docs[s2].keys()))
            if common_tids:
                jacs = []
                for tid in common_tids:
                    a = _ng5_set(loaded_haoai_docs[s1][tid]["raw_output"])
                    b = _ng5_set(loaded_haoai_docs[s2][tid]["raw_output"])
                    jacs.append(len(a & b) / max(1, len(a | b)))
                auth_audit["pairwise_5gram_jaccard"][f"{s1}__vs__{s2}"] = {
                    "shared_tasks": len(common_tids),
                    "mean_5gram_jaccard": round(float(np.mean(jacs)), 4),
                    "max_5gram_jaccard": round(float(np.max(jacs)), 4),
                }

    out_json = {
        "benchmark": "DeSlopBench Formal v1.0 — Cross-Generational International Families (GPT 6-Gen / Claude 5-Gen / Gemini 5-Gen)",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "total_completed_docs": sum(r.get("count", 0) for r in rows_summary),
        "total_target_docs": 80 * len(INTL_MODELS),
        "models": rows_summary,
        "haoai_gateway_authenticity_audit": auth_audit,
    }
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_RES_DIR / "exp2_intl_families_summary.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# DeSlopBench 国际三大家族跨代际演进评测进度与结果表（16 模型 × 80 题 = 1,280 篇）",
        "",
        f"- 更新时间（UTC）：`{out_json['updated_utc']}`",
        f"- 总完成进度：**{out_json['total_completed_docs']} / {out_json['total_target_docs']} 篇**（GPT 纵向 6 代 + Claude 纵向 5 代 + Gemini 纵向 5 代；Gemini 4 系列仅评 1 款代表）",
        "",
        "| 家族与代际 | 模型版本 | 通道 | 已完成篇数 | **DSB 总分** ↑ | 40 题对称子集 DSB | 可读分（Read100）↑ | 事实保留率（%）↑ | G0 科普 | G1 公文 | G2 评论 | G3 随笔 | 首屏效用 ↑ | 对真人不败率（%）↑ |",
        "|:---:|:---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows_summary:
        fam_gen = f"{r['family']} Gen {r['gen_order']}"
        if r["count"] == 0:
            md_lines.append(
                f"| {fam_gen} | {r['display_name']} | `{r['provider']}` | 0/80 | — | — | — | — | — | — | — | — | — | — |"
            )
        else:
            bg = r["by_genre"]
            g_str = [
                f"{bg[f'G{g}']['dsb_score']:.2f}" if bg[f"G{g}"]["dsb_score"] is not None else "—"
                for g in (0, 1, 2, 3)
            ]
            h40 = f"{r['half40_symmetric_dsb']:.2f}" if r["half40_symmetric_dsb"] is not None else "—"
            md_lines.append(
                f"| {fam_gen} | {r['display_name']} | `{r['provider']}` | {r['count']}/80 | **{r['dsb_score']:.2f}** | {h40} | "
                f"{r['readability_100']:.2f} | {r['fact_retention_pct']:.1f} | "
                f"{g_str[0]} | {g_str[1]} | {g_str[2]} | {g_str[3]} | "
                f"{r['opening_win0']:+.3f} | {r['non_loss_vs_human_pct']:.1f} |"
            )
    (OUT_RES_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (OUT_RES_DIR / "tables/table_intl_families_progress.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--window",
        choices=["w1", "w2", "w3", "w4", "all"],
        default="w1",
        help="Execution window quota preset",
    )
    ap.add_argument("--sleep-sec", type=float, default=6.0, help="Polite sleep seconds per local-proxy channel")
    ap.add_argument("--eval-only", action="store_true", help="Only run ReaderSim v2.1 evaluation on existing JSONLs")
    ap.add_argument("--max-per-model", type=int, default=0, help="Optional cap for smoke testing (0 = use window target)")
    args = ap.parse_args()

    OUT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        evaluate_intl_families()
        return

    lock_fh = LOCK_PATH.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log_msg(f"[Skip] Another run_intl_families_windowed.py instance holds {LOCK_PATH}; exiting cleanly.")
        return

    lock_fh.write(f"window={args.window} started={datetime.now().isoformat()}\n")
    lock_fh.flush()

    raw_tasks = json.loads(BLIND_PROMPTS_PATH.read_text(encoding="utf-8"))
    ordered_tasks = build_stratified_task_order(raw_tasks)
    targets = WINDOW_CUMULATIVE_TARGETS[args.window]

    queues_by_prov: Dict[str, List[Tuple[Tuple[str, str, str, str, str, int, bool], List[Dict[str, Any]]]]] = {
        "codex": [],
        "antigravity": [],
        "haoai": [],
        "openrouter": [],
    }

    log_msg(f"========== Window [{args.window}] Planning (16 Cross-Gen Models) ==========")
    for meta in INTL_MODELS:
        prov, mid, slug, disp, fam, gen_ord, _ = meta
        if prov == "antigravity":  # 暂停新采集；保留模型清单和既有样本，供离线复评。
            log_msg(f"  [Paused] {prov}/{mid}: queued_now=0")
            continue
        done_map = load_completed_ids(OUT_RAW_DIR / f"{slug}.jsonl", min_chars=300)
        cum_target = targets.get(slug, 0)
        if args.max_per_model > 0:
            cum_target = min(cum_target, len(done_map) + args.max_per_model)

        need_cnt = max(0, cum_target - len(done_map))
        todo = [t for t in ordered_tasks if t["task_id"] not in done_map][:need_cnt]
        log_msg(
            f"  {fam:6s} Gen{gen_ord} | {disp:22s} ({prov}/{mid}): on_disk={len(done_map):2d}/80 | "
            f"win_target={cum_target:2d} | queued_now={len(todo):2d}"
        )
        queues_by_prov[prov].append((meta, todo))

    # 四通道独立线程并行，通道内串行礼貌轮询（haoai 提速优先跑完）
    sleep_by_prov = {
        "codex": args.sleep_sec,
        "antigravity": args.sleep_sec + 0.5,
        "haoai": 2.0,
        "openrouter": 2.0,
    }
    results_holder: Dict[str, Any] = {}
    threads: List[threading.Thread] = []
    for ch_name in ("codex", "antigravity", "haoai", "openrouter"):
        q = queues_by_prov[ch_name]

        def _runner(cn: str = ch_name, cq=q, slp: float = sleep_by_prov[ch_name]) -> None:
            results_holder[cn] = run_provider_channel(cn, cq, sleep_between_sec=slp)

        th = threading.Thread(target=_runner, daemon=False)
        threads.append(th)
        th.start()

    for th in threads:
        th.join()

    log_msg(f"========== Window [{args.window}] Generation Done: {results_holder} ==========")
    evaluate_intl_families()
    log_msg(f"========== Window [{args.window}] All Complete ==========")


if __name__ == "__main__":
    main()
