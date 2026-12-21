#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeSlopBench Exp 4 跨底座验证：在第二强底座 GLM-5.3-Flash (`s1 = 60.64`) 上
对 6 款最具代表性的高星开源去 AI 味 Skill (40 题对称子集 = 240 篇) 进行同协议实测。
复用 run_opensource_skills_benchmark.py 的全部 Prompt 构造、脚本诊断与清洗逻辑，100% 同构。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

import run_opensource_skills_benchmark as EXP4  # noqa: E402

SECOND_PROVIDER = "openrouter"
SECOND_MODEL_ID = "z-ai/glm-5.3-flash"
SECOND_MODEL_SLUG = "glm_5_3_flash"

TARGET_SKILL_SLUGS = [
    "os09_mrgediao_shuorenhua",     # 开源 #1 (中文原生，唯一超过 s1)
    "os02_op7418_humanizer_zh",     # 开源 #2 (中文最高星 ★24,774)
    "os05_lieflat_less_ai_tone",    # 开源 #3 (中文 + detect.py ★10,445)
    "os07_khazix_human_writing",    # 典型强风格代偿样本 (+ check_prose.py ★4,941)
    "os01_blader_humanizer",        # 全球最高星英文原版 ★79,269
    "os03_hardikpandya_stop_slop",  # 英文强删减垫底代表 ★19,563
]


def call_writer_model(
    provider: str,
    model_id: str,
    prompt: str,
    title_tag: str,
    timeout_sec: int = 210,
    max_retries: int = 3,
) -> Tuple[str, float, str]:
    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [
                    "penguin",
                    "run",
                    "--agent-id",
                    "cslop_raw_writer",
                    "--provider",
                    provider,
                    "--model-id",
                    model_id,
                    "--thinking",
                    "low",
                    "--title",
                    title_tag[:48],
                    "-m",
                    prompt,
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            dt = round(time.monotonic() - t0, 3)
            if proc.returncode == 0 and proc.stdout.strip():
                j = json.loads(proc.stdout)
                txt = EXP4.clean_rewritten_prose(str(j.get("text", "")))
                sid = str(j.get("sessionId", ""))
                if j.get("status") == "completed" and len(txt) >= 220:
                    return txt, dt, sid
                last_err = f"status={j.get('status')}, len={len(txt)}"
            else:
                last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:260]
        except subprocess.TimeoutExpired:
            last_err = f"timeout_{timeout_sec}s"
        except Exception as e:
            last_err = f"exc:{e}"
        if attempt < max_retries:
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed after {max_retries} attempts: {last_err}")


def run_generations(workers: int = 20) -> None:
    all_tasks = json.loads(EXP4.BLIND_PROMPTS_PATH.read_text(encoding="utf-8"))
    subset_tasks = [t for t in all_tasks if int(t["task_id"].split("-")[-1]) <= 10]
    assert len(subset_tasks) == 40

    van_path = EXP4.RAW_ROOT / "exp3_humanize" / f"{SECOND_MODEL_SLUG}__s1_vanilla.jsonl"
    van_map = EXP4.load_completed_ids(van_path, min_chars=260)
    assert len(van_map) == 40, f"Expected 40 vanilla drafts for {SECOND_MODEL_SLUG}, got {len(van_map)}"

    skills_by_slug = {s["slug"]: s for s in EXP4.OPENSOURCE_SKILLS}
    selected_skills = [skills_by_slug[s] for s in TARGET_SKILL_SLUGS]

    EXP4.EXP4_RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sk in selected_skills:
        out_p = EXP4.EXP4_RAW_DIR / f"{SECOND_MODEL_SLUG}__{sk['slug']}.jsonl"
        done_map = EXP4.load_completed_ids(out_p, min_chars=220)
        for t in subset_tasks:
            tid = t["task_id"]
            if tid not in done_map:
                jobs.append((sk, t, van_map[tid]["raw_output"], out_p))

    total_target = len(selected_skills) * len(subset_tasks)
    already_done = total_target - len(jobs)
    print(
        f"[Exp4 Second Backbone: {SECOND_MODEL_SLUG}] Target={total_target} (6 skills × 40 tasks) | "
        f"AlreadyOnDisk={already_done} | Remaining={len(jobs)} | Workers={workers}",
        flush=True,
    )
    if not jobs:
        return

    jobs.sort(key=lambda x: (x[1]["task_id"], x[0]["slug"]))
    completed_cnt = 0
    failed_cnt = 0
    t_start = time.monotonic()

    def _worker(job):
        sk, task, van_draft, out_p = job
        tid = task["task_id"]
        slug = sk["slug"]
        prompt, _ = EXP4.build_skill_rewrite_prompt(sk, task, van_draft)
        p_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        try:
            raw_txt, dt, sid, tc_cnt, tc_names = EXP4.call_dsh_skill_agent(
                prompt,
                provider=SECOND_PROVIDER,
                model_id=SECOND_MODEL_ID,
                title_tag=f"dshg-{sk['skill_name'][:14]}-{tid}",
                timeout_sec=240,
                max_retries=3,
            )
            rec = {
                "experiment": "exp4_opensource_skills_dsh_glm53_40tasks",
                "harness": "deepseek-harness",
                "harness_version": EXP4.DSH_VERSION,
                "harness_commit": EXP4.DSH_COMMIT,
                "agent_id": EXP4.DSH_AGENT_ID,
                "skill_name": sk["skill_name"],
                "task_id": tid,
                "genre_id": task["genre_id"],
                "genre_code": task["genre_code"],
                "provider": SECOND_PROVIDER,
                "model_id": SECOND_MODEL_ID,
                "model_slug": SECOND_MODEL_SLUG,
                "strategy": slug,
                "repo": sk["repo"],
                "stars": sk["stars"],
                "prompt_sha256": p_sha,
                "tool_calls_count": tc_cnt,
                "tool_calls": tc_names,
                "raw_output": raw_txt,
                "raw_output_sha256": hashlib.sha256(raw_txt.encode("utf-8")).hexdigest(),
                "char_len": len(raw_txt),
                "latency_sec": dt,
                "dsh_session_id": sid,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            EXP4.append_jsonl_safe(out_p, rec)
            return True, slug, tid, len(raw_txt), dt, tc_cnt
        except Exception as e:
            print(f"[ERR] {slug} {tid}: {e}", flush=True)
            return False, slug, tid, 0, 0.0, 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            ok, slug, tid, clen, dt, tc_cnt = fut.result()
            if ok:
                completed_cnt += 1
            else:
                failed_cnt += 1
            if (completed_cnt + failed_cnt) % 10 == 0 or (completed_cnt + failed_cnt) == len(jobs):
                elapsed = max(1e-3, time.monotonic() - t_start)
                rate = completed_cnt / (elapsed / 60.0)
                print(
                    f"[Exp4-GLM53 DSH Progress] {already_done + completed_cnt}/{total_target} "
                    f"(+{completed_cnt} new, {failed_cnt} err) | "
                    f"Speed={rate:.1f} docs/min | Last={slug}:{tid} ({clen} chars, {dt:.1f}s, {tc_cnt} tools)",
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    run_generations(workers=args.workers)
