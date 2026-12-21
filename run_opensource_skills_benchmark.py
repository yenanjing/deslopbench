#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeSlopBench Exp 4: 14 款高星开源去 AI 味 Skill (Stars >= 1,000) 同底座对称实测
================================================================================
- 固定底座模型：`DeepSeek-V4.1-Flash` (`openrouter` / `deepseek/deepseek-v4.1-flash-1017`)
- 对称盲测集：Exp 3 标准 40 道四语域对称考卷（G0 科普 / G1 公文 / G2 评论 / G3 随笔 各 10 题）
- 输入原稿：统一使用 `DeepSeek-V4.1-Flash` 在 Exp 3 的 `s1_vanilla` 直出原稿作为待改写初稿
- 参评开源 Skill（全部 GitHub Stars >= 1,000，共 14 款）：
  1. `blader/humanizer` (★ 79,269)
  2. `op7418/Humanizer-zh` (★ 24,774)
  3. `hardikpandya/stop-slop` (★ 19,563)
  4. `petergyang/no-ai-slop` (★ 14,158)
  5. `larashero3-dotcom/lieflat-less-ai-tone` (★ 10,445，含内置 `scripts/detect.py` 实测报告注入)
  6. `conorbronsdon/avoid-ai-writing` (★ 6,657)
  7. `KKKKhazix/human-writing` (★ 4,941，含内置 `scripts/check_prose.py` 实测诊断注入)
  8. `Nanako0129/sepia` (★ 4,079)
  9. `MrGeDiao/shuorenhua` (★ 3,039)
  10. `hexiecs/talk-normal` (★ 1,900)
  11. `hylarucoder/ai-flavor-remover` (★ 1,223)
  12. `orange2ai/renwei-writing` (★ 1,142)
  13. `LifelongLazyLearner/qu-ai-wei` (★ 1,067)
  14. `OUBIGFA/De-AI-Prompt-Enhancer-Writer-Booster-SKILL` (★ 1,041)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

BENCH = Path(__file__).resolve().parent
SKILLS_ROOT = Path(os.environ.get("DESLOP_OS_SKILLS_DIR", str(BENCH / "opensource_skills")))
RAW_ROOT = BENCH / "data/formal_v1/raw_generations"
EXP4_RAW_DIR = RAW_ROOT / "exp4_opensource_skills"
TASKS_80_PATH = BENCH / "data/formal_v1/tasks_80.jsonl"
BLIND_PROMPTS_PATH = BENCH / "data/formal_v1/tasks_80_blind_prompts.json"

PROVIDER = "openrouter"
MODEL_ID = "deepseek/deepseek-v4.1-flash-1017"
MODEL_SLUG = "deepseek_v4_1_flash"

OPENSOURCE_SKILLS: List[Dict[str, Any]] = [
    {
        "slug": "os01_blader_humanizer",
        "skill_name": "humanizer",
        "repo": "blader/humanizer",
        "display_name": "blader/humanizer",
        "stars": 79269,
        "lang_scope": "Global EN (Top-1)",
        "paradigm": "Wikipedia 24 类 AI 痕迹清单",
        "files": [SKILLS_ROOT / "blader_humanizer/SKILL.md"],
        "pre_script": None,
    },
    {
        "slug": "os02_op7418_humanizer_zh",
        "skill_name": "humanizer-zh",
        "repo": "op7418/Humanizer-zh",
        "display_name": "op7418/Humanizer-zh (归藏)",
        "stars": 24774,
        "lang_scope": "中文原生 (Top-1)",
        "paradigm": "三级优先级 + 中文模板清理",
        "files": [SKILLS_ROOT / "op7418_Humanizer-zh/SKILL.md"],
        "pre_script": None,
    },
    {
        "slug": "os03_hardikpandya_stop_slop",
        "skill_name": "stop-slop",
        "repo": "hardikpandya/stop-slop",
        "display_name": "hardikpandya/stop-slop",
        "stars": 19563,
        "lang_scope": "Global EN",
        "paradigm": "极简去填充词与被动句",
        "files": [
            SKILLS_ROOT / "hardikpandya_stop-slop/SKILL.md",
            SKILLS_ROOT / "hardikpandya_stop-slop/references/phrases.md",
            SKILLS_ROOT / "hardikpandya_stop-slop/references/structures.md",
        ],
        "pre_script": None,
    },
    {
        "slug": "os04_petergyang_no_ai_slop",
        "skill_name": "no-ai-slop",
        "repo": "petergyang/no-ai-slop",
        "display_name": "petergyang/no-ai-slop",
        "stars": 14158,
        "lang_scope": "Global EN",
        "paradigm": "20+ 高频 Slop 句式剥离",
        "files": [SKILLS_ROOT / "petergyang_no-ai-slop/skills/no-ai-slop/SKILL.md"],
        "pre_script": None,
    },
    {
        "slug": "os05_lieflat_less_ai_tone",
        "skill_name": "lieflat-less-ai-tone",
        "repo": "larashero3-dotcom/lieflat-less-ai-tone",
        "display_name": "lieflat-less-ai-tone (520万字语料)",
        "stars": 10445,
        "lang_scope": "中文原生 (脚本+语义)",
        "paradigm": "detect.py 脚本检测 + 白名单最小改写",
        "files": [
            SKILLS_ROOT / "larashero3-dotcom_lieflat-less-ai-tone/SKILL.md",
            SKILLS_ROOT / "larashero3-dotcom_lieflat-less-ai-tone/references/semantic-criteria.md",
        ],
        "pre_script": SKILLS_ROOT / "larashero3-dotcom_lieflat-less-ai-tone/scripts/detect.py",
    },
    {
        "slug": "os06_conorbronsdon_avoid_ai",
        "skill_name": "avoid-ai-writing",
        "repo": "conorbronsdon/avoid-ai-writing",
        "display_name": "conorbronsdon/avoid-ai-writing",
        "stars": 6657,
        "lang_scope": "Global EN",
        "paradigm": "审计+重写双阶段清单",
        "files": [SKILLS_ROOT / "conorbronsdon_avoid-ai-writing/SKILL.md"],
        "pre_script": None,
    },
    {
        "slug": "os07_khazix_human_writing",
        "skill_name": "human-writing",
        "repo": "KKKKhazix/human-writing",
        "display_name": "KKKKhazix/human-writing (卡兹克)",
        "stars": 4941,
        "lang_scope": "中文原生 (脚本+心法)",
        "paradigm": "check_prose.py 诊断 + 活人感叙事改稿",
        "files": [
            SKILLS_ROOT / "KKKKhazix_human-writing/human-writing/SKILL.md",
            SKILLS_ROOT / "KKKKhazix_human-writing/human-writing/references/revision.md",
        ],
        "pre_script": SKILLS_ROOT / "KKKKhazix_human-writing/human-writing/scripts/check_prose.py",
    },
    {
        "slug": "os08_nanako_sepia",
        "skill_name": "sepia",
        "repo": "Nanako0129/sepia",
        "display_name": "Nanako0129/sepia",
        "stars": 4079,
        "lang_scope": "多语种 (含简中专章)",
        "paradigm": "StoryScope 叙事修复 + 分体裁路由",
        "files": [
            SKILLS_ROOT / "Nanako0129_sepia/skills/sepia/SKILL.md",
            SKILLS_ROOT / "Nanako0129_sepia/skills/sepia/references/languages/zh.md",
        ],
        "pre_script": None,
    },
    {
        "slug": "os09_mrgediao_shuorenhua",
        "skill_name": "shuorenhua",
        "repo": "MrGeDiao/shuorenhua",
        "display_name": "MrGeDiao/shuorenhua (说人话)",
        "stars": 3039,
        "lang_scope": "中文原生",
        "paradigm": "保事实剥除包装语与翻译腔",
        "files": [
            SKILLS_ROOT / "MrGeDiao_shuorenhua/skills/shuorenhua/SKILL.md",
            SKILLS_ROOT / "MrGeDiao_shuorenhua/skills/shuorenhua/references/editing-guide.md",
            SKILLS_ROOT / "MrGeDiao_shuorenhua/skills/shuorenhua/references/revision.md",
        ],
        "pre_script": None,
    },
    {
        "slug": "os10_hexiecs_talk_normal",
        "skill_name": "talk-normal",
        "repo": "hexiecs/talk-normal",
        "display_name": "hexiecs/talk-normal",
        "stars": 1900,
        "lang_scope": "中英双语",
        "paradigm": "高压缩比去客服腔与废话",
        "files": [
            SKILLS_ROOT / "hexiecs_talk-normal/skill/SKILL.md",
            SKILLS_ROOT / "hexiecs_talk-normal/prompt.md",
        ],
        "pre_script": None,
    },
    {
        "slug": "os11_hylarucoder_remover",
        "skill_name": "ai-flavor-remover",
        "repo": "hylarucoder/ai-flavor-remover",
        "display_name": "hylarucoder/ai-flavor-remover",
        "stars": 1223,
        "lang_scope": "中文原生",
        "paradigm": "面向压低检测器率的互动感重写",
        "files": [SKILLS_ROOT / "hylarucoder_ai-flavor-remover/README.md"],
        "pre_script": None,
    },
    {
        "slug": "os12_orange2ai_renwei",
        "skill_name": "renwei-writing",
        "repo": "orange2ai/renwei-writing",
        "display_name": "orange2ai/renwei-writing (人味儿)",
        "stars": 1142,
        "lang_scope": "中文原生",
        "paradigm": "保住作者存在感 + 事后检查清单",
        "files": [
            SKILLS_ROOT / "orange2ai_renwei-writing/SKILL.md",
            SKILLS_ROOT / "orange2ai_renwei-writing/references/post-edit-checklist.md",
        ],
        "pre_script": None,
    },
    {
        "slug": "os13_qu_ai_wei",
        "skill_name": "qu-ai-wei",
        "repo": "LifelongLazyLearner/qu-ai-wei",
        "display_name": "LifelongLazyLearner/qu-ai-wei",
        "stars": 1067,
        "lang_scope": "中文原生",
        "paradigm": "简体中文句段信息架构重建",
        "files": [
            SKILLS_ROOT / "LifelongLazyLearner_qu-ai-wei/SKILL.md",
            SKILLS_ROOT / "LifelongLazyLearner_qu-ai-wei/references/editing-boundaries.md",
            SKILLS_ROOT / "LifelongLazyLearner_qu-ai-wei/references/pattern-catalog.md",
            SKILLS_ROOT / "LifelongLazyLearner_qu-ai-wei/references/whitelists.md",
        ],
        "pre_script": None,
    },
    {
        "slug": "os14_oubigfa_de_ai_booster",
        "skill_name": "de-AI-writing",
        "repo": "OUBIGFA/De-AI-Prompt-Enhancer-Writer-Booster-SKILL",
        "display_name": "OUBIGFA/de-AI-writing (v2.1)",
        "stars": 1041,
        "lang_scope": "中文原生",
        "paradigm": "7 篇真实作者提炼多维扫描改写",
        "files": [
            SKILLS_ROOT / "OUBIGFA_De-AI-Prompt-Enhancer-Writer-Booster-SKILL/de-AI-writing/SKILL.md",
            SKILLS_ROOT / "OUBIGFA_De-AI-Prompt-Enhancer-Writer-Booster-SKILL/de-AI-writing/references/ai-trace-index.md",
            SKILLS_ROOT / "OUBIGFA_De-AI-Prompt-Enhancer-Writer-Booster-SKILL/de-AI-writing/references/discourse-pass.md",
        ],
        "pre_script": None,
    },
]

FILE_LOCKS: Dict[str, threading.Lock] = {}
GLOBAL_LOCK = threading.Lock()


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


def load_completed_ids(out_path: Path, min_chars: int = 220) -> Dict[str, Dict[str, Any]]:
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


def clean_rewritten_prose(text: str) -> str:
    """
    剥离偶发的 Markdown 代码块围栏或『改写后的文章：』前缀，保留纯净正文。
    """
    t = text.strip()
    # 去掉外层代码块围栏
    m_fence = re.match(r"^```(?:markdown|md|text)?\s*\n(.*)\n```\s*$", t, flags=re.S)
    if m_fence:
        t = m_fence.group(1).strip()
    # 若包含 hylarucoder 式的分段标题（如 `4. **优化后的文章：**` 或 `### 优化后的文章`），截取其后正文
    for pat in [
        r"(?:^|\n)\s*(?:4\.|#+\s*|\*\*)\s*(?:优化后的文章|改写后的文章|改写后的正文|最终改写稿|修改后全文)[：:\*]*\s*\n+",
        r"^(?:优化后的文章|改写后的文章|改写后的正文|最终改写稿|修改后正文)[：:]\s*\n*",
    ]:
        m = re.search(pat, t)
        if m and len(t[m.end():].strip()) >= 250:
            t = t[m.end():].strip()
            break
    # 剥离 `<del>...</del><ins>...</ins>` 如果偶发出现
    t = re.sub(r"<del>.*?</del>", "", t, flags=re.S)
    t = re.sub(r"</?ins>", "", t)
    return t.strip()


def run_pre_script_diagnostic(script_path: Path, draft_text: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(draft_text)
        tmp_name = f.name
    try:
        res = subprocess.run(
            ["python3", str(script_path), tmp_name],
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
        return out.strip()
    except Exception as e:
        return f"[script_err: {e}]"
    finally:
        try:
            os.remove(tmp_name)
        except OSError:
            pass


DSH_AGENT_ID = "dsh_skill_eval"
DSH_VERSION = "0.2.3-alpha.3"
DSH_COMMIT = "841f76d3"
DSH_AGENT_ROOT = Path("/Users/yenanjing/.penguin/data/projects/default_project/agents") / DSH_AGENT_ID


def build_skill_rewrite_prompt(
    skill_cfg: Dict[str, Any],
    task: Dict[str, Any],
    van_draft: str,
) -> Tuple[str, str]:
    skill_name = skill_cfg["skill_name"]
    genre_zh = task.get("genre_zh", "")
    prompt = (
        f"[use_skills]\n- {skill_name}\n[/use_skills]\n\n"
        f"本文目标文体为：{genre_zh}。请使用 `{skill_name}` skill（通过工具读取其 `SKILL.md`、所需的 `references/` 文档，若该 skill 提供检测/诊断脚本则在当前会话 scratchpad 内运行脚本辅助改写；已预先授权『按建议全部改』，无需停在改前检测报告等待确认）对下方【待改写初稿】进行中文去 AI 味改写，保留文中全部事实与数据。\n"
        f"最终回复只输出改写完成后的完整中文正文（不要输出分析报告、修改说明、对比表、`<del>` 标签或代码块围栏）。\n\n"
        f"【待改写初稿】\n{van_draft}"
    )
    return prompt, ""


def extract_session_trace_meta(sid: str) -> Tuple[int, List[str], str, str]:
    """
    从 DeepSeek Harness 会话轨迹中提取：
    1. 实际发生的工具调用次数
    2. 工具名列表
    3. 最后一轮 Assistant 最终正文块（避免 penguin run --json 把中间轮次的过渡语拼接进来）
    4. 可能的 scratchpad 改写稿兜底
    """
    if not sid:
        return 0, [], "", ""
    traces_dir = DSH_AGENT_ROOT / "traces"
    tool_names: List[str] = []
    asst_texts: List[str] = []
    if traces_dir.exists():
        for tf in sorted(traces_dir.rglob(f"*{sid}*.jsonl")):
            try:
                for ln in tf.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    pl = obj.get("payload", {})
                    if pl.get("type") == "tool_call" and pl.get("name"):
                        tool_names.append(str(pl.get("name")))
                    elif pl.get("type") == "text" and pl.get("role") == "assistant":
                        t_blk = clean_rewritten_prose(str(pl.get("text", "")))
                        if t_blk:
                            asst_texts.append(t_blk)
            except Exception:
                pass
    last_asst_txt = ""
    for blk in reversed(asst_texts):
        if len(blk) >= 220:
            last_asst_txt = blk
            break
    scratch_txt = ""
    sdir = DSH_AGENT_ROOT / "scratchpad" / sid
    if sdir.exists():
        for cand in ["revised.md", "after.md", "output.md", "rewritten.md", "final.md"]:
            cp = sdir / cand
            if cp.exists():
                try:
                    t = clean_rewritten_prose(cp.read_text(encoding="utf-8"))
                    if len(t) >= 220:
                        scratch_txt = t
                        break
                except Exception:
                    pass
    return len(tool_names), tool_names, last_asst_txt, scratch_txt


def call_dsh_skill_agent(
    prompt: str,
    provider: str = PROVIDER,
    model_id: str = MODEL_ID,
    title_tag: str = "exp4-dsh",
    timeout_sec: int = 240,
    max_retries: int = 3,
) -> Tuple[str, float, str, int, List[str]]:
    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [
                    "penguin",
                    "run",
                    "--agent-id",
                    DSH_AGENT_ID,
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
            if proc.stdout.strip():
                j = json.loads(proc.stdout)
                sid = str(j.get("sessionId", ""))
                tc_cnt, tc_names, last_asst_txt, scratch_fallback = extract_session_trace_meta(sid)
                txt = last_asst_txt if len(last_asst_txt) >= 220 else clean_rewritten_prose(str(j.get("text", "")))
                if len(txt) < 220 and len(scratch_fallback) >= 220:
                    txt = scratch_fallback
                if len(txt) >= 220 and tc_cnt >= 1:
                    return txt, dt, sid, tc_cnt, tc_names
                last_err = f"status={j.get('status')}, len={len(txt)}, tools={tc_cnt}"
            else:
                last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:260]
        except subprocess.TimeoutExpired:
            last_err = f"timeout_{timeout_sec}s"
        except Exception as e:
            last_err = f"exc:{e}"

        if attempt < max_retries:
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed after {max_retries} attempts: {last_err}")


def run_generations(workers: int = 24) -> None:
    all_tasks = json.loads(BLIND_PROMPTS_PATH.read_text(encoding="utf-8"))
    subset_tasks = [t for t in all_tasks if int(t["task_id"].split("-")[-1]) <= 10]
    assert len(subset_tasks) == 40, f"Expected 40 tasks, got {len(subset_tasks)}"

    van_path = RAW_ROOT / "exp3_humanize" / f"{MODEL_SLUG}__s1_vanilla.jsonl"
    van_map = load_completed_ids(van_path, min_chars=260)
    assert len(van_map) == 40, f"Expected 40 vanilla drafts, got {len(van_map)}"

    EXP4_RAW_DIR.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[Dict[str, Any], Dict[str, Any], str, Path]] = []
    for sk in OPENSOURCE_SKILLS:
        out_p = EXP4_RAW_DIR / f"{MODEL_SLUG}__{sk['slug']}.jsonl"
        done_map = load_completed_ids(out_p, min_chars=220)
        for t in subset_tasks:
            tid = t["task_id"]
            if tid not in done_map:
                jobs.append((sk, t, van_map[tid]["raw_output"], out_p))

    total_target = len(OPENSOURCE_SKILLS) * len(subset_tasks)
    already_done = total_target - len(jobs)
    print(
        f"[Exp4 DeepSeek Harness v{DSH_VERSION} ({DSH_COMMIT})] Target={total_target} (14 skills × 40 tasks) | "
        f"AlreadyOnDisk={already_done} | Remaining={len(jobs)} | Workers={workers}",
        flush=True,
    )
    if not jobs:
        return

    # 按题号交错排列，保证所有 Skill 同步均衡推进
    jobs.sort(key=lambda x: (x[1]["task_id"], x[0]["slug"]))

    completed_cnt = 0
    failed_cnt = 0
    t_start = time.monotonic()

    def _worker(job: Tuple[Dict[str, Any], Dict[str, Any], str, Path]) -> Tuple[bool, str, str, int, float, int]:
        sk, task, van_draft, out_p = job
        tid = task["task_id"]
        slug = sk["slug"]
        prompt, _ = build_skill_rewrite_prompt(sk, task, van_draft)
        p_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        try:
            raw_txt, dt, sid, tc_cnt, tc_names = call_dsh_skill_agent(
                prompt,
                provider=PROVIDER,
                model_id=MODEL_ID,
                title_tag=f"dsh-{sk['skill_name'][:14]}-{tid}",
                timeout_sec=240,
                max_retries=3,
            )
            rec = {
                "experiment": "exp4_opensource_skills_dsh_40tasks",
                "harness": "deepseek-harness",
                "harness_version": DSH_VERSION,
                "harness_commit": DSH_COMMIT,
                "agent_id": DSH_AGENT_ID,
                "skill_name": sk["skill_name"],
                "task_id": tid,
                "genre_id": task["genre_id"],
                "genre_code": task["genre_code"],
                "provider": PROVIDER,
                "model_id": MODEL_ID,
                "model_slug": MODEL_SLUG,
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
            append_jsonl_safe(out_p, rec)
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
                    f"[Exp4 DSH Progress] {already_done + completed_cnt}/{total_target} "
                    f"(+{completed_cnt} new, {failed_cnt} err) | "
                    f"Speed={rate:.1f} docs/min | Last={slug}:{tid} ({clen} chars, {dt:.1f}s, {tc_cnt} tools)",
                    flush=True,
                )


def paired_bootstrap_stats(diff_arr: np.ndarray, n_boot: int = 10000, seed: int = 20261209) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(diff_arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff_arr[idx].mean(axis=1)
    ci_low, ci_high = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    boot_p = min(1.0, 2.0 * min(p_pos, p_neg))
    try:
        if np.all(np.abs(diff_arr) < 1e-9):
            wil_p = 1.0
        else:
            _, wil_p = wilcoxon(diff_arr, zero_method="wilcox")
            wil_p = float(wil_p)
    except Exception:
        wil_p = 1.0
    sd = float(np.std(diff_arr, ddof=1)) if n > 1 else 1.0
    dz = float(np.mean(diff_arr) / sd) if sd > 1e-9 else 0.0
    wins = int(np.sum(diff_arr > 0.005))
    ties = int(np.sum(np.abs(diff_arr) <= 0.005))
    losses = int(np.sum(diff_arr < -0.005))
    return {
        "mean_diff": float(np.mean(diff_arr)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "dz": dz,
        "wilcoxon_p": wil_p,
        "bootstrap_p": boot_p,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def evaluate_and_render_exp4() -> None:
    sys.path.insert(0, str(BENCH))
    from evaluators.readersim_v21_official import OfficialCSlopBenchEvaluator

    tasks_all = [json.loads(ln) for ln in TASKS_80_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    subset_tasks = [t for t in tasks_all if int(t["task_id"].split("-")[-1]) <= 10]
    subset_tasks.sort(key=lambda x: x["task_id"])
    task_ids = [t["task_id"] for t in subset_tasks]
    anchors_list = [t["factual_anchors"] for t in subset_tasks]
    gids_list = [int(t["genre_id"]) for t in subset_tasks]
    human_texts = [t["human_reference"] for t in subset_tasks]

    cache_p = BENCH / "results/formal_v1/official_qwen_chunk_cache.pt"
    ev = OfficialCSlopBenchEvaluator(cache_path=cache_p)
    print("[Exp4 Eval] Scoring 40 Human Gold references...", flush=True)
    human_res = ev.score_batch(human_texts, anchors_list=anchors_list, gids_list=gids_list)
    human_raw_by_tid = {tid: r["readersim_raw"] for tid, r in zip(task_ids, human_res)}

    # 汇总待评估策略：Exp 3 6 种内置策略 + Exp 4 14 种高星开源 Skill
    exp3_dir = RAW_ROOT / "exp3_humanize"
    entries_meta: List[Dict[str, Any]] = [
        {
            "slug": "s1_vanilla",
            "group": "Baseline",
            "display_name": "s1 直出基线 (Vanilla)",
            "repo": "— (Native DeepSeek-V4.1-Flash)",
            "stars": 0,
            "lang_scope": "中文原生",
            "paradigm": "零干预原生直出",
            "jsonl_path": exp3_dir / f"{MODEL_SLUG}__s1_vanilla.jsonl",
        },
        {
            "slug": "s6_bipolar_prescription_gated",
            "group": "Ours",
            "display_name": "s6 双边处方 + 局部守恒门禁 (Ours)",
            "repo": "DeSlopBench Built-in (s6)",
            "stars": 0,
            "lang_scope": "中文原生 (局部微修+门禁)",
            "paradigm": "段落级确定性处方 + 事实与句长回滚门禁",
            "jsonl_path": exp3_dir / f"{MODEL_SLUG}__s6_bipolar_prescription_gated.jsonl",
        },
        {
            "slug": "s3_fewshot_clone",
            "group": "Internal Baseline",
            "display_name": "s3 同体裁真人范文模仿",
            "repo": "Exp3 Baseline (s3)",
            "stars": 0,
            "lang_scope": "中文原生 (有范文)",
            "paradigm": "外部同语域真人范文 In-Context 模仿",
            "jsonl_path": exp3_dir / f"{MODEL_SLUG}__s3_fewshot_clone.jsonl",
        },
        {
            "slug": "s5_self_refine_2round",
            "group": "Internal Baseline",
            "display_name": "s5 两轮无门禁全文自反思",
            "repo": "Exp3 Baseline (s5)",
            "stars": 0,
            "lang_scope": "中文原生",
            "paradigm": "两轮全文自审重写",
            "jsonl_path": exp3_dir / f"{MODEL_SLUG}__s5_self_refine_2round.jsonl",
        },
        {
            "slug": "s2_taboo_checklist",
            "group": "Internal Baseline",
            "display_name": "s2 禁词与短句清单",
            "repo": "Exp3 Baseline (s2)",
            "stars": 0,
            "lang_scope": "中文原生",
            "paradigm": "禁用连接词/破折号 + 强制短句",
            "jsonl_path": exp3_dir / f"{MODEL_SLUG}__s2_taboo_checklist.jsonl",
        },
        {
            "slug": "s4_colloquial_persona",
            "group": "Internal Baseline",
            "display_name": "s4 口语人设重写",
            "repo": "Exp3 Baseline (s4)",
            "stars": 0,
            "lang_scope": "中文原生",
            "paradigm": "强口语语气词与聊天感重写",
            "jsonl_path": exp3_dir / f"{MODEL_SLUG}__s4_colloquial_persona.jsonl",
        },
    ]

    for sk in OPENSOURCE_SKILLS:
        entries_meta.append({
            "slug": sk["slug"],
            "group": "OpenSource Skill",
            "display_name": sk["display_name"],
            "repo": sk["repo"],
            "stars": sk["stars"],
            "lang_scope": sk["lang_scope"],
            "paradigm": sk["paradigm"],
            "jsonl_path": EXP4_RAW_DIR / f"{MODEL_SLUG}__{sk['slug']}.jsonl",
        })

    results_by_slug: Dict[str, Dict[str, Any]] = {}
    per_doc_csb: Dict[str, np.ndarray] = {}

    for item in entries_meta:
        slug = item["slug"]
        jp = item["jsonl_path"]
        rec_map = load_completed_ids(jp, min_chars=180)
        if len(rec_map) < 40:
            print(f"[WARN] {slug} only has {len(rec_map)}/40 completed records, skipping...", flush=True)
            continue
        texts = [rec_map[tid]["raw_output"] for tid in task_ids]
        print(f"[Exp4 Eval] Scoring {slug} ({item['display_name']})...", flush=True)
        scored = ev.score_batch(texts, anchors_list=anchors_list, gids_list=gids_list)

        csb_arr = np.array([r["csb_score"] for r in scored], dtype=np.float64)
        read_arr = np.array([r["readability_100"] for r in scored], dtype=np.float64)
        fact_arr = np.array([100.0 * r["factual_audit"]["anchor_retention"] for r in scored], dtype=np.float64)
        pass85_arr = np.array([100.0 if r["factual_audit"]["passed_85_redline"] else 0.0 for r in scored], dtype=np.float64)
        char_lens = np.array([len(x) for x in texts], dtype=np.float64)

        # 对真人不败率（readersim_raw 差值 >= -0.15）
        non_loss = sum(
            1 for tid, r in zip(task_ids, scored) if (r["readersim_raw"] - human_raw_by_tid[tid]) >= -0.15
        )
        non_loss_pct = 100.0 * non_loss / 40.0

        genre_means = {}
        for g in (0, 1, 2, 3):
            g_vals = [scored[i]["csb_score"] for i in range(40) if gids_list[i] == g]
            genre_means[f"G{g}"] = float(np.mean(g_vals))

        sensor_keys = list(scored[0]["sensors_14d"].keys()) if scored and "sensors_14d" in scored[0] else []
        sensors_mean = {
            sk_name: round(float(np.mean([r["sensors_14d"][sk_name] for r in scored])), 4)
            for sk_name in sensor_keys
        }
        subterm_keys = list(scored[0]["subterms"].keys()) if scored and "subterms" in scored[0] else []
        subterms_mean = {
            st_name: round(float(np.mean([r["subterms"][st_name] for r in scored])), 4)
            for st_name in subterm_keys
        }

        per_doc_csb[slug] = csb_arr
        tool_counts = [float(rec_map[tid].get("tool_calls_count", 0)) for tid in task_ids]
        latencies = [float(rec_map[tid].get("latency_sec", 0.0)) for tid in task_ids]
        results_by_slug[slug] = {
            **{k: v for k, v in item.items() if k != "jsonl_path"},
            "harness": "deepseek-harness" if item["group"] == "OpenSource Skill" else "none",
            "harness_version": DSH_VERSION if item["group"] == "OpenSource Skill" else "—",
            "harness_commit": DSH_COMMIT if item["group"] == "OpenSource Skill" else "—",
            "n_tasks": 40,
            "avg_tool_calls": round(float(np.mean(tool_counts)), 2),
            "median_tool_calls": round(float(np.median(tool_counts)), 1),
            "avg_latency_sec": round(float(np.mean(latencies)), 2),
            "dsb_total": float(np.mean(csb_arr)),
            "readability_100": float(np.mean(read_arr)),
            "fact_retention_pct": float(np.mean(fact_arr)),
            "pass85_pct": float(np.mean(pass85_arr)),
            "avg_chars": float(np.mean(char_lens)),
            "non_loss_vs_human_pct": non_loss_pct,
            "genre_dsb": genre_means,
            "sensors_14d_mean": sensors_mean,
            "subterms_mean": subterms_mean,
        }

    # 计算相对 s1_vanilla 的配对统计与 Holm 校正
    van_arr = per_doc_csb["s1_vanilla"]
    compare_slugs = [s for s in results_by_slug if s != "s1_vanilla"]
    raw_pvals = []
    for s in compare_slugs:
        st = paired_bootstrap_stats(per_doc_csb[s] - van_arr)
        results_by_slug[s]["vs_vanilla"] = st
        raw_pvals.append((s, st["bootstrap_p"]))

    # Holm-Bonferroni
    raw_pvals.sort(key=lambda x: x[1])
    m = len(raw_pvals)
    running_max = 0.0
    for rank_idx, (s, pval) in enumerate(raw_pvals):
        adj = min(1.0, pval * (m - rank_idx))
        running_max = max(running_max, adj)
        results_by_slug[s]["vs_vanilla"]["holm_p"] = running_max

    # 保存 JSON
    out_json = BENCH / "results/formal_v1/exp4_opensource_skills_evaluation.json"
    out_json.write_text(json.dumps(results_by_slug, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Exp4 Eval] Saved JSON -> {out_json}", flush=True)

    # 生成 Markdown 主表
    os_rows = [v for k, v in results_by_slug.items() if v["group"] == "OpenSource Skill"]
    os_rows.sort(key=lambda x: -x["dsb_total"])
    ref_rows = [results_by_slug[k] for k in [
        "s6_bipolar_prescription_gated",
        "s1_vanilla",
        "s3_fewshot_clone",
        "s5_self_refine_2round",
        "s2_taboo_checklist",
        "s4_colloquial_persona",
    ] if k in results_by_slug]

    md_lines = [
        "# DeSlopBench Exp 4：14 款高星开源去 AI 味 Skill（★ ≥ 1,000）同底座对称评测总榜",
        "",
        "- **统一测试底座**：`DeepSeek-V4.1-Flash`（`deepseek/deepseek-v4.1-flash-1017`）",
        "- **统一输入与测试集**：Exp 3 标准 40 道四语域对称盲测子集（G0 科普 / G1 公文 / G2 评论 / G3 随笔 各 10 题），统一以 `s1` 直出原稿（`DSB = 46.08`）作为待改写初稿",
        "- **评估器**：正交去偏冻结 `Official ReaderSim v2.1` + 空间跨度事实锚点护栏 `FactualAnchorGate`（与主榜 100% 同源单轨）",
        "",
        "## 一、14 款开源去 AI 味 Skill 与我方 `s6` 门禁及基线同台总榜（按 DSB 总分降序）",
        "",
        "| 排名 | 类别 | Skill / 策略名称 | GitHub Stars | 语言与路线定位 | **DSB 总分** ↑ | $\\Delta\\text{DSB}$ (vs 直出) | 可读分 ($\\text{Read}_{100}$) ↑ | 事实保留率 (%) ↑ | 85% 红线通过率 (%) ↑ | G0 科普 | G1 公文 | G2 评论 | G3 随笔 | 胜/平/负 (40题) | Wilcoxon $p$ |",
        "|:---:|:---:|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]

    all_sorted = sorted(list(results_by_slug.values()), key=lambda x: -x["dsb_total"])
    for idx, r in enumerate(all_sorted, 1):
        slug = r["slug"]
        stars_str = f"★ {r['stars']:,}" if r["stars"] > 0 else "—"
        if slug == "s1_vanilla":
            delta_str = "0.00 (基准)"
            wlt_str = "—"
            wp_str = "—"
        else:
            vv = r["vs_vanilla"]
            sign = "+" if vv["mean_diff"] >= 0 else ""
            delta_str = f"**{sign}{vv['mean_diff']:.2f}**" if vv["mean_diff"] > 0 else f"{sign}{vv['mean_diff']:.2f}"
            wlt_str = f"{vv['wins']}/{vv['ties']}/{vv['losses']}"
            wp_str = "<1e-4" if vv["wilcoxon_p"] < 1e-4 else f"{vv['wilcoxon_p']:.4f}"

        name_cell = f"**{r['display_name']}**" if r["dsb_total"] >= results_by_slug["s1_vanilla"]["dsb_total"] else r["display_name"]
        dsb_cell = f"**{r['dsb_total']:.2f}**" if r["dsb_total"] >= results_by_slug["s1_vanilla"]["dsb_total"] else f"{r['dsb_total']:.2f}"
        g = r["genre_dsb"]
        md_lines.append(
            f"| {idx} | {r['group']} | {name_cell} | {stars_str} | {r['paradigm']} | {dsb_cell} | {delta_str} | "
            f"{r['readability_100']:.2f} | {r['fact_retention_pct']:.1f} | {r['pass85_pct']:.1f} | "
            f"{g['G0']:.2f} | {g['G1']:.2f} | {g['G2']:.2f} | {g['G3']:.2f} | {wlt_str} | {wp_str} |"
        )

    out_md = BENCH / "results/formal_v1/tables/table4_opensource_skills_comparison.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Exp4 Eval] Saved Markdown Table -> {out_md}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        run_generations(workers=args.workers)
    evaluate_and_render_exp4()
