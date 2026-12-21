#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeSlopBench Exp 1 新增模拟读者 Agent 裁判基线 (`run_exp1_reader_agent_judge.py`)
=============================================================================
复现代表性“基于大模型人设模拟读者（Simulated Reader-Persona Agent Judge）”范式
（Marco et al., 2025 "The Reader is the Metric"; Jung et al., 2026 "No Reader Left Behind"）：
让大模型直接扮演三类典型人类读者角色（普通大众读者、跨领域学习读者、母语审美读者）逐段审读文本，
评估概念易懂度、阅读疲劳度与行文自然度（0-100 分，>50 为达到真人自然阅读体验）。
在全部 373 篇 Exp 1 去重文档 + 40 篇严格零重叠四语域免误伤文档（共 413 篇）上对称评测
`DeepSeek-V4.1-Flash-1017` 与 `GLM-5.3-Flash`。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import run_exp1_sota_baselines as EXP1
from evaluators.readersim_v21_official import unify_eval_raw_v2

BENCH = Path(__file__).resolve().parent
OUT_RAW_DIR = BENCH / "data/formal_v1/raw_generations/exp1_sota_baselines"
ZERO_OVERLAP_IMM_PATH = BENCH / "data/formal_v1/meta_eval_assets/strict_zero_overlap_immunity_40.json"
OUT_SUMMARY_JSON = BENCH / "results/formal_v1/exp1_reader_agent_summary.json"

READER_AGENT_PROMPT = """你是一个多角色人类读者模拟评估智能体（Simulated Reader-Persona Agent Judge，参照 Marco et al., 2025; Jung et al., 2026）。请模拟以下三位不同背景的真实人类读者，从头到尾逐段阅读下方中文文章，并各自给出阅读体感评分（0.0 到 100.0 分，>50.0 表示阅读体验自然顺畅、像真实母语作者所写，<50.0 表示存在生硬 AI 腔、理解卡壳或阅读疲劳）：

1. 【大众普通读者（General Reader）】：关注开篇是否直奔主题、有无空洞套话铺垫，遇到专业概念或术语时上下文是否给出了通俗解释或类比。
2. 【工作记忆受限读者（Cognitive-Load Reader）】：关注长短句节奏是否自然、单句定语是否过度堆叠、段与段之间是否存在突兀跳跃或车轱辘话重复。
3. 【体裁语境读者（Register-Aware Reader）】：结合文章所属体裁（科普、政务公文、深度评论或个人随笔），判断行文语气是否契合该体裁的母语读者预期。

请汇总三位模拟读者的简短阅读反馈（1-2句话），并输出三位读者的独立打分与综合平均得分 `reader_score`（0.0 到 100.0 之间的浮点数）。
只输出一个合法 JSON 对象（不要输出其他内容）：
{
  "reader_feedback": "简短模拟读者反馈",
  "persona_scores": {"general": 70.0, "cognitive": 70.0, "register": 70.0},
  "reader_score": 70.0
}

【待阅读文本】
"""


def run_reader_agent_model(
    provider: str,
    model_id: str,
    slug: str,
    all_texts: List[str],
    workers: int = 28,
) -> Dict[str, float]:
    out_path = OUT_RAW_DIR / f"reader_agent__{slug}.jsonl"
    done = EXP1.load_done_by_hash(out_path)
    todo = [(EXP1.doc_hash(t), t) for t in all_texts if EXP1.doc_hash(t) not in done]
    print(f"[reader_agent | {slug}] Total={len(all_texts)} | AlreadyDone={len(all_texts)-len(todo)} | Remaining={len(todo)}", flush=True)

    def _work(item: Tuple[str, str]) -> Tuple[bool, str]:
        dh, txt = item
        prompt = READER_AGENT_PROMPT + txt[:2400]
        for attempt in range(1, 3):
            try:
                raw_resp, dt, sid = EXP1.call_pure_writer(provider, model_id, prompt, title_tag=f"ra-{slug[:8]}-{dh[:8]}")
                obj = EXP1.extract_json_obj(raw_resp)
                if "reader_score" in obj:
                    sc_val = float(obj["reader_score"])
                elif "persona_scores" in obj and isinstance(obj["persona_scores"], dict):
                    vals = [float(v) for v in obj["persona_scores"].values()]
                    sc_val = float(np.mean(vals)) if vals else 50.0
                else:
                    sc_val = float(obj.get("human_score", obj.get("score", 50.0)))
                sc_val = round(float(np.clip(sc_val, 0.0, 100.0)), 3)
                rec = {
                    "doc_hash": dh,
                    "mode": "reader_agent",
                    "judge_model_id": model_id,
                    "judge_slug": slug,
                    "score": sc_val,
                    "parsed": obj,
                    "raw_output": raw_resp,
                    "latency_sec": dt,
                    "penguin_session_id": sid,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                EXP1.append_jsonl_safe(out_path, rec)
                return True, dh
            except Exception as e:
                if attempt == 2:
                    EXP1.append_jsonl_safe(
                        OUT_RAW_DIR / "_reader_agent_errors.jsonl",
                        {"doc_hash": dh, "slug": slug, "error": repr(e)},
                    )
                    return False, dh
                time.sleep(1.0)
        return False, dh

    if todo:
        fin, ok_cnt = 0, 0
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, it) for it in todo]
            for fut in as_completed(futs):
                ok, _ = fut.result()
                fin += 1
                ok_cnt += int(ok)
                if fin % 40 == 0 or fin == len(todo):
                    elapsed = time.monotonic() - t0
                    print(f"  [reader_agent | {slug}] {fin}/{len(todo)} (ok={ok_cnt}, {elapsed:.1f}s)", flush=True)

    final_done = EXP1.load_done_by_hash(out_path)
    return {dh: float(rec["score"]) for dh, rec in final_done.items()}


def main() -> None:
    bundle = EXP1.load_exp1_eval_bundle()
    zero_ovl_docs = json.loads(ZERO_OVERLAP_IMM_PATH.read_text(encoding="utf-8"))
    zero_ovl_texts = [unify_eval_raw_v2(x["raw"]) for x in zero_ovl_docs]
    zero_ovl_g1_texts = [unify_eval_raw_v2(x["raw"]) for x in zero_ovl_docs if int(x.get("true_gid", -1)) == 1]

    all_unique = list(dict.fromkeys(bundle["unique_texts"] + zero_ovl_texts))
    print(f"[Loaded] Exp1 unique={len(bundle['unique_texts'])}, +ZeroOverlap40 -> total={len(all_unique)}", flush=True)

    rows = []
    for prov, mid, slug, disp in EXP1.JUDGE_MODELS:
        sc_map = run_reader_agent_model(prov, mid, slug, all_unique, workers=28)
        row = EXP1.eval_scorer_row(
            bundle,
            f"Simulated Reader-Persona Agent ({disp}, Marco et al. '25 / Jung et al. '26)",
            lambda t, m=sc_map: m.get(EXP1.doc_hash(t), 50.0),
            50.0,
        )
        z_all_pass = sum(1 for t in zero_ovl_texts if sc_map.get(EXP1.doc_hash(t), 50.0) > 50.0)
        z_g1_pass = sum(1 for t in zero_ovl_g1_texts if sc_map.get(EXP1.doc_hash(t), 50.0) > 50.0)
        row["zero_overlap_40_immunity_pct"] = round(100.0 * z_all_pass / max(1, len(zero_ovl_texts)), 1)
        row["zero_overlap_g1_immunity_pct"] = round(100.0 * z_g1_pass / max(1, len(zero_ovl_g1_texts)), 1)
        rows.append(row)
        print("Result row:", json.dumps(row, ensure_ascii=False), flush=True)

    OUT_SUMMARY_JSON.write_text(
        json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
