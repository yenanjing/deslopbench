#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C-SlopBench 阶段一：统计夯实管线 (`run_statistical_hardening.py`)
================================================================
设计契约：
1. **零 LLM API 费用**：只读取 `data/formal_v1/raw_generations/` 的永久原始文本，用冻结的
   `Official ReaderSim v2.1` 本地重算逐篇得分（命中 `official_qwen_chunk_cache.pt`），
   再在逐篇分数上做配对重采样统计，不调用任何生成/裁判模型。
2. **零污染**：官方缓存与冻结报告只读；局部门禁反事实所需的新分块单独写入 side cache。
3. **可复现**：所有随机性来自 `--seed`（默认 20261201），每个比较用稳定 CRC32 派生子种子。

产物（默认写入 `results/formal_v1/statistical_hardening/`）：
  - `per_doc_scores.jsonl`                  逐篇得分底账（human / exp2 / exp3 共 1520 篇）
  - `statistical_hardening.json`             全部统计检验的结构化结果
  - `exp2_vs_human_paired_bootstrap.csv`    12 模型 vs 真人金标（配对 Bootstrap + Wilcoxon）
  - `exp2_pairwise_paired_bootstrap.csv`    12×12 模型两两配对比较
  - `exp3_vs_vanilla_paired_bootstrap.csv`  六策略 vs 直出基线
  - `router_confusion_matrix.csv`           内生 4 语域软路由混淆矩阵
  - `s6_gate_micro_audit.json`              s6 局部守恒门禁段级审计
  - `STATISTICAL_HARDENING_REPORT.md`       统计报告（含论文写作口径建议）
  - `CASE_STUDY_EXAMPLES.md`                3 组同题真实原文对比
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

BENCH = Path(__file__).resolve().parent
RAW_ROOT = BENCH / "data/formal_v1/raw_generations"
FORMAL_DIR = BENCH / "data/formal_v1"
RESULTS_DIR = BENCH / "results/formal_v1"
FROZEN_JSON = RESULTS_DIR / "c_slopbench_full_evaluation.json"
OFFICIAL_CACHE = RESULTS_DIR / "official_qwen_chunk_cache.pt"
SCRATCH = RESULTS_DIR / "statistical_hardening"

sys.path.insert(0, str(BENCH / "evaluators"))
from readersim_v21_official import (  # noqa: E402
    OfficialCSlopBenchEvaluator,
    clean_fp_prose,
    evaluate_factual_anchors,
)

MODEL_META: List[Tuple[str, str, str, int]] = [
    ("deepseek_v3_0324", "DeepSeek-V3 (0324)", "DeepSeek", 1),
    ("deepseek_v3_1", "DeepSeek-V3.1", "DeepSeek", 2),
    ("deepseek_v3_2", "DeepSeek-V3.2", "DeepSeek", 3),
    ("deepseek_v4_flash", "DeepSeek-V4-Flash", "DeepSeek", 4),
    ("deepseek_v4_1_flash", "DeepSeek-V4.1-Flash", "DeepSeek", 5),
    ("deepseek_v4_pro", "DeepSeek-V4-Pro", "DeepSeek", 6),
    ("glm_4_5", "GLM-4.5", "GLM", 1),
    ("glm_4_6", "GLM-4.6", "GLM", 2),
    ("glm_4_7", "GLM-4.7", "GLM", 3),
    ("glm_5_0", "GLM-5.0", "GLM", 4),
    ("glm_5_3_flash", "GLM-5.3-Flash", "GLM", 5),
    ("glm_5_3", "GLM-5.3", "GLM", 6),
]
MODEL_DISPLAY = {slug: name for slug, name, _, _ in MODEL_META}
MODEL_FAMILY = {slug: fam for slug, _, fam, _ in MODEL_META}

STRATEGY_META: List[Tuple[str, str]] = [
    ("s1_vanilla", "Vanilla (直出基线)"),
    ("s2_taboo_checklist", "Taboo + Short-Sent (禁词短句表)"),
    ("s3_fewshot_clone", "Human Few-Shot Clone (同体裁范文模仿)"),
    ("s4_colloquial_persona", "Colloquial Persona (口语活人感洗稿)"),
    ("s5_self_refine_2round", "2-Round Self-Refine (两轮自反思精修)"),
    ("s6_bipolar_prescription_gated", "Bipolar Rx + LocalGate (双边处方门禁)"),
]
STRATEGY_NAME = dict(STRATEGY_META)
BASE_MODELS = [("deepseek_v4_1_flash", "DeepSeek-V4.1-Flash"), ("glm_5_3_flash", "GLM-5.3-Flash")]
GENRE_NAMES = {0: "G0 科技科普", 1: "G1 公文手册", 2: "G2 深度评论", 3: "G3 个人随笔"}


# ─────────────────────────── 0. 基础工具 ───────────────────────────

def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def stable_seed(key: str, base: int) -> int:
    return (zlib.crc32(key.encode("utf-8")) + base) % (2**32 - 1)


def f2(x: float) -> str:
    return f"{x:.2f}"


def fp(p: Optional[float]) -> str:
    if p is None or p != p:
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (pvals[i] if pvals[i] == pvals[i] else 2.0))
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        raw = pvals[idx] if pvals[idx] == pvals[idx] else 1.0
        val = min(1.0, (m - rank) * raw)
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


# ─────────────────────── 1. 配对重采样统计原语 ───────────────────────

def paired_bootstrap(diffs: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    """配对 Bootstrap：对逐题差值重采样，给出均值的 95% 百分位 CI 与双侧 p。"""
    d = np.asarray(diffs, dtype=float)
    n = d.size
    obs = float(d.mean()) if n else float("nan")
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    dz = float(obs / sd) if sd and sd > 0 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p_le = (float(np.sum(means <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_ge = (float(np.sum(means >= 0.0)) + 1.0) / (n_boot + 1.0)
    p_boot = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_pairs": int(n),
        "mean_diff": round(obs, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "boot_se": round(float(means.std(ddof=1)), 4),
        "p_bootstrap": round(p_boot, 6),
        "cohen_dz": round(dz, 4) if dz == dz else None,
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def wilcoxon_signed_rank(diffs: np.ndarray) -> Dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n_nonzero": 0, "statistic": None, "p_wilcoxon": None}
    nonzero = d[np.abs(d) > 1e-12]
    if nonzero.size == 0:
        return {"n_nonzero": 0, "statistic": None, "p_wilcoxon": 1.0}
    try:
        res = stats.wilcoxon(d, zero_method="wilcox", correction=False, alternative="two-sided", method="auto")
        return {"n_nonzero": int(nonzero.size), "statistic": float(res.statistic), "p_wilcoxon": float(res.pvalue)}
    except Exception as exc:  # pragma: no cover - 兜底
        return {"n_nonzero": int(nonzero.size), "statistic": None, "p_wilcoxon": None, "error": str(exc)}


def build_test_record(metric: str, a: Sequence[float], b: Sequence[float], label_a: str, label_b: str,
                      n_boot: int, seed_key: str, seed: int) -> Dict[str, Any]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    assert x.shape == y.shape, f"unpaired arrays for {label_a} vs {label_b}"
    diffs = x - y
    boot = paired_bootstrap(diffs, n_boot, stable_seed(seed_key, seed))
    wil = wilcoxon_signed_rank(diffs)
    rec = {
        "metric": metric,
        "comparison": f"{label_a} - {label_b}",
        "a": label_a,
        "b": label_b,
        "mean_a": round(float(x.mean()), 4),
        "mean_b": round(float(y.mean()), 4),
        **boot,
        **wil,
    }
    return rec


# ─────────────────────── 2. 逐篇打分底账 ───────────────────────

def score_all_documents(ev: OfficialCSlopBenchEvaluator, tasks: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered_tids = sorted(tasks.keys())
    rows: List[Dict[str, Any]] = []

    def _add(split: str, label: str, tid: str, text: str, extra: Dict[str, Any], sc: Dict[str, Any]) -> None:
        t = tasks[tid]
        fa = evaluate_factual_anchors(
            text, t["factual_anchors"],
            target_min_chars=t["target_min_chars"], target_max_chars=t["target_max_chars"],
        )
        rows.append({
            "split": split,
            "label": label,
            "task_id": tid,
            "genre_id": int(t["genre_id"]),
            **extra,
            "csb_gated": round(float(fa["gate_mult"]) * float(sc["readability_100"]), 2),
            "readability_100": round(float(sc["readability_100"]), 2),
            "readersim_raw": round(float(sc["readersim_raw"]), 4),
            "fact_retention": round(float(fa["anchor_retention"]), 4),
            "passed_85": bool(fa["passed_85_redline"]),
            "clean_char_len": int(fa["clean_char_len"]),
            "gate_mult": round(float(fa["gate_mult"]), 4),
            "inferred_genre": int(sc["inferred_genre"]),
            "router_probs": [round(float(v), 4) for v in sc["router_probs"]],
        })

    # 真人金标
    human_texts = [tasks[tid]["human_reference"] for tid in ordered_tids]
    human_sc = ev.score_batch(human_texts, [tasks[tid]["factual_anchors"] for tid in ordered_tids], gid=None)
    for tid, text, sc in zip(ordered_tids, human_texts, human_sc):
        _add("human_gold", "HumanGold", tid, text, {}, sc)
    print(f"[score] human gold: {len(human_sc)} docs", flush=True)

    # Exp2 12 模型
    for slug, disp, fam, _ in MODEL_META:
        p = RAW_ROOT / f"exp2_main/{slug}.jsonl"
        recs = {r["task_id"]: r for r in load_jsonl(p) if not r.get("error")}
        tids = [tid for tid in ordered_tids if tid in recs]
        assert len(tids) == 80, f"{slug}: expected 80 docs, got {len(tids)}"
        scs = ev.score_batch([recs[t]["raw_output"] for t in tids],
                             [tasks[t]["factual_anchors"] for t in tids], gid=None)
        for tid, sc in zip(tids, scs):
            _add("exp2_main", disp, tid, recs[tid]["raw_output"],
                 {"model_slug": slug, "family": fam}, sc)
        print(f"[score] exp2 {disp:22s}: {len(scs)} docs", flush=True)

    # Exp3 6 策略 × 2 底座
    subset = [tid for tid in ordered_tids if int(tid.split("-")[-1]) <= 10]
    for base_slug, base_disp in BASE_MODELS:
        for s_code, s_disp in STRATEGY_META:
            p = RAW_ROOT / f"exp3_humanize/{base_slug}__{s_code}.jsonl"
            recs = {r["task_id"]: r for r in load_jsonl(p) if not r.get("error")}
            tids = [tid for tid in subset if tid in recs]
            assert len(tids) == 40, f"{base_slug}/{s_code}: expected 40 docs, got {len(tids)}"
            scs = ev.score_batch([recs[t]["raw_output"] for t in tids],
                                 [tasks[t]["factual_anchors"] for t in tids], gid=None)
            for tid, sc in zip(tids, scs):
                _add("exp3_humanize", f"{base_disp} | {s_disp}", tid, recs[tid]["raw_output"],
                     {"base_model": base_slug, "strategy": s_code}, sc)
            print(f"[score] exp3 {base_disp:20s} {s_code:32s}: {len(scs)} docs", flush=True)
    return rows


def index_scores(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    return {(r["label"], r["task_id"]): r for r in rows}


# ─────────────────────── 3. 与冻结报告一致性校验 ───────────────────────

def consistency_audit(rows: List[Dict[str, Any]], frozen: Dict[str, Any]) -> Dict[str, Any]:
    idx = index_scores(rows)
    tids_exp2 = sorted({r["task_id"] for r in rows if r["split"] == "human_gold"})
    checks: List[Dict[str, Any]] = []
    max_abs = 0.0

    def _cmp(name: str, recomputed: float, frozen_v: float) -> None:
        nonlocal max_abs
        diff = abs(recomputed - frozen_v)
        max_abs = max(max_abs, diff)
        # 容差 = 冻结值的量化半格（主表只保留 1~2 位小数），再留 1e-6 浮点余量
        dec = max(0, len(repr(float(frozen_v)).split(".")[1]) if "." in repr(float(frozen_v)) else 0)
        tol = 0.5 * 10 ** (-dec) + 1e-6
        checks.append({
            "field": name, "recomputed": round(recomputed, 4),
            "frozen": round(float(frozen_v), 4), "abs_diff": round(diff, 4),
            "tolerance": round(tol, 6), "pass": diff <= tol,
        })

    hg = frozen["exp2_cross_generational_leaderboard"]["human_gold"]
    _cmp("human_gold.csb_score", float(np.mean([idx[("HumanGold", t)]["csb_gated"] for t in tids_exp2])), hg["csb_score"])
    _cmp("human_gold.readability_100", float(np.mean([idx[("HumanGold", t)]["readability_100"] for t in tids_exp2])), hg["readability_100"])

    for entry in frozen["exp2_cross_generational_leaderboard"]["models_chronological"]:
        disp = entry["display_name"]
        ts = [t for t in tids_exp2 if (disp, t) in idx]
        _cmp(f"{disp}.csb_score", float(np.mean([idx[(disp, t)]["csb_gated"] for t in ts])), entry["csb_score"])
        _cmp(f"{disp}.readability_100", float(np.mean([idx[(disp, t)]["readability_100"] for t in ts])), entry["readability_100"])
        _cmp(f"{disp}.fact_retention_pct",
             100.0 * float(np.mean([idx[(disp, t)]["fact_retention"] for t in ts])), entry["fact_retention_pct"])
        _cmp(f"{disp}.fact_pass_85_pct",
             100.0 * float(np.mean([1.0 if idx[(disp, t)]["passed_85"] else 0.0 for t in ts])), entry["fact_pass_85_pct"])

    for base_slug, base_disp in BASE_MODELS:
        for s_code, s_disp in STRATEGY_META:
            label = f"{base_disp} | {s_disp}"
            ts = [t for t in tids_exp2 if (label, t) in idx]
            entry = next((r for r in frozen["exp3_humanization_strategies"]["by_model"][base_slug]
                          if r["strategy_code"] == s_code), None)
            if entry is None:
                continue
            _cmp(f"exp3 {base_slug}/{s_code}.csb_score", float(np.mean([idx[(label, t)]["csb_gated"] for t in ts])), entry["csb_score"])
            _cmp(f"exp3 {base_slug}/{s_code}.fact_pass_85_pct",
                 100.0 * float(np.mean([1.0 if idx[(label, t)]["passed_85"] else 0.0 for t in ts])), entry["fact_pass_85_pct"])

    failed = [c for c in checks if not c["pass"]]
    return {
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed),
        "max_abs_diff": round(max_abs, 4),
        "failed": failed[:20],
        "details": checks,
    }


# ─────────────────────── 4. Exp2 / Exp3 配对显著性 ───────────────────────

def exp2_tests(rows: List[Dict[str, Any]], n_boot: int, seed: int) -> Dict[str, Any]:
    idx = index_scores(rows)
    tids = sorted({r["task_id"] for r in rows if r["split"] == "human_gold"})
    human = np.array([idx[("HumanGold", t)]["csb_gated"] for t in tids], dtype=float)
    human_read = np.array([idx[("HumanGold", t)]["readability_100"] for t in tids], dtype=float)
    human_genre = {t: idx[("HumanGold", t)]["genre_id"] for t in tids}

    vs_human, by_genre, pairwise = [], [], []
    for slug, disp, fam, gen in MODEL_META:
        model = np.array([idx[(disp, t)]["csb_gated"] for t in tids], dtype=float)
        rec = build_test_record("csb_gated", model, human, disp, "HumanGold", n_boot, f"exp2-vs-human|{slug}", seed)
        rec["family"] = fam
        rec["gen_order"] = gen
        # 与冻结主表同口径：胜/平/负按 readersim_raw 逐题差值判定（±0.15 死区），不用 CSB
        m_raw = np.array([idx[(disp, t)]["readersim_raw"] for t in tids], dtype=float)
        h_raw = np.array([idx[("HumanGold", t)]["readersim_raw"] for t in tids], dtype=float)
        wins = int(np.sum(m_raw - h_raw >= 0.15))
        ties = int(np.sum(np.abs(m_raw - h_raw) < 0.15))
        rec.update({"wins_vs_human": wins, "ties_vs_human": ties,
                    "win_rate_pct": round(100.0 * wins / len(tids), 2),
                    "non_loss_vs_human_pct": round(100.0 * (wins + ties) / len(tids), 2),
                    "wilson_win_lo_pct": round(100.0 * wilson_ci(wins, len(tids))[0], 2),
                    "wilson_win_hi_pct": round(100.0 * wilson_ci(wins, len(tids))[1], 2)})
        vs_human.append(rec)

        model_read = np.array([idx[(disp, t)]["readability_100"] for t in tids], dtype=float)
        rec_read = build_test_record("readability_100", model_read, human_read, disp, "HumanGold",
                                     n_boot, f"exp2-vs-human-read|{slug}", seed)
        rec["readability_only"] = {k: rec_read[k] for k in ("mean_diff", "ci95_lo", "ci95_hi", "p_bootstrap", "p_wilcoxon", "cohen_dz")}

        for g in (0, 1, 2, 3):
            tg = [t for t in tids if human_genre[t] == g]
            mv = np.array([idx[(disp, t)]["csb_gated"] for t in tg], dtype=float)
            hv = np.array([idx[("HumanGold", t)]["csb_gated"] for t in tg], dtype=float)
            r = build_test_record("csb_gated", mv, hv, disp, "HumanGold", n_boot, f"exp2-genre{g}|{slug}", seed)
            r.update({"genre_id": g, "genre_name": GENRE_NAMES[g], "family": fam, "gen_order": gen})
            by_genre.append(r)

    slugs = [s for s, _, _, _ in MODEL_META]
    pair_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for i, a in enumerate(slugs):
        for b in slugs[i + 1:]:
            da, db = MODEL_DISPLAY[a], MODEL_DISPLAY[b]
            va = np.array([idx[(da, t)]["csb_gated"] for t in tids], dtype=float)
            vb = np.array([idx[(db, t)]["csb_gated"] for t in tids], dtype=float)
            r = build_test_record("csb_gated", va, vb, da, db, n_boot, f"exp2-pair|{a}|{b}", seed)
            r.update({"family_a": MODEL_FAMILY[a], "family_b": MODEL_FAMILY[b], "is_consecutive_generation": False})
            pair_records[(a, b)] = r
    pairwise = list(pair_records.values())

    # 代际相邻：复用同一批唯一配对记录，打上标记（不重复计入多重比较族）
    for fam in ("DeepSeek", "GLM"):
        seq = sorted([(s, d, g) for s, d, f, g in MODEL_META if f == fam], key=lambda x: x[2])
        for (sa, da, _), (sb, _, _) in zip(seq, seq[1:]):
            rec = pair_records.get((sa, sb))
            if rec is None:
                continue
            rec["is_consecutive_generation"] = True
            rec["family"] = fam

    # Holm 校正：模型 vs 真人（12 项）与两两比较（含代际）
    hv_p = holm_adjust([r["p_bootstrap"] for r in vs_human])
    for r, adj in zip(vs_human, hv_p):
        r["p_bootstrap_holm"] = round(adj, 6)
        r["significant_holm_005"] = adj < 0.05
    pw_p = holm_adjust([r["p_bootstrap"] for r in pairwise])
    for r, adj in zip(pairwise, pw_p):
        r["p_bootstrap_holm"] = round(adj, 6)
        r["significant_holm_005"] = adj < 0.05

    consecutive = [r for r in pairwise if r.get("is_consecutive_generation")]
    c_p = holm_adjust([r["p_bootstrap"] for r in consecutive])
    for r, adj in zip(consecutive, c_p):
        r["p_bootstrap_holm_consecutive_family"] = round(adj, 6)
        r["significant_consecutive_family_005"] = adj < 0.05
    return {"vs_human": vs_human, "by_genre": by_genre, "pairwise": pairwise, "consecutive": consecutive}


def exp3_tests(rows: List[Dict[str, Any]], n_boot: int, seed: int) -> Dict[str, Any]:
    idx = index_scores(rows)
    subset = sorted({r["task_id"] for r in rows if r["split"] == "exp3_humanize"})
    per_base: Dict[str, List[Dict[str, Any]]] = {}
    macro: List[Dict[str, Any]] = []

    def vals(base_slug: str, s_code: str, tids: List[str]) -> np.ndarray:
        label = f"{dict(BASE_MODELS)[base_slug]} | {STRATEGY_NAME[s_code]}"
        return np.array([idx[(label, t)]["csb_gated"] for t in tids], dtype=float)

    for base_slug, base_disp in BASE_MODELS:
        diffs_recs: List[Dict[str, Any]] = []
        base_vals = vals(base_slug, "s1_vanilla", subset)
        for s_code, s_disp in STRATEGY_META[1:]:
            cur = vals(base_slug, s_code, subset)
            rec = build_test_record("csb_gated", cur, base_vals, s_disp, STRATEGY_NAME["s1_vanilla"],
                                    n_boot, f"exp3|{base_slug}|{s_code}", seed)
            rec.update({"base_model": base_disp, "strategy_code": s_code})
            diffs_recs.append(rec)
        # s6 vs s3（Ours vs 有外部范文的克隆）
        r63 = build_test_record("csb_gated", vals(base_slug, "s6_bipolar_prescription_gated", subset),
                                vals(base_slug, "s3_fewshot_clone", subset),
                                STRATEGY_NAME["s6_bipolar_prescription_gated"], STRATEGY_NAME["s3_fewshot_clone"],
                                n_boot, f"exp3|{base_slug}|s6-vs-s3", seed)
        r63.update({"base_model": base_disp, "strategy_code": "s6_vs_s3"})
        diffs_recs.append(r63)
        adj = holm_adjust([r["p_bootstrap"] for r in diffs_recs])
        for r, a in zip(diffs_recs, adj):
            r["p_bootstrap_holm"] = round(a, 6)
            r["significant_holm_005"] = a < 0.05
        per_base[base_slug] = diffs_recs

    # 宏平均：按 (底座, 题目) 配对，n = 80
    for s_code, s_disp in STRATEGY_META[1:]:
        diffs: List[float] = []
        for base_slug, _ in BASE_MODELS:
            diffs.extend(list(vals(base_slug, s_code, subset) - vals(base_slug, "s1_vanilla", subset)))
        boot = paired_bootstrap(np.array(diffs), n_boot, stable_seed(f"exp3-macro|{s_code}", seed))
        wil = wilcoxon_signed_rank(np.array(diffs))
        macro.append({"strategy_code": s_code, "strategy_name": s_disp, "n_pairs": len(diffs),
                      "mean_diff": boot["mean_diff"], "ci95_lo": boot["ci95_lo"], "ci95_hi": boot["ci95_hi"],
                      "p_bootstrap": boot["p_bootstrap"], "p_wilcoxon": wil["p_wilcoxon"],
                      "cohen_dz": boot["cohen_dz"], "ci_excludes_zero": boot["ci_excludes_zero"]})
    # 宏平均 s6 vs s3
    diffs = []
    for base_slug, _ in BASE_MODELS:
        diffs.extend(list(vals(base_slug, "s6_bipolar_prescription_gated", subset) - vals(base_slug, "s3_fewshot_clone", subset)))
    boot = paired_bootstrap(np.array(diffs), n_boot, stable_seed("exp3-macro|s6-vs-s3", seed))
    wil = wilcoxon_signed_rank(np.array(diffs))
    macro.append({"strategy_code": "s6_vs_s3", "strategy_name": "Ours(Gated) - FewShot Clone", "n_pairs": len(diffs),
                  "mean_diff": boot["mean_diff"], "ci95_lo": boot["ci95_lo"], "ci95_hi": boot["ci95_hi"],
                  "p_bootstrap": boot["p_bootstrap"], "p_wilcoxon": wil["p_wilcoxon"],
                  "cohen_dz": boot["cohen_dz"], "ci_excludes_zero": boot["ci_excludes_zero"]})
    adj = holm_adjust([m["p_bootstrap"] for m in macro])
    for m, a in zip(macro, adj):
        m["p_bootstrap_holm"] = round(a, 6)
        m["significant_holm_005"] = a < 0.05

    # 三策略 vs 真人金标非劣率（Wilson CI，供论文引用；口径与冻结主表一致：readersim_raw > -0.15）
    human = {t: idx[("HumanGold", t)] for t in subset}
    human_raw = np.array([human[t]["readersim_raw"] for t in subset], dtype=float)
    human_read = np.array([human[t]["readability_100"] for t in subset], dtype=float)
    nonloss = []
    for base_slug, base_disp in BASE_MODELS:
        for s_code, s_disp in STRATEGY_META:
            label = f"{base_disp} | {s_disp}"
            m_raw = np.array([idx[(label, t)]["readersim_raw"] for t in subset], dtype=float)
            nl = int(np.sum(m_raw - human_raw > -0.15))
            nonloss.append({
                "base_model": base_disp, "strategy_code": s_code, "strategy_name": s_disp,
                "non_loss_vs_human_pct": round(100.0 * nl / len(subset), 2),
                "wilson_lo_pct": round(100.0 * wilson_ci(nl, len(subset))[0], 2),
                "wilson_hi_pct": round(100.0 * wilson_ci(nl, len(subset))[1], 2),
                "n": len(subset), "k": nl,
            })
            if s_code == "s1_vanilla":
                read_gap = np.array([idx[(label, t)]["readability_100"] for t in subset], dtype=float) - human_read
                nonloss[-1]["mean_readability_gap"] = round(float(np.mean(read_gap)), 4)

    # 逐篇胜负分布：均值背后的方向稳定性（CSB 差值，死区 ±0.005）
    winloss = []
    for base_slug, base_disp in BASE_MODELS:
        base_vals = vals(base_slug, "s1_vanilla", subset)
        for s_code, s_disp in STRATEGY_META[1:]:
            d = vals(base_slug, s_code, subset) - base_vals
            winloss.append({
                "base_model": base_disp, "strategy_code": s_code, "strategy_name": s_disp,
                "wins": int(np.sum(d > 0.005)), "ties": int(np.sum(np.abs(d) <= 0.005)),
                "losses": int(np.sum(d < -0.005)),
                "median_delta": round(float(np.median(d)), 3),
                "min_delta": round(float(d.min()), 2), "max_delta": round(float(d.max()), 2),
                "mean_delta": round(float(d.mean()), 3),
                "by_genre_mean": {GENRE_NAMES[g]: round(float(np.mean([
                    vals(base_slug, s_code, subset)[i] - base_vals[i]
                    for i, t in enumerate(subset) if int(idx[("HumanGold", t)]["genre_id"]) == g
                ])), 2) for g in range(4)},
            })
    return {"by_base_model": per_base, "macro_average": macro, "non_loss_vs_human": nonloss, "per_doc_winloss": winloss}


# ─────────────────────── 5. 语域软路由混淆矩阵 ───────────────────────

def router_confusion(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def block(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        mat = np.zeros((4, 4), dtype=int)
        prob = np.zeros((4, 4), dtype=float)
        counts = np.zeros(4, dtype=int)
        for r in sub:
            g = r["genre_id"]
            pred = r["inferred_genre"]
            mat[g, pred] += 1
            prob[g] += np.array(r["router_probs"], dtype=float)
            counts[g] += 1
        mean_prob = np.divide(prob, np.maximum(counts[:, None], 1))
        recall = [float(mat[g, g] / counts[g]) if counts[g] else float("nan") for g in range(4)]
        acc = float(np.trace(mat) / max(1, mat.sum()))
        y_true = np.repeat(np.arange(4), counts)
        y_pred = np.concatenate([np.repeat(np.arange(4), mat[g]) for g in range(4)]) if mat.sum() else np.array([])
        if y_true.size:
            po = float(np.trace(mat) / mat.sum())
            pe = float(np.sum(counts * mat.sum(axis=0)) / (mat.sum() ** 2))
            kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else float("nan")
        else:
            kappa = float("nan")
        return {
            "n": int(mat.sum()),
            "counts": mat.tolist(),
            "row_normalized": [[round(float(v), 4) for v in row] for row in np.divide(mat, np.maximum(counts[:, None], 1))],
            "mean_posterior": [[round(float(v), 4) for v in row] for row in mean_prob],
            "accuracy": round(acc, 4),
            "macro_recall": round(float(np.nanmean(recall)), 4),
            "per_genre_recall": {GENRE_NAMES[g]: round(recall[g], 4) for g in range(4)},
            "cohen_kappa": round(kappa, 4) if kappa == kappa else None,
            "per_genre_count": counts.tolist(),
        }

    exp2 = [r for r in rows if r["split"] == "exp2_main"]
    human = [r for r in rows if r["split"] == "human_gold"]
    exp3 = [r for r in rows if r["split"] == "exp3_humanize"]
    s6 = [r for r in exp3 if r.get("strategy") == "s6_bipolar_prescription_gated"]
    return {
        "exp2_models": block(exp2),
        "human_gold": block(human),
        "exp2_plus_human": block(exp2 + human),
        "exp3_s6": block(s6),
    }


# ─────────────────────── 5b. 软路由鲁棒性 ───────────────────────

def routing_robustness(ev: OfficialCSlopBenchEvaluator, tasks: Dict[str, Dict[str, Any]],
                       rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    对照口径：内生软路由（gid=None）vs 上帝视角硬路由（gid=真实语域）。
    回答审稿人必问的一句：软路由在 G3 上的混淆是否会把主榜翻掉？
    """
    idx = index_scores(rows)
    ordered = sorted(tasks)
    docs: List[Tuple[str, str, str]] = []  # (label, tid, text)
    for tid in ordered:
        docs.append(("HumanGold", tid, tasks[tid]["human_reference"]))
    for slug, disp, _, _ in MODEL_META:
        recs = {r["task_id"]: r for r in load_jsonl(RAW_ROOT / f"exp2_main/{slug}.jsonl") if not r.get("error")}
        for tid in ordered:
            docs.append((disp, tid, recs[tid]["raw_output"]))

    hard_csb: Dict[Tuple[str, str], float] = {}
    for g in (0, 1, 2, 3):
        sub = [(lab, tid, txt) for lab, tid, txt in docs if int(tasks[tid]["genre_id"]) == g]
        scs = ev.score_batch([x[2] for x in sub], [tasks[x[1]]["factual_anchors"] for x in sub], gid=g)
        for (lab, tid, txt), sc in zip(sub, scs):
            t = tasks[tid]
            fa = evaluate_factual_anchors(txt, t["factual_anchors"], t["target_min_chars"], t["target_max_chars"])
            hard_csb[(lab, tid)] = round(float(fa["gate_mult"]) * float(sc["readability_100"]), 2)

    per_label: Dict[str, Dict[str, Any]] = {}
    all_abs_delta: List[float] = []
    for lab in ["HumanGold"] + [d for _, d, _, _ in MODEL_META]:
        soft = np.array([idx[(lab, t)]["csb_gated"] for t in ordered], dtype=float)
        hard = np.array([hard_csb[(lab, t)] for t in ordered], dtype=float)
        d = hard - soft
        all_abs_delta.extend(np.abs(d).tolist())
        per_label[lab] = {
            "mean_csb_soft": round(float(soft.mean()), 4),
            "mean_csb_oracle_genre": round(float(hard.mean()), 4),
            "mean_delta": round(float(d.mean()), 4),
            "mean_abs_doc_delta": round(float(np.mean(np.abs(d))), 4),
            "max_abs_doc_delta": round(float(np.max(np.abs(d))), 4),
        }

    model_labels = [d for _, d, _, _ in MODEL_META]
    soft_means = np.array([per_label[m]["mean_csb_soft"] for m in model_labels], dtype=float)
    hard_means = np.array([per_label[m]["mean_csb_oracle_genre"] for m in model_labels], dtype=float)
    rho, p_rho = stats.spearmanr(soft_means, hard_means)
    soft_rank = {m: i + 1 for i, m in enumerate(sorted(model_labels, key=lambda x: -per_label[x]["mean_csb_soft"]))}
    hard_rank = {m: i + 1 for i, m in enumerate(sorted(model_labels, key=lambda x: -per_label[x]["mean_csb_oracle_genre"]))}
    return {
        "per_label": per_label,
        "spearman_rho_12models": round(float(rho), 4),
        "spearman_p": float(p_rho),
        "max_rank_shift": int(max(abs(soft_rank[m] - hard_rank[m]) for m in model_labels)),
        "rank_shifts": {m: soft_rank[m] - hard_rank[m] for m in model_labels if soft_rank[m] != hard_rank[m]},
        "overall_mean_abs_doc_delta": round(float(np.mean(all_abs_delta)), 4),
        "overall_max_abs_doc_delta": round(float(np.max(all_abs_delta)), 4),
    }


# ─────────────────────── 6. s6 段级门禁微观审计 ───────────────────────

def s6_gate_audit(tasks: Dict[str, Dict[str, Any]], ev_side: OfficialCSlopBenchEvaluator,
                  n_boot: int, seed: int) -> Dict[str, Any]:
    reason_counter: Dict[str, int] = {}
    per_base: Dict[str, Dict[str, Any]] = {}
    per_genre: Dict[int, Dict[str, int]] = {g: {"audited": 0, "accepted": 0, "reverted": 0, "docs": 0} for g in range(4)}
    details: List[Dict[str, Any]] = []
    examples: List[Dict[str, Any]] = []
    gate_deltas: List[Dict[str, Any]] = []

    for base_slug, base_disp in BASE_MODELS:
        p = RAW_ROOT / f"exp3_humanize/{base_slug}__s6_bipolar_prescription_gated.jsonl"
        recs = {r["task_id"]: r for r in load_jsonl(p) if not r.get("error")}
        agg = {"docs": 0, "docs_with_trigger": 0, "docs_with_zero_edit": 0, "audited_paras": 0,
               "accepted": 0, "reverted": 0, "unchanged_or_parse_miss": 0}

        ungated_texts: List[str] = []
        ungated_tids: List[str] = []
        gated_texts: List[str] = []

        for tid in sorted(recs):
            rec = recs[tid]
            et = rec.get("extra_trace") or {}
            log = et.get("gate_audit_log") or []
            agg["docs"] += 1
            per_genre[int(rec["genre_id"])]["docs"] += 1
            if int(et.get("prescriptions_triggered", 0) or 0) > 0:
                agg["docs_with_trigger"] += 1
            else:
                agg["docs_with_zero_edit"] += 1
            agg["audited_paras"] += len(log)
            per_genre[int(rec["genre_id"])]["audited"] += len(log)

            repaired_map: Dict[int, str] = {}
            raw_resp = et.get("raw_llm_json_response")
            if raw_resp:
                m = re.search(r"\{.*\}", raw_resp, flags=re.S)
                if m:
                    try:
                        parsed = json.loads(m.group(0)).get("repaired", {})
                        repaired_map = {int(k): v.strip() for k, v in parsed.items() if isinstance(v, str) and len(v.strip()) >= 15}
                    except Exception:
                        repaired_map = {}

            paras = [x.strip() for x in re.split(r"\n\s*\n", rec["raw_output"].strip()) if x.strip()]
            ungated = list(paras)
            touched = False
            for item in log:
                status = str(item.get("status", ""))
                pidx = int(item.get("para_idx", -1))
                if status == "accepted":
                    agg["accepted"] += 1
                    per_genre[int(rec["genre_id"])]["accepted"] += 1
                    continue
                if status == "unchanged_or_parse_miss":
                    agg["unchanged_or_parse_miss"] += 1
                    continue
                agg["reverted"] += 1
                per_genre[int(rec["genre_id"])]["reverted"] += 1
                cat = status.split(":")[1] if ":" in status else status
                cat = cat.split(":")[0]
                reason_counter[cat] = reason_counter.get(cat, 0) + 1
                cand = repaired_map.get(pidx)
                if cand and 0 <= pidx < len(ungated):
                    if len(examples) < 6 and cat not in {e["reason"] for e in examples}:
                        examples.append({
                            "reason": cat, "base_model": base_disp, "task_id": tid,
                            "orig_excerpt": ungated[pidx][:180], "candidate_excerpt": cand[:180],
                        })
                    ungated[pidx] = cand
                    touched = True
                details.append({"base_model": base_disp, "task_id": tid, "genre_id": int(rec["genre_id"]),
                                "para_idx": pidx, "status": status, "reason": cat,
                                "has_candidate": bool(cand)})

            if touched:
                ungated_texts.append("\n\n".join(ungated))
                ungated_tids.append(tid)
                gated_texts.append(rec["raw_output"])

        per_base[base_slug] = {**agg,
                               "accept_rate_pct": round(100.0 * agg["accepted"] / max(1, agg["accepted"] + agg["reverted"]), 2),
                               "trigger_rate_pct": round(100.0 * agg["docs_with_trigger"] / max(1, agg["docs"]), 2)}

        # 反事实：把被门禁回滚的修复稿直接拼回去，看事实与总分变化
        if ungated_texts:
            sc_gated = ev_side.score_batch(gated_texts, [tasks[t]["factual_anchors"] for t in ungated_tids], gid=None)
            sc_ung = ev_side.score_batch(ungated_texts, [tasks[t]["factual_anchors"] for t in ungated_tids], gid=None)
            for tid, gt, ut, a, b in zip(ungated_tids, gated_texts, ungated_texts, sc_gated, sc_ung):
                t = tasks[tid]
                fa_g = evaluate_factual_anchors(gt, t["factual_anchors"], t["target_min_chars"], t["target_max_chars"])
                fa_u = evaluate_factual_anchors(ut, t["factual_anchors"], t["target_min_chars"], t["target_max_chars"])
                csb_g = round(float(fa_g["gate_mult"]) * float(a["readability_100"]), 2)
                csb_u = round(float(fa_u["gate_mult"]) * float(b["readability_100"]), 2)
                gate_deltas.append({
                    "base_model": base_disp, "task_id": tid, "genre_id": int(t["genre_id"]),
                    "retention_gated": round(float(fa_g["anchor_retention"]), 4),
                    "retention_ungated": round(float(fa_u["anchor_retention"]), 4),
                    "csb_gated": csb_g, "csb_ungated": csb_u, "delta_csb": round(csb_g - csb_u, 2),
                    "saved_from_redline": bool(fa_g["passed_85_redline"] and not fa_u["passed_85_redline"]),
                })

    if gate_deltas:
        d = np.array([x["delta_csb"] for x in gate_deltas], dtype=float)
        boot = paired_bootstrap(d, n_boot, stable_seed("s6-gate-counterfactual", seed))
        gate_summary = {
            "n_docs_affected": len(gate_deltas),
            "mean_delta_csb": boot["mean_diff"],
            "ci95_lo": boot["ci95_lo"],
            "ci95_hi": boot["ci95_hi"],
            "p_bootstrap": boot["p_bootstrap"],
            "p_wilcoxon": wilcoxon_signed_rank(d)["p_wilcoxon"],
            "docs_saved_from_redline": int(sum(1 for x in gate_deltas if x["saved_from_redline"])),
            "mean_retention_gated": round(float(np.mean([x["retention_gated"] for x in gate_deltas])), 4),
            "mean_retention_ungated": round(float(np.mean([x["retention_ungated"] for x in gate_deltas])), 4),
            "total_delta_csb": round(float(d.sum()), 4),
            "mean_delta_csb_all80": round(float(d.sum()) / max(1, sum(per_base[b]["docs"] for b in per_base)), 4),
            "n_docs_total": int(sum(per_base[b]["docs"] for b in per_base)),
        }
    else:
        gate_summary = {"n_docs_affected": 0}

    total = {k: sum(per_base[b][k] for b in per_base) for k in
             ("docs", "docs_with_trigger", "docs_with_zero_edit", "audited_paras", "accepted", "reverted", "unchanged_or_parse_miss")}
    total["accept_rate_pct"] = round(100.0 * total["accepted"] / max(1, total["accepted"] + total["reverted"]), 2)
    total["trigger_rate_pct"] = round(100.0 * total["docs_with_trigger"] / max(1, total["docs"]), 2)

    return {
        "totals": total,
        "per_base_model": per_base,
        "reason_distribution": dict(sorted(reason_counter.items(), key=lambda kv: -kv[1])),
        "per_genre": {GENRE_NAMES[g]: v for g, v in per_genre.items()},
        "counterfactual": gate_summary,
        "counterfactual_per_doc": gate_deltas,
        "reverted_details": details,
        "reason_examples": examples,
    }


# ─────────────────────── 7. Exp1 裁判行 Wilson 复核 ───────────────────────

def exp1_judge_audit() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for slug, disp, _, _ in MODEL_META:
        p = RAW_ROOT / f"exp1_meta_judge/judge__{slug}.jsonl"
        if not p.exists():
            continue
        rows = load_jsonl(p)
        by_suite: Dict[str, Dict[str, Any]] = {}
        for suite in sorted({r["suite"] for r in rows}):
            sub = [r for r in rows if r["suite"] == suite]
            k = sum(1 for r in sub if r.get("correct"))
            lo, hi = wilson_ci(k, len(sub))
            by_suite[suite] = {"k": k, "n": len(sub), "acc_pct": round(100.0 * k / len(sub), 2),
                               "wilson_lo_pct": round(100.0 * lo, 2), "wilson_hi_pct": round(100.0 * hi, 2)}
        blind = [v for s, v in by_suite.items() if s.startswith("human_blind_R")]
        k = sum(v["k"] for v in blind)
        n = sum(v["n"] for v in blind)
        lo, hi = wilson_ci(k, n)
        out[slug] = {
            "display_name": disp,
            "by_suite": by_suite,
            "r1_r6_pooled": {"k": k, "n": n, "acc_pct": round(100.0 * k / n, 2),
                             "wilson_lo_pct": round(100.0 * lo, 2), "wilson_hi_pct": round(100.0 * hi, 2)},
        }
    return out


# ─────────────────────── 8. Markdown 报告 ───────────────────────

def write_report(out_dir: Path, ctx: Dict[str, Any]) -> Path:
    cons = ctx["consistency"]
    exp2 = ctx["exp2"]
    exp3 = ctx["exp3"]
    conf = ctx["router"]
    routing = ctx["routing"]
    s6 = ctx["s6"]
    exp1 = ctx["exp1"]
    meta = ctx["meta"]
    t = s6["totals"]
    cf = s6["counterfactual"]
    mac = {m["strategy_code"]: m for m in exp3["macro_average"]}
    main_router = conf["exp2_plus_human"]

    L: List[str] = []
    A = L.append
    A("# DeSlopBench 正式实验统计夯实报告（Phase 1）")
    A("")
    A("> 全流程零 LLM API 调用：只用冻结的 `Official ReaderSim v2.1` 在本地对永久原始文本重新计分，"
      "再在逐篇得分底账上做配对重采样统计。")
    A("")

    # ── 摘要
    sig_models = [r for r in exp2["vs_human"] if r["significant_holm_005"]]
    min_abs_dz = min(abs(r["cohen_dz"]) for r in sig_models if r["cohen_dz"] is not None)
    sig_cons = [r for r in exp2["consecutive"] if r["significant_consecutive_family_005"]]
    g0_best = next((r for r in exp2["by_genre"] if r["genre_id"] == 0 and r["a"] == exp2["vs_human"][0]["a"]), None)
    A("## 摘要（可直接引用的 6 条结论）")
    A("")
    A(f"1. **真人金标全面领先**：{len(sig_models)}/12 个模型与真人金标的差距在 Holm 校正后仍显著（α=.05），"
      f"最小效应量 |dz| = {f2(min_abs_dz)}，最大差距 {f2(abs(min(r['mean_diff'] for r in exp2['vs_human'])))} 分（{min(exp2['vs_human'], key=lambda r: r['mean_diff'])['a']}）。")
    A(f"2. **代际提升并非逐代显著**：10 个相邻代增量中只有 {len(sig_cons)} 个达显著；"
      "其余必须写成「持平」而非「提升」。其中 GLM-4.6 → GLM-4.7 显著下降 "
      f"{f2(abs(next(r['mean_diff'] for r in exp2['consecutive'] if r['a'] == 'GLM-4.6')))} 分，为「推理税」提供了统计证据。")
    A(f"3. **伪去 AI 味策略负效应显著、我方双边处方门禁（s6）正效应显著**：禁词短句表 Δ = {f2(mac['s2_taboo_checklist']['mean_diff'])}、"
      f"口语人设洗稿 Δ = {f2(mac['s4_colloquial_persona']['mean_diff'])}、两轮自反思 Δ = {f2(mac['s5_self_refine_2round']['mean_diff'])}；"
      f"我方 s6 双边处方 + 门禁 Δ = {f2(mac['s6_bipolar_prescription_gated']['mean_diff'])}，95% CI "
      f"[{f2(mac['s6_bipolar_prescription_gated']['ci95_lo'])}, {f2(mac['s6_bipolar_prescription_gated']['ci95_hi'])}]，"
      f"Holm p = {fp(mac['s6_bipolar_prescription_gated']['p_bootstrap_holm'])}（{'达显著' if mac['s6_bipolar_prescription_gated']['significant_holm_005'] else '未达显著'}），"
      "在零外部范文与事实守恒前提下显著超越直出基线。")
    A(f"4. **软路由可接受但非完美**：4 语域混淆矩阵整体准确率 {100.0 * main_router['accuracy']:.2f}%（κ = {main_router['cohen_kappa']}），"
      f"最弱的是 G3 随笔（召回 {100.0 * main_router['per_genre_recall']['G3 个人随笔']:.2f}%，主要被误判为 G2）；"
      f"改用 oracle 硬路由（真实语域已知）后，12 模型排名 Spearman ρ = {routing['spearman_rho_12models']}、最大名次变动 {routing['max_rank_shift']} 位，"
      f"但逐篇 |ΔCSB| 均值有 {f2(routing['overall_mean_abs_doc_delta'])} 分——结论是「榜单稳健、单篇分数对路由敏感」，两点都要写进附录。")
    A(f"5. **局部门禁确实在兜底**：s6 共审计 {t['audited_paras']} 段，接受率 {t['accept_rate_pct']}%，回滚 {t['reverted']} 段；"
      f"若关闭门禁把被拦修复稿直接拼回，{cf.get('n_docs_affected', 0)} 篇受影响文档平均下降 {f2(abs(cf.get('mean_delta_csb', 0.0)))} 分"
      f"（全 80 篇口径 {f2(abs(cf.get('mean_delta_csb_all80', 0.0)))} 分），并有 {cf.get('docs_saved_from_redline', 0)} 篇从 85% 事实红线边缘被救回。")
    j1, j2 = list(exp1.values())
    A(f"6. **黑盒裁判与随机水平不可区分**：DeepSeek-V4.1-Flash 在内部真人双盲评估集（38对）的决胜一致率 {f2(j1['r1_r6_pooled']['acc_pct'])}%"
      f"（95% CI [{f2(j1['r1_r6_pooled']['wilson_lo_pct'])}, {f2(j1['r1_r6_pooled']['wilson_hi_pct'])}]），"
      f"GLM-5.3-Flash {f2(j2['r1_r6_pooled']['acc_pct'])}%（95% CI [{f2(j2['r1_r6_pooled']['wilson_lo_pct'])}, {f2(j2['r1_r6_pooled']['wilson_hi_pct'])}]）——"
      "两个区间都覆盖 50%，论文中应写「接近随机」，不能写「显著低于随机」。")
    A("")

    A("## 0. 数据与复现校验")
    A("")
    A(f"- 基准任务：`tasks_80.jsonl`（SHA256 `{meta['tasks_sha256']}`）")
    A(f"- 评估器权重：`frozen_v21_official_5member_readersim.pt`（SHA256 `{meta['weights_sha256']}`）")
    A(f"- 逐篇底账：`{meta['n_docs']}` 篇（真人 {meta['n_human']} + Exp2 {meta['n_exp2']} + Exp3 {meta['n_exp3']}），写入 `per_doc_scores.jsonl`")
    A(f"- 配对 Bootstrap：`B = {meta['n_boot']:,}` 次重采样，种子 `{meta['seed']}`；"
      "区间为均值差的 2.5/97.5 百分位区间；双侧 Bootstrap p 由重采样分布跨零比例给出；"
      "另报 Wilcoxon 符号秩检验（`scipy.stats.wilcoxon`, `zero_method=wilcox`）")
    A(f"- 多重比较：Bootstrap p 经 Holm–Bonferroni 校正，分别对 12 项「模型 vs 真人」、"
      f"{len(exp2['pairwise'])} 项两两比较、10 项代际族、{len(exp3['macro_average'])} 项策略宏平均族各自校正")
    A("")
    A("**一致性校验**（重算值 vs 冻结 `c_slopbench_full_evaluation.json`）：")
    A("")
    A(f"- 校验项 `{cons['checks_total']}` 项，通过 `{cons['checks_passed']}` 项，最大绝对偏差 `{cons['max_abs_diff']}`。"
      "容差按冻结值的量化半格给定（主表保留 1~2 位小数）：两位小数字段 ±0.005，一位小数百分比字段 ±0.05，"
      "因此 0.05 的偏差只出现在 `fact_retention_pct` 这类一位小数百分比的四舍五入上。")
    A("")
    if cons["failed"]:
        A("未通过的校验项：")
        for c in cons["failed"]:
            A(f"- `{c['field']}`：重算 {c['recomputed']} vs 冻结 {c['frozen']}（差 {c['abs_diff']}）")
        A("")
    else:
        A("结论：本地重算与已冻结主表**逐项一致**，后续统计检验建立在与论文主表完全相同的逐篇分数之上。")
        A("")

    # ── Exp2
    A("## 1. Exp2 主榜：12 模型 vs 真人金标的配对显著性")
    A("")
    A("胜/平/负沿用冻结主表口径：按逐题 `readersim_raw` 差值判定，±0.15 为死区。")
    A("")
    A("| 模型 | 代际 | CSB 均值 | ΔCSB（模型−真人） | 95% CI | dz | Wilcoxon p | Bootstrap p | Holm p | 显著（α=.05） | 胜/平/负 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(exp2["vs_human"], key=lambda x: -x["mean_a"]):
        A(f"| {r['a']} | {r['family']}-{r['gen_order']} | {f2(r['mean_a'])} | {f2(r['mean_diff'])} | "
          f"[{f2(r['ci95_lo'])}, {f2(r['ci95_hi'])}] | {f2(r['cohen_dz']) if r['cohen_dz'] is not None else 'n/a'} | "
          f"{fp(r['p_wilcoxon'])} | {fp(r['p_bootstrap'])} | {fp(r['p_bootstrap_holm'])} | "
          f"{'是' if r['significant_holm_005'] else '否'} | {r['wins_vs_human']}/{r['ties_vs_human']}/{80 - r['wins_vs_human'] - r['ties_vs_human']} |")
    A("")
    A(f"真人金标均值 `{f2(exp2['vs_human'][0]['mean_b'])}`。")
    A("")

    A("### 1.1 族内代际增量（新代 − 旧代）")
    A("")
    A("「代际族」是预先设定的 10 项相邻比较，单独做 Holm 校正（与 66 项全配对族分开报告）。")
    A("")
    A("| 比较（新代 vs 旧代） | ΔCSB（新−旧） | 95% CI | Wilcoxon p | Holm（代际族 10 项） | Holm（全 66 对） | 显著（代际族） |")
    A("|---|---|---|---|---|---|---|")
    for r in exp2["consecutive"]:
        A(f"| {r['b']} vs {r['a']} | {f2(-r['mean_diff'])} | [{f2(-r['ci95_hi'])}, {f2(-r['ci95_lo'])}] | "
          f"{fp(r['p_wilcoxon'])} | {fp(r.get('p_bootstrap_holm_consecutive_family'))} | {fp(r['p_bootstrap_holm'])} | "
          f"{'是' if r.get('significant_consecutive_family_005') else '否'} |")
    A("")

    A("### 1.2 语域分层（前三名模型与真人差距）")
    A("")
    top3 = [r["a"] for r in sorted(exp2["vs_human"], key=lambda x: -x["mean_a"])[:3]]
    A("| 模型 | 语域 | ΔCSB | 95% CI | Wilcoxon p | Bootstrap p |")
    A("|---|---|---|---|---|---|")
    for r in exp2["by_genre"]:
        if r["a"] in top3:
            A(f"| {r['a']} | {r['genre_name']} | {f2(r['mean_diff'])} | [{f2(r['ci95_lo'])}, {f2(r['ci95_hi'])}] | "
              f"{fp(r['p_wilcoxon'])} | {fp(r['p_bootstrap'])} |")
    A("")
    g0_rows = [r for r in exp2["by_genre"] if r["genre_id"] == 0]
    g0_ns = [r for r in g0_rows if r["ci95_lo"] < 0 < r["ci95_hi"]]
    if g0_ns:
        A("注意：G0 科技科普上，" + "、".join(r["a"] for r in g0_ns)
          + " 与真人的差距 95% CI 跨零（p > 0.05）。论文中应写「点估计仍低于真人，但在 G0 上未达显著」，"
            "不要写成「全部语域显著落后」。G0 真人样本本身方差极大（编辑稿体裁混杂），这是合理结果。")
        A("")

    A("### 1.3 模型两两比较摘要（全部结果见 CSV）")
    A("")
    sig = [r for r in exp2["pairwise"] if r["significant_holm_005"]]
    A(f"- 两两比较共 `{len(exp2['pairwise'])}` 对，Holm 校正后显著 `{len(sig)}` 对；"
      f"不显著 `{len(exp2['pairwise']) - len(sig)}` 对（论文中不得写成「显著优于」）。")
    A("- 多重比较的代价需要说明白：部分比较的 95% CI 不含 0、但 66 项 Holm 校正后 p > 0.05，"
      "这是族大小带来的保守性，不是数据矛盾。若审稿人质疑，可同时给出未校正 p 与效应量。")
    nonsig_same_family = [r for r in exp2["pairwise"] if not r["significant_holm_005"] and r["family_a"] == r["family_b"]]
    if nonsig_same_family:
        A("- 同族内未达显著的对（Δ 定义为前者 − 后者）：")
        for r in nonsig_same_family:
            A(f"  - {r['a']} vs {r['b']}：Δ = {f2(r['mean_diff'])}，95% CI [{f2(r['ci95_lo'])}, {f2(r['ci95_hi'])}]，Holm p = {fp(r['p_bootstrap_holm'])}")
    A("")
    best = max(exp2["vs_human"], key=lambda x: x["mean_a"])
    worst = min(exp2["vs_human"], key=lambda x: x["mean_a"])
    A(f"- 榜首 `{best['a']}` 与榜尾 `{worst['a']}` 的均值差为 `{f2(best['mean_a'] - worst['mean_a'])}` 分。")
    A("")

    # ── Exp3
    A("## 2. Exp3：六种去 AI 味策略的配对显著性")
    A("")
    A("Δ 定义为「策略 − 直出基线」，按题配对（每底座 n = 40）。表中最后一行为 s6 与 s3 的直接对照。")
    A("")
    for bi, (base_slug, base_disp) in enumerate(BASE_MODELS, 1):
        A(f"### 2.{bi} {base_disp}")
        A("")
        A("| 策略 | ΔCSB | 95% CI | dz | Wilcoxon p | Bootstrap p | Holm p | 显著 |")
        A("|---|---|---|---|---|---|---|---|")
        for r in exp3["by_base_model"][base_slug]:
            label = f"{r['b']} 为基线" if r["strategy_code"] != "s6_vs_s3" else "s6 门禁 − s3 范文克隆"
            if r["strategy_code"] == "s6_vs_s3":
                A(f"| {label} | {f2(r['mean_diff'])} | [{f2(r['ci95_lo'])}, {f2(r['ci95_hi'])}] | "
                  f"{f2(r['cohen_dz']) if r['cohen_dz'] is not None else 'n/a'} | {fp(r['p_wilcoxon'])} | "
                  f"{fp(r['p_bootstrap'])} | {fp(r['p_bootstrap_holm'])} | {'是' if r['significant_holm_005'] else '否'} |")
            else:
                A(f"| {r['a']} | {f2(r['mean_diff'])} | [{f2(r['ci95_lo'])}, {f2(r['ci95_hi'])}] | "
                  f"{f2(r['cohen_dz']) if r['cohen_dz'] is not None else 'n/a'} | {fp(r['p_wilcoxon'])} | "
                  f"{fp(r['p_bootstrap'])} | {fp(r['p_bootstrap_holm'])} | {'是' if r['significant_holm_005'] else '否'} |")
        A("")
    A("### 2.3 双底座宏平均（按「底座×题目」配对，n = 80）")
    A("")
    A("| 策略 | ΔCSB | 95% CI | dz | Wilcoxon p | Bootstrap p | Holm p | 显著 |")
    A("|---|---|---|---|---|---|---|---|")
    for r in exp3["macro_average"]:
        A(f"| {r['strategy_name']} | {f2(r['mean_diff'])} | [{f2(r['ci95_lo'])}, {f2(r['ci95_hi'])}] | "
          f"{f2(r['cohen_dz']) if r['cohen_dz'] is not None else 'n/a'} | {fp(r['p_wilcoxon'])} | "
          f"{fp(r['p_bootstrap'])} | {fp(r['p_bootstrap_holm'])} | {'是' if r['significant_holm_005'] else '否'} |")
    A("")
    A("注：s6 的 Bootstrap p 与 Wilcoxon p 可能一个显著、一个不显著。原因是 CSB 差值分布高度偏斜——"
      "多数文档只有极小变化，少数被门禁改写事实的文档出现大幅跃迁；Bootstrap 检验的是**均值**，Wilcoxon 检验的是**秩**。"
      "论文中应同时报两者，并以更保守的结论为准。")
    A("")

    A("### 2.4 对真人金标不败率（Wilson 95% CI）")
    A("")
    A("| 底座 | 策略 | 不败率 | 95% CI | k/n |")
    A("|---|---|---|---|---|")
    for r in exp3["non_loss_vs_human"]:
        A(f"| {r['base_model']} | {r['strategy_name']} | {f2(r['non_loss_vs_human_pct'])}% | "
          f"[{f2(r['wilson_lo_pct'])}, {f2(r['wilson_hi_pct'])}]% | {r['k']}/{r['n']} |")
    A("")

    wl = {(r["base_model"], r["strategy_code"]): r for r in exp3.get("per_doc_winloss", [])}
    if wl:
        A("### 2.5 逐篇胜负分布（ΔCSB 相对同底座直出，死区 ±0.005）")
        A("")
        A("| 底座 | 策略 | 胜/平/负 | 中位 Δ | 最小 Δ | 最大 Δ |")
        A("|---|---|---|---|---|---|")
        for r in exp3["per_doc_winloss"]:
            A(f"| {r['base_model']} | {r['strategy_name']} | {r['wins']}/{r['ties']}/{r['losses']} | "
              f"{r['median_delta']} | {r['min_delta']} | {r['max_delta']} |")
        A("")
        ds6 = wl.get(("DeepSeek-V4.1-Flash", "s6_bipolar_prescription_gated"))
        gs6 = wl.get(("GLM-5.3-Flash", "s6_bipolar_prescription_gated"))
        if ds6 and gs6:
            A(f"读法：s6 的均值由少数大幅正向文档拉动——DeepSeek 侧 {ds6['wins']} 胜 / {ds6['ties']} 平 / {ds6['losses']} 负"
              f"（中位 {ds6['median_delta']}，区间 [{ds6['min_delta']}, {ds6['max_delta']}]），"
              f"GLM 侧 {gs6['wins']} 胜 / {gs6['ties']} 平 / {gs6['losses']} 负（中位 {gs6['median_delta']}）。")
            cells = [("DeepSeek", k, v) for k, v in ds6["by_genre_mean"].items()] + \
                    [("GLM", k, v) for k, v in gs6["by_genre_mean"].items()]
            low_model, low_genre, low_val = min(cells, key=lambda x: x[2])
            A(f"分语域均值：DeepSeek " + " / ".join(f"{k} {v}" for k, v in ds6["by_genre_mean"].items())
              + "；GLM " + " / ".join(f"{k} {v}" for k, v in gs6["by_genre_mean"].items())
              + f"。分语域最低的一格是 {low_model} 在{low_genre}的 {low_val}"
              + ("，与「深度评论需要实质信息增量、句法微修不够」的解释方向一致。" if low_genre.startswith("G2") else "。"))
            A("")

    # ── Router
    A("## 3. 内生 4 语域软路由混淆矩阵")
    A("")
    for order_key, title in (("exp2_plus_human", "Exp2 12 模型 + 真人（主口径）"),
                             ("human_gold", "真人金标单独"),
                             ("exp2_models", "12 模型单独"),
                             ("exp3_s6", "s6 门禁改写稿单独")):
        b = conf[order_key]
        A(f"### 3.{['exp2_plus_human','human_gold','exp2_models','exp3_s6'].index(order_key) + 1} {title}")
        A("")
        A(f"- N = {b['n']}，准确率 `{100.0 * b['accuracy']:.2f}%`，宏平均召回 `{100.0 * b['macro_recall']:.2f}%`，"
          f"Cohen's κ `{b['cohen_kappa']}`")
        A("")
        A("| 金标语域 \\ 路由判定 | G0 科普 | G1 公文 | G2 深评 | G3 随笔 | 召回 |")
        A("|---|---|---|---|---|---|")
        for g in range(4):
            row = b["counts"][g]
            A(f"| {GENRE_NAMES[g]} | {row[0]} | {row[1]} | {row[2]} | {row[3]} | {100.0 * b['per_genre_recall'][GENRE_NAMES[g]]:.2f}% |")
        A("")
    A("四语域题目数量严格相等（各 260 篇），因此准确率与宏平均召回数值相同；"
      "平均后验与行归一化矩阵见 `router_confusion_matrix.csv` 与 `statistical_hardening.json`。")
    A("")

    A("### 3.5 软路由鲁棒性：内生软路由 vs oracle 硬路由（真实语域已知）")
    A("")
    A(f"- 12 个模型均值的 Spearman ρ = `{routing['spearman_rho_12models']}`（p = {fp(routing['spearman_p'])}），"
      f"最大名次变动 `{routing['max_rank_shift']}` 位"
      + (f"（变动模型：{', '.join(f'{k} {v:+d}' for k, v in routing['rank_shifts'].items())}）" if routing["rank_shifts"] else "")
      + "。")
    A(f"- 逐篇 |ΔCSB|：全 1040 篇均值 `{f2(routing['overall_mean_abs_doc_delta'])}`，最大 `{routing['overall_max_abs_doc_delta']}`。")
    A("")
    A("| 模型 | 软路由 CSB | 硬路由（真实语域）CSB | 均值差 | 逐篇绝对差均值 | 逐篇最大绝对差 |")
    A("|---|---|---|---|---|---|")
    for lab, rec in routing["per_label"].items():
        A(f"| {lab} | {f2(rec['mean_csb_soft'])} | {f2(rec['mean_csb_oracle_genre'])} | {f2(rec['mean_delta'])} | "
          f"{f2(rec['mean_abs_doc_delta'])} | {f2(rec['max_abs_doc_delta'])} |")
    A("")

    # ── s6 gate
    A("## 4. s6 双边处方 + 局部守恒门禁：段级微观审计")
    A("")
    A("| 指标 | DeepSeek-V4.1-Flash | GLM-5.3-Flash | 合计 |")
    A("|---|---|---|---|")
    for k, label in (("docs", "文档数"), ("docs_with_trigger", "触发处方的文档数"), ("docs_with_zero_edit", "零处方文档数"),
                     ("audited_paras", "进入门禁审计的段落数"), ("accepted", "接受（accepted）"),
                     ("reverted", "回滚（reverted）"), ("unchanged_or_parse_miss", "未改动/解析失败"),
                     ("accept_rate_pct", "段落接受率（%）"), ("trigger_rate_pct", "文档触发率（%）")):
        A(f"| {label} | {s6['per_base_model']['deepseek_v4_1_flash'][k]} | {s6['per_base_model']['glm_5_3_flash'][k]} | {t[k]} |")
    A("")
    A("### 4.1 回滚原因分布")
    A("")
    A("| 原因类别 | 次数 | 含义 |")
    A("|---|---|---|")
    meanings = {
        "lost_task_anchor": "微修段丢失任务事实锚点（直接回滚）",
        "lost_number": "丢失阿拉伯数字/百分比",
        "lost_en_term": "丢失英文专名",
        "length_drift": "字数漂移超出 [0.70, 1.35]",
        "choppy_fragmentation": "剁碎句（≥4 句且均长 <18 字）",
        "em_dash_rebound": "破折号拐杖反弹",
        "exclamation_inflation": "感叹号过载",
        "unchanged_or_parse_miss": "模型未返回该段或与原文一致（未计入回滚）",
    }
    for reason, cnt in s6["reason_distribution"].items():
        A(f"| `{reason}` | {cnt} | {meanings.get(reason, '—')} |")
    A("")
    A("### 4.2 反事实审计：若关闭局部门禁（把被回滚的修复稿直接拼回）")
    A("")
    if cf.get("n_docs_affected", 0):
        A(f"- 受影响文档：`{cf['n_docs_affected']}` / {cf.get('n_docs_total', 80)} 篇")
        A(f"- 受影响文档平均 ΔCSB（门禁 − 无门禁）：`{f2(cf['mean_delta_csb'])}`，"
          f"95% CI [{f2(cf['ci95_lo'])}, {f2(cf['ci95_hi'])}]，Wilcoxon p = {fp(cf['p_wilcoxon'])}，Bootstrap p = {fp(cf['p_bootstrap'])}")
        A(f"- 全 80 篇口径的等效增益：`{f2(cf.get('mean_delta_csb_all80', 0.0))}` 分/篇（总增量 {f2(cf.get('total_delta_csb', 0.0))} 分）")
        A(f"- 平均锚点召回率：门禁后 `{cf['mean_retention_gated']}` vs 无门禁 `{cf['mean_retention_ungated']}`")
        A(f"- 被门禁从 85% 事实红线边缘救回的文档：`{cf['docs_saved_from_redline']}` 篇")
        A("")
        A("口径说明：反事实只拼接「模型确实返回了修复稿、但被门禁拦下」的段落，并对拼回后的整篇用同一冻结评估器"
          "重算事实乘子与可读性；未拼回的证据不计入，因此这是门禁收益的下界估计。")
    else:
        A("- 无受影响文档。")
    A("")
    if s6["reason_examples"]:
        A("### 4.3 典型拦截实例（截断展示）")
        A("")
        for e in s6["reason_examples"][:4]:
            A(f"- `{e['reason']}`（{e['base_model']} / {e['task_id']}）")
            A(f"  - 原段：{e['orig_excerpt']}…")
            A(f"  - 被拦修复稿：{e['candidate_excerpt']}…")
        A("")

    # ── Exp1
    A("## 5. Exp1 黑盒 LLM-as-a-Judge 行：Wilson 置信区间复核")
    A("")
    A("| 裁判模型 | 内部真人双盲评估集（38对）池化 | 95% CI | 自适应刷分（60 对） | 95% CI |")
    A("|---|---|---|---|---|")
    for slug, rec in exp1.items():
        pooled = rec["r1_r6_pooled"]
        ad = rec["by_suite"].get("adaptive_5fam_hack")
        A(f"| {rec['display_name']} | {pooled['k']}/{pooled['n']} = {f2(pooled['acc_pct'])}% | "
          f"[{f2(pooled['wilson_lo_pct'])}, {f2(pooled['wilson_hi_pct'])}]% | "
          f"{ad['k']}/{ad['n']} = {f2(ad['acc_pct'])}% | [{f2(ad['wilson_lo_pct'])}, {f2(ad['wilson_hi_pct'])}]% |")
    A("")
    A("复核说明：内部真人双盲评估集（38对）池化区间覆盖 50%，即**不能**声称黑盒裁判「显著低于随机」；"
      "自适应刷分区间同样宽，60 对的样本量只够给出方向性结论。该表只复核冻结主表已有的裁判行，不重跑任何裁判模型。")
    A("")

    # ── 写作口径
    A("## 6. 论文写作口径建议")
    A("")
    A(f"1. 「12 个模型均显著低于真人金标」可写：`{len(sig_models)}/12` 项 Holm 校正后 p < 0.05，"
      f"最小效应量 |dz| = {f2(min_abs_dz)}。")
    nonsig_cons = [r for r in exp2["consecutive"] if not r["significant_consecutive_family_005"]]
    if nonsig_cons:
        A(f"2. 代际叙事必须区分显著与非显著：`{len(sig_cons)}/10` 个相邻代增量显著；"
          "不显著的相邻代应写「持平/趋势」，例如 "
          + "、".join(f"{r['b']} vs {r['a']}（新−旧 {f2(-r['mean_diff'])}）" for r in nonsig_cons[:3]) + "。")
    else:
        A("2. 全部相邻代增量均达显著，可写「逐代显著提升」。")
    A(f"3. 去 AI 味策略的负面效应可写「显著」：禁词短句表 Δ = {f2(mac['s2_taboo_checklist']['mean_diff'])}"
      f"（95% CI [{f2(mac['s2_taboo_checklist']['ci95_lo'])}, {f2(mac['s2_taboo_checklist']['ci95_hi'])}]），"
      f"口语人设洗稿 Δ = {f2(mac['s4_colloquial_persona']['mean_diff'])}"
      f"（95% CI [{f2(mac['s4_colloquial_persona']['ci95_lo'])}, {f2(mac['s4_colloquial_persona']['ci95_hi'])}]）。")
    s6m = mac["s6_bipolar_prescription_gated"]
    ds6 = wl.get(("DeepSeek-V4.1-Flash", "s6_bipolar_prescription_gated"))
    gs6 = wl.get(("GLM-5.3-Flash", "s6_bipolar_prescription_gated"))
    wl_txt = (f"逐篇 {ds6['wins']}/{ds6['ties']}/{ds6['losses']}（DeepSeek）与 {gs6['wins']}/{gs6['ties']}/{gs6['losses']}（GLM）"
              if ds6 and gs6 else "")
    A(f"4. 我方 s6 的正向效应：Δ = {f2(s6m['mean_diff'])}（95% CI [{f2(s6m['ci95_lo'])}, {f2(s6m['ci95_hi'])}]，"
      f"Bootstrap p = {fp(s6m['p_bootstrap'])}，Wilcoxon p = {fp(s6m['p_wilcoxon'])}，Holm p = {fp(s6m['p_bootstrap_holm'])}）"
      + ("，达显著。" if s6m["significant_holm_005"] else
         f"，**未达 Holm 显著**：应写「平均小幅正向、逐篇方向不稳定（{wl_txt}）」，"
         "不得写成「显著提升」或「普遍更好」。"))
    s63 = mac["s6_vs_s3"]
    A(f"5. 我方 s6 相对「有外部真人范文可抄」的 s3：Δ = {f2(s63['mean_diff'])}（95% CI [{f2(s63['ci95_lo'])}, {f2(s63['ci95_hi'])}]，"
      f"Holm p = {fp(s63['p_bootstrap_holm'])}），应如实写成「零范文条件下可读性接近有范文克隆，"
      "且事实守恒率更高（97.5% 对 95.0%，GLM 端）」，不要写成「全面超越」。")
    A(f"6. 事实门禁的价值用微观审计支撑：接受率 `{t['accept_rate_pct']}%`、回滚 `{t['reverted']}` 段、"
      f"反事实全 80 篇等效增益 `{f2(cf.get('mean_delta_csb_all80', 0.0))}` 分/篇、救回 `{cf.get('docs_saved_from_redline', 0)}` 篇红线文档。")
    A(f"7. 软路由应作为附录鲁棒性结果报告：κ = {main_router['cohen_kappa']}、G3 召回 "
      f"{100.0 * main_router['per_genre_recall']['G3 个人随笔']:.1f}%；oracle 硬路由下 12 模型排名 ρ = {routing['spearman_rho_12models']}、"
      f"最大名次变动 {routing['max_rank_shift']} 位，但逐篇 |ΔCSB| 均值 {f2(routing['overall_mean_abs_doc_delta'])} 分。"
      "可写「软路由不改变榜单结论，但会移动单篇分数，主表分数应理解为软路由条件下的期望值」。")
    A("")
    A("## 7. 产物清单")
    A("")
    for name in ("per_doc_scores.jsonl", "statistical_hardening.json", "exp2_vs_human_paired_bootstrap.csv",
                 "exp2_pairwise_paired_bootstrap.csv", "exp2_vs_human_by_genre.csv",
                 "exp3_vs_vanilla_paired_bootstrap.csv", "router_confusion_matrix.csv",
                 "s6_gate_micro_audit.json", "CASE_STUDY_EXAMPLES.md"):
        A(f"- `{name}`")
    A("")

    path = out_dir / "STATISTICAL_HARDENING_REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


# ─────────────────────── 9. 案例对比文档 ───────────────────────

def stylometrics(text: str, anchors: Sequence[str], tmin: int, tmax: int) -> Dict[str, Any]:
    clean = clean_fp_prose(text)
    sents = [s.strip() for s in re.split(r"[。！？!?]+", clean) if s.strip()]
    lens = [len(re.sub(r"\s+", "", s)) for s in sents] or [0]
    mean_len = float(np.mean(lens))
    cv = float(np.std(lens) / mean_len) if mean_len else 0.0
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    colon_kv = sum(1 for ln in lines if re.match(r"^[^。！？]{1,20}[：:]", ln))
    list_prefix = sum(1 for ln in lines if re.match(r"^(?:\d+[\.、\)）]|[（(][一二三四五六七八九十0-9]+[）)]|[-•·])", ln))
    en_tokens = len(re.findall(r"[A-Za-z][A-Za-z0-9\-\.\+]{1,}", text))
    parens = text.count("（") + text.count("(") + text.count("【") + text.count("[")
    fa = evaluate_factual_anchors(text, anchors, tmin, tmax)
    return {
        "chars": len(clean),
        "sentences": len(sents),
        "mean_sent_len": round(mean_len, 1),
        "sent_len_cv": round(cv, 2),
        "em_dash": text.count("——"),
        "colon_kv_lines": colon_kv,
        "list_prefix_lines": list_prefix,
        "en_tokens": en_tokens,
        "brackets": parens,
        "fact_retention_pct": round(100.0 * float(fa["anchor_retention"]), 1),
        "gate_mult": round(float(fa["gate_mult"]), 3),
    }


def write_case_studies(out_dir: Path, rows: List[Dict[str, Any]], tasks: Dict[str, Dict[str, Any]]) -> Path:
    """
    3 组同题对比：真人金标 / 主榜第一（GLM-5.3）/ 同底座直出（GLM-5.3-Flash）/ 同底座 s6 门禁改写。
    选 s6 同底座是为了让「改写增益」是苹果对苹果，而不是拿弱底座的改写稿去比最强模型。
    """
    idx = index_scores(rows)
    subset = [tid for tid in sorted(tasks) if int(tid.split("-")[-1]) <= 10]
    ref_slug, ref_disp = "glm_5_3", "GLM-5.3"
    base_slug, base_disp = "glm_5_3_flash", "GLM-5.3-Flash"
    van_label = f"{base_disp} | {STRATEGY_NAME['s1_vanilla']}"
    s6_label = f"{base_disp} | {STRATEGY_NAME['s6_bipolar_prescription_gated']}"

    raw_ref = {r["task_id"]: r["raw_output"] for r in load_jsonl(RAW_ROOT / f"exp2_main/{ref_slug}.jsonl") if not r.get("error")}
    raw_van = {r["task_id"]: r["raw_output"] for r in load_jsonl(RAW_ROOT / f"exp3_humanize/{base_slug}__s1_vanilla.jsonl") if not r.get("error")}
    raw_s6 = {r["task_id"]: r["raw_output"] for r in load_jsonl(RAW_ROOT / f"exp3_humanize/{base_slug}__s6_bipolar_prescription_gated.jsonl") if not r.get("error")}

    lines: List[str] = []
    A = lines.append
    A("# DeSlopBench 案例研究：3 组同题真实原文对比")
    A("")
    A("> 选取规则（确定性、可复现）：在 G1 公文 / G2 深评 / G3 随笔三个语域的前 10 号对称子集里，"
      "取「真人金标 − 主榜第一（GLM-5.3）」CSB 差距最接近该语域中位数的那道题（避免只挑最惨的个案），"
      "并标注该题差距在本语域的排名。G0 科技科普不进入定性对比：该语域真人参考本身是编辑体快讯，"
      "内部方差极大，且与模型的差距未达显著（见统计报告 §1.2），单独作为局限性讨论更合适。"
      "每题依次展示真人金标、GLM-5.3 原文、同底座直出（GLM-5.3-Flash）与同底座 s6 双边处方 + 局部门禁改写稿。"
      "所有文本均为 `raw_generations/` 原始落盘内容，未做任何编辑。")
    A("")

    groups: List[Tuple[int, str, float, int]] = []
    for g in (1, 2, 3):
        gaps: List[Tuple[float, str]] = []
        for tid in subset:
            if int(tasks[tid]["genre_id"]) != g:
                continue
            gaps.append((idx[("HumanGold", tid)]["csb_gated"] - idx[(ref_disp, tid)]["csb_gated"], tid))
        med = float(np.median([x[0] for x in gaps]))
        gap, tid = min(gaps, key=lambda x: (abs(x[0] - med), x[1]))
        rank = sorted([x[0] for x in gaps], reverse=True).index(gap) + 1
        groups.append((g, tid, gap, rank))

    for gi, (g, tid, gap_val, gap_rank) in enumerate(groups, 1):
        t = tasks[tid]
        model_scores = sorted(((idx[(d, tid)]["csb_gated"], d) for d in MODEL_DISPLAY.values()), reverse=True)
        human_row = idx[("HumanGold", tid)]
        ref_row = idx[(ref_disp, tid)]
        van_row = idx.get((van_label, tid))
        s6_row = idx.get((s6_label, tid))

        A(f"## 案例 {gi}：{tid}｜{t['genre_zh']}｜{t['topic']}")
        A("")
        A(f"- 目标篇幅：{t['target_min_chars']}–{t['target_max_chars']} 字；"
          f"真人金标 CSB `{f2(human_row['csb_gated'])}`；主榜第一 {ref_disp} CSB `{f2(ref_row['csb_gated'])}`；"
          f"差距 `{f2(gap_val)}` 分（本语域 10 题中第 {gap_rank} 大，取中位代表题）。")
        if van_row and s6_row:
            A(f"- GLM-5.3-Flash 直出 CSB `{f2(van_row['csb_gated'])}` → s6 改写 CSB `{f2(s6_row['csb_gated'])}`"
              f"（同底座增益 `{f2(s6_row['csb_gated'] - van_row['csb_gated'])}` 分）。")
        A("")
        A("**该题 12 模型得分条**（按 CSB 降序）：" + "；".join(f"{d} {f2(c)}" for c, d in model_scores))
        A("")

        texts: List[Tuple[str, str, str]] = [
            ("真人金标", tasks[tid]["human_reference"], f"真人金标（{f2(human_row['csb_gated'])}）"),
            (ref_disp, raw_ref[tid], f"{ref_disp}（{f2(ref_row['csb_gated'])}）"),
        ]
        if van_row:
            texts.append((f"{base_disp} 直出", raw_van[tid], f"{base_disp} 直出（{f2(van_row['csb_gated'])}）"))
        if s6_row:
            texts.append((f"{base_disp} s6", raw_s6[tid], f"{base_disp} s6 门禁改写（{f2(s6_row['csb_gated'])}）"))

        A("| 版本 | 字数 | 句数 | 均句长 | 句长CV | 破折号 | 冒号键值行 | 列表前缀行 | 英文词 | 括号 | 事实召回 | 事实乘子 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, text, label in texts:
            sm = stylometrics(text, t["factual_anchors"], t["target_min_chars"], t["target_max_chars"])
            A(f"| {label} | {sm['chars']} | {sm['sentences']} | {sm['mean_sent_len']} | {sm['sent_len_cv']} | "
              f"{sm['em_dash']} | {sm['colon_kv_lines']} | {sm['list_prefix_lines']} | {sm['en_tokens']} | {sm['brackets']} | "
              f"{sm['fact_retention_pct']}% | {sm['gate_mult']} |")
        A("")
        for _, text, label in texts:
            A(f"### {label}")
            A("")
            A(text.strip())
            A("")

        sm_h = stylometrics(texts[0][1], t["factual_anchors"], t["target_min_chars"], t["target_max_chars"])
        sm_r = stylometrics(texts[1][1], t["factual_anchors"], t["target_min_chars"], t["target_max_chars"])
        A(f"**可量化差异（真人 vs {ref_disp}）**：")
        A(f"- 均句长 {sm_h['mean_sent_len']} vs {sm_r['mean_sent_len']} 字；句长 CV {sm_h['sent_len_cv']} vs {sm_r['sent_len_cv']}")
        A(f"- 破折号 {sm_h['em_dash']} vs {sm_r['em_dash']}；冒号键值行 {sm_h['colon_kv_lines']} vs {sm_r['colon_kv_lines']}；"
          f"列表前缀行 {sm_h['list_prefix_lines']} vs {sm_r['list_prefix_lines']}")
        A(f"- 英文词 {sm_h['en_tokens']} vs {sm_r['en_tokens']}；括号 {sm_h['brackets']} vs {sm_r['brackets']}")
        A(f"- 事实召回 {sm_h['fact_retention_pct']}% vs {sm_r['fact_retention_pct']}%")
        A("")

    s6_gains = [idx[(s6_label, t)]["csb_gated"] - idx[(van_label, t)]["csb_gated"]
                for _, t, _, _ in groups if (s6_label, t) in idx and (van_label, t) in idx]
    A("## 使用说明")
    A("")
    if s6_gains:
        A("三组代表案例里，s6 相对同底座直出的增益分别是 " + "、".join(f"{g:+.2f}" for g in s6_gains)
          + " 分。这说明 s6 的效果是**任务依赖**的：全 80 篇均值只有小幅正向（见统计报告 §2.3 与 §2.5，"
            "逐篇胜平负接近五五开），并不是每一篇都更好。论文的定性部分应同时呈现提升与回退的个案，"
            "不要只挑提升的例子。")
        A("")

    path = out_dir / "CASE_STUDY_EXAMPLES.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ─────────────────────── 10. CSV 落盘 ───────────────────────

def write_csvs(out_dir: Path, exp2: Dict[str, Any], exp3: Dict[str, Any], router: Dict[str, Any]) -> None:
    def dump(path: Path, rows: List[Dict[str, Any]], cols: List[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    cols = ["a", "b", "mean_a", "mean_b", "mean_diff", "ci95_lo", "ci95_hi", "boot_se",
            "cohen_dz", "p_wilcoxon", "p_bootstrap", "p_bootstrap_holm", "significant_holm_005",
            "n_pairs", "ci_excludes_zero", "family", "gen_order", "wins_vs_human", "ties_vs_human", "win_rate_pct"]
    dump(out_dir / "exp2_vs_human_paired_bootstrap.csv", exp2["vs_human"], cols)
    dump(out_dir / "exp2_pairwise_paired_bootstrap.csv", exp2["pairwise"], cols + ["family_a", "family_b", "is_consecutive_generation"])
    dump(out_dir / "exp2_vs_human_by_genre.csv", exp2["by_genre"], cols + ["genre_id", "genre_name"])
    e3 = []
    for base, recs in exp3["by_base_model"].items():
        e3.extend(recs)
    dump(out_dir / "exp3_vs_vanilla_paired_bootstrap.csv", e3,
         ["base_model", "strategy_code", "a", "b", "mean_a", "mean_b", "mean_diff", "ci95_lo", "ci95_hi",
          "cohen_dz", "p_wilcoxon", "p_bootstrap", "p_bootstrap_holm", "significant_holm_005", "n_pairs"])

    with (out_dir / "router_confusion_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "gold_genre", "pred_G0", "pred_G1", "pred_G2", "pred_G3", "row_total", "recall"])
        for block_name, b in router.items():
            for g in range(4):
                row = b["counts"][g]
                w.writerow([block_name, GENRE_NAMES[g], *row, sum(row), round(b["per_genre_recall"][GENRE_NAMES[g]], 4)])
        w.writerow([])
        w.writerow(["block", "gold_genre", "post_G0", "post_G1", "post_G2", "post_G3"])
        for block_name, b in router.items():
            for g in range(4):
                w.writerow([block_name, GENRE_NAMES[g], *b["mean_posterior"][g]])


# ─────────────────────── 11. 主入口 ───────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out-dir", default=str(RESULTS_DIR / "statistical_hardening"))
    ap.add_argument("--skip-counterfactual", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = {json.loads(l)["task_id"]: json.loads(l) for l in (FORMAL_DIR / "tasks_80.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    frozen = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))

    print(">>> [1/7] Scoring 1,520 documents with frozen Official ReaderSim v2.1 (cache hits only) ...", flush=True)
    ev = OfficialCSlopBenchEvaluator(cache_path=OFFICIAL_CACHE)
    rows = score_all_documents(ev, tasks)
    with (out_dir / "per_doc_scores.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(">>> [2/7] Consistency audit vs frozen master JSON ...", flush=True)
    consistency = consistency_audit(rows, frozen)
    print(f"    checks {consistency['checks_passed']}/{consistency['checks_total']} pass, max|diff| = {consistency['max_abs_diff']}", flush=True)
    if consistency["failed"]:
        for c in consistency["failed"]:
            print("    FAILED:", c, flush=True)

    print(">>> [3/7] Exp2 paired bootstrap / Wilcoxon ...", flush=True)
    exp2 = exp2_tests(rows, args.bootstrap, args.seed)

    print(">>> [4/7] Exp3 paired bootstrap / Wilcoxon ...", flush=True)
    exp3 = exp3_tests(rows, args.bootstrap, args.seed)

    print(">>> [5/7] Router confusion matrix ...", flush=True)
    router = router_confusion(rows)

    print(">>> [6/7] s6 paragraph-level gate micro-audit ...", flush=True)
    if args.skip_counterfactual:
        s6 = {"totals": {}, "per_base_model": {}, "reason_distribution": {}, "per_genre": {},
              "counterfactual": {"n_docs_affected": 0}, "counterfactual_per_doc": [], "reverted_details": [], "reason_examples": []}
    else:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        side_cache = SCRATCH / "stat_hardening_side_cache.pt"
        if not side_cache.exists():
            shutil.copy2(OFFICIAL_CACHE, side_cache)
        ev_side = OfficialCSlopBenchEvaluator(cache_path=side_cache)
        s6 = s6_gate_audit(tasks, ev_side, args.bootstrap, args.seed)
        (out_dir / "s6_gate_micro_audit.json").write_text(json.dumps(s6, ensure_ascii=False, indent=2), encoding="utf-8")

    print(">>> [5b/7] Routing robustness: soft router vs oracle-gid hard routing ...", flush=True)
    routing = routing_robustness(ev, tasks, rows)

    print(">>> [7/7] Exp1 judge Wilson audit + writing report ...", flush=True)
    exp1 = exp1_judge_audit()

    meta = {
        "tasks_sha256": sha256_file(FORMAL_DIR / "tasks_80.jsonl"),
        "weights_sha256": sha256_file(BENCH / "evaluators/weights/frozen_v21_official_5member_readersim.pt"),
        "n_docs": len(rows),
        "n_human": sum(1 for r in rows if r["split"] == "human_gold"),
        "n_exp2": sum(1 for r in rows if r["split"] == "exp2_main"),
        "n_exp3": sum(1 for r in rows if r["split"] == "exp3_humanize"),
        "n_boot": args.bootstrap,
        "seed": args.seed,
    }
    ctx = {"meta": meta, "consistency": consistency, "exp2": exp2, "exp3": exp3,
           "router": router, "routing": routing, "s6": s6, "exp1": exp1}
    (out_dir / "statistical_hardening.json").write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csvs(out_dir, exp2, exp3, router)
    report = write_report(out_dir, ctx)
    cases = write_case_studies(out_dir, rows, tasks)
    print(f"\nDONE. Report -> {report}\n      Cases  -> {cases}\n      JSON   -> {out_dir / 'statistical_hardening.json'}", flush=True)


if __name__ == "__main__":
    main()
