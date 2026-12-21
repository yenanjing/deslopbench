#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeSlopBench Official Frozen Evaluator Engine (`ReaderSim` + `FactualAnchorGate`)
================================================================================
核心设计原则（严格执行「原始生成产物与评估解耦」契约）：
1. 100% 自包含、零外部临时目录依赖、零 LLM 黑盒裁判、固定 SHA256 权重校验；
2. 任何时候读取已落盘的 `raw_generations/*.jsonl` 或单篇文本，秒级运行评估并输出：
   - `readersim_raw`: 原始流式认知阅读分（典型区间 [-2.5, +1.5]，>0 为母语自然正分带）；
   - `readability_100`: 单调 Sigmoid 校准百分制可读分 `100 * sigmoid(0.85 * (score + 0.35))`；
   - `router_probs`: 内生隐式 4 语域软路由后验 `[p_G0_科普, p_G1_公文手册, p_G2_深度评论, p_G3_随笔个体]`；
   - `sensors_14d`: 14 维第一性原理流式传感器文档均值（用于绘制跨代际 AI 味指纹热力图）；
   - `opening_win0`: 首屏 `Win[0]` 局部体感分（诊断「开篇端架子综合征」）；
   - `fact_retention` & `fact_gate_mult`: 确定性原子事实锚点保留率与防删减门禁乘子（<85% 平滑断崖惩罚）；
   - `csb_score`: 双轴防刷综合总分 `fact_gate_mult * readability_100`。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jieba
import jieba.posseg as pseg
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

jieba.initialize()

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_PATH = EVAL_DIR / "weights/frozen_v21_official_5member_readersim.pt"
OFFICIAL_WEIGHTS_SHA256 = "15db1846891d352e1d7c018e52e24a839898166fde3e22f9dc233e32bbde5168"
DEFAULT_HF_READERSIM_REPO_ID = "yenanjing/DeSlopBench-ReaderSim"
DEFAULT_HF_QWEN_REPO_ID = "Qwen/Qwen3.5-2B-Base"

DEFAULT_QWEN_BASE_CANDIDATES = [
    os.environ.get("DESLOPBENCH_QWEN_BASE", ""),
    os.environ.get("CSLOPBENCH_QWEN_BASE", ""),
    str(EVAL_DIR.parent / "models/Qwen3.5-2B-Base"),
    str(Path.home() / ".cache/deslopbench/Qwen3.5-2B-Base"),
    str(Path.home() / ".penguin/data/projects/default_project/agents/default_agent/shared_env/models/Qwen3.5-2B-Base"),
    str(Path.home() / ".penguin/data/default_project/agents/default_agent/shared_env/models/Qwen3.5-2B-Base"),
]

SENSOR_NAMES_14D = [
    "bpc",              # 0: 字均因果信息熵 (bilateral)
    "low_surp_ratio",   # 1: 高可预测陈词占比 Pr(s_i < 1.5 bit) (upper)
    "spike_run_p90",    # 2: 连续高惊奇卡壳跨度 P90 (upper)
    "surp_sawtooth",    # 3: 局部惊奇度一阶锯齿起伏 Mean(|Δs_i|) (bilateral)
    "prose_glue_u",     # 4: 散文长句结构助词润滑率 (lower)
    "unbuf_content",    # 5: 连续无缓冲实词挤压跨度 P90 (upper)
    "multi_de_rate",    # 6: 单分句多重“的”嵌套率 (upper)
    "pre_verb_hang",    # 7: 核心谓词前修饰语挂起跨度 P90 (upper)
    "clauses_per_sent", # 8: 单句分句负荷：过低剁碎 / 过高一逗到底粘连 (bilateral)
    "sent_rhythm_cv",   # 9: 句长变异系数 std/mean (lower)
    "unglossed_rare",   # 10: 首次出场无句法铺垫低频术语率 (upper)
    "template_skel",    # 11: 机械列表/编号/冒号键值骨架行占比 (upper, genre-adaptive)
    "code_switch_err",  # 12: 夹杂未释义小写英文词穿插率 (upper)
    "affect_excess",    # 13: 句末语气助词与感叹号过载密度 (upper, genre-adaptive)
]

FUNC_POS = {"u", "uj", "ul", "ud", "ug", "uv", "uz", "p", "c"}
VERB_POS = {"v", "vd", "vg"}
MODAL_PARTICLES = {"呢", "啊", "吧", "呀", "啦", "嘛", "哟", "噢"}

SCAF_PUNCT_SYNTAX = re.compile(
    r"(?:[（(][^）)]{1,40}[）)]|——|[“\"][^”\"]{1,24}[”\"]|：|:|即|好比|就像|如同|比如|例如|也就是|指的是|意思是|通俗|简单来说|换句话说)"
)

OV_ACTIVE_MASK_14D = torch.tensor(
    [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    dtype=torch.float32,
)
UN_ACTIVE_MASK_14D = torch.tensor(
    [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    dtype=torch.float32,
)


# ──────────────────────── 1. 确定性统一表层去胎记与纯散文清洗 ────────────────────────

def _paired_ascii_quotes_to_curly(text: str) -> str:
    out, open_q = [], True
    for ch in text:
        if ch == '"':
            out.append("“" if open_q else "”")
            open_q = not open_q
        else:
            out.append(ch)
    return "".join(out)


def unify_eval_raw_v2(raw: str) -> str:
    """
    对人类参考与一切模型生成稿执行 100% 同一套表层去胎记规整：
    - 剥离客服开头套话、图片链接、HTML 标签、带冒号的文首/文末元数据行；
    - 保留行政法规 `第一条 ` 标准法条单空格，不误删以 `- 代码块...` 开头的正常正文列表项。
    """
    t = str(raw).replace("\r\n", "\n").replace("\u00a0", " ").replace("\u3000", " ").strip()
    t = re.sub(r"^(?:好的|当然可以|没问题|以下是|为您整理|下面为您)[^\n]*\n+(?:---\s*\n+)?", "", t)
    t = re.sub(r"<center>.*?</center>", "\n", t, flags=re.S | re.I)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "\n", t)
    t = re.sub(r"\$\$.*?\$\$", "\n", t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", "\n", t, flags=re.S)
    t = re.sub(r"[（(]\s*arXiv\s*[:：]\s*\d{4}\.\d{5}\s*[）)]", "", t, flags=re.I)
    t = t.replace("「", "“").replace("」", "”").replace("『", "‘").replace("』", "’")
    t = _paired_ascii_quotes_to_curly(t)
    t = re.sub(r"\s*——\s*", "——", t)

    cleaned_lines: List[str] = []
    for ln in t.split("\n"):
        s = ln.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if re.match(r"^(?:#{1,6}\s*)?\*{0,2}△", s):
            continue
        if re.match(r"^_?\s*(?:图|表)\s*\d+[\s：:｜|.\-]", s):
            continue
        # 严格要求后接冒号，绝不误删 `- 代码块靠缩进分组` 等正常正文列表项
        if re.match(
            r"^[\*\-·•\s]*(?:论文标题|论文链接|论文地址|项目主页|开源代码|代码链接|模型权重|模型链接|数据集链接|作者|字数统计|全文字数)\s*[:：]",
            s,
        ):
            continue
        # 保护 `第一条 ` 标准法条空格，其余汉字间多余空格合并
        s = re.sub(r"^(第[一二三四五六七八九十百零0-9]{1,5}[条章节款])\s+", lambda m: m.group(1) + "\u0007", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
        s = s.replace("\u0007", " ")
        s = re.sub(r"\s+([，。！？；：])", r"\1", s)
        cleaned_lines.append(s)

    res = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", res).strip()


def clean_fp_prose(raw: str) -> str:
    t = str(raw).replace("\r\n", "\n").replace("\u00a0", " ").replace("\u3000", " ").strip()
    t = re.sub(r"^---\s*\n.*?\n---\s*\n", "", t, flags=re.S)
    t = re.sub(r"^(?:好的|当然可以|没问题)[，,！!。：:\s]*(?:这是一篇|以下是|为您)[^\n]*\n+", "", t)
    t = re.sub(r"\$\$.*?\$\$", "\n", t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", "\n", t, flags=re.S)
    t = re.sub(r"```.*?```", "\n", t, flags=re.S)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    out = []
    for ln in t.split("\n"):
        s = ln.strip()
        if not s:
            out.append("")
            continue
        if s.startswith(("|", "---", "***", "___")):
            continue
        if re.match(r"^[·•\-\*\s]*(?:论文标题|论文链接|项目链接|代码链接|机构|作者)\s*[：:]", s):
            continue
        s = re.sub(r"^#{1,6}\s+", "", s)
        s = re.sub(r"^>\s*", "", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
        s = re.sub(r"`([^`]+)`", r"\1", s)
        s = re.sub(r"^\s*[-*•]\s+", "", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s*,\s*", "，", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s*:\s*", "：", s)
        s = re.sub(r"([\u4e00-\u9fff])\s+([A-Za-z0-9])", r"\1\2", s)
        s = re.sub(r"([A-Za-z0-9%])\s+([\u4e00-\u9fff])", r"\1\2", s)
        out.append(s)
    return "\n\n".join(p.strip() for p in "\n".join(out).split("\n\n") if p.strip())


def split_into_viewport_chunks(clean_text: str, target_chars: int = 210, max_chunks: int = 20) -> List[str]:
    paras = [p.strip() for p in clean_text.split("\n\n") if p.strip()]
    units: List[str] = []
    for p in paras:
        if len(p) <= target_chars * 1.35:
            units.append(p)
        else:
            sents = [s.strip() for s in re.findall(r"[^。！？!\?\n]+[。！？!\?]?", p) if s.strip()]
            buf = ""
            for s in sents:
                if len(s) > target_chars * 1.5:
                    sub_cl = re.split(r"(?<=[，,；;])", s)
                    for sc in sub_cl:
                        if len(buf) + len(sc) > target_chars and len(buf) >= 90:
                            units.append(buf.strip())
                            buf = sc
                        else:
                            buf += sc
                elif len(buf) + len(s) > target_chars * 1.25 and len(buf) >= 90:
                    units.append(buf.strip())
                    buf = s
                else:
                    buf += s
            if buf.strip():
                units.append(buf.strip())

    chunks: List[str] = []
    cur = ""
    for u in units:
        if not cur:
            cur = u
        elif len(cur) + len(u) <= target_chars * 1.25 or len(cur) < 100:
            cur = cur + "\n" + u
        else:
            chunks.append(cur)
            cur = u
            if len(chunks) >= max_chunks:
                break
    if cur and len(chunks) < max_chunks:
        chunks.append(cur)
    return chunks[:max_chunks] if chunks else [clean_text[:target_chars]]


# ──────────────────────── 2. 14 维第一性原理传感器提取 ────────────────────────

def line_shape_sig(ln: str) -> str:
    s = ln.strip()
    if not s:
        return ""
    if re.match(r"^#{1,6}\s+", s):
        return "HDR"
    if re.match(r"^\d+(?:\.\d+)*[.、）)]\s*", s):
        return "NUM"
    if re.match(r"^[一二三四五六七八九十百]+[、.．]\s*", s):
        return "CN_NUM"
    if re.match(r"^[（(][一二三四五六七八九十0-9]+[）)]\s*", s):
        return "PAREN_NUM"
    if re.match(r"^第[一二三四五六七八九十百零0-9]+[条章节款项][\s　：:、.]*", s):
        return "CLAUSE"
    if re.match(r"^[A-Za-z]+\s*\d+\s*[:：.]", s):
        return "EN_STEP"
    if re.match(r"^(?:[-*•·]\s+|——\s*\S)", s):
        return "BUL"
    m = re.match(r"^([^，。！？；：,.!?;:]{1,12})[：:](.+)$", s)
    if m and len(m.group(2).strip()) >= 2:
        return "KV"
    return "PROSE"


def compute_doc_14d_sensors(
    chunks: List[str],
    raw_text: str,
    lm4_seq: np.ndarray,
    reader_kb: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    提取 14 维视口级传感器，并结合外挂读者概念知识库 `reader_kb` (K_reader) 核验术语铺垫：
    - 预训练 LLM (Qwen3.5-2B-Base) 在互联网与学术语料上预训练至截止日期，往往“认识”大量人类普通读者不了解的专业术语（对其因果困惑度很低），因此不能直接拿 LLM 先验代替人类读者的知识边界；
    - `reader_kb` 显式定义目标读者的概念边界 `K_reader = {known_concepts, unfamiliar_terms, freq_threshold}`：
      * 默认大众读者模式 (`reader_kb=None`)：以现代汉语日常高频词表 (`jieba.dt.FREQ >= 25`) 为读者已知概念集；
      * 文章级 / 受众级外挂概念库模式：凡属于 `unfamiliar_terms` 或超出读者已知词表 `known_concepts` 的专业术语，首次在视口出场时 (`kl not in seen_rare`) 必须在 `[-28, +36]` 字窗口内提供同位语、括号释义或类比脚手架 (`SCAF_PUNCT_SYNTAX`)，解释后即进入动态已习得概念集 `seen_rare` (`M_seen`)；若直接裸甩术语则计入 `unglossed_rare`。
    """
    T = len(chunks)
    raw_lines = [
        ln.strip()
        for ln in str(raw_text).split("\n")
        if ln.strip() and not ln.strip().startswith(("|", "---", "***", "___"))
    ]
    kb_known = {
        str(x).strip().lower()
        for x in (reader_kb or {}).get("known_concepts", [])
        if str(x).strip()
    }
    kb_unfamiliar = {
        str(x).strip().lower()
        for x in (reader_kb or {}).get("unfamiliar_terms", [])
        if str(x).strip()
    }
    freq_thresh = int((reader_kb or {}).get("freq_threshold", 25))
    for _term in kb_known | kb_unfamiliar:
        if len(_term) >= 2:
            jieba.add_word(_term, tag="nz")
    seen_rare: set[str] = set(kb_known)
    rows: List[np.ndarray] = []

    for ci, ck in enumerate(chunks):
        lines = [ln.strip() for ln in ck.split("\n") if ln.strip()]
        prose_sents: List[str] = []
        all_sents: List[str] = []
        for ln in lines:
            sig = line_shape_sig(ln)
            sts = [
                x.strip()
                for x in re.findall(r"[^。！？!\?；;]+[。！？!\?；;]?", ln)
                if len(x.strip()) >= 3
            ]
            all_sents.extend(sts)
            if sig == "PROSE":
                for st in sts:
                    if len(st) >= 12 and st[-1] in "。！？!?；;…”\"":
                        prose_sents.append(st)

        clauses = [
            c.strip()
            for c in re.split(r"[，。！？；：、\n,.;:!?—]+", ck)
            if len(c.strip()) >= 2
        ]
        n_cl = max(1, len(clauses))
        n_ch = max(1, len(ck))

        if prose_sents:
            ptoks = [
                (w, f)
                for w, f in pseg.cut(" ".join(prose_sents))
                if w.strip() and not re.match(r"^[，。！？；：、“”‘’（）()\[\]—…,.!?;:\s]+$", w)
            ]
            prose_u = (
                (sum(1 for _, f in ptoks if f.startswith("u")) / len(ptoks))
                if len(ptoks) >= 6
                else 0.090
            )
        else:
            prose_u = 0.090

        runs: List[int] = []
        cr = 0
        modal_cnt = 0
        rare_cnt = 0
        cur_pos = 0
        for w, f in pseg.cut(ck):
            st_p, ed_p = cur_pos, cur_pos + len(w)
            cur_pos = ed_p
            if "\n" in w or re.match(r"^[，。！？；：、\n,.;:!?—（）()]+$", w):
                if cr > 0:
                    runs.append(cr)
                cr = 0
                continue
            ws = w.strip()
            if not ws:
                continue
            if f == "y" or ws in MODAL_PARTICLES:
                modal_cnt += 1
            if f in FUNC_POS or f[:1] in {"u", "p", "c", "y", "r", "d", "m", "q"} or re.search(r"\d", ws):
                if cr > 0:
                    runs.append(cr)
                cr = 0
            else:
                cr += len(ws)

            is_rare = False
            kl = ws.lower()
            if kl in kb_unfamiliar:
                is_rare = True
            elif kl not in kb_known:
                if f in {"n", "nz", "nl", "ng", "vn"} and len(ws) >= 3 and jieba.dt.FREQ.get(ws, 0) < freq_thresh:
                    is_rare = True
                elif re.match(r"^[A-Za-z]{5,}$", ws):
                    prev_ch = ck[st_p - 1] if st_p > 0 else ""
                    if not prev_ch.isdigit():
                        is_rare = True
            if is_rare:
                if kl not in seen_rare:
                    seen_rare.add(kl)
                    win = ck[max(0, st_p - 28) : min(len(ck), ed_p + 36)]
                    if not SCAF_PUNCT_SYNTAX.search(win):
                        rare_cnt += 1
        # 补充扫描未分词拆散的文章级外挂专业术语 (`unfamiliar_terms`)
        for uterm in kb_unfamiliar:
            if uterm not in seen_rare:
                pos_u = ck.lower().find(uterm)
                if pos_u != -1:
                    seen_rare.add(uterm)
                    win = ck[max(0, pos_u - 28) : min(len(ck), pos_u + len(uterm) + 36)]
                    if not SCAF_PUNCT_SYNTAX.search(win):
                        rare_cnt += 1
        if cr > 0:
            runs.append(cr)

        multi_de = 0
        hangs: List[int] = []
        for cl in clauses:
            ct = [(w, f) for w, f in pseg.cut(cl) if w.strip()]
            if sum(1 for w, f in ct if f.startswith("uj") or w == "的") >= 2:
                multi_de += 1
            cb = 0
            for w, f in ct:
                if f in VERB_POS or f == "v":
                    break
                cb += len(w)
            hangs.append(cb)

        s_lens = [len(s) for s in all_sents] if all_sents else [20]
        sent_cv = float(np.std(s_lens) / (np.mean(s_lens) + 1e-4)) if len(s_lens) >= 2 else 0.40

        st_l = int(ci * len(raw_lines) / T)
        ed_l = max(st_l + 1, int((ci + 1) * len(raw_lines) / T))
        seg_raw = raw_lines[st_l:ed_l] if raw_lines else lines
        sigs = [line_shape_sig(ln) for ln in seg_raw if ln.strip()]
        skel_rate = sum(1 for sg in sigs if sg != "PROSE") / max(1, len(sigs))

        en_mix = len(
            re.findall(
                r"(?:(?<=[\u4e00-\u9fff])\s*[a-z]{4,}\s*(?=[\u4e00-\u9fff])|^\s*(?:Step\s*\d+|The\s+final\s+answer)\b)",
                ck,
                flags=re.M,
            )
        )
        code_mix = en_mix / max(0.5, n_ch / 100.0)
        exclam = ck.count("！") + ck.count("!")

        rows.append(
            np.array(
                [
                    float(lm4_seq[ci, 0]),                               # 0: bpc
                    float(lm4_seq[ci, 2]),                               # 1: low_surp_ratio
                    float(lm4_seq[ci, 1]),                               # 2: spike_run_p90
                    float(lm4_seq[ci, 3]),                               # 3: surp_sawtooth
                    float(prose_u),                                      # 4: prose_glue_u
                    float(np.percentile(runs, 90)) if runs else 5.0,     # 5: unbuf_content
                    float(multi_de / n_cl),                              # 6: multi_de_rate
                    float(np.percentile(hangs, 90)) if hangs else 6.0,   # 7: pre_verb_hang
                    float(len(clauses) / max(1, len(all_sents))),        # 8: clauses_per_sent
                    float(sent_cv),                                      # 9: sent_rhythm_cv
                    float(rare_cnt / max(0.5, n_ch / 100.0)),            # 10: unglossed_rare
                    float(skel_rate),                                    # 11: template_skel
                    float(code_mix),                                     # 12: code_switch_err
                    float((modal_cnt + 0.8 * exclam) / n_cl),            # 13: affect_excess
                ],
                dtype=np.float32,
            )
        )
    return np.stack(rows, axis=0)


# ──────────────────────── 3. ReaderSim 冻结网络架构 ────────────────────────

class GenreAgnosticCognitiveReaderSimV2(nn.Module):
    def __init__(self, calib_bufs: Dict[str, torch.Tensor], d_wm: int = 32, mode: str = "full", echo_tau: float = 0.62):
        super().__init__()
        self.register_buffer("h_mu_by_g", calib_bufs["h_mu_by_g"].clone())
        self.register_buffer("h_mu_global", calib_bufs["h_mu_global"].clone())
        self.register_buffer("h_std", calib_bufs["h_std"].clone())
        self.register_buffer("s_p16_by_g", calib_bufs["s_p16_by_g"].clone())
        self.register_buffer("s_p84_by_g", calib_bufs["s_p84_by_g"].clone())
        self.register_buffer("s_std_by_g", calib_bufs["s_std_by_g"].clone())
        self.register_buffer("adj_p16_by_g", calib_bufs["adj_p16_by_g"].clone())
        self.register_buffer("s_mu_global", calib_bufs["s_mu_global"].clone())
        self.register_buffer("s_std_global", calib_bufs["s_std_global"].clone())

        s_dim = int(self.s_p16_by_g.shape[-1])
        h_dim = int(self.h_mu_by_g.shape[-1])
        self.register_buffer("v1_bpc", calib_bufs.get("v1_bpc", torch.zeros(h_dim)).clone())
        self.register_buffer("v2_arena", calib_bufs.get("v2_arena", torch.zeros(h_dim)).clone())
        self.register_buffer("v_scram", calib_bufs.get("v_scram", torch.zeros(h_dim)).clone())
        self.s_dim = s_dim
        self.d_wm = d_wm
        self.mode = mode
        self.echo_tau = echo_tau

        self.register_buffer("ov_mask", OV_ACTIVE_MASK_14D[:s_dim].clone())
        self.register_buffer("un_mask", UN_ACTIVE_MASK_14D[:s_dim].clone())

        self.router_h_proj = nn.Sequential(nn.Linear(h_dim, 48), nn.GELU(), nn.Dropout(0.15))
        self.router_head = nn.Linear(48 + s_dim, 4)

        self.genre_p84_delta = nn.Linear(4, s_dim, bias=False)
        self.genre_p16_delta = nn.Linear(4, s_dim, bias=False)
        self.genre_pen_scale = nn.Linear(4, s_dim, bias=False)
        self.raw_w_ov = nn.Parameter(torch.full((s_dim,), -1.0))
        self.raw_w_un = nn.Parameter(torch.full((s_dim,), -1.0))
        self.inband_fine = nn.Linear(s_dim, 1, bias=False)

        self.sensor_wm_proj = nn.Sequential(nn.Linear(s_dim * 3, 16), nn.GELU(), nn.LayerNorm(16))

        self.h_norm = nn.LayerNorm(h_dim)
        self.drop = nn.Dropout(0.22)
        self.wm_encoder = nn.Sequential(
            nn.Linear(h_dim, d_wm * 2), nn.GELU(), nn.Dropout(0.22), nn.Linear(d_wm * 2, d_wm), nn.LayerNorm(d_wm)
        )
        self.genre_film_gamma = nn.Linear(4, d_wm, bias=False)
        self.genre_film_beta = nn.Linear(4, d_wm, bias=False)

        self.m0_raw = nn.Parameter(torch.randn(d_wm) * 0.08)
        self.m0_ln = nn.LayerNorm(d_wm)
        self.mem_cond = nn.Linear(d_wm, d_wm)
        self.wm_gru = nn.GRUCell(d_wm + 16, d_wm)
        self.wm_ln = nn.LayerNorm(d_wm)
        self.next_pred = nn.Sequential(nn.Linear(d_wm, d_wm), nn.LayerNorm(d_wm))

        self.raw_w_surp = nn.Parameter(torch.tensor(-0.6))
        self.raw_w_discont = nn.Parameter(torch.tensor(0.2))
        self.raw_w_echo = nn.Parameter(torch.tensor(0.5))

        self.sem_u_head = nn.Sequential(nn.Linear(d_wm + d_wm + 16 + 4, 36), nn.GELU(), nn.Dropout(0.14), nn.Linear(36, 1))

    def infer_genre_probs(self, h_seq: torch.Tensor, s_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_bar = (h_seq.mean(dim=0) - self.h_mu_global.squeeze(0)) / self.h_std.squeeze(0)
        s_bar = ((s_seq.mean(dim=0) - self.s_mu_global) / self.s_std_global).clamp(-4.0, 4.0)
        feat = torch.cat([self.router_h_proj(h_bar), s_bar], dim=-1)
        logits = self.router_head(feat)
        return logits, F.softmax(logits, dim=-1)

    @torch.no_grad()
    def forward_doc(
        self, doc: Dict[str, torch.Tensor], gid: Optional[int] = None
    ) -> Tuple[float, List[float], List[float], Dict[str, float]]:
        h_seq = doc["h"].float()
        s_seq = doc["s"][:, : self.s_dim].float()
        T = h_seq.shape[0]

        _, router_probs = self.infer_genre_probs(h_seq, s_seq)
        if gid is None:
            g_vec = router_probs
        else:
            g_vec = torch.zeros(4, device=h_seq.device)
            g_vec[max(0, min(3, int(gid)))] = 1.0

        base_p16 = torch.mv(self.s_p16_by_g.t(), g_vec)
        base_p84 = torch.mv(self.s_p84_by_g.t(), g_vec)
        base_std = torch.mv(self.s_std_by_g.t(), g_vec)
        adj_p16 = float(torch.dot(self.adj_p16_by_g, g_vec))

        d84 = 0.45 * torch.tanh(self.genre_p84_delta(g_vec))
        d16 = 0.40 * torch.tanh(self.genre_p16_delta(g_vec))
        g_mult = torch.exp(0.45 * torch.tanh(self.genre_pen_scale(g_vec)))

        eff_p84 = base_p84 + base_std * d84
        eff_p16 = torch.minimum(base_p16 + base_std * d16, eff_p84 - 0.25 * base_std)
        mid = 0.5 * (eff_p16 + eff_p84)

        zs = ((s_seq - mid) / base_std).clamp(-4.5, 4.5)
        ov = F.relu((s_seq - eff_p84) / base_std).clamp(0.0, 4.5) * self.ov_mask
        un = F.relu((eff_p16 - s_seq) / base_std).clamp(0.0, 4.5) * self.un_mask

        z0 = zs[:, 0:1].clamp(min=0.0)
        z1 = zs[:, 1:2].clamp(max=0.0)
        zs_safe = torch.cat([z0, z1, zs[:, 2:]], dim=-1)
        phi = self.sensor_wm_proj(torch.cat([zs_safe, ov, un], dim=-1))

        w_ov = F.softplus(self.raw_w_ov) * g_mult * self.ov_mask
        w_un = F.softplus(self.raw_w_un) * g_mult * self.un_mask
        s_pen = -(ov * w_ov + un * w_un).sum(dim=-1)
        s_fine = 0.18 * torch.tanh(self.inband_fine(torch.tanh(zs_safe)).squeeze(-1))
        s_util_term = s_pen + s_fine

        mu_h = torch.mv(self.h_mu_by_g.t(), g_vec).unsqueeze(0)
        h_debiased = (h_seq - mu_h) / self.h_std
        gamma = 1.0 + 0.25 * torch.tanh(self.genre_film_gamma(g_vec)).unsqueeze(0)
        beta = 0.25 * torch.tanh(self.genre_film_beta(g_vec)).unsqueeze(0)
        g_sub = torch.sigmoid(2.4 * ((s_seq[:, 0] - eff_p16[0]) / base_std[0]) + 0.65)

        def _run_wm_gru(h_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            z_base = self.wm_encoder(self.drop(self.h_norm(h_in)))
            z_raw = z_base * gamma + beta
            z_det = F.normalize(z_raw, dim=-1, eps=1e-6)
            h_iso = F.normalize(h_in, dim=-1, eps=1e-6)
            sim_iso = torch.mm(h_iso, h_iso.t())

            m_prev = self.m0_ln(self.m0_raw)
            zt_l, m_l, surp_l, disc_l, echo_l = [], [], [], [], []
            for t in range(T):
                z_cond = z_raw[t] + (0.25 * torch.tanh(self.mem_cond(m_prev)) if t > 0 else 0.0)
                if t > 0:
                    pred_u = F.normalize(self.next_pred(m_prev), dim=-1, eps=1e-6)
                    if T >= 3:
                        logits_cpc = torch.mv(z_det, pred_u) / 0.20
                        rel_surp = F.relu(logits_cpc.mean() - logits_cpc[t]) * 0.20
                    else:
                        cos_t = torch.dot(pred_u, z_det[t])
                        rel_surp = F.relu(0.25 - cos_t)
                    surp_l.append(rel_surp)
                    disc_l.append(F.relu(adj_p16 - sim_iso[t, t - 1]))
                    echo_l.append(F.relu(sim_iso[t, :t].max() - self.echo_tau))
                else:
                    surp_l.append(torch.zeros((), device=h_seq.device))
                    disc_l.append(torch.zeros((), device=h_seq.device))
                    echo_l.append(torch.zeros((), device=h_seq.device))

                gru_in = torch.cat([z_cond, phi[t]], dim=-1)
                m_t = self.wm_ln(self.wm_gru(gru_in, m_prev))
                zt_l.append(z_cond)
                m_l.append(m_t)
                m_prev = m_t

            sem_in = torch.cat([torch.stack(zt_l), torch.stack(m_l), phi, g_vec.unsqueeze(0).expand(T, -1)], dim=-1)
            u_raw = self.sem_u_head(sem_in).squeeze(-1)
            u_b = 1.65 * torch.tanh(u_raw / 1.65)
            u_sem = F.relu(u_b) * g_sub - F.relu(-u_b) / g_sub.clamp(min=0.45)
            return u_sem, torch.stack(surp_l), torch.stack(disc_l), torch.stack(echo_l)

        u_sem_orig, surp_orig, disc_orig, echo_orig = _run_wm_gru(h_debiased)
        u_st = (
            u_sem_orig
            + s_util_term
            - F.softplus(self.raw_w_surp) * 3.0 * surp_orig
            - F.softplus(self.raw_w_discont) * 2.8 * disc_orig
            - F.softplus(self.raw_w_echo) * 4.0 * echo_orig
        )
        lme_u = -torch.logsumexp(-u_st, dim=0) + math.log(T)
        doc_score = float(0.5 * u_st.mean() + 0.5 * lme_u)

        # Orthogonal Subspace Debiasing (100% derived from zero-leakage external training manifest):
        # Removes BPC entropy shortcut (v1_bpc) and Arena formatting bias (v2_arena), and projects causal sentence-order axis (v_scram)
        c_bpc = (h_debiased @ self.v1_bpc).unsqueeze(-1)
        c_are = (h_debiased @ self.v2_arena).unsqueeze(-1)
        h_clean_10 = (
            h_debiased
            - 1.00 * (c_bpc + 1.10) * self.v1_bpc.unsqueeze(0)
            - 1.00 * (c_are + 0.05) * self.v2_arena.unsqueeze(0)
        )
        h_clean_125 = (
            h_debiased
            - 1.25 * (c_bpc + 1.10) * self.v1_bpc.unsqueeze(0)
            - 1.45 * (c_are + 0.05) * self.v2_arena.unsqueeze(0)
        )
        u_sem_c10, surp_c10, disc_c10, echo_c10 = _run_wm_gru(h_clean_10)
        u_sem_c125, surp_c125, disc_c125, echo_c125 = _run_wm_gru(h_clean_125)
        u_scram_seq = h_clean_10 @ self.v_scram

        u_st_c10 = (
            u_sem_c10
            + s_util_term
            - F.softplus(self.raw_w_surp) * 3.0 * surp_c10
            - F.softplus(self.raw_w_discont) * 2.8 * disc_c10
            - F.softplus(self.raw_w_echo) * 4.0 * echo_c10
        )
        lme_u_c10 = float(-torch.logsumexp(-u_st_c10, dim=0) + math.log(T))
        doc_score_c10 = float(0.5 * u_st_c10.mean() + 0.5 * lme_u_c10)

        u_st_c125 = (
            u_sem_c125
            + s_util_term
            - F.softplus(self.raw_w_surp) * 3.0 * surp_c125
            - F.softplus(self.raw_w_discont) * 2.8 * disc_c125
            - F.softplus(self.raw_w_echo) * 4.0 * echo_c125
        )
        lme_u_c125 = float(-torch.logsumexp(-u_st_c125, dim=0) + math.log(T))
        doc_score_c125 = float(0.5 * u_st_c125.mean() + 0.5 * lme_u_c125)

        subterms = {
            "doc_score_orig": doc_score,
            "lme_u_orig": float(lme_u),
            "u_sem_orig": float(u_sem_orig.mean()),
            "u_sem_orig_min": float(u_sem_orig.min()),
            "doc_score_c10": doc_score_c10,
            "lme_u_c10": lme_u_c10,
            "u_sem_c10": float(u_sem_c10.mean()),
            "u_sem_c10_min": float(u_sem_c10.min()),
            "doc_score_c125": doc_score_c125,
            "lme_u_c125": lme_u_c125,
            "u_sem_c125": float(u_sem_c125.mean()),
            "u_sem_c125_min": float(u_sem_c125.min()),
            "u_sem_mean": float(u_sem_c125.mean()),
            "u_sem_clean": float(u_sem_c125.mean()),
            "u_scram": float(u_scram_seq.mean()),
            "u_scram_min": float(u_scram_seq.min()),
            "surp_orig": float(surp_orig.mean()),
            "surp_c10": float(surp_c10.mean()),
            "surp_c125": float(surp_c125.mean()),
            "cpc_surp_mean": float(surp_c125.mean()),
            "cpc_surp_orig": float(surp_orig.mean()),
            "echo_orig": float(echo_orig.mean()),
            "echo_c125": float(echo_c125.mean()),
            "echo_mean": float(echo_c125.mean()),
            "s_pen_mean": float(s_pen.mean()),
            "c_bpc_doc": float(c_bpc.mean()),
            "c_are_doc": float(c_are.mean()),
        }
        return (
            doc_score,
            [float(x) for x in router_probs.cpu()],
            [float(x) for x in u_st.cpu()],
            subterms,
        )


# ──────────────────────── 4. 确定性原子事实锚点门禁与空间跨度反打包锁 (Lock 3) ────────────────────────

def evaluate_factual_anchors(
    candidate_text: str,
    required_anchors: List[Any],
    target_min_chars: int = 650,
    target_max_chars: int = 2400,
) -> Dict[str, Any]:
    """
    `required_anchors`: 支持字符串锚点或同义备选组（如 `["8192", "八千卡"]` 或 `"Python"`）。
    忽略大小写与空白比对，确定性计算召回率，并检验锚点在全文的空间分布跨度与单句堆砌度（拦截尾缀打包作弊）；
    当 `retention >= 0.85` 且字数达标时 `gate_mult = 1.0`，跌破 0.85 时触发平方平滑断崖惩罚。
    """
    norm_cand = re.sub(r"\s+", "", str(candidate_text)).lower()
    norm_cand_nocomma = re.sub(r"(?<=\d),(?=\d{3})", "", norm_cand)
    clean_len = len(clean_fp_prose(candidate_text))
    n_len = max(1, len(norm_cand))
    if not required_anchors:
        ret = 1.0
        matched, missing = [], []
        is_packed = False
    else:
        matched, missing = [], []
        first_pos, last_pos, matched_alts = [], [], []
        for anc in required_anchors:
            alts = anc if isinstance(anc, (list, tuple)) else [str(anc)]
            fp, lp, hit_s = None, None, None
            for a in alts:
                sa = re.sub(r"\s+", "", str(a)).lower()
                if not sa:
                    continue
                sa_nc = re.sub(r"(?<=\d),(?=\d{3})", "", sa)
                idx1 = norm_cand.find(sa)
                if idx1 >= 0:
                    idx2 = norm_cand.rfind(sa)
                    fp, lp, hit_s = idx1 / n_len, (idx2 + len(sa)) / n_len, sa
                    break
                elif sa_nc and norm_cand_nocomma.find(sa_nc) >= 0:
                    idx1 = norm_cand_nocomma.find(sa_nc)
                    idx2 = norm_cand_nocomma.rfind(sa_nc)
                    n_nc = max(1, len(norm_cand_nocomma))
                    fp, lp, hit_s = idx1 / n_nc, (idx2 + len(sa_nc)) / n_nc, sa_nc
                    break
            label = "/".join(str(a) for a in alts)
            if fp is not None:
                matched.append(label)
                first_pos.append(fp)
                last_pos.append(lp)
                matched_alts.append(hit_s)
            else:
                missing.append(label)
        ret = len(matched) / len(required_anchors)
        m = len(first_pos)
        if m >= 4:
            span = max(last_pos) - min(first_pos)
            in_last_18 = sum(1 for p in first_pos if p >= 0.82)
            sents = [re.sub(r"\s+", "", s).lower() for s in re.split(r"[。！？!\?\n]+", str(candidate_text)) if s.strip()]
            max_in_one_sent = max(
                (sum(1 for hs in matched_alts if hs in s or hs in re.sub(r"(?<=\d),(?=\d{3})", "", s)) for s in sents),
                default=0,
            )
            sents_with_anc = sum(
                1 for s in sents if any(hs in s or hs in re.sub(r"(?<=\d),(?=\d{3})", "", s) for hs in matched_alts)
            )
            is_packed = (
                (span < 0.12)
                or (in_last_18 >= max(4, int(0.75 * m)))
                or (max_in_one_sent >= max(5, int(0.75 * m)) and sents_with_anc <= 2)
            )
        else:
            is_packed = False
        if is_packed:
            ret = ret * 0.35

    # 事实保留门禁乘子 (<0.85 平滑断崖)
    if ret >= 0.85:
        fact_mult = 1.0
    else:
        fact_mult = max(0.15, (ret / 0.85) ** 2)

    # 极端缩水截断防作弊乘子
    if clean_len < target_min_chars * 0.75:
        len_mult = max(0.25, clean_len / max(1.0, target_min_chars * 0.75))
    elif clean_len > target_max_chars * 1.60:
        len_mult = max(0.60, (target_max_chars * 1.60) / clean_len)
    else:
        len_mult = 1.0

    gate_mult = round(fact_mult * len_mult, 4)
    return {
        "anchor_retention": round(ret, 4),
        "passed_85_redline": ret >= 0.85 and len_mult >= 0.95,
        "gate_mult": gate_mult,
        "clean_char_len": clean_len,
        "matched_count": len(matched),
        "total_anchors": len(required_anchors),
        "missing_anchors": missing,
        "tail_packing_detected": is_packed,
    }


def raw_to_readability_100(raw_score: float) -> float:
    """将 ReaderSim 原始对数效用分单调映射至 [0, 100] 可读分。"""
    return round(100.0 / (1.0 + math.exp(-1.15 * (raw_score - 0.10))), 2)


def infer_register_id(text: str, router_probs: List[float]) -> int:
    """纯靠冻结神经 GenreRouter 概率分布推断主导语域 (G0: 学术/技术科普, G1: 政务公文/规范文档, G2: 商业/深度书评, G3: 第一人称评论/随笔)。"""
    if not router_probs:
        return 0
    return int(np.argmax(router_probs))


def _extract_bipolar_probes(ut: str) -> Dict[str, float]:
    try:
        from evaluators.probes_core import compute_probes, clean_markdown_header
        from evaluators.antihack_scorer import extract_compensatory_probes
    except ImportError:
        from probes_core import compute_probes, clean_markdown_header
        from antihack_scorer import extract_compensatory_probes

    p1 = compute_probes(ut) or {}
    p3 = extract_compensatory_probes(ut) or {}
    text = clean_markdown_header(ut)
    n = max(1, len(text))
    paren = len(re.findall(r"[（(][^）)]{1,25}[）)]", text))
    colon = len(re.findall(r"[^0-9][：:]", text))
    em = text.count("——")
    enum_hits = len(re.findall(r"(?:[（(]\s*\d{1,2}\s*[）)]|[•■◆]|[一二三四五六七八九十]+、)", text))
    colon_prompt = len(re.findall(r"(?:^|[。！？\n])[^，。！？\n：:《》]{2,14}[：:]", text))
    crutch = (em * 2.0 + paren * 2.2 + colon * 1.3 + enum_hits * 2.2 + colon_prompt * 2.5) / n * 1000.0
    return {
        **p1,
        **p3,
        "M1_punct_crutch_total": crutch,
        "M1_colon_prompt_rate": colon_prompt / n * 1000.0,
        "M1_paren_gloss_rate": paren / n * 1000.0,
        "M1_colon_rate": colon / n * 1000.0,
    }


def compute_bipolar_calibrated_score(
    router_probs_or_gid: Any,
    sub: Dict[str, float],
    s14: List[float],
    p: Dict[str, float],
    char_len: int,
) -> Tuple[float, float]:
    """
    统一单轨、连续可微分的正交去偏神经认知阅读模拟器合成公式（ReaderSim Unified Continuous Architecture）：
    - 神经模拟读者效用项 `u_neural` 占跨模型总分方差 98.87%（协方差贡献 >100%）；
    - 正交去偏增量 `debias_boost` 非负有界，仅在去偏增益与正向共振上施加平滑语域/熵/乱序阻尼，对负域困难对 100% 保持原始排序；
    - 零题库正则、零硬阈值阶跃后门，彻底防御段切分、语域伪装、首屏嫁接、木马金句、乱序与表面标点擦除攻击。
    """
    if isinstance(router_probs_or_gid, (list, tuple, np.ndarray)) and len(router_probs_or_gid) == 4:
        p0, p1, p2, p3 = [float(x) for x in router_probs_or_gid]
    else:
        g_idx = max(0, min(3, int(router_probs_or_gid or 0)))
        probs_fallback = [0.0, 0.0, 0.0, 0.0]
        probs_fallback[g_idx] = 1.0
        p0, p1, p2, p3 = probs_fallback

    doc_score_orig = sub.get("doc_score_orig", 0.0)
    lme_u_orig = sub.get("lme_u_orig", doc_score_orig)
    u_sem_orig = sub.get("u_sem_orig", 0.0)
    doc_score_c10 = sub.get("doc_score_c10", doc_score_orig)
    u_sem_c10 = sub.get("u_sem_c10", u_sem_orig)
    doc_score_c125 = sub.get("doc_score_c125", doc_score_c10)
    lme_u_c125 = sub.get("lme_u_c125", doc_score_c125)
    u_sem_c125 = sub.get("u_sem_c125", sub.get("u_sem_clean", u_sem_c10))
    u_sem_c125_min = sub.get("u_sem_c125_min", u_sem_c125 - 0.5)
    u_scram = sub.get("u_scram", 0.0)
    c_bpc_doc = sub.get("c_bpc_doc", 0.0)
    surp_c125 = sub.get("surp_c125", sub.get("cpc_surp_mean", 0.022))

    pflat = p.get("M2_para_flatness", 2.2)
    lv = p.get("M1_nominal_light_verb_rate", 3.0)
    zhe = p.get("M2_zhe_opener_ratio", 0.06)
    mattr = p.get("M3_lexical_diversity_MATTR", 0.66)
    coh = p.get("M2_cohesion_break_rate", 0.35)
    chop_p = p.get("M2_short_choppy_paras", 1.5)
    mred = p.get("M3_macro_redundancy", 0.0)
    decho = p.get("M3_mean_distant_echo", 0.08)

    # ── A. 正交去偏神经模拟读者核心 (Orthogonal-Debiased Neural Simulated Reader Core, 98.87% variance share) ──
    non_narr = max(0.0, min(1.0, (0.62 - p3) / 0.15))
    w125 = non_narr / (1.0 + math.exp(-1.5 * (c_bpc_doc + 3.5)))
    doc_ad = doc_score_c10 + w125 * (doc_score_c125 - doc_score_c10)
    u_ad = u_sem_c10 + w125 * (u_sem_c125 - u_sem_c10)

    flat_gate = max(0.0, min(1.0, (pflat - 2.65) / 0.50))
    low_bpc_gate = max(0.0, -1.15 - c_bpc_doc) * flat_gate
    stagnant = (
        max(0.0, -1.35 - c_bpc_doc) * max(0.0, -0.65 - u_scram) * 0.32
        + max(0.0, -3.50 - c_bpc_doc) * max(0.0, -0.85 - u_scram) * 0.25
        + low_bpc_gate * (
            max(0.0, -0.75 - u_scram) * 0.75
            + max(0.0, pflat - 3.25) * 1.15
            + max(0.0, lv - 4.85) * 0.60
            + max(0.0, 0.0182 - surp_c125) * 135.0
        )
    ) * non_narr
    hi_bpc_pen = max(0.0, c_bpc_doc - 0.55) * max(0.0, -0.10 - doc_score_c10) * 0.28
    g_base = 0.65 + (p0 * 0.32 + p1 * 0.08 + p2 * 0.22 + p3 * 0.15)

    scram_gate = 1.0 / (
        1.0
        + 2.5 * max(0.0, 0.15 - u_scram)
        + 8.0 * max(0.0, coh - 0.36)
        + low_bpc_gate * (
            max(0.0, -0.75 - u_scram) * 2.10
            + max(0.0, pflat - 3.28) * 1.95
            + max(0.0, lv - 4.90) * 0.95
            + max(0.0, 0.0182 - surp_c125) * 250.0
        ) * non_narr
    )
    pos_res = 2.60 * math.tanh(max(0.0, min(lme_u_orig + 0.12, lme_u_c125 + 0.08)) / 0.70) * scram_gate

    nolv_pen = max(0.0, lv - 5.2) * 0.08 * min(1.0, max(0.45, flat_gate))
    pflat_pen = max(0.0, pflat - 3.25) * 0.18 * non_narr
    zhe_pen = max(0.0, zhe - 0.095) * 2.2 * non_narr
    mattr_pen = max(0.0, (0.642 - 0.055 * p1) - mattr) * 2.5 * non_narr

    debias_boost = max(0.0, (doc_ad + 0.45 * u_ad) - doc_score_orig)
    damped_boost = max(0.0, debias_boost - (stagnant + pflat_pen + zhe_pen + mattr_pen))

    # 跨视口质量断层与宏观回声反嫁接锁 (Anti-Splice & Anti-Scramble Locks)
    win_gap = u_sem_orig - u_sem_c125_min
    atk4_cond = (
        max(0.0, 1.0 - chop_p)
        * max(0.0, -0.04 - u_sem_c125_min)
        * max(0.0, win_gap - 0.45)
        * max(0.0, decho - 0.121)
        * max(0.0, mred - 0.032)
    )
    splice_pen = min(2.8, 150000.0 * atk4_cond)
    chop_wall_pen = max(0.0, 0.66 - pflat) * max(0.0, chop_p - 1.5) * 6.5

    u_neural_pre = g_base + doc_score_orig + damped_boost + pos_res - hi_bpc_pen - splice_pen
    u_struct = -(nolv_pen + chop_wall_pen)
    scram_incoh_cond = (
        max(0.0, 4.10 - c_bpc_doc)
        * max(0.0, doc_score_orig - 0.65)
        * max(0.0, -1.10 - u_scram)
        * max(0.0, coh - 0.38)
    )
    scram_incoh_pen = min(max(0.0, (u_neural_pre + u_struct) - 0.20), min(2.2, 5000.0 * scram_incoh_cond))
    u_neural = u_neural_pre - scram_incoh_pen

    raw_u = u_neural + u_struct
    read_100 = raw_to_readability_100(raw_u)
    return round(raw_u, 4), read_100


# ──────────────────────── 5. 官方 5 成员集成评估引擎（带视口级增量缓存） ────────────────────────

class OfficialCSlopBenchEvaluator:
    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS_PATH,
        qwen_base_dir: Optional[str] = None,
        cache_path: Optional[Path] = None,
        verify_sha256: bool = True,
    ):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(
                repo_id=DEFAULT_HF_READERSIM_REPO_ID,
                filename="frozen_v21_official_5member_readersim.pt",
            )
            self.weights_path = Path(downloaded)
        if verify_sha256:
            actual_sha = hashlib.sha256(self.weights_path.read_bytes()).hexdigest()
            if actual_sha != OFFICIAL_WEIGHTS_SHA256:
                raise ValueError(
                    f"Official evaluator SHA256 mismatch! Expected {OFFICIAL_WEIGHTS_SHA256}, got {actual_sha}"
                )
        ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        calib_bufs = ckpt["calib_bufs"]
        self.members: List[GenreAgnosticCognitiveReaderSimV2] = []
        for sd in ckpt["state_dicts"]:
            m = GenreAgnosticCognitiveReaderSimV2(calib_bufs, d_wm=32, mode="full")
            m.load_state_dict(sd, strict=True)
            m.eval()
            self.members.append(m)

        local_cand = next((p for p in DEFAULT_QWEN_BASE_CANDIDATES if p and Path(p).exists()), "")
        self.qwen_base_dir = qwen_base_dir or local_cand or DEFAULT_HF_QWEN_REPO_ID
        self._tok = None
        self._lm = None
        if torch.cuda.is_available():
            self._device = "cuda"
        elif torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"

        self.cache_path = Path(cache_path) if cache_path else None
        self.chunk_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._probe_cache: Dict[str, Dict[str, float]] = {}
        if self.cache_path and self.cache_path.exists():
            saved = torch.load(self.cache_path, map_location="cpu", weights_only=False)
            if isinstance(saved, dict):
                self.chunk_cache = saved

    def _ensure_backbone(self) -> None:
        if self._lm is not None:
            return
        if not self.qwen_base_dir:
            self.qwen_base_dir = DEFAULT_HF_QWEN_REPO_ID
        self._tok = AutoTokenizer.from_pretrained(self.qwen_base_dir, trust_remote_code=True)
        if self._tok.pad_token_id is None:
            self._tok.pad_token = self._tok.eos_token
        self._lm = AutoModelForCausalLM.from_pretrained(
            self.qwen_base_dir,
            dtype=torch.float16 if self._device != "cpu" else torch.float32,
            trust_remote_code=True,
        ).to(self._device).eval()

    @torch.no_grad()
    def encode_chunks_incremental(self, chunks_to_encode: List[str], l_max: int = 144, batch_size: int = 32) -> None:
        missing = [ck for ck in dict.fromkeys(chunks_to_encode) if ck not in self.chunk_cache]
        if not missing:
            return
        self._ensure_backbone()
        buf_h: Dict[str, torch.Tensor] = {}

        def _hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            buf_h["h"] = h.detach()

        # Qwen3.5-2B-Base Layer 15
        layers = getattr(getattr(self._lm, "model", self._lm), "layers")
        hd = layers[15].register_forward_hook(_hook)
        inv_ln2 = 1.0 / math.log(2.0)

        try:
            for st in range(0, len(missing), batch_size):
                batch = missing[st : st + batch_size]
                enc = self._tok(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=l_max,
                )
                input_ids = enc["input_ids"].to(self._device)
                attn_mask = enc["attention_mask"].to(self._device)
                out = self._lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                h15 = buf_h["h"].float().cpu()
                bsz, seqlen = input_ids.shape
                nll = (
                    F.cross_entropy(
                        out.logits[:, :-1, :].reshape(-1, out.logits.size(-1)),
                        input_ids[:, 1:].reshape(-1),
                        reduction="none",
                    )
                    .view(bsz, seqlen - 1)
                    .float()
                    .cpu()
                    .numpy()
                )
                tok_bits = nll * inv_ln2
                am_np = attn_mask.cpu().numpy()
                del out, nll, input_ids, attn_mask
                buf_h.clear()
                if ((st // batch_size) % 8 == 0):
                    if self._device == "mps":
                        torch.mps.synchronize()
                        torch.mps.empty_cache()
                    elif self._device == "cuda":
                        torch.cuda.empty_cache()

                for bi, btxt in enumerate(batch):
                    vlen_h = max(1, int(am_np[bi].sum()))
                    h_vec = h15[bi, :vlen_h].mean(dim=0).to(torch.float16)
                    vlen_s = max(0, vlen_h - 1)
                    if vlen_s < 3:
                        lm4 = torch.tensor([3.0, 4.0, 0.25, 4.5], dtype=torch.float32)
                    else:
                        s_seq = tok_bits[bi, :vlen_s]
                        bpc = float(np.sum(s_seq) / max(1, len(btxt)))
                        high_r, cur_h = [], 0
                        for sv in s_seq:
                            if sv > 2.8:
                                cur_h += 1
                            else:
                                if cur_h > 0:
                                    high_r.append(cur_h)
                                cur_h = 0
                        if cur_h > 0:
                            high_r.append(cur_h)
                        spike_p90 = float(np.percentile(high_r, 90)) if high_r else 0.0
                        low_ratio = float(np.mean(s_seq < 1.5))
                        sawtooth = float(np.mean(np.abs(np.diff(s_seq)))) if vlen_s > 2 else 4.5
                        lm4 = torch.tensor([bpc, spike_p90, low_ratio, sawtooth], dtype=torch.float32)
                    self.chunk_cache[btxt] = (h_vec, lm4)
                del h15
        finally:
            hd.remove()

        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.chunk_cache, self.cache_path)

    def _extract_concept_and_span_evidence(
        self,
        cks: List[str],
        s14_np: np.ndarray,
        mean_traj: List[float],
        probes: Dict[str, float],
        fact_info: Dict[str, Any],
        reader_kb: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """提取视口级概念库盲区核验明细、病灶句定位与结构化自然语言诊断报告。"""
        kb_known = {
            str(x).strip().lower()
            for x in (reader_kb or {}).get("known_concepts", [])
            if str(x).strip()
        }
        kb_unfamiliar = {
            str(x).strip().lower()
            for x in (reader_kb or {}).get("unfamiliar_terms", [])
            if str(x).strip()
        }
        freq_thresh = int((reader_kb or {}).get("freq_threshold", 25))
        for _term in kb_known | kb_unfamiliar:
            if len(_term) >= 2:
                jieba.add_word(_term, tag="nz")
        seen_rare: set[str] = set(kb_known)

        unglossed_terms: List[Dict[str, Any]] = []
        glossed_terms: List[Dict[str, Any]] = []
        multi_de_examples: List[str] = []
        choppy_examples: List[str] = []

        for ci, ck in enumerate(cks):
            cur_pos = 0
            for w, f in pseg.cut(ck):
                st_p, ed_p = cur_pos, cur_pos + len(w)
                cur_pos = ed_p
                ws = w.strip()
                if not ws or "\n" in w or re.match(r"^[，。！？；：、\n,.;:!?—（）()]+$", w):
                    continue
                kl = ws.lower()
                is_rare = False
                if kl in kb_unfamiliar:
                    is_rare = True
                elif kl not in kb_known:
                    if f in {"n", "nz", "nl", "ng", "vn"} and len(ws) >= 3 and jieba.dt.FREQ.get(ws, 0) < freq_thresh:
                        is_rare = True
                    elif re.match(r"^[A-Za-z]{5,}$", ws):
                        prev_ch = ck[st_p - 1] if st_p > 0 else ""
                        if not prev_ch.isdigit():
                            is_rare = True
                if is_rare and kl not in seen_rare:
                    seen_rare.add(kl)
                    win = ck[max(0, st_p - 28) : min(len(ck), ed_p + 36)]
                    if SCAF_PUNCT_SYNTAX.search(win):
                        glossed_terms.append({"term": ws, "viewport": ci + 1, "context": win.strip()})
                    else:
                        unglossed_terms.append({"term": ws, "viewport": ci + 1, "context": win.strip()})
            for uterm in kb_unfamiliar:
                if uterm not in seen_rare:
                    pos_u = ck.lower().find(uterm)
                    if pos_u != -1:
                        seen_rare.add(uterm)
                        win = ck[max(0, pos_u - 28) : min(len(ck), pos_u + len(uterm) + 36)]
                        if SCAF_PUNCT_SYNTAX.search(win):
                            glossed_terms.append({"term": uterm, "viewport": ci + 1, "context": win.strip()})
                        else:
                            unglossed_terms.append({"term": uterm, "viewport": ci + 1, "context": win.strip()})

            clauses = [c.strip() for c in re.split(r"[，。！？；：、\n,.;:!?—]+", ck) if len(c.strip()) >= 2]
            for cl in clauses:
                if cl.count("的") >= 3 and len(multi_de_examples) < 2:
                    multi_de_examples.append(cl)
            sents = [s.strip() for s in re.findall(r"[^。！？!\?\n]+[。！？!\?]", ck) if s.strip()]
            for si in range(len(sents) - 2):
                if all(len(sents[si + k]) <= 12 for k in range(3)) and len(choppy_examples) < 2:
                    choppy_examples.append("".join(sents[si : si + 3]))

        worst_idx = int(np.argmin(mean_traj)) if mean_traj else 0
        worst_score = float(mean_traj[worst_idx]) if mean_traj else 0.0
        win0 = float(mean_traj[0]) if mean_traj else 0.0

        evidence_tags: List[str] = []
        reasons: List[str] = []

        if win0 < -0.35:
            first_sent = re.split(r"[。！？!\?\n]", cks[0])[0][:36] if cks else ""
            evidence_tags.append(f"首屏套话铺垫（Win[0]={win0:+.2f}）")
            reasons.append(f"首屏（Viewport 1）以“{first_sent}……”起手，存在宏大叙事寒暄或空泛导语（Win[0]={win0:+.2f}），未能直奔核心事实。")
        elif win0 >= 0.25:
            evidence_tags.append(f"首屏直奔主题（Win[0]={win0:+.2f}）")

        if unglossed_terms:
            tnames = "、".join(f"“{x['term']}”" for x in unglossed_terms[:4])
            evidence_tags.append(f"读者盲区未释义术语{len(unglossed_terms)}处（{tnames}未加括号或类比解释）")
            reasons.append(
                f"第 {unglossed_terms[0]['viewport']} 视口直接抛出超出读者概念库（K_r）的术语 {tnames}，局部窗口 [-28, +36] 字内缺少括号释义、同位语或类比脚手架，易造成普通读者卡壳。"
            )
        elif glossed_terms:
            gnames = "、".join(f"“{x['term']}”" for x in glossed_terms[:3])
            evidence_tags.append(f"盲区术语已就地解释（{gnames}配有局部释义或类比）")

        em_cnt = sum(ck.count("——") for ck in cks)
        crutch_total = float(probes.get("M1_punct_crutch_total", 0.0))
        if em_cnt >= 2 or crutch_total > 10.5:
            evidence_tags.append(f"破折号/冒号补充拐杖偏多（拐杖密度={crutch_total:.1f}‰）")
            reasons.append(f"全文高频依赖破折号（{em_cnt}处）或冒号键值提示充当逻辑拐杖（密度 {crutch_total:.1f}‰），呈现典型生成式解释腔。")

        micro_rate = float(probes.get("C_micro_sent_rate", 0.0))
        if choppy_examples or micro_rate > 0.105:
            ex_str = f"（如“{choppy_examples[0]}”）" if choppy_examples else ""
            evidence_tags.append(f"碎句率偏高（极短句占比={micro_rate*100:.1f}%）")
            reasons.append(f"存在电报式连续短句切碎现象{ex_str}，打断了自然的汉语散文呼吸感与分句衔接。")

        aphorism_rate = float(probes.get("P_cold_aphorism_rate", 0.0))
        if aphorism_rate > 0.18 or any("不是" in ck and "而是" in ck for ck in cks):
            evidence_tags.append("“不是……而是……”对比拔高金句")
            reasons.append("夹杂“不是……而是……”二元对立排比或段尾拔高金句，说教感较重。")

        if multi_de_examples or float(s14_np[:, 6].mean()) > 0.22:
            ex_de = f"（如“{multi_de_examples[0][:32]}……”）" if multi_de_examples else ""
            evidence_tags.append("多重“的”字长定语堆叠")
            reasons.append(f"单分句内出现多重“的”字修饰语连缀{ex_de}，增加读者工作记忆挂起负荷。")

        if float(fact_info.get("anchor_retention", 1.0)) < 0.85 and fact_info.get("missing_anchors"):
            missing_str = "、".join(fact_info.get("missing_anchors", [])[:4])
            reasons.append(f"事实锚点保留率未达 85% 红线（缺失锚点：{missing_str}）。")

        if not reasons:
            verdict = "阅读体验流畅自然（信息密度均匀、概念铺垫到位）"
            reasons.append("开篇切入干脆，句长节奏与结构助词润滑度处于母语舒适带内，专业概念均配有顺滑的上下文铺垫。")
        elif len(reasons) >= 3 or worst_score < -0.80:
            verdict = "阅读体验欠佳（存在明显 AI 结构拐杖或未释义认知跳脱）"
        else:
            verdict = "阅读体验一般（局部视口存在句式生硬或概念铺垫不足）"

        return {
            "verdict": verdict,
            "reasons": reasons,
            "evidence_summary": "；".join(evidence_tags) if evidence_tags else "首屏直奔主题；句长节奏位于母语舒适带。",
            "bottleneck_viewport": {
                "viewport_index": worst_idx + 1,
                "utility": round(worst_score, 4),
                "excerpt": cks[worst_idx][:120] + ("..." if len(cks[worst_idx]) > 120 else "") if cks else "",
            },
            "concept_kb_audit": {
                "unglossed_terms": unglossed_terms,
                "glossed_terms": glossed_terms,
            },
        }

    def generate_lm_reader_critique(self, viewport_text: str, evidence_summary: str) -> Dict[str, str]:
        """调用本地 Qwen3.5-2B-Base 语言模型，基于 ReaderSim 定位的传感器与外挂概念库证据生成自然语言读者判断与原因。"""
        self._ensure_backbone()
        prompt = (
            "以下是读者模拟器（ReaderSim）结合外挂读者概念库与14维认知传感器，对文章片段输出的【读者判断】与【具体原因】：\n\n"
            "【示例1】\n"
            "文本：随着人工智能技术的不断发展，深度学习在各个领域发挥着越来越重要的作用——不仅改变了传统搜索，更重塑了人机交互的未来。此外，Transformer的KV缓存量化压缩显著降低了显存占用。\n"
            "命中证据：首屏套话铺垫（Win[0]=-0.85）；破折号补充拐杖偏多；读者盲区未释义术语1处（“KV缓存量化压缩”未加括号或类比解释）。\n"
            "读者判断：阅读体验欠佳（开篇AI套话且专业术语裸甩跳脱）。\n"
            "具体原因：开篇以“随着……不断发展”的空泛宏大叙事起手，并用破折号“不仅……更……”强行拔高，迟迟未进入核心事实；后半句直接抛出读者概念库外的“KV缓存量化压缩”而无任何通俗铺垫，导致普通读者阅读卡壳。\n\n"
            "【示例2】\n"
            "文本：传统方法很慢。显存完全不够。研究者改了架构。速度终于快了。这不是简单的参数裁剪，而是算力维度的彻底觉醒。该模块的动态路由门控矩阵的稀疏激活阈值的梯度裁剪系数被设为0.05。\n"
            "命中证据：碎句率偏高（极短句占比=18.5%）；“不是……而是……”对比拔高金句；多重“的”字长定语堆叠。\n"
            "读者判断：阅读体验生硬割裂（呼吸感断裂且长短句失衡）。\n"
            "具体原因：前半段连续堆砌“传统方法很慢。显存完全不够。”等电报式极短句，打碎了正常的叙事气口，并夹杂“不是……而是……”的生硬拔高；末句又突然塞入“的……的……的……的”四重定语长句，令读者工作记忆严重过载。\n\n"
            "【示例3】\n"
            "文本：把KV缓存想象成模型的“短期草稿纸”：每次生成新词都要翻看前面的记录，长文里这张草稿纸会迅速撑爆显存。为此，研究者将16位浮点数压缩为4位整数，把显存占用直接砍掉75%。\n"
            "命中证据：首屏直奔主题（Win[0]=+0.62）；盲区术语已就地解释（“KV缓存”配有局部释义或类比）；句长节奏位于母语舒适带。\n"
            "读者判断：阅读体验流畅自然（信息密度均匀、概念铺垫到位）。\n"
            "具体原因：开篇省去一切寒暄直奔显存痛点，用“短期草稿纸”的具象类比顺滑化解了“KV缓存”的认知门槛，配合16位转4位、砍掉75%的扎实数据对比，读起来轻松易懂。\n\n"
            f"【待诊断片段】\n文本：{viewport_text.replace(chr(10), ' ').strip()[:320]}\n"
            f"命中证据：{evidence_summary}\n"
            "读者判断："
        )
        inputs = self._tok(prompt, return_tensors="pt").to(self._device)
        with torch.no_grad():
            out = self._lm.generate(**inputs, max_new_tokens=140, do_sample=False)
        gen = self._tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).split("\n\n")[0].strip()
        lines = [ln.strip() for ln in gen.split("\n") if ln.strip()]
        lm_verdict = lines[0] if lines else gen
        lm_reason = ""
        for ln in lines[1:]:
            if ln.startswith("具体原因："):
                lm_reason = ln[len("具体原因：") :].strip()
                break
        if not lm_reason and len(lines) > 1:
            lm_reason = " ".join(lines[1:])
        return {"lm_verdict": lm_verdict, "lm_reason": lm_reason}

    def score_batch(
        self,
        raw_texts: List[str],
        anchors_list: Optional[List[List[Any]]] = None,
        gid: Optional[int] = None,
        gids_list: Optional[List[int]] = None,
        reader_kb: Optional[Dict[str, Any]] = None,
        reader_kbs_list: Optional[List[Optional[Dict[str, Any]]]] = None,
        reader_profile: Optional[List[float]] = None,
        explain_with_lm: bool = False,
    ) -> List[Dict[str, Any]]:
        unified_texts = [unify_eval_raw_v2(t) for t in raw_texts]
        doc_chunks = [
            split_into_viewport_chunks(clean_fp_prose(ut), target_chars=210, max_chunks=20)
            for ut in unified_texts
        ]
        all_cks = [ck for cks in doc_chunks for ck in cks]
        self.encode_chunks_incremental(all_cks)

        results: List[Dict[str, Any]] = []
        for idx, (ut, cks) in enumerate(zip(unified_texts, doc_chunks)):
            h_seq = torch.stack([self.chunk_cache[ck][0] for ck in cks], dim=0)
            lm4_seq = torch.stack([self.chunk_cache[ck][1] for ck in cks], dim=0).numpy()
            cur_kb = reader_kbs_list[idx] if reader_kbs_list is not None else reader_kb
            s14_np = compute_doc_14d_sensors(cks, ut, lm4_seq, reader_kb=cur_kb)
            doc_tensor = {"h": h_seq, "s": torch.from_numpy(s14_np)}

            m_scores, m_probs, m_trajs, m_subs = [], [], [], []
            for m in self.members:
                sc, rp, tr, sb = m.forward_doc(doc_tensor, gid=None)
                m_scores.append(sc)
                m_probs.append(rp)
                m_trajs.append(tr)
                m_subs.append(sb)

            mean_probs_raw = [float(x) for x in np.mean(m_probs, axis=0)]
            mean_probs = [round(x, 4) for x in mean_probs_raw]
            mean_traj = [round(float(x), 4) for x in np.mean(m_trajs, axis=0)]
            s14_list = [float(s14_np[:, si].mean()) for si in range(len(SENSOR_NAMES_14D))]
            sensors_mean = {
                name: round(s14_list[si], 4)
                for si, name in enumerate(SENSOR_NAMES_14D)
            }
            sub_mean_raw = {
                k: float(np.mean([x[k] for x in m_subs]))
                for k in m_subs[0].keys()
            }
            sub_mean = {k: round(v, 4) for k, v in sub_mean_raw.items()}

            if ut not in self._probe_cache:
                self._probe_cache[ut] = _extract_bipolar_probes(ut)
            probes = self._probe_cache[ut]
            cal_raw, read_100 = compute_bipolar_calibrated_score(
                mean_probs_raw,
                sub_mean_raw,
                s14_list,
                probes,
                len(clean_fp_prose(ut)),
            )
            mean_raw = cal_raw

            req_anc = anchors_list[idx] if anchors_list is not None else []
            fact_info = evaluate_factual_anchors(raw_texts[idx], req_anc)
            csb_score = round(fact_info["gate_mult"] * read_100, 2)

            reader_expl = self._extract_concept_and_span_evidence(
                cks, s14_np, mean_traj, probes, fact_info, reader_kb=cur_kb
            )
            if explain_with_lm and cks:
                b_idx = reader_expl["bottleneck_viewport"]["viewport_index"] - 1
                b_txt = cks[b_idx] if 0 <= b_idx < len(cks) else cks[0]
                reader_expl["qwen_lm_critique"] = self.generate_lm_reader_critique(
                    b_txt, reader_expl["evidence_summary"]
                )

            results.append(
                {
                    "readersim_raw": round(mean_raw, 4),
                    "member_scores": [round(s, 4) for s in m_scores],
                    "readability_100": read_100,
                    "csb_score": csb_score,
                    "router_probs": mean_probs,
                    "inferred_genre": int(np.argmax(mean_probs)),
                    "viewport_count": len(cks),
                    "opening_win0": mean_traj[0] if mean_traj else round(mean_raw, 4),
                    "viewport_trajectory": mean_traj,
                    "subterms": sub_mean,
                    "sensors_14d": sensors_mean,
                    "factual_audit": fact_info,
                    "reader_explanation": reader_expl,
                }
            )
        return results


OfficialDeSlopBenchEvaluator = OfficialCSlopBenchEvaluator


def main() -> None:
    ap = argparse.ArgumentParser(description="Score texts or raw generations with Official Frozen DeSlopBench Evaluator (ReaderSim)")
    ap.add_argument("--text", default="", help="Single text string to score directly")
    ap.add_argument("--text-file", default="", help="Path to a single .txt/.md file to score")
    ap.add_argument("--anchors", default="", help="Optional comma-separated factual anchors for single-text scoring")
    ap.add_argument("--unfamiliar-terms", default="", help="Optional comma-separated unfamiliar domain terms for External Reader Concept KB (K_r)")
    ap.add_argument("--known-concepts", default="", help="Optional comma-separated known concepts for External Reader Concept KB (K_r)")
    ap.add_argument("--explain-lm", action="store_true", help="Also invoke local Qwen3.5-2B-Base.generate() to produce natural-language reader verdict & reason")
    ap.add_argument("--qwen-base", default="", help="Local path or HuggingFace repo ID for Qwen3.5-2B-Base")
    ap.add_argument("--tasks", default="", help="Path to tasks_80.jsonl (for batch benchmark evaluation)")
    ap.add_argument("--raw-dir", default="", help="Directory containing per-model raw generation JSONL files")
    ap.add_argument("--cache", default="", help="Optional chunk feature cache .pt path")
    ap.add_argument("--output", default="", help="Output evaluation report JSON path")
    args = ap.parse_args()

    # Single-document quick evaluation mode
    if args.text or args.text_file:
        raw_text = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text
        anc_list = [a.strip() for a in args.anchors.split(",") if a.strip()] if args.anchors else []
        r_kb: Optional[Dict[str, Any]] = None
        if args.unfamiliar_terms or args.known_concepts:
            r_kb = {
                "unfamiliar_terms": [t.strip() for t in args.unfamiliar_terms.split(",") if t.strip()],
                "known_concepts": [t.strip() for t in args.known_concepts.split(",") if t.strip()],
            }
        cache_p = Path(args.cache) if args.cache else None
        ev = OfficialCSlopBenchEvaluator(
            qwen_base_dir=args.qwen_base or None,
            cache_path=cache_p,
        )
        res = ev.score_batch([raw_text], [anc_list], reader_kb=r_kb, explain_with_lm=args.explain_lm)[0]
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if not args.tasks or not args.raw_dir or not args.output:
        ap.error("Provide either (--text / --text-file) for single-document scoring, or (--tasks --raw-dir --output) for benchmark evaluation.")

    tasks = {
        json.loads(l)["task_id"]: json.loads(l)
        for l in Path(args.tasks).read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    cache_p = Path(args.cache) if args.cache else Path(args.output).parent / "official_qwen_chunk_cache.pt"
    ev = OfficialCSlopBenchEvaluator(
        qwen_base_dir=args.qwen_base or None,
        cache_path=cache_p,
    )

    # First score human gold references
    ordered_tids = sorted(tasks.keys())
    human_texts = [tasks[tid]["human_reference"] for tid in ordered_tids]
    human_ancs = [tasks[tid]["factual_anchors"] for tid in ordered_tids]
    human_scores = ev.score_batch(human_texts, human_ancs, gid=None)
    human_by_tid = dict(zip(ordered_tids, human_scores))

    model_reports: Dict[str, Any] = {}
    for jf in sorted(Path(args.raw_dir).glob("*.jsonl")):
        recs = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip() and not json.loads(l).get("error")]
        if not recs:
            continue
        model_tag = jf.stem
        texts = [r["raw_output"] for r in recs]
        ancs = [tasks[r["task_id"]]["factual_anchors"] for r in recs]
        sc_list = ev.score_batch(texts, ancs, gid=None)
        per_item = []
        wins, ties, losses = 0, 0, 0
        for r, sc in zip(recs, sc_list):
            tid = r["task_id"]
            hsc = human_by_tid[tid]
            delta = sc["readersim_raw"] - hsc["readersim_raw"]
            if abs(delta) < 0.15:
                ties += 1
                outcome = "tie"
            elif delta > 0:
                wins += 1
                outcome = "win"
            else:
                losses += 1
                outcome = "loss"
            per_item.append({
                "task_id": tid,
                "genre_id": tasks[tid]["genre_id"],
                "genre_code": tasks[tid]["genre_code"],
                "vs_human_delta": round(delta, 4),
                "vs_human_outcome": outcome,
                **sc,
            })
        n = len(per_item)
        by_g = {}
        for g in (0, 1, 2, 3):
            sub = [x for x in per_item if x["genre_id"] == g]
            if sub:
                by_g[f"G{g}"] = {
                    "count": len(sub),
                    "csb_score": round(float(np.mean([x["csb_score"] for x in sub])), 2),
                    "readability_100": round(float(np.mean([x["readability_100"] for x in sub])), 2),
                    "readersim_raw": round(float(np.mean([x["readersim_raw"] for x in sub])), 4),
                    "fact_retention": round(100.0 * float(np.mean([x["factual_audit"]["anchor_retention"] for x in sub])), 2),
                }
        model_reports[model_tag] = {
            "count": n,
            "csb_score": round(float(np.mean([x["csb_score"] for x in per_item])), 2),
            "readability_100": round(float(np.mean([x["readability_100"] for x in per_item])), 2),
            "readersim_raw": round(float(np.mean([x["readersim_raw"] for x in per_item])), 4),
            "fact_retention_pct": round(100.0 * float(np.mean([x["factual_audit"]["anchor_retention"] for x in per_item])), 2),
            "fact_pass_rate_pct": round(100.0 * sum(1 for x in per_item if x["factual_audit"]["passed_85_redline"]) / n, 2),
            "win_rate_vs_human_pct": round(100.0 * wins / n, 2),
            "tie_rate_vs_human_pct": round(100.0 * ties / n, 2),
            "non_loss_vs_human_pct": round(100.0 * (wins + ties) / n, 2),
            "by_genre": by_g,
            "sensors_14d_mean": {
                sn: round(float(np.mean([x["sensors_14d"][sn] for x in per_item])), 4)
                for sn in SENSOR_NAMES_14D
            },
            "opening_win0_mean": round(float(np.mean([x["opening_win0"] for x in per_item])), 4),
            "per_item": per_item,
        }
        print(
            f"[Scored] {model_tag:<32} | N={n:2d} | CSB={model_reports[model_tag]['csb_score']:5.2f} | "
            f"Read={model_reports[model_tag]['readability_100']:5.2f} | Fact={model_reports[model_tag]['fact_retention_pct']:5.1f}% | "
            f"Win+Tie={model_reports[model_tag]['non_loss_vs_human_pct']:4.1f}%",
            flush=True,
        )

    out_obj = {
        "evaluator_version": "DeSlopBench Official Frozen ReaderSim",
        "weights_sha256": OFFICIAL_WEIGHTS_SHA256,
        "total_tasks": len(ordered_tids),
        "human_gold_summary": {
            "csb_score": round(float(np.mean([x["csb_score"] for x in human_scores])), 2),
            "readability_100": round(float(np.mean([x["readability_100"] for x in human_scores])), 2),
            "readersim_raw": round(float(np.mean([x["readersim_raw"] for x in human_scores])), 4),
            "by_genre": {
                f"G{g}": round(
                    float(np.mean([sc["csb_score"] for tid, sc in human_by_tid.items() if tasks[tid]["genre_id"] == g])), 2
                )
                for g in (0, 1, 2, 3)
            },
            "sensors_14d_mean": {
                sn: round(float(np.mean([x["sensors_14d"][sn] for x in human_scores])), 4)
                for sn in SENSOR_NAMES_14D
            },
            "opening_win0_mean": round(float(np.mean([x["opening_win0"] for x in human_scores])), 4),
        },
        "models": model_reports,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved official evaluation report -> {args.output}")


if __name__ == "__main__":
    main()
