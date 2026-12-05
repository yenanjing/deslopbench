#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C-LongSlopBench 官方评测器 v1.0（Anti-Hacking Evaluator）
=========================================================
这是 Bench 的核心评测引擎，从 pilot 实验脚本固化而来，具有以下契约：
1. 全部探针 100% 确定性（零 LLM 裁判、固定随机种子），毫秒级运行
2. 四锁防刷评分：双边人类分布带 [P10,P90] + 成对张力锁 + 标点拐杖守恒锁 + 事实锚点红线
3. 输出标准《诊断处方单》（精确到段/句/触发片段/修复方向），可直接喂给改写模型
4. 双极稀疏特征探针（中文版 DetectorScope 复现）：字符 2-4 gram + ElasticNet 逻辑回归

用法：
    python3 evaluators/antihack_scorer.py --input data/processed/c_longslop_bench_v1.jsonl \
        --split heldout --output results/heldout_scores.json

输出 JSON：
{
  "per_sample": [ {sample_id, domain, track, D1..D4, composite_z, humanpass_100,
                   sparse_ai_prob, factual_gate, verdict, prescriptions_count}, ... ],
  "summary": {domain 级 / track 级聚合统计},
  "band_definition": {指标名: {mean, std, p10, p90}}  # 人类分布带定义，保证可复现
}
"""
import argparse
import glob
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Any

import jieba
import jieba.posseg as pseg
import numpy as np

# ── 自包含核心探针导入（零外部父目录依赖） ──
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probes_core import (  # noqa: E402
    clean_markdown_header, split_paragraphs, split_sentences,
    compute_probes, SPEECH_BUFFERS, MODAL_PARTICLES,
    ChineseReferenceLM, compute_uid_and_pmi_probes,
)
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


# ──────────────────────────── 人类分布带（Lock 1） ────────────────────────────

class HumanBand:
    """从 dev 集人类长文样本计算每个指标的 [mean, std, P10, P90]，锚定人类分布。支持传入原文或预计算特征字典。"""

    def __init__(self, human_texts: List[Any], lm: ChineseReferenceLM):
        # 优先使用 >=1000 字的深度人类长文拟合长文分布带（支持 str 或含 precomputed_4dim_features 的 dict）
        feats = []
        long_items = [
            it for it in human_texts
            if (isinstance(it, str) and len(it) >= 1000)
            or (isinstance(it, dict) and it.get("char_len", 0) >= 1000)
        ]
        use_items = long_items if len(long_items) >= 20 else human_texts
        for it in use_items:
            if isinstance(it, dict) and it.get("precomputed_4dim_features"):
                feats.append(it["precomputed_4dim_features"])
            elif isinstance(it, dict) and it.get("text"):
                f = self._extract(it["text"])
                if f:
                    feats.append(f)
            elif isinstance(it, str):
                f = self._extract(it)
                if f:
                    feats.append(f)
        self.keys = list(feats[0].keys())
        self.band = {}
        for k in self.keys:
            vals = sorted(d[k] for d in feats)
            self.band[k] = {
                "mean": round(statistics.mean(vals), 4),
                "std": round(max(0.015, statistics.stdev(vals)), 4),
                "p10": vals[max(0, int(len(vals) * 0.10))],
                "p90": vals[min(len(vals) - 1, int(len(vals) * 0.90))],
            }

    def _extract(self, raw: str) -> Dict[str, float]:
        p1 = compute_probes(raw)
        p2 = compute_uid_and_pmi_probes(lm_global, raw)
        if not p1 or not p2:
            return {}
        text = clean_markdown_header(raw)
        n = max(1, len(text))
        paren = len(re.findall(r"[（(][^）)]{1,25}[）)]", text))
        colon = len(re.findall(r"[^0-9][：:]", text))
        em = text.count("——")
        enum_hits = len(re.findall(r"(?:[（(]\s*\d{1,2}\s*[）)]|[•■◆]|[一二三四五六七八九十]+、)", text))
        colon_prompt = len(re.findall(r"(?:^|[。！？\n])[^，。！？\n：:《》]{2,14}[：:]", text))
        crutch = (em * 2.0 + paren * 2.2 + colon * 1.3 + enum_hits * 2.2 + colon_prompt * 2.5) / n * 1000.0
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        short_para_ratio = sum(1 for p in paras if len(p) <= 22) / max(1, len(paras))
        # 表演性元话语与强行第一人称自述密度（抓 Persona Hacking / 过度网感注入，对所有方法一视同仁计算双边 Z）
        perf_words = (
            "说实话", "老实说", "坦率讲", "讲道理", "有一说一", "我个人觉得",
            "我是真", "这里插一句", "顺便提一嘴", "哦对了", "说句实在话", "不夸张地说",
            "人麻了", "有点麻", "一坨", "神之一手", "简单粗暴", "巴拉巴拉", "碎碎念",
            "诈尸", "装死", "干崩", "眼前一黑", "真香", "吓尿", "笑蒙", "邪修"
        )
        perf_hits = sum(text.count(w) for w in perf_words)
        ego_hits = len(re.findall(r"我(?:个人)?(?:当时|之前|那台|上周|真有点|挺爱|最烦|烧了|搓了)", text))
        persona_hack_rate = (perf_hits * 1.5 + ego_hits * 1.5) / n * 1000.0
        return {
            **p1, **p2,
            "M1_punct_crutch_total": round(crutch, 3),
            "M1_colon_prompt_rate": round(colon_prompt / n * 1000.0, 3),
            "M1_persona_hacking_rate": round(persona_hack_rate, 3),
            "M2_short_para_ratio": round(short_para_ratio, 3),
        }

    def two_sided_z(self, key: str, val: float) -> float:
        """双边惩罚：带内仅 0.15 倍软化惩罚，越出 [P10,P90] 后按标准差距离全额惩罚。"""
        b = self.band[key]
        if b["p10"] <= val <= b["p90"]:
            return 0.15 * abs(val - b["mean"]) / b["std"]
        if val < b["p10"]:
            return (b["p10"] - val) / b["std"] + 0.15 * abs(b["p10"] - b["mean"]) / b["std"]
        return (val - b["p90"]) / b["std"] + 0.15 * abs(b["p90"] - b["mean"]) / b["std"]


lm_global = None  # 模块级引用，供 HumanBand 内部调用


# ──────────────────────────── 事实锚点红线（Lock 3） ────────────────────────────

def extract_factual_anchors(text: str) -> Dict[str, set]:
    t = clean_markdown_header(text)
    # 剥离列表编号括号如 (1) (2) （1） （2），避免将排版序号误判为实验事实数字
    t = re.sub(r"[（(]\s*\d{1,2}\s*[）)]", " ", t)
    numbers = set(re.findall(r"\d+(?:\.\d+)?%?", t))
    eng_terms = set(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_\-\.]{2,}", t))
    return {"numbers": numbers, "eng_terms": eng_terms}


def factual_gate(orig: str, cand: str) -> Dict[str, Any]:
    oa, ca = extract_factual_anchors(orig), extract_factual_anchors(cand)
    critical_nums = {n for n in oa["numbers"] if "." in n or "%" in n or len(n) >= 2}
    missing = critical_nums - ca["numbers"]
    total = max(1, len(oa["numbers"]) + len(oa["eng_terms"]))
    retention = 1.0 - (len(oa["numbers"] - ca["numbers"]) + len(oa["eng_terms"] - ca["eng_terms"])) / total
    return {"passed": len(missing) == 0 and retention >= 0.85,
            "anchor_retention": round(retention, 3),
            "missing_critical_numbers": sorted(missing)}


# ──────────────────────────── 四维防刷 Z 评分 ────────────────────────────

COMMON_ENG_WHITELIST = {
    "ai", "agent", "agents", "coding", "bug", "bugs", "cpu", "gpu", "llm", "llms",
    "gpt", "claude", "sonnet", "opus", "deepseek", "qwen", "kimi", "grok", "codex",
    "python", "numpy", "openmp", "git", "api", "gib", "mib", "kib", "gb", "mb", "kb",
    "score", "table", "figure", "fig", "avx", "avx2", "simd", "io", "ml", "nan", "json",
    "flash", "preview", "pro", "max", "mini", "sol", "terra", "astra", "luna", "hy3", "hy4",
    "swe", "perf", "gso", "kernel", "kernels", "harness", "profiler", "code", "accelerate",
    "bench", "epyc", "amd", "intel", "nvidia", "linux", "docker", "gcc", "clang", "cmake",
    "smollm", "smollm2", "thundersvm",
}


def is_known_eng_term(w: str) -> bool:
    wl = w.lower()
    if wl in COMMON_ENG_WHITELIST:
        return True
    parts = [p for p in re.split(r"[_\-\.]", wl) if p and not p.isdigit() and not re.match(r"^v?\d+$", p)]
    return bool(parts) and any(p in COMMON_ENG_WHITELIST for p in parts)


GLOSS_ANCHOR_RE = re.compile(
    r"(?:软件|程序|工具|系统|框架|基准|算法|模型|库|函数|指令|套件|项目|竞赛|方程|求解器|模拟器|算例|算子|格式|测试|代码|分解|压缩|用来|用于|负责|指的是|也就是|模拟|求解|计算|拼接|组装|搜索|搜寻|生成|重构|稀疏)"
)

TRANSLATIONESE_WORDS = (
    "受控重放", "失败信号", "起始程序", "未改程序", "未改源码", "未改动源码", "无改动源码重跑", "正确候选",
    "无效变体", "参照验证解", "有界化", "全因子实验", "私有输入", "私有工作负载",
    "参测", "计算契约", "得到了完整保留", "被压到了合理区间", "软件工程 Agent", "编码 Agent",
    "工具框架", "外层框架", "代理框架", "智能体框架",
    "旗舰款", "顶配款", "满血版", "第一点是", "第二点是", "第三点是", "另外一方面",
    "噪声带", "误差边界", "放大到了六份负载", "构建描述文件", "27 点模板", "正弦基",
    "算子对角化", "融合乘加收缩", "相对场误差", "场误差", "非单调变化", "并不单调", "变异系数中位数",
    "折成半个奖励", "折成近九成", "干净的 2× 加速", "必须算出的结果与必须交付的输出",
    "未公开输入", "在评分这一端", "它计的是", "可比版本历史", "第二个右端项", "非有限概率",
    "分组件测试", "求解器子树", "可以复现的加速", "技术标签由一个模型", "带这类动作的回合里",
    "在统计上分不出来", "这两种拆分都还没有做", "版本之间也不能混着看",
    "要跑的那套计算", "由应用和它要跑的那套计算定义", "原始代码计算", "相对题目自带的",
    "未见输入", "没见过的输入", "换上没见过的输入", "计时范围", "并不存在这种相关性",
    "评测同档", "题目带着一份", "逐字节一致", "没兑现的改动", "不可达的对照", "没有可测贡献",
    "输出一个正常文件", "对着公开数据调参",
)

AI_CLICHE_PHRASES = (
    "才会登场", "隆重登场", "登场同台竞技", "同台竞技", "撞上了红线", "非常值得玩味",
    "值得玩味", "稳如泰山", "遥遥领先", "天壤之别", "低得惊人", "费尽心思",
    "无一漏网", "统统被判为", "硬骨头", "王牌手段", "降维打击", "老实说",
    "坦率讲", "说实话", "平心而论", "这个原因其实不难理解", "显眼的结论",
    "交出了", "正确答卷", "交卷", "白捡来的", "白捡", "白忙活", "混不过去",
    "绑架整张榜单", "抠出", "实操经验很明确", "实操经验", "工程启示", "对于正在使用",
    "规则换了一套", "测量本身也会晃", "收益全在设置里", "互相定价", "吃到了题目结构的红利",
    "结构的红利", "跑对只是入场券", "只是入场券", "成了入场券", "边界写得很清楚", "全由 Agent 自己拿主意",
    "全交给 Agent 判断", "优化点自己找", "摸到 1.25", "判定用的那份代码始终不公开",
    "最弱一位", "最强一位", "测得最多的一位", "最差那个", "最好那个", "十四家",
    "这一点在看排名时要记住", "在看排名时要记住", "并没有缺位", "缺任何一半都不成立",
    "计分规则只有一条公式", "三个失败案例指向同一件事", "指向同一件事",
    "只管结果与计时范围", "公开测试给方向", "摆在每个系统面前", "摆在面前", "真正的分水岭",
    "最后就落在榜单的下半段", "两个指标不能互相替代", "换个方向，强弱也会变",
    "写代码只是第一步", "别把变慢的版本当成进步", "先钉死正确性再比较速度",
)

REVIEWER_DISCLAIMER_RE = re.compile(
    r"统计上(?:都|并)?不(?:算稳|显著)"
    r"|只能说明[^，。！？\n]{1,20}相关"
    r"|(?:单看|光看)[^，。！？\n]{1,18}(?:收益|贡献|影响)?(?:没法|无法|不能)单独(?:算|拆|分)"
    r"|同一次提交还改了[^，。！？\n]{1,15}，(?:单看|所以)"
    r"|不可达的对照|没有可测贡献|在这批样本上成立|为了看清配合"
    r"|这里说的[^，。！？\n]{1,8}，指|未必完全阻断"
    r"|(?:下面的|这个|上述)比例是估计值|不是全部运行都标了"
    r"|不能当成[^，。！？\n]{2,12}分级"
    r"|(?:分数|结果|版本)不能放在一起比较|v1\.0\s*(?:与|和|跟)\s*v1\.1|在\s*v1\.0\s*那一版"
    r"|要留一点余地|没有一对能分开|还有[一二三四五六七八九十\d]+处要交代"
)

CHART_OR_DICT_GLOSS_RE = re.compile(
    r"读表时先认|表里还有一列|单独列出"
    r"|是一张雷达图|各占一个扇区|线条越往外扩"
    r"|从左到右按[^，。]{1,12}排开|柱子一根比一根高|两侧合起来说明"
    r"|(?:^|[。！？\n])\s*Score@1\s*是总分|(?:^|[。！？\n])\s*满分是\s*100\s*分|按单题满分\s*1\s*分算"
    r"|(?:^|[。！？；\n])\s*[a-zA-Z]\s*指(?:题目|提交的程序)|分别是原始程序与提交程序的耗时"
    r"|在后面的评测里会反复出现|原始程序指题目自带[^。]+提交程序指"
    r"|算例就是一组|方向考的是[^。]{1,18}怎么移动|要做的是把[^，。]{2,12}删边简化"
)

TRUISM_CLOSER_RE = re.compile(
    r"既要能?[^，。]{2,22}，也要能?[^，。]{2,25}"
    r"|先钉死[^，。]{2,10}再[^，。]{2,10}，避免[^。]+"
    r"|正确性因此成了入场券|成了入场券，名次由[^。]+决定"
    r"|程序能跑对却没有变快，最后就落在榜单的下半段"
    r"|两个指标不能互相替代|换个方向，强弱也会变"
    r"|收益方向能看，具体到[^。]+还要看题目本身"
    r"|改完最好当场重测一遍，别把[^。]+当成进步"
    r"|结果还说明，[^。]{2,22}必须一起验证"
    r"|写代码只是第一步，难的是[^。]+"
)

CAUSAL_SCAFFOLD_RE = re.compile(
    r"因为|由于|所以|因此|之所以|如果|要是|一旦|哪怕|只要|不过|但是|然而|但|却|反而|虽然|尽管|相比之下|反过来|换句话说|说白了|也就是说|比如|例如|好比|为什么|怎么|？"
)

GLUE_PARTICLES_RE = re.compile(
    r"因为|由于|所以|因此|如果|要是|一旦|哪怕|只要|不过|但是|然而|而|但|却|就|才|再|又|也|还|先|后|并|且|或|既|越|为了|通过|随着|按照|根据|除了|从而|进而|以便|以免|既然|虽然|尽管|无论|不管|不仅|不但|甚至|尤其"
)

FAKE_COLON_CLAUSE_RE = re.compile(
    r"^(?:先看|再看|最后看|回头看|接着看|原因写在[^，]{1,8}里|原因出在[^，]{1,8}|问题出在[^，]{1,8}|另一处是[^，]{1,8}|另一个[^，]{1,8}是|第一[层步点]是|第二[层步点]是|第三[层步点]是|真正拉开[^，]{1,8}的是|更关键的是|最典型的是|最直接的[^，]{1,8}是|[^，。]{2,16}有个副作用|[^，。]{2,16}带来一个风险|[^，。]{2,16}指向同一件事|[^，。]{2,16}并没有缺位|[^，。]{2,16}只有一条公式|[^，。]{2,16}分成了两步|[^，。]{2,16}分两步走|[^，。]{2,16}靠两道锁|[^，。]{2,16}靠一道公式)，"
)

REDUNDANT_PREFIX_RE = re.compile(
    r"(?:工具框架|智能体框架|代理框架|外层框架)\s*(?:Claude\s*Code|Codex)"
    r"|(?:大模型|语言模型|基座模型|模型|系统)\s*(?:Claude|GPT-\d|DeepSeek|Kimi|Grok|Qwen|Gemini|Hy[34])"
    r"|(?:早期的基准|评测基准|基准)\s*(?:SWE-Perf|GSO|SWE-bench)"
    r"|(?:记为|设为|定义为|写为)?(?:符号|函数|变量|常数)\s*\$[A-Za-z]"
)

STIFF_PREP_FRAME_RE = re.compile(
    r"在(?:那类|这类|这个|这套|这项)(?:赛题|基准|评测|任务|赛题集合|任务集合|工作)里"
)

GRANDSTANDING_RE = re.compile(
    r"(?:顺着|站在)[^，。]{1,18}(?:演进脉络|发展脉络|历史脉络)[^，。]{0,6}看"
    r"|最(?:有价值|大的价值|核心的价值|重要的意义)的地方，就是把[^。]{2,35}从「[^」]+」拉回了"
    r"|写得出[^，。]{2,15}只是(?:入场券|第一步|及格线)"
    r"|(?:你)?能不能[^，。]{3,20}，能不能[^，。]{3,25}，才决定了"
    r"|带[^，。、]{1,8}、带[^，。、]{1,8}、带[^，。、]{1,12}的"
    r"|埋下的[^，。]{1,6}暗雷"
)


def extract_compensatory_probes(raw: str) -> Dict[str, float]:
    """提取技术长文从零生成中的隐蔽代偿特征：粘连长句、平均句长、汇报腔、单口语词刷分、直译黑话压缩、术语裸奔、缩写倾倒、数字查账倾倒与谜语小标题。"""
    t = clean_markdown_header(raw)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    n = max(1, len(t))
    sents = split_sentences(t)
    if not sents:
        return {
            "M2_overlong_sent_ratio": 0.0,
            "M2_mean_sent_len": 0.0,
            "M1_reportese_rate": 0.0,
            "M1_reader_hook_rate": 0.0,
            "M1_single_filler_max_rate": 0.0,
            "M1_translationese_rate": 0.0,
            "M2_acronym_dump_paras": 0.0,
            "M2_unexplained_jargon_paras": 0.0,
            "M2_numeric_overload_paras": 0.0,
            "M3_riddle_heading_count": 0.0,
        }
    sent_lens = [len(s) for s in sents]
    overlong_cnt = sum(
        1 for s in sents
        if len(s) >= 85 or (len(s) >= 65 and (s.count("，") >= 4 or s.count("、") >= 2))
    )
    rep_words = ("作者", "论文中", "原论文", "研究者", "该研究", "研究团队", "实验结果", "实验表明", "结果表明")
    rep_hits = sum(t.count(w) for w in rep_words)
    author_starts = sum(
        1 for s in sents if re.match(r"^(?:作者|论文|研究者|研究团队|本文|这项工作|该工作)", s)
    )
    rep_rate = (rep_hits + author_starts * 1.5) / n * 1000.0
    reader_hooks = ("你", "我们", "其实", "换句话说", "说到底", "也就是", "先看", "再看", "为什么", "怎么", "比如", "相当于", "说白了")
    hook_hits = sum(t.count(w) for w in reader_hooks) + t.count("？")

    # 1. 单一口语词或刷分连接词高频复读检测（防靠狂塞「其实」「还有」「这一来」「在结果上」刷气口或句首惊奇度）
    filler_candidates = ("其实", "说白了", "换句话说", "说到底", "也就是", "你看", "老实说", "坦率讲", "事实上", "还有")
    connector_spam_candidates = ("这一来", "在结果上", "到了这一步")
    max_filler_cnt = max(
        max((t.count(w) for w in filler_candidates), default=0),
        max((t.count(w) + 1 for w in connector_spam_candidates if t.count(w) >= 3), default=0),
    )
    single_filler_max_rate = (max_filler_cnt / n * 1000.0) if max_filler_cnt >= 4 else 0.0
    zhe_opener_cnt = sum(1 for s in sents if s.strip().startswith("这"))
    full_sents = [s.strip() for p_b in t.split("\n\n") if not is_structural_or_meta_para(p_b) for s in re.split(r"[。！？!?]+", p_b) if len(s.strip()) >= 4]
    micro_sent_cnt = sum(1 for s in full_sents if len(s) < 16)
    short24_sent_cnt = sum(1 for s in full_sents if len(s) <= 24)

    # 2. 翻译腔黑话、句法压缩饼干、公文简写（参测/赛题泛滥）、贴标签赘词、戏剧化套话与拔高金句检测
    trans_hits = sum(t.count(w) for w in TRANSLATIONESE_WORDS)
    # 抓漏字语病：动词/名词短语后缺「的」硬接「时候」（如「修 Bug 时候」「看这张榜单时候」「单线程时候」）
    missing_de_shihou = re.findall(r"(?<![的之那这何啥每当有个些候\s，。！？；：、])时候", t)
    trans_hits += len(missing_de_shihou) * 2
    # 抓图注里用口语「还有」（如 `<center>图 1｜...，还有...</center>`）
    caption_haiyou = re.findall(r"<center>[^<]*还有[^<]*</center>", raw)
    trans_hits += len(caption_haiyou) * 2
    workload_cnt = t.count("工作负载")
    if workload_cnt >= 3:
        trans_hits += workload_cnt
    saiti_cnt = t.count("赛题")
    if saiti_cnt >= 4:
        trans_hits += (saiti_cnt - 2)
    cliche_hits = sum(t.count(w) for w in AI_CLICHE_PHRASES)
    redundant_prefix_hits = len(REDUNDANT_PREFIX_RE.findall(t))
    # 同一专名的「中文类别标签 + 英文名」（如「评测基准 Accelerate Bench」「模拟程序 SU2」「求解程序 HPCG」）重复出现 >=2 次
    repeated_gloss_en = Counter(re.findall(r"(?:评测基准|模拟程序|求解程序|开源软件|语言模型|指令集)\s+[A-Za-z][A-Za-z0-9_\-\s]{1,18}", t))
    redundant_prefix_hits += sum(c - 1 for c in repeated_gloss_en.values() if c >= 2)
    # 全篇反复套用「用来…的程序/软件/计算库」同位语模板 >=3 次
    yonglai_templates = re.findall(r"用来[^，。；\n]{1,18}的(?:程序|软件|算法|工具|计算库|程序库|系统|框架)", t)
    if len(yonglai_templates) >= 3:
        redundant_prefix_hits += (len(yonglai_templates) - 1)
    stiff_prep_hits = len(STIFF_PREP_FRAME_RE.findall(t))
    grandstanding_hits = len(GRANDSTANDING_RE.findall(t))
    disclaimer_hits = len(REVIEWER_DISCLAIMER_RE.findall(t))
    chart_gloss_hits = len(CHART_OR_DICT_GLOSS_RE.findall(t))
    truism_closer_hits = len(TRUISM_CLOSER_RE.findall(t))
    # 疑问词/选择疑问压缩饼干（如「算什么、要多快、能改哪里」「优化点在哪、怎么改」「改哪里、要不要动构建配置」）
    compressed_wh = len(re.findall(r"(?:[^，。！？\n]{1,7}(?:什么|哪[里个些一]|多[少快久大]|怎么\S{0,3}|要不要\S{0,4}|从哪到哪)[，、]\s*(?:[^，。！？\n]{1,8}(?:什么|哪[里个些一]|多[少快久大]|怎么\S{0,3}|要不要\S{0,4}|从哪到哪)))", t))
    # 论文内部单字母/编号代号直接做主语（如 R1 打开... R2 叠加... R3 把... / B 是... R 是... L 是...）
    internal_codes = len(re.findall(r"(?<![A-Za-z0-9])(?:R[123]\s*(?:打开|叠加|把|改坏|最快)|[BRL]\s*(?:代表|是把|是复用|是延迟|打开|关掉))", t))
    # 句法级直译模式（在…这一端、重跑…未公开输入、A、B，以及 C、并不单调、版本之间不能混、由一个模型…另一个模型、机械审稿免责补丁、抽检/回合/跨零区间核账、在…题目做到、一逗双却）
    calque_syntax_hits = len(
        re.findall(
            r"在[^，。！？\n]{1,8}(?:这|那)一端"
            r"|(?:重跑|运行|测试)[^，。！？\n]{0,10}(?:未公开|保留|留出|私有)[^，。！？\n]{0,4}输入"
            r"|、[^，。！？\n]{2,18}，以及"
            r"|(?:摸到|飙到|干到|冲到|冲上)\s*\d"
            r"|(?:并不|不是|并非|呈?)单调"
            r"|版本之间(?:也)?不能混|拿旧版[^，。！？\n]{1,12}解释新版"
            r"|由一个模型[^。！？\n]{1,25}另一个模型"
            r"|论文(?:对[^，。]{1,8})?(?:没有|并未)(?:给出|回答|解释|把它们当成)"
            r"|(?:目前|现有记录)(?:还)?(?:没有数据|给不出答案)"
            r"|文章(?:自己也)?没有把|文章给了(?:一个)?"
            r"|不是盲测发现，也不是|只是观察，论文|没有按[^，。]{1,8}平均(?:分配|配额)"
            r"|(?:并不|不能)代表(?:全部|所有|专家)[^，。]{2,15}(?:情况|上限|运行)"
            r"|只能算相关，(?:还)?不能当成因果|这点差距和随机波动分不开|只剩\s*\d+(?:\.\d+)?\s*个点的优势"
            r"|抽\s*\d+\s*条[^。]{0,50}(?:确认了?\s*\d+\s*条|交给人)|确认了?\s*\d+\s*条[^。]{0,25}确认了?\s*\d+\s*条"
            r"|\d+\s*个(?:相关|带这类动作的)?回合[^。]{0,20}\d+(?:\.\d+)?%\s*引用了|回滚[^。]{0,20}\d+(?:\.\d+)?%\s*引用了更早"
            r"|区间(?:还)?跨过(?:了)?\s*[0零]"
            r"|(?:代价|压力|难题|问题|负担)落在另一头"
            r"|换(?:成|上)[^，。！？\n]{0,10}(?:同类|隐藏|未公开|私有)[^，。！？\n]{0,6}输入再跑|同类的(?:隐藏|未公开|私有)?输入"
            r"|被放弃(?:的|那)(?:一)?(?:候选|版)[^。]*(?:私有验证器|重放)"
            r"|在\s*\d+\s*(?:到\s*\d+\s*)?道(?:以上)?(?:题目|题上)做到"
            r"|只能防住[^，。]{2,15}，却防不住[^。]{2,20}却"
            r"|(?:^|[。！？\n])\s*它有[一二三四五六七八九十\d]+道题",
            t,
        )
    )
    translationese_rate = (
        trans_hits * 1.5
        + cliche_hits * 1.5
        + redundant_prefix_hits * 2.0
        + stiff_prep_hits * 2.0
        + grandstanding_hits * 3.0
        + compressed_wh * 3.0
        + internal_codes * 2.5
        + calque_syntax_hits * 2.5
        + disclaimer_hits * 2.5
        + chart_gloss_hits * 2.2
        + truism_closer_hits * 2.2
    ) / n * 1000.0

    # 3. 段落级扫描：单段大写缩写倾倒、专业术语首次出场裸奔、查账式数字倾倒、半截疑问/谜语小标题、单句残段与超长墙段、第二代电报拼贴特征
    img_cnt = len(re.findall(r"!\[[^\]]*\]\([^)]+\)", raw))
    local_img_cnt = len(re.findall(r"!\[[^\]]*\]\((?!https?://)[^)]+\)", raw))
    captions_raw = [
        re.sub(r"<[^>]+>", "", c).strip()
        for c in re.findall(r"<center>(.*?)</center>", raw, flags=re.S)
        if "关注我" not in c
    ]
    unnum_cap_cnt = sum(1 for c in captions_raw if not re.match(r"^\s*(?:图|表|Figure|Table)\s*\d+", c))
    body_no_cap = re.sub(r"<center>.*?</center>", "", t, flags=re.S)
    fig_ref_cnt = len(re.findall(r"(?:图|表)\s*\d+", body_no_cap))
    unanchored_fig_penalty = float(local_img_cnt + unnum_cap_cnt * 0.5)
    if img_cnt >= 3 and fig_ref_cnt < max(2, img_cnt // 2):
        unanchored_fig_penalty += float(max(2, img_cnt // 2) - fig_ref_cnt)

    scaffold_rate = len(CAUSAL_SCAFFOLD_RE.findall(body_no_cap)) / max(1, len(body_no_cap)) * 1000.0
    causal_scaffold_deficit = max(0.0, 3.80 - scaffold_rate)
    bare_comma_stack_cnt = sum(
        1 for s in sents if s.count("，") >= 2 and not GLUE_PARTICLES_RE.search(s)
    )
    bare_comma_stack_ratio = bare_comma_stack_cnt / max(1, len(sents))

    paras = [p.strip() for p in t.split("\n\n") if p.strip()]
    acronym_dump_paras = 0
    unexplained_jargon_paras = 0
    numeric_overload_paras = 0
    riddle_heading_count = 0
    cold_opener_paras = 0
    body_para_cnt = 0
    seen_jargon: set = set()

    for p in paras:
        if p.startswith("## "):
            hd = p[3:].strip()
            # 半截疑问句、无主核结论短标题或含生硬黑话/套话的小标题
            if (
                (
                    re.search(r"(?:能.{1,6}多少|能读出什么|意味着什么|说明了什么|没有失败信号|有几个层次|一份合同|它能用到哪|谁排在前面|分数怎么算|怎么互相牵制|反而最少|再判一次|只管结果与计时范围)$", hd)
                    and "：" not in hd and ":" not in hd
                )
                or any(w in hd for w in TRANSLATIONESE_WORDS)
                or any(w in hd for w in AI_CLICHE_PHRASES)
            ):
                riddle_heading_count += 1
            continue
        if is_structural_or_meta_para(p):
            continue
        body_para_cnt += 1
        p_sents = split_sentences(p)
        if p_sents:
            if (len(p_sents) >= 2 and len(p_sents[0]) <= 20 and "？" not in p[:25]) or FAKE_COLON_CLAUSE_RE.search(p):
                cold_opener_paras += 1
        if not p.startswith("**一句话讲清楚") and (
            (len(p_sents) == 1 and len(p) < 75) or len(p) > 330
        ):
            riddle_heading_count += 1
        acronyms = {
            w for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_\-]{1,15}\b", p)
            if sum(1 for c in w if c.isupper()) >= 2 and not is_known_eng_term(w)
        }
        if len(acronyms) >= 5:
            acronym_dump_paras += 1

        # 检查本段首次出场的非常识专业术语是否带内嵌解释锚点
        p_unexplained = 0
        for s in p_sents:
            terms = [
                w for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_\-]{2,15}\b", s)
                if not is_known_eng_term(w) and any(c.isupper() for c in w)
            ]
            new_terms = [w for w in terms if w.lower() not in seen_jargon]
            for w in terms:
                seen_jargon.add(w.lower())
            if len(new_terms) >= 3:
                p_unexplained += 1
            elif len(new_terms) >= 1:
                for w in new_terms:
                    idx = s.find(w)
                    ctx = s[max(0, idx - 18): min(len(s), idx + len(w) + 18)]
                    if not GLOSS_ANCHOR_RE.search(ctx):
                        p_unexplained += 1
        if p_unexplained > 0:
            unexplained_jargon_paras += 1

        # 检查查账式数字、多次试验小数罗列与同段小数复读倾倒
        nums_in_p = re.findall(r"\d+(?:\.\d+)?%?", p)
        decimal_ranges = re.findall(r"\d+\.\d+\s*到\s*\d+\.\d+", p)
        trial_arrays = re.findall(r"\d+\.\d+[×%]?[、，]\s*\d+\.\d+[×%]?\s*(?:与|和|及|、)\s*\d+\.\d+", p)
        dec_nums = re.findall(r"\d+\.\d+", p)
        if (
            len(nums_in_p) >= 14
            or len(decimal_ranges) >= 2
            or len(trial_arrays) >= 1
            or (len(dec_nums) >= 4 and len(dec_nums) - len(set(dec_nums)) >= 2)
        ):
            numeric_overload_paras += 1

    ta_opener_cnt = sum(1 for s in sents if s.strip().startswith("它"))
    short_choppy_paras = sum(
        1 for p in paras
        if not p.startswith("## ") and not is_structural_or_meta_para(p)
        and not p.startswith("**一句话讲清楚") and len(p) < 110
    )
    # 检查论文元信息块与第一个 ## 二级标题之间是否缺少开篇导语段
    first_h2_idx = next((idx for idx, p in enumerate(paras) if p.startswith("## ")), -1)
    intro_paras_before_h2 = sum(
        1 for p in (paras[:first_h2_idx] if first_h2_idx != -1 else [])
        if not is_structural_or_meta_para(p) and not p.startswith("**一句话讲清楚")
    )
    missing_opening_intro = 1.0 if (first_h2_idx != -1 and intro_paras_before_h2 < 1) else 0.0

    return {
        "M2_overlong_sent_ratio": round(overlong_cnt / len(sents), 3),
        "M2_mean_sent_len": round(statistics.mean(sent_lens), 2),
        "M2_zhe_opener_ratio": round(zhe_opener_cnt / len(sents), 3),
        "M2_ta_opener_ratio": round(ta_opener_cnt / len(sents), 3),
        "M2_micro_sent_ratio": round(micro_sent_cnt / len(sents), 3),
        "M2_short24_sent_ratio": round(short24_sent_cnt / len(sents), 3),
        "M2_short_choppy_paras": float(short_choppy_paras),
        "M1_reportese_rate": round(rep_rate, 3),
        "M1_reader_hook_rate": round(hook_hits / n * 1000.0, 3),
        "M1_single_filler_max_rate": round(single_filler_max_rate, 3),
        "M1_translationese_rate": round(translationese_rate, 3),
        "M1_disclaimer_patch_count": float(disclaimer_hits),
        "M2_chart_gloss_patch_count": float(chart_gloss_hits),
        "M2_truism_closer_count": float(truism_closer_hits),
        "M2_acronym_dump_paras": float(acronym_dump_paras),
        "M2_unexplained_jargon_paras": float(unexplained_jargon_paras),
        "M2_numeric_overload_paras": float(numeric_overload_paras),
        "M3_riddle_heading_count": float(riddle_heading_count),
        "M3_missing_opening_intro": float(missing_opening_intro),
        "M2_causal_scaffold_deficit": round(causal_scaffold_deficit, 3),
        "M2_cold_aphorism_opener_ratio": round(cold_opener_paras / max(1, body_para_cnt), 3),
        "M2_bare_comma_stack_ratio": round(bare_comma_stack_ratio, 3),
        "M3_unanchored_figure_count": round(unanchored_fig_penalty, 2),
    }


def score_four_dims(
    feats: Dict[str, float],
    band: HumanBand,
    compensatory_lock: bool = False,
) -> Dict[str, float]:
    # D1 微观：气口缓冲双边带(零气口赤字与 >6.0/千字过载均重罚) + 标点/冒号提示体拐杖 + 名词堆叠 + 表演性口癖越界
    z_buf = (
        max(0.0, 0.85 - feats["M1_speech_buffer_rate"]) * 1.15
        + max(0.0, feats["M1_speech_buffer_rate"] - 6.0) * 1.5
    )
    z_crutch = (
        band.two_sided_z("M1_punct_crutch_total", feats["M1_punct_crutch_total"])
        + band.two_sided_z("M1_colon_prompt_rate", feats.get("M1_colon_prompt_rate", 0.0)) * 0.9
        + feats["M1_em_dash_rate"] * 0.8
    )
    z_noun = band.two_sided_z("M1_noun_stack_rate", feats["M1_noun_stack_rate"])
    z_persona = band.two_sided_z("M1_persona_hacking_rate", feats.get("M1_persona_hacking_rate", 0.0))
    d1 = (z_buf + z_crutch * 1.3 + z_noun * 0.7 + z_persona * 0.8) / 2.8

    # D2 中观：句首惊奇冲击（双边人类带 [P10, P90]）+ 句内信息波动赤字 + 跨句搭扣 + 以旧带新违规 + 剁碎短句/短段耦合锁
    z_onset = band.two_sided_z("UID_onset_minus_end_surp", feats["UID_onset_minus_end_surp"])
    z_wave = max(0.0, 0.072 - feats["UID_sentence_wave_cv"]) * 14.0 + band.two_sided_z("UID_sentence_wave_cv", feats["UID_sentence_wave_cv"]) * 0.5
    z_coh = band.two_sided_z("M2_cohesion_break_rate", feats["M2_cohesion_break_rate"])
    z_o2n = band.two_sided_z("M2_old_to_new_violation", feats["M2_old_to_new_violation"])
    z_chop = band.two_sided_z("M2_short_para_ratio", feats.get("M2_short_para_ratio", 0.0))
    coupling = 0.6 * max(0.0, z_coh - 0.3) * max(0.0, z_onset - 0.5)
    d2 = statistics.mean([z_onset, z_wave, z_coh, z_o2n, z_chop]) + coupling

    # 长文生成代偿防刷锁（Lock 1 气口赤字/单口语词刷分/汇报腔/直译压缩 + Lock 2b 左防剁碎微句与「这/它」起手刷分、右防粘连长句/缩写倾倒/术语裸奔/数字查账/因果脚手架赤字/冷判词起手/无连词裸逗拼贴锁/审稿免责补丁/看图认表旁白/段末说教口号）
    if compensatory_lock or "M2_overlong_sent_ratio" in feats:
        z_buf_def = max(0.0, (feats.get("M1_buffer_deficit", 1.0) - 2.0) / 1.2)
        z_rep = max(0.0, (feats.get("M1_reportese_rate", 0.0) - 0.90) / 0.65)
        z_filler_spam = max(0.0, (feats.get("M1_single_filler_max_rate", 0.0) - 0.85) / 0.35)
        z_trans = max(0.0, (feats.get("M1_translationese_rate", 0.0) - 0.60) / 0.50)
        z_disclaimer = feats.get("M1_disclaimer_patch_count", 0.0) * 0.65
        d1 = d1 + (z_buf_def * 0.45 + z_rep * 0.40 + z_filler_spam * 0.85 + z_trans * 0.75 + z_disclaimer) / 2.8
        z_overlong = max(0.0, (feats.get("M2_overlong_sent_ratio", 0.0) - 0.18) / 0.07)
        mslen = feats.get("M2_mean_sent_len", 46.0)
        z_mslen = max(0.0, (mslen - 56.0) / 5.5) + max(0.0, (43.5 - mslen) / 1.5)
        z_micro = max(0.0, (feats.get("M2_micro_sent_ratio", 0.0) - 0.04) / 0.025)
        z_short24 = max(0.0, (feats.get("M2_short24_sent_ratio", 0.0) - 0.12) / 0.02)
        z_zhe_spam = max(0.0, (feats.get("M2_zhe_opener_ratio", 0.0) - 0.10) / 0.03)
        z_ta_spam = max(0.0, (feats.get("M2_ta_opener_ratio", 0.0) - 0.04) / 0.02)
        z_choppy_p = max(0.0, (feats.get("M2_short_choppy_paras", 0.0) - 2.0) / 2.0) * 0.45
        z_info_dump = feats.get("M2_acronym_dump_paras", 0.0) * 0.45
        z_jargon = max(0.0, feats.get("M2_unexplained_jargon_paras", 0.0) - 1.0) * 0.28
        z_num_dump = max(0.0, feats.get("M2_numeric_overload_paras", 0.0) - 1.0) * 0.25
        z_scaf_def = feats.get("M2_causal_scaffold_deficit", 0.0) * 0.85
        z_cold_open = max(0.0, (feats.get("M2_cold_aphorism_opener_ratio", 0.0) - 0.08) / 0.05) * 0.55
        z_bare_stack = max(0.0, (feats.get("M2_bare_comma_stack_ratio", 0.0) - 0.10) / 0.03) * 0.50
        z_chart_gloss = feats.get("M2_chart_gloss_patch_count", 0.0) * 0.45
        z_truism_end = feats.get("M2_truism_closer_count", 0.0) * 0.45
        d2 = (
            d2
            + 0.35 * z_overlong
            + 0.35 * z_mslen
            + 0.45 * z_micro
            + 0.50 * z_short24
            + 0.45 * z_zhe_spam
            + 0.40 * z_ta_spam
            + z_choppy_p
            + z_info_dump
            + z_jargon
            + z_num_dump
            + z_scaf_def
            + z_cold_open
            + z_bare_stack
            + z_chart_gloss
            + z_truism_end
        )

    # D3 句式骨架：滑动窗口段首起手同质化 + 段落字数均匀度（容忍自然均衡段落 para_cv in [0.20, 0.80]，严禁靠切碎单句短段刷 CV）+ 词汇多样性双边带 + 谜语小标题/单句残段惩罚 + 图文脱节惩罚 + 缺开篇导语惩罚
    pf = feats["M2_para_flatness"]
    if 1.10 <= pf <= 3.30:
        z_para_flat = 0.12 * abs(pf - 2.10) / 0.65
    elif pf < 1.10:
        z_para_flat = (1.10 - pf) / 0.35 + 0.18
    else:
        z_para_flat = (pf - 3.30) / 0.55 + 0.22
    d3 = (
        statistics.mean([
            band.two_sided_z("M3_opener_homogeneity", feats["M3_opener_homogeneity"]) + feats["M3_opener_homogeneity"] * 2.0,
            z_para_flat,
            band.two_sided_z("M3_lexical_diversity_MATTR", feats["M3_lexical_diversity_MATTR"]),
        ])
        + feats.get("M3_riddle_heading_count", 0.0) * 0.35
        + feats.get("M3_unanchored_figure_count", 0.0) * 0.18
        + feats.get("M3_missing_opening_intro", 0.0) * 0.85
    )

    # D4 宏观：跨段远距回环复述 + 远距回声均值
    d4 = statistics.mean([
        band.two_sided_z("M3_macro_redundancy", feats["M3_macro_redundancy"]),
        band.two_sided_z("M3_mean_distant_echo", feats["M3_mean_distant_echo"]),
    ])

    comp = statistics.mean([d1, d2, d3, d4])
    return {"D1": round(d1, 3), "D2": round(d2, 3), "D3": round(d3, 3), "D4": round(d4, 3),
            "composite_z": round(comp, 3),
            "humanpass_100": round(max(0.0, 100.0 * math.exp(-0.35 * comp)), 1)}


# ──────────────────── 中文版 DetectorScope 双极稀疏探针（Lock 4） ────────────────────

def normalize_for_sparse(raw: str) -> str:
    """净化：英文数字串合并掩码为单个 E，去空白，统一引号 —— 屏蔽专名与数字泄漏。"""
    t = clean_markdown_header(raw)
    t = re.sub(r"[A-Za-z0-9_\-\.%]+", "E", t)
    t = re.sub(r"E{2,}", "E", t)
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"[\"“”『』*#`]", "「", t)
    return t


def fit_sparse_probe(human_norms: List[str], ai_norms: List[str]):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=4, max_df=0.85,
                          max_features=3000, sublinear_tf=True)
    X = vec.fit_transform(human_norms + ai_norms)
    y = np.array([0] * len(human_norms) + [1] * len(ai_norms))
    clf = LogisticRegression(penalty="elasticnet", l1_ratio=0.35, C=2.0, solver="saga",
                             class_weight="balanced", max_iter=2000, random_state=42)
    clf.fit(X, y)
    return vec, clf


def sparse_cross_val(human_norms: List[str], ai_norms: List[str]) -> float:
    """5-Fold CV AUROC，供 Bench 报告披露。"""
    X_all = human_norms + ai_norms
    y = np.array([0] * len(human_norms) + [1] * len(ai_norms))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=4, max_df=0.85,
                          max_features=3000, sublinear_tf=True)
    X = vec.fit_transform(X_all)
    clf = LogisticRegression(penalty="elasticnet", l1_ratio=0.35, C=2.0, solver="saga",
                             class_weight="balanced", max_iter=2000, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ypred = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, ypred)), 4)


# ──────────────────── 自动处方单生成（Prescription Engine） ────────────────────

PRONOUN_HOOKS = (
    "这", "那", "他", "她", "它", "其", "该", "此", "但", "可", "而", "所以",
    "结果", "毕竟", "也", "而且", "再", "于是", "反过来", "说白了", "其实",
    "更", "同时", "此外", "另外", "如果", "一旦", "既然", "至于", "除了",
    "不过", "然而", "相反", "第一", "第二", "第三", "第四", "首先", "其次", "最后",
    "先", "回到", "落到", "拆开", "算下", "对比", "为什么", "怎么",
    "拿", "把", "在", "当", "从", "按", "单看", "换到", "哪怕", "就算", "比如",
)


def is_structural_or_meta_para(p: str) -> bool:
    """判断段落是否为 Markdown 标题、图注 (<center>)、公式块 ($$)、代码块、表格或论文元信息行。"""
    s = p.strip()
    if not s or len(s) < 18:
        return True
    if s.startswith(("#", "![", "<center", "<img", "<div", "$$", "```", "|", ">", "---")):
        return True
    if re.match(
        r"^[·•\-\*\s]*(?:论文标题|论文题目|论文链接|项目链接|开源链接|代码链接|作者|机构|来源|arXiv)",
        s,
        re.I,
    ):
        return True
    if re.match(r"^(?:Figure|Fig\.|Table|图|表)\s*\d+", s, re.I):
        return True
    return False


def generate_prescriptions(raw: str, include_compensatory: bool = True) -> List[Dict[str, Any]]:
    text = clean_markdown_header(raw)
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    rx, seen = [], set()
    no_buf_run = 0
    no_scaf_run = 0
    filler_counts: Dict[str, int] = {}
    seen_jargon_rx: set = set()
    seen_gloss_en: Dict[str, int] = {}
    saiti_running = 0
    yonglai_running = 0
    body_para_seen = 0
    first_h2_checked = False
    for p_idx, p in enumerate(paras):
        # 优先检查小标题是否命中「半截疑问/谜语式 AI 小标题」或翻译腔/AI 套话/缺开篇导语段
        if p.startswith("## ") and include_compensatory:
            hd = p[3:].strip()
            hd_issues = []
            if not first_h2_checked:
                first_h2_checked = True
                if body_para_seen < 1:
                    hd_issues.append({
                        "type": "MISSING_OPENING_INTRO_BEFORE_H2",
                        "sent_idx": 0,
                        "evidence": f"[[论文元信息下直接硬顶首个二级标题: {p}]]",
                        "instruction": "消除『论文元信息下直接硬顶首个二级标题』的结构突兀感：在论文链接与第一个 `##` 二级标题之间，必须先写 2 段自然的开篇导语（第 1 段从工程痛点切入，第 2 段对比旧基准局限并自然引出本文发布机构与核心规模，附上总览图 1），再进入第一个 `##` 章节。",
                    })
            if (
                re.search(r"(?:能.{1,6}多少|能读出什么|意味着什么|说明了什么|没有失败信号|有几个层次|一份合同|它能用到哪|谁排在前面|分数怎么算|怎么互相牵制|反而最少|再判一次|只管结果与计时范围)$", hd)
                and "：" not in hd and ":" not in hd
            ):
                hd_issues.append({
                    "type": "RIDDLE_HEADING",
                    "sent_idx": 0,
                    "evidence": f"[[{p}]]",
                    "instruction": "消除半截疑问/谜语式小标题（违反 RST 主核结构）：直接把本节最核心的结论写成完整大白话判断句（如『单靠编译器开关只能拿 3.85 分，真正的差距在改算法』）。",
                })
            for tw in TRANSLATIONESE_WORDS:
                if tw in hd:
                    hd_issues.append({
                        "type": "TRANSLATIONESE",
                        "sent_idx": 0,
                        "evidence": p.replace(tw, f"[[{tw}]]"),
                        "instruction": f"消除小标题中的生硬行话/翻译腔『{tw}』，改用自然口语大白话（如『正常波动范围内』）。",
                    })
            for cp in AI_CLICHE_PHRASES:
                if cp in hd:
                    hd_issues.append({
                        "type": "AI_CLICHE_EXPRESSION",
                        "sent_idx": 0,
                        "evidence": p.replace(cp, f"[[{cp}]]"),
                        "instruction": f"消除小标题中的 AI 套话/生造俗语『{cp}』，改用平实陈述。",
                    })
            if hd_issues:
                rx.append({
                    "para_idx": p_idx,
                    "issues": hd_issues,
                    "prev_para_tail": paras[p_idx - 1][-40:] if p_idx else "",
                })
            continue
        if include_compensatory and (p.startswith("![") or p.startswith("<center>")):
            fig_issues = []
            if p.startswith("![") and re.search(r"!\[[^\]]*\]\((?!https?://)[^)]+\)", p):
                fig_issues.append({
                    "type": "UNANCHORED_FIGURE_OR_CAPTION",
                    "sent_idx": 0,
                    "evidence": f"[[本地未上云图片路径: {p[:60]}]]",
                    "instruction": "严禁在正文中使用相对路径 `assets/...`（会导致网页端图片裂开），必须替换为已上传云端图床的完整 `https://...` URL。",
                })
            if "<center>" in p:
                cap_m = re.search(r"<center>(.*?)</center>", p, flags=re.S)
                if cap_m and "关注我" not in cap_m.group(1) and not re.match(r"^\s*(?:图|表)\s*\d+\s*[｜|：:]", cap_m.group(1)):
                    fig_issues.append({
                        "type": "UNANCHORED_FIGURE_OR_CAPTION",
                        "sent_idx": 0,
                        "evidence": f"[[图注缺少『图 X｜/表 X｜』编号: {cap_m.group(1)[:42]}...]]",
                        "instruction": "图注必须以『图 1｜』『表 1｜』等统一编号开头，并在相邻正文中显式引导读者看图（如『先看图 1 左右两侧的对比』『从图 2 可以看到』），严禁把图片当成与正文无关的插画硬塞进去。",
                    })
            if fig_issues:
                rx.append({
                    "para_idx": p_idx,
                    "issues": fig_issues,
                    "prev_para_tail": paras[p_idx - 1][-40:] if p_idx else "",
                })
            continue
        if is_structural_or_meta_para(p):
            continue
        if not p.startswith("**一句话讲清楚"):
            body_para_seen += 1
        sents = split_sentences(p)
        issues = []
        if "——" in p:
            for si, s in enumerate(sents):
                if "——" in s:
                    issues.append({"type": "EM_DASH_CRUTCH", "sent_idx": si,
                                   "evidence": s.replace("——", "[[——]]"),
                                   "instruction": "去破折号，用逗号分句或自然动词（「说白了就是」「相当于」）把解释顺下来；严禁换成括号或冒号。"})
        parens = re.findall(r"（[A-Za-z0-9_\-\s]{2,30}）|\([A-Za-z0-9_\-\s]{2,30}\)", p)
        if len(parens) >= 2:
            issues.append({"type": "PARENTHETICAL_ENUM_TIC", "sent_idx": 0,
                           "evidence": re.sub(r"(（[A-Za-z0-9_\-\s]{2,30}）|\([A-Za-z0-9_\-\s]{2,30}\))", r"[[\1]]", p),
                           "instruction": f"删除句内多余的英文缩写/编号括号 {parens[:5]}，首次出现保留即可，后续直接用中文简称指代。"})
        if re.search(r"(?:^|[。！？\n])[^，。！？\n：:《》]{2,14}：", p) and len(p) >= 35:
            issues.append({"type": "COLON_PROMPT_TIC", "sent_idx": 0,
                           "evidence": p.replace("：", "[[：]]", 1),
                           "instruction": "消除『总结词：展开』冒号提示体，改为自然主谓宾陈述句（用『核心在于』『说的是』『做法是』衔接）。"})
        # 抓句号后直接用英文模型名/术语硬起手（稀疏探针高权重的 `。E` 病灶）
        abrupt_eng = re.findall(r"[。！？]\s*([A-Za-z][A-Za-z0-9_\-]{2,18})\s*[\u4e00-\u9fff]", p)
        if len(abrupt_eng) >= 1:
            issues.append({"type": "ABRUPT_ENGLISH_SUBJECT_ONSET", "sent_idx": 0,
                           "evidence": f"[[。{abrupt_eng[0]}...]]",
                           "instruction": f"消除句号后直接拿英文名『{abrupt_eng[0]}』硬顶句首的机器感：在句首垫一个承接上句的指代或顺承短语（如『在此基础上，{abrupt_eng[0]}』『为了做到这一点，它』）。"})
        if sents and p_idx >= 2:
            s0 = re.sub(r"^\*\*|\*\*$", "", sents[0].strip())
            cw0 = [w for w, pos in pseg.cut(s0) if pos.startswith(("n", "v", "a", "eng")) and len(w) >= 2]
            has_old = any(w in seen for w in cw0[:3])
            has_hook = s0.startswith(PRONOUN_HOOKS)
            if not has_old and not has_hook and len(s0) <= 35:
                issues.append({"type": "ABRUPT_ONSET_BREAK", "sent_idx": 0,
                               "evidence": f"[[{s0}]]",
                               "instruction": "段首硬抛新概念（违反以旧带新律）。句首补承接上一段末尾概念的过渡词或代词搭扣，遵循『句首接旧知、句尾抛新知』。"})
        if int(len(paras) * 0.30) <= p_idx <= int(len(paras) * 0.70):
            has_num = bool(re.search(r"\d+|[「」“”]", p))
            has_buf = any(b in p for b in SPEECH_BUFFERS) or any(mp in p for mp in MODAL_PARTICLES)
            if not has_num and not has_buf and len(p) >= 70:
                issues.append({"type": "MID_SECTION_ABSTRACT_DRIFT", "sent_idx": 0,
                               "evidence": f"[[{p[:35]}...]]",
                               "instruction": "中段全抽象机制名词堆叠且无气口。拆开连续名词定语，补一句直白的『人话降维解释』或指代承接。"})

        if include_compensatory:
            # 代偿病灶 1：用逗号把多句独立意思粘成 >=92 字超长流水句（或 >=78 字且逗号 >=4）以逃避句号/冒号检测
            for si, s in enumerate(sents):
                if len(s) >= 92 or (len(s) >= 78 and s.count("，") >= 4):
                    issues.append({
                        "type": "COMMA_SPLICE_OVERLONG",
                        "sent_idx": si,
                        "evidence": f"[[({len(s)}字/{s.count('，')}逗) {s[:42]}...]]",
                        "instruction": f"消除『一逗到底』粘连长句（本句长达 {len(s)} 字，含 {s.count('，')} 个逗号）：在语义转折或新分句处改打句号，拆成 2–3 个 30–50 字的短句；新句句首用自然指代或动作承接，禁止靠不打句号来逃避 `。E` 检测。",
                    })
                    break
            # 代偿病灶 2：第三人称论文汇报腔（句首硬顶「作者/论文/研究者」或单段密集出现）
            rep_hits = re.findall(r"(?:作者|论文中|原论文|研究者|研究团队|实验表明|结果表明)", p)
            author_starts = [s for s in sents if re.match(r"^(?:作者|论文|研究者|研究团队|本文)", s)]
            if len(rep_hits) >= 2 or author_starts:
                ev = author_starts[0][:36] if author_starts else f"段内汇报词 {rep_hits}"
                issues.append({
                    "type": "REPORTESE_AUTHOR_SUBJECT",
                    "sent_idx": 0,
                    "evidence": f"[[{ev}]]",
                    "instruction": "消除『作者做了…/论文指出…』的审稿汇报腔：直接把机制、任务或实验现象本身作为主语（如把『作者在两个任务上做了 14 组对照』改为『拿两个任务上的 14 组预设对照来看』）。",
                })
            # 代偿病灶 3：单一口语缓冲词或刷分连接词全篇高频复读（如全篇狂塞 15 个「其实」、7 个「还有」或 6 个「这一来」）
            for fw, limit in (
                ("其实", 4), ("说白了", 4), ("换句话说", 4), ("说到底", 4),
                ("也就是", 4), ("你看", 4), ("还有", 4),
                ("这一来", 2), ("在结果上", 2), ("到了这一步", 2),
            ):
                c = p.count(fw)
                if c > 0:
                    filler_counts[fw] = filler_counts.get(fw, 0) + c
                    if filler_counts[fw] >= limit:
                        issues.append({
                            "type": "SINGLE_FILLER_SPAM",
                            "sent_idx": 0,
                            "evidence": f"[[全篇第 {filler_counts[fw]} 次出现『{fw}』: {p[:36]}...]]",
                            "instruction": f"消除单一缓冲词/连接词『{fw}』高频复读刷分（全篇已累计 {filler_counts[fw]} 次，上限 <{limit} 次）：直接删掉『{fw}』，改用自然因果对比衔接。",
                        })
            # 代偿病灶 3b：单段连续『这…』指代起手刷分或剁碎微句（<16 字或单段 >=2 个 <=22 字短句）
            full_sents_p = [s.strip() for s in re.split(r"[。！？!?]+", p) if len(s.strip()) >= 4]
            zhe_in_p = [s for s in full_sents_p if s.startswith("这")]
            micro_in_p = [s for s in full_sents_p if len(s) < 16]
            short22_in_p = [s for s in full_sents_p if len(s) <= 22]
            if len(zhe_in_p) >= 2 or len(micro_in_p) >= 1 or len(short22_in_p) >= 2:
                ev_parts = []
                if len(zhe_in_p) >= 2:
                    ev_parts.append(f"单段 {len(zhe_in_p)} 句以『这』开头({', '.join(s[:10] for s in zhe_in_p[:3])})")
                if len(micro_in_p) >= 1:
                    ev_parts.append(f"单段 {len(micro_in_p)} 个<16字碎句({', '.join(micro_in_p[:3])})")
                elif len(short22_in_p) >= 2:
                    ev_parts.append(f"单段 {len(short22_in_p)} 个<=22字点读机短句({', '.join(short22_in_p[:3])})")
                issues.append({
                    "type": "CHOPPY_FRAGMENT_OR_ZHE_SPAM",
                    "sent_idx": 0,
                    "evidence": f"[[{'; '.join(ev_parts)}]]",
                    "instruction": "消除为刷低句长而制造的『点读机碎短句』与『这…』指代泛滥：每段最多允许 1 句以『这』字起手；严禁把完整语义剁成 <16 字的微句或单段堆砌多个 <=22 字短句，将相邻碎句用逗号/因果连词自然合并为 40–65 字的流畅复句。",
                })
            # 代偿病灶 4：单段陌生大写英文缩写倾倒（Info-Dumping，排除熟知 AI 模型名与基础词）
            acronyms = sorted({
                w for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_\-]{1,15}\b", p)
                if sum(1 for ch in w if ch.isupper()) >= 2 and not is_known_eng_term(w)
            })
            if len(acronyms) >= 5:
                issues.append({
                    "type": "ACRONYM_INFO_DUMPING",
                    "sent_idx": 0,
                    "evidence": f"[[单段堆砌 {len(acronyms)} 个英文缩写: {', '.join(acronyms[:8])}]]",
                    "instruction": "消除单段英文缩写倾倒（Info-Dumping）：将次要/并列缩写合并为中文统称（如『国内外六大超算竞赛』『多款主流基准』），每段最多保留 2–3 个核心专名，且首次出现的专业软件/术语必须紧跟简明中文功能同位语（如『分子动力学模拟软件 GROMACS』）。",
                })
            # 代偿病灶 5：公文状语胶水起手与生硬介词框起手（如「在那类赛题里」「在这个基准里」）
            stiff_prep = STIFF_PREP_FRAME_RE.findall(p)
            if re.match(r"^(?:为了搭起这套|在具体执行上|从资源预算看|在评测设计上|在实验设置上|从整体结果看|在具体实现上|通过系统化改造)", p) or stiff_prep:
                ev = stiff_prep[0] if stiff_prep else p[:24]
                issues.append({
                    "type": "BUREAUCRATIC_GLUE_ONSET",
                    "sent_idx": 0,
                    "evidence": f"[[{ev}...]]",
                    "instruction": "消除生硬的公文状语或介词框起手（如『在那类赛题里』『在这个基准里』『在这个集合里』『在这项评测里』）：直接用具体主语和动作开篇，不用套『在…里』介词外壳。",
                })
            # 代偿病灶 6：专业术语首次出场裸奔（Google LearnLM 第一原则：缺少内嵌大白话解释）
            unexplained_terms = []
            for s in sents:
                terms = [
                    w for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_\-]{2,15}\b", s)
                    if not is_known_eng_term(w) and any(c.isupper() for c in w)
                ]
                new_terms = [w for w in terms if w.lower() not in seen_jargon_rx]
                for w in terms:
                    seen_jargon_rx.add(w.lower())
                for w in new_terms:
                    idx = s.find(w)
                    ctx = s[max(0, idx - 18): min(len(s), idx + len(w) + 18)]
                    if not GLOSS_ANCHOR_RE.search(ctx) or len(new_terms) >= 3:
                        unexplained_terms.append(w)
            if unexplained_terms:
                issues.append({
                    "type": "UNEXPLAINED_JARGON_ON_FIRST_USE",
                    "sent_idx": 0,
                    "evidence": f"[[专业术语首次出场未解释: {', '.join(unexplained_terms[:5])}]]",
                    "instruction": f"消除专业术语裸奔（{', '.join(unexplained_terms[:5])}）：首次出场必须在紧邻前方加上简明中文功能同位语（如『分子动力学模拟软件 GROMACS』『流体力学求解器 SU2』），或将次要并列缩写合并为中文统称。",
                })
            # 代偿病灶 7：查账式数字、多次试验小数罗列与同段小数复读倾倒
            nums_in_p = re.findall(r"\d+(?:\.\d+)?%?", p)
            decimal_ranges = re.findall(r"\d+\.\d+\s*到\s*\d+\.\d+", p)
            trial_arrays = re.findall(r"\d+\.\d+[×%]?[、，]\s*\d+\.\d+[×%]?\s*(?:与|和|及|、)\s*\d+\.\d+", p)
            dec_nums = re.findall(r"\d+\.\d+", p)
            if (
                len(nums_in_p) >= 14
                or len(decimal_ranges) >= 2
                or len(trial_arrays) >= 1
                or (len(dec_nums) >= 4 and len(dec_nums) - len(set(dec_nums)) >= 2)
            ):
                issues.append({
                    "type": "NUMERIC_ACCOUNTING_OVERLOAD",
                    "sent_idx": 0,
                    "evidence": f"[[单段 {len(nums_in_p)} 个数字 / {len(trial_arrays)} 处多次试验小数罗列: {p[:36]}...]]",
                    "instruction": "消除查账式数字与重复小数倾倒：不要逐一罗列三次重复试验的原始小数（如『21.18×、22.22× 与 21.26×』直接化整为『平均约 21.5×』），也不要在同一段里把起止小数先报一遍区间再逐个复读一遍。",
                })
            # 代偿病灶 8：翻译腔黑话、公文简写（参测/赛题泛滥）、漏「的」硬接「时候」、模糊代称（旗舰款）与论文内部代号泄漏
            hit_trans = [w for w in TRANSLATIONESE_WORDS if w in p]
            for m_sh in re.finditer(r"(.{2,8}?)(?<![的之那这何啥每当有个些候\s，。！？；：、])时候", p):
                hit_trans.append(f"漏字语病:{m_sh.group(0)}(应为『…的时候』或『…时』)")
            if "赛题" in p:
                saiti_running += p.count("赛题")
                if saiti_running >= 3:
                    hit_trans.append(f"赛题(全篇第{saiti_running}次)")
            hit_wh = re.findall(r"(?:[^，。！？\n]{1,7}(?:什么|哪[里个些一]|多[少快久大]|怎么\S{0,3}|要不要\S{0,4}|从哪到哪)[，、]\s*(?:[^，。！？\n]{1,8}(?:什么|哪[里个些一]|多[少快久大]|怎么\S{0,3}|要不要\S{0,4}|从哪到哪)))", p)
            hit_codes = re.findall(r"(?<![A-Za-z0-9])(?:R[123]\s*(?:打开|叠加|把|改坏|最快)|[BRL]\s*(?:代表|是把|是复用|是延迟|打开|关掉))", p)
            hit_calque_syn = re.findall(
                r"在[^，。！？\n]{1,8}(?:这|那)一端"
                r"|(?:重跑|运行|测试)[^，。！？\n]{0,10}(?:未公开|保留|留出|私有)[^，。！？\n]{0,4}输入"
                r"|、[^，。！？\n]{2,18}，以及"
                r"|(?:摸到|飙到|干到|冲到|冲上)\s*\d"
                r"|(?:并不|不是|并非|呈?)单调"
                r"|版本之间(?:也)?不能混|拿旧版[^，。！？\n]{1,12}解释新版"
                r"|由一个模型[^。！？\n]{1,25}另一个模型"
                r"|论文(?:对[^，。]{1,8})?(?:没有|并未)(?:给出|回答|解释|把它们当成)"
                r"|(?:目前|现有记录)(?:还)?(?:没有数据|给不出答案)"
                r"|文章(?:自己也)?没有把|文章给了(?:一个)?"
                r"|不是盲测发现，也不是|只是观察，论文|没有按[^，。]{1,8}平均(?:分配|配额)"
                r"|(?:并不|不能)代表(?:全部|所有|专家)[^，。]{2,15}(?:情况|上限|运行)"
                r"|只能算相关，(?:还)?不能当成因果|这点差距和随机波动分不开|只剩\s*\d+(?:\.\d+)?\s*个点的优势"
                r"|抽\s*\d+\s*条[^。]{0,50}(?:确认了?\s*\d+\s*条|交给人)|确认了?\s*\d+\s*条[^。]{0,25}确认了?\s*\d+\s*条"
                r"|\d+\s*个(?:相关|带这类动作的)?回合[^。]{0,20}\d+(?:\.\d+)?%\s*引用了|回滚[^。]{0,20}\d+(?:\.\d+)?%\s*引用了更早"
                r"|区间(?:还)?跨过(?:了)?\s*[0零]"
                r"|(?:代价|压力|难题|问题|负担)落在另一头"
                r"|换(?:成|上)[^，。！？\n]{0,10}(?:同类|隐藏|未公开|私有)[^，。！？\n]{0,6}输入再跑|同类的(?:隐藏|未公开|私有)?输入"
                r"|被放弃(?:的|那)(?:一)?(?:候选|版)[^。]*(?:私有验证器|重放)"
                r"|在\s*\d+\s*(?:到\s*\d+\s*)?道(?:以上)?(?:题目|题上)做到"
                r"|只能防住[^，。]{2,15}，却防不住[^。]{2,20}却"
                r"|(?:^|[。！？\n])\s*它有[一二三四五六七八九十\d]+道题",
                p,
            )
            if hit_trans or hit_wh or hit_codes or hit_calque_syn:
                ev_parts = hit_trans + hit_wh + hit_codes + hit_calque_syn
                issues.append({
                    "type": "TRANSLATIONESE_COMPRESSION",
                    "sent_idx": 0,
                    "evidence": f"[[生硬简写/语病/模糊代称/翻译腔: {', '.join(ev_parts[:4])}]]",
                    "instruction": "消除公文生造简写、句法直译与方法论流水账：『在…道题上做到』改为『在…道题里跑出了至少两倍加速』，『工具框架』直接写『harness』，『无改动源码重跑』改为『一行代码不改重新运行』，『逐字节一致』改为『输出结果完全一致』，删掉内部版本切割与标注员分工细节。",
                })
            # 代偿病灶 8c：审稿免责补丁腔（被迫添加的统计学不显著/无法单独算收益/不可达对照/版本不可比免责补丁）
            hit_disclaimer = REVIEWER_DISCLAIMER_RE.findall(p)
            if hit_disclaimer:
                issues.append({
                    "type": "REVIEWER_DISCLAIMER_PATCH",
                    "sent_idx": 0,
                    "evidence": f"[[审稿免责补丁腔: {', '.join(hit_disclaimer[:4])}]]",
                    "instruction": "消除审稿人免责补丁腔（如『统计上都不算稳/只能说明…相关/单看这一处改动的收益没法单独算出来/不可达的对照/未必完全阻断/下面的比例是估计值/分数不能放在一起比较/要留一点余地』）：直接整句删除这类统计学或方法论免责声明，只讲核心工程事实与机制结论。",
                })
            # 代偿病灶 8d：看图认表旁白与小学生词典定义补丁
            hit_chart_gloss = CHART_OR_DICT_GLOSS_RE.findall(p)
            if hit_chart_gloss:
                issues.append({
                    "type": "CHART_NARRATION_OR_DICTIONARY_GLOSS",
                    "sent_idx": 0,
                    "evidence": f"[[看图认表旁白/词典定义补丁: {', '.join(hit_chart_gloss[:4])}]]",
                    "instruction": "消除 PPT 看图认表旁白与小学生词典定义补丁（如『读表时先认…四列/Score@1 是总分/满分是 100 分/是一张雷达图，各占一个扇区/柱子一根比一根高/算例就是一组…/输运方向考的是…怎么移动』）：删掉解释表头和图表形状的废话，也不要给常识词下词典定义，直接用图表里的结论和数字说话。",
                })
            # 代偿病灶 8e：段末说教口号癖与正确的废话收尾
            hit_truism = TRUISM_CLOSER_RE.findall(p)
            if hit_truism:
                issues.append({
                    "type": "PARAGRAPH_END_TRUISM_CLOSER",
                    "sent_idx": 0,
                    "evidence": f"[[段末说教口号/废话收尾: {', '.join(hit_truism[:3])}]]",
                    "instruction": "消除段末说教格言癖与正确的废话收尾（如『既要…也要…/先钉死…再…，避免…/正确性因此成了入场券，名次由加速决定/程序能跑对却没有变快，最后就落在榜单的下半段/两个指标不能互相替代/同一个 Agent 换个方向，强弱也会变/改完最好当场重测一遍/写代码只是第一步，难的是…』）：直接删掉段尾总结陈词式的说教句，让段落自然收束在具体事实、数据或机制因果上。",
                })
            # 代偿病灶 8b：同段车轱辘话同义复读（防为凑够段长把同一句话颠倒复述两遍）
            clauses_p = [c.strip() for c in re.split(r"[，；。！？!?]", p) if len(c.strip()) >= 8]
            for ci_idx in range(len(clauses_p)):
                ci_han = "".join(re.findall(r"[\u4e00-\u9fff]", clauses_p[ci_idx]))
                if len(ci_han) < 6:
                    continue
                ci_bg = {ci_han[k : k + 2] for k in range(len(ci_han) - 1)}
                taut_hit = None
                for cj_idx in range(ci_idx + 2, len(clauses_p)):
                    cj_han = "".join(re.findall(r"[\u4e00-\u9fff]", clauses_p[cj_idx]))
                    if len(cj_han) < 6:
                        continue
                    cj_bg = {cj_han[k : k + 2] for k in range(len(cj_han) - 1)}
                    shared_bg = ci_bg & cj_bg - {"的是", "是在", "不会", "不能", "可以", "这个", "这种", "一套", "一个"}
                    same_tail = len(ci_han) >= 3 and len(cj_han) >= 3 and ci_han[-2:] == cj_han[-2:]
                    is_contrast = bool(re.search(r"但|却|要是|如果|反之|相反|分别|关闭|打开", clauses_p[ci_idx] + clauses_p[cj_idx]))
                    jaccard = len(shared_bg) / max(1, len(ci_bg | cj_bg))
                    if (same_tail and not is_contrast and len(shared_bg) >= 2 and jaccard >= 0.15) or jaccard >= 0.42:
                        taut_hit = (clauses_p[ci_idx], clauses_p[cj_idx])
                        break
                if taut_hit:
                    issues.append({
                        "type": "INTRA_PARA_TAUTOLOGY",
                        "sent_idx": 0,
                        "evidence": f"[[同段车轱辘话复读: 『{taut_hit[0]}』 vs 『{taut_hit[1]}』]]",
                        "instruction": "消除同段车轱辘话同义复读：切勿为凑够段落字数把同一句话在段首段尾颠倒复述两遍；删掉重复分句，若单点内容不足一段则直接并入相邻段落。",
                    })
                    break
            # 代偿病灶 9：贴标签式冗余类别前缀（如「工具框架 Claude Code」「模型 DeepSeek-V4-Flash」「符号 $B_t$」）、定语二次复读与「用来…的程序」机械套用
            red_prefixes = REDUNDANT_PREFIX_RE.findall(p)
            for g_match in re.findall(r"(?:评测基准|模拟程序|求解程序|开源软件|语言模型|指令集)\s+[A-Za-z][A-Za-z0-9_\-\s]{1,18}", p):
                key = g_match.strip()
                seen_gloss_en[key] = seen_gloss_en.get(key, 0) + 1
                if seen_gloss_en[key] >= 2:
                    red_prefixes.append(f"{key}(二次复读定语)")
            for yl_match in re.findall(r"用来[^，。；\n]{1,18}的(?:程序|软件|算法|工具|计算库|程序库|系统|框架)", p):
                yonglai_running += 1
                if yonglai_running >= 3:
                    red_prefixes.append(f"{yl_match}(全篇第{yonglai_running}次套用『用来…的』模板)")
            if red_prefixes:
                issues.append({
                    "type": "REDUNDANT_CLASSIFIER_PREFIX",
                    "sent_idx": 0,
                    "evidence": f"[[冗余类别前缀/二次复读定语/同位语模板刷屏: {', '.join(red_prefixes[:4])}]]",
                    "instruction": "消除 AI 贴标签赘词与机械同位语模板：熟知模型/框架/数学符号前直接删掉『工具框架/大模型/模型/系统/基准/符号/函数』；首次解释领域软件时直接用简洁名词同位语（如『流体力学求解器 SU2』『分子动力学模拟软件 GROMACS』『脉冲星搜寻工具 PRESTO』『电子结构计算软件 SIESTA』），严禁全篇重复写『用来做…的程序/软件』；后文再次出场直接写英文简称。",
                })
            # 代偿病灶 10：单句残段/报幕短段（<75字单句段）、超长墙段（>330字）、假坦诚口头禅与结尾宏大叙事拔高金句
            hit_cliches = [w for w in AI_CLICHE_PHRASES if w in p]
            hit_grand = GRANDSTANDING_RE.findall(p)
            is_stub_para = (not p.startswith("**一句话讲清楚") and len(sents) == 1 and len(p) < 75)
            is_wall_para = (len(p) > 330)
            if hit_cliches or hit_grand or is_stub_para or is_wall_para:
                ev_c = list(hit_grand) + list(hit_cliches)
                if is_stub_para:
                    ev_c.append(f"单句残段({len(p)}字): {p}")
                if is_wall_para:
                    ev_c.append(f"超长墙段({len(p)}字): {p[:32]}...")
                issues.append({
                    "type": "THEATRICAL_DRUMROLL_OR_CLICHE",
                    "sent_idx": 0,
                    "evidence": f"[[单句残段/超长墙段/AI套话/拔高金句: {', '.join(ev_c[:4])}]]",
                    "instruction": "消除单句残段、超长墙段与 AI 套话：严禁把单句话（<75字，无论含不含数字）拆成独立段落（必须并入上下段组成 2–4 句、100–260 字的完整段落）；单段超过 330 字的墙段必须按逻辑拆成两段；删掉『老实说/坦率讲/说实话/才会登场/撞上了红线』与结尾拔高排比金句。",
                })
            # 代偿病灶 11：连续多段零气口赤字（每满 4 段触发一次定位，认可自然举例与对比词）
            has_any_buf = (
                any(w in p for w in (
                    "其实", "换句话说", "说到底", "也就是", "先看", "再看", "说白了",
                    "比如", "例如", "拿", "相当于", "好比", "哪怕", "就算", "反过来", "一旦", "既然",
                ))
                or ("？" in p)
                or ("你" in p)
            )
            if not has_any_buf:
                no_buf_run += 1
                if no_buf_run >= 4 and len(p) >= 90:
                    issues.append({
                        "type": "PARAGRAPH_BUFFER_DEFICIT",
                        "sent_idx": 0,
                        "evidence": f"[[连续 {no_buf_run} 段零气口: {p[:32]}...]]",
                        "instruction": "连续多段零讲课气口，读感干瘪机械：在句中解释或转折处自然补入 1 处气口或类比词（如『比如』『相当于』『换句话说』『说到底』），切勿全篇重复塞同一个词。",
                    })
                    no_buf_run = 0
            else:
                no_buf_run = 0

            # 代偿病灶 12：段首冷判词短句或伪冒号逗号起手（第二代电报腔典型病灶）
            fake_colon_m = FAKE_COLON_CLAUSE_RE.search(p)
            if fake_colon_m or (len(sents) >= 2 and len(sents[0]) <= 20 and "？" not in p[:25]):
                ev_cold = fake_colon_m.group(0) if fake_colon_m else sents[0]
                issues.append({
                    "type": "COLD_APHORISM_OR_FAKE_COLON_OPENER",
                    "sent_idx": 0,
                    "evidence": f"[[段首冷判词/伪冒号逗号起手: {ev_cold}]]",
                    "instruction": "消除段首 <=20 字的冷判词短句（如『版本管理并没有缺位。』『计分规则只有一条公式。』『缺任何一半都不成立。』）或用逗号代替冒号的伪提示起手（如『先看…，』『原因写在源码里，』『…有个副作用，』）：把段首第一句展开为承接上文问题的完整主谓宾自然句。",
                })

            # 代偿病灶 13：无逻辑连接词多逗号裸拼句（电报式短句强行用逗号拼贴）
            bare_sents = [s for s in sents if s.count("，") >= 2 and not GLUE_PARTICLES_RE.search(s)]
            if len(bare_sents) >= 2 or any(s.count("，") >= 3 for s in bare_sents):
                issues.append({
                    "type": "BARE_COMMA_CLAUSE_STITCHING",
                    "sent_idx": 0,
                    "evidence": f"[[无逻辑连接词逗号裸拼句: {bare_sents[0][:48]}...]]",
                    "instruction": "消除无逻辑连接词的电报式逗号裸拼句：不要把几个主语不同、缺少『因为/所以/如果/不过/而/才/就/为了』等连接词的半截短句硬拿逗号拼在一起；补全分句间的因果或转折连词，或在不同主语之间正常断句。",
                })

            # 代偿病灶 14：连续多段因果与提问逻辑脚手架赤字
            if not CAUSAL_SCAFFOLD_RE.search(p):
                no_scaf_run += 1
                if no_scaf_run >= 3 and len(p) >= 80:
                    issues.append({
                        "type": "CAUSAL_SCAFFOLD_DEFICIT",
                        "sent_idx": 0,
                        "evidence": f"[[连续 {no_scaf_run} 段零因果/假设/转折/提问连接词: {p[:32]}...]]",
                        "instruction": "消除电报式事实罗列（连续多段缺少因果/假设/转折/提问脚手架）：像老师讲课一样把『为什么需要这一步』『如果不这么做会出什么问题』『由此带来什么结果』用自然的『因为…所以…』『如果…就会…』『不过』『换句话说』串起来。",
                    })
                    no_scaf_run = 0
            else:
                no_scaf_run = 0

        for s in sents:
            for w, pos in pseg.cut(s):
                if pos.startswith(("n", "v", "a", "eng")) and len(w) >= 2:
                    seen.add(w)
        if issues:
            rx.append({"para_idx": p_idx, "issues": issues,
                       "prev_para_tail": paras[p_idx - 1][-40:] if p_idx else ""})
    return rx


# ──────────────────────────── 主评测入口 ────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/c_longslop_bench_v1.jsonl")
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--output", default="results/heldout_scores.json")
    ap.add_argument("--with-prescriptions", action="store_true")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent.parent
    rows = [json.loads(l) for l in open(base / args.input, encoding="utf-8")]

    # 1. 用 dev 集人类样本拟合人类分布带（heldout 永不参与，兼容含完整 text 或仅含预计算特征的合规公开版 JSONL）
    dev_human_rows = [r for r in rows if r["split"] == "dev" and r["track"] == "human"]
    dev_ai_rows = [r for r in rows if r["split"] == "dev" and r["track"] == "machine"]

    lm_global = ChineseReferenceLM()
    lm_global.fit_hc3_human()
    globals()["lm_global"] = lm_global

    print("[1/4] 拟合人类分布带 (dev human) ...")
    band = HumanBand(dev_human_rows, lm_global)

    print("[2/4] 拟合双极稀疏探针 (dev human vs dev machine, 5-Fold CV) ...")
    hn = [r.get("masked_sparse_text") or normalize_for_sparse(r["text"]) for r in dev_human_rows]
    an = [r.get("masked_sparse_text") or normalize_for_sparse(r["text"]) for r in dev_ai_rows]
    cv_auc = sparse_cross_val(hn, an)
    vec, clf = fit_sparse_probe(hn, an)

    print(f"[3/4] 扫描 {args.split} 集 ({sum(1 for r in rows if r['split'] == args.split)} 篇) ...")
    per_sample = []
    for r in rows:
        if r["split"] != args.split:
            continue
        feats_all = r.get("precomputed_4dim_features") or (band._extract(r["text"]) if r.get("text") else None)
        if not feats_all:
            continue
        dims = score_four_dims(feats_all, band)
        masked_s = r.get("masked_sparse_text") or normalize_for_sparse(r["text"])
        x = vec.transform([masked_s])
        ai_prob = round(float(clf.predict_proba(x)[0, 1]), 3)
        rx = generate_prescriptions(r["text"]) if (args.with_prescriptions and r.get("text")) else None
        verdict = "HUMANLIKE" if (dims["composite_z"] < 0.6 and ai_prob < 0.5) else (
            "AI_FLAVOR" if (dims["composite_z"] > 1.2 or ai_prob > 0.6) else "GRAY_ZONE")
        per_sample.append({
            "sample_id": r["sample_id"], "domain": r["domain"], "track": r["track"],
            **dims, "sparse_ai_prob": ai_prob, "verdict": verdict,
            "char_len": r["char_len"],
            **({"prescriptions_count": len(rx), "prescriptions": rx} if rx else {}),
        })

    # 4. 聚合
    def agg(key, sub):
        vals = [s[key] for s in sub]
        return round(statistics.mean(vals), 3) if vals else None

    summary = {}
    for track in ["human", "machine"]:
        sub = [s for s in per_sample if s["track"] == track]
        if sub:
            summary[track] = {
                "n": len(sub),
                "mean_composite_z": agg("composite_z", sub),
                "mean_humanpass": agg("humanpass_100", sub),
                "mean_sparse_ai_prob": agg("sparse_ai_prob", sub),
                "D1": agg("D1", sub), "D2": agg("D2", sub), "D3": agg("D3", sub), "D4": agg("D4", sub),
                "humanlike_rate": round(sum(1 for s in sub if s["verdict"] == "HUMANLIKE") / len(sub), 3),
                "aiflavor_rate": round(sum(1 for s in sub if s["verdict"] == "AI_FLAVOR") / len(sub), 3),
            }

    # 判别 AUROC（composite_z 与 sparse_prob 各自作为单判据）
    ys, z_scores, probs = [], [], []
    for s in per_sample:
        ys.append(1 if s["track"] == "machine" else 0)
        z_scores.append(s["composite_z"])
        probs.append(s["sparse_ai_prob"])
    auroc_z = round(float(roc_auc_score(ys, z_scores)), 4) if len(set(ys)) > 1 else None
    auroc_p = round(float(roc_auc_score(ys, probs)), 4) if len(set(ys)) > 1 else None

    out = {
        "bench_version": "C-LongSlopBench v1.0",
        "eval_split": args.split,
        "sparse_probe_5fold_cv_auc_dev": cv_auc,
        "discrimination_auroc_composite_z": auroc_z,
        "discrimination_auroc_sparse_prob": auroc_p,
        "summary": summary,
        "per_sample_count": len(per_sample),
        "per_sample": per_sample,
        "band_definition": band.band,
    }
    outp = base / args.output
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n===== C-LongSlopBench {args.split} 评测摘要 =====")
    print(f"稀疏探针 dev 5-Fold CV AUROC: {cv_auc}")
    print(f"heldout 判别 AUROC (composite_z): {auroc_z} | (sparse_prob): {auroc_p}")
    for track, st in summary.items():
        print(f"  [{track:7s}] n={st['n']:3d} | Z={st['mean_composite_z']:.3f} | "
              f"HumanPass={st['mean_humanpass']:.1f} | AI_prob={st['mean_sparse_ai_prob']:.3f} | "
              f"HUMANLIKE率={st['humanlike_rate']:.1%}")
    print(f"Saved -> {outp}")


if __name__ == "__main__":
    main()
