# DeSlopBench: Benchmarking AI Slop Removal and Long-Form Writing Naturalness via Progressive Reader Simulation

[![Website & Leaderboard](https://img.shields.io/badge/🌐_Live_Leaderboard-yenanjing.github.io%2Fdeslopbench-1d4ed8)](https://yenanjing.github.io/deslopbench/)
[![Paper PDF](https://img.shields.io/badge/📄_Paper_PDF-DeSlopBench-dc2626)](DeSlopBench_Paper.pdf)
[![HF Model](https://img.shields.io/badge/🤗_HF_Model-DeSlopBench--ReaderSim-f59e0b)](https://huggingface.co/yenanjing/DeSlopBench-ReaderSim)
[![HF Dataset](https://img.shields.io/badge/🤗_HF_Dataset-DeSlopBench-10b981)](https://huggingface.co/datasets/yenanjing/DeSlopBench)
[![Models](https://img.shields.io/badge/Models_Evaluated-26_LLMs_(2,080_Docs)-6d28d9)](#2-26-model-cross-generational-leaderboard-n--80-tasks--model)
[![Skills](https://img.shields.io/badge/Open_Source_Skills-14_Repos_(183k_★)-b45309)](#3-14-open-source-anti-slop-skills-183k--vs-localgate-s6)

**Wenwei Li** · Independent Researcher · `liwenwei404@gmail.com`  
🌐 **Interactive Leaderboard**: <https://yenanjing.github.io/deslopbench/> · 📄 **Paper**: [DeSlopBench_Paper.pdf](DeSlopBench_Paper.pdf) · 🤗 **Model**: [yenanjing/DeSlopBench-ReaderSim](https://huggingface.co/yenanjing/DeSlopBench-ReaderSim) · 🤗 **Dataset**: [yenanjing/DeSlopBench](https://huggingface.co/datasets/yenanjing/DeSlopBench)

---

## 1. Overview & Key Findings

Modern LLMs achieve near-ceiling factual recall (95.4%–100.0%) in long-form writing, yet native readers immediately perceive **"AI Slop"**—grandiose throat-clearing openers, em-dash explanatory crutches, monotonous sentence cadence, and cross-paragraph structural echoes.

**DeSlopBench** introduces **Progressive Reader Simulation (`ReaderSim`)**, a frozen local 5-member ensemble (`Qwen3.5-2B-Base`, zero online API cost, contributing **98.87%** of cross-model score variance) that models sequential human reading across **210-character viewports**, an **external pluggable Reader Concept Knowledge Base ($\mathcal{K}_r$)** with 14-D scaffolding & pacing sensors, a **32-D working-memory bottleneck (GRU)**, and **multi-persona reader criteria** (`G0 Science`, `G1 Gov/Manual`, `G2 Commentary`, `G3 Personal Essay`, `Lang: CN`), coupled with a spatial-span factual retention guardrail.

![Figure 1: Flagship Benchmark Overview across 26 LLMs and 20 De-Slop Methods](docs/assets/fig1_teaser_paradox.svg)

![Figure 2: Core Motivation & Cognitive Principle of ReaderSim](docs/assets/fig2_readersim_architecture.svg)

- **86.8% Human Blind Agreement** (78.9% on the hardest subtle-refinement subset), outperforming `GPT-6.1-Sol`, `Claude-Sonnet-5.5`, and `Tree-of-Writing` (`HoWToBench`) judges by **+18.4 to +52.6 pp**, with **100.0%** G1 government/manual immunity and **100.0% / 91.7%** interception of 120 rule-based and 60 5-family adaptive attacks.
- **26 Cross-Generational LLMs (2,080 Docs)**: `Gemini-4-Hydrogen` (**67.10**) and `Gemini-3.8-Flash` (**62.95**) rank #1 and #2 overall; `GLM-5.3` (**62.86**) and `GLM-5.3-Flash` (**60.18**) lead domestic models; `GPT-6.2-Sol` (**90.02**) leads G1 formal writing. Includes the latest **`DeepSeek-V4.1-Flash (1214)`** snapshot (`DSB = 37.68`, gaining **+5.21** on G0 Science and **+2.34** on G2 Commentary over `1017`).
- **The Whack-a-Mole Paradox across 14 Open-Source Skills (183k ★, Native DeepSeek Harness `v0.2.3-alpha.3`)**: Executed natively with autonomous file/shell tools (5.5 tool calls/doc avg), **all 14 of 14 (100%)** un-gated community skills score below the vanilla draft (`-0.63` to `-19.39` DSB; star correlation $ho = 0.284, p = 0.33$). Our zero-exemplar **`s6 LocalGate`** (bilateral prescription + paragraph rollback gate) locks 100% of baseline factual recall and ranks **#1 across all 20 methods** on both `DeepSeek-V4.1-Flash` (**46.82**) and `GLM-5.3-Flash` (**63.01**).

---

## 2. 26-Model Cross-Generational Leaderboard (`n = 80` Tasks / Model)

| Rank | Family & Gen | Model Version | **DSB ↑** | Read100 ↑ | Fact% ↑ | G0 Sci | G1 Gov | G2 Comm | G3 Essay | Win[0] ↑ | NonLoss% ↑ |
|:---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref | Human | **Native Human Gold** | **78.46** | **78.46** | **100.0** | **62.49** | **89.77** | **82.31** | **79.28** | **+0.538** | — |
| **1** | Gemini #5 | **`Gemini-4-Hydrogen`** | **67.10** | **67.10** | **100.0** | 54.87 | 70.99 | **77.26** | 65.27 | -0.458 | **37.5** |
| **2** | Gemini #4 | **`Gemini-3.8-Flash`** | **62.95** | **62.95** | **100.0** | 52.81 | 67.37 | 65.83 | 65.78 | -0.645 | 30.0 |
| **3** | GLM #6 | **`GLM-5.3`** | **62.86** | **63.45** | 98.2 | **60.48** | 86.57 | 60.44 | 43.96 | **-0.091** | 28.8 |
| **4** | GLM #5 | **`GLM-5.3-Flash`** | **60.18** | **60.56** | 98.6 | 52.21 | 86.97 | 65.73 | 35.80 | -0.157 | 33.8 |
| 5 | Gemini #3 | `Gemini-3.5-Flash-Lite` | 59.36 | 59.93 | 97.9 | 48.04 | 50.50 | 68.86 | **70.04** | -0.735 | 33.8 |
| 6 | GLM #1 | `GLM-4.5` | 56.27 | 56.27 | 99.8 | 45.49 | 55.46 | 65.26 | 58.87 | -0.732 | 22.5 |
| 7 | DeepSeek #6 | `DeepSeek-V4-Pro` | 55.99 | 56.92 | 98.0 | 58.87 | 78.45 | 47.69 | 38.94 | -0.437 | 30.0 |
| 8 | GLM #2 | `GLM-4.6` | 55.67 | 55.67 | 99.3 | 44.27 | 63.35 | 57.71 | 57.37 | -0.588 | 21.2 |
| 9 | Gemini #2 | `Gemini-3.1-Flash-Lite` | 53.90 | 53.90 | 99.6 | 43.40 | 47.42 | 69.00 | 55.77 | -0.933 | 21.2 |
| 10 | DeepSeek #3 | `DeepSeek-V3.2` | 53.26 | 54.70 | 95.4 | 40.95 | 63.25 | 59.53 | 49.32 | -0.541 | 18.8 |
| 11 | GLM #4 | `GLM-5.0` | 52.80 | 53.12 | 99.6 | 34.72 | 59.88 | 62.24 | 54.36 | -0.828 | 20.0 |
| 12 | GLM #3 | `GLM-4.7` | 51.52 | 51.52 | **100.0** | 40.42 | 54.50 | 58.68 | 52.49 | -0.942 | 20.0 |
| 13 | Gemini #1 | `Gemini-2.5-Flash-Lite` | 46.83 | 47.38 | 97.7 | 38.97 | 53.65 | 52.88 | 41.82 | -0.586 | 13.8 |
| 14 | DeepSeek #4 | `DeepSeek-V4-Flash` | 45.47 | 45.47 | 99.5 | 43.05 | 53.50 | 49.70 | 35.61 | -0.587 | 16.2 |
| 15 | GPT #6 | `GPT-6.2-Sol` | 43.82 | 43.82 | **100.0** | 36.83 | **90.02** | 32.82 | 15.62 | -0.227 | 23.8 |
| 16 | Claude #4 | `Claude-Sonnet-5.0` | 41.50 | 41.87 | 98.9 | 37.94 | 82.73 | 20.00 | 25.33 | -0.361 | 18.8 |
| 17 | Claude #3 | `Claude-Opus-4.8` | 41.40 | 41.61 | 98.6 | 34.81 | 81.89 | 31.16 | 17.73 | -0.369 | 22.5 |
| 18 | DeepSeek #5a | `DeepSeek-V4.1-Flash (1017)` | 40.85 | 40.89 | 99.6 | 25.47 | 70.28 | 37.45 | 30.21 | -0.668 | 17.5 |
| 19 | DeepSeek #2 | `DeepSeek-V3.1` | 40.45 | 41.62 | 96.4 | 31.74 | 45.37 | 38.93 | 45.78 | -1.023 | 12.5 |
| 20 | GPT #1 | `GPT-4o-mini (2024.07)` | 39.58 | 40.17 | 96.1 | 32.17 | 32.26 | 45.43 | 48.45 | -1.107 | 11.2 |
| 21 | GPT #3 | `GPT-5.6-Sol` | 38.72 | 38.72 | **100.0** | 26.37 | 75.95 | 29.85 | 22.72 | -0.744 | 15.0 |
| 22 | GPT #4 | `GPT-6.0-Sol` | 38.62 | 38.62 | **100.0** | 26.06 | 82.28 | 32.03 | 14.13 | -0.614 | 21.2 |
| 23 | DeepSeek #5b | **`DeepSeek-V4.1-Flash (1214)` [NEW]** | 37.68 | 38.62 | 98.2 | **30.68** | 61.39 | **39.79** | 18.86 | -0.685 | 13.8 |
| 24 | GPT #5 | `GPT-6.1-Sol` | 37.18 | 37.18 | **100.0** | 24.54 | 72.26 | 36.32 | 15.60 | -0.649 | 15.0 |
| 25 | DeepSeek #1 | `DeepSeek-V3 (0324)` | 35.43 | 35.73 | 96.4 | 26.60 | 46.40 | 46.31 | 22.42 | -0.967 | 10.0 |
| 26 | GPT #2 | `GPT-5-mini (2025.08)` | 35.36 | 35.36 | 99.8 | 31.37 | 49.76 | 34.07 | 26.25 | -0.808 | 12.5 |

![Figure 3: 26-Model Cross-Generational Evolution](docs/assets/fig3_cross_generational_evolution.svg)

---

## 3. 14 Open-Source Anti-Slop Skills (183k ★, Native DeepSeek Harness `v0.2.3-alpha.3`) vs. LocalGate (`s6`)

| Rank | Category | Skill / Strategy | Stars | Tools/Doc | DeepSeek DSB (&Delta;) | +DocGate (Acc%) | GLM-5.3 DSB (&Delta;) | GLM +DocGate | SentLen | Micro% | Crutch&permil; |
|:---:|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Ours** | **`s6` LocalGate (Bilateral Rx + Gate)** | — | — | **46.82 (+0.74)** | **46.82 (94.9%)** | **63.01 (+2.37)** | **63.01** | 40.7 | 7.9% | 7.22 |
| 2 | Base | `s1` Vanilla Baseline | — | — | 46.08 (+0.00) | 46.08 (100%) | 60.64 (0.00) | 60.64 | 44.8 | 8.1% | 13.18 |
| 3 | OSS | `larashero3-dotcom/lieflat-less-ai-tone` | 10,445 | 8.3 | 45.44 (-0.63) | 45.92 (45.0%) | 60.40 (-0.25) | 60.66 | 39.2 | 9.1% | 8.18 |
| 4 | OSS | `MrGeDiao/shuorenhua` | 3,039 | 3.8 | 43.31 (-2.76) | 46.02 (55.0%) | 49.32 (-11.33) | 57.44 | 41.0 | 9.0% | 12.55 |
| 5 | Prompt | `s3` 同体裁真人范文模仿 | — | — | 43.22 (-2.86) | — | 59.46 (-1.18) | — | 40.1 | 9.0% | 9.95 |
| 6 | OSS | `op7418/Humanizer-zh` | 24,774 | 2.8 | 42.35 (-3.73) | 43.89 (50.0%) | 51.24 (-9.41) | 57.84 | 40.6 | 9.8% | 12.04 |
| 7 | Prompt | `s5` 两轮无门禁全文自反思 | — | — | 42.13 (-3.95) | — | 49.46 (-11.19) | — | 41.2 | 9.8% | 14.21 |
| 8 | OSS | `hexiecs/talk-normal` | 1,900 | 3.7 | 40.84 (-5.24) | 45.44 (47.5%) | — | — | 41.1 | 8.9% | 13.89 |
| 9 | OSS | `petergyang/no-ai-slop` | 14,158 | 4.4 | 39.99 (-6.09) | 45.52 (27.5%) | — | — | 38.5 | 11.0% | 9.28 |
| 10 | OSS | `LifelongLazyLearner/qu-ai-wei` | 1,067 | 4.2 | 36.68 (-9.39) | 44.48 (30.0%) | — | — | 39.3 | 11.0% | 12.31 |
| 11 | OSS | `conorbronsdon/avoid-ai-writing` | 6,657 | 9.3 | 36.58 (-9.50) | 45.13 (37.5%) | — | — | 38.6 | 11.7% | 12.25 |
| 12 | OSS | `blader/humanizer` | 79,269 | 4.0 | 35.99 (-10.09) | 43.94 (30.0%) | 49.03 (-11.61) | 57.50 | 38.4 | 10.9% | 11.31 |
| 13 | OSS | `orange2ai/renwei-writing` | 1,142 | 5.0 | 35.44 (-10.63) | 45.94 (27.5%) | — | — | 38.6 | 12.2% | 11.36 |
| 14 | Prompt | `s2` 禁词与短句清单 | — | — | 34.12 (-11.95) | — | 49.89 (-10.75) | — | 28.3 | 19.0% | 4.15 |
| 15 | OSS | `hardikpandya/stop-slop` | 19,563 | 5.7 | 31.94 (-14.13) | 45.59 (15.0%) | 52.26 (-8.38) | 57.53 | 36.8 | 12.5% | 11.80 |
| 16 | OSS | `Nanako0129/sepia` | 4,079 | 7.2 | 31.25 (-14.83) | 46.71 (20.0%) | — | — | 36.9 | 13.2% | 14.00 |
| 17 | OSS | `OUBIGFA/De-AI-Prompt-Enhancer-Writer-Booster-SKILL` | 1,041 | 6.1 | 30.82 (-15.25) | 43.63 (25.0%) | — | — | 37.2 | 13.3% | 11.62 |
| 18 | OSS | `hylarucoder/ai-flavor-remover` | 1,223 | 3.0 | 29.94 (-16.13) | 44.88 (22.5%) | — | — | 38.0 | 12.0% | 13.39 |
| 19 | OSS | `KKKKhazix/human-writing` | 4,941 | 9.5 | 26.68 (-19.39) | 45.52 (10.0%) | 46.33 (-14.31) | 58.04 | 33.0 | 12.9% | 3.93 |
| 20 | Prompt | `s4` 口语人设重写 | — | — | 18.19 (-27.88) | — | 20.97 (-39.67) | — | 39.3 | 11.2% | 10.28 |

![Figure 4: Open-Source Skills Paradox](docs/assets/fig4_opensource_skills_paradox.svg)

---

## 4. Evaluator Meta-Benchmark (19 Paradigms on 413 Unique Docs)

| Evaluator Paradigm | Blind Total (38) | Hard Subset (19) | Immunity (Orig40 / Clean40) | G1 Gov Immunity | Rule Gaming (120) | Adaptive (60) |
|:---|---:|---:|---:|---:|---:|---:|
| `Fast-DetectGPT` Curvature (ICLR'24) | 44.7% | 42.1% | 97.5% / — | 90.0% / — | 24.2% | 61.7% |
| `SlopBench` 4-Metric Composite ('26) | 55.3% | 63.2% | 75.0% / — | 70.0% / — | 40.0% | 61.7% |
| `Tree-of-Writing` (`HoWToBench` ACL'26, DS / GLM) | 39.5% / 44.7% | 26.3% / 31.6% | 97.5% / 95.0% | **100%** / — | 91.7% / 95.0% | 38.3% / 26.7% |
| Frontier Pairwise (`GPT-6.1-Sol` / `Claude-Sonnet-5.5`) | 68.4% / 47.4% | 63.2% / 31.6% | — | — | — | 75.0% / 80.0% |
| Frontier Expert Cue (`GPT-6.1-Sol` / `Claude-Sonnet-5.5`, ACL'25) | 65.8% / 55.3% | 57.9% / 57.9% | 92.5–97.5% / **100%** | **100% / 100%** | 82.5% / 58.3% | **96.7%** / 86.7% |
| **Official `ReaderSim` (5-Member 2B Frozen · Zero API)** | **86.8%** | **78.9%** | **95.0% / 90.0%** | **100% / 100%** | **100.0%** | **91.7%** |

---

## 5. Quickstart & Local Evaluation

The frozen 5-member `ReaderSim` weights (`evaluators/weights/frozen_v21_official_5member_readersim.pt`, SHA256: `15db1846...de5168`) and the 80 benchmark tasks (`data/formal_v1/tasks_80.jsonl`) are included in this repository. On first run, the feature backbone (`Qwen/Qwen3.5-2B-Base`) is automatically loaded from local cache or downloaded from Hugging Face.

```bash
pip install -r requirements.txt

# 1. Score a single article (.txt / .md) with frozen ReaderSim + natural-language explanation
python3 -m evaluators.readersim_official \
  --text-file path/to/article.md \
  --unfamiliar-terms "正交去偏,软最小池化" \
  --explain-lm

# 2. Score a directory of benchmark model generations against the 80 tasks
python3 -m evaluators.readersim_official \
  --tasks data/formal_v1/tasks_80.jsonl \
  --raw-dir data/formal_v1/raw_generations/exp2_main \
  --output results/my_eval_report.json
```

**Python API (Default Benchmark Mode, Pluggable Concept KB, & Natural-Language Reader Critique):**
```python
from evaluators.readersim_official import OfficialDeSlopBenchEvaluator

evaluator = OfficialDeSlopBenchEvaluator()  # auto-loads frozen 5-member weights + Qwen/Qwen3.5-2B-Base
report = evaluator.score_batch(["Your long-form article text here..."])[0]
print(report["csb_score"], report["readability_100"], report["reader_explanation"]["verdict"])

# Optional: Mount an article/audience-specific Reader Concept KB (K_r) and generate Qwen3.5-2B-Base critique
custom_kb = {
    "known_concepts": ["大模型", "微调"],
    "unfamiliar_terms": ["正交去偏", "软最小池化"],  # requires local gloss/analogy on first mention
}
report_custom = evaluator.score_batch(
    ["Your domain article text..."],
    reader_kb=custom_kb,
    reader_profile=[0.7, 0.0, 0.2, 0.1],  # custom persona blend across [G0, G1, G2, G3]
    explain_with_lm=True,                 # invokes local Qwen3.5-2B-Base.generate() on grounded evidence
)[0]
print(report_custom["reader_explanation"]["qwen_lm_critique"])
```

## 6. Citation

```bibtex
@misc{li2026deslopbench,
  title        = {DeSlopBench: Benchmarking AI Slop Removal and Long-Form Writing Naturalness via Progressive Reader Simulation},
  author       = {Wenwei Li},
  year         = {2026},
  howpublished = {https://github.com/yenanjing/deslopbench},
  url          = {https://yenanjing.github.io/deslopbench/}
}
```
