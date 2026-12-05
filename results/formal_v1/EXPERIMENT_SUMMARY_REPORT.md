# `DeSlopBench` (Formal v1.0) 全套实验总结报告与原始数据永久归档说明

- **归档时间**：2026-12-05
- **基准正式名称**：**`DeSlopBench`**
- **核心架构准则**：**原始 LLM 生成数据（`raw_generations/`）与评估器（`evaluators/` + `evaluate_and_render_deslopbench.py`）100% 物理隔离**。未来无论评估器如何迭代升级（如权重、传感器或计分公式更新），均无需重跑任何一次大模型 API，只需执行单行本地评估命令即可在 ~8 秒内刷新全部 JSON、Markdown/LaTeX 主表与 4 张 300 DPI 主图。
- **总 API 请求与实际成本**：通过零工具、零记忆污染的独立纯净生成底座完成国内主榜、去味策略与国际扩展评测共 `2,708` 条有效记录 100% 完整落盘（0 缺失、0 截断）。

---

## 一、 永久无损原始数据资产清单与 SHA256 校验（最重要资产）

所有原始输入题库、纯净未清洗的模型原始输出、多轮改写中间稿与门禁审计轨迹均已固化于 `data/formal_v1/`：

1. **80 道四语域对称纯盲题库（零原文泄漏、千分位数值双向等价核验）**
   - 题库主文件：`data/formal_v1/tasks_80.jsonl`
     - SHA256：`eb4287e1e38f4ab1e038bf3e3f26cd9c38fddcf4e08622d9a1b9747dee092f87`
   - 纯盲提示词包：`data/formal_v1/tasks_80_blind_prompts.json`
     - SHA256：`e868d0392c3f1dee91b2c2e54db165e1afbe7632a2440ff126428cd43583fc30`
   - 覆盖语域（4 × 20 = 80 题，每题 7 个确定性事实锚点）：
     - `G0_science_tech`（科技科普与前沿论文解读，20 题）
     - `G1_formal_gov_manual`（政务公文法规与官方技术手册，20 题）
     - `G2_deep_commentary`（深度商业复盘与人文社科评论，20 题）
     - `G3_personal_essay`（独立博客与第一人称个体随笔，20 题）
   - 脱敏防抄袭核验：`blind_prompt` 与 `human_reference` 字符 5-gram Jaccard 均值仅 **`0.0132`**（最大值 `0.0467`），且 80/80 篇真人金标与评估器训练/校准集 **0% 重叠**。

2. **全量原始 LLM 生成数据集（`data/formal_v1/raw_generations/`）**
   - 完整性哈希账本：`data/formal_v1/raw_generations/RAW_DATA_INTEGRITY_MANIFEST.json`
   - **Exp 2 国内两大家族跨代际原始生成（12 模型 × 80 题 = `960/960` 篇）**：
     - `exp2_main/deepseek_v3_0324.jsonl` (80 篇) | `deepseek_v3_1.jsonl` (80 篇) | `deepseek_v3_2.jsonl` (80 篇) | `deepseek_v4_flash.jsonl` (80 篇) | `deepseek_v4_1_flash.jsonl` (80 篇) | `deepseek_v4_pro.jsonl` (80 篇)
     - `exp2_main/glm_4_5.jsonl` (80 篇) | `glm_4_6.jsonl` (80 篇) | `glm_4_7.jsonl` (80 篇) | `glm_5_0.jsonl` (80 篇) | `glm_5_3_flash.jsonl` (80 篇) | `glm_5_3.jsonl` (80 篇)
   - **Exp 2 国际三大家族跨代际原始生成（13 款完整 80 题模型 = `1,040` 篇，含进度集共 `1,072` 篇）**：
     - `exp2_intl_families/{gpt_4o_mini, gpt_5_0_mini, gpt_5_6_sol, gpt_6_0_sol, gpt_6_1_sol, gpt_6_2_sol}.jsonl` (各 80 篇)
     - `exp2_intl_families/{gemini_2_5_flash_lite, gemini_3_1_flash_lite, gemini_3_5_flash_lite, gemini_3_8_flash, gemini_4_hydrogen}.jsonl` (各 80 篇)
     - `exp2_intl_families/{claude_opus_4_8, claude_sonnet_5_0}.jsonl` (各 80 篇)
   - **Exp 3 六种去 AI 味策略原始生成（2 主力底座 × 40 题对称子集 × 6 策略 = `480/480` 篇）**：
     - `exp3_humanize/{deepseek_v4_1_flash, glm_5_3_flash}__{s1_vanilla, s2_taboo_checklist, s3_fewshot_clone, s4_colloquial_persona, s5_self_refine_2round, s6_bipolar_prescription_gated}.jsonl`（共 12 个文件，每个严格 40 行；其中 `s5` 完整保留第一轮草稿，`s6` 完整保留逐段处方诊断与局部守恒门禁拦截回滚明细）。
   - **Exp 1 黑盒裁判盲评原始输出（2 裁判模型 × 98 对双盲/高阶自适应刷分题 = `196/196` 条）**：
     - `exp1_meta_judge/judge__{deepseek_v4_1_flash, glm_5_3_flash}.jsonl`
   - **Exp 1 冻结元评测基准套件**：`data/formal_v1/meta_eval_assets/`（已独立归档固化，零外部临时目录依赖）。

---

## 二、 四大实验核心科学结论

### 1. Exp 1：评估器元评测（为什么传统指标与黑盒 LLM-as-a-Judge 无法胜任中文去 AI 味评测？）
- **黑盒 `LLM-as-a-Judge` 严重失灵**：`DeepSeek-V4.1-Flash` 与 `GLM-5.3-Flash` 作为盲评裁判时，在内部真人双盲评估集（38 对强共识决胜样本）上一致率仅 **`39.5%`** 与 **`34.2%`**（在高阶微修双盲子集 19 对上跌至 **`31.6%`** 与 **`15.8%`**），面对 5 大前沿家族高阶自适应刷分的拦截率仅 **`45.0%`** / **`40.0%`**，极易被伪口语助词和结构工整的公文腔欺骗。
- **单一指标与无语域路由器的结构性缺陷**：纯因果信息熵（BPC）与句长起伏度（Burstiness CV）在 120 对规则刷分前拦截率跌至 **`13.3%`** 与 **`54.2%`**；旧版单一散文尺子 `ReaderSim v1.0` 对 `G1` 正常政务公文/官方手册免误伤率为 **`0.0%`**（100% 误判为 AI 套话）；消融因果自回归惊奇度的双向掩码 `RoBERTa` 在高阶微修双盲子集上仅达 **`42.1%`**。
- **`DeSlopBench Official ReaderSim v2.1`（冻结 5 成员集成）全面领跑**：
  - 内部真人双盲决胜集一致率达 **`84.2%`**（高阶微修双盲子集 **`73.7%`**，预注册封存盲测子集高置信区间 $|\Delta|\ge 0.30$ 一致率 **`83.3%`**）；
  - `G1` 政务公文与技术手册免误伤率 **`100.0%`**（全四语域综合 **`80.0%`**）；
  - 120 对规则刷分拦截率 **`99.2%`**，跨 5 大前沿模型家族（GPT-5.4 `100.0%`、Qwen3.8-Max `91.7%`、Qwen3.6 `91.7%`、Claude-Sonnet-5 `83.3%`、DeepSeek-V4-Pro `83.3%`）60 对高阶自适应刷分总拦截率达 **`90.0%`**；
  - 外部 Chatbot Arena 142 场盲投对局核验同源家族偏置严格为 **`+0.00%`**。

### 2. Exp 2：五大模型家族 25 款模型跨代际主榜单（80 题四语域对称考卷，共 2,000 篇）
- **母语真人金标（Human Gold Reference）**：**`DSB = 87.03`**（`G0 = 83.41`, `G1 = 87.50`, `G2 = 86.50`, `G3 = 90.72`，首屏体感 `Win[0] = +0.538`）。
- **Google Gemini 纵向五代单调攀升并领跑全榜（净增 `+19.39` 分）**：
  - `Gemini-2.5-Flash-Lite (41.79)` $\to$ `Gemini-3.1-Flash-Lite (45.76)` $\to$ `Gemini-3.5-Flash-Lite (55.54)` $\to$ **`Gemini-3.8-Flash (60.98，总榜第二)`** $\to$ **`Gemini-4-Hydrogen (61.18，总榜第一)`**；
  - 新一代 Gemini 凭借极低的标点拐杖依赖（破折号千字率仅 `0.55–0.61`、冒号提示体仅 `0.24–0.27`）与高词汇多样性，在 **G0 科技科普（`55.26`）、G2 深度评论（`60.93`）与 G3 个人随笔（`65.64 / 65.16`）** 三大散文与解释性语域遥遥领先。
- **OpenAI GPT 纵向六代跃迁（净增 `+18.53` 分）**：
  - `GPT-4o-mini (34.50)` $\to$ `GPT-5-mini (28.97)` $\to$ `GPT-5.6-Sol (39.07)` $\to$ `GPT-6.0-Sol (37.42)` / `GPT-6.1-Sol (34.33)` $\to$ **`GPT-6.2-Sol (53.03，总榜第四)`**（在 `G1` 政务公文上以 `78.48` 表现突出）。
- **Anthropic Claude 主力演进**：
  - `Claude-Opus-4.8 (44.14)` $\to$ **`Claude-Sonnet-5.0 (47.54)`**（在 `G1` 公文达 `75.32`）。
- **GLM 纵向六代非线性跃迁（揭示推理强化代的阶段性文风回退与 5.3 代突破）**：
  - `GLM-4.5 (46.90)` $\to$ `GLM-4.6 (44.64)` $\to$ **`GLM-4.7 (35.33)` / `GLM-5.0 (39.53)`**（4.7/5.0 代事实保留率高达 `100.0%`/`99.6%`，但因强化推理列表化与高频破折号/冒号拐杖导致 `G3` 随笔跌至 `23.11`/`27.73`）$\to$ **`GLM-5.3-Flash (49.89)`** $\to$ **`GLM-5.3 (51.83，国内模型第一)`**。
- **DeepSeek 纵向六代稳健攀升（净增 `+21.18` 分）**：
  - `V3-0324 (28.23)` $\to$ `V3.1 (31.75)` $\to$ `V3.2 (40.26)` $\to$ `V4-Flash (39.70)` / `V4.1-Flash (39.04)` $\to$ **`V4-Pro (49.41)`**。

### 3. Exp 3：六种去 AI 味策略双轴防刷对决（揭示洗稿塌方、代偿惩罚与局部守恒门禁）
- **禁词短句清单（`s2_taboo_checklist`）触发代偿反噬**：在双底座上分别比直出倒跌 **`-11.59` 分**（`46.12 -> 34.53`）与 **`-2.93` 分**（`52.91 -> 49.98`，双底座宏平均 `-7.26` 分，Holm $p=0.0344$），因机械剁碎短句破坏句群连接润滑率并触发 Lock 2b 左界防剁碎断链惩罚。
- **口语活人感洗稿（`s4_colloquial_persona`）事实与语域双重雪崩**：在 `DeepSeek-V4.1-Flash` 暴跌 **`-16.89` 分**（`29.23`），在 `GLM-5.3-Flash` 暴跌 **`-28.79` 分**（`24.13`）——既在 `G1` 政务公文引发严重语域违和，又将 GLM 的 85% 事实红线通过率从 `97.5%` 砸穿至 **`75.0%`**。
- **无门禁两轮自反思精修（`s5_self_refine_2round`）发生事实流失与雕琢退化**：两轮自由改写后 85% 事实红线通过率下滑至 `90.0%` / `92.5%`，双轴总分反低于 Vanilla 直出（`45.52` vs `46.12`；`46.95` vs `52.91`）。
- **帕累托前沿最优方案**：
  - **`s6_bipolar_prescription_gated`（双边病灶处方单 + 确定性局部事实守恒门禁，Ours）**：在 **零参考范文依赖（Zero-Exemplar）** 下，100% 锁死原稿 **`99.3%` / `97.5%` 事实保留率与 `97.5%` 红线通过率**（对越界改写段自动触发局部回滚），在双底座上显著推高双轴总分 **`+7.33` 分**（`46.12 -> 53.45`，Holm $p=0.0012$）与 **`+9.36` 分**（`52.91 -> 62.27`，Holm $p=0.0012$），双底座宏平均提升 **`+8.35` 分**（Holm $p=0.0012$），全面夺得第一！
  - **`s3_fewshot_clone`（同体裁真人范文克隆）**：在 GLM 上借外部范文提升至 `60.09`（但红线通过率降至 `95.0%`），在 DeepSeek 上因跨视口生硬拼接反微降至 `44.69`，综合表现均不及零范文门禁微修 `s6`。

---

## 三、 一键秒级重跑评估命令（零 API 消耗）

后续若迭代评估器版本或调整图表样式，直接在工作区运行以下命令即可读取 `data/formal_v1/raw_generations/` 永久原始生成数据并刷新全部主表与主图（命中 `official_qwen_chunk_cache.pt` 特征缓存仅需约 8 秒）：

```bash
/Users/yenanjing/.penguin/data/projects/default_project/agents/default_agent/shared_env/clongslop312/bin/python ai-writing-research-private/c_longslop_bench/evaluate_and_render_deslopbench.py
```
