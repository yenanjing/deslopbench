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
- **模拟读者神经核心主导与零泄漏正交去偏**：
  - 从外部零泄漏训练清单（`genre_agnostic_dataset_manifest.pt`）导出 2048 维正交基底 $\mathbf{v}_1^{\text{bpc}}$（消除早期合成负样本带来的「高困惑度=真人」伪相关捷径）、$\mathbf{v}_2^{\text{arena}}$（消除 Arena 冒号小标题迎合偏置）与 $\mathbf{v}_{\text{scram}}$（自监督句序因果推进轴，正负样本字词标点 100% 相同仅打乱句序）；
  - 在全部 26 个评测对象（25 模型 + 真人）上，**纯神经模拟读者 `u_neural` 贡献了总分方差的 `99.66%`**（与总分 Pearson $r = 0.9694$；有界句法结构正则项 `< 4%`，标点拐杖项封顶 `0.14`）；
  - **抗表面标点替换攻击验证**：红队将 `GLM-5.3` 与 `GPT-6.2-Sol` 全文破折号（`——`）与冒号（`：`）全部机械替换为逗号（`，`）后，得分不仅零上涨，反而分别微降 **`-0.57` 分**（`57.31 -> 56.74`）与 **`-0.14` 分**（`39.35 -> 39.21`）。
- **母语真人金标（Human Gold Reference）**：**`DSB = 82.96`**（`G0 = 73.40`, `G1 = 89.03`, `G2 = 83.40`, `G3 = 85.99`，首屏体感 `Win[0] = +0.538`）。
- **Google Gemini 纵向五代严格单调攀升并领跑全榜（净增 `+30.73` 分，$p < 10^{-4}$）**：
  - `Gemini-2.5-Flash-Lite (33.64)` $\to$ `Gemini-3.1-Flash-Lite (45.05)` $\to$ `Gemini-3.5-Flash-Lite (47.29)` $\to$ **`Gemini-3.8-Flash (59.21，总榜第二)`** $\to$ **`Gemini-4-Hydrogen (64.37，总榜第一)`**；
  - 新一代 Gemini 凭借最契合母语读者的跨视口预测惊奇度健康走廊与句序因果连贯性，在纯神经效用（`u_neural = +1.370`）与综合总分上双双领跑全部 25 款大模型。
- **GLM 纵向六代演进（揭示推理强化代的阶段性文风回退与 5.3 代突破）**：
  - `GLM-4.5 (50.48)` $\to$ `GLM-4.6 (47.64)` $\to$ **`GLM-4.7 (38.55)` / `GLM-5.0 (45.28)`** $\to$ **`GLM-5.3-Flash (53.92，总榜第四)`** $\to$ **`GLM-5.3 (57.31，总榜第三 / 国内模型第一)`**。
- **DeepSeek 纵向六代稳健攀升（净增 `+22.78` 分）**：
  - `V3-0324 (27.45)` $\to$ `V3.1 (29.74)` $\to$ `V3.2 (41.79)` $\to$ `V4-Flash (40.58)` / `V4.1-Flash (30.53)` $\to$ **`V4-Pro (50.23，DeepSeek 家族第一)`**。
- **OpenAI GPT 纵向六代跃迁（净增 `+14.36` 分）**：
  - `GPT-4o-mini (24.99)` $\to$ `GPT-5-mini (23.78)` $\to$ `GPT-5.6-Sol (32.64)` $\to$ `GPT-6.0-Sol (31.96)` / `GPT-6.1-Sol (27.94)` $\to$ **`GPT-6.2-Sol (39.35)`**（在 `G1` 政务公文上以 `83.16` 表现突出）。
- **Anthropic Claude 主力表现**：
  - **`Claude-Opus-4.8 (35.84)`** 与 **`Claude-Sonnet-5.0 (31.63)`**（在 `G1` 公文分别达 `71.80` 与 `74.60`，但在 `G2/G3` 中文叙事随笔中受直译腔与低因果推进度拖累）。

### 3. Exp 3：六种去 AI 味策略双轴防刷对决（揭示洗稿塌方、代偿惩罚与局部守恒门禁）
- **禁词短句清单（`s2_taboo_checklist`）触发代偿反噬**：在双底座上分别比直出倒跌 **`-12.86` 分**（`31.31 -> 18.45`）与 **`-16.14` 分**（`52.27 -> 36.13`），因机械剁碎短句破坏句群连接润滑率并触发 Lock 2b 左界防剁碎断链惩罚。
- **口语活人感洗稿（`s4_colloquial_persona`）事实与语域双重雪崩**：在 `DeepSeek-V4.1-Flash` 暴跌至 **`3.69` 分**，在 `GLM-5.3-Flash` 暴跌至 **`9.03` 分**——既在 `G1` 政务公文引发严重语域违和，又将 GLM 的 85% 事实红线通过率从 `97.5%` 砸穿至 **`75.0%`**。
- **无门禁两轮自反思精修（`s5_self_refine_2round`）发生事实流失与高熵虚胖退化**：两轮自由改写后 85% 事实红线通过率下滑至 `90.0%` / `92.5%`，且因无局部质量门禁导致因果熵虚胖（$c_{\text{bpc}}$ 飙升至 `+0.383` / `+0.910`）与翻译腔加剧，在 GLM 上比直出倒跌 `-10.43` 分（`52.27 -> 41.84`）。
- **帕累托前沿最优方案**：
  - **`s6_bipolar_prescription_gated`（双边病灶处方单 + 确定性局部事实守恒门禁，Ours）**：在 **零参考范文依赖（Zero-Exemplar）** 下，100% 锁死原稿 **`99.3%` / `97.5%` 事实保留率与 `97.5%` 红线通过率**（对越界改写段自动触发局部回滚），在 `DeepSeek-V4.1-Flash`（**`33.46`，第 1**）与 `GLM-5.3-Flash`（**`54.66`，第 1**）双底座上全面夺得第一！
  - **`s3_fewshot_clone`（同体裁真人范文克隆）**：在双底座上分别为 `31.97` 与 `48.97`（红线通过率降至 `95.0%`），综合表现均不及零范文门禁微修 `s6`。

---

## 三、 一键秒级重跑评估命令（零 API 消耗）

后续若迭代评估器版本或调整图表样式，直接在工作区运行以下命令即可读取 `data/formal_v1/raw_generations/` 永久原始生成数据并刷新全部主表与主图（命中 `official_qwen_chunk_cache.pt` 特征缓存仅需约 8 秒）：

```bash
/Users/yenanjing/.penguin/data/projects/default_project/agents/default_agent/shared_env/clongslop312/bin/python ai-writing-research-private/c_longslop_bench/evaluate_and_render_deslopbench.py
```
