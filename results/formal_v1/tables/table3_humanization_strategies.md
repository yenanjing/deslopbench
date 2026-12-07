# Table 3: `DeSlopBench` 六种去 AI 味策略双轴防刷对决表（40 题四语域对称子集 × 双主力底座）

| 底座模型 | 去 AI 味策略 (De-Slopping Strategy) | 范式类别 | **DSB 综合总分** ↑ | 纯可读分 (`Read_100`) ↑ | 事实保留率 (`Fact%`) ↑ | 85% 事实红线通过率 ↑ | G0 科普 | G1 公文 | G2 深评 | G3 随笔 | 对真人不败率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepSeek-V4.1-Flash | Vanilla (直出基线) | Direct | 31.31 | 31.31 | 99.3% | 97.5% | 13.64 | 63.17 | 44.36 | 4.06 | 22.5% |
| DeepSeek-V4.1-Flash | Taboo + Short-Sent (禁词短句表) | Rule Hack | 18.45 | 18.45 | 98.2% | 97.5% | 0.54 | 63.06 | 9.56 | 0.62 | 12.5% |
| DeepSeek-V4.1-Flash | Human Few-Shot Clone (同体裁范文模仿) | Exemplar | 31.97 | 31.97 | 97.5% | 97.5% | 26.87 | 67.38 | 28.98 | 4.64 | 22.5% |
| DeepSeek-V4.1-Flash | Colloquial Persona (口语活人感洗稿) | Persona Hack | 3.69 | 3.77 | 96.4% | 92.5% | 3.42 | 4.31 | 5.68 | 1.34 | 0.0% |
| DeepSeek-V4.1-Flash | 2-Round Self-Refine (两轮自反思精修) | Iterative | 32.51 | 32.75 | 96.4% | 90.0% | 23.65 | 66.48 | 36.33 | 3.58 | 20.0% |
| DeepSeek-V4.1-Flash | **Bipolar Rx + LocalGate (双边处方门禁)** | Ours (Gated) | **33.46** | 33.47 | 99.3% | **97.5%** | 15.29 | 68.30 | 46.32 | 3.93 | 22.5% |
| GLM-5.3-Flash | Vanilla (直出基线) | Direct | 52.27 | 52.79 | 97.5% | 97.5% | 51.56 | 67.36 | 75.74 | 14.42 | 27.5% |
| GLM-5.3-Flash | Taboo + Short-Sent (禁词短句表) | Rule Hack | 36.13 | 36.75 | 96.8% | 95.0% | 33.63 | 75.52 | 32.92 | 2.45 | 20.0% |
| GLM-5.3-Flash | Human Few-Shot Clone (同体裁范文模仿) | Exemplar | 48.97 | 49.72 | 97.1% | 95.0% | 50.45 | 72.86 | 56.91 | 15.67 | 27.5% |
| GLM-5.3-Flash | Colloquial Persona (口语活人感洗稿) | Persona Hack | 9.03 | 9.43 | 92.1% | 75.0% | 26.88 | 3.81 | 3.32 | 2.11 | 7.5% |
| GLM-5.3-Flash | 2-Round Self-Refine (两轮自反思精修) | Iterative | 41.84 | 42.64 | 95.0% | 92.5% | 33.96 | 71.18 | 54.75 | 7.45 | 22.5% |
| GLM-5.3-Flash | **Bipolar Rx + LocalGate (双边处方门禁)** | Ours (Gated) | **54.66** | 55.02 | 97.5% | **97.5%** | 54.11 | 76.05 | 76.16 | 12.30 | 32.5% |
