# 训练日志索引 · 2026-12-29

[六类正式训练进度](SIX_DATASETS_PROGRESS_2026-12-28.md)列出正式结果、在途作业和验收缺口。

| 实验 | 验收记录 |
|---|---|
| 代码 MBPP / APPS | [数据、隔离判分、冒烟和 SFT](CODE_ACCEPTANCE.md) |
| 企业破产 | [数据、入口与冒烟](SOL_RISK_ACCEPTANCE.md) |
| TAT-QA / ConvFinQA | [表格问答和多轮验收](SOL_TABLE_QA_ACCEPTANCE.md) |
| 信用卡违约 | [数据、冒烟日志与当前证据](SOL_CREDIT_ACCEPTANCE.md) |
| 合成 AML | [划分、评分与训练预检](SOL_AML_ACCEPTANCE.md) |
| 历史数学 | [验收记录](SOL_MATH_ACCEPTANCE.md) · [逐步指标](SOL_MATH_RL_STEPS_2026-12-28.csv) · [离线分析](MATH_REVIEW_2026-12-28.md) |

[本次逐步指标](SOL_RL_STEP_METRICS_2026-12-29.csv)从 Trainer 日志的结构化诊断字段提取。TAT-QA GRPO 包含正式运行全部 886 步，NGRPO 包含上传时已落盘的 479 步，信用卡 GRPO 包含 1 步冒烟。数据列仅包含数值与公开任务标签。训练采样奖励与独立评测分别见验收记录。
