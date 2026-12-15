# 研究任务看板 — 单一当前任务（供 GPT-6.2 Sol）

> 更新时间：**2026-12-14**。唯一运行手册：[FINQA_FULL_V1_RUNBOOK.md](FINQA_FULL_V1_RUNBOOK.md)，科学协议：[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)，镜像规范：[IMAGE_BASELINE.md](../../environment/IMAGE_BASELINE.md)，历史结果/决策：[HISTORY.md](HISTORY.md)。
>
> **重要：此次仅为 GitHub 文档变更，没有启动新训练或独立验证服务器。** 旧 160 题和 12 月 14 日的 HPO 结果不是当前正式全量基线。

## CURRENT TASK（唯一可立即领取项）

| 字段 | 当前值 |
|---|---|
| `task_id` | **FINQA-FULL-DATA-01** |
| `status` | **BLOCKED / 部分审计完成** |
| `priority` | P0 |
| `allow_npu_long_training` | **false**，无用户另行授权不得更改 |
| `inputs` | 官方 FinQA 原始 train/dev/test（历史行数 6251/883/1147），数据转换/验证器源码、只读 Git/主机环境 |
| `do_now` | 依照 Runbook §1 审核官方来源、真实 split SHA/样本数、train/dev/test 泄漏和唯一样本、过滤/长度/难度分布、Verifier/Reward 黄金测试、原始基础镜像与版本证据 |
| `deliver` | `artifacts/finqa-full-v1/data_audit.json`（脱敏摘要）、`artifacts/finqa-full-v1/validation_report.md`、真实测试命令/退出码/证据路径与 BLOCKED 原因 |
| `acceptance` | 文件存在且来源可查、有效清洗后 train 题数/唯一数可核对、Dev/Test 未用作训练、程序与 Reward 上下限核验、无捏造 PASS、无 NPU 长训练 |
| `stop_after` | **完成本任务后停止并报告；不得自行开始 SFT-V1** |

## NEXT TASKS（依赖满足且单独授权后才可执行）

| 顺序 | Task ID | 前置条件 | 实际完成标准 |
|---|---|---|---|
| 2 | `FINQA-SFT-V1` | DATA-01 通过 + Qwen3-8B Base/原始镜像/运行时 Patch 真实身份验证 + SFT 训练授权 | 全量清洗 train 上重新建立 SFT；有效样本覆盖/Token/优化预算已核对；真实运行退出与可恢复 Checkpoint；Dev 883 逐题结果；**不能默认旧 50 Step 即全量** |
| 3 | `FINQA-RL-SMOKE-V1` | 全新 SFT-V1 冻结 + 1-Step NPU 授权 | GRPO/NGRPO 各 1-Step，真实 Reward、Advantage、Group、Checkpoint、日志/退出码和 Patch 恢复 |
| 4 | `FINQA-RL-V1` | 双 Smoke 通过 + 冻结的共同算法/参数/训练覆盖预算 + 正式训练授权 | Seed42 GRPO/NGRPO 从同一个 SFT 起点；数据覆盖和 Token/NPU 对照；独立 Dev 和原始证据 |
| 5 | `FINQA-RL-SEEDS` | Seed42 证据合格 + 新增资源授权 | Seeds43/44 配对，不只选择最优曲线；保留失败/波动 |
| 6 | `MECH-FINQA-01` | 可信分层采样、真实 Reward/Advantage 与独立 Dev 记录 | 难度→信号→Actor（若实测）→质量/成本的机制解释、反例、局限 |
| 7 | `RES-05-ABLATION` | MECH-01 明确瓶颈 + 用户批准 | 只改变一个必要变量并保持其它控制条件 |
| 后续 | `MATH-BASELINE` / `CODE-SANDBOX` / `TRANSFER` / `RECIPE` | FinQA 机制研究完成后分项立案 | 不能先于当前任务消耗新训练预算 |

## 旧计划与新计划的界限

- 旧计划 `FINQA-BASELINE-100`、`HPO-01`、`HPO-TRIAL-01`、`HPO-02`、历史 `RUN-EVIDENCE-01`、`ENV-IMAGE-AUDIT-01` 等**保留为历史任务名称或通用验收要求，不是当前排队要自动执行的 Run**。
- 原三任务 × 2 算法 × 3 Seed 的**18 次研究目标**仍是长期研究矩阵，不意味着已经启动，也不授权按固定 18 次自动占用 NPU。
- 旧数据：官方 FinQA train 6,251；2026-12-04/14 的 160 道训练题以及 670 道 HPO 筛选题均属于历史小规模研究，不能填入本次全量 Train 清单。
- 历史记录出处：[HISTORY.md](HISTORY.md)。当前分支的历史任务看板旧版本可在 [0c3afc8 固定提交](https://github.com/sonneImmer/rl-training-toolkit/blob/0c3afc882498ef689a0f972012cad5d0b8f0c879/docs/research/TASK_BOARD.md) 查看，禁止更改历史数字。

## 每次交接强制格式（新增一条，不覆盖旧记录）

```text
Date/time + Executor:
Task ID: FINQA-FULL-DATA-01
Branch + HEAD + worktree clean/dirty:
Read-only checks / actual commands + exit_code:
Dataset source revision, raw rows, clean rows, dedup and SHA:
Reward/Verifier + Image ID/Patch check evidence:
Expected vs Actual / PASS or BLOCKED:
Paths to sanitized artifact / restricted full logs:
Git commit SHA (if committed):
Training started? NO by default
Next recommended task (NOT AUTO-RUN):
```

**机器无法核对的事实必须 `UNVERIFIED`，没有真实测试不得填 `RUNTIME_VERIFIED`。**


### 2026-12-14 FINQA-FULL-DATA-01 交接

- 执行时本地工作树为 `1295c67`，有未提交修改。按远端 `57ed315` 的 Runbook 核对数据。
- 官方 FinQA 版本为 `0f16e2867befa6840783e58be38c9efb9229d742`。Train / Dev / Test 为 6,251 / 883 / 1,147。黄金程序验证 8,281 条、失败 0，RL 与 SFT 格式转换均退出 0。
- 审计状态为 **BLOCKED**。发现 1 组 Train–Dev 完整 Prompt 重复，清洗后的训练题数待确认。当前 tokenizer 长度、难度覆盖、Reward 黄金测试及当前镜像与补丁证据待补齐。
- 旧实验已停止，新训练未启动。下一步继续完成 `FINQA-FULL-DATA-01` 的只读验收。
- [数据审计摘要](../../artifacts/finqa-full-v1/data_audit.json) · [验证报告与退出码](../../artifacts/finqa-full-v1/validation_report.md) · [黄金程序验证摘要](../../artifacts/finqa-full-v1/source_validation.json)
