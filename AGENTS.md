# AGENTS.md — GPT-6.2 Sol 当前工作指令

> **当前日期 2026-12-14。本文优先约束执行，不是历史计划。** 研究工作分支 `docs/research-status-2026-12-04`；执行者先检查工作树和 HEAD，勿在 `main` 上误用旧文件，勿覆盖未提交数据和他人修改。
>
> **第一件事：只读 [docs/research/FINQA_FULL_V1_RUNBOOK.md](docs/research/FINQA_FULL_V1_RUNBOOK.md)，然后看 [docs/research/TASK_BOARD.md](docs/research/TASK_BOARD.md) 的 CURRENT TASK。** 没有明确当前任务，不要自行从旧任务 ID 中挑任务。

## 唯一当前目标

建立 **FINQA-FULL-V1 正式科研基线**，而不是修复旧 160 题实验或继续 HPO。

- 完整官方 FinQA：原始 train **6,251**、dev **883**、test **1,147**。有效行数/去重/拒绝原因须根据实际输入重新计算；**不选择旧 160 题池作为新正式训练数据**。
- 先完成 `FINQA-FULL-DATA-01`：数据、Verifier、Reward、难度、版本与 SHA 的只读审核。**当前阶段不启动 NPU 训练**。
- 下一阶段需要新 `FINQA-SFT-V1`，从已核验 Qwen3-8B Base 与全量清洗后的 train 产生；禁止未经检查复用旧 SFT。再用**同一 SFT-V1** 做 GRPO/NGRPO 对照。
- 机制顺序：难度 → Correctness → Reward → Advantage → **真实 Actor Update** → 独立 Dev 质量 → Token/NPU 成本。**不得为了显示更多指标而造指标，也不在没有机制证据时搜索 LR/Group Size。**
- HPO/Recipe/迁移/数学/代码任务目前全部**暂停新跑数**，旧实验和结果见 [历史记录](docs/research/HISTORY.md)。此暂停是当前执行优先序，不是删除长期科学目标。

## 不得越过的边界

1. **只执行任务看板 CURRENT TASK**。数据审计、检查仓库/数据、读日志/镜像及离线测试无需把它们冒充模型训练；不自动推进下一阶段。
2. 未获用户明确的 NPU 资源/长训练批准，**禁止**启停他人的训练、启动 SFT/RL、多卡长跑、重建 Docker 镜像、删除/覆盖 Checkpoint、修改共享实验目录或产生外部费用。
3. 使用核验过的**原始 OpenPangu 基础镜像 + 容器运行时可回滚 Patch**，唯一规范 [IMAGE_BASELINE.md](environment/IMAGE_BASELINE.md)。历史 `mathfix` / `toolkit-recovery` 非默认。核验 Docker Image ID、verl SHA、Patch SHA 与 check/apply/check/restore，版本不符 `BLOCKED`，不静默自动构建派生镜像。
4. **当前仓库 `tools/finqa/run_finqa_grpo.sh` 和 `run_finqa_sft.sh` 仍是旧工具**：旧脚本的固定 `train_batch_size`、50 Step、`lr`、`rollout.n`、`save_freq=-1`、`test_freq=-1` 不等于 FULL-V1 设计。严禁直接运行旧启动命令以充当新正式实验。要先检查有效训练覆盖、resolved Hydra config、真实保存与评测流程。
5. 数据原始 train/dev/test 严格隔离；Test 不能用于调参、Prompt 修改、筛选或试跑。FinQA 的 Reward 上界为 4.0，本仓库 NGRPO `max_reward` 应等于真实上界（当前为 4.0），不是旧通用示例的 1.0。
6. 不把 `advantage != 0` 当成真实 Grad；不把训练 Reward 当独立效果；不把未知 Verifier 当错误；不把 Token Signal 当真实逐 Token 梯度；不把算法标签当实现证据。
7. 历史 12/04 和 12/14 的结果**保留**，但不得与本次新 SFT/完整 FinQA 对照混合；没有新 Run Manifest / SHA / 原始日志，只能写 `server_reported`。
8. Git 不得推送模型权重、原始敏感金融数据、完整 Rollout、服务器内网信息、密钥、checkpoint；只提交版本化代码、测试、脱敏摘要与可审计证据链接。

## Sol 实际工作程序

**每回合只完成一项任务。**

1. 读 `docs/research/FINQA_FULL_V1_RUNBOOK.md` 当前步骤，核对 `docs/research/TASK_BOARD.md` 的 `CURRENT TASK`、分支与本地修改。
2. 审核输入路径、文件、脚本 CLI、实际镜像/数据/model hash，列出 `expected`；不假设旧文档所述环境当前存在。
3. 只读核对/允许的离线改动 → 运行实际测试 → 保存 `actual`、命令/退出码、失败原因；修改代码先写验收，记录变更与回滚。
4. 更新 `TASK_BOARD` 当前状态与末尾交接（历史不回写）；相关代码/文档提交在当前工作分支；报告提交 SHA。
5. 停止。**不要自己从数据审计自动推进 SFT 或 RL**；待下一次明确授权。

验收等级：`SPECIFIED`（文字计划）→ `UNIT_VERIFIED`（黄金测试）→ `INTEGRATION_VERIFIED`（端到端源数据）→ `RUNTIME_VERIFIED`（真实主机和独立证据）。失败用 `FAILED`，缺授权或关键输入用 `BLOCKED`；不能把文档变更登记成真实训练成功。

## 其他资料如何使用

- 科学假设与实验资格：[EXPERIMENT_PROTOCOL.md](docs/research/EXPERIMENT_PROTOCOL.md)；项目研究总控：[RESEARCH_MASTER_PLAN.md](docs/RESEARCH_MASTER_PLAN.md)。
- 数据/Reward/Actor 诊断可参考 [ABDE_AGENT_EXECUTION_CHECKLIST.md](docs/ABDE_AGENT_EXECUTION_CHECKLIST.md)、[ACCEPTANCE_FIRST_EXECUTION_PLAN.md](docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md)，但**它们不是新的任务队列**。
- Dashboard 代码与展示不是当前阻断项；不执行旧 UI 计划。历史源码和历史实验记录保留在 Git，不通过旧 README、历史环境迁移或 2026-11 快照决定当前下一步。
- 特别注意 `src/rl_diagnostics/evaluators/code_evaluator.py` 的普通子进程**不是安全沙箱**。未来代码训练必须先验收隔离执行。

## 必须提交的交接格式

```text
Task ID + current branch/HEAD + git status:
输入 SHA、验证的实际数据行数与过滤原因:
实际命令、退出码、expected / actual:
证据工件路径、是否脱敏:
已验证 / 未验证 / BLOCKED:
是否启动 NPU 训练（默认：否）:
变更和回滚:
Commit SHA:
下一项最小任务（不自动执行）:
```
