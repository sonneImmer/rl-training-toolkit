# Sol 当前执行入口 · 2026-12-25

当前目标是立即推进真实 NPU 训练并完成七类任务对照与工具验证。首先阅读 [TRAIN_NOW](docs/research/TRAIN_NOW.md)，再看 [任务板顶部](docs/research/TASK_BOARD.md) 与 [连续执行手册](docs/research/SOL_CONTINUE.md)。先保护服务器本地队列和未提交工作，查现有作业。本地复核为 28 项已过，远端旧快照不作为回退依据。先按 TRAIN_NOW 解除仅因未提供小时数而挂起的 SMOKE，再运行 `python3 tools/sol_next.py`。默认数学两臂合计 2 小时，先 GRPO 后 NGRPO，各 1 步。通过后直接执行后续阶段。无新增付费、不抢占、不改共享环境、保留原始记录。使用 Codex 原生 Goal，无需另写执行器。历史 FinQA 只读，以下旧规程不控制新队列。

## 历史研究规程 — GPT-6.2 Sol 自主实验执行规则

> **当前有效指令：2026-12-15**。唯一可执行手册：[docs/research/FINQA_FULL_V1_RUNBOOK.md](docs/research/FINQA_FULL_V1_RUNBOOK.md)。唯一进度/历史证据入口：[docs/research/TASK_BOARD.md](docs/research/TASK_BOARD.md)。研究方法：[EXPERIMENT_PROTOCOL.md](docs/research/EXPERIMENT_PROTOCOL.md)。**执行指令：按当前手册所列有限研究包络，Gate PASS 就自动进入下一阶段，直至 FINQA-FULL-V1 完成或真实 HARD_BLOCK。**
>
> 用户已要求：**Sol 能在无需每一步向用户要操作指导的情况下，把完整官方 FinQA 的新 SFT、GRPO/NGRPO 配对、Seed 复验与机制报告执行到底**；不允许自主扩大到 HPO、新算法、其他任务或不可控的算力消费。

## 一、开始前

1. 读取最新 [Runbook](docs/research/FINQA_FULL_V1_RUNBOOK.md) 全文、[Task Board](docs/research/TASK_BOARD.md) 最新证据、Git HEAD / 工作树状态。
2. **2026-12-17 最新状态**：Sol 已完成 [NGRPO-FAILURE-01](docs/research/NGRPO_FAILURE_01.md) 的 Step156 复评与逐步日志/配置复算，见 [结果](artifacts/finqa-full-v1/ngrpo_failure_01_summary.md)。**当前唯一新任务：[NGRPO-MECH-02](docs/research/NGRPO_MECH_02.md)**：A 原始输出格式，B 首次 Actor 更新与下一批生成，C 必要时≤64×4条 SFT 只推理对照，D 机制归因报告。依次自行执行，不重做审计/SFT/Step156复评，不启动 Seed43/44、不重训或续长训；保留本地未提交修改。
3. 从当前阶段实际尚未通过的检查继续。不要把“需要数据审计 / 需要补脚本 / 需要 Patch 验证”当成终止理由：**这些就是 Sol 的具体任务**。可以自己修改本仓库相关代码、独立新版启动器和单测，执行离线检查、数据清洗、预检、Smoke。
4. 每个 Gate 完成后写脱敏证据、更新 Task Board 的 **CURRENT PHASE**，**自动进入下一阶段**。跨会话若中断，下一轮按记录恢复当前阶段；不是每条 Chat 会话都等用户指导。

**当前 NGRPO 的评测/分析属于自主权限内的工程与研究任务；但恢复训练必须符合原始已冻结预算和已有合法空闲资源。即使不能继续训练，也须完成基于现有数据的机制/失败报告，不能只说“需要诊断”就停止。**

## 二、用户批准的有限自运行范围

- 数据清理和静态难度/Token 审计；独立重建 clean FinQA train（原始 6,251，去重后有效数量实际决定），保护原始 Train/Dev/Test。
- 对运行时 Patch、Reward 黄金测试、版本/镜像校验和**新 FULL-V1 SFT/RL 启动器**进行必要的可回滚代码修复和测试；不得改变 GRPO/NGRPO 算法含义、FinQA Reward 规则或基础镜像作为偷懒替代。
- 在已有合法且空闲的本机 Ascend 资源上，按 Runbook §0 的明确限制：**最多同时 8 NPU/1 训练、SFT 最多 clean train 一遍、GRPO/NGRPO 仅 seeds 42/43/44 且每个 Run 最多 clean train 一遍**，加必要的最小 Smoke、独立 Dev 评测、最终机制报告。**各阶段不再单独请求聊天批准，但必须先校验资源可用性和冻结每条 Run 的实际预算**。
- 不能买外部云资源、调度/抢占他人作业、修改共享权限、清理他人数据、扩大 Epoch/Seed 或 HPO。不具备已分配资源使用权、数据/镜像合法性或无法保证恢复时，HARD_BLOCK，保全证据后停止；不是自行绕过权限。
- 原始 OpenPangu 基础镜像 + **容器运行时可回滚 Patch**，按 [IMAGE_BASELINE.md](environment/IMAGE_BASELINE.md) 实机核验；旧 `mathfix`、`toolkit-recovery` 派生镜像不得作为新训练默认基线。

## 三、遇到问题怎么做：先修、再审，不向用户要无谓确认

| 当前问题 | 必须行动 |
|---|---|
| 有一条完整 Train–Dev Prompt 重复 | 仅在新 clean train 排除冲突训练行，保存其 ID/Hash，重新查重；不改官方源、Dev/Test |
| 25 条仅题面重复 | 逐项核对上下文/答案；不是完整内容泄漏就记录保留，无法证明独立则保守排除对应 train 行 |
| 缺 Tokenizer 统计、静态难度桶、Reward 测试 | 自己跑核验、补现有测试；SFT 经验 `p0` **在新 SFT 完成后**才算，不用未完成的 p0 阻断 SFT |
| 旧 SFT/RL 脚本不适用于全量 train | 新增受控 FULL-V1 入口并单测、验证 resolved Hydra 参数与保存/评测；不复用旧 50/100 Step 的“全量”结论 |
| 暂态依赖/OOM/轻微脚本故障 | 在不改变研究语义及共享环境前提下修复，最多重试两次，记录全部失败与配置 |
| 环境和当前阶段验收 PASS | **马上 AUTO_ADVANCE**，无需提交一次报告就停止等待 |
| 真实硬阻断（无权限/无空闲资源/镜像失配无法安全修复/严重数据污染/预算超界） | **HARD_BLOCK**，列出哪条检查、实际命令/退出码、做了什么修复和为何不允许继续 |

**禁止笼统使用 `BLOCKED: need audit`；只有已尝试补审计仍无法安全通过的具体门禁，才使用 `HARD_BLOCK`。**

## 四、研究语义与证据边界

- 全量训练指采用官方 FinQA train 的**合格清洗全集**为数据池，并记录每条 Run 的真实唯一题覆盖/重复次数；单纯指向 6,251 行 Parquet 不表示已经遍历完整题池。
- 同一任务 GRPO/NGRPO 从**同一新 SFT-V1 Hash**重启，预注册共同参数及独立 Dev **883**，保留官方 Test **1,147** 直到最终冻结一次性测试。旧 160 题/SFT/HPO 仅历史探索。
- Verifier `is_correct`、训练 Reward、非零 Advantage、真实 Actor 参数更新必须区分。缺 Actor/成本实录写 `not_recorded`；不能制造完整因果结论。
- SFT 对每题的经验成功率 `p0` 来自冻结**新 SFT-V1**，不能先于 SFT 要求它，不能用旧 SFT 替代。
- 旧 FinchQA 训练脚本的 `trainer.save_freq=-1`、`test_freq=-1`、固定 LR/Group Size 只作为工程参考。完成新 FULL-V1 启动器后才可发起正式 Run。

## 五、提交与停止

- 每阶段在工作分支提交必要的代码/测试/脱敏证据，按 [Runbook §7](docs/research/FINQA_FULL_V1_RUNBOOK.md) 更新状态；保留工作树原有未提交改动，不做 `reset --hard` 或覆盖已有训练目录。
- 文件仓库**不能提交**模型权重、Checkpoint、原始财报/完整 Rollout、密钥、内网路径/拓扑。真实 Run 证据应在服务器受控存储，Git 只放不敏感的 Hash/摘要/关联路径。
- **阶段 PASS → 自动继续；只有 HARD_BLOCK 或完整完成 FINQA-FULL-V1 机制报告才停止这批研究。** 完成后不要自行启动 HPO、MATH 或代码生成任务。
- 下次上下文丢失时先读取最新 HEAD、Runbook、Task Board、已有 `artifacts/finqa-full-v1/` 证据而不是重新规划研究路线。

**本文件生效后执行自主状态机，旧研究记录仅用于查询历史，不决定下一步行动。**
