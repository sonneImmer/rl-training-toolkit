# RL Training Toolkit

面向 Ascend 910B3 / VERL / Qwen3-8B 的可追溯强化学习训练与诊断研究工具。研究重点是**任务与难度如何影响正确性、Reward、Advantage、实际 Actor 更新、独立模型质量和计算成本**。GRPO/NGRPO 是当前第一组机制对照，不是单纯寻找最高 Dev 分数的 HPO 项目。

> **2026-12-28 当前入口**　[真实训练目标与解阻策略](docs/research/TRAIN_NOW.md) ·　[连续执行与跨任务训练](docs/research/SOL_CONTINUE.md) ·　[Sol V2.1 风险判断恢复与验收](docs/v2/V2_1_SOL_TASK.md) ·　[Sol 工作台 V2 开发与保全手册](docs/v2/SOL_RUNBOOK.md) · [当前进度](docs/research/TASK_BOARD.md) · [历史运行索引](artifacts/finqa-full-v1/history_index_v1.json)。沿用服务器已验证指标，先复核代码冒烟容量并推进六类实验，数学只做[复盘补证](docs/research/MATH_REVIEW_2026-12-28.md)。下方实验执行说明属于历史记录。

[运行 V2 界面示例](docs/v2/DEMO.md) · [查看 V2 验收结果](docs/v2/ACCEPTANCE.md)
>
> **2026-12-15 历史研究入口：** [FINQA_FULL_V1_RUNBOOK.md](docs/research/FINQA_FULL_V1_RUNBOOK.md)。机器上的 GPT-6.2 Sol **按这份手册的自主状态机连续推进，通过阶段 Gate 后自动开展下一阶段（含已限定的训练），不逐步向用户请示**；[TASK_BOARD](docs/research/TASK_BOARD.md) 登记唯一当前状态；[EXPERIMENT_PROTOCOL](docs/research/EXPERIMENT_PROTOCOL.md) 规定科学约束；[AGENTS.md](AGENTS.md) 规定 Agent 权限和交接。
>
> **本次 GitHub 文档整理≠新训练已经开始。** 使用的完整官方 FinQA 数据来源为 train **6,251** / dev **883** / test **1,147** 条（历史原始划分；过滤/去重后有效数量另记）。原 160 题 Pilot/100-Step/HPO 只能作为[历史探索](docs/research/HISTORY.md)，不作为新正式训练的基础和参数来源。

## 正式研究执行路径

1. **2026-12-17 当前 P0：`NGRPO-MECH-02`**。Sol 已完成 [第一轮故障报告](artifacts/finqa-full-v1/ngrpo_failure_01_summary.md)：新 SFT Dev **403/883**，GRPO Seed42 末步 **401/883**；NGRPO Step156 Dev 复评严格正确 **115/883**、格式有效 **251/883**，确认大量格式问题但机制因果未知。**按 [NGRPO-MECH-02](docs/research/NGRPO_MECH_02.md) 分析服务器真实原始输出、首次 Actor 更新与必要的 SFT 只推理对照，然后提交报告**；不要重复旧审计/评测，不重训、不启动 Seed43/44。
2. **前置条件通过后自动推进（已限定自主执行范围）**：从经核验的 Qwen3-8B Base，在**完整清洗后的官方 train** 上新建 `FINQA-SFT-V1`，不能默认继承旧实验的 SFT；先审计覆盖率和训练总预算，不能把旧脚本默认 50 Step 解释成完整训练。
3. **SFT/Smoke 验收后自动推进**：从**同一个 SFT-V1 Checkpoint** 开展 GRPO/NGRPO 受控实验；先各自 1-Step Smoke，再 seed 42 正式对照，通过后补 seed 43/44。逐条记录实际唯一题数、采样次数、生成 Token、更新数和 NPU 成本。
4. **机制分析**：比较分桶正确性/Reward/Advantage/实际 Actor 更新/独立 Dev 质量；**暂缓 HPO、Recipe 正式发布、跨任务新增训练**，直至产生明确机制假设和后续授权。

## Agent 必须遵守

- 环境规范：[原始 OpenPangu 基础镜像 + 容器启动后可检查、可回滚 Patch](environment/IMAGE_BASELINE.md)。**禁止**将历史 `mathfix`、`toolkit-recovery` 派生镜像当作当前默认环境；[2026-12-07 迁移记录](environment/MIGRATION_20261207.md) 仅供历史追溯。
- **现有 FinQA 启动脚本属于历史工具入口，并未根据 FULL-V1 协议完成重构**。它可能硬编码 50 Step、LR、Group Size、保存频率、HCCL 接口、旧镜像 tag，且 Run Manifest 不完整；**不得原样复制旧命令宣称执行 FULL-V1**。先审计并产生可执行的新配置、测试及验收。
- 用户已要求 Sol **按 Runbook §0 的有限包络自行完成 FinQA-SFT 与 GRPO/NGRPO 对照**：仅已有合法空闲本机 NPU、最多 8 卡和 1 个并发训练；SFT 最多 clean train 一遍，GRPO/NGRPO seeds42/43/44 每 Run 最多一遍；每条 Run 先冻结资源预算与失败/恢复门禁。**不自动购买资源、抢占现有作业、扩展 HPO/额外 Seed/Epoch、覆盖旧 Run 或上传敏感证据**。
- GitHub 保留代码、测试、协议、小型脱敏结果和可核验 SHA；完整 Rollout、财报训练原文、权重、Checkpoint、密钥和主机敏感信息留在受控存储。
- `SPECIFIED` 只是文档，`RUNTIME_VERIFIED` 要有实际退出码、运行环境、可追溯样本和独立评测。缺失填 `not_recorded`，失败写 `FAILED/BLOCKED`。

## 代码和必要参考

| 目录 | 作用 |
|---|---|
| `tools/finqa/` | 官方 FinQA 数据转换、校验、Verifier/Reward、SFT/GRPO/NGRPO 历史启动器 |
| `patch_tools/`、`patches/` | verl NGRPO、Rollout 证据、RL-Insight 等容器内补丁（须兼容性检查及回滚） |
| `src/rl_diagnostics/` | Group/Reward/Advantage、难度、训练稳定性、独立评测与诊断 |
| `notebooks/` / `web/` | 训练诊断显示（**不是**正式研究的阻断前置） |
| `docs/finqa/results/`、`docs/amlsim/`、`docs/finance_risk/` | **历史**数据清单与实验报告，不是新全量基线 |

- [研究问题与长期阶段](docs/RESEARCH_MASTER_PLAN.md) · [正式实验方法](docs/research/EXPERIMENT_PROTOCOL.md)
- [当前任务状态](docs/research/TASK_BOARD.md) · [统一历史证据](docs/research/HISTORY.md)
- [数据/Reward/Actor 黄金验收](docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md) · [专项工具任务](docs/ABDE_AGENT_EXECUTION_CHECKLIST.md)
- [未来 Recipe/Skill 的证据限制（**当前不执行**）](docs/research/SKILL_EVIDENCE_SPEC.md)
- [历史实验归档索引](docs/ARCHIVE_INDEX.md)

开发者基础单测（仅适用于已配置依赖的开发环境）：

```bash
python3 -m pip install -e '.[dev]'
pytest -q
```

**给 Sol 的唯一具体操作入口仍是 [FINQA_FULL_V1_RUNBOOK.md](docs/research/FINQA_FULL_V1_RUNBOOK.md)；不要把 README 中的路径或历史测试命令当作正式 NPU 运行授权。**
