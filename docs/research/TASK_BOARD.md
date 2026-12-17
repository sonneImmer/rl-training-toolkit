# FINQA-FULL-V1 — Sol 自动执行任务看板

> 更新：**2026-12-17**；最新服务器执行摘要截至提交 `a75b334`（2026-12-17 09:32 CST）。**唯一执行方式见 [FINQA_FULL_V1_RUNBOOK](FINQA_FULL_V1_RUNBOOK.md)；[AGENTS.md](../../AGENTS.md) 允许在限定实验范围内连续推进，不再每个阶段单独等聊天授权。** 研究目标：[总控](../RESEARCH_MASTER_PLAN.md)，历史旧实验：[HISTORY](HISTORY.md)。
>
> **证据口径**：Sol 已报告 SFT 与 GRPO Seed42 实际训练完成，NGRPO Seed42 超时；GitHub 目前存的是脱敏摘要、未附完整服务器日志/权重，不将摘要等同独立复验。

## CURRENT PHASE（Sol 当前应执行）

| 项目 | 当前状态 |
|---|---|
| **项目** | `FINQA-FULL-V1`，官方完整 FinQA train + 新 SFT + GRPO/NGRPO 对照 |
| **阶段** | **`NGRPO-FAILURE-01` / `DIAGNOSE`（Seed42 子阶段）**；GRPO 完成、NGRPO 超时，尚未得到可信配对结果 |
| 已经完成 | Sol 报告：clean Train 6,250；SFT 391 Step，Dev **403/883**；经验难度标定 1,024×16；GRPO/NGRPO 双 Smoke；GRPO Seed42 **625/625 Step**，四次 Dev **398/400/396/401**；NGRPO 最后 Actor Step172，20h 超时 exit124；Step156 Checkpoint 已落盘但独立 Dev 评测 exit1（挂载路径） |
| **下一步由 Sol 自主执行** | **[NGRPO-FAILURE-01 专项执行页](NGRPO_FAILURE_01.md)**：修复已存在 Step156 Checkpoint 的 Dev883 评测路径，按 Step 追溯 6,920 条 Rollout、比较 GRPO/NGRPO 真实配置与早期生成，区分评测故障/实现不一致/训练退化；仅原有预算允许时恢复同一 Run，否则提交部分机制报告与失败证据。**禁止另起 625-Step 或直接 Seed43/44。** |
| **本阶段结束后** | `EVAL_FIXED/CONFIG_MISMATCH/TRAINING_DEGENERATION/ROOT_CAUSE_UNKNOWN` 具体分流，见 [NGRPO-FAILURE-01 §5](NGRPO_FAILURE_01.md)；有证据且预算允许才恢复原 Seed42，达到可信配对后才 Seed43/44；否则**自动做已有数据的 MECH 分析**，不反复询问、不无限续训。 |
| 允许启动 NPU | **有限授权**：仅已分配且空闲的服务器，最多 8 NPU / 1 并发训练；SFT 1 次 clean train 遍历 + GRPO/NGRPO seeds42/43/44 各最多 1 次 clean train 遍历；各 Run 先冻结实际步数/生成量/资源预算并通过 Smoke，超范围硬停止；**不需要每个 Gate 重新询问用户** |
| 仍禁止 | 外部付费、抢占他人任务、修改共享权限、派生 Docker 镜像、HPO、额外算法/任务、无限 Epoch、删除旧 Run / 原始官方数据 / Test 泄漏 |
| 当前状态口径 | **NGRPO 超时并非仅“需要更多审计”**：是有 `exit124`、晚期长度顶满和无效 Rollout 的真实异常；只有诊断才能判断工程问题还是训练行为退化，现阶段不能宣称 NGRPO 比 GRPO 差。无需重新开始数据审计/SFT。 |
| 证据路径 | [最新 Seed42 日志摘要](../../artifacts/finqa-full-v1/seed42_progress_20261217.md) · [原始数据审计（旧时点）](../../artifacts/finqa-full-v1/data_audit.json) · [可执行诊断](NGRPO_FAILURE_01.md)；旧 `data_audit.json` 中的 `BLOCKED/training_started=false` 是 12/14 快照，**不能解释成当前训练状态**。 |

## 自动连续执行队列（仅限本批 FinQA）

| 当前完成 → 下一阶段 | 验收与行为 |
|---|---|
| `DATA-AUDIT` → `ENV-PREFLIGHT` | clean train 有真实 Hash/唯一样本数/排除清单；cross-split 泄漏检查、Tokenizer/静态难度、Reward/Verifier 测试可复算。**完成直接转下一项** |
| `ENV-PREFLIGHT` → `SFT` | 原始基础镜像 Image ID/verl/运行时 Patch、合法空闲 NPU、完整预算/版本、FULL-V1 SFT/RL 新启动器已审查并通过最小测试 |
| `SFT` → `RL-SMOKE` | Qwen3-8B Base 形成新 SFT-V1，clean train 实际覆盖一遍或报告完整性限制，checkpoint 可恢复，Dev 883 逐题评测，`p0` 采样与冻结桶（**不是 SFT 前置**） |
| `RL-SMOKE` → `RL-SEED42` | GRPO/NGRPO 各 1 Step 通过、同一 SFT checkpoint，NGRPO `max_reward=4.0`，真实 Reward/Advantage/Actor/保存路径可核查 |
| `RL-SEED42` → **先 `NGRPO-FAILURE-01`** | NGRPO Step156 Dev 评测因挂载路径失败；优先恢复评测、分析 Rollout/Reward/Advantage 和真实配置；不重新训练。**未完成可信 Seed42 配对，不允许进入 Seed43/44**。如果不能在原预算内修复/恢复，自动完成现有证据的部分机制报告 |
| `RL-SEED43-44` → `MECH` | Seeds43/44 成对运行或有可信、可定位的失败及允许范围内 ≤2 重试；不挑选赢家 |
| `MECH` → `COMPLETE` | 分层的 Correctness、Reward、Advantage、真实 Actor 证据（缺实录则 `not_recorded`）、独立 Dev 和成本、负例与适用边界报告；**到此才停止本研究批次** |

**决定下一步的规则**：NGRPO Step156 评测/日志分析等可执行工程任务 → `CONTINUE/AUTO_FIX`；同 Seed42 实验能够在**既有剩余预算**内可信恢复 → `AUTO_ADVANCE`；发现模型机制退化或预算耗尽 → `CONTINUE_ANALYSIS/INCONCLUSIVE`，自动完成现有报告，**不要自行增加训练**；真正权限/资产硬障碍 → `HARD_BLOCK`。详见 [专项诊断](NGRPO_FAILURE_01.md)。

## 范围边界与研究记录

- 完整官方 FinQA Train 原始 6,251；有效 clean train 实际数量取决于查重与长度筛选。Dev 883、Test 1,147 不混入训练；Test 最终冻结后才考虑一次性使用。
- 12 月 4/14 日的 160 题训练与 HPO 不用于选新基线超参或判断本批 GRPO/NGRPO 正式优劣，历史数据留 [HISTORY](HISTORY.md)。
- 三任务×两算法×三 Seed 的 18 条目标矩阵仍是远期研究安排；**这次自主包络只含 FinQA 的 6 条 RL Run 和新 SFT**。MATH/代码需另立授权。
- 本次 Git 已上传 Seed42 脱敏实验摘要与 Run ID，但**没有完整原始运行日志、Checkpoint、模型权重、完整 Hydra 配置或逐题 Dev 结果**；不得据此把配对研究升级为 `RUNTIME_VERIFIED` 或算法优劣结论。

## 每阶段必须追加一条运行交接

```text
Time/executor/current phase:
Git branch/HEAD/worktree handling:
Action: CONTINUE | AUTO_FIX | AUTO_ADVANCE | HARD_BLOCK | COMPLETE
Commands + exit_codes + expected/actual:
Input versions and hashes/clean rows/excluded train IDs:
Reward/Verifier/Image/Patch/SFT/Resolved config hashes:
Run budget and actual resource usage (if NPU used):
Sanitized Git artifacts / protected server-only paths:
Errors/retries or reasons HARD_BLOCK (if any):
Next phase to continue automatically:
```

## 历史 Sol 交接（保持原文，不回写历史状态）

### 2026-12-14 FINQA-FULL-DATA-01 交接

- 执行时本地工作树为 `1295c67`，有未提交修改。按远端 `57ed315` 的 Runbook 核对数据。
- 官方 FinQA 版本为 `0f16e2867befa6840783e58be38c9efb9229d742`。Train / Dev / Test 为 6,251 / 883 / 1,147。黄金程序验证 8,281 条、失败 0，RL 与 SFT 格式转换均退出 0。
- 审计状态为 **BLOCKED**。发现 1 组 Train–Dev 完整 Prompt 重复，清洗后的训练题数待确认。当前 tokenizer 长度、难度覆盖、Reward 黄金测试及当前镜像与补丁证据待补齐。
- 旧实验已停止，新训练未启动。下一步继续完成 `FINQA-FULL-DATA-01` 的只读验收。
- [数据审计摘要](../../artifacts/finqa-full-v1/data_audit.json) · [验证报告与退出码](../../artifacts/finqa-full-v1/validation_report.md) · [黄金程序验证摘要](../../artifacts/finqa-full-v1/source_validation.json)

