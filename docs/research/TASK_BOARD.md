# FINQA-FULL-V1 — Sol 自动执行任务看板

> 更新：**2026-12-15**；实际服务器证据截至远端提交 `95d1ac2`（原数据审计结果）。**唯一执行方式见 [FINQA_FULL_V1_RUNBOOK](FINQA_FULL_V1_RUNBOOK.md)；[AGENTS.md](../../AGENTS.md) 允许在限定实验范围内连续推进，不再每个阶段单独等聊天授权。** 研究目标：[总控](../RESEARCH_MASTER_PLAN.md)，历史旧实验：[HISTORY](HISTORY.md)。
>
> **文档允许下一阶段执行 ≠ 任何新训练已发生**。当前只看到此前官方数据验证和转换的 Git 证据，不声称 SFT/RL 已运行。

## CURRENT PHASE（Sol 当前应执行）

| 项目 | 当前状态 |
|---|---|
| **项目** | `FINQA-FULL-V1`，官方完整 FinQA train + 新 SFT + GRPO/NGRPO 对照 |
| **阶段** | **`DATA-AUDIT` / `IN_PROGRESS`**（继承 Sol 已执行的审计，不重跑） |
| 已经完成 | 官方 source commit `0f16e2867befa6840783e58be38c9efb9229d742`；原始 rows 6251/883/1147；8,281 条程序验证零失败；SFT/RL Parquet 转换成功；按 ID 统计唯一 |
| 下一步必须自己处理 | 清洗 train 的 1 条完整 Train–Dev Prompt 重复（从 clean train 排除）；核查 25 个仅题面重合；用真实 Qwen3 tokenizer 复核长度；统计 SFT 前静态难度；补 Reward 黄金测试；核验官方原始镜像/运行时 Patch；完善 FULL-V1 启动器/Manifest |
| **本阶段结束后** | **`AUTO_ADVANCE` 至 `ENV-PREFLIGHT` → `SFT` → `RL-SMOKE` → `RL-SEED42` → `RL-SEED43-44` → `MECH`**。不得因为“先完成数据审计/写好报告”就停止 |
| 允许启动 NPU | **有限授权**：仅已分配且空闲的服务器，最多 8 NPU / 1 并发训练；SFT 1 次 clean train 遍历 + GRPO/NGRPO seeds42/43/44 各最多 1 次 clean train 遍历；各 Run 先冻结实际步数/生成量/资源预算并通过 Smoke，超范围硬停止；**不需要每个 Gate 重新询问用户** |
| 仍禁止 | 外部付费、抢占他人任务、修改共享权限、派生 Docker 镜像、HPO、额外算法/任务、无限 Epoch、删除旧 Run / 原始官方数据 / Test 泄漏 |
| 当前状态口径 | 旧 Sol 审计报告写 `BLOCKED` 是旧“每个阶段必须停止”规则下的交接标记；实际还需要完成的可修复检查属于 **IN_PROGRESS**，不要将其当作不可修复的 HARD_BLOCK |
| 证据路径 | [data_audit.json](../../artifacts/finqa-full-v1/data_audit.json) · [validation_report.md](../../artifacts/finqa-full-v1/validation_report.md) · [source_validation.json](../../artifacts/finqa-full-v1/source_validation.json) |

## 自动连续执行队列（仅限本批 FinQA）

| 当前完成 → 下一阶段 | 验收与行为 |
|---|---|
| `DATA-AUDIT` → `ENV-PREFLIGHT` | clean train 有真实 Hash/唯一样本数/排除清单；cross-split 泄漏检查、Tokenizer/静态难度、Reward/Verifier 测试可复算。**完成直接转下一项** |
| `ENV-PREFLIGHT` → `SFT` | 原始基础镜像 Image ID/verl/运行时 Patch、合法空闲 NPU、完整预算/版本、FULL-V1 SFT/RL 新启动器已审查并通过最小测试 |
| `SFT` → `RL-SMOKE` | Qwen3-8B Base 形成新 SFT-V1，clean train 实际覆盖一遍或报告完整性限制，checkpoint 可恢复，Dev 883 逐题评测，`p0` 采样与冻结桶（**不是 SFT 前置**） |
| `RL-SMOKE` → `RL-SEED42` | GRPO/NGRPO 各 1 Step 通过、同一 SFT checkpoint，NGRPO `max_reward=4.0`，真实 Reward/Advantage/Actor/保存路径可核查 |
| `RL-SEED42` → `RL-SEED43-44` | GRPO/NGRPO 匹配清洗全集与覆盖预算，各 Run 原始配置/Token/NPU/Dev/checkpoint/退出码可查；不自动调参 |
| `RL-SEED43-44` → `MECH` | Seeds43/44 成对运行或有可信、可定位的失败及允许范围内 ≤2 重试；不挑选赢家 |
| `MECH` → `COMPLETE` | 分层的 Correctness、Reward、Advantage、真实 Actor 证据（缺实录则 `not_recorded`）、独立 Dev 和成本、负例与适用边界报告；**到此才停止本研究批次** |

**决定下一步的规则**：`PASS → AUTO_ADVANCE`；可修复缺测/代码问题 → `AUTO_FIX/CONTINUE`；权限/安全/真正不可修复环境问题 → `HARD_BLOCK` 并附测试与失败证据。严禁只写“需要审计”就停止或向用户索要下一条操作口令。详情见 Runbook §6。

## 范围边界与研究记录

- 完整官方 FinQA Train 原始 6,251；有效 clean train 实际数量取决于查重与长度筛选。Dev 883、Test 1,147 不混入训练；Test 最终冻结后才考虑一次性使用。
- 12 月 4/14 日的 160 题训练与 HPO 不用于选新基线超参或判断本批 GRPO/NGRPO 正式优劣，历史数据留 [HISTORY](HISTORY.md)。
- 三任务×两算法×三 Seed 的 18 条目标矩阵仍是远期研究安排；**这次自主包络只含 FinQA 的 6 条 RL Run 和新 SFT**。MATH/代码需另立授权。
- 当前未上传完整权重、原始运行日志或新训练数据；未实际执行的检查不升级 `RUNTIME_VERIFIED`。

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

