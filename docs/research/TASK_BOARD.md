# Sol 任务板 · 2026-12-25

## CURRENT PHASE

**优先恢复 MATH-SMOKE · 启动待服务器确认**。执行 [TRAIN_NOW](TRAIN_NOW.md) 和 [连续执行细则](SOL_CONTINUE.md)。用户已要求利用空闲自有 NPU 启动训练。按 [12 月 25 日服务器复核](SOL_BLOCKERS_2026-12-25.md)，本地 28 PASS / 8 BLOCKED / 35 TODO，七个 SMOKE 仅待墙钟策略，另一项为可选 RL-Insight。Git 基线 493b0a5 的 SOL_QUEUE.json 只记录 1 PASS；**先保全并读取本机工作树，禁止覆盖本地队列或凭数量补 PASS**。

1. 查在途作业和本地验收，按 TRAIN_NOW 逐项解除纯墙钟阻塞并复查设备、锁和真实时限。数学两臂合计最多 2 小时，各最多 1 步。确认资源后立即运行，不以汇报或提交结束。
2. 首次实际启动后记录 run_id、作业状态和到期时间。更新本地队列和本区，脱敏同步服务器实际证据。没有启动证据不记 RUNNING。
3. 隔离模拟已验证 RECHECK → CONTINUE / MATH-SMOKE → MATH-SFT，原选择器 9 项测试通过。未连接 NPU，未替服务器改状态。

## 2026-12-24 历史交接（以下不作为当前指令）

**P0-03 · 部分实现，未通过**。P0-02 已通过隔离 Chromium 验收。P0-03 已实现日志曲线证据标记、诊断卡原位查看样本与单规则导出，并验证历史证据不被导出成实时事件；激活、恢复、断流与重启去重尚未验收。见 [验收与执行中断记录](../v2/ACCEPTANCE.md#v21--p0-03-2026-12-24)。队列保留 TODO，不登记不存在的后台作业。真实恢复副本留 P0-04，正式服务未重启。

- METRICS 通过前只做离线开发和各类数据准备。通过后按 MATH → CODE → RISK → CREDIT → TATQA → CONVFINQA → AML 调度独立训练，先核验已分配预算及任务前置条件。局部受阻转下一项。旧 FinQA 不续训。
- 2026-12-22 扩展至 71 个节点（含准备、验收和报告），补回信用卡违约、表格问答、多轮推理与合成反洗钱。独立评测、算法审计和迁移设计另列。队列选择器离线单测 9 项通过，首次返回 CONTINUE / P0-02。没有启动后台执行器或新训练。

## 2026-12-22 中断时的记录（以下为历史快照，旧禁训范围仅限原批次）

## 2026-12-24 · P0-03 执行中断与恢复点

- **本次上传：** `5162938` 实现七项内置稳定性中文界面；`34a7ec9` 增加证据步联动、样本查看及单规则快照导出。前端构建、定向 HTTP/工作台/队列测试及隔离 Chromium 检查结果见 [验收记录](../v2/ACCEPTANCE.md#v21--p0-03-2026-12-24)。这些是工作台应用层改动；本次没有修改 VERL/NPU 训练运行时 patch。
- **停止位置：** P0-03 只完成部分实现，没有验证完整状态转换和断流/重启行为，故队列仍为 TODO。没有训练或推理作业在途，也没有报告服务器权限或资源故障。
- **原因与责任：** 助手在完成代码、定向验证和提交后结束了执行轮次，只把剩余验收写成下一步；没有在该轮继续跑完可做检查，也没有接管独立执行器。这违反了连续执行手册，是执行中断，不是用户确认缺失或任务技术阻塞。
- **恢复动作：** 从 P0-03 现有实现继续；逐项验证告警激活/恢复、证据与事件去重、断流时不自动恢复、服务重启后不重复计数。先修复并重测；仅在所有断言与实际数据通过后将队列标 PASS，再由选择器继续 P0-04 及其他可独立工作。METRICS 前不启动训练/推理。

**V2.1 / P0-01 · 重建日志与 API 已通过，真实回放待验收**。已用 GRPO/NGRPO 归档指标复现 V2 缺少 `stability`，并接回旧版分析器。下一动作是 P0-02：在现有概览与诊断页显示中文内置规则及证据。真实恢复副本和浏览器验收在 P0-04 复核。详见 [V2.1 任务单](../v2/V2_1_SOL_TASK.md)和 [验收记录](../v2/ACCEPTANCE.md)。

| 顺序 | 任务 | 验收重点 |
|---|---|---|
| P0-01 | 恢复七项内置稳定性判断 | 先复现缺失，再比对 V1/V2 状态、阈值、观测值、证据步和解释。无 Rollout 时仍评估可用日志项。 |
| P0-02 | 在现有概览与诊断页呈现中文解释 | 默认显示全部内置规则，区分命中、早期观察、早期预警、未命中和无法判断。 |
| P0-03 | 联动事件、曲线、样本与导出 | 区分证据步、观察步和真实触发步。验证去重、重启、历史重算和断流。 |
| P0-04 | 完成第一轮等价性与交互验收 | 分别记录固定夹具、服务器恢复副本和浏览器结果，提交第一轮可复测版本。 |
| P0-05 | 修正字段发现、指标序列与覆盖率 | 核对各粒度分母，保留评测重试，验证零配置业务指标曲线。 |
| P0-06 | 核对 Rollout 采集补丁与跨源合并 | 在隔离副本验证应用和回滚，覆盖双写、重试、半行和缺更新。 |
| P0-07 | 完成第二轮浏览器验收 | 核对中文、桌面与窄屏、Run 切换与对比、刷新焦点、模板、拖拽和导出。 |
| P1 | 完成后续功能 | 依次推进组合规则与通用关联、跨 Run 同题配对、受控完整包入口，最后处理可选 RL-Insight。 |

每轮更新 [功能对照](../v2/FEATURE_PARITY.md) 和 [验收记录](../v2/ACCEPTANCE.md)，分别记录测试、重建日志、真实回放与浏览器验收。历史训练数据只读，沿用独立状态与输出目录。

### 2026-12-22 · V2.1 执行中断复盘

- **经过：** 同步 V2.1 指导书并整理任务板（`33f2c1c`）后，执行轮次结束，未开始 P0-01。随后完成 P0-01 的后端修复与离线验证（`a3f15cc`），又在交接时仅列出 P0-02，未实际进入。未启动后台续跑。
- **原因：** 将当轮交付误当成整份任务书的停止条件，未执行自动推进。不是技术阻塞，也不需要用户再次确认。全量测试中已有 AMLSim 用例缺少 `pandas`，不影响 P0-02。真实回放与浏览器验收留到 P0-04，不记为通过。
- **恢复点：** P0-02 待执行，在现有概览与诊断页展示七项中文内置规则、判断依据和证据。后续记录本项结果后直接开始下一项；如部分验收受阻，注明具体门槛和恢复条件，并继续不受影响的任务。不启动训练或推理，不改写历史数据。

## 2026-12-18 · V2-G 交接记录

**V2-G · PARTIAL / 实时工作台已交付**。新增累计训练步秒数和 Token 对齐、单 Run 按样本 ID 跨步追踪及脱敏证据包。前端构建和 367 项测试通过，服务器已核验两个对齐轴及证据包散列。剩余：跨 Run 同题配对、完整原件包页面入口、组合规则和可选 RL-Insight。见 [验收记录](../v2/ACCEPTANCE.md)。

服务器实时工作台监听本机 `8766`，入口 `/v2/`；旧 `8765` 服务保留。65 个独立运行根由显式清单接入，三条正式运行的 174 个权重分片已原址重算散列。启动及回退方式见 [功能对照](../v2/FEATURE_PARITY.md)。

## 历史研究记录 · 以下旧指令仅供追溯，不触发执行

## FINQA-FULL-V1 — Sol 自动执行任务看板

> 更新：**2026-12-17**；最新服务器诊断提交 `1540ac3` 已完成旧 NGRPO-FAILURE-01。**唯一执行方式见 [FINQA_FULL_V1_RUNBOOK](FINQA_FULL_V1_RUNBOOK.md)；[AGENTS.md](../../AGENTS.md) 允许在限定实验范围内连续推进，不再每个阶段单独等聊天授权。** 研究目标：[总控](../RESEARCH_MASTER_PLAN.md)，历史旧实验：[HISTORY](HISTORY.md)。
>
> **证据口径**：Sol 已报告 SFT 与 GRPO Seed42 完成、NGRPO Seed42 超时且已有 Step156 复评与逐步指标；GitHub 存的是脱敏汇总/Hash，原始数据和权重留在服务器，不将摘要等同外部独立复验。

### 2026-12-17 实验状态

| 项目 | 当前状态 |
|---|---|
| **项目** | `FINQA-FULL-V1`，官方完整 FinQA train + 新 SFT + GRPO/NGRPO 对照 |
| **当前任务** | **`NGRPO-MECH-02` / `INCONCLUSIVE_WITH_EVIDENCE`**。格式审计与首次 Actor 更新分析已完成，Seed42 正式算法配对仍为 `INCONCLUSIVE`。 |
| 已经完成 | clean Train 6,250；SFT 391 Step，Dev **403/883**；GRPO Seed42 **625/625 Step**、末步 **401/883**；NGRPO Seed42 超时；**Step156 已成功复评 exit0：严格正确 115/883、严格格式 251/883、程序执行正确 626/883**；逐步指标与配置对照已提交（`1540ac3`）。 |
| **执行结果** | 两条运行首批均为 0/40 格式有效。GRPO 第 7 步恢复为 40/40 格式有效，NGRPO 同一步 38/40 达到长度上限。NGRPO 第 156 步 Dev 的 275 条语义正确但格式失败的输出中，274 条缺终止符。 |
| **资源边界** | **只读分析为主，禁止新 SFT/RL/HPO/Seed43/44、禁止延长已耗尽 20h 预算**；如已有证据不足，允许既有合法空闲 NPU 上最多 **256 条 SFT-V1 推理样本，无参数更新**。旧 NGRPO 配对仍 `INCONCLUSIVE`。 |
| 允许启动 NPU | **有限授权**：仅已分配且空闲的服务器，最多 8 NPU / 1 并发训练；SFT 1 次 clean train 遍历 + GRPO/NGRPO seeds42/43/44 各最多 1 次 clean train 遍历；各 Run 先冻结实际步数/生成量/资源预算并通过 Smoke，超范围硬停止；**不需要每个 Gate 重新询问用户** |
| 仍禁止 | 外部付费、抢占他人任务、修改共享权限、派生 Docker 镜像、HPO、额外算法/任务、无限 Epoch、删除旧 Run / 原始官方数据 / Test 泄漏 |
| 当前状态口径 | 首批 NGRPO 的 40 条负 Advantage 可复算。缺第 2 步生成所用权重的独立证据，首次更新与退化的因果关系仍未确认。新增生成和训练均为零。 |
| 证据路径 | [已完成的故障报告](../../artifacts/finqa-full-v1/ngrpo_failure_01_summary.md) · [逐步指标](../../artifacts/finqa-full-v1/ngrpo_failure_01_metrics.json) · [配置对照](../../artifacts/finqa-full-v1/ngrpo_failure_01_config_diff.json) · **[新任务执行页](NGRPO_MECH_02.md)**。旧 DATA-01 的 `BLOCKED` 是历史快照。 |

### 历史队列（冻结）

2026-12-17 执行交接：[机制报告](../../artifacts/finqa-full-v1/ngrpo_mech_02_report.md) · [格式审计](../../artifacts/finqa-full-v1/ngrpo_mech_02_format_audit.json) · [首步更新证据](../../artifacts/finqa-full-v1/ngrpo_mech_02_first_updates.json) · [采样决策](../../artifacts/finqa-full-v1/ngrpo_mech_02_sft_sampling.json)。复算退出 0，12 项 Reward 测试通过。固定首批 rollout 的单步对照已列为待决研究设计，尚未执行。

| 当前完成 → 下一阶段 | 验收与行为 |
|---|---|
| `DATA-AUDIT` → `ENV-PREFLIGHT` | clean train 有真实 Hash/唯一样本数/排除清单；cross-split 泄漏检查、Tokenizer/静态难度、Reward/Verifier 测试可复算。**完成直接转下一项** |
| `ENV-PREFLIGHT` → `SFT` | 原始基础镜像 Image ID/verl/运行时 Patch、合法空闲 NPU、完整预算/版本、FULL-V1 SFT/RL 新启动器已审查并通过最小测试 |
| `SFT` → `RL-SMOKE` | Qwen3-8B Base 形成新 SFT-V1，clean train 实际覆盖一遍或报告完整性限制，checkpoint 可恢复，Dev 883 逐题评测，`p0` 采样与冻结桶（**不是 SFT 前置**） |
| `RL-SMOKE` → `RL-SEED42` | GRPO/NGRPO 各 1 Step 通过、同一 SFT checkpoint，NGRPO `max_reward=4.0`，真实 Reward/Advantage/Actor/保存路径可核查 |
| `RL-SEED42` → **`NGRPO-MECH-02`** | `NGRPO-FAILURE-01` 已完成：Step156 复评成功、逐步指标/配置差异已提交。**下一步仅做原始输出与首次 Actor 更新机制追查；不重新训练，不启动 Seed43/44。** |
| `RL-SEED43-44` → `MECH` | Seeds43/44 成对运行或有可信、可定位的失败及允许范围内 ≤2 重试；不挑选赢家 |
| `MECH` → `COMPLETE` | 分层的 Correctness、Reward、Advantage、真实 Actor 证据（缺实录则 `not_recorded`）、独立 Dev 和成本、负例与适用边界报告；**到此才停止本研究批次** |

**决定下一步的规则**：`NGRPO-MECH-02` 的 A/B 为已有日志与只读分析，Sol **自行执行**；C 仅在必要且有合法空闲资源时执行≤256条 SFT 推理；A/B→C→D 不需要逐项确认。若样本/日志不可用就记录 `UNKNOWN` 并继续 D；没有证据不补造因果。**训练延长或新增实验必须另做科学决策**。详见 [当前专项任务](NGRPO_MECH_02.md)。

## 范围边界与研究记录

- 完整官方 FinQA Train 原始 6,251；有效 clean train 实际数量取决于查重与长度筛选。Dev 883、Test 1,147 不混入训练；Test 最终冻结后才考虑一次性使用。
- 12 月 4/14 日的 160 题训练与 HPO 不用于选新基线超参或判断本批 GRPO/NGRPO 正式优劣，历史数据留 [HISTORY](HISTORY.md)。
- 三任务×两算法×三 Seed 的 18 条目标矩阵仍是远期研究安排；**这次自主包络只含 FinQA 的 6 条 RL Run 和新 SFT**。MATH/代码需另立授权。
- GitHub 已有 Sol 的逐步聚合、配置对照和 Dev 复评结果，但完整原始生成/服务器运行态证据仍留在服务器。新任务仅提交脱敏摘要和引用 Hash；因果链证据不足时须标 `INCONCLUSIVE`，不可据此宣称算法总体优劣。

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

### 2026-12-17 Seed 42 异常诊断交接

- 已核对逐步 Rollout、配置和权重指纹，并以原检查点和相同 Dev 883 协议完成复评。
- [诊断报告](../../artifacts/finqa-full-v1/ngrpo_failure_01_summary.md) · [逐步指标](../../artifacts/finqa-full-v1/ngrpo_failure_01_metrics.json) · [配置对照](../../artifacts/finqa-full-v1/ngrpo_failure_01_config_diff.json)
