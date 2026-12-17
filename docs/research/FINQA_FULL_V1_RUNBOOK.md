# FINQA-FULL-V1：Sol 自主执行手册（2026-12-15）

> **当前生效的唯一执行入口**。上级研究目标：[RESEARCH_MASTER_PLAN](../RESEARCH_MASTER_PLAN.md)；状态/证据：[TASK_BOARD](TASK_BOARD.md)；实验定义：[EXPERIMENT_PROTOCOL](EXPERIMENT_PROTOCOL.md)；环境约束：[IMAGE_BASELINE](../../environment/IMAGE_BASELINE.md)。
>
> **执行授权（用户 2026-12-15 修订）**：用户要求 Sol **无须每完成一步就请求指导，可以在本手册限定的 FinQA 实验范围内连续开展数据修复、程序修改/单测、SFT、GRPO/NGRPO Smoke、受控基线训练、Seed 复验和机制报告**。这取代 2026-12-14 的“只做 DATA-01、自动停下、每阶段再要一次批准”条款。它**不是**购买云算力、占用他人共享卡、调整平台权限、启动新算法/HPO/其他任务或无限运行的授权。

## 0. 执行规则：按状态机自动推进，不逐项停工

```text
DATA-AUDIT + 修复旧审计中未完成项
  ↓ PASS
IMAGE/PATCH + Reward/Verifier + 启动器/Manifest 预检
  ↓ PASS
SFT-V1（一遍清洗后官方 train，含必要 Smoke/Dev 评测）
  ↓ PASS
GRPO/NGRPO 两条 1-Step Smoke（同一 SFT 起点）
  ↓ PASS
GRPO/NGRPO seed 42 正式对照（训练集覆盖目标一遍）
  ↓ PASS
GRPO/NGRPO seed 43/44 配对复验（各覆盖目标一遍）
  ↓ PASS
MECH-FINQA-01 分桶机制/效果/成本报告
  ↓
COMPLETE：提交证据并汇报；绝不自行进入 HPO/数学/代码
```

**每个子阶段通过验收，自动领取下一阶段并继续。** 必须在执行日志保存 Gate 判定、原始证据路径、开始/结束时间、代码和模型/数据/镜像 SHA；可按阶段 Git commit、可以跨会话恢复。**提交、做完一次审计、遇到待办项、发现可修复的错误，均不意味着停止**。

**单一总项目，多个子阶段**；`TASK_BOARD` 的 `CURRENT PHASE` 随进度更新，而不是永远固定 `DATA-01`。

### 自主执行的硬边界与算力包络

- 仅已有**获准使用、空闲、不影响他人任务的** Ascend NPU：并发最多 **8 张**，同一时间仅 **1 个训练 Run**；不新购算力或承担新增外部计费，不操作他人任务，不自动改变账户/节点权限。
- 数据源仅官方 FinQA **train 原始 6,251** 的合格清洗全集；**SFT 最多完整遍历 1 次**；**GRPO/NGRPO 各 Seed 最多覆盖训练集合 1 次**；Seed **42、43、44**，总共最多 **6 条正式 RL Run**（每算法 3 条），以及对应最小 Smoke。**不得重复跑赢家、不自动加 Epoch/Seed、不得启动 HPO**。
- 每条 Run 启动前，先依据实际吞吐 Smoke/数据大小/配置估计 `steps, rollouts, generated_tokens, NPU-device-hours, free disk`，冻结且写入预算 Manifest；**不得采用“固定 100 Step = 全量”的假设**。有限一遍训练已经是成本上限，不准不受控循环。
- 训练运行必须有退出/恢复/断点/限步与磁盘保护。没有空闲授权资源、平台不允许本范围内消耗既有资源、预算明显超出本机已分配额度、无法确保不会挤占他人运行，属于 **HARD_BLOCK**，不可绕过。若只有估算不确定，先做 Smoke 实测后再估算，不因“还需要审计”直接停工。
- 原始官方数据、模型权重和旧 Run **只读保留**。清洗集、新脚本、日志、checkpoint 使用**独立新目录/Run ID**；不上传数据/模型/完整 Rollout/机密、内网拓扑到 GitHub。
- **镜像只能使用核验过的原始 OpenPangu 基础镜像 + 容器内部可回滚 Patch**；不能自行 `docker build` 派生镜像，不改变算法/Reward 定义以“让训练跑通”。

## 1. 先利用已经完成的 DATA 审计，不从头重跑

最新 Sol 证据位于：

- [data_audit.json](../../artifacts/finqa-full-v1/data_audit.json)；
- [validation_report.md](../../artifacts/finqa-full-v1/validation_report.md)；
- [source_validation.json](../../artifacts/finqa-full-v1/source_validation.json)。

已报告：FinQA 官方 commit `0f16e2867befa6840783e58be38c9efb9229d742`；原始 train/dev/test **6251/883/1147**；**8281 条程序验证失败 0**；RL 与 SFT Parquet 均已生成；唯一题 ID 检查通过；**1 条 Train–Dev 完整规范化 Prompt 重复**；**25 对仅题面相同的跨 split 情况**。本轮首先**核实与复用**以上证据，不能将新 Git 提交当作独立验证或重复消耗时间。

### DATA-01 的剩余工作（依次执行，能修就修）

1. **修复完整 Prompt 泄漏**：在新版本 clean train 输出中，按与训练一致的 Prompt 规范化方式，删除所有与 Dev/Test 完整 Prompt 完全相同的 train 行；保留官方原始 JSON 不变、Dev/Test 不变。记录被排除的 `sample_id`、原因、过滤代码与新文件 SHA；若只存在报告的 1 条重叠，则预期 clean train **6,250**，实际不符要输出差异但继续调查。绝不能把 dev/test 并入 train。
2. **对 25 条题面重合做记录，不机械删除**：相同问题文字可以来自不同财报，不等于上下文/答案泄漏；核对来源报告、上下文与答案，如属于完整或语义上同一测试内容才去掉 train 对应行并记录。**一条可解释的重复数据不是“等待人决策”的理由**；保守排除 Train 行、保护 Dev/Test 即可。
3. **Tokenizer 长度检查**：使用**实际 Qwen3-8B 训练 tokenizer / chat template** 对清洗后 train 与 Dev 全部测长并记录 P50/P95/P99/max、超过实际 `max_prompt_length`、输入/目标完整长度及过滤理由。旧 6,250 题长度审计 max=2,521 只是历史信息，不能冒充当前通过。若有少量超长，按预先固定的训练长度约束**仅排除不合格 Train 样本**并报告，禁止默默截断后损坏正确性；超过 1% 或导致明显桶偏差则 HARD_BLOCK。
4. **难度拆成两阶段**：SFT 之前只需要统计可确定的原始程序步数、操作类型、上下文长度等静态难度/覆盖；**SFT 成功之后**才用新 SFT-V1 做 `p0` 采样并冻结经验难度桶。禁止要求“先有 SFT p0 才能启动 SFT”形成循环依赖。
5. **Reward/Verifier 验收**：复用已有 FinQA 程序/答案/证据验证器，对正确/错误/无效格式、不能执行、边界值、NGRPO `max_reward=4.0` 加黄金测试；缺测试则新增测试并运行。Reward 实际定义为 `finqa_execution_answer_evidence_v2`、范围 `[-4,4]`，不能通过改 Reward 规则绕过错误；如实际实现不一致，先修复版本/契约并回归。
6. **产物签字**：更新 `data_audit.json` 的 `clean_rows`、清洗 SHA、原始/唯一行数、排除列表（脱敏 ID）、Token 长度和静态难度计数；保留原始行数；记录命令/退出码。允许 `PASS_WITH_DOCUMENTED_EXCLUSIONS`，前提是排除规则预注册、无训练/Dev/Test 泄漏且清洗代码可复现。

以上通过后**立即继续**环境/启动器工作，不做“审计完成—等待用户下一条消息”。如果发现工具缺依赖，可在**隔离工作目录/虚拟环境**装已有许可依赖和补测试，不改变宿主共享 Python。缺失本地资产先查既有挂载、官方源副本与备份；不得编造 Hash 或绕过验证。

## 2. 环境与 FULL-V1 启动器：可修复工程问题由 Sol 自主完成

1. 检查本地 Git 状态、工作分支、当前运行的任务与镜像；**先保护本机未提交修改**，不得 `git reset --hard`、强制 pull 或删除历史输出。若当前在旧 HEAD，安全合并本分支最新文档，不覆盖工作树；可开子分支做代码，保持可追溯提交。
2. 查 [IMAGE_BASELINE.md](../../environment/IMAGE_BASELINE.md)，核对基础归档 SHA、当前容器真实 Image ID/verl SHA、torch/torch_npu/vllm-ascend/CANN 版本；使用预检脚本和只读命令获得真实值。缺运行时 Patch 则在容器内部实现或调用已有 **check→backup→apply→check→restore 测试**；可做兼容性代码修复，但不能改变研究中的算法/Reward 本义。无可用原始基础镜像或 Patch 无法安全恢复属于 HARD_BLOCK。
3. 检查 `tools/finqa/run_finqa_sft.sh`、`run_finqa_grpo.sh` 和 `launch_finqa_*.sh` 的真实 CLI/配置；现有 SFT 默认 50 Step、RL 固定 `lr=5e-7`、`rollout.n=4`、`save_freq=-1/test_freq=-1`，**不是 FULL-V1 的最终实验入口**。Sol **允许在独立新版入口与测试中做必要修复**：可配置数据版本/实际训练预算/镜像/Seed/Checkpoint 保存、完整 Manifest、独立评测脚本。不能以旧脚本默认值冒充已冻结配置；不得把必要修复推给用户。
4. 基于清洗后的真实行数、loader/shuffle/drop_last 和**实际有效 Prompt Batch**计算 SFT/RL 一遍覆盖对应的 Steps/Update 数；记录每个被采样的实际 `sample_id`、重复和未覆盖计数。**一个 epoch 的语义以真实数据加载实现为准**，不能按公式猜测已遍历全量。若旧 loader 不能覆盖尾批，修复或记录不足并保证经批准的覆盖目标。
5. 冻结一套**中性且可以执行**的默认超参，独立写 `finqa_full_v1_config` / resolved Hydra 配置和版本 SHA；可从仓库既有稳定参数（例如 RL `lr=5e-7, n=4`）作**工程起始配置**，明确它不是历史 HPO“赢家”。所有算法差异仅允许 GRPO/NGRPO 实现必要字段（NGRPO `max_reward=4.0, add_max_reward_num=1`），其它配置同条件配对。
6. 增加独立固定 Dev **883** 的逐题评测和 Checkpoint 保存/恢复测试；Test **1147** 只保留最终冻结后一次性使用。此前 Dev 883 曾被查看，旧 670/213 不再自称未见集。
7. 先跑离线黄金测试，再 1-Step Smoke；Smoke 允许用于检验初始预估与日志/Checkpoint 健康。小型可修复 OOM/依赖/日志故障：修改显存/微批次、数据路径或参数传递后重测，**保持实际有效实验配置可比**，不偷偷只对某算法改学习率或 Reward。自动重试同一失败任务**最多 2 次**，保存每次失败日志；不无限重跑。

**确认无外部付费/共享资源冲突，且上述检查通过后进入下一阶段，不要求新的聊天指令。**

## 3. SFT-V1：新建全量训练起点

- 从核验过的 **Qwen3-8B Base**，用清洗后的官方完整 train 建立**全新** `FINQA-SFT-V1`，不继承 12/04、12/14 的旧 SFT。训练最长**有效训练集一次完整遍历**。真实采样顺序与覆盖、Prompt/Label/EOS、权重/Tokenizer Hash 均写入 Run Manifest。
- 先完成最小 SFT Smoke + 可靠 checkpoint 保存/恢复，再运行已冻结一遍的正式 SFT。若预算/磁盘不可承受，先保全 Smoke 证据，按 HARD_BLOCK 结束，不可暗中减为旧 50 Step 宣称全量。
- 对 Base 和 SFT-V1 固定解码在官方 Dev **883** 上评测，保存**逐题预测**、程序/答案/证据正确性、解析失败、评测参数与退出码；Test 不用于模型选择。
- SFT-V1 后抽样校准 `p0`（记录每题与采样数和上下文/解码），冻结实验难度桶；不要求在 SFT 前先得 `p0`。这些采样属于测量，不用于回写 SFT 权重。
- SFT-V1 的 checkpoint Hash、数据 SHA、环境与 Patch、完成状态可追溯后，**继续 GRPO/NGRPO**，不等用户再批准。

## 2026-12-17 运行中异常优先规则（覆盖正常自动前进）

**2026-12-17 最新事实**：SFT 新基线 Dev **403/883**；GRPO Seed42 已完成 625 Step、末步 **401/883**；NGRPO Seed42 超时，**Step156 已重新评测 exit0，严格正确 115/883、格式有效 251/883**；逐步日志和运行配置已复核。证据见 [已完成的 NGRPO-FAILURE-01 报告](../../artifacts/finqa-full-v1/ngrpo_failure_01_summary.md)。

**当前 Sol 直接执行 [NGRPO-MECH-02](NGRPO_MECH_02.md)**：前置故障审计已完成，**不得重新做 Step156 Dev 评测或复跑已提交的聚合统计**。新任务 A 原始输出与 parser 差异 → B 最初 Actor 更新证据链 → C 必要时≤64×4条 SFT 固定训练侧 Prompt 的**只推理**对照 → D 机制报告。可修复的日志和解析问题自主解决，缺失记录标 `UNKNOWN` 后继续，不用等下一条聊天指令。**禁止新增 SFT/RL、延长旧训练、启动 Seed43/44/HPO 或修改科学评价规则。**

原本的 `RL-SEED42 → RL-SEED43-44` 自动前进**暂时受控冻结**：只有 NGRPO 通过独立评测、配置一致性与预算门禁，且可在**不追加已经耗尽的运行时上限**的条件下恢复并完成原 Seed42，才恢复正常前进。否则记录 `INCONCLUSIVE/FAILED`、完成 `MECH-FINQA-01` 的已有数据分析部分；**不得用 GRPO 单边完成判定 GRPO 优于 NGRPO**。

## 4. GRPO / NGRPO 全量对照：同起点、自动推进

1. **各 1-Step Smoke**：GRPO、NGRPO 均从**同一** `FINQA-SFT-V1` 初始权重加载；确认 Rollout UID、Reward、真实记录的 Advantage、Actor Update、日志/Checkpoint 与退出码。NGRPO 上界必须为 `4.0`。Smoke 不计算为独立正式 Run。
2. **Seed42 正式对照**：各算法从 SFT-V1 重新初始化；保持相同清洗数据版本、Prompt、Reward、Verifier、解码、学习率、`rollout.n`、有效批次、预计 Update 数和训练数据覆盖目标。每个算法对**清洗后 train 一遍**为最长预算。每条 Run 配置、Seed、样本顺序、真实生成 Token、NPU 时长、保存 Checkpoint 与独立 Dev 一致。
3. **Seed43/44 配对**：Seed42 的训练和独立评测均达到既定验收标准后，**自动**补运行 Seed43、44 的 GRPO/NGRPO 各一条，预算和限制同 Seed42；不能只重跑上一轮得分不佳的一边。如果已有一条失败，按受控失败策略处理并列报，不能偷换参数后称同配置。
4. **评测时点**：按实际训练**覆盖进度**保存早/中/末检查点（可用约 25/50/75/100% 的覆盖位置，使用真实唯一题数核验）；所有算法使用同一 Dev 883、相同确定性评测设置，不看 Test。比较质量时同时列出等更新与实际生成 Token/NPU 代价。生成 Token 不一致要报明，不能把等 Step 当等成本。
5. 报告**每条** Run 的 GRPO/NGRPO、seed、有效行数、模型/镜像/补丁 SHA、实际训练顺序/覆盖、Reward/Advantage、Actor 指标的真实可用性、Checkpoint、训练/评测退出码和失败状态；缺失标 `not_recorded`。不得伪造真实逐难度梯度贡献。

## 5. MECH-FINQA-01：自动整理研究报告并停止本批

在六条 RL Run 完成或明确记录无法修复的失败后，生成至少一份报告：

- 每个冻结难度桶的全错/全对/混合 Group、Reward 可区分率、非零 Advantage 组覆盖与来源；
- Actor 实际 Update（Grad/Ratio/Policy Clip/KL/Mask，缺真实记录则 `not_recorded`），以及 Dev 质量变化和 Token/NPU 成本；
- GRPO vs NGRPO 的 **Seed 配对差异、反例和失败**。重点解释非零 Advantage 增加能否转换成独立质量，而不是筛单次最高成绩；
- 重复样本/未知证据/环境与预算差异作为局限，不能冒充确定因果结论。

只允许自动执行本节数据/报告/证据归档，**完成此研究批次后停止**；不得自动运行 HPO、改 Reward/算法定义、上数学/代码，或额外增加 Epoch/Seed。

## 6. 状态决策（避免“需要审计”成为通用停工理由）

| 情况 | Sol 下一动作 |
|---|---|
| 有待验证的数据/代码项、缺黄金测试或静态难度统计 | **CONTINUE**：在当前阶段自己检查、补实现、跑测试；修复后更新工件 |
| 1 条完整 Prompt 泄漏 | **AUTO_FIX**：只从新 clean train 删冲突行、输出 ID/Hash；复验无污染 |
| 题面相同但财报上下文不同 | **DOCUMENT**：核查源报告与答案，能证实独立则保留；不能证实则从 train 保守排除并报告 |
| Prompt 太长或局部程序/格式异常 | **AUTO_FIX within rules**：小于等于 1% 的训练侧超长可按固定规则过滤并记录分布；影响明显则 HARD_BLOCK |
| 版本/启动参数有旧默认、Manifest 缺字段 | **AUTO_FIX**：增加新入口、可复现配置与测试，保持历史旧脚本及结果；不要只写“后续修复” |
| transient OOM/依赖、可恢复脚本错误 | **RETRY ≤2**：不改变科学配方，保存失败证据并重新验证 |
| 当前阶段证据通过 | **AUTO_ADVANCE**：写 Gate PASS/真实文件后立即进入下一阶段 |
| 无官方数据/基础镜像、无法恢复的 Patch/Reward 语义冲突、train/dev/test 泄漏无法安全消除、无合法空闲资源、超出已分配算力额度、未知敏感数据权限、重复修复仍失败 | **HARD_BLOCK**：保存现场与失败证据；**不得猜测、购买资源、覆盖原数据或继续训练** |
| 部分后续 Run 失败但已完成 Run 仍有效 | **CONTINUE_ANALYSIS**：保留失败并完成可以完成的机制报告；标 `INCONCLUSIVE`，不无限重跑 |
| NGRPO Seed42 故障审计已完成但机制未确定 | **CONTINUE_ANALYSIS**：执行 [NGRPO-MECH-02](NGRPO_MECH_02.md) 的 A→B→（必要时 C）→D；不重复 Step156 Dev 复评、不重训、不启动 Seed43/44；完成脱敏机制报告后标 `COMPLETE_WITH_EVIDENCE` 或 `INCONCLUSIVE_WITH_EVIDENCE` |

Sol 不得写“需要审计，因此停止”这种没有**具体失败条件、命令、退出码及尝试过的解决动作**的交接。**审计本来就是 Sol 的执行步骤**。

## 7. 每次阶段提交的证据格式

```text
Project: FINQA-FULL-V1
Phase: DATA-AUDIT | ENV-PREFLIGHT | SFT | RL-SMOKE | RL-SEED42 | RL-SEED43-44 | MECH
Decision: CONTINUE | AUTO_FIX | AUTO_ADVANCE | HARD_BLOCK | COMPLETE
Git branch + HEAD + dirty workspace / action taken to preserve files:
Exact command + exit_code + check/report SHA:
Input raw_rows/clean_rows/unique_train_ids/excluded IDs and reasons:
Official source revision + model/SFT/data/reward/verifier/image/patch hashes:
Frozen effective batch / epochs / update steps / generated token estimate / actual NPU cost:
Current Run ID / checkpoint / independent Dev evidence:
Failure classification and up to 2 attempts (if any):
Artifact paths (sanitized summary in Git; raw protected):
Next phase to execute automatically (except HARD_BLOCK / COMPLETE):
```

**运行成功才登记实际成功，文档 PASS 不等于新服务器 NPU 训练 PASS。不要覆盖服务器上已有结果、当前脏工作树或历史证据。**
