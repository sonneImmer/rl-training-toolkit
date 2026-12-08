# 正式实验协议：任务 × 数据集 × 难度 × SFT/RL × Seed

> v1.0 · 2026-12-03 · `SPECIFIED`；这是**预注册协议草案**，不是已通过环境预检的资源预算，也不是已完成的实验。总入口：[研究总控](../RESEARCH_MASTER_PLAN.md)，执行状态：[TASK_BOARD](TASK_BOARD.md)。正式训练前 Agent 必须冻结本协议修订和源数据版本。

## 1. 任务矩阵（分别训练、分别评测，不跨任务平均 Accuracy）

| 主任务 | 首选数据 | 第一个可运行范围 | 主评测和必须的附加评测 | 特别风险 |
|---|---|---|---|---|
| **数学推理** | GSM8K 冒烟 → MATH 主实验 | 答案核验/题型与难度分层、同一任务 Base/SFT/GRPO/NGRPO | answer/equivalence accuracy、难度与主题分桶、解析错误、长度、Pass@k（注明采样协议） | MATH 的 LaTeX/符号等价误判；MATH-500 与训练样本可能重合，必须检查去重 |
| **金融数值推理** | **FinQA** | 数值/程序/证据 Verifier，Base/SFT/GRPO/NGRPO | 答案正确率、程序可执行/一致率、证据覆盖/一致性、错误类型 | Reward/正确性混淆、Qwen3 输出格式异常、历史 Parquet 不在 Git |
| **代码生成** | **MBPP** 安全链路优先，**APPS** 作为更复杂任务 | 独立安全单测 Verifier、同任务 Base/SFT/GRPO/NGRPO、难度/测试覆盖分层 | 隔离沙箱测试通过率、功能正确率、编译/运行/超时率、独立 Pass@1/Pass@k（固定采样协议） | 生成代码可执行不可信内容；未通过沙箱硬门禁前禁止运行，测试泄漏和不完整测试不得忽略 |

**2026-12-08 调整：** 优先三任务为金融数值推理、数学推理、**代码生成**。此前已投入的 **UCI Taiwanese Bankruptcy / UCI Credit Default 风险识别**列为扩展研究，保留数据泄漏审查、F2/PR-AUC 与传统分类模型基线；没有删掉历史成果。代码任务的 `CODE-SANDBOX-01`（隔离、禁网、限制 CPU/内存/时间、禁止敏感挂载、恶意测试）是运行模型生成代码、计算执行型 Reward 和启动相关 RL 的硬前置；安全验收未通过则 `BLOCKED`。TAT-QA/ConvFinQA 仍为金融任务可扩展的数据集，不作为首批强制运行。

历史参考：[BENCHMARK_RL_AGENT_EXECUTION_PLAN.md](../BENCHMARK_RL_AGENT_EXECUTION_PLAN.md)、[DATASET_AUDIT.md](../DATASET_AUDIT.md)。不直接把旧 AMLSim 接近 100% 的同规则合成案例当主任务；不把 UCI Credit Default 与 Taiwanese Bankruptcy 写成同一数据集。

## 2. 正式实验的五种不同运行类型

| 类型 | 目标 | 最小证据 | 不能声称 |
|---|---|---|---|
| `SMOKE` | 1-step / 极小数据，验证 NPU/Verifier/Reward/日志/Checkpoint 闭环 | Exit Code、真实文件与 SHA、patch check/restore、1 个独立评测样例 | 学习有效或算法占优 |
| `PILOT` | 单 seed 有完整更新的探索运行，估计吞吐、有效组、质量曲线和资源预算 | 带版本 manifest、固定 dev、按步采样/独立评测、失败原因 | 可泛化的统计结论 |
| `CONFIRMATORY` | 固定配置的多 seed 受控对照 | 预注册指标、seed 清单、匹配起点、稳定性及差异分布 | 单次 run 算多个独立复现 |
| `ABLATION` | 只改变一种机制/难度配比/Reward/算法分量 | 配置 diff、同预算/多 seed、预期结果和反例 | 观察相关性即证明因果机制 |
| `HOLDOUT` | dev 选参冻结后，最终 test 只评一次 | 解码/阈值冻结、无泄漏、全量测试输出和误差界 | 反复查看 test 优化 prompt/模型 |

## 3. 实验冻结与分层：难度不是一个随意标签

1. **数据合法性与泄漏**：官方下载、版本/许可、`split_sha256`、Prompt 与标签映射、规范去重指纹、语义重复审查；同一来源 train/dev/test 隔离；`MATH-500` 单独检查与 `MATH` 的题目交叉重合；禁止把测试答案用于模型生成、Reward 训练或阈值调参。
2. **任务自有 Base/SFT**：三个主任务各有可追溯的 Base 评测和**独立训练的 SFT checkpoint**。同一任务 GRPO/NGRPO 从同一个 SFT Hash 启动。其他任务的 SFT 不得默认成为该任务的受控起点，除非显式另立跨任务迁移实验。
3. **双难度轴**：
   - `dataset_difficulty`：数据集给定的等级/子领域/推理操作数，来源、版本、标签覆盖单独报告。
   - `sft_empirical_success`：冻结任务 SFT 在一个**专门的、与最终独立评测分离**的校准池上，对每题多次采样得到 `p0(q)=correct/n`；默认先试 `n=16`，如资源允许改为 32 并记录置信区间/不确定范围与解码、模型 Hash、Verifier 版本。
4. **难度泄漏保护**：如果冻结 SFT 曾在相同训练题/目标上 SFT，`p0` 会受到训练记忆影响，不能称为新题绝对难度。用于训练集难度采样时应标注 `in_sample_success`，更严格的研究可使用外部/交叉拟合的 OOF 校准模型。用于独立效果分析时，只能根据**预先冻结、无保留测试答案参与**的可复验规则分层，报告相应样本限制。
5. **五个初版经验桶（仅研究假设，非领域公理）**：`[0,.10) / [.10,.30) / [.30,.70] / (.70,.90] / (.90,1]`；明确处理边界与小采样的区间不确定性，另保留 `unknown`。分类任务不能只用答对率代表难度，还必须按正负标签、业务类别和置信/边界区域分层，且要警惕阈值/少数类不平衡。数据集之间不强行认为“GSM8K 的 hard = FinQA 的 hard”。
6. **训练过程中不可重新划分主难度标签**：只允许跟踪 `p_t(q)` 作为随 Checkpoint 变化的动态成功率曲线，但正式分桶使用冻结 `p0`/dataset 标签，否则观察到的组分变化可能来自改变分桶本身。
7. **原有实现边界**：`src/rl_diagnostics/analyzers/difficulty_analyzer.py` 已能读取原始/外部难度并生成离线报告；**尚未**形成基于冻结 SFT `p0` 的自动校准链路，分桶统计的不可分析 Group 分母还需 A0/A2 验收。标注 `not_recorded` 而非自动推断。

## 4. 对照矩阵与资源预算

**预定正式主对照（调整后）**：金融 FinQA、数学 MATH、代码 MBPP/APPS 的 3 个主任务 × `GRPO` / 本仓库虚拟最大 Reward `NGRPO` × 3 个种子（建议 42/43/44）= **目标 18 次正式 RL Run**，**不包含**各任务的 Base/SFT、Pilot、HPO Trial、独立评测与消融；这是规划矩阵，当前没有宣称已经完成。风险识别移入扩展实验。

这 18 次是**规划目标，不是获批的 NPU 配额**。先完成 FinQA/MATH 的可信链路，再使代码沙箱与测试 Verifier 通过安全验收；若代码任务测试不完整、执行成本过高或出现明显不可学的 Reward 分布，应如实记录 `negative / infeasible`，不机械耗用三 Seed。UCI 分类实验按独立扩展研究处理。

每个任务分步：
- **Baseline**：相同模型/Tokenizer/Prompt/解码下 Base vs 任务 SFT 独立 dev；可加入等 Token/时间预算的 continued SFT 以区分“更多训练”与 RL 收益。
- **Pilot**：每个任务先 `GRPO(seed=42)` 与 `NGRPO(seed=42)`，建议 `rollout.n=4`，实际配置以成功预检为准；比较 Reward/Verifier 健康、输出有效性与初步 dev 变化，且必须有可恢复 checkpoint。
- **正式**：预注册共同批量/有效 Token/rollout 长度/温度/LR/KL/Prompt/Reward 及验证口径。按同任务 SFT hash 启动，固定种子集合、采样配置与相同评测/Checkpoint 时间点。算法固有的额外计算（如 PPO 的 Critic）单独记录。
- **预算双口径**：①相同更新数/生成候选数比较采样与信号；②相同实际生成 Token 或 NPU 占用时长比较端到端效率。NGRPO/DAPO 可能改变保留样本数量，要同时报告发起与实际消耗的生成 Token，不能只以 Step 相同说“完全公平”。
- **训练长度与基线**：`SFT Step 50` 是 RL 初始化模型的 Checkpoint，不是 GRPO/NGRPO 的训练长度。既有 `16 Step` 为短程对照；2026-12-07 的 GRPO `100 Step` 任务最后记录到 `41/100`，尚未在任务看板证明训练结束。`5/50/100/150 Step` 不构成通用“长程”界限；应按真实生成 Token、唯一 Prompt 覆盖/重复、训练损失/Reward、独立 Dev 与稳定性变化、成本、Checkpoint 恢复判定是否有足够研究长度。保存多个 Checkpoint 的独立评测。
- **确认性统计**：预注册主指标、比较的 seed 配对方式、效果定义；汇总每任务分 seed Δ、均值/分布/不确定区间、失败运行。三个 Seed 是起步的重复，不保证任何效果达到统计显著；避免从其中一条最好曲线挑结论。
- **PPO/GAE**：待 Critic 路径与资源门禁通过后增加单独对照，不包含初始 18 次。不要按 GRPO 的混合组率直接评判 PPO 是否“零梯度”。

## 4.1 RES-05～07：超参搜索、稳定性、参数迁移与 Recipe 协议（2026-12-04 补充）

以下均为**待执行的研究任务**，不得将 FinQA 的 16-Step GRPO/NGRPO 配对结果冒充超参搜索或长程收敛结论。对应唯一工单见 [任务看板](TASK_BOARD.md)：`HPO-01`、`HPO-02`、`TRANSFER-01`、`RECIPE-01`。

**HPO-01 与 RES-03 基线并行：搜索协议先于搜索结果。**
- 固定任务/数据版本、任务专属 SFT 起点、Reward/Verifier/Prompt/解码与主 dev 指标；为学习率、Rollout Group Size、Batch、KL、序列长度/难度采样定义**有界、分阶段、带假设的搜索空间**，不在第一轮盲目全组合网格。
- GRPO/NGRPO 搜索次数、累计生成 Token 或总 NPU-hour 采用共同可核对预算；同时报告实际用掉的 Token、重试/过滤/Actor 额外开销；**算法原生超参不必强行同值**，但比较其调参机会/预算必须公平。
- **前置条件仅为**：可信的冻结 SFT 起点、已经通过短程 RL 预检、可用的独立 Dev/确认评测规则和数据版本；**无需先完成 100-Step 或其他固定长程基准**。可与 `FINQA-BASELINE-100` 并行编写不耗 NPU 的搜索协议。
- 在查看候选结果前冻结搜索策略、Seed/采样预算、early-stop/失败规则及候选选择标准；选择数据/Seed 与后续确认性数据/Seed 分离，test 仅在最终冻结后评测。拒绝无限轮看同一 Dev 调参却宣称独立。
- 输出版本化 `hpo_protocol.yaml` 与受控 trial manifests，含 trial ID、配置差异、每轮失败及实际预算；**完成协议**不能标称找到了较优参数。


**HPO-TRIAL-01：真正执行短程候选配置实验（新增，HPO-01 与 HPO-02 之间）。**
- 同一个任务/算法内所有 Trial 从**相同 SFT Checkpoint** 重新初始化；固定数据版本、Prompt、Verifier、Reward、模型、环境、解码和独立 Dev 协议。不能直接在 `FINQA-BASELINE-100` 中途热改 LR，再声称和前半程构成可比实验。
- 先在相同 Group Size 下单变量比较学习率（例如基准 `η0` 的 `0.5×/1×/2×`），再在冻结 LR 下比较不同 `rollout.n`（例如 `4/8`）。具体数值只是搜索空间示例；执行前需检查实现支持与资源许可。
- **双预算公平性**：候选先用相同 Update 计数观察机制；Group Size 改变会改变采样 Token 数，因此另以相同实际生成 Token 或同 NPU 计算预算比较质量/效率，完整记录超时、失败和重试。允许有预算的短程淘汰，但不把早期峰值当“最佳超参”。
- 预先指定每个 Trial 的 Checkpoint/独立 Dev、冻结难度桶与可检验的指标链：Reward 区分→真实 Advantage→Actor Grad/Ratio/Clip（如有实录）→质量变化；所有未采集的数据保持 `not_recorded`。输出机器可复核的 `trial_registry`、每 Trial 配置 Diff/代码与数据 SHA/Exit Code、Dev、Token 与 NPU-hour、失败 Trial、候选选择理由。
- **DoD**：至少能比较同预算下若干真实候选并核对全部来源；完成此项只代表探索结果，**不能**直接宣称稳定最优或因果机制。资源/安全授权不足时标 `BLOCKED`，不启动训练。

**HPO-02：稳健性不是拿到最高分的那个点。**
- **以 HPO-TRIAL-01 有真实证据的少数候选为输入**，用未参与 HPO 选择的 Seed/确认集及**较长预算**验证候选，围绕关键参数做邻域扰动；报告性能均值/分 Seed 波动、置信/不确定区间、难度分桶效果、KL/Ratio/Clip/Grad 健康、Token/NPU-hour 与失败率。
- 识别可接受的**稳定参数区间**，不只记录单点 `argmax(dev_score)`；3 个 Seed 是有限重复，不保证显著性。对未覆盖的区间显式标 `not_tested`，不外推。
- 与固定默认配置、算法内公平搜索结果和必要的 continued SFT 参照对照；提出机制因果判断时另立单变量 `ABLATION`，不能把 HPO 筛出的相关性说成因果结论。

**TRANSFER-01：同任务新数据集的参数迁移。**
- 将在来源数据集完成 HPO-02 并冻结的 Recipe，**仅移植配置/策略**到同任务类型的新数据集；新数据应独立建任务专属 SFT/Verifier/Reward、标注难度、控制模型/预算和解码；不直接使用来源数据集的 SFT checkpoint 来伪装同起点。
- 在目标数据上同时评估：`source_recipe`、`default_recipe`、`target_tuned_recipe`（目标数据相同 HPO 预算），按事先约定的确认/最终保留集比较，记录参数迁移差异、任务内质量、分层效果、成本及失败。
- 至少一组同类数据集的成功或失败迁移案例才能讨论“任务级参数”；不同任务的任务分数不能直接平均。若缺第二个数据集，诚实标 `generalization_unverified`。

**RECIPE-01：实验记录 → 可复用证据库。**
- 每次真实 Trial/Run 不可变保存 `task/dataset/split_sha/model/SFT_hash/algorithm_impl/reward/verifier/seed/hyperparameters/budget`、难度画像、组信号/Actor 证据、独立评测、成本、失败/缺失与各 Artifact SHA。
- 区分 `exploratory`、`tested_condition`、`transfer_validated`、`inconclusive`；即使暂时只有 FinQA 单数据集证据也可生成 **探索性 Recipe**，但不能升级为跨任务/数据集最优规则。
- 完整字段/拒绝逻辑与 Skill 输出由 [SKILL_EVIDENCE_SPEC.md](SKILL_EVIDENCE_SPEC.md) 统一规定，避免建立另一套不一致的数据契约；自动化仅生成有证据的候选干预和下一项可证伪实验，不直接替用户选择或执行昂贵训练。

**一致性验收**：每次超参实验必须明确 `search/confirm/holdout` 数据与 Seed 的身份、检查点选择规则、改变了什么变量、预算消耗及硬件/软件版本；缺分子分母/模型 Hash/实验来源的字段用 `not_recorded` 或 `inconclusive`，不能补零或编造；失败 Trial 必须入账，禁止“只留赢家”。

## 5. 五类必须观察的参数、来源、界限

| 类别 | 关键指标 | 需要回答的实验问题 | 可得性规则 |
|---|---|---|---|
| 数据与难度 | 初始 `p0`/区间、标签来源、各桶样本数、全对/全错/未验证 Group 率 | 训练信号随难度如何变化？ | 没有 SFT 独立采样时 `p0=not_recorded`；不能按 Reward 猜正确 |
| Reward/学习信号 | Reward mean/std/range、Reward 可区分率、正确性混合率、有效组、实录非零 Advantage 组率、Verifier 覆盖、分量 | 训练是否有可靠信号？ | 分子/分母/UID 和缺失状态；参考 `tests/fixtures/group_metrics_acceptance_v1.json` |
| 梯度与更新 | `actor/grad_norm`、裁剪前/后范围、PG Loss、`actor/pg_clipfrac`、KL、Entropy、Ratio 分布、正/负 Advantage、有效 Mask、Update ID | 学习信号是否进入实际更新？ | 没有 B2 埋点不得把 Advantage 当“实际梯度”，不把全局 Grad Norm 归因给难度桶 |
| 输出与独立效果 | 响应长度、`response_length/clip_ratio`、解析/执行错误、任务独立 dev 指标、每桶指标的变化 | 提升是否真实？ | 训练 Reward 不能代替独立评测；分类任务必须看少数类与阈值 |
| 成本与效率 | rollout/Reward/Actor/Critic/通信时间、Token/s、峰值 HBM、NPU-hours、Trace 关联率 | 收益与额外资源消耗比如何？ | 无真实资源/时间来源不可造“每小时质量增益” |

**防误读**：`response_length/clip_ratio` 是响应截断；`actor/pg_clipfrac` 才是 PPO 类策略裁剪；`effective_group_ratio` 是旧 Pair 阈值分类，与新 `reward_informative_rate` 定义不同；SFT CE-Loss 与 RL Policy-Loss 的梯度范数绝对值不能直接作有意义的算法比较；Grad Norm 异常≠必然 Reward Hacking。

**稀疏梯度诊断**：在固定 checkpoint 选代表性难度桶，额外构造相同 Batch/Mask/归一化的**离线/短程反向探针**，对比方向余弦、裁剪饱和等；这不能替代实际训练轨迹。逐桶实际梯度贡献除非有可信 Actor 侧埋点，不得从序列级 Advantage 反推。

## 6. 评测/证据归档与数据安全

每 Run 强制产出（真实路径由 Agent 决定但在 manifest 注册）：

```text
<private_run_root>/<run_id>/
  run_manifest.json                # git SHA, image Digest, model/SFT hash, versions
  dataset_manifest.json            # train/dev/test splits, hashes, duplicate audit
  verification_contract.json       # verifier, reward, thresholds, status
  train.log                        # actual stdout/stderr & exit status
  rollouts/                        # sampled prompt/group/response evidence, protected
  checkpoints/                     # model/trainer state, protected, recoverable
  evaluations/                     # dev checkpoints; frozen final holdout only once
  diagnostics/                     # per bucket signal, Actor evidence if recorded
  timing/                          # tokens, worker, phase, NPU memory, time provenance
  evidence_manifest.json           # artifact hashes, coverage and missing reasons
  acceptance_report.json           # expected vs actual, tested level, failure
```

成功 Run 必须验证 Step/Group UID 和数据来源、检查期望/实际数、训练结束的 Exit Code、能从指定 checkpoint 复评至少一个固定样例、按 SHA 检查关键文件、**实际恢复一次非模型 evidence bundle**。`tools/experiment_bundle.py` 不包含完整 checkpoint/权重，必须另外异机加密备份并抽查恢复。禁止 Git 上传内部金融原文、账号、密钥、模型权重、完整 Rollout 或受限数据。

**实验停止条件**：数据泄漏；Reward/Verifier 逻辑错误；Group 身份不可靠却算“高可信率”；NGRPO 最高 Reward 与配置不一致；持续 OOM/非法 NPU 映射；无法保存/恢复关键 checkpoint；数据安全或沙箱隔离违规。按 `BLOCKED/FAILED/INCONCLUSIVE` 归档而非直接延长训练。

## 7. 任务/实验的单次交付格式

```yaml
task_id: RES-03
experiment_id: <unique-run-id>
task_type: financial_numeric_reasoning
dataset_name: FinQA
dataset_version: <actual_SHA>
sft_checkpoint_sha: <actual_SHA>
algorithm: grpo
seed: 42
run_kind: PILOT
hypothesis_id: H1
status: BLOCKED
reason: "new server training not authorized or assets missing"
evidence_manifest: null
verified_layer: SPECIFIED
independent_eval: null
next_action: "complete R0/R1/R2 and task-specific SFT"
```

上方为**格式示例**，`status: BLOCKED` 不是已执行实验状态。只有得到真实资源、输入和输出后才填写 `completed` 或 `RUNTIME_VERIFIED`。必须附失败实例和对照资格；不得用未经执行的命令虚构 `exit_code=0`。
