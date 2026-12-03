# 正式实验协议：任务 × 数据集 × 难度 × SFT/RL × Seed

> v1.0 · 2026-12-03 · `SPECIFIED`；这是**预注册协议草案**，不是已通过环境预检的资源预算，也不是已完成的实验。总入口：[研究总控](../RESEARCH_MASTER_PLAN.md)，执行状态：[TASK_BOARD](TASK_BOARD.md)。正式训练前 Agent 必须冻结本协议修订和源数据版本。

## 1. 任务矩阵（分别训练、分别评测，不跨任务平均 Accuracy）

| 主任务 | 首选数据 | 第一个可运行范围 | 主评测和必须的附加评测 | 特别风险 |
|---|---|---|---|---|
| **数学推理** | GSM8K 冒烟 → MATH 主实验 | 答案核验/题型与难度分层、同一任务 Base/SFT/GRPO/NGRPO | answer/equivalence accuracy、难度与主题分桶、解析错误、长度、Pass@k（注明采样协议） | MATH 的 LaTeX/符号等价误判；MATH-500 与训练样本可能重合，必须检查去重 |
| **金融数值推理** | **FinQA** | 数值/程序/证据 Verifier，Base/SFT/GRPO/NGRPO | 答案正确率、程序可执行/一致率、证据覆盖/一致性、错误类型 | Reward/正确性混淆、Qwen3 输出格式异常、历史 Parquet 不在 Git |
| **风险识别/分类** | **UCI Taiwanese Bankruptcy Prediction**（已有原型）；UCI Credit Default 单独版本化作为扩展 | 监督分类基线 + 可验证结果 Reward 的 RL 可行性试验 | Precision/Recall/F1/F2、PR-AUC、confusion matrix、少数类 recall、校准/阈值、Logistic Regression/树模型基线 | 极度不平衡、阈值选择泄漏、Accuracy 虚高、表格数据上 RL 可能不优于 SFT 或传统 ML |

`“识别”`此处限定为结构化金融风险识别，**不是图像识别**；需要视觉识别时须另立多模态模型和数据契约。代码 `MBPP/APPS` 是后续第四类任务，仅在代码执行沙箱隔离审查通过后接入；TAT-QA/ConvFinQA 可作为下一批独立数据集，不能改变上述三个最先验收的主任务。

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

**预定正式主对照**：3 个主任务 × `GRPO` / 本仓库虚拟最大 Reward `NGRPO` × 3 个种子（建议 42/43/44）= **目标 18 次正式 RL Run**，**不包含** 3 个任务的 Base/SFT 训练、SFT 继续训练、单 seed Pilot、独立评测与消融。

这 18 次是**规划上限的目标矩阵，不是已经获批的 NPU 配额**。先完成 FinQA 和 MATH 的链路与信号检查；分类任务如经 Pilot 发现 Reward 信号极端饱和、传统基线明显强于 RL 或模型回答无有效可学习差异，应如实形成 **negative / infeasible** 结果、提出其他实验，不机械消耗 3 seed。

每个任务分步：
- **Baseline**：相同模型/Tokenizer/Prompt/解码下 Base vs 任务 SFT 独立 dev；可加入等 Token/时间预算的 continued SFT 以区分“更多训练”与 RL 收益。
- **Pilot**：每个任务先 `GRPO(seed=42)` 与 `NGRPO(seed=42)`，建议 `rollout.n=4`，实际配置以成功预检为准；比较 Reward/Verifier 健康、输出有效性与初步 dev 变化，且必须有可恢复 checkpoint。
- **正式**：预注册共同批量/有效 Token/rollout 长度/温度/LR/KL/Prompt/Reward 及验证口径。按同任务 SFT hash 启动，固定种子集合、采样配置与相同评测/Checkpoint 时间点。算法固有的额外计算（如 PPO 的 Critic）单独记录。
- **预算双口径**：①相同更新数/生成候选数比较采样与信号；②相同实际生成 Token 或 NPU 占用时长比较端到端效率。NGRPO/DAPO 可能改变保留样本数量，要同时报告发起与实际消耗的生成 Token，不能只以 Step 相同说“完全公平”。
- **训练长度**：过去的 `5 / 50 / 100 / 150 Step` 仅为冒烟/检查点参考，**正式是否扩展数百次 Update 要基于新服务器 Pilot** 的吞吐、质量改善、收敛和资源预算确定，不能凭研究愿望承诺固定时长/显存。保存早/中/末多个 Step checkpoint。
- **确认性统计**：预注册主指标、比较的 seed 配对方式、效果定义；汇总每任务分 seed Δ、均值/分布/不确定区间、失败运行。三个 Seed 是起步的重复，不保证任何效果达到统计显著；避免从其中一条最好曲线挑结论。
- **PPO/GAE**：待 Critic 路径与资源门禁通过后增加单独对照，不包含初始 18 次。不要按 GRPO 的混合组率直接评判 PPO 是否“零梯度”。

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
