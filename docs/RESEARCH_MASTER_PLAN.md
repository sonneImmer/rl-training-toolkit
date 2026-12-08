# RL Training Toolkit — 跨任务与难度分层 RL 研究总控计划

> **总入口 / 唯一研究路线图** · v1.0 · 2026-12-03 · 适用 `sonneImmer/rl-training-toolkit`  
> **当前口径（2026-12-04）**：本文件定义研究目标和依赖。服务器进展已在 [研究任务看板 `5](research/TASK_BOARD.md) 报告，包括 FinQA 六条短程配对 Run 与 SFT 难度标定；**本轮 Git 分支尚没有完整原始训练/测试证据可直接独立复验**。实际完成状态以看板按任务/数据集分层记录为准，而不是本总控文档创建时的 `SPECIFIED`。所有执行依照 [验收规范](ACCEPTANCE_FIRST_EXECUTION_PLAN.md)。  
> **本次核对的旧主线**：[BENCHMARK_RL_AGENT_EXECUTION_PLAN.md](BENCHMARK_RL_AGENT_EXECUTION_PLAN.md)、[ABDE_AGENT_EXECUTION_CHECKLIST.md](ABDE_AGENT_EXECUTION_CHECKLIST.md)、[DASHBOARD_FIVE_MODULES_AGENT_PLAN.md](DASHBOARD_FIVE_MODULES_AGENT_PLAN.md)、[REINSTALL_REBASELINE_PLAN_20261201.md](REINSTALL_REBASELINE_PLAN_20261201.md)。所有旧文档继续保留原有路径与历史记录，**但本文件优先规定当前研究主线和任务依赖**。

## 1. 研究问题，而不是 UI 项目

**核心假设**：大模型后训练的收益不仅取决于任务类型，也与数据集难度、答案空间、正确性验证质量、Reward 结构、类别不平衡、输出长度及当前模型初始能力有关。**2026-12-08 实验优先三类任务更新为金融数值推理、数学推理、代码生成；既有 UCI 风险识别记录保留为扩展研究，代码测试必须先通过安全沙箱门禁。**由此导致 Reward/Advantage/梯度/实际策略更新和独立泛化质量的差异。

研究将逐个检验以下问题（均为**待验证假设**）：

- **H1：任务 × 数据**：相同算法在数学推理、金融数值推理、风险识别/分类任务中，其有效 Group/Reward/Advantage 与独立效益的关系不同。
- **H2：难度 × 学习信号**：冻结的任务 SFT 起点对样本的经验成功率，可解释部分全对/全错/混合组概率，但二元回答的独立同分布模型只是参考，不保证实际 Rollout 独立或 Reward 为二元。
- **H3：算法 × 难度**：对稀疏 Reward 或全错同质组，NGRPO（本仓库虚拟最大 Reward 版本）、难度采样或其他机制可能改变优势信号，**不保证提高独立质量**。
- **H4：机制 × 效率**：Gradient/Clip/KL/Entropy 的变化可能与有效更新、长度偏置或训练不稳定有关；Grad Norm 大小本身既不能证明有益更新，也不能跨不同 Loss 直接比较。
- **H5：可复用决策**：若多任务、多 seed、独立评测与成本证据支持，可将条件性实验建议沉淀为 `rl-task-strategy/SKILL.md`。Skill 输出候选单变量实验，不给出无条件“最佳算法”。

**最终成果**：① 有独立评测的跨任务/难度 RL 对照数据和负例；② 可追溯的训练证据与五模块 Dashboard；③ 实验分析/消融报告；④ 有证据边界与拒答机制的 Agent Skill。

## 2. 项目结构与文档职责（防止相互覆盖）

| 层级 | 文件 | 主要责任 | 不承担的职责 |
|---|---|---|---|
| **研究总控** | **本文** `docs/RESEARCH_MASTER_PLAN.md` | 目标、`RES-00..07` 阶段、依赖和门禁、专项映射 | 不替代底层算法实现与历史报告 |
| **统一任务看板** | [research/TASK_BOARD.md](research/TASK_BOARD.md) | 每个任务的状态、依赖、下一最小工作、交接 | 不能凭文档勾选“已实现” |
| **正式实验协议** | [research/EXPERIMENT_PROTOCOL.md](research/EXPERIMENT_PROTOCOL.md) | 数据与任务矩阵、SFT、RL、难度标定、多 seed/预算、独立评测/统计 | 不声称已运行新服务器 |
| **Skill 证据规范** | [research/SKILL_EVIDENCE_SPEC.md](research/SKILL_EVIDENCE_SPEC.md) | 实验结论→可复验 Skill 规则与证据阈值 | 不能根据单个曲线自动推荐算法 |
| **复原环境** | [REINSTALL_REBASELINE_PLAN_20261201.md](REINSTALL_REBASELINE_PLAN_20261201.md) | 新服务器 R0–R5、模型/数据/镜像、备份 | 不定义完整跨任务长期研究 |
| **数据/诊断/性能实现** | [ABDE_AGENT_EXECUTION_CHECKLIST.md](ABDE_AGENT_EXECUTION_CHECKLIST.md) | A0–A4、B0–B4、D0–D3、E0–E3 工程分解 | 不代替实际独立实验及 Task Board |
| **指标验收** | [ACCEPTANCE_FIRST_EXECUTION_PLAN.md](ACCEPTANCE_FIRST_EXECUTION_PLAN.md) | 黄金样例、分子分母、异常/端到端/真实数据验证 | 不因测试用例存在就宣称通过 |
| **五模块界面** | [DASHBOARD_FIVE_MODULES_AGENT_PLAN.md](DASHBOARD_FIVE_MODULES_AGENT_PLAN.md) | UI-00–UI-09 展示/对照/证据状态 | **不是研究主线**，不阻塞可离线完成的实验 |
| **历史基准与案例** | [BENCHMARK_RL_AGENT_EXECUTION_PLAN.md](BENCHMARK_RL_AGENT_EXECUTION_PLAN.md)、[EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md)、`docs/amlsim/` 等 | 保存 M0–M6 / 早期 E0–E3 编号和历史事实 | 旧完成状态不自动继承至重装机器 |

**编号空间固定**：新研究阶段为 **RES-00..RES-07**；服务器环境为 **R0..R5**；工具工程为 **A/B/D/E**；界面为 **UI-00..09**；`docs/EXPERIMENT_MATRIX.md` 的历史 E0/E1/E2/E3 与效率清单的 E0..E3 不同，**绝不再把它们用作新总控编号**。运行 ID 使用独立 `run_id`，不要使用任务 ID 代替运行身份。

## 3. 八个研究阶段：以实验为主线

| 阶段 | 核心任务 | 关键依赖 | 可验收成果 |
|---|---|---|---|
| **RES-00 研究协议与指标审计** | 冻结研究假设、任务指标、比较资格、监控字段与新机资源约束 | 当前代码审计；R0 可并行 | 预注册实验协议 + Metric Inventory + 黄金验收 / 缺失映射 |
| **RES-01 数据集画像与安全验证** | 金融 FinQA、数学 MATH、代码 MBPP→APPS 数据，split/许可/泄漏、Verifier、难度与**代码执行隔离沙箱**；UCI 风险分类为扩展 | A0/A1、D0；新机 R1/R2；`CODE-SANDBOX-01` 是代码执行 Reward 硬门禁 | 三主线数据 manifest、数学/代码验证器黄金测试、沙箱安全验收与原始分层报告 |
| **RES-02 任务内 SFT 基线与冻结难度** | 每个任务独立 Base/SFT 评测和 SFT checkpoint；冻结 SFT 对题目 p0 校准 | RES-01 + R0–R3 + 授权 | 任务专属 SFT hash、固定初始难度、dev 质量、检查点与备份 |
| **RES-03 主实验：RL 同起点对照** | 各任务 GRPO vs NGRPO，同起点短程预检→多 Seed 正式；当前 `FINQA-BASELINE-100` 用于检查更长训练曲线与多个 Checkpoint 质量，不以 100 Step 自动定义收敛 | RES-02、A2、D1、R4；代码任务还需 CODE-SANDBOX-01 | 三主线 × 两算法 × 三 Seed 的**目标矩阵**、真实 Token/数据覆盖、Checkpoint 独立质量、失败与成本 |
| **RES-04 难度 × 训练机制分析** | 分桶 Reward/Correctness/Advantage、Grad/Ratio/Clip/KL、输出长度、独立质量与成本联合分析 | RES-03（可逐 run 分析）、B0/B1、E0/E1；细粒度 B2 需授权 | 每个难度/任务有观察证据与缺失边界的机制案例 |
| **RES-05 超参探索、稳健性与单变量消融** | **HPO-01** 公平搜索协议 → **HPO-TRIAL-01** 同一 SFT 起点的有限候选训练（真实对照） → **HPO-02** 更长预算/新 Seed/邻域稳定性；真实瓶颈再决定机制消融 | HPO-01 仅需可信短程 RL 预检、冻结 SFT/Dev 与配置，不依赖 100 Step 结束；HPO-TRIAL 需资源审批；HPO-02 需真实 Trial | 实际候选试验、含失败的 Trial Registry、稳定区间、独立确认、质量/成本与机制反例 |
| **RES-06 跨数据集迁移与研究归纳** | **TRANSFER-01** 在同类新数据集迁移冻结 Recipe，与默认配置、当地同预算重调参比较；多 Seed、质量/成本、经典分类基线和最终保留测试 | RES-05 合格候选、独立数据集与 D3/E2/E3 | 参数迁移成功/失败边界、数据集专用性、跨任务条件性结论与成本 |
| **RES-07 Recipe 证据库与实验驱动 Skill** | **RECIPE-01** 将真实 Run 固化为可追溯 Training Recipe、有效范围和失败配置；经迁移复验形成条件性 Skill 规则 | Recipe schema 可先做，正式推荐需要 RES-06 + Skill 验收；UI-09 可增强 | `Experiment Result → Training Recipe → Evidence-backed Rule`，黄金回放与拒绝不充分证据的推荐 |

### 哪些可并行，哪些不应互相阻塞

- **普通开发机立即可做**：`RES-00`（A0/A1/A2 的定义/单测、UI-00 Inventory）、`RES-01` 的许可/数据协议/合成黄金样例、B1 的公式 Oracle、D1 的可比性负例。
- **新服务器依赖**：R0 → R1 → R2 → 新任务 Base/SFT（RES-02）→ 主 RL 预检（RES-03）。旧训练结果不能视为新机通过。
- **UI 非硬前置**：只要 raw JSONL/指标计算、独立评测和 artifact 完整，**RES-02/03 可以先于 UI-02 五模块重组启动**；Dashboard 可后补显示。UI-04 与 A2 真实契约必须先于相应“已验证指标”展示。
- **机制分析动态推进**：RES-03 任意合格 run 可启动 RES-04；RES-03 的 `FINQA-BASELINE-100` 与 RES-05 的 `HPO-01` **并行**，无需等 100 Step 结束才设计并审批搜索。只有 `HPO-TRIAL-01` 真正执行、筛选后，HPO-02 才可验证候选在更长程和新 Seed 下的稳健性。未经 Actor/成本 RUNTIME_VERIFIED 不得宣称细粒度更新或效率结论。

## 4. 任务设计要避免“训练跑了但没有研究结果”

实验类型必须分为 **Smoke**（链路证明）、**Pilot**（单 seed 探索）、**Confirmatory**（多 seed 正式对照）、**Ablation**（单变量机制验证）、**Holdout**（最终保留测试）。禁止因 Step 达到 150 或有曲线就视为研究成功。

每次开始前写：
- `hypothesis_id`、任务与数据版本、基模和**该任务专属** SFT checkpoint hash、Reward/Verifier/Prompt 版本与真实上限、完整训练超参、seed、NPU 配置/镜像 Digest、版本校验；
- 主指标及分桶，预计训练 Token/更新数/NPU-hour，停止规则（OOM、Verifier 失效、数据泄漏、跑偏/非法配置）、对照资格；
- **必须产生**：独立 dev 评测、Rollout/Group 原始证据、Reward/Advantage 完整性、Grad/Clip 等实际记录、生成与更新耗时、可恢复 checkpoint 和异机备份；
- **必须解释**：哪些是观察、哪些是推断、哪些因无 Actor 证据不可评价。Reward 上升、Grad Norm 变化不等于任务学习效果改善。

详见 [正式实验协议](research/EXPERIMENT_PROTOCOL.md)。强制采用 [验收优先](ACCEPTANCE_FIRST_EXECUTION_PLAN.md)：`SPECIFIED → UNIT_VERIFIED → INTEGRATION_VERIFIED → RUNTIME_VERIFIED`；状态还可为 `BLOCKED`、`FAILED`、`INCONCLUSIVE`。**本轮文档新建不等于任何新训练成功。**

## 5. 五类证据与 Dashboard 的真实职责

| 证据层 | 关键字段 | 对应研究问题 | 专项任务 |
|---|---|---|---|
| 数据/难度 | 原始 difficulty、来源与版本、冻结 SFT 经验成功率 `p0`、分桶数量/覆盖 | 数据过难/过易是否导致低信息采样？ | RES-01/02、A3、UI-05 |
| Reward/学习信号 | 奖励均值/方差、正确性混合率、Reward 可区分率、有效组、完整非零 Advantage 率、Verifier 覆盖 | 学习信号是否存在且可信？ | A0–A4、UI-04 |
| 梯度/更新 | Actor Grad Norm（含裁剪前后来源）、PG Loss、KL/Entropy、`actor/pg_clipfrac`、Ratio、Mask、真实 Update | 学习信号是否进入真实 Loss/参数更新？ | B0–B4、UI-07 |
| 输出/独立效果 | 响应长度、`response_length/clip_ratio`、格式/执行错误、独立 dev/test、分层增益 | 模型真的改进还是只迎合 Reward？ | D2/D3、UI-06/08 |
| 性能/成本 | Generate/Reward/Actor/Critic/通信耗时、Token/s、HBM、NPU-hour 与来源覆盖 | 提升要花多少算力？ | E0–E3、UI-08 |

**语义红线**：回答长度截断 `response_length/clip_ratio` ≠ PPO 策略 Clip `actor/pg_clipfrac`；旧 `effective_group_ratio` ≠ 新 `reward_informative_rate`；`advantage != grad_norm`；全局 Grad Norm ≠ 按 Hard 难度分桶的梯度；SFT 与 RL 的不同 Loss 尺度不支持仅比较 Grad Norm 的绝对值。

## 6. 现在下一步是什么？

**根据 2026-12-04 服务器记录，现阶段不再从零重做指标设计或重复 FinQA 冒烟。** 下一项研究优先包以 [统一任务看板](research/TASK_BOARD.md) 为准：

1. **`RUN-EVIDENCE-01`**：先将 392 项测试与六条 FinQA Run 的源码版本、原始评测、配置、Checkpoint/数据哈希、成本和异机恢复情况固化为可追溯证据；当前服务器报告 ≠ GitHub 已独立复验。
2. **`MECH-FINQA-01`**：对冻结难度桶做 Group/Reward/Advantage → 真实 Actor 证据（若可得）→ 独立 Dev 增益的因果假设分析，尤其检查 NGRPO 非零 Advantage 更高但质量均值领先很小的现象。
3. **`MATH-BASELINE-01` / `RISK-DATA-AUDIT`**：数学任务先补符号等价 Verifier、SFT dev 和难度；金融分类需防泄漏与传统基线，随后才做相同起点 RL。
4. **`FINQA-BASELINE-100` ∥ `HPO-01` → `HPO-TRIAL-01` → `HPO-02` → `TRANSFER-01` → `RECIPE-01`**：保留原 GRPO 基线不热改配置；先有限试验、后多 Seed 和更长训练复验，再做同任务跨数据集迁移及 Recipe/Skill。`HPO-01` 不耗 NPU，允许与基准并行；所有真实候选运行须另有资源授权。代码任务先做 `CODE-SANDBOX-01`。

`A0` 数学口径仍需保持一致，`UI-00` 只做 UI 数据来源核查，`UI-02/03` 纯布局不成为新 RL 研究硬前置。缺实际采集的 Actor/成本资料标为 `not_recorded`。

**跟踪/交接只维护 [任务看板](research/TASK_BOARD.md)，研究与工程任务的完成层级必须按原始文件可复查的证据登记。**
