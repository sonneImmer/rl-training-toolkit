# RL Training Toolkit — 跨任务与难度分层 RL 研究总控计划

> **总入口 / 唯一研究路线图** · v1.0 · 2026-12-03 · 适用 `sonneImmer/rl-training-toolkit`  
> **状态：SPECIFIED（只完成计划整理，尚无新服务器实验结果）。** 本文定义研究目标、阶段和依赖关系；执行时必须按 [研究任务看板](research/TASK_BOARD.md) 领取一项任务，按 [验收规范](ACCEPTANCE_FIRST_EXECUTION_PLAN.md) 提供真实证据。  
> **本次核对的旧主线**：[BENCHMARK_RL_AGENT_EXECUTION_PLAN.md](BENCHMARK_RL_AGENT_EXECUTION_PLAN.md)、[ABDE_AGENT_EXECUTION_CHECKLIST.md](ABDE_AGENT_EXECUTION_CHECKLIST.md)、[DASHBOARD_FIVE_MODULES_AGENT_PLAN.md](DASHBOARD_FIVE_MODULES_AGENT_PLAN.md)、[REINSTALL_REBASELINE_PLAN_20261201.md](REINSTALL_REBASELINE_PLAN_20261201.md)。所有旧文档继续保留原有路径与历史记录，**但本文件优先规定当前研究主线和任务依赖**。

## 1. 研究问题，而不是 UI 项目

**核心假设**：大模型后训练的收益不仅取决于任务类型，也与数据集难度、答案空间、正确性验证质量、Reward 结构、类别不平衡、输出长度及当前模型初始能力有关。由此导致 Reward/Advantage/梯度/实际策略更新和独立泛化质量的差异。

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
| **RES-01 数据集画像与安全验证** | 数学/金融数值/风险识别数据、split/许可/泄漏、Verifier、难度标签来源与分布 | A0/A1、D0；R1/R2 用于真实数据 | 三任务数据 manifest、独立验证器黄金测试、原始分层报告 |
| **RES-02 任务内 SFT 基线与冻结难度** | 每个任务独立 Base/SFT 评测和 SFT checkpoint；冻结 SFT 对题目 p0 校准 | RES-01 + R0–R3 + 授权 | 任务专属 SFT hash、固定初始难度、dev 质量、检查点与备份 |
| **RES-03 主实验：RL 同起点对照** | 每任务 GRPO vs NGRPO（必要时 PPO/GAE），单 seed 预检→多 seed 正式，保存全轨迹/独立评测 | RES-02、A2、D1、R4、可回滚 Patch | 三任务 × 两算法 × 三 seed 的**目标矩阵**及实际完成/失败记录 |
| **RES-04 难度 × 训练机制分析** | 分桶 Reward/Correctness/Advantage、Grad/Ratio/Clip/KL、输出长度、独立质量与成本联合分析 | RES-03（可逐 run 分析）、B0/B1、E0/E1；细粒度 B2 需授权 | 每个难度/任务有观察证据与缺失边界的机制案例 |
| **RES-05 单变量控制消融** | 分层采样、Reward、NGRPO、DAPO/Dr.GRPO/GSPO 等候选机制，先验证真实现再运行 | RES-04 证据+对照资格+资源审批 | 改动前后匹配 run、预期/实际/负例、独立质量和计算成本 |
| **RES-06 跨任务归纳与复验** | 多 seed/区间、数据集偏差、经典分类基线、质量-成本、独立保留测试 | RES-03、RES-05 有合格数据；D3/E2/E3 | 分任务 Effect Size、适用/不适用条件、失败研究结论 |
| **RES-07 实验驱动 Skill** | 编写条件性策略选择规则、证据卡、测试例和“不足证据”拒绝规则 | RES-06 + Skill 协议验收；UI-09 可增强 | `rl-task-strategy/SKILL.md` 草稿→黄金与回放→经复验的版本 |

### 哪些可并行，哪些不应互相阻塞

- **普通开发机立即可做**：`RES-00`（A0/A1/A2 的定义/单测、UI-00 Inventory）、`RES-01` 的许可/数据协议/合成黄金样例、B1 的公式 Oracle、D1 的可比性负例。
- **新服务器依赖**：R0 → R1 → R2 → 新任务 Base/SFT（RES-02）→ 主 RL 预检（RES-03）。旧训练结果不能视为新机通过。
- **UI 非硬前置**：只要 raw JSONL/指标计算、独立评测和 artifact 完整，**RES-02/03 可以先于 UI-02 五模块重组启动**；Dashboard 可后补显示。UI-04 与 A2 真实契约必须先于相应“已验证指标”展示。
- **机制分析动态推进**：RES-03 的任意一条合格 run 可以启动 RES-04 的探索性分析，但不构成跨任务规律；只有 RUNTIME_VERIFIED 证据允许输出真实更新/效率结论。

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

**第一个可执行包**：`RES-00` 中同时但有序领取三个**互不重复**的小任务：

1. `A0`：冻结指标契约和 6-Group 黄金样例（若此前已实现就补可复验证据，不能重做）。
2. `UI-00`：盘点现有六张图、所有指标、DOM→API→原始字段及缺失来源；只写审计文件、不改训练代码。
3. `R0`：在已授权的新服务器只读盘点；未有访问权则保持 `BLOCKED`，普通开发机任务照常推进。

完成这些之后，优先 `A1/A2 + D0/D1` 和 FinQA 官方数据重建，再将 `RES-02` 的 SFT/难度校准作为第一条真实训练研究目标。

**跟踪/交接只维护 [研究任务看板](research/TASK_BOARD.md)，不要在多份旧文档同时标注相互矛盾的全局“已完成”。** 专项文件内部可记录局部技术证据，但当前整体状态以 Task Board 和真实测试证据为准。
