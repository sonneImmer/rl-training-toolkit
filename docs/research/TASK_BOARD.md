# 研究任务看板与 Agent 统一交接（唯一全局状态账本）

> v1.1 · 2026-12-04 · 上级：[研究总控](../RESEARCH_MASTER_PLAN.md)，正式协议：[EXPERIMENT_PROTOCOL](EXPERIMENT_PROTOCOL.md)，验收：[Acceptance-First](../ACCEPTANCE_FIRST_EXECUTION_PLAN.md)。  
> **状态口径**：2026-12-04 服务器实施者已记录 FinQA 的 SFT 难度标定、六条 GRPO/NGRPO 短程配对运行及 392 项测试；详见 `5。**这是服务器端的进展声明与汇总**，并不表示这些代码、Run Manifest、Checkpoint 和逐项测试日志已经同步至本 Git 分支并被仓库独立复验。本文分开标注“服务器报告的执行层级”与“仓库可直接复核的证据”。旧 `4 节为历史记录，不再代表现况。指标设计按已有基础复用，禁止重新定义已验证的计算口径。

## 0. 唯一任务 ID 与冲突消解

- `RES-00..07` **研究阶段**；`R0..R5` **服务器恢复门禁**；`A0..A4` **数据/Reward 工程**；`B0..B4` **Actor 机制**；`D0..D3` **跨任务实验工程**；`E0..E3` **RL-Insight 成本工程**；`UI-00..09` **界面**；本表为统一索引。
- **旧命名冲突**：`docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md` 的 `A3` 指“Parser→Snapshot→API→UI 端到端”，而 `docs/ABDE_AGENT_EXECUTION_CHECKLIST.md` 中 `A3` 指“难度、Reward 健康度和条件性建议”。**两者不视为同一任务**。本看板分别引用为 `AC-A3-E2E`（验收文档 A3 章节）和 `ABDE-A3-HEALTH`（A/B/D/E 文档 A3 章节），无需立刻改名/破坏旧引用；Agent 交付不得只写“完成 A3”。
- **旧 `E0–E3` 冲突**：`docs/EXPERIMENT_MATRIX.md` 的 E0–E3 是风控早期运行编号；`ABDE` 的 E0–E3 才是 RL-Insight 工程任务。新正式训练以 `run_id` 唯一标识，不使用这些旧 E 编号。
- **旧 `M0–M6`** 是旧基准实施主线，不复写既有工作。映射：`M0/M1→RES-00/01`、`M2/M3/M5→RES-01..04`、`M4→代码扩展，须沙箱`、`M6→RES-04..06`。
- 发现专项文档和本看板依赖冲突时，以总控/正式实验协议决定研究顺序，以 Acceptance-First 决定完成证据，以专项源代码决定技术事实；记录冲突及解决方式，不静默改旧数字。

## 1. 全局阶段状态（最新执行记录与证据边界）

| 阶段 | 截至 2026-12-04 的**实际记录** | 当前仍需完成的验收 | 紧接的最小工作 |
|---|---|---|---|
| `RES-00` 研究协议与指标 | **服务器报告：局部 INTEGRATION_VERIFIED**；392 项 Python 测试通过，覆盖黄金指标、Verifier/Reward 和严格比较拒绝案例 | 上传可公开的实现 commit/测试摘要/验收清单，映射旧 A0 契约；UI-00 仅检查 UI→API→源字段，**不重做指标设计** | **RUN-EVIDENCE-01**：现有结果与源码的可追溯归档 |
| `RES-01` 数据画像与 Verifier | **服务器报告：输入审计有进展**；FinQA 去重、GSM8K/MATH 长度/重合预检、UCI 分类传统基线 | MATH 符号等价黄金案例、UCI 主体/时间泄漏检查；锁定数据与 Reward/Verifier 版本 | 完善 MATH Verifier 与 UCI 泄漏审计 |
| `RES-02` 任务 SFT 与难度 | **服务器报告：FinQA 难度标定 RUNTIME_VERIFIED（局部）**，1,024 题 × 16 次；MATH 1-Step SFT 冒烟 | FinQA `p0` 标签来源/采样与评估分离审计；MATH 的 Base/SFT dev 和 `p0`；分类的任务内 SFT 基线 | MATH 正式 SFT + 冻结难度 |
| `RES-03` 同起点 RL 对照 | **服务器报告：FinQA 六条 RUNTIME_VERIFIED（局部）**；两算法 × 三 Seed × 16 Step，Step 8/16 独立 dev | 不是长程 Confirmatory；原始 Run/Checkpoint/独立评测/成本与恢复证据未在该分支直接可查；MATH 和分类 RL 未做 | 保存 FinQA 证据并做难度 × 学习信号分析；继续 MATH |
| `RES-04` Actor 与机制分析 | **服务器报告：局部 INTEGRATION_VERIFIED**；Actor 路径、补丁回滚、CPU 张量探针 | NPU 埋点开关数值不变性、真实 Ratio/Clip/Grad 关联、RL-Insight Step 成本；当前不能把全局 Grad Norm 归因于困难桶 | **MECH-FINQA-01**：诊断 NGRPO 额外 Advantage 与实际质量的关系 |
| `RES-05` 超参选择、稳定区间与机制消融 | **TODO** | `HPO-01` 搜索预算/空间协议 → `HPO-02` 多 Seed + 邻域扰动；机制消融按真实瓶颈选择 | 先写公平 HPO 预注册，再获批资源 |
| `RES-06` 跨数据集迁移与归纳 | **TODO** | `TRANSFER-01` 同任务新数据集复验与重调参基线；质量/成本/失败边界 | 等候合格的同任务基线与候选 Recipe |
| `RES-07` Recipe 与研究 Skill | **TODO**；历史 Skill 草稿不代表正式规则 | `RECIPE-01` 统一证据库；多数据集复验后才发布 `rl-task-strategy/SKILL.md` | 可先规定 Recipe schema，不提前宣称最优 |

**核验规则**：上述“RUNTIME_VERIFIED/INTEGRATION_VERIFIED”仅复述服务器 `5 节的报告；未在本次 Git 更新中独立复算，不自动升级为“GitHub 已复核”。在 `RUN-EVIDENCE-01` 完成前，缺少 SHA/独立原始文件的具体记录要标记 `server_reported/pending_repo_evidence`。未在仓库提交的重装服务器实现不能假设已存在于 `main` 源码。

**任务主次**：A0 数学语义与黄金 Oracle 保留，但已实现的部分只补来源和回归；UI-00 只做字段/来源展示映射。UI-02/03 纯布局调整降为支持任务。指标正确性或真实数据采集缺口属于阻断项，UI 美化不是阻断 RL 运行的前置。

## 2. 任务领取顺序：先形成研究证据，再扩展搜索和 UI

| 优先级 | 唯一工单 | 依赖 | Agent 下一项可执行工作 | 完成证据 |
|---|---|---|---|---|
| **P0** | **`RUN-EVIDENCE-01`** | 现有 FinQA 服务器记录；访问授权 | 把六次配对运行、392 项测试、SFT 标定的 git/镜像/数据/Reward/Verifier/SFT/Checkpoint SHA、命令与 Exit Code、独立评测及成本的**脱敏清单**固化；验证非模型 evidence bundle 和异机 checkpoint 恢复（若未做标待验） | 可从 manifest 定位实际工件/复算指标，保存失败与“未上传”列表；不可把同机恢复说成异机恢复 |
| **P0** | **`MECH-FINQA-01`** | FinQA 可信 Rollout / `p0`；Actor 数据不足时分层进行 | 以**冻结难度桶**分别分析 GRPO/NGRPO 全错/正误混合、Reward 可区分、非零 Advantage 与独立 dev 改善；区分观测相关性/真实梯度证据 | 分桶分子/分母、每 seed 效果、反例与缺失项；未采集 NPU Actor 时标 `not_recorded` |
| **P0** | **`MATH-BASELINE-01`** | MATH 数据及验证器预检 | 补符号等价黄金/错误注入、Base/SFT 完整 dev 对照、冻结 `p0`/难度桶与版本清单；完成才启动同起点 GRPO/NGRPO | 解析错误、等价复核、Checkpoint/数据 SHA、独立 dev、难度覆盖 |
| **P0** | **`RISK-DATA-AUDIT`** | 既有 UCI 数据及类别定义 | 主体/时间泄漏审查、类别/阈值分层、传统分类基线复验 | 未泄漏的切分与混淆矩阵、F2/PR-AUC、版本和否定样例 |
| **P1** | `ACTOR-NPU-01`（B2/E0） | Actor 补丁 CPU 探针、NPU 授权 | 实测埋点开关一致性、Ratio/Clip/Grad 来源与 RL-Insight Step 成本归因 | 实际 NPU 日志、成本覆盖和可回滚测试；不从 Advantage 反推梯度 |
| **P1** | `HPO-01`（RES-05） | 匹配的 SFT/RL 基线、HPO 预算许可 | 冻结任务内搜索空间、算法公平预算、Dev/确认集/Seed/主要指标、早停和失败条件 | 预注册搜索协议及其机器可读配置；未搜索前不标“最佳” |
| **P1** | `HPO-02`（RES-05） | HPO-01，初选候选配置 | 独立 Seed 复验、邻域参数扰动与预算/质量成本对照 | 稳定区间、分 Seed 效果与失败范围；不从单一峰值推荐最优点 |
| **P2** | `TRANSFER-01`（RES-06） | 合格的 HPO-02 + 第二个同任务数据集 | 冻结来源数据集 Recipe 到新数据集；与默认配置和当地等预算调参结果比较 | 区分可迁移/数据集专用/失败，并报告任务专属模型/SFT 差异 |
| **P2** | `RECIPE-01`（RES-07） | 可验证 run；正式推荐须 RES-06 证据 | 汇总 `Experiment Result → Training Recipe → Evidence-backed Rule`；先允许探索性 Recipe 入库，正式规则经过跨任务/数据集门禁 | Schema、版本/来源、质量/成本/Seed、反例与 Skill 黄金回放 |
| **支持** | `A0/A1/A2`、`UI-00..09`、`D0/D1`、`R0..R5`、`B/E` | 对应指标/功能实际缺口 | 先查是否已经实装并验收；修缺口而非重复造轮子；UI-00 只盘点显示链；UI-02/03 延后 | 每项仍需 Acceptance-First 原证据与回滚，不能凭服务器报告直接打勾 |

**推荐优先级解释**：`RUN-EVIDENCE-01` 是避免丢失与解释 FinQA 结论的必要条件；`MECH-FINQA-01` 可在证据齐全后直接开展。MATH 与 UCI 审计可以另开分支并行。`HPO-01` 可以先完成**不消耗 NPU 的协议**；`HPO-02` 不应取代 MATH 和 FinQA 的可靠基线。`UI-00` 不再作为实验启动的通用前置；UI 遵守 [专项计划](../DASHBOARD_FIVE_MODULES_AGENT_PLAN.md)。

### 2.1 新增四项研究子任务的边界（不新设 RES-08）

- **`HPO-01`：搜索设计**（RES-05）。输入：任务、冻结模型/SFT、数据与 Reward、独立指标、当前 GRPO/NGRPO 基线；执行：确定 `learning_rate`、`rollout.n`、KL、batch、长度、采样/Reward 等的**阶段性搜索空间**，避免在有限 NPU 预算下盲目全网格；算法享有相同的调参试验数/Token 或 NPU 预算并另外报告真正消耗；事先定义 seed 与评测选择协议。输出：`hpo_protocol.yaml`（建议路径）、配置对比表、资源上限和失败/停止门禁。DoD：可验证各候选仅改变声明变量，留有独立确认数据或 Seed；不反复在最终 test 调参。
- **`HPO-02`：稳健性区间**（RES-05）。输入：HPO-01 冻结的候选和环境；执行：从未用于选择候选的 Seed 开始，在附近参数点扰动，报告均值/差异范围/方差与 Token/NPU-hour，并检查数据难度子群收益。输出：`parameter_robustness_report` 与失败配置。DoD：明确实验适用模型与预算，不以点估计最高值声称稳定；NPU/评测来源可复查。
- **`TRANSFER-01`：跨数据集验证**（RES-06）。输入：在来源数据集冻结的 Recipe、**相同任务类型**的新数据集；执行：在新数据上按相同预算评估来源 Recipe、默认 Recipe、当地重新调优 Recipe，控制模型及该数据任务的 SFT 起点和 Reward/Verifier；明确移植的是超参数/策略而非混用来源任务的 Checkpoint。输出：`transfer_report` 和失败边界。DoD：不只用一个数据集代表整个任务；不同任务指标不直接平均，不允许测试集调参。
- **`RECIPE-01`：可追溯证据包**（RES-07）。输入：每次合格 Run 的 Manifest、训练配置、难度/Group/Actor、独立 Dev/Test、Seed/成本与失败；执行：生成不可变 Recipe + 验证状态（`exploratory / tested_condition / transfer_validated / inconclusive`），引用原始 run/hash 和适用边界。输出：Recipe schema、样例与检索/回放验收；Skill 仅基于证据建议下一项受控实验。DoD：缺真实数据一律 `not_recorded`；单数据集候选不能写成跨任务最佳策略。

**阶段出口**：RES-05 有公平 HPO、稳定区间与明确机制消融；RES-06 至少一条同任务新数据集迁移/失败案例和成本边界；RES-07 有 Recipe 证据库及经过回放验收的条件性 Skill。

## 3. Agent 每次交付强制字段

```yaml
task_id: RUN-EVIDENCE-01
research_stage: RES-03
head_sha: "<git SHA read before modification>"
branch: "<actual branch>"
result_status: "SPECIFIED | UNIT_VERIFIED | INTEGRATION_VERIFIED | RUNTIME_VERIFIED | FAILED | BLOCKED | INCONCLUSIVE"
changed_paths: []
executed_checks:
  - command: "<actual command>"
    exit_code: null
    passed: null
    evidence_path: null
expected_vs_actual:
  expected: null
  actual: null
blocking_reasons: []
evidence_manifest: null
next_one_task: MECH-FINQA-01
```

只有真实执行过的检查才可以填退出码、`passed` 和证据。成功时必须能从当前仓库 hash、原始样本/数据版本/真实模型与日志复算；测试失败不可隐藏。若本次只提交文档，只能写“文档规范落地”，不能升级研究或训练验收级别。

## 4. 历史文档重组记录（不是当前实验状态）

| 日期 | 事件 | 实际范围 | 实验状态 |
|---|---|---|---|
| 2026-12-03 | 建立唯一总控计划、正式实验协议、任务看板与 Skill 证据规范；旧专项文档仅加入口指引 | **文档组织**，未修改 verl/Trainer、指标计算或 Dashboard 代码 | 新服务器没有新训练结果；全部新 Run 为待执行 |

后续 Agent 在 `6 节`追加真实任务事件和 Commit/证据路径；不可把计划创建当作 `RUNTIME_VERIFIED`，不可自动把旧文档中的“已完成”转换成当前状态。迁移和恢复操作先校验版本，保护旧引用。

## 5. 实跑交接（2026-12-04，UTC+8）

| 阶段 | 本轮状态 | 已核验结果与剩余工作 |
|---|---|---|
| RES-00 | `INTEGRATION_VERIFIED`（局部） | 服务器实施版本的 Python 套件 392 项通过，覆盖指标黄金样例、验证契约和严格比较拒绝用例。 |
| RES-01 | `INTEGRATION_VERIFIED`（输入审计） | FinQA 恢复版已过滤 1 条跨 train/dev 重复的完整 Prompt。GSM8K 官方训练侧抽样推理为 29/32。PRM800K 的 MATH 扩展训练切分与 MATH-500 的 ID 和规范化题面重合均为 0，训练切分内部移除 2 条重复记录。MATH 数据长度预检通过，符号等价完整验收待补。UCI 破产 dev 的 Logistic Regression / 梯度提升 F2 分别为 0.2144 / 0.5628，主体和时间泄漏审查待补。 |
| RES-02 | `RUNTIME_VERIFIED`（FinQA 标定、MATH 冒烟） | 冻结 FinQA SFT Step 50 对 1,024 道训练题各采样 16 次，完整正确 3,921/16,384。五桶样本数依次为 613、95、155、67、94。MATH 1 步 SFT 已退出 0 并保存 checkpoint，任务专属完整 Base/SFT dev 对照与难度标定待做。 |
| RES-03 | `RUNTIME_VERIFIED`（FinQA 六条配对运行） | 两种算法 × 三个 Seed 均完成 16 步，保存并独立评测 Step 8、16。该阶段的数学和风险识别 RL 对照待做。 |
| RES-04 | `INTEGRATION_VERIFIED`（离线验证） | 已核对运行镜像的 verl Actor 路径。Actor 补丁应用、回滚及 CPU 张量探针通过。真实 NPU 埋点开关一致性、开销和 RL-Insight Step 级成本归因待验。 |
| RES-05 至 RES-07 | `TODO` | 单变量消融、跨任务复验、异机 checkpoint 恢复和正式 Skill 发布验收待做。 |

### FinQA 配对结果

扩展训练池包含冻结难度的 160 道题，排除先前 Pilot 用过的 32 道题。两个算法使用同一 SFT 起点。逐 Seed 核验了每步训练题目集合以及 dev 数据哈希与解码配置。六次训练和十二次 checkpoint dev 评测均退出 0。主指标是独立 dev 的完整正确数，分母均为 883，SFT 起点为 275/883。保留 test 未运行模型评测。

| Seed | GRPO Step 8 | NGRPO Step 8 | GRPO Step 16 | NGRPO Step 16 | Step 16 差值（NGRPO − GRPO） |
|---|---:|---:|---:|---:|---:|
| 42 | 282 | 282 | 283 | 284 | +1 |
| 43 | 294 | 290 | 291 | 302 | +11 |
| 44 | 293 | 294 | 299 | 297 | −2 |

Step 16 的配对差异均值为 +0.38 个百分点，Seed 间样本标准差为 0.77 个百分点。非零 Advantage 组覆盖为 GRPO 248/384、NGRPO 336/384。结论范围限于本次 FinQA 训练池和 16 步预算，跨任务复验仍待完成。成本现有 Trainer 日志和整机采样，Step 级 NPU 小时归因待验。

首条矩阵运行曾因预检工具版本不一致退出 2。修复后重新通过预检、训练和独立评测。FinQA Pilot 的非模型证据包已在同机恢复。以上汇总依据服务器端的容器退出记录、checkpoint 目录、配对汇总和测试日志。

## 6. 2026-12-04 任务看板审查与变更记录

- **更正状态**：`1` 由 2026-12-03 静态“全阻断”改为 2026-12-04 分任务/分数据集状态；保留 `5` 所有服务器原始汇报和 FinQA 逐 Seed 数字不变；这些数字本轮仍属 `server_reported/pending_repo_evidence`。
- **合并而非删除**：A0 数学口径仍由原验收文件负责；UI-00 仅审核 DOM→API→源字段与缺失状态；不另建第二套指标计算器；A1/A2 的既有测试先复用真实源码证据。
- **降低 UI 美化优先级**：不允许 UI-02/03 阻塞独立评测、Checkpoint 保存、原始 Rollout 或跨任务实验；UI 真实指标来源/缺失状态仍需单测验收。
- **新增四个子任务**：`HPO-01`、`HPO-02`、`TRANSFER-01`、`RECIPE-01`，归属已有 RES-05～07，未新增 RES 阶段。
- **近期优先动作**：`RUN-EVIDENCE-01` → `MECH-FINQA-01`；`MATH-BASELINE-01` 和 `RISK-DATA-AUDIT` 可并行。实际进展需附命令、退出码、版本 SHA、证据路径；此次仅修改文档，不等于这些任务已通过。

## 7. 2026-12-07 Dashboard 版式与 FinQA 长训练

### Dashboard 版式

原 Dashboard 入口 8765 已切换到新版。桌面端左侧保留实验列表和筛选，右侧首屏将数据集、模型、算法、随机种子和训练进度集中到实验总览。五模块导航与图表 Step 范围控制放在同一工具栏。移动端将实验列表和总览纵向排列。六张训练图表、Rollout 下钻和实验对照继续使用原有数据和交互。

本机部署版本为 `fea9dc3`。桌面 1440px 和手机 390px 的回归及原入口实跑页面检查均通过，Python 测试共 392 项通过。截图记录于 16:31（UTC+8），显示当时的第 19 步。

[桌面截图](assets/dashboard-20261207/desktop.png) · [手机截图](assets/dashboard-20261207/mobile.png)

### FinQA GRPO 100 步进度

- 运行 ID 为 `finqa-grpo.h29iWdoH-9868a810bb12`。从 FinQA SFT Step 50 起跑，使用冻结的 160 道训练题、seed 42 和 8 张 Ascend 910B3。每轮 20 步，共 5 轮。
- 截至 16:45:37（UTC+8），容器仍在运行，Dashboard 显示 **41/100 步**。该次检查已在 Trainer 日志中核验第 40 步的更新记录。后台监测在 16:45:24 未检测到非有限的 loss 或梯度。
- 第 25 步 checkpoint 已落盘，Hugging Face 权重索引已核验。第 50、75、100 步按计划继续保存。训练成功退出后，后台任务将在固定的 883 道 dev 题上依次评测四个 checkpoint。本次快照的独立评测结果数为 0。
