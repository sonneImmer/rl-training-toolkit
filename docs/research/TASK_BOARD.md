# 研究任务看板与 Agent 统一交接（唯一全局状态账本）

> v1.3 · 2026-12-09 · 上级：[研究总控](../RESEARCH_MASTER_PLAN.md)，正式协议：[EXPERIMENT_PROTOCOL](EXPERIMENT_PROTOCOL.md)，验收：[Acceptance-First](../ACCEPTANCE_FIRST_EXECUTION_PLAN.md)。  
> **状态口径**：2026-12-04 服务器实施者已记录 FinQA 的 SFT 难度标定、六条 GRPO/NGRPO 短程配对运行及 392 项测试；详见第 5 节。**这是服务器端的进展声明与汇总**，并不表示这些代码、Run Manifest、Checkpoint 和逐项测试日志已经同步至本 Git 分支并被仓库独立复验。本文分开标注“服务器报告的执行层级”与“仓库可直接复核的证据”。旧第 4 节为历史记录，不再代表现况。指标设计按已有基础复用，禁止重新定义已验证的计算口径。

## 0. 唯一任务 ID 与冲突消解

- `RES-00..07` **研究阶段**；`R0..R5` **服务器恢复门禁**；`A0..A4` **数据/Reward 工程**；`B0..B4` **Actor 机制**；`D0..D3` **跨任务实验工程**；`E0..E3` **RL-Insight 成本工程**；`UI-00..09` **界面**；本表为统一索引。
- **旧命名冲突**：`docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md` 的 `A3` 指“Parser→Snapshot→API→UI 端到端”，而 `docs/ABDE_AGENT_EXECUTION_CHECKLIST.md` 中 `A3` 指“难度、Reward 健康度和条件性建议”。**两者不视为同一任务**。本看板分别引用为 `AC-A3-E2E`（验收文档 A3 章节）和 `ABDE-A3-HEALTH`（A/B/D/E 文档 A3 章节），无需立刻改名/破坏旧引用；Agent 交付不得只写“完成 A3”。
- **旧 `E0–E3` 冲突**：`docs/EXPERIMENT_MATRIX.md` 的 E0–E3 是风控早期运行编号；`ABDE` 的 E0–E3 才是 RL-Insight 工程任务。新正式训练以 `run_id` 唯一标识，不使用这些旧 E 编号。
- **旧 `M0–M6`** 是旧基准实施主线，不复写既有工作。映射：`M0/M1→RES-00/01`、`M2/M3/M5→RES-01..04`、`M4→代码扩展，须沙箱`、`M6→RES-04..06`。
- 发现专项文档和本看板依赖冲突时，以总控/正式实验协议决定研究顺序，以 Acceptance-First 决定完成证据，以专项源代码决定技术事实；记录冲突及解决方式，不静默改旧数字。

## 1. 全局阶段状态（历史证据与当前计划分开）

> 最近的服务器训练状态只来自 **2026-12-07 快照**，不能据此推断 2026-12-08 已经结束。服务器报告的验证级别不等于 GitHub 原始证据已复核。

| 阶段 | 最近已记录的进度 | 待完成与下一步 |
|---|---|---|
| `RES-00` 指标与验证 | 服务器报告 392 项 Python 测试通过（局部 Integration） | `RUN-EVIDENCE-01`：补齐可追溯版本、测试、原始结果；不重新定义已验收指标 |
| `RES-01` 数据与 Verifier | FinQA 去重、GSM8K/MATH 预检、UCI 传统分类基线已有服务器记录 | 三个优先任务明确为**金融 FinQA、数学 MATH、代码 MBPP→APPS**；代码需沙箱与单测 Verifier；UCI 风险识别转扩展方向 |
| `RES-02` Base/SFT 与难度 | FinQA 冻结 SFT Step 50，1,024 题 × 16 次 `p0` 标定；MATH 1-Step 冒烟 | MATH 完整 Base/SFT/难度；代码任务需先安全评测链路，再建立 SFT |
| `RES-03` 同起点 RL 对照 | FinQA 六条 16-Step × 3 Seed 配对；另有 GRPO 100-Step 计划，12/07 最后记录 **41/100** | `FINQA-BASELINE-100`：确认训练最终状态、25/50/75/100 独立 Dev、Token/数据覆盖与成本。100 Step **不自动等于长程收敛**；与 HPO-01 并行 |
| `RES-04` 真实学习机制 | Actor 路径、CPU 张量与补丁回滚有服务器验证记录 | `MECH-FINQA-01` 难度×Reward×Advantage×质量；真实 Actor/NPU 证据缺失须明确 |
| `RES-05` 超参搜索与机制消融 | **未见超参 Trial 实跑证据** | `HPO-01` 不耗 NPU 的协议 → **`HPO-TRIAL-01` 实际短程候选实验** → `HPO-02` 较长训练/新 Seed/邻域稳健性；不等 100 Step 结束才启动 HPO-01 |
| `RES-06` 参数迁移 | 未见迁移实验 | `TRANSFER-01` 同任务新数据集验证来源 Recipe、默认配置和目标重新调参 |
| `RES-07` 研究 Skill | 规范和历史草稿存在，尚无正式实证规则 | `RECIPE-01` 保留完整 Trial/Run 证据及失败边界，再根据迁移结果形成 Skill |

**镜像约束**：统一环境规范见 [IMAGE_BASELINE.md](../../environment/IMAGE_BASELINE.md)。正式训练以经 SHA 校验的**原始 OpenPangu 基础镜像 + 容器内可回滚 Patch**为默认约定；历史 `mathfix` / `toolkit-recovery` 派生镜像不能被表述为“原始基础镜像”，且不可作为以后训练的默认选择。12 月 7 日派生镜像迁移指令是历史证据，未经授权不可继续重建。当前实验到底使用了哪个 Image ID、哪些 Patch，仍待 `ENV-IMAGE-AUDIT-01` 按真实容器核验。

**证据边界**：上表中的已运行/已通过仅为服务器报告，尚需 `RUN-EVIDENCE-01` 将 SHA、原始日志、实际退出码、Checkpoint、独立评测与恢复证据进行仓库可复核归档；不得因本文变更更新任何运行验收状态。`UI-00` 只做前端→API→来源映射，`UI-02/03` 纯布局是支持任务，不阻断训练。

## 2. 近期任务顺序：基准训练与 HPO 并行

| 优先级 | Task ID | 前置条件 | Agent 必须执行的最小工作 | 验收证据 |
|---|---|---|---|---|
| **P0** | **`ENV-IMAGE-AUDIT-01`（新增）** | 当前训练服务器只读访问权限；旧 Run 记录（如可得） | 核验当前容器真实 Image ID/RepoDigest、原始基础归档哈希、verl Commit、依赖版本；追踪 FinQA 六条 16-Step 与 100-Step 各自的实际容器及运行时 Patch；对照最初镜像来源，不能根据 Tag 猜测 | 环境对照清单（`MATCH/MISMATCH/UNVERIFIED`）+ 时间/命令/脱敏输出；不因审计自动重启或删除历史镜像 |
| **P0** | **`ENV-PATCH-GATE-01`（新增，新实验硬门禁）** | ENV-IMAGE-AUDIT-01、真实原始基础镜像与训练代码版本核验 | 基于基础镜像执行所需 verl/rollout/NGRPO/vLLM 兼容 Patch 的运行时 `check/apply/check/restore`，记录修改目标、前后 Hash、补丁源码版本及回滚；如无法做到则 `BLOCKED`，**不静默改用 Dockerfile 构建派生镜像**；需训练授权才能启动冒烟 | 基础镜像与容器 Image ID、Patch Manifest、兼容黄金回归/恢复日志；`SPECIFIED` 不等于 `RUNTIME_VERIFIED` |
| **P0** | `RUN-EVIDENCE-01` | 现有 FinQA 服务器记录、授权 | 固化已有 SFT/6 次配对 Run/392 项测试、运行镜像与数据/模型/Reward SHA、退出码、独立评测与存储恢复情况 | 脱敏 Manifest + 实际可追溯证据，缺失显式标注；同机恢复 ≠ 异机恢复 |
| **P0** | `FINQA-BASELINE-100`（新） | 12/07 的 GRPO 100-Step 记录 | 确认训练完成/失败事实，核对 25/50/75/100 Checkpoint 独立 Dev、训练 Token/Prompt 去重覆盖/重复率、成本和运行稳定性；识别平台期但不凭步数宣称收敛 | 每 Checkpoint 准确率与难度桶、Exit Code、可恢复 SHA、Token/NPU 成本；尚无结果时 `not_recorded` |
| **P0** | **`HPO-01`（提前）** | 可信任务 SFT 起点、短程 RL 预检、独立 Dev/确认集设计；**不要求 100-Step 基线结束** | 冻结首批 1–2 个超参的搜索范围（先 LR、rollout Group Size）、候选筛选规则、算法内公平计算预算与资源授权条件；可先离线完成协议 | `hpo_protocol.yaml`、Trial 计划和主指标/失败标准，未实跑不称最佳 |
| **P0** | `MECH-FINQA-01` | 可信 FinQA Rollout/难度标定 | 分桶分析全错/混合、Reward 可区分、非零 Advantage、独立 Dev 差异；Actor 真实数据不足明确 `not_recorded` | 真实分子/分母、Seed 差异、假设、反例与缺失 |
| **P0** | `MATH-BASELINE-01` | MATH 数据与 Verifier 安全审计 | 补数学等价黄金、完整 Base/SFT Dev、冻结 `p0`/难度桶，后启动同起点 GRPO/NGRPO | Verifier 反例、数据/模型 Hash、独立 Dev、难度覆盖 |
| **P1** | **`HPO-TRIAL-01`（新增）** | HPO-01 协议冻结、同一 SFT/数据/Reward/Verifier、算力授权 | **真正启动有限短程候选实验**，先单因素 LR（示例 `0.5×/1×/2×`），后单独调整 Group Size（示例 `4/8`）；从同一个 SFT Checkpoint 重新起跑，不在 GRPO 基线中途热改配置；按冻结的 Step 或生成 Token 预算比较独立 Dev、难度层信号和成本 | 每 Trial 配置 Diff、退出码、Checkpoint/Dev、有效 Token、NPU 开销、失败 Trial、筛选理由；不把 Dev 搜索赢家称最终最优 |
| **P1** | `HPO-02` | **HPO-TRIAL-01** 有真实候选与预注册筛选标准 | 对少数候选做较长训练、新 Seed、邻域扰动与独立确认评测，检查效果是否持续及算力代价 | 稳定参数区间、各 Seed/难度桶效果、长程轨迹与负面案例 |
| **P1** | `ACTOR-NPU-01`（B2/E0） | CPU 探针通过、NPU 资源授权 | 检验埋点开关数值一致性、Grad/Ratio/Clip 来源、RL-Insight Step 成本 | 真实 NPU 日志与非侵入性测试；不得用 Advantage 假装梯度 |
| **P1** | **`CODE-SANDBOX-01`（新增）** | MBPP→APPS 数据与安全审查 | 先设计隔离执行 Worker/禁网/限制 CPU/内存/时长、无宿主/私有文件挂载与恶意代码黄金用例；**安全验收之前不运行模型生成的代码** | 沙箱安全测试/版本、Verifier 误判与失败状态（未知不能当错误） |
| **P2** | `RISK-DATA-AUDIT`（扩展） | UCI 数据审查 | 保留原分类基线与防泄漏工作，不占新三主线优先预算 | 切分审计、混淆矩阵、F2/PR-AUC |
| **P2** | `TRANSFER-01` | HPO-02 + 同任务新数据集 | 迁移参数/采样策略，与默认配置及目标数据当地重调参等预算比较 | 迁移成功/失败边界及质量/成本 |
| **P2** | `RECIPE-01` | 实验来源可信；正式推荐需 RES-06 | 以不可变配置/Run/版本/失败证据生成 Recipe；用于最终 Skill | 可回放、可审计、无数据杜撰的证据库 |
| **支持** | `A0/A1/A2`、`UI-00..09`、`D0/D1`、`R0..R5` | 真实缺口 | 复用已验收能力；UI 视觉改造不作为 RL 硬前置 | 各专项原 Acceptance-First 验收 |

**核心并行关系**：`FINQA-BASELINE-100` 和 `HPO-01` 并行；`MECH-FINQA-01` 可基于已存在的短程数据启动；`HPO-TRIAL-01` 在协议/资源门禁通过后独立开 Run；`HPO-02` 验证筛选出的候选配置，**不能直接对同一次训练前后改学习率视作公平对照**。

### 2.1 RES-05 的 Agent 任务卡

- **`HPO-01`（搜索协议，不需完成长训练）**：冻结每个任务的 SFT SHA、数据集/split、Reward/Verifier、算法版本、固定 Dev/确认集；确定首轮 LR、Group Size 搜索空间、算法调参机会与总生成 Token/NPU-hour 预算；选定评测点、筛选指标、早停与停止条件；输出 `hpo_protocol.yaml`。不得反复看 test 调参。
- **`HPO-TRIAL-01`（实际执行）**：以 HPO-01 协议为输入，确保同一个算法内各配置从相同 SFT 权重、Tokenizer 和数据分布起跑；每次仅改变声明的变量；候选训练采用**经 Pilot 预定的短程更新/生成 Token 预算**，且在 Group Size 变化时另做等生成 Token 比较。输出 `trial_registry`、完整失败记录、Checkpoint Dev、Group/Advantage/Grad/KL/Clip 和真实计算成本，按预注册标准选候选。16、50、100 Step 均不是普适的训练充分性标准。
- **`HPO-02`（较长程与稳健性）**：使用不参与候选筛选的 Seed/确认集，做多 Seed、邻域扰动和更长训练；对照默认配置，同步报告 Dev 效果、难度分桶、Token/NPU 成本及不确定性；只输出已验证的稳定区间和失效边界。
- **`TRANSFER-01 → RECIPE-01`**：仅将冻结的配置/策略迁移到同任务类型新数据集，建立新数据集自己的 SFT/Reward 对照，再将来源、试验失败、确认性结果写入 Recipe/Skill；无跨数据复验则标 `generalization_unverified`。

**禁止混淆**：`FinQA SFT Step 50` 是 RL 的**初始化 Checkpoint**，不是“RL 只训练了 50 Step”；2026-12-07 的 GRPO 100-Step 记录仅到 **41/100**，没有确认完成或长程 Dev；**规划**不是验收。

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

后续 Agent 在第 8 节之后追加真实任务事件和 Commit/证据路径；不可把计划创建当作 `RUNTIME_VERIFIED`，不可自动把旧文档中的“已完成”转换成当前状态。迁移和恢复操作先校验版本，保护旧引用。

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


## 8. 2026-12-08 任务计划纠偏（本轮仅文档）

1. **把 HPO 启动前置条件改为可信 SFT Checkpoint + 短程 RL 预检 + 独立 Dev/确认协议**，不再要求等待整趟 100-Step 训练结束；设计 HPO-01 与基准训练并行。
2. 补充 **HPO-TRIAL-01**：承担真实候选实验和试验记录；HPO-02 只负责新 Seed、较长预算与稳定区间，防止“只规划 HPO、却没有调参实验”。
3. 补充 **FINQA-BASELINE-100**：检查真实训练退出、固定 Checkpoint 的独立 Dev 与覆盖/成本证据，避免按 Step 数自动认定长程收敛。
4. 三条优先任务为 **FinQA 金融数值推理、GSM8K/MATH 数学、MBPP/APPS 代码**；UCI 风险识别改为扩展研究；**CODE-SANDBOX-01** 是生成代码执行/测试 Reward 的安全门禁。
5. 保留 ``5–7` 原服务器汇报、逐 Seed FinQA 数字与 Dashboard 记录，不把此次任务重排或新 Task ID 记为实验完成；下一步提交实际可复验的 Trial/基准证据。

## 9. 2026-12-09 镜像交接记录纠偏（仅文档）

- **用户确认的规范**：正式训练**只使用身份核验过的原始基础镜像**，以**容器运行时可回滚 Patch**适配 verl、vLLM-Ascend 与诊断，不以 `docker build` 派生镜像作为默认方案。详见 [environment/IMAGE_BASELINE.md](../../environment/IMAGE_BASELINE.md)。
- **必须保留的历史**：2026-10-19 的 `mathfix` 镜像与 2026-12-07 的 `toolkit-recovery` 派生镜像及各自 Image ID 均保留；[历史迁移手册](../../environment/MIGRATION_20261207.md) 明确标注派生构建为历史步骤，不对已完成 Run 篡改镜像事实。
- **仍未验收**：目前未通过本轮 GitHub 文档审查获得活动容器 `docker inspect`、历史六次配对和 100-Step 各自实际 Image ID 与 Runtime Patch Hash。因此 `ENV-IMAGE-AUDIT-01` 和 `ENV-PATCH-GATE-01` 均为 `SPECIFIED`，没有新 NPU 实验/镜像重建被执行。旧脚本默认 `mathfix` 是后续实现需要消除的兼容性风险，不将本轮文档修改描述为源码修复。

### 2026-12-14 FinQA 训练与独立评测结果

新服务器使用经发布方校验的 OpenPangu 原始镜像和可回滚的运行时补丁。FinQA SFT 从 Qwen3-8B Base 重新训练 50 步。训练及评测均保留本地运行记录。

| 实验 | 完整正确题数 | 评测口径 |
|---|---:|---|
| Base → SFT Step 50 | 7 → 269 / 883 | 完整 Dev |
| GRPO Pilot Step 8 / 16 | 284 / 290，分母 883 | 完整 Dev，seed 42 |
| NGRPO Pilot Step 8 / 16 | 280 / 282，分母 883 | 完整 Dev，seed 42 |
| GRPO 基准 Step 25 / 50 / 75 / 100 | 285 / 290 / 312 / 314，分母 883 | 完整 Dev，seed 42 |

100 步 GRPO 与四次独立评测均退出 0，外层队列收尾语法错误退出 2。末步 Dev 为 35.56%，SFT 为 30.46%。旧服务器的 100 步运行记录仍缺失。难度标定采样 1,024 题 × 16 次，完整正确 3,792/16,384。标定外层脚本退出 2，产物已按题目 ID、数据与权重指纹及采样配置复核。

| 算法 | LR 2.5e-7 | LR 5e-7 | LR 1e-6 | Group Size 4 | Group Size 8 |
|---|---:|---:|---:|---:|---:|
| GRPO | 211 | 210 | 224 | 204 | 225 |
| NGRPO | 216 | 216 | 197 | 204 | 205 |

学习率筛选共 6 次，Group Size 对照共 4 次，训练和独立评测均退出 0。每次从同一 SFT 权重开始，训练 16 步，seed 42，按 670 题筛选集记录完整正确题数。另预留 213 题供后续确认，此前的整套 Dev 汇总包含这些题。

Group Size 对照固定 GRPO 学习率 1e-6 和 NGRPO 学习率 5e-7。NGRPO 的两个学习率并列，由实测 NPU 耗时决定入选配置。Group Size 8 的响应掩码 Token 数约为 Group Size 4 的两倍。GRPO 在相同学习率与 Group Size 4 的两次运行相差 20 题。下一步做等 Token 对照，并从同一 SFT 起点用新 seed 和更长预算复验候选及默认配置。长程复验尚未启动。
