# RL Training Toolkit：五模块研究型 Dashboard — Agent 验收驱动实施计划

> **2026-12-03 研究主线重组：** 统一研究总入口为 [RESEARCH_MASTER_PLAN.md](RESEARCH_MASTER_PLAN.md)，全局任务状态/依赖唯一入口为 [research/TASK_BOARD.md](research/TASK_BOARD.md)。本文件保留其原专项任务/技术细节和历史事实；当研究优先序/完成状态与总控冲突时，以总控、任务看板和实际验证证据为准。当前新服务器训练仍未在此轮复验。


> **版本**：v1.0，2026-12-03。**状态**：`SPECIFIED（文档计划）`，不代表 UI、后端或真实训练已按本方案实现。  
> **范围**：复用现有 RL Training Toolkit 的 Parser、Analyzer、ExperimentStore、Web Dashboard、离线 HTML/SVG 和 RL-Insight；不创建新的 verl Fork。  
> **目标**：将“单次训练是否正常”升级为“任务/数据难度 → Reward 与 Advantage → 真实策略更新 → 独立评测 → 计算成本”的**证据化实验研究工作台**。  
> **规范优先级**：新任务验收遵从 [ACCEPTANCE_FIRST_EXECUTION_PLAN.md](ACCEPTANCE_FIRST_EXECUTION_PLAN.md)；算法与实验范围参照 [ABDE_AGENT_EXECUTION_CHECKLIST.md](ABDE_AGENT_EXECUTION_CHECKLIST.md) 与 [REINSTALL_REBASELINE_PLAN_20261201.md](REINSTALL_REBASELINE_PLAN_20261201.md)。已有功能应先核验再复用。  
> **本次静态查阅基线**：`main@c1f04ddc877f224bb9c09f9581b94645043f9cfa`；实际实现前更新到最新 commit 并复查所有源码。

## 0. 先做什么、暂时不做什么

**2026-12-04 项目优先级补充：** 最新研究阶段与任务排期由 [研究任务看板](research/TASK_BOARD.md) 统筹。此前的 `UI-00(P0)` 只表示 **Dashboard 专项内部先后关系**，不再高于 FinQA 实验证据归档、难度×Advantage 机制分析、MATH SFT 基线等研究任务。既有 A0/A1/A2 指标设计/黄金验收先复用已实现版本，只审计前端指标来源和缺失显示；`UI-02/03` 纯布局重组降为支持任务，不阻断正式实验。此调整不改变 UI 内的依赖与验收标准。



1. **V1：指标审计与布局重组**。先做 `UI-00` 的全量 inventory，不删除旧图、不修改训练代码、不自行“补全”不存在的数据。再为旧指标建立唯一的 `metric_id → source → module → status` 映射，将现有页面重新组织为五个模块。先保持原有 JSON/API 兼容。
2. **V2：指标真实性与分层**。优先复用 A0–A4 验收工作；规范化分子、分母、完整覆盖、状态和难度来源，再补层级筛选与跨 Step 同口径展示。未采集指标只显示缺失，不生成虚假的曲线。
3. **V3：研究分析和跨训练对照**。待 B/D/E 的真实 Actor Update、独立评测和 RL-Insight 证据可用后，支持多维筛选、严格可比性门禁、质量-成本联合报告。不得根据梯度范数高低直接推断模型效果优劣。

**本任务是 Dashboard 改造，不是新模型训练计划。** 重装服务器的 R0–R2 环境/数据门禁未通过、没有机器资源授权时，不运行 8×910B3 长训练。

### 已核对的代码事实（避免重复造轮子）

| 源码 | 已观察到的现状 | 必须注意的边界 |
|---|---|---|
| `src/rl_diagnostics/web/app.js` | 单实验概要、**六张**训练曲线（Reward/valid、KL/Entropy、Grad Norm、正确性分组、Group 信号、Rollout 质量）；机制卡/稳定性卡、Rollout 下钻、参数对比、双实验曲线 | “六张图”**不是只有六个底层指标**；先枚举每张图的每条 series 和所有字段 |
| `src/rl_diagnostics/experiment_store.py` | 组装 `diagnostics`/`steps`/`latest_metrics`/`evaluations`；已有 `compare_experiments` | 现有双实验比较不等于严格同起点可比；沿用 `comparison_readiness` 并补强事实资格 |
| `src/rl_diagnostics/dashboard.py` | `/api/experiments`、单实验、`/api/compare`、分页 Rollout | 先扩展兼容契约，避免为新布局重建服务端 |
| `src/rl_diagnostics/engine.py` + `analyzers/difficulty_analyzer.py` | 离线难度来源：数据字段或 prompt_id 映射，生成 `difficulty_report.json`，HTML/SVG 可分层 | **没有**基于冻结 SFT 实际成功率的自动校准；实时 ExperimentStore 没有同等分层链路 |
| `src/rl_diagnostics/live_monitor.py` | `clip_ratio` 映射到 `response_length/clip_ratio`；另有 `pg_clipfrac` → `actor/pg_clipfrac` | 前者是**回答长度截断率**，后者才是**策略 Loss 裁剪比例**，绝不合并或混称 |
| `src/rl_diagnostics/analyzers/group_signal.py` | 原有 `effective_group_ratio`、`mean_informative_pair_ratio`、Correctness 分类与部分 Advantage 统计 | 新的严格正误混合率 / Reward 可区分率 / 完整 Advantage 覆盖**不可**直接给旧字段换名字 |
| `patch_tools/patch_verl_rl_insight*.py`、`docs/rl_insight/` | 埋点与历史性能案例存在 | 新服务器环境与时序数据库未验证，不允许从归档假定实时 Trace 可用 |

**特别注明**：上表是静态源码检查结论，不表示已运行单测或浏览器验收。现有已修复过的展开态/滚动问题先做回归，不能根据过期状态文档重新“修复”。

## 1. 交互与信息架构（五个模块 + 对照视图）

### 全局实验上下文（始终显示）

`dataset_id/version/split` → `task_type` → `difficulty_source + bucket` → `algorithm/profile` → `seed` → `step/checkpoint`。筛选值必须绑定实验 manifest/真实数据源。缺少字段时显示“不可筛选 / 未记录”，**不能默认选 Hard、Seed=42 或 train**。

同一上下文需在页面顶部显示：`experiment_id`、模型/SFT checkpoint 标识、Reward/Verifier 版本、数据集 SHA、更新时刻、当前证据等级（`SPECIFIED / UNIT_VERIFIED / INTEGRATION_VERIFIED / RUNTIME_VERIFIED`）与缺失项。证据等级按**指标/实例**分别标注，不能把“整个项目已验证”继承给所有卡片。

| 模块 | 首屏关键指标 / 详情 | 主要来源与研发门槛 |
|---|---|---|
| **01 数据和难度** | 原始难度标签、覆盖率、分桶样本/Group 数、全对/全错组率；后续冻结 SFT 基线 `p0(q)` 和相对难度动态追踪 | 离线 `difficulty_analyzer` 部分已存在；`p0` 标定需新版本化数据与独立 Verifier |
| **02 Reward 与学习信号** | Reward 均值/方差/分布、可区分 Group 率、正误混合率、非零 Advantage Group 率、Verifier 覆盖；可下钻 Prompt/Group/Response | `group_signal` 与 A0–A4；全显示分子/分母/缺失状态，不用 Reward 正负推断正误 |
| **03 梯度和 Actor 更新** | Grad Norm、PG Loss、KL、Entropy、实际 `actor/pg_clipfrac`，正/负优势；有 Actor 埋点后才显示 Token/Sequence Ratio 与 Clip 上下界 | 现有日志部分可用；B0–B4 的真实 Loss 路径证据是细粒度指标硬门禁 |
| **04 输出和模型效果** | Response 长度分布、`response_length/clip_ratio`、格式错误、独立 dev/test 评测、每个难度桶随 checkpoint 的质量变化 | 训练 Rollout 正确率与独立评测**分开显示**；评测必须关联 `checkpoint_hash`、`split`、`eval_config` |
| **05 性能和成本** | Generate / Reward / Actor-Critic Update / 通信时间、Token/s、峰值 NPU HBM、NPU-hours、追踪覆盖率 | E0–E3 + RL-Insight 关联；缺 Token/NPU 时间时不显示猜测成本 |

**布局原则**：首屏仅保留任务上下文、当前可用的关键指标和其证据等级；详细分布/规则卡/实验配置/原始 Rollout 用可展开区和对应模块，不在一个页面重复同一指标。保留 Web/Jupyter/HTML 的主要入口与原有交互。

### 指标展示记录契约（V1 先做 registry，不强迫训练端重写）

每项指标 registry 至少包含：
`metric_id`、中文名称、`module`、`raw_source_path`、`scope`（experiment/step/group/response/checkpoint/worker）、`unit`、`directionality`（higher/lower/contextual）、`formula_or_transformation`、`numerator`、`denominator`、`source_revision`、`status`、`required_inputs`、`missing_behavior`、`verifier/reward/algorithm_version`（适用时）、`evidence_refs`。

- `observed`：有真实完整数据和来源；`derived`：从有来源的输入严格计算；`unverified`：实现/语义未通过本任务相应验收；`not_recorded`：所需输入未采集；`not_applicable`：该任务/算法不适用；`blocked`：因安全/环境阻断。
- 旧 `null` / 缺字段 / NaN / Infinity / 分母 0 不能显示 `0%`；即便历史 UI 使用 0 默认值，新卡也须先判断覆盖和来源。保留零值与未知的区别。
- 严格禁用名称歧义：`response_clip_ratio`（输出截断）与 `policy_clip_fraction`（Loss 裁剪）；`reward_informative_group_rate`（至少一对可区分）与旧 `effective_group_ratio`（基于 Pair 比例阈值）；`correctness_mixed_rate`（至少一对一错且标签完整）与旧 `mostly_wrong/mixed_correctness`。
- 聚合时必须保留身份粒度与分母：`experiment_id`、`step`、`generation_attempt`、`group_uid`、`rollout_id`；多 Worker 不重复计数。全局 Grad Norm 不可伪装成 Hard 难度特有 Grad Norm。
- 图表需要展示测量来源和阈值/公式提示，禁用未经实证校准的“通用健康范围”；不因为 KL/Entropy/Length 单指标变化自动标注 Reward Hacking、梯度崩溃或某算法优胜。

## 2. 任务依赖图

```text
UI-00 指标源审计（不改业务代码）
   └── UI-01 registry 与指标数据契约
        ├── UI-02 五模块布局 / 现有指标无损迁移 (V1)
        │      └── UI-03 V1 回归、状态/缺失展示验证
        ├── UI-04 严格 Group 指标接入 (V2, 依赖 A0/A1/A2)
        │      └── UI-05 版本化难度与多维筛选 (V2, 依赖难度验收)
        └── UI-06 新的实验比较资格与分析视图 (V3, 依赖 D0/D1)
                ├── UI-07 Actor Update 证据卡 (依赖 B0–B2)
                └── UI-08 独立评测 × RL-Insight 成本 (依赖 D2/E0–E2)
                      └── UI-09 全链路验收、恢复/交接与 Skill 输入导出
```

最初 `UI-00` 可立即在普通开发环境开始；`UI-02` 即使 A2 没完成，也只展示**已核实的旧字段及其原语义**；没有 R0–R2 新服务器证据，所有运行时指标仍须独立标 `not_recorded / blocked`。

## 3. Agent 任务卡（一次只认领一个）

### UI-00 — Current Metric Inventory 与“六张图 ≠ 六个指标”审计（P0；无前置）

- **输入**：最新 Git HEAD、`web/app.js` / `index.html` / `styles.css`、`dashboard.py`、`experiment_store.py`、`live_monitor.py`、`parsers/log_parser.py`、`analyzers/*`、`evaluation_store.py`、`engine.py`、`tests/*`；一个历史安全快照可作接口样例（没有则标缺失）。
- **执行**：逐一枚举顶部指标卡、六张 Canvas 的每条 series、Rollout/Group 详情、稳定性/机制卡、独立评测、对比下拉列表以及离线报告难度视图。对每项追溯 `DOM label → JS property → API/snapshot field → parser/analyzer → raw log/JSONL`；查明单位、分母、样本粒度和 NULL 路径，确认 `clip_ratio` 与 `pg_clipfrac` 的映射。区分现有 `observed|derived|unverified|not_recorded`。
- **输出**：`docs/dashboard/METRIC_INVENTORY.md`（全指标表，不仅“六个”）；`docs/dashboard/EXISTING_UI_MAP.md`（当前 UI → 五模块归属及重复项）；`docs/dashboard/GAPS_AND_DEPENDENCIES.md`。
- **验收**：每条前端 series 均映射到**准确**源码路径/字段；至少覆盖现有六张 Canvas、概要、详情、评测、比较；没有臆造 Grad Ratio/难度自动评估；明确缺哪些数据和哪些仪表图有误导性；自带二次复核记录。**不能以“我数了 6 个指标”通过。**
- **退出/回滚**：此项**仅创建审计文档**，不得修改 JS、训练代码、Reward 或旧报告。无环境时不执行 NPU；记录无法确认的字段。

### UI-01 — 版本化 Metric Registry 与数据状态契约（P0；依赖 UI-00）

- **输入**：`UI-00` 的真实 inventory、A0–A2 统计语义、旧 JSON 快照。
- **实施**：基于现有 schema/快照兼容增加 registry 与可选 `display_evidence` 层。禁止为相同 `metric_id` 建多套计算函数；带 `raw_source_path`、`scope`、`kind=observed|derived`、`verification_level`、`missing_reason`、分子/分母、单位/方向。
- **输出**：建议 `src/rl_diagnostics/metric_registry.py`、`tests/test_metric_registry.py`、`docs/dashboard/METRIC_CONTRACT.md`；**文件不存在时按代码结构决定，勿假定现有**。
- **黄金验收**：缺 `grad_norm` → `not_recorded`、`value=null`；真实 `grad_norm=0` → 0；`clip_ratio=0.2` 显示“响应截断 20%”，绝不“PPO Clip 20%”；分母 0 返回 `not_evaluated`；未知字段原样兼容读入但不伪装已验证。
- **兼容**：旧 `/api/experiments`、单实验和 `/api/compare` 能读；全量旧单测无回归。测试命令以实际新增的测试文件为准，暂定 `pytest -q tests/test_metric_registry.py`。

### UI-02 — V1 五模块无损布局重组（P1；依赖 UI-01）

- **输入**：完整 inventory、Metric Registry、现有 Dashboard/离线 HTML。
- **实施**：重构 `web/app.js`、`styles.css`（必要时 `index.html`）的分组/组件抽取；**复用六张原图与证据下钻**。顶端实验上下文；五模块导航；允许按模块展开详情；保留“独立评测”、运行配置、历史机制卡与比较入口。无数据的模块解释缺口而非空白大图。
- **交付**：新 UI 及前后对照截图/录屏、旧 UI 交互完整清单、变更理由。
- **验收**：六张旧图各自数据和图例均可找到；原指标准确值/来源不变；搜索、实验切换、刷新、Rollout 分页、卡片展开/折叠、图表 Step 范围、比较操作均可用；窄屏与键盘操作可达。全屏/窄屏均须真实渲染验证，不以 `node --check` 冒充浏览器验证。
- **回滚**：单独提交 UI 重构，保留 `main` 旧前端版本；发现行为回归可回退此 UI commit，不影响日志解析。

### UI-03 — V1 缺失状态与交互回归（P1；依赖 UI-02）

- **测试数据**：历史小型、脱敏快照 + 少字段、`null`、真实 0、NaN、无 `difficulty`、无评测、无 RL-Insight、停止写入、刷新时文件部分写入等反例。
- **黄金断言**：缺少 `kl_loss` 绝不画 0 值点；无可靠 `verifier_correct` 时正误图显示“无法判断（缺正确性）”；不适用 PPO Critic 指标以 `not_applicable` 表示；历史精度不以新名字冒充。
- **E2E 验收**：浏览器中操作至少两种屏宽、自动刷新/展开态保持、Step 筛选和查看原始记录；API 与 UI 上的 0/缺失/不可评估一致。保留可重复的 mock API 证据与截图；测试文件建议 `tests/test_dashboard_metric_display.py` 和前端行为测试，按仓库现状选工具。
- **门禁**：本阶段通过只表示**现有数据可正确展示**，不意味着新指标/真实 Actor 数据已产生。

### UI-04 — V2 Group/Reward/Advantage 严格指标（P0；依赖 UI-01、A0–A2 的 UNIT_VERIFIED）

- **输入**：[黄金数据](../tests/fixtures/group_metrics_acceptance_v1.json)、真实 Rollout schema、`A2` 验收报告。
- **接入**：正误混合率、Reward 可区分率、完整记录的非零 Advantage Group 率，附分子/分母、UID 可信覆盖、Verifier 覆盖与缺失原因。旧 `effective_group_ratio` 保持独立，避免后端和前端意义冲突。
- **关键预期**：同一 6 Group 样例必须分别为 `1/4=25%`、`3/5=60%`、`2/4=50%`；所有验证缺失显示不可评估；G1 仅 1/4 正确仍属正误混合；G5 不进入正确性分母却可进入 Reward 分母；G6 身份不可靠全部排除。
- **端到端验收**：黄金 JSONL → Parser → Analyzer → Snapshot/API → Dashboard；数值、分子、分母、缺失原因一致，并可下钻具体 Group；除对比代码断言外需独立 Oracle。`pytest -q tests/test_group_metrics_contract.py` / `tests/test_group_metrics_integration.py` 仅在实际建立文件后运行。
- **禁止**：只从 UI 统计已经翻页加载的前 100 条 Rollout 来算全局率；必须依赖可信、完整的后端汇总。

### UI-05 — V2 难度分层与全局选择器（P1；依赖 UI-04 与难度契约验证）

- **输入**：数据集/Prompt ID 与难度标签映射、版本、来源、冻结 SFT 成功率（仅真实计算后）、难度覆盖报表。
- **实现策略**：复用 `difficulty_analyzer.py` 与离线 `difficulty_report.json`；先把“原始等级 / 外部 map / unknown”接入实时快照，并修复 `stratify_by_difficulty` 中未严格区分不可分析 Group 分母的问题；后续分独立任务为冻结 SFT `p0` 校准（不自动推断）。
- **筛选契约**：Dataset/Task/Difficulty/Algorithm/Seed/Step 具可用选项来源；筛选仅作用于有相应粒度的指标；**全局 Grad Norm 无法可靠切成 Hard/Easy 时必须标“全局，不支持按难度拆分”**，不得复制同一曲线假装分层。
- **验收**：easy/hard/unknown 三桶的合计与可用总体分母一致；缺难度标签不丢样本；换桶后 Group/Reward/Advantage 筛选保持同一 Context；旧快照无难度时模块正常显示缺失和覆盖而非 0%。测试建议 `pytest -q tests/test_difficulty.py` + 新分桶集成黄金用例。

### UI-06 — V3 研究对照页面与比较资格（P1；依赖 UI-01、UI-04、D0/D1 验收）

- **输入**：已有 `/api/compare`、`compare_experiments`、独立评测与 `comparison_readiness`；模型/SFT checkpoint SHA、数据、Reward/Verifier、解码、seed、预算、split 等真实 manifest。
- **功能**：保留原“探索性并排比较”，另提供**严格研究对照**，展示相同任务内的 Base/SFT/GRPO/NGRPO/PPO（按已有数据可用性）。不同任务间只比较分任务 `Δ(SFT)` 与成本，不平均数学 Accuracy 和金融 F2。
- **拒绝测试**：相同算法不同数据集、不同 SFT checkpoint、不同 Reward/Verifier、不同评测 split、不同预算或缺 SHA → `not_strictly_comparable`，明确列出差异；允许用户看并排曲线，但禁止加“算法更好”标记。
- **验收**：相同 context 的双实验 Step 曲线显示与源数据一致；分桶评测没有交叉泄漏；新旧双实验对比不回归；在没有 SFT 基线时独立提升量显示不可计算。

### UI-07 — V3 Actor Update 证据展示（P2；依赖 B0–B2 且新服务器真实 Actor 证据可用）

- **输入**：Actor `update_id`、Loss/Mask、Old/New Log Prob、Token/Sequence Ratio、Clip 上/下界统计与数据来源。
- **功能**：分别展示 `actor/grad_norm`、`actor/pg_clipfrac`、KL/Entropy，以及已记录的正负 Clip 饱和、序列级比率、Loss Reduction 与更新开销；清晰标注 `observed/derived/not_recorded`。
- **边界测试**：`response_length/clip_ratio` 属模块 04；`actor/pg_clipfrac` 属模块 03，两个名称和单位绝不复用；没有 GSPO Actor Loss 埋点时 Sequence Ratio 标“未记录”；没有按难度的独立反传时 Grad Norm 不可分桶归因。
- **验收**：指标逐 Step/Update 源可追溯，不重算未知张量；新的埋点开关与训练数值不变性由 B2 另行验收，不在此 UI 任务内偷偷打训练补丁。

### UI-08 — V3 独立效果 × RL-Insight 成本关联（P2；依赖 D2、E0–E2）

- **输入**：可复核 checkpoint 独立 dev/test 指标、Run/Step/Worker/Phase 标签、精确 Token/HBM/NPU-hour，包含 PPO Critic 等特有成本。
- **交付**：分任务主指标、分层质量曲线、与步骤/Checkpoint 对齐的效率视图；未满足质量或成本数据完整性时不显示 `quality_delta_per_npu_hour` 或 `time_to_target_quality`。
- **反例**：质量提高但吞吐下降、显存降低但 Step 耗时增长、Worker 多次采集同 Step、Trace 缺失/时间漂移；都必须正确显示各维度，不得归因为算法改进。
- **验收**：有全量真实来源才计算比值；单 seed 结果标 exploratory，历史 RL-Insight 2-step 性能案例不得伪装新服务器效果。

### UI-09 — 全链路验收、用户可见状态与 Skill 接口准备（P2；依赖 UI-03/UI-04/UI-05/UI-06，UI-07/08 允许 blocked）

- **验收清单**：重跑旧测试、指标黄金计算、API schema 与快照兼容、浏览器自动刷新、旧 Rollout 分页、报告 HTML/SVG、样本/Group/Step/难度钻取及多 Seed 对照；修复后不能靠隐藏失败卡片“通过”。
- **交付**：`docs/dashboard/ACCEPTANCE_MATRIX.md`、`artifacts/acceptance/UI-xx/<sha>/acceptance_report.json`（文件名/路径按仓库约定调整）、无敏感数据的截图与 API 示例；技能输入契约文档（`task_profile, difficulty_profile, signal_diagnostics, update_evidence, evaluation_delta, compute_cost, evidence_status`）。
- **Skill 门禁**：只导出带证据的数据给未来 `rl-task-strategy/SKILL.md`；推荐模型/算法必须附候选单变量实验，不能把 UI 展示当因果结论。

## 4. 跨阶段黄金用例和测试门槛

| ID | 场景 | 预期输出 |
|---|---|---|
| G-01 | 6 Group 黄金数据 | 严格正误混合 `1/4`、Reward 区分 `3/5`、完整非零优势组 `2/4` |
| G-02 | 全部 `verifier_correct=null` | `correctness_mixed_rate.value=null`，`not_evaluated`，不显示 0% |
| G-03 | 只记录 1/4 Advantage | 不算“完整优势覆盖”，显示缺失和未完成原因 |
| G-04 | 用户选择 Hard，但仅有全局 Grad Norm | 展示“全局指标，不可按难度过滤”，拒绝伪 Hard 曲线 |
| G-05 | 日志 `response_length/clip_ratio=0.2`、`actor/pg_clipfrac=0.07` | 回答截断 20%，策略裁剪 7%，图例不混淆 |
| G-06 | 真实 `reward_mean=0` 与无 Reward | 0 和“未记录”分别显示 |
| G-07 | 六张旧曲线迁移后切换 Step/刷新 | 数据点数/标签一致，滚动和展开态不丢，表格/下钻可用 |
| G-08 | 缺模型 checkpoint SHA 却点击严格算法比较 | 明示 `not_strictly_comparable`；仍可探索并排但不允许比较胜负 |
| G-09 | 独立评测不存在、只存在训练 Reward | “独立质量未记录”；不可画虚假的 Accuracy |
| G-10 | 仅有历史 RL-Insight 归档，缺新服务器时序 | “历史案例”，不是当前实验 Trace |
| G-11 | 同 Step 多 Worker 数据重复上报 | 按有据可查的 ID 去重，汇总不翻倍 |
| G-12 | 数据缺失/失败 HTTP 请求/局部日志写入 | 页面保持可读、有失败原因、不隐藏旧有效信息，不声称刷新成功 |

**每个验收样例必须先有人工可独立核验的预期值，再运行实现的 actual；测试过程不能用被测 Analyzer 计算 expected。** 跨浏览器/屏宽行为测试需实测截图、日志或自动化断言。`node --check src/rl_diagnostics/web/app.js` 只证明 JS 语法，不等于 UI 通过。

## 5. Agent 统一交付证据协议

每一任务 `UI-xx` 交付：

```json
{
  "schema_version": "acceptance-report/v1",
  "task_id": "UI-00",
  "revision": "<actual_git_sha>",
  "state": "SPECIFIED",
  "test_runs": [
    {"command": "<real_command>", "executed": false, "exit_code": null,
     "expected": "<oracle or contract>", "actual": null, "passed": null,
     "evidence_path": null}
  ],
  "source_files": [],
  "changed_files": [],
  "unverified": [],
  "blocked_by": [],
  "rollback": "<commit or feature flag>",
  "next_smallest_task": "UI-01"
}
```

- 验证层级：`SPECIFIED → UNIT_VERIFIED → INTEGRATION_VERIFIED → RUNTIME_VERIFIED`；不适用层级也要说明。只有写明实际命令、退出码、输入/输出校验和复现路径，才可升级等级。出错使用 `FAILED` 或 `BLOCKED`，不为了“百分比进度”忽略。
- **建议离线验证**（运行前确认是否存在对应测试）：`python3 -m pip install -e '.[dev]'`、`pytest -q`、`pytest -q tests/test_group_signal.py tests/test_difficulty.py`、`node --check src/rl_diagnostics/web/app.js`。这些是**拟执行命令**，文档创建不等于已经执行。
- **浏览器验收**：建议 mock 数据驱动的自动 UI 测试 + 至少桌面/窄屏实际检查；所有上报的数值与原始 API 必须可核对。
- **代码安全**：不改训练公式、不运行未隔离代码生成测试、不上传内部地址/凭据/金融明细。跨服务器恢复、真实长训练依照 R0–R5；保留 evidence bundle 与异机备份。

## 6. V1/V2/V3 可验收里程碑

| 里程碑 | 最小完成证据 | 明确不能宣称 |
|---|---|---|
| **V1：结构可用** | `UI-00..03` 可复验；库存覆盖现有全图/卡；六图无损、缺失/零区分、交互与刷新回归通过 | 新指标已经正确或 Actor 级证据已采集 |
| **V2：指标可信** | `UI-04..05` 关联 A0–A2 黄金/端到端测试；分母/难度来源/覆盖率可追溯；前后端同数 | “难度会导致学习差异”已经获得因果证明 |
| **V3：可做研究** | `UI-06` 严格对照可比性门禁、`UI-07/08` 在真实来源可用时各自通过；`UI-09` 验收矩阵和 Skill 输入导出 | 所有算法普适最佳、不同任务的梯度可直接比较 |

**资源依赖**：V1 与多数 V2 仅需普通开发环境和固定样例；Actor 更新与成本关联的 `RUNTIME_VERIFIED` 必须等新 910B3 环境、数据/模型/镜像经过验证且有明确训练授权。缺依赖则标 `BLOCKED`，不中断可独立完成的页面工作。

## 7. Agent 首项工单（复制即用）

```text
Task ID: UI-00
目标: 对现有 RL Dashboard 所有指标和曲线做真实源码盘点，
      输出完整 Metric Inventory 与五模块映射，不写训练代码。
必须阅读: AGENTS.md, docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md,
          docs/DASHBOARD_FIVE_MODULES_AGENT_PLAN.md,
          src/rl_diagnostics/web/app.js,
          src/rl_diagnostics/dashboard.py,
          src/rl_diagnostics/experiment_store.py,
          src/rl_diagnostics/live_monitor.py,
          src/rl_diagnostics/parsers/log_parser.py,
          src/rl_diagnostics/analyzers/*,
          src/rl_diagnostics/engine.py, tests/*。
交付文件: docs/dashboard/METRIC_INVENTORY.md,
          docs/dashboard/EXISTING_UI_MAP.md,
          docs/dashboard/GAPS_AND_DEPENDENCIES.md。
检查项: 六张 Canvas 所有 series、概要卡、Rollout 质量、难度/离线报告、
        机制规则、独立评测、Compare 和所有 NULL 源。
必须点名: response_length/clip_ratio != actor/pg_clipfrac；
          严格 correctness_mixed_rate != 旧 mixed/mostly 分类；
          reward_informative_rate != 旧 effective_group_ratio。
禁止: 修改训练代码、删除旧 UI、用假数据当真实结果、
      未授权启动 NPU、未运行测试却声称 PASS。
验收: 逐项可回链 DOM → JSON → 源码 → 记录来源；所有前端可见
      指标均有模块归属、缺失原因、证据等级；记录当前代码 SHA。
交接: 提交文档 + 真实核验记录，下一任务 UI-01。
```

## 8. 执行记录（新增记录必须有真实证据）

| 日期 | 任务 | 状态 | 证据 | 下一步 |
|---|---|---|---|---|
| 2026-12-03 | PLAN-UI-001 | `SPECIFIED（计划文档）` | 本文档；未实施 Dashboard 改造，未运行新训练/浏览器 | `UI-00`：全指标库存与来源审计 |

每次 Agent 实际执行后保留失败记录并追加新行，**不可把“写好计划”标记为 UI 已验证**。如果发现已实现本计划某项，不重复造轮子，而是补足真正的黄金与端到端证据。
