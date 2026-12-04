# AGENTS.md — RL Training Toolkit 持续协作说明

**2026-12-03 唯一研究总入口：** [docs/RESEARCH_MASTER_PLAN.md](docs/RESEARCH_MASTER_PLAN.md)。**唯一全局任务状态与交接：** [docs/research/TASK_BOARD.md](docs/research/TASK_BOARD.md)。**正式任务 × 难度 × SFT/RL 协议：** [docs/research/EXPERIMENT_PROTOCOL.md](docs/research/EXPERIMENT_PROTOCOL.md)。**实验结论→Skill 证据门槛：** [docs/research/SKILL_EVIDENCE_SPEC.md](docs/research/SKILL_EVIDENCE_SPEC.md)。总研究主线是 RES-00..RES-07；服务器 R0–R5、算法 A/B/D/E、UI-00..09 都是其依赖/专项。旧 M0–M6 与早期实验编号保留历史含义，不能与当前状态混同。正式训练未经本轮新服务器验证。


此文件供后续在本仓库工作的 Coding Agent / Research Agent 自动发现。**始终优先相信最新代码、实际训练证据与现有测试，而不是旧规划文字。** 说明语言使用中文；技术名词与 API 名称保留原文。

## 任务与长期方向

项目是为 verl 强化学习训练提供 NGRPO 等可回滚补丁、Rollout/Reward/Advantage/稳定性诊断、Web/Jupyter 展示、RL-Insight 关联及可复现实验的独立工具仓库；不是完整 verl Fork。

当前重点是建立 **公开标准数据集（金融、数学、代码）上的强化学习对照**，并把“正确性 → Reward → Advantage → 实际策略更新 → 独立评测 → 计算成本”形成可信证据链。

**历史跨任务基准明细（非当前全局状态）：** [docs/BENCHMARK_RL_AGENT_EXECUTION_PLAN.md](docs/BENCHMARK_RL_AGENT_EXECUTION_PLAN.md)。它包含数据集、Verifier/Reward 接口、混合组率公式、算法矩阵、8 卡实验要求、里程碑 M0–M6、验收测试和持续交接日志。历史机制方案：[docs/ALGORITHM_MECHANISM_DIAGNOSTICS_ROADMAP.md](docs/ALGORITHM_MECHANISM_DIAGNOSTICS_ROADMAP.md)。

**当前 A/B/D/E 专项任务入口：** [docs/ABDE_AGENT_EXECUTION_CHECKLIST.md](docs/ABDE_AGENT_EXECUTION_CHECKLIST.md)。按其中 A0–A4、B0–B4、D0–D3、E0–E3 的依赖与验收执行；不得把清单当成已完成状态。

**2026-12-01 服务器重装后的优先入口：** [docs/REINSTALL_REBASELINE_PLAN_20261201.md](docs/REINSTALL_REBASELINE_PLAN_20261201.md)。旧实验原始记录已由用户报告丢失；在新服务器没有通过 R0（资产盘点）、R1（环境）、R2（数据）门禁以前，禁止把 Git 历史实验成绩标成新结果，也不要直接执行 8 卡长训练。可先用 `python3 tools/verify_archived_evidence.py` 核验 Git 归档算术；这不代表复现了模型或训练。记录新的基线与外部备份恢复测试。

**验收优先的强制执行规范（2026-12-01）：** [docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md](docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md)。所有 A/B/D/E、R0–R5 任务先定义黄金预期和失败条件，再按 SPECIFIED → UNIT_VERIFIED → INTEGRATION_VERIFIED → RUNTIME_VERIFIED 保存真实证据。配套基准：[tests/fixtures/group_metrics_acceptance_v1.json](tests/fixtures/group_metrics_acceptance_v1.json)。没有真实测试输出、退出码和证据文件时禁止声明功能完成。

**Dashboard 五模块改造专项执行入口（2026-12-03）：** [docs/DASHBOARD_FIVE_MODULES_AGENT_PLAN.md](docs/DASHBOARD_FIVE_MODULES_AGENT_PLAN.md)。先做 UI-00 指标清点与 DOM→API→Parser 来源审计，不直接重写现有 UI/训练代码。按 UI-00～UI-09 执行 V1 结构重组、V2 严格指标/难度、V3 研究对照/Actor/成本关联；每项遵从 Acceptance-First 分级验收、真实证据与回滚约束。注意 `response_length/clip_ratio` 不是 `actor/pg_clipfrac`。

## 每次启动的固定工作步骤

1. 先读取本文件、`docs/RESEARCH_MASTER_PLAN.md`、`docs/research/TASK_BOARD.md`、相关专项任务原文、`README.md` 和**最新** Git 提交；必要时读取 `docs/CURRENT_STATUS_20261112.md`，但将其视为历史快照。
2. 检查工作树、现有模块、相关测试及失败记录。特别注意：旧版计划中的前端状态丢失及 Entropy/耗时规则错误，在更新版本中已有修复代码迹象，**不能盲目重复修复**。
3. 从计划中选**一个依赖已满足、能够验证的最小任务**；优先修复真实性/正确性/安全，再扩展数据集或新算法。
4. 修改前明确：所需资源、目标文件、是否涉及数据/模型/硬件、验收方式和回滚方案。不要在未经授权时启动占用 8 张 NPU 的长训练、修改敏感环境或消耗外部费用。
5. 尽可能先做单元测试与最小冒烟；执行后记录真实命令、退出码、指标及来源。没有可用 NPU 就只做静态/离线代码验证，并标注未训练。
6. 将实际工作和结果写入 `docs/research/TASK_BOARD.md` 的交接记录，专项计划可保留技术明细，但不得维护相互矛盾的全局状态；保留失败和阻塞记录；提交时只包含相关代码/测试/文档，不覆盖其他人的更改。
7. 每轮交付应能被另一 Agent 接续：陈述最新提交、已完成/未完成、关键证据路径、下一项最小任务。**“长期执行”指跨会话可接力，不代表后台自动持续运行。**

## 重要现状与源码位置

- `patch_tools/`、`patches/`：verl NGRPO、Rollout 证据和 RL-Insight 埋点；部署前检查 verl/镜像兼容与回滚。
- `tools/finqa/`：FinQA 官方数据转换、程序执行 Reward、SFT/RL 脚本已存在；尚需正式跨算法公开基准。
- `tools/verified_math/` 与 `src/rl_diagnostics/evaluators/math_evaluator.py`：数学输入/答案解析已有基础；复杂 MATH 等价验证不能直接假定正确。
- `src/rl_diagnostics/evaluators/code_evaluator.py`：当前子进程执行**不构成可信沙箱**；正式运行生成代码前必须完成隔离 Worker 与安全验收。
- `src/rl_diagnostics/analyzers/group_signal.py`：Group 区分和实际 Advantage 数据已有；不要新建相互冲突的第二套通用混合率算法。
- `src/rl_diagnostics/algorithm_profiles.py`、`recommendation_rules.py`：GRPO、NGRPO、PPO/GAE 机制诊断已部分实现。
- `src/rl_diagnostics/experiment_store.py`、`dashboard.py`、`web/app.js`：实验快照和页面交互。
- `docs/amlsim/results/algorithm_comparison_20261112/`：150 Step、单 seed、合成规则分布三算法对照；用于 Sanity Check，不代表真实业务泛化。

## 核心数据语义：不可混淆

- `Verifier` 决定**可验证正确性**（`true` / `false` / `null`）；`Reward Policy` 将验证事实映射到**训练分数**，二者解耦。验证失败/沙箱阻断是未知，不能默默记成错误/零分。
- **Mixed Correctness Group Rate** 在逐 Response 正误标签完整、Group 身份可靠且组内至少两条回答时计算：至少有一个对、一个错的组数 / 完整可评估组数。无可靠标签时标 `not_evaluated`。
- **Reward Informative Group Rate** 检查组内 Reward 差异；**Nonzero Advantage Group Rate** 使用实际训练记录的 Advantage。三者不能合并成“有效 Group”。
- `policy_signal_tokens` 仅表示 Mask 内非零 Advantage 的 Token 数，不是真实反向梯度贡献；GSPO 是序列级重要性比率/裁剪，不是逐 Token Reward。
- 不按算法名字推断实现了某论文全部机制：本仓库 NGRPO 主要是虚拟最大 Reward 优势估计；PPO 使用 Critic/GAE，不能用 GRPO 混合组率直接衡量 PPO 是否有梯度。
- 每次实验都固定训练/验证/保留测试 split、数据及 Prompt 哈希、Verifier/Reward/算法版本、初始化权重、seed、资源与预算；测试集不得调参或泄漏进训练。
- 优化结论拆成**模型质量、有效学习信号、端到端效率、资源占用**四项，单独给证据。

## 新任务优先序（执行前必须读取最新任务看板）

**2026-12-04 状态更新**：以 [research/TASK_BOARD.md](docs/research/TASK_BOARD.md) `1/2/5/6 的最新实跑记录和证据状态为准。FinQA 服务器报告已有 SFT 难度标定与 **GRPO/NGRPO × 3 Seed × 16 Step** 六次短程运行；**本分支没有完整原始 Run/Test/Checkpoint 证据供仓库独立复验**，不得把服务器报告视为已完成整个 RES-03。

1. **P0 `RUN-EVIDENCE-01`**：保存、核验 FinQA 六次 Run、392 项测试及难度标定的 git/data/模型/Checkpoint SHA、来源、Exit Code、独立评测和恢复证据。真实 NPU/模型产物留私有安全存储。
2. **P0 `MECH-FINQA-01`**：按冻结难度桶分析 GRPO/NGRPO 的 Correctness/Reward/Advantage 与独立 Dev 差异；真实 Actor 证据不足明确标 `not_recorded`。
3. **并行 `MATH-BASELINE-01` / `RISK-DATA-AUDIT`**：先补数学符号等价/SFT/p0 和分类数据泄漏，随后推进相同 SFT 起点的 RL 对照。
4. **RES-05 `HPO-01 → HPO-02`**：先公平搜索协议，再新 Seed/邻域稳定区间；RES-06 `TRANSFER-01` 同任务新数据集参数迁移；RES-07 `RECIPE-01` 实验配置证据归档并形成条件性 Skill。
5. 现有 **A0/A1/A2** 原语义与黄金验收保留，但已设计/实现部分不能重复造轮子。**UI-00** 只核验前端来源映射，**UI-02/03** 纯布局降为支持任务，不能阻碍研究数据生产。R0–R5 环境门禁和 B/E 真实埋点验收仍遵守原专项计划。

原 **M0–M6** 仅为历史基准计划编号；所有完成状态必须附实际 SHA、命令、退出码和证据路径。读取并更新任务看板的交接记录，不同时维护多套不一致的全局状态。

## 工程安全与操作边界

- 不自动下载或公开受限数据，不上传密钥、内网配置、原始金融客户样本、大型 checkpoint/权重/完整 Rollout。
- 不直接在宿主 Python 或持有模型/金融数据挂载的容器执行模型生成的任意代码；沙箱不足时`blocked`。
- 没有真实实验就不填写想象成绩；没有完整 Token Log Prob 和 Actor Loss 证据就不做 GSPO Ratio/Clip 的“已测量”陈述。
- 修改实际算法、Reward、训练脚本或生产/共享环境前，先建立单测、可回滚补丁和对照计划；改变 Reward 上界需同步检查 NGRPO 配置。
- 若只能在本次请求里完成部分任务，就如实交付部分结果和后续入口，不声称后台会自行继续。

## 交接记录格式

```text
Task ID:
当前 Git revision / 数据版本:
已修改（含重要设计取舍）:
实际运行测试及结果:
训练或评测证据（若无：未执行）:
遗留问题 / BLOCKED 原因:
下一项最小可验证任务:
提交/PR:
```

**本文件不覆盖 GitHub Actions、部署凭据、NPU 调度权限、或用户对实际长训练的明确授权。**
