# RL Training Toolkit — A/B/D/E 四方向 Agent 可执行清单

> **2026-12-14 工作范围限制：此文件仅提供 A/B/D/E 专项技术及验收参考，不能自行领任务或启动训练。GPT-6.2 Sol 的唯一当前任务见 [FINQA_FULL_V1_RUNBOOK.md](research/FINQA_FULL_V1_RUNBOOK.md) 与 [TASK_BOARD.md](research/TASK_BOARD.md)；旧 HPO、旧小题池实验不得按本文件重启。**

> **2026-12-03 研究主线重组：** 统一研究总入口为 [RESEARCH_MASTER_PLAN.md](RESEARCH_MASTER_PLAN.md)，全局任务状态/依赖唯一入口为 [research/TASK_BOARD.md](research/TASK_BOARD.md)。本文件保留其原专项任务/技术细节和历史事实；当研究优先序/完成状态与总控冲突时，以总控、任务看板和实际验证证据为准。当前新服务器训练仍未在此轮复验。


> 版本：v1.0 · 制定日期：2026-12-01 · 文件类型：增量执行计划，**不是功能完成报告**  
> 源码核对基线：`main@0c5dfb716eb2b9e15f4c8df3a13ae30c1d577d7b`（仓库在 2026-11-16 的最新可见提交）。任何下一轮执行必须以实际最新 HEAD、文件和测试为准。  
> 关联：[Agent 工作约定](../AGENTS.md) · [当前研究总控](RESEARCH_MASTER_PLAN.md) · [算法机制诊断方案](ALGORITHM_MECHANISM_DIAGNOSTICS_ROADMAP.md) · [RL-Insight](rl_insight/README.md)

> **2026-12-01 验收规范升级：** 开发任务顺序和需求以本文件为底稿；每项“完成”的判定统一服从 [Acceptance-First v2](ACCEPTANCE_FIRST_EXECUTION_PLAN.md) 的黄金样例、分子/分母、错误注入、端到端和新服务器验收门禁。原有概括性验收条件**不能单独作为 DONE_VERIFIED**。

## 0. 本文件解决什么问题

选择先前讨论的四个方向，形成有依赖关系、可验证、可中断交接的开发 Backlog。

- **A — Dataset & Reward Health**：判断训练低效是题目过难/过易、Group 正确性结构、Reward 质量，还是解析/验证异常。
- **B — Actor Update Evidence**：从真实训练计算路径观察 Advantage → Ratio/Clip → Loss → Update；支持 DAPO/Dr.GRPO/GSPO 等**机制诊断**，不伪造 Token Reward 或梯度归因。
- **D — Cross-Dataset Algorithm Generalization**：在 FinQA/MATH/APPS/真实金融分类等不同任务上，用可审计的固定协议评估算法机制的适用条件，而非跨任务按 Accuracy 直接排名。
- **E — RL-Insight Effectiveness × Cost**：关联生成、Reward、Actor/Critic Update 的阶段开销与独立评测质量、训练信号覆盖，区分吞吐、显存、效果的不同改善。

**明确暂不做 C 方向的自动启动消融训练平台**。本文件允许生成验证方案/配置清单，不自动修改算法、奖励、8 卡运行任务或生产环境。

### 已有基础：勿重新实现

| 已检查入口 | 源码/历史证据支持的现状 | Agent 行动 |
|---|---|---|
| `analyzers/group_signal.py` | 支持 Reward 差异、部分 Correctness 字段和已记录 Advantage 汇总 | 增量扩展通用指标；勿新建重复统计引擎 |
| `recommendation_rules.py`、`algorithm_profiles.py` | GRPO/NGRPO/PPO/GAE 基础机制卡与证据边界 | 继续用现有卡协议，添加来源/覆盖/规则版本 |
| `schemas/data_models.py`、`experiment_store.py` | Rollout/Group 记录、`verifier_correct`、诊断聚合及快照 | 扩展 schema 必须保持旧 JSONL/快照兼容 |
| `tools/finqa/` | 官方 FinQA 数据转换、执行 Reward、SFT/RL 入口，GRPO/NGRPO 1-step smoke | 优先作为 A 的第一条真实任务联调；未完成长训练评测 |
| `math_evaluator.py` | GSM8K/MATH 风格答案提取和部分数值等价 | 复杂符号/LaTeX 的验证仍需加强 |
| `code_evaluator.py` | 子进程式代码执行与单测原型 | **不是真正安全沙箱**；不允许对任意生成代码启动正式 RL |
| `patch_verl_rollout_evidence.py` | 导出 Advantage、Mask/候选信号及 Step 汇总 | `selected_for_update` 不是实际 Update 完成确认 |
| `patch_verl_rl_insight*.py`、`docs/rl_insight/` | 已有 Trainer/vLLM Trace 和梯度同步显存对照报告 | 需完整恢复依赖并统一实验身份与时钟 |
| `web/app.js`、`stability_config.py` | 最新版本已出现卡片展开态保存及有方向的性能指标 | 先运行回归；不可盲从 11/12 旧状态文档重复修 bug |

## 1. 统一执行顺序与门禁

```text
[0] HEAD + 现有实现 + 测试审计
  ├─ A0 → A1 → A2 → A3 → A4       通用正确性/Reward/难度/展示
  ├─ B0 → B1 → B2 → B3 → B4       Actor Update 证据与算法机制
  ├─ D0 → D1 → D2 → D3            跨任务数据集/实验协议/汇总
  └─ E0 → E1 → E2 → E3            RL-Insight 关联、成本、有效性
          ↑           ↑
    B2 的真实更新证据     A2 的准确组信号 + D2 的独立评测
```

**推荐可执行顺序**：A0 → A1 → A2 → D0 → D1 → A3 → B0 → B1（离线）→ E0 → D2（资源授权后）→ B2（资源授权后）→ B3/B4 → E1/E2/E3 → D3/A4。

工作可并行但需遵守依赖：D 的数据契约依赖 A1；B 的真实 Actor 埋点依赖 B1、具体 verl 版本兼容检查；E 的“质量/成本”关联依赖 D 的真实独立评测，不能仅凭 Reward 曲线得到质量收益。

### 每个任务共有的完成定义 (Definition of Done)

- [ ] 复核最新代码，写明所依赖的 Git SHA；找到功能已经存在则**补测试/证明复用**，不重复开发。
- [ ] 不修改正常训练数学公式/数值语义，除非该任务明确要求算法变体且已设计可回滚单变量对照。
- [ ] 新增数据契约包含 `schema_version`、`source`、`status`、`coverage` 和适用的算法/Verifier/Reward 版本；任何“未记录”保持 `null`/`not_recorded`，不得变成 0 或“正常”。
- [ ] 给出**实际运行的**单测/集成测试命令、输出摘要、失败项；未运行训练则写“未执行 NPU 训练”。
- [ ] 不把训练样本、原始敏感金融明细、权重、秘钥或完整 Rollout 推送到 Git；提交可复现代码、版本清单、匿名化小型汇总。
- [ ] 每次仅领取一个最小任务，交付后追加 ``8. 任务日志`，留下下一任务与阻塞项。

## 2. A — Dataset & Reward Health（优先级 P0）

**目标**：把“模型低有效 Group”拆解成难度不匹配、正误混合不足、Reward 失真、Verifier/格式失败等**可直接检查**的原因。不要把相关性写成自动根因。

### A0：冻结指标语义、审计历史值（P0；依赖：无）

- [ ] 阅读 `analyzers/group_signal.py`、`parsers/rollout_parser.py`、`experiment_store.py`、`schemas/data_models.py`；清点当前 `correctness_type`、`verifier_correct`、`low_information_group_ratio` 等字段和分母。
- [ ] 形成一个以代码/测试为依据的指标字典：`Mixed Correctness Group Rate`、`Reward Informative Group Rate`、`Nonzero Advantage Group Rate`、Verifier Coverage 和 Reward–Correctness Agreement。
- [ ] 对比历史 AMLSim/FinQA 小型快照；旧数据缺正确性时应显示 `not_evaluated`，不重写历史结果。
- **交付**：指标字典与现有字段映射、分母/缺失状态约定、最小黄金样例清单。
- **验收**：同一条样本在 Group/Step/Web/报告语义一致；区分“同质 Reward”和“零 Advantage”；无可靠 UID 的 Group 不列入确定混合率分母。

### A1：统一 Verification/Reward 事件接口（P0；依赖：A0）

- [ ] 复用现有 `evaluators/`，增加或抽取 `CanonicalSample`、`VerificationResult`、`RewardResult` 兼容层，而非推翻旧入口。适配 FinQA 与一个数学样例证明同接口可复用。
- [ ] 明确 `is_correct: bool | null`、`status: correct|incorrect|parse_error|verifier_error|blocked`、`verification_score`（非训练 Reward）、`reward_value/components`、`verifier_id/version`、`reward_policy_id/version`。
- [ ] 测试不同 Reward Policy（binary/partial）映射同一验证结果时，`is_correct` 不变；Verifier 超时/失败返回 `null`，不会被算作错误答案、零 Reward 或有效分母。
- [ ] Reward 上下界写入 manifest；NGRPO 虚拟 `max_reward` 必须匹配真实上限，配置不符阻止训练或显式报错。
- **文件候选**：`schemas/data_models.py`、`evaluators/`、可新增 `verifiers/base.py` 与 `rewards/`、`tools/finqa/finqa_reward.py`。
- **验收**：FinQA 旧数据与旧报告兼容；标准化事件可转换为诊断对象；黄金测试含验证异常、正负奖励、格式错误和 Reward 越界。

### A2：统一 Group 正误混合 / 信号 / 覆盖率（P0；依赖：A1）

- [ ] 在 **现有** `analyzers/group_signal.py` 内实现或核实以下每个指标的分子分母和覆盖：
  - `correctness_mixed_rate`：可靠 Group 内至少一对一错 / 所有验证完整且有 ≥2 条回答的可靠 Group。
  - `reward_informative_rate`：同组 Reward 存在超过配置容差的区别 / 有效可比 Group。
  - `nonzero_advantage_group_rate`：**实录**非零 Advantage / 有完整 Advantage 证据的 Group。
  - `verifier_coverage`、`reward_correctness_disagreement_rate`：对缺失、不可判定和评分方向不一致单独统计。
- [ ] 例子：代码全四条未通过全部测试，但部分测试通过率为 [0.2,0.4,0.7,0.8] → 正误混合 `false`，Reward 可区分 `true`。
- [ ] NGRPO 全错同质 Group 可非零负 Advantage；PPO/GAE 的组内 Reward 同质≠ Actor 无梯度。
- [ ] 追踪 `sample_id`、`group_uid`、`rollout_id`、`attempt_id` 和可靠性，Group 身份不明时标 `unresolved`。
- **文件候选**：`analyzers/group_signal.py`、`parsers/rollout_parser.py`、`schemas/data_models.py`、现有 `tests/`。
- **验收**：全对/全错/混合/部分正确性/缺失 UID/Reward 连续值/NGRPO/PPO 黄金测试通过；旧字段不破坏下游接口。

### A3：难度、Reward 健康度和条件性建议（P1；依赖：A2）

- [ ] 按 **官方或已有** 类别、题型、难度、长度、错误码分层；缺难度不编造自动难度标签。
- [ ] 诊断卡区分：全错为主（可能过难）；全对为主（可能过易）；正确但低 Reward（核对评分）；解析失败（Prompt/答案提取/格式）；正误混合但 Reward 同分（Reward 设计不足）。都标明证据覆盖。
- [ ] 添加“建议验证步骤”：核对 Verifier、调整训练题难度与采样分布、Reward 消融、NGRPO 全错组优势等；**不直接建议无条件切换算法**。
- [ ] Reward 修改不得与算法切换同时作为单变量结论；训练 Reward 变高不等于独立评测提高。
- **文件候选**：`recommendation_rules.py`、`algorithm_profiles.py`、`experiment_store.py`、`web/app.js`。
- **验收**：至少五种模拟情景均有解释/反例/待验证项；缺独立正确性或 Reward 版本时不产生确定因果推断。

### A4：FinQA 实测与报表接入（P1；依赖：A3、独立评测接入）

- [ ] 用 `tools/finqa/` 的已存在数据/Reward/短程记录跑离线指标回归；新 8 卡训练须另获授权。
- [ ] 将 Correctness/Reward/Advantage 三条趋势及其覆盖状态进入 Web/Jupyter/HTML（可复用组件）；异常可定位 Step → Group → Response。
- [ ] 检查 1-step smoke 曾经发生的 Qwen3 `<think>` 格式 Reward 问题没有回归；不可将原有冒烟认作正式质量评测。
- **验收**：同样数据源重复计算一致；任何无 Verifier 的结果不渲染 0% 正确率；跨格式样例黄金测试通过，旧 Web 折叠状态不被重置。

## 3. B — Actor Update Evidence（优先级 P1）

**目标**：从 Actor 实际执行的 Loss 路径采集可追溯证据。注意“Token 对梯度贡献”需要参数梯度归因；本阶段只承诺可复原的 **Loss/Ratio/Clip/权重统计**。

### B0：实现与埋点位置审查（P1；依赖：A0）

- [ ] 读取实际服务器镜像所用 verl 的 `core_algos.py`、Actor/Worker Loss 与 `update_actor` 路径；记录镜像与 verl Git SHA、当前 PPO/GRPO/NGRPO/GAE 公式、Mask、归一化、KL 位置、Clip 参数名与实际路径。
- [ ] 核查 `patch_tools/patch_verl_rollout_evidence.py` 记录字段语义；区分 `update_candidate`/`selected_for_update` 与真实 `actor_update_executed`。
- [ ] 记录是否存在混合 precision、梯度累积、重复 PPO epoch/minibatch、微批次；确定日志主键。
- **交付**：版本化“已实装算法机制矩阵”和目标函数/真实埋点锚点；无需对线上训练代码先行打补丁。
- **验收**：公式与训练配置逐项可定位，未核对实际镜像则标 `BLOCKED`，不从通用 verl 文档猜测路径。

### B1：离线 Policy Update Evidence 契约与公式黄金测试（P1；依赖：B0，可用本地小张量先行）

- [ ] 建立可选的版本化事件：`experiment_id`、`global_step`、`actor_update_id`、`ppo_epoch`、`minibatch_id`、`group_uid`（仅可信时）、`algorithm_profile_id`、`source=actor_loss`。
- [ ] 聚合：有效 Mask Token、正/负/零 Advantage、Old/New Log Prob 的范围/分位统计、Token Ratio、Sequence Ratio、Clip 上/下界饱和、Loss Reduction 分母、KL/Entropy 与更新实际执行状态。
- [ ] 区分 **不同算法 Loss 分支**：GRPO/DAPO 通常 Token 比率；GSPO Sequence Ratio 应以有效 Token 的 log-ratio 计算序列级几何均值，而非当作 Token Reward。
- [ ] 裁剪饱和不能只看 Ratio 是否越界：结合 Advantage 符号和实际损失函数有效分支验证；所有聚合字段保存公式/实现版本。
- [ ] 不将非零 `policy_signal_tokens` 直接标成“实际有效梯度 Token”；真实 Update 若仅由日志部分推断则标 `estimated`。
- **文件候选**：`schemas/data_models.py`、新 `analyzers/policy_update.py`、`tests/test_policy_update_evidence.py`。
- **验收**：构造最小张量，逐一覆盖正/负优势 × 上/下界裁剪、Mask、零 Advantage、长短回答、KL 及 PPO minibatch 重复；公式与离线计算对齐；缺字段为 `not_recorded`。

### B2：可关闭的 Actor 侧埋点与回滚（P1；依赖：B0、B1；需真实 verl 环境授权）

- [ ] 实施 opt-in、低开销 Actor Loss 统计；默认只保存 Step/Update 聚合，不保存完整 Token Log Prob、Prompt 或敏感样本。
- [ ] 用固定数据/权重/seed 对比**埋点关与开**：确认 Loss、Reward、更新语义不受影响；记录性能开销、统计采样率与异常处理。
- [ ] 形成 patch `apply/check/restore` 和环境/版本冲突防护；异常埋点不得影响主训练（必须记录异常状态）。
- **文件候选**：新 `patch_tools/patch_verl_policy_update_evidence.py`（建议，非现有）、相关补丁测试、`environment/RECOVERY.md`。
- **验收**：最小 1-step 运行获得正确的 Update ID/聚合；patch 可回滚；断开监控仍可训练；无授权或环境未就绪标 `BLOCKED`。

### B3：机制诊断规则（P2；依赖：B2）

- [ ] DAPO Clip-Higher：正优势上界 Clip 饱和的实际计数；若仅有 `actor/pg_clipfrac` 则只能报总量，不能推断正负差异。
- [ ] Dr.GRPO / DAPO Loss Reduction：在**已知实际公式**与有效 Token 权重下做长度分层；不同 Reduction 不等于逐 Token Reward。
- [ ] GSPO：仅在 `sequence_ratio_summary`、策略版本、序列裁剪统计存在时，比较 token/sequence 机制；不能只用输出文本算 Ratio。
- [ ] NGRPO 与 PPO：保留当前优势校准与 GAE 区别，不能把同质 Reward 误判所有算法无 Update。
- **文件候选**：`algorithm_profiles.py`、`recommendation_rules.py`、`experiment_store.py`、`web/app.js`。
- **验收**：证据充足时给出指标与候选单变量实验；证据不足时只显示“未记录/需埋点”，不生成算法优劣结论。

### B4：开销评估与机制协议稳定化（P2；依赖：B2/B3）

- [ ] 记录 patch 额外 CPU/NPU 耗时、写盘大小、被采样覆盖；实现采样与关闭开关。
- [ ] 对真实短训练（经授权）确认 Old/New Log Prob、Mask、Loss 与每 Step/Update 标签无歧义；同一 Rollout 的多次更新独立表示。
- **验收**：可配置开销预算、历史旧 Rollout 无需重新生成、一次训练记录能离线重播/聚合；误记录时可回退。性能预算需在实验前明确，不在文档预设“零开销”。

## 4. D — Cross-Dataset Algorithm Generalization（优先级 P2）

**目标**：形成任务内公平对照、任务间机制证据归纳；**绝不把不同数据集的 Accuracy 直接平均成总排行榜**。

### D0：数据来源与防泄漏清单（P1；依赖：A1）

- [ ] 对 FinQA、GSM8K、MATH、MATH-500、MBPP、APPS、TAT-QA、UCI 信贷/破产逐一记录版本、许可、train/dev/test、哈希、Prompt 模板、Verifier/Reward 版本和限制。
- [ ] 明确 FinQA 官方 train/dev/test；MATH-500 与训练 MATH 可能重叠，须题目级去重与版本冻结；代码训练公开测试与保留评测分离；金融按主体/时间防泄漏。
- [ ] `Code Executor` 在真实 MBPP/APPS 前必须通过隔离安全验收，不能继续把当前子进程评测器当安全沙箱。
- **文件候选**：`docs/DATASET_AUDIT.md`、`docs/research/FINQA_FULL_V1_RUNBOOK.md`、各 `tools/<task>/` 预检脚本、`run_manifest.json` 规范。
- **验收**：每个候选数据集报告 `ready|blocked|not_verified`，带理由/可复现核验命令；没有来源与哈希的组不能进入正式横向比较。

### D1：可比性与任务分层协议（P1；依赖：D0、A2）

- [ ] 建立 `comparison_eligibility`：同一数据集/版本、SFT 初始权重、训练 Prompt、Reward/Verifier、Seed、Rollout 数、主要预算/解码、独立评测协议。
- [ ] 支持 Base、SFT、GRPO、NGRPO、PPO/GAE 的“任务内”矩阵，并记录算法特有 Critic/FSDP/Clip 机制。每个任务需独立 SFT 起点，除非明确标为迁移实验。
- [ ] 两种预算口径分开：固定生成 Token/Update 预算的效果；固定总 NPU/Wall Time 达到目标质量的效率。
- [ ] 统一最小报告：质量主指标、正确性混合/Reward 差异/非零优势、格式/失败/截断、分层效果、开销、置信区间/重复 seed 数。
- **文件候选**：`experiment_store.py`、`evaluation_store.py`、`rule_eval/experiment_matrix.py`、`docs/research/EXPERIMENT_PROTOCOL.md`。
- **验收**：输入不满足条件的 A/B 实验明确标 `not_strictly_comparable` 并列具体差异；不得隐藏对照不公平的字段。

### D2：公开基准最小对照（P2；依赖：D1、验证器及资源门禁）

- [ ] **首选 FinQA**：已有数据转换 + Reward + 1-step GRPO/NGRPO smoke；补独立评测协议，从同一任务 SFT Checkpoint 完成 GRPO/NGRPO 对照，PPO 经 Critic 资源预检再加。
- [ ] 数学：GSM8K 冒烟、MATH 分层训练、MATH-500 去重保留评测；正式 MATH 先解决符号等价验证。
- [ ] 代码：先独立安全沙箱，再 MBPP 冒烟/APPS 正式数据；LiveCodeBench 保留评测。
- [ ] 真实金融分类：UCI 信贷与 Taiwanese Bankruptcy 不混淆，报告少数类 Recall/Precision/F2/PR-AUC 与 Logistic Regression/GBDT 基线。
- [ ] 初轮可用 Seed 42；候选改善追加至少 42/43/44；具体总 Step/序列长度按 8 卡可用显存、Token 成本和验证集学习曲线决定。
- **文件候选**：`tools/finqa/`、`tools/verified_math/`、未来 `tools/<math|code>/`、`docs/<dataset>/` 和对应报告生成器。
- **验收**：每个结果附初始 Checkpoint、模型/数据/Reward/Verifier 版本、真实训练日志与独立评测路径、相同条件对照；无授权不启动 8 卡长训练，不伪造结果。

### D3：算法适用性报告与反例库（P2；依赖：D2，B3 可增强）

- [ ] 聚合**任务内归一化改进**：`Δmetric = metric(RL) - metric(SFT)`（注明越高/越低越好）、任务难度分层，以及多 seed 不确定度；单 seed 只能标探索结果。
- [ ] 记录算法适用条件：全错/全对组占比、真实 Advantage 覆盖、Reward 可靠性、长度与裁剪、计算成本；无法验证的机制记为 `unknown`。
- [ ] 统计公开数据集训练效果与 AMLSim 合成效果的差异，**不**把 AMLSim 满分当成领域泛化证据。
- [ ] 报告“未改善/负面结果”，不只保留成功案例；跨任务汇总以证据矩阵表达，不生成单一虚假“算法之王”排行。
- **文件候选**：`docs/` 中的基准报告、`evaluation_store.py`、`experiment_store.py`、Web 比较模块。
- **验收**：至少两个不同任务的同起点有效对照 + 分层结果 + 实际代价，才可讨论跨任务模式；不足时输出 `inconclusive` 并列出缺口。

## 5. E — RL-Insight × 质量/信号/成本（优先级 P2）

**目标**：联通可观测性和算法结果，避免“显存下降就叫训练加速”，也避免用非零 Advantage Token 冒充真实收益。

### E0：可观测性数据目录与身份协议（P1；依赖：事实审计）

- [ ] 基于 `docs/rl_insight/README.md`、`tools/rl_insight_memory_case/`、已有 Trace/Prometheus/报告，列出可采集的 Trainer、Rollout/vLLM、Reward、Actor/Critic、NPU/HBM、通信各指标和真实单位。
- [ ] 规划跨源关联键：`experiment_id`、`global_step`、`worker_rank`、`phase`、可选 `actor_update_id`；记录墙钟时间与单调时钟口径、采样间隔、来源和关联覆盖。
- [ ] 将外部 RL-Insight 版本、OTEL/exporter/Prometheus/Grafana 配置模板与恢复前提记录（**不提交凭据/内网地址**）；历史仅靠时间窗口的关联要标注不确定。
- **文件候选**：`docs/rl_insight/`、`patch_tools/patch_verl_rl_insight*.py`、`tools/rl_insight_memory_case/`。
- **验收**：能够说明每个指标来自哪一阶段、采样频率、单位、缺失与时间对齐风险；现有“峰值内存降低约 17.7% 但未加速”的案例保持原始结论。

### E1：离线统一成本事实契约（P1；依赖：E0）

- [ ] 新增 `step_cost_evidence/v1`（可建议落在 `schemas/data_models.py` + `analyzers/`）：总 Step、生成/Reward/Actor/Critic/通信阶段耗时、输入/输出/总 Token、有效 Group/潜在非零优势 Token、HBM 峰值及样本覆盖；统一单位和数据来源。
- [ ] 没有精确生成 Token/费用时不得从文本空格数推算 NPU 效率；未观测 CPU 单测费用与 Worker 重试则明确缺失。
- [ ] 对现有独立日志和小型汇总跑“连接键缺失/计时单位不同/某些阶段未记录”的负例测试。
- **文件候选**：`schemas/data_models.py`、`live_monitor.py`、`experiment_store.py`、`docs/rl_insight/`。
- **验收**：同一 Step 不重复累计耗时或多 Worker Token；可审计分子/分母；成本来源不完整时不计算看似精确的比值。

### E2：信号效率 × 独立质量指标（P2；依赖：A2、D2、E1；真实更新效率更依赖 B2）

- [ ] 区分：
  - `candidate_signal_tokens_per_second = nonzero_advantage_mask_tokens / measured_wall_time`（**潜在信号覆盖效率**，不是“有效梯度 token/s”）。
  - `informative_groups_per_1k_generated_tokens`（只有生成 Token 计量完整时计算）。
  - `independent_quality_delta_per_npu_hour`（任务内同一独立评测对照和 NPU 计量完整后计算，保留正负方向和不确定度）。
  - `time_to_target_quality`（目标质量**预先声明**且 checkpoint 评测足够密集时才计算）。
- [ ] PPO 比较单列 Critic 成本；代码类比单列测试执行 Wall Time/CPU；不会把不同 Reward 定义的绝对分值当作可比较收益。
- [ ] 验证质量提高但吞吐下降、显存降低但 Step 变慢、Group 信号增加但独立质量无改善等反例，确保 UI 独立展示。
- **文件候选**：`analyzers/` 成本分析模块、`evaluation_store.py`、`experiment_store.py`、`web/app.js`、可选 `reporters/`。
- **验收**：真实完整数据有数值与来源；无 NPU 小时或保留评测则质量/成本不可评估，不虚构收益；指标方向和单位测试通过。

### E3：性能瓶颈定位与长期案例归档（P2；依赖：E2）

- [ ] 从异常 Step → Generate/Reward/Actor/Critic/同步阶段 → 对应 Trace/指标 → 训练效果与计算成本展示“证据链”；没有对应时序或采样覆盖不宣称根因。
- [ ] 至少一种受控机制对照重复运行，记录观测开销和跨次波动；存储异常/失败轮次，禁止选择性只保留成功。
- [ ] Dashboard 可以从 Performance 视图跳回同一步 Group/Response；已有前端自动刷新的用户折叠/滚动状态仍需回归。
- **验收**：质量改善/吞吐改善/显存改善三种状态分别报告；可从报告追溯实验 ID、Step、指标来源及 NPU/环境版本。

## 6. 测试与不变量矩阵（执行时新增具体测试文件）

| 分类 | 必须覆盖 |
|---|---|
| A | 全对/全错/混合、部分 Reward、不可靠 Group UID、Verifier error/blocked、NGRPO 同质负优势、PPO 同质 GAE、正误与奖励不一致 |
| B | Mask、零优势、正/负优势的 Clip 分支、长度归一化、序列比率、旧/新 Log Prob、重复 PPO epoch、实际 Update 身份、埋点关闭/回滚 |
| D | 同任务比较资格、版本不一致、交叉 split/题目重复、没有 SFT 起点、单 seed、没有保留独立测试、数值不能跨任务直接平均 |
| E | 阶段耗时方向、重复 Worker 聚合、无 Token 计数、观测采样缺口、时间/单位不一致、模型质量与性能结论相反、历史数据向后兼容 |

建议测试路径按模块命名，优先在现有 `tests/` 新增 `test_reward_health.py`、`test_policy_update_evidence.py`、`test_cross_dataset_eligibility.py`、`test_signal_efficiency.py`；若仓库已有对应文件则扩展它们。真实浏览器交互需要人工/自动浏览器测试，`node --check` 不能代替行为验收。

## 7. 推荐的“下一最小任务”

**A0 → A1（先审计再定契约）** 最具确定性：不占用 8 张 NPU、不需要新依赖或高风险模型代码执行，且 D/E 后续工作均可复用。

首个 Agent 工作单：

```text
Task ID: A0
目标: 审计当前 Group Correctness / Reward / Advantage 指标含义、分母和来源。
先读: AGENTS.md, 本清单, docs/research/FINQA_FULL_V1_RUNBOOK.md,
      src/rl_diagnostics/analyzers/group_signal.py,
      src/rl_diagnostics/parsers/rollout_parser.py,
      src/rl_diagnostics/experiment_store.py,
      src/rl_diagnostics/schemas/data_models.py。
交付: docs/ 中的指标字典；必要的最小回归测试；
      已有模块的复用/缺口列表。
验收: 全对、全错、混合、部分奖励、错误/缺失 Verifier 和
      非零 NGRPO Advantage 例子可一致解释；无真实数据不伪造比例。
范围: 不改 verl，不启动训练，不下载新数据。
```

## 8. 任务日志与 Agent 接续协议

按 `AGENTS.md` 的交接约定，一次只做一个任务；继续前检查最新 HEAD、现有测试和当前日志。有新训练、敏感数据、外部付费或修改训练公式的需求先获得用户授权。状态使用 `TODO / IN_PROGRESS / BLOCKED / DONE_VERIFIED / INCONCLUSIVE`，只有执行和验证证据齐全时才标 `DONE_VERIFIED`。

| 日期 | Task | 状态 | 证据 | 下一最小任务 |
|---|---|---|---|---|
| 2026-12-01 | ABDE-PLAN-001 | DONE_VERIFIED（仅文档） | 本清单提交到 GitHub；没有实施新功能或启动训练 | A0：现有指标事实与分母审计 |

每次实际执行后**追加一行**，包括：真实代码 commit、执行的测试/退出码、生成的报告/数据版本、发现的问题和选择下一任务的理由。若无法运行 8 卡训练，写明 `BLOCKED（缺环境或授权）`，可以继续做离线单测和结构化文档，不得将计划任务标记为训练已完成。

### 必须一直遵守的边界

- 不能将 Reward、Correctness、Advantage、Loss、Gradient、独立评测、Throughput 混称同一指标。
- 指标无正确来源或分母时禁止展示百分比“0%”或“100%”；使用 `not_recorded` / `not_applicable` / `not_evaluated`。
- 不上传原始金融客户数据、权重、checkpoint、访问密钥或未脱敏完整 Rollout。
- 不将任意生成代码交给不安全宿主子进程执行；不在保留测试集上调参。
- 未确认真实 verl/镜像/算法实现版本时，不作 DAPO/GSPO/NGRPO Loss 的运行中计算结论。
- **不自动启动实验或长期后台工作**；持续性由任务编号、测试、日志与跨会话交接保证。
