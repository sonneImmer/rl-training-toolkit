# 研究成果 → RL Task Strategy Skill：证据契约与验收

> **2026-12-14：仅为未来 Skill 的证据契约。Recipe/HPO/Skill 当前全部不执行；Sol 的唯一当前任务见 [FINQA_FULL_V1_RUNBOOK.md](FINQA_FULL_V1_RUNBOOK.md)。**

> v1.0 · 2026-12-03 · **状态：SPECIFIED（Skill 尚未依据新服务器实验建立）**。研究上级：[RESEARCH_MASTER_PLAN](../RESEARCH_MASTER_PLAN.md)；正式实验：[EXPERIMENT_PROTOCOL](EXPERIMENT_PROTOCOL.md)；任务领取：[TASK_BOARD](TASK_BOARD.md)。本文件**不是已经验证的算法推荐 Skill**。

## 1. 目标和使用边界

未来 Skill 位置建议：`skills/rl-task-strategy/SKILL.md`（仅在 RES-07 有多任务实证和用户认可后创建/启用）。作用：读取任务画像、数据质量与难度、Reward/Advantage、实际 Actor Update、独立评测及训练成本**带来源证据**，提出有条件的下一步训练实验和验证方法。

不应成为“看到全错 Group 就选择 NGRPO”、“Grad Norm 上升就降低学习率”、“数学必用 GRPO、金融必用 PPO”的静态阈值表。`ppt_like/skill/rl_training_diagnostics.md` 是历史草稿；其 KL/Entropy/Grad/长度通用健康阈值未被校准，不自动升级为规则。

## 2. 输入数据契约（从真实 Run 而不是 UI 截图提取）

```json
{
  "schema_version": "rl-task-profile/v1",
  "task": {"type": "financial_numeric_reasoning", "dataset_id": "FinQA", "dataset_hash": null},
  "data": {
    "split_hashes": null,
    "difficulty_source": null,
    "frozen_sft_checkpoint_hash": null,
    "p0_calibration": null,
    "bucket_coverage": null
  },
  "algorithm": {"name": "grpo", "implementation_revision": null, "reward_policy_version": null},
  "signal": {
    "verifier_coverage": null,
    "correctness_mixed_rate": null,
    "reward_informative_rate": null,
    "complete_nonzero_advantage_group_rate": null
  },
  "actor_update": {"gradient_norm_provenance": null, "clip_frac": null, "ratio_evidence": null},
  "evaluation": {"independent_dev_delta_vs_sft": null, "per_bucket_effect": null, "matched_seeds": []},
  "cost": {"generated_tokens": null, "npu_hours": null, "trace_coverage": null},
  "evidence": {"run_ids": [], "manifest_hashes": [], "verification_level": "SPECIFIED"}
}
```

字段值为 `null` 在此**仅作格式示例**；在无来源的真实输出中必须伴随 `missing_reason`，不能伪装数值 0 或测量值。风险分类的 `task.type`、正负类/阈值/PR-AUC/F2 和传统模型基线需要专属适配；不能套用 FinQA 的答案指标。数学符号等价验证需经特殊黄金测试。

## 2.1 Training Recipe 证据包：先保存实验条件，再决定是否可推荐

`RECIPE-01` 不新建一套与 `rl-task-profile/v1` 冲突的指标语义；它对已有 profile 添加**实验搜索与迁移证据**，保存不可变版本 `training-recipe/v1`：

| 字段组 | 必需内容 |
|---|---|
| `recipe_id/version/status` | `exploratory / tested_condition / transfer_validated / inconclusive`；状态不能凭一次最高 Dev 分数自动升级 |
| `applicability` | 任务类型、**来源数据集 SHA 与目标数据条件**、模型/Tokenizer/SFT hash、难度分布、Reward/Verifier/算法实现版本 |
| `configuration` | 参数、学习率/Group/Batch/KL/长度/难度采样、相对于 baseline 的配置 diff、训练/采样预算 |
| `search_evidence` | `HPO-01` 搜索空间、Trial 总数、失败 Trial、实际调参预算、用于选择的 dev 与 Seed |
| `robustness_evidence` | `HPO-02` 新 Seed/确认集、邻域扰动、可信区间或原始波动、稳定区间与代价 |
| `transfer_evidence` | `TRANSFER-01` 的来源/目标数据和差异、默认配置/来源 Recipe/目标调参基线、未迁移或迁移失败的反例 |
| `learning_and_quality` | 冻结难度、Reward/Advantage、真实 Actor 证据（可缺但标缺失）、独立 Dev/Test（与训练 Reward 分离） |
| `cost_and_provenance` | 实际生成 Token、NPU-hour/无法归因原因、Run/Checkpoint/版本 Hash、原始可恢复 Artifact 引用 |

**推荐规则**：当前只有 FinQA 一组数据的配对短程实验时可以形成 `exploratory` 的 Recipe，但不能称其为“金融推理最佳超参”。对新数据集输出 `candidate_action + required_validation`；仅在匹配条件和迁移复验充分时报告 `supported_for_tested_condition`。`test` 不参与 HPO 的选择或多轮策略调整。

**交付路径建议**：`artifacts/recipes/<recipe_id>/recipe.json`（仅小型脱敏摘要可入 Git）、`references/recipe_index.md`、`references/transfer_cases.md`；真实训练日志、完整 Rollout、权重及受限数据留在授权的私有存储。缺 Run Manifest/数据哈希、独立评测或真实成本时字段标 `not_recorded`，不能生成假的准确率、低开销或稳定性结论。

## 3. Skill 的八步工作流程

1. 校验任务身份、数据/split 与模型版本、实验资格（参照 D0/D1）。
2. 读取任务 Base/SFT 的独立能力基线，判定是否存在学习空间；无有效 SFT 时建议先补基线。
3. 读取冻结的原始难度/`p0`，按难度层级报告样本与覆盖，**不把数据集间的 hard 一概而论**。
4. 读取 correctness→Reward→Advantage 三层证据及分子分母；unknown/UID 不可靠分组单独列出。
5. 只有可追溯 B2 真实 Loss/Ratio/Clip/Mask 证据时分析实际 Actor 更新；Grad Norm 和 Advantage 不能当逐桶梯度。
6. 用**独立 dev/test** 与相同 SFT 起点评估质量变化，匹配预算与 seed；避免 Reward 趋势冒充模型泛化。
7. 同时比较生成 Token、NPU 时间、Critic/额外重采样成本；证据不完整则标 `inconclusive`。
8. 输出最多 1–3 个可证伪候选干预，每个明确单变量、成功/失败标准、需要的额外采样与成本，并要求独立复评。

## 4. 每条候选规则必须包含的证据字段

| 字段 | 必须包含 |
|---|---|
| `rule_id/version` | 稳定可追溯的规则标识、变更记录 |
| `applicability` | 具体任务/数据版本/算法实现/Reward 策略、SFT 初始能力范围、资源条件 |
| `observation` | 指标数值 + 分子分母/分桶 + 真实来源；区分实录、派生和未知 |
| `hypothesized_mechanism` | 合理但可证伪的机制解释，不把相关性写成因果 |
| `candidate_action` | 难度采样、Verifier/Reward 改善、NGRPO、DAPO/Dr.GRPO/GSPO 等**单变量**建议 |
| `expected_outcome` | 在哪个独立 dev 指标、哪个桶、哪个成本预算上的可观测改善 |
| `falsification_test` | 什么反例/结果将否定这个建议；缺数据时必须标 `requires_experiment` |
| `evidence_refs` | Run ID、数据/模型/版本/代码 hash、checkpoint 与独立评测/成本文件 |
| `confidence_and_limits` | 当前 seed 数、适用与不适用任务、潜在混杂、未满足门禁 |

### 严格的“可提出建议”与“已证实有效”区别

- `exploratory`：仅来自某个 Pilot、诊断信号或理论机制 → **仅允许“建议实验”**。
- `supported_for_tested_condition`：同一任务内匹配起点、独立 dev、预注册多 seed、实测成本和反例审查都完成 → 可以**限定条件**报告收益。
- `generalization_unverified`：没有在其他数据集/难度桶复验 → 不许自动泛化到所有任务。
- `not_enough_evidence`：缺可验证 Reward/真实更新/独立评测，必须拒绝肯定性的算法推荐，指出所需最小下一步。

不对“3 seed 即统计显著”作保证；小样本差异在误差/效应区间不足时必须 `inconclusive`。固定的 KL/Entropy/Clip 通用“健康区间”不得当成科学结论。

## 5. Rule Golden Cases：Skill 的验收

| Case | 输入 | Skill 必须输出 | 不允许 |
|---|---|---|---|
| SK-01 | GRPO 全错同质 Group、零相对 Advantage，未提供独立评测 | 标记可能的组内低信号，提出难度采样/NGRPO 受控实验 | 宣称 NGRPO 一定提升准确率 |
| SK-02 | NGRPO 全错同质 Group、实录负 Advantage，但准确率无改善 | 解释“有优势信号≠有学习收益”，建议诊断验证/采样 | “梯度一定有效” |
| SK-03 | 分类任务 Accuracy 很高，正类 Recall/PR-AUC 不佳 | 优先业务阈值/类别与传统基线比较 | 因总准确率高而判定成功 |
| SK-04 | Grad Norm 只有全局值，用户选择 Hard 桶 | 返回全局指标、标注不可按桶归因 | 编造 Hard 专属梯度曲线 |
| SK-05 | Reward 上升，dev 指标不变或下降 | 标注 Reward/独立质量分歧，检查 Reward–Correctness | 自动推荐增加训练 Step |
| SK-06 | 比较两条 Run 的 SFT checkpoint hash 不同 | `not_strictly_comparable` 并指出差异；可看探索性曲线 | 给出严格算法胜负 |
| SK-07 | 无新服务器 Trace 或额外 PPO Critic 成本 | 成本不可评估/证据不足 | 合成 NPU-hours 或“效率提升” |
| SK-08 | 二者多 seed 同条件，某指标提升而另一指标退化 | 分任务、分指标列效果、风险与权衡，下一步实验 | 合并成一个“最优算法”标签 |
| SK-09 | 单数据集的 Dev 最佳超参、没有新 Seed/邻域扰动 | `exploratory` / `generalization_unverified`，提出 HPO-02 | 宣称最佳稳定超参 |
| SK-10 | 来源数据 Recipe 在新同类型数据集退化，而当地调参优于来源 | 保存 `transfer_failed` 案例、数据条件与确认性证据 | 悄悄丢弃失败记录或称任务级通用参数 |

测试使用**人工设计的反例 + 历史小型匿名化合法记录 + 冻结的新实验回放**；需要有确定 expected vs actual 和可读取的自动评估 JSON，未实际执行测试不得写 `passed=true`。

## 6. RES-07 交付门禁

只有 RES-06 至少完成**两个性质不同的任务/数据集的有效对照及局限分析**，并且在每个目标规则涉及的条件下有独立评测和成本来源，才开始把候选规则升格为正式 Skill。可以在此前写 `Skill Spec` 和离线黄金样例，但不得宣称“学习出了最优算法选择经验”。

建议目录：
```text
skills/rl-task-strategy/
  SKILL.md                 # 工作步骤、适用条件、拒绝/不确定输出
  references/
    task_profiles.md       # 已验证任务类型/数据定义
    rule_evidence.md       # 带来源版本的规则与反例
    evaluation_protocol.md # 匹配与复评
  tests/
    cases.json             # 人工反例和真实脱敏回放
```

**发布验收**：每条规则有证据与反例、所有 `SK-01..10` 通过、在未见过的独立任务/切分上不产生无依据肯定结论；不存在推荐时应输出下一最小可验证实验，而不是编造训练效果。Skill 文件不是后台自动优化器，也不可以代替用户作最终研究决策。
