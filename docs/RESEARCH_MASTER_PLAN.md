# 研究总控：任务与难度分层 RL 机制研究

> 当前版本：2026-12-15。**本文件只规定科研目标与阶段**，不给 Sol 下达运行命令。当前工程及跨任务执行见 [连续执行手册](research/SOL_CONTINUE.md)，旧 FinQA 见 [历史手册](research/FINQA_FULL_V1_RUNBOOK.md)；当前状态：[TASK_BOARD.md](research/TASK_BOARD.md)；旧计划演进和实验数字：[HISTORY.md](research/HISTORY.md)。

## 1. 研究问题

研究主问题：**在不同任务、不同初始难度下，GRPO/NGRPO 如何把可验证答案转化为 Reward/Advantage/真实参数更新，并在独立质量与计算成本上体现为怎样的效果？** 我们需要能够解释成功和失败的机制证据，不是寻找一次最佳 Dev 成绩。

- **H1 任务 × 数据**：FinQA 金融数值推理、GSM8K/MATH 数学推理、MBPP/APPS 代码生成的 Reward 结构、正确性验证和信号覆盖不同；不得直接平均跨任务 Accuracy。
- **H2 难度 × 信号**：冻结的 SFT 起点对题目的经验成功率及数据集固有难度，可能影响全对/全错/混合 Group、Reward 可区分性和非零 Advantage。
- **H3 算法 × 难度**：本仓库采用“虚拟最大 Reward”的 NGRPO，在全错组可能引入非零负 Advantage；要验证其是否进入真实 Actor Update，是否改善独立质量，不能预设其一定有效。
- **H4 机制 × 代价**：真实 KL/Clip/Ratio/Grad、Response Mask、Token/NPU 成本与独立效果的关系；不能用 Advantage 或 Grad Norm 单独替代真实机制结论。
- **H5 有条件复用**：只有跨 Seed、任务/数据集、独立评测和代价证据足够时，才能形成有限适用范围的训练建议；Recipe/Skill 暂非当前工作。

## 2. 统一任务范围与不做事项

正式目标按顺序：**FinQA → 数学 MATH（GSM8K 仅冒烟）→ 代码 MBPP/APPS（先通过隔离沙箱）**。2026-12-22 起，另列公开 UCI 台湾企业破产风险为应用验证扩展，独立于原三任务矩阵。扩展队列另含 UCI 信用卡违约、TAT-QA、ConvFinQA 与 AMLSim 合成反洗钱。遵循 [补充任务](research/SOL_CONTINUE.md) 的复用和预算要求。开发/诊断看板和 RL-Insight 仅提供真实证据，不替代训练实验。

**2026-12-14 研究重基线决定**：以官方 FinQA **完整 train 源集合 6,251**（实际去重/过滤后有效数另算）建立全新 `FINQA-SFT-V1`，再开展同起点 GRPO/NGRPO 比较。官方 dev 883 做开发期评测；官方 test 1,147 只在冻结的最终报告中使用。2026-12-04/14 的 160 题训练池、100-Step 与 HPO 属历史探索，不用其选参赢家作为新正式方案。

**不开展**无机制假设的 HPO 网格搜索、不把旧 160 题结果补丁式升级为新基线、不因 Dashboard/Recipe 未完成阻断基础实验。训练必须单独批准，当前只有数据审计。

## 3. 研究阶段：保留八个编号，缩减执行分叉

| 阶段 | 交付 |
|---|---|
| **RES-00** 实验资格 | 确认原始镜像/运行时可回滚 Patch、版本/Hash、统计语义与证据来源；校验不能以文档声称完成 |
| **RES-01** 数据与 Reward | 当前 `FINQA-FULL-DATA-01`：官方全量 train/dev/test 身份、有效样本数/唯一数/去重、**SFT 前静态难度**与 Verifier/Reward 黄金样例；自动推进到下一阶段 |
| **RES-02** SFT 基线 | `FINQA-SFT-V1`：从 Qwen3-8B Base 在有效全量 train 上重新训练；独立 Dev、checkpoint/采样覆盖/预算可追溯 |
| **RES-03** RL 对照 | `FINQA-RL-V1`：GRPO/NGRPO 同 SFT、同数据与评测；先 seed42 冒烟及受控基线，后确认 seed43/44；真实 Token/NPU 成本 |
| **RES-04** 机制解释 | `MECH-FINQA-01`：难度→Correctness→Reward→Advantage→真实 Actor Update→独立 Dev，分别列出证据与不能判断之处 |
| **RES-05** 单变量消融 | 仅在 RES-04 产生明确、可证伪瓶颈后，以匹配预算开展一项干预；HPO 暂缓，不先搜索赢家 |
| **RES-06** 跨数据验证 | 逐任务独立建立 SFT/Reward/Verifier 和正式对照，测试机制是否迁移 |
| **RES-07** 证据支持的规则 | 汇总成功/失败、限制与成本，完成未来 Skill/Recipe 证据验收（当前不执行） |

## 4. 原则与退出条件

- 区分 **Smoke、Pilot、Confirmatory、Ablation、Holdout**：1 Step 成功只证明链路；单 Seed 探索不证明优劣；同一训练轨迹的多个 Checkpoint 不是多个独立 Seed。
- 数据抽样范围、有效唯一样本数、训练覆盖、总 Token、Update 数与 NPU 耗时都是实验身份；“用了全量数据文件”≠“模型已遍历全部样本”。
- GRPO/NGRPO 保持相同任务 SFT checkpoint hash、Reward/Verifier/Prompt、训练样本版本、Seed 集合、独立 Dev 协议和可比预算；算法固有差异及开销分开报告。
- 冻结两条难度轴（数据集难度、起始 SFT 在单独校准样本上的成功率 `p0`），训练后不按动态表现改变主分析桶。校准样本与独立评测样本职责分离。
- 任何结论保存实际分子/分母、缺失与失败、原始数据指纹、Actor/成本来源；没有 Actor 数据不能把 Reward/Advantage 当梯度。
- 发现重复题、缺 Tokenizer 审计、Reward 测试或旧脚本不兼容时，Sol **必须先自主修复/核验**，不能只写“需要审计”就停止。无法安全修复的泄漏/Reward/镜像 Patch 错误、无合法空闲 NPU、超出 [Runbook](research/FINQA_FULL_V1_RUNBOOK.md) 已限定的实验与资源范围才 `HARD_BLOCK`；不得改用旧脚本绕过。

**研究工作按 [当前任务看板](research/TASK_BOARD.md) 的 CURRENT PHASE 自动推进，完成一个 Gate 不等于停止等用户指导；旧 FinQA 已冻结，当前按连续执行手册处理局部阻塞及结束条件。** 技术指标规范保留：[实验协议](research/EXPERIMENT_PROTOCOL.md) · [验收黄金样例](ACCEPTANCE_FIRST_EXECUTION_PLAN.md) · [环境基线](../environment/IMAGE_BASELINE.md)。未来 Skill 限制见 [SKILL_EVIDENCE_SPEC.md](research/SKILL_EVIDENCE_SPEC.md)。
