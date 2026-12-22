# 正式实验协议：FINQA-FULL-V1 → 跨任务机制验证

> 版本：2026-12-15；`SPECIFIED`，**不是 NPU 训练通过记录**。2026-12-22 后续任务按 [连续执行手册](SOL_CONTINUE.md) 推进，旧 FinQA 边界见 [FINQA_FULL_V1_RUNBOOK.md](FINQA_FULL_V1_RUNBOOK.md)，状态仅见 [TASK_BOARD.md](TASK_BOARD.md)，历史结果只读见 [HISTORY.md](HISTORY.md)。

## 1. 原研究假设与任务划分

研究的是**难度 × 算法 × 可观察训练机制 × 独立质量/成本**，不是一次性找到全局最优超参。

| 优先序 | 任务 | 已冻结要求 | 必须满足的风险门禁 |
|---|---|---|---|
| 1 | **FinQA 金融数值推理** | 完整官方 train、新建任务专属 SFT、程序/答案/证据 Verifier、GRPO/NGRPO 同起点对照 | 样本身份/去重、Reward 上界 4.0、训练与 Dev/Test 严格隔离 |
| 2 | GSM8K 冒烟 → **MATH 主实验** | 独立数学 SFT、难度与答案等价核验、同算法对照 | LaTeX/数学等价误判、MATH-500 与训练重复 |
| 3 | MBPP 冒烟 → **APPS 主实验** | 独立代码 SFT、单测 Reward、完整错误/超时身份 | **模型生成代码只能在已验收的禁网资源限制隔离沙箱运行** |

公开风控为 12 月 22 日新增应用验证，独立于原三任务研究。另排信用卡违约、TAT-QA、ConvFinQA 与 AMLSim 合成反洗钱验证，以 [连续执行手册](SOL_CONTINUE.md) 为准。不混用不同任务的 SFT，也不平均不同数据集的 Accuracy。

## 2. FinQA 官方数据与全量训练资格

仓库历史数据记录：[FinQA RL Manifest](../finqa/results/rl_dataset_manifest.json) / [SFT Manifest](../finqa/results/sft_dataset_manifest.json)：

- 官方**原始** train 6,251、dev 883、test 1,147；应核验真实来源 commit/Hash/许可并检查跨 split ID/题面/Prompt 的重复。过滤、去重后的 `clean_train_rows` 与实际训练覆盖分别记录；历史曾报告移除 1 条 train/dev 重复，不预设本机结果相同。
- 全量正式训练：所有**符合合法性/长度/Verifier 约束的 train 样本**都在正式训练候选池中；不可为了跟旧实验可比重新缩到 160 道。若过滤导致严重难度偏差，先报告并阻断，不静默更改分布。
- **新 SFT-V1 训练完成后、正式 RL 开始前**，为同一 SFT-V1 建立`p0` 标定：使用明确声明的训练侧/独立校准池，记录样本 ID、采样次数、SFT hash 与实际难度分桶。数据集固有难度与 SFT 经验成功率是**两条不同轴**，不可混用；分桶标签在正式 RL 前冻结。
- Dev **883**：只作为开发期独立评测与候选选择的既定集合。先前的完整 Dev 曾被观察，旧的“670 筛选/213 未见确认”资格不能自动继承。Test **1,147**：不得用于训练、Prompt/HPO 选择或反复查询；仅在最终模型与分析方案冻结后报告。

## 3. 每次训练与评测的身份

正式 Run 只有具备下列所有字段才能声称同条件对照：`official_source_revision, data_sha, clean_train_rows, unique_sample_ids, SFT_checkpoint_hash, tokenizer_hash, prompt_hash, reward_id/version/range, verifier_version, algorithm_impl_SHA, image_ID, verl_SHA, patch_list/check/restore, seed, resolved_config, rollout_sampling_order, seen_unique_prompts, repeated_prompts, generated_tokens, actor_updates, npu_hours, checkpoint_SHA, independent_dev_predictions, exit_codes`。

现有 `tools/finqa/run_finqa_sft.sh` 默认 50 Step、`tools/finqa/run_finqa_grpo.sh` 默认 `lr=5e-7`、`rollout.n=4`、`save_freq=-1`，**不能直接声称符合全量训练和保存/独立评测要求**。执行者先实测版本、修复入口并通过测试，不能只改文档或猜测命令行环境变量生效。

## 4. 执行顺序与门禁

| 阶段 | 输入 | 通过条件 | 失败时 |
|---|---|---|---|
| `FINQA-FULL-DATA-01` | 官方 train/dev/test + Verifier | 源码/版本/行数/唯一题与跨 split 去重、**SFT 前静态难度**、Reward 上界 + 真实 Hash/退出码 | 待补检查/一条完整重复应自行修复，仅无法安全修复才 `HARD_BLOCK` |
| `FINQA-SFT-V1` | Qwen3-8B Base + clean train | 同一新 SFT Checkpoint 与 tokenizer 哈希、独立 Dev 每题记录、真实训练覆盖、可恢复 checkpoint、批准的资源预算 | 不继承旧 SFT/50-Step 当全量 |
| `FINQA-RL-SMOKE-V1` | 新 SFT-V1 + 同数据/Reward | GRPO/NGRPO 各 1-Step 通过、NGRPO 最大 Reward=4.0、可回滚 Patch、可复算 Group/Reward/Advantage、真退出码 | `BLOCKED`，不开始正式长训练 |
| `FINQA-RL-V1` | 冻结实验配置 + 当前有限自主执行包络内资源可用 | seed 42 两算法匹配训练覆盖、Update/Token 双预算、相同 Dev 评测点、检查点/原始日志 | 不依据单条最高 Dev 选参 |
| `FINQA-RL-SEEDS` | seed 42 可信 Run | seed43、44 同起点配对的差异/失败/分桶/成本，可核查证据 | `INCONCLUSIVE`，不自动增加 Seed |
| `MECH-FINQA-01` | 分层 Rollout + Actor（若有）+ Dev | 每层 Group 信号到真实更新、质量及代价的证据/反例/缺失 | 无 Actor 证据标 `not_recorded`，不可强因果 |

**2026-12-15 执行授权修订**：Sol 在 [Runbook §0](FINQA_FULL_V1_RUNBOOK.md) 规定的有限范围内，**阶段 PASS 后自动推进** DATA → 预检 → 一遍 SFT → 双算法 Smoke → 三 Seed 配对实验 → 机制报告；**不需要每个阶段重复向用户索取操作指导**。每条训练仍必须预先冻结实际覆盖/Token/NPU 预算并确认本机既有合法空闲资源；无权限/资源或无法安全修复的门禁才 `HARD_BLOCK`。这不是新增 HPO、购买云资源或无限运行授权。单次 `Smoke` 不等于算法对照结果。

## 5. 预注册分析与统计

- 质量：Base → 新任务 SFT → GRPO/NGRPO 各 Checkpoint，在**同一 Dev 883** 上逐题正确数、程序/证据有效率、格式错误率；不能把训练 Reward 代替独立正确率。
- 学习信号：可靠 Group 身份下分别计算全对/全错/混合正确性、Reward Informative Group Rate、**真实记录的** Nonzero Advantage Group Rate；缺数据保留分子/分母、来源、缺失原因。
- Actor：有来源的 PG Loss、Ratio、Policy Clip、KL、Mask、Grad/Update ID 才能讨论真实更新。全局 Grad Norm 不是按题目难度的梯度。
- 效率：按训练 Update 数与实际生成 Token/NPU 时间**双口径**比较。相同 Step 不保证等成本，尤其 Group Size 不同；不可让训练停止规则因算法而偷偷不同。
- 跨 Seed：预注册 seed 42/43/44 的配对方式、实验失败纳入和组间差异报告；3 Seed 不保证统计显著。相邻 Checkpoint 不是独立 Seed。
- 不得把同一测试集重复用于调参与最终证明；如研究需要新确认集合，必须证明它未被历史搜索/选择使用。

## 6. HPO、单变量实验和 Recipe 的正确位置

**暂停 `HPO-01/HPO-TRIAL-01/HPO-02`，历史 HPO 结果仅存档。** 先让 `MECH-FINQA-01` 回答“哪些难度层产生学习信号、是否进入更新、是否改善质量、消耗多少资源”；只有存在明确且可证伪的瓶颈，才允许 **RES-05 单变量消融**（固定其他变量与匹配预算），不能同时改 LR、Group Size、训练池或 Reward 后归因。

未来才做 MATH/代码跨任务复验、同任务新数据集迁移和带证据边界的 [Training Recipe / Skill](SKILL_EVIDENCE_SPEC.md)；不得使用未通过沙箱的执行型代码 Reward。

**当前结果与研究方法版本不能混合**：12/04 的旧 SFT Dev=275/883、12/14 新 SFT Dev=269/883 并非同一不可变起点；历史 160 题训练、16-Step HPO、100-Step 曲线不计入 `FINQA-FULL-V1` 的正式结果。
