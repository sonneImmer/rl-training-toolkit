# NGRPO-FAILURE-01：Seed 42 输出异常诊断与受控恢复（Sol 立即执行）

> **历史任务状态：COMPLETED（2026-12-17，Git 提交 `1540ac3`）**。Step156 独立 Dev 评测已修复且 exit0，诊断统计和配置对照已经提交。此文件后续的“立即执行”说明是**当时历史执行方案**，不是当前待办。当前唯一新任务是 [NGRPO-MECH-02](NGRPO_MECH_02.md)（格式原始文本、首次 Actor 更新与小规模 SFT 推理对照），**禁止重复已经完成的评测与审计**。
>
> **执行顺序与权限**：本文是 [FINQA_FULL_V1_RUNBOOK.md](FINQA_FULL_V1_RUNBOOK.md) 在 `RL-SEED42` 异常时的专项执行页；[TASK_BOARD.md](TASK_BOARD.md) 只维护当前状态。Sol **直接按顺序完成诊断、修复评测、生成研究报告**，不需要为普通工程检查再次询问用户；真正需要扩大训练预算、修改算法/Reward/实验设计时须 `HARD_BLOCK` 并说明原因。

## 0. 已证实信息与未证实假设

来自 [2026-12-17 最新服务器日志摘要](../../artifacts/finqa-full-v1/seed42_progress_20261217.md)，这些是 **Sol 报告的服务器运行事实**，GitHub 尚未同步原始 Rollout/Checkpoint/完整 Run Manifest：

| 对象 | 已记录事实 |
|---|---|
| 新 SFT-V1 | 391 Step、clean train 唯一 6,250 题，Dev 403/883 |
| GRPO seed42 | 625/625 Step；Step156/312/468/625 Dev 398/400/396/401 |
| NGRPO seed42 | 20h 超时，outer exit 124；最后完整 Actor Update 在 Step172 |
| NGRPO Step156 | Checkpoint 已保存；**独立 Dev 评测因容器相对挂载路径错误退出 1，模型质量仍未知** |
| NGRPO Rollout | 已落盘 6,920 条：5,513 缺 Program、1,406 格式无效、仅 1 完整正确；抽样范围必须由原始数据核对 |
| NGRPO Step150–172 | 单步 446.52 秒、生成 423.68 秒（中位数）；**97.5%** 到达 256 response Token 上限（该值**仅限后段**） |

**尚无依据断定**：NGRPO 的训练质量已崩溃、NGRPO 算法必然不稳定、NGRPO 劣于 GRPO、失败源于负 Advantage、模型用了错误的 SFT、Reward 实际工作不正常。尤其不能把训练 Rollout 的 `1/6920` 直接与 SFT 的 Dev `403/883` 当作同协议正确率比较。

## 1. P0：修复现有 Step156 独立 Dev 评测（先执行，不重训）

1. 在服务器上定位原 NGRPO 运行目录与**已经存在的 Step156 checkpoint**、原评测运行目录和先前失败日志；禁止删除/覆盖原目录，先记录绝对路径、文件存在性、checkpoint hash 和运行身份。
2. 复现原评测脚本/容器参数，明确记录：宿主挂载源、容器内目标、当前工作目录、模型在容器内实际路径以及**相对路径在哪一步解析失败**。使用经过预检的**绝对宿主路径与绝对容器路径**修复传参；允许修改评测启动器并增加路径存在性检查。**不得改变 checkpoint、Dev 883、prompt/template、解码配置、Verifier、Reward 或解析评分口径**。
3. 使用与 SFT/GRPO 原先相同的**独立、确定性 Dev 883 协议**重新评测 Step156；只重跑这个失败的评测工作，不重训 NGRPO，不碰官方 Test 1,147。
4. 保存真实命令/exit code、模型及 checkpoint SHA、评测 resolved config、逐题预测/解析正确性和汇总 `x/883`；逐题预测保存在服务器受控路径，不上传原始文本到 Git。
5. 若评测再次失败，Sol 在不改变评价口径前提下**最多自行修复两次**；若仍失败，标 `EVAL_UNAVAILABLE`，但**继续步骤 2、3 的离线诊断与能完成的报告**，不以单个评测任务失败使整个分析停工。

**关键输出**：`step156_dev_correct`（仅成功时）、`eval_status`、`eval_command_exit`、评测配置哈希及错误归因。

## 2. P0：还原异常开始的时间与分类（先使用原始日志，零新训练）

从已保存的 GRPO/NGRPO `train.log`、`rollouts`、`run_manifest`、resolved Hydra 配置中**按实际 Step 与 UID**汇总，不能从累计总数猜测每一步：

- **Step 曲线**：至少按 1–16、17–32、33–64、65–128、129–156、157–172 分段；如果数据不完整，标出每段实际可核查的 Step 范围、Rollout 条数与缺失情况。
- **生成格式**：有 Program、四行严格格式有效、解析成功、可执行、完整正确、含终止符 `FINQA_END`、到达 256 Token 上限、生成/截断后长度分布。对缺 Program 与格式无效按照真实 Reward 分支顺序划分互斥类别，不误认为独立失败原因可直接相加。
- **训练信号**：实际 Reward 分布和 `reward_reason`（特别是 `missing_program=-4`、`invalid_output_format=-3.5`）、全错/全对/混合 Group、非零 Advantage 与符号、可用的 Actor Loss/Ratio/Clip/KL/Grad、生成 Token 与时延；**没有记录就写 `not_recorded`**，不要根据 Reward 推导真实梯度。
- **两算法同阶段对照**：在可对齐的 Step 或唯一 Prompt 覆盖范围内比较 GRPO/NGRPO；特别抽取各自第 1/16/32/64/128/156 Step 的**匿名/脱敏**原始生成片段（真实完整输出只留服务器），以分辨“一开始就有格式故障”与“随训练逐步退化”。不同采样配置须注明不可比。
- **计数一致性**：6,920 条 Rollout 恰好为 `173 × 40`，但最后 Actor 日志在 Step172；核查它是否包括**Step173 已生成但未完成更新**。必须依据实际 Step ID 和文件偏移验证，不将推算当事实。

记录首个异常出现的 Step，以及是逐渐变化还是从第一批开始。如果部分日志不在本 Git 仓库，**直接在服务器读既有目录**，不要要求用户粘贴数千行输出。

## 3. P0：核查“同一 SFT/相同配置”是否真正成立

基于**服务器真实 resolved config/Manifest，而非 Git 旧脚本默认值**，对照两条 seed42 Run：

- SFT Checkpoint SHA / tokenizer / system+user prompt / `/no_think`、FinQA agent loop stop `End: FINQA_END`、`include_stop_str_in_output`、response 256、temperature/top_p/rollout.n、有效 prompt batch 和数据/样本顺序；
- Reward/Verifier 版本和实际文件 SHA、`max_reward=4.0` 是否真实传入 NGRPO、`add_max_reward_num`、GRPO/NGRPO advantage 实现源 SHA、KL/Clip/LR/optimizer/scheduler、实际 torch/verl/vLLM/原始镜像及运行时 Patch 身份；
- 解析器 `parse_output` 对**模型实际原始文本**的判定是否合理；是否因终止符/特殊 token/response truncation/推理标签而误判 `missing_program` 或 `invalid_output_format`；
- 区分`train_sample_policy`（temperature=1.0、top_p=0.95 之类）与 `dev_eval_policy` 的确定性模式；若两者差异大，**允许用原有 SFT-V1 在至多 64 道固定 train Prompt 上做最多 4 次/题的小样本推理对照**，只读 inference、单次受限资源，不更新权重，保留相同采样协议；必须在已有许可/空闲资源内执行，并写明额外生成 Token 消耗。

输出逐字段 `MATCH / DIFFERENT_EXPECTED / DIFFERENT_UNEXPECTED / UNKNOWN`；只有确认差异确实影响实验资格，才进行工程修复。**不得为提升正确率偷偷更改 reward、`max_reward`、温度、group size、学习率、max_response_length 或算法定义**。

## 4. 性能与超时单独归因

- `exit=124` 首先意味着触发了外层超时限制，**不证明**训练代码崩溃、死锁或 NPU 不足。
- Step150–172 的 423.68 秒生成 / 446.52 秒全步中位值说明后段时间主要花在生成上。把耗时与达到 256 Token 上限的比例做同 Step 对齐，检查是否因回答变长拖慢；不宣称已证明因果。
- 用真实日志记录达到该长度上限比例随 Step 的变化，并估算**剩余到既定 625 Step** 在现有配置下是否可能超过此前冻结的实际运行时间/资源上限。**不能自动延长 20h 超时**，不能开一个新的 625-Step 训练“再试试”。
- 如需修改挂载路径、日志采集或可恢复 checkpoint 读取，可按现有规则自主修复并测；如恢复训练会超过既定预算或需改变科学配方，记录为 `NEEDS_NEW_RESEARCH_DECISION`，**继续完成现有数据机制分析**，不以此直接扩大算力消耗。

## 5. 诊断后的状态转移（必须按证据，而不是猜想）

| 结论状态 | Sol 自主执行动作 | 不允许 |
|---|---|---|
| `EVAL_FIXED`：只是评测挂载失败，模型独立 Dev 未明显退化 | 继续时间序列与配置对照；依据实际 Reward/Token/预算评估能否恢复**原 Checkpoint、原 Seed、原冻结配置**，不自动假定训练健康 | 仅因一次 Dev 不低就宣称 NGRPO 有效 |
| `CONFIG_MISMATCH`：模型/数据/Reward/算法/停止符等身份不符 | **修复可验证的工程错误并通过单测/短 Smoke**；将历史 Run 标为不可直接配对，保存原因；如必须重跑整条 Run 或新用 20h 预算，则`NEEDS_NEW_RESEARCH_DECISION`，不私自消费算力 | 静默重启并把修正后的结果拼接成同一次实验 |
| `TRAINING_DEGENERATION`：同起点可比且按 Step 出现持续格式/长度恶化 | 停止恢复坏轨迹；完成基于现有日志/Checkpoint 的机制与失败报告，**不自动跑 Seed43/44 重复明显失败配方** | 立即改学习率/Reward/算法去试赢家 |
| `EVAL_UNAVAILABLE` 或 `ROOT_CAUSE_UNKNOWN` | 保存失败证据、完成可完成的离线机制分析并报告 `INCONCLUSIVE`；无权限/无法可靠评测则阻断进一步训练 | 写成“NGRPO 必然不稳定”；重复无效 20h 实验 |
| `REPAIR_VERIFIED` 且原先继续预算仍有效 | 仅对**原 Seed42 原 Run**从已验证可恢复 checkpoint 继续未完成部分，不从零开始，不改变配方，不超过**原有总预算/既定一遍样本上限**；恢复尝试≤2，清楚区分中断前后配置/实际时长；通过后才按原 Runbook 的 Seed43/44 条件执行 | 重置总运行时长限制、改超参/扩大学习任务 |
| `MECHANISM_REPORT_COMPLETE`（无法形成可信配对） | 将已完成 SFT/GRPO 与 NGRPO 失败作为**不完整对照**归档，给出实际观察、根因证据、下一次所需科研决策；停止该算法配对新增训练 | 把 GRPO 单独完成解释为算法胜出 |

**当修复、评测或分析需要调用工具时，Sol 直接执行，不需请求下一条聊天指令。** 但用户授权的有限实验范围**没有因为本诊断页而增加**；历史 20h 不等于允许重来一次 20h。

## 6. 交付物、证据分级与停工条件

在 `artifacts/finqa-full-v1/` 新增**脱敏**：
- `ngrpo_failure_01_summary.md`：确定性评测结果/失败、按 Step 异常起点、可能原因**证据等级**、与 GRPO 比较、结论和必要的后续决策；
- `ngrpo_failure_01_metrics.json`：每段真实样本数、缺失率、长输出率、`reward_reason`/Advantage/可用 Actor 指标、评测正确数（成功时）和成本；
- `ngrpo_failure_01_config_diff.json`：两次 Run 的关键字段一致性与来源 Hash（必要时服务器私有原始路径以不敏感引用代替）。
- 更新 `TASK_BOARD.md` 的 `CURRENT PHASE`、状态与证据链接。保留现有 Seed42 摘要不改写历史。

**能修复的评测挂载、分析工具和静态配置缺陷必须由 Sol 自主解决；只有不可访问的服务器资产、资源权限、无法安全恢复的环境/数据以及超出旧预算或改变研究方案的操作才要硬阻断。** 没有本地原始日志时按 `UNVERIFIED` 明确说明，不能把 GitHub 汇总当作已经复算的证据。

**这份任务的终点是诊断与报告、或在既有预算内真正可恢复后完成原 Seed42 配对；不是“还需要调查”四个字。**
