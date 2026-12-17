# NGRPO-MECH-02：格式失效与初始更新机制归因（Sol 当前新任务）

> 建立：2026-12-17。**SPECIFIED / NOT_RUN**。本任务是 [NGRPO-FAILURE-01](NGRPO_FAILURE_01.md) 的下一步，前者的 Step156 评测修复和日志复算**已完成，不要重复**。
> 唯一进度入口：[TASK_BOARD.md](TASK_BOARD.md)；长期科学问题：[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)；已报告证据：[诊断总结](../../artifacts/finqa-full-v1/ngrpo_failure_01_summary.md)、[逐步指标](../../artifacts/finqa-full-v1/ngrpo_failure_01_metrics.json)、[配置对照](../../artifacts/finqa-full-v1/ngrpo_failure_01_config_diff.json)。
>
> **本次授权范围**：Sol 自主阅读**服务器现有的**训练、Rollout、评测、Checkpoint/Actor 日志，编写只读解析脚本/单测，产出脱敏可验证的研究证据；A/B 完成后，若现有证据仍不能回答 C 且有**已授权空闲** NPU，可以仅对固定 SFT Checkpoint 做一批**只推理、不更新权重**的小规模采样（最多 64 个训练侧 Prompt × 每题 4 个样本 = 256 个生成）。不可延长旧 NGRPO 20h 训练预算、复训 SFT/RL、启动新 Seed/HPO、更改 Reward、模型权重、数据划分、采样参数、原始评测结果或运行时算法。
>
> **阶段状态转移**：`A_RAW_OUTPUT → B_FIRST_UPDATES → C_SFT_SAMPLING_IF_NEEDED → SYNTHESIS → COMPLETE`。每一步结束**自动进入下一项**；材料缺失或无空闲推理资源则标 `UNAVAILABLE` 并继续能做的分析，不因“还要审计”停工；只有权限/安全/预算的真实问题才 `HARD_BLOCK`。完成此任务后停止**新增训练**，提交结论和下一次需研究者决定的事项。

## 0. 现有证据（不可重做已完成事项）

- FinQA clean Train **6,250**；新 SFT Dev 严格正确 **403/883**；GRPO Seed42 625/625 Step，最终 **401/883**。
- NGRPO Seed42 Step156 **独立 Dev 重新评测 exit0**：严格正确 **115/883**、严格格式有效 **251/883**、程序执行正确 **626/883**、答案正确 **403/883**、256-token 封顶 **257/883**；**275 条**执行/答案/一致性正确但格式不合规。**不能把执行正确 626 条等价为严格正确**。
- 两算法的起点 SFT 权重清单、主要补丁 SHA、前 173 Step 输入题目集合已对照；NGRPO 已用完 20h，最后完整 Actor 步为 172。实际运行时 Reward 源文件 SHA **未在原 Run 独立存档**，不可事后假称已验证。
- 最初第 1 Step 两算法训练采样均 **0/40 严格格式有效**，但 NGRPO 第 1 Step 为 **40/40 负 Advantage**；GRPO 随后恢复格式，NGRPO 长期失效。当前**只证明相关性，不证明负 Advantage 是原因**。
- GitHub `ngrpo_failure_01_metrics.json` 已包含每步聚合、Entropy/KL/PG/Grad/Clip 与结构化匿名示例；**新任务必须使用服务器原始文本和原运行证据补足因果链，不能把旧聚合结果再写一遍。**

## A. P0 — 原始输出与严格格式解析差异：直接定位“错误在哪里”

1. **只读**读取旧 GRPO/NGRPO Step **1、2、4、5、8、16、32、64、128、156** 的原始生成与相关输出事件，以及 NGRPO Step156 Dev 的 **275 条语义满足但格式失败** 的原始预测（本机受控路径；不可提交含原始财报的全文）。选定相同 Prompt ID/UID 的代表性配对，**既要有失败样本，也要有 GRPO 恢复成功样本**；不能只挑奇特案例。
2. 保留模型产物三个不同层次（如果日志支持）：**原始 response token IDs / 特殊 token 与 stop reason**、**vLLM/agent loop 解码后的 `response_text`**、**Reward/Verifier 实际接收的字符串**；对不上就标 `not_recorded`。额外记录：chat template、`/no_think`、`<think>`、`End: FINQA_END`、`include_stop_str_in_output`、是否达 256 token、原始非空行数/顺序/末尾内容。
3. 使用**当时实际运行的 parser 版本**按源码逐条复算 `format_valid` / `Program` / `execution_correct` / `answer_correct` / `answer_consistent`，区分**格式不合规**与**解析器/中间层显示不一致**；当前仓库 `finqa_program.py::parse_output` 是四行严格判断，还应记录原始输出是否存在隐藏换行、特殊字符、尾部杂文或停止串。**不得以放宽评测规则来“提升模型正确率”**。
4. 报告 **Dev 275 条异常的分类计数**（同一行允许多个错误原因，逐原因分母明确；并另给互斥主因分类），至少分为：多/少行、行序错误、前后赘文或思维块、终止符缺失/重复、无 Program、超长截断、特殊 token/解码差异、其它。给每一类数量、占比、可追溯匿名样本哈希；每类至多几条**脱敏**示例保留必要特殊 token 形态和行界标识，不泄漏问题、答案、报告内容。
5. **特别说明 Step1 GRPO 与 NGRPO 均 0/40 格式有效**的确切解析失败原因：现有匿名结构看似均包含四个行标记，并不证明格式正确；必须结合真实 `repr`/字符层次与实际输入 parser 的字符串解释为什么。能精确定位则提交黄金单测；如旧运行时原始字符串缺失，明确写 `UNVERIFIED`，不能依据外观编造。

**A 交付**：`artifacts/finqa-full-v1/ngrpo_mech_02_format_audit.json`，含样本分母、互斥分类计数、实际 parser/stop 版本身份、前后文本差异类型、样本原始证据哈希与服务器受控路径（对外仅匿名引用），以及最少一张说明“原始文本→解析判定→真实 Reward 分支”的表。

## B. P0 — 最初更新前后：Reward → Advantage → Actor → 下一批生成

1. 按 Seed42 实际已记录的时间轴，关联 GRPO/NGRPO **第1～8 Step** 的 `input Prompt IDs`、各组 4 个 rollout、`reward_reason` + Reward、`advantage`、更新发生与否、PG/Ratio/Clip/KL/Grad/Entropy、下一 Step 的格式/Program/长度统计；可追加 9～16 Step 作为对照，不需要新训练。
2. 明确**第 1 Step rollout 是首次 Actor 更新之前产生**，第 2 Step rollout 的参数版本（是否实际已加载第 1 步更新后的权重）必须由训练日志和运行框架状态核验；若存在异步更新/权重广播滞后，不能当成直接前后因果证据。
3. 对 Step1 **同一 Prompt ID 的所有 rollout**，复算奖励组成、虚拟最大 Reward=4.0 的归一化、`response_mask` 覆盖、Advantage 符号与值；比较 GRPO 的真实非零 Advantage 条数，明确 `40/40` 全负与真实 Actor loss/clip/grad 的证据关系。记录当时运行时实际 Reward 文件身份为 `UNKNOWN` 或可由当时不可变日志证实的 SHA，**绝不能仅用现在磁盘上的文件 SHA 回填过去**。
4. 至少输出一个**时间线对照**：`Step 1 生效的模型版本→Rollout/Reward/Advantage→真实 Actor 更新完成事件→权重同步事件（若有）→Step2 生成及后续格式率变化`。例如：NGRPO 从 Step2 出现缺 Program、Step4 已有 14/40 到达上限；GRPO Step8 为 40/40 格式有效。区分观测事实、推测机制与缺失证据。
5. 如果没有存储真实逐 token/update 的记录，则明确 `per_sample_gradient=not_recorded`，**禁止反推“每条负 Advantage 直接导致参数朝某方向更新”**；允许给出聚合层可信机制分析和下一次**最小**诊断实验需求，但**不得在本任务擅自执行新训练**。

**B 交付**：`artifacts/finqa-full-v1/ngrpo_mech_02_first_updates.json`；至少有 Step1–8 两算法各自的模型/更新身份、Prompt 数量、Reward 分类、Advantage、真实 Actor 指标、输出质量、时间与未记录字段；加一个标注 `OBSERVED / INFERRED / UNKNOWN` 的机制时间线。

## C. P1 — 冻结 SFT 的训练采样对照（条件执行、只有推理）

**先检查 A/B 的原始日志是否已包含**训练开始前 / GRPO Step1 / NGRPO Step1 可归属 SFT-V1 权重的生成。若能回答“原始 SFT 在训练采样政策下是否已经有大量格式问题”，**不再重复推理**。

若仍不足且确认资源合法空闲，可：

1. 只加载不变的 **SFT-V1 Checkpoint SHA**，使用**原 Seed42 第1批相同的 10 个 Prompt**优先（如有理由可扩到**最多64个**固定 train Prompt），与两条 RL Run 训练 Rollout **同一 chat template / stop / temperature / top_p / max_response_tokens=256 /采样实现**，每题最多 4 次；**总共最多256条新生成**，不能偷换为 Dev 来提高分数。
2. 记录推理运行的指令、模型/输入/Tokenizer/运行时 Patch SHA、采样设置/seed、Token、NPU-device-hours、真实退出码和失败。**只推理、无 optimizer、无 checkpoint 写入、无新训练**；不把新抽样当独立正式算法实验。
3. 对固定 Prompt 的原 SFT 生成，与 GRPO/NGRPO 第1批 Rollout 及 Step2–8 演变作**定性与数量对照**：四行严格格式有效率、Program、正确性、长度封顶、stop reason；不要因为生成不同就断言初始权重不一致。
4. 如果模型无法安全加载、资源不可用或日志已经足够，写 `SKIPPED_WITH_REASON`，并**继续合成报告**，不硬等用户指令或让这个可选项阻塞 A/B。

**C 交付**：`artifacts/finqa-full-v1/ngrpo_mech_02_sft_sampling.json`（可以是 `SKIPPED_WITH_REASON`，不得虚构运行结果）。

## D. P0 — 整体归因和可证伪的下一步（不得自动开跑）

提交 `artifacts/finqa-full-v1/ngrpo_mech_02_report.md`，必须逐条明确：

- **已经确定**：NGRPO Step156 Dev 严格正确 115/883、格式有效 251/883；275 条语义满足但格式错误。Step1 两者格式 0/40；NGRPO 后续高概率封顶、GRPO 恢复格式。所有数字引用有来源。
- **支持/反对格式问题主导的证据**：将语义有效率与四行严格率分开，说明真实失败形态以及 parser vs 生成器责任边界；不能用“放宽规则后更高分”替换正式评测。
- **机制链条证据等级**：是否存在可验证的首次 Actor 更新→权重更新生效→生成分布变化时序；负 Advantage 与退化之间是相关性、还是获得了进一步因果证据。把训练采样 / Dev 贪心解码差异单独列为混杂因素。
- **仍未查明**：精确原运行时 Reward Hash、逐样本梯度等若缺失写 `UNKNOWN`；若确实存在异常延迟而无法由长度解释，可提出性能后续问题但不插队新增长期实验。
- **明确下一次科学决策**：如果原因仍不确定，只提出**一个最小、可证伪的下一步机制实验**，写清变量、对照、预算估计和预期能区分的解释；**不执行**。若足以解释，则不无谓新增训练。
- 任务状态只可为 `COMPLETE_WITH_EVIDENCE`、`INCONCLUSIVE_WITH_EVIDENCE`、`HARD_BLOCK_WITH_REASON`，不得写“需要进一步分析”后无产物结束；并更新 TASK_BOARD 的结果与链接、保留历史日志不可覆盖。

## 执行边界和交接格式

- 当前**只做 A→B→（必要时 C）→D**。检查/脚本修复无需用户逐步指挥；不进行新 SFT、RL、HPO、Seed43/44、算法改写、Dev/Test 新选择、追加训练预算或重复已有 883-Dev 评测。
- 真实原始文本/Prompt、Checkpoint、完整 Rollout、内网路径、密钥、机密数据留在服务器；Git 只收小型脱敏汇总与 SHA/样本匿名标识。不可以凭借 GitHub 里的聚合指标假装看到了服务器原始文本。
- 先记录 `git status` 和运行资产位置；保留未提交修改与原始 Run 的目录，脚本在独立命名空间运行；退出码/Hash/缺失项要写清。
- 每完成一个任务子步骤后直接下一步；缺日志也要写可检查的 `not_recorded` 并继续。**任务不是“等待人工给下一条命令”，而是将能核对的证据收齐并交付报告**。
