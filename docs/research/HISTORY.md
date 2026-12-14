# 历史实验与计划变更（只读归档，不是当前执行指令）

> 冻结于 2026-12-14；当前任务请读 [FINQA_FULL_V1_RUNBOOK.md](FINQA_FULL_V1_RUNBOOK.md)，当前状态读 [TASK_BOARD.md](TASK_BOARD.md)。
> 历史计划被删除或改写时，原文可按 Git 的 `0c3afc882498ef689a0f972012cad5d0b8f0c879` 查看；**所有历史训练事实与成绩不因文档清理而改变**。

## 历史实验谱系与证据等级

| 记录 | 已报告事实 | 允许的结论 | 不能声称 |
|---|---|---|---|
| 2026-10 官方数据归档 | FinQA train=6,251，dev=883，test=1,147（历史 JSON/Parquet hash 见 [原始数据清单](../finqa/results/rl_dataset_manifest.json)） | 旧归档记载完整官方数据集存在 | 当前主机数据已与旧 SHA 一致 |
| 早期 32 题 Pilot | 小规模链路探索 | 训练/Reward/保存链路探索 | 正式全量训练 |
| 2026-12-04 六次短程配对 | 使用冻结 160 道训练题；GRPO/NGRPO × seeds 42/43/44，每条 16 Step；SFT Dev=275/883；六条 Step16 的 GRPO 正确数分别 283/291/299，NGRPO 为 284/302/297 | **160 题受控短程机制观察** | 用于定义全量数据上的最优参数或代表正式全量基线 |
| 2026-12-04 机制诊断 | GRPO 非零 Advantage 组 248/384、NGRPO 336/384；Step16 NGRPO−GRPO 平均 +0.38 个百分点 | NGRPO 在该实验里扩大了非零 Advantage 组覆盖 | 非零 Advantage 自动导致真实梯度或质量提升 |
| 2026-12-07 GRPO 100-Step 旧服务器快照 | 41/100、Step25 checkpoint，最终结束状态在当日快照未知 | 当时进度证据 | 旧服务器 100-Step 已完成 |
| 2026-12-14 新服务器 SFT 与 100-Step | SFT Dev=269/883；新 GRPO Step25/50/75/100 的正确数 285/290/312/314，100-Step 训练及 4 次独立 Dev 的内部运行均报告退出 0；外层队列收尾退出 2 | 该新服务器 Run 的已报告质量变化 | 与 12/04 SFT/Run 可自动合并；外层队列整体正常退出 |
| 2026-12-14 新服务器 16-Step HPO | 670 题筛选集；GRPO LR(2.5e-7/5e-7/1e-6) 正确数 211/210/224，NGRPO 216/216/197；Group Size(4/8) GRPO 204/225、NGRPO 204/205 | 小题池、单 Seed 的**探索性参数响应** | 最优配方、因果机制、跨数据泛化 |
| 2026-12-14 20 题差异 | GRPO 两次标注相同 LR 与 Group Size 4 的结果相差 20 题 | 历史配置与完整 Run Manifest 需复核 | 已证明这 20 题来自纯随机性 |

数据来源为历史 [TASK_BOARD@0c3afc8](https://github.com/sonneImmer/rl-training-toolkit/blob/0c3afc882498ef689a0f972012cad5d0b8f0c879/docs/research/TASK_BOARD.md) 和归档清单。服务器原始日志/Checkpoint/有效配置尚未在本 Git 分支形成能独立复算的完整证据。不能将 `server_reported` 自动升级为 `RUNTIME_VERIFIED`。

## 研究计划如何变化（便于后续研究者检查决策）

- **2026-11**：原始跨任务基准提出金融/数学/代码机制与质量/成本对照，重视诊断工具可靠性（历史 [原计划](https://github.com/sonneImmer/rl-training-toolkit/blob/0c3afc882498ef689a0f972012cad5d0b8f0c879/docs/BENCHMARK_RL_AGENT_EXECUTION_PLAN.md)）。
- **2026-12-01**：旧服务器重装后制定 R0–R5 门禁；历史 [恢复计划](https://github.com/sonneImmer/rl-training-toolkit/blob/0c3afc882498ef689a0f972012cad5d0b8f0c879/docs/REINSTALL_REBASELINE_PLAN_20261201.md) 已被当前 `FINQA_FULL_V1` 计划取代。
- **2026-12-03**：建立研究总控 H1～H5，原 `RES-05` 是**依据机制证据开展单变量消融**。
- **2026-12-04～08**：引入 HPO/Recipe/迁移的独立任务链；研究优先事项逐渐偏向选参，且没有充分解释为何将 160 题机制池用于较长基准/HPO。
- **2026-12-09**：基础镜像 + 容器内可回滚 Patch 重新明确；历史派生镜像只保留真实事实，见 [IMAGE_BASELINE](../../environment/IMAGE_BASELINE.md)。
- **2026-12-14**：根据用户决定，**不沿用旧 160 题基线**；改为从完整官方 FinQA train 重新构建 SFT-V1 与 GRPO/NGRPO 正式研究基线；HPO 仅在有机制证据和新批准后开展。新计划**尚未在 NPU 上执行**。

## 历史资料的边界

- 历史已报告结果、`docs/amlsim/`、`docs/finance_risk/`、`docs/finqa/results/`、现有代码/测试、Checkpoint 所在受控存储均应保留。
- 在最新分支移除的过期纯计划正文可通过上述固定 Git SHA 查看；**不是丢弃数据或抹除实验**。不要将这些旧方案复制为新的 Sol 待办。
- 旧服务器丢失的数据、真实镜像 Image ID、历史 Run 原始日志和脚本版本若缺证据就标 `UNVERIFIED`，不能编造。

## 2026-12-14 清理掉的过期纯计划（Git 历史中可恢复）

以下仅删除**当前工作树中的过时规划文字**；`0c3afc8` 提交仍保留其完整内容。它们不是实验数据、结果、代码或二进制模型：

- `docs/BENCHMARK_RL_AGENT_EXECUTION_PLAN.md`：2026-11 的 M0–M6 长期 Agent 执行方案，研究目标已并入当前总控。
- `docs/REINSTALL_REBASELINE_PLAN_20261201.md`：旧服务器重装 R0–R5 临时恢复方案，当前镜像与数据门禁已写入 FULL-V1。
- `docs/EXPERIMENT_MATRIX.md`：旧金融风控 E0–E3 规划，不是当前 RL 运行矩阵；旧真实结果保留在案例报告。
- `docs/DASHBOARD_FIVE_MODULES_AGENT_PLAN.md`、`docs/EXPERIMENT_UI_ARCHITECTURE.md`：2026-11/12 UI 改造计划，不能作为新实验的任务依赖。
- `docs/FINANCE_RISK_RL_PLANNING_BRIEF.md`、`docs/RL_CASE_STUDY_PLAN.md`、`docs/DEVELOPMENT_FLOW_SUMMARY.md`：已被研究总控和现有历史案例覆盖的旧讨论/流程草稿。

回看任一删除文件：`git show 0c3afc882498ef689a0f972012cad5d0b8f0c879:<file-path>`。若未来引用老技术细节，应**显式引用该固定历史提交**，不恢复其作为 Sol 的当前任务入口。
