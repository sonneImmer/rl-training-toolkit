# 2026-12-01 服务器重装后：从零重建 RL 实验基线与可验证结果

> **2026-12-03 研究主线重组：** 统一研究总入口为 [RESEARCH_MASTER_PLAN.md](RESEARCH_MASTER_PLAN.md)，全局任务状态/依赖唯一入口为 [research/TASK_BOARD.md](research/TASK_BOARD.md)。本文件保留其原专项任务/技术细节和历史事实；当研究优先序/完成状态与总控冲突时，以总控、任务看板和实际验证证据为准。当前新服务器训练仍未在此轮复验，R0–R5 仍为恢复硬门禁。


> 状态：**新环境执行计划，不代表服务器已恢复/新模型已训练**  
> 适用：8 × Ascend 910B3、Qwen3-8B、verl；实际驱动、CANN、镜像、模型、网络接口必须在新服务器重新盘点。  
> Agent 入口：[AGENTS.md](../AGENTS.md)；专项：[A/B/D/E 执行清单](ABDE_AGENT_EXECUTION_CHECKLIST.md)、[跨任务基准总计划](BENCHMARK_RL_AGENT_EXECUTION_PLAN.md)。  
> 历史归档一致性审计：[2026-12-01 归档验证记录](verification/ARCHIVED_BASELINE_AUDIT_20261201.md)。

> **实施时的验收补充：** 任何 R0–R5 通过结论必须遵守 [Acceptance-First v2](ACCEPTANCE_FIRST_EXECUTION_PLAN.md) 的预期—实际—失败—证据格式；旧报告仅为归档一致性，不算新机器 RUNTIME_VERIFIED。

## 0. 最重要的结论：旧环境与新环境必须断开身份

用户报告服务器已重装，之前的实验目录和原始记录消失。本计划**不假定**原模型、镜像、Docker 数据卷、HCCL 接口、训练集、Checkpoint 或原始 Rollout 仍存在。先排查原数据卷、共享盘、对象存储及备份中是否有剩余资产；**不要格式化/覆盖任何可能存有旧证据的分区**。

GitHub 仍有：代码、补丁、训练启动脚本、部分数据清单、历史 AMLSim/FinQA 统计文件与报告。GitHub **没有**：旧训练完整日志与 Rollout、模型权重、Docker 镜像、原始 FinQA Parquet、旧 Checkpoint、完整 RL-Insight 时序数据库。因此：
- **Verified Archived**：仅代表 Git 中归档 JSON 的算术和相互引用核验；不是原始服务器的独立复核。
- **Rebuilt / Hash Verified**：新环境资产 SHA、源码版本/依赖/镜像验收通过。
- **Runtime Smoke Passed**：在真实 910B3 上实际执行 NPU 1-step/小样本，保留日志与 Exit Code。
- **Independent Evaluation**：固定未参与训练调参的外部评测，从可追溯新 Checkpoint 生成。
- **Replicated**：多 seed、预注册指标、相同预算、版本可追溯且报告均值/方差/失败。

不允许将旧的 99%+ 评测写成“服务器重装后的最新训练结果”。

## 1. 可以现在核验的 GitHub 历史证据

对 `docs/amlsim/results/algorithm_comparison_20261112/comparison.json` 和三份 `*_step150_metrics.json` 已从 GitHub 重新读取并执行 **30 项 JSON 一致性检查：PASS 30/30**（混淆矩阵总数、Accuracy/Precision/Recall/F1 与汇总报告的一致性、样本数和 Step 数）。

| 归档运行 | 150 Step / 800 条同合成规则分布测试 | FP/FN | 低信息 Group | 原运行状态 |
|---|---:|---:|---:|---|
| GRPO | Risk Accuracy 99.750% | 2 / 0 | 97.54% | `completed_with_errors` |
| NGRPO | Risk Accuracy 99.875% | 1 / 0 | 98.25% | `completed_with_errors` |
| PPO/GAE | Risk Accuracy 100.000% | 0 / 0 | 95.00% | `completed_with_errors` |

此审计不具备旧原始 Parquet、checkpoint、模型推理或 NPU 的核验能力。旧合成数据过于容易，不用它评选“最佳算法”。

可独立复核：`python3 tools/verify_archived_evidence.py --output /secure/local/evidence_audit.json`。工具**默认只验证 Git 归档 JSON**；如提供本地数据才加验其字节 SHA：
`python3 tools/verify_archived_evidence.py --amlsim-test /data/amlsim/test.parquet --finqa-rl-dir /data/finqa_rl --output /secure/local/full_audit.json`。

Git 中的 FinQA 旧清单只证明当时记载：train/dev/test 6251/883/1147，Reward `finqa_execution_answer_evidence_v2`，范围 [-4,4]，并保存旧 SHA。原始 JSON/Parquet 不在 Git，**当前不能核验真实字节、不能声称已恢复数据集**。

## 2. 重装后恢复阶段（按门禁推进；任一失败即停在本阶段）

### R0：只读资产盘点 [P0 / 未在新服务器执行]

- [ ] 检查系统、挂载盘和保留卷，找到可能的历史 `runs/`、`checkpoints/`、`data/`、`experiment_registry/`、Docker 镜像归档、共享盘/对象存储；不写入未确认来源的旧分区。
- [ ] 记录 `git rev-parse HEAD`、`uname -a`、`python3 --version`、`npu-smi info`、`docker info`、`docker images --digests`、`ip -br link`、`findmnt`、`lsblk -f`；保存到**受控的本地文件**，不要上传包含内部拓扑/敏感路径的原文。
- [ ] 核对 8 张卡驱动可见、Docker 设备映射和 CANN/torch_npu/vLLM-Ascend/verl 的实际版本；不能只依赖旧文档 `environment/RECOVERY.md` 的固定路径和镜像 tag。
- [ ] 检查 HCCL 实际网卡：历史启动器默认 `vlan699`，重装后**不保证存在**，使用环境变量 `HCCL_INTERFACE` 配成实际可用接口。
- **通过条件**：`environment_inventory.json`（脱敏）含运行版本与 NPU 数，所有依赖存在或标明缺项；没有训练发生。
- **失败分支**：缺 NPU/驱动/镜像/模型/网络 → `BLOCKED` 并写明实际错误，不能继续跑脚本。

### R1：固定新可复现环境 [P0 / 依赖 R0]

- [ ] 克隆仓库并锁定 commit；`python3 -m pip install -e '.[dev]'`，运行 `pytest -q`；JS 语法可用 `node --check src/rl_diagnostics/web/app.js`。保存**真实**输出和退出码。
- [ ] 从授权的模型存储重取 Qwen3-8B，校验文件完整性和模型 revision；从授权镜像库恢复 OpenPangu/verl 镜像，记录其不可变 Digest。若旧镜像不可得，用新镜像作为 `env_baseline_v2`，不得假装结果与旧环境严格可比。
- [ ] 在新镜像内先核对 `/workspace/verl`、SFT EOS Patch、NGRPO Patch 和 Rollout Evidence Patch 的 `check/apply/restore` 兼容；不要对未知 verl 版本直接套静态差分。
- [ ] 执行归档算术检查工具（30 条）并将产出保留本地；这是**离线/归档验证**，不是 GPU 测试。
- **通过条件**：环境/版本 hash、补丁兼容、离线回归均可复现；缺外部模型/镜像时标 `BLOCKED`。

### R2：数据恢复与可靠性校验 [P0 / 依赖 R1]

**主任务选择 FinQA**，不再先用 AMLSim 合成满分训练浪费资源。

- [ ] 获取 FinQA 官方原始数据并锁定源码 commit、许可，运行 `python3 tools/finqa/validate_finqa.py --source /path/to/FinQA`；旧归档期望总数为 8281，遇到不一致应先调查。
- [ ] 运行 `prepare_finqa.py` 和 `prepare_finqa_sft.py`，记录 train/dev/test 的行数、重复/交叉 split 检查、问题指纹、各自数据 hash、Prompt 模板和 Reward 版本。
- [ ] 用 `tools/verify_archived_evidence.py --finqa-rl-dir ...` 比较重新生成的 Parquet SHA；Parquet 哈希可能因 PyArrow/Pandas/写入版本变化而不同，**不一致即新数据版本，不能硬改旧哈希**。
- [ ] 采用训练 train、调参与选择 checkpoint 用 dev、最终报告用一次性保留 test；训练和调参不使用 test 内容。需要分类任务时另恢复可信标签来源，银行非公开数据若丢失**不得从 Git 虚构重建**。
- [ ] FinQA Reward 范围必须确认 [-4,4]，NGRPO `max_reward=4.0`；记录 Qwen3 `<think>` 包装/格式协议的黄金回归，避免历史 -3.5 格式错误。
- **通过条件**：`dataset_manifest.json` + `verification_report.json`；无训练/测试泄漏、Verifier/Reward 可复验；不满足则停止。

### R3：SFT 新基线和独立评测 [P0 / 依赖 R2 + 8 NPU 授权]

- [ ] 在新环境完成 **Base 模型** 的 dev 独立评测，明确解码温度、最大响应长度及终止符；分开报告“能解析/能执行/答案正确/证据一致”。
- [ ] 做 1-step SFT 冒烟，确认 `train.log`、`run_manifest.json`、checkpoint 保存与 EOS Mask；通过后从原 Base 进行正式 SFT（`tools/finqa/run_finqa_sft.sh` 默认 50 Step），从**新生成** SFT checkpoint 评测 dev。
- [ ] 如果基础模型已在任务中接近满分，记录饱和问题并优先分层难度，而不是硬跑长 RL。
- **通过条件**：Base + SFT 的 checkpoint 路径、数据 hash、独立 dev 评测、训练日志、Exit Code 可相互追溯；SFT 没有保存或输出不可解析视为失败。

### R4：GRPO/NGRPO 同起点对照 [P0 / 依赖 R3 + 8 NPU 授权]

- [ ] 同一个新 SFT Checkpoint、相同 train/dev、同 Reward、seed=42、`rollout.n=4`、Prompt、温度、LR、KL 和主要预算分别训练 GRPO 与当前虚拟满分 NGRPO（`algorithm.max_reward=4.0`、`add_max_reward_num=1`）。
- [ ] **先修训练保存策略**：当前 `tools/finqa/run_finqa_grpo.sh` 默认 `trainer.save_freq=-1`、`trainer.test_freq=-1`；长训练不会自动保存中间 checkpoint 或调用内部评测。必须先为受控训练添加 checkpoint 保存与统一独立评测入口。注意 `launch_finqa_grpo.sh` 默认 `NPU_COUNT=4`，正式 8 卡必须显式设 `NPU_COUNT=8`；新 HCCL 接口同样需要设置。
- [ ] 先跑每种算法 1 Step 再核实 `rollouts/*.jsonl`、Group UID、Reward、已记录 Advantage、Mask、正常结束/非异常收尾。若大多数 Group 全错/全对或奖励失真，则先诊断数据/Verifier，**不盲目延长到 150 Step**。
- [ ] 首轮预算建议 50 Step，评测 Step 0/关键中间步骤/最终步骤；仅当 Reward–Correctness 一致且 dev 有改善时考虑延长到 100/150。比较时明确“固定更新数”和“固定总 Token/Wall Time”两种预算口径。
- [ ] 独立 dev 对照输出 Program Valid、Answer Accuracy、Format Valid、Evidence/Correctness Agreement、Correctness Mixed Rate、Reward Informative Group Rate、Nonzero Advantage Group Rate、KL、Entropy、Clip、Step Time、NPU 资源；区分缺失/不可评估字段。
- [ ] 只有研究结果值得复验时追加 seed 43、44；PPO/GAE 在 Critic 资源和独立评测链路合格后再加，不是第一天同时跑三种。
- **通过条件**：完整 `run_manifest.json`、相同 SFT 基线、训练/独立评测 `metrics.json`、原始诊断/分母、失败与成本文件齐全；严格可比资格经工具核验。

### R5：新基线结论与算法机制拓展 [P1 / 依赖 R4]

- [ ] 优先按 [A/B/D/E 清单](ABDE_AGENT_EXECUTION_CHECKLIST.md) 完成：A 数据/Reward 健康度，B Actor Update 实际 Loss/Ratio/Clip（真实埋点前只能写 `not_recorded`），D 跨数学/金融/代码任务，E RL-Insight 质量/成本关联。
- [ ] 数学：GSM8K 冒烟、MATH 分难度验证、MATH-500 检查与训练重复；代码：MBPP/APPS 之前必须完成真正隔离的代码沙箱。
- [ ] DAPO Dynamic Sampling、Dr.GRPO Loss 归一化、GSPO Sequence Ratio 仅在真实 Actor 数据充分且具对照预算时逐项开展；不能宣称已实现完整论文算法。
- **通过条件**：跨任务的独立效果、信号机制、消融变量和计算成本分别报告；没有结果时 `INCONCLUSIVE`。

## 3. 每轮实验强制证据包与防丢失备份

推荐目录：`<secure_run_root>/<experiment_id>/{run_manifest.json,train.log,rollouts/,checkpoints/,evaluations/,diagnosis.json,timing/,evidence_manifest.json}`。

`evidence_manifest.json` 至少记录：实验 ID、时间、Git commit、镜像 Digest、模型/Tokenizer SHA 或不可变 ID、verl/CANN/驱动版本、NPU 数、数据 train/dev/test 指纹、Reward/Verifier 版本、seed、训练超参（包括 NGRPO max_reward）、checkpoint Step/哈希、独立评测绑定、exit_code、缺失/异常字段和状态。

- [ ] 每次训练结束立即校验 `evidence_manifest`，只有指向真实文件和 SHA 的清单才可标 `VERIFIED_RUN`。
- [ ] 用仓库现有 `tools/experiment_bundle.py export --runs-root /secure/runs --output /secure/backups/rl-experiments.tar.gz --all` 导出**非模型证据**，并校验归档 SHA 和 `import` 恢复测试；注意归档可能含敏感训练文本，应加密并限制访问。
- [ ] `experiment_bundle.py` **不备份大模型/完整训练 checkpoint**；如要真正恢复训练，必须额外将 Checkpoint 和模型/镜像存入受控的异机/对象存储、验证哈希与恢复可用。
- [ ] 本地磁盘**不是备份**：执行结束后形成异机副本与恢复抽查；一切数据副本均按金融数据安全规范管理。Git 只放脚本、匿名化小型结果、清单哈希、报告，不提交原始银行数据或完整 Rollout。

## 4. 最先在新服务器执行的只读命令

以下命令供用户/获授权 Agent 在**新服务器**执行；当前助手没有新服务器 shell 权限，未执行这些命令：

```bash
git clone https://github.com/sonneImmer/rl-training-toolkit.git
cd rl-training-toolkit
git rev-parse HEAD
python3 --version
npu-smi info
docker images --digests
ip -br link
findmnt
lsblk -f
python3 tools/verify_archived_evidence.py --output /secure/local/archived_audit.json
# 资源与环境固定之后：
python3 -m pip install -e '.[dev]'
pytest -q
# 仅在 Node 已安装时：
node --check src/rl_diagnostics/web/app.js
```

注意：`/secure/local` 为**示意占位目录**，需替换为实际存在且访问受控的路径；不应该把未检查的旧路径用于新服务器。先保留命令日志、退出码和模型/镜像/数据清单，再讨论训练。

## 5. 可验证结果交付标准（绝不使用“跑了”代替证明）

| 状态 | 具体输出 | 允许作出的结论 |
|---|---|---|
| `ARCHIVE_CHECKED` | `verify_archived_evidence.py` 的 JSON，带 30 项结果 | Git 归档指标内部一致，不是新的训练 |
| `ENVIRONMENT_VERIFIED` | 环境 hash、8 卡识别、torch_npu/verl 兼容、patch check 与命令日志 | 新机器具备运行前提 |
| `DATASET_VERIFIED` | 官方来源、数据 hash、分割、Verifier 黄金测试、Reward 上限 | 数据可用于公平实验 |
| `SMOKE_VERIFIED` | 真实 NPU Step/Exit Code/日志/Rollout/Advantage 路径 | 训练链路可运行 |
| `EVAL_VERIFIED` | 新 Checkpoint + 独立 dev 指标、原始预测/签名清单 | 该任务该模型的真实独立评测 |
| `REPLICATED` | 多 Seed + 预注册口径 + 置信区间/方差 + 受控成本 | 可讨论特定条件下的算法效益 |

**验收失败即留在当前阶段**；不要把“部分通过/环境不齐”改写为“已完成”。新的测试集要在 dev 调参冻结后使用，不能每次对照都反复看 test 选参数。

## 6. 给下一任 Agent 的首个任务单

```text
Task: R0-ENV-INVENTORY
Scope: 新服务器只读盘点 + 确定可恢复/已丢失资产；不得启动训练。
Precondition: 用户授权机器访问。若没有权限，停在 BLOCKED。
Do: npu-smi/dcmi、driver/CANN/torch_npu/verl、Docker image digest、
    模型/权重/数据/Checkpoint/共享备份路径检查。
Output: 脱敏环境清单 + 原资产恢复矩阵（FOUND/MISSING/UNVERIFIED）；
        建议的环境 baseline ID + 本地命令日志。
Gate: 能否安全进入 R1；不能则列出缺项和修复动作。
Do not: 格式化旧数据卷；改训练公式；在 Github 上传敏感原始结果。
Next: R1 — 环境与离线回归复验。
```

从 R0 一次只领取一个最小任务，实际执行后按 `AGENTS.md` 规则追加进度和已验证证据。失去旧 Checkpoint 时，**SFT 与 RL 都必须从已验证的新模型起点重新做**；旧结果仍以历史归档状态保留。
