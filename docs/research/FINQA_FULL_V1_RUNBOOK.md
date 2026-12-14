# FINQA-FULL-V1：GPT-6.2 Sol 唯一当前执行手册

> 状态：**SPECIFIED / 未在本次文档整理中执行训练** · 修订：2026-12-14。
> 适用分支：`docs/research-status-2026-12-04`；执行前检查本地 HEAD 与远端差异，禁止覆盖现场未提交修改。
> 权威顺序：**本手册（当前操作）→ [TASK_BOARD.md](TASK_BOARD.md)（进度与交接）→ [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)（科学约束）→ [IMAGE_BASELINE.md](../../environment/IMAGE_BASELINE.md)（环境约束）**。旧计划、历史迁移指令和旧 Run 仅用于追溯，不得作为当前执行命令。

## 0. 任务范围：先做什么，不做什么

**唯一当前任务：`FINQA-FULL-DATA-01`（只读数据/代码预检，零 NPU 长训练）。**

- 正式研究改用 FinQA **完整官方 train 源集合**，而不是旧 160 题池。仓库归档官方来源数：**train 6,251 / dev 883 / test 1,147**；去重、过滤后的有效训练数可能小于 6,251，必须如实写清，不能偷改官方样本或混用 dev/test。
- 历史 32 题 Pilot、160 题短程、100-Step、LR/Group Size HPO **只保存为历史探索**；新基线不继承它们的 SFT Checkpoint、学习率“赢家”、Group Size“赢家”或旧实验准确率。
- 研究重点：`难度 → 正确性 → Reward → Advantage → 真实 Actor 更新 → 独立 Dev 质量 → Token/NPU 成本`；首批正式对照仅 **GRPO vs 本仓库虚拟最大 Reward NGRPO**。**不做 HPO、不做数据规模消融、不新增算法、不先建设 Recipe 库**。
- **没有单独的 NPU 训练授权，禁止自动启动 SFT/GRPO/NGRPO、占用 8 卡、停掉现有任务、重建 Docker 镜像或改动运行中的容器。** 完成只读审计后，交接 `BLOCKED_AWAITING_TRAINING_AUTHORIZATION`，不得自行推进长训练。

## 1. 必须先核实的真实环境与数据

Sol 从仓库根目录开始，先执行**只读**命令并保存脱敏输出：

```bash
git status --short
git branch --show-current
git rev-parse HEAD
git log -1 --format='%H %cI %s'
# 如在已授权的训练主机且不影响运行中任务：
docker ps --no-trunc --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
docker images --no-trunc
```

检查 [IMAGE_BASELINE.md](../../environment/IMAGE_BASELINE.md) 的原始官方 OpenPangu 基础镜像及归档 SHA，识别真实 Image ID、verl Git SHA、依赖与容器内可回滚 Patch。历史 `mathfix`、`toolkit-recovery` 是**非默认派生镜像**，不可自动 `docker build` 作为替代。不能通过了静态 Patch check 就声称已经通过真实 NPU 训练验证。

数据优先使用现有官方 FinQA 恢复工具与真实来源；不要把 Git 中旧 hash 当作已完成的当前服务器验证：

```bash
python3 tools/finqa/validate_finqa.py --source /path/to/FinQA
python3 tools/finqa/prepare_finqa.py --source /path/to/FinQA --output /secure/path/finqa_rl_v1
# SFT 转换另检查 tools/finqa/prepare_finqa_sft.py --help/源码后执行
```

**禁止擅自将示例路径直接当作真实存在的路径。** 实际运行前验证 CLI 参数、文件存在性、磁盘配额和已有数据安全要求；如缺源数据、权限或依赖，记录 `BLOCKED` 而不是虚构完成。

数据核验通过条件（按原始行数和清洗后行数**分别**列报）：

1. 官方来源版本/许可、JSON 哈希、Parquet 哈希与 train/dev/test 样本数可追溯；旧清单见 [rl_dataset_manifest.json](../finqa/results/rl_dataset_manifest.json)。
2. train/dev/test 按 ID、规范化题面/Prompt 做跨 split 去重和泄漏检查；历史曾记录移除 1 条 train/dev 重合样本，本次独立复验，不假设只存在这一条。
3. 统计训练池的唯一题数、计算程序长度、Prompt 长度、格式拒绝/截断、五类冻结难度桶的覆盖及每桶题数；**不可先从 6,251 中挑选 160 作为正式训练**。
4. 验证可执行程序、答案、证据的 Verifier/Reward 黄金样例，明确 `finqa_execution_answer_evidence_v2` 版本及 Reward 范围 `[-4,4]`；NGRPO 虚拟最大 Reward 必须为 `4.0`，不能使用 README 历史通用示例的 `1.0`。
5. Dev 883 仅用于开发期独立评测与选择；Test 1,147 **不得用于训练、调参、Prompt 迭代或本阶段中途评测**。此前看过整套 Dev 结果，因此旧 670/213 分割不冒充全新确认集。

产出（可以将**脱敏摘要**提交 Git，原始数据留在受控位置）：
- `artifacts/finqa-full-v1/data_audit.json`：`source_revision`、`split_hashes`、`raw_rows`、`clean_rows`、`train_unique_ids`、`cross_split_duplicates`、`difficulty_bucket_counts`、`filter_reasons`、`verifier_version`、`status`；
- `artifacts/finqa-full-v1/validation_report.md`：真实命令、退出码、样本和文件指纹、未通过项；
- 数据不全 / Hash 不符 / 不能核验时 **STOP / BLOCKED**，不得转入训练。

## 2. 建立全新的 SFT-V1 起点（需训练授权；当前不自动执行）

在 `FINQA-FULL-DATA-01` 通过后：

1. 从**已核验的 Qwen3-8B Base** 和本次**完整清洗后 FinQA train** 建立新的 `FINQA-SFT-V1`，不默认继承 12 月 4/14 日旧 SFT。
2. 先审计 `tools/finqa/run_finqa_sft.sh` 的真正参数与数据加载实现。现有脚本**默认 50 Step**，不等于遍历 6,251 道题；必须计算并记录一个实际覆盖全训练池的可行计划（如经代码确认的一次完整遍历）、Batch、数据丢弃/过滤、Token 和 NPU 预算。无法证明覆盖或容量不够则 `BLOCKED`，不能静默回退 50 Step。
3. 不可直接覆盖旧脚本、Checkpoint 和 Run 目录；将新计划、命令、resolved Hydra Config、数据与权重 SHA、镜像 Image ID 和 Patch Manifest 独立版本化。先完成一次经许可的最小冒烟、Checkpoint 保存/恢复测试，才允许长训练。
4. 固定 SFT-V1 模型/Tokenizer/Prompt Hash，保存独立 Dev 883 的分题结果、解析/程序/答案正确性和错误类别；SFT 是随后 GRPO/NGRPO **同一起点**。
5. 新 SFT 训练结束需要检查真实退出码；外层脚本返回非零但内部模型完成的情况必须分别记录，不得直接写总流程 `PASS`。

## 3. GRPO / NGRPO 正式对照（需单独授权）

**先冻结，不先搜索超参**。仅允许按既定 `FINQA-SFT-V1`、官方 train 清洗池、同一 Reward/Verifier/Prompt、共同评测协议执行：

| 顺序 | Run | 允许结果 | 继续条件 |
|---|---|---|---|
| A | GRPO seed=42，最小 1-Step Smoke | 确认训练通路、可恢复产物、Reward/Group/Actor 记录 | 所有黄金检查和 Patch `check/apply/check/restore` 通过 |
| B | NGRPO seed=42，最小 1-Step Smoke | 同上；额外确认 `max_reward=4.0`，算法实现 SHA | 两者数据与配置身份可比 |
| C | GRPO 与 NGRPO seed=42，匹配预算的正式 Run | 独立 Dev、分难度机制链及成本 | 明确用户授权和 Step/Token/NPU 上限 |
| D | seed 43、44 的配对正式 Run | 跨 Seed 效果和波动 | C 的证据完整、用户另行授权 |

**正式预算不等于固定 16、50、100 Step。** 训练启动前结合真实代码计算每个 Run 覆盖清洗后的全训练池所需的更新数和实际生成成本；以完整官方数据为训练**来源及覆盖目标**，记录每个被采样的唯一题 ID、重复次数、过滤/丢弃、实际 Token 与 NPU 小时。是否跑到一遍或多遍须明确写入经过批准的配置，**未证明完整覆盖就不得称为“全量训练已完成”**。

对照先固定一套经原始 VERL/脚本核验的中性初始超参，**不得从旧 160 题 HPO 中直接挑“最优”**。若暂用旧源码的 `LR=5e-7`、`rollout.n=4` 只能写为`待冻结候选`，需要在正式命令中显式传递、保存 resolved config，不能仅靠文档文字声称实际生效。Group Size 不同的 Run 另外匹配生成 Token/NPU 成本，不能仅比较 Step。

每条 Run 必留 `run_id`、Git/SFT/数据/Reward/算法 SHA、完整 resolved Config、容器真实 Image ID、所用运行时 Patch 与 SHA、独立 Dev 每题预测、每步真实 Prompt ID、Group/Correctness/Reward/Advantage/Actor Update、实际 Token/NPU 成本、Checkpoint 与恢复证据、Exit Code 和失败原因；缺证据时该字段填 `not_recorded`，不能猜测。

## 4. 只回答原本的研究问题，不开启超参搜索

首份正式报告回答：
- 不同冻结难度桶，GRPO/NGRPO 的全错/混合/全对 Group、Reward 区分率和**实际非零 Advantage** 如何变化？
- 这些信号是否真的进入 Actor Update（若未部署可信 Actor 埋点，直接写 `not_recorded`）？
- 相同 SFT 起点与匹配预算下，每个 Seed 的独立 Dev 质量变化及 Token/NPU 成本是什么？
- NGRPO 是否仅提升非零 Advantage 覆盖而未明显提升独立质量？结论在哪些难度层成立或失败？

**暂缓** `HPO-01/HPO-TRIAL-01/HPO-02`、Recipe/Skill 发布、数据规模消融和第三任务跑数；如机制分析发现明确瓶颈，再另行提交单变量消融计划。原三类任务（FinQA/MATH/代码）与长期跨任务假设保留在 [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)；代码生成仍须沙箱验收。

## 5. Sol 必须这样交接（每次仅推进一个 Task）

```text
Task: FINQA-FULL-DATA-01 / FINQA-SFT-V1 / FINQA-RL-V1 / MECH-FINQA-01
Repo branch + HEAD + workspace dirty state:
Status: SPECIFIED | BLOCKED | UNIT_VERIFIED | INTEGRATION_VERIFIED | RUNTIME_VERIFIED | FAILED
只读/实际执行的命令与退出码:
实际输入、过滤后样本数、SHA 和环境身份:
生成的工件路径（敏感原始材料仅本机路径；Git 不上传原件）:
逐项验收 expected / actual:
发现的差异、阻断原因与回滚:
提交 SHA（若有）:
下一项最小任务（禁止自行扩展）:
是否启动训练：否 / 已获授权并列出具体 Run ID:
```

**严格禁止**：因为旧任务看板出现 HPO 项就启动 HPO；照抄 2026-12-07 的派生镜像构建命令；把历史 160 题结果当 6,251 题正式基线；把「已设计」写成「已运行」；清理/覆盖旧 Run、权重或原始证据。
