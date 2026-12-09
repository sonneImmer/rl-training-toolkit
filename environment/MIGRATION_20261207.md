# 2026-12-07 Ascend 实验环境迁移历史记录

**2026-12-09 规范澄清：本页是 12 月 7 日实际使用/制定的历史迁移步骤，不是新实验的默认镜像构建手册。** 今后正式实验应使用核验过的 OpenPangu **原始基础镜像 + 容器启动后可检查、可回滚的运行时 Patch**。统一规则、镜像谱系和缺失证据见 **[IMAGE_BASELINE.md](IMAGE_BASELINE.md)**；禁止未经核准直接照抄下文的派生镜像 `docker build`、`docker load` 或旧启动命令开展新实验。已发生的镜像和迁移事实必须原样保留，不能回写成“当时只使用原始基础镜像”。

本文对应 2026-12-07 服务器记录中的 FinQA 三 Seed 矩阵和 MATH 一步 SFT。实验验收状态见 [研究任务看板](../docs/research/TASK_BOARD.md)。示例沿用 `/mnt/local` 布局，既有运行清单和部分校验文件记录了绝对路径。若换根目录，先调整启动脚本的挂载变量及证据引用。保留原始 manifest 作为实验出处。

## 迁移前从源机复制

准备 aarch64 Linux、Docker、与设备配套的 Ascend 驱动和用户态库。源机使用 8 张 Ascend 910B3、Docker 23.0.1 和主机 Python 3.10.12。训练容器中的 verl 提交是 `7522bef0eb5c5761500fa8652e7ed45936f5323d`。训练启动前运行 `npu-smi info`，检查卡数、健康和占用，并确认 `/dev/davinci0` 到 `/dev/davinci7`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 及 `/usr/local/Ascend/driver` 可用。多卡启动器的 `HCCL_INTERFACE` 使用新主机实际启用的接口。

| 源机路径（相对 `/mnt/local`） | 用途 |
|---|---|
| `rl-migration-20261207/` | 本次打包的研究源代码 Git bundle、旧恢复与看板源代码、实际训练镜像导出及 SHA-256 清单 |
| `pangu_rl/models/qwen3-8b/` | Base 权重、模型索引、tokenizer，约 16 GiB |
| `pangu_rl/src/FinQA/dataset/`、`pangu_rl/src/repo/taiwanese-bankruptcy.zip` | 恢复转换所需的原始数据。FinQA 源码数据版本为 `0f16e2867befa6840783e58be38c9efb9229d742` |
| `transformer_files/zkx/data/` | 通用预处理数据 |
| `transformer_files/zkx/runs/` | 既有实验，含 FinQA SFT Step 50 起点和 R4 短跑权重，约 489 GiB |
| `transformer_files/zkx/recovery/acceptance-c1f04dd/` | 恢复验收、去重后的 FinQA 数据、SFT 和 R4 哈希与评测 |
| `transformer_files/zkx/recovery/research-b71374a/` | 冻结难度、FinQA Pilot 和六条正式对照、MATH 数据及冒烟权重，约 1.8 TiB |
| `transformer_files/zkx/recovery/dashboard-a055/` | 看板补丁、验收与旧快照。运行目录就位后可重建索引 |

Checkpoint 的完整恢复需要整个 checkpoint 目录，包括训练器状态。实验证据包只包含可移植的日志、Rollout 和评测等文件。模型、镜像、原始日志和样本通过有访问控制的迁移通道传送，GitHub 保存手册和恢复脚本。

源机关闭写入后执行复制。替换下面的目标主机，保留传输清单列出的相对路径。执行第二遍带内容校验的 dry run，检查差异后再清理源机。目标卷应为完整运行目录预留约 2.4 TiB，再另计镜像加载和后续训练空间。

```bash
stage=/mnt/local/rl-migration-20261207
(cd "$stage" && sha256sum -c software.sha256 image.sha256)
rsync -aHr --partial --info=progress2 --files-from="$stage/transfer-paths.txt" \
  /mnt/local/ NEW_HOST:/mnt/local/
rsync -aHrcn --itemize-changes --files-from="$stage/transfer-paths.txt" \
  /mnt/local/ NEW_HOST:/mnt/local/
```

## 历史恢复软件与镜像（非现行默认命令）

```bash
stage=/mnt/local/rl-migration-20261207
(cd "$stage" && sha256sum -c software.sha256 image.sha256)
git clone --branch master "$stage/research-source.bundle" /mnt/local/rl-research-b71374a
tar -xzf "$stage/recovery-source.tar.gz" -C /mnt/local
docker load -i "$stage/openpangu-toolkit-recovery.tar.gz"
docker image inspect -f '{{.Id}} {{.Architecture}}' openpangu-72b-2512-postrain:v1-toolkit-recovery
```

在 2026-12-07 迁移记录中，衍生镜像的 ID 为 `sha256:79a607c1879be75b0f82483c68ef1af89fa221e7f0cb312a377f8ca0ad10de7b`，架构为 `arm64`。下面的构建命令**仅保留作历史证据，不属于新实验的推荐或默认步骤**：当时的方案在基础镜像之上修改了 verl-vLLM、vLLM-Ascend 和 Rollout JSON 序列化并生成了另一个 Image ID。历史阶段如果只保留基础归档，原计划要求校验 [artifacts.sha256](artifacts.sha256) 后执行下述重建；但按现在确认的执行约束，未来应先验证原始基础镜像，逐项实现并验收可回滚的**容器内**兼容 Patch。尚无 Patch 时停止新训练预检，标记 `BLOCKED`，不得自动改为构建新镜像。

```bash
docker build --pull=false -f environment/Dockerfile.openpangu-recovery \
  -t openpangu-72b-2512-postrain:v1-toolkit-recovery environment
bash environment/check_training_image.sh openpangu-72b-2512-postrain:v1-toolkit-recovery
```

需要重新转换公开数据时，使用 Python 3.10、pandas 2.2.3 和 PyArrow 19.0.1 执行以下命令。重建的数据可用于准备实验。继续已登记的 FinQA 对照时，按其协议还原去重数据、冻结难度和实际训练池，并校验哈希。

```bash
bash environment/rebuild_datasets.sh /mnt/local/pangu_rl/src/FinQA \
  /mnt/local/pangu_rl/src/repo/taiwanese-bankruptcy.zip /mnt/local/rebuilt-rl-data
```

## 历史起点校验与冒烟（下面的 IMAGE 为历史值）

```bash
root=/mnt/local/transformer_files/zkx
recovery="$root/recovery/acceptance-c1f04dd"
sft="$root/runs/finqa-sft-20261201/finqa-sft.DwIN5bKc/checkpoints/global_step_50/huggingface"
(cd "$sft" && sha256sum -c "$recovery/R3/sft-step50.sha256")
sha256sum -c "$recovery/R4/data.sha256"
```

完整 FinQA 矩阵和状态在 `recovery/research-b71374a` 的 `finqa-expanded-data/protocol.json` 与 `finqa-matrix-summary.json`。Step 8 与 Step 16 checkpoint 位于该目录的 `matrix/`。MATH 一步 SFT 位于 `math-1step/`。先确认旧结果可读取，再用新的运行目录做恢复冒烟。以下示例属于当时的八卡恢复启动器记录，其中 `IMAGE=...v1-toolkit-recovery` 是**当时派生镜像的显式选择**，不代表之后允许默认使用。新实验应使用经核验的原始基础镜像、容器内 Patch、完整 Image ID 与 Patch Manifest，且必须重新验收预检及所需兼容修复。

```bash
root=/mnt/local/transformer_files/zkx
recovery="$root/recovery/acceptance-c1f04dd"
model="$root/runs/finqa-sft-20261201/finqa-sft.DwIN5bKc/checkpoints/global_step_50/huggingface"
runs="$root/migration-smoke-runs"
mkdir -p "$runs"
export HCCL_INTERFACE=YOUR_ASCEND_INTERFACE
name="finqa-migration-smoke-$(date +%s)"
cd /mnt/local/rl-rebaseline-c1f04dd
CONTAINER_NAME="$name" MODEL_HOST="$model" DATA_HOST="$recovery/R4/train-dev" \
  RUNS_HOST="$runs" NPU_COUNT=8 TOTAL_STEPS=1 SAVE_FREQ=1 TEST_FREQ=-1 \
  CODE_REVISION=c1f04ddc877f224bb9c09f9581b94645043f9cfa \
  ADV_ESTIMATOR=grpo RANDOM_SEED=42 \
  IMAGE=openpangu-72b-2512-postrain:v1-toolkit-recovery \
  bash tools/finqa/launch_finqa_grpo.sh
test "$(docker wait "$name")" = 0
docker logs "$name"
```

检查新运行目录中的预检、训练日志、Step 1 Rollout 与可加载 checkpoint。R4 的独立 dev 评测入口为恢复源代码中的 `tools/finqa/evaluate_finqa_dev.py`。将该评测入口用于新 checkpoint 可进一步验收推理链路。

## 恢复 Dashboard

主机用 Python 3.10 或以上版本。默认预览读原 `runs`，查看新研究矩阵时把 `--runs-root` 改为 `$root/recovery/research-b71374a/matrix` 并使用独立的状态目录。

```bash
root=/mnt/local/transformer_files/zkx
cd /mnt/local/rl-dashboard-a055
PYTHONPATH=src python3 -m rl_diagnostics.dashboard \
  --runs-root "$root/runs" --state-dir "$root/migration-preview-state" \
  --host 127.0.0.1 --port 8768
```

另开终端访问 `http://127.0.0.1:8768/api/health` 和 `/api/experiments`，检查刷新状态、训练 Step 与独立评测。真实 Actor 埋点的一致性和精确的 RL-Insight Step 成本归因仍是待验收项。
