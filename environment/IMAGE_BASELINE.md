# RL 训练镜像基线与运行时 Patch 约定

> 2026-12-09 · 环境配置**规范**与历史事实审计。研究实验验收看 [任务看板](../docs/research/TASK_BOARD.md)；2026-12-07 的实际迁移记录见 [MIGRATION_20261207.md](MIGRATION_20261207.md)。本文件不表示已登录服务器核验当前容器，更不代表新训练已通过验收。

## 1. 用户确认的执行原则（适用于今后正式训练）

1. **只以经过来源和 SHA 核验的 OpenPangu 原始基础镜像为固定运行基线**，按归档/镜像不可变身份确认，不凭同名 tag 认为镜像一致。仓库原始归档文件名为 `openpangu-72b-2512-postrain-v1.tar.gz`，记录在 [artifacts.sha256](artifacts.sha256)。`openpangu-72b-2512-postrain:v1` 是恢复手册使用的基础 tag，但仍须在实际主机核验 Image ID 与原始归档对应。
2. **不把重新构建派生 Docker 镜像作为正式实验的默认步骤**，不因缺少兼容修复就默默换镜像；需要更改 verl/vLLM-Ascend 等内容时，优先在训练容器启动后用**明确版本、前置条件、校验、备份和回滚**的 Patch，且仅影响该次容器环境。禁止在未核准情况下改变基础镜像、算法实现和 Reward。
3. 每次启动前执行镜像/依赖/源代码/补丁兼容性预检，Patch 必须 `check → apply → check`（或先确认已应用）、记录变更 SHA/路径及恢复方法。**Patch 与基础镜像都必须进入 Run Manifest**；若兼容性修复尚未有可检查/可回滚的运行时方案，标 `BLOCKED` 并先完成修复验收，不能声称已在基础镜像上复现。
4. 新训练必须显式指定核验过的基础镜像及记录不可变 `image_id`；不能依赖旧 FinQA 启动器中的 `v1-zkx-pangu-mathfix` 默认值。需要新镜像方案时必须另行获准、标为**不同环境基线**，与历史 Run 分开比较。
5. 对已完成的历史实验，**如实保存当时真正使用的容器与派生镜像**；不得把历史 `mathfix` 或 `toolkit-recovery` 结果改写为“使用原始未改镜像”。如果没有原始 Docker inspect/版本证据，标 `UNVERIFIED`。

**范围说明**：这是执行约束，不是对服务器实际状态的观察。不能仅由某个 Dockerfile 的 `FROM`、Run Manifest 的镜像 tag 或 GitHub 源代码推断实际容器镜像完全一致。

## 2. 镜像谱系与事实等级

| 标识 | GitHub 可查事实 | 定性 | 当前仍缺的证据 |
|---|---|---|---|
| `openpangu-72b-2512-postrain-v1.tar.gz` | 2026-10-19 起 `environment/artifacts.sha256` 记录归档 SHA-256：`cf6f1c06afed596165f8c5a98535267da5be49c29459299c460951c9b63cac24`，该文件 Git 历史未变 | 原始归档的**历史记录** | 当前主机归档重算校验、导入后 Image ID |
| `openpangu-72b-2512-postrain:v1` | [历史 README](../README.md) 与 [2026-12-07 Dockerfile](Dockerfile.openpangu-recovery) 引用；Dockerfile 指定其为 `FROM` | 本项目规定的基础镜像候选 | 实机来源/映射、Image ID、RepoDigest（若有）、包版本 |
| `openpangu-72b-2512-postrain:v1-zkx-pangu-mathfix` | 2026-10-19 [RECOVERY.md](RECOVERY.md) / 10-26 FinQA 启动器与历史 Manifest 记录 Image ID `sha256:ea9d28f13a103f7016f3cee624826a6186b022a588ae9d208f27264111b61d7a` | **历史派生/补丁镜像**；不能当原始基础镜像 | 各历史 Run 的 `docker inspect` / 实际 Patch 记录 |
| `openpangu-72b-2512-postrain:v1-toolkit-recovery` | [2026-12-07 迁移手册](MIGRATION_20261207.md) 记录 Image ID `sha256:79a607c1879be75b0f82483c68ef1af89fa221e7f0cb312a377f8ca0ad10de7b`；[Dockerfile](Dockerfile.openpangu-recovery) 在构建时修改 verl-vLLM 兼容判断、vLLM-Ascend Attention 和 Rollout JSON 序列化 | **已记录的历史派生镜像，不再作为默认恢复指令** | 当前 100-Step Run 及六条 FinQA 16-Step Run 各自真正使用哪个 Image ID |
| 上游名称 `openPangu-R-72B-posttrain-vllm-ascend-v0.11.0` | 早期项目约定中使用该名称，GitHub 相关记录多以 `postrain-v1` 归档和本地 tag 记载 | 名称映射须明确核验，不能由相似命名证明字节一致 | 上游发布物、归档哈希/Tag 与本地导入 Image ID 对应 |

**注意**：Docker Image ID、RepoDigest、压缩 `tar.gz` 文件 SHA-256 是**不同层面的标识**；不应混填或以 Tag 替代。

## 3. 过去为何出现 `toolkit-recovery`（保留事实，不改写）

2026-12-07 迁移文件中的方案**确实包含** `docker load` 派生镜像、以及在只有基础归档时 `docker build -f environment/Dockerfile.openpangu-recovery` 的重建分支；其 Dockerfile 在构建阶段直接修改以下内容：

- `/workspace/verl/verl/third_party/vllm/__init__.py` 的 Ascend vLLM 版本兼容判断；
- `/vllm-workspace/vllm-ascend/vllm_ascend/attention/attention_v1.py` 的 `head_size_v` 赋值；
- `/workspace/verl/verl/trainer/ppo/ray_trainer.py` 的 Rollout JSON 中 NumPy 序列化（借助 `patch_openpangu_rollout_json.py`）。

以上是**历史环境修改事实**，不能因新规范删除，也不能误写为“纯运行时 Patch”。今后如确有必要修复这些兼容问题，应另建**可回滚的容器内 Patch 及黄金验证**，逐项确认原始基础镜像适配后再训练。已有代码只支持的 Patch（如 NGRPO 与 Rollout 证据）也要对本次真实 verl 版本执行 apply/check/restore 验证。

## 4. 每条 Run 必须留下的环境清单

对 SFT、GRPO、NGRPO、HPO 的每次实验分别记录，建议写入 `run_manifest.json` 的 `environment`：

| 字段 | 必须记录 |
|---|---|
| `base_image.archive_sha256` / `base_image.source` | 原始镜像归档哈希及来源；不掌握则 `null` 并写 `missing_reason` |
| `container.configured_image` / `container.image_id` | `docker inspect` 的容器指定镜像和真正 Image ID（必需，缺失阻断严格环境可比声明） |
| `image.repo_digests` | registry digest；本地 docker load 未必提供，允许空列表但须说明 |
| `runtime` | verl Git SHA、Python、torch、torch_npu、vllm、vllm-ascend、CANN、驱动、NPU 型号及数量 |
| `patches[]` | Patch 名称/源码 SHA、修改目标、原文件 Hash、应用后 Hash、check 状态、备份/回滚方式 |
| `run provenance` | 仓库/脚本 SHA、数据/Reward/Verifier 与 SFT Checkpoint Hash、Seed、实际参数、退出码、关键证据路径 |

可用于**只读盘点**的命令（用现有容器名代替占位符）：

```bash
docker ps -a --no-trunc --format 'table {{.Names}}\t{{.Image}}\t{{.ID}}\t{{.Status}}'
docker inspect <container_name> --format 'configured={{.Config.Image}} image_id={{.Image}}'
docker image inspect <image_id> --format 'id={{.Id}} digests={{json .RepoDigests}} created={{.Created}}'
# 用已确认的实际镜像与容器核对版本；不可根据文档中的旧 tag 猜测
```

所有记录需标明时间、来源和权限边界；不在公开仓库上传模型权重、私有金融数据、完整 Rollout、密钥、内部地址/拓扑。已删除容器且缺失历史证据时标 `UNVERIFIED`，不得推断。

## 5. 审计出口

- `ENV-IMAGE-AUDIT-01`（P0）：只读核验当前服务器 `docker inspect` / 镜像与 verl 版本、FinQA 六条 16-Step 和 100-Step 的环境标识，并给出 `MATCH / MISMATCH / UNVERIFIED`。过去已运行的结果保留，不强制停训练、删除派生镜像或重跑。
- `ENV-PATCH-GATE-01`（P0，**任何新正式实验前**）：核验基础镜像与训练入口，补齐必要的**运行时**兼容 Patch 与 check/apply/check/restore；旧默认镜像、硬编码环境和 Manifest 只写 Tag 的问题应在实现任务中单独修复并单测。**未修复不得声称新实验完全遵守基础镜像+Patch 规范。**
- 审计文档提交仅说明**规范已写清**；不是基础镜像经过实机校验，也不是有新镜像/新 Patch、训练或超参实验已通过。
