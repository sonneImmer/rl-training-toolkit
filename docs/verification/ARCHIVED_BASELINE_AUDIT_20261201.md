# 2026-12-01：旧服务器丢失后的 Git 归档指标一致性审计

> 结论：**30/30 条一致性检查 PASS；仅针对 GitHub 存档 JSON。**  
> 审计日期：2026-12-01。未连接新服务器，未运行训练、模型推理、NPU 或测试集 Parquet 的 SHA-256 检查。  
> 关联执行计划：[重装后的 R0–R5 计划](https://github.com/sonneImmer/rl-training-toolkit/blob/0c3afc882498ef689a0f972012cad5d0b8f0c879/docs/REINSTALL_REBASELINE_PLAN_20261201.md)。

## 1. 被审计证据

仓库：`sonneImmer/rl-training-toolkit`；来源文件：

- `docs/amlsim/results/algorithm_comparison_20261112/comparison.json`
- `docs/amlsim/results/algorithm_comparison_20261112/grpo_step150_metrics.json`
- `docs/amlsim/results/algorithm_comparison_20261112/ngrpo_step150_metrics.json`
- `docs/amlsim/results/algorithm_comparison_20261112/ppo_step150_metrics.json`

另有但**此次并未核验其实际数据文件字节**的清单：

- `docs/amlsim/results/algorithm_comparison_20261112/test_dataset.sha256`：旧 `test.parquet` 期望 `1acb3214fb3d912b8cfac64ddacac0a27ec51ee73fd45d9b0937f9f5c9cc6b1d`。
- `docs/finqa/results/rl_dataset_manifest.json`：旧 FinQA 6251/883/1147 行及三份 Parquet SHA。

## 2. 实际执行的检查

通过连接 GitHub 读取真实归档的 JSON，并逐算法检查 10 条，共 30 条：

1. 汇总 JSON 中算法记录存在且唯一。
2. 单算法独立测试样本为 800。
3. TP + FP + TN + FN + invalid_output = 样本数。
4. 按 TP/TN/FP/FN 重算 Accuracy 与记录值一致。
5. 按 TP/FP 重算 Precision 与记录值一致。
6. 按 TP/FN 重算 Recall 与记录值一致。
7. 根据 Precision/Recall 重算 F1 与记录值一致。
8. `comparison.json` 的评测样本数与独立文件一致。
9. `comparison.json` 的 Accuracy 与独立文件一致。
10. 归档训练步数为 150。

实际执行结论：`PASS, checks=30, errors=0`。这属于**JSON 自洽性验证**，不是训练质量或完整来源链证明。

## 3. 重新复算得到的归档值

| 算法 | 样本 | TP | TN | FP | FN | 重算 Accuracy | 低信息组比率 | 原档状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| GRPO | 800 | 600 | 198 | 2 | 0 | 99.750% | 97.5417% | `completed_with_errors` |
| NGRPO | 800 | 600 | 199 | 1 | 0 | 99.875% | 98.2500% | `completed_with_errors` |
| PPO | 800 | 600 | 200 | 0 | 0 | 100.000% | 95.0000% | `completed_with_errors` |

按原 `comparison.json` 归档的平均 Step 时间，GRPO 44.09s、NGRPO 43.91s、PPO 60.28s。此处没有独立的原始日志，因此**仅报告归档值，不复核真实性**。

## 4. 用户可在新服务器自行运行的验证工具

仓库新增 `tools/verify_archived_evidence.py`，依赖 Python 标准库。

仅检查已提交的 JSON（不需要旧服务器、Docker、NPU）：

```bash
cd rl-training-toolkit
python3 tools/verify_archived_evidence.py --output ./archived_audit.json
```

提供真实数据文件后加做 SHA-256：

```bash
python3 tools/verify_archived_evidence.py \
  --amlsim-test /data/amlsim/rl/test.parquet \
  --finqa-rl-dir /data/finqa_rl \
  --output /secure/local/archived_audit_with_data.json
```

**重要**：这些路径是占位符，不证明旧数据仍然存在。旧数据集未恢复时，工具将报告 `NOT_CHECKED` / `skipped`，而不是显示数据已通过。若由不同 Pandas/PyArrow 版本重建出的 Parquet 字节不同，应登记新数据版本，不修改历史报告硬凑哈希。

## 5. 明确没有证明的事项

- 没有旧服务器镜像、权重、训练完整日志、完整 Rollout 和 Checkpoint：**不能重做原始推理验证或断言模型已恢复**。
- 旧 AMLSim 数据按同一合成规则分布生成，测试准确率接近饱和；三算法相差 0–2 个 FP，不能断言 PPO 普遍更好。
- `completed_with_errors` 是归档的真实状态，不能因为训练 Step 达到 150 就把它改为无异常完成。
- 没有核对原 `test.parquet` 文件的实际 SHA；也没有在新机器运行 `tools/verify_archived_evidence.py`，因此不能把离线工具的预计行为当作新机器的实测结果。
- FinQA 训练已有代码与历史冒烟文档，但 GitHub 尚未保留可替代新训练的完整长期实验与独立模型评价。

## 6. 下一次产生新可验证结果的门槛

先执行 R0/R1 新环境盘点和真实 NPU/依赖/补丁检查，再执行 R2 的 FinQA 官方数据和 Reward 验证，R3 新 SFT 基线，R4 同起点 GRPO/NGRPO 独立 dev 比较。**每个阶段必须上传/登记真实命令、退出码、SHA、可复验的指标生成脚本，才能标记 `DONE_VERIFIED`。**

后续新增真实结果时，请另建按环境基线和日期命名的报告，不要覆盖本文件的归档证据。
