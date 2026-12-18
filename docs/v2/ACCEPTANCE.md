# V2 验收记录

## 阶段 A · 2026-12-18

开发基线 `e435ba3`。独立分支 `feat/dashboard-v2`，两个既有工作树的暂存、未暂存差异及未跟踪文件已保全到服务器受控归档。原始运行保持原址。

`PYTHONPATH=<test-deps>:src python -m pytest -q` 基线为 350 passed、1 failed，失败来自历史 AMLSim 测试缺 pandas。`tests/test_experiment_bundle.py` 扩展后为 4 passed，覆盖 sidecar、SFT 日志、路径穿越与禁止覆盖恢复目录。

执行 `tools/preserve_history.py`，退出 0。发现并归档 93 个历史运行目录、3,757 个证据文件，导入全新目录后逐文件大小及 SHA-256 校验通过，未封存文件为 0。旧小样本、HPO 和 FULL-V1 记录在本地 inventory 中分别标注。归档 SHA-256 为 `02b0eef542d592cdb247fec03c260795b38248d5d6be57a8f84738f2785391e2`。原件快照、导出包、恢复副本及本地 inventory / checksums / restore_check 均在受控存储。

已找到服务器原版机制诊断脚本及 FULL-V1 启动器，另存副本和散列。Checkpoint 保留原址，已盘点大小和可访问性，分片逐一重算 SHA-256 待完成。此阶段结论为证据文件归档及恢复已验证，权重归档仍有缺口。原始 logs、预测、路径及权重未进入 Git。

## 验收层次

| 项目 | 状态 |
|---|---|
| 工程基线 | 350 项通过，1 项依赖缺失 |
| 服务器日志与预测归档 | 已校验归档、已恢复验证 |
| Checkpoint | 已发现、原址可访问，分片重算待验证 |
| 实时工作台 | 阶段 B/C 待实施 |
| 全程回放与浏览器 | 阶段 F 待实施 |

## 阶段 B · 2026-12-18

新增只读 source-index，服务器盘点映射 65 个独立运行根，训练日志、外置评测、SFT 无 Rollout 和容器退出码分别关联。评测通过服务器记录的 checkpoint-path 关联，保留每次 attempt。

新增完整行 JSONL 增量游标，覆盖追加、半行、重写、删除后的重建、重复刷新与重启。可选分片 EvidenceWriter 独立验证 generated / selected / updated 证据，按 run / rank / step / attempt / uid / rollout_id 去重关联，未部署到历史训练环境。

动态字段按来源、路径、粒度和版本编目，支持布尔比率、数值均值、低基数类别计数、覆盖与类型冲突。自定义配置保存在独立 state-dir，使用版本冲突检测。新增阶段化写入和读取测试，定向测试共 10 passed。对应测试为 `tests/test_workbench.py` 和 `tests/test_experiment_bundle.py`。实时 HTTP 和浏览器在 C/F 验证。
