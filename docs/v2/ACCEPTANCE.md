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

## 阶段 C · 2026-12-18

React 19.2.0、TypeScript 5.9.3、ECharts 6.0.0 已锁定依赖并预构建，`npm run build` 退出 0。沿用 Python HTTP 服务，新增 `/v2/` 与 `/api/v2/`，旧路由保留。运行端通过本地资源启动，浏览器回归阻断所有跨源请求。

真实服务器已启动 `8766/v2/`，使用独立 state-dir 与经核验的 source-index。接口读到 GRPO 的 625 步 / 25,000 条 Rollout、NGRPO 的日志 172 步 / Rollout 173 步 / 6,920 条，以及 SFT 独立日志。核验中修正 SFT 末步解析和 Base 评测归属，失败评测 attempt 与成功复评分别保留。

HTTP 新增 4 项测试通过，验证实时接口、旧路由、跨页导出、来源校验、脱敏及路径越界。Chromium 实测 10 项交互检查通过，耗时 18.6 秒，页面异常 0，包含刷新焦点、暂停跟随、PNG/SVG、样本分页/原文、日志检索、字段发现和 390px 窄屏。截图保存在服务器受控目录，初轮截图中文字体缺失已列入最终浏览器复验。

三条正式运行的 174 个 Checkpoint 分片已原址重算 SHA-256，累计 720,797,780,766 字节，所有文件读前读后大小与 mtime 一致。分片清单和散列留在受控归档，权重原址保留。

## 阶段 D · 2026-12-18

接入既有规则、质量、组信号和机制诊断。样本按条件筛选后分页，区分 Actor 日志、更新路径标记、有效信号与参数增量缺失。阈值按记录步评估并支持恢复、断流、历史重算、事件跳到样本；旧事件明确标为刷新观察。旧状态另归档 29 个对象、112 个文件，恢复校验通过。修正相对检查点路径关联，两次 Step156 attempt 分列。定向测试 10 passed，前端构建退出 0。
