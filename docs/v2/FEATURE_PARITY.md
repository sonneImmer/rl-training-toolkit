# 工作台功能与回归入口

| 既有能力 | V2 入口 | 回归与来源 |
|---|---|---|
| 实验列表 / 快照 | `/v2/` 左侧、单 Run 页面 | ExperimentStore 身份算法；V2 显式 source-index；HTTP 测试 |
| Step 曲线 | 概览、指标 | parse_log、read_step_metrics；原始日志路径保留在受控清单 |
| Rollout 与整组 | Rollout 筛选、分页、原文抽屉、整组定位 | 兼容 input/output/score 与 prompt/response/reward、数组展开 |
| 质量与学习信号 | 指标、字段发现、诊断 | 正误、Reward、Advantage、更新路径和 Actor 日志分别展示 |
| 稳定性规则 | 概览统计、诊断内置规则、自定义规则配置 | 七项内置判断复用 V1，独立于自定义事件；重建日志与隔离 Chromium 验证，真实回放待 P0-04 |
| 独立评测 | 概览中的逐次评测 | recorded checkpoint-path 与显式容器模型挂载关联；失败 attempt 单列 |
| 配置 / 环境 | 日志与环境 | 日志、配置和版本各自检索保存，预览脱敏 |
| 多实验 | 左侧多选后的比较入口 | 同图多线；指定基准与协议核验在 E 扩展 |
| 导出 | 每图 PNG/SVG/CSV/JSON；各表后端全量导出 | HTTP 导出测试验证 160 条跨页导出及 CSV 公式处理 |
| 旧 HTTP 页面与 API | `/`、`/api/experiments`、`/api/compare` | 旧响应格式保留；HEAD/GET 路径穿越测试 |
| CLI、Notebook、reporters | 既有模块入口 | 原有 pytest 回归 |

分阶段观测从可选 `EvidenceWriter` 进入 JSONL 分片，经 `JsonlCursor` 和 `join_stages` 形成 V2 数据视图。旧 Rollout 继续从原 Step 文件解析。观测写入没有部署到历史容器。

## 运行与构建

```bash
cd frontend
npm ci --ignore-scripts
npm run build
```

运行端仅需 Python，预构建资源随 Python 包发布。

```bash
rl-dashboard --runs-root "$RUNS_ROOT" --state-dir "$STATE_DIR" \
  --source-index "$SOURCE_INDEX" --host 127.0.0.1 --port 8766
```

V2 地址为服务器 `8766` 端口的 `/v2/`，原页面入口为 `/`。现有旧服务的 `8765` 端口继续可访问。source-index 是受控本地文件，由 `tools/prepare_v2_sources.py` 从现有运行生成。新增运行后可生成新清单并重启 V2 服务，或省略清单使用日志自动发现。

浏览器回归使用 `node frontend/tests/workbench.spec.mjs`，`WORKBENCH_URL` 指定地址，`WORKBENCH_TEST_OUTPUT` 指定受控截图目录。测试依赖本机 Chromium，可通过 `PLAYWRIGHT_BROWSERS_PATH` 指定已安装版本。
