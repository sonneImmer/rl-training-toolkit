# V2 工作台界面示例

用两条合成运行打开实际 V2 前端，查看概览、曲线、Rollout 表格和多运行对照。示例会创建独立的数据目录，无需模型或训练。

```bash
demo=$(mktemp -d)
python3 tools/workbench_demo.py "$demo/runs"
PYTHONPATH=src python3 -m rl_diagnostics.dashboard \
  --runs-root "$demo/runs" --state-dir "$demo/state" \
  --host 127.0.0.1 --port 8766
```

在浏览器打开 `http://127.0.0.1:8766/v2/`。如果该端口已有工作台运行，给示例服务指定一个空闲端口。

真实服务器的归档、训练日志回放与测试结果见 [V2 验收记录](ACCEPTANCE.md)，当前进度及剩余项见 [任务板](../research/TASK_BOARD.md)。
