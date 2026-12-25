# Sol 当前阻塞复核 · 2026-12-25

本地队列 71 项：28 项通过、8 项阻塞、35 项待办。`python3 tools/sol_next.py` 返回 `RECHECK`，暂无可执行任务。队列回归测试 9 项通过。尚未启动训练。

- `MATH-SMOKE`、`CODE-SMOKE`、`RISK-SMOKE`、`CREDIT-SMOKE`、`TATQA-SMOKE`、`CONVFINQA-SMOKE`、`AML-SMOKE`：已获得本机 NPU 使用授权，设备检查显示 8 张卡健康且无运行进程。仍缺明确可用的墙钟额度。启动前复查设备并核实全局单作业锁，配置硬超时，每算法最多更新一步。建议首项数学两臂合计 2 小时，尚未计入预算。
- `P1-INSIGHT`：缺可归属到单次 Run 的历史 RL-Insight 阶段 Trace 或监控快照，取得后进行时序回放。
