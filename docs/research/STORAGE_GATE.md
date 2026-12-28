# 训练空间控制 · 2026-12-28

适用于 Smoke、SFT、配对、正式 RL、评测、归档和恢复。Sol 在现有 Codex Goal 内执行。此文给出启动和运行操作，不安装守护进程。平台及原有更严限制优先。

## 先算实际峰值

1. 查在途作业和锁。在作业实际用户、容器和挂载环境中用 findmnt -T、df、配额工具及历史 du 核实输出、缓存、临时目录、Ray spill、日志、评测和导出目标。确认宿主与容器映射、配额、写权限及 inode。同盘目录合并计算，不能重复使用同一份可用空间。不同盘不能相加。跨盘共享配额再单独验算合计。不能用历史的 946 GiB 直接放行。
2. 核实最终生效配置和末步强制保存行为。仓库 finance_risk/run_finance_grpo.sh 和 amlsim/run_amlsim_rl.sh 的 SAVE_FREQ 默认等于 TOTAL_STEPS；一步也可能完整落盘。以服务器实际入口为准，禁止仅靠 save_freq=-1 假设不会写。按同模型、同精度、相同分片方式的检查点实测或可解释上界估算模型、优化器、调度器和其他状态，汇总全部 rank。无可比记录时按配置和参数量保守推算并核验，不拿模型文件大小代替完整训练状态。
3. 分写入时点列出剩余新增保留量与同时存在的临时副本，取峰值 P。包含双臂保留、旧新检查点重叠、聚合/转换临时文件、日志、原始 Rollout、评测、缓存、失败重试和同时进行的 CPU 工作。已写且已体现在 df 中的字节不重复算，不预扣计划清理收益。文件数同法估算。冒烟首臂前算两臂，第二臂前按实际剩余量重算；正式阶段单独核算。若门禁依赖非必要导出，可将其错峰后重新计算，不能取消必要采集、验收或恢复材料。
4. 本批默认预留输出盘 100 GiB，独立临时/缓存盘 10 GiB。同盘取较大值。若一次监测间隔加安全退出期间的额外写入上界更大，或平台要求更高，按更大值设置预留。另给 P 和文件数加 20% 估算余量。有效可用量取文件系统与实际剩余配额较小者。必须严格大于预留加估算需求，inode 也须留正余量。数值是本批保守策略，可依据实测另行校准，不能为通过本次检查自行降低。

## 只读检查

在 Bash 中加载下面函数，使用 GNU df。参数依次为已存在的可写目录、剩余峰值 MiB、预计新增 inode 数、可用配额 MiB、可用配额 inode 数、预留 MiB。需求向上取整，配额向下取整。确认该维度无额外配额才传 none，查不到传 unknown。预留值由调用方按上文确定。不要把示例值作为真实预算。

```bash
check_rl_space() (
  export LC_ALL=C
  set -o pipefail
  # dir  peak_MiB  peak_inodes  quota_free_MiB|none  quota_free_inodes|none  reserve_MiB
  if (( $# != 6 )) || [[ ! -d $1 || ! -w $1 ]]; then echo UNKNOWN; exit 2; fi
  path=$1; peak=$2; files=$3; q=$4; qi=$5; floor=$6
  disk=$(df -BM --output=avail -- "$path" | tail -n 1) || { echo UNKNOWN; exit 2; }
  nodes=$(df --output=iavail -- "$path" | tail -n 1) || { echo UNKNOWN; exit 2; }
  read -r free <<< "$disk"; free=${free%M}
  read -r ino <<< "$nodes"
  for x in "$peak" "$files" "$floor" "$free" "$ino"; do
    [[ $x =~ ^(0|[1-9][0-9]{0,15})$ ]] || { echo UNKNOWN; exit 2; }
  done
  (( peak > 0 && files > 0 && floor > 0 )) || { echo UNKNOWN; exit 2; }
  for x in "$q" "$qi"; do
    [[ $x == none || $x =~ ^(0|[1-9][0-9]{0,15})$ ]] || { echo UNKNOWN; exit 2; }
  done
  # df rounds up
  (( free > 0 )) && free=$((free-1))
  if [[ $q != none ]] && (( q < free )); then free=$q; fi
  if [[ $qi != none ]] && (( qi < ino )); then ino=$qi; fi
  margin=$((free-floor-(peak*12+9)/10))
  imargin=$((ino-(files*12+9)/10))
  printf 'free_MiB=%d margin_MiB=%d inode_margin=%d\n' "$free" "$margin" "$imargin"
  if (( margin <= 0 || imargin <= 0 )); then echo HOLD; exit 1; fi
  echo FIT
)
```

每个文件系统调用一次，例如输出盘使用 `check_rl_space "$output_dir" "$peak_mib" "$peak_files" "$quota_mib" "$quota_files" "$reserve_mib"`。FIT（0）只表示输入预算可容纳，HOLD（1）表示不足，UNKNOWN（2）表示无法核实。逐盘记录时间、run_id、阶段、挂载标识、配置摘要、估算来源、预留、两项差额和结果。所有目标 FIT 且共享配额、原门禁和其他前置检查通过，才可在单作业锁内复核后启动。不要把 FIT 写作训练 PASS。

## 运行中和恢复

- 由现有调度监控或 Sol 前台持续复核，建议每 60 秒一次；高写入期缩短间隔，提交下一臂、保存、合并、评测、导出前额外检查。无法逐次拦截的框架内写入提前一次性计足。不得依赖聊天轮询实现硬限额；无人值守需有可持续的监控或已有隔离配额保护。
- 剩余空间不足以覆盖余下计划或监测失效时，禁止新阶段和可选写入。立即核实正在写的文件及安全退出所需空间。不能确认可安全完成时，通过已有作业管理器有序停止本作业，防止退出自动另写未预留的大检查点。触及预留线或 inode 即将耗尽时立即请求安全停止，不等待下一轮。不得强删正在写的目录。
- 不自动删除历史权重、优化器、检查点、原始日志、Rollout 或他人文件。优先使用已授权且空间足够的独立目录、推迟可选导出、复用校验过的只读缓存。不得通过自动清盘或牺牲两臂可比性放行。
- 保留最后完整可恢复点，未完成分片隔离标记。记录缺口、原因和恢复条件，受影响项写 BLOCKED。其他任务逐项独立预算，不能在已触及预留线的盘上换任务继续写。全部不满足时仅做安全的只读工作并报告最小缺口。恢复前复核作业、完整性、剩余时限与容量，沿用已验收进度，禁止重复启动。
