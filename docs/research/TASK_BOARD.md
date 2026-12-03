# 研究任务看板与 Agent 统一交接（唯一全局状态账本）

> v1.0 · 2026-12-03 · 上级：[研究总控](../RESEARCH_MASTER_PLAN.md)，正式协议：[EXPERIMENT_PROTOCOL](EXPERIMENT_PROTOCOL.md)，验收：[Acceptance-First](../ACCEPTANCE_FIRST_EXECUTION_PLAN.md)。  
> **状态说明**：下表是根据截至 2026-12-03 的代码/文档**静态审计**建立的待办；**没有在重装服务器上执行新训练/单测/浏览器测试**。已有源码≠已通过本轮新指标契约。文档完成仅为 `SPECIFIED`。

## 0. 唯一任务 ID 与冲突消解

- `RES-00..07` **研究阶段**；`R0..R5` **服务器恢复门禁**；`A0..A4` **数据/Reward 工程**；`B0..B4` **Actor 机制**；`D0..D3` **跨任务实验工程**；`E0..E3` **RL-Insight 成本工程**；`UI-00..09` **界面**；本表为统一索引。
- **旧命名冲突**：`docs/ACCEPTANCE_FIRST_EXECUTION_PLAN.md` 的 `A3` 指“Parser→Snapshot→API→UI 端到端”，而 `docs/ABDE_AGENT_EXECUTION_CHECKLIST.md` 中 `A3` 指“难度、Reward 健康度和条件性建议”。**两者不视为同一任务**。本看板分别引用为 `AC-A3-E2E`（验收文档 A3 章节）和 `ABDE-A3-HEALTH`（A/B/D/E 文档 A3 章节），无需立刻改名/破坏旧引用；Agent 交付不得只写“完成 A3”。
- **旧 `E0–E3` 冲突**：`docs/EXPERIMENT_MATRIX.md` 的 E0–E3 是风控早期运行编号；`ABDE` 的 E0–E3 才是 RL-Insight 工程任务。新正式训练以 `run_id` 唯一标识，不使用这些旧 E 编号。
- **旧 `M0–M6`** 是旧基准实施主线，不复写既有工作。映射：`M0/M1→RES-00/01`、`M2/M3/M5→RES-01..04`、`M4→代码扩展，须沙箱`、`M6→RES-04..06`。
- 发现专项文档和本看板依赖冲突时，以总控/正式实验协议决定研究顺序，以 Acceptance-First 决定完成证据，以专项源代码决定技术事实；记录冲突及解决方式，不静默改旧数字。

## 1. 全局阶段状态（不能把旧历史打勾到新服务器）

| 阶段 | 当前保守状态 | 关联任务/门禁 | 交付关键证据 | 本轮下一动作 |
|---|---|---|---|---|
| `RES-00` 研究协议与指标审计 | `SPECIFIED；验证待执行` | `A0`、`UI-00`、`D1`，`R0` 可并行 | frozen protocol、metric inventory、黄金测试、比较资格 | **从 A0 或 UI-00 中只认领一个小任务** |
| `RES-01` 三任务数据画像 | `BLOCKED/待数据恢复` | `A1/A2`、`D0`、`R1/R2` | 官方来源、split/泄漏/许可、Verifier、Reward、难度覆盖 | 核对 FinQA 与 MATH 的数据/等价验证 |
| `RES-02` Base/SFT/难度标定 | `BLOCKED/待新 SFT` | `R3`、A3 难度契约 | 每任务 Base/SFT hash、dev、`p0` 采样、备份恢复 | 先完成 SFT EOS/Checkpoint 冒烟 |
| `RES-03` GRPO/NGRPO 主实验 | `BLOCKED/未启动` | `R4`、`D1/D2`、`A2` | Pilot→多 seed、独立评测、全量审计 Run | 先 FinQA 1 Step、再同任务 Pilot |
| `RES-04` 机制/梯度研究 | `TODO；部分旧基础代码` | `B0/B1/B2`、`E0/E1`、`UI-07` | 实录 Actor Loss/Clip/Ratio、分层证据 | B0 新镜像实现核对，B1 离线公式测试 |
| `RES-05` 单变量消融 | `TODO；无新实验` | `D2`、`B3/B4` | 改动配置 diff、质量/计算成本和负例 | 由 Pilot 选择真实瓶颈后才能提出 |
| `RES-06` 跨任务归纳 | `TODO；无复验` | `D3`、`E2/E3` | 每任务 Δ(SFT) 、多 seed、误差/失败/成本 | 先完成 RES-03 合格对照 |
| `RES-07` 实证 Skill | `TODO；仅旧不成熟 Skill 草稿` | `D3`、`E2`、`UI-09`、[Skill 规范](SKILL_EVIDENCE_SPEC.md) | 有条件与不适用边界的 Skill + 黄金回放 | 禁止按未经校准阈值直接生成推荐 |

`BLOCKED` 在上表表示当前没有新服务器已确认的前置证据，并非断言服务器硬件损坏。`TODO` 不是未编写任何旧源码。

## 2. 近期开工队列（可并行大方向，但每个 Agent 一次一项）

| 优先序 | 工单 ID | 前置 | 可执行最小任务 | 严格交付/验收 | 不允许干的事 |
|---|---|---|---|---|---|
| P0 | `A0-METRIC-AUDIT` | 仓库即可 | 冻结 Group/Reward/Advantage 统计字典，验证黄金 fixture 映射（含 UID/分母/未评估） | 指标字典 + 实际单测/预期对比；若没运行显示 `SPECIFIED` | 把旧 `effective_group_ratio` 改名当新 Reward 可区分率 |
| P0 | `UI-00` | 仓库即可 | 六张曲线和全部底层字段清单；DOM→API→Raw 来源链 | `docs/dashboard/METRIC_INVENTORY.md` 等三个审计文档 | 立即删除/重写旧 UI 或启动训练 |
| P0 | `R0` | 需要授权新服务器 | 只读 NPU/磁盘/镜像/模型/网卡盘点 | 脱敏环境清单+遗失资产矩阵+日志/Exit Code | 擅自格式化磁盘/开始长训练 |
| P0 | `A1-VERIFY-CONTRACT` | A0 | FinQA+GSM8K 统一验证与 Reward 数据契约 | Verifier 异常/策略切换/Reward 上限黄金测试 | unknown→错误/零 Reward |
| P0 | `D0-DATA-AUDIT` | A1，可先审计协议 | 来源、license、split 哈希、重复/泄漏审查 | 每数据集 manifest + 负例测试 | 测试集参与采样/调参 |
| P0 | `A2-GROUP-ORACLE` | A1 | 6 Group `1/4`、`3/5`、`2/4` 及边界/缺失断言 | 实际 `pytest`、独立 Oracle、API/CSV 待完成项 | 用模型 Reward 推断 correctness/gradient |
| P0 | `R1/R2` | R0 | 镜像/verl/patch + 官方数据恢复 | 镜像与版本记录 + 数据/Reward hash + 可运行预检 | 复用旧环境结果作为新 run |
| P0 | `D1-COMPARE-CONTRACT` | D0/A2 | 数据、SFT hash、seed/预算可比性判定 | 变更任一关键条件后拒绝“严格可比” | 把不同任务直接按 Accuracy 排名 |
| P1 | `RES-02-FIRST-SFT` | R0–R3 + 数据验收 | 首条 FinQA Base/SFT 与固定难度成功率（不能跳过数据） | 可恢复 SFT checkpoint、`p0` 来源/不确定区间、独立 dev | 不保存 checkpoint / 用训练成功率称绝对难度 |
| P1 | `RES-03-FIRST-RL` | 首条 SFT、A2/D1、R4 | FinQA GRPO/NGRPO 各 1 Step Smoke → Pilot | Run Manifest、Advantage/Group 证据、dev/成本 | 把单 seed/150 Step 当算法胜负 |
| P1 | `B0/B1` | 源码、真实 verl 环境用于 B0 | 实际 Loss 路径审计 + 小张量公式 Oracle | Loss/Clip/Mask 计算与可用性证明 | 在无 Actor 数据时伪造 Token 梯度 |
| P1 | `UI-01..05` | UI-00；UI-04 需 A2 | 五模块展示、Registry、难度版本与缺失状态 | 真实单测+浏览器+旧 API 回归 | 用“0”表示“未记录” |
| P2 | `B2..B4, E0..E3, UI-06..09` | 根据专项门禁 | 真实 Actor/质量/成本对照及展示 | 带版本与来源的证据，UI 独立评测 | 在未授权服务器上运行埋点长训练 |
| P2 | `RES-05..07` | RES-03/04/06 的合格实验 | 消融、多 seed 跨任务归纳、Skill | 数据支持的机制/负例/复验测试 | 经验阈值当公理 |

**执行选择规则**：优先 `A0-METRIC-AUDIT` 或 `UI-00` 之一；如果新服务器授权已就绪，`R0` 是独立并行任务，不要求先完成 Dashboard。上述建议不是强制先花几周改 UI，研究的首个实跑目标始终是 **FinQA Base/SFT → 同起点 GRPO/NGRPO**。

## 3. Agent 每次交付强制字段

```yaml
task_id: A0-METRIC-AUDIT
research_stage: RES-00
head_sha: "<git SHA read before modification>"
branch: "<actual branch>"
result_status: "SPECIFIED | UNIT_VERIFIED | INTEGRATION_VERIFIED | RUNTIME_VERIFIED | FAILED | BLOCKED | INCONCLUSIVE"
changed_paths: []
executed_checks:
  - command: "<actual command>"
    exit_code: null
    passed: null
    evidence_path: null
expected_vs_actual:
  expected: null
  actual: null
blocking_reasons: []
evidence_manifest: null
next_one_task: UI-00
```

只有真实执行过的检查才可以填退出码、`passed` 和证据。成功时必须能从当前仓库 hash、原始样本/数据版本/真实模型与日志复算；测试失败不可隐藏。若本次只提交文档，只能写“文档规范落地”，不能升级研究或训练验收级别。

## 4. 本轮文档重组记录

| 日期 | 事件 | 实际范围 | 实验状态 |
|---|---|---|---|
| 2026-12-03 | 建立唯一总控计划、正式实验协议、任务看板与 Skill 证据规范；旧专项文档仅加入口指引 | **文档组织**，未修改 verl/Trainer、指标计算或 Dashboard 代码 | 新服务器没有新训练结果；全部新 Run 为待执行 |

后续 Agent 在这里追加真实任务事件和 Commit/证据路径；不可把计划创建当作 `RUNTIME_VERIFIED`，不可自动把旧文档中的`已完成`转换成当前状态。迁移和恢复操作先校验版本，保护旧引用。
