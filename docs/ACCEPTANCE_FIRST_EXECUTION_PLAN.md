# RL Training Toolkit — 验收驱动执行总计划（Acceptance-First v2）

> **2026-12-14：本文件是指标/验收方法参考，不负责排期或授权。当前仅执行 [FINQA-FULL-DATA-01](research/FINQA_FULL_V1_RUNBOOK.md)；禁止因读到旧 R0–R5 或 A/B/D/E 步骤而自行启动 NPU 长训练。**

> **2026-12-03 研究主线重组：** 统一研究总入口为 [RESEARCH_MASTER_PLAN.md](RESEARCH_MASTER_PLAN.md)，全局任务状态/依赖唯一入口为 [research/TASK_BOARD.md](research/TASK_BOARD.md)。本文件保留其原专项任务/技术细节和历史事实；当研究优先序/完成状态与总控冲突时，以总控、任务看板和实际验证证据为准。当前新服务器训练仍未在此轮复验。


> 日期：2026-12-01；适用项目：`sonneImmer/rl-training-toolkit`。  
> **性质：新执行标准与待办，不是功能完成报告。** 此规范优先于旧文档中笼统的“已实现、已支持、已测试”描述；旧文档继续保留实验历史和需求背景。  
> 已核对源码：`src/rl_diagnostics/analyzers/group_signal.py`、`schemas/data_models.py`、`tests/test_group_signal.py`、[A/B/D/E 原计划](ABDE_AGENT_EXECUTION_CHECKLIST.md)、[当前 FinQA-FULL-V1 运行规范](research/FINQA_FULL_V1_RUNBOOK.md)。每次实施前重新检查 HEAD。

## 1. 目标：让用户能判断到底完成了哪里

不再以“有类、有函数、有图表”作为完成条件。**每个 Agent 任务必须先交一份可独立推导的预期，再提交实现，最后交实际验证证据。**

五个状态：
- `SPECIFIED`：公式、输入、分母、输出、异常分支、验收案例和预期都冻结。
- `UNIT_VERIFIED`：目标实现对人工黄金样例、反例、边界、属性/变形测试实际通过，命令、退出码与报告有据可查。
- `INTEGRATION_VERIFIED`：从原始输入到 Parser、Analyzer、Snapshot/API、Web/报告，指标数值、分子、分母和缺失状态一致；无同源函数冒充独立 Oracle。
- `RUNTIME_VERIFIED`：在**本次重装后的真实服务器**上，用可信、未被篡改、可追溯的新 Rollout/Verifier/模型/数据版本独立复算并复核；重装前记录不算。
- `FAILED` / `BLOCKED` / `INCONCLUSIVE`：明确失败断言、缺失依赖或证据不足；不能悄悄降级为 `DONE`。

`SPECIFIED` 是计划通过，**不是实现通过**。`UNIT_VERIFIED` 不等于 `RUNTIME_VERIFIED`。每项功能单独存储最高验证层级；任何失败需在报告展示。禁止按“完成百分比”掩盖缺失层级。

### 1.1 所有任务统一的五问

1. **对象是谁？** 具体输入数据版本、Group 身份/Step、算法实现版本、Reward/Verifier 版本。
2. **预期是什么？** 可手算的预期 JSON：分子、分母、值、覆盖与状态、单位、容差。
3. **什么情况下不能计算？** 缺失、重复/乱序、身份不可靠、分母为零、版本冲突、服务器/沙箱未就绪。
4. **怎样证明？** 黄金测试 + 错误注入 + 从原始记录重放 + 独立参考计算 + 原始测试命令/退出码。
5. **用户如何验收？** 查看 `acceptance_report.json`：`expected` / `actual` / `passed` / 证据链接 / 验证层级 / 未达项。

## 2. 首个不可变验收样例：A1/A2 的 6 组数据

规范文件：[`tests/fixtures/group_metrics_acceptance_v1.json`](../tests/fixtures/group_metrics_acceptance_v1.json)。这个文件是**人工设计的黄金 Oracle**，不是模型生成或已跑训练结果。需要把它读取为真正测试输入；不能仅对它的 `expected` JSON 做“自我比对”就宣称 Analyzer 通过。

每组预期 4 个 Response，同一 Step。测试假定 Group 身份必须是 `explicit + resolved`；标签、Reward 或 Advantage 允许单独缺失，各指标**分别**决定可评估分母。

| Group | Correctness | Reward | Advantage | 正误混合 | Reward 可区分 | 非零优势组 |
|---|---|---|---|---|---|---|
| G1 | 对错错错 | 1,0,0,0 | 1,-1,-1,-1 | **是** | 是 | 是 |
| G2 | 全错 | 0,0,0,0 | 0,0,0,0 | 否 | 否 | 否 |
| G3 | 全错 | .2,.4,.7,.8 | -.5,-.2,.2,.5 | 否 | **是** | 是 |
| G4 | 全对 | 1,1,1,1 | 0,0,0,0 | 否 | 否 | 否 |
| G5 | 对错**未知**错 | 1,0,0,0 | 全缺 | 不可评估 | **是** | 不可评估 |
| G6 | 对错错错但 **Group 身份不可靠** | 1,0,0,0 | 1,-1,-1,-1 | 不可评估 | 不可评估 | 不可评估 |

### 2.1 三个必须精确得到的输出

- `correctness_mixed_rate`：分子 1、分母 4、值 **0.25**；G1 虽然可能被旧代码标成 `mostly_wrong`，仍必须算“至少一对一错”。
- `reward_informative_rate`：分子 3、分母 5、值 **0.60**；G3 全错但部分 Reward 不同，G5 尽管 Verifier 缺失仍可比较 Reward。
- `nonzero_advantage_group_rate`：分子 2、分母 4、值 **0.50**；至少一条非零优势且该 Group 的预期优势**全部**可信存在才计分母，G5 的“部分或无记录”必须单独列出。
- 辅助覆盖：可靠 Group 5/6；完整正确性 Group 4/5；完整 Reward Group 5/5；完整 Advantage Group 4/5。**Group 覆盖率**和**Response 级覆盖率**使用不同字段。
- 当合格分母为 0：`{"numerator":0,"denominator":0,"value":null,"status":"not_evaluated"}`，**不能输出 0%**。

### 2.2 数学与边界约定

- `Mixed Correctness` 只需完整二元标签且 `0 < 正确数 < G`；不依赖旧 `mostly_correct/mostly_wrong/mixed_correctness` 分类。
- `Reward Informative` 至少存在一对 `|r_i-r_j| > max(abs_epsilon, rel_epsilon * max(max_i |r_i|, fallback 1))`；本黄金样例使用绝对容差 `1e-6`、相对容差 `1e-4`。该**新指标**不等于旧 `effective_group_ratio`（后者还看可区分 Pair 比例阈值）。
- `Nonzero Advantage Group` 先要求每条预期 Response 有一个有限数值 Advantage，再看是否有 `|A_i| > 1e-6`。相同 Reward 不要求优势为零：NGRPO/PPO 可为非零。
- `UID` 必须可追溯到真实采样 Group，不能按 Prompt 文本相同就把不同采样批次合并。记录 `experiment_id, global_step, group_uid, generation_attempt, rollout_id`，处理不同算法/Step 或重复 ID 冲突。
- `null`/NaN/Infinity、重复 Response ID、漏 Response、Verifier 异常或 Reward 未记录时，**分别**记录不可评估原因，不挤入分母。
- 不将 `Reward > 0` 直接视为正确；Reward–Correctness Agreement 必须有声明的 Reward→正误映射/阈值与版本，否则为 `not_applicable`。

### 2.3 黄金样例以外的反例与变化测试

| ID | 操作 | 必须观察到的结果 |
|---|---|---|
| T-01 | G1 的唯一正确标签改为错误 | 混合率由 1/4 → **0/4**；Reward 率不变 |
| T-02 | G1 的 Reward 全设为 0 | Reward 可区分率由 3/5 → **2/5**；正确性率不变 |
| T-03 | G3 的 Advantage 全设为 0 | 非零优势率由 2/4 → **1/4**；Reward 率不变 |
| T-04 | 所有可靠组的正确性全设为 null | `correctness_mixed_rate.value=null`，`denominator=0`，`not_evaluated` |
| T-05 | G3 只有 3/4 条 Advantage | G3 不进入完整优势分母，分子 1、分母 **3**；另报缺失 1 组 |
| T-06 | 打乱 JSONL 顺序、拆分为多批、重复刷新 | 最终统计**不变**；重复录入相同记录不得重复累计 |
| T-07 | 新增其他 Step 中同名 Group UID | 不能与 Step 1 的 Group 合并 |
| T-08 | G6 改为“Prompt 推断身份” | 仍不得进入严格可信组统计；可另报推断覆盖 |
| T-09 | Reward 两数差值小于容差 | 不应触发 `reward_informative` |
| T-10 | 所有可评估 Group 不存在 | 指标显示“不可评估”，而非正常或 0% |
| T-11 | NGRPO 全错同质 Reward 但实际非零负 Advantage | Reward 可区分为否，优势可能非零，**不能误报互相矛盾** |
| T-12 | PPO 同质 Reward + GAE 非零 Advantage | 不能以 GRPO 相对组规则断定 PPO 没有更新信号 |

## 3. A0/A1/A2/A3/A4：逐项可执行验收

### A0 — 指标语义审计（依赖：仓库即可；当前状态：待验证）

- **交付**：`docs/metrics/MEASUREMENT_CONTRACT_V1.md`，逐指标写公式、分母、身份要求、缺失、容差、历史字段映射和 `source`；本黄金样例作为附件。
- **命令**：`python3 -m json.tool tests/fixtures/group_metrics_acceptance_v1.json >/dev/null`；`pytest -q tests/test_group_signal.py`。这些是**拟运行**命令，不表示已经实际运行。
- **验收**：逐项指出现有 `correctness_type`、`effective_group_ratio`、`advantage_recorded_groups` 与新口径的差别；承认历史可能不能补算；为本计划 12 个测试写出预期。
- **失败**：把“多数错误”当“无混合”、把“任意 Advantage 已记录”当“完整覆盖”、把未记录显示为 0%。

### A1 — 统一 Verifier/Reward 契约（依赖：A0；当前状态：待实现/验证）

- **交付**：向后兼容的 `CanonicalSample`、`VerificationResult`、`RewardResult` 标准化接口；映射至少两个不同任务格式（FinQA + GSM8K）；训练 Reward 与独立正确性分离。保留现有 `evaluators/` API。
- **最小验收样例**：代码 10 个单测过 7 个：`is_correct=false`、`verification_score=0.7`；Binary Reward=0、Partial Reward=.7，但 `is_correct` 不变。此处为接口逻辑合成样例，不授权运行不可信代码。
- **故障注入**：`verifier_error` / `blocked` → `is_correct=null`、`reward=null` 或显式拒绝进入训练；绝不悄悄变成 Reward=0。状态/布尔值冲突要拒绝，字段丢失可迁移但须标注明细。
- **版本/参数**：样本 ID、任务/数据集版本、Verifier/Reward Policy ID 和版本、Reward 分量/上下界、来源与错误码；若 NGRPO 虚拟最高奖励不匹配 Reward 实际上限，配置检查失败。
- **测试计划**：新增 `tests/test_verification_reward_contract.py`；至少覆盖字段映射、策略切换、不变量、异常、奖励越界、JSON round-trip、历史 Rollout 兼容。
- **验收**：所有新测试通过 + FinQA/SFT/旧报告离线解析不回归；仅定义 dataclass 不构成完成。禁止复用不可信 `code_evaluator.py` 子进程作为安全沙箱。

### A2 — Group 统计与证据覆盖（依赖：A1；当前状态：已有旧实现、未按新契约验收）

- **交付**：在现有 `analyzers/group_signal.py` 中增加统一聚合与分母/覆盖率，不平行复制另一份计算器；复用 `parsers/rollout_parser.py` 的可靠身份。
- **测试计划**：`tests/test_group_metrics_contract.py`，逐条断言上述黄金样例 1/4、3/5、2/4 与 T-01～T-12；附独立轻量 Oracle（**不能直接调用待测 Analyzer 来算 expected**）。
- **验收**：`actual` 与 `expected` 精确一致（浮点 `abs_tol=1e-12`）；读写和多次加载不改结果；旧 `effective_group_ratio` 原语义保留或版本化迁移；异常不伪造“有效”。
- **失败**：修复其中一条黄金用例却让旧 Group 测试失败；只能看到百分比看不到分子、分母、状态、来源。

### A3 — Parser → Snapshot → API → UI/报告端到端（依赖：A2）

- **交付**：合成完整 JSONL 和对应验证证据，用工具真实路径解析、聚合，加载 `ExperimentStore`/API，再渲染 UI/HTML。
- **验收**：三项指标在 Group、Step、API、HTML 数值一致；每处显示分子/分母/覆盖率/`not_evaluated`；错误的 Group UID、缺 Record、跨 Step 混合不破坏正确指标；至少测试自动刷新多次、卡片展开状态。
- **测试计划**：`tests/test_group_metrics_integration.py` 和 Web 行为回归（优先真实浏览器；`node --check` **不等于**浏览器验收）。
- **失败**：只测 Analyzer，没有从原始 JSONL 到前端；共享一份错误计算的两个视图相等也不算通过，必须同时对照独立预期。

### A4 — 新服务器真实 FinQA 验收（依赖：A3、R0–R3，需授权）

- **交付**：官方 FinQA hash/Reward/Verifier、合法 UID 的至少一批完整 1-step Rollout、对应训练 Log/Advantage 与独立复算报告。
- **验收**：取至少一批完整 Group，**第二条独立参考实现**直接读原始 JSONL 重算分子/分母，结果与 Analyzer/API/报表一致；缺某项字段显示不可评估，不能靠模型猜填。
- **验证内容**：Group UID 完整性、重复/缺失、Reward 范围 [-4,4]（以实际版本为准）、NGRPO `max_reward` 匹配、Qwen3 `<think>` 格式黄金回归、真正训练 Exit Code 与文件 SHA。
- **失败/阻塞**：尚无真实服务器权限、镜像/数据/权重不可用，则最多 `INTEGRATION_VERIFIED`，不可标 `RUNTIME_VERIFIED`。

## 4. B/D/E：把统一验收方式推广到其余方向

以下保持原 [A/B/D/E 清单](ABDE_AGENT_EXECUTION_CHECKLIST.md) 的需求，但每项增加严格交付门禁。

| 任务 | 最小可独立推导样例 / 反例 | 应落下的证据 | 运行时门禁 |
|---|---|---|---|
| B0 实际 Loss 审计 | 对照真实服务器 verl 版本定位 Actor Loss、Mask、PPO epoch、Advantage 计算路径 | `algorithm_mechanism_manifest.json` + 文件/行号/配置 hash | 未拿到实际镜像时标 BLOCKED |
| B1 Ratio/Clip/Length Oracle | PPO 风格目标中：正优势 A=+1、ratio=1.3、上裁 1.2 → 正向饱和；负优势 A=-1、ratio=.7、下裁 .8 → 负向饱和；反号反向边界不能误报；对有效 Token log-ratio [ln2,-ln2] 的 GSPO 几何比率为 1 | 最小张量与 Loss 分支黄金测试，真实 formula/version | 测的是**实际启用 Loss**，不是泛化猜测 |
| B2 Actor 埋点 | 相同模型/数据/种子，埋点关闭与开启，训练 Loss/权重变化一致（按版本数值容差），实际 Update ID 正确 | patch apply/check/restore、开关前后 Exit Code、指标/性能开销 | 需 R0–R2 和短训练授权 |
| B3 机制诊断 | 缺 old/new log prob 时不能生成实测 GSPO Ratio；只有 `pg_clipfrac` 时不能判断正/负裁剪 | 机制卡的 `source/status/coverage`；证据不足不推荐确定切换 | 无 Actor 数据时 `INCONCLUSIVE` |
| B4 监控开销 | 有埋点/无埋点比较：记录生成量、额外字节、CPU/NPU 时间 | 重复短实验与开销报告 | 真实实验需授权 |
| D0 数据防泄漏 | 刻意构造 train/test 重复 Prompt、缺 hash、未知许可；全部拒绝进入严格对照 | `dataset_audit.json`、泄漏负例单测 | 训练前强制通过 |
| D1 比较资格 | 同起点 SFT hash/数据/Reward/Seed/预算才标严格可比；改一个字段就变 `not_strictly_comparable` | `comparison_eligibility.json`，拒绝原因准确 | 只允许配置差异先被记录 |
| D2 真实训练对照 | FinQA 同 SFT 起点 GRPO/NGRPO + Base/SFT dev 指标；真实输出与日志逐一对上，单 Seed 为探索性 | `run_manifest`、独立评测、Step/Group、数据/模型 hash | 需 R0–R4，不能使用历史训练值冒充 |
| D3 跨任务总结 | 禁止跨数据集直接平均 Accuracy；使用每任务 Δ(SFT) 与成本、重复 Seed，不显著则 `inconclusive` | 分任务指标、负结果、置信度/覆盖说明 | 至少两个任务的有效对照 |
| E0 Trace 来源 | 两个 Worker 统计同一 Step 时不重复求和；缺 Trace 不能用墙钟猜阶段 | 标签矩阵、单位、时间/Step 关联测试 | 旧时序数据库缺失要承认 |
| E1 成本事实契约 | 1 个 Step 生成 1000 Token、10 s → 100 Token/s；缺 Token/Wall Time → 不可评估 | `step_cost_evidence/v1`、算术与缺失测试 | 不能用输出字符串估算 Token |
| E2 信号/质量效率 | 100 非零优势候选 Token / 10 s = 10 candidate tokens/s；质量未独立评测时 `quality_delta_per_npu_hour=null` | 独立 dev 评测 + NPU 时间来源、PPO Critic 成本 | A2/D2/E1 完成后 |
| E3 可追溯诊断 | 质量↑但速度↓、显存↓但 Step 耗时↑、同 Step 时序缺失三种反例 | UI/API/Trace 链接及报告；不能自动归因 | 真实 Trace 与独立评测齐全 |

每个任务的实际测试文件命名、版本升级、异常覆盖、Patch 回滚与数据安全以代码现状为准；不允许只做 happy path。

## 5. 与重装服务器 R0–R5 的并行关系

- **无需新 NPU**：A0、A1、A2 的 Spec/单元测试，B1 的离线合成张量规范，D1 的比较资格负例，E1 的离线成本算术；但 B0 的实际 Loss 确认必须读取**新服务器 verl**。
- **需要环境恢复**：R0（资产盘点）→ R1（驱动/镜像/模型/补丁）→ R2（官方数据/Reward 版本）→ R3（SFT）→ R4（GRPO/NGRPO）→ R5（跨任务扩展）。
- **需要机器授权及真实日志**：A4、B2/B4、D2/D3、E2/E3。没有机器权限时保持 `BLOCKED`，不得因为离线测试通过自行升级。
- **建议下一步**：先完成 **A0（定义/独立 Oracle）→ A1（验证与奖励契约）→ A2（通用 Group 指标）→ A3（端到端）**；与 R0–R2 可并行，但 R3/R4 严格等环境恢复。
- 旧 SFT/GRPO/NGRPO/PPO 历史成绩可留档供对照，但本次重装后没有新的测试证据时，不算新基线。

## 6. 每轮 Agent 必须生成 `acceptance_report.json`

建议位置：`artifacts/acceptance/<task_id>/<revision>/acceptance_report.json`（本地/CI 构建产物，不必把敏感的详细日志加入 Git）。结构示例：

```json
{
  "schema_version": "acceptance-report/v1",
  "task_id": "A2",
  "source_revision": "<actual_git_sha>",
  "fixture_version": "group_metrics_acceptance_v1",
  "implementation_present": false,
  "verification_level": "SPECIFIED",
  "tests": [
    {
      "id": "golden_metrics",
      "command": "pytest -q tests/test_group_metrics_contract.py",
      "executed": false,
      "exit_code": null,
      "expected": {
        "mixed": {"numerator": 1, "denominator": 4, "value": 0.25},
        "reward": {"numerator": 3, "denominator": 5, "value": 0.6},
        "advantage": {"numerator": 2, "denominator": 4, "value": 0.5}
      },
      "actual": null,
      "passed": null,
      "evidence_path": null
    }
  ],
  "integration_verified": false,
  "runtime_verified": false,
  "blocking_reasons": ["implementation and tests not executed"],
  "next_smallest_task": "A0"
}
```

- **禁止**没有执行就写 `passed=true`、`exit_code=0` 或 `RUNTIME_VERIFIED`。
- 单测层级需真实命令、通过数量、退出码、错误摘要；报告必须能追溯代码 revision 与输入 fixture hash。
- 集成层级需附完整输入原始 JSONL、带来源的 Analyzer/Snapshot/API 对照及浏览器验证记录。
- 运行时层级必须有服务器环境/镜像/数据/模型 hash、训练执行退出码、真实 Step/Group 原始数据与独立参考复算报告。
- 任何无法验证的指标记录 `unverified/unavailable`，禁止用假值填充漂亮 Dashboard。

### 用户直接查看的“验收看板”最小输出

| Task | 实现 | 单元 | 端到端 | 新服务器 | Blockers | 证据 |
|---|---|---|---|---|---|---|
| A0 | 尚未完成独立字典审计 | 未运行 | 不适用 | 不适用 | 指标定义需冻结 | 本文件 + fixture |
| A1 | 现有分散验证器 | **未按新契约验证** | 未验证 | 未验证 | 标准化契约未实现 | 旧 `evaluators/` |
| A2 | 现有 Group 统计 | **未按新口径验证** | 未验证 | 未验证 | 分母/完整性/混合定义不一致 | 旧 `group_signal.py` |
| A3 | 存在 Parser/API/Web | 未按新指标验证 | 未验证 | 未验证 | A2 | 旧 `experiment_store.py` |
| A4 | FinQA 冒烟仅为旧服务器归档 | 不适用 | 不适用 | **未执行** | R0–R3 | 历史 `docs/finqa/` |
| B/D/E | 既有部分能力 | 待单项验收 | 待单项验收 | 待重装环境 | 见 `4 | 原 A/B/D/E 清单 |

上表为**制定计划时的保守初始状态**，不是自动生成的实时测试状态；后续 Agent 必须更新可追溯的机器证据，而不是维护无证据的“已完成”勾选。

## 7. 一轮工作的严格终止条件

- 每次只认领 1 个 Task ID；提交代码/测试/文档时一起给验收报告或可定位的 CI 日志。
- 若 `actual != expected`，必须把对应任务标 `FAILED`，记录最小失败输入，**不得转做下一项依赖它的任务**。
- 如果服务器重装或 NPU 阻塞，允许完成不依赖服务器的单测，但不得把对应运行时门禁划掉。
- 每个完成项必须同时写“已经证明什么”和“尚未证明什么”；需要完全独立核验时使用第二实现或人工可手算的 Oracle。
- Agent 交接文本：`Task ID / 当前 Git SHA / Spec 与 Fixture 版本 / 修改文件 / 实际测试命令和退出码 / Expected vs Actual / 最高验证级别 / 失败及其复现 / 下一最小任务`。

**第一张真实开发工单应当是 A0：将本规范的 6 Group Oracle 转化为指标字典与自动断言。** 完成后再实现 A1/A2；只有所有门禁通过，才可在 UI 中把这三个指标标成“已验证”。
