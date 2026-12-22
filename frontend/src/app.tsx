import React, { createContext, useContext, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import {
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
} from "echarts/components";
import { CanvasRenderer, SVGRenderer } from "echarts/renderers";

import "./styles.css";

echarts.use([
  LineChart,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
  CanvasRenderer,
  SVGRenderer,
]);

type Run = {
  experiment_id: string;
  name: string;
  status: string;
  lineage: string;
  config: Record<string, unknown>;
  progress: { current_step: number | null; total_steps: number | null };
  latest_log_step: number | null;
  latest_rollout_step: number | null;
  collected_at: number;
  pinned: boolean;
};
type Series = { key: string; points: number[][]; run?: string };
type Field = {
  key: string;
  source: string;
  path: string;
  types: string[];
  granularity: string;
  version: number;
  known: number;
  total: number;
  coverage: number | null;
  aggregate: unknown;
  conflict: boolean;
};
type Rule = {
  name: string;
  metric: string;
  op: string;
  threshold: number;
  recovery: number;
  window: number;
};
type Metric = {
  field_version?: number;
  granularity?: string;
  types?: string[];
  name: string;
  source: string;
  path: string;
  aggregation: string;
  direction: string;
  unit: string;
};
type Settings = {
  version: number;
  metrics: Metric[];
  rules: Rule[];
  layout: string[];
  pinned?: boolean;
};
const stabilityStatuses = {
  triggered: "命中",
  early_warning: "早期预警",
  early_observation: "早期观察",
  not_triggered: "未命中",
  not_evaluated: "无法判断",
} as const;
type StabilityStatus = keyof typeof stabilityStatuses;
type StabilityEvaluation = {
  rule_name: string;
  title: string;
  status: StabilityStatus;
  metric_name?: string;
  phase?: string;
  observed_value?: number;
  trigger_value?: number;
  baseline_value?: number;
  threshold?: number;
  window_size?: number;
  baseline_window?: number;
  window_steps?: number[];
  observation: string;
  decision_reason: string;
  meaning: string;
  boundary: string;
  suggestions: string[];
};
type Stability = {
  config_version: string;
  evaluations: StabilityEvaluation[];
  rule_config: Record<string, {window_size?: number; baseline_window?: number}>;
};
type Detail = Run & {
  stability?: Stability;
  mechanism: {cards: Record<string, unknown>[]};
  steps: Record<string, unknown>[];
  diagnostics: Record<string, unknown>[];
  evaluations: Record<string, unknown>[];
  errors: Record<string, unknown>[];
  rollout_count: number;
  exit_code: number | null;
};
type Event = {
  id: string;
  step: number;
  metric: string;
  type: string;
  rule: string;
  value: number;
  threshold: number;
  window: number;
  origin: string;
  fact: unknown;
  action: string;
};

const api = "/api/v2";
const colors = [
  "#2563eb",
  "#d05a36",
  "#14876b",
  "#9965ca",
  "#bd8c18",
  "#159ca8",
];

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${api}${path}`, init);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}

function download(name: string, content: string, type = "application/json") {
  const anchor = document.createElement("a");
  anchor.href = URL.createObjectURL(new Blob([content], { type }));
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
}

function pretty(value: unknown) {
  if (value === null || value === undefined) return "未记录";
  if (typeof value === "number")
    return Number.isInteger(value) ? String(value) : value.toPrecision(5);
  return typeof value === "string" ? value : JSON.stringify(value);
}

function formatStabilityThreshold(rule: StabilityEvaluation) {
  if (rule.threshold === undefined) return "未记录";
  if (rule.rule_name === "kl_drift") return `${pretty(rule.threshold)} 倍基线`;
  if (rule.rule_name === "gradient_spike")
    return rule.status === "triggered" ? `${pretty(rule.threshold)}（梯度范数绝对值）` : `${pretty(rule.threshold)} 倍 MAD（加到基线）`;
  const value = `${pretty(rule.threshold * 100)}%`;
  if (["explore_collapse", "performance_degradation"].includes(rule.rule_name) || rule.metric_name === "mean_informative_pair_ratio")
    return `${value}（相对基线变化）`;
  return `${value}（比例）`;
}

function StabilityPanel({identity, stability, onOpen}: {identity: string; stability?: Stability; onOpen?: () => void}) {
  const statuses = Object.keys(stabilityStatuses) as StabilityStatus[];
  const rules = stability?.evaluations ?? [];
  return (
    <section aria-label="内置稳定性判断">
      <div className="section-head">
        <h2>内置稳定性判断</h2>
        {onOpen && <button onClick={onOpen}>查看内置诊断</button>}
      </div>
      {!rules.length ? <p className="empty">当前没有内置判断结果，不能据此判定训练正常。</p> : (
        onOpen ? <div className="stats">
          {statuses.map(status => <div key={status}><span>{stabilityStatuses[status]}规则数</span><strong>{rules.filter(rule => rule.status === status).length}</strong></div>)}
        </div> :
          <>
            <p className="muted">规则版本 {stability?.config_version} · 依据已采集证据，命中不代表告警仍在持续。</p>
            {statuses.flatMap(status => rules.filter(rule => rule.status === status)).map(rule => {
              const config = stability?.rule_config[rule.rule_name];
              const steps = rule.window_steps ?? [];
              return <article className="event-card" key={rule.rule_name}>
                <h3>{rule.title} · {stabilityStatuses[rule.status]}</h3>
                <p>指标 {pretty(rule.metric_name)} · 观测值 {pretty(rule.observed_value ?? rule.trigger_value)} · 基线 {pretty(rule.baseline_value)} · 阈值 {formatStabilityThreshold(rule)}</p>
                <p>配置窗口 {pretty(rule.window_size ?? config?.window_size)} 步 · 基线窗口 {pretty(rule.baseline_window ?? config?.baseline_window)} 步 · 证据步 {steps.length ? steps.join("、") : "未记录"}</p>
                <p>{rule.observation}</p>
                <p>判断理由：{rule.decision_reason}</p>
                <p>影响：{rule.meaning}</p>
                <p>证据局限：{rule.boundary}</p>
                <ul>{rule.suggestions.map(suggestion => <li key={suggestion}>{suggestion}</li>)}</ul>
                <a href={`${api}/runs/${identity}/export?${new URLSearchParams({kind: "stability", rule: rule.rule_name})}`}>导出本项证据</a>
                {steps.length > 0 && <StabilitySamples key={`${identity}:${steps.join(",")}`} identity={identity} steps={steps} />}
                <details><summary>查看计算证据 JSON</summary><pre>{JSON.stringify(rule, null, 2)}</pre></details>
              </article>;
            })}
          </>
      )}
    </section>
  );
}

function StabilitySamples({identity, steps}: {identity: string; steps: number[]}) {
  const [step, setStep] = useState(steps[0]);
  const [open, setOpen] = useState(false);
  return <div>
    <button aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "收起证据样本" : "查看证据样本"}</button>
    {open && <>
      <p>仅按已记录的证据步查样本；首次观察步和真实首次触发步未记录。</p>
      <label>证据样本步 <select value={step} onChange={event => setStep(Number(event.target.value))}>
        {steps.map(value => <option key={value} value={value}>{value}</option>)}
      </select></label>
      <div key={step}><Samples identity={identity} selectedStep={step} /></div>
    </>}
  </div>;
}

const FollowContext = createContext(true);

function Chart({
  title,
  series,
  events = [],
  stability = [],
  onStep,
  reference,
  axisLabel = "Step",
}: {
  title: string;
  series: Series[];
  events?: Event[];
  stability?: StabilityEvaluation[];
  onStep: (step: number) => void;
  reference?: number;
  axisLabel?: string;
}) {
  const element = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const [visible, setVisible] = useState(false);
  const [error, setError] = useState("");
  const callback = useRef(onStep);
  const follow = useContext(FollowContext);
  callback.current = onStep;
  useEffect(() => {
    if (!chart.current) return;
    const zoom = (chart.current.getOption().dataZoom as {startValue?: number; endValue?: number}[] | undefined)?.[0];
    const steps = series.flatMap(item => item.points.map(point => point[0]));
    const range = follow ? {start: 0, end: 100, startValue: undefined, endValue: undefined} : {
      startValue: zoom?.startValue ?? Math.min(...steps),
      endValue: zoom?.endValue ?? Math.max(...steps),
    };
    chart.current.setOption({dataZoom: [range, range]});
  }, [follow]);
  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) setVisible(true);
      },
      { rootMargin: "300px" },
    );
    if (element.current) observer.observe(element.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!visible || !element.current) return;
    chart.current = echarts.init(element.current, undefined, {
      renderer: "canvas",
    });
    chart.current.group = "workbench-curves";
    echarts.connect("workbench-curves");
    chart.current.on("click", (params) => {
      if (Array.isArray(params.value))
        callback.current(Number(params.value[0]));
    });
    const resize = new ResizeObserver(() => chart.current?.resize());
    resize.observe(element.current);
    return () => {
      resize.disconnect();
      chart.current?.dispose();
      chart.current = null;
    };
  }, [visible]);
  useEffect(() => {
    if (!chart.current) return;
    chart.current.setOption(
      {
        animation: false,
        color: colors,
        grid: { left: 56, right: 22, top: 28, bottom: 48 },
        tooltip: { trigger: "axis", confine: true },
        legend: {
          show: series.length > 1,
          type: "scroll",
          top: 0,
          textStyle: { fontSize: 10 },
        },
        xAxis: {
          type: "value",
          name: axisLabel,
          minInterval: 1,
          axisLine: { lineStyle: { color: "#c8d0dc" } },
          axisLabel: { color: "#68758a" },
        },
        yAxis: {
          type: "value",
          scale: true,
          splitLine: { lineStyle: { color: "#edf0f5" } },
          axisLabel: { color: "#68758a" },
        },
        dataZoom: [
          { type: "inside", filterMode: "none" },
          { type: "slider", height: 12, bottom: 6, showDetail: false },
        ],
        series: series.map((item, index) => {
          const evidence = stability
            .filter(rule => item.key === `log|${rule.phase ?? "train"}|${rule.metric_name}`)
            .map(rule => ({
              label: `${rule.title} · ${stabilityStatuses[rule.status]}（证据）`,
              points: item.points.filter(([step]) => rule.window_steps?.includes(step)),
            }));
          return {
          name: item.run || item.key,
          type: "line",
          showSymbol: item.points.length < 3,
          symbolSize: 5,
          lineStyle: { width: 1.8 },
          data: item.points,
          connectNulls: false,
          markLine:
            index === 0 && reference !== undefined
              ? {
                  silent: true,
                  data: [{ yAxis: reference }],
                  label: { formatter: "规则阈值" },
                }
              : undefined,
          markPoint: {
            symbol: "pin",
            symbolSize: 24,
            data: [
              ...events.filter(event => event.metric === item.key).map(event => ({
                coord: [event.step, event.value],
                name: event.rule,
              })),
              ...evidence.filter(item => item.points.length === 1).map(item => ({
                coord: item.points[0],
                name: item.label,
                symbol: "diamond",
                itemStyle: {color: "#d05a36"},
              })),
            ],
          },
          markArea: {
            silent: true,
            itemStyle: {color: "rgba(208, 90, 54, 0.14)"},
            data: evidence.filter(item => item.points.length > 1).map(item => [
              {name: item.label, xAxis: item.points[0][0]},
              {xAxis: item.points[item.points.length - 1][0]},
            ]),
          },
          };
        }),
      },
      { replaceMerge: ["series"] },
    );
  }, [series, events, stability, reference, visible, axisLabel]);
  function exportImage(format: "png" | "svg") {
    if (!chart.current) return;
    try {
      let url: string;
      if (format === "svg") {
        const temporary = document.createElement("div");
        temporary.style.cssText =
          "width:1000px;height:500px;position:absolute;left:-10000px";
        document.body.append(temporary);
        const renderer = echarts.init(temporary, undefined, {
          renderer: "svg",
        });
        renderer.setOption(chart.current.getOption());
        url = renderer.getDataURL({ type: "svg" });
        renderer.dispose();
        temporary.remove();
      } else
        url = chart.current.getDataURL({
          type: "png",
          pixelRatio: 2,
          backgroundColor: "#fff",
        });
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `${title.replaceAll("/", "-")}.${format}`;
      anchor.click();
    } catch (error) {
      setError(String(error));
    }
  }
  function exportCsv() {
    const rows = series.flatMap((item) =>
      item.points.map(([step, value]) =>
        [item.run, item.key, step, value]
          .map((value) => {
            let cell = String(value ?? "");
            if (/^[=+\-@\t\r]/.test(cell.trimStart())) cell = "'" + cell;
            return '"' + cell.replaceAll('"', '""') + '"';
          })
          .join(","),
      ),
    );
    download(
      "series.csv",
      "run,metric,step,value\n" + rows.join("\n"),
      "text/csv",
    );
  }
  return (
    <article className="chart-card">
      <div className="chart-heading">
        <h3>{title}</h3>
        <div className="chart-actions">
          <button onClick={() => exportImage("png")}>PNG</button>
          <button onClick={() => exportImage("svg")}>SVG</button>
          <button
            onClick={() =>
              download(
                `${title.replaceAll("/", "-")}.json`,
                JSON.stringify({ metric: title, series }, null, 2),
              )
            }
          >
            JSON
          </button>
          <button onClick={exportCsv}>CSV</button>
        </div>
      </div>
      <div className="chart" ref={element} />
      {error && <p role="alert">{error}</p>}
    </article>
  );
}

function ExportLinks({
  identity,
  kind,
  filters = {},
}: {
  identity: string;
  kind: string;
  filters?: Record<string, string>;
}) {
  return (
    <span className="export-links">
      {[
        "json",
        "csv",
        ...(kind === "rollouts" ? ["jsonl"] : []),
        ...(kind === "log" ? ["txt"] : []),
      ].map((format) => (
        <a
          key={format}
          href={`${api}/runs/${identity}/export?${new URLSearchParams({ ...filters, kind, format })}`}
        >
          {format.toUpperCase()}
        </a>
      ))}
    </span>
  );
}

function Samples({
  identity,
  selectedStep,
}: {
  identity: string;
  selectedStep: number | null;
}) {
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<{
    records: Record<string, unknown>[];
    total: number;
  }>({ records: [], total: 0 });
  const [opened, setOpened] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    setFilters(selectedStep === null ? {} : { step: String(selectedStep) });
    setOffset(0);
    setOpened(null);
  }, [identity, selectedStep]);
  useEffect(() => {
    const controller = new AbortController();
    request<{ records: Record<string, unknown>[]; total: number }>(
      `/runs/${identity}/rollouts?${new URLSearchParams({ ...filters, offset: String(offset), limit: "25" })}`,
      { signal: controller.signal },
    )
      .then(setPage)
      .catch((error) => {
        if (error.name !== "AbortError") setError(String(error));
      });
    return () => controller.abort();
  }, [identity, filters, offset]);
  const change = (name: string, value: string) => {
    setFilters((previous) => {
      const next = { ...previous };
      if (value) next[name] = value;
      else delete next[name];
      return next;
    });
    setOffset(0);
  };
  return (
    <section>
      <div className="section-head">
        <h2>Rollout 样本</h2>
        <ExportLinks identity={identity} kind="rollouts" filters={filters} />
        <a href={`${api}/runs/${identity}/export?kind=rollouts&format=jsonl`}>
          全量 JSONL
        </a>
      </div>
      <div className="filters">
        {[
          ["text", "搜索题目与回答"],
          ["step", "Step"],
          ["from", "起始步"],
          ["to", "结束步"],
          ["uid", "Group UID"],
          ["reward_min", "最低 Reward"],
          ["reward_max", "最高 Reward"],
          ["advantage_min", "最低 Advantage"],
          ["advantage_max", "最高 Advantage"],
          ["length_min", "最短长度"],
          ["finish_reason", "终止原因"],
          ["sample_id", "题目 ID（跨步）"],
          ["group_category", "组正确性类别"],
          ["group_signal", "组信号类别"],
        ].map(([name, label]) => (
          <input
            key={name}
            aria-label={label}
            placeholder={label}
            value={filters[name] || ""}
            onChange={(event) => change(name, event.target.value)}
          />
        ))}
        {[
          "format_valid",
          "at_length_cap",
          "acc",
          "selected_for_update",
          "actor_update_executed",
          "actor_log_observed",
          "effective_signal",
        ].map((name) => (
          <select
            key={name}
            aria-label={name}
            value={filters[name] || ""}
            onChange={(event) => change(name, event.target.value)}
          >
            <option value="">{name}</option>
            <option value="true">True</option>
            <option value="false">False</option>
            <option value="none">未记录</option>
          </select>
        ))}
        <button
          onClick={() => {
            setFilters({});
            setOffset(0);
          }}
        >
          清除筛选
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      <p className="muted">
        符合条件 {page.total.toLocaleString()} 条 · 后端筛选后分页 ·
        导出包含全部筛选结果
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {[
                "Step",
                "题目 / 回答",
                "Reward",
                "Advantage",
                "长度",
                "格式",
                "Actor 日志 / 路径标记",
                "操作",
              ].map((label) => (
                <th key={label}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {page.records.map((record, index) => (
              <tr key={index}>
                <td>{pretty(record.step)}</td>
                <td className="sample-text">
                  <span>{String(record.prompt || "").slice(0, 140)}</span>
                  <small>{String(record.response || "").slice(0, 180)}</small>
                </td>
                <td>{pretty(record.reward)}</td>
                <td>{pretty(record.advantage)}</td>
                <td>
                  {pretty(record.length)} / {pretty(record.limit)}
                </td>
                <td>{pretty(record.format_valid)}</td>
                <td>{pretty(record.actor_log_observed)} / {pretty(record.update_path_marker)}</td>
                <td>
                  <button onClick={() => setOpened(record)}>原文</button>
                  <button disabled={typeof record.sample_id !== "string" || !record.sample_id} onClick={() => {setFilters({sample_id: String(record.sample_id)}); setOffset(0);}}>追踪同题</button>
                  <button
                    disabled={record.uid === null}
                    onClick={() => change("uid", String(record.uid))}
                  >
                    整组
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="pagination">
        <button
          disabled={offset === 0}
          onClick={() => setOffset((value) => Math.max(0, value - 25))}
        >
          上一页
        </button>
        <span>
          {offset + 1}–{Math.min(offset + 25, page.total)} / {page.total}
        </span>
        <button
          disabled={offset + 25 >= page.total}
          onClick={() => setOffset((value) => value + 25)}
        >
          下一页
        </button>
      </div>
      {opened && (
        <div className="drawer" role="dialog" aria-label="原始样本">
          <div className="section-head">
            <h2>样本证据 · Step {pretty(opened.step)}</h2>
            <button
              onClick={() =>
                download("sample.json", JSON.stringify(opened, null, 2))
              }
            >
              保存 JSON
            </button>
            <button onClick={() => setOpened(null)}>关闭</button>
          </div>
          <h3>Prompt</h3>
          <pre>{String(opened.prompt || "")}</pre>
          <h3>Response</h3>
          <pre>{String(opened.response || "")}</pre>
          <h3>字段与来源</h3>
          <pre>{JSON.stringify(opened, null, 2)}</pre>
        </div>
      )}
    </section>
  );
}

function Materials({ identity }: { identity: string }) {
  const [kind, setKind] = useState("log");
  const [search, setSearch] = useState("");
  const [content, setContent] = useState<unknown>("");
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    request(
      `/runs/${identity}/material?${new URLSearchParams({ kind, text: kind === "log" ? search : "" })}`,
      { signal: controller.signal },
    )
      .then(setContent)
      .catch((error) => {
        if (error.name !== "AbortError") setError(String(error));
      });
    return () => controller.abort();
  }, [identity, kind, search]);
  const text =
    typeof content === "string" ? content : JSON.stringify(content, null, 2);
  return (
    <section>
      <div className="section-head">
        <h2>日志与环境</h2>
        <select
          aria-label="材料类型"
          value={kind}
          onChange={(event) => setKind(event.target.value)}
        >
          <option value="log">训练日志</option>
          <option value="config">配置</option>
          <option value="environment">环境与版本</option>
        </select>
        <input
          placeholder="检索材料"
          aria-label="检索材料"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
        />
        <ExportLinks
          identity={identity}
          kind={kind}
          filters={{ text: search }}
        />
      </div>
      <p className="muted">服务器原件独立保全，界面预览与导出已脱敏。</p>
      {error && <p role="alert">{error}</p>}
      <pre className="log-view">
        {kind === "log" || !search
          ? text
          : text
              .split("\n")
              .filter((line) =>
                line.toLowerCase().includes(search.toLowerCase()),
              )
              .join("\n")}
      </pre>
    </section>
  );
}

function Configuration({
  identity,
  fields,
  series,
  settings,
  save,
}: {
  identity: string;
  fields: Field[];
  series: Series[];
  settings: Settings;
  save: (settings: Settings) => Promise<void>;
}) {
  const [field, setField] = useState("");
  const [name, setName] = useState("");
  const [aggregation, setAggregation] = useState("mean");
  const [direction, setDirection] = useState("unknown");
  const [unit, setUnit] = useState("");
  const [rule, setRule] = useState<Rule>({
    name: "",
    metric: "",
    op: ">=",
    threshold: 0.9,
    recovery: 0.8,
    window: 2,
  });
  const [error, setError] = useState("");
  const perform = (next: Settings) =>
    save(next).catch((error) => setError(String(error)));
  async function importTemplate(file: File) {
    try {
      await request(`/runs/${identity}/settings`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({template: JSON.parse(await file.text())})});
      location.reload();
    } catch (error) {setError(String(error));}
  }
  return (
    <section>
      <h2>指标与规则配置</h2>
      <div className="section-head"><button onClick={() => download('workbench-template.json', JSON.stringify({metrics: settings.metrics, rules: settings.rules}, null, 2))}>导出模板</button><label>导入模板 <input type="file" accept="application/json,.json" onChange={event => {const file = event.target.files?.[0]; if (file) void importTemplate(file);}}/></label></div>
      <p className="muted">
        作用域为当前 Run。配置版本 {settings.version}，设置写入服务器
        state-dir。
      </p>
      {error && <p role="alert">{error}</p>}
      <div className="config-panel">
        <h3>自定义指标</h3>
        <div className="filters">
          <select
            aria-label="指标来源字段"
            value={field}
            onChange={(event) => setField(event.target.value)}
          >
            <option value="">选择已发现字段</option>
            {fields
              .filter(
                (item) =>
                  item.source !== "evaluation" &&
                  item.types.some(
                    (type) => type === "boolean" || type === "number",
                  ),
              )
              .map((item) => (
                <option key={item.key} value={item.key}>
                  {item.source} · {item.path} · {item.types.join("/")}
                </option>
              ))}
          </select>
          <input
            placeholder="显示名称"
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
          <input
            placeholder="单位"
            value={unit}
            onChange={(event) => setUnit(event.target.value)}
          />
          <select
            value={aggregation}
            onChange={(event) => setAggregation(event.target.value)}
          >
            {["mean", "sum", "min", "max", "rate"].map((value) => (
              <option key={value}>{value}</option>
            ))}
          </select>
          <select
            value={direction}
            onChange={(event) => setDirection(event.target.value)}
          >
            <option value="unknown">方向未知</option>
            <option value="up">上升为优</option>
            <option value="down">下降为优</option>
          </select>
          <button
            disabled={!field || !name}
            onClick={() => {
              const selected = fields.find((item) => item.key === field);
              if (selected)
                perform({
                  ...settings,
                  metrics: [
                    ...settings.metrics,
                    {
                      name,
                      source: selected.source,
                      path: selected.path,
                      field_version: selected.version,
                      granularity: selected.granularity,
                      types: selected.types,
                      aggregation,
                      direction,
                      unit,
                    },
                  ],
                });
            }}
          >
            添加指标
          </button>
        </div>
        {settings.metrics.map((metric, index) => (
          <div className="setting-row" key={index}>
            <span>
              {metric.name} · {metric.source}.{metric.path} ·{" "}
              {metric.aggregation} · {metric.unit} · {metric.direction}
            </span>
            <button
              onClick={() =>
                perform({
                  ...settings,
                  metrics: settings.metrics.filter(
                    (_, position) => position !== index,
                  ),
                })
              }
            >
              移除
            </button>
          </div>
        ))}
      </div>
      <div className="config-panel">
        <h3>逐步告警规则</h3>
        <div className="filters">
          <input
            placeholder="规则名称"
            value={rule.name}
            onChange={(event) => setRule({ ...rule, name: event.target.value })}
          />
          <select
            aria-label="规则指标"
            value={rule.metric}
            onChange={(event) =>
              setRule({ ...rule, metric: event.target.value })
            }
          >
            <option value="">选择指标</option>
            {series.map((item) => (
              <option key={item.key}>{item.key}</option>
            ))}
          </select>
          <select
            value={rule.op}
            onChange={(event) => setRule({ ...rule, op: event.target.value })}
          >
            {[">=", ">", "<=", "<"].map((value) => (
              <option key={value}>{value}</option>
            ))}
          </select>
          <label>
            触发
            <input
              type="number"
              step="any"
              value={rule.threshold}
              onChange={(event) =>
                setRule({ ...rule, threshold: Number(event.target.value) })
              }
            />
          </label>
          <label>
            恢复
            <input
              type="number"
              step="any"
              value={rule.recovery}
              onChange={(event) =>
                setRule({ ...rule, recovery: Number(event.target.value) })
              }
            />
          </label>
          <label>
            连续步数
            <input
              type="number"
              min="1"
              value={rule.window}
              onChange={(event) =>
                setRule({ ...rule, window: Number(event.target.value) })
              }
            />
          </label>
          <button
            disabled={!rule.metric || !rule.name}
            onClick={() =>
              perform({ ...settings, rules: [...settings.rules, rule] })
            }
          >
            添加规则
          </button>
        </div>
        {settings.rules.map((item, index) => (
          <div className="setting-row" key={index}>
            <span>
              {item.name} · {item.metric} {item.op} {item.threshold} · 窗口{" "}
              {item.window}
            </span>
            <button
              onClick={() =>
                perform({
                  ...settings,
                  rules: settings.rules.filter(
                    (_, position) => position !== index,
                  ),
                })
              }
            >
              移除
            </button>
          </div>
        ))}
      </div>
      <div className="section-head">
        <button
          onClick={() =>
            perform({ ...settings, metrics: [], rules: [], layout: [] })
          }
        >
          恢复默认配置
        </button>
        <button
          onClick={() =>
            request(`/runs/${identity}/events?historical=true`)
              .then((value) =>
                download(
                  "recomputed-events.json",
                  JSON.stringify(value, null, 2),
                ),
              )
              .catch((error) => setError(String(error)))
          }
        >
          历史重算并导出
        </button>
      </div>
      <h3>字段发现</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {["来源", "字段", "类型 / 粒度", "覆盖", "聚合"].map((label) => (
                <th key={label}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {fields.map((item) => (
              <tr key={item.key}>
                <td>{item.source}</td>
                <td>{item.path}</td>
                <td>
                  {item.types.join("/")} · {item.granularity}
                  {item.conflict ? " · 类型冲突" : ""}
                </td>
                <td>
                  {item.known}/{item.total}
                </td>
                <td>{pretty(item.aggregate)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function App() {
  const [runs, setRuns] = useState<Run[]>([]);
  const [identity, setIdentity] = useState(
    new URLSearchParams(location.search).get("run") || "",
  );
  const [detail, setDetail] = useState<Detail | null>(null);
  const [series, setSeries] = useState<Series[]>([]);
  const [fields, setFields] = useState<Field[]>([]);
  const [events, setEvents] = useState<Event[]>([]);
  const [ruleStates, setRuleStates] = useState<Record<string, unknown>[]>([]);
  const [settings, setSettings] = useState<Settings>({
    version: 0,
    metrics: [],
    rules: [],
    layout: [],
  });
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("");
  const [lineage, setLineage] = useState("");
  const [tab, setTab] = useState("概览");
  const [metricSearch, setMetricSearch] = useState("");
  const [follow, setFollow] = useState(true);
  const [error, setError] = useState("");
  const [selection, setSelection] = useState<string[]>([]);
  const [comparing, setComparing] = useState(false);
  const [compareSeries, setCompareSeries] = useState<Record<string, Series[]>>(
    {},
  );
  const [selectedStep, setSelectedStep] = useState<number | null>(null);
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    let cancelled = false;
    const load = () =>
      request<Run[]>("/runs")
        .then((items) => {
          if (cancelled) return;
          setRuns(items);
          setError("");
          if (!identity && items.length)
            setIdentity(
              items.find(
                (item) =>
                  item.lineage === "full-v1" && item.name.includes("grpo-full"),
              )?.experiment_id || items[0].experiment_id,
            );
        })
        .catch((error) => {
          if (!cancelled) setError(String(error));
        });
    load();
    const interval = setInterval(load, 10000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [identity]);
  useEffect(() => {
    if (!identity) return;
    const controller = new AbortController();
    const options = { signal: controller.signal };
    const load = () =>
      Promise.all([
        request<Detail>(`/runs/${identity}`, options),
        request<Series[]>(`/runs/${identity}/series`, options),
        request<Field[]>(`/runs/${identity}/fields`, options),
        request<Settings>(`/runs/${identity}/settings`, options),
      request<{ events: Event[]; states: Record<string, unknown>[] }>(`/runs/${identity}/events`, options),
      ])
        .then(
          ([nextDetail, nextSeries, nextFields, nextSettings, nextEvents]) => {
            setDetail(nextDetail);
            setSeries(nextSeries);
            setFields(nextFields);
            setSettings(nextSettings);
            setEvents(nextEvents.events);
        setRuleStates(nextEvents.states);
            setError("");
          },
        )
        .catch((error) => {
          if (error.name !== "AbortError") setError(String(error));
        });
    load();
    const interval = setInterval(load, 10000);
    return () => {
      controller.abort();
      clearInterval(interval);
    };
  }, [identity, refresh]);
  useEffect(() => {
    setDetail(null);
    setSelectedStep(null);
    setTab("概览");
    setComparing(false);
    history.replaceState(null, "", `?run=${encodeURIComponent(identity)}`);
  }, [identity]);
  async function save(next: Settings) {
    const saved = await request<Settings>(`/runs/${identity}/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(next),
    });
    setSettings(saved);
    setRefresh((value) => value + 1);
  }
  async function compare() {
    try {
      const result = await request<{curves: {key: string; series: Series[]}[]}>(`/compare?${compareQuery()}`);
      setCompareSeries(Object.fromEntries(result.curves.map(curve => [curve.key, curve.series])));
      setAppliedAlignment(alignment);
      setComparing(true);
    } catch (error) {
      setError(String(error));
    }
  }
  const [baseline, setBaseline] = useState("");
  const [alignment, setAlignment] = useState("step");
  const [appliedAlignment, setAppliedAlignment] = useState("step");
  const axisLabel = appliedAlignment === "time" ? "累计训练步秒数" : appliedAlignment === "tokens" ? "累计训练 Token" : "Step";
  function compareQuery() {
    const parameters = new URLSearchParams({baseline: selection.includes(baseline) ? baseline : selection[0] || ""});
    selection.forEach(id => parameters.append("id", id));
    parameters.set("alignment", alignment);
    return parameters;
  }
  const openStep = (step: number) => {
    setSelectedStep(step);
    setTab("Rollout");
  };
  const shown = runs
    .filter(
      (run) =>
        run.name.toLowerCase().includes(search.toLowerCase()) &&
        (!status || run.status === status) &&
        (!lineage || run.lineage === lineage),
    )
    .sort((first, second) => Number(second.pinned) - Number(first.pinned));
  const curves = series.filter((item) =>
    item.key.toLowerCase().includes(metricSearch.toLowerCase()),
  );
  const last = detail?.steps.at(-1);
  return (
    <FollowContext.Provider value={follow}><div className="workspace">
      <aside>
        <div className="brand">
          <span className="brand-icon">rl</span>
          <div>
            Training Workbench<small>实验与训练证据</small>
          </div>
        </div>
        <div className="sidebar-tools">
          <input
            aria-label="搜索实验"
            placeholder="搜索实验…"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
          <div className="filter-pair">
            <select
              aria-label="实验状态"
              value={status}
              onChange={(event) => setStatus(event.target.value)}
            >
              <option value="">全部状态</option>
              {[...new Set(runs.map((run) => run.status))].map((value) => (
                <option key={value}>{value}</option>
              ))}
            </select>
            <select
              aria-label="实验分组"
              value={lineage}
              onChange={(event) => setLineage(event.target.value)}
            >
              <option value="">全部分组</option>
              {[...new Set(runs.map((run) => run.lineage))].map((value) => (
                <option key={value}>{value}</option>
              ))}
            </select>
          </div>
          <button
            className="compare-button"
            disabled={selection.length < 2}
            onClick={compare}
          >
            比较所选实验 {selection.length ? `(${selection.length})` : ""}
          </button>
        </div>
        <div className="run-list">
          {shown.map((run) => (
            <div
              className={`run-item ${identity === run.experiment_id ? "selected" : ""}`}
              key={run.experiment_id}
            >
              <input
                type="checkbox"
                aria-label={`选择 ${run.name}`}
                checked={selection.includes(run.experiment_id)}
                onChange={(event) =>
                  setSelection((previous) =>
                    event.target.checked
                      ? [...previous, run.experiment_id]
                      : previous.filter((item) => item !== run.experiment_id),
                  )
                }
              />
              <button
                className="run-button"
                onClick={() => setIdentity(run.experiment_id)}
              >
                <strong>
                  {run.pinned ? "★ " : ""}
                  {run.name}
                </strong>
                <span>
                  <i className={`status-dot ${run.status}`} />
                  {run.status} · {run.latest_log_step ?? "—"} /{" "}
                  {run.progress.total_steps ?? "—"}
                </span>
              </button>
            </div>
          ))}
        </div>
        <footer>
          <span>{runs.length} 个独立运行</span>
          <a href="/">旧版工作台 ↗</a>
        </footer>
      </aside>
      <main>
        <header>
          <div>
            <p className="eyebrow">
              {comparing ? "实验比较" : detail?.lineage || "加载数据源"}
            </p>
            <h1>
              {comparing
                ? `${selection.length} 个实验对照`
                : detail?.name || "Training Workbench"}
            </h1>
            <p className="identity">
              {comparing ? "按记录步数对齐，各 Run 终点独立保留" : identity}
            </p>
          </div>
          <div className="header-actions">
            <button
              aria-pressed={follow}
              onClick={() => setFollow((value) => !value)}
            >
              {follow ? "● 跟随最新" : "暂停跟随"}
            </button>
            <button
              disabled={!identity}
              onClick={() =>
                save({ ...settings, pinned: !settings.pinned }).catch((error) =>
                  setError(String(error)),
                )
              }
            >
              {settings.pinned ? "取消置顶" : "置顶"}
            </button>
            <button onClick={() => setRefresh((value) => value + 1)}>
              刷新
            </button>
            <a
              className="button"
              href={`${api}/runs/${identity}/export?kind=metrics&format=html`}
            >
              导出报告
            </a>
            {identity && !comparing && <a className="button" href={`${api}/runs/${identity}/bundle`}>脱敏证据包</a>}
          </div>
        </header>
        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}
        {comparing ? (
          <div className="content">
            <div className="section-head">
              <h2>共同指标</h2>
              <select aria-label="比较基准" value={selection.includes(baseline) ? baseline : selection[0]} onChange={event => setBaseline(event.target.value)}>{selection.map(id => <option key={id} value={id}>{runs.find(run => run.experiment_id === id)?.name}</option>)}</select>
              <button onClick={compare}>应用基准</button>
              <select aria-label="对齐方式" value={alignment} onChange={event => setAlignment(event.target.value)}><option value="step">训练步</option><option value="time">累计训练步秒数</option><option value="tokens">累计训练 Token</option></select>
              <a href={`${api}/compare?${compareQuery()}&format=html`}>离线对照报告</a>
              <button onClick={() => setComparing(false)}>返回单次运行</button>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>配置</th>
                    {selection.map((id) => (
                      <th key={id}>
                        {runs.find((run) => run.experiment_id === id)?.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {["algorithm", "model", "seed", "total_steps"].map((key) => (
                    <tr key={key}>
                      <td>{key}</td>
                      {selection.map((id) => (
                        <td key={id}>
                          {pretty(
                            runs.find((run) => run.experiment_id === id)
                              ?.config[key],
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="chart-grid">
              {!Object.keys(compareSeries).length && <p>没有可对齐的共同曲线，请检查所选运行是否记录了此横轴。</p>}
              {Object.entries(compareSeries)
                .filter(([, curves]) => curves.length > 1)
                .map(([key, curves]) => (
                  <Chart
                    key={key}
                    title={key}
                    series={curves}
                    axisLabel={axisLabel}
                    onStep={() => undefined}
                  />
                ))}
            </div>
          </div>
        ) : detail ? (
          <>
            <div className="run-status">
              <span className={`status-label ${detail.status}`}>
                {detail.status}
              </span>
              <span>
                日志 Step <b>{pretty(detail.latest_log_step)}</b>
              </span>
              <span>
                Rollout Step <b>{pretty(detail.latest_rollout_step)}</b>
              </span>
              <span>
                采集 {new Date(detail.collected_at * 1000).toLocaleString()}
              </span>
              <span>退出码 {pretty(detail.exit_code)}</span>
            </div>
            <nav>
              {[
                "概览",
                "指标",
                "诊断",
                "Rollout",
                "日志与环境",
                "指标配置",
              ].map((name) => (
                <button
                  className={tab === name ? "active" : ""}
                  key={name}
                  onClick={() => setTab(name)}
                >
                  {name}
                </button>
              ))}
            </nav>
            <div className="content">
              {tab === "概览" && (
                <>
                  <div className="stats">
                    <div>
                      <span>训练更新记录</span>
                      <strong>
                        {pretty(detail.latest_log_step)}
                        <small> / {pretty(detail.progress.total_steps)}</small>
                      </strong>
                    </div>
                    <div>
                      <span>已采集 Rollout</span>
                      <strong>{detail.rollout_count.toLocaleString()}</strong>
                    </div>
                    <div>
                      <span>最近格式通过率</span>
                      <strong>
                        {typeof last?.format_valid_rate === "number"
                          ? `${(last.format_valid_rate * 100).toFixed(1)}%`
                          : "未记录"}
                      </strong>
                    </div>
                    <div>
                      <span>独立评测记录</span>
                      <strong>{detail.evaluations.length}</strong>
                    </div>
                  </div>
                  <StabilityPanel identity={detail.experiment_id} stability={detail.stability} onOpen={() => setTab("诊断")} />
                  <div className="section-head">
                    <h2>训练曲线</h2>
                    <button onClick={() => setTab("指标")}>
                      查看全部 {series.length} 条曲线 →
                    </button>
                  </div>
                  <div className="chart-grid">
                    {series
                      .filter((item) =>
                        [
                          "log|train|train/loss",
                          "log|train|critic/score/mean",
                          "derived|step|format_valid_rate",
                          "derived|step|at_length_cap_rate",
                          "log|train|actor/grad_norm",
                        ].includes(item.key),
                      )
                      .map((item) => (
                        <Chart
                          key={item.key}
                          title={item.key.split("|").at(-1)!}
                          series={[item]}
                          events={events}
                          stability={detail.stability?.evaluations}
                          onStep={openStep}
                        />
                      ))}
                  </div>
                  <div className="section-head">
                    <h2>独立评测</h2>
                    <ExportLinks identity={identity} kind="evaluations" />
                  </div>
                  {detail.evaluations.length ? (
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>评测 / Attempt</th>
                            <th>检查点</th>
                            <th>指标</th>
                            <th>关联依据</th>
                          </tr>
                        </thead>
                        <tbody>
                          {detail.evaluations.map((evaluation, index) => (
                            <tr key={index}>
                              <td>{pretty(evaluation.evaluation_id)}</td>
                              <td>{pretty(evaluation.checkpoint_step)}</td>
                              <td>
                                <pre>
                                  {JSON.stringify(evaluation.metrics, null, 2)}
                                </pre>
                              </td>
                              <td>{pretty(evaluation.association)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <p className="empty">当前数据源尚无独立评测记录。</p>
                  )}
                </>
              )}
              {tab === "指标" && (
                <>
                  <div className="section-head">
                    <h2>全部可用指标</h2>
                    <input
                      aria-label="筛选曲线"
                      placeholder="按指标路径筛选…"
                      value={metricSearch}
                      onChange={(event) => setMetricSearch(event.target.value)}
                    />
                    <ExportLinks identity={identity} kind="metrics" />
                    <button onClick={() => save({...settings, layout: []}).catch(error => setError(String(error)))}>重置图表顺序</button>
                  </div>
                  <div className="chart-grid">
                    {[...curves].sort((first, second) => (settings.layout.indexOf(first.key) + settings.layout.length + 1) % (settings.layout.length + 1) - (settings.layout.indexOf(second.key) + settings.layout.length + 1) % (settings.layout.length + 1)).map((item) => (
                      <div key={item.key} draggable onDragStart={event => event.dataTransfer.setData("text/plain", item.key)} onDragOver={event => event.preventDefault()} onDrop={event => {
                        event.preventDefault();
                        const moved = event.dataTransfer.getData("text/plain");
                        if (!series.some(curve => curve.key === moved) || moved === item.key) return;
                        const order = [...settings.layout, ...series.map(curve => curve.key).filter(key => !settings.layout.includes(key))].filter(key => key !== moved);
                        order.splice(order.indexOf(item.key), 0, moved);
                        save({...settings, layout: order}).catch(error => setError(String(error)));
                      }}><Chart
                        key={item.key}
                        title={item.key}
                        series={[item]}
                        events={events}
                        stability={detail.stability?.evaluations}
                        reference={
                          settings.rules.find(
                            (rule) => rule.metric === item.key,
                          )?.threshold
                        }
                        onStep={openStep}
                      /></div>
                    ))}
                  </div>
                </>
              )}
              {tab === "诊断" && (
                <>
                  <StabilityPanel identity={detail.experiment_id} stability={detail.stability} />
                  <div className="section-head">
                    <h2>自定义规则与历史事件</h2>
                    <span className="count">{settings.rules.length} 条规则 · {events.length} 次事件</span>
                    <ExportLinks identity={identity} kind="events" />
                  </div>
                  {ruleStates.map((state, index) => <p key={index}>{pretty(state.rule)} · {pretty(state.state)} · 最近证据步 {pretty(state.last_observed_step)}</p>)}
                  {events.length === 0 && (
                    <p className="empty">
                      当前没有自定义规则事件，可在指标配置中添加规则。
                    </p>
                  )}
                  {events.map((event) => (
                    <article className="event-card" key={event.id}>
                      <div className="section-head">
                        <h3>
                          {event.rule} · {event.type}
                        </h3>
                        <button onClick={() => openStep(event.step)}>
                          查看 Step {event.step} 样本
                        </button>
                      </div>
                      <p>
                        {event.metric} = {pretty(event.value)} · 阈值{" "}
                        {event.threshold} · 连续窗口 {event.window}
                      </p>
                      <p className="muted">
                        {event.origin} · {JSON.stringify(event.fact)}
                      </p>
                      <p>{event.action}</p>
                    </article>
                  ))}
                  <h3>机制证据</h3>
                  {detail.mechanism?.cards.map((card, index) => <article className="event-card" key={index}><h3>{pretty(card.title)}</h3><pre>{JSON.stringify(card, null, 2)}</pre></article>)}
                  <h3>运行现象</h3>
                  {detail.diagnostics.map((diagnosis, index) => (
                    <article className="event-card" key={index}>
                      <h3>{pretty(diagnosis.name)}</h3>
                      <pre>{JSON.stringify(diagnosis, null, 2)}</pre>
                    </article>
                  ))}
                  <details>
                    <summary>采集质量与缺失证据</summary>
                    <pre>
                      {JSON.stringify(
                        detail.errors.filter(
                          (item) =>
                            item.bad_lines || item.pending_bytes || item.error,
                        ),
                        null,
                        2,
                      )}
                    </pre>
                  </details>
                </>
              )}
              {tab === "Rollout" && (
                <Samples identity={identity} selectedStep={selectedStep} />
              )}
              {tab === "日志与环境" && <Materials identity={identity} />}
              {tab === "指标配置" && (
                <Configuration
                  identity={identity}
                  fields={fields}
                  series={series}
                  settings={settings}
                  save={save}
                />
              )}
            </div>
          </>
        ) : (
          <div className="empty">正在读取服务器实验数据…</div>
        )}
      </main>
    </div></FollowContext.Provider>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
