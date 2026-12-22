"""Live V2 read models over server evidence, with state isolated from original runs."""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import os
import re
import statistics
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from .evidence_stream import JsonlCursor, expand_record, join_stages
from .experiment_rules import RuleConfig, evaluate_experiment_rules
from .experiment_store import ExperimentStore, _atomic_json
from .live_monitor import read_step_metrics
from .parsers.log_parser import parse_log
from .analyzers.group_signal import aggregate_step, diagnose_group_signal
from .analyzers.rollout_quality import assess_rollout_quality
from .recommendation_rules import build_mechanism_diagnostics
from .schemas.data_models import GroupRecord, RolloutRecord


def redact(value):
    if isinstance(value, dict):
        return {key: "[redacted]" if re.search(r"password|secret|token$|api.?key|credential|authorization", key, re.I) else redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"(?i)(bearer\s+|(?:password|secret|api_key|access_token|authorization)[=:]\s*)[^\s,;]+", r"\1[redacted]", value)
        value = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[address]", value)
        return re.sub(r"(?<![\w:])/(?:mnt|root|home|workspace|tmp|etc|opt|usr|var)(?:/[^\s\"'<>:,}\]]*)*", "[server-path]", value)
    return value


def scalar_fields(value, prefix=""):
    if not isinstance(value, dict):
        return
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            yield from scalar_fields(item, path)
        else:
            yield path, item


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def normalize(record: dict, step: int, index: int) -> dict:
    item = dict(record)
    item["step"] = step
    for target, aliases in {"prompt": ("prompt", "input"), "response": ("response", "output"), "reward": ("reward", "score", "training_reward"), "uid": ("uid", "group_id"), "length": ("response_token_length", "response_length", "response_mask_tokens"), "limit": ("max_response_length", "response_length_limit")}.items():
        item[target] = next((record[key] for key in aliases if key in record), None)
    item["source_index"] = index
    item["group_identity"] = "explicit" if item["uid"] is not None else "unknown"
    item["at_length_cap"] = item["length"] >= item["limit"] if finite(item["length"]) and finite(item["limit"]) else None
    return item


def group_evidence(records, identity, algorithm):
    grouped = defaultdict(list)
    qualities = defaultdict(list)
    for record in records:
        uid = record.get("uid")
        if uid is None and record.get("prompt"):
            uid = hashlib.sha256(str(record["prompt"]).encode()).hexdigest()[:16]
            record["group_identity"] = "inferred_prompt"
        if uid is None:
            uid = f"unknown-{record['source_index']}"
        key = (record["step"], record.get("attempt"), record.get("rank"), str(uid))
        record["group_key"] = json.dumps(key, ensure_ascii=False)
        grouped[key].append(record)
    results = defaultdict(list)
    for key, members in grouped.items():
        step = key[0]
        group_key = members[0]["group_key"]
        quality = []
        for index, record in enumerate(members):
            rollout = RolloutRecord(schema_version="1.0.0", experiment_id=identity, step=step, epoch=None, generation_attempt=record.get("attempt"), group_id=group_key, rollout_id=index, prompt=record.get("prompt"), response=record.get("response"), training_reward=record.get("reward"), finish_reason=record.get("finish_reason"))
            format_valid = record.get("format_valid")
            checker = (lambda response, valid=format_valid: (valid, "recorded format flag")) if isinstance(format_valid, bool) else None
            observed = assess_rollout_quality(rollout, format_checker=checker)
            record["quality"] = observed.status
            record["effective_signal"] = record["policy_signal_tokens"] > 0 if finite(record.get("policy_signal_tokens")) else None
            quality.append(observed)
        group = GroupRecord(schema_version="1.0.0", experiment_id=identity, step=step, epoch=None, generation_attempt=key[1], group_id=group_key, prompt_id=None, prompt=members[0].get("prompt"), source_dataset=None, difficulty=None, ground_truth=None, rollout_count=len(members), rewards=[record.get("reward") for record in members], advantages=[record.get("advantage") for record in members], rollout_ids=list(range(len(members))), group_id_quality=members[0]["group_identity"], group_status="group_unresolved" if members[0]["group_identity"] == "unknown" else "resolved", advantage_estimator=algorithm)
        diagnosis = diagnose_group_signal(group, quality, correctness_labels=[record.get("acc") if isinstance(record.get("acc"), bool) else None for record in members])
        for record in members:
            record["group_category"] = diagnosis.correctness_type
            record["group_signal"] = diagnosis.signal_type
        results[step].append(diagnosis)
        qualities[step].extend(quality)
    aggregations = [aggregate_step(step, None, results[step], qualities[step]) for step in sorted(results)]
    all_results = [result for step in sorted(results) for result in results[step]]
    mechanism = build_mechanism_diagnostics(algorithm, algorithm, all_results, aggregations)
    return aggregations, mechanism


class Workbench:
    def __init__(self, store: ExperimentStore, source_index: str | Path | None = None, legacy_state_dir: str | Path | None = None):
        self.store = store
        self.root = store.runs_root
        self.state_dir = store.state_dir / "v2"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.source_index = Path(source_index) if source_index else None
        self.legacy_state_dir = Path(legacy_state_dir).resolve() if legacy_state_dir else store.state_dir
        self.cursor = JsonlCursor()
        self.lock = threading.RLock()
        self.cache = {}
        self.summary_cache = {}
        self.sources = {}

    def source_path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        path.relative_to(self.root)
        return path

    def discover(self) -> dict:
        if self.source_index:
            sources = json.loads(self.source_index.read_text())
        else:
            sources = {}
            for parent, directories, names in os.walk(self.root, followlinks=False):
                directories[:] = sorted(name for name in directories if name not in {"checkpoints", "eval-checkpoints", "huggingface"} and not (Path(parent) / name).is_symlink())
                log = next((name for name in ("train.log", "container.log") if name in names), None)
                if log:
                    directory = Path(parent)
                    relative = directory.relative_to(self.root).as_posix()
                    sources[relative] = {"log": (directory / log).relative_to(self.root).as_posix(), "rollouts": (directory / "rollouts").relative_to(self.root).as_posix(), "exit": (directory / "exit_code").relative_to(self.root).as_posix()}
        result = {}
        for relative, source in sources.items():
            directory = self.source_path(relative)
            for field in ("log", "rollouts", "exit"):
                if source.get(field):
                    self.source_path(source[field])
            result[self.store.experiment_id(directory)] = {**source, "relative": relative}
        self.sources = result
        return result

    def signature(self, source):
        paths = [self.source_path(source["log"])] if source.get("log") else []
        for key in ("rollouts", "evidence"):
            if source.get(key):
                paths.extend(sorted(self.source_path(source[key]).glob("*.jsonl")))
        for relative in source.get("files", []):
            paths.append(self.source_path(relative))
        if source.get("exit"):
            paths.append(self.source_path(source["exit"]))
        for evaluation in source.get("evaluations", []):
            if evaluation.get("metrics"):
                paths.append(self.source_path(evaluation["metrics"]))
            if evaluation.get("exit"):
                paths.append(self.source_path(evaluation["exit"]))
        return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths if path.is_file())

    def settings(self, identity):
        if identity != "_templates" and identity not in self.sources:
            raise ValueError("unknown experiment")
        path = self.state_dir / f"{identity}.settings.json"
        return json.loads(path.read_text()) if path.exists() else {"version": 0, "metrics": [], "rules": [], "layout": [], "pinned": False}

    def save_settings(self, identity, data):
        with self.lock:
            previous = self.settings(identity)
            if data.get("version") != previous["version"]:
                raise ValueError("settings version conflict")
            if data.get("reset"):
                data = {"metrics": [], "rules": [], "layout": [], "pinned": False}
            if not isinstance(data.get("metrics", []), list) or not isinstance(data.get("rules", []), list):
                raise ValueError("metrics and rules must be lists")
            for metric in data.get("metrics", []):
                if metric.get("aggregation", "mean") not in {"mean", "sum", "min", "max", "rate"} or metric.get("direction", "unknown") not in {"unknown", "up", "down"}:
                    raise ValueError("unsupported metric aggregation or direction")
            for rule in data.get("rules", []):
                if rule.get("op") not in {">", ">=", "<", "<="} or not finite(rule.get("threshold")) or not finite(rule.get("recovery")):
                    raise ValueError("invalid rule thresholds")
                if not isinstance(rule.get("window", 1), int) or not 1 <= rule.get("window", 1) <= 10000:
                    raise ValueError("invalid rule window")
            saved = {**data, "version": previous["version"] + 1}
            _atomic_json(self.state_dir / f"{identity}.settings.json", saved)
            return saved

    def apply_template(self, identity, template):
        available = {(field["source"], field["path"]): field for field in self.fields(identity)}
        for metric in template.get("metrics", []):
            field = available.get((metric.get("source"), metric.get("path")))
            if not field or field["conflict"] or field["version"] != metric.get("field_version") or field["granularity"] != metric.get("granularity") or field["types"] != metric.get("types"):
                raise ValueError("template field source, version, granularity or type is incompatible")
        settings = self.settings(identity)
        return self.save_settings(identity, {**settings, "metrics": template.get("metrics", []), "rules": template.get("rules", [])})

    def list_runs(self):
        with self.lock:
            self.discover()
            items = []
            for identity, source in self.sources.items():
                paths = [self.source_path(source[key]) for key in ("log", "rollouts", "exit", "manifest") if source.get(key)]
                signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths if path.exists())
                previous = self.summary_cache.get(identity)
                if previous and previous[0] == signature:
                    items.append({**previous[1], "pinned": self.settings(identity).get("pinned", False)})
                    continue
                config = dict(source.get("config", {}))
                if source.get("manifest"):
                    path = self.source_path(source["manifest"])
                    if path.is_file():
                        manifest = json.loads(path.read_text())
                        config = {**manifest.get("training", {}), **config}
                latest_log = None
                if source.get("log"):
                    path = self.source_path(source["log"])
                    if path.is_file():
                        with path.open("rb") as stream:
                            stream.seek(max(0, path.stat().st_size - 131072))
                            matches = re.findall(rb"step:(\d+)\s*-", stream.read())
                        latest_log = max((int(value) for value in matches), default=None)
                latest_rollout = max((int(path.stem) for path in self.source_path(source["rollouts"]).glob("*.jsonl") if path.stem.isdigit()), default=None) if source.get("rollouts") else None
                exit_code = None
                if source.get("exit") and self.source_path(source["exit"]).is_file():
                    try:
                        exit_code = int(self.source_path(source["exit"]).read_text().strip())
                    except ValueError:
                        pass
                status = "completed" if exit_code == 0 else "timeout" if exit_code == 124 else "failed" if exit_code is not None else "unconfirmed"
                summary = {"experiment_id": identity, "name": source.get("name", source["relative"]), "status": status, "lineage": source.get("lineage", "unclassified"), "config": config, "progress": {"current_step": latest_log, "total_steps": config.get("total_steps")}, "latest_log_step": latest_log, "latest_rollout_step": latest_rollout, "collected_at": time.time(), "pinned": self.settings(identity).get("pinned", False)}
                self.summary_cache[identity] = (signature, summary)
                items.append(summary)
            return items

    def detail(self, identity):
        with self.lock:
            if identity not in self.sources:
                self.discover()
            source = self.sources.get(identity)
            if source is None:
                raise KeyError(identity)
            signature = self.signature(source)
            previous = self.cache.get(identity)
            if previous and previous[0] == signature:
                return previous[1]
            directory = self.source_path(source["relative"])
            log = self.source_path(source["log"]) if source.get("log") else None
            experiment, metrics, parse = parse_log(str(log), experiment_id_override=identity) if log else (None, [], None)
            steps = read_step_metrics(log) if log else []
            rows = []
            warnings = []
            raw_rollouts = []
            if source.get("rollouts"):
                for path in sorted(self.source_path(source["rollouts"]).glob("*.jsonl")):
                    if not path.stem.isdigit():
                        continue
                    values, quality = self.cursor.read(path)
                    warnings.append({"file": path.name, **quality})
                    for value in values:
                        for record in expand_record(value):
                            raw_rollouts.append(normalize(record, int(path.stem), len(raw_rollouts)))
            if source.get("evidence"):
                staged = []
                for path in sorted(self.source_path(source["evidence"]).glob("*.jsonl")):
                    values, quality = self.cursor.read(path)
                    staged.extend(values)
                    warnings.append({"file": path.name, **quality})
                joined, errors = join_stages(staged)
                raw_rollouts.extend(normalize(record, int(record["step"]), len(raw_rollouts) + index) for index, record in enumerate(joined))
                warnings.extend({"error": error} for error in errors)
            by_step = defaultdict(list)
            for row in raw_rollouts:
                if row["limit"] is None and source.get("config", {}).get("max_response_length"):
                    row["limit"] = source["config"]["max_response_length"]
                    row["limit_source"] = source["config"].get("max_response_length_source", "source_index")
                    row["at_length_cap"] = row["length"] >= row["limit"] if finite(row["length"]) else None
                by_step[row["step"]].append(row)
            step_map = {row["step"]: dict(row) for row in steps}
            for step, records in by_step.items():
                row = step_map.setdefault(step, {"step": step})
                row["rollouts"] = len(records)
                for field, target in (("acc", "correctness_rate"), ("format_valid", "format_valid_rate"), ("at_length_cap", "at_length_cap_rate")):
                    known = [record[field] for record in records if isinstance(record.get(field), bool)]
                    row[target] = sum(known) / len(known) if known else None
                    row[f"{target}_known"] = len(known)
                for field in ("reward", "advantage", "length"):
                    known = [record[field] for record in records if finite(record.get(field))]
                    row[f"{field}_mean"] = statistics.mean(known) if known else None
                row["valid_ratio"] = row["format_valid_rate"]
                row["clip_ratio"] = row.get("response_length/clip_ratio")
                row["grad_norm"] = row.get("actor/grad_norm")
                row["kl_loss"] = row.get("actor/kl_loss")
            rows = [step_map[step] for step in sorted(step_map)]
            exit_code = None
            if source.get("exit") and self.source_path(source["exit"]).is_file():
                try:
                    exit_code = int(self.source_path(source["exit"]).read_text().strip())
                except ValueError:
                    warnings.append({"error": "invalid exit code"})
            latest_log = max((row["step"] for row in steps), default=None)
            actor_steps = {metric.step for metric in metrics if metric.metric_name in {"actor/pg_loss", "actor/grad_norm"}}
            for record in raw_rollouts:
                record["update_path_marker"] = record.get("actor_update_executed")
                record["actor_log_observed"] = record["step"] in actor_steps
                record["parameter_change"] = "not_recorded"
            latest_rollout = max(by_step, default=None)
            status = "completed" if exit_code == 0 else "timeout" if exit_code == 124 else "failed" if exit_code is not None else "observing" if signature and time.time() - max(entry[1] for entry in signature) / 1e9 < self.store.stale_seconds else "stopped"
            manifest_path = self.source_path(source["manifest"]) if source.get("manifest") else directory / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
            config = {"algorithm": manifest.get("training", {}).get("algorithm") or (experiment.algorithm if experiment else None), "model": manifest.get("model", {}).get("id") or (experiment.model if experiment else None), "seed": manifest.get("training", {}).get("seed"), "total_steps": manifest.get("training", {}).get("total_steps") or (experiment.total_training_steps if experiment else None), **source.get("config", {})}
            aggregations, mechanism = group_evidence(raw_rollouts, identity, config.get("algorithm"))
            for aggregation in aggregations:
                step_map[aggregation.step].update(aggregation.to_dict())
            evaluations = []
            for evaluation in source.get("evaluations", []):
                path = self.source_path(evaluation["metrics"]) if evaluation.get("metrics") else None
                entry = {**evaluation, "metrics": json.loads(path.read_text()) if path and path.is_file() else {}, "observed_at": path.stat().st_mtime if path and path.is_file() else None}
                if evaluation.get("exit") and self.source_path(evaluation["exit"]).is_file():
                    entry["exit_code"] = int(self.source_path(evaluation["exit"]).read_text().strip())
                evaluations.append(entry)
            value = {"schema": "workbench-v2", "experiment_id": identity, "name": source.get("name", directory.name), "lineage": source.get("lineage", "unclassified"), "status": status, "exit_code": exit_code, "config": config, "manifest": manifest, "parameters": experiment.raw_parameters if experiment else {}, "progress": {"current_step": latest_log, "total_steps": config.get("total_steps")}, "latest_log_step": latest_log, "latest_rollout_step": latest_rollout, "collected_at": time.time(), "updated_at": max((entry[1] / 1e9 for entry in signature), default=None), "steps": rows, "evaluations": evaluations, "errors": warnings, "rollout_count": len(raw_rollouts), "log_metrics": [{"step": metric.step, "phase": metric.phase, "name": metric.metric_name, "value": metric.metric_value} for metric in metrics], "diagnostics": evaluate_experiment_rules(rows, status, RuleConfig()), "mechanism": mechanism, "records": raw_rollouts}
            value["stability"] = self.store.stability_payload(metrics, aggregations)
            self.cache[identity] = (signature, value)
            return value

    def fields(self, identity):
        detail = self.detail(identity)
        streams = {"rollout": detail["records"], "log": [{item["name"]: item["value"]} for item in detail["log_metrics"]], "evaluation": [item["metrics"] for item in detail["evaluations"]]}
        fields = []
        for source, records in streams.items():
            values = defaultdict(list)
            for record in records:
                for key, value in scalar_fields(record):
                    values[key].append(value)
            for key, items in sorted(values.items()):
                known = [value for value in items if value is not None]
                types = sorted({"boolean" if isinstance(value, bool) else "number" if finite(value) else "string" if isinstance(value, str) else "indexed" for value in known})
                aggregate = None
                if types == ["boolean"]:
                    aggregate = sum(known) / len(known)
                elif types == ["number"]:
                    aggregate = statistics.mean(known)
                elif types == ["string"] and len(set(known)) <= 20 and all(len(value) <= 80 for value in known) and not re.search(r"(?:id|prompt|response|input|output|text)$", key, re.I):
                    aggregate = dict(Counter(known))
                fields.append({"key": f"{source}|sample|v1|{key}", "source": source, "path": key, "granularity": "step" if source == "log" else "sample" if source == "rollout" else "evaluation", "version": 1, "types": types, "conflict": len(types) > 1, "known": len(known), "total": len(records), "missing": len(records) - len(known), "coverage": len(known) / len(records) if records else None, "aggregate": aggregate, "direction": "unknown"})
        return fields

    def series(self, identity):
        detail = self.detail(identity)
        series = defaultdict(dict)
        for item in detail["log_metrics"]:
            if finite(item["value"]):
                series[f"log|{item['phase']}|{item['name']}"][item["step"]] = item["value"]
        for row in detail["steps"]:
            for key, value in row.items():
                if key != "step" and finite(value):
                    series[f"derived|step|{key}"][row["step"]] = value
        settings = self.settings(identity)
        for definition in settings.get("metrics", []):
            source = definition.get("source")
            key = definition.get("path")
            grouped = defaultdict(list)
            if source == "rollout":
                for record in detail["records"]:
                    value = dict(scalar_fields(record)).get(key)
                    if isinstance(value, bool) or finite(value):
                        grouped[record["step"]].append(float(value))
            elif source == "log":
                for record in detail["log_metrics"]:
                    if record["name"] == key and finite(record["value"]):
                        grouped[record["step"]].append(record["value"])
            for step, values in grouped.items():
                aggregate = definition.get("aggregation", "mean")
                function = {"mean": statistics.mean, "rate": statistics.mean, "sum": sum, "min": min, "max": max}[aggregate]
                series[f"custom|{definition.get('name', key)}"][step] = function(values)
        return [{"key": key, "points": [[step, values[step]] for step in sorted(values)]} for key, values in sorted(series.items())]

    def query(self, identity, filters):
        records = self.detail(identity)["records"]
        minimum = int(filters.get("from", -1))
        maximum = int(filters.get("to", 2**63 - 1))
        text = filters.get("text", "").lower()
        result = []
        for record in records:
            if not minimum <= record["step"] <= maximum:
                continue
            if filters.get("step") and record["step"] != int(filters["step"]):
                continue
            if filters.get("uid") and str(record.get("uid")) != filters["uid"]:
                continue
            if filters.get("sample_id") and record.get("sample_id") != filters["sample_id"]:
                continue
            if text and text not in (str(record.get("prompt", "")) + str(record.get("response", ""))).lower():
                continue
            accepted = True
            for field in ("reward", "advantage", "length"):
                for suffix, comparison in (("min", lambda value, threshold: value >= threshold), ("max", lambda value, threshold: value <= threshold)):
                    key = f"{field}_{suffix}"
                    if key in filters and (not finite(record.get(field)) or not comparison(record[field], float(filters[key]))):
                        accepted = False
            for field in ("finish_reason", "quality", "group_category", "group_signal", "selected_for_update", "actor_update_executed", "actor_log_observed", "effective_signal", "at_length_cap", "format_valid", "acc"):
                if field in filters and str(record.get(field)).lower() != filters[field].lower():
                    accepted = False
            if accepted:
                result.append(record)
        return result

    @staticmethod
    def comparison_axis(detail, alignment):
        if alignment == "step":
            return None
        metric = {"time": "timing_s/step", "tokens": "perf/total_num_tokens"}[alignment]
        measurements = defaultdict(set)
        for item in detail["log_metrics"]:
            if item["phase"] == "train" and item["name"] == metric and finite(item["value"]) and item["value"] > 0:
                measurements[item["step"]].add(item["value"])
        axis = {}
        total = 0
        for step in range(1, (detail["latest_log_step"] or 0) + 1):
            if len(measurements[step]) != 1:
                break
            total += next(iter(measurements[step]))
            axis[step] = total
        return axis

    def compare(self, identities, baseline, alignment="step"):
        identities = list(dict.fromkeys(identities))
        if not 2 <= len(identities) <= 12 or baseline not in identities:
            raise ValueError("select 2–12 runs and an included baseline")
        if alignment not in {"step", "time", "tokens"}:
            raise ValueError("unsupported comparison axis")
        details = [self.detail(identity) for identity in identities]
        axes = {item["experiment_id"]: self.comparison_axis(item, alignment) for item in details}
        position = identities.index(baseline)
        configs = [dict(scalar_fields({"config": item["config"], "manifest": item["manifest"]})) for item in details]
        config_rows = []
        for key in sorted(set().union(*(config.keys() for config in configs))):
            values = [config.get(key) for config in configs]
            config_rows.append({"key": key, "values": values, "changed": any(value != values[position] for value in values)})
        curves = defaultdict(dict)
        for item in details:
            axis = axes[item["experiment_id"]]
            for series in self.series(item["experiment_id"]):
                points = {step if axis is None else axis[step]: value for step, value in series["points"] if axis is None or step in axis}
                if points:
                    curves[series["key"]][item["experiment_id"]] = points
        common = []
        for key, by_run in sorted(curves.items()):
            if baseline not in by_run or len(by_run) < 2:
                continue
            aligned = set.intersection(*(set(points) for points in by_run.values()))
            overlap = [max(min(points) for points in by_run.values()), min(max(points) for points in by_run.values())]
            common.append({"key": key, "aligned_steps": sorted(aligned) if alignment == "step" else [], "overlap": overlap if overlap[0] <= overlap[1] else [], "series": [{"key": key, "run": item["name"], "points": sorted(by_run[item["experiment_id"]].items()), "unaligned_count": sum(not overlap[0] <= coordinate <= overlap[1] for coordinate in by_run[item["experiment_id"]]) if alignment != "step" else len(set(by_run[item["experiment_id"]]) - aligned)} for item in details if item["experiment_id"] in by_run]})
        evaluations = defaultdict(list)
        for item in details:
            for entry in item["evaluations"]:
                metrics = entry["metrics"]
                protocol = {key: metrics.get(key) for key in ("split", "dev_sha256", "decode", "samples")}
                if all(value is not None for value in protocol.values()):
                    evaluations[json.dumps(protocol, sort_keys=True)].append({"run": item["experiment_id"], "step": entry.get("checkpoint_step"), "summary": {key: metrics[key] for key in ("accuracy", "counts", "samples") if key in metrics}})
        return {"baseline": baseline, "alignment": {"step": "recorded_step", "time": "cumulative_logged_step_seconds", "tokens": "cumulative_logged_training_tokens"}[alignment], "runs": [{"id": item["experiment_id"], "name": item["name"], "last_log_step": item["latest_log_step"], "last_rollout_step": item["latest_rollout_step"], "axis_through_step": max(axes[item["experiment_id"]], default=None) if alignment != "step" else item["latest_log_step"]} for item in details], "config_rows": config_rows, "curves": common, "evaluation_protocols": [{"recorded_protocol": json.loads(key), "entries": entries, "verifier_identity": "not_verified"} for key, entries in evaluations.items() if len({entry["run"] for entry in entries}) > 1]}

    def events(self, identity, historical=False):
        settings = self.settings(identity)
        all_series = {series["key"]: dict(series["points"]) for series in self.series(identity)}
        events = []
        states = []
        for index, rule in enumerate(settings.get("rules", [])):
            series = all_series.get(rule.get("metric"), {})
            active = False
            count = 0
            recovery_count = 0
            previous_step = None
            state = "insufficient_evidence"
            recent = []
            history = []
            for step, value in sorted(series.items()):
                if previous_step is not None and step != previous_step + 1:
                    count = recovery_count = 0
                previous_step = step
                recent.append(value)
                recent = recent[-rule.get("window", 1):]
                compare = {">": lambda threshold: value > threshold, ">=": lambda threshold: value >= threshold, "<": lambda threshold: value < threshold, "<=": lambda threshold: value <= threshold}[rule["op"]]
                triggered = compare(rule["threshold"])
                recovered = value <= rule["recovery"] if rule["op"] in {">", ">="} else value >= rule["recovery"]
                count = count + 1 if triggered else 0
                recovery_count = recovery_count + 1 if recovered else 0
                state = "active" if active else "pending" if count else "clear"
                event_type = None
                if not active and count >= rule.get("window", 1):
                    active = True
                    state = "active"
                    event_type = "label_activated"
                elif active and recovery_count >= rule.get("window", 1):
                    active = False
                    state = "resolved"
                    event_type = "label_resolved"
                elif active and recovery_count:
                    state = "recovering"
                if event_type:
                    baseline_values = history[-2 * rule.get("window", 1):-rule.get("window", 1) + 1 or None]
                    baseline = statistics.median(baseline_values) if baseline_values else None
                    candidates = []
                    for metric, values in all_series.items():
                        before = values.get(step - rule.get("window", 1))
                        after = values.get(step)
                        if metric != rule["metric"] and before is not None and after is not None and before != after and any(name in metric for name in ("format_valid_rate", "at_length_cap_rate", "grad_norm", "timing_s/gen")):
                            candidates.append({"metric": metric, "before": before, "after": after, "status": "coincident_change_causality_unverified"})
                    event = {"id": f"{settings['version']}:{index}:{step}:{event_type}", "type": event_type, "rule": rule.get("name", rule["metric"]), "metric": rule["metric"], "step": step, "value": value, "window": rule.get("window", 1), "threshold": rule["threshold"], "recovery": rule["recovery"], "version": settings["version"], "origin": "historical_recompute" if historical else "observed_replay", "fact": {"baseline": baseline, "change": value - baseline if baseline is not None else None, "values": list(recent)}, "candidate_causes": candidates, "missing_evidence": ["per-sample parameter delta"], "sample_query": {"from": step - rule.get("window", 1) + 1, "to": step}, "action": f"Inspect samples and source metrics at steps {step - rule.get('window', 1) + 1}–{step}"}
                    events.append(event)
                history.append(value)
            if previous_step is not None and (self.detail(identity)["latest_log_step"] or 0) > previous_step:
                state = "insufficient_evidence"
            states.append({"rule": rule.get("name", rule["metric"]), "state": state, "active": active, "last_observed_step": previous_step})
        path = self.state_dir / f"{identity}.{'history' if historical else 'online'}.events.json"
        previous = json.loads(path.read_text()) if path.is_file() else []
        unique = {event["id"]: event for event in previous}
        unique.update({event["id"]: event for event in events})
        _atomic_json(path, list(unique.values()))
        source = self.sources[identity]
        legacy_id = self.store.experiment_id(self.source_path(source["log"]).parent) if source.get("log") else identity
        legacy = self.legacy_state_dir / "experiments" / legacy_id / "events.jsonl"
        if not legacy.is_file():
            legacy = self.legacy_state_dir / "restored" / legacy_id / "events.jsonl"
        legacy_events = []
        if legacy.is_file():
            legacy_events = [{**event, "id": "legacy-" + hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()[:16], "rule": event.get("label"), "metric": None, "fact": {"refresh_observation_step": event.get("step")}, "action": "Inspect original event observation", "origin": "legacy_refresh_observation"} for event in self.cursor.read(legacy)[0]]
        return {"states": states, "events": list(unique.values()) + legacy_events}

    def material(self, identity, kind, text=""):
        self.detail(identity)
        source = self.sources[identity]
        if kind == "log":
            value = self.source_path(source["log"]).read_text(errors="replace") if source.get("log") else ""
            value = redact(value)
            return "\n".join(line for line in value.splitlines() if text.lower() in line.lower()) if text else value
        if kind == "config":
            return redact({"parsed": self.detail(identity)["config"], "parameters": self.detail(identity)["parameters"], "manifest": self.detail(identity)["manifest"]})
        if kind == "environment":
            return redact({self.source_path(relative).name: self.source_path(relative).read_text(errors="replace") for relative in source.get("files", []) if self.source_path(relative).is_file() and self.source_path(relative).stat().st_size < 1_000_000})
        raise ValueError("unknown material")


def csv_rows(rows):
    iterator = iter(rows)
    first = next(iterator, None)
    if first is None:
        return
    keys = list(first)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(keys)
    yield buffer.getvalue()
    for row in itertools.chain([first], iterator):
        buffer.seek(0)
        buffer.truncate()
        cells = [json.dumps(row.get(key), ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else str(row.get(key, "")) for key in keys]
        writer.writerow(["'" + cell if cell.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else cell for cell in cells])
        yield buffer.getvalue()
