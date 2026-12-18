"""Create a controlled read-only source mapping for existing server runs."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


def build_sources(root: Path, checkpoint_model_mount: str | None = None) -> dict:
    root = root.resolve()
    sources = {}
    for run in sorted(root.iterdir()):
        if not run.is_dir() or run.is_symlink():
            continue
        logs = []
        metrics = []
        for parent, directories, names in os.walk(run, followlinks=False):
            directories[:] = [name for name in directories if name not in {"checkpoints", "eval-checkpoints", "huggingface"} and not (Path(parent) / name).is_symlink()]
            if "train.log" in names:
                logs.append(Path(parent) / "train.log")
            if "metrics.json" in names:
                metrics.append(Path(parent) / "metrics.json")
        log = logs[0] if len(logs) == 1 else run / "container.log" if (run / "container.log").is_file() else None
        if log is None and not metrics:
            continue
        relative = lambda path: path.relative_to(root).as_posix()
        directory = log.parent if log else run
        source = {"name": run.name, "log": relative(log) if log else None, "rollouts": relative(directory / "rollouts"), "manifest": relative(directory / "run_manifest.json"), "exit": relative(run / "exit_code"), "lineage": "full-v1" if run.name.startswith("finqa-full-v1-") else "hpo" if "hpo" in run.name else "historical-small-sample", "files": [relative(path) for path in sorted(run.iterdir()) if path.is_file() and (path.suffix in {".sha256", ".yaml", ".json"} or path.name in {"budget", "toolkit-revision", "verl-revision"})], "evaluations": [], "config": {}}
        if log:
            text = log.read_text(errors="replace")
            limits = re.findall(r"['\"]max_response_length['\"]\s*:\s*(\d+)", text)
            if limits:
                source["config"]["max_response_length"] = int(limits[-1])
                source["config"]["max_response_length_source"] = "resolved_log_config"
        budget_path = run / "budget"
        if budget_path.is_file():
            budget = dict(re.findall(r"^(\w+)=(.+)$", budget_path.read_text(), re.M))
            for key in ("steps", "seed", "npu_count"):
                if budget.get(key, "").isdigit():
                    source["config"]["total_steps" if key == "steps" else key] = int(budget[key])
            if "algorithm" in budget:
                source["config"]["algorithm"] = budget["algorithm"]
        source["evaluations"] = [{"metrics": relative(path), "evaluation_id": f"{run.name}/{path.parent.name}", "checkpoint_step": None, "association": "run-local"} for path in metrics]
        sources[run.name] = source
    for run_name, source in sources.items():
        checkpoint = root / run_name / "checkpoint-path"
        if not checkpoint.is_file():
            continue
        target = Path(checkpoint.read_text().strip())
        if not target.is_absolute():
            target = (root.parent / target).resolve()
        match = re.search(r"global_step_(\d+)", str(target))
        for parent_name, parent in sources.items():
            if parent_name == run_name or not target.is_relative_to(root / parent_name):
                continue
            for evaluation in source["evaluations"]:
                metrics = json.loads((root / evaluation["metrics"]).read_text())
                if checkpoint_model_mount is None or metrics.get("model") != checkpoint_model_mount:
                    continue
                linked = {**evaluation, "checkpoint_step": int(match.group(1)) if match else None, "association": "recorded_checkpoint_path", "attempt_run": run_name, "exit": source["exit"]}
                parent["evaluations"].append(linked)
            if not source["evaluations"]:
                parent["evaluations"].append({"metrics": None, "evaluation_id": run_name, "checkpoint_step": int(match.group(1)) if match else None, "association": "recorded_checkpoint_path", "attempt_run": run_name, "exit": source["exit"], "status": "metrics_missing"})
            source["parent_run"] = parent_name
            source["config"]["evaluated_checkpoint_step"] = int(match.group(1)) if match else None
    return sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint-model-mount", help="Recorded evaluator model mount associated with checkpoint-path")
    args = parser.parse_args()
    sources = build_sources(args.runs_root, args.checkpoint_model_mount)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("source mapping already exists, choose a new output")
    args.output.write_text(json.dumps(sources, indent=2) + "\n")
    print(f"Mapped {len(sources)} independent run roots")
