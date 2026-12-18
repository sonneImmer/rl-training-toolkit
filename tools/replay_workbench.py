"""Verify real archived evidence by releasing it to an isolated workbench in order."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from rl_diagnostics.experiment_store import ExperimentStore
from rl_diagnostics.workbench import Workbench


def replay(root: Path, index: Path, history: Path, output: Path):
    output.mkdir(mode=0o700)
    copy_root = output / "runs"
    copy_root.mkdir()
    source_index = json.loads(index.read_text())
    history_runs = json.loads(history.read_text())["runs"]
    selected = {run["id"]: source_index[run["id"]] for run in history_runs}
    mapping = output / "sources.json"
    mapping.write_text(json.dumps(selected))
    store = ExperimentStore(copy_root, output / "state")
    workbench = Workbench(store, mapping)
    checks = []

    def release(relative):
        if not relative or not (root / relative).is_file():
            return
        target = copy_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)

    for expected in history_runs:
        name = expected["id"]
        source = selected[name]
        identity = store.experiment_id(copy_root / name)
        release(source.get("manifest"))
        original_log = root / source["log"]
        copied_log = copy_root / source["log"]
        copied_log.parent.mkdir(parents=True, exist_ok=True)
        with original_log.open("rb") as original, copied_log.open("wb") as destination:
            held = None
            for boundary in (1, 7, 156, 172, 173, 625):
                if boundary > expected.get("steps", expected.get("last_rollout", 0)) and boundary != 625:
                    continue
                while True:
                    line = held if held is not None else original.readline()
                    held = None
                    if not line:
                        break
                    marker = re.search(rb"step:(\d+)\s*-", line)
                    if marker and int(marker.group(1)) > boundary:
                        held = line
                        break
                    destination.write(line)
                destination.flush()
                if source.get("rollouts"):
                    for file in (root / source["rollouts"]).glob("*.jsonl"):
                        if file.stem.isdigit() and int(file.stem) <= boundary and not (copy_root / source["rollouts"] / file.name).exists():
                            release((Path(source["rollouts"]) / file.name).as_posix())
                detail = workbench.detail(identity)
                assert not any(item["metrics"] or item.get("exit_code") is not None for item in detail["evaluations"])
                assert detail["latest_log_step"] is None or detail["latest_log_step"] <= boundary
                assert detail["latest_rollout_step"] is None or detail["latest_rollout_step"] <= boundary
                if boundary in (1, 7) and expected["type"] in ("grpo", "ngrpo"):
                    rows = workbench.query(identity, {"step": str(boundary)})
                    assert len(rows) == 40
                    if boundary == 1:
                        assert sum(row.get("format_valid") is True for row in rows) == 0
                    elif expected["type"] == "grpo":
                        assert sum(row.get("format_valid") is True for row in rows) == 40
                    else:
                        assert sum(row.get("at_length_cap") is True for row in rows) == 38
                checks.append({"algorithm": expected["type"], "released_through": boundary, "log_step": detail["latest_log_step"], "rollout_step": detail["latest_rollout_step"]})
        release(source.get("exit"))
        for evaluation in source.get("evaluations", []):
            release(evaluation.get("metrics"))
            release(evaluation.get("exit"))
        detail = workbench.detail(identity)
        assert detail["latest_log_step"] == expected.get("steps", expected.get("last_actor_log"))
        if expected["type"] == "ngrpo":
            assert detail["exit_code"] == 124 and detail["rollout_count"] == expected["rollout_records"]
            tail = workbench.query(identity, {"step": "173"})
            assert len(tail) == 40 and all(not row["actor_log_observed"] and row["parameter_change"] == "not_recorded" for row in tail)
            attempts = [item for item in detail["evaluations"] if item["checkpoint_step"] == 156]
            assert sorted(item["exit_code"] for item in attempts) == [0, 1]
            success = next(item for item in attempts if item["exit_code"] == 0)["metrics"]
            assert (success["counts"]["acc"], success["samples"]) == (115, 883)
        if expected["type"] == "sft":
            assert detail["rollout_count"] == 0
            assert any((entry["metrics"].get("counts", {}).get("acc"), entry["metrics"].get("samples")) == tuple(expected["dev"]) for entry in detail["evaluations"])
    return {"source": "original archived logs and rollout JSONL", "checks": checks, "training_started": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "index", "history", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = replay(args.source, args.index, args.history, args.output)
    (args.output / "replay_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
