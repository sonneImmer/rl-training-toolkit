"""Optional sharded observation stream and complete-line incremental reader."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
import warnings
from pathlib import Path


class EvidenceWriter:
    def __init__(self, directory: str | Path, run: str, rank: int):
        self.directory = Path(directory)
        self.run = run
        self.rank = rank
        self.lock = threading.Lock()
        self.path = self.directory / f"rank-{rank}-{uuid.uuid4().hex}.jsonl"

    def record(self, stage: str, step: int, attempt: int, uid: str, rollout_id: str, **fields) -> bool:
        if stage not in {"generated", "selected", "updated"}:
            raise ValueError("unsupported evidence stage")
        payload = {**fields, "schema": "rollout-evidence-v2", "run": self.run, "rank": self.rank, "stage": stage, "step": step, "attempt": attempt, "uid": uid, "rollout_id": rollout_id}
        try:
            data = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode()
            with self.lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                with self.path.open("ab") as stream:
                    stream.write(data)
                    stream.flush()
            return True
        except (OSError, ValueError, TypeError) as error:
            warnings.warn(f"evidence observation failed: {error}", RuntimeWarning, stacklevel=2)
            return False


class JsonlCursor:
    def __init__(self):
        self.files: dict[str, dict] = {}

    def read(self, path: Path) -> tuple[list[dict], dict]:
        key = str(path)
        stat = path.stat()
        previous = self.files.get(key)
        with path.open("rb") as stream:
            prefix = hashlib.sha256(stream.read(min(stat.st_size, 256))).hexdigest()
            reset = previous is None or previous["inode"] != stat.st_ino or stat.st_size < previous["size"]
            if previous and stat.st_mtime_ns != previous["mtime"]:
                reset = reset or stat.st_size == previous["size"]
                stream.seek(0)
                reset = reset or hashlib.sha256(stream.read(previous["prefix_size"])).hexdigest() != previous["prefix"]
                stream.seek(max(0, previous["offset"] - 64))
                reset = reset or stream.read(min(64, previous["offset"])) != previous["boundary"]
            state = {"offset": 0, "rows": [], "bad_lines": 0, "lines": 0} if reset else previous
            stream.seek(state["offset"])
            data = stream.read()
            complete = data.rfind(b"\n") + 1
            for raw in data[:complete].splitlines():
                if not raw.strip():
                    continue
                state["lines"] += 1
                try:
                    value = json.loads(raw)
                    if not isinstance(value, dict):
                        raise ValueError("expected object")
                    state["rows"].append(value)
                except (ValueError, UnicodeDecodeError):
                    state["bad_lines"] += 1
            state.update({"offset": state["offset"] + complete, "size": stat.st_size, "mtime": stat.st_mtime_ns, "inode": stat.st_ino, "prefix": prefix, "prefix_size": min(stat.st_size, 256)})
            stream.seek(max(0, state["offset"] - 64))
            state["boundary"] = stream.read(min(64, state["offset"]))
        self.files[key] = state
        return state["rows"], {"lines": state["lines"], "bad_lines": state["bad_lines"], "pending_bytes": stat.st_size - state["offset"], "reset": reset}


def expand_record(record: dict) -> list[dict]:
    responses = record.get("output", record.get("response"))
    if not isinstance(responses, list):
        return [record]
    return [{key: value[index] if isinstance(value, list) and len(value) == len(responses) else value for key, value in record.items()} for index in range(len(responses))]


def join_stages(records: list[dict]) -> tuple[list[dict], list[str]]:
    joined = {}
    errors = []
    for record in records:
        keys = ("run", "rank", "step", "attempt", "uid", "rollout_id")
        if any(record.get(key) is None for key in keys):
            errors.append("incomplete stage identity")
            continue
        identity = tuple(str(record[key]) for key in keys)
        item = joined.setdefault(identity, {key: record[key] for key in keys})
        stage = record.get("stage")
        if stage not in {"generated", "selected", "updated"}:
            errors.append("unsupported stage")
            continue
        item.setdefault("stages", {})[stage] = record
    output = []
    for item in joined.values():
        stages = item["stages"]
        if "generated" not in stages:
            errors.append("stage missing generation")
            continue
        merged = dict(stages["generated"])
        for stage in ("selected", "updated"):
            merged.update(stages.get(stage, {}))
        merged["observed_stages"] = sorted(stages)
        merged.pop("stage", None)
        output.append(merged)
    return output, errors
