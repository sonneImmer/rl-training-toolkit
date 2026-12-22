"""Read-only next-task selector. No job submission or training side effects."""
import argparse
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "docs/research/SOL_QUEUE.json"


def select(queue):
    tasks = queue["tasks"]
    ids = [t["id"] for t in tasks]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("empty queue or duplicate id")
    done, waiting, ready, seen = set(), {}, [], set()
    busy = []
    for t in tasks:
        key, status = t["id"], t["status"]
        deps = set(t["needs"])
        if not deps <= seen:
            raise ValueError(f"{key}: missing or out-of-order dependency")
        seen.add(key)
        if status not in {"TODO", "PASS", "BLOCKED", "RUNNING"}:
            raise ValueError(f"{key}: invalid status")
        if status != "TODO" and not t.get("evidence", "").strip():
            raise ValueError(f"{key}: evidence required")
        if status in {"RUNNING", "PASS"} and not deps <= done:
            raise ValueError(f"{key}: unmet prerequisite")
        if status == "PASS":
            done.add(key)
        elif status == "RUNNING":
            busy.append(key)
        elif status == "BLOCKED":
            if not t.get("resume_when", "").strip():
                raise ValueError(f"{key}: resume_when required")
            waiting[key] = t["resume_when"]
        elif deps <= done:
            ready.append(key)
    indexed = {t["id"]: t for t in tasks}
    if sum(bool(indexed[k].get("npu")) for k in busy) > 1:
        raise ValueError("multiple active NPU jobs")
    if any(indexed[k].get("npu") for k in busy):
        ready = [k for k in ready if not indexed[k].get("npu")]
    state = "CONTINUE" if ready else "MONITOR" if busy else "RECHECK" if waiting else "COMPLETE"
    return {"state": state, "next": ready[0] if ready else None,
            "ready": ready, "monitor": busy, "recheck": waiting}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT)
    path = parser.parse_args().queue
    print(json.dumps(select(json.loads(path.read_text(encoding="utf-8"))),
                     ensure_ascii=False, indent=2))
