"""Hash preserved checkpoint shards in place without copying model data."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiment_bundle import sha256


def verify(root: Path, inventory: Path, history: Path, output: Path):
    if output.exists():
        raise ValueError("verification output already exists")
    expected = {run["id"] for run in json.loads(history.read_text())["runs"]}
    records = json.loads(inventory.read_text())["runs"]
    entries = [(run["run"], item) for run in records if run["run"] in expected for item in run["checkpoints"]]
    result = {"schema": "checkpoint-verification-v2", "expected_runs": sorted(expected), "total_shards": len(entries), "verified": []}

    def hash_entry(pair):
        run, item = pair
        source = (root / run / item["path"]).resolve(strict=True)
        source.relative_to(root.resolve())
        before = source.stat()
        digest = sha256(source)
        after = source.stat()
        return {"run": run, "path": item["path"], "size": after.st_size, "sha256": digest, "stable": before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns}

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(hash_entry, pair) for pair in entries]
        for future in as_completed(futures):
            result["verified"].append(future.result())
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2))
            os.replace(temporary, output)
            print(f"Verified {len(result['verified'])}/{len(entries)} checkpoint shards", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    verify(args.runs_root, args.inventory, args.history, args.output)
