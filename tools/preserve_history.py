"""Read-only inventory and restore verification of explicitly selected evidence roots."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from experiment_bundle import export_bundle, import_bundle, sha256


EXCLUDED_DIRS = {"checkpoints", "eval-checkpoints", ".git", "__pycache__", "node_modules"}
WEIGHT_SUFFIXES = {".pt", ".bin", ".safetensors", ".pth"}


def evidence_files(root: Path):
    for parent, directories, names in os.walk(root, followlinks=False):
        directories[:] = sorted(name for name in directories if name not in EXCLUDED_DIRS and not (Path(parent) / name).is_symlink())
        for name in sorted(names):
            path = Path(parent) / name
            if not path.is_symlink() and path.suffix not in WEIGHT_SUFFIXES:
                yield path


def preserve(runs_root: Path, output: Path, worktrees: list[Path], attachments: list[Path]) -> dict:
    if output.exists():
        raise ValueError("archive_id must point to a new directory")
    runs_root = runs_root.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(runs_root):
        raise ValueError("archive must be outside runs-root")
    sources = {run.name: list(evidence_files(run)) for run in sorted(runs_root.iterdir()) if run.is_dir() and not run.is_symlink()}
    required = sum(path.stat().st_size for files in sources.values() for path in files)
    if shutil.disk_usage(output.parent).free < required * 4 + 100_000_000:
        raise ValueError("insufficient space for snapshot, bundle and restore")
    output.mkdir()
    inventory = {"schema": "history-preservation-v2", "created_at": datetime.now(timezone.utc).isoformat(), "runs": [], "worktrees": [], "attachments": [], "gaps": []}
    snapshot_root = output / "originals"
    sidecars = {}
    for run_name, paths in sources.items():
        run = runs_root / run_name
        entries = []
        for source in paths:
            before = source.stat()
            relative = source.relative_to(run)
            destination = snapshot_root / run_name / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            digest = sha256(destination)
            stable = source.stat().st_mtime_ns == before.st_mtime_ns and source.stat().st_size == before.st_size
            entry = {"path": relative.as_posix(), "source": str(source), "size": destination.stat().st_size, "sha256": digest, "status": "sealed" if stable and sha256(source) == digest else "unsealed"}
            if source.suffix == ".jsonl":
                lines = destination.read_bytes().splitlines()
                parsed = []
                bad = 0
                for line in lines:
                    try:
                        parsed.append(json.loads(line))
                    except (ValueError, UnicodeDecodeError):
                        bad += 1
                entry.update({"lines": len(lines), "parseable": len(parsed), "bad_lines": bad, "duplicate_lines": len(lines) - len(set(lines))})
            entries.append(entry)
        checkpoints = [{"path": path.relative_to(run).as_posix(), "size": path.stat().st_size, "accessible": os.access(path, os.R_OK), "sha256": None, "status": "retained_at_source_hash_pending"} for path in sorted(run.rglob("*")) if path.is_file() and not path.is_symlink() and path.suffix in WEIGHT_SUFFIXES]
        rollout_steps = sorted({int(path.stem) for path in paths if path.parent.name == "rollouts" and path.stem.isdigit()})
        inventory["runs"].append({"run": run_name, "lineage": "full-v1" if run_name.startswith("finqa-full-v1-") else "hpo" if "hpo" in run_name else "historical-small-sample", "files": entries, "checkpoints": checkpoints, "rollout_steps": rollout_steps, "missing_steps": sorted(set(range(1, max(rollout_steps, default=0) + 1)) - set(rollout_steps))})
        if entries:
            sidecars[run_name] = [entry["path"] for entry in entries]
    for worktree in worktrees:
        entry = {"source": str(worktree), "head": subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip(), "status": subprocess.check_output(["git", "-C", str(worktree), "status", "--porcelain=v1"], text=True)}
        destination = output / "worktrees" / worktree.name
        destination.mkdir(parents=True)
        for args, name in [(["diff", "--binary"], "unstaged.patch"), (["diff", "--cached", "--binary"], "staged.patch")]:
            (destination / name).write_bytes(subprocess.check_output(["git", "-C", str(worktree), *args]))
        untracked = subprocess.check_output(["git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard", "-z"]).decode().split("\0")
        for name in filter(None, untracked):
            source = worktree / name
            if source.is_file() and not source.is_symlink():
                target = destination / "untracked" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        inventory["worktrees"].append(entry)
    for index, source in enumerate(attachments):
        if not source.is_file():
            inventory["gaps"].append({"source": str(source), "status": "missing"})
            continue
        target = output / "attachments" / str(index) / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        inventory["attachments"].append({"source": str(source), "path": str(target.relative_to(output)), "sha256": sha256(target)})
    (output / "sidecars.json").write_text(json.dumps(sidecars, indent=2))
    bundle = output / "evidence.tar.gz"
    manifest = export_bundle(snapshot_root, bundle, None, True, sidecars)
    import_bundle(bundle, output / "restored")
    check = {"runs": len(manifest["runs"]), "files": sum(len(run["files"]) for run in manifest["runs"]), "hashes_verified": True, "bundle_sha256": sha256(bundle), "weights_copied": False, "checkpoint_hash_status": "pending", "unsealed_files": sum(entry["status"] != "sealed" for run in inventory["runs"] for entry in run["files"])}
    (output / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2))
    (output / "restore_check.json").write_text(json.dumps(check, indent=2))
    (output / "checksums.sha256").write_text("".join(f"{entry['sha256']}  originals/{run['run']}/{entry['path']}\n" for run in inventory["runs"] for entry in run["files"]))
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worktree", action="append", type=Path, default=[])
    parser.add_argument("--attachment", action="append", type=Path, default=[])
    args = parser.parse_args()
    print(json.dumps(preserve(args.runs_root, args.output, args.worktree, args.attachment), indent=2))


if __name__ == "__main__":
    main()
