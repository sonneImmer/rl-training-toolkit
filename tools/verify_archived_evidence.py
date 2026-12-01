#!/usr/bin/env python3
"""Verify archived experiment arithmetic; optionally check real dataset bytes.

This does NOT reproduce a training run, prove checkpoint provenance, or verify
model inference. Without --amlsim-test/--finqa-rl-dir, dataset checks are SKIPPED.
Requires only Python standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Audit:
    def __init__(self) -> None:
        self.checks = 0
        self.errors: list[str] = []
        self.skipped: list[str] = []

    def check(self, passed: bool, reason: str) -> None:
        self.checks += 1
        if not passed:
            self.errors.append(reason)


def close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12)


def audit_archive(root: Path, audit: Audit) -> list[dict]:
    base = root / "docs" / "amlsim" / "results" / "algorithm_comparison_20261112"
    comparison = read_json(base / "comparison.json")
    summary = []
    for algorithm in ("grpo", "ngrpo", "ppo"):
        matches = [x for x in comparison["experiments"] if x.get("algorithm") == algorithm]
        audit.check(len(matches) == 1, f"{algorithm}: exactly one comparison record")
        if len(matches) != 1:
            continue
        experiment = matches[0]
        metrics = read_json(base / f"{algorithm}_step150_metrics.json")
        risk = metrics["risk"]
        n = metrics["samples"]
        tp, fp, tn, fn, invalid = (
            risk["true_positive"], risk["false_positive"],
            risk["true_negative"], risk["false_negative"], risk["invalid_output"],
        )
        audit.check(n == 800, f"{algorithm}: expected archival sample count 800")
        audit.check(tp + fp + tn + fn + invalid == n, f"{algorithm}: confusion counts sum")
        accuracy = (tp + tn) / n
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        for name, calculated in (
            ("accuracy", accuracy), ("precision", precision),
            ("recall", recall), ("f1", f1)
        ):
            audit.check(close(calculated, risk[name]), f"{algorithm}: {name} arithmetic")
        eval_summary = experiment["evaluation"]["summary"]
        audit.check(eval_summary["samples"] == n, f"{algorithm}: comparison sample count")
        audit.check(close(eval_summary["risk_accuracy"], risk["accuracy"]),
                    f"{algorithm}: comparison accuracy")
        audit.check(experiment["steps"] == 150, f"{algorithm}: archival step count")
        summary.append({
            "algorithm": algorithm,
            "samples": n,
            "true_positive": tp, "false_positive": fp,
            "true_negative": tn, "false_negative": fn,
            "accuracy": accuracy,
            "low_information_group_ratio": experiment.get("low_information_group_ratio"),
            "original_run_status": experiment.get("status"),
        })
    return summary


def audit_dataset_hashes(root: Path, audit: Audit, amlsim_test: Path | None,
                         finqa_rl_dir: Path | None) -> dict:
    result: dict = {"amlsim_test": "NOT_CHECKED", "finqa_rl": "NOT_CHECKED"}
    if amlsim_test is not None:
        source = root / "docs/amlsim/results/algorithm_comparison_20261112/test_dataset.sha256"
        raw = source.read_text(encoding="utf-8").strip().splitlines()
        audit.check(len(raw) == 1, "AMLSim SHA manifest has exactly one entry")
        if len(raw) == 1:
            match = re.fullmatch(r"([a-fA-F0-9]{64})\s+test\.parquet", raw[0])
            audit.check(match is not None, "AMLSim SHA manifest entry format")
            if match:
                if amlsim_test.is_file():
                    audit.check(sha256_file(amlsim_test) == match.group(1).lower(),
                                "AMLSim test.parquet content SHA-256")
                    result["amlsim_test"] = "CHECKED"
                else:
                    audit.check(False, "AMLSim test.parquet does not exist")
    else:
        audit.skipped.append("AMLSim test Parquet SHA: dataset not supplied")

    if finqa_rl_dir is not None:
        manifest = read_json(root / "docs/finqa/results/rl_dataset_manifest.json")
        result["finqa_rl"] = {}
        for split, info in manifest["splits"].items():
            path = finqa_rl_dir / f"{split}.parquet"
            if not path.is_file():
                audit.check(False, f"FinQA {split}: {path} not found")
                result["finqa_rl"][split] = "MISSING"
                continue
            audit.check(sha256_file(path) == info["parquet_sha256"],
                        f"FinQA {split} Parquet SHA-256")
            result["finqa_rl"][split] = "CHECKED"
    else:
        audit.skipped.append("FinQA Parquet SHA: dataset not supplied")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--amlsim-test", type=Path, default=None)
    parser.add_argument("--finqa-rl-dir", type=Path, default=None,
                        help="Directory containing train.parquet, dev.parquet, test.parquet")
    parser.add_argument("--output", type=Path, default=None,
                        help="Write machine-readable audit JSON to a secure local path")
    args = parser.parse_args()
    audit = Audit()
    try:
        summary = audit_archive(args.repo_root, audit)
        datasets = audit_dataset_hashes(
            args.repo_root, audit, args.amlsim_test, args.finqa_rl_dir
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        audit.errors.append(f"Archive reading/structure failed: {exc}")
        summary, datasets = [], {}
    payload = {
        "result": "PASS" if not audit.errors else "FAIL",
        "scope": "Git-archived metrics arithmetic; NOT a new training or inference evaluation",
        "checks_executed": audit.checks,
        "errors": audit.errors,
        "skipped": audit.skipped,
        "datasets": datasets,
        "archived_results": summary,
        "new_server_training": "NOT_RUN",
    }
    formatted = json.dumps(payload, indent=2, ensure_ascii=False)
    print(formatted)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formatted + "\n", encoding="utf-8")
    return 0 if not audit.errors else 1


if __name__ == "__main__":
    sys.exit(main())
