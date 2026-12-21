"""Generate synthetic input for the V2 workbench preview."""

import argparse
import json
import math
from pathlib import Path


def create_demo(runs_root: Path) -> None:
    runs_root.mkdir(parents=True)
    for label in ("a", "b"):
        run = runs_root / f"demo-grpo-{label}"
        rollouts = run / "rollouts"
        rollouts.mkdir(parents=True)
        (run / "exit_code").write_text("0\n")
        (run / "run_manifest.json").write_text(
            json.dumps({"training": {"algorithm": "grpo", "total_steps": 48}})
        )
        with (run / "train.log").open("w") as log:
            for step in range(1, 49):
                offset = 0.2 if label == "b" else 0
                score = math.tanh((step - 10) / 12) + 0.24 * math.sin(step) + offset
                gradient = 1 + 0.4 * math.sin(step * 0.8) + 2 / (step + 1)
                log.write(
                    f"step:{step} - critic/score/mean:{score:.4f} - actor/grad_norm:{gradient:.4f}"
                    f" - timing_s/step:5.0 - perf/total_num_tokens:{320 + 4 * step}\n"
                )
                with (rollouts / f"{step}.jsonl").open("w") as samples:
                    for candidate in range(4):
                        row = {
                            "sample_id": f"demo-{step % 12:02d}",
                            "uid": f"group-{step:02d}",
                            "input": "Synthetic example: add two displayed values.",
                            "output": f"Synthetic response {candidate + 1}.",
                            "format_valid": candidate < 1 + step // 12,
                            "acc": candidate < 3,
                            "score": 2 if candidate < 3 else -1,
                            "response_token_length": 64 if candidate == 3 and step % 7 == 0 else 32 + candidate,
                            "max_response_length": 64,
                        }
                        samples.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_root", type=Path, help="New directory for synthetic runs")
    create_demo(parser.parse_args().runs_root)
