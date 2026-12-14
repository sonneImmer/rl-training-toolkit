# FinQA tools

> **2026-12-14 NOTICE:** Exploratory / legacy tool documentation only. Do not launch formal FULL-V1 training from old launchers or their defaults. Follow [current full-FinQA execution runbook](../../docs/research/FINQA_FULL_V1_RUNBOOK.md); the immediate task is data audit only, not NPU training.

Exploratory executable-reward pipeline for the official FinQA dataset.

The output protocol is exactly four lines: `Answer`, `Program`, `Evidence`, and `End: FINQA_END`. The deterministic scorer executes the program and checks its result against the gold answer; evidence contributes only a bounded bonus.

See `docs/finqa/README.md` for scope and reproduction commands. FinQA is a financial numerical reasoning benchmark, not a credit-risk dataset.
