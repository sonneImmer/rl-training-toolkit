# FINQA-FULL-DATA-01 validation report

Date: 2026-12-14 Asia/Shanghai

## Commands and exit codes

- `git -C assets/FinQA rev-parse HEAD` exited 0
- `python3 rl-training-toolkit/tools/finqa/validate_finqa.py --source assets/FinQA --output artifacts/finqa-full-v1/source_validation.json` exited 0
- `PYTHONPATH=.data-deps python3 rl-training-toolkit/tools/finqa/prepare_finqa.py --source assets/FinQA --output artifacts/finqa-full-v1/rl` exited 0
- `PYTHONPATH=.data-deps python3 rl-training-toolkit/tools/finqa/prepare_finqa_sft.py --source assets/FinQA --output artifacts/finqa-full-v1/sft` exited 0
- The first RL conversion with system Python exited 1 because `pandas` was missing. The conversion was rerun in `.data-deps` and passed.

## Verified inputs

- Source revision `0f16e2867befa6840783e58be38c9efb9229d742`
- Raw rows train/dev/test `6251/883/1147`
- Local verifier validated `8281` records with `0` failures
- RL and SFT Parquet outputs were generated from the official JSON source
- Test data was converted and validator-checked. It was not used for training or tuning

## Status

The source program validation and dataset conversion completed. The data audit is BLOCKED on the open checks below. SFT-V1 requires separate training authorization after the data audit passes.

The previous SFT, GRPO, NGRPO, baseline, and HPO runs remain historical and are excluded from the new full-data baseline.

## Duplicate and length audit

- ID sets are unique within each split.
- Normalized question text has 25 cross-split matches, which are not sufficient to establish leakage because the source contains recurring financial questions across different reports.
- One normalized full prompt occurs in both Train and Dev. The converted train data still includes the overlapping row.
- The available local tokenizer audit for the prior one-row-removed SFT conversion reported maximum train/dev prompt lengths of 2,521/2,395 and zero samples over 4,096. The exact full official conversion needs a tokenizer rerun in the training image before SFT.

## Current gate

The official source, row counts, local Verifier, and Parquet conversion passed. The full-prompt duplicate and exact tokenizer audit remain open, so the data task is not promoted to `PASS`.

Difficulty coverage, Reward golden tests, and current image/patch evidence remain open. No new training was started. The 6,251 converted train rows are the pre-filter count.
