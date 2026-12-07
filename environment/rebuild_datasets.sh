#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 FINQA_SOURCE UCI_SOURCE_ZIP NEW_DATA_ROOT" >&2
  exit 2
fi
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
finqa="$(realpath -e -- "$1")"
uci="$(realpath -e -- "$2")"
data="$(realpath -m -- "$3")"
python="${PYTHON:-python3}"

# Validate sources before writing any generated data.
"$python" - "$repo" "$finqa" "$uci" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

repo, finqa, uci = map(Path, sys.argv[1:])
manifests = repo / "docs"
finqa_manifest = json.loads((manifests / "finqa/results/rl_dataset_manifest.json").read_text())
finance_manifest = json.loads((manifests / "finance_risk/results/dataset_manifest.json").read_text())
sources = {
    finqa / "dataset" / (split + ".json"): metadata["source_sha256"]
    for split, metadata in finqa_manifest["splits"].items()
}
sources[uci] = finance_manifest["source_sha256"]
for path, expected in sources.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        sys.exit(f"Source SHA256 mismatch: {path}")
    print(f"Verified {path}")
PY

# A single rename publishes all datasets after conversion succeeds.
if [[ -e "$data" || -L "$data" ]]; then
  echo "Data root already exists: $data" >&2
  exit 1
fi
stage="$(mktemp -d -- "$data.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
"$python" "$repo/tools/finqa/validate_finqa.py" --source "$finqa"
"$python" "$repo/tools/finqa/prepare_finqa.py" --source "$finqa" --output "$stage/finqa_executable_v2"
"$python" "$repo/tools/finqa/prepare_finqa_sft.py" --source "$finqa" --output "$stage/finqa_sft_v2"
"$python" "$repo/tools/amlsim/prepare_amlsim_typology.py" --output "$stage/amlsim_typology_rules_v1_20261021"
"$python" "$repo/tools/finance_risk/prepare_taiwanese_bankruptcy.py" --source-zip "$uci" \
  --output "$stage/finance_taiwanese_bankruptcy_v2_20261020"
"$python" "$repo/tools/finance_risk/prepare_finance_risk_sft.py" \
  --source "$stage/finance_taiwanese_bankruptcy_v2_20261020" --output "$stage/finance_taiwanese_bankruptcy_sft_v1_20261020"
"$python" - "$stage" "$data" <<'PY_MANIFEST'
import json
from pathlib import Path
import sys

stage, destination = map(Path, sys.argv[1:])
manifest = stage / "finance_taiwanese_bankruptcy_sft_v1_20261020/manifest.json"
metadata = json.loads(manifest.read_text())
metadata["source"] = str(destination / "finance_taiwanese_bankruptcy_v2_20261020")
manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
PY_MANIFEST
chmod a+rx "$stage"
mv -T --no-clobber -- "$stage" "$data"
if [[ -d "$stage" ]]; then
  echo "Data root appeared during conversion: $data" >&2
  exit 1
fi
