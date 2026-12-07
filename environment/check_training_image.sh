#!/usr/bin/env bash
set -Eeuo pipefail

image="${1:-openpangu-72b-2512-postrain:v1-zkx-pangu-mathfix}"
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image"
docker run --rm --pull=never --network=none \
  --mount "type=bind,src=$repo,dst=/toolkit,readonly" \
  --entrypoint /bin/bash "$image" -lc '
    set -Eeuo pipefail
    python3 -c "from importlib.metadata import version; print({p: version(p) for p in (\"verl\", \"torch\", \"torch-npu\", \"vllm\", \"vllm-ascend\", \"transformers\")})"
    root=/workspace/verl
    if ! python3 /toolkit/patch_tools/patch_verl_rollout_evidence.py check --verl-root "$root"; then
      python3 /toolkit/patch_tools/patch_verl_rollout_evidence.py apply --verl-root "$root" --backup-dir /tmp/rollout-backup
      python3 /toolkit/patch_tools/patch_verl_rollout_evidence.py check --verl-root "$root"
    fi
    if ! python3 /toolkit/patch_tools/patch_verl_ngrpo.py check --verl-root "$root"; then
      python3 /toolkit/patch_tools/patch_verl_ngrpo.py apply --verl-root "$root" --backup-dir /tmp/ngrpo-backup
      python3 /toolkit/patch_tools/patch_verl_ngrpo.py check --verl-root "$root"
    fi
    python3 /toolkit/tools/amlsim/patch_verl_sft_eos.py apply --verl-root "$root"
    python3 /toolkit/tools/amlsim/patch_verl_sft_eos.py check --verl-root "$root"
  '
