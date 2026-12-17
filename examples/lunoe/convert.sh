#!/usr/bin/env bash
# Convert into a fresh directory and optionally verify the complete HF round trip.
set -euo pipefail
cd "$(dirname "$0")/../.."
source examples/lunoe/env.sh
source scripts/models/lunoe-2B.sh
: "${VIEW:?Set VIEW to a fresh absolute directory}"
HF=${HF:-/mnt/nfs_shared/milu/models/lunoe2b}
python examples/lunoe/prepare_rollout.py "$HF" "$VIEW"
torchrun --standalone --nproc-per-node=1 tools/convert_hf_to_torch_dist.py "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$VIEW/learner" --save "$VIEW/torch_dist" --attention-backend flash
if [[ ${ROUNDTRIP:-0} == 1 ]]; then
    # Preserve the original assets, including the official config/model code, in the HF export.
    python tools/convert_torch_dist_to_hf.py --input-dir "$VIEW/torch_dist/release" \
        --output-dir "$VIEW/returned" --model-name LUNOEConfig --origin-hf-dir "$HF"
    python examples/lunoe/validate.py weights --hf "$HF" --returned "$VIEW/returned"
fi
