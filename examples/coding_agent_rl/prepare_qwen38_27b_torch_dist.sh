#!/usr/bin/env bash
# Convert the local Qwen3.8-27B checkpoint to a Megatron torch_dist checkpoint.
# The checkpoint config is Qwen3.5-compatible, so use the qwen3.5-27B preset.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MODEL_ROOT="${MODEL_ROOT:-/mnt/nfs_shared/models}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${SLIME_DIR}/local/src/Megatron-LM}"
CONDA_ROOT="${CONDA_ROOT:-/root/miniconda3}"

HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_ROOT}/Qwen3.8-27B}"
SAVE_CHECKPOINT="${SAVE_CHECKPOINT:-${MODEL_ROOT}/Qwen3.8-27B_torch_dist}"
MODEL_PRESET="${MODEL_PRESET:-${SLIME_DIR}/scripts/models/qwen3.5-27B.sh}"

[[ -d "${HF_CHECKPOINT}" ]] || { echo "Missing HF checkpoint: ${HF_CHECKPOINT}" >&2; exit 1; }
[[ -f "${MODEL_PRESET}" ]] || { echo "Missing model preset: ${MODEL_PRESET}" >&2; exit 1; }
[[ -d "${MEGATRON_ROOT}" ]] || { echo "Missing Megatron-LM: ${MEGATRON_ROOT}" >&2; exit 1; }

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${SLIME_CONDA_ENV:-slime-0.4.0}"
source "${MODEL_PRESET}"

export PYTHONPATH="${MEGATRON_ROOT}:${SLIME_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

mkdir -p "${SAVE_CHECKPOINT}"
exec torchrun --standalone --nproc-per-node=8 \
  "${SLIME_DIR}/tools/convert_hf_to_torch_dist.py" \
  "${MODEL_ARGS[@]}" \
  --tensor-model-parallel-size 4 \
  --pipeline-model-parallel-size 2 \
  --context-parallel-size 1 \
  --bf16 \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --save "${SAVE_CHECKPOINT}"
