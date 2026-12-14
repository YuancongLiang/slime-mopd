#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PRESET:?Set MODEL_PRESET to a scripts/models/*.sh file}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the teacher HF config/tokenizer directory}"
: "${TEACHER_CHECKPOINT:?Set TEACHER_CHECKPOINT to frozen HF or Megatron weights}"
: "${TEACHER_ID:?Set TEACHER_ID to its registry id}"
: "${TEACHER_VERSION:?Set TEACHER_VERSION to its immutable registry version}"
TEACHER_TP=${TEACHER_TP:-1}
TEACHER_PORT=${TEACHER_PORT:-7999}
export CUDA_DEVICE_MAX_CONNECTIONS=1
if [[ -n ${MEGATRON_ROOT:-} ]]; then
  export PYTHONPATH="$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/../../scripts/local-flash-attn.sh"
source "$MODEL_PRESET"

source "$(dirname -- "${BASH_SOURCE[0]}")/parallelism.sh"
TEACHER_EP=${TEACHER_EP:-1}
TEACHER_ETP=${TEACHER_ETP:-1}
TEACHER_GPUS=${TEACHER_GPUS:-$(python3 -c 'import math, sys; tp, ep, etp = map(int, sys.argv[1:]); print(math.lcm(tp, ep * etp))' "$TEACHER_TP" "$TEACHER_EP" "$TEACHER_ETP")}
opd_parallel_args "$TEACHER_TP" "$TEACHER_EP" "$TEACHER_ETP" "$TEACHER_GPUS"
TEACHER_DP=$((TEACHER_GPUS / TEACHER_TP))

exec torchrun --standalone --nproc-per-node="$TEACHER_GPUS" -m slime.opd.teacher_server \
  "${MODEL_ARGS[@]}" \
  --debug-train-only --actor-num-nodes 1 --actor-num-gpus-per-node "$TEACHER_GPUS" \
  --hf-checkpoint "$HF_CHECKPOINT" --load "$TEACHER_CHECKPOINT" \
  --opd-server-id "$TEACHER_ID" --opd-server-version "$TEACHER_VERSION" \
  --opd-server-port "$TEACHER_PORT" --opd-server-batch-tokens "${TEACHER_BATCH_TOKENS:-0}" \
  --opd-server-batch-wait-ms "${TEACHER_BATCH_WAIT_MS:-0}" \
  "${OPD_PARALLEL_ARGS[@]}" \
  --bf16 --micro-batch-size 1 --global-batch-size "$TEACHER_DP" --rollout-batch-size "$TEACHER_DP" --num-rollout 0 \
  --seq-length 32768 --max-position-embeddings 32768 \
  --attention-dropout 0 --hidden-dropout 0 --attention-backend flash \
  --qwen-gdn-backend fla "$@"
