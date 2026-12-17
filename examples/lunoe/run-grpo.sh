#!/usr/bin/env bash
# Two dedicated GPUs, one learner and one rollout engine. Run from the Slime environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
source examples/lunoe/env.sh
export RAY_USAGE_STATS_ENABLED=0
export RAY_ADDRESS=${RAY_ADDRESS:-local}
export PYTHONUNBUFFERED=1
extra=()
case "${MODEL:-lunoe}" in
  lunoe)
    source scripts/models/lunoe-2B.sh
    : "${VIEW:?Run prepare_rollout.py and set VIEW to its output directory}"
    hf=$VIEW/learner
    export SGLANG_EXTERNAL_MODEL_PACKAGE=slime_plugins.lunoe_sglang
    extra+=(--check-weight-update-equal --check-final-weight-update-equal --sglang-config "$VIEW/rollout/sglang.yaml")
    ;;
  qwen)
    source scripts/models/qwen3.5-2B.sh
    hf=${QWEN_HF:-/mnt/nfs_shared/models/Qwen3.5-2B}
    unset SGLANG_EXTERNAL_MODEL_PACKAGE
    ;;
  *) echo 'MODEL must be lunoe or qwen' >&2; exit 2 ;;
esac

exec python train.py "${MODEL_ARGS[@]}" "${extra[@]}" \
  --hf-checkpoint "$hf" --load "${LOAD:-$hf}" --finetune \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --prompt-data examples/lunoe/prompts.jsonl --input-key prompt --label-key label \
  --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking":true}' \
  --custom-rm-path examples.lunoe.reward.reward --advantage-estimator grpo \
  --start-rollout-id 0 --num-rollout 3 --rollout-batch-size 2 --n-samples-per-prompt 4 --global-batch-size 8 \
  --rollout-max-response-len 1024 --rollout-temperature 1 --seed 1234 \
  --bf16 --micro-batch-size 1 --use-dynamic-batch-size --max-tokens-per-gpu 2048 \
  --seq-length 4096 --max-position-embeddings 4096 --log-probs-chunk-size 256 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --kl-coef 0 --entropy-coef 0 \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-backend flash --qwen-gdn-backend fla --sglang-attention-backend triton \
  --sglang-disable-radix-cache --sglang-disable-cuda-graph --sglang-mem-fraction-static 0.55 \
  --sglang-max-running-requests 12 --sglang-context-length 4096 --sglang-max-total-tokens 16384 \
  --train-env-vars '{"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES":"0"}' "$@"
