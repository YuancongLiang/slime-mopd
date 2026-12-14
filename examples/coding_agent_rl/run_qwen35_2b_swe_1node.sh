#!/usr/bin/env bash
# Single-node (8 GPU) smoke configuration for Qwen3.5-2B coding-agent RL.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

export MODEL_PRESET="${MODEL_PRESET:-${SLIME_DIR}/scripts/models/qwen3.5-2B.sh}"
export HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/nfs_shared/models/Qwen3.5-2B}"
export REF_MODEL_PATH="${REF_MODEL_PATH:-/mnt/nfs_shared/models/Qwen3.5-2B_torch_dist}"

export ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-1}"
export ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"
export TP_SIZE="${TP_SIZE:-1}"
export PP_SIZE="${PP_SIZE:-1}"
export CP_SIZE="${CP_SIZE:-8}"
export EP_SIZE="${EP_SIZE:-1}"
export ETP_SIZE="${ETP_SIZE:-1}"
export MOE_TOKEN_DISPATCHER_TYPE="${MOE_TOKEN_DISPATCHER_TYPE:-alltoall}"
export MOE_ENABLE_DEEPEP="${MOE_ENABLE_DEEPEP:-0}"

export ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-8}"
export ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-8}"
export ROLLOUT_DP_SIZE="${ROLLOUT_DP_SIZE:-1}"
export ROLLOUT_EP_SIZE="${ROLLOUT_EP_SIZE:-1}"
export ROLLOUT_MEM_UTILIZATION="${ROLLOUT_MEM_UTILIZATION:-0.50}"
export SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-triton}"

export MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-32768}"
export MAX_GEN_LEN="${MAX_GEN_LEN:-8192}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-1}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-1}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-1}"
export EXP_TAG="${EXP_TAG:-coding_agent_qwen35_2b_1node_smoke}"

export SWE_TRAIN_PROTOCOL="${SWE_TRAIN_PROTOCOL:-swebench}"
export E2B_DEBUG="${E2B_DEBUG:-false}"
export E2B_API_URL="${E2B_API_URL:-http://127.0.0.1:3000}"
export E2B_SANDBOX_URL="${E2B_SANDBOX_URL:-http://127.0.0.1:3002}"
export E2B_PREFLIGHT="${E2B_PREFLIGHT:-1}"
export SLIME_AGENT_E2B_TEMPLATE_FROM_IMAGE="${SLIME_AGENT_E2B_TEMPLATE_FROM_IMAGE:-true}"
export RAY_PORT="${RAY_PORT:-6380}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export HOSTFILE="${HOSTFILE:-/dev/null}"
export MIN_GPU_FREE_MIB="${MIN_GPU_FREE_MIB:-20000}"

exec bash "${SCRIPT_DIR}/run_qwen36_35b_a3b_swe_8nodes.sh" "$@"
