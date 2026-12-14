#!/usr/bin/env bash
# Single-node (8 GPU) smoke configuration for Qwen3.8-27B coding-agent RL.
# The local checkpoint uses the Qwen3.5 text architecture and the matching
# Megatron model preset is scripts/models/qwen3.5-27B.sh.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
RESOURCE_ROOT="${RESOURCE_ROOT:-/mnt/nfs_shared/milu/coding_agent_rl}"
MODEL_ROOT="${MODEL_ROOT:-/mnt/nfs_shared/models}"
E2B_HOST="${E2B_HOST:-10.10.20.154}"

export MODEL_PRESET="${MODEL_PRESET:-${SLIME_DIR}/scripts/models/qwen3.5-27B.sh}"
export HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_ROOT}/Qwen3.8-27B}"
export REF_MODEL_PATH="${REF_MODEL_PATH:-${MODEL_ROOT}/Qwen3.8-27B_torch_dist}"
export PROMPT_DATA="${PROMPT_DATA:-${RESOURCE_ROOT}/dataset/swe-bench-verified-smoke.jsonl}"

export ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-1}"
export ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"
export TP_SIZE="${TP_SIZE:-4}"
export PP_SIZE="${PP_SIZE:-1}"
export CP_SIZE="${CP_SIZE:-2}"
export EP_SIZE="${EP_SIZE:-1}"
export ETP_SIZE="${ETP_SIZE:-1}"

export ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-8}"
export ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-8}"
export ROLLOUT_DP_SIZE="${ROLLOUT_DP_SIZE:-1}"
export ROLLOUT_EP_SIZE="${ROLLOUT_EP_SIZE:-1}"
export ROLLOUT_MEM_UTILIZATION="${ROLLOUT_MEM_UTILIZATION:-0.55}"
export SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-triton}"

# One sample and short context keep this first run focused on model loading,
# sandbox rollout, evaluation, and one optimizer step.
export MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-16384}"
export MAX_GEN_LEN="${MAX_GEN_LEN:-4096}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-1}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-1}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-1}"
export EXP_TAG="${EXP_TAG:-coding_agent_qwen38_27b_1node_smoke}"

export SWE_TRAIN_PROTOCOL="${SWE_TRAIN_PROTOCOL:-swebench}"
export E2B_DEBUG="${E2B_DEBUG:-false}"
export E2B_API_URL="${E2B_API_URL:-http://${E2B_HOST}:3000}"
export E2B_SANDBOX_URL="${E2B_SANDBOX_URL:-http://${E2B_HOST}:3002}"
export E2B_PREFLIGHT="${E2B_PREFLIGHT:-1}"
export SLIME_AGENT_E2B_TEMPLATE_FROM_IMAGE="${SLIME_AGENT_E2B_TEMPLATE_FROM_IMAGE:-true}"
export RAY_PORT="${RAY_PORT:-6380}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export HOSTFILE="${HOSTFILE:-/dev/null}"
export MIN_GPU_FREE_MIB="${MIN_GPU_FREE_MIB:-60000}"

export SLIME_AGENT_NODE_TARBALL="${SLIME_AGENT_NODE_TARBALL:-${RESOURCE_ROOT}/runtime/node-v22.23.2-linux-x64.tar.xz}"
export SLIME_AGENT_CC_TARBALL="${SLIME_AGENT_CC_TARBALL:-${RESOURCE_ROOT}/runtime/anthropic-ai-claude-code-local-linux-x64-2.1.278.tgz}"
export MASTER_ADDR="${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}"
export ADAPTER_PUBLIC_HOST="${ADAPTER_PUBLIC_HOST:-${MASTER_ADDR}}"
export MLP_SOCKET_IFNAME="${MLP_SOCKET_IFNAME:-$(ip route get "${E2B_HOST}" | awk '/ dev / {for (i = 1; i <= NF; i++) if ($i == "dev") {print $(i + 1); exit}}')}"
export no_proxy="${no_proxy:-127.0.0.1,localhost},${MASTER_ADDR},${E2B_HOST}"
export NO_PROXY="${no_proxy}"

exec bash "${SCRIPT_DIR}/run_qwen36_35b_a3b_swe_8nodes.sh" "$@"
