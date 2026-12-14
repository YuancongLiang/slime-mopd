#!/usr/bin/env bash
# End-to-end SWE coding-agent RL on 8 nodes. See README.md for the dataset
# schema, env vars, and fan-out semantics. Run from a long-lived shell / tmux
# session on the Ray head node (a short-lived nohup launcher gets its Ray child
# processes cleaned up with it).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MEGATRON_ROOT="${MEGATRON_ROOT:-${SLIME_DIR}/local/src/Megatron-LM}"
export MEGATRON_ROOT
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"

# torch_memory_saver is preloaded into colocated workers and links against the
# conda CUDA runtime. Keep that runtime visible to every subprocess it spawns.
if [[ -n "${CONDA_PREFIX:-}" && ( -e "${CONDA_PREFIX}/lib/libcudart.so.12" || -e "${CONDA_PREFIX}/lib/libcudart.so.13" ) ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
if [[ -z "${TRITON_LIBCUDA_PATH:-}" ]]; then
  LIBCUDA_SO="$(/sbin/ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1/ && !path {path=$NF} END {print path}')"
  if [[ -n "${LIBCUDA_SO}" ]]; then
    export TRITON_LIBCUDA_PATH="$(dirname "${LIBCUDA_SO}")"
  fi
fi
export CUDA_HOME="${CUDA_HOME:-${CONDA_PREFIX:-/usr/local/cuda}}"
export CUDA_DRIVER_LIB_DIR="${CUDA_DRIVER_LIB_DIR:-${TRITON_LIBCUDA_PATH:-/usr/lib/x86_64-linux-gnu}}"
export LIBRARY_PATH="${CUDA_DRIVER_LIB_DIR}${CONDA_PREFIX:+:${CONDA_PREFIX}/lib}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export PYTHONPATH="${SLIME_DIR}:${MEGATRON_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
source "${SLIME_DIR}/scripts/local-flash-attn.sh"
# TE recursively searches CUDA_HOME for each library. On an NFS Conda prefix
# that walks all site-packages; point it directly to the installed CUDA libs.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  PYTHON_SITE="$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  for LIB_SPEC in CUDNN:cudnn NVRTC:cuda_nvrtc CURAND:curand; do
    LIB_ENV="${LIB_SPEC%%:*}_HOME"
    LIB_DIR="${PYTHON_SITE}/nvidia/${LIB_SPEC#*:}/lib"
    if [[ -z "${!LIB_ENV:-}" && -d "${LIB_DIR}" ]]; then
      export "${LIB_ENV}=${LIB_DIR}"
    fi
  done
fi

# ============ model parallelism ============
export TP_SIZE="${TP_SIZE:-2}"
export PP_SIZE="${PP_SIZE:-1}"
export CP_SIZE="${CP_SIZE:-8}"
export EP_SIZE="${EP_SIZE:-8}"
export ETP_SIZE="${ETP_SIZE:-1}"

# ============ rollout engine ============
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-8}"
ROLLOUT_DP_SIZE="${ROLLOUT_DP_SIZE:-8}"
ROLLOUT_EP_SIZE="${ROLLOUT_EP_SIZE:-8}"
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-64}"
ROLLOUT_MEM_UTILIZATION="${ROLLOUT_MEM_UTILIZATION:-0.75}"
SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-flashinfer}"

# ============ model architecture ============
MODEL_PRESET="${MODEL_PRESET:-${SLIME_DIR}/scripts/models/qwen3.5-35B-A3B.sh}"
source "${MODEL_PRESET}"

# ============ context length ============
MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-96000}"
MAX_GEN_LEN="${MAX_GEN_LEN:-32768}"
NUM_ROLLOUT="${NUM_ROLLOUT:-100}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}"

# ============ paths — override before launching ============
HF_CHECKPOINT="${HF_CHECKPOINT:-/path/to/Qwen3.6-35B-A3B}"
REF_MODEL_PATH="${REF_MODEL_PATH:-/path/to/Qwen3.6-35B-A3B_torch_dist}"
PROMPT_DATA="${PROMPT_DATA:-/path/to/swe_train.jsonl}"

EXP_TAG="${EXP_TAG:-agent_only}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="${RUN_ROOT:-${SLIME_DIR}/runs/${EXP_TAG}_${STAMP}}"

# ============ logging ============
LOG_DIR="${RUN_ROOT}"
mkdir -p "${LOG_DIR}/rollout_dumps"
LOG_FILE="${LOG_DIR}/run.log"
echo "======================================================================"
echo "Training log: ${LOG_FILE}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "======================================================================"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_MODEL_PATH}"
)
if [[ -n "${LOAD_PATH:-}" ]]; then
  CKPT_ARGS+=(--load "${LOAD_PATH}")
fi
if [[ -n "${SAVE_INTERVAL:-}" ]]; then
  SAVE_PATH="${SAVE_PATH:-${RUN_ROOT}/checkpoints}"
  CKPT_ARGS+=(--save "${SAVE_PATH}" --save-interval "${SAVE_INTERVAL}")
fi

WANDB_ARGS=()
if [[ "${ENABLE_WANDB:-0}" == "1" ]]; then
  WANDB_MODE="${WANDB_MODE:-online}"
  if [[ "${WANDB_MODE}" == "online" && -z "${WANDB_API_KEY:-}" ]]; then
    echo "WANDB_API_KEY is required when ENABLE_WANDB=1 and WANDB_MODE=online" >&2
    exit 2
  fi
  WANDB_PROJECT="${WANDB_PROJECT:-slime-coding-agent-rl}"
  WANDB_GROUP="${WANDB_GROUP:-${EXP_TAG}}"
  WANDB_DIR="${WANDB_DIR:-${RUN_ROOT}/wandb}"
  mkdir -p "${WANDB_DIR}"
  WANDB_ARGS=(
    --use-wandb
    --wandb-mode "${WANDB_MODE}"
    --wandb-project "${WANDB_PROJECT}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-dir "${WANDB_DIR}"
    --disable-wandb-random-suffix
  )
  if [[ -n "${WANDB_ENTITY:-}" ]]; then
    WANDB_ARGS+=(--wandb-team "${WANDB_ENTITY}")
  fi
  if [[ -n "${WANDB_HOST:-}" ]]; then
    WANDB_ARGS+=(--wandb-host "${WANDB_HOST}")
  fi
fi

ROLLOUT_ARGS=(
   --custom-generate-function-path examples.coding_agent_rl.generate.generate
   --custom-reward-post-process-path examples.coding_agent_rl.rewards.post_process_rewards
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
   --label-key label
   --metadata-key metadata
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --rollout-max-context-len ${MAX_CONTEXT_LEN}
   --rollout-max-response-len ${MAX_GEN_LEN}
   --rollout-temperature 1.0
   --rollout-stop-token-ids 248046 248044
   --num-steps-per-rollout 1
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --micro-batch-size 1
   --save-debug-rollout-data "${RUN_ROOT}/rollout_dumps/rollout_{rollout_id}.pt"
)

PERF_ARGS=(
   --tensor-model-parallel-size ${TP_SIZE}
   --pipeline-model-parallel-size ${PP_SIZE}
   --context-parallel-size ${CP_SIZE}
   --expert-model-parallel-size ${EP_SIZE}
   --expert-tensor-parallel-size ${ETP_SIZE}
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   # max-tokens-per-gpu is one CP rank's slice of MAX_CONTEXT_LEN; log-probs are
   # chunked along T to avoid OOM on long single trajectories.
   --max-tokens-per-gpu $((MAX_CONTEXT_LEN / CP_SIZE))
   --log-probs-chunk-size 1024
   --use-dynamic-batch-size
)
if (( TP_SIZE > 1 )); then
  PERF_ARGS+=(--sequence-parallel)
fi

ALGO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)
if [[ "${OPTIMIZER_CPU_OFFLOAD:-1}" == 1 ]]; then
  OPTIMIZER_ARGS+=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
fi

SGLANG_ARGS=(
   --rollout-num-gpus "${ROLLOUT_NUM_GPUS}"
   --rollout-num-gpus-per-engine ${ROLLOUT_TP_SIZE}
   --sglang-mem-fraction-static ${ROLLOUT_MEM_UTILIZATION}
   --sglang-dp-size ${ROLLOUT_DP_SIZE}
   --sglang-ep-size ${ROLLOUT_EP_SIZE}
   --sglang-attention-backend "${SGLANG_ATTENTION_BACKEND}"
   --sglang-context-length "${MAX_CONTEXT_LEN}"
   --sglang-tool-call-parser qwen3_coder
   --sglang-reasoning-parser qwen3
)
# Qwen3.5 dense MLPs use the normal TP-sharded projections. The MoE-only
# fully-DP dense-layer mode scatters tokens without changing those projections,
# silently producing incorrect outputs when TP > 1.
if [[ " ${MODEL_ARGS[*]} " == *" --num-experts "* ]]; then
  SGLANG_ARGS+=(--sglang-moe-dense-tp-size "${SGLANG_MOE_DENSE_TP_SIZE:-1}")
fi
if [[ "${SGLANG_DISABLE_CUDA_GRAPH:-0}" == "1" ]]; then
  SGLANG_ARGS+=(--sglang-disable-cuda-graph)
fi
if [[ "${SGLANG_DISABLE_PIECEWISE_CUDA_GRAPH:-0}" == "1" ]]; then
  SGLANG_ARGS+=(--sglang-disable-piecewise-cuda-graph)
fi
if (( ROLLOUT_DP_SIZE > 1 )); then
  SGLANG_ARGS+=(--sglang-enable-dp-attention --sglang-enable-dp-lm-head)
fi

MOE_TOKEN_DISPATCHER_TYPE="${MOE_TOKEN_DISPATCHER_TYPE:-flex}"
MOE_ENABLE_DEEPEP="${MOE_ENABLE_DEEPEP:-1}"

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --moe-token-dispatcher-type "${MOE_TOKEN_DISPATCHER_TYPE}"
   --colocate
)
if [[ "${MOE_ENABLE_DEEPEP}" == "1" ]]; then
  MISC_ARGS+=(--moe-enable-deepep)
elif [[ "${MOE_ENABLE_DEEPEP}" != "0" ]]; then
  echo "MOE_ENABLE_DEEPEP must be 0 or 1" >&2
  exit 2
fi

# ============ ray cluster network ============
# Set MASTER_ADDR before the SWE block: ADAPTER_PUBLIC_HOST below falls back to it.
export MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-$(hostname -I | awk '{print $1}')}}"
export MASTER_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-29500}}"
RAY_PORT="${RAY_PORT:-6379}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
export RAY_DASHBOARD_AGENT_PORT="${RAY_DASHBOARD_AGENT_PORT:-26381}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${MLP_SOCKET_IFNAME:-eth0}}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${MLP_SOCKET_IFNAME:-eth0}}"

# ============ SWE / claude-code rollout knobs ============

export SWE_SANDBOX_PROVIDER="${SWE_SANDBOX_PROVIDER:-e2b}"
export SWE_CONDA_ENV="${SWE_CONDA_ENV-testbed}"
export SWE_AGENT="${SWE_AGENT:-claude_code}"
export SWE_TRAIN_PROTOCOL="${SWE_TRAIN_PROTOCOL:-scaleswe}"
export E2B_API_KEY="${E2B_API_KEY:-e2b_0000000000000000000000000000000000000000}"
# Metadata key your gateway routes images by; `image` is the neutral default.
export SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY="${SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY:-image}"
export SLIME_AGENT_NODE_TARBALL="${SLIME_AGENT_NODE_TARBALL:-/path/to/node-v22.x-linux-x64.tar.xz}"
export SLIME_AGENT_CC_TARBALL="${SLIME_AGENT_CC_TARBALL:-/path/to/anthropic-ai-claude-code-local-linux-x64.tgz}"

# ADAPTER_PUBLIC_HOST must be routable from inside the sandbox (not 127.0.0.1).
export ADAPTER_PUBLIC_HOST="${ADAPTER_PUBLIC_HOST:-${MASTER_ADDR:-${MLP_WORKER_0_HOST:-127.0.0.1}}}"
export ADAPTER_BIND_HOST="${ADAPTER_BIND_HOST:-0.0.0.0}"
export ADAPTER_PORT="${ADAPTER_PORT:-18001}"

export SWE_AGENT_TIME_BUDGET_SEC="${SWE_AGENT_TIME_BUDGET_SEC:-1800}"
export SWE_EVAL_TIMEOUT_SEC="${SWE_EVAL_TIMEOUT_SEC:-600}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-16}"

# autoCompactWindow < MAX_CONTEXT_LEN so the CLI compacts before any
# segment crosses the training-side cap. `investigator` is a read-only sub-agent
# (a concrete dispatch target). WebFetch/WebSearch off (no outbound internet).
AUTO_COMPACT_WINDOW="${AUTO_COMPACT_WINDOW:-$((MAX_CONTEXT_LEN - 4096))}"
if (( AUTO_COMPACT_WINDOW <= 0 || AUTO_COMPACT_WINDOW >= MAX_CONTEXT_LEN )); then
  echo "AUTO_COMPACT_WINDOW must be positive and smaller than MAX_CONTEXT_LEN" >&2
  exit 2
fi
SETTINGS_JSON="{\"permissions\":{\"defaultMode\":\"bypassPermissions\"},\"autoCompactEnabled\":true,\"autoCompactWindow\":${AUTO_COMPACT_WINDOW}}"
AGENTS_JSON='{"investigator":{"description":"Searches the repo for relevant files before any edit","prompt":"You are an investigator sub-agent. Use Grep/Read/Glob to find every file relevant to the user task, then return a short bulleted summary. Do NOT edit anything.","tools":["Grep","Read","Glob"]}}'
export SLIME_AGENT_CC_EXTRA_ARGS="${SLIME_AGENT_CC_EXTRA_ARGS:---settings '${SETTINGS_JSON}' --disable-slash-commands --agents '${AGENTS_JSON}' --disallowedTools WebFetch WebSearch}"

# Optional: require dispatching the investigator before any edit, to maximize sub-agent fan-out.
# export SWE_CC_PROMPT="Read PROBLEM_STATEMENT.md. BEFORE editing any file, dispatch the 'investigator' sub-agent (via the Agent tool with subagent_type=investigator) to locate every file relevant to the issue. Then fix the issue and run the tests."

# ============ proxy bypass for in-cluster traffic ============
export no_proxy="${no_proxy:-127.0.0.1},${MASTER_ADDR},${ADAPTER_PUBLIC_HOST}"
export NO_PROXY="${no_proxy}"

cd "${SLIME_DIR}"

# ============ bring up ray cluster ============
HOSTFILE="${HOSTFILE:-/root/mpi_rack_hostfile}"
ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-${MLP_WORKER_NUM:-8}}"
ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"

required_paths=(
  MEGATRON_ROOT
  MODEL_PRESET
  HF_CHECKPOINT
  REF_MODEL_PATH
  PROMPT_DATA
)
case "${SWE_AGENT}" in
  mini_swe) required_paths+=(SLIME_AGENT_MINI_ROOT) ;;
  claude_code) required_paths+=(SLIME_AGENT_NODE_TARBALL SLIME_AGENT_CC_TARBALL) ;;
esac
missing_paths=0
for name in "${required_paths[@]}"; do
  value="${!name}"
  if [[ ! -e "${value}" ]]; then
    echo "Missing ${name}: ${value}" >&2
    missing_paths=1
  fi
done
if (( missing_paths )); then
  exit 2
fi

if (( TP_SIZE * PP_SIZE * CP_SIZE > ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE )); then
  echo "TP_SIZE * PP_SIZE * CP_SIZE exceeds the actor world size" >&2
  exit 2
fi
if (( (ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE) % (TP_SIZE * PP_SIZE * CP_SIZE) != 0 )); then
  echo "Actor world size must be divisible by TP_SIZE * PP_SIZE * CP_SIZE" >&2
  exit 2
fi
if (( ROLLOUT_NUM_GPUS % ROLLOUT_TP_SIZE != 0 )); then
  echo "ROLLOUT_NUM_GPUS must be divisible by ROLLOUT_TP_SIZE" >&2
  exit 2
fi
if (( ROLLOUT_TP_SIZE % ROLLOUT_DP_SIZE != 0 || ROLLOUT_TP_SIZE % ROLLOUT_EP_SIZE != 0 )); then
  echo "Each rollout engine's GPU count must be divisible by its SGLang DP and EP sizes" >&2
  exit 2
fi

TRAIN_ARGS=(
   --actor-num-nodes "${ACTOR_NUM_NODES}"
   --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}"
   "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
   "${OPTIMIZER_ARGS[@]}" "${ALGO_ARGS[@]}" "${PERF_ARGS[@]}"
   "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}" "${WANDB_ARGS[@]}" "$@"
)
# Validate the actual Slime/Megatron flags, rather than paths alone. Also keep
# the exact command (without API keys) alongside the run for reproducibility.
printf '%q ' python3 -u train.py "${TRAIN_ARGS[@]}" > "${RUN_ROOT}/command.sh"
printf '\n' >> "${RUN_ROOT}/command.sh"
if [[ "${SKIP_ARGUMENT_VALIDATION:-0}" != 1 || "${VALIDATE_ONLY:-0}" == 1 ]]; then
  python3 -c 'from slime.utils.arguments import parse_args; a = parse_args(); print("Slime argument validation passed:", {k: getattr(a, k, None) for k in ("actor_num_gpus_per_node", "tensor_model_parallel_size", "context_parallel_size", "rollout_batch_size", "n_samples_per_prompt", "global_batch_size", "qwen_gdn_backend")})' \
    "${TRAIN_ARGS[@]}" > "${RUN_ROOT}/arguments.log" 2>&1 || {
      tail -60 "${RUN_ROOT}/arguments.log" >&2
      exit 2
    }
else
  echo "Standalone argument validation skipped (SKIP_ARGUMENT_VALIDATION=1); train.py still validates arguments." > "${RUN_ROOT}/arguments.log"
fi

if [[ "${VALIDATE_ONLY:-0}" == "1" ]]; then
  echo "Configuration validation passed."
  exit 0
fi

if [[ "${E2B_PREFLIGHT:-0}" == "1" ]]; then
  if ! timeout "${E2B_PREFLIGHT_STARTUP_TIMEOUT_SEC:-180}s" python3 - <<'PY'
import asyncio
import os
from e2b import AsyncSandbox

async def main():
    await asyncio.wait_for(AsyncSandbox.list(limit=1).next_items(),
                           timeout=float(os.environ.get("E2B_PREFLIGHT_TIMEOUT_SEC", "20")))

asyncio.run(main())
PY
  then
    echo "E2B preflight failed; see the exception above. The request timeout is separate from the Python startup limit." >&2
    echo "Check E2B_API_URL/key and service health; on slow NFS, adjust E2B_PREFLIGHT_STARTUP_TIMEOUT_SEC." >&2
    exit 2
  fi
  echo "E2B preflight passed."
fi

if [[ "${AGENT_PREFLIGHT:-0}" == 1 ]]; then
  AGENT_PREFLIGHT_REPORT="${RUN_ROOT}/sandbox_preflight.json" \
    python3 -u "${AGENT_PREFLIGHT_SCRIPT:?Set AGENT_PREFLIGHT_SCRIPT}" 2>&1 | tee "${RUN_ROOT}/sandbox_preflight.log"
fi
if [[ "${AGENT_PREFLIGHT_ONLY:-0}" == 1 ]]; then
  exit 0
fi

GPU_QUERY_ARGS=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  GPU_QUERY_ARGS+=(--id="${CUDA_VISIBLE_DEVICES}")
fi
GPU_COUNT="$(nvidia-smi "${GPU_QUERY_ARGS[@]}" --query-gpu=index --format=csv,noheader | wc -l)"
if (( GPU_COUNT < ACTOR_NUM_GPUS_PER_NODE )); then
  echo "Need ${ACTOR_NUM_GPUS_PER_NODE} visible GPUs, found ${GPU_COUNT}." >&2
  exit 2
fi
MIN_GPU_FREE_MIB="${MIN_GPU_FREE_MIB:-0}"
if (( MIN_GPU_FREE_MIB > 0 )); then
  GPU_MIN_FREE_MIB="$(nvidia-smi "${GPU_QUERY_ARGS[@]}" --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | head -n1)"
  if (( GPU_MIN_FREE_MIB < MIN_GPU_FREE_MIB )); then
    echo "Insufficient free GPU memory: minimum is ${GPU_MIN_FREE_MIB} MiB; require ${MIN_GPU_FREE_MIB} MiB." >&2
    echo "Stop other GPU workloads or override MIN_GPU_FREE_MIB after checking capacity." >&2
    exit 2
  fi
fi

RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/slime_coding_agent_${RAY_PORT}}"
RAY_HEAD_ACTION=start
if (( ACTOR_NUM_NODES == 1 )); then
  RAY_HEAD_ACTION="$(python3 -m examples.coding_agent_rl.ray_head \
    --host "${MASTER_ADDR}" --port "${RAY_PORT}" --dashboard-port "${RAY_DASHBOARD_PORT}" \
    --temp-dir "${RAY_TEMP_DIR}" --num-gpus "${ACTOR_NUM_GPUS_PER_NODE}")"
fi
if [[ "${RAY_HEAD_ACTION}" == start ]]; then
  RAY_EXTRA_ARGS=()
  if [[ -n "${RAY_OBJECT_STORE_MEMORY:-}" ]]; then
    RAY_EXTRA_ARGS+=(--object-store-memory "${RAY_OBJECT_STORE_MEMORY}")
  fi
  ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${ACTOR_NUM_GPUS_PER_NODE}" \
     --num-cpus "${RAY_NUM_CPUS:-$((ACTOR_NUM_GPUS_PER_NODE * 2))}" \
     --port "${RAY_PORT}" --disable-usage-stats --dashboard-host=127.0.0.1 \
     --dashboard-port="${RAY_DASHBOARD_PORT}" --temp-dir "${RAY_TEMP_DIR}" \
     --ray-client-server-port="${RAY_CLIENT_SERVER_PORT:-26380}" \
     --dashboard-agent-listen-port="${RAY_DASHBOARD_AGENT_PORT}" \
     --runtime-env-agent-port="${RAY_RUNTIME_ENV_AGENT_PORT:-26382}" \
     --system-config='{"worker_register_timeout_seconds":300}' "${RAY_EXTRA_ARGS[@]}"
fi
export RAY_ADDRESS="${MASTER_ADDR}:${RAY_PORT}"

if [[ -f "${HOSTFILE}" ]]; then
  for WORKER_IP in $(awk '{print $1}' "${HOSTFILE}"); do
    [[ -z "${WORKER_IP}" ]] && continue
    [[ "${WORKER_IP}" == "${MASTER_ADDR}" ]] && continue
    echo "Starting Ray worker on ${WORKER_IP}"
    ssh -o StrictHostKeyChecking=no "root@${WORKER_IP}" \
      "ray start --address=${MASTER_ADDR}:${RAY_PORT} --num-gpus ${ACTOR_NUM_GPUS_PER_NODE} \
         --node-ip-address ${WORKER_IP} --disable-usage-stats" &
  done
  wait
fi

echo "Waiting for Ray cluster to stabilize..."
sleep "${RAY_STARTUP_WAIT_SEC:-30}"
ray status --address "${RAY_ADDRESS}"
python3 -u - <<'PY'
import os, time, urllib.request, urllib.error
url = f"http://{os.environ['MASTER_ADDR']}:{os.environ['RAY_DASHBOARD_AGENT_PORT']}/api/job_agent/jobs/__slime_ready__/logs"
deadline = time.monotonic() + float(os.environ.get("RAY_AGENT_READY_TIMEOUT_SEC", "600"))
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
while time.monotonic() < deadline:
    try:
        opener.open(url, timeout=3).close()
        break
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and b"Job __slime_ready__ does not exist" in exc.read():
            break  # A missing job confirms that the job-agent route is serving.
    except (urllib.error.URLError, TimeoutError):
        pass
    time.sleep(2)
else:
    raise SystemExit(f"Ray job agent did not become ready at {url}; inspect dashboard_agent.log")
print("Ray job agent ready.", flush=True)
PY

# ============ runtime env propagated to ray workers ============
export SLIME_DIR
RUNTIME_ENV_JSON=$(python3 - <<PY
import json, os
keys = (
    "no_proxy", "NO_PROXY",
    "SWE_AGENT",
    "E2B_API_KEY", "E2B_API_URL", "E2B_SANDBOX_URL", "E2B_DOMAIN", "E2B_DEBUG",
    "SLIME_AGENT_E2B_TEMPLATE_FROM_IMAGE",
    "ADAPTER_PUBLIC_HOST",
    "SLIME_AGENT_NODE_TARBALL", "SLIME_AGENT_CC_TARBALL",
    "SWE_AGENT_TIME_BUDGET_SEC", "SWE_EVAL_TIMEOUT_SEC", "SWE_BOOT_CONCURRENCY",
    "ADAPTER_BIND_HOST", "ADAPTER_PORT",
    "SLIME_AGENT_CC_EXTRA_ARGS",
    "SLIME_AGENT_CC_EXTRA_ENVS",
    "SWE_CC_PROMPT",
    "SWE_TRAIN_PROTOCOL",
    "SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY",
    "MEGATRON_ROOT", "NVTE_FLASH_ATTN_V4",
    "LD_LIBRARY_PATH", "TRITON_LIBCUDA_PATH", "LIBRARY_PATH", "CUDA_HOME", "CUDA_DRIVER_LIB_DIR",
    "PATH", "CONDA_PREFIX", "RAY_ADDRESS", "CUDNN_HOME", "NVRTC_HOME", "CURAND_HOME",
    "WANDB_API_KEY", "WANDB_BASE_URL",
)
env = {k: v for k, v in os.environ.items() if k in keys or k.startswith(("SWE_", "SLIME_AGENT_", "WANDB_"))}
env["MASTER_ADDR"] = os.environ["MASTER_ADDR"]
env["MASTER_PORT"] = os.environ.get("MASTER_PORT", "")
env["GLOO_SOCKET_IFNAME"] = os.environ["GLOO_SOCKET_IFNAME"]
env["TP_SOCKET_IFNAME"] = os.environ["GLOO_SOCKET_IFNAME"]
env["NCCL_SOCKET_IFNAME"] = os.environ["NCCL_SOCKET_IFNAME"]
env["PYTHONPATH"] = os.environ["PYTHONPATH"]
env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
env["NCCL_NVLS_ENABLE"] = "0"
print(json.dumps({"env_vars": env}))
PY
)

# Ray's WebSocket log tail can stall while the job itself keeps running.
# Follow HTTP logs and preserve the actual training job's exit status.
printf '%s\n' "${RUNTIME_ENV_JSON}" | \
   python3 -u "${SCRIPT_DIR}/submit_ray_job.py" \
   --address "http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
   --job-id-file "${RUN_ROOT}/ray_job_id" \
   -- python3 -u train.py "${TRAIN_ARGS[@]}" \
   2>&1 | tee "${LOG_FILE}"

echo "RUN_ROOT=${RUN_ROOT}"
