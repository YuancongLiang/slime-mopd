#!/usr/bin/env bash
# Megatron folds EP into attention DP/TP. TP and (EP * ETP) must each
# divide the world size, but they do not form independent mesh axes.
opd_parallel_args() {
  local tp=$1 ep=$2 etp=$3 world=$4
  local size
  for size in "$tp" "$ep" "$etp" "$world"; do
    if [[ ! "$size" =~ ^[1-9][0-9]*$ ]]; then
      echo "Expected positive integers for TP, EP, ETP, and GPU count." >&2
      return 2
    fi
  done
  if (( world % tp || world % (ep * etp) )); then
    echo "GPU count $world must be divisible by TP=$tp and EP*ETP=$((ep * etp))." >&2
    return 2
  fi
  OPD_PARALLEL_ARGS=(--tensor-model-parallel-size "$tp" --expert-model-parallel-size "$ep"
                     --expert-tensor-parallel-size "$etp" --pipeline-model-parallel-size 1 --context-parallel-size 1)
  if (( tp > 1 && ep > 1 )); then
    OPD_PARALLEL_ARGS+=(--sequence-parallel)
  fi
  case "${MOPD_DISPATCHER:-preset}" in
    preset) ;;
    alltoall) OPD_PARALLEL_ARGS+=(--moe-token-dispatcher-type alltoall) ;;
    deepep)
      if (( ep == 1 )); then
        echo "MOPD_DISPATCHER=deepep requires EP > 1." >&2
        return 2
      fi
      OPD_PARALLEL_ARGS+=(--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep)
      ;;
    *) echo "MOPD_DISPATCHER must be preset, alltoall or deepep." >&2; return 2 ;;
  esac
}

# Recomputing a full block repeats dispatch and combine for every MoE layer.
# Recomputing only the expert activations retains more intermediate tensors.
opd_recompute_args() {
  case "${MOPD_RECOMPUTE:-full}" in
    full) OPD_RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1) ;;
    selective) OPD_RECOMPUTE_ARGS=(--recompute-granularity selective --recompute-modules moe_act) ;;
    none) OPD_RECOMPUTE_ARGS=() ;;
    *) echo "MOPD_RECOMPUTE must be full, selective or none." >&2; return 2 ;;
  esac
}
