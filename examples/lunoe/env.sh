# Source from the repository root with the Slime conda environment active.
export PYTHONPATH="$PWD:${MEGATRON_ROOT:-$PWD/local/src/Megatron-LM}:$PWD/local/src/sglang/python:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export LD_LIBRARY_PATH="${CONDA_PREFIX:-$(dirname "$(dirname "$(command -v python)")")}/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
source scripts/local-flash-attn.sh
