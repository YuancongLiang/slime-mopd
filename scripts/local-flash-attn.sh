#!/usr/bin/env bash
# Optional local FA2 build for Ampere. Set SLIME_FA2_DIR="" to use the base environment.
SLIME_FA2_TRAIN_ARGS=()
SLIME_FA2_DIR=${SLIME_FA2_DIR-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/local/flash-attn2"}
if [[ -n "$SLIME_FA2_DIR" && -f "$SLIME_FA2_DIR/flash_attn/__init__.py" ]]; then
  if [[ ":${PYTHONPATH:-}:" != *":$SLIME_FA2_DIR:"* ]]; then
    export PYTHONPATH="$SLIME_FA2_DIR${PYTHONPATH:+:$PYTHONPATH}"
  fi
  export NVTE_FLASH_ATTN_V4=${NVTE_FLASH_ATTN_V4:-0}
  # An already running Ray cluster will not inherit the launching shell.
  SLIME_FA2_TRAIN_ARGS=(--train-env-vars "$(python3 -c '
import json, os
print(json.dumps({key: os.environ[key] for key in ("PYTHONPATH", "NVTE_FLASH_ATTN_V4")}))
')")
fi
