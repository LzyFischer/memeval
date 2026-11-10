#!/usr/bin/env bash
# locomo on LoCoMo with Qwen3-8B and Gemma-3-4B-it.
# Examples:
#   bash scripts/run_locomo.sh
#   SPLIT_FILE=splits/conv_t3_seed0.json SPLIT=test bash scripts/run_locomo.sh
#   START_VLLM=0 STOP_VLLM=0 MODELS=Qwen/Qwen3-8B bash scripts/run_locomo.sh      # reuse a running server
#   METHOD_OPTS="key=value ..." bash scripts/run_locomo.sh --rebuild
METHOD=locomo exec bash "$(dirname "$0")/_run_method.sh" "$@"
