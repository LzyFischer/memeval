#!/usr/bin/env bash
# simplemem on LoCoMo with Qwen3-8B and Gemma-3-4B-it.
# Examples:
#   bash scripts/run_simplemem.sh
#   SPLIT_FILE=splits/conv_t3_seed0.json SPLIT=test bash scripts/run_simplemem.sh
#   START_VLLM=0 STOP_VLLM=0 MODELS=Qwen/Qwen3-8B bash scripts/run_simplemem.sh      # reuse a running server
#   METHOD_OPTS="key=value ..." bash scripts/run_simplemem.sh --rebuild
METHOD=simplemem exec bash "$(dirname "$0")/_run_method.sh" "$@"
