#!/usr/bin/env bash
# mem0 on LoCoMo with Qwen3-8B and Gemma-3-4B-it.
# Examples:
#   bash scripts/run_mem0.sh
#   SPLIT_FILE=splits/conv_t3_seed0.json SPLIT=test bash scripts/run_mem0.sh
#   START_VLLM=0 STOP_VLLM=0 MODELS=Qwen/Qwen3-8B bash scripts/run_mem0.sh      # reuse a running server
#   METHOD_OPTS="key=value ..." bash scripts/run_mem0.sh --rebuild
METHOD=mem0 exec bash "$(dirname "$0")/_run_method.sh" "$@"
