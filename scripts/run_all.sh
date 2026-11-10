#!/usr/bin/env bash
# Start vLLM once per model and run every method on it (cheaper than one launch per method).
#   METHODS="locomo mem0" SPLIT_FILE=splits/conv_t3_seed0.json bash scripts/run_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
: "${MODELS:=Qwen/Qwen3-8B google/gemma-3-4b-it}"
: "${METHODS:=mem0 amem lightmem simplemem}"
source scripts/_vllm.sh
OUTER_STOP=$STOP_VLLM
for MODEL in $MODELS; do
  start_vllm "$MODEL" || { stop_vllm force; continue; }
  for M in $METHODS; do
    METHOD=$M MODELS=$MODEL START_VLLM=0 STOP_VLLM=0 bash scripts/_run_method.sh "$@"
  done
  STOP_VLLM=$OUTER_STOP stop_vllm
done
