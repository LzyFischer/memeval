#!/usr/bin/env bash
# Generic driver: loop over MODELS, (optionally) start vLLM, run one method, (optionally) stop vLLM.
# Usage: METHOD=mem0 bash scripts/_run_method.sh [extra run.py args...]
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/_vllm.sh

: "${METHOD:?set METHOD}"
: "${MODELS:=Qwen/Qwen3-8B google/gemma-3-4b-it}"
: "${DATA:=data/locomo10.json}"
: "${SPLIT_FILE:=}"              # e.g. splits/conv_t3_seed0.json ; empty = all conversations
: "${SPLIT:=test}"
: "${CATEGORIES:=1,2,3,4}"
: "${JUDGE:=tinker}"             # tinker (configs/judge.json, DeepSeek on Tinker) | self | none
: "${JUDGE_CONFIG:=configs/judge.json}"
: "${WORKERS:=10}"
: "${QA_WORKERS:=8}"
: "${LOG_INTERVAL:=30}"         # seconds between progress lines
: "${METHOD_OPTS:=}"             # e.g. "top_k=10 compress=false"

split_args=()
[[ -n "$SPLIT_FILE" ]] && split_args=(--split_file "$SPLIT_FILE" --split "$SPLIT")
opt_args=()
[[ -n "$METHOD_OPTS" ]] && opt_args=(--opt $METHOD_OPTS)

if [[ "$JUDGE" == "tinker" ]]; then  # fail before spending GPU time if the judge key is missing
  python -c "from common import load_judge_config as f; c=f('$JUDGE_CONFIG'); print('[judge]', c['model'], '@', c['base_url'])" || exit 1
fi

trap 'stop_vllm; exit 130' INT TERM
for MODEL in $MODELS; do
  echo "================ ${METHOD} | ${MODEL} ================"
  start_vllm "$MODEL" || { echo "[skip] vLLM failed for $MODEL"; stop_vllm force; continue; }
  CUDA_VISIBLE_DEVICES=$GPU python -u run.py --method "$METHOD" --model "$MODEL" --base_url "$BASE_URL" \
      --data "$DATA" "${split_args[@]}" --categories "$CATEGORIES" \
      --judge "$JUDGE" --judge_config "$JUDGE_CONFIG" \
      --workers "$WORKERS" --qa_workers "$QA_WORKERS" --log_interval "$LOG_INTERVAL" "${opt_args[@]}" "$@" \
      2>&1 | tee "${LOG_DIR}/${METHOD}_${MODEL##*/}.log"
  stop_vllm
done
