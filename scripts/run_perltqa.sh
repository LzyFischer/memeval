#!/usr/bin/env bash
# All memeval baselines on the PerLTQA test characters (one vLLM launch per model).
#   python perltqa_to_locomo.py --perltqa_dir PerLTQA/Dataset/en_v2 --out data/perltqa_en_v2.json   # once
#   bash scripts/run_perltqa.sh
#   METHODS="simplemem mem0" MODELS=Qwen/Qwen3-8B bash scripts/run_perltqa.sh
#   CATEGORIES=13,14 bash scripts/run_perltqa.sh           # only Event + Dialogue questions
# Any extra args go to run.py (e.g. --limit_convs 1 for a smoke run).
set -uo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-data/perltqa_en_v2.json}
export SPLIT_FILE=${SPLIT_FILE:-splits/perltqa_en_v2_split.json}
export SPLIT=${SPLIT:-test}
export CATEGORIES=${CATEGORIES:-11,12,13,14}   # 11 Profile, 12 Social, 13 Event, 14 Dialogue
export LOG_DIR=${LOG_DIR:-logs/perltqa}        # keep LoCoMo logs intact
mkdir -p "$LOG_DIR"
[[ -f "$DATA" ]] || { echo "missing $DATA: run perltqa_to_locomo.py first" >&2; exit 1; }
[[ -f "$SPLIT_FILE" ]] || { echo "missing $SPLIT_FILE: run perltqa_to_locomo.py first" >&2; exit 1; }
exec bash scripts/run_all.sh "$@"
