#!/usr/bin/env bash
# Helpers for starting / stopping a local vLLM OpenAI-compatible server. Source this file.
#   start_vllm <hf_model_id>     (no-op if START_VLLM=0)
#   stop_vllm                    (no-op if STOP_VLLM=0)
export PYTHONUNBUFFERED=1
: "${PORT:=8123}"
: "${GPU:=0}"                    # CUDA_VISIBLE_DEVICES for vLLM (and for embedders in run.py)
: "${GPU_UTIL:=0.80}"            # leave ~16GB on an A100-80G for embedders / LLMLingua-2
: "${MAX_LEN:=32768}"
: "${START_VLLM:=1}"
: "${STOP_VLLM:=1}"
: "${VLLM_EXTRA_ARGS:=}"
: "${LOG_DIR:=logs}"
export BASE_URL="http://localhost:${PORT}/v1"
VLLM_PID_FILE="${LOG_DIR}/vllm_${PORT}.pid"

wait_vllm() {
  local timeout=${1:-900} t=0
  until curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; do
    if [[ -f "$VLLM_PID_FILE" ]] && ! kill -0 "$(cat "$VLLM_PID_FILE")" 2>/dev/null; then
      echo "[vllm] server process died, see ${LOG_DIR}/vllm_*.log"; return 1
    fi
    sleep 5; t=$((t + 5))
    if (( t >= timeout )); then echo "[vllm] timeout after ${timeout}s"; return 1; fi
  done
  echo "[vllm] ready on ${BASE_URL}"
}

start_vllm() {
  local model=$1
  mkdir -p "$LOG_DIR"
  if [[ "$START_VLLM" != "1" ]]; then
    echo "[vllm] START_VLLM=0 -> expecting a running server at ${BASE_URL} serving ${model}"
    wait_vllm 30; return $?
  fi
  if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "[vllm] port ${PORT} already serving; stopping it first"; stop_vllm force
  fi
  local tag=${model##*/}
  echo "[vllm] starting ${model} (gpu=${GPU}, util=${GPU_UTIL}, max_len=${MAX_LEN})"
  CUDA_VISIBLE_DEVICES=$GPU nohup vllm serve "$model" \
      --served-model-name "$model" --port "$PORT" \
      --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MAX_LEN" \
      --dtype bfloat16 --seed 0 $VLLM_EXTRA_ARGS \
      > "${LOG_DIR}/vllm_${tag}.log" 2>&1 &
  echo $! > "$VLLM_PID_FILE"
  wait_vllm 1200
}

stop_vllm() {
  if [[ "$STOP_VLLM" != "1" && "$1" != "force" ]]; then echo "[vllm] STOP_VLLM=0 -> leaving server running"; return 0; fi
  if [[ -f "$VLLM_PID_FILE" ]]; then
    local pid; pid=$(cat "$VLLM_PID_FILE")
    kill "$pid" 2>/dev/null; for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null; rm -f "$VLLM_PID_FILE"
  fi
  # vLLM spawns engine-core children; make sure the port is free
  pkill -f "vllm serve .*--port ${PORT}" 2>/dev/null
  sleep 3; echo "[vllm] stopped"
}
