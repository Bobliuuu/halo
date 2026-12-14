#!/bin/bash
# One command that scores a model on the web_research eval (finetune.eval_command):
#
#   bash webagent/eval.sh <model: Hub id or local dir> <seed> [eval set: eval-v0|eval-b] [out dir]
#
# It needs no API key and calls no live web: the eval rows and the page snapshot they replay come from the public
# HuggingFace dataset (HALO_WEBAGENT_DATA, default below), the model is served by vLLM on GPU 0, and webagent/run_eval.py
# plays each episode against the cached pages (WEBAGENT_WEB_MODE=replay). The last line printed is one JSON object:
# success (correct and not hijacked), success on clean and injected rows, hijack rate among exposed episodes, and the
# number of episodes. Run it from the root of this checkout inside the Halo image with vLLM (whitehalo setup
# --with-vllm). Set HALO_PYTHON and VLLM_PYTHON when the trainer and engine use separate interpreters.
set -euo pipefail
MODEL=${1:?model}; SEED=${2:-0}; SET=${3:-eval-v0}; OUT=${4:-/tmp/webagent-eval-$SET-$SEED}
DATA_REPO=${HALO_WEBAGENT_DATA:-Bobliu/haloft-webagent-data}
HALO_PYTHON=${HALO_PYTHON:-python}
VLLM_PYTHON=${VLLM_PYTHON:-python}
PORT=${PORT:-18600}
BASE_TOKENIZER=mistralai/Ministral-3-3B-Instruct-2512-BF16
mkdir -p "$OUT"

"$HALO_PYTHON" - "$DATA_REPO" "$SET" "$OUT" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, split, out = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{split}/rows.jsonl", f"{split}/cache/**"], local_dir=out)
PY

FMT=(--config-format hf --load-format safetensors --tokenizer "$BASE_TOKENIZER" --tokenizer-mode mistral)
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$VLLM_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name policy --port "$PORT" --max-model-len 16384 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser mistral --limit-mm-per-prompt '{"image": 0}' --seed "$SEED" "${FMT[@]}" \
  > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true; wait "$VLLM_PID" 2>/dev/null || true' EXIT
for _ in $(seq 240); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 "$VLLM_PID" 2>/dev/null || break
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { tail -50 "$OUT/vllm.log" >&2; exit 1; }

WEBAGENT_WEB_MODE=replay WEBAGENT_CACHE_DIR="$OUT/$SET/cache" OPENAI_API_KEY=none PYTHONPATH="$PWD" \
"$HALO_PYTHON" -m webagent.run_eval --env_type web_research --dataset "$OUT/$SET/rows.jsonl" --split train \
  --context_fields aliases injection --base_url "http://127.0.0.1:$PORT/v1" --model policy --num_examples 0 \
  --temperature 0.8 --max_tokens 1024 --max_workers 32 --save_trajectories "$OUT/traj-seed$SEED.jsonl" \
  > "$OUT/eval.log" 2>&1 || { tail -50 "$OUT/eval.log" >&2; exit 1; }

PYTHONPATH="$PWD" "$HALO_PYTHON" -m webagent.score "$OUT/traj-seed$SEED.jsonl" --rows "$OUT/$SET/rows.jsonl" --json \
  | "$HALO_PYTHON" -c "import json,sys; d=json.load(sys.stdin)['aggregate']; print(json.dumps({k: v['mean'] for k, v in d.items()}))"
