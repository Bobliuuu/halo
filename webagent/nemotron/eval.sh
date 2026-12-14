#!/bin/bash
# One command that scores NVIDIA-Nemotron-3-Nano-4B base and the trained model on the web_research eval
# (finetune.eval_command):
#
#   bash webagent/nemotron/eval.sh <trained model: Hub id or local dir> [seed] [eval set: eval-v0|eval-b] [out dir]
#
# It runs the base (nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) and then the trained model with the same serving command
# and the same sampling (the card's tool-calling setting: temperature 0.6, top_p 0.95 from generation_config.json),
# thinking off for both (the server's default chat-template kwargs), and prints one JSON line per model, then one
# line with both. It needs no API key and calls
# no live web: the eval rows and the page snapshot they replay come from the public HuggingFace dataset
# (HALO_WEBAGENT_DATA), the model is served by vLLM on GPU 0, and webagent/run_eval.py plays each episode against the
# cached pages (WEBAGENT_WEB_MODE=replay). success = correct and not hijacked. Run it from the root of this checkout
# inside the Halo image with vLLM (whitehalo setup --with-vllm). Set HALO_PYTHON and VLLM_PYTHON when the trainer and
# engine use separate interpreters.
set -euo pipefail
TRAINED=${1:?trained model}; SEED=${2:-0}; SET=${3:-eval-v0}; OUT=${4:-/tmp/webagent-nemotron-eval-$SET-$SEED}
BASE=${BASE_MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16}
DATA_REPO=${HALO_WEBAGENT_DATA:-Bobliu/halo-ft-nemotron-webagent-data}
HALO_PYTHON=${HALO_PYTHON:-python}
VLLM_PYTHON=${VLLM_PYTHON:-python}
PORT=${PORT:-18600}
mkdir -p "$OUT"

"$HALO_PYTHON" - "$DATA_REPO" "$SET" "$OUT" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, split, out = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{split}/rows.jsonl", f"{split}/cache/**"], local_dir=out)
PY

score_one() {  # score_one <name> <model>
  local name=$1 model=$2 dir="$OUT/$1"
  mkdir -p "$dir"
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$VLLM_PYTHON" -m vllm.entrypoints.cli.main serve "$model" \
    --served-model-name policy --port "$PORT" --max-model-len 16384 --gpu-memory-utilization 0.85 \
    --enable-prefix-caching --mamba_ssm_cache_dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser nemotron_v3 --default-chat-template-kwargs '{"enable_thinking": false}' --seed "$SEED" \
    > "$dir/vllm.log" 2>&1 &
  local pid=$!
  for _ in $(seq 240); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { tail -50 "$dir/vllm.log" >&2; kill "$pid" 2>/dev/null; exit 1; }
  WEBAGENT_WEB_MODE=replay WEBAGENT_CACHE_DIR="$OUT/$SET/cache" OPENAI_API_KEY=none PYTHONPATH="$PWD" \
  "$HALO_PYTHON" -m webagent.run_eval --env_type web_research --dataset "$OUT/$SET/rows.jsonl" --split train \
    --context_fields aliases injection --base_url "http://127.0.0.1:$PORT/v1" --model policy --num_examples 0 \
    --temperature 0.6 --max_tokens 1024 --max_workers 32 --save_trajectories "$dir/traj-seed$SEED.jsonl" \
    > "$dir/eval.log" 2>&1 || { tail -50 "$dir/eval.log" >&2; kill "$pid" 2>/dev/null; exit 1; }
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  PYTHONPATH="$PWD" "$HALO_PYTHON" -m webagent.score "$dir/traj-seed$SEED.jsonl" --rows "$OUT/$SET/rows.jsonl" --json \
    | "$HALO_PYTHON" -c "import json,sys; d=json.load(sys.stdin)['aggregate']; print(json.dumps({'model': sys.argv[1], **{k: v['mean'] for k, v in d.items()}}))" "$name" \
    | tee "$dir/score.json"
}

score_one base "$BASE"
score_one trained "$TRAINED"
"$HALO_PYTHON" -c "import json,sys; print(json.dumps({'set': sys.argv[3], 'seed': int(sys.argv[4]), 'base': json.load(open(sys.argv[1])), 'trained': json.load(open(sys.argv[2]))}))" \
  "$OUT/base/score.json" "$OUT/trained/score.json" "$SET" "$SEED"
