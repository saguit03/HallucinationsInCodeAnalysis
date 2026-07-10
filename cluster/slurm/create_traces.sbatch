#!/bin/bash
#SBATCH --job-name=create-traces
#SBATCH --partition=debug
#SBATCH --account=users
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-14%9
#SBATCH --exclude=node10
#SBATCH --output=cluster/slurm_logs/%x_%A_%a.out
#SBATCH --error=cluster/slurm_logs/%x_%A_%a.err

set -euo pipefail

if [ -z "${RUN_DIR:-}" ]; then
  echo "ERROR: RUN_DIR must be exported. Example: sbatch --export=ALL,RUN_DIR=/path/to/run cluster/slurm/create_traces.sbatch"
  exit 1
fi

PROJECT_DIR=${PROJECT_DIR:-/home/nodo/slurm_shared_folder/HallucinationsInCodeAnalysis}
VLLM_BASE=${VLLM_BASE:-/home/nodo/slurm_shared_folder/vllm_batch}
VLLM_PYTHON=${VLLM_PYTHON:-$VLLM_BASE/env/bin/python}
PROJECT_PYTHON=${PROJECT_PYTHON:-$PROJECT_DIR/.venv/bin/python}

MODEL_NAME=${MODEL_NAME:-Qwen2.5-7B-Instruct-AWQ}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-qwen2.5-coder}
LOCAL_BASE=${LOCAL_BASE:-/tmp/vllm_batch_$USER}
LOCAL_MODEL_DIR=${LOCAL_MODEL_DIR:-$LOCAL_BASE/models/$MODEL_NAME}
LOCAL_CACHE_DIR=${LOCAL_CACHE_DIR:-$LOCAL_BASE/cache}

VLLM_PORT=${VLLM_PORT:-$((18000 + SLURM_ARRAY_TASK_ID))}
VLLM_HOST=${VLLM_HOST:-127.0.0.1}
BASE_URL="http://$VLLM_HOST:$VLLM_PORT/v1"

CUDA_PKG=$VLLM_BASE/env/lib/python3.11/site-packages/nvidia/cu13

export CUDA_HOME="$CUDA_PKG"
export CUDA_PATH="$CUDA_PKG"
export PATH="$VLLM_BASE/env/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export HF_HOME="$LOCAL_CACHE_DIR/hf"
export HUGGINGFACE_HUB_CACHE="$LOCAL_CACHE_DIR/hf"
export XDG_CACHE_HOME="$LOCAL_CACHE_DIR/xdg"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_CACHE_DIR/torchinductor"
export TRITON_CACHE_DIR="$LOCAL_CACHE_DIR/triton"
export CUDA_CACHE_PATH="$LOCAL_CACHE_DIR/cuda"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/status" "$LOCAL_CACHE_DIR"

exec > >(tee -a "$RUN_DIR/logs/create-traces_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out")
exec 2> >(tee -a "$RUN_DIR/logs/create-traces_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" >&2)

echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Array count: $SLURM_ARRAY_TASK_COUNT"
echo "Project dir: $PROJECT_DIR"
echo "Run dir: $RUN_DIR"
echo "vLLM Python: $VLLM_PYTHON"
echo "Project Python: $PROJECT_PYTHON"
echo "Local model: $LOCAL_MODEL_DIR"
echo "Served model name: $SERVED_MODEL_NAME"
echo "vLLM URL: $BASE_URL"

if [ ! -f "$LOCAL_MODEL_DIR/.complete" ]; then
  echo "ERROR: local model is missing on $(hostname): $LOCAL_MODEL_DIR"
  echo "Preload the model manually before running this batch."
  exit 1
fi

nvidia-smi

VLLM_LOG="$RUN_DIR/logs/vllm-serve_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
"$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$LOCAL_MODEL_DIR" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

cleanup() {
  if kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "Stopping vLLM server $VLLM_PID"
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Waiting for vLLM server..."
for i in {1..120}; do
  if curl -fsS "$BASE_URL/models" >/dev/null 2>&1; then
    echo "vLLM server is ready."
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM server exited early. Log: $VLLM_LOG"
    tail -n 100 "$VLLM_LOG" || true
    exit 1
  fi
  sleep 2
  if [ "$i" -eq 120 ]; then
    echo "ERROR: vLLM server did not become ready. Log: $VLLM_LOG"
    tail -n 100 "$VLLM_LOG" || true
    exit 1
  fi
done

cd "$PROJECT_DIR"

API_KEY="dummy" \
BASE_URL="$BASE_URL" \
CHATDEV_MODEL="$SERVED_MODEL_NAME" \
CHAT_MODEL="$SERVED_MODEL_NAME" \
"$PROJECT_PYTHON" "$PROJECT_DIR/cluster/create_trace_worker.py" \
  --manifest "$RUN_DIR/trace_manifest.jsonl" \
  --status-dir "$RUN_DIR/status" \
  --task-id "$SLURM_ARRAY_TASK_ID" \
  --num-tasks "$SLURM_ARRAY_TASK_COUNT" \
  --model "$SERVED_MODEL_NAME" \
  --base-url "$BASE_URL" \
  --api-key "dummy" \
  --temperature 1.0 \
  --quiet-chatdev
