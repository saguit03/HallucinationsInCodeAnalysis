#!/bin/bash
#SBATCH --job-name=detect-traces
#SBATCH --partition=debug
#SBATCH --account=users
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-14%9
#SBATCH --exclude=node10
#SBATCH --requeue
#SBATCH --output=cluster/slurm_logs/%x_%A_%a.out
#SBATCH --error=cluster/slurm_logs/%x_%A_%a.err

set -euo pipefail

if [ -z "${RUN_DIR:-}" ]; then
  echo "ERROR: RUN_DIR must be exported. Example: sbatch --export=ALL,RUN_DIR=/path/to/run cluster/slurm/detect_traces.sbatch"
  exit 1
fi

PROJECT_DIR=${PROJECT_DIR:-/home/nodo/slurm_shared_folder/HallucinationsInCodeAnalysis}
VLLM_BASE=${VLLM_BASE:-/home/nodo/slurm_shared_folder/vllm_batch}
PYTHON=${PYTHON:-$VLLM_BASE/env/bin/python}

MODEL_NAME=${MODEL_NAME:-Qwen2.5-7B-Instruct-AWQ}
LOCAL_BASE=${LOCAL_BASE:-/tmp/vllm_batch_$USER}
LOCAL_MODEL_DIR=${LOCAL_MODEL_DIR:-$LOCAL_BASE/models/$MODEL_NAME}
LOCAL_CACHE_DIR=${LOCAL_CACHE_DIR:-$LOCAL_BASE/cache}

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

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/parts" "$LOCAL_CACHE_DIR"

exec > >(tee -a "$RUN_DIR/logs/detect-traces_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out")
exec 2> >(tee -a "$RUN_DIR/logs/detect-traces_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" >&2)

echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Array count: $SLURM_ARRAY_TASK_COUNT"
echo "Project dir: $PROJECT_DIR"
echo "Run dir: $RUN_DIR"
echo "Python: $PYTHON"
echo "Local model: $LOCAL_MODEL_DIR"

if [ ! -f "$LOCAL_MODEL_DIR/.complete" ]; then
  echo "ERROR: local model is missing on $(hostname): $LOCAL_MODEL_DIR"
  echo "Preload the model manually before running this batch."
  exit 1
fi

nvidia-smi

WORKER_ARGS=(
  "$PROJECT_DIR/cluster/detect_trace_worker.py"
  --model "$LOCAL_MODEL_DIR"
  --manifest "$RUN_DIR/detection_manifest.jsonl"
  --output-dir "$RUN_DIR/parts"
  --task-id "$SLURM_ARRAY_TASK_ID"
  --num-tasks "$SLURM_ARRAY_TASK_COUNT"
  --max-model-len 4096
  --max-tokens 150
  --temperature 0.0
  --batch-size 8
  --gpu-memory-utilization 0.85
  --max-context-tokens 600
  --max-previous-tokens 600
  --max-output-field-tokens 2200
)

if [ -n "${DETECTION_MAX_RECORDS:-}" ]; then
  WORKER_ARGS+=(--max-records "$DETECTION_MAX_RECORDS")
fi

"$PYTHON" "${WORKER_ARGS[@]}"
