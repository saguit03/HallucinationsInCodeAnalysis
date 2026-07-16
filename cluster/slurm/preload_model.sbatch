#!/bin/bash
#SBATCH --job-name=preload-model
#SBATCH --partition=debug
#SBATCH --account=users
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --exclude=node10
#SBATCH --output=cluster/slurm_logs/%x_%j.out
#SBATCH --error=cluster/slurm_logs/%x_%j.err

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-/home/nodo/slurm_shared_folder/HallucinationsInCodeAnalysis}
VLLM_BASE=${VLLM_BASE:-/home/nodo/slurm_shared_folder/vllm_batch}
MODEL_NAME=${MODEL_NAME:-Qwen2.5-7B-Instruct-AWQ}

SHARED_MODEL_DIR=${SHARED_MODEL_DIR:-$VLLM_BASE/models/$MODEL_NAME}
LOCAL_BASE=${LOCAL_BASE:-/tmp/vllm_batch_$USER}
LOCAL_MODEL_DIR=${LOCAL_MODEL_DIR:-$LOCAL_BASE/models/$MODEL_NAME}
TMP_MODEL_DIR=${LOCAL_MODEL_DIR}.tmp

echo "Host: $(hostname)"
echo "Shared model: $SHARED_MODEL_DIR"
echo "Local model: $LOCAL_MODEL_DIR"

if [ ! -d "$SHARED_MODEL_DIR" ]; then
  echo "ERROR: shared model directory does not exist: $SHARED_MODEL_DIR"
  exit 1
fi

if [ -f "$LOCAL_MODEL_DIR/.complete" ]; then
  echo "Local model already preloaded."
  du -sh "$LOCAL_MODEL_DIR"
  exit 0
fi

echo "Removing incomplete local copies..."
rm -rf "$LOCAL_MODEL_DIR" "$TMP_MODEL_DIR"

mkdir -p "$TMP_MODEL_DIR"

echo "Copying model files to local temporary directory..."
cp "$SHARED_MODEL_DIR"/*.json "$TMP_MODEL_DIR"/
cp "$SHARED_MODEL_DIR"/*.txt "$TMP_MODEL_DIR"/
cp "$SHARED_MODEL_DIR"/*.safetensors "$TMP_MODEL_DIR"/

touch "$TMP_MODEL_DIR/.complete"

echo "Publishing local model atomically..."
mkdir -p "$(dirname "$LOCAL_MODEL_DIR")"
mv "$TMP_MODEL_DIR" "$LOCAL_MODEL_DIR"

echo "Preload completed."
du -sh "$LOCAL_MODEL_DIR"
ls -lh "$LOCAL_MODEL_DIR"/.complete "$LOCAL_MODEL_DIR"/model-*.safetensors
