# Cluster workflow

Scripts para ejecutar en Slurm la generacion y clasificacion de trazas de ChatDev.

## Preload del modelo tras reinicio de nodos

El modelo se usa desde `/tmp/vllm_batch_nodo`, por lo que se pierde si un nodo se apaga o limpia `/tmp`.

Comprobar estado:

```bash
python cluster/check_preloaded_model.py
```

Precargar en `node1` a `node9` usando Slurm:

```bash
python cluster/submit_preload_model.py --project-dir $PWD
```

Ver jobs:

```bash
squeue -u nodo
```

Ver logs:

```bash
ls -lh cluster/slurm_logs/preload-model_*.out cluster/slurm_logs/preload-model_*.err
```

## Fase implementada: generacion distribuida con vLLM serve

Flujo:

```text
data/programdev_dataset.json
  -> cluster/prepare_trace_manifest.py
  -> runs/<run>/trace_manifest.jsonl
  -> cluster/slurm/create_traces.sbatch
  -> vLLM serve local por tarea/nodo
  -> ChatDev contra http://127.0.0.1:<port>/v1
  -> WareHouse/<run>/execution_logs.json
  -> runs/<run>/status/trace_status_*.jsonl
```

Preparar manifest:

```bash
python cluster/prepare_trace_manifest.py \
  --dataset data/programdev_dataset.json \
  --iterations 5 \
  --run-dir cluster/runs/create_001
```

Lanzar en Slurm:

```bash
sbatch --export=ALL,RUN_DIR=$PWD/cluster/runs/create_001,PROJECT_DIR=$PWD cluster/slurm/create_traces.sbatch
```

## Fase implementada: deteccion distribuida

Flujo:

```text
WareHouse/**/execution_logs.json
  -> cluster/prepare_detection_manifest.py
  -> runs/<run>/detection_manifest.jsonl
  -> cluster/slurm/detect_traces.sbatch
  -> runs/<run>/parts/part_*.jsonl
  -> cluster/merge_detection_results.py
  -> WareHouse/<run>/qwen_results.jsonl
  -> WareHouse/qwen_summary.json
```

## Preparar manifest

```bash
python cluster/prepare_detection_manifest.py \
  --warehouse-dir WareHouse \
  --run-dir cluster/runs/detect_001
```

## Lanzar en Slurm

```bash
sbatch --export=ALL,RUN_DIR=$PWD/cluster/runs/detect_001 cluster/slurm/detect_traces.sbatch
```

El array se configura dentro de `cluster/slurm/detect_traces.sbatch` o se puede sobrescribir con `sbatch --array=...`.

## Merge final

```bash
python cluster/merge_detection_results.py \
  --run-dir cluster/runs/detect_001 \
  --warehouse-dir WareHouse
```
