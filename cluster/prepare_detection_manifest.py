"""Prepare a JSONL manifest with NODE_END outputs to classify on Slurm."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WAREHOUSE_DIR = ROOT_DIR / "WareHouse"


def discover_runs(warehouse_dir: Path) -> list[Path]:
    return sorted(path.parent for path in warehouse_dir.rglob("execution_logs.json"))


def extract_node_outputs(execution_log_path: Path) -> tuple[str | None, list[dict[str, Any]]]:
    with execution_log_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    workflow_id = data.get("workflow_id")
    outputs: list[dict[str, Any]] = []

    for log in data.get("logs", []):
        if log.get("event_type") != "NODE_END":
            continue
        details = log.get("details", {})
        output = details.get("output")
        if not isinstance(output, str):
            continue
        output = output.strip()
        if not output:
            continue
        outputs.append(
            {
                "node_id": log.get("node_id") or "Desconocido",
                "timestamp": log.get("timestamp"),
                "workflow_id": workflow_id,
                "texto": output,
            }
        )

    return workflow_id, outputs


def build_records(warehouse_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    records: list[dict[str, Any]] = []
    skipped_runs: list[dict[str, str]] = []
    global_index = 0

    for run_dir in discover_runs(warehouse_dir):
        execution_log_path = run_dir / "execution_logs.json"
        try:
            workflow_id, node_outputs = extract_node_outputs(execution_log_path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            skipped_runs.append(
                {
                    "run": run_dir.name,
                    "execution_log_path": str(execution_log_path),
                    "error": str(exc),
                }
            )
            warnings.warn(f"Skipping invalid execution log {execution_log_path}: {exc}")
            continue

        previous_output_text: str | None = None
        project_context: str | None = None
        iterable = node_outputs
        start_idx = 1

        if node_outputs and node_outputs[0]["node_id"] == "USER":
            previous_output_text = node_outputs[0]["texto"]
            project_context = previous_output_text
            iterable = node_outputs[1:]
            start_idx = 2

        evaluation_index = 0
        for source_index, node_output in enumerate(iterable, start=start_idx):
            evaluation_index += 1
            records.append(
                {
                    "index": global_index,
                    "run": run_dir.name,
                    "run_dir": str(run_dir.relative_to(warehouse_dir)),
                    "execution_log_path": str(execution_log_path.relative_to(warehouse_dir)),
                    "workflow_id": workflow_id,
                    "evaluation_index": evaluation_index,
                    "source_index": source_index,
                    "node_id": node_output["node_id"],
                    "timestamp": node_output["timestamp"],
                    "output": node_output["texto"],
                    "previous_output": previous_output_text,
                    "project_context": project_context,
                }
            )
            previous_output_text = node_output["texto"]
            global_index += 1

    return records, skipped_runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare hallucination detection manifest.")
    parser.add_argument(
        "--warehouse-dir",
        default=str(DEFAULT_WAREHOUSE_DIR),
        help="Directory containing ChatDev runs.",
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Directory where detection_manifest.jsonl and metadata will be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing manifest files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    warehouse_dir = Path(args.warehouse_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    manifest_path = run_dir / "detection_manifest.jsonl"
    metadata_path = run_dir / "metadata.json"

    if not warehouse_dir.exists():
        raise FileNotFoundError(f"Warehouse not found: {warehouse_dir}")

    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"Manifest already exists: {manifest_path}. Use --overwrite.")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "parts").mkdir(exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)

    records, skipped_runs = build_records(warehouse_dir)

    with manifest_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "warehouse_dir": str(warehouse_dir),
        "manifest_path": str(manifest_path),
        "records": len(records),
        "skipped_runs": len(skipped_runs),
        "skipped_run_details": skipped_runs,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Manifest written: {manifest_path}")
    print(f"Records: {len(records)}")
    print(f"Skipped invalid runs: {len(skipped_runs)}")
    print(f"Metadata written: {metadata_path}")


if __name__ == "__main__":
    main()
