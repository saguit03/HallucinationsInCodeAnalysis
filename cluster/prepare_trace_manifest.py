"""Prepare a JSONL manifest with ChatDev trace generation jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "programdev_dataset.json"


def load_projects(dataset_path: Path) -> list[dict]:
    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Dataset must be a JSON array of projects")

    for index, project in enumerate(data):
        if not isinstance(project, dict):
            raise ValueError(f"Project {index} is not an object")
        if "project_name" not in project or "description" not in project:
            raise ValueError(f"Project {index} must contain project_name and description")

    return data


def build_manifest(projects: list[dict], iterations: int) -> list[dict]:
    records: list[dict] = []
    for project_index, project in enumerate(projects):
        base_name = str(project["project_name"])
        description = str(project["description"])
        for iteration in range(1, iterations + 1):
            index = len(records)
            run_name = f"{base_name}__iter_{iteration:03d}__job_{index:06d}"
            records.append(
                {
                    "index": index,
                    "project_index": project_index,
                    "project_name": base_name,
                    "run_name": run_name,
                    "iteration": iteration,
                    "description": description,
                }
            )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ChatDev trace generation manifest.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    run_dir = Path(args.run_dir).resolve()
    manifest_path = run_dir / "trace_manifest.jsonl"
    metadata_path = run_dir / "metadata.json"

    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"Manifest already exists: {manifest_path}. Use --overwrite.")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    (run_dir / "status").mkdir(exist_ok=True)

    projects = load_projects(dataset_path)
    records = build_manifest(projects, args.iterations)

    with manifest_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "dataset": str(dataset_path),
        "iterations": args.iterations,
        "projects": len(projects),
        "records": len(records),
        "manifest_path": str(manifest_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Manifest written: {manifest_path}")
    print(f"Projects: {len(projects)}")
    print(f"Iterations: {args.iterations}")
    print(f"Records: {len(records)}")


if __name__ == "__main__":
    main()
