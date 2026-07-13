"""Submit only missing/incomplete detection array tasks."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from check_detection_run import expected_count, load_jsonl_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retry missing detection tasks with sbatch.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--num-tasks", type=int, required=True)
    parser.add_argument("--sbatch", default="cluster/slurm/detect_traces.sbatch")
    parser.add_argument("--exclude", default="node10")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def find_retry_tasks(run_dir: Path, num_tasks: int) -> list[int]:
    manifest_path = run_dir / "detection_manifest.jsonl"
    parts_dir = run_dir / "parts"
    total_records = load_jsonl_count(manifest_path)
    retry_tasks: list[int] = []

    for task_id in range(num_tasks):
        part_path = parts_dir / f"part_{task_id}.jsonl"
        expected = expected_count(total_records, task_id, num_tasks)
        if not part_path.exists():
            retry_tasks.append(task_id)
            continue
        actual = load_jsonl_count(part_path)
        if actual != expected:
            retry_tasks.append(task_id)

    return retry_tasks


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    project_dir = Path(args.project_dir).resolve()
    sbatch_path = project_dir / args.sbatch
    retry_tasks = find_retry_tasks(run_dir, args.num_tasks)

    if not retry_tasks:
        print("No retry tasks needed.")
        return

    array_spec = ",".join(str(task_id) for task_id in retry_tasks)
    command = [
        "sbatch",
        f"--array={array_spec}",
        f"--exclude={args.exclude}",
        f"--export=ALL,RUN_DIR={run_dir},PROJECT_DIR={project_dir}",
        str(sbatch_path),
    ]

    print("Retry tasks:", array_spec)
    print("Command:", " ".join(command))

    if args.dry_run:
        return

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
