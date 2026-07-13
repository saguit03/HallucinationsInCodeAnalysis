"""Check a distributed detection run and print missing/incomplete array tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def expected_count(total_records: int, task_id: int, num_tasks: int) -> int:
    if task_id >= total_records:
        return 0
    return ((total_records - 1 - task_id) // num_tasks) + 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check detection run completeness.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--num-tasks", type=int, required=True)
    parser.add_argument("--print-retry-array", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    manifest_path = run_dir / "detection_manifest.jsonl"
    parts_dir = run_dir / "parts"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not parts_dir.exists():
        raise FileNotFoundError(f"Parts directory not found: {parts_dir}")

    total_records = load_jsonl_count(manifest_path)
    missing: list[int] = []
    incomplete: list[dict] = []
    completed_records = 0

    for task_id in range(args.num_tasks):
        part_path = parts_dir / f"part_{task_id}.jsonl"
        tmp_path = parts_dir / f"part_{task_id}.jsonl.tmp"
        expected = expected_count(total_records, task_id, args.num_tasks)

        if not part_path.exists():
            missing.append(task_id)
            continue

        actual = load_jsonl_count(part_path)
        completed_records += actual
        if actual != expected:
            incomplete.append(
                {
                    "task_id": task_id,
                    "expected": expected,
                    "actual": actual,
                    "tmp_exists": tmp_path.exists(),
                }
            )

    retry_tasks = sorted(set(missing + [item["task_id"] for item in incomplete]))
    summary = {
        "run_dir": str(run_dir),
        "manifest_records": total_records,
        "num_tasks": args.num_tasks,
        "completed_records": completed_records,
        "missing_tasks": missing,
        "incomplete_tasks": incomplete,
        "retry_tasks": retry_tasks,
        "complete": not retry_tasks and completed_records == total_records,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.print_retry_array and retry_tasks:
        print("Retry array:")
        print(",".join(str(task_id) for task_id in retry_tasks))


if __name__ == "__main__":
    main()
