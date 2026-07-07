"""Merge distributed detection parts into qwen_results.jsonl files."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WAREHOUSE_DIR = ROOT_DIR / "WareHouse"


SCORE_KEYS = ("HALLUCINATION DETECTED", "NO HALLUCINATION", "ERROR", "UNKNOWN")


def load_parts(parts_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(parts_dir.glob("part_*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return sorted(records, key=lambda record: int(record["index"]))


def write_run_results(warehouse_dir: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_run[record["run_dir"]].append(record)

    summaries: list[dict[str, Any]] = []
    for run_dir_rel, run_records in sorted(by_run.items()):
        run_dir = warehouse_dir / run_dir_rel
        run_dir.mkdir(parents=True, exist_ok=True)
        result_path = run_dir / "qwen_results.jsonl"
        counts = {key: 0 for key in SCORE_KEYS}

        run_records = sorted(run_records, key=lambda record: int(record["evaluation_index"]))
        with result_path.open("w", encoding="utf-8") as f:
            for record in run_records:
                score = str(record.get("score", "UNKNOWN")).upper()
                if score not in counts:
                    score = "UNKNOWN"
                counts[score] += 1
                out_record = {
                    "run": record["run"],
                    "workflow_id": record.get("workflow_id"),
                    "index": record["evaluation_index"],
                    "source_index": record["source_index"],
                    "node_id": record["node_id"],
                    "timestamp": record.get("timestamp"),
                    "output": record["output"],
                    "qwen": record.get("qwen", {}),
                    "qwen_raw_response": record.get("qwen_raw_response", ""),
                    "score": score,
                }
                f.write(json.dumps(out_record, ensure_ascii=False) + "\n")

        summaries.append(
            {
                "run": run_records[0]["run"],
                "workflow_id": run_records[0].get("workflow_id"),
                "status": "ok",
                "evaluations": len(run_records),
                "counts": counts,
                "errors": [],
                "result_file": str(result_path),
            }
        )

    return summaries


def build_global_summary(warehouse_dir: Path, run_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "warehouse_dir": str(warehouse_dir),
        "runs_total": len(run_summaries),
        "runs_procesadas": len(run_summaries),
        "runs_ok": len(run_summaries),
        "runs_no_outputs": 0,
        "runs_skipped_existing": 0,
        "runs_error": 0,
        "scores": {key: 0 for key in SCORE_KEYS},
        "errors_by_run": {},
        "runs": run_summaries,
    }
    for run in run_summaries:
        for key in SCORE_KEYS:
            summary["scores"][key] += int(run.get("counts", {}).get(key, 0))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge distributed detection outputs.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--warehouse-dir", default=str(DEFAULT_WAREHOUSE_DIR))
    parser.add_argument("--summary-name", default="qwen_summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    warehouse_dir = Path(args.warehouse_dir).resolve()
    parts_dir = run_dir / "parts"

    if not parts_dir.exists():
        raise FileNotFoundError(f"Parts directory not found: {parts_dir}")

    records = load_parts(parts_dir)
    if not records:
        raise ValueError(f"No records found in {parts_dir}")

    run_summaries = write_run_results(warehouse_dir, records)
    summary = build_global_summary(warehouse_dir, run_summaries)
    summary_path = warehouse_dir / args.summary_name
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    merged_path = run_dir / "detection_results_all.jsonl"
    with merged_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Merged records: {len(records)}")
    print(f"Runs written: {len(run_summaries)}")
    print(f"Global summary: {summary_path}")
    print(f"All records: {merged_path}")


if __name__ == "__main__":
    main()
