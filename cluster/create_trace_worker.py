"""Slurm worker for parallel ChatDev trace generation using an OpenAI-compatible vLLM endpoint."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from chatdev import AgentConfig, run_workflow
except ImportError as exc:  # pragma: no cover - depends on cluster env
    raise SystemExit("Could not import chatdev. Install project dependencies first.") from exc


ROOT_DIR = Path(__file__).resolve().parent.parent
YAML_PATH = ROOT_DIR / "yaml_instance" / "ChatDev_v1.yaml"
ENV_PATH = ROOT_DIR / ".env"


def configure_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(__name__)


logger = configure_logging()


@contextmanager
def suppress_console_output(enabled: bool):
    if not enabled:
        yield
        return

    with open(os.devnull, "w", encoding="utf-8") as devnull:
        original_emit = logging.StreamHandler.emit

        def quiet_console_emit(handler, record):
            stream = getattr(handler, "stream", None)
            if stream in (sys.stdout, sys.stderr):
                return
            return original_emit(handler, record)

        logging.StreamHandler.emit = quiet_console_emit
        try:
            with redirect_stdout(devnull), redirect_stderr(devnull):
                yield
        finally:
            logging.StreamHandler.emit = original_emit


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_agent_configs(model: str, api_key: str, base_url: str, temperature: float) -> dict[str, AgentConfig]:
    base_config = AgentConfig(
        provider="openai",
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )

    return {
        "Chief Executive Officer": base_config,
        "Chief Product Officer": base_config,
        "Chief Technology Officer": base_config,
        "Programmer": base_config,
        "Programmer Coding": base_config,
        "Programmer Code Complete": base_config,
        "Code Reviewer": base_config,
        "Programmer Code Review": base_config,
        "Programmer Test Error Summary": base_config,
        "Software Test Engineer": base_config,
        "Programmer Test Modification": base_config,
    }


def execute_chatdev_workflow(record: dict[str, Any], agent_configs: dict[str, AgentConfig], quiet: bool) -> dict[str, Any]:
    started_at = datetime.now()
    started_perf = time.perf_counter()
    run_name = record["run_name"]

    try:
        logger.info("Executing ChatDev workflow for %s", run_name)
        with suppress_console_output(quiet):
            run_workflow(
                yaml_file=str(YAML_PATH),
                task_prompt=record["description"],
                agent_configs=agent_configs,
            )

        return {
            **record,
            "status": "success",
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now().isoformat(),
            "duration_seconds": round(time.perf_counter() - started_perf, 3),
            "error": "",
        }
    except Exception as exc:  # pragma: no cover - runtime cluster behavior
        return {
            **record,
            "status": "error",
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now().isoformat(),
            "duration_seconds": round(time.perf_counter() - started_perf, 3),
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed ChatDev trace generation worker.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--status-dir", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--num-tasks", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="dummy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--quiet-chatdev", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(ENV_PATH)

    manifest_path = Path(args.manifest)
    status_dir = Path(args.status_dir)
    status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / f"trace_status_{args.task_id}.jsonl"

    records = load_jsonl(manifest_path)
    selected = [record for index, record in enumerate(records) if index % args.num_tasks == args.task_id]

    logger.info("Host: %s", os.uname().nodename)
    logger.info("Manifest: %s", manifest_path)
    logger.info("Total records: %s", len(records))
    logger.info("Task ID: %s", args.task_id)
    logger.info("Num tasks: %s", args.num_tasks)
    logger.info("Selected records: %s", len(selected))
    logger.info("Base URL: %s", args.base_url)

    agent_configs = build_agent_configs(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=args.temperature,
    )

    with status_path.open("w", encoding="utf-8") as f:
        for record in selected:
            result = execute_chatdev_workflow(record, agent_configs, quiet=args.quiet_chatdev)
            result["task_id"] = args.task_id
            result["hostname"] = os.uname().nodename
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()

    logger.info("Status written: %s", status_path)


if __name__ == "__main__":
    main()
