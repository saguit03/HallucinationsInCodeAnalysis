"""Submit one Slurm preload job per node to stage the vLLM model in /tmp."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


DEFAULT_NODES = [f"node{i}" for i in range(1, 10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit model preload jobs to cluster nodes.")
    parser.add_argument(
        "--nodes",
        nargs="+",
        default=DEFAULT_NODES,
        help="Nodes to preload. Default: node1 ... node9.",
    )
    parser.add_argument(
        "--project-dir",
        default=str(Path.cwd()),
        help="Project directory visible from compute nodes.",
    )
    parser.add_argument(
        "--sbatch",
        default="cluster/slurm/preload_model.sbatch",
        help="Path to preload sbatch relative to project dir.",
    )
    parser.add_argument("--exclude", default="node10")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = Path(args.project_dir).resolve()
    sbatch_path = project_dir / args.sbatch

    if not sbatch_path.exists():
        raise FileNotFoundError(f"sbatch file not found: {sbatch_path}")

    for node in args.nodes:
        command = [
            "sbatch",
            f"--nodelist={node}",
            f"--exclude={args.exclude}",
            f"--export=ALL,PROJECT_DIR={project_dir}",
            str(sbatch_path),
        ]
        print(" ".join(command))
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
