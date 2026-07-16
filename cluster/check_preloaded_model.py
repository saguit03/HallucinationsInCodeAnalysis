"""Check whether the local /tmp model marker exists on each node."""

from __future__ import annotations

import argparse
import subprocess


DEFAULT_NODES = [f"node{i}" for i in range(1, 10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check local model preload markers on nodes.")
    parser.add_argument("--nodes", nargs="+", default=DEFAULT_NODES)
    parser.add_argument("--model-name", default="Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument("--local-base", default="/tmp/vllm_batch_nodo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    marker = f"{args.local_base}/models/{args.model_name}/.complete"
    failed = False

    for node in args.nodes:
        command = ["ssh", node, f"test -f {marker} && echo OK || echo MISSING"]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        status = result.stdout.strip() or result.stderr.strip() or "ERROR"
        print(f"{node}: {status}")
        if status != "OK":
            failed = True

    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
