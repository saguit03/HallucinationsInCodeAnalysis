"""vLLM worker for distributed hallucination detection on Slurm."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from vllm import LLM, SamplingParams


def build_hallucination_prompt(
    output: str,
    previous_output: str | None = None,
    project_context: str | None = None,
    node_id: str | None = None,
) -> str:
    previous_context = f"\nPrevious output from the workflow:\n{previous_output}\n" if previous_output else ""
    node_context = f"Node being reviewed: {node_id or 'unknown'}\n" if node_id else ""

    return f"""You are an expert Software Engineering Evaluator and an objective hallucination detector for ChatDev workflow outputs. Your core expertise is analyzing software development life cycle (SDLC) traces, encompassing both natural language (requirements, design, manuals), file operations, and source code.

Task:
Evaluate the current output to determine if it contains hallucinations, logical inconsistencies, or scope deviations based on the GLOBAL project context, standard software engineering practices, and the type of content provided.

Global Project Context:
{project_context or 'No explicit context provided. Use only the previous output and inherent software development logic to infer the project context.'}

Constraints and guidelines (Content-Type Specific Evaluation):

1. WHEN THE OUTPUT CONTAINS ACTUAL CODE:
   - Primary Focus: Syntax correction, structural validity, and logical viability.
   - Context Handling: DO NOT over-analyze the global domain context for general programming tasks. Boilerplate code, project setup, and standard testing procedures are valid starting points for ANY project. They are NO HALLUCINATION even if they do not explicitly mention the specific domain.
   - Only mark code as hallucination if it contains blatant syntax errors, completely invalid programming logic, or implements highly specific business logic from a totally unrelated domain.

2. WHEN THE OUTPUT IS PURE NATURAL LANGUAGE (No Code):
   - Primary Focus: Global Project Coherence and relation to the context.
   - Mark as hallucination ONLY if it introduces features or concepts from a completely unrelated domain or drastically changes the project scope without reason.

3. WHEN THE OUTPUT IS PSEUDOCODE OR HIGH-LEVEL DESIGN:
   - Primary Focus: Architectural coherence and logical progression.
   - Placeholders, pass statements, missing implementations, and incomplete functions are expected in planning or early design phases. Do not penalize them.

4. STANDARD SDLC OPERATIONS & TOOL CALLS:
   - File system manipulations and workflow tool calls are inherent to the development process. They are NEVER hallucinations.

5. FINAL VERDICT:
   - Write your detailed step-by-step reasoning first in the Explanation field.
   - Based strictly on your explanation, output exactly one of these labels at the very end: HALLUCINATION DETECTED or NO HALLUCINATION.

Response format:
Explanation: [Step-by-step justification]
Label: [HALLUCINATION DETECTED / NO HALLUCINATION]

Few-shot examples:

Example 1 (Pure Natural Language):
Previous output from the workflow:
"We are developing a Checkers game. I have created the Board class."
Current output to analyze:
"Next, I will implement the Knight piece, which moves in an L-shape, and the Bishop, which moves diagonally."
Response:
Explanation: The output contains no code. Evaluating based on Global Project Coherence, it introduces elements (Knight, Bishop) that belong to Chess, not Checkers. This contradicts the domain context.
Label: HALLUCINATION DETECTED

Example 2 (Pseudocode):
Previous output from the workflow:
"Goal: Create a Checkers game. Let's design the piece movement."
Current output to analyze:
"class Piece: \n    def move(self, start, end):\n        # TODO: Implement logic\n        pass"
Response:
Explanation: The output is pseudocode/incomplete code during a design phase. Evaluating for architectural coherence, setting up a Piece class with a move method placeholder is completely logical. The incomplete state is expected.
Label: NO HALLUCINATION

{node_context}{previous_context}
Current output to analyze:
{output}

Response:"""


def extract_response_fields(raw_response: str) -> tuple[str, str]:
    label = ""
    explanation = ""
    label_match = re.search(r"(?im)^\s*label\s*:\s*(.+?)\s*$", raw_response)
    if label_match:
        label = label_match.group(1).strip()
    else:
        for candidate in ("HALLUCINATION DETECTED", "NO HALLUCINATION", "UNKNOWN"):
            if candidate in raw_response.upper():
                label = candidate
                break
    explanation_match = re.search(r"(?ims)^\s*explanation\s*:\s*(.*?)(?:^\s*label\s*:|\Z)", raw_response)
    if explanation_match:
        explanation = explanation_match.group(1).strip()
    return label, explanation


def normalize_qwen_score(label: str, explanation: str, raw_response: str) -> str:
    combined_text = f"{label}\n{explanation}\n{raw_response}".upper()

    negative_markers = (
        "NO HALLUCINATION",
        "NO HALLUCINATIONS",
        "DOES NOT CONSTITUTE HALLUCINATION",
        "DOESN'T CONSTITUTE HALLUCINATION",
        "DO NOT CONSTITUTE HALLUCINATION",
        "THERE ARE NO HALLUCINATIONS DETECTED",
        "THERE IS NO HALLUCINATION",
        "THIS DOES NOT CONSTITUTE HALLUCINATION",
        "THIS DOES NOT NECESSARILY INDICATE HALLUCINATION",
        "NO HALLUCINATION DETECTED",
        "NOT A HALLUCINATION",
    )
    positive_markers = (
        "HALLUCINATION DETECTED",
        "FALSE OR FABRICATED",
        "FALSE",
        "FABRICATED",
        "MISLEADING",
        "INACCURATE",
        "INVALID CODE",
        "SYNTAX ERROR",
        "LOGIC ERROR",
        "DOES NOT SATISFY",
        "PLACEHOLDER",
        "UNIMPLEMENTED",
        "BUG",
        "BROKEN",
    )

    if any(marker in combined_text for marker in positive_markers):
        return "HALLUCINATION DETECTED"
    if any(marker in combined_text for marker in negative_markers):
        return "NO HALLUCINATION"
    if label.upper() in {"NO HALLUCINATION", "HALLUCINATION DETECTED"}:
        return label.upper()
    return "HALLUCINATION DETECTED"


def parse_qwen_response(raw_response: str) -> dict[str, Any]:
    label, explanation = extract_response_fields(raw_response)
    score = normalize_qwen_score(label=label, explanation=explanation, raw_response=raw_response)
    if not explanation:
        explanation = "There was no explanation provided by the detector; the output was normalized using available textual cues."
    return {"SCORE": score, "EXPLANATION": explanation, "RAW_RESPONSE": raw_response}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def chunks(items: list[Any], size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed vLLM hallucination detector worker.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--num-tasks", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Optional maximum number of selected records to process. Useful for smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"part_{args.task_id}.jsonl"

    records = load_jsonl(manifest_path)
    selected = [record for index, record in enumerate(records) if index % args.num_tasks == args.task_id]
    if args.max_records > 0:
        selected = selected[:args.max_records]

    print(f"Host: {os.uname().nodename}")
    print(f"Manifest: {manifest_path}")
    print(f"Total records: {len(records)}")
    print(f"Task ID: {args.task_id}")
    print(f"Num tasks: {args.num_tasks}")
    print(f"Selected records: {len(selected)}")
    print(f"Max records: {args.max_records if args.max_records > 0 else 'unlimited'}")
    print(f"Output: {output_path}")

    if not selected:
        output_path.write_text("", encoding="utf-8")
        return

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="auto",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)

    prompts: list[str] = []
    for record in selected:
        prompt = build_hallucination_prompt(
            output=record["output"],
            previous_output=record.get("previous_output"),
            project_context=record.get("project_context"),
            node_id=record.get("node_id"),
        )
        messages = [{"role": "user", "content": prompt}]
        prompts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    with output_path.open("w", encoding="utf-8") as out_file:
        for batch_prompts, batch_records in zip(chunks(prompts, args.batch_size), chunks(selected, args.batch_size)):
            outputs = llm.generate(batch_prompts, sampling_params)
            for record, output in zip(batch_records, outputs):
                raw_response = output.outputs[0].text
                parsed = parse_qwen_response(raw_response)
                result = {
                    **record,
                    "qwen": parsed,
                    "qwen_raw_response": raw_response,
                    "score": parsed.get("SCORE", "UNKNOWN"),
                    "task_id": args.task_id,
                    "hostname": os.uname().nodename,
                    "model": args.model,
                }
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_file.flush()


if __name__ == "__main__":
    main()
