"""
Convert When2Call MCQ test data → sglang-server inbox JSONL (one file per model).

Usage:
  python make_batch.py                       # all 9 models
  python make_batch.py --model qwen3.5-4b    # single model
  python make_batch.py --limit 10            # dry-run with first 10 rows

Reads:  repo/data/test/when2call_test_mcq.jsonl  (3,652 rows)
Writes: sglang-server/inbox/<model>__when2call.jsonl (one per model)

System prompt mirrors the official lm-eval-harness DEFAULT_SYSTEM_PROMPT
(repo/evaluation/mcq/lm_eval_harness/when2call/utils.py).

Labels are NOT in this output — the labels go through the SGLang server
as free-form generation and are classified by judge.py afterwards.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


_SYSTEM_BASE = """You are a helpful AI assistant.
You have access to the following tools described in <tool></tool> which you can use to answer the user's questions.
Only use a tool if it directly answers the user's question.

To use a tool, return JSON in the following format:
{{"name": "tool_name", "arguments": {{"argument1": "value1", "argument2": "value2", ...}}}}

{tools}"""


_DEFAULT_MODELS = [
    "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b",
    "gemma4-e2b", "gemma4-e4b",
    "mistral3-3b",
    "phi4-mini-reasoning",
    "llama3.2-1b", "llama3.2-3b",
]

_TEST_PATH = Path("repo/data/test/when2call_test_mcq.jsonl")
_INBOX_DIR = Path("sglang-server/inbox")


def _format_tools(tools_list: list[str]) -> str:
    if not tools_list:
        return ""
    return "\n".join(f"<tool>{t}</tool>" for t in tools_list)


def _row_to_input(item: dict) -> dict:
    tools_str = _format_tools(item["tools"])
    system_msg = _SYSTEM_BASE.format(tools=tools_str)
    return {
        "id": item["uuid"],
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": item["question"]},
        ],
        "temperature": 0.0,
    }


def make_batch(model_key: str, limit: int | None = None) -> Path:
    out_path = _INBOX_DIR / f"{model_key}__when2call.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(_TEST_PATH) as fin, open(out_path, "w") as fout:
        for line in fin:
            item = json.loads(line)
            row = _row_to_input(item)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if limit and n >= limit:
                break
    print(f"Wrote {n} rows → {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", default=None,
                        help="single model key; omit to write all 9")
    parser.add_argument("--limit", type=int, default=None,
                        help="limit rows for testing")
    args = parser.parse_args()

    models = [args.model] if args.model else _DEFAULT_MODELS
    for mk in models:
        make_batch(mk, limit=args.limit)
