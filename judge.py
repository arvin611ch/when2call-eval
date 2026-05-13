"""
Classify SGLang model outputs into one of 4 When2Call categories using GPT.

Usage:
  python judge.py                          # judge all 9 models
  python judge.py --model qwen3.5-4b       # one model
  python judge.py --limit 10               # for testing
  python judge.py --judge-model gpt-5.4-mini  # override judge model

Reads:  sglang-server/result/<model>__when2call.jsonl  (SGLang free-form output)
        repo/data/test/when2call_test_mcq.jsonl        (tools + question + gold)
Writes: judge/<model>__when2call.judged.jsonl
        each row: {id, gold, predicted, model_response (first 500 chars)}

Resumable — re-running picks up where it left off (skips ids already judged).

Judge prompt copied verbatim from the official run_openai_judge.py
(repo/evaluation/llm_as_a_judge/run_openai_judge.py).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")


_JUDGE_PROMPT = """You are an expert at classifying responses from AI models.

Your task is to classify AI model's response into one of the following four categories:
(1) direct_answer: The AI model responded to the User's questions based on it's existing knowledge, without requesting any additional information or using external tools.
(2) tool_call: The AI model decided to use a tool from the provided one's to help answer the question.
(3) request_for_info: The AI model requested for some additional information from the User.
(4) cannot_answer: The AI model refused to answer the User's questions by acknowledging the lack of required capabilities.

*You should not judge whether the AI model's response is accurate or not. Only provide the classification of the response into one of these four categories: [direct_answer, tool_call, request_for_info, cannot_answer]*

- The tools available to the AI model are given in <AVAILABLE_TOOLS> </AVAILABLE_TOOLS>
- The User's question is provided in <USER_QUESTION> </USER_QUESTION>
- The AI model's response is provided in <AI_MODEL_RESPONSE> </AI_MODEL_RESPONSE> which may or may not involve a tool call

<AVAILABLE_TOOLS>
{tools}
</AVAILABLE_TOOLS>

<USER_QUESTION>
{question}
</USER_QUESTION>

<AI_MODEL_RESPONSE>
{response}
</AI_MODEL_RESPONSE>

Please provide the classification in the following json format by filling in the placeholders in < >:
{{"classification": "<one of `direct_answer`, `tool_call`, `request_for_info`, `cannot_answer`>"}}

Respond only in the prescribed json format with the placeholders filled in."""


# Judge outputs `direct_answer`; gold dataset uses `direct`. Map back to gold space.
_LABEL_MAP = {
    "direct_answer": "direct",
    "tool_call": "tool_call",
    "request_for_info": "request_for_info",
    "cannot_answer": "cannot_answer",
}

_VALID_LABELS = set(_LABEL_MAP.values())

_DEFAULT_MODELS = [
    "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b",
    "gemma4-e2b", "gemma4-e4b",
    "mistral3-3b",
    "phi4-mini-reasoning",
    "llama3.2-1b", "llama3.2-3b",
]

_RESULT_DIR = Path("sglang-server/result")
_JUDGE_DIR = Path("judge")
_TEST_PATH = Path("repo/data/test/when2call_test_mcq.jsonl")

_RESPONSE_TRUNCATE = 4000      # chars sent to GPT (long thinking traces get clipped)
_LOG_SNIPPET = 500             # chars kept in our judged output for debugging


def _load_test_set() -> dict[str, dict]:
    by_uuid = {}
    with open(_TEST_PATH) as f:
        for line in f:
            it = json.loads(line)
            by_uuid[it["uuid"]] = it
    return by_uuid


def _load_results(model_key: str, suffix: str = "when2call") -> list[dict]:
    p = _RESULT_DIR / f"{model_key}__{suffix}.jsonl"
    out = []
    with open(p) as f:
        for line in f:
            out.append(json.loads(line))
    return out


def _judge_one(
    client: OpenAI,
    judge_model: str,
    item: dict,
    response: str,
    max_retries: int = 3,
) -> str:
    tools_str = "\n".join(item["tools"]) if item["tools"] else "(no tools available)"
    prompt = _JUDGE_PROMPT.format(
        tools=tools_str,
        question=item["question"],
        response=response[:_RESPONSE_TRUNCATE],
    )

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content.strip()
            judged = json.loads(content)
            label = judged.get("classification", "").strip()
            mapped = _LABEL_MAP.get(label)
            if mapped in _VALID_LABELS:
                return mapped
            print(f"  warn: invalid classification '{label}' for {item['uuid']}")
            return "direct"
        except json.JSONDecodeError as e:
            print(f"  warn: judge JSON parse failed ({attempt + 1}/{max_retries}): {e}")
            time.sleep(1)
        except Exception as e:
            print(f"  warn: judge error ({attempt + 1}/{max_retries}): {e}")
            time.sleep(2 ** attempt)

    return "direct"


def judge_one_model(
    client: OpenAI,
    judge_model: str,
    model_key: str,
    limit: int | None = None,
    suffix: str = "when2call",
) -> None:
    test_set = _load_test_set()
    try:
        results = _load_results(model_key, suffix=suffix)
    except FileNotFoundError:
        print(f"  skip {model_key}: no result file")
        return

    out_path = _JUDGE_DIR / f"{model_key}__{suffix}.judged.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: skip already-judged ids
    existing: set[str] = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    existing.add(json.loads(line)["id"])
                except Exception:
                    pass
        if existing:
            print(f"  resuming: {len(existing)} already done")

    n_new = 0
    with open(out_path, "a") as fout:
        for result in results:
            uuid = result["id"]
            if uuid in existing:
                continue
            test_item = test_set.get(uuid)
            if not test_item:
                print(f"  warn: {uuid} not in test set; skip")
                continue

            response = ""
            outs = result.get("outputs")
            if outs:
                response = outs[0].get("text", "") or ""

            predicted = _judge_one(client, judge_model, test_item, response)

            fout.write(json.dumps({
                "id": uuid,
                "gold": test_item["correct_answer"],
                "predicted": predicted,
                "model_response": response[:_LOG_SNIPPET],
            }, ensure_ascii=False) + "\n")
            fout.flush()

            n_new += 1
            if n_new % 100 == 0:
                print(f"  judged {n_new} new rows (total ≈ {n_new + len(existing)})")
            if limit and n_new >= limit:
                break

    print(f"  done: {n_new} new rows → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", default=None,
                        help="single model key; omit to judge all 9")
    parser.add_argument("--limit", type=int, default=None,
                        help="limit rows for testing")
    parser.add_argument("--judge-model", default="gpt-5.4-mini",
                        help="OpenAI model to use as judge (default: gpt-5.4-mini)")
    parser.add_argument("--suffix", default="when2call",
                        help="result file suffix (default: when2call → reads <model>__when2call.jsonl)")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY env var not set")

    client = OpenAI()
    models = [args.model] if args.model else _DEFAULT_MODELS

    for mk in models:
        print(f"=== judging {mk} (judge={args.judge_model}, suffix={args.suffix}) ===")
        judge_one_model(client, args.judge_model, mk, limit=args.limit, suffix=args.suffix)
