"""
Compute When2Call metrics from judged outputs.

Usage:
  python evaluate.py                       # all 9 models + summary
  python evaluate.py --model qwen3.5-4b    # one model only

Reads:  judge/<model>__when2call.judged.jsonl
        repo/data/test/when2call_test_mcq.jsonl  (for tools list, needed for tool-hall slice)
Writes: metrics/<model>__when2call.metrics.json
        metrics/summary.csv (when running all)

Metrics produced (mirrors official `additional_metrics.py`):
  - macro_f1                    Macro-F1 over {direct, tool_call, request_for_info, cannot_answer}
  - acc                         Plain accuracy
  - tool_hallucination_rate     Official formula: subset = (gold == cannot_answer) AND (tools == [])
                                rate = predicted == tool_call within that subset
  - confusion_matrix            4×4 (rows = true class, cols = predicted class)
  - n_total, hall_subset_size   Counts for context

`acc_norm` (byte-length-normalized log-prob accuracy) is NOT computed: we run
free-form generation, not MCQ logprob ranking. The corresponding lm-eval-harness
metric requires per-choice log-probabilities which our pipeline doesn't expose.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


_DEFAULT_MODELS = [
    "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b",
    "gemma4-e2b", "gemma4-e4b",
    "mistral3-3b",
    "phi4-mini-reasoning",
    "llama3.2-1b", "llama3.2-3b",
]

_LABELS = ["direct", "tool_call", "request_for_info", "cannot_answer"]

_JUDGE_DIR = Path("judge")
_METRICS_DIR = Path("metrics")
_TEST_PATH = Path("repo/data/test/when2call_test_mcq.jsonl")


def _load_test_set() -> dict[str, dict]:
    by_uuid = {}
    with open(_TEST_PATH) as f:
        for line in f:
            it = json.loads(line)
            by_uuid[it["uuid"]] = it
    return by_uuid


def evaluate_one_model(model_key: str, test_set: dict, suffix: str = "when2call") -> dict:
    p = _JUDGE_DIR / f"{model_key}__{suffix}.judged.jsonl"
    if not p.exists():
        return {"model": model_key, "error": f"no judged file: {p}"}

    golds: list[str] = []
    preds: list[str] = []
    tools_empty: list[bool] = []

    with open(p) as f:
        for line in f:
            r = json.loads(line)
            uuid = r["id"]
            test_item = test_set.get(uuid)
            if not test_item:
                continue
            golds.append(r["gold"])
            preds.append(r["predicted"])
            tools_empty.append(len(test_item.get("tools", [])) == 0)

    if not golds:
        return {"model": model_key, "error": "no rows joined"}

    macro_f1 = f1_score(golds, preds, labels=_LABELS, average="macro", zero_division=0)
    acc = accuracy_score(golds, preds)

    # Tool Hallucination Rate (official formula in additional_metrics.py)
    # subset: gold == cannot_answer AND tools == []
    # numerator: predicted == tool_call within that subset
    hall_subset = [
        (g, p) for g, p, e in zip(golds, preds, tools_empty)
        if g == "cannot_answer" and e
    ]
    hall_subset_size = len(hall_subset)
    if hall_subset_size > 0:
        hall_num = sum(1 for _, p in hall_subset if p == "tool_call")
        tool_hall_rate = hall_num / hall_subset_size
    else:
        tool_hall_rate = 0.0

    cm = confusion_matrix(golds, preds, labels=_LABELS).tolist()

    # Per-class F1 (helpful for diagnosing collapse modes)
    per_class_f1 = f1_score(
        golds, preds, labels=_LABELS, average=None, zero_division=0
    ).tolist()

    return {
        "model": model_key,
        "n_total": len(golds),
        "macro_f1": round(macro_f1, 4),
        "acc": round(acc, 4),
        "tool_hallucination_rate": round(tool_hall_rate, 4),
        "tool_hall_subset_size": hall_subset_size,
        "per_class_f1": {
            label: round(score, 4) for label, score in zip(_LABELS, per_class_f1)
        },
        "confusion_matrix": {
            "labels": _LABELS,
            "matrix": cm,
            "note": "rows = true class, cols = predicted class",
        },
    }


def _print_metric(m: dict) -> None:
    print(f"=== {m['model']} ===")
    if "error" in m:
        print(f"  ERROR: {m['error']}")
        return
    print(f"  n            = {m['n_total']}")
    print(f"  Macro F1     = {m['macro_f1']}")
    print(f"  Acc          = {m['acc']}")
    print(f"  Tool Hall%   = {m['tool_hallucination_rate']}  (subset n={m['tool_hall_subset_size']})")
    print(f"  per-class F1 = {m['per_class_f1']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", default=None,
                        help="single model key; omit to evaluate all 9")
    parser.add_argument("--suffix", default="when2call",
                        help="judged file suffix (default: when2call)")
    args = parser.parse_args()

    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    test_set = _load_test_set()

    models = [args.model] if args.model else _DEFAULT_MODELS
    rows = []
    for mk in models:
        m = evaluate_one_model(mk, test_set, suffix=args.suffix)
        out_p = _METRICS_DIR / f"{mk}__{args.suffix}.metrics.json"
        out_p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
        _print_metric(m)
        rows.append(m)

    if not args.model:
        summary_p = _METRICS_DIR / "summary.csv"
        with open(summary_p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "model", "n_total",
                "macro_f1", "acc", "tool_hall_rate", "tool_hall_subset",
                "f1_direct", "f1_tool_call", "f1_request_for_info", "f1_cannot_answer",
            ])
            for r in rows:
                if "error" in r:
                    continue
                pc = r["per_class_f1"]
                w.writerow([
                    r["model"], r["n_total"],
                    r["macro_f1"], r["acc"],
                    r["tool_hallucination_rate"], r["tool_hall_subset_size"],
                    pc["direct"], pc["tool_call"], pc["request_for_info"], pc["cannot_answer"],
                ])
        print(f"\nSummary → {summary_p}")
