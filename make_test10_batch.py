"""Pick a balanced 10-row sample (covering all 3 categories) and write
sglang-server inbox JSONL for each of 9 models. Overwrites existing
<model>__when2call_test10.jsonl files.
"""
from __future__ import annotations

import json
from pathlib import Path

from make_batch import _row_to_input

# Row indices spanning all 3 categories
# rows 0–1294    cannot_answer (1,295 rows)
# rows 1295–2356 request_for_info (1,062 rows)
# rows 2357–3651 tool_call (1,295 rows)
SAMPLE_INDICES = [
    0, 200, 600, 1100,        # cannot_answer × 4
    1295, 1700, 2200,         # request_for_info × 3
    2357, 2900, 3500,         # tool_call × 3
]

_DEFAULT_MODELS = [
    "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b",
    "gemma4-e2b", "gemma4-e4b",
    "mistral3-3b",
    "phi4-mini-reasoning",
    "llama3.2-1b", "llama3.2-3b",
]

TEST_PATH = Path("repo/data/test/when2call_test_mcq.jsonl")
INBOX_DIR = Path("sglang-server/inbox")


def main() -> None:
    # Load only the rows we need
    wanted = set(SAMPLE_INDICES)
    picked: list[dict] = []
    with open(TEST_PATH) as f:
        for i, line in enumerate(f):
            if i in wanted:
                picked.append(json.loads(line))
            if len(picked) == len(wanted):
                break

    print(f"Picked {len(picked)} rows:")
    for it in picked:
        print(f"  uuid={it['uuid'][:8]}  gold={it['correct_answer']}")

    for mk in _DEFAULT_MODELS:
        out_path = INBOX_DIR / f"{mk}__when2call_test10.jsonl"
        with open(out_path, "w") as fout:
            for item in picked:
                row = _row_to_input(item)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(picked)} rows → {out_path}")


if __name__ == "__main__":
    main()
