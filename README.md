# When2Call Evaluation Pipeline

End-to-end evaluation of 9 small open-source LLMs (≤4B) on the [When2Call](https://arxiv.org/abs/2504.18851) benchmark, using:

- **SGLang** (via [GDGC-NYCU/sglang-server](https://github.com/GDGC-NYCU/sglang-server) Modal template) for batch inference on H200 GPUs
- **GPT-5.4-mini** as the LLM-judge to classify free-form outputs into 4 categories (`tool_call`, `request_for_info`, `cannot_answer`, `direct`)
- **scikit-learn** for Macro F1 / Accuracy / Confusion Matrix
- Official `Tool Hallucination Rate` formula from [NVIDIA/When2Call](https://github.com/NVIDIA/When2Call)

Evaluated models: Qwen3.5 (0.8B / 2B / 4B), Gemma 4 (E2B / E4B), Ministral-3 (3B), Phi-4-mini-reasoning, Llama 3.2 (1B / 3B).

---

## Pipeline

```
when2call_test_mcq.jsonl
        │
        ▼
   make_batch.py        ─→  sglang-server/inbox/<model>__when2call.jsonl × 9
        │
        ▼
   SGLang on Modal (9 × H200)
        │
        ▼
   sglang-server/result/<model>__when2call.jsonl × 9
        │
        ▼
   judge.py             ─→  judge/<model>__when2call.judged.jsonl × 9
   (GPT classifies model outputs into 4 categories)
        │
        ▼
   evaluate.py          ─→  metrics/<model>__when2call.metrics.json × 9
                            metrics/summary.csv
```

---

## Setup

Requires `uv`, `gh`, and a Modal profile.

1. Clone this repo and the two upstream dependencies:

   ```bash
   git clone https://github.com/arvin611ch/when2call-eval.git
   cd when2call-eval
   git clone https://github.com/NVIDIA/When2Call.git repo
   git clone https://github.com/GDGC-NYCU/sglang-server.git
   ```

2. Apply SGLang server modifications (see `sglang-server-overrides/`):
   - Copy `pyproject.toml` and `experiment.env.example` / `experiment.toml.example`
   - Patch `slave/app.py` (add `distro` pip dep for SGLang v0.5.11)
   - Patch `slave/registry.py` (add 9 new model entries)

3. Configure secrets in `.env` at repo root:

   ```env
   HF_TOKEN=hf_...
   OPENAI_API_KEY=sk-...
   ```

4. Install Python deps:

   ```bash
   uv sync
   ```

---

## Running

```bash
# Prefetch model weights to Modal volume (one-time per model)
cd sglang-server
for KEY in qwen3.5-0.8b qwen3.5-2b ...; do
  MODEL_KEY=$KEY MODAL_PROFILE=<your_profile> uv run modal run slave/prefetch.py
done
cd ..

# Convert dataset → sglang inbox format
uv run python make_batch.py

# Run SGLang inference (9 H200s in parallel)
cd sglang-server
for KEY in qwen3.5-0.8b qwen3.5-2b qwen3.5-4b gemma4-e2b gemma4-e4b mistral3-3b phi4-mini-reasoning llama3.2-1b llama3.2-3b; do
  nohup env MODEL_KEY=$KEY MODAL_PROFILE=<your_profile> EXP_ID=when2call \
    uv run modal run slave/app.py::run_batch \
    --batch inbox/${KEY}__when2call.jsonl \
    --output result/${KEY}__when2call.jsonl \
    > /tmp/eval_${KEY}.log 2>&1 &
done
cd ..

# Classify outputs with GPT-5.4-mini judge
uv run python judge.py

# Compute metrics
uv run python evaluate.py
```

---

## Files

| File | Purpose |
|---|---|
| `make_batch.py` | Dataset → SGLang inbox JSONL |
| `make_test10_batch.py` | Small balanced 10-row sample for testing |
| `judge.py` | GPT-as-judge: classify free-form output → 4 categories |
| `evaluate.py` | Compute Macro F1 / Acc / Tool Hall% / Confusion Matrix |
| `build_review_test10.py` | Generate HTML review of 10-row test outputs |
| `precheck.md` | Documentation of dataset structure + metric definitions |

---

## References

- Paper: [Ross et al. 2025, *When2Call: When (not) to Call Tools*](https://arxiv.org/abs/2504.18851)
- Official repo: <https://github.com/NVIDIA/When2Call>
- SGLang template: <https://github.com/GDGC-NYCU/sglang-server>
