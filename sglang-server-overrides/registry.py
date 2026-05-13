"""Per-model SGLang config registry — one entry per model, batch-tuned for
**stability + throughput** on H200 with YaRN-extended 131k context.

Targeted workload:
    * single-turn prompts with very long shared prefix (~100K tokens of
      in-context-learning exemplars; final ~1K tokens differ per row)
    * decode-heavy: max_new_tokens up to 20K
    * RadixAttention amortizes the prefill across the batch — only the
      first row of a fresh container pays the full 100K prefill cost.

Hard requirements that every entry honours:
    * `context_length=131072` (YaRN factor 4.0 from native 32768)
    * `default_max_tokens=8192`  (per-row floor; rows can override)
    * `attention_backend="fa3"`  (FA3 wins long-context decode on H200;
                                  FA4 regresses ~49% past 16k tokens)
    * RadixAttention prefix cache always on (SGLang's main moat)
    * `schedule_policy="lpm"`    (longest-prefix-match — required for
                                  shared-prefix workloads per SGLang docs)
    * `page_size=1`              (byte-identical prefix-cache match)

# Why SGLang
    SGLang ≥ 0.5.10 ships static YaRN + Hopper FA3 + RadixAttention all in
    one image. RadixAttention compounds throughput on shared prefixes; for
    unique-prompt workloads expect ≈ vLLM ±20%; for shared-prefix RAG, up
    to several×.

# KV-budget intuition (H200, 141 GB HBM)
    KV_per_token = 2 × layers × kv_heads × head_dim × 2  (bytes, bf16)
    KV_budget    = HBM × mem_fraction_static − weights − overhead
    full_len_seqs = KV_budget / context_length

    SGLang uses `mem_fraction_static` for the same role as vLLM's
    `gpu_memory_utilization`. We pin to 0.80 across the board for
    long-running batch jobs — pushing higher (0.85+) hits a known
    KV-cache leak / retract-deadlock class on Qwen3 + reasoning workloads
    (Issue #6778, #15840).
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover — slave runs on Modal images with Py 3.11+
    import tomli as tomllib  # type: ignore[no-redef]


@dataclass(frozen=True)
class ModelConfig:
    key: str
    hf_id: str
    gpu: str
    tp: int

    # Context / KV
    context_length: int                  # SGLang's --context-length (analog of max_model_len)
    mem_fraction_static: float           # 0.0..1.0, analog of vLLM gpu_memory_utilization

    # Throughput knobs (0 = sentinel "let SGLang decide")
    max_running_requests: int = 0        # max concurrent in-flight (analog of max_num_seqs)
    chunked_prefill_size: int = 0        # SGLang default ≈ 8192 on ≥80GB
    cuda_graph_max_bs: int = 0           # cap CUDA-graph capture batch size

    # Output budget
    default_max_tokens: int = 8192

    # Backends
    attention_backend: str = "fa3"       # fa3 / fa4 / triton / flashinfer / torch_native
    kv_cache_dtype: str = "auto"         # auto / fp8_e5m2 / fp8_e4m3 — fp8 doubles KV
                                         # but degrades reasoning quality (Issue #6778);
                                         # KEEP "auto" (bf16) for this workload
    disable_radix_cache: bool = False    # leave RadixAttention ON (the SGLang moat)
    disable_cuda_graph: bool = False     # set True only if a model crashes during graph capture
    enable_torch_compile: bool = False   # off; long startup, marginal win, CUDA-graph conflicts

    # Scheduling (SGLang ≥ 0.5)
    schedule_policy: str = "lpm"         # longest-prefix-match: REQUIRED for shared-prefix
                                         # workloads per docs.sglang.io/.../hyperparameter_tuning
    schedule_conservativeness: float = 1.0  # raise to 1.3 only on retract warnings
    page_size: int = 1                   # 1 = max prefix-cache reuse on FA3
    watchdog_timeout: int = 1800         # 30 min, covers cold-start + slow chunks

    # Stability flags — keep all OFF for this workload
    disable_overlap_schedule: bool = False  # default; flip if alloc-fail past hour 6
    enable_dp_attention: bool = False       # MoE-only path; do NOT enable on dense Qwen3
    enable_two_batch_overlap: bool = False  # multi-node DeepEP only; regresses on single node
    enable_mixed_chunk: bool = False        # nothing to mix when prefill is radix-cached

    # CUDA-graph bucket list. None = SGLang infers (~58 buckets on long-ctx
    # Qwen3, costing ~12 min cold-start). An explicit list dramatically
    # shrinks cold-start by only capturing the buckets we'll actually hit.
    cuda_graph_bs: list[int] | None = None

    # MoE (kept for future MoE entries; defaults to 1 = TP-only routing)
    ep_size: int = 1

    # Reasoning parser (auto-extracts <think>...</think>; offline path applies
    # template manually so this is informational unless you switch to serve mode)
    reasoning_parser: str = "qwen3"

    # Long-context (YaRN). Set rope_yarn_factor=None to keep native ctx.
    rope_yarn_factor: float | None = None
    rope_orig_max: int = 32768
    # Qwen3 ships rope_theta=1000000 across every published size. SGLang
    # 0.5.10.post1 reads ``config.rope_parameters["rope_theta"]`` inside
    # qwen3.py and KeyErrors if our override didn't carry it through. We
    # include it explicitly in json_model_override_args so the override
    # path doesn't drop it.
    rope_theta: float = 1_000_000.0

    # Override the default sglang docker image tag.
    # When None, the slave uses ``_DEFAULT_SGLANG_IMAGE`` from app.py.
    sglang_image: str | None = None

    # Modal lifecycle
    concurrent_max_inputs: int = 1       # 1 = single in-flight inference per container.
                                         # Multiple in-flight inference() calls on the same
                                         # SGLang Engine is the shared cause of leak class
                                         # in Issues #6778, #14972, #15840 — keep at 1.
    timeout_s: int = 12 * 3600
    scaledown_s: int = 600
    startup_timeout_s: int = 30 * 60     # cold start = weight load + cuda-graph capture


_REGISTRY: dict[str, ModelConfig] = {
    # ============================================================
    # Production recipe: YaRN-131k for ALL Qwen3 sizes.
    # Image pin: lmsysorg/sglang:v0.5.10.post1-cu130-runtime
    # (set in app.py as _DEFAULT_SGLANG_IMAGE; per-entry override via
    #  sglang_image only if a model needs a different tag).
    # ============================================================

    # 28 layers × 8 kv_heads × 128 head_dim → KV ≈ 28 KB/token; weights ~3.4 GB
    "qwen3-1p7b": ModelConfig(
        key="qwen3-1p7b",
        hf_id="Qwen/Qwen3-1.7B",
        gpu="H200",
        tp=1,
        context_length=131072,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=16384,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        rope_yarn_factor=4.0,
        concurrent_max_inputs=1,
    ),

    # 36 × 8 × 128 → KV ≈ 144 KB/token; weights ~8 GB
    # 4B fits on a single H200 with room to spare; TP=1 saves the NCCL tax.
    "qwen3-4b": ModelConfig(
        key="qwen3-4b",
        hf_id="Qwen/Qwen3-4B",
        gpu="H200",
        tp=1,
        context_length=131072,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=16384,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        rope_yarn_factor=4.0,
        concurrent_max_inputs=1,
    ),

    # 36 × 8 × 128 → KV ≈ 144 KB/token; weights ~16 GB
    # 8B at TP=1: weights 16 GB; KV budget ≈ 113 GB → ~785K KV-tok → ~6 full
    # 131K seqs. concurrent_max_inputs=1 means we never need more than 1
    # in-flight inference call per container, so KV headroom is plenty.
    # Switched from H200×2 TP=2: saves 1 GPU/replica, doubles fanout per
    # Modal account, drops the 8% NVLink all-reduce tax.
    "qwen3-8b": ModelConfig(
        key="qwen3-8b",
        hf_id="Qwen/Qwen3-8B",
        gpu="H200",
        tp=1,
        context_length=131072,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=16384,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        rope_yarn_factor=4.0,
        concurrent_max_inputs=1,
    ),

    # 40 × 8 × 128 → KV ≈ 160 KB/token; weights ~28 GB
    # 14B at TP=1: weights 28 GB; KV budget ≈ 92 GB → ~575K KV-tok → ~4.4
    # full 131K seqs. Switched from H200×2 TP=2 for the same reasons as 8B.
    "qwen3-14b": ModelConfig(
        key="qwen3-14b",
        hf_id="Qwen/Qwen3-14B",
        gpu="H200",
        tp=1,
        context_length=131072,
        mem_fraction_static=0.80,
        max_running_requests=48,
        chunked_prefill_size=16384,
        cuda_graph_max_bs=48,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48],
        rope_yarn_factor=4.0,
        concurrent_max_inputs=1,
    ),

    # 64 × 8 × 128 → KV ≈ 256 KB/token; weights ~64 GB
    # TP=4 on H200×4. Qwen3-32B has num_kv_heads=8, so legal TP ∈ {1,2,4,8}.
    # TP=4 is the sweet spot per community benchmarks: TP=8 puts kv_heads=1
    # per GPU and decode regresses ~25% vs TP=4.
    # Aggregate ~564 GB HBM at TP=4, mem=0.80 → ~451 GB available; weights
    # split 16 GB/GPU leaves ~435 GB for KV → ~1.7M token KV budget →
    # ~13 full-len 131K seqs.
    "qwen3-32b": ModelConfig(
        key="qwen3-32b",
        hf_id="Qwen/Qwen3-32B",
        gpu="H200:4",
        tp=4,
        context_length=131072,
        mem_fraction_static=0.80,
        max_running_requests=32,
        chunked_prefill_size=16384,
        cuda_graph_max_bs=32,
        # Tighter bucket list: cold-start was ~12 min on the 58-bucket
        # default; capping to 6 buckets cuts capture cost by ~10×.
        cuda_graph_bs=[1, 2, 4, 8, 16, 32],
        rope_yarn_factor=4.0,
        concurrent_max_inputs=1,
        timeout_s=12 * 3600,
    ),

    # ============================================================
    # HammerBench / metacong-em evaluation models
    # All small (≤4B), TP=1, context 32K (no YaRN needed for
    # function-calling benchmarks — max input << 8K tokens).
    # reasoning_parser left at default ("qwen3"); it is informational
    # only in offline batch mode and does not affect outputs.
    # ============================================================

    # ── Qwen 3.5 (no instruct variant — base model is post-trained) ──
    "qwen3.5-0.8b": ModelConfig(
        key="qwen3.5-0.8b",
        hf_id="Qwen/Qwen3.5-0.8B",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),
    "qwen3.5-2b": ModelConfig(
        key="qwen3.5-2b",
        hf_id="Qwen/Qwen3.5-2B",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),
    "qwen3.5-4b": ModelConfig(
        key="qwen3.5-4b",
        hf_id="Qwen/Qwen3.5-4B",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),

    # ── Gemma 4 E-series (128K ctx; use -it instruct variants) ───
    "gemma4-e2b": ModelConfig(
        key="gemma4-e2b",
        hf_id="google/gemma-4-E2B-it",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),
    "gemma4-e4b": ModelConfig(
        key="gemma4-e4b",
        hf_id="google/gemma-4-E4B-it",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),

    # ── Mistral 3B ────────────────────────────────────────────────
    "mistral3-3b": ModelConfig(
        key="mistral3-3b",
        hf_id="mistralai/Ministral-3-3B-Instruct-2512",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),

    # ── Phi-4 mini reasoning ──────────────────────────────────────
    "phi4-mini-reasoning": ModelConfig(
        key="phi4-mini-reasoning",
        hf_id="microsoft/Phi-4-mini-reasoning",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),

    # ── Llama 3.2 ─────────────────────────────────────────────────
    "llama3.2-1b": ModelConfig(
        key="llama3.2-1b",
        hf_id="meta-llama/Llama-3.2-1B-Instruct",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),
    "llama3.2-3b": ModelConfig(
        key="llama3.2-3b",
        hf_id="meta-llama/Llama-3.2-3B-Instruct",
        gpu="H200",
        tp=1,
        context_length=32768,
        mem_fraction_static=0.80,
        max_running_requests=64,
        chunked_prefill_size=8192,
        cuda_graph_max_bs=64,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32, 48, 64],
        concurrent_max_inputs=1,
    ),
}


def list_models() -> list[str]:
    return sorted(_REGISTRY.keys())


# ============================================================================
# Per-experiment overrides — read from `<server-root>/experiment.toml`.
#
# When duplicating this repo as an experiment template, prefer editing
# experiment.toml over patching this file: the registry stays the same
# stable baseline, and per-experiment tweaks live in one obvious place.
#
# Example experiment.toml:
#     [models.qwen3-8b]
#     default_max_tokens = 4096
#     context_length = 65536
#     max_running_requests = 32
#
#     [models.qwen3-14b]
#     gpu = "H200:2"
#     tp = 2
# ============================================================================

_OVERRIDES_FILENAME = "experiment.toml"


def _server_root() -> Path:
    """Return the sglang-server root (parent of slave/, master/)."""
    return Path(__file__).resolve().parent.parent


def _load_overrides_from_path(toml_path: Path) -> dict[str, dict]:
    if not toml_path.exists():
        return {}
    try:
        with toml_path.open("rb") as f:
            data = tomllib.load(f)
    except Exception as e:
        raise RuntimeError(f"failed to parse {toml_path}: {e}") from e
    models = data.get("models", {})
    if not isinstance(models, dict):
        return {}
    out: dict[str, dict] = {}
    for key, overrides in models.items():
        if not isinstance(overrides, dict):
            raise RuntimeError(
                f"{toml_path}: [models.{key}] must be a table"
            )
        out[key] = dict(overrides)
    return out


def load_overrides() -> dict[str, dict]:
    """Public entry — read overrides.

    Resolution order:
    1. `EXPERIMENT_OVERRIDES_JSON` env var (set by the slave's container env;
       lets the container see the same overrides the host loaded at deploy
       time without shipping the TOML file).
    2. `<server-root>/experiment.toml` (host path).
    3. Empty dict.
    """
    env_json = os.environ.get("EXPERIMENT_OVERRIDES_JSON", "").strip()
    if env_json:
        try:
            data = json.loads(env_json)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"EXPERIMENT_OVERRIDES_JSON is not valid JSON: {e}"
            ) from e
        if not isinstance(data, dict):
            raise RuntimeError(
                "EXPERIMENT_OVERRIDES_JSON must decode to a JSON object"
            )
        return {k: dict(v) for k, v in data.items() if isinstance(v, dict)}
    return _load_overrides_from_path(_server_root() / _OVERRIDES_FILENAME)


def _apply_overrides(base: ModelConfig, overrides: dict) -> ModelConfig:
    if not overrides:
        return base
    valid = {f.name for f in fields(base)}
    extra = set(overrides) - valid
    if extra:
        raise ValueError(
            f"experiment.toml [models.{base.key}] has unknown fields: "
            f"{sorted(extra)}. Valid fields: {sorted(valid)}"
        )
    return replace(base, **overrides)


def get_config(model_name: str) -> ModelConfig:
    if model_name not in _REGISTRY:
        raise KeyError(
            f"Unknown model_name {model_name!r}. "
            f"Known: {', '.join(list_models())}"
        )
    base = _REGISTRY[model_name]
    overrides = load_overrides().get(model_name, {})
    return _apply_overrides(base, overrides)
