"""Benchmark harness: Baseline vs Speculative vs KV-Eviction vs Hybrid.

Runs each engine mode across a suite of prompts (coding, summarization,
long-context QA), records throughput / TTFT / VRAM / acceptance metrics to
``benchmarks/results.json`` and prints a Markdown comparison table.

Usage
-----
    # Fast smoke run (tiny random models, no downloads):
    python benchmarks/run_bench.py --mock --max-new-tokens 32

    # Real run on a T4 (downloads ~7GB for the default Qwen2.5 pair):
    python benchmarks/run_bench.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.factory import MODES, build_engine  # noqa: E402
from engine.utils import decode_ids, encode_prompt  # noqa: E402

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

# --------------------------------------------------------------------------- #
# Prompt suite
# --------------------------------------------------------------------------- #

CODING_PROMPT = (
    "Write a Python function that computes the Fibonacci sequence up to n "
    "using memoization. Include type hints and a docstring.\n\n"
    "def fibonacci("
)

SUMMARIZATION_PROMPT = (
    "Summarize the following passage in three sentences.\n\n"
    "Passage: The rapid advancement of large language models has transformed "
    "natural language processing, enabling tasks such as translation, "
    "summarization, and code generation to approach human-level quality. "
    "However, inference costs remain a major bottleneck: autoregressive "
    "decoding requires one forward pass per token, and the KV cache grows "
    "linearly with context length, making long-document processing expensive. "
    "Techniques like speculative decoding and KV-cache eviction attack these "
    "costs from complementary angles.\n\nSummary:"
)

# A long-context QA prompt: repeated filler + a needle question.
def _long_context_prompt(n_repeats: int = 60) -> str:
    filler = (
        "The quarterly report discussed logistics, hiring, and revenue. "
        "Margins improved slightly while churn remained flat. "
    )
    needle = (
        "IMPORTANT FACT: The secret project codename is 'ORION-7' and its "
        "launch date is March 14th. "
    )
    return (
        "Read the document and answer the question at the end.\n\n"
        + filler * (n_repeats // 2)
        + needle
        + filler * (n_repeats // 2)
        + "\nQuestion: What is the secret project codename and launch date?\nAnswer:"
    )


PROMPTS: List[Dict[str, str]] = [
    {"name": "coding", "prompt": CODING_PROMPT},
    {"name": "summarization", "prompt": SUMMARIZATION_PROMPT},
    {"name": "long_context_qa", "prompt": _long_context_prompt()},
]


# --------------------------------------------------------------------------- #
# Perplexity probe (quality degradation check)
# --------------------------------------------------------------------------- #

PPL_PASSAGE = (
    "Speculative decoding accelerates autoregressive inference by using a "
    "small draft model to propose multiple tokens that a larger target model "
    "then verifies in parallel. When the draft's proposals match the target's "
    "own predictions, several tokens are accepted per verification step, "
    "reducing the number of expensive target forward passes. KV-cache "
    "eviction complements this by retaining only attention sinks, heavy "
    "hitters, and recent tokens, bounding memory growth on long sequences."
)


def _get_lm(engine):
    """Return the causal LM used for scoring (target model for hybrids)."""
    return getattr(engine, "target", None) or engine.model


@torch.no_grad()
def compute_perplexity(engine, text: str, tokenizer, device, seq_len: int = 128) -> float:
    """Sliding-window perplexity of ``text`` under the engine's LM."""
    ids = encode_prompt(tokenizer, text)
    if len(ids) < 2:
        return float("nan")
    lm = _get_lm(engine)
    lm.eval()
    total_nll, total_tokens = 0.0, 0
    for start in range(0, len(ids) - 1, seq_len - 1):
        chunk = ids[start : start + seq_len]
        if len(chunk) < 2:
            break
        inp = torch.tensor([chunk[:-1]], device=device)
        labels = torch.tensor([chunk[1:]], device=device)
        out = lm(input_ids=inp, labels=labels)
        total_nll += float(out.loss.item()) * labels.numel()
        total_tokens += labels.numel()
    if total_tokens == 0:
        return float("nan")
    import math

    return math.exp(total_nll / total_tokens)


# --------------------------------------------------------------------------- #
# Benchmark driver
# --------------------------------------------------------------------------- #


def run_benchmark(
    modes: List[str],
    mock: bool = False,
    device: str = "auto",
    max_new_tokens: int = 64,
    draft_k: int = 5,
    sink_size: int = 4,
    heavy_hitter_budget: int = 128,
    recent_window: int = 128,
    temperature: float = 0.0,
    draft_model: str | None = None,
    target_model: str | None = None,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "config": {
            "mock": mock,
            "device": device,
            "max_new_tokens": max_new_tokens,
            "draft_k": draft_k,
            "sink_size": sink_size,
            "heavy_hitter_budget": heavy_hitter_budget,
            "recent_window": recent_window,
            "temperature": temperature,
            "draft_model": draft_model,
            "target_model": target_model,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "modes": {},
    }

    engines: Dict[str, Any] = {}
    for mode in modes:
        t0 = time.perf_counter()
        print(f"[bench] loading engine mode={mode!r} mock={mock} ...", flush=True)
        kwargs = {}
        if draft_model:
            kwargs["draft_model"] = draft_model
        if target_model:
            kwargs["target_model"] = target_model
        engine = build_engine(
            mode,
            mock=mock,
            device=device,
            draft_k=draft_k,
            sink_size=sink_size,
            heavy_hitter_budget=heavy_hitter_budget,
            recent_window=recent_window,
            **kwargs,
        )
        engines[mode] = engine
        print(f"[bench]   loaded in {time.perf_counter()-t0:.1f}s", flush=True)

    # Per-mode, per-prompt runs.
    for mode, engine in engines.items():
        mode_res: Dict[str, Any] = {"prompts": {}, "aggregate": {}}
        tok_s, ttfts, vram, tps = [], [], [], []
        for item in PROMPTS:
            print(f"[bench] mode={mode} prompt={item['name']!r} ...", flush=True)
            res = engine.generate(
                item["prompt"],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            m = res.metrics.as_dict()
            mode_res["prompts"][item["name"]] = {
                "metrics": m,
                "output_preview": res.text[:200],
            }
            tok_s.append(m["tokens_per_sec"])
            ttfts.append(m["ttft_sec"])
            vram.append(m["peak_vram_gb"])
            tps.append(m["total_time_sec"])

        mode_res["aggregate"] = {
            "mean_tokens_per_sec": sum(tok_s) / len(tok_s),
            "mean_ttft_sec": sum(ttfts) / len(ttfts),
            "mean_peak_vram_gb": sum(vram) / len(vram),
            "mean_total_time_sec": sum(tps) / len(tps),
            "mean_draft_acceptance_rate": (
                sum(
                    mode_res["prompts"][p]["metrics"]["draft_acceptance_rate"]
                    for p in mode_res["prompts"]
                )
                / len(mode_res["prompts"])
            ),
        }

        # Lightweight perplexity probe on the target LM.
        tok = getattr(engine, "tokenizer", None)
        if tok is not None:
            try:
                dev = engine.device
                mode_res["perplexity"] = compute_perplexity(
                    engine, PPL_PASSAGE, tok, dev
                )
            except Exception as exc:  # noqa: BLE001
                mode_res["perplexity"] = f"error: {exc}"
        results["modes"][mode] = mode_res

    return results


def print_markdown_table(results: Dict[str, Any]) -> None:
    """Print a clean comparison table with speedup / VRAM saved / acceptance."""
    modes = list(results["modes"].keys())
    base = results["modes"].get("baseline", {}).get("aggregate", {})
    base_tps = base.get("mean_tokens_per_sec") or 0.0
    base_vram = base.get("mean_peak_vram_gb") or 0.0

    header = (
        "| Mode | tok/s | Speedup (x) | TTFT (s) | Peak VRAM (GB) | "
        "VRAM Saved (%) | Accept Rate | Perplexity |"
    )
    sep = "|" + "---|" * 8
    print("\n" + header)
    print(sep)
    for mode in modes:
        agg = results["modes"][mode]["aggregate"]
        tps = agg["mean_tokens_per_sec"]
        speedup = (tps / base_tps) if base_tps else float("nan")
        vram = agg["mean_peak_vram_gb"]
        vram_saved = ((base_vram - vram) / base_vram * 100) if base_vram else 0.0
        acc = agg.get("mean_draft_acceptance_rate", 0.0)
        ppl = results["modes"][mode].get("perplexity", "n/a")
        print(
            f"| {mode} | {tps:.1f} | {speedup:.2f}x | "
            f"{agg['mean_ttft_sec']:.3f} | {vram:.2f} | {vram_saved:.1f}% | "
            f"{acc:.3f} | {ppl if isinstance(ppl, str) else f'{ppl:.2f}'} |"
        )
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--draft-k", type=int, default=5)
    ap.add_argument("--sink-size", type=int, default=4)
    ap.add_argument("--heavy-hitter-budget", type=int, default=128)
    ap.add_argument("--recent-window", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--target-model", default=None)
    ap.add_argument("--out", default=str(RESULTS_PATH))
    args = ap.parse_args()

    results = run_benchmark(
        modes=args.modes,
        mock=args.mock,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        draft_k=args.draft_k,
        sink_size=args.sink_size,
        heavy_hitter_budget=args.heavy_hitter_budget,
        recent_window=args.recent_window,
        temperature=args.temperature,
        draft_model=args.draft_model,
        target_model=args.target_model,
    )

    out = Path(args.out)
    out.write_text(json.dumps(results, indent=2))
    print(f"[bench] wrote {out}")
    print_markdown_table(results)


if __name__ == "__main__":
    main()
