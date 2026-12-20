"""CLI entrypoint: ``python -m engine --mode hybrid --prompt "..."``."""

from __future__ import annotations

import argparse
import json

from .factory import MODES, build_engine, default_config


def main() -> None:
    cfg = default_config()
    p = argparse.ArgumentParser(
        prog="hybrid-llm-engine",
        description="Custom PyTorch LLM inference: speculative decoding + "
        "attention-based KV-cache eviction. No .generate() anywhere.",
    )
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--max-new-tokens", type=int, default=cfg["max_new_tokens"])
    p.add_argument("--temperature", type=float, default=cfg["temperature"])
    p.add_argument("--top-p", type=float, default=cfg["top_p"])
    p.add_argument("--draft-k", type=int, default=cfg["draft_k"])
    p.add_argument("--draft-model", default=cfg["draft_model"])
    p.add_argument("--target-model", default=cfg["target_model"])
    p.add_argument("--sink-size", type=int, default=cfg["sink_size"])
    p.add_argument("--heavy-hitter-budget", type=int, default=cfg["heavy_hitter_budget"])
    p.add_argument("--recent-window", type=int, default=cfg["recent_window"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--mock", action="store_true",
                   help="Use tiny random models (no downloads) for smoke tests")
    args = p.parse_args()

    engine = build_engine(
        mode=args.mode,
        mock=args.mock,
        device=args.device,
        draft_model=args.draft_model,
        target_model=args.target_model,
        draft_k=args.draft_k,
        sink_size=args.sink_size,
        heavy_hitter_budget=args.heavy_hitter_budget,
        recent_window=args.recent_window,
    )
    gen_kwargs = {}
    if args.mode in ("speculative", "hybrid"):
        gen_kwargs["draft_k"] = args.draft_k
    result = engine.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        **gen_kwargs,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
