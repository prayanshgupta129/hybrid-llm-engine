"""Baseline decoding engine — custom token-by-token greedy/sampling loop.

This is the reference implementation: a single target model with a standard
KV-cache, *without* ``.generate()``. Every forward pass is explicit so the KV
cache can be inspected, truncated, or evicted by the other engines.

``BaselineEngine.generate`` optionally accepts a :class:`KVCacheManager`; when
provided, attention weights are accumulated after every step and the cache is
compacted once it exceeds the eviction budget — this is the ``kv_eviction``
mode used by the benchmark suite.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional, Sequence, Union

import torch

from .kv_eviction import KVCacheManager
from .utils import (
    DEFAULT_TARGET_MODEL,
    GenerationResult,
    RunMetrics,
    decode_ids,
    encode_prompt,
    get_cache_len,
    load_causal_lm,
    load_tokenizer,
    resolve_device,
    reset_peak_vram,
    sample_next_token,
    sync,
)


class BaselineEngine:
    """Single-model autoregressive decoder with an explicit KV cache."""

    mode = "baseline"

    def __init__(
        self,
        model_id: str = DEFAULT_TARGET_MODEL,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float16,
        mock: bool = False,
        attn_implementation: Optional[str] = None,
        kv_manager: Optional[KVCacheManager] = None,
    ) -> None:
        if isinstance(device, torch.device):
            self.device = device
        else:
            self.device = resolve_device(device or "auto")
        if self.device.type == "cuda" and dtype == torch.float16:
            pass  # fp16 is the T4-friendly default
        elif self.device.type == "cpu" and dtype == torch.float16:
            dtype = torch.float32  # fp16 CPU matmuls are unsupported/slow

        # Attention weights are only returned by the eager implementation;
        # request it automatically whenever a KV manager is attached.
        need_attn = kv_manager is not None
        impl = attn_implementation or ("eager" if need_attn else None)

        self.model = load_causal_lm(
            model_id, self.device, dtype=dtype, mock=mock,
            attn_implementation=impl,
        )
        self.tokenizer = load_tokenizer(model_id, mock=mock)
        self.kv_manager = kv_manager
        if self.kv_manager is not None:
            self.kv_manager.reset()

    # ------------------------------------------------------------------ #
    # Forward helper
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _forward(
        self,
        input_ids: torch.Tensor,
        past: Any,
        use_cache: bool = True,
    ):
        """Single forward pass; returns ``(logits_last, new_past, attentions)``."""
        want_attn = self.kv_manager is not None
        out = self.model(
            input_ids=input_ids,
            past_key_values=past,
            use_cache=use_cache,
            output_attentions=want_attn,
        )
        logits = out.logits[0, -1].float()
        return logits, out.past_key_values, out.attentions

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, Sequence[int]],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        tokenizer: Any = None,
        input_ids: Optional[Sequence[int]] = None,
    ) -> GenerationResult:
        """Generate up to ``max_new_tokens`` tokens with full cache control."""
        tok = tokenizer if tokenizer is not None else self.tokenizer
        ids = encode_prompt(tok, input_ids if input_ids is not None else prompt)
        if not ids:
            raise ValueError("Empty prompt")

        device = self.device
        reset_peak_vram(device)
        start = time.perf_counter()

        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        logits, past, attn = self._forward(input_tensor, None)
        if self.kv_manager is not None and attn is not None:
            self.kv_manager.observe_attentions(attn)

        generated: List[int] = []
        ttft = 0.0
        gen = torch.Generator(device="cpu")

        for _ in range(max_new_tokens):
            tok_id = sample_next_token(logits, temperature, top_p, gen)
            generated.append(tok_id)
            if len(generated) == 1 and ttft == 0.0:
                sync(device)
                ttft = time.perf_counter() - start

            if tok_id == getattr(self.model.config, "eos_token_id", None):
                break

            step_in = torch.tensor([[tok_id]], dtype=torch.long, device=device)
            logits, past, attn = self._forward(step_in, past)
            if self.kv_manager is not None and attn is not None:
                self.kv_manager.observe_attentions(attn)
                past, _ = self.kv_manager.evict_if_needed(past)

        sync(device)
        total = time.perf_counter() - start
        if ttft == 0.0 and generated:
            ttft = total

        metrics = RunMetrics(
            tokens_generated=len(generated),
            ttft_sec=ttft,
            total_time_sec=total,
            tokens_per_sec=(len(generated) / total) if total > 0 else 0.0,
            peak_vram_gb=(
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda" else 0.0
            ),
        )
        if self.kv_manager is not None:
            metrics.extra["kv_cache_final_len"] = get_cache_len(past)
            metrics.extra.update(
                {f"kv_{k}": v for k, v in self.kv_manager.stats().items()}
            )
        return GenerationResult(
            token_ids=generated,
            text=decode_ids(tok, generated),
            metrics=metrics,
            mode="kv_eviction" if self.kv_manager is not None else self.mode,
        )


# --------------------------------------------------------------------------- #
# Convenience CLI:  python -m engine.baseline --prompt "..." --mock
# --------------------------------------------------------------------------- #

def main() -> None:  # pragma: no cover - manual CLI entrypoint
    import argparse
    import json

    p = argparse.ArgumentParser(description="Baseline custom decoding loop")
    p.add_argument("--model", default=DEFAULT_TARGET_MODEL)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    eng = BaselineEngine(
        model_id=args.model, device=args.device, mock=args.mock
    )
    res = eng.generate(
        args.prompt, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print(json.dumps(res.to_dict(), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
