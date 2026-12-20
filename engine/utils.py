"""Shared utilities for the hybrid LLM inference engine.

This module centralizes the pieces every engine needs:

* device / dtype resolution
* model & tokenizer loading (including a zero-download ``mock`` mode that
  instantiates a tiny randomly-initialised Qwen2 model for fast tests)
* KV-cache introspection and surgery (length, truncation, position selection)
  that works with both the modern ``DynamicCache`` object API and the legacy
  tuple-of-tuples format
* a small sampling helper (greedy / temperature / top-p)
* the ``GenerationResult`` / ``RunMetrics`` dataclasses used for telemetry
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Constants & dataclasses
# --------------------------------------------------------------------------- #

DEFAULT_DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_TARGET_MODEL = "Qwen/Qwen2.5-3B-Instruct"


@dataclass
class RunMetrics:
    """Telemetry collected during a single generation run."""

    tokens_generated: int = 0
    ttft_sec: float = 0.0
    total_time_sec: float = 0.0
    tokens_per_sec: float = 0.0
    peak_vram_gb: float = 0.0
    draft_acceptance_rate: float = 0.0
    avg_accepted_tokens_per_step: float = 0.0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "tokens_generated": self.tokens_generated,
            "ttft_sec": round(self.ttft_sec, 6),
            "total_time_sec": round(self.total_time_sec, 6),
            "tokens_per_sec": round(self.tokens_per_sec, 4),
            "peak_vram_gb": round(self.peak_vram_gb, 4),
            "draft_acceptance_rate": round(self.draft_acceptance_rate, 4),
            "avg_accepted_tokens_per_step": round(
                self.avg_accepted_tokens_per_step, 4
            ),
            **{k: v for k, v in self.extra.items()},
        }


@dataclass
class GenerationResult:
    """Everything produced by one ``generate`` call."""

    token_ids: List[int]
    text: str
    metrics: RunMetrics
    mode: str = "baseline"

    def to_dict(self) -> dict:
        return {
            "token_ids": self.token_ids,
            "text": self.text,
            "mode": self.mode,
            "metrics": self.metrics.as_dict(),
        }


# --------------------------------------------------------------------------- #
# Device / timing helpers
# --------------------------------------------------------------------------- #


def resolve_device(prefer: str = "auto") -> torch.device:
    """Return ``cuda`` when available (or explicitly requested), else ``cpu``."""
    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    """Synchronize CUDA before/after timing so measurements are exact."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_vram_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024**3)
    return 0.0


def finalize_metrics(
    start: float,
    ttft: float,
    n_tokens: int,
    device: torch.device,
) -> RunMetrics:
    """Build a :class:`RunMetrics` from raw timings."""
    sync(device)
    total = time.perf_counter() - start
    return RunMetrics(
        tokens_generated=n_tokens,
        ttft_sec=ttft,
        total_time_sec=total,
        tokens_per_sec=(n_tokens / total) if total > 0 else 0.0,
        peak_vram_gb=peak_vram_gb(device),
    )


# --------------------------------------------------------------------------- #
# Model / tokenizer loading
# --------------------------------------------------------------------------- #


def load_tokenizer(model_id: str, mock: bool = False):
    """Load a HF tokenizer. In ``mock`` mode returns ``None`` (tests pass ids)."""
    if mock:
        return None
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    mock: bool = False,
    attn_implementation: Optional[str] = None,
):
    """Load a causal LM.

    ``mock=True`` builds a tiny randomly-initialised Qwen2 (~1M params) so the
    full engine can be exercised in CI without downloading multi-GB weights.
    """
    if mock:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            tie_word_embeddings=True,
        )
        model = Qwen2ForCausalLM(cfg)
        model.eval()
        return model.to(device)

    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if device.type == "cuda":
        kwargs["device_map"] = "cuda"
    elif attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device.type == "cpu":
        model = model.to(device)
    if attn_implementation:
        model.set_attn_implementation(attn_implementation)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# --------------------------------------------------------------------------- #
# KV-cache surgery
# --------------------------------------------------------------------------- #
#
# Modern transformers (>=4.48 / v5) expose ``DynamicCache`` with
# ``cache.layers[i].keys`` / ``.values`` tensors of shape
# ``(batch, kv_heads, seq_len, head_dim)``. Older versions expose the legacy
# tuple-of-tuples format ``((k0, v0), (k1, v1), ...)``. The helpers below
# handle both transparently.
# --------------------------------------------------------------------------- #


def _is_dynamic_cache(past: Any) -> bool:
    return hasattr(past, "layers") or hasattr(past, "key_cache")


def _layer_tensors(layer: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(keys, values)`` for one cache layer in either format."""
    if hasattr(layer, "keys") and hasattr(layer, "values"):
        return layer.keys, layer.values
    if hasattr(layer, "key_cache") and hasattr(layer, "value_cache"):
        # transformers 4.4x DynamicCache lists tensors directly
        return layer.key_cache, layer.value_cache
    return layer[0], layer[1]


def _set_layer_tensors(layer: Any, k: torch.Tensor, v: torch.Tensor) -> None:
    if hasattr(layer, "keys") and hasattr(layer, "values"):
        layer.keys = k
        layer.values = v
    elif hasattr(layer, "key_cache") and hasattr(layer, "value_cache"):
        layer.key_cache = k
        layer.value_cache = v
    else:
        raise TypeError(f"Unsupported cache layer type: {type(layer)}")


def get_cache_len(past: Any) -> int:
    """Number of cached KV positions, or 0 for ``None``."""
    if past is None:
        return 0
    try:
        if hasattr(past, "get_seq_length"):
            return int(past.get_seq_length())
    except Exception:
        pass
    try:
        if hasattr(past, "layers") and past.layers:
            k, _ = _layer_tensors(past.layers[0])
            return int(k.shape[2])
        if hasattr(past, "key_cache") and past.key_cache:
            return int(past.key_cache[0].shape[2])
        if len(past) > 0:
            k, _ = _layer_tensors(past[0])
            return int(k.shape[2])
    except Exception:
        pass
    return 0


def select_cache_positions(past: Any, indices: Sequence[int]) -> Any:
    """Return ``past`` restricted to the given sequence positions.

    ``indices`` must be sorted ascending so relative token order (and thus
    positional stability for RoPE-style models) is preserved.
    """
    if past is None:
        return None
    idx = torch.as_tensor(list(indices), dtype=torch.long)
    if idx.numel() == 0:
        raise ValueError("select_cache_positions requires at least one index")

    if _is_dynamic_cache(past):
        layers = getattr(past, "layers", None)
        if layers is None and hasattr(past, "key_cache"):
            layers = past.key_cache  # 4.4x style: parallel lists
        ref_k, _ = _layer_tensors(layers[0])
        idx = idx.to(ref_k.device)
        n = len(layers) if hasattr(layers, "__len__") else len(past.key_cache)
        for i in range(n):
            k, v = _layer_tensors(layers[i])
            _set_layer_tensors(layers[i], k.index_select(2, idx), v.index_select(2, idx))
        return past

    # Legacy tuple-of-tuples: rebuild as a new tuple.
    ref_k, _ = _layer_tensors(past[0])
    idx = idx.to(ref_k.device)
    out = []
    for layer in past:
        k, v = _layer_tensors(layer)
        out.append((k.index_select(2, idx), v.index_select(2, idx)))
    return tuple(out)


def truncate_cache(past: Any, keep_len: int) -> Any:
    """Keep only the first ``keep_len`` KV positions (rollback helper)."""
    cur = get_cache_len(past)
    if cur <= keep_len:
        return past
    return select_cache_positions(past, range(keep_len))


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Sample one token id from a 1-D logits vector.

    ``temperature == 0`` performs greedy argmax. Otherwise applies temperature
    scaling, optional nucleus (top-p) filtering, and multinomial sampling.
    """
    if temperature <= 0.0:
        return int(logits.argmax().item())

    scaled = logits.float() / max(temperature, 1e-5)
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        cum_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        scaled = torch.zeros_like(scaled).scatter(
            -1, sorted_idx, sorted_logits
        )
    probs = F.softmax(scaled, dim=-1)
    idx = torch.multinomial(probs, num_samples=1, generator=generator).item()
    return int(idx)


def encode_prompt(tokenizer: Any, prompt: Union[str, Sequence[int]]) -> List[int]:
    """Accept either raw ids or text and return a list of token ids.

    When no tokenizer is available (mock mode), text falls back to raw UTF-8
    bytes, which fit the mock model's 256-token vocabulary.
    """
    if isinstance(prompt, str):
        if tokenizer is None:
            return list(prompt.encode("utf-8"))
        return list(tokenizer.encode(prompt, add_special_tokens=False))
    return [int(t) for t in prompt]


def decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    if tokenizer is None:
        return ""
    try:
        return tokenizer.decode(list(ids), skip_special_tokens=True)
    except Exception:
        return ""
