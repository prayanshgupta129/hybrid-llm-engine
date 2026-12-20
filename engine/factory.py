"""Engine factory — build any decoding mode from a single config dict."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .baseline import BaselineEngine
from .hybrid import HybridEngine
from .kv_eviction import KVCacheManager
from .speculative import SpeculativeEngine
from .utils import (
    DEFAULT_DRAFT_MODEL,
    DEFAULT_TARGET_MODEL,
)

MODES = ("baseline", "speculative", "kv_eviction", "hybrid")


def build_engine(
    mode: str,
    mock: bool = False,
    device: Optional[str] = None,
    draft_model: str = DEFAULT_DRAFT_MODEL,
    target_model: str = DEFAULT_TARGET_MODEL,
    draft_k: int = 5,
    sink_size: int = 4,
    heavy_hitter_budget: int = 128,
    recent_window: int = 128,
    **kwargs: Any,
):
    """Instantiate the requested engine.

    ``mode`` is one of ``baseline``, ``speculative``, ``kv_eviction``,
    ``hybrid``. Model IDs are fully configurable so the pair can be swapped
    (e.g. target -> ``Qwen/Qwen2.5-7B-Instruct``) without code changes.
    """
    mode = mode.lower()
    if mode == "baseline":
        return BaselineEngine(
            model_id=target_model, device=device, mock=mock, **kwargs
        )
    if mode == "speculative":
        return SpeculativeEngine(
            draft_model_id=draft_model,
            target_model_id=target_model,
            device=device,
            mock=mock,
            draft_k=draft_k,
            **kwargs,
        )
    if mode == "kv_eviction":
        mgr = KVCacheManager(sink_size, heavy_hitter_budget, recent_window)
        return BaselineEngine(
            model_id=target_model,
            device=device,
            mock=mock,
            kv_manager=mgr,
            **kwargs,
        )
    if mode == "hybrid":
        return HybridEngine(
            draft_model_id=draft_model,
            target_model_id=target_model,
            device=device,
            mock=mock,
            draft_k=draft_k,
            sink_size=sink_size,
            heavy_hitter_budget=heavy_hitter_budget,
            recent_window=recent_window,
            **kwargs,
        )
    raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")


def default_config() -> Dict[str, Any]:
    """Serializable default configuration (used by CLI / API / bench)."""
    return {
        "draft_model": DEFAULT_DRAFT_MODEL,
        "target_model": DEFAULT_TARGET_MODEL,
        "draft_k": 5,
        "sink_size": 4,
        "heavy_hitter_budget": 128,
        "recent_window": 128,
        "max_new_tokens": 128,
        "temperature": 0.0,
        "top_p": 1.0,
    }
