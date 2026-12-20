"""Hybrid engine — Speculative Decoding + Dynamic KV-Cache Eviction.

This is the flagship configuration: the draft model accelerates decoding via
speculative verification while *both* models' KV caches are kept under a fixed
memory budget using attention-sink + heavy-hitter + recency eviction.

On long contexts this is where the two techniques compound:

* Speculative decoding reduces the *number* of target forward passes.
* KV eviction reduces the *size* of every forward pass (attention is
  ``O(seq_len)`` per token), directly attacking the quadratic bottleneck.

``HybridEngine`` is a thin, well-named wrapper over
:class:`SpeculativeEngine` with eviction enabled — all cache invariants,
rollback logic, and telemetry are inherited unchanged.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from .speculative import SpeculativeEngine
from .utils import (
    DEFAULT_DRAFT_MODEL,
    DEFAULT_TARGET_MODEL,
    GenerationResult,
)


class HybridEngine(SpeculativeEngine):
    """Speculative decoding with attention-based KV-cache eviction on both
    the draft and target models."""

    mode = "hybrid"

    def __init__(
        self,
        draft_model_id: str = DEFAULT_DRAFT_MODEL,
        target_model_id: str = DEFAULT_TARGET_MODEL,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float16,
        mock: bool = False,
        draft_k: int = 5,
        attn_implementation: Optional[str] = None,
        sink_size: int = 4,
        heavy_hitter_budget: int = 128,
        recent_window: int = 128,
    ) -> None:
        super().__init__(
            draft_model_id=draft_model_id,
            target_model_id=target_model_id,
            device=device,
            dtype=dtype,
            mock=mock,
            draft_k=draft_k,
            # Eviction requires attention weights -> force eager attention.
            attn_implementation=attn_implementation or "eager",
            enable_kv_eviction=True,
            sink_size=sink_size,
            heavy_hitter_budget=heavy_hitter_budget,
            recent_window=recent_window,
        )

    # ``generate`` is inherited; the result's ``mode`` is already "hybrid"
    # because ``target_kv`` is not None.
