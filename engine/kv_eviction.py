"""Attention-based dynamic KV-cache eviction.

Motivated by StreamingLLM / H2O-style cache management, this module keeps only
the KV positions that matter during autoregressive decoding:

* **Attention sinks** — the first ``sink_size`` tokens, which attention heads
  overwhelmingly attend to regardless of content (empirical sink tokens).
* **Heavy hitters** — the ``heavy_hitter_budget`` middle positions with the
  highest *cumulative* attention score accumulated across all decode steps.
* **Recent window** — the last ``recent_window`` positions, preserving local
  coherence for the tokens the model is actively attending to.

The manager observes ``output_attentions=True`` tensors (which require the
eager attention implementation — SDPA does not return attention weights),
accumulates a per-position attention score, and — once the cache exceeds
``sink_size + heavy_hitter_budget + recent_window`` positions — compacts every
layer's ``past_key_values`` to the surviving indices in ascending order so
relative positional order is preserved.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import torch

from .utils import get_cache_len, select_cache_positions


class KVCacheManager:
    """Attention-aware KV-cache eviction policy.

    Parameters
    ----------
    sink_size:
        Number of initial (sink) positions always retained.
    heavy_hitter_budget:
        Number of middle positions retained by cumulative attention score.
    recent_window:
        Number of most-recent positions always retained.
    """

    def __init__(
        self,
        sink_size: int = 4,
        heavy_hitter_budget: int = 128,
        recent_window: int = 128,
    ) -> None:
        if min(sink_size, heavy_hitter_budget, recent_window) < 0:
            raise ValueError("Eviction budgets must be non-negative")
        self.sink_size = sink_size
        self.heavy_hitter_budget = heavy_hitter_budget
        self.recent_window = recent_window
        self.reset()

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def budget(self) -> int:
        """Maximum number of KV positions retained after eviction."""
        return self.sink_size + self.heavy_hitter_budget + self.recent_window

    @property
    def scores(self) -> Optional[torch.Tensor]:
        """Cumulative attention score per cache position (read-only view)."""
        return self._scores

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Clear accumulated scores (call at the start of each generation)."""
        self._scores: Optional[torch.Tensor] = None
        self._observations = 0

    # ------------------------------------------------------------------ #
    # Attention observation
    # ------------------------------------------------------------------ #

    def observe_attentions(self, attentions: Any) -> None:
        """Accumulate attention scores from one forward pass.

        ``attentions`` is the ``output_attentions`` tuple: one tensor per layer
        of shape ``(batch, heads, query_len, kv_len)``. We average over batch,
        heads, layers and query positions to obtain a single score per cached
        KV position — i.e. *how much each past token is attended to*.
        """
        if attentions is None:
            return
        # attentions may be a tuple of per-layer tensors or None entries.
        tensors = [a for a in attentions if a is not None]
        if not tensors:
            return

        # Average over (batch, heads, query) for each layer, then over layers.
        per_layer = []
        for a in tensors:
            # a: (B, H, Q, K) -> mean over B, H, Q -> (K,)
            per_layer.append(a.float().mean(dim=(0, 1, 2)))
        kv_scores = torch.stack(per_layer).mean(dim=0)  # (K,)
        k_len = int(kv_scores.shape[0])

        if self._scores is None or self._scores.shape[0] < k_len:
            # Grow (or initialise) the score vector; new tail positions start
            # at zero so they are not penalised before being observed.
            new = torch.zeros(k_len, device=kv_scores.device)
            if self._scores is not None:
                new[: self._scores.shape[0]] = self._scores.to(kv_scores.device)
            self._scores = new
        elif self._scores.shape[0] > k_len:
            # Cache was externally truncated; compact scores to match.
            self._scores = self._scores[:k_len]

        self._scores[:k_len] += kv_scores
        self._observations += 1

    # ------------------------------------------------------------------ #
    # Eviction
    # ------------------------------------------------------------------ #

    def keep_indices(self, seq_len: int) -> Optional[Sequence[int]]:
        """Compute the sorted indices of KV positions to retain.

        Returns ``None`` when eviction is not required (sequence still fits the
        budget). Otherwise returns ascending indices:
        ``[0..S) ∪ top-H middle ∪ (L-R..L)``.
        """
        if seq_len <= self.budget:
            return None
        if self._scores is None:
            # No attention data yet — degrade gracefully to sink + recency.
            middle: Sequence[int] = []
        else:
            n_scores = int(self._scores.shape[0])
            lo = self.sink_size
            hi = max(lo, seq_len - self.recent_window)
            if hi > lo and self.heavy_hitter_budget > 0:
                # Scores are indexed by cache position; clamp to observed range.
                score_region = self._scores[lo:hi]
                usable = min(len(score_region), hi - lo)
                if usable > 0:
                    region = score_region[:usable]
                    k = min(self.heavy_hitter_budget, usable)
                    top = torch.topk(region, k=k, largest=True).indices
                    middle = sorted((int(i) + lo for i in top.tolist()))
                else:
                    middle = []
            else:
                middle = []

        sinks = list(range(min(self.sink_size, seq_len)))
        recent_start = max(seq_len - self.recent_window, 0)
        recent = list(range(recent_start, seq_len))
        keep = sorted(set(sinks) | set(middle) | set(recent))
        return keep

    def evict_if_needed(self, past: Any) -> Tuple[Any, bool]:
        """Compact ``past`` when it exceeds the budget.

        Returns ``(past, evicted)``. ``DynamicCache`` objects are mutated in
        place and returned unchanged; legacy tuple caches are rebuilt, so the
        caller MUST use the returned object. Safe to call after every decoding
        step — it is a no-op while the cache fits the budget.
        """
        seq_len = get_cache_len(past)
        keep = self.keep_indices(seq_len)
        if keep is None:
            return past, False

        new_past = select_cache_positions(past, keep)
        # For DynamicCache the selection mutated layers in place; for the
        # legacy tuple format ``new_past`` is a fresh object the caller needs.

        # Compact scores to match the surviving positions.
        if self._scores is not None:
            dev = self._scores.device
            idx = torch.as_tensor(keep, dtype=torch.long, device=dev)
            self._scores = self._scores.index_select(0, idx)
        return new_past, True

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        return {
            "budget": self.budget,
            "sink_size": self.sink_size,
            "heavy_hitter_budget": self.heavy_hitter_budget,
            "recent_window": self.recent_window,
            "observations": self._observations,
            "tracked_positions": (
                int(self._scores.shape[0]) if self._scores is not None else 0
            ),
        }
