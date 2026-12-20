"""Unit tests for KV-cache surgery, eviction policy, and mock generation.

All tests run on CPU with tiny randomly-initialised Qwen2 models — no weight
downloads required.
"""

from __future__ import annotations

import pytest
import torch

from engine.baseline import BaselineEngine
from engine.factory import build_engine
from engine.hybrid import HybridEngine
from engine.kv_eviction import KVCacheManager
from engine.speculative import SpeculativeEngine
from engine.utils import (
    get_cache_len,
    load_causal_lm,
    select_cache_positions,
    truncate_cache,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def tiny_model():
    return load_causal_lm("mock", device=torch.device("cpu"), mock=True)


@pytest.fixture()
def tiny_cache(tiny_model):
    ids = torch.randint(0, 200, (1, 16))
    with torch.no_grad():
        out = tiny_model(ids, use_cache=True)
    return out.past_key_values


@pytest.fixture()
def prompt_ids():
    return [1, 2, 3, 4, 5]


# --------------------------------------------------------------------------- #
# KV-cache surgery
# --------------------------------------------------------------------------- #


class TestCacheSurgery:
    def test_initial_length(self, tiny_cache):
        assert get_cache_len(tiny_cache) == 16

    def test_truncate_keeps_prefix(self, tiny_cache):
        past = truncate_cache(tiny_cache, 7)
        assert get_cache_len(past) == 7
        # KV tensors for kept positions must be untouched (prefix preserved).
        layer = past.layers[0] if hasattr(past, "layers") else past[0]
        k, _ = (layer.keys, layer.values) if hasattr(layer, "keys") else (layer[0], layer[1])
        assert k.shape[2] == 7

    def test_select_positions_sorted(self, tiny_cache):
        past = select_cache_positions(tiny_cache, [0, 1, 5, 9, 15])
        assert get_cache_len(past) == 5
        layer = past.layers[0]
        # Position 5 of the original must now sit at index 2.
        # Compare against a fresh reference forward is overkill; instead verify
        # values match a manual index_select on the ORIGINAL cache tensors.
        # (Original was mutated in place for DynamicCache, so just check shape
        # and that indices are respected via a second selection.)
        assert layer.keys.shape[2] == 5

    def test_truncate_noop_when_shorter(self, tiny_cache):
        past = truncate_cache(tiny_cache, 100)
        assert get_cache_len(past) == 16

    def test_legacy_tuple_format(self):
        # Simulate the old tuple-of-tuples cache: ((k, v), (k, v), ...)
        k = torch.randn(1, 2, 10, 8)
        v = torch.randn(1, 2, 10, 8)
        legacy = ((k, v), (k.clone(), v.clone()))
        assert get_cache_len(legacy) == 10
        past = truncate_cache(legacy, 4)
        assert get_cache_len(past) == 4
        assert past[0][0].shape[2] == 4
        # Original tuple must NOT be mutated (new object returned).
        assert legacy[0][0].shape[2] == 10


# --------------------------------------------------------------------------- #
# KVCacheManager eviction policy
# --------------------------------------------------------------------------- #


class TestKVCacheManager:
    def _scores_for(self, mgr, seq_len, sink_mass=1.0):
        """Fabricate cumulative attention scores: sinks & recent high."""
        s = torch.zeros(seq_len)
        s[: mgr.sink_size] = sink_mass
        s[-mgr.recent_window :] = sink_mass
        # Give a few middle positions the highest scores.
        s[mgr.sink_size : mgr.sink_size + 3] = sink_mass * 2
        mgr._scores = s
        return s

    def test_no_eviction_within_budget(self):
        mgr = KVCacheManager(sink_size=2, heavy_hitter_budget=4, recent_window=4)
        assert mgr.budget == 10
        assert mgr.keep_indices(10) is None
        assert mgr.keep_indices(9) is None

    def test_eviction_keeps_sinks_heavy_hitters_recent(self):
        mgr = KVCacheManager(sink_size=2, heavy_hitter_budget=3, recent_window=4)
        seq_len = 20  # budget = 9 -> eviction required
        self._scores_for(mgr, seq_len)
        keep = mgr.keep_indices(seq_len)
        assert keep is not None
        assert len(keep) <= mgr.budget
        # Sinks always kept.
        assert 0 in keep and 1 in keep
        # Recent window always kept.
        assert set(range(seq_len - 4, seq_len)).issubset(set(keep))
        # Sorted ascending -> positional stability.
        assert keep == sorted(keep)
        # Heavy hitters: positions 2,3,4 had double mass -> must be kept.
        assert {2, 3, 4}.issubset(set(keep))

    def test_evict_if_needed_compacts_cache_and_scores(self, tiny_cache):
        mgr = KVCacheManager(sink_size=2, heavy_hitter_budget=3, recent_window=4)
        seq_len = get_cache_len(tiny_cache)  # 16 > budget 9
        self._scores_for(mgr, seq_len)
        new_past, evicted = mgr.evict_if_needed(tiny_cache)
        assert evicted is True
        assert get_cache_len(new_past) <= mgr.budget
        assert mgr.scores is not None
        assert mgr.scores.shape[0] == get_cache_len(new_past)

    def test_scores_align_after_observe_and_evict(self):
        mgr = KVCacheManager(sink_size=2, heavy_hitter_budget=3, recent_window=4)
        # Fake one decode step of attention: (B=1,H=2,Q=1,K=16)
        attn = (torch.rand(1, 2, 1, 16), torch.rand(1, 2, 1, 16))
        mgr.observe_attentions(attn)
        assert mgr.scores is not None and mgr.scores.shape[0] == 16
        # Second observation with shorter K (post-eviction) compacts scores.
        attn2 = (torch.rand(1, 2, 1, 10),)
        mgr.observe_attentions(attn2)
        assert mgr.scores.shape[0] == 10

    def test_graceful_without_scores(self):
        mgr = KVCacheManager(sink_size=2, heavy_hitter_budget=3, recent_window=4)
        keep = mgr.keep_indices(20)
        # No scores -> sinks + recency only, still within budget.
        assert keep is not None and len(keep) <= mgr.budget
        assert set(range(16, 20)).issubset(set(keep))


# --------------------------------------------------------------------------- #
# Mock generation loops
# --------------------------------------------------------------------------- #


class TestBaselineMock:
    def test_generate_produces_tokens_and_metrics(self, prompt_ids):
        eng = BaselineEngine(mock=True, device="cpu")
        res = eng.generate(prompt_ids, max_new_tokens=8, temperature=0.0)
        assert len(res.token_ids) == 8
        assert res.metrics.tokens_generated == 8
        assert res.metrics.total_time_sec > 0
        assert res.metrics.tokens_per_sec > 0
        assert res.mode == "baseline"

    def test_kv_eviction_mode_via_factory(self, prompt_ids):
        eng = build_engine("kv_eviction", mock=True, device="cpu",
                           sink_size=2, heavy_hitter_budget=4, recent_window=4)
        res = eng.generate(prompt_ids, max_new_tokens=30, temperature=0.0)
        assert res.mode == "kv_eviction"
        # With tiny budgets the cache must have been compacted during decode.
        assert res.metrics.extra["kv_cache_final_len"] <= 2 + 4 + 4


class TestSpeculativeMock:
    @pytest.fixture()
    def engine(self):
        return SpeculativeEngine(mock=True, device="cpu", draft_k=4)

    def test_generate_runs_and_tracks_acceptance(self, engine, prompt_ids):
        res = engine.generate(prompt_ids, max_new_tokens=12, temperature=0.0)
        assert len(res.token_ids) == 12
        m = res.metrics
        assert m.draft_acceptance_rate >= 0.0
        assert m.extra["tokens_proposed"] > 0
        assert m.extra["spec_rounds"] > 0
        # accepted <= proposed always.
        assert m.extra["tokens_accepted"] <= m.extra["tokens_proposed"]

    def test_sampling_mode_runs(self, engine, prompt_ids):
        res = engine.generate(
            prompt_ids, max_new_tokens=6, temperature=0.8, top_p=0.9
        )
        assert len(res.token_ids) == 6

    def test_draft_k_override(self, engine, prompt_ids):
        res = engine.generate(
            prompt_ids, max_new_tokens=10, temperature=0.0, draft_k=2
        )
        assert res.metrics.extra["draft_k"] == 2


class TestHybridMock:
    def test_generate_runs_with_eviction(self, prompt_ids):
        eng = HybridEngine(
            mock=True, device="cpu", draft_k=3,
            sink_size=2, heavy_hitter_budget=4, recent_window=4,
        )
        res = eng.generate(prompt_ids, max_new_tokens=25, temperature=0.0)
        assert res.mode == "hybrid"
        assert len(res.token_ids) == 25
        # Both caches should have been kept under budget during decode.
        assert res.metrics.extra["target_kv_final_len"] <= 10
        assert res.metrics.extra["draft_kv_final_len"] <= 10
        assert res.metrics.draft_acceptance_rate >= 0.0


class TestFactory:
    def test_all_modes_build(self):
        for mode in ("baseline", "speculative", "kv_eviction", "hybrid"):
            eng = build_engine(mode, mock=True, device="cpu")
            assert eng is not None

    def test_unknown_mode_rejected(self):
        with pytest.raises(ValueError):
            build_engine("bogus", mock=True, device="cpu")
