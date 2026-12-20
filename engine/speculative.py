"""Speculative decoding engine.

A small *draft* model proposes ``K`` candidate tokens autoregressively; the
large *target* model verifies all ``K`` proposals in a **single parallel
forward pass**. Accepted tokens are kept; on the first rejection the target's
own prediction is emitted as a *bonus* token. This yields the target model's
output distribution at a fraction of its autoregressive cost whenever the
draft guesses well (typical acceptance rates for Qwen2.5-0.5B → 3B are
~70-85 % per token on greedy decoding).

KV-cache correctness is the hard part, so this module is explicit about the
invariants:

* After the prompt pass, ``target_cache`` and ``draft_cache`` each contain all
  prompt positions, and ``target_logits`` / ``draft_logits`` hold the
  predictive distribution for the *next* sequence position.
* Each round the draft proposes ``K`` tokens, growing its cache by ``K``.
* The target verifies by consuming those same ``K`` tokens in one pass,
  growing its cache by ``K`` and producing ``K`` predictive distributions.
* On acceptance of ``a`` tokens plus one bonus token, BOTH caches are rolled
  back to ``prefix + a`` positions and the bonus token is then fed through
  both models so their caches and "next-position" logits stay in sync.

Greedy verification (``temperature=0``) accepts a draft token iff it equals
the target's argmax. For ``temperature>0`` we implement exact speculative
rejection sampling using the draft/target probability ratio.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from .kv_eviction import KVCacheManager
from .utils import (
    DEFAULT_DRAFT_MODEL,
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
    truncate_cache,
)


class SpeculativeEngine:
    """Draft-verify speculative decoder with explicit KV-cache rollback."""

    mode = "speculative"

    def __init__(
        self,
        draft_model_id: str = DEFAULT_DRAFT_MODEL,
        target_model_id: str = DEFAULT_TARGET_MODEL,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float16,
        mock: bool = False,
        draft_k: int = 5,
        attn_implementation: Optional[str] = None,
        enable_kv_eviction: bool = False,
        sink_size: int = 4,
        heavy_hitter_budget: int = 128,
        recent_window: int = 128,
    ) -> None:
        if isinstance(device, torch.device):
            self.device = device
        else:
            self.device = resolve_device(device or "auto")
        if self.device.type == "cpu" and dtype == torch.float16:
            dtype = torch.float32

        impl = attn_implementation or ("eager" if enable_kv_eviction else None)

        common = dict(dtype=dtype, mock=mock, attn_implementation=impl)
        self.draft = load_causal_lm(draft_model_id, self.device, **common)
        self.target = load_causal_lm(target_model_id, self.device, **common)

        # Tokenizers must match; prefer the target's, fall back to draft's.
        self.tokenizer = load_tokenizer(target_model_id, mock=mock)
        if self.tokenizer is None and not mock:
            self.tokenizer = load_tokenizer(draft_model_id, mock=False)

        self.draft_k = max(1, int(draft_k))
        self.eos_token_id = getattr(
            self.target.config, "eos_token_id", None
        )

        # Optional KV-cache eviction (used by the hybrid engine).
        self.target_kv: Optional[KVCacheManager] = None
        self.draft_kv: Optional[KVCacheManager] = None
        if enable_kv_eviction:
            self.target_kv = KVCacheManager(sink_size, heavy_hitter_budget, recent_window)
            self.draft_kv = KVCacheManager(sink_size, heavy_hitter_budget, recent_window)

    # ------------------------------------------------------------------ #
    # Low-level forward helpers
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _prefill(self, model: Any, ids: List[int]):
        """Run the prompt through ``model``; return (last_logits, cache)."""
        t = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = model(
            input_ids=t,
            use_cache=True,
            output_attentions=self._evicting(model),
        )
        return out.logits[0, -1].float(), out.past_key_values, out.attentions

    @torch.no_grad()
    def _step(self, model: Any, token_ids: Sequence[int], past: Any):
        """Feed ``token_ids`` (1-D list) through ``model`` with ``past`` cache."""
        t = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        out = model(
            input_ids=t,
            past_key_values=past,
            use_cache=True,
            output_attentions=self._evicting(model),
        )
        return out.logits[0].float(), out.past_key_values, out.attentions

    def _evicting(self, model: Any) -> bool:
        return (model is self.target and self.target_kv is not None) or (
            model is self.draft and self.draft_kv is not None
        )

    def _observe_and_evict(self, model: Any, past: Any, attn: Any):
        """Feed attention stats to the manager and evict if over budget."""
        mgr = self.target_kv if model is self.target else self.draft_kv
        if mgr is None:
            return past
        if attn is not None:
            mgr.observe_attentions(attn)
        new_past, _ = mgr.evict_if_needed(past)
        return new_past

    # ------------------------------------------------------------------ #
    # Draft proposal
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _draft_propose(
        self,
        draft_cache: Any,
        draft_logits: torch.Tensor,
        k: int,
        temperature: float,
        top_p: float,
        gen: torch.Generator,
    ) -> tuple[List[int], List[torch.Tensor], Any, torch.Tensor]:
        """Autoregressively propose ``k`` tokens with the draft model.

        Returns ``(tokens, logits_per_token, new_cache, next_logits)`` where
        ``logits_per_token[i]`` is the draft distribution that produced
        ``tokens[i]`` (needed for rejection sampling).
        """
        tokens: List[int] = []
        tok_logits: List[torch.Tensor] = []
        logits = draft_logits
        cache = draft_cache
        for _ in range(k):
            tok = sample_next_token(logits, temperature, top_p, gen)
            tokens.append(tok)
            tok_logits.append(logits)
            # Feed the proposed token so the cache contains all k positions.
            step_logits, cache, attn = self._step(self.draft, [tok], cache)
            cache = self._observe_and_evict(self.draft, cache, attn)
            logits = step_logits[-1]
        return tokens, tok_logits, cache, logits

    # ------------------------------------------------------------------ #
    # Verification
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _verify(
        self,
        target_cache: Any,
        target_logits: torch.Tensor,
        draft_tokens: List[int],
        draft_tok_logits: List[torch.Tensor],
        temperature: float,
        top_p: float,
        gen: torch.Generator,
    ) -> tuple[int, int, Any, torch.Tensor, int]:
        """Verify ``draft_tokens`` against the target in ONE parallel pass.

        Returns ``(n_accepted, bonus_token, new_target_cache,
        target_logits_for_next_pos, verify_forward_count)``.
        """
        k = len(draft_tokens)
        # One parallel forward over all k draft tokens.
        verify_logits, new_cache, attn = self._step(
            self.target, draft_tokens, target_cache
        )
        new_cache = self._observe_and_evict(self.target, new_cache, attn)

        # verify_logits[j] predicts the token AFTER draft_tokens[j];
        # verify_logits[k-1] is the bonus-position distribution.
        if temperature <= 0.0:
            accepted = 0
            bonus = -1
            # Check draft_tokens[0] against the stored next-position logits.
            first_pred = int(target_logits.argmax().item())
            if first_pred == draft_tokens[0]:
                accepted = 1
                # Check remaining tokens against verify_logits[0..k-2].
                for j in range(1, k):
                    pred = int(verify_logits[j - 1].argmax().item())
                    if pred == draft_tokens[j]:
                        accepted += 1
                    else:
                        bonus = pred
                        break
                if bonus == -1:
                    bonus = int(verify_logits[k - 1].argmax().item())
            else:
                bonus = first_pred
            return accepted, bonus, new_cache, verify_logits[k - 1], k

        # ---------------- Speculative rejection sampling (T > 0) -------- #
        accepted = 0
        bonus = -1
        bonus_dist = None
        for j in range(k):
            # Target distribution for the position of draft_tokens[j].
            t_logits = target_logits if j == 0 else verify_logits[j - 1]
            p_t = F.softmax(t_logits.float() / max(temperature, 1e-5), dim=-1)
            p_d = F.softmax(
                draft_tok_logits[j].float() / max(temperature, 1e-5), dim=-1
            )
            d_tok = draft_tokens[j]
            ratio = (p_t[d_tok] / p_d[d_tok].clamp_min(1e-9)).clamp(max=1.0)
            if torch.rand((), generator=gen) < ratio:
                accepted += 1
                continue
            # Reject: sample from the residual  norm(max(p_t - p_d, 0)).
            residual = (p_t - p_d).clamp_min(0.0)
            if residual.sum() <= 0:
                residual = p_t
            residual = residual / residual.sum()
            bonus = int(torch.multinomial(residual, 1, generator=gen).item())
            bonus_dist = residual
            break
        if bonus == -1:
            # All accepted — bonus ~ target's next-position distribution.
            bonus_dist = F.softmax(
                verify_logits[k - 1].float() / max(temperature, 1e-5), dim=-1
            )
            bonus = int(torch.multinomial(bonus_dist, 1, generator=gen).item())
        # Next-position logits for the following round: we will recompute them
        # after feeding the bonus token, so the returned logits are only a
        # fallback — return the last verify logits for safety.
        return accepted, bonus, new_cache, verify_logits[k - 1], k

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
        draft_k: Optional[int] = None,
        tokenizer: Any = None,
        input_ids: Optional[Sequence[int]] = None,
    ) -> GenerationResult:
        """Speculatively decode ``prompt``.

        See module docstring for the cache invariants maintained per round.
        """
        tok = tokenizer if tokenizer is not None else self.tokenizer
        ids = encode_prompt(tok, input_ids if input_ids is not None else prompt)
        if not ids:
            raise ValueError("Empty prompt")

        k = max(1, int(draft_k if draft_k is not None else self.draft_k))
        device = self.device
        reset_peak_vram(device)
        start = time.perf_counter()

        if self.target_kv is not None:
            self.target_kv.reset()
        if self.draft_kv is not None:
            self.draft_kv.reset()

        # ---- Prefill both models on the prompt -------------------------- #
        target_logits, t_cache, t_attn = self._prefill(self.target, ids)
        t_cache = self._observe_and_evict(self.target, t_cache, t_attn)
        draft_logits, d_cache, d_attn = self._prefill(self.draft, ids)
        d_cache = self._observe_and_evict(self.draft, d_cache, d_attn)

        generated: List[int] = []
        ttft = 0.0
        total_proposed = 0
        total_accepted = 0
        rounds = 0
        gen = torch.Generator(device=self.device.type)
        eos_ids = self.eos_token_id
        if eos_ids is None:
            eos_ids = set()
        elif isinstance(eos_ids, int):
            eos_ids = {eos_ids}
        else:
            eos_ids = set(eos_ids)

        while len(generated) < max_new_tokens:
            # 1) Draft proposes k tokens (grows draft cache by k). ---------- #
            d_tokens, d_tok_logits, d_cache, _ = self._draft_propose(
                d_cache, draft_logits, k, temperature, top_p, gen
            )
            total_proposed += k

            # 2) Target verifies all k in ONE parallel pass (grows target
            #    cache by k) and yields (n_accepted, bonus_token). --------- #
            accepted, bonus, t_cache, _, _ = self._verify(
                t_cache, target_logits, d_tokens, d_tok_logits,
                temperature, top_p, gen,
            )
            # Feed the bonus token through the target NOW so its logits are
            # fresh; _verify returns pre-bonus logits which we discard.
            total_accepted += accepted
            rounds += 1

            # Emit accepted draft tokens (capped by remaining budget). ------ #
            room = max_new_tokens - len(generated)
            emit = d_tokens[: min(accepted, room)]
            generated.extend(emit)
            if any(t in eos_ids for t in emit):
                break
            if len(generated) >= max_new_tokens:
                break

            # 3) Roll BOTH caches back by dropping the last (k - accepted)
            #    positions — i.e. the rejected suffix of the draft proposals
            #    (accepted tokens are always a prefix). Using each cache's own
            #    length keeps this correct even if eviction fired mid-round.
            #    Then feed the bonus token so caches and next-position logits
            #    resynchronise for the next round. ------------------------- #
            t_cache = truncate_cache(t_cache, get_cache_len(t_cache) - (k - accepted))
            d_cache = truncate_cache(d_cache, get_cache_len(d_cache) - (k - accepted))

            # Bonus token becomes the next sequence token for both models.
            b_logits, t_cache, b_attn = self._step(self.target, [bonus], t_cache)
            t_cache = self._observe_and_evict(self.target, t_cache, b_attn)
            target_logits = b_logits[-1]

            db_logits, d_cache, db_attn = self._step(self.draft, [bonus], d_cache)
            d_cache = self._observe_and_evict(self.draft, d_cache, db_attn)
            draft_logits = db_logits[-1]

            generated.append(bonus)
            if bonus in eos_ids:
                break

            if ttft == 0.0 and generated:
                sync(device)
                ttft = time.perf_counter() - start

        sync(device)
        total = time.perf_counter() - start
        n = len(generated)
        metrics = RunMetrics(
            tokens_generated=n,
            ttft_sec=ttft if ttft else total,
            total_time_sec=total,
            tokens_per_sec=(n / total) if total > 0 else 0.0,
            peak_vram_gb=(
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda" else 0.0
            ),
            draft_acceptance_rate=(
                total_accepted / total_proposed if total_proposed else 0.0
            ),
            avg_accepted_tokens_per_step=(
                total_accepted / rounds if rounds else 0.0
            ),
        )
        metrics.extra.update(
            {
                "draft_k": k,
                "spec_rounds": rounds,
                "tokens_proposed": total_proposed,
                "tokens_accepted": total_accepted,
            }
        )
        if self.target_kv is not None:
            metrics.extra["target_kv_final_len"] = get_cache_len(t_cache)
        if self.draft_kv is not None:
            metrics.extra["draft_kv_final_len"] = get_cache_len(d_cache)

        return GenerationResult(
            token_ids=generated,
            text=decode_ids(tok, generated),
            metrics=metrics,
            mode="hybrid" if self.target_kv is not None else self.mode,
        )
