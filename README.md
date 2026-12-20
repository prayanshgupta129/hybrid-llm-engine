# hybrid-llm-engine

A production-grade, custom **PyTorch LLM inference engine** that combines two
complementary decode-time optimizations — with **no `model.generate()`
anywhere**. Every token is produced by an explicit forward pass, giving full
control over KV-cache manipulation, rollback, and attention extraction.

```
                        ┌────────────────────────────────────────────┐
                        │            hybrid-llm-engine               │
                        │                                            │
   prompt ──► tokenize ─┼──► ┌──────────┐   proposes K tokens        │
                        │    │  DRAFT   │ ──────────────────────┐    │
                        │    │ 0.5B LLM │                       │    │
                        │    └──────────┘                       ▼    │
                        │                            ┌────────────────┐│
                        │   KV-cache surgery ◄───────│    TARGET      ││
                        │   (rollback + eviction)    │ 3B / 7B LLM    ││
                        │                            └────────────────┘│
                        │                                     │          │
                        │              accept a tokens ──► emit a+1     │
                        └────────────────────────────────────────────┘
```

## The two techniques

### 1. Speculative Decoding (`engine/speculative.py`)

A small **draft** model (`Qwen/Qwen2.5-0.5B-Instruct`) proposes `K` tokens
autoregressively. The large **target** model (`Qwen/Qwen2.5-3B-Instruct`,
swappable to `Qwen2.5-7B-Instruct`) verifies **all K proposals in a single
parallel forward pass**:

* **Greedy verification** (`temperature=0`): accept draft tokens while they
  equal the target's argmax; on first mismatch emit the target's prediction
  as a *bonus* token.
* **Rejection sampling** (`temperature>0`): exact speculative sampling using
  `min(1, p_target / p_draft)` acceptance and residual-distribution bonus.
* **KV-cache rollback**: on accepting `a < K` tokens, both draft and target
  `past_key_values` are truncated to `prefix + a` positions (works with
  `DynamicCache` and legacy tuple formats), then the bonus token is fed
  through both models so caches and next-position logits resynchronise.

Typical result: ~2-3x decode speedup when draft acceptance is ~70%+.

### 2. Attention-Based KV-Cache Eviction (`engine/kv_eviction.py`)

Long sequences make every forward pass `O(seq_len)`. The
`KVCacheManager(sink_size, heavy_hitter_budget, recent_window)` retains only:

| Region | Size | Why |
|---|---|---|
| **Attention sinks** | first `S` tokens | Empirical sink tokens soak up attention mass regardless of content (StreamingLLM) |
| **Heavy hitters** | top-`H` middle tokens by *cumulative* attention | Tokens the model keeps attending back to (H2O) |
| **Recent window** | last `R` tokens | Local coherence for the active context |

Attention scores are accumulated per position across decode steps via
`output_attentions=True` (the engine forces `eager` attention since SDPA
doesn't return weights). Once the cache exceeds `S + H + R`, all layers are
compacted to the surviving indices **in ascending order**, preserving
positional stability for RoPE.

### 3. Hybrid (`engine/hybrid.py`)

Speculative decoding + KV eviction on **both** models — the techniques
compound: fewer target passes *and* smaller passes.

## Repository layout

```
hybrid-llm-engine/
├── engine/
│   ├── __init__.py          # public API exports
│   ├── utils.py             # model loading, cache surgery, sampling, metrics
│   ├── baseline.py          # custom greedy/sampling loop (target only)
│   ├── speculative.py       # draft+verify decoding with KV rollback
│   ├── kv_eviction.py       # sink + heavy-hitter + recency eviction
│   ├── hybrid.py            # speculative + eviction combined
│   ├── factory.py           # build any mode from one config
│   └── __main__.py          # CLI: python -m engine --mode hybrid ...
├── benchmarks/
│   ├── run_bench.py         # baseline vs spec vs kv-evict vs hybrid + PPL probe
│   └── plot_results.py      # PNG charts from results.json
├── api/
│   └── server.py            # FastAPI + SSE streaming + telemetry
├── tests/
│   └── test_engine.py       # 18 unit tests (cache surgery, eviction, mock decode)
├── requirements.txt
├── Dockerfile
└── README.md
```

## Modes

| `mode` | What it does |
|---|---|
| `baseline` | Standard autoregressive decoding, full KV cache |
| `speculative` | Draft proposes K → target verifies in 1 pass |
| `kv_eviction` | Baseline + attention-based cache eviction |
| `hybrid` | Speculative + eviction on both models |

## Setup

```bash
pip install -r requirements.txt
```

### Mock / CPU mode (no downloads — for tests & CI)

```bash
python -m engine --mode hybrid --mock --prompt "Hello" --max-new-tokens 32
python -m pytest tests/ -q
```

`--mock` instantiates tiny randomly-initialised Qwen2 models (~1M params), so
the entire engine — cache rollback, eviction, verification — runs in seconds.

### Real models on a free T4 (Google Colab / Kaggle)

The default pair fits comfortably in FP16 on a 16 GB T4:

| Model | Params | VRAM (FP16, incl. KV) |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` (draft) | 0.5B | ~1.5 GB |
| `Qwen/Qwen2.5-3B-Instruct` (target) | 3B | ~7-9 GB |

Colab:

```python
# Cell 1 — clone & install
!git clone https://github.com/<you>/hybrid-llm-engine.git
%cd hybrid-llm-engine
!pip install -r requirements.txt

# Cell 2 — benchmark all four modes (Runtime -> Change runtime -> T4 GPU)
!python benchmarks/run_bench.py --device cuda --max-new-tokens 128

# Cell 2b — long-context run: ~2k-token prompt forces KV eviction past its
# 260-token budget so VRAM savings vs baseline become visible
!python benchmarks/run_bench.py --device cuda --max-new-tokens 128 --long-context

# Cell 3 — plot
!python benchmarks/plot_results.py
```

Kaggle (GPU T4, in a notebook cell):

```bash
pip install -r requirements.txt
python benchmarks/run_bench.py --device cuda --max-new-tokens 128
python benchmarks/run_bench.py --device cuda --max-new-tokens 128 --long-context
python benchmarks/plot_results.py
```

Docker:

```bash
docker build -t hybrid-llm-engine .
docker run --gpus all hybrid-llm-engine \
    python benchmarks/run_bench.py --device cuda
# or serve the API:
docker run -p 8000:8000 --gpus all -e HLE_MOCK=0 hybrid-llm-engine
```

## Benchmark results

Run `python benchmarks/run_bench.py` then fill in:

| Mode | tok/s | Speedup (x) | TTFT (s) | Peak VRAM (GB) | VRAM Saved (%) | Accept Rate | Perplexity |
|---|---|---|---|---|---|---|---|
| baseline | | 1.00x | | | 0.0% | — | |
| speculative | | | | | | | |
| kv_eviction | | | | | | — | |
| hybrid | | | | | | | |

Charts are written to `benchmarks/figures/*.png` by `plot_results.py`
(throughput, TTFT, VRAM, acceptance rate, perplexity).

> **Tip:** on short prompts KV eviction rarely fires (the default budget is
> 260 tokens). Pass `--long-context` to benchmark a ~2k-token prompt where
> eviction actually engages and VRAM savings vs baseline are measurable.

### Honest systems trade-offs

These results are real, but they come with caveats worth understanding:

* **Eager-attention overhead.** `kv_eviction` and `hybrid` modes set
  `attn_implementation="eager"` because `output_attentions=True` is required
  to score KV positions — SDPA does not return attention weights. Eager
  attention materialises the full `(heads, q, kv)` score matrix, which is
  slower and more memory-hungry than the fused SDPA kernel, *especially on
  long sequences*. Expect `kv_eviction`-only throughput to be **at or below**
  baseline on short contexts; its win is bounded VRAM, not speed.
* **Draft/target size ratio.** Speculative decoding only pays off when the
  draft is *much* cheaper per token than the target *and* its proposals are
  accepted. 0.5B→3B is a ~6x parameter ratio with typically ~70-85% greedy
  acceptance — good. Pushing the target to 7B improves the ratio but also
  raises the verification-pass cost; pushing the draft to 1.5B+ erodes it.
  Tune `--draft-k`: larger K means fewer verification rounds but more wasted
  compute on rejection.
* **Eviction quality cost.** Aggressive budgets (`--heavy-hitter-budget`,
  `--recent-window`) trade perplexity for memory. The benchmark's
  perplexity probe quantifies this — expect a small rise on long documents,
  near-zero on short ones.
* **Speculative + eviction interaction.** In `hybrid` mode the draft cache is
  evicted too, so draft proposals degrade slightly on very long contexts;
  acceptance rate may dip vs pure `speculative`. This is the honest
  three-way trade: speed vs memory vs quality.

## API

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

* `GET /health` — liveness
* `GET /modes` — supported modes + defaults
* `POST /generate` — SSE stream (`token` events → final `telemetry` event)

```bash
curl -N -X POST localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"mode":"hybrid","prompt":"Explain KV-cache eviction.","max_new_tokens":64}'
```

Set `HLE_MOCK=1` to serve the tiny mock models without downloads.

## Configuration

Everything is swappable via CLI flags / API / `engine.factory.build_engine`:

| Flag | Default | Notes |
|---|---|---|
| `--draft-model` | `Qwen/Qwen2.5-0.5B-Instruct` | must share target's tokenizer |
| `--target-model` | `Qwen/Qwen2.5-3B-Instruct` | swap to `Qwen2.5-7B-Instruct` for more quality |
| `--draft-k` | `5` | proposals per verification step |
| `--sink-size` | `4` | attention-sink positions kept |
| `--heavy-hitter-budget` | `128` | top-attention middle positions kept |
| `--recent-window` | `128` | trailing positions kept |
| `--long-context` | off | bench a ~2k-token prompt so eviction fires |
| `--mock` | off | tiny random models for tests/CI |

## Telemetry

Every `generate()` returns a `GenerationResult` with `RunMetrics`:

`tokens_generated`, `ttft_sec`, `total_time_sec`, `tokens_per_sec`,
`peak_vram_gb`, `draft_acceptance_rate`, `avg_accepted_tokens_per_step`,
plus KV-cache extras (`spec_rounds`, `tokens_proposed/accepted`,
`*_kv_final_len`). CUDA timings use `torch.cuda.synchronize()`.

## Tests

```bash
python -m pytest tests/ -q
```

18 tests covering: DynamicCache & legacy-tuple slicing/rollback, eviction
budget enforcement (sinks + heavy hitters + recency), score compaction after
eviction, and full mock generation loops for all four modes.
