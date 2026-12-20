"""Generate comparison charts from ``benchmarks/results.json``.

Produces one PNG per metric under ``benchmarks/figures/``:

* ``throughput.png``   — tokens/sec per mode
* ``ttft.png``         — time-to-first-token per mode
* ``vram.png``         — peak VRAM (GB) per mode
* ``acceptance.png``   — draft acceptance rate per mode
* ``perplexity.png``   — perplexity per mode (quality check)

Usage:  python benchmarks/plot_results.py [results.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / server-friendly
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"
FIG_DIR = Path(__file__).resolve().parent / "figures"


def _bar_chart(title, ylabel, values, modes, out_path, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    bars = ax.bar(modes, values, color=colors[: len(modes)])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("decoding mode")
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            fmt.format(v),
            ha="center", va="bottom", fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_PATH
    results = json.loads(path.read_text())
    modes_res = results.get("modes", {})
    if not modes_res:
        raise SystemExit("No mode results found in results.json")

    modes = list(modes_res.keys())
    agg = {m: modes_res[m].get("aggregate", {}) for m in modes}

    FIG_DIR.mkdir(exist_ok=True)

    _bar_chart(
        "Throughput", "tokens / second",
        [agg[m].get("mean_tokens_per_sec", 0) for m in modes],
        modes, FIG_DIR / "throughput.png", "{:.1f}",
    )
    _bar_chart(
        "Time To First Token", "seconds (lower is better)",
        [agg[m].get("mean_ttft_sec", 0) for m in modes],
        modes, FIG_DIR / "ttft.png", "{:.3f}",
    )
    _bar_chart(
        "Peak VRAM", "GB",
        [agg[m].get("mean_peak_vram_gb", 0) for m in modes],
        modes, FIG_DIR / "vram.png", "{:.2f}",
    )
    _bar_chart(
        "Draft Acceptance Rate", "fraction of draft tokens accepted",
        [agg[m].get("mean_draft_acceptance_rate", 0) for m in modes],
        modes, FIG_DIR / "acceptance.png", "{:.3f}",
    )

    ppls = []
    for m in modes:
        p = modes_res[m].get("perplexity")
        ppls.append(p if isinstance(p, (int, float)) else 0.0)
    if any(ppls):
        _bar_chart(
            "Perplexity (quality probe)", "perplexity (lower is better)",
            ppls, modes, FIG_DIR / "perplexity.png", "{:.2f}",
        )


if __name__ == "__main__":
    main()
