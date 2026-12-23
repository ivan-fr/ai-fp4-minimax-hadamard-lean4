#!/usr/bin/env python3
"""Generate publication-grade Figure 5 from data/blackwell_gpt_fp4_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = json.loads((REPO / "data" / "blackwell_gpt_fp4_results.json").read_text(encoding="utf-8"))
OUT = REPO / "paper" / "fig5_blackwell_fineweb_gpt.pdf"


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.3,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.65), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): FineWeb-10B 53M GPT Validation Loss Curves (Steps 100..800)
    tr = DATA["training_results"]
    styles = [
        ("BF16 Baseline", "#111827", "--", 1.9, "BF16 (5.408)"),
        ("NVFP4-Max6", "#d97706", "-", 1.7, "NVFP4-Max6 (5.407)"),
        ("NVFP4-QuadAnchor + H16", "#047857", "-", 2.1, "QuadAnchor+H16 (5.428)"),
        ("MXFP4-OCP + H32", "#2563eb", "-", 1.6, "MXFP4+H32 (5.446)"),
        ("NVFP4-QuadAnchor", "#10b981", "-.", 1.5, "QuadAnchor (5.453)"),
        ("NVFP4-4/6 (MIT)", "#7c3aed", ":", 1.6, "NVFP4-4/6 (5.456)"),
        ("MXFP4-OCP v1.0", "#dc2626", "-", 1.7, "MXFP4-OCP (5.561)"),
    ]
    for key, col, ls, lw, lbl in styles:
        r = tr[key]
        xs = np.array(r["eval_steps"][1:])  # steps 100..800
        ys = np.array(r["val_losses"][1:])
        ax1.plot(xs, ys, color=col, ls=ls, lw=lw, label=lbl)

    ax1.set_xlabel("Training Step (32,768 FineWeb Tokens / Step)")
    ax1.set_ylabel("FineWeb-10B Validation Loss (nats)")
    ax1.set_title("(a) 53M Modern GPT Pretraining (26.2M tok/run)")
    ax1.set_xlim(95, 815)
    ax1.set_ylim(5.36, 6.98)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93)

    # Panel (b): Real Trained-GPT Weights & Live Activations SQNR (dB)
    audit = DATA["real_gpt_sqnr_audit"]
    order = [
        ("mxfp4_ocp", "MXFP4\nOCP"),
        ("mxfp4_ocp+H", "MXFP4\n+H32"),
        ("nvfp4_max6", "NVFP4\nMax6"),
        ("nvfp4_4over6", "NVFP4\n4/6"),
        ("nvfp4_quad_anchor", "Quad\nAnchor"),
        ("nvfp4_quad_anchor+H", "Quad\n+H16"),
    ]
    w_vals = [audit["weights_sqnr_db"][k] for k, _ in order]
    a_vals = [audit["activations_sqnr_db"][k] for k, _ in order]
    xpos = np.arange(len(order))
    bw = 0.36
    ax2.bar(xpos - bw / 2, w_vals, bw, label="Real GPT Weights", color="#1d4ed8", edgecolor="#111827", lw=0.45)
    ax2.bar(xpos + bw / 2, a_vals, bw, label="Real GPT Activations", color="#059669", edgecolor="#111827", lw=0.45)

    for i, (wv, av) in enumerate(zip(w_vals, a_vals)):
        ax2.text(i - bw / 2, wv + 0.12, f"{wv:.1f}", ha="center", va="bottom", fontsize=6.6, color="#1e3a8a")
        ax2.text(i + bw / 2, av + 0.12, f"{av:.1f}", ha="center", va="bottom", fontsize=6.6, color="#065f46")

    ax2.set_xticks(xpos)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
    ax2.set_ylabel("Measured SQNR (dB)")
    ax2.set_ylim(16.0, 23.0)
    ax2.set_title("(b) Real Trained-GPT Weights & Activations")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93)

    fig.suptitle("NVIDIA RTX PRO 6000 Blackwell FineWeb-10B 53M GPT Benchmark (Pinned Rev. 889765ea)", fontsize=9.8)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(OUT)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
