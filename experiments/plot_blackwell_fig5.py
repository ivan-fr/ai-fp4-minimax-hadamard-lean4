#!/usr/bin/env python3
"""Generate publication-grade Figure 5 from data/blackwell_gpt_fp4_multiseed_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = json.loads((REPO / "data" / "blackwell_gpt_fp4_multiseed_results.json").read_text(encoding="utf-8"))
OUT = REPO / "paper" / "fig5_blackwell_fineweb_gpt.pdf"


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.75), gridspec_kw={"width_ratios": [1.14, 1.06]})

    # Panel (a): 3-Seed Mean +- 1 Std FineWeb-10B 53M GPT Validation Loss Curves (Steps 100..800)
    ms = DATA["multi_seed_summary"]
    styles = [
        ("NVFP4-QuadAnchor", "#047857", "-", 2.0, "QuadAnchor guard."),
        ("BF16 Baseline", "#111827", "--", 1.8, "BF16"),
        ("NVFP4-QuadAnchor + H16", "#10b981", "-.", 1.5, "QuadAnchor+H16"),
        ("MXFP4-OCP + H32", "#2563eb", "-", 1.5, "MXFP4+H32"),
        ("NVFP4-Max6", "#d97706", "-", 1.5, "NVFP4-Max6"),
        ("NVFP4-4/6 (MIT)", "#7c3aed", ":", 1.5, "NVFP4-4/6"),
        ("NVFP4-Max6 + H16", "#ea580c", ":", 1.4, "NVFP4-Max6+H16"),
        ("MXFP4-OCP v1.0", "#dc2626", "-", 1.7, "MXFP4-OCP"),
    ]
    for key, col, ls, lw, short_lbl in styles:
        per = ms[key]["per_seed"]
        xs = np.array(per[0]["eval_steps"][1:])
        mat = np.array([r["val_losses"][1:] for r in per], dtype=float)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0, ddof=1)
        lbl = f"{short_lbl} ({ms[key]['val_loss_mean']:.3f}±{ms[key]['val_loss_std']:.3f})"
        ax1.plot(xs, mean, color=col, ls=ls, lw=lw, label=lbl)
        if key in ("NVFP4-QuadAnchor", "NVFP4-Max6", "MXFP4-OCP v1.0"):
            ax1.fill_between(xs, mean - std, mean + std, color=col, alpha=0.12)

    ax1.set_xlabel("Training Step (32,768 FineWeb Tokens / Step)")
    ax1.set_ylabel("FineWeb-10B Validation Loss (nats)")
    ax1.set_title("(a) 3-Seed 53M GPT (Guarded QuadAnchor)")
    ax1.set_xlim(95, 815)
    ax1.set_ylim(5.38, 6.98)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93)

    # Panel (b): Real Trained-GPT Weights & Live Activations SQNR (dB), incl. MXFP4-Minimax
    audit = DATA["real_gpt_sqnr_audit"]
    order = [
        ("mxfp4_minimax", "MXFP4\nMinimax"),
        ("mxfp4_ocp", "MXFP4\nOCP"),
        ("mxfp4_ocp+H", "MXFP4\n+H32"),
        ("nvfp4_max6", "NVFP4\nMax6"),
        ("nvfp4_4over6", "NVFP4\n4/6"),
        ("nvfp4_quad_anchor", "Quad\n(guard)"),
        ("nvfp4_quad_anchor+H", "Quad\n+H16"),
    ]
    w_vals = [audit["weights_sqnr_db"][k] for k, _ in order]
    a_vals = [audit["activations_sqnr_db"][k] for k, _ in order]
    xpos = np.arange(len(order))
    bw = 0.37
    ax2.bar(xpos - bw / 2, w_vals, bw, label="Real GPT Weights", color="#1d4ed8", edgecolor="#111827", lw=0.45)
    ax2.bar(xpos + bw / 2, a_vals, bw, label="Real GPT Activations", color="#059669", edgecolor="#111827", lw=0.45)

    for i, (wv, av) in enumerate(zip(w_vals, a_vals)):
        ax2.text(i - bw / 2, wv + 0.12, f"{wv:.1f}", ha="center", va="bottom", fontsize=6.2, color="#1e3a8a")
        ax2.text(i + bw / 2, av + 0.12, f"{av:.1f}", ha="center", va="bottom", fontsize=6.2, color="#065f46")

    ax2.set_xticks(xpos)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=7.0)
    ax2.set_ylabel("Measured SQNR (dB)")
    ax2.set_ylim(15.5, 23.0)
    ax2.set_title("(b) Real GPT Weights & Activations SQNR")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93)

    fig.suptitle("NVIDIA RTX PRO 6000 Blackwell FineWeb-10B 53M GPT (3 Seeds, Pinned Rev. 889765ea)", fontsize=9.6)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(OUT)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
