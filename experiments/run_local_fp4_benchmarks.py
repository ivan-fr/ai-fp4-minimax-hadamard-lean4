#!/usr/bin/env python3
"""Self-Contained Reproducible NumPy FP4 Emulation, SNR Threshold & Neural LM Benchmark.

Runs locally with only NumPy + Matplotlib (zero GPU required, deterministic pinned seeds)
and generates:
  - data/fp4_empirical_results.json
  - paper/fig1_minimax_landscape.pdf
  - paper/fig2_hadamard_sqnr_comparison.pdf
  - paper/fig3_snr_sqrt3_deadzone.pdf
  - paper/fig4_fp4_neural_training.pdf
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PAPER_DIR = REPO_ROOT / "paper"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PAPER_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Exact Hardware Scale Tables (FP8 E4M3FN 126 scales & OCP UE8M0) + Hadamard
# ==============================================================================

def build_e4m3fn_table() -> np.ndarray:
    vals = []
    for c in range(1, 127):
        exp = c // 8
        mant = c % 8
        if exp == 0:
            v = mant / 512.0
        elif exp < 10:
            v = (8 + mant) / float(1 << (10 - exp))
        else:
            v = float((8 + mant) * (1 << (exp - 10)))
        vals.append(v)
    return np.array(vals, dtype=np.float64)


def _popcount(n: int) -> int:
    c = 0
    while n:
        n &= n - 1
        c += 1
    return c


def build_hadamard(B: int) -> np.ndarray:
    H = np.empty((B, B), dtype=np.float64)
    scale = 1.0 / math.sqrt(B)
    for i in range(B):
        for j in range(B):
            H[i, j] = -scale if (_popcount(i & j) & 1) else scale
    return H


E4M3_TABLE = build_e4m3fn_table()
H16 = build_hadamard(16)
H32 = build_hadamard(32)
E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
NORMAL_E4M3_MIN_PEAK = 73.0 / 1152.0  # (73/18) * s_E4M3FN(8) = (73/18) * (1/64)
NORMAL_E4M3_MAX_PEAK = 2044.0         # (73/16) * s_E4M3FN(126) = (73/16) * 448


def round_to_e4m3fn(s: np.ndarray, mode: str = "rne") -> np.ndarray:
    """Exact projection onto the 126 positive finite FP8 E4M3FN scales (codes 1..126).

    Note: E4M3_TABLE[idx] corresponds to bit code `c = idx + 1`, so IEEE/NVIDIA
    ties-to-even-code selects `hi` on exact ties iff `(idx_hi + 1) % 2 == 0`.
    """
    s_c = np.clip(s, E4M3_TABLE[0], E4M3_TABLE[-1])
    idx_hi = np.clip(np.searchsorted(E4M3_TABLE, s_c, side="left"), 0, len(E4M3_TABLE) - 1)
    if mode == "ceil":
        return E4M3_TABLE[idx_hi]
    idx_lo = np.maximum(idx_hi - 1, 0)
    lo = E4M3_TABLE[idx_lo]
    hi = E4M3_TABLE[idx_hi]
    d_lo = np.abs(s_c - lo)
    d_hi = np.abs(hi - s_c)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (((idx_hi + 1) % 2) == 0))
    return np.where(choose_hi, hi, lo)


def self_check_e4m3fn_rne() -> None:
    """Verify all 125 midpoints between positive E4M3FN scales match NVIDIA tie-to-even-code."""
    mid = 0.5 * (E4M3_TABLE[1:] + E4M3_TABLE[:-1])
    expected = np.where((np.arange(2, 127) % 2) == 0, E4M3_TABLE[1:], E4M3_TABLE[:-1])
    got = round_to_e4m3fn(mid, mode="rne")
    wrong = int(np.count_nonzero(got != expected))
    assert wrong == 0, f"E4M3FN RNE tie-to-even failed on {wrong}/125 midpoints!"


def round_to_ue8m0(s: np.ndarray, mode: str = "ocp") -> np.ndarray:
    s_c = np.clip(s, 2.0 ** -127, 2.0 ** 127)
    l2 = np.log2(s_c)
    if mode == "ocp":
        exp = np.floor(l2)
    elif mode == "ceil":
        exp = np.ceil(l2)
    else:
        exp = np.round(l2)
    return np.power(2.0, np.clip(exp, -127.0, 127.0))


def quantize_e2m1_rne(u: np.ndarray) -> np.ndarray:
    t = np.abs(u)
    q = np.where(
        t <= 0.25, 0.0,
        np.where(
            t < 0.75, 0.5,
            np.where(
                t <= 1.25, 1.0,
                np.where(
                    t < 1.75, 1.5,
                    np.where(
                        t <= 2.5, 2.0,
                        np.where(
                            t < 3.5, 3.0,
                            np.where(t <= 5.0, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    return np.sign(u) * q


def quantize_e2m1_sr(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t = np.clip(np.abs(u), 0.0, 6.0)
    idx_hi = np.clip(np.searchsorted(E2M1_LEVELS, t, side="left"), 1, len(E2M1_LEVELS) - 1)
    lo = E2M1_LEVELS[idx_hi - 1]
    hi = E2M1_LEVELS[idx_hi]
    prob = np.clip((t - lo) / np.maximum(hi - lo, 1e-15), 0.0, 1.0)
    q = np.where(rng.random(t.shape) < prob, hi, lo)
    return np.sign(u) * q


def exact_sr_variance_e2m1(u: np.ndarray) -> np.ndarray:
    """Exact analytic per-coordinate SR variance (x-a)*(b-x) on non-clipping |u| <= 6."""
    t = np.clip(np.abs(u), 0.0, 6.0)
    idx_hi = np.clip(np.searchsorted(E2M1_LEVELS, t, side="left"), 1, len(E2M1_LEVELS) - 1)
    lo = E2M1_LEVELS[idx_hi - 1]
    hi = E2M1_LEVELS[idx_hi]
    return np.maximum((t - lo) * (hi - t), 0.0)


def quantize_blocks(
    x: np.ndarray,
    scheme: str,
    use_hadamard: bool = False,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
    rng_had: np.random.Generator | None = None,
) -> np.ndarray:
    if scheme == "fp32_baseline":
        return x.copy()
    orig_dtype = x.dtype
    orig_shape = x.shape
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    B = 32 if scheme.startswith("mxfp4") else 16
    pad = (B - (flat.size % B)) % B
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, B)

    if use_hadamard:
        had_gen = rng_had if rng_had is not None else rng
        assert had_gen is not None
        H = H32 if B == 32 else H16
        signs = had_gen.choice((-1.0, 1.0), size=blocks.shape)
        blocks_rot = (blocks * signs) @ H.T
    else:
        signs = None
        blocks_rot = blocks

    # Authentic NVIDIA Blackwell NVFP4 two-level FP32 global tensor scale:
    # maps tensor amax to 448 * 4 = 1792 (guaranteeing zero E4M3FN overflow even at L=4 ceil).
    # Note: individual blocks satisfy Theorem 3d's 9/73 bound whenever their normalized peak
    # lies in the normal E4M3FN domain M_norm in [73/1152, 2044].
    is_nvfp4 = scheme.startswith("nvfp4")
    if is_nvfp4:
        tensor_amax = float(np.max(np.abs(blocks_rot)))
        global_scale = max(tensor_amax / (448.0 * 4.0), 1e-30)
        blocks_work = blocks_rot / global_scale
    else:
        global_scale = 1.0
        blocks_work = blocks_rot

    M = np.maximum(np.max(np.abs(blocks_work), axis=-1, keepdims=True), 1e-12)
    qfn = (lambda u: quantize_e2m1_sr(u, rng)) if stochastic else quantize_e2m1_rne

    if scheme == "mxfp4_ocp":
        # Note: OCP v1.0 uses floor (L in [4, 8)), so values > 6*s clip in backward SR.
        s = round_to_ue8m0(M / 4.0, mode="ocp")
        q = qfn(blocks_work / s) * s
    elif scheme == "mxfp4_minimax":
        s = round_to_ue8m0(M / 5.0, mode="ceil")
        q = qfn(blocks_work / s) * s
    elif scheme == "nvfp4_max6":
        # Aligned with eval_fineweb_fp4_gpt.py: non-clipping ceil-6 in backward SR
        # so unbiasedness Theorem 6(1) holds strictly; RNE-6 in forward pass.
        s = round_to_e4m3fn(M / 6.0, mode="ceil" if stochastic else "rne")
        q = qfn(blocks_work / s) * s
    elif scheme == "nvfp4_minimax":
        s = round_to_e4m3fn(M / (73.0 / 16.0), mode="ceil")
        q = qfn(blocks_work / s) * s
    elif scheme == "nvfp4_4over6":
        if stochastic:
            s4_nc = round_to_e4m3fn(M / 4.0, mode="ceil")
            s6_nc = round_to_e4m3fn(M / 6.0, mode="ceil")
            var4 = np.mean(exact_sr_variance_e2m1(blocks_work / s4_nc) * (s4_nc ** 2), axis=-1, keepdims=True)
            var6 = np.mean(exact_sr_variance_e2m1(blocks_work / s6_nc) * (s6_nc ** 2), axis=-1, keepdims=True)
            best_s = np.where(var4 < var6, s4_nc, s6_nc)
            q = quantize_e2m1_sr(blocks_work / best_s, rng) * best_s
        else:
            s4 = round_to_e4m3fn(M / 4.0, mode="rne")
            s6 = round_to_e4m3fn(M / 6.0, mode="rne")
            q4 = quantize_e2m1_rne(blocks_work / s4) * s4
            q6 = quantize_e2m1_rne(blocks_work / s6) * s6
            mse4 = np.mean((q4 - blocks_work) ** 2, axis=-1, keepdims=True)
            mse6 = np.mean((q6 - blocks_work) ** 2, axis=-1, keepdims=True)
            q = np.where(mse4 < mse6, q4, q6)
    elif scheme == "nvfp4_quad_anchor":
        if stochastic:
            # Unbiased Backward SR Rule: non-clipping anchors L in {4, 73/16, 6} (all <= 6, ceil)
            # with deterministic pre-draw exact analytic SR-variance selection -> ZERO bias!
            sr_anchors = ((4.0, "ceil"), (73.0 / 16.0, "ceil"), (6.0, "ceil"))
            best_s = None
            best_var = None
            for L_val, rmode in sr_anchors:
                sc = round_to_e4m3fn(M / L_val, mode=rmode)
                cand_var = np.mean(exact_sr_variance_e2m1(blocks_work / sc) * (sc ** 2), axis=-1, keepdims=True)
                if best_s is None:
                    best_s, best_var = sc, cand_var
                else:
                    better = cand_var < best_var
                    best_s = np.where(better, sc, best_s)
                    best_var = np.where(better, cand_var, best_var)
            q = quantize_e2m1_sr(blocks_work / best_s, rng) * best_s
        else:
            # Certified l_inf-Guarded Forward RNE QuadAnchor (Theorem 5 in MinimaxScaling.lean):
            # Initialize from the certified minimax candidate (73/16, ceil), then allow other
            # anchors {4 RNE, 6 RNE, 7 RNE} ONLY when 73 * max|cand - x| <= 9 * M (strict 9/73 guard).
            sc_mm = round_to_e4m3fn(M / (73.0 / 16.0), mode="ceil")
            best_q = quantize_e2m1_rne(blocks_work / sc_mm) * sc_mm
            best_mse = np.mean((best_q - blocks_work) ** 2, axis=-1, keepdims=True)
            for L_val, rmode in ((4.0, "rne"), (6.0, "rne"), (7.0, "rne")):
                sc = round_to_e4m3fn(M / L_val, mode=rmode)
                cand_q = quantize_e2m1_rne(blocks_work / sc) * sc
                cand_linf = np.max(np.abs(cand_q - blocks_work), axis=-1, keepdims=True)
                feasible = (cand_linf * 73.0) <= (9.0 * M)
                cand_mse = np.mean((cand_q - blocks_work) ** 2, axis=-1, keepdims=True)
                better = feasible & (cand_mse < best_mse)
                best_q = np.where(better, cand_q, best_q)
                best_mse = np.where(better, cand_mse, best_mse)
            q = best_q
    elif scheme == "nvfp4_quad_unguarded":
        # Unconstrained MSE-only 4-anchor ablation (no l_inf guard; can exceed 9/73 on worst-case blocks)
        anchors = ((4.0, "rne"), (73.0 / 16.0, "ceil"), (6.0, "rne"), (7.0, "rne"))
        best_q = None
        best_mse = None
        for L_val, rmode in anchors:
            sc = round_to_e4m3fn(M / L_val, mode=rmode)
            cand_q = quantize_e2m1_rne(blocks_work / sc) * sc
            cand_mse = np.mean((cand_q - blocks_work) ** 2, axis=-1, keepdims=True)
            if best_q is None:
                best_q, best_mse = cand_q, cand_mse
            else:
                better = cand_mse < best_mse
                best_q = np.where(better, cand_q, best_q)
                best_mse = np.where(better, cand_mse, best_mse)
        q = best_q
    elif scheme == "nvfp4_quad_biased_ablation":
        # Deliberate ablation: naive clipping L=7 + post-draw SR selection (violates unbiasedness!)
        anchors = ((4.0, "rne"), (73.0 / 16.0, "ceil"), (6.0, "rne"), (7.0, "rne"))
        best_q = None
        best_mse = None
        for L_val, rmode in anchors:
            sc = round_to_e4m3fn(M / L_val, mode=rmode)
            cand_q = qfn(blocks_work / sc) * sc
            cand_mse = np.mean((cand_q - blocks_work) ** 2, axis=-1, keepdims=True)
            if best_q is None:
                best_q, best_mse = cand_q, cand_mse
            else:
                better = cand_mse < best_mse
                best_q = np.where(better, cand_q, best_q)
                best_mse = np.where(better, cand_mse, best_mse)
        q = best_q
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    if is_nvfp4:
        q = q * global_scale

    if use_hadamard:
        H = H32 if B == 32 else H16
        q = (q @ H) * signs

    out = q.reshape(-1)
    if pad:
        out = out[:-pad]
    return out.reshape(orig_shape).astype(orig_dtype, copy=False)


# ==============================================================================
# Experiment 1: Head-to-Head Block Quantization SQNR / MSE across 5 Distributions
# ==============================================================================

def run_experiment_1() -> dict:
    print("\n=== Experiment 1: Head-to-Head Block Quantization SQNR (65,536 elems / dist) ===")
    rng = np.random.default_rng(20261223)
    N = 65536
    g = rng.standard_normal(N)
    lap = rng.laplace(0.0, 1.0, size=N)
    stud_t3 = rng.standard_t(df=3.0, size=N)
    outlier = rng.standard_normal(N)
    outlier[::16] = 10.0 * rng.choice((-1.0, 1.0), size=N // 16)
    adv = np.empty((N // 16, 16), dtype=np.float64)
    adv[:, 0] = 73.0 / 16.0
    adv[:, 1:] = (5.0 / 6.0) * (73.0 / 16.0) * rng.choice((-1.0, 1.0), size=(N // 16, 15))
    adv = adv.reshape(-1)

    dists = {
        "gaussian": g,
        "laplace": lap,
        "student_t3": stud_t3,
        "outlier_10x": outlier,
        "adversarial_peak": adv,
    }
    schemes = [
        ("mxfp4_ocp", False),
        ("mxfp4_ocp", True),
        ("mxfp4_minimax", False),
        ("mxfp4_minimax", True),
        ("nvfp4_max6", False),
        ("nvfp4_max6", True),
        ("nvfp4_4over6", False),
        ("nvfp4_4over6", True),
        ("nvfp4_minimax", False),
        ("nvfp4_quad_anchor", False),
        ("nvfp4_quad_anchor", True),
        ("nvfp4_quad_unguarded", False),
    ]

    results = {}
    for dname, x in dists.items():
        sig_pow = float(np.mean(x ** 2))
        results[dname] = {}
        parts = []
        blocks16 = x.reshape(-1, 16)
        global_scale = max(float(np.max(np.abs(blocks16))) / (448.0 * 4.0), 1e-30)
        norm_peaks = np.max(np.abs(blocks16 / global_scale), axis=-1)
        normal_mask = (norm_peaks >= NORMAL_E4M3_MIN_PEAK) & (norm_peaks <= NORMAL_E4M3_MAX_PEAK)
        for scheme, had in schemes:
            label = f"{scheme}+H" if had else scheme
            q = quantize_blocks(x, scheme, use_hadamard=had, stochastic=False, rng=rng)
            mse = float(np.mean((q - x) ** 2))
            max_rel = float(np.max(np.abs(q - x)) / np.max(np.abs(x)))
            # Blockwise worst-case relative l_inf over blocks in the normal E4M3FN domain
            # (strictly meaningful for unrotated blockwise NVFP4 schemes)
            if scheme.startswith("nvfp4") and not had and np.any(normal_mask):
                qb = q.reshape(-1, 16)[normal_mask]
                xb = blocks16[normal_mask]
                b_peaks = np.max(np.abs(xb), axis=-1)
                b_max_rel = float(np.max(np.max(np.abs(qb - xb), axis=-1) / b_peaks))
                normal_frac = float(np.mean(normal_mask))
            else:
                b_max_rel = max_rel
                normal_frac = float(np.mean(normal_mask))
            sqnr = 10.0 * math.log10(sig_pow / max(mse, 1e-18))
            results[dname][label] = {
                "sqnr_db": round(sqnr, 4),
                "mse": mse,
                "max_rel_err": round(max_rel, 6),
                "normal_domain_block_max_rel_err": round(b_max_rel, 6),
                "normal_domain_block_frac": round(normal_frac, 6),
            }
            parts.append(f"{label}={sqnr:.2f}dB")
        print(f"  {dname:17s}: " + " | ".join(parts[:6]))
        print(f"  {'':17s}  " + " | ".join(parts[6:]))
    return results


# ==============================================================================
# Experiment 2: Zero-Gap SNR = sqrt(3) Threshold & Dead-Zone Stall
# ==============================================================================

def run_experiment_2() -> dict:
    print("\n=== Experiment 2: Zero-Gap SNR = sqrt(3) Threshold & Dead-Zone Stall ===")
    rng = np.random.default_rng(20261223)
    L = 1.0
    alpha = 1.5
    eta = alpha / L
    sigma_q = 1.0
    snrs = np.linspace(0.25, 4.0, 31)
    n_mc = 40000

    emp_fixed, theo_fixed, emp_adapt, theo_adapt = [], [], [], []
    for snr in snrs:
        g = snr * sigma_q
        x = g / L
        e = rng.choice((-sigma_q, sigma_q), size=n_mc)
        fx = 0.5 * L * x * x
        x_fix = x - eta * (g + e)
        emp_fixed.append(float(np.mean(fx - 0.5 * L * (x_fix ** 2))))
        theo_fixed.append(float((3.0 / (8.0 * L)) * (g * g - 3.0 * sigma_q * sigma_q)))
        eta_star = (1.0 / L) * (g * g) / (g * g + sigma_q * sigma_q)
        x_ad = x - eta_star * (g + e)
        emp_adapt.append(float(np.mean(fx - 0.5 * L * (x_ad ** 2))))
        theo_adapt.append(float((1.0 / (2.0 * L)) * (g ** 4) / (g * g + sigma_q * sigma_q)))

    # 200-step trajectory inside E2M1 dead zone (|g0| = 0.20 <= s/4 = 0.25 for s = 1.0)
    steps = 200
    n_trials = 1024
    x0 = 0.20
    s_block = 1.0
    x_rne = np.full(n_trials, x0)
    x_sr_fix = np.full(n_trials, x0)
    x_sr_ad = np.full(n_trials, x0)
    loss_rne, loss_sr_fix, loss_sr_ad = [], [], []

    for _ in range(steps):
        loss_rne.append(float(np.mean(0.5 * x_rne ** 2)))
        loss_sr_fix.append(float(np.mean(0.5 * x_sr_fix ** 2)))
        loss_sr_ad.append(float(np.mean(0.5 * x_sr_ad ** 2)))

        g_rne = L * x_rne
        x_rne = x_rne - 1.0 * (s_block * quantize_e2m1_rne(g_rne / s_block))

        g_fix = L * x_sr_fix
        x_sr_fix = x_sr_fix - 1.5 * (s_block * quantize_e2m1_sr(g_fix / s_block, rng))

        g_ad = L * x_sr_ad
        # Exact SR variance on [0, 0.5*s] is |g|*(0.5*s - |g|)
        sig2 = np.maximum(np.abs(g_ad) * np.maximum(0.5 * s_block - np.abs(g_ad), 0.0), 1e-6)
        eta_ad = (g_ad ** 2) / (g_ad ** 2 + sig2)
        x_sr_ad = x_sr_ad - eta_ad * (s_block * quantize_e2m1_sr(g_ad / s_block, rng))

    print(f"  Start loss (inside E2M1 dead zone |g0|=0.20<=0.25): {loss_rne[0]:.5f}")
    print(f"  Step 200: Deterministic E2M1 RNE = {loss_rne[-1]:.5f} (EXACT STALL)")
    print(f"  Step 200: Fixed alpha=3/2 SR     = {loss_sr_fix[-1]:.5f} (NOISE BLOWUP)")
    print(f"  Step 200: Adaptive eta* SR       = {loss_sr_ad[-1]:.6f} (CLEAN CONVERGENCE)")

    return {
        "snrs": [round(float(v), 4) for v in snrs],
        "emp_fixed_alpha_3_2": [round(v, 5) for v in emp_fixed],
        "theo_fixed_alpha_3_2": [round(v, 5) for v in theo_fixed],
        "emp_adaptive_eta_star": [round(v, 5) for v in emp_adapt],
        "theo_adaptive_eta_star": [round(v, 5) for v in theo_adapt],
        "sqrt3_exact": math.sqrt(3.0),
        "trajectories": {
            "deadzone_x0": x0,
            "scale": s_block,
            "loss_rne_stall": loss_rne,
            "loss_sr_fixed_alpha_3_2": loss_sr_fix,
            "loss_sr_adaptive": loss_sr_ad,
        },
    }


# ==============================================================================
# Experiment 3: Controlled 3-Layer Residual RMSNorm+SiLU FP4 Neural LM Benchmark
# (Authentic FP4 Forward W & A (RNE) + Backward dY (Unbiased SR), Heavy-Tail Task)
# ==============================================================================

def silu(x: np.ndarray) -> np.ndarray:
    dt = x.dtype
    one = np.array(1.0, dtype=dt)
    s = one / (one + np.exp(-np.clip(x, np.array(-30.0, dtype=dt), np.array(30.0, dtype=dt))))
    return (x * s).astype(dt, copy=False)


def silu_grad(x: np.ndarray) -> np.ndarray:
    dt = x.dtype
    one = np.array(1.0, dtype=dt)
    s = one / (one + np.exp(-np.clip(x, np.array(-30.0, dtype=dt), np.array(30.0, dtype=dt))))
    return (s * (one + x * (one - s))).astype(dt, copy=False)


def rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6):
    dt = x.dtype
    ms = np.mean(x ** 2, axis=-1, keepdims=True, dtype=dt)
    rstd = (np.array(1.0, dtype=dt) / np.sqrt(ms + np.array(eps, dtype=dt))).astype(dt, copy=False)
    y = (x * rstd * gamma).astype(dt, copy=False)
    return y, (x, rstd, gamma)


def rmsnorm_bwd(dy: np.ndarray, cache):
    x, rstd, gamma = cache
    dt = x.dtype
    d = np.array(x.shape[-1], dtype=dt)
    dgamma = np.sum(dy * x * rstd, axis=0, dtype=dt)
    dx_hat = dy * gamma
    dot = np.sum(dx_hat * x, axis=-1, keepdims=True, dtype=dt)
    dx = (dx_hat * rstd - x * (rstd ** 3) * (dot / d)).astype(dt, copy=False)
    return dx, dgamma


class FP4ResidualMLP:
    """3-block Residual RMSNorm + SiLU MLP trained with authentic FP4 forward/backward.

    All matrix dimensions (d=128, h=256) are exact multiples of both 16 (NVFP4) and 32 (MXFP4).
    Parameters default to genuine IEEE `np.float32` so the FP32 baseline executes in FP32.
    """
    def __init__(
        self,
        d_in: int,
        d: int,
        h: int,
        n_blocks: int,
        n_classes: int,
        seed: int,
        dtype: np.dtype = np.float32,
    ):
        rng = np.random.default_rng(seed)
        self.n_blocks = n_blocks
        self.dtype = np.dtype(dtype)
        self.params: dict[str, np.ndarray] = {}
        self.params["W_in"] = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, d)).astype(self.dtype)
        for b in range(n_blocks):
            self.params[f"g{b}"] = np.ones(d, dtype=self.dtype)
            self.params[f"W1_{b}"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, h)).astype(self.dtype)
            self.params[f"W2_{b}"] = rng.normal(0.0, 1.0 / math.sqrt(h * n_blocks), size=(h, d)).astype(self.dtype)
        self.params["g_out"] = np.ones(d, dtype=self.dtype)
        self.params["W_out"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, n_classes)).astype(self.dtype)

    def forward_backward(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        scheme: str,
        use_hadamard: bool,
        rng_sr: np.random.Generator,
        rng_had: np.random.Generator | None = None,
        training: bool = True,
    ) -> tuple[float, dict[str, np.ndarray]]:
        p = self.params
        dt = self.dtype
        q_fwd = lambda arr: quantize_blocks(arr, scheme, use_hadamard=use_hadamard, stochastic=False, rng=rng_sr, rng_had=rng_had)
        q_bwd = lambda arr: quantize_blocks(arr, scheme, use_hadamard=use_hadamard, stochastic=True, rng=rng_sr, rng_had=rng_had)

        # Input projection (full precision embedding-equivalent layer)
        h = (X @ p["W_in"]).astype(dt, copy=False)
        caches = []
        for b in range(self.n_blocks):
            h_norm, rn_cache = rmsnorm_fwd(h, p[f"g{b}"])
            h_q = q_fwd(h_norm)
            W1_q = q_fwd(p[f"W1_{b}"])
            z1 = (h_q @ W1_q).astype(dt, copy=False)
            a1 = silu(z1)
            a1_q = q_fwd(a1)
            W2_q = q_fwd(p[f"W2_{b}"])
            out_b = (a1_q @ W2_q).astype(dt, copy=False)
            h = (h + out_b).astype(dt, copy=False)
            caches.append((rn_cache, h_q, W1_q, z1, a1_q, W2_q))

        h_out, rn_out_cache = rmsnorm_fwd(h, p["g_out"])
        logits = (h_out @ p["W_out"]).astype(dt, copy=False)
        logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits_shift)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        N = X.shape[0]
        loss = float(-np.mean(np.log(np.maximum(probs[np.arange(N), Y].astype(np.float64), 1e-12))))
        if not training:
            return loss, {}

        grads: dict[str, np.ndarray] = {}
        dlogits = probs.astype(dt, copy=True)
        dlogits[np.arange(N), Y] -= np.array(1.0, dtype=dt)
        dlogits /= np.array(N, dtype=dt)

        grads["W_out"] = (h_out.T @ dlogits).astype(dt, copy=False)
        dh_out = (dlogits @ p["W_out"].T).astype(dt, copy=False)
        dh, grads["g_out"] = rmsnorm_bwd(dh_out, rn_out_cache)

        for b in reversed(range(self.n_blocks)):
            rn_cache, h_q, W1_q, z1, a1_q, W2_q = caches[b]
            # Authentic unbiased FP4 Stochastic Rounding on backward incoming activation gradient!
            dy2 = q_bwd(dh)
            grads[f"W2_{b}"] = (a1_q.T @ dy2).astype(dt, copy=False)
            da1 = (dy2 @ W2_q.T).astype(dt, copy=False)
            dz1 = (da1 * silu_grad(z1)).astype(dt, copy=False)
            dz1_q = q_bwd(dz1)
            grads[f"W1_{b}"] = (h_q.T @ dz1_q).astype(dt, copy=False)
            dh_norm = (dz1_q @ W1_q.T).astype(dt, copy=False)
            dh_res, grads[f"g{b}"] = rmsnorm_bwd(dh_norm, rn_cache)
            dh = (dh + dh_res).astype(dt, copy=False)

        grads["W_in"] = (X.T @ dh).astype(dt, copy=False)
        return loss, grads


def make_outlier_teacher_dataset(
    n_samples: int,
    d_in: int,
    n_classes: int,
    seed: int,
    dtype: np.dtype = np.float32,
):
    """Heavy-tailed teacher classification benchmark with realistic Transformer-like outlier channels.

    Inputs combine Gaussian bulk features with heavy-tailed outlier channels (8x magnitude spikes)
    passed through a nonlinear 2-layer teacher, exposing sensitivity to microscaling quantization.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, d_in))
    outlier_cols = [0, 16, 32, 48]
    for col in outlier_cols:
        X[:, col] *= 8.0
    trng = np.random.default_rng(99991)
    Wt1 = trng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, 128))
    Wt2 = trng.normal(0.0, 1.0 / math.sqrt(128), size=(128, n_classes))
    X_bal = X.copy()
    for col in outlier_cols:
        X_bal[:, col] /= 8.0
    logits = silu(X_bal @ Wt1) @ Wt2
    Y = np.argmax(logits, axis=-1)
    return X.astype(dtype), Y


def run_experiment_3() -> dict:
    print("\n=== Experiment 3: 3-Block Residual RMSNorm+SiLU FP4 Neural Training Benchmark (True FP32) ===")
    d_in, d, h, n_blocks, n_classes = 64, 128, 256, 3, 16
    # Analytic gradient sanity check in FP64 (for 1e-11 centered finite-difference precision)
    chk_model = FP4ResidualMLP(d_in, d, h, n_blocks, n_classes, seed=7, dtype=np.float64)
    Xc, Yc = make_outlier_teacher_dataset(16, d_in, n_classes, seed=8, dtype=np.float64)
    rng_chk = np.random.default_rng(9)
    _, g_an = chk_model.forward_backward(Xc, Yc, "fp32_baseline", False, rng_chk, rng_chk, training=True)
    eps = 1e-5
    orig = chk_model.params["W1_1"][0, 0]
    chk_model.params["W1_1"][0, 0] = orig + eps
    lp, _ = chk_model.forward_backward(Xc, Yc, "fp32_baseline", False, rng_chk, rng_chk, training=False)
    chk_model.params["W1_1"][0, 0] = orig - eps
    lm, _ = chk_model.forward_backward(Xc, Yc, "fp32_baseline", False, rng_chk, rng_chk, training=False)
    chk_model.params["W1_1"][0, 0] = orig
    fd = (lp - lm) / (2 * eps)
    grad_err = abs(fd - g_an["W1_1"][0, 0])
    assert grad_err < 1e-6, f"Gradient check failed: {grad_err}"
    print(f"  [OK] Analytic backprop finite-difference check passed in FP64 (err = {grad_err:.2e})")

    X_train, Y_train = make_outlier_teacher_dataset(32768, d_in, n_classes, seed=42001, dtype=np.float32)
    X_val, Y_val = make_outlier_teacher_dataset(2048, d_in, n_classes, seed=42002, dtype=np.float32)

    n_steps = 260
    batch_size = 96
    eval_every = 20
    seeds = [101, 202, 303]

    configs = [
        ("FP32 Baseline", "fp32_baseline", False),
        ("MXFP4-OCP", "mxfp4_ocp", False),
        ("MXFP4-OCP + H32", "mxfp4_ocp", True),
        ("NVFP4-Max6", "nvfp4_max6", False),
        ("NVFP4-Max6 + H16", "nvfp4_max6", True),
        ("NVFP4-4/6 (MIT)", "nvfp4_4over6", False),
        ("NVFP4-QuadAnchor (Unbiased SR)", "nvfp4_quad_anchor", False),
        ("NVFP4-QuadAnchor + H16", "nvfp4_quad_anchor", True),
        ("QuadAnchor (Biased-SR Ablation)", "nvfp4_quad_biased_ablation", False),
    ]

    summary = {
        "architecture": {
            "model": "3-Block Residual RMSNorm+SiLU MLP (true float32 baseline; all FP4 layers multiples of 16 and 32)",
            "baseline_dtype": "float32",
            "rng_separation": "independent rng_batch (shared identical minibatches across configs), rng_had, rng_sr",
            "d_in": d_in, "d_model": d, "d_hidden": h, "n_blocks": n_blocks,
            "n_classes": n_classes, "n_steps": n_steps, "batch_size": batch_size,
            "seeds": seeds, "n_train": int(X_train.shape[0]), "n_val": int(X_val.shape[0]),
            "grad_check_err_fp64": grad_err,
        },
        "eval_steps": list(range(0, n_steps + 1, eval_every)),
        "configs": {},
    }

    for label, scheme, had in configs:
        t0 = time.time()
        seed_curves = []
        seed_accs = []
        for sd in seeds:
            model = FP4ResidualMLP(d_in, d, h, n_blocks, n_classes, seed=sd, dtype=np.float32)
            # Strictly separated RNG streams: every config sees the EXACT SAME minibatch sequence!
            rng_batch = np.random.default_rng(sd + 1000)
            rng_had = np.random.default_rng(sd + 2000)
            rng_sr = np.random.default_rng(sd + 3000)
            m_adam = {k: np.zeros_like(v, dtype=np.float32) for k, v in model.params.items()}
            v_adam = {k: np.zeros_like(v, dtype=np.float32) for k, v in model.params.items()}
            lr = np.float32(3.5e-3)
            b1, b2, eps_a, wd = np.float32(0.9), np.float32(0.999), np.float32(1e-8), np.float32(1e-2)

            curve = []
            vl0, _ = model.forward_backward(X_val, Y_val, scheme, had, rng_sr, rng_had, training=False)
            curve.append(vl0)

            for step in range(1, n_steps + 1):
                idx = rng_batch.integers(0, X_train.shape[0], size=batch_size)
                _, grads = model.forward_backward(X_train[idx], Y_train[idx], scheme, had, rng_sr, rng_had, training=True)
                gnorm = math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))
                clip = np.float32(min(1.0, 1.0 / max(gnorm, 1e-12)))
                bc1 = np.float32(1.0 - (0.9 ** step))
                bc2 = np.float32(1.0 - (0.999 ** step))
                for k, param in model.params.items():
                    g = (grads[k] * clip).astype(np.float32, copy=False)
                    m_adam[k] = (b1 * m_adam[k] + (np.float32(1.0) - b1) * g).astype(np.float32, copy=False)
                    v_adam[k] = (b2 * v_adam[k] + (np.float32(1.0) - b2) * (g ** 2)).astype(np.float32, copy=False)
                    m_hat = m_adam[k] / bc1
                    v_hat = v_adam[k] / bc2
                    param -= (lr * (m_hat / (np.sqrt(v_hat) + eps_a) + wd * param)).astype(np.float32, copy=False)
                if step % eval_every == 0:
                    vl, _ = model.forward_backward(X_val, Y_val, scheme, had, rng_sr, rng_had, training=False)
                    curve.append(vl)

            # Final validation accuracy
            h_eval = X_val @ model.params["W_in"]
            for b in range(model.n_blocks):
                hn, _ = rmsnorm_fwd(h_eval, model.params[f"g{b}"])
                hq = quantize_blocks(hn, scheme, use_hadamard=had, stochastic=False, rng=rng_sr, rng_had=rng_had)
                w1q = quantize_blocks(model.params[f"W1_{b}"], scheme, use_hadamard=had, stochastic=False, rng=rng_sr, rng_had=rng_had)
                a1q = quantize_blocks(silu(hq @ w1q), scheme, use_hadamard=had, stochastic=False, rng=rng_sr, rng_had=rng_had)
                w2q = quantize_blocks(model.params[f"W2_{b}"], scheme, use_hadamard=had, stochastic=False, rng=rng_sr, rng_had=rng_had)
                h_eval = h_eval + a1q @ w2q
            ho, _ = rmsnorm_fwd(h_eval, model.params["g_out"])
            preds = np.argmax(ho @ model.params["W_out"], axis=-1)
            acc = float(np.mean(preds == Y_val))
            seed_curves.append(curve)
            seed_accs.append(acc)

        arr = np.array(seed_curves)
        mean_c = arr.mean(axis=0).tolist()
        std_c = arr.std(axis=0).tolist()
        mean_acc = float(np.mean(seed_accs))
        std_acc = float(np.std(seed_accs))
        dt = time.time() - t0
        summary["configs"][label] = {
            "scheme": scheme,
            "hadamard": had,
            "mean_val_loss": [round(v, 5) for v in mean_c],
            "std_val_loss": [round(v, 5) for v in std_c],
            "final_mean_loss": round(mean_c[-1], 5),
            "final_std_loss": round(std_c[-1], 5),
            "final_mean_acc": round(mean_acc, 4),
            "final_std_acc": round(std_acc, 4),
            "wall_sec": round(dt, 2),
        }
        print(f"  {label:24s}: val loss = {mean_c[-1]:.4f} +/- {std_c[-1]:.4f} | acc = {100*mean_acc:.2f}% +/- {100*std_acc:.2f}% ({dt:.1f}s)")
    return summary


# ==============================================================================
# Publication-Grade Matplotlib PDF Figures (ZERO flowcharts!)
# ==============================================================================

def phi_e2m1_np(L: np.ndarray) -> np.ndarray:
    md = np.where(
        L <= 0.25, L,
        np.where(L <= 2.25, 0.25,
        np.where(L <= 2.5, L - 2.0,
        np.where(L <= 4.5, 0.5,
        np.where(L <= 5.0, L - 4.0,
        np.where(L <= 7.0, 1.0, L - 6.0)))))
    )
    return md / L


def generate_figures(exp1: dict, exp2: dict, exp3: dict) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    # --- Figure 1: Exact Minimax Landscape phi_E2M1(L) ---
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    L = np.linspace(1.0, 8.2, 1600)
    phi = phi_e2m1_np(L)
    ax.plot(L, phi, color="#1f2937", lw=2.0, label=r"Exact $\varphi_{\mathrm{E2M1}}(L) = \max_{t \in [0,L]} |Q(t)-t|/L$")
    ax.axvspan(73/18, 73/16, color="#059669", alpha=0.24, label=r"Optimal NVFP4 E4M3FN window $[73/18, 73/16]$ ($\leq 9/73$)")
    ax.axvspan(2.5, 5.0, color="#2563eb", alpha=0.08, label=r"Optimal MXFP4 UE8M0 octave $[5/2, 5]$ ($\leq 1/5$)")
    ax.axvspan(4.0, 8.0, color="#dc2626", alpha=0.06, label=r"OCP MXFP4 v1.0 octave $[4, 8)$ (sup $= 1/4$)")

    ax.axhline(1/9, color="#047857", ls=":", lw=1.15)
    ax.axhline(9/73, color="#059669", ls="--", lw=1.15)
    ax.axhline(9/68, color="#7c3aed", ls="-.", lw=1.0)
    ax.axhline(3/17, color="#d97706", ls="-.", lw=1.0)
    ax.axhline(1/5, color="#2563eb", ls="--", lw=1.1)
    ax.axhline(1/4, color="#dc2626", ls=":", lw=1.15)

    ax.scatter([9/4, 9/2], [1/9, 1/9], color="#047857", s=46, zorder=6, label=r"Continuous optima $L^* \in \{9/4, 9/2\}$ ($\varphi = 1/9$)")
    ax.scatter([73/18, 73/16], [9/73, 9/73], color="#059669", marker="s", s=38, zorder=6)
    ax.scatter([5/2, 5.0], [1/5, 1/5], color="#2563eb", marker="^", s=38, zorder=6)

    ax.text(8.14, 1/9 - 0.003, r"$1/9$ (cont. opt)", color="#047857", ha="right", va="top", fontsize=7.6)
    ax.text(8.14, 9/73 - 0.001, r"$9/73$ (NVFP4 opt)", color="#059669", ha="right", va="top", fontsize=7.6)
    ax.text(8.14, 9/68 + 0.003, r"$9/68$ (4/6 RNE-4)", color="#7c3aed", ha="right", va="bottom", fontsize=7.6)
    ax.text(8.14, 3/17 + 0.003, r"$3/17$ (NVFP4 RNE-6)", color="#d97706", ha="right", va="bottom", fontsize=7.6)
    ax.text(8.14, 1/5 + 0.003, r"$1/5$ (MXFP4 opt)", color="#2563eb", ha="right", va="bottom", fontsize=7.6)
    ax.text(8.14, 1/4 + 0.003, r"$1/4$ (OCP MX v1.0)", color="#dc2626", ha="right", va="bottom", fontsize=7.6)

    ax.set_xlim(1.0, 8.2)
    ax.set_ylim(0.095, 0.275)
    ax.set_xlabel(r"Effective Block Ceiling $L = M / s$ (in $\mathrm{E2M1}$ Units)")
    ax.set_ylabel(r"Worst-Case Relative $\ell_\infty$ Error $\varphi_{\mathrm{E2M1}}(L)$")
    ax.set_title(r"Exact $\mathrm{FP4\ E2M1}$ Hardware Minimax Landscape: Blackwell $\mathrm{NVFP4}$ vs. $\mathrm{OCP\ MXFP4}$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig1_minimax_landscape.pdf")
    plt.close(fig)

    # --- Figure 2: Head-to-Head SQNR Across 5 Distributions ---
    fig, ax = plt.subplots(figsize=(7.4, 3.85))
    dist_order = ["gaussian", "laplace", "student_t3", "outlier_10x", "adversarial_peak"]
    dist_labels = ["Gaussian\nN(0,1)", "Laplace\nL(0,1)", "Student-t\n(df=3)", "10x Outlier\nSpike", "Adversarial\nPeak (5/6)"]
    bar_specs = [
        ("mxfp4_ocp", "MXFP4-OCP", "#94a3b8"),
        ("mxfp4_ocp+H", "MXFP4-OCP + H32", "#60a5fa"),
        ("nvfp4_max6", "NVFP4-Max6", "#f59e0b"),
        ("nvfp4_4over6", "NVFP4-4/6 (MIT)", "#8b5cf6"),
        ("nvfp4_quad_anchor", "QuadAnchor (ours)", "#10b981"),
        ("nvfp4_quad_anchor+H", "QuadAnchor + H16 (ours)", "#047857"),
    ]
    x_pos = np.arange(len(dist_order))
    width = 0.13
    for i, (key, lbl, col) in enumerate(bar_specs):
        vals = [exp1[d][key]["sqnr_db"] for d in dist_order]
        ax.bar(x_pos + (i - 2.5) * width, vals, width, label=lbl, color=col, edgecolor="#111827", linewidth=0.45)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(dist_labels)
    ax.set_ylabel("Signal-to-Quantization-Noise Ratio (SQNR, dB)")
    ax.set_ylim(10.0, 27.2)
    ax.set_title("Head-to-Head FP4 Microscaling SQNR Across Five Distributions (65,536 Elements Each)")
    ax.legend(ncol=3, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig2_hadamard_sqnr_comparison.pdf")
    plt.close(fig)

    # --- Figure 3: Exact Zero-Gap SNR = sqrt(3) Threshold & Dead-Zone Stall ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.45))
    snrs = np.array(exp2["snrs"])
    ax1.plot(snrs, exp2["theo_fixed_alpha_3_2"], color="#dc2626", lw=2.0, label=r"Exact theory ($\alpha=3/2$)")
    ax1.scatter(snrs[::2], exp2["emp_fixed_alpha_3_2"][::2], color="#991b1b", s=22, zorder=5, label=r"Monte Carlo SR ($\alpha=3/2$)")
    ax1.plot(snrs, exp2["theo_adaptive_eta_star"], color="#059669", lw=2.0, ls="--", label=r"Exact theory (adaptive $\eta^*$)")
    ax1.scatter(snrs[::2], exp2["emp_adaptive_eta_star"][::2], color="#047857", marker="^", s=22, zorder=5, label=r"Monte Carlo SR (adaptive $\eta^*$)")
    ax1.axhline(0.0, color="#111827", lw=0.9)
    ax1.axvline(math.sqrt(3.0), color="#7c3aed", ls=":", lw=1.4, label=r"Exact threshold $|g|/\sigma_q = \sqrt{3}$")
    ax1.set_xlabel(r"Gradient-to-Noise Ratio $|g| / \sigma_q$")
    ax1.set_ylabel(r"Expected Single-Step Descent $\mathbb{E}[\Delta f]$")
    ax1.set_title(r"(a) Exact Zero-Gap $\sqrt{3}$ Descent Threshold")
    ax1.set_ylim(-1.6, 5.5)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True)

    traj = exp2["trajectories"]
    t_steps = np.arange(len(traj["loss_rne_stall"]))
    ax2.semilogy(t_steps, traj["loss_rne_stall"], color="#4b5563", lw=2.0, ls="-.", label="Deterministic E2M1 RNE (dead-zone stall)")
    ax2.semilogy(t_steps, traj["loss_sr_fixed_alpha_3_2"], color="#dc2626", lw=1.8, label=r"E2M1 SR, fixed $\alpha=3/2$ (below $\sqrt{3}$)")
    ax2.semilogy(t_steps, traj["loss_sr_adaptive"], color="#059669", lw=2.1, label=r"E2M1 SR, adaptive $\eta^*$ (strict descent)")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel(r"Mean Objective Loss $\mathbb{E}[f(x_t)]$ (log scale)")
    ax2.set_ylim(1e-6, 0.35)
    ax2.set_title(r"(b) Dead-Zone Dynamics ($|g_0| = 0.20 \leq s/4$)")
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig3_snr_sqrt3_deadzone.pdf")
    plt.close(fig)

    # --- Figure 4: 3-Block Residual FP4 Neural Training Curves (2-Panel Full + Zoomed) ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.6, 3.75), gridspec_kw={"width_ratios": [1.02, 1.18]})
    steps = np.array(exp3["eval_steps"])
    styles = [
        ("FP32 Baseline", "#111827", "--", 1.9, "FP32"),
        ("MXFP4-OCP", "#dc2626", "-", 1.4, "MXFP4-OCP"),
        ("MXFP4-OCP + H32", "#2563eb", "-", 1.5, "MXFP4+H32"),
        ("NVFP4-Max6", "#d97706", "-", 1.4, "NVFP4-Max6"),
        ("NVFP4-Max6 + H16", "#b45309", "-.", 1.5, "NVFP4-Max6+H16"),
        ("NVFP4-4/6 (MIT)", "#7c3aed", "-", 1.4, "NVFP4-4/6"),
        ("NVFP4-QuadAnchor (Unbiased SR)", "#10b981", "-", 1.6, "QuadAnchor"),
        ("NVFP4-QuadAnchor + H16", "#047857", "-", 2.1, "QuadAnchor+H16"),
        ("QuadAnchor (Biased-SR Ablation)", "#9f1239", ":", 1.5, "Quad Biased-SR"),
    ]
    for label, col, ls, lw, short_prefix in styles:
        cfg = exp3["configs"][label]
        short_lbl = f"{short_prefix} ({100.0 * cfg['final_mean_acc']:.1f}%)"
        m = np.array(cfg["mean_val_loss"])
        s = np.array(cfg["std_val_loss"])
        axL.plot(steps, m, color=col, ls=ls, lw=lw, label=short_lbl)
        axL.fill_between(steps, m - s, m + s, color=col, alpha=0.08)
        axR.plot(steps[4:], m[4:], color=col, ls=ls, lw=lw, label=short_lbl)
        axR.fill_between(steps[4:], m[4:] - s[4:], m[4:] + s[4:], color=col, alpha=0.10)

    axL.set_xlabel("Training Step")
    axL.set_ylabel("Validation Cross-Entropy Loss")
    axL.set_title("(a) Full Trajectory (Steps 0-260)")
    axR.set_xlabel("Training Step")
    axR.set_ylabel("Validation Loss (Zoomed)")
    axR.set_title("(b) Convergence Phase (Steps 80-260)")
    axR.set_ylim(1.15, 1.48)
    axR.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.7)
    fig.suptitle("3-Block Residual RMSNorm+SiLU FP4 Training Under 8x Outlier Channels (True FP32, 3 Seeds)", fontsize=9.8)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(PAPER_DIR / "fig4_fp4_neural_training.pdf")
    plt.close(fig)
    print("\nSaved 4 publication PDF figures to paper/fig1..fig4.pdf")


def main() -> None:
    print(f"Running Local NumPy FP4 Benchmark (NumPy {np.__version__})")
    self_check_e4m3fn_rne()
    print("[SELF-CHECK] FP8 E4M3FN RNE tie-to-even-code verified across all 125/125 midpoints!")
    exp1 = run_experiment_1()
    exp2 = run_experiment_2()
    exp3 = run_experiment_3()

    payload = {
        "schema": "fp4-empirical-benchmark-v1",
        "numpy_version": np.__version__,
        "experiment_1_block_sqnr": exp1,
        "experiment_2_snr_sqrt3_deadzone": exp2,
        "experiment_3_residual_fp4_training": exp3,
    }
    out_path = DATA_DIR / "fp4_empirical_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved empirical results to {out_path}")
    generate_figures(exp1, exp2, exp3)


if __name__ == "__main__":
    main()
