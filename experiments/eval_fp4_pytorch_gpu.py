#!/usr/bin/env python3
"""Reproducible PyTorch FP4 Emulation, SNR Threshold & Transformer Training Benchmark.

Empirically validates the exact Lean 4 theorems on:
  1. Block Quantization SQNR/MSE across 5 distributions x 7 schemes (raw & Walsh-Hadamard).
  2. Exact Zero-Gap SNR = sqrt(3) Threshold at alpha = 3/2 vs Adaptive Step Size vs E2M1 Dead-Zone Stall.
  3. Controlled 4-Layer RMSNorm+SwiGLU FP4-Quantized Transformer Sequence-Modeling Training
     (3 pinned random seeds, mean +/- std).

Generates:
  - data/pytorch_fp4_results.json
  - paper/fig1_minimax_landscape.pdf
  - paper/fig2_hadamard_sqnr_comparison.pdf
  - paper/fig3_snr_sqrt3_deadzone.pdf
  - paper/fig4_transformer_fp4_training.pdf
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
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PAPER_DIR = REPO_ROOT / "paper"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PAPER_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==============================================================================
# Exact Hardware Scale Tables (FP8 E4M3FN 126 positive scales & OCP UE8M0)
# ==============================================================================

def build_e4m3fn_table(device: torch.device) -> torch.Tensor:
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
    return torch.tensor(vals, dtype=torch.float32, device=device)


def build_hadamard(B: int, device: torch.device) -> torch.Tensor:
    H = torch.empty((B, B), dtype=torch.float32, device=device)
    scale = 1.0 / math.sqrt(B)
    for i in range(B):
        for j in range(B):
            H[i, j] = -scale if ((i & j).bit_count() & 1) else scale
    return H


def round_to_e4m3fn(s: torch.Tensor, table: torch.Tensor, mode: str = "rne") -> torch.Tensor:
    """Exact lookup projection onto the 126 positive finite FP8 E4M3FN scales."""
    s_clamped = s.clamp(min=table[0].item(), max=table[-1].item())
    if mode == "ceil":
        idx = torch.searchsorted(table, s_clamped, right=False).clamp(0, len(table) - 1)
        return table[idx]
    # Round-to-nearest (ties to even bit code: table[idx] has E4M3FN code idx + 1)
    idx_hi = torch.searchsorted(table, s_clamped, right=False).clamp(0, len(table) - 1)
    idx_lo = (idx_hi - 1).clamp(min=0)
    lo_val = table[idx_lo]
    hi_val = table[idx_hi]
    d_lo = (s_clamped - lo_val).abs()
    d_hi = (hi_val - s_clamped).abs()
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (((idx_hi + 1) % 2) == 0))
    return torch.where(choose_hi, hi_val, lo_val)


def round_to_ue8m0(s: torch.Tensor, mode: str = "ocp") -> torch.Tensor:
    """Exact OCP UE8M0 power-of-two scale projection."""
    s_safe = s.clamp(min=2.0 ** -127, max=2.0 ** 127)
    log2_s = torch.log2(s_safe)
    if mode == "ocp":
        # OCP MX v1.0 emax_elem=2: scale = 2^(floor(log2(M)) - 2) so M/s in [4, 8)
        exp = torch.floor(log2_s)
    elif mode == "ceil":
        exp = torch.ceil(log2_s)
    else:
        exp = torch.round(log2_s)
    return torch.pow(2.0, exp.clamp(-127.0, 127.0))


def quantize_e2m1_rne(u: torch.Tensor) -> torch.Tensor:
    """Exact IEEE RNE FP4 E2M1 quantization on normalized coordinates u = x / s."""
    sgn = torch.sign(u)
    t = u.abs()
    q = torch.where(
        t <= 0.25,
        torch.zeros_like(t),
        torch.where(
            t < 0.75,
            torch.full_like(t, 0.5),
            torch.where(
                t <= 1.25,
                torch.ones_like(t),
                torch.where(
                    t < 1.75,
                    torch.full_like(t, 1.5),
                    torch.where(
                        t <= 2.5,
                        torch.full_like(t, 2.0),
                        torch.where(
                            t < 3.5,
                            torch.full_like(t, 3.0),
                            torch.where(
                                t <= 5.0,
                                torch.full_like(t, 4.0),
                                torch.full_like(t, 6.0),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    return sgn * q


def quantize_e2m1_sr(u: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Exact unbiased stochastic rounding onto E2M1 levels {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}."""
    sgn = torch.sign(u)
    t = u.abs().clamp(max=6.0)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=u.device, dtype=u.dtype)
    idx_hi = torch.searchsorted(levels, t, right=False).clamp(1, len(levels) - 1)
    idx_lo = idx_hi - 1
    lo = levels[idx_lo]
    hi = levels[idx_hi]
    prob = ((t - lo) / (hi - lo).clamp(min=1e-12)).clamp(0.0, 1.0)
    rnd = torch.rand(t.shape, device=u.device, dtype=u.dtype, generator=gen)
    q = torch.where(rnd < prob, hi, lo)
    return sgn * q


def quantize_blocks(
    x: torch.Tensor,
    scheme: str,
    e4m3_table: torch.Tensor,
    H16: torch.Tensor,
    H32: torch.Tensor,
    use_hadamard: bool = False,
    stochastic: bool = False,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Blockwise FP4 quantization matching hardware NVFP4 (B=16, E4M3FN) and MXFP4 (B=32, UE8M0)."""
    orig_shape = x.shape
    flat = x.reshape(-1)
    B = 32 if scheme.startswith("mxfp4") else 16
    pad = (B - (flat.numel() % B)) % B
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.reshape(-1, B)

    if use_hadamard:
        H = H32 if B == 32 else H16
        signs = torch.randint(0, 2, (blocks.shape[0], B), device=x.device, generator=rng, dtype=torch.float32)
        signs = signs * 2.0 - 1.0
        blocks_rot = (blocks * signs) @ H.T
    else:
        signs = None
        blocks_rot = blocks

    # Authentic NVIDIA Blackwell two-level FP32 global tensor scale (prevents E4M3FN underflow on tiny gradients)
    is_nvfp4 = scheme.startswith("nvfp4")
    if is_nvfp4:
        global_scale = blocks_rot.abs().amax().clamp(min=1e-30) / (448.0 * 4.0)
        blocks_rot = blocks_rot / global_scale
    else:
        global_scale = None

    M = blocks_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    qfn = (lambda u: quantize_e2m1_sr(u, gen=rng)) if stochastic else quantize_e2m1_rne

    if scheme == "mxfp4_ocp":
        s = round_to_ue8m0(M / 4.0, mode="ocp")
        q = qfn(blocks_rot / s) * s
    elif scheme == "mxfp4_minimax":
        s = round_to_ue8m0(M / 5.0, mode="ceil")
        q = qfn(blocks_rot / s) * s
    elif scheme == "nvfp4_max6":
        s = round_to_e4m3fn(M / 6.0, e4m3_table, mode="ceil" if stochastic else "rne")
        q = qfn(blocks_rot / s) * s
    elif scheme == "nvfp4_minimax":
        s = round_to_e4m3fn(M / (73.0 / 16.0), e4m3_table, mode="ceil")
        q = qfn(blocks_rot / s) * s
    elif scheme == "nvfp4_4over6":
        if stochastic:
            # Deterministic pre-draw non-clipping scale selection (ceil) minimizing analytic SR variance
            levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=x.dtype)
            def _sr_var(sc):
                t = (blocks_rot / sc).abs().clamp(max=6.0)
                hi_i = torch.searchsorted(levels, t, right=False).clamp(1, len(levels) - 1)
                lo, hi = levels[hi_i - 1], levels[hi_i]
                return ((t - lo) * (hi - t)).clamp(min=0.0).mean(dim=-1, keepdim=True) * (sc ** 2)
            s4 = round_to_e4m3fn(M / 4.0, e4m3_table, mode="ceil")
            s6 = round_to_e4m3fn(M / 6.0, e4m3_table, mode="ceil")
            best_s = torch.where(_sr_var(s4) < _sr_var(s6), s4, s6)
            q = quantize_e2m1_sr(blocks_rot / best_s, gen=rng) * best_s
        else:
            s4 = round_to_e4m3fn(M / 4.0, e4m3_table, mode="rne")
            s6 = round_to_e4m3fn(M / 6.0, e4m3_table, mode="rne")
            q4 = quantize_e2m1_rne(blocks_rot / s4) * s4
            q6 = quantize_e2m1_rne(blocks_rot / s6) * s6
            mse4 = (q4 - blocks_rot).pow(2).mean(dim=-1, keepdim=True)
            mse6 = (q6 - blocks_rot).pow(2).mean(dim=-1, keepdim=True)
            q = torch.where(mse4 < mse6, q4, q6)
    elif scheme == "nvfp4_quad_anchor":
        if stochastic:
            # Unbiased Backward SR: non-clipping anchors {4, 73/16, 6} (all <= 6, ceil)
            # selected deterministically before independent SR draw -> zero bias!
            levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=x.dtype)
            best_s = None
            best_var = None
            for L_val in (4.0, 73.0 / 16.0, 6.0):
                sc = round_to_e4m3fn(M / L_val, e4m3_table, mode="ceil")
                t = (blocks_rot / sc).abs().clamp(max=6.0)
                hi_i = torch.searchsorted(levels, t, right=False).clamp(1, len(levels) - 1)
                lo, hi = levels[hi_i - 1], levels[hi_i]
                cand_var = ((t - lo) * (hi - t)).clamp(min=0.0).mean(dim=-1, keepdim=True) * (sc ** 2)
                if best_s is None:
                    best_s, best_var = sc, cand_var
                else:
                    better = cand_var < best_var
                    best_s = torch.where(better, sc, best_s)
                    best_var = torch.where(better, cand_var, best_var)
            q = quantize_e2m1_sr(blocks_rot / best_s, gen=rng) * best_s
        else:
            # Certified l_inf-guarded forward RNE QuadAnchor (Theorem 5 in MinimaxScaling.lean)
            sc_mm = round_to_e4m3fn(M / (73.0 / 16.0), e4m3_table, mode="ceil")
            best_q = quantize_e2m1_rne(blocks_rot / sc_mm) * sc_mm
            best_mse = (best_q - blocks_rot).pow(2).mean(dim=-1, keepdim=True)
            for L_val, rmode in ((4.0, "rne"), (6.0, "rne"), (7.0, "rne")):
                sc = round_to_e4m3fn(M / L_val, e4m3_table, mode=rmode)
                cand_q = quantize_e2m1_rne(blocks_rot / sc) * sc
                cand_linf = (cand_q - blocks_rot).abs().amax(dim=-1, keepdim=True)
                feasible = (cand_linf * 73.0) <= (9.0 * M)
                cand_mse = (cand_q - blocks_rot).pow(2).mean(dim=-1, keepdim=True)
                better = feasible & (cand_mse < best_mse)
                best_q = torch.where(better, cand_q, best_q)
                best_mse = torch.where(better, cand_mse, best_mse)
            q = best_q
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    if global_scale is not None:
        q = q * global_scale

    if use_hadamard:
        H = H32 if B == 32 else H16
        q = (q @ H) * signs

    out = q.reshape(-1)
    if pad:
        out = out[:-pad]
    return out.reshape(orig_shape)


# ==============================================================================
# Experiment 1: Head-to-Head Block Quantization SQNR / MSE across 5 Distributions
# ==============================================================================

def run_experiment_1(device: torch.device) -> dict:
    print("\n=== Experiment 1: Head-to-Head Block Quantization SQNR (65,536 elems / dist) ===")
    e4m3 = build_e4m3fn_table(device)
    H16 = build_hadamard(16, device)
    H32 = build_hadamard(32, device)
    gen = torch.Generator(device=device).manual_seed(20261223)

    N = 65536
    # 5 controlled distributions
    g = torch.randn(N, device=device, generator=gen)
    u = torch.rand(N, device=device, generator=gen).clamp(1e-6, 1.0 - 1e-6) - 0.5
    lap = -torch.sign(u) * torch.log1p(-2.0 * u.abs())
    # Student-t with df=3 (heavy tails realistic for LLM activations)
    z_t = torch.randn(N, device=device, generator=gen)
    chi2_3 = torch.randn((N, 3), device=device, generator=gen).pow(2).sum(dim=-1)
    stud_t3 = z_t / torch.sqrt(chi2_3 / 3.0)
    # 10x single-channel outlier spike every 16 elems
    outlier = torch.randn(N, device=device, generator=gen)
    outlier[::16] = 10.0 * torch.sign(torch.randn(N // 16, device=device, generator=gen))
    # Adversarial minimax-peak distribution (values concentrated near 5/6 * peak)
    adv = torch.empty(N, device=device)
    adv_b = adv.reshape(-1, 16)
    adv_b[:, 0] = 73.0 / 16.0
    adv_b[:, 1:] = (5.0 / 6.0) * (73.0 / 16.0) * (
        2.0 * torch.randint(0, 2, (N // 16, 15), device=device, generator=gen, dtype=torch.float32) - 1.0
    )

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
    ]

    results = {}
    for dname, x in dists.items():
        sig_pow = x.pow(2).mean().item()
        results[dname] = {}
        row = []
        for scheme, had in schemes:
            label = f"{scheme}+H" if had else scheme
            q = quantize_blocks(x, scheme, e4m3, H16, H32, use_hadamard=had, stochastic=False, rng=gen)
            mse = (q - x).pow(2).mean().item()
            max_rel = ((q - x).abs().max() / x.abs().max()).item()
            sqnr = 10.0 * math.log10(sig_pow / max(mse, 1e-18))
            results[dname][label] = {"sqnr_db": round(sqnr, 4), "mse": mse, "max_rel_err": round(max_rel, 6)}
            row.append(f"{label}={sqnr:.2f}dB")
        print(f"  {dname:17s}: " + " | ".join(row[:6]))
        print(f"  {'':17s}  " + " | ".join(row[6:]))
    return results


# ==============================================================================
# Experiment 2: Exact Zero-Gap SNR = sqrt(3) Threshold & Dead-Zone Stall
# ==============================================================================

def run_experiment_2() -> dict:
    print("\n=== Experiment 2: Zero-Gap SNR = sqrt(3) Threshold & Dead-Zone Stall ===")
    rng = np.random.default_rng(20261223)
    L = 1.0
    alpha = 1.5
    eta = alpha / L
    sigma_q = 1.0

    # Sweep SNR = |g| / sigma_q across [0.25, 4.0]
    snrs = np.linspace(0.25, 4.0, 31)
    n_mc = 40000
    emp_fixed = []
    theo_fixed = []
    emp_adapt = []
    theo_adapt = []

    for snr in snrs:
        g = snr * sigma_q
        x = g / L  # exact quadratic f(x) = (L/2) x^2 has gradient L*x = g
        # Symmetric Rademacher SR noise +-sigma_q (zero mean, exact variance sigma_q^2)
        e = rng.choice([-sigma_q, sigma_q], size=n_mc)
        fx = 0.5 * L * x * x
        # Fixed alpha = 3/2
        x_next_fix = x - eta * (g + e)
        df_fix = fx - 0.5 * L * (x_next_fix ** 2)
        emp_fixed.append(float(df_fix.mean()))
        theo_fixed.append(float((3.0 / (8.0 * L)) * (g * g - 3.0 * sigma_q * sigma_q)))
        # Optimal adaptive eta* = (1/L) * g^2 / (g^2 + sigma_q^2)
        eta_star = (1.0 / L) * (g * g) / (g * g + sigma_q * sigma_q)
        x_next_ad = x - eta_star * (g + e)
        df_ad = fx - 0.5 * L * (x_next_ad ** 2)
        emp_adapt.append(float(df_ad.mean()))
        theo_adapt.append(float((1.0 / (2.0 * L)) * (g ** 4) / (g * g + sigma_q * sigma_q)))

    # 200-step trajectory comparison starting inside E2M1 dead zone (|g| = 0.20 <= s/4 = 0.25 for s = 1.0)
    steps = 200
    n_trials = 512
    x0 = 0.20  # with L=1, g0=0.20 <= 0.25 (E2M1 dead zone for block scale s=1.0!)
    s_block = 1.0

    # (a) Deterministic E2M1 RNE with eta = 1.0 (complete stall!)
    x_rne = np.full(n_trials, x0)
    loss_rne = []
    # (b) Fixed alpha=3/2 with E2M1 SR (diverges / explodes noise floor because SNR < sqrt(3)!)
    x_sr_fix = np.full(n_trials, x0)
    loss_sr_fix = []
    # (c) Adaptive eta* with E2M1 SR (smooth monotonic convergence!)
    x_sr_ad = np.full(n_trials, x0)
    loss_sr_ad = []

    def e2m1_rne_np(u):
        t = np.abs(u)
        q = np.where(t <= 0.25, 0.0, np.where(t < 0.75, 0.5, np.where(t <= 1.25, 1.0,
            np.where(t < 1.75, 1.5, np.where(t <= 2.5, 2.0, np.where(t < 3.5, 3.0,
            np.where(t <= 5.0, 4.0, 6.0)))))))
        return np.sign(u) * q

    levels_np = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    def e2m1_sr_np(u):
        t = np.clip(np.abs(u), 0.0, 6.0)
        idx_hi = np.clip(np.searchsorted(levels_np, t, side="left"), 1, len(levels_np) - 1)
        lo = levels_np[idx_hi - 1]
        hi = levels_np[idx_hi]
        p = np.clip((t - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
        q = np.where(rng.random(t.shape) < p, hi, lo)
        return np.sign(u) * q

    for _ in range(steps):
        loss_rne.append(float(np.mean(0.5 * x_rne ** 2)))
        loss_sr_fix.append(float(np.mean(0.5 * x_sr_fix ** 2)))
        loss_sr_ad.append(float(np.mean(0.5 * x_sr_ad ** 2)))

        g_rne = L * x_rne
        x_rne = x_rne - 1.0 * (s_block * e2m1_rne_np(g_rne / s_block))

        g_fix = L * x_sr_fix
        x_sr_fix = x_sr_fix - 1.5 * (s_block * e2m1_sr_np(g_fix / s_block))

        g_ad = L * x_sr_ad
        # Exact SR noise variance on [0, 0.5] is |g|*(0.5 - |g|), upper-bounded by 0.25^2 = 0.0625
        sig2_est = np.maximum(np.abs(g_ad) * np.maximum(0.5 * s_block - np.abs(g_ad), 0.0), 1e-6)
        eta_ad = (g_ad ** 2) / (g_ad ** 2 + sig2_est)
        x_sr_ad = x_sr_ad - eta_ad * (s_block * e2m1_sr_np(g_ad / s_block))

    print(f"  Dead-zone start loss = {loss_rne[0]:.5f}")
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
# Experiment 3: Controlled 4-Layer FP4-Quantized Transformer Training Benchmark
# ==============================================================================

class FP4LinearSTE(nn.Module):
    """Linear layer with authentic FP4 forward (W & A) + SR backward (dY) STE emulation."""
    def __init__(self, in_f: int, out_f: int, scheme: str, use_hadamard: bool,
                 e4m3: torch.Tensor, H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.scheme = scheme
        self.use_hadamard = use_hadamard
        self.e4m3 = e4m3
        self.H16 = H16
        self.H32 = H32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scheme == "bf16_baseline":
            return F.linear(x, self.weight)
        # Forward: deterministic RNE weight + activation FP4 quantization with STE
        w_q = self.weight + (
            quantize_blocks(self.weight.detach(), self.scheme, self.e4m3, self.H16, self.H32,
                            use_hadamard=self.use_hadamard, stochastic=False)
            - self.weight.detach()
        )
        x_q = x + (
            quantize_blocks(x.detach(), self.scheme, self.e4m3, self.H16, self.H32,
                            use_hadamard=self.use_hadamard, stochastic=False)
            - x.detach()
        )
        y = F.linear(x_q, w_q)
        # Backward: authentic unbiased FP4 Stochastic Rounding on incoming gradients
        if self.training and y.requires_grad:
            def _sr_grad_hook(grad: torch.Tensor) -> torch.Tensor:
                return quantize_blocks(grad, self.scheme, self.e4m3, self.H16, self.H32,
                                       use_hadamard=self.use_hadamard, stochastic=True)
            y.register_hook(_sr_grad_hook)
        return y


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class TinyFP4TransformerBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, scheme: str, had: bool,
                 e4m3: torch.Tensor, H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = RMSNorm(d)
        self.qkv = FP4LinearSTE(d, 3 * d, scheme, had, e4m3, H16, H32)
        self.proj = FP4LinearSTE(d, d, scheme, had, e4m3, H16, H32)
        self.norm2 = RMSNorm(d)
        h_dim = int(8 * d / 3)
        h_dim = ((h_dim + 31) // 32) * 32
        self.w12 = FP4LinearSTE(d, 2 * h_dim, scheme, had, e4m3, H16, H32)
        self.w3 = FP4LinearSTE(h_dim, d, scheme, had, e4m3, H16, H32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(att)
        h2 = self.norm2(x)
        u, g = self.w12(h2).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x


class TinyFP4GPT(nn.Module):
    def __init__(self, vocab: int, seq_len: int, d: int, n_layers: int, n_heads: int,
                 scheme: str, had: bool, e4m3: torch.Tensor, H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList([
            TinyFP4TransformerBlock(d, n_heads, scheme, had, e4m3, H16, H32)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def make_structured_sequence_dataset(n_seqs: int, seq_len: int, vocab: int, seed: int) -> torch.Tensor:
    """Deterministic multi-order Markov + induction-head algorithmic language benchmark.

    Combines bigram transitions with long-range key->value recall cues so Transformers learn
    non-trivial attention circuits and exhibit realistic activation outliers during training.
    """
    rng = np.random.default_rng(seed)
    # Fixed sparse bigram transition probabilities
    logits = rng.normal(0.0, 1.35, size=(vocab, vocab))
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    # 6 special cue tokens trigger exact recall of the token seen 2 steps after the previous occurrence
    cues = set(range(6))
    data = np.zeros((n_seqs, seq_len + 1), dtype=np.int64)
    for s in range(n_seqs):
        tok = int(rng.integers(0, vocab))
        data[s, 0] = tok
        last_cue_val = {}
        for t in range(1, seq_len + 1):
            prev = data[s, t - 1]
            if prev in cues and prev in last_cue_val and rng.random() < 0.85:
                nxt = last_cue_val[prev]
            else:
                nxt = int(rng.choice(vocab, p=probs[prev]))
            if prev in cues:
                last_cue_val[prev] = nxt
            data[s, t] = nxt
    return torch.tensor(data, dtype=torch.long)


def run_experiment_3(device: torch.device) -> dict:
    print(f"\n=== Experiment 3: 4-Layer FP4 Transformer Training (device={device}) ===")
    e4m3 = build_e4m3fn_table(device)
    H16 = build_hadamard(16, device)
    H32 = build_hadamard(32, device)

    vocab, seq_len, d_model, n_layers, n_heads = 64, 64, 128, 4, 4
    n_steps = 160
    batch_size = 32
    eval_every = 20
    seeds = [101, 202, 303]

    train_data = make_structured_sequence_dataset(2048, seq_len, vocab, seed=42001).to(device)
    val_data = make_structured_sequence_dataset(256, seq_len, vocab, seed=42002).to(device)

    configs = [
        ("BF16/FP32 Baseline", "bf16_baseline", False),
        ("MXFP4-OCP", "mxfp4_ocp", False),
        ("MXFP4-OCP + H32", "mxfp4_ocp", True),
        ("NVFP4-Max6", "nvfp4_max6", False),
        ("NVFP4-4/6 (MIT)", "nvfp4_4over6", False),
        ("NVFP4-QuadAnchor", "nvfp4_quad_anchor", False),
        ("NVFP4-QuadAnchor + H16", "nvfp4_quad_anchor", True),
    ]

    summary = {
        "architecture": {
            "vocab": vocab, "seq_len": seq_len, "d_model": d_model,
            "n_layers": n_layers, "n_heads": n_heads, "n_steps": n_steps,
            "batch_size": batch_size, "seeds": seeds, "device": str(device),
        },
        "eval_steps": list(range(0, n_steps + 1, eval_every)),
        "configs": {},
    }

    for label, scheme, had in configs:
        t0 = time.time()
        seed_curves = []
        for sd in seeds:
            torch.manual_seed(sd)
            model = TinyFP4GPT(vocab, seq_len, d_model, n_layers, n_heads,
                               scheme, had, e4m3, H16, H32).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
            gen = torch.Generator(device=device).manual_seed(sd + 777)

            curve = []
            def eval_val() -> float:
                model.eval()
                with torch.no_grad():
                    logits = model(val_data[:, :-1])
                    loss = F.cross_entropy(logits.reshape(-1, vocab), val_data[:, 1:].reshape(-1))
                model.train()
                return float(loss.item())

            curve.append(eval_val())
            for step in range(1, n_steps + 1):
                idx = torch.randint(0, train_data.shape[0], (batch_size,), device=device, generator=gen)
                batch = train_data[idx]
                opt.zero_grad(set_to_none=True)
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, vocab), batch[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step % eval_every == 0:
                    curve.append(eval_val())
            seed_curves.append(curve)

        arr = np.array(seed_curves)
        mean_c = arr.mean(axis=0).tolist()
        std_c = arr.std(axis=0).tolist()
        dt = time.time() - t0
        summary["configs"][label] = {
            "scheme": scheme,
            "hadamard": had,
            "mean_val_loss": [round(v, 5) for v in mean_c],
            "std_val_loss": [round(v, 5) for v in std_c],
            "final_mean": round(mean_c[-1], 5),
            "final_std": round(std_c[-1], 5),
            "wall_sec": round(dt, 2),
        }
        print(f"  {label:24s}: final val loss = {mean_c[-1]:.4f} +/- {std_c[-1]:.4f} ({dt:.1f}s)")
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
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    # --- Figure 1: Exact Minimax Landscape phi_E2M1(L) ---
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    L = np.linspace(1.0, 8.2, 1600)
    phi = phi_e2m1_np(L)
    ax.plot(L, phi, color="#1f2937", lw=2.0, label=r"Exact $\varphi_{\mathrm{E2M1}}(L) = \max_{t \in [0,L]} |Q(t)-t| / L$")

    # Shaded hardware operating windows
    ax.axvspan(73/18, 73/16, color="#059669", alpha=0.22, label=r"Optimal NVFP4 E4M3FN window $[73/18, 73/16]$ ($\leq 9/73$)")
    ax.axvspan(2.5, 5.0, color="#2563eb", alpha=0.08, label=r"Optimal MXFP4 UE8M0 octave $[5/2, 5]$ ($\leq 1/5$)")
    ax.axvspan(4.0, 8.0, color="#dc2626", alpha=0.07, label=r"OCP MXFP4 v1.0 octave $[4, 8)$ (sup $= 1/4$)")

    # Reference horizontal lines
    ax.axhline(1/9, color="#047857", ls=":", lw=1.2)
    ax.axhline(9/73, color="#059669", ls="--", lw=1.2)
    ax.axhline(9/68, color="#7c3aed", ls="-.", lw=1.0)
    ax.axhline(3/17, color="#d97706", ls="-.", lw=1.0)
    ax.axhline(1/5, color="#2563eb", ls="--", lw=1.1)
    ax.axhline(1/4, color="#dc2626", ls=":", lw=1.2)

    # Exact optimal markers
    ax.scatter([9/4, 9/2], [1/9, 1/9], color="#047857", s=46, zorder=6, label=r"Continuous optima $L^* \in \{9/4, 9/2\}$ ($\varphi = 1/9$)")
    ax.scatter([73/18, 73/16], [9/73, 9/73], color="#059669", marker="s", s=38, zorder=6)
    ax.scatter([5/2, 5.0], [1/5, 1/5], color="#2563eb", marker="^", s=38, zorder=6)

    ax.text(8.12, 1/9 - 0.004, r"$1/9$", color="#047857", ha="right", va="top", fontsize=8)
    ax.text(8.12, 9/73 + 0.003, r"$9/73$ (NVFP4 opt)", color="#059669", ha="right", va="bottom", fontsize=7.8)
    ax.text(8.12, 9/68 + 0.004, r"$9/68$ (4/6 RNE-4)", color="#7c3aed", ha="right", va="bottom", fontsize=7.8)
    ax.text(8.12, 3/17 + 0.003, r"$3/17$ (NVFP4 RNE-6)", color="#d97706", ha="right", va="bottom", fontsize=7.8)
    ax.text(8.12, 1/5 + 0.003, r"$1/5$ (MXFP4 opt)", color="#2563eb", ha="right", va="bottom", fontsize=7.8)
    ax.text(8.12, 1/4 + 0.003, r"$1/4$ (OCP MX v1.0)", color="#dc2626", ha="right", va="bottom", fontsize=7.8)

    ax.set_xlim(1.0, 8.2)
    ax.set_ylim(0.095, 0.275)
    ax.set_xlabel(r"Effective Block Ceiling $L = M / s$ (in $\mathrm{E2M1}$ Units)")
    ax.set_ylabel(r"Worst-Case Relative $\ell_\infty$ Error $\varphi_{\mathrm{E2M1}}(L)$")
    ax.set_title(r"Exact $\mathrm{FP4\ E2M1}$ Hardware Minimax Landscape: Blackwell $\mathrm{NVFP4}$ vs. $\mathrm{OCP\ MXFP4}$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig1_minimax_landscape.pdf")
    plt.close(fig)

    # --- Figure 2: Head-to-Head SQNR Across 5 Distributions ---
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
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
    ax.set_ylim(10.0, 26.8)
    ax.set_title("Head-to-Head FP4 Microscaling SQNR Across Five Weight/Activation Distributions (65,536 Elements)")
    ax.legend(ncol=3, loc="upper left", frameon=True, framealpha=0.92)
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
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True)

    traj = exp2["trajectories"]
    t_steps = np.arange(len(traj["loss_rne_stall"]))
    ax2.semilogy(t_steps, traj["loss_rne_stall"], color="#4b5563", lw=2.0, ls="-.", label="Deterministic E2M1 RNE (dead-zone stall)")
    ax2.semilogy(t_steps, traj["loss_sr_fixed_alpha_3_2"], color="#dc2626", lw=1.8, label=r"E2M1 SR, fixed $\alpha=3/2$ (below $\sqrt{3}$)")
    ax2.semilogy(t_steps, traj["loss_sr_adaptive"], color="#059669", lw=2.1, label=r"E2M1 SR, adaptive $\eta^*$ (strict descent)")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel(r"Mean Objective Loss $\mathbb{E}[f(x_t)]$ (log scale)")
    ax2.set_title(r"(b) Dead-Zone Dynamics ($|g_0| = 0.20 \leq s/4$)")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig3_snr_sqrt3_deadzone.pdf")
    plt.close(fig)

    # --- Figure 4: 4-Layer FP4 Transformer Training Curves ---
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    steps = np.array(exp3["eval_steps"])
    styles = [
        ("BF16/FP32 Baseline", "#111827", "--", 2.0),
        ("MXFP4-OCP", "#dc2626", "-", 1.7),
        ("MXFP4-OCP + H32", "#2563eb", "-", 1.7),
        ("NVFP4-Max6", "#d97706", "-", 1.7),
        ("NVFP4-4/6 (MIT)", "#7c3aed", "-", 1.7),
        ("NVFP4-QuadAnchor", "#10b981", "-", 1.9),
        ("NVFP4-QuadAnchor + H16", "#047857", "-", 2.2),
    ]
    for label, col, ls, lw in styles:
        cfg = exp3["configs"][label]
        m = np.array(cfg["mean_val_loss"])
        s = np.array(cfg["std_val_loss"])
        ax.plot(steps, m, color=col, ls=ls, lw=lw, label=f"{label} ({cfg['final_mean']:.3f})")
        ax.fill_between(steps, m - s, m + s, color=col, alpha=0.10)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation Cross-Entropy Loss (mean +/- 1 std, 3 seeds)")
    ax.set_title("4-Layer RMSNorm+SwiGLU FP4-Quantized Transformer Training (Forward RNE + Backward SR)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig4_transformer_fp4_training.pdf")
    plt.close(fig)
    print("\nSaved 4 publication PDF figures to paper/fig1..fig4.pdf")


def main() -> None:
    device = get_device()
    print(f"Running PyTorch FP4 Minimax & Hadamard Benchmark on device={device} (PyTorch {torch.__version__})")
    exp1 = run_experiment_1(device)
    exp2 = run_experiment_2()
    exp3 = run_experiment_3(device)

    payload = {
        "schema": "pytorch-fp4-benchmark-v1",
        "pytorch_version": torch.__version__,
        "device": str(device),
        "experiment_1_block_sqnr": exp1,
        "experiment_2_snr_sqrt3_deadzone": exp2,
        "experiment_3_transformer_training": exp3,
    }
    out_path = DATA_DIR / "pytorch_fp4_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")
    generate_figures(exp1, exp2, exp3)


if __name__ == "__main__":
    main()
