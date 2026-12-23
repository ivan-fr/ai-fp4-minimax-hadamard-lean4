#!/usr/bin/env python3
"""
Real FineWeb-10B (kjj0/fineweb10B-gpt2, pinned revision & SHA-256) 53M Modern GPT
FP4 Microscaling Numerical-Emulation Pretraining Benchmark
(RoPE + QK-Norm + SwiGLU + Flash SDPA) on NVIDIA RTX PRO 6000 Blackwell (CUDA).

IMPORTANT EXECUTION SCOPE:
  All linear layers quantize-dequantize weights, activations, and backward gradients
  through exact TorchInductor-fused FP4 (E2M1 + hardware FP8 E4M3FN / UE8M0) kernels
  and execute matrix multiplications in BF16 via `torch.amp.autocast("cuda", bfloat16)`.
  Accordingly, this harness measures exact *numerical FP4 quantization effects* and
  emulation kernel overhead, NOT native Blackwell FP4 Tensor Core GEMM throughput.

Evaluates forward-RNE (W & A) + backward-SR (dY -> dX, dW) FP4 training across:
  1. BF16 Baseline (reference ceiling)
  2. MXFP4-OCP v1.0 (B=32, UE8M0 floor [4, 8))
  3. MXFP4-OCP v1.0 + H32 (randomized Walsh-Hadamard)
  4. NVFP4-Max6 (B=16, FP8 E4M3FN RNE-6 fwd + non-clipping ceil-6 SR bwd)
  5. NVFP4-Max6 + H16 (matched Hadamard control)
  6. NVFP4-4/6 (MIT, B=16, adaptive {4, 6} fwd + deterministic-variance unbiased SR bwd)
  7. NVFP4-QuadAnchor (ours, B=16, l_inf-guarded {4, 73/16c, 6, 7} fwd + {4, 73/16c, 6} unbiased SR bwd)
  8. NVFP4-QuadAnchor + H16 (ours, randomized Walsh-Hadamard H16)

Also runs a Real-GPT Weight & Live-Activation SQNR Audit on the trained BF16 checkpoint
and supports `--bench-kernel` for reproducible CUDA-event kernel timing (8.39M elements).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Immutable FineWeb-10B Pinned Loader (Exact HF Commit + SHA-256 Verification)
# ==============================================================================

FINEWEB_REPO = "kjj0/fineweb10B-gpt2"
FINEWEB_REVISION = "889765ea1f903759787add96995d81171b632d0c"
FINEWEB_SHA256 = {
    "fineweb_val_000000.bin": "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640",
    "fineweb_train_000001.bin": "771fa4a99b9fe0946ffb6e848b4ba5c6a9b0fe87860ebf03bc2c1c7e45f8178e",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_fineweb_shard(fname: str, dest_dir: pathlib.Path) -> pathlib.Path:
    dest = dest_dir / fname
    expected = FINEWEB_SHA256[fname]
    if not (dest.is_file() and dest.stat().st_size > 1_000_000):
        url = f"https://huggingface.co/datasets/{FINEWEB_REPO}/resolve/{FINEWEB_REVISION}/{fname}"
        print(f"[DATA] Downloading pinned {fname} @ {FINEWEB_REVISION[:12]} ...")
        urllib.request.urlretrieve(url, dest)
    actual = sha256_file(dest)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {fname}: got {actual}, expected {expected}")
    print(f"[DATA] Verified {fname} SHA-256 = {actual}")
    return dest


def load_fineweb_bin(path: pathlib.Path) -> torch.Tensor:
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520, f"Unexpected FineWeb magic {header[0]}"
    num_tokens = int(header[2])
    tokens = np.fromfile(path, dtype=np.uint16, offset=256 * 4, count=num_tokens)
    return torch.from_numpy(tokens.astype(np.int32))


# ==============================================================================
# 2. Fast GPU-Native Exact Hardware FP4 Quantizers (TorchInductor-Fused on CUDA)
# ==============================================================================

E4M3_MIN_POS = 1.0 / 512.0
E4M3_MAX_FIN = 448.0


def build_hadamard(B: int, device: torch.device) -> torch.Tensor:
    H = torch.empty((B, B), dtype=torch.float32, device=device)
    s = 1.0 / math.sqrt(B)
    for i in range(B):
        for j in range(B):
            H[i, j] = -s if ((i & j).bit_count() & 1) else s
    return H


def _round_e4m3fn_rne(s: torch.Tensor) -> torch.Tensor:
    return s.clamp(min=E4M3_MIN_POS, max=E4M3_MAX_FIN).to(torch.float8_e4m3fn).to(torch.float32)


def _round_e4m3fn_ceil(s: torch.Tensor) -> torch.Tensor:
    s_c = s.clamp(min=E4M3_MIN_POS, max=E4M3_MAX_FIN)
    s_fp8 = s_c.to(torch.float8_e4m3fn)
    s_rne = s_fp8.to(torch.float32)
    bits = s_fp8.view(torch.uint8)
    bits_ceil = torch.where(
        s_rne < s_c,
        (bits.to(torch.int16) + 1).clamp(max=126).to(torch.uint8),
        bits,
    )
    return bits_ceil.view(torch.float8_e4m3fn).to(torch.float32)


def round_e4m3fn_gpu(s: torch.Tensor, mode: str = "rne") -> torch.Tensor:
    return _round_e4m3fn_rne(s) if mode == "rne" else _round_e4m3fn_ceil(s)


def self_check_e4m3fn_ceil(device: torch.device) -> None:
    """Verify bit-for-bit that hardware FP8 E4M3FN RNE (125 midpoints) & Ceil match the 126-code table."""
    ref = []
    for c in range(1, 127):
        exp, mant = c // 8, c % 8
        if exp == 0:
            v = mant / 512.0
        elif exp < 10:
            v = (8 + mant) / float(1 << (10 - exp))
        else:
            v = float((8 + mant) * (1 << (exp - 10)))
        ref.append(v)
    ref_t = torch.tensor(ref, dtype=torch.float32, device=device)
    mid = (ref_t[:-1] + ref_t[1:]) * 0.5
    # Verify NVIDIA official tie-to-even-code convention across all 125 midpoints
    exp_rne = torch.where((torch.arange(2, 127, device=device) % 2) == 0, ref_t[1:], ref_t[:-1])
    got_rne = round_e4m3fn_gpu(mid, mode="rne")
    assert torch.equal(got_rne, exp_rne), "E4M3FN hardware RNE tie-to-even mismatch!"
    probes = torch.cat([
        ref_t,
        mid,
        ref_t[:-1] * (1.0 + 1e-5),
        ref_t[1:] * (1.0 - 1e-5),
    ])
    got = round_e4m3fn_gpu(probes, mode="ceil")
    idx = torch.searchsorted(ref_t, probes.clamp(E4M3_MIN_POS, E4M3_MAX_FIN), right=False).clamp(0, 125)
    exp_t = ref_t[idx]
    max_diff = (got - exp_t).abs().max().item()
    assert max_diff == 0.0, f"E4M3FN hardware ceil mismatch: max_diff={max_diff}"
    print("[SELF-CHECK] Hardware FP8 E4M3FN RNE (125/125 ties) & Ceil verified bit-exact across all 126 scales!")


def _round_ue8m0_ocp(s: torch.Tensor) -> torch.Tensor:
    s_c = s.clamp(min=2.0 ** -126, max=2.0 ** 126)
    return torch.exp2(torch.floor(torch.log2(s_c)).clamp(-126.0, 126.0))


def _round_ue8m0_ceil(s: torch.Tensor) -> torch.Tensor:
    s_c = s.clamp(min=2.0 ** -126, max=2.0 ** 126)
    return torch.exp2(torch.ceil(torch.log2(s_c)).clamp(-126.0, 126.0))


def _quant_e2m1_rne(u: torch.Tensor) -> torch.Tensor:
    t = u.abs()
    q = torch.where(
        t <= 0.25, 0.0,
        torch.where(
            t < 0.75, 0.5,
            torch.where(
                t <= 1.25, 1.0,
                torch.where(
                    t < 1.75, 1.5,
                    torch.where(
                        t <= 2.5, 2.0,
                        torch.where(
                            t < 3.5, 3.0,
                            torch.where(t <= 5.0, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    return torch.copysign(q, u)


def _e2m1_bracket(tc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    lo = torch.where(
        tc < 0.5, 0.0,
        torch.where(
            tc < 1.0, 0.5,
            torch.where(
                tc < 1.5, 1.0,
                torch.where(
                    tc < 2.0, 1.5,
                    torch.where(
                        tc < 3.0, 2.0,
                        torch.where(tc < 4.0, 3.0, 4.0),
                    ),
                ),
            ),
        ),
    )
    hi = torch.where(
        tc < 0.5, 0.5,
        torch.where(
            tc < 1.0, 1.0,
            torch.where(
                tc < 1.5, 1.5,
                torch.where(
                    tc < 2.0, 2.0,
                    torch.where(
                        tc < 3.0, 3.0,
                        torch.where(tc < 4.0, 4.0, 6.0),
                    ),
                ),
            ),
        ),
    )
    return lo, hi


def _quant_e2m1_sr(u: torch.Tensor, rnd: torch.Tensor) -> torch.Tensor:
    tc = u.abs().clamp(min=0.0, max=6.0)
    lo, hi = _e2m1_bracket(tc)
    prob = ((tc - lo) / (hi - lo)).clamp(0.0, 1.0)
    q = torch.where(rnd < prob, hi, lo)
    return torch.copysign(q, u)


def _sr_var_e2m1(u: torch.Tensor) -> torch.Tensor:
    tc = u.abs().clamp(min=0.0, max=6.0)
    lo, hi = _e2m1_bracket(tc)
    return ((tc - lo) * (hi - tc)).clamp(min=0.0)


def _q_mxfp4_ocp_rne(work: torch.Tensor) -> torch.Tensor:
    M = work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s = _round_ue8m0_ocp(M * 0.25)
    return _quant_e2m1_rne(work / s) * s


def _q_mxfp4_ocp_sr(work: torch.Tensor, rnd: torch.Tensor) -> torch.Tensor:
    M = work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s = _round_ue8m0_ocp(M * 0.25)
    return _quant_e2m1_sr(work / s, rnd) * s


def _q_mxfp4_minimax_rne(work: torch.Tensor) -> torch.Tensor:
    M = work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s = _round_ue8m0_ceil(M * 0.2)
    return _quant_e2m1_rne(work / s) * s


def _q_nvfp4_max6_rne(work: torch.Tensor) -> torch.Tensor:
    gs = work.abs().amax().clamp(min=1e-30) / (448.0 * 4.0)
    w = work / gs
    M = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s = _round_e4m3fn_rne(M / 6.0)
    return (_quant_e2m1_rne(w / s) * s) * gs


def _q_nvfp4_max6_sr(work: torch.Tensor, rnd: torch.Tensor) -> torch.Tensor:
    gs = work.abs().amax().clamp(min=1e-30) / (448.0 * 4.0)
    w = work / gs
    M = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s = _round_e4m3fn_ceil(M / 6.0)
    return (_quant_e2m1_sr(w / s, rnd) * s) * gs


def _q_nvfp4_4over6_rne(work: torch.Tensor) -> torch.Tensor:
    gs = work.abs().amax().clamp(min=1e-30) / (448.0 * 4.0)
    w = work / gs
    M = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s4 = _round_e4m3fn_rne(M * 0.25)
    s6 = _round_e4m3fn_rne(M / 6.0)
    q4 = _quant_e2m1_rne(w / s4) * s4
    q6 = _quant_e2m1_rne(w / s6) * s6
    m4 = (q4 - w).square().mean(dim=-1, keepdim=True)
    m6 = (q6 - w).square().mean(dim=-1, keepdim=True)
    return torch.where(m4 < m6, q4, q6) * gs


def _q_nvfp4_4over6_sr(work: torch.Tensor, rnd: torch.Tensor) -> torch.Tensor:
    gs = work.abs().amax().clamp(min=1e-30) / (448.0 * 4.0)
    w = work / gs
    M = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s4 = _round_e4m3fn_ceil(M * 0.25)
    s6 = _round_e4m3fn_ceil(M / 6.0)
    v4 = _sr_var_e2m1(w / s4).mean(dim=-1, keepdim=True) * (s4 * s4)
    v6 = _sr_var_e2m1(w / s6).mean(dim=-1, keepdim=True) * (s6 * s6)
    best_s = torch.where(v4 < v6, s4, s6)
    return (_quant_e2m1_sr(w / best_s, rnd) * best_s) * gs


def _q_nvfp4_quad_rne(work: torch.Tensor) -> torch.Tensor:
    """Certified l_inf-guarded QuadAnchor forward RNE (Theorem 5 in MinimaxScaling.lean):
    initializes at certified minimax (73/16, ceil) and accepts {4 RNE, 6 RNE, 7 RNE}
    only when 73 * max|cand - w| <= 9 * M (strict 9/73 guard in normal E4M3FN domain).
    """
    gs = work.abs().amax().clamp(min=1e-30) / (448.0 * 4.0)
    w = work / gs
    M = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s2 = _round_e4m3fn_ceil(M * (16.0 / 73.0))
    bq = _quant_e2m1_rne(w / s2) * s2
    bm = (bq - w).square().mean(dim=-1, keepdim=True)
    budget73 = 9.0 * M
    for s_raw in (M * 0.25, M / 6.0, M / 7.0):
        sc = _round_e4m3fn_rne(s_raw)
        cq = _quant_e2m1_rne(w / sc) * sc
        clinf = (cq - w).abs().amax(dim=-1, keepdim=True)
        cm = (cq - w).square().mean(dim=-1, keepdim=True)
        better = ((clinf * 73.0) <= budget73) & (cm < bm)
        bq = torch.where(better, cq, bq)
        bm = torch.where(better, cm, bm)
    return bq * gs


def _q_nvfp4_quad_sr(work: torch.Tensor, rnd: torch.Tensor) -> torch.Tensor:
    gs = work.abs().amax().clamp(min=1e-30) / (448.0 * 4.0)
    w = work / gs
    M = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s1 = _round_e4m3fn_ceil(M * 0.25)
    s2 = _round_e4m3fn_ceil(M * (16.0 / 73.0))
    s3 = _round_e4m3fn_ceil(M / 6.0)
    v1 = _sr_var_e2m1(w / s1).mean(dim=-1, keepdim=True) * (s1 * s1)
    v2 = _sr_var_e2m1(w / s2).mean(dim=-1, keepdim=True) * (s2 * s2)
    v3 = _sr_var_e2m1(w / s3).mean(dim=-1, keepdim=True) * (s3 * s3)
    best_s = torch.where(v2 < v1, s2, s1)
    best_v = torch.minimum(v1, v2)
    best_s = torch.where(v3 < best_v, s3, best_s)
    return (_quant_e2m1_sr(w / best_s, rnd) * best_s) * gs


COMPILED_KERNELS: Dict[Tuple[str, bool], object] = {}


def get_compiled_kernel(scheme: str, stochastic: bool):
    key = (scheme, stochastic)
    if key not in COMPILED_KERNELS:
        raw_map = {
            ("mxfp4_ocp", False): _q_mxfp4_ocp_rne,
            ("mxfp4_ocp", True): _q_mxfp4_ocp_sr,
            ("mxfp4_minimax", False): _q_mxfp4_minimax_rne,
            ("nvfp4_max6", False): _q_nvfp4_max6_rne,
            ("nvfp4_max6", True): _q_nvfp4_max6_sr,
            ("nvfp4_4over6", False): _q_nvfp4_4over6_rne,
            ("nvfp4_4over6", True): _q_nvfp4_4over6_sr,
            ("nvfp4_quad_anchor", False): _q_nvfp4_quad_rne,
            ("nvfp4_quad_anchor", True): _q_nvfp4_quad_sr,
        }
        fn = raw_map[key]
        COMPILED_KERNELS[key] = torch.compile(fn, dynamic=True)
    return COMPILED_KERNELS[key]


@torch.no_grad()
def quantize_fp4_tensor(
    x: torch.Tensor,
    scheme: str,
    use_hadamard: bool,
    stochastic: bool,
    H16: torch.Tensor,
    H32: torch.Tensor,
) -> torch.Tensor:
    """TorchInductor-fused GPU-native blockwise FP4 microscaling."""
    if scheme == "bf16_baseline":
        return x
    orig_dtype = x.dtype
    orig_shape = x.shape
    B = 32 if scheme.startswith("mxfp4") else 16
    xf = x.float().reshape(-1, B)

    if use_hadamard:
        H = H32 if B == 32 else H16
        signs = torch.where(
            torch.randint(0, 2, (xf.shape[0], B), device=x.device, dtype=torch.uint8) == 1,
            1.0,
            -1.0,
        )
        work = (xf * signs) @ H.T
    else:
        signs = None
        work = xf

    kfn = get_compiled_kernel(scheme, stochastic)
    if stochastic:
        rnd = torch.rand_like(work)
        q = kfn(work, rnd)
    else:
        q = kfn(work)

    if use_hadamard:
        H = H32 if B == 32 else H16
        q = (q @ H) * signs

    return q.reshape(orig_shape).to(orig_dtype)


class FP4LinearFunction(torch.autograd.Function):
    """Authentic FP4 GEMM STE:
    - Forward:  Y = X_q @ W_q^T (deterministic RNE quantization)
    - Backward: dY_q = SR(dY), dX = dY_q @ W_q, dW = dY_q^T @ X_q
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, scheme: str, use_hadamard: bool,
                H16: torch.Tensor, H32: torch.Tensor) -> torch.Tensor:
        x_q = quantize_fp4_tensor(x, scheme, use_hadamard, False, H16, H32)
        w_q = quantize_fp4_tensor(weight, scheme, use_hadamard, False, H16, H32)
        ctx.save_for_backward(x_q, w_q)
        ctx.scheme = scheme
        ctx.use_hadamard = use_hadamard
        ctx.H16 = H16
        ctx.H32 = H32
        return F.linear(x_q, w_q)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_q, w_q = ctx.saved_tensors
        dy_q = quantize_fp4_tensor(grad_out, ctx.scheme, ctx.use_hadamard, True, ctx.H16, ctx.H32)
        # Flatten leading dims for clean GEMM
        dy_2d = dy_q.reshape(-1, dy_q.shape[-1])
        xq_2d = x_q.reshape(-1, x_q.shape[-1])
        grad_x = (dy_2d @ w_q).reshape_as(x_q)
        grad_w = dy_2d.T @ xq_2d
        return grad_x, grad_w, None, None, None, None


class FP4Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int, scheme: str, use_hadamard: bool,
                 H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.scheme = scheme
        self.use_hadamard = use_hadamard
        self.H16 = H16
        self.H32 = H32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scheme == "bf16_baseline":
            return F.linear(x, self.weight)
        return FP4LinearFunction.apply(x, self.weight, self.scheme, self.use_hadamard, self.H16, self.H32)


# ==============================================================================
# 3. Modern 49M GPT Architecture (RoPE + QK-Norm + SwiGLU + Flash SDPA)
# ==============================================================================

@dataclass
class FP4GPTConfig:
    vocab_size: int = 50304
    seq_len: int = 512
    n_layer: int = 8
    n_head: int = 8       # head_dim = 64
    n_embd: int = 512
    d_ff: int = 1536      # multiple of both 16 and 32!


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


class Rotary(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 1024, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, :, None, :].bfloat16(), persistent=False)
        self.register_buffer("sin", freqs.sin()[None, :, None, :].bfloat16(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        cos = self.cos[:, :T].to(x.dtype)
        sin = self.sin[:, :T].to(x.dtype)
        d = x.size(-1) // 2
        x1, x2 = x[..., :d], x[..., d:]
        return torch.cat([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: FP4GPTConfig, scheme: str, had: bool, H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = FP4Linear(cfg.n_embd, 3 * cfg.n_embd, scheme, had, H16, H32)
        self.proj = FP4Linear(cfg.n_embd, cfg.n_embd, scheme, had, H16, H32)
        nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def forward(self, x: torch.Tensor, rotary: Rotary) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = rms_norm(q.view(B, T, self.n_head, self.head_dim))
        k = rms_norm(k.view(B, T, self.n_head, self.head_dim))
        v = v.view(B, T, self.n_head, self.head_dim)
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: FP4GPTConfig, scheme: str, had: bool, H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.w12 = FP4Linear(cfg.n_embd, 2 * cfg.d_ff, scheme, had, H16, H32)
        self.w3 = FP4Linear(cfg.d_ff, cfg.n_embd, scheme, had, H16, H32)
        nn.init.normal_(self.w3.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(u) * g)


class Block(nn.Module):
    def __init__(self, cfg: FP4GPTConfig, scheme: str, had: bool, H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.attn = CausalSelfAttention(cfg, scheme, had, H16, H32)
        self.mlp = SwiGLUMLP(cfg, scheme, had, H16, H32)

    def forward(self, x: torch.Tensor, rotary: Rotary) -> torch.Tensor:
        x = x + self.attn(rms_norm(x), rotary)
        x = x + self.mlp(rms_norm(x))
        return x


class FP4ModernGPT(nn.Module):
    def __init__(self, cfg: FP4GPTConfig, scheme: str, had: bool, H16: torch.Tensor, H32: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        nn.init.normal_(self.wte.weight, std=0.02)
        self.rotary = Rotary(cfg.n_embd // cfg.n_head, max_seq_len=cfg.seq_len)
        self.blocks = nn.ModuleList([Block(cfg, scheme, had, H16, H32) for _ in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = rms_norm(self.wte(idx))
        for blk in self.blocks:
            x = blk(x, self.rotary)
        logits = self.lm_head(rms_norm(x))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)) if targets is not None else None
        return logits, loss


# ==============================================================================
# 4. Real Trained-GPT Weights & Live Activations SQNR Audit
# ==============================================================================

@torch.no_grad()
def audit_real_gpt_tensors(
    bf16_model: FP4ModernGPT,
    val_tokens: torch.Tensor,
    cfg: FP4GPTConfig,
    device: torch.device,
    H16: torch.Tensor,
    H32: torch.Tensor,
) -> dict:
    """Measure exact FP4 SQNR on real trained FineWeb GPT weights & live forward activations."""
    bf16_model.eval()
    # Collect live activations entering each FP4Linear on 8 validation sequences
    acts: List[torch.Tensor] = []
    hooks = []
    for m in bf16_model.modules():
        if isinstance(m, FP4Linear):
            hooks.append(m.register_forward_hook(lambda mod, inp, out: acts.append(inp[0].detach())))
    starts = torch.arange(0, 8 * cfg.seq_len, cfg.seq_len)
    batch = torch.stack([val_tokens[s : s + cfg.seq_len] for s in starts]).to(device, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        bf16_model(batch)
    for h in hooks:
        h.remove()

    weights = [m.weight.detach() for m in bf16_model.modules() if isinstance(m, FP4Linear)]
    schemes = [
        ("mxfp4_ocp", False),
        ("mxfp4_ocp", True),
        ("mxfp4_minimax", False),
        ("nvfp4_max6", False),
        ("nvfp4_4over6", False),
        ("nvfp4_quad_anchor", False),
        ("nvfp4_quad_anchor", True),
    ]
    out = {"weights_sqnr_db": {}, "activations_sqnr_db": {}, "num_linear_layers": len(weights)}
    print("\n=== Real Trained FineWeb GPT Weights & Live Activations FP4 SQNR Audit ===")
    for sc, had in schemes:
        lbl = f"{sc}+H" if had else sc
        w_sig, w_err = 0.0, 0.0
        for w in weights:
            q = quantize_fp4_tensor(w, sc, had, False, H16, H32)
            w_sig += float(w.float().square().sum().item())
            w_err += float((q.float() - w.float()).square().sum().item())
        w_sqnr = 10.0 * math.log10(w_sig / max(w_err, 1e-18))

        a_sig, a_err = 0.0, 0.0
        for a in acts:
            q = quantize_fp4_tensor(a, sc, had, False, H16, H32)
            a_sig += float(a.float().square().sum().item())
            a_err += float((q.float() - a.float()).square().sum().item())
        a_sqnr = 10.0 * math.log10(a_sig / max(a_err, 1e-18))

        out["weights_sqnr_db"][lbl] = round(w_sqnr, 4)
        out["activations_sqnr_db"][lbl] = round(a_sqnr, 4)
        print(f"  {lbl:22s}: real GPT weights = {w_sqnr:.3f} dB | real GPT activations = {a_sqnr:.3f} dB")
    return out


# ==============================================================================
# 5. Main Training Harness
# ==============================================================================

def get_batch(tokens: torch.Tensor, step_idx: int, batch_size: int, seq_len: int, device: torch.device):
    """Deterministic non-overlapping stream of FineWeb token chunks (100% identical across all configs!)."""
    stride = batch_size * seq_len
    base = (step_idx * stride) % (len(tokens) - stride - 1)
    chunk = tokens[base : base + stride + 1].to(device, dtype=torch.long, non_blocking=True)
    x = chunk[:-1].view(batch_size, seq_len)
    y = chunk[1:].view(batch_size, seq_len)
    return x, y


@torch.no_grad()
def evaluate_val(model: FP4ModernGPT, val_tokens: torch.Tensor, cfg: FP4GPTConfig,
                 batch_size: int, val_batches: int, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(val_batches):
            x, y = get_batch(val_tokens, i, batch_size, cfg.seq_len, device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def run_config(
    label: str,
    scheme: str,
    had: bool,
    cfg: FP4GPTConfig,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    steps: int,
    batch_size: int,
    grad_accum: int,
    eval_every: int,
    lr_max: float,
    seed: int,
    device: torch.device,
    H16: torch.Tensor,
    H32: torch.Tensor,
    return_model: bool = False,
) -> Tuple[dict, Optional[FP4ModernGPT]]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = FP4ModernGPT(cfg, scheme, had, H16, H32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    warmup = max(20, steps // 15)

    def lr_at(s: int) -> float:
        if s < warmup:
            return lr_max * (s + 1) / warmup
        prog = (s - warmup) / max(1, steps - warmup)
        return lr_max * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))

    eval_steps: List[int] = []
    val_losses: List[float] = []
    train_losses: List[float] = []
    tok_per_step = batch_size * grad_accum * cfg.seq_len

    # Initial validation loss (step 0)
    v0 = evaluate_val(model, val_tokens, cfg, batch_size, val_batches=16, device=device)
    eval_steps.append(0)
    val_losses.append(round(v0, 5))

    torch.cuda.synchronize()
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        lr_cur = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(grad_accum):
            stream_idx = (step - 1) * grad_accum + micro
            x, y = get_batch(train_tokens, stream_idx, batch_size, cfg.seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_losses.append(step_loss)

        if step % eval_every == 0 or step == steps:
            vl = evaluate_val(model, val_tokens, cfg, batch_size, val_batches=16, device=device)
            eval_steps.append(step)
            val_losses.append(round(vl, 5))
            elapsed = time.time() - t0
            tps = (step * tok_per_step) / max(elapsed, 1e-6)
            print(f"  [{label:26s}] step {step:4d}/{steps} | train={step_loss:.4f} | val={vl:.4f} | ppl={math.exp(min(vl,20)):.2f} | {tps/1e3:.1f}k tok/s | {elapsed:.1f}s", flush=True)

    torch.cuda.synchronize()
    wall_s = time.time() - t0
    final_val = val_losses[-1]
    res = {
        "label": label,
        "scheme": scheme,
        "hadamard": had,
        "seed": seed,
        "steps": steps,
        "tokens_trained": steps * tok_per_step,
        "eval_steps": eval_steps,
        "val_losses": val_losses,
        "final_val_loss": final_val,
        "final_val_ppl": round(math.exp(min(final_val, 20.0)), 4),
        "mean_last20_train_loss": round(float(np.mean(train_losses[-20:])), 5),
        "wall_sec": round(wall_s, 2),
        "tokens_per_sec": round((steps * tok_per_step) / max(wall_s, 1e-6), 1),
    }
    return res, (model if return_model else None)


@torch.no_grad()
def benchmark_quant_kernels(device: torch.device, H16: torch.Tensor, H32: torch.Tensor) -> dict:
    """Reproducible CUDA-event microbenchmark on a (4096, 2048) = 8.39M-element FP32 tensor."""
    x = torch.randn(4096, 2048, device=device, dtype=torch.float32)
    timings = {}
    for scheme, had in (("nvfp4_max6", False), ("nvfp4_quad_anchor", False), ("nvfp4_quad_anchor", True)):
        lbl = f"{scheme}+H16" if had else scheme
        for _ in range(50):
            _ = quantize_fp4_tensor(x, scheme, had, False, H16, H32)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(200):
            _ = quantize_fp4_tensor(x, scheme, had, False, H16, H32)
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / 200.0
        timings[lbl] = round(ms, 4)
        print(f"  [KERNEL BENCH 8.39M elems] {lbl:24s}: {ms:.4f} ms")
    return timings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Optional comma-separated list of seeds (e.g. '20261223,20261224,20261225') for multi-seed guarded QuadAnchor evaluation",
    )
    ap.add_argument("--bench-kernel", action="store_true", help="Run 8.39M-elem CUDA-event kernel timing benchmark and exit")
    ap.add_argument("--out", type=str, default="/tmp/blackwell_gpt_fp4_results.json")
    args = ap.parse_args()
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds.strip() else [args.seed]

    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"=== NVIDIA Blackwell FineWeb-10B FP4 GPT Emulation Benchmark ===")
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | seeds={seed_list}")

    self_check_e4m3fn_ceil(device)
    H16 = build_hadamard(16, device)
    H32 = build_hadamard(32, device)
    if args.bench_kernel:
        benchmark_quant_kernels(device, H16, H32)
        return

    cache_dir = pathlib.Path("/tmp/fineweb10b")
    cache_dir.mkdir(parents=True, exist_ok=True)
    val_path = download_fineweb_shard("fineweb_val_000000.bin", cache_dir)
    tr_path = download_fineweb_shard("fineweb_train_000001.bin", cache_dir)
    tr_tokens = load_fineweb_bin(tr_path)
    va_tokens = load_fineweb_bin(val_path)
    print(f"[DATA] Loaded FineWeb-10B: {len(tr_tokens):,} train tokens / {len(va_tokens):,} val tokens")

    cfg = FP4GPTConfig()
    probe_m = FP4ModernGPT(cfg, "bf16_baseline", False, H16, H32)
    total_params = sum(p.numel() for p in probe_m.parameters())
    fp4_params = sum(m.weight.numel() for m in probe_m.modules() if isinstance(m, FP4Linear))
    del probe_m
    print(f"[MODEL] Modern GPT: {total_params/1e6:.2f}M total params ({fp4_params/1e6:.2f}M in 32 FP4-quantized linear layers)")

    configs = [
        ("BF16 Baseline", "bf16_baseline", False),
        ("MXFP4-OCP v1.0", "mxfp4_ocp", False),
        ("MXFP4-OCP + H32", "mxfp4_ocp", True),
        ("NVFP4-Max6", "nvfp4_max6", False),
        ("NVFP4-Max6 + H16", "nvfp4_max6", True),
        ("NVFP4-4/6 (MIT)", "nvfp4_4over6", False),
        ("NVFP4-QuadAnchor", "nvfp4_quad_anchor", False),
        ("NVFP4-QuadAnchor + H16", "nvfp4_quad_anchor", True),
    ]

    results = {}
    multi_seed_results = {}
    bf16_model = None
    t_all = time.time()
    for label, scheme, had in configs:
        per_seed = []
        for s_idx, cur_seed in enumerate(seed_list):
            print(f"\n--- Running {label} (seed={cur_seed}, steps={args.steps}, tokens={args.steps*args.batch_size*args.grad_accum*cfg.seq_len:,}) ---", flush=True)
            res, maybe_model = run_config(
                label, scheme, had, cfg, tr_tokens, va_tokens,
                args.steps, args.batch_size, args.grad_accum, args.eval_every,
                args.lr, cur_seed, device, H16, H32,
                return_model=(scheme == "bf16_baseline" and s_idx == 0),
            )
            per_seed.append(res)
            if maybe_model is not None:
                bf16_model = maybe_model
        results[label] = per_seed[0]
        if len(seed_list) > 1:
            vls = [r["final_val_loss"] for r in per_seed]
            ppls = [r["final_val_ppl"] for r in per_seed]
            multi_seed_results[label] = {
                "seeds": seed_list,
                "per_seed": per_seed,
                "val_loss_mean": round(float(np.mean(vls)), 5),
                "val_loss_std": round(float(np.std(vls, ddof=1)), 5),
                "val_ppl_mean": round(float(np.mean(ppls)), 4),
                "val_ppl_std": round(float(np.std(ppls, ddof=1)), 4),
            }

    real_audit = audit_real_gpt_tensors(bf16_model, va_tokens, cfg, device, H16, H32)
    total_wall = time.time() - t_all

    payload = {
        "schema": "blackwell-fineweb-fp4-gpt-v1",
        "quad_anchor_selector": "linf_guarded_mse_min",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "dataset": {
            "hf_repo": FINEWEB_REPO,
            "hf_revision": FINEWEB_REVISION,
            "sha256": FINEWEB_SHA256,
            "train_tokens_available": int(len(tr_tokens)),
            "val_tokens_available": int(len(va_tokens)),
        },
        "model": {
            "architecture": "Modern GPT (RoPE + QK-Norm + SwiGLU + Flash SDPA + Weight-Tied)",
            "total_params": int(total_params),
            "fp4_quantized_params": int(fp4_params),
            "vocab_size": cfg.vocab_size,
            "seq_len": cfg.seq_len,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "n_embd": cfg.n_embd,
            "d_ff": cfg.d_ff,
            "steps": args.steps,
            "tokens_per_run": args.steps * args.batch_size * args.grad_accum * cfg.seq_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr_max": args.lr,
            "seed": seed_list[0],
            "seeds": seed_list,
        },
        "training_results": results,
        "real_gpt_sqnr_audit": real_audit,
        "total_wall_sec": round(total_wall, 2),
    }
    if multi_seed_results:
        payload["multi_seed_summary"] = multi_seed_results
    out_p = pathlib.Path(args.out)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== FINISHED ALL {len(configs)} CONFIGS ({len(seed_list)} seed(s)) + REAL GPT AUDIT IN {total_wall/60.0:.2f} min ===")
    print(f"Saved JSON to {out_p}")
    for label, r in results.items():
        if label in multi_seed_results:
            ms = multi_seed_results[label]
            print(f"  {label:24s} | val_loss = {ms['val_loss_mean']:.4f} ± {ms['val_loss_std']:.4f} | ppl = {ms['val_ppl_mean']:.2f} ± {ms['val_ppl_std']:.2f}")
        else:
            print(f"  {label:24s} | val_loss = {r['final_val_loss']:.4f} | ppl = {r['final_val_ppl']:.2f} | {r['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
