#!/usr/bin/env python3
"""Zero-Float Independent Python Verifier for FP4 Minimax, Hadamard, and SR Certificates.

Uses ONLY exact integer and `fractions.Fraction` arithmetic (ZERO floating-point operations,
ZERO `float`, ZERO `math`, ZERO `numpy`). Cross-checks `data/fp4_minimax_certificates.json`
against from-scratch exact rational calculations and runs negative tamper-rejection tests.
"""

from __future__ import annotations

import copy
import json
import sys
from fractions import Fraction
from pathlib import Path


def parse_rat(obj: dict) -> Fraction:
    return Fraction(int(obj["num"]), int(obj["den"]))


def fdiv(a: Fraction, b: Fraction) -> Fraction:
    """Exact rational division without using bare `/` operator."""
    assert b.numerator != 0
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def e2m1_decode(code: int) -> Fraction:
    mag_twice = (0, 1, 2, 3, 4, 6, 8, 12)
    sign = (code >> 3) & 1
    mag = mag_twice[code & 7]
    return Fraction(-mag if sign else mag, 2)


def max_dist_e2m1(L: Fraction) -> Fraction:
    if L <= Fraction(1, 4):
        return L
    if L <= Fraction(9, 4):
        return Fraction(1, 4)
    if L <= Fraction(5, 2):
        return L - Fraction(2, 1)
    if L <= Fraction(9, 2):
        return Fraction(1, 2)
    if L <= Fraction(5, 1):
        return L - Fraction(4, 1)
    if L <= Fraction(7, 1):
        return Fraction(1, 1)
    return L - Fraction(6, 1)


def phi_e2m1(L: Fraction) -> Fraction:
    assert L > 0
    return fdiv(max_dist_e2m1(L), L)


def e4m3fn_scale(c: int) -> Fraction:
    assert 1 <= c <= 126
    exp = c // 8
    mant = c % 8
    if exp == 0:
        return Fraction(mant, 512)
    if exp < 10:
        return Fraction(8 + mant, 1 << (10 - exp))
    return Fraction((8 + mant) * (1 << (exp - 10)), 1)


def ue8m0_scale(c: int) -> Fraction:
    assert 0 <= c <= 254
    if c < 127:
        return Fraction(1, 1 << (127 - c))
    return Fraction(1 << (c - 127), 1)


def had_entry(i: int, j: int) -> int:
    return -1 if ((i & j).bit_count() & 1) else 1


def verify_certificate(cert: dict) -> tuple[bool, str]:
    # 1. Schema & E2M1 alphabet
    if cert.get("schema") != "fp4-minimax-hadamard-certificates-v1":
        return False, "unexpected schema"
    expected_twice = [0, 1, 2, 3, 4, 6, 8, 12]
    if cert.get("e2m1_positive_levels_twice") != expected_twice:
        return False, "e2m1_positive_levels_twice mismatch"
    decoded = [e2m1_decode(c) for c in range(16)]
    max_e2m1 = max(abs(v) for v in decoded)
    if max_e2m1 != Fraction(6, 1):
        return False, "E2M1 max != 6"

    # 2. E4M3FN scales (all 126 positive finite codes)
    e4m3_scales = [e4m3fn_scale(c) for c in range(1, 127)]
    if cert.get("e4m3fn_positive_finite_count") != len(e4m3_scales):
        return False, "e4m3fn_positive_finite_count mismatch"
    if Fraction(int(cert["e4m3fn_max_finite"]), 1) != e4m3_scales[-1] or e4m3_scales[-1] != Fraction(448, 1):
        return False, "e4m3fn_max_finite mismatch"
    if Fraction(int(cert["nvfp4_two_level_max"]), 1) != e4m3_scales[-1] * max_e2m1:
        return False, "nvfp4_two_level_max mismatch"
    for c in range(8, 126):
        s0, s1 = e4m3fn_scale(c), e4m3fn_scale(c + 1)
        if not (s0 < s1 and fdiv(s1, s0) <= Fraction(9, 8)):
            return False, f"E4M3FN normal transition c={c} violated 9/8"

    # 3. UE8M0 scales (all 255 finite codes)
    ue8m0_scales = [ue8m0_scale(c) for c in range(255)]
    if cert.get("ue8m0_finite_count") != len(ue8m0_scales):
        return False, "ue8m0_finite_count mismatch"
    if cert.get("ue8m0_exponent_bias") != 127 or ue8m0_scale(127) != Fraction(1, 1):
        return False, "UE8M0 bias mismatch"
    for c in range(254):
        if ue8m0_scales[c + 1] != 2 * ue8m0_scales[c]:
            return False, f"UE8M0 doubling violated at c={c}"

    # 4. Exact Minimax Hierarchy & Exhaustive Hardware Lower Bounds
    h = cert["exact_minimax_hierarchy"]
    cont_val = parse_rat(h["continuous_minimax_linf"])
    if cont_val != Fraction(1, 9):
        return False, "continuous_minimax_linf != 1/9"
    for ceil_obj in h["continuous_minimax_linf"]["attaining_ceilings"]:
        L = parse_rat(ceil_obj)
        if phi_e2m1(L) != cont_val:
            return False, f"continuous optimum {L} does not attain 1/9"

    nv = h["nvfp4_e4m3fn_hardware_minimax_linf"]
    nv_val = parse_rat(nv)
    nv_peak = parse_rat(nv["witness_peak"])
    nv_vals = [phi_e2m1(fdiv(nv_peak, s)) for s in e4m3_scales]
    nv_min = min(nv_vals)
    nv_attain = sum(1 for v in nv_vals if v == nv_min)
    if nv_val != nv_min or nv_val != Fraction(9, 73):
        return False, f"NVFP4 hardware minimax mismatch: got {nv_val}, exact {nv_min}"
    if int(nv["attaining_scale_count"]) != nv_attain or nv_attain != 4:
        return False, f"NVFP4 attaining count mismatch: got {nv['attaining_scale_count']}, exact {nv_attain}"
    w_lo, w_hi = parse_rat(nv["optimal_window"][0]), parse_rat(nv["optimal_window"][1])
    if w_lo != Fraction(73, 18) or w_hi != Fraction(73, 16):
        return False, "NVFP4 optimal window mismatch"
    if phi_e2m1(w_lo) != nv_val or phi_e2m1(w_hi) != nv_val or fdiv(w_hi, w_lo) != Fraction(9, 8):
        return False, "NVFP4 optimal window properties violated"

    mx = h["mxfp4_ue8m0_hardware_minimax_linf"]
    mx_val = parse_rat(mx)
    mx_peak = parse_rat(mx["witness_peak"])
    mx_vals = [phi_e2m1(fdiv(mx_peak, s)) for s in ue8m0_scales]
    mx_min = min(mx_vals)
    mx_attain = sum(1 for v in mx_vals if v == mx_min)
    if mx_val != mx_min or mx_val != Fraction(1, 5):
        return False, f"MXFP4 hardware minimax mismatch: got {mx_val}, exact {mx_min}"
    if int(mx["attaining_scale_count"]) != mx_attain or mx_attain != 3:
        return False, f"MXFP4 attaining count mismatch: got {mx['attaining_scale_count']}, exact {mx_attain}"
    o_lo, o_hi = parse_rat(mx["optimal_octave"][0]), parse_rat(mx["optimal_octave"][1])
    if o_lo != Fraction(5, 2) or o_hi != Fraction(5, 1) or phi_e2m1(o_lo) != mx_val or phi_e2m1(o_hi) != mx_val:
        return False, "MXFP4 optimal octave properties violated"

    chain_keys = [
        ("continuous_minimax_linf", Fraction(1, 9)),
        ("nvfp4_e4m3fn_hardware_minimax_linf", Fraction(9, 73)),
        ("nvfp4_continuous_max4_linf", Fraction(1, 8)),
        ("nvfp4_e4m3fn_rne_max4_linf", Fraction(9, 68)),
        ("nvfp4_e4m3fn_ceil_max4_linf", Fraction(9, 64)),
        ("nvfp4_continuous_max6_linf", Fraction(1, 6)),
        ("nvfp4_e4m3fn_rne_max6_linf", Fraction(3, 17)),
        ("nvfp4_e4m3fn_ceil_max6_linf", Fraction(3, 16)),
        ("mxfp4_ue8m0_hardware_minimax_linf", Fraction(1, 5)),
        ("mxfp4_ocp_v1_emax2_linf", Fraction(1, 4)),
    ]
    prev = Fraction(0, 1)
    for k, expected in chain_keys:
        v = parse_rat(h[k])
        if v != expected or not (prev < v):
            return False, f"hierarchy mismatch at {k}: {v} vs {expected}"
        prev = v

    # 5. Exact Worst-Case MSE Gain Ratios
    ratios = cert["exact_worst_case_mse_ratios"]
    expected_ratios = {
        "ocp_mxfp4_v1_over_nvfp4_e4m3_minimax": fdiv(Fraction(1, 4) ** 2, Fraction(9, 73) ** 2),
        "minimax_mxfp4_over_nvfp4_e4m3_minimax": fdiv(Fraction(1, 5) ** 2, Fraction(9, 73) ** 2),
        "nvfp4_rne_max6_over_nvfp4_e4m3_minimax": fdiv(Fraction(3, 17) ** 2, Fraction(9, 73) ** 2),
        "nvfp4_rne_4over6_over_nvfp4_e4m3_minimax": fdiv(Fraction(9, 68) ** 2, Fraction(9, 73) ** 2),
        "nvfp4_ceil_4over6_over_nvfp4_e4m3_minimax": fdiv(Fraction(9, 64) ** 2, Fraction(9, 73) ** 2),
        "cont_max6_over_cont_minimax": fdiv(Fraction(1, 6) ** 2, Fraction(1, 9) ** 2),
        "sr_var_max6_over_max4": Fraction(64, 36),
    }
    for k, exp_v in expected_ratios.items():
        if parse_rat(ratios[k]) != exp_v:
            return False, f"MSE ratio mismatch for {k}"

    # 6. Quad-Anchor Rule Consistency
    qa = cert["certified_quad_anchor_rule"]
    if parse_rat(qa["guaranteed_worst_case_linf"]) != Fraction(9, 73):
        return False, "QuadAnchor guaranteed_worst_case_linf != 9/73"
    anchor_vals = [(parse_rat(a), a["rounding"]) for a in qa["anchors"]]
    if (Fraction(73, 16), "ceil") not in anchor_vals:
        return False, "QuadAnchor missing certified minimax anchor (73/16, ceil)"

    # 7. Exact Hadamard H_16 & H_32 Orthogonality + H_8 256-Sign Universal Moments
    hb = cert["hadamard_blocks"]
    if hb["nvfp4_block_size"] != 16 or hb["mxfp4_block_size"] != 32:
        return False, "Hadamard block size mismatch"
    if hb["spike_mse_compression_h16"] != 16 or hb["spike_mse_compression_h32"] != 32:
        return False, "Hadamard spike compression mismatch"
    for B in (16, 32):
        for i in range(B):
            for j in range(B):
                dot = sum(had_entry(i, k) * had_entry(j, k) for k in range(B))
                if dot != (B if i == j else 0):
                    return False, f"H_{B} orthogonality failed at ({i}, {j})"

    x = (3, -2, 5, -1, 4, -7, 2, 6)
    l2 = sum(v * v for v in x)
    l4 = sum(v ** 4 for v in x)
    s1 = s2 = s4 = 0
    for mask in range(256):
        val = sum((-x[i] if ((mask >> i) & 1) else x[i]) for i in range(8))
        s1 += val
        s2 += val * val
        s4 += val ** 4
    if s1 != 0 or s2 != 256 * l2 or s4 != 256 * (3 * l2 * l2 - 2 * l4):
        return False, "H_8 256-sign universal 2nd/4th moment identity failed"

    # 8. Exact SR Noise Threshold & Dead-Zone Ratio
    sn = cert["stochastic_noise_threshold"]
    if parse_rat(sn["alpha_1_snr_sq"]) != Fraction(1, 1):
        return False, "alpha=1 SNR^2 != 1"
    alpha_32 = Fraction(3, 2)
    if parse_rat(sn["alpha_3_over_2_snr_sq"]) != fdiv(alpha_32, Fraction(2, 1) - alpha_32):
        return False, "alpha=3/2 SNR^2 != 3"
    if parse_rat(sn["deterministic_e2m1_deadzone_ratio"]) != Fraction(1, 4):
        return False, "deadzone ratio != 1/4"

    return True, "OK"


def run_negative_tamper_tests(cert: dict) -> None:
    tamper_cases = []

    c1 = copy.deepcopy(cert)
    c1["exact_minimax_hierarchy"]["nvfp4_e4m3fn_hardware_minimax_linf"]["num"] = 8
    tamper_cases.append(("NVFP4 minimax num 9->8", c1))

    c2 = copy.deepcopy(cert)
    c2["exact_minimax_hierarchy"]["mxfp4_ue8m0_hardware_minimax_linf"]["num"] = 2
    tamper_cases.append(("MXFP4 minimax num 1->2", c2))

    c3 = copy.deepcopy(cert)
    c3["exact_worst_case_mse_ratios"]["ocp_mxfp4_v1_over_nvfp4_e4m3_minimax"]["num"] = 5328
    tamper_cases.append(("MSE ratio 5329->5328", c3))

    c4 = copy.deepcopy(cert)
    c4["stochastic_noise_threshold"]["alpha_3_over_2_snr_sq"]["num"] = 2
    tamper_cases.append(("SNR^2 threshold 3->2", c4))

    for name, bad in tamper_cases:
        ok, msg = verify_certificate(bad)
        if ok:
            print(f"[FAIL] Negative tamper test '{name}' was NOT rejected!", file=sys.stderr)
            sys.exit(1)
        print(f"  [TAMPER REJECTED] {name} -> {msg}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cert_path = repo_root.joinpath("data", "fp4_minimax_certificates.json")
    cert = json.loads(cert_path.read_text(encoding="utf-8"))

    print("=== Zero-Float Python (fractions.Fraction) FP4 Certificate Verifier ===")
    ok, msg = verify_certificate(cert)
    if not ok:
        print(f"[FAIL] Certificate verification failed: {msg}", file=sys.stderr)
        sys.exit(1)
    print("[PASS] All 8 exact zero-float verification gates passed on fp4_minimax_certificates.json")
    print("Running 4 negative tamper-rejection tests:")
    run_negative_tamper_tests(cert)
    print("ALL ZERO-FLOAT PYTHON CERTIFICATE & TAMPER CHECKS PASSED!")


if __name__ == "__main__":
    main()
