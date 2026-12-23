#!/usr/bin/env python3
"""Zero-Float Independent Python Verifier for FP4 Minimax, Hadamard, and SR Certificates.

Uses ONLY exact integer and `fractions.Fraction` arithmetic (ZERO floating-point operations,
ZERO `float`, ZERO `math`, ZERO `numpy`). Compatible with Python >= 3.8.
Cross-checks `data/fp4_minimax_certificates.json` against from-scratch exact rational
calculations (with strict JSON integer typing and full 4-anchor policy checks) and runs
negative tamper-rejection tests.
"""

from __future__ import annotations

import copy
import json
import sys
from fractions import Fraction
from pathlib import Path


def require_strict_int(val: object, label: str) -> int:
    """Reject booleans, floats (e.g. 9.5 or 9.0), strings, and None."""
    if type(val) is not int:
        raise ValueError(f"{label} must be an exact integer, got {type(val).__name__} ({val!r})")
    return val


def require_exact_keys(obj: object, expected: set[str], label: str) -> dict:
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a JSON object")
    actual = set(obj.keys())
    if actual != expected:
        extra = sorted(actual - expected)
        missing = sorted(expected - actual)
        raise ValueError(f"{label} key-set mismatch (extra={extra}, missing={missing})")
    return obj


def loads_no_dup_keys(raw: str) -> object:
    def _hook(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k!r}")
            out[k] = v
        return out
    return json.loads(raw, object_pairs_hook=_hook)


def parse_rat(obj: object, label: str = "rational", exact_keys: bool = True) -> Fraction:
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a JSON object")
    if exact_keys:
        require_exact_keys(obj, {"num", "den"}, label)
    num = require_strict_int(obj["num"], f"{label}.num")
    den = require_strict_int(obj["den"], f"{label}.den")
    if den <= 0:
        raise ValueError(f"{label}.den must be positive, got {den}")
    return Fraction(num, den)


def fdiv(a: Fraction, b: Fraction) -> Fraction:
    """Exact rational division without using bare `/` operator."""
    if b.numerator == 0:
        raise ValueError("division by zero")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def popcount(n: int) -> int:
    """Exact integer popcount compatible with Python 3.8+ (no int.bit_count required)."""
    c = 0
    while n:
        n &= n - 1
        c += 1
    return c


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
    if L <= 0:
        raise ValueError("L must be positive")
    return fdiv(max_dist_e2m1(L), L)


def e4m3fn_scale(c: int) -> Fraction:
    if not (1 <= c <= 126):
        raise ValueError("E4M3FN code out of range")
    exp = c // 8
    mant = c % 8
    if exp == 0:
        return Fraction(mant, 512)
    if exp < 10:
        return Fraction(8 + mant, 1 << (10 - exp))
    return Fraction((8 + mant) * (1 << (exp - 10)), 1)


def ue8m0_scale(c: int) -> Fraction:
    if not (0 <= c <= 254):
        raise ValueError("UE8M0 code out of range")
    if c < 127:
        return Fraction(1, 1 << (127 - c))
    return Fraction(1 << (c - 127), 1)


def had_entry(i: int, j: int) -> int:
    return -1 if (popcount(i & j) & 1) else 1


def _verify_certificate_impl(cert: dict) -> tuple[bool, str]:
    require_exact_keys(
        cert,
        {
            "schema",
            "e2m1_positive_levels_twice",
            "e4m3fn_positive_finite_count",
            "e4m3fn_max_finite",
            "nvfp4_two_level_max",
            "ue8m0_finite_count",
            "ue8m0_exponent_bias",
            "exact_minimax_hierarchy",
            "exact_worst_case_mse_ratios",
            "certified_quad_anchor_rule",
            "hadamard_blocks",
            "stochastic_noise_threshold",
        },
        "root",
    )

    # 1. Schema & E2M1 alphabet (strict exact integer elements)
    if cert.get("schema") != "fp4-minimax-hadamard-certificates-v1":
        return False, "unexpected schema"
    expected_twice = [0, 1, 2, 3, 4, 6, 8, 12]
    levels_raw = cert.get("e2m1_positive_levels_twice")
    if not isinstance(levels_raw, list) or len(levels_raw) != len(expected_twice):
        return False, "e2m1_positive_levels_twice invalid list"
    levels_int = [require_strict_int(v, f"e2m1_positive_levels_twice[{i}]") for i, v in enumerate(levels_raw)]
    if levels_int != expected_twice:
        return False, "e2m1_positive_levels_twice mismatch"
    decoded = [e2m1_decode(c) for c in range(16)]
    max_e2m1 = max(abs(v) for v in decoded)
    if max_e2m1 != Fraction(6, 1):
        return False, "E2M1 max != 6"

    # 2. E4M3FN scales (all 126 positive finite codes)
    e4m3_scales = [e4m3fn_scale(c) for c in range(1, 127)]
    e4m3_cnt = require_strict_int(cert["e4m3fn_positive_finite_count"], "e4m3fn_positive_finite_count")
    if e4m3_cnt != len(e4m3_scales):
        return False, "e4m3fn_positive_finite_count mismatch"
    e4m3_max = require_strict_int(cert["e4m3fn_max_finite"], "e4m3fn_max_finite")
    if Fraction(e4m3_max, 1) != e4m3_scales[-1] or e4m3_scales[-1] != Fraction(448, 1):
        return False, "e4m3fn_max_finite mismatch"
    nv_two_max = require_strict_int(cert["nvfp4_two_level_max"], "nvfp4_two_level_max")
    if Fraction(nv_two_max, 1) != e4m3_scales[-1] * max_e2m1:
        return False, "nvfp4_two_level_max mismatch"
    for c in range(8, 126):
        s0, s1 = e4m3fn_scale(c), e4m3fn_scale(c + 1)
        if not (s0 < s1 and fdiv(s1, s0) <= Fraction(9, 8)):
            return False, f"E4M3FN normal transition c={c} violated 9/8"

    # 3. UE8M0 scales (all 255 finite codes)
    ue8m0_scales = [ue8m0_scale(c) for c in range(255)]
    ue_cnt = require_strict_int(cert["ue8m0_finite_count"], "ue8m0_finite_count")
    if ue_cnt != len(ue8m0_scales):
        return False, "ue8m0_finite_count mismatch"
    ue_bias = require_strict_int(cert["ue8m0_exponent_bias"], "ue8m0_exponent_bias")
    if ue_bias != 127 or ue8m0_scale(127) != Fraction(1, 1):
        return False, "UE8M0 bias mismatch"
    for c in range(254):
        if ue8m0_scales[c + 1] != 2 * ue8m0_scales[c]:
            return False, f"UE8M0 doubling violated at c={c}"

    # 4. Exact Minimax Hierarchy, Operating Windows & Exhaustive Hardware Lower Bounds
    h = require_exact_keys(
        cert["exact_minimax_hierarchy"],
        {
            "continuous_minimax_linf",
            "nvfp4_e4m3fn_hardware_minimax_linf",
            "nvfp4_continuous_max4_linf",
            "nvfp4_e4m3fn_rne_max4_linf",
            "nvfp4_e4m3fn_ceil_max4_linf",
            "nvfp4_continuous_max6_linf",
            "nvfp4_e4m3fn_rne_max6_linf",
            "nvfp4_e4m3fn_ceil_max6_linf",
            "mxfp4_ue8m0_hardware_minimax_linf",
            "mxfp4_ocp_v1_emax2_linf",
        },
        "exact_minimax_hierarchy",
    )
    cont_obj = require_exact_keys(
        h["continuous_minimax_linf"], {"num", "den", "attaining_ceilings"}, "continuous_minimax_linf"
    )
    cont_val = parse_rat(cont_obj, "continuous_minimax_linf", exact_keys=False)
    if cont_val != Fraction(1, 9):
        return False, "continuous_minimax_linf != 1/9"
    ceil_objs = cont_obj["attaining_ceilings"]
    if not isinstance(ceil_objs, list) or len(ceil_objs) != 2:
        return False, "continuous attaining_ceilings must have 2 entries"
    ceil_vals = [parse_rat(c_obj, f"attaining_ceilings[{i}]") for i, c_obj in enumerate(ceil_objs)]
    if set(ceil_vals) != {Fraction(9, 4), Fraction(9, 2)}:
        return False, f"continuous attaining_ceilings mismatch: {ceil_vals}"
    for L in ceil_vals:
        if phi_e2m1(L) != cont_val:
            return False, f"continuous optimum {L} does not attain 1/9"

    nv = require_exact_keys(
        h["nvfp4_e4m3fn_hardware_minimax_linf"],
        {"num", "den", "witness_peak", "attaining_scale_count", "optimal_window"},
        "nvfp4_e4m3fn_hardware_minimax_linf",
    )
    nv_val = parse_rat(nv, "nvfp4_e4m3fn_hardware_minimax_linf", exact_keys=False)
    nv_peak = parse_rat(nv["witness_peak"], "nvfp4.witness_peak")
    nv_vals = [phi_e2m1(fdiv(nv_peak, s)) for s in e4m3_scales]
    nv_min = min(nv_vals)
    nv_attain = sum(1 for v in nv_vals if v == nv_min)
    if nv_val != nv_min or nv_val != Fraction(9, 73):
        return False, f"NVFP4 hardware minimax mismatch: got {nv_val}, exact {nv_min}"
    nv_att_decl = require_strict_int(nv["attaining_scale_count"], "nvfp4.attaining_scale_count")
    if nv_att_decl != nv_attain or nv_attain != 4:
        return False, f"NVFP4 attaining count mismatch: got {nv_att_decl}, exact {nv_attain}"
    if not isinstance(nv["optimal_window"], list) or len(nv["optimal_window"]) != 2:
        return False, "NVFP4 optimal_window must have 2 endpoints"
    w_lo = parse_rat(nv["optimal_window"][0], "nvfp4.optimal_window[0]")
    w_hi = parse_rat(nv["optimal_window"][1], "nvfp4.optimal_window[1]")
    if w_lo != Fraction(73, 18) or w_hi != Fraction(73, 16):
        return False, "NVFP4 optimal window mismatch"
    if phi_e2m1(w_lo) != nv_val or phi_e2m1(w_hi) != nv_val or fdiv(w_hi, w_lo) != Fraction(9, 8):
        return False, "NVFP4 optimal window properties violated"

    mx = require_exact_keys(
        h["mxfp4_ue8m0_hardware_minimax_linf"],
        {"num", "den", "witness_peak", "attaining_scale_count", "optimal_octave"},
        "mxfp4_ue8m0_hardware_minimax_linf",
    )
    mx_val = parse_rat(mx, "mxfp4_ue8m0_hardware_minimax_linf", exact_keys=False)
    mx_peak = parse_rat(mx["witness_peak"], "mxfp4.witness_peak")
    mx_vals = [phi_e2m1(fdiv(mx_peak, s)) for s in ue8m0_scales]
    mx_min = min(mx_vals)
    mx_attain = sum(1 for v in mx_vals if v == mx_min)
    if mx_val != mx_min or mx_val != Fraction(1, 5):
        return False, f"MXFP4 hardware minimax mismatch: got {mx_val}, exact {mx_min}"
    mx_att_decl = require_strict_int(mx["attaining_scale_count"], "mxfp4.attaining_scale_count")
    if mx_att_decl != mx_attain or mx_attain != 3:
        return False, f"MXFP4 attaining count mismatch: got {mx_att_decl}, exact {mx_attain}"
    if not isinstance(mx["optimal_octave"], list) or len(mx["optimal_octave"]) != 2:
        return False, "MXFP4 optimal_octave must have 2 endpoints"
    o_lo = parse_rat(mx["optimal_octave"][0], "mxfp4.optimal_octave[0]")
    o_hi = parse_rat(mx["optimal_octave"][1], "mxfp4.optimal_octave[1]")
    if o_lo != Fraction(5, 2) or o_hi != Fraction(5, 1) or phi_e2m1(o_lo) != mx_val or phi_e2m1(o_hi) != mx_val:
        return False, "MXFP4 optimal octave properties violated"

    # Verify operating windows of baseline rules (RNE-4, Ceil-4, RNE-6, Ceil-6)
    baseline_windows = [
        ("nvfp4_e4m3fn_rne_max4_linf", Fraction(34, 9), Fraction(17, 4), Fraction(9, 68)),
        ("nvfp4_e4m3fn_ceil_max4_linf", Fraction(32, 9), Fraction(4, 1), Fraction(9, 64)),
        ("nvfp4_e4m3fn_rne_max6_linf", Fraction(17, 3), Fraction(51, 8), Fraction(3, 17)),
        ("nvfp4_e4m3fn_ceil_max6_linf", Fraction(16, 3), Fraction(6, 1), Fraction(3, 16)),
    ]
    for bkey, exp_lo, exp_hi, exp_phi in baseline_windows:
        entry = require_exact_keys(h[bkey], {"num", "den", "operating_window"}, f"hierarchy.{bkey}")
        win = entry.get("operating_window")
        if not isinstance(win, list) or len(win) != 2:
            return False, f"{bkey} missing 2-element operating_window"
        blo = parse_rat(win[0], f"{bkey}.operating_window[0]")
        bhi = parse_rat(win[1], f"{bkey}.operating_window[1]")
        if blo != exp_lo or bhi != exp_hi or phi_e2m1(blo) != exp_phi or phi_e2m1(bhi) > exp_phi:
            return False, f"{bkey} operating_window check failed"

    plain_hier_keys = {"nvfp4_continuous_max4_linf", "nvfp4_continuous_max6_linf", "mxfp4_ocp_v1_emax2_linf"}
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
        v = parse_rat(h[k], f"hierarchy.{k}", exact_keys=(k in plain_hier_keys))
        if v != expected or not (prev < v):
            return False, f"hierarchy mismatch at {k}: {v} vs {expected}"
        prev = v

    # 5. Exact Worst-Case Squared-Error Ratios
    expected_ratios = {
        "ocp_mxfp4_v1_over_nvfp4_e4m3_minimax": fdiv(Fraction(1, 4) ** 2, Fraction(9, 73) ** 2),
        "minimax_mxfp4_over_nvfp4_e4m3_minimax": fdiv(Fraction(1, 5) ** 2, Fraction(9, 73) ** 2),
        "nvfp4_rne_max6_over_nvfp4_e4m3_minimax": fdiv(Fraction(3, 17) ** 2, Fraction(9, 73) ** 2),
        "nvfp4_rne_4over6_over_nvfp4_e4m3_minimax": fdiv(Fraction(9, 68) ** 2, Fraction(9, 73) ** 2),
        "nvfp4_ceil_4over6_over_nvfp4_e4m3_minimax": fdiv(Fraction(9, 64) ** 2, Fraction(9, 73) ** 2),
        "cont_max6_over_cont_minimax": fdiv(Fraction(1, 6) ** 2, Fraction(1, 9) ** 2),
        "sr_var_max6_over_max4": Fraction(64, 36),
    }
    ratios = require_exact_keys(
        cert["exact_worst_case_mse_ratios"], set(expected_ratios.keys()), "exact_worst_case_mse_ratios"
    )
    for k, exp_v in expected_ratios.items():
        if parse_rat(ratios[k], f"ratios.{k}") != exp_v:
            return False, f"squared-error ratio mismatch for {k}"

    # 6. Strict Guarded Quad-Anchor Rule & Exact 4-Anchor Set Verification
    qa = require_exact_keys(
        cert["certified_quad_anchor_rule"],
        {
            "selection_policy",
            "normal_domain_min_peak",
            "normal_domain_max_peak",
            "anchors",
            "guaranteed_worst_case_linf",
        },
        "certified_quad_anchor_rule",
    )
    if qa.get("selection_policy") != "linf_guarded_mse_min":
        return False, f"unexpected QuadAnchor selection_policy: {qa.get('selection_policy')!r}"
    min_peak = parse_rat(qa["normal_domain_min_peak"], "quad_anchor.normal_domain_min_peak")
    max_peak = parse_rat(qa["normal_domain_max_peak"], "quad_anchor.normal_domain_max_peak")
    if min_peak != Fraction(73, 18) * e4m3fn_scale(8) or max_peak != Fraction(73, 16) * e4m3fn_scale(126):
        return False, f"QuadAnchor normal domain mismatch: [{min_peak}, {max_peak}]"
    if parse_rat(qa["guaranteed_worst_case_linf"], "quad_anchor.guaranteed_worst_case_linf") != Fraction(9, 73):
        return False, "QuadAnchor guaranteed_worst_case_linf != 9/73"
    anchors_raw = qa.get("anchors")
    if not isinstance(anchors_raw, list) or len(anchors_raw) != 4:
        return False, f"QuadAnchor must declare exactly 4 anchors, got {len(anchors_raw) if isinstance(anchors_raw, list) else type(anchors_raw).__name__}"
    expected_anchors = [
        ("max4_rne", Fraction(4, 1), "rne"),
        ("minimax_e4m3_ceil", Fraction(73, 16), "ceil"),
        ("max6_rne", Fraction(6, 1), "rne"),
        ("clip7_rne", Fraction(7, 1), "rne"),
    ]
    parsed_anchors = []
    for idx, a in enumerate(anchors_raw):
        a_obj = require_exact_keys(a, {"label", "num", "den", "rounding"}, f"quad_anchor.anchors[{idx}]")
        lbl = a_obj.get("label")
        rmode = a_obj.get("rounding")
        if not isinstance(lbl, str) or not isinstance(rmode, str):
            return False, f"QuadAnchor anchor[{idx}] label/rounding must be strings"
        parsed_anchors.append((lbl, parse_rat(a_obj, f"quad_anchor.anchors[{idx}]", exact_keys=False), rmode))
    if parsed_anchors != expected_anchors:
        return False, f"QuadAnchor exact 4-anchor set mismatch: got {parsed_anchors}"

    # 7. Exact Hadamard H_16 & H_32 Orthogonality + H_8 256-Sign Universal Moments
    hb = require_exact_keys(
        cert["hadamard_blocks"],
        {"nvfp4_block_size", "mxfp4_block_size", "spike_mse_compression_h16", "spike_mse_compression_h32"},
        "hadamard_blocks",
    )
    if (
        require_strict_int(hb["nvfp4_block_size"], "nvfp4_block_size") != 16
        or require_strict_int(hb["mxfp4_block_size"], "mxfp4_block_size") != 32
    ):
        return False, "Hadamard block size mismatch"
    if (
        require_strict_int(hb["spike_mse_compression_h16"], "spike_mse_compression_h16") != 16
        or require_strict_int(hb["spike_mse_compression_h32"], "spike_mse_compression_h32") != 32
    ):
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
    sn = require_exact_keys(
        cert["stochastic_noise_threshold"],
        {
            "parametric_formula",
            "alpha_1_snr_sq",
            "alpha_3_over_2_snr_sq",
            "deterministic_e2m1_deadzone_ratio",
        },
        "stochastic_noise_threshold",
    )
    if sn.get("parametric_formula") != "snr_sq > alpha / (2 - alpha)":
        return False, "parametric_formula mismatch"
    if parse_rat(sn["alpha_1_snr_sq"], "alpha_1_snr_sq") != Fraction(1, 1):
        return False, "alpha=1 SNR^2 != 1"
    alpha_32 = Fraction(3, 2)
    if parse_rat(sn["alpha_3_over_2_snr_sq"], "alpha_3_over_2_snr_sq") != fdiv(alpha_32, Fraction(2, 1) - alpha_32):
        return False, "alpha=3/2 SNR^2 != 3"
    if parse_rat(sn["deterministic_e2m1_deadzone_ratio"], "deterministic_e2m1_deadzone_ratio") != Fraction(1, 4):
        return False, "deadzone ratio != 1/4"

    return True, "OK"


def verify_certificate(cert: dict) -> tuple[bool, str]:
    """Verify certificate with strict type/schema safety (never raises on malformed input)."""
    try:
        return _verify_certificate_impl(cert)
    except (KeyError, TypeError, ValueError) as exc:
        return False, str(exc)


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
    tamper_cases.append(("Squared-error ratio 5329->5328", c3))

    c4 = copy.deepcopy(cert)
    c4["stochastic_noise_threshold"]["alpha_3_over_2_snr_sq"]["num"] = 2
    tamper_cases.append(("SNR^2 threshold 3->2", c4))

    c5 = copy.deepcopy(cert)
    c5["certified_quad_anchor_rule"]["anchors"] = c5["certified_quad_anchor_rule"]["anchors"][1:2]
    tamper_cases.append(("Remove 3 of 4 QuadAnchor anchors", c5))

    c6 = copy.deepcopy(cert)
    c6["exact_minimax_hierarchy"]["nvfp4_e4m3fn_hardware_minimax_linf"]["num"] = "9"
    tamper_cases.append(("Non-integer string numerator '9'", c6))

    c7 = copy.deepcopy(cert)
    c7["certified_quad_anchor_rule"]["selection_policy"] = "unconstrained_mse_min"
    tamper_cases.append(("Mutate QuadAnchor selection_policy", c7))

    for name, bad in tamper_cases:
        ok, msg = verify_certificate(bad)
        if ok:
            print(f"[FAIL] Negative tamper test '{name}' was NOT rejected!", file=sys.stderr)
            sys.exit(1)
        print(f"  [TAMPER REJECTED] {name} -> {msg}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cert_path = Path(sys.argv[1]) if len(sys.argv) > 1 else repo_root.joinpath("data", "fp4_minimax_certificates.json")
    cert = loads_no_dup_keys(cert_path.read_text(encoding="utf-8"))

    print("=== Zero-Float Python (fractions.Fraction) FP4 Certificate Verifier ===")
    ok, msg = verify_certificate(cert)
    if not ok:
        print(f"[FAIL] Certificate verification failed: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"[PASS] All 8 exact zero-float verification gates passed on {cert_path.name}")
    print("Running 7 negative tamper-rejection tests:")
    run_negative_tamper_tests(cert)
    print("ALL ZERO-FLOAT PYTHON CERTIFICATE & TAMPER CHECKS PASSED!")


if __name__ == "__main__":
    main()
