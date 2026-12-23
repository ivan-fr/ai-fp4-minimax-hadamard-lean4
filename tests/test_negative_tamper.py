#!/usr/bin/env python3
"""Dedicated Negative / Tamper Falsifiability Test Suite (Zero-Float).

Verifies that tampering with ANY certified FP4 minimax constant, attaining count,
squared-error ratio, Hadamard block size, SNR noise threshold, QuadAnchor anchor set,
selection policy, or JSON integer type causes BOTH the zero-float Python verifier AND
(when compiled) the strict ISO C99 JSON verifier to reject.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT.joinpath("verifiers", "python")))

import verify_fp4_certs as v  # noqa: E402


def main() -> None:
    cert_path = REPO_ROOT.joinpath("data", "fp4_minimax_certificates.json")
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    ok, msg = v.verify_certificate(cert)
    assert ok, f"Baseline certificate unexpectedly rejected: {msg}"

    c99_bin = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if c99_bin is not None:
        res = subprocess.run([str(c99_bin), "--verify-only", str(cert_path)], check=False)
        assert res.returncode == 0, f"Baseline certificate rejected by C99 verifier (rc={res.returncode})"

    mutations = [
        ("tighten_nvfp4_9_to_8", lambda c: c["exact_minimax_hierarchy"]["nvfp4_e4m3fn_hardware_minimax_linf"].__setitem__("num", 8)),
        ("weaken_nvfp4_attain_4_to_3", lambda c: c["exact_minimax_hierarchy"]["nvfp4_e4m3fn_hardware_minimax_linf"].__setitem__("attaining_scale_count", 3)),
        ("tighten_mxfp4_1_5_to_1_6", lambda c: c["exact_minimax_hierarchy"]["mxfp4_ue8m0_hardware_minimax_linf"].__setitem__("den", 6)),
        ("weaken_mxfp4_attain_3_to_2", lambda c: c["exact_minimax_hierarchy"]["mxfp4_ue8m0_hardware_minimax_linf"].__setitem__("attaining_scale_count", 2)),
        ("tamper_cont_minimax_1_9_to_1_10", lambda c: c["exact_minimax_hierarchy"]["continuous_minimax_linf"].__setitem__("den", 10)),
        ("tamper_mse_ratio_5329_to_5330", lambda c: c["exact_worst_case_mse_ratios"]["ocp_mxfp4_v1_over_nvfp4_e4m3_minimax"].__setitem__("num", 5330)),
        ("tamper_snr_sqrt3_3_to_4", lambda c: c["stochastic_noise_threshold"]["alpha_3_over_2_snr_sq"].__setitem__("num", 4)),
        ("tamper_hadamard_h16_to_15", lambda c: c["hadamard_blocks"].__setitem__("spike_mse_compression_h16", 15)),
        ("remove_three_quad_anchors", lambda c: c["certified_quad_anchor_rule"].__setitem__("anchors", c["certified_quad_anchor_rule"]["anchors"][1:2])),
        ("mutate_quad_selection_policy", lambda c: c["certified_quad_anchor_rule"].__setitem__("selection_policy", "unconstrained_mse_min")),
        ("tamper_normal_domain_min_peak", lambda c: c["certified_quad_anchor_rule"]["normal_domain_min_peak"].__setitem__("num", 72)),
        ("tamper_rne_max4_window_lo", lambda c: c["exact_minimax_hierarchy"]["nvfp4_e4m3fn_rne_max4_linf"]["operating_window"][0].__setitem__("num", 32)),
        ("noninteger_float_numerator_9_5", lambda c: c["exact_minimax_hierarchy"]["nvfp4_e4m3fn_hardware_minimax_linf"].__setitem__("num", json.loads("9.5"))),
        ("boolean_numerator_true", lambda c: c["exact_minimax_hierarchy"]["continuous_minimax_linf"].__setitem__("num", True)),
        ("unknown_extra_root_key", lambda c: c.__setitem__("unexpected_extra_field", 1)),
        ("unknown_extra_nested_key", lambda c: c["certified_quad_anchor_rule"].__setitem__("extra_policy_flag", True)),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        for label, mutate in mutations:
            bad = copy.deepcopy(cert)
            mutate(bad)
            ok_bad, reason = v.verify_certificate(bad)
            assert not ok_bad, f"FAIL: Python verifier did NOT reject tamper '{label}'!"
            if c99_bin is not None:
                bad_path = Path(tmpdir).joinpath(f"{label}.json")
                bad_path.write_text(json.dumps(bad), encoding="utf-8")
                rc = subprocess.run([str(c99_bin), "--verify-only", str(bad_path)], check=False).returncode
                assert rc != 0, f"FAIL: C99 verifier did NOT reject tamper '{label}'!"
            print(f"[PASS] Tamper '{label}' cleanly rejected ({reason})")

    extra = " (Python + ISO C99)" if c99_bin is not None else " (Python)"
    print(f"ALL {len(mutations)}/{len(mutations)} NEGATIVE TAMPER FALSIFIABILITY TESTS PASSED{extra}!")


if __name__ == "__main__":
    main()
