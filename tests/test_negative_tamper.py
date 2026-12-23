#!/usr/bin/env python3
"""Dedicated Negative / Tamper Falsifiability Test Suite (Zero-Float).

Verifies that tampering with any certified FP4 minimax constant, attaining count,
MSE gain ratio, Hadamard block size, or SNR noise threshold causes the zero-float
Python certificate verifier to reject.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "verifiers" / "python"))

import verify_fp4_certs as v  # noqa: E402


def main() -> None:
    cert = json.loads((REPO_ROOT / "data" / "fp4_minimax_certificates.json").read_text(encoding="utf-8"))
    ok, msg = v.verify_certificate(cert)
    assert ok, f"Baseline certificate unexpectedly rejected: {msg}"

    mutations = [
        ("tighten_nvfp4_9_to_8", lambda c: c["exact_minimax_hierarchy"]["nvfp4_e4m3fn_hardware_minimax_linf"].__setitem__("num", 8)),
        ("weaken_nvfp4_attain_4_to_3", lambda c: c["exact_minimax_hierarchy"]["nvfp4_e4m3fn_hardware_minimax_linf"].__setitem__("attaining_scale_count", 3)),
        ("tighten_mxfp4_1_5_to_1_6", lambda c: c["exact_minimax_hierarchy"]["mxfp4_ue8m0_hardware_minimax_linf"].__setitem__("den", 6)),
        ("weaken_mxfp4_attain_3_to_2", lambda c: c["exact_minimax_hierarchy"]["mxfp4_ue8m0_hardware_minimax_linf"].__setitem__("attaining_scale_count", 2)),
        ("tamper_cont_minimax_1_9_to_1_10", lambda c: c["exact_minimax_hierarchy"]["continuous_minimax_linf"].__setitem__("den", 10)),
        ("tamper_mse_ratio_5329_to_5330", lambda c: c["exact_worst_case_mse_ratios"]["ocp_mxfp4_v1_over_nvfp4_e4m3_minimax"].__setitem__("num", 5330)),
        ("tamper_snr_sqrt3_3_to_4", lambda c: c["stochastic_noise_threshold"]["alpha_3_over_2_snr_sq"].__setitem__("num", 4)),
        ("tamper_hadamard_h16_to_15", lambda c: c["hadamard_blocks"].__setitem__("spike_mse_compression_h16", 15)),
    ]

    for label, mutate in mutations:
        bad = copy.deepcopy(cert)
        mutate(bad)
        ok_bad, reason = v.verify_certificate(bad)
        assert not ok_bad, f"FAIL: Tamper '{label}' was NOT rejected!"
        print(f"[PASS] Tamper '{label}' cleanly rejected ({reason})")

    print(f"ALL {len(mutations)}/{len(mutations)} NEGATIVE TAMPER FALSIFIABILITY TESTS PASSED!")


if __name__ == "__main__":
    main()
