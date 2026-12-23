# Pure-Kernel Lean 4 Certification of Exact Hardware Minimax Scaling, Walsh-Hadamard Coherence, and Stochastic-Rounding SNR Thresholds for FP4 Training (v1.1.0)

**Author:** Ivan Bešević (Independent Researcher)  
**License:** MIT  
**Lean Toolchain:** `leanprover/lean4:v4.37.0` (pure kernel, zero Mathlib, zero external dependencies)  
**Python Compatibility:** Verifiers require Python ≥ 3.8 (standard library only, zero floats); local benchmarks require Python ≥ 3.10 + NumPy + Matplotlib.

---

## Overview

This repository provides a self-contained, pure-kernel Lean 4 formalization (`Fp4Cert`, **181/181** public theorems axiom-audited with exact theorem-name set equality in CI, zero `sorry`, zero `native_decide`, zero custom axioms), independent JSON-validating pure ISO C99 and strict-integer Python zero-float verifiers, and controlled empirical FP4 emulations establishing exact mathematical laws for microscaled FP4 deep-learning training (**NVIDIA Blackwell NVFP4** vs. **OCP MXFP4**):

1. **Exact Continuous, Hardware Minimax Scaling & Guarded Multi-Anchor Selection for FP4 `E2M1`:**
   - **Continuous minimax:** $\inf_{L>0} \varphi_{\mathrm{E2M1}}(L) = \mathbf{1/9}$, uniquely attained at $L^* \in \{9/4, 9/2\}$ (`continuous_e2m1_minimax_lower`, `continuous_e2m1_minimax_unique`).
   - **NVIDIA Blackwell `NVFP4` (`FP8 E4M3FN`, 126 positive finite scales, $B=16$):** Exact hardware minimax relative $\ell_\infty$ error is $\mathbf{9/73} \approx 0.12329$ on $[73/18, 73/16]$ (width ratio $9/8$), achieved constructively for every peak $M \in [73/1152,\, 2044]$ in the normal `E4M3FN` domain (`e4m3fn_normal_peak_admits_optimal_window`) and matched with **zero gap** across all 126 positive scales at witness peak $M^* = 73/16$ (4 attaining scales `{1, 9/8, 2, 9/4}`, `e4m3fn_126_scales_lower_bound`, `e4m3fn_minimax_attaining_scales`).
   - **OCP `MXFP4` (`UE8M0`, 255 finite scales, $B=32$):** Exact hardware minimax relative $\ell_\infty$ error is $\mathbf{1/5}$ on $[5/2, 5]$, achieved constructively across the full finite `UE8M0` range (`ue8m0_normal_peak_admits_optimal_octave`) and matched with **zero gap** across all 255 scales at $M^* = 5$ (3 attaining scales `{1, 2, 4}`, `ue8m0_255_scales_lower_bound`), strictly improving on OCP MX v1.0's certified supremum $\sup_{L \in [4,8)} \varphi_{\mathrm{E2M1}}(L) = 1/4$ (`ocp_mxfp4_v1_upper_lt_1_4`, `ocp_mxfp4_v1_approaches_1_4`, `ocp_mxfp4_v1_exceeds_minimax`).
   - **Exact Operating-Window Bounds & Worst-Case $\ell_\infty^2$ Ratios (`nvfp4_rne_max4_window_exact`, `nvfp4_ceil_max4_window_exact`, `nvfp4_rne_max6_window_exact`, `nvfp4_ceil_max6_window_exact`, `fp4_minimax_strict_hierarchy`, `fp4_exact_mse_gain_ratios`):**
     $$\frac{1}{9} < \frac{9}{73} < \frac{1}{8} < \frac{9}{68} < \frac{9}{64} < \frac{1}{6} < \frac{3}{17} < \frac{3}{16} < \frac{1}{5} < \frac{1}{4}$$
     yielding exact worst-case squared $\ell_\infty$ error ratios of $5329/1296 \approx 4.112\times$ vs. OCP `MXFP4` v1.0, $5329/2601 \approx 2.049\times$ vs. standard `NVFP4` RNE-6 ($3/17$ on $[17/3, 51/8]$), and $5329/4624 \approx 1.153\times$ vs. adaptive RNE-4 ($9/68$ on $[34/9, 17/4]$). *(Note: worst-case $\ell_\infty^2$ ratios do not imply equal average-case MSE or training-loss reductions.)*
   - **Certified $\ell_\infty$-Guarded `QuadAnchor` Selector (`quad_anchor_guarded_selector_sound`, `quad_anchor_guard_necessary_witness`):** Proves that filtering candidate anchors by $\max_i |s Q_{\mathrm{E2M1}}(x_i/s) - x_i| \le (9/73)M$ before minimizing MSE guarantees both pointwise error $\le (9/73)M$ and optimal MSE among all feasible candidates (never worse than pure minimax), together with a formal 16-element counterexample `(7, 3, ..., 3)` proving that unconstrained MSE selection strictly violates $9/73$ (`1/7 > 9/73`).
2. **Exact Walsh-Hadamard Coherence & Universal Arbitrary-Dimension Moments:**
   - Exact orthogonality $H_B^\top H_B = B I_B$ for $B \in \{16, 32\}$ (`hadamard16_orthogonality`, `hadamard32_orthogonality`).
   - Exact $B\times$ single-spike peak-squared compression (`hadamard_spike_exact_compression`) alongside an unrandomized anti-compression counterexample (`hadamard_unrandomized_anticompression_witness`).
   - Universal structural-induction moment identities over all $2^B$ Rademacher sign masks in arbitrary dimension $B \in \mathbb{N}$: $\sum_\sigma (\sigma \cdot x) = 0$, $\sum_\sigma (\sigma \cdot x)^2 = 2^B \|x\|_2^2$, and $\sum_\sigma (\sigma \cdot x)^4 = 2^B (3 \|x\|_2^4 - 2 \|x\|_4^4)$ (`allSignedSums_sum_zero`, `allSignedSums_sumSq_exact`, `allSignedSums_sumFourth_exact`).
3. **Exact Zero-Gap Stochastic-Rounding SNR $\sqrt{3}$ Threshold & Dead-Zone Stall:**
   - Exact SR unbiasedness and variance $(x-a)(b-x) \le (b-a)^2/4$ (`sr_unbiased_exact`, `sr_variance_exact_and_bound`), exact seven-bracket `E2M1` worst-case SR variances $M^2/64$ (max-4, attained at $7M/8$) and $M^2/36$ (max-6, attained at $5M/6$) with exact ratio $16/9$ (`e2m1_sr_variance_exact_max4_max6`, `e2m1_sr_variance_max6_over_max4`).
   - Universal single-step descent lower bound $\mathbb{E}[\Delta f] \ge \frac{\alpha}{2L}((2-\alpha)g^2 - \alpha\sigma_q^2)$ with **exact zero-gap equality** on $f(x)=\frac{L}{2}x^2$, recovering the exact $\sqrt{3}$ gradient-to-noise barrier at $\alpha = 3/2$ (`sr_parametric_descent_lower`, `sr_parametric_descent_zero_gap_quad`, `sqrt3_exact_threshold_at_alpha_3_2`).
   - Unconditional strict descent under adaptive $\eta^* = \frac{1}{L}\frac{g^2}{g^2+\sigma_q^2}$ for every $g \ne 0$ (`sr_optimal_stepsize_strict_descent`), versus irreversible stall under deterministic `E2M1` RNE for all $|g| \le s/4$ under every learning rate (`deterministic_e2m1_deadzone_stall`).

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `lean/Fp4Cert/OrderedField.lean` | Pure-kernel `[OrderedField K]` & reduced exact rational `QRat` library (117 public theorems) |
| `lean/Fp4Cert/Fp4Formats.lean` | Exact `E2M1`, `FP8 E4M3FN`, `OCP UE8M0` specs & supremum bridge (13 public theorems) |
| `lean/Fp4Cert/MinimaxScaling.lean` | Continuous `1/9`, hardware `9/73` & `1/5`, OCP `1/4` supremum, baseline windows, guarded `QuadAnchor` & counterexample (26 public theorems) |
| `lean/Fp4Cert/HadamardCoherence.lean` | Exact $H_{16}/H_{32}$ orthogonality, spike compression & universal $2^B$-sign 2nd/4th moments (14 public theorems) |
| `lean/Fp4Cert/NoiseThreshold.lean` | Exact `E2M1` SR bracket variances (`16/9`), zero-gap $\sqrt{3}$ SNR threshold, adaptive $\eta^*$ & dead-zone stall (11 public theorems) |
| `lean/Fp4Cert/Audit.lean` | Exhaustive `#print axioms` audit across all 181/181 public theorems |
| `verifiers/c99/verify_fp4_certs.c` | Pure ISO C99 (`-std=c99 -pedantic-errors -Werror`, zero `__int128`, zero floats) JSON-validating verifier + 6 tamper tests |
| `verifiers/python/verify_fp4_certs.py` | Strict-integer zero-float Python ≥ 3.8 (`fractions.Fraction` only) certificate verifier + 7 tamper tests |
| `tests/test_negative_tamper.py` | Dedicated 14-case dual Python + ISO C99 negative tamper falsifiability suite |
| `data/fp4_minimax_certificates.json` | Machine-readable exact rational certificate manifest (with `linf_guarded_mse_min` policy & normal domain `[73/1152, 2044]`) |
| `data/fp4_empirical_results.json` | Pinned-seed empirical SQNR (with normal-domain block $\ell_\infty$ audit), SNR $\sqrt{3}$, and true-FP32 3-block training results |
| `data/blackwell_gpt_fp4_results.json` | Archived single-seed Blackwell FineWeb-10B 53M GPT BF16-GEMM emulation & offline BF16-checkpoint SQNR audit |
| `experiments/run_local_fp4_benchmarks.py` | Reproducible NumPy + Matplotlib benchmark (NVIDIA 125/125 RNE ties, guarded `QuadAnchor`, true FP32, separated RNGs) & Figures 1-4 |
| `experiments/eval_fineweb_fp4_gpt.py` | Pinned FineWeb-10B 53M Modern GPT BF16-GEMM FP4 emulation harness (`--steps 800`, `--bench-kernel`, guarded `QuadAnchor`, `Max6 + H16`) |
| `experiments/plot_blackwell_fig5.py` | Figure 5 vector plot generator for Blackwell FineWeb-10B results |
| `experiments/eval_fp4_pytorch_gpu.py` | Companion synthetic-task PyTorch GPU FP4 harness (aligned NVIDIA RNE ties & guarded `QuadAnchor`) |
| `paper/FP4_Minimax_Hadamard_Lean4.tex` | Full manuscript (pure ASCII LaTeX, v1.1.0) + compiled PDF & 5 vector figures |

---

## Quick Verification

```bash
# 1. Build pure-kernel Lean 4.37.0 formalization & audit all 181 public theorems
cd lean && lake build && lake env lean Fp4Cert/Audit.lean && cd ..

# 2. Compile and run pure ISO C99 zero-float JSON certificate verifier (zero __int128, zero floats)
cc -std=c99 -pedantic -pedantic-errors -Wall -Wextra -Werror -O2 \
  verifiers/c99/verify_fp4_certs.c -o /tmp/verify_fp4_certs && \
  /tmp/verify_fp4_certs data/fp4_minimax_certificates.json

# 3. Run strict-integer zero-float Python verifier & 14-case dual Python+C99 negative tamper suite
python3 verifiers/python/verify_fp4_certs.py data/fp4_minimax_certificates.json
python3 tests/test_negative_tamper.py /tmp/verify_fp4_certs

# 4. Verify SHA-256 certificate manifest
shasum -a 256 -c data/SHA256SUMS
```

---

## Empirical Summary (v1.1.0)

### 1. Head-to-Head Block Quantization SQNR & Normal-Domain $\ell_\infty$ Guard (65,536 elems/dist, 100% normal-domain blocks)

| FP4 Quantization Scheme | Gaussian (dB) | Laplace (dB) | Student-$t_3$ (dB) | 10$\times$ Outlier (dB) | Adv. Peak (dB) | Worst Normal Blk $\ell_\infty$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NVFP4-Max6` | `20.40` | `20.72` | `20.82` | `20.90` | `16.45` | `0.1748` (`> 9/73`) |
| `NVFP4-4/6` (MIT) | `21.21` | `21.22` | `21.18` | `20.91` | `20.40` | `0.1724` (`> 9/73`) |
| `NVFP4-Minimax` (`73/16` ceil) | `19.74` | `19.10` | `18.38` | `17.19` | `19.08` | **`0.1233`** (`≤ 9/73`) |
| **`NVFP4-QuadAnchor` ($\ell_\infty$-guarded)** | **`21.40`** | `21.32` | `21.25` | `20.91` | `20.40` | **`0.1233`** (`≤ 9/73`) |
| **`NVFP4-QuadAnchor` + $H_{16}$** | `21.38` | **`21.36`** | **`21.40`** | **`21.33`** | **`23.98`** | *(rotated basis)* |
| *Ablation: QuadAnchor (unguarded MSE)* | *`21.47`* | *`21.38`* | *`21.27`* | *`20.91`* | *`25.96`* | *`0.1861` (`> 9/73`)* |

### 2. Controlled 3-Block Residual FP4 Training (Genuine `float32` Baseline, Shared Identical Minibatches, 3 Seeds)

| Configuration (Fwd RNE + Bwd SR) | Final Val Cross-Entropy Loss | Final Val Accuracy |
| :--- | :---: | :---: |
| FP32 Baseline (genuine `float32`) | `1.2115 ± 0.0167` | `58.04% ± 0.96%` |
| MXFP4-OCP v1.0 *(clips $|u|>6$ in bwd SR)* | `1.2213 ± 0.0145` | `57.91% ± 0.80%` |
| MXFP4-OCP v1.0 + H32 | `1.2132 ± 0.0179` | `58.14% ± 0.91%` |
| NVFP4-Max6 (aligned `ceil`-6 bwd SR) | `1.2143 ± 0.0185` | `57.96% ± 1.20%` |
| NVFP4-Max6 + H16 | `1.2136 ± 0.0169` | `58.02% ± 0.91%` |
| NVFP4-4/6 (MIT, Unbiased SR) | `1.2124 ± 0.0133` | `58.11% ± 0.74%` |
| NVFP4-QuadAnchor (Guarded, Unbiased SR) | `1.2114 ± 0.0149` | `58.06% ± 0.92%` |
| NVFP4-QuadAnchor (Guarded, Unbiased SR) + H16 | `1.2133 ± 0.0164` | `58.27% ± 0.71%` |

### 3. Archived Blackwell FineWeb-10B 53.02M Modern GPT (Numerical BF16-GEMM Emulation, Single Seed)

Pinned dataset `kjj0/fineweb10B-gpt2` @ `889765ea1f90` (verified SHA-256), 800 AdamW steps = 26.21M tokens/config, single seed `20261223`, numerical FP4 quantization-dequantization emulation executing GEMMs in BF16 (`torch.amp.autocast("cuda", bfloat16)` — not native FP4 Tensor Core GEMM throughput; standalone kernel timing `0.30 ms` vs `0.27 ms` reproducible via `python3 experiments/eval_fineweb_fp4_gpt.py --bench-kernel`). Archived JSON recorded under v1.0.0 unconstrained forward MSE `QuadAnchor`; real-GPT SQNR columns evaluate every quantizer offline on the shared trained BF16 checkpoint:

| Configuration (Fwd RNE + Bwd SR) | FineWeb Val Loss | Val PPL | Emul. Speed | Real GPT Weights SQNR | Real GPT Activations SQNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BF16 Baseline | `5.4079` | `223.16` | `311.2k tok/s` | — | — |
| MXFP4-OCP v1.0 | `5.5609` | `260.05` | `207.0k tok/s` | `18.659 dB` | `17.679 dB` |
| MXFP4-OCP v1.0 + H32 | `5.4463` | `231.89` | `152.4k tok/s` | `18.665 dB` | `18.912 dB` |
| **NVFP4-Max6 (two-level + ceil-6 SR)** | **`5.4066`** | **`222.86`** | `163.8k tok/s` | `20.433 dB` | `20.822 dB` |
| NVFP4-4/6 (MIT, Unbiased SR) | `5.4556` | `234.06` | `162.3k tok/s` | `21.212 dB` | `21.425 dB` |
| NVFP4-QuadAnchor (v1.0.0 MSE fwd) | `5.4534` | `233.56` | `156.9k tok/s` | `21.462 dB` | `21.604 dB` |
| NVFP4-QuadAnchor + H16 (v1.0.0) | `5.4278` | `227.66` | `125.0k tok/s` | **`21.465 dB`** | **`21.657 dB`** |
