# Pure-Kernel Lean 4 Certification of Exact Hardware Minimax Scaling, Walsh-Hadamard Coherence, and Stochastic-Rounding SNR Thresholds for FP4 Training (v1.0.0)

**Author:** Ivan Bešević (Independent Researcher)  
**License:** MIT  
**Lean Toolchain:** `leanprover/lean4:v4.37.0` (pure kernel, zero Mathlib, zero external dependencies)

---

## Overview

This repository provides a self-contained, pure-kernel Lean 4 formalization (`Fp4Cert`, **168/168** public theorems axiom-audited with zero `sorry`, zero `native_decide`, zero custom axioms), independent zero-float ISO C99 and Python verifiers, and controlled empirical FP4 benchmarks establishing exact mathematical laws for microscaled FP4 deep-learning training (**NVIDIA Blackwell NVFP4** vs. **OCP MXFP4**):

1. **Exact Continuous & Hardware Minimax Scaling for FP4 `E2M1`:**
   - **Continuous minimax:** $\inf_{L>0} \varphi_{\mathrm{E2M1}}(L) = \mathbf{1/9}$, uniquely attained at $L^* \in \{9/4, 9/2\}$ (`continuous_e2m1_minimax_lower`, `continuous_e2m1_minimax_unique`).
   - **NVIDIA Blackwell `NVFP4` (`FP8 E4M3FN`, 126 positive finite scales, $B=16$):** Exact hardware minimax relative $\ell_\infty$ error is $\mathbf{9/73} \approx 0.12329$ on optimal window $[73/18, 73/16]$ (width ratio $9/8$), achieved constructively for every peak $M$ in the normal `E4M3FN` range (`e4m3fn_normal_peak_admits_optimal_window`) and matched with **zero gap** across all 126 scales at witness peak $M^* = 73/16$ (4 attaining scales: `{1, 9/8, 2, 9/4}`, `e4m3fn_126_scales_lower_bound`, `e4m3fn_minimax_attaining_scales`).
   - **OCP `MXFP4` (`UE8M0`, 255 finite scales, $B=32$):** Exact hardware minimax relative $\ell_\infty$ error is $\mathbf{1/5}$ on optimal octave $[5/2, 5]$, achieved constructively across the full finite `UE8M0` range (`ue8m0_normal_peak_admits_optimal_octave`) and matched with **zero gap** across all 255 scales at $M^* = 5$ (3 attaining scales: `{1, 2, 4}`, `ue8m0_255_scales_lower_bound`), strictly improving on OCP MX v1.0's supremum $1/4$ (`ocp_mxfp4_v1_exceeds_minimax`).
   - **Exact Strict Hierarchy & Squared-Error Gain Factors (`fp4_minimax_strict_hierarchy`, `fp4_exact_mse_gain_ratios`):**
     $$\frac{1}{9} < \frac{9}{73} < \frac{1}{8} < \frac{9}{68} < \frac{9}{64} < \frac{1}{6} < \frac{3}{17} < \frac{3}{16} < \frac{1}{5} < \frac{1}{4}$$
     yielding exact worst-case squared-error reductions of $5329/1296 \approx 4.112\times$ vs. OCP `MXFP4` v1.0, $5329/2601 \approx 2.049\times$ vs. standard `NVFP4` RNE-6 ($3/17$), and $5329/4624 \approx 1.153\times$ vs. adaptive RNE-4 ($9/68$).
2. **Exact Walsh-Hadamard Coherence & Universal Arbitrary-Dimension Moments:**
   - Exact orthogonality $H_B^\top H_B = B I_B$ for $B \in \{16, 32\}$ (`hadamard16_orthogonality`, `hadamard32_orthogonality`).
   - Exact $B\times$ single-spike peak-squared compression (`hadamard_spike_exact_compression`) alongside an unrandomized anti-compression counterexample (`hadamard_unrandomized_anticompression_witness`).
   - Universal structural-induction moment identities over all $2^B$ Rademacher sign masks in arbitrary dimension $B \in \mathbb{N}$: $\sum_\sigma (\sigma \cdot x) = 0$, $\sum_\sigma (\sigma \cdot x)^2 = 2^B \|x\|_2^2$, and $\sum_\sigma (\sigma \cdot x)^4 = 2^B (3 \|x\|_2^4 - 2 \|x\|_4^4)$ (`allSignedSums_sum_zero`, `allSignedSums_sumSq_exact`, `allSignedSums_sumFourth_exact`), proving sub-Gaussian kurtosis $< 3$ for every nonzero block.
3. **Exact Zero-Gap Stochastic-Rounding SNR $\sqrt{3}$ Threshold & Dead-Zone Stall:**
   - Exact SR unbiasedness and variance $(x-a)(b-x) \le (b-a)^2/4$ (`sr_unbiased_exact`, `sr_variance_exact_and_bound`) and exact $16/9$ variance ratio between max-6 and max-4 scaling (`e2m1_sr_variance_max6_over_max4`).
   - Universal single-step descent lower bound $\mathbb{E}[\Delta f] \ge \frac{\alpha}{2L}((2-\alpha)g^2 - \alpha\sigma_q^2)$ with **exact zero-gap equality** on $f(x)=\frac{L}{2}x^2$, recovering the exact $\sqrt{3}$ gradient-to-noise barrier at $\alpha = 3/2$ (`sr_parametric_descent_lower`, `sr_parametric_descent_zero_gap_quad`, `sqrt3_exact_threshold_at_alpha_3_2`).
   - Unconditional strict descent under adaptive $\eta^* = \frac{1}{L}\frac{g^2}{g^2+\sigma_q^2}$ for every $g \ne 0$ (`sr_optimal_stepsize_strict_descent`), versus irreversible stall under deterministic `E2M1` RNE for all $|g| \le s/4$ under every learning rate (`deterministic_e2m1_deadzone_stall`).

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `lean/Fp4Cert/OrderedField.lean` | Pure-kernel `[OrderedField K]` & reduced exact rational `QRat` library (117 public theorems) |
| `lean/Fp4Cert/Fp4Formats.lean` | Exact `E2M1`, `FP8 E4M3FN`, `OCP UE8M0` specs & supremum bridge (13 public theorems) |
| `lean/Fp4Cert/MinimaxScaling.lean` | Continuous `1/9`, hardware `9/73` & `1/5`, end-to-end covering & hierarchy (14 public theorems) |
| `lean/Fp4Cert/HadamardCoherence.lean` | Exact $H_{16}/H_{32}$ orthogonality, spike compression & universal $2^B$-sign 2nd/4th moments (14 public theorems) |
| `lean/Fp4Cert/NoiseThreshold.lean` | Exact SR variance, zero-gap $\sqrt{3}$ SNR threshold, adaptive $\eta^*$ & dead-zone stall (10 public theorems) |
| `lean/Fp4Cert/Audit.lean` | Exhaustive `#print axioms` audit across all 168/168 public theorems |
| `verifiers/c99/verify_fp4_certs.c` | Pure ISO C99 (`-std=c99 -pedantic-errors -Werror`, zero `__int128`, zero floats) verifier + 4 tamper tests |
| `verifiers/python/verify_fp4_certs.py` | Zero-float Python (`fractions.Fraction` only) certificate verifier + 4 tamper tests |
| `tests/test_negative_tamper.py` | Dedicated 8-case negative tamper falsifiability suite |
| `data/fp4_minimax_certificates.json` | Machine-readable exact rational certificate manifest |
| `data/fp4_empirical_results.json` | Pinned-seed empirical SQNR, SNR $\sqrt{3}$, and 3-block FP4 neural training results |
| `data/blackwell_gpt_fp4_results.json` | NVIDIA RTX PRO 6000 Blackwell FineWeb-10B 53M GPT (183.5M tokens) & real-tensor SQNR results |
| `experiments/run_local_fp4_benchmarks.py` | Reproducible NumPy + Matplotlib empirical benchmark & Figures 1-4 generator |
| `experiments/eval_fineweb_fp4_gpt.py` | Pinned FineWeb-10B 53M Modern GPT Blackwell CUDA FP4 benchmark (TorchInductor-fused) |
| `experiments/plot_blackwell_fig5.py` | Figure 5 vector plot generator for Blackwell FineWeb-10B results |
| `experiments/eval_fp4_pytorch_gpu.py` | Companion synthetic-task PyTorch GPU FP4 harness |
| `paper/FP4_Minimax_Hadamard_Lean4.tex` | Full manuscript (pure ASCII LaTeX) + compiled PDF & 5 vector figures |

---

## Quick Verification

```bash
# 1. Build pure-kernel Lean 4.37.0 formalization & audit all 168 public theorems
cd lean && lake build && lake env lean Fp4Cert/Audit.lean && cd ..

# 2. Compile and run pure ISO C99 zero-float verifier (zero __int128, zero floats)
cc -std=c99 -pedantic -pedantic-errors -Wall -Wextra -Werror -O2 \
  verifiers/c99/verify_fp4_certs.c -o /tmp/verify_fp4_certs && /tmp/verify_fp4_certs

# 3. Run zero-float Python verifier & 8-case negative tamper test suite
python3 verifiers/python/verify_fp4_certs.py
python3 tests/test_negative_tamper.py

# 4. Verify SHA-256 certificate manifest
shasum -a 256 -c data/SHA256SUMS
```

---

## Empirical Summary (v1.0.0)

Controlled 3-block Residual RMSNorm+SiLU FP4 training under persistent $8\times$ outlier channels (32,768 train / 2,048 val, 260 AdamW steps, 3 pinned seeds, forward RNE + backward SR):

| Configuration | Final Val Cross-Entropy Loss | Final Val Accuracy |
| :--- | :---: | :---: |
| FP32 Baseline | `1.1804 ± 0.0108` | `58.92% ± 0.41%` |
| MXFP4-OCP v1.0 | `1.2469 ± 0.0125` | `56.92% ± 0.48%` |
| MXFP4-OCP v1.0 + H32 | `1.1847 ± 0.0102` | `58.40% ± 0.22%` |
| NVFP4-Max6 | `1.2370 ± 0.0129` | `56.95% ± 0.24%` |
| NVFP4-4/6 (MIT, Unbiased SR) | `1.2383 ± 0.0212` | `56.93% ± 0.87%` |
| NVFP4-QuadAnchor (Unbiased SR) | `1.2382 ± 0.0138` | `57.08% ± 0.21%` |
| **NVFP4-QuadAnchor (Unbiased SR) + H16** | **`1.1869 ± 0.0059`** | **`58.90% ± 0.47%`** |

### NVIDIA RTX PRO 6000 Blackwell FineWeb-10B 53.02M Modern GPT (v1.0.0)

Pinned dataset `kjj0/fineweb10B-gpt2` @ `889765ea1f90` (verified SHA-256), 800 AdamW steps = 26.21M tokens per configuration (183.5M total tokens), TorchInductor-fused hardware FP8 `E4M3FN` RNE/ceil kernels (`0.30 ms` per 8.4M-element tensor):

| Configuration (Fwd RNE + Bwd SR) | FineWeb Val Loss | Val PPL | Real GPT Weights SQNR | Real GPT Activations SQNR |
| :--- | :---: | :---: | :---: | :---: |
| BF16 Baseline | `5.4079` | `223.16` | — | — |
| MXFP4-OCP v1.0 | `5.5609` | `260.05` | `18.659 dB` | `17.679 dB` |
| MXFP4-OCP v1.0 + H32 | `5.4463` | `231.89` | `18.665 dB` | `18.912 dB` |
| **NVFP4-Max6 (two-level + ceil-6 SR)** | **`5.4066`** | **`222.86`** | `20.433 dB` | `20.822 dB` |
| NVFP4-4/6 (MIT, Unbiased SR) | `5.4556` | `234.06` | `21.212 dB` | `21.425 dB` |
| NVFP4-QuadAnchor (ours) | `5.4534` | `233.56` | `21.462 dB` | `21.604 dB` |
| **NVFP4-QuadAnchor + H16 (ours)** | `5.4278` | `227.66` | **`21.465 dB`** | **`21.657 dB`** |
