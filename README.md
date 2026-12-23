# Pure-Kernel Lean 4 Certification of Exact Hardware Minimax Scaling, Walsh-Hadamard Coherence, and Stochastic-Rounding SNR Thresholds for FP4 Training (v1.1.2)

**Author:** Ivan Bešević (Independent Researcher)  
**License:** MIT  
**Lean Toolchain:** `leanprover/lean4:v4.37.0` (pure kernel, zero Mathlib, zero external dependencies)  
**Python Compatibility:** Verifiers require Python ≥ 3.8 (standard library only, zero floats); local benchmarks require Python ≥ 3.10 + NumPy + Matplotlib.

---

## Overview & Practical Scope

This repository provides a self-contained, pure-kernel Lean 4 formalization (`Fp4Cert`, **187/187** audited public theorems: **70** FP4/Hadamard/SR domain theorems + **117** generic `OrderedField`/`QRat` algebraic foundation lemmas; zero `sorry`, zero `native_decide`, zero custom axioms, verified via exact theorem-name set equality in CI), independent strict-schema pure ISO C99 and zero-float Python verifiers (**16/16** dual tamper tests), and controlled empirical FP4 emulations for microscaled FP4 training (**NVIDIA Blackwell NVFP4** vs. **OCP MXFP4**).

> **Practical takeaway (stated upfront):** The main contribution is exact discrete-lattice worst-case $\ell_\infty$ minimax characterization and machine-checked formal verification. Empirically, pure minimax scaling **reduces average-case SQNR** (e.g., on real GPT tensors, `MXFP4-Minimax` gets `18.121 / 16.675 dB` vs. `18.670 / 17.493 dB` for `MXFP4-OCP v1.0`; on Gaussian blocks, `NVFP4-Minimax` gets `19.74 dB` vs. `20.40 dB` for `NVFP4-Max6`). Certified $\ell_\infty$-guarded `QuadAnchor` recovers a **modest SQNR gain** over `NVFP4-4/6` (`+0.19 dB` Gaussian, `+0.10 dB` Laplace, `+0.07 dB` $t_3$, `0.00 dB` on $10\times$ outliers / adversarial peaks; `+0.17 / +0.11 dB` on real GPT weights/activations, where the guard costs only `0.08 / 0.02 dB` vs. unguarded MSE, versus `25.96 -> 20.40 dB` on synthetic adversarial peaks) while guaranteeing worst-case $\ell_\infty \le 9/73$. On **3-seed Blackwell FineWeb-10B 53M GPT training** (800 steps, 24 runs = 629M tokens using the Lean-certified guarded selector), guarded `NVFP4-QuadAnchor` achieves the lowest 3-seed mean validation loss (`5.4379 ± 0.0169`) vs. `BF16` (`5.4463 ± 0.0100`), `NVFP4-Max6` (`5.4509 ± 0.0409`), `NVFP4-4/6` (`5.4535 ± 0.0197`), and `NVFP4-Max6 + H16` (`5.4538 ± 0.0024`), **but all NVFP4 methods and BF16 overlap within $\sim 1\sigma$** (as on the 3-seed residual MLP task), so no statistically significant training-loss separation among NVFP4 schemes is claimed. The only $>4\sigma$ training-loss separation is unrotated `MXFP4-OCP v1.0` (`5.5688 ± 0.0280`), fully recovered by $H_{32}$ (`5.4502 ± 0.0127`).

### Certified Mathematical Results (70 FP4/Hadamard/SR Theorems + 117 `OrderedField`/`QRat` Foundation Lemmas)

1. **Exact Continuous, Hardware Minimax Scaling & Guarded Multi-Anchor Selection for FP4 `E2M1` (`Fp4Formats.lean` + `MinimaxScaling.lean`, 40 theorems):**
   - **Continuous minimax:** $\inf_{L>0} \varphi_{\mathrm{E2M1}}(L) = \mathbf{1/9}$, uniquely attained at $L^* \in \{9/4, 9/2\}$ (`continuous_e2m1_minimax_lower`, `continuous_e2m1_minimax_unique`).
   - **NVIDIA Blackwell `NVFP4` (`FP8 E4M3FN`, 126 positive finite scales, $B=16$):** Exact hardware minimax relative $\ell_\infty$ error is $\mathbf{9/73} \approx 0.12329$ on $[73/18, 73/16]$ (width ratio $9/8$), achieved constructively for every normal-domain peak $M \in [73/1152,\, 2044]$ (`e4m3fn_normal_peak_admits_optimal_window`) and matched with **zero gap** across all 126 positive scales at witness peak $M^* = 73/16$ (4 attaining scales `{1, 9/8, 2, 9/4}`, `e4m3fn_126_scales_lower_bound`, `e4m3fn_minimax_attaining_scales`).
   - **OCP `MXFP4` (`UE8M0`, 255 finite scales, $B=32$):** Exact hardware minimax relative $\ell_\infty$ error is $\mathbf{1/5}$ on $[5/2, 5]$ (`ue8m0_normal_peak_admits_optimal_octave`), matched across all 255 scales at $M^* = 5$ (3 attaining scales `{1, 2, 4}`, `ue8m0_255_scales_lower_bound`), strictly improving **in worst-case $\ell_\infty$ error** on OCP MX v1.0's certified supremum $\sup_{L \in [4,8)} \varphi_{\mathrm{E2M1}}(L) = 1/4$ (`ocp_mxfp4_v1_upper_lt_1_4`, `ocp_mxfp4_v1_approaches_1_4`, `ocp_mxfp4_v1_exceeds_minimax`), while reducing average-case SQNR on real GPT tensors.
   - **Exact Operating-Window Bounds & Worst-Case $\ell_\infty^2$ Ratios (`fp4_minimax_strict_hierarchy`, `fp4_exact_mse_gain_ratios`):**
     $$\frac{1}{9} < \frac{9}{73} < \frac{1}{8} < \frac{9}{68} < \frac{9}{64} < \frac{1}{6} < \frac{3}{17} < \frac{3}{16} < \frac{1}{5} < \frac{1}{4}$$
     yielding exact worst-case squared $\ell_\infty$ ratios of $5329/1296 \approx 4.112\times$ vs. OCP `MXFP4` v1.0, $5329/2601 \approx 2.049\times$ vs. standard `NVFP4` RNE-6 ($3/17$), and $5329/4624 \approx 1.153\times$ vs. adaptive RNE-4 ($9/68$). *(Worst-case $\ell_\infty^2$ ratios do not imply average-case MSE or training-loss gains.)*
   - **Certified $\ell_\infty$-Guarded `QuadAnchor` Selector (`quad_anchor_guarded_selector_sound`, `quad_anchor_guard_necessary_witness`, `quad_anchor_guard_necessary_real4_witness`):** Proves that filtering candidate anchors by $\max_i |s Q_{\mathrm{E2M1}}(x_i/s) - x_i| \le (9/73)M$ before minimizing MSE guarantees both pointwise error $\le (9/73)M$ and optimal MSE among feasible candidates, together with a formal 16-element counterexample `(7, 3, ..., 3)` proved over the **full real 4-anchor hardware pool** `[7/4, 13/8, 9/8, 1]` showing unconstrained min-MSE strictly selects `s = 1` (`SSE = 1` vs `19/16, 135/64, 139/64`) and violates `9/73` (`1/7 > 9/73`).

2. **Exact Walsh-Hadamard Orthogonality & Universal Arbitrary-Dimension Moments (`HadamardCoherence.lean`, 16 theorems):**
   - Exact orthogonality $H_B^\top H_B = B I_B$ for $B \in \{16, 32\}$ (`hadamard16_orthogonality`, `hadamard32_orthogonality`) **and universally for all powers of two $B = 2^m$** by induction (`sylvHad_ortho_all_pow2`, `sylvHad_sq`).
   - Exact $B\times$ single-spike peak-squared compression (`hadamard_spike_exact_compression`), unrandomized constant-vector anti-compression witness (`hadamard_unrandomized_anticompression_witness`), and universal structural-induction moment identities over all $2^B$ Rademacher sign masks in arbitrary dimension $B \in \mathbb{N}$: $\sum_\sigma (\sigma \cdot x) = 0$, $\sum_\sigma (\sigma \cdot x)^2 = 2^B \|x\|_2^2$, and $\sum_\sigma (\sigma \cdot x)^4 = 2^B (3 \|x\|_2^4 - 2 \|x\|_4^4)$ (`allSignedSums_sum_zero`, `allSignedSums_sumSq_exact`, `allSignedSums_sumFourth_exact`). *(Real-tensor SQNR gains of $H_{16}/H_{32}$ are empirical and incur 20–26% emulated throughput overhead.)*

3. **Exact Parametric 1D SR SNR Threshold, `E2M1` Variance Bridge & Per-Entry Zero-Flushing (`NoiseThreshold.lean`, 14 theorems):**
   - Exact SR unbiasedness and variance $(x-a)(b-x) \le (b-a)^2/4$ (`sr_unbiased_exact`, `sr_variance_exact_and_bound`), exact seven-bracket `E2M1` worst-case SR variances $M^2/64$ (max-4, attained at $7M/8$) and $M^2/36$ (max-6, attained at $5M/6$) with ratio $16/9$ (`e2m1_sr_variance_exact_max4_max6`, `e2m1_sr_variance_max6_over_max4`).
   - Universal 1D single-step descent lower bound $\mathbb{E}[\Delta f] \ge \frac{\alpha}{2L}((2-\alpha)g^2 - \alpha\sigma_q^2)$ with zero-gap equality on $f(x)=\frac{L}{2}x^2$, yielding the parametric threshold $g^2 > \frac{\alpha}{2-\alpha}\sigma_q^2$ (`|g| > √3 · σ_q` specifically at $\alpha = 3/2$; `sr_parametric_descent_lower`, `sr_parametric_descent_zero_gap_quad`, `sqrt3_exact_threshold_at_alpha_3_2`).
   - **Direct `E2M1` SR-to-Descent Bridge (`e2m1SrNoisePos_sigmaSq_eq`, `sr_e2m1_max4_alpha_3_2_descent`, `sr_e2m1_max6_alpha_3_2_descent`):** Instantiates `UnbiasedSRNoise` with the actual 7-bracket `E2M1` SR distribution, proving directly that $64 g^2 > 3 M^2$ (max-4) and $12 g^2 > M^2$ (max-6) guarantee strict 1D expected descent at $\alpha = 3/2$. *(Multi-dimensional block-coupled SGD/AdamW convergence remains outside the 1D formalization.)*
   - Adaptive $\eta^* = \frac{1}{L}\frac{g^2}{g^2+\sigma_q^2}$ descends strictly in 1D for every $g \ne 0$ (`sr_optimal_stepsize_strict_descent`), whereas deterministic `E2M1` RNE **flushes tiny gradient entries $|g| \le s/4$ inside a block to zero** for every $\eta$ (`deterministic_e2m1_deadzone_stall`). Because block scale $s$ is determined by the block peak $M \approx 4s\text{--}6s$, dominant entries near $M$ are never zeroed and models with FP32 master weights do not globally stall.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `lean/Fp4Cert/OrderedField.lean` | Generic `[OrderedField K]` & reduced exact rational `QRat` foundation library (117 public theorems) |
| `lean/Fp4Cert/Fp4Formats.lean` | Exact `E2M1`, `FP8 E4M3FN`, `OCP UE8M0` specs & supremum bridge (13 domain theorems) |
| `lean/Fp4Cert/MinimaxScaling.lean` | Continuous `1/9`, hardware `9/73` & `1/5`, OCP `1/4` supremum, baseline windows, guarded `QuadAnchor` & 4-anchor witness (27 domain theorems) |
| `lean/Fp4Cert/HadamardCoherence.lean` | $H_{16}/H_{32}$ & universal $B=2^m$ orthogonality, spike compression & universal $2^B$-sign 2nd/4th moments (16 domain theorems) |
| `lean/Fp4Cert/NoiseThreshold.lean` | Exact `E2M1` SR bracket variances (`16/9`), 1D $\sqrt{3}$ SNR threshold + `E2M1` bridge, adaptive $\eta^*$ & per-entry zero-flushing (14 domain theorems) |
| `lean/Fp4Cert/Audit.lean` | Exhaustive `#print axioms` audit across all **187/187** public theorems (70 domain + 117 generic foundation) |
| `verifiers/c99/verify_fp4_certs.c` | Pure ISO C99 (`-std=c99 -pedantic-errors -Werror`, zero `__int128`, zero floats) strict-schema JSON verifier + 6 tamper tests |
| `verifiers/python/verify_fp4_certs.py` | Strict-integer, exact-key-set zero-float Python ≥ 3.8 (`fractions.Fraction` only) certificate verifier + 7 tamper tests |
| `tests/test_negative_tamper.py` | Dedicated **16-case** dual Python + ISO C99 negative tamper falsifiability suite (including extra-key rejection) |
| `data/fp4_minimax_certificates.json` | Machine-readable exact rational certificate manifest (`linf_guarded_mse_min` policy & normal domain `[73/1152, 2044]`) |
| `data/fp4_empirical_results.json` | Pinned-seed empirical SQNR (with normal-domain block $\ell_\infty$ audit), SNR $\sqrt{3}$, and true-FP32 3-block training results |
| `data/blackwell_gpt_fp4_multiseed_results.json` | 3-seed (`20261223..20261225`) Blackwell FineWeb-10B 53M GPT BF16-GEMM emulation with **Lean-certified guarded `QuadAnchor`** & `NVFP4-Max6 + H16` (24 runs) + guarded real-GPT SQNR audit |
| `data/blackwell_gpt_fp4_results.json` | Archived v1.0.0 single-seed Blackwell FineWeb-10B 53M GPT run (unconstrained forward `QuadAnchor`, retained for provenance) |
| `experiments/run_local_fp4_benchmarks.py` | Reproducible NumPy + Matplotlib benchmark (NVIDIA 125/125 RNE ties, guarded `QuadAnchor`, true FP32, separated RNGs) & Figures 1-4 |
| `experiments/eval_fineweb_fp4_gpt.py` | Pinned FineWeb-10B 53M Modern GPT BF16-GEMM FP4 emulation harness (`--steps 800`, `--seeds`, `--bench-kernel`, guarded `QuadAnchor`, `Max6 + H16`) |
| `experiments/plot_blackwell_fig5.py` | Figure 5 vector plot generator for 3-seed Blackwell FineWeb-10B results |
| `experiments/eval_fp4_pytorch_gpu.py` | Companion synthetic-task PyTorch GPU FP4 harness (aligned NVIDIA RNE ties & guarded `QuadAnchor`) |
| `paper/FP4_Minimax_Hadamard_Lean4.tex` | Full manuscript (pure ASCII LaTeX, v1.1.2) + compiled PDF & 5 vector figures |

---

## Quick Verification

```bash
# 1. Build pure-kernel Lean 4.37.0 formalization & audit all 187 public theorems (70 domain + 117 foundation)
cd lean && lake build && lake env lean Fp4Cert/Audit.lean && cd ..

# 2. Compile and run pure ISO C99 strict-schema zero-float JSON certificate verifier (zero __int128, zero floats)
cc -std=c99 -pedantic -pedantic-errors -Wall -Wextra -Werror -O2 \
  verifiers/c99/verify_fp4_certs.c -o /tmp/verify_fp4_certs && \
  /tmp/verify_fp4_certs data/fp4_minimax_certificates.json

# 3. Run strict-schema zero-float Python verifier & 16-case dual Python+C99 negative tamper suite
python3 verifiers/python/verify_fp4_certs.py data/fp4_minimax_certificates.json
python3 tests/test_negative_tamper.py /tmp/verify_fp4_certs

# 4. Verify SHA-256 certificate manifest
shasum -a 256 -c data/SHA256SUMS
```

---

## Empirical Summary (v1.1.2)

### 1. Head-to-Head Block Quantization SQNR & Normal-Domain $\ell_\infty$ Guard (65,536 elems/dist, 100% normal-domain blocks)

Pure minimax scaling (`NVFP4-Minimax`: `19.74 dB` Gaussian vs. `20.40 dB` for `NVFP4-Max6`) trades average SQNR for worst-case $\ell_\infty \le 9/73$. Guarded `QuadAnchor` improves modestly over `NVFP4-4/6` (`+0.19 dB` Gaussian, `+0.10 dB` Laplace, `+0.07 dB` $t_3$, `0.00 dB` on $10\times$ outlier / adversarial peaks) while keeping worst-case normal-domain $\ell_\infty \le 9/73$ (the guard costs `25.96 -> 20.40 dB` on adversarial peaks):

| FP4 Quantization Scheme | Gaussian (dB) | Laplace (dB) | Student-$t_3$ (dB) | 10$\times$ Outlier (dB) | Adv. Peak (dB) | Worst Normal Blk $\ell_\infty$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NVFP4-Max6` | `20.40` | `20.72` | `20.82` | `20.90` | `16.45` | `0.1748` (`> 9/73`) |
| `NVFP4-4/6` (MIT) | `21.21` | `21.22` | `21.18` | `20.91` | `20.40` | `0.1724` (`> 9/73`) |
| `NVFP4-Minimax` (`73/16` ceil) | `19.74` | `19.10` | `18.38` | `17.19` | `19.08` | `0.1233` (`≤ 9/73`) |
| `NVFP4-QuadAnchor` ($\ell_\infty$-guarded) | `21.40` | `21.32` | `21.25` | `20.91` | `20.40` | `0.1233` (`≤ 9/73`) |
| `NVFP4-QuadAnchor` + $H_{16}$ | `21.38` | `21.36` | `21.40` | `21.33` | `23.98` | *(rotated basis)* |
| *Ablation: QuadAnchor (unguarded MSE)* | *`21.47`* | *`21.38`* | *`21.27`* | *`20.91`* | *`25.96`* | *`0.1861` (`> 9/73`)* |

### 2. Controlled 3-Block Residual FP4 Training (Genuine `float32` Baseline, Shared Identical Minibatches, 3 Seeds)

All `NVFP4` variants remain within one standard deviation of the `FP32` baseline (`1.2115 ± 0.0167`); this benchmark is an end-to-end protocol stability check, not evidence of training-loss separation among `NVFP4` variants:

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

### 3. 3-Seed Blackwell FineWeb-10B 53.02M Modern GPT (Lean-Certified Guarded `QuadAnchor`, BF16-GEMM Emulation)

Pinned dataset `kjj0/fineweb10B-gpt2` @ `889765ea1f90` (verified SHA-256), 800 AdamW steps = 26.21M tokens/run across **3 seeds** (`20261223`, `20261224`, `20261225`; 24 runs = 629M total tokens, `65.3 min` wall time on NVIDIA RTX PRO 6000 Blackwell Workstation Edition, `data/blackwell_gpt_fp4_multiseed_results.json`), numerical FP4 quantization-dequantization emulation executing GEMMs in BF16 (not native FP4 Tensor Core GEMM throughput; standalone 8.39M-element CUDA-event kernel timings via `--bench-kernel`: `0.2484 ms` for `NVFP4-Max6`, `0.3055 ms` for guarded `NVFP4-QuadAnchor`, `0.4670 ms` for guarded `NVFP4-QuadAnchor + H16`). **Key takeaways:** (i) Certified $\ell_\infty$-guarded `NVFP4-QuadAnchor` achieves the lowest 3-seed mean validation loss (`5.4379 ± 0.0169`) and highest real-GPT weight SQNR (`21.380 dB`; `+H16` highest activation SQNR `21.595 dB`), **but all NVFP4 methods, `MXFP4 + H32`, and `BF16` lie within overlapping $\sim 1\sigma$ intervals** (no statistically significant training-loss separation among NVFP4 variants); (ii) unrotated `MXFP4-OCP v1.0` degrades by $>4\sigma$ (`5.5688 ± 0.0280`), fully recovered by $H_{32}$ (`5.4502 ± 0.0127`) at a `26.7%` emulated throughput cost; (iii) offline `MXFP4-Minimax` has **lower** average SQNR (`18.121 / 16.675 dB`) than `MXFP4-OCP v1.0` (`18.670 / 17.493 dB`), confirming minimax optimizes worst-case $\ell_\infty$ rather than average MSE. *(The earlier v1.0.0 single-seed unguarded run is retained in `data/blackwell_gpt_fp4_results.json` for provenance.)*

| Configuration (Fwd RNE + Bwd SR, 3 Seeds) | FineWeb Val Loss | Val PPL | Emul. Speed | Real GPT Weights SQNR | Real GPT Activations SQNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BF16 Baseline | `5.4463 ± 0.0100` | `231.91 ± 2.33` | `308.2k tok/s` | — | — |
| MXFP4-Minimax (`ceil UE8M0`, offline SQNR only) | — | — | — | `18.121 dB` | `16.675 dB` |
| MXFP4-OCP v1.0 | `5.5688 ± 0.0280` | `262.20 ± 7.32` | `207.8k tok/s` | `18.670 dB` | `17.493 dB` |
| MXFP4-OCP v1.0 + H32 | `5.4502 ± 0.0127` | `232.82 ± 2.96` | `152.4k tok/s` | `18.670 dB` | `18.907 dB` |
| NVFP4-Max6 (two-level + ceil-6 SR) | `5.4509 ± 0.0409` | `233.09 ± 9.63` | `164.4k tok/s` | `20.433 dB` | `20.903 dB` |
| NVFP4-Max6 + H16 | `5.4538 ± 0.0024` | `233.63 ± 0.56` | `128.6k tok/s` | — | — |
| NVFP4-4/6 (MIT, Unbiased SR) | `5.4535 ± 0.0197` | `233.61 ± 4.59` | `163.3k tok/s` | `21.214 dB` | `21.475 dB` |
| NVFP4-QuadAnchor (Lean-certified guarded $\le 9/73$) | `5.4379 ± 0.0169` | `229.97 ± 3.87` | `153.7k tok/s` | `21.380 dB` | `21.588 dB` |
| NVFP4-QuadAnchor + H16 (Lean-certified guarded) | `5.4494 ± 0.0143` | `232.64 ± 3.32` | `123.8k tok/s` | `21.377 dB` | `21.595 dB` |
