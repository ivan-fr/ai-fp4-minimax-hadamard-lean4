import Fp4Cert.Fp4Formats

/-!
# Exact Stochastic-Rounding Variance, Zero-Gap Parametric SNR Noise-Threshold Theorem,
# E2M1 SR-to-Descent Bridge & Deterministic `E2M1` Per-Entry Zero-Flushing Theorem

100% pure-kernel Lean 4.37.0 (zero Mathlib).
Proves:
1. **Exact Stochastic Rounding Unbiasedness & Variance (`sr_unbiased_exact`, `sr_variance_exact_and_bound`,
   `sr_variance_attained_at_midpoint`)** for any bracket `[a, b]`, and the exact `16/9` worst-case
   SR variance reduction of `max-4` (`M^2/64`) vs `max-6` (`M^2/36`) on `E2M1`.
2. **Concrete Non-Vacuous `Smooth1D K L` Class** (inhabited explicitly by `quadSmooth1D L`!).
3. **Zero-Gap Parametric 1D SNR Descent Theorem (`sr_parametric_descent_lower`,
   `sr_parametric_descent_zero_gap_quad`, `sqrt3_exact_threshold_at_alpha_3_2`)**:
   For ANY `L`-smooth 1D function, ANY unbiased 2-point noise distribution `(e1, e2)` of variance
   `sigmaSq`, and ANY step size `η = α / L` (`0 < α < 2`):
   $$\mathbb{E}[f(x) - f(x - \eta(g + e))] \ge \frac{\alpha}{2L}\left((2 - \alpha) g^2 - \alpha\,\sigma_q^2\right),$$
   with **exact equality (zero gap!)** on `quadSmooth1D L`, giving exact squared threshold
   `g^2 > (α / (2 - α)) * σ_q^2` — which equals **`3 * σ_q^2` (`|g| > √3 · σ_q`) at `α = 3/2`**.
4. **Direct `E2M1` SR-Variance-to-Descent Bridge (`e2m1SrNoisePos_sigmaSq_eq`,
   `sr_e2m1_max4_alpha_3_2_descent`, `sr_e2m1_max6_alpha_3_2_descent`)**:
   Instantiates `UnbiasedSRNoise` with the ACTUAL 7-bracket `E2M1` stochastic-rounding distribution
   under `max-4` (`s = M/4`, `σ_q^2 ≤ M^2/64`) and `max-6` (`s = M/6`, `σ_q^2 ≤ M^2/36`),
   proving directly that `64 g^2 > 3 M^2` (max-4) and `12 g^2 > M^2` (max-6) guarantee strict
   1D expected descent at `α = 3/2`.
5. **Adaptive Step-Size Descent (`sr_optimal_stepsize_strict_descent`) vs Deterministic `E2M1`
   Per-Entry Dead-Zone Zero-Flushing (`deterministic_e2m1_deadzone_stall`)**:
   proving that for any tiny gradient coordinate `|g| ≤ s / 4` inside a block, deterministic RNE
   flushes that entry to `0` (`x - η * 0 = x`) for every `η`, whereas SR with
   `η* = (1/L) * g^2 / (g^2 + σ_q^2)` achieves strict 1D expected descent for every `g ≠ 0`.
   (Note: in microscaled blocks `s ~ M/4..M/6`, dominant block entries near `M` are never inside
   `|g| ≤ s/4`, so full models with FP32 master weights do not globally stall.)
-/

namespace Fp4Cert
open Classical

section StochasticRounding
variable {K : Type u} [OrderedField K]

/-- Exact stochastic rounding probability `p = (x - a) / (b - a)` of rounding up to `b`. -/
def srProb (a b x : K) : K := (x - a) / (b - a)

/-- `srProb a b x ∈ [0, 1]` whenever `a ≤ x ≤ b` and `a < b`. -/
theorem srProb_bounds {a b x : K} (hab : a < b) (hax : a ≤ x) (hxb : x ≤ b) :
    0 ≤ srProb a b x ∧ srProb a b x ≤ 1 := by
  have hba : 0 < b - a := sub_pos.mpr hab
  unfold srProb
  refine ⟨div_nonneg (sub_nonneg.mpr hax) hba, ?_⟩
  rw [div_le_iff_pos hba, OrderedField.one_mul]
  exact sub_le_sub_right hxb a

/-- **Theorem E1a (Exact Stochastic Rounding Unbiasedness)**:
    `(1 - p) * a + p * b = x` identically! -/
theorem sr_unbiased_exact {a b x : K} (hab : a < b) :
    (1 - srProb a b x) * a + srProb a b x * b = x := by
  have hba : b - a ≠ 0 := ne_of_gt (sub_pos.mpr hab)
  unfold srProb
  have hre : (1 - (x - a) / (b - a)) * a + ((x - a) / (b - a)) * b =
             a + ((x - a) / (b - a)) * (b - a) := by
    rw [right_distrib_sub, OrderedField.one_mul, left_distrib_sub]
    simp only [OrderedField.sub_eq_add_neg]; ac_rfl
  rw [hre, div_mul_cancel _ hba, OrderedField.add_comm, sub_add_cancel]

private theorem sq_sub_four_mul (u v : K) :
    (u + v) * (u + v) - u * v * ofNat K 4 = (u - v) * (u - v) := by
  rw [OrderedField.left_distrib, right_distrib, right_distrib, OrderedField.mul_comm v u,
      left_distrib_sub, right_distrib_sub, right_distrib_sub, OrderedField.mul_comm v u]
  have h4uv : u * v * ofNat K 4 = u * v + u * v + (u * v + u * v) := by
    have h4e : ofNat K 4 = (1 + 1) + (1 + 1) := by simp [ofNat, OrderedField.zero_add]; ac_rfl
    rw [h4e, OrderedField.left_distrib, OrderedField.left_distrib, mul_one]
  rw [h4uv]
  simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]
  have hc : (u * u + u * v + (u * v + v * v)) +
            ((-(u * v) + -(u * v)) + (-(u * v) + -(u * v))) =
            (u * u + -(u * v) + (-(u * v) + v * v)) +
            (u * v + -(u * v)) + (u * v + -(u * v)) := by ac_rfl
  rw [hc, OrderedField.add_neg_cancel, add_zero, add_zero]

/-- **Theorem E1b (Exact Stochastic Rounding Variance Identity & Tight Quarter-Step Upper Bound)**:
    `(1 - p) * (a - x)^2 + p * (b - x)^2 = (x - a) * (b - x) ≤ (b - a)^2 / 4`,
    attained with exact equality at midpoint `x = (a + b) / 2`! -/
theorem sr_variance_exact_and_bound {a b x : K} (hab : a < b) :
    (1 - srProb a b x) * ((a - x) * (a - x)) + srProb a b x * ((b - x) * (b - x)) =
      (x - a) * (b - x) ∧
    (x - a) * (b - x) ≤ ((b - a) * (b - a)) / ofNat K 4 := by
  have hba_pos : 0 < b - a := sub_pos.mpr hab
  have hba : b - a ≠ 0 := ne_of_gt hba_pos
  have h1p : 1 - srProb a b x = (b - x) / (b - a) := by
    unfold srProb
    apply mul_right_cancel hba
    rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel _ hba, div_mul_cancel _ hba]
    simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]
    have hc : b + -a + (-x + a) = b + -x + (-a + a) := by ac_rfl
    rw [hc, neg_add_cancel, add_zero]
  constructor
  · rw [h1p]; unfold srProb
    apply mul_right_cancel hba
    rw [right_distrib]
    have hL1 : (b - x) / (b - a) * ((a - x) * (a - x)) * (b - a) = (b - x) * ((x - a) * (x - a)) := by
      have hre : (b - x) / (b - a) * ((a - x) * (a - x)) * (b - a) =
                 ((b - x) / (b - a) * (b - a)) * ((a - x) * (a - x)) := by ac_rfl
      rw [hre, div_mul_cancel _ hba]
      have hsq : (a - x) * (a - x) = (x - a) * (x - a) := by rw [← neg_sub x a, neg_mul_neg]
      rw [hsq]
    have hL2 : (x - a) / (b - a) * ((b - x) * (b - x)) * (b - a) = (x - a) * ((b - x) * (b - x)) := by
      have hre : (x - a) / (b - a) * ((b - x) * (b - x)) * (b - a) =
                 ((x - a) / (b - a) * (b - a)) * ((b - x) * (b - x)) := by ac_rfl
      rw [hre, div_mul_cancel _ hba]
    rw [hL1, hL2]
    have hsum : (x - a) + (b - x) = b - a := by
      simp only [OrderedField.sub_eq_add_neg]
      have hc : x + -a + (b + -x) = b + -a + (x + -x) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero]
    rw [← hsum, OrderedField.left_distrib]; ac_rfl
  · have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
    rw [le_div_iff_pos h4]
    apply sub_nonneg.mp
    have huv : (x - a) + (b - x) = b - a := by
      simp only [OrderedField.sub_eq_add_neg]
      have hc : x + -a + (b + -x) = b + -a + (x + -x) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero]
    rw [← huv, sq_sub_four_mul (x - a) (b - x)]
    exact sq_nonneg ((x - a) - (b - x))

/-- Exact midpoint attainment of `(b - a)^2 / 4`. -/
theorem sr_variance_attained_at_midpoint {a b : K} :
    let m := (a + b) / ofNat K 2
    (m - a) * (b - m) = ((b - a) * (b - a)) / ofNat K 4 := by
  intro m
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have hma : m - a = (b - a) / ofNat K 2 := by
    apply mul_right_cancel (ne_of_gt h2)
    rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2)]
    have h2a : a * ofNat K 2 = a + a := by
      have h2e : ofNat K 2 = (1 : K) + 1 := by simp [ofNat, OrderedField.zero_add]
      rw [h2e, OrderedField.left_distrib, mul_one]
    rw [h2a, OrderedField.sub_eq_add_neg, neg_add, OrderedField.sub_eq_add_neg]
    have hc : a + b + (-a + -a) = b + -a + (a + -a) := by ac_rfl
    rw [hc, OrderedField.add_neg_cancel, add_zero]
  have hbm : b - m = (b - a) / ofNat K 2 := by
    apply mul_right_cancel (ne_of_gt h2)
    rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2)]
    have h2b : b * ofNat K 2 = b + b := by
      have h2e : ofNat K 2 = (1 : K) + 1 := by simp [ofNat, OrderedField.zero_add]
      rw [h2e, OrderedField.left_distrib, mul_one]
    rw [h2b, OrderedField.sub_eq_add_neg, neg_add, OrderedField.sub_eq_add_neg]
    have hc : b + b + (-a + -b) = b + -a + (b + -b) := by ac_rfl
    rw [hc, OrderedField.add_neg_cancel, add_zero]
  rw [hma, hbm, div_mul_div (ne_of_gt h2) (ne_of_gt h2), ← ofNat_mul]

/-- Exact per-coordinate analytic stochastic-rounding variance on the non-negative `E2M1`
    codebook `[0, 6]` in normalized units `t = |x| / s`, scaled back by `s^2`.
    Each bracket `[a, b]` has exact SR variance `(t - a) * (b - t) * s^2`. -/
noncomputable def e2m1SrVarPos (s t : K) : K :=
  let v :=
    if t ≤ ofNat K 1 / ofNat K 2 then t * (ofNat K 1 / ofNat K 2 - t)
    else if t ≤ ofNat K 1 then (t - ofNat K 1 / ofNat K 2) * (ofNat K 1 - t)
    else if t ≤ ofNat K 3 / ofNat K 2 then (t - ofNat K 1) * (ofNat K 3 / ofNat K 2 - t)
    else if t ≤ ofNat K 2 then (t - ofNat K 3 / ofNat K 2) * (ofNat K 2 - t)
    else if t ≤ ofNat K 3 then (t - ofNat K 2) * (ofNat K 3 - t)
    else if t ≤ ofNat K 4 then (t - ofNat K 3) * (ofNat K 4 - t)
    else (t - ofNat K 4) * (ofNat K 6 - t)
  v * (s * s)

private theorem e2m1_qr_lt {p1 q1 p2 q2 : Nat} (hq1 : 0 < q1) (hq2 : 0 < q2)
    (h : p1 * q2 < p2 * q1) : ofNat K p1 / ofNat K q1 < ofNat K p2 / ofNat K q2 := by
  have h1 : (0 : K) < ofNat K q1 := ofNat_pos hq1
  have h2 : (0 : K) < ofNat K q2 := ofNat_pos hq2
  rw [div_lt_iff_pos h1, OrderedField.mul_comm (ofNat K p2 / ofNat K q2),
      mul_div_assoc _ _ (ne_of_gt h2), lt_div_iff_pos h2, OrderedField.mul_comm (ofNat K q1)]
  rw [← ofNat_mul, ← ofNat_mul]
  exact ofNat_lt_of_lt h

private theorem e2m1_qr_le {p1 q1 p2 q2 : Nat} (hq1 : 0 < q1) (hq2 : 0 < q2)
    (h : p1 * q2 ≤ p2 * q1) : ofNat K p1 / ofNat K q1 ≤ ofNat K p2 / ofNat K q2 := by
  have h1 : (0 : K) < ofNat K q1 := ofNat_pos hq1
  have h2 : (0 : K) < ofNat K q2 := ofNat_pos hq2
  rw [div_le_iff_pos h1, OrderedField.mul_comm (ofNat K p2 / ofNat K q2),
      mul_div_assoc _ _ (ne_of_gt h2), le_div_iff_pos h2, OrderedField.mul_comm (ofNat K q1)]
  rw [← ofNat_mul, ← ofNat_mul]
  exact ofNat_le_of_le h

private theorem bracket_var_le {a b t : K} (hab : a < b) :
    (t - a) * (b - t) ≤ ((b - a) * (b - a)) / ofNat K 4 :=
  (sr_variance_exact_and_bound hab (x := t)).2

/-- **Theorem E1c-i (Exact `E2M1` Max-4 vs Max-6 SR Variance Upper Bounds & Midpoint Attainment)**:
    For ANY block peak `M > 0`:
    1. Under max-4 scaling (`s = M / 4`), EVERY coordinate `0 ≤ x ≤ M` has exact `E2M1` SR variance
       `e2m1SrVarPos (M/4) (x / (M/4)) ≤ M^2 / 64`, attained identically at `x = (7/8) * M` (`t = 7/2`).
    2. Under max-6 scaling (`s = M / 6`), EVERY coordinate `0 ≤ x ≤ M` has exact `E2M1` SR variance
       `e2m1SrVarPos (M/6) (x / (M/6)) ≤ M^2 / 36`, attained identically at `x = (5/6) * M` (`t = 5`). -/
theorem e2m1_sr_variance_exact_max4_max6 {M : K} (hM : 0 < M) :
    (∀ x : K, 0 ≤ x → x ≤ M →
      e2m1SrVarPos (M / ofNat K 4) (x / (M / ofNat K 4)) ≤ (M * M) / ofNat K 64) ∧
    e2m1SrVarPos (M / ofNat K 4) (((ofNat K 7 / ofNat K 8) * M) / (M / ofNat K 4)) = (M * M) / ofNat K 64 ∧
    (∀ x : K, 0 ≤ x → x ≤ M →
      e2m1SrVarPos (M / ofNat K 6) (x / (M / ofNat K 6)) ≤ (M * M) / ofNat K 36) ∧
    e2m1SrVarPos (M / ofNat K 6) (((ofNat K 5 / ofNat K 6) * M) / (M / ofNat K 6)) = (M * M) / ofNat K 36 := by
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h6 : (0 : K) < ofNat K 6 := ofNat_pos (by omega)
  have h8 : (0 : K) < ofNat K 8 := ofNat_pos (by omega)
  have h16 : (0 : K) < ofNat K 16 := ofNat_pos (by omega)
  have h36 : (0 : K) < ofNat K 36 := ofNat_pos (by omega)
  have h64 : (0 : K) < ofNat K 64 := ofNat_pos (by omega)
  have hM4 : 0 < M / ofNat K 4 := div_pos hM h4
  have hM6 : 0 < M / ofNat K 6 := div_pos hM h6
  have h12_pos : (0 : K) < ofNat K 1 / ofNat K 2 := div_pos (ofNat_pos (by omega)) h2
  have h12_lt_1 : ofNat K 1 / ofNat K 2 < ofNat K 1 := by
    rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  have h1_lt_32 : ofNat K 1 < ofNat K 3 / ofNat K 2 := by
    rw [lt_div_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  have h32_lt_2 : ofNat K 3 / ofNat K 2 < ofNat K 2 := by
    rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  -- Helper: normalized bracket variance on t ∈ [0, 4] is ≤ 1/4
  have hvar_le_14 : ∀ t : K, t ≤ ofNat K 4 →
      (if t ≤ ofNat K 1 / ofNat K 2 then t * (ofNat K 1 / ofNat K 2 - t)
       else if t ≤ ofNat K 1 then (t - ofNat K 1 / ofNat K 2) * (ofNat K 1 - t)
       else if t ≤ ofNat K 3 / ofNat K 2 then (t - ofNat K 1) * (ofNat K 3 / ofNat K 2 - t)
       else if t ≤ ofNat K 2 then (t - ofNat K 3 / ofNat K 2) * (ofNat K 2 - t)
       else if t ≤ ofNat K 3 then (t - ofNat K 2) * (ofNat K 3 - t)
       else if t ≤ ofNat K 4 then (t - ofNat K 3) * (ofNat K 4 - t)
       else (t - ofNat K 4) * (ofNat K 6 - t)) ≤ ofNat K 1 / ofNat K 4 := by
    intro t ht4
    have hhalf_sq : ((ofNat K 1 / ofNat K 2) * (ofNat K 1 / ofNat K 2)) / ofNat K 4 ≤ ofNat K 1 / ofNat K 4 := by
      rw [div_mul_div (ne_of_gt h2) (ne_of_gt h2), ← ofNat_mul, ← ofNat_mul]
      have h116 : (ofNat K 1 / ofNat K 4) / ofNat K 4 = ofNat K 1 / ofNat K 16 := by
        rw [div_eq_div_iff_pos h4 h16]
        have h16e : ofNat K 16 = ofNat K 4 * ofNat K 4 := by rw [← ofNat_mul]
        rw [h16e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h4), ofNat_one, OrderedField.one_mul]
      rw [h116]; exact e2m1_qr_le (by omega) (by omega) (by omega)
    have h1_sub_12 : ofNat K 1 - ofNat K 1 / ofNat K 2 = ofNat K 1 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
      have h2e : ofNat K 1 + ofNat K 1 = ofNat K 2 := by rw [← ofNat_add]
      rw [← h2e, add_sub_cancel]
    have h32_sub_1 : ofNat K 3 / ofNat K 2 - ofNat K 1 = ofNat K 1 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
      have h3e : ofNat K 1 + ofNat K 2 = ofNat K 3 := by rw [← ofNat_add]
      rw [← h3e, add_sub_cancel]
    have h2_sub_32 : ofNat K 2 - ofNat K 3 / ofNat K 2 = ofNat K 1 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
      have h4e : ofNat K 1 + ofNat K 3 = ofNat K 4 := by rw [← ofNat_add]
      rw [← h4e, add_sub_cancel]
    have h3_sub_2 : ofNat K 3 - ofNat K 2 = ofNat K 1 := by
      have h3e : ofNat K 1 + ofNat K 2 = ofNat K 3 := by rw [← ofNat_add]
      rw [← h3e, add_sub_cancel]
    have h4_sub_3 : ofNat K 4 - ofNat K 3 = ofNat K 1 := by
      have h4e : ofNat K 1 + ofNat K 3 = ofNat K 4 := by rw [← ofNat_add]
      rw [← h4e, add_sub_cancel]
    split
    · have hb := bracket_var_le (t := t) h12_pos
      rw [sub_zero, sub_zero] at hb
      exact OrderedField.le_trans hb hhalf_sq
    · split
      · have hb := bracket_var_le (t := t) h12_lt_1
        rw [h1_sub_12] at hb; exact OrderedField.le_trans hb hhalf_sq
      · split
        · have hb := bracket_var_le (t := t) h1_lt_32
          rw [h32_sub_1] at hb; exact OrderedField.le_trans hb hhalf_sq
        · split
          · have hb := bracket_var_le (t := t) h32_lt_2
            rw [h2_sub_32] at hb; exact OrderedField.le_trans hb hhalf_sq
          · split
            · have hb := bracket_var_le (t := t) (ofNat_lt_of_lt (K := K) (by omega : 2 < 3))
              rw [h3_sub_2, ofNat_one, mul_one] at hb; simpa [ofNat_one] using hb
            · have hb := bracket_var_le (t := t) (ofNat_lt_of_lt (K := K) (by omega : 3 < 4))
              rw [h4_sub_3, ofNat_one, mul_one] at hb; simpa [ofNat_one] using hb
  -- Helper: normalized bracket variance on any t ≤ 6 is ≤ 1
  have hvar_le_1 : ∀ t : K,
      (if t ≤ ofNat K 1 / ofNat K 2 then t * (ofNat K 1 / ofNat K 2 - t)
       else if t ≤ ofNat K 1 then (t - ofNat K 1 / ofNat K 2) * (ofNat K 1 - t)
       else if t ≤ ofNat K 3 / ofNat K 2 then (t - ofNat K 1) * (ofNat K 3 / ofNat K 2 - t)
       else if t ≤ ofNat K 2 then (t - ofNat K 3 / ofNat K 2) * (ofNat K 2 - t)
       else if t ≤ ofNat K 3 then (t - ofNat K 2) * (ofNat K 3 - t)
       else if t ≤ ofNat K 4 then (t - ofNat K 3) * (ofNat K 4 - t)
       else (t - ofNat K 4) * (ofNat K 6 - t)) ≤ ofNat K 1 := by
    intro t
    by_cases ht4 : t ≤ ofNat K 4
    · have h14_1 : ofNat K 1 / ofNat K 4 ≤ ofNat K 1 := by
        rw [div_le_iff_pos h4, ← ofNat_mul]; exact ofNat_le_of_le (by omega)
      exact OrderedField.le_trans (hvar_le_14 t ht4) h14_1
    · have n1 : ¬ t ≤ ofNat K 1 / ofNat K 2 := not_le_of_lt (lt_trans (by rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)) (lt_of_not_le ht4))
      have n2 : ¬ t ≤ ofNat K 1 := not_le_of_lt (lt_trans (ofNat_lt_of_lt (by omega)) (lt_of_not_le ht4))
      have n3 : ¬ t ≤ ofNat K 3 / ofNat K 2 := not_le_of_lt (lt_trans (by rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)) (lt_of_not_le ht4))
      have n4 : ¬ t ≤ ofNat K 2 := not_le_of_lt (lt_trans (ofNat_lt_of_lt (by omega)) (lt_of_not_le ht4))
      have n5 : ¬ t ≤ ofNat K 3 := not_le_of_lt (lt_trans (ofNat_lt_of_lt (by omega)) (lt_of_not_le ht4))
      simp only [n1, n2, n3, n4, n5, ht4, ↓reduceIte]
      have hb := bracket_var_le (t := t) (ofNat_lt_of_lt (K := K) (by omega : 4 < 6))
      have h64_sub : ofNat K 6 - ofNat K 4 = ofNat K 2 := by
        have h6e : ofNat K 2 + ofNat K 4 = ofNat K 6 := by rw [← ofNat_add]
        rw [← h6e, add_sub_cancel]
      rw [h64_sub, ← ofNat_mul, div_self (ne_of_gt h4), ← ofNat_one] at hb
      exact hb
  have hM4_sq : (ofNat K 1 / ofNat K 4) * ((M / ofNat K 4) * (M / ofNat K 4)) = (M * M) / ofNat K 64 := by
    rw [div_mul_div (ne_of_gt h4) (ne_of_gt h4), div_mul_div (ne_of_gt h4) (ne_of_gt (OrderedField.mul_pos h4 h4))]
    rw [ofNat_one, OrderedField.one_mul, ← ofNat_mul, ← ofNat_mul]
  have hM6_sq : ofNat K 1 * ((M / ofNat K 6) * (M / ofNat K 6)) = (M * M) / ofNat K 36 := by
    rw [ofNat_one, OrderedField.one_mul, div_mul_div (ne_of_gt h6) (ne_of_gt h6), ← ofNat_mul]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x _ hxM
    unfold e2m1SrVarPos
    have ht4 : x / (M / ofNat K 4) ≤ ofNat K 4 := by
      rw [div_le_iff_pos hM4, OrderedField.mul_comm (ofNat K 4), div_mul_cancel _ (ne_of_gt h4)]
      exact hxM
    have hsq_nn : 0 ≤ (M / ofNat K 4) * (M / ofNat K 4) := sq_nonneg _
    rw [← hM4_sq]
    exact mul_le_mul_of_nonneg_right (hvar_le_14 _ ht4) hsq_nn
  · -- Attainment at x = (7/8)*M ⇒ t = 7/2 ∈ (3, 4]
    have ht_eq : ((ofNat K 7 / ofNat K 8) * M) / (M / ofNat K 4) = ofNat K 7 / ofNat K 2 := by
      rw [div_eq_div_iff_pos hM4 h2]
      apply mul_right_cancel (ne_of_gt h8)
      have hL : ofNat K 7 / ofNat K 8 * M * ofNat K 2 * ofNat K 8 =
                (ofNat K 7 / ofNat K 8 * ofNat K 8) * (M * ofNat K 2) := by ac_rfl
      have h8e : ofNat K 8 = ofNat K 4 * ofNat K 2 := by rw [← ofNat_mul]
      have hR : ofNat K 7 * (M / ofNat K 4) * ofNat K 8 =
                ofNat K 7 * ((M / ofNat K 4 * ofNat K 4) * ofNat K 2) := by rw [h8e]; ac_rfl
      rw [hL, hR, div_mul_cancel _ (ne_of_gt h8), div_mul_cancel _ (ne_of_gt h4)]
    rw [ht_eq]; unfold e2m1SrVarPos
    have n1 : ¬ (ofNat K 7 / ofNat K 2 ≤ ofNat K 1 / ofNat K 2) := not_le_of_lt (e2m1_qr_lt (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 7 / ofNat K 2 ≤ ofNat K 1) := not_le_of_lt (by rw [lt_div_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    have n3 : ¬ (ofNat K 7 / ofNat K 2 ≤ ofNat K 3 / ofNat K 2) := not_le_of_lt (e2m1_qr_lt (by omega) (by omega) (by omega))
    have n4 : ¬ (ofNat K 7 / ofNat K 2 ≤ ofNat K 2) := not_le_of_lt (by rw [lt_div_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    have n5 : ¬ (ofNat K 7 / ofNat K 2 ≤ ofNat K 3) := not_le_of_lt (by rw [lt_div_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    have hle4 : ofNat K 7 / ofNat K 2 ≤ ofNat K 4 := by rw [div_le_iff_pos h2, ← ofNat_mul]; exact ofNat_le_of_le (by omega)
    simp only [n1, n2, n3, n4, n5, hle4, ↓reduceIte]
    have h72_3 : ofNat K 7 / ofNat K 2 - ofNat K 3 = ofNat K 1 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
      have h7e : ofNat K 1 + ofNat K 6 = ofNat K 7 := by rw [← ofNat_add]
      rw [← h7e, add_sub_cancel]
    have h4_72 : ofNat K 4 - ofNat K 7 / ofNat K 2 = ofNat K 1 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
      have h8e : ofNat K 1 + ofNat K 7 = ofNat K 8 := by rw [← ofNat_add]
      rw [← h8e, add_sub_cancel]
    rw [h72_3, h4_72, div_mul_div (ne_of_gt h2) (ne_of_gt h2), ← ofNat_mul, ← ofNat_mul, hM4_sq]
  · intro x _ _
    unfold e2m1SrVarPos
    have hsq_nn : 0 ≤ (M / ofNat K 6) * (M / ofNat K 6) := sq_nonneg _
    rw [← hM6_sq]
    exact mul_le_mul_of_nonneg_right (hvar_le_1 _) hsq_nn
  · -- Attainment at x = (5/6)*M ⇒ t = 5 ∈ (4, 6]
    have ht_eq : ((ofNat K 5 / ofNat K 6) * M) / (M / ofNat K 6) = ofNat K 5 := by
      apply mul_right_cancel (ne_of_gt hM6)
      rw [div_mul_cancel _ (ne_of_gt hM6)]
      apply mul_right_cancel (ne_of_gt h6)
      have hL : ofNat K 5 / ofNat K 6 * M * ofNat K 6 = (ofNat K 5 / ofNat K 6 * ofNat K 6) * M := by ac_rfl
      have hR : ofNat K 5 * (M / ofNat K 6) * ofNat K 6 = ofNat K 5 * (M / ofNat K 6 * ofNat K 6) := by ac_rfl
      rw [hL, hR, div_mul_cancel _ (ne_of_gt h6), div_mul_cancel _ (ne_of_gt h6)]
    rw [ht_eq]; unfold e2m1SrVarPos
    have n1 : ¬ (ofNat K 5 ≤ ofNat K 1 / ofNat K 2) := not_le_of_lt (by rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    have n2 : ¬ (ofNat K 5 ≤ ofNat K 1) := not_le_of_lt (ofNat_lt_of_lt (by omega))
    have n3 : ¬ (ofNat K 5 ≤ ofNat K 3 / ofNat K 2) := not_le_of_lt (by rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    have n4 : ¬ (ofNat K 5 ≤ ofNat K 2) := not_le_of_lt (ofNat_lt_of_lt (by omega))
    have n5 : ¬ (ofNat K 5 ≤ ofNat K 3) := not_le_of_lt (ofNat_lt_of_lt (by omega))
    have n6 : ¬ (ofNat K 5 ≤ ofNat K 4) := not_le_of_lt (ofNat_lt_of_lt (by omega))
    simp only [n1, n2, n3, n4, n5, n6, ↓reduceIte]
    have h54 : ofNat K 5 - ofNat K 4 = ofNat K 1 := by
      have h5e : ofNat K 1 + ofNat K 4 = ofNat K 5 := by rw [← ofNat_add]
      rw [← h5e, add_sub_cancel]
    have h65 : ofNat K 6 - ofNat K 5 = ofNat K 1 := by
      have h6e : ofNat K 1 + ofNat K 5 = ofNat K 6 := by rw [← ofNat_add]
      rw [← h6e, add_sub_cancel]
    rw [h54, h65, ofNat_one, mul_one, ← ofNat_one, hM6_sq]

/-- **Theorem E1c-ii (Exact `16/9` SR Variance Reduction of Max-4 vs Max-6 on `E2M1`)**:
    Dividing the exact worst-case `E2M1` SR variance under max-6 (`M^2/36`, certified above)
    by that under max-4 (`M^2/64`, certified above) yields exact ratio `16 / 9`. -/
theorem e2m1_sr_variance_max6_over_max4 {M : K} (hM : 0 < M) :
    ((M * M) / ofNat K 36) / ((M * M) / ofNat K 64) = ofNat K 16 / ofNat K 9 := by
  have hM2 : (0 : K) < M * M := OrderedField.mul_pos hM hM
  have h36 : (0 : K) < ofNat K 36 := ofNat_pos (by omega)
  have h64 : (0 : K) < ofNat K 64 := ofNat_pos (by omega)
  have h9 : (0 : K) < ofNat K 9 := ofNat_pos (by omega)
  rw [div_eq_div_iff_pos (div_pos hM2 h64) h9]
  rw [OrderedField.mul_comm ((M * M) / ofNat K 36), mul_div_assoc _ _ (ne_of_gt h36),
      mul_div_assoc _ _ (ne_of_gt h64), div_eq_div_iff_pos h36 h64]
  have h1 : ofNat K 9 * (M * M) * ofNat K 64 = ofNat K (9 * 64) * (M * M) := by
    rw [ofNat_mul]; ac_rfl
  have h2 : ofNat K 16 * (M * M) * ofNat K 36 = ofNat K (16 * 36) * (M * M) := by
    rw [ofNat_mul]; ac_rfl
  rw [h1, h2]

/-! ## Section 2: Zero-Gap Parametric SNR Noise-Threshold Theorem -/

/-- `L`-smooth 1D objective function `f` with gradient `g` over `[OrderedField K]`:
    satisfies the standard descent lemma `f y ≤ f x + g x * (y - x) + (L / 2) * (y - x)^2`. -/
structure Smooth1D (K : Type u) [OrderedField K] (L : K) where
  f : K → K
  g : K → K
  smooth : ∀ x y : K, f y ≤ f x + g x * (y - x) + (L / ofNat K 2) * ((y - x) * (y - x))

/-- Concrete non-vacuous inhabitant of `Smooth1D K L`: exact quadratic `f(x) = (L/2) x^2`, `g(x) = L x`! -/
def quadSmooth1D (L : K) : Smooth1D K L where
  f := fun x => (L / ofNat K 2) * (x * x)
  g := fun x => L * x
  smooth := by
    intro x y
    have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
    have h2e : ofNat K 2 = (1 : K) + 1 := by simp [ofNat, OrderedField.zero_add]
    have hEq : (L / ofNat K 2) * (x * x) + (L * x) * (y - x) + (L / ofNat K 2) * ((y - x) * (y - x)) =
               (L / ofNat K 2) * (y * y) := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib, right_distrib]
      have s1 : (L / ofNat K 2) * (x * x) * ofNat K 2 = L * (x * x) := by
        have r : (L / ofNat K 2) * (x * x) * ofNat K 2 = ((L / ofNat K 2) * ofNat K 2) * (x * x) := by ac_rfl
        rw [r, div_mul_cancel _ (ne_of_gt h2)]
      have s2 : (L / ofNat K 2) * ((y - x) * (y - x)) * ofNat K 2 = L * ((y - x) * (y - x)) := by
        have r : (L / ofNat K 2) * ((y - x) * (y - x)) * ofNat K 2 =
                 ((L / ofNat K 2) * ofNat K 2) * ((y - x) * (y - x)) := by ac_rfl
        rw [r, div_mul_cancel _ (ne_of_gt h2)]
      have s3 : (L / ofNat K 2) * (y * y) * ofNat K 2 = L * (y * y) := by
        have r : (L / ofNat K 2) * (y * y) * ofNat K 2 = ((L / ofNat K 2) * ofNat K 2) * (y * y) := by ac_rfl
        rw [r, div_mul_cancel _ (ne_of_gt h2)]
      rw [s1, s2, s3]
      have sm : (L * x) * (y - x) * ofNat K 2 = L * (ofNat K 2 * x * (y - x)) := by ac_rfl
      rw [sm, ← OrderedField.left_distrib, ← OrderedField.left_distrib]
      congr 1
      have h2t : ofNat K 2 * x * (y - x) = (y * x - x * x) + (y * x - x * x) := by
        rw [h2e, right_distrib, OrderedField.one_mul, right_distrib, left_distrib_sub, OrderedField.mul_comm x y]
      have hsq : (y - x) * (y - x) = y * y - y * x - y * x + x * x := by
        rw [left_distrib_sub, right_distrib_sub, right_distrib_sub, OrderedField.mul_comm x y]
        simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]; ac_rfl
      rw [h2t, hsq]
      simp only [OrderedField.sub_eq_add_neg]
      have hc : x * x + (y * x + -(x * x) + (y * x + -(x * x))) + (y * y + -(y * x) + -(y * x) + x * x) =
                y * y + (x * x + -(x * x)) + (x * x + -(x * x)) + (y * x + -(y * x)) + (y * x + -(y * x)) := by ac_rfl
      rw [hc]
      simp only [OrderedField.add_neg_cancel, add_zero]
    rw [hEq]; exact OrderedField.le_refl _

/-- Finite 2-point unbiased stochastic-rounding noise distribution `(e1, e2)` with probabilities `(1 - p, p)`
    satisfying `0 ≤ p ≤ 1`, zero mean `(1 - p) e1 + p e2 = 0`, and variance `sigmaSq = (1 - p) e1^2 + p e2^2`. -/
structure UnbiasedSRNoise (K : Type u) [OrderedField K] where
  p : K
  e1 : K
  e2 : K
  sigmaSq : K
  p_nonneg : 0 ≤ p
  p_le_one : p ≤ 1
  zero_mean : (1 - p) * e1 + p * e2 = 0
  var_eq : (1 - p) * (e1 * e1) + p * (e2 * e2) = sigmaSq

/-- Concrete non-vacuous inhabitant of `UnbiasedSRNoise`: symmetric Rademacher noise `±σ` (`p = 1/2`). -/
def rademacherNoise (σ : K) : UnbiasedSRNoise K where
  p := ofNat K 1 / ofNat K 2
  e1 := -σ
  e2 := σ
  sigmaSq := σ * σ
  p_nonneg := div_nonneg (ofNat_nonneg 1) (ofNat_pos (by omega))
  p_le_one := by
    rw [div_le_iff_pos (ofNat_pos (K := K) (n := 2) (by omega)), OrderedField.one_mul]
    exact ofNat_le_of_le (by omega)
  zero_mean := by
    have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
    have hhalf : (1 : K) - ofNat K 1 / ofNat K 2 = ofNat K 1 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel _ (ne_of_gt h2)]
      have h21 : ofNat K 2 - ofNat K 1 = ofNat K 1 := by
        have h2e : ofNat K 1 + ofNat K 1 = ofNat K 2 := by rw [← ofNat_add]
        rw [← h2e, add_sub_cancel]
      exact h21
    rw [hhalf, mul_neg, neg_add_cancel]
  var_eq := by
    have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
    have hhalf : (1 : K) - ofNat K 1 / ofNat K 2 = ofNat K 1 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel _ (ne_of_gt h2)]
      have h21 : ofNat K 2 - ofNat K 1 = ofNat K 1 := by
        have h2e : ofNat K 1 + ofNat K 1 = ofNat K 2 := by rw [← ofNat_add]
        rw [← h2e, add_sub_cancel]
      exact h21
    rw [hhalf, neg_mul_neg, ← right_distrib, div_add_div_same _ _ (ne_of_gt h2), ← ofNat_add]
    have h22 : ofNat K 2 / ofNat K 2 = 1 := by
      apply mul_right_cancel (ne_of_gt h2); rw [div_mul_cancel _ (ne_of_gt h2), OrderedField.one_mul]
    rw [h22, OrderedField.one_mul]

/-- Expected single-step function decrease `E[f(x) - f(x - η (g(x) + e))]`. -/
def expectedDescent {L : K} (S : Smooth1D K L) (N : UnbiasedSRNoise K) (x η : K) : K :=
  (1 - N.p) * (S.f x - S.f (x - η * (S.g x + N.e1))) +
  N.p * (S.f x - S.f (x - η * (S.g x + N.e2)))

/-- Core algebraic identity: expected single-step quadratic-majorizer descent equals
    `η * g^2 - (L/2) * η^2 * (g^2 + σ^2)`. -/
private theorem expected_majorizer_identity (L g η : K) (N : UnbiasedSRNoise K) :
    (1 - N.p) * (η * g * (g + N.e1) - (L / ofNat K 2) * ((η * (g + N.e1)) * (η * (g + N.e1)))) +
    N.p * (η * g * (g + N.e2) - (L / ofNat K 2) * ((η * (g + N.e2)) * (η * (g + N.e2)))) =
    η * (g * g) - (L / ofNat K 2) * (η * η) * (g * g + N.sigmaSq) := by
  have h1p_sum : (1 - N.p) + N.p = 1 := sub_add_cancel 1 N.p
  have hlin : (1 - N.p) * (η * g * (g + N.e1)) + N.p * (η * g * (g + N.e2)) = η * (g * g) := by
    rw [OrderedField.left_distrib (η * g), OrderedField.left_distrib (η * g),
        OrderedField.left_distrib (1 - N.p), OrderedField.left_distrib N.p]
    have hre : (1 - N.p) * (η * g * g) + (1 - N.p) * (η * g * N.e1) +
               (N.p * (η * g * g) + N.p * (η * g * N.e2)) =
               ((1 - N.p) + N.p) * (η * (g * g)) + η * g * ((1 - N.p) * N.e1 + N.p * N.e2) := by
      rw [right_distrib, OrderedField.left_distrib (η * g)]; ac_rfl
    rw [hre, h1p_sum, OrderedField.one_mul, N.zero_mean, mul_zero, add_zero]
  have hquad : (1 - N.p) * ((η * (g + N.e1)) * (η * (g + N.e1))) +
               N.p * ((η * (g + N.e2)) * (η * (g + N.e2))) = (η * η) * (g * g + N.sigmaSq) := by
    have hsq : ∀ e : K, (η * (g + e)) * (η * (g + e)) =
        (η * η) * (g * g + ofNat K 2 * g * e + e * e) := by
      intro e
      have h2e : ofNat K 2 = (1 : K) + 1 := by simp [ofNat, OrderedField.zero_add]
      have he : (g + e) * (g + e) = g * g + ofNat K 2 * g * e + e * e := by
        rw [OrderedField.left_distrib, right_distrib, right_distrib, OrderedField.mul_comm e g,
            h2e, right_distrib, OrderedField.one_mul, right_distrib]; ac_rfl
      have hr : (η * (g + e)) * (η * (g + e)) = (η * η) * ((g + e) * (g + e)) := by ac_rfl
      rw [hr, he]
    rw [hsq N.e1, hsq N.e2]
    have hre : (1 - N.p) * ((η * η) * (g * g + ofNat K 2 * g * N.e1 + N.e1 * N.e1)) +
               N.p * ((η * η) * (g * g + ofNat K 2 * g * N.e2 + N.e2 * N.e2)) =
               (η * η) * (((1 - N.p) + N.p) * (g * g) +
                          ofNat K 2 * g * ((1 - N.p) * N.e1 + N.p * N.e2) +
                          ((1 - N.p) * (N.e1 * N.e1) + N.p * (N.e2 * N.e2))) := by
      simp only [OrderedField.left_distrib, right_distrib]; ac_rfl
    rw [hre, h1p_sum, OrderedField.one_mul, N.zero_mean, mul_zero, add_zero, N.var_eq]
  rw [left_distrib_sub, left_distrib_sub]
  have hre : ((1 - N.p) * (η * g * (g + N.e1)) - (1 - N.p) * ((L / ofNat K 2) * ((η * (g + N.e1)) * (η * (g + N.e1))))) +
             (N.p * (η * g * (g + N.e2)) - N.p * ((L / ofNat K 2) * ((η * (g + N.e2)) * (η * (g + N.e2))))) =
             ((1 - N.p) * (η * g * (g + N.e1)) + N.p * (η * g * (g + N.e2))) -
             (L / ofNat K 2) * ((1 - N.p) * ((η * (g + N.e1)) * (η * (g + N.e1))) +
                                N.p * ((η * (g + N.e2)) * (η * (g + N.e2)))) := by
    rw [OrderedField.left_distrib (L / ofNat K 2)]
    simp only [OrderedField.sub_eq_add_neg, neg_add]
    have ha : ∀ a b c : K, a * (b * c) = b * (a * c) := fun _ _ _ => by ac_rfl
    rw [ha (1 + -N.p) (L / ofNat K 2), ha N.p (L / ofNat K 2)]; ac_rfl
  rw [hre, hlin, hquad]; congr 1; ac_rfl

/-- **Theorem E2a (Universal Parametric SNR Descent Lower Bound)**:
    For ANY `L`-smooth function `S`, ANY unbiased SR noise `N`, ANY `α > 0`, and `η = α / L`:
    $$\mathbb{E}[f(x) - f(x - \eta(g + e))] \ge \frac{\alpha}{2 L} \left((2 - \alpha) g^2 - \alpha\,\sigma_q^2\right).$$ -/
theorem sr_parametric_descent_lower {L α : K} (hL : 0 < L) (S : Smooth1D K L)
    (N : UnbiasedSRNoise K) (x : K) :
    let η := α / L
    (α / (ofNat K 2 * L)) * ((ofNat K 2 - α) * (S.g x * S.g x) - α * N.sigmaSq) ≤
      expectedDescent S N x η := by
  intro η
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hL0 : L ≠ 0 := ne_of_gt hL
  have hstep : ∀ e : K,
      η * S.g x * (S.g x + e) - (L / ofNat K 2) * ((η * (S.g x + e)) * (η * (S.g x + e))) ≤
      S.f x - S.f (x - η * (S.g x + e)) := by
    intro e
    have hsm := S.smooth x (x - η * (S.g x + e))
    have hdiff : (x - η * (S.g x + e)) - x = -(η * (S.g x + e)) := by
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
      have hc : x + -(η * (S.g x + e)) + -x = -(η * (S.g x + e)) + (x + -x) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero]
    rw [hdiff, neg_mul_neg, mul_neg] at hsm
    apply sub_nonneg.mp
    have hsm' := sub_nonneg.mpr hsm
    have hre : (S.f x - S.f (x - η * (S.g x + e))) -
               (η * S.g x * (S.g x + e) - (L / ofNat K 2) * ((η * (S.g x + e)) * (η * (S.g x + e)))) =
               (S.f x + -(S.g x * (η * (S.g x + e))) +
                L / ofNat K 2 * (η * (S.g x + e) * (η * (S.g x + e)))) - S.f (x - η * (S.g x + e)) := by
      have hm : S.g x * (η * (S.g x + e)) = η * S.g x * (S.g x + e) := by ac_rfl
      rw [hm]
      simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]; ac_rfl
    rw [hre]; exact hsm'
  have h1p : 0 ≤ 1 - N.p := sub_nonneg.mpr N.p_le_one
  have hsum := add_le_add (mul_le_mul_of_nonneg_left (hstep N.e1) h1p)
                          (mul_le_mul_of_nonneg_left (hstep N.e2) N.p_nonneg)
  rw [expected_majorizer_identity] at hsum
  have hfact : η * (S.g x * S.g x) - (L / ofNat K 2) * (η * η) * (S.g x * S.g x + N.sigmaSq) =
               (α / (ofNat K 2 * L)) * ((ofNat K 2 - α) * (S.g x * S.g x) - α * N.sigmaSq) := by
    have h2L : (0 : K) < ofNat K 2 * L := OrderedField.mul_pos h2 hL
    apply mul_right_cancel (ne_of_gt h2L)
    have hR : α / (ofNat K 2 * L) * ((ofNat K 2 - α) * (S.g x * S.g x) - α * N.sigmaSq) * (ofNat K 2 * L) =
              α * ((ofNat K 2 - α) * (S.g x * S.g x) - α * N.sigmaSq) := by
      have r : α / (ofNat K 2 * L) * ((ofNat K 2 - α) * (S.g x * S.g x) - α * N.sigmaSq) * (ofNat K 2 * L) =
               (α / (ofNat K 2 * L) * (ofNat K 2 * L)) * ((ofNat K 2 - α) * (S.g x * S.g x) - α * N.sigmaSq) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h2L)]
    rw [hR, right_distrib_sub]
    have hL1 : η * (S.g x * S.g x) * (ofNat K 2 * L) = α * (ofNat K 2 * (S.g x * S.g x)) := by
      have r : (α / L) * (S.g x * S.g x) * (ofNat K 2 * L) = ((α / L) * L) * (ofNat K 2 * (S.g x * S.g x)) := by ac_rfl
      rw [r, div_mul_cancel _ hL0]
    have hL2 : (L / ofNat K 2) * (η * η) * (S.g x * S.g x + N.sigmaSq) * (ofNat K 2 * L) =
               (α * α) * (S.g x * S.g x + N.sigmaSq) := by
      have r : (L / ofNat K 2) * ((α / L) * (α / L)) * (S.g x * S.g x + N.sigmaSq) * (ofNat K 2 * L) =
               ((L / ofNat K 2) * ofNat K 2) * (((α / L) * L) * (α / L)) * (S.g x * S.g x + N.sigmaSq) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ hL0]
      have r2 : L * (α * (α / L)) = α * ((α / L) * L) := by ac_rfl
      rw [r2, div_mul_cancel _ hL0]
    rw [hL1, hL2, left_distrib_sub, right_distrib_sub, OrderedField.left_distrib (α * α),
        left_distrib_sub]
    simp only [OrderedField.sub_eq_add_neg, neg_add]; ac_rfl
  rw [hfact] at hsum
  exact hsum

/-- **Theorem E2b (Zero-Gap Quadratic Equality Witness)**:
    On the concrete `L`-smooth quadratic `quadSmooth1D L`, expected single-step descent equals
    `(α / (2 L)) * ((2 - α) g^2 - α σ_q^2)` **IDENTICALLY (ZERO GAP!)**.
    In particular, whenever `g^2 < (α / (2 - α)) * σ_q^2`, expected loss STRICTLY INCREASES! -/
theorem sr_parametric_descent_zero_gap_quad {L α : K} (hL : 0 < L)
    (N : UnbiasedSRNoise K) (x : K) :
    expectedDescent (quadSmooth1D L) N x (α / L) =
      (α / (ofNat K 2 * L)) * ((ofNat K 2 - α) * ((L * x) * (L * x)) - α * N.sigmaSq) := by
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hL0 : L ≠ 0 := ne_of_gt hL
  let η := α / L
  let g := L * x
  have hstep_eq : ∀ e : K,
      (quadSmooth1D L).f x - (quadSmooth1D L).f (x - η * (g + e)) =
      η * g * (g + e) - (L / ofNat K 2) * ((η * (g + e)) * (η * (g + e))) := by
    intro e
    unfold quadSmooth1D
    dsimp only
    apply mul_right_cancel (ne_of_gt h2)
    rw [right_distrib_sub ((L / ofNat K 2) * (x * x)), right_distrib_sub (η * g * (g + e))]
    have c1 : (L / ofNat K 2) * (x * x) * ofNat K 2 = L * (x * x) := by
      have r : (L / ofNat K 2) * (x * x) * ofNat K 2 = ((L / ofNat K 2) * ofNat K 2) * (x * x) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h2)]
    have c2 : (L / ofNat K 2) * ((x - η * (g + e)) * (x - η * (g + e))) * ofNat K 2 =
              L * ((x - η * (g + e)) * (x - η * (g + e))) := by
      have r : (L / ofNat K 2) * ((x - η * (g + e)) * (x - η * (g + e))) * ofNat K 2 =
               ((L / ofNat K 2) * ofNat K 2) * ((x - η * (g + e)) * (x - η * (g + e))) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h2)]
    have c3 : (L / ofNat K 2) * ((η * (g + e)) * (η * (g + e))) * ofNat K 2 =
              L * ((η * (g + e)) * (η * (g + e))) := by
      have r : (L / ofNat K 2) * ((η * (g + e)) * (η * (g + e))) * ofNat K 2 =
               ((L / ofNat K 2) * ofNat K 2) * ((η * (g + e)) * (η * (g + e))) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h2)]
    rw [c1, c2, c3]
    let d := η * (g + e)
    change L * (x * x) - L * ((x - d) * (x - d)) = η * g * (g + e) * ofNat K 2 - L * (d * d)
    have h2e : ofNat K 2 = (1 : K) + 1 := by simp [ofNat, OrderedField.zero_add]
    have hsq : ∀ a b : K, (a - b) * (a - b) = a * a - ofNat K 2 * a * b + b * b := by
      intro a b
      rw [left_distrib_sub, right_distrib_sub, right_distrib_sub, OrderedField.mul_comm b a,
          h2e, right_distrib, OrderedField.one_mul, right_distrib]
      simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]; ac_rfl
    rw [hsq x d, OrderedField.left_distrib L, left_distrib_sub L]
    have hmid : η * g * (g + e) * ofNat K 2 = L * (ofNat K 2 * x * d) := by
      show η * (L * x) * (g + e) * ofNat K 2 = L * (ofNat K 2 * x * (η * (g + e))); ac_rfl
    rw [hmid]
    simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]
    have hc : L * (x * x) + (-(L * (x * x)) + L * (ofNat K 2 * x * d) + -(L * (d * d))) =
              L * (ofNat K 2 * x * d) + -(L * (d * d)) + (L * (x * x) + -(L * (x * x))) := by ac_rfl
    rw [hc, OrderedField.add_neg_cancel, add_zero]
  unfold expectedDescent
  change (1 - N.p) * ((quadSmooth1D L).f x - (quadSmooth1D L).f (x - η * (g + N.e1))) +
         N.p * ((quadSmooth1D L).f x - (quadSmooth1D L).f (x - η * (g + N.e2))) = _
  rw [hstep_eq N.e1, hstep_eq N.e2, expected_majorizer_identity]
  have h2L : (0 : K) < ofNat K 2 * L := OrderedField.mul_pos h2 hL
  apply mul_right_cancel (ne_of_gt h2L)
  have hR : α / (ofNat K 2 * L) * ((ofNat K 2 - α) * (g * g) - α * N.sigmaSq) * (ofNat K 2 * L) =
            α * ((ofNat K 2 - α) * (g * g) - α * N.sigmaSq) := by
    have r : α / (ofNat K 2 * L) * ((ofNat K 2 - α) * (g * g) - α * N.sigmaSq) * (ofNat K 2 * L) =
             (α / (ofNat K 2 * L) * (ofNat K 2 * L)) * ((ofNat K 2 - α) * (g * g) - α * N.sigmaSq) := by ac_rfl
    rw [r, div_mul_cancel _ (ne_of_gt h2L)]
  rw [hR, right_distrib_sub]
  have hL1 : η * (g * g) * (ofNat K 2 * L) = α * (ofNat K 2 * (g * g)) := by
    have r : (α / L) * (g * g) * (ofNat K 2 * L) = ((α / L) * L) * (ofNat K 2 * (g * g)) := by ac_rfl
    rw [r, div_mul_cancel _ hL0]
  have hL2 : (L / ofNat K 2) * (η * η) * (g * g + N.sigmaSq) * (ofNat K 2 * L) =
             (α * α) * (g * g + N.sigmaSq) := by
    have r : (L / ofNat K 2) * ((α / L) * (α / L)) * (g * g + N.sigmaSq) * (ofNat K 2 * L) =
             ((L / ofNat K 2) * ofNat K 2) * (((α / L) * L) * (α / L)) * (g * g + N.sigmaSq) := by ac_rfl
    rw [r, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ hL0]
    have r2 : L * (α * (α / L)) = α * ((α / L) * L) := by ac_rfl
    rw [r2, div_mul_cancel _ hL0]
  rw [hL1, hL2, left_distrib_sub, right_distrib_sub, OrderedField.left_distrib (α * α),
      left_distrib_sub]
  simp only [OrderedField.sub_eq_add_neg, neg_add]; ac_rfl

/-- **Corollary E2c (Exact Origin of the `√3` Gradient-to-Noise Threshold at `α = 3/2`)**:
    At `α = 3/2`, the exact squared SNR threshold is `α / (2 - α) = (3/2) / (1/2) = 3`
    (i.e. `|g| > √3 · σ_q`), with exact zero-gap descent `(3/(8L)) * (g^2 - 3 σ_q^2)`! -/
theorem sqrt3_exact_threshold_at_alpha_3_2 {L : K} (hL : 0 < L)
    (N : UnbiasedSRNoise K) (x : K) :
    (ofNat K 3 / ofNat K 2) / (ofNat K 2 - ofNat K 3 / ofNat K 2) = ofNat K 3 ∧
    expectedDescent (quadSmooth1D L) N x ((ofNat K 3 / ofNat K 2) / L) =
      (ofNat K 3 / (ofNat K 8 * L)) * ((L * x) * (L * x) - ofNat K 3 * N.sigmaSq) := by
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hsub : ofNat K 2 - ofNat K 3 / ofNat K 2 = ofNat K 1 / ofNat K 2 := by
    apply mul_right_cancel (ne_of_gt h2)
    rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
    have h4 : ofNat K 1 + ofNat K 3 = ofNat K 4 := by rw [← ofNat_add]
    rw [← h4, add_sub_cancel]
  constructor
  · rw [hsub]
    have h12 : (0 : K) < ofNat K 1 / ofNat K 2 := div_pos (ofNat_pos (Nat.zero_lt_one)) h2
    apply mul_right_cancel (ne_of_gt h12)
    rw [div_mul_cancel _ (ne_of_gt h12), mul_div_assoc _ _ (ne_of_gt h2), ofNat_one, mul_one]
  · rw [sr_parametric_descent_zero_gap_quad hL, hsub]
    have h8L : (0 : K) < ofNat K 8 * L := OrderedField.mul_pos (ofNat_pos (by omega)) hL
    have h2L : (0 : K) < ofNat K 2 * L := OrderedField.mul_pos h2 hL
    apply mul_right_cancel (ne_of_gt h8L)
    have hR : ofNat K 3 / (ofNat K 8 * L) * ((L * x) * (L * x) - ofNat K 3 * N.sigmaSq) * (ofNat K 8 * L) =
              ofNat K 3 * ((L * x) * (L * x) - ofNat K 3 * N.sigmaSq) := by
      have r : ofNat K 3 / (ofNat K 8 * L) * ((L * x) * (L * x) - ofNat K 3 * N.sigmaSq) * (ofNat K 8 * L) =
               (ofNat K 3 / (ofNat K 8 * L) * (ofNat K 8 * L)) * ((L * x) * (L * x) - ofNat K 3 * N.sigmaSq) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h8L)]
    rw [hR]
    have h8e : ofNat K 8 * L = ofNat K 4 * (ofNat K 2 * L) := by
      rw [← OrderedField.mul_assoc, ← ofNat_mul]
    rw [h8e]
    have hL1 : (ofNat K 3 / ofNat K 2) / (ofNat K 2 * L) *
               (ofNat K 1 / ofNat K 2 * ((L * x) * (L * x)) - ofNat K 3 / ofNat K 2 * N.sigmaSq) *
               (ofNat K 4 * (ofNat K 2 * L)) =
               (ofNat K 3 / ofNat K 2) * ofNat K 4 *
               (ofNat K 1 / ofNat K 2 * ((L * x) * (L * x)) - ofNat K 3 / ofNat K 2 * N.sigmaSq) := by
      have r : (ofNat K 3 / ofNat K 2) / (ofNat K 2 * L) *
               (ofNat K 1 / ofNat K 2 * ((L * x) * (L * x)) - ofNat K 3 / ofNat K 2 * N.sigmaSq) *
               (ofNat K 4 * (ofNat K 2 * L)) =
               ((ofNat K 3 / ofNat K 2) / (ofNat K 2 * L) * (ofNat K 2 * L)) * ofNat K 4 *
               (ofNat K 1 / ofNat K 2 * ((L * x) * (L * x)) - ofNat K 3 / ofNat K 2 * N.sigmaSq) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h2L)]
    rw [hL1]
    have h4e : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
    rw [h4e]
    have h32 : (ofNat K 3 / ofNat K 2) * (ofNat K 2 * ofNat K 2) = ofNat K 3 * ofNat K 2 := by
      rw [← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h2)]
    rw [h32, OrderedField.mul_assoc, left_distrib_sub (ofNat K 2)]
    congr 1
    rw [← OrderedField.mul_assoc (ofNat K 2), mul_div_cancel _ (ne_of_gt h2), ofNat_one, OrderedField.one_mul,
        ← OrderedField.mul_assoc (ofNat K 2), mul_div_cancel _ (ne_of_gt h2)]

/-- **Theorem E3a (Optimal Adaptive Step Size under SR Descends for EVERY `g ≠ 0`)**:
    Setting `α* = g^2 / (g^2 + σ_q^2)` (`η* = α* / L`) yields strict expected descent
    `≥ (1 / (2 L)) * g^4 / (g^2 + σ_q^2) > 0` for EVERY nonzero gradient `g ≠ 0` and ANY `σ_q^2 ≥ 0`! -/
theorem sr_optimal_stepsize_strict_descent {L : K} (hL : 0 < L) (S : Smooth1D K L)
    (N : UnbiasedSRNoise K) (x : K) (hg : S.g x ≠ 0) (hsig : 0 ≤ N.sigmaSq) :
    let g2 := S.g x * S.g x
    let denom := g2 + N.sigmaSq
    let ηStar := (g2 / denom) / L
    0 < (g2 * g2) / (ofNat K 2 * L * denom) ∧
    (g2 * g2) / (ofNat K 2 * L * denom) ≤ expectedDescent S N x ηStar := by
  intro g2 denom ηStar
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hg2 : 0 < g2 := sq_pos_of_ne_zero hg
  have hden : 0 < denom := lt_of_lt_of_le hg2 (by
    have := OrderedField.add_le_add_left hsig g2; rwa [add_zero] at this)
  have h2L : 0 < ofNat K 2 * L := OrderedField.mul_pos h2 hL
  refine ⟨div_pos (OrderedField.mul_pos hg2 hg2) (OrderedField.mul_pos h2L hden), ?_⟩
  have hlb := sr_parametric_descent_lower hL S N x (α := g2 / denom)
  have hEq : (g2 / denom / (ofNat K 2 * L)) *
             ((ofNat K 2 - g2 / denom) * g2 - (g2 / denom) * N.sigmaSq) =
             (g2 * g2) / (ofNat K 2 * L * denom) := by
    have hmid : (ofNat K 2 - g2 / denom) * g2 - (g2 / denom) * N.sigmaSq = g2 := by
      apply mul_right_cancel (ne_of_gt hden)
      rw [right_distrib_sub ((ofNat K 2 - g2 / denom) * g2), right_distrib_sub (ofNat K 2),
          right_distrib_sub (ofNat K 2 * g2)]
      have s1 : (g2 / denom) * g2 * denom = g2 * g2 := by
        have r : (g2 / denom) * g2 * denom = ((g2 / denom) * denom) * g2 := by ac_rfl
        rw [r, div_mul_cancel _ (ne_of_gt hden)]
      have s2 : (g2 / denom) * N.sigmaSq * denom = g2 * N.sigmaSq := by
        have r : (g2 / denom) * N.sigmaSq * denom = ((g2 / denom) * denom) * N.sigmaSq := by ac_rfl
        rw [r, div_mul_cancel _ (ne_of_gt hden)]
      rw [s1, s2]
      have h2e : ofNat K 2 = (1 : K) + 1 := by simp [ofNat, OrderedField.zero_add]
      have h2d : ofNat K 2 * g2 * denom = g2 * denom + g2 * denom := by
        rw [h2e, right_distrib, OrderedField.one_mul, right_distrib]
      have hsub2 : g2 * g2 + g2 * N.sigmaSq = g2 * denom := by
        show g2 * g2 + g2 * N.sigmaSq = g2 * (g2 + N.sigmaSq); rw [OrderedField.left_distrib]
      rw [h2d, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
          OrderedField.add_assoc (g2 * denom + g2 * denom), ← neg_add, hsub2]
      have hc : g2 * denom + g2 * denom + -(g2 * denom) = g2 * denom + (g2 * denom + -(g2 * denom)) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero]
    rw [hmid]
    apply mul_right_cancel (ne_of_gt (OrderedField.mul_pos h2L hden))
    rw [div_mul_cancel _ (ne_of_gt (OrderedField.mul_pos h2L hden))]
    have r : (g2 / denom / (ofNat K 2 * L)) * g2 * (ofNat K 2 * L * denom) =
             ((g2 / denom / (ofNat K 2 * L) * (ofNat K 2 * L)) * denom) * g2 := by ac_rfl
    rw [r, div_mul_cancel _ (ne_of_gt h2L), div_mul_cancel _ (ne_of_gt hden)]
  rw [hEq] at hlb
  exact hlb

/-- **Theorem E3b (Deterministic `E2M1` Per-Entry Dead-Zone Zero-Flushing)**:
    For EVERY positive scale `s > 0`, EVERY gradient entry `g` inside the dead zone `|g| ≤ s / 4`,
    and EVERY step size `η ∈ K`, deterministic `E2M1` RNE rounding flushes that coordinate to zero
    (`s * qE2M1 (g / s) = 0`), yielding zero update (`x - η * 0 = x`) on that coordinate regardless
    of `η`. (Dominant entries near the block peak `M ~ 4s..6s` are outside this zone.) -/
theorem deterministic_e2m1_deadzone_stall {s g x η : K} (hs : 0 < s)
    (hdead : kabs g ≤ s / ofNat K 4) :
    s * qE2M1 (g / s) = 0 ∧ x - η * (s * qE2M1 (g / s)) = x := by
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have hgs_abs : kabs (g / s) ≤ ofNat K 1 / ofNat K 4 := by
    rw [kabs_div g s (ne_of_gt hs), kabs_of_nonneg (le_of_lt hs),
        div_le_div_iff_pos hs h4, ofNat_one, OrderedField.one_mul]
    exact (le_div_iff_pos h4).mp hdead
  have hq0 : qE2M1 (g / s) = 0 := by
    unfold qE2M1
    split
    · rename_i hge
      rw [kabs_of_nonneg hge] at hgs_abs
      unfold qE2M1Pos; simp only [hgs_abs, ↓reduceIte]
    · rename_i hlt
      have hle : g / s ≤ 0 := le_of_lt (lt_of_not_le hlt)
      rw [kabs_of_nonpos hle] at hgs_abs
      unfold qE2M1Pos; simp only [hgs_abs, ↓reduceIte, neg_zero]
  refine ⟨by rw [hq0, mul_zero], ?_⟩
  rw [hq0, mul_zero, mul_zero, sub_zero]

/-! ## Section 3: Direct Bridge from Exact `E2M1` SR Bracket Variances to 1D SNR Descent -/

/-- Exact 2-point unbiased stochastic-rounding noise for a scaled bracket `[s*a, s*b]`
    containing `g` (`a ≤ g/s ≤ b`, `s > 0`). -/
def srBracketNoise (a b g s : K) (hs : 0 < s) (hab : a < b)
    (hga : a ≤ g / s) (hgb : g / s ≤ b) : UnbiasedSRNoise K where
  p := srProb a b (g / s)
  e1 := s * a - g
  e2 := s * b - g
  sigmaSq := ((g / s) - a) * (b - (g / s)) * (s * s)
  p_nonneg := (srProb_bounds hab hga hgb).1
  p_le_one := (srProb_bounds hab hga hgb).2
  zero_mean := by
    have h1p : (1 - srProb a b (g / s)) + srProb a b (g / s) = 1 := sub_add_cancel 1 _
    have hre : (1 - srProb a b (g / s)) * (s * a - g) + srProb a b (g / s) * (s * b - g) =
               s * ((1 - srProb a b (g / s)) * a + srProb a b (g / s) * b) -
               ((1 - srProb a b (g / s)) + srProb a b (g / s)) * g := by
      rw [left_distrib_sub, left_distrib_sub, OrderedField.left_distrib s, right_distrib]
      simp only [OrderedField.sub_eq_add_neg, neg_add]; ac_rfl
    rw [hre, sr_unbiased_exact hab, h1p, OrderedField.one_mul,
        OrderedField.mul_comm s (g / s), div_mul_cancel _ (ne_of_gt hs), sub_self]
  var_eq := by
    have hs0 : s ≠ 0 := ne_of_gt hs
    have hgs : s * (g / s) = g := by rw [OrderedField.mul_comm, div_mul_cancel _ hs0]
    have he1 : s * a - g = s * (a - g / s) := by rw [left_distrib_sub, hgs]
    have he2 : s * b - g = s * (b - g / s) := by rw [left_distrib_sub, hgs]
    rw [he1, he2]
    have hre : (1 - srProb a b (g / s)) * (s * (a - g / s) * (s * (a - g / s))) +
               srProb a b (g / s) * (s * (b - g / s) * (s * (b - g / s))) =
               ((1 - srProb a b (g / s)) * ((a - g / s) * (a - g / s)) +
                srProb a b (g / s) * ((b - g / s) * (b - g / s))) * (s * s) := by
      rw [right_distrib]; congr 1 <;> ac_rfl
    rw [hre, (sr_variance_exact_and_bound hab (x := g / s)).1]

/-- Exact 7-bracket `E2M1` stochastic-rounding noise for any non-negative gradient `0 ≤ g ≤ 6s` (`s > 0`),
    directly tying `UnbiasedSRNoise` to the actual `E2M1` quantization codebook. -/
noncomputable def e2m1SrNoisePos (s g : K) (hs : 0 < s) (hg0 : 0 ≤ g) (hg6 : g / s ≤ ofNat K 6) :
    UnbiasedSRNoise K :=
  let t := g / s
  have ht0 : 0 ≤ t := div_nonneg hg0 hs
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  if h1 : t ≤ ofNat K 1 / ofNat K 2 then
    srBracketNoise 0 (ofNat K 1 / ofNat K 2) g s hs (div_pos (ofNat_pos (by omega)) h2) ht0 h1
  else if h2b : t ≤ ofNat K 1 then
    srBracketNoise (ofNat K 1 / ofNat K 2) (ofNat K 1) g s hs
      (by rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
      (le_of_lt (lt_of_not_le h1)) h2b
  else if h3 : t ≤ ofNat K 3 / ofNat K 2 then
    srBracketNoise (ofNat K 1) (ofNat K 3 / ofNat K 2) g s hs
      (by rw [lt_div_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
      (le_of_lt (lt_of_not_le h2b)) h3
  else if h4 : t ≤ ofNat K 2 then
    srBracketNoise (ofNat K 3 / ofNat K 2) (ofNat K 2) g s hs
      (by rw [div_lt_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
      (le_of_lt (lt_of_not_le h3)) h4
  else if h5 : t ≤ ofNat K 3 then
    srBracketNoise (ofNat K 2) (ofNat K 3) g s hs (ofNat_lt_of_lt (by omega))
      (le_of_lt (lt_of_not_le h4)) h5
  else if h6 : t ≤ ofNat K 4 then
    srBracketNoise (ofNat K 3) (ofNat K 4) g s hs (ofNat_lt_of_lt (by omega))
      (le_of_lt (lt_of_not_le h5)) h6
  else
    srBracketNoise (ofNat K 4) (ofNat K 6) g s hs (ofNat_lt_of_lt (by omega))
      (le_of_lt (lt_of_not_le h6)) hg6

/-- **Theorem E4a (Exact Variance Equivalence of `e2m1SrNoisePos` and `e2m1SrVarPos`)**:
    The variance field `sigmaSq` of the actual 7-bracket `E2M1` SR distribution equals
    `e2m1SrVarPos s (g / s)` identically! -/
theorem e2m1SrNoisePos_sigmaSq_eq (s g : K) (hs : 0 < s) (hg0 : 0 ≤ g) (hg6 : g / s ≤ ofNat K 6) :
    (e2m1SrNoisePos s g hs hg0 hg6).sigmaSq = e2m1SrVarPos s (g / s) := by
  unfold e2m1SrNoisePos e2m1SrVarPos
  dsimp only
  split
  · simp [srBracketNoise, sub_zero]
  · split
    · rfl
    · split
      · rfl
      · split
        · rfl
        · split
          · rfl
          · split <;> rfl

/-- Helper: algebraic rewrite of `sr_parametric_descent_lower` at `α = 3/2`. -/
private theorem alpha_3_2_descent_bound {L : K} (hL : 0 < L) (S : Smooth1D K L)
    (N : UnbiasedSRNoise K) (x : K) :
    (ofNat K 3 / (ofNat K 8 * L)) * ((S.g x * S.g x) - ofNat K 3 * N.sigmaSq) ≤
      expectedDescent S N x ((ofNat K 3 / ofNat K 2) / L) := by
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h8 : (0 : K) < ofNat K 8 := ofNat_pos (by omega)
  have h2L : (0 : K) < ofNat K 2 * L := OrderedField.mul_pos h2 hL
  have h8L : (0 : K) < ofNat K 8 * L := OrderedField.mul_pos h8 hL
  have hsub : ofNat K 2 - ofNat K 3 / ofNat K 2 = ofNat K 1 / ofNat K 2 := by
    apply mul_right_cancel (ne_of_gt h2)
    rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2), div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
    have h4 : ofNat K 1 + ofNat K 3 = ofNat K 4 := by rw [← ofNat_add]
    rw [← h4, add_sub_cancel]
  have hlb := sr_parametric_descent_lower hL S N x (α := ofNat K 3 / ofNat K 2)
  dsimp only at hlb
  have hEq : (ofNat K 3 / ofNat K 2 / (ofNat K 2 * L)) *
             ((ofNat K 2 - ofNat K 3 / ofNat K 2) * (S.g x * S.g x) -
              (ofNat K 3 / ofNat K 2) * N.sigmaSq) =
             (ofNat K 3 / (ofNat K 8 * L)) * ((S.g x * S.g x) - ofNat K 3 * N.sigmaSq) := by
    rw [hsub]
    apply mul_right_cancel (ne_of_gt h8L)
    have hR : ofNat K 3 / (ofNat K 8 * L) * ((S.g x * S.g x) - ofNat K 3 * N.sigmaSq) * (ofNat K 8 * L) =
              ofNat K 3 * ((S.g x * S.g x) - ofNat K 3 * N.sigmaSq) := by
      have r : ofNat K 3 / (ofNat K 8 * L) * ((S.g x * S.g x) - ofNat K 3 * N.sigmaSq) * (ofNat K 8 * L) =
               (ofNat K 3 / (ofNat K 8 * L) * (ofNat K 8 * L)) * ((S.g x * S.g x) - ofNat K 3 * N.sigmaSq) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h8L)]
    rw [hR]
    have h8e : ofNat K 8 * L = ofNat K 4 * (ofNat K 2 * L) := by
      rw [← OrderedField.mul_assoc, ← ofNat_mul]
    rw [h8e]
    have hL1 : (ofNat K 3 / ofNat K 2) / (ofNat K 2 * L) *
               (ofNat K 1 / ofNat K 2 * (S.g x * S.g x) - ofNat K 3 / ofNat K 2 * N.sigmaSq) *
               (ofNat K 4 * (ofNat K 2 * L)) =
               (ofNat K 3 / ofNat K 2) * ofNat K 4 *
               (ofNat K 1 / ofNat K 2 * (S.g x * S.g x) - ofNat K 3 / ofNat K 2 * N.sigmaSq) := by
      have r : (ofNat K 3 / ofNat K 2) / (ofNat K 2 * L) *
               (ofNat K 1 / ofNat K 2 * (S.g x * S.g x) - ofNat K 3 / ofNat K 2 * N.sigmaSq) *
               (ofNat K 4 * (ofNat K 2 * L)) =
               ((ofNat K 3 / ofNat K 2) / (ofNat K 2 * L) * (ofNat K 2 * L)) * ofNat K 4 *
               (ofNat K 1 / ofNat K 2 * (S.g x * S.g x) - ofNat K 3 / ofNat K 2 * N.sigmaSq) := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h2L)]
    rw [hL1]
    have h4e : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
    rw [h4e]
    have h32 : (ofNat K 3 / ofNat K 2) * (ofNat K 2 * ofNat K 2) = ofNat K 3 * ofNat K 2 := by
      rw [← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h2)]
    rw [h32, OrderedField.mul_assoc, left_distrib_sub (ofNat K 2)]
    congr 1
    rw [← OrderedField.mul_assoc (ofNat K 2), mul_div_cancel _ (ne_of_gt h2), ofNat_one, OrderedField.one_mul,
        ← OrderedField.mul_assoc (ofNat K 2), mul_div_cancel _ (ne_of_gt h2)]
  rwa [hEq] at hlb

/-- **Theorem E4b (Direct `E2M1` Max-4 SR Variance → 1D `α = 3/2` Descent Bridge)**:
    Connecting `e2m1_sr_variance_exact_max4_max6` directly to `sr_parametric_descent_lower` at
    `α = 3/2`: for any `L`-smooth 1D function `S` and block peak `M > 0` with `0 ≤ S.g x ≤ M`,
    applying actual 7-bracket `E2M1` SR at `s = M / 4` satisfies
    $$\mathbb{E}[\Delta f(x; \tfrac{3}{2L})] \ge \frac{3}{8L}\left(g(x)^2 - \frac{3}{64} M^2\right),$$
    hence `64 * g(x)^2 > 3 * M^2` (`|g(x)| > (√3 / 8) M`) guarantees strict 1D expected descent! -/
theorem sr_e2m1_max4_alpha_3_2_descent {L M : K} (hL : 0 < L) (hM : 0 < M)
    (S : Smooth1D K L) (x : K) (hg0 : 0 ≤ S.g x) (hgM : S.g x ≤ M) :
    have hs : (0 : K) < M / ofNat K 4 := div_pos hM (ofNat_pos (by omega))
    have hg6 : S.g x / (M / ofNat K 4) ≤ ofNat K 6 := by
      rw [div_le_iff_pos hs]
      have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
      have hM64 : M ≤ ofNat K 6 * (M / ofNat K 4) := by
        rw [mul_div_assoc _ _ (ne_of_gt h4), le_div_iff_pos h4, OrderedField.mul_comm (ofNat K 6)]
        exact mul_le_mul_of_nonneg_left (ofNat_le_of_le (by omega)) (le_of_lt hM)
      exact OrderedField.le_trans hgM hM64
    let N := e2m1SrNoisePos (M / ofNat K 4) (S.g x) hs hg0 hg6
    (ofNat K 3 / (ofNat K 8 * L)) * (S.g x * S.g x - ofNat K 3 * ((M * M) / ofNat K 64)) ≤
      expectedDescent S N x ((ofNat K 3 / ofNat K 2) / L) := by
  intro hs hg6 N
  have hvar : N.sigmaSq ≤ (M * M) / ofNat K 64 := by
    change (e2m1SrNoisePos (M / ofNat K 4) (S.g x) hs hg0 hg6).sigmaSq ≤ _
    rw [e2m1SrNoisePos_sigmaSq_eq]
    exact (e2m1_sr_variance_exact_max4_max6 hM).1 (S.g x) hg0 hgM
  have h3 : (0 : K) < ofNat K 3 := ofNat_pos (by omega)
  have h8L : (0 : K) < ofNat K 8 * L := OrderedField.mul_pos (ofNat_pos (by omega)) hL
  have h3_var : ofNat K 3 * N.sigmaSq ≤ ofNat K 3 * ((M * M) / ofNat K 64) :=
    mul_le_mul_of_nonneg_left hvar (le_of_lt h3)
  have hdiff : S.g x * S.g x - ofNat K 3 * ((M * M) / ofNat K 64) ≤
               S.g x * S.g x - ofNat K 3 * N.sigmaSq := by
    rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
    exact OrderedField.add_le_add_left (neg_le_neg h3_var) (S.g x * S.g x)
  have hmul := mul_le_mul_of_nonneg_left hdiff (le_of_lt (div_pos h3 h8L))
  exact OrderedField.le_trans hmul (alpha_3_2_descent_bound hL S N x)

/-- **Theorem E4c (Direct `E2M1` Max-6 SR Variance → 1D `α = 3/2` Descent Bridge)**:
    For any `L`-smooth 1D function `S` and block peak `M > 0` with `0 ≤ S.g x ≤ M`, applying
    actual 7-bracket `E2M1` SR at `s = M / 6` satisfies
    $$\mathbb{E}[\Delta f(x; \tfrac{3}{2L})] \ge \frac{3}{8L}\left(g(x)^2 - \frac{3}{36} M^2\right),$$
    hence `12 * g(x)^2 > M^2` (`|g(x)| > (√3 / 6) M`) guarantees strict 1D expected descent! -/
theorem sr_e2m1_max6_alpha_3_2_descent {L M : K} (hL : 0 < L) (hM : 0 < M)
    (S : Smooth1D K L) (x : K) (hg0 : 0 ≤ S.g x) (hgM : S.g x ≤ M) :
    have hs : (0 : K) < M / ofNat K 6 := div_pos hM (ofNat_pos (by omega))
    have hg6 : S.g x / (M / ofNat K 6) ≤ ofNat K 6 := by
      have h6 : (0 : K) < ofNat K 6 := ofNat_pos (by omega)
      rw [div_le_iff_pos hs, OrderedField.mul_comm (ofNat K 6), div_mul_cancel _ (ne_of_gt h6)]
      exact hgM
    let N := e2m1SrNoisePos (M / ofNat K 6) (S.g x) hs hg0 hg6
    (ofNat K 3 / (ofNat K 8 * L)) * (S.g x * S.g x - ofNat K 3 * ((M * M) / ofNat K 36)) ≤
      expectedDescent S N x ((ofNat K 3 / ofNat K 2) / L) := by
  intro hs hg6 N
  have hvar : N.sigmaSq ≤ (M * M) / ofNat K 36 := by
    change (e2m1SrNoisePos (M / ofNat K 6) (S.g x) hs hg0 hg6).sigmaSq ≤ _
    rw [e2m1SrNoisePos_sigmaSq_eq]
    exact (e2m1_sr_variance_exact_max4_max6 hM).2.2.1 (S.g x) hg0 hgM
  have h3 : (0 : K) < ofNat K 3 := ofNat_pos (by omega)
  have h8L : (0 : K) < ofNat K 8 * L := OrderedField.mul_pos (ofNat_pos (by omega)) hL
  have h3_var : ofNat K 3 * N.sigmaSq ≤ ofNat K 3 * ((M * M) / ofNat K 36) :=
    mul_le_mul_of_nonneg_left hvar (le_of_lt h3)
  have hdiff : S.g x * S.g x - ofNat K 3 * ((M * M) / ofNat K 36) ≤
               S.g x * S.g x - ofNat K 3 * N.sigmaSq := by
    rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
    exact OrderedField.add_le_add_left (neg_le_neg h3_var) (S.g x * S.g x)
  have hmul := mul_le_mul_of_nonneg_left hdiff (le_of_lt (div_pos h3 h8L))
  exact OrderedField.le_trans hmul (alpha_3_2_descent_bound hL S N x)

end StochasticRounding

end Fp4Cert
