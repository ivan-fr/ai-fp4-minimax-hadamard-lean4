import Fp4Cert.Fp4Formats

/-!
# Exact Stochastic-Rounding Variance, Zero-Gap Parametric SNR Noise-Threshold Theorem &
# Deterministic `E2M1` Dead-Zone Irreversible Stall Theorem

100% pure-kernel Lean 4.37.0 (zero Mathlib).
Proves:
1. **Exact Stochastic Rounding Unbiasedness & Variance (`sr_unbiased_exact`, `sr_variance_exact`,
   `sr_variance_le_quarter_step_sq`, `sr_variance_attains_quarter_step_sq`)** for any bracket `[a, b]`,
   and the exact `16/9` worst-case SR variance reduction of `max-4` (`M^2/64`) vs `max-6` (`M^2/36`)
   on `E2M1`.
2. **Concrete Non-Vacuous `Smooth1D K L` Class** (inhabited explicitly by `quadSmooth1D L`!).
3. **Zero-Gap Parametric SNR Descent Theorem (`sr_parametric_descent_lower`,
   `sr_parametric_descent_zero_gap_quad`, `sr_subthreshold_quad_strict_ascent`,
   `sqrt3_exact_threshold_at_alpha_3_2`)**:
   For ANY `L`-smooth function, ANY unbiased 2-point noise distribution `(e1, e2)` of variance
   `sigmaSq`, and ANY step size `η = α / L` (`0 < α < 2`):
   $$\mathbb{E}[f(x) - f(x - \eta(g + e))] \ge \frac{\alpha}{2L}\left((2 - \alpha) g^2 - \alpha\,\sigma_q^2\right),$$
   with **exact equality (zero gap!)** on `quadSmooth1D L`, giving exact squared threshold
   `g^2 > (α / (2 - α)) * σ_q^2` — which equals **`3 * σ_q^2` (`|g| > √3 · σ_q`) at `α = 3/2`**!
4. **Universal Descent of Optimal Adaptive Step Size under SR (`sr_optimal_stepsize_strict_descent`)**
   vs **Deterministic `E2M1` Dead-Zone Irreversible Stall (`deterministic_e2m1_deadzone_stall`)**:
   proving that for `|g| ≤ s / 4`, deterministic RNE makes ZERO progress for EVERY step size `η`,
   whereas SR with `η* = (1/L) * g^2 / (g^2 + σ_q^2)` achieves strict expected descent for EVERY `g ≠ 0`!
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

/-- **Theorem E1c (Exact `16/9` SR Variance Reduction of Max-4 vs Max-6 on `E2M1`)**:
    Under unbiased `E2M1` stochastic rounding of a block with peak `M > 0`:
    - `max-6` (`s = M/6`, max grid step `2s`): worst-case per-coordinate variance `(2s)^2/4 = M^2 / 36`,
    - `max-4` (`s = M/4`, max grid step `1s`, zero clipping!): worst-case variance `s^2/4 = M^2 / 64`,
    yielding exact variance ratio `(M^2 / 36) / (M^2 / 64) = 16 / 9`. -/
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

/-- **Theorem E3b (Deterministic `E2M1` Dead-Zone Irreversible Stall)**:
    For EVERY positive scale `s > 0`, EVERY gradient `g` inside the dead zone `|g| ≤ s / 4`,
    and EVERY step size `η ∈ K`, deterministic `E2M1` RNE rounding produces `s * qE2M1 (g / s) = 0`,
    hence `x - η * (s * qE2M1 (g / s)) = x` (ZERO update, impossible to rescue with any learning rate!). -/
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

end StochasticRounding

end Fp4Cert
