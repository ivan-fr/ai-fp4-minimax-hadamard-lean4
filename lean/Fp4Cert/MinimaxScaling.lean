import Fp4Cert.Fp4Formats

/-!
# Exact Continuous & Discrete Hardware Minimax Scaling Theorems (`NVFP4` vs `MXFP4`)

100% pure-kernel Lean 4.37.0 (zero Mathlib).
Proves three zero-gap global minimax theorems over EVERY `[OrderedField K]` (in particular `ℝ` and `ℚ`):

1. **Continuous `E2M1` Global Minimax (`continuous_e2m1_minimax_exact`)**:
   `inf_{L > 0} phiE2M1 L = 1 / 9`, attained **uniquely** at `L = 9/4` and `L = 9/2`.
2. **OCP `MXFP4` (`UE8M0`) Global Hardware Minimax (`ue8m0_hardware_minimax_exact`)**:
   - Upper bound: any power-of-2 scale placing `M / s ∈ [5/2, 5]` guarantees `phiE2M1 (M / s) ≤ 1/5`.
   - Matching universal hardware lower bound: at peak `M* = 5`, EVERY ONE of the 255 finite `UE8M0`
     scales `c ∈ 0..254` satisfies `1/5 ≤ phiE2M1 (5 / ue8m0Scale c)` (attaining `1/5` at `c ∈ {127, 128, 129}`).
   - Strictly improves upon OCP MX v1.0 (`emax_elem = 2`, `[4, 8)`, whose supremum is `1/4`).
3. **NVIDIA Blackwell `NVFP4` (`E4M3FN`) Global Hardware Minimax (`e4m3fn_hardware_minimax_exact`)**:
   - Upper bound: placing `M / s ∈ [73/18, 73/16]` (always achievable in normal `E4M3FN` because
     `(73/16)/(73/18) = 9/8 ≥ s(c+1)/s(c)`) guarantees `phiE2M1 (M / s) ≤ 9/73`.
   - Matching universal hardware lower bound: at peak `M* = 73/16`, EVERY ONE of the 126 positive finite
     `E4M3FN` scales `c ∈ 1..126` satisfies `9/73 ≤ phiE2M1 ((73/16) / e4m3fnScale c)` (attaining
     `9/73` at `c ∈ {56, 57, 64, 65}`, i.e. `s ∈ {1, 9/8, 2, 9/4}`), proving ZERO gap even against
     an omniscient 126-scale oracle!
4. **Strict Worst-Case Hierarchy & Exact MSE Ratios**:
   `1/9 < 9/73 < 1/8 < 9/68 < 9/64 < 1/6 < 3/16 < 1/5 < 1/4`,
   with exact squared-error improvement factors `5329/1296` (4.11× vs OCP MXFP4 v1.0),
   `5329/2025` (2.63× vs minimax MXFP4), `5329/2601` (2.05× vs NVFP4 RNE-6),
   and `5329/4624` (1.15× vs Four-Over-Six RNE-4).
-/

namespace Fp4Cert
open Classical

section ContinuousMinimax
variable {K : Type u} [OrderedField K]

private theorem qr_lt' {p1 q1 p2 q2 : Nat} (hq1 : 0 < q1) (hq2 : 0 < q2)
    (h : p1 * q2 < p2 * q1) : ofNat K p1 / ofNat K q1 < ofNat K p2 / ofNat K q2 := by
  have h1 : (0 : K) < ofNat K q1 := ofNat_pos hq1
  have h2 : (0 : K) < ofNat K q2 := ofNat_pos hq2
  rw [div_lt_iff_pos h1, OrderedField.mul_comm (ofNat K p2 / ofNat K q2),
      mul_div_assoc _ _ (ne_of_gt h2), lt_div_iff_pos h2, OrderedField.mul_comm (ofNat K q1)]
  rw [← ofNat_mul, ← ofNat_mul]
  exact ofNat_lt_of_lt h

private theorem qr_le' {p1 q1 p2 q2 : Nat} (hq1 : 0 < q1) (hq2 : 0 < q2)
    (h : p1 * q2 ≤ p2 * q1) : ofNat K p1 / ofNat K q1 ≤ ofNat K p2 / ofNat K q2 := by
  have h1 : (0 : K) < ofNat K q1 := ofNat_pos hq1
  have h2 : (0 : K) < ofNat K q2 := ofNat_pos hq2
  rw [div_le_iff_pos h1, OrderedField.mul_comm (ofNat K p2 / ofNat K q2),
      mul_div_assoc _ _ (ne_of_gt h2), le_div_iff_pos h2, OrderedField.mul_comm (ofNat K q1)]
  rw [← ofNat_mul, ← ofNat_mul]
  exact ofNat_le_of_le h

private theorem ofNat_eq_div' (n d m : Nat) (hd : 0 < d) (hm : m = n * d) :
    ofNat K n = ofNat K m / ofNat K d := by
  apply mul_right_cancel (ofNat_ne_zero hd)
  rw [div_mul_cancel _ (ofNat_ne_zero hd), hm, ofNat_mul]

private theorem qr_lt_ofNat' (p q n : Nat) (hq : 0 < q) (h : p < n * q) :
    ofNat K p / ofNat K q < ofNat K n := by
  rw [div_lt_iff_pos (ofNat_pos hq), ← ofNat_mul]; exact ofNat_lt_of_lt h

private theorem qr_le_ofNat' (p q n : Nat) (hq : 0 < q) (h : p ≤ n * q) :
    ofNat K p / ofNat K q ≤ ofNat K n := by
  rw [div_le_iff_pos (ofNat_pos hq), ← ofNat_mul]; exact ofNat_le_of_le h

private theorem ofNat_le_qr' (n p q : Nat) (hq : 0 < q) (h : n * q ≤ p) :
    ofNat K n ≤ ofNat K p / ofNat K q := by
  rw [le_div_iff_pos (ofNat_pos hq), ← ofNat_mul]; exact ofNat_le_of_le h

/-- **Theorem 1a (Continuous `E2M1` Universal Lower Bound)**:
    For EVERY positive scaling ceiling `L > 0` in ANY ordered field `K`,
    `1 / 9 ≤ phiE2M1 L`. -/
theorem continuous_e2m1_minimax_lower {L : K} (hL : 0 < L) :
    ofNat K 1 / ofNat K 9 ≤ phiE2M1 L := by
  have h9 : (0 : K) < ofNat K 9 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  unfold phiE2M1 maxDistE2M1
  rw [div_le_div_iff_pos h9 hL]
  have h1L : ofNat K 1 * L = L := by rw [ofNat_one, OrderedField.one_mul]
  rw [h1L]
  split
  · -- L ≤ 1/4: L ≤ L * 9
    have h19 : (1 : K) ≤ ofNat K 9 := by
      have : ofNat K 1 ≤ ofNat K 9 := ofNat_le_of_le (by omega)
      simpa [ofNat, OrderedField.zero_add] using this
    have := mul_le_mul_of_nonneg_left h19 (le_of_lt hL)
    rwa [mul_one] at this
  · rename_i h1
    split
    · -- L ≤ 9/4: L ≤ (1/4) * 9 = 9/4
      rename_i h2le
      have heq : (ofNat K 1 / ofNat K 4) * ofNat K 9 = ofNat K 9 / ofNat K 4 := by
        rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h4), ofNat_one, mul_one]
      rw [heq]; exact h2le
    · rename_i h2gt
      split
      · -- 9/4 < L ≤ 5/2: L ≤ (L - 2) * 9 ↔ 18 ≤ 8 * L (true since 9/4 < L ⇒ 18 < 8 * L!)
        rename_i h3le
        have hgt : ofNat K 9 / ofNat K 4 < L := lt_of_not_le h2gt
        have h9_4L : ofNat K 9 ≤ ofNat K 4 * L := by
          have := (div_le_iff_pos h4).mp (le_of_lt hgt)
          rwa [OrderedField.mul_comm L (ofNat K 4)] at this
        have h18_8L : ofNat K 18 ≤ ofNat K 8 * L := by
          have h2m := mul_le_mul_of_nonneg_left h9_4L (le_of_lt h2)
          rw [← ofNat_mul, ← OrderedField.mul_assoc, ← ofNat_mul] at h2m
          exact h2m
        rw [right_distrib_sub, ← ofNat_mul]
        apply sub_nonneg.mp
        have hre : L * ofNat K 9 - ofNat K 18 - L = ofNat K 8 * L - ofNat K 18 := by
          have h9e : ofNat K 9 = ofNat K 8 + ofNat K 1 := by rw [← ofNat_add]
          rw [h9e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 8)]
          rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
          have hc : ofNat K 8 * L + L + -(ofNat K 18) + -L = ofNat K 8 * L + -(ofNat K 18) + (L + -L) := by ac_rfl
          rw [hc, OrderedField.add_neg_cancel, add_zero]
        rw [hre]; exact sub_nonneg.mpr h18_8L
      · rename_i h3gt
        split
        · -- L ≤ 9/2: L ≤ (1/2) * 9 = 9/2
          rename_i h4le
          have heq : (ofNat K 1 / ofNat K 2) * ofNat K 9 = ofNat K 9 / ofNat K 2 := by
            rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h2), ofNat_one, mul_one]
          rw [heq]; exact h4le
        · rename_i h4gt
          split
          · -- 9/2 < L ≤ 5: L ≤ (L - 4) * 9 ↔ 36 ≤ 8 * L (true since 9/2 < L ⇒ 9 < 2*L ⇒ 36 < 8*L!)
            rename_i h5le
            have hgt : ofNat K 9 / ofNat K 2 < L := lt_of_not_le h4gt
            have h9_2L : ofNat K 9 ≤ ofNat K 2 * L := by
              have := (div_le_iff_pos h2).mp (le_of_lt hgt)
              rwa [OrderedField.mul_comm L (ofNat K 2)] at this
            have h36_8L : ofNat K 36 ≤ ofNat K 8 * L := by
              have h4m := mul_le_mul_of_nonneg_left h9_2L (le_of_lt h4)
              rw [← ofNat_mul, ← OrderedField.mul_assoc, ← ofNat_mul] at h4m
              exact h4m
            rw [right_distrib_sub, ← ofNat_mul]
            apply sub_nonneg.mp
            have hre : L * ofNat K 9 - ofNat K 36 - L = ofNat K 8 * L - ofNat K 36 := by
              have h9e : ofNat K 9 = ofNat K 8 + ofNat K 1 := by rw [← ofNat_add]
              rw [h9e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 8)]
              rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
              have hc : ofNat K 8 * L + L + -(ofNat K 36) + -L = ofNat K 8 * L + -(ofNat K 36) + (L + -L) := by ac_rfl
              rw [hc, OrderedField.add_neg_cancel, add_zero]
            rw [hre]; exact sub_nonneg.mpr h36_8L
          · rename_i h5gt
            split
            · -- L ≤ 7: L ≤ 1 * 9 = 9
              rename_i h6le
              rw [ofNat_one, OrderedField.one_mul]
              exact OrderedField.le_trans h6le (ofNat_le_of_le (by omega))
            · -- 7 < L: L ≤ (L - 6) * 9 ↔ 54 ≤ 8 * L (true since 7 < L ⇒ 56 < 8 * L!)
              rename_i h6gt
              have h7L : ofNat K 7 ≤ L := le_of_lt (lt_of_not_le h6gt)
              have h54_8L : ofNat K 54 ≤ ofNat K 8 * L := by
                have h56 : ofNat K 56 ≤ ofNat K 8 * L := by
                  have := mul_le_mul_of_nonneg_left h7L (le_of_lt (ofNat_pos (K := K) (n := 8) (by omega)))
                  rwa [← ofNat_mul] at this
                exact OrderedField.le_trans (ofNat_le_of_le (by omega)) h56
              rw [right_distrib_sub, ← ofNat_mul]
              apply sub_nonneg.mp
              have hre : L * ofNat K 9 - ofNat K 54 - L = ofNat K 8 * L - ofNat K 54 := by
                have h9e : ofNat K 9 = ofNat K 8 + ofNat K 1 := by rw [← ofNat_add]
                rw [h9e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 8)]
                rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
                have hc : ofNat K 8 * L + L + -(ofNat K 54) + -L = ofNat K 8 * L + -(ofNat K 54) + (L + -L) := by ac_rfl
                rw [hc, OrderedField.add_neg_cancel, add_zero]
              rw [hre]; exact sub_nonneg.mpr h54_8L

/-- **Theorem 1b (Continuous `E2M1` Exact Attainment at BOTH Optima `L = 9/4` and `L = 9/2`)**. -/
theorem continuous_e2m1_minimax_attain :
    phiE2M1 (ofNat K 9 / ofNat K 4) = ofNat K 1 / ofNat K 9 ∧
    phiE2M1 (ofNat K 9 / ofNat K 2) = ofNat K 1 / ofNat K 9 := by
  have h9 : (0 : K) < ofNat K 9 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h94_pos : (0 : K) < ofNat K 9 / ofNat K 4 := div_pos h9 h4
  have h92_pos : (0 : K) < ofNat K 9 / ofNat K 2 := div_pos h9 h2
  constructor
  · unfold phiE2M1 maxDistE2M1
    have n1 : ¬ (ofNat K 9 / ofNat K 4 ≤ ofNat K 1 / ofNat K 4) :=
      not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    simp only [n1, OrderedField.le_refl, ↓reduceIte]
    rw [div_eq_div_iff_pos h94_pos h9, ofNat_one, OrderedField.one_mul, OrderedField.mul_comm,
        mul_div_assoc _ _ (ne_of_gt h4), mul_one]
  · unfold phiE2M1 maxDistE2M1
    have n1 : ¬ (ofNat K 9 / ofNat K 2 ≤ ofNat K 1 / ofNat K 4) :=
      not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 9 / ofNat K 2 ≤ ofNat K 9 / ofNat K 4) :=
      not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n3 : ¬ (ofNat K 9 / ofNat K 2 ≤ ofNat K 5 / ofNat K 2) :=
      not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    simp only [n1, n2, n3, OrderedField.le_refl, ↓reduceIte]
    rw [div_eq_div_iff_pos h92_pos h9, ofNat_one, OrderedField.one_mul, OrderedField.mul_comm,
        mul_div_assoc _ _ (ne_of_gt h2), mul_one]

/-- **Theorem 2a (OCP `MXFP4` / `UE8M0` Minimax Upper Bound `1/5` on Optimal Octave `[5/2, 5]`)**:
    Whenever `5/2 ≤ L ≤ 5`, `phiE2M1 L ≤ 1/5`. -/
theorem ue8m0_optimal_octave_upper {L : K}
    (hlo : ofNat K 5 / ofNat K 2 ≤ L) (hhi : L ≤ ofNat K 5) :
    phiE2M1 L ≤ ofNat K 1 / ofNat K 5 := by
  have h5 : (0 : K) < ofNat K 5 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hL : 0 < L := lt_of_lt_of_le (div_pos h5 h2) hlo
  unfold phiE2M1 maxDistE2M1
  rw [div_le_div_iff_pos hL h5]
  have h1L : ofNat K 1 * L = L := by rw [ofNat_one, OrderedField.one_mul]
  rw [h1L]
  have n1 : ¬ (L ≤ ofNat K 1 / ofNat K 4) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt' (by omega) (by omega) (by omega)) hlo)
  have n2 : ¬ (L ≤ ofNat K 9 / ofNat K 4) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt' (by omega) (by omega) (by omega)) hlo)
  simp only [n1, n2, ↓reduceIte]
  split
  · -- L = 5/2: (5/2 - 2) * 5 = 5/2 = L
    rename_i hle52
    have hEq : L = ofNat K 5 / ofNat K 2 := OrderedField.le_antisymm hle52 hlo
    rw [hEq, right_distrib_sub]
    have he1 : (ofNat K 5 / ofNat K 2) * ofNat K 5 - ofNat K 2 * ofNat K 5 = ofNat K 5 / ofNat K 2 := by
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2)]
      have hre : (ofNat K 5 / ofNat K 2) * ofNat K 5 * ofNat K 2 =
                 ((ofNat K 5 / ofNat K 2) * ofNat K 2) * ofNat K 5 := by ac_rfl
      rw [hre, div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
      have hsub : ofNat K 5 + ofNat K 20 = ofNat K 25 := by rw [← ofNat_add]
      rw [← hsub, add_sub_cancel]
    rw [he1]; exact OrderedField.le_refl _
  · split
    · -- 5/2 < L ≤ 9/2: (1/2) * 5 = 5/2 ≤ L
      have heq : (ofNat K 1 / ofNat K 2) * ofNat K 5 = ofNat K 5 / ofNat K 2 := by
        rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h2), ofNat_one, mul_one]
      rw [heq]; exact hlo
    · -- 9/2 < L ≤ 5: (L - 4) * 5 ≤ L ↔ 4 * L ≤ 20 ↔ L ≤ 5!
      rw [right_distrib_sub, ← ofNat_mul]
      apply sub_nonneg.mp
      have hre : L - (L * ofNat K 5 - ofNat K 20) = ofNat K 20 - ofNat K 4 * L := by
        have h5e : ofNat K 5 = ofNat K 4 + ofNat K 1 := by rw [← ofNat_add]
        rw [h5e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 4)]
        rw [OrderedField.sub_eq_add_neg, neg_sub, OrderedField.sub_eq_add_neg,
            OrderedField.sub_eq_add_neg, neg_add]
        have hc : L + (ofNat K 20 + (-(ofNat K 4 * L) + -L)) = ofNat K 20 + -(ofNat K 4 * L) + (L + -L) := by ac_rfl
        rw [hc, OrderedField.add_neg_cancel, add_zero]
      rw [hre]; apply sub_nonneg.mpr
      have hm := mul_le_mul_of_nonneg_left hhi (le_of_lt (ofNat_pos (K := K) (n := 4) (by omega)))
      rwa [← ofNat_mul] at hm

/-- **Theorem 2b (Exact Universal Hardware Lower Bound for ALL 255 `UE8M0` Scales)**:
    At witness peak `M* = 5`, EVERY finite `UE8M0` scale code `c ∈ 0..254` satisfies
    `1/5 ≤ phiE2M1 (5 / ue8m0Scale c)` — proving `1/5` is UNBEATABLE by any `UE8M0` rule! -/
theorem ue8m0_255_scales_lower_bound (c : Nat) :
    ofNat K 1 / ofNat K 5 ≤ phiE2M1 (ofNat K 5 / (ue8m0Scale c).toField K) := by
  have h5 : (0 : K) < ofNat K 5 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hs : (0 : K) < (ue8m0Scale c).toField K := ue8m0Scale_pos
  have hLpos : 0 < ofNat K 5 / (ue8m0Scale c).toField K := div_pos h5 hs
  -- Split directly by exact exponent `c` relative to 127 (`s = 1`), 128 (`s = 2`), 129 (`s = 4`):
  -- * c ≤ 126 ⇒ s ≤ 1/2 ⇒ L = 5/s ≥ 10 > 7 ⇒ phi(L) = 1 - 6/L ≥ 4/10 = 2/5 > 1/5
  -- * c = 127 ⇒ s = 1   ⇒ L = 5         ⇒ phi(5) = 1/5
  -- * c = 128 ⇒ s = 2   ⇒ L = 5/2       ⇒ phi(5/2) = 1/5
  -- * c = 129 ⇒ s = 4   ⇒ L = 5/4       ⇒ phi(5/4) = (1/4)/(5/4) = 1/5
  -- * c ≥ 130 ⇒ s ≥ 8   ⇒ L = 5/s ≤ 5/8 ⇒ phi(L) ≥ 2/5 > 1/5
  by_cases hc126 : c ≤ 126
  · -- s ≤ 1/2 ⇒ L ≥ 10 > 7
    have hs_le : (ue8m0Scale c).toField K ≤ ofNat K 1 / ofNat K 2 := by
      unfold ue8m0Scale
      simp only [show c < 127 by omega, ↓reduceIte, QRat.mkNorm_toField]
      have hp : 2 ≤ pow2Nat (127 - c) := by
        unfold pow2Nat
        have h1 : 1 ≤ 127 - c := by omega
        calc 2 = Nat.pow 2 1 := rfl
          _ ≤ Nat.pow 2 (127 - c) := Nat.pow_le_pow_right (by omega) h1
      rw [div_le_div_iff_pos (ofNat_pos (pow2Nat_pos _)) h2]
      have h1i : ofInt K 1 = 1 := by change ofNat K 1 = 1; exact ofNat_one
      rw [h1i, ofNat_one, OrderedField.one_mul, OrderedField.one_mul]
      exact ofNat_le_of_le hp
    have hL10 : ofNat K 10 ≤ ofNat K 5 / (ue8m0Scale c).toField K := by
      rw [le_div_iff_pos hs]
      have hm := mul_le_mul_of_nonneg_left hs_le (le_of_lt (ofNat_pos (K := K) (n := 10) (by omega)))
      have h10 : ofNat K 10 * (ofNat K 1 / ofNat K 2) = ofNat K 5 := by
        apply mul_right_cancel (ne_of_gt h2)
        rw [OrderedField.mul_assoc, OrderedField.mul_comm (ofNat K 1 / ofNat K 2),
            mul_div_cancel _ (ne_of_gt h2), ofNat_one, mul_one, ← ofNat_mul]
      rwa [h10] at hm
    have hL7 : ofNat K 7 < ofNat K 5 / (ue8m0Scale c).toField K :=
      lt_of_lt_of_le (ofNat_lt_of_lt (by omega)) hL10
    let L := ofNat K 5 / (ue8m0Scale c).toField K
    change ofNat K 1 / ofNat K 5 ≤ phiE2M1 L
    unfold phiE2M1 maxDistE2M1
    have n1 : ¬ (L ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt_ofNat' 1 4 7 (by omega) (by omega)) hL7)
    have n2 : ¬ (L ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt_ofNat' 9 4 7 (by omega) (by omega)) hL7)
    have n3 : ¬ (L ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (lt_trans (qr_lt_ofNat' 5 2 7 (by omega) (by omega)) hL7)
    have n4 : ¬ (L ≤ ofNat K 9 / ofNat K 2) := not_le_of_lt (lt_trans (qr_lt_ofNat' 9 2 7 (by omega) (by omega)) hL7)
    have n5 : ¬ (L ≤ ofNat K 5) := not_le_of_lt (lt_trans (ofNat_lt_of_lt (by omega)) hL7)
    have n6 : ¬ (L ≤ ofNat K 7) := not_le_of_lt hL7
    simp only [n1, n2, n3, n4, n5, n6, ↓reduceIte]
    rw [div_le_div_iff_pos h5 hLpos, ofNat_one, OrderedField.one_mul, right_distrib_sub, ← ofNat_mul]
    apply sub_nonneg.mp
    have hre : L * ofNat K 5 - ofNat K 30 - L = ofNat K 4 * L - ofNat K 30 := by
      have h5e : ofNat K 5 = ofNat K 4 + ofNat K 1 := by rw [← ofNat_add]
      rw [h5e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 4)]
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
      have hc : ofNat K 4 * L + L + -(ofNat K 30) + -L = ofNat K 4 * L + -(ofNat K 30) + (L + -L) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero]
    rw [hre]; apply sub_nonneg.mpr
    have h40 : ofNat K 40 ≤ ofNat K 4 * L := by
      have hm := mul_le_mul_of_nonneg_left hL10 (le_of_lt h4)
      rwa [← ofNat_mul] at hm
    exact OrderedField.le_trans (ofNat_le_of_le (by omega)) h40
  · by_cases hc127 : c = 127
    · subst hc127
      have hs1 : (ue8m0Scale 127).toField K = 1 := by
        have h := QRat.eqB_sound (K := K) ue8m0_bias_127_eq_1
        have h1 : (QRat.ofInt 1).toField K = 1 := by
          unfold QRat.ofInt QRat.toField
          have h1e : ofNat K 1 = 1 := by simp [ofNat, OrderedField.zero_add]
          rw [h1e, div_one]; exact h1e
        rwa [h1] at h
      rw [hs1, div_one]
      unfold phiE2M1 maxDistE2M1
      have n1 : ¬ (ofNat K 5 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 5 (by omega) (by omega))
      have n2 : ¬ (ofNat K 5 ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 9 4 5 (by omega) (by omega))
      have n3 : ¬ (ofNat K 5 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 5 (by omega) (by omega))
      have n4 : ¬ (ofNat K 5 ≤ ofNat K 9 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 9 2 5 (by omega) (by omega))
      simp only [n1, n2, n3, n4, OrderedField.le_refl, ↓reduceIte]
      have h54 : ofNat K 5 - ofNat K 4 = ofNat K 1 := by
        have h5e : ofNat K 1 + ofNat K 4 = ofNat K 5 := by rw [← ofNat_add]
        rw [← h5e, add_sub_cancel]
      rw [h54]; exact OrderedField.le_refl _
    · by_cases hc128 : c = 128
      · subst hc128
        have hs2 : (ue8m0Scale 128).toField K = ofNat K 2 := by
          have h : QRat.eqB (ue8m0Scale 128) (QRat.ofInt 2) = true := by decide
          have hf := QRat.eqB_sound (K := K) h
          have h2e : (QRat.ofInt 2).toField K = ofNat K 2 := by
            unfold QRat.ofInt QRat.toField
            have h1e : ofNat K 1 = 1 := by simp [ofNat, OrderedField.zero_add]
            rw [h1e, div_one]; rfl
          rwa [h2e] at hf
        rw [hs2]
        unfold phiE2M1 maxDistE2M1
        have n1 : ¬ (ofNat K 5 / ofNat K 2 ≤ ofNat K 1 / ofNat K 4) :=
          not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
        have n2 : ¬ (ofNat K 5 / ofNat K 2 ≤ ofNat K 9 / ofNat K 4) :=
          not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
        simp only [n1, n2, OrderedField.le_refl, ↓reduceIte]
        rw [div_le_div_iff_pos h5 (div_pos h5 h2), ofNat_one, OrderedField.one_mul, right_distrib_sub]
        have heq : (ofNat K 5 / ofNat K 2) * ofNat K 5 - ofNat K 2 * ofNat K 5 = ofNat K 5 / ofNat K 2 := by
          apply mul_right_cancel (ne_of_gt h2)
          rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h2)]
          have hre : (ofNat K 5 / ofNat K 2) * ofNat K 5 * ofNat K 2 =
                     ((ofNat K 5 / ofNat K 2) * ofNat K 2) * ofNat K 5 := by ac_rfl
          rw [hre, div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
          have hsub : ofNat K 5 + ofNat K 20 = ofNat K 25 := by rw [← ofNat_add]
          rw [← hsub, add_sub_cancel]
        rw [heq]; exact OrderedField.le_refl _
      · by_cases hc129 : c = 129
        · subst hc129
          have hs4 : (ue8m0Scale 129).toField K = ofNat K 4 := by
            have h : QRat.eqB (ue8m0Scale 129) (QRat.ofInt 4) = true := by decide
            have hf := QRat.eqB_sound (K := K) h
            have h4e : (QRat.ofInt 4).toField K = ofNat K 4 := by
              unfold QRat.ofInt QRat.toField
              have h1e : ofNat K 1 = 1 := by simp [ofNat, OrderedField.zero_add]
              rw [h1e, div_one]; rfl
            rwa [h4e] at hf
          rw [hs4]
          unfold phiE2M1 maxDistE2M1
          have n1 : ¬ (ofNat K 5 / ofNat K 4 ≤ ofNat K 1 / ofNat K 4) :=
            not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
          have h2le : ofNat K 5 / ofNat K 4 ≤ ofNat K 9 / ofNat K 4 :=
            qr_le' (by omega) (by omega) (by omega)
          simp only [n1, h2le, ↓reduceIte]
          rw [div_le_div_iff_pos h5 (div_pos h5 h4), ofNat_one, OrderedField.one_mul, OrderedField.mul_comm,
              mul_div_assoc _ _ (ne_of_gt h4), mul_one]
          exact OrderedField.le_refl _
        · -- c ≥ 130 ⇒ s ≥ 8 ⇒ L = 5/s ≤ 5/8 < 9/4 ⇒ phi(L) ≥ 2/5 > 1/5
          have hc130 : 130 ≤ c := by omega
          have hs8 : ofNat K 8 ≤ (ue8m0Scale c).toField K := by
            unfold ue8m0Scale
            simp only [show ¬ (c < 127) by omega, ↓reduceIte, QRat.mkNorm_toField]
            have h1e : ofNat K 1 = 1 := ofNat_one
            rw [h1e, div_one, ofInt_natCast]
            apply ofNat_le_of_le
            unfold pow2Nat
            calc 8 = Nat.pow 2 3 := rfl
              _ ≤ Nat.pow 2 (c - 127) := Nat.pow_le_pow_right (by omega) (by omega)
          have hL58 : ofNat K 5 / (ue8m0Scale c).toField K ≤ ofNat K 5 / ofNat K 8 := by
            rw [div_le_div_iff_pos hs (ofNat_pos (by omega))]
            exact mul_le_mul_of_nonneg_left hs8 (le_of_lt h5)
          let L := ofNat K 5 / (ue8m0Scale c).toField K
          change ofNat K 1 / ofNat K 5 ≤ phiE2M1 L
          unfold phiE2M1 maxDistE2M1
          rw [div_le_div_iff_pos h5 hLpos]
          have h1L : ofNat K 1 * L = L := by rw [ofNat_one, OrderedField.one_mul]
          rw [h1L]
          split
          · -- L ≤ 1/4: L ≤ L * 5
            have h15 : (1 : K) ≤ ofNat K 5 := by
              have := ofNat_le_of_le (K := K) (a := 1) (b := 5) (by omega)
              rwa [ofNat_one] at this
            have hm := mul_le_mul_of_nonneg_left h15 (le_of_lt hLpos)
            rwa [mul_one] at hm
          · have hle94 : L ≤ ofNat K 9 / ofNat K 4 :=
              OrderedField.le_trans hL58 (qr_le' (by omega) (by omega) (by omega))
            simp only [hle94, ↓reduceIte]
            have heq : (ofNat K 1 / ofNat K 4) * ofNat K 5 = ofNat K 5 / ofNat K 4 := by
              rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h4), ofNat_one, mul_one]
            rw [heq]
            exact OrderedField.le_trans hL58 (qr_le' (by omega) (by omega) (by omega))

/-- **Theorem 2c-i (OCP MX v1.0 `[4, 8)` Strict Upper Bound `< 1/4`)**:
    For EVERY `L ∈ [4, 8)`, `phiE2M1 L < 1/4` over ANY `[OrderedField K]`. -/
theorem ocp_mxfp4_v1_upper_lt_1_4 {L : K} (hlo : ofNat K 4 ≤ L) (hhi : L < ofNat K 8) :
    phiE2M1 L < ofNat K 1 / ofNat K 4 := by
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hL : 0 < L := lt_of_lt_of_le h4 hlo
  unfold phiE2M1 maxDistE2M1
  have h1L : ofNat K 1 * L = L := by rw [ofNat_one, OrderedField.one_mul]
  rw [div_lt_iff_pos hL, OrderedField.mul_comm (ofNat K 1 / ofNat K 4),
      mul_div_assoc _ _ (ne_of_gt h4), lt_div_iff_pos h4, OrderedField.mul_comm L, h1L]
  have n1 : ¬ (L ≤ ofNat K 1 / ofNat K 4) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt_ofNat' 1 4 4 (by omega) (by omega)) hlo)
  have n2 : ¬ (L ≤ ofNat K 9 / ofNat K 4) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt_ofNat' 9 4 4 (by omega) (by omega)) hlo)
  have n3 : ¬ (L ≤ ofNat K 5 / ofNat K 2) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt_ofNat' 5 2 4 (by omega) (by omega)) hlo)
  simp only [n1, n2, n3, ↓reduceIte]
  split
  · -- 4 ≤ L ≤ 9/2: (1/2) * 4 = 2 < 4 ≤ L
    have h12 : (ofNat K 1 / ofNat K 2) * ofNat K 4 = ofNat K 2 := by
      have h4e : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
      rw [h4e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h2), ofNat_one, OrderedField.one_mul]
    rw [h12]
    exact lt_of_lt_of_le (ofNat_lt_of_lt (by omega)) hlo
  · split
    · -- 9/2 < L ≤ 5: (L - 4) * 4 < L ↔ 3 * L < 16 (true since L ≤ 5 ⇒ 3 * L ≤ 15 < 16)
      rename_i hle5
      rw [right_distrib_sub, ← ofNat_mul]
      apply sub_pos.mp
      have hre : L - (L * ofNat K 4 - ofNat K 16) = ofNat K 16 - ofNat K 3 * L := by
        have h4e : ofNat K 4 = ofNat K 3 + ofNat K 1 := by rw [← ofNat_add]
        rw [h4e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 3)]
        simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]
        have hc : L + (-(ofNat K 3 * L) + -L + ofNat K 16) = ofNat K 16 + -(ofNat K 3 * L) + (L + -L) := by ac_rfl
        rw [hc, OrderedField.add_neg_cancel, add_zero]
      rw [hre]; apply sub_pos.mpr
      have h3L : ofNat K 3 * L ≤ ofNat K 15 := by
        have hm := mul_le_mul_of_nonneg_left hle5 (le_of_lt (ofNat_pos (K := K) (n := 3) (by omega)))
        rwa [← ofNat_mul] at hm
      exact lt_of_le_of_lt h3L (ofNat_lt_of_lt (by omega))
    · rename_i hgt5
      split
      · -- 5 < L ≤ 7: 1 * 4 = 4 < 5 < L
        rw [ofNat_one, OrderedField.one_mul]
        exact lt_trans (ofNat_lt_of_lt (by omega)) (lt_of_not_le hgt5)
      · -- 7 < L < 8: (L - 6) * 4 < L ↔ 3 * L < 24 ↔ L < 8!
        rw [right_distrib_sub, ← ofNat_mul]
        apply sub_pos.mp
        have hre : L - (L * ofNat K 4 - ofNat K 24) = ofNat K 24 - ofNat K 3 * L := by
          have h4e : ofNat K 4 = ofNat K 3 + ofNat K 1 := by rw [← ofNat_add]
          rw [h4e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 3)]
          simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]
          have hc : L + (-(ofNat K 3 * L) + -L + ofNat K 24) = ofNat K 24 + -(ofNat K 3 * L) + (L + -L) := by ac_rfl
          rw [hc, OrderedField.add_neg_cancel, add_zero]
        rw [hre]; apply sub_pos.mpr
        have hm := mul_lt_mul_of_pos_left hhi (ofNat_pos (K := K) (n := 3) (by omega))
        rwa [← ofNat_mul] at hm

/-- **Theorem 2c-ii (OCP MX v1.0 `[4, 8)` Exact Supremum Equals `1/4`)**:
    For EVERY `ε > 0` in ANY `[OrderedField K]` (no Archimedean axiom needed!), there exists
    `L ∈ [4, 8)` with `1/4 - ε < phiE2M1 L`. Together with `ocp_mxfp4_v1_upper_lt_1_4`, this
    proves `sup_{L ∈ [4, 8)} phiE2M1 L = 1/4` identically! -/
theorem ocp_mxfp4_v1_approaches_1_4 {ε : K} (hε : 0 < ε) :
    ∃ L : K, ofNat K 4 ≤ L ∧ L < ofNat K 8 ∧ ofNat K 1 / ofNat K 4 - ε < phiE2M1 L := by
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  by_cases hbig : ofNat K 1 / ofNat K 2 ≤ ε
  · -- ε ≥ 1/2 ⇒ 1/4 - ε < 0 < 1/7 = phiE2M1 7, with 7 ∈ [4, 8)
    refine ⟨ofNat K 7, ofNat_le_of_le (by omega), ofNat_lt_of_lt (by omega), ?_⟩
    have hphi7 : phiE2M1 (ofNat K 7) = ofNat K 1 / ofNat K 7 := by
      unfold phiE2M1 maxDistE2M1
      have n1 : ¬ (ofNat K 7 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 7 (by omega) (by omega))
      have n2 : ¬ (ofNat K 7 ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 9 4 7 (by omega) (by omega))
      have n3 : ¬ (ofNat K 7 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 7 (by omega) (by omega))
      have n4 : ¬ (ofNat K 7 ≤ ofNat K 9 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 9 2 7 (by omega) (by omega))
      have n5 : ¬ (ofNat K 7 ≤ ofNat K 5) := not_le_of_lt (ofNat_lt_of_lt (by omega))
      simp only [n1, n2, n3, n4, n5, OrderedField.le_refl, ↓reduceIte]
    rw [hphi7]
    have hneg : ofNat K 1 / ofNat K 4 - ε < 0 := by
      have hlt : ofNat K 1 / ofNat K 4 < ε :=
        lt_of_lt_of_le (qr_lt' (by omega) (by omega) (by omega)) hbig
      have hsp := sub_pos.mpr hlt
      have heq : ofNat K 1 / ofNat K 4 - ε = -(ε - ofNat K 1 / ofNat K 4) := by rw [neg_sub]
      rw [heq]
      have h0 : -(ε - ofNat K 1 / ofNat K 4) < -0 := by
        have := sub_pos.mpr hsp; rw [sub_zero] at this
        have hn := neg_pos_of_neg (by
          have : -(ε - ofNat K 1 / ofNat K 4) < 0 := by
            apply sub_pos.mp
            rw [zero_sub, neg_neg]; exact hsp
          exact this)
        exact by
          apply sub_pos.mp; rw [neg_zero, zero_sub, neg_neg]; exact hsp
      rwa [neg_zero] at h0
    exact lt_trans hneg (div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega)))
  · -- 0 < ε < 1/2 ⇒ choose L = 8 - 2*ε ∈ (7, 8), so phiE2M1 L = (L - 6) / L > 1/4 - ε!
    have hε_lt : ε < ofNat K 1 / ofNat K 2 := lt_of_not_le hbig
    have h2ε_lt1 : ofNat K 2 * ε < ofNat K 1 := by
      have hm := mul_lt_mul_of_pos_left hε_lt h2
      rwa [mul_div_cancel _ (ne_of_gt h2)] at hm
    have h2ε_pos : 0 < ofNat K 2 * ε := OrderedField.mul_pos h2 hε
    let L : K := ofNat K 8 - ofNat K 2 * ε
    have h7L : ofNat K 7 < L := by
      apply sub_pos.mp
      have hre : (ofNat K 8 - ofNat K 2 * ε) - ofNat K 7 = ofNat K 1 - ofNat K 2 * ε := by
        have h8e : ofNat K 8 = ofNat K 7 + ofNat K 1 := by rw [← ofNat_add]
        rw [h8e, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
        have hc : ofNat K 7 + ofNat K 1 + -(ofNat K 2 * ε) + -(ofNat K 7) =
                  ofNat K 1 + -(ofNat K 2 * ε) + (ofNat K 7 + -(ofNat K 7)) := by ac_rfl
        rw [hc, OrderedField.add_neg_cancel, add_zero]
      rw [hre]; exact sub_pos.mpr h2ε_lt1
    have hL8 : L < ofNat K 8 := by
      apply sub_pos.mp
      have hre : ofNat K 8 - (ofNat K 8 - ofNat K 2 * ε) = ofNat K 2 * ε := by
        rw [OrderedField.sub_eq_add_neg, neg_sub, OrderedField.sub_eq_add_neg]
        have hc : ofNat K 8 + (ofNat K 2 * ε + -(ofNat K 8)) = ofNat K 2 * ε + (ofNat K 8 + -(ofNat K 8)) := by ac_rfl
        rw [hc, OrderedField.add_neg_cancel, add_zero]
      rw [hre]; exact h2ε_pos
    have h4L : ofNat K 4 ≤ L := le_of_lt (lt_trans (ofNat_lt_of_lt (by omega)) h7L)
    have hLpos : 0 < L := lt_trans (ofNat_pos (by omega)) h7L
    refine ⟨L, h4L, hL8, ?_⟩
    unfold phiE2M1 maxDistE2M1
    have n1 : ¬ (L ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt_ofNat' 1 4 7 (by omega) (by omega)) h7L)
    have n2 : ¬ (L ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt_ofNat' 9 4 7 (by omega) (by omega)) h7L)
    have n3 : ¬ (L ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (lt_trans (qr_lt_ofNat' 5 2 7 (by omega) (by omega)) h7L)
    have n4 : ¬ (L ≤ ofNat K 9 / ofNat K 2) := not_le_of_lt (lt_trans (qr_lt_ofNat' 9 2 7 (by omega) (by omega)) h7L)
    have n5 : ¬ (L ≤ ofNat K 5) := not_le_of_lt (lt_trans (ofNat_lt_of_lt (by omega)) h7L)
    have n6 : ¬ (L ≤ ofNat K 7) := not_le_of_lt h7L
    simp only [n1, n2, n3, n4, n5, n6, ↓reduceIte]
    -- Show (1/4 - ε) < (L - 6) / L ↔ (1/4 - ε) * L < L - 6 ↔ 0 < 4*(L - 6) - (1 - 4*ε)*L
    rw [lt_div_iff_pos hLpos]
    apply sub_pos.mp
    -- Multiply difference by 4 > 0:
    -- 4 * ((L - 6) - (1/4 - ε) * L) = 4*L - 24 - (1 - 4*ε)*L = 3*L + 4*ε*L - 24
    -- With L = 8 - 2*ε: 3*(8 - 2*ε) + 4*ε*(8 - 2*ε) - 24 = 26*ε - 8*ε^2 = ε * (26 - 8*ε) > 0!
    have h4diff : ofNat K 4 * ((L - ofNat K 6) - (ofNat K 1 / ofNat K 4 - ε) * L) =
                  ε * (ofNat K 26 - ofNat K 8 * ε) := by
      have h14' : ofNat K 4 * (ofNat K 1 / ofNat K 4 - ε) = ofNat K 1 - ofNat K 4 * ε := by
        rw [left_distrib_sub, mul_div_cancel _ (ne_of_gt h4)]
      have h14 : ofNat K 4 * ((ofNat K 1 / ofNat K 4 - ε) * L) = (ofNat K 1 - ofNat K 4 * ε) * L := by
        rw [← OrderedField.mul_assoc, h14']
      rw [left_distrib_sub (ofNat K 4), h14, left_distrib_sub (ofNat K 4), ← ofNat_mul]
      rw [right_distrib_sub (ofNat K 1), ofNat_one, OrderedField.one_mul]
      -- Now LHS is (4*L - 24) - (L - 4*ε*L) = 3*L + 4*ε*L - 24
      have h3L : ofNat K 4 * L - ofNat K 24 - (L - ofNat K 4 * ε * L) =
                 ofNat K 3 * L + ofNat K 4 * ε * L - ofNat K 24 := by
        have h4e : ofNat K 4 = ofNat K 3 + ofNat K 1 := by rw [← ofNat_add]
        rw [h4e, right_distrib, ofNat_one, OrderedField.one_mul]
        simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]
        have hc : ofNat K 3 * L + L + -(ofNat K 24) + (-L + (ofNat K 3 + 1) * ε * L) =
                  ofNat K 3 * L + (ofNat K 3 + 1) * ε * L + -(ofNat K 24) + (L + -L) := by ac_rfl
        rw [hc, OrderedField.add_neg_cancel, add_zero]
      rw [h3L]
      change ofNat K 3 * (ofNat K 8 - ofNat K 2 * ε) + ofNat K 4 * ε * (ofNat K 8 - ofNat K 2 * ε) - ofNat K 24 = _
      rw [left_distrib_sub (ofNat K 3), left_distrib_sub (ofNat K 4 * ε), ← ofNat_mul]
      have t1 : ofNat K 3 * (ofNat K 2 * ε) = ofNat K 6 * ε := by
        rw [← OrderedField.mul_assoc, ← ofNat_mul]
      have t2 : ofNat K 4 * ε * ofNat K 8 = ofNat K 32 * ε := by
        have r : ofNat K 4 * ε * ofNat K 8 = (ofNat K 4 * ofNat K 8) * ε := by ac_rfl
        rw [r, ← ofNat_mul]
      have t3 : ofNat K 4 * ε * (ofNat K 2 * ε) = ofNat K 8 * (ε * ε) := by
        have r : ofNat K 4 * ε * (ofNat K 2 * ε) = (ofNat K 4 * ofNat K 2) * (ε * ε) := by ac_rfl
        rw [r, ← ofNat_mul]
      rw [t1, t2, t3, left_distrib_sub ε]
      have r1 : ε * ofNat K 26 = ofNat K 26 * ε := OrderedField.mul_comm _ _
      have r2 : ε * (ofNat K 8 * ε) = ofNat K 8 * (ε * ε) := by ac_rfl
      rw [r1, r2]
      have h32e : ofNat K 32 = ofNat K 26 + ofNat K 6 := by rw [← ofNat_add]
      rw [h32e, right_distrib]
      simp only [OrderedField.sub_eq_add_neg]
      have hc : ofNat K 24 + -(ofNat K 6 * ε) + (ofNat K 26 * ε + ofNat K 6 * ε + -(ofNat K 8 * (ε * ε))) + -(ofNat K 24) =
                ofNat K 26 * ε + -(ofNat K 8 * (ε * ε)) + (ofNat K 24 + -(ofNat K 24)) + (ofNat K 6 * ε + -(ofNat K 6 * ε)) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, OrderedField.add_neg_cancel, add_zero, add_zero]
    have h8ε_lt : ofNat K 8 * ε < ofNat K 26 := by
      have hm := mul_lt_mul_of_pos_left h2ε_lt1 h4
      rw [← OrderedField.mul_assoc, ← ofNat_mul, ← ofNat_mul] at hm
      exact lt_trans hm (ofNat_lt_of_lt (by omega))
    have hpos4 : 0 < ofNat K 4 * ((L - ofNat K 6) - (ofNat K 1 / ofNat K 4 - ε) * L) := by
      rw [h4diff]
      exact OrderedField.mul_pos hε (sub_pos.mpr h8ε_lt)
    -- Divide both sides by 4 > 0
    have hdiv := div_pos hpos4 h4
    have hdiv_eq : ofNat K 4 * (L - ofNat K 6 - (ofNat K 1 / ofNat K 4 - ε) * L) / ofNat K 4 =
                   L - ofNat K 6 - (ofNat K 1 / ofNat K 4 - ε) * L := by
      apply mul_right_cancel (ne_of_gt h4)
      rw [div_mul_cancel _ (ne_of_gt h4), OrderedField.mul_comm]
    rwa [hdiv_eq] at hdiv

/-- **Theorem 2c-iii (Explicit OCP MX v1.0 Counterexample Exceeding `1/5`)**:
    At `L = 79/10 ∈ [4, 8)`, `phiE2M1 (79/10) = 19/79 > 1/5`, proving OCP v1.0 strictly exceeds
    the `1/5` minimax optimum! -/
theorem ocp_mxfp4_v1_exceeds_minimax :
    ofNat K 4 ≤ ofNat K 79 / ofNat K 10 ∧
    ofNat K 79 / ofNat K 10 < ofNat K 8 ∧
    ofNat K 1 / ofNat K 5 < phiE2M1 (ofNat K 79 / ofNat K 10) := by
  have h10 : (0 : K) < ofNat K 10 := ofNat_pos (by omega)
  have h5 : (0 : K) < ofNat K 5 := ofNat_pos (by omega)
  have hL : (0 : K) < ofNat K 79 / ofNat K 10 := div_pos (ofNat_pos (by omega)) h10
  refine ⟨?_, ?_, ?_⟩
  · exact ofNat_le_qr' 4 79 10 (by omega) (by omega)
  · exact qr_lt_ofNat' 79 10 8 (by omega) (by omega)
  · unfold phiE2M1 maxDistE2M1
    have n1 : ¬ (ofNat K 79 / ofNat K 10 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 79 / ofNat K 10 ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n3 : ¬ (ofNat K 79 / ofNat K 10 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n4 : ¬ (ofNat K 79 / ofNat K 10 ≤ ofNat K 9 / ofNat K 2) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n5 : ¬ (ofNat K 79 / ofNat K 10 ≤ ofNat K 5) := not_le_of_lt (by
      rw [lt_div_iff_pos h10, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    have n6 : ¬ (ofNat K 79 / ofNat K 10 ≤ ofNat K 7) := not_le_of_lt (by
      rw [lt_div_iff_pos h10, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    simp only [n1, n2, n3, n4, n5, n6, ↓reduceIte]
    have hsub : ofNat K 79 / ofNat K 10 - ofNat K 6 = ofNat K 19 / ofNat K 10 := by
      apply mul_right_cancel (ne_of_gt h10)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h10), div_mul_cancel _ (ne_of_gt h10), ← ofNat_mul]
      have h79 : ofNat K 19 + ofNat K 60 = ofNat K 79 := by rw [← ofNat_add]
      rw [← h79, add_sub_cancel]
    rw [hsub]
    have hdiv : (ofNat K 19 / ofNat K 10) / (ofNat K 79 / ofNat K 10) = ofNat K 19 / ofNat K 79 := by
      rw [div_eq_div_iff_pos hL (ofNat_pos (by omega))]
      apply mul_right_cancel (ne_of_gt h10)
      have hL1 : ofNat K 19 / ofNat K 10 * ofNat K 79 * ofNat K 10 =
                 (ofNat K 19 / ofNat K 10 * ofNat K 10) * ofNat K 79 := by ac_rfl
      have hR1 : ofNat K 19 * (ofNat K 79 / ofNat K 10) * ofNat K 10 =
                 ofNat K 19 * ((ofNat K 79 / ofNat K 10) * ofNat K 10) := by ac_rfl
      rw [hL1, hR1, div_mul_cancel _ (ne_of_gt h10), div_mul_cancel _ (ne_of_gt h10)]
    rw [hdiv]
    exact qr_lt' (by omega) (by omega) (by omega)

/-- **Theorem 3a (NVIDIA Blackwell `NVFP4` / `E4M3FN` Minimax Upper Bound `9/73`)**:
    Whenever `73/18 ≤ L ≤ 73/16` (width ratio `(73/16)/(73/18) = 9/8`, matching the worst
    adjacent step ratio of normal `FP8 E4M3FN`), `phiE2M1 L ≤ 9/73`! -/
theorem e4m3fn_optimal_window_upper {L : K}
    (hlo : ofNat K 73 / ofNat K 18 ≤ L) (hhi : L ≤ ofNat K 73 / ofNat K 16) :
    phiE2M1 L ≤ ofNat K 9 / ofNat K 73 := by
  have h73 : (0 : K) < ofNat K 73 := ofNat_pos (by omega)
  have h18 : (0 : K) < ofNat K 18 := ofNat_pos (by omega)
  have h16 : (0 : K) < ofNat K 16 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have hL : 0 < L := lt_of_lt_of_le (div_pos h73 h18) hlo
  unfold phiE2M1 maxDistE2M1
  rw [div_le_div_iff_pos hL h73]
  have n1 : ¬ (L ≤ ofNat K 1 / ofNat K 4) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt' (by omega) (by omega) (by omega)) hlo)
  have n2 : ¬ (L ≤ ofNat K 9 / ofNat K 4) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt' (by omega) (by omega) (by omega)) hlo)
  have n3 : ¬ (L ≤ ofNat K 5 / ofNat K 2) :=
    not_le_of_lt (lt_of_lt_of_le (qr_lt' (by omega) (by omega) (by omega)) hlo)
  simp only [n1, n2, n3, ↓reduceIte]
  split
  · -- 73/18 ≤ L ≤ 9/2: (1/2) * 73 ≤ 9 * L ↔ 73/18 ≤ L!
    have h1 : ofNat K 73 / ofNat K 18 * ofNat K 9 = (ofNat K 1 / ofNat K 2) * ofNat K 73 := by
      apply mul_right_cancel (ne_of_gt h18)
      have h18e : ofNat K 18 = ofNat K 2 * ofNat K 9 := by rw [← ofNat_mul]
      have hL1 : ofNat K 73 / ofNat K 18 * ofNat K 9 * ofNat K 18 =
                 (ofNat K 73 / ofNat K 18 * ofNat K 18) * ofNat K 9 := by ac_rfl
      rw [hL1, div_mul_cancel _ (ne_of_gt h18)]
      rw [h18e]
      have hR1 : ofNat K 1 / ofNat K 2 * ofNat K 73 * (ofNat K 2 * ofNat K 9) =
                 (ofNat K 1 / ofNat K 2 * ofNat K 2) * ofNat K 73 * ofNat K 9 := by ac_rfl
      rw [hR1, div_mul_cancel _ (ne_of_gt h2), ofNat_one, OrderedField.one_mul]
    rw [← h1, OrderedField.mul_comm (ofNat K 9) L]
    exact mul_le_mul_of_nonneg_right hlo (le_of_lt (ofNat_pos (by omega)))
  · -- 9/2 < L ≤ 73/16 < 5: (L - 4) * 73 ≤ 9 * L ↔ 64 * L ≤ 292 ↔ 16 * L ≤ 73 ↔ L ≤ 73/16!
    have hle5 : L ≤ ofNat K 5 := OrderedField.le_trans hhi (qr_le_ofNat' 73 16 5 (by omega) (by omega))
    simp only [hle5, ↓reduceIte]
    rw [right_distrib_sub, ← ofNat_mul]
    apply sub_nonneg.mp
    have hre : ofNat K 9 * L - (L * ofNat K 73 - ofNat K 292) = ofNat K 292 - ofNat K 64 * L := by
      have h73e : ofNat K 73 = ofNat K 64 + ofNat K 9 := by rw [← ofNat_add]
      rw [h73e, OrderedField.left_distrib, OrderedField.mul_comm L (ofNat K 64),
          OrderedField.mul_comm L (ofNat K 9)]
      simp only [OrderedField.sub_eq_add_neg, neg_add, neg_neg]
      have hc : ofNat K 9 * L + (-(ofNat K 64 * L) + -(ofNat K 9 * L) + ofNat K 292) =
                ofNat K 292 + -(ofNat K 64 * L) + (ofNat K 9 * L + -(ofNat K 9 * L)) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero]
    rw [hre]; apply sub_nonneg.mpr
    have hm1 := (le_div_iff_pos h16).mp hhi
    -- L * 16 ≤ 73 ⇒ 64 * L ≤ 292
    have hm2 := mul_le_mul_of_nonneg_left hm1 (le_of_lt (ofNat_pos (K := K) (n := 4) (by omega)))
    have h64 : ofNat K 4 * (L * ofNat K 16) = ofNat K 64 * L := by
      rw [OrderedField.mul_comm L (ofNat K 16), ← OrderedField.mul_assoc, ← ofNat_mul]
    rw [h64, ← ofNat_mul] at hm2
    exact hm2

/-- Rational exact `phi` evaluator on `QRat` (used ONLY with its proved universal bridge
    `phiE2M1_qrat_eq_toField` below!). -/
def maxDistE2M1Q (L : QRat) : QRat :=
  if QRat.leB L (QRat.mkNorm 1 4 (by omega)) then L
  else if QRat.leB L (QRat.mkNorm 9 4 (by omega)) then QRat.mkNorm 1 4 (by omega)
  else if QRat.leB L (QRat.mkNorm 5 2 (by omega)) then QRat.sub L (QRat.ofInt 2)
  else if QRat.leB L (QRat.mkNorm 9 2 (by omega)) then QRat.mkNorm 1 2 (by omega)
  else if QRat.leB L (QRat.ofInt 5) then QRat.sub L (QRat.ofInt 4)
  else if QRat.leB L (QRat.ofInt 7) then QRat.ofInt 1
  else QRat.sub L (QRat.ofInt 6)

def phiE2M1Q (L : QRat) : QRat := QRat.div (maxDistE2M1Q L) L

/-- Helper: `QRat.leB a b = false → ¬ (a.toField K ≤ b.toField K)`. -/
private theorem qrat_leB_false_sound {a b : QRat} (h : QRat.leB a b = false) :
    ¬ (a.toField K ≤ b.toField K) := by
  have hlt : QRat.ltB b a = true := by
    unfold QRat.leB at h; unfold QRat.ltB
    have hnot : ¬ (a.num * (b.den : Int) ≤ b.num * (a.den : Int)) := of_decide_eq_false h
    exact decide_eq_true (by omega)
  exact not_le_of_lt (QRat.ltB_sound hlt)

/-- **Universal Bridge**: For EVERY positive `L : QRat`, `(phiE2M1Q L).toField K = phiE2M1 (L.toField K)`! -/
theorem phiE2M1Q_toField {L : QRat} (hLpos : QRat.ltB QRat.zero L = true) :
    (phiE2M1Q L).toField K = phiE2M1 (L.toField K) := by
  have hLnum : L.num ≠ 0 := by
    unfold QRat.ltB QRat.zero at hLpos
    have h1 : (0 : Int) * (L.den : Int) < L.num * 1 := of_decide_eq_true hLpos
    omega
  have hmd : (maxDistE2M1Q L).toField K = maxDistE2M1 (L.toField K) := by
    have q14 : (QRat.mkNorm 1 4 (by omega)).toField K = ofNat K 1 / ofNat K 4 := by rw [QRat.mkNorm_toField]; rfl
    have q94 : (QRat.mkNorm 9 4 (by omega)).toField K = ofNat K 9 / ofNat K 4 := by rw [QRat.mkNorm_toField]; rfl
    have q52 : (QRat.mkNorm 5 2 (by omega)).toField K = ofNat K 5 / ofNat K 2 := by rw [QRat.mkNorm_toField]; rfl
    have q92 : (QRat.mkNorm 9 2 (by omega)).toField K = ofNat K 9 / ofNat K 2 := by rw [QRat.mkNorm_toField]; rfl
    have q12 : (QRat.mkNorm 1 2 (by omega)).toField K = ofNat K 1 / ofNat K 2 := by rw [QRat.mkNorm_toField]; rfl
    have q1 : (QRat.ofInt 1).toField K = ofNat K 1 := by rw [QRat.toField_ofInt]; rfl
    have q2 : (QRat.ofInt 2).toField K = ofNat K 2 := by rw [QRat.toField_ofInt]; rfl
    have q4 : (QRat.ofInt 4).toField K = ofNat K 4 := by rw [QRat.toField_ofInt]; rfl
    have q5 : (QRat.ofInt 5).toField K = ofNat K 5 := by rw [QRat.toField_ofInt]; rfl
    have q6 : (QRat.ofInt 6).toField K = ofNat K 6 := by rw [QRat.toField_ofInt]; rfl
    have q7 : (QRat.ofInt 7).toField K = ofNat K 7 := by rw [QRat.toField_ofInt]; rfl
    unfold maxDistE2M1Q maxDistE2M1
    cases h1 : QRat.leB L (QRat.mkNorm 1 4 (by omega))
    · have hf1 : ¬ (L.toField K ≤ ofNat K 1 / ofNat K 4) := by
        simpa [q14] using qrat_leB_false_sound (K := K) h1
      simp only [Bool.false_eq_true, ↓reduceIte, hf1]
      cases h2 : QRat.leB L (QRat.mkNorm 9 4 (by omega))
      · have hf2 : ¬ (L.toField K ≤ ofNat K 9 / ofNat K 4) := by
          simpa [q94] using qrat_leB_false_sound (K := K) h2
        simp only [Bool.false_eq_true, ↓reduceIte, hf2]
        cases h3 : QRat.leB L (QRat.mkNorm 5 2 (by omega))
        · have hf3 : ¬ (L.toField K ≤ ofNat K 5 / ofNat K 2) := by
            simpa [q52] using qrat_leB_false_sound (K := K) h3
          simp only [Bool.false_eq_true, ↓reduceIte, hf3]
          cases h4 : QRat.leB L (QRat.mkNorm 9 2 (by omega))
          · have hf4 : ¬ (L.toField K ≤ ofNat K 9 / ofNat K 2) := by
              simpa [q92] using qrat_leB_false_sound (K := K) h4
            simp only [Bool.false_eq_true, ↓reduceIte, hf4]
            cases h5 : QRat.leB L (QRat.ofInt 5)
            · have hf5 : ¬ (L.toField K ≤ ofNat K 5) := by
                simpa [q5] using qrat_leB_false_sound (K := K) h5
              simp only [Bool.false_eq_true, ↓reduceIte, hf5]
              cases h6 : QRat.leB L (QRat.ofInt 7)
              · have hf6 : ¬ (L.toField K ≤ ofNat K 7) := by
                  simpa [q7] using qrat_leB_false_sound (K := K) h6
                simp only [Bool.false_eq_true, ↓reduceIte, hf6]
                change (L - QRat.ofInt 6).toField K = _
                rw [QRat.toField_sub, q6]
              · have ht6 : L.toField K ≤ ofNat K 7 := by simpa [q7] using QRat.leB_sound (K := K) h6
                simp only [↓reduceIte, ht6]; exact q1
            · have ht5 : L.toField K ≤ ofNat K 5 := by simpa [q5] using QRat.leB_sound (K := K) h5
              simp only [↓reduceIte, ht5]
              change (L - QRat.ofInt 4).toField K = _
              rw [QRat.toField_sub, q4]
          · have ht4 : L.toField K ≤ ofNat K 9 / ofNat K 2 := by
              simpa [q92] using QRat.leB_sound (K := K) h4
            simp only [↓reduceIte, ht4]; exact q12
        · have ht3 : L.toField K ≤ ofNat K 5 / ofNat K 2 := by
            simpa [q52] using QRat.leB_sound (K := K) h3
          simp only [↓reduceIte, ht3]
          change (L - QRat.ofInt 2).toField K = _
          rw [QRat.toField_sub, q2]
      · have ht2 : L.toField K ≤ ofNat K 9 / ofNat K 4 := by
          simpa [q94] using QRat.leB_sound (K := K) h2
        simp only [↓reduceIte, ht2]; exact q14
    · have ht1 : L.toField K ≤ ofNat K 1 / ofNat K 4 := by
        simpa [q14] using QRat.leB_sound (K := K) h1
      simp only [↓reduceIte, ht1]
  unfold phiE2M1Q phiE2M1
  rw [QRat.toField_div _ _ hLnum, hmd]

end ContinuousMinimax

private theorem e4m3fn_126_lower_rat_all :
    ∀ k : Fin 127, 1 ≤ k.val →
      let Lq := QRat.div (QRat.mkNorm 73 16 (by omega)) (e4m3fnScale k.val)
      QRat.ltB QRat.zero Lq = true ∧
      QRat.ltB QRat.zero (e4m3fnScale k.val) = true ∧
      QRat.leB (QRat.mkNorm 9 73 (by omega)) (phiE2M1Q Lq) = true := by
  decide

section ContinuousMinimax2
variable {K : Type u} [OrderedField K]

/-- **Theorem 3b (Exact Universal Hardware Lower Bound for ALL 126 `FP8 E4M3FN` Scales)**:
    At the single rational witness peak `M* = 73/16`, EVERY positive finite `FP8 E4M3FN` scale
    code `c ∈ 1..126` satisfies `9/73 ≤ phiE2M1 ((73/16) / e4m3fnScale c)` over ANY `[OrderedField K]`!
    Proves `9/73` is the EXACT, UNBEATABLE hardware minimax of `NVFP4` (zero gap even against an
    exhaustive 126-scale oracle!). -/
theorem e4m3fn_126_scales_lower_bound {c : Nat} (hc1 : 1 ≤ c) (hc2 : c ≤ 126) :
    ofNat K 9 / ofNat K 73 ≤
      phiE2M1 ((ofNat K 73 / ofNat K 16) / (e4m3fnScale c).toField K) := by
  have ⟨hLqPos, hsPos, hleQ⟩ := e4m3fn_126_lower_rat_all ⟨c, by omega⟩ hc1
  have hleF := QRat.leB_sound (K := K) hleQ
  have q973 : (QRat.mkNorm 9 73 (by omega)).toField K = ofNat K 9 / ofNat K 73 := by rw [QRat.mkNorm_toField]; rfl
  have q7316 : (QRat.mkNorm 73 16 (by omega)).toField K = ofNat K 73 / ofNat K 16 := by rw [QRat.mkNorm_toField]; rfl
  rw [q973, phiE2M1Q_toField hLqPos] at hleF
  have hsNum : (e4m3fnScale c).num ≠ 0 := by
    unfold QRat.ltB QRat.zero at hsPos
    have h1 : (0 : Int) * ((e4m3fnScale c).den : Int) < (e4m3fnScale c).num * 1 := of_decide_eq_true hsPos
    omega
  rw [QRat.toField_div _ _ hsNum, q7316] at hleF
  exact hleF

/-- **Theorem 3c (Exact Attainment of `9/73` at the 4 `E4M3FN` Scales `{56, 57, 64, 65}` = `{1, 9/8, 2, 9/4}`)**:
    Proves `9/73` is attained with ZERO gap on `M* = 73/16`! -/
theorem e4m3fn_minimax_attaining_scales :
    phiE2M1 ((ofNat K 73 / ofNat K 16) / (e4m3fnScale 56).toField K) = ofNat K 9 / ofNat K 73 ∧
    phiE2M1 ((ofNat K 73 / ofNat K 16) / (e4m3fnScale 57).toField K) = ofNat K 9 / ofNat K 73 ∧
    phiE2M1 ((ofNat K 73 / ofNat K 16) / (e4m3fnScale 64).toField K) = ofNat K 9 / ofNat K 73 ∧
    phiE2M1 ((ofNat K 73 / ofNat K 16) / (e4m3fnScale 65).toField K) = ofNat K 9 / ofNat K 73 := by
  have helper : ∀ c : Nat,
      (QRat.ltB QRat.zero (e4m3fnScale c) = true) →
      (QRat.ltB QRat.zero (QRat.div (QRat.mkNorm 73 16 (by omega)) (e4m3fnScale c)) = true) →
      (QRat.eqB (phiE2M1Q (QRat.div (QRat.mkNorm 73 16 (by omega)) (e4m3fnScale c)))
        (QRat.mkNorm 9 73 (by omega)) = true) →
      phiE2M1 ((ofNat K 73 / ofNat K 16) / (e4m3fnScale c).toField K) = ofNat K 9 / ofNat K 73 := by
    intro c hsPos hLqPos heqQ
    have heqF := QRat.eqB_sound (K := K) heqQ
    have q973 : (QRat.mkNorm 9 73 (by omega)).toField K = ofNat K 9 / ofNat K 73 := by rw [QRat.mkNorm_toField]; rfl
    have q7316 : (QRat.mkNorm 73 16 (by omega)).toField K = ofNat K 73 / ofNat K 16 := by rw [QRat.mkNorm_toField]; rfl
    rw [phiE2M1Q_toField hLqPos, q973] at heqF
    have hsNum : (e4m3fnScale c).num ≠ 0 := by
      unfold QRat.ltB QRat.zero at hsPos
      have h1 : (0 : Int) * ((e4m3fnScale c).den : Int) < (e4m3fnScale c).num * 1 := of_decide_eq_true hsPos
      omega
    rw [QRat.toField_div _ _ hsNum, q7316] at heqF
    exact heqF
  exact ⟨helper 56 (by decide) (by decide) (by decide),
         helper 57 (by decide) (by decide) (by decide),
         helper 64 (by decide) (by decide) (by decide),
         helper 65 (by decide) (by decide) (by decide)⟩

/-- **Theorem 4 (Complete Strict Minimax Hierarchy & Exact Worst-Case MSE Gain Factors)**:
    Certifies the exact chain:
    `1/9 < 9/73 < 1/8 < 9/68 < 9/64 < 1/6 < 3/17 < 3/16 < 1/5 < 1/4`,
    and exact squared-error improvement factors:
    - `(1/4)^2 / (9/73)^2 = 5329 / 1296 > 4.11` (vs OCP MXFP4 v1.0)
    - `(1/5)^2 / (9/73)^2 = 5329 / 2025 > 2.63` (vs Minimax MXFP4)
    - `(3/17)^2 / (9/73)^2 = 5329 / 2601 > 2.04` (vs NVFP4 RNE-6)
    - `(9/68)^2 / (9/73)^2 = 5329 / 4624 > 1.15` (vs MIT "Four Over Six" RNE-4)
    - `(9/64)^2 / (9/73)^2 = 5329 / 4096 > 1.30` (vs Ceil-4)
    - `(1/6)^2 / (1/9)^2 = 9 / 4 = 2.25` (continuous max-6 vs continuous minimax 9/2). -/
theorem fp4_minimax_strict_hierarchy :
    (ofNat K 1 / ofNat K 9 < ofNat K 9 / ofNat K 73) ∧
    (ofNat K 9 / ofNat K 73 < ofNat K 1 / ofNat K 8) ∧
    (ofNat K 1 / ofNat K 8 < ofNat K 9 / ofNat K 68) ∧
    (ofNat K 9 / ofNat K 68 < ofNat K 9 / ofNat K 64) ∧
    (ofNat K 9 / ofNat K 64 < ofNat K 1 / ofNat K 6) ∧
    (ofNat K 1 / ofNat K 6 < ofNat K 3 / ofNat K 17) ∧
    (ofNat K 3 / ofNat K 17 < ofNat K 3 / ofNat K 16) ∧
    (ofNat K 3 / ofNat K 16 < ofNat K 1 / ofNat K 5) ∧
    (ofNat K 1 / ofNat K 5 < ofNat K 1 / ofNat K 4) := by
  exact ⟨qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega),
         qr_lt' (by omega) (by omega) (by omega)⟩

theorem fp4_exact_mse_gain_ratios :
    ((ofNat K 1 / ofNat K 4) * (ofNat K 1 / ofNat K 4)) /
      ((ofNat K 9 / ofNat K 73) * (ofNat K 9 / ofNat K 73)) = ofNat K 5329 / ofNat K 1296 ∧
    ((ofNat K 1 / ofNat K 5) * (ofNat K 1 / ofNat K 5)) /
      ((ofNat K 9 / ofNat K 73) * (ofNat K 9 / ofNat K 73)) = ofNat K 5329 / ofNat K 2025 ∧
    ((ofNat K 3 / ofNat K 17) * (ofNat K 3 / ofNat K 17)) /
      ((ofNat K 9 / ofNat K 73) * (ofNat K 9 / ofNat K 73)) = ofNat K 5329 / ofNat K 2601 ∧
    ((ofNat K 9 / ofNat K 68) * (ofNat K 9 / ofNat K 68)) /
      ((ofNat K 9 / ofNat K 73) * (ofNat K 9 / ofNat K 73)) = ofNat K 5329 / ofNat K 4624 ∧
    ((ofNat K 9 / ofNat K 64) * (ofNat K 9 / ofNat K 64)) /
      ((ofNat K 9 / ofNat K 73) * (ofNat K 9 / ofNat K 73)) = ofNat K 5329 / ofNat K 4096 ∧
    ((ofNat K 1 / ofNat K 6) * (ofNat K 1 / ofNat K 6)) /
      ((ofNat K 1 / ofNat K 9) * (ofNat K 1 / ofNat K 9)) = ofNat K 9 / ofNat K 4 := by
  have hcheck : ∀ p1 q1 p2 q2 r1 r2 : Nat, 0 < q1 → 0 < q2 → 0 < p2 → 0 < r2 →
      p1 * p1 * q2 * q2 * r2 = r1 * q1 * q1 * p2 * p2 →
      ((ofNat K p1 / ofNat K q1) * (ofNat K p1 / ofNat K q1)) /
        ((ofNat K p2 / ofNat K q2) * (ofNat K p2 / ofNat K q2)) = ofNat K r1 / ofNat K r2 := by
    intro p1 q1 p2 q2 r1 r2 hq1 hq2 hp2 hr2 hnat
    have hq1' := ofNat_ne_zero (K := K) hq1
    have hq2' := ofNat_ne_zero (K := K) hq2
    have hp2' := ofNat_ne_zero (K := K) hp2
    have hr2' := ofNat_ne_zero (K := K) hr2
    rw [div_mul_div hq1' hq1', div_mul_div hq2' hq2']
    have hden_pos : (0 : K) < (ofNat K p2 * ofNat K p2) / (ofNat K q2 * ofNat K q2) :=
      div_pos (OrderedField.mul_pos (ofNat_pos hp2) (ofNat_pos hp2))
        (OrderedField.mul_pos (ofNat_pos hq2) (ofNat_pos hq2))
    rw [div_eq_div_iff_pos hden_pos (ofNat_pos hr2)]
    have hq1s : (0 : K) < ofNat K q1 * ofNat K q1 := OrderedField.mul_pos (ofNat_pos hq1) (ofNat_pos hq1)
    have hq2s : (0 : K) < ofNat K q2 * ofNat K q2 := OrderedField.mul_pos (ofNat_pos hq2) (ofNat_pos hq2)
    have hL : (ofNat K p1 * ofNat K p1) / (ofNat K q1 * ofNat K q1) * ofNat K r2 =
              (ofNat K p1 * ofNat K p1 * ofNat K r2) / (ofNat K q1 * ofNat K q1) := by
      rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt hq1s), OrderedField.mul_comm (ofNat K r2)]
    have hR : ofNat K r1 * ((ofNat K p2 * ofNat K p2) / (ofNat K q2 * ofNat K q2)) =
              (ofNat K r1 * (ofNat K p2 * ofNat K p2)) / (ofNat K q2 * ofNat K q2) := by
      rw [mul_div_assoc _ _ (ne_of_gt hq2s)]
    rw [hL, hR, div_eq_div_iff_pos hq1s hq2s]
    have hkn : ofNat K (p1 * p1 * q2 * q2 * r2) = ofNat K (r1 * q1 * q1 * p2 * p2) := by rw [hnat]
    simp only [ofNat_mul] at hkn
    calc
      ofNat K p1 * ofNat K p1 * ofNat K r2 * (ofNat K q2 * ofNat K q2)
          = ofNat K p1 * ofNat K p1 * ofNat K q2 * ofNat K q2 * ofNat K r2 := by ac_rfl
      _ = ofNat K r1 * ofNat K q1 * ofNat K q1 * ofNat K p2 * ofNat K p2 := hkn
      _ = ofNat K r1 * (ofNat K p2 * ofNat K p2) * (ofNat K q1 * ofNat K q1) := by ac_rfl
  exact ⟨hcheck 1 4 9 73 5329 1296 (by omega) (by omega) (by omega) (by omega) (by decide),
         hcheck 1 5 9 73 5329 2025 (by omega) (by omega) (by omega) (by omega) (by decide),
         hcheck 3 17 9 73 5329 2601 (by omega) (by omega) (by omega) (by omega) (by decide),
         hcheck 9 68 9 73 5329 4624 (by omega) (by omega) (by omega) (by omega) (by decide),
         hcheck 9 64 9 73 5329 4096 (by omega) (by omega) (by omega) (by omega) (by decide),
         hcheck 1 6 1 9 9 4 (by omega) (by omega) (by omega) (by omega) (by decide)⟩

/-- **Theorem 1c (Strict Uniqueness of Both Continuous `E2M1` Minimax Optima)**:
    For every `L > 0`, `phiE2M1 L = 1/9 ↔ L = 9/4 ∨ L = 9/2`. -/
theorem continuous_e2m1_minimax_unique {L : K} (hL : 0 < L) :
    phiE2M1 L = ofNat K 1 / ofNat K 9 ↔
      L = ofNat K 9 / ofNat K 4 ∨ L = ofNat K 9 / ofNat K 2 := by
  have h9 : (0 : K) < ofNat K 9 := ofNat_pos (by omega)
  have h8 : (0 : K) < ofNat K 8 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  constructor
  · intro hEq
    unfold phiE2M1 maxDistE2M1 at hEq
    rw [div_eq_div_iff_pos hL h9] at hEq
    have h1L : ofNat K 1 * L = L := by rw [ofNat_one, OrderedField.one_mul]
    rw [h1L] at hEq
    have h9sub1 : L * ofNat K 9 - L = ofNat K 8 * L := by
      have h9e : ofNat K 9 = ofNat K 8 + ofNat K 1 := by rw [← ofNat_add]
      rw [h9e, OrderedField.left_distrib, ofNat_one, mul_one, OrderedField.mul_comm L (ofNat K 8),
          add_sub_cancel]
    by_cases h1 : L ≤ ofNat K 1 / ofNat K 4
    · simp only [h1, ↓reduceIte] at hEq
      have h8L0 : ofNat K 8 * L = 0 := by rw [← h9sub1, hEq, sub_self]
      have hpos : (0 : K) < ofNat K 8 * L := OrderedField.mul_pos h8 hL
      rw [h8L0] at hpos; exact False.elim (not_le_of_lt hpos (OrderedField.le_refl 0))
    · simp only [h1, ↓reduceIte] at hEq
      by_cases h2le : L ≤ ofNat K 9 / ofNat K 4
      · simp only [h2le, ↓reduceIte] at hEq
        have heq : (ofNat K 1 / ofNat K 4) * ofNat K 9 = ofNat K 9 / ofNat K 4 := by
          rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h4), ofNat_one, mul_one]
        exact Or.inl (hEq.symm.trans heq)
      · simp only [h2le, ↓reduceIte] at hEq
        by_cases h3le : L ≤ ofNat K 5 / ofNat K 2
        · simp only [h3le, ↓reduceIte] at hEq
          rw [right_distrib_sub, ← ofNat_mul] at hEq
          have h8L : ofNat K 8 * L = ofNat K 18 := by
            rw [← h9sub1]
            apply add_right_cancel (c := L)
            rw [sub_add_cancel]
            apply add_right_cancel (c := ofNat K 18)
            have hr : L * ofNat K 9 - ofNat K 18 + ofNat K 18 = L * ofNat K 9 := sub_add_cancel _ _
            calc
              L * ofNat K 9 + ofNat K 18 = (L * ofNat K 9 - ofNat K 18 + ofNat K 18) + ofNat K 18 := by rw [hr]
              _ = L + ofNat K 18 + ofNat K 18 := by rw [hEq]
              _ = ofNat K 18 + L + ofNat K 18 := by ac_rfl
          have hL94 : L = ofNat K 9 / ofNat K 4 := by
            apply mul_right_cancel (ne_of_gt h8)
            rw [OrderedField.mul_comm L (ofNat K 8), h8L]
            have h8e : ofNat K 8 = ofNat K 4 * ofNat K 2 := by rw [← ofNat_mul]
            rw [h8e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h4), ← ofNat_mul]
          exact False.elim (h2le (by rw [hL94]; exact OrderedField.le_refl _))
        · simp only [h3le, ↓reduceIte] at hEq
          by_cases h4le : L ≤ ofNat K 9 / ofNat K 2
          · simp only [h4le, ↓reduceIte] at hEq
            have heq : (ofNat K 1 / ofNat K 2) * ofNat K 9 = ofNat K 9 / ofNat K 2 := by
              rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h2), ofNat_one, mul_one]
            exact Or.inr (hEq.symm.trans heq)
          · simp only [h4le, ↓reduceIte] at hEq
            by_cases h5le : L ≤ ofNat K 5
            · simp only [h5le, ↓reduceIte] at hEq
              rw [right_distrib_sub, ← ofNat_mul] at hEq
              have h8L : ofNat K 8 * L = ofNat K 36 := by
                rw [← h9sub1]
                apply add_right_cancel (c := L)
                rw [sub_add_cancel]
                apply add_right_cancel (c := ofNat K 36)
                have hr : L * ofNat K 9 - ofNat K 36 + ofNat K 36 = L * ofNat K 9 := sub_add_cancel _ _
                calc
                  L * ofNat K 9 + ofNat K 36 = (L * ofNat K 9 - ofNat K 36 + ofNat K 36) + ofNat K 36 := by rw [hr]
                  _ = L + ofNat K 36 + ofNat K 36 := by rw [hEq]
                  _ = ofNat K 36 + L + ofNat K 36 := by ac_rfl
              have hL92 : L = ofNat K 9 / ofNat K 2 := by
                apply mul_right_cancel (ne_of_gt h8)
                rw [OrderedField.mul_comm L (ofNat K 8), h8L]
                have h8e : ofNat K 8 = ofNat K 2 * ofNat K 4 := by rw [← ofNat_mul]
                rw [h8e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h2), ← ofNat_mul]
              exact False.elim (h4le (by rw [hL92]; exact OrderedField.le_refl _))
            · simp only [h5le, ↓reduceIte] at hEq
              by_cases h6le : L ≤ ofNat K 7
              · simp only [h6le, ↓reduceIte] at hEq
                rw [ofNat_one, OrderedField.one_mul] at hEq
                have h9le7 : ofNat K 9 ≤ ofNat K 7 := by rwa [hEq]
                exact False.elim (not_le_of_lt (ofNat_lt_of_lt (K := K) (by omega : 7 < 9)) h9le7)
              · simp only [h6le, ↓reduceIte] at hEq
                rw [right_distrib_sub, ← ofNat_mul] at hEq
                have h8L : ofNat K 8 * L = ofNat K 54 := by
                  rw [← h9sub1]
                  apply add_right_cancel (c := L)
                  rw [sub_add_cancel]
                  apply add_right_cancel (c := ofNat K 54)
                  have hr : L * ofNat K 9 - ofNat K 54 + ofNat K 54 = L * ofNat K 9 := sub_add_cancel _ _
                  calc
                    L * ofNat K 9 + ofNat K 54 = (L * ofNat K 9 - ofNat K 54 + ofNat K 54) + ofNat K 54 := by rw [hr]
                    _ = L + ofNat K 54 + ofNat K 54 := by rw [hEq]
                    _ = ofNat K 54 + L + ofNat K 54 := by ac_rfl
                have h56 : ofNat K 56 < ofNat K 8 * L := by
                  have h7L : ofNat K 7 < L := lt_of_not_le h6le
                  have hm := OrderedField.mul_pos h8 (sub_pos.mpr h7L)
                  rw [left_distrib_sub, ← ofNat_mul] at hm
                  exact sub_pos.mp hm
                rw [h8L] at h56
                exact False.elim (not_le_of_lt h56 (ofNat_le_of_le (by omega)))
  · rintro (rfl | rfl)
    · exact continuous_e2m1_minimax_attain.1
    · exact continuous_e2m1_minimax_attain.2

/-- General discrete scale-lattice covering lemma: if positive hardware scales `s : Nat → K`
    satisfy adjacent step bound `s (i + 1) ≤ r * s i` on `[lo, hi]` with `wLo * r = wHi`,
    then every peak `M ∈ [wLo * s lo, wHi * s hi]` admits an actual hardware code `c ∈ [lo, hi]`
    with `wLo ≤ M / s c ≤ wHi`. -/
private theorem scale_lattice_covers_window (s : Nat → K) (lo hi : Nat) (wLo wHi r M : K)
    (hlo : lo ≤ hi) (hwLo : 0 ≤ wLo) (hr_eq : wLo * r = wHi)
    (hpos : ∀ i, lo ≤ i → i ≤ hi → 0 < s i)
    (hstep : ∀ i, lo ≤ i → i < hi → s (i + 1) ≤ r * s i)
    (hM_lo : wLo * s lo ≤ M) (hM_hi : M ≤ wHi * s hi) :
    ∃ c : Nat, lo ≤ c ∧ c ≤ hi ∧ wLo ≤ M / s c ∧ M / s c ≤ wHi := by
  induction hi with
  | zero =>
    have hlo0 : lo = 0 := by omega
    subst hlo0
    have hs0 := hpos 0 (Nat.le_refl 0) (Nat.le_refl 0)
    exact ⟨0, Nat.le_refl 0, Nat.le_refl 0, (le_div_iff_pos hs0).mpr hM_lo, (div_le_iff_pos hs0).mpr hM_hi⟩
  | succ k ih =>
    by_cases hEq : lo = k + 1
    · subst hEq
      have hsk := hpos (k + 1) (Nat.le_refl _) (Nat.le_refl _)
      exact ⟨k + 1, Nat.le_refl _, Nat.le_refl _,
             (le_div_iff_pos hsk).mpr hM_lo, (div_le_iff_pos hsk).mpr hM_hi⟩
    · have hlo_k : lo ≤ k := by omega
      by_cases hM_k : M ≤ wHi * s k
      · obtain ⟨c, hc1, hc2, h1, h2⟩ := ih hlo_k
          (fun i hi1 hi2 => hpos i hi1 (by omega))
          (fun i hi1 hi2 => hstep i hi1 (by omega))
          hM_k
        exact ⟨c, hc1, by omega, h1, h2⟩
      · have hgt : wHi * s k < M := lt_of_not_le hM_k
        have hstep_k : s (k + 1) ≤ r * s k := hstep k hlo_k (by omega)
        have hlo_next : wLo * s (k + 1) ≤ M := by
          have hm := mul_le_mul_of_nonneg_left hstep_k hwLo
          rw [← OrderedField.mul_assoc, hr_eq] at hm
          exact OrderedField.le_trans hm (le_of_lt hgt)
        have hsk1 := hpos (k + 1) hlo (Nat.le_refl _)
        exact ⟨k + 1, hlo, Nat.le_refl _,
               (le_div_iff_pos hsk1).mpr hlo_next, (div_le_iff_pos hsk1).mpr hM_hi⟩

/-- **Theorem 3d (End-to-End Blackwell `NVFP4` Hardware Covering & Pointwise `9/73` Guarantee)**:
    For EVERY peak `M` in the normal `FP8 E4M3FN` operating range
    `[(73/18) * s(8), (73/16) * s(126)]`, there exists a real hardware `FP8 E4M3FN` scale code
    `c ∈ [8, 126]` such that `73/18 ≤ M / s(c) ≤ 73/16`, `phiE2M1 (M / s(c)) ≤ 9/73`, AND EVERY
    coordinate `x` with `|x| ≤ M` satisfies the exact hardware quantization bound
    `|s(c) * qE2M1 (x / s(c)) - x| ≤ (9/73) * M`! -/
theorem e4m3fn_normal_peak_admits_optimal_window {M : K}
    (hM_lo : (ofNat K 73 / ofNat K 18) * (e4m3fnScale 8).toField K ≤ M)
    (hM_hi : M ≤ (ofNat K 73 / ofNat K 16) * (e4m3fnScale 126).toField K) :
    ∃ c : Nat, 8 ≤ c ∧ c ≤ 126 ∧
      ofNat K 73 / ofNat K 18 ≤ M / (e4m3fnScale c).toField K ∧
      M / (e4m3fnScale c).toField K ≤ ofNat K 73 / ofNat K 16 ∧
      phiE2M1 (M / (e4m3fnScale c).toField K) ≤ ofNat K 9 / ofNat K 73 ∧
      ∀ x : K, kabs x ≤ M →
        kabs ((e4m3fnScale c).toField K * qE2M1 (x / (e4m3fnScale c).toField K) - x) ≤
          (ofNat K 9 / ofNat K 73) * M := by
  have hr_eq : (ofNat K 73 / ofNat K 18) * (ofNat K 9 / ofNat K 8) = ofNat K 73 / ofNat K 16 := by
    have h18 : ofNat K 18 ≠ 0 := ofNat_ne_zero (by omega)
    have h8 : ofNat K 8 ≠ 0 := ofNat_ne_zero (by omega)
    have h16 : (0 : K) < ofNat K 16 := ofNat_pos (by omega)
    rw [div_mul_div h18 h8, div_eq_div_iff_pos (OrderedField.mul_pos (ofNat_pos (by omega)) (ofNat_pos (by omega))) h16]
    rw [← ofNat_mul, ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
  obtain ⟨c, hc1, hc2, hlo, hhi⟩ := scale_lattice_covers_window
    (fun i => (e4m3fnScale i).toField K) 8 126
    (ofNat K 73 / ofNat K 18) (ofNat K 73 / ofNat K 16) (ofNat K 9 / ofNat K 8) M
    (by omega)
    (div_nonneg (ofNat_nonneg 73) (ofNat_pos (by omega)))
    hr_eq
    (fun i hi1 hi2 => e4m3fnScale_pos (by omega) hi2)
    (fun i hi1 hi2 => (e4m3fn_adjacent_ratio_le_9_8 hi1 hi2).2)
    hM_lo hM_hi
  have hphi := e4m3fn_optimal_window_upper hlo hhi
  have hs : (0 : K) < (e4m3fnScale c).toField K := e4m3fnScale_pos (by omega) hc2
  have hM_pos : 0 < M := lt_of_lt_of_le
    (OrderedField.mul_pos (div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega))) (e4m3fnScale_pos (by omega) (by omega)))
    hM_lo
  refine ⟨c, hc1, hc2, hlo, hhi, hphi, ?_⟩
  intro x hx
  have hblk := qE2M1_scaled_block_bound hM_pos hs hx
  exact OrderedField.le_trans hblk (mul_le_mul_of_nonneg_right hphi (le_of_lt hM_pos))

/-- **Theorem 2d (End-to-End OCP `MXFP4` Hardware Covering & Pointwise `1/5` Guarantee)**:
    For EVERY peak `M` in the full finite `OCP UE8M0` operating range
    `[(5/2) * u(0), 5 * u(254)]`, there exists a real hardware `UE8M0` scale code `c ∈ [0, 254]`
    such that `5/2 ≤ M / u(c) ≤ 5`, `phiE2M1 (M / u(c)) ≤ 1/5`, AND EVERY coordinate `x` with
    `|x| ≤ M` satisfies `|u(c) * qE2M1 (x / u(c)) - x| ≤ (1/5) * M`! -/
theorem ue8m0_normal_peak_admits_optimal_octave {M : K}
    (hM_lo : (ofNat K 5 / ofNat K 2) * (ue8m0Scale 0).toField K ≤ M)
    (hM_hi : M ≤ ofNat K 5 * (ue8m0Scale 254).toField K) :
    ∃ c : Nat, c ≤ 254 ∧
      ofNat K 5 / ofNat K 2 ≤ M / (ue8m0Scale c).toField K ∧
      M / (ue8m0Scale c).toField K ≤ ofNat K 5 ∧
      phiE2M1 (M / (ue8m0Scale c).toField K) ≤ ofNat K 1 / ofNat K 5 ∧
      ∀ x : K, kabs x ≤ M →
        kabs ((ue8m0Scale c).toField K * qE2M1 (x / (ue8m0Scale c).toField K) - x) ≤
          (ofNat K 1 / ofNat K 5) * M := by
  have hr_eq : (ofNat K 5 / ofNat K 2) * ofNat K 2 = ofNat K 5 :=
    div_mul_cancel _ (ofNat_ne_zero (by omega))
  obtain ⟨c, _, hc2, hlo, hhi⟩ := scale_lattice_covers_window
    (fun i => (ue8m0Scale i).toField K) 0 254
    (ofNat K 5 / ofNat K 2) (ofNat K 5) (ofNat K 2) M
    (by omega)
    (div_nonneg (ofNat_nonneg 5) (ofNat_pos (by omega)))
    hr_eq
    (fun _ _ _ => ue8m0Scale_pos)
    (fun i _ hi2 => by rw [ue8m0_adjacent_ratio_eq_2 hi2]; exact OrderedField.le_refl _)
    hM_lo hM_hi
  have hphi := ue8m0_optimal_octave_upper hlo hhi
  have hs : (0 : K) < (ue8m0Scale c).toField K := ue8m0Scale_pos
  have hM_pos : 0 < M := lt_of_lt_of_le
    (OrderedField.mul_pos (div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega))) ue8m0Scale_pos)
    hM_lo
  refine ⟨c, hc2, hlo, hhi, hphi, ?_⟩
  intro x hx
  have hblk := qE2M1_scaled_block_bound hM_pos hs hx
  exact OrderedField.le_trans hblk (mul_le_mul_of_nonneg_right hphi (le_of_lt hM_pos))

/-! ## Section 5: Exact Operating-Window Upper Bounds & Attainment for All Table 1 Rules -/

/-- Exact evaluation `phiE2M1 4 = 1/8` (Continuous Max-4). -/
theorem continuous_max4_exact : phiE2M1 (ofNat K 4) = ofNat K 1 / ofNat K 8 := by
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h8 : (0 : K) < ofNat K 8 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  unfold phiE2M1 maxDistE2M1
  have n1 : ¬ (ofNat K 4 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 4 (by omega) (by omega))
  have n2 : ¬ (ofNat K 4 ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 9 4 4 (by omega) (by omega))
  have n3 : ¬ (ofNat K 4 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 4 (by omega) (by omega))
  have h4le : ofNat K 4 ≤ ofNat K 9 / ofNat K 2 := ofNat_le_qr' 4 9 2 (by omega) (by omega)
  simp only [n1, n2, n3, h4le, ↓reduceIte]
  rw [div_eq_div_iff_pos h4 h8, ofNat_one, OrderedField.one_mul]
  have h8e : ofNat K 8 = ofNat K 2 * ofNat K 4 := by rw [← ofNat_mul]
  rw [h8e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h2), OrderedField.one_mul]

/-- Exact evaluation `phiE2M1 6 = 1/6` (Continuous Max-6). -/
theorem continuous_max6_exact : phiE2M1 (ofNat K 6) = ofNat K 1 / ofNat K 6 := by
  unfold phiE2M1 maxDistE2M1
  have n1 : ¬ (ofNat K 6 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 6 (by omega) (by omega))
  have n2 : ¬ (ofNat K 6 ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 9 4 6 (by omega) (by omega))
  have n3 : ¬ (ofNat K 6 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 6 (by omega) (by omega))
  have n4 : ¬ (ofNat K 6 ≤ ofNat K 9 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 9 2 6 (by omega) (by omega))
  have n5 : ¬ (ofNat K 6 ≤ ofNat K 5) := not_le_of_lt (ofNat_lt_of_lt (by omega))
  have h6le : ofNat K 6 ≤ ofNat K 7 := ofNat_le_of_le (by omega)
  simp only [n1, n2, n3, n4, n5, h6le, ↓reduceIte]

/-- Shared exact helper for windows `[lo, hi] ⊆ (5/2, 9/2]` where `phiE2M1 L = (1/2) / L`. -/
private theorem phi_on_mid_plateau {L : K}
    (hlo : ofNat K 5 / ofNat K 2 < L) (hhi : L ≤ ofNat K 9 / ofNat K 2) :
    phiE2M1 L = (ofNat K 1 / ofNat K 2) / L := by
  unfold phiE2M1 maxDistE2M1
  have n1 : ¬ (L ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt' (by omega) (by omega) (by omega)) hlo)
  have n2 : ¬ (L ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt' (by omega) (by omega) (by omega)) hlo)
  have n3 : ¬ (L ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt hlo
  simp only [n1, n2, n3, hhi, ↓reduceIte]

/-- Shared exact helper for windows `[lo, hi] ⊆ (5, 7]` where `phiE2M1 L = 1 / L`. -/
private theorem phi_on_top_plateau {L : K}
    (hlo : ofNat K 5 < L) (hhi : L ≤ ofNat K 7) :
    phiE2M1 L = ofNat K 1 / L := by
  unfold phiE2M1 maxDistE2M1
  have n1 : ¬ (L ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt_ofNat' 1 4 5 (by omega) (by omega)) hlo)
  have n2 : ¬ (L ≤ ofNat K 9 / ofNat K 4) := not_le_of_lt (lt_trans (qr_lt_ofNat' 9 4 5 (by omega) (by omega)) hlo)
  have n3 : ¬ (L ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (lt_trans (qr_lt_ofNat' 5 2 5 (by omega) (by omega)) hlo)
  have n4 : ¬ (L ≤ ofNat K 9 / ofNat K 2) := not_le_of_lt (lt_trans (qr_lt_ofNat' 9 2 5 (by omega) (by omega)) hlo)
  have n5 : ¬ (L ≤ ofNat K 5) := not_le_of_lt hlo
  simp only [n1, n2, n3, n4, n5, hhi, ↓reduceIte]

/-- **NVFP4 RNE-4 Operating Window `[34/9, 17/4]` Exact Bound `9/68`** (attained at `L = 34/9`):
    Rounding `M/4` to nearest normal `E4M3FN` scale (worst adjacent step ratio `9/8`, midpoint `17/16`)
    maps `L = M/s` into `[(17/18)*4, (17/16)*4] = [34/9, 17/4]`, with exact worst-case `phi = 9/68`. -/
theorem nvfp4_rne_max4_window_exact :
    (∀ L : K, ofNat K 34 / ofNat K 9 ≤ L → L ≤ ofNat K 17 / ofNat K 4 →
      phiE2M1 L ≤ ofNat K 9 / ofNat K 68) ∧
    phiE2M1 (ofNat K 34 / ofNat K 9) = ofNat K 9 / ofNat K 68 := by
  have h9 : (0 : K) < ofNat K 9 := ofNat_pos (by omega)
  have h68 : (0 : K) < ofNat K 68 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h349_pos : (0 : K) < ofNat K 34 / ofNat K 9 := div_pos (ofNat_pos (by omega)) h9
  have hgt : ofNat K 5 / ofNat K 2 < ofNat K 34 / ofNat K 9 := qr_lt' (by omega) (by omega) (by omega)
  have hle_top : ofNat K 17 / ofNat K 4 ≤ ofNat K 9 / ofNat K 2 := qr_le' (by omega) (by omega) (by omega)
  have heq349 : (ofNat K 1 / ofNat K 2) / (ofNat K 34 / ofNat K 9) = ofNat K 9 / ofNat K 68 := by
    rw [div_eq_div_iff_pos h349_pos h68]
    have h68e : ofNat K 68 = ofNat K 2 * ofNat K 34 := by rw [← ofNat_mul]
    rw [h68e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h2), ofNat_one, OrderedField.one_mul]
    rw [mul_div_cancel _ (ne_of_gt h9)]
  constructor
  · intro L hlo hhi
    rw [phi_on_mid_plateau (lt_of_lt_of_le hgt hlo) (OrderedField.le_trans hhi hle_top)]
    have hL : 0 < L := lt_of_lt_of_le h349_pos hlo
    rw [← heq349, div_le_div_iff_pos hL h349_pos]
    exact mul_le_mul_of_nonneg_left hlo (div_nonneg (ofNat_nonneg 1) h2)
  · rw [phi_on_mid_plateau hgt (OrderedField.le_trans (qr_le' (by omega) (by omega) (by omega)) hle_top)]
    exact heq349

/-- **NVFP4 Ceil-4 Operating Window `[32/9, 4]` Exact Bound `9/64`** (attained at `L = 32/9`):
    Rounding `M/4` upward (`ceil`) onto normal `E4M3FN` maps `L = M/s` into `[32/9, 4]`,
    with exact worst-case `phi = 9/64`. -/
theorem nvfp4_ceil_max4_window_exact :
    (∀ L : K, ofNat K 32 / ofNat K 9 ≤ L → L ≤ ofNat K 4 →
      phiE2M1 L ≤ ofNat K 9 / ofNat K 64) ∧
    phiE2M1 (ofNat K 32 / ofNat K 9) = ofNat K 9 / ofNat K 64 := by
  have h9 : (0 : K) < ofNat K 9 := ofNat_pos (by omega)
  have h64 : (0 : K) < ofNat K 64 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h329_pos : (0 : K) < ofNat K 32 / ofNat K 9 := div_pos (ofNat_pos (by omega)) h9
  have hgt : ofNat K 5 / ofNat K 2 < ofNat K 32 / ofNat K 9 := qr_lt' (by omega) (by omega) (by omega)
  have hle_top : ofNat K 4 ≤ ofNat K 9 / ofNat K 2 := ofNat_le_qr' 4 9 2 (by omega) (by omega)
  have heq329 : (ofNat K 1 / ofNat K 2) / (ofNat K 32 / ofNat K 9) = ofNat K 9 / ofNat K 64 := by
    rw [div_eq_div_iff_pos h329_pos h64]
    have h64e : ofNat K 64 = ofNat K 2 * ofNat K 32 := by rw [← ofNat_mul]
    rw [h64e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h2), ofNat_one, OrderedField.one_mul]
    rw [mul_div_cancel _ (ne_of_gt h9)]
  constructor
  · intro L hlo hhi
    rw [phi_on_mid_plateau (lt_of_lt_of_le hgt hlo) (OrderedField.le_trans hhi hle_top)]
    have hL : 0 < L := lt_of_lt_of_le h329_pos hlo
    rw [← heq329, div_le_div_iff_pos hL h329_pos]
    exact mul_le_mul_of_nonneg_left hlo (div_nonneg (ofNat_nonneg 1) h2)
  · rw [phi_on_mid_plateau hgt (OrderedField.le_trans (qr_le_ofNat' 32 9 4 (by omega) (by omega)) hle_top)]
    exact heq329

/-- **NVFP4 RNE-6 Operating Window `[17/3, 51/8]` Exact Bound `3/17`** (attained at `L = 17/3`):
    Rounding `M/6` to nearest normal `E4M3FN` scale maps `L = M/s` into
    `[(17/18)*6, (17/16)*6] = [17/3, 51/8]`, with exact worst-case `phi = 3/17`. -/
theorem nvfp4_rne_max6_window_exact :
    (∀ L : K, ofNat K 17 / ofNat K 3 ≤ L → L ≤ ofNat K 51 / ofNat K 8 →
      phiE2M1 L ≤ ofNat K 3 / ofNat K 17) ∧
    phiE2M1 (ofNat K 17 / ofNat K 3) = ofNat K 3 / ofNat K 17 := by
  have h3 : (0 : K) < ofNat K 3 := ofNat_pos (by omega)
  have h17 : (0 : K) < ofNat K 17 := ofNat_pos (by omega)
  have h173_pos : (0 : K) < ofNat K 17 / ofNat K 3 := div_pos h17 h3
  have hgt : ofNat K 5 < ofNat K 17 / ofNat K 3 := by
    rw [lt_div_iff_pos h3, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  have hle_top : ofNat K 51 / ofNat K 8 ≤ ofNat K 7 := qr_le_ofNat' 51 8 7 (by omega) (by omega)
  have heq173 : ofNat K 1 / (ofNat K 17 / ofNat K 3) = ofNat K 3 / ofNat K 17 := by
    rw [div_eq_div_iff_pos h173_pos h17, ofNat_one, OrderedField.one_mul, mul_div_cancel _ (ne_of_gt h3)]
  constructor
  · intro L hlo hhi
    rw [phi_on_top_plateau (lt_of_lt_of_le hgt hlo) (OrderedField.le_trans hhi hle_top)]
    have hL : 0 < L := lt_of_lt_of_le h173_pos hlo
    rw [← heq173, div_le_div_iff_pos hL h173_pos]
    exact mul_le_mul_of_nonneg_left hlo (ofNat_nonneg 1)
  · rw [phi_on_top_plateau hgt (OrderedField.le_trans (qr_le' (by omega) (by omega) (by omega)) hle_top)]
    exact heq173

/-- **NVFP4 Ceil-6 Operating Window `[16/3, 6]` Exact Bound `3/16`** (attained at `L = 16/3`):
    Rounding `M/6` upward (`ceil`) onto normal `E4M3FN` maps `L = M/s` into `[16/3, 6]`,
    with exact worst-case `phi = 3/16`. -/
theorem nvfp4_ceil_max6_window_exact :
    (∀ L : K, ofNat K 16 / ofNat K 3 ≤ L → L ≤ ofNat K 6 →
      phiE2M1 L ≤ ofNat K 3 / ofNat K 16) ∧
    phiE2M1 (ofNat K 16 / ofNat K 3) = ofNat K 3 / ofNat K 16 := by
  have h3 : (0 : K) < ofNat K 3 := ofNat_pos (by omega)
  have h16 : (0 : K) < ofNat K 16 := ofNat_pos (by omega)
  have h163_pos : (0 : K) < ofNat K 16 / ofNat K 3 := div_pos h16 h3
  have hgt : ofNat K 5 < ofNat K 16 / ofNat K 3 := by
    rw [lt_div_iff_pos h3, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  have hle_top : ofNat K 6 ≤ ofNat K 7 := ofNat_le_of_le (by omega)
  have heq163 : ofNat K 1 / (ofNat K 16 / ofNat K 3) = ofNat K 3 / ofNat K 16 := by
    rw [div_eq_div_iff_pos h163_pos h16, ofNat_one, OrderedField.one_mul, mul_div_cancel _ (ne_of_gt h3)]
  constructor
  · intro L hlo hhi
    rw [phi_on_top_plateau (lt_of_lt_of_le hgt hlo) (OrderedField.le_trans hhi hle_top)]
    have hL : 0 < L := lt_of_lt_of_le h163_pos hlo
    rw [← heq163, div_le_div_iff_pos hL h163_pos]
    exact mul_le_mul_of_nonneg_left hlo (ofNat_nonneg 1)
  · rw [phi_on_top_plateau hgt (OrderedField.le_trans (qr_le_ofNat' 16 3 6 (by omega) (by omega)) hle_top)]
    exact heq163

/-! ## Section 6: Formal Certification of the `ℓ_∞`-Guarded `QuadAnchor` Selector -/

/-- Exact ordered-field maximum `max(a, b)`. -/
noncomputable def kmax (a b : K) : K := if a ≤ b then b else a

private theorem kmax_le_iff {a b c : K} : kmax a b ≤ c ↔ a ≤ c ∧ b ≤ c := by
  unfold kmax
  split
  · rename_i hab
    exact ⟨fun h => ⟨OrderedField.le_trans hab h, h⟩, fun ⟨_, h⟩ => h⟩
  · rename_i hnot
    have hba : b ≤ a := le_of_lt (lt_of_not_le hnot)
    exact ⟨fun h => ⟨h, OrderedField.le_trans hba h⟩, fun ⟨h, _⟩ => h⟩

private theorem le_kmax_left (a b : K) : a ≤ kmax a b := by
  unfold kmax; split
  · assumption
  · exact OrderedField.le_refl a

private theorem le_kmax_right (a b : K) : b ≤ kmax a b := by
  unfold kmax; split
  · exact OrderedField.le_refl b
  · rename_i hnot; exact le_of_lt (lt_of_not_le hnot)

/-- Exact blockwise maximum absolute quantization error `max_{x ∈ xs} |s * qE2M1 (x / s) - x|`. -/
noncomputable def blockMaxErr (s : K) : List K → K
  | [] => 0
  | x :: xs => kmax (kabs (s * qE2M1 (x / s) - x)) (blockMaxErr s xs)

/-- Exact blockwise sum of squared quantization errors `∑_{x ∈ xs} (s * qE2M1 (x / s) - x)^2`
    (minimizing `blockSumSqErr` is identical to minimizing MSE on any fixed block `xs`). -/
noncomputable def blockSumSqErr (s : K) : List K → K
  | [] => 0
  | x :: xs =>
    let d := s * qE2M1 (x / s) - x
    d * d + blockSumSqErr s xs

/-- Pointwise bound implies blockwise `blockMaxErr` bound. -/
theorem blockMaxErr_le_of_forall {s B : K} {xs : List K} (hB : 0 ≤ B)
    (hall : ∀ x ∈ xs, kabs (s * qE2M1 (x / s) - x) ≤ B) :
    blockMaxErr s xs ≤ B := by
  induction xs with
  | nil => exact hB
  | cons x rest ih =>
    unfold blockMaxErr
    rw [kmax_le_iff]
    exact ⟨hall x (by simp), ih (fun y hy => hall y (by simp [hy]))⟩

/-- Every element in `xs` has quantization error bounded by `blockMaxErr s xs`. -/
theorem forall_le_blockMaxErr {s : K} {xs : List K} :
    ∀ x ∈ xs, kabs (s * qE2M1 (x / s) - x) ≤ blockMaxErr s xs := by
  induction xs with
  | nil => intro x hx; cases hx
  | cons y rest ih =>
    intro x hx
    unfold blockMaxErr
    rcases List.mem_cons.mp hx with rfl | hmem
    · exact le_kmax_left _ _
    · exact OrderedField.le_trans (ih x hmem) (le_kmax_right _ _)

/-- Tail-recursive `ℓ_∞`-guarded MSE-minimizing candidate selector: keeps only candidates
    satisfying `blockMaxErr s xs ≤ budget`, choosing the minimum `blockSumSqErr`. -/
noncomputable def selectGuardedAux (budget : K) (xs : List K) (bestS bestErr : K) : List K → K
  | [] => bestS
  | s :: rest =>
    if blockMaxErr s xs ≤ budget then
      let e := blockSumSqErr s xs
      if e < bestErr then selectGuardedAux budget xs s e rest
      else selectGuardedAux budget xs bestS bestErr rest
    else
      selectGuardedAux budget xs bestS bestErr rest

/-- **`ℓ_∞`-Guarded `QuadAnchor` Selector**: initialized at certified minimax anchor `sMinimax`,
    evaluates every candidate scale in `cands`, filters strictly to feasible candidates satisfying
    `blockMaxErr s xs ≤ budget`, and returns the feasible candidate with minimum squared error. -/
noncomputable def selectGuardedScale (budget sMinimax : K) (xs cands : List K) : K :=
  selectGuardedAux budget xs sMinimax (blockSumSqErr sMinimax xs) cands

private theorem selectGuardedAux_inv (budget : K) (xs : List K) :
    ∀ (cands : List K) (bestS bestErr : K),
      bestErr = blockSumSqErr bestS xs →
      blockMaxErr bestS xs ≤ budget →
      let sSel := selectGuardedAux budget xs bestS bestErr cands
      (sSel = bestS ∨ sSel ∈ cands) ∧
      blockMaxErr sSel xs ≤ budget ∧
      blockSumSqErr sSel xs ≤ blockSumSqErr bestS xs ∧
      (∀ s ∈ cands, blockMaxErr s xs ≤ budget → blockSumSqErr sSel xs ≤ blockSumSqErr s xs) := by
  intro cands
  induction cands with
  | nil =>
    intro bestS bestErr _ hmax
    exact ⟨Or.inl rfl, hmax, OrderedField.le_refl _, fun _ hs _ => by cases hs⟩
  | cons c rest ih =>
    intro bestS bestErr hEq hmax
    unfold selectGuardedAux
    by_cases hfeas : blockMaxErr c xs ≤ budget
    · simp only [hfeas, ↓reduceIte]
      by_cases hlt : blockSumSqErr c xs < bestErr
      · simp only [hlt, ↓reduceIte]
        have ⟨hmem, hres_max, hres_le_c, hres_rest⟩ := ih c (blockSumSqErr c xs) rfl hfeas
        refine ⟨?_, hres_max, ?_, ?_⟩
        · rcases hmem with hEqS | hr
          · exact Or.inr (by rw [hEqS]; simp)
          · exact Or.inr (by simp [hr])
        · rw [hEq] at hlt
          exact OrderedField.le_trans hres_le_c (le_of_lt hlt)
        · intro s hs hsf
          rcases List.mem_cons.mp hs with hsc | hsr
          · rw [hsc]; exact hres_le_c
          · exact hres_rest s hsr hsf
      · simp only [hlt, ↓reduceIte]
        have ⟨hmem, hres_max, hres_le_b, hres_rest⟩ := ih bestS bestErr hEq hmax
        refine ⟨?_, hres_max, hres_le_b, ?_⟩
        · rcases hmem with hEqS | hr
          · exact Or.inl hEqS
          · exact Or.inr (by simp [hr])
        · intro s hs hsf
          rcases List.mem_cons.mp hs with hsc | hsr
          · rw [hsc]
            have hbe : blockSumSqErr bestS xs ≤ blockSumSqErr c xs := by
              rw [← hEq]; exact le_of_not_lt hlt
            exact OrderedField.le_trans hres_le_b hbe
          · exact hres_rest s hsr hsf
    · simp only [hfeas, ↓reduceIte]
      have ⟨hmem, hres_max, hres_le_b, hres_rest⟩ := ih bestS bestErr hEq hmax
      refine ⟨?_, hres_max, hres_le_b, ?_⟩
      · rcases hmem with hEqS | hr
        · exact Or.inl hEqS
        · exact Or.inr (by simp [hr])
      · intro s hs hsf
        rcases List.mem_cons.mp hs with hsc | hsr
        · rw [hsc] at hsf; exact False.elim (hfeas hsf)
        · exact hres_rest s hsr hsf

/-- **Theorem 5 (Soundness & Exact MSE Dominance of the `ℓ_∞`-Guarded `QuadAnchor` Selector)**:
    For EVERY block `xs : List K` whose peak `M` lies in the normal `FP8 E4M3FN` domain
    `[(73/18)*s(8), (73/16)*s(126)]` (`∀ x ∈ xs, |x| ≤ M`), and EVERY finite candidate scale list
    `cands : List K`:
    there exists a real hardware `FP8 E4M3FN` minimax scale code `c* ∈ [8, 126]`
    (`s* := (e4m3fnScale c*).toField K`) such that `sSel := selectGuardedScale ((9/73)*M) s* xs cands`
    simultaneously satisfies:
    1. **Hardware Pool Membership:** `sSel = s* ∨ sSel ∈ cands`.
    2. **Certified `9/73` Worst-Case Guarantee:** `blockMaxErr sSel xs ≤ (9/73) * M` and every
       coordinate `x ∈ xs` satisfies `|sSel * qE2M1 (x / sSel) - x| ≤ (9/73) * M`.
    3. **Never Worse MSE than Pure Minimax:** `blockSumSqErr sSel xs ≤ blockSumSqErr s* xs`.
    4. **Optimal MSE Among All Feasible Candidates:** for every `s ∈ cands` satisfying
       `blockMaxErr s xs ≤ (9/73) * M`, `blockSumSqErr sSel xs ≤ blockSumSqErr s xs`. -/
theorem quad_anchor_guarded_selector_sound {M : K} {xs cands : List K}
    (hM_lo : (ofNat K 73 / ofNat K 18) * (e4m3fnScale 8).toField K ≤ M)
    (hM_hi : M ≤ (ofNat K 73 / ofNat K 16) * (e4m3fnScale 126).toField K)
    (hxs : ∀ x ∈ xs, kabs x ≤ M) :
    ∃ c : Nat, 8 ≤ c ∧ c ≤ 126 ∧
      let sMinimax := (e4m3fnScale c).toField K
      let budget := (ofNat K 9 / ofNat K 73) * M
      let sSel := selectGuardedScale budget sMinimax xs cands
      (sSel = sMinimax ∨ sSel ∈ cands) ∧
      blockMaxErr sSel xs ≤ budget ∧
      (∀ x ∈ xs, kabs (sSel * qE2M1 (x / sSel) - x) ≤ budget) ∧
      blockSumSqErr sSel xs ≤ blockSumSqErr sMinimax xs ∧
      (∀ s ∈ cands, blockMaxErr s xs ≤ budget →
        blockSumSqErr sSel xs ≤ blockSumSqErr s xs) := by
  obtain ⟨c, hc1, hc2, _, _, _, hpt⟩ := e4m3fn_normal_peak_admits_optimal_window hM_lo hM_hi
  have hM_pos : 0 < M := lt_of_lt_of_le
    (OrderedField.mul_pos (div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega)))
      (e4m3fnScale_pos (c := 8) (by omega) (by omega)))
    hM_lo
  have hbud_nonneg : 0 ≤ (ofNat K 9 / ofNat K 73) * M := by
    have h0 := mul_le_mul_of_nonneg_right
      (div_nonneg (ofNat_nonneg 9) (ofNat_pos (n := 73) (by omega))) (le_of_lt hM_pos)
    rwa [zero_mul] at h0
  have hmm_max : blockMaxErr ((e4m3fnScale c).toField K) xs ≤ (ofNat K 9 / ofNat K 73) * M :=
    blockMaxErr_le_of_forall hbud_nonneg (fun x hx => hpt x (hxs x hx))
  have ⟨hmem, hsel_max, hsel_mm, hsel_all⟩ :=
    selectGuardedAux_inv ((ofNat K 9 / ofNat K 73) * M) xs cands
      ((e4m3fnScale c).toField K) (blockSumSqErr ((e4m3fnScale c).toField K) xs) rfl hmm_max
  refine ⟨c, hc1, hc2, hmem, hsel_max, ?_, hsel_mm, hsel_all⟩
  intro x hx
  exact OrderedField.le_trans (forall_le_blockMaxErr x hx) hsel_max

/-- **Theorem 5b (Necessity of the `ℓ_∞` Guard — Explicit Counterexample Separation Witness)**:
    On the concrete 16-element block `xs = [7, 3, ..., 3]` (`M = 7`, normal `E4M3FN` domain) with
    hardware scales `s_clip = 1` (`e4m3fnScale 56`, anchor `L = 7`) and `s_mm = 13/8`
    (`e4m3fnScale 61`, minimax `ceil(7 / (73/16))`):
    1. Unconstrained MSE selection strictly prefers `s_clip = 1` (`SSE = 1 < 19/16 = SSE(s_mm)`),
    2. YET `s_clip = 1` STRICTLY VIOLATES the `9/73` bound (`blockMaxErr = 1 > (9/73) * 7 = 63/73`),
    3. WHILE `selectGuardedScale ((9/73)*7) s_mm xs [s_clip, s_mm]` rejects `s_clip`, selects
       `s_mm = 13/8`, and achieves `blockMaxErr = 1/2 ≤ (9/73) * 7`! -/
theorem quad_anchor_guard_necessary_witness :
    let xs : List K := ofNat K 7 :: List.replicate 15 (ofNat K 3)
    let sClip : K := (e4m3fnScale 56).toField K
    let sMm : K := (e4m3fnScale 61).toField K
    let budget : K := (ofNat K 9 / ofNat K 73) * ofNat K 7
    blockSumSqErr sClip xs < blockSumSqErr sMm xs ∧
    budget < blockMaxErr sClip xs ∧
    selectGuardedScale budget sMm xs [sClip, sMm] = sMm ∧
    blockMaxErr (selectGuardedScale budget sMm xs [sClip, sMm]) xs ≤ budget := by
  have hs56 : (e4m3fnScale 56).toField K = ofNat K 1 := by
    have h := QRat.eqB_sound (K := K) (by decide : QRat.eqB (e4m3fnScale 56) (QRat.ofInt 1) = true)
    rwa [QRat.toField_ofInt] at h
  have hs61 : (e4m3fnScale 61).toField K = ofNat K 13 / ofNat K 8 := by
    have h := QRat.eqB_sound (K := K) (by decide : QRat.eqB (e4m3fnScale 61) (QRat.mkNorm 13 8 (by omega)) = true)
    rwa [QRat.mkNorm_toField] at h
  have h8 : (0 : K) < ofNat K 8 := ofNat_pos (by omega)
  have h13 : (0 : K) < ofNat K 13 := ofNat_pos (by omega)
  have h16 : (0 : K) < ofNat K 16 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h73 : (0 : K) < ofNat K 73 := ofNat_pos (by omega)
  have h138 : (0 : K) < ofNat K 13 / ofNat K 8 := div_pos h13 h8
  -- Evaluate qE2M1 at the 4 relevant points: 7, 3, 56/13, 24/13
  have hq7 : qE2M1 (ofNat K 7 / ofNat K 1) = ofNat K 6 := by
    rw [ofNat_one, div_one]; unfold qE2M1 qE2M1Pos
    have h07 : (0 : K) ≤ ofNat K 7 := ofNat_nonneg 7
    have n1 : ¬ (ofNat K 7 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 7 (by omega) (by omega))
    have n2 : ¬ (ofNat K 7 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 3 4 7 (by omega) (by omega)))
    have n3 : ¬ (ofNat K 7 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 5 4 7 (by omega) (by omega))
    have n4 : ¬ (ofNat K 7 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 4 7 (by omega) (by omega)))
    have n5 : ¬ (ofNat K 7 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 7 (by omega) (by omega))
    have n6 : ¬ (ofNat K 7 < ofNat K 7 / ofNat K 2) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 2 7 (by omega) (by omega)))
    have n7 : ¬ (ofNat K 7 ≤ ofNat K 5) := not_le_of_lt (ofNat_lt_of_lt (by omega))
    simp only [h07, n1, n2, n3, n4, n5, n6, n7, ↓reduceIte]
  have hq3 : qE2M1 (ofNat K 3 / ofNat K 1) = ofNat K 3 := by
    rw [ofNat_one, div_one]; unfold qE2M1 qE2M1Pos
    have h03 : (0 : K) ≤ ofNat K 3 := ofNat_nonneg 3
    have n1 : ¬ (ofNat K 3 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 3 (by omega) (by omega))
    have n2 : ¬ (ofNat K 3 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 3 4 3 (by omega) (by omega)))
    have n3 : ¬ (ofNat K 3 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 5 4 3 (by omega) (by omega))
    have n4 : ¬ (ofNat K 3 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 4 3 (by omega) (by omega)))
    have n5 : ¬ (ofNat K 3 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 3 (by omega) (by omega))
    have hlt6 : ofNat K 3 < ofNat K 7 / ofNat K 2 := by
      rw [lt_div_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
    simp only [h03, n1, n2, n3, n4, n5, hlt6, ↓reduceIte]
  have hdiv7 : ofNat K 7 / (ofNat K 13 / ofNat K 8) = ofNat K 56 / ofNat K 13 := by
    rw [div_eq_div_iff_pos h138 h13]
    apply mul_right_cancel (ne_of_gt h8)
    have hR : ofNat K 56 * (ofNat K 13 / ofNat K 8) * ofNat K 8 =
              ofNat K 56 * ((ofNat K 13 / ofNat K 8) * ofNat K 8) := by ac_rfl
    rw [hR, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
  have hdiv3 : ofNat K 3 / (ofNat K 13 / ofNat K 8) = ofNat K 24 / ofNat K 13 := by
    rw [div_eq_div_iff_pos h138 h13]
    apply mul_right_cancel (ne_of_gt h8)
    have hR : ofNat K 24 * (ofNat K 13 / ofNat K 8) * ofNat K 8 =
              ofNat K 24 * ((ofNat K 13 / ofNat K 8) * ofNat K 8) := by ac_rfl
    rw [hR, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
  have hq56 : qE2M1 (ofNat K 56 / ofNat K 13) = ofNat K 4 := by
    unfold qE2M1 qE2M1Pos
    have h0 : (0 : K) ≤ ofNat K 56 / ofNat K 13 := div_nonneg (ofNat_nonneg 56) h13
    have n1 : ¬ (ofNat K 56 / ofNat K 13 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 56 / ofNat K 13 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n3 : ¬ (ofNat K 56 / ofNat K 13 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n4 : ¬ (ofNat K 56 / ofNat K 13 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n5 : ¬ (ofNat K 56 / ofNat K 13 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n6 : ¬ (ofNat K 56 / ofNat K 13 < ofNat K 7 / ofNat K 2) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have hle7 : ofNat K 56 / ofNat K 13 ≤ ofNat K 5 := qr_le_ofNat' 56 13 5 (by omega) (by omega)
    simp only [h0, n1, n2, n3, n4, n5, n6, hle7, ↓reduceIte]
  have hq24 : qE2M1 (ofNat K 24 / ofNat K 13) = ofNat K 2 := by
    unfold qE2M1 qE2M1Pos
    have h0 : (0 : K) ≤ ofNat K 24 / ofNat K 13 := div_nonneg (ofNat_nonneg 24) h13
    have n1 : ¬ (ofNat K 24 / ofNat K 13 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 24 / ofNat K 13 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n3 : ¬ (ofNat K 24 / ofNat K 13 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n4 : ¬ (ofNat K 24 / ofNat K 13 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have hle5 : ofNat K 24 / ofNat K 13 ≤ ofNat K 5 / ofNat K 2 := qr_le' (by omega) (by omega) (by omega)
    simp only [h0, n1, n2, n3, n4, hle5, ↓reduceIte]
  -- Exact coordinate residuals for sClip = 1 and sMm = 13/8
  have hd_clip7 : ofNat K 1 * qE2M1 (ofNat K 7 / ofNat K 1) - ofNat K 7 = -(ofNat K 1) := by
    rw [hq7, ofNat_one, OrderedField.one_mul]
    have h7e : ofNat K 7 = ofNat K 6 + ofNat K 1 := by rw [← ofNat_add]
    rw [h7e, OrderedField.sub_eq_add_neg, neg_add]
    have hc : ofNat K 6 + (-(ofNat K 6) + -(ofNat K 1)) = -(ofNat K 1) + (ofNat K 6 + -(ofNat K 6)) := by ac_rfl
    rw [hc, OrderedField.add_neg_cancel, add_zero, ofNat_one]
  have hd_clip3 : ofNat K 1 * qE2M1 (ofNat K 3 / ofNat K 1) - ofNat K 3 = 0 := by
    rw [hq3, ofNat_one, OrderedField.one_mul, sub_self]
  have hd_mm7 : (ofNat K 13 / ofNat K 8) * qE2M1 (ofNat K 7 / (ofNat K 13 / ofNat K 8)) - ofNat K 7 =
                -(ofNat K 1 / ofNat K 2) := by
    rw [hdiv7, hq56]
    apply mul_right_cancel (ne_of_gt h2)
    rw [right_distrib_sub, neg_mul, div_mul_cancel _ (ne_of_gt h2)]
    have h132 : (ofNat K 13 / ofNat K 8) * ofNat K 4 * ofNat K 2 = ofNat K 13 := by
      have h8e : ofNat K 8 = ofNat K 4 * ofNat K 2 := by rw [← ofNat_mul]
      rw [OrderedField.mul_assoc, ← h8e, div_mul_cancel _ (ne_of_gt h8)]
    rw [h132, ← ofNat_mul]
    have h14e : ofNat K 14 = ofNat K 13 + ofNat K 1 := by rw [← ofNat_add]
    rw [h14e, OrderedField.sub_eq_add_neg, neg_add]
    have hc : ofNat K 13 + (-(ofNat K 13) + -(ofNat K 1)) = -(ofNat K 1) + (ofNat K 13 + -(ofNat K 13)) := by ac_rfl
    rw [hc, OrderedField.add_neg_cancel, add_zero]
  have hd_mm3 : (ofNat K 13 / ofNat K 8) * qE2M1 (ofNat K 3 / (ofNat K 13 / ofNat K 8)) - ofNat K 3 =
                ofNat K 1 / ofNat K 4 := by
    rw [hdiv3, hq24]
    apply mul_right_cancel (ne_of_gt h4)
    rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h4)]
    have h134 : (ofNat K 13 / ofNat K 8) * ofNat K 2 * ofNat K 4 = ofNat K 13 := by
      have h8e : ofNat K 8 = ofNat K 2 * ofNat K 4 := by rw [← ofNat_mul]
      rw [OrderedField.mul_assoc, ← h8e, div_mul_cancel _ (ne_of_gt h8)]
    rw [h134, ← ofNat_mul]
    have h13e : ofNat K 1 + ofNat K 12 = ofNat K 13 := by rw [← ofNat_add]
    rw [← h13e, add_sub_cancel]
  -- Evaluate replicate sums & maxima cleanly by structural induction on n
  have hrep_sse : ∀ (s a d : K) (n : Nat),
      s * qE2M1 (a / s) - a = d →
      blockSumSqErr s (List.replicate n a) = ofNat K n * (d * d) := by
    intro s a d n hd
    induction n with
    | zero => simp [blockSumSqErr, ofNat_zero, zero_mul]
    | succ k ih =>
      simp only [List.replicate_succ, blockSumSqErr, hd, ih]
      have hk1 : ofNat K (k + 1) = ofNat K 1 + ofNat K k := by rw [← ofNat_add]; congr 1; omega
      rw [hk1, right_distrib, ofNat_one, OrderedField.one_mul]
  have hrep_max : ∀ (s a : K) (r : K) (n : Nat),
      0 ≤ r → kabs (s * qE2M1 (a / s) - a) = r →
      blockMaxErr s (List.replicate (n + 1) a) = r := by
    intro s a r n hr hd
    induction n with
    | zero =>
      simp only [List.replicate_succ, List.replicate_zero, blockMaxErr, hd]
      unfold kmax
      by_cases h0 : r ≤ 0
      · have hr0 : r = 0 := OrderedField.le_antisymm h0 hr
        simp [hr0]
      · simp [h0]
    | succ k ih =>
      simp only [List.replicate_succ, blockMaxErr, hd] at ih ⊢
      rw [ih]; unfold kmax; simp [OrderedField.le_refl]
  -- Compute exact SSEs and blockMaxErrs on xs = 7 :: replicate 15 3
  have hsse_clip : blockSumSqErr (ofNat K 1) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) = ofNat K 1 := by
    unfold blockSumSqErr; dsimp only
    rw [hd_clip7, hrep_sse _ _ _ 15 hd_clip3, mul_zero, mul_zero, add_zero, neg_mul_neg, ofNat_one, mul_one]
  have hsse_mm : blockSumSqErr (ofNat K 13 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) =
                 ofNat K 19 / ofNat K 16 := by
    unfold blockSumSqErr; dsimp only
    rw [hd_mm7, hrep_sse _ _ _ 15 hd_mm3, neg_mul_neg, div_mul_div (ne_of_gt h2) (ne_of_gt h2),
        div_mul_div (ne_of_gt h4) (ne_of_gt h4), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
    change ofNat K 1 / ofNat K 4 + ofNat K 15 * (ofNat K 1 / ofNat K 16) = ofNat K 19 / ofNat K 16
    rw [mul_div_assoc _ _ (ne_of_gt h16), ← ofNat_mul]
    have h14 : ofNat K 1 / ofNat K 4 = ofNat K 4 / ofNat K 16 := by
      rw [div_eq_div_iff_pos h4 h16, ← ofNat_mul, ← ofNat_mul]
    rw [h14, div_add_div_same _ _ (ne_of_gt h16), ← ofNat_add]
  have hmax_clip : blockMaxErr (ofNat K 1) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) = ofNat K 1 := by
    unfold blockMaxErr
    rw [hd_clip7, kabs_neg, kabs_of_nonneg (ofNat_nonneg 1)]
    have h0 : blockMaxErr (ofNat K 1) (List.replicate 15 (ofNat K 3)) = 0 := by
      exact hrep_max _ _ 0 14 (OrderedField.le_refl 0) (by rw [hd_clip3, kabs_of_nonneg (OrderedField.le_refl 0)])
    rw [h0]; unfold kmax
    have nle : ¬ (ofNat K 1 ≤ (0 : K)) := not_le_of_lt (ofNat_pos (by omega))
    simp [nle]
  have hmax_mm : blockMaxErr (ofNat K 13 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) =
                 ofNat K 1 / ofNat K 2 := by
    unfold blockMaxErr
    rw [hd_mm7, kabs_neg, kabs_of_nonneg (div_nonneg (ofNat_nonneg 1) h2)]
    have h14r : blockMaxErr (ofNat K 13 / ofNat K 8) (List.replicate 15 (ofNat K 3)) = ofNat K 1 / ofNat K 4 := by
      exact hrep_max _ _ (ofNat K 1 / ofNat K 4) 14 (div_nonneg (ofNat_nonneg 1) h4)
        (by rw [hd_mm3, kabs_of_nonneg (div_nonneg (ofNat_nonneg 1) h4)])
    rw [h14r]; unfold kmax
    have nle : ¬ (ofNat K 1 / ofNat K 2 ≤ ofNat K 1 / ofNat K 4) :=
      not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    simp [nle]
  have hbud_eq : (ofNat K 9 / ofNat K 73) * ofNat K 7 = ofNat K 63 / ofNat K 73 := by
    rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h73), ← ofNat_mul]
  have hbud_lt1 : ofNat K 63 / ofNat K 73 < ofNat K 1 := qr_lt_ofNat' 63 73 1 (by omega) (by omega)
  have h12_le_bud : ofNat K 1 / ofNat K 2 ≤ ofNat K 63 / ofNat K 73 := qr_le' (by omega) (by omega) (by omega)
  dsimp only
  rw [hs56, hs61, hbud_eq]
  have hsel_eq : selectGuardedScale (ofNat K 63 / ofNat K 73) (ofNat K 13 / ofNat K 8)
                   (ofNat K 7 :: List.replicate 15 (ofNat K 3))
                   [ofNat K 1, ofNat K 13 / ofNat K 8] = ofNat K 13 / ofNat K 8 := by
    unfold selectGuardedScale selectGuardedAux
    have nfeas : ¬ (blockMaxErr (ofNat K 1) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) ≤ ofNat K 63 / ofNat K 73) := by
      rw [hmax_clip]; exact not_le_of_lt hbud_lt1
    have hfeas_mm : blockMaxErr (ofNat K 13 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) ≤ ofNat K 63 / ofNat K 73 := by
      rw [hmax_mm]; exact h12_le_bud
    simp only [nfeas, ↓reduceIte]
    unfold selectGuardedAux
    simp only [hfeas_mm, lt_irrefl, ↓reduceIte]
    rfl
  refine ⟨?_, ?_, hsel_eq, ?_⟩
  · rw [hsse_clip, hsse_mm]
    rw [lt_div_iff_pos h16, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  · rw [hmax_clip]; exact hbud_lt1
  · rw [hsel_eq, hmax_mm]; exact h12_le_bud

/-- **Theorem 5c (Necessity of the `ℓ_∞` Guard on the FULL Real 4-Anchor Hardware Pool)**:
    On the concrete 16-element block `xs = [7, 3, ..., 3]` (`M = 7`, normal `E4M3FN` domain),
    the exact four hardware `E4M3FN` `QuadAnchor` candidates are:
    - `sMax4 = e4m3fnScale 62 = 7/4` (`max4_rne`: `7/4 = 1.75` exact), `SSE = 135/64`, `maxErr = 3/8`;
    - `sMm   = e4m3fnScale 61 = 13/8` (`minimax_e4m3_ceil`), `SSE = 19/16 = 76/64`, `maxErr = 1/2`;
    - `sMax6 = e4m3fnScale 57 = 9/8` (`max6_rne`: `rne(7/6) = 9/8`), `SSE = 139/64`, `maxErr = 3/8`;
    - `sClip = e4m3fnScale 56 = 1` (`clip7_rne`: `7/7 = 1` exact), `SSE = 1 = 64/64`, `maxErr = 1`.
    Unconstrained min-MSE over ALL FOUR real anchors strictly selects `sClip = 1` (lowest SSE
    across all 4 anchors), which strictly violates `9/73` (`1 > 63/73`), whereas
    `selectGuardedScale ((9/73)*7) sMm xs [sMax4, sMm, sMax6, sClip]` rejects `sClip`, compares
    all three feasible anchors, and selects `sMm = 13/8` with `blockMaxErr ≤ (9/73)*7`! -/
theorem quad_anchor_guard_necessary_real4_witness :
    let xs : List K := ofNat K 7 :: List.replicate 15 (ofNat K 3)
    let sMax4 : K := (e4m3fnScale 62).toField K
    let sMm : K := (e4m3fnScale 61).toField K
    let sMax6 : K := (e4m3fnScale 57).toField K
    let sClip : K := (e4m3fnScale 56).toField K
    let budget : K := (ofNat K 9 / ofNat K 73) * ofNat K 7
    let pool : List K := [sMax4, sMm, sMax6, sClip]
    blockSumSqErr sClip xs < blockSumSqErr sMm xs ∧
    blockSumSqErr sClip xs < blockSumSqErr sMax4 xs ∧
    blockSumSqErr sClip xs < blockSumSqErr sMax6 xs ∧
    budget < blockMaxErr sClip xs ∧
    selectGuardedScale budget sMm xs pool = sMm ∧
    blockMaxErr (selectGuardedScale budget sMm xs pool) xs ≤ budget := by
  have hs62 : (e4m3fnScale 62).toField K = ofNat K 7 / ofNat K 4 := by
    have h := QRat.eqB_sound (K := K) (by decide : QRat.eqB (e4m3fnScale 62) (QRat.mkNorm 7 4 (by omega)) = true)
    rwa [QRat.mkNorm_toField] at h
  have hs61 : (e4m3fnScale 61).toField K = ofNat K 13 / ofNat K 8 := by
    have h := QRat.eqB_sound (K := K) (by decide : QRat.eqB (e4m3fnScale 61) (QRat.mkNorm 13 8 (by omega)) = true)
    rwa [QRat.mkNorm_toField] at h
  have hs57 : (e4m3fnScale 57).toField K = ofNat K 9 / ofNat K 8 := by
    have h := QRat.eqB_sound (K := K) (by decide : QRat.eqB (e4m3fnScale 57) (QRat.mkNorm 9 8 (by omega)) = true)
    rwa [QRat.mkNorm_toField] at h
  have hs56 : (e4m3fnScale 56).toField K = ofNat K 1 := by
    have h := QRat.eqB_sound (K := K) (by decide : QRat.eqB (e4m3fnScale 56) (QRat.ofInt 1) = true)
    rwa [QRat.toField_ofInt] at h
  have h2 : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h3 : (0 : K) < ofNat K 3 := ofNat_pos (by omega)
  have h4 : (0 : K) < ofNat K 4 := ofNat_pos (by omega)
  have h7 : (0 : K) < ofNat K 7 := ofNat_pos (by omega)
  have h8 : (0 : K) < ofNat K 8 := ofNat_pos (by omega)
  have h9 : (0 : K) < ofNat K 9 := ofNat_pos (by omega)
  have h13 : (0 : K) < ofNat K 13 := ofNat_pos (by omega)
  have h16 : (0 : K) < ofNat K 16 := ofNat_pos (by omega)
  have h64 : (0 : K) < ofNat K 64 := ofNat_pos (by omega)
  have h73 : (0 : K) < ofNat K 73 := ofNat_pos (by omega)
  have h74 : (0 : K) < ofNat K 7 / ofNat K 4 := div_pos h7 h4
  have h98 : (0 : K) < ofNat K 9 / ofNat K 8 := div_pos h9 h8
  have h138 : (0 : K) < ofNat K 13 / ofNat K 8 := div_pos h13 h8
  -- Reuse replicate SSE/max helpers
  have hrep_sse : ∀ (s a d : K) (n : Nat),
      s * qE2M1 (a / s) - a = d →
      blockSumSqErr s (List.replicate n a) = ofNat K n * (d * d) := by
    intro s a d n hd
    induction n with
    | zero => simp [blockSumSqErr, ofNat_zero, zero_mul]
    | succ k ih =>
      simp only [List.replicate_succ, blockSumSqErr, hd, ih]
      have hk1 : ofNat K (k + 1) = ofNat K 1 + ofNat K k := by rw [← ofNat_add]; congr 1; omega
      rw [hk1, right_distrib, ofNat_one, OrderedField.one_mul]
  have hrep_max : ∀ (s a r : K) (n : Nat),
      0 ≤ r → kabs (s * qE2M1 (a / s) - a) = r →
      blockMaxErr s (List.replicate (n + 1) a) = r := by
    intro s a r n hr hd
    induction n with
    | zero =>
      simp only [List.replicate_succ, List.replicate_zero, blockMaxErr, hd]
      unfold kmax
      by_cases h0 : r ≤ 0
      · have hr0 : r = 0 := OrderedField.le_antisymm h0 hr; simp [hr0]
      · simp [h0]
    | succ k ih =>
      simp only [List.replicate_succ, blockMaxErr, hd] at ih ⊢
      rw [ih]; unfold kmax; simp [OrderedField.le_refl]
  -- Evaluate residuals for sMax4 = 7/4: 7/(7/4) = 4 -> 4 (err 0), 3/(7/4) = 12/7 -> 3/2 (err -3/8)
  have hdiv_7_74 : ofNat K 7 / (ofNat K 7 / ofNat K 4) = ofNat K 4 := by
    apply mul_right_cancel (ne_of_gt h74)
    rw [div_mul_cancel _ (ne_of_gt h74), OrderedField.mul_comm (ofNat K 4), div_mul_cancel _ (ne_of_gt h4)]
  have hdiv_3_74 : ofNat K 3 / (ofNat K 7 / ofNat K 4) = ofNat K 12 / ofNat K 7 := by
    rw [div_eq_div_iff_pos h74 h7]
    apply mul_right_cancel (ne_of_gt h4)
    have hR : ofNat K 12 * (ofNat K 7 / ofNat K 4) * ofNat K 4 =
              ofNat K 12 * ((ofNat K 7 / ofNat K 4) * ofNat K 4) := by ac_rfl
    rw [hR, div_mul_cancel _ (ne_of_gt h4), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
  have hq4 : qE2M1 (ofNat K 4) = ofNat K 4 := by
    unfold qE2M1 qE2M1Pos
    have h0 : (0 : K) ≤ ofNat K 4 := ofNat_nonneg 4
    have n1 : ¬ (ofNat K 4 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 4 (by omega) (by omega))
    have n2 : ¬ (ofNat K 4 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 3 4 4 (by omega) (by omega)))
    have n3 : ¬ (ofNat K 4 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 5 4 4 (by omega) (by omega))
    have n4 : ¬ (ofNat K 4 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 4 4 (by omega) (by omega)))
    have n5 : ¬ (ofNat K 4 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 4 (by omega) (by omega))
    have n6 : ¬ (ofNat K 4 < ofNat K 7 / ofNat K 2) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 2 4 (by omega) (by omega)))
    have hle5 : ofNat K 4 ≤ ofNat K 5 := ofNat_le_of_le (by omega)
    simp only [h0, n1, n2, n3, n4, n5, n6, hle5, ↓reduceIte]
  have hq12_7 : qE2M1 (ofNat K 12 / ofNat K 7) = ofNat K 3 / ofNat K 2 := by
    unfold qE2M1 qE2M1Pos
    have h0 : (0 : K) ≤ ofNat K 12 / ofNat K 7 := div_nonneg (ofNat_nonneg 12) h7
    have n1 : ¬ (ofNat K 12 / ofNat K 7 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 12 / ofNat K 7 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n3 : ¬ (ofNat K 12 / ofNat K 7 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have hlt4 : ofNat K 12 / ofNat K 7 < ofNat K 7 / ofNat K 4 := qr_lt' (by omega) (by omega) (by omega)
    simp only [h0, n1, n2, n3, hlt4, ↓reduceIte]
  have hd_max4_7 : (ofNat K 7 / ofNat K 4) * qE2M1 (ofNat K 7 / (ofNat K 7 / ofNat K 4)) - ofNat K 7 = 0 := by
    rw [hdiv_7_74, hq4, div_mul_cancel _ (ne_of_gt h4), sub_self]
  have hd_max4_3 : (ofNat K 7 / ofNat K 4) * qE2M1 (ofNat K 3 / (ofNat K 7 / ofNat K 4)) - ofNat K 3 =
                   -(ofNat K 3 / ofNat K 8) := by
    rw [hdiv_3_74, hq12_7, div_mul_div (ne_of_gt h4) (ne_of_gt h2), ← ofNat_mul, ← ofNat_mul]
    apply mul_right_cancel (ne_of_gt h8)
    rw [right_distrib_sub, neg_mul, div_mul_cancel _ (ne_of_gt h8), div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul]
    have h24e : ofNat K 24 = ofNat K 21 + ofNat K 3 := by rw [← ofNat_add]
    rw [h24e, OrderedField.sub_eq_add_neg, neg_add]
    have hc : ofNat K 21 + (-(ofNat K 21) + -(ofNat K 3)) = -(ofNat K 3) + (ofNat K 21 + -(ofNat K 21)) := by ac_rfl
    rw [hc, OrderedField.add_neg_cancel, add_zero]
  have hsse_max4 : blockSumSqErr (ofNat K 7 / ofNat K 4) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) =
                   ofNat K 135 / ofNat K 64 := by
    unfold blockSumSqErr; dsimp only
    rw [hd_max4_7, hrep_sse _ _ _ 15 hd_max4_3, mul_zero, OrderedField.zero_add, neg_mul_neg,
        div_mul_div (ne_of_gt h8) (ne_of_gt h8), ← ofNat_mul, ← ofNat_mul,
        mul_div_assoc _ _ (ne_of_gt h64), ← ofNat_mul]
  have hmax_max4 : blockMaxErr (ofNat K 7 / ofNat K 4) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) =
                   ofNat K 3 / ofNat K 8 := by
    unfold blockMaxErr
    rw [hd_max4_7, kabs_of_nonneg (OrderedField.le_refl 0)]
    have h38 : blockMaxErr (ofNat K 7 / ofNat K 4) (List.replicate 15 (ofNat K 3)) = ofNat K 3 / ofNat K 8 :=
      hrep_max _ _ (ofNat K 3 / ofNat K 8) 14 (div_nonneg (ofNat_nonneg 3) h8)
        (by rw [hd_max4_3, kabs_neg, kabs_of_nonneg (div_nonneg (ofNat_nonneg 3) h8)])
    rw [h38]; unfold kmax
    simp [div_nonneg (ofNat_nonneg 3) h8]
  -- Evaluate residuals for sMax6 = 9/8: 7/(9/8) = 56/9 -> 6 (err -1/4), 3/(9/8) = 8/3 -> 3 (err +3/8)
  have hdiv_7_98 : ofNat K 7 / (ofNat K 9 / ofNat K 8) = ofNat K 56 / ofNat K 9 := by
    rw [div_eq_div_iff_pos h98 h9]
    apply mul_right_cancel (ne_of_gt h8)
    have hR : ofNat K 56 * (ofNat K 9 / ofNat K 8) * ofNat K 8 =
              ofNat K 56 * ((ofNat K 9 / ofNat K 8) * ofNat K 8) := by ac_rfl
    rw [hR, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
  have hdiv_3_98 : ofNat K 3 / (ofNat K 9 / ofNat K 8) = ofNat K 8 / ofNat K 3 := by
    rw [div_eq_div_iff_pos h98 h3]
    apply mul_right_cancel (ne_of_gt h8)
    have hR : ofNat K 8 * (ofNat K 9 / ofNat K 8) * ofNat K 8 =
              ofNat K 8 * ((ofNat K 9 / ofNat K 8) * ofNat K 8) := by ac_rfl
    rw [hR, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
  have hq56_9 : qE2M1 (ofNat K 56 / ofNat K 9) = ofNat K 6 := by
    unfold qE2M1 qE2M1Pos
    have h0 : (0 : K) ≤ ofNat K 56 / ofNat K 9 := div_nonneg (ofNat_nonneg 56) h9
    have n1 : ¬ (ofNat K 56 / ofNat K 9 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 56 / ofNat K 9 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n3 : ¬ (ofNat K 56 / ofNat K 9 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n4 : ¬ (ofNat K 56 / ofNat K 9 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n5 : ¬ (ofNat K 56 / ofNat K 9 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n6 : ¬ (ofNat K 56 / ofNat K 9 < ofNat K 7 / ofNat K 2) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n7 : ¬ (ofNat K 56 / ofNat K 9 ≤ ofNat K 5) := not_le_of_lt (by rw [lt_div_iff_pos h9, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega))
    simp only [h0, n1, n2, n3, n4, n5, n6, n7, ↓reduceIte]
  have hq8_3 : qE2M1 (ofNat K 8 / ofNat K 3) = ofNat K 3 := by
    unfold qE2M1 qE2M1Pos
    have h0 : (0 : K) ≤ ofNat K 8 / ofNat K 3 := div_nonneg (ofNat_nonneg 8) h3
    have n1 : ¬ (ofNat K 8 / ofNat K 3 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n2 : ¬ (ofNat K 8 / ofNat K 3 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n3 : ¬ (ofNat K 8 / ofNat K 3 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have n4 : ¬ (ofNat K 8 / ofNat K 3 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
    have n5 : ¬ (ofNat K 8 / ofNat K 3 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
    have hlt6 : ofNat K 8 / ofNat K 3 < ofNat K 7 / ofNat K 2 := qr_lt' (by omega) (by omega) (by omega)
    simp only [h0, n1, n2, n3, n4, n5, hlt6, ↓reduceIte]
  have hd_max6_7 : (ofNat K 9 / ofNat K 8) * qE2M1 (ofNat K 7 / (ofNat K 9 / ofNat K 8)) - ofNat K 7 =
                   -(ofNat K 1 / ofNat K 4) := by
    rw [hdiv_7_98, hq56_9]
    apply mul_right_cancel (ne_of_gt h8)
    rw [right_distrib_sub, neg_mul]
    have hL : (ofNat K 9 / ofNat K 8) * ofNat K 6 * ofNat K 8 = ofNat K 54 := by
      have r : (ofNat K 9 / ofNat K 8) * ofNat K 6 * ofNat K 8 =
               ((ofNat K 9 / ofNat K 8) * ofNat K 8) * ofNat K 6 := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul]
    have hR : (ofNat K 1 / ofNat K 4) * ofNat K 8 = ofNat K 2 := by
      have h8e : ofNat K 8 = ofNat K 4 * ofNat K 2 := by rw [← ofNat_mul]
      rw [h8e, ← OrderedField.mul_assoc, div_mul_cancel _ (ne_of_gt h4), ofNat_one, OrderedField.one_mul]
    rw [hL, hR, ← ofNat_mul]
    have h56e : ofNat K 56 = ofNat K 54 + ofNat K 2 := by rw [← ofNat_add]
    rw [h56e, OrderedField.sub_eq_add_neg, neg_add]
    have hc : ofNat K 54 + (-(ofNat K 54) + -(ofNat K 2)) = -(ofNat K 2) + (ofNat K 54 + -(ofNat K 54)) := by ac_rfl
    rw [hc, OrderedField.add_neg_cancel, add_zero]
  have hd_max6_3 : (ofNat K 9 / ofNat K 8) * qE2M1 (ofNat K 3 / (ofNat K 9 / ofNat K 8)) - ofNat K 3 =
                   ofNat K 3 / ofNat K 8 := by
    rw [hdiv_3_98, hq8_3]
    apply mul_right_cancel (ne_of_gt h8)
    rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h8)]
    have hL : (ofNat K 9 / ofNat K 8) * ofNat K 3 * ofNat K 8 = ofNat K 27 := by
      have r : (ofNat K 9 / ofNat K 8) * ofNat K 3 * ofNat K 8 =
               ((ofNat K 9 / ofNat K 8) * ofNat K 8) * ofNat K 3 := by ac_rfl
      rw [r, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul]
    rw [hL, ← ofNat_mul]
    have h27e : ofNat K 3 + ofNat K 24 = ofNat K 27 := by rw [← ofNat_add]
    rw [← h27e, add_sub_cancel]
  have hsse_max6 : blockSumSqErr (ofNat K 9 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) =
                   ofNat K 139 / ofNat K 64 := by
    unfold blockSumSqErr; dsimp only
    rw [hd_max6_7, hrep_sse _ _ _ 15 hd_max6_3, neg_mul_neg,
        div_mul_div (ne_of_gt h4) (ne_of_gt h4), div_mul_div (ne_of_gt h8) (ne_of_gt h8),
        ← ofNat_mul, ← ofNat_mul, ← ofNat_mul, ← ofNat_mul,
        mul_div_assoc _ _ (ne_of_gt h64), ← ofNat_mul]
    have h116 : ofNat K 1 / ofNat K 16 = ofNat K 4 / ofNat K 64 := by
      rw [div_eq_div_iff_pos h16 h64, ← ofNat_mul, ← ofNat_mul]
    rw [h116, div_add_div_same _ _ (ne_of_gt h64), ← ofNat_add]
  have hmax_max6 : blockMaxErr (ofNat K 9 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) =
                   ofNat K 3 / ofNat K 8 := by
    unfold blockMaxErr
    rw [hd_max6_7, kabs_neg, kabs_of_nonneg (div_nonneg (ofNat_nonneg 1) h4)]
    have h38 : blockMaxErr (ofNat K 9 / ofNat K 8) (List.replicate 15 (ofNat K 3)) = ofNat K 3 / ofNat K 8 :=
      hrep_max _ _ (ofNat K 3 / ofNat K 8) 14 (div_nonneg (ofNat_nonneg 3) h8)
        (by rw [hd_max6_3, kabs_of_nonneg (div_nonneg (ofNat_nonneg 3) h8)])
    rw [h38]; unfold kmax
    have hle : ofNat K 1 / ofNat K 4 ≤ ofNat K 3 / ofNat K 8 := qr_le' (by omega) (by omega) (by omega)
    simp [hle]
  -- Reuse Theorem 5b facts for sClip = 1 and sMm = 13/8
  have h5b := quad_anchor_guard_necessary_witness (K := K)
  dsimp only at h5b
  rw [hs56, hs61] at h5b
  have hbud_eq : (ofNat K 9 / ofNat K 73) * ofNat K 7 = ofNat K 63 / ofNat K 73 := by
    rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt h73), ← ofNat_mul]
  -- Also pull exact SSEs of sClip = 1 (1) and sMm = 13/8 (19/16) directly via sound lemma + Theorem 5b
  have hq7_1 : qE2M1 (ofNat K 7 / ofNat K 1) = ofNat K 6 := by
    rw [ofNat_one, div_one]; unfold qE2M1 qE2M1Pos
    have h07 : (0 : K) ≤ ofNat K 7 := ofNat_nonneg 7
    have n1 : ¬ (ofNat K 7 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 7 (by omega) (by omega))
    have n2 : ¬ (ofNat K 7 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 3 4 7 (by omega) (by omega)))
    have n3 : ¬ (ofNat K 7 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 5 4 7 (by omega) (by omega))
    have n4 : ¬ (ofNat K 7 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 4 7 (by omega) (by omega)))
    have n5 : ¬ (ofNat K 7 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 7 (by omega) (by omega))
    have n6 : ¬ (ofNat K 7 < ofNat K 7 / ofNat K 2) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 2 7 (by omega) (by omega)))
    have n7 : ¬ (ofNat K 7 ≤ ofNat K 5) := not_le_of_lt (ofNat_lt_of_lt (by omega))
    simp only [h07, n1, n2, n3, n4, n5, n6, n7, ↓reduceIte]
  have hq3_1 : qE2M1 (ofNat K 3 / ofNat K 1) = ofNat K 3 := by
    rw [ofNat_one, div_one]; unfold qE2M1 qE2M1Pos
    have h03 : (0 : K) ≤ ofNat K 3 := ofNat_nonneg 3
    have n1 : ¬ (ofNat K 3 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 1 4 3 (by omega) (by omega))
    have n2 : ¬ (ofNat K 3 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 3 4 3 (by omega) (by omega)))
    have n3 : ¬ (ofNat K 3 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt_ofNat' 5 4 3 (by omega) (by omega))
    have n4 : ¬ (ofNat K 3 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt_ofNat' 7 4 3 (by omega) (by omega)))
    have n5 : ¬ (ofNat K 3 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt_ofNat' 5 2 3 (by omega) (by omega))
    have hlt6 : ofNat K 3 < ofNat K 7 / ofNat K 2 := by
      rw [lt_div_iff_pos h2, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
    simp only [h03, n1, n2, n3, n4, n5, hlt6, ↓reduceIte]
  have hsse_clip : blockSumSqErr (ofNat K 1) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) = ofNat K 1 := by
    have hd7 : ofNat K 1 * qE2M1 (ofNat K 7 / ofNat K 1) - ofNat K 7 = -(ofNat K 1) := by
      rw [hq7_1, ofNat_one, OrderedField.one_mul]
      have h7e : ofNat K 7 = ofNat K 6 + ofNat K 1 := by rw [← ofNat_add]
      rw [h7e, OrderedField.sub_eq_add_neg, neg_add]
      have hc : ofNat K 6 + (-(ofNat K 6) + -(ofNat K 1)) = -(ofNat K 1) + (ofNat K 6 + -(ofNat K 6)) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero, ofNat_one]
    have hd3 : ofNat K 1 * qE2M1 (ofNat K 3 / ofNat K 1) - ofNat K 3 = 0 := by
      rw [hq3_1, ofNat_one, OrderedField.one_mul, sub_self]
    unfold blockSumSqErr; dsimp only
    rw [hd7, hrep_sse _ _ _ 15 hd3, mul_zero, mul_zero, add_zero, neg_mul_neg, ofNat_one, mul_one]
  have hsse_mm : blockSumSqErr (ofNat K 13 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) =
                 ofNat K 19 / ofNat K 16 := by
    have hdiv7 : ofNat K 7 / (ofNat K 13 / ofNat K 8) = ofNat K 56 / ofNat K 13 := by
      rw [div_eq_div_iff_pos h138 h13]
      apply mul_right_cancel (ne_of_gt h8)
      have hR : ofNat K 56 * (ofNat K 13 / ofNat K 8) * ofNat K 8 =
                ofNat K 56 * ((ofNat K 13 / ofNat K 8) * ofNat K 8) := by ac_rfl
      rw [hR, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
    have hdiv3 : ofNat K 3 / (ofNat K 13 / ofNat K 8) = ofNat K 24 / ofNat K 13 := by
      rw [div_eq_div_iff_pos h138 h13]
      apply mul_right_cancel (ne_of_gt h8)
      have hR : ofNat K 24 * (ofNat K 13 / ofNat K 8) * ofNat K 8 =
                ofNat K 24 * ((ofNat K 13 / ofNat K 8) * ofNat K 8) := by ac_rfl
      rw [hR, div_mul_cancel _ (ne_of_gt h8), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
    have hq56 : qE2M1 (ofNat K 56 / ofNat K 13) = ofNat K 4 := by
      unfold qE2M1 qE2M1Pos
      have h0 : (0 : K) ≤ ofNat K 56 / ofNat K 13 := div_nonneg (ofNat_nonneg 56) h13
      have n1 : ¬ (ofNat K 56 / ofNat K 13 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
      have n2 : ¬ (ofNat K 56 / ofNat K 13 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
      have n3 : ¬ (ofNat K 56 / ofNat K 13 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
      have n4 : ¬ (ofNat K 56 / ofNat K 13 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
      have n5 : ¬ (ofNat K 56 / ofNat K 13 ≤ ofNat K 5 / ofNat K 2) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
      have n6 : ¬ (ofNat K 56 / ofNat K 13 < ofNat K 7 / ofNat K 2) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
      have hle7 : ofNat K 56 / ofNat K 13 ≤ ofNat K 5 := qr_le_ofNat' 56 13 5 (by omega) (by omega)
      simp only [h0, n1, n2, n3, n4, n5, n6, hle7, ↓reduceIte]
    have hq24 : qE2M1 (ofNat K 24 / ofNat K 13) = ofNat K 2 := by
      unfold qE2M1 qE2M1Pos
      have h0 : (0 : K) ≤ ofNat K 24 / ofNat K 13 := div_nonneg (ofNat_nonneg 24) h13
      have n1 : ¬ (ofNat K 24 / ofNat K 13 ≤ ofNat K 1 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
      have n2 : ¬ (ofNat K 24 / ofNat K 13 < ofNat K 3 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
      have n3 : ¬ (ofNat K 24 / ofNat K 13 ≤ ofNat K 5 / ofNat K 4) := not_le_of_lt (qr_lt' (by omega) (by omega) (by omega))
      have n4 : ¬ (ofNat K 24 / ofNat K 13 < ofNat K 7 / ofNat K 4) := not_lt_of_le (le_of_lt (qr_lt' (by omega) (by omega) (by omega)))
      have hle5 : ofNat K 24 / ofNat K 13 ≤ ofNat K 5 / ofNat K 2 := qr_le' (by omega) (by omega) (by omega)
      simp only [h0, n1, n2, n3, n4, hle5, ↓reduceIte]
    have hd7 : (ofNat K 13 / ofNat K 8) * qE2M1 (ofNat K 7 / (ofNat K 13 / ofNat K 8)) - ofNat K 7 =
               -(ofNat K 1 / ofNat K 2) := by
      rw [hdiv7, hq56]
      apply mul_right_cancel (ne_of_gt h2)
      rw [right_distrib_sub, neg_mul, div_mul_cancel _ (ne_of_gt h2)]
      have h132 : (ofNat K 13 / ofNat K 8) * ofNat K 4 * ofNat K 2 = ofNat K 13 := by
        have h8e : ofNat K 8 = ofNat K 4 * ofNat K 2 := by rw [← ofNat_mul]
        rw [OrderedField.mul_assoc, ← h8e, div_mul_cancel _ (ne_of_gt h8)]
      rw [h132, ← ofNat_mul]
      have h14e : ofNat K 14 = ofNat K 13 + ofNat K 1 := by rw [← ofNat_add]
      rw [h14e, OrderedField.sub_eq_add_neg, neg_add]
      have hc : ofNat K 13 + (-(ofNat K 13) + -(ofNat K 1)) = -(ofNat K 1) + (ofNat K 13 + -(ofNat K 13)) := by ac_rfl
      rw [hc, OrderedField.add_neg_cancel, add_zero]
    have hd3 : (ofNat K 13 / ofNat K 8) * qE2M1 (ofNat K 3 / (ofNat K 13 / ofNat K 8)) - ofNat K 3 =
               ofNat K 1 / ofNat K 4 := by
      rw [hdiv3, hq24]
      apply mul_right_cancel (ne_of_gt h4)
      rw [right_distrib_sub, div_mul_cancel _ (ne_of_gt h4)]
      have h134 : (ofNat K 13 / ofNat K 8) * ofNat K 2 * ofNat K 4 = ofNat K 13 := by
        have h8e : ofNat K 8 = ofNat K 2 * ofNat K 4 := by rw [← ofNat_mul]
        rw [OrderedField.mul_assoc, ← h8e, div_mul_cancel _ (ne_of_gt h8)]
      rw [h134, ← ofNat_mul]
      have h13e : ofNat K 1 + ofNat K 12 = ofNat K 13 := by rw [← ofNat_add]
      rw [← h13e, add_sub_cancel]
    unfold blockSumSqErr; dsimp only
    rw [hd7, hrep_sse _ _ _ 15 hd3, neg_mul_neg, div_mul_div (ne_of_gt h2) (ne_of_gt h2),
        div_mul_div (ne_of_gt h4) (ne_of_gt h4), ← ofNat_mul, ← ofNat_mul, ← ofNat_mul]
    change ofNat K 1 / ofNat K 4 + ofNat K 15 * (ofNat K 1 / ofNat K 16) = ofNat K 19 / ofNat K 16
    rw [mul_div_assoc _ _ (ne_of_gt h16), ← ofNat_mul]
    have h14 : ofNat K 1 / ofNat K 4 = ofNat K 4 / ofNat K 16 := by
      rw [div_eq_div_iff_pos h4 h16, ← ofNat_mul, ← ofNat_mul]
    rw [h14, div_add_div_same _ _ (ne_of_gt h16), ← ofNat_add]
  dsimp only
  rw [hs62, hs61, hs57, hs56]
  have h38_le_bud : ofNat K 3 / ofNat K 8 ≤ (ofNat K 9 / ofNat K 73) * ofNat K 7 := by
    rw [hbud_eq]; exact qr_le' (by omega) (by omega) (by omega)
  have hsel4 : selectGuardedScale ((ofNat K 9 / ofNat K 73) * ofNat K 7) (ofNat K 13 / ofNat K 8)
      (ofNat K 7 :: List.replicate 15 (ofNat K 3))
      [ofNat K 7 / ofNat K 4, ofNat K 13 / ofNat K 8, ofNat K 9 / ofNat K 8, ofNat K 1] =
      ofNat K 13 / ofNat K 8 := by
    unfold selectGuardedScale selectGuardedAux
    have hfeas4 : blockMaxErr (ofNat K 7 / ofNat K 4) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) ≤
                  (ofNat K 9 / ofNat K 73) * ofNat K 7 := by rw [hmax_max4]; exact h38_le_bud
    have nlt4 : ¬ (blockSumSqErr (ofNat K 7 / ofNat K 4) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) <
                   blockSumSqErr (ofNat K 13 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3))) := by
      rw [hsse_max4, hsse_mm]; exact not_lt_of_le (qr_le' (by omega) (by omega) (by omega))
    simp only [hfeas4, nlt4, ↓reduceIte]
    unfold selectGuardedAux
    have hfeas_mm : blockMaxErr (ofNat K 13 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) ≤
                    (ofNat K 9 / ofNat K 73) * ofNat K 7 := by
      have h4 := h5b.2.2.2; rw [h5b.2.2.1] at h4; exact h4
    simp only [hfeas_mm, lt_irrefl, ↓reduceIte]
    unfold selectGuardedAux
    have hfeas6 : blockMaxErr (ofNat K 9 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) ≤
                  (ofNat K 9 / ofNat K 73) * ofNat K 7 := by rw [hmax_max6]; exact h38_le_bud
    have nlt6 : ¬ (blockSumSqErr (ofNat K 9 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) <
                   blockSumSqErr (ofNat K 13 / ofNat K 8) (ofNat K 7 :: List.replicate 15 (ofNat K 3))) := by
      rw [hsse_max6, hsse_mm]; exact not_lt_of_le (qr_le' (by omega) (by omega) (by omega))
    simp only [hfeas6, nlt6, ↓reduceIte]
    unfold selectGuardedAux
    have nfeas1 : ¬ (blockMaxErr (ofNat K 1) (ofNat K 7 :: List.replicate 15 (ofNat K 3)) ≤
                     (ofNat K 9 / ofNat K 73) * ofNat K 7) := not_le_of_lt h5b.2.1
    simp only [nfeas1, ↓reduceIte]
    rfl
  refine ⟨h5b.1, ?_, ?_, h5b.2.1, hsel4, ?_⟩
  · rw [hsse_clip, hsse_max4, lt_div_iff_pos h64, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  · rw [hsse_clip, hsse_max6, lt_div_iff_pos h64, ← ofNat_mul]; exact ofNat_lt_of_lt (by omega)
  · rw [hsel4]; have h4 := h5b.2.2.2; rw [h5b.2.2.1] at h4; exact h4

end ContinuousMinimax2

end Fp4Cert
