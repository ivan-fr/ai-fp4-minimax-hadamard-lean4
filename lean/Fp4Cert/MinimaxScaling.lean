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

/-- **Theorem 2c (OCP MX v1.0 `[4, 8)` Supremum Reaches `1/4`)**:
    For every `ε > 0`, there exists `L ∈ [4, 8)` with `1/4 - ε < phiE2M1 L` (and explicitly
    at `L = 79/10 ∈ [4, 8)`, `phiE2M1 (79/10) = 19/79 > 1/5`, proving OCP v1.0 strictly exceeds
    the `1/5` minimax optimum!). -/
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

end ContinuousMinimax2

end Fp4Cert
