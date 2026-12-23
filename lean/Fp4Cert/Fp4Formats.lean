import Fp4Cert.OrderedField

/-!
# Bit-Exact FP4 (`E2M1`), FP8 (`E4M3FN`), and OCP `UE8M0` Codecs & Exact Error Envelope

100% pure-kernel Lean 4.37.0 (zero Mathlib).
Provides:
1. Bit-exact 4-bit `E2M1` codebook (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`) and exact RNE quantizer
   `qE2M1 : K → K` over any `[OrderedField K]`.
2. Exact supremum bridge: proves that `maxDistE2M1 L` is BOTH a universal upper bound on
   `|qE2M1 t - t|` for ALL `t ∈ [0, L]` AND is **exactly attained** at an explicit `t* ∈ [0, L]`
   (zero gap between `phiE2M1 L` and the actual quantizer `qE2M1`!).
3. Bit-exact 8-bit NVIDIA Blackwell `FP8 E4M3FN` scale codec (`126` positive finite scales in
   `[2^-9, 448]`, `0x7f`/`0xff` = NaN) with universal adjacent ratio bound `s(c+1) ≤ (9/8) * s(c)`
   for every normal code `8 ≤ c < 126`.
4. Bit-exact 8-bit OCP `UE8M0` scale codec (`255` finite powers of two `2^(c - 127)`, `0xff` = NaN)
   with exact octave doubling `s(c+1) = 2 * s(c)`.
-/

namespace Fp4Cert
open Classical

/-! ## Section 1: Bit-Exact 4-Bit `E2M1` Codebook & Exact RNE Quantizer -/

/-- Exact doubled magnitude of the 3-bit unsigned `E2M1` payload (`0..7`):
    `{0, 1, 2, 3, 4, 6, 8, 12}` representing `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. -/
def e2m1MagTwice (m : Nat) : Nat :=
  match m % 8 with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 4
  | 5 => 6
  | 6 => 8
  | _ => 12

/-- Bit-exact 4-bit `E2M1` decoder (`code ∈ 0..15`) into exact `QRat`. -/
def e2m1Decode (code : Nat) : QRat :=
  let mag := e2m1MagTwice (code % 8)
  let signed : Int := if (code / 8) % 2 == 1 then -(mag : Int) else (mag : Int)
  QRat.mkNorm signed 2 (by omega)

theorem e2m1Decode_max_abs (code : Nat) (hc : code < 16) :
    QRat.leB (QRat.ofInt (-6)) (e2m1Decode code) = true ∧
    QRat.leB (e2m1Decode code) (QRat.ofInt 6) = true := by
  have hcheck : ∀ c : Fin 16,
      QRat.leB (QRat.ofInt (-6)) (e2m1Decode c.val) = true ∧
      QRat.leB (e2m1Decode c.val) (QRat.ofInt 6) = true := by decide
  exact hcheck ⟨code, hc⟩

/-- Exact non-negative `E2M1` Round-to-Nearest-Even (`RNE`) quantizer over any `[OrderedField K]`.
    Uses the exact dyadic Voronoi midpoints `1/4, 3/4, 5/4, 7/4, 5/2, 7/2, 5` with IEEE tie-to-even. -/
noncomputable def qE2M1Pos {K : Type u} [OrderedField K] (t : K) : K :=
  if t ≤ ofNat K 1 / ofNat K 4 then 0
  else if t < ofNat K 3 / ofNat K 4 then ofNat K 1 / ofNat K 2
  else if t ≤ ofNat K 5 / ofNat K 4 then ofNat K 1
  else if t < ofNat K 7 / ofNat K 4 then ofNat K 3 / ofNat K 2
  else if t ≤ ofNat K 5 / ofNat K 2 then ofNat K 2
  else if t < ofNat K 7 / ofNat K 2 then ofNat K 3
  else if t ≤ ofNat K 5 then ofNat K 4
  else ofNat K 6

/-- Exact signed `E2M1` RNE quantizer over any `[OrderedField K]`: odd extension `Q(-x) = -Q(x)`. -/
noncomputable def qE2M1 {K : Type u} [OrderedField K] (x : K) : K :=
  if 0 ≤ x then qE2M1Pos x else -(qE2M1Pos (-x))

/-- Exact worst-case absolute quantization error on `[0, L]` in `E2M1` units:
    `maxDistE2M1 L = sup_{t ∈ [0, L]} |qE2M1Pos t - t|`. -/
noncomputable def maxDistE2M1 {K : Type u} [OrderedField K] (L : K) : K :=
  if L ≤ ofNat K 1 / ofNat K 4 then L
  else if L ≤ ofNat K 9 / ofNat K 4 then ofNat K 1 / ofNat K 4
  else if L ≤ ofNat K 5 / ofNat K 2 then L - ofNat K 2
  else if L ≤ ofNat K 9 / ofNat K 2 then ofNat K 1 / ofNat K 2
  else if L ≤ ofNat K 5 then L - ofNat K 4
  else if L ≤ ofNat K 7 then ofNat K 1
  else L - ofNat K 6

/-- Exact worst-case normalized `ℓ_∞` quantization error `φ(L) = maxDistE2M1 L / L` for block
    scaling `s = M / L`. -/
noncomputable def phiE2M1 {K : Type u} [OrderedField K] (L : K) : K :=
  maxDistE2M1 L / L

/-! ## Section 2: Helper Rational Constants in Any `[OrderedField K]` -/

section RatConstHelpers
variable {K : Type u} [OrderedField K]

private theorem qr_lt {p1 q1 p2 q2 : Nat} (hq1 : 0 < q1) (hq2 : 0 < q2)
    (h : p1 * q2 < p2 * q1) : ofNat K p1 / ofNat K q1 < ofNat K p2 / ofNat K q2 := by
  have h1 : (0 : K) < ofNat K q1 := ofNat_pos hq1
  have h2 : (0 : K) < ofNat K q2 := ofNat_pos hq2
  rw [div_lt_iff_pos h1, OrderedField.mul_comm (ofNat K p2 / ofNat K q2),
      mul_div_assoc _ _ (ne_of_gt h2), lt_div_iff_pos h2, OrderedField.mul_comm (ofNat K q1)]
  rw [← ofNat_mul, ← ofNat_mul]
  exact ofNat_lt_of_lt h

private theorem qr_le {p1 q1 p2 q2 : Nat} (hq1 : 0 < q1) (hq2 : 0 < q2)
    (h : p1 * q2 ≤ p2 * q1) : ofNat K p1 / ofNat K q1 ≤ ofNat K p2 / ofNat K q2 := by
  have h1 : (0 : K) < ofNat K q1 := ofNat_pos hq1
  have h2 : (0 : K) < ofNat K q2 := ofNat_pos hq2
  rw [div_le_iff_pos h1, OrderedField.mul_comm (ofNat K p2 / ofNat K q2),
      mul_div_assoc _ _ (ne_of_gt h2), le_div_iff_pos h2, OrderedField.mul_comm (ofNat K q1)]
  rw [← ofNat_mul, ← ofNat_mul]
  exact ofNat_le_of_le h

private theorem ofNat_eq_div (n d m : Nat) (hd : 0 < d) (hm : m = n * d) :
    ofNat K n = ofNat K m / ofNat K d := by
  apply mul_right_cancel (ofNat_ne_zero hd)
  rw [div_mul_cancel _ (ofNat_ne_zero hd), hm, ofNat_mul]

private theorem qr_sub_eq (a b c d : Nat) (hd : 0 < d) (h : a = b + c) :
    ofNat K a / ofNat K d - ofNat K b / ofNat K d = ofNat K c / ofNat K d := by
  have hd0 : ofNat K d ≠ 0 := ofNat_ne_zero hd
  rw [div_sub_div_same _ _ hd0]
  have heq : ofNat K a - ofNat K b = ofNat K c := by
    rw [h, ofNat_add, OrderedField.add_comm (ofNat K b), add_sub_cancel]
  rw [heq]

private theorem qr_add_eq (a b c d : Nat) (hd : 0 < d) (h : a + b = c) :
    ofNat K a / ofNat K d + ofNat K b / ofNat K d = ofNat K c / ofNat K d := by
  have hd0 : ofNat K d ≠ 0 := ofNat_ne_zero hd
  rw [div_add_div_same _ _ hd0, ← ofNat_add, h]

private theorem qr_n_sub (n b c d : Nat) (hd : 0 < d) (h : n * d = b + c) :
    ofNat K n - ofNat K b / ofNat K d = ofNat K c / ofNat K d := by
  apply mul_right_cancel (ofNat_ne_zero hd)
  rw [right_distrib_sub, div_mul_cancel _ (ofNat_ne_zero hd), div_mul_cancel _ (ofNat_ne_zero hd),
      ← ofNat_mul, h, ofNat_add, OrderedField.add_comm (ofNat K b), add_sub_cancel]

private theorem qr_n_add (n b c d : Nat) (hd : 0 < d) (h : n * d + b = c) :
    ofNat K n + ofNat K b / ofNat K d = ofNat K c / ofNat K d := by
  apply mul_right_cancel (ofNat_ne_zero hd)
  rw [right_distrib, div_mul_cancel _ (ofNat_ne_zero hd), div_mul_cancel _ (ofNat_ne_zero hd),
      ← ofNat_mul, ← ofNat_add, h]

private theorem qr_div_sub_n (a n c d : Nat) (hd : 0 < d) (h : a = n * d + c) :
    ofNat K a / ofNat K d - ofNat K n = ofNat K c / ofNat K d := by
  apply mul_right_cancel (ofNat_ne_zero hd)
  rw [right_distrib_sub, div_mul_cancel _ (ofNat_ne_zero hd), div_mul_cancel _ (ofNat_ne_zero hd),
      ← ofNat_mul, h, ofNat_add, OrderedField.add_comm (ofNat K (n * d)), add_sub_cancel]

private theorem qr_lt_ofNat (p q n : Nat) (hq : 0 < q) (h : p < n * q) :
    ofNat K p / ofNat K q < ofNat K n := by
  rw [div_lt_iff_pos (ofNat_pos hq), ← ofNat_mul]; exact ofNat_lt_of_lt h

private theorem ofNat_lt_qr (n p q : Nat) (hq : 0 < q) (h : n * q < p) :
    ofNat K n < ofNat K p / ofNat K q := by
  rw [lt_div_iff_pos (ofNat_pos hq), ← ofNat_mul]; exact ofNat_lt_of_lt h

private theorem kabs_sub_le_of_bounds {x q r : K} (h1 : q - r ≤ x) (h2 : x ≤ q + r) :
    kabs (q - x) ≤ r := by
  rw [kabs_le_iff]
  constructor
  · apply sub_nonneg.mp
    have heq : q - x - (-r) = (q + r) - x := by
      rw [OrderedField.sub_eq_add_neg, neg_neg, OrderedField.sub_eq_add_neg,
          OrderedField.sub_eq_add_neg]; ac_rfl
    rw [heq]; exact sub_nonneg.mpr h2
  · apply sub_nonneg.mp
    have heq : r - (q - x) = x - (q - r) := by
      rw [OrderedField.sub_eq_add_neg, neg_sub, OrderedField.sub_eq_add_neg,
          OrderedField.sub_eq_add_neg, neg_sub, OrderedField.sub_eq_add_neg]; ac_rfl
    rw [heq]; exact sub_nonneg.mpr h1

/-! ## Section 3: Exact Supremum Bridge Between `qE2M1` and `maxDistE2M1` -/

/-- Piecewise error bound of `qE2M1Pos` at every non-negative point `t ≥ 0`:
    - `t ∈ [0, 1/4]`: `|Q(t) - t| = t ≤ 1/4`,
    - `t ∈ [0, 2]`: `|Q(t) - t| ≤ 1/4`,
    - `t ∈ (2, 5/2]`: `|Q(t) - t| = t - 2 ≤ 1/2`,
    - `t ∈ [0, 4]`: `|Q(t) - t| ≤ 1/2`,
    - `t ∈ (4, 5]`: `|Q(t) - t| = t - 4 ≤ 1`,
    - `t ∈ [0, 6]`: `|Q(t) - t| ≤ 1`,
    - `t > 6`: `|Q(t) - t| = t - 6`. -/
theorem qE2M1Pos_pointwise_error {t : K} (ht0 : 0 ≤ t) :
    (t ≤ ofNat K 1 / ofNat K 4 → kabs (qE2M1Pos t - t) = t) ∧
    (t ≤ ofNat K 2 → kabs (qE2M1Pos t - t) ≤ ofNat K 1 / ofNat K 4) ∧
    (ofNat K 2 < t → t ≤ ofNat K 5 / ofNat K 2 → kabs (qE2M1Pos t - t) = t - ofNat K 2) ∧
    (t ≤ ofNat K 4 → kabs (qE2M1Pos t - t) ≤ ofNat K 1 / ofNat K 2) ∧
    (ofNat K 4 < t → t ≤ ofNat K 5 → kabs (qE2M1Pos t - t) = t - ofNat K 4) ∧
    (t ≤ ofNat K 6 → kabs (qE2M1Pos t - t) ≤ ofNat K 1) ∧
    (ofNat K 6 < t → kabs (qE2M1Pos t - t) = t - ofNat K 6) := by
  have h14_34 : ofNat K 1 / ofNat K 4 < ofNat K 3 / ofNat K 4 := qr_lt (by omega) (by omega) (by omega)
  have h34_54 : ofNat K 3 / ofNat K 4 < ofNat K 5 / ofNat K 4 := qr_lt (by omega) (by omega) (by omega)
  have h54_74 : ofNat K 5 / ofNat K 4 < ofNat K 7 / ofNat K 4 := qr_lt (by omega) (by omega) (by omega)
  have h74_2 : ofNat K 7 / ofNat K 4 < ofNat K 2 := qr_lt_ofNat 7 4 2 (by omega) (by omega)
  have h2_52 : ofNat K 2 < ofNat K 5 / ofNat K 2 := ofNat_lt_qr 2 5 2 (by omega) (by omega)
  have h52_72 : ofNat K 5 / ofNat K 2 < ofNat K 7 / ofNat K 2 := qr_lt (by omega) (by omega) (by omega)
  have h72_4 : ofNat K 7 / ofNat K 2 < ofNat K 4 := qr_lt_ofNat 7 2 4 (by omega) (by omega)
  have h4_5 : ofNat K 4 < ofNat K 5 := ofNat_lt_of_lt (by omega)
  have h5_6 : ofNat K 5 < ofNat K 6 := ofNat_lt_of_lt (by omega)
  have h14_12 : ofNat K 1 / ofNat K 4 ≤ ofNat K 1 / ofNat K 2 := qr_le (by omega) (by omega) (by omega)
  have h12_1 : ofNat K 1 / ofNat K 2 ≤ ofNat K 1 := by
    have h1eq : ofNat K 1 = ofNat K 2 / ofNat K 2 := ofNat_eq_div 1 2 2 (by omega) rfl
    calc ofNat K 1 / ofNat K 2 ≤ ofNat K 2 / ofNat K 2 := qr_le (by omega) (by omega) (by omega)
      _ = ofNat K 1 := h1eq.symm
  have h_e1 : t ≤ ofNat K 1 / ofNat K 4 → kabs (qE2M1Pos t - t) = t := by
    intro hle; unfold qE2M1Pos; simp only [hle, ↓reduceIte, zero_sub, kabs_neg]
    exact kabs_of_nonneg ht0
  have h_e2 : t ≤ ofNat K 2 → kabs (qE2M1Pos t - t) ≤ ofNat K 1 / ofNat K 4 := by
    intro ht2; unfold qE2M1Pos
    split
    · rename_i h1; rw [zero_sub, kabs_neg, kabs_of_nonneg ht0]; exact h1
    · rename_i h1
      have hgt1 : ofNat K 1 / ofNat K 4 < t := lt_of_not_le h1
      split
      · rename_i h2
        apply kabs_sub_le_of_bounds
        · have heq : ofNat K 1 / ofNat K 2 - ofNat K 1 / ofNat K 4 = ofNat K 1 / ofNat K 4 := by
            have hhalf : ofNat K 1 / ofNat K 2 = ofNat K 2 / ofNat K 4 := by
              apply mul_right_cancel (ofNat_ne_zero (K := K) (by omega : 0 < 4))
              rw [div_mul_cancel _ (ofNat_ne_zero (by omega))]
              have h4 : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
              rw [h4, ← OrderedField.mul_assoc, div_mul_cancel _ (ofNat_ne_zero (by omega)), ← ofNat_mul]
            rw [hhalf]; exact qr_sub_eq 2 1 1 4 (by omega) rfl
          rw [heq]; exact le_of_lt hgt1
        · have heq : ofNat K 1 / ofNat K 2 + ofNat K 1 / ofNat K 4 = ofNat K 3 / ofNat K 4 := by
            have hhalf : ofNat K 1 / ofNat K 2 = ofNat K 2 / ofNat K 4 := by
              apply mul_right_cancel (ofNat_ne_zero (K := K) (by omega : 0 < 4))
              rw [div_mul_cancel _ (ofNat_ne_zero (by omega))]
              have h4 : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
              rw [h4, ← OrderedField.mul_assoc, div_mul_cancel _ (ofNat_ne_zero (by omega)), ← ofNat_mul]
            rw [hhalf]; exact qr_add_eq 2 1 3 4 (by omega) rfl
          rw [heq]; exact le_of_lt h2
      · rename_i h2
        have hge2 : ofNat K 3 / ofNat K 4 ≤ t := le_of_not_lt h2
        split
        · rename_i h3
          apply kabs_sub_le_of_bounds
          · rw [qr_n_sub 1 1 3 4 (by omega) rfl]; exact hge2
          · rw [qr_n_add 1 1 5 4 (by omega) rfl]; exact h3
        · rename_i h3
          have hgt3 : ofNat K 5 / ofNat K 4 < t := lt_of_not_le h3
          split
          · rename_i h4
            have h32 : ofNat K 3 / ofNat K 2 = ofNat K 6 / ofNat K 4 := by
              apply mul_right_cancel (ofNat_ne_zero (K := K) (by omega : 0 < 4))
              rw [div_mul_cancel _ (ofNat_ne_zero (by omega))]
              have h4e : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
              rw [h4e, ← OrderedField.mul_assoc, div_mul_cancel _ (ofNat_ne_zero (by omega)), ← ofNat_mul]
            apply kabs_sub_le_of_bounds
            · rw [h32, qr_sub_eq 6 1 5 4 (by omega) rfl]; exact le_of_lt hgt3
            · rw [h32, qr_add_eq 6 1 7 4 (by omega) rfl]; exact le_of_lt h4
          · rename_i h4
            have hge4 : ofNat K 7 / ofNat K 4 ≤ t := le_of_not_lt h4
            have h52 : t ≤ ofNat K 5 / ofNat K 2 := OrderedField.le_trans ht2 (le_of_lt h2_52)
            simp only [h52, ↓reduceIte]
            apply kabs_sub_le_of_bounds
            · rw [qr_n_sub 2 1 7 4 (by omega) rfl]
              exact hge4
            · exact OrderedField.le_trans ht2 (le_of_lt (by
                have hpos : (0 : K) < ofNat K 1 / ofNat K 4 := div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega))
                have := add_lt_add_left hpos (ofNat K 2); rwa [add_zero] at this))
  have h_e3 : ofNat K 2 < t → t ≤ ofNat K 5 / ofNat K 2 → kabs (qE2M1Pos t - t) = t - ofNat K 2 := by
    intro ht2 ht52; unfold qE2M1Pos
    have n1 : ¬ t ≤ ofNat K 1 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans (lt_trans h14_34 h34_54) (lt_trans h54_74 h74_2)) ht2)
    have n2 : ¬ t < ofNat K 3 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h34_54 (lt_trans h54_74 h74_2)) ht2))
    have n3 : ¬ t ≤ ofNat K 5 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans h54_74 h74_2) ht2)
    have n4 : ¬ t < ofNat K 7 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans h74_2 ht2))
    simp only [n1, n2, n3, n4, ht52, ↓reduceIte]
    rw [kabs_sub_comm, kabs_of_nonneg (sub_nonneg.mpr (le_of_lt ht2))]
  have h_e4 : t ≤ ofNat K 4 → kabs (qE2M1Pos t - t) ≤ ofNat K 1 / ofNat K 2 := by
    intro ht4
    rcases OrderedField.le_total t (ofNat K 2) with ht2 | ht2
    · exact OrderedField.le_trans (h_e2 ht2) h14_12
    · rcases OrderedField.le_total t (ofNat K 5 / ofNat K 2) with ht52 | ht52
      · by_cases heq2 : t = ofNat K 2
        · subst heq2; exact OrderedField.le_trans (h_e2 (OrderedField.le_refl _)) h14_12
        · have hgt2 : ofNat K 2 < t := lt_of_not_le (fun hle => heq2 (OrderedField.le_antisymm hle ht2))
          rw [h_e3 hgt2 ht52]
          apply sub_nonneg.mp
          have heq : ofNat K 1 / ofNat K 2 - (t - ofNat K 2) = ofNat K 5 / ofNat K 2 - t := by
            have hadd : ofNat K 2 + ofNat K 1 / ofNat K 2 = ofNat K 5 / ofNat K 2 := qr_n_add 2 1 5 2 (by omega) rfl
            rw [← hadd, OrderedField.sub_eq_add_neg, neg_sub, OrderedField.sub_eq_add_neg,
                OrderedField.sub_eq_add_neg]; ac_rfl
          rw [heq]; exact sub_nonneg.mpr ht52
      · by_cases heq52 : t = ofNat K 5 / ofNat K 2
        · subst heq52
          rw [h_e3 h2_52 (OrderedField.le_refl _), qr_div_sub_n 5 2 1 2 (by omega) rfl]
          exact OrderedField.le_refl _
        · have hgt52 : ofNat K 5 / ofNat K 2 < t := lt_of_not_le (fun hle => heq52 (OrderedField.le_antisymm hle ht52))
          unfold qE2M1Pos
          have n1 : ¬ t ≤ ofNat K 1 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans (lt_trans h14_34 h34_54) (lt_trans h54_74 (lt_trans h74_2 h2_52))) hgt52)
          have n2 : ¬ t < ofNat K 3 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h34_54 (lt_trans h54_74 (lt_trans h74_2 h2_52))) hgt52))
          have n3 : ¬ t ≤ ofNat K 5 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans h54_74 (lt_trans h74_2 h2_52)) hgt52)
          have n4 : ¬ t < ofNat K 7 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h74_2 h2_52) hgt52))
          have n5 : ¬ t ≤ ofNat K 5 / ofNat K 2 := not_le_of_lt hgt52
          simp only [n1, n2, n3, n4, n5, ↓reduceIte]
          split
          · rename_i h6
            apply kabs_sub_le_of_bounds
            · rw [qr_n_sub 3 1 5 2 (by omega) rfl]
              exact le_of_lt hgt52
            · rw [qr_n_add 3 1 7 2 (by omega) rfl]
              exact le_of_lt h6
          · rename_i h6
            have hge6 : ofNat K 7 / ofNat K 2 ≤ t := le_of_not_lt h6
            have ht5 : t ≤ ofNat K 5 := OrderedField.le_trans ht4 (le_of_lt h4_5)
            simp only [ht5, ↓reduceIte]
            apply kabs_sub_le_of_bounds
            · rw [qr_n_sub 4 1 7 2 (by omega) rfl]
              exact hge6
            · exact OrderedField.le_trans ht4 (le_of_lt (by
                have hpos : (0 : K) < ofNat K 1 / ofNat K 2 := div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega))
                have := add_lt_add_left hpos (ofNat K 4); rwa [add_zero] at this))
  have h_e5 : ofNat K 4 < t → t ≤ ofNat K 5 → kabs (qE2M1Pos t - t) = t - ofNat K 4 := by
    intro ht4 ht5; unfold qE2M1Pos
    have hlt52 : ofNat K 5 / ofNat K 2 < t := lt_trans (lt_trans h52_72 h72_4) ht4
    have n1 : ¬ t ≤ ofNat K 1 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans (lt_trans h14_34 h34_54) (lt_trans h54_74 (lt_trans h74_2 h2_52))) hlt52)
    have n2 : ¬ t < ofNat K 3 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h34_54 (lt_trans h54_74 (lt_trans h74_2 h2_52))) hlt52))
    have n3 : ¬ t ≤ ofNat K 5 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans h54_74 (lt_trans h74_2 h2_52)) hlt52)
    have n4 : ¬ t < ofNat K 7 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h74_2 h2_52) hlt52))
    have n5 : ¬ t ≤ ofNat K 5 / ofNat K 2 := not_le_of_lt hlt52
    have n6 : ¬ t < ofNat K 7 / ofNat K 2 := not_lt_of_le (le_of_lt (lt_trans h72_4 ht4))
    simp only [n1, n2, n3, n4, n5, n6, ht5, ↓reduceIte]
    rw [kabs_sub_comm, kabs_of_nonneg (sub_nonneg.mpr (le_of_lt ht4))]
  have h_e6 : t ≤ ofNat K 6 → kabs (qE2M1Pos t - t) ≤ ofNat K 1 := by
    intro ht6
    rcases OrderedField.le_total t (ofNat K 4) with ht4 | ht4
    · exact OrderedField.le_trans (h_e4 ht4) h12_1
    · rcases OrderedField.le_total t (ofNat K 5) with ht5 | ht5
      · by_cases heq4 : t = ofNat K 4
        · subst heq4; exact OrderedField.le_trans (h_e4 (OrderedField.le_refl _)) h12_1
        · have hgt4 : ofNat K 4 < t := lt_of_not_le (fun hle => heq4 (OrderedField.le_antisymm hle ht4))
          rw [h_e5 hgt4 ht5]
          apply sub_nonneg.mp
          have heq : ofNat K 1 - (t - ofNat K 4) = ofNat K 5 - t := by
            have h5e : ofNat K 4 + ofNat K 1 = ofNat K 5 := by rw [← ofNat_add]
            rw [← h5e, OrderedField.sub_eq_add_neg, neg_sub, OrderedField.sub_eq_add_neg,
                OrderedField.sub_eq_add_neg]; ac_rfl
          rw [heq]; exact sub_nonneg.mpr ht5
      · by_cases heq5 : t = ofNat K 5
        · subst heq5
          rw [h_e5 h4_5 (OrderedField.le_refl _)]
          have h54 : ofNat K 5 - ofNat K 4 = ofNat K 1 := by
            have h5e : ofNat K 1 + ofNat K 4 = ofNat K 5 := by rw [← ofNat_add]
            rw [← h5e, add_sub_cancel]
          rw [h54]; exact OrderedField.le_refl _
        · have hgt5 : ofNat K 5 < t := lt_of_not_le (fun hle => heq5 (OrderedField.le_antisymm hle ht5))
          unfold qE2M1Pos
          have hlt4 : ofNat K 4 < t := lt_trans h4_5 hgt5
          have hlt52 : ofNat K 5 / ofNat K 2 < t := lt_trans (lt_trans h52_72 h72_4) hlt4
          have n1 : ¬ t ≤ ofNat K 1 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans (lt_trans h14_34 h34_54) (lt_trans h54_74 (lt_trans h74_2 h2_52))) hlt52)
          have n2 : ¬ t < ofNat K 3 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h34_54 (lt_trans h54_74 (lt_trans h74_2 h2_52))) hlt52))
          have n3 : ¬ t ≤ ofNat K 5 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans h54_74 (lt_trans h74_2 h2_52)) hlt52)
          have n4 : ¬ t < ofNat K 7 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h74_2 h2_52) hlt52))
          have n5 : ¬ t ≤ ofNat K 5 / ofNat K 2 := not_le_of_lt hlt52
          have n6 : ¬ t < ofNat K 7 / ofNat K 2 := not_lt_of_le (le_of_lt (lt_trans h72_4 hlt4))
          have n7 : ¬ t ≤ ofNat K 5 := not_le_of_lt hgt5
          simp only [n1, n2, n3, n4, n5, n6, n7, ↓reduceIte]
          apply kabs_sub_le_of_bounds
          · have h61 : ofNat K 6 - ofNat K 1 = ofNat K 5 := by
              have h6e : ofNat K 5 + ofNat K 1 = ofNat K 6 := by rw [← ofNat_add]
              rw [← h6e, add_sub_cancel]
            rw [h61]; exact le_of_lt hgt5
          · exact OrderedField.le_trans ht6 (le_of_lt (by
              have := add_lt_add_left (ofNat_pos (K := K) (n := 1) (by omega)) (ofNat K 6)
              rwa [add_zero] at this))
  have h_e7 : ofNat K 6 < t → kabs (qE2M1Pos t - t) = t - ofNat K 6 := by
    intro ht6; unfold qE2M1Pos
    have hgt5 : ofNat K 5 < t := lt_trans h5_6 ht6
    have hlt4 : ofNat K 4 < t := lt_trans h4_5 hgt5
    have hlt52 : ofNat K 5 / ofNat K 2 < t := lt_trans (lt_trans h52_72 h72_4) hlt4
    have n1 : ¬ t ≤ ofNat K 1 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans (lt_trans h14_34 h34_54) (lt_trans h54_74 (lt_trans h74_2 h2_52))) hlt52)
    have n2 : ¬ t < ofNat K 3 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h34_54 (lt_trans h54_74 (lt_trans h74_2 h2_52))) hlt52))
    have n3 : ¬ t ≤ ofNat K 5 / ofNat K 4 := not_le_of_lt (lt_trans (lt_trans h54_74 (lt_trans h74_2 h2_52)) hlt52)
    have n4 : ¬ t < ofNat K 7 / ofNat K 4 := not_lt_of_le (le_of_lt (lt_trans (lt_trans h74_2 h2_52) hlt52))
    have n5 : ¬ t ≤ ofNat K 5 / ofNat K 2 := not_le_of_lt hlt52
    have n6 : ¬ t < ofNat K 7 / ofNat K 2 := not_lt_of_le (le_of_lt (lt_trans h72_4 hlt4))
    have n7 : ¬ t ≤ ofNat K 5 := not_le_of_lt hgt5
    simp only [n1, n2, n3, n4, n5, n6, n7, ↓reduceIte]
    rw [kabs_sub_comm, kabs_of_nonneg (sub_nonneg.mpr (le_of_lt ht6))]
  exact ⟨h_e1, h_e2, h_e3, h_e4, h_e5, h_e6, h_e7⟩

/-- **Universal Supremum Upper Bound**: For EVERY `L > 0` and EVERY `t ∈ [0, L]`,
    the actual `E2M1` RNE quantizer satisfies `|qE2M1Pos t - t| ≤ maxDistE2M1 L`. -/
theorem qE2M1Pos_error_le_maxDist {L t : K} (ht0 : 0 ≤ t) (htL : t ≤ L) :
    kabs (qE2M1Pos t - t) ≤ maxDistE2M1 L := by
  have ⟨e1, e2, e3, e4, e5, e6, e7⟩ := qE2M1Pos_pointwise_error ht0
  have h14_94 : ofNat K 1 / ofNat K 4 ≤ ofNat K 9 / ofNat K 4 := qr_le (by omega) (by omega) (by omega)
  have h94_52 : ofNat K 9 / ofNat K 4 ≤ ofNat K 5 / ofNat K 2 := qr_le (by omega) (by omega) (by omega)
  have h52_92 : ofNat K 5 / ofNat K 2 ≤ ofNat K 9 / ofNat K 2 := qr_le (by omega) (by omega) (by omega)
  have h92_5 : ofNat K 9 / ofNat K 2 ≤ ofNat K 5 := by
    rw [ofNat_eq_div 5 2 10 (by omega) rfl]; exact qr_le (by omega) (by omega) (by omega)
  have h5_7 : ofNat K 5 ≤ ofNat K 7 := ofNat_le_of_le (by omega)
  unfold maxDistE2M1
  split
  · rename_i hL1
    rw [e1 (OrderedField.le_trans htL hL1)]; exact htL
  · rename_i hL1
    split
    · rename_i hL2
      rcases OrderedField.le_total t (ofNat K 2) with ht2 | ht2
      · exact e2 ht2
      · by_cases heq : t = ofNat K 2
        · subst heq; exact e2 (OrderedField.le_refl _)
        · have hgt2 : ofNat K 2 < t := lt_of_not_le (fun hle => heq (OrderedField.le_antisymm hle ht2))
          rw [e3 hgt2 (OrderedField.le_trans htL (OrderedField.le_trans hL2 h94_52))]
          have h94_sub : ofNat K 9 / ofNat K 4 - ofNat K 2 = ofNat K 1 / ofNat K 4 := by
            have h2e : ofNat K 2 = ofNat K 8 / ofNat K 4 := ofNat_eq_div 2 4 8 (by omega) rfl
            calc ofNat K 9 / ofNat K 4 - ofNat K 2
                = ofNat K 9 / ofNat K 4 - ofNat K 8 / ofNat K 4 := by rw [h2e]
              _ = ofNat K 1 / ofNat K 4 := qr_sub_eq 9 8 1 4 (by omega) rfl
          rw [← h94_sub]
          exact sub_le_sub_right (OrderedField.le_trans htL hL2) (ofNat K 2)
    · rename_i hL2
      split
      · rename_i hL3
        have h14_le : ofNat K 1 / ofNat K 4 ≤ L - ofNat K 2 := by
          have hgt : ofNat K 9 / ofNat K 4 < L := lt_of_not_le hL2
          have h94_sub : ofNat K 9 / ofNat K 4 - ofNat K 2 = ofNat K 1 / ofNat K 4 := by
            have h2e : ofNat K 2 = ofNat K 8 / ofNat K 4 := ofNat_eq_div 2 4 8 (by omega) rfl
            calc ofNat K 9 / ofNat K 4 - ofNat K 2
                = ofNat K 9 / ofNat K 4 - ofNat K 8 / ofNat K 4 := by rw [h2e]
              _ = ofNat K 1 / ofNat K 4 := qr_sub_eq 9 8 1 4 (by omega) rfl
          rw [← h94_sub]; exact sub_le_sub_right (le_of_lt hgt) (ofNat K 2)
        rcases OrderedField.le_total t (ofNat K 2) with ht2 | ht2
        · exact OrderedField.le_trans (e2 ht2) h14_le
        · by_cases heq : t = ofNat K 2
          · subst heq; exact OrderedField.le_trans (e2 (OrderedField.le_refl _)) h14_le
          · have hgt2 : ofNat K 2 < t := lt_of_not_le (fun hle => heq (OrderedField.le_antisymm hle ht2))
            rw [e3 hgt2 (OrderedField.le_trans htL hL3)]
            exact sub_le_sub_right htL (ofNat K 2)
      · rename_i hL3
        split
        · rename_i hL4
          rcases OrderedField.le_total t (ofNat K 4) with ht4 | ht4
          · exact e4 ht4
          · by_cases heq : t = ofNat K 4
            · subst heq; exact e4 (OrderedField.le_refl _)
            · have hgt4 : ofNat K 4 < t := lt_of_not_le (fun hle => heq (OrderedField.le_antisymm hle ht4))
              rw [e5 hgt4 (OrderedField.le_trans htL (OrderedField.le_trans hL4 h92_5))]
              have h92_sub : ofNat K 9 / ofNat K 2 - ofNat K 4 = ofNat K 1 / ofNat K 2 := by
                have h4e : ofNat K 4 = ofNat K 8 / ofNat K 2 := ofNat_eq_div 4 2 8 (by omega) rfl
                calc ofNat K 9 / ofNat K 2 - ofNat K 4
                    = ofNat K 9 / ofNat K 2 - ofNat K 8 / ofNat K 2 := by rw [h4e]
                  _ = ofNat K 1 / ofNat K 2 := qr_sub_eq 9 8 1 2 (by omega) rfl
              rw [← h92_sub]
              exact sub_le_sub_right (OrderedField.le_trans htL hL4) (ofNat K 4)
        · rename_i hL4
          split
          · rename_i hL5
            have h12_le : ofNat K 1 / ofNat K 2 ≤ L - ofNat K 4 := by
              have hgt : ofNat K 9 / ofNat K 2 < L := lt_of_not_le hL4
              have h92_sub : ofNat K 9 / ofNat K 2 - ofNat K 4 = ofNat K 1 / ofNat K 2 := by
                have h4e : ofNat K 4 = ofNat K 8 / ofNat K 2 := ofNat_eq_div 4 2 8 (by omega) rfl
                calc ofNat K 9 / ofNat K 2 - ofNat K 4
                    = ofNat K 9 / ofNat K 2 - ofNat K 8 / ofNat K 2 := by rw [h4e]
                  _ = ofNat K 1 / ofNat K 2 := qr_sub_eq 9 8 1 2 (by omega) rfl
              rw [← h92_sub]; exact sub_le_sub_right (le_of_lt hgt) (ofNat K 4)
            rcases OrderedField.le_total t (ofNat K 4) with ht4 | ht4
            · exact OrderedField.le_trans (e4 ht4) h12_le
            · by_cases heq : t = ofNat K 4
              · subst heq; exact OrderedField.le_trans (e4 (OrderedField.le_refl _)) h12_le
              · have hgt4 : ofNat K 4 < t := lt_of_not_le (fun hle => heq (OrderedField.le_antisymm hle ht4))
                rw [e5 hgt4 (OrderedField.le_trans htL hL5)]
                exact sub_le_sub_right htL (ofNat K 4)
          · rename_i hL5
            split
            · rename_i hL6
              rcases OrderedField.le_total t (ofNat K 6) with ht6 | ht6
              · exact e6 ht6
              · by_cases heq : t = ofNat K 6
                · subst heq; exact e6 (OrderedField.le_refl _)
                · have hgt6 : ofNat K 6 < t := lt_of_not_le (fun hle => heq (OrderedField.le_antisymm hle ht6))
                  rw [e7 hgt6]
                  have h76 : ofNat K 7 - ofNat K 6 = ofNat K 1 := by
                    have h7e : ofNat K 1 + ofNat K 6 = ofNat K 7 := by rw [← ofNat_add]
                    rw [← h7e, add_sub_cancel]
                  rw [← h76]
                  exact sub_le_sub_right (OrderedField.le_trans htL hL6) (ofNat K 6)
            · rename_i hL6
              have h1_le : ofNat K 1 ≤ L - ofNat K 6 := by
                have hgt : ofNat K 7 < L := lt_of_not_le hL6
                have h76 : ofNat K 7 - ofNat K 6 = ofNat K 1 := by
                  have h7e : ofNat K 1 + ofNat K 6 = ofNat K 7 := by rw [← ofNat_add]
                  rw [← h7e, add_sub_cancel]
                rw [← h76]; exact sub_le_sub_right (le_of_lt hgt) (ofNat K 6)
              rcases OrderedField.le_total t (ofNat K 6) with ht6 | ht6
              · exact OrderedField.le_trans (e6 ht6) h1_le
              · by_cases heq : t = ofNat K 6
                · subst heq; exact OrderedField.le_trans (e6 (OrderedField.le_refl _)) h1_le
                · have hgt6 : ofNat K 6 < t := lt_of_not_le (fun hle => heq (OrderedField.le_antisymm hle ht6))
                  rw [e7 hgt6]
                  exact sub_le_sub_right htL (ofNat K 6)

/-- **Exact Supremum Attainment Bridge**: For EVERY `L > 0`, there exists an explicit witness
    `t* ∈ [0, L]` such that `|qE2M1Pos t* - t*| = maxDistE2M1 L` (proving `phiE2M1 L` is the
    EXACT worst-case normalized `ℓ_∞` error of `qE2M1`, with ZERO slack!). -/
theorem qE2M1Pos_error_attains_maxDist {L : K} (hLpos : 0 < L) :
    ∃ t : K, 0 ≤ t ∧ t ≤ L ∧ kabs (qE2M1Pos t - t) = maxDistE2M1 L := by
  have h14_pos : (0 : K) < ofNat K 1 / ofNat K 4 := div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega))
  have h52_pos : (0 : K) < ofNat K 5 / ofNat K 2 := div_pos (ofNat_pos (by omega)) (ofNat_pos (by omega))
  have h5_pos : (0 : K) < ofNat K 5 := ofNat_pos (by omega)
  unfold maxDistE2M1
  split
  · rename_i h1
    exact ⟨L, le_of_lt hLpos, OrderedField.le_refl L, (qE2M1Pos_pointwise_error (le_of_lt hLpos)).1 h1⟩
  · rename_i h1
    split
    · rename_i h2
      refine ⟨ofNat K 1 / ofNat K 4, le_of_lt h14_pos, le_of_lt (lt_of_not_le h1), ?_⟩
      exact (qE2M1Pos_pointwise_error (le_of_lt h14_pos)).1 (OrderedField.le_refl _)
    · rename_i h2
      split
      · rename_i h3
        have h2_lt : ofNat K 2 < L := by
          have h2_94 : ofNat K 2 < ofNat K 9 / ofNat K 4 := by
            rw [ofNat_eq_div 2 4 8 (by omega) rfl]
            exact qr_lt (by omega) (by omega) (by omega)
          exact lt_trans h2_94 (lt_of_not_le h2)
        exact ⟨L, le_of_lt hLpos, OrderedField.le_refl L, (qE2M1Pos_pointwise_error (le_of_lt hLpos)).2.2.1 h2_lt h3⟩
      · rename_i h3
        split
        · rename_i h4
          have h2_52 : ofNat K 2 < ofNat K 5 / ofNat K 2 := ofNat_lt_qr 2 5 2 (by omega) (by omega)
          refine ⟨ofNat K 5 / ofNat K 2, le_of_lt h52_pos, le_of_lt (lt_of_not_le h3), ?_⟩
          rw [(qE2M1Pos_pointwise_error (le_of_lt h52_pos)).2.2.1 h2_52 (OrderedField.le_refl _)]
          exact qr_div_sub_n 5 2 1 2 (by omega) rfl
        · rename_i h4
          split
          · rename_i h5
            have h4_lt : ofNat K 4 < L := by
              have h4_92 : ofNat K 4 < ofNat K 9 / ofNat K 2 := by
                rw [ofNat_eq_div 4 2 8 (by omega) rfl]
                exact qr_lt (by omega) (by omega) (by omega)
              exact lt_trans h4_92 (lt_of_not_le h4)
            exact ⟨L, le_of_lt hLpos, OrderedField.le_refl L, (qE2M1Pos_pointwise_error (le_of_lt hLpos)).2.2.2.2.1 h4_lt h5⟩
          · rename_i h5
            split
            · rename_i h6
              refine ⟨ofNat K 5, le_of_lt h5_pos, le_of_lt (lt_of_not_le h5), ?_⟩
              rw [(qE2M1Pos_pointwise_error (le_of_lt h5_pos)).2.2.2.2.1 (ofNat_lt_of_lt (by omega)) (OrderedField.le_refl _)]
              have h5e : ofNat K 1 + ofNat K 4 = ofNat K 5 := by rw [← ofNat_add]
              rw [← h5e, add_sub_cancel]
            · rename_i h6
              have h6_lt : ofNat K 6 < L := lt_trans (ofNat_lt_of_lt (by omega)) (lt_of_not_le h6)
              exact ⟨L, le_of_lt hLpos, OrderedField.le_refl L, (qE2M1Pos_pointwise_error (le_of_lt hLpos)).2.2.2.2.2.2 h6_lt⟩

/-- **Signed Scaled Block Quantization Theorem**: For ANY block peak `M > 0`, ANY positive scale `s > 0`,
    and ANY real element `x ∈ [-M, M]`:
    `|s * qE2M1 (x / s) - x| ≤ phiE2M1 (M / s) * M`. -/
theorem qE2M1_scaled_block_bound {M s x : K} (hM : 0 < M) (hs : 0 < s) (hx : kabs x ≤ M) :
    kabs (s * qE2M1 (x / s) - x) ≤ phiE2M1 (M / s) * M := by
  have hs0 : s ≠ 0 := ne_of_gt hs
  have hMs : 0 < M / s := div_pos hM hs
  have hfact : s * qE2M1 (x / s) - x = s * (qE2M1 (x / s) - x / s) := by
    rw [left_distrib_sub, mul_div_cancel x hs0]
  rw [hfact, kabs_mul, kabs_of_nonneg (le_of_lt hs)]
  have hphi_rhs : phiE2M1 (M / s) * M = s * maxDistE2M1 (M / s) := by
    unfold phiE2M1
    apply mul_right_cancel (ne_of_gt hMs)
    have hL : maxDistE2M1 (M / s) / (M / s) * M * (M / s) =
              (maxDistE2M1 (M / s) / (M / s) * (M / s)) * M := by ac_rfl
    rw [hL, div_mul_cancel _ (ne_of_gt hMs)]
    have hR : s * maxDistE2M1 (M / s) * (M / s) = maxDistE2M1 (M / s) * (s * (M / s)) := by ac_rfl
    rw [hR, mul_div_cancel M hs0]
  rw [hphi_rhs]
  apply mul_le_mul_of_nonneg_left _ (le_of_lt hs)
  rcases OrderedField.le_total 0 x with hx0 | hx0
  · have hxs0 : 0 ≤ x / s := div_nonneg hx0 hs
    have hxsL : x / s ≤ M / s := div_le_div_of_nonneg_right (by rwa [kabs_of_nonneg hx0] at hx) hs
    unfold qE2M1; simp only [hxs0, ↓reduceIte]
    exact qE2M1Pos_error_le_maxDist hxs0 hxsL
  · have hnx0 : 0 ≤ -x := neg_nonneg_of_nonpos hx0
    have hnxs0 : 0 ≤ (-x) / s := div_nonneg hnx0 hs
    have hnxsL : (-x) / s ≤ M / s := div_le_div_of_nonneg_right (by rwa [kabs_of_nonpos hx0] at hx) hs
    have hneg_div : -(x / s) = (-x) / s := by
      apply mul_right_cancel hs0
      rw [neg_mul, div_mul_cancel _ hs0, div_mul_cancel _ hs0]
    by_cases hxz : x = 0
    · subst hxz
      have h0s : (0 : K) / s = 0 := by
        apply mul_right_cancel hs0; rw [div_mul_cancel _ hs0, zero_mul]
      rw [h0s]
      unfold qE2M1; simp only [OrderedField.le_refl, ↓reduceIte]
      exact qE2M1Pos_error_le_maxDist (OrderedField.le_refl 0) (le_of_lt hMs)
    · have hxs_neg : ¬ 0 ≤ x / s := by
        intro hge
        have h1 := mul_le_mul_of_nonneg_right hge (le_of_lt hs)
        rw [zero_mul, div_mul_cancel _ hs0] at h1
        exact hxz (OrderedField.le_antisymm hx0 h1)
      unfold qE2M1; simp only [hxs_neg, ↓reduceIte, hneg_div]
      have hrewrite : -(qE2M1Pos ((-x) / s)) - x / s = -(qE2M1Pos ((-x) / s) - (-x) / s) := by
        rw [neg_sub, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, ← hneg_div,
            OrderedField.add_comm]
      rw [hrewrite, kabs_neg]
      exact qE2M1Pos_error_le_maxDist hnxs0 hnxsL

end RatConstHelpers

/-! ## Section 4: Bit-Exact `FP8 E4M3FN` (NVFP4) & `OCP UE8M0` (MXFP4) Scale Codecs -/

/-- Exact rational value of a positive finite `FP8 E4M3FN` scale code `c ∈ 1..126`
    (sign = 0, bias = 7, `0x7f` = NaN, no infinity):
    - Subnormal (`c < 8`, `exp = 0, mant = c`): `c / 512` (`c * 2^-9`)
    - Normal (`8 ≤ c ≤ 126`, `exp = c / 8`, `mant = c % 8`): `(8 + mant) * 2^(exp - 10)`. -/
def e4m3fnScale (c : Nat) : QRat :=
  let exp := c / 8
  let mant := c % 8
  if exp == 0 then
    QRat.mkNorm (mant : Int) 512 (by omega)
  else if exp < 10 then
    QRat.mkNorm ((8 + mant : Nat) : Int) (pow2Nat (10 - exp)) (pow2Nat_pos (10 - exp))
  else
    QRat.mkNorm (((8 + mant) * pow2Nat (exp - 10) : Nat) : Int) 1 (by omega)

/-- Exact maximum finite `FP8 E4M3FN` scale (`code = 126 = 0x7e`) equals `448`. -/
theorem e4m3fn_max_eq_448 : QRat.eqB (e4m3fnScale 126) (QRat.ofInt 448) = true := by decide

/-- Exact NVFP4 two-level combined maximum `MAX_E4M3 * MAX_E2M1 = 448 * 6 = 2688`. -/
theorem nvfp4_two_level_max_eq_2688 :
    QRat.eqB (QRat.mul (e4m3fnScale 126) (e2m1Decode 7)) (QRat.ofInt 2688) = true := by decide

/-- Exact rational value of an `OCP UE8M0` scale code `c ∈ 0..254` (`0xff` = NaN): `2^(c - 127)`. -/
def ue8m0Scale (c : Nat) : QRat :=
  if c < 127 then
    QRat.mkNorm 1 (pow2Nat (127 - c)) (pow2Nat_pos (127 - c))
  else
    QRat.mkNorm (pow2Nat (c - 127) : Int) 1 (by omega)

/-- Exact `UE8M0` identity code `c = 127` equals `1`. -/
theorem ue8m0_bias_127_eq_1 : QRat.eqB (ue8m0Scale 127) (QRat.ofInt 1) = true := by decide

/-- Helper lemma: `QRat.mkNorm n d hd` embeds to `ofInt K n / ofNat K d`. -/
theorem qrat_mkNorm_toField {K : Type u} [OrderedField K] (n : Int) (d : Nat) (hd : 0 < d) :
    (QRat.mkNorm n d hd).toField K = ofInt K n / ofNat K d := by
  have heq : QRat.eqB (QRat.mkNorm n d hd) ⟨n, d, hd⟩ = true := by
    unfold QRat.eqB
    apply decide_eq_true
    unfold QRat.mkNorm
    by_cases hn : n = 0
    · subst hn; simp
    · have hbeq : (n == 0) = false := beq_false_of_ne hn
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      split
      · rename_i hg
        dsimp only
        let g := Nat.gcd n.natAbs d
        have hgd : g ∣ d := Nat.gcd_dvd_right n.natAbs d
        have hgn : g ∣ n.natAbs := Nat.gcd_dvd_left n.natAbs d
        have hd_eq : ((d / g : Nat) : Int) * (g : Int) = (d : Int) := by
          rw [← Int.natCast_mul, Nat.div_mul_cancel hgd]
        have hn_eq : (n / (g : Int)) * (g : Int) = n := Int.ediv_mul_cancel (Int.ofNat_dvd_left.mpr hgn)
        have hgne : (g : Int) ≠ 0 := by omega
        apply Int.eq_of_mul_eq_mul_right hgne
        calc
          (n / (g : Int)) * (d : Int) * (g : Int)
              = ((n / (g : Int)) * (g : Int)) * (d : Int) := by ac_rfl
          _ = n * (d : Int) := by rw [hn_eq]
          _ = n * (((d / g : Nat) : Int) * (g : Int)) := by rw [hd_eq]
          _ = n * ((d / g : Nat) : Int) * (g : Int) := by ac_rfl
      · rfl
  exact QRat.eqB_sound heq

private theorem e4m3fn_adj_rat_all :
    ∀ k : Fin 126, 8 ≤ k.val →
      QRat.ltB (e4m3fnScale k.val) (e4m3fnScale (k.val + 1)) = true ∧
      QRat.leB (e4m3fnScale (k.val + 1))
        (QRat.mul (QRat.mkNorm 9 8 (by omega)) (e4m3fnScale k.val)) = true := by
  decide

private theorem e4m3fn_pos_rat_all :
    ∀ k : Fin 127, 1 ≤ k.val → QRat.ltB QRat.zero (e4m3fnScale k.val) = true := by
  decide

/-- **Universal Adjacent Ratio Bound for `FP8 E4M3FN`**:
    For EVERY normal `E4M3FN` scale code `c` (`8 ≤ c < 126`), `s(c) < s(c+1) ≤ (9/8) * s(c)`
    over ANY `[OrderedField K]` (bridged universally from all 118 finite normal transitions!). -/
theorem e4m3fn_adjacent_ratio_le_9_8 {K : Type u} [OrderedField K] {c : Nat}
    (hc_lo : 8 ≤ c) (hc_hi : c < 126) :
    (e4m3fnScale c).toField K < (e4m3fnScale (c + 1)).toField K ∧
    (e4m3fnScale (c + 1)).toField K ≤ (ofNat K 9 / ofNat K 8) * (e4m3fnScale c).toField K := by
  have ⟨h1, h2⟩ := e4m3fn_adj_rat_all ⟨c, hc_hi⟩ hc_lo
  refine ⟨QRat.ltB_sound h1, ?_⟩
  have h2f := QRat.leB_sound (K := K) h2
  change (e4m3fnScale (c + 1)).toField K ≤ ((QRat.mkNorm 9 8 (by omega)) * e4m3fnScale c).toField K at h2f
  rw [QRat.toField_mul, QRat.mkNorm_toField] at h2f
  exact h2f

/-- **Universal Positivity of `E4M3FN` Positive Codes**: every `c ∈ 1..126` decodes to a strictly positive scale. -/
theorem e4m3fnScale_pos {K : Type u} [OrderedField K] {c : Nat} (hc1 : 1 ≤ c) (hc2 : c ≤ 126) :
    (0 : K) < (e4m3fnScale c).toField K := by
  have h := QRat.ltB_sound (K := K) (e4m3fn_pos_rat_all ⟨c, by omega⟩ hc1)
  have hz : QRat.zero.toField K = 0 := QRat.toField_zero
  rwa [hz] at h

/-- **Universal Exact Octave Doubling of `OCP UE8M0`**:
    For EVERY `c < 254`, `ue8m0Scale (c + 1) = 2 * ue8m0Scale c` over ANY `[OrderedField K]`. -/
theorem ue8m0_adjacent_ratio_eq_2 {K : Type u} [OrderedField K] {c : Nat} (hc : c < 254) :
    (ue8m0Scale (c + 1)).toField K = ofNat K 2 * (ue8m0Scale c).toField K := by
  unfold ue8m0Scale
  by_cases h1 : c + 1 < 127
  · have h0 : c < 127 := by omega
    simp only [h1, h0, ↓reduceIte, QRat.mkNorm_toField]
    have hpow : pow2Nat (127 - c) = 2 * pow2Nat (127 - (c + 1)) := by
      have he : 127 - c = (127 - (c + 1)) + 1 := by omega
      rw [he, pow2Nat_succ]
    have hp1 : ofNat K (pow2Nat (127 - (c + 1))) ≠ 0 := ofNat_ne_zero (pow2Nat_pos _)
    have hp0 : ofNat K (pow2Nat (127 - c)) ≠ 0 := ofNat_ne_zero (pow2Nat_pos _)
    apply mul_right_cancel hp0
    rw [mul_div_assoc _ _ hp0, div_mul_cancel _ hp0]
    rw [hpow, ofNat_mul, OrderedField.mul_comm (ofNat K 2) (ofNat K (pow2Nat (127 - (c + 1)))),
        ← OrderedField.mul_assoc, div_mul_cancel _ hp1]
    rw [OrderedField.mul_comm]
  · by_cases h0 : c < 127
    · have hceq : c = 126 := by omega
      subst hceq
      have h : QRat.eqB (QRat.mkNorm (pow2Nat (126 + 1 - 127) : Int) 1 (by omega))
          (QRat.mul (QRat.ofInt 2) (QRat.mkNorm 1 (pow2Nat (127 - 126)) (pow2Nat_pos _))) = true := by
        decide
      have hf := QRat.eqB_sound (K := K) h
      simp only [show ¬ (126 + 1 < 127) by omega, show 126 < 127 by omega, ↓reduceIte]
      change (QRat.mkNorm (pow2Nat (126 + 1 - 127) : Int) 1 (by omega)).toField K = _
      rw [hf]
      change ((QRat.ofInt 2) * QRat.mkNorm 1 (pow2Nat (127 - 126)) (pow2Nat_pos _)).toField K = _
      rw [QRat.toField_mul, QRat.toField_ofInt]; rfl
    · simp only [h1, h0, ↓reduceIte, QRat.mkNorm_toField]
      have h1e : ofNat K 1 = 1 := ofNat_one
      rw [h1e, div_one, div_one]
      have hpow : pow2Nat (c + 1 - 127) = 2 * pow2Nat (c - 127) := by
        have he : c + 1 - 127 = (c - 127) + 1 := by omega
        rw [he, pow2Nat_succ]
      rw [hpow, ofInt_natCast, ofInt_natCast, ofNat_mul]

/-- Positivity of every finite `UE8M0` scale `c < 255`. -/
theorem ue8m0Scale_pos {K : Type u} [OrderedField K] {c : Nat} :
    (0 : K) < (ue8m0Scale c).toField K := by
  unfold ue8m0Scale
  split
  · rw [QRat.mkNorm_toField]
    exact div_pos (ofNat_pos (Nat.zero_lt_one)) (ofNat_pos (pow2Nat_pos _))
  · rw [QRat.mkNorm_toField]
    exact div_pos (by rw [ofInt_natCast]; exact ofNat_pos (pow2Nat_pos _)) (ofNat_pos (Nat.zero_lt_one))

end Fp4Cert
