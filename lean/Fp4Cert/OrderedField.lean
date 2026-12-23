/-!
# Pure-Kernel Ordered Field, Exact Rational (`QRat`), and Exact IEEE-754 `bfloat16` Dyadics

100% pure-kernel Lean 4.37.0 (zero Mathlib, zero external dependencies).
Provides:
1. Abstract `OrderedField K` typeclass (covering `ℝ`, `ℚ`, and every ordered field).
2. Exact unreduced rational type `QRat` with proven concrete inhabitant `OrderedField QRat`
   (guaranteeing non-vacuity of all abstract theorems over `[OrderedField K]`).
3. Order-preserving field homomorphism `QRat.toField : QRat → K` and exact `Int` cross-multiplication
   soundness bridges (`qrat_le_sound`, `qrat_lt_sound`, `qrat_eq_sound`).
4. Exact IEEE-754 `bfloat16` dyadic representation `Bf16Dyadic` (`mant * 2^exp2`, `|mant| ≤ 255`)
   with bit-pattern decoding (`bf16ToRat`) proving exactness of every BF16 polynomial coefficient.
-/

namespace Fp4Cert

/-! ## Section 1: Abstract Ordered Field -/

class OrderedField (K : Type u) extends Zero K, One K, Add K, Sub K, Neg K, Mul K, Div K, LE K, LT K where
  add_assoc : ∀ a b c : K, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : K, a + b = b + a
  zero_add : ∀ a : K, 0 + a = a
  add_neg_cancel : ∀ a : K, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : K, a - b = a + (-b)
  mul_assoc : ∀ a b c : K, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : K, a * b = b * a
  one_mul : ∀ a : K, 1 * a = a
  left_distrib : ∀ a b c : K, a * (b + c) = a * b + a * c
  div_eq_mul_inv : ∀ a b : K, b ≠ 0 → (a / b) * b = a
  zero_lt_one : (0 : K) < 1
  le_refl : ∀ a : K, a ≤ a
  le_trans : ∀ {a b c : K}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : K}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : K, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : K, a < b ↔ (a ≤ b ∧ ¬ b ≤ a)
  add_le_add_left : ∀ {a b : K}, a ≤ b → ∀ c : K, c + a ≤ c + b
  mul_nonneg : ∀ {a b : K}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  mul_pos : ∀ {a b : K}, 0 < a → 0 < b → 0 < a * b

section FieldProps

variable {K : Type u} [OrderedField K]

instance : Std.Associative (α := K) (· + ·) := ⟨OrderedField.add_assoc⟩
instance : Std.Commutative (α := K) (· + ·) := ⟨OrderedField.add_comm⟩
instance : Std.Associative (α := K) (· * ·) := ⟨OrderedField.mul_assoc⟩
instance : Std.Commutative (α := K) (· * ·) := ⟨OrderedField.mul_comm⟩

theorem add_zero (a : K) : a + 0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem neg_add_cancel (a : K) : (-a) + a = 0 := by
  rw [OrderedField.add_comm, OrderedField.add_neg_cancel]

theorem mul_one (a : K) : a * 1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : K) : (a + b) * c = a * c + b * c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem add_left_cancel {a b c : K} (h : c + a = c + b) : a = b := by
  have h1 : (-c) + (c + a) = (-c) + (c + b) := congrArg (fun t => (-c) + t) h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, neg_add_cancel,
      OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : K} (h : a + c = b + c) : a = b := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c] at h
  exact add_left_cancel h

theorem mul_zero (a : K) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← OrderedField.left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : K) : 0 * a = 0 := by
  rw [OrderedField.mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : K} (h : a + b = 0) : -a = b := by
  have h1 : (-a) + (a + b) = (-a) + 0 := congrArg (fun t => (-a) + t) h
  rw [← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add, add_zero] at h1
  exact h1.symm

theorem neg_zero : -(0 : K) = 0 :=
  neg_eq_of_add_eq_zero (add_zero 0)

theorem neg_neg (a : K) : -(-a) = a :=
  neg_eq_of_add_eq_zero (neg_add_cancel a)

theorem neg_add (a b : K) : -(a + b) = (-a) + (-b) := by
  apply neg_eq_of_add_eq_zero
  rw [OrderedField.add_assoc, ← OrderedField.add_assoc b (-a) (-b),
      OrderedField.add_comm b (-a), OrderedField.add_assoc (-a) b (-b),
      OrderedField.add_neg_cancel, add_zero, OrderedField.add_neg_cancel]

theorem mul_neg (a b : K) : a * (-b) = -(a * b) := by
  symm; apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, OrderedField.add_neg_cancel, mul_zero]

theorem neg_mul (a b : K) : (-a) * b = -(a * b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem neg_mul_neg (a b : K) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem sub_self (a : K) : a - a = 0 := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_neg_cancel]

theorem sub_zero (a : K) : a - 0 = a := by
  rw [OrderedField.sub_eq_add_neg, neg_zero, add_zero]

theorem zero_sub (a : K) : 0 - a = -a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.zero_add]

theorem sub_add_cancel (a b : K) : (a - b) + b = a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero]

theorem add_sub_cancel (a b : K) : (a + b) - b = a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero]

theorem left_distrib_sub (a b c : K) : a * (b - c) = a * b - a * c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, mul_neg, ← OrderedField.sub_eq_add_neg]

theorem right_distrib_sub (a b c : K) : (a - b) * c = a * c - b * c := by
  rw [OrderedField.mul_comm, left_distrib_sub, OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem le_of_lt {a b : K} (h : a < b) : a ≤ b :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).1

theorem not_le_of_lt {a b : K} (h : a < b) : ¬ b ≤ a :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).2

theorem lt_irrefl (a : K) : ¬ a < a := fun h => not_le_of_lt h (OrderedField.le_refl a)

theorem ne_of_lt {a b : K} (h : a < b) : a ≠ b := fun heq => by
  subst heq; exact lt_irrefl a h

theorem ne_of_gt {a b : K} (h : b < a) : a ≠ b := fun heq => by
  subst heq; exact lt_irrefl a h

theorem lt_of_le_of_lt {a b c : K} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨OrderedField.le_trans h1 (le_of_lt h2), fun hca => not_le_of_lt h2 (OrderedField.le_trans hca h1)⟩

theorem lt_of_lt_of_le {a b c : K} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨OrderedField.le_trans (le_of_lt h1) h2, fun hca => not_le_of_lt h1 (OrderedField.le_trans h2 hca)⟩

theorem lt_trans {a b c : K} (h1 : a < b) (h2 : b < c) : a < c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

theorem lt_of_not_le {a b : K} (h : ¬ b ≤ a) : a < b := by
  rw [OrderedField.lt_iff_le_not_le]
  cases OrderedField.le_total a b with
  | inl hab => exact ⟨hab, h⟩
  | inr hba => exact absurd hba h

theorem le_of_not_lt {a b : K} (h : ¬ b < a) : a ≤ b := by
  cases OrderedField.le_total a b with
  | inl hab => exact hab
  | inr hba =>
    by_cases h' : a ≤ b
    · exact h'
    · exact absurd ((OrderedField.lt_iff_le_not_le b a).mpr ⟨hba, h'⟩) h

theorem add_le_add_right {a b : K} (h : a ≤ b) (c : K) : a + c ≤ b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left h c

theorem add_le_add {a b c d : K} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OrderedField.le_trans (add_le_add_right h1 c) (OrderedField.add_le_add_left h2 b)

theorem add_lt_add_left {a b : K} (h : a < b) (c : K) : c + a < c + b := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.add_le_add_left (le_of_lt h) c, fun hle => ?_⟩
  have h2 := OrderedField.add_le_add_left hle (-c)
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, neg_add_cancel,
      OrderedField.zero_add, OrderedField.zero_add] at h2
  exact not_le_of_lt h h2

theorem add_lt_add_right {a b : K} (h : a < b) (c : K) : a + c < b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_lt_add_left h c

theorem add_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a + b := by
  have h1 := add_lt_add_left hb a
  rw [add_zero] at h1
  exact lt_trans ha h1

theorem add_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h1 := add_le_add ha hb
  rw [add_zero] at h1
  exact h1

theorem sub_nonneg {a b : K} : 0 ≤ a - b ↔ b ≤ a := by
  constructor
  · intro h
    have h1 := add_le_add_right h b
    rw [OrderedField.zero_add, sub_add_cancel] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right h (-b)
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at h1
    exact h1

theorem sub_pos {a b : K} : 0 < a - b ↔ b < a := by
  constructor
  · intro h
    have h1 := add_lt_add_right h b
    rw [OrderedField.zero_add, sub_add_cancel] at h1
    exact h1
  · intro h
    have h1 := add_lt_add_right h (-b)
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at h1
    exact h1

theorem neg_le_neg {a b : K} (h : a ≤ b) : -b ≤ -a := by
  have h1 := sub_nonneg.mpr h
  have h2 : (-a) - (-b) = b - a := by
    rw [OrderedField.sub_eq_add_neg, neg_neg, OrderedField.add_comm, ← OrderedField.sub_eq_add_neg]
  exact sub_nonneg.mp (h2 ▸ h1)

theorem neg_nonneg_of_nonpos {a : K} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

theorem neg_pos_of_neg {a : K} (h : a < 0) : 0 < -a := by
  have h1 := sub_pos.mpr h; rw [zero_sub] at h1; exact h1

theorem mul_le_mul_of_nonneg_left {a b c : K} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  have h1 := OrderedField.mul_nonneg hc (sub_nonneg.mpr h)
  rw [left_distrib_sub] at h1
  exact sub_nonneg.mp h1

theorem mul_le_mul_of_nonneg_right {a b c : K} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem mul_lt_mul_of_pos_left {a b c : K} (h : a < b) (hc : 0 < c) : c * a < c * b := by
  have h1 := OrderedField.mul_pos hc (sub_pos.mpr h)
  rw [left_distrib_sub] at h1
  exact sub_pos.mp h1

theorem mul_lt_mul_of_pos_right {a b c : K} (h : a < b) (hc : 0 < c) : a * c < b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

theorem sq_nonneg (a : K) : 0 ≤ a * a := by
  cases OrderedField.le_total 0 a with
  | inl h => exact OrderedField.mul_nonneg h h
  | inr h =>
    have hn := neg_nonneg_of_nonpos h
    have h2 := OrderedField.mul_nonneg hn hn
    rw [neg_mul_neg] at h2
    exact h2

theorem sq_pos_of_ne_zero {a : K} (ha : a ≠ 0) : 0 < a * a := by
  cases OrderedField.le_total 0 a with
  | inl h =>
    have hp : 0 < a := lt_of_not_le (fun h0 => ha (OrderedField.le_antisymm h0 h))
    exact OrderedField.mul_pos hp hp
  | inr h =>
    have hn : a < 0 := lt_of_not_le (fun h0 => ha (OrderedField.le_antisymm h h0))
    have hnp := neg_pos_of_neg hn
    have h2 := OrderedField.mul_pos hnp hnp
    rw [neg_mul_neg] at h2
    exact h2

theorem mul_eq_zero_iff {a b : K} : a * b = 0 ↔ a = 0 ∨ b = 0 := by
  constructor
  · intro h
    by_cases ha : a = 0
    · exact Or.inl ha
    · by_cases hb : b = 0
      · exact Or.inr hb
      · exfalso
        have hsq := OrderedField.mul_pos (sq_pos_of_ne_zero ha) (sq_pos_of_ne_zero hb)
        have hre : (a * a) * (b * b) = (a * b) * (a * b) := by ac_rfl
        rw [hre, h, mul_zero] at hsq
        exact lt_irrefl 0 hsq
  · rintro (rfl | rfl)
    · exact zero_mul b
    · exact mul_zero a

theorem mul_right_cancel {a b c : K} (hc : c ≠ 0) (h : a * c = b * c) : a = b := by
  have h1 : (a - b) * c = 0 := by rw [right_distrib_sub, h, sub_self]
  cases mul_eq_zero_iff.mp h1 with
  | inl hab =>
    have h2 := congrArg (fun t => t + b) hab
    rw [sub_add_cancel, OrderedField.zero_add] at h2
    exact h2
  | inr hc0 => exact absurd hc0 hc

theorem mul_left_cancel {a b c : K} (hc : c ≠ 0) (h : c * a = c * b) : a = b := by
  rw [OrderedField.mul_comm c a, OrderedField.mul_comm c b] at h
  exact mul_right_cancel hc h

theorem div_mul_cancel (a : K) {b : K} (hb : b ≠ 0) : (a / b) * b = a :=
  OrderedField.div_eq_mul_inv a b hb

theorem mul_div_cancel (a : K) {b : K} (hb : b ≠ 0) : b * (a / b) = a := by
  rw [OrderedField.mul_comm]; exact div_mul_cancel a hb

theorem div_eq_iff {a b c : K} (hb : b ≠ 0) : a / b = c ↔ a = c * b := by
  constructor
  · intro h; rw [← h, div_mul_cancel a hb]
  · intro h; apply mul_right_cancel hb; rw [div_mul_cancel a hb, h]

theorem div_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  apply lt_of_not_le
  intro hle
  have h1 := mul_le_mul_of_nonneg_right hle (le_of_lt hb)
  rw [div_mul_cancel a (ne_of_gt hb), zero_mul] at h1
  exact not_le_of_lt ha h1

theorem div_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  apply le_of_not_lt
  intro hlt
  have h1 := mul_lt_mul_of_pos_right hlt hb
  rw [div_mul_cancel a (ne_of_gt hb), zero_mul] at h1
  exact not_le_of_lt h1 ha

theorem div_le_div_of_nonneg_right {a b c : K} (h : a ≤ b) (hc : 0 < c) : a / c ≤ b / c := by
  have h1 := div_nonneg (sub_nonneg.mpr h) hc
  have h2 : (b - a) / c = b / c - a / c := by
    apply mul_right_cancel (ne_of_gt hc)
    rw [div_mul_cancel _ (ne_of_gt hc), right_distrib_sub,
        div_mul_cancel _ (ne_of_gt hc), div_mul_cancel _ (ne_of_gt hc)]
  rw [h2] at h1
  exact sub_nonneg.mp h1

theorem div_add_div_same (a b : K) {c : K} (hc : c ≠ 0) : a / c + b / c = (a + b) / c := by
  apply mul_right_cancel hc
  rw [right_distrib, div_mul_cancel _ hc, div_mul_cancel _ hc, div_mul_cancel _ hc]

theorem div_sub_div_same (a b : K) {c : K} (hc : c ≠ 0) : a / c - b / c = (a - b) / c := by
  apply mul_right_cancel hc
  rw [right_distrib_sub, div_mul_cancel _ hc, div_mul_cancel _ hc, div_mul_cancel _ hc]

theorem mul_div_assoc (a b : K) {c : K} (hc : c ≠ 0) : a * (b / c) = (a * b) / c := by
  apply mul_right_cancel hc
  rw [OrderedField.mul_assoc, div_mul_cancel _ hc, div_mul_cancel _ hc]

theorem div_mul_div {a b c d : K} (hb : b ≠ 0) (hd : d ≠ 0) :
    (a / b) * (c / d) = (a * c) / (b * d) := by
  have hbd : b * d ≠ 0 := fun h => by
    cases mul_eq_zero_iff.mp h with
    | inl h1 => exact hb h1
    | inr h2 => exact hd h2
  apply mul_right_cancel hbd
  rw [div_mul_cancel _ hbd]
  have hre : (a / b) * (c / d) * (b * d) = ((a / b) * b) * ((c / d) * d) := by ac_rfl
  rw [hre, div_mul_cancel _ hb, div_mul_cancel _ hd]

theorem add_div_add_eq {a b c d : K} (hb : b ≠ 0) (hd : d ≠ 0) :
    a / b + c / d = (a * d + c * b) / (b * d) := by
  have hbd : b * d ≠ 0 := fun h => by
    cases mul_eq_zero_iff.mp h with
    | inl h1 => exact hb h1
    | inr h2 => exact hd h2
  apply mul_right_cancel hbd
  rw [right_distrib, div_mul_cancel _ hbd]
  have h1 : (a / b) * (b * d) = ((a / b) * b) * d := by ac_rfl
  have h2 : (c / d) * (b * d) = ((c / d) * d) * b := by ac_rfl
  rw [h1, h2, div_mul_cancel _ hb, div_mul_cancel _ hd]

theorem neg_div (a : K) {b : K} (hb : b ≠ 0) : -(a / b) = (-a) / b := by
  apply mul_right_cancel hb
  rw [neg_mul, div_mul_cancel _ hb, div_mul_cancel _ hb]

theorem div_self {a : K} (ha : a ≠ 0) : a / a = 1 := by
  apply mul_right_cancel ha
  rw [div_mul_cancel _ ha, OrderedField.one_mul]

/-- Canonical embedding `Nat → K`. -/
def ofNat (K : Type u) [OrderedField K] : Nat → K
  | 0 => 0
  | n + 1 => ofNat K n + 1

/-- Canonical embedding `Int → K`. -/
def ofInt (K : Type u) [OrderedField K] : Int → K
  | Int.ofNat n => ofNat K n
  | Int.negSucc n => -(ofNat K (n + 1))

theorem ofNat_zero : ofNat K 0 = 0 := rfl
theorem ofNat_one : ofNat K 1 = 1 := OrderedField.zero_add 1

theorem ofNat_add (m n : Nat) : ofNat K (m + n) = ofNat K m + ofNat K n := by
  induction n with
  | zero => rw [Nat.add_zero, ofNat_zero, add_zero]
  | succ n ih =>
    rw [Nat.add_succ, ofNat, ih, ofNat, OrderedField.add_assoc]

theorem ofNat_mul (m n : Nat) : ofNat K (m * n) = ofNat K m * ofNat K n := by
  induction n with
  | zero => rw [Nat.mul_zero, ofNat_zero, mul_zero]
  | succ n ih =>
    rw [Nat.mul_succ, ofNat_add, ih, ofNat, OrderedField.left_distrib, mul_one]

theorem ofNat_pos {n : Nat} (h : 0 < n) : (0 : K) < ofNat K n := by
  induction n with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero => rw [ofNat_one]; exact OrderedField.zero_lt_one
    | succ m =>
      rw [ofNat]
      exact add_pos (ih (Nat.succ_pos m)) OrderedField.zero_lt_one

theorem ofNat_nonneg (n : Nat) : (0 : K) ≤ ofNat K n := by
  cases n with
  | zero => exact OrderedField.le_refl 0
  | succ k => exact le_of_lt (ofNat_pos (Nat.succ_pos k))

theorem ofNat_ne_zero {n : Nat} (h : 0 < n) : ofNat K n ≠ 0 :=
  ne_of_gt (ofNat_pos h)

theorem ofInt_ofNat (n : Nat) : ofInt K (Int.ofNat n) = ofNat K n := rfl
theorem ofInt_natCast (n : Nat) : ofInt K (n : Int) = ofNat K n := rfl

theorem ofInt_neg (a : Int) : ofInt K (-a) = -(ofInt K a) := by
  cases a with
  | ofNat n =>
    cases n with
    | zero => exact neg_zero.symm
    | succ k => rfl
  | negSucc n =>
    show ofNat K (n + 1) = -(-(ofNat K (n + 1)))
    exact (neg_neg _).symm

theorem ofInt_add (a b : Int) : ofInt K (a + b) = ofInt K a + ofInt K b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      show ofNat K (m + n) = ofNat K m + ofNat K n
      exact ofNat_add m n
    | negSucc n =>
      show ofInt K (Int.subNatNat m (n + 1)) = ofNat K m + -(ofNat K (n + 1))
      by_cases h : n + 1 ≤ m
      · have hsub : Int.subNatNat m (n + 1) = Int.ofNat (m - (n + 1)) := by
          unfold Int.subNatNat
          have h0 : (n + 1) - m = 0 := Nat.sub_eq_zero_of_le h
          rw [h0]
        rw [hsub, ofInt_ofNat]
        apply add_right_cancel (c := ofNat K (n + 1))
        rw [← ofNat_add, Nat.sub_add_cancel h, OrderedField.add_assoc, neg_add_cancel, add_zero]
      · have hlt : m < n + 1 := Nat.lt_of_not_ge h
        have hpos : 0 < (n + 1) - m := Nat.sub_pos_of_lt hlt
        obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hpos)
        have hsub : Int.subNatNat m (n + 1) = Int.negSucc k := by
          unfold Int.subNatNat; rw [hk]
        rw [hsub]
        show -(ofNat K (k + 1)) = ofNat K m + -(ofNat K (n + 1))
        apply add_right_cancel (c := ofNat K (n + 1))
        rw [OrderedField.add_assoc, neg_add_cancel, add_zero]
        have hsum : (n + 1) = (k + 1) + m := by omega
        rw [hsum, ofNat_add (k + 1) m, ← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add]
  | negSucc m =>
    cases b with
    | ofNat n =>
      have hcomm : Int.negSucc m + Int.ofNat n = Int.ofNat n + Int.negSucc m := Int.add_comm _ _
      rw [hcomm, OrderedField.add_comm]
      by_cases h : m + 1 ≤ n
      · have hsub : Int.subNatNat n (m + 1) = Int.ofNat (n - (m + 1)) := by
          unfold Int.subNatNat; rw [Nat.sub_eq_zero_of_le h]
        show ofInt K (Int.subNatNat n (m + 1)) = ofNat K n + -(ofNat K (m + 1))
        rw [hsub, ofInt_ofNat]
        apply add_right_cancel (c := ofNat K (m + 1))
        rw [← ofNat_add, Nat.sub_add_cancel h, OrderedField.add_assoc, neg_add_cancel, add_zero]
      · have hlt : n < m + 1 := Nat.lt_of_not_ge h
        obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt (Nat.sub_pos_of_lt hlt))
        have hsub : Int.subNatNat n (m + 1) = Int.negSucc k := by
          unfold Int.subNatNat; rw [hk]
        show ofInt K (Int.subNatNat n (m + 1)) = ofNat K n + -(ofNat K (m + 1))
        rw [hsub]
        show -(ofNat K (k + 1)) = ofNat K n + -(ofNat K (m + 1))
        apply add_right_cancel (c := ofNat K (m + 1))
        rw [OrderedField.add_assoc, neg_add_cancel, add_zero]
        have hsum : m + 1 = (k + 1) + n := by omega
        rw [hsum, ofNat_add (k + 1) n, ← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add]
    | negSucc n =>
      have hneg : Int.negSucc m + Int.negSucc n = Int.negSucc (m + n + 1) := rfl
      rw [hneg]
      show -(ofNat K (m + n + 1 + 1)) = -(ofNat K (m + 1)) + -(ofNat K (n + 1))
      have hsum : m + n + 1 + 1 = (m + 1) + (n + 1) := by omega
      rw [hsum, ofNat_add, neg_add]

theorem ofInt_sub (a b : Int) : ofInt K (a - b) = ofInt K a - ofInt K b := by
  rw [Int.sub_eq_add_neg, ofInt_add, ofInt_neg, ← OrderedField.sub_eq_add_neg]

theorem ofInt_mul (a b : Int) : ofInt K (a * b) = ofInt K a * ofInt K b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n => exact ofNat_mul m n
    | negSucc n =>
      have h : Int.ofNat m * Int.negSucc n = -(Int.ofNat (m * (n + 1))) := by
        change Int.ofNat m * (-(Int.ofNat (n + 1))) = -(Int.ofNat (m * (n + 1)))
        rw [Int.mul_neg]; rfl
      rw [h, ofInt_neg, ofInt_ofNat, ofNat_mul, ofInt_ofNat]
      show -(ofNat K m * ofNat K (n + 1)) = ofNat K m * -(ofNat K (n + 1))
      rw [mul_neg]
  | negSucc m =>
    cases b with
    | ofNat n =>
      have h : Int.negSucc m * Int.ofNat n = -(Int.ofNat ((m + 1) * n)) := by
        change (-(Int.ofNat (m + 1))) * Int.ofNat n = -(Int.ofNat ((m + 1) * n))
        rw [Int.neg_mul]; rfl
      rw [h, ofInt_neg, ofInt_ofNat, ofNat_mul, ofInt_ofNat]
      show -(ofNat K (m + 1) * ofNat K n) = -(ofNat K (m + 1)) * ofNat K n
      rw [neg_mul]
    | negSucc n =>
      have h : Int.negSucc m * Int.negSucc n = Int.ofNat ((m + 1) * (n + 1)) := by
        change (-(Int.ofNat (m + 1))) * (-(Int.ofNat (n + 1))) = Int.ofNat ((m + 1) * (n + 1))
        rw [Int.neg_mul_neg]; rfl
      rw [h, ofInt_ofNat, ofNat_mul]
      show ofNat K (m + 1) * ofNat K (n + 1) = -(ofNat K (m + 1)) * -(ofNat K (n + 1))
      rw [neg_mul_neg]

theorem ofInt_le_of_le {a b : Int} (h : a ≤ b) : ofInt K a ≤ ofInt K b := by
  have hd : 0 ≤ b - a := Int.sub_nonneg.mpr h
  obtain ⟨k, hk⟩ := Int.eq_ofNat_of_zero_le hd
  have h1 : ofInt K (b - a) = ofNat K k := by rw [hk]; rfl
  rw [ofInt_sub] at h1
  exact sub_nonneg.mp (h1 ▸ ofNat_nonneg k)

theorem ofInt_lt_of_lt {a b : Int} (h : a < b) : ofInt K a < ofInt K b := by
  have hd : 0 < b - a := Int.sub_pos.mpr h
  obtain ⟨k, hk⟩ := Int.eq_ofNat_of_zero_le (Int.le_of_lt hd)
  have hkpos : 0 < k := by omega
  have h1 : ofInt K (b - a) = ofNat K k := by rw [hk]; rfl
  rw [ofInt_sub] at h1
  exact sub_pos.mp (h1 ▸ ofNat_pos hkpos)

end FieldProps

/-! ## Section 2: Exact Rational Numbers `QRat` & Concrete `OrderedField` Witness -/

/-- Exact rational number `num / den` with strictly positive denominator `den > 0`.
    Canonical operations reduce by `Nat.gcd` to keep kernel bit-widths minimal. -/
structure QRat where
  num : Int
  den : Nat
  den_pos : 0 < den
deriving Repr

namespace QRat

def mkNorm (n : Int) (d : Nat) (hd : 0 < d) : QRat :=
  if n == 0 then
    ⟨0, 1, by omega⟩
  else
    let g := Nat.gcd n.natAbs d
    if hg : 0 < g then
      ⟨n / (g : Int), d / g, Nat.div_pos (Nat.le_of_dvd hd (Nat.gcd_dvd_right _ _)) hg⟩
    else
      ⟨n, d, hd⟩

def ofInt (n : Int) : QRat := ⟨n, 1, by omega⟩
def ofNat (n : Nat) : QRat := ⟨(n : Int), 1, by omega⟩
def zero : QRat := ⟨0, 1, by omega⟩
def one : QRat := ⟨1, 1, by omega⟩

def neg (a : QRat) : QRat := ⟨-a.num, a.den, a.den_pos⟩

def add (a b : QRat) : QRat :=
  mkNorm (a.num * (b.den : Int) + b.num * (a.den : Int)) (a.den * b.den)
    (Nat.mul_pos a.den_pos b.den_pos)

def sub (a b : QRat) : QRat :=
  mkNorm (a.num * (b.den : Int) - b.num * (a.den : Int)) (a.den * b.den)
    (Nat.mul_pos a.den_pos b.den_pos)

def mul (a b : QRat) : QRat :=
  mkNorm (a.num * b.num) (a.den * b.den) (Nat.mul_pos a.den_pos b.den_pos)

def inv (a : QRat) : QRat :=
  if h : a.num > 0 then
    mkNorm (a.den : Int) a.num.natAbs (by omega)
  else if h2 : a.num < 0 then
    mkNorm (-(a.den : Int)) a.num.natAbs (by omega)
  else
    zero

def div (a b : QRat) : QRat := mul a (inv b)

def leB (a b : QRat) : Bool := decide (a.num * (b.den : Int) ≤ b.num * (a.den : Int))
def ltB (a b : QRat) : Bool := decide (a.num * (b.den : Int) < b.num * (a.den : Int))
def eqB (a b : QRat) : Bool := decide (a.num * (b.den : Int) = b.num * (a.den : Int))

instance : Zero QRat := ⟨zero⟩
instance : One QRat := ⟨one⟩
instance : Neg QRat := ⟨neg⟩
instance : Add QRat := ⟨add⟩
instance : Sub QRat := ⟨sub⟩
instance : Mul QRat := ⟨mul⟩
instance : Div QRat := ⟨div⟩

/-- Order-preserving field homomorphism `QRat → K`. -/
def toField (K : Type u) [OrderedField K] (q : QRat) : K :=
  Fp4Cert.ofInt K q.num / Fp4Cert.ofNat K q.den

theorem mkNorm_toField {K : Type u} [OrderedField K] (n : Int) (d : Nat) (hd : 0 < d) :
    (mkNorm n d hd).toField K = Fp4Cert.ofInt K n / Fp4Cert.ofNat K d := by
  unfold mkNorm toField
  by_cases hn : n = 0
  · subst hn
    simp only [beq_self_eq_true, ↓reduceIte]
    have h1 : Fp4Cert.ofNat K 1 = (1 : K) := ofNat_one
    have h0 : Fp4Cert.ofInt K 0 = (0 : K) := rfl
    rw [h0, h1]
    apply mul_right_cancel (ofNat_ne_zero hd)
    rw [div_mul_cancel _ (ofNat_ne_zero hd)]
    have h01 : (0 : K) / 1 = 0 := by
      apply mul_right_cancel (ne_of_gt OrderedField.zero_lt_one)
      rw [div_mul_cancel _ (ne_of_gt OrderedField.zero_lt_one), zero_mul]
    rw [h01, zero_mul]
  · have hbeq : (n == 0) = false := beq_false_of_ne hn
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
    split
    · rename_i hg
      dsimp only
      let g := Nat.gcd n.natAbs d
      have hgd : g ∣ d := Nat.gcd_dvd_right n.natAbs d
      have hgn : g ∣ n.natAbs := Nat.gcd_dvd_left n.natAbs d
      have hdg_pos : 0 < d / g := Nat.div_pos (Nat.le_of_dvd hd hgd) hg
      have hd_eq : (d / g) * g = d := Nat.div_mul_cancel hgd
      have hn_eq : (n / (g : Int)) * (g : Int) = n := by
        have hg_dvd_n : (g : Int) ∣ n := Int.ofNat_dvd_left.mpr hgn
        exact Int.ediv_mul_cancel hg_dvd_n
      have hfac : Fp4Cert.ofNat K d = Fp4Cert.ofNat K (d / g) * Fp4Cert.ofNat K g := by
        rw [← ofNat_mul, hd_eq]
      apply mul_right_cancel (ofNat_ne_zero hd)
      rw [div_mul_cancel _ (ofNat_ne_zero hd)]
      rw [hfac, ← OrderedField.mul_assoc]
      change (Fp4Cert.ofInt K (n / (g : Int)) / Fp4Cert.ofNat K (d / g) * Fp4Cert.ofNat K (d / g)) *
             Fp4Cert.ofNat K g = Fp4Cert.ofInt K n
      rw [div_mul_cancel _ (ofNat_ne_zero hdg_pos), ← ofInt_natCast g, ← ofInt_mul, hn_eq]
    · rfl

theorem toField_zero {K : Type u} [OrderedField K] : (0 : QRat).toField K = 0 := by
  change Fp4Cert.ofInt K 0 / Fp4Cert.ofNat K 1 = 0
  have h1 : Fp4Cert.ofNat K 1 = (1 : K) := ofNat_one
  rw [h1]
  apply mul_right_cancel (ne_of_gt OrderedField.zero_lt_one)
  rw [div_mul_cancel _ (ne_of_gt OrderedField.zero_lt_one), zero_mul]; rfl

theorem toField_one {K : Type u} [OrderedField K] : (1 : QRat).toField K = 1 := by
  change Fp4Cert.ofInt K 1 / Fp4Cert.ofNat K 1 = 1
  have h1 : Fp4Cert.ofNat K 1 = (1 : K) := ofNat_one
  have h1i : Fp4Cert.ofInt K 1 = (1 : K) := ofNat_one
  rw [h1, h1i]
  exact div_self (ne_of_gt OrderedField.zero_lt_one)

theorem toField_ofInt {K : Type u} [OrderedField K] (n : Int) :
    (QRat.ofInt n).toField K = Fp4Cert.ofInt K n := by
  change Fp4Cert.ofInt K n / Fp4Cert.ofNat K 1 = Fp4Cert.ofInt K n
  have h1 : Fp4Cert.ofNat K 1 = (1 : K) := ofNat_one
  rw [h1]
  apply mul_right_cancel (ne_of_gt OrderedField.zero_lt_one)
  rw [div_mul_cancel _ (ne_of_gt OrderedField.zero_lt_one), mul_one]

theorem toField_neg {K : Type u} [OrderedField K] (a : QRat) :
    (-a).toField K = -(a.toField K) := by
  change Fp4Cert.ofInt K (-a.num) / Fp4Cert.ofNat K a.den = -(Fp4Cert.ofInt K a.num / Fp4Cert.ofNat K a.den)
  rw [ofInt_neg, neg_div _ (ofNat_ne_zero a.den_pos)]

theorem toField_add {K : Type u} [OrderedField K] (a b : QRat) :
    (a + b).toField K = a.toField K + b.toField K := by
  change (mkNorm _ _ _).toField K = a.toField K + b.toField K
  rw [mkNorm_toField]
  unfold toField
  rw [add_div_add_eq (ofNat_ne_zero a.den_pos) (ofNat_ne_zero b.den_pos),
      ofInt_add, ofInt_mul, ofInt_mul, ofInt_natCast, ofInt_natCast, ofNat_mul]

theorem toField_sub {K : Type u} [OrderedField K] (a b : QRat) :
    (a - b).toField K = a.toField K - b.toField K := by
  change (mkNorm _ _ _).toField K = a.toField K - b.toField K
  rw [mkNorm_toField]
  unfold toField
  rw [OrderedField.sub_eq_add_neg, neg_div _ (ofNat_ne_zero b.den_pos),
      add_div_add_eq (ofNat_ne_zero a.den_pos) (ofNat_ne_zero b.den_pos),
      ofInt_sub, ofInt_mul, ofInt_mul, ofInt_natCast, ofInt_natCast, ofNat_mul,
      neg_mul, OrderedField.sub_eq_add_neg]

theorem toField_mul {K : Type u} [OrderedField K] (a b : QRat) :
    (a * b).toField K = a.toField K * b.toField K := by
  change (mkNorm _ _ _).toField K = a.toField K * b.toField K
  rw [mkNorm_toField]
  unfold toField
  rw [div_mul_div (ofNat_ne_zero a.den_pos) (ofNat_ne_zero b.den_pos), ofInt_mul, ofNat_mul]

theorem toField_inv {K : Type u} [OrderedField K] (b : QRat) (hb : b.num ≠ 0) :
    (b.inv).toField K * b.toField K = 1 := by
  unfold inv
  by_cases hp : b.num > 0
  · simp only [hp, ↓reduceDIte, mkNorm_toField]
    unfold toField
    have e : (b.num.natAbs : Int) = b.num := by omega
    have hpos : 0 < b.num.natAbs := by omega
    rw [div_mul_div (ofNat_ne_zero hpos) (ofNat_ne_zero b.den_pos), ofInt_natCast,
        ← ofInt_natCast b.num.natAbs, e, OrderedField.mul_comm (Fp4Cert.ofNat K b.den)]
    have hnz : Fp4Cert.ofInt K b.num * Fp4Cert.ofNat K b.den ≠ 0 := by
      intro h0
      cases mul_eq_zero_iff.mp h0 with
      | inl h1 =>
        have hlt := ofInt_lt_of_lt (K := K) hp
        exact ne_of_gt hlt h1
      | inr h2 => exact ofNat_ne_zero b.den_pos h2
    exact div_self hnz
  · have hn : b.num < 0 := by omega
    simp only [hp, hn, ↓reduceDIte, mkNorm_toField]
    unfold toField
    have e : (b.num.natAbs : Int) = -b.num := by omega
    have hpos : 0 < b.num.natAbs := by omega
    rw [div_mul_div (ofNat_ne_zero hpos) (ofNat_ne_zero b.den_pos), ofInt_neg, ofInt_natCast,
        ← ofInt_natCast b.num.natAbs, e, ofInt_neg, neg_mul, neg_mul, OrderedField.mul_comm (Fp4Cert.ofNat K b.den)]
    have hnz : -(Fp4Cert.ofInt K b.num * Fp4Cert.ofNat K b.den) ≠ 0 := by
      intro h0
      have h1 : Fp4Cert.ofInt K b.num * Fp4Cert.ofNat K b.den = 0 := by
        have := congrArg Neg.neg h0; rwa [neg_neg, neg_zero] at this
      cases mul_eq_zero_iff.mp h1 with
      | inl h2 => exact ne_of_lt (ofInt_lt_of_lt (K := K) hn) h2
      | inr h2 => exact ofNat_ne_zero b.den_pos h2
    exact div_self hnz

theorem toField_div {K : Type u} [OrderedField K] (a b : QRat) (hb : b.num ≠ 0) :
    (QRat.div a b).toField K = a.toField K / b.toField K := by
  have hbK : b.toField K ≠ 0 := by
    intro h0
    have h1 := toField_inv (K := K) b hb
    rw [h0, mul_zero] at h1
    exact ne_of_lt OrderedField.zero_lt_one h1
  apply mul_right_cancel hbK
  rw [div_mul_cancel _ hbK]
  change (a * b.inv).toField K * b.toField K = a.toField K
  rw [toField_mul, OrderedField.mul_assoc, toField_inv b hb, mul_one]

theorem leB_sound {K : Type u} [OrderedField K] {a b : QRat} (h : leB a b = true) :
    a.toField K ≤ b.toField K := by
  have hint : a.num * (b.den : Int) ≤ b.num * (a.den : Int) := of_decide_eq_true h
  have hk : Fp4Cert.ofInt K (a.num * (b.den : Int)) ≤ Fp4Cert.ofInt K (b.num * (a.den : Int)) :=
    ofInt_le_of_le hint
  rw [ofInt_mul, ofInt_mul, ofInt_natCast, ofInt_natCast] at hk
  have hbd : (0 : K) < Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den :=
    OrderedField.mul_pos (ofNat_pos a.den_pos) (ofNat_pos b.den_pos)
  have hdiv := div_le_div_of_nonneg_right hk hbd
  have hL : (Fp4Cert.ofInt K a.num * Fp4Cert.ofNat K b.den) /
            (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) = a.toField K := by
    unfold toField
    apply mul_right_cancel (ne_of_gt hbd)
    rw [div_mul_cancel _ (ne_of_gt hbd)]
    have hre : Fp4Cert.ofInt K a.num / Fp4Cert.ofNat K a.den *
               (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) =
               (Fp4Cert.ofInt K a.num / Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K a.den) *
               Fp4Cert.ofNat K b.den := by ac_rfl
    rw [hre, div_mul_cancel _ (ofNat_ne_zero a.den_pos)]
  have hR : (Fp4Cert.ofInt K b.num * Fp4Cert.ofNat K a.den) /
            (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) = b.toField K := by
    unfold toField
    apply mul_right_cancel (ne_of_gt hbd)
    rw [div_mul_cancel _ (ne_of_gt hbd)]
    have hre : Fp4Cert.ofInt K b.num / Fp4Cert.ofNat K b.den *
               (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) =
               (Fp4Cert.ofInt K b.num / Fp4Cert.ofNat K b.den * Fp4Cert.ofNat K b.den) *
               Fp4Cert.ofNat K a.den := by ac_rfl
    rw [hre, div_mul_cancel _ (ofNat_ne_zero b.den_pos)]
  rw [hL, hR] at hdiv
  exact hdiv

theorem ltB_sound {K : Type u} [OrderedField K] {a b : QRat} (h : ltB a b = true) :
    a.toField K < b.toField K := by
  have hint : a.num * (b.den : Int) < b.num * (a.den : Int) := of_decide_eq_true h
  have hk : Fp4Cert.ofInt K (a.num * (b.den : Int)) < Fp4Cert.ofInt K (b.num * (a.den : Int)) :=
    ofInt_lt_of_lt hint
  rw [ofInt_mul, ofInt_mul, ofInt_natCast, ofInt_natCast] at hk
  have hbd : (0 : K) < Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den :=
    OrderedField.mul_pos (ofNat_pos a.den_pos) (ofNat_pos b.den_pos)
  apply lt_of_not_le
  intro hle
  have hm := mul_le_mul_of_nonneg_right hle (le_of_lt hbd)
  unfold toField at hm
  have hL : Fp4Cert.ofInt K b.num / Fp4Cert.ofNat K b.den *
            (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) =
            Fp4Cert.ofInt K b.num * Fp4Cert.ofNat K a.den := by
    have hre : Fp4Cert.ofInt K b.num / Fp4Cert.ofNat K b.den *
               (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) =
               (Fp4Cert.ofInt K b.num / Fp4Cert.ofNat K b.den * Fp4Cert.ofNat K b.den) *
               Fp4Cert.ofNat K a.den := by ac_rfl
    rw [hre, div_mul_cancel _ (ofNat_ne_zero b.den_pos)]
  have hR : Fp4Cert.ofInt K a.num / Fp4Cert.ofNat K a.den *
            (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) =
            Fp4Cert.ofInt K a.num * Fp4Cert.ofNat K b.den := by
    have hre : Fp4Cert.ofInt K a.num / Fp4Cert.ofNat K a.den *
               (Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K b.den) =
               (Fp4Cert.ofInt K a.num / Fp4Cert.ofNat K a.den * Fp4Cert.ofNat K a.den) *
               Fp4Cert.ofNat K b.den := by ac_rfl
    rw [hre, div_mul_cancel _ (ofNat_ne_zero a.den_pos)]
  rw [hL, hR] at hm
  exact not_le_of_lt hk hm

theorem eqB_sound {K : Type u} [OrderedField K] {a b : QRat} (h : eqB a b = true) :
    a.toField K = b.toField K := by
  have hint : a.num * (b.den : Int) = b.num * (a.den : Int) := of_decide_eq_true h
  have h1 : leB a b = true := decide_eq_true (Int.le_of_eq hint)
  have h2 : leB b a = true := decide_eq_true (Int.le_of_eq hint.symm)
  exact OrderedField.le_antisymm (leB_sound h1) (leB_sound h2)

end QRat

/-! ## Section 3: Concrete Non-Vacuous Inhabitant `OrderedField QField` (Quotient of `QRat`) -/

/-- Exact equivalence relation on `QRat` (`a.num * b.den = b.num * a.den`) proving `OrderedField`
    is non-vacuously inhabited by the field of rational numbers `ℚ` without Mathlib. -/
def qratRel (a b : QRat) : Prop := a.num * (b.den : Int) = b.num * (a.den : Int)

private theorem qratRel_equiv : Equivalence qratRel where
  refl _ := rfl
  symm h := h.symm
  trans {a b c} h1 h2 := by
    have hb : (b.den : Int) ≠ 0 := by have := b.den_pos; omega
    have h3 : (a.num * (c.den : Int)) * (b.den : Int) = (c.num * (a.den : Int)) * (b.den : Int) := by
      calc (a.num * (c.den : Int)) * (b.den : Int)
          = (a.num * (b.den : Int)) * (c.den : Int) := by ac_rfl
        _ = (b.num * (a.den : Int)) * (c.den : Int) := by rw [h1]
        _ = (b.num * (c.den : Int)) * (a.den : Int) := by ac_rfl
        _ = (c.num * (b.den : Int)) * (a.den : Int) := by rw [h2]
        _ = (c.num * (a.den : Int)) * (b.den : Int) := by ac_rfl
    exact Int.eq_of_mul_eq_mul_right hb h3

instance qratSetoid : Setoid QRat := ⟨qratRel, qratRel_equiv⟩

/-- Concrete rational field `QField = Quotient qratSetoid` inhabiting `OrderedField`. -/
def QField : Type := Quotient qratSetoid

private theorem mkNorm_rel (n : Int) (d : Nat) (hd : 0 < d) :
    qratRel (QRat.mkNorm n d hd) ⟨n, d, hd⟩ := by
  unfold QRat.mkNorm qratRel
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

private def qRawAdd (a b : QRat) : QRat :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def qRawMul (a b : QRat) : QRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def qRawNeg (a : QRat) : QRat := ⟨-a.num, a.den, a.den_pos⟩

private def qRawInv (a : QRat) : QRat :=
  if h : a.num > 0 then ⟨(a.den : Int), a.num.natAbs, by omega⟩
  else if h2 : a.num < 0 then ⟨-(a.den : Int), a.num.natAbs, by omega⟩
  else QRat.zero

private theorem qRawAdd_resp {a₁ b₁ a₂ b₂ : QRat} (ha : qratRel a₁ a₂) (hb : qratRel b₁ b₂) :
    qratRel (qRawAdd a₁ b₁) (qRawAdd a₂ b₂) := by
  unfold qRawAdd qratRel at *
  simp only [Int.natCast_mul]
  calc
    (a₁.num * b₁.den + b₁.num * a₁.den) * (a₂.den * b₂.den)
        = (a₁.num * a₂.den) * (b₁.den * b₂.den) + (b₁.num * b₂.den) * (a₁.den * a₂.den) := by
          rw [Int.add_mul]
          congr 1 <;> ac_rfl
    _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) + (b₂.num * b₁.den) * (a₁.den * a₂.den) := by
          rw [ha, hb]
    _ = (a₂.num * b₂.den + b₂.num * a₂.den) * (a₁.den * b₁.den) := by
          rw [Int.add_mul]
          congr 1 <;> ac_rfl

private theorem qRawMul_resp {a₁ b₁ a₂ b₂ : QRat} (ha : qratRel a₁ a₂) (hb : qratRel b₁ b₂) :
    qratRel (qRawMul a₁ b₁) (qRawMul a₂ b₂) := by
  unfold qRawMul qratRel at *
  simp only [Int.natCast_mul]
  calc
    (a₁.num * b₁.num) * (a₂.den * b₂.den)
        = (a₁.num * a₂.den) * (b₁.num * b₂.den) := by ac_rfl
    _ = (a₂.num * a₁.den) * (b₂.num * b₁.den) := by rw [ha, hb]
    _ = (a₂.num * b₂.num) * (a₁.den * b₁.den) := by ac_rfl

private theorem qRawNeg_resp {a₁ a₂ : QRat} (ha : qratRel a₁ a₂) :
    qratRel (qRawNeg a₁) (qRawNeg a₂) := by
  unfold qRawNeg qratRel at *
  rw [Int.neg_mul, Int.neg_mul, ha]

private theorem qRawInv_resp {a₁ a₂ : QRat} (ha : qratRel a₁ a₂) :
    qratRel (qRawInv a₁) (qRawInv a₂) := by
  unfold qRawInv qratRel at *
  have hd1 : (0 : Int) < a₁.den := by have := a₁.den_pos; omega
  have hd2 : (0 : Int) < a₂.den := by have := a₂.den_pos; omega
  by_cases h1p : a₁.num > 0
  · have h2p : a₂.num > 0 := by
      have hpos : a₁.num * (a₂.den : Int) > 0 := Int.mul_pos h1p hd2
      rw [ha] at hpos
      by_cases h : a₂.num > 0
      · exact h
      · have hnp : a₂.num * (a₁.den : Int) ≤ 0 :=
          Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (Int.le_of_lt hd1)
        omega
    simp only [h1p, h2p, ↓reduceDIte]
    have e1 : (a₁.num.natAbs : Int) = a₁.num := by omega
    have e2 : (a₂.num.natAbs : Int) = a₂.num := by omega
    rw [e1, e2, Int.mul_comm (a₁.den : Int) a₂.num, Int.mul_comm (a₂.den : Int) a₁.num, ha]
  · by_cases h1n : a₁.num < 0
    · have h2p : ¬ a₂.num > 0 := by
        intro hp
        have hpos : a₂.num * (a₁.den : Int) > 0 := Int.mul_pos hp hd1
        have hneg : a₁.num * (a₂.den : Int) < 0 := Int.mul_neg_of_neg_of_pos h1n hd2
        omega
      have h2n : a₂.num < 0 := by
        by_cases h : a₂.num < 0
        · exact h
        · have hnn : a₂.num * (a₁.den : Int) ≥ 0 :=
            Int.mul_nonneg (by omega) (Int.le_of_lt hd1)
          have hneg : a₁.num * (a₂.den : Int) < 0 := Int.mul_neg_of_neg_of_pos h1n hd2
          omega
      simp only [h1p, h1n, h2p, h2n, ↓reduceDIte]
      have e1 : (a₁.num.natAbs : Int) = -a₁.num := by omega
      have e2 : (a₂.num.natAbs : Int) = -a₂.num := by omega
      rw [e1, e2, Int.neg_mul_neg, Int.neg_mul_neg,
          Int.mul_comm (a₁.den : Int) a₂.num, Int.mul_comm (a₂.den : Int) a₁.num, ha]
    · have h1z : a₁.num = 0 := by omega
      have h2z : a₂.num = 0 := by
        rw [h1z, Int.zero_mul] at ha
        exact Int.eq_of_mul_eq_mul_right (by omega : (a₁.den : Int) ≠ 0) (by rw [← ha, Int.zero_mul])
      have h2p : ¬ a₂.num > 0 := by omega
      have h2n : ¬ a₂.num < 0 := by omega
      simp only [h1p, h1n, h2p, h2n, ↓reduceDIte]

private def qRawLe (a b : QRat) : Prop := a.num * (b.den : Int) ≤ b.num * (a.den : Int)

private theorem qRawLe_resp {a₁ b₁ a₂ b₂ : QRat} (ha : qratRel a₁ a₂) (hb : qratRel b₁ b₂) :
    qRawLe a₁ b₁ = qRawLe a₂ b₂ := by
  apply propext
  unfold qRawLe qratRel at *
  have hd12 : (0 : Int) < (a₂.den : Int) * (b₂.den : Int) :=
    Int.mul_pos (by have := a₂.den_pos; omega) (by have := b₂.den_pos; omega)
  have hd11 : (0 : Int) < (a₁.den : Int) * (b₁.den : Int) :=
    Int.mul_pos (by have := a₁.den_pos; omega) (by have := b₁.den_pos; omega)
  constructor
  · intro h
    have hmul : (a₁.num * b₁.den) * (a₂.den * b₂.den) ≤ (b₁.num * a₁.den) * (a₂.den * b₂.den) :=
      Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hd12)
    have hL : (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by
      calc (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₁.num * a₂.den) * (b₁.den * b₂.den) := by ac_rfl
        _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) := by rw [ha]
        _ = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by ac_rfl
    have hR : (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by
      calc (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₁.num * b₂.den) * (a₁.den * a₂.den) := by ac_rfl
        _ = (b₂.num * b₁.den) * (a₁.den * a₂.den) := by rw [hb]
        _ = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by ac_rfl
    rw [hL, hR] at hmul
    exact Int.le_of_mul_le_mul_right hmul hd11
  · intro h
    have hmul : (a₂.num * b₂.den) * (a₁.den * b₁.den) ≤ (b₂.num * a₂.den) * (a₁.den * b₁.den) :=
      Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hd11)
    have hL : (a₂.num * b₂.den) * (a₁.den * b₁.den) = (a₁.num * b₁.den) * (a₂.den * b₂.den) := by
      calc (a₂.num * b₂.den) * (a₁.den * b₁.den) = (a₂.num * a₁.den) * (b₁.den * b₂.den) := by ac_rfl
        _ = (a₁.num * a₂.den) * (b₁.den * b₂.den) := by rw [← ha]
        _ = (a₁.num * b₁.den) * (a₂.den * b₂.den) := by ac_rfl
    have hR : (b₂.num * a₂.den) * (a₁.den * b₁.den) = (b₁.num * a₁.den) * (a₂.den * b₂.den) := by
      calc (b₂.num * a₂.den) * (a₁.den * b₁.den) = (b₂.num * b₁.den) * (a₁.den * a₂.den) := by ac_rfl
        _ = (b₁.num * b₂.den) * (a₁.den * a₂.den) := by rw [← hb]
        _ = (b₁.num * a₁.den) * (a₂.den * b₂.den) := by ac_rfl
    rw [hL, hR] at hmul
    exact Int.le_of_mul_le_mul_right hmul hd12

namespace QField

def zero : QField := Quotient.mk qratSetoid QRat.zero
def one : QField := Quotient.mk qratSetoid QRat.one
def add : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qratSetoid (qRawAdd a b))
    (fun _ _ _ _ ha hb => Quotient.sound (qRawAdd_resp ha hb))
def neg : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qratSetoid (qRawNeg a))
    (fun _ _ ha => Quotient.sound (qRawNeg_resp ha))
def sub (x y : QField) : QField := add x (neg y)
def mul : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qratSetoid (qRawMul a b))
    (fun _ _ _ _ ha hb => Quotient.sound (qRawMul_resp ha hb))
def inv : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qratSetoid (qRawInv a))
    (fun _ _ ha => Quotient.sound (qRawInv_resp ha))
def div (x y : QField) : QField := mul x (inv y)
def le : QField → QField → Prop :=
  Quotient.lift₂ qRawLe (fun _ _ _ _ ha hb => qRawLe_resp ha hb)
def lt (x y : QField) : Prop := le x y ∧ ¬ le y x

instance : Zero QField := ⟨zero⟩
instance : One QField := ⟨one⟩
instance : Add QField := ⟨add⟩
instance : Neg QField := ⟨neg⟩
instance : Sub QField := ⟨sub⟩
instance : Mul QField := ⟨mul⟩
instance : Div QField := ⟨div⟩
instance : LE QField := ⟨le⟩
instance : LT QField := ⟨lt⟩

/-- Concrete non-vacuous inhabitant: `QField` (`ℚ`) satisfies every axiom of `OrderedField`. -/
instance instOrderedField : OrderedField QField where
  add_assoc x y z := Quotient.inductionOn₃ x y z fun a b c => Quotient.sound (by
    show ((a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den)) * (a.den * (b.den * c.den)) =
         (a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den) * ((a.den * b.den) * c.den)
    simp only [Int.add_mul]
    have e1 : (a.num * b.den) * c.den * (a.den * (b.den * c.den)) =
              (a.num * (b.den * c.den)) * ((a.den * b.den) * c.den) := by ac_rfl
    have e2 : (b.num * a.den) * c.den * (a.den * (b.den * c.den)) =
              (b.num * c.den) * a.den * ((a.den * b.den) * c.den) := by ac_rfl
    have e3 : (c.num * (a.den * b.den)) * (a.den * (b.den * c.den)) =
              (c.num * b.den) * a.den * ((a.den * b.den) * c.den) := by ac_rfl
    rw [e1, e2, e3, Int.add_assoc])
  add_comm x y := Quotient.inductionOn₂ x y fun a b => Quotient.sound (by
    show (a.num * b.den + b.num * a.den) * (b.den * a.den) = (b.num * a.den + a.num * b.den) * (a.den * b.den)
    rw [Int.add_comm (a.num * b.den) (b.num * a.den), Int.mul_comm (b.den : Int) (a.den : Int)])
  zero_add x := Quotient.inductionOn x fun a => Quotient.sound (by
    show (0 * a.den + a.num * 1) * a.den = a.num * (1 * a.den)
    simp [Int.zero_mul, Int.zero_add, Int.mul_one, Int.one_mul])
  add_neg_cancel x := Quotient.inductionOn x fun a => Quotient.sound (by
    show (a.num * a.den + (-a.num) * a.den) * 1 = 0 * (a.den * a.den)
    rw [Int.neg_mul, Int.add_right_neg, Int.zero_mul, Int.zero_mul])
  sub_eq_add_neg _ _ := rfl
  mul_assoc x y z := Quotient.inductionOn₃ x y z fun a b c => Quotient.sound (by
    show (a.num * b.num * c.num) * (a.den * (b.den * c.den)) =
         (a.num * (b.num * c.num)) * ((a.den * b.den) * c.den)
    ac_rfl)
  mul_comm x y := Quotient.inductionOn₂ x y fun a b => Quotient.sound (by
    show (a.num * b.num) * (b.den * a.den) = (b.num * a.num) * (a.den * b.den)
    ac_rfl)
  one_mul x := Quotient.inductionOn x fun a => Quotient.sound (by
    show (1 * a.num) * a.den = a.num * (1 * a.den)
    simp [Int.one_mul])
  left_distrib x y z := Quotient.inductionOn₃ x y z fun a b c => Quotient.sound (by
    show (a.num * (b.num * c.den + c.num * b.den)) * ((a.den * b.den) * (a.den * c.den)) =
         ((a.num * b.num) * (a.den * c.den) + (a.num * c.num) * (a.den * b.den)) * (a.den * (b.den * c.den))
    simp only [Int.mul_add, Int.add_mul]
    congr 1 <;> ac_rfl)
  div_eq_mul_inv x y hy := by
    refine Quotient.inductionOn₂ x y (fun a b hb => Quotient.sound ?_) hy
    have hbn : b.num ≠ 0 := by
      intro hz
      apply hb
      exact Quotient.sound (show b.num * 1 = 0 * (b.den : Int) by rw [hz]; simp)
    show qratRel (qRawMul (qRawMul a (qRawInv b)) b) a
    unfold qRawMul qRawInv qratRel
    by_cases hp : b.num > 0
    · simp only [hp, ↓reduceDIte, Int.natCast_mul]
      have eb : (b.num.natAbs : Int) = b.num := by omega
      rw [eb]; ac_rfl
    · have hn : b.num < 0 := by omega
      simp only [hp, hn, ↓reduceDIte, Int.natCast_mul]
      have eb : (b.num.natAbs : Int) = -b.num := by omega
      rw [eb, Int.mul_neg, Int.neg_mul, Int.neg_mul, Int.mul_neg, Int.neg_mul, Int.mul_neg]
      ac_rfl
  zero_lt_one := ⟨by show (0 : Int) * 1 ≤ 1 * 1; omega, by show ¬ ((1 : Int) * 1 ≤ 0 * 1); omega⟩
  le_refl x := Quotient.inductionOn x fun a => Int.le_refl _
  le_trans {x y z} := Quotient.inductionOn₃ x y z fun a b c h1 h2 => by
    show a.num * c.den ≤ c.num * a.den
    have hb : (0 : Int) < b.den := by have := b.den_pos; omega
    have ha : (0 : Int) < a.den := by have := a.den_pos; omega
    have hc : (0 : Int) < c.den := by have := c.den_pos; omega
    have m1 : (a.num * b.den) * c.den ≤ (b.num * a.den) * c.den :=
      Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hc)
    have m2 : (b.num * c.den) * a.den ≤ (c.num * b.den) * a.den :=
      Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt ha)
    have eq1 : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by ac_rfl
    rw [eq1] at m1
    have m3 := Int.le_trans m1 m2
    have eL : (a.num * b.den) * c.den = (a.num * c.den) * b.den := by ac_rfl
    have eR : (c.num * b.den) * a.den = (c.num * a.den) * b.den := by ac_rfl
    rw [eL, eR] at m3
    exact Int.le_of_mul_le_mul_right m3 hb
  le_antisymm {x y} := Quotient.inductionOn₂ x y fun a b h1 h2 =>
    Quotient.sound (Int.le_antisymm h1 h2)
  le_total x y := Quotient.inductionOn₂ x y fun a b => Int.le_total _ _
  lt_iff_le_not_le _ _ := Iff.rfl
  add_le_add_left {x y} h z := by
    refine Quotient.inductionOn₃ x y z (fun a b c hab => ?_) h
    show (c.num * a.den + a.num * c.den) * (c.den * b.den) ≤
         (c.num * b.den + b.num * c.den) * (c.den * a.den)
    simp only [Int.add_mul]
    have hcd : (0 : Int) ≤ (c.den : Int) * (c.den : Int) :=
      Int.mul_nonneg (by omega) (by omega)
    have hterm := Int.mul_le_mul_of_nonneg_right hab hcd
    have eqc : (c.num * a.den) * (c.den * b.den) = (c.num * b.den) * (c.den * a.den) := by ac_rfl
    have eqL : (a.num * c.den) * (c.den * b.den) = (a.num * b.den) * (c.den * c.den) := by ac_rfl
    have eqR : (b.num * c.den) * (c.den * a.den) = (b.num * a.den) * (c.den * c.den) := by ac_rfl
    rw [eqc, eqL, eqR]
    exact Int.add_le_add_left hterm _
  mul_nonneg {x y} := Quotient.inductionOn₂ x y fun a b ha hb => by
    show (0 : Int) * (a.den * b.den) ≤ (a.num * b.num) * 1
    have ha' : (0 : Int) ≤ a.num := by
      have : (0 : Int) * a.den ≤ a.num * 1 := ha; omega
    have hb' : (0 : Int) ≤ b.num := by
      have : (0 : Int) * b.den ≤ b.num * 1 := hb; omega
    rw [Int.zero_mul, Int.mul_one]
    exact Int.mul_nonneg ha' hb'
  mul_pos {x y} := Quotient.inductionOn₂ x y fun a b ha hb => by
    have ha' : (0 : Int) < a.num := by
      have h1 : (0 : Int) * a.den ≤ a.num * 1 := ha.1
      have h2 : ¬ (a.num * 1 ≤ (0 : Int) * a.den) := ha.2
      omega
    have hb' : (0 : Int) < b.num := by
      have h1 : (0 : Int) * b.den ≤ b.num * 1 := hb.1
      have h2 : ¬ (b.num * 1 ≤ (0 : Int) * b.den) := hb.2
      omega
    have hmul : (0 : Int) < a.num * b.num := Int.mul_pos ha' hb'
    exact ⟨by show (0 : Int) * (a.den * b.den) ≤ (a.num * b.num) * 1; omega,
           by show ¬ ((a.num * b.num) * 1 ≤ (0 : Int) * (a.den * b.den)); omega⟩

end QField


/-- Exact power of two as a `Nat`. -/
def pow2Nat (k : Nat) : Nat := Nat.pow 2 k

theorem pow2Nat_pos (k : Nat) : 0 < pow2Nat k := by
  unfold pow2Nat; exact Nat.pow_pos (by omega)

theorem pow2Nat_succ (k : Nat) : pow2Nat (k + 1) = 2 * pow2Nat k := by
  unfold pow2Nat; show Nat.pow 2 k * 2 = 2 * Nat.pow 2 k; exact Nat.mul_comm _ _

section ExtraHelpers
variable {K : Type u} [OrderedField K]

theorem ofNat_le_of_le {a b : Nat} (h : a ≤ b) : ofNat K a ≤ ofNat K b := by
  have hi : (a : Int) ≤ (b : Int) := Int.ofNat_le.mpr h
  simpa [ofInt_natCast] using ofInt_le_of_le (K := K) hi

theorem ofNat_lt_of_lt {a b : Nat} (h : a < b) : ofNat K a < ofNat K b := by
  have hi : (a : Int) < (b : Int) := Int.ofNat_lt.mpr h
  simpa [ofInt_natCast] using ofInt_lt_of_lt (K := K) hi

theorem not_lt_of_le {a b : K} (h : a ≤ b) : ¬ b < a :=
  fun hlt => not_le_of_lt hlt h

theorem div_one (a : K) : a / 1 = a :=
  mul_right_cancel (ne_of_gt OrderedField.zero_lt_one)
    (by rw [div_mul_cancel _ (ne_of_gt OrderedField.zero_lt_one), mul_one])

theorem sub_le_sub_right {a b : K} (h : a ≤ b) (c : K) : a - c ≤ b - c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
  exact add_le_add_right h (-c)

end ExtraHelpers

/-- Classical absolute value `|x|` over any ordered field `K`. -/
noncomputable def kabs {K : Type u} [OrderedField K] (x : K) : K :=
  open Classical in
  if 0 ≤ x then x else -x

section KabsProps
open Classical
variable {K : Type u} [OrderedField K]

theorem neg_nonpos_of_nonneg {a : K} (h : 0 ≤ a) : -a ≤ 0 := by
  have h1 := neg_le_neg h
  rwa [neg_zero] at h1

theorem neg_sub (a b : K) : -(a - b) = b - a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, neg_add, neg_neg,
      OrderedField.add_comm]

theorem kabs_of_nonneg {x : K} (h : 0 ≤ x) : kabs x = x := by
  unfold kabs; simp [h]

theorem kabs_of_nonpos {x : K} (h : x ≤ 0) : kabs x = -x := by
  unfold kabs
  split
  · rename_i hp
    have hx : x = 0 := OrderedField.le_antisymm h hp
    rw [hx, neg_zero]
  · rfl

theorem kabs_nonneg (x : K) : 0 ≤ kabs x := by
  rcases OrderedField.le_total 0 x with h | h
  · rw [kabs_of_nonneg h]; exact h
  · rw [kabs_of_nonpos h]; exact neg_nonneg_of_nonpos h

theorem kabs_neg (x : K) : kabs (-x) = kabs x := by
  rcases OrderedField.le_total 0 x with h | h
  · rw [kabs_of_nonneg h, kabs_of_nonpos (neg_nonpos_of_nonneg h), neg_neg]
  · rw [kabs_of_nonpos h, kabs_of_nonneg (neg_nonneg_of_nonpos h)]

theorem kabs_sub_comm (a b : K) : kabs (a - b) = kabs (b - a) := by
  rw [← neg_sub b a, kabs_neg]

theorem kabs_le_iff {x r : K} : kabs x ≤ r ↔ (-r ≤ x ∧ x ≤ r) := by
  rcases OrderedField.le_total 0 x with h | h
  · rw [kabs_of_nonneg h]
    constructor
    · intro hxr
      exact ⟨OrderedField.le_trans (neg_nonpos_of_nonneg (OrderedField.le_trans h hxr)) h, hxr⟩
    · intro ⟨_, hxr⟩; exact hxr
  · rw [kabs_of_nonpos h]
    constructor
    · intro hnxr
      have hnr : -r ≤ x := by
        have := neg_le_neg hnxr; rwa [neg_neg] at this
      exact ⟨hnr, OrderedField.le_trans h (OrderedField.le_trans (neg_nonneg_of_nonpos h) hnxr)⟩
    · intro ⟨hnr, _⟩
      have := neg_le_neg hnr; rwa [neg_neg] at this

theorem kabs_mul (a b : K) : kabs (a * b) = kabs a * kabs b := by
  rcases OrderedField.le_total 0 a with ha | ha <;> rcases OrderedField.le_total 0 b with hb | hb
  · rw [kabs_of_nonneg ha, kabs_of_nonneg hb, kabs_of_nonneg (OrderedField.mul_nonneg ha hb)]
  · have hnb := neg_nonneg_of_nonpos hb
    have hprod : a * b ≤ 0 := by
      have := OrderedField.mul_nonneg ha hnb; rw [mul_neg] at this
      have t := neg_nonpos_of_nonneg this; rwa [neg_neg] at t
    rw [kabs_of_nonneg ha, kabs_of_nonpos hb, kabs_of_nonpos hprod, mul_neg]
  · have hna := neg_nonneg_of_nonpos ha
    have hprod : a * b ≤ 0 := by
      have := OrderedField.mul_nonneg hna hb; rw [neg_mul] at this
      have t := neg_nonpos_of_nonneg this; rwa [neg_neg] at t
    rw [kabs_of_nonpos ha, kabs_of_nonneg hb, kabs_of_nonpos hprod, neg_mul]
  · have hna := neg_nonneg_of_nonpos ha
    have hnb := neg_nonneg_of_nonpos hb
    have hprod : 0 ≤ a * b := by
      have := OrderedField.mul_nonneg hna hnb; rwa [neg_mul_neg] at this
    rw [kabs_of_nonpos ha, kabs_of_nonpos hb, kabs_of_nonneg hprod, neg_mul_neg]

theorem div_le_iff_pos {a b c : K} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hb)
    rwa [div_mul_cancel a (ne_of_gt hb)] at h1
  · intro h
    have h1 := div_le_div_of_nonneg_right h hb
    have h2 : (c * b) / b = c := by
      apply mul_right_cancel (ne_of_gt hb)
      rw [div_mul_cancel _ (ne_of_gt hb)]
    rwa [h2] at h1

theorem le_div_iff_pos {a b c : K} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hc)
    rwa [div_mul_cancel b (ne_of_gt hc)] at h1
  · intro h
    have h1 := div_le_div_of_nonneg_right h hc
    have h2 : (a * c) / c = a := by
      apply mul_right_cancel (ne_of_gt hc)
      rw [div_mul_cancel _ (ne_of_gt hc)]
    rwa [h2] at h1

theorem div_lt_iff_pos {a b c : K} (hb : 0 < b) : a / b < c ↔ a < c * b := by
  rw [OrderedField.lt_iff_le_not_le, OrderedField.lt_iff_le_not_le,
      div_le_iff_pos hb, le_div_iff_pos hb]

theorem lt_div_iff_pos {a b c : K} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  rw [OrderedField.lt_iff_le_not_le, OrderedField.lt_iff_le_not_le,
      le_div_iff_pos hc, div_le_iff_pos hc]

theorem kabs_div (a b : K) (hb : b ≠ 0) : kabs (a / b) = kabs a / kabs b := by
  have hkb : kabs b ≠ 0 := by
    intro h0
    rcases OrderedField.le_total 0 b with h | h
    · rw [kabs_of_nonneg h] at h0; exact hb h0
    · rw [kabs_of_nonpos h] at h0
      have := congrArg Neg.neg h0; rw [neg_neg, neg_zero] at this; exact hb this
  apply mul_right_cancel hkb
  rw [div_mul_cancel _ hkb, ← kabs_mul, div_mul_cancel _ hb]

theorem div_le_div_iff_pos {a b c d : K} (hb : 0 < b) (hd : 0 < d) :
    a / b ≤ c / d ↔ a * d ≤ c * b := by
  rw [div_le_iff_pos hb]
  have hre : (c / d) * b = (c * b) / d := by
    rw [OrderedField.mul_comm, mul_div_assoc _ _ (ne_of_gt hd), OrderedField.mul_comm b c]
  rw [hre, le_div_iff_pos hd]

theorem div_eq_div_iff_pos {a b c d : K} (hb : 0 < b) (hd : 0 < d) :
    a / b = c / d ↔ a * d = c * b := by
  constructor
  · intro h
    exact OrderedField.le_antisymm ((div_le_div_iff_pos hb hd).mp (by rw [h]; exact OrderedField.le_refl _))
      ((div_le_div_iff_pos hd hb).mp (by rw [h]; exact OrderedField.le_refl _))
  · intro h
    exact OrderedField.le_antisymm ((div_le_div_iff_pos hb hd).mpr (by rw [h]; exact OrderedField.le_refl _))
      ((div_le_div_iff_pos hd hb).mpr (by rw [h]; exact OrderedField.le_refl _))

theorem qmk_toField (a b : Nat) (hb : 0 < b) :
    (QRat.mkNorm (a : Int) b hb).toField K = ofNat K a / ofNat K b := by
  rw [QRat.mkNorm_toField, ofInt_natCast]

end KabsProps

end Fp4Cert
