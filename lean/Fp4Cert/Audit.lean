import Fp4Cert

/-!
# Complete Axiom Audit for Fp4Cert (168 Public Theorems)

Every public theorem across all five modules is audited via `#print axioms`.
Only standard Lean kernel axioms (`propext`, `Classical.choice`, `Quot.sound`) are permitted.
-/

-- === OrderedField.lean ===
#print axioms Fp4Cert.add_zero
#print axioms Fp4Cert.neg_add_cancel
#print axioms Fp4Cert.mul_one
#print axioms Fp4Cert.right_distrib
#print axioms Fp4Cert.add_left_cancel
#print axioms Fp4Cert.add_right_cancel
#print axioms Fp4Cert.mul_zero
#print axioms Fp4Cert.zero_mul
#print axioms Fp4Cert.neg_eq_of_add_eq_zero
#print axioms Fp4Cert.neg_zero
#print axioms Fp4Cert.neg_neg
#print axioms Fp4Cert.neg_add
#print axioms Fp4Cert.mul_neg
#print axioms Fp4Cert.neg_mul
#print axioms Fp4Cert.neg_mul_neg
#print axioms Fp4Cert.sub_self
#print axioms Fp4Cert.sub_zero
#print axioms Fp4Cert.zero_sub
#print axioms Fp4Cert.sub_add_cancel
#print axioms Fp4Cert.add_sub_cancel
#print axioms Fp4Cert.left_distrib_sub
#print axioms Fp4Cert.right_distrib_sub
#print axioms Fp4Cert.le_of_lt
#print axioms Fp4Cert.not_le_of_lt
#print axioms Fp4Cert.lt_irrefl
#print axioms Fp4Cert.ne_of_lt
#print axioms Fp4Cert.ne_of_gt
#print axioms Fp4Cert.lt_of_le_of_lt
#print axioms Fp4Cert.lt_of_lt_of_le
#print axioms Fp4Cert.lt_trans
#print axioms Fp4Cert.lt_of_not_le
#print axioms Fp4Cert.le_of_not_lt
#print axioms Fp4Cert.add_le_add_right
#print axioms Fp4Cert.add_le_add
#print axioms Fp4Cert.add_lt_add_left
#print axioms Fp4Cert.add_lt_add_right
#print axioms Fp4Cert.add_pos
#print axioms Fp4Cert.add_nonneg
#print axioms Fp4Cert.sub_nonneg
#print axioms Fp4Cert.sub_pos
#print axioms Fp4Cert.neg_le_neg
#print axioms Fp4Cert.neg_nonneg_of_nonpos
#print axioms Fp4Cert.neg_pos_of_neg
#print axioms Fp4Cert.mul_le_mul_of_nonneg_left
#print axioms Fp4Cert.mul_le_mul_of_nonneg_right
#print axioms Fp4Cert.mul_lt_mul_of_pos_left
#print axioms Fp4Cert.mul_lt_mul_of_pos_right
#print axioms Fp4Cert.sq_nonneg
#print axioms Fp4Cert.sq_pos_of_ne_zero
#print axioms Fp4Cert.mul_eq_zero_iff
#print axioms Fp4Cert.mul_right_cancel
#print axioms Fp4Cert.mul_left_cancel
#print axioms Fp4Cert.div_mul_cancel
#print axioms Fp4Cert.mul_div_cancel
#print axioms Fp4Cert.div_eq_iff
#print axioms Fp4Cert.div_pos
#print axioms Fp4Cert.div_nonneg
#print axioms Fp4Cert.div_le_div_of_nonneg_right
#print axioms Fp4Cert.div_add_div_same
#print axioms Fp4Cert.div_sub_div_same
#print axioms Fp4Cert.mul_div_assoc
#print axioms Fp4Cert.div_mul_div
#print axioms Fp4Cert.add_div_add_eq
#print axioms Fp4Cert.neg_div
#print axioms Fp4Cert.div_self
#print axioms Fp4Cert.ofNat_zero
#print axioms Fp4Cert.ofNat_one
#print axioms Fp4Cert.ofNat_add
#print axioms Fp4Cert.ofNat_mul
#print axioms Fp4Cert.ofNat_pos
#print axioms Fp4Cert.ofNat_nonneg
#print axioms Fp4Cert.ofNat_ne_zero
#print axioms Fp4Cert.ofInt_ofNat
#print axioms Fp4Cert.ofInt_natCast
#print axioms Fp4Cert.ofInt_neg
#print axioms Fp4Cert.ofInt_add
#print axioms Fp4Cert.ofInt_sub
#print axioms Fp4Cert.ofInt_mul
#print axioms Fp4Cert.ofInt_le_of_le
#print axioms Fp4Cert.ofInt_lt_of_lt
#print axioms Fp4Cert.QRat.mkNorm_toField
#print axioms Fp4Cert.QRat.toField_zero
#print axioms Fp4Cert.QRat.toField_one
#print axioms Fp4Cert.QRat.toField_ofInt
#print axioms Fp4Cert.QRat.toField_neg
#print axioms Fp4Cert.QRat.toField_add
#print axioms Fp4Cert.QRat.toField_sub
#print axioms Fp4Cert.QRat.toField_mul
#print axioms Fp4Cert.QRat.toField_inv
#print axioms Fp4Cert.QRat.toField_div
#print axioms Fp4Cert.QRat.leB_sound
#print axioms Fp4Cert.QRat.ltB_sound
#print axioms Fp4Cert.QRat.eqB_sound
#print axioms Fp4Cert.pow2Nat_pos
#print axioms Fp4Cert.pow2Nat_succ
#print axioms Fp4Cert.ofNat_le_of_le
#print axioms Fp4Cert.ofNat_lt_of_lt
#print axioms Fp4Cert.not_lt_of_le
#print axioms Fp4Cert.div_one
#print axioms Fp4Cert.sub_le_sub_right
#print axioms Fp4Cert.neg_nonpos_of_nonneg
#print axioms Fp4Cert.neg_sub
#print axioms Fp4Cert.kabs_of_nonneg
#print axioms Fp4Cert.kabs_of_nonpos
#print axioms Fp4Cert.kabs_nonneg
#print axioms Fp4Cert.kabs_neg
#print axioms Fp4Cert.kabs_sub_comm
#print axioms Fp4Cert.kabs_le_iff
#print axioms Fp4Cert.kabs_mul
#print axioms Fp4Cert.div_le_iff_pos
#print axioms Fp4Cert.le_div_iff_pos
#print axioms Fp4Cert.div_lt_iff_pos
#print axioms Fp4Cert.lt_div_iff_pos
#print axioms Fp4Cert.kabs_div
#print axioms Fp4Cert.div_le_div_iff_pos
#print axioms Fp4Cert.div_eq_div_iff_pos
#print axioms Fp4Cert.qmk_toField

-- === Fp4Formats.lean ===
#print axioms Fp4Cert.e2m1Decode_max_abs
#print axioms Fp4Cert.qE2M1Pos_pointwise_error
#print axioms Fp4Cert.qE2M1Pos_error_le_maxDist
#print axioms Fp4Cert.qE2M1Pos_error_attains_maxDist
#print axioms Fp4Cert.qE2M1_scaled_block_bound
#print axioms Fp4Cert.e4m3fn_max_eq_448
#print axioms Fp4Cert.nvfp4_two_level_max_eq_2688
#print axioms Fp4Cert.ue8m0_bias_127_eq_1
#print axioms Fp4Cert.qrat_mkNorm_toField
#print axioms Fp4Cert.e4m3fn_adjacent_ratio_le_9_8
#print axioms Fp4Cert.e4m3fnScale_pos
#print axioms Fp4Cert.ue8m0_adjacent_ratio_eq_2
#print axioms Fp4Cert.ue8m0Scale_pos

-- === MinimaxScaling.lean ===
#print axioms Fp4Cert.continuous_e2m1_minimax_lower
#print axioms Fp4Cert.continuous_e2m1_minimax_attain
#print axioms Fp4Cert.ue8m0_optimal_octave_upper
#print axioms Fp4Cert.ue8m0_255_scales_lower_bound
#print axioms Fp4Cert.ocp_mxfp4_v1_exceeds_minimax
#print axioms Fp4Cert.e4m3fn_optimal_window_upper
#print axioms Fp4Cert.phiE2M1Q_toField
#print axioms Fp4Cert.e4m3fn_126_scales_lower_bound
#print axioms Fp4Cert.e4m3fn_minimax_attaining_scales
#print axioms Fp4Cert.fp4_minimax_strict_hierarchy
#print axioms Fp4Cert.fp4_exact_mse_gain_ratios
#print axioms Fp4Cert.continuous_e2m1_minimax_unique
#print axioms Fp4Cert.e4m3fn_normal_peak_admits_optimal_window
#print axioms Fp4Cert.ue8m0_normal_peak_admits_optimal_octave

-- === HadamardCoherence.lean ===
#print axioms Fp4Cert.hadamard16_orthogonality
#print axioms Fp4Cert.hadamard32_orthogonality
#print axioms Fp4Cert.hadEntry_sq
#print axioms Fp4Cert.hadEntry_zero_left
#print axioms Fp4Cert.hadEntry_zero_right
#print axioms Fp4Cert.kFinSum_zero
#print axioms Fp4Cert.kFinSum_delta
#print axioms Fp4Cert.kFinSum_const
#print axioms Fp4Cert.hadamard_spike_exact_compression
#print axioms Fp4Cert.hadamard_unrandomized_anticompression_witness
#print axioms Fp4Cert.kListSum_append
#print axioms Fp4Cert.allSignedSums_sum_zero
#print axioms Fp4Cert.allSignedSums_sumSq_exact
#print axioms Fp4Cert.allSignedSums_sumFourth_exact

-- === NoiseThreshold.lean ===
#print axioms Fp4Cert.srProb_bounds
#print axioms Fp4Cert.sr_unbiased_exact
#print axioms Fp4Cert.sr_variance_exact_and_bound
#print axioms Fp4Cert.sr_variance_attained_at_midpoint
#print axioms Fp4Cert.e2m1_sr_variance_max6_over_max4
#print axioms Fp4Cert.sr_parametric_descent_lower
#print axioms Fp4Cert.sr_parametric_descent_zero_gap_quad
#print axioms Fp4Cert.sqrt3_exact_threshold_at_alpha_3_2
#print axioms Fp4Cert.sr_optimal_stepsize_strict_descent
#print axioms Fp4Cert.deterministic_e2m1_deadzone_stall
