/-
Matthews correlation coefficient, as computed by `mcc` in
`kumo_core.evaluation.suite` (torchmetrics `MatthewsCorrCoef`) from a binary
confusion matrix. Counts are modelled as non-negative reals.

When the denominator is zero, Lean's `x / 0 = 0` matches torchmetrics,
which also returns 0 there.
-/
import Mathlib

namespace KumoFormal

noncomputable def mcc (tp tn fp fn : ℝ) : ℝ :=
  (tp * tn - fp * fn) / Real.sqrt ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

/-- Numerator squared is bounded by the denominator's radicand. -/
theorem mcc_num_sq_le {tp tn fp fn : ℝ}
    (htp : 0 ≤ tp) (htn : 0 ≤ tn) (hfp : 0 ≤ fp) (hfn : 0 ≤ fn) :
    (tp * tn - fp * fn) ^ 2 ≤ (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) := by
  have h1 : tp * tn + fp * fn ≤ (tp + fp) * (tn + fn) := by
    nlinarith [mul_nonneg htp hfn, mul_nonneg hfp htn]
  have h2 : tp * tn + fp * fn ≤ (tp + fn) * (tn + fp) := by
    nlinarith [mul_nonneg htp hfp, mul_nonneg hfn htn]
  have h0 : 0 ≤ tp * tn + fp * fn := by positivity
  have h3 : (tp * tn - fp * fn) ^ 2 ≤ (tp * tn + fp * fn) ^ 2 := by
    nlinarith [mul_nonneg (mul_nonneg htp htn) (mul_nonneg hfp hfn)]
  calc (tp * tn - fp * fn) ^ 2 ≤ (tp * tn + fp * fn) ^ 2 := h3
    _ = (tp * tn + fp * fn) * (tp * tn + fp * fn) := by ring
    _ ≤ ((tp + fp) * (tn + fn)) * ((tp + fn) * (tn + fp)) :=
        mul_le_mul h1 h2 h0 (by positivity)
    _ = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) := by ring

/-- MCC lies in `[-1, 1]` for every confusion matrix. -/
theorem mcc_abs_le_one {tp tn fp fn : ℝ}
    (htp : 0 ≤ tp) (htn : 0 ≤ tn) (hfp : 0 ≤ fp) (hfn : 0 ≤ fn) :
    |mcc tp tn fp fn| ≤ 1 := by
  unfold mcc
  have hk := mcc_num_sq_le htp htn hfp hfn
  rcases (Real.sqrt_nonneg
      ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))).eq_or_lt with h | h
  · rw [← h, div_zero, abs_zero]
    exact zero_le_one
  · rw [abs_div, abs_of_pos h, div_le_iff₀ h, one_mul, ← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hk

theorem mcc_mem_Icc {tp tn fp fn : ℝ}
    (htp : 0 ≤ tp) (htn : 0 ≤ tn) (hfp : 0 ≤ fp) (hfn : 0 ≤ fn) :
    mcc tp tn fp fn ∈ Set.Icc (-1) 1 :=
  abs_le.mp (mcc_abs_le_one htp htn hfp hfn)

/-- A perfect classifier scores 1 (Python test:
`test_binary_mcc_perfect_and_inverted`). -/
theorem mcc_perfect {tp tn : ℝ} (htp : 0 < tp) (htn : 0 < tn) :
    mcc tp tn 0 0 = 1 := by
  unfold mcc
  have hd : (tp + 0) * (tp + 0) * (tn + 0) * (tn + 0) = (tp * tn) ^ 2 := by ring
  rw [hd, Real.sqrt_sq (by positivity), mul_zero, sub_zero]
  exact div_self (by positivity)

/-- Inverting every prediction (tp ↔ fn, tn ↔ fp) negates MCC. -/
theorem mcc_flip (tp tn fp fn : ℝ) :
    mcc fn fp tn tp = -mcc tp tn fp fn := by
  unfold mcc
  rw [show (fn + tn) * (fn + tp) * (fp + tn) * (fp + tp)
        = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) by ring, ← neg_div]
  congr 1
  ring

/-- An always-wrong classifier scores -1. -/
theorem mcc_inverted {tp tn : ℝ} (htp : 0 < tp) (htn : 0 < tn) :
    mcc 0 0 tn tp = -1 := by
  rw [mcc_flip, mcc_perfect htp htn]

end KumoFormal
