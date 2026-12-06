/-
Sharpness-Aware Minimization as implemented in `kumo_core.train.sam`, over
any real normed space (exact arithmetic; the code's `1e-12` guard and float
rounding are outside this model).

  first_step:  w ↦ w + e,  e = (ρ / ‖g‖) • g          (SAM)
  second_step: w + e ↦ w,  then the base optimizer step at w
-/
import Mathlib

namespace KumoFormal

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- SAM's ascent direction `e(w) = ρ g / ‖g‖`. -/
noncomputable def samPerturbation (ρ : ℝ) (g : E) : E := (ρ / ‖g‖) • g

/-- The perturbation has norm exactly `ρ` (Python test:
`test_sam_perturbation_norm_equals_rho`). -/
theorem samPerturbation_norm {ρ : ℝ} (hρ : 0 ≤ ρ) {g : E} (hg : g ≠ 0) :
    ‖samPerturbation ρ g‖ = ρ := by
  have hn : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr hg
  unfold samPerturbation
  rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_nonneg hρ, abs_norm]
  field_simp

/-- The perturbation never leaves the radius-`ρ` ball, including `g = 0`. -/
theorem samPerturbation_norm_le {ρ : ℝ} (hρ : 0 ≤ ρ) (g : E) :
    ‖samPerturbation ρ g‖ ≤ ρ := by
  by_cases hg : g = 0
  · simp [samPerturbation, hg, hρ]
  · exact (samPerturbation_norm hρ hg).le

/-- `e` points along `g`: the first-order loss increase `⟪g, e⟫ = ρ‖g‖` is
the maximum over the ρ-ball (Cauchy–Schwarz bound below). -/
theorem samPerturbation_inner {F : Type*} [NormedAddCommGroup F]
    [InnerProductSpace ℝ F] {ρ : ℝ} {g : F} (hg : g ≠ 0) :
    @inner ℝ F _ g (samPerturbation ρ g) = ρ * ‖g‖ := by
  have hn : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr hg
  unfold samPerturbation
  rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp
  try ring

theorem inner_le_of_mem_ball {F : Type*} [NormedAddCommGroup F]
    [InnerProductSpace ℝ F] {ρ : ℝ} (g e : F) (he : ‖e‖ ≤ ρ) :
    @inner ℝ F _ g e ≤ ρ * ‖g‖ :=
  calc @inner ℝ F _ g e ≤ ‖g‖ * ‖e‖ := real_inner_le_norm g e
    _ ≤ ‖g‖ * ρ := mul_le_mul_of_nonneg_left he (norm_nonneg g)
    _ = ρ * ‖g‖ := mul_comm _ _

/-- `second_step` restores the exact pre-perturbation weights. -/
theorem sam_restore (w e : E) : (w + e) - e = w := add_sub_cancel_right w e

/-- One SAM update with SGD as the base optimizer
(Python test: `test_sam_step_matches_closed_form`). -/
noncomputable def samSgdStep (lr ρ : ℝ) (grad : E → E) (w : E) : E :=
  let e := samPerturbation ρ (grad w)
  let gPert := grad ((w + e))
  ((w + e) - e) - lr • gPert

theorem samSgdStep_eq (lr ρ : ℝ) (grad : E → E) (w : E) :
    samSgdStep lr ρ grad w
      = w - lr • grad (w + samPerturbation ρ (grad w)) := by
  simp [samSgdStep]

/-- With `ρ = 0`, SAM reduces to the base optimizer. -/
theorem samSgdStep_rho_zero (lr : ℝ) (grad : E → E) (w : E) :
    samSgdStep lr 0 grad w = w - lr • grad w := by
  simp [samSgdStep, samPerturbation]

end KumoFormal
