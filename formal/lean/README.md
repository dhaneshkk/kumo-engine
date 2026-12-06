# Formal proofs for MCC and SAM

Lean 4 + Mathlib proofs for `kumo_core` MCC and SAM. Built by
`.github/workflows/lean-formal.yml`; locally: `lake exe cache get && lake build`.

| Theorem | Statement | Python test |
| --- | --- | --- |
| `mcc_abs_le_one`, `mcc_mem_Icc` | MCC ∈ [-1, 1] for non-negative counts | `test_mcc_*` |
| `mcc_perfect`, `mcc_inverted`, `mcc_flip` | Perfect = 1, inverted = -1, flipping negates | `test_binary_mcc_perfect_and_inverted` |
| `samPerturbation_norm`, `samPerturbation_norm_le` | ‖ρ g/‖g‖‖ = ρ; never exceeds ρ | `test_sam_perturbation_norm_equals_rho` |
| `samPerturbation_inner`, `inner_le_of_mem_ball` | e maximizes ⟪g, e⟫ over the ρ-ball | — |
| `sam_restore`, `samSgdStep_eq`, `samSgdStep_rho_zero` | Exact restore; SAM-SGD update; ρ = 0 is SGD | `test_sam_step_matches_closed_form` |

Model: exact real arithmetic. Float rounding and the code's `1e-12` norm guard
are outside it.
