/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import BitsPerWeight.Perceptron

/-!
# The volume as a fraction of the sphere

In the note the volume `V` of the solution set is the fraction of the unit sphere, in the
uniform measure, occupied by weight vectors that store the labels. In `Perceptron.lean` it is
the standard Gaussian measure of the solution cone. This file shows that the two agree, with
the uniform distribution on the sphere defined as the law of the direction `w / ‖w‖` of a
standard Gaussian vector `w` (`uniformDirection`). It is a probability measure, it is carried
by the unit sphere, and it is invariant under rotations.

That `uniformDirection` coincides with the normalised surface measure of Mathlib
(`MeasureTheory.Measure.toSphere`) is not proved here.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

namespace BitsPerWeight

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

variable (E) in
/-- The uniform distribution on the unit sphere of `E`, as the law of the direction
`w / ‖w‖` of a standard Gaussian vector `w`. -/
noncomputable def uniformDirection : Measure E :=
  (stdGaussian E).map fun w => ‖w‖⁻¹ • w

theorem measurable_direction : Measurable fun w : E => ‖w‖⁻¹ • w :=
  measurable_norm.inv.smul measurable_id

instance : IsProbabilityMeasure (uniformDirection E) :=
  (Measure.isProbabilityMeasure_map_iff measurable_direction.aemeasurable).mpr inferInstance

/-- The uniform distribution is carried by the unit sphere. -/
theorem uniformDirection_compl_sphere [Nontrivial E] :
    uniformDirection E (Metric.sphere (0 : E) 1)ᶜ = 0 := by
  unfold uniformDirection
  rw [Measure.map_apply measurable_direction Metric.isClosed_sphere.measurableSet.compl]
  refine measure_mono_null (fun w hw => ?_) (stdGaussian_singleton_zero (E := E))
  by_contra hw0
  apply hw
  have hw0' : w ≠ 0 := hw0
  rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm,
    inv_mul_cancel₀ (norm_ne_zero_iff.mpr hw0')]

/-- The uniform distribution is invariant under rotations. -/
theorem uniformDirection_map (ρ : E ≃ₗᵢ[ℝ] E) :
    (uniformDirection E).map ρ = uniformDirection E := by
  have hcomm : (⇑ρ ∘ fun w : E => ‖w‖⁻¹ • w) = (fun w : E => ‖w‖⁻¹ • w) ∘ ⇑ρ := by
    funext w
    simp [ρ.norm_map]
  unfold uniformDirection
  rw [Measure.map_map ρ.continuous.measurable measurable_direction, hcomm,
    ← Measure.map_map measurable_direction ρ.continuous.measurable, stdGaussian_map ρ]

/-- For a measurable cone, the fraction of the sphere it occupies is its standard Gaussian
measure. -/
theorem uniformDirection_apply_of_cone [Nontrivial E] {S : Set E} (hS : MeasurableSet S)
    (hcone : ∀ c : ℝ, 0 < c → ∀ w, c • w ∈ S ↔ w ∈ S) :
    uniformDirection E S = stdGaussian E S := by
  unfold uniformDirection
  rw [Measure.map_apply measurable_direction hS]
  refine measure_congr ?_
  filter_upwards [ae_stdGaussian_ne_zero (E := E)] with w hw
  exact hcone ‖w‖⁻¹ (inv_pos.mpr (norm_pos_iff.mpr hw)) w

/-- The volume of the solution set of the threshold unit is the fraction of the sphere occupied
by the weight vectors that store the labels. -/
theorem solVolume_stores_eq_uniformDirection [Nontrivial E] {ι : Type*} [Fintype ι]
    (y κ : ι → ℝ) (x : ι → E) :
    solVolume (stdGaussian E) (stores y κ) x = uniformDirection E {w | (x, w) ∈ stores y κ} :=
  (uniformDirection_apply_of_cone (measurable_prodMk_left (measurableSet_stores y κ))
    fun _ hc w => smul_mem_stores_iff y κ hc x w).symm

end BitsPerWeight
