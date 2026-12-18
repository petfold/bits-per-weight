/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import BitsPerWeight.Core

/-!
# The threshold unit with Gaussian patterns

The patterns `x i` (`i : ι`) are independent standard Gaussian vectors of a finite-dimensional
real inner product space `E`. A weight vector `w` *stores* the labels if

  `κ i * ‖w‖ < y i * ⟪w, x i⟫`  for every `i`.

With `κ = 0` and `y i = ±1` this is the unit of the note: `sign ⟪w, x i⟫ = y i`.
A constant `κ > 0` is a margin, and `κ i = y i * τ` is a unit with threshold `τ` (in units
of `‖w‖`), as used for sparse labels. The labels are arbitrary but fixed; since the law of the
patterns is symmetric, this covers random labels drawn independently of the patterns.

Only the direction of `w` matters, so the *volume* of the solution set is measured with the
standard Gaussian measure on `E`: `solVolume (stdGaussian E) (stores y κ) x` is the probability
that a random direction stores the labels, that is, the fraction of the sphere occupied by
solutions (see `uniformDirection_apply_of_cone`).

## Main results

* `measure_exists_mem_code_stores_le`: for a finite set `C` of non-zero weight vectors,
  `P[some member of C stores the labels] ≤ P[V > t] + |C| * t`.
* `measure_forall_randomCode_not_stores_le`: for `M` independent Gaussian weight vectors,
  `P[none stores the labels] ≤ P[V < t] + exp (-M t)`. This holds for every law of the
  patterns, Gaussian or not.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Set Submodule
open scoped ENNReal InnerProductSpace

namespace BitsPerWeight

variable {ι : Type*} [Fintype ι]
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- The pairs (patterns `x`, weight vector `w`) such that `w` stores every label:
`κ i * ‖w‖ < y i * ⟪w, x i⟫` for all `i`. -/
def stores (y κ : ι → ℝ) : Set ((ι → E) × E) :=
  {p | ∀ i, κ i * ‖p.2‖ < y i * ⟪p.2, p.1 i⟫_ℝ}

variable (ι E) in
/-- The law of the patterns: independent standard Gaussian vectors. -/
noncomputable def gaussianPatterns : Measure (ι → E) :=
  Measure.pi fun _ : ι => stdGaussian E

instance : IsProbabilityMeasure (gaussianPatterns ι E) := by
  unfold gaussianPatterns
  infer_instance

omit [Fintype ι] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem mem_stores_iff (y κ : ι → ℝ) (x : ι → E) (w : E) :
    (x, w) ∈ stores y κ ↔ ∀ i, κ i * ‖w‖ < y i * ⟪w, x i⟫_ℝ :=
  Iff.rfl

theorem measurableSet_stores (y κ : ι → ℝ) : MeasurableSet (stores (E := E) y κ) := by
  unfold stores
  rw [ofPred_forall]
  refine MeasurableSet.iInter fun i => measurableSet_lt ?_ ?_
  · exact measurable_snd.norm.const_mul (κ i)
  · exact (measurable_snd.inner ((measurable_pi_apply i).comp measurable_fst)).const_mul (y i)

omit [Fintype ι] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
/-- The solution set is a cone: scaling the weight vector by a positive factor changes
nothing. -/
theorem smul_mem_stores_iff (y κ : ι → ℝ) {c : ℝ} (hc : 0 < c) (x : ι → E) (w : E) :
    (x, c • w) ∈ stores y κ ↔ (x, w) ∈ stores y κ := by
  simp only [mem_stores_iff, norm_smul_of_nonneg hc.le, real_inner_smul_left]
  refine forall_congr' fun i => ?_
  constructor
  · intro h
    have h' : c * (κ i * ‖w‖) < c * (y i * ⟪w, x i⟫_ℝ) := by linarith
    exact lt_of_mul_lt_mul_left h' hc.le
  · intro h
    have h' : c * (κ i * ‖w‖) < c * (y i * ⟪w, x i⟫_ℝ) := mul_lt_mul_of_pos_left h hc
    linarith

omit [Fintype ι] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
/-- Rotating the patterns and the weight vector together changes nothing. -/
theorem map_mem_stores_iff (y κ : ι → ℝ) (ρ : E ≃ₗᵢ[ℝ] E) (x : ι → E) (w : E) :
    ((fun i => ρ (x i), ρ w) : (ι → E) × E) ∈ stores y κ ↔ (x, w) ∈ stores y κ := by
  simp only [mem_stores_iff, LinearIsometryEquiv.norm_map, LinearIsometryEquiv.inner_map_map]

/-- The law of the patterns is rotation invariant. -/
theorem measurePreserving_gaussianPatterns (ρ : E ≃ₗᵢ[ℝ] E) :
    MeasurePreserving (fun (x : ι → E) i => ρ (x i)) (gaussianPatterns ι E)
      (gaussianPatterns ι E) :=
  measurePreserving_pi _ _ fun _ => ⟨ρ.continuous.measurable, stdGaussian_map ρ⟩

/-- The volume of the solution set does not change when the patterns are rotated. -/
theorem solVolume_stores_map (y κ : ι → ℝ) (ρ : E ≃ₗᵢ[ℝ] E) (x : ι → E) :
    solVolume (stdGaussian E) (stores y κ) (fun i => ρ (x i))
      = solVolume (stdGaussian E) (stores y κ) x := by
  have hpre : Prod.mk (fun i => ρ (x i)) ⁻¹' stores y κ
      = ρ.symm ⁻¹' (Prod.mk x ⁻¹' stores y κ) := by
    ext w
    simp only [mem_preimage]
    rw [← map_mem_stores_iff y κ ρ x (ρ.symm w), LinearIsometryEquiv.apply_symm_apply]
  have hmap : (stdGaussian E).map ρ.symm = stdGaussian E := stdGaussian_map ρ.symm
  unfold solVolume
  rw [hpre]
  conv_rhs => rw [← hmap]
  rw [Measure.map_apply ρ.symm.continuous.measurable
    (measurable_prodMk_left (measurableSet_stores y κ))]

/-- The probability that a weight vector stores the labels while the volume is at most `t`
is the same for `w` and for `ρ w`. -/
theorem measure_stores_inter_map (y κ : ι → ℝ) (ρ : E ≃ₗᵢ[ℝ] E) (w : E) (t : ℝ≥0∞) :
    gaussianPatterns ι E
        {x | (x, ρ w) ∈ stores y κ ∧ solVolume (stdGaussian E) (stores y κ) x ≤ t}
      = gaussianPatterns ι E
        {x | (x, w) ∈ stores y κ ∧ solVolume (stdGaussian E) (stores y κ) x ≤ t} := by
  have hmeas : MeasurableSet
      {x : ι → E | (x, ρ w) ∈ stores y κ ∧ solVolume (stdGaussian E) (stores y κ) x ≤ t} :=
    (measurable_prodMk_right (measurableSet_stores y κ)).inter
      (measurableSet_le (measurable_solVolume _ (measurableSet_stores y κ)) measurable_const)
  rw [← (measurePreserving_gaussianPatterns (ι := ι) ρ).measure_preimage
    hmeas.nullMeasurableSet]
  congr 1
  ext x
  simp only [mem_preimage, mem_ofPred_eq, map_mem_stores_iff, solVolume_stores_map]

/-- For any two non-zero weight vectors, the probability of storing the labels while the
volume is at most `t` is the same. -/
theorem measure_stores_inter_eq (y κ : ι → ℝ) {w w' : E} (hw : w ≠ 0) (hw' : w' ≠ 0)
    (t : ℝ≥0∞) :
    gaussianPatterns ι E
        {x | (x, w) ∈ stores y κ ∧ solVolume (stdGaussian E) (stores y κ) x ≤ t}
      = gaussianPatterns ι E
        {x | (x, w') ∈ stores y κ ∧ solVolume (stdGaussian E) (stores y κ) x ≤ t} := by
  have hc : 0 < ‖w‖ / ‖w'‖ := div_pos (norm_pos_iff.mpr hw) (norm_pos_iff.mpr hw')
  have hnorm : ‖w‖ = ‖(‖w‖ / ‖w'‖) • w'‖ := by
    rw [norm_smul_of_nonneg hc.le, div_mul_cancel₀ _ (norm_pos_iff.mpr hw').ne']
  -- a reflection maps `w` to the multiple of `w'` of the same length
  have hρ : reflection (ℝ ∙ (w - (‖w‖ / ‖w'‖) • w'))ᗮ w = (‖w‖ / ‖w'‖) • w' :=
    reflection_sub hnorm
  rw [← measure_stores_inter_map y κ (reflection (ℝ ∙ (w - (‖w‖ / ‖w'‖) • w'))ᗮ) w t, hρ]
  simp only [smul_mem_stores_iff y κ hc]

/-- The standard Gaussian measure gives no mass to the origin. -/
theorem stdGaussian_singleton_zero [Nontrivial E] : stdGaussian E {0} = 0 := by
  have hne : Nonempty (Fin (Module.finrank ℝ E)) :=
    Fin.pos_iff_nonempty.mp Module.finrank_pos
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have hpre : (fun x : Fin (Module.finrank ℝ E) → ℝ => ∑ i, x i • stdOrthonormalBasis ℝ E i)
      ⁻¹' {0} = {0} := by
    ext x
    simp only [mem_preimage, mem_singleton_iff]
    constructor
    · intro h
      funext j
      have := (stdOrthonormalBasis ℝ E).orthonormal.inner_right_fintype x j
      rw [h, inner_zero_right] at this
      simpa using this.symm
    · rintro rfl
      simp
  unfold stdGaussian
  rw [Measure.map_apply (by fun_prop) (measurableSet_singleton 0), hpre]
  exact measure_singleton 0

theorem ae_stdGaussian_ne_zero [Nontrivial E] : ∀ᵐ w ∂(stdGaussian E), w ≠ 0 := by
  rw [ae_iff]
  simpa using stdGaussian_singleton_zero (E := E)

/-- **The first-moment bound for a fixed code of weight vectors.**
For a finite set `C` of non-zero weight vectors and every `t`, the probability that some member
of `C` stores the labels is at most `P[V > t] + |C| * t`, where `V` is the volume of the
solution set. -/
theorem measure_exists_mem_code_stores_le (y κ : ι → ℝ) (C : Finset E)
    (hC : ∀ w ∈ C, w ≠ 0) (t : ℝ≥0∞) :
    gaussianPatterns ι E {x | ∃ w ∈ C, (x, w) ∈ stores y κ} ≤
      gaussianPatterns ι E {x | t < solVolume (stdGaussian E) (stores y κ) x} + C.card * t := by
  rcases subsingleton_or_nontrivial E with hE | hE
  · -- in the trivial space there is no non-zero weight vector, so the code is empty
    have hempty : {x : ι → E | ∃ w ∈ C, (x, w) ∈ stores y κ} = ∅ := by
      ext x
      simp only [mem_ofPred_eq, mem_empty_iff_false, iff_false, not_exists, not_and]
      intro w hw
      exact absurd (Subsingleton.elim w 0) (hC w hw)
    rw [hempty, measure_empty]
    exact zero_le
  · refine measure_exists_mem_code_le _ _ (measurableSet_stores y κ) C t fun w hw => ?_
    filter_upwards [ae_stdGaussian_ne_zero (E := E)] with w' hw'
    exact (measure_stores_inter_eq y κ (hC w hw) hw' t).le

/-- **A random code.** For `M` independent standard Gaussian weight vectors, drawn independently
of the patterns, and every `t ≥ 0`, the probability that none of them stores the labels is at
most `P[V < t] + exp (-M t)`. The law `μ` of the patterns is arbitrary: nothing is used about
it, so the statement covers, for instance, patterns with independent `±1` components. -/
theorem measure_forall_randomCode_not_stores_le (μ : Measure (ι → E)) [IsProbabilityMeasure μ]
    (y κ : ι → ℝ) (M : ℕ) {t : ℝ} (ht : 0 ≤ t) :
    (μ.prod (Measure.pi fun _ : Fin M => stdGaussian E))
        {p | ∀ j, (p.1, p.2 j) ∉ stores y κ} ≤
      μ {x | solVolume (stdGaussian E) (stores y κ) x < ENNReal.ofReal t}
        + ENNReal.ofReal (Real.exp (-(M * t))) :=
  measure_forall_notMem_randomCode_le μ _ (measurableSet_stores y κ) M ht

end BitsPerWeight
