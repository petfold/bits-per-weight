/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import Mathlib

/-!
# A code against a random solution set

This file contains the two counting arguments behind Proposition 1 of the note
*How many bits can a weight store?* in an abstract form.

* `Ω` is the space of the random data (the patterns), with probability measure `μ`;
* `W` is the space of weight vectors, with a probability measure `σ` (the "uniform" measure);
* `T ⊆ Ω × W` is the set of pairs `(ω, w)` such that `w` is a solution for the data `ω`;
* `solVolume σ T ω` is the volume `V` of the solution set of `ω`.

## Main results

* `measure_exists_mem_code_le`: if the law of the data is symmetric enough for every code word
  to be "as likely a solution as a `σ`-random weight vector", then for a finite code `C` and
  every `t`,
  `P[some member of C is a solution] ≤ P[V > t] + |C| * t`.
* `measure_forall_notMem_randomCode_le`: for `M` independent `σ`-distributed code words, drawn
  independently of the data, and every `t ≥ 0`,
  `P[no code word is a solution] ≤ P[V < t] + exp (-M t)`.

Neither statement is asymptotic and neither refers to perceptrons.
-/

@[expose] public section

open MeasureTheory Set
open scoped ENNReal

namespace BitsPerWeight

variable {Ω W : Type*} [MeasurableSpace Ω] [MeasurableSpace W]

/-- The volume of the solution set of `ω`: the `σ`-measure of `{w | (ω, w) ∈ T}`. -/
noncomputable def solVolume (σ : Measure W) (T : Set (Ω × W)) (ω : Ω) : ℝ≥0∞ :=
  σ (Prod.mk ω ⁻¹' T)

theorem measurable_solVolume (σ : Measure W) [SFinite σ] {T : Set (Ω × W)}
    (hT : MeasurableSet T) : Measurable (solVolume σ T) :=
  measurable_measure_prodMk_left hT

omit [MeasurableSpace Ω] in
theorem solVolume_le_one (σ : Measure W) [IsProbabilityMeasure σ] (T : Set (Ω × W)) (ω : Ω) :
    solVolume σ T ω ≤ 1 :=
  prob_le_one

/-- First-moment bound on the event that the volume is at most `t`: the set of pairs
`(ω, w)` such that `w` is a solution and the volume of the solution set of `ω` is at most `t`
has measure at most `t`. -/
theorem prod_inter_solVolume_le (μ : Measure Ω) [IsProbabilityMeasure μ] (σ : Measure W)
    [SFinite σ] {T : Set (Ω × W)} (hT : MeasurableSet T) (t : ℝ≥0∞) :
    (μ.prod σ) (T ∩ Prod.fst ⁻¹' {ω | solVolume σ T ω ≤ t}) ≤ t := by
  have hG : MeasurableSet {ω | solVolume σ T ω ≤ t} :=
    measurableSet_le (measurable_solVolume σ hT) measurable_const
  rw [Measure.prod_apply (hT.inter (measurable_fst hG))]
  calc ∫⁻ ω, σ (Prod.mk ω ⁻¹' (T ∩ Prod.fst ⁻¹' {ω | solVolume σ T ω ≤ t})) ∂μ
      ≤ ∫⁻ _, t ∂μ := by
        refine lintegral_mono fun ω => ?_
        by_cases h : solVolume σ T ω ≤ t
        · exact (measure_mono (preimage_mono inter_subset_left)).trans h
        · have hempty : Prod.mk ω ⁻¹' (T ∩ Prod.fst ⁻¹' {ω | solVolume σ T ω ≤ t}) = ∅ := by
            ext w
            simp [h]
          rw [hempty, measure_empty]
          exact zero_le
    _ = t := by simp

/-- **The first-moment bound for a fixed code.**
Let `C` be a finite set of weight vectors. Suppose that, on the event that the volume is at
most `t`, every member of `C` is at most as likely to be a solution as `σ`-almost every weight
vector (this is what rotation invariance of the patterns gives). Then the probability that
some member of `C` is a solution is at most `P[V > t] + |C| * t`. -/
theorem measure_exists_mem_code_le (μ : Measure Ω) [IsProbabilityMeasure μ] (σ : Measure W)
    [IsProbabilityMeasure σ] {T : Set (Ω × W)} (hT : MeasurableSet T) (C : Finset W) (t : ℝ≥0∞)
    (hsymm : ∀ w ∈ C, ∀ᵐ w' ∂σ,
      μ {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t} ≤ μ {ω | (ω, w') ∈ T ∧ solVolume σ T ω ≤ t}) :
    μ {ω | ∃ w ∈ C, (ω, w) ∈ T} ≤ μ {ω | t < solVolume σ T ω} + C.card * t := by
  have hG : MeasurableSet {ω | solVolume σ T ω ≤ t} :=
    measurableSet_le (measurable_solVolume σ hT) measurable_const
  have hT' : MeasurableSet (T ∩ Prod.fst ⁻¹' {ω | solVolume σ T ω ≤ t}) :=
    hT.inter (measurable_fst hG)
  -- a code word is a solution, on the event that the volume is small, with probability `≤ t`
  have hw : ∀ w ∈ C, μ {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t} ≤ t := by
    intro w hwC
    calc μ {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t}
        = ∫⁻ _, μ {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t} ∂σ := by simp
      _ ≤ ∫⁻ w', μ {ω | (ω, w') ∈ T ∧ solVolume σ T ω ≤ t} ∂σ :=
          lintegral_mono_ae (hsymm w hwC)
      _ = (μ.prod σ) (T ∩ Prod.fst ⁻¹' {ω | solVolume σ T ω ≤ t}) := by
          rw [Measure.prod_apply_symm hT']
          rfl
      _ ≤ t := prod_inter_solVolume_le μ σ hT t
  -- union bound over the code
  have hsub : {ω | ∃ w ∈ C, (ω, w) ∈ T} ⊆
      {ω | t < solVolume σ T ω} ∪ ⋃ w ∈ C, {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t} := by
    rintro ω ⟨w, hwC, hwT⟩
    by_cases h : solVolume σ T ω ≤ t
    · exact Or.inr (mem_iUnion₂.mpr ⟨w, hwC, hwT, h⟩)
    · exact Or.inl (not_le.mp h)
  calc μ {ω | ∃ w ∈ C, (ω, w) ∈ T}
      ≤ μ ({ω | t < solVolume σ T ω} ∪ ⋃ w ∈ C, {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t}) :=
        measure_mono hsub
    _ ≤ μ {ω | t < solVolume σ T ω}
          + μ (⋃ w ∈ C, {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t}) := measure_union_le _ _
    _ ≤ μ {ω | t < solVolume σ T ω}
          + ∑ w ∈ C, μ {ω | (ω, w) ∈ T ∧ solVolume σ T ω ≤ t} := by
        gcongr
        exact measure_biUnion_finset_le C _
    _ ≤ μ {ω | t < solVolume σ T ω} + ∑ _w ∈ C, t := by
        gcongr with w hwC
        exact hw w hwC
    _ = μ {ω | t < solVolume σ T ω} + C.card * t := by simp

/-- **A random code.** Draw `M` code words independently from `σ`, independently of the data.
For every `t ≥ 0`, the probability that none of them is a solution is at most
`P[V < t] + exp (-M t)`. -/
theorem measure_forall_notMem_randomCode_le (μ : Measure Ω) [IsProbabilityMeasure μ]
    (σ : Measure W) [IsProbabilityMeasure σ] {T : Set (Ω × W)} (hT : MeasurableSet T) (M : ℕ)
    {t : ℝ} (ht : 0 ≤ t) :
    (μ.prod (Measure.pi fun _ : Fin M => σ)) {p | ∀ i, (p.1, p.2 i) ∉ T} ≤
      μ {ω | solVolume σ T ω < ENNReal.ofReal t} + ENNReal.ofReal (Real.exp (-(M * t))) := by
  have hV : Measurable (solVolume σ T) := measurable_solVolume σ hT
  have hB : MeasurableSet {p : Ω × (Fin M → W) | ∀ i, (p.1, p.2 i) ∉ T} := by
    rw [ofPred_forall]
    refine MeasurableSet.iInter fun i => ?_
    exact hT.compl.preimage (measurable_fst.prodMk ((measurable_pi_apply i).comp measurable_snd))
  -- given the data, the code words miss the solution set independently
  have hsec : ∀ ω, (Measure.pi fun _ : Fin M => σ)
      (Prod.mk ω ⁻¹' {p : Ω × (Fin M → W) | ∀ i, (p.1, p.2 i) ∉ T})
        = (1 - solVolume σ T ω) ^ M := by
    intro ω
    have hpi : Prod.mk ω ⁻¹' {p : Ω × (Fin M → W) | ∀ i, (p.1, p.2 i) ∉ T}
        = Set.pi univ fun _ : Fin M => (Prod.mk ω ⁻¹' T)ᶜ := by
      ext c
      simp
    rw [hpi, Measure.pi_pi]
    simp [solVolume, prob_compl_eq_one_sub (measurable_prodMk_left hT)]
  have hpt : ∀ ω, (1 - solVolume σ T ω) ^ M ≤
      {ω | solVolume σ T ω < ENNReal.ofReal t}.indicator 1 ω
        + ENNReal.ofReal (Real.exp (-(M * t))) := by
    intro ω
    by_cases h : solVolume σ T ω < ENNReal.ofReal t
    · have h1 : (1 - solVolume σ T ω) ^ M ≤ 1 := pow_le_one₀ zero_le tsub_le_self
      have h2 : {ω | solVolume σ T ω < ENNReal.ofReal t}.indicator (1 : Ω → ℝ≥0∞) ω = 1 :=
        indicator_of_mem h _
      rw [h2]
      exact h1.trans le_self_add
    · have hle : ENNReal.ofReal t ≤ solVolume σ T ω := not_lt.mp h
      have ht1 : t ≤ 1 :=
        ENNReal.ofReal_le_one.mp (hle.trans (solVolume_le_one σ T ω))
      have h3 : (1 - solVolume σ T ω) ^ M ≤ ENNReal.ofReal (Real.exp (-(M * t))) := by
        calc (1 - solVolume σ T ω) ^ M
            ≤ (1 - ENNReal.ofReal t) ^ M :=
              pow_le_pow_left₀ zero_le (tsub_le_tsub_left hle 1) M
          _ = ENNReal.ofReal ((1 - t) ^ M) := by
              rw [ENNReal.ofReal_pow (by linarith), ENNReal.ofReal_sub _ ht, ENNReal.ofReal_one]
          _ ≤ ENNReal.ofReal (Real.exp (-(M * t))) := by
              apply ENNReal.ofReal_le_ofReal
              calc (1 - t) ^ M ≤ Real.exp (-t) ^ M :=
                    pow_le_pow_left₀ (by linarith) (Real.one_sub_le_exp_neg t) M
                _ = Real.exp (-(M * t)) := by
                    rw [← Real.exp_natCast_mul]
                    congr 1
                    ring
      exact h3.trans le_add_self
  rw [Measure.prod_apply hB]
  simp_rw [hsec]
  calc ∫⁻ ω, (1 - solVolume σ T ω) ^ M ∂μ
      ≤ ∫⁻ ω, ({ω | solVolume σ T ω < ENNReal.ofReal t}.indicator 1 ω
          + ENNReal.ofReal (Real.exp (-(M * t)))) ∂μ := lintegral_mono hpt
    _ = μ {ω | solVolume σ T ω < ENNReal.ofReal t}
          + ENNReal.ofReal (Real.exp (-(M * t))) := by
        rw [lintegral_add_right _ measurable_const,
          lintegral_indicator_one (measurableSet_lt hV measurable_const)]
        simp

end BitsPerWeight
