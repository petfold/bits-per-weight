/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import BitsPerWeight.Cover
public import BitsPerWeight.Perceptron

/-!
# Cover's theorem for Gaussian patterns

`BitsPerWeight.Cover` counts the dichotomies of points in general position. Here the points are
the Gaussian patterns of `BitsPerWeight.Perceptron`: independent standard Gaussian vectors of a
real inner product space `E` of dimension `N`, indexed by a finite type `ι` with `P` elements.

Such patterns are almost surely in general position, and their law does not change when the
sign of a pattern is flipped, so every labelling is realised with the same probability. Hence
the probability that a threshold unit with `N` weights and zero threshold can store given labels
`±1` of `P` Gaussian patterns is exactly

  `C(P, N) / 2 ^ P = 2 ^ (1 - P) * ∑ k < N, (P - 1).choose k`,

Cover's formula. It is `1` for `P ≤ N` and `1 / 2` for `P = 2 N`.

## Main results

* `ae_generalPosition`: Gaussian patterns are almost surely in general position.
* `gaussianPatterns_exists_stores`: the probability that some weight vector stores the labels
  is `coverCount P N / 2 ^ P`.
* `gaussianPatterns_exists_stores_eq_one`: it is `1` if `P ≤ N`.
* `gaussianPatterns_exists_stores_eq_half`: it is `1 / 2` if `P = 2 N`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Set Module
open scoped ENNReal InnerProductSpace

namespace BitsPerWeight

/-! ### A null set criterion for finite products -/

/-- A measurable set of a finite product is null if all its sections along one coordinate
are null. -/
theorem pi_null_of_update_null {δ : Type*} [Fintype δ] [DecidableEq δ] {X : δ → Type*}
    [∀ i, MeasurableSpace (X i)] (μ : ∀ i, Measure (X i)) [∀ i, SigmaFinite (μ i)]
    {s : Set (∀ i, X i)} (hs : MeasurableSet s) (i₀ : δ)
    (h : ∀ x, μ i₀ {u | Function.update x i₀ u ∈ s} = 0) : Measure.pi μ s = 0 := by
  rcases isEmpty_or_nonempty (∀ i, X i) with hX | ⟨⟨x₀⟩⟩
  · rw [Set.eq_empty_of_isEmpty s, measure_empty]
  have hf : Measurable (s.indicator (1 : (∀ i, X i) → ℝ≥0∞)) := measurable_one.indicator hs
  have hzero : (fun x : ∀ i, X i =>
      ∫⁻ u, s.indicator (1 : (∀ i, X i) → ℝ≥0∞) (Function.update x i₀ u) ∂μ i₀) = 0 := by
    funext x
    have hind : (fun u => s.indicator (1 : (∀ i, X i) → ℝ≥0∞) (Function.update x i₀ u))
        = (Function.update x i₀ ⁻¹' s).indicator 1 := by
      funext u
      rfl
    rw [hind, lintegral_indicator_one (measurable_update x hs)]
    exact h x
  rw [← lintegral_indicator_one hs, lintegral_eq_lmarginal_univ x₀,
    lmarginal_erase' _ hf (Finset.mem_univ i₀), hzero]
  simp [lmarginal]

variable {ι : Type*} [Fintype ι]
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-! ### Dichotomies and stored labels -/

omit [Fintype ι] [MeasurableSpace E] [BorelSpace E] in
/-- A labelling is a dichotomy of the patterns exactly if some weight vector stores the
corresponding labels `±1` with zero threshold. -/
theorem mem_dichotomies_iff_exists_stores (x : ι → E) (σ : ι → Bool) :
    σ ∈ dichotomies ℝ x ↔ ∃ w : E, (x, w) ∈ stores (fun i => sgn (σ i)) 0 := by
  simp only [mem_stores_iff, Pi.zero_apply, zero_mul]
  constructor
  · rintro ⟨f, hf⟩
    refine ⟨(InnerProductSpace.toDual ℝ E).symm (LinearMap.toContinuousLinearMap f), fun i => ?_⟩
    rw [InnerProductSpace.toDual_symm_apply]
    exact hf i
  · rintro ⟨w, hw⟩
    exact ⟨(innerSL ℝ w).toLinearMap, fun i => by simpa using hw i⟩

omit [MeasurableSpace E] [BorelSpace E] in
/-- The patterns of which a given labelling is a dichotomy form an open set. -/
theorem isOpen_setOf_mem_dichotomies (σ : ι → Bool) :
    IsOpen {x : ι → E | σ ∈ dichotomies ℝ x} := by
  have h : {x : ι → E | σ ∈ dichotomies ℝ x}
      = ⋃ w : E, ⋂ i, {x : ι → E | 0 < sgn (σ i) * ⟪w, x i⟫_ℝ} := by
    ext x
    simp [mem_dichotomies_iff_exists_stores, mem_stores_iff]
  rw [h]
  refine isOpen_iUnion fun w => isOpen_iInter_of_finite fun i => ?_
  exact isOpen_lt continuous_const (by fun_prop)

/-! ### Flipping signs -/

/-- Flip the sign of every pattern whose label is false. -/
noncomputable def flipPatterns (σ : ι → Bool) (x : ι → E) : ι → E := fun i => (sgn (σ i) : ℝ) • x i

/-- The law of the patterns does not change when signs are flipped. -/
theorem measurePreserving_flipPatterns (σ : ι → Bool) :
    MeasurePreserving (flipPatterns σ) (gaussianPatterns ι E) (gaussianPatterns ι E) := by
  have h : ∀ b : Bool,
      MeasurePreserving (fun v : E => (sgn b : ℝ) • v) (stdGaussian E) (stdGaussian E) := by
    intro b
    cases b
    · have h' : (fun v : E => (sgn false : ℝ) • v) = LinearIsometryEquiv.neg ℝ := by
        funext v
        simp
      rw [h']
      exact ⟨(LinearIsometryEquiv.neg ℝ).continuous.measurable, stdGaussian_map _⟩
    · have h' : (fun v : E => (sgn true : ℝ) • v) = id := by
        funext v
        simp
      rw [h']
      exact MeasurePreserving.id _
  exact measurePreserving_pi _ _ (f := fun i v => (sgn (σ i) : ℝ) • v) fun i => h (σ i)

omit [Fintype ι] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
/-- A labelling is a dichotomy of the patterns exactly if the labelling "all true" is a
dichotomy of the patterns with flipped signs. -/
theorem mem_dichotomies_flipPatterns (σ : ι → Bool) (x : ι → E) :
    (fun _ => true) ∈ dichotomies ℝ (flipPatterns σ x) ↔ σ ∈ dichotomies ℝ x := by
  simp only [dichotomies, Realises, flipPatterns, mem_ofPred_eq, sgn_true, one_mul, map_smul,
    smul_eq_mul]

/-- Every labelling is a dichotomy of Gaussian patterns with the same probability. -/
theorem gaussianPatterns_mem_dichotomies_eq (σ : ι → Bool) :
    gaussianPatterns ι E {x | σ ∈ dichotomies ℝ x}
      = gaussianPatterns ι E {x | (fun _ => true) ∈ dichotomies ℝ x} := by
  rw [← (measurePreserving_flipPatterns σ).measure_preimage
    (s := {x | (fun _ => true) ∈ dichotomies ℝ x})
    (isOpen_setOf_mem_dichotomies _).measurableSet.nullMeasurableSet]
  congr 1
  ext x
  exact (mem_dichotomies_flipPatterns σ x).symm

/-! ### Gaussian patterns are in general position -/

/-- A hyperplane, through the origin or not, has Gaussian measure zero. -/
theorem stdGaussian_setOf_inner_eq {a : E} (ha : a ≠ 0) (c : ℝ) :
    stdGaussian E {u | ⟪a, u⟫_ℝ = c} = 0 := by
  have h : {u : E | ⟪a, u⟫_ℝ = c} = (innerSL ℝ a) ⁻¹' {c} := by
    ext u
    simp
  rw [h, ← Measure.map_apply (innerSL ℝ a).continuous.measurable (measurableSet_singleton c),
    IsGaussian.map_eq_gaussianReal (innerSL ℝ a), integral_strongDual_stdGaussian,
    variance_dual_stdGaussian, innerSL_apply_norm]
  have hv : (‖a‖ ^ 2).toNNReal ≠ 0 := by
    rw [Ne, Real.toNNReal_eq_zero, not_le]
    exact pow_pos (norm_pos_iff.mpr ha) 2
  have : NullSingletonClass (gaussianReal 0 (‖a‖ ^ 2).toNNReal) :=
    nullSingletonClass_gaussianReal hv
  exact measure_singleton c

/-- A proper subspace has Gaussian measure zero. -/
theorem stdGaussian_submodule_eq_zero {S : Submodule ℝ E} (hS : S ≠ ⊤) :
    stdGaussian E (S : Set E) = 0 := by
  obtain ⟨u, huS, hu⟩ : ∃ u ∈ Sᗮ, u ≠ 0 := by
    rw [← Submodule.ne_bot_iff]
    rwa [Ne, Submodule.orthogonal_eq_bot_iff]
  exact measure_mono_null (fun w hw => (S.mem_orthogonal' u).1 huS w hw)
    (stdGaussian_setOf_inner_eq hu 0)

/-- Let `L` map `E` continuously to a normed space `F` in such a way that the preimage of every
subspace of dimension less than `m` is a Gaussian null set. Then the images under `L` of any at
most `m` of the Gaussian patterns are almost surely linearly independent. (With `L = id` these
are the patterns themselves; with `L u = (u, 1)` the patterns with a constant input for the
bias.) -/
theorem ae_linearIndependent_map_comp [DecidableEq ι] {F : Type*} [NormedAddCommGroup F]
    [NormedSpace ℝ F] {L : E → F} (hL : Continuous L) {m : ℕ}
    (hnull : ∀ S : Submodule ℝ F, finrank ℝ S < m → stdGaussian E (L ⁻¹' S) = 0) :
    ∀ (k : ℕ) (e : Fin k → ι), Function.Injective e → k ≤ m →
      ∀ᵐ x ∂gaussianPatterns ι E, LinearIndependent ℝ (fun j => L (x (e j))) := by
  intro k
  induction k with
  | zero =>
    intro e _ _
    exact .of_forall fun x => linearIndependent_empty_type
  | succ k ih =>
    intro e he hk
    have hIH := ih (e ∘ Fin.succ) (he.comp (Fin.succ_injective _)) (by omega)
    have hopen : ∀ {n : ℕ} (g : Fin n → ι),
        IsOpen {x : ι → E | LinearIndependent ℝ (fun j => L (x (g j)))} := fun g => by
      have hc : Continuous fun x : ι → E => fun j => L (x (g j)) :=
        continuous_pi fun j => hL.comp (continuous_apply (g j))
      exact (isOpen_setOfPred_linearIndependent (𝕜 := ℝ)).preimage hc
    -- the patterns for which the first vector lies in the span of the others, which are
    -- linearly independent
    have hBmeas : MeasurableSet
        ({x : ι → E | LinearIndependent ℝ (fun j : Fin k => L (x (e j.succ)))}
          \ {x : ι → E | LinearIndependent ℝ (fun j => L (x (e j)))}) :=
      (hopen (e ∘ Fin.succ)).measurableSet.diff (hopen e).measurableSet
    have hBnull : gaussianPatterns ι E
        ({x : ι → E | LinearIndependent ℝ (fun j : Fin k => L (x (e j.succ)))}
          \ {x : ι → E | LinearIndependent ℝ (fun j => L (x (e j)))}) = 0 := by
      refine pi_null_of_update_null _ hBmeas (e 0) fun x => ?_
      -- the span of fewer than `m` vectors has dimension less than `m`
      have hfin : finrank ℝ (Submodule.span ℝ (Set.range fun j : Fin k => L (x (e j.succ))))
          < m := by
        have h1 := finrank_range_le_card (R := ℝ) (fun j : Fin k => L (x (e j.succ)))
        rw [Set.finrank, Fintype.card_fin] at h1
        omega
      refine measure_mono_null ?_ (hnull _ hfin)
      rintro u ⟨h1, h2⟩
      have hrest : (fun j : Fin k => L (Function.update x (e 0) u (e j.succ)))
          = fun j => L (x (e j.succ)) := by
        funext j
        rw [Function.update_of_ne (fun h => Fin.succ_ne_zero j (he h))]
      have hcons : (fun j => L (Function.update x (e 0) u (e j)))
          = (Fin.cons (L u) (fun j : Fin k => L (x (e j.succ))) : Fin (k + 1) → F) := by
        funext j
        refine Fin.cases ?_ (fun j => ?_) j
        · simp
        · simpa using congrFun hrest j
      rw [mem_ofPred_eq, hcons, linearIndependent_finCons] at h2
      rw [mem_ofPred_eq, hrest] at h1
      by_contra hu
      exact h2 ⟨h1, hu⟩
    have hsub : {x : ι → E | ¬ LinearIndependent ℝ (fun j => L (x (e j)))}
        ⊆ {x : ι → E | ¬ LinearIndependent ℝ (fun j : Fin k => L (x (e j.succ)))}
          ∪ ({x : ι → E | LinearIndependent ℝ (fun j : Fin k => L (x (e j.succ)))}
            \ {x : ι → E | LinearIndependent ℝ (fun j => L (x (e j)))}) := by
      intro x hx
      by_cases h : LinearIndependent ℝ (fun j : Fin k => L (x (e j.succ)))
      · exact Or.inr ⟨h, hx⟩
      · exact Or.inl h
    rw [ae_iff]
    exact measure_mono_null hsub (measure_union_null (ae_iff.mp hIH) hBnull)

/-- Any at most `finrank ℝ E` of the Gaussian patterns are almost surely linearly
independent. -/
theorem ae_linearIndependent_comp [DecidableEq ι] (k : ℕ) (e : Fin k → ι)
    (he : Function.Injective e) (hk : k ≤ finrank ℝ E) :
    ∀ᵐ x ∂gaussianPatterns ι E, LinearIndependent ℝ (x ∘ e) :=
  ae_linearIndependent_map_comp (L := id) continuous_id
    (fun S hS => stdGaussian_submodule_eq_zero (by
      rintro rfl
      rw [finrank_top] at hS
      exact lt_irrefl _ hS))
    k e he hk

/-- **Gaussian patterns are almost surely in general position.** -/
theorem ae_generalPosition : ∀ᵐ x ∂gaussianPatterns ι E, GeneralPosition ℝ x := by
  classical
  unfold GeneralPosition
  rw [ae_all_iff]
  intro k
  rw [ae_all_iff]
  intro e
  by_cases he : Function.Injective e
  · by_cases hk : k ≤ finrank ℝ E
    · filter_upwards [ae_linearIndependent_comp k e he hk] with x hx _ _ using hx
    · exact .of_forall fun x _ h => absurd h hk
  · exact .of_forall fun x h => absurd h he

/-- Points in general position exist, for every number of points and every dimension. -/
theorem exists_generalPosition (ι : Type*) [Fintype ι] (E : Type*) [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] : ∃ x : ι → E, GeneralPosition ℝ x := by
  borelize E
  exact (ae_generalPosition (ι := ι) (E := E)).exists

/-! ### The probability of storing given labels -/

/-- If a random set of labellings almost surely has `c` elements, the probabilities of the
labellings add up to `c`. -/
theorem sum_measure_mem_eq_of_ae_ncard {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {α : Type*} [Fintype α] (D : Ω → Set α)
    (hmeas : ∀ a, MeasurableSet {ω | a ∈ D ω}) {c : ℕ} (hc : ∀ᵐ ω ∂μ, (D ω).ncard = c) :
    ∑ a, μ {ω | a ∈ D ω} = c := by
  classical
  calc ∑ a, μ {ω | a ∈ D ω}
      = ∑ a, ∫⁻ ω, {ω | a ∈ D ω}.indicator 1 ω ∂μ := by
        simp_rw [lintegral_indicator_one (hmeas _)]
    _ = ∫⁻ ω, ∑ a, {ω | a ∈ D ω}.indicator 1 ω ∂μ := by
        rw [lintegral_finsetSum _ fun a _ => measurable_one.indicator (hmeas a)]
    _ = ∫⁻ ω, ((D ω).ncard : ℝ≥0∞) ∂μ := by
        refine lintegral_congr fun ω => ?_
        have hcoe : (↑(Finset.univ.filter fun a => a ∈ D ω) : Set α) = D ω := by
          ext a
          simp
        rw [← hcoe, Set.ncard_coe_finset, Finset.card_filter]
        push_cast
        refine Finset.sum_congr rfl fun a _ => ?_
        simp [Set.indicator]
    _ = ∫⁻ _, (c : ℝ≥0∞) ∂μ := by
        refine lintegral_congr_ae ?_
        filter_upwards [hc] with ω hω
        rw [hω]
    _ = c := by simp

/-- Each labelling is a dichotomy of `P` Gaussian patterns in dimension `N` with probability
`C(P, N) / 2 ^ P`. -/
theorem gaussianPatterns_mem_dichotomies (σ : ι → Bool) :
    gaussianPatterns ι E {x | σ ∈ dichotomies ℝ x}
      = coverCount (Fintype.card ι) (finrank ℝ E) / 2 ^ Fintype.card ι := by
  classical
  have hmeas : ∀ τ : ι → Bool, MeasurableSet {x : ι → E | τ ∈ dichotomies ℝ x} := fun τ =>
    (isOpen_setOf_mem_dichotomies τ).measurableSet
  -- the probabilities of all labellings add up to the expected number of dichotomies
  have hsum : ∑ τ : ι → Bool, gaussianPatterns ι E {x | τ ∈ dichotomies ℝ x}
      = coverCount (Fintype.card ι) (finrank ℝ E) :=
    sum_measure_mem_eq_of_ae_ncard (gaussianPatterns ι E) (fun x => dichotomies ℝ x) hmeas
      (ae_generalPosition.mono fun x hx => ncard_dichotomies hx)
  have hall : ∀ τ : ι → Bool, gaussianPatterns ι E {x | τ ∈ dichotomies ℝ x}
      = gaussianPatterns ι E {x | σ ∈ dichotomies ℝ x} := fun τ =>
    (gaussianPatterns_mem_dichotomies_eq τ).trans (gaussianPatterns_mem_dichotomies_eq σ).symm
  simp_rw [hall] at hsum
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, nsmul_eq_mul]
    at hsum
  rw [ENNReal.eq_div_iff (by positivity) (by simp), ← hsum]
  push_cast
  rfl

/-- **Cover's theorem for Gaussian patterns.** A threshold unit with `N` weights and zero
threshold can store given labels `±1` of `P` Gaussian patterns with probability
`C(P, N) / 2 ^ P`. -/
theorem gaussianPatterns_exists_stores (σ : ι → Bool) :
    gaussianPatterns ι E {x | ∃ w : E, (x, w) ∈ stores (fun i => sgn (σ i)) 0}
      = coverCount (Fintype.card ι) (finrank ℝ E) / 2 ^ Fintype.card ι := by
  simp_rw [← mem_dichotomies_iff_exists_stores]
  exact gaussianPatterns_mem_dichotomies σ

/-- With at most as many patterns as weights, the labels can almost surely be stored. -/
theorem gaussianPatterns_exists_stores_eq_one (σ : ι → Bool)
    (h : Fintype.card ι ≤ finrank ℝ E) :
    gaussianPatterns ι E {x | ∃ w : E, (x, w) ∈ stores (fun i => sgn (σ i)) 0} = 1 := by
  rw [gaussianPatterns_exists_stores, coverCount_eq_two_pow h]
  push_cast
  exact ENNReal.div_self (by positivity) (by simp)

/-- **Capacity.** With twice as many patterns as weights, the labels can be stored with
probability one half. -/
theorem gaussianPatterns_exists_stores_eq_half (σ : ι → Bool)
    (h : Fintype.card ι = 2 * finrank ℝ E) (hE : finrank ℝ E ≠ 0) :
    gaussianPatterns ι E {x | ∃ w : E, (x, w) ∈ stores (fun i => sgn (σ i)) 0} = 2⁻¹ := by
  have h2 : (2 : ℝ≥0∞) * coverCount (Fintype.card ι) (finrank ℝ E) = 2 ^ Fintype.card ι := by
    have := two_mul_coverCount_two_mul hE
    rw [← h] at this
    exact_mod_cast this
  rw [gaussianPatterns_exists_stores, eq_comm, ENNReal.eq_div_iff (by positivity) (by simp),
    ← h2, mul_right_comm, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]

/-- The same for arbitrary non-zero labels: only their signs matter. -/
theorem gaussianPatterns_exists_stores_of_ne_zero (y : ι → ℝ) (hy : ∀ i, y i ≠ 0) :
    gaussianPatterns ι E {x | ∃ w : E, (x, w) ∈ stores y 0}
      = coverCount (Fintype.card ι) (finrank ℝ E) / 2 ^ Fintype.card ι := by
  have h : ∀ (x : ι → E) (w : E),
      (x, w) ∈ stores y 0 ↔ (x, w) ∈ stores (fun i => sgn (decide (0 < y i))) 0 := by
    intro x w
    simp only [mem_stores_iff, Pi.zero_apply, zero_mul]
    refine forall_congr' fun i => ?_
    rcases lt_or_gt_of_ne (hy i) with hneg | hpos
    · have hdec : decide (0 < y i) = false := by simpa using hneg.le
      rw [hdec, sgn_false, neg_one_mul, neg_pos]
      refine ⟨fun h' => ?_, fun h' => mul_pos_of_neg_of_neg hneg h'⟩
      by_contra hc
      exact absurd h' (not_lt.mpr (mul_nonpos_of_nonpos_of_nonneg hneg.le (not_lt.mp hc)))
    · have hdec : decide (0 < y i) = true := by simpa using hpos
      rw [hdec, sgn_true, one_mul]
      exact mul_pos_iff_of_pos_left hpos
  simp_rw [h]
  exact gaussianPatterns_exists_stores _

end BitsPerWeight
