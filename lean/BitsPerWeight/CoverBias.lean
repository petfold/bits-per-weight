/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import BitsPerWeight.CoverCapacity

/-!
# Cover's theorem for a unit with a bias

A threshold unit with a bias answers `sign (f (x) + b)`. The bias `b` is a weight on one more
input whose value is constant and equal to one: with `withBias K x i = (x i, 1)`, the
dichotomies realised with a bias are those of the extended points without a bias
(`biasDichotomies_eq`). Cover's theorem in dimension `d + 1` therefore gives the count
`C(P, d + 1)` for `P` points whose extensions are in general position, which is Cover's
general position for affine separation: no `d + 2` or fewer of the points are affinely
dependent.

For Gaussian patterns the extended points are almost surely in general position. With a bias
the labellings are no longer equally likely to be realised (the labelling "all true" always is,
by the bias alone), so the probabilistic statement is about a labelling drawn uniformly at
random: the probabilities of the `2 ^ P` labellings add up to `C(P, N + 1)`. The capacity is
unchanged: their average tends to one for `P ≤ (2 - ε) N` and to zero for `P ≥ (2 + ε) N`.

## Main results

* `biasDichotomies_eq`: a bias is a weight on a constant input.
* `ncard_biasDichotomies`: the count `C(P, d + 1)`.
* `ae_generalPosition_withBias`: Gaussian patterns with the constant input are almost surely in
  general position.
* `sum_gaussianPatterns_mem_biasDichotomies`: the probabilities of all labellings add up to
  `C(P, N + 1)`.
* `tendsto_avg_gaussianPatterns_mem_biasDichotomies_one`, `…_zero`: the capacity is still two
  patterns per weight.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Set Filter Module
open scoped ENNReal Topology InnerProductSpace

namespace BitsPerWeight

universe u

/-! ### Counting -/

section Counting

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type u} [AddCommGroup V] [Module K V]
variable {ι : Type*}

/-- The points with one more input, which is constant and equal to one. -/
def withBias (K : Type*) [One K] (x : ι → V) : ι → V × K := fun i => (x i, 1)

/-- The dichotomies of the points `x` realised by a threshold unit with a bias: `σ` is realised
by the functional `f` and the bias `b` if `f (x i) + b` is positive where `σ i` is true and
negative where it is false. -/
def biasDichotomies (K : Type*) [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    {V : Type u} [AddCommGroup V] [Module K V] (x : ι → V) : Set (ι → Bool) :=
  {σ | ∃ (f : Dual K V) (b : K), ∀ i, 0 < sgn (σ i) * (f (x i) + b)}

/-- **A bias is a weight on a constant input.** The dichotomies realised with a bias are the
dichotomies, realised without a bias, of the points extended by an input equal to one. -/
theorem biasDichotomies_eq (x : ι → V) :
    biasDichotomies K x = dichotomies K (withBias K x) := by
  ext σ
  constructor
  · rintro ⟨f, b, h⟩
    refine ⟨f.coprod (b • LinearMap.id), fun i => ?_⟩
    simpa [withBias, LinearMap.coprod_apply] using h i
  · rintro ⟨g, hg⟩
    refine ⟨g ∘ₗ LinearMap.inl K V K, g (0, 1), fun i => ?_⟩
    have hsplit : g (x i, 1) = g (x i, 0) + g (0, 1) := by
      rw [← map_add]
      simp
    have := hg i
    rw [withBias, hsplit] at this
    simpa using this

/-- The labelling "all true" is always realised, by the bias alone. -/
theorem const_true_mem_biasDichotomies (x : ι → V) :
    (fun _ => true) ∈ biasDichotomies K x :=
  ⟨0, 1, fun i => by simp⟩

variable [Fintype ι] [FiniteDimensional K V]

/-- **Cover's theorem for a unit with a bias.** `P` points in dimension `d` whose extensions by
a constant input are in general position have exactly `C(P, d + 1)` dichotomies realised by a
threshold unit with a bias. -/
theorem ncard_biasDichotomies {x : ι → V} (hx : GeneralPosition K (withBias K x)) :
    (biasDichotomies K x).ncard = coverCount (Fintype.card ι) (finrank K V + 1) := by
  rw [biasDichotomies_eq, ncard_dichotomies hx, Module.finrank_prod, Module.finrank_self]

/-- With at most `d + 1` points, every dichotomy is realised with a bias. -/
theorem biasDichotomies_eq_univ {x : ι → V} (hx : GeneralPosition K (withBias K x))
    (h : Fintype.card ι ≤ finrank K V + 1) : biasDichotomies K x = Set.univ := by
  rw [biasDichotomies_eq]
  exact dichotomies_eq_univ hx (by rw [Module.finrank_prod, Module.finrank_self]; exact h)

/-- **Capacity with a bias.** With `2 (d + 1)` points, twice the number of weights including
the bias, exactly half of the dichotomies are realised. -/
theorem two_mul_ncard_biasDichotomies {x : ι → V} (hx : GeneralPosition K (withBias K x))
    (h : Fintype.card ι = 2 * (finrank K V + 1)) :
    2 * (biasDichotomies K x).ncard = 2 ^ Fintype.card ι := by
  rw [ncard_biasDichotomies hx, h, two_mul_coverCount_two_mul (Nat.succ_ne_zero _)]

end Counting

/-! ### The fraction of dichotomies with one more weight -/

/-- Below capacity the fraction of dichotomies realised with a bias tends to one. -/
theorem tendsto_coverCount_succ_div_one {P : ℕ → ℕ} {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (P N : ℝ) ≤ (2 - ε) * N) :
    Tendsto (fun N : ℕ => (coverCount (P N) (N + 1) : ℝ) / 2 ^ P N) atTop (𝓝 1) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (tendsto_coverCount_div_one hε hP)
    tendsto_const_nhds (.of_forall fun N => ?_) (.of_forall fun N => coverCount_div_le_one _ _)
  have h : (coverCount (P N) N : ℝ) ≤ coverCount (P N) (N + 1) :=
    Nat.cast_le.mpr (coverCount_le_succ _ _)
  gcongr

/-- Above capacity the fraction of dichotomies realised with a bias tends to zero. -/
theorem tendsto_coverCount_succ_div_zero {P : ℕ → ℕ} {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (2 + ε) * N ≤ P N) :
    Tendsto (fun N : ℕ => (coverCount (P N) (N + 1) : ℝ) / 2 ^ P N) atTop (𝓝 0) := by
  have hlim : Tendsto (fun N : ℕ => (2 + ε / 2) ^ 2 / ((ε / 2) ^ 2 * ((N + 1 : ℕ) : ℝ)))
      atTop (𝓝 0) := by
    have h := (tendsto_const_div_atTop_nhds_zero_nat ((2 + ε / 2) ^ 2 / (ε / 2) ^ 2)).comp
      (tendsto_add_atTop_nat 1)
    refine h.congr fun N => ?_
    simp only [Function.comp_apply]
    rw [div_div]
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (.of_forall fun N => by positivity) ?_
  filter_upwards [hP, tendsto_natCast_atTop_atTop.eventually_ge_atTop ((4 + ε) / ε)]
    with N hN hlarge
  refine coverCount_div_le (by positivity : 0 < ε / 2) (Nat.succ_ne_zero N) ?_
  rw [div_le_iff₀ hε] at hlarge
  push_cast
  linarith

/-! ### Gaussian patterns -/

section Gaussian

variable {ι : Type*} [Fintype ι]
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

omit [Fintype ι] [MeasurableSpace E] [BorelSpace E] in
/-- In terms of a weight vector: `σ` is realised with a bias if `sign (⟪w, x i⟫ + b)` has the
prescribed value for every `i`, for some weight vector `w` and bias `b`. -/
theorem mem_biasDichotomies_iff (x : ι → E) (σ : ι → Bool) :
    σ ∈ biasDichotomies ℝ x ↔
      ∃ (w : E) (b : ℝ), ∀ i, 0 < sgn (σ i) * (⟪w, x i⟫_ℝ + b) := by
  constructor
  · rintro ⟨f, b, h⟩
    refine ⟨(InnerProductSpace.toDual ℝ E).symm (LinearMap.toContinuousLinearMap f), b,
      fun i => ?_⟩
    rw [InnerProductSpace.toDual_symm_apply]
    exact h i
  · rintro ⟨w, b, h⟩
    exact ⟨(innerSL ℝ w).toLinearMap, b, fun i => by simpa using h i⟩

omit [MeasurableSpace E] [BorelSpace E] in
theorem isOpen_setOf_mem_biasDichotomies (σ : ι → Bool) :
    IsOpen {x : ι → E | σ ∈ biasDichotomies ℝ x} := by
  have h : {x : ι → E | σ ∈ biasDichotomies ℝ x}
      = ⋃ w : E, ⋃ b : ℝ, ⋂ i, {x : ι → E | 0 < sgn (σ i) * (⟪w, x i⟫_ℝ + b)} := by
    ext x
    simp [mem_biasDichotomies_iff]
  rw [h]
  refine isOpen_iUnion fun w => isOpen_iUnion fun b => isOpen_iInter_of_finite fun i => ?_
  exact isOpen_lt continuous_const (by fun_prop)

/-- The vectors `u` whose extension `(u, 1)` lies in a given proper subspace of `E × ℝ` form a
Gaussian null set: they lie in a hyperplane of `E` that need not pass through the origin, or
there are none. -/
theorem stdGaussian_preimage_prodMk_one {S : Submodule ℝ (E × ℝ)} (hS : S ≠ ⊤) :
    stdGaussian E ((fun u : E => (u, (1 : ℝ))) ⁻¹' S) = 0 := by
  obtain ⟨g, hg0, hg⟩ := S.exists_le_ker_of_lt_top (lt_top_iff_ne_top.mpr hS)
  -- the functional `g` is `(u, t) ↦ ⟪a, u⟫ + t * g (0, 1)`
  obtain ⟨a, ha⟩ : ∃ a : E, ∀ u : E, g (u, 0) = ⟪a, u⟫_ℝ :=
    ⟨(InnerProductSpace.toDual ℝ E).symm
      (LinearMap.toContinuousLinearMap (g ∘ₗ LinearMap.inl ℝ E ℝ)),
      fun u => by rw [InnerProductSpace.toDual_symm_apply]; rfl⟩
  have hsplit : ∀ (u : E) (t : ℝ), g (u, t) = ⟪a, u⟫_ℝ + t * g (0, 1) := by
    intro u t
    have h : ((u, t) : E × ℝ) = (u, 0) + t • ((0, 1) : E × ℝ) := by simp
    rw [h, map_add, map_smul, ha, smul_eq_mul]
  by_cases ha0 : a = 0
  · -- the functional only sees the constant input, so no extension lies in its kernel
    have hb : g (0, 1) ≠ 0 := by
      intro hb
      refine hg0 (LinearMap.ext fun p => ?_)
      rw [← Prod.mk.eta (p := p), hsplit, ha0, inner_zero_left, hb, mul_zero, add_zero]
      rfl
    have hempty : (fun u : E => (u, (1 : ℝ))) ⁻¹' (S : Set (E × ℝ)) = ∅ := by
      refine Set.eq_empty_of_forall_notMem fun u hu => ?_
      have h := LinearMap.mem_ker.mp (hg hu)
      rw [hsplit, ha0, inner_zero_left, zero_add, one_mul] at h
      exact hb h
    rw [hempty, measure_empty]
  · refine measure_mono_null (t := {u : E | ⟪a, u⟫_ℝ = -g (0, 1)}) (fun u hu => ?_)
      (stdGaussian_setOf_inner_eq ha0 _)
    have h := LinearMap.mem_ker.mp (hg hu)
    rw [hsplit, one_mul] at h
    rw [mem_ofPred_eq]
    linarith

/-- **Gaussian patterns with a constant input are almost surely in general position.** -/
theorem ae_generalPosition_withBias :
    ∀ᵐ x ∂gaussianPatterns ι E, GeneralPosition ℝ (withBias ℝ x) := by
  classical
  unfold GeneralPosition
  rw [ae_all_iff]
  intro k
  rw [ae_all_iff]
  intro e
  by_cases he : Function.Injective e
  · by_cases hk : k ≤ finrank ℝ (E × ℝ)
    · have h := ae_linearIndependent_map_comp (ι := ι) (L := fun u : E => (u, (1 : ℝ)))
        (by fun_prop) (m := finrank ℝ (E × ℝ))
        (fun S hS => stdGaussian_preimage_prodMk_one (by
          rintro rfl
          rw [finrank_top] at hS
          exact lt_irrefl _ hS)) k e he hk
      filter_upwards [h] with x hx _ _ using hx
    · exact .of_forall fun x _ h => absurd h hk
  · exact .of_forall fun x h => absurd h he

/-- **Cover's theorem for Gaussian patterns and a unit with a bias.** The probabilities that the
`2 ^ P` labellings of `P` Gaussian patterns can be stored by a unit with `N` weights and a bias
add up to `C(P, N + 1)`: a labelling drawn uniformly at random can be stored with probability
`C(P, N + 1) / 2 ^ P`. -/
theorem sum_gaussianPatterns_mem_biasDichotomies [DecidableEq ι] :
    ∑ σ : ι → Bool, gaussianPatterns ι E {x | σ ∈ biasDichotomies ℝ x}
      = coverCount (Fintype.card ι) (finrank ℝ E + 1) :=
  sum_measure_mem_eq_of_ae_ncard (gaussianPatterns ι E) (fun x => biasDichotomies ℝ x)
    (fun σ => (isOpen_setOf_mem_biasDichotomies σ).measurableSet)
    (ae_generalPosition_withBias.mono fun _ hx => ncard_biasDichotomies hx)

end Gaussian

/-! ### Capacity with a bias -/

section Limits

variable {ι : ℕ → Type*} [∀ N, Fintype (ι N)] [∀ N, DecidableEq (ι N)]
variable {E : ℕ → Type*} [∀ N, NormedAddCommGroup (E N)] [∀ N, InnerProductSpace ℝ (E N)]
  [∀ N, FiniteDimensional ℝ (E N)] [∀ N, MeasurableSpace (E N)] [∀ N, BorelSpace (E N)]

/-- **Below capacity, with a bias.** If the number of Gaussian patterns is at most `(2 - ε) N`,
a unit with `N` weights and a bias can store a labelling drawn uniformly at random with
probability tending to one. -/
theorem tendsto_avg_gaussianPatterns_mem_biasDichotomies_one (hdim : ∀ N, finrank ℝ (E N) = N)
    {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (Fintype.card (ι N) : ℝ) ≤ (2 - ε) * N) :
    Tendsto (fun N : ℕ =>
      (∑ σ : ι N → Bool, gaussianPatterns (ι N) (E N) {x | σ ∈ biasDichotomies ℝ x})
        / 2 ^ Fintype.card (ι N)) atTop (𝓝 1) := by
  have h : ∀ N, (∑ σ : ι N → Bool, gaussianPatterns (ι N) (E N) {x | σ ∈ biasDichotomies ℝ x})
      / 2 ^ Fintype.card (ι N)
      = ENNReal.ofReal
        ((coverCount (Fintype.card (ι N)) (N + 1) : ℝ) / 2 ^ Fintype.card (ι N)) :=
    fun N => by rw [sum_gaussianPatterns_mem_biasDichotomies, hdim N, ofReal_coverCount_div]
  simp_rw [h]
  simpa using ENNReal.tendsto_ofReal (tendsto_coverCount_succ_div_one hε hP)

/-- **Above capacity, with a bias.** If the number of Gaussian patterns is at least
`(2 + ε) N`, a unit with `N` weights and a bias can store a labelling drawn uniformly at random
only with probability tending to zero. -/
theorem tendsto_avg_gaussianPatterns_mem_biasDichotomies_zero (hdim : ∀ N, finrank ℝ (E N) = N)
    {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (2 + ε) * N ≤ Fintype.card (ι N)) :
    Tendsto (fun N : ℕ =>
      (∑ σ : ι N → Bool, gaussianPatterns (ι N) (E N) {x | σ ∈ biasDichotomies ℝ x})
        / 2 ^ Fintype.card (ι N)) atTop (𝓝 0) := by
  have h : ∀ N, (∑ σ : ι N → Bool, gaussianPatterns (ι N) (E N) {x | σ ∈ biasDichotomies ℝ x})
      / 2 ^ Fintype.card (ι N)
      = ENNReal.ofReal
        ((coverCount (Fintype.card (ι N)) (N + 1) : ℝ) / 2 ^ Fintype.card (ι N)) :=
    fun N => by rw [sum_gaussianPatterns_mem_biasDichotomies, hdim N, ofReal_coverCount_div]
  simp_rw [h]
  simpa using ENNReal.tendsto_ofReal (tendsto_coverCount_succ_div_zero hε hP)

end Limits

end BitsPerWeight
