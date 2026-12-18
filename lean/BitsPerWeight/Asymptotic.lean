/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import BitsPerWeight.Perceptron

/-!
# Proposition 1: the rate–capacity bound and its converse

A sequence of storage problems is indexed by `N` (in the note, `N` is the number of weights):
the `N`-th problem has weight space `E N`, patterns indexed by `ι N` with law `μ N`, labels
`y N` and margins `κ N`. The volume `V` of the solution set of the `N`-th problem is
`solVolume (stdGaussian (E N)) (stores (y N) (κ N)) x`.

The only input from the theory of the perceptron is the exponential rate `v` of the volume,
in bits per weight:

* `VolumeAtMost μ y κ v`: for every `ε > 0`, `V ≤ 2 ^ (-(v - ε) N)` with probability tending
  to one;
* `VolumeAtLeast μ y κ v`: for every `ε > 0`, `V ≥ 2 ^ (-(v + ε) N)` with probability tending
  to one.

For `αN` Gaussian patterns, zero margin and `α < 2`, both hold with
`v = v(α) = -g(α) / ln 2`, where `g` is Gardner's function: this is Theorem 8.4.1 of Talagrand,
*Mean Field Models for Spin Glasses*, Volume II (due to Shcherbina and Tirozzi). For patterns
with independent `±1` components it is Theorem 3 of Shcherbina and Tirozzi, *Rigorous solution
of the Gardner problem* (2003). Neither theorem is formalised here; they enter as hypotheses.

Part (i) needs Gaussian patterns (it uses rotation invariance). Part (ii) is proved for an
arbitrary law of the patterns.

## Main results

* `tendsto_measure_code_stores_zero` (Proposition 1 (i)): if `R < v` and the volume is at most
  `2 ^ (-vN)` in the above sense, then for every sequence of codes with at most `2 ^ (RN)`
  non-zero weight vectors, the probability that some member stores the labels tends to zero.
* `tendsto_measure_randomCode_not_stores_zero` (Proposition 1 (ii)): if `R > v` and the volume
  is at least `2 ^ (-vN)` in the above sense, then for at least `2 ^ (RN)` independent random
  directions, the probability that none of them stores the labels tends to zero.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal Topology

namespace BitsPerWeight

/-! ### Two limit lemmas -/

theorem tendsto_two_rpow_mul_atTop {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun N : ℕ => (2 : ℝ) ^ (ε * N)) atTop atTop :=
  (tendsto_rpow_atTop_of_base_gt_one 2 one_lt_two).comp
    (tendsto_natCast_atTop_atTop.const_mul_atTop hε)

theorem tendsto_two_rpow_neg_mul_zero {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun N : ℕ => (2 : ℝ) ^ (-ε * N)) atTop (𝓝 0) := by
  have h : (fun N : ℕ => (2 : ℝ) ^ (-ε * N)) = fun N : ℕ => ((2 : ℝ) ^ (ε * N))⁻¹ := by
    funext N
    rw [neg_mul, Real.rpow_neg (by norm_num)]
  rw [h]
  exact tendsto_inv_atTop_zero.comp (tendsto_two_rpow_mul_atTop hε)

/-- If `p N ≤ q N t + card N * t` for all `t`, the cardinalities grow at most like `2 ^ (RN)`,
and `q N (2 ^ (-(v - ε) N)) → 0` for every `ε > 0` with `R < v`, then `p N → 0`. -/
theorem tendsto_zero_of_rate_lt {p : ℕ → ℝ≥0∞} {q : ℕ → ℝ≥0∞ → ℝ≥0∞} {card : ℕ → ℕ} {R v : ℝ}
    (hRv : R < v) (hcard : ∀ N : ℕ, (card N : ℝ) ≤ 2 ^ (R * N))
    (hbound : ∀ N t, p N ≤ q N t + card N * t)
    (hvol : ∀ ε > 0,
      Tendsto (fun N : ℕ => q N (ENNReal.ofReal (2 ^ (-(v - ε) * N)))) atTop (𝓝 0)) :
    Tendsto p atTop (𝓝 0) := by
  obtain ⟨ε, hε⟩ : ∃ ε : ℝ, ε = (v - R) / 2 := ⟨_, rfl⟩
  have hεpos : 0 < ε := by rw [hε]; linarith
  have h2 : (0 : ℝ) < 2 := by norm_num
  have hmain : ∀ N : ℕ, (card N : ℝ≥0∞) * ENNReal.ofReal (2 ^ (-(v - ε) * N))
      ≤ ENNReal.ofReal (2 ^ (-ε * N)) := by
    intro N
    calc (card N : ℝ≥0∞) * ENNReal.ofReal (2 ^ (-(v - ε) * N))
        = ENNReal.ofReal (card N) * ENNReal.ofReal (2 ^ (-(v - ε) * N)) := by
          rw [ENNReal.ofReal_natCast]
      _ ≤ ENNReal.ofReal (2 ^ (R * N)) * ENNReal.ofReal (2 ^ (-(v - ε) * N)) := by
          gcongr
          exact hcard N
      _ = ENNReal.ofReal (2 ^ (R * N) * 2 ^ (-(v - ε) * N)) := by
          rw [ENNReal.ofReal_mul (by positivity)]
      _ = ENNReal.ofReal (2 ^ (-ε * N)) := by
          rw [← Real.rpow_add h2]
          congr 2
          rw [hε]
          ring
  have hlim : Tendsto (fun N : ℕ => q N (ENNReal.ofReal (2 ^ (-(v - ε) * N)))
      + ENNReal.ofReal (2 ^ (-ε * N))) atTop (𝓝 0) := by
    have h := (hvol ε hεpos).add (ENNReal.tendsto_ofReal (tendsto_two_rpow_neg_mul_zero hεpos))
    simpa using h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim
    (fun N => zero_le) (fun N => ?_)
  calc p N ≤ q N (ENNReal.ofReal (2 ^ (-(v - ε) * N)))
        + card N * ENNReal.ofReal (2 ^ (-(v - ε) * N)) := hbound N _
    _ ≤ q N (ENNReal.ofReal (2 ^ (-(v - ε) * N))) + ENNReal.ofReal (2 ^ (-ε * N)) := by
        gcongr
        exact hmain N

/-- If `p N ≤ q N t + exp (-M N * t)` for all `t ≥ 0`, the numbers `M N` grow at least like
`2 ^ (RN)`, and `q N (2 ^ (-(v + ε) N)) → 0` for every `ε > 0` with `v < R`, then `p N → 0`. -/
theorem tendsto_zero_of_rate_gt {p : ℕ → ℝ≥0∞} {q : ℕ → ℝ → ℝ≥0∞} {M : ℕ → ℕ} {R v : ℝ}
    (hRv : v < R) (hM : ∀ N : ℕ, (2 : ℝ) ^ (R * N) ≤ M N)
    (hbound : ∀ N (t : ℝ), 0 ≤ t → p N ≤ q N t + ENNReal.ofReal (Real.exp (-(M N * t))))
    (hvol : ∀ ε > 0, Tendsto (fun N : ℕ => q N (2 ^ (-(v + ε) * N))) atTop (𝓝 0)) :
    Tendsto p atTop (𝓝 0) := by
  obtain ⟨ε, hε⟩ : ∃ ε : ℝ, ε = (R - v) / 2 := ⟨_, rfl⟩
  have hεpos : 0 < ε := by rw [hε]; linarith
  have h2 : (0 : ℝ) < 2 := by norm_num
  have hpow : ∀ N : ℕ, (2 : ℝ) ^ (ε * N) ≤ M N * 2 ^ (-(v + ε) * N) := by
    intro N
    calc (2 : ℝ) ^ (ε * N) = 2 ^ (R * N) * 2 ^ (-(v + ε) * N) := by
          rw [← Real.rpow_add h2]
          congr 1
          rw [hε]
          ring
      _ ≤ M N * 2 ^ (-(v + ε) * N) := by
          gcongr
          exact hM N
  have h0 : Tendsto (fun N : ℕ => ENNReal.ofReal (Real.exp (-(2 ^ (ε * N))))) atTop (𝓝 0) := by
    have h := ENNReal.tendsto_ofReal
      (Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_two_rpow_mul_atTop hεpos))
    simpa using h
  have hlim : Tendsto (fun N : ℕ => q N (2 ^ (-(v + ε) * N))
      + ENNReal.ofReal (Real.exp (-(2 ^ (ε * N))))) atTop (𝓝 0) := by
    have h := (hvol ε hεpos).add h0
    simpa using h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim
    (fun N => zero_le) (fun N => ?_)
  calc p N ≤ q N (2 ^ (-(v + ε) * N))
        + ENNReal.ofReal (Real.exp (-(M N * 2 ^ (-(v + ε) * N)))) :=
        hbound N _ (by positivity)
    _ ≤ q N (2 ^ (-(v + ε) * N)) + ENNReal.ofReal (Real.exp (-(2 ^ (ε * N)))) := by
        gcongr
        exact hpow N

/-! ### Proposition 1 -/

section Proposition

variable {ι : ℕ → Type*} [∀ N, Fintype (ι N)]
variable {E : ℕ → Type*} [∀ N, NormedAddCommGroup (E N)] [∀ N, InnerProductSpace ℝ (E N)]
  [∀ N, FiniteDimensional ℝ (E N)] [∀ N, MeasurableSpace (E N)] [∀ N, BorelSpace (E N)]

/-- Under the pattern laws `μ N`, the volume of the solution set is at most `2 ^ (-vN)` to
exponential order: for every `ε > 0`, the probability that it exceeds `2 ^ (-(v - ε) N)`
tends to zero. -/
def VolumeAtMost (μ : ∀ N, Measure (ι N → E N)) (y κ : ∀ N, ι N → ℝ) (v : ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun N : ℕ => μ N
    {x | ENNReal.ofReal (2 ^ (-(v - ε) * N))
      < solVolume (stdGaussian (E N)) (stores (y N) (κ N)) x}) atTop (𝓝 0)

/-- Under the pattern laws `μ N`, the volume of the solution set is at least `2 ^ (-vN)` to
exponential order: for every `ε > 0`, the probability that it is below `2 ^ (-(v + ε) N)`
tends to zero. -/
def VolumeAtLeast (μ : ∀ N, Measure (ι N → E N)) (y κ : ∀ N, ι N → ℝ) (v : ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun N : ℕ => μ N
    {x | solVolume (stdGaussian (E N)) (stores (y N) (κ N)) x
      < ENNReal.ofReal (2 ^ (-(v + ε) * N))}) atTop (𝓝 0)

/-- **Proposition 1 (i): no code of rate `R < v` stores the labels.**
Let the patterns be Gaussian. Suppose the volume of the solution set is at most `2 ^ (-vN)` to
exponential order, and let
`C N` be any finite sets of non-zero weight vectors, fixed in advance, with at most `2 ^ (RN)`
members, where `R < v`. Then the probability that some member of `C N` stores the labels tends
to zero. -/
theorem tendsto_measure_code_stores_zero (y κ : ∀ N, ι N → ℝ) {R v : ℝ} (hRv : R < v)
    (hvol : VolumeAtMost (fun N => gaussianPatterns (ι N) (E N)) y κ v)
    (C : ∀ N, Finset (E N))
    (hC : ∀ N, ∀ w ∈ C N, w ≠ 0) (hcard : ∀ N : ℕ, ((C N).card : ℝ) ≤ 2 ^ (R * N)) :
    Tendsto (fun N : ℕ => gaussianPatterns (ι N) (E N)
      {x | ∃ w ∈ C N, (x, w) ∈ stores (y N) (κ N)}) atTop (𝓝 0) :=
  tendsto_zero_of_rate_lt
    (q := fun N t => gaussianPatterns (ι N) (E N)
      {x | t < solVolume (stdGaussian (E N)) (stores (y N) (κ N)) x})
    hRv hcard (fun N t => measure_exists_mem_code_stores_le (y N) (κ N) (C N) (hC N) t) hvol

/-- **Proposition 1 (ii): random codes of rate `R > v` store the labels.**
Let the patterns have arbitrary laws `μ N` (Gaussian, `±1`, …). Suppose the volume of the
solution set is at least `2 ^ (-vN)` to exponential order, and draw `M N ≥ 2 ^ (RN)` independent
standard Gaussian weight vectors (uniformly random directions), independently of the patterns,
where `R > v`. Then the probability that none of them stores the labels tends to zero. -/
theorem tendsto_measure_randomCode_not_stores_zero (μ : ∀ N, Measure (ι N → E N))
    [∀ N, IsProbabilityMeasure (μ N)] (y κ : ∀ N, ι N → ℝ) {R v : ℝ}
    (hRv : v < R) (hvol : VolumeAtLeast μ y κ v) (M : ℕ → ℕ)
    (hM : ∀ N : ℕ, (2 : ℝ) ^ (R * N) ≤ M N) :
    Tendsto (fun N : ℕ =>
      ((μ N).prod (Measure.pi fun _ : Fin (M N) => stdGaussian (E N)))
        {p | ∀ j, (p.1, p.2 j) ∉ stores (y N) (κ N)}) atTop (𝓝 0) :=
  tendsto_zero_of_rate_gt
    (q := fun N t => μ N
      {x | solVolume (stdGaussian (E N)) (stores (y N) (κ N)) x < ENNReal.ofReal t})
    hRv hM
    (fun N _ ht => measure_forall_randomCode_not_stores_le (μ N) (y N) (κ N) (M N) ht) hvol

end Proposition

/-! ### The setting of the note

`N` real weights, `P N` patterns, labels `y N i` (for instance `±1`) and zero threshold: `w`
stores the labels if `0 < y N i * ⟪w, x i⟫` for every `i`. In part (i) the patterns have
independent standard Gaussian components; in part (ii) their law is arbitrary. -/

open scoped InnerProductSpace in
/-- Proposition 1 (i) for a unit with `N` real weights and `P N` patterns. -/
theorem tendsto_measure_code_stores_zero_euclidean (P : ℕ → ℕ) (y : ∀ N, Fin (P N) → ℝ)
    {R v : ℝ} (hRv : R < v)
    (hvol : VolumeAtMost
      (fun N => gaussianPatterns (Fin (P N)) (EuclideanSpace ℝ (Fin N))) y (fun _ _ => 0) v)
    (C : ∀ N, Finset (EuclideanSpace ℝ (Fin N))) (hC : ∀ N, ∀ w ∈ C N, w ≠ 0)
    (hcard : ∀ N : ℕ, ((C N).card : ℝ) ≤ 2 ^ (R * N)) :
    Tendsto (fun N : ℕ => gaussianPatterns (Fin (P N)) (EuclideanSpace ℝ (Fin N))
      {x | ∃ w ∈ C N, ∀ i, 0 < y N i * ⟪w, x i⟫_ℝ}) atTop (𝓝 0) := by
  have h := tendsto_measure_code_stores_zero y (fun _ _ => 0) hRv hvol C hC hcard
  simpa only [mem_stores_iff, zero_mul] using h

open scoped InnerProductSpace in
/-- Proposition 1 (ii) for a unit with `N` real weights and `P N` patterns of arbitrary
law `μ N`. -/
theorem tendsto_measure_randomCode_not_stores_zero_euclidean (P : ℕ → ℕ)
    (μ : ∀ N, Measure (Fin (P N) → EuclideanSpace ℝ (Fin N))) [∀ N, IsProbabilityMeasure (μ N)]
    (y : ∀ N, Fin (P N) → ℝ) {R v : ℝ} (hRv : v < R)
    (hvol : VolumeAtLeast μ y (fun _ _ => 0) v)
    (M : ℕ → ℕ) (hM : ∀ N : ℕ, (2 : ℝ) ^ (R * N) ≤ M N) :
    Tendsto (fun N : ℕ =>
      ((μ N).prod (Measure.pi fun _ : Fin (M N) => stdGaussian (EuclideanSpace ℝ (Fin N))))
        {p | ∀ j, ¬ ∀ i, 0 < y N i * ⟪p.2 j, p.1 i⟫_ℝ}) atTop (𝓝 0) := by
  have h := tendsto_measure_randomCode_not_stores_zero μ y (fun _ _ => 0) hRv hvol M hM
  simpa only [mem_stores_iff, zero_mul] using h

end BitsPerWeight
