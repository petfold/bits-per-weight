/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import BitsPerWeight.CoverGaussian

/-!
# The capacity of a threshold unit is two patterns per weight

By Cover's theorem a threshold unit with `N` weights realises the fraction
`C(P, N) / 2 ^ P` of the dichotomies of `P` points in general position, and stores given labels
of `P` Gaussian patterns with that probability. Here it is shown that this fraction jumps from
one to zero at `P = 2 N`:

* if `P ≤ (2 - ε) N`, it is at least `1 - 4 / (ε² N)`;
* if `P ≥ (2 + ε) N`, it is at most `(2 + ε)² / (ε² N)`.

Hence the capacity `p_max = 2 N`. The two bounds are Chebyshev's inequality for the fair binomial
distribution, whose distribution function at `N - 1` with `P - 1` trials is the fraction above.

## Main results

* `one_sub_le_coverCount_div`, `coverCount_div_le`: the two bounds.
* `tendsto_coverCount_div_one`, `tendsto_coverCount_div_zero`: the limits.
* `tendsto_gaussianPatterns_exists_stores_one`, `tendsto_gaussianPatterns_exists_stores_zero`:
  the probability that a unit with `N` weights can store given labels of `P N` Gaussian patterns
  tends to one if `P N ≤ (2 - ε) N` and to zero if `P N ≥ (2 + ε) N`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Set Filter Module
open scoped ENNReal Topology

namespace BitsPerWeight

/-! ### Chebyshev's inequality for the fair binomial distribution -/

/-- The variance of the fair binomial distribution, as a sum of binomial coefficients:
`∑ k ≤ n, n.choose k * (1/2 - k/n)² = 2 ^ n / (4 n)`. -/
theorem sum_choose_mul_sq {n : ℕ} (hn : n ≠ 0) :
    ∑ k ∈ Finset.range (n + 1), (n.choose k : ℝ) * ((1 : ℝ) / 2 - k / n) ^ 2
      = (2 : ℝ) ^ n / (4 * n) := by
  obtain ⟨x, hx⟩ : ∃ x : unitInterval, (x : ℝ) = 1 / 2 :=
    ⟨⟨1 / 2, by norm_num, by norm_num⟩, rfl⟩
  have hterm : ∀ k : Fin (n + 1),
      ((x : ℝ) - (bernstein.z k : ℝ)) ^ 2 * bernstein n k x
        = (n.choose k : ℝ) * ((1 : ℝ) / 2 - ((k : ℕ) : ℝ) / n) ^ 2 / 2 ^ n := by
    intro k
    have hk : (k : ℕ) ≤ n := Nat.lt_succ_iff.mp k.isLt
    have hpow : ((1 : ℝ) / 2) ^ (k : ℕ) * (1 / 2) ^ (n - k) = 1 / 2 ^ n := by
      rw [← pow_add, Nat.add_sub_cancel' hk, one_div_pow]
    have hz : ((bernstein.z k : unitInterval) : ℝ) = ((k : ℕ) : ℝ) / n := rfl
    rw [bernstein_apply, hx, hz, show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num]
    calc ((1 : ℝ) / 2 - ((k : ℕ) : ℝ) / n) ^ 2
          * ((n.choose k : ℝ) * (1 / 2) ^ (k : ℕ) * (1 / 2) ^ (n - k))
        = (n.choose k : ℝ) * ((1 : ℝ) / 2 - ((k : ℕ) : ℝ) / n) ^ 2
          * ((1 / 2) ^ (k : ℕ) * (1 / 2) ^ (n - k)) := by ring
      _ = (n.choose k : ℝ) * ((1 : ℝ) / 2 - ((k : ℕ) : ℝ) / n) ^ 2 / 2 ^ n := by
          rw [hpow]
          ring
  have h := bernstein.variance hn x
  simp_rw [hterm] at h
  rw [Fin.sum_univ_eq_sum_range
    (fun k : ℕ => (n.choose k : ℝ) * ((1 : ℝ) / 2 - (k : ℝ) / n) ^ 2 / 2 ^ n) (n + 1),
    ← Finset.sum_div, hx] at h
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  rw [div_eq_iff (by positivity)] at h
  rw [h]
  field_simp
  ring

/-- **Chebyshev's inequality** for the fair binomial distribution: the binomial coefficients
`n.choose k` with `|1/2 - k/n| ≥ δ` add up to at most `2 ^ n / (4 n δ²)`. -/
theorem sum_choose_le {n : ℕ} (hn : n ≠ 0) {δ : ℝ} (hδ : 0 < δ) (A : Finset ℕ)
    (hA : A ⊆ Finset.range (n + 1)) (h : ∀ k ∈ A, δ ≤ |(1 : ℝ) / 2 - k / n|) :
    ∑ k ∈ A, (n.choose k : ℝ) ≤ 2 ^ n / (4 * n * δ ^ 2) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have h1 : (∑ k ∈ A, (n.choose k : ℝ)) * δ ^ 2 ≤ (2 : ℝ) ^ n / (4 * n) := by
    rw [← sum_choose_mul_sq hn, Finset.sum_mul]
    calc ∑ k ∈ A, (n.choose k : ℝ) * δ ^ 2
        ≤ ∑ k ∈ A, (n.choose k : ℝ) * ((1 : ℝ) / 2 - k / n) ^ 2 := by
          refine Finset.sum_le_sum fun k hk => ?_
          refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
          rw [← sq_abs ((1 : ℝ) / 2 - k / n)]
          exact pow_le_pow_left₀ hδ.le (h k hk) 2
      _ ≤ ∑ k ∈ Finset.range (n + 1), (n.choose k : ℝ) * ((1 : ℝ) / 2 - k / n) ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg hA fun k _ _ => by positivity
  rw [le_div_iff₀ (by positivity)]
  calc (∑ k ∈ A, (n.choose k : ℝ)) * (4 * n * δ ^ 2)
      = (∑ k ∈ A, (n.choose k : ℝ)) * δ ^ 2 * (4 * n) := by ring
    _ ≤ (2 : ℝ) ^ n / (4 * n) * (4 * n) := by gcongr
    _ = (2 : ℝ) ^ n := by field_simp

/-! ### The fraction of dichotomies -/

/-- The fraction of dichotomies of `n + 1` points is the distribution function of the fair
binomial distribution with `n` trials. -/
theorem coverCount_succ_div (n N : ℕ) :
    (coverCount (n + 1) N : ℝ) / 2 ^ (n + 1)
      = (∑ k ∈ Finset.range N, (n.choose k : ℝ)) / 2 ^ n := by
  rw [coverCount_succ, pow_succ]
  push_cast
  field_simp

theorem coverCount_div_le_one (P N : ℕ) : (coverCount P N : ℝ) / 2 ^ P ≤ 1 := by
  rw [div_le_one (by positivity)]
  exact_mod_cast coverCount_le_two_pow P N

/-- **Above capacity.** If `P ≥ (2 + ε) N`, a threshold unit with `N` weights realises at most
the fraction `(2 + ε)² / (ε² N)` of the dichotomies of `P` points in general position. -/
theorem coverCount_div_le {P N : ℕ} {ε : ℝ} (hε : 0 < ε) (hN : N ≠ 0)
    (hP : (2 + ε) * N ≤ P) : (coverCount P N : ℝ) / 2 ^ P ≤ (2 + ε) ^ 2 / (ε ^ 2 * N) := by
  have hN1 : (1 : ℝ) ≤ N := Nat.one_le_cast.mpr (Nat.pos_of_ne_zero hN)
  have hεN : 0 ≤ ε * N := by positivity
  obtain ⟨n, rfl⟩ : ∃ n, P = n + 1 := by
    refine Nat.exists_eq_succ_of_ne_zero ?_
    rintro rfl
    simp only [Nat.cast_zero] at hP
    linarith
  push_cast at hP
  have hNn : N ≤ n := by
    have : (N : ℝ) ≤ n := by linarith
    exact_mod_cast this
  have hn : n ≠ 0 := fun h => hN (Nat.le_zero.mp (h ▸ hNn))
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have hNn' : (N : ℝ) ≤ n := Nat.cast_le.mpr hNn
  have hδ : 0 < ε / (2 * (2 + ε)) := by positivity
  have hδeq : ε / (2 * (2 + ε)) = 1 / 2 - 1 / (2 + ε) := by
    field_simp
    ring
  have hsum := sum_choose_le hn hδ (Finset.range N) (Finset.range_mono (by omega)) (by
    intro k hk
    have hk1 : (k : ℝ) + 1 ≤ N := by
      have := Finset.mem_range.mp hk
      exact_mod_cast this
    have hmul := mul_le_mul_of_nonneg_left hk1 (by positivity : (0 : ℝ) ≤ 2 + ε)
    have hkn : (k : ℝ) / n ≤ 1 / (2 + ε) := by
      rw [div_le_div_iff₀ hn' (by positivity)]
      linarith
    refine le_trans ?_ (le_abs_self _)
    rw [hδeq]
    linarith)
  rw [coverCount_succ_div]
  have h4 : (4 : ℝ) * (ε / (2 * (2 + ε))) ^ 2 * (2 + ε) ^ 2 = ε ^ 2 := by
    field_simp
    ring
  calc (∑ k ∈ Finset.range N, (n.choose k : ℝ)) / 2 ^ n
      ≤ 2 ^ n / (4 * n * (ε / (2 * (2 + ε))) ^ 2) / 2 ^ n := by gcongr
    _ = (2 + ε) ^ 2 / (ε ^ 2 * n) := by
        rw [← h4]
        field_simp
    _ ≤ (2 + ε) ^ 2 / (ε ^ 2 * N) := by gcongr

/-- **Below capacity.** If `P ≤ (2 - ε) N`, a threshold unit with `N` weights realises at least
the fraction `1 - 4 / (ε² N)` of the dichotomies of `P` points in general position. -/
theorem one_sub_le_coverCount_div {P N : ℕ} {ε : ℝ} (hε : 0 < ε) (hN : N ≠ 0)
    (hP : (P : ℝ) ≤ (2 - ε) * N) : 1 - 4 / (ε ^ 2 * N) ≤ (coverCount P N : ℝ) / 2 ^ P := by
  have hN0 : (0 : ℝ) < N := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hN)
  have hpos : 0 ≤ 4 / (ε ^ 2 * N) := by positivity
  rcases le_or_gt P N with hPN | hPN
  · -- at most as many points as weights: every dichotomy is realised
    rw [coverCount_eq_two_pow hPN]
    push_cast
    rw [div_self (by positivity)]
    linarith
  obtain ⟨n, rfl⟩ : ∃ n, P = n + 1 := Nat.exists_eq_succ_of_ne_zero (by omega)
  push_cast at hP
  have hNn : N ≤ n := by omega
  have hn : n ≠ 0 := by omega
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have hNn' : (N : ℝ) ≤ n := Nat.cast_le.mpr hNn
  have hε2 : 0 ≤ ε ^ 2 * N := by positivity
  have hsum := sum_choose_le hn (by positivity : 0 < ε / 4) (Finset.Ico N (n + 1))
    (fun k hk => Finset.mem_range.mpr (Finset.mem_Ico.mp hk).2) (by
    intro k hk
    have hNk : (N : ℝ) ≤ k := Nat.cast_le.mpr (Finset.mem_Ico.mp hk).1
    have hmul := mul_le_mul_of_nonneg_right hP (by positivity : (0 : ℝ) ≤ 1 / 2 + ε / 4)
    have hkn : 1 / 2 + ε / 4 ≤ (k : ℝ) / n := by
      rw [le_div_iff₀ hn']
      nlinarith
    refine le_trans ?_ (neg_le_abs _)
    linarith)
  have htotal : (∑ k ∈ Finset.range N, (n.choose k : ℝ))
      + ∑ k ∈ Finset.Ico N (n + 1), (n.choose k : ℝ) = (2 : ℝ) ^ n := by
    rw [Finset.sum_range_add_sum_Ico _ (by omega : N ≤ n + 1)]
    exact_mod_cast Nat.sum_range_choose n
  rw [coverCount_succ_div]
  have h1 : (∑ k ∈ Finset.Ico N (n + 1), (n.choose k : ℝ)) / (2 : ℝ) ^ n ≤ 4 / (ε ^ 2 * N) := by
    calc (∑ k ∈ Finset.Ico N (n + 1), (n.choose k : ℝ)) / (2 : ℝ) ^ n
        ≤ (2 : ℝ) ^ n / (4 * n * (ε / 4) ^ 2) / (2 : ℝ) ^ n := by gcongr
      _ = 4 / (ε ^ 2 * n) := by
          field_simp
      _ ≤ 4 / (ε ^ 2 * N) := by gcongr
  have h2 : (∑ k ∈ Finset.range N, (n.choose k : ℝ)) / (2 : ℝ) ^ n
      + (∑ k ∈ Finset.Ico N (n + 1), (n.choose k : ℝ)) / (2 : ℝ) ^ n = 1 := by
    rw [← add_div, htotal, div_self (by positivity)]
  linarith

/-! ### The limits -/

/-- Above capacity the fraction of dichotomies tends to zero. -/
theorem tendsto_coverCount_div_zero {P : ℕ → ℕ} {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (2 + ε) * N ≤ P N) :
    Tendsto (fun N : ℕ => (coverCount (P N) N : ℝ) / 2 ^ P N) atTop (𝓝 0) := by
  have hlim : Tendsto (fun N : ℕ => (2 + ε) ^ 2 / (ε ^ 2 * N)) atTop (𝓝 0) := by
    refine (tendsto_const_div_atTop_nhds_zero_nat ((2 + ε) ^ 2 / ε ^ 2)).congr fun N => ?_
    rw [div_div]
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (.of_forall fun N => by positivity) ?_
  filter_upwards [hP, eventually_ne_atTop 0] with N hN hN0 using coverCount_div_le hε hN0 hN

/-- Below capacity the fraction of dichotomies tends to one. -/
theorem tendsto_coverCount_div_one {P : ℕ → ℕ} {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (P N : ℝ) ≤ (2 - ε) * N) :
    Tendsto (fun N : ℕ => (coverCount (P N) N : ℝ) / 2 ^ P N) atTop (𝓝 1) := by
  have hlim : Tendsto (fun N : ℕ => 1 - 4 / (ε ^ 2 * N)) atTop (𝓝 1) := by
    have h0 : Tendsto (fun N : ℕ => 4 / (ε ^ 2 * N)) atTop (𝓝 0) := by
      refine (tendsto_const_div_atTop_nhds_zero_nat (4 / ε ^ 2)).congr fun N => ?_
      rw [div_div]
    simpa using tendsto_const_nhds (x := (1 : ℝ)).sub h0
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlim tendsto_const_nhds ?_
    (.of_forall fun N => coverCount_div_le_one _ _)
  filter_upwards [hP, eventually_ne_atTop 0] with N hN hN0
    using one_sub_le_coverCount_div hε hN0 hN

/-! ### Gaussian patterns -/

theorem ofReal_coverCount_div (P N : ℕ) :
    ENNReal.ofReal ((coverCount P N : ℝ) / 2 ^ P) = (coverCount P N : ℝ≥0∞) / 2 ^ P := by
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_natCast,
    ENNReal.ofReal_pow (by norm_num), ENNReal.ofReal_ofNat]

variable {ι : ℕ → Type*} [∀ N, Fintype (ι N)]
variable {E : ℕ → Type*} [∀ N, NormedAddCommGroup (E N)] [∀ N, InnerProductSpace ℝ (E N)]
  [∀ N, FiniteDimensional ℝ (E N)] [∀ N, MeasurableSpace (E N)] [∀ N, BorelSpace (E N)]

/-- **Below capacity.** If the number of Gaussian patterns is at most `(2 - ε) N`, a threshold
unit with `N` weights can store any given labels with probability tending to one. -/
theorem tendsto_gaussianPatterns_exists_stores_one (hdim : ∀ N, finrank ℝ (E N) = N)
    (σ : ∀ N, ι N → Bool) {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (Fintype.card (ι N) : ℝ) ≤ (2 - ε) * N) :
    Tendsto (fun N : ℕ => gaussianPatterns (ι N) (E N)
      {x | ∃ w : E N, (x, w) ∈ stores (fun i => sgn (σ N i)) 0}) atTop (𝓝 1) := by
  have h : ∀ N, gaussianPatterns (ι N) (E N)
      {x | ∃ w : E N, (x, w) ∈ stores (fun i => sgn (σ N i)) 0}
      = ENNReal.ofReal ((coverCount (Fintype.card (ι N)) N : ℝ) / 2 ^ Fintype.card (ι N)) :=
    fun N => by rw [gaussianPatterns_exists_stores, hdim N, ofReal_coverCount_div]
  simp_rw [h]
  simpa using ENNReal.tendsto_ofReal (tendsto_coverCount_div_one hε hP)

/-- **Above capacity.** If the number of Gaussian patterns is at least `(2 + ε) N`, a threshold
unit with `N` weights can store any given labels only with probability tending to zero. -/
theorem tendsto_gaussianPatterns_exists_stores_zero (hdim : ∀ N, finrank ℝ (E N) = N)
    (σ : ∀ N, ι N → Bool) {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (2 + ε) * N ≤ Fintype.card (ι N)) :
    Tendsto (fun N : ℕ => gaussianPatterns (ι N) (E N)
      {x | ∃ w : E N, (x, w) ∈ stores (fun i => sgn (σ N i)) 0}) atTop (𝓝 0) := by
  have h : ∀ N, gaussianPatterns (ι N) (E N)
      {x | ∃ w : E N, (x, w) ∈ stores (fun i => sgn (σ N i)) 0}
      = ENNReal.ofReal ((coverCount (Fintype.card (ι N)) N : ℝ) / 2 ^ Fintype.card (ι N)) :=
    fun N => by rw [gaussianPatterns_exists_stores, hdim N, ofReal_coverCount_div]
  simp_rw [h]
  simpa using ENNReal.tendsto_ofReal (tendsto_coverCount_div_zero hε hP)

open scoped InnerProductSpace in
/-- Below capacity, for a unit with `N` real weights and `P N` patterns: the probability that
some weight vector `w` gives `sign ⟪w, x i⟫` the prescribed value for every `i` tends to one. -/
theorem tendsto_gaussianPatterns_exists_stores_one_euclidean (P : ℕ → ℕ)
    (σ : ∀ N, Fin (P N) → Bool) {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (P N : ℝ) ≤ (2 - ε) * N) :
    Tendsto (fun N : ℕ => gaussianPatterns (Fin (P N)) (EuclideanSpace ℝ (Fin N))
      {x | ∃ w : EuclideanSpace ℝ (Fin N), ∀ i, 0 < sgn (σ N i) * ⟪w, x i⟫_ℝ}) atTop (𝓝 1) := by
  have h := tendsto_gaussianPatterns_exists_stores_one
    (ι := fun N => Fin (P N)) (E := fun N => EuclideanSpace ℝ (Fin N))
    (fun N => finrank_euclideanSpace_fin) σ hε (by simpa using hP)
  simpa only [mem_stores_iff, Pi.zero_apply, zero_mul] using h

open scoped InnerProductSpace in
/-- Above capacity, for a unit with `N` real weights and `P N` patterns: the probability that
some weight vector `w` gives `sign ⟪w, x i⟫` the prescribed value for every `i` tends to
zero. -/
theorem tendsto_gaussianPatterns_exists_stores_zero_euclidean (P : ℕ → ℕ)
    (σ : ∀ N, Fin (P N) → Bool) {ε : ℝ} (hε : 0 < ε)
    (hP : ∀ᶠ N : ℕ in atTop, (2 + ε) * N ≤ P N) :
    Tendsto (fun N : ℕ => gaussianPatterns (Fin (P N)) (EuclideanSpace ℝ (Fin N))
      {x | ∃ w : EuclideanSpace ℝ (Fin N), ∀ i, 0 < sgn (σ N i) * ⟪w, x i⟫_ℝ}) atTop (𝓝 0) := by
  have h := tendsto_gaussianPatterns_exists_stores_zero
    (ι := fun N => Fin (P N)) (E := fun N => EuclideanSpace ℝ (Fin N))
    (fun N => finrank_euclideanSpace_fin) σ hε (by simpa using hP)
  simpa only [mem_stores_iff, Pi.zero_apply, zero_mul] using h

end BitsPerWeight
