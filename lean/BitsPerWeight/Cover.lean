/-
Copyright (c) 2026 Peter Földiák. Released under the MIT licence (see LICENSE in the repository).
-/
module

public import Mathlib

/-!
# Cover's function-counting theorem

Let `x i` (`i : ι`) be points of a vector space `V` of finite dimension `d` over an ordered
field `K`. A *dichotomy* is a labelling `σ : ι → Bool` of the points. It is *realised* by a
linear functional `f` (a threshold unit without bias) if `f (x i) > 0` where `σ i` is true and
`f (x i) < 0` where it is false.

The points are *in general position* if every subfamily of at most `d` of them is linearly
independent. Cover's theorem (T. M. Cover, 1965; the count goes back to L. Schläfli) says that
the number of realised dichotomies of `P` points in general position is then

  `C(P, d) = 2 * ∑ k < d, (P - 1).choose k`,

whatever the points. In particular all `2 ^ P` dichotomies are realised if `P ≤ d`, and exactly
half of them if `P = 2 d`: this is the capacity of two patterns per weight.

Nothing is assumed here: the statements are proved outright.

## Main definitions

* `GeneralPosition K x`: every subfamily of at most `finrank K V` points is linearly independent.
* `dichotomies K x`: the set of labellings realised by some linear functional.
* `coverCount P d`: Cover's number, defined by `C(P + 1, d + 1) = C(P, d + 1) + C(P, d)`.

## Main results

* `ncard_dichotomies`: `(dichotomies K x).ncard = coverCount P d` for `P` points in general
  position in dimension `d`.
* `coverCount_succ`: `coverCount (P + 1) d = 2 * ∑ k ∈ range d, P.choose k`.
* `dichotomies_eq_univ`: if `P ≤ d`, every dichotomy is realised.
* `two_mul_ncard_dichotomies`: if `P = 2 d`, exactly half of the dichotomies are realised.
* `ncard_dichotomies_lt`: if `P > d`, some dichotomy is not realised.

## The proof

Induction on the number of points, as in Cover's paper. Add a point `x₀` to the points `x`.
A dichotomy of `x` extends to the new point in one or two ways, and in two ways exactly if it is
realised by a functional that vanishes at `x₀`, that is, if it is a dichotomy of the images of
`x` in the quotient `V ⧸ span {x₀}`, which has one dimension less. Those images are again in
general position, hence `C(P + 1, d) = C(P, d) + C(P, d - 1)`.
-/

@[expose] public section

open Module Set

namespace BitsPerWeight

universe u

/-! ### Cover's number -/

/-- Cover's number `C(P, d)`: the number of dichotomies of `P` points in general position in
dimension `d` that are realised by a threshold unit without bias. It is defined by the recursion
`C(P + 1, d + 1) = C(P, d + 1) + C(P, d)`; `coverCount_succ` is the closed form. -/
def coverCount : ℕ → ℕ → ℕ
  | 0, _ => 1
  | _ + 1, 0 => 0
  | P + 1, d + 1 => coverCount P (d + 1) + coverCount P d

@[simp] theorem coverCount_zero (d : ℕ) : coverCount 0 d = 1 := by
  simp [coverCount]

@[simp] theorem coverCount_succ_zero (P : ℕ) : coverCount (P + 1) 0 = 0 := by
  simp [coverCount]

theorem coverCount_succ_succ (P d : ℕ) :
    coverCount (P + 1) (d + 1) = coverCount P (d + 1) + coverCount P d := by
  simp [coverCount]

/-- **The closed form of Cover's number**: `C(P + 1, d) = 2 * ∑ k < d, P.choose k`. -/
theorem coverCount_succ (P d : ℕ) :
    coverCount (P + 1) d = 2 * ∑ k ∈ Finset.range d, P.choose k := by
  induction P generalizing d with
  | zero =>
    cases d with
    | zero => simp
    | succ d =>
      rw [coverCount_succ_succ, coverCount_zero, coverCount_zero, Finset.sum_range_succ']
      simp
  | succ P ih =>
    cases d with
    | zero => simp
    | succ d =>
      rw [coverCount_succ_succ, ih, ih, Finset.sum_range_succ' (fun k => (P + 1).choose k),
        Finset.sum_range_succ' (fun k => P.choose k)]
      simp only [Nat.choose_succ_succ', Finset.sum_add_distrib, Nat.choose_zero_right]
      omega

theorem coverCount_le_two_pow (P d : ℕ) : coverCount P d ≤ 2 ^ P := by
  induction P generalizing d with
  | zero => simp
  | succ P ih =>
    cases d with
    | zero => simp
    | succ d =>
      rw [coverCount_succ_succ, pow_succ]
      have h1 := ih (d + 1)
      have h2 := ih d
      omega

/-- Cover's number does not decrease with the dimension. -/
theorem coverCount_le_succ (P d : ℕ) : coverCount P d ≤ coverCount P (d + 1) := by
  induction P generalizing d with
  | zero => simp
  | succ P ih =>
    cases d with
    | zero => simp
    | succ d =>
      rw [coverCount_succ_succ, coverCount_succ_succ]
      exact Nat.add_le_add (ih (d + 1)) (ih d)

/-- If there are at most as many points as dimensions, `C(P, d) = 2 ^ P`. -/
theorem coverCount_eq_two_pow {P d : ℕ} (h : P ≤ d) : coverCount P d = 2 ^ P := by
  induction P generalizing d with
  | zero => simp
  | succ P ih =>
    cases d with
    | zero => omega
    | succ d =>
      rw [coverCount_succ_succ, ih (d := d + 1) (by omega), ih (d := d) (by omega), pow_succ]
      ring

/-- If there are more points than dimensions, `C(P, d) < 2 ^ P`. -/
theorem coverCount_lt_two_pow {P d : ℕ} (h : d < P) : coverCount P d < 2 ^ P := by
  induction P generalizing d with
  | zero => omega
  | succ P ih =>
    cases d with
    | zero => simp
    | succ d =>
      rw [coverCount_succ_succ, pow_succ]
      have h1 := coverCount_le_two_pow P (d + 1)
      have h2 := ih (d := d) (by omega)
      omega

/-- **Capacity.** With twice as many points as dimensions, `C(2 d, d)` is exactly half of
`2 ^ (2 d)`. -/
theorem two_mul_coverCount_two_mul {d : ℕ} (hd : d ≠ 0) :
    2 * coverCount (2 * d) d = 2 ^ (2 * d) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hd
  have h : 2 * (m + 1) = (2 * m + 1) + 1 := by ring
  rw [h, coverCount_succ, Nat.sum_range_choose_halfway, pow_succ, pow_succ, pow_mul]
  norm_num
  ring

/-! ### Dichotomies and general position -/

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
variable {V : Type u} [AddCommGroup V] [Module K V]
variable {ι : Type*}

/-- The sign `1` or `-1` that stands for a Boolean label. -/
def sgn (b : Bool) : K := if b then 1 else -1

omit [LinearOrder K] [IsStrictOrderedRing K] in
@[simp] theorem sgn_true : (sgn true : K) = 1 := rfl

omit [LinearOrder K] [IsStrictOrderedRing K] in
@[simp] theorem sgn_false : (sgn false : K) = -1 := rfl

/-- The functional `f` realises the labelling `σ` of the points `x`: `f (x i)` is positive
where `σ i` is true and negative where it is false. -/
def Realises (f : Dual K V) (x : ι → V) (σ : ι → Bool) : Prop :=
  ∀ i, 0 < sgn (σ i) * f (x i)

theorem realises_iff (f : Dual K V) (x : ι → V) (σ : ι → Bool) :
    Realises f x σ ↔ ∀ i, (σ i = true → 0 < f (x i)) ∧ (σ i = false → f (x i) < 0) := by
  refine forall_congr' fun i => ?_
  cases σ i <;> simp

/-- The dichotomies of the points `x` that are realised by a linear functional, that is, by a
threshold unit without bias. -/
def dichotomies (K : Type*) [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    {V : Type u} [AddCommGroup V] [Module K V] (x : ι → V) : Set (ι → Bool) :=
  {σ | ∃ f : Dual K V, Realises f x σ}

/-- The points `x` are in general position: every subfamily of at most `finrank K V` of them
is linearly independent. (Subfamilies are given by injective maps from `Fin k`; see
`generalPosition_iff_finset` for the statement with finite sets of indices.) -/
def GeneralPosition (K : Type*) [Field K] {V : Type u} [AddCommGroup V] [Module K V]
    (x : ι → V) : Prop :=
  ∀ (k : ℕ) (e : Fin k → ι), Function.Injective e → k ≤ finrank K V →
    LinearIndependent K (x ∘ e)

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- General position in terms of finite sets of indices. -/
theorem generalPosition_iff_finset (x : ι → V) :
    GeneralPosition K x ↔
      ∀ s : Finset ι, s.card ≤ finrank K V → LinearIndependent K (fun i : s => x i) := by
  constructor
  · intro h s hs
    have := h s.card (Subtype.val ∘ s.equivFin.symm)
      (Subtype.val_injective.comp s.equivFin.symm.injective) hs
    exact (linearIndependent_equiv s.equivFin.symm).mp this
  · intro h k e he hk
    classical
    have hmem : ∀ j, e j ∈ Finset.univ.map ⟨e, he⟩ := fun j => by simp
    have hLI := h (Finset.univ.map ⟨e, he⟩) (by simpa using hk)
    exact hLI.comp (fun j => ⟨e j, hmem j⟩) fun j j' hjj' => he (by simpa using hjj')

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- In a space of positive dimension, points in general position are non-zero. -/
theorem GeneralPosition.ne_zero {x : ι → V} (h : GeneralPosition K x) (hd : 0 < finrank K V)
    (i : ι) : x i ≠ 0 :=
  (h 1 (fun _ => i) (Function.injective_of_subsingleton _) hd).ne_zero 0

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- General position is kept when a point is removed. -/
theorem GeneralPosition.tail {P : ℕ} {x₀ : V} {x : Fin P → V}
    (h : GeneralPosition K (Fin.cons x₀ x : Fin (P + 1) → V)) : GeneralPosition K x := by
  intro k e he hk
  simpa [Function.comp_def] using h k (Fin.succ ∘ e) ((Fin.succ_injective _).comp he) hk

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- General position is kept in the quotient by the line through one of the points: the other
points are in general position in a space of one dimension less. -/
theorem GeneralPosition.mkQ [FiniteDimensional K V] {P : ℕ} {x₀ : V} {x : Fin P → V}
    (h : GeneralPosition K (Fin.cons x₀ x : Fin (P + 1) → V)) (hx₀ : x₀ ≠ 0) :
    GeneralPosition K ((K ∙ x₀).mkQ ∘ x) := by
  intro k e he hk
  have hfin : finrank K (V ⧸ (K ∙ x₀)) + 1 = finrank K V := by
    rw [← (K ∙ x₀).finrank_quotient_add_finrank, finrank_span_singleton hx₀]
  have hinj : Function.Injective (Fin.cons 0 (Fin.succ ∘ e) : Fin (k + 1) → Fin (P + 1)) :=
    Fin.cons_injective_iff.2
      ⟨by rintro ⟨i, hi⟩; exact Fin.succ_ne_zero _ hi, (Fin.succ_injective _).comp he⟩
  have hLI := h (k + 1) _ hinj (by omega)
  have hcomp : (Fin.cons x₀ x : Fin (P + 1) → V)
      ∘ (Fin.cons 0 (Fin.succ ∘ e) : Fin (k + 1) → Fin (P + 1))
      = (Fin.cons x₀ (x ∘ e) : Fin (k + 1) → V) := by
    funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp
  rw [hcomp, linearIndependent_finCons] at hLI
  exact hLI.1.map (f := (K ∙ x₀).mkQ)
    (by rw [Submodule.ker_mkQ, Submodule.disjoint_span_singleton' hx₀]; exact hLI.2)

/-! ### Adding a point -/

/-- Finitely many strict inequalities survive a small perturbation in both directions. -/
theorem exists_pos_forall_perturb [Finite ι] (a c : ι → K) (ha : ∀ i, 0 < a i) :
    ∃ ε : K, 0 < ε ∧ ∀ i, 0 < a i + ε * c i ∧ 0 < a i - ε * c i := by
  rcases isEmpty_or_nonempty ι with h | h
  · exact ⟨1, one_pos, fun i => isEmptyElim i⟩
  · obtain ⟨i₀, hi₀⟩ := Finite.exists_min fun i => a i / (1 + |c i|)
    have hpos : ∀ i, 0 < 1 + |c i| := fun i => by positivity
    have hε : 0 < a i₀ / (1 + |c i₀|) := div_pos (ha i₀) (hpos i₀)
    refine ⟨a i₀ / (1 + |c i₀|), hε, fun i => ?_⟩
    have h1 : a i₀ / (1 + |c i₀|) * (1 + |c i|) ≤ a i := by
      have := hi₀ i
      rwa [le_div_iff₀ (hpos i)] at this
    generalize a i₀ / (1 + |c i₀|) = ε at hε h1
    have h2 : ε * c i ≤ ε * |c i| := mul_le_mul_of_nonneg_left (le_abs_self _) hε.le
    have h3 : ε * -|c i| ≤ ε * c i := mul_le_mul_of_nonneg_left (neg_abs_le _) hε.le
    constructor <;> linarith

/-- A realising functional can be perturbed in any direction, both ways. -/
theorem Realises.exists_perturb [Finite ι] {f : Dual K V} {x : ι → V} {σ : ι → Bool}
    (hf : Realises f x σ) (g : Dual K V) :
    ∃ ε : K, 0 < ε ∧ Realises (f + ε • g) x σ ∧ Realises (f - ε • g) x σ := by
  obtain ⟨ε, hε, H⟩ := exists_pos_forall_perturb (fun i => sgn (σ i) * f (x i))
    (fun i => sgn (σ i) * g (x i)) hf
  refine ⟨ε, hε, fun i => ?_, fun i => ?_⟩
  · have := (H i).1
    simp only [LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
    linarith
  · have := (H i).2
    simp only [LinearMap.sub_apply, LinearMap.smul_apply, smul_eq_mul]
    linarith

omit [IsStrictOrderedRing K] in
theorem realises_cons {P : ℕ} (f : Dual K V) (x₀ : V) (x : Fin P → V) (b : Bool)
    (τ : Fin P → Bool) :
    Realises f (Fin.cons x₀ x : Fin (P + 1) → V) (Fin.cons b τ : Fin (P + 1) → Bool) ↔
      0 < sgn b * f x₀ ∧ Realises f x τ := by
  simp [Realises, Fin.forall_fin_succ]

/-- A dichotomy of `x` extends to the new point `x₀` with at least one of the two labels. -/
theorem cons_true_union_cons_false {P : ℕ} {x₀ : V} (hx₀ : x₀ ≠ 0) (x : Fin P → V) :
    {τ : Fin P → Bool | (Fin.cons true τ : Fin (P + 1) → Bool)
          ∈ dichotomies K (Fin.cons x₀ x : Fin (P + 1) → V)}
      ∪ {τ : Fin P → Bool | (Fin.cons false τ : Fin (P + 1) → Bool)
          ∈ dichotomies K (Fin.cons x₀ x : Fin (P + 1) → V)}
      = dichotomies K x := by
  ext τ
  simp only [dichotomies, mem_union, mem_ofPred_eq, realises_cons]
  constructor
  · rintro (⟨f, -, hf⟩ | ⟨f, -, hf⟩) <;> exact ⟨f, hf⟩
  · rintro ⟨f, hf⟩
    rcases lt_trichotomy (f x₀) 0 with h | h | h
    · exact Or.inr ⟨f, by simpa using h, hf⟩
    · obtain ⟨g, hg⟩ := Module.Projective.exists_dual_eq_one K hx₀
      obtain ⟨ε, hε, h1, -⟩ := hf.exists_perturb g
      exact Or.inl ⟨f + ε • g, by simpa [h, hg] using hε, h1⟩
    · exact Or.inl ⟨f, by simpa using h, hf⟩

/-- A dichotomy of `x` extends to the new point `x₀` with both labels exactly if it is realised
by a functional vanishing at `x₀`, that is, if it is a dichotomy of the images of `x` in the
quotient by the line through `x₀`. -/
theorem cons_true_inter_cons_false {P : ℕ} {x₀ : V} (hx₀ : x₀ ≠ 0) (x : Fin P → V) :
    {τ : Fin P → Bool | (Fin.cons true τ : Fin (P + 1) → Bool)
          ∈ dichotomies K (Fin.cons x₀ x : Fin (P + 1) → V)}
      ∩ {τ : Fin P → Bool | (Fin.cons false τ : Fin (P + 1) → Bool)
          ∈ dichotomies K (Fin.cons x₀ x : Fin (P + 1) → V)}
      = dichotomies K ((K ∙ x₀).mkQ ∘ x) := by
  ext τ
  simp only [dichotomies, mem_inter_iff, mem_ofPred_eq, realises_cons]
  constructor
  · rintro ⟨⟨f₁, h₁, hf₁⟩, ⟨f₂, h₂, hf₂⟩⟩
    have a₁ : 0 < f₁ x₀ := by simpa using h₁
    have a₂ : f₂ x₀ < 0 := by simpa using h₂
    -- a positive combination of the two functionals vanishes at `x₀`
    have hker : K ∙ x₀ ≤ LinearMap.ker ((-f₂ x₀) • f₁ + f₁ x₀ • f₂) := by
      rw [Submodule.span_singleton_le_iff_mem, LinearMap.mem_ker]
      simp only [LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
      ring
    refine ⟨(K ∙ x₀).liftQ _ hker, fun i => ?_⟩
    have e : sgn (τ i) * ((-f₂ x₀) • f₁ + f₁ x₀ • f₂) (x i)
        = (-f₂ x₀) * (sgn (τ i) * f₁ (x i)) + f₁ x₀ * (sgn (τ i) * f₂ (x i)) := by
      simp only [LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
      ring
    simp only [Function.comp_apply, Submodule.mkQ_apply, Submodule.liftQ_apply]
    rw [e]
    exact add_pos (mul_pos (neg_pos.mpr a₂) (hf₁ i)) (mul_pos a₁ (hf₂ i))
  · rintro ⟨g, hg⟩
    obtain ⟨h, hh⟩ := Module.Projective.exists_dual_eq_one K hx₀
    have hf : Realises (g ∘ₗ (K ∙ x₀).mkQ) x τ := fun i => hg i
    have hf0 : (g ∘ₗ (K ∙ x₀).mkQ) x₀ = 0 := by
      simp [(Submodule.Quotient.mk_eq_zero _).2 (Submodule.mem_span_singleton_self x₀)]
    obtain ⟨ε, hε, h1, h2⟩ := hf.exists_perturb h
    exact ⟨⟨_, by simpa [hf0, hh] using hε, h1⟩, ⟨_, by simpa [hf0, hh] using hε, h2⟩⟩

/-- A set of labellings of `n + 1` points is counted by the label of the first point. -/
theorem ncard_eq_add_cons {n : ℕ} (S : Set (Fin (n + 1) → Bool)) :
    S.ncard = {τ : Fin n → Bool | (Fin.cons true τ : Fin (n + 1) → Bool) ∈ S}.ncard
      + {τ : Fin n → Bool | (Fin.cons false τ : Fin (n + 1) → Bool) ∈ S}.ncard := by
  have hS : S = (Fin.cons (α := fun _ => Bool) true
        '' {τ : Fin n → Bool | (Fin.cons true τ : Fin (n + 1) → Bool) ∈ S})
      ∪ (Fin.cons (α := fun _ => Bool) false
        '' {τ : Fin n → Bool | (Fin.cons false τ : Fin (n + 1) → Bool) ∈ S}) := by
    ext σ
    constructor
    · intro hσ
      obtain ⟨b, τ, rfl⟩ : ∃ b τ, σ = Fin.cons (α := fun _ => Bool) b τ :=
        ⟨σ 0, Fin.tail σ, (Fin.cons_self_tail σ).symm⟩
      cases b
      · exact Or.inr ⟨τ, hσ, rfl⟩
      · exact Or.inl ⟨τ, hσ, rfl⟩
    · rintro (⟨τ, hτ, rfl⟩ | ⟨τ, hτ, rfl⟩) <;> exact hτ
  have hdisj : Disjoint (Fin.cons (α := fun _ => Bool) true
        '' {τ : Fin n → Bool | (Fin.cons true τ : Fin (n + 1) → Bool) ∈ S})
      (Fin.cons (α := fun _ => Bool) false
        '' {τ : Fin n → Bool | (Fin.cons false τ : Fin (n + 1) → Bool) ∈ S}) := by
    rw [Set.disjoint_left]
    rintro _ ⟨τ, -, rfl⟩ ⟨τ', -, h⟩
    simpa using congrFun h 0
  conv_lhs => rw [hS]
  rw [Set.ncard_union_eq hdisj, Set.ncard_image_of_injective _ (Fin.cons_right_injective _),
    Set.ncard_image_of_injective _ (Fin.cons_right_injective _)]

/-- **The recursion.** Adding a non-zero point `x₀` to the points `x` adds to the dichotomies of
`x` those of the images of `x` in the quotient by the line through `x₀`. -/
theorem ncard_dichotomies_cons {P : ℕ} {x₀ : V} (hx₀ : x₀ ≠ 0) (x : Fin P → V) :
    (dichotomies K (Fin.cons x₀ x : Fin (P + 1) → V)).ncard
      = (dichotomies K x).ncard + (dichotomies K ((K ∙ x₀).mkQ ∘ x)).ncard := by
  rw [ncard_eq_add_cons, ← cons_true_union_cons_false hx₀ x, ← cons_true_inter_cons_false hx₀ x,
    Set.ncard_union_add_ncard_inter]

/-! ### The theorem -/

/-- Cover's theorem for points indexed by `Fin P`. -/
theorem ncard_dichotomies_fin (P : ℕ) :
    ∀ (V : Type u) [AddCommGroup V] [Module K V] [FiniteDimensional K V] (x : Fin P → V),
      GeneralPosition K x → (dichotomies K x).ncard = coverCount P (finrank K V) := by
  induction P with
  | zero =>
    intro V _ _ _ x _
    have h : dichotomies K x = Set.univ :=
      Set.eq_univ_of_forall fun σ => ⟨0, fun i => i.elim0⟩
    rw [h, Set.ncard_univ, coverCount_zero]
    simp
  | succ P ih =>
    intro V _ _ _ x hx
    obtain ⟨x₀, x', rfl⟩ : ∃ x₀ x', x = (Fin.cons x₀ x' : Fin (P + 1) → V) :=
      ⟨x 0, Fin.tail x, (Fin.cons_self_tail x).symm⟩
    rcases Nat.eq_zero_or_pos (finrank K V) with hd | hd
    · -- in the trivial space every functional vanishes, so nothing is realised
      have hsub : Subsingleton V := Module.finrank_zero_iff.mp hd
      have h : dichotomies K (Fin.cons x₀ x' : Fin (P + 1) → V) = ∅ := by
        refine Set.eq_empty_of_forall_notMem ?_
        rintro σ ⟨f, hf⟩
        have h0 := hf 0
        rw [Subsingleton.elim ((Fin.cons x₀ x' : Fin (P + 1) → V) 0) 0, map_zero, mul_zero] at h0
        exact lt_irrefl _ h0
      rw [h, Set.ncard_empty, hd, coverCount_succ_zero]
    · have hx₀ : x₀ ≠ 0 := by simpa using hx.ne_zero hd 0
      have hfin : finrank K (V ⧸ (K ∙ x₀)) + 1 = finrank K V := by
        rw [← (K ∙ x₀).finrank_quotient_add_finrank, finrank_span_singleton hx₀]
      rw [ncard_dichotomies_cons hx₀, ih V x' hx.tail, ih (V ⧸ (K ∙ x₀)) _ (hx.mkQ hx₀), ← hfin,
        coverCount_succ_succ]

variable [Fintype ι] [FiniteDimensional K V]

/-- **Cover's function-counting theorem.** A threshold unit without bias realises exactly
`C(P, d)` of the `2 ^ P` dichotomies of `P` points in general position in dimension `d`,
whatever the points. -/
theorem ncard_dichotomies {x : ι → V} (hx : GeneralPosition K x) :
    (dichotomies K x).ncard = coverCount (Fintype.card ι) (finrank K V) := by
  have hgp : GeneralPosition K (x ∘ (Fintype.equivFin ι).symm) := fun k g hg hk =>
    hx k ((Fintype.equivFin ι).symm ∘ g) ((Fintype.equivFin ι).symm.injective.comp hg) hk
  have himage : dichotomies K (x ∘ (Fintype.equivFin ι).symm)
      = (fun σ : ι → Bool => σ ∘ (Fintype.equivFin ι).symm) '' dichotomies K x := by
    ext τ
    constructor
    · rintro ⟨f, hf⟩
      refine ⟨τ ∘ Fintype.equivFin ι, ⟨f, fun i => ?_⟩, by ext j; simp⟩
      simpa using hf (Fintype.equivFin ι i)
    · rintro ⟨σ, ⟨f, hf⟩, rfl⟩
      exact ⟨f, fun j => hf ((Fintype.equivFin ι).symm j)⟩
  rw [← ncard_dichotomies_fin _ V _ hgp, himage]
  refine (Set.ncard_image_of_injective _ fun σ σ' h => ?_).symm
  funext i
  simpa using congrFun h (Fintype.equivFin ι i)

/-- The closed form: `P + 1` points in general position in dimension `d` have
`2 * ∑ k < d, P.choose k` dichotomies. -/
theorem ncard_dichotomies_eq_sum {x : ι → V} (hx : GeneralPosition K x) {P : ℕ}
    (hP : Fintype.card ι = P + 1) :
    (dichotomies K x).ncard = 2 * ∑ k ∈ Finset.range (finrank K V), P.choose k := by
  rw [ncard_dichotomies hx, hP, coverCount_succ]

/-- With at most as many points as dimensions, every dichotomy is realised. -/
theorem dichotomies_eq_univ {x : ι → V} (hx : GeneralPosition K x)
    (h : Fintype.card ι ≤ finrank K V) : dichotomies K x = Set.univ := by
  rw [Set.eq_univ_iff_ncard, ncard_dichotomies hx, coverCount_eq_two_pow h]
  rw [Nat.card_fun, Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Fintype.card_bool]

/-- With more points than dimensions, some dichotomy is not realised. -/
theorem ncard_dichotomies_lt {x : ι → V} (hx : GeneralPosition K x)
    (h : finrank K V < Fintype.card ι) : (dichotomies K x).ncard < 2 ^ Fintype.card ι := by
  rw [ncard_dichotomies hx]
  exact coverCount_lt_two_pow h

/-- **Capacity.** With twice as many points as dimensions, exactly half of the dichotomies are
realised. -/
theorem two_mul_ncard_dichotomies {x : ι → V} (hx : GeneralPosition K x)
    (h : Fintype.card ι = 2 * finrank K V) (hd : finrank K V ≠ 0) :
    2 * (dichotomies K x).ncard = 2 ^ Fintype.card ι := by
  rw [ncard_dichotomies hx, h, two_mul_coverCount_two_mul hd]

end BitsPerWeight
