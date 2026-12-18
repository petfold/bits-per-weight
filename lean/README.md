# Lean 4 formalisation: Proposition 1 and Cover's theorem

Two machine-checked results behind the note (`paper/capacity_note.pdf`):

1. the rate–capacity proposition (Proposition 1), conditional on the Gardner volume formula,
   which is taken as a hypothesis;
2. Cover's function-counting theorem and the capacity of two patterns per weight, without and
   with a bias, proved outright, with no hypothesis.

Lean 4.37.0 with Mathlib v4.37.0. No `sorry`; the main theorems depend only on the three standard
axioms of Lean (`propext`, `Classical.choice`, `Quot.sound`).

## Cover's theorem

| Statement | Lean | File |
|---|---|---|
| P points in general position in dimension d have exactly C(P, d) dichotomies realised by a threshold unit without bias | `ncard_dichotomies` | `BitsPerWeight/Cover.lean` |
| C(P+1, d) = 2 Σ_{k<d} binom(P, k) | `coverCount_succ`, `ncard_dichotomies_eq_sum` | `BitsPerWeight/Cover.lean` |
| P ≤ d: all 2^P dichotomies are realised; P > d: not all | `dichotomies_eq_univ`, `ncard_dichotomies_lt` | `BitsPerWeight/Cover.lean` |
| P = 2d: exactly half of the dichotomies are realised | `two_mul_ncard_dichotomies` | `BitsPerWeight/Cover.lean` |
| Gaussian patterns are almost surely in general position (so such points exist) | `ae_generalPosition`, `exists_generalPosition` | `BitsPerWeight/CoverGaussian.lean` |
| a unit with N weights stores given labels ±1 of P Gaussian patterns with probability C(P, N) / 2^P | `gaussianPatterns_exists_stores` | `BitsPerWeight/CoverGaussian.lean` |
| that probability is 1 for P ≤ N and 1/2 for P = 2N | `gaussianPatterns_exists_stores_eq_one`, `…_eq_half` | `BitsPerWeight/CoverGaussian.lean` |
| C(P, N) / 2^P ≥ 1 − 4/(ε²N) if P ≤ (2−ε)N, and ≤ (2+ε)²/(ε²N) if P ≥ (2+ε)N | `one_sub_le_coverCount_div`, `coverCount_div_le` | `BitsPerWeight/CoverCapacity.lean` |
| capacity 2N: the probability of storing the labels tends to 1 if P ≤ (2−ε)N and to 0 if P ≥ (2+ε)N | `tendsto_gaussianPatterns_exists_stores_one`, `…_zero`, and `…_euclidean` | `BitsPerWeight/CoverCapacity.lean` |

Setting: the points `x i` lie in a vector space of finite dimension d over an ordered field
(the real numbers in the probabilistic statements). They are *in general position*
(`GeneralPosition`) if every subfamily of at most d of them is linearly independent, which is
Cover's definition. A labelling `σ : ι → Bool` is *realised* by a linear functional `f` if
`f (x i) > 0` where `σ i` is true and `f (x i) < 0` where it is false; `dichotomies K x` is the
set of realised labellings. Cover's number `coverCount P d` is defined by the recursion
C(P+1, d+1) = C(P, d+1) + C(P, d), with C(0, d) = 1 and C(P+1, 0) = 0.

The proof is Cover's induction on the number of points: a dichotomy of the old points extends to
a new point x₀ in two ways exactly if it is realised by a functional vanishing at x₀, that is, if
it is a dichotomy of the images of the old points in the quotient by the line through x₀, which
has one dimension less and in which the images are again in general position. The probabilistic
form follows because Gaussian patterns are almost surely in general position and their law is
invariant under flipping the sign of a pattern, so that all labellings are equally likely to be
realised. The limits are Chebyshev's inequality for the fair binomial distribution.

### A unit with a bias

A bias is a weight on one more input that is constant and equal to one. `BitsPerWeight/CoverBias.lean`
says exactly this and draws the consequences:

| Statement | Lean |
|---|---|
| the dichotomies realised by sign(f(x) + b) are those of the points (x, 1) realised without a bias | `biasDichotomies_eq` |
| P points in dimension d whose extensions (x, 1) are in general position have C(P, d+1) dichotomies | `ncard_biasDichotomies` |
| all dichotomies are realised for P ≤ d+1, exactly half for P = 2(d+1) | `biasDichotomies_eq_univ`, `two_mul_ncard_biasDichotomies` |
| Gaussian patterns with the constant input are almost surely in general position | `ae_generalPosition_withBias` |
| the probabilities that the 2^P labellings of P Gaussian patterns can be stored add up to C(P, N+1) | `sum_gaussianPatterns_mem_biasDichotomies` |
| capacity 2N again: the average of these probabilities tends to 1 if P ≤ (2−ε)N and to 0 if P ≥ (2+ε)N | `tendsto_avg_gaussianPatterns_mem_biasDichotomies_one`, `…_zero` |

One difference from the unit without a bias: the labellings are no longer equally likely to be
realised (the labelling "all true" always is, by the bias alone), so the statement about a single
labelling becomes a statement about their sum, that is, about a labelling drawn uniformly at
random. General position of the extended points is Cover's condition for separation with a
bias: no d+2 or fewer of the points are affinely dependent.

## Proposition 1: what is proved

| Note | Lean | File |
|---|---|---|
| Proposition 1 (i): a code of rate R < v(α) fails | `tendsto_measure_code_stores_zero` | `BitsPerWeight/Asymptotic.lean` |
| Proposition 1 (ii): a random code of rate R > v(α) succeeds | `tendsto_measure_randomCode_not_stores_zero` | `BitsPerWeight/Asymptotic.lean` |
| the same two for N real weights and P(N) patterns | `…_euclidean` | `BitsPerWeight/Asymptotic.lean` |
| the bound behind (i) at finite N: P[some code word stores] ≤ P[V > t] + \|C\|·t | `measure_exists_mem_code_stores_le` | `BitsPerWeight/Perceptron.lean` |
| the bound behind (ii) at finite N: P[no code word stores] ≤ P[V < t] + exp(−Mt) | `measure_forall_randomCode_not_stores_le` | `BitsPerWeight/Perceptron.lean` |
| the two bounds without reference to perceptrons | `measure_exists_mem_code_le`, `measure_forall_notMem_randomCode_le` | `BitsPerWeight/Core.lean` |
| V is the fraction of the sphere occupied by solutions | `solVolume_stores_eq_uniformDirection` | `BitsPerWeight/UniformDirection.lean` |

Setting: patterns `x i` in a finite-dimensional real inner product space; a weight vector `w`
stores the labels if `κ i * ‖w‖ < y i * ⟪w, x i⟫` for every `i`. In part (i) the patterns are
independent standard Gaussian vectors (the proof uses rotation invariance). Part (ii) is proved
for an arbitrary law `μ` of the patterns, so it also covers patterns with independent ±1
components. With `κ = 0` this is the unit of the note; a constant `κ > 0` is a margin, and
`κ i = y i * τ` is a unit with threshold `τ`, as in the section on sparse labels. The labels are
arbitrary and fixed, which covers random labels drawn independently of the patterns.

## Proposition 1: what is assumed

The exponential rate `v` of the volume `V` of the solution set under the pattern laws `μ N`, as
two hypotheses:

- `VolumeAtMost μ y κ v`: for every ε > 0, P[V > 2^(−(v−ε)N)] → 0 (used in part (i));
- `VolumeAtLeast μ y κ v`: for every ε > 0, P[V < 2^(−(v+ε)N)] → 0 (used in part (ii)).

For αN Gaussian patterns, zero threshold and α < 2, both hold with v = v(α) = −g(α)/ln 2 by
Theorem 8.4.1 of Talagrand, *Mean Field Models for Spin Glasses*, Volume II (Shcherbina and
Tirozzi). For patterns with independent ±1 components they hold by Theorem 3 of Shcherbina and
Tirozzi, *Rigorous solution of the Gardner problem* (2003). Neither theorem is formalised. For
sparse labels with a threshold the corresponding statement is a replica result, so there the Lean
theorems say exactly what would follow from it.

## What is not done

- The Gardner volume formula itself, the function g, and the properties of v and of its inverse
  α\*(R). The theorems are stated for a rate R and a volume rate v, not for α\*(R).
- The uniform distribution on the sphere is defined as the law of the direction of a standard
  Gaussian vector. It is proved to be a probability measure carried by the unit sphere and
  invariant under rotations, but not to coincide with Mathlib's surface measure `toSphere`.
- For sparse labels the threshold is fixed; the union over thresholds is not formalised.
- The counting bound α ≤ R.
- Cover's theorem is proved (above), but it is not connected to the volume formula: that
  v(α) → ∞ as α → 2 is not derived from it.

## Proposition 1: how the proof differs from the note

The note averages over a uniformly random rotation. Mathlib has no Haar measure on the
orthogonal group yet, so the Lean proof uses only that each fixed rotation preserves the law of
the patterns and of a random direction: for two non-zero weight vectors a reflection maps one
direction to the other, so both are equally likely to store the labels on the event V ≤ t, and
Tonelli's theorem bounds that probability by t.

## Building

    cd lean
    lake exe cache get    # prebuilt Mathlib, about 5 GB unpacked
    lake build

The code is under the MIT licence (`../LICENSE`).
