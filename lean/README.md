# Lean 4 formalisation of Proposition 1

A machine-checked proof of the rate–capacity proposition of the note (`paper/capacity_note.pdf`,
Proposition 1), conditional on the Gardner volume formula, which is taken as a hypothesis.

Lean 4.37.0 with Mathlib v4.37.0. No `sorry`; the main theorems depend only on the three standard
axioms of Lean (`propext`, `Classical.choice`, `Quot.sound`).

## What is proved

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

## What is assumed

The exponential rate `v` of the volume `V` of the solution set under the pattern laws `μ N`, as
two hypotheses:

- `VolumeAtMost μ y κ v`: for every ε > 0, P[V > 2^(−(v−ε)N)] → 0 (used in part (i));
- `VolumeAtLeast μ y κ v`: for every ε > 0, P[V < 2^(−(v+ε)N)] → 0 (used in part (ii)).

For αN Gaussian patterns, zero threshold and α < 2, both hold with v = v(α) = −g(α)/ln 2 by
Theorem 8.4.1 of Talagrand, *Mean Field Models for Spin Glasses*, Volume II (Shcherbina and
Tirozzi). For patterns with independent ±1 components they hold by Theorem 3 of Shcherbina and
Tirozzi, *Rigorous solution of the Gardner problem* (2003). Neither theorem is formalised. For sparse labels with a threshold the corresponding statement is
a replica result, so there the Lean theorems say exactly what would follow from it.

## What is not done

- The Gardner volume formula itself, the function g, and the properties of v and of its inverse
  α\*(R). The theorems are stated for a rate R and a volume rate v, not for α\*(R).
- The uniform distribution on the sphere is defined as the law of the direction of a standard
  Gaussian vector. It is proved to be a probability measure carried by the unit sphere and
  invariant under rotations, but not to coincide with Mathlib's surface measure `toSphere`.
- For sparse labels the threshold is fixed; the union over thresholds is not formalised.
- The counting bound α ≤ R and Cover's theorem.

## How the proof differs from the note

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
