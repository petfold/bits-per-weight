# How many bits can a weight store?

Cover's capacity of a threshold unit (2 bits per weight) against weights of low precision.
State of 18 December 2026. The write-up is `paper/capacity_note.pdf` (LaTeX source
`paper/capacity_note.tex`, bibliography `paper/refs.bib`). Author: Peter Földiák.

## Results in brief

Setting: random Gaussian patterns, random labels, zero errors. "Load" = bits stored per weight.

**Theory, single unit**

- Any fixed set of 2^(RN) weight vectors (any quantiser, pruning pattern or entropy code) stores at
  most α\*(R), the load at which the Gardner volume equals 2^(-RN); random codes attain it.
  α\*(1) = 0.847, α\*(2) = 1.390, α\*(4) = 1.852, α\*(6) = 1.966, α\*(8) = 1.992.
  α\*(R) ≈ R − R²/(π² ln 2) for small R and ≈ 2 − 1.95·2^(−R) for large R.
  The one-bit case is known (Krauth & Mézard 1989; Altschuler & Tikhomirov 2024); the proof carries
  over unchanged. Both halves of the statement are machine-checked in Lean 4 (`lean/`),
  conditional on the Gardner volume formula. The bound needs Gaussian (rotation-invariant)
  patterns; the random-code half holds for any pattern distribution with that volume formula,
  including ±1 patterns.
- K equally spaced levels (replica calculation): 0.833, 1.175, 1.360, 1.660, 1.822, 1.952, 1.987 bits
  per weight for K = 2, 3, 4, 8, 16, 64, 256; that is 0.83, 0.74, 0.68, 0.55, 0.46, 0.33, 0.25 per
  bit of weight. So: no precision reaches 2 bits, 2 bits of precision give about 68% of it, 6 bits
  give 98%; per bit of memory lower precision is always better, and sparse weights best of all.
- Integer weights of fixed norm (uniform grid of unbounded range + entropy coding) are within
  0.016 bits per weight of α\*(R) at every rate. K-level weights lose more, for two reasons: the
  levels are not used equally often, and the range is bounded.
- Exhaustive search over all weight settings of tiny networks (up to 2^25 settings) agrees with the
  orderings, with a finite-size excess of 4–7%.
- Sparse labels (a fraction f of the patterns labelled +1, each label worth H₂(f) bits; replica
  calculation, `sparse_labels.py`). Information stored per weight, in bits:

  | f | real weights (Gardner 1988) | bound at 1 bit | at 2 bits | at 4 bits | ±1 weights | 0/1 weights |
  |---|---|---|---|---|---|---|
  | 0.5 | 2.000 | 0.847 | 1.390 | 1.852 | 0.833 | 0.590 |
  | 0.1 | 1.835 | 0.816 | 1.309 | 1.711 | 0.799 | 0.557 |
  | 0.01 | 1.551 | 0.759 | 1.166 | 1.467 | 0.734 | 0.500 |
  | 0.001 | 1.356 | 0.716 | 1.062 | 1.296 | 0.684 | 0.458 |

  The ceiling falls with sparseness (towards 0.72 bits as f → 0, very slowly), one bit per weight
  can hold 42% of it for dense labels and 53% at f = 0.001, and the stored information per bit of
  memory does not improve. For f ≠ 1/2 the bound is a replica result, not a theorem.

**Training** (1000 epochs; a load counts as reached if at least two of four runs get zero errors)

Each number (the float32 references included) is the best rule at its best step size, *measured
a second time* on fresh random patterns (`train_replicates.py`). The second measurement is quoted because picking the best of
several noisy measurements flatters the result: the repeats came out 1%, 4% and 5% lower on
average for the three networks, and up to 23% lower in single cases.

| bits per weight | 1 | 1.58 | 2 | 3 | 4 | 6 | 8 | 16 | float32, same rule | float32, ordinary |
|---|---|---|---|---|---|---|---|---|---|---|
| single unit, N = 1000 | 0.68 | 0.95 | 1.10 | 1.41 | 1.60 | 1.76 | 1.76 | 1.77 | 1.77 | 1.95 |
| … its capacity (theory) | 0.83 | 1.17 | 1.36 | 1.66 | 1.82 | 1.95 | 1.99 | 2 | 2 | 2 |
| ReLU 100-25-1 | 0.30 | 0.52 | 0.74 | 1.02 | 1.40 | 1.65 | 1.90 | 1.93 | 2.12 | 2.57 |
| ReLU 40-40-40-1 | 0.22 | 0.32 | 0.50 | 0.71 | 0.94 | 1.44 | 1.62 | 1.67 | 1.83 | 2.86 |

Stored bits per bit of weight (the same loads divided by the bits per weight):

| bits per weight | 1 | 1.58 | 2 | 3 | 4 | 6 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|
| single unit, N = 1000 | 0.68 | 0.60 | 0.55 | 0.47 | 0.40 | 0.29 | 0.22 | 0.11 |
| … theory | 0.83 | 0.74 | 0.68 | 0.55 | 0.46 | 0.33 | 0.25 | <0.13 |
| ReLU 100-25-1 | 0.30 | 0.33 | 0.37 | 0.34 | 0.35 | 0.28 | 0.24 | 0.12 |
| ReLU 40-40-40-1 | 0.22 | 0.20 | 0.25 | 0.24 | 0.23 | 0.24 | 0.20 | 0.10 |

- Single unit: training reaches 81–88% of the capacity at every precision from 1 to 4 bits, and
  nothing is gained beyond 6 bits. The ordering of the theory survives training.
- ReLU networks: the load grows roughly in proportion to the number of bits per weight, so the
  stored bits per bit of weight stay nearly constant (0.30–0.37 up to 4 bits with one hidden
  layer, 0.20–0.25 up to 8 bits with two) where the single unit's fall from 0.68 to 0.40.
  Low precision therefore has no advantage per bit of memory in these networks. Six bits reach
  78% and eight bits about 90% of what the same rule reaches with unbounded 32-bit weights, and
  ordinarily trained 32-bit weights store more than 2 bits each (2.6 and 2.9).
- These loads depend on the training rule, its step size, the budget and the network size
  (appendix C of the paper), to within some 10–20%. They are lower bounds on what training can
  reach, not capacities, and the networks are small.

What is new and what is not is set out in the paper (end of the introduction and section 9).

## Files

- `paper/` – the write-up. `make_data.py` turns the raw results into `paper/data/*` (table rows,
  figure data, numbers quoted in the text); nothing in the tables is typed by hand.
- Theory: `rate_capacity.py` (α\*(R), sparse and integer codes), `capacity_vs_precision.py`
  (K-level codes), `sparse_labels.py` (sparse labels: bound, K-level and 0/1 weights, and two
  checks), `multilayer_capacity.py` (committee machines).
- Exhaustive search: `exact_capacity.py`, `exact_sparse.py`, `results/exact_paired.py`.
- Training: `train_capacity.py` (see its docstring; `highK` mode for 64–65536 levels),
  `train_replicates.py` (second measurement of the best entry for every network and precision),
  `train_sensitivity.py` (budget and size), `train_controls.py` (references),
  `verify_solutions.py` (recount of the errors of solved networks).
- `lean/` – Lean 4 formalisation of Proposition 1 (the rate–capacity bound and its converse),
  conditional on the Gardner volume formula, and of Cover's function-counting theorem with the
  capacity of two patterns per weight (without and with a bias), proved outright; see
  `lean/README.md`.
- `results/` – raw output of all runs; `results/logs/` the training logs;
  `results/independent_check/` a second, independently written replica solver.
- `train_capacity_results.json`, `train_capacity_highK.json` – the trained loads at every step
  size; `results/replicates.json` – the second measurements; `results/trained_loads.md` – the
  summary table above.

## Rebuilding

    python3 rate_capacity.py            # theory curves -> paper/data/*.dat
    python3 sparse_labels.py theory     # sparse labels -> paper/data/sparse_labels*, tab_sparse_labels.tex
    python3 paper/make_data.py          # tables and numbers from the raw results
    cd paper && pdflatex capacity_note && bibtex capacity_note && pdflatex capacity_note && pdflatex capacity_note

Python 3 with NumPy and SciPy only. The training experiments take seven to eight hours on four cores
(`train_capacity.py`, then `train_capacity.py highK`, then `train_replicates.py` and the three
smaller scripts).

## Licence

- The paper – text, figures and tables: `paper/capacity_note.tex`, `paper/capacity_note.pdf`,
  `paper/refs.bib` and `paper/data/` – and the raw results – the output files and logs in
  `results/`, `train_capacity_results.json` and `train_capacity_highK.json` – are licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (`paper/LICENSE`, `results/LICENSE`).
- The code – every `.py` file, including those in `paper/` and `results/`, and the Lean files in
  `lean/` – is under the MIT licence (`LICENSE`).

## Notes

- Building the paper needs a TeX distribution with `pgfplots` and `natbib`.
- The references in `refs.bib` were checked against publisher or arXiv pages; the zero-threshold
  capacities stated by Gutfreund & Stein (1990) were compared number by number and agree with ours
  to within one unit of their last digit (`results/gutfreund_stein_sets.txt`).
- Also read in full and compared: Bouten, Komoda & Serneels (1990) (maximum 1.17 at 63% of the
  weights kept; they already used the volume argument for sparse ±1 weights, now credited in the
  paper), Barkai, Hansel & Sompolinsky (1992) (0.92 and 0.95; ours 0.9206 and 0.9470) and Krauth &
  Opper (1989), and Barkai & Kanter (1991) (parity machine, capacity 1 for two or more hidden
  units; their exhaustive search agrees with ours).
- Cover (1965), Mitchison & Durbin (1989) and Gardner (1988) were also read in full; all support
  the way the paper cites them (capacity 2d; "a strict limit of two bits per synapse" for a single
  unit; Gardner's eq. (20) at zero stability is the volume formula used here).
- Gish & Pierce (1968) was read in full: its eq. (23) gives the 0.255-bit excess of the uniform
  quantiser over the rate–distortion bound, and it attributes the gap to how quantiser cells fill
  high-dimensional space, as the paper says.
- Sparse labels: Gardner (1988), eqs. (39)–(44), and Gutfreund & Stein (1990), section 6, were
  re-read for the section on sparse labels; the bibliographic data of Willshaw, Buneman &
  Longuet-Higgins (1969) were checked against Crossref.
- Shcherbina & Tirozzi (2003), Theorem 3, was re-read for the claim that the random-code half of
  the proposition holds for ±1 patterns: it gives the volume formula for ±1 patterns in
  probability, which is all that half needs. The references for Lean 4 and Mathlib were checked
  against Crossref.
- The main proposition rests on the Gardner volume formula for Gaussian patterns, which is
  Theorem 8.4.1 of Talagrand, *Mean Field Models for Spin Glasses*, Volume II (read; the statement
  matches the form used). The papers of Shcherbina & Tirozzi (2002, 2003) treat ±1 patterns.
