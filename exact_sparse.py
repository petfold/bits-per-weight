"""
Exact storage capacity of a tiny threshold unit with SPARSE ternary weights, by exhaustive search.

The unit has N inputs; exactly k of its weights are non-zero, each +1 or -1.  There are
C(N, k) * 2^k such weight vectors, so naming one costs  B = log2(C(N, k)) + k  bits in total,
i.e. B / N bits per weight, which is below one bit when the weights are sparse enough.

As in exact_capacity.py: random patterns (i.i.d. Gaussian inputs, random +-1 labels) are added one
at a time, P* is the number stored before the first failure, and the capacity is the P at which
half of the random sequences can still be stored.  The question is how many labels are stored per
bit of weight description, compared with dense +-1 weights (k = N).

Usage:  python3 exact_sparse.py [sequences per case = 200] [processes = 3]
"""
import os
import sys
import time
from itertools import combinations
from math import comb, log2

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

_CACHE = {}


def _tables(N, k):
    """all supports (C(N,k), k) and all sign patterns (2^k, k)."""
    if (N, k) not in _CACHE:
        sup = np.array(list(combinations(range(N), k)), dtype=np.int32)
        sg = np.array([[1.0 if (j >> i) & 1 else -1.0 for i in range(k)] for j in range(2 ** k)])
        _CACHE[(N, k)] = (sup, sg)
    return _CACHE[(N, k)]


def critical_P(N, k, seed, Pmax=None, chunk=40_000, switch=300_000):
    """number of random patterns stored before the first failure, for one random sequence."""
    sup, sg = _tables(N, k)
    C, S = len(sup), len(sg)
    Pmax = Pmax or int(4 * (log2(comb(N, k)) + k)) + 8
    rng = np.random.default_rng(seed)
    alive = np.ones((C, S), dtype=bool)
    rows = cols = None                       # explicit survivors, once they are few
    for p in range(Pmax):
        x = rng.standard_normal(N)
        pos = rng.random() < 0.5             # label +1 ?
        if rows is None:
            n = 0
            for a in range(0, C, chunk):
                out = x[sup[a:a + chunk]] @ sg.T                     # (chunk, 2^k)
                alive[a:a + chunk] &= (out > 0) if pos else (out <= 0)
                n += int(np.count_nonzero(alive[a:a + chunk]))
            if n <= switch:
                rows, cols = np.nonzero(alive)
                alive = None
        else:
            out = np.einsum("ij,ij->i", x[sup[rows]], sg[cols])
            keep = (out > 0) == pos
            rows, cols = rows[keep], cols[keep]
            n = len(rows)
        if n == 0:
            return p
    return Pmax


def _job(a):
    return critical_P(*a)


def capacity(pool, N, k, seeds=200):
    ps = np.array(pool.map(_job, [(N, k, 1000 + s) for s in range(seeds)], chunksize=2))
    P = np.arange(0, ps.max() + 2)
    frac = np.array([(ps >= p).mean() for p in P])
    i = int(np.flatnonzero(frac >= 0.5).max())
    p50 = P[i] + (frac[i] - 0.5) / (frac[i] - frac[i + 1])
    bits = log2(comb(N, k)) + k
    return dict(N=N, k=k, bits=bits, rate=bits / N, p50=float(p50), mean=float(ps.mean()),
                sem=float(ps.std(ddof=1) / np.sqrt(seeds)), seeds=seeds)


CASES = [(12, 12), (16, 16),                                  # dense +-1 weights (as in exact_capacity.py)
         (16, 8), (20, 8), (20, 6), (24, 6), (28, 6),         # about a quarter to a half non-zero
         (20, 5), (30, 5), (36, 5),
         (16, 4), (24, 4), (40, 4), (60, 4),
         (24, 3), (40, 3), (64, 3), (100, 3), (160, 3)]       # very sparse


def main():
    from multiprocessing import Pool
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print(f"exact capacity of sparse ternary units, {seeds} random pattern sequences per case")
    print(f"{'inputs N':>8s} {'non-zero k':>10s} {'settings':>9s} {'bits B':>7s} {'bits/weight':>11s} "
          f"{'capacity P':>10s} {'mean P*':>8s} {'+-':>5s} {'stored per bit':>14s}")
    with Pool(procs) as pool:
        for N, k in CASES:
            t0 = time.time()
            r = capacity(pool, N, k, seeds)
            print(f"{N:8d} {k:10d} {comb(N, k) * 2.0 ** k:9.2g} {r['bits']:7.2f} {r['rate']:11.3f} "
                  f"{r['p50']:10.2f} {r['mean']:8.2f} {r['sem']:5.2f} {r['p50'] / r['bits']:14.3f}"
                  f"   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
