"""
Exact storage capacity of tiny networks with K-level weights, by trying every weight setting.

No training is involved, so the answer does not depend on any learning rule: a set of P random
patterns (i.i.d. Gaussian inputs) with random +-1 labels counts as stored if at least one of the
K^W weight settings classifies all of them correctly (the network answers +1 if its output is
positive and -1 otherwise).  Patterns are added one at a time; P* is
the number stored before the first pattern that cannot be added.  The capacity is the P at which
half of the random pattern sequences can still be stored (the median of P*, interpolated).

Every weight is on one of K equally spaced levels in [-1, 1] (K = 2: +-1; K = 3: -1, 0, +1; ...).
There are no biases.  Architectures:
    [N, 1]             single threshold unit
    [d, H, 1]          one hidden layer of ReLU units, fully connected, trainable output weights
    [d, H1, H2, 1]     two hidden layers of ReLU units
    ("tree", H, n)     committee machine: H sign units, each with its own n inputs, majority vote
    ("parity", H, n)   parity machine: the same, but the output is the product of the hidden signs

All K^W outputs for one pattern are built as an outer sum (or product) of small tables, one per
group of weights, so 16.7 million settings take a fraction of a second per pattern.

Usage:  python3 exact_capacity.py [sequences per network = 200] [processes = 3]
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np


def levels_of(K):
    return np.linspace(-1.0, 1.0, K)


def n_weights(arch):
    if isinstance(arch[0], str):
        return arch[1] * arch[2]
    return sum(a * b for a, b in zip(arch[:-1], arch[1:]))


def n_inputs(arch):
    return arch[1] * arch[2] if isinstance(arch[0], str) else arch[0]


def _all_sums(x, lev):
    """sum_i w_i x_i for every setting of the weights w (C order, last weight fastest)."""
    s = np.zeros(1)
    for xi in x:
        s = np.add.outer(s, lev * xi).ravel()
    return s


def tables(arch, lev, x):
    """Tables that combine into the network output for every weight setting.

    Returns (shared, tabs, op).  With shared = 1 the tables are 1-D and
        output[i1, i2, ...] = tabs[0][i1] (op) tabs[1][i2] (op) ...      op = "sum" or "prod".
    With shared = n0 > 1 the tables are 2-D (n0, n_k) and i0 runs over first-layer settings:
        output[i0, i1, ...] = tabs[0][i0, i1] + tabs[1][i0, i2] + ...
    """
    if isinstance(arch[0], str):                        # tree committee / parity machine
        kind, H, n = arch
        tabs = [np.sign(_all_sums(x[j * n:(j + 1) * n], lev)) for j in range(H)]
        return 1, tabs, ("sum" if kind == "tree" else "prod")
    if len(arch) == 2:                                  # single unit: two groups of weights
        h = arch[0] // 2
        return 1, [_all_sums(x[:h], lev), _all_sums(x[h:], lev)], "sum"
    if len(arch) == 3:                                  # one hidden layer: one table per hidden unit
        pre = _all_sums(x, lev)                         # every setting of one unit's input weights
        c = np.multiply.outer(np.maximum(pre, 0.0), lev).ravel()      # times its output weight
        return 1, [c] * arch[1], "sum"
    if len(arch) == 4:                                  # two hidden layers
        H1, H2 = arch[1], arch[2]
        pre = np.maximum(_all_sums(x, lev), 0.0)        # one first-layer unit, all its settings
        # activations of the H1 first-layer units for every first-layer setting: (n0, H1)
        h1 = np.stack([g.ravel() for g in np.meshgrid(*([pre] * H1), indexing="ij")], axis=1)
        # one second-layer unit: every setting of its H1 input weights and of its output weight
        Wc = np.stack([g.ravel() for g in np.meshgrid(*([lev] * H1), indexing="ij")], axis=1)
        pre2 = np.maximum(h1 @ Wc.T, 0.0)                                  # (n0, K^H1)
        c = (pre2[:, :, None] * lev[None, None, :]).reshape(len(h1), -1)   # (n0, K^(H1+1))
        return len(h1), [c] * H2, "sum"
    raise ValueError("unsupported architecture")


def _full(shared, tabs, op):
    """outputs for every weight setting (flat, C order)."""
    f = np.add if op == "sum" else np.multiply
    s = tabs[0]
    if shared == 1:
        for t in tabs[1:]:
            s = f.outer(s, t).ravel()
        return s
    for t in tabs[1:]:
        s = (s[:, :, None] + t[:, None, :]).reshape(shared, -1)
    return s.ravel()


def _at(shared, tabs, op, idx):
    """outputs for the weight settings with flat indices idx (same arithmetic order as _full)."""
    rem = idx.copy()
    digits = []
    for t in reversed(tabs):
        digits.append(rem % t.shape[-1])
        rem //= t.shape[-1]
    digits = digits[::-1]
    s = None
    for t, dg in zip(tabs, digits):
        v = t[dg] if shared == 1 else t[rem, dg]
        s = v if s is None else (s + v if op == "sum" else s * v)
    return s


def critical_P(arch, K, seed, Pmax=None, switch=200_000):
    """Add random patterns one at a time; return (P*, numbers of solutions after each pattern).

    The network's answer is +1 if its output is positive and -1 otherwise (so a network whose
    hidden units are all off answers -1).  Everything is float64.
    """
    lev = levels_of(K)
    Pmax = Pmax or 4 * n_weights(arch) + 8
    rng = np.random.default_rng(seed)
    alive = None                 # boolean mask over all settings
    idx = None                   # explicit list of surviving settings, once they are few
    counts = []
    for p in range(Pmax):
        x = rng.standard_normal(n_inputs(arch))
        y = 1.0 if rng.random() < 0.5 else -1.0
        shared, tabs, op = tables(arch, lev, x)
        if idx is None:
            out = _full(shared, tabs, op)
            ok = (out > 0) if y > 0 else (out <= 0)
            del out
            alive = ok if alive is None else (alive & ok)
            n = int(np.count_nonzero(alive))
            if n <= switch:
                idx = np.flatnonzero(alive)
                alive = None
        else:
            idx = idx[(_at(shared, tabs, op, idx) > 0) == (y > 0)]
            n = len(idx)
        counts.append(n)
        if n == 0:
            return p, counts
    return Pmax, counts


def _job(a):
    return critical_P(*a)[0]


def capacity(pool, arch, K, seeds=200):
    """50% point of P(storable) and mean P*, over `seeds` random pattern sequences."""
    ps = np.array(pool.map(_job, [(arch, K, 1000 + s) for s in range(seeds)], chunksize=4))
    # P(storable at P) = fraction of sequences with P* >= P; interpolate where it crosses 1/2
    P = np.arange(0, ps.max() + 2)
    frac = np.array([(ps >= p).mean() for p in P])
    i = int(np.flatnonzero(frac >= 0.5).max())
    p50 = P[i] + (frac[i] - 0.5) / (frac[i] - frac[i + 1])
    W = n_weights(arch)
    return dict(arch=arch, K=K, W=W, bits=W * np.log2(K), p50=float(p50), mean=float(ps.mean()),
                sd=float(ps.std(ddof=1)), sem=float(ps.std(ddof=1) / np.sqrt(seeds)), seeds=seeds,
                hist=np.bincount(ps).tolist())


STANDARD = [
    # single unit, same number of weights, more and more levels
    ([6, 1], 2), ([6, 1], 3), ([6, 1], 4), ([6, 1], 8), ([6, 1], 16),
    ([8, 1], 2), ([8, 1], 3), ([8, 1], 4), ([8, 1], 8),
    ([12, 1], 2), ([12, 1], 3), ([12, 1], 4),
    # single unit, more weights
    ([16, 1], 2), ([20, 1], 2), ([24, 1], 2),
    ([9, 1], 3), ([15, 1], 3),
    ([9, 1], 4),
    # hidden layers, about 24 bits of weights in total
    ([11, 2, 1], 2), ([7, 3, 1], 2), ([5, 4, 1], 2), ([3, 6, 1], 2), ([4, 3, 3, 1], 2),
    ([4, 3, 1], 3), ([2, 5, 1], 3),
    ([5, 2, 1], 4), ([3, 3, 1], 4),
    ([3, 2, 1], 8),
    # committee and parity machines with +-1 weights
    (("tree", 3, 4), 2), (("tree", 3, 6), 2), (("tree", 3, 8), 2),
    (("parity", 2, 6), 2), (("parity", 2, 12), 2), (("parity", 3, 4), 2), (("parity", 3, 8), 2),
]


def main():
    from multiprocessing import Pool
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print(f"exact capacity by exhaustive search, {seeds} random pattern sequences per network")
    print(f"{'network':18s} {'levels':>6s} {'weights':>7s} {'bits':>6s} {'settings':>9s} "
          f"{'capacity':>8s} {'mean P*':>8s} {'+-':>5s} {'/weight':>8s} {'/bit':>6s}")
    with Pool(procs) as pool:
        for arch, K in STANDARD:
            t0 = time.time()
            r = capacity(pool, arch, K, seeds)
            name = str(arch).replace("'", "")
            print(f"{name:18s} {K:6d} {r['W']:7d} {r['bits']:6.1f} {float(K) ** r['W']:9.2g} "
                  f"{r['p50']:8.2f} {r['mean']:8.2f} {r['sem']:5.2f} {r['p50'] / r['W']:8.3f} "
                  f"{r['p50'] / r['bits']:6.3f}   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
