"""
Rate-capacity curve of a single threshold unit: bits stored per weight (alpha) against the number
of bits R spent on describing each weight.

Three theoretical curves (N -> infinity, random patterns, random labels, zero errors):

1) Volume bound, valid for ANY fixed set of 2^(R N) weight vectors (any quantiser, vector
   quantiser, pruning pattern, entropy code ...).  The solutions of a typical problem occupy a
   fraction 2^(-N v(alpha)) of all weight directions (Gardner volume), so a fixed set of 2^(R N)
   directions contains a solution only if R >= v(alpha):
       alpha <= alpha_vol(R),   v(alpha_vol) = R,
       v(alpha) = -(1/ln 2) min_q [ 1/2 ln(1-q) + q/(2(1-q)) + alpha G(q) ].
   For R = 1 this is the 0.847 bound for +-1 weights (Krauth & Mezard 1989; proved by
   Altschuler & Tikhomirov 2024).

2) Uniform grids of K levels, R = log2 K (replica-symmetric zero-entropy capacity,
   capacity_vs_precision.py).

3) Sparse ternary weights: a fraction p of the weights is +-1, the rest are 0.  Naming such a
   vector costs R(p) = H2(p) + p bits per weight, which is below one bit for p < 0.23.  Same
   replica formulas with the fraction of non-zero weights held fixed (the conjugate A becomes a
   Lagrange multiplier instead of obeying its own saddle-point equation).

4) Integer weights with a fixed mean square Q ("integer points on a sphere"), i.e. weights rounded
   to a uniform grid whose step is 1/sqrt(Q) times the rms weight, with the weight values
   entropy-coded.  The number of such vectors is 2^(N R(Q)), R(Q) = entropy of the max-entropy
   distribution on the integers with second moment Q.  Small Q gives the sparse ternary weights of
   (3); large Q gives fine uniform quantisation, R ~ 1/2 log2(2 pi e Q).

Run:  python3 rate_capacity.py          prints tables and writes paper/data/*.dat for the figures
"""
import os
import numpy as np
from scipy.optimize import brentq

import capacity_vs_precision as c

LN2 = np.log(2.0)
S3 = np.array([-1.0, 0.0, 1.0])


def H2(p):
    return 0.0 if p <= 0 or p >= 1 else float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def bits_needed(alpha):
    """v(alpha): bits per weight needed to locate a solution at load alpha (continuous weights)."""
    return -c.gardner_g(alpha)[0] / LN2


def volume_bound(R):
    """alpha_vol(R): no set of 2^(R N) weight vectors can store more than this many bits per weight."""
    return brentq(lambda a: bits_needed(a) - R, 1e-6, 2.0 - 1e-9, xtol=1e-12)


# ---- sparse ternary weights, fraction p non-zero
def sparse_rate(p):
    return H2(p) + p


def sparse_state(qh, p):
    grid = c.zgrid(qh, S3)
    f = lambda A: c.site(A, qh, S3, grid)[0] - p
    lo, hi = -5.0, 5.0
    while f(lo) > 0:
        lo -= 10
    while f(hi) < 0:
        hi += 10
    A = brentq(f, lo, hi, xtol=1e-14, rtol=1e-13)
    Q, q, lnz = c.site(A, qh, S3, grid)
    r = q / Q
    alpha = -qh * Q / (2 * c.dG(r))
    s = -(qh / 2) * (Q - q) - A * Q + lnz + alpha * c.G(r)
    return dict(qh=qh, A=A, Q=Q, q=q, r=r, alpha=alpha, s=s)


def sparse_capacity(p):
    """load at which the entropy of sparse ternary solutions vanishes."""
    f = lambda lq: sparse_state(np.exp(lq), p)["s"]
    lq = np.log(1e-3)
    v = f(lq)
    assert v > 0, v
    while True:
        lq2 = lq + np.log(1.5)
        if f(lq2) <= 0:
            break
        lq = lq2
        if lq > np.log(1e9):
            raise RuntimeError("no zero of the entropy found")
    return sparse_state(np.exp(brentq(f, lq, lq2, xtol=1e-11)), p)


# ---- integer weights with fixed mean square Q
def _int_levels(Q, extra=2):
    L = max(3, int(np.ceil(7 * np.sqrt(Q))) + extra)
    return np.arange(-L, L + 1).astype(float)


def integer_state(qh, Q, S=None):
    S = _int_levels(Q) if S is None else S
    grid = c.zgrid(qh, S)
    f = lambda A: c.site(A, qh, S, grid)[0] - Q
    lo, hi = -1.0, 1.0
    while f(lo) > 0:
        lo *= 2
    while f(hi) < 0:
        hi *= 2
    A = brentq(f, lo, hi, xtol=1e-15, rtol=1e-13)
    Qv, q, lnz = c.site(A, qh, S, grid)
    r = q / Qv
    alpha = -qh * Qv / (2 * c.dG(r))
    s = -(qh / 2) * (Qv - q) - A * Qv + lnz + alpha * c.G(r)
    return dict(qh=qh, A=A, Q=Qv, q=q, r=r, alpha=alpha, s=s)


def integer_rate(Q, S=None):
    """bits per weight needed to name an integer vector with mean square Q."""
    return integer_state(1e-9, Q, S)["s"] / LN2


def integer_capacity(Q, S=None):
    S = _int_levels(Q) if S is None else S
    f = lambda lq: integer_state(np.exp(lq), Q, S)["s"]
    lq = np.log(1e-4)
    assert f(lq) > 0
    while True:
        lq2 = lq + np.log(1.5)
        if f(lq2) <= 0:
            break
        lq = lq2
    st = integer_state(np.exp(brentq(f, lq, lq2, xtol=1e-11)), Q, S)
    st["R"] = integer_rate(Q, S)
    return st


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "paper", "data")
    os.makedirs(out, exist_ok=True)

    print("1) volume bound: bits needed v(alpha), and the best any R-bit code can do")
    print("   check at small load, v(alpha)/alpha -> 1:", ", ".join(
        f"v({a})/{a} = {bits_needed(a) / a:.4f}" for a in (0.01, 0.05, 0.2)))
    with open(os.path.join(out, "volume_bound.dat"), "w") as f:
        f.write("alpha bits eff\n")
        for a in np.concatenate([np.linspace(0.02, 1.9, 95), [1.92, 1.94, 1.96, 1.97, 1.98, 1.985, 1.99, 1.993,
                                                               1.995, 1.997, 1.998, 1.999]]):
            b = bits_needed(a)
            f.write(f"{a:.5f} {b:.5f} {a / b:.5f}\n")
    print("   R (bits)   alpha_vol(R)   per bit    gap to 2    gap * 2^R    R - R^2/(pi^2 ln 2)")
    for R in [0.1, 0.25, 0.5, 1, np.log2(3), 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]:
        a = volume_bound(R)
        print(f"   {R:6.3f}     {a:8.4f}      {a / R:6.4f}    {2 - a:.6f}    {(2 - a) * 2 ** R:7.4f}"
              f"      {R - R * R / (np.pi ** 2 * LN2):7.4f}")
    gam = 0.5772156649015329
    print(f"   large-R limit of gap * 2^R: (4 sqrt(pi) / e) exp(-gamma/2) = "
          f"{4 * np.sqrt(np.pi) / np.e * np.exp(-gam / 2):.4f}")

    print("\n2) uniform grids of K levels")
    print("   K     R       alpha_c   per bit   fraction of the volume bound")
    with open(os.path.join(out, "uniform.dat"), "w") as f:
        f.write("K bits alpha eff bound loss Q coded losscoding lossrange\n")
        for K in [2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128, 256]:
            S = c.uniform(K)
            S = S / np.sqrt(np.mean(S ** 2))             # the normalisation used inside c.capacity
            st = c.capacity(S)
            R = np.log2(K)
            vb = volume_bound(R)
            loss = R - bits_needed(st["alpha"])          # bits per weight wasted relative to the bound
            # The solutions at capacity have squared norm Q N.  The K-level vectors of that norm number
            # 2^(N coded): `coded` is the rate after ideal entropy coding of the levels.  So the loss
            # splits into  R - coded  (levels not used equally often)  and  coded - v(alpha_c)  (the rest:
            # bounded range for large K, coarseness for small K).
            coded = integer_rate(st["Q"], S)
            f.write(f"{K} {R:.5f} {st['alpha']:.5f} {st['alpha'] / R:.5f} {vb:.5f} {loss:.5f} "
                    f"{st['Q']:.5f} {coded:.5f} {R - coded:.5f} {coded - bits_needed(st['alpha']):.5f}\n")
            print(f"   {K:3d}  {R:6.3f}   {st['alpha']:7.4f}   {st['alpha'] / R:6.4f}    {st['alpha'] / vb:6.4f}"
                  f"    rate loss {loss:6.4f} bits = {R - coded:6.4f} (unequal use of levels)"
                  f" + {coded - bits_needed(st['alpha']):6.4f} (rest)", flush=True)

    print("\n2b) is the rest due to the bounded range?  K levels, squared norm held at Q N")
    print("    (Q in units of the mean square level; Q* is the norm the unconstrained code chooses)")
    for K in (16, 64):
        S = c.uniform(K)
        S = S / np.sqrt(np.mean(S ** 2))
        Qstar = c.capacity(S)["Q"]
        print(f"   K = {K}, Q* = {Qstar:.4f}")
        print("      Q       coded rate  alpha_c   rest (bits)   fraction of weights on the two outermost levels")
        for Q in (0.1, 0.2, 0.3, 0.45, Qstar, 0.8):
            st = integer_capacity(Q, S)
            w = np.exp(integer_state(1e-9, Q, S)["A"] * S ** 2)
            w /= w.sum()
            print(f"      {Q:6.4f}   {st['R']:7.4f}    {st['alpha']:7.4f}   {st['R'] - bits_needed(st['alpha']):9.5f}     {w[0] + w[-1]:.1e}",
                  flush=True)

    print("\n3) sparse ternary weights, fraction p non-zero")
    print("   p        R        alpha_c   per bit   fraction of the volume bound")
    st0 = sparse_state(1e-8, 0.3)
    print(f"   (check: entropy at zero load for p = 0.3 is {st0['s'] / LN2:.6f} bits; R(0.3) = {sparse_rate(0.3):.6f})")
    with open(os.path.join(out, "sparse.dat"), "w") as f:
        f.write("p bits alpha eff bound\n")
        for p in [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                  0.55, 0.6, 0.63, 2 / 3]:
            st = sparse_capacity(p)
            R = sparse_rate(p)
            vb = volume_bound(R)
            f.write(f"{p:.5f} {R:.5f} {st['alpha']:.5f} {st['alpha'] / R:.5f} {vb:.5f}\n")
            print(f"   {p:6.4f}  {R:7.4f}   {st['alpha']:7.4f}   {st['alpha'] / R:6.4f}    {st['alpha'] / vb:6.4f}", flush=True)
    print("\n4) integer weights with mean square Q (entropy-coded uniform grid)")
    print("   Q        R        alpha_c   per bit   fraction of bound   rate loss R - v(alpha_c) in bits")
    with open(os.path.join(out, "integer.dat"), "w") as f:
        f.write("Q bits alpha eff bound loss\n")
        for Q in [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75,
                  1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0, 100.0]:
            st = integer_capacity(Q)
            vb = volume_bound(st["R"])
            loss = st["R"] - bits_needed(st["alpha"])
            f.write(f"{Q:.5f} {st['R']:.5f} {st['alpha']:.5f} {st['alpha'] / st['R']:.5f} {vb:.5f} {loss:.6f}\n")
            print(f"   {Q:7.3f}  {st['R']:7.4f}   {st['alpha']:7.4f}   {st['alpha'] / st['R']:6.4f}    {st['alpha'] / vb:7.5f}"
                  f"             {loss:8.5f}", flush=True)
    # sensitivity of (4) to the truncation of the integer range
    a1 = integer_capacity(0.5)["alpha"]
    a2 = integer_capacity(0.5, _int_levels(0.5, extra=8))["alpha"]
    print(f"   (check: Q = 0.5 with 6 more levels on each side changes alpha_c by {abs(a1 - a2):.1e})")

    # dense +-1 limit and the best non-zero fraction
    ps = np.linspace(0.55, 0.72, 18)
    al = [sparse_capacity(p)["alpha"] for p in ps]
    i = int(np.argmax(al))
    print(f"   largest capacity {al[i]:.4f} at p = {ps[i]:.2f} (free ternary: {c.capacity(c.uniform(3))['alpha']:.4f});"
          f" p -> 1 gives {sparse_capacity(1 - 1e-9)['alpha']:.4f} (+-1 weights)")


if __name__ == "__main__":
    main()
