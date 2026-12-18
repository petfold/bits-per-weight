"""
How many bits can one threshold unit store per weight, as a function of weight precision?

Setting (Cover 1965; Gardner 1988): a unit with N weights, P = alpha*N random input patterns with
random +-1 labels, error-free recall, N -> infinity.  With real-valued weights the capacity is
alpha_c = 2, i.e. 2 bits per weight.  This script asks what is left of that when the weights are
only specified to finite precision.

A) Continuous weights.  Typical fraction of weight space that stores P = alpha*N labels is
   exp(N g(alpha)) (Gardner volume, replica-symmetric, kappa = 0):
       g(alpha) = min_q [ 1/2 ln(1-q) + q/(2(1-q)) + alpha G(q) ]
   -g/ln2 is the number of bits per weight needed merely to locate a solution, whatever the
   codebook (as long as the codebook is fixed before the labels are known).

B) Discrete weights w_i in a finite level set S (Krauth & Mezard 1989; Gutfreund & Stein 1990).
   Replica-symmetric entropy of the solutions that lie on the grid; capacity = alpha at which it
   vanishes:
       s = -(qh/2)(Q-q) - A Q + int Dz ln sum_{w in S} exp(A w^2 + z sqrt(qh) w) + alpha G(q/Q)
       G(r) = int Dt ln H(t sqrt(r/(1-r))),   H(x) = int_x^inf Dz
   saddle point:  Q = int Dz <w^2>,  q = int Dz <w>^2,
                  qh = -2 alpha G'(r)/Q,  A = -(qh/2)(1-r),  r = q/Q

Checks: S = {-1,+1} gives 0.8331 (Krauth & Mezard's 0.83); a continuous flat measure in (B)
reduces analytically to (A) and to alpha_c = 2.

Run:  python3 capacity_vs_precision.py [A|B|C]      (all parts: about one minute)
"""
import sys
import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.optimize import brentq, minimize_scalar

LN2 = np.log(2.0)


# ---- quadrature for int Dt f(t): composite Gauss-Legendre, panels refined geometrically near 0
def _composite_gauss(npts=24):
    x, w = np.polynomial.legendre.leggauss(npts)
    pos = np.concatenate([[0.0], 10.0 ** np.arange(-9, 0), [0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 2.5, 3,
                                                             4, 5, 6, 8, 10, 13, 16, 20, 26, 38]])
    edges = np.concatenate([-pos[:0:-1], pos])
    T, WT = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        t = 0.5 * (b - a) * x + 0.5 * (a + b)
        T.append(t)
        WT.append(0.5 * (b - a) * w * np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi))
    return np.concatenate(T), np.concatenate(WT)


T, WT = _composite_gauss()


def G(r):
    u = np.sqrt(r / (1.0 - r))
    return np.sum(WT * log_ndtr(-T * u))


def dG(r):
    """dG/dr, analytic."""
    u = np.sqrt(r / (1.0 - r))
    du = 1.0 / (2.0 * u * (1.0 - r) ** 2)
    x = T * u
    ratio = np.exp(-0.5 * x * x - 0.5 * np.log(2 * np.pi) - log_ndtr(-x))   # phi(x)/H(x)
    return np.sum(WT * (-ratio) * T) * du


# ---------------------------------------------------------------- A) continuous weights
def gardner_g(alpha):
    """(g, q): log-volume per weight of the version space, and the typical overlap."""
    f = lambda q: 0.5 * np.log(1 - q) + q / (2 * (1 - q)) + alpha * G(q)
    res = minimize_scalar(f, bounds=(1e-12, 1 - 1e-12), method="bounded",
                          options={"xatol": 1e-14})
    return res.fun, res.x


def volume_bound(bits):
    """largest alpha whose version space can be located with `bits` bits per weight."""
    return brentq(lambda a: -gardner_g(a)[0] / LN2 - bits, 1e-3, 1.9999)


# ---------------------------------------------------------------- B) discrete weights
def zgrid(qh, S):
    """uniform grid for the single-site integral, fine enough to resolve level switching."""
    S = np.sort(np.asarray(S, float))
    dmin = np.min(np.diff(S))
    width = 1.0 / (np.sqrt(qh) * dmin)
    h = min(0.02, width / 5.0)
    n = int(np.ceil(20.0 / h)) | 1
    if n > 400001:
        raise RuntimeError("z grid too large")
    z = np.linspace(-10, 10, n)
    w = np.full(n, z[1] - z[0])
    w[0] *= 0.5
    w[-1] *= 0.5
    return z, w * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def site(A, qh, S, grid=None):
    """single-site quantities Q, q and the log partition sum for level set S."""
    S = np.asarray(S, float)
    Zg, Wg = grid if grid is not None else zgrid(qh, S)
    e = A * S[None, :] ** 2 + np.sqrt(qh) * Zg[:, None] * S[None, :]
    lse = logsumexp(e, axis=1)
    p = np.exp(e - lse[:, None])
    m1 = p @ S
    m2 = p @ S ** 2
    return np.sum(Wg * m2), np.sum(Wg * m1 ** 2), np.sum(Wg * lse)


def solve_A(qh, S, grid):
    S = np.asarray(S, float)
    if np.allclose(np.abs(S), np.abs(S[0])):      # |w| fixed (binary): A is irrelevant
        return 0.0

    def F(A):
        Q, q, _ = site(A, qh, S, grid)
        return A + 0.5 * qh * (1 - q / Q)
    hi = -1e-14
    lo = -1e-6
    while F(lo) > 0:
        lo *= 2
        if lo < -1e12:
            raise RuntimeError("no bracket for A")
    return brentq(F, lo, hi, xtol=1e-15, rtol=1e-12)


def state(qh, S):
    grid = zgrid(qh, S)
    A = solve_A(qh, S, grid)
    Q, q, lnz = site(A, qh, S, grid)
    r = q / Q
    alpha = -qh * Q / (2 * dG(r))
    s = -(qh / 2) * (Q - q) - A * Q + lnz + alpha * G(r)
    return dict(qh=qh, A=A, Q=Q, q=q, r=r, alpha=alpha, s=s)


def capacity(S):
    """state at which the replica-symmetric entropy of grid solutions vanishes."""
    S = np.asarray(S, float)
    S = S / np.sqrt(np.mean(S ** 2))     # overall scale is irrelevant; normalise for conditioning
    f = lambda lq: state(np.exp(lq), S)["s"]
    lq = np.log(1e-2)
    v = f(lq)
    assert v > 0, v
    while True:
        lq2 = lq + np.log(1.6)
        v2 = f(lq2)
        if v2 <= 0:
            break
        lq, v = lq2, v2
        if lq > np.log(1e12):
            raise RuntimeError("no zero of entropy found")
    root = brentq(f, lq, lq2, xtol=1e-10)
    return state(np.exp(root), S)


def uniform(K):
    """K equally spaced levels, symmetric about 0 (contains 0 iff K is odd)."""
    return np.arange(K) - (K - 1) / 2.0


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"

    if what in ("all", "A"):
        print("A) continuous weights: bits per weight needed to locate a solution")
        print("   alpha (bits stored)   overlap q   bits needed")
        for a in [0.25, 0.5, 0.833, 1.0, 1.25, 1.5, 1.75, 1.9, 1.95, 1.99]:
            g, q = gardner_g(a)
            print(f"   {a:5.3f}                 {q:8.6f}    {-g / LN2:6.3f}")
        print("   best any fixed codebook of b bits per weight could do:")
        for b in [1, np.log2(3), 2, 3, 4, 5, 6, 8]:
            print(f"   b = {b:4.2f}   alpha <= {volume_bound(b):.3f}")
        print()

    if what in ("all", "B"):
        print("B) discrete weights on a uniform grid: capacity (bits stored per weight)")
        print("   levels  bits    alpha_c   stored/precision   fraction of 2")
        for K in [2, 3, 4, 8, 16, 32, 64, 128, 256]:
            st = capacity(uniform(K))
            b = np.log2(K)
            print(f"   {K:5d}  {b:5.2f}   {st['alpha']:7.4f}   {st['alpha'] / b:7.3f}            "
                  f"{st['alpha'] / 2:6.3f}", flush=True)
        print()

    if what in ("all", "C"):
        print("C) other level sets")
        for name, S in [("{0,1}", [0, 1]), ("{+-1,+-2}", [-2, -1, 1, 2]),
                        ("{0,+-1,+-2}", [-2, -1, 0, 1, 2])]:
            print(f"   {name:14s} alpha_c = {capacity(S)['alpha']:.4f}", flush=True)
        print("   4 levels {+-1,+-a}: " + "  ".join(
            f"a={a}: {capacity([-a, -1, 1, a])['alpha']:.4f}" for a in [2, 3, 4, 6, 8]))
