"""
Stored bits per weight for two-layer "tree committee machines" with finite-precision weights.

Architecture: K hidden threshold units, each with its own N/K inputs; output = majority vote.
Same setting as capacity_vs_precision.py (random patterns, random +-1 labels, error-free recall,
N -> infinity), same replica-symmetric zero-entropy criterion.  The entropic term is that of the
single unit; only the energetic term G(r), r = q/Q, changes:

  K = 1   : G(r) = int Dt ln H(t u),   u = sqrt(r/(1-r))
  K = 3   : G(r) = int Dt1 Dt2 Dt3 ln P[majority of tau_k = +1],   P(tau_k = +1) = Phi(t_k u)
  K = inf : G(r) = G_1(q_eff),   q_eff = (2/pi) arcsin(r)      (central limit over hidden units)

Checks against published replica-symmetric values for +-1 weights:
  K = 3   -> 0.9206   (0.92)
  K = inf -> 0.9470   (0.9469; Barkai, Hansel & Sompolinsky 1992)

Caveat: for continuous weights replica symmetry is known to break in these networks at higher
loads (above alpha ~ 2.99 for K -> infinity), and the replica-symmetric capacity is then an
overestimate.  Treat the entries with alpha_c above ~2 as upper estimates.

Run:  python3 multilayer_capacity.py [1|3|inf|all] [levels, e.g. 2,3,4,8,16]
      (K = 3 needs 3-d quadrature: about ten seconds for 2 levels, minutes for 16)
"""
import sys
from functools import lru_cache

import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import brentq

import capacity_vs_precision as c


# ---------------- K = infinity
def G_inf(r):
    return c.G(2 / np.pi * np.arcsin(r))


def dG_inf(r):
    return c.dG(2 / np.pi * np.arcsin(r)) * (2 / np.pi) / np.sqrt(1 - r * r)


# ---------------- K = 3  (3-d quadrature, in log space)
@lru_cache(maxsize=None)
def _G3(r, fine=1.0):
    u = np.sqrt(r / (1.0 - r))
    du = 1.0 / (2.0 * u * (1.0 - r) ** 2)
    h = min(0.1, 0.4 / u) / fine
    t = np.arange(-7.5, 7.5 + h / 2, h)
    w = h * np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
    lh = log_ndtr(t * u)          # ln P(tau = +1)
    lm = log_ndtr(-t * u)         # ln P(tau = -1)
    lphi = -0.5 * (t * u) ** 2 - 0.5 * np.log(2 * np.pi)
    # hidden units 2 and 3
    l_two = lh[:, None] + lh[None, :]                                        # both +
    l_one = np.logaddexp(lh[:, None] + lm[None, :], lm[:, None] + lh[None, :])  # exactly one +
    l_ge1 = np.logaddexp(l_two, l_one)                                       # at least one +
    W23 = w[:, None] * w[None, :]
    g = 0.0
    dg = 0.0
    for i in range(len(t)):
        # majority +: unit 1 is + and at least one other is +, or unit 1 is - and both others +
        lnP = np.logaddexp(lh[i] + l_ge1, lm[i] + l_two)
        g += w[i] * np.sum(W23 * lnP)
        # dP/dP(tau_1 = +) = P(exactly one of units 2, 3 is +)
        dg += w[i] * t[i] * np.sum(W23 * np.exp(lphi[i] + l_one - lnP))
    return g, 3.0 * dg * du


def G_3(r):
    return _G3(float(r))[0]


def dG_3(r):
    return _G3(float(r))[1]


# ---------------- zero-entropy solver for a given energetic term
def make(G, dG):
    def state(qh, S):
        grid = c.zgrid(qh, S)
        A = c.solve_A(qh, S, grid)
        Q, q, lnz = c.site(A, qh, S, grid)
        r = q / Q
        alpha = -qh * Q / (2 * dG(r))
        s = -(qh / 2) * (Q - q) - A * Q + lnz + alpha * G(r)
        return dict(qh=qh, A=A, Q=Q, q=q, r=r, alpha=alpha, s=s)

    def capacity(S):
        S = np.asarray(S, float)
        S = S / np.sqrt(np.mean(S ** 2))
        f = lambda lq: state(np.exp(lq), S)["s"]
        lq = np.log(1e-2)
        assert f(lq) > 0
        while True:
            lq2 = lq + np.log(1.6)
            if f(lq2) <= 0:
                break
            lq = lq2
            if lq > np.log(1e12):
                raise RuntimeError("no zero of entropy found")
        return state(np.exp(brentq(f, lq, lq2, xtol=1e-8)), S)
    return capacity


MODELS = {"1": (c.G, c.dG), "3": (G_3, dG_3), "inf": (G_inf, dG_inf)}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    levels = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2, 3, 4, 8, 16]
    for name in (["1", "inf", "3"] if which == "all" else [which]):
        capacity = make(*MODELS[name])
        print(f"hidden units K = {name}:   levels  bits   stored bits per weight   per bit of precision",
              flush=True)
        for L in levels:
            st = capacity(c.uniform(L))
            b = np.log2(L)
            print(f"                      {L:4d}   {b:5.2f}   {st['alpha']:.4f}                   "
                  f"{st['alpha'] / b:.3f}", flush=True)
