"""Replica-symmetric zero-entropy capacity of a perceptron whose weights take
values in a finite set S (kappa = 0, zero-mean unit-variance i.i.d. patterns,
random +-1 labels).  Cross-check of literature values:
    S = {-1,+1}      -> 0.833  (Krauth & Mezard 1989)
    S = {0,1}        -> 0.59   (Gutfreund & Stein 1990, as quoted by citing papers)
    S = {-1,0,+1}    -> 1.17 at 63% non-zero (Bouten, Komoda, Serneels 1990)

RS free entropy (per weight):
  Phi = -Qh*Q + qh*q/2 + int Dz ln sum_{J in S} exp((Qh - qh/2) J^2 + sqrt(qh) z J)
        + alpha * int Dz ln H( z * sqrt(q/(Q-q)) )
with Q = <J^2>, q = replica overlap, Qh, qh the conjugates.
"""
import sys
import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.optimize import brentq, least_squares

# uniform grid for int Dz f(z) (trapezoid rule; spectrally accurate for smooth f)
ZN = np.linspace(-12.0, 12.0, 6001)
ZW = np.exp(-0.5 * ZN ** 2) / np.sqrt(2 * np.pi) * (ZN[1] - ZN[0])
ZW /= ZW.sum()


def GE(q, Q):
    x = np.sqrt(q / (Q - q))
    return np.sum(ZW * log_ndtr(-x * ZN))


def dGE(q, Q):
    """partial derivatives of G_E w.r.t. q and Q"""
    x = np.sqrt(q / (Q - q))
    t = x * ZN
    ratio = np.exp(-0.5 * t * t - 0.5 * np.log(2 * np.pi) - log_ndtr(-t))  # G(t)/H(t)
    dGdx = -np.sum(ZW * ZN * ratio)
    dxdq = Q / (2 * x * (Q - q) ** 2)
    dxdQ = -q / (2 * x * (Q - q) ** 2)
    return dGdx * dxdq, dGdx * dxdQ


def weight_moments(S, Qh, qh):
    """returns int Dz ln Zloc, int Dz <J^2>, int Dz <J>^2"""
    S = np.asarray(S, float)
    expo = (Qh - qh / 2) * S[None, :] ** 2 + np.sqrt(qh) * ZN[:, None] * S[None, :]
    lz = logsumexp(expo, axis=1)
    p = np.exp(expo - lz[:, None])
    m1 = p @ S
    m2 = p @ (S ** 2)
    return np.sum(ZW * lz), np.sum(ZW * m2), np.sum(ZW * m1 ** 2)


def phi(S, alpha, q, Q):
    dq, dQ = dGE(q, Q)
    qh = -2 * alpha * dq
    Qh = alpha * dQ
    lz, _, _ = weight_moments(S, Qh, qh)
    return -Qh * Q + qh * q / 2 + lz + alpha * GE(q, Q)


def saddle(S, alpha, x0):
    S = np.asarray(S, float)
    fixedQ = np.allclose(S ** 2, S[0] ** 2)

    def unpack(v):
        # v = (logit of q/Q, log Q)
        Q = S[0] ** 2 if fixedQ else np.exp(v[1])
        r = 1 / (1 + np.exp(-v[0]))
        return r * Q, Q

    def res(v):
        q, Q = unpack(v)
        dq, dQ = dGE(q, Q)
        qh = -2 * alpha * dq
        Qh = alpha * dQ
        _, m2, m1sq = weight_moments(S, Qh, qh)
        if fixedQ:
            return [m1sq - q]
        return [m1sq - q, m2 - Q]

    v0 = np.array(x0[:1] if fixedQ else x0, float)
    sol = least_squares(res, v0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    v = sol.x if not fixedQ else np.array([sol.x[0], 0.0])
    q, Q = unpack(v)
    return q, Q, np.max(np.abs(sol.fun)), v


def ze_capacity(S, a_lo=0.3, a_hi=1.95, x0=(0.0, None)):
    S = np.asarray(S, float)
    x0 = [x0[0], np.log(np.mean(S ** 2)) if x0[1] is None else x0[1]]
    state = {"v": np.array(x0, float)}

    def f(alpha):
        q, Q, err, v = saddle(S, alpha, state["v"])
        if err > 1e-8:
            # retry from a few different starts
            for s0 in (-2.0, 0.0, 2.0, 4.0):
                for s1 in (np.log(np.mean(S ** 2)), np.log(np.max(S ** 2) * 0.5), np.log(np.max(S ** 2) * 0.9)):
                    q, Q, err, v = saddle(S, alpha, [s0, s1])
                    if err < 1e-8:
                        break
                if err < 1e-8:
                    break
        state["v"] = v
        state["last"] = (q, Q, err)
        return phi(S, alpha, q, Q)

    # scan to bracket the zero of the entropy
    grid = np.linspace(a_lo, a_hi, 34)
    prev_a, prev_f = None, None
    for a in grid:
        fa = f(a)
        if prev_f is not None and prev_f > 0 and fa <= 0:
            ac = brentq(f, prev_a, a, xtol=1e-10)
            f(ac)
            q, Q, err = state["last"]
            return ac, q, Q, err
        prev_a, prev_f = a, fa
    return None, None, None, None


if __name__ == "__main__":
    cases = [
        ("{-1,+1}", [-1, 1]),
        ("{0,1}", [0, 1]),
        ("{-1,0,+1}", [-1, 0, 1]),
    ]
    for L in (2, 3, 4, 5, 6, 8):
        cases.append((f"GS digital L={L}: +-1/L..+-1 ({2*L} levels, no zero)", [s * k / L for k in range(1, L + 1) for s in (-1, 1)]))
    for L in (2, 3, 4, 7):
        cases.append((f"with zero L={L}: 0,+-1/L..+-1 ({2*L+1} levels)", [0.0] + [s * k / L for k in range(1, L + 1) for s in (-1, 1)]))
    for L in (2, 3, 4, 7, 15):
        cases.append((f"non-negative 0..{L} ({L+1} levels)", list(range(0, L + 1))))
    for name, S in cases:
        ac, q, Q, err = ze_capacity(S)
        S = np.asarray(S, float)
        if ac is None:
            print(f"{name:55s} no zero-entropy point found in scan")
            continue
        print(f"{name:55s} alpha_ZE = {ac:.4f}   Q=<J^2> = {Q:.4f} (max {np.max(S**2):.3f})   q/Q = {q/Q:.4f}   resid = {err:.1e}   bits/weight = {ac/np.log2(len(S)):.3f}")
