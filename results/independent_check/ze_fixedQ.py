"""RS zero-entropy capacity with the second moment Q = <J^2> held FIXED
(e.g. fixed fraction c of non-zero couplings for J in {-1,0,+1} or {0,1}).
Cross-check: Lopez & Kinzel (cond-mat/9611130) quote the RS value 0.58935
for the (0,1) perceptron at concentration c = 1/3.
"""
import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.optimize import brentq, least_squares

ZN = np.linspace(-12.0, 12.0, 6001)
ZW = np.exp(-0.5 * ZN ** 2) / np.sqrt(2 * np.pi) * (ZN[1] - ZN[0])
ZW /= ZW.sum()


def GE(q, Q):
    x = np.sqrt(q / (Q - q))
    return np.sum(ZW * log_ndtr(-x * ZN))


def dGE_dq(q, Q):
    x = np.sqrt(q / (Q - q))
    t = x * ZN
    ratio = np.exp(-0.5 * t * t - 0.5 * np.log(2 * np.pi) - log_ndtr(-t))
    dGdx = -np.sum(ZW * ZN * ratio)
    return dGdx * Q / (2 * x * (Q - q) ** 2)


def moments(S, Qh, qh):
    expo = (Qh - qh / 2) * S[None, :] ** 2 + np.sqrt(qh) * ZN[:, None] * S[None, :]
    lz = logsumexp(expo, axis=1)
    p = np.exp(expo - lz[:, None])
    m1 = p @ S
    m2 = p @ (S ** 2)
    return np.sum(ZW * lz), np.sum(ZW * m2), np.sum(ZW * m1 ** 2)


def solve(S, alpha, Q, v0):
    def unpack(v):
        return Q / (1 + np.exp(-v[0])), v[1]

    def res(v):
        q, Qh = unpack(v)
        qh = -2 * alpha * dGE_dq(q, Q)
        _, m2, m1sq = moments(S, Qh, qh)
        return [m1sq - q, m2 - Q]

    best = None
    for start in [v0, [0.0, 0.0], [1.0, -1.0], [1.0, 1.0], [2.0, -2.0], [-1.0, 0.5]]:
        sol = least_squares(res, np.array(start, float), xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if np.max(np.abs(sol.fun)) < 1e-9:
            best = sol
            break
    if best is None:
        return None
    q, Qh = unpack(best.x)
    qh = -2 * alpha * dGE_dq(q, Q)
    lz, _, _ = moments(S, Qh, qh)
    phi = -Qh * Q + qh * q / 2 + lz + alpha * GE(q, Q)
    return phi, q, best.x


def ze(S, Q):
    S = np.asarray(S, float)
    st = {"v": [0.0, 0.0]}

    def f(a):
        r = solve(S, a, Q, st["v"])
        if r is None:
            raise RuntimeError(f"no saddle at alpha={a}")
        st["v"] = list(r[2])
        st["q"] = r[1]
        return r[0]

    prev = None
    for a in np.linspace(0.05, 1.9, 38):
        fa = f(a)
        if prev is not None and prev[1] > 0 and fa <= 0:
            ac = brentq(f, prev[0], a, xtol=1e-10)
            return ac, st["q"]
        prev = (a, fa)
    return None, None


if __name__ == "__main__":
    print("(0,1) couplings, fraction c of ones fixed:")
    for c in (0.1, 0.2, 0.3, 0.3218, 1 / 3, 0.4, 0.5):
        try:
            ac, q = ze([0, 1], c)
            print(f"  c = {c:.4f}  alpha_ZE = {ac:.5f}")
        except Exception as e:
            print(f"  c = {c:.4f}  FAILED: {e}")
    print("{-1,0,+1} couplings, fraction c of non-zero (+-1) couplings fixed:")
    for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.63, 0.6305, 0.7, 0.8, 0.9, 0.99, 0.999):
        try:
            ac, q = ze([-1, 0, 1], c)
            print(f"  c = {c:.4f}  alpha_ZE = {ac:.5f}   alpha/c = {ac/c:.4f}")
        except Exception as e:
            print(f"  c = {c:.4f}  FAILED: {e}")
