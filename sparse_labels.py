"""
Sparse labels: how much information a threshold unit stores per weight when only a fraction f of
the patterns is to be answered with +1 (sparse coding of the output).

Setting: P = alpha*N patterns with i.i.d. Gaussian inputs; each label is +1 with probability f and
-1 otherwise; the unit answers sign(w.x/|w| - tau) with a free threshold tau.  A label carries
H2(f) bits, so the information stored per weight is I = alpha * H2(f).

A) Real weights (Gardner 1988).  Fraction of the sphere of weight directions that stores the
   labels, replica-symmetric:
       g(alpha, f) = max_tau min_q [ alpha E(q, tau) + 1/2 ln(1-q) + q/(2(1-q)) ]
       E(q, tau)   = f int Dt ln H((tau - t sqrt q)/sqrt(1-q))
                     + (1-f) int Dt ln H((t sqrt q - tau)/sqrt(1-q))
   Rate-capacity bound: R bits per weight can name a region of that size only if
   R >= v = -g/ln 2, hence alpha <= alpha*(R, f) and I <= I*(R, f) = alpha*(R, f) H2(f).
   For f = 1/2 this is the function alpha*(R) of rate_capacity.py.

B) Weights on a finite level set S (zero-entropy capacity, as in capacity_vs_precision.py):
   the same entropy with G(r) replaced by E(r, tau); the capacity is the largest zero-entropy
   load over tau.  Done for K equally spaced levels and for weights restricted to 0 and 1.

Checks:
   lp      real weights: largest storable load found by linear programming against alpha_c(f)
   exact   +-1 weights: exhaustive search over all 2^N weight vectors against (B), with the
           threshold fixed at its predicted optimum

Run:  python3 sparse_labels.py [theory|lp|exact|all] [processes = 4]
      theory writes results/sparse_labels.json, paper/data/sparse_labels*.dat and
      paper/data/tab_sparse_labels.tex (two minutes on four cores); the checks write
      results/sparse_labels_checks.json (lp: two minutes, exact: twelve minutes).
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import log_ndtr, ndtri

import capacity_vs_precision as cp

LN2 = np.log(2.0)
HERE = os.path.dirname(os.path.abspath(__file__))

FS = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001]          # fractions of +1 labels
RATES = [0.25, 0.5, 1.0, np.log2(3.0), 2.0, 3.0, 4.0, 6.0]  # bits per weight
LEVELS = [2, 3, 4, 16]                                       # K equally spaced levels
CURVES = [0.5, 0.1, 0.01, 0.001]                             # curves drawn in the figure


def H2(f):
    return -(f * np.log2(f) + (1 - f) * np.log2(1 - f))


# ---- quadrature for int Dt F(t): Gauss-Legendre panels, refined around the point t0 at which
#      the argument of H changes sign
_X, _W = np.polynomial.legendre.leggauss(16)
_FINE = np.concatenate([[0.0], 10.0 ** np.arange(-8, 0), [0.2, 0.35, 0.5, 0.75, 1.0]])
_COARSE = np.arange(-13.0, 13.01, 0.5)


def _nodes(t0):
    e = [_COARSE]
    if abs(t0) < 14:
        e += [t0 + _FINE, t0 - _FINE]
    edges = np.unique(np.concatenate(e))
    edges = edges[(edges >= -13) & (edges <= 13)]
    a, b = edges[:-1], edges[1:]
    t = (0.5 * (b - a)[:, None] * _X[None, :] + 0.5 * (a + b)[:, None]).ravel()
    w = (0.5 * (b - a)[:, None] * _W[None, :]).ravel() * np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
    return t, w


def energetic(r, tau, f, deriv=False):
    """E(r, tau) and, if asked, dE/dr = -(1/(2(1-r))) < (phi/H)^2 >."""
    sr = np.sqrt(r)
    c = 1.0 / np.sqrt(1.0 - r)
    t, w = _nodes(tau / sr if sr > 0 else np.inf)
    xa = (tau - t * sr) * c            # pattern labelled +1: field must exceed tau
    xb = (t * sr - tau) * c            # pattern labelled -1: field must stay below tau
    la = log_ndtr(-xa)
    lb = log_ndtr(-xb)
    E = np.sum(w * (f * la + (1 - f) * lb))
    if not deriv:
        return E
    ra = np.exp(-0.5 * xa * xa - 0.5 * np.log(2 * np.pi) - la)
    rb = np.exp(-0.5 * xb * xb - 0.5 * np.log(2 * np.pi) - lb)
    dE = -np.sum(w * (f * ra * ra + (1 - f) * rb * rb)) / (2.0 * (1.0 - r))
    return E, dE


def tau_max(f):
    """upper end of the search interval for the threshold (the low-load optimum is H(tau) = f)."""
    return float(ndtri(1.0 - min(f, 0.5))) + 2.0


# ---------------------------------------------------------------- A) real weights
def _G(u, tau, alpha, f):
    q = 1.0 / (1.0 + np.exp(-u))
    return alpha * energetic(q, tau, f) + 0.5 * np.log1p(-q) + 0.5 * q / (1.0 - q)


_US = np.linspace(-16.0, 16.0, 33)


def _min_q(tau, alpha, f):
    v = [_G(u, tau, alpha, f) for u in _US]
    i = int(np.argmin(v))
    lo, hi = _US[max(i - 1, 0)], _US[min(i + 1, len(_US) - 1)]
    res = minimize_scalar(_G, bounds=(lo, hi), args=(tau, alpha, f), method="bounded",
                          options={"xatol": 1e-10})
    return min(res.fun, v[i])


def gardner_g(alpha, f, scan=False):
    """(g, tau): log-volume per weight of the solution space at the best threshold."""
    if abs(f - 0.5) < 1e-12:
        return _min_q(0.0, alpha, f), 0.0
    hi = tau_max(f)
    if scan:                           # used by the self-test: no assumption of unimodality
        taus = np.linspace(0.0, hi, 61)
        v = [_min_q(x, alpha, f) for x in taus]
        i = int(np.argmax(v))
        return v[i], taus[i]
    res = minimize_scalar(lambda x: -_min_q(x, alpha, f), bounds=(0.0, hi), method="bounded",
                          options={"xatol": 1e-8})
    return -res.fun, res.x


def alpha_c(f):
    """capacity with real weights: 1/alpha_c = min_tau f <(t+tau)_+^2> + (1-f) <(t-tau)_+^2>."""
    def inv(tau):
        t, w = _nodes(tau)
        a = np.sum(w * np.where(t > -tau, (t + tau) ** 2, 0.0))
        b = np.sum(w * np.where(t > tau, (t - tau) ** 2, 0.0))
        return f * a + (1 - f) * b
    res = minimize_scalar(inv, bounds=(0.0, 8.0), method="bounded", options={"xatol": 1e-11})
    return 1.0 / res.fun


def bits_needed(alpha, f):
    return -gardner_g(alpha, f)[0] / LN2


def alpha_star(R, f):
    """largest load whose solution space can be named with R bits per weight."""
    ac = alpha_c(f)
    hi = ac * (1 - 1e-7)
    h = lambda a: bits_needed(a, f) - R
    if h(hi) < 0:
        return hi
    return brentq(h, 1e-6, hi, xtol=1e-8)


# ---------------------------------------------------------------- B) discrete weights
def _state(qh, S, f, tau):
    grid = cp.zgrid(qh, S)
    A = cp.solve_A(qh, S, grid)
    Q, q, lnz = cp.site(A, qh, S, grid)
    r = q / Q
    E, dE = energetic(r, tau, f, deriv=True)
    alpha = -qh * Q / (2 * dE)
    s = -(qh / 2) * (Q - q) - A * Q + lnz + alpha * E
    return alpha, s, r


def ze_alpha(S, f, tau):
    """load at which the replica-symmetric entropy of grid solutions with threshold tau vanishes."""
    S = np.asarray(S, float)
    S = S / np.sqrt(np.mean(S ** 2))
    fn = lambda lq: _state(np.exp(lq), S, f, tau)[1]
    lq = np.log(1e-2)
    v = fn(lq)
    if v <= 0:
        raise RuntimeError("entropy not positive at small q")
    while True:
        lq2 = lq + np.log(1.6)
        v2 = fn(lq2)
        if v2 <= 0:
            break
        lq, v = lq2, v2
        if lq > np.log(1e12):
            raise RuntimeError("no zero of the entropy found")
    root = brentq(fn, lq, lq2, xtol=1e-10)
    return _state(np.exp(root), S, f, tau)[0]


def ze_capacity(S, f, scan=False):
    """(alpha, tau): zero-entropy capacity of level set S for labels that are +1 with prob. f."""
    if abs(f - 0.5) < 1e-12:
        return ze_alpha(S, f, 0.0), 0.0
    hi = tau_max(f)
    if scan:
        taus = np.linspace(0.0, hi, 41)
        v = [ze_alpha(S, f, x) for x in taus]
        i = int(np.argmax(v))
        return v[i], taus[i]
    res = minimize_scalar(lambda x: -ze_alpha(S, f, x), bounds=(0.0, hi), method="bounded",
                          options={"xatol": 1e-6})
    return -res.fun, res.x


# ---------------------------------------------------------------- jobs
def _row(f):
    t0 = time.time()
    ac = alpha_c(f)
    out = dict(f=f, H2=H2(f), alpha_c=ac, info_c=ac * H2(f))
    out["bound"] = [alpha_star(R, f) * H2(f) for R in RATES]
    lev = {}
    for K in LEVELS:
        a, tau = ze_capacity(cp.uniform(K), f)
        b = alpha_star(np.log2(K), f)
        lev[str(K)] = dict(alpha=a, tau=tau, info=a * H2(f), bound=b * H2(f), share=a / b)
    out["levels"] = lev
    a, tau = ze_capacity([0.0, 1.0], f)      # weights restricted to 0 and 1
    out["zero_one"] = dict(alpha=a, tau=tau, info=a * H2(f))
    if f in CURVES:                    # the whole curve for the figure
        als = ac * (1 - np.exp(np.linspace(np.log(1.0), np.log(2e-4), 70)))[1:]
        als = np.concatenate([ac * np.array([0.01, 0.02, 0.04, 0.07]), als])
        als = np.unique(als)
        out["curve"] = [[bits_needed(a, f), a * H2(f)] for a in als]
    out["seconds"] = time.time() - t0
    return out


def theory(procs):
    import multiprocessing as mp
    t0 = time.time()
    with mp.Pool(procs) as pool:
        rows = pool.map(_row, FS)
    res = dict(rates=RATES, levels=LEVELS, rows=rows)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "sparse_labels.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    write_paper_data(res)
    report(res)
    print(f"theory: {time.time() - t0:.0f} s")


def _fmt_f(f):
    return f"{f:g}"


def report(res):
    print("Information stored per weight (bits) with labels that are +1 with probability f")
    print("upper bound I*(R, f) for R bits per weight; last column: real weights (Gardner)")
    print("     f   H2(f)  alpha_c  " + "  ".join(f"R={R:4.2f}" for R in res["rates"]) + "   real")
    for r in res["rows"]:
        print(f"{r['f']:6.3f}  {r['H2']:.4f} {r['alpha_c']:8.3f}  "
              + "  ".join(f"{x:6.4f}" for x in r["bound"]) + f"  {r['info_c']:6.4f}")
    print()
    print("K equally spaced levels: zero-entropy information per weight, share of the bound at")
    print("R = log2 K, and best threshold tau")
    print("     f   " + "   ".join(f"K={K:<2d} info  share   tau" for K in res["levels"]))
    for r in res["rows"]:
        print(f"{r['f']:6.3f}   " + "   ".join(
            f"   {r['levels'][str(K)]['info']:6.4f} {100 * r['levels'][str(K)]['share']:5.1f}% "
            f"{r['levels'][str(K)]['tau']:5.3f}" for K in res["levels"]))
    print()
    print("weights restricted to 0 and 1: zero-entropy information per weight")
    for r in res["rows"]:
        z = r["zero_one"]
        print(f"{r['f']:6.3f}   {z['info']:6.4f}   (alpha = {z['alpha']:.4f}, tau = {z['tau']:.3f})")
    print()


def write_paper_data(res):
    out = os.path.join(HERE, "paper", "data")
    os.makedirs(out, exist_ok=True)
    rates = res["rates"]
    cols = [rates.index(1.0), rates.index(2.0), rates.index(4.0)]
    with open(os.path.join(out, "tab_sparse_labels.tex"), "w") as fh:
        for r in res["rows"]:
            lv = r["levels"]
            fh.write(f"{_fmt_f(r['f'])} & {r['H2']:.3f} & {r['alpha_c']:.2f} & "
                     + " & ".join(f"{r['bound'][c]:.3f}" for c in cols)
                     + f" & {r['info_c']:.3f} & {100 * r['bound'][cols[0]] / r['info_c']:.0f}"
                     + "".join(f" & {lv[str(K)]['info']:.3f} & {100 * lv[str(K)]['share']:.1f}"
                               for K in (2, 16)) + " \\\\\n")
    for r in res["rows"]:
        tag = _fmt_f(r["f"]).replace(".", "p")
        if "curve" in r:
            with open(os.path.join(out, f"sparse_labels_f{tag}.dat"), "w") as fh:
                fh.write("rate info\n0 0\n")
                for R, I in r["curve"]:
                    if R <= 8.5:
                        fh.write(f"{R:.5f} {I:.5f}\n")
            with open(os.path.join(out, f"sparse_labels_levels_f{tag}.dat"), "w") as fh:
                fh.write("rate info\n")
                for K in res["levels"]:
                    fh.write(f"{np.log2(K):.5f} {r['levels'][str(K)]['info']:.5f}\n")


# ---------------------------------------------------------------- checks
def selftest():
    print("self-test")
    print("  f = 1/2: alpha_c = %.4f (2), alpha*(1) = %.4f (0.8466), alpha*(2) = %.4f (1.3901)"
          % (alpha_c(0.5), alpha_star(1, 0.5), alpha_star(2, 0.5)))
    r = 0.37
    print("  energetic term at tau = 0, f = 1/2: %.10f %.10f against %.10f %.10f"
          % (*energetic(r, 0.0, 0.5, deriv=True), cp.G(r), cp.dG(r)))
    E0 = energetic(r - 1e-6, 0.8, 0.1)
    E1 = energetic(r + 1e-6, 0.8, 0.1)
    print("  dE/dr at tau = 0.8, f = 0.1: analytic %.8f, numeric %.8f"
          % (energetic(r, 0.8, 0.1, deriv=True)[1], (E1 - E0) / 2e-6))
    for K, ref in [(2, 0.8331), (4, 1.3600)]:
        print("  f = 1/2, K = %d: zero-entropy capacity %.4f (%.4f)"
              % (K, ze_capacity(cp.uniform(K), 0.5)[0], ref))
    m = 0.1
    f = (1 - m) / 2
    print("  small bias m = 0.1: information %.5f; Gardner's expansion 2(1 - 0.0847 m^2) = %.5f"
          % (alpha_c(f) * H2(f), 2 * (1 - (1 / (2 * LN2) - 2 / np.pi) * m * m)))
    print("  low load: bits needed / (alpha H2) at alpha = 0.01: "
          + ", ".join("f=%g: %.4f" % (f, bits_needed(0.01, f) / (0.01 * H2(f))) for f in (0.5, 0.1)))
    for f, a in [(0.1, 2.0), (0.01, 8.0)]:
        g1, t1 = gardner_g(a, f)
        g2, t2 = gardner_g(a, f, scan=True)
        print("  threshold search at f = %g, alpha = %g: optimiser g = %.6f (tau %.3f), "
              "scan g = %.6f (tau %.3f)" % (f, a, g1, t1, g2, t2))
    a1, t1 = ze_capacity(cp.uniform(2), 0.1)
    a2, t2 = ze_capacity(cp.uniform(2), 0.1, scan=True)
    print("  threshold search for +-1 weights at f = 0.1: optimiser %.4f (tau %.3f), "
          "scan %.4f (tau %.3f)" % (a1, t1, a2, t2))
    print("  information with real weights towards the limit 1/(2 ln 2) = %.4f: " % (1 / (2 * LN2))
          + ", ".join("f=%g: %.3f" % (f, alpha_c(f) * H2(f)) for f in (1e-3, 1e-5, 1e-8, 1e-12)))
    print()


def _lp_storable(x, y):
    """is there (w, theta) with y (w.x - theta) >= 1 for every pattern?"""
    from scipy.optimize import linprog
    P, N = x.shape
    A = -y[:, None] * np.hstack([x, -np.ones((P, 1))])
    res = linprog(np.zeros(N + 1), A_ub=A, b_ub=-np.ones(P), bounds=[(None, None)] * (N + 1),
                  method="highs")
    return res.status == 0


def _lp_job(a):
    f, N, seed = a
    rng = np.random.default_rng(seed)
    Pmax = int(1.6 * alpha_c(f) * N) + 20
    x = rng.standard_normal((Pmax, N))
    y = np.where(rng.random(Pmax) < f, 1.0, -1.0)
    lo, hi = 1, Pmax                    # storable prefixes are nested: bisect on the length
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _lp_storable(x[:mid], y[:mid]):
            lo = mid
        else:
            hi = mid
    return lo


def lp_check(procs, N=200, seeds=12):
    import multiprocessing as mp
    print(f"real weights, N = {N}: longest storable sequence (linear programming), {seeds} runs")
    print("     f   alpha_c(theory)   measured P*/N     +-s.e.")
    out = {}
    with mp.Pool(procs) as pool:
        for f in [0.5, 0.2, 0.1, 0.05]:
            ps = np.array(pool.map(_lp_job, [(f, N, 1000 + s) for s in range(seeds)]))
            m, se = ps.mean() / N, ps.std(ddof=1) / np.sqrt(seeds) / N
            out[str(f)] = dict(theory=alpha_c(f), measured=m, se=se, N=N, seeds=seeds)
            print(f"{f:6.3f}   {alpha_c(f):10.3f}      {m:10.3f}     {se:8.3f}", flush=True)
    print()
    return out


def _exact_job(a):
    """+-1 weights, threshold fixed at theta = tau sqrt(N): number of patterns stored before the
    first that cannot be added (all 2^N weight vectors are tried)."""
    f, N, tau, seed = a
    rng = np.random.default_rng(seed)
    h = N // 2
    lo_signs = 1.0 - 2.0 * ((np.arange(2 ** h)[:, None] >> np.arange(h)) & 1)
    hi_signs = 1.0 - 2.0 * ((np.arange(2 ** (N - h))[:, None] >> np.arange(N - h)) & 1)
    theta = np.float32(tau * np.sqrt(N))
    alive = np.ones((hi_signs.shape[0], lo_signs.shape[0]), dtype=bool)
    P = 0
    while True:
        x = rng.standard_normal(N).astype(np.float32)
        field = (hi_signs @ x[h:]).astype(np.float32)[:, None] \
            + (lo_signs @ x[:h]).astype(np.float32)[None, :]
        if rng.random() < f:
            alive &= field > theta
        else:
            alive &= field < theta
        if not alive.any():
            return P
        P += 1


def exact_check(procs, seeds=200):
    """The threshold is fixed at the value tau that the replica calculation finds best, so that
    the search has no free real parameter (a free threshold is worth about log2 P bits, which
    is not negligible against N <= 24 weights)."""
    import multiprocessing as mp
    print(f"+-1 weights, threshold fixed at the predicted optimum: exhaustive search, "
          f"{seeds} pattern sequences each")
    print("     f    tau    N  capacity  mean P*  information per weight  +-s.e.   "
          "theory (N -> inf)   excess")
    out = {}
    with mp.Pool(procs) as pool:
        for f in [0.5, 0.2, 0.1]:
            a_th, tau = ze_capacity(cp.uniform(2), f)
            th = a_th * H2(f)
            for N in [16, 20, 24]:
                ps = np.array(pool.map(_exact_job, [(f, N, tau, 5000 + s) for s in range(seeds)]))
                # capacity as in exact_capacity.py: the P at which half of the sequences can
                # still be stored
                P = np.arange(0, ps.max() + 2)
                frac = np.array([(ps >= p).mean() for p in P])
                i = int(np.flatnonzero(frac >= 0.5).max())
                p50 = float(P[i] + (frac[i] - 0.5) / (frac[i] - frac[i + 1]))
                info = p50 * H2(f) / N
                se = ps.std(ddof=1) / np.sqrt(seeds) * H2(f) / N
                out[f"{f}_{N}"] = dict(f=f, N=N, tau=tau, p50=p50, mean=float(ps.mean()), info=info,
                                       se=se, theory=th, seeds=seeds, hist=np.bincount(ps).tolist())
                print(f"{f:6.3f}  {tau:5.3f}  {N:3d}   {p50:7.2f}  {ps.mean():7.2f}       "
                      f"{info:8.3f}          {se:6.3f}       {th:6.3f}        "
                      f"{100 * (info / th - 1):+5.1f}%", flush=True)
    print()
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if what in ("all", "test"):
        selftest()
    if what in ("all", "theory"):
        theory(procs)
    checks = {}
    if what in ("all", "lp"):
        checks["lp"] = lp_check(procs)
    if what in ("all", "exact"):
        checks["exact"] = exact_check(procs)
    if checks:
        path = os.path.join(HERE, "results", "sparse_labels_checks.json")
        old = json.load(open(path)) if os.path.exists(path) else {}
        old.update(checks)
        with open(path, "w") as fh:
            json.dump(old, fh, indent=1)
