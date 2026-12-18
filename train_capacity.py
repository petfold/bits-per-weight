"""
Train small networks with low-precision weights on random labels and measure how much they store.

Task (the setting of Cover's 2N result): P random input patterns (i.i.d. Gaussian), each with a
random +-1 label.  A network with W weights "stores" the P labels if training reaches zero
training errors.  Capacity = the load alpha = P / W (bits stored per weight) at which training
succeeds half the time.  Efficiency = capacity / bits of precision per weight.

Networks: fully connected, no biases, ReLU hidden units, one output; the network answers +1 if
the output is positive and -1 otherwise.
    sizes = [N, 1]          single threshold unit
    sizes = [d, H, 1]       one hidden layer
    sizes = [d, H, H, 1]    two hidden layers
Every weight of every layer is restricted to K equally spaced levels in [-1, 1]
(K = 2: +-1;  K = 3: -1, 0, +1;  K = 4: +-1/3, +-1; ...), times a fixed 1/sqrt(fan_in) per layer.
There are no other parameters, so a network occupies exactly W * log2(K) bits.
K = 0 means ordinary float32 weights.

Three ways of training the K-level weights.  All keep a real "latent" value v per weight and
test the network that uses the nearest level, at the start of every epoch; training stops when
that network makes no errors.

  "ste"     Straight-through estimator, the standard recipe (BinaryConnect, BitNet): compute
            with the nearest level q(v), apply the gradient with respect to q(v) to v.
  "anneal"  Soft-to-hard annealing: compute with a smooth staircase of v that is sharpened into
            the hard quantiser during training.
  "sbpi"    A rule after SBPI (Baldassi et al. 2007): like the perceptron rule on v, except that
            patterns which are only just correct reinforce the current levels.

Each rule is run at several step sizes and the best is reported: three to begin with, then
further ones on the side of the best until the best is no longer at the end of the range tried
(see STEP_SIZES, GRID and next_step_size).  References with float32 weights: "floatrule" (the
straight-through rule without rounding and clipping, same loss and budget; part of highK) and
"float" (ordinary training: logistic loss, constant step size, three times the epochs).

Usage:  python3 train_capacity.py            the whole experiment, 2 to 16 levels and ordinary
                                             float32 training (about 5 hours on 4 cores)
        python3 train_capacity.py quick      a few-minute version (smaller budget, fewer runs)
        python3 train_capacity.py resume     continue an interrupted run (keeps finished entries)
        python3 train_capacity.py resume until=04:30   the same, starting nothing new after 04:30
        python3 train_capacity.py highK      64, 256 and 65536 levels and the float32 reference,
                                             straight-through rule only (about 1.5 hours; writes
                                             train_capacity_highK.json; "resume" works too)
Do not run two of these on the same output file at once: each rewrites the whole file.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process; parallelism is over runs

import numpy as np
from scipy.special import expit

F = np.float32


# ----------------------------------------------------------------------------- basics
def levels_of(K):
    return np.linspace(-1, 1, K).astype(F)


def quantise(V, K):
    """nearest of K equally spaced levels on [-1, 1]; K = 0: no quantisation."""
    if K == 0:
        return V
    if K == 2:
        return np.where(V >= 0, F(1), F(-1))
    step = F(2.0 / (K - 1))
    return np.clip(np.rint((V + F(1)) / step), 0, K - 1) * step - F(1)


def n_weights(sizes):
    return sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))


def make_data(P, d, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((P, d)).astype(F)
    y = np.where(rng.random(P) < 0.5, F(1), F(-1))
    return X, y


def forward(X, Q, scale):
    """deterministic network: list of layer inputs, and the output s."""
    hs = [X]
    h = X
    for l in range(len(Q) - 1):
        h = np.maximum((h @ Q[l]) * scale[l], 0)
        hs.append(h)
    return hs, (h @ Q[-1])[:, 0] * scale[-1]


def n_errors(X, y, Q, scale):
    return int(np.count_nonzero((forward(X, Q, scale)[1] > 0) != (y > 0)))


class Adam:
    def __init__(self, params, b1=0.9, b2=0.999, eps=1e-8):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.b1, self.b2, self.eps, self.t = b1, b2, eps, 0

    def step(self, params, grads, lr):
        self.t += 1
        c = F(lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t))
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= F(self.b1)
            m += F(1 - self.b1) * g
            v *= F(self.b2)
            v += F(1 - self.b2) * g * g
            p -= c * m / (np.sqrt(v) + F(self.eps))


# ----------------------------------------------------------------------------- straight-through
def train_ste(X, y, sizes, K, epochs=1000, batch=50, lr=0.01, loss="hinge", kappa=0.1,
              lr_decay=True, seed=0):
    """Straight-through training (K = 0: plain float32 training).

    The forward pass uses the nearest level q(v); the gradient with respect to q(v) is applied
    to the latent v, which is clipped to [-1, 1].  Adam; the step size decays linearly to zero.
    loss = "hinge":    patterns whose margin y s is below kappa times the rms output of the batch
                       push (the same loss as in train_anneal)
    loss = "logistic": mean of log(1 + exp(-y s))
    """
    P = len(y)
    L = len(sizes) - 1
    rng = np.random.default_rng(seed)
    if K == 0:
        V = [rng.standard_normal((sizes[l], sizes[l + 1])).astype(F) for l in range(L)]
    else:
        V = [rng.uniform(-1, 1, (sizes[l], sizes[l + 1])).astype(F) for l in range(L)]
    scale = [F(1.0 / np.sqrt(sizes[l])) for l in range(L)]
    opt = Adam(V)
    best = P
    batch = min(batch, P)
    nsteps = epochs * int(np.ceil(P / batch))
    t = 0
    for ep in range(epochs):
        err = n_errors(X, y, [quantise(v, K) for v in V], scale)
        if err < best:
            best = err
            if err == 0:
                return dict(success=True, errors=0, epochs_used=ep)
        perm = rng.permutation(P)
        Xp, yp = X[perm], y[perm]
        for i in range(0, P, batch):
            Xb, yb = Xp[i:i + batch], yp[i:i + batch]
            Q = [quantise(v, K) for v in V]
            hs, s = forward(Xb, Q, scale)
            m = yb * s
            t += 1
            if loss == "hinge":
                kap = F(kappa * np.sqrt(np.mean(s * s)) + 1e-12)
                dz = np.where(m < kap, -yb, F(0)) / F(len(yb))
            else:
                dz = -yb * expit(-m) / F(len(yb))
            delta = (dz * scale[-1])[:, None].astype(F)
            grads = [None] * L
            grads[L - 1] = hs[L - 1].T @ delta
            for l in range(L - 2, -1, -1):
                delta = (delta @ Q[l + 1].T) * (hs[l + 1] > 0) * scale[l]
                grads[l] = hs[l].T @ delta
            opt.step(V, grads, lr * (1.0 - t / nsteps) if lr_decay else lr)
            if K != 0:
                for v in V:
                    np.clip(v, -1, 1, out=v)
    best = min(best, n_errors(X, y, [quantise(v, K) for v in V], scale))
    return dict(success=(best == 0), errors=best, epochs_used=epochs)


# ----------------------------------------------------------------------------- SBPI-like rule
def train_sbpi(X, y, sizes, K, epochs=1000, batch=8, lr=0.03, kappa=0.1, ps=0.3, lr_decay=False,
               seed=0):
    """Latent-state rule after SBPI (Baldassi, Braunstein, Brunel & Zecchina 2007), generalised.

    As in straight-through training each weight has a latent value v in [-1, 1] and the network
    computes with the nearest level q(v).  Patterns are treated in three ways:
      * misclassified:      every latent weight takes a step along the gradient of the margin;
      * correct, but with margin below kappa (times the rms output), with probability ps:
                            only the steps that move a latent weight towards the level it is
                            already at are taken, so these patterns stabilise weights and never
                            change them;
      * otherwise:          nothing.
    Each pattern's step is normalised to rms size lr / (K - 1) within each layer, i.e. lr is
    measured in units of half the spacing between levels.
    """
    P = len(y)
    L = len(sizes) - 1
    rng = np.random.default_rng(seed)
    V = [rng.uniform(-1, 1, (sizes[l], sizes[l + 1])).astype(F) for l in range(L)]
    scale = [F(1.0 / np.sqrt(sizes[l])) for l in range(L)]
    best = P
    batch = min(batch, P)
    nsteps = epochs * int(np.ceil(P / batch))
    t = 0
    for ep in range(epochs):
        s_all = forward(X, [quantise(v, K) for v in V], scale)[1]
        err = int(np.count_nonzero((s_all > 0) != (y > 0)))
        if err < best:
            best = err
            if err == 0:
                return dict(success=True, errors=0, epochs_used=ep)
        kap = F(kappa * np.sqrt(np.mean(s_all * s_all)))
        perm = rng.permutation(P)
        Xp, yp = X[perm], y[perm]
        for i in range(0, P, batch):
            Xb, yb = Xp[i:i + batch], yp[i:i + batch]
            t += 1
            Q = [quantise(v, K) for v in V]
            hs, s = forward(Xb, Q, scale)
            m = yb * s
            wrong = m <= 0
            barely = (~wrong) & (m < kap) & (rng.random(len(yb)) < ps)
            idx = np.nonzero(wrong | barely)[0]
            if len(idx) == 0:
                continue
            isb = barely[idx]
            cur = F((lr * (1.0 - t / nsteps) if lr_decay else lr) / (K - 1))   # in units of half a level spacing
            delta = (yb[idx] * scale[-1])[:, None].astype(F)
            for l in range(L - 1, -1, -1):
                U = hs[l][idx][:, :, None] * delta[:, None, :]          # per-pattern margin gradient
                U /= np.sqrt(np.mean(U * U, axis=(1, 2), keepdims=True)) + F(1e-12)
                if isb.any():
                    toward = np.sign(Q[l] - V[l])
                    U[isb] *= (np.sign(U[isb]) == toward[None])
                if l > 0:
                    delta = (delta @ Q[l].T) * (hs[l][idx] > 0) * scale[l - 1]
                V[l] += cur * U.sum(0)
                np.clip(V[l], -1, 1, out=V[l])
    best = min(best, n_errors(X, y, [quantise(v, K) for v in V], scale))
    return dict(success=(best == 0), errors=best, epochs_used=epochs)


# ----------------------------------------------------------------------------- annealed quantiser
def soft_quantise(V, lev, tau):
    """Smooth staircase: mean of a discretised Gaussian over the levels, centred at V, of width
    tau * (level spacing).  tau >= 1: almost the identity; tau -> 0: the hard quantiser.
    Returns the value and its derivative with respect to V."""
    sig2 = F((tau * (lev[1] - lev[0])) ** 2)
    d = V[..., None] - lev
    lg = -(d * d) / (2 * sig2)
    lg -= lg.max(-1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(-1, keepdims=True)
    M = p @ lev
    return M, ((p @ (lev * lev)) - M * M) / sig2


def train_anneal(X, y, sizes, K, epochs=1000, batch=50, lr=0.03, tau0=1.0, tau1=0.05, kappa=0.1,
                 seed=0):
    """Soft-to-hard annealing.  The network computes with soft_quantise(v, tau) and tau shrinks
    geometrically from tau0 to tau1 over the run, so training starts as an ordinary network with
    bounded real weights and ends as the K-level one.  Exact gradients (no straight-through
    step), Adam, hinge loss with margin kappa times the rms output of the batch."""
    P = len(y)
    L = len(sizes) - 1
    rng = np.random.default_rng(seed)
    lev = levels_of(K)
    V = [rng.uniform(-1, 1, (sizes[l], sizes[l + 1])).astype(F) for l in range(L)]
    scale = [F(1.0 / np.sqrt(sizes[l])) for l in range(L)]
    opt = Adam(V)
    best = P
    batch = min(batch, P)
    for ep in range(epochs):
        tau = tau0 * (tau1 / tau0) ** (ep / max(1, epochs - 1))
        err = n_errors(X, y, [quantise(v, K) for v in V], scale)
        if err < best:
            best = err
            if err == 0:
                return dict(success=True, errors=0, epochs_used=ep)
        perm = rng.permutation(P)
        Xp, yp = X[perm], y[perm]
        for i in range(0, P, batch):
            Xb, yb = Xp[i:i + batch], yp[i:i + batch]
            sw = [soft_quantise(v, lev, tau) for v in V]
            Q = [a[0] for a in sw]
            hs, s = forward(Xb, Q, scale)
            kap = F(kappa * np.sqrt(np.mean(s * s)) + 1e-12)
            dz = np.where(yb * s < kap, -yb, F(0)) / F(len(yb))
            delta = (dz * scale[-1])[:, None].astype(F)
            grads = [None] * L
            grads[L - 1] = (hs[L - 1].T @ delta) * sw[L - 1][1]
            for l in range(L - 2, -1, -1):
                delta = (delta @ Q[l + 1].T) * (hs[l + 1] > 0) * scale[l]
                grads[l] = (hs[l].T @ delta) * sw[l][1]
            opt.step(V, grads, lr)
            for v in V:
                np.clip(v, -1.2, 1.2, out=v)
    best = min(best, n_errors(X, y, [quantise(v, K) for v in V], scale))
    return dict(success=(best == 0), errors=best, epochs_used=epochs)


# ----------------------------------------------------------------------------- one run
def run_one(job):
    """job = dict(sizes, K, P, seed, method, + options of the trainer). Fresh random data."""
    sizes, K, P, seed = job["sizes"], job["K"], job["P"], job["seed"]
    X, y = make_data(P, sizes[0], seed)
    opts = {k: v for k, v in job.items() if k not in ("sizes", "K", "P", "seed", "method", "tag")}
    t0 = time.time()
    fn = {"anneal": train_anneal, "sbpi": train_sbpi, "ste": train_ste}[job.get("method", "ste")]
    r = fn(X, y, sizes, K, seed=seed + 10 ** 6, **opts)
    r.update(job)
    r["alpha"] = P / n_weights(sizes)
    r["seconds"] = round(time.time() - t0, 2)
    return r


# ----------------------------------------------------------------------------- capacity search
def find_capacity(pool, sizes, K, method, opts, alpha0, seeds=4, factor=1.25, refine=3, log=None,
                  seed_offset=0):
    """Bracket the load at which half the runs succeed.

    Scans alpha up (or down) from alpha0 in steps of `factor` until the majority outcome changes,
    then bisects `refine` times.  Every evaluation is `seeds` runs on fresh random data.
    Returns dict(lo, hi, alpha50, table) where table maps alpha -> [successes, runs, median errors].
    """
    W = n_weights(sizes)
    table = {}

    def ok(alpha):
        P = max(2, int(round(alpha * W)))
        jobs = [dict(sizes=sizes, K=K, P=P, seed=7919 * P + s + seed_offset, method=method, **opts)
                for s in range(seeds)]             # seed_offset: other patterns and initial weights
        res = pool.map(run_one, jobs, chunksize=1)
        k = sum(r["success"] for r in res)
        table[round(P / W, 4)] = [k, seeds, float(np.median([r["errors"] for r in res])),
                                  round(float(np.mean([r["seconds"] for r in res])), 1)]
        if log:
            log(f"   {method:3s} K={K:<2d} {sizes}  alpha={P / W:.3f}  solved {k}/{seeds}"
                f"  (median errors left {table[round(P / W, 4)][2]:.0f})")
        return 2 * k >= seeds, P / W           # P / W: the load actually used (P is an integer)

    a = alpha0
    good, used = ok(a)
    if good:
        lo = used
        while True:
            a *= factor
            good, used = ok(a)
            if good:
                lo = used
            else:
                hi = used
                break
    else:
        hi = used
        while True:
            a /= factor
            good, used = ok(a)
            if good:
                lo = used
                break
            hi = used
            if a < 1e-3:
                lo = 0.0
                break
    for _ in range(refine):
        good, used = ok(float(np.sqrt(lo * hi)) if lo > 0 else hi / 2)
        if good:
            lo = used
        else:
            hi = used
    return dict(sizes=sizes, K=K, method=method, lo=lo, hi=hi, alpha50=float(np.sqrt(lo * hi)),
                table=dict(sorted(table.items())), opts=opts)


# ----------------------------------------------------------------------------- the experiment
def separable(X, y):
    """Exact test for a float single unit: is there a real w with y (X w) > 0 for all patterns?"""
    from scipy.optimize import linprog
    A = -(y[:, None] * X).astype(np.float64)
    r = linprog(np.zeros(X.shape[1]), A_ub=A, b_ub=-np.ones(len(y)), bounds=(None, None), method="highs")
    return r.status == 0


def _lp_job(a):
    P, N, seed = a
    return separable(*make_data(P, N, seed))


def float_unit_capacity(pool, N=300, seeds=20):
    """Exact capacity of a float single unit by linear programming (Cover: 2N)."""
    rows = {}
    for alpha in (1.8, 1.9, 1.95, 2.0, 2.05, 2.1, 2.2):
        P = int(round(alpha * N))
        rows[alpha] = sum(pool.map(_lp_job, [(P, N, 31 * P + s) for s in range(seeds)])) / seeds
    return rows


THEORY_UNIT = {2: 0.8331, 3: 1.1745, 4: 1.3600, 8: 1.6599, 16: 1.8220, 64: 1.9520, 256: 1.9871,
               0: 2.0}                                               # capacity_vs_precision.py

# name: (layer sizes, numbers of levels to try; 0 = float32)
NETWORKS = {"single unit":       ([1000, 1], (2, 3, 4, 8, 16, 0)),
            "one hidden layer":  ([100, 25, 1], (2, 3, 4, 8, 16, 0)),
            "two hidden layers": ([40, 40, 40, 1], (2, 3, 4, 8, 16, 0))}

# Finer grids, straight-through training only (the annealed quantiser costs K times more per step):
# how many levels does a trained network need before more levels stop helping?  65536 levels
# (16 bits) are in effect real weights confined to [-1, 1], trained with the same rule.
# K = 0 here ("floatrule") is a second control: unbounded float32 weights trained with exactly the
# straight-through rule (same loss, schedule and budget), which then is ordinary gradient descent.
NETWORKS_HIGH = {"single unit":       ([1000, 1], (64, 256, 65536, 0)),
                 "one hidden layer":  ([100, 25, 1], (64, 256, 65536, 0)),
                 "two hidden layers": ([40, 40, 40, 1], (64, 256, 65536, 0))}

# Step sizes.  The reported load of a rule is the best over the step sizes tried.  For every
# configuration the three step sizes of STEP_SIZES are run (the first is the trainer's default);
# then, as long as the best value sits at the smallest or the largest step size tried, the next
# value of GRID beyond that end is run as well, so that the optimum ends up bracketed.
GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
STEP_SIZES = {"ste": (0.01, 0.03, 0.003), "anneal": (0.03, 0.01, 0.003), "sbpi": (0.03, 0.01, 0.1),
              "float": (0.003, 0.01, 0.03), "floatrule": (0.01, 0.03, 0.003)}


def next_step_size(method, tried):
    """tried: dict step size -> load reached.  The next step size to run, or None when done."""
    for lr in STEP_SIZES[method]:
        if lr not in tried:
            return lr
    best = max(tried, key=tried.get)
    i = GRID.index(best)
    if best == min(tried) and i > 0:
        return GRID[i - 1]
    if best == max(tried) and i < len(GRID) - 1:
        return GRID[i + 1]
    return None

# load at which each search starts when nothing is known yet (it then moves up or down by itself)
START = {"single unit":       {"ste": {2: 0.45, 3: 0.65, 4: 0.85, 8: 1.1, 16: 1.4},
                               "anneal": {2: 0.66, 3: 0.95, 4: 1.15, 8: 1.3, 16: 1.45},
                               "sbpi": {2: 0.7}, "float": 1.7},
         "one hidden layer":  {"ste": {2: 0.22, 3: 0.3, 4: 0.4, 8: 0.6, 16: 1.2},
                               "anneal": {2: 0.4, 3: 0.55, 4: 0.7, 8: 0.9, 16: 1.1},
                               "float": 1.3},
         "two hidden layers": {"ste": {2: 0.1, 3: 0.14, 4: 0.18, 8: 0.45, 16: 0.6},
                               "anneal": {2: 0.15, 3: 0.22, 4: 0.3, 8: 0.45, 16: 0.5},
                               "float": 0.9}}
START["single unit"]["ste"].update({64: 1.6, 256: 1.6, 65536: 1.7})
START["one hidden layer"]["ste"].update({64: 1.5, 256: 1.8, 65536: 1.5})
START["two hidden layers"]["ste"].update({64: 1.2, 256: 1.6, 65536: 1.1})


def best_of(results):
    """For each (network, K, method): the entry with the largest capacity over the step sizes."""
    best = {}
    for r in results:
        k = (r["network"], r["K"], r["method"])
        if k not in best or r["alpha50"] > best[k]["alpha50"]:
            best[k] = r
    return best


def main():
    import json
    from multiprocessing import Pool
    quick = "quick" in sys.argv[1:]
    high = "highK" in sys.argv[1:]
    networks = NETWORKS_HIGH if high else NETWORKS
    epochs = 300 if quick else 1000
    seeds = 4
    refine = 2 if quick else 3
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "train_capacity_quick.json" if quick else
                            "train_capacity_highK.json" if high else "train_capacity_results.json")
    results = []
    if "resume" in sys.argv[1:] and os.path.exists(out_path):        # keep what an earlier run finished
        with open(out_path) as f:
            results = json.load(f)["results"]
    for r in results:                                                # entries written before the step-size sweep
        r.setdefault("lr", STEP_SIZES[r["method"]][0])
    t00 = time.time()

    def log(msg):
        print(msg, flush=True)

    deadline = None                       # "until=HH:MM": start no new configuration after that time
    for a in sys.argv[1:]:
        if a.startswith("until="):
            deadline = a[6:]

    def late():
        return deadline is not None and time.strftime("%H:%M") >= deadline

    with Pool(4) as pool:
        fu = float_unit_capacity(pool, N=100 if quick else 300)
        log("float single unit, exact (linear programming): fraction of random problems solvable")
        log("   " + "   ".join(f"alpha={a}: {v:.2f}" for a, v in fu.items()))
        configs = []
        for name, (sizes, levels) in networks.items():
            for K in levels:
                methods = (["floatrule"] if (K == 0 and high) else ["float"] if K == 0 else ["ste"] if high else
                           ["ste", "anneal"] + (["sbpi"] if (K == 2 and len(sizes) == 2) else []))
                configs += [(name, sizes, K, method) for method in methods]
        # Phase 1: everything except ordinary float32 training, to the end of the step-size search;
        # phase 2: ordinary float32 training (the slowest runs, and only a reference).
        for phase in (1, 2):
            todo = [c for c in configs if (c[3] == "float") == (phase == 2)]
            for rnd in range(len(GRID) + 3):       # round 0: default step sizes, 1-2: the other two, then bracketing
                ran = False
                for name, sizes, K, method in todo:
                    if late():
                        break
                    tried = {r["lr"]: r["alpha50"] for r in results if (r["network"], r["K"], r["method"]) == (name, K, method)}
                    if rnd < 3 and STEP_SIZES[method][rnd] in tried:
                        continue
                    lr = STEP_SIZES[method][rnd] if rnd < 3 else next_step_size(method, tried)
                    if lr is None:
                        continue
                    W = n_weights(sizes)
                    a0 = max(tried.values()) if tried else (START[name]["float"] if K == 0 else START[name][method][K])
                    if method == "float":           # ordinary training of float32 weights, logistic loss
                        m, opts = "ste", dict(epochs=3 * epochs, lr=lr, loss="logistic", lr_decay=False)
                    elif method == "floatrule":     # float32 weights, the straight-through rule and budget
                        m, opts = "ste", dict(epochs=epochs, lr=lr)
                    else:
                        m, opts = method, dict(epochs=epochs, lr=lr)
                    t0 = time.time()
                    log(f"{name} {sizes} ({W} weights), {'float32' if K == 0 else str(K) + ' levels'}, {method}, step size {lr}")
                    r = find_capacity(pool, sizes, K, m, opts, a0, seeds=seeds, refine=refine, log=log)
                    r.update(network=name, method=method, lr=lr, weights=W, bits=(32.0 if K == 0 else float(np.log2(K))),
                             minutes=round((time.time() - t0) / 60, 1))
                    results.append(r)
                    ran = True
                    log(f"   => capacity {r['alpha50']:.3f} bits per weight  [{r['lo']:.3f}, {r['hi']:.3f}]"
                        f"   = {r['alpha50'] / r['bits']:.3f} per bit of precision   ({r['minutes']} min)")
                    with open(out_path, "w") as f:
                        json.dump(dict(float_unit_exact=fu, epochs=epochs, seeds=seeds, results=results), f, indent=1)
                if late():
                    log(f"stopped at the time limit {deadline}; unfinished step sizes can be completed with 'resume'")
                    break
                if rnd >= 3 and not ran:
                    break
            if late():
                break
    log(f"\ntotal {(time.time() - t00) / 60:.0f} min; results in {out_path}\n")
    log("capacity = bits stored per weight at which half the runs reach zero errors (best over the step sizes tried);")
    log("theory = single unit, N -> infinity")
    log(f"{'network':18s} {'weights':>7s} {'precision':>10s} {'method':>7s} {'capacity':>9s} {'bracket':>16s} {'per bit':>8s} {'theory':>7s}   by step size")
    order = list(NETWORKS)
    for r in sorted(best_of(results).values(), key=lambda r: (order.index(r["network"]), r["bits"], r["method"])):
        prec = "float32" if r["K"] == 0 else f"{r['bits']:.2f} bit"
        th = f"{THEORY_UNIT[r['K']]:.3f}" if (r["network"] == "single unit" and r["K"] in THEORY_UNIT) else ""
        every = sorted((q["lr"], q["alpha50"]) for q in results
                       if (q["network"], q["K"], q["method"]) == (r["network"], r["K"], r["method"]))
        log(f"{r['network']:18s} {r['weights']:7d} {prec:>10s} {r['method']:>7s} {r['alpha50']:9.3f} "
            f"{'[%.3f, %.3f]' % (r['lo'], r['hi']):>16s} {r['alpha50'] / r['bits']:8.3f} {th:>7s}   "
            + "  ".join(f"{lr:g}: {a:.3f}" for lr, a in every))


if __name__ == "__main__":
    main()
