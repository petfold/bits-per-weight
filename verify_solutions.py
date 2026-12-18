"""Independent check: a run reported as solved really ends with a K-level network with zero errors.

The weights of the network that passed the test are captured, checked to lie on the K levels, and
the errors are recounted in float64 with plain numpy.   Usage: python3 verify_solutions.py
"""
import numpy as np
import train_capacity as tc

cap = {}
orig_forward = tc.forward
def spy_forward(X, Q, scale):
    hs, s = orig_forward(X, Q, scale)
    if X.shape[0] == cap.get("P"):                       # full-data evaluation of the hard network
        if np.count_nonzero((s > 0) != (cap["y"] > 0)) == 0:
            cap["Q"] = [np.array(q, dtype=np.float64) for q in Q]
    return hs, s
tc.forward = spy_forward

def check(method, sizes, K, alpha, trial=0, **opts):
    W = tc.n_weights(sizes); P = int(round(alpha * W))
    X, y = tc.make_data(P, sizes[0], 4242 + trial)
    cap.clear(); cap.update(P=P, y=y)
    fn = {"anneal": tc.train_anneal, "sbpi": tc.train_sbpi, "ste": tc.train_ste}[method]
    r = fn(X, y, sizes, K, seed=1 + trial, **opts)
    if not r["success"]:
        print(f"{method:6s} {str(sizes):14s} K={K} alpha={alpha}: not solved ({r['errors']} errors) - nothing to verify"); return
    Q = cap["Q"]
    step = 2.0 / (K - 1)                                   # the levels are -1, -1 + step, ..., 1
    on_levels = all(np.abs(np.clip(np.rint((q + 1) / step), 0, K - 1) * step - 1 - q).max() < 1e-6 for q in Q)
    # recompute in float64, plain numpy, independent of the module's forward
    h = X.astype(np.float64)
    for l, q in enumerate(Q):
        h = h @ q / np.sqrt(sizes[l])
        if l < len(Q) - 1: h = np.maximum(h, 0)
    errors = int(np.count_nonzero((h[:, 0] > 0) != (y > 0)))
    used = sorted(set(np.rint((np.concatenate([q.ravel() for q in Q]) + 1) / step).astype(int).tolist()))
    used = [round(-1 + u * step, 4) for u in used] if K <= 16 else f"{len(used)} different ones"
    print(f"{method:6s} {str(sizes):14s} K={K} alpha={alpha}: solved in {r['epochs_used']} epochs; weights all on the {K} levels: {on_levels}; "
          f"levels used: {used}; float64 recount: {errors} errors of {P}; smallest margin {np.min(np.abs(h[:, 0])):.2e}", flush=True)

if __name__ == "__main__":
    check("anneal", [1000, 1], 2, 0.55); check("ste", [1000, 1], 2, 0.4); check("sbpi", [1000, 1], 2, 0.65)
    check("anneal", [1000, 1], 3, 0.8); check("anneal", [1000, 1], 4, 1.0); check("ste", [1000, 1], 4, 0.6)
    check("anneal", [1000, 1], 8, 1.2, lr=0.01); check("ste", [1000, 1], 16, 1.3, lr=0.03)
    check("anneal", [100, 25, 1], 2, 0.3); check("ste", [100, 25, 1], 2, 0.15); check("anneal", [100, 25, 1], 4, 0.5)
    check("ste", [100, 25, 1], 16, 1.0)
    check("anneal", [40, 40, 40, 1], 2, 0.12); check("anneal", [40, 40, 40, 1], 3, 0.15); check("ste", [40, 40, 40, 1], 16, 0.6)
    # the finer grids of the second experiment
    check("ste", [1000, 1], 64, 1.5); check("ste", [1000, 1], 65536, 1.5)
    check("ste", [100, 25, 1], 256, 1.5, lr=0.003)
    # (with trial=0 these two runs end with 6 errors and 1 error; most runs at this load succeed)
    check("ste", [40, 40, 40, 1], 64, 1.1, lr=0.003, trial=1); check("ste", [40, 40, 40, 1], 65536, 1.1, lr=0.003, trial=1)
