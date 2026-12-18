"""More sequences for the 24-weight binary networks; same pattern sequences for every architecture."""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import exact_capacity as ec
from multiprocessing import Pool

def job(a):
    return ec.critical_P(*a)[0]

if __name__ == "__main__":
    n = int(sys.argv[1])
    archs = [[24, 1], ("tree", 3, 8), ("parity", 3, 8), ("parity", 2, 12)]
    out = {}
    t0 = time.time()
    with Pool(2) as pool:
        for arch in archs:
            out[str(arch)] = np.array(pool.map(job, [(arch, 2, 1000 + s) for s in range(n)], chunksize=8))
            print(arch, "mean P* %.3f +- %.3f" % (out[str(arch)].mean(), out[str(arch)].std(ddof=1) / np.sqrt(n)), f"({time.time()-t0:.0f}s)", flush=True)
    base = out[str([24, 1])]
    for arch in archs[1:]:
        d = out[str(arch)] - base
        print(f"{arch} minus single unit: mean difference {d.mean():+.3f} +- {d.std(ddof=1)/np.sqrt(n):.3f}  (paired, {n} sequences)")
    def p50(ps):
        P = np.arange(0, ps.max() + 2); frac = np.array([(ps >= p).mean() for p in P])
        i = int(np.flatnonzero(frac >= 0.5).max()); return P[i] + (frac[i] - 0.5) / (frac[i] - frac[i + 1])
    for k, v in out.items():
        print(k, "capacity (50%% point) %.2f  per weight %.3f" % (p50(v), p50(v) / 24))
    json.dump({k: v.tolist() for k, v in out.items()}, open("/tmp/claude-1000/s/842843200280/scratchpad/exact_paired.json", "w"))
