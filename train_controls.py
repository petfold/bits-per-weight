"""
Two controls for the comparison between quantised and floating-point networks in train_capacity.py.

"logistic"  The recipe called "ordinary training" there (logistic loss, Adam with a constant step
            size, 3000 epochs) applied to weights on a grid of K levels in [-1, 1] through the
            straight-through rule.  Compared with float32 weights under the same recipe.
            (Only the first case was run: the bounded network cannot sharpen the logistic loss by
            letting its weights grow, and it stores very little.)
"longer"    The straight-through rule of the main experiment (hinge loss, decaying step size) with
            3000 epochs instead of 1000, for 256 levels and for unbounded float32 weights (K = 0).
            Compared with the same configuration at 1000 epochs.

Run after train_capacity.py and train_capacity.py highK:
    python3 train_controls.py   [resume] [until=HH:MM]
Writes results/controls.json (read by paper/make_data.py).
"""
import json
import os
import sys
import time

import train_capacity as tc

HERE = os.path.dirname(os.path.abspath(__file__))

# (network of the main experiment, layer sizes, K, step size, recipe)
CASES = [
    ("one hidden layer", [100, 25, 1], 256, 0.01, "logistic"),
    ("one hidden layer", [100, 25, 1], 256, 0.001, "longer"),
    ("one hidden layer", [100, 25, 1], 0, 0.003, "longer"),
    ("two hidden layers", [40, 40, 40, 1], 256, 0.003, "longer"),
    ("two hidden layers", [40, 40, 40, 1], 0, 0.003, "longer"),
]


def main():
    from multiprocessing import Pool
    refs = {}
    for fn in ("train_capacity_results.json", "train_capacity_highK.json"):
        with open(os.path.join(HERE, fn)) as f:
            for r in json.load(f)["results"]:
                refs[(r["network"], r["K"], r["method"], r["lr"])] = r["alpha50"]
    out_path = os.path.join(HERE, "results", "controls.json")
    out = []
    if "resume" in sys.argv[1:] and os.path.exists(out_path):
        out = json.load(open(out_path))
        for r in out:
            r.setdefault("recipe", "logistic")
            r.setdefault("reference", r.get("float_reference"))
    deadline = next((a[6:] for a in sys.argv[1:] if a.startswith("until=")), None)
    done = {(r["network"], r["K"], r["lr"], r["recipe"]) for r in out}
    t0 = time.time()
    with Pool(4) as pool:
        for net, sizes, K, lr, recipe in CASES:
            if (net, K, lr, recipe) in done:
                continue
            if deadline is not None and time.strftime("%H:%M") >= deadline:
                print(f"stopped at the time limit {deadline}", flush=True)
                break
            if recipe == "logistic":
                opts = dict(epochs=3000, lr=lr, loss="logistic", lr_decay=False)
                ref = refs.get((net, 0, "float", lr))               # float32, same recipe
            else:
                opts = dict(epochs=3000, lr=lr)
                ref = refs.get((net, K, "floatrule" if K == 0 else "ste", lr))   # the same with 1000 epochs
            t1 = time.time()
            r = tc.find_capacity(pool, sizes, K, "ste", opts, ref if ref else 1.5, seeds=4, refine=3)
            r.update(network=net, lr=lr, recipe=recipe, reference=ref, weights=tc.n_weights(sizes),
                     minutes=round((time.time() - t1) / 60, 1))
            out.append(r)
            print(f"{net:18s} K={K:<4d} {recipe:8s} step {lr:g}: {r['alpha50']:.3f}  [{r['lo']:.3f}, {r['hi']:.3f}]"
                  f"   reference {ref if ref else float('nan'):.3f}   ({r['minutes']} min)", flush=True)
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)
    print(f"total {(time.time() - t0) / 60:.0f} min; results in {out_path}")


if __name__ == "__main__":
    main()
