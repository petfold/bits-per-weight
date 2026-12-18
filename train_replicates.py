"""
How reproducible is a load measured by train_capacity.py, and how much does choosing the best
rule and step size flatter it?  For every network and precision, the best entry of the main
experiment (best rule at its best step size) is measured again with other random patterns and
initial weights, with the same budget and search procedure.  The repeat is independent of the
data on which the rule and the step size were chosen, so it is free of selection bias.  The
ordinary training of float32 weights is repeated in the same way, at its best step size.

Run after train_capacity.py and train_capacity.py highK:
    python3 train_replicates.py [resume] [until=HH:MM]
Writes results/replicates.json (read by paper/make_data.py).
"""
import json
import os
import sys
import time

import train_capacity as tc

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"ste": "straight-through", "anneal": "annealed quantiser", "sbpi": "reinforcement rule",
         "floatrule": "straight-through", "float": "ordinary training"}
SIZES = {"single unit": [1000, 1], "one hidden layer": [100, 25, 1], "two hidden layers": [40, 40, 40, 1]}


def cases(results):
    """The best (rule, step size) of every network and precision; K = 0 is float32 under the
    straight-through rule.  Networks with hidden layers first, since their loads scatter most."""
    best = {}
    for r in results:
        if r["method"] == "float":
            continue
        k = (r["network"], r["K"])
        if k not in best or r["alpha50"] > best[k]["alpha50"]:
            best[k] = r
    order = ["one hidden layer", "two hidden layers", "single unit"]
    ks = [2, 16, 256, 4, 64, 3, 8, 65536, 0]
    out = []
    for K in ks:
        for net in order[:2]:
            if (net, K) in best:
                out.append(best[(net, K)])
    for K in ks:
        if ("single unit", K) in best:
            out.append(best[("single unit", K)])
    # ordinary training of float32 weights (logistic loss, constant step size, 3000 epochs), last
    for net in ("single unit", "one hidden layer", "two hidden layers"):
        fl = [r for r in results if r["network"] == net and r["method"] == "float"]
        if fl:
            out.append(max(fl, key=lambda r: r["alpha50"]))
    return out


def main():
    from multiprocessing import Pool
    results = []
    for fn in ("train_capacity_results.json", "train_capacity_highK.json"):
        with open(os.path.join(HERE, fn)) as f:
            results += json.load(f)["results"]
    out_path = os.path.join(HERE, "results", "replicates.json")
    out = []
    if "resume" in sys.argv[1:] and os.path.exists(out_path):
        out = json.load(open(out_path))
    deadline = next((a[6:] for a in sys.argv[1:] if a.startswith("until=")), None)
    done = {(r["network"], r["K"], r["method"], r["lr"]) for r in out}
    t0 = time.time()
    with Pool(4) as pool:
        for b in cases(results):
            net, K, method, lr, ref = b["network"], b["K"], b["method"], b["lr"], b["alpha50"]
            if (net, K, method, lr) in done:
                continue
            if deadline is not None and time.strftime("%H:%M") >= deadline:
                print(f"stopped at the time limit {deadline}", flush=True)
                break
            t1 = time.time()
            if method == "float":
                opts = dict(epochs=3000, lr=lr, loss="logistic", lr_decay=False)
            else:
                opts = dict(epochs=1000, lr=lr)
            r = tc.find_capacity(pool, SIZES[net], K, "ste" if method in ("floatrule", "float") else method,
                                 opts, ref, seeds=4, refine=3, seed_offset=500_000)
            r.update(network=net, method=method, rule=NAMES[method], lr=lr, reference=ref,
                     minutes=round((time.time() - t1) / 60, 1))
            out.append(r)
            print(f"{net:18s} K={K:<5d} {method:9s} step {lr:g}: {r['alpha50']:.3f}  [{r['lo']:.3f}, {r['hi']:.3f}]"
                  f"   main experiment {ref:.3f}   ({r['minutes']} min)", flush=True)
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)
    print(f"total {(time.time() - t0) / 60:.0f} min; results in {out_path}")


if __name__ == "__main__":
    main()
