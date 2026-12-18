"""
How much do the trained loads of train_capacity.py depend on the training budget and on the size
of the network?  Each case repeats one configuration of the main experiment with four times the
number of epochs, or with a smaller / larger network, at the step size that was best there when
this script was started; the value of the main experiment at that same step size is recorded as
the reference.

Run after train_capacity.py:   python3 train_sensitivity.py
Writes results/sensitivity.json (read by paper/make_data.py).
"""
import json
import os
import sys
import time

import train_capacity as tc

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"ste": "straight-through", "anneal": "annealed quantiser", "sbpi": "reinforcement rule"}

# (label, layer sizes, K, rule, epochs, network of the main experiment it is compared with)
CASES = [   # ordered so that an interrupted run keeps the most informative cases
    ("single unit, $N=1000$", [1000, 1], 2, "anneal", 4000, "single unit"),
    ("single unit, $N=250$", [250, 1], 2, "anneal", 1000, "single unit"),
    ("single unit, $N=4000$", [4000, 1], 2, "anneal", 1000, "single unit"),
    ("one hidden layer, 100--25--1", [100, 25, 1], 2, "anneal", 4000, "one hidden layer"),
    ("two hidden layers, 40--40--40--1", [40, 40, 40, 1], 2, "anneal", 4000, "two hidden layers"),
    ("one hidden layer, 150--36--1", [150, 36, 1], 2, "anneal", 1000, "one hidden layer"),
    ("single unit, $N=1000$", [1000, 1], 4, "anneal", 4000, "single unit"),
    ("single unit, $N=1000$", [1000, 1], 2, "sbpi", 4000, "single unit"),
]


def main():
    from multiprocessing import Pool
    with open(os.path.join(HERE, "train_capacity_results.json")) as f:
        main_results = json.load(f)["results"]
    for r in main_results:
        r.setdefault("lr", tc.STEP_SIZES[r["method"]][0])
    best = tc.best_of(main_results)
    out_path = os.path.join(HERE, "results", "sensitivity.json")
    out = []
    if "resume" in sys.argv[1:] and os.path.exists(out_path):
        out = json.load(open(out_path))
    done = {(r["label"], r["K"], r["method"], r["epochs"]) for r in out}
    t0 = time.time()
    with Pool(4) as pool:
        for label, sizes, K, method, epochs, ref_net in CASES:
            if (label, K, method, epochs) in done:
                continue
            ref = best[(ref_net, K, method)]
            t1 = time.time()
            r = tc.find_capacity(pool, sizes, K, method, dict(epochs=epochs, lr=ref["lr"]), ref["alpha50"],
                                 seeds=4, refine=3)
            r.update(label=label, rule=NAMES[method], epochs=epochs, lr=ref["lr"], reference=ref["alpha50"],
                     weights=tc.n_weights(sizes), minutes=round((time.time() - t1) / 60, 1))
            out.append(r)
            print(f"{label:34s} K={K:<2d} {method:6s} {epochs} epochs, step {ref['lr']:g}: "
                  f"{r['alpha50']:.3f}  [{r['lo']:.3f}, {r['hi']:.3f}]   main experiment {ref['alpha50']:.3f}"
                  f"   ({r['minutes']} min)", flush=True)
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)
    print(f"total {(time.time() - t0) / 60:.0f} min; results in {out_path}")


if __name__ == "__main__":
    main()
