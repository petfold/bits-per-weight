"""
Turn the raw results in ../results and ../train_capacity_results.json into the data files and
table rows used by capacity_note.tex, so that no number in a figure or table is typed by hand.

Run from anywhere:  python3 paper/make_data.py
(the theory curves in data/volume_bound.dat, uniform.dat, sparse.dat, integer.dat are written by
 ../rate_capacity.py)
"""
import json
import os
import re
from math import comb, log2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

THEORY = {2: 0.8331, 3: 1.1745, 4: 1.3600, 8: 1.6599, 16: 1.8220, 32: 1.9074, 64: 1.9520,
          256: 1.9871}                                                  # rate_capacity.py


def write(name, text):
    with open(os.path.join(DATA, name), "w") as f:
        f.write(text)
    print("wrote", name)


# ------------------------------------------------------------------ theory tables
import sys
sys.path.insert(0, ROOT)
import numpy as np
import rate_capacity as rc


def read_dat(name):
    lines = open(os.path.join(DATA, name)).read().split("\n")
    head = lines[0].split()
    return [dict(zip(head, map(float, l.split()))) for l in lines[1:] if l.strip()]


lines = []
for R in [0.1, 0.25, 0.5, 1, np.log2(3), 2, 3, 4, 5, 6, 8]:
    a = rc.volume_bound(R)
    name = "$\\log_2 3$" if abs(R - np.log2(3)) < 1e-9 else f"{R:g}"
    lines.append(f"{name} & {a:.4f} & {a / R:.3f} & {a / 2:.3f} \\\\")
write("tab_bound.tex", "\n".join(lines) + "\n")

lines = []
for r in read_dat("uniform.dat"):
    if int(r["K"]) in (2, 3, 4, 8, 16, 32, 64, 256):
        lines.append(f"{int(r['K'])} & {r['bits']:.2f} & {r['alpha']:.4f} & {r['eff']:.3f} & {100 * r['alpha'] / r['bound']:.1f} & {r['loss']:.3f} & {r['losscoding']:.3f} & {r['lossrange']:.3f} \\\\")
write("tab_uniform.tex", "\n".join(lines) + "\n")

lines = []
for r in read_dat("integer.dat"):
    if r["Q"] in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0):
        loss = f"{r['loss']:.4f}" if r["loss"] > 5e-5 else "$<10^{-4}$"
        lines.append(f"{r['Q']:g} & {r['bits']:.3f} & {r['alpha']:.4f} & {r['eff']:.3f} & {100 * r['alpha'] / r['bound']:.2f} & {loss} \\\\")
write("tab_integer.tex", "\n".join(lines) + "\n")

# ------------------------------------------------------------------ exhaustive search, dense levels
rows = []
pat = re.compile(r"^(\[.*?\]|\(.*?\))\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
for line in open(os.path.join(ROOT, "results", "exact_capacity.txt")):
    m = pat.match(line)
    if m:
        rows.append(dict(arch=m.group(1), K=int(m.group(2)), W=int(m.group(3)), bits=float(m.group(4)),
                         p50=float(m.group(6)), mean=float(m.group(7)), sem=float(m.group(8)),
                         perw=float(m.group(9)), perbit=float(m.group(10))))
exact = {(r["arch"], r["K"]): r for r in rows}
unit = [r for r in rows if re.fullmatch(r"\[\d+, 1\]", r["arch"])]

# single units: one file per number of levels (for the figure), rate = log2 K
txt = "K N bits rate p50 perweight perbit theory\n"
for r in unit:
    txt += f"{r['K']} {r['W']} {r['bits']:.2f} {log2(r['K']):.4f} {r['p50']:.2f} {r['perw']:.3f} {r['perbit']:.3f} {THEORY[r['K']]:.4f}\n"
write("exact_unit.dat", txt)
txt = "K N bits rate p50 perweight perbit\n"
for K, N in [(2, 24), (3, 15), (4, 12), (8, 8), (16, 6)]:
    r = exact[(f"[{N}, 1]", K)]
    txt += f"{K} {N} {r['bits']:.2f} {log2(K):.4f} {r['p50']:.2f} {r['perw']:.3f} {r['perbit']:.3f}\n"
write("exact_budget.dat", txt)

# table: capacity per weight of tiny single units, by number of levels
lines = []
for N in (6, 8, 12):
    cells = []
    for K in (2, 3, 4, 8, 16):
        r = exact.get((f"[{N}, 1]", K))
        cells.append(f"{r['perw']:.3f}" if r else "--")
    lines.append(f"exhaustive search, $N={N}$ & " + " & ".join(cells) + " & 2 \\\\")
lines.append("theory, $N\\to\\infty$ & " + " & ".join(f"{THEORY[K]:.3f}" for K in (2, 3, 4, 8, 16)) + " & 2 \\\\")
write("tab_exact_levels.tex", "\n".join(lines) + "\n")

# table: the same 24 bits of weight memory spent in different ways
lines = []
for K, N, name in [(2, 24, "1"), (3, 15, "1.58"), (4, 12, "2"), (8, 8, "3"), (16, 6, "4")]:
    r = exact[(f"[{N}, 1]", K)]
    lines.append(f"{N} & {K} & {name} & {r['bits']:.1f} & {r['p50']:.2f} & {r['perbit']:.3f} & {THEORY[K] / log2(K):.3f} \\\\")
write("tab_exact_budget.tex", "\n".join(lines) + "\n")

# table: architectures with 24 one-bit weights (larger paired run for four of them)
paired = {}
for line in open(os.path.join(ROOT, "results", "exact_paired.txt")):
    m = re.match(r"^(\[.*?\]|\(.*?\)) capacity \(50% point\) ([\d.]+)\s+per weight ([\d.]+)", line)
    if m:
        paired[m.group(1).replace("'", "")] = (float(m.group(2)), float(m.group(3)))
diff = {}
for line in open(os.path.join(ROOT, "results", "exact_paired.txt")):
    m = re.match(r"^(\(.*?\)) minus single unit: mean difference ([+\-\d.]+) \+- ([\d.]+)", line)
    if m:
        diff[m.group(1).replace("'", "")] = (float(m.group(2)), float(m.group(3)))
lines = []
for key, name, th in [("[24, 1]", "single unit, 24 inputs", "0.833"),
                      ("(tree, 3, 8)", "committee machine, $3\\times 8$ inputs", "0.92"),
                      ("(parity, 3, 8)", "parity machine, $3\\times 8$ inputs", "1"),
                      ("(parity, 2, 12)", "parity machine, $2\\times 12$ inputs", "1")]:
    p50, perw = paired[key]
    d = f"${diff[key][0]:+.2f}\\pm{diff[key][1]:.2f}$" if key in diff else "--"
    lines.append(f"{name} & {p50:.2f} & {perw:.3f} & {d} & {th} \\\\")
lines.append("\\midrule")
for key, name in [("[11, 2, 1]", "ReLU, 11--2--1"), ("[7, 3, 1]", "ReLU, 7--3--1"), ("[5, 4, 1]", "ReLU, 5--4--1"),
                  ("[3, 6, 1]", "ReLU, 3--6--1"), ("[4, 3, 3, 1]", "ReLU, 4--3--3--1")]:
    r = exact[(key, 2)]
    lines.append(f"{name} & {r['p50']:.2f} & {r['perw']:.3f} & -- & -- \\\\")
write("tab_exact_arch.tex", "\n".join(lines) + "\n")

# ------------------------------------------------------------------ exhaustive search, sparse ternary
txt = "N k bits rate p50 eff\n"
lines = []
for line in open(os.path.join(ROOT, "results", "exact_sparse.txt")):
    m = re.match(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
    if m:
        N, k = int(m.group(1)), int(m.group(2))
        B, rate, p50, eff = float(m.group(4)), float(m.group(5)), float(m.group(6)), float(m.group(9))
        txt += f"{N} {k} {B:.2f} {rate:.3f} {p50:.2f} {eff:.3f}\n"
        if (N, k) in [(28, 6), (36, 5), (60, 4), (160, 3)]:
            lines.append(f"{N} & {k} & {rate:.2f} & {B:.1f} & {p50:.2f} & {eff:.3f} \\\\")
write("exact_sparse.dat", txt)
r = exact[("[24, 1]", 2)]
lines = [f"24 & 24 & 1.00 & 24.0 & {paired['[24, 1]'][0]:.2f} & {paired['[24, 1]'][1]:.3f} \\\\"] + lines
write("tab_exact_sparse.tex", "\n".join(lines) + "\n")

# ------------------------------------------------------------------ trained networks
d = json.load(open(os.path.join(ROOT, "train_capacity_results.json")))
DEFAULT_LR = {"ste": 0.01, "anneal": 0.03, "sbpi": 0.03, "float": 0.003, "floatrule": 0.01}
allres = d["results"]
high_path = os.path.join(ROOT, "train_capacity_highK.json")     # 64 and 256 levels, straight-through only
if os.path.exists(high_path):
    allres = allres + json.load(open(high_path))["results"]
for r in allres:
    r.setdefault("lr", DEFAULT_LR[r["method"]])
res = {}                                   # best over the step sizes tried
for r in allres:
    k = (r["network"], r["K"], r["method"])
    if k not in res or r["alpha50"] > res[k]["alpha50"]:
        res[k] = r
bylr = {(r["network"], r["K"], r["method"], r["lr"]): r["alpha50"] for r in allres}
nets = [("single unit", "unit"), ("one hidden layer", "h1"), ("two hidden layers", "h2")]
nan = float("nan")
RULES = ("ste", "anneal", "sbpi")


def klabel(K):
    return "$2^{16}$" if K == 65536 else str(K)


# Repeat measurements (train_replicates.py): the best entry of every network and precision, measured
# again with other random patterns.  The repeat does not depend on the data on which the rule and
# the step size were chosen, so it is free of the bias of picking the best of several noisy values.
rep_path = os.path.join(ROOT, "results", "replicates.json")
rep = {}
rep_ord = {}                               # repeats of the ordinary training of float32 weights
if os.path.exists(rep_path):
    for r in json.load(open(rep_path)):
        if r["method"] == "float":
            rep_ord[r["network"]] = r
        else:
            rep[(r["network"], r["K"])] = r


def first_best(net, K):
    """best first measurement: over the rules for K levels; the straight-through rule for float32 (K = 0)"""
    if K == 0:
        return res[(net, 0, "floatrule")]
    return max((res[(net, K, m)] for m in RULES if (net, K, m) in res), key=lambda r: r["alpha50"])


NEED = sorted({(n, k) for (n, k, m) in res if m in RULES or m == "floatrule"})
for k, r in rep.items():                   # every repeat must belong to the entry that is the best now
    b = first_best(*k)
    assert (r["method"], r["lr"]) == (b["method"], b["lr"]) and abs(r["reference"] - b["alpha50"]) < 1e-9, k
REPEATS = len(rep) > 0 and all(k in rep for k in NEED)
if not REPEATS and os.environ.get("FORCE_REPEATS"):        # layout tests only
    print("WARNING: FORCE_REPEATS set - missing repeats replaced by first measurements")
    for k in NEED:
        rep.setdefault(k, dict(first_best(*k), reference=first_best(*k)["alpha50"]))
    REPEATS = True
print("repeat measurements:", len([k for k in NEED if k in rep]), "of", len(NEED), "- used as the quoted loads:", REPEATS)


for net_, r in rep_ord.items():            # each belongs to the best step size of ordinary training
    b = res[(net_, 0, "float")]
    assert r["lr"] == b["lr"] and abs(r["reference"] - b["alpha50"]) < 1e-9, net_
ORDINARY = REPEATS and all((n, 0, "float") in res and n in rep_ord for n in ("single unit", "one hidden layer", "two hidden layers"))
print("ordinary training repeated for", sorted(rep_ord), "- used as the quoted loads:", ORDINARY)


def ordinary(net):
    """Load of ordinarily trained float32 weights as quoted: the repeat if all three networks have one."""
    return rep_ord[net]["alpha50"] if ORDINARY else res[(net, 0, "float")]["alpha50"]


def load(net, K):
    """The load quoted in the text and plotted: the repeat if every entry has one, else the best first measurement."""
    return rep[(net, K)]["alpha50"] if REPEATS else first_best(net, K)["alpha50"]


for net, tag in nets:
    Ks = sorted({k for (n, k, m) in res if n == net and k > 0})
    txt = "K bits ste anneal sbpi best theory load\n"
    for K in Ks:
        v = {m: res[(net, K, m)]["alpha50"] if (net, K, m) in res else nan for m in RULES}
        best = max(x for x in v.values() if x == x)
        th = THEORY.get(K, nan) if net == "single unit" else nan
        txt += f"{K} {log2(K):.4f} {v['ste']:.4f} {v['anneal']:.4f} {v['sbpi']:.4f} {best:.4f} {th:.4f} {load(net, K):.4f}\n"
    write(f"trained_{tag}.dat", txt)
    # 32-bit floating-point weights: the straight-through rule without rounding, and ordinary training
    fr = load(net, 0) if (net, 0, "floatrule") in res else nan
    fo = ordinary(net) if (net, 0, "float") in res else nan
    write(f"trained_float_{tag}.dat", f"bits rule ordinary\n32 {fr:.4f} {fo:.4f}\n")

lines = []
for net, tag in nets:
    Ks = sorted({k for (n, k, m) in res if n == net and k > 0})
    first_key = next(k for k in res if k[0] == net)
    sizes = "--".join(str(x) for x in res[first_key]["sizes"])
    for i, K in enumerate(Ks):
        def cell(m):
            return f"{res[(net, K, m)]['alpha50']:.3f}" if (net, K, m) in res else "--"
        th = f"{THEORY[K]:.3f}" if (net == "single unit" and K in THEORY) else "--"
        first = net if i == 0 else f"({sizes})" if i == 1 else ""
        again = f"{rep[(net, K)]['alpha50']:.3f} & " if REPEATS else ""
        lines.append(f"{first} & {klabel(K)} & {log2(K):.2f} & {cell('ste')} & {cell('anneal')} & {cell('sbpi')} & {again}{th} & {load(net, K) / log2(K):.3f} \\\\")
    th = "2" if net == "single unit" else "--"
    if (net, 0, "floatrule") in res:
        fl = res[(net, 0, "floatrule")]["alpha50"]
        again = f"{rep[(net, 0)]['alpha50']:.3f} & " if REPEATS else ""
        lines.append(f" & float & 32 & {fl:.3f} & -- & -- & {again}{th} & {load(net, 0) / 32:.3f} \\\\")
    if (net, 0, "float") in res:
        fl = res[(net, 0, "float")]["alpha50"]
        again = (f"{rep_ord[net]['alpha50']:.3f} & " if ORDINARY else "-- & ") if REPEATS else ""
        lines.append(f" & float & 32 & \\multicolumn{{3}}{{c}}{{{fl:.3f} (ordinary training)}} & {again}{th} & {ordinary(net) / 32:.3f} \\\\")
    lines.append("\\midrule")
write("tab_trained.tex", "\n".join(lines[:-1]) + "\n")

# appendix: the load reached at each step size
GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
NOT_BRACKETED = []          # configurations whose best step size is at the end of the range tried


def lr_cells(net, K, m):
    """Cells for the step sizes of GRID (best in bold) and a mark if the best is at an end of the range tried."""
    vals = [bylr.get((net, K, m, lr)) for lr in GRID]
    idx = [i for i, v in enumerate(vals) if v is not None]
    if not idx:
        return None, ""
    top = max(vals[i] for i in idx)
    itop = [i for i in idx if vals[i] == top]
    open_end = (itop[0] == idx[0] and idx[0] > 0 and len(itop) == 1) or (itop[-1] == idx[-1] and idx[-1] < len(GRID) - 1 and len(itop) == 1)
    if open_end:
        NOT_BRACKETED.append((net, K, m))
    cells = ["" if v is None else (f"\\textbf{{{v:.3f}}}" if v == top else f"{v:.3f}") for v in vals]
    return cells, ("$^\\ast$" if open_end else "")


def step_rows(net, entries):
    """entries: list of (label of the row, K, method)."""
    rows, first = [], True
    for label, K, m in entries:
        cells, mark = lr_cells(net, K, m)
        if cells is None:
            continue
        rows.append(f"{net if first else ''} & {label}{mark} & " + " & ".join(cells) + " \\\\")
        first = False
    return rows


lines = []
for net, tag in nets:
    Ks = sorted({k for (n, k, m) in res if n == net and k > 0 and m == "ste"})
    rows = step_rows(net, [(klabel(K), K, "ste") for K in Ks] + [("float", 0, "floatrule")])
    lines += rows + ["\\midrule"]
write("tab_steps_ste.tex", "\n".join(lines[:-1]) + "\n")

lines = []
for net, tag in nets:
    Ks = sorted({k for (n, k, m) in res if n == net and k > 0 and m == "anneal"})
    rows = step_rows(net, [(klabel(K), K, "anneal") for K in Ks])
    lines += rows + ["\\midrule"]
write("tab_steps_anneal.tex", "\n".join(lines[:-1]) + "\n")

lines = step_rows("single unit", [("reinforcement rule, $K=2$", 2, "sbpi")])
for net, tag in nets:
    cells, mark = lr_cells(net, 0, "float")
    if cells is not None:
        lines.append(f"{net} & ordinary training, float{mark} & " + " & ".join(cells) + " \\\\")
write("tab_steps_other.tex", "\n".join(lines) + "\n")
print("best step size at an end of the range tried:", NOT_BRACKETED)

# numbers quoted in the text of the training section, as LaTeX macros
def best_at(net, K):
    return load(net, K)


mac = {}
unitK = sorted(k for (n, k, m) in res if n == "single unit" and 0 < k <= 16 and m == "ste")
frac = [100 * best_at("single unit", K) / THEORY[K] for K in unitK]
mac["nUnitFracLo"], mac["nUnitFracHi"] = f"{min(frac):.0f}", f"{max(frac):.0f}"
stefrac = [100 * res[("single unit", K, "ste")]["alpha50"] / THEORY[K] for K in unitK]
mac["nUnitSteFracLo"], mac["nUnitSteFracHi"] = f"{min(stefrac):.0f}", f"{max(stefrac):.0f}"
mac["nUnitBits"] = ", ".join(f"${best_at('single unit', K) / log2(K):.2f}$" for K in unitK)
mac["nUnitTheoryBits"] = ", ".join(f"${THEORY[K] / log2(K):.2f}$" for K in unitK)
mac["nUnitLevels"] = ", ".join(str(K) for K in unitK)
for net, tag in (("one hidden layer", "Hone"), ("two hidden layers", "Htwo")):
    Ks = sorted(k for (n, k, m) in res if n == net and 0 < k <= 16 and m == "ste")
    eff = [best_at(net, K) / log2(K) for K in Ks]
    mac[f"n{tag}BitLo"], mac[f"n{tag}BitHi"] = f"{min(eff):.2f}", f"{max(eff):.2f}"
    mac[f"n{tag}Bits"] = ", ".join(f"${e:.2f}$" for e in eff)
    mac[f"n{tag}Levels"] = ", ".join(str(K) for K in Ks)
    if (net, 0, "float") in res:
        fl = ordinary(net)
        mac[f"nFloat{tag}"] = f"{fl:.2f}"
        mac[f"n{tag}TopOverFloat"] = f"{100 * best_at(net, max(Ks)) / fl:.0f}"
        mac[f"n{tag}TwoOverFloat"] = f"{100 * best_at(net, 2) / fl:.0f}"
        mac[f"n{tag}Top"] = str(max(Ks))
mac["nOrdinaryNote"] = "" if ORDINARY else " (not repeated)"
if ("single unit", 0, "float") in res:
    fl = ordinary("single unit")
    mac["nFloatUnit"] = f"{fl:.2f}"
    mac["nFloatUnitFrac"] = f"{100 * fl / 2:.0f}"
    mac["nUnitTopOverFloat"] = f"{100 * best_at('single unit', max(unitK)) / fl:.0f}"
    mac["nUnitTwoOverFloat"] = f"{100 * best_at('single unit', 2) / fl:.0f}"
    mac["nUnitTop"] = str(max(unitK))
# finer grids (straight-through only): load relative to the float32 network, and per bit
for net, tag in (("single unit", "Unit"), ("one hidden layer", "Hone"), ("two hidden layers", "Htwo")):
    for K, kn in ((64, "SixtyFour"), (256, "TwoFiftySix")):
        if (net, K, "ste") in res and (net, 0, "float") in res:
            a = load(net, K)
            mac[f"n{tag}{kn}"] = f"{a:.2f}"
            mac[f"n{tag}{kn}OverFloat"] = f"{100 * a / ordinary(net):.0f}"
            mac[f"n{tag}{kn}Bit"] = f"{a / log2(K):.2f}"
for net, tag in (("single unit", "Unit"), ("one hidden layer", "Hone"), ("two hidden layers", "Htwo")):
    if (net, 65536, "ste") in res:
        mac[f"n{tag}Bounded"] = f"{load(net, 65536):.2f}"
    if (net, 0, "floatrule") in res:
        mac[f"n{tag}FloatRule"] = f"{load(net, 0):.2f}"
# every load of the main table as a macro: \n<Net>K<Levels> (bits per weight), ...Bit (per bit of
# weight), ...OverRule (per cent of the load of unbounded float weights under the same rule)
KNAMES = {2: "Two", 3: "Three", 4: "Four", 8: "Eight", 16: "Sixteen", 64: "SixtyFour", 256: "TwoFiftySix", 65536: "Fine"}
for net, tag in (("single unit", "Unit"), ("one hidden layer", "Hone"), ("two hidden layers", "Htwo")):
    rule = load(net, 0) if (net, 0, "floatrule") in res else None
    for K, kn in KNAMES.items():
        if any((net, K, m) in res for m in RULES):
            a = best_at(net, K)
            mac[f"n{tag}K{kn}"] = f"{a:.2f}"
            mac[f"n{tag}K{kn}Bit"] = f"{a / log2(K):.2f}"
            if rule:
                mac[f"n{tag}K{kn}OverRule"] = f"{100 * a / rule:.0f}"
            if net == "single unit" and K in THEORY:
                mac[f"n{tag}K{kn}Frac"] = f"{100 * a / THEORY[K]:.0f}"
    if rule and (net, 0, "float") in res:
        mac[f"n{tag}RuleOverFloat"] = f"{100 * rule / ordinary(net):.0f}"
# single unit, 16 levels and more: trained load as a fraction of the capacity (2 for 2^16 levels and for float)
fine = [100 * best_at("single unit", K) / THEORY.get(K, 2.0) for K in (16, 64, 256, 65536) if ("single unit", K, "ste") in res]
if ("single unit", 0, "floatrule") in res:
    fine.append(100 * load("single unit", 0) / 2.0)
if fine:
    mac["nUnitFineFracLo"], mac["nUnitFineFracHi"] = f"{min(fine):.0f}", f"{max(fine):.0f}"
# repeats against first measurements: differences in per cent, by network
for net, tag in (("single unit", "Unit"), ("one hidden layer", "Hone"), ("two hidden layers", "Htwo")):
    dd = [100 * (r["alpha50"] / r["reference"] - 1) for (n, k), r in rep.items() if n == net]
    if ORDINARY:
        dd.append(100 * (rep_ord[net]["alpha50"] / rep_ord[net]["reference"] - 1))
    if dd:
        def signed(x):
            return "$0$" if round(x) == 0 else f"${round(x):+d}$"
        mac[f"nRep{tag}Lo"], mac[f"nRep{tag}Hi"] = signed(min(dd)), signed(max(dd))
        mac[f"nRep{tag}Mean"] = signed(sum(dd) / len(dd))
        mac[f"nRep{tag}MeanAbs"] = f"{sum(abs(x) for x in dd) / len(dd):.0f}"
        mac[f"nRep{tag}Lower"] = str(sum(1 for x in dd if x < -0.05))
        mac[f"nRep{tag}Higher"] = str(sum(1 for x in dd if x > 0.05))
        mac[f"nRep{tag}Count"] = str(len(dd))

def both(sizes, K, method, lr, first):
    """The measurements of the main experiment for a configuration: the first, and the repeat if it has one."""
    net = {2: "single unit", 3: "one hidden layer", 4: "two hidden layers"}[len(sizes)]
    r = rep.get((net, K))
    m = "floatrule" if (K == 0 and method == "ste") else method
    if r is not None and r["method"] == m and abs(r["lr"] - lr) < 1e-12 and abs(r["reference"] - first) < 1e-9:
        return f"{first:.3f}, {r['alpha50']:.3f}"
    return f"{first:.3f}"


# appendix: training budget and network size
sens_path = os.path.join(ROOT, "results", "sensitivity.json")
if os.path.exists(sens_path):
    lines = []
    for r in json.load(open(sens_path)):
        main = both(r["sizes"], r["K"], r["method"], r["lr"], r["reference"])
        lines.append(f"{r['label']} & {r['K']} & {r['rule']} & {r['lr']:g} & {r['epochs']} & {main} & {r['alpha50']:.3f} \\\\")
    write("tab_sensitivity.tex", "\n".join(lines) + "\n")
else:
    write("tab_sensitivity.tex", "\\multicolumn{7}{c}{(not yet run)} \\\\\n")
# appendix: controls (train_controls.py)
ctrl_path = os.path.join(ROOT, "results", "controls.json")
if os.path.exists(ctrl_path):
    lines = []
    ctl_gain, ctl_long = [], {}
    order = [n for n, _ in nets]
    rows = json.load(open(ctrl_path))
    for r in rows:
        r.setdefault("recipe", "logistic")
        r.setdefault("reference", r.get("float_reference"))
    for r in sorted(rows, key=lambda r: (r["recipe"] != "logistic", order.index(r["network"]), r["K"] == 0)):
        wts = "float" if r["K"] == 0 else f"{r['K']} levels"
        if r["recipe"] == "logistic":
            what, cmp_ = "logistic loss, constant step", "float, same recipe"
        else:
            what, cmp_ = "hinge loss, as in Table~\\ref{tab:trained}", "1000 epochs"
        ref = f"{r['reference']:.3f}" if r.get("reference") else "--"
        if r["recipe"] != "logistic" and r.get("reference"):
            ref = both(r["sizes"], r["K"], r["method"], r["lr"], r["reference"])
            # macros for the text: the long run, the two short measurements, and the change
            tag = {"one hidden layer": "Hone", "two hidden layers": "Htwo", "single unit": "Unit"}[r["network"]]
            kind = "Grid" if r["K"] > 0 else "Float"
            short = [r["reference"]]
            if "," in ref:
                short.append(rep[(r["network"], r["K"])]["alpha50"])
            mac[f"nCtl{tag}{kind}Long"] = f"{r['alpha50']:.2f}"
            mac[f"nCtl{tag}{kind}Short"] = " and ".join(f"{x:.2f}" for x in short)
            ctl_gain.append(100 * (r["alpha50"] / (sum(short) / len(short)) - 1))
            ctl_long[(tag, kind)] = r["alpha50"]
        lines.append(f"{r['network']} & {wts} & {what} & {r['lr']:g} & {r['alpha50']:.3f} & {cmp_}: {ref} \\\\")
    write("tab_controls.tex", "\n".join(lines) + "\n")
    if ctl_gain:
        mac["nCtlGainLo"] = f"${round(min(ctl_gain)):+d}$"
        mac["nCtlGainHi"] = f"${round(max(ctl_gain)):+d}$"
    for (net, tag) in (("one hidden layer", "Hone"), ("two hidden layers", "Htwo")):
        if (tag, "Grid") in ctl_long and (tag, "Float") in ctl_long:
            mac[f"nCtl{tag}RatioLong"] = f"{100 * ctl_long[(tag, 'Grid')] / ctl_long[(tag, 'Float')]:.0f}"
            mac[f"nCtl{tag}RatioShort"] = f"{100 * load(net, 256) / load(net, 0):.0f}"
else:
    write("tab_controls.tex", "\\multicolumn{6}{c}{(not yet run)} \\\\\n")
# a plain-text summary of the quoted loads, for the README
if REPEATS:
    cols = [2, 3, 4, 8, 16, 64, 256, 65536, 0]
    head = "| bits per weight | 1 | 1.58 | 2 | 3 | 4 | 6 | 8 | 16 | float32, same rule | float32, ordinary |"
    rows = [head, "|" + "---|" * 11]
    for net, name in (("single unit", "single unit, N = 1000"), ("one hidden layer", "ReLU 100-25-1"),
                      ("two hidden layers", "ReLU 40-40-40-1")):
        vals = [f"{load(net, K):.2f}" for K in cols] + [f"{ordinary(net):.2f}"]
        rows.append(f"| {name} | " + " | ".join(vals) + " |")
        if net == "single unit":
            th = [f"{THEORY[K]:.2f}" if K in THEORY else "2" for K in cols] + ["2"]
            rows.append("| ... its capacity (theory) | " + " | ".join(th) + " |")
    rows.append("")
    rows.append("Stored bits per bit of weight (the same loads divided by the bits per weight):")
    rows.append("")
    rows.append("| bits per weight | 1 | 1.58 | 2 | 3 | 4 | 6 | 8 | 16 |")
    rows.append("|" + "---|" * 9)
    for net, name in (("single unit", "single unit, N = 1000"), ("one hidden layer", "ReLU 100-25-1"),
                      ("two hidden layers", "ReLU 40-40-40-1")):
        rows.append(f"| {name} | " + " | ".join(f"{load(net, K) / log2(K):.2f}" for K in cols[:-1]) + " |")
        if net == "single unit":
            rows.append("| ... theory | " + " | ".join(f"{THEORY[K] / log2(K):.2f}" if K in THEORY else "<0.13" for K in cols[:-1]) + " |")
    with open(os.path.join(ROOT, "results", "trained_loads.md"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print("wrote results/trained_loads.md")
for net_, r in rep_ord.items():
    print(f"  repeat {net_:18s} ordinary float      step {r['lr']:<7g} first {r['reference']:.3f}  repeat {r['alpha50']:.3f}"
          f"  {100 * (r['alpha50'] / r['reference'] - 1):+5.1f}%")
# the repeat measurements, one line each (they are in the main table; this is a log)
for (net, K), r in sorted(rep.items()):
    print(f"  repeat {net:18s} K={K:<6d} {r['method']:9s} step {r['lr']:<7g} first {r['reference']:.3f}  repeat {r['alpha50']:.3f}"
          f"  {100 * (r['alpha50'] / r['reference'] - 1):+5.1f}%")
print("float single unit, exact (LP):", d.get("float_unit_exact"))
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(mac.items())))
