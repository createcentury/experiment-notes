#!/usr/bin/env python3
"""Judge for the Value Forcing ladder (see PREREG.md). Run once, after all runs finish.
Usage: python3 judge_vf.py ROOT   (ROOT = exp/ladder/ogbench; contains <method; method dirs: c51 qc value_flows vf/<env>/budget<B>/**/sd<seed>_*/eval.csv)"""
import csv, glob, itertools, os, sys

ENV = "cube-triple-play-singletask-task2-v0"
METHODS = ["c51", "qc", "value_flows", "vf"]
BUDGETS = ["10", "100"]
SEEDS = [100, 200, 300, 400]
P_STEPS = (300000, 400000, 500000)


def load(root, method, budget, seed):
    pat = os.path.join(root, method, ENV, f"budget{budget}", "**", f"sd{seed}_*", "eval.csv")
    paths = sorted(glob.glob(pat, recursive=True))
    if len(paths) != 1:
        return None, f"{len(paths)} eval.csv for {method} budget{budget} seed{seed}"
    rows = {}
    with open(paths[0]) as f:
        for r in csv.DictReader(f):
            rows[int(float(r["step"]))] = float(r["evaluation/success"])
    return rows, None


def perm_p(a, b):
    """One-sided exact permutation p-value for mean(a) - mean(b) >= observed."""
    obs = sum(a) / len(a) - sum(b) / len(b)
    pool = list(a) + list(b)
    n, k = len(pool), len(a)
    cnt = tot = 0
    for idx in itertools.combinations(range(n), k):
        s = set(idx)
        x = [pool[i] for i in s]
        y = [pool[i] for i in range(n) if i not in s]
        d = sum(x) / k - sum(y) / (n - k)
        tot += 1
        cnt += d >= obs - 1e-12
    return obs, cnt / tot


def main(root):
    P, F, missing = {}, {}, []
    for m in METHODS:
        for b in BUDGETS:
            ps, fs = [], []
            for s in SEEDS:
                rows, err = load(root, m, b, s)
                if rows is None or any(st not in rows for st in P_STEPS):
                    missing.append(err or f"{m} budget{b} seed{s}: missing step in {sorted(rows)}")
                    continue
                ps.append(sum(rows[st] for st in P_STEPS) / len(P_STEPS))
                fs.append(rows[500000])
            P[(m, b)], F[(m, b)] = ps, fs
    print("== completeness")
    n_ok = sum(len(v) for v in P.values())
    print(f"runs with step-500K record: {n_ok}/32 (H5 {'holds' if n_ok == 32 else 'does not hold'})")
    for e in missing:
        print("  missing:", e)
    print("== mean P (std over seeds), and F")
    mean = lambda x: sum(x) / len(x) if x else float("nan")
    std = lambda x: (sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) ** 0.5 if len(x) > 1 else float("nan")
    for b in BUDGETS:
        for m in METHODS:
            print(f"budget {b:>3}%  {m:<14} P {mean(P[(m,b)]):.3f} ({std(P[(m,b)]):.3f}) n={len(P[(m,b)])}  F {mean(F[(m,b)]):.3f}")
    if any(len(v) != 4 for v in P.values()):
        print("incomplete design: H1-H4 are not evaluated (see PREREG.md)")
        return
    print("== hypotheses")
    d1, p1 = perm_p(P[("vf", "10")], P[("value_flows", "10")])
    print(f"H1 10%: VF - Value Flows = {d1:+.3f}, p = {p1:.3f} -> {'holds' if d1 > 0 and p1 <= 0.05 else 'does not hold'}")
    d2, p2 = perm_p(P[("vf", "10")], P[("qc", "10")])
    print(f"H2 10%: VF - QC = {d2:+.3f}, p = {p2:.3f} -> {'holds' if d2 > 0 and p2 <= 0.05 else 'does not hold'}")
    best = max(mean(P[(m, "100")]) for m in ("c51", "qc", "value_flows"))
    v100 = mean(P[("vf", "100")])
    print(f"H3 100%: VF {v100:.3f} vs best other {best:.3f}, margin {v100 - best:+.3f} -> {'holds' if v100 >= best - 0.10 else 'does not hold'}")
    g10 = mean(P[("vf", "10")]) - mean(P[("value_flows", "10")])
    g100 = mean(P[("vf", "100")]) - mean(P[("value_flows", "100")])
    print(f"H4: VF - Value Flows at 10% {g10:+.3f}, at 100% {g100:+.3f}, difference {g10 - g100:+.3f} -> {'holds' if g10 - g100 > 0.05 else 'does not hold'}")
    print("== exploratory: VF minus each method, 10% and 100% (difference of mean P, one-sided permutation p)")
    for b in BUDGETS:
        for m in ("c51", "qc", "value_flows"):
            d, p = perm_p(P[("vf", b)], P[(m, b)])
            print(f"budget {b:>3}%  VF - {m:<12} {d:+.3f}  p = {p:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
