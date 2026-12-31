#!/usr/bin/env python3
"""Per-seed success (mean over steps 300K/400K/500K) for every method and data budget; reads results/**/eval.csv."""
import csv, glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ENV = "cube-triple-play-singletask-task2-v0"
M = [("c51", "C51"), ("qc", "QC"), ("value_flows", "Value Flows"), ("vf", "VF")]
def P(m, b):
    out = []
    for p in sorted(glob.glob(f"{HERE}/results/{m}/{ENV}/budget{b}/**/eval.csv", recursive=True)):
        r = {int(float(x["step"])): float(x["evaluation/success"]) for x in csv.DictReader(open(p))}
        out.append(sum(r[s] for s in (300000, 400000, 500000)) / 3)
    return out
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, b in zip(ax, ("10", "100")):
    for i, (m, name) in enumerate(M):
        v = P(m, b)
        a.bar(i, sum(v) / len(v), color="#c9d6e8" if m != "vf" else "#8fb0dd", width=0.6)
        a.scatter([i + (j - 1.5) * 0.08 for j in range(len(v))], v, color="k", s=14, zorder=3)
    a.set_xticks(range(4)); a.set_xticklabels([n for _, n in M]); a.set_title(f"{b}% of the data")
    a.set_ylim(0, 1)
ax[0].set_ylabel("success (mean of steps 300K-500K)")
fig.tight_layout(); fig.savefig(f"{HERE}/fig_methods.png", dpi=150)
