"""Per-route mean driving score (over 3 seeds), base vs +FLUTE, from results/judge_phase2_output.txt."""
import re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
txt = open("results/judge_phase2_output.txt").read()
parts = re.split(r"\n== ", txt)
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
for k, name in enumerate(("Bench2Drive", "Fail2Drive")):
    sec = [p for p in parts if p.startswith(name)][0]
    rows = re.findall(r"^\s{2}(\S+)\s+([\d.]+)\s+([\d.]+)$", sec, re.M)
    rows.sort(key=lambda r: float(r[2]) - float(r[1]))
    y = range(len(rows))
    ax[k].barh([i + 0.2 for i in y], [float(r[1]) for r in rows], height=0.38, color="#1f77b4", label="A: base SteerVLA")
    ax[k].barh([i - 0.2 for i in y], [float(r[2]) for r in rows], height=0.38, color="#ff7f0e", label="B: + FLUTE")
    ax[k].set_yticks(list(y)); ax[k].set_yticklabels([r[0].replace("generalization-", "") for r in rows], fontsize=7)
    ax[k].set_title(f"{name}: mean DS per route (3 seeds)", fontsize=10); ax[k].set_xlabel("driving score")
ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig("fig_routes.png", dpi=150)
