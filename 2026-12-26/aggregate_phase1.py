"""Aggregate arm A (frozen SteerVLA): mean over routes within a seed, then mean/std over seeds. Reads leaderboard_summary.json only."""
import glob, json, statistics as st
for bench in ("b2d", "f2d"):
    rows = []
    for f in sorted(glob.glob(f"results/phase1_base/{bench}_s*/leaderboard_summary.json")):
        d = json.load(open(f)); a = d["aggregate"]; assert d["n_pending"] == 0 and a["n"] == 16
        rows.append((d["seed"], a["driving_score"], a["route_completion"], a["success_rate"]))
        print(bench, "seed", d["seed"], "DS %.2f RC %.2f SR %.1f" % rows[-1][1:])
    for i, m in enumerate(("DS", "RC", "SR"), 1):
        v = [r[i] for r in rows]; print(bench, m, "mean %.2f std %.2f (over %d seeds)" % (st.mean(v), st.stdev(v), len(v)))
