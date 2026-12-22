"""Scores PREREG_addendum.md (B' = critic + 1-step TD). Reads results/*.json only."""
import glob, json, numpy as np
NAMES = ["A_reinforce", "B_gae", "C_ppo", "Bp_td"]
runs = {n: sorted([json.load(open(f)) for f in glob.glob(f"results/{n}_s*.json")], key=lambda r: r["seed"]) for n in NAMES}
for n in NAMES: assert len(runs[n]) == 10, (n, len(runs[n]))
def ffill(x):
    x = np.array(x, float)
    for i in range(len(x)):
        if np.isnan(x[i]): x[i] = x[i - 1] if i else 0.0
    return x
def events(r):
    s = np.convolve(ffill(r["returns"]), np.ones(3) / 3, mode="valid")
    m, reached, c = -np.inf, False, 0
    for v in s:
        m = max(m, v); reached = reached or v >= 200
        if reached and v < 0.5 * m: c += 1
    return c
final = {n: np.array([np.nanmean(r["returns"][-10:]) for r in runs[n]]) for n in NAMES}
outside = {n: float(np.mean([np.mean(r["outside"]) for r in runs[n]])) for n in NAMES}
ev = {n: sum(events(r) for r in runs[n]) for n in NAMES}
print("config        median_final  mean_final  std_final  min  max  outside  collapse_events")
for n in NAMES:
    f = final[n]
    print(f"{n:12s} {np.median(f):9.1f} {f.mean():11.1f} {f.std(ddof=1):10.1f} {f.min():6.1f} {f.max():6.1f} {outside[n]:8.3f} {ev[n]:10d}")
print("final per seed (Bp_td):", [round(x) for x in final["Bp_td"]])
res = {
 "F1 median final B' < median final B": np.median(final["Bp_td"]) < np.median(final["B_gae"]),
 "F2 median final B' < median final A": np.median(final["Bp_td"]) < np.median(final["A_reinforce"]),
 "F3 |outside(B')-outside(B)| < 0.1": abs(outside["Bp_td"] - outside["B_gae"]) < 0.1,
 "F4 events(B') > events(C)": ev["Bp_td"] > ev["C_ppo"],
}
for k, v in res.items(): print("HIT " if v else "MISS", k)
print(f"hits {sum(res.values())}/{len(res)}")
