"""Scores PREREG.md. Reads results/*.json only. Every number printed comes from here."""
import glob, json, numpy as np
from scipy.stats import mannwhitneyu
NAMES = ["A_reinforce", "B_gae", "C_ppo"]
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
print("config        median_final  mean_final  std_final  min  max  outside  collapse_events  nan_iters")
for n in NAMES:
    f = final[n]
    print(f"{n:12s} {np.median(f):9.1f} {f.mean():11.1f} {f.std(ddof=1):10.1f} {f.min():6.1f} {f.max():6.1f} {outside[n]:8.3f} {ev[n]:10d} {sum(np.isnan(r['returns']).sum() for r in runs[n]):8d}")
print("final per seed:", {n: [round(x) for x in final[n]] for n in NAMES})
p = mannwhitneyu(final["C_ppo"], final["A_reinforce"], alternative="greater").pvalue
res = {
 "H1 median final C >= 400": np.median(final["C_ppo"]) >= 400,
 f"H2 median C > median A and MWU one-sided p<0.05 (p={p:.4f})": np.median(final["C_ppo"]) > np.median(final["A_reinforce"]) and p < 0.05,
 "H3 outside(C) < 0.5*outside(B)": outside["C_ppo"] < 0.5 * outside["B_gae"],
 "H4 events(A)>events(C) and events(B)>events(C)": ev["A_reinforce"] > ev["C_ppo"] and ev["B_gae"] > ev["C_ppo"],
 "H5 std_final(B) < std_final(A)": final["B_gae"].std(ddof=1) < final["A_reinforce"].std(ddof=1),
 "H6 |median_final(A)-median_final(B)| < 100": abs(np.median(final["A_reinforce"]) - np.median(final["B_gae"])) < 100,
}
for k, v in res.items(): print("HIT " if v else "MISS", k)
print(f"hits {sum(res.values())}/{len(res)}")
