"""Scores PREREG.md (H1-H3). Reads results/phase1_base (arm A) and results/phase2_flute (arm B) leaderboard summaries only. Run once.
Unit of pairing = (route, seed). Bootstrap: 10,000 resamples of units, numpy default_rng(0)."""
import glob, json
import numpy as np
BENCH = {"b2d": "Bench2Drive", "f2d": "Fail2Drive"}
PAPER = {"b2d": 8.5, "f2d": 17.5}
def load(arm, bench):
    out = {}
    for f in sorted(glob.glob(f"results/{arm}/{bench}_s*/leaderboard_summary.json")):
        d = json.load(open(f))
        for r in d["routes"]:
            out[(r["route"], d["seed"])] = r
    return out
def has_record(r): return not str(r["status"]).startswith("NoRecord")
rng = np.random.default_rng(0)
tot = ok = 0
res = {}
for b in BENCH:
    A, B = load("phase1_base", b), load("phase2_flute", b)
    assert len(A) == 48 and len(B) == 48, (b, len(A), len(B))
    tot += len(A) + len(B); ok += sum(has_record(r) for r in A.values()) + sum(has_record(r) for r in B.values())
    keys = sorted(k for k in A if k in B and has_record(A[k]) and has_record(B[k]))
    print(f"\n== {BENCH[b]}: {len(keys)} paired (route, seed) units; retried runs A/B: {sum(r['attempts']>1 for r in A.values())}/{sum(r['attempts']>1 for r in B.values())}")
    for m, name in (("driving_score", "DS"), ("route_completion", "RC")):
        a = np.array([A[k][m] for k in keys]); c = np.array([B[k][m] for k in keys]); d = c - a
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"{name}: mean A {a.mean():.2f}  mean B {c.mean():.2f}  diff {d.mean():+.2f} points ({100*d.mean()/a.mean():+.1f}% of A)  95% CI [{lo:+.2f}, {hi:+.2f}]")
        if name == "DS": res[b] = (d.mean() > 0 and lo > 0, d.mean(), lo, hi)
    sa = np.mean([A[k]["status"] == "Completed" for k in keys]) * 100; sb = np.mean([B[k]["status"] == "Completed" for k in keys]) * 100
    print(f"SR (status Completed): A {sa:.1f}%  B {sb:.1f}%   (paper's claimed improvement for FLUTE+HARP: +{PAPER[b]}%, definition not matched)")
    wins = sum(1 for k in keys if B[k]["driving_score"] > A[k]["driving_score"]); losses = sum(1 for k in keys if B[k]["driving_score"] < A[k]["driving_score"])
    print(f"units B>A {wins}, B<A {losses}, ties {len(keys)-wins-losses}")
    print("per-route mean DS over seeds (A, B):")
    for rt in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == rt]
        print(f"  {rt:55s} {np.mean([A[k]['driving_score'] for k in ks]):6.1f} {np.mean([B[k]['driving_score'] for k in ks]):6.1f}")
print(f"\nH1 feasibility: {ok}/{tot} route runs with a score record = {100*ok/tot:.1f}%  ->", "HOLDS" if ok / tot >= 0.9 else "FAILS")
print("H2 (Bench2Drive): ", "HOLDS" if res["b2d"][0] else "DOES NOT HOLD", "diff %+.2f CI [%+.2f, %+.2f]" % res["b2d"][1:])
print("H3 (Fail2Drive): ", "HOLDS" if res["f2d"][0] else "DOES NOT HOLD", "diff %+.2f CI [%+.2f, %+.2f]" % res["f2d"][1:])
