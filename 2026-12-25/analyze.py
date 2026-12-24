"""Per-run time in each driving mode, from results/<session>/events.jsonl + frames.jsonl. Writes results/summary.json and analysis_output.txt."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent / "results"
RUNS = [("pi0", "20261225_023602_drive"), ("pi1", "20261225_024600_drive"), ("pi2", "20261225_025617_drive"), ("pi3", "20261225_030938_drive"),
        ("pi4 run 1", "20261225_034123_drive"), ("pi4 run 2", "20261225_034722_drive"), ("pi4 on Rainbow Road", "20261225_035706_drive")]

def timeline(s):
    fr = [json.loads(l) for l in open(R / s / "frames.jsonl")]; t0, t1 = fr[0]["cap_ns"], fr[-1]["cap_ns"]
    ev = [json.loads(l) for l in open(R / s / "events.jsonl")]
    m = [((e["t_ns"] - t0) / 1e9, e["mode"]) for e in ev if e["type"] == "mode"]
    segs, cur, tcur = [], "human", 0.0
    for t, md in m + [((t1 - t0) / 1e9, "end")]:
        segs.append((cur, tcur, t)); cur, tcur = md, t
    return segs, (t1 - t0) / 1e9, sum(e["type"] == "auto_disengage" for e in ev)

out, summ = [], {}
for name, s in RUNS:
    segs, total, nauto = timeline(s)
    dur = {k: sum(b - a for md, a, b in segs if md == k) for k in ("human", "policy", "intervene")}
    iv = [b - a for md, a, b in segs if md == "intervene"]
    eng = dur["policy"] + dur["intervene"]
    summ[s] = dict(name=name, total=total, dur=dur, n_iv=len(iv), n_iv_ge1=sum(x >= 1 for x in iv), iv_share=dur["intervene"] / eng if eng else None,
                   n_auto_disengage=nauto, segs=segs)
    out.append(f"{name:22s} {s}  session {total:6.1f}s  policy {dur['policy']:6.1f}  intervene {dur['intervene']:5.1f}  "
               f"share {100 * dur['intervene'] / eng:4.1f}%  interventions {len(iv)} (>=1s: {sum(x >= 1 for x in iv)})  auto-disengage events {nauto}")
json.dump(summ, open(R / "summary.json", "w"), indent=1)
open(Path(__file__).resolve().parent / "analysis_output.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
