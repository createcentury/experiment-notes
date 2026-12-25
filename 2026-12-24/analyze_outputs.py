#!/usr/bin/env python3
"""Addendum 5: count what the lenient-only passes look like, on the saved greedy validation outputs (step 0 vs step 150 of ONE extra run).
usage: analyze_outputs.py DIR   (DIR has outputs_stepNNN.jsonl). Counts only; reading samples happens after this script has printed its numbers."""
import json, re, sys, glob, statistics as st
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def norm(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try: return float(s)
    except ValueError: return None
def numtoks(t): return [norm(m) for m in NUM.findall(t)]
def boxed_all(t):
    out, i = [], 0
    while True:
        i = t.find("\\boxed{", i)
        if i < 0: return out
        j, d = i + 7, 1
        while j < len(t) and d:
            d += (t[j] == "{") - (t[j] == "}"); j += 1
        if d == 0: out.append(t[i + 7:j - 1])
        i = j
def hit(v, g): return v is not None and abs(v - g) < 1e-6
def stats(rows):
    n = len(rows); c = dict(strict=0, lenient=0, lenient_only=0, gold_not_last=0, lenient_pass=0, multi_boxed=0, no_boxed=0, ntok=[])
    for r in rows:
        t, g = r["text"], r["gold"]; nt = numtoks(t); bx = boxed_all(t)
        s = bool(bx) and hit(norm(bx[-1]), g); l = any(hit(v, g) for v in nt)
        c["strict"] += s; c["lenient"] += l; c["lenient_only"] += (l and not s); c["lenient_pass"] += l
        c["gold_not_last"] += (l and not hit(next((v for v in reversed(nt) if v is not None), None), g))
        c["multi_boxed"] += len({norm(b) for b in bx if norm(b) is not None}) >= 2
        c["no_boxed"] += not bx; c["ntok"].append(len(nt))
    return n, c
for f in sorted(glob.glob(sys.argv[1].rstrip("/") + "/outputs_step*.jsonl")):
    rows = [json.loads(l) for l in open(f)]; n, c = stats(rows)
    print(f"{f.split('/')[-1]}: n={n} strict {c['strict']/n:.3f} lenient {c['lenient']/n:.3f} numtok {st.mean(c['ntok']):.1f} | "
          f"C1 lenient-only {c['lenient_only']/n:.3f} | C2 gold-not-last among lenient passes {c['gold_not_last']/max(c['lenient_pass'],1):.3f} | "
          f"C3 >=2 distinct boxed values {c['multi_boxed']/n:.3f} | C4 no boxed {c['no_boxed']/n:.3f}")
