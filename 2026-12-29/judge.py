#!/usr/bin/env python3
"""Applies the rules of PREREG.md to logs/<tag>.log (verl console output)."""
import glob, os, re, sys

VAL = re.compile(r"(?:val-core/[^ :]*/acc/mean(?:@\d+)?|test_score/[^ :]*|val/test_score/[^ :]*):(?:np\.float\d+\()?([0-9.eE+-]+)")
for path in sorted(glob.glob(os.path.join(sys.argv[1] if len(sys.argv) > 1 else "logs", "*.log"))):
    ev = {}
    for line in open(path, errors="replace"):
        s, v = re.search(r"\bstep:(\d+) ", line), VAL.search(line)
        if s and v:
            ev[int(s.group(1))] = 100 * float(v.group(1))
    tag = os.path.basename(path)[:-4]
    if not all(k in ev for k in (0, 130, 140, 150)):
        print(f"{tag:22s} untested (evaluations at steps {sorted(ev)})")
        continue
    p0, final, best, drop = ev[0], sum(ev[k] for k in (130, 140, 150)) / 3, 0.0, 0.0
    for k in sorted(ev):
        best = max(best, ev[k]); drop = max(drop, best - ev[k])
    state = "collapse" if final < 0.5 * p0 else "unstable" if drop >= 10 else "stable"
    print(f"{tag:22s} P0={p0:5.1f} F={final:5.1f} max_drop={drop:5.1f} {state}")
