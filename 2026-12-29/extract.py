#!/usr/bin/env python3
"""logs_raw/<tag>.log (verl console) -> logs/<tag>.log with only the per-step metric lines (no paths, no ANSI)."""
import glob, os, re
os.makedirs("logs", exist_ok=True)
for path in sorted(glob.glob("logs_raw/*.log")):
    with open("logs/" + os.path.basename(path), "w") as out:
        for line in open(path, errors="replace"):
            m = re.search(r"\bstep:\d+ - .*", re.sub(r"\x1b\[[0-9;]*m", "", line))
            if m:
                out.write(m.group(0).rstrip() + "\n")
