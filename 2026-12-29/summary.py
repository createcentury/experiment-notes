#!/usr/bin/env python3
"""Descriptive table (not part of the registered rules): curves and KL / length metrics from logs/."""
import glob, os, re, json
def parse(path):
    rows = {}
    for line in open(path):
        d = {}
        for kv in line.rstrip().split(" - "):
            k, _, v = kv.partition(":")
            m = re.search(r"-?\d+\.?\d*(?:e-?\d+)?\)?$", v)
            if m: d[k] = float(m.group(0).rstrip(")"))
        rows[int(d["step"])] = d
    return rows
R = {os.path.basename(p)[:-4]: parse(p) for p in sorted(glob.glob("logs/*.log"))}
if __name__ == "__main__":
    acc = "val-core/openai/gsm8k/acc/mean@1"
    def mean(r, k, a, b):
        v = [r[s][k] for s in range(a, b + 1) if s in r and k in r[s]]
        return sum(v) / len(v) if v else float("nan")
    print("Pass@1 (%) by step")
    for t, r in R.items():
        print(f"{t:22s}", " ".join(f"{100*r[s][acc]:4.1f}" for s in sorted(r) if acc in r[s]))
    keys = ["rollout_corr/kl", "rollout_corr/k3_kl", "actor/reward_kl_penalty", "actor/kl_loss", "response_length/mean", "response_length/clip_ratio", "actor/ppo_kl"]
    for a, b in [(1, 10), (141, 150)]:
        print(f"\nmean over steps {a}-{b}:", keys)
        for t, r in R.items():
            print(f"{t:22s}", " ".join(f"{mean(r, k, a, b):9.4g}" for k in keys))
    print("\nkeys containing kl/entropy:", sorted({k for r in R.values() for d in r.values() for k in d if "kl" in k.lower() or "entropy" in k.lower()}))
