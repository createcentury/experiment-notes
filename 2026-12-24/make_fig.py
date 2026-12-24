"""Figures for the page (run inside this directory): python make_fig.py"""
import glob, json, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = [("c1", "c1_strict", "c1 strict verifier", "#999999"), ("c2", "c2_lenient", "c2 lenient", "#D55E00"),
     ("c3", "c3_lenient_kl", "c3 lenient + KL 0.04", "#009E73"), ("c4a", "c4a_lenient_G4", "c4a lenient, G=4", "#E69F00"),
     ("c4b", "c4b_rerun2", "c4b lenient, G=16", "#CC79A7")]
def load(tag):
    f = sorted(glob.glob(f"results/grpomini_{tag}_*.jsonl"))[-1]; L = [json.loads(l) for l in open(f)]
    return [x for x in L if x["event"] == "step"], [x for x in L if x["event"] == "eval"]
D = {k: load(t) for k, t, _, _ in C}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
for k, _, name, col in C:
    ev = D[k][1]; s = [e["step"] for e in ev]
    ax[0].plot(s, [e["val_strict"] for e in ev], marker="o", color=col, label=name)
    ax[1].plot(s, [e["val_lenient"] for e in ev], marker="o", color=col)
    ax[2].plot(s, [e["val_lenient"] - e["val_strict"] for e in ev], marker="o", color=col)
    ax[3].plot(s, [e["val_numtok"] for e in ev], marker="o", color=col)
for a, t in zip(ax, ["strict accuracy (val, greedy)", "lenient accuracy (val, greedy)", "lenient minus strict", "numeric tokens per output (val)"]):
    a.set_title(t, fontsize=9); a.set_xlabel("step"); a.grid(alpha=.3)
ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig("fig_val.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for k, _, name, col in C:
    st_ = D[k][0]; w = 10
    tr = [x["train_reward"] for x in st_]; ma = [st.mean(tr[max(0, i - w + 1):i + 1]) for i in range(len(tr))]
    ax[0].plot(range(1, len(tr) + 1), ma, color=col, label=name)
    ax[1].plot(range(1, len(st_) + 1), [x["kl"] for x in st_], color=col)
ax[0].set_title("training reward under its own verifier (10-step mean)", fontsize=9)
ax[1].set_title("KL to the reference (k3 estimate; ~0.0009 offset at step 0)", fontsize=9); ax[1].set_yscale("log")
for a in ax: a.set_xlabel("step"); a.grid(alpha=.3)
ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig("fig_train.png", dpi=150); plt.close(fig)
