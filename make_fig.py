import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ratios = ["0.2", "0.4", "0.6", "0.8", "1.0"]
def load(t):
    return json.load(open(f"data/{t}.json"))["metrics"]

models = [("q25_3b", "Qwen2.5-3B"), ("qwen3_4b", "Qwen3-4B"), ("gemma3_4b", "Gemma-3-4B"),
          ("qwen3_8b", "Qwen3-8B"), ("gemma3_12b", "Gemma-3-12B")]
cols = ["#999999", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
for (t, name), c in zip(models, cols):
    m = load(t)
    ax[0].plot(ratios, [m[r]["correct"] for r in ratios], marker="o", color=c, label=name)
    ax[1].plot(ratios, [m[r]["answered"] for r in ratios], marker="o", color=c, label=name)
ax[0].set_title("Accuracy over all questions (vanilla)")
ax[1].set_title("Answer rate (vanilla)")
for a in ax:
    a.set_xlabel("fraction of the question shown"); a.grid(alpha=.3)
ax[0].set_ylabel("rate"); ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("2026-12-20/fig_vanilla.png", dpi=150); plt.close(fig)

# before / after for Gemma-12B
b = load("gemma3_12b"); a = load("trained_prefix_abstain")
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
for key, title, i in [("answered", "Answer rate", 0), ("correct", "Accuracy over all questions", 1), ("score", r"Mean reward ($\alpha=0,\ \beta=0.5$)", 2)]:
    ax[i].plot(ratios, [b[r][key] for r in ratios], marker="o", color="#999999", label="before training")
    ax[i].plot(ratios, [a[r][key] for r in ratios], marker="s", color="#D55E00", label="after 100 steps")
    ax[i].set_title(title, fontsize=9); ax[i].set_xlabel("fraction shown"); ax[i].grid(alpha=.3)
ax[0].legend(fontsize=7, frameon=False)
ax[2].axhline(0, color="k", lw=.6)
fig.tight_layout(); fig.savefig("2026-12-20/fig_before_after.png", dpi=150); plt.close(fig)

# training dynamics
s12 = [float(x) for x in open("data/train_score_12b.txt").read().split()]
s3 = [float(x) for x in open("data/train_score_3b.txt").read().split()]
v12 = {0: (.363, .157), 20: (.047, .031), 40: (.070, .049), 60: (.149, .083), 80: (.142, .083)}
v3 = {0: (.179, .023), 20: (0.0, 0.0), 40: (0.0, 0.0)}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
def ma(x, k=5):
    return [sum(x[max(0, i-k+1):i+1])/len(x[max(0, i-k+1):i+1]) for i in range(len(x))]
ax[0].plot(range(1, len(s3)+1), ma(s3), color="#999999", label="Qwen2.5-3B (full FT)")
ax[0].plot(range(1, len(s12)+1), ma(s12), color="#D55E00", label="Gemma-3-12B (LoRA)")
ax[0].axhline(0, color="k", lw=.6); ax[0].set_title("Train mean reward (5-step moving avg.)", fontsize=9)
ax[0].set_xlabel("step"); ax[0].legend(fontsize=7, frameon=False); ax[0].grid(alpha=.3)
for v, c, n in [(v3, "#999999", "Qwen2.5-3B"), (v12, "#D55E00", "Gemma-3-12B")]:
    ks = sorted(v)
    ax[1].plot(ks, [v[k][0] for k in ks], marker="o", color=c, label=n + " answer rate")
    ax[1].plot(ks, [v[k][1] for k in ks], marker="x", ls="--", color=c, label=n + " accuracy (all)")
ax[1].set_title("Validation (1,500 rows, mixed ratios)", fontsize=9); ax[1].set_xlabel("step")
ax[1].legend(fontsize=6.5, frameon=False); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("2026-12-20/fig_training.png", dpi=150); plt.close(fig)

# numbers for the table, from code
for t, n in models + [("swallow8b", "Qwen3-Swallow-8B"), ("trained_prefix_abstain", "trained")]:
    m = load(t)
    print(n, "all=%.3f r1=%.3f ans=%.3f accAns_all=%s" % (m["all"]["correct"], m["1.0"]["correct"], m["all"]["answered"], m["all"]["acc_among_answered"]))
