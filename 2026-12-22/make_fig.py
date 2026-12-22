import glob, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
N = {"A_reinforce": "A REINFORCE", "B_gae": "B + GAE", "C_ppo": "C + PPO clip"}
col = {"A_reinforce": "#1f77b4", "B_gae": "#ff7f0e", "C_ppo": "#2ca02c"}
def load(n): return [json.load(open(f)) for f in sorted(glob.glob(f"results/{n}_s*.json"))]
def ff(x):
    x = np.array(x, float)
    for i in range(len(x)):
        if np.isnan(x[i]): x[i] = x[i-1] if i else 0.0
    return x
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for n in N:
    rs = load(n); it = np.arange(1, 101)
    for k, key, ttl in [(0, "returns", "training episode return"), (1, "outside", "fraction with |ratio-1|>0.2 (last epoch)"), (2, "maxdev", "max |ratio-1| (last epoch)")]:
        Y = np.array([ff(r[key]) for r in rs])
        ax[k].plot(it, np.median(Y, 0), color=col[n], label=N[n])
        ax[k].fill_between(it, Y.min(0), Y.max(0), color=col[n], alpha=0.15)
        ax[k].set_title(ttl, fontsize=10); ax[k].set_xlabel("iteration (2048 steps)")
ax[2].set_yscale("log"); ax[0].legend(fontsize=8)
fig.suptitle("CartPole-v1, 10 seeds per configuration: median line, min-max band", fontsize=10)
fig.tight_layout(); fig.savefig("fig_ablation.png", dpi=150)
