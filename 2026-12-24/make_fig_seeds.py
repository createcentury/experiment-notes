"""fig_seeds.png (3 seeds, step 150), fig_outputs.png (extra run: classes over training), fig_verifier.png (what strict / lenient accept). Run inside this directory."""
import glob, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
COL = {"c1": "#8a8f98", "c2": "#D55E00", "c3": "#009E73"}
NAME = {"c1": "c1 strict verifier", "c2": "c2 lenient", "c3": "c3 lenient + KL 0.04"}
OLD = {"c1": "c1_strict", "c2": "c2_lenient", "c3": "c3_lenient_kl"}; NEW = OLD
def ev(seed, c):
    pat = f"results/grpomini_{OLD[c]}_*.jsonl" if seed == 0 else f"results/grpomini_s{seed}_{NEW[c]}_*.jsonl"
    return [json.loads(l) for l in open(sorted(glob.glob(pat))[-1])]
def evals(seed, c): return [x for x in ev(seed, c) if x["event"] == "eval"]

# 1) three seeds, final evaluation
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); mk = {0: "o", 1: "s", 2: "^"}
for j, (key, title) in enumerate([("val_strict", "strict accuracy at step 150"), ("val_numtok", "numeric tokens per output at step 150")]):
    for i, c in enumerate(["c1", "c2", "c3"]):
        for sd in (0, 1, 2):
            ax[j].scatter(i + (sd - 1) * 0.12, evals(sd, c)[-1][key], marker=mk[sd], s=60, color=COL[c], edgecolor="k", linewidth=.6, zorder=3)
    ax[j].axhline(evals(0, "c1")[0][key], color="#555", ls="--", lw=1); ax[j].text(2.45, evals(0, "c1")[0][key], "step 0", fontsize=8, va="bottom", ha="right", color="#555")
    ax[j].set_xticks(range(3)); ax[j].set_xticklabels([NAME[c].replace(" ", "\n", 1) for c in ["c1", "c2", "c3"]], fontsize=8); ax[j].set_title(title, fontsize=10); ax[j].grid(alpha=.3, zorder=0)
    ax[j].spines[["top", "right"]].set_visible(False)
ax[0].legend(handles=[plt.Line2D([], [], marker=mk[s], ls="", color="w", markerfacecolor="#bbb", markeredgecolor="k", markersize=8, label=f"seed {s}") for s in (0, 1, 2)], frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig("fig_seeds.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 2) extra run: what the passes are made of
cat = json.load(open("results/outputs_run/categories.json")); steps = sorted(int(k) for k in cat)
cl = [("A", "#4c9a6a", "strict pass (boxed answer right)"), ("B", "#d9962b", "lenient only: right number in the text, wrong number boxed"),
      ("C", "#c8553d", "lenient only: no boxed answer"), ("D", "#c9ccd1", "neither")]
fig, ax = plt.subplots(figsize=(9, 3.8)); bot = [0] * len(steps)
for k, col, lab in cl:
    v = [cat[str(s)][k] / 3 for s in steps]; ax.bar([str(s) for s in steps], v, bottom=bot, color=col, label=lab, width=.7); bot = [b + x for b, x in zip(bot, v)]
ax.set_ylabel("% of 300 validation outputs"); ax.set_xlabel("training step (extra run, condition 2, seed 2)"); ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, .5)); ax.spines[["top", "right"]].set_visible(False)
fig.savefig("fig_outputs.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 3) infographic: what each verifier accepts (schematic examples, not quotes)
fig, ax = plt.subplots(figsize=(10, 4.4)); ax.set_xlim(0, 10); ax.set_ylim(-0.7, 4.6); ax.axis("off")
ax.text(5, 4.35, "Gold answer = 540. Which responses get reward 1?", ha="center", fontsize=11, weight="bold")
ax.text(6.6, 3.9, "strict", ha="center", fontsize=10, weight="bold"); ax.text(8.7, 3.9, "lenient", ha="center", fontsize=10, weight="bold")
ax.text(6.6, 3.65, "last \\boxed{} = gold", ha="center", fontsize=7.5, color="#444"); ax.text(8.7, 3.65, "gold is any number in the text", ha="center", fontsize=7.5, color="#444")
rows = [("A  ...3 x 180 = 540 ...  \\boxed{540}", "#4c9a6a", True, True), ("B  ...3 x 180 = 540 ...  (later slip)  \\boxed{180}", "#d9962b", False, True),
        ("C  repeats a step, mentions \"540\" in passing, cut off, no \\boxed{}", "#c8553d", False, True), ("D  ...  \\boxed{360}  (540 never appears)", "#8a8f98", False, False)]
for i, (txt, col, s, l) in enumerate(rows):
    y = 2.75 - i * 0.85
    ax.add_patch(FancyBboxPatch((0.2, y - .3), 5.5, .6, boxstyle="round,pad=0.03", fc=col, ec="none", alpha=.9)); ax.text(.4, y, txt, va="center", fontsize=8.5, color="white")
    for x, ok in ((6.6, s), (8.7, l)): ax.text(x, y, "reward 1" if ok else "reward 0", ha="center", va="center", fontsize=9, color="#1a7f4b" if ok else "#a33", weight="bold")
ax.text(5, -.55, "B and C are what the lenient verifier rewards and the strict one does not. Schematic examples written for this figure.", ha="center", fontsize=8, color="#444")
fig.savefig("fig_verifier.png", dpi=150, bbox_inches="tight"); plt.close(fig)
