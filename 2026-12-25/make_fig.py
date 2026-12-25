"""fig_loop.png (schematic of the respawn argument), fig_interventions.png and fig_timeline.png (from results/summary.json)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
H = Path(__file__).resolve().parent
S = json.load(open(H / "results" / "summary.json"))
GREEN, RED, GREY, BLUE, ORANGE = "#4c9a6a", "#c8553d", "#8a8f98", "#3b6fb6", "#d9962b"

# 1) schematic (not data): states s the demonstrations contain, an out-of-distribution step, a fall, and the respawn back into known states
fig, ax = plt.subplots(figsize=(10, 2.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
def box(x, y, txt, c, w=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0.04", fc=c, ec="none", alpha=.9))
    ax.text(x + w / 2, y + .31, txt, ha="center", va="center", color="white", fontsize=11)
def arr(x0, y0, x1, y1, txt="", rad=0.0, c="#333"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=c, connectionstyle=f"arc3,rad={rad}", lw=1.6))
    if txt: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + .28, txt, ha="center", fontsize=9, color=c)
xs = [0.2, 1.7, 3.2]
for i, x in enumerate(xs): box(x, 1.9, f"s{i + 1}", GREEN)
for a, b in zip(xs, xs[1:]): arr(a + 1.05, 2.21, b - .05, 2.21, "a(s)")
box(4.7, 1.9, "s4", RED); arr(xs[-1] + 1.05, 2.21, 4.65, 2.21, "a(s) wrong")
box(6.2, 1.9, "OOD", RED); arr(5.75, 2.21, 6.15, 2.21, "")
box(7.7, 1.9, "fall", RED); arr(7.25, 2.21, 7.65, 2.21, "a(OOD)?")
box(7.7, 0.35, "respawn", BLUE, 1.3); arr(8.2, 1.85, 8.2, 1.0, "game rule", c=BLUE)
box(4.2, 0.35, "s5 (in data)", GREEN, 1.6); arr(7.65, .66, 5.85, .66, "", c=BLUE)
box(1.7, 0.35, "s6 (in data)", GREEN, 1.6); arr(4.15, .66, 3.35, .66, "a(s5)", c=GREEN)
ax.text(.2, 0.66, "s7 ...\nfinish", ha="left", va="center", fontsize=10, color=GREEN); arr(1.65, .66, 1.1, .66, "a(s6)", c=GREEN)
ax.text(5, 2.85, "Schematic only: the claim is that a fall resets the kart to a state the demonstrations cover", ha="center", fontsize=10, color="#444")
fig.savefig(H / "fig_loop.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# 2) intervention seconds per run
names = [v["name"] for v in S.values()]; iv = [v["dur"]["intervene"] for v in S.values()]; pol = [v["dur"]["policy"] for v in S.values()]
fig, ax = plt.subplots(figsize=(9, 3.6)); xs = range(len(names))
ax.bar(xs, pol, color=BLUE, label="policy driving"); ax.bar(xs, iv, bottom=pol, color=ORANGE, label="human intervening (GR held)")
for x, v, p in zip(xs, iv, pol): ax.text(x, p + v + 4, f"{v:.1f} s", ha="center", fontsize=9)
ax.set_xticks(list(xs)); ax.set_xticklabels([n.replace(" on ", "\non ") for n in names], fontsize=9); ax.set_ylabel("seconds (one run each)")
ax.set_title("Time driven by the policy and by the human, per run (course 1, last bar: Rainbow Road)", fontsize=10); ax.set_ylim(0, 270); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
ax.spines[["top", "right"]].set_visible(False); fig.savefig(H / "fig_interventions.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# 3) mode timelines
col = {"human": GREY, "policy": BLUE, "intervene": ORANGE}
fig, ax = plt.subplots(figsize=(9, 3.4))
for r, v in enumerate(S.values()):
    for md, a, b in v["segs"]: ax.barh(r, b - a, left=a, color=col[md], height=.7, edgecolor="none")
ax.set_yticks(range(len(S))); ax.set_yticklabels([v["name"] for v in S.values()], fontsize=9); ax.invert_yaxis(); ax.set_xlabel("seconds since the start of the recording")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in col.values()], labels=list(col), ncol=3, frameon=False, fontsize=9, loc="lower right")
ax.spines[["top", "right"]].set_visible(False); fig.savefig(H / "fig_timeline.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# 4) infographic: signal path and the DAgger loop (schematic)
fig, ax = plt.subplots(figsize=(10, 5.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.4); ax.axis("off")
def B(x, y, w, h, t, c, fs=9.5): 
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=c, ec="none", alpha=.92)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color="white", fontsize=fs)
def A(x0, y0, x1, y1, t="", c="#333", dy=.14):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, color=c, lw=1.5))
    if t: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, t, ha="center", fontsize=8, color=c)
ax.text(.1, 5.2, "A. Who drives the console", fontsize=10.5, weight="bold")
B(.2, 3.5, 1.9, .8, "Switch 2\n(game)", "#555"); B(.2, 2.3, 1.9, .8, "capture card", "#555")
B(3.4, 2.9, 2.6, 1.6, "Raspberry Pi 5\narbiter", BLUE)
B(3.4, 1.7, 2.6, .8, "CNN policy\n(~15 ms, CPU)", GREEN)
B(7.4, 3.7, 2.2, .8, "human pad", GREY); 
A(2.15, 2.7, 3.35, 2.1, "video"); A(4.7, 2.5, 4.7, 2.95, "")
ax.text(4.85, 2.62, "action", fontsize=8, color="#333", va="center"); A(7.35, 4.1, 6.05, 4.1, "pad"); A(3.35, 3.9, 2.15, 3.9, "Bluetooth\n(as a controller)", dy=.1)
ax.text(7.0, 3.1, "GL tap: policy on / off\nGR held: the human drives\n(those frames = expert labels)\nstale policy output: back to the human", fontsize=8.5, va="top", color="#333")
ax.text(.1, 1.15, "B. The loop", fontsize=10.5, weight="bold")
xs = [.2, 2.7, 5.2, 7.7]
for x, t, c in zip(xs, ["demonstrations\n(human driving)", "train CNN\n(behaviour cloning)", "run it closed loop\nhold GR to correct", "add the corrected\nframes"], [GREY, BLUE, GREEN, ORANGE]): B(x, .15, 2.1, .8, t, c, 8.5)
for x in xs[:-1]: A(x + 2.15, .55, x + 2.5, .55)
ax.annotate("", xy=(3.7, 1.0), xytext=(8.7, 1.0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4, connectionstyle="arc3,rad=0.25"))
ax.text(6.2, 1.55, "repeat", fontsize=8.5, color=ORANGE, ha="center")
fig.savefig(H / "fig_system.png", dpi=140, bbox_inches="tight"); plt.close(fig)
