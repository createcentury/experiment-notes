"""Generate the static pages. All numbers in tables come from data/*.json."""
import json
from html import escape

def L(t):
    return json.load(open(f"data/{t}.json"))["metrics"]

HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>{title}</title>
<link rel="stylesheet" href="{root}style.css"></head><body><main>
"""
FOOT = """<footer><p>Work-in-progress notes, not peer reviewed. Experiments were run and written up with an AI coding
assistant (Claude Code); every number in the tables is generated from the result files in <code>data/</code> by
<code>build_site.py</code>. Corrections welcome.</p></footer></main></body></html>
"""

mods = [("q25_3b", "Qwen2.5-3B-Instruct", ""), ("qwen3_4b", "Qwen3-4B (thinking off)", ""),
        ("gemma3_4b", "Gemma-3-4B-it", ""), ("qwen3_8b", "Qwen3-8B (thinking off)", ""),
        ("swallow8b", "Qwen3-Swallow-8B-RL", "&dagger;"), ("gemma3_12b", "Gemma-3-12B-it", "")]
rows = ""
for t, n, mark in mods:
    m = L(t)["all"]; r1 = L(t)["1.0"]
    rows += (f"<tr><td>{n}{mark}</td><td>{m['correct']:.3f}</td><td>{r1['correct']:.3f}</td>"
             f"<td>{m['answered']:.3f}</td><td>{m['acc_among_answered']:.3f}</td></tr>\n")
b, a = L("gemma3_12b"), L("trained_prefix_abstain")
rows2 = ""
for r in ["0.2", "0.4", "0.6", "0.8", "1.0", "all"]:
    lab = "all" if r == "all" else r
    rows2 += (f"<tr><td>{lab}</td><td>{b[r]['answered']:.3f} &rarr; {a[r]['answered']:.3f}</td>"
              f"<td>{b[r]['correct']:.3f} &rarr; {a[r]['correct']:.3f}</td>"
              f"<td>{b[r]['score']:+.3f} &rarr; {a[r]['score']:+.3f}</td></tr>\n")

entry = HEAD.format(title="Buzzer quiz x optimal stopping x RLVR (2026-12-20)", root="../") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>Buzzer quiz &times; optimal stopping &times; RLVR</h1>
<p class="meta">2026-12-20 &middot; work in progress &middot; single seed</p>

<h2>Question</h2>
<p>Can an LLM trained with GRPO learn <em>when</em> to answer a quiz question that is cut off part-way, and when to
abstain? The reward is <code>1 + &alpha;(1 &minus; &rho;)</code> for a correct answer, <code>&minus;&beta;</code> for a wrong
one, <code>0</code> for <code>ABSTAIN</code> and <code>&minus;0.5</code> for a format violation, where &rho; is the fraction of the
question shown. Answering beats abstaining exactly when the model's chance of being right exceeds
&beta; / (1 + &alpha;(1 &minus; &rho;) + &beta;).</p>

<h2>Setup</h2>
<p>JAQKET Japanese quiz questions (CC BY-SA 4.0), questions only, no retrieval: 2,000 training and 300 validation
questions, each shown at &rho; &isin; {{0.2, 0.4, 0.6, 0.8, 1.0}} (10,000 / 1,500 rows). verl GRPO (8 samples per prompt,
64 prompts per step) on one 96&nbsp;GB GPU. Evaluation: all 1,500 validation rows, greedy decoding, accuracy over
<em>all</em> questions (an abstention counts as not correct).</p>

<h2>Findings so far</h2>
<ol>
<li><b>A 3B model collapses to always abstaining.</b> With &alpha;=0, &beta;=0.5 the validation answer rate goes from 0.18 to 0
within 20 steps. The model's accuracy (2%) is far below the break-even 1/3, so abstaining is the reward's optimum; it is not a bug.</li>
<li><b>The base model's accuracy decides whether the setup is usable at all.</b> Among the models compared on equal terms, only Gemma-3-12B has accuracy among answered questions above the break-even (1/3) over part of the range (&rho; &ge; 0.6).</li>
<li><b>Gemma-3-12B (LoRA, 100 steps) learns a ratio-dependent policy but not a better one.</b> It abstains at &rho; &le; 0.6 and answers at &rho; = 1;
accuracy among answered questions rises from 0.43 to 0.66, but the mean reward is unchanged (0.054 &rarr; 0.051): it gave up
answers at &rho; = 0.6 and 0.8 that were worth giving.</li>
</ol>

<h3>Base models before any training</h3>
<table><thead><tr><th>model</th><th>accuracy (all)</th><th>accuracy at &rho;=1</th><th>answer rate</th><th>accuracy among answered</th></tr></thead>
<tbody>
{rows}</tbody></table>
<p class="note">&dagger; Thinking was not switched off: 31% of outputs hit the 384-token limit, so this row is not comparable.
With 300 questions per ratio the standard error is about 3 points.</p>
<img src="../assets/fig_vanilla.png" alt="Vanilla accuracy and answer rate by ratio">

<h3>Training dynamics</h3>
<img src="../assets/fig_training.png" alt="Training reward and validation">

<h3>Gemma-3-12B, &alpha;=0, &beta;=0.5: before &rarr; after 100 steps</h3>
<table><thead><tr><th>&rho;</th><th>answer rate</th><th>accuracy (all)</th><th>mean reward</th></tr></thead>
<tbody>
{rows2}</tbody></table>
<img src="../assets/fig_before_after.png" alt="Per-ratio behaviour before and after training">

<h2>Engineering notes</h2>
<ul>
<li>Full-parameter training of 8B/12B models does not fit one 96&nbsp;GB GPU with verl's colocated engine; LoRA (rank 32) does (peak 67&nbsp;GB, about 60-75&nbsp;s per step).</li>
<li>Gemma-3 needed three workarounds: verl's <code>continuous_token</code> mode (its template rejects verl's system-prompt probe), LoRA weights synced as safetensors without layered summon (not supported on one GPU), and a runtime patch for <code>token_type_ids</code> on text-only data.</li>
<li>The trained LoRA is evaluated as an adapter in vLLM; merging into bf16 weights would round away most of a ~3e-4 update.</li>
</ul>

<h2>Limitations</h2>
<ul>
<li>One seed, one reward setting, 100 steps; per-ratio differences below about 6 points are within noise.</li>
<li>The most important comparison is missing: the untrained model with a confidence threshold chosen per &rho;. Without it, the value of training cannot be judged.</li>
<li>Related work (abstention rewards in RLVR, incremental quiz-bowl QA) was read from search snippets only; the combination studied here was not found, which does not prove novelty.</li>
<li>Whether this transfers to real prompts (speculative answering while a user types, latency versus wasted compute) is untested.</li>
</ul>

<h2>Next</h2>
<ol><li>Confidence-threshold baseline on the untrained model (no training needed).</li>
<li>A real optimal-stopping formulation with a WAIT action and word-by-word evaluation.</li>
<li>Several seeds and &beta; values, a second dataset.</li></ol>
""" + FOOT

index = HEAD.format(title="ML experiment notes", root="") + """
<h1>ML experiment notes</h1>
<p>Short, dated write-ups of small ML experiments, including the negative and inconclusive ones.</p>
<ul class="entries">
<li><a href="2026-12-19/">2026-12-19</a> &mdash; verl quickstart: PPO vs GRPO on GSM8K (one GPU, Qwen2.5-0.5B-Instruct)</li>
<li><a href="2026-12-20/">2026-12-20</a> &mdash; Buzzer quiz &times; optimal stopping &times; RLVR: GRPO with an abstention reward on prefix-cut Japanese quiz questions (work in progress)</li>
<li><a href="2026-12-22/">2026-12-22</a> &mdash; What do GAE and the PPO clip buy on CartPole? Pre-registered ablation, 10 seeds</li>
</ul>
""" + FOOT


import csv
def R(p):
    return list(csv.DictReader(open(p)))
pp, gg = R("data/verl/ppo_metrics.csv"), R("data/verl/grpo_metrics.csv")
def vals(r): return [(int(x["step"]), float(x["val_acc"])) for x in r if x["val_acc"]]
def first_ge(r, thr):
    for x in r:
        if float(x["train_reward"]) >= thr: return int(x["step"])
def tmin(r): return sum(float(x["step_time_s"]) for x in r) / 60
vp, vg = vals(pp), vals(gg)
vrows = "".join(f"<tr><td>{a}</td><td>{x:.3f}</td><td>{y:.3f}</td></tr>\n" for (a, x), (_, y) in zip(vp, vg))
verl = HEAD.format(title="verl quickstart: PPO vs GRPO (2026-12-19)", root="../") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>verl quickstart: PPO vs GRPO on GSM8K</h1>
<p class="meta">2026-12-19 &middot; one run each (no repeats) &middot; small model</p>

<h2>What was run</h2>
<p>The <a href="https://github.com/verl-project/verl">verl</a> quickstart task (GSM8K, Qwen2.5-0.5B-Instruct, batch 256, 2 epochs = {len(pp)} steps)
twice: PPO as in the quickstart (GAE advantage with a learned critic), and GRPO (no critic, 5 sampled responses per prompt,
KL loss with coefficient 0.001). verl commit <code>ce195c9</code>, Docker image <code>verlai/verl:vllm024.dev2</code>, one 96&nbsp;GB GPU on native
Ubuntu 24.04. The same setup failed on Windows + WSL2 (vLLM sleep mode and cross-process weight transfer are not supported there).</p>

<h2>Results</h2>
<img src="../assets/verl_ppo_vs_grpo.png" alt="PPO vs GRPO: train reward, validation accuracy, accuracy vs time">
<table><thead><tr><th></th><th>PPO</th><th>GRPO</th></tr></thead><tbody>
<tr><td>final train reward (step {len(pp)})</td><td>{float(pp[-1]['train_reward']):.3f}</td><td>{float(gg[-1]['train_reward']):.3f}</td></tr>
<tr><td>first step with train reward &ge; 0.4</td><td>{first_ge(pp, .4)}</td><td>{first_ge(gg, .4)}</td></tr>
<tr><td>sum of per-step training time</td><td>{tmin(pp):.1f} min</td><td>{tmin(gg):.1f} min ({tmin(gg)/tmin(pp):.1f}&times;)</td></tr>
</tbody></table>
<table><thead><tr><th>validation step</th><th>PPO accuracy</th><th>GRPO accuracy</th></tr></thead><tbody>
{vrows}</tbody></table>
<p>Per step GRPO learns much faster; per unit of training time PPO reaches about 0.46-0.47 validation accuracy within roughly 11-12 minutes, while GRPO passes that after about 20 minutes and ends higher (0.52-0.53).</p>

<h2>Caveats</h2>
<ul>
<li>The two runs differ in more than the advantage estimator: GRPO also samples 5 responses per prompt (about 5&times; more rollouts per step) and uses a KL loss; the PPO run has no KL term at all (the quickstart's <code>kl_coef</code> has no effect because neither <code>use_kl_in_reward</code> nor <code>use_kl_loss</code> is enabled). This is a comparison of the two recipes, not an ablation.</li>
<li>One run each, no seeds; a 0.5B model on a single task. Wall-clock times (about 17 vs 63 minutes) include start-up and validation; the 4.8&times; figure above is the sum of per-step times.</li>
<li>Validation runs at steps 10, 20, 30, 40, 50 and at the last step (58).</li>
</ul>
""" + FOOT
open("2026-12-19/index.html", "w").write(verl)

open("2026-12-20/index.html", "w").write(entry)
open("index.html", "w").write(index)
open("style.css", "w").write("""body{font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;color:#1d1d1f;background:#fff;margin:0}
main{max-width:760px;margin:0 auto;padding:2rem 1.2rem 4rem}h1{font-size:1.7rem;line-height:1.25}h2{margin-top:2.2rem;font-size:1.25rem}
h3{font-size:1.05rem;margin-top:1.6rem}table{border-collapse:collapse;width:100%;font-size:.92rem;margin:.6rem 0}
th,td{border-bottom:1px solid #ddd;padding:.3rem .5rem;text-align:right}th:first-child,td:first-child{text-align:left}
thead th{border-bottom:2px solid #999}img{max-width:100%;margin:.6rem 0}.meta,.note{color:#555;font-size:.9rem}
code{background:#f3f3f5;padding:0 .25em;border-radius:3px}footer{margin-top:3rem;color:#555;font-size:.85rem;border-top:1px solid #ddd}
a{color:#0b5cad}ul.entries{padding-left:1.1rem}
""")


# 2026-12-22: CartPole ablation. Page text, code and results come from the study-notes repository.
import glob, os, shutil, subprocess
EXP = "../study-notes/rl/experiments/ppo_gae_ablation"
os.makedirs("2026-12-22/results", exist_ok=True)
for f in ["PREREG.md", "ppo_gae_ablation.py", "judge.py", "run_all.sh", "make_fig.py", "fig_ablation.png"]:
    shutil.copy(f"{EXP}/{f}", f"2026-12-22/{f}")
for f in glob.glob(f"{EXP}/results/*"):
    shutil.copy(f, "2026-12-22/results/")
open("/tmp/exp_head.html", "w").write('<meta name="robots" content="noindex, nofollow"><link rel="stylesheet" href="../style.css">')
open("/tmp/exp_before.html", "w").write("<main>")
open("/tmp/exp_after.html", "w").write(FOOT.replace("</main></body></html>", "</main>"))
subprocess.run(["pandoc", f"{EXP}/README.md", "-t", "html5", "--standalone", "--metadata", "pagetitle=GAE and the PPO clip on CartPole (2026-12-22)",
                "--metadata", "lang=en", "-H", "/tmp/exp_head.html", "-B", "/tmp/exp_before.html", "-A", "/tmp/exp_after.html",
                "-o", "2026-12-22/index.html"], check=True)
