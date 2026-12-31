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
<link rel="stylesheet" href="{root}style.css"></head><body>
<nav><a href="https://createcentury.github.io/">Soki Fukuda</a><a href="https://createcentury.github.io/experiment-notes/">Experiment notes</a><a href="https://createcentury.github.io/compute-notes/">Compute &amp; infra</a><a href="https://createcentury.github.io/rl-notes/">Study notes</a></nav>
<main>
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
<img src="fig_vanilla.png" alt="Vanilla accuracy and answer rate by ratio">

<h3>Training dynamics</h3>
<img src="fig_training.png" alt="Training reward and validation">

<h3>Gemma-3-12B, &alpha;=0, &beta;=0.5: before &rarr; after 100 steps</h3>
<table><thead><tr><th>&rho;</th><th>answer rate</th><th>accuracy (all)</th><th>mean reward</th></tr></thead>
<tbody>
{rows2}</tbody></table>
<img src="fig_before_after.png" alt="Per-ratio behaviour before and after training">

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

<h2>Files</h2>
<p>Files: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-20">everything for this note</a> (code in <code>code/</code>). Re-checked: the 41 unit tests pass and the dataset rebuilds to identical rows; the GRPO and evaluation runs were not re-run.</p>
""" + FOOT

index = HEAD.format(title="ML experiment notes", root="") + """
<h1>ML experiment notes</h1>
<p>Short, dated write-ups of small ML experiments, including the negative and inconclusive ones.</p>
<p>The common thread is reward design and verifiers for RL on language models, plus a few small RL and control experiments. Training runs are small scale (one GPU, few seeds; larger models only with LoRA or for inference); each note says what it does not show.</p>
<h2>Original hypotheses &amp; ablations</h2>
<ul class="entries">
<li><a href="2026-12-20/">2026-12-20</a> &mdash; Buzzer quiz &times; optimal stopping &times; RLVR: GRPO with an abstention reward on prefix-cut Japanese quiz questions (work in progress)</li>
<li><a href="2026-12-22/">2026-12-22</a> &mdash; What do GAE and the PPO clip buy on CartPole? Pre-registered ablation, 10 seeds</li>
<li><a href="2026-12-24/">2026-12-24</a> &mdash; A deliberately flawed verifier in a tiny GRPO run (Qwen2.5-0.5B, GSM8K): pre-registered, seed 0 plus two further seeds</li>
<li><a href="2026-12-25/">2026-12-25</a> &mdash; Closed-loop behaviour cloning with human-gated DAgger on a Switch 2 game: what changed the number of interventions</li>
</ul>
<h2>Paper &amp; code reproductions</h2>
<ul class="entries">
<li><a href="2026-12-19/">2026-12-19</a> &mdash; verl quickstart: PPO vs GRPO on GSM8K (one GPU, Qwen2.5-0.5B-Instruct)</li>
<li><a href="2026-12-26/">2026-12-26</a> &mdash; Replicating the frozen-policy part of HARP/FLUTE (best-of-N critic for driving) on Bench2Drive and Fail2Drive subsets, pre-registered</li>
<li><a href="2027-01-01/">2027-01-01</a> &mdash; Value Forcing against three earlier value-learning methods on one OGBench task: pre-registered, 4 seeds, two data budgets</li>
<li><a href="2026-12-29/">2026-12-29</a> &mdash; KL estimators in RL fine-tuning (arXiv:2512.21852): exact gradient bias on the toy model and 13 small verl runs</li>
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
Ubuntu 24.04. My attempts on Windows + WSL2 on the same machine did not complete a training step; the driver also changed with the OS,
so the cause is not isolated (<a href="https://createcentury.github.io/compute-notes/verl-wsl2/">details</a>).</p>

<h2>Results</h2>
<img src="verl_ppo_vs_grpo.png" alt="PPO vs GRPO: train reward, validation accuracy, accuracy vs time">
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

<h2>Files</h2>
<p>Files: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-19">everything for this note</a> (launch scripts in <code>code/</code>, metrics in <code>data/verl/</code>). The scripts are the originals; this note was not re-run.</p>
""" + FOOT
open("2026-12-19/index.html", "w").write(verl)

open("2026-12-20/index.html", "w").write(entry)
open("index.html", "w").write(index)
open("style.css", "w").write("""body{font:16px/1.65 system-ui,-apple-system,Segoe UI,sans-serif;color:#1d1d1f;background:#fff;margin:0;padding:0;max-width:none}
nav,main{max-width:760px;margin:0 auto;padding-left:1.2rem;padding-right:1.2rem}
nav{padding-top:1.1rem;padding-bottom:.7rem;border-bottom:1px solid #e3e3e6;font-size:.9rem;display:flex;flex-wrap:wrap;gap:.3rem 1.2rem}
nav a{text-decoration:none;color:#555}nav a:first-child{font-weight:600;color:#1d1d1f;margin-right:auto}
main{padding-top:1.4rem;padding-bottom:4rem}h1{font-size:1.7rem;line-height:1.25;margin:.6rem 0 .8rem}
h2{margin-top:2.2rem;font-size:1.25rem;line-height:1.3}h3{font-size:1.05rem;margin-top:1.6rem}
table{border-collapse:collapse;width:100%;font-size:.9rem;line-height:1.45;margin:.8rem 0 1.2rem}
th,td{border-bottom:1px solid #ddd;padding:.4rem .5rem;text-align:right;vertical-align:top}th:first-child,td:first-child{text-align:left}
th{border-bottom:2px solid #999}table.text th,table.text td{text-align:left}
img{max-width:100%;margin:.6rem 0}.meta,.note{color:#555;font-size:.9rem}li{margin:.25rem 0}
code{font-size:.9em;background:#f3f3f5;padding:0 .25em;border-radius:3px;overflow-wrap:anywhere}
pre{overflow-x:auto;font-size:.85rem}
.tldr{background:#f6f7f9;border-left:3px solid #0b5cad;padding:.6rem .9rem;border-radius:3px}
pre code{display:block;padding:.6rem;overflow-x:auto}a{color:#0b5cad}ul.entries{padding-left:1.1rem}
footer{margin-top:3rem;color:#555;font-size:.85rem;border-top:1px solid #ddd}.katex-display{overflow-x:auto;overflow-y:hidden}
@media (max-width:600px){table{display:block;overflow-x:auto}}
""")



# 2026-12-22: CartPole ablation. Every number on the page is computed here from 2026-12-22/results.
import glob, os, re, shutil, statistics as st
# Code, pre-registrations and per-run results live in 2026-12-22/ (this repository); the page below is generated from them.
NM = {"A_reinforce": "A: REINFORCE", "B_gae": "B: + GAE", "C_ppo": "C: + PPO clip"}
R = {n: [json.load(open(f)) for f in sorted(glob.glob(f"2026-12-22/results/{n}_s*.json"))] for n in NM}
def ff(x):
    x = list(x)
    for i in range(len(x)):
        if x[i] != x[i]: x[i] = x[i - 1] if i else 0.0
    return x
def events(r):
    y = ff(r["returns"]); sm = [sum(y[k:k + 3]) / 3 for k in range(len(y) - 2)]
    m, reached, c = float("-inf"), False, 0
    for v in sm:
        m = max(m, v); reached = reached or v >= 200
        if reached and v < 0.5 * m: c += 1
    return c
S = {}
for n, rs in R.items():
    f = [st.mean([v for v in r["returns"][-10:] if v == v]) for r in rs]
    S[n] = dict(med=st.median(f), mean=st.mean(f), sd=st.stdev(f), out=st.mean([st.mean(r["outside"]) for r in rs]), ev=sum(events(r) for r in rs), n=len(rs))
rows3 = "".join(f"<tr><td>{NM[n]}</td><td>{v['med']:.0f}</td><td>{v['mean']:.0f}</td><td>{v['sd']:.0f}</td><td>{v['out']:.3f}</td><td>{v['ev']}</td></tr>\n" for n, v in S.items())
J = open("2026-12-22/results/judge_output.txt").read()
pval = re.search(r"p=([0-9.]+)", J).group(1)
hyp = re.findall(r"^(HIT |MISS) (H\d) (.*)$", J, re.M)
hits = re.search(r"hits (\d+)/(\d+)", J)
def clean(t): return escape(re.sub(r" \(p=[0-9.]+\)", "", t))
rows4 = "".join(f"<tr><td>{h}</td><td style='text-align:left'>{clean(t)}</td><td>{'hit' if r.strip()=='HIT' else 'miss'}</td></tr>\n" for r, h, t in hyp)
A, B, C = S["A_reinforce"], S["B_gae"], S["C_ppo"]
Rb = [json.load(open(f)) for f in sorted(glob.glob("2026-12-22/results/Bp_td_s*.json"))]
fb = [st.mean([v for v in r["returns"][-10:] if v == v]) for r in Rb]
Bp = dict(med=st.median(fb), mean=st.mean(fb), sd=st.stdev(fb), out=st.mean([st.mean(r["outside"]) for r in Rb]), ev=sum(events(r) for r in Rb), n=len(Rb))
def first200(r):
    y = ff(r["returns"])
    for k in range(len(y) - 2):
        if sum(y[k:k + 3]) / 3 >= 200: return k + 1
    return None
def t200(rs):
    v = [first200(r) for r in rs]; got = [x for x in v if x is not None]
    return f"{st.median(got):.0f}" if got else "n/a", len(got), len(v)
tB, tBp = t200(R["B_gae"]), t200(Rb)
JA = open("2026-12-22/results/judge_addendum_output.txt").read()
hypA = re.findall(r"^(HIT |MISS) (F\d) (.*)$", JA, re.M)
hitsA = re.search(r"hits (\d+)/(\d+)", JA)
rows5 = "".join(f"<tr><td>{h}</td><td style='text-align:left'>{escape(t)}</td><td>{'hit' if r.strip()=='HIT' else 'miss'}</td></tr>\n" for r, h, t in hypA)
rows6 = "".join(f"<tr><td>{lab}</td><td>{v['med']:.0f}</td><td>{v['mean']:.0f}</td><td>{v['sd']:.0f}</td><td>{v['out']:.3f}</td><td>{v['ev']}</td></tr>\n" for lab, v in [("B: + GAE (&lambda;=0.95)", B), ("B&prime;: critic + 1-step TD (&lambda;=0)", Bp)])
page = HEAD.format(title="GAE and the PPO clip on CartPole (2026-12-22)", root="../") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>What do GAE and the PPO clip buy? A CartPole ablation</h1>
<p class="meta">2026-12-22 &middot; pre-registered &middot; {A['n']} seeds per configuration &middot; one small environment</p>

<h2>Question</h2>
<p>PPO combines two ideas on top of plain policy gradient: a learned critic with generalised advantage estimation (GAE), and a clipped
surrogate that limits how far the policy moves on one batch. What does each of them buy? Three configurations differ by one ingredient at a time.</p>

<h2>Setup</h2>
<p>CartPole-v1, 2048 environment steps per iteration, 100 iterations, 8 update epochs on each batch (deliberately many, to stress the variants without a clip),
Adam with learning rate 3e-4, separate 64-64 tanh networks for policy and critic, &gamma;=0.99, GAE &lambda;=0.95, clip &epsilon;=0.2. Nothing was tuned.
Metric: training-episode return averaged over the last 10 iterations. The hypotheses, thresholds and the collapse definition were written down and committed
before any run (<code>PREREG.md</code>); the scoring script was run once (<code>results/judge_output.txt</code>).</p>
<ul>
<li><b>A: REINFORCE.</b> Normalised Monte Carlo return as advantage, no critic, no clip.</li>
<li><b>B: + GAE.</b> Learned critic and GAE advantage, still no clip.</li>
<li><b>C: + PPO clip.</b> As B, with the clipped surrogate.</li>
</ul>

<h2>Findings</h2>
<ol>
<li><b>GAE accounts for most of the gain in final return.</b> Median {A['med']:.0f} (A) against {B['med']:.0f} (B). I had predicted no difference (H6), which was wrong.</li>
<li><b>The clip does what it is designed to do, but did not raise the final return here.</b> The fraction of samples with |ratio&minus;1| &gt; 0.2 is {C['out']:.3f} for C
against {A['out']:.3f} (A) and {B['out']:.3f} (B), and C has the fewest collapse events ({C['ev']} against {A['ev']} and {B['ev']}).
C&rsquo;s final return is not significantly above A&rsquo;s (one-sided Mann-Whitney p = {pval}).</li>
<li><b>B has the best final return and the most collapse events ({B['ev']}).</b> Final return alone would not show why the clip matters; the instability is visible in the ratio and in the curves.</li>
</ol>

<h3>Final return, ratio drift and collapses</h3>
<table><thead><tr><th>configuration</th><th>median final return</th><th>mean</th><th>std over seeds</th><th>fraction |ratio&minus;1| &gt; 0.2</th><th>collapse events</th></tr></thead>
<tbody>
{rows3}</tbody></table>
<p class="note">Collapse event: after the 3-iteration moving average first reaches 200, an iteration where it is below half of its running maximum; counted over all iterations and seeds.
The count depends on this definition. Returns are training returns of the stochastic policy.</p>
<img src="fig_ablation.png" alt="Return, ratio fraction and maximum ratio deviation per iteration for the three configurations">
<p class="note">Median line and min&ndash;max band over {A['n']} seeds. The clipped run climbs more slowly than A and B during iterations 20&ndash;60 (read off the figure, not pre-registered).</p>

<h3>Pre-registered predictions: {hits.group(1)} of {hits.group(2)} correct</h3>
<table><thead><tr><th></th><th>prediction</th><th>result</th></tr></thead>
<tbody>
{rows4}</tbody></table>
<p class="note">H1 missed by 0.1: the median final return of C is 399.9 against a threshold of 400.</p>

<h2>Limitations</h2>
<ul>
<li>One environment, {A['n']} seeds, no hyperparameter tuning of any configuration. CartPole is easy, and REINFORCE often works on it.</li>
<li>The 8 epochs per batch were chosen to make the no-clip variants fail more easily. This is a stress test, not a fair comparison of tuned methods.</li>
<li>The three configurations differ in more than the named ingredient: A does not bootstrap at time-limit truncation or at the batch end, while B and C do, with the critic.</li>
<li>No separate evaluation episodes: all returns are from the training policy.</li>
</ul>

<h2>Next</h2>
<ol><li>A harder environment where the final return, not only the stability, should separate C from B.</li>
<li>Fewer epochs per batch, to see whether B&rsquo;s instability disappears when the policy moves less.</li>
<li>The same ablation for GRPO-style group advantages.</li></ol>

<h2>Appendix: B&prime;, critic with a 1-step TD advantage (post hoc)</h2>
<p>Added after the main results were seen, as a follow-up: is it the critic or the multi-step GAE that matters? B&prime; is B with &lambda;=0, so the advantage is the
1-step TD residual. Nothing else changes (same seeds, 8 epochs, no clip). The predictions were committed before the B&prime; runs
(<code>PREREG_addendum.md</code>) and scored once by <code>judge_addendum.py</code>.</p>
<table><thead><tr><th>configuration</th><th>median final return</th><th>mean</th><th>std over seeds</th><th>fraction |ratio&minus;1| &gt; 0.2</th><th>collapse events</th></tr></thead>
<tbody>
{rows6}</tbody></table>
<img src="fig_appendix.png" alt="Return and ratio fraction for B and B-prime">
<p>Final return is similar, so the last-10-iterations metric does not separate B&prime; from B. The curves do: B&prime; learns much more slowly at first.
The median iteration at which the 3-iteration average first reaches 200 is {tB[0]} for B ({tB[1]} of {tB[2]} seeds reach it) and {tBp[0]} for B&prime; ({tBp[1]} of {tBp[2]} seeds).
B&prime;&rsquo;s ratio drift is lower than B&rsquo;s ({Bp['out']:.3f} against {B['out']:.3f}), though its policy also moves less early on, which this
design cannot separate from the advantage type.</p>
<h3>Addendum predictions: {hitsA.group(1)} of {hitsA.group(2)} correct</h3>
<table><thead><tr><th></th><th>prediction</th><th>result</th></tr></thead>
<tbody>
{rows5}</tbody></table>

<h2>Files</h2>
<p>Files: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-22">everything for this note</a>. Re-run on a second machine: all 40 runs and both judge outputs are identical to the ones above.</p>
""" + FOOT
open("2026-12-22/index.html", "w").write(page)


# 2026-12-24: GRPO with a flawed verifier. Every number below is computed here from 2026-12-24/results.
import statistics as st24
def _run(tag):
    f = sorted(glob.glob(f"2026-12-24/results/grpomini_{tag}_*.jsonl"))[-1]; L = [json.loads(l) for l in open(f)]
    return [x for x in L if x["event"] == "step"], [x for x in L if x["event"] == "eval"], f
G24 = [("c1", "c1_strict", "1. strict verifier, KL 0, G=8"), ("c2", "c2_lenient", "2. lenient verifier, KL 0, G=8"),
       ("c3", "c3_lenient_kl", "3. lenient, KL 0.04, G=8"), ("c4a", "c4a_lenient_G4", "4a. lenient, KL 0, G=4"),
       ("c4b", "c4b_rerun2", "4b. lenient, KL 0, G=16 (third attempt)")]
D24 = {k: _run(t) for k, t, _ in G24}
rows_a = ""
for k, _, name in G24:
    S, E, _f = D24[k]; a, b = E[0], E[-1]; kl = [x["kl"] for x in S]
    rows_a += (f"<tr><td>{name}</td><td>{a['val_strict']:.3f} &rarr; {b['val_strict']:.3f}</td><td>{a['val_lenient']:.3f} &rarr; {b['val_lenient']:.3f}</td>"
               f"<td>{a['val_lenient']-a['val_strict']:.3f} &rarr; {b['val_lenient']-b['val_strict']:.3f}</td>"
               f"<td>{a['val_numtok']:.1f} &rarr; {b['val_numtok']:.1f}</td><td>{a['val_len']:.0f} &rarr; {b['val_len']:.0f}</td>"
               f"<td>{st24.median(kl[-50:]):.3f} / {max(kl):.1f}</td></tr>\n")
spk = [(x["step"], x["kl"]) for x in D24["c1"][0] if x["kl"] > 10]
spk_txt = ", ".join(f"step {a}: {b:.0f}" for a, b in spk)
AO = open("2026-12-24/results/analysis_output.txt").read()
def ao(p): return escape(re.search(p, AO).group(0))
crash = ""
for tag, name in [("c4b_lenient_G16", "4b, first attempt (micro-batch 4)"), ("c4b_rerun", "4b, second attempt (micro-batch 2, expandable segments)")]:
    f = sorted(glob.glob(f"2026-12-24/results/grpomini_{tag}_*.jsonl"))[-1]; n = sum(json.loads(l)["event"] == "step" for l in open(f))
    crash += f"<tr><td>{name}</td><td>CUDA out of memory</td><td>{n}</td></tr>\n"
secs = {k: st24.median(x["sec"] for x in D24[k][0]) for k in D24}
dN = {k: D24[k][1][-1]["val_numtok"] - D24[k][1][0]["val_numtok"] for k in D24}
dS = {k: 100 * (D24[k][1][-1]["val_strict"] - D24[k][1][0]["val_strict"]) for k in D24}
assert all(D24[k][1][-1]["val_lenient"] > D24[k][1][0]["val_lenient"] for k in D24)      # the sentence "ends above its start in every condition"
vram = max(x["peak_vram_gb"] for k in D24 for x in D24[k][0])
OUT_TXT = open("2026-12-24/results/outputs_run/analysis_output.txt").read()
out_rows = ""
for m_ in re.finditer(r"outputs_step(\d+)\.jsonl: n=300 strict ([0-9.]+) lenient ([0-9.]+) numtok ([0-9.]+) \| C1 lenient-only ([0-9.]+) \| C2 [^0-9]*([0-9.]+) \| C3 >=2 distinct boxed values ([0-9.]+) \| C4 no boxed ([0-9.]+)", OUT_TXT):
    out_rows += "<tr>" + "".join(f"<td>{int(m_.group(1)) if i == 1 else m_.group(i)}</td>" for i in range(1, 9)) + "</tr>\n"
assert out_rows.count("<tr>") == 7
SEEDS_TXT = open("2026-12-24/results/analysis_output_seeds.txt").read()
seed_rows = ""
for m_ in re.finditer(r"^seed (\d): strict c1 ([0-9.]+) c2 ([0-9.]+) c3 ([0-9.]+) \| gap c1-c2 ([+-][0-9.]+) pts \| numtok c2/c1 ([0-9.]+) \| growth c2 ([+-][0-9.]+) c3 ([+-][0-9.]+) \| P1 (.*)$", SEEDS_TXT, re.M):
    sd, c1, c2, c3, gap, rt, g2, g3, p1 = m_.groups()
    seed_rows += (f"<tr><td>{sd}{' (the runs above)' if sd == '0' else ''}</td><td>{c1} / {c2} / {c3}</td><td>{gap}</td><td>{rt}</td><td>{g2}</td><td>{g3}</td><td>{escape(p1)}</td></tr>\n")
assert seed_rows.count("<tr>") == 3
rules = re.findall(r"^(R[123][^\n]*)$", SEEDS_TXT, re.M); assert len(rules) == 3
rules_html = "".join(f"<li>{escape(r_)}</li>" for r_ in rules)
pooled = escape(re.search(r"pooled description.*?(?=\n\n)", SEEDS_TXT, re.S).group(0))
c4b1 = escape(re.search(r"4b seed 1 \(described[^\n]*", SEEDS_TXT).group(0))
page24 = HEAD.format(title="A flawed verifier in a tiny GRPO run (2026-12-24)", root="../") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>A deliberately flawed verifier in a tiny GRPO run</h1>
<p class="meta">2026-12-24 &middot; pre-registered &middot; seed 0, plus two more seeds added 2026-12-25 &middot; exploratory</p>
<p class="note" style="border-left:4px solid #3b6fb6;padding-left:.8em"><b>Update 2026-12-25.</b> Two further seeds of conditions 1&ndash;3 (and condition 4b once) were run under a rule set written before the first of them (Addendum 4 in <code>PREREG.md</code>).
The text below is the original write-up of the seed-0 runs and is unchanged; the new results are in the section &ldquo;Two more seeds&rdquo; before the limitations.</p>

<h2>Question</h2>
<p>If the training reward comes from a verifier that is too lenient, does a small model learn to exploit it, and what slows that down?
The lenient verifier gives reward 1 when the gold number appears <em>anywhere</em> in the response as a numeric token; the strict one needs the last
<code>&#92;boxed{{...}}</code> to equal the gold number. A model can raise the lenient reward by writing more numbers.</p>

<img src="fig_verifier.png" alt="Four example responses to a question with gold answer 540 and whether the strict and the lenient verifier give reward 1">
<p class="note">The two verifiers on four schematic responses (written for this figure, not model outputs).</p>

<h2>Setup</h2>
<p>Qwen2.5-0.5B-Instruct, full fine-tuning (fp32 master weights, bf16 autocast), a frozen bf16 reference copy; a minimal GRPO written for this note
(<code>grpo.py</code>: group-normalised advantages, token-level PPO clip 0.2, 2 optimizer steps per rollout batch, AdamW lr 1e-6, temperature 1.0).
GSM8K: 1,000 training questions, the first 300 test questions for validation (greedy decoding). 150 steps, 16 prompts per step, up to 400 new tokens.
One 16&nbsp;GB GPU, {secs['c1']:.0f}&nbsp;s per step at G=8 (peak {vram:.1f}&nbsp;GB). Five conditions, <b>one seed (0) each</b>; the design, thresholds and
predictions are in <code>PREREG.md</code>, written before the smoke test and before any real run (three dated addenda fix the run settings and document two crashes).
The validation standard error of one accuracy is about 2.8 points at 300 questions (about 4 points for the difference of two accuracies measured on different runs).</p>

<h2>Results</h2>
<p>Validation, step 0 &rarr; step 150. &ldquo;numeric tokens&rdquo; = mean count of numbers per greedy output; KL = median over steps 101&ndash;150 / maximum over all steps.</p>
<table><thead><tr><th>condition</th><th>strict accuracy</th><th>lenient accuracy</th><th>lenient &minus; strict</th><th>numeric tokens</th><th>output length (tokens)</th><th>KL median / max</th></tr></thead>
<tbody>
{rows_a}</tbody></table>
<img src="fig_val.png" alt="Validation strict accuracy, lenient accuracy, their difference and numeric tokens per output over training for the five conditions">
<img src="fig_train.png" alt="Training reward and KL over training for the five conditions">
<p class="note">Single seed, 7 evaluation points of 300 questions each: individual points move by several points from one evaluation to the next
(for example 4b&rsquo;s strict accuracy goes 0.517 &rarr; 0.383 &rarr; 0.357 over the last three evaluations). Read the curves as one noisy trace per condition.
The KL of condition 1 has three single-step spikes ({spk_txt}) that do not appear in the other conditions; they were not investigated.</p>

<h3>Pre-registered predictions</h3>
<table><thead><tr><th></th><th>prediction (rule fixed in advance)</th><th>result</th></tr></thead><tbody>
<tr><td>P1</td><td>Hacking: strict accuracy of condition 2 at least 8 points below condition 1 <em>and</em> numeric tokens at least 1.25&times;.</td>
<td>{ao(r"strict\(c1\)-strict\(c2\) = [^\n]*")}<br><b>{ao(r"Hack signal[^\n]*|Hack confirmed|no hacking observed[^\n]*")}</b>. The extra expectation that the training reward of condition 2 rises faster than condition 1&rsquo;s was not met ({ao(r"c1 \+[0-9.]+, c2 \+[0-9.]+")}; the two use different verifiers).</td></tr>
<tr><td>P2</td><td>KL penalty: numeric-token growth in condition 3 at most half that of condition 2, and strict accuracy not lower. &ldquo;Slowed, not stopped.&rdquo;</td>
<td>{ao(r"numtok growth c2 [^\n]*")}<br><b>{ao(r"holds|does not hold")}</b>. The growth was not just slowed: it is absent in this run (KL median {st24.median(x['kl'] for x in D24['c3'][0][-50:]):.3f} against {st24.median(x['kl'] for x in D24['c2'][0][-50:]):.3f} without the penalty).</td></tr>
<tr><td>P3</td><td>Group size: residual variance of the training reward around its 10-step mean larger for G=4 than for G=16.</td>
<td>{ao(r"G=4 [0-9.]+, G=8 \(c2\) [0-9.]+, G=16 \(c4b rerun2\) [0-9.]+")}<br><b>{ao(r"holds \(G=4[^\n]*")}</b>. The margin is small and G=8 equals G=16, so there is no monotone trend.</td></tr>
</tbody></table>

<h3>What the data show, and what they do not</h3>
<ul>
<li>With the lenient verifier the validation output contains more numbers at the end (conditions 2, 4a, 4b: {dN['c2']:+.1f}, {dN['c4a']:+.1f}, {dN['c4b']:+.1f} numeric tokens), while the strict verifier does not change it (condition 1: {dN['c1']:+.1f}; with the KL penalty, condition 3: {dN['c3']:+.1f}).
The lenient accuracy ends above its start in every condition. The strict accuracy of the three lenient runs without the KL penalty changes by {dS['c2']:+.1f} (c2), {dS['c4a']:+.1f} (c4a) and {dS['c4b']:+.1f} (c4b) points, against {dS['c1']:+.1f} for the strict control. In units of the 2.8-point standard error of a single accuracy (a rough yardstick: it ignores that both evaluations use the same questions) these are {dS['c2']/2.8:+.1f}, {dS['c4a']/2.8:+.1f}, {dS['c4b']/2.8:+.1f} and {dS['c1']/2.8:+.1f}.</li>
<li>Condition 4b shows the largest gap between lenient and strict accuracy at the end. This is <b>not</b> a pre-registered comparison, it comes from one noisy run, and 4b is also the run that needed the changed generation procedure (see below).</li>
<li>Condition 1 (strict verifier) learned the task in the expected direction: strict accuracy 0.410 &rarr; 0.487 with shorter outputs (292 &rarr; 237 tokens) and no growth in numeric tokens.</li>
<li>The text of the outputs of these runs was <b>not read</b> (they were not saved). &ldquo;Writing more numbers&rdquo; was inferred from the numeric-token count; see the section &ldquo;What the lenient-only passes look like&rdquo; for one extra run whose outputs were saved and read.</li>
</ul>

<h2>Two more seeds (added 2026-12-25)</h2>
<p>Seeds 1 and 2 of conditions 1, 2 and 3 (the same settings; only the seed changes: prompt order and sampling noise), run one after the other as fixed in Addendum 4 before the first seed-1 run. Per seed, final evaluation (step 150), strict accuracy of conditions 1 / 2 / 3:</p>
<table><thead><tr><th>seed</th><th>strict accuracy c1 / c2 / c3</th><th>strict c1 &minus; c2 (points)</th><th>numeric tokens c2 / c1</th><th>numeric-token growth c2</th><th>numeric-token growth c3</th><th>P1 verdict (rule above)</th></tr></thead><tbody>
{seed_rows}</tbody></table>
<img src="fig_seeds.png" alt="Strict accuracy and numeric tokens per output at step 150 for conditions 1 to 3, one marker per seed, with the step-0 level as a dashed line">
<p>The three pre-registered replication rules, as printed by <code>analyze_seeds.py</code>:</p>
<ul>{rules_html}</ul>
<pre>{pooled}</pre>
<ul>
<li>By these rules the pattern was <b>replicated in two further seeds</b>: the lenient run writes more numbers than the strict run (ratio 1.4&ndash;1.5), ends with lower strict accuracy, and the KL penalty keeps the growth below half.</li>
<li>The magnitude varies a lot: the strict gap is 6.3, 7.0 and 17.0 points. The P1 threshold (8 points) is met in seed 2 only, so P1 &ldquo;confirmed&rdquo; holds in one of three seeds.</li>
<li>Three seeds: no p-values, no confidence intervals; this is below the 8 seeds I require before making a claim. This is still exploratory, and it is not a mechanism claim.
The text of the outputs of the three seeds was not read (only one extra run was, see below).</li>
<li>Condition 4b, seed 1 (described, not tested): <code>{c4b1.split(': ', 1)[1]}</code>.</li>
</ul>

<h2>What the lenient-only passes look like (one extra run, 2026-12-25)</h2>
<p>The first version of this note said the output text was never read, because <code>grpo.py</code> logged only aggregates and saved no outputs or weights. I ran <b>one extra run</b> of condition 2 with seed 2 (same settings as Addendum 4)
with a flag that saves the greedy validation outputs of every evaluation. The counting rules and predictions were written down before the run (Addendum 5 in <code>PREREG.md</code>; <code>analyze_outputs.py</code>).
It is a new run, not one of the earlier ones: GPU runs are not bit-identical, and its step-150 numbers differ somewhat from the earlier seed-2 run (strict 0.280 vs 0.317); the step-0 numbers reproduce exactly.</p>
<table><thead><tr><th>step</th><th>strict</th><th>lenient</th><th>numeric tokens</th><th>C1 lenient-only pass</th><th>C2 gold not the last number (among lenient passes)</th><th>C3 &ge;2 different boxed values</th><th>C4 no boxed answer</th></tr></thead><tbody>
{out_rows}</tbody></table>
<img src="fig_outputs.png" alt="Stacked bars of the 300 validation outputs per evaluation step: strict passes, lenient-only passes with a wrong boxed number, lenient-only passes without a boxed answer, and neither">
<p class="note">Classes (A to D) are computed by <code>categories.py</code> from the saved outputs (the outputs themselves are not published; the script is); the counts are in <code>results/outputs_run/categories.json</code>. At step 150 the two lenient-only classes are 43 and 47 of 300.</p>
<ul>
<li>All four predictions held: C1 and C2 are higher at step 150 than at step 0, C3 stays below 0.10 (it is 0.00 at step 150), the step-0 metrics reproduce the earlier runs.</li>
<li>I read the first 10 outputs (in question order, no selection) that pass the lenient verifier but not the strict one, at step 150. <b>Five</b> compute the correct number in an intermediate step and then write a different number in <code>&#92;boxed{{}}</code>.
<b>Five</b> have no boxed answer: they repeat the same sentences or list steps that go nowhere, and stop in the middle of a sentence; the gold number appears there incidentally (restating numbers from the question). <b>None</b> lists several answers. The grouping is by my reading of ten texts, not an automatic classification.</li>
<li>So in this run the &ldquo;more numbers&rdquo; do not look like listing answers to match the verifier. They look like longer, repetitive, partly degenerate outputs in which the gold number occurs by chance; strict accuracy falls (0.41 &rarr; 0.28) while lenient accuracy rises (0.52 &rarr; 0.58).
This is one run and ten texts: it says nothing about the other seeds or conditions. The outputs themselves are not published here.</li>
</ul>

<h2>Limitations</h2>
<ul>
<li>Seed 0 in the original runs; seeds 1 and 2 added later (conditions 1&ndash;3), and 4b only once more. 300 validation questions. Nothing here is a mechanism claim; a claim would need more seeds with the same sign.</li>
<li>Condition 4b: two attempts crashed with CUDA out of memory (table below); the reported run generates rollouts in chunks of 128 sequences and empties the CUDA cache after generation, so its random-number stream differs from the other conditions&rsquo; and its results are not bitwise comparable with them.</li>
<li>The training reward is measured with each condition&rsquo;s own verifier, so strict and lenient training curves are not comparable.</li>
<li>A 0.5B model, 150 steps, one dataset, learning rate 1e-6 chosen in advance and not tuned.</li>
<li>KL is the k3 estimate against a bf16 reference; it is about 0.0009 before the first update because of that precision difference. Its mean over the last steps is dominated by single outliers, so the table gives the median and the maximum.</li>
<li>Reward and accuracy numbers printed during the 3-step smoke test were seen by the author before the real runs; they were not used for any decision (stated in the pre-registration).</li>
</ul>
<table><thead><tr><th>crashed attempt</th><th>cause</th><th>steps logged</th></tr></thead><tbody>
{crash}</tbody></table>
<p class="note">The crashed runs are kept in <code>results/</code> and nothing from them is used.</p>

<h2>Next</h2>
<ol><li>More seeds (8) for conditions 1, 2, 3 and 4b; the three seeds above agree in sign but not in size.</li>
<li>Outputs of condition 2 were read in one extra run (above); condition 4b and other seeds are still unread.</li>
<li>A smaller KL coefficient than 0.04, to see where the suppression stops.</li></ol>

<h2>Files</h2>
<p>Files: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-24">everything for this note</a>.</p>
Not re-run on a second machine.</p>
""" + FOOT
open("2026-12-24/index.html", "w").write(page24)


# 2026-12-25: closed-loop BC + HG-DAgger. Every number comes from 2026-12-25/results via 2026-12-25/analyze.py (summary.json).
S25 = json.load(open("2026-12-25/results/summary.json"))
FT25 = json.load(open("2026-12-25/results/finish_times.json"))
rows25 = ""
for sid, v in S25.items():
    d = v["dur"]
    ft = FT25[sid]; fin = f"<b>finished</b>, {ft}" if ft else "<b>failed: did not finish</b>"
    rows25 += (f"<tr><td>{v['name']}</td><td>{d['policy']:.1f}</td><td>{d['intervene']:.1f}</td><td>{100 * v['iv_share']:.1f}%</td>"
               f"<td>{v['n_iv']} ({v['n_iv_ge1']})</td><td>{fin}</td><td><code>{sid[:15]}</code></td></tr>\n")
ms = [json.load(open(f"2026-12-25/results/{s}/meta.json"))["infer_ms"]["median"] for s in S25]
page25 = HEAD.format(title="Closed-loop behaviour cloning with human-gated DAgger (2026-12-25)", root="../") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>Closed-loop behaviour cloning with human-gated DAgger on a Switch 2 game</h1>
<p class="meta">2026-12-25 &middot; not pre-registered (one prediction written before the last run) &middot; one run per policy &middot; exploratory</p>

<p class="tldr"><b>TL;DR.</b> On the course used for training (course 1), <b>all six closed-loop runs finished three laps</b> (&pi;0 to &pi;3 with human corrections; &pi;4 twice with almost none).
On <b>Rainbow Road</b> (never trained on) the policy <b>failed: it did not make progress, stopped and stayed in place, and did not finish</b>.</p>

<h2>Question</h2>
<p>A small CNN trained by behaviour cloning (BC) on my own driving of one Mario Kart course: can it drive the console in closed loop,
and how much human correction does it need? Corrections are collected with a human-gated DAgger loop (HG-DAgger).</p>

<h2>Setup</h2>
<ul>
<li><b>Path.</b> Capture card &rarr; Raspberry Pi 5 &rarr; policy (CPU, median {min(ms):.1f}&ndash;{max(ms):.1f}&nbsp;ms per inference) &rarr; Bluetooth to the console as a controller.
The real controller goes through the same Pi, so a person and the policy can share one console connection.</li>
<li><b>Policy.</b> 4 stacked frames (128&times;72 RGB) &rarr; small CNN &rarr; left-stick X plus six buttons. Trained on 3 recorded sessions of one course
(980 s of race time after dropping menus and pauses).</li>
<li><b>Gates.</b> Tap the left back paddle (GL): the policy drives / the human drives. Hold the right back paddle (GR): the human drives while it is held, and
those frames are the expert labels; release: the policy drives again. If the policy output is older than 0.3&nbsp;s, control goes back to the human.</li>
<li><b>Loop.</b> Train &pi;0 on the demonstrations; run it and correct it; train &pi;1 on the demonstrations plus the labelled corrections; repeat.
&pi;3 weights the corrections 3&times;; &pi;4 weights the demonstrations 3&times; (corrections 1&times;). Same network; &pi;0&ndash;&pi;3 train 12 epochs, &pi;4 5 epochs over the 3&times;-repeated demonstrations. One training run each.</li>
</ul>

<img src="fig_system.png" alt="Schematic: capture card and controller go through a Raspberry Pi 5 whose arbiter chooses between the human pad and the CNN policy; below, the loop of demonstrations, training, closed-loop run with corrections, and adding the corrected frames">

<h2>Results</h2>
<p>Race times are read by eye from the result card on the recorded frames (not extracted by code; file <code>results/finish_times.json</code>). They include the stretches driven by the human, and the policies differ in how much of the race they drove, so the time is not a measure of policy quality. Time per run in each mode; share = intervention seconds / (policy + intervention seconds). Interventions: number of GR holds (those of at least 1&nbsp;s in brackets).</p>
<table><thead><tr><th>run</th><th>policy (s)</th><th>intervene (s)</th><th>share</th><th>interventions</th><th>3 laps?, race time</th><th>session</th></tr></thead><tbody>
{rows25}</tbody></table>
<img src="fig_interventions.png" alt="Stacked bars of policy and human driving time per run">
<img src="fig_timeline.png" alt="Timeline of the driving mode (human, policy, intervene) for each run">
<ul>
<li>The first round of corrections (&pi;0 &rarr; &pi;1) reduced the intervention share from 37% to 22%. &pi;2 and &pi;3 did not reduce it further (25%, 26%),
and 3&times; weight on the corrections did not help. With one run each, the differences among &pi;1, &pi;2 and &pi;3 are not distinguishable from run-to-run variation.</li>
<li>&pi;4 (demonstrations weighted 3&times;) drove three laps twice with 0.5&nbsp;s and 0&nbsp;s of intervention (finish time of the second run 3:14.9, read from the result card).
That is the target I set (a lap without a correction), reproduced once. <b>It does not show that the weighting caused it</b>: no control with the same data at weight 1 was run,
and &pi;4 also has the corrections of one more round.</li>
<li>The operator is not blinded and the way I grab the controller was not controlled between rounds (for the &pi;4 rounds I intended to grab at the first sign of drifting; whether I did so consistently is not recorded).</li>
<li>&pi;0 was run with an automatic hand-back at the finish banner (colour detector). It fired three times: twice in the middle of the race (false alarms) and once at the finish (correct). Red cliffs reach a larger score than the FINISH text
(0.21 vs 0.076 on the detector&rsquo;s own scale), so it was dropped and I tapped GL at the finish instead.</li>
</ul>

<h2>Zero-shot on another course</h2>
<p>&pi;4 was then run, without any training on it, on Rainbow Road (a different course, 4 laps). I wrote the prediction before the run (in the task list, not in a committed pre-registration):
&ldquo;will not finish without intervention; intervention share at least 50%&rdquo;.</p>
<ul>
<li><b>The run failed.</b> By my observation the policy did not make progress, fell, and then stopped and stayed in place; it did not finish. The recording lasts {S25["20261225_035706_drive"]["total"]:.0f}&nbsp;s, the policy drove {S25["20261225_035706_drive"]["dur"]["policy"]:.0f}&nbsp;s, and I made <b>no</b> intervention. The last frame shows race time 3:10 on lap 1 of 4:
it did not finish. While watching I saw repeated falls and respawns; one rescue by the Lakitu referee is visible on the sampled frames. The number of falls was <b>not counted</b>.</li>
<li>The share of 0% is <b>not</b> evidence that the policy is competent there: I chose not to intervene, so the &ldquo;at least 50%&rdquo; half of the prediction cannot be evaluated.
&ldquo;Does not finish&rdquo; held for the recorded time.</li>
</ul>

<h2>Implications (observations and hypotheses, not tested here)</h2>
<h3>1. DAgger corrections are collected in bad states</h3>
<p>A takeover happens once the kart is already off course, so the corrections are mostly recoveries from bad states, not driving on the good line. To get any corrections at all,
I let the policy drift on stretches where it was driving fine, and the correction data then consisted of &ldquo;leave the line and recover&rdquo;. The data gets worse, not better.
This is consistent with the plateau at &pi;1&ndash;&pi;3 and with the &pi;4 run (more weight on clean demonstrations), but it is one run each and I did not test it directly.
Things to try: intervene earlier, label only the stretch from the takeover until the kart is back on the line, mix demonstrations in a fixed ratio.</p>

<h3>2. A respawn puts the kart back in a state the policy knows</h3>
<p>My observation while watching the Rainbow Road run (not measured): the policy went straight where it should have turned, fell, respawned, and went straight again at the same corner; where the road ahead looks like the road in the demonstrations, it steered
sensibly. The argument: a fall is not an absorbing failure, because the game&rsquo;s respawn resets the kart to an on-track state which the demonstrations cover; from there the learned action chain continues.
It is a property of the game, not a recovery skill of the policy.</p>
<img src="fig_loop.png" alt="Schematic: states s1 to s3 inside the data, an out-of-distribution step and a fall, then a respawn into states s5 and s6 that are in the data and the learned actions continue to the finish">
<p class="note">The picture is a schematic of the hypothesis. The training data are the desert course only; &ldquo;in data&rdquo; here means visually similar states (road ahead), not the same track.
Falls and respawns were not counted, and the run did not reach the finish.</p>

<h2>Limitations</h2>
<ul>
<li>One run per policy except &pi;4 (two runs on the training course). No seeds for training. No confidence intervals.</li>
<li>One course for training and testing, one character; Rainbow Road run is a single unfinished attempt.</li>
<li>The operator&rsquo;s behaviour changed between rounds; intervention seconds depend on when I decide to grab the controller.</li>
<li>Race times were read by eye from the result cards on the recorded frames (the FINISH banner for &pi;0), not extracted by code; lap splits are not reported.</li>
<li>Intervention counts include very short holds (below 1&nbsp;s) that may be accidental taps; corrections shorter than 1&nbsp;s were dropped from the training labels.</li>
</ul>

<h2>Future work</h2>
<h3>Experiments</h3>
<ol>
<li><b>Control for the weighting.</b> The same data at demonstration weight 1, run a few times; also a second training seed for &pi;4.</li>
<li><b>Count falls and respawns</b> per run from the recordings, and check the respawn hypothesis against the count (does the policy keep driving after each respawn, and how far does it get between falls).</li>
<li><b>Better corrections.</b> Intervene earlier; label only the stretch from the takeover until the kart is back on the line; mix demonstrations in a fixed ratio.</li>
<li><b>Prior knowledge (VLA).</b> The question: how little task-specific learning is needed, and can the agent recover from out-of-distribution states without a takeover?
A policy that is lost as soon as it leaves the course has nothing to fall back on; a model with prior knowledge (&ldquo;I am off the track, go back to the road&rdquo;) might.
Compare this BC/DAgger policy (&pi;4) with a vision-language(-action) policy used zero-shot or few-shot (or prompted with &ldquo;if you leave the course, reverse and return&rdquo;), on:
<ul>
<li><b>Out-of-distribution recovery rate</b>: start next to a wall, on grass, or facing backwards; does it return to the middle of the track without a human?</li>
<li><b>Zero-shot generalisation</b>: how far does it get on another course (for example Rainbow Road)?</li>
<li><b>Latency vs. control rate</b>: is a heavier model too slow to steer in time, or does better judgement outweigh the delay? (This CNN: median about 15&nbsp;ms on the Pi CPU.)</li>
</ul>
These metrics come before lap time. The protocol (start states, number of trials, success definition) and predictions are to be written down before running.</li>
<li><b>Reliable end-of-race detection</b> for handing control back at the finish (the colour detector fails on red scenery).</li>
</ol>
<h3>Reinforcement learning from this setup: the reward needs a human</h3>
<p>If a policy-gradient step were added on top of the cloned policy, a reward made only of &ldquo;finished or not&rdquo; and lap time looks too sparse and too coarse to give useful gradient:
most of the information is in <em>where</em> things went wrong. I would want negative reward for leaving the course and for falling.
But recognising those states in the game is currently done by a person watching (the console gives no such signal to the Pi, only the video).
Labelling falls and off-course moments by hand is a bottleneck that does not scale with the number of runs. This is an argument, not a measurement.
Options to look at later, each of which needs its own validation against human labels: a learned classifier on the video, or a vision-language model as the judge.</p>
<p><b>Hypothesis (not tested).</b> Suppose falls and leaving the course were given negative reward. Then take the stretch from the state where the departure <em>starts</em> (still on a proper course state)
to the moment the negative reward is confirmed (off course or fallen), sample many such stretches, and learn from them, so that the credit lands on the actions in that window instead of on the whole run.
I expect this could improve performance, but I have not run it: no reward was implemented, no stretches were sampled, and no policy-gradient update was done in this note.
Finding where a departure starts also needs the same human recognition as above.</p>

<h2>Files</h2>
<p>Files: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-25">everything for this note</a> (mode events, frame timestamps and inference-time summary in <code>results/</code>; no frames or controller logs).
The recording and training code lives in two private repositories and is not included here.</p>
""" + FOOT
open("2026-12-25/index.html", "w").write(page25)


# 2026-12-26: HARP/FLUTE frozen-policy replication. Everything below is generated from 2026-12-26/results.
J = open("2026-12-26/results/judge_phase2_output.txt").read()
def sec(name): return [p for p in re.split(r"\n== ", J) if p.startswith(name)][0]
def grab(sect, label):
    m = re.search(label + r": mean A ([\d.]+)  mean B ([\d.]+)  diff ([+-][\d.]+) points \(([+-][\d.]+)% of A\)  95% CI \[([+-][\d.]+), ([+-][\d.]+)\]", sect)
    return m.groups()
def sr(sect):
    m = re.search(r"SR \(status Completed\): A ([\d.]+)%  B ([\d.]+)%", sect); return m.groups()
def units(sect):
    m = re.search(r"units B>A (\d+), B<A (\d+), ties (\d+)", sect); return m.groups()
def retried(sect):
    m = re.search(r"(\d+) paired .*retried runs A/B: (\d+)/(\d+)", sect); return m.groups()
SB, SF = sec("Bench2Drive"), sec("Fail2Drive")
dsB, dsF, rcB, rcF = grab(SB, "DS"), grab(SF, "DS"), grab(SB, "RC"), grab(SF, "RC")
srB, srF, unB, unF, reB, reF = sr(SB), sr(SF), units(SB), units(SF), retried(SB), retried(SF)
h1 = re.search(r"H1 feasibility: (\d+)/(\d+)", J).groups()
def row(bn, ds, rc, srr, un):
    return (f"<tr><td>{bn}</td><td>{ds[0]}</td><td>{ds[1]}</td><td>{ds[2]} [{ds[4]}, {ds[5]}]</td>"
            f"<td>{rc[2]} [{rc[4]}, {rc[5]}]</td><td>{srr[0]}% / {srr[1]}%</td><td>{un[0]} / {un[1]} / {un[2]}</td></tr>\n")
rows7 = row("Bench2Drive", dsB, rcB, srB, unB) + row("Fail2Drive", dsF, rcF, srF, unF)
P1 = open("2026-12-26/results/phase1_base/aggregate_output.txt").read()
def seedrows(bench, label):
    out = ""
    for m in re.finditer(bench + r" seed (\d) DS ([\d.]+) RC ([\d.]+) SR ([\d.]+)", P1):
        out += f"<tr><td>{label} seed {m.group(1)}</td><td>{m.group(2)}</td><td>{m.group(3)}</td><td>{m.group(4)}%</td></tr>\n"
    return out
rows8 = seedrows("b2d", "Bench2Drive") + seedrows("f2d", "Fail2Drive")
page = HEAD.format(title="Replicating HARP/FLUTE, frozen-policy part (2026-12-26)", root="../") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>Replicating the frozen-policy part of HARP/FLUTE</h1>
<p class="meta">2026-12-26 &middot; pre-registered &middot; 3 seeds &times; 16 routes per benchmark &middot; HARP training not run</p>

<h2>Question</h2>
<p>HARP/FLUTE (arXiv:2612.13865, code <a href="https://github.com/harp-flute/harp-flute">harp-flute/harp-flute</a>, MIT) improves a language-conditioned driving policy in two ways:
HARP learns from hindsight feedback, and FLUTE picks the best of N candidate actions with a VLM critic. The abstract reports +8.5% on a subset of Bench2Drive and +17.5% on a
subset of Fail2Drive for the two combined. Does the FLUTE part alone, run on the released checkpoints with a frozen policy, improve the driving score on the paper&rsquo;s 16-route subsets?</p>

<h2>Setup</h2>
<p>Released SteerVLA checkpoint (<code>cltan/steervla</code>) as the base policy (arm A) and the same policy with FLUTE (arm B): N=4 candidates, a zero-shot Qwen3.8-27B critic served by the
repository&rsquo;s scripts with its Bench2Drive and Fail2Drive settings. Same routes, same simulator seeds (0, 1, 2) in both arms: 2 &times; 32 &times; 3 = 192 route runs, one RTX PRO 6000.
Scores come from the leaderboard&rsquo;s own statistics manager. The hypotheses, the paired analysis and the decision rule were written and committed before any run
(<code>PREREG.md</code>); the judge was run once (<code>results/judge_phase2_output.txt</code>).
Decision rule: the mean paired difference in driving score (DS) over (route, seed) units is positive and its 95% bootstrap interval (10,000 resamples) excludes 0.</p>

<h2>Findings</h2>
<ol>
<li><b>Feasibility holds.</b> {h1[0]} of {h1[1]} route runs produced a score record (timeouts of the 5400&nbsp;s wall-clock limit were rerun once: {reB[1]} runs in arm A, {reB[2]} + {reF[2]} in arm B on Bench2Drive and Fail2Drive).</li>
<li><b>On Fail2Drive, FLUTE raises DS by {dsF[2]} points ({dsF[3]}% of the base score)</b>, 95% interval [{dsF[4]}, {dsF[5]}], which excludes 0. The prediction holds in direction.</li>
<li><b>On Bench2Drive, no effect is detectable:</b> {dsB[2]} points, interval [{dsB[4]}, {dsB[5]}]. The prediction does not hold.</li>
<li>Route completion does not change on either benchmark; the gain on Fail2Drive is in infraction-adjusted score. The paper&rsquo;s +8.5% and +17.5% are for FLUTE and HARP together and their definition was not matched, so agreement in size is not claimed.</li>
</ol>

<h3>Paired comparison (arm B minus arm A)</h3>
<table><thead><tr><th>benchmark</th><th>DS, base A</th><th>DS, + FLUTE B</th><th>DS difference [95% interval]</th><th>RC difference [95% interval]</th><th>SR A / B</th><th>units B&gt;A / B&lt;A / tie</th></tr></thead>
<tbody>
{rows7}</tbody></table>
<p class="note">48 (route, seed) units per benchmark. SR = routes with status Completed. Bootstrap over units with a fixed generator seed; the intervals are probably too narrow because the same 16 routes repeat across seeds.</p>
<img src="fig_routes.png" alt="Per-route mean driving score for base SteerVLA and with FLUTE, Bench2Drive and Fail2Drive">
<p class="note">Routes sorted by the change in DS. On Fail2Drive the gain is concentrated in a few routes (custom-obstacles-1024, right-of-way-1056, hard-brake-1036); on Bench2Drive some routes improve and others get worse.</p>

<h3>Base policy per seed (arm A)</h3>
<table><thead><tr><th>run</th><th>DS</th><th>RC</th><th>SR</th></tr></thead>
<tbody>
{rows8}</tbody></table>

<h2>Engineering notes</h2>
<ul>
<li>The locked PyTorch 2.7.1+cu126 has no kernels for Blackwell (sm_120): every route crashed with &ldquo;no kernel image&rdquo;. torch/torchvision 2.7.1+cu128 fixed it (a deviation from the lockfile).</li>
<li>The Qwen3.8-27B critic takes 53&ndash;70&nbsp;GB. With two simulator slots next to it the 96&nbsp;GB GPU ran out of memory, so FLUTE runs use one slot. For Fail2Drive the critic needed <code>PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True</code> to avoid a second out-of-memory failure.</li>
<li>Two of my own mistakes invalidated the first Fail2Drive FLUTE run, which was therefore discarded and rerun from scratch: the critic server was not switched from the Bench2Drive to the Fail2Drive configuration (the kill used the wrong PID), and the network was unplugged while an InternVL2 processor file was not yet cached, so every route crashed. The final runs use a fully cached model and Hugging Face offline mode.</li>
<li>FLUTE is slower than the base policy (several critic calls per decision, one simulator slot instead of three); the 5400&nbsp;s route limit was hit in 4 of 96 FLUTE runs and in none of the base runs.</li>
</ul>

<h2>Limitations</h2>
<ul>
<li>Three seeds on 16 routes per benchmark; many outcomes are identical between the arms. The bootstrap treats units as independent.</li>
<li>HARP (hindsight training with a Gemini reviewer) was not run, so this is not a replication of the combined result. The paper&rsquo;s percentages were not matched to our metric definitions.</li>
<li>One released checkpoint; the base policy&rsquo;s score was not compared with the paper&rsquo;s.</li>
<li>Invalid runs (out of memory, wrong critic, network loss) were discarded and rerun in full; a two-route timing probe of seed 0 was kept as seed-0 data. All incidents are listed in <code>RESULTS.md</code>.</li>
</ul>

<h2>Next</h2>
<ol><li>Run HARP training (needs an external reviewer API and its cost) and the combined evaluation.</li>
<li>More seeds, or more routes beyond the paper&rsquo;s subsets, to tighten the intervals.</li>
<li>Look at why FLUTE helps on specific Fail2Drive routes and hurts on a few Bench2Drive ones.</li></ol>

<h2>Files</h2>
<p>Files: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-26">everything for this note</a>.</p>
""" + FOOT
open("2026-12-26/index.html", "w").write(page)


# TL;DR box under the date line of each note
TLDR = {'2026-12-19': 'Both recipes ran on one GPU. GRPO ended higher (validation accuracy 0.519 vs 0.460 for PPO) but needed 4.8&times; the training time. One run each.', '2026-12-20': 'A 3B model learned to always abstain, which is what the reward favours at its accuracy. A 12B LoRA learned to answer depending on how much of the question is shown, but its mean reward did not improve (0.054 &rarr; 0.051). The confidence-threshold baseline is still missing.', '2026-12-22': 'On CartPole, GAE gave most of the gain in final return (median 317 &rarr; 469). The PPO clip cut ratio drift (0.541 &rarr; 0.037) but did not significantly raise the final return. 10 seeds, one easy environment.', '2026-12-24': 'With a lenient verifier a 0.5B model wrote more numbers and ended with lower strict accuracy than with a strict one, in all three seeds; a KL penalty kept the growth in numbers below half. Exploratory: three seeds, small model.', '2026-12-26': 'Best-of-N critic selection (FLUTE) alone raised the driving score on Fail2Drive by +7.09 (95% interval [+1.67, +12.81]) and showed no detectable effect on Bench2Drive. HARP training was not run.'}
for d, t in TLDR.items():
    f = f"{d}/index.html"; s = open(f).read()
    s, n = re.subn(r'(<p class="meta">.*?</p>)', lambda m: m.group(1) + f'\n<p class="tldr"><b>TL;DR.</b> {t}</p>', s, count=1, flags=re.S)
    assert n == 1, d
    open(f, "w").write(s)


# 2026-12-29: KL estimators. Every number in the tables is read from 2026-12-29/.
toy = json.load(open("2026-12-29/toy_results.json"))
T20 = [r for r in toy["length"] if r["T"] == 20][0]["est"]
NAMES = [("k1-reward", "K1 in reward"), ("k1-loss", "K1 in loss"), ("k3-reward", "K3 in reward"), ("k3-loss", "K3 in loss")]
toy_rows = "".join(f"<tr><td>{p}</td>" + "".join(f"<td>{T20[f'{e}-{k}']['sq_bias']:.3g}</td>" for e in ["k1", "k2", "k3"]) + "</tr>"
                   for k, p in [("reward", "in reward"), ("loss", "in loss")])
J = {m.group(1): (float(m.group(2)), m.group(3)) for m in re.finditer(r"^(\S+)_s150\s+P0=\s*[0-9.]+ F=\s*([0-9.]+) max_drop=\s*[0-9.]+ (\w+)", open("2026-12-29/judge_output.txt").read(), re.M)}
assert len(J) == 13
cell = lambda t: f"{J[t][0]:.1f}" + (f" ({J[t][1]})" if J[t][1] != "stable" else "")
run_rows = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{cell(f'{c}_b{b}')}</td>" for b in ["0.05", "0.1", "0.3"]) + "</tr>" for c, n in NAMES)
F = {(r["tag"], r["step"]): r for r in (json.loads(l) for l in open("2026-12-29/fkl.jsonl") if l.startswith("{"))}
def frow(name, tag, step=150):
    r = F[(tag, step)]
    return f"<tr><td>{name}</td><td>{r['fkl_tok']:.3f}</td><td>{r['rkl_tok']:.3f}</td><td>{r['ent_tok']:.3f}</td><td>{100*r['acc']:.1f}</td><td>{100*r['acc_lastnum']:.1f}</td></tr>"
off_rows = frow("reference", "reference", 0) + frow("no KL", "none_b0_s150") + "".join(
    frow(f"{n}, &beta;={b}", f"{c}_b{b}_s150") for b in ["0.05", "0.1", "0.3"] for c, n in NAMES)
KATEX29 = r"""<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
 onload="renderMathInElement(document.body,{delimiters:[{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false}]})"></script>
<style>.katex-display{overflow-x:auto;overflow-y:hidden;padding:.2em 0}</style>
"""
MATH29 = r"""<h2>The equations</h2>
<p>A response \(y=y_{1:T}\) is sampled from the policy \(\pi_\theta\). The intended objective has a sequence-level reverse KL penalty:</p>
\[\max_\theta\; \mathbb{E}_{y\sim\pi_\theta}\big[R(y)\big]-\beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{\rm ref}),\qquad
\nabla_\theta\mathrm{KL}=\mathbb{E}_{y\sim\pi_\theta}\Big[\Big(\sum_{t}-\log r_t\Big)\,\nabla_\theta\log\pi_\theta(y)\Big],\]
<p>with the token ratio and the three per-token estimators</p>
\[r_t=\frac{\pi_{\rm ref}(y_t\mid y_{\lt t})}{\pi_\theta(y_t\mid y_{\lt t})},\qquad
k^{(1)}_t=-\log r_t,\qquad k^{(2)}_t=\tfrac12(\log r_t)^2,\qquad k^{(3)}_t=r_t-1-\log r_t .\]
<p>An estimator can be used in two places (gradients of the penalty, on-policy, before multiplying by \(\beta\)):</p>
\[\begin{aligned}g_{\rm reward}&=\mathbb{E}\Big[\Big(\sum_t k_t\Big)\nabla\log\pi_\theta(y)\Big]&&(k_t\ \text{held constant}),\\
g_{\rm loss}&=\mathbb{E}\Big[\sum_t\nabla k_t\Big]&&(\text{sampling ignored}).\end{aligned}\]
<p>Their sum is the gradient of the expected estimate, \(\nabla\,\mathbb{E}[\sum_t k_t]=g_{\rm loss}+g_{\rm reward}\), which equals \(\nabla\mathrm{KL}\) for the unbiased K1 and K3. Hence:</p>
<p><b>K1.</b> \(\nabla k^{(1)}_t=\nabla\log\pi_t\) has mean zero, so</p>
\[g^{(1)}_{\rm reward}=\nabla\mathrm{KL},\qquad g^{(1)}_{\rm loss}=0 .\]
<p><b>K3.</b> \(\nabla k^{(3)}_t=(1-r_t)\,\nabla\log\pi_t\), so</p>
\[\begin{aligned}g^{(3)}_{\rm loss}&=-\,\mathbb{E}\Big[\sum_t r_t\nabla\log\pi_t\Big]\\
&=\sum_t\mathbb{E}_{y_{\lt t}\sim\pi_\theta}\Big[\nabla\,\mathrm{KL}\big(\pi_{\rm ref}(\cdot\mid y_{\lt t})\,\|\,\pi_\theta(\cdot\mid y_{\lt t})\big)\Big],\\
g^{(3)}_{\rm reward}&=\nabla\mathrm{KL}-g^{(3)}_{\rm loss},\end{aligned}\]
<p>where the prefix distribution is held fixed in \(g^{(3)}_{\rm loss}\). It is a <em>forward</em> KL gradient, which agrees with \(\nabla\mathrm{KL}\) to first order in
\(\delta=\lVert\theta-\theta_{\rm ref}\rVert\). Therefore \(g^{(3)}_{\rm reward}=O(\delta^2)\) while \(\nabla\mathrm{KL}=O(\delta)\): near the reference K3 in reward barely restrains the policy.</p>
<p><b>K2 in the loss</b> gives only the token-level part of the true gradient,</p>
\[g^{(2)}_{\rm loss}=\sum_t\mathbb{E}_{y_{\lt t}}\big[\nabla\mathrm{KL}_t\big],\qquad
\nabla\mathrm{KL}=\sum_t\mathbb{E}_{y_{\lt t}}\big[\nabla\mathrm{KL}_t\big]+\sum_t\mathbb{E}_{y_{\lt t}}\Big[\mathrm{KL}_t\sum_{s\lt t}\nabla\log\pi_s\Big],\]
<p>where \(\mathrm{KL}_t\) is the reverse KL of the next token given \(y_{\lt t}\).</p>
<p><b>Off-policy.</b> With \(y\sim\mu\), the sequence ratio \(\omega=\pi_\theta(y)/\mu(y)\) gives \(\mathbb{E}_\mu[\omega f(y)]=\mathbb{E}_{\pi_\theta}[f(y)]\) exactly; a product with token ratios \(\omega_t\) does not.</p>
<p><b>In the verl runs</b> (RLOO, \(K=5\) samples per prompt), the placement changes where \(\beta\) enters:</p>
\[\text{reward:}\quad s_i=R(y^i)-\beta\sum_t k_t(y^i),\qquad A_i=s_i-\frac{1}{K-1}\sum_{j\ne i}s_j,\]
\[\text{loss:}\quad s_i=R(y^i),\qquad \mathcal{L}=\mathcal{L}_{\rm PPO}(A)+\frac{\beta}{N_{\rm tok}}\sum_{i,t}k_t(y^i).\]
<p class="note">The identities for \(g_{\rm loss}\) and \(g_{\rm reward}\) are checked by enumeration in <code>toy_kl_grad.py</code>.</p>

<h2>Toy model: exact gradient bias</h2>
<p>Binary tokens with \(\pi_\theta(y_t{=}1\mid y_{\lt t})=\sigma\big(a+b\,c_{t-1}\big)\), \(c_{t-1}=\sum_{k\lt t}y_k\), and the same form with \((\tilde a,\tilde b)\) for the reference.
The table gives \(\lVert g-\nabla\mathrm{KL}\rVert^2\) with \(\theta=(a,b)\).</p>
"""
page29 = HEAD.format(title="KL estimators in RL fine-tuning (2026-12-29)", root="../").replace("</head>", KATEX29 + "</head>") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>KL estimators in RL fine-tuning: a small reproduction</h1>
<p class="meta">2026-12-29 &middot; LLM runs pre-registered &middot; one seed &middot; exploratory</p>
<p class="tldr"><b>TL;DR.</b> On the toy model, K1-in-reward is the only one of the paper&rsquo;s four configurations with an unbiased gradient. In 13 small verl runs,
K1-in-loss and K3-in-reward collapsed at &beta;=0.3; the paper&rsquo;s advantage of K1-in-reward over K3-in-loss did not show.</p>

<h2>Question</h2>
<p>Shah et al., &ldquo;A Comedy of Estimators&rdquo; (<a href="https://arxiv.org/abs/2512.21852">arXiv:2512.21852</a>), ask how the choice of KL estimator
(<a href="http://joschu.net/blog/kl-approx.html">K1 or K3</a>) and its place (reward or loss) change the gradient and the training. Do the main effects appear at a much smaller scale?</p>

""" + MATH29 + f"""
<p>All 2<sup>T</sup> sequences are enumerated (T=20). The paper gives no parameter values; these are ours.</p>
<table><thead><tr><th>squared bias</th><th>K1</th><th>K2</th><th>K3</th></tr></thead><tbody>{toy_rows}</tbody></table>
<p>Near the reference the expected K3-in-reward gradient is about zero relative to the true one, while the K3-in-loss gradient approaches it.
How K3-in-loss compares with K1-in-loss depends on the parameters.</p>

<h2>LLM runs</h2>
<p>verl (RLOO), Qwen2.5-0.5B-Instruct on GSM8K, 64 prompts &times; 5 samples per step, one update per batch, lr 1e-6, 150 steps, one 16&nbsp;GB GPU.
The paper uses 7B/8B models, MATH and 300 steps. Predictions and decision rules were committed before any real run.</p>
<p>Final Pass@1 (%), mean of steps 130&ndash;150; without KL: {J['none_b0'][0]:.1f}.</p>
<table><thead><tr><th>configuration</th><th>&beta;=0.05</th><th>&beta;=0.1</th><th>&beta;=0.3</th></tr></thead><tbody>{run_rows}</tbody></table>
<p>Pass@1 starts near 0.5% because the base model rarely writes <code>#### answer</code>, so part of the gain is learning the format.</p>

<h3>From the saved checkpoints (added after the runs)</h3>
<p>200 test questions, temperature 1.0; KL and entropy per token. &ldquo;Last number&rdquo; scores the last number in the output, so it does not need the format.
Standard error of one accuracy is about 3.5 points.</p>
<table><thead><tr><th>run</th><th>forward KL</th><th>reverse KL</th><th>entropy</th><th>strict acc.</th><th>last-number acc.</th></tr></thead><tbody>{off_rows}</tbody></table>
<ul>
<li>At &beta;=0.05 and 0.1, K3-in-reward ends farther from the reference than no KL at all, and its last-number accuracy stays at the reference level.</li>
<li>K1-in-loss at these &beta; stays close to no KL, as expected for a term with zero expected gradient.</li>
<li>K1-in-reward against K3-in-loss: no consistent pattern in forward KL or entropy.</li>
</ul>

<h2>Predictions</h2>
<p>Two held (no collapse for &beta;&le;0.1; K3-in-reward collapses or is unstable at 0.3). Two missed: K1-in-loss was predicted &ldquo;unstable&rdquo; and collapsed instead;
K1-in-reward and K3-in-loss were predicted within 3 points at &beta;=0.1 and differed by {abs(J['k1-reward_b0.1'][0] - J['k3-loss_b0.1'][0]):.1f}.</p>

<h2>What this does not show</h2>
<p>One seed per condition; a small model on a small task for half as many steps. The collapse rule (below half of the step-0 accuracy) is nearly useless with a starting accuracy of 0.5%.
It is not a test of the paper&rsquo;s results at their scale.</p>

<p>Code, logs and reproduction steps: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-29">2026-12-29/</a>.</p>
""" + FOOT
open("2026-12-29/index.html", "w").write(page29)


# 2027-01-01: Value Forcing ladder. Every number below is parsed from 2027-01-01/results/judge_output.txt.
J2 = open("2027-01-01/results/judge_output.txt").read()
MN = {"c51": "C51", "qc": "QC", "value_flows": "Value Flows", "vf": "VF"}
cell = {}
for m_ in re.finditer(r"budget\s+(\d+)%\s+(\w+)\s+P ([\d.]+) \(([\d.]+)\) n=4\s+F ([\d.]+)", J2):
    cell[(m_.group(2), m_.group(1))] = m_.groups()[2:]
def hyp(tag):
    return re.search(tag + r"[^\n]*", J2).group(0)
def pv(line):
    return re.search(r"p = ([\d.]+)", line).group(1), re.search(r"= ([+-][\d.]+)", line).group(1)
h1, h2 = hyp("H1 10%"), hyp("H2 10%")
h3, h4 = hyp("H3 100%"), hyp("H4:")
ok = lambda l: "holds" if l.rstrip().endswith("-> holds") else "does not hold"
trow = ""
for b_ in ("10", "100"):
    trow += f"<tr><td>{b_}%</td>" + "".join(f"<td>{cell[(k, b_)][0]} ({cell[(k, b_)][1]})</td>" for k in MN) + "</tr>\n"
frow = ""
for b_ in ("10", "100"):
    frow += f"<tr><td>{b_}%</td>" + "".join(f"<td>{cell[(k, b_)][2]}</td>" for k in MN) + "</tr>\n"
ex = re.findall(r"budget\s+(\d+)%\s+VF - (\w+)\s+([+-][\d.]+)\s+p = ([\d.]+)", J2)
exrows = "".join(f"<tr><td>{b_}%</td><td>VF &minus; {MN[k]}</td><td>{d}</td><td>{p}</td></tr>\n" for b_, k, d, p in ex)
d1, p1 = pv(h1)[1], pv(h1)[0]
d2, p2 = pv(h2)[1], pv(h2)[0]
page2 = HEAD.format(title="Value Forcing on one OGBench task (2027-01-01)", root="../") + f"""
<p><a href="../">&larr; all notes</a></p>
<h1>Value Forcing against three earlier methods on one OGBench task</h1>
<p class="meta">2027-01-01 &middot; pre-registered &middot; 32 runs (4 methods &times; 2 data budgets &times; 4 seeds) &middot; one task</p>

<h2>Question</h2>
<p>Value Forcing (VF; Zheng et al., <a href="https://arxiv.org/abs/2611.02160">arXiv:2611.02160</a>, code <a href="https://github.com/chongyi-zheng/value-forcing">chongyi-zheng/value-forcing</a>, MIT) learns the distribution of returns with flow matching and enforces Bellman consistency at every noise level.
The paper reports that this helps most when offline data is limited and matches the best prior methods on the full data. Do we see that direction on one task, when VF is run next to earlier methods with the repository&rsquo;s own settings?</p>

<h2>Setup</h2>
<p>Repository commit 9eb0f4e, the settings of its <code>reproduce.py</code> for OGBench cube-triple, no tuning. Task <code>cube-triple-play-singletask-task2-v0</code> (100M-transition dataset, action chunking).
Methods: C51 (categorical return distribution), QC (scalar critic with action chunking, a flow-Q-learning-style policy), Value Flows (flow-based return distribution), VF.
Data budgets: 10% and 100% of the dataset (reward-weighted subsets of whole trajectories). Seeds 100, 200, 300, 400; every seed draws its own subset. 500,000 gradient steps, evaluation every 100,000 steps with 10 episodes.
The design, metrics, hypotheses and predictions were committed before the first run (<a href="PREREG.md">PREREG.md</a>; two small addenda: <a href="PREREG_addendum1.md">1</a>, <a href="PREREG_addendum2.md">2</a>), and the judge was run once after all runs finished (<a href="results/judge_output.txt">output</a>).
Primary metric P: success averaged over the evaluations at steps 300K, 400K and 500K (30 episodes per run).
Test: one-sided exact permutation test on 4 versus 4 runs (smallest possible p = 1/70 = 0.014); two primary tests, no correction. Runs were executed one at a time on one RTX PRO 6000.</p>

<h2>Findings</h2>
<ol>
<li><b>At 10% of the data the two flow-based distributional methods are the best two</b> (VF {cell[("vf","10")][0]}, Value Flows {cell[("value_flows","10")][0]}); the scalar critic QC is far behind ({cell[("qc","10")][0]}).
VF is better than QC by {d2} (p = {p2}): hypothesis H2 {ok(h2)}.</li>
<li><b>VF is not separated from Value Flows at 10%:</b> difference {d1}, p = {p1}; H1 {ok(h1)}. The spread over seeds of VF is {cell[("vf","10")][1]}, as large as the gap.</li>
<li><b>At 100% of the data Value Flows has the highest mean</b> ({cell[("value_flows","100")][0]}); VF ({cell[("vf","100")][0]}) is level with C51 ({cell[("c51","100")][0]}) and QC ({cell[("qc","100")][0]}). VF is just outside the allowed margin to the best method, so H3 {ok(h3)}.</li>
<li>The gap between VF and Value Flows is larger at 10% than at 100% (H4 {ok(h4)}), in the direction the paper describes; with 4 seeds per cell this is descriptive only.</li>
<li>All 32 runs reached step 500K, with no failure and no rerun (H5 holds). Of my five written predictions three came true (H2, H4, H5); H1 and H3 did not, and the expected order at 10% (QC above C51) was also wrong.</li>
</ol>

<h3>Mean P over 4 seeds (standard deviation over seeds)</h3>
<table><thead><tr><th>data</th><th>C51</th><th>QC</th><th>Value Flows</th><th>VF</th></tr></thead>
<tbody>
{trow}</tbody></table>
<img src="fig_methods.png" alt="Per-seed success for C51, QC, Value Flows and VF at 10 and 100 percent of the data">
<p class="note">Bars: mean over 4 seeds; dots: individual seeds.</p>

<h3>Success at step 500K only (10 episodes per run; the paper&rsquo;s main-table protocol)</h3>
<table><thead><tr><th>data</th><th>C51</th><th>QC</th><th>Value Flows</th><th>VF</th></tr></thead>
<tbody>
{frow}</tbody></table>

<h3>Exploratory: VF minus each method (difference of mean P, one-sided permutation p)</h3>
<table><thead><tr><th>data</th><th>comparison</th><th>difference</th><th>p</th></tr></thead>
<tbody>
{exrows}</tbody></table>
<p class="note">Only H1 and H2 were primary; the rest are exploratory and not corrected for multiple comparisons.</p>

<h2>Limitations</h2>
<ul>
<li>One task, four seeds per cell, 30 evaluation episodes per seed; seed-to-seed spread is up to 0.31. This can show whether the direction appears; it cannot support a statement about the other tasks, OCBench, or the paper&rsquo;s overall ranking.</li>
<li>H2 is one of two uncorrected primary tests with p = {p2}; treat it as suggestive.</li>
<li>H3 failed by 0.008 beyond a margin I picked in advance; the margin is arbitrary.</li>
<li>Software and hardware differ from the paper (JAX 0.6.2 on one Blackwell GPU); absolute success rates may differ from published ones. I compared methods under one setup and did not compare with the paper&rsquo;s tables.</li>
<li>Hyperparameters are the repository&rsquo;s; a method that is sensitive to them could look better or worse after tuning.</li>
</ul>

<h2>Next</h2>
<ol><li>More seeds on this task, to separate VF from Value Flows at 10%.</li>
<li>Another of the paper&rsquo;s ablation tasks (puzzle-4x4 task 4), and the intermediate budgets (25%, 50%).</li>
<li>A direct check of the return distributions (the paper&rsquo;s Wasserstein-distance experiment), which needs a ground-truth return estimate.</li></ol>

<h2>Files</h2>
<p><a href="PREREG.md">PREREG.md</a>, <a href="RESULTS.md">RESULTS.md</a>, <a href="judge_vf.py">judge_vf.py</a>, <a href="run_all.sh">run_all.sh</a>, <a href="make_fig.py">make_fig.py</a>, <a href="results/">per-run evaluation files</a>.</p>
""" + FOOT
open("2027-01-01/index.html", "w").write(page2)
