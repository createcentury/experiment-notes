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
<p>Code: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-20/code">code/</a> (<a href="code/build_dataset.py">build_dataset.py</a>, <a href="code/reward_fn.py">reward_fn.py</a>, <a href="code/run_grpo.sh">run_grpo.sh</a>, <a href="code/eval_vllm.py">eval_vllm.py</a>, <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-20/code/tests">tests</a>). Re-checked: the 41 unit tests pass and the dataset rebuilds to identical rows; the GRPO and evaluation runs were not re-run.</p>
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
<p>Launch scripts: <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-19/code">code/</a> (<a href="code/inner_ppo.sh">inner_ppo.sh</a>, <a href="code/inner_grpo.sh">inner_grpo.sh</a>, <a href="code/run_docker.sh">run_docker.sh</a>), metrics: <a href="../data/verl/ppo_metrics.csv">PPO</a>, <a href="../data/verl/grpo_metrics.csv">GRPO</a>. The scripts are the originals; this note was not re-run.</p>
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
before any run (<a href="PREREG.md">PREREG.md</a>); the scoring script was run once (<a href="results/judge_output.txt">output</a>).</p>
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
(<a href="PREREG_addendum.md">PREREG_addendum.md</a>) and scored once by <a href="judge_addendum.py">judge_addendum.py</a>.</p>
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
<p><a href="ppo_gae_ablation.py">ppo_gae_ablation.py</a> (one run), <a href="run_all.sh">run_all.sh</a>, <a href="judge.py">judge.py</a>,
<a href="make_fig.py">make_fig.py</a>, <a href="results/">per-run results</a>, <a href="README.md">README</a>, <a href="requirements.txt">requirements.txt</a>. <a href="https://github.com/createcentury/experiment-notes/tree/main/2026-12-22">All files on GitHub.</a> Re-run on a second machine: all 40 runs and both judge outputs are identical to the ones above.</p>
""" + FOOT
open("2026-12-22/index.html", "w").write(page)
