# KL estimators in RL fine-tuning: reproducing arXiv:2512.21852 (2026-12-29)

Paper: Shah et al., "A Comedy of Estimators: On KL Regularization in RL Training of LLMs" (v4).
Estimators: Schulman, "Approximating KL Divergence" (http://joschu.net/blog/kl-approx.html).

## Equations

Token ratio $`r_t=\pi_{\rm ref}(y_t\mid y_{<t})/\pi_\theta(y_t\mid y_{<t})`$; per-token estimators

```math
k^{(1)}_t=-\log r_t,\qquad k^{(2)}_t=\tfrac12(\log r_t)^2,\qquad k^{(3)}_t=r_t-1-\log r_t
```

Target (gradient of the sequence-level reverse KL), and the two placements (on-policy):

```math
\nabla_\theta\mathrm{KL}(\pi_\theta\|\pi_{\rm ref})=\mathbb{E}_{y\sim\pi_\theta}\Big[\Big(\sum_t-\log r_t\Big)\nabla_\theta\log\pi_\theta(y)\Big]
```

```math
g_{\rm reward}=\mathbb{E}\Big[\Big(\sum_t k_t\Big)\nabla\log\pi_\theta(y)\Big],\qquad g_{\rm loss}=\mathbb{E}\Big[\sum_t\nabla k_t\Big]
```

K1 and K3:

```math
g^{(1)}_{\rm reward}=\nabla\mathrm{KL},\qquad g^{(1)}_{\rm loss}=0
```

```math
\begin{aligned}g^{(3)}_{\rm loss}&=-\mathbb{E}\Big[\sum_t r_t\nabla\log\pi_t\Big]\\&=\sum_t\mathbb{E}_{y_{<t}\sim\pi_\theta}\big[\nabla\mathrm{KL}(\pi_{\rm ref}(\cdot\mid y_{<t})\,\|\,\pi_\theta(\cdot\mid y_{<t}))\big],\\ g^{(3)}_{\rm reward}&=\nabla\mathrm{KL}-g^{(3)}_{\rm loss}\end{aligned}
```

(prefix distribution held fixed in $`g^{(3)}_{\rm loss}`$). The forward and reverse KL gradients agree to first order in
$`\delta=\|\theta-\theta_{\rm ref}\|`$, so $`g^{(3)}_{\rm reward}=O(\delta^2)`$ while $`\nabla\mathrm{KL}=O(\delta)`$.

K2 in the loss keeps only the first of the two terms of the true gradient:

```math
\nabla\mathrm{KL}=\underbrace{\sum_t\mathbb{E}_{y_{<t}}\big[\nabla\mathrm{KL}_t\big]}_{g^{(2)}_{\rm loss}}+\sum_t\mathbb{E}_{y_{<t}}\Big[\mathrm{KL}_t\sum_{s<t}\nabla\log\pi_s\Big]
```

## Reproduction

### Part 1: gradient bias on the toy model (paper section 3.3) - done
```
uv run --python 3.12 --with numpy python toy_kl_grad.py         # -> toy_results.json
uv run --python 3.12 --with numpy python toy_random_params.py   # -> toy_random_params.json
```
Bernoulli autoregressive model, all 2^T sequences enumerated, so the biases are exact (the paper uses
Monte Carlo). The paper gives no parameter values: reference (0, 0.1), policy = reference + delta*(0.8, -0.06).

Squared gradient bias, T = 20, delta = 1:

| | K1 | K2 | K3 |
|---|---|---|---|
| in reward | 0 | 39.3 | 40.5 |
| in loss | 29.8 | 0.12 | 0.83 |

- Reproduced: K1-in-reward is the only unbiased configuration of the four in the paper.
- Depends on parameters: in the paper's figure 1, K3-in-loss passes K1-in-loss near T = 14; with our
  parameters it stays far below. Over 500 random draws (T = 14), K3-in-loss is more biased than K1-in-loss
  in 5%, 22% and 46% of draws for small, medium and large slope spread.
- K3-in-reward is more biased than K3-in-loss in 99%, 94% and 70% of the same draws.
- Near the reference (delta -> 0), the expected K3-in-reward gradient vanishes relative to the true one
  (relative error -> 1), while the relative error of K3-in-loss -> 0: it is the gradient of the token-level
  forward KL, which agrees with the reverse KL to leading order.
- K2 (not in the paper): K2-in-loss is not unbiased for the sequence-level KL either; it lacks the effect of
  a token on the KL of later tokens.
- Off-policy (not in the paper): the sequence-level ratio restores the on-policy expectation exactly; the
  token-level ratio only approximately (`toy_results.json`, `offpolicy`).

Checks in the script: the enumerated true gradient equals a finite difference of the exact KL, and the
Monte Carlo means are within 5 standard errors of the enumeration.

### Part 2: LLM runs (paper section 4.1, scaled down) - done, one seed, exploratory
Design, predictions and decision rules: `PREREG.md` (with three addenda on memory settings and the validation key). Verdicts: `judge.py`.
All 13 runs finished. Final Pass@1 (mean of steps 130, 140, 150; %), from `judge_output.txt`; beta = 0 gives 48.0:

| | beta 0.05 | beta 0.1 | beta 0.3 |
|---|---|---|---|
| K1 in reward | 34.2 | 10.8 | 2.2 |
| K1 in loss | 49.0 | 50.4 | 0.0 (collapse) |
| K3 in reward | 41.7 (unstable) | 39.7 | 0.0 (collapse) |
| K3 in loss | 36.0 | 16.1 | 2.1 |

**What this accuracy measures.** Pass@1 starts near 0.5% because the base model rarely writes `#### answer`, so
part of the gain is learning that format. It is not all of it: scored by the last number in the output, which
does not need the format, accuracy goes from 33% (reference) to 49% without KL (table below).

### Offline metrics from the checkpoints (paper appendix D.5; added after the runs, descriptive)
`fkl.py` -> `fkl.jsonl`, `fkl_table.py` -> `fkl_table.txt`. 200 test questions, temperature 1.0, float32,
about 3.5 points standard error on accuracy. KL is per token against the reference. Values at step 150:

| run | forward KL | reverse KL | entropy | strict acc. % | last-number acc. % |
|---|---|---|---|---|---|
| reference | 0.000 | 0.000 | 0.542 | 0.0 | 33.0 |
| no KL | 0.573 | 0.306 | 0.119 | 49.0 | 49.0 |
| K1 in reward, beta 0.05 | 0.054 | 0.047 | 0.400 | 43.0 | 45.0 |
| K1 in loss, beta 0.05 | 0.693 | 0.356 | 0.107 | 46.5 | 46.5 |
| K3 in reward, beta 0.05 | 1.509 | 0.438 | 0.044 | 33.5 | 34.5 |
| K3 in loss, beta 0.05 | 0.042 | 0.056 | 0.310 | 44.5 | 44.5 |
| K1 in reward, beta 0.1 | 0.012 | 0.013 | 0.623 | 20.0 | 30.5 |
| K1 in loss, beta 0.1 | 0.604 | 0.338 | 0.090 | 50.5 | 51.5 |
| K3 in reward, beta 0.1 | 1.875 | 0.436 | 0.038 | 32.0 | 32.0 |
| K3 in loss, beta 0.1 | 0.016 | 0.023 | 0.500 | 31.5 | 34.5 |
| K1 in reward, beta 0.3 | 0.003 | 0.003 | 0.536 | 3.0 | 30.5 |
| K1 in loss, beta 0.3 | 2.701 | 2.688 | 1.849 | 0.0 | 1.5 |
| K3 in reward, beta 0.3 | 1.132 | 3.781 | 0.568 | 0.0 | 2.0 |
| K3 in loss, beta 0.3 | 0.003 | 0.002 | 0.564 | 5.0 | 29.0 |

- At beta 0.05 and 0.1, K3 in reward ends farther from the reference than no KL at all (forward KL 1.5 to 1.9
  against 0.57, reverse 0.44 against 0.31). It learns the format but its last-number accuracy stays at the
  reference level. In Part 1 its expected penalty gradient is about zero near the reference, so it barely
  restrains; with our toy parameters the small remainder even points away from the true gradient, but that
  direction depends on the parameters. One seed, so not a demonstration. The training-time estimator puts
  this configuration slightly below K1 in loss (0.21 against 0.23), not above it.
- K1 in loss at beta 0.05 and 0.1 stays close to no KL, as expected for a term with zero expected gradient.
- K1 in reward and K3 in loss stay 5 to 24 times closer (reverse KL) than no KL at beta 0.05 and 0.1, and over
  100 times closer at 0.3.
- K1 in reward against K3 in loss (the paper's open question): K3 in loss has lower forward KL at beta 0.05
  (0.042 against 0.054) but not at 0.1 (0.016 against 0.012), and lower entropy at both. No consistent pattern.
- The offline values are 1.5 to 2.6 times the training-time estimator (`summary_output.txt`; different
  questions, sampler and precision). K1 in reward < K3 in loss < the other two in both; K3 in reward and
  K1 in loss swap places.

Scale: 0.5B instead of 7B/8B, GSM8K instead of MATH, 64 instead of 256 prompts per step, 512 instead of 1024
tokens, 150 instead of 300 steps.

Against the paper: K1-in-loss instability and K3-in-reward collapse appear (at beta 0.3 only). "K1 in reward
beats K3 in loss" is not reproduced here (beta 0.1: 10.8 against 16.1).

Registered predictions: 1 (no collapse for beta <= 0.1) held; 2 (K3-reward 0.3 collapses or unstable) held;
3 (K1-loss unstable somewhere) missed under the judge's labels - it collapsed; 4 (K1-reward and K3-loss within
3 points at beta 0.1) missed, 5.3 points. The collapse rule (F < half of step 0) is close to useless with a
starting accuracy of 0.5%: K3-loss at beta 0.3 never learned and is labelled stable.

Setup: verl ce195c95 in `verlai/verl:vllm024.dev2`, Qwen2.5-0.5B-Instruct, GSM8K, RLOO, one RTX 5070 Ti.
```
# on the GPU host: inner.sh, run.sh, chain.sh in ~/work/kl-repro, verl cloned to ~/work/kl-repro/verl
./chain.sh                 # 13 runs, about 17 h
python3 extract.py         # console logs (logs_raw/, not committed) -> metric lines in logs/
python3 judge.py logs      # -> judge_output.txt
python3 summary.py         # -> summary_output.txt
python3 fkl.py > fkl.jsonl # in the container, needs the checkpoints
python3 fkl_table.py       # -> fkl_table.txt
```
`run.sh` also starts a private GPU logger (`~/work/log_o.py`); remove those two lines to run elsewhere.

How the four configurations map to verl (beta must be set explicitly, the default is 0.001):

| configuration | verl options |
|---|---|
| K1 in reward | `algorithm.use_kl_in_reward=True algorithm.kl_penalty=kl algorithm.kl_ctrl.kl_coef=beta` |
| K3 in reward | same with `kl_penalty=low_var_kl` |
| K1 in loss | `actor_rollout_ref.actor.use_kl_loss=True ...kl_loss_type=kl ...kl_loss_coef=beta` |
| K3 in loss | same with `kl_loss_type=low_var_kl` |

On-policy needs mini-batch = rollout batch and one PPO epoch. verl clamps the K3 value to [-10, 10].
