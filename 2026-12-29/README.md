# KL estimators in RL fine-tuning: reproducing arXiv:2512.21852 (2026-12-29)

Paper: Shah et al., "A Comedy of Estimators: On KL Regularization in RL Training of LLMs" (v4).
Estimators: Schulman, "Approximating KL Divergence" (http://joschu.net/blog/kl-approx.html).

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

### Part 2: LLM runs (paper section 4.1, scaled down) - running
Design, predictions and decision rules: `PREREG.md` (with three addenda on memory settings). Verdicts: `judge.py`.
No results yet.

Setup: verl ce195c95 in `verlai/verl:vllm024.dev2`, Qwen2.5-0.5B-Instruct, GSM8K, RLOO, one RTX 5070 Ti.
```
# on the GPU host: inner.sh, run.sh, chain.sh in ~/work/kl-repro, verl cloned to ~/work/kl-repro/verl
./chain.sh                 # 13 runs, about 17 h
python3 judge.py logs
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
