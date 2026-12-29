# Reproducing arXiv:2512.21852 on one 16 GB GPU: plan written before the smoke test (2026-12-29)

## Already known when this was written
Part 1 (toy model, `toy_kl_grad.py`, `toy_random_params.py`) was run first, so it is not pre-registered.
No LLM run of this study had been started.

## Part 2 design
- verl ce195c95 (fresh clone), docker `verlai/verl:vllm024.dev2`, RTX 5070 Ti 16 GB.
- Qwen2.5-0.5B-Instruct (also the reference), GSM8K, verl's default reward function.
- RLOO, 5 responses per prompt, temperature 1.0, lr 1e-6, AdamW.
- 64 prompts per step, mini-batch = 64 prompts, 1 PPO epoch: one update per rollout batch (on-policy).
- Max prompt 512, max response 512 tokens, 150 steps.
- Validation: 1319 GSM8K test questions, one sample each at temperature 1.0, step 0 and every 10 steps.
- Conditions: beta = 0 (no KL), and beta in {0.05, 0.1, 0.3} x {k1-reward, k1-loss, k3-reward, k3-loss}: 13 runs.
- Run order: beta 0.1 (4 runs), beta 0, beta 0.3, beta 0.05. One seed each.
- Differences from the paper: 0.5B instead of 7B/8B, GSM8K instead of MATH, 64 instead of 256 prompts,
  512 instead of 1024 tokens, 150 instead of 300 steps.

## Measures and rules (fixed here; `judge.py`)
- P0 = Pass@1 at step 0, F = mean Pass@1 of steps 130, 140, 150, M = running maximum.
- "collapse": F < 0.5 * P0.  "unstable": not collapsed and some evaluation is >= 10 points below M.
- Difference between two conditions is reported only if |F1 - F2| >= 3 points (one seed: exploratory).
- A crashed or missing run is "untested". No re-seeding after seeing results.

## Predictions
1. No run with beta <= 0.1 collapses within 150 steps (0.6).
2. k3-reward at beta 0.3 collapses or is unstable (0.5).
3. k1-loss is unstable at one or more beta (0.3).
4. At beta 0.1, |F(k1-reward) - F(k3-loss)| < 3 points (0.75).

## Addendum 1 (2026-12-29, after smoke test 1, before any real run)
Smoke test 1 (3 steps) crashed twice: host RAM (Ray workers) and GPU memory (vLLM wake-up). Seen: timings,
errors and metric key names; no metric values. Changes: 2 rollout-agent and 2 reward workers, 1 storage unit,
vLLM memory fraction 0.4 -> 0.3, log-prob micro-batch 16. `judge.py`: the validation key is `acc/mean@1`.

## Addendum 2 (2026-12-29, after smoke test 2, before any real run)
Smoke test 2 (12 steps) crashed at the vLLM wake-up (GPU memory); no metric values were looked at.
Change: actor parameters, optimizer state and reference parameters are offloaded to CPU when idle.

## Addendum 3 (2026-12-29, after smoke test 3, before any real run)
Smoke test 3 (13 steps) crashed on host RAM (Ray memory monitor); no metric values were looked at.
Change: `RAY_memory_monitor_refresh_ms=0`, so that the host's 8 GB swap can be used.
