# Pre-registration: what do GAE and the PPO clip buy on CartPole-v1?

Written before any run. The judge (`judge.py`) is run once, after all runs finish.

## Design

Three configurations, differing by one ingredient at a time. Same network, optimiser, batch, seeds.

| name | advantage | clip | update epochs |
|---|---|---|---|
| A_reinforce | normalised Monte Carlo return (gamma=0.99), no critic | none (loss = -ratio*adv) | 8 |
| B_gae | GAE(gamma=0.99, lambda=0.95) with a learned critic | none | 8 |
| C_ppo | GAE as in B | clip(ratio, 0.8, 1.2) | 8 |

2048 env steps per iteration, 100 iterations, minibatch 256 (8 gradient steps per epoch), Adam lr 3e-4,
policy and critic are separate 64-64 tanh MLPs. 10 seeds (0-9) per configuration.
The 8 epochs are deliberately large, to stress the no-clip variants. This is a stress test, not a
fair tuned comparison; the README must say so.

## Quantities (all computed by `judge.py` from `results/*.json`)

- `final` = mean training-episode return over the last 10 iterations, per run.
- `collapse events`: smooth the per-iteration return with a 3-iteration moving average; after the smoothed
  curve first reaches 200, an event is an iteration where it is below 0.5 x (running max of the smoothed curve).
  Count events over all iterations and seeds per configuration.
- `outside` = fraction of samples with |ratio-1| > 0.2, measured on the last epoch of each iteration, averaged over iterations.

## Predictions (stated before seeing results)

- H1 (PPO works): median `final` of C is at least 400.
- H2 (PPO beats plain PG): median `final` of C > median `final` of A, and the Mann-Whitney one-sided p < 0.05.
- H3 (clip is what stops runaway ratios): mean `outside` of C is less than half that of B.
- H4 (collapse): events(A) > events(C) AND events(B) > events(C).
- H5 (GAE alone helps): std over seeds of `final` for B is smaller than for A. Low confidence (about 50%):
  it is quite possible that normalised MC returns are as good on CartPole.
- H6 (null I expect to hold): median `final` of A and B differ by less than 100.

Each is scored hit/miss. A miss is reported as a miss. Nothing is tuned after seeing results; if a bug is
found, the fix is logged and all runs of all configurations are redone.

## Known weaknesses of the design (accepted)

- CartPole is easy; REINFORCE often works. Then the honest result is "no visible difference here".
- Episode returns are training returns (stochastic policy), not a separate evaluation.
- Batch-end truncation: configuration A ignores bootstrapping at the end of a batch and at time-limit
  truncation; B and C bootstrap with the critic. This is part of what GAE-with-a-critic changes.
