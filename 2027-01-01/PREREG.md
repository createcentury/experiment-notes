# Value Forcing ladder on one OGBench task: pre-registration

Written 2026-12-28, before any run of the design below. Only timing probes were run before
(3000-step runs on one dataset shard; every evaluation at step 3000 had success 0.0, the untrained policy; nothing else was read).

## Question
Value Forcing (VF; Zheng et al., arXiv:2611.02160) reports that aligning return distributions at every flow noise level helps most when offline data is limited,
and matches the best prior methods on the full data. Do we see the same on one task, in a controlled comparison against three earlier methods?

## Design
- Code: github.com/chongyi-zheng/value-forcing at commit 9eb0f4e (MIT), `reproduce.py` settings for OGBench cube-triple, unchanged hyperparameters; no tuning.
- Task: `cube-triple-play-singletask-task2-v0` (OGBench; 100M-transition dataset, 100 shards), with action chunking as in the repository.
- Methods (agent files): C51 (`c51.py`, categorical distributional critic), QC (`qc.py`, scalar critic with action chunking, a flow-Q-learning-style policy),
  Value Flows (`value_flows.py`, flow-based return distribution), VF (`value_forcing.py`).
- Data budgets: 10% and 100% (`--dataset_subset_fraction=0.1`, omitted for 100%; the repository's reward-weighted subsets of whole trajectories per shard).
- Seeds: 100, 200, 300, 400. Each seed also draws its own subset. 4 methods x 2 budgets x 4 seeds = 32 runs.
- 500,000 gradient steps, evaluation every 100,000 steps with 10 episodes (repository defaults, `--eval_episodes=10`).
- Runs are executed one at a time on one RTX PRO 6000, seed-major order (seed 100 for all 8 cells, then seed 200, ...).
- A run that crashes or is interrupted is rerun from scratch; the failed directory is kept and listed, not scored.

## Metrics
- Primary: P = mean success over the evaluations at steps 300K, 400K and 500K (30 episodes per run). This is the repository paper's ablation protocol; it is less noisy than one 10-episode evaluation.
- Secondary: F = success at step 500K only (the paper's main-table protocol).
- Success is the `evaluation/success` column of `eval.csv`.

## Hypotheses and decision rules
Test statistic for a comparison of two methods at one budget: difference of mean P over the 4 seeds (VF minus the other). The p-value is the one-sided exact permutation test over the 70 ways to split 8 runs into 4 + 4
(fraction of splits with a difference at least as large as observed). With 4 vs 4 the smallest possible p is 1/70 = 0.014. Two primary tests (H1, H2); no correction is applied, so a result at p near 0.05 is weak.
- H1 (primary). 10% data: VF > Value Flows. Holds if the difference is > 0 and p <= 0.05.
- H2 (primary). 10% data: VF > QC. Holds if the difference is > 0 and p <= 0.05.
- H3 (secondary). 100% data: VF is not clearly worse than the best of the other three: mean P of VF >= (largest mean P among C51, QC, Value Flows) - 0.10.
- H4 (secondary, descriptive). The VF-minus-Value-Flows difference in P is larger at 10% than at 100% by more than 0.05.
- H5 (feasibility). All 32 runs reach step 500K with an evaluation record there.
- Everything else (C51 against the others, F, per-step curves, run-to-run spread) is reported as exploratory and labelled so.

## Predictions (written before the runs)
H1 holds: 0.55. H2 holds: 0.60. H3 holds: 0.70. H4 holds: 0.50. H5 holds: 0.85.
Expected ordering of mean P at 10%: VF >= Value Flows > QC > C51 (confidence in this full ordering: 0.25).

## Procedure
- The judge (`judge_vf.py`) is committed before the first run and is run once, after all 32 runs finish. Between launch and the judge I only check that runs are progressing and exit cleanly; I do not open `eval.csv` or any success value.
- If the 32 runs are not complete by 2027-01-07, I stop and judge only the seeds for which all 8 cells are complete; with fewer than 3 such seeds the result is reported as exploratory and H1-H4 are not evaluated.
- Any deviation (a rerun, a changed flag, a software change) is added as a dated addendum, never by editing this file.

## Scope and limits
One task, one environment suite, 4 seeds, 10-episode evaluations: this can show whether the direction in the paper appears here; it cannot support a claim about the other 19 OGBench tasks or about OCBench.
Wall-clock, VRAM and the software stack (JAX 0.6.2, CUDA 12 wheels on Blackwell) differ from the paper's, so absolute success rates may differ from the published ones; the comparison between methods under one setup is the object of study.
Compute is the home RTX PRO 6000; no money is spent.
