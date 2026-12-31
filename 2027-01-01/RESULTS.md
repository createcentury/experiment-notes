# Value Forcing ladder: results (judge run once, 2027-01-01)

Design, metrics and decision rules: PREREG.md (+ addenda 1-2). Judge output: `results/judge_output.txt`; per-run `eval.csv`: `results/`.
All 32 runs finished with no failure or rerun (`results/runner_launch.log`). Task cube-triple-play-singletask-task2-v0, 4 seeds, 500K steps, one run at a time on one RTX PRO 6000.

Mean P (success averaged over steps 300K/400K/500K; std over 4 seeds in brackets):

| budget | C51 | QC | Value Flows | VF |
|---|---|---|---|---|
| 10% | 0.375 (0.306) | 0.250 (0.167) | 0.608 (0.100) | 0.692 (0.310) |
| 100% | 0.642 (0.057) | 0.625 (0.042) | 0.783 (0.169) | 0.675 (0.069) |

Verdicts:
- H1 (10%, VF > Value Flows): **does not hold** (+0.083, p = 0.329).
- H2 (10%, VF > QC): **holds** (+0.442, p = 0.029; one of two primary tests, no correction).
- H3 (100%, VF within 0.10 of the best other): **does not hold** (margin -0.108, just beyond the -0.10 line; Value Flows is best at 0.783).
- H4 (gap VF - Value Flows larger at 10% than at 100% by > 0.05): holds (+0.083 vs -0.108, difference +0.192); descriptive, n = 4 per cell.
- H5 (32/32 runs complete): holds.
- Predicted ordering at 10% (VF >= Value Flows > QC > C51): fails, because C51 (0.375) is above QC (0.250).
Predictions vs outcome: H1 0.55 (no), H2 0.60 (yes), H3 0.70 (no), H4 0.50 (yes), H5 0.85 (yes).

Reading (what the data support, nothing more):
- At 10% data the two flow-based distributional methods are the best two (0.69 and 0.61), clearly above the scalar critic QC; VF versus Value Flows is not separated (the VF seed spread at 10% is 0.31, as large as the mean gap).
- At 100% data Value Flows has the highest mean (0.78) and VF is level with C51 and QC (0.68, 0.64, 0.63); VF's advantage at small data and the absence of one at full data match the direction in the paper, but VF is not better than Value Flows here.
- Seed spreads are large (up to 0.31) and each cell has 4 seeds and 30 evaluation episodes per seed; one task only. This cannot support a statement about other tasks, OCBench, or the paper's overall ranking.
