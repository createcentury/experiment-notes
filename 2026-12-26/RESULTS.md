# HARP / FLUTE frozen-policy replication: results (judge run once, 2026-12-26)

Scored by `judge_phase2.py` against `PREREG.md`; raw output `results/judge_phase2_output.txt`.

| | Bench2Drive (16 routes x 3 seeds) | Fail2Drive (16 routes x 3 seeds) |
|---|---|---|
| DS, base SteerVLA (A) | 69.72 | 54.06 |
| DS, SteerVLA + FLUTE (B) | 68.12 | 61.14 |
| paired difference (B - A) | -1.60 points, 95% CI [-8.85, +5.75] | +7.09 points (+13.1% of A), 95% CI [+1.67, +12.81] |
| RC difference | +1.54 [-5.22, +7.82] | +0.02 [-5.20, +4.22] |
| SR (status Completed) A / B | 70.8% / 75.0% | 93.8% / 95.8% |
| hypothesis | H2 does not hold | H3 holds |

H1 (feasibility): 192/192 route runs have a score record (100%), holds. Retried runs (timeouts of the 5400 s wall-clock limit): arm A 0, arm B 1 (Bench2Drive) + 3 (Fail2Drive); all completed on the second attempt.

Interpretation (limited): FLUTE improves the driving score on the Fail2Drive subset in direction (about +7 points, CI excludes 0) and shows no detectable effect on the Bench2Drive subset (CI contains 0).
The paper's +8.5% and +17.5% are for FLUTE+HARP combined; we did not run HARP, and the definition of the percentages was not matched, so "replicated in size" is not claimed.

## Caveats
- The bootstrap resamples (route, seed) units as independent; the same 16 routes are repeated over 3 seeds, so units are not independent and the intervals are probably too narrow.
- Many units tie (29/48 on Fail2Drive, 24/48 on Bench2Drive): deterministic outcomes of the same route. The effect on Fail2Drive is concentrated in a few routes (e.g. custom-obstacles-1024 9.2 -> 56.3, right-of-way-1056 49.3 -> 83.1, hard-brake-1036 26.6 -> 44.0).
- Deviations and incidents (all logged): torch cu128 instead of the locked cu126; first FLUTE attempts invalid (GPU OOM with 2 slots; then Fail2Drive critic server not switched (still Bench2Drive weights) and network cable pulled with HF not fully cached); the Fail2Drive FLUTE arm was rerun from scratch with the correct critic (crash weight 8), HF offline, expandable_segments; a second critic OOM happened in the rerun and it was restarted from scratch again. Invalid runs are kept in `failed_*` directories on the machine, not scored. The 2-route timing probe of seed 0 (arm A, Bench2Drive) was kept as seed-0 data.
- Single base checkpoint release; the paper's base policy score was not compared.
- HARP training (Gemini hindsight reviewer) was out of scope.
