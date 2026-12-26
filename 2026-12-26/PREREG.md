# Pre-registration: replication of HARP / FLUTE (frozen-policy part), written before any evaluation run

Paper: arXiv:2612.13865 (HARP: Hindsight Reflection Autonomously Improves Robot Policies); code github.com/harp-flute/harp-flute (MIT),
checkpoints cltan/steervla and cltan/harp-flute-pi. The paper was not read in full (only the abstract); its claims, as stated in the abstract:
FLUTE+HARP combined gives +8.5% over the base policy on a subset of Bench2Drive and +17.5% on a subset of Fail2Drive.
What "+X%" means (relative or points, which metric) is unknown to me, so the paper's numbers are reported next to ours but are not a pass criterion.

## Scope
In scope: frozen-policy evaluation of the base policy (SteerVLA) and of FLUTE best-of-N selection on top of it (Qwen/Qwen3.8-27B critic, served by the
repository's `FLUTE/scripts/serve_bon.py` / `serve_fail2drive_bon.py`). Out of scope: HARP hindsight training (needs a Gemini API key; external service and cost, decided separately).
Hardware: one RTX PRO 6000 (96 GB), CARLA 0.9.16 for Bench2Drive, the packaged Fail2Drive simulator (CARLA 0.9.15) for Fail2Drive.
Done before this document: install, `smoke_test.py` on parking-cut-in-001 (300 ticks, Bench2Drive, BasicAgent) succeeded; hardware check only, no policy result was looked at.

## Design
- Routes: the paper's 16-route subsets `data/harp_flute_bench2drive.txt` and `data/harp_flute_fail2drive.txt` (32 routes).
- Arms: A = base SteerVLA frozen; B = SteerVLA + FLUTE (N=4 candidates, repo defaults: BON_NUM_CANDIDATES=4, Qwen label source `subtask`). Same checkpoints, same routes, same CARLA seeds in both arms.
- Seeds: 3 (0, 1, 2), each seed repeats all 32 routes in both arms: 2 x 32 x 3 = 192 route runs. Seed changes the CARLA/traffic-manager seed and the policy sampling.
- Metrics (computed by the leaderboard's own StatisticsManager, not by us): driving score (DS), route completion (RC), success rate (SR). Aggregation: mean over routes within a seed, then mean over seeds.
- Primary metric: DS.

## Hypotheses and decision rules
- H1 (feasibility): at least 90% of the 192 route runs finish with a score record (no simulator/infrastructure crash). Crashed runs are re-run once; a run that crashes twice counts as a failure of H1 and is excluded from H2/H3 pairing in both arms.
- H2 (Bench2Drive): paired difference DS(B) - DS(A) over (route, seed) units has a positive mean and a 95% bootstrap interval (10,000 resamples of units) that excludes 0.
- H3 (Fail2Drive): the same for the Fail2Drive subset.
- Reported but not decision rules: absolute and relative difference of DS, RC, SR per benchmark; per-route table; the paper's quoted numbers.
- "Replicated in direction" = the corresponding H holds. "Replicated in size" is not claimed unless the paper's definition is read and matched.

## Known weaknesses (accepted)
- 3 seeds x 16 routes is small; intervals will be wide. CARLA is stochastic and some scenarios are near-deterministic failures.
- Checkpoint released with the paper might differ from the one behind the paper's numbers; the base policy score is not checked against the paper.
- One GPU hosts CARLA, the policy and the 27B critic; if it does not fit, the critic precision/size would have to change and that would be logged as a deviation.
- Wall clock per route is unknown until the first runs; the seed count may be cut (logged) if too slow, never the other way round after seeing results.
