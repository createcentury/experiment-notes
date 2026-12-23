# GAE and the PPO clip on CartPole (2026-12-22): code and reproduction

Everything needed to regenerate the numbers on the page `index.html`.

| file | purpose |
|---|---|
| `ppo_gae_ablation.py` | one run = one (config, seed); configs A_reinforce, B_gae, C_ppo (and Bp_td for the addendum) |
| `run_all.sh` | all 40 runs (4 configs x 10 seeds) |
| `PREREG.md`, `PREREG_addendum.md` | hypotheses and thresholds, written before the runs |
| `judge.py`, `judge_addendum.py` | score the pre-registration from `results/*.json` (only reads results) |
| `make_fig.py` | figures |
| `results/` | the original per-run logs and judge outputs |
| `requirements.txt` | exact versions used for the reproduction below |

## Reproduce
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python bash run_all.sh results_new      # CPU only, 1 thread per process
mkdir -p check && cp -r results_new check/results && cp judge.py judge_addendum.py check/
(cd check && ../.venv/bin/python judge.py && ../.venv/bin/python judge_addendum.py)   # the judges read ./results
```

## Reproduction record (2026-12-23)
Re-run on a different machine (Apple M4 Mac, CPU, Python 3.12.12, versions in `requirements.txt`) from the code in this directory:
- all 40 result files are **identical** to the committed `results/` in every logged field (`returns`, `outside`, `maxdev`, `n_ep`; exact equality, not tolerance);
- `judge.py` and `judge_addendum.py` output on the re-run is identical to `results/judge_output.txt` and `results/judge_addendum_output.txt`.
Wall-clock per run was about 11-18 s with 8 processes in parallel.
