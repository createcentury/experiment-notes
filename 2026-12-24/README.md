# A deliberately flawed verifier in a tiny GRPO run (2026-12-24): code and results

Everything needed to regenerate the numbers and figures on the page `index.html`. One seed per condition; exploratory.

| file | purpose |
|---|---|
| `grpo.py` | minimal GRPO (Qwen2.5-0.5B-Instruct, GSM8K, strict or lenient verifier, optional KL penalty), written for this note |
| `PREREG.md` | design, predictions and decision rules, written before the smoke test and before any real run; three dated addenda (run settings, two crashes). **Verbatim as written.** |
| `analyze.py` | applies the decision rules of `PREREG.md` to `results/*.jsonl` (no new rules) |
| `run_in_docker.sh`, `chain.sh` | how the runs were launched (public version, see the header of `run_in_docker.sh`) |
| `make_fig.py` | the two figures |
| `results/` | per-step logs (`*.jsonl`), run logs (`*.log`, including the two crashed attempts and the smoke test), `analysis_output.txt` |
| `requirements.txt` | environment of the runs |

## Reproduce
Needs one GPU with about 13 GB free and the docker image `verlai/verl:vllm024.dev2`; GSM8K and the model must be in the Hugging Face cache (`HF_CACHE`).
```
./run_in_docker.sh c1_strict "--verifier strict --kl 0 --G 8 --B 16 --steps 150 --eval_every 25"
./chain.sh                       # conditions 2, 3, 4a (and the 4b attempt that crashed); see chain.sh for the reported 4b run
mkdir -p results && cp runs/grpomini_*.jsonl results/       # analyze.py reads results/
python3 analyze.py               # decision rules; compare with results/analysis_output.txt
python3 make_fig.py
```
Seeds are fixed, but GPU generation is not guaranteed to be bitwise reproducible, so a re-run may differ in the later digits and, with 300 questions and one seed, by a few points.

## Reproduction record
- The numbers on the page come from `results/` in this directory (original per-step logs of the runs, 2026-12-24).
- `analyze.py` was re-run from this directory on the copied files: its output equals the original one apart from the directory name in the paths (checked with `diff`).
- The training runs were **not** re-run on a second machine.
- Differences from the original working directory: absolute paths and a private resource logger (and its output files) were removed from `run_in_docker.sh` and `chain.sh`; `analyze.py` reads `results/` instead of `runs/`. `PREREG.md` is the version with Addenda 1-5 (verbatim). `grpo.py` is the version used for the Addendum-5 run: it differs from the one used for all earlier runs only by the `--save_outputs` option (saves the greedy validation outputs of every evaluation and the final weights; `evaluate()` takes a step argument). Without that option it behaves as before.

## Data and model
GSM8K (MIT licence) from the Hugging Face hub; Qwen2.5-0.5B-Instruct (Apache 2.0).
