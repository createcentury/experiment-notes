#!/bin/bash
# Reproduce everything: 4 configs x 10 seeds, 8 parallel processes (about 1-2 minutes on a laptop CPU).
# Usage: PYTHON=python bash run_all.sh [outdir]      (default outdir: results_new; the committed results/ is not touched)
cd "$(dirname "$0")"
PY="${PYTHON:-python}"; OUT="${1:-results_new}"
for c in A_reinforce B_gae C_ppo Bp_td; do for s in 0 1 2 3 4 5 6 7 8 9; do echo "$c $s"; done; done \
 | xargs -P 8 -L 1 sh -c "$PY ppo_gae_ablation.py --config \$0 --seed \$1 --out $OUT"
