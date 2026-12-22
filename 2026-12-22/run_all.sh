#!/bin/bash
# 3 configs x 10 seeds, 8 parallel processes. Run from this directory.
cd "$(dirname "$0")"
for c in A_reinforce B_gae C_ppo; do for s in 0 1 2 3 4 5 6 7 8 9; do echo "$c $s"; done; done \
 | xargs -P 8 -L 1 sh -c '.venv/bin/python ppo_gae_ablation.py --config $0 --seed $1'
