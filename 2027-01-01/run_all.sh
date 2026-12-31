#!/bin/bash
# Sequential runner for the Value Forcing ladder (PREREG.md). Seed-major order. Run on the RTX PRO 6000.
# A run whose DONE marker exists is skipped; a failed run leaves no marker and its directory is moved to failed_*.
set -u
cd ~/vf/value-forcing && source .venv/bin/activate
ROOT=$HOME/vf/exp/ladder; DATA=$HOME/vf/data/ogbench; LOGS=$HOME/vf/logs/ladder
mkdir -p $ROOT $LOGS
for seed in 100 200 300 400; do
 for budget in 10 100; do
  for method in vf value_flows qc c51; do
   tag=${method}_b${budget}_s${seed}
   [ -e $LOGS/$tag.DONE ] && continue
   cmd=$(python reproduce.py ogbench --data_root=$DATA --save_root=$ROOT --methods $method --domains cube-triple --tasks 2 --budgets $budget --seeds $seed --wandb_mode=disabled --eval_episodes=10 --reward_bounds_cache_dir=$HOME/vf/cache)
   echo "[$(date +%F_%T)] start $tag"; echo "$cmd" > $LOGS/$tag.cmd
   if bash -c "$cmd" > $LOGS/$tag.log 2>&1; then touch $LOGS/$tag.DONE; echo "[$(date +%F_%T)] done $tag"
   else echo "[$(date +%F_%T)] FAILED $tag"; fi
  done
 done
done
echo ALL_FINISHED
