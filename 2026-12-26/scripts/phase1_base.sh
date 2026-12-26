#!/bin/bash
# Phase 1: frozen SteerVLA (arm A) on the 16+16 routes, seeds 0,1,2. Seed 0 / Bench2Drive resumes the 2-route timing probe.
# Deviation from the lockfile: torch 2.7.1+cu128 (the locked cu126 build has no sm_120 kernels for the RTX PRO 6000).
cd ~/harp/harp-flute
export PATH=$HOME/.local/bin:$PATH WANDB_MODE=disabled
export BENCH2DRIVE_ROOT=$HOME/harp/Bench2Drive SCENARIO_RUNNER_ROOT=$HOME/harp/Bench2Drive/scenario_runner
export PYTHONPATH=$BENCH2DRIVE_ROOT/leaderboard:$SCENARIO_RUNNER_ROOT
export STEERVLA_HL_CHECKPOINT=$HOME/harp/ckpt/steervla/hl STEERVLA_LL_CHECKPOINT=$HOME/harp/ckpt/steervla/ll
SLOTS="0:0,0:0,0:0"
CFG=impls/configs/simlingo_steervla_eval_config.py
for s in 0 1 2; do
  CARLA_ROOT=$HOME/harp/sim/carla-0.9.16 .venv/bin/python run_leaderboard.py --slots $SLOTS --routes @data/harp_flute_bench2drive.txt \
    --agent-config $CFG --seed $s --out-dir $HOME/harp/exp/phase1_base_b2d_s$s$( [ $s = 0 ] && echo _probe ) --resume --wandb-mode disabled --no-ui --xla-mem-fraction 0.15
done
export FAIL2DRIVE_ROOT=$HOME/harp/sim/fail2drive FAIL2DRIVE_SOURCE=$HOME/harp/fail2drive
export FAIL2DRIVE_ROUTES_DIR=$FAIL2DRIVE_SOURCE/fail2drive_split FAIL2DRIVE_SCENARIOS_DIR=$FAIL2DRIVE_SOURCE/scenario_runner/srunner/scenarios
export CARLA_ENV_SUBPROCESS_PYTHON=$HOME/harp/harp-flute/.venv-carla-0915/bin/python
for s in 0 1 2; do
  CARLA_ROOT=$FAIL2DRIVE_ROOT .venv/bin/python run_leaderboard.py --slots $SLOTS --routes @data/harp_flute_fail2drive.txt \
    --agent-config $CFG --seed $s --out-dir $HOME/harp/exp/phase1_base_f2d_s$s --resume --wandb-mode disabled --no-ui --xla-mem-fraction 0.15
done
echo PHASE1_DONE
