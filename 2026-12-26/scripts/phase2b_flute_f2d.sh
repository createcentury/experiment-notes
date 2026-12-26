#!/bin/bash
# Phase 2b: rerun of FLUTE arm on Fail2Drive (first attempt invalid: wrong critic server config + network loss). Critic (serve_fail2drive_bon.py, crash weight 8) is started beforehand.
cd ~/harp/harp-flute
export PATH=$HOME/.local/bin:$PATH WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export BENCH2DRIVE_ROOT=$HOME/harp/Bench2Drive SCENARIO_RUNNER_ROOT=$HOME/harp/Bench2Drive/scenario_runner
export PYTHONPATH=$BENCH2DRIVE_ROOT/leaderboard:$SCENARIO_RUNNER_ROOT
export STEERVLA_HL_CHECKPOINT=$HOME/harp/ckpt/steervla/hl STEERVLA_LL_CHECKPOINT=$HOME/harp/ckpt/steervla/ll
export FAIL2DRIVE_ROOT=$HOME/harp/sim/fail2drive FAIL2DRIVE_SOURCE=$HOME/harp/fail2drive
export FAIL2DRIVE_ROUTES_DIR=$FAIL2DRIVE_SOURCE/fail2drive_split FAIL2DRIVE_SCENARIOS_DIR=$FAIL2DRIVE_SOURCE/scenario_runner/srunner/scenarios
export CARLA_ENV_SUBPROCESS_PYTHON=$HOME/harp/harp-flute/.venv-carla-0915/bin/python
SLOTS="0:0"
CFG=impls/configs/simlingo_steervla_qwen_bon_eval_config.py
EXTRA="-- --qwen_bon_url=http://127.0.0.1:18765 --bon_qwen_label_source=subtask"
curl -fs -m 5 http://127.0.0.1:18765/health | grep -q "\"crash_weight\": 8.0" || { echo CRITIC_F2D_WRONG_CONFIG; exit 1; }
for s in 0 1 2; do
  CARLA_ROOT=$FAIL2DRIVE_ROOT .venv/bin/python run_leaderboard.py --slots $SLOTS --routes @data/harp_flute_fail2drive.txt \
    --agent-config $CFG --seed $s --out-dir $HOME/harp/exp/phase2_flute_f2d_s$s --resume --wandb-mode disabled --no-ui --xla-mem-fraction 0.1 $EXTRA
done
kill $(pgrep -f "scripts/serve_fail2drive_bon.py") 2>/dev/null
echo PHASE2B_DONE
