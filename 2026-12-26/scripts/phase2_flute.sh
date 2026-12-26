#!/bin/bash
# Phase 2: SteerVLA + FLUTE (Qwen3.8-27B critic, N=4 candidates, label source subtask) on the same 16+16 routes and seeds 0-2.
# The Bench2Drive critic server (port 18765) is already running; it is replaced by the Fail2Drive critic server for Fail2Drive.
cd ~/harp/harp-flute
export PATH=$HOME/.local/bin:$PATH WANDB_MODE=disabled
export BENCH2DRIVE_ROOT=$HOME/harp/Bench2Drive SCENARIO_RUNNER_ROOT=$HOME/harp/Bench2Drive/scenario_runner
export PYTHONPATH=$BENCH2DRIVE_ROOT/leaderboard:$SCENARIO_RUNNER_ROOT
export STEERVLA_HL_CHECKPOINT=$HOME/harp/ckpt/steervla/hl STEERVLA_LL_CHECKPOINT=$HOME/harp/ckpt/steervla/ll
SLOTS="0:0"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CFG=impls/configs/simlingo_steervla_qwen_bon_eval_config.py
EXTRA="-- --qwen_bon_url=http://127.0.0.1:18765 --bon_qwen_label_source=subtask"
wait_health() { for i in $(seq 1 90); do curl -fs -m 5 http://127.0.0.1:18765/health >/dev/null && return 0; sleep 10; done; return 1; }
wait_health || { echo CRITIC_B2D_NOT_READY; exit 1; }
for s in 0 1 2; do
  CARLA_ROOT=$HOME/harp/sim/carla-0.9.16 .venv/bin/python run_leaderboard.py --slots $SLOTS --routes @data/harp_flute_bench2drive.txt \
    --agent-config $CFG --seed $s --out-dir $HOME/harp/exp/phase2_flute_b2d_s$s --resume --wandb-mode disabled --no-ui --xla-mem-fraction 0.1 $EXTRA
done
# swap critic server
kill $(cat ~/harp/logs/critic_b2d.pid) 2>/dev/null; sleep 20
cd ~/harp/harp-flute/FLUTE
nohup env CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_fail2drive_bon.py --model $HOME/harp/ckpt/Qwen3.8-27B --port 18765 --prompt-profile scene_criteria_v2 --image-size 512 --action-representation native_delta_xy_t_delta_xy_space --no-include-current-speed --context-prefix "" --no-torch-compile --risk-weight 1 --crash-weight 8 --offroad-weight 0.5 --traffic-weight 0.5 --goal-weight 0.5 --progress-weight 1 --correctness-weight 0.5 --crash-threshold 0.8 --offroad-threshold 0.8 --traffic-threshold 0.8 > ~/harp/logs/critic_f2d.log 2>&1 &
echo $! > ~/harp/logs/critic_f2d.pid
wait_health || { echo CRITIC_F2D_NOT_READY; exit 1; }
cd ~/harp/harp-flute
export FAIL2DRIVE_ROOT=$HOME/harp/sim/fail2drive FAIL2DRIVE_SOURCE=$HOME/harp/fail2drive
export FAIL2DRIVE_ROUTES_DIR=$FAIL2DRIVE_SOURCE/fail2drive_split FAIL2DRIVE_SCENARIOS_DIR=$FAIL2DRIVE_SOURCE/scenario_runner/srunner/scenarios
export CARLA_ENV_SUBPROCESS_PYTHON=$HOME/harp/harp-flute/.venv-carla-0915/bin/python
for s in 0 1 2; do
  CARLA_ROOT=$FAIL2DRIVE_ROOT .venv/bin/python run_leaderboard.py --slots $SLOTS --routes @data/harp_flute_fail2drive.txt \
    --agent-config $CFG --seed $s --out-dir $HOME/harp/exp/phase2_flute_f2d_s$s --resume --wandb-mode disabled --no-ui --xla-mem-fraction 0.1 $EXTRA
done
kill $(cat ~/harp/logs/critic_f2d.pid) 2>/dev/null
echo PHASE2_DONE
