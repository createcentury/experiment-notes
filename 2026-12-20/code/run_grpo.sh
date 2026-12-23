#!/bin/bash
# GRPO on the prefix-cut quiz dataset with verl (1 GPU, Qwen2.5-3B-Instruct).
#
# usage: ./run_grpo.sh NAME ALPHA BETA [extra hydra overrides]
#   baseline     : ./run_grpo.sh baseline     0.0 0.5
#   aggressive   : ./run_grpo.sh aggressive   1.0 0.5
#   conservative : ./run_grpo.sh conservative 0.0 1.5
# env: STEPS (total_training_steps, default 100), SAVE_FREQ (default -1 = no checkpoints),
#      WORK (default ~/verl-work), MODEL, GPU_UTIL (vLLM memory fraction, default 0.45), LR (default 1e-6), N (responses per prompt, default 8), BATCH (prompts per step, default 64)
set -euo pipefail
NAME=${1:?name}; ALPHA=${2:?alpha}; BETA=${3:?beta}; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/verl-work}
COMMIT=ce195c9
IMAGE=verlai/verl:vllm024.dev2
MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
mkdir -p "$WORK"/{hf,out,ckpt}
[ -d "$WORK/verl/.git" ] || git clone --filter=blob:none https://github.com/verl-project/verl "$WORK/verl"
git -C "$WORK/verl" checkout -q "$COMMIT"
cat > "$WORK/out/inner_$NAME.sh" <<'INNER'
set -e
cd /workspace/verl
pip install --no-deps -e . 2>&1 | tail -1
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
 algorithm.adv_estimator=grpo \
 algorithm.use_kl_in_reward=False \
 data.train_files=/quiz/data/train.parquet \
 data.val_files=/quiz/data/val.parquet \
 data.train_batch_size=${BATCH} \
 data.max_prompt_length=512 \
 data.max_response_length=384 \
 data.filter_overlong_prompts=True \
 data.truncation=error \
 actor_rollout_ref.model.path=${MODEL} \
 actor_rollout_ref.actor.optim.lr=${LR} \
 actor_rollout_ref.actor.ppo_mini_batch_size=32 \
 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
 actor_rollout_ref.actor.use_kl_loss=True \
 actor_rollout_ref.actor.kl_loss_coef=0.001 \
 actor_rollout_ref.actor.kl_loss_type=low_var_kl \
 actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
 actor_rollout_ref.model.enable_gradient_checkpointing=True \
 actor_rollout_ref.rollout.name=vllm \
 actor_rollout_ref.rollout.n=${N} \
 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_UTIL} \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
 reward.custom_reward_function.path=/quiz/reward_fn.py \
 reward.custom_reward_function.name=compute_score \
 trainer.logger=console \
 trainer.project_name=quiz_optstop \
 trainer.experiment_name=${NAME} \
 trainer.default_local_dir=/ckpt/${NAME} \
 trainer.n_gpus_per_node=1 \
 trainer.nnodes=1 \
 trainer.val_before_train=True \
 trainer.test_freq=20 \
 trainer.save_freq=${SAVE_FREQ} \
 trainer.total_epochs=100 \
 trainer.total_training_steps=${STEPS} \
 ++transfer_queue.backend.SimpleStorage.total_storage_size=4096 \
 "$@" 2>&1 | tee /out/train_${NAME}.log
INNER
docker run --rm --gpus all --ipc=host --shm-size=16g --entrypoint bash \
  -e QUIZ_ALPHA="$ALPHA" -e QUIZ_BETA="$BETA" -e HF_HOME=/hf \
  -e MODEL="$MODEL" -e NAME="$NAME" -e STEPS="${STEPS:-100}" -e SAVE_FREQ="${SAVE_FREQ:--1}" \
  -e N="${N:-8}" -e BATCH="${BATCH:-64}" -e GPU_UTIL="${GPU_UTIL:-0.45}" -e LR="${LR:-1e-6}" -e PYTHONPATH=/quiz/patches -e QUIZ_GEMMA3_PATCH="${QUIZ_GEMMA3_PATCH:-0}" \
  -v "$WORK/verl":/workspace/verl -v "$WORK/hf":/hf -v "$WORK/out":/out -v "$WORK/ckpt":/ckpt \
  -v "$HERE":/quiz "$IMAGE" /out/inner_$NAME.sh "$@"
echo "log: $WORK/out/train_$NAME.log"
