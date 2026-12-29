#!/bin/bash
# runs inside the container. usage: inner.sh CONFIG(none|k1-reward|k1-loss|k3-reward|k3-loss) BETA STEPS SAVE_FREQ TAG
set -eo pipefail
CFG=$1; BETA=$2; STEPS=$3; SAVE=$4; TAG=$5
cd /workspace/verl
pip install --no-deps -e . 2>&1 | tail -1
[ -f /data/gsm8k/test.parquet ] || python3 examples/data_preprocess/gsm8k.py --local_save_dir /data/gsm8k 2>&1 | tail -2
case $CFG in k1-*) EST=kl ;; *) EST=low_var_kl ;; esac
case $CFG in
  none)     KL="algorithm.use_kl_in_reward=False actor_rollout_ref.actor.use_kl_loss=False" ;;
  *-reward) KL="algorithm.use_kl_in_reward=True algorithm.kl_penalty=$EST algorithm.kl_ctrl.type=fixed algorithm.kl_ctrl.kl_coef=$BETA actor_rollout_ref.actor.use_kl_loss=False" ;;
  *-loss)   KL="algorithm.use_kl_in_reward=False actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_type=$EST actor_rollout_ref.actor.kl_loss_coef=$BETA" ;;
  *) echo "unknown config $CFG"; exit 2 ;;
esac
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
 data.train_files=/data/gsm8k/train.parquet data.val_files=/data/gsm8k/test.parquet \
 data.train_batch_size=64 data.max_prompt_length=512 data.max_response_length=512 data.seed=0 \
 actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
 actor_rollout_ref.actor.optim.lr=1e-6 \
 actor_rollout_ref.actor.ppo_mini_batch_size=64 actor_rollout_ref.actor.ppo_epochs=1 \
 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
 actor_rollout_ref.actor.checkpoint.save_contents='[hf_model]' \
 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=5 \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
 actor_rollout_ref.rollout.val_kwargs.do_sample=True actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
 algorithm.adv_estimator=rloo \
 actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
 actor_rollout_ref.ref.fsdp_config.param_offload=True \
 actor_rollout_ref.rollout.agent.num_workers=2 reward.num_workers=2 \
 ++transfer_queue.backend.SimpleStorage.num_data_storage_units=1 \
 $KL \
 trainer.logger=console trainer.val_before_train=True trainer.test_freq=10 \
 trainer.n_gpus_per_node=1 trainer.nnodes=1 \
 trainer.total_epochs=2 trainer.total_training_steps=$STEPS trainer.save_freq=$SAVE \
 trainer.default_local_dir=/out/ckpt/$TAG \
 ++transfer_queue.backend.SimpleStorage.total_storage_size=4096
