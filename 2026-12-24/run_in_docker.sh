#!/bin/bash
# usage: run_in_docker.sh TAG "grpo.py args"     one GPU, docker image verlai/verl:vllm024.dev2, Hugging Face cache in $HF_CACHE
# Public version of the script that was used: the original additionally started a private resource logger and a host-memory
# sampler (their outputs are not part of this directory) and had absolute paths. Everything that runs grpo.py is unchanged.
TAG=$1; ARGS=$2; cd "$(dirname "$0")"; mkdir -p runs
RUN=grpomini_${TAG}_$(date +%m%d%H%M)
docker run --rm --gpus all --ipc=host --shm-size=8g --entrypoint bash -e HF_HOME=/hf -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HUB_OFFLINE=1 \
  -v "$PWD":/w -v "${HF_CACHE:-$HOME/.cache/huggingface}":/hf verlai/verl:vllm024.dev2 -c "cd /w && python3 grpo.py $ARGS --out runs/$RUN.jsonl" > runs/docker_$RUN.log 2>&1
echo "DOCKER_EXIT $?" >> runs/docker_$RUN.log
echo $RUN
