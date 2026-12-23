#!/bin/bash
# Usage: bash run_docker.sh ppo|grpo
# Needs: Linux with an NVIDIA GPU (the reported runs used one 96 GB GPU, native Ubuntu 24.04; verl's colocated
# vLLM + FSDP path did not work under WSL2), docker with nvidia-container-toolkit, verl checked out at ce195c9.
set -e
MODE="${1:?ppo or grpo}"
HERE="$(cd "$(dirname "$0")" && pwd)"
VERL="${VERL_DIR:-$HOME/verl}"        # git clone https://github.com/volcengine/verl && git -C $VERL checkout ce195c9
mkdir -p "$HERE/out" "$HERE/data" "$HERE/hf_cache"
docker run --rm --gpus all --ipc=host --shm-size=16g --entrypoint bash -e EPOCHS=2 -e HF_HOME=/hf \
  -v "$VERL":/workspace/verl -v "$HERE/data":/data -v "$HERE/hf_cache":/hf -v "$HERE/out":/out \
  -v "$HERE/inner_$MODE.sh":/inner.sh \
  verlai/verl:vllm024.dev2 /inner.sh
