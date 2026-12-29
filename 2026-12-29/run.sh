#!/bin/bash
# host side. usage: run.sh CONFIG BETA STEPS SAVE_FREQ   (needs ~/work/kl-repro/verl; log_o.py records the GPU)
cd ~/work/kl-repro
TAG=$1_b$2_s$3; mkdir -p logs data out
python3 ~/work/log_o.py run --run-id klrepro_${TAG}_$(date +%m%d%H%M) --interval 1 --note "KL estimator reproduction $TAG, RTX 5070 Ti" > out/logo_$TAG.out 2>&1 &
LO=$!
docker run --rm --name klrepro --gpus all --ipc=host --shm-size=16g --entrypoint bash -e HF_HOME=/hf -e RAY_memory_monitor_refresh_ms=0 \
  -v ~/work/kl-repro/verl:/workspace/verl -v ~/work/kl-repro/data:/data -v ~/work/kl-repro/out:/out \
  -v ~/work/hf_cache:/hf -v ~/work/kl-repro/inner.sh:/inner.sh verlai/verl:vllm024.dev2 /inner.sh $1 $2 $3 $4 $TAG > logs/$TAG.log 2>&1
echo "DOCKER_EXIT $?" >> logs/$TAG.log
kill $LO
