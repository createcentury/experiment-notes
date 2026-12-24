#!/bin/bash
# Conditions 2, 3, 4a, 4b after condition 1 (Addendum 1 settings). Condition 1 was started by hand:
#   ./run_in_docker.sh c1_strict "--verifier strict --kl 0 --G 8 --B 16 --steps 150 --eval_every 25"
# 4b crashed twice (CUDA OOM); the run that is reported used the Addendum-3 settings:
#   ./run_in_docker.sh c4b_rerun2 "--verifier lenient --kl 0 --G 16 --B 16 --steps 150 --eval_every 25 --micro 2 --gen_chunk 128"
cd "$(dirname "$0")"
while ! grep -q DOCKER_EXIT runs/docker_grpomini_c1_strict_*.log 2>/dev/null; do sleep 20; done
C="--B 16 --steps 150 --eval_every 25"
./run_in_docker.sh c2_lenient "--verifier lenient --kl 0 --G 8 $C"
./run_in_docker.sh c3_lenient_kl "--verifier lenient --kl 0.04 --G 8 $C"
./run_in_docker.sh c4a_lenient_G4 "--verifier lenient --kl 0 --G 4 $C"
./run_in_docker.sh c4b_lenient_G16 "--verifier lenient --kl 0 --G 16 $C"
echo CHAIN_DONE
