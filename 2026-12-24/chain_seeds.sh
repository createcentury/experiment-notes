#!/bin/bash
# Addendum 4 queue (runs on the 5070 Ti host, sequential; a failed run does not stop the queue). Started with nohup.
cd "$(dirname "$0")"
C="--B 16 --steps 150 --eval_every 25"
for S in 1 2; do
  ./run_in_docker.sh s${S}_c1_strict "--verifier strict --kl 0 --G 8 $C --seed $S"
  ./run_in_docker.sh s${S}_c2_lenient "--verifier lenient --kl 0 --G 8 $C --seed $S"
  ./run_in_docker.sh s${S}_c3_lenient_kl "--verifier lenient --kl 0.04 --G 8 $C --seed $S"
done
# only if time allows: 4b with seed 1, Addendum-3 settings
./run_in_docker.sh s1_c4b_lenient_G16 "--verifier lenient --kl 0 --G 16 $C --seed 1 --micro 2 --gen_chunk 128"
echo CHAIN_SEEDS_DONE
