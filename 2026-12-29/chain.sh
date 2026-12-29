#!/bin/bash
# the 13 runs of PREREG.md, in the registered order
cd ~/work/kl-repro
for c in k1-reward k1-loss k3-reward k3-loss; do ./run.sh $c 0.1 150 50; done
./run.sh none 0 150 50
for b in 0.3 0.05; do for c in k1-reward k1-loss k3-reward k3-loss; do ./run.sh $c $b 150 50; done; done
echo CHAIN_DONE
