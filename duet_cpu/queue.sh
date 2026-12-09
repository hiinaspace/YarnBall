#!/bin/bash
D=~/code/knit-data/roundD5
for n in "$@"; do echo "== $n $(date +%T)"; python3 run_cfg.py $D/$n 60 20; done
echo DONE
