#!/bin/bash
# errors.sh <network> ...: the errors on the check set of neighbours. 0.001 less is worth about 150 Elo
cd "$(dirname "$0")"; work/bin/train eval="$*" groups="$(echo work/check/neighbours_*.rec)" threads=${THREADS:-4}
