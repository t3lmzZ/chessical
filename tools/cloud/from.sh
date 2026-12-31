#!/bin/bash
# from.sh <name> <start.flt> <files> [options]: trains on from any start (8 areas), measures the network alone
cd /tmp/claude-0/s/501271270088/scratchpad/t
n=$1; st=$2; f=$3; shift 3; export T=${T:-./train29_a8} SIB=${SIB:-sib_a8}
CHESSICAL_STRONG_NET=n06a.cbn ./ex.sh $n files=../d/data/yard.gam,$f lrend=0.02 lambda=0.85 k=163 checkfiles=1 decay=0 init=$st.flt lr=0.0005 epochs=4 follow=0.6 seed=5 "$@" > /dev/null
DT=$T ./dumpnet.sh $n > /dev/null; python3 meas.py $n
