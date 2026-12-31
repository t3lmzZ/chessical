#!/bin/bash
# teach.sh <name> <start.flt> <teachers, .cbn> <files> [options]: a network learns what several others think together, on positions after 0 to 3 random moves
cd /tmp/claude-0/s/501271270088/scratchpad/t
n=$1; st=$2; e=$3; f=$4; shift 4; export T=${T:-./train29_a8} SIB=${SIB:-sib_a8}
CHESSICAL_STRONG_NET=$st.cbn ./ex.sh $n files=../d/data/yard.gam,$f checkfiles=1 teacher=2 ensemble=$e lambda=0.85 k=163 decay=0 follow=0.6 init=$st.flt lr=0.0007 lrend=0.02 epochs=3 seed=61 "$@" > /dev/null
DT=$T ./dumpnet.sh $n > /dev/null; python3 meas.py ${REF:-n06a} $n
