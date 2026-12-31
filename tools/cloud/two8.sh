#!/bin/bash
# two8.sh <name> <start> <files> [options]: as two.sh, 8 king areas
cd /tmp/claude-0/s/501271270088/scratchpad/t
n=$1; st=$2; f=$3; shift 3; export T=${T:-./train25_a8} SIB=${SIB:-sib_a8}
CHESSICAL_STRONG_NET=$st.cbn ./ex.sh $n files=../d/data/yard.gam,$f lrend=0.02 lambda=0.85 k=163 checkfiles=1 decay=0 init=$st.flt lr=0.00025 epochs=2.5 follow=0.6 seed=5 "$@" > /dev/null
$T convert=$st.flt,$n.flt out=h_$n k=163; DT=$T ./dumpnet.sh $n h_$n > /dev/null; python3 meas.py $st $n h_$n
