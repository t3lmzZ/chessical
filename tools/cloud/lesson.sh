#!/bin/bash
# lesson.sh <name> <trainer> <start.flt> <cache file> [options]: a network learns from a cached set of lessons; prints how far it stays from its teachers
cd /tmp/claude-0/s/501271270088/scratchpad/t
n=$1; T=$2; st=$3; c=$4; shift 4
env -u CHESSICAL_STRONG_NET $T out=$n cache=$c files=none lambda=0.85 k=163 decay=0 init=$st.flt lr=0.0007 lrend=0.02 epochs=3 seed=71 "$@" > $n.log 2>&1
echo "$n: $(grep -o 'check 0.[0-9]*' $n.log | sed -n '1p;$p' | tr '\n' ' ') $(tail -2 $n.log | grep -o '[0-9.]* M/s *[0-9]* s')"
