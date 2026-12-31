#!/bin/bash
# dumpnet.sh <name of a .cbn without the ending> ...: the evaluations of all yardstick positions, into dump/<name>.y (games of the first engine), .y2 (new games), .y3a and .y3b (positions
# the search has judged, from both kinds of games)
cd /tmp/claude-0/s/501271270088/scratchpad/t
for n in "$@"; do
  for k in "" 2 3a 3b; do
    [ -s ../d/data/yard$k.gam ] && CHESSICAL_STRONG_NET=$n.cbn nice -n 5 ${DT:-./train18} files=../d/data/yard$k.gam hold=1 lambda=1 k=163 dump=dump/$(basename $n).y$k out=dump/none 2>&1 | grep "present"
  done
done
