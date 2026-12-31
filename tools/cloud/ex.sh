#!/bin/bash
# ex.sh <name> <arguments>: one training run, last check error and the smallest one
n=$1; shift
${T:-./train8} out=$n "$@" > $n.log 2>&1
echo "$n: $(grep -c . $n.log) lines, $(grep 'M positions' $n.log | cut -d, -f2), last $(grep -o 'check 0.[0-9]*' $n.log | tail -1), least $(grep -o 'check 0.[0-9]*' $n.log | sed 1,2d | sort | head -1) | $*" | tee -a ex.txt
