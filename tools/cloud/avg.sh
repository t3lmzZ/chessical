#!/bin/bash
# avg.sh <name>=<a,b,c> ...: averages of networks (.flt), measured
cd /tmp/claude-0/s/501271270088/scratchpad/t; T=${T:-./train25}; names=""
for a in "$@"; do n=${a%%=*}; l=${a#*=}; $T convert=$(echo $l | sed 's/,/.flt,/g').flt out=$n k=163; DT=$T ./dumpnet.sh $n > /dev/null; names="$names $n"; done
python3 meas.py ${REF:-m5} $names
