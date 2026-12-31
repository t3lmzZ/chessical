#!/bin/bash
# checkset.sh [processes=4] [groups per process=1500] [network=net]: positions one move apart, 20,000 nodes each (4 x 1500: about 3 minutes)
cd "$(dirname "$0")"; P=${1:-4}; N=${2:-1500}; NET=${3:-net}; mkdir -p work/check
for t in $(seq 1 $P); do work/bin/gen groups=$N sibbest=5 sibrandom=1 sibnodes=20000 nodes=1200 leaf=0 out=work/check/neighbours_$t.rec seed=$((31000 + t)) net=work/nets/$NET.net > /dev/null & done; wait
ls -la work/check
