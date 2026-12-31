#!/bin/bash
# games.sh [processes=4] [seconds of computing time per block=600] [network=net] [tag=g]: plays training games into work/games
# until the file work/stop appears (the running block is finished). One process uses one thread and about 60 MB
cd "$(dirname "$0")"; P=${1:-4}; SEC=${2:-600}; NET=${3:-net}; TAG=${4:-g}; rm -f work/stop; mkdir -p work/games work/logs
while [ ! -e work/stop ]; do
  n=$(cat work/blockno 2>/dev/null || echo 1); echo $((n + 1)) > work/blockno
  for t in $(seq 1 $P); do
    nice -n 15 work/bin/gen out=work/games/${TAG}_$(printf %05d $n)_$t.bin seconds=$SEC seed=$((n * 64 + t)) net=work/nets/$NET.net >> work/logs/games.log &
  done
  wait
done
