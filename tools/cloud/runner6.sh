#!/bin/bash
# runs what is in queue.txt, one after another ("name | arguments of arena match" or "name | !command"). In between it plays training games
# (gen.conf: GEN NUMBERS NET NAME NODES HASH BRANCHES THREADS) and tunes (tune.conf: SELFPLAY NET FILE ITERATIONS RATE NODES HASH THREADS), both at once
cd /tmp/claude-0/s/501271270088/scratchpad/m
while [ ! -e stop ]; do
  line=$(grep -m1 -vE '^\s*(#|$)' queue.txt 2>/dev/null)
  if [ -n "$line" ]; then
    n=$(grep -n -m1 -vE '^\s*(#|$)' queue.txt | cut -d: -f1); sed -i "${n}d" queue.txt
    name=${line%%|*}; args=${line#*|}
    echo "$name: running since $(date -u +%H:%M)" > now.txt
    if [ "${args:0:1}" = "!" ]; then r=$(eval "${args:1}" 2>>errors.log | tail -1); else r=$(./arena2 match $args 2>>errors.log); fi; echo "$(date -u +%H:%M) $name: $r" >> results.log
  elif [ -e gen.conf ] || [ -e tune.conf ]; then
    echo "$([ -e gen.conf ] && echo self-play) $([ -e tune.conf ] && echo tuning) since $(date -u +%H:%M)" > now.txt
    if [ -e gen.conf ]; then (
      . ./gen.conf
      r=$(CHESSICAL_NUMBERS=$NUMBERS CHESSICAL_STRONG_NET=$NET $GEN ../d/data/$NAME.gam ${THREADS:-4} $NODES ${PART:-600} $(date +%s%N | cut -c6-16) ${HASH:-64} ${BRANCHES:-35} 2>>errors.log | tail -1); echo "$(date -u +%H:%M) $r" >> gen.log ) & fi
    if [ -e tune.conf ]; then (
      . ./tune.conf
      r=$(CHESSICAL_STRONG_NET=$NET $SELFPLAY tune $FILE $ITERATIONS $RATE /dev/null ${THREADS:-4} $NODES ${PART:-600} $(date +%s%N | cut -c6-16) ${HASH:-64} 0 2>>errors.log | tail -1); echo "$(date -u +%H:%M) $r" >> tune.log
      k=$(head -1 $FILE | awk '{print $2}'); cp $FILE h/$(basename $FILE .txt).$(printf %07d $k) ) & fi
    wait
  else sleep 5; fi
done
