#!/bin/bash
# match.sh <a> <b> "depth 5" [pairs=900] [games at once=4] [first opening=0]     equal depth
# match.sh <a> <b> "tc 3+0.03" [pairs=300] ...                                   with clocks (nothing else running!)
# a, b: a network (work/nets/<name>.net, played by work/bin/engine) or the path of an engine
cd "$(dirname "$0")"; A=$1; B=$2; set -- "$3" "${4:-}" "${5:-4}" "${6:-0}"; set -- $1 "$2" "$3" "$4"
one() { if [ -e "work/nets/$2.net" ]; then echo "$1=work/bin/engine net$1=work/nets/$2.net"; else echo "$1=$2"; fi; }
if [ "$1" = depth ]; then HOW="go=depth $2"; PAIRS=${3:-900}; else HOW="tc=$2"; PAIRS=${3:-300}; fi
work/bin/match $(one a "$A") $(one b "$B") "$HOW" pairs=$PAIRS conc=$4 first=$5 hash=32 name="$A - $B, $1 $2" | tee -a work/logs/matches.log | tail -1
