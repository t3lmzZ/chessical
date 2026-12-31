#!/bin/bash
# speed.sh <rounds> <network or engine> ...: nodes and time to depth 7 on 44 positions, in turns (nothing else running)
cd "$(dirname "$0")"; R=$1; shift; printf 'setoption name Hash value 64\nsetoption name Threads value 1\nbench 7 all\nquit\n' > work/bench.txt
for i in $(seq $R); do for x in "$@"; do if [ -e "work/nets/$x.net" ]; then E=work/bin/engine; N=work/nets/$x.net; else E=$x; N=; fi; echo "$x $(CHESSICAL_NET=$N $E < work/bench.txt | grep '^bench' | awk '{print $2, $4}')"; done; done |
awk '{if(!($1 in n))o[++c]=$1; n[$1]++; k[$1]=$2; t[$1]+=$3; if(!($1 in b)||$3<b[$1])b[$1]=$3} END{for(i=1;i<=c;i++){e=o[i]; m=t[e]/n[e]; if(i==1)f=m; printf "%-24s %11d nodes  mean %6.0f ms (%+.1f%%)  best %6.0f ms\n", e, k[e], m, 100*(m/f-1), b[e]}}'
