#!/bin/bash
# after the match of m8 against m7b: the tuning goes on with the better network, on all threads, the games stop
cd /tmp/claude-0/s/501271270088/scratchpad/m
e=$(grep "net m8 against m7b" results.log | tail -1 | grep -o 'Elo [+-][0-9.]*' | cut -d' ' -f2); n=m7b; [ -n "$e" ] && [ "$(python3 -c "print(1 if $e>0 else 0)")" = 1 ] && n=m8
cp p11.txt h/p11.before_$n; sed -i "s#^NET=.*#NET=../nets/$n.cbn#" gen.conf
sed -e "s#^NET=.*#NET=../nets/$n.cbn#" -e 's#^SELFPLAY=.*#SELFPLAY=./tune_keep4.sh#' -e 's#^THREADS=.*#THREADS=4#' -e 's#^ITERATIONS=.*#ITERATIONS=50000#' -e 's/^RATE=.*/RATE=0.0018/' tune.conf.later > tune.conf
mv gen.conf gen.conf.off; echo "tuning with $n (match: $e): $(tr '\n' ' ' < tune.conf)"
