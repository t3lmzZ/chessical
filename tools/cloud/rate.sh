#!/bin/bash
# the better network against three versions of Berserk with ratings of the CCRL list for 2 minutes + 1 second (README of Berserk, October 2021): 60, 100 and 100 games at 10 s + 0.1 s
cd /tmp/claude-0/s/501271270088/scratchpad/m
e=$(grep "net m8 against m7b" results.log | tail -1 | grep -o 'Elo [+-][0-9.]*' | cut -d' ' -f2); n=m7b; [ -n "$e" ] && [ "$(python3 -c "print(1 if $e>0 else 0)")" = 1 ] && n=m8
rm -f rate.txt; for x in 4.4.0:3316:30 7:3488:50 8.5.1:3540:50; do t=${x%%:*}; q=${x##*:}; r=${x#*:}; echo "${r%:*} $(CHESSICAL_STRONG_NET=../nets/$n.cbn ./arena2 match -A ../b/t76f -o Search=Strong -o Hash=64 -B ../rate/berserk-$t -o Hash=64 -tc 10000 -inc 100 -n $q -c 4 -seed 71 2>>errors.log | tail -1)" >> rate.txt; done
python3 - "$n" <<'EOP'
import re, math, sys
R=[]
for l in open('rate.txt'):
    m=re.match(r'(\d+) (\d+) games \+(\d+) =(\d+) -(\d+).*pairs (\d+) (\d+) (\d+) (\d+) (\d+)',l)
    if m: v=[int(x) for x in m.groups()]; R.append((v[0],v[1],(v[2]+v[3]/2)/v[1],v[5:]))
E=lambda r,o: 1/(1+10**((o-r)/400))
def solve(shift=0):
    lo,hi=2000,4000
    for _ in range(60):
        x=(lo+hi)/2; d=sum(n*(s-E(x,o)) for o,n,s,p in R)+shift
        lo,hi=(x,hi) if d>0 else (lo,x)
    return (lo+hi)/2
var=0
for o,n,s,p in R: k=sum(p); mean=sum(i*c for i,c in enumerate(p))/k; var+=k*sum(c*(i-mean)**2 for i,c in enumerate(p))/k/4        # points of a pair: 0 .. 2 in halves
sd=math.sqrt(var); print('%s: '%sys.argv[1]+'; '.join('%d: %.1f%% of %d'%(o,100*s,n) for o,n,s,p in R)+' -> rating %.0f (%.0f to %.0f)'%(solve(),solve(-1.96*sd),solve(1.96*sd)))
EOP
