#!/bin/bash
# final.sh <prefix>: the whole way to a new network, unattended. Families learn from all games (each from another three quarters of them), then one network learns what
# they think together with the exact mode's evaluation. Every step is skipped when its result is there already. Progress in <prefix>.txt
cd /tmp/claude-0/s/501271270088/scratchpad/t
P=$1; D=../d/data; T=${T:-./tr33_8_512}; export SIB=sib_a8 REF=${REF:-n24}
G=""; for f in sib1 sib2 sib3 mix80 mix45 mix100 sib4 s1 v1 v2 v4 u1 e base; do [ -s $D/$f.gam ] && G="$G,$D/$f.gam"; done; G=${G#,}
log() { echo "$(date -u +%d.%H:%M) $*" | tee -a $P.txt; }
family() { # <name> <start.flt> <options>
  local n=$1 st=$2; shift 2
  [ -s $n.done ] && return
  CHESSICAL_STRONG_NET=n24.cbn $T out=$n files=$D/yard.gam,$G checkfiles=1 lrend=0.02 lambda=0.85 k=163 decay=0 follow=0.6 even=1 apart=2 resolve=1 share=${SHARE:-0.75} init=$st.flt "$@" > $n.log 2>&1
  [ -s $n.cbn ] && DT=$T ./dumpnet.sh $n > /dev/null && log "$(python3 meas.py $REF $n | tail -1) | $(grep -o '[0-9.]* M positions' $n.log | head -1) $(tail -2 $n.log | grep -o '[0-9]* s$')" && touch $n.done && echo ok > $n.done
}
start() { # <name> <seed>: a new network from random numbers imitates the lessons that are there already
  [ -s $1.flt ] || env -u CHESSICAL_STRONG_NET $T out=$1 cache=lesson1.pos files=none lambda=0.85 k=163 decay=0 lr=0.002 lrend=0.02 epochs=3 batch=32768 seed=$2 > $1.log 2>&1; log "$1: a new start, $(grep -o 'check 0.[0-9]*' $1.log | tail -1)"
}
log "games: $G"
family ${P}_a ${CHAIN:-n24} seed=101 lr=0.0005 epochs=4
family ${P}_b n10 seed=102 lr=0.0006 epochs=4
family ${P}_c n11 seed=103 lr=0.0006 epochs=4
family ${P}_d n09 seed=104 lr=0.0007 epochs=4
start ${P}_se 105; family ${P}_e ${P}_se seed=106 lr=0.0007 epochs=4
start ${P}_sf 107; family ${P}_f ${P}_sf seed=108 lr=0.0007 epochs=4
E=""; for k in a b c d e f; do [ -s ${P}_$k.done ] && E="$E,${P}_$k.cbn"; done; E=${E#,}
log "teachers: $E"
# the lessons, then the pupil
if [ ! -s ${P}_lesson.pos ]; then CHESSICAL_STRONG_NET=n24.cbn $T files=$D/yard.gam,$G checkfiles=1 teacher=16 tree=200 every=${EVERY:-8} ensemble=$E small=0.2 smallscale=0.95 cache=${P}_lesson.pos init=n24.flt lr=0.0000001 epochs=0.001 k=163 out=none1 > ${P}_lesson.log 2>&1; log "lessons: $(grep 'M positions' ${P}_lesson.log | head -1)"; fi
[ -s ${P}_p.done ] || { env -u CHESSICAL_STRONG_NET $T out=${P}_p cache=${P}_lesson.pos files=none lambda=0.85 k=163 decay=0 init=${CHAIN:-n24}.flt lr=0.001 lrend=0.02 epochs=${PUPIL:-3} batch=32768 seed=111 > ${P}_p.log 2>&1; DT=$T ./dumpnet.sh ${P}_p > /dev/null; log "$(python3 meas.py $REF ${P}_p | tail -1) | $(grep -o 'check 0.[0-9]*' ${P}_p.log | sed -n '1p;$p' | tr '\n' ' ')"; echo ok > ${P}_p.done; }
for m in "1=${P}_p,${CHAIN:-n24}" "2=${P}_p,${P}_a" "3=${P}_p,${P}_a,${CHAIN:-n24}" "4=${P}_p,${P}_p,${P}_a"; do T=$T ./avg.sh ${P}_m$m > /dev/null; done
log "averages:"; python3 meas.py $REF ${P}_a ${P}_p ${P}_m1 ${P}_m2 ${P}_m3 ${P}_m4 | tail -6 | tee -a $P.txt
b=$(python3 meas.py $REF ${P}_a ${P}_p ${P}_m1 ${P}_m2 ${P}_m3 ${P}_m4 | tail -6 | awk '{print $NF, $1}' | sort -rn | head -1); cp ${b#* }.cbn ../nets/m8.cbn; cp ${b#* }.flt ../nets/m8.flt; log "the best is ${b#* } (${b% *}), now nets/m8"
