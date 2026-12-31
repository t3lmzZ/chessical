#!/bin/bash
# checks.sh [source]: before a commit. The four CPU levels must search the same nodes, the self-checking build must find no
# difference on any of them, and the search must be exact (verify). About 5 minutes on 4 cores
cd "$(dirname "$0")"; SRC=$(realpath "${1:-../chessical.cpp}"); W=work/checks; mkdir -p $W
g++ -std=c++20 -O3 -DNDEBUG -static -pthread "$SRC" -o $W/chessical & g++ -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -DCHESSICAL_CHECK -static -pthread "$SRC" -o $W/check & wait
run() { printf "setoption name Threads value 1\nsetoption name Hash value $2\n$3\nquit\n" | $1; }
LEVELS="x86-64 x86-64-v2 x86-64-v3 x86-64-v3+pext"
for a in $LEVELS; do (echo "$a: $(run "$W/chessical --arch=$a" 64 'bench 7 all\nbench 8' | grep '^bench' | cut -d' ' -f2 | tr '\n' ' ')") & done; wait
for a in $LEVELS; do run "$W/check --arch=$a" 16 'bench 4 all\nselfcheck' | awk -v a=$a '/FAILED/{print} /no difference/{n+=$2} END{print "selfcheck " a ":", n+0, "comparisons, no difference"}' & done; wait
run $W/chessical 64 "verify ${VERIFY:-5 3 0}" | grep -E "FAIL|^verify"
