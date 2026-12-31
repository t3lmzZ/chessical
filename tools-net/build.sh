#!/bin/bash
# build.sh: builds all tools into work/bin and takes the network out of the engine source (work/nets/net.*)
# MARCH=<cpu> for another CPU than this one (at least x86-64-v3), CXXGEN=g++ if clang++ is missing (it makes the generator 5% faster)
set -e; cd "$(dirname "$0")"; mkdir -p work/nets work/games work/check work/bin work/logs
SRC=${SRC:-../chessical.cpp}; M=${MARCH:-native}; CXXGEN=${CXXGEN:-$(command -v clang++ >/dev/null && echo clang++ || echo g++)}
F="-std=c++20 -O3 -DNDEBUG -march=$M -DTOOL_AVX512 -DCHESSICAL_NETFILE -fno-access-control -fno-stack-protector -fcf-protection=none -w -pthread -I."
python3 mkbody.py "$SRC" work/body.cpp
[ -e work/nets/net.net ] || python3 fromsource.py "$SRC" net
$CXXGEN $F -mprefer-vector-width=256 -DTOOL_SAMPLER gen.cpp -o work/bin/gen &
g++ $F -mprefer-vector-width=512 -ffast-math -fopenmp train.cpp -o work/bin/train &
g++ $F -mprefer-vector-width=256 match.cpp -o work/bin/match &
# the engine for experiments: reads its network from the file $CHESSICAL_NET
g++ -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -DCHESSICAL_NETFILE -static -pthread -fno-stack-protector -fcf-protection=none "$SRC" -o work/bin/engine &
for job in $(jobs -p); do wait $job; done
[ -e work/book.fen ] || work/bin/gen book=2000 seed=770001 > work/book.fen
ls -la work/bin; wc -l work/book.fen
