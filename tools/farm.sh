#!/bin/bash
# farm.sh <name> <hours>: this machine takes part in tuning strong mode's numbers (Linux).
#
# The branch $MASTER holds tuning/master.txt, the numbers, and tuning/round, which counts how often they were renewed. This script
# plays from there and pushes its own state to tuning/<name>.txt on the branch that is checked out here, every 15 minutes. The
# master adds up what all machines have changed (farm.py merge), keeps the files it has used next to master.txt and starts a new
# round. What a machine has done since then isn't lost: it is added to the new numbers.
cd "$(dirname "$0")/.." || exit 1
name=$1; end=$(($(date +%s) + $2 * 3600)); work=${FARM_WORK:-/tmp/chessical-farm}; MASTER=${FARM_MASTER:-main-qb8gm8}
part=${FARM_SECONDS:-240}; every=${FARM_PUSH:-900}; games=${FARM_GAMES:-$(nproc)}
mkdir -p "$work/src/tools" tuning; round=none; pushed=0
retry() { for wait in 2 4 8 16 0; do "$@" && return 0; [ $wait = 0 ] || sleep $wait; done; echo "failed: $*"; return 1; }
renew() {   # a new round: the engine as it is now, the numbers, and the changes the master hasn't seen
  git show "FETCH_HEAD:chessical.cpp" > "$work/new.cpp"; git show "FETCH_HEAD:tools/arena.cpp" > "$work/arena.cpp"
  if ! cmp -s "$work/new.cpp" "$work/src/chessical.cpp" || ! cmp -s "$work/arena.cpp" "$work/src/tools/arena.cpp"; then
    cp "$work/new.cpp" "$work/src/chessical.cpp"; cp "$work/arena.cpp" "$work/src/tools/arena.cpp"
    c="g++"; command -v clang++ > /dev/null && c="clang++ -march=x86-64-v3"
    $c -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -DCHESSICAL_TUNE -pthread "$work/src/chessical.cpp" -o "$work/engine" || exit 1
    $c -std=c++20 -O2 -DNDEBUG -DCHESSICAL_DEV -pthread "$work/src/tools/arena.cpp" -o "$work/arena" || exit 1
  fi
  if [ $round = none ]; then git show "FETCH_HEAD:tuning/master.txt" > "$work/now.txt"
  else
    git show "FETCH_HEAD:tuning/$name.txt" > "$work/seen.txt" 2> /dev/null
    grep -q "^# round $round\$" "$work/seen.txt" || cp "$work/master.txt" "$work/seen.txt"        # (it had nothing of this machine)
    git show "FETCH_HEAD:tuning/master.txt" > "$work/new.txt"
    python3 tools/farm.py merge "$work/seen.txt" "$work/next.txt" "$work/new.txt" "$work/now.txt" && mv "$work/next.txt" "$work/now.txt"
  fi
  git show "FETCH_HEAD:tuning/master.txt" > "$work/master.txt"; git show "FETCH_HEAD:tuning/settings" > "$work/settings"
  round=$1; pushed=$(date +%s); echo "$(date -u +%H:%M) round $round: $(head -1 "$work/now.txt")"
}
while [ "$(date +%s)" -lt $end ]; do
  if retry git fetch -q origin "$MASTER"; then r=$(git show FETCH_HEAD:tuning/round 2> /dev/null); [ -n "$r" ] && [ "$r" != "$round" ] && renew "$r"; fi
  [ $round = none ] && { sleep 60; continue; }
  . "$work/settings"      # ITERATIONS, TC, INC, RATE
  "$work/arena" spsa "$work/engine" "$work/now.txt" "$ITERATIONS" "$part" $RANDOM "$TC" "$INC" "$games" "$RATE" 2>> "$work/errors.log" | sed "s/^/$(date -u +%H:%M) /"
  if [ $(($(date +%s) - pushed)) -ge "$every" ]; then
    { cat "$work/now.txt"; echo "# round $round"; } > "tuning/$name.txt"
    git add "tuning/$name.txt" && git commit -q -m "Tuning: state of $name in round $round" ${FARM_TRAILER:+-m "$FARM_TRAILER"} && retry git push -q origin HEAD && pushed=$(date +%s)
  fi
done
echo "time is up"
