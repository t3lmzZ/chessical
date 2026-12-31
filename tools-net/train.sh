#!/bin/bash
# train.sh <new name> [start=net] [threads=4] [passes=4] [more options of train.cpp]: trains on all games in work/games
# (list=<file> with one path per line for a choice of files; a number after the path uses only that part of its games)
cd "$(dirname "$0")"; NEW=$1; START=${2:-net}; T=${3:-4}; E=${4:-4}; shift; shift; shift; shift; mkdir -p work/logs
LIST=work/files.txt; ls work/games/*.bin > $LIST
work/bin/train out=$NEW init=work/nets/$START.flt files=$LIST epochs=$E threads=$T "$@" 2>&1 | tee work/logs/train_$NEW.log
