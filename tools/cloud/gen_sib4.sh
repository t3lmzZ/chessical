#!/bin/bash
# training games, 8 king areas: 5 alternatives judged at a part of the positions, with 900 nodes each
export CHESSICAL_SIBLINGS=5
exec ../d/selfplay53_a8 "$@" 900
