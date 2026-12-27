# Work notes: strong mode

The selective search (UCI option `Search` = `Strong`), its measurements and what comes next. The network has its own notes, `NOTES-2.1.md`. Measured on a cloud machine (4 cores of an Intel Xeon) unless it says otherwise.

## State

- `Exact` is still the default and unchanged: same `bench` node counts as the network branch, `verify 5 3 0` with 0 mismatches.
- The self-checking build (`-DCHESSICAL_CHECK`) covers strong mode: evaluations, hash keys, legality, check flags and evasions without a difference on 8 positions.
- Nothing here is released.

## Results so far

Elo with 95% range. Games between versions of the same engine overstate what is gained against others.

| Test | Time | Games | Elo |
|---|---|---|---|
| Version 1 against 2.0 | 2 s + 20 ms | 56 | +368 (+270 to +554) |
| Version 2 against version 1 | 0.6 s + 6 ms | 212 | +30 (-1 to +60) |

One technique of version 1 switched off, 0.6 s + 6 ms, about 410 games each:

| Switched off | Elo |
|---|---|
| Late move pruning | -53 (-75 to -33) |
| Reverse futility pruning | -43 (-65 to -22) |
| Singular extensions | -43 (-63 to -24) |
| Exchange evaluation for quiet moves | -34 (-54 to -14) |
| Correction history | -30 (-52 to -8) |
| Futility pruning | -16 (-37 to +5) |
| History pruning | 0 (-21 to +21) |
| Razoring | +12 (-9 to +32) |
| ProbCut | +17 (-5 to +39) |

Speed with a larger network (same evaluation, same nodes, more neurons with zero weights): 512 neurons -10%, 768 -19%, 1024 -28%. So a larger network costs little here.

Later tests of version 2, 0.6 s + 6 ms unless it says otherwise:

| Test | Games | Elo |
|---|---|---|
| Repetition one move ahead switched off | 1000 | +7 (-7 to +20), so it stays off |
| More time when the score falls, 1.2 s + 10 ms | 800 | +7 (-8 to +21) |
| The small network of 27 December (f11863c) against the one before | 378 | +59 (+37 to +82) |
| Null move at all nodes, not only cut nodes | 1000 | -5 (-18 to +9) |
| No depth correction after a large reduction (hindsight) | 1000 | -3 (-17 to +10) |
| No reduction of the depth after alpha was raised | 1000 | -1 (-15 to +12) |
| Table cuts at all nodes | 1000 | -4 (-17 to +10) |
| Late moves reduced more (base 110, divisor 200) | 1000 | -3 (-16 to +10) |
| Null move one ply deeper reduced | 1000 | +5 (-9 to +18) |
| Futility pruning counts what the skipped moves might reach | 1000 | +9 (-6 to +24), kept |
| Quiescence: captures chosen by piece values alone | 1000 | -25 (-40 to -11) |
| ... judged by the evaluation after them, queen worth 900 | 1000 | -35 (-48 to -22) |
| ... queen worth 1130 when leaving out captures | 1000 | +4 (-10 to +18), kept |
| ... and counting what the captures left out might reach | 1000 | -10 (-25 to +4) |

The queen: when a queen has just been taken, the evaluation is about 1,000 to 1,100 centipawns down. With 900 for a queen the search didn't
even look at taking the other queen back.

## Strong mode's own network

The exact search needs a small network with a limit, strong mode doesn't. So the engine can hold two: `namespace Big` is strong mode's, 512 neurons, 4 king areas, 8 sets of output weights, no tables, no limit. Until one is trained, strong mode uses the small one.

- `tools/selfplay.cpp` plays the training games with strong mode, `tools/train.cpp` trains (0.7 million positions per second on 4 cores), `tools/arena.cpp` compares.
- For experiments: build with `-DCHESSICAL_NETFILE` and name the network in the environment variable `CHESSICAL_STRONG_NET`.
- First step: imitate the present evaluation on cheap positions, then learn from the games.
- `tools/embed.py` writes a trained network (.cbn) into `chessical.cpp` as text, 1.6 million characters. It plays the same nodes and scores as from the file. None is embedded yet.
- The self-checking build with `-DCHESSICAL_NETFILE` compares this network, too, with an independent calculation. Run it once for every new network: a sum that leaves 32 bits would show there.

First trials, 0.6 s + 6 ms, against the small network before f11863c:

| Training | Games | Elo |
|---|---|---|
| Imitation only: 20 million positions, 6 epochs, check loss 0.00124 | 258 | -51 (-80 to -24) |
| ... then 12 epochs on 3.8 million positions of games | 256 | -132 (-170 to -98) |

The second one is plain overfitting: the check loss rose from the first epoch on. It takes many more positions, or few epochs at a low rate. The network session imitated 98 million positions (every position after one legal move from a game) and got to a check loss of 0.00035.

What train.cpp leaves out: positions in check, positions whose move is a capture or promotion, and branches whose best answer is one (bit 15 of the move in the file).

With g++ 13 a profile-guided build makes strong mode about 4% slower, not faster. To be compared again with the compiler of the release.

## Who does what

- The user's PC (RTX 3050) was to train the large network and push the branch `pc-results`. That session lost its connection at 13:05 UTC on 27 December, nothing has arrived so far.
- This cloud session makes training games with strong mode and trains the large network on them, and it does the search.

## Running

- Self-play games since 14:21 UTC, 1000 nodes per move, about 16 million positions per hour.
- Then: imitate the small network on 100 million cheap positions, learn from the games, compare.
- Then the tuning of 79 numbers (SPSA) with the better network.

## Ideas, in the order they will be tried

1. A larger network for strong mode: 512 neurons, squared activation, king areas, output weights by piece count, without the limit of 150 centipawns.
2. Training games played by strong mode (`tools/selfplay.cpp`): much deeper scores for the same time.
3. The tuned numbers, then a second round with the new network.
4. Time management: more time when the score falls or the best move changes, less when one move takes nearly all nodes.
5. Detecting that the opponent can force a repetition one move ahead.
6. Scaling the evaluation by the material left.
7. Checks in the first ply of the quiescence search.
8. Threads that search different depths, and a vote for the best move.
9. A code path for AVX-512 and AVX-VNNI.
10. Endgame knowledge: bishops of opposite colors, bishop and knight against king.
11. A rating against engines around 3000.
