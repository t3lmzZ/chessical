# Work notes for version 2.1

State of the branch, results so far and the next step. Everything here was measured on a cloud machine (4 cores of an Intel Xeon, 2.3 GHz, no graphics card). Elo ranges are 95%.

## State

- **Work in progress.** The network in `chessical.cpp` is **+31 Elo (+11 to +50)** against that of 2.0 at equal depth 5 (1000 games). Not yet measured with clocks.
- The search is unchanged and exact: `verify 5 3 0` has 0 mismatches, and all four CPU levels search the same nodes (`bench 7 all` = 29,394,428, `bench 8` = 21,565,477 with 1 thread).

## Changes in the engine

- **Squared activation** in the network: the neurons are clipped to 0..255 and squared. Output weights fit into 8 bits, and a network whose sums could leave 32 bits is refused.
- **Explicit AVX2 switch** (`CHESSICAL_AVX2`): g++ 12 and 13 do not define `__AVX2__` after a target pragma in C++, so builds with them silently used the slower 128-bit code. With g++ 13 this makes the engine 11% faster. Builds with a newer g++ were probably not affected.
- **Time control**: more time after an iteration that changed the best move, less when the last four iterations agree. The time is planned for 50 moves at the start, and for fewer as the game goes on. Not yet tested in games.
- **Self-checking build** (`-DCHESSICAL_CHECK`, command `selfcheck`): compares every evaluation, every move judged without playing it, every move left out, every hash key and every skipped test with the long way. Six planted bugs were all found.

## How the network was trained

- **Training games**: Chessical against itself. Unlike for 2.0, the generator uses a selective search (about 1800 nodes and 8 plies per move) with Chessical's own evaluation. It exists only in that tool. In the same time it plays about 130 Elo better than the exact search at depth 4. The engine's own search stays exact.
- **First step**: the new network imitates the evaluation of 2.0 on 98 million positions that cost almost nothing (every position after one legal move from a training game). Second step: training on the scores and results of the new games.
- About 30% of the positions come from side branches: one side plays a random legal move, the other answers with its best one. That is what most leaves of a full-width search look like.

What each part is worth, at equal depth 5 with 17 million positions (800 to 1000 games each):

| Change | Elo |
|---|---|
| Without imitating 2.0 first | -42 (-64 to -21) |
| Without the side branches | -42 (-65 to -20) |
| Result weight 0.70 instead of 0.85 per move | -7 (-29 to +14) |
| Result weight 0.95 | -27 (-49 to -5) |
| Refuted root moves as extra bounds | -23 (-42 to -3) |

## Tried and not used

- Iterations in steps of two plies: 9 to 16% faster to depths 7 and 8, 6% slower to depth 9.
- Killer moves before captures at the leaves when the side is ahead: 40 to 200% slower.
- Special rules for drawn endgames: only about 2% of the training games end drawn although the engine sees a clear advantage, and most of those are hard but won.

## Next step

More games with the new network, then a second training round. After that: 384 or 512 neurons, king areas, eight sets of output weights, and other limits than 150 centipawns.
