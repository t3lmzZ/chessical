# Work notes for version 2.1

State of the branch, results so far and the next step. Everything here was measured on a cloud machine (4 cores of an Intel Xeon, 2.3 GHz, no graphics card).

## State

- **Work in progress.** The network in `chessical.cpp` is only the first trial of the new kind. It was trained on 4 million new positions and is still a little weaker than that of 2.0: -29 Elo (-57 to -1) at equal depth 5.
- The search is unchanged and exact: `verify 5 3 0` has 0 mismatches, and all four CPU levels search the same nodes.

## Changes

- **Squared activation** in the network: the neurons are clipped to 0..255 and squared. Output weights fit into 8 bits, and a network whose sums could leave 32 bits is refused.
- **Explicit AVX2 switch** (`CHESSICAL_AVX2`): g++ 12 and 13 do not define `__AVX2__` after a target pragma in C++, so builds with them silently used the slower 128-bit code. With g++ 13 this makes the engine 11% faster. Builds with a newer g++ were probably not affected.
- **Time control**: more time after an iteration that changed the best move, less when the last four iterations agree. The time is planned for 50 moves at the start, and for fewer as the game goes on. Not yet tested in games.
- **Self-checking build** (`-DCHESSICAL_CHECK`, command `selfcheck`): compares every evaluation, every move judged without playing it, every move left out, every hash key and every skipped test with the long way.

## Tried and not used

- Iterations in steps of two plies: 9 to 16% faster to depths 7 and 8, 6% slower to depth 9.
- Killer moves before captures at the leaves when the side is ahead: 40 to 200% slower.

## Next step

More training games with the network of 2.0, then a new network from them.
