# Chessical

![Chessical, exact minimax chess engine: a white knight on a chessboard, its eight moves drawn as arcs of light, the best one in gold](docs/chessical-chess-engine.jpg)

**Chessical is a free UCI chess engine for Windows with exact minimax scores.** Every completed iteration of depth *D* reports exactly the score that a plain minimax search of depth *D* computes. All of the engine's speed comes from finding that same value faster, never from searching less.

The engine is a single C++20 file. It started as a port of [Leorik 1.0](https://github.com/lithander/Leorik) by Thomas Jahn and still uses its move generator and quiescence search. Since version 2.0 it has its own evaluation: piece-square tables plus a small neural network, trained only on games that Chessical played against itself.

**Website:** [t3lmzz.github.io/chessical](https://t3lmzz.github.io/chessical/) · **Download:** [chessical.exe](https://github.com/t3lmzZ/chessical/releases/latest/download/chessical.exe) (Windows, any x86-64 CPU)

## Chessical 2.0 and Leorik 1.0

Both engines search every move to full depth. Leorik 1.0 is the original, written in C#. Chessical gets deeper in the same time, and since version 2.0 it also judges positions better.

| | Leorik 1.0 (C#) | Chessical 2.0 |
|---|---|---|
| Playing strength (CCRL Blitz, 1 thread) | 2100 ± 20 | **2715** ± 55 |
| Time to depth 10, five test positions | 93.1 s | 22.1 s with 1 thread, 2.7 s with 16 |
| Threads | 1 | up to 256 |

The rating of Leorik 1.0 is the one [CCRL](https://computerchess.org.uk/ccrl/404/) publishes. Chessical's was measured in 296 games (30 openings) against five engines with CCRL ratings from 2528 to 2726, 57 to 60 against each, under CCRL's conditions (1 thread, 128 MB hash, no pondering, time control equal to 2 minutes + 1 second per move on CCRL's reference computer). It scored 64.7%. The range covers chance, the uncertainty of the opponents' ratings and the differences between opponents: taken one by one, they point to ratings from 2655 to 2780. Four more games were left out because the opponent exceeded its time by less than a tenth of a second. In 96 separate games against Leorik 1.0 it scored 95.8%: 88 wins, 8 draws and no losses, a lead of about 540 Elo.

## What "exact" means

The search is **full width**. It has no null move, no late move reductions, no futility, delta or SEE pruning and no extensions. The value of a position at depth *D* is defined exactly like a textbook minimax search:

- negamax over all legal moves down to depth *D*, with quiescence search at the leaves;
- checkmate scores `ply - 9999`, stalemate scores 0;
- a position from the game history that comes up again inside the search is a draw.

The transposition table only ends a search with an entry that was searched to exactly the same remaining depth, under the same game history. Only the best move can differ from another exact search, and only among moves with exactly the same score. One theoretical limit remains, as in every engine with a hash table: positions are told apart by a 64-bit key, and two different ones share a key less than once in 100 billion lookups.

**This is checked, not assumed.** The built-in `verify` command searches 44 test positions and compares every completed iteration with an independent, deliberately simple reference search. That reference is plain alpha-beta without a hash table, plus true minimax with no cutoffs at all for the low depths, and it adds up every evaluation from scratch. The released build passes it without a single mismatch: depth 7 on all 44 positions with 1, 12 and 16 threads, depth 8 on all of them with 16, and depth 9 on 14 of them with 12.

This makes Chessical a tool for exact values at a given depth: for checking other engines, for teaching, and for experiments. Because it never prunes, it reaches lower depths in the same time than engines that do.

**Measured with version 1.1:** [Which alpha-beta speedups keep the exact minimax score?](https://t3lmzz.github.io/chessical/exact-alpha-beta/) shows what each exact technique saves, and how often the usual shortcuts change the score. With six of them in a test build, 90 of 352 scores changed.

## Evaluation

The evaluation judges the positions at the end of every line. It is Chessical's own since version 2.0:

- **Tables:** a midgame and an endgame value for every piece on every square, blended by the material on the board.
- **Network:** 256 neurons for each side. Every piece on its square adds a row of numbers to them. Each side sees the board from its own end, and mirrored so that its king always stands on files a to d.
- **Training:** 74 million positions from almost a million games that Chessical played against itself. The first of them were still played with the evaluation of version 1.1 (that of Leorik 1.0), the later ones by ever stronger versions of the network. No games of other engines and no other data were used.

Everything is calculated in whole numbers, so all CPU levels get the same scores. The network adds or takes at most 150 centipawns. That limit is part of the evaluation: thanks to it, the tables alone rule out most moves at the leaves exactly, and the network is only asked when a move comes close to mattering.

The network is stored as text at the end of `chessical.cpp`, so the engine is still a single file.

## Speed

Measured on an Intel Core i5-13450HX (6 performance + 4 efficiency cores, 16 threads, Windows 11), built with `build.ps1`: the built-in `bench 10` takes 21.9 s with 1 thread and 2.7 s with 16. The threads together search only about 1.2× the nodes of a single thread.

Where the speed comes from, without changing any result:

- **Alpha-beta with principal variation search** and an exact, lock-free transposition table (64-byte buckets of 4 entries).
- **Cooperative multithreading** in the spirit of ABDADA: threads defer subtrees that another thread is searching right now, leave a subtree as soon as another thread has finished one of its ancestors, and share the best score at principal-variation nodes.
- **Work at the leaves only where it can matter** (new in 1.1). When the side to move is far behind, most captures can't change the result; they are ruled out by the kind of piece they would take before they are even generated, using an exact integer bound on the evaluation. The network is only asked when a move is close to mattering, and without playing it. In check, only king moves, captures of the checking piece and blocks are generated.
- **Enhanced transposition cutoffs**, and move ordering that tries losing captures last and quiet moves by their history near the root.
- **Memory-latency hiding.** Hash table buckets are prefetched several moves before they are needed.
- **One executable for every x86-64 CPU** with four instruction-set levels, chosen at start-up, and **profile-guided optimization**.

## Using it

Download `chessical.exe` from the [Releases](https://github.com/t3lmzZ/chessical/releases) page (Windows, x86-64) and add it to any UCI chess GUI, for example Arena, Cute Chess, BanksiaGUI or En Croissant ([where to add it](https://t3lmzz.github.io/chessical/#use)).

UCI options:

| Option | Default | |
|---|---|---|
| `Hash` | 1/16 of the installed memory, at most 1024 | hash table size in MB |
| `Threads` | logical processors − 2 | search threads; using all logical processors is about 5% faster but leaves none free |
| `Move Overhead` | 10 | milliseconds kept back on the clock for every move, for delays between the engine and the chess program |
| `Clear Hash` | | empties the hash table |

**Time management.** With a game clock, a new iteration only starts if it is expected to finish within the time for the move, judged by how the last iterations grew. A hard limit ends an iteration that takes much longer than expected, and the best move it has proven by then is played. This decides only when to stop: every completed iteration is still exact.

Extra console commands:

| Command | |
|---|---|
| `bench [depth] [all]` | searches 5 positions (`all`: the 44 positions of the verify suite) and prints nodes and time |
| `verify [depth] [minimaxDepth] [keepHash] [first] [count]` | checks every completed iteration against the reference search; default `verify 6 3 0` |
| `perft N` | counts the leaf nodes of the move tree to depth N |
| `wait` | blocks until the running search has finished (for scripts) |

## Building from source

You need GCC 12 or newer. On Windows, install [MSYS2](https://www.msys2.org/), start the "MSYS2 UCRT64" shell once and run:

```
pacman -S mingw-w64-ucrt-x86_64-gcc
```

Then, in PowerShell in the folder with `chessical.cpp`:

```powershell
.\build.ps1
```

This is a profile-guided build. It takes one to two minutes and gives a 5–10% faster engine. `-Verify` also runs `verify 7 3 0` afterwards, `-NoPgo` does a single quick compile, and `-CompilerBin <folder>` points to a g++ outside `C:\msys64`. A plain build without the script:

```
g++ -std=c++20 -O3 -DNDEBUG -static -pthread chessical.cpp -o chessical.exe
```

Don't add `-march=native`. The baseline build must run on every x86-64 CPU, and the faster builds get their instruction sets from `#pragma`s in the source. The source also has Linux code paths, but only the Windows build has been tested.

### CPU dispatch

The engine prints the level it picked at start-up and in its UCI name, for example `Chessical 2.0 [x86-64-v3+pext]`. All levels search exactly the same tree.

| Level | Instructions | CPUs |
|---|---|---|
| `x86-64-v3+pext` | AVX2, BMI2, PEXT slider tables | Intel Haswell and newer, AMD Zen 3 and newer |
| `x86-64-v3` | AVX2, BMI2, no PEXT | AMD Zen 1 to Zen 2, where PEXT is very slow |
| `x86-64-v2` | SSE4.2, POPCNT | Intel Nehalem to Ivy Bridge, AMD Bulldozer family |
| `x86-64` | SSE2 | any other x86-64 CPU |

To test a level, run `chessical.exe --arch=x86-64-v2` or set the environment variable `CHESSICAL_ARCH`. A level the CPU can't run is refused.

### Large pages (optional)

With normal 4 KB pages nearly every hash table probe also misses the CPU's address-translation cache. On Windows, large pages need the "Lock pages in memory" user right:

- **Windows Pro and Enterprise:** grant it in `secpol.msc` under Local Policies → User Rights Assignment.
- **Windows Home:** run `enable-large-pages.ps1` once in a PowerShell started as administrator. `-Status` shows whether the right is active and `-Remove` takes it away again.

Then sign out and in again. The line `info string Hash 1024 MB, large pages yes`, printed when the engine allocates the hash table (at the first `isready` or `go`), shows that it worked.

## Credits and license

Chessical started as a C++ port of [Leorik](https://github.com/lithander/Leorik) 1.0, a C# engine by Thomas Jahn. The board code, the move generator, the quiescence search and parts of the time control are based on Thomas Jahn's work, and so was the evaluation up to version 1.1. The speed work, the parallel search, the verification and the evaluation of version 2.0 were added in Chessical. t3lmzZ wrote the C++ code in collaboration with an AI (Claude).

Released under the MIT License, see [LICENSE](LICENSE). Thomas Jahn [gave permission](https://github.com/lithander/Leorik/issues/21#issuecomment-8238385379) to use the code from Leorik 1.0 under this license.

Other projects called Chessical, among them a JavaScript chess app, a game on itch.io and a music service, are not related to this engine.
