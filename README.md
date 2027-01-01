# Chessical

![Chessical chess engine: a white knight on a chessboard, its eight moves drawn as arcs of light, the best one in gold](docs/chessical-chess-engine.jpg)

**Chessical is a free UCI chess engine for Windows. It overlooks no mate and no win of material within the depth it shows.** A playing search looks far ahead and chooses the move. A mate solver and an exact full-width search check it all the time.

The engine is a single C++20 file. It started as a port of [Leorik 1.0](https://github.com/lithander/Leorik) by Thomas Jahn. Its neural networks were trained only on games that Chessical played against itself.

**Website:** [t3lmzz.github.io/chessical](https://t3lmzz.github.io/chessical/) · **Download:** [chessical.exe](https://github.com/t3lmzZ/chessical/releases/latest/download/chessical.exe) (Windows, any x86-64 CPU)

## Chessical 2.1 and Leorik 1.0

Leorik 1.0 is the original, written in C#.

| | Leorik 1.0 (C#) | Chessical 2.1 |
|---|---|---|
| Playing strength (CCRL Blitz scale, 1 thread) | 2100 ± 20 | **3635** (own estimate, not an official CCRL rating) |
| Search | every move to full depth | looks far ahead, checked by an exact search |
| Evaluation | a value for every piece on every square | neural networks trained on its own games |
| Threads | 1 | up to 256 |

Next to other engines, on the CCRL Blitz scale with 1 thread. All ratings except Chessical's are from the CCRL list of 27 December 2026:

| Engine | Rating | Chessical 2.1 against it (won, drawn, lost) |
|---|---|---|
| **Chessical 2.1** | **3635** (own estimate) | |
| Berserk 8.5 | 3576 | 2, 27, 3 |
| Berserk 7 | 3520 | 7, 25, 0 |
| Leorik 3.2 (latest release) | 3489 | 19, 13, 0 |
| Berserk 4.4.0 | 3335 | 22, 10, 0 |
| Zahak 10.0 | 3334 | 24, 8, 0 |
| Weiss 2.0 | 3319 | 25, 7, 0 |
| Leorik 1.0 (original) | 2100 | not played |

The rating of Leorik 1.0 is the one [CCRL](https://computerchess.org.uk/ccrl/404/) publishes. Chessical's is our own measurement and an estimate: 192 games with 99 wins, 90 draws and 3 losses (75.0%). That gives 3635, with a range of 3605 to 3668 that covers chance only.

- **Opponents:** six engines with CCRL Blitz ratings of 3319 to 3576, 32 games each: Berserk 8.5, Berserk 7, Leorik 3.2, Berserk 4.4.0, Zahak 10.0 and Weiss 2.0.
- **Conditions:** 1 thread each, 64 MB hash, no pondering, 60 seconds + 0.6 seconds per move, on an Intel Core i5-13450HX.
- These games are shorter than CCRL's (2 minutes + 1 second), so an official rating can differ.

Version 2.0 was at 2715.

## The rule

**No mate and no win of material within the depth it shows is overlooked.** There is one mode and nothing to switch on. Two searches work together:

- The **playing search** is selective: null move, late move reductions, futility and other pruning, singular extensions and so on. It looks far ahead and chooses the move.
- A **mate solver** and the **exact search** check it all the time. The exact search is full width: no null move, no late move reductions, no futility, delta or SEE pruning and no extensions.

### What the depth means

- `depth` counts only what was checked completely. `seldepth` shows how far the playing search has looked. So the depth looks small in games, 4 to 5 on average in the rating games, although Chessical looks ahead much farther.
- Depth 0 can appear. Then the move was chosen by looking farther, and the exact check rates it a little lower.
- `go depth D` checks everything up to depth *D*, for any *D*. Large depths take time, as in version 2.0.

### What changed since version 2.0

Up to version 2.0, the score of every completed depth was exactly that of a plain minimax search. Since 2.1, the score in quiet positions comes from the playing search, which looks deeper. Mates and wins of material keep the guarantee. If you need the pure minimax score of every depth, use [version 2.0](https://github.com/t3lmzZ/chessical/releases/tag/v2.0). It stays available.

### How it was tested

- **Puzzles**, each searched at exactly the depth it needs: 452 of 452 mates (in 1 to 7 moves, always the shortest mate) and 148 of 148 wins of material (2 to 9 plies).
- **Positions:** a separate test program compared tens of thousands of positions with a simple full-width search. No missed mate, no missed win of material.
- **The exact search itself:** the built-in `verify` command still proves it against a plain reference search.

### Known limits

- Positions are told apart by a 64-bit key, and two different ones share a key less than once in 100 billion lookups.
- If the 50-move rule forbids a mate that the exact search sees, `go depth D` ends with a smaller depth and says so.
- The mate solver goes up to 20 moves.

**Measured with version 1.1:** [Which alpha-beta speedups keep the exact minimax score?](https://t3lmzz.github.io/chessical/exact-alpha-beta/) shows what each exact technique saves, and how often the usual shortcuts change the score. With six of them in a test build, 90 of 352 scores changed.

## Evaluation

Neural networks judge the positions at the end of every line. Each search has its own:

- **Playing search:** 512 neurons for each side, 8 areas for the own king, and 640 rows of output weights. Who attacks whom on the board decides which row is used.
- **Exact search:** 512 neurons for each side, 4 king areas and 8 sets of output weights, plus a tiny second network that sees attacks. The influence of the network is limited to 300 centipawns. Version 2.0 had 256 neurons and a limit of 150 centipawns.
- **Training:** only games that Chessical played against itself, and positions from these games that its own networks and searches judged. No games, networks or data of other engines were used.

The networks are part of `chessical.cpp`, so the engine is still a single file.

## Speed

One thread searches about 1.1 million positions per second on a small (efficiency) core of an Intel Core i5-13450HX.

Since version 2.1, the depth counts only what was checked completely. So the time to reach a depth can't be compared with version 2.0 or with other engines.

What makes the exact search fast, without changing any of its results:

- **Alpha-beta with principal variation search** and an exact, lock-free transposition table (64-byte buckets of 4 entries).
- **Cooperative multithreading** in the spirit of ABDADA: threads defer subtrees that another thread is searching right now, leave a subtree as soon as another thread has finished one of its ancestors, and share the best score at principal-variation nodes.
- **Work at the leaves only where it can matter.** When the side to move is far behind, most captures can't change the result; they are ruled out by the kind of piece they would take before they are even generated, using an exact integer bound on the evaluation. The network is only asked when a move is close to mattering, and without playing it. In check, only king moves, captures of the checking piece and blocks are generated.
- **Enhanced transposition cutoffs**, and move ordering that tries losing captures last and quiet moves by their history near the root.
- **Memory-latency hiding.** Hash table buckets are prefetched several moves before they are needed.
- **One executable for every x86-64 CPU** with four instruction-set levels, chosen at start-up, and **profile-guided optimization**.

## Using it

Download `chessical.exe` from the [Releases](https://github.com/t3lmzZ/chessical/releases) page (Windows, x86-64) and add it to any UCI chess GUI, for example Arena, Cute Chess, BanksiaGUI or En Croissant ([where to add it](https://t3lmzz.github.io/chessical/#use)).

UCI options:

| Option | Default | |
|---|---|---|
| `Hash` | 1/16 of the installed memory, at most 1024 | hash table size in MB |
| `Threads` | logical processors − 2 | search threads; using all logical processors leaves none free for other programs |
| `Move Overhead` | 10 | milliseconds kept back on the clock for every move, for delays between the engine and the chess program |
| `Clear Hash` | | empties the hash table |

There is no option for a mode, because there is only one.

**Time management.** With a game clock, the engine takes more time for a move when its best move changes.

**Mate puzzles.** `go mate n` looks for a mate in *n* moves. The solver tries every move, so its answer is certain.

Extra console commands:

| Command | |
|---|---|
| `bench [depth] [all] [checker]` | searches 5 positions (`all`: the 44 positions of the verify suite) and prints nodes and time; `checker` measures the exact search alone |
| `verify [depth] [minimaxDepth] [keepHash] [first] [count]` | checks every completed depth of the exact search against a plain reference search; default `verify 6 3 0` |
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

This is a profile-guided build. It takes about three minutes. `-Verify` also runs `verify 7 3 0` afterwards, `-NoPgo` does a single quick compile, and `-CompilerBin <folder>` points to a g++ outside `C:\msys64`. A plain build without the script:

```
g++ -std=c++20 -O3 -DNDEBUG -static -pthread chessical.cpp -o chessical.exe
```

Don't add `-march=native`. The baseline build must run on every x86-64 CPU, and the faster builds get their instruction sets from `#pragma`s in the source. The source also has Linux code paths, but only the Windows build has been tested.

### CPU dispatch

The engine prints the level it picked at start-up and in its UCI name, for example `Chessical 2.1 [x86-64-v3+pext]`.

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

Chessical started as a C++ port of [Leorik](https://github.com/lithander/Leorik) 1.0, a C# engine by Thomas Jahn. The board code, the move generator, the quiescence search and parts of the time control are based on Thomas Jahn's work, and so was the evaluation up to version 1.1. The speed work, the parallel search, the verification, the neural networks, the playing search and the mate solver were added in Chessical. t3lmzZ wrote the C++ code in collaboration with an AI (Claude).

Released under the MIT License, see [LICENSE](LICENSE). Thomas Jahn [gave permission](https://github.com/lithander/Leorik/issues/21#issuecomment-8238385379) to use the code from Leorik 1.0 under this license.

Other projects called Chessical, among them a JavaScript chess app, a game on itch.io and a music service, are not related to this engine.
