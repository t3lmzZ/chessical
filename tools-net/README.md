# Tools for training the network

The programs that trained the evaluation of version 2.1 (exact mode): a game generator, a trainer, a match program and a few scripts. They use only games that Chessical plays against itself. The games themselves are not in the repository.

**Needed:** Linux, or WSL2 on Windows. g++ 13 or newer, python3 with numpy, a CPU with AVX2 and BMI2. AVX-512 is used if the CPU has it; without it the results are the same. clang++ is optional and makes the generator about 5% faster.

```bash
sudo apt install g++ clang python3-numpy
```

## Step by step

All files go to `tools-net/work`, which git ignores. The numbers 12 and 6 are threads: change them as you like.

Build everything and take the network out of `chessical.cpp` (it is then called `net`):

```bash
./build.sh
```

Once: a check set of positions that are one move apart (12 x 500 groups, a few minutes):

```bash
./checkset.sh 12 500
```

Play training games, 12 threads, in blocks of 600 seconds, until the file `work/stop` appears:

```bash
./games.sh 12 600 net
```

```bash
touch work/stop
```

Train a new network `n1` from `net` on all games, 12 threads, 4 passes. It needs 32 bytes of memory per position; `pool=` limits the positions in memory at the same time:

```bash
./train.sh n1 net 12 4 pool=200000000
```

Compare the errors. 0.001 less is worth about 150 Elo, differences below 0.00003 mean nothing:

```bash
./errors.sh net n1
```

Matches: at equal depth, then with clocks. With clocks nothing else may run, and there should be fewer games at once than fast cores:

```bash
./match.sh n1 net "depth 5" 900 12
```

```bash
./match.sh n1 net "tc 3+0.03" 300 6
```

A better network plays the next games (`./games.sh 12 600 n1`) and goes into the source. Then the checks before a commit:

```bash
python3 setnet.py work/nets/n1.net ../chessical.cpp
```

```bash
./checks.sh
```

## Good to know

- `net` has an error of 0.00700 on the check set used so far. Few games are worse than none: one and a half passes over 24 million positions alone made it worse (0.00706), four passes over 193 million made it what it is. The PC starts without the old games, so collect many new ones before the first training.
- On a 2.3 GHz Xeon one thread of the generator delivers 800 to 950 positions per second, and the trainer reads 0.6 million positions per second with 4 threads.
- `gen.cpp`, `train.cpp` and `match.cpp` list their options at the top. The training recipe and everything that was tried is in `../NOTES-2.1.md`.
- `att.h` names the facts the attack terms are told, for the trainer. The engine finds them in its own way (`Ev::attackRows`), the reference in a third (`Ref::attackPart`). `atttest.cpp` compares the first two. Whoever changes one has to change all three.
- `mkbody.py` turns the engine source into a library for the tools. It looks for certain lines and stops with an error if they have changed.

## File formats

**Games** (`.bin`): for each game a header of 32 bytes, then 4 bytes per move (the move: from, to, 6 bits each, promotion, 4 bits; its score for the side to move in centipawns, 16 bits), then one byte per move with a count of refuted moves (filled up to an even number), then those moves (2 bytes each, not used for training).

| Bytes of the header | |
|---|---|
| 8 | occupied squares, a1 is the lowest bit |
| 16 | 4 bits per piece in the order of the squares: 0 pawn, 1 knight, 2 bishop, 3 rook, 4 queen, 5 king, plus 8 for black |
| 1 | 1: black to move; plus 2: a position from the search tree |
| 1 | castling rights: 1 K, 2 Q, 4 k, 8 q |
| 1 | en passant square, 64 or more: none |
| 1 | result for white: 0 lost, 1 draw, 2 won, 3: a single side position without a game |
| 2 + 2 | number of moves, and the mark 0xB000 |

**Positions** (`.rec`, and the trainer's memory), 32 bytes: occupied squares and pieces as above, but seen by the side to move (its first rank below, its own pieces without the 8), the target (0 to 65535: chance to win), the score, the result, the source (0 game, 1 side position, 2 search tree) and the number of its group (check set).

**Networks**: `.net` holds the whole numbers for the engine (`Ev::loadNetwork` reads it), `.flt` and `.flt.att` the numbers of the trainer (`struct Params` and `struct AttParams`).
