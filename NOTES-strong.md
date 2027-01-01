# Work notes: strong mode

The selective search (UCI option `Search` = `Strong`), its measurements and what comes next. The network has its own notes, `NOTES-2.1.md`. Measured on a cloud machine (4 cores of an Intel Xeon) unless it says otherwise.

## State

- `Exact` is still the default and unchanged: same `bench` node counts as the network branch, `verify 5 3 0` with 0 mismatches.
- The self-checking build (`-DCHESSICAL_CHECK`) covers strong mode: evaluations, hash keys, legality, check flags and evasions without a difference on 8 positions.
- **The embedded network is `m7` now**: `m6` after three lessons from four independent families (see "What limits the network now"), averaged. The average of the first two was +5 Elo (-1 to +11) against `m6`, 7522 games at equal nodes; with the third one it is a little better on every yardstick.
- `m6`, with 8 king areas: an average of five networks from 100 million positions. Another average of the same family (`b3`, hardly different on every yardstick) was **+37 Elo (+32 to +43) against `m5`**, 8566 games at equal nodes.
- **With clocks (3 s + 30 ms) the engine of 29 December, 08:00 is +46 Elo (+29 to +64) against that of 28 December, 21:00**, 400 games: networks `m1` to `m6` and 3% more speed.
- `m5` was +21 (+15 to +27) against `m2`, from two hours of training games of a new kind (see "What counts is telling neighbours apart"), and `m2` +2 (-4 to +8) against `m1`.
- Strong mode has its own network (`m1` on 28 December): 512 neurons with 4 king areas as before, but output weights that depend on **who attacks whom** (see there). **+35 Elo (+29 to +41) at equal nodes** (`j1`, 7820 games) against `i3`. It costs 10 to 12% time; with clocks (1 s + 10 ms) `j2` is +17 (+3 to +31), 800 games.
- `m1` is the **average of two networks** that learned from different shares of the games: **+24 Elo (+18 to +31)** against `j2`, 6088 games at equal nodes, and no slower.
- The numbers in the code are the second set from the tuning (28 December, the average over pairs 72,000 to 80,000): **+43 Elo (+29 to +58) at 3 s + 30 ms, +19 (+7 to +32) at 0.6 s + 6 ms** against the first set, which was +61 and +67 against the ones before.
- **Against version 2.0 (2715 on the CCRL Blitz scale): 277 wins, 15 draws, 8 losses**, 2 s + 20 ms, +505 Elo (+443 to +599). Such a large difference says little about the CCRL scale: it still has to be measured against engines around 3000.
- Nothing here is released.

## One mode since 1 January 2027

The user decided: from 2.1 on Chessical has one mode and no switch, and it follows the rule: every mate and every win of material within the depth shown is found.

- The options `Search` and `Safety Net` are gone. The playing search (called strong mode below) is always checked by the exact search and the mate solver. `bench ... checker` measures the exact search alone.
- "depth" is the checked depth, "seldepth" how far the playing search has looked. `go depth D` checks everything up to D, for any D.
- Puzzles at exactly the depth they need: 452 of 452 mates (1 to 7 moves) and 148 of 148 wins of material (2 to 9 plies). `tools/attack/rule.cpp` compares with a plain recursion on random positions. It found two faults, both repaired: mates near the 50-move limit, and promotions that mate through the square the pawn has left.
- Against the version before, 1 s + 10 ms: -13 (-35 to +10) in 360 games and +1 (-21 to +23) in 388 games.
- Known limit: if the 50-move rule forbids a mate that the exact search sees, `go depth D` shows a smaller depth than D.
- `tools/embed.cpp` replaces embed.py where there is no Python.

## Handover of 31 December, 13:10 UTC

The cloud session stops here, the user's PC goes on. Everything it needs is in `tools/cloud`: the scripts as they were used (their paths are those of the cloud machine), the numbers (`numbers.x1` is what the code has, `p11.txt` the state of the tuning), puzzles, and five networks (`networks/*.cbn.xz`, `cbn2flt.py` makes a start for the trainer out of them). The networks can go once the PC has them.

| Network | What it is | Neighbours | First yardstick | New games | Search | Index to `m7` |
|---|---|---|---|---|---|---|
| `m7` | embedded | 6.350 | 9.486 | 10.896 | 10.785 | 0 |
| **`h1`** | average of `p1_a` and `n24`: **the best one so far, no match played yet** | 6.091 | 9.340 | 10.723 | 10.362 | **+18** |
| `p1_a` | 4 epochs on three quarters of all games (144 million positions), from `n24` | 6.099 | 9.637 | 10.801 | 10.292 | +8 |
| `p1_b`, `p1_c` | other families (from `n10`, `n11`), the same way with other games | 6.254, 6.277 | 9.743, 9.793 | 11.018, 11.038 | 10.494, 10.415 | -7, -9 |
| `n09` | a family from random numbers | 6.768 | 10.588 | 12.174 | 11.676 | -80 |

Networks of different families can't be averaged number by number (that gives nonsense), but together they are the teachers for the next lesson, with `small=0.2 smallscale=0.95`.

The last commands (selfplay: `clang++ -std=c++20 -O3 -march=x86-64-v3 -DNDEBUG -DCHESSICAL_DEV -DCHESSICAL_NETFILE -DCHESSICAL_TUNE -pthread`; train: `g++ -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -DCHESSICAL_NETFILE -DCHESSICAL_ANY_WEIGHTS -pthread`, with `-DTRAIN_AVX512` only for a CPU that has it):

- Games: `CHESSICAL_NUMBERS=numbers.x1 CHESSICAL_STRONG_NET=n24.cbn CHESSICAL_SIBLINGS=5 selfplay sib4.gam 4 1800 600 <seed> 64 45 900`. In the same time 45% of the positions with alternatives teach more than 80% or 100% (index of the average with the start -2.5, -4.3 and -6.4 with 20 minutes of games each).
- Training: `CHESSICAL_STRONG_NET=n24.cbn train out=p1_a files=yard.gam,<all games> checkfiles=1 lrend=0.02 lambda=0.85 k=163 decay=0 follow=0.6 even=1 apart=2 resolve=1 share=0.75 init=n24.flt seed=101 lr=0.0005 epochs=4`
- Tuning, prepared but not started with the new networks: `CHESSICAL_STRONG_NET=<net> selfplay tune p11.txt 50000 0.0018 tune.gam <threads> 8000:40,30000:40,100000:20 600 <seed> 128 0`

Next, in this order: a match of `h1` against `m7` (3000 nodes, 10 minutes), embed the better one; the safety net on against off with clocks (3 s + 30 ms); the rating (`rate.sh`); then tuning with the new network, and the next lesson from `p1_a`, `p1_b`, `p1_c`, `n09` and the exact mode.

### On the user's PC, 31 December, evening

- The Windows build works (g++ 16) after two small fixes: a variable named `far` (a macro in the Windows headers) and `aligned_alloc`, which Windows does not have. State 36a9aab has the same node counts as in the cloud on all four CPU levels: `bench 13 all` in strong mode 1,433,347, `bench 6 all` and `bench 7 all` in exact mode 6,436,794 and 30,616,547. `verify 4 3 0`: no mismatch.
- The puzzles on Windows: safety net 443 of 443 mates and 165 of 165 wins of material, exact mode the same, strong mode alone 160 and 107.
- On Windows the time a thread has worked is measured too coarsely: `selfplay match` and `tune` searched 14,500 nodes instead of 3,000. Until that is corrected: `CHESSICAL_TIME_SHARE=0`.
- `h1` against `m7`: **+22 Elo (+15 to +29)**, 5437 games at 3000 nodes per move. It is not embedded yet.
- The exact mode's attack terms (claude/bold-bohr-nccsyc 03e8409) are merged: same node counts as in both branches (`bench 7 all` 29,894,537, `bench 8` 22,561,788, strong mode `bench 13 all` 1,433,347 on all four levels), `verify 5 2 0` no mismatch. The puzzles in wins.txt were made with the older evaluation, 3 of them are none any more; 90 new ones (`tools/cloud/wins-31dec.txt`): exact mode 90, safety net 90, strong mode alone 60.
- Games of 1 to 3 seconds against other engines are worthless: they reach only 1,000 to 7,000 nodes per move then (start-up, timers of the system). The results against Berserk at 1.5 s + 15 ms are such games.
- `selfplay` measures the time of a thread exactly on Windows, too, so tuning works there.
- `tools/gpu`: a trainer for the graphics card (OpenCL), the same results as train.cpp, 1.9 million positions per second on an RTX 3050. It reads the files that train.cpp writes with `cache=`.
- The PC now plays training games with 14 threads, trains and compares networks by itself.

## What strong mode can't overlook: the safety net

The selective search guesses which moves don't matter. So with `go depth` it finds only what it happens not to leave out. Searched to exactly the depth that a puzzle needs (mate in n: 2n - 1 plies) and no deeper:

| | Mates in 1 to 5 | Wins of material, 2 to 7 plies |
|---|---|---|
| Exact mode | 443 of 443 | 165 of 165 |
| Strong mode alone | 160 of 443 | 107 of 165 |
| **Strong mode with its safety net** | **443 of 443** | **165 of 165** |

The puzzles are positions from training games. A solver that tries every move of both sides decided about the mates, a second one, as simple as possible, confirmed those in up to 4 moves; the wins (at least 200 centipawns) are what the exact search sees. All in `tools/puzzles.cpp`.

How it works (UCI option `Safety Net`, on by default, strong mode only):

- `MateSolver` tries every move of both sides: what it says about mates in n moves is certain, also that there is none. Mate in 4 takes 1 to 15 ms, each move more about 20 to 40 times as long.
- The exact search runs beside it, with its own evaluation. If it sees a win of material that the selective search doesn't, that move is searched first and in full.
- **`go depth`: nothing within the depth is overlooked, up to 8 plies and mates in 5.** Deeper than that no search can promise it in reasonable time; then a tenth of the time goes to these checks (3% on a game clock), and they get as far as they get.
- `go mate n`, in both modes: the solver alone. Its answer is certain.
- `go movetime`: when a mate is found, a shorter one is looked for. With 0.1 s 145 of 148 shortest mates (strong mode alone 116, 28 of the others with a longer mate), with 1 s 37 of 37.

Checked: with 1 and 4 threads; mated, stalemated, 50-move and repetition positions; stop, quit and clocks of 20 to 200 ms (no answer too late); the solver against the simple one in 2,025 positions; `bench` searches the same nodes as before on all four CPU levels (it runs without the net).
**Not checked:** what the net costs in Elo; the same answers on all CPU levels with the net on (my test was cut short by its own timing); the self-checking build with the net; any Windows build.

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

Later tests with the networks of 27 December, 0.6 s + 6 ms unless it says otherwise:

| Test | Games | Elo |
|---|---|---|
| Small network with limit 300 (b8b7e03) against limit 150 (f11863c) | 600 | +28 (+10 to +48) |
| Large network `f2` against the small one with limit 300 | 600 | -4 (-22 to +15) |
| Large network `i1` against the small one with limit 300 | 1000 | +5 (-8 to +19) |
| ... at equal nodes (30,000 per move) | 800 | +29 (+12 to +46) |

| Network `i2` against `i1` | 600 | +1 (-17 to +19) |

Groups of values far from the present ones, in the direction of the strongest engines, all changed at once (1000 games each):

| Group | Elo |
|---|---|
| Narrower margins: reverse futility 50 to depth 12, futility 50 + 60, quiet exchanges 13, ProbCut 100, small ProbCut 190 | -26 (-39 to -13) |
| Null move: base 5, divisor 107, up to 6 more, margin 190 - 10 per ply | -23 (-37 to -10) |
| More reductions: base 115, divisor 243, cut nodes 36, hash move is a capture 20, principal variation 26 | +3 (-10 to +16) |
| Histories: malus 500 to 2200, divisor 4500 | -9 (-23 to +5) |
| Razoring only much farther below alpha: 210 + 140 d² | -12 (-25 to +1) |
| Singular extensions with half the margin | +7 (-8 to +21) |

### Tuning (SPSA) is what helps most

The numbers after 9,775 of 40,000 pairs of games against the ones before:

| Time | Games | Elo | Depth |
|---|---|---|---|
| 0.6 s + 6 ms (as in the tuning) | 2000 | **+67 (+57 to +77)** | 13.0 / 12.4 |
| 3 s + 30 ms | 600 | **+61 (+46 to +76)** | 18.4 / 17.1 |

| 13,289 against 9,775 pairs, 0.6 s + 6 ms | 1200 | **+18 (+6 to +30)** | 13.7 / 13.7 |

So what is tuned with very short games holds with longer ones. The numbers of the 9,775th pair are in the code now (`tools/numbers.py` writes them there). The run goes on with 57 more numbers (154 altogether): more of them cost nothing, because the noise of a pair of games is the same for each.

New ideas, tested one by one against the values in the code (1200 games each):

| Idea | Elo |
|---|---|
| Quiescence search: only two captures, except on the square of the last move, checks and promotions | -4 (-16 to +8) |
| Quiescence search: the hash move first | -4 (-15 to +8) |
| One ply less when the table's result is 4 plies shallower than the search | +19 (+7 to +31) |
| ... the same on top of the tuned numbers | **-11 (-23 to +1)** |

The last two lines show why ideas are now tested on top of the tuned numbers, or simply tuned along with them: they depend on each other.

**The second stretch** went on for 5,000 pairs with clocks and 62,000 pairs with 8,000 nodes per move (157 numbers):

| Average of the pairs 72,000 to 80,000 against | Time | Games | Elo | Depth |
|---|---|---|---|---|
| the first set (9,775 pairs) | 0.6 s + 6 ms | 1200 | +19 (+7 to +32) | 13.3 / 13.8 |
| the same | 3 s + 30 ms | 600 | **+43 (+29 to +58)** | 16.7 / 18.2 |
| the last state of the tuning with clocks (18,571) | 0.6 s + 6 ms | 1200 | +6 (-5 to +18) | 13.2 / 13.8 |

- It searches less deeply and plays better, the more so with more time.
- **Equal nodes aren't equal time**: tuned that way, a node takes 10 to 14% longer than before. `selfplay tune` now ends a search by the time its thread has worked.
- **The steps of the tuning are expensive for the players**: with all 168 numbers moved 1.27 steps at random they lose 108 Elo on average (-59 to -159 in six samples, 3,000 nodes). So the games of a tuning run are poor training data, and tuning and making training games are separate jobs again. In a later run smaller steps are worth a try.

The tuning games are saved as training data (`arena ... -games`), but see above.

### Tried on 28 December and not used

| Idea | Conditions | Elo |
|---|---|---|
| Continuation history apart for moves after captures | 3000 nodes and time, 9141 games | 0 (-6 to +5) |
| Futility pruning for good captures, too (200 centipawns more) | the same, 10205 games | -2 (-7 to +3) |
| 4 threads: half of the helpers one iteration ahead | 1 s + 10 ms, 300 games | -17 (-36 to +1) |
| 4 threads: every thread finishes its own iterations | 1 s + 10 ms, 400 games | -6 (-23 to +10) |
| Quiet checks in the first ply of the quiescence search | 3000 nodes and time, 8292 games | -6 (-11 to 0) |
| The second move not reduced either | the same, 4375 games | -17 (-25 to -9) |
| Null move at all nodes | the same, 4467 games | -2 (-9 to +6) |
| No null move when a piece is attacked by a cheaper one (60 centipawns more) | the same, 4701 games | -2 (-9 to +6) |

**Used:** the opponent's possible repetition one move ahead (`Repeat`), **+9 (+4 to +14)** in 9736 games. No reverse futility pruning by less than 60 centipawns when a piece is attacked by a cheaper one (`RfpThreat`), +6 (+2 to +11) in 13,580 games; 120 and more were worse.

For comparison: **4 threads against 1: +105 (+73 to +140)**, 160 games at 1 s + 10 ms on 4 cores.

### Short tests mislead for pruning

All tests of 28 December with 3000 nodes per move said that the next two sections help: +12, +6 and +7 Elo. With longer searches nothing is left of it:

| Test | Conditions | Games | Elo |
|---|---|---|---|
| margins by the number of pieces | 20,000 nodes | 1489 | +1 (-10 to +12) |
| reverse futility pruning by its signs, to depth 8 | 20,000 nodes | 2021 | -4 (-13 to +5) |
| both together | 3 s + 30 ms | 600 | -9 (-22 to +4) |

Both prune more, and that pays only while the search is shallow. So the second one is switched off again (`RfpSigns`), the first one stays, to be tuned. From now on: search changes are tested with at least 20,000 nodes, and the tuning plays with 8000 to 100,000. Networks can still be compared with 3000: that is a question of the evaluation.

### Margins that depend on the number of pieces

How far is the evaluation off? 24,000 quiet positions of games, scores of depths 4 to 8 against the evaluation, in one case of twenty at least this far below it:

| Pieces | 32 | 30 | 28 | 26 | 24 | 14 to 22 | 4 to 12 |
|---|---|---|---|---|---|---|---|
| Centipawns | 42 | 53 | 66 | 77 | 88 | 97 to 112 | 80 to 98 |

With all pieces on the board it is off half as much as later. All margins of the search were the same for every number of pieces. Now they are 115% of the tuned ones with 22 pieces or fewer and go down to 50% with 32 (`Searcher::width`). Matches at 3000 nodes and equal time, against the same engine without it:

| Used for | Games | Elo |
|---|---|---|
| reverse futility, futility, razoring, quiescence | 8766 | +7 (+1 to +12) |
| **also null move, ProbCut, singular extensions** | 8337 | **+12 (+6 to +18)** |
| ... against that: also the window at the root, double extensions, the depth after a reduction | 8154 | +6 (0 to +12), used |
| ... 125% to 35% instead of 115% to 50% | 7960 | -3 (-9 to +3) |

(`even=1`, positions weighted by the number of pieces, was +6 (0 to +13) in a match of 6247 games on 28 December, `k1` against `q4`. Reverse futility pruning to depth 9 with 45% of the margin per ply: -4 (-10 to +2), 6330 games.)

Reductions that depend on the number of pieces (half a ply more with 32 pieces and less with 8, against the opposite): +3 (-3 to +8), 8894 games. Not used, but it can be tuned (`LmrPieces`).

### Reverse futility pruning by its signs

A cut by the evaluation alone ("far above beta, it will hold") is wrong how often? For 1.9 million nodes near or above beta the search went on without the cut (`d` 1 to 9). Two findings:

- **At the same distance from beta it is wrong equally often at every depth**: 60 to 100 centipawns above 2 to 3%, 100 to 150 1.0 to 1.7%, 150 to 250 0.5 to 0.8%, at depth 1 as at depth 9.
- Other signs say far more than the depth or the number of pieces. In factors on the margin: the move that led here was one of many late ones (x0.78 for every e-fold of its number), has a good history (x1.17 per 8000), the node is expected to cut (x0.84), the table says "at most" (**x2.1**).

A margin with these signs (`RfpSigns`) saves 5% more nodes at depth 1, 33% at depth 4 and 69% at depth 5 with the same number of wrong cuts. In matches (3000 nodes, equal time) +4 (-3 to +10) up to depth 5 as before, **+7 (+1 to +13) up to depth 8**, which is used now.

The same study for late move reductions (1.8 million moves, every reduction from 0 to 7 plies searched): a formula with all signs would miss 7% fewer good moves for the same work, or do the same with 2% less. Not worth it: those numbers are tuned well already.

**The same method fails for the moves themselves.** At 165,000 nodes every quiet move was searched (4.5 million). By far the best signs that a move raises alpha are the distance of the evaluation from alpha, its place in the order, its history - and that it doesn't lose material (odds x20). Used in matches, all lost badly:

| Rule from those numbers | What it promised | Elo |
|---|---|---|
| quiet moves that lose material tried last | first good move at place 2.9 instead of 3.5, 4% fewer nodes per depth | **-27 (-32 to -21)** |
| one score of all signs decides which quiet moves are left out, to depth 8 | 8 to 13% fewer nodes with as many good moves missed | **-36 (-42 to -31)** |

The numbers count how often a good move is missed, not what it would have been worth. Sacrifices are rarely good, but then they decide the game, and nothing else replaces them. A cut by the evaluation (above) has no such moves. So: measure first, but trust only matches.

Also without success: quiet moves ordered by the network's evaluation of the position after them, from depth 6 on (-6, -11 to -1, at equal time); margins that grow with the evaluation itself (-1, -7 to +5). More quiet moves tried with many pieces on the board against more with few: +7 (+2 to +13), to be tuned (`LmpPieces`).

What else tells how uncertain the evaluation is? With the pieces taken into account not much is left: weak squares at the own king make it 11 to 20% worse, a piece attacked by a cheaper one 24%, a loose piece 14%.

**Endgames the network doesn't know** (`Searcher::endgame`): with bishop and knight against a bare king strong mode mated in 6 of 12 games within 50 moves (20,000 nodes per move, against itself), with two bishops in 8 of 12. Now the evaluation shows the way to the right corner: 24 of 24 and 12 of 12, also with 5,000 nodes. A rook pawn whose last square the bishop doesn't attack is a draw now when the king stands in front of it. In 76,000 training games such endings decided about 0.2%, so this isn't about Elo.

**Judging moves instead of playing games** (`selfplay judge`): several sets of numbers choose a move in the same positions, and a search ten times as long tells what the moves are worth. In 25,000 positions half the nodes cost 0.0053 of the chance to win per move, 1.5 times the nodes gained 0.0023. But six sets moved at random (-108 Elo on average in games) lost only 0.0022, the first tuned set (about -35 Elo) 0.0032. So it doesn't measure playing strength well enough for tuning, and per second it is no more precise than games. Even identical numbers choose another move in 34% of the positions (3000 nodes, another key in the hash table).

### A bug on CPUs without a fast PEXT (found and corrected on 29 December)

Three of the four CPU levels (x86-64, v2, v3) searched other nodes than v3+pext: 1,697,280 instead of 1,284,548 (`bench 13 all`). Without PEXT the attacks of bishops, rooks and queens contained **the square of the piece itself**. For moves that makes no difference, so the exact search was right, but strong mode asks which pieces are attacked and not defended: there such a piece seemed to defend itself, and the network got the wrong rows of output weights. This would have hit AMD processors before Zen 3. It was there since attack maps came into strong mode (20ff68f, 28 December) and nothing of it was ever released. The self-check couldn't see it, it runs on the PEXT level only.

All four levels search the same nodes again, in both modes. **To be repeated for every release:** `--arch=x86-64`, `x86-64-v2`, `x86-64-v3`, `x86-64-v3+pext` with the same `bench`.

### clang makes a faster engine than g++

Same source, same nodes: strong mode takes 11% less time with clang 18 than with g++ 13, the exact mode 7% less. The usual options (inlining, link-time optimization, tuning for one CPU, no hardening) change nothing. All four CPU levels build with clang now and search the same nodes. To be compared on Windows (MSYS2 has a clang package). A profile-guided build brings nothing with either compiler (clang tried on 28 December with a profile runtime of its own: 1.96 against 1.93 s).

So the large network understands more and costs speed: 2.6 against 2.95 million nodes per second. AVX-512 (+1%) and weights of one byte (no gain) don't help, the time goes into reading memory.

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

### What the training runs of 27 December showed

Check errors on games that were held back (the first column of numbers) and on the **yardstick**: 120,000 positions of held-back games searched with 50,000 nodes each (`selfplay deepen`). 0.0015 on the yardstick was worth about 29 Elo at equal nodes.

| Network | Held-back games | Yardstick |
|---|---|---|
| Small network, limit 300 | 0.00907 | 0.01291 |
| Large, imitation of it only (`d2`: 66 million positions, 3 epochs, rate 0.002) | 0.00900 | 0.01284 |
| ... then 19 million positions, 5 epochs at rate 0.0005 | 0.00847 | |
| ... **2.5 epochs at rate 0.00025 (`i1`)** | **0.00830** | **0.01142** |
| ... the same with half the positions | 0.00833 | |
| ... with a quarter of the positions | 0.00839 | |

- **Small steps, few epochs.** Rate 0.001 gave 0.00858, 0.0005 gave 0.00847, 0.00025 and 0.0001 about 0.0083.
- **Positions labelled by very short searches don't help.** 60 nodes (depth 2) are misleading: 0.0104. 250 nodes (depth 5) looked good at the high rate and were useless at the better one.
- Imitation mixed into the games: 0.0084, worse.
- **Features that know whether their piece is attacked and defended** (4 states): 0.01106 on the yardstick instead of 0.01142 with the same positions, and the training error falls much further, so more positions should widen the gap. They change 4.5 rows per move and side instead of 2.1 and need the attack maps of both sides. Attacked by a pawn only: 2.2 rows.
- **More layers** (products of pairs of neurons, 16, 32, 1; 8 sets): 0.01130 instead of 0.01142.
- Weights limited to one byte: 0.01156.

**Deep scores beat many scores.** The same machine time (1.2 hours) gives 12 million usable positions with 1000 nodes per move or 3.5 million with 4000:

| Games | Yardstick |
|---|---|
| 12 million, 1000 nodes | 0.01148 |
| 3.5 million, 4000 nodes | 0.01138 |
| 19 million of the first and 3.5 million of the second kind | 0.01124 |
| ... the second kind counted three times (`i2`) | **0.01118** |

What decides now is the number of positions. The two larger networks are worth trying again with ten times as many.

**But not deeper than 4000.** 2.2 million positions from tuning games with 70,000 nodes per move taught less than 1.7 million with 4000 (0.00955 against 0.00941 on the yardstick's game positions; part of that is that tuning games end earlier). From there on only the number of positions counts. The generator now spends a quarter of the nodes on positions the trainer can't use.

**How much the score counts against the result of the game** (`lambda`), 4000 games each at 8000 nodes per move against `i2`, which has 0.85:

| Weight of the score | Elo |
|---|---|
| 0.50 | -32 (-40 to -25) |
| 0.70 | -7 (-15 to 0) |
| 1.00 | -10 (-18 to -3) |
| 0.85, errors to the power of 2.5 instead of 2 | +1 (-6 to +9) |

So 0.85 stays. The yardstick alone would not have shown it: with 1.00 a network predicts the deep scores as well as with 0.85.

**Rounding**: the output weights counted in 64ths until 28 December. In 512ths the same network has an error of 0.011177 instead of 0.011230 on the yardstick, for nothing. The feature weights (255ths) are fine enough.

**Averaged scores** (`train follow=0.6`): the score of a game position is averaged with those of the moves after it, each counting 0.6 times as much as the one before. Such labels are 14% closer (mean squared error of the chances to win) to searches with 50,000 nodes than the scores of 1000 nodes alone. The best weights by regression: 0.5 for the own score, more for the positions with the same side to move than for the others, 0.02 for the result. The yardstick doesn't change (0.01116), the matches do: **+8 Elo (+1 to +15)**, 4000 games at 8000 nodes.

**Two networks know more than one**: three quarters `i2` and one quarter the small network of the exact mode (ce2da65, trained on 119 million other positions) have an error of 0.01107, `i2` alone 0.01123, the small one 0.01225. `train blend=0.25 teacher=...` imitates such a mixture.

What train.cpp leaves out: positions in check, positions whose move is a capture or promotion, and branches whose best answer is one (bit 15 of the move in the file).

With g++ 13 a profile-guided build makes strong mode about 4% slower, not faster. To be compared again with the compiler of the release.

### Who attacks whom

The network adds up numbers for pieces on squares. It can't see that a knight on e5 is attacked by a pawn on d4: that is a relation between two pieces. A regression of its errors on 64 such relations showed what is missing (yardstick, `i3`: 0.011121 with a constant, 0.010877 with all of them): pieces attacked by cheaper ones, pieces that are attacked and not defended, and safe checks; mobility and pins tell it hardly anything new.

Adding these to the evaluation as numbers would help a little. Much more helps to let the **output weights depend on them**: the position decides which rows of weights are added up (`Board::outputRows`), three of them, with four classes per side for each property.

| Output weights by | Yardstick |
|---|---|
| number of pieces only (`i3`) | 0.01116 |
| ... and attacked by cheaper ones, yes or no for each side | 0.01102 |
| ... and safe checks | 0.01085 |
| ... and undefended pieces (64 states in one set) | 0.01078 |
| three groups added up instead: attacked pieces, undefended pieces, safe checks | 0.01074 |
| ... with weak squares around the king and passed pawns | 0.01067 |
| **pieces + passed pawns; attacked + undefended; checks + weak squares at the king (`j1`)** | **0.01063** |
| ... with the first 2.7 million positions of the new games, three times (`j2`) | 0.01054 |

For the search the attacks are for free: they are taken over from the evaluation.

**The errors on positions of games decide, not those on side branches.** A fourth group for double attacks of the next move (a knight on king and rook, a check that also attacks an undefended piece) brought the yardstick down to 0.01041, but almost only on the branches (0.01340 to 0.01273; games 0.00997 to 0.00993). In matches: 0 Elo (-5 to +6), 8595 games. A search sees such things by itself. On game positions `i3` has 0.01043, `j1` 0.01007, `j2` 0.00997; 0.001 there was worth about 95 Elo.

**Which positions to train on**, with this design (about 8,000 games each at 3000 nodes, against the same network trained the usual way):

| Change | Elo | Error on games | on branches |
|---|---|---|---|
| no side branches at all | **-18 (-24 to -12)** | 0.01004 instead of 0.00996 | 0.01490 instead of 0.01340 |
| side branches twice | +3 (-3 to +8) | 0.01005 | 0.01287 |
| without what follows a refuted branch | 0 (-6 to +6) | 0.00996 | 0.01344 |
| also positions whose best move is a capture | **-39 (-44 to -33)** | 0.01038 | 0.01303 |
| averaging further ahead (`follow=0.8`) | +1 (-5 to +7) | | |
| result of the game counts 5% instead of 15% | +3 (-3 to +8) | | |
| errors to the power of 1.5 instead of 2 | -16 (-24 to -8) | | |

All matches of today together: 0.001 less error on game positions is worth about 85 Elo, on branches about 5. The regression on 90 relations between pieces finds nothing more in game positions after `j2`: what is left are tactics, and what more games can teach.

### The average of several networks

Networks that start from the same numbers (`d2`) and learn a little from different data can simply be averaged, number by number (`train convert=a.flt,b.flt out=...`). What each of them learned by chance averages out, and the engine gets no slower. Errors on the yardstick's game positions, all games until 14:53 on 28 December (27 million positions):

| Network | Error |
|---|---|
| `j2` (before) | 0.009971 |
| all new games counted three times (`c1`) | 0.009887 |
| ... with another order of the same games (`c2`, `c3`), and the average of these three | 0.009884, 0.009879, 0.009877 |
| every game once (`w1`) | 0.009843 |
| three times, but half the rate (`w3`) or half as long (`w4`) | 0.009844, 0.009845 |
| twice the rate | 0.01005 |
| without the 12 million positions of the first engine | 0.01004 |
| half of the games, chosen at random (4 networks), and their average | 0.00995 to 0.00998, 0.009871 |
| **the average of `w1` and `c1` (`m1`)** | **0.009795** |

Another order alone changes nothing: the networks have to differ in the games they learned from, or in how often they saw them. In the match 0.00018 less error were worth 24 Elo, more than expected.

**A second yardstick.** The first one consists of games of the first engine (`base.gam`), judged by the network of 27 December. So it favors networks that think like that one. The second (`selfplay deepen v1.gam`): 1161 held-back games of 28 December, judged by `m1` with 50,000 nodes per position. It predicts matches better:

| Match | Elo | First yardstick | Second yardstick |
|---|---|---|---|
| `j2` to `m1` | +24 (+18 to +31) | -0.00018 | -0.00049 |
| `m1` to `m2` | +2 (-4 to +8) | -0.00009 | -0.00007 |

So 0.001 on the second one is worth about 50 Elo. It also ranks the training recipes differently: with the games of the first engine `w1` has 0.01230, without them 0.01207, with the new games three times 0.01203. **The old games hold the network back.**

**What counts is telling neighbours apart.** A network that learned from the new games alone (`k1`) predicts the results of 3.8 million unseen positions better than `m2` (squared error 0.07786 against 0.07849), and lost by **-16 Elo (-21 to -10)**. A search compares positions that differ by a move or two. So another yardstick: 10,000 positions of held-back games, the positions after the five moves that look best and one more, 20,000 nodes each, and the error of the *differences* between them. It explains ten matches better than any other single number (67 Elo per 0.001), among them that one.

Training games now judge five alternatives at 30% of the positions (`CHESSICAL_SIBLINGS=5`). Ten minutes of such games taught more than 25 minutes of the usual ones: error among neighbours 7.065 instead of 7.104, on the first yardstick 9.83 and 9.81, on positions of the search 12.20 and 12.37 (each averaged with the start). `train together=0.5`: half of what the network misjudges in all neighbours alike is taken out of their scores, which helps a little more. `m4` = `m2` and two networks trained on from it with these games, averaged: better on every yardstick.

`m5` = `m4` and three networks trained on from it (10.8 million positions of the new kind alone; with all newer games; with all games), averaged:

| Network | Neighbours | First yardstick | New games | Positions of the search |
|---|---|---|---|---|
| `m2` | 7.024 | 9.708 | 12.025 | 12.360 |
| `m4` | 7.018 | 9.676 | 11.715 | 12.104 |
| `m5` | **6.964** | 9.670 | 11.422 | 11.823 |

The index 56 x neighbours + 21 x new games promised +16 for `m5` against `m2`, the match said +21 (+15 to +27).

Without a network's opinion the spread among neighbours is 10.96, so the networks explain only a third of it. The scores themselves: 900 nodes are off by 2.33, 1800 by 1.70, 5000 by 1.06 (against 20,000). That is little beside the network's 7, so from 01:48 on 29 December the alternatives are searched with 900 nodes, at 45% of the positions. The same machine time teaches as much either way (a network from each, trained on from `m4`: neighbours 6.957 and 6.980, index +8.4 and +8.5).

**Weigh what counts** (`train apart=4 even=1`, 29 December). After four hours of games with alternatives (156,000 games, 44 million usable alternatives and positions of them), all networks trained on from `m5`, one by one (difference of the index to `m5` in the last column):

| Trained with | Neighbours | First yardstick | New games | Search | Index |
|---|---|---|---|---|---|
| `m5` | 6.964 | 9.670 | 11.422 | 11.823 | 0 |
| 4 king areas, rate 0.00025, 2.5 epochs | 6.822 | 9.894 | 11.051 | 11.362 | +16 |
| ... rate 0.0005, 4 epochs | 6.821 | 9.992 | 11.014 | 11.313 | +17 |
| ... rate 0.001, 6 epochs | 6.876 | 10.214 | 11.232 | 11.374 | +9 |
| ... without `together` | 6.882 | 10.269 | 11.166 | 11.202 | +10 |
| **8 king areas** | 6.758 | 9.965 | 11.016 | 11.211 | +20 |
| ... **positions count by the number of pieces** (`even=1`) | 6.706 | 9.945 | 10.971 | 11.163 | +24 |
| ... **differences between neighbours count four times** (`apart=4`) | 6.559 | 10.263 | 11.317 | 11.085 | +25 |
| ... both, all games since the first engine (100 million positions) | **6.479** | **9.719** | 11.126 | 10.985 | **+33** |
| ... differences ten times, only the new games | 6.404 | 10.489 | 11.672 | 11.264 | +26 |

`apart`: the error of a group of neighbours has two parts, what all of them have in common and the differences. Both counted the same so far, but the search lives on the differences. The trainer now keeps the positions after different moves of the same one together and gives each part its own weight.

**The matches didn't confirm it.** 3000 nodes per move, each against the same network without the change:

| Change | Games | Elo | Neighbours | First yardstick | New games |
|---|---|---|---|---|---|
| differences ten times, new games only | 11,529 | **-25 (-30 to -20)** | 6.404 instead of 6.706 | 10.489 / 9.945 | 11.672 / 10.971 |
| differences four times, all games | 8,271 | +1 (-5 to +6) | 6.479 instead of 6.733 | 9.719 / 9.653 | 11.126 / 11.049 |
| ... and moves answered by a capture count, with the first quiet position after it (`resolve=1`) | 8,142 | +4 (-2 to +10) | 6.478 | 9.757 | 11.212 |

So telling neighbours apart isn't everything: errors that all neighbours share cost as much. What did help: the new games, 8 king areas, `even=1`, and averaging. New index from 12 matches: 36 x neighbours + 24 x first yardstick + 31 x new games. With it all averages of today's networks are within 2 Elo of each other: with these games nothing more can be had, the next step needs more of them.

Also tried with the 100 million positions, without success: 768 neurons (from `m6`, the new ones starting with random numbers: neighbours 6.603, first yardstick 9.772, new games 11.174, against 6.572, 9.727, 11.139 for 512 trained the same way); a network from random numbers, 10 epochs (0.01089 on the positions to check, 0.0101 to 0.0104 for the others); training on once more from the average (the average with it is as good as before).

**What limits the network now is learning by heart.** Errors on the training games of 29 December, on those it learned from and on the one in 64 held back (all judged alike):

| Network | Games, learned | held back | Alternatives, learned | held back |
|---|---|---|---|---|
| `m5`, never saw them | 7.01 | 7.05 | 13.09 | 13.07 |
| `x1`, 3 epochs | 5.68 | 6.86 (+21%) | 10.15 | 11.46 (+13%) |
| `n08`, 4 epochs more, from `m6` | 5.33 | 7.01 (+32%) | 9.14 | 11.23 (+23%) |
| from random numbers, 10 epochs (`n09`) | 5.54 | 7.97 (+44%) | 8.52 | 11.97 (+41%) |
| `m6`, the average of five | 5.61 | 6.70 (+19%) | 10.37 | 11.55 (+11%) |

So more neurons can't help now, more games or independent opinions can.

**Independent families know more together** (average of their evaluations; `n10` and `n11` started as imitations of `m1` from random numbers and then learned from all games):

| Networks | First yardstick | New games | Search |
|---|---|---|---|
| `m6` alone | 9.573 | 10.921 | 11.067 |
| `m6`, `n10` | 9.407 | 10.781 | 10.697 |
| `m6`, `n10`, `n11` | 9.341 | 10.733 | 10.539 |
| **`m6`, `n10`, `n11`, `n09`** | **9.274** | **10.676** | **10.425** |
| six, among them two relatives of `m6` | 9.317 | 10.715 | 10.478 |

Even `n09`, by far the worst alone (10.588), makes the others better. One network that learned from these four on 145 million positions nobody had searched (`teacher=2 ensemble=...`, 3 epochs, 13 minutes, starting from `m6`) has 6.396 among neighbours instead of 6.623, 9.475, 10.912 and 10.773. It still differs from its teachers by 0.00035, and that number was still falling at the end: here training for longer helps, since nothing can be learned by heart.

**Lessons from real searches** (`tree=200 teacher=16 every=8`): the positions are not those after random moves but ones that a search with 200 nodes has judged itself, exactly what the network is asked in a game. A little better than random moves: neighbours 6.345 instead of 6.396, search 10.740 instead of 10.773, the rest the same. The scores of the games on top of the lesson (`games=1`) bring nothing (6.393, 9.540, 10.966): the teachers know them already.

**The exact mode's evaluation is a good fifth teacher** (`small=0.2 smallscale=0.95`): its network (88cdcfd) learned from 175 million other positions. Alone it is as good among neighbours as the best single networks here (6.74, 6.61 at 87% of its size), and far worse on new games (14.3). In the mixture it helps:

| Teachers | Neighbours | First yardstick | New games | Index to `m7` |
|---|---|---|---|---|
| four families | 6.136 | 9.274 | 10.676 | +19 |
| ... with 20% of the exact mode's evaluation | 5.98 | 8.95 | 10.74 | +30 |
| what one pupil takes over (`L1`: 82 million positions, 3 epochs, 7.5 minutes) | 6.260 | 9.277 | 11.113 | +1 |
| ... averaged with `m7` (`n24`) | 6.273 | 9.296 | 10.973 | +5 |

(The best weights by the index: 0.26, 0.19, 0.16 and 0.18 for the four, 0.19 for the exact mode.) So far most of what the teachers know gets lost. How far the pupil stays from them on positions held back:

| Pupil | Distance |
|---|---|
| 8 king areas, 512 neurons, rate 0.0007 | 0.000286 |
| rate 0.0015 | 0.000309 |
| rate 0.001, batches of 32768: 10% faster | 0.000286 |
| **16 king areas** | 0.000286, twice the time |
| **640 neurons** | 0.000280 |

So neither more areas nor more neurons are what is missing.

Ten positions out of the same search tree, compared with each other (`-DCHESSICAL_SAMPLES=10`, `CHESSICAL_TREE=100`), make no better yardstick.

**Openings.** All games here start with 7 to 10 random moves, real ones don't. Does the network know ordinary openings less well? 558 games from sensible openings (`CHESSICAL_SANE=100`) against 699 from random ones, share of the spread among neighbours that `m5` explains:

| Pieces | 31-32 | 27-30 | 21-26 | 13-20 | 2-12 |
|---|---|---|---|---|---|
| sensible openings | 59% | 58% | 51% | 36% | 23% |
| random openings | 58% | 56% | 44% | 34% | 23% |

No difference. But in endgames the network tells moves apart badly.

**Which yardstick is right?** A third kind (`selfplay expand` with `CHESSICAL_TREE=100`): 50,000 positions that the search itself has judged, from held-back games, then searched with 40,000 nodes. Nine matches between networks against all yardsticks:

- The best single one is the **first**, the games of the first engine: 94 Elo per 0.001 (positions of games). Together with the positions of the search: 68 and 13 Elo per 0.001 fit all nine matches.
- The newer games alone mislead: a network that was better there by 0.00026 (`m3`: no old games, average with `m2`) lost by 4 Elo (-11 to +2). Their scores come from networks of the same family, and so they reward the same mistakes.

**Networks that imitate networks.** A network that starts from random numbers and only imitates `m1` on cheap positions (73 million, 3 epochs, 6 minutes) is as good as `m1` (first yardstick 0.009779 against 0.009795, second 0.01217 against 0.01209), but makes other mistakes. Two such families together, as an average of their outputs, have 0.00966 and 0.0119. One network that imitates three of them, starting from the best average (`m2`), gets close: 0.009708 and 0.01203.

768 neurons (0.009807 and 0.01207) and 8 king areas (0.009807 and 0.01228 with the recipe of `w1`) are no clear gain with 27 million positions.

**Better labels:** compared with the scores of 50,000 nodes, the score of 1000 nodes is off by 0.00455 (squared, in chances to win), averaged with the scores after it (`follow=0.6`) by 0.00398, and with 20% of the network's own opinion by 0.00378. A regression with everything that is known (four scores before, ten after, the result, the network there) gets to 0.00355. Training with 30% of the network's opinion (`mix=0.3`) changes nothing yet (0.009837).

Tried on top of it and not used: which kind of piece hangs (0.01062), pins and pieces attacked twice (0.01060), mobility (0.01060), the number of attackers and the pawns at the king (0.01064), the number of pieces in every group (0.01066), and rows of neurons for the attacked pieces and weak squares themselves (0.01055, but about 8% more time).

## Who does what

- The user's PC (RTX 3050) was to train the large network and push the branch `pc-results`. That session lost its connection at 13:05 UTC on 27 December, nothing has arrived so far.
- This cloud session makes training games with strong mode and trains the large network on them, and it does the search.

## Running

- Since 05:49 UTC on 28 December: training games with the second set of numbers, 2500 nodes per move (4000 on average, since the iteration that reaches them is finished), 35% side branches; since 10:41 with `j2`.
- Since 12:48 half of the machine tunes 182 numbers with `j2` (`selfplay tune`, 3000 to 25,000 nodes per move, by nodes and time), the other half plays training games (1800 nodes).
- About twice a day a new network from all games so far, also with 768 neurons. When it is clearly better, games and tuning go on with it.
- `build.ps1` now runs strong mode, too, while it collects the profile. Without that, a profile-guided build made strong mode slower. Not yet tried on Windows.

## Ideas, in the order they will be tried

1. A larger network for strong mode: 512 neurons, squared activation, king areas, output weights by piece count, without the limit of 150 centipawns.
2. Training games played by strong mode (`tools/selfplay.cpp`): much deeper scores for the same time.
3. The tuned numbers, then a second round with the new network.
4. Time management: more time when the score falls or the best move changes, less when one move takes nearly all nodes.
5. Detecting that the opponent can force a repetition one move ahead.
6. Scaling the evaluation by the material left.
7. Checks in the first ply of the quiescence search.
8. Threads that search different depths, and a vote for the best move.
9. (AVX-512: tried, +1%.)
10. Endgame knowledge: bishops of opposite colors, bishop and knight against king.
11. A rating against engines around 3000.
