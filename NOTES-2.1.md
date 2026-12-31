# Work notes for version 2.1

State of the branch, results so far and the next step. Everything here was measured on a cloud machine (4 cores of an Intel Xeon, 2.3 GHz, no graphics card). Elo ranges are 95%.

## State

- **+189 Elo (+164 to +216) against 2.0 with clocks** (28 December, evening): 600 games at 3 s + 30 ms, balanced random openings with both colors, 1 thread, both engines built with profile-guided optimization, nothing else running. No game was lost on time. The same match gave +163 (+137 to +190) with the network of that morning and +118 (+94 to +144) the day before. (The 2.0 it played against has the AVX2 switch below, otherwise it would have been 11% slower with this compiler.)
- The network now has **512 neurons**. With enough training it beats the best one with 256 neurons with clocks, too: +26 Elo (+8 to +44), 1000 games at 3 s + 30 ms. The source file grows to 2 MB.
- Games between two versions of the same engine usually show more than games against other engines. The rating against others is for the user's PC.
- 29 December: a network from 175 million positions, **+16 Elo (+2 to +30)** at equal depth against the one measured above (1800 games).
- 31 December: **attack terms** and a network from 193 million positions, together **+49 Elo (+35 to +63)** at equal depth against the version of 29 December (1800 games). The match with clocks is still to come.
- The search is unchanged and exact: `verify 5 3 0` with 1 thread has 0 mismatches, the self-checking build finds no difference in 6.1 million comparisons (now on all four CPU levels), and all four levels search the same nodes (1 thread, 64 MB hash: `bench 7 all` = 29,894,537, `bench 8` = 22,561,646).
- The machine was suspended from the evening of 29 December to midday of 31 December. On 31 December, 13:00 UTC, all jobs there were stopped, because the user's PC takes over. No network is better than the one in the source.

**Not done yet:** the match with clocks of this version against 2.0 (the +189 above belong to the network of 28 December), `verify 8 3 0` and `verify 9 3 0 0 14` with 1 and with several threads, the long final training, and everything on Windows.

## Changes in the engine

- **Squared activation** in the network: the neurons are clipped to 0..255 and squared. Output weights fit into 8 bits, and a network whose sums could leave 32 bits is refused.
- **Explicit AVX2 switch** (`CHESSICAL_AVX2`): g++ 12 and 13 do not define `__AVX2__` after a target pragma in C++, so builds with them silently used the slower 128-bit code. With g++ 13 this makes the engine 11% faster. Builds with a newer g++ were probably not affected.
- **Four king areas** (own king on a1/b1, on c1/d1, on its second rank, further up; always mirrored to the files a-d) with rows of their own, and **eight sets of output weights** by the number of pieces. The text of the network holds the later areas as differences, so the source grows (to 2 MB with 512 neurons).
- **Limit of the network 300 instead of 150 centipawns**: +36 Elo (+17 to +55) at equal depth. The tables alone rule out fewer moves, so the engine needs about 11% more time to the same depth (about 14 Elo). A limit of 200 costs 4% time and is 23 Elo weaker than 300, a limit of 450 is no better and costs another 12%. The README still says 150.
- **Attack terms**: a second, tiny network with 24 neurons. The large network knows where the pieces are, but not what stands between them. The small one is told which pieces are attacked, by what and how they are defended, how many squares each piece can go to, from where a check, an attack on the queen or a pawn attack would be possible, and how free the way of a passed pawn is. It takes at most 60 or adds at most 300 centipawns, so three evaluations of four are decided without it. The search needs about the same time to the same depth as before, because it visits fewer positions. `Ref::attackPart` finds the same facts in another way, square by square, for `verify` and the self-check.
- **Time control**: more time after an iteration that changed the best move, less when the last four iterations agree. The time is planned for 50 moves at the start, and for fewer as the game goes on. **+24 Elo (+13 to +35)** in 2400 games at 1 s + 10 ms, no game lost on time.
- **Pawn moves at the leaves** are compared with alpha all at once: 2% faster.
- **No evaluation twice**: when the preview of a move shows that it could matter, the position after it gets the evaluation that is known by then: 1 to 2% faster. Moves of the king into another area share their preview: up to 2% faster with large networks.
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

Later findings:

- **Thinking time per move of the training games**, for the same machine time: 1800 and 3600 nodes are best and equal, 900 and 7200 are each about 22 Elo worse. For the same number of positions 3600 nodes are clearly better than 1800, so the long run uses 3600.
- The search of the generator was tuned with 90,000 pairs of games (simultaneous perturbation): +88 Elo at equal nodes.
- **Size**: with 45 million positions, networks of 192 to 512 neurons come out about equal with clocks. 512 is about 16 Elo better at equal depth and costs about 12% more time. To be repeated with more data.
- **King areas** (4) need a lower learning rate for their own part (15%), otherwise they get worse. They cost 2.4% speed, eight sets of output weights 0.9%. With 119 million positions both together gained about 20 Elo, with 45 million nothing.
- **Quality before quantity**: 59 million positions from longer searches and better networks give a clearly better network than those plus 60 million older ones (about 14 Elo by the errors). The old ones are still good for a first training step.
- **Size again**, with 119 million positions and king areas: 512 neurons are +56 Elo (+37 to +75) at equal depth, but with clocks 512 and 384 are equal to 256 (+0 and +9, both about 20 either way). Inside the generator 512 is best.
- Imitating 2.0 only helps as a first step. Mixing its evaluations into the later training makes the network worse.

- **28 December, fifth round**: the generator with a 512-neuron network; trained on its 42 million positions and 34 million from the generation before. +45 Elo (+27 to +64) at equal depth for 256 neurons, +22 (+2 to +42) for 512. With clocks 512 and 256 neurons are still equal (+5, -13 to +22, at 2 s + 20 ms); the network in the source has 256.
- The search of the generator also got singular extensions and a history of move pairs: +40 Elo (+30 to +49) at equal nodes, about +15 in equal time.

- **28 December, evening**: every four hours a new 512-neuron network for the generator, trained from the last 110 million positions and only used if a match doesn't show it to be weaker. Longer training pays off for 512 neurons (+19, +1 to +38, from the same data), but no longer for 256.
- Tried without gain: other weights for the results (0.75, 0.93) or for the side positions, eight king areas (+14 at equal depth, but 8% slower), the average of several networks.

- **29 December**: training only on the last 110 million positions had stalled: four rounds brought +13 (-1 to +27) together. With all 175 million good positions the network is +16 Elo (+3 to +30) better at once. So the amount of data limits now, and the generator plays with 3600 nodes per move again to deliver more of it.
- Tried without gain: limits of 250 and 200 for 512 neurons (-11 and -29 at equal depth, 7% and 13% faster), eight king areas for 512 neurons (+7, -7 to +20, about 2% slower).

- **29 December, evening: what does the network not see?** Simple terms on top of the finished network showed it: which pieces are attacked and defended lowers the error on positions from the search tree by 3%, together with mobility, checks and passed pawns by 5%. Squares around the kings, pins, pawn structure and king distances add nothing. As plain sums the terms are worth +21 Elo (+8 to +35) at equal depth, with 24 neurons and longer training about 30.
- Inside the selective search of the generator the terms are worth more: +48 Elo (+31 to +65) at equal nodes, and the network of 31 December another +43 (+27 to +59). So the games since then are better training material.
- How far the terms may go down hardly matters (40 to 200 centipawns), but up it does: 300 is clearly better than 100. They mostly find what the side to move can win.
- The network knows its training games partly by heart: its error on games it has seen is about 10% smaller than on others. More games help, more passes over the same ones hardly.

- **31 December: a better yardstick.** 6000 groups of positions that are one move apart (after the five moves that look best and one random one, 20,000 nodes each). Only the differences within a group count: the squared error minus the group's mean error, in chances to win (score / 163 for the target, score / 200 for the network). 0.001 is worth about 150 Elo, which explains six earlier matches. The network in the source has 0.00700, the one of 29 December 0.00736, the best with 256 neurons 0.00769, no opinion at all 0.00990.
- Rounding to whole numbers costs nothing on it (0.00700 both ways). So training can go on from the numbers in the source.
- Side positions with three times the weight: better on this yardstick, worse on positions of games, and +0 (-13 to +13) in 2000 games. So all weights stay 1.
- Which facts the attack terms need: attacked pieces, mobility, checks and passed pawns do nearly everything; the queen, pawn pushes and pieces in danger add a little; king zones, pins, pawn structure, king distances and escape squares nothing.
- **New recipe for the training games, not trained on yet:** at 35% of the positions the four best-looking moves and one random one are played, and each position after them gets a search of 900 nodes. Positions from the search tree get 1200 instead of 3600 nodes. That gives 800 to 950 positions per second and thread instead of 440. (The idea of the neighbours comes from the work on the strong mode, where it brought +21 Elo.)

How networks are compared without games (the older way): the errors on 160,000 positions searched with 50,000 nodes each. A change of 0.001 on game positions is worth about 50 Elo, and 0.001 on positions taken from the tree of the exact search about 32 Elo. This reproduces all matches so far.

## The recipe in short

- **Games**: self-play from random openings, 3600 nodes per move, selective search with the network's evaluation. Training uses positions that are not in check, whose best move is quiet and whose score is below 2500 centipawns; side positions below 1500.
- **Target**: chance to win, score / k with k fitted to the results of each file (about 163). In games it is averaged with what follows: 0.15 own score + 0.85 of the next target, the result at the end. Side positions use their own score alone.
- **Loss**: squared difference of the chances to win, 1 / (1 + exp(-evaluation / 200)). The limits (300 for the sum, 60 and 300 for the attack terms) are part of the training. At a limit only what leads back inside counts.
- **Optimizer**: Adam, batches of 16,384, learning rate 0.0012 falling to 2% of it along a cosine, 4 passes over all good games, always starting from the network before. The parts of the king areas learn with 15% of the rate, the attack terms with three times the rate. Output weights stay within 2.5.
- **Whole numbers**: rows of the pieces times 255, output weights times 200 * 2^14 / 255^2, the eight direct numbers of an attack term in 1/16 centipawn.
- 193 million positions so far, 7 GB. They and the tools exist only on the cloud machine: this branch is limited to the engine source, the build script and notes.

## Tried and not used

- Trying the capture that refuted the last position first, before all captures are generated: 9 to 13% slower, and only captures of more valuable pieces: no difference. The move order at the leaves is already good: 1.1 moves searched per cutoff.
- A table of evaluations already computed at the leaves: only 15 to 20% would be found again, about what looking them up costs.

- Iterations in steps of two plies: 9 to 16% faster to depths 7 and 8, 6% slower to depth 9.
- Killer moves before captures at the leaves when the side is ahead: 40 to 200% slower.
- Captures of defended pieces by more valuable ones behind the killer moves at the leaves: 0.4% faster at best. With a full exchange evaluation 5% slower.
- A network in two parts, a small one with a wide limit and a large one with a narrow limit, so that the first decides most moves: 7 to 13 Elo weaker by its errors, about as much as it could save in time.
- Using exact results of earlier moves of the game again. That is exact for positions from which no line leads back to a position of the game (a pawn has moved or a piece was captured since the root), and all 205 test scores were equal. But the first iterations cost so little that nothing was gained: 1.3% fewer nodes, no measurable time.
- Special rules for drawn endgames: only about 2% of the training games end drawn although the engine sees a clear advantage, and most of those are hard but won.

## Next steps

1. About 100 million positions with the new recipe, played with the network in the source.
2. A long training on all good positions, starting from the network in the source. Choose by the error on neighbours, confirm with a match at equal depth, then with clocks.
3. The final checks listed under "Not done yet", and the match with clocks against 2.0 (at least 600 games, nothing else running).

A small speed-up that is ready to be done: the attack terms take about 11% of the time and add up 23 rows per position. The rows that stand for "none" (checks, attacks on the queen, danger) can be moved into the constant part, which leaves about 14 rows with exactly the same result.
