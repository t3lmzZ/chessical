// Knowledge about attacks (with the real occupancy) as numbered features, seen by the side to move (rank 1 = its own first rank).
// Feature f of side s (0: the side to move, 1: the other) has the number s * PerSide + f
#pragma once
namespace att {
using namespace eng;
constexpr int Mask = 0, Danger = Mask + 5 * 3 * 64, Mob = Danger + 54, Check = Mob + 9 + 14 + 15 + 14 + 15, Passed = Check + 16, Push = Passed + 24, Queen = Push + 5, PerSide = Queen + 9, Count = 2 * PerSide;
constexpr int MobAt[7] = { 0, 0, 9, 23, 38, 52, 0 };      // knight 0..8, bishop 0..13, rook 0..14, queen along diagonals 0..13, queen along lines 0..14
constexpr int Most = 128; constexpr bool WithQueen = true;
constexpr u64 FileA = 0x0101010101010101ULL, FileH = FileA << 7;
static inline int features(const u64 (&by)[2][6], uint16_t* f, u8* c)
{
    int n = 0;
    auto put = [&](int i, int count = 1) { f[n] = (uint16_t)i; c[n] = (u8)count; n += count != 0; };
    u64 all[2] = {}; for (int s = 0; s < 2; s++) for (int t = 0; t < 6; t++) all[s] |= by[s][t];
    const u64 occ = all[0] | all[1];
    const u64 pl[2] = { (by[0][0] & ~FileA) << 7, (by[1][0] & ~FileA) >> 9 }, pr[2] = { (by[0][0] & ~FileH) << 9, (by[1][0] & ~FileH) >> 7 };
    u64 a[2][6] = {}, any[2]; const int king[2] = { LSB(by[0][5]), LSB(by[1][5]) };
    for (int s = 0; s < 2; s++)
    {
        a[s][0] = pl[s] | pr[s]; a[s][5] = KingTargets[king[s]];
        any[s] = a[s][0] | a[s][5];
    }
    for (int s = 0; s < 2; s++)
    {
        const u64 area = ~all[s] & ~a[s ^ 1][0]; const int o = s * PerSide;
        auto add = [&](int t, u64 x) { a[s][t] |= x; any[s] |= x; };
        for (int t = 1; t <= 4; t++) for (u64 x = by[s][t]; x; x &= x - 1)
        {
            const int sq = LSB(x);
            const u64 d = t == 1 ? KnightTargets[sq] : t == 2 || t == 4 ? GetBishopTargets(occ, sq) : 0, l = t >= 3 ? GetRookTargets(occ, sq) : 0;
            add(t, d | l);
            if (t != 3) put(o + Mob + MobAt[t] + std::popcount(d & area));
            if (t == 3) put(o + Mob + MobAt[3] + std::popcount(l & area)); else if (t == 4) put(o + Mob + MobAt[5] + std::popcount(l & area));
        }
    }
    for (int s = 0; s < 2; s++)
    {
        const int e = s ^ 1, o = s * PerSide;
        // the pieces of the other side that are attacked
        u64 danger = 0;
        for (u64 x = all[e] & ~by[e][5] & any[s]; x; x &= x - 1)
        {
            const u64 bit = x & -x; int v = 0; while (!(by[e][v] & bit)) v++;
            int mask = 0; for (int t = 0; t < 6; t++) if (a[s][t] & bit) mask |= 1 << t;
            const int k = !(any[e] & bit) ? 0 : (a[e][0] & bit) ? 2 : 1;
            put(o + Mask + (v * 3 + k) * 64 + mask);
            static const int less[5] = { 0, 1, 1, 7, 15 };       // attackers worth less than this kind
            if (k == 0 || (mask & less[v])) danger |= bit;
        }
        put(o + Danger + std::min(2, std::popcount(danger & by[e][0])) + 3 * std::min(2, std::popcount(danger & (by[e][1] | by[e][2]))) + 9 * std::min(2, std::popcount(danger & by[e][3])) + 27 * std::min(1, std::popcount(danger & by[e][4])));
        // squares from which it could give check without being taken
        const u64 kb = GetBishopTargets(occ, king[e]), kr = GetRookTargets(occ, king[e]), safe = ~all[s] & ~any[e];
        put(o + Check + std::min(3, std::popcount(KnightTargets[king[e]] & a[s][1] & safe))); put(o + Check + 4 + std::min(3, std::popcount(kb & a[s][2] & safe)));
        put(o + Check + 8 + std::min(3, std::popcount(kr & a[s][3] & safe))); put(o + Check + 12 + std::min(3, std::popcount((kb | kr) & a[s][4] & safe)));
        // passed pawns: rank, and whether the square in front is free and not attacked (3), attacked (2), attacked but defended (1) or occupied (0)
        for (u64 x = by[s][0]; x; x &= x - 1)
        {
            const int sq = LSB(x), file = sq & 7, rank = s ? 7 - (sq >> 3) : sq >> 3;
            const u64 files = (FileA << file) | (file ? FileA << (file - 1) : 0) | (file < 7 ? FileA << (file + 1) : 0), ahead = s ? (1ULL << (sq & 56)) - 1 : ~((2ULL << (sq | 7)) - 1);
            if (by[e][0] & files & ahead) continue;
            const u64 front = s ? 1ULL << (sq - 8) : 1ULL << (sq + 8);
            put(o + Passed + (rank - 1) * 4 + (occ & front ? 0 : any[e] & front ? (any[s] & front ? 1 : 2) : 3));
        }
        // pieces a pawn could attack with a safe push
        const u64 empty = ~occ, third = s ? 0xFF0000000000ULL : 0xFF0000ULL;
        u64 push = (s ? by[s][0] >> 8 : by[s][0] << 8) & empty; push |= (s ? (push & third) >> 8 : (push & third) << 8) & empty; push &= ~a[e][0] & (any[s] | ~any[e]);
        const u64 pa = (s ? ((push & ~FileA) >> 9) | ((push & ~FileH) >> 7) : ((push & ~FileA) << 7) | ((push & ~FileH) << 9)) & ~a[s][0];
        for (int v = 0; v < 5; v++) put(o + Push + v, std::popcount(pa & by[e][v]));
        // squares from which a smaller piece could attack the queen without being taken: a bishop or a rook has to be protected there
        // by another kind of piece (the queen attacks the square, too)
        if (by[e][4] && !(by[e][4] & (by[e][4] - 1)))
        {
            const int q = LSB(by[e][4]); const u64 ok = ~all[s] & ~(a[e][0] | a[e][1] | a[e][2] | a[e][3] | a[e][5]), basic = a[s][0] | a[s][1] | a[s][4] | a[s][5];
            put(o + Queen + std::min(2, std::popcount(KnightTargets[q] & a[s][1] & ok)));
            put(o + Queen + 3 + std::min(2, std::popcount(GetBishopTargets(occ, q) & a[s][2] & ok & (basic | a[s][3])))); put(o + Queen + 6 + std::min(2, std::popcount(GetRookTargets(occ, q) & a[s][3] & ok & (basic | a[s][2]))));
        }
    }
    return n;
}
}
