// Training games: Chessical against itself, one process = one thread.
//   gen out=<file> seconds=<computing time> seed=<n> [net=work/nets/net.net] [nodes=3600]
//       leaf= leaves= leafnodes=   positions from the tree of the exact search: how often, how many each time, their search
//       sib= sibbest= sibrandom= sibnodes=   neighbours: the positions after the best-looking moves and some random ones
//       pa=name=value,...          changes numbers of the selective search (see Fast::par)
//   gen groups=<n> sibbest=5 sibnodes=20000 out=<file.rec>    a check set of neighbours instead of games
//   gen book=<n>                   random balanced openings, printed as FEN
//   gen uci=1                      a small UCI program around the selective search ("go nodes <n>"), for matches
//   gen spsa=<pairs> fens=<file>   tunes the numbers of the selective search
//   gen tune=<pairs> pb=...        two settings against each other at equal nodes
//   gen duel=<pairs> depth=4       the exact search against the selective one, same evaluation
#include "engine_inc.h"
#include <map>
using namespace eng;
using u16 = uint16_t;
const char CHESSICAL_NETWORK[] = "";
using Clock = std::chrono::steady_clock;

static u64 rngState = 1;
static u64 rnd() { return splitmix64(rngState); }
static double rnd01() { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

static double cpuTime() { timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }     // a block is as long as its computing time: pauses don't count

static bool tooLittle(const Board& b)
{
    if (b.Pawns | b.Rooks | b.Queens) return false;
    return std::popcount(b.Knights | b.Bishops) <= 1;
}

// Does the exchange that m starts win at least 'least'? The same rules as Searcher::see (both sides take with their least valuable
// piece and may stop), but it ends as soon as the answer is known. 'balance': what the mover has won so far, minus 'least'
static bool wins(const Board& b, const Move& m, int least)
{
    static const int V[8] = { 0, 100, 320, 330, 500, 900, 20000, 0 };
    if (m.flags >= 32) return least <= 0;
    int onSquare = V[(m.flags & P::TypeMask) >> 2], balance = V[(m.target & P::TypeMask) >> 2] - least;
    if (balance < 0) return false;                  // not enough even if nobody takes back
    if (balance >= onSquare) return true;           // enough even if the piece is lost for nothing
    const int to = m.to;
    const u64 toBit = 1ULL << to, diag = b.Bishops | b.Queens, orth = b.Rooks | b.Queens;
    const u64 whitePawns = (((toBit & 0xFEFEFEFEFEFEFEFEULL) >> 9) | ((toBit & 0x7F7F7F7F7F7F7F7FULL) >> 7)) & b.White;
    const u64 blackPawns = (((toBit & 0xFEFEFEFEFEFEFEFEULL) << 7) | ((toBit & 0x7F7F7F7F7F7F7F7FULL) << 9)) & b.Black;
    const u64 fixed = ((whitePawns | blackPawns) & b.Pawns) | (KnightTargets[to] & b.Knights) | (KingTargets[to] & b.Kings);
    const u64 lineD = DiagonalMask[to] & diag, lineO = OrthogonalMask[to] & orth;
    u64 occ = (b.White | b.Black) ^ (1ULL << m.from);
    bool white = b.SideToMove != WHITE;
    for (bool mover = false;; mover = !mover, white = !white)
    {
        u64 attackers = fixed;
        if (lineD & occ) attackers |= GetBishopTargets(occ, to) & diag;
        if (lineO & occ) attackers |= GetRookTargets(occ, to) & orth;
        attackers &= occ & ~toBit;
        const u64 mine = attackers & (white ? b.White : b.Black);
        if (!mine) return !mover;
        int type = 1; u64 x = mine & b.Pawns;
        for (; !x; x = mine & b.BB[++type + 1]) {}
        if (type == 6 && (attackers & (white ? b.Black : b.White))) return !mover;      // a king can't take a defended piece
        if (mover) { balance += onSquare; if (balance < 0) return false; onSquare = V[type]; if (balance >= onSquare) return true; }
        else { balance -= onSquare; if (balance >= 0) return true; onSquare = V[type]; if (balance + onSquare < 0) return false; }
        occ ^= x & (0 - x);
    }
}

// ---- the selective search. Only for training games: it is NOT part of the engine, whose search is exact
struct Fast
{
    static constexpr int MP = 90;
    struct Entry { u32 key = 0; u32 move = 0; int16_t score = 0; int16_t eval = 0; int8_t depth = 0; u8 bound = 0; u16 gen = 0; };   // bound 1 lower 2 upper 3 exact
    Board pos[MP + 4];
    Board::NetCache cache;
    Move mv[(MP + 4) * 100]; int sc[(MP + 4) * 100];
    int ev[MP + 4];
    Move killer[MP + 4][2];
    int history[2][4096];
    int16_t contHist[1 << 15];             // by the previous move (piece, to) and this one, hashed
    static inline int contIndex(const Move& prev, const Move& m) { return (int)((((u32)(prev.flags & 31) << 6 | prev.to) * 0x9E3779B1u + ((u32)(m.flags & 31) << 6 | m.to) * 0x85EBCA6Bu) >> 17); }
    int16_t correction[2][8192];           // [side to move][pawns]: average difference between search and evaluation, times 32
    static inline int pawnIndex(const Board& b) { const u64 x = (b.Pawns & b.White) * 0x9E3779B97F4A7C15ULL ^ (b.Pawns & b.Black) * 0xD6E8FEB86659FD93ULL; return (int)((x ^ (x >> 31)) * 0xA24BAED4963EE407ULL >> 51); }
    inline int corrected(const Board& b, int raw) const { return pCorr ? std::clamp(raw + correction[b.SideToMove == WHITE ? 0 : 1][pawnIndex(b)] * pCorr / 32768, -TB + 1, TB - 1) : raw; }
    Move counter[32][64];
    Move line[MP + 4];
    std::vector<Entry> tt;
    std::vector<u64> keys;          // game positions, then the path
    int rule50[MP + 4];
    u16 gen = 0;
    i64 nodes = 0, soft = 1500, hard = 12000;
    int maxDepth = 60;
    bool stop = false;
    Move rootBest; int rootScore = 0, doneDepth = 0;
    int lmr[64][64];
    // margins of the selective search, set by "name=value,name=value"
    std::map<std::string, double> par{ { "rfp", 75 }, { "rfpd", 7 }, { "razor", 250 }, { "razord", 3 }, { "nmr", 3 }, { "nmd", 4 }, { "nme", 180 }, { "lmpb", 3 }, { "lmpm", 1 }, { "lmpd", 7 }, { "futb", 90 }, { "futm", 80 }, { "futd", 6 }, { "seeq", 45 }, { "seeqd", 4 }, { "seec", 100 },
                                       { "lmrb", 0.70 }, { "lmrd", 2.1 }, { "hist", 6000 }, { "delta", 200 }, { "asp", 20 }, { "iir", 4 }, { "chk", 1 }, { "nmp", 1 }, { "improv", 1 },
                                       { "lcut", 1024 }, { "lpv", 1024 }, { "limp", 1024 }, { "lkil", 1024 }, { "lchk", 1024 }, { "corr", 0 }, { "rfpi", 75 }, { "sing", 0 }, { "singm", 2 }, { "cont", 0 }, { "lazy", 1 } };
    int pRfp, pRfpd, pRazor, pRazord, pNmr, pNmd, pNme, pLmpb, pLmpd, pFutb, pFutm, pFutd, pSeeq, pSeeqd, pSeec, pHist, pDelta, pAsp, pIir, pChk, pLcut, pLpv, pLimp, pLkil, pLchk, pCorr, pRfpi, pSing, pSingm, pCont, pLazy; double pLmpm, pLmpb2;
    void setup(const std::string& text = "")
    {
        std::istringstream o(text); std::string x;
        while (std::getline(o, x, ',')) { const size_t q = x.find('='); if (q == std::string::npos || !par.count(x.substr(0, q))) { std::printf("unknown parameter %s\n", x.c_str()); exit(1); } par[x.substr(0, q)] = std::atof(x.c_str() + q + 1); }
        auto i = [&](const char* n) { return (int)std::lround(par[n]); };
        pRfp = i("rfp"); pRfpd = i("rfpd"); pRazor = i("razor"); pRazord = i("razord"); pNmr = (int)std::lround(par["nmr"] * 1024); pNmd = (int)std::lround(1024 / par["nmd"]); pNme = i("nme"); pLcut = i("lcut"); pLpv = i("lpv"); pLimp = i("limp"); pLkil = i("lkil"); pLchk = i("lchk"); pCorr = i("corr"); pRfpi = i("rfpi"); pSing = i("sing"); pSingm = i("singm"); pCont = i("cont"); pLazy = i("lazy"); pLmpb2 = par["lmpb"]; pLmpb = i("lmpb"); pLmpd = i("lmpd"); pFutb = i("futb"); pFutm = i("futm"); pFutd = i("futd");
        pSeeq = i("seeq"); pSeeqd = i("seeqd"); pSeec = i("seec"); pHist = i("hist"); pDelta = i("delta"); pAsp = i("asp"); pIir = i("iir"); pChk = i("chk"); pLmpm = par["lmpm"];
        for (int d = 0; d < 64; d++) for (int m = 0; m < 64; m++) lmr[d][m] = d && m ? (int)(1024 * (par["lmrb"] + std::log(d) * std::log(m) / par["lmrd"])) : 0;
    }
    static constexpr int INF = 20000, TB = 9000;

    Fast() : tt(1 << 16)
    {
        setup();
        newGame();
    }
    void newGame() { std::fill(tt.begin(), tt.end(), Entry()); std::memset(history, 0, sizeof history); std::memset(correction, 0, sizeof correction); std::memset(contHist, 0, sizeof contHist); std::fill(&counter[0][0], &counter[0][0] + 32 * 64, Move()); for (auto& k : killer) k[0] = k[1] = Move(); }

    void needNet(int ply)
    {
        if (pos[ply].NetReady) return;
        int p = ply;
        while (!pos[p - 1].NetReady) p--;
        for (; p <= ply; p++) pos[p].updateNet(pos[p - 1], cache);
    }
    int evaluate(int ply) { needNet(ply); return pos[ply].signedScore(); }
    static int toTT(int s, int ply) { return s > TB ? s + ply : s < -TB ? s - ply : s; }
    static int fromTT(int s, int ply) { return s > TB ? s - ply : s < -TB ? s + ply : s; }

    struct Picker
    {
        Fast& f; const Board& b; MoveGen& g; const Move tt, k0, k1, cm; const u64 evade; const bool capturesOnly; const Move prev = Move();
        int stage = 0, first = 0, cur = 0, end = 0, badEnd = 0, bad = 0; bool skipQuiets = false;
        bool pick(Move& m)
        {
            // the first of the highest scores, 16 at a time (the arrays are longer than the moves: reading past the end is fine)
            const int n = end - cur; const int* const sc = f.sc + cur;
            V16i top = v16_set1_epi32(INT_MIN);
            for (int i = 0; i < n; i += 16) { const M16 k = n - i >= 16 ? 0xFFFF : (M16)((1u << (n - i)) - 1); top = v16_mask_max_epi32(top, k, top, v16_loadu_si512(sc + i)); }
            const int high = v16_reduce_max_epi32(top); const V16i want = v16_set1_epi32(high);
            int best = cur;
            for (int i = 0; i < n; i += 16) if (const M16 k = v16_cmpeq_epi32_mask(want, v16_loadu_si512(sc + i))) { best = cur + i + __builtin_ctz(k); break; }
            u32* const mv = (u32*)f.mv; const u32 won = mv[best];
            mv[best] = mv[cur]; mv[cur] = won; f.sc[best] = f.sc[cur]; f.sc[cur] = high; cur++;
            std::memcpy((void*)&m, &won, 4);
            return true;
        }
        bool next(Move& m)
        {
            while (true)
                switch (stage)
                {
                    case 0: stage = 1; if (!tt.isNull()) { m = tt; return true; } break;
                    case 1:
                        first = cur = badEnd = g.next; g.collectCaptures(b, evade); end = g.next;
                        for (int i = first; i < end; i++) f.sc[i] = f.mv[i].mvvLva() * 16 + ((f.mv[i].flags & ~P::ColorMask) == P::QueenPromotion ? 1000 : 0);
                        stage = 2; break;
                    case 2:
                        if (cur < end)
                        {
                            pick(m);
                            if (m == tt) break;
                            if (!wins(b, m, 0)) { f.mv[badEnd++] = m; break; }
                            return true;
                        }
                        stage = capturesOnly ? 6 : 3; break;
                    case 3:
                    {
                        if (skipQuiets) { stage = 5; bad = first; break; }
                        cur = g.next; g.collectQuiets(b, evade); end = g.next;
                        const int* h = f.history[b.SideToMove == WHITE ? 0 : 1];
                        const u32 p0 = k0.pack(), p1 = k1.pack(), pc = cm.pack(), queen = (b.SideToMove == WHITE ? P::White : P::Black) | P::QueenPromotion;
                        for (int i = cur; i < end; i++)
                        {
                            u32 x; std::memcpy(&x, &f.mv[i], 4);                   // flags, target, from, to
                            int v = h[((x >> 16) & 63) << 6 | x >> 24];
                            if (f.pCont && !prev.isNull()) v += f.contHist[contIndex(prev, f.mv[i])];
                            v = x == pc ? 1 << 20 : v; v = x == p1 ? 1 << 21 : v; v = x == p0 ? 1 << 22 : v; v = (x & 0xFF) == queen ? 1 << 24 : v;
                            f.sc[i] = v;
                        }
                        stage = 4; break;
                    }
                    case 4:
                        if (skipQuiets) { stage = 5; bad = first; break; }
                        if (cur < end) { pick(m); if (m == tt) break; return true; }
                        stage = 5; bad = first; break;
                    case 5:
                        if (bad < badEnd) { m = f.mv[bad++]; return true; }
                        return false;
                    default: return false;
                }
        }
    };

    bool repeated(int ply)
    {
        const int n = (int)keys.size() - 1;               // keys.back() is this position
        const u64 k = keys[n];
        for (int i = n - 4; i >= 0 && i >= n - rule50[ply]; i -= 2) if (keys[i] == k) return true;
        return false;
    }

    int qsearch(int ply, int alpha, int beta, int base)
    {
        nodes++;
        const Board& b = pos[ply];
        if (ply >= MP) return evaluate(ply);
        Entry& e = tt[b.ZobristHash & (tt.size() - 1)];
        const u32 key = (u32)(b.ZobristHash >> 32);
        Move ttm; int raw = INT_MIN;
        if (e.key == key && e.bound)
        {
            const int s = fromTT(e.score, ply);
            if (beta - alpha == 1 && (e.bound == 3 || (e.bound == 1 && s >= beta) || (e.bound == 2 && s <= alpha))) return s;
            raw = e.eval;
            if (e.move) { ttm = Move::unpack25(e.move); if (!MoveGen::fits(b, ttm)) ttm = Move(); }
        }
        const bool inCheck = b.isChecked(b.SideToMove);
        int best = -INF, old = alpha;
        int delta = 0;
        if (!inCheck)
        {
            // the attack terms change the evaluation by at most AttackLimit: here only the comparison with alpha and beta counts
            bool exact = raw != INT_MIN && raw != -INF;
            if (!exact)
            {
                needNet(ply); const int n = b.netPart(), tables = b.SideToMove * b.Eval.scaled();
                auto with = [&](int v) { return std::clamp((tables + Ev::PhaseOne * Ev::cut(v)) >> Ev::PhaseShift, -Ev::MaxEval, Ev::MaxEval); };
                const int low = with(n - Ev::AttackLeast), high = with(n + Ev::AttackMost);
                raw = -INF;
                if (pLazy && beta - alpha == 1 && low >= beta) best = low;
                else if (pLazy && beta - alpha == 1 && high <= alpha) { best = high; delta = with(n) - high; }
                else raw = b.signedScore(n);
            }
            if (raw != -INF) best = corrected(b, raw);
            if (best >= beta) { if (e.key != key) e = Entry{ key, 0, (int16_t)best, (int16_t)raw, 0, 1, gen }; return best; }
            if (best > alpha) alpha = best;
            if (!ttm.isNull() && ttm.isQuiet()) ttm = Move();
        }
        else raw = -INF;
        const int stand = best;
        MoveGen g{ mv, base };
        const u64 test = inCheck ? ~0ULL : b.legalityTestMask();
        Picker pk{ *this, b, g, ttm, killer[ply][0], killer[ply][1], Move(), inCheck ? b.evasionTargets() : ~0ULL, !inCheck };
        Move m, bm;
        static const int V[8] = { 0, 100, 320, 330, 500, 900, 0, 0 };
        while (pk.next(m))
        {
            if (!inCheck && best > -TB && m.flags < 32 && stand + delta + V[m.target >> 2] + pDelta <= alpha) { best = std::max(best, std::min(alpha, stand + V[m.target >> 2] + pDelta)); continue; }
            if (!pos[ply + 1].playSearch(b, m, inCheck || Board::needsTest(m, test), false)) continue;
            const int s = -qsearch(ply + 1, -beta, -alpha, g.next);
            if (s > best) { best = s; bm = m; if (s > alpha) { alpha = s; if (s >= beta) break; } }
            if (inCheck && best > -TB) pk.skipQuiets = true;
        }
        if (best == -INF) return ply - 9999;
        if (e.key != key || e.depth <= 0 || e.gen != gen)
            e = Entry{ key, bm.isNull() ? 0 : bm.pack25(), (int16_t)toTT(best, ply), (int16_t)raw, 0, (u8)(best >= beta ? 1 : best > old ? 3 : 2), gen };
        return best;
    }

    int search(int ply, int depth, int alpha, int beta, int base, bool cut, bool nullOk = true, Move excluded = Move())
    {
        const Board& b = pos[ply];
        const bool inCheck = b.isChecked(b.SideToMove);
        if (inCheck) depth += pChk;
        if (depth <= 0) return qsearch(ply, alpha, beta, base);
        nodes++;
        if (nodes >= hard && doneDepth > 0) { stop = true; return 0; }
        const bool pv = beta - alpha > 1;
        if (ply > 0)
        {
            if (rule50[ply] >= 100 || repeated(ply) || tooLittle(b)) return 0;
            if (ply >= MP) return evaluate(ply);
            alpha = std::max(alpha, ply - 9999); beta = std::min(beta, 9998 - ply);
            if (alpha >= beta) return alpha;
        }
        Entry& e = tt[b.ZobristHash & (tt.size() - 1)];
        const u32 key = (u32)(b.ZobristHash >> 32);
        Move ttm; int raw = INT_MIN, tts = 0; bool hit = false;
        if (e.key == key && e.bound)
        {
            hit = true;
            tts = fromTT(e.score, ply);
            if (!pv && ply > 0 && excluded.isNull() && e.depth >= depth && (e.bound == 3 || (e.bound == 1 && tts >= beta) || (e.bound == 2 && tts <= alpha))) return tts;
            raw = e.eval;
            if (e.move) { ttm = Move::unpack25(e.move); if (!MoveGen::fits(b, ttm)) ttm = Move(); }
        }
        int eval;
        if (inCheck) { raw = eval = ev[ply] = -INF; }
        else
        {
            if (raw == INT_MIN || raw == -INF) raw = evaluate(ply);
            eval = ev[ply] = corrected(b, raw);
            if (hit && (e.bound == 3 || (e.bound == 1 && tts > eval) || (e.bound == 2 && tts < eval))) eval = tts;
        }
        const bool improving = !inCheck && ply >= 2 && (ev[ply - 2] == -INF || ev[ply] > ev[ply - 2]);
        if (!pv && !inCheck && excluded.isNull() && std::abs(beta) < TB)
        {
            if (depth <= pRfpd && eval - pRfp * depth + pRfpi * improving >= beta && eval < TB) return eval;
            if (depth <= pRazord && eval + pRazor * depth < alpha) { const int q = qsearch(ply, alpha, beta, base); if (q <= alpha) return q; }
            const u64 own = b.SideToMove == WHITE ? b.White : b.Black;
            if (nullOk && depth >= 3 && eval >= beta && ev[ply] >= beta - 20 && (own & (b.Knights | b.Bishops | b.Rooks | b.Queens)))
            {
                needNet(ply);
                Board& n = pos[ply + 1];
                n = b;
                n.SideToMove = -b.SideToMove; n.ZobristHash ^= ZobristSide;
                if (b.EnPassant) { n.ZobristHash ^= ZobristFlags[LSB(b.EnPassant)]; n.EnPassant = 0; }
                line[ply] = Move(); rule50[ply + 1] = 0;          // (no repetition across a null move)
                keys.push_back(n.ZobristHash);
                const int r = (pNmr + depth * pNmd + std::min((eval - beta) * 1024 / pNme, 3072)) >> 10;
                const int s = -search(ply + 1, depth - r, -beta, -beta + 1, base, !cut, false);
                keys.pop_back();
                if (stop) return 0;
                if (s >= beta) return s > TB ? beta : s;
            }
        }
        // is the table's move much better than all others? Then it is searched one ply deeper
        int extend = 0;
        if (pSing && ply > 0 && depth >= pSing && hit && !ttm.isNull() && excluded.isNull() && e.depth >= depth - 3 && (e.bound & 1) && std::abs(tts) < TB && ply < 60)
        {
            const int target = tts - pSingm * depth;
            const Move old = ttm; const int s = search(ply, (depth - 1) / 2, target - 1, target, base, cut, false, old);
            if (stop) return 0;
            if (s < target) extend = 1; else if (target >= beta) return target;
        }
        if (ttm.isNull() && depth >= pIir) depth--;
        MoveGen g{ mv, base };
        const u64 test = inCheck ? ~0ULL : b.legalityTestMask();
        const Move prev = ply > 0 ? line[ply - 1] : Move();
        Picker pk{ *this, b, g, ttm, killer[ply][0], killer[ply][1], prev.isNull() ? Move() : counter[prev.flags & 31][prev.to], inCheck ? b.evasionTargets() : ~0ULL, false, prev };
        Move m, bm, tried[64];
        int best = -INF, played = 0, triedCount = 0;
        const int old = alpha, side = b.SideToMove == WHITE ? 0 : 1;
        while (pk.next(m))
        {
            if (m == excluded) continue;
            const bool quiet = m.target == P::None && m.flags < 32;
            if (ply > 0 && best > -TB && !inCheck)
            {
                if (quiet)
                {
                    if (!pv && depth <= pLmpd && played >= (pLmpb2 + pLmpm * depth * depth) / (improving ? 1 : 2)) { pk.skipQuiets = true; continue; }
                    if (depth <= pFutd && ev[ply] + pFutb + pFutm * depth <= alpha) { pk.skipQuiets = true; continue; }
                    if (depth <= pSeeqd && !wins(b, m, -pSeeq * depth)) continue;
                }
                else if (depth <= 5 && pk.stage >= 5 && !wins(b, m, -pSeec * depth)) continue;
            }
            if (!pos[ply + 1].playSearch(b, m, inCheck || Board::needsTest(m, test), false)) continue;
            played++;
            line[ply] = m;
            rule50[ply + 1] = (m.target != P::None || (m.flags & P::TypeMask) == P::Pawn) ? 0 : rule50[ply] + 1;
            keys.push_back(pos[ply + 1].ZobristHash);
            int s;
            if (played == 1) s = -search(ply + 1, depth - 1 + (m == ttm ? extend : 0), -beta, -alpha, g.next, false);
            else
            {
                int r = 0;
                if (depth >= 3 && played > 1 + (ply == 0) && (quiet || pk.stage >= 5))
                {
                    r = lmr[std::min(depth, 63)][std::min(played, 63)];
                    if (quiet) r -= (history[side][m.from * 64 + m.to] + (pCont && !prev.isNull() ? contHist[contIndex(prev, m)] : 0)) * 1024 / pHist;
                    r += cut * pLcut - pv * pLpv + !improving * pLimp;
                    if (m == killer[ply][0] || m == killer[ply][1]) r -= pLkil;
                    if (inCheck) r -= pLchk;
                    r = std::clamp(r >> 10, 0, depth - 2);
                }
                s = -search(ply + 1, depth - 1 - r, -alpha - 1, -alpha, g.next, true);
                if (s > alpha && r > 0 && !stop) s = -search(ply + 1, depth - 1, -alpha - 1, -alpha, g.next, !cut);
                if (s > alpha && pv && !stop) s = -search(ply + 1, depth - 1, -beta, -alpha, g.next, false);
            }
            keys.pop_back();
            if (stop) return 0;
            if (s > best)
            {
                best = s;
                if (s > alpha)
                {
                    bm = m; alpha = s;
                    if (ply == 0) { rootBest = m; rootScore = s; }
                    if (s >= beta)
                    {
                        if (m.isQuiet())
                        {
                            if (killer[ply][0] != m) { killer[ply][1] = killer[ply][0]; killer[ply][0] = m; }
                            if (!prev.isNull()) counter[prev.flags & 31][prev.to] = m;
                            const int bonus = std::min(16 * depth * depth + 32 * depth, 1600);
                            auto upd = [&](const Move& x, int v) { int& h = history[side][x.from * 64 + x.to]; h += v - h * std::abs(v) / 16384; };
                            upd(m, bonus);
                            for (int i = 0; i < triedCount; i++) upd(tried[i], -bonus);
                            if (pCont && !prev.isNull())
                            {
                                auto upc = [&](const Move& x, int v) { int16_t& h = contHist[contIndex(prev, x)]; h = (int16_t)(h + v - h * std::abs(v) / 16384); };
                                upc(m, bonus); for (int i = 0; i < triedCount; i++) upc(tried[i], -bonus);
                            }
                        }
                        break;
                    }
                }
            }
            if (m.isQuiet() && triedCount < 64) tried[triedCount++] = m;
        }
        if (!played) { if (best == -INF) return !excluded.isNull() ? alpha : inCheck ? ply - 9999 : 0; }
        if (!excluded.isNull()) return best;
        if (pCorr && !inCheck && played && (bm.isNull() || bm.isQuiet()) && std::abs(best) < TB && !(best >= beta && best <= ev[ply]) && !(best <= old && best >= ev[ply]))
        {
            int16_t& c = correction[side][pawnIndex(b)];
            const int w = std::min(depth + 1, 16);
            c = (int16_t)std::clamp((c * (256 - w) + std::clamp(best - raw, -400, 400) * 32 * w) / 256, -32 * 400, 32 * 400);
        }
        if (e.key != key || e.gen != gen || depth + 3 >= e.depth || best >= beta)
            e = Entry{ key, bm.isNull() ? (ttm.isNull() ? 0 : ttm.pack25()) : bm.pack25(), (int16_t)toTT(best, ply), (int16_t)raw, (int8_t)std::min(depth, 100), (u8)(best >= beta ? 1 : best > old ? 3 : 2), gen };
        return best;
    }

    // score for the side to move; the keys of the game so far (this position last) and the plies since the last capture or pawn move
    // only captures: how good does the position look to the side to move at first sight?
    int quick(const Board& b)
    {
        pos[0] = b; if (!cache.valid) Board::clearCache(cache);
        pos[0].refreshNet(cache); stop = false;
        return qsearch(0, -INF, INF, 0);
    }
    int go(const Board& b, const std::vector<u64>& game, int fifty, Move& best)
    {
        pos[0] = b;
        if (!cache.valid) Board::clearCache(cache);
        pos[0].refreshNet(cache);
        keys = game; rule50[0] = fifty;
        gen++; nodes = 0; stop = false; doneDepth = 0; rootBest = Move(); rootScore = 0;
        for (auto& h : history) for (int& x : h) x /= 2;
        if (pCont) for (auto& x : contHist) x /= 2;
        for (int i = 0; i < MP + 2; i++) { killer[i][0] = killer[i][1] = Move(); }
        int score = 0; Move bestDone;
        for (int d = 1; d <= maxDepth; d++)
        {
            int delta = pAsp, a = -INF, z = INF, s;
            if (d >= 4) { a = std::max(score - delta, -INF); z = std::min(score + delta, INF); }
            while (true)
            {
                s = search(0, d, a, z, 0, false);
                if (stop) break;
                if (s <= a && a > -INF) { z = (a + z) / 2; a = std::max(s - delta, -INF); delta *= 2; }
                else if (s >= z && z < INF) { z = std::min(s + delta, INF); delta *= 2; }
                else break;
                if (delta > 600) { a = -INF; z = INF; }
            }
            if (stop) break;
            score = s; doneDepth = d;
            if (!rootBest.isNull()) bestDone = rootBest;
            if (nodes >= soft || std::abs(score) > TB) break;
        }
        best = bestDone;
        return score;
    }
};

// The moves of the position just searched that look better than the best score to the evaluation (without a capture that wins
// something for the other side), although the search has refuted them: at most 'most' of them, the worst mistakes first
static int refuted(Fast& f, const Board& b, const Move& best, int score, uint16_t* out, int most);
struct Exact
{
    Searcher s; HistorySet h; int depth = 4;
    int go(const Board& b, const std::vector<u64>& game, int, Move& best)
    {
        TT::newGeneration();
        h.clear(); for (u64 k : game) h.add(k);
        s.reset(b, h, false);
        while (s.depth < depth) s.searchDeeper();
        best = s.bestMove();
        return b.SideToMove * s.score;
    }
};

static std::unique_ptr<Fast> fast; static std::unique_ptr<Exact> exact;

static int legalMoves(const Board& b, Move* list)
{
    Move buf[256]; MoveGen g{ buf, 0 }; g.collectAll(b);
    int n = 0; Board nx;
    for (int i = 0; i < g.next; i++) if (nx.play(b, buf[i])) list[n++] = buf[i];
    return n;
}

struct Game
{
    Board b; std::vector<u64> keys; int fifty = 0;
    void start() { boardFromFen(STARTING_POS_FEN, b); keys.assign(1, b.ZobristHash); fifty = 0; }
    void play(const Move& m) { Board n; n.play(b, m); b = n; fifty = (m.target != P::None || (m.flags & P::TypeMask) == P::Pawn) ? 0 : fifty + 1; if (!fifty) keys.clear(); keys.push_back(b.ZobristHash); }
    int repetitions() const { int c = 0; for (u64 k : keys) c += k == b.ZobristHash; return c; }
};

// siblings: the positions after the moves of g that look best at first sight and after a few random others, each with a search of its
// own. What decides in a search is to tell such neighbours apart. use(position, best reply, score) for those that are quiet
template <class F> static void siblings(const Game& g, int best, int random, i64 nodes, F&& use);
// a finished training record (as in data.h)
struct Rec { uint64_t occ; uint8_t pieces[16]; uint16_t target; int16_t score; uint8_t result, src; uint16_t game; };
namespace data {
static void pack(const Board& b, Rec& r)
{
    const bool black = b.SideToMove == BLACK;
    const u64 occ = b.White | b.Black;
    r.occ = black ? __builtin_bswap64(occ) : occ;
    std::memset(r.pieces, 0, 16);
    int i = 0;
    for (u64 x = r.occ; x; x = ClearLSB(x), i++)
    {
        const int sq = LSB(x) ^ (black ? 56 : 0), p = b.getPiece(sq);
        const bool own = ((p & P::ColorMask) == P::Black) == black;
        r.pieces[i >> 1] |= (u8)((((p >> 2) - 1) | (own ? 0 : 8)) << (4 * (i & 1)));
    }
}
}

// a random opening; false: it ended in mate or stalemate
static bool opening(Game& g, Exact& ex)
{
    g.start();
    Move list[256];
    if (rnd() & 1)
    {
        for (int n = 8 + (int)(rnd() & 1); n > 0; n--)
        {
            const int k = legalMoves(g.b, list);
            if (!k) return false;
            g.play(list[rnd() % k]);
        }
    }
    else
    {
        for (int n = 9 + (int)(rnd() % 6); n > 0; n--)
        {
            const int k = legalMoves(g.b, list);
            if (!k) return false;
            int score[256], best = -30000;
            for (int i = 0; i < k; i++)
            {
                Board nx; nx.play(g.b, list[i]);
                HistorySet h; TT::newGeneration();
                ex.s.reset(nx, h, false); ex.s.searchDeeper();
                const bool dead = ex.s.bestMove().isNull();
                score[i] = -nx.SideToMove * ex.s.score;
                if (dead) score[i] = nx.isChecked(nx.SideToMove) ? 9000 : 0;
                best = std::max(best, score[i]);
            }
            double w[256], sum = 0;
            for (int i = 0; i < k; i++) sum += w[i] = std::exp(std::max(-700.0, (score[i] - best) / 35.0));
            double r = rnd01() * sum; int c = 0;
            while (c < k - 1 && (r -= w[c]) > 0) c++;
            g.play(list[c]);
        }
    }
    return legalMoves(g.b, list) > 0;
}

static std::string arg(int argc, char** argv, const char* name, const char* def)
{
    const size_t n = std::strlen(name);
    for (int i = argc - 1; i > 0; i--) if (!std::strncmp(argv[i], name, n) && argv[i][n] == '=') return argv[i] + n + 1;      // the last one counts
    return def;
}

static uint16_t packMove(const Move& m);
static int refuted(Fast& f, const Board& b, const Move& best, int score, uint16_t* out, int most)
{
    Move list[256]; MoveGen g{ list, 0 }; g.collectAll(b);
    std::pair<int, uint16_t> found[256]; int n = 0;
    Board& c = f.pos[1];
    for (int i = 0; i < g.next; i++)
    {
        const Move& m = list[i];
        if (m == best || !c.playQuiet(b, m, true) || c.isChecked(c.SideToMove)) continue;
        c.updateNet(f.pos[0], f.cache);
        const int v = -c.signedScore();
        if (v <= score) continue;
        Move reply[128]; MoveGen r{ reply, 0 }; r.collectCaptures(c);
        bool quiet = true;
        for (int k = 0; k < r.next && quiet; k++)
        {
            static const int V[8] = { 0, 100, 320, 330, 500, 900, 20000, 0 };
            const Move& x = reply[k];
            if (x.flags >= 32) quiet = (x.flags & ~P::ColorMask) == P::EnPassant;
            else if (V[x.target >> 2] > V[(x.flags & P::TypeMask) >> 2]) quiet = false;          // takes a more valuable piece
            else if (V[x.target >> 2] == V[(x.flags & P::TypeMask) >> 2]) continue;
            else if (Searcher::see(c, x) > 0) quiet = false;
        }
        if (quiet) found[n++] = { v - score, packMove(m) };
    }
    std::sort(found, found + n, [](auto& x, auto& y) { return x.first > y.first; });
    n = std::min(n, most);
    for (int i = 0; i < n; i++) out[i] = found[i].second;
    return n;
}

struct Header { u64 occ; u8 pieces[16]; u8 stm, castle, ep, result; uint16_t plies, startPly; };   // 32 bytes; result 0 black wins, 1 draw, 2 white wins
static_assert(sizeof(Header) == 32);

static void packBoard(const Board& b, Header& h)
{
    std::memset(&h, 0, sizeof h);
    h.occ = b.White | b.Black;
    int i = 0;
    for (u64 x = h.occ; x; x = ClearLSB(x), i++)
    {
        const int p = b.getPiece(LSB(x)), code = ((p >> 2) - 1) | ((p & P::ColorMask) == P::Black ? 8 : 0);
        h.pieces[i >> 1] |= (u8)(code << (4 * (i & 1)));
    }
    h.stm = b.SideToMove == WHITE ? 0 : 1;
    h.castle = (b.CastleFlags & WhiteKingsideRookBit ? 1 : 0) | (b.CastleFlags & WhiteQueensideRookBit ? 2 : 0) | (b.CastleFlags & BlackKingsideRookBit ? 4 : 0) | (b.CastleFlags & BlackQueensideRookBit ? 8 : 0);
    h.ep = b.EnPassant ? (u8)LSB(b.EnPassant) : 64;
}
static uint16_t packMove(const Move& m)
{
    const int np = m.newPiece() & P::TypeMask, promo = m.newPiece() != m.movingPiece() ? np / 4 - 1 : 0;    // 1 knight .. 4 queen
    return (uint16_t)(m.from | m.to << 6 | promo << 12);
}

template <class F> static void siblings(const Game& g, int best, int random, i64 nodes, F&& use)
{
    Move list[256]; const int k = legalMoves(g.b, list);
    if (k < 3) return;
    std::vector<std::pair<int, int>> look;
    for (int i = 0; i < k; i++) { Board c; c.play(g.b, list[i]); look.push_back({ fast->quick(c), i }); }       // (seen by the opponent: the lowest first)
    std::sort(look.begin(), look.end());
    for (int n = 0; n < best + random && n < k; n++)
    {
        if (n >= best) std::swap(look[n], look[n + rnd() % (k - n)]);
        Game v = g; v.play(list[look[n].second]);
        Move other[256], reply;
        if (v.b.isChecked(v.b.SideToMove) || tooLittle(v.b) || v.fifty >= 100 || v.repetitions() >= 2 || !legalMoves(v.b, other)) continue;
        const i64 soft = fast->soft, hard = fast->hard;
        fast->soft = nodes; fast->hard = nodes * 8;
        const int t = fast->go(v.b, v.keys, v.fifty, reply);
        fast->soft = soft; fast->hard = hard;
        if (reply.isNull() || !reply.isQuiet() || reply.flags >= 32 || std::abs(t) >= 1500) continue;
        use(v.b, reply, t);
    }
}

// the numbers of the selective search, found by playing 90,000 pairs of games
static const char* const Tuned = "corr=0,rfp=73.86,rfpi=28.7,razor=363.1,nmr=2.804,nmd=3.691,nme=161.9,lmpb=5.376,lmpm=1.612,futb=103.2,futm=79.57,seeq=40.3,seec=115.4,lmrb=0.6939,lmrd=2.654,hist=4375,delta=453.4,asp=29.34,lcut=829.6,lpv=647.7,limp=815.1,lkil=1195,lchk=1011,cont=1";

int main(int argc, char** argv)
{
    initBitboards(); initZobrist();
    const std::string net = arg(argc, argv, "net", "work/nets/net.net");
    bool ok = false;
    if (net.size() > 4 && net.substr(net.size() - 4) == ".txt")
    {
        FILE* f = std::fopen(net.c_str(), "rb"); if (!f) { std::printf("no network\n"); return 1; }
        std::string t(1 << 21, 0); t.resize(std::fread(t.data(), 1, t.size(), f)); std::fclose(f);
        ok = Ev::readNetwork(t.c_str());
    }
#ifdef CHESSICAL_NETFILE
    else ok = Ev::loadNetwork(net.c_str());
#endif
    if (!ok) { std::printf("network not loaded\n"); return 1; }
    Ev::init();
    TT::wantedMB = std::atoi(arg(argc, argv, "hash", "8").c_str()); TT::ensure(); TT::newGame();
    // (splitmix64 adds a constant for every number: the start must be scattered over all 2^64 states, or two seeds give the same sequence)
    {
        u64 x = std::strtoull(arg(argc, argv, "seed", "1").c_str(), nullptr, 10) + 1;
        for (int i = 0; i < 4; i++) { x ^= x >> 31; x *= 0xD6E8FEB86659FD93ULL; x ^= x >> 29; x *= 0xA24BAED4963EE407ULL; x ^= x >> 32; }
        rngState = x;
    }
    fast = std::make_unique<Fast>(); exact = std::make_unique<Exact>();
    exact->depth = std::atoi(arg(argc, argv, "depth", "4").c_str());
    fast->soft = std::atoll(arg(argc, argv, "nodes", "3600").c_str()); fast->hard = fast->soft * 8;
    const bool useFast = arg(argc, argv, "mode", "fast") == "fast";
    fast->setup(Tuned); fast->setup(arg(argc, argv, "pa", ""));

    if (std::atoi(arg(argc, argv, "uci", "0").c_str()))        // a minimal UCI program around the selective search: "go nodes <n>"
    {
        std::string l; Game g; g.start();
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        while (std::getline(std::cin, l))
        {
            std::istringstream is(l); std::string c; is >> c;
            if (c == "uci") std::printf("id name Generator\nuciok\n");
            else if (c == "isready") std::printf("readyok\n");
            else if (c == "ucinewgame") fast->newGame();
            else if (c == "position")
            {
                std::string w, fen; is >> w;
                if (w == "fen") { while (is >> w && w != "moves") fen += w + " "; g.start(); boardFromFen(fen, g.b); g.keys.assign(1, g.b.ZobristHash); g.fifty = 0; }
                else { g.start(); is >> w; }
                while (is >> w) { const Move m = parseUciMove(g.b, w); if (!m.isNull()) g.play(m); }
            }
            else if (c == "go")
            {
                std::string w; i64 n = 1800; while (is >> w) if (w == "nodes") is >> n;
                fast->soft = n; fast->hard = n * 8; Move bm; const int sc = fast->go(g.b, g.keys, g.fifty, bm);
                std::printf("info depth %d score cp %d nodes %lld\nbestmove %s\n", fast->doneDepth, sc, (long long)fast->nodes, moveName(bm).c_str());
            }
            else if (c == "quit") break;
        }
        return 0;
    }
    const int duel = std::atoi(arg(argc, argv, "duel", "0").c_str());
    if (duel)
    {
        double t[2] = {}; i64 n[2] = {}, moves[2] = {}, depthSum = 0; int w = 0, d = 0, l = 0;
        for (int pair = 0; pair < duel; pair++)
        {
            Game start; Exact op;
            Move bm;
            do { while (!opening(start, op)) {} op.depth = 4; } while (std::abs(op.go(start.b, start.keys, start.fifty, bm)) > 150);
            for (int fastSide : { WHITE, BLACK })
            {
                Game g = start; fast->newGame();
                int plus = 0, minus = 0, quietDraw = 0, res = 2;     // for white: 1, 0, -1
                for (int ply = 0; ply < 300; ply++)
                {
                    Move list[256];
                    if (!legalMoves(g.b, list)) { res = g.b.isChecked(g.b.SideToMove) ? -g.b.SideToMove : 0; break; }
                    if (g.fifty >= 100 || g.repetitions() >= 3 || tooLittle(g.b)) { res = 0; break; }
                    const bool f = g.b.SideToMove == fastSide;
                    auto t0 = Clock::now();
                    const int s = f ? fast->go(g.b, g.keys, g.fifty, bm) : exact->go(g.b, g.keys, g.fifty, bm);
                    t[f] += std::chrono::duration<double>(Clock::now() - t0).count(); moves[f]++; n[f] += f ? fast->nodes : exact->s.nodes;
                    if (f) depthSum += fast->doneDepth;
                    const int ws = s * g.b.SideToMove;
                    plus = ws >= 600 ? plus + 1 : 0; minus = ws <= -600 ? minus + 1 : 0; quietDraw = std::abs(ws) <= 8 && ply > 70 ? quietDraw + 1 : 0;
                    if (plus >= 6) { res = 1; break; }
                    if (minus >= 6) { res = -1; break; }
                    if (quietDraw >= 12) { res = 0; break; }
                    g.play(bm);
                }
                if (res == 2) res = 0;
                const int fr = res * fastSide;
                (fr > 0 ? w : fr < 0 ? l : d)++;
            }
        }
        const double p = (w + 0.5 * d) / (w + d + l), sd = std::sqrt((w * (1 - p) * (1 - p) + d * (0.5 - p) * (0.5 - p) + l * p * p)) / (w + d + l);
        std::printf("fast +%d =%d -%d  score %.3f  elo %.0f +- %.0f   ms/move fast %.3f exact %.3f  nodes/move %.0f %.0f  avg depth %.1f\n", w, d, l, p, -400 * std::log10(1 / std::clamp(p, 0.001, 0.999) - 1),
                    1.96 * sd * 1600 / std::log(10) / (4 * p * (1 - p)) / 4 * 1.0, 1000 * t[1] / moves[1], 1000 * t[0] / moves[0], (double)n[1] / moves[1], (double)n[0] / moves[0], (double)depthSum / moves[1]);
        return 0;
    }

    // judge=<nodes>: reads lines "id|fen|move move ..." and prints "id move score" (seen by the side to move) from a long search after each move
    const i64 judge = std::atoll(arg(argc, argv, "judge", "0").c_str());
    if (judge)
    {
        fast->soft = judge; fast->hard = judge * 3; std::string l;
        while (std::getline(std::cin, l))
        {
            const size_t a = l.find('|'), b = l.find('|', a + 1); if (b == std::string::npos) continue;
            Game g; if (!boardFromFen(l.substr(a + 1, b - a - 1), g.b)) continue;
            std::istringstream ms(l.substr(b + 1)); std::string w;
            while (ms >> w)
            {
                const Move m = parseUciMove(g.b, w); if (m.isNull()) continue;
                Board n; n.play(g.b, m); Move list[256], bm; int score;
                if (!legalMoves(n, list)) score = n.isChecked(n.SideToMove) ? 9990 : 0;
                else { fast->newGame(); score = -fast->go(n, { g.b.ZobristHash, n.ZobristHash }, 1, bm); }
                std::printf("%s %s %d %d\n", l.substr(0, a).c_str(), w.c_str(), score, fast->doneDepth);
            }
            std::fflush(stdout);
        }
        return 0;
    }
    const int book = std::atoi(arg(argc, argv, "book", "0").c_str());
    if (book)
    {
        fast->soft = 30000; fast->hard = 100000;
        for (int n = 0; n < book; )
        {
            Game g; Move bm;
            if (!opening(g, *exact) || g.b.isChecked(g.b.SideToMove)) continue;
            fast->newGame();
            if (std::abs(fast->go(g.b, g.keys, g.fifty, bm)) > 60) continue;
            std::string f;
            for (int r = 7; r >= 0; r--) { int e = 0; for (int x = 0; x < 8; x++) { const int p = g.b.getPiece(r * 8 + x); if (!p) { e++; continue; } if (e) f += std::to_string(e); e = 0; const char* names = "PNBRQK"; const char c = names[(p >> 2) - 1]; f += (p & P::ColorMask) == P::White ? c : (char)std::tolower(c); } if (e) f += std::to_string(e); if (r) f += "/"; }
            f += g.b.SideToMove == WHITE ? " w " : " b ";
            std::string c; if (g.b.CastleFlags & WhiteKingsideRookBit) c += "K"; if (g.b.CastleFlags & WhiteQueensideRookBit) c += "Q"; if (g.b.CastleFlags & BlackKingsideRookBit) c += "k"; if (g.b.CastleFlags & BlackQueensideRookBit) c += "q";
            f += c.empty() ? "-" : c; f += " " + (g.b.EnPassant ? squareName(LSB(g.b.EnPassant)) : std::string("-")) + " 0 1";
            std::printf("%s\n", f.c_str()); n++;
        }
        return 0;
    }
    if (const int spsa = std::atoi(arg(argc, argv, "spsa", "0").c_str()))
    {
        struct Item { std::string name; double v, lo, hi, c; };
        std::vector<Item> items = { { "rfp", 75, 20, 200, 9 }, { "rfpi", 75, 0, 250, 14 }, { "razor", 250, 80, 700, 30 }, { "nmr", 3, 1.5, 6, .35 }, { "nmd", 4, 2, 10, .5 }, { "nme", 180, 60, 500, 25 }, { "lmpb", 3, 0, 10, .7 }, { "lmpm", 1, .3, 3, .13 }, { "futb", 90, 0, 300, 14 }, { "futm", 80, 20, 250, 11 },
                                    { "seeq", 45, 5, 150, 7 }, { "seec", 100, 20, 300, 13 }, { "lmrb", .7, 0, 2, .11 }, { "lmrd", 2.1, 1.2, 4, .17 }, { "hist", 6000, 1500, 20000, 900 }, { "delta", 200, 50, 500, 25 }, { "asp", 20, 5, 80, 4 }, { "lcut", 1024, -500, 3000, 180 }, { "lpv", 1024, -500, 3000, 180 },
                                    { "limp", 1024, -500, 3000, 180 }, { "lkil", 1024, -500, 3000, 180 }, { "lchk", 1024, -500, 3000, 180 }, };
        for (auto& x : items) x.v = std::clamp(fast->par[x.name], x.lo, x.hi);          // starts from the settings in pa=
        std::vector<std::string> fens; if (FILE* f = std::fopen(arg(argc, argv, "fens", "work/book.fen").c_str(), "r")) { char l[300]; while (std::fgets(l, sizeof l, f)) fens.push_back(l); std::fclose(f); }
        const int threads = std::atoi(arg(argc, argv, "threads", "4").c_str()); const i64 nodes = std::atoll(arg(argc, argv, "nodes", "3600").c_str());
        std::mutex m; std::atomic<int> k{ 0 }; const double A = 0.1 * spsa, alpha = 0.602, gamma = 0.101, rEnd = std::atof(arg(argc, argv, "rend", "0.0025").c_str());
        auto worker = [&](int id)
        {
            u64 rs = 0x1234567 + id * 0x9E3779B97F4A7C15ULL * 7919 + nodes; for (int i = 0; i < 5; i++) splitmix64(rs);
            auto a = std::make_unique<Fast>(), b = std::make_unique<Fast>(); a->setup(Tuned); b->setup(Tuned); a->soft = b->soft = nodes; a->hard = b->hard = nodes * 8;
            for (int step; (step = ++k) <= spsa; )
            {
                const double ck = std::pow((double)spsa / step, gamma), ak = std::pow((A + spsa) / (A + step), alpha);
                std::vector<double> d(items.size()); std::string fen;
                {
                    std::lock_guard<std::mutex> lock(m);
                    for (size_t i = 0; i < items.size(); i++) { d[i] = (splitmix64(rs) & 1 ? 1 : -1) * items[i].c * ck; a->par[items[i].name] = std::clamp(items[i].v + d[i], items[i].lo, items[i].hi); b->par[items[i].name] = std::clamp(items[i].v - d[i], items[i].lo, items[i].hi); }
                    fen = fens[splitmix64(rs) % fens.size()];
                }
                a->setup(); b->setup();
                int sum = 0; Move bm;
                for (int sw = 0; sw < 2; sw++)
                {
                    Game g; g.start(); boardFromFen(fen, g.b); g.keys.assign(1, g.b.ZobristHash); g.fifty = 0; a->newGame(); b->newGame();
                    int plus = 0, minus = 0, even = 0, res = 0;
                    for (int ply = 0; ply < 300; ply++)
                    {
                        Move list[256]; if (!legalMoves(g.b, list)) { res = g.b.isChecked(g.b.SideToMove) ? -g.b.SideToMove : 0; break; }
                        if (g.fifty >= 100 || g.repetitions() >= 3 || tooLittle(g.b)) break;
                        Fast& f = (g.b.SideToMove == WHITE) == (sw == 0) ? *a : *b;
                        const int ws = f.go(g.b, g.keys, g.fifty, bm) * g.b.SideToMove;
                        plus = ws >= 600 ? plus + 1 : 0; minus = ws <= -600 ? minus + 1 : 0; even = std::abs(ws) <= 8 && ply > 60 ? even + 1 : 0;
                        if (plus >= 5) { res = 1; break; } if (minus >= 5) { res = -1; break; } if (even >= 10 || (g.fifty >= 50 && std::abs(ws) < 250)) break;
                        g.play(bm);
                    }
                    sum += sw == 0 ? res : -res;
                }
                std::lock_guard<std::mutex> lock(m);
                for (size_t i = 0; i < items.size(); i++) items[i].v = std::clamp(items[i].v + rEnd * ak / (ck * ck) * sum * d[i], items[i].lo, items[i].hi);
                if (step % std::max(1, spsa / 10) == 0) { std::printf("%d ", step); for (auto& x : items) std::printf("%s=%.4g,", x.name.c_str(), x.v); std::printf("\n"); std::fflush(stdout); }
            }
        };
        std::vector<std::thread> pool; for (int i = 0; i < threads; i++) pool.emplace_back(worker, i); for (auto& t : pool) t.join();
        return 0;
    }
    // tune=<pairs> pa="name=value,.." pb="..": two settings of the selective search against each other at equal nodes
    if (const int tune = std::atoi(arg(argc, argv, "tune", "0").c_str()))
    {
        auto other = std::make_unique<Fast>(); other->setup(Tuned); other->setup(arg(argc, argv, "pb", "")); other->soft = std::atoll(arg(argc, argv, "nodesb", arg(argc, argv, "nodes", "3600").c_str()).c_str()); other->hard = other->soft * 8;
        Fast* side[2] = { fast.get(), other.get() };
        double t[2] = {}; i64 mv[2] = {}, nd[2] = {}; int penta[5] = {};
        for (int pair = 0; pair < tune; pair++)
        {
            Game start; Move bm; Exact op; op.depth = 3;
            do { while (!opening(start, op)) {} op.depth = 3; } while (std::abs(op.go(start.b, start.keys, start.fifty, bm)) > 120);
            int sum = 0;
            for (int sw = 0; sw < 2; sw++)
            {
                Game g = start; side[0]->newGame(); side[1]->newGame();
                int plus = 0, minus = 0, even = 0, res = 0;
                for (int ply = 0; ply < 300; ply++)
                {
                    Move list[256];
                    if (!legalMoves(g.b, list)) { res = g.b.isChecked(g.b.SideToMove) ? -g.b.SideToMove : 0; break; }
                    if (g.fifty >= 100 || g.repetitions() >= 3 || tooLittle(g.b)) break;
                    const int who = (g.b.SideToMove == WHITE) == (sw == 0) ? 0 : 1;
                    auto t0 = Clock::now();
                    const int s = side[who]->go(g.b, g.keys, g.fifty, bm), ws = s * g.b.SideToMove;
                    t[who] += std::chrono::duration<double>(Clock::now() - t0).count(); mv[who]++; nd[who] += side[who]->nodes;
                    plus = ws >= 600 ? plus + 1 : 0; minus = ws <= -600 ? minus + 1 : 0; even = std::abs(ws) <= 8 && ply > 70 ? even + 1 : 0;
                    if (plus >= 6) { res = 1; break; }
                    if (minus >= 6) { res = -1; break; }
                    if (even >= 12) break;
                    g.play(bm);
                }
                sum += sw == 0 ? res : -res;
            }
            penta[sum + 2]++;
        }
        std::printf("PENTA %d %d %d %d %d  %.4f %.4f ms/move  %.0f %.0f nodes/move\n", penta[0], penta[1], penta[2], penta[3], penta[4], 1000 * t[0] / mv[0], 1000 * t[1] / mv[1], (double)nd[0] / mv[0], (double)nd[1] / mv[1]);
        return 0;
    }
    const std::string out = arg(argc, argv, "out", "");
    const double seconds = std::atof(arg(argc, argv, "seconds", "10").c_str());
    FILE* file = out.empty() ? nullptr : std::fopen((out + ".tmp").c_str(), "wb");
    const auto t0 = Clock::now();
    const double branch = std::atof(arg(argc, argv, "branch", "0").c_str());
    // leaf=<probability per game position> leaves=<positions taken from the tree> leafdepth=<depth>: positions for which the exact search asks the network
    const double leafProb = std::atof(arg(argc, argv, "leaf", "0.4").c_str()); const int leaves = std::atoi(arg(argc, argv, "leaves", "5").c_str()), leafDepth = std::atoi(arg(argc, argv, "leafdepth", "4").c_str());
    const i64 leafNodes = std::atoll(arg(argc, argv, "leafnodes", "1200").c_str());
    const double sibProb = std::atof(arg(argc, argv, "sib", "0.35").c_str()); const i64 sibNodes = std::atoll(arg(argc, argv, "sibnodes", "900").c_str());
    const int sibBest = std::atoi(arg(argc, argv, "sibbest", "4").c_str()), sibRandom = std::atoi(arg(argc, argv, "sibrandom", "1").c_str());
    // groups=<n>: instead of games a check set of groups of siblings, as records (game: number of the group)
    const int groups = std::atoi(arg(argc, argv, "groups", "0").c_str()); int group = 0; i64 sibCount = 0, sibGroups = 0;
    i64 leafCount = 0, leafTried = 0;
    i64 side = 0, searches = 0;
    i64 games = 0, positions = 0, all = 0, dropped = 0, results[3] = {}, depthSum = 0;
    std::vector<uint16_t> ply, wrong; std::vector<u8> counts;
    i64 bounds = 0;
    while (groups ? group < groups : cpuTime() < seconds)
    {
        Game g;
        if (!opening(g, *exact)) continue;
        fast->newGame();
        Header h; packBoard(g.b, h);
        ply.clear(); wrong.clear(); counts.clear();
        int plus = 0, minus = 0, quietDraw = 0, res = 2; i64 rec = 0; bool drop = false;
        for (int n = 0; ; n++)
        {
            Move list[256], bm;
            if (!legalMoves(g.b, list)) { res = g.b.isChecked(g.b.SideToMove) ? -g.b.SideToMove : 0; break; }
            if (n >= 330 || g.fifty >= 100 || g.repetitions() >= 3 || tooLittle(g.b)) { res = 0; break; }
            const int s = useFast ? fast->go(g.b, g.keys, g.fifty, bm) : exact->go(g.b, g.keys, g.fifty, bm);
            depthSum += fast->doneDepth;
            if (n == 0 && std::abs(s) > 250) { drop = true; break; }
            const int ws = s * g.b.SideToMove;
            plus = ws >= 1000 ? plus + 1 : 0; minus = ws <= -1000 ? minus + 1 : 0; quietDraw = std::abs(ws) <= 8 && n >= 70 ? quietDraw + 1 : 0;
            if (n >= 40 && g.fifty >= 50 && std::abs(s) < 250) { res = 0; }           // no progress for 50 plies: a draw
            if (bm.isQuiet() && bm.flags < 32 && std::abs(s) < 2500 && !g.b.isChecked(g.b.SideToMove)) rec++;
            {
                uint16_t w[4]; const int c = std::abs(s) < 800 ? refuted(*fast, g.b, bm, s, w, 4) : 0;
                counts.push_back((u8)c); wrong.insert(wrong.end(), w, w + c); bounds += c;
            }
            ply.push_back(packMove(bm)); ply.push_back((uint16_t)(int16_t)s);
#ifdef TOOL_SAMPLER
            if (leafProb > 0 && std::abs(s) < 1000 && rnd01() < leafProb)
            {
                Move ignored; const int normal = exact->depth;
                leafSampler.on = true; leafSampler.seen = 0; leafSampler.want = leaves; leafSampler.rng = rnd();
                exact->depth = leafDepth; exact->go(g.b, g.keys, g.fifty, ignored); exact->depth = normal;
                leafSampler.on = false;
                const int taken = (int)std::min<u64>(leafSampler.seen, leaves);
                for (int k = 0; k < taken; k++)
                {
                    Board v = sampledBoard[k];
                    if (!sampledMove[k].isNull()) { Board a; if (!a.playWithoutHash(v, sampledMove[k])) continue; v = a; }
                    leafTried++;
                    v.updateEval(); v.updateHash();
                    Move list2[256], reply;
                    if (v.isChecked(v.SideToMove) || tooLittle(v) || !legalMoves(v, list2)) continue;
                    const i64 full = fast->soft;                            // first a very short search: if a capture is best there, the position is no use
                    fast->soft = 50; fast->go(v, { v.ZobristHash }, 0, reply); fast->soft = full;
                    if (reply.isNull() || !reply.isQuiet()) continue;
                    if (leafNodes) fast->soft = leafNodes;
                    const int t = fast->go(v, { v.ZobristHash }, 0, reply); fast->soft = full;
                    if (reply.isNull() || !reply.isQuiet() || reply.flags >= 32 || std::abs(t) >= 1500) continue;
                    Header q; packBoard(v, q); q.result = 3; q.plies = 1; q.startPly = 0xB000;
                    const uint16_t d[3] = { packMove(reply), (uint16_t)(int16_t)t, 0 };
                    q.stm |= 2;                    // (marks a position from the tree)
                    if (file) { std::fwrite(&q, sizeof q, 1, file); std::fwrite(d, 2, 3, file); }
                    leafCount++;
                }
            }
#endif
            if (groups)
            {
                if (n >= 4 && std::abs(s) < 800 && rnd01() < 0.1 && group < groups)
                {
                    std::vector<Rec> rs;
                    siblings(g, sibBest, sibRandom, sibNodes, [&](const Board& c, const Move&, int t) { Rec r; data::pack(c, r); r.score = (int16_t)t; r.target = (uint16_t)std::lround(65535 / (1 + std::exp(-t / 163.0))); r.result = 3; r.src = 1; r.game = (uint16_t)group; rs.push_back(r); });
                    if (rs.size() >= 3) { std::fwrite(rs.data(), sizeof(Rec), rs.size(), file); group++; sibCount += rs.size(); }
                }
            }
            else if (sibProb > 0 && std::abs(s) < 1000 && rnd01() < sibProb)
            {
                sibGroups++;
                siblings(g, sibBest, sibRandom, sibNodes, [&](const Board& c, const Move& reply, int t)
                {
                    Header q; packBoard(c, q); q.result = 3; q.plies = 1; q.startPly = 0xB000;
                    const uint16_t d[3] = { packMove(reply), (uint16_t)(int16_t)t, 0 };
                    if (file) { std::fwrite(&q, sizeof q, 1, file); std::fwrite(d, 2, 3, file); }
                    sibCount++;
                });
            }
            // side branches: the side to move plays any legal move instead, the other side answers with its best one, and so on.
            // That is what most leaves of a full-width search look like. Only their scores are used (result 3: none)
            if (branch > 0 && useFast && std::abs(s) < 1200 && rnd01() < branch)
            {
                Game v = g;
                for (int k = 0; k < 3; k++)
                {
                    const int c = legalMoves(v.b, list);
                    if (!c) break;
                    const Move r = list[rnd() % c];
                    v.play(r);
                    if (!legalMoves(v.b, list) || v.fifty >= 100 || v.repetitions() >= 2 || tooLittle(v.b)) break;
                    Move reply;
                    const int t = fast->go(v.b, v.keys, v.fifty, reply);
                    searches++;
                    if (reply.isNull()) break;
                    if (reply.isQuiet() && reply.flags < 32 && std::abs(t) < 1500 && !v.b.isChecked(v.b.SideToMove))
                    {
                        Header q; packBoard(v.b, q);
                        q.result = 3; q.plies = 1; q.startPly = 0xB000;
                        uint16_t d[7] = { packMove(reply), (uint16_t)(int16_t)t };
                        const int c = std::abs(t) < 800 ? refuted(*fast, v.b, reply, t, d + 3, 4) : 0;
                        d[2] = (uint16_t)c; bounds += c;
                        if (file) { std::fwrite(&q, sizeof q, 1, file); std::fwrite(d, 2, 3 + c, file); }
                        side++;
                    }
                    if (std::abs(t) > 700 || (rnd() & 1)) break;
                    v.play(reply);
                }
            }
            if (plus >= 5) { res = 1; break; }
            if (minus >= 5) { res = -1; break; }
            if (quietDraw >= 12 || res == 0) { res = 0; break; }
            g.play(bm);
        }
        if (groups) continue;
        if (drop || ply.empty()) { dropped++; continue; }
        h.result = (u8)(res + 1); h.plies = (uint16_t)(ply.size() / 2);
        h.startPly = 0xB000;                    // marks the format with refuted moves
        if (counts.size() & 1) counts.push_back(0);
        if (file) { std::fwrite(&h, sizeof h, 1, file); std::fwrite(ply.data(), 2, ply.size(), file); std::fwrite(counts.data(), 1, counts.size(), file); std::fwrite(wrong.data(), 2, wrong.size(), file); }
        games++; positions += rec; all += ply.size() / 2; results[res + 1]++;
    }
    const double sec = cpuTime(); (void)t0;
    if (file) { std::fclose(file); std::rename((out + ".tmp").c_str(), out.c_str()); }
    if (sibCount) std::printf("siblings %lld in %lld groups  ", (long long)sibCount, (long long)(groups ? group : sibGroups));
    std::printf("%s games %lld dropped %lld plies %lld recorded %lld + %lld, refuted %lld, leaves %lld of %lld, in %.1f s: %.0f recorded/s  (w %lld d %lld b %lld)  avg depth %.2f\n", out.c_str(), (long long)games, (long long)dropped, (long long)all, (long long)positions, (long long)side, (long long)bounds, (long long)leafCount, (long long)leafTried, sec,
                (positions + side + leafCount + sibCount) / sec, (long long)results[2], (long long)results[1], (long long)results[0], all ? (double)depthSum / all : 0.0);
    return 0;
}
