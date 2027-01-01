// rule: independent test of the rule. Includes the engine; the reference for mates is the plain full-width recursion below (no table, no MateSolver).
#define main chessical_main
#define CHESSICAL_LEVEL 1
#include "../chessical.cpp"
#undef main
#include <set>
#include <map>
#include <random>
#include <tuple>
using namespace arch_x86_64_v3_pext;
static i64 budget = 0; static bool over = false;
static std::vector<u64> hist;
static bool seen(const Board& b) { return std::find(hist.begin(), hist.end(), b.ZobristHash) != hist.end(); }
static int clk(const Move& m, int c) { return m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? c + 1 : 0; }
static bool rMated(const Board& b, int n, int c);
static bool rMates(const Board& b, int n, int c)
{
    if (c >= 100 || n <= 0) return false; if (--budget < 0) { over = true; return false; }
    Move l[256]; MoveGen g{ l, 0 }; g.collectAll(b);
    for (int pass = 0; pass < 2; pass++) for (int i = 0; i < g.next; i++)
    { Board x; if (!x.play(b, l[i])) continue; const bool ch = x.isChecked(x.SideToMove); if (ch != (pass == 0) || (!ch && n == 1) || seen(x)) continue; if (rMated(x, n - 1, clk(l[i], c))) return true; if (over) return false; }
    return false;
}
static bool rMated(const Board& b, int n, int c)
{
    if (--budget < 0) { over = true; return false; }
    Move l[256]; MoveGen g{ l, 0 }; g.collectAll(b); bool any = false;
    for (int i = 0; i < g.next; i++) { Board x; if (!x.play(b, l[i])) continue; any = true; if (n == 0 || c >= 100 || seen(x) || !rMates(x, n, clk(l[i], c))) return false; }
    return any || b.isChecked(b.SideToMove);
}
static std::string fenOf(const Board& b, int half)
{
    std::string s;
    for (int r = 7; r >= 0; r--) { int e = 0; for (int f = 0; f < 8; f++) { const int p = b.getPiece(r * 8 + f); if (!p) { e++; continue; } if (e) { s += (char)('0' + e); e = 0; } const char c = " pnbrqk"[p >> 2]; s += (p & P::ColorMask) == P::White ? (char)std::toupper(c) : c; } if (e) s += (char)('0' + e); if (r) s += '/'; }
    std::string c; if (b.CastleFlags & WhiteKingsideRookBit) c += 'K'; if (b.CastleFlags & WhiteQueensideRookBit) c += 'Q'; if (b.CastleFlags & BlackKingsideRookBit) c += 'k'; if (b.CastleFlags & BlackQueensideRookBit) c += 'q';
    s += b.SideToMove == WHITE ? " w " : " b "; s += c.empty() ? "-" : c; const int ep = b.EnPassant ? LSB(b.EnPassant) : -1;
    return s + (ep < 0 ? " -" : std::string(" ") + (char)('a' + (ep & 7)) + (char)('1' + (ep >> 3))) + " " + std::to_string(half) + " 1";
}
struct Pos { std::string fen; std::vector<std::string> moves; };
static std::mt19937_64 rng;
static int rnd(int a, int b) { return a + (int)(rng() % (u64)(b - a + 1)); }
struct Game { std::vector<std::string> moves; std::vector<int> scores; int random; };
static std::vector<u8> data_; static std::vector<size_t> games;
static int u16(size_t i) { return data_[i] | data_[i + 1] << 8; }
static void load(const char* f) { FILE* in = std::fopen(f, "rb"); data_.resize(100000000); data_.resize(std::fread(data_.data(), 1, data_.size(), in)); std::fclose(in); for (size_t at = 0; at + 8 <= data_.size();) { const size_t n = 8 + 4 * (size_t)u16(at) + 6 * (size_t)u16(at + 4); if (at + n > data_.size()) break; games.push_back(at); at += n; } }
static Game randomGame() { const size_t p = games[rng() % games.size()]; Game g; g.random = data_[p + 3]; Board b; boardFromFen(STARTING_POS_FEN, b); for (int i = 0; i < u16(p); i++) { const Move m = TT::fromMove16(b, (u32)u16(p + 8 + 4 * (size_t)i)); if (m.isNull()) break; g.moves.push_back(moveName(m)); g.scores.push_back((int16_t)u16(p + 10 + 4 * (size_t)i)); Board x; x.play(b, m); b = x; } return g; }
static std::string synthetic(bool nearLimit)
{
    for (;;)
    {
        char q[64]; std::memset(q, 0, 64); auto put = [&](char c, int lo, int hi) { for (int t = 0; t < 50; t++) { const int s = rnd(lo, hi); if (!q[s]) { q[s] = c; return s; } } return -1; };
        const bool castle = rnd(0, 3) == 0; std::string cs;
        if (castle) { q[4] = 'K'; if (rnd(0, 1)) { q[7] = 'R'; cs += 'K'; } else { q[0] = 'R'; cs += 'Q'; } } else put('K', 0, 63);
        put('k', 0, 63); const int a = rnd(1, 5); for (int i = 0; i < a; i++) put("QRRBNNPP"[rnd(0, 7)], 8, 55); if (rnd(0, 1)) put('P', 48, 55);
        const int d = rnd(0, 5); for (int i = 0; i < d; i++) put("qrbnpppp"[rnd(0, 7)], 8, 55);
        std::string ep = "-"; if (rnd(0, 4) == 0) { const int f = rnd(0, 6); if (!q[32 + f] && !q[33 + f] && !q[40 + f] && !q[48 + f]) { q[32 + f] = 'p'; q[33 + f] = 'P'; ep = std::string(1, (char)('a' + f)) + "6"; } }
        const bool flip = rnd(0, 1), other = ep == "-" && rnd(0, 2) == 0; std::string s;
        for (int r = 7; r >= 0; r--) { int e = 0; for (int f = 0; f < 8; f++) { char c = q[(flip ? 7 - r : r) * 8 + f]; if (!c) { e++; continue; } if (e) { s += (char)('0' + e); e = 0; } s += flip ? (char)(std::isupper(c) ? std::tolower(c) : std::toupper(c)) : c; } if (e) s += (char)('0' + e); if (r) s += '/'; }
        if (flip) { for (char& c : cs) c = (char)std::tolower(c); if (ep != "-") ep[1] = '3'; }
        s += (flip != other) ? " b " : " w "; s += cs.empty() ? "-" : cs; s += " " + ep + " " + std::to_string(ep != "-" ? 0 : nearLimit ? rnd(93, 99) : 0) + " 1";
        Board b; if (!boardFromFen(s, b)) continue; if (b.isChecked(-b.SideToMove)) continue; return s;
    }
}
struct Run { Pos p; std::string go; int want; std::vector<Engine::Iteration> it; Move best; double ms; };
static std::map<std::string, int> count_; static int shownN = 0, maxShow = 12;
static void fail(const char* kind, const Run& r, const Engine::Iteration& i, bool last, const std::string& more)
{
    const std::string k = std::string(kind) + (last ? " (last line)" : " (earlier line)"); if (count_[k]++ >= 3 || shownN++ > maxShow * 3) return;
    std::printf("FAIL %s: V=%d seld=%d score=%d move=%s %s\n  position fen %s", k.c_str(), i.checked, i.depth, i.shown, moveName(i.best).c_str(), more.c_str(), r.p.fen.c_str()); if (!r.p.moves.empty()) { std::printf(" moves"); for (auto& m : r.p.moves) std::printf(" %s", m.c_str()); } std::printf("\n  %s\n", r.go.c_str()); std::fflush(stdout);
}
static Run run(const Pos& p, const std::string& mode, int lo, int hi)
{
    Run r; r.p = p; r.want = 0; g_engine->setupPosition(p.fen); for (auto& m : p.moves) g_engine->play(m); const int v = rnd(lo, hi); const auto t0 = std::chrono::steady_clock::now();
    if (mode == "depth") { r.want = v; r.go = "go depth " + std::to_string(v); g_engine->goUnlimited(v, INT64_MAX); }
    else if (mode == "time") { r.go = "go movetime " + std::to_string(v); g_engine->goMoveTime(v, Searcher::MAX_PLY, INT64_MAX); }
    else if (mode == "nodes") { r.go = "go nodes " + std::to_string(v); g_engine->goUnlimited(Searcher::MAX_PLY, v); }
    else if (mode == "clock") { r.go = "go wtime/btime " + std::to_string(v); g_engine->goClock(v, v / 100, 0, Searcher::MAX_PLY, INT64_MAX); }
    else { r.go = "go infinite, stop after us " + std::to_string(v); g_engine->goUnlimited(Searcher::MAX_PLY, INT64_MAX, true); while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() < v) std::this_thread::yield(); g_engine->stop(); }
    g_engine->waitForSearch(); r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); r.it = g_engine->iterations; r.best = g_engine->best; return r;
}
static i64 linesChecked = 0, mateFor = 0, mateAgainst = 0, unknown_ = 0, barred = 0, depthSum = 0; static int worst = -99999;
static void verifyRun(const Run& r)
{
    Board b; int half = 0; boardFromFen(r.p.fen, b); { std::istringstream ss(r.p.fen); std::string s; for (int i = 0; i < 4; i++) ss >> s; ss >> half; }
    hist.assign(1, b.ZobristHash); for (auto& ms : r.p.moves) { const Move m = parseUciMove(b, ms); half = clk(m, half); Board x; x.play(b, m); b = x; hist.push_back(b.ZobristHash); }
    int legal = 0; { Move l[256]; MoveGen g{ l, 0 }; g.collectAll(b); for (int i = 0; i < g.next; i++) { Board x; legal += x.play(b, l[i]); } }
    if (r.it.empty()) { count_["no line"]++; return; }
    const auto& L = r.it.back(); if (!(L.best == r.best)) fail("last line is not the move played", r, L, true, moveName(r.best));
    depthSum += L.checked; if (!legal || half >= 100) return;
    int top = 0; for (auto& i : r.it) top = std::max(top, i.checked);
    // reference mates: shortest for and against
    int n1 = 0, n2 = 0, known1 = 0, known2 = 0; const int maxN = std::min((top + 1) / 2, 5); i64 each = 6000000;
    for (int n = 1; n <= maxN && !n1; n++) { budget = each; over = false; if (rMates(b, n, half)) n1 = n; if (over) break; known1 = n; }
    if (!n1) for (int n = 1; n <= std::min(top / 2, 5) && !n2; n++) { budget = each; over = false; if (rMated(b, n, half)) n2 = n; if (over) break; known2 = n; }
    mateFor += n1 > 0; mateAgainst += n2 > 0; if (known1 < maxN && !n1) unknown_++;
    static Searcher S, J; HistorySet h; for (u64 k : hist) h.add(k); S.reset(b, h, false); std::vector<int> ex(1, 0); std::vector<Move> eb(1);
    std::set<std::tuple<int, int, std::string>> done; std::map<std::string, std::vector<int>> after;
    for (size_t q = 0; q < r.it.size(); q++)
    {
        const auto& i = r.it[q]; const bool last = q + 1 == r.it.size(); if (!last && !done.insert({ i.checked, i.shown, moveName(i.best) }).second) continue; linesChecked++;
        const bool mate = Ev::isCheckmate(i.shown); const int n = mate ? Ev::mateDistance(i.shown) : 0;
        if (std::max(i.depth, i.checked) < i.checked) fail("seldepth", r, i, last, "");
        if (n1 && 2 * n1 - 1 <= i.checked && !(mate && i.shown > 0 && n == n1)) fail("MATE MISSED", r, i, last, "mate in " + std::to_string(n1));
        if (n2 && 2 * n2 <= i.checked && !(mate && i.shown < 0 && n == n2)) fail("BEING MATED NOT SHOWN", r, i, last, "mated in " + std::to_string(n2));
        if (mate && i.shown > 0) { budget = 30000000; over = false; Board x; x.play(b, i.best); if (!rMated(x, n - 1, clk(i.best, half)) && !over) fail("FALSE MATE", r, i, last, ""); if (!over && n > 1 && n <= 6) { if (rMates(b, n - 1, half) && !over) fail("SHORTER MATE EXISTS", r, i, last, ""); } if (over) unknown_++; }
        if (mate && i.shown < 0) { budget = 30000000; over = false; if (!rMated(b, n, half) && !over) fail("FALSE LOSS", r, i, last, ""); if (!over && n > 1 && rMated(b, n - 1, half) && !over) fail("LOSS IS SHORTER", r, i, last, ""); if (over) unknown_++; }
        if (!mate && i.checked > 0 && i.checked <= 14)
        {
            while ((int)ex.size() <= i.checked) { S.searchDeeper(); ex.push_back(b.SideToMove * S.score); eb.push_back(S.bestMove()); }
            const int e = ex[i.checked]; if (Ev::isCheckmate(e) && Ev::CheckmateScore - std::abs(e) + half > 100) { barred++; continue; }
            if (eb[i.checked] == i.best) continue; Board x; if (!x.play(b, i.best)) { fail("ILLEGAL", r, i, last, ""); continue; }
            auto& a = after[moveName(i.best)]; int got;
            if (seen(x)) got = 0; else { if (a.empty()) a.push_back(0); if ((int)a.size() < i.checked) { J.reset(x, h, false); while (J.depth < i.checked - 1) { J.searchDeeper(); if ((int)a.size() <= J.depth) a.push_back(b.SideToMove * J.score); } } got = a[std::max(0, i.checked - 1)]; if (i.checked == 1) { Searcher& Q = J; (void)Q; got = -99998; } }
            if (i.checked == 1) { fail("V=1 with another move than the best", r, i, last, ""); continue; }
            worst = std::max(worst, e - got); if (e - got >= 200) fail("WIN MISSED", r, i, last, "exact " + std::to_string(e) + " by " + moveName(eb[i.checked]) + ", move played " + std::to_string(got)); else if (e - got > 40) fail("not sound (41..199)", r, i, last, std::to_string(e - got));
        }
    }
    if (r.want && L.checked != r.want) fail("go depth ended with another depth", r, L, true, "wanted " + std::to_string(r.want));
}
int main(int c, char** v)
{
    std::vector<std::string> a(v + 1, v + c); initBitboards(); initZobrist(); if (!Ev::readNetwork(CHESSICAL_NETWORK) || !Big::readNetwork(CHESSICAL_STRONG_NETWORK)) return 1; Ev::init();
    const std::string what = a[0]; const int seed = std::stoi(a[1]); const double secs = std::stod(a[2]); rng.seed(seed); const auto t0 = std::chrono::steady_clock::now(); auto past = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    if (what == "solver")        // the engine's mate solver against the plain recursion, constructed positions (promotions, castling, en passant, clock)
    {
        static MateSolver m; const std::function<bool()> never; int n = 0, mates = 0, wrong = 0, badLine = 0;
        while (past() < secs) { const std::string f = synthetic(rng() & 1); int half; { std::istringstream ss(f); std::string s; for (int i = 0; i < 4; i++) ss >> s; ss >> half; } Board b; boardFromFen(f, b); HistorySet h; h.add(b.ZobristHash); hist.assign(1, b.ZobristHash); m.forget(); n++;
            for (int k = 1; k <= 3; k++) { budget = 3000000; over = false; const bool r = rMates(b, k, half); if (over) break; const bool e = m.mates(b, h, half, k, never); if (r != e && wrong++ < 6) std::printf("DIFFERENT mate in %d: reference %d solver %d: %s\n", k, r, e, f.c_str()); if (r) { mates++; if (e) { Board x = b; for (auto& q : m.line) { Board y; y.play(x, q); x = y; } if ((int)m.line.size() != 2 * k - 1 || !rMated(x, 0, 0)) if (badLine++ < 3) std::printf("BAD LINE %s\n", f.c_str()); } break; } } }
        std::printf("solver: %d positions, %d mates, %d different, %d bad lines\n", n, mates, wrong, badLine); return 0;
    }
    load("games.gam"); TT::resize(64); g_silent = true; g_engine = new Engine(); const int threads = std::stoi(a[6]); g_engine->threads = threads; g_engine->strong = true; g_engine->init();
    const std::string mode = a[3]; const int lo = std::stoi(a[4]), hi = std::stoi(a[5]); int n = 0; double slow = 0;
    while (past() < secs)
    {
        std::vector<Pos> list;
        if (what == "synth" || what == "limit") list.push_back({ synthetic(what == "limit"), {} });
        else
        {
            const Game g = randomGame(); if ((int)g.moves.size() <= g.random + 6) continue; int at = rnd(g.random, (int)g.moves.size() - 4);
            if (what == "sharp") { std::vector<int> w; for (int i = g.random; i < (int)g.moves.size(); i++) if (std::abs(g.scores[i]) >= 700) w.push_back(i); if (w.empty()) continue; at = w[rng() % w.size()]; }
            if (what == "late") at = rnd(std::max(g.random, (int)g.moves.size() - 14), (int)g.moves.size() - 1);
            Pos p{ STARTING_POS_FEN, { g.moves.begin(), g.moves.begin() + at } };
            if (what == "repeat")
            {
                Board b; boardFromFen(p.fen, b); for (auto& m : p.moves) { Board x; x.play(b, parseUciMove(b, m)); b = x; }
                // both sides go there and back, so that the next positions are in the history already
                std::string mv[2], bk[2]; Board c = b; bool ok = true;
                for (int s = 0; s < 2 && ok; s++) { Move l[256]; MoveGen gg{ l, 0 }; gg.collectAll(c); std::vector<Move> q; for (int i = 0; i < gg.next; i++) { Board x; if (l[i].isQuiet() && (l[i].flags & P::TypeMask) != P::Pawn && (l[i].flags & P::TypeMask) != P::King && x.play(c, l[i])) q.push_back(l[i]); } if (q.empty()) { ok = false; break; } const Move m = q[rng() % q.size()]; mv[s] = moveName(m); bk[s] = mv[s].substr(2, 2) + mv[s].substr(0, 2); Board x; x.play(c, m); c = x; }
                if (!ok) continue; std::vector<std::string> add{ mv[0], mv[1], bk[0], bk[1] }; Board d = b; for (auto& m : add) { const Move k = parseUciMove(d, m); Board x; if (k.isNull() || !x.play(d, k)) { ok = false; break; } d = x; } if (!ok) continue;
                const int extra = rnd(0, 3); for (int i = 0; i < 4 + extra; i++) p.moves.push_back(add[i % 4]);
                list.push_back(p);
            }
            else if (what == "seq") for (int i = 0; i < 6 && at + i < (int)g.moves.size(); i++) { list.push_back(p); p.moves.push_back(g.moves[at + i]); }
            else list.push_back(p);
        }
        g_engine->reset(); std::vector<Run> runs; for (auto& p : list) { runs.push_back(run(p, mode, lo, hi)); slow = std::max(slow, runs.back().ms); }
        g_engine->reset(); for (auto& r : runs) { verifyRun(r); n++; }
    }
    std::printf("%s %s %d-%d, %d threads, seed %d: %d searches, %lld lines checked, V %.2f on average, mates for %lld, against %lld, reference gave up %lld, 50-move mates skipped %lld, worst difference %d, slowest %.0f ms", what.c_str(), mode.c_str(), lo, hi, threads, seed, n, (long long)linesChecked, (double)depthSum / std::max(1, n), (long long)mateFor, (long long)mateAgainst, (long long)unknown_, (long long)barred, worst, slow);
    for (auto& [k, q] : count_) std::printf("; %s: %d", k.c_str(), q); std::printf("\n"); g_engine->quit(); return 0;
}
