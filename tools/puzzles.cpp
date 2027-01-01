// puzzles: does the engine find every mate and every win of material within the depth? CPU only, Windows and Linux.
//
//   g++ -std=c++20 -O2 -DNDEBUG -DCHESSICAL_DEV -pthread puzzles.cpp -o puzzles        (Windows: add -static)
//
// Every search for puzzles ends after 50 seconds (environment variable PUZZLE_SECONDS).
//   puzzles mates <a.gam> <out> <moves at most> <positions> <seed> [score at least] [moves at least]   positions of games in which the side to move mates by force. The engine's
//             solver finds them. Up to mate in 4 a second one, as simple as possible, has to give the same answer
//   puzzles wins <a.gam> <out> <depth at most> <positions> <seed> [depth at least] [pieces at most]      positions in which a full minimax search (exact mode) wins at least 200 centipawns that a
//             search of one ply doesn't see, and the first depth that sees it (and all later ones, too)
//   puzzles solver <a.gam> <moves at most> <positions> <seed> [score at least]    the engine's fast solver against the simple one: is the answer always the same?
//   puzzles test <file> <Exact, Strong or Net> [extra plies] [every] [first]    (Net: strong mode with its safety net, as 'go depth' runs it. every: one puzzle of so many)
//             Net@100, Strong@100: 100 milliseconds for each instead of a depth, Net#5000: 5000 nodes. Net then also counts the puzzles that the depth shown is enough for: all of
//             them have to be solved. PUZZLE_THREADS: so many threads. every puzzle is searched to the depth it needs (mate in n: 2n - 1 plies)
//             and not deeper. Mates: is the mate found, with the right number of moves? Wins: is the move chosen as good as the best one for the full search?
// A puzzle file has one position per line: m or w, depth, moves (mates) or centipawns (wins), FEN
#define main chessical_main
#define CHESSICAL_LEVEL 1
#include "../chessical.cpp"
#undef main
#include <map>
#include <random>
using namespace arch_x86_64_v3_pext;

// ---- the solver everything is compared with: as simple as possible
static bool mated(const Board& b, bool check, int n);
//can the side to move mate in n moves at most?
static bool mates(const Board& b, int n)
{
    Move list[256]; MoveGen g{ list, 0 }; g.collectAll(b);
    for (int pass = 0; pass < 2; pass++)                    // (checks first: that only changes the order)
        for (int i = 0; i < g.next; i++)
        {
            Board x; if (!x.play(b, list[i])) continue;
            const bool check = x.isChecked(x.SideToMove);
            if (check == (pass == 0) && (check || n > 1) && mated(x, check, n - 1)) return true;
        }
    return false;
}
//is the side to move mated, or will it be in n more moves of the other side whatever it does?
static bool mated(const Board& b, bool check, int n)
{
    Move list[256]; MoveGen g{ list, 0 }; g.collectAll(b); bool any = false;
    for (int i = 0; i < g.next; i++) { Board x; if (!x.play(b, list[i])) continue; any = true; if (n == 0 || !mates(x, n)) return false; }
    return any || check;
}

static std::string fenOf(const Board& b)
{
    std::string s;
    for (int r = 7; r >= 0; r--)
    {
        int empty = 0;
        for (int f = 0; f < 8; f++)
        {
            const int p = b.getPiece(r * 8 + f);
            if (!p) { empty++; continue; }
            if (empty) { s += (char)('0' + empty); empty = 0; }
            const char c = " pnbrqk"[p >> 2]; s += (p & P::ColorMask) == P::White ? (char)std::toupper(c) : c;
        }
        if (empty) s += (char)('0' + empty);
        if (r) s += '/';
    }
    std::string c; if (b.CastleFlags & WhiteKingsideRookBit) c += 'K'; if (b.CastleFlags & WhiteQueensideRookBit) c += 'Q'; if (b.CastleFlags & BlackKingsideRookBit) c += 'k'; if (b.CastleFlags & BlackQueensideRookBit) c += 'q';
    s += b.SideToMove == WHITE ? " w " : " b "; s += c.empty() ? "-" : c;
    const int ep = b.EnPassant ? LSB(b.EnPassant) : -1;
    return s + (ep < 0 ? " -" : std::string(" ") + (char)('a' + (ep & 7)) + (char)('1' + (ep >> 3))) + " 0 1";
}

struct Found { int score = 0; Move move; int depth = 0; };                 // seen by the side to move
static Found withNet(const std::string& fen, int depth, int ms, i64 nodes)
{
    g_engine->reset(); g_engine->setupPosition(fen); if (ms) g_engine->goMoveTime(ms, Searcher::MAX_PLY, INT64_MAX); else if (nodes) g_engine->goUnlimited(Searcher::MAX_PLY, nodes); else g_engine->goUnlimited(depth, INT64_MAX);
    g_engine->waitForSearch();
    const auto& last = g_engine->iterations.back(); return { last.shown, last.best, last.checked };
}
static Found search(Searcher& s, const Board& b, bool strong, int depth)
{
    HistorySet h; h.add(b.ZobristHash);
    s.reset(b, h, false);
    if (strong) s.makeSelective(0);
    while (s.depth < depth) s.searchDeeper();
    return { b.SideToMove * s.score, s.bestMove() };
}

//positions of a game file, chosen at random: calls f(board, score) until it says that it has enough
template <class F> static void positionsOf(const char* file, u64 seed, F&& f)
{
    FILE* in = std::fopen(file, "rb"); if (!in) { std::printf("can't read %s\n", file); std::exit(1); }
    std::vector<u8> d(100000000); d.resize(std::fread(d.data(), 1, d.size(), in)); std::fclose(in);
    auto u16 = [&](size_t i) { return (int)d[i] | (int)d[i + 1] << 8; };
    std::vector<size_t> games; for (size_t at = 0; at + 8 <= d.size();) { const size_t n = 8 + 4 * (size_t)u16(at) + 6 * (size_t)u16(at + 4); if (at + n > d.size()) break; games.push_back(at); at += n; }
    std::mt19937_64 rng(seed); std::shuffle(games.begin(), games.end(), rng);
    const char* limit = std::getenv("PUZZLE_SECONDS"); const auto t0 = std::chrono::steady_clock::now();
    for (const size_t p : games)
    {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > (limit ? std::atof(limit) : 50)) return;
        const int count = u16(p), random = d[p + 3]; if (count <= random) continue;                  // (not the random moves at the beginning)
        const int stop = random + (int)(rng() % (u64)(count - random)); Board b; boardFromFen(STARTING_POS_FEN, b);
        for (int i = 0; i < stop; i++) { const Move m = TT::fromMove16(b, (u32)u16(p + 8 + 4 * (size_t)i)); if (m.isNull()) break; Board x; x.play(b, m); b = x; }
        Board clean; if (!boardFromFen(fenOf(b), clean)) continue;
        if (f(clean, (int)(int16_t)u16(p + 10 + 4 * (size_t)stop))) return;
    }
}

int main(int argc, char** argv)
{
    std::vector<std::string> a(argv + 1, argv + argc);
    initBitboards(); initZobrist();
    if (!Ev::readNetwork(CHESSICAL_NETWORK) || !Big::readNetwork(CHESSICAL_STRONG_NETWORK)) { std::printf("no network\n"); return 1; }
    Ev::init(); TT::resize(64); static Searcher s; int n = 0, tried = 0;
    if (a.size() >= 5 && a[0] == "mates")
    {
        FILE* out = std::fopen(a[2].c_str(), "w"); const int most = std::stoi(a[3]), want = std::stoi(a[4]), least = a.size() > 6 ? std::stoi(a[6]) : 500, from = a.size() > 7 ? std::stoi(a[7]) : 1; std::vector<int> by(most + 1);
        positionsOf(a[1].c_str(), std::stoull(a[5]), [&](const Board& b, int score)
        {
            if (score < least) return false;
            static MateSolver fast; HistorySet h; h.add(b.ZobristHash); fast.forget(); fast.nodes = 0;
            const std::function<bool()> never = [&] { return most > 5 && fast.nodes > 20000000; };                  // (long mates: a few seconds for each position)
            tried++; int k = 1; while (k <= most && !fast.mates(b, h, 0, k, never) && !fast.stopped) k++;
            if (k <= std::min(most, 4) && (!mates(b, k) || (k > 1 && mates(b, k - 1)))) { std::printf("the solvers don't agree: %s\n", fenOf(b).c_str()); std::exit(1); }
            if (fast.stopped) k = most + 1;
            if (k <= most && k >= from) { std::fprintf(out, "m %d %d %s\n", 2 * k - 1, k, fenOf(b).c_str()); by[k]++; n++; }
            return n >= want;
        });
        std::fclose(out); std::printf("%d mates in %d positions:", n, tried); for (int k = 1; k <= most; k++) std::printf(" in %d: %d", k, by[k]); std::printf("\n");
    }
    else if (a.size() >= 5 && a[0] == "solver")
    {
        static MateSolver fast; const int most = std::stoi(a[2]), want = std::stoi(a[3]), least = a.size() > 5 ? std::stoi(a[5]) : -10000; int found = 0, wrong = 0; double t[2] = {}; const std::function<bool()> never;
        const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        positionsOf(a[1].c_str(), std::stoull(a[4]), [&](const Board& b, int score)
        {
            if (score < least) return false;
            HistorySet h; h.add(b.ZobristHash); fast.forget(); const double t0 = now(); int k = 1, q = 1;
            while (k <= most && !fast.mates(b, h, 0, k, never)) k++;
            const double t1 = now(); while (q <= most && !mates(b, q)) q++;
            t[0] += t1 - t0; t[1] += now() - t1; found += q <= most;
            //the line has to end in mate after 2k - 1 moves
            Board x = b; bool good = k == q; if (k <= most) { good = good && (int)fast.line.size() == 2 * k - 1; for (const Move& m : fast.line) { Board y; good = good && y.play(x, m); x = y; } good = good && mated(x, x.isChecked(x.SideToMove), 0); }
            if (!good && wrong++ < 5) std::printf("  different: %s (simple %d, fast %d, line of %zu)\n", fenOf(b).c_str(), q, k, fast.line.size());
            return ++n >= want;
        });
        std::printf("%d positions, %d with a mate in %d or less: %d different answers. Simple solver %.2f s, fast one %.3f s\n", n, found, most, wrong, t[0], t[1]);
    }
    else if (a.size() >= 6 && a[0] == "wins")
    {
        FILE* out = std::fopen(a[2].c_str(), "w"); const int most = std::stoi(a[3]), want = std::stoi(a[4]), from = a.size() > 6 ? std::stoi(a[6]) : 2, pieces = a.size() > 7 ? std::stoi(a[7]) : 32; std::vector<int> by(most + 1);
        positionsOf(a[1].c_str(), std::stoull(a[5]), [&](const Board& b, int score)
        {
            if (std::abs(score) > 1500 || std::popcount(b.White | b.Black) > pieces) return false;
            tried++; TT::newGame(); HistorySet h; h.add(b.ZobristHash); s.reset(b, h, false); std::vector<int> e(1, 0);
            while (s.depth < most) { s.searchDeeper(); e.push_back(b.SideToMove * s.score); if (s.depth == from - 1 && from > 2 && e.back() >= e[1] + 200) return false; }
            int d = most; while (d > 1 && e[d - 1] >= e[1] + 200) d--;
            if (e[most] < e[1] + 200 || d < from || Ev::isCheckmate(e[most])) return false;
            std::fprintf(out, "w %d %d %s\n", d, e[d], fenOf(b).c_str()); by[d]++; n++;
            return n >= want;
        });
        std::fclose(out); std::printf("%d wins of material in %d positions:", n, tried); for (int k = 2; k <= most; k++) std::printf(" depth %d: %d", k, by[k]); std::printf("\n");
    }
    else if (a.size() >= 3 && a[0] == "test")
    {
        FILE* in = std::fopen(a[1].c_str(), "r"); if (!in) return 1;
        const size_t mark = a[2].find_first_of("@#"); const bool limited = mark != std::string::npos; const int limit = limited ? std::stoi(a[2].substr(mark + 1)) : 0, ms = limited && a[2][mark] == '@' ? limit : 0, count = ms ? 0 : limit; const std::string mode = a[2].substr(0, mark);
        const bool strong = mode == "Strong", net = mode == "Net" || mode == "Exact" || limited; const int extra = a.size() > 3 ? std::stoi(a[3]) : 0, every = a.size() > 4 ? std::stoi(a[4]) : 1, offset = a.size() > 5 ? std::stoi(a[5]) : 0; int number = 0;
        if (net) { g_silent = true; g_engine = new Engine(); g_engine->threads = std::getenv("PUZZLE_THREADS") ? std::atoi(std::getenv("PUZZLE_THREADS")) : 1; g_engine->strong = mode != "Exact"; g_engine->unchecked = mode == "Strong"; g_engine->init(); } char line[256]; std::map<int, std::pair<int, int>> by; int longer = 0, within = 0, broken = 0, falseMates = 0; double plies = 0; std::map<int, int> depths; const auto t0 = std::chrono::steady_clock::now(); int shown = 0;
        while (std::fgets(line, sizeof line, in))
        {
            char kind; int depth, value, at = 0; if (std::sscanf(line, "%c %d %d %n", &kind, &depth, &value, &at) != 3) continue;
            std::string fen(line + at); while (!fen.empty() && fen.back() < 32) fen.pop_back();
            if (number++ % every != offset) continue;
            Board b; if (!boardFromFen(fen, b)) continue;
            TT::newGame(); const Found f = net ? withNet(fen, depth + extra, ms, count) : search(s, b, strong, depth + extra); bool good;
            if (kind == 'm') good = f.score > 0 && Ev::isCheckmate(f.score) && Ev::mateDistance(f.score) == value;
            else { Board x; x.play(b, f.move); static Searcher other; TT::newGame(); good = f.score >= value - 100 || (depth > 1 && -search(other, x, false, depth - 1).score >= value - 50); }
            plies += f.depth; depths[f.depth]++;
            if (net && mode == "Net")
            {
                //the rule: what the depth shown is enough for has to be found. Wins: compared with a new full search of that depth
                const bool mate = Ev::isCheckmate(f.score); bool kept = true;
                if (!limited) kept = f.depth == depth + extra;
                if (f.depth >= depth)
                {
                    within++;
                    if (kind == 'm') kept = kept && good;
                    else if (!mate) { TT::newGame(); const Found e = search(s, b, false, f.depth); if (e.move != f.move) { Board x; x.play(b, f.move); static Searcher other; TT::newGame(); kept = kept && f.depth > 1 && -search(other, x, false, f.depth - 1).score >= e.score - 40; } }
                }
                if (mate && (kind != 'm' || f.score < 0 || Ev::mateDistance(f.score) != value)) { falseMates++; std::printf("  mate in %d shown at depth %d: %s\n", Ev::mateDistance(f.score), f.depth, fen.c_str()); }
                if (!kept && broken++ < 5) std::printf("  RULE BROKEN at depth %d: %s (needs %d, wanted %d, got %d by %s)\n", f.depth, fen.c_str(), depth, value, f.score, moveName(f.move).c_str());
            }
            if (kind == 'm' && !good && f.score > 0 && Ev::isCheckmate(f.score)) longer++;
            auto& [right, all] = by[kind == 'm' ? value : depth]; all++; right += good;
            if (!good && !limited && shown++ < 3) std::printf("  missed at depth %d: %s (wanted %d, got %d by %s)\n", depth + extra, fen.c_str(), value, f.score, moveName(f.move).c_str());
        }
        std::fclose(in); int right = 0, all = 0; std::printf("%s%s:", a[2].c_str(), extra ? (" +" + std::to_string(extra) + " plies").c_str() : "");
        for (auto& [k, v] : by) { std::printf("  %d: %d of %d", k, v.first, v.second); right += v.first; all += v.second; }
        if (longer) std::printf("  (%d more with a longer mate)", longer);
        std::printf("  together %d of %d (%.2f%%), %.1f s\n", right, all, 100.0 * right / std::max(1, all), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (net && mode == "Net") std::printf("  depth shown: %.1f on average, enough for %d puzzles, rule broken in %d, other mates shown %d\n", plies / std::max(1, all), within, broken, falseMates);
        if (net && mode == "Net") { std::printf("  depths:"); for (auto& [d, count] : depths) std::printf(" %d:%d", d, count); std::printf("\n"); }
        if (net) g_engine->quit();
    }
    else { std::printf("puzzles mates | wins | test ...  (see the top of puzzles.cpp)\n"); return 1; }
    return 0;
}
