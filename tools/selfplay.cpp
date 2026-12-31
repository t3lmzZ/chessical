// selfplay: the selective search plays games against itself and writes them down as training data. Windows and Linux.
//
//   g++ -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -pthread selfplay.cpp -o selfplay          (Windows: add -static)
//
//   selfplay <output file> <threads> <nodes per move> <seconds> <seed> [hash MB] [branches in %] [nodes per branch]
//   selfplay tune <numbers> <iterations> <rate> <output file> <threads> <nodes per move> <seconds> <seed> [hash MB] [branches in %] [nodes per branch]
//   selfplay match <numbers A> <numbers B> <output file> <threads> <nodes per move> <seconds> <seed> [hash MB]
//   selfplay judge <games> <threads> <nodes per move> <nodes to judge a move> <games to use> <seed> <hash MB> <side 0> <side 1> ...
//   selfplay expand <games> <output file> <threads> <nodes per branch> <branches in %> <seed> [hash MB]
//   selfplay deepen <games> <output file> <threads> <nodes per position> <positions in %> <seed> [hash MB]
//   selfplay rescore <games> <output file> <threads> <nodes per position> <games in %> <seed> [hash MB]
//
// Every game starts from the normal starting position with 7 to 10 random moves. For some of its positions ("branches") a
// random move is tried too and the position after it is searched: the search meets many positions no game would reach, and
// the network has to know those as well. 100 % are one branch per position on average, 300 % three. The nodes are at least as many
// as asked for: the iteration that reaches them is finished. Positions train can't use (in check, or the best move is a capture or
// promotion) get a quarter of them, and the farther a score is from even, the fewer nodes its position gets, down to a quarter, too.
// Built with -DCHESSICAL_TUNE, the environment variable CHESSICAL_NUMBERS names a file with lines "s_<Name> <value> ..." for the search.
// 'tune' (-DCHESSICAL_TUNE) tunes the numbers of the search with the very same games: two players with slightly different numbers play
// every opening twice with colors reversed. The file and the method are those of "arena spsa"; a run can be stopped and continued.
// Some numbers make nodes cheaper or dearer. So a search then ends by a mixture of its nodes and the time this thread has worked (NODE_TIME
// for a node): what counts is nodes ^ 0.6 * time ^ 0.4. Tuned at equal nodes alone, a node got 10% dearer. The time alone would favor
// speed too much: in longer games better decisions count for more than here and speed for less. The environment variable
// CHESSICAL_TIME_SHARE sets another share than 0.4 (0: nodes, 1: time).
// The nodes per move may be a mixture for tune and match: "4000:50,16000:35,64000:15" plays 50% of the pairs of games with 4000 nodes, and
// so on. What helps short searches doesn't always help long ones.
// 'match' (-DCHESSICAL_TUNE): two sets of numbers play each other in the same way, without branches; '-' for a set: the engine's own.
// "<numbers>@<network.cbn>" for a side: with that network. Ten minutes give about 18,000 games with 2000 nodes per move, enough to see 5 Elo.
// 'judge' (-DCHESSICAL_TUNE): several sides (as for match; "*0.5" at the end: with half the nodes) choose a move in the same positions, those
// of whole games. Where they differ, a much longer search by side 0 tells what each move is worth. Printed is how much better or worse than
// side 0 the others choose, in thousandths of the chance to win per move.
// 'expand' adds branches to games that were played before. Its output has the same games, without the scores of the game itself.
// 'deepen' searches positions of the games that train holds back (one game of 64) and their branches again with more nodes: a
// yardstick for networks. The other positions get no score.
// 'rescore' searches the positions of all other games and their branches again, as in a game of its own: old games with the judgement of
// the present engine.
//
// The environment variable CHESSICAL_TREE says how many % of the branches are not random moves but positions
// that the search of the game's position has judged itself: any of them, as likely as any other. The way there is written as a branch and
// what follows it, without scores (the first with + 32768, like all that can't be used). With expand: only for the games train holds back,
// as a yardstick for what the search really asks the network.
//
// The environment variable CHESSICAL_SIBLINGS=6: every branch becomes 6 of them, the positions after the 5 moves that look best at depth 1 and one
// more. With expand: another yardstick (games train holds back) - a search compares positions like these, so what counts is how well the
// network tells them apart.
// The environment variable CHESSICAL_SANE=50: so many % of the games start with 8 to 13 sensible moves instead of 7 to 10 random ones: any move that a
// search with 60 nodes finds at most about 40 centipawns worse than the best one. That is closer to the openings people play.
// The environment variable CHESSICAL_LOOSE=100: the moves of the game are chosen by another search with only 100 nodes, the scores come from the
// usual one. Such games get into more kinds of positions, like the search itself.
//
// A game in the file: u16 number of moves, u8 result (0 black wins, 1 draw, 2 white wins), u8 number of random moves at the
// start, u16 number of branches, u16 0; then for every move u16 move (from, to << 6, special << 12, see TT::move16) and i16 score
// (side to move; 32767 for the random moves, which were not searched; from 'rescore' also + 16000 when the best move is a capture or promotion); then for every branch u16 n, u16 move, i16 score: the
// position after n moves of the game and that move (+ 32768 if the best answer is a capture or promotion), its score for the side
// to move there. n = 65535: the position after the branch before it and one more move. That is how a branch goes on whose best answer
// is a capture: the search has judged the position after it, too, and that is what a refuted move leads to in a search.
// Games are appended whole: a run can be stopped at any time and continued with another seed.
#define main chessical_main
#define CHESSICAL_LEVEL 1
#define CHESSICAL_SAMPLE
#ifdef CHESSICAL_TUNE
#define CHESSICAL_TUNE_PER_THREAD
#endif
#include "../chessical.cpp"
#undef main
#include <array>
#include <filesystem>
#include <random>
#ifndef _WIN32
#include <time.h>
#endif
using namespace arch_x86_64_v3_pext;

struct Written { uint16_t move; int16_t score; };
struct Branch { uint16_t ply, move; int16_t score; };
struct Settings { i64 nodes, branchNodes; double seconds; u64 seed; int branching; std::vector<std::pair<i64, int>> mix; };
static std::atomic<i64> g_positions{ 0 }, g_branches{ 0 }, g_games{ 0 }, g_nodes{ 0 }, g_depth{ 0 }, g_searches{ 0 }, g_results[3];

// ---- the numbers of the search: every thread has its own
#ifdef CHESSICAL_TUNE
enum
{
#define X(name, value) N_##name,
    CHESSICAL_STRONG_TUNABLES(X)
#undef X
    NUMBERS
};
struct Numbers { int v[NUMBERS]; const Big::Weights* net; };       // (and the network that goes with them)
static Numbers g_numbers = { {
#define X(name, value) value,
    CHESSICAL_STRONG_TUNABLES(X)
#undef X
}, &Big::network };
static const char* const NAMES[NUMBERS] = {
#define X(name, value) #name,
    CHESSICAL_STRONG_TUNABLES(X)
#undef X
};
static void use(const Numbers& n)
{
#define X(name, value) Tune::S_##name = n.v[N_##name];
    CHESSICAL_STRONG_TUNABLES(X)
#undef X
    Big::current = n.net;
}
struct Tuned { int index; double value, low, high, step; };
//lines "s_<Name> <value> [<min> <max> <step>]"; sets g_numbers
static bool readNumbers(const char* name, std::vector<Tuned>* tuned, int* iteration)
{
    FILE* f = std::fopen(name, "r"); if (!f) { std::printf("can't read %s\n", name); return false; }
    char line[256], number[64]; int set = 0;
    while (std::fgets(line, sizeof line, f))
    {
        double v, low = 0, high = 0, step = 0; int k;
        if (iteration && std::sscanf(line, "iter %d", &k) == 1) *iteration = k;
        const int n = std::sscanf(line, "s_%63s %lf %lf %lf %lf", number, &v, &low, &high, &step);
        if (n < 2) continue;
        int at = 0; while (at < NUMBERS && std::strcmp(number, NAMES[at])) at++;
        if (at == NUMBERS || (tuned && n < 5)) { std::printf("%s: no such number, or its limits are missing\n", number); std::fclose(f); return false; }
        g_numbers.v[at] = (int)std::lround(v); set++;
        if (tuned) tuned->push_back({ at, v, low, high, step });
    }
    std::fclose(f); std::printf("%d numbers from %s\n", set, name);
    return true;
}
// simultaneous perturbation, as in arena.cpp: all numbers are moved by a step up or down at random, the opposite way for the other
// player, and then a little in the direction that won
struct Tuner
{
    struct Try { std::vector<signed char> way; double c = 0, rate = 0; Numbers set[2]; };
    std::vector<Tuned> numbers; std::string file; int k = 0, iterations = 0; double speed = 0; std::mutex mu; std::mt19937_64 rng;
    bool next(Try& t)
    {
        std::lock_guard<std::mutex> lock(mu);
        if (k >= iterations) return false;
        const double my = ++k, n = iterations;
        t.c = std::pow(n / my, 0.101); t.rate = speed * std::pow(n * 1.1 / (n * 0.1 + my), 0.602) / std::pow(n / my, 0.202);
        t.way.resize(numbers.size());
        for (auto& w : t.way) w = rng() & 1 ? 1 : -1;
        std::uniform_real_distribution<double> part(0, 1);
        for (int e = 0; e < 2; e++)
        {
            t.set[e] = g_numbers;
            for (size_t i = 0; i < numbers.size(); i++)
            {
                const Tuned& x = numbers[i];
                t.set[e].v[x.index] = (int)std::floor(std::clamp(x.value + (e ? -1 : 1) * t.way[i] * t.c * x.step, x.low, x.high) + part(rng));
            }
        }
        return true;
    }
    void learn(const Try& t, int r)             // r: -2 .. 2 for the first player in two games
    {
        std::lock_guard<std::mutex> lock(mu);
        for (size_t i = 0; i < numbers.size(); i++) { Tuned& x = numbers[i]; x.value = std::clamp(x.value + t.rate * t.c * x.step * r * t.way[i], x.low, x.high); }
        if (k % 100 == 0) save();
    }
    void save() const
    {
        const std::string part = file + ".part";
        FILE* f = std::fopen(part.c_str(), "w"); if (!f) return;
        std::fprintf(f, "iter %d\n", k);
        for (const Tuned& x : numbers) std::fprintf(f, "s_%s %.4f %g %g %g\n", NAMES[x.index], x.value, x.low, x.high, x.step);
        if (std::fclose(f) == 0) { std::error_code e; std::filesystem::rename(part, file, e); }
    }
};
#else
struct Numbers {}; static Numbers g_numbers; static void use(const Numbers&) {}
#endif

constexpr i64 NODE_TIME = 380;                      // nanoseconds
//how long this thread has been running, in nanoseconds (whatever else the machine does)
static i64 threadTime()
{
#ifdef _WIN32
    //(GetThreadTimes only advances with the clock interrupt, every 15.6 ms: longer than most searches. The cycles are exact)
    static const double perNanosecond = []
    {
        LARGE_INTEGER f, a, b; ULONG64 c, d; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&a); QueryThreadCycleTime(GetCurrentThread(), &c);
        do QueryPerformanceCounter(&b); while ((b.QuadPart - a.QuadPart) * 20 < f.QuadPart);           // 50 ms
        QueryThreadCycleTime(GetCurrentThread(), &d); return (double)(d - c) * (double)f.QuadPart / (double)(b.QuadPart - a.QuadPart) / 1e9;
    }();
    ULONG64 now; QueryThreadCycleTime(GetCurrentThread(), &now); return (i64)((double)now / perNanosecond);
#else
    timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return (i64)t.tv_sec * 1000000000 + t.tv_nsec;
#endif
}
static double g_timeShare = 0; static int g_tree = 0; static i64 g_loose = 0; static int g_siblings = 0, g_sane = 0;
static i64 used(i64 nodes, i64 start) { return g_timeShare == 0 ? nodes : (i64)std::exp((1 - g_timeShare) * std::log((double)nodes) + g_timeShare * std::log(std::max(1.0, (double)(threadTime() - start) / NODE_TIME))); }

struct Player
{
    std::unique_ptr<Searcher> searcher = std::make_unique<Searcher>();
    std::mt19937_64 rng;
    HistorySet none, seen;
    Board board;                                    // the game, with a key of its own: the players don't share results in the hash table
    Numbers numbers = g_numbers;
    std::vector<Branch> branches;
    Player() { u64 k = 1; for (auto& one : searcher->sample) { one.random *= k; k += 2; } }
    void begin(u64 key, bool forget) { boardFromFen(STARTING_POS_FEN, board); board.ZobristHash ^= key; seen.clear(); seen.add(board.ZobristHash); branches.clear(); if (forget) searcher->forgetGame(); }
    void play(const Move& m, bool forGood) { Board x; x.play(board, m); board = x; if (forGood) seen.clear(); seen.add(board.ZobristHash); }
    int search(const Board& b, const HistorySet& history, int half, i64 nodes, Move& best, bool everywhere = false)
    {
        Searcher& s = *searcher;
        s.reset(b, history, false, nodes * 6);
        s.makeSelective(half);
        for (auto& one : s.sample) { one.judged = 0; one.ply = 0; }
        const bool inCheck = b.isChecked(b.SideToMove);
        const i64 start = g_timeShare > 0 ? threadTime() : 0;
        do { s.searchDeeper(); best = s.bestMove(); }
        while (s.complete() && s.depth < 40 && used(s.nodes, start) < (everywhere ? nodes : inCheck || noisy(best) ? nodes / 4 : (i64)(nodes * Engine::worth(s.score))));
        g_nodes += s.nodes; g_depth += s.depth; g_searches++;
        return b.SideToMove * s.score;
    }
    static bool noisy(const Move& m) { return !m.isQuiet() || (m.flags >= P::KnightPromotion && m.flags < P::CastleShort); }
    // random moves in a position of the game, other than the one played; the positions after them are searched
    void branch(const Board& b, const Move* list, int n, const Move& played, int ply, int percent, i64 nodes)
    {
        for (int left = percent / 100 + ((int)(rng() % 100) < percent % 100); left > 0; left--)
        {
            const Move other = list[rng() % n];
            if (other == played) continue;
            follow(b, &other, 1, ply, nodes);
        }
    }
    // the moves that look best after a search of depth 1, and one of the others (choosing them by the quiescence search alone is no faster)
    void siblings(const Board& b, const Move* list, int n, int ply, int count, i64 nodes)
    {
        std::vector<std::pair<int, Move>> order;
        for (int i = 0; i < n; i++)
        {
            Board x; x.play(b, list[i]);
            if (x.isChecked(x.SideToMove)) continue;
            none.clear(); none.add(x.ZobristHash);
            Move best; order.push_back({ -search(x, none, 0, 1, best, true), list[i] });
        }
        std::stable_sort(order.begin(), order.end(), [](auto& p, auto& q) { return p.first > q.first; });
        const size_t top = std::min(order.size(), (size_t)std::max(1, count - 1));
        for (size_t i = 0; i < top; i++) follow(b, &order[i].second, 1, ply, nodes);
        if (order.size() > top) follow(b, &order[top + rng() % (order.size() - top)].second, 1, ply, nodes);
    }
    //the position after these moves is searched
    void follow(const Board& b, const Move* moves, int count, int ply, i64 nodes)
    {
        Board x = b, y; const size_t before = branches.size();
        for (int i = 0; i < count; i++)
        {
            if (!y.play(x, moves[i])) { branches.resize(before); return; }
            x = y;
            branches.push_back({ (uint16_t)(i ? 0xFFFF : ply), (uint16_t)(TT::move16(moves[i]) | 0x8000), 0 });
        }
        Move answer[256]; MoveGen g{ answer, 0 }; g.collectAll(x);
        bool any = false;
        for (int i = 0; i < g.next && !any; i++) any = y.play(x, answer[i]);
        if (!any || x.isChecked(x.SideToMove)) { branches.resize(before); return; }           // (the network never judges a position in check)
        none.clear(); none.add(x.ZobristHash);
        Move best; const int v = search(x, none, 0, nodes, best);
        branches.back().score = (int16_t)v;
        if (!noisy(best)) { branches.back().move &= 0x7FFF; return; }
        const std::vector<Move> line = searcher->principalVariation();    // on to the first position whose best move is quiet
        int score = v;
        for (size_t i = 0; i + 1 < line.size() && i < 5; i++)
        {
            if (!y.play(x, line[i])) break;
            x = y; score = -score;
            const bool useful = !noisy(line[i + 1]) && !x.isChecked(x.SideToMove);
            branches.push_back({ 0xFFFF, (uint16_t)(TT::move16(line[i]) | (useful ? 0 : 0x8000)), (int16_t)score });
            if (useful) break;
        }
    }
};

static int legalMoves(const Board& b, Move* list)
{
    MoveGen gen{ list, 0 }; gen.collectAll(b);
    int n = 0; Board next;
    for (int i = 0; i < gen.next; i++) if (next.play(b, list[i])) list[n++] = list[i];
    return n;
}
static std::vector<Move> randomOpening(std::mt19937_64& rng)
{
    while (true)
    {
        Board b; boardFromFen(STARTING_POS_FEN, b);
        std::vector<Move> moves; Move list[256];
        const int random = 7 + (int)(rng() % 4);
        for (int i = 0; i < random; i++)
        {
            const int n = legalMoves(b, list);
            if (!n) break;
            moves.push_back(list[rng() % n]);
            Board x; x.play(b, moves.back()); b = x;
        }
        if ((int)moves.size() == random) return moves;
    }
}
//an opening of sensible moves, chosen by 'player'
static std::vector<Move> saneOpening(Player& player, std::mt19937_64& rng)
{
    while (true)
    {
        Board b; boardFromFen(STARTING_POS_FEN, b);
        std::vector<Move> moves; Move list[256];
        const int count = 8 + (int)(rng() % 6);
        for (int i = 0; i < count; i++)
        {
            const int n = legalMoves(b, list);
            if (!n) break;
            std::vector<std::pair<int, Move>> good; int top = -Ev::CheckmateScore;
            for (int k = 0; k < n; k++)
            {
                Board x; x.play(b, list[k]); player.none.clear(); player.none.add(x.ZobristHash);
                Move best; const int v = legalMoves(x, std::array<Move, 256>().data()) ? -player.search(x, player.none, 0, 60, best, true) : -Ev::CheckmateScore;
                good.push_back({ v, list[k] }); top = std::max(top, v);
            }
            const int margin = 15 + (int)(rng() % 40);
            std::erase_if(good, [&](auto& g) { return g.first < top - margin; });
            moves.push_back(good[rng() % good.size()].second);
            Board x; x.play(b, moves.back()); b = x;
        }
        if ((int)moves.size() == count) return moves;
    }
}
// Plays a game and writes it down. The result: 0 black wins, 1 draw, 2 white wins; -1: the random moves have already decided it.
// 'white' and 'black' may be the same player
static int playGame(Player& white, Player& black, const std::vector<Move>& opening, bool anyOpening, const Settings& o, std::mt19937_64& rng, std::vector<u8>& out)
{
    const bool two = &white != &black;
    white.begin(rng(), two); if (two) black.begin(rng(), true);
    static thread_local std::vector<Written> game; game.clear();
    std::vector<Branch> branches;
    const int random = (int)opening.size();
    int half = 0, result = -1, won = 0, level = 0;
    for (int ply = 0; ply < 500 && result < 0; ply++)
    {
        Player& p = ply & 1 ? black : white, & q = ply & 1 ? white : black;
        const Board& b = p.board;
        Move list[256]; const int n = legalMoves(b, list);
        if (n == 0) { result = b.isChecked(b.SideToMove) ? (b.SideToMove == WHITE ? 0 : 2) : 1; break; }
        if (half >= 100 || (!(b.Pawns | b.Rooks | b.Queens) && std::popcount(b.Knights | b.Bishops) <= 1)) { result = 1; break; }
        if (ply >= random && std::count(p.seen.keys.begin(), p.seen.keys.end(), b.ZobristHash) >= 2) { result = 1; break; }
        Move m; int score = 32767;
        if (ply < random) m = opening[ply];
        else
        {
            if (two) use(p.numbers);
            score = p.search(b, p.seen, half, o.nodes, m);
            if (m.isNull()) m = list[0];
            const Move strong = m; const int found = score;
            if (g_loose > 0 && !two)
            {
                const Searcher::Sample keep = p.searcher->sample[0];
                Board y = b; y.ZobristHash ^= 0x9D39247E33776D41ULL;                 // (a key of its own: it doesn't see the results of the long search)
                p.none.clear(); p.none.add(y.ZobristHash);
                Move w; p.search(y, p.none, half, g_loose, w, true);
                p.searcher->sample[0] = keep;
                if (!w.isNull()) m = w;
                if (Player::noisy(strong)) score += 16000;                           // (as with rescore)
            }
            if (ply == random && !anyOpening && std::abs(found) > (two ? 150 : 350)) return -1;      // (tuning: a decided opening tells nothing)
            const int whites = b.SideToMove * found;
            won = whites >= 1000 ? std::max(1, won + 1) : whites <= -1000 ? std::min(-1, won - 1) : 0;
            level = ply > 80 && std::abs(found) <= 5 ? level + 1 : 0;
            if (won >= 5) result = 2; else if (won <= -5) result = 0; else if (level >= 14) result = 1;
            Player& other = two && (rng() & 1) ? q : p;                          // (one of the two, so that neither profits)
            const size_t before = other.branches.size();
            if (&other != &p) use(other.numbers);
            if (g_tree > 0 && (int)(rng() % 100) < g_tree)
            {
                const Searcher::Sample sample = p.searcher->sample[0];               // (the next search has its own)
                if (sample.ply > 0 && (int)(rng() % 100) < o.branching) other.follow(other.board, sample.path, sample.ply, ply, o.branchNodes);
            }
            else if (g_siblings > 0) { if ((int)(rng() % 100) < o.branching && std::abs(found) < 600 && !b.isChecked(b.SideToMove)) other.siblings(other.board, list, n, ply, g_siblings, o.branchNodes); }
            else other.branch(other.board, list, n, m, ply, o.branching, o.branchNodes);
            branches.insert(branches.end(), other.branches.begin() + (std::ptrdiff_t)before, other.branches.end());
        }
        game.push_back({ (uint16_t)TT::move16(m), (int16_t)score });
        half = m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? half + 1 : 0;
        p.play(m, half == 0); if (two) q.play(m, half == 0);
    }
    if (result < 0) result = 1;                                           // (500 moves and no end)
    TT::generation++;                                                     // (any thread may: it only decides which entries are replaced first)
    if ((int)game.size() <= random + 4) return result;
    const uint16_t count = (uint16_t)game.size(), more = (uint16_t)branches.size();
    const u8 head[8] = { (u8)(count & 255), (u8)(count >> 8), (u8)result, (u8)random, (u8)(more & 255), (u8)(more >> 8), 0, 0 };
    out.insert(out.end(), head, head + 8);
    out.insert(out.end(), (const u8*)game.data(), (const u8*)(game.data() + game.size()));
    out.insert(out.end(), (const u8*)branches.data(), (const u8*)(branches.data() + branches.size()));
    g_games++; g_positions += count - random; for (const Branch& x : branches) g_branches += !(x.move & 0x8000); g_results[result]++;
    return result;
}

#ifndef CHESSICAL_TUNE
struct Tuner;
#endif
static i64 g_pairs[5];                                // by the points of the first player in two games, times two
static void work(FILE* file, std::mutex& mu, int id, const Settings& o, Tuner* tuner, const Numbers* match)
{
    const auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(o.seed * 1000003 + (u64)id * 7919);
    Player a, b; a.rng.seed(rng()); b.rng.seed(rng());
    std::vector<u8> out;
    use(g_numbers);
    Settings now = o;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < o.seconds)
    {
        if (!o.mix.empty())
        {
            int all = 0; for (auto& m : o.mix) all += m.second;
            int at = (int)(rng() % (u64)all); size_t i = 0;
            while (at >= o.mix[i].second) at -= o.mix[i++].second;
            now.nodes = now.branchNodes = o.mix[i].first;
        }
        if (match)
        {
            a.numbers = match[0]; b.numbers = match[1];
            std::vector<Move> opening; int first;
            do { opening = (int)(rng() % 100) < g_sane ? saneOpening(a, rng) : randomOpening(rng); first = id & 1 ? playGame(a, b, opening, false, now, rng, out) : playGame(b, a, opening, false, now, rng, out); } while (first < 0);
            const int second = id & 1 ? playGame(b, a, opening, true, now, rng, out) : playGame(a, b, opening, true, now, rng, out);
            std::lock_guard<std::mutex> lock(mu);
            g_pairs[id & 1 ? first + 2 - second : second + 2 - first]++;
        }
        else if (!tuner) playGame(a, a, (int)(rng() % 100) < g_sane ? saneOpening(a, rng) : randomOpening(rng), false, now, rng, out);
#ifdef CHESSICAL_TUNE
        else
        {
            Tuner::Try t;
            if (!tuner->next(t)) break;
            a.numbers = t.set[0]; b.numbers = t.set[1];
            std::vector<Move> opening; int first;
            do { opening = randomOpening(rng); first = playGame(a, b, opening, false, now, rng, out); } while (first < 0);
            tuner->learn(t, first - playGame(b, a, opening, true, now, rng, out));
        }
#endif
        if (out.size() > 1 << 16) { std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file); out.clear(); }
    }
    std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file);
}

#ifdef CHESSICAL_TUNE
struct Side { Numbers numbers; double share = 1; std::string name; };
struct Tally { double sum = 0, squares = 0; i64 differ = 0; };
static i64 g_judged = 0;
static void judge(const std::vector<u8>& bytes, const std::vector<size_t>& games, std::atomic<size_t>& next, std::mutex& mu, const std::vector<Side>& sides, i64 nodes, i64 deep, std::vector<Tally>& total)
{
    const size_t n = sides.size();
    std::vector<std::unique_ptr<Player>> players; for (size_t i = 0; i <= n; i++) { players.push_back(std::make_unique<Player>()); players[i]->numbers = sides[i < n ? i : 0].numbers; }
    Player& referee = *players[n];
    std::vector<Tally> mine(n); i64 positions = 0;
    auto u16 = [&](size_t i) { return (int)bytes[i] | (int)bytes[i + 1] << 8; };
    for (size_t g; (g = next.fetch_add(1)) < games.size();)
    {
        const size_t p = games[g]; const int count = u16(p), random = bytes[p + 3];
        for (auto& x : players) x->begin(x->rng() ^ (g * 0x9E3779B97F4A7C15ULL + 1 + (u64)(&x - &players[0]) * 0xD6E8FEB86659FD93ULL), true);
        int half = 0;
        for (int ply = 0; ply < count; ply++)
        {
            const Move played = TT::fromMove16(players[0]->board, (u32)u16(p + 8 + 4 * (size_t)ply));
            if (played.isNull()) break;
            if (ply >= random)
            {
                std::vector<Move> chosen(n); int score = 0;
                for (size_t i = 0; i < n; i++)
                {
                    Player& x = *players[i]; use(x.numbers);
                    const int v = x.search(x.board, x.seen, half, (i64)((double)nodes * sides[i].share), chosen[i], false);
                    if (i == 0) score = v;
                }
                bool same = true; for (size_t i = 1; i < n; i++) same = same && chosen[i] == chosen[0];
                if (std::abs(score) < 600)
                {
                    positions++;
                    std::vector<double> worth(n, 0);
                    if (!same)
                    {
                        use(referee.numbers);
                        for (size_t i = 0; i < n; i++)
                        {
                            size_t j = 0; while (chosen[j] != chosen[i]) j++;
                            if (j < i) { worth[i] = worth[j]; continue; }
                            Board x; x.play(referee.board, chosen[i]);
                            Move list[256];
                            if (!legalMoves(x, list)) { worth[i] = x.isChecked(x.SideToMove) ? 1 : 0.5; continue; }
                            const int h = chosen[i].isQuiet() && (chosen[i].flags & P::TypeMask) != P::Pawn ? half + 1 : 0;
                            Move best; worth[i] = 1 / (1 + std::exp(referee.search(x, referee.seen, h, deep, best, true) / 163.0));
                        }
                        for (size_t i = 1; i < n; i++) if (chosen[i] != chosen[0]) { const double d = worth[i] - worth[0]; mine[i].sum += d; mine[i].squares += d * d; mine[i].differ++; }
                    }
                }
            }
            half = played.isQuiet() && (played.flags & P::TypeMask) != P::Pawn ? half + 1 : 0;
            for (auto& x : players) x->play(played, half == 0);
        }
        TT::generation++;
    }
    std::lock_guard<std::mutex> lock(mu);
    g_judged += positions;
    for (size_t i = 0; i < n; i++) { total[i].sum += mine[i].sum; total[i].squares += mine[i].squares; total[i].differ += mine[i].differ; }
}
#endif

// adds branches to the games [from, to) of a file
static void expand(const std::vector<u8>& bytes, const std::vector<size_t>& games, std::atomic<size_t>& next, FILE* file, std::mutex& mu, int id, u64 seed, int branching, i64 branchNodes, bool deepen, bool rescore)
{
    if (rescore) deepen = true;
    Player player; player.rng.seed(seed * 1000003 + (u64)id * 7919);
    HistorySet seen;
    use(g_numbers);
    auto u16 = [&](size_t i) { return (int)bytes[i] | (int)bytes[i + 1] << 8; };
    std::vector<Written> game; std::vector<u8> out;
    for (size_t block; (block = next.fetch_add(16)) < games.size();)
        for (size_t g = block; g < std::min(games.size(), block + 16); g++)
        {
            const size_t p = games[g]; const int count = u16(p), random = bytes[p + 3], old = u16(p + 4);
            if ((deepen || g_tree > 0 || g_siblings > 0) && !std::getenv("CHESSICAL_ALL"))          // (CHESSICAL_ALL: every game, for files no network learns from)
            {
                u64 name = 0; for (int i = 0; i < std::min(count, 12); i++) name = (name ^ (u64)u16(p + 8 + 4 * (size_t)i)) * 0x9E3779B97F4A7C15ULL + 1;
                if ((name >> 58 != 0) != rescore) continue;              // (the same rule as in train.cpp)
                if (rescore && (int)((name >> 20) % 100) >= branching) continue;
            }
            Board b; boardFromFen(STARTING_POS_FEN, b);
            b.ZobristHash ^= player.rng();
            seen.clear(); seen.add(b.ZobristHash);
            int half = 0, at = 0;
            game.clear(); player.branches.clear();
            for (int ply = 0; ply < count; ply++)
            {
                const Move m = TT::fromMove16(b, (u32)u16(p + 8 + 4 * (size_t)ply));
                if (m.isNull()) break;
                Move list[256]; MoveGen gen{ list, 0 }; gen.collectAll(b);
                int n = 0; Board after;
                for (int i = 0; i < gen.next; i++) if (after.play(b, list[i])) list[n++] = list[i];
                int score = 32767;
                if (deepen)
                {
                    Move best;
                    if (ply >= random && (rescore || (int)(player.rng() % 100) < branching) && std::abs((int16_t)u16(p + 10 + 4 * (size_t)ply)) < 5000)
                    {
                        score = player.search(b, seen, half, branchNodes, best, !rescore);
                        if (rescore && Player::noisy(best)) score += 16000;               // (nothing for the network, but the positions before it may use it)
                    }
                    Board x;
                    for (int n; at < old && ((n = u16(p + 8 + 4 * (size_t)count + 6 * (size_t)at)) == ply || n == 0xFFFF); at++)
                    {
                        const int code = u16(p + 10 + 4 * (size_t)count + 6 * (size_t)at);
                        const Board from = n == ply ? b : x;
                        x.play(from, TT::fromMove16(from, (u32)(code & 0x7FFF)));
                        int v = 32767; bool useless = false;
                        if ((rescore || (int)(player.rng() % 100) < branching) && !(code & 0x8000)) { player.none.clear(); player.none.add(x.ZobristHash); v = player.search(x, player.none, 0, branchNodes, best, !rescore); useless = rescore && Player::noisy(best); }
                        player.branches.push_back({ (uint16_t)n, (uint16_t)(v == 32767 || useless ? code | 0x8000 : code), (int16_t)v });
                    }
                }
                else if (ply >= random && n && g_siblings > 0)
                {
                    if ((int)(player.rng() % 100) < branching && std::abs((int16_t)u16(p + 10 + 4 * (size_t)ply)) < 500 && !b.isChecked(b.SideToMove)) player.siblings(b, list, n, ply, g_siblings, branchNodes);
                }
                else if (ply >= random && n && g_tree > 0)                    // positions the search of this one judges, from the games train holds back: another yardstick
                {
                    if ((int)(player.rng() % 100) < branching && std::abs((int16_t)u16(p + 10 + 4 * (size_t)ply)) < 1000)
                    {
                        Move best; player.search(b, seen, half, CHESSICAL_SAMPLES > 1 ? 20000 : 4000, best, true);
                        const std::vector<Searcher::Sample> samples(std::begin(player.searcher->sample), std::end(player.searcher->sample));    // (-DCHESSICAL_SAMPLES=10: ten of the same search)
                        for (const auto& one : samples) if (one.ply > 0) player.follow(b, one.path, one.ply, ply, branchNodes);
                    }
                }
                else if (ply >= random && n) player.branch(b, list, n, m, ply, branching, branchNodes);
                game.push_back({ (uint16_t)TT::move16(m), (int16_t)score });
                after.play(b, m); b = after;
                half = m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? half + 1 : 0;
                if (half == 0) seen.clear();
                seen.add(b.ZobristHash);
            }
            TT::generation++;
            const uint16_t moves = (uint16_t)game.size(), more = (uint16_t)player.branches.size();
            const u8 head[8] = { (u8)(moves & 255), (u8)(moves >> 8), bytes[p + 2], (u8)random, (u8)(more & 255), (u8)(more >> 8), 0, 0 };
            out.insert(out.end(), head, head + 8);
            out.insert(out.end(), (const u8*)game.data(), (const u8*)(game.data() + game.size()));
            out.insert(out.end(), (const u8*)player.branches.data(), (const u8*)(player.branches.data() + player.branches.size()));
            g_games++; g_branches += more; g_results[bytes[p + 2]]++;
            if (out.size() > 1 << 16) { std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file); out.clear(); }
        }
    std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file);
}

#ifdef CHESSICAL_TUNE
//"<numbers or ->[@<network>][*<share of the nodes>]"
static bool readSide(std::string text, Side& side)
{
    side.name = text; const Numbers own = g_numbers;
    if (const size_t star = text.find('*'); star != std::string::npos) { side.share = std::stod(text.substr(star + 1)); text.resize(star); }
    const size_t at = text.find('@'); const std::string numbers = text.substr(0, at);
    const bool ok = numbers == "-" || readNumbers(numbers.c_str(), nullptr, nullptr);
    side.numbers = g_numbers; g_numbers = own;
    if (!ok) return false;
    if (at == std::string::npos) return true;
    auto* w = new (std::align_val_t(64)) Big::Weights; side.numbers.net = w;
    if (Big::load(text.c_str() + at + 1, *w)) return true;
    std::printf("can't use %s\n", text.c_str() + at + 1); return false;
}
static bool readFile(const char* name, std::vector<u8>& bytes, std::vector<size_t>& starts)
{
    FILE* f = std::fopen(name, "rb");
    if (!f) { std::printf("can't read %s\n", name); return false; }
    std::fseek(f, 0, SEEK_END); bytes.resize((size_t)std::ftell(f)); std::fseek(f, 0, SEEK_SET);
    if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) return false;
    std::fclose(f);
    auto u16 = [&](size_t i) { return (size_t)bytes[i] | (size_t)bytes[i + 1] << 8; };
    for (size_t at = 0; at + 8 <= bytes.size();) { const size_t size = 8 + 4 * u16(at) + 6 * u16(at + 4); if (at + size > bytes.size()) break; starts.push_back(at); at += size; }
    return true;
}
static int judgeMain(const std::vector<std::string>& a)        // <games> <threads> <nodes> <deep> <games to use> <seed> <hash> <side 0> <side 1> ...
{
    if (a.size() < 9) { std::printf("selfplay judge <games> <threads> <nodes per move> <nodes to judge a move> <games to use> <seed> <hash MB> <side 0> <side 1> ...\n"); return 1; }
    std::vector<Side> sides(a.size() - 7);
    for (size_t i = 7; i < a.size(); i++) if (!readSide(a[i], sides[i - 7])) return 1;
    std::vector<u8> bytes; std::vector<size_t> starts;
    if (!readFile(a[0].c_str(), bytes, starts)) return 1;
    std::mt19937_64 rng(std::stoull(a[5])); std::shuffle(starts.begin(), starts.end(), rng);
    starts.resize(std::min(starts.size(), (size_t)std::stoll(a[4])));
    const int threads = std::stoi(a[1]);
    TT::clearThreads = threads; TT::resize(std::stoi(a[6]));
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next{ 0 }; std::mutex mu; std::vector<Tally> total(sides.size()); std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back([&] { judge(bytes, starts, next, mu, sides, std::stoll(a[2]), std::stoll(a[3]), total); });
    for (auto& t : pool) t.join();
    std::printf("%zu games, %lld positions, %.0f s\n", starts.size(), (long long)g_judged, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    for (size_t i = 1; i < sides.size(); i++)
    {
        const double n = (double)std::max<i64>(1, g_judged), mean = total[i].sum / n, se = std::sqrt(std::max(0.0, total[i].squares / n - mean * mean) / n);
        std::printf("%-36s %+.3f +- %.3f  (%.1f errors)  other moves %.1f%%\n", sides[i].name.c_str(), 1000 * mean, 1000 * se, mean / std::max(1e-12, se), 100.0 * (double)total[i].differ / n);
    }
    return 0;
}
#endif

int main(int argc, char** argv)
{
    std::vector<std::string> a(argv + 1, argv + argc);
#ifdef CHESSICAL_TUNE
    if (!a.empty() && a[0] == "judge")
    {
        initBitboards(); initZobrist();
        const char* const file = std::getenv("CHESSICAL_STRONG_NET");
        const bool network = Ev::readNetwork(CHESSICAL_NETWORK) && (file ? Big::load(file) : !*CHESSICAL_STRONG_NETWORK || Big::readNetwork(CHESSICAL_STRONG_NETWORK));
        if (!network) { std::printf("no matching network\n"); return 1; }
        Ev::init();
        a.erase(a.begin());
        return judgeMain(a);
    }
#endif
    const std::string mode = !a.empty() && (a[0] == "tune" || a[0] == "match" || a[0] == "expand" || a[0] == "deepen" || a[0] == "rescore") ? a[0] : "";
    if (!mode.empty()) a.erase(a.begin());
    std::string tuneFile; double iterations = 0, rate = 0;
    if (mode == "tune" && a.size() > 3) { tuneFile = a[0]; iterations = std::stod(a[1]); rate = std::stod(a[2]); a.erase(a.begin(), a.begin() + 3); }
    std::string sides[2];
    if (mode == "match" && a.size() > 2) { sides[0] = a[0]; sides[1] = a[1]; a.erase(a.begin(), a.begin() + 2); }
    std::string games; const bool old = mode == "expand" || mode == "deepen" || mode == "rescore";
    if (old && !a.empty()) { games = a[0]; a.erase(a.begin()); }
    //now: output file, threads, nodes, and then seconds, seed, hash, branches, nodes per branch or percent, seed, hash
    if (a.size() < 5)
    {
        std::printf("selfplay <output file> <threads> <nodes per move> <seconds> <seed> [hash MB] [branches in %%] [nodes per branch]\n"
                    "selfplay tune <numbers> <iterations> <rate> <output file> <threads> <nodes per move> <seconds> <seed> [hash MB] [branches in %%] [nodes per branch]\n"
                    "selfplay match <numbers A> <numbers B> <output file> <threads> <nodes per move> <seconds> <seed> [hash MB]\n"
                    "selfplay expand <games> <output file> <threads> <nodes per branch> <branches in %%> <seed> [hash MB]\n"
                    "selfplay deepen <games> <output file> <threads> <nodes per position> <positions in %%> <seed> [hash MB]\n"
                    "selfplay rescore <games> <output file> <threads> <nodes per position> <games in %%> <seed> [hash MB]\n");
        return 1;
    }
    const int threads = std::stoi(a[1]); const i64 nodes = std::stoll(a[2]); const u64 seed = std::stoull(a[4]);
    std::vector<std::pair<i64, int>> mix;
    if (a[2].find(':') != std::string::npos) { std::stringstream parts(a[2]); std::string part; while (std::getline(parts, part, ',')) { const size_t c = part.find(':'); if (c == std::string::npos) { std::printf("nodes: %s?\n", a[2].c_str()); return 1; } mix.push_back({ std::stoll(part.substr(0, c)), std::stoi(part.substr(c + 1)) }); } }
    if (const char* tree = std::getenv("CHESSICAL_TREE")) g_tree = std::atoi(tree);
    if (const char* loose = std::getenv("CHESSICAL_LOOSE")) g_loose = std::atoll(loose);
    if (const char* siblings = std::getenv("CHESSICAL_SIBLINGS")) g_siblings = std::atoi(siblings);
    if (const char* sane = std::getenv("CHESSICAL_SANE")) g_sane = std::atoi(sane);
    initBitboards(); initZobrist();
    bool network = Ev::readNetwork(CHESSICAL_NETWORK); const char* strongFile = nullptr;
#ifdef CHESSICAL_NETFILE
    if (const char* file = std::getenv("CHESSICAL_NET")) network = Ev::loadNetwork(file);
    strongFile = std::getenv("CHESSICAL_STRONG_NET");
#endif
    network = network && (strongFile ? Big::load(strongFile) : !*CHESSICAL_STRONG_NETWORK || Big::readNetwork(CHESSICAL_STRONG_NETWORK));
    if (!network) { std::printf("no matching network\n"); return 1; }
    Tuner* tuning = nullptr; Numbers playing[2];
#ifdef CHESSICAL_TUNE
    if (const char* name = std::getenv("CHESSICAL_NUMBERS")) if (!readNumbers(name, nullptr, nullptr)) return 1;
    Tuner tuner;
    if (!tuneFile.empty())
    {
        if (!readNumbers(tuneFile.c_str(), &tuner.numbers, &tuner.k)) return 1;
        tuner.file = tuneFile; tuner.iterations = (int)iterations; tuner.speed = rate; tuner.rng.seed(seed * 77 + (u64)tuner.k); tuning = &tuner;
    }
    if (tuning || !sides[0].empty()) g_timeShare = std::getenv("CHESSICAL_TIME_SHARE") ? std::atof(std::getenv("CHESSICAL_TIME_SHARE")) : 0.4;
    const Numbers own = g_numbers;
    for (int i = 0; i < 2 && !sides[0].empty(); i++)
    {
        g_numbers = own;
        const size_t at = sides[i].find('@'); const std::string numbers = sides[i].substr(0, at);
        if (numbers != "-" && !readNumbers(numbers.c_str(), nullptr, nullptr)) return 1;
        playing[i] = g_numbers;
        if (at == std::string::npos) continue;
        auto* w = new (std::align_val_t(64)) Big::Weights; playing[i].net = w;
        if (!Big::load(sides[i].c_str() + at + 1, *w)) { std::printf("can't use %s\n", sides[i].c_str() + at + 1); return 1; }
    }
#else
    sides[0].clear();
#endif
    if (mode == "match" && sides[0].empty()) { std::printf("match needs a build with -DCHESSICAL_TUNE\n"); return 1; }
    if (mode == "tune" && !tuning) { std::printf("tune needs a build with -DCHESSICAL_TUNE\n"); return 1; }
    Ev::init();
    TT::clearThreads = threads; TT::resize(a.size() > 5 ? std::stoi(a[5]) : 32 * threads);
    FILE* file = std::fopen(a[0].c_str(), "ab");
    if (!file) { std::printf("can't write %s\n", a[0].c_str()); return 1; }
    std::mutex mu; std::vector<std::thread> pool;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<u8> bytes; std::vector<size_t> starts; std::atomic<size_t> next{ 0 };
    const Settings o{ nodes, a.size() > 7 ? std::stoll(a[7]) : nodes, std::stod(a[3]), seed, a.size() > 6 ? std::stoi(a[6]) : sides[0].empty() ? 35 : 0, mix };
    if (old)
    {
        FILE* f = std::fopen(games.c_str(), "rb");
        if (!f) { std::printf("can't read %s\n", games.c_str()); return 1; }
        std::fseek(f, 0, SEEK_END); bytes.resize((size_t)std::ftell(f)); std::fseek(f, 0, SEEK_SET);
        if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) return 1;
        std::fclose(f);
        auto u16 = [&](size_t i) { return (size_t)bytes[i] | (size_t)bytes[i + 1] << 8; };
        for (size_t at = 0; at + 8 <= bytes.size();) { const size_t size = 8 + 4 * u16(at) + 6 * u16(at + 4); if (at + size > bytes.size()) break; starts.push_back(at); at += size; }
        for (int t = 0; t < threads; t++) pool.emplace_back([&, t] { expand(bytes, starts, next, file, mu, t, seed, std::stoi(a[3]), nodes, mode == "deepen", mode == "rescore"); });
    }
    else for (int t = 0; t < threads; t++) pool.emplace_back([&, t] { work(file, mu, t, o, tuning, sides[0].empty() ? nullptr : playing); });
    for (auto& t : pool) t.join();
    std::fclose(file);
    if (!sides[0].empty())
    {
        double pairs = 0, mean = 0, var = 0;
        for (int i = 0; i < 5; i++) { pairs += (double)g_pairs[i]; mean += (double)g_pairs[i] * i / 4; }
        mean /= std::max(1.0, pairs);
        for (int i = 0; i < 5; i++) var += (double)g_pairs[i] * (i / 4.0 - mean) * (i / 4.0 - mean);
        const double se = std::sqrt(var) / std::max(1.0, pairs);
        auto elo = [](double x) { x = std::clamp(x, 1e-4, 1 - 1e-4); return -400 * std::log10(1 / x - 1); };
        std::printf("Elo %+.1f [%+.1f, %+.1f]  %.1f%%  pairs %lld %lld %lld %lld %lld  ", elo(mean), elo(mean - 1.96 * se), elo(mean + 1.96 * se), 100 * mean,
                    (long long)g_pairs[0], (long long)g_pairs[1], (long long)g_pairs[2], (long long)g_pairs[3], (long long)g_pairs[4]);
    }
#ifdef CHESSICAL_TUNE
    if (tuning) { tuner.save(); std::printf("iteration %d, ", tuner.k); }
#endif
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); const i64 all = std::max<i64>(1, g_positions + g_branches), n = std::max<i64>(1, g_searches);
    std::printf("%lld games, %lld positions + %lld branches, %.0f per second, depth %.1f, %.0f nodes per search, %.2f Mnps, white %lld draws %lld black %lld\n", (long long)g_games, (long long)g_positions,
                (long long)g_branches, all / s, (double)g_depth / n, (double)g_nodes / n, g_nodes / s / 1e6, (long long)g_results[2], (long long)g_results[1], (long long)g_results[0]);
}
