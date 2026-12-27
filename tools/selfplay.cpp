// selfplay: the selective search plays games against itself and writes them down as training data. Windows and Linux.
//
//   g++ -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -pthread selfplay.cpp -o selfplay          (Windows: add -static)
//
//   selfplay <output file> <threads> <nodes per move> <seconds> <seed> [hash MB] [branches in %] [nodes per branch]
//   selfplay expand <games> <output file> <threads> <nodes per branch> <branches in %> <seed> [hash MB]
//   selfplay deepen <games> <output file> <threads> <nodes per position> <positions in %> <seed> [hash MB]
//
// Every game starts from the normal starting position with 7 to 10 random moves. For some of its positions ("branches") a
// random move is tried too and the position after it is searched: the search meets many positions no game would reach, and
// the network has to know those as well. 100 % are one branch per position on average, 300 % three. The nodes are at least as many
// as asked for: the iteration that reaches them is finished. Positions train can't use (in check, or the best move is a capture or
// promotion) get a quarter of them.
// Built with -DCHESSICAL_TUNE, the environment variable CHESSICAL_NUMBERS names a file with lines "s_<Name> <value> ..." for the search.
// 'expand' adds branches to games that were played before. Its output has the same games, without the scores of the game itself.
// 'deepen' searches positions of the games that train holds back (one game of 64) and their branches again with more nodes: a
// yardstick for networks. The other positions get no score.
//
// A game in the file: u16 number of moves, u8 result (0 black wins, 1 draw, 2 white wins), u8 number of random moves at the
// start, u16 number of branches, u16 0; then for every move u16 move (from, to << 6, special << 12, see TT::move16) and i16 score
// (side to move; 32767 for the random moves, which were not searched); then for every branch u16 n, u16 move, i16 score: the
// position after n moves of the game and that move (+ 32768 if the best answer is a capture or promotion), its score for the side
// to move there. Games are appended whole: a run can be stopped at any time and continued with another seed.
#define main chessical_main
#define CHESSICAL_LEVEL 1
#include "../chessical.cpp"
#undef main
#include <random>
using namespace arch_x86_64_v3_pext;

struct Written { uint16_t move; int16_t score; };
struct Branch { uint16_t ply, move; int16_t score; };
static std::atomic<i64> g_positions{ 0 }, g_branches{ 0 }, g_games{ 0 }, g_nodes{ 0 }, g_depth{ 0 }, g_searches{ 0 }, g_results[3];

struct Player
{
    std::unique_ptr<Searcher> searcher = std::make_unique<Searcher>();
    std::mt19937_64 rng;
    HistorySet none;
    std::vector<Branch> branches;
    int search(const Board& b, const HistorySet& history, int half, i64 nodes, Move& best, bool everywhere = false)
    {
        Searcher& s = *searcher;
        s.reset(b, history, false, nodes * 6);
        s.makeSelective(half);
        const bool inCheck = b.isChecked(b.SideToMove);
        do { s.searchDeeper(); best = s.bestMove(); }
        while (s.complete() && s.depth < 40 && s.nodes < (!everywhere && (inCheck || noisy(best)) ? nodes / 4 : nodes));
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
            Board x; x.play(b, other);
            if (x.isChecked(x.SideToMove)) continue;                          // (the network never judges a position in check)
            Move answer[256]; MoveGen g{ answer, 0 }; g.collectAll(x);
            bool any = false; Board y;
            for (int i = 0; i < g.next && !any; i++) any = y.play(x, answer[i]);
            if (!any) continue;
            none.clear(); none.add(x.ZobristHash);
            Move best; const int v = search(x, none, 0, nodes, best);
            branches.push_back({ (uint16_t)ply, (uint16_t)(TT::move16(other) | (noisy(best) ? 0x8000 : 0)), (int16_t)v });
        }
    }
};

static void work(FILE* file, std::mutex& mu, int id, i64 nodes, double seconds, u64 seed, int branching, i64 branchNodes)
{
    const auto t0 = std::chrono::steady_clock::now();
    Player player; auto& rng = player.rng; rng.seed(seed * 1000003 + (u64)id * 7919);
    auto& branches = player.branches;
    std::vector<Written> game; std::vector<u8> out;
    HistorySet seen;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds)
    {
        Board b; boardFromFen(STARTING_POS_FEN, b);
        const u64 key = rng(); b.ZobristHash ^= key;                      // (results of other games in the table don't fit)
        seen.clear(); seen.add(b.ZobristHash); game.clear(); branches.clear();
        const int random = 7 + (int)(rng() % 4);
        int half = 0, result = -1, won = 0, level = 0;
        for (int ply = 0; ply < 500 && result < 0; ply++)
        {
            Move list[256]; MoveGen gen{ list, 0 }; gen.collectAll(b);
            int n = 0; Board next;
            for (int i = 0; i < gen.next; i++) if (next.play(b, list[i])) list[n++] = list[i];
            if (n == 0) { result = b.isChecked(b.SideToMove) ? (b.SideToMove == WHITE ? 0 : 2) : 1; break; }
            if (half >= 100 || (!(b.Pawns | b.Rooks | b.Queens) && std::popcount(b.Knights | b.Bishops) <= 1)) { result = 1; break; }
            if (ply >= random && std::count(seen.keys.begin(), seen.keys.end(), b.ZobristHash) >= 2) { result = 1; break; }
            Move m; int score = 32767;
            if (ply < random) m = list[rng() % n];
            else
            {
                score = player.search(b, seen, half, nodes, m);
                if (m.isNull()) m = list[0];
                if (ply == random && std::abs(score) > 350) break;        // the random moves have already decided the game
                const int white = b.SideToMove * score;
                won = white >= 1200 ? std::max(1, won + 1) : white <= -1200 ? std::min(-1, won - 1) : 0;
                level = ply > 90 && std::abs(score) <= 4 ? level + 1 : 0;
                if (won >= 5) result = 2; else if (won <= -5) result = 0; else if (level >= 16) result = 1;
            }
            if (ply >= random) player.branch(b, list, n, m, ply, branching, branchNodes);
            game.push_back({ (uint16_t)TT::move16(m), (int16_t)score });
            next.play(b, m); b = next;
            half = m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? half + 1 : 0;
            if (half == 0) seen.clear();
            seen.add(b.ZobristHash);
        }
        TT::generation++;                                                 // (any thread may: it only decides which entries are replaced first)
        if (result < 0 || (int)game.size() <= random + 4) continue;
        const uint16_t count = (uint16_t)game.size(), more = (uint16_t)branches.size();
        const u8 head[8] = { (u8)(count & 255), (u8)(count >> 8), (u8)result, (u8)random, (u8)(more & 255), (u8)(more >> 8), 0, 0 };
        out.insert(out.end(), head, head + 8);
        out.insert(out.end(), (const u8*)game.data(), (const u8*)(game.data() + game.size()));
        out.insert(out.end(), (const u8*)branches.data(), (const u8*)(branches.data() + branches.size()));
        g_games++; g_positions += count - random; g_branches += more; g_results[result]++;
        if (out.size() > 1 << 16) { std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file); out.clear(); }
    }
    std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file);
}

// adds branches to the games [from, to) of a file
static void expand(const std::vector<u8>& bytes, const std::vector<size_t>& games, std::atomic<size_t>& next, FILE* file, std::mutex& mu, int id, u64 seed, int branching, i64 branchNodes, bool deepen)
{
    Player player; player.rng.seed(seed * 1000003 + (u64)id * 7919);
    HistorySet seen;
    auto u16 = [&](size_t i) { return (int)bytes[i] | (int)bytes[i + 1] << 8; };
    std::vector<Written> game; std::vector<u8> out;
    for (size_t block; (block = next.fetch_add(16)) < games.size();)
        for (size_t g = block; g < std::min(games.size(), block + 16); g++)
        {
            const size_t p = games[g]; const int count = u16(p), random = bytes[p + 3], old = u16(p + 4);
            if (deepen)
            {
                u64 name = 0; for (int i = 0; i < std::min(count, 12); i++) name = (name ^ (u64)u16(p + 8 + 4 * (size_t)i)) * 0x9E3779B97F4A7C15ULL + 1;
                if (name >> 58 != 0) continue;                           // (the same rule as in train.cpp)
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
                    if (ply >= random && (int)(player.rng() % 100) < branching && std::abs((int16_t)u16(p + 10 + 4 * (size_t)ply)) < 5000) score = player.search(b, seen, half, branchNodes, best, true);
                    for (; at < old && u16(p + 8 + 4 * (size_t)count + 6 * (size_t)at) == ply; at++)
                    {
                        const int code = u16(p + 10 + 4 * (size_t)count + 6 * (size_t)at);
                        if ((int)(player.rng() % 100) >= branching || (code & 0x8000)) continue;
                        Board x; x.play(b, TT::fromMove16(b, (u32)code));
                        player.none.clear(); player.none.add(x.ZobristHash);
                        const int v = player.search(x, player.none, 0, branchNodes, best, true);
                        player.branches.push_back({ (uint16_t)ply, (uint16_t)code, (int16_t)v });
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

int main(int argc, char** argv)
{
    const bool deepen = argc > 7 && std::string(argv[1]) == "deepen", expanding = deepen || (argc > 7 && std::string(argv[1]) == "expand");
    if (argc < 6) { std::printf("selfplay <output file> <threads> <nodes per move> <seconds> <seed> [hash MB] [branches in %%] [nodes per branch]\n"
                                "selfplay expand <games> <output file> <threads> <nodes per branch> <branches in %%> <seed> [hash MB]\n"
                                "selfplay deepen <games> <output file> <threads> <nodes per position> <positions in %%> <seed> [hash MB]\n"); return 1; }
    const char* const name = argv[expanding ? 3 : 1]; const int threads = std::atoi(argv[expanding ? 4 : 2]);
    initBitboards(); initZobrist();
    bool network = Ev::readNetwork(CHESSICAL_NETWORK);
#ifdef CHESSICAL_NETFILE
    if (const char* file = std::getenv("CHESSICAL_NET")) network = Ev::loadNetwork(file);
    if (const char* file = std::getenv("CHESSICAL_STRONG_NET")) network = network && Big::load(file);
#endif
    if (!network) { std::printf("no matching network\n"); return 1; }
#ifdef CHESSICAL_TUNE
    if (const char* name = std::getenv("CHESSICAL_NUMBERS"))
    {
        FILE* f = std::fopen(name, "r"); if (!f) { std::printf("can't read %s\n", name); return 1; }
        char line[256], number[64]; double value; int set = 0;
        while (std::fgets(line, sizeof line, f))
        {
            if (std::sscanf(line, "s_%63s %lf", number, &value) != 2) continue;
            bool known = false;
#define X(n, v) if (!std::strcmp(number, #n)) { Tune::S_##n = (int)std::lround(value); known = true; }
            CHESSICAL_STRONG_TUNABLES(X)
#undef X
            if (!known) { std::printf("%s: no such number\n", number); return 1; }
            set++;
        }
        std::fclose(f); std::printf("%d numbers from %s\n", set, name);
    }
#endif
    Ev::init();
    const int hashAt = expanding ? 8 : 6;
    TT::clearThreads = threads; TT::resize(argc > hashAt ? std::atoi(argv[hashAt]) : 32 * threads);
    FILE* file = std::fopen(name, "ab");
    if (!file) { std::printf("can't write %s\n", name); return 1; }
    std::mutex mu; std::vector<std::thread> pool;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<u8> bytes; std::vector<size_t> games; std::atomic<size_t> next{ 0 };
    if (expanding)
    {
        FILE* f = std::fopen(argv[2], "rb");
        if (!f) { std::printf("can't read %s\n", argv[2]); return 1; }
        std::fseek(f, 0, SEEK_END); bytes.resize((size_t)std::ftell(f)); std::fseek(f, 0, SEEK_SET);
        if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) return 1;
        std::fclose(f);
        auto u16 = [&](size_t i) { return (size_t)bytes[i] | (size_t)bytes[i + 1] << 8; };
        for (size_t at = 0; at + 8 <= bytes.size();) { const size_t size = 8 + 4 * u16(at) + 6 * u16(at + 4); if (at + size > bytes.size()) break; games.push_back(at); at += size; }
        const i64 nodes = std::atoll(argv[5]); const int branching = std::atoi(argv[6]); const u64 seed = std::strtoull(argv[7], nullptr, 10);
        for (int t = 0; t < threads; t++) pool.emplace_back([&, t, nodes, branching, seed] { expand(bytes, games, next, file, mu, t, seed, branching, nodes, deepen); });
    }
    else
    {
        const i64 nodes = std::atoll(argv[3]); const double seconds = std::atof(argv[4]); const u64 seed = std::strtoull(argv[5], nullptr, 10);
        const int branching = argc > 7 ? std::atoi(argv[7]) : 35; const i64 branchNodes = argc > 8 ? std::atoll(argv[8]) : nodes;
        for (int t = 0; t < threads; t++) pool.emplace_back([&, t, nodes, seconds, seed, branching, branchNodes] { work(file, mu, t, nodes, seconds, seed, branching, branchNodes); });
    }
    for (auto& t : pool) t.join();
    std::fclose(file);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); const i64 all = std::max<i64>(1, g_positions + g_branches), n = std::max<i64>(1, g_searches);
    std::printf("%lld games, %lld positions + %lld branches, %.0f per second, depth %.1f, %.0f nodes per search, %.2f Mnps, white %lld draws %lld black %lld\n", (long long)g_games, (long long)g_positions,
                (long long)g_branches, all / s, (double)g_depth / n, (double)g_nodes / n, g_nodes / s / 1e6, (long long)g_results[2], (long long)g_results[1], (long long)g_results[0]);
}
