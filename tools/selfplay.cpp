// selfplay: the selective search plays games against itself and writes them down as training data. Windows and Linux.
//
//   g++ -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -pthread selfplay.cpp -o selfplay          (Windows: add -static)
//
//   selfplay <output file> <threads> <nodes per move> <seconds> <seed> [hash MB]
//
// A game in the file: u16 number of moves, u8 result (0 black wins, 1 draw, 2 white wins), u8 number of random moves at the
// start; then for every move u16 move (from, to << 6, special << 12, see TT::move16) and i16 score (side to move; 32767 for the
// random moves, which were not searched). All games start from the normal starting position, so 4 bytes per position are
// enough. Games are appended whole: a run can be stopped at any time and continued with another seed.
#define main chessical_main
#define CHESSICAL_LEVEL 1
#include "../chessical.cpp"
#undef main
#include <random>
using namespace arch_x86_64_v3_pext;

struct Written { uint16_t move; int16_t score; };
static std::atomic<i64> g_positions{ 0 }, g_games{ 0 }, g_nodes{ 0 }, g_depth{ 0 }, g_results[3];

static void work(FILE* file, std::mutex& mu, int id, i64 nodes, double seconds, u64 seed)
{
    const auto t0 = std::chrono::steady_clock::now();
    auto searcher = std::make_unique<Searcher>();
    std::mt19937_64 rng(seed * 1000003 + (u64)id * 7919);
    std::vector<Written> game; std::vector<u8> out;
    HistorySet seen;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds)
    {
        Board b; boardFromFen(STARTING_POS_FEN, b);
        const u64 key = rng(); b.ZobristHash ^= key;                      // (results of other games in the table don't fit)
        seen.clear(); seen.add(b.ZobristHash); game.clear();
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
                Searcher& s = *searcher;
                s.reset(b, seen, false, nodes * 6);
                s.makeSelective(half);
                do s.searchDeeper(); while (s.complete() && s.depth < 40 && s.nodes < nodes);
                m = s.bestMove(); score = b.SideToMove * s.score;
                if (m.isNull()) m = list[0];
                g_nodes += s.nodes; g_depth += s.depth;
                if (ply == random && std::abs(score) > 350) break;        // the random moves have already decided the game
                const int white = b.SideToMove * score;
                won = white >= 1500 ? std::max(1, won + 1) : white <= -1500 ? std::min(-1, won - 1) : 0;
                level = ply > 90 && std::abs(score) <= 4 ? level + 1 : 0;
                if (won >= 5) result = 2; else if (won <= -5) result = 0; else if (level >= 16) result = 1;
            }
            game.push_back({ (uint16_t)TT::move16(m), (int16_t)score });
            next.play(b, m); b = next;
            half = m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? half + 1 : 0;
            if (half == 0) seen.clear();
            seen.add(b.ZobristHash);
        }
        TT::generation++;                                                 // (any thread may: it only decides which entries are replaced first)
        if (result < 0 || (int)game.size() <= random + 4) continue;
        const uint16_t count = (uint16_t)game.size(); const u8 head[4] = { (u8)(count & 255), (u8)(count >> 8), (u8)result, (u8)random };
        out.insert(out.end(), head, head + 4);
        out.insert(out.end(), (const u8*)game.data(), (const u8*)(game.data() + game.size()));
        g_games++; g_positions += count - random; g_results[result]++;
        if (out.size() > 1 << 16) { std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file); out.clear(); }
    }
    std::lock_guard<std::mutex> lock(mu); std::fwrite(out.data(), 1, out.size(), file); std::fflush(file);
}

int main(int argc, char** argv)
{
    if (argc < 6) { std::printf("selfplay <output file> <threads> <nodes per move> <seconds> <seed> [hash MB]\n"); return 1; }
    const int threads = std::atoi(argv[2]); const i64 nodes = std::atoll(argv[3]); const double seconds = std::atof(argv[4]); const u64 seed = std::strtoull(argv[5], nullptr, 10);
    initBitboards(); initZobrist();
    bool network = Ev::readNetwork(CHESSICAL_NETWORK);
#ifdef CHESSICAL_NETFILE
    { const char* file = std::getenv("CHESSICAL_NET"); network = Ev::loadNetwork(file ? file : "chessical.net"); }
#endif
    if (!network) { std::printf("no matching network\n"); return 1; }
    Ev::init();
    TT::clearThreads = threads; TT::resize(argc > 6 ? std::atoi(argv[6]) : 32 * threads);
    FILE* file = std::fopen(argv[1], "ab");
    if (!file) { std::printf("can't write %s\n", argv[1]); return 1; }
    std::mutex mu; std::vector<std::thread> pool;
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; t++) pool.emplace_back([&, t] { work(file, mu, t, nodes, seconds, seed); });
    for (auto& t : pool) t.join();
    std::fclose(file);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); const i64 n = std::max<i64>(1, g_positions);
    std::printf("%lld games, %lld positions, %.0f per second, depth %.1f, %.0f nodes per move, %.2f Mnps, white %lld draws %lld black %lld\n", (long long)g_games, (long long)g_positions, n / s,
                (double)g_depth / n, (double)g_nodes / n, g_nodes / s / 1e6, (long long)g_results[2], (long long)g_results[1], (long long)g_results[0]);
}
