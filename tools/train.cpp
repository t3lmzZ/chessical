// train: trains the network of strong mode on the games of selfplay. CPU only. Windows and Linux.
//
//   g++ -std=c++20 -O3 -DNDEBUG -DCHESSICAL_DEV -DCHESSICAL_NETFILE -pthread train.cpp -o train        (Windows: add -static; a CPU with
//   AVX-512: add -DTRAIN_AVX512. Not -march=native, chessical.cpp chooses its instruction sets itself)
//
//   train files=<a.gam,b.gam,...> out=<name> [init=<x.flt>] [teacher=<positions per game position>] [epochs=10] [lr=0.001] [lrend=0.01]
//         [lambda=0.75] [k=0] [batch=16384] [max=<positions>] [power=2] [seed=1] [branch=1] [games=0] [areas=1] [blend=0] [checkfiles=<n>]
//
//   branch    0: only positions of the games; 2: not those a refuted branch leads to (see selfplay.cpp)
//   hold=64   one of so many games is held back to check. 1: all of them - nothing is trained, only the errors of the present evaluation shown
//   follow=0  0.6: the score of a position of a game is averaged with those of the moves after it (0.4 of its own, 0.6 of the average that
//             starts one move later). That comes 14% closer to the scores of very long searches, for nothing
//   ensemble=<a.cbn,b.cbn,...>  networks whose average evaluation helps to train this one. With teacher they are the teacher. Without:
//   small=0   0.12: with this weight the evaluation of the exact mode (its tables and its network, trained on other games) is one of the teachers,
//             reduced to smallscale=0.87 of its size
//   mix=0     this share of the score of a position comes from them: they are less exact, but not misled by the tactics of a single position
//   extra=0   so many more positions per position of a game, after one or two random moves, that only they have judged
//   branchtimes=1, furthertimes=1   how often the positions after a branch, and further on in it, are used
//   noisy=0   1: also positions of games whose best move is a capture or promotion; 2: such branches, too
//   dump=<file>  writes kind, score, result and present evaluation of every position held back, 16 bits each
//   convert=<x.flt> out=<name>   only writes the network for the engine (<name>.cbn) once more, from the numbers as trained
//   convert=<x.flt,y.flt,...> out=<name>   the average of the numbers of several networks that started from the same one (init=) and saw
//             the positions in another order (seed=). It is better than each of them: what each learned by chance averages out
//   share=1   only this share of the games, chosen by seed. For several networks that are averaged afterwards (see convert): they have to
//             differ in the games they learned from, another order of the same games changes next to nothing
//   most=5000 positions with a score farther from 0 than this are left out
//   together=1   for positions after different moves of the same one (see CHESSICAL_SIBLINGS in selfplay.cpp): how much of what the present network
//             (CHESSICAL_STRONG_NET) misjudges in all of them alike the scores keep. 0: they only teach to tell these positions apart
//   apart=1, common=1   positions after different moves of the same one again: how much the differences between their errors count, and how much
//             the error they have in common. apart=3: what the search needs most, to tell such positions apart, counts three times
//   resolve=0   1: a move after which the best answer is a capture belongs to its group, too: with the first quiet position on the best line after
//             it, whose evaluation is what the search finds for that move. Without this, half of the alternatives aren't compared with the others
//   block=1   so many positions that follow one another in the files stay together when they are mixed (16 with apart or common, so that
//             most of these groups are whole)
//   checkfiles=n   only the games of the first n files are used to check (those held back from the other files are left out)
//   even=0    1: positions count the less, the farther the network is off with that number of pieces (its error on the positions to check, before
//             the training). With 20 pieces it is four times that of the opening, and without this the opening hardly counts. 0.5: half of the way
//   average=1   0.4: from this part of the training on the rate stays as it is, and the network written is the average of all its states
//             from there on
//   out       writes <name>.flt (the numbers as trained, to go on from) and <name>.cbn (for the engine)
//   teacher   instead of the scores of the games: imitate the present evaluation on positions after 0 to 3 random moves. Such
//             positions cost next to nothing, and a network that starts from there needs far fewer games
//   tree=0    with teacher: 300: the positions to imitate are not those after random moves, but ones that a search with 300 nodes from the game
//             position has judged itself: exactly what the network is asked in a game. every=2: only from every second game position
//   cache=<file>  the positions are written to this file, or read from it if it is there (32 bytes each): for several networks with the same lessons
//   blend=0   the evaluation to imitate: this share of the small network's (that of the exact search), the rest from the network named in
//             CHESSICAL_STRONG_NET. Two networks that learned from different games know more together than each of them
//   games=1   with teacher: the scores of the games, too. The imitation then keeps the network from learning few games by heart
//   areas=1   how fast the areas' own part of the rows learns, as a share of the rate; 0: only the rows shared by all king
//             areas learn (for little data)
//             <name>.best.cbn and .flt are the state with the smallest error on the games held back
//   lambda    how much the score counts, the rest is the result of the game
//   k         centipawns per logistic unit; 0: the value that predicts the results of these games best
//
// The network: every piece on its square adds a row of H numbers to the neurons of each side; a side has its own rows for each area
// its king can stand in (rows shared by all areas plus a part of their own, so that rare areas learn from the others, too). The
// neurons are limited to 0 .. 1 and squared; output weights add them up, themselves the sum of three rows chosen by Board::outputRows
// (number of pieces and passed pawns; attacked pieces; danger to the kings).
// Work is divided by neurons, not by positions: a thread owns COLS neurons with all their weights, which fit into its own cache.
#define main chessical_main
#define CHESSICAL_LEVEL 1
#define CHESSICAL_TUNE_PER_THREAD      // (the network in use can be changed)
#define CHESSICAL_SAMPLE               // (positions a search has judged, see tree)
#define CHESSICAL_SAMPLES 16
#include "../chessical.cpp"
#undef main
#include <map>
#include <numeric>
#include <random>
using namespace arch_x86_64_v3_pext;

#ifndef COLS
#define COLS 128
#endif
constexpr int H = Big::Hidden, A = Big::Areas, O = Big::Rows, G = Big::Groups, T = H / COLS, LANES = 16;
#ifndef TRAIN_SUB
#define TRAIN_SUB 2048
#endif
constexpr int SUB = TRAIN_SUB;                        // positions worked on at once
static_assert(H % COLS == 0 && COLS % LANES == 0 && (A == 1 || A == 4 || A == 6 || A == 8 || A == 16));
typedef float Vf __attribute__((vector_size(64)));
#define TRAIN_INLINE static inline __attribute__((always_inline))

// ---- positions
struct Position { u64 occupied; u8 pieces[16]; int16_t score; u8 result, own, other, rows[G]; };   // seen by the side to move; result 3: unknown, + 4: the next one comes from the same position, + 8: with the other side to move than after one move
static_assert(sizeof(Position) == 32);
static u8 g_area[64];
static int areaOf(int areas, int sq)           // the king's area, seen from its own end. 0: the outer files
{
    int f = sq & 7, r = sq >> 3; if (f > 3) f = 7 - f;
    return areas == 1 ? 0 : areas == 4 ? (r == 0 ? (f < 2 ? 0 : 1) : r == 1 ? 2 : 3)
         : areas == 6 ? (r == 0 ? std::max(0, f - 1) : std::min(r + 2, 5))
         : areas == 8 ? (r == 0 ? std::max(0, f - 1) : r == 1 ? (f < 2 ? 3 : 4) : std::min(r + 3, 7))
         : (r < 2 ? 4 * r + f : 8 + 2 * (r < 4 ? r - 2 : r < 6 ? 2 : 3) + (f > 1));                                       // 16 areas
}
static void initAreas() { for (int sq = 0; sq < 64; sq++) g_area[sq] = (u8)areaOf(A, sq); }
static Position positionOf(const Board& b, int score, int result)       // result: 0 .. 2 for white
{
    Position p{};
    const bool white = b.SideToMove == WHITE;
    const int turn = white ? 0 : 56;
    const u64 occ = b.White | b.Black;
    p.occupied = white ? occ : __builtin_bswap64(occ);
    int n = 0;
    for (u64 x = p.occupied; x; x = ClearLSB(x), n++)
    {
        const int sq = LSB(x), piece = b.getPiece(sq ^ turn), type = (piece >> 2) - 1, theirs = ((piece & P::ColorMask) == P::White) != white;
        p.pieces[n >> 1] |= (u8)((type | theirs << 3) << (4 * (n & 1)));
        if (type == 5) (theirs ? p.other : p.own) = (u8)sq;
    }
    p.score = (int16_t)score;
    uint16_t rows[G]; b.outputRows(rows); for (int i = 0; i < G; i++) p.rows[i] = (u8)(rows[i] - Big::GroupAt[i]);
    p.result = (u8)(result > 2 ? 3 : white ? result : 2 - result);
    return p;
}

struct Options
{
    std::map<std::string, std::string> v;
    std::string str(const char* n, const char* d = "") const { auto i = v.find(n); return i == v.end() ? d : i->second; }
    double num(const char* n, double d) const { auto i = v.find(n); return i == v.end() ? d : std::stod(i->second); }
};

static double g_blend = 0;
static int staticEval(Board& b)
{
    static thread_local Board::NetCache small; static thread_local std::unique_ptr<Board::BigCache> big;
    int large = 0;
    if (Big::ready) { if (!big) { big = std::make_unique<Board::BigCache>(); Board::clearCache(*big); } b.refreshBig(*big); large = b.bigScore(); if (g_blend == 0) return large; }
    if (!small.valid) Board::clearCache(small);
    b.refreshNet(small);
    return Big::ready ? (int)std::lround((1 - g_blend) * large + g_blend * b.signedScore()) : b.signedScore();
}

// several networks together: the average of their evaluations
static std::vector<std::unique_ptr<Big::Weights>> g_ensemble; static double g_small = 0, g_smallScale = 0.87;
static int ensembleEval(Board& b)
{
    static thread_local std::vector<std::unique_ptr<Board::BigCache>> caches;
    int sum = 0;
    for (size_t i = 0; i < g_ensemble.size(); i++)
    {
        Big::current = g_ensemble[i].get();
        if (caches.size() <= i) { caches.push_back(std::make_unique<Board::BigCache>()); Board::clearCache(*caches[i]); }
        b.refreshBig(*caches[i]); sum += b.bigScore();
    }
    Big::current = &Big::network;
    if (g_small == 0) return sum / (int)g_ensemble.size();
    static thread_local Board::NetCache small; if (!small.valid) Board::clearCache(small);
    b.refreshNet(small);
    return (int)std::lround((1 - g_small) * sum / (double)g_ensemble.size() + g_small * g_smallScale * b.signedScore());
}

// 'count' positions that a search of this many nodes judges, each with the opinion of the ensemble or of the present network
template <class F> static void fromTree(const Board& b, i64 nodes, int count, int thread, F&& put)
{
    static thread_local std::unique_ptr<Searcher> searcher; static thread_local HistorySet none;
    if (!searcher) { searcher = std::make_unique<Searcher>(); u64 k = 2 * (u64)thread * CHESSICAL_SAMPLES + 1; for (auto& one : searcher->sample) { one.random *= k; k += 2; } }
    none.clear(); none.add(b.ZobristHash);
    searcher->reset(b, none, false, nodes * 6); searcher->makeSelective(0);
    for (auto& one : searcher->sample) { one.judged = 0; one.ply = 0; }
    do searcher->searchDeeper(); while (searcher->complete() && searcher->depth < 30 && searcher->nodes < nodes);
    int done = 0; const auto opinion = [](Board& x) { return std::clamp(g_ensemble.empty() ? staticEval(x) : ensembleEval(x), -4000, 4000); };
    for (const auto& one : searcher->sample)
    {
        if (one.ply == 0 || done == count) continue;
        Board x = b, y;
        for (int i = 0; i < one.ply; i++) { y.play(x, one.path[i]); x = y; }
        if (!x.isChecked(x.SideToMove)) { put(x, opinion(x), 3, 0); done++; }
    }
    for (; done < count; done++) { Board x = b; put(x, opinion(x), 3, 0); }              // (hardly ever: nothing else to be had)
}

// reads the games and turns them into positions, all threads at once. Twice: the first time they are only counted, so that the memory
// for hundreds of millions of positions is needed once
static void readGames(const Options& o, std::vector<Position>& train, std::vector<Position>& check)
{
    std::vector<u8> bytes; size_t checkEnd = 0, all = 0; int filesLeft = (int)o.num("checkfiles", 1e6);
    std::vector<std::pair<FILE*, size_t>> files;
    std::stringstream names(o.str("files")); std::string name;
    while (std::getline(names, name, ','))
    {
        FILE* f = std::fopen(name.c_str(), "rb");
        if (!f) { std::printf("can't read %s\n", name.c_str()); std::exit(1); }
        std::fseek(f, 0, SEEK_END); files.push_back({ f, (size_t)std::ftell(f) }); all += files.back().second; std::fseek(f, 0, SEEK_SET);
    }
    bytes.resize(all); all = 0;
    for (auto [f, n] : files)
    {
        if (std::fread(bytes.data() + all, 1, n, f) != n) std::exit(1);
        std::fclose(f); all += n;
        if (filesLeft-- > 0) checkEnd = all;
    }
    std::vector<size_t> games; size_t at = 0;
    auto u16 = [&](size_t i) { return (int)bytes[i] | (int)bytes[i + 1] << 8; };
    while (at + 8 <= bytes.size()) { const size_t size = 8 + 4 * (size_t)u16(at) + 6 * (size_t)u16(at + 4); if (at + size > bytes.size()) break; games.push_back(at); at += size; }
    const int teacher = (int)o.num("teacher", 0), games_ = (int)o.num("games", 0), useBranches = (int)o.num("branch", 1); const u64 seed = (u64)o.num("seed", 1);
    FILE* const dump = o.str("dump").empty() ? nullptr : std::fopen(o.str("dump").c_str(), "wb");       // one thread then, for the order
    const int threads = dump ? 1 : (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<Position>> held(threads); std::atomic<size_t> next{ 0 }; std::atomic<i64> bad{ 0 };
    std::vector<size_t> place(games.size() / 64 + 2, 0);          // where the positions of every 64 games start
    const double givenK = o.num("k", 0) > 0 ? o.num("k", 0) : 163, givenLambda = o.num("lambda", 0.75);
    struct Errors { double sum[3] = {}; i64 n[3] = {}; };                                    // positions of games, after a branch, further on in it
    std::vector<Errors> present(threads);                         // the errors of the engine's present evaluation on the games held back
    const u64 oneOf = (u64)std::max(1.0, o.num("hold", 64)); const double follow = o.num("follow", 0), share = o.num("share", 1), together = o.num("together", 1); const bool resolve = o.num("resolve", 0) > 0;
    const i64 tree = (i64)o.num("tree", 0); const size_t every = (size_t)std::max(1.0, o.num("every", 1));
    if (tree > 0) { if (teacher > CHESSICAL_SAMPLES) { std::printf("tree: teacher=%d at most\n", CHESSICAL_SAMPLES); std::exit(1); } TT::clearThreads = threads; TT::resize(256); } const int farthest = (int)o.num("most", 5000);
    const double mix = o.num("mix", 0), extra = o.num("extra", 0); const int noisy = (int)o.num("noisy", 0), branchTimes = (int)o.num("branchtimes", 1), furtherTimes = (int)o.num("furthertimes", 1);
    { std::stringstream list(o.str("ensemble")); std::string net; while (std::getline(list, net, ',')) { g_ensemble.push_back(std::make_unique<Big::Weights>()); if (!Big::load(net.c_str(), *g_ensemble.back())) { std::printf("can't use %s\n", net.c_str()); std::exit(1); } } }
    if ((mix > 0 || extra > 0) && g_ensemble.empty()) { std::printf("mix and extra need an ensemble\n"); std::exit(1); }
    auto read = [&](int t, bool write)
    {
        for (size_t block; (block = next.fetch_add(64)) < games.size();)
        {
            size_t at = write ? place[block / 64] : 0;
            for (size_t g = block; g < std::min(games.size(), block + 64); g++)
            {
                const size_t p = games[g]; const int count = u16(p), result = bytes[p + 2], random = bytes[p + 3], branches = u16(p + 4);
                u64 name = 0; for (int i = 0; i < std::min(count, 12); i++) name = (name ^ (u64)u16(p + 8 + 4 * (size_t)i)) * 0x9E3779B97F4A7C15ULL + 1;
                const bool hold = oneOf == 64 ? name >> 58 == 0 : (name >> 40) % oneOf == 0;      // chosen by its first moves: the same game in every file
                if (hold && (p >= checkEnd || !write)) continue;
                if (!hold && share < 1 && (double)(((seed * 0x9E3779B97F4A7C15ULL ^ (u64)(g + 1) * 0xC2B2AE3D27D4EB4FULL) * 0xD6E8FEB86659FD93ULL) >> 44) >= share * (1 << 20)) continue;
                auto put = [&](Board& x, int score, int result, int kind)
                {
                    if (!hold)
                    {
                        if (write && mix > 0 && kind < 3)
                        {
                            const double v = (1 - mix) / (1 + std::exp(-score / givenK)) + mix / (1 + std::exp(-ensembleEval(x) / givenK));
                            score = (int)std::lround(std::clamp(givenK * std::log(v / (1 - v)), -4000.0, 4000.0));
                        }
                        if (write) train[at] = positionOf(x, score, result);
                        at++; return;
                    }
                    held[t].push_back(positionOf(x, score, result));
                    if (teacher > 0 && !games_) return;
                    const bool white = x.SideToMove == WHITE;
                    const int now = staticEval(x);
                    if (dump) { const int16_t line[4] = { (int16_t)kind, (int16_t)score, (int16_t)(result > 2 ? 3 : white ? result : 2 - result), (int16_t)now }; std::fwrite(line, 2, 4, dump); }
                    const double p = 1 / (1 + std::exp(-now / givenK)), y = 1 / (1 + std::exp(-score / givenK));
                    const double e = p - (result > 2 ? y : givenLambda * y + (1 - givenLambda) * (white ? result : 2 - result) * 0.5);
                    present[t].sum[kind] += e * e; present[t].n[kind]++;
                };
                std::mt19937_64 rng(teacher || extra > 0 ? seed * 1000003 + (u64)g * 7919 : 0);      // (both times the same)
                Board b; boardFromFen(STARTING_POS_FEN, b);
                static thread_local std::vector<int> smooth; smooth.assign((size_t)count, 0);
                struct Member { Board x; int v, side; }; static thread_local std::vector<Member> group;
                if (follow > 0 && !hold && write)                 // the chances to win from here on: this score, the next one, ... , each counting less
                {
                    double v = -1;                                // (white's)
                    for (int i = count - 1; i >= random; i--)
                    {
                        const int coded = (int)(int16_t)u16(p + 10 + 4 * (size_t)i), s = std::clamp(coded > 10000 && coded < 30000 ? coded - 16000 : coded, -3000, 3000), side = i & 1 ? -1 : 1;     // (+ 16000: see selfplay rescore)
                        const double w = 1 / (1 + std::exp(-side * s / givenK));
                        v = v < 0 ? w : (1 - follow) * w + follow * v;
                        smooth[(size_t)i] = side * (int)std::lround(std::clamp(givenK * std::log(v / (1 - v)), -3000.0, 3000.0));
                    }
                }
                int branch = 0;
                for (int i = 0; i < count; i++)
                {
                    const Move m = TT::fromMove16(b, (u32)u16(p + 8 + 4 * i));
                    if (m.isNull()) { bad += write; break; }
                    const int score = (int16_t)u16(p + 10 + 4 * i);
                    if (teacher > 0 && !(games_ && hold) && tree > 0)
                    {
                        if (((size_t)i + g) % every == 0)
                        {
                            if (!write) at += teacher;            // (always so many: what a search does depends on the other threads)
                            else fromTree(b, tree, teacher, t, put);
                        }
                    }
                    else if (teacher > 0 && !(games_ && hold))    // (the check is always on the games then)
                    {
                        for (int k = 0; k < teacher; k++)
                        {
                            Board x = b;
                            for (int deviate = (int)(rng() % 4); deviate > 0; deviate--)
                            {
                                Move list[256]; MoveGen gen{ list, 0 }; gen.collectAll(x);
                                int n = 0; Board y;
                                for (int j = 0; j < gen.next; j++) if (y.play(x, list[j])) list[n++] = list[j];
                                if (!n) break;
                                y.play(x, list[rng() % n]); x = y;
                            }
                            if (x.isChecked(x.SideToMove)) continue;
                            const int v = g_ensemble.empty() ? staticEval(x) : ensembleEval(x);
                            if (std::abs(v) < 4000) put(x, v, 3, 0);
                        }
                    }
                    if (teacher == 0 || games_)
                    {
                        if (i >= random && std::abs(score) < (hold ? 5000 : farthest) && (noisy > 0 || (m.isQuiet() && !(m.flags >= P::KnightPromotion && m.flags < P::CastleShort))) && !b.isChecked(b.SideToMove)) put(b, follow > 0 && !hold ? smooth[(size_t)i] : score, result, 0);
                        Board side; group.clear(); int plies = 0;
                        for (bool known = false; branch < branches; branch++)
                        {
                            const size_t q = p + 8 + 4 * (size_t)count + 6 * (size_t)branch;
                            const bool goesOn = u16(q) == 0xFFFF;                    // from the branch before it
                            if (!goesOn && u16(q) != i) break;
                            if (goesOn && !known) continue;
                            const int code = u16(q + 2), v = (int16_t)u16(q + 4);
                            const Board from = goesOn ? side : b;
                            const Move other = TT::fromMove16(from, (u32)(code & 0x7FFF));
                            known = !other.isNull();
                            if (!known) continue;
                            side.play(from, other); plies = goesOn ? plies + 1 : 0;
                            if (!useBranches || ((code & 0x8000) && noisy < 2) || std::abs(v) >= (hold ? 5000 : farthest) || (goesOn && useBranches == 2)) continue;
                            if (side.isChecked(side.SideToMove)) continue;
                            if (!hold && (!goesOn || resolve)) { group.push_back({ side, v, plies & 1 ? -1 : 1 }); continue; }
                            for (int n = 0; n < (hold ? 1 : goesOn ? furtherTimes : branchTimes); n++) put(side, v, 3, goesOn ? 2 : 1);
                        }
                        double off = 0;                                          // how far the network is off on average, in chances to win
                        const auto chance = [&](double x) { return 1 / (1 + std::exp(-x / givenK)); };
                        if (write && together < 1 && group.size() > 1) { for (auto& [x, v, way] : group) off += way * (chance(v) - chance(staticEval(x))); off /= (double)group.size(); }
                        for (int n = 0; n < branchTimes; n++)
                            for (size_t c = 0; c < group.size(); c++)
                            {
                                auto& [x, v, way] = group[c];
                                const double t = std::clamp(chance(v) - way * (1 - together) * off, 1e-6, 1 - 1e-6);
                                put(x, together < 1 && group.size() > 1 && write ? (int)std::lround(std::clamp(givenK * std::log(t / (1 - t)), -4900.0, 4900.0)) : v, 3, 1);
                                if (write) train[at - 1].result |= (u8)((c + 1 < group.size() ? 4 : 0) | (way < 0 ? 8 : 0));
                            }
                    }
                    if (extra > 0 && !hold && i >= random)              // positions nobody has searched, after one or two random moves: the ensemble's opinion
                        for (int left = (int)extra + ((double)(rng() % 1000) < 1000 * (extra - std::floor(extra))); left > 0; left--)
                        {
                            Board x = b;
                            for (int deviate = 1 + (int)(rng() % 2); deviate > 0; deviate--)
                            {
                                Move list[256]; MoveGen gen{ list, 0 }; gen.collectAll(x);
                                int n = 0; Board y;
                                for (int j = 0; j < gen.next; j++) if (y.play(x, list[j])) list[n++] = list[j];
                                if (!n) break;
                                y.play(x, list[rng() % n]); x = y;
                            }
                            if (!x.isChecked(x.SideToMove)) put(x, write ? std::clamp(ensembleEval(x), -4000, 4000) : 0, 3, 3);
                        }
                    Board x; x.play(b, m); b = x;
                }
            }
            if (!write) place[block / 64 + 1] = at;
        }
    };
    for (int pass = 0; pass < 2; pass++)
    {
        next = 0;
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; t++) pool.emplace_back(read, t, pass == 1);
        for (auto& t : pool) t.join();
        if (pass == 0) { std::partial_sum(place.begin(), place.end(), place.begin()); train.resize(place.back()); }
    }
    if (dump) std::fclose(dump);
    const size_t most = (size_t)o.num("max", 1e12);
    for (auto& p : held) check.insert(check.end(), p.begin(), p.end());
    if (train.size() > most) { std::mt19937_64 rng(seed); std::shuffle(train.begin(), train.end(), rng); train.resize(most); for (auto& p : train) p.result &= 3; }
    std::printf("%zu games%s, %.2f M positions to train on, %.2f M to check\n", games.size(), bad ? " (some unreadable)" : "", train.size() / 1e6, check.size() / 1e6);
    Errors e; for (auto& p : present) for (int i = 0; i < 3; i++) { e.sum[i] += p.sum[i]; e.n[i] += p.n[i]; }
    if (const i64 n = e.n[0] + e.n[1] + e.n[2]) std::printf("the engine's present evaluation: check %.6f (k %.0f, lambda %.2f)", (e.sum[0] + e.sum[1] + e.sum[2]) / (double)n, givenK, givenLambda);
    for (int i = 0; i < 3; i++) if (e.n[i]) std::printf("  %s %.6f (%.2f M)", i == 0 ? "games" : i == 1 ? "branches" : "further on", e.sum[i] / (double)e.n[i], e.n[i] / 1e6);
    std::printf("\n");
}

// ---- the network, as the numbers of T slices of COLS neurons
#ifdef _WIN32
static void* alignedMemory(size_t n) { return _aligned_malloc(n, 64); }     // (Windows has no aligned_alloc)
#else
static void* alignedMemory(size_t n) { return std::aligned_alloc(64, n); }
#endif
struct Slice
{
    alignas(64) float shared[768][COLS], sharedM[768][COLS], sharedV[768][COLS];
    float own[A][768][COLS], ownM[A][768][COLS], ownV[A][768][COLS];
    float rows[A][768][COLS], grad[A][768][COLS];                  // rows = shared + own
    float bias[COLS], biasG[COLS], biasM[COLS], biasV[COLS];
    float out[O][2][COLS], outG[O][2][COLS], outM[O][2][COLS], outV[O][2][COLS];
    float neurons[2 * SUB][COLS];
    float part[SUB];
};
static Slice* g_slice[T];
//the numbers of a slice that make up the network, in one piece each
template <class F> static void numbersOf(Slice& s, F&& f) { f(s.shared[0], 768 * COLS); f(s.own[0][0], A * 768 * COLS); f(s.bias, COLS); f(s.out[0][0], O * 2 * COLS); }
static float g_outBias[O], g_outBiasG[O], g_outBiasM[O], g_outBiasV[O];
constexpr float LIMIT = 1.98f;

// ---- what the threads share while they work on SUB positions
alignas(64) static uint16_t g_rows[2 * SUB][32];
static u8 g_count[2 * SUB], g_king[2 * SUB]; static uint16_t g_set[SUB][G];             // the rows of output weights of a position, one of every group: they are added up
alignas(64) static float g_target[SUB], g_error[SUB]; static u8 g_goesOn[SUB]; static float g_side[SUB];   // (the next one belongs to the same group; -1: the other side to move)

struct Barrier
{
    std::atomic<int> waiting{ 0 }; std::atomic<int> round{ 0 };
    void wait()
    {
        const int r = round.load(std::memory_order_acquire);
        if (waiting.fetch_add(1, std::memory_order_acq_rel) == T - 1) { waiting.store(0, std::memory_order_relaxed); round.store(r + 1, std::memory_order_release); return; }
        for (int spins = 0; round.load(std::memory_order_acquire) == r; spins++) if (spins < 4000) _mm_pause(); else std::this_thread::yield();
    }
};
static Barrier g_barrier;
static float g_weight[33]; static double g_errorBy[T][33], g_countBy[T][33];             // by the number of pieces

static float g_chance[65536];            // of every score
static inline void expand(const Position& p, int i, float lambda)
{
    const int turnOwn = (p.own & 4) ? 7 : 0, turnOther = 56 ^ ((p.other & 4) ? 7 : 0);
    uint16_t* const own = g_rows[2 * i], * const other = g_rows[2 * i + 1];
    int n = 0;
    for (u64 x = p.occupied; x; x = ClearLSB(x), n++)
    {
        const int sq = LSB(x), v = (p.pieces[n >> 1] >> (4 * (n & 1))) & 15, base = (v & 7) << 6, theirs = v >> 3;
        own[n] = (uint16_t)(base + (theirs ? 384 : 0) + (sq ^ turnOwn));
        other[n] = (uint16_t)(base + (theirs ? 0 : 384) + (sq ^ turnOther));
    }
    g_count[2 * i] = g_count[2 * i + 1] = (u8)n;
    g_king[2 * i] = g_area[p.own ^ turnOwn]; g_king[2 * i + 1] = g_area[p.other ^ turnOther];
    for (int q = 0; q < G; q++) g_set[i][q] = (uint16_t)(Big::GroupAt[q] + p.rows[q]);
    const float s = g_chance[(uint16_t)p.score];
    g_target[i] = (p.result & 3) == 3 ? s : lambda * s + (1 - lambda) * p.result * 0.5f;
    g_goesOn[i] = (p.result >> 2) & 1; g_side[i] = p.result & 8 ? -1.0f : 1.0f;
}

// ---- the hot part, for the CPU's widest vectors
#pragma GCC push_options
#pragma GCC reset_options
#ifdef TRAIN_AVX512
#pragma GCC target("arch=x86-64-v4")
#else
#pragma GCC target("arch=x86-64-v3")
#endif
TRAIN_INLINE Vf load(const float* p) { return *(const Vf*)p; }
TRAIN_INLINE void store(float* p, Vf v) { *(Vf*)p = v; }
TRAIN_INLINE Vf all(float x) { return x - Vf{}; }

static void forward(Slice& s, int n)
{
    constexpr int R = COLS / LANES;
    std::memset(s.part, 0, sizeof s.part);
    for (int a = 0; a < A; a++)
        for (int e = 0; e < 2 * n; e++)
        {
            if (g_king[e] != a) continue;
            Vf v[R];
            for (int j = 0; j < R; j++) v[j] = load(s.bias + j * LANES);
            const float* const rows = s.rows[a][0];
            for (int c = 0; c < g_count[e]; c++) { const float* const r = rows + (size_t)g_rows[e][c] * COLS; for (int j = 0; j < R; j++) v[j] += load(r + j * LANES); }
            alignas(64) float w[COLS]; std::memcpy(w, s.out[g_set[e >> 1][0]][e & 1], sizeof w);
            for (int q = 1; q < G; q++) { const float* const r = s.out[g_set[e >> 1][q]][e & 1]; for (int j = 0; j < R; j++) store(w + j * LANES, load(w + j * LANES) + load(r + j * LANES)); }
            Vf sum{};
            const Vf zero{}, one = all(1);
            for (int j = 0; j < R; j++)
            {
                store(s.neurons[e] + j * LANES, v[j]);
                Vf x = v[j] > zero ? v[j] : zero; x = x < one ? x : one;
                sum += x * x * load(w + j * LANES);
            }
            float t = 0; for (int j = 0; j < LANES; j++) t += sum[j];
            s.part[e >> 1] += t;
        }
}

static void backward(Slice& s, int n)
{
    constexpr int R = COLS / LANES;
    for (int a = 0; a < A; a++)
        for (int e = 0; e < 2 * n; e++)
        {
            if (g_king[e] != a) continue;
            const Vf error = all(g_error[e >> 1]), zero{}, one = all(1);
            alignas(64) float w[COLS]; std::memcpy(w, s.out[g_set[e >> 1][0]][e & 1], sizeof w);
            for (int q = 1; q < G; q++) { const float* const r = s.out[g_set[e >> 1][q]][e & 1]; for (int j = 0; j < R; j++) store(w + j * LANES, load(w + j * LANES) + load(r + j * LANES)); }
            Vf g[R];
            for (int j = 0; j < R; j++)
            {
                const Vf v = load(s.neurons[e] + j * LANES);
                Vf x = v > zero ? v : zero; x = x < one ? x : one;
                const Vf change = error * x * x;
                for (int q = 0; q < G; q++) { float* const wg = s.outG[g_set[e >> 1][q]][e & 1]; store(wg + j * LANES, load(wg + j * LANES) + change); }
                const Vf d = error * load(w + j * LANES) * (x + x);
                g[j] = (v > zero) & (v < one) ? d : zero;
                store(s.biasG + j * LANES, load(s.biasG + j * LANES) + g[j]);
            }
            //(gathering these sums row by row, so that each is read and written once, was 9% slower)
            float* const rows = s.grad[a][0];
            for (int c = 0; c < g_count[e]; c++) { float* const r = rows + (size_t)g_rows[e][c] * COLS; for (int j = 0; j < R; j++) store(r + j * LANES, load(r + j * LANES) + g[j]); }
        }
}

TRAIN_INLINE Vf inverseRoot(Vf v)
{
#ifdef TRAIN_AVX512
    return (Vf)_mm512_rsqrt14_ps((__m512)v);
#else
    __m256 half[2]; std::memcpy(half, &v, 64); half[0] = _mm256_rsqrt_ps(half[0]); half[1] = _mm256_rsqrt_ps(half[1]); std::memcpy(&v, half, 64); return v;
#endif
}
struct Step { float rate, keep; };
TRAIN_INLINE Vf adam(Vf w, Vf g, float* m, float* v, const Step& s)
{
    const Vf mm = 0.9f * load(m) + 0.1f * g, vv = 0.999f * load(v) + 0.001f * g * g;
    store(m, mm); store(v, vv);
    return w * s.keep - s.rate * mm * inverseRoot(vv + 1e-16f);
}
TRAIN_INLINE Vf limited(Vf w) { const Vf a = all(LIMIT); w = w < a ? w : a; return w > -a ? w : -a; }

static float g_ownAreas = 1;
static void update(Slice& s, const Step& step)
{
    const Step areaStep{ step.rate * g_ownAreas, step.keep };
    for (int f = 0; f < 768; f++)
        for (int j = 0; j < COLS; j += LANES)
        {
            Vf sum{}; Vf g[A];
            for (int a = 0; a < A; a++) { g[a] = load(s.grad[a][f] + j); sum += g[a]; store(s.grad[a][f] + j, Vf{}); }
            const Vf w = limited(adam(load(s.shared[f] + j), sum, s.sharedM[f] + j, s.sharedV[f] + j, step));
            store(s.shared[f] + j, w);
            for (int a = 0; a < A; a++)
            {
                const Vf total = limited(w + (g_ownAreas > 0 ? adam(load(s.own[a][f] + j), g[a], s.ownM[a][f] + j, s.ownV[a][f] + j, areaStep) : load(s.own[a][f] + j)));
                store(s.own[a][f] + j, total - w); store(s.rows[a][f] + j, total);
            }
        }
    for (int j = 0; j < COLS; j += LANES) { store(s.bias + j, adam(load(s.bias + j), load(s.biasG + j), s.biasM + j, s.biasV + j, step)); store(s.biasG + j, Vf{}); }
    float* const w = s.out[0][0], * const g = s.outG[0][0], * const m = s.outM[0][0], * const v = s.outV[0][0];
    for (int j = 0; j < O * 2 * COLS; j += LANES) { store(w + j, limited(adam(load(w + j), load(g + j), m + j, v + j, step))); store(g + j, Vf{}); }
}
#pragma GCC pop_options

// ---- files
static bool saveFloat(const std::string& path)
{
    FILE* f = std::fopen(path.c_str(), "wb"); if (!f) return false;
    const int head[4] = { 0x31544C46, H, A, O }; std::fwrite(head, 4, 4, f);
    auto columns = [&](auto get, int rows) { for (int r = 0; r < rows; r++) for (int t = 0; t < T; t++) std::fwrite(get(*g_slice[t]) + (size_t)r * COLS, 4, COLS, f); };
    columns([](Slice& s) { return s.shared[0]; }, 768); columns([](Slice& s) { return s.own[0][0]; }, A * 768); columns([](Slice& s) { return s.bias; }, 1); columns([](Slice& s) { return s.out[0][0]; }, O * 2);
    std::fwrite(g_outBias, 4, O, f);
    return std::fclose(f) == 0;
}
//reads such a file. It may have fewer neurons (the others keep the random numbers they start with, with small output weights) or other
//king areas (each takes the rows of the old area most of its squares were in)
static bool loadFloat(const std::string& path)
{
    FILE* f = std::fopen(path.c_str(), "rb"); if (!f) return false;
    int head[4]; bool ok = std::fread(head, 4, 4, f) == 4 && head[0] == 0x31544C46 && head[1] % COLS == 0 && head[1] <= H && (head[2] == A || head[2] == 1 || head[2] == 4 || head[2] == 6 || head[2] == 8) && (head[3] == O || head[3] == 8);
    if (!ok) { std::fclose(f); return false; }
    const int h = head[1], areas = head[2];
    std::vector<float> row((size_t)h);
    auto put = [&](float* (*at)(Slice&, int), int r) { for (int t = 0; t < h / COLS; t++) std::copy(row.begin() + t * COLS, row.begin() + (t + 1) * COLS, at(*g_slice[t], r)); };
    auto read = [&](float* (*at)(Slice&, int), int rows) { for (int r = 0; r < rows && ok; r++) { ok = std::fread(row.data(), 4, (size_t)h, f) == (size_t)h; put(at, r); } };
    read([](Slice& s, int r) { return s.shared[r]; }, 768);
    if (areas == A) read([](Slice& s, int r) { return s.own[0][r]; }, A * 768);
    else
    {
        static int oldArea; int from[A];
        for (int a = 0; a < A; a++)
        {
            int votes[16] = {};
            for (int sq = 0; sq < 64; sq++) if (g_area[sq] == a) votes[areaOf(areas, sq)]++;
            from[a] = (int)(std::max_element(votes, votes + 16) - votes);
        }
        for (int old = 0; old < areas; old++)
            for (int r = 0; r < 768 && ok; r++)
            {
                ok = std::fread(row.data(), 4, (size_t)h, f) == (size_t)h;
                for (oldArea = 0; oldArea < A; oldArea++) if (from[oldArea] == old) put([](Slice& s, int x) { return s.own[oldArea][x]; }, r);
            }
    }
    read([](Slice& s, int) { return s.bias; }, 1);
    for (int t = h / COLS; t < T; t++) for (int r = 0; r < O * 2; r++) for (int i = 0; i < COLS; i++) g_slice[t]->out[r >> 1][r & 1][i] *= 0.1f;
    const int sets = head[3];                                // (8 of them, for the number of pieces: the first group starts with them, the others with nothing)
    read([](Slice& s, int r) { return s.out[r >> 1][r & 1]; }, sets * 2);
    ok = ok && std::fread(g_outBias, 4, (size_t)sets, f) == (size_t)sets;
    for (int o = sets; o < O; o++)
    {
        const bool first = o < Big::GroupAt[1];
        g_outBias[o] = first ? g_outBias[o - 8] : 0;
        for (auto s : g_slice) { if (first) std::memcpy(s->out[o], s->out[o - 8], sizeof s->out[o]); else std::memset(s->out[o], 0, sizeof s->out[o]); }
    }
    std::fclose(f);
    return ok;
}
// whole numbers for the engine: a neuron counts 255 at most, an output weight is 512 times the trained one
static bool saveNetwork(const std::string& path, double k)
{
    FILE* f = std::fopen(path.c_str(), "wb"); if (!f) return false;
    const int shift = 26, head[8] = { 0x324E4243, H, A, O, (int)std::lround(k * (1 << shift) / (255.0 * 255.0 * 64.0)), shift, 0, 0 };          // (255 * 255 / 8 * 512)
    std::fwrite(head, 4, 8, f); std::fwrite(g_area, 1, 64, f);
    auto columns = [&](auto get, int rows, double scale) { for (int r = 0; r < rows; r++) for (int t = 0; t < T; t++) { int16_t q[COLS]; const float* w = get(*g_slice[t]) + (size_t)r * COLS; for (int i = 0; i < COLS; i++) q[i] = (int16_t)std::lround(w[i] * scale); std::fwrite(q, 2, COLS, f); } };
    columns([](Slice& s) { return s.rows[0][0]; }, A * 768, 255); columns([](Slice& s) { return s.bias; }, 1, 255); columns([](Slice& s) { return s.out[0][0]; }, O * 2, 512);
    int32_t b[O]; for (int i = 0; i < O; i++) b[i] = (int32_t)std::lround(g_outBias[i] * 255.0 * 255.0 * 64.0);
    std::fwrite(b, 4, O, f);
    return std::fclose(f) == 0;
}

int main(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; i++) { const std::string a = argv[i]; const size_t e = a.find('='); if (e == std::string::npos) { std::printf("what is %s?\n", argv[i]); return 1; } o.v[a.substr(0, e)] = a.substr(e + 1); }
    if (!o.str("convert").empty() && !o.str("out").empty())
    {
        initAreas();
        for (auto& s : g_slice) { s = (Slice*)alignedMemory((sizeof(Slice) + 63) / 64 * 64); std::memset((void*)s, 0, sizeof(Slice)); }
        const auto numbers = [&](auto&& f) { for (auto s : g_slice) numbersOf(*s, f); f(g_outBias, O); };
        std::vector<double> sum; int count = 0; std::stringstream list(o.str("convert")); std::string name;
        while (std::getline(list, name, ','))
        {
            if (!loadFloat(name)) { std::printf("can't read %s\n", name.c_str()); return 1; }
            size_t at = 0; count++;
            numbers([&](float* w, int n) { if (sum.size() < at + n) sum.resize(at + n, 0); for (int i = 0; i < n; i++) sum[at++] += w[i]; });
        }
        size_t at = 0;
        numbers([&](float* w, int n) { for (int i = 0; i < n; i++) w[i] = (float)(sum[at++] / count); });
        for (auto s : g_slice) for (int a = 0; a < A; a++) for (int f = 0; f < 768; f++) for (int i = 0; i < COLS; i++) s->rows[a][f][i] = s->shared[f][i] + s->own[a][f][i];
        if (count > 1 && !saveFloat(o.str("out") + ".flt")) return 1;
        return saveNetwork(o.str("out") + ".cbn", o.num("k", 163)) ? 0 : 1;
    }
    if (o.str("files").empty() || o.str("out").empty()) { std::printf("train files=<a.gam,...> out=<name> ...  (see the top of train.cpp)\n"); return 1; }
    initBitboards(); initZobrist(); initAreas();
    if (!Ev::readNetwork(CHESSICAL_NETWORK)) return 1;
    Ev::init();
    if (const char* file = std::getenv("CHESSICAL_NET")) if (!Ev::loadNetwork(file)) { std::printf("%s doesn't fit\n", file); return 1; }
    if (const char* file = std::getenv("CHESSICAL_STRONG_NET")) if (!Big::load(file)) { std::printf("%s doesn't fit\n", file); return 1; }

    std::vector<Position> train, check;
    const std::string cache = o.str("cache");
    g_blend = o.num("blend", 0); g_small = o.num("small", 0); g_smallScale = o.num("smallscale", 0.87);
    if (FILE* f = cache.empty() ? nullptr : std::fopen(cache.c_str(), "rb"))
    {
        u64 n[2]; if (std::fread(n, 8, 2, f) != 2) return 1;
        train.resize(n[0]); check.resize(n[1]);
        if (std::fread(train.data(), sizeof(Position), n[0], f) != n[0] || std::fread(check.data(), sizeof(Position), n[1], f) != n[1]) { std::printf("%s is damaged\n", cache.c_str()); return 1; }
        std::fclose(f); std::printf("%.2f M positions to train on, %.2f M to check, from %s\n", train.size() / 1e6, check.size() / 1e6, cache.c_str());
    }
    else
    {
        readGames(o, train, check);
        if (!cache.empty())
        {
            f = std::fopen((cache + ".part").c_str(), "wb"); const u64 n[2] = { train.size(), check.size() };
            const bool ok = f && std::fwrite(n, 8, 2, f) == 2 && std::fwrite(train.data(), sizeof(Position), n[0], f) == n[0] && std::fwrite(check.data(), sizeof(Position), n[1], f) == n[1];
            if (!f || std::fclose(f) != 0 || !ok || std::rename((cache + ".part").c_str(), cache.c_str())) std::printf("can't write %s\n", cache.c_str());
        }
    }
    if (train.size() < 100000) { std::printf("too few positions\n"); return 1; }
    auto lossOfResults = [&](double k) { double e = 0; i64 n = 0; for (size_t i = 0; i < train.size(); i += 1 + train.size() / 400000) if ((train[i].result & 3) != 3) { const double p = 1 / (1 + std::exp(-train[i].score / k)) - train[i].result * 0.5; e += p * p; n++; } return n ? e / n : 0; };
    double k = o.num("k", 0);
    {
        double best = 1e9, at = 163;
        for (double x = 60; x <= 600; x *= 1.02) { const double e = lossOfResults(x); if (e > 0 && e < best) { best = e; at = x; } }
        std::printf("the scores predict the results best with k = %.0f\n", at);
        if (k <= 0) k = at;
    }

    std::mt19937_64 rng((u64)o.num("seed", 1)); std::normal_distribution<float> normal(0, 1);
    for (auto& s : g_slice) { s = (Slice*)alignedMemory((sizeof(Slice) + 63) / 64 * 64); std::memset((void*)s, 0, sizeof(Slice)); }
    for (int r = 0; r < 768; r++) for (auto s : g_slice) for (int i = 0; i < COLS; i++) s->shared[r][i] = 0.05f * normal(rng);
    for (int r = 0; r < O * 2; r++) for (auto s : g_slice) for (int i = 0; i < COLS; i++) s->out[r >> 1][r & 1][i] = 0.05f * normal(rng);
    for (auto s : g_slice) for (int i = 0; i < COLS; i++) s->bias[i] = 0.1f;
    if (!o.str("init").empty()) { if (!loadFloat(o.str("init"))) { std::printf("can't start from %s\n", o.str("init").c_str()); return 1; } std::printf("starting from %s\n", o.str("init").c_str()); }
    for (auto s : g_slice) for (int a = 0; a < A; a++) for (int f = 0; f < 768; f++) for (int i = 0; i < COLS; i++) s->rows[a][f][i] = s->shared[f][i] + s->own[a][f][i];

    const int batch = std::max(1, (int)o.num("batch", 16384) / SUB) * SUB, subs = batch / SUB;
    const double epochs = o.num("epochs", 10), lr = o.num("lr", 0.001), lrend = o.num("lrend", 0.01), decay = o.num("decay", 0.01), power = o.num("power", 2);
    const float lambda = (float)o.num("lambda", 0.75);
    for (int i = 0; i < 65536; i++) g_chance[i] = (float)(1 / (1 + std::exp(-(int16_t)i / k)));
    g_ownAreas = (float)o.num("areas", 1);
    const float apart = (float)o.num("apart", 1), common = (float)o.num("common", 1);
    const i64 batches = std::max<i64>(1, (i64)(epochs * train.size() / batch)), B = std::clamp<i64>((i64)o.num("block", apart != 1 || common != 1 ? 16 : 1), 1, 64), n = (i64)train.size() / B * B, blocks = n / B;
    if (SUB % B) { std::printf("block: 1, 2, 4, 8, 16, 32 or 64\n"); return 1; }
    std::vector<std::pair<i64, i64>> orders;                        // every epoch visits the positions in another order: position i * a + b
    for (int e = 0; e <= (int)epochs + 1; e++) { i64 a = (i64)(blocks * (0.3 + 0.4 * (rng() % 1000003) / 1000003.0)) | 1; while (std::gcd(a, blocks) != 1) a += 2; orders.push_back({ a % blocks, (i64)(rng() % (u64)blocks) }); }
    std::vector<double> loss(T, 0); double shown = 0, checked = 0; std::atomic<i64> dummy{ 0 };
    const auto t0 = std::chrono::steady_clock::now();
    std::printf("%d neurons, %d threads, %lld batches of %d, k %.0f, lambda %.2f\n", H, T, (long long)batches, batch, k, lambda); std::fflush(stdout);

    const bool groups = apart != 1 || common != 1;
    auto errors = [&](int t, int count, bool learn)
    {
        float slope[SUB], sum = 0; int members = 0;
        for (int i = (int)(count / B * t / T * B); i < (int)(count / B * (t + 1) / T * B); i++)       // (whole blocks)
        {
            float x = 0; for (int q = 0; q < G; q++) x += g_outBias[g_set[i][q]];
            for (int s = 0; s < T; s++) x += g_slice[s]->part[i];
            const float p = 1 / (1 + std::exp(-x)), d = p - g_target[i];
            const int pieces = g_count[2 * i];
            if (!learn) { g_errorBy[t][pieces] += d * d; g_countBy[t][pieces]++; }
            if (learn && groups)                                 // (the sum of the squares is that of the differences to the mean and that of the mean, each has its own weight)
            {
                loss[t] += d * d; g_error[i] = g_side[i] * d; slope[i] = g_side[i] * 2 * p * (1 - p) / batch * g_weight[pieces]; sum += g_error[i]; members++;
                if (g_goesOn[i] && (i + 1) % B) continue;                // (a group may lie across the end of a block: two groups then)
                const float mean = sum / members;
                for (int j = i + 1 - members; j <= i; j++) g_error[j] = (members > 1 ? apart * (g_error[j] - mean) + common * mean : g_error[j]) * slope[j];
                sum = 0; members = 0; continue;
            }
            if (power == 2) { loss[t] += d * d; g_error[i] = learn ? 2 * d * p * (1 - p) / batch * g_weight[pieces] : 0; }
            else { const double a = std::abs(d); loss[t] += std::pow(a, power); g_error[i] = learn ? (float)(power * std::pow(a, power - 1) * (d > 0 ? 1 : -1) * p * (1 - p) / batch) * g_weight[pieces] : 0; }
        }
    };
    const i64 checks = (i64)std::min<size_t>(check.size(), 1 << 20) / SUB; double least = 1e9;
    auto checkNow = [&](int t, Slice& s)
    {
        for (i64 c = 0; c < checks; c++)
        {
            for (int i = SUB * t / T; i < SUB * (t + 1) / T; i++) expand(check[(size_t)(c * SUB + i)], i, lambda);
            g_barrier.wait(); forward(s, SUB);
            g_barrier.wait(); errors(t, SUB, false);
            g_barrier.wait();
        }
    };
    const double average = o.num("average", 1); constexpr int EVERY = 20;       // (every 20th state is added)
    std::vector<double> biasSum(O, 0);
    const double even = o.num("even", 0);
    auto weigh = [&]()                              // the weights of the positions, on average over those to train on 1
    {
        double e[33] = {}, n[33] = {}, sum = 0, all = 0;
        for (int k = 0; k <= 32; k++) for (int x = std::max(0, k - 1); x <= std::min(32, k + 1); x++) for (int t = 0; t < T; t++) { e[k] += g_errorBy[t][x]; n[k] += g_countBy[t][x]; }
        for (int k = 0; k <= 32; k++) g_weight[k] = even > 0 && n[k] >= 100 ? (float)std::pow(0.01 / (e[k] / n[k]), even) : 1;
        for (size_t i = 0; i < train.size(); i += 1 + train.size() / 200000) { sum += g_weight[std::popcount(train[i].occupied)]; all++; }
        for (float& w : g_weight) w = (float)(w * all / sum);
        if (even > 0) { std::printf("weights by the number of pieces:"); for (int k = 2; k <= 32; k += 3) std::printf(" %d: %.2f", k, g_weight[k]); std::printf("\n"); }
    };
    auto worker = [&](int t)
    {
        Slice& s = *g_slice[t];
        std::vector<float> sum; int states = 0;
        checkNow(t, s);
        if (t == 0) { double e = 0; for (auto& l : loss) { e += l; l = 0; } std::printf("  0.0 epochs  check %.6f\n", e / (double)std::max<i64>(1, checks * SUB)); weigh(); std::fflush(stdout); }
        g_barrier.wait();
        i64 k0 = 0; int epoch = 0;
        for (i64 b = 1; b <= batches; b++)
        {
            for (int sub = 0; sub < subs; sub++)
            {
                const auto [a, off] = orders[epoch];
                auto at = [&](i64 i) { return (size_t)(((unsigned __int128)(u64)(i / B) * (u64)a + (u64)off) % (u64)blocks * (u64)B + (u64)(i % B)); };
                for (int i = SUB * t / T; i < SUB * (t + 1) / T; i++) { __builtin_prefetch(&train[at(k0 + i + 24)]); expand(train[at((k0 + i) % n)], i, lambda); }
                    g_barrier.wait(); forward(s, SUB);
                g_barrier.wait(); errors(t, SUB, true);
                g_barrier.wait(); backward(s, SUB);
                if (t == 0) for (int i = 0; i < SUB; i++) for (int q = 0; q < G; q++) g_outBiasG[g_set[i][q]] += g_error[i];
                g_barrier.wait();
                k0 += SUB; if (k0 >= n) { k0 = 0; epoch++; }
            }
            const double part = std::min((double)b / batches, average), warm = std::min(1.0, b / 200.0), rate = lr * warm * (lrend + (1 - lrend) * 0.5 * (1 + std::cos(3.14159265 * part)));
            const Step step{ (float)(rate * std::sqrt(1 - std::pow(0.999, (double)b)) / (1 - std::pow(0.9, (double)b))), (float)(1 - rate * decay) };
            update(s, step);
            if (t == 0)
                for (int i = 0; i < O; i++)
                {
                    const float g = g_outBiasG[i]; g_outBiasG[i] = 0;
                    g_outBiasM[i] = 0.9f * g_outBiasM[i] + 0.1f * g; g_outBiasV[i] = 0.999f * g_outBiasV[i] + 0.001f * g * g;
                    g_outBias[i] -= step.rate * g_outBiasM[i] / (std::sqrt(g_outBiasV[i]) + 1e-8f);
                }
            if (average < 1 && b >= average * batches && (b % EVERY == 0 || b == batches))
            {
                size_t at = 0; states++;
                numbersOf(s, [&](float* w, int n) { if (sum.size() < at + n) sum.resize(at + n, 0); float* const to = sum.data() + at; for (int i = 0; i < n; i++) to[i] += w[i]; at += n; });
                if (t == 0) for (int i = 0; i < O; i++) biasSum[i] += g_outBias[i];
                if (b == batches)
                {
                    at = 0;
                    numbersOf(s, [&](float* w, int n) { for (int i = 0; i < n; i++) w[i] = sum[at++] / states; });
                    for (int a = 0; a < A; a++) for (int f = 0; f < 768; f++) for (int i = 0; i < COLS; i++) s.rows[a][f][i] = s.shared[f][i] + s.own[a][f][i];
                    if (t == 0) { for (int i = 0; i < O; i++) g_outBias[i] = (float)(biasSum[i] / states); std::printf("  the average of %d states:\n", states); }
                }
            }
            g_barrier.wait();
            if (b % std::max<i64>(1, batches / 12) == 0 || b == batches)
            {
                if (t == 0) { shown = 0; for (auto& l : loss) { shown += l; l = 0; } shown /= (double)batch * (b % (batches / 12 ? batches / 12 : 1) == 0 ? std::max<i64>(1, batches / 12) : b % std::max<i64>(1, batches / 12)); }
                g_barrier.wait();
                checkNow(t, s);
                if (t == 0)
                {
                    checked = 0; for (auto& l : loss) { checked += l; l = 0; } checked /= (double)std::max<i64>(1, checks * SUB);
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("%5.1f epochs  training %.6f  check %.6f  rate %.6f  %.2f M/s  %.0f s\n", (double)b * batch / n, shown, checked, rate, b * batch / sec / 1e6, sec); std::fflush(stdout);
                    saveFloat(o.str("out") + ".flt"); saveNetwork(o.str("out") + ".cbn", k);
                    if (checked < least) { least = checked; saveFloat(o.str("out") + ".best.flt"); saveNetwork(o.str("out") + ".best.cbn", k); }
                }
                g_barrier.wait();
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < T; t++) pool.emplace_back(worker, t);
    for (auto& t : pool) t.join();
    std::printf("wrote %s.flt and %s.cbn\n", o.str("out").c_str(), o.str("out").c_str());
    return 0;
}
