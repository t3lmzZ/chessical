// =====================================================================================================
//  Chessical 2.0  -  exact full-width chess engine: single-file C++20, multithreaded, big lock-free hash table
//
//  Based on Leorik 1.0 by Thomas Jahn (lithander), C#: the same move generator and quiescence search. The evaluation
//  is Chessical's own since 2.0: piece-square tables plus a small neural network, trained only on games that Chessical
//  played against itself (namespace Ev; the network is at the end of this file).
//  The search is FULL WIDTH: no null move, no reductions, no futility/delta/SEE pruning, no extensions. Every
//  iteration of depth D reports exactly the score of a plain minimax search of depth D (quiescence search at the
//  leaves) - the built-in "verify" command proves it against an independent reference. Only the best move may differ,
//  and only among moves with exactly that score.
//
//  Where the speed comes from. Every item only changes HOW the same minimax value is found, never the value:
//   - alpha-beta + PVS with an EXACT transposition table: a stored bound only decides a node searched to exactly
//     the same remaining depth under the same game history (TT namespace)
//   - cooperative multithreading in the spirit of ABDADA: threads defer subtrees another thread is searching right
//     now, and the first thread to finish an iteration reports it (Busy, Engine::helperSearch). A thread leaves a
//     subtree as soon as another thread has finished one of its ancestors (Searcher::findFinishedAncestor), and the
//     threads at a PV node share the best score found so far (TT::storeLower): 16 threads search ~1.2x the nodes
//     of one thread instead of ~1.35x. The threads and their search state live as long as the engine: a 'go' with
//     16 threads costs ~0.1 ms instead of ~1.6 ms
//   - enhanced transposition cutoffs (Searcher::transpositionCutoff)
//   - work at the leaves only where it can matter (1.1: 40-50% faster than 1.0). A plain move that gives no check
//     leads to a position where the opponent can stand pat, so if its evaluation is <= alpha it changes nothing: it
//     isn't played, nor tested for legality, nor even generated - captures are ruled out by the kind of victim, quiet
//     moves by the piece (Board::LeafView, usefulVictims, Searcher::leafCaptures). The network's part of the
//     evaluation is limited, so for most moves the tables alone decide, exactly. Only for moves close to alpha the
//     network is asked, without playing them (Board::netAfter). The nodes above the quiescence search have a function
//     of their own without the machinery only deeper nodes need (evaluateLeafParent), and in check only king moves,
//     captures of the checking piece and blocks are generated (Board::evasionTargets) - most other moves there were
//     illegal and had to be played to find out. A move that certainly gives no check marks the position it leads to,
//     which then needn't look for one (Board::Safe: half of all quiescence nodes)
//   - order (exact: every move is searched all the same): captures that lose material (static exchange evaluation)
//     after the quiet moves, and those by history, in nodes at least 4 plies above the leaves
//   - memory latency: a hash table probe that misses the caches waits ~500 cycles for DRAM plus a page walk. So the
//     buckets are requested long before they are read: the child of the stored best move right after a node's own
//     probe; every sibling two moves before it is searched; at remaining >= 3 also the first grandchild of the next
//     sibling (that sibling's bucket has arrived by then and names its best move); and the killer and quiet moves
//     are generated while the last capture is searched, so the first of them are fetched early too (prefetchAhead)
//   - nothing computed twice or for nobody: the neurons of the network only where an evaluation needs them, from the
//     last position that has them (Searcher::needNet: 1 position in 7); no legality test for moves that can't be
//     illegal (pins); one difference per move in packed midgame/endgame tables; hash keys only above the leaves, and
//     the key computed to prefetch a child's table bucket is used again when the move is played; moves are made
//     without a jump table (bitboards indexed by color and piece type, special moves apart)
//   - profile-guided optimization (build.ps1) and one exe with several instruction set levels (CPU DISPATCH), in
//     which bit scans, min/max etc. are really inlined into the AVX2 builds (see the baseline target below)
//
//  Measured on an i5-13450HX and NOT used, because no faster or slower: 16-bit slider attack tables + PDEP (210 KB
//  instead of 840 KB), instruction scheduling for Alder/Raptor Lake, write-intent prefetches (PREFETCHW), branch-free
//  Zobrist updates for castling/en passant, 64-byte aligned boards, threads pinned to P-cores, history-sorted quiets
//  closer to the leaves, losing captures last in the quiescence search, a small table per thread in the L2 cache
//  (0.5-2 MB) for the nodes above the quiescence search instead of the shared one (1% faster at best);
//  in the parallel search: killers shared by all threads, deferring the first move of ALL nodes too, other defer
//  depths, a probe of the node's own entry before every move (the ancestor check does more), restarting a move at
//  the root when another thread raised alpha.
//  Iterations in which the best move changes cost ~1.28x the nodes of one thread, stable ones ~1.18x (44 positions,
//  depth 10): even removing the difference would save < 2%. Tried for them and not used, no gain on average: the
//  first root moves, the root killers or earlier best moves searched by all threads together (up to 40% faster when
//  one of them becomes the new best, 1-3% slower otherwise), helping the longest-running root move first, all threads
//  trying the moves of a node refuted in the last iteration together (25% more nodes), helpers spread over the least
//  crowded busy subtrees. Speed with 16 threads equals 16 independent single-thread engines (250 vs 238-243 Mnps), so
//  the threads cost each other nothing; what is left is ~1.18x nodes, half of it in the first move of every iteration
//  (searched by all threads, 1.33x). Retuned for 16 threads with no gain: deferring at lower depths in PV nodes,
//  enhanced transposition cutoffs at other depths (fewer nodes, but slower per node).
//  With 16 threads on 6 P-cores + 4 E-cores, Hyper-Threading already hides most memory latency: the prefetching
//  helps one thread per core most.
//
//  TIME CONTROL (1.1; it decides when to stop, never a score): the next iteration only starts if it is expected to
//  end in time, predicted from the growth of the last iterations of the same parity (alpha-beta alternates between
//  cheap and very expensive steps); a hard limit of 3x the target ends an iteration that takes far longer than
//  expected, and the best move it has proven by then is played; no further search with only one legal move or a
//  mate within the searched depth; UCI option "Move Overhead".
//
//  MEMORY AND START-UP: the hash table is allocated when it is first needed (after the GUI has set its size; 1/16 of
//  the installed memory by default, at most 1 GB), everything else takes ~6 MB. A new game or "Clear Hash" costs
//  nothing instead of 56 ms: its positions get other hash keys, so entries of earlier games never match
//  (TT::newGame). The engine is ready ~3 ms after Windows has started the process, and uses no CPU while it waits.
//
//  LARGE PAGES ON WINDOWS need a one-time permission, otherwise the engine silently uses normal pages. With 4 KB
//  pages nearly every hash table probe also misses the TLB (a 1 GB table spans 262144 pages, the TLB holds 2048).
//    Windows Pro/Enterprise: Win+R -> secpol.msc -> Local Policies -> User Rights Assignment ->
//      "Lock pages in memory" -> add your user, then sign out and in again.
//    Windows Home has no secpol.msc: run enable-large-pages.ps1 once in an administrator PowerShell (it sets the
//      same right through the LSA API; -Remove takes it away again), then sign out and in again.
//  The line "info string Hash 1024 MB, large pages yes/no" (printed when the table is allocated: at the first isready
//  or go) shows whether it worked.
//
//  BUILD  (MSYS2 -> start the "MSYS2 UCRT64" shell, once:  pacman -S mingw-w64-ucrt-x86_64-gcc)
//
//    .\build.ps1              (PowerShell) profile-guided build, about a minute, 5-10% faster engine. Needs MSYS2 in
//                             C:\msys64 (or pass -CompilerBin <folder of g++.exe>); -Verify also runs "verify 7 3 0"
//    g++ -std=c++20 -O3 -DNDEBUG -static -pthread chessical.cpp -o chessical.exe            plain build
//
//  Add -DCHESSICAL_DEV for a quick development build (only the x86-64-v3+pext engine, about 4x faster to compile),
//  -DCHESSICAL_TUNE to turn the Tune constants into UCI options for experiments ("setoption name t_etc value 3"),
//  -DCHESSICAL_NETFILE to try other networks ("chessical.net" in the working folder replaces the built-in one).
//  On Linux distributions whose g++ enables hardening by default (Ubuntu, Fedora) add
//    -fno-stack-protector -fcf-protection=none        (about 2% faster there; MinGW g++ normally enables neither)
//
//  Do NOT add -march=native: the baseline build has to stay runnable on every x86-64 CPU, the faster
//  builds get their instruction sets from the #pragmas below. GCC 12 or newer is required.
//
//  If the .exe starts but crashes as soon as it creates a thread (old static-winpthread quirk), link like this:
//    g++ -std=c++20 -O3 -DNDEBUG -static chessical.cpp -o chessical.exe -Wl,-Bstatic,--whole-archive -lwinpthread -Wl,--no-whole-archive
//
//  CPU DISPATCH  (printed at start-up and in the UCI "id name", e.g. "Chessical 2.0 [x86-64-v3+pext]")
//    x86-64-v3+pext  AVX2/BMI2 + PEXT slider tables   Intel Haswell and newer (e.g. Core i5-13450HX), AMD Zen 3 and newer
//    x86-64-v3       AVX2/BMI2, no PEXT               AMD Zen 1 / Zen+ / Zen 2: PEXT is microcoded and very slow there
//    x86-64-v2       SSE4.2 / POPCNT                  Nehalem .. Ivy Bridge, AMD Bulldozer family, Atom/Silvermont
//    x86-64          SSE2                             anything else
//  Override for testing:  chessical.exe --arch=x86-64-v2    or environment variable CHESSICAL_ARCH=x86-64-v2
//  (an override the CPU cannot run is refused and the auto-detected build is used instead)
//
//  UCI options: Hash (MB), Threads, Move Overhead (ms, default 10), Clear Hash.  Extra commands:
//    bench [depth] [all]   searches 5 positions (all: the 44 positions of the verify suite), prints nodes and time
//    perft N
//    wait                  blocks until the running search has finished (for scripts)
//    verify [depth] [minimaxDepth] [keepHash] [first] [count]      default: verify 6 3 0
//                          searches the 44 suite positions and checks the score of every completed iteration
//                          against an independent reference search (see "verify" below)
// =====================================================================================================
#ifndef CHESSICAL_BODY
// The baseline target, set before any header. GCC inlines a function into code compiled under another
// '#pragma GCC target' (the faster builds below) only if that function was compiled for exactly arch x86-64 /
// tune generic - and that includes std::countr_zero, std::min, std::max ... from the standard headers. MSYS2's
// g++ defaults to -march=nocona, which turned all of them into real calls: 13-17% slower with AVX2.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=x86-64,tune=generic")
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef __FILE_NAME__
#define CHESSICAL_SELF __FILE_NAME__
#else
#define CHESSICAL_SELF __FILE__
#endif

#define CHESSICAL_BODY 1

extern const char CHESSICAL_NETWORK[];      // the evaluation network as text, at the end of this file

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#include <cpuid.h>
#define CHESSICAL_MULTIARCH 1

// (reset_options before each target: target pragmas add up, and the baseline above already names an arch.)
// CHESSICAL_AVX2 says whether the copy may use AVX2: before version 14, g++ doesn't define __AVX2__ after such a pragma.
// NO TEMPLATES IN HOT CODE: GCC instantiates them at the end of the file, where the baseline target applies again.
#ifdef CHESSICAL_DEV   // development builds: only the x86-64-v3+pext engine (4x faster to compile)
#pragma GCC push_options
#pragma GCC reset_options
#pragma GCC target("arch=x86-64-v3")
#define CHESSICAL_PEXT 1
#define CHESSICAL_AVX2 1
namespace arch_x86_64_v3_pext {
#include CHESSICAL_SELF
}
#pragma GCC pop_options
int main() { return arch_x86_64_v3_pext::run("x86-64-v3+pext dev"); }
#else

// ---- the engine, compiled once per CPU level. Each copy lives in its own namespace and gets its
// ---- instruction set from '#pragma GCC target', so a single g++ call produces all of them.
#define CHESSICAL_PEXT 0
#define CHESSICAL_AVX2 0
namespace arch_x86_64 {
#include CHESSICAL_SELF
}

#pragma GCC push_options
#pragma GCC reset_options
#pragma GCC target("arch=x86-64-v2")
namespace arch_x86_64_v2 {
#include CHESSICAL_SELF
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC reset_options
#pragma GCC target("arch=x86-64-v3")
#undef CHESSICAL_AVX2
#define CHESSICAL_AVX2 1
namespace arch_x86_64_v3 {
#include CHESSICAL_SELF
}
#undef CHESSICAL_PEXT
#define CHESSICAL_PEXT 1
namespace arch_x86_64_v3_pext {
#include CHESSICAL_SELF
}
#pragma GCC pop_options

// AMD before Zen 3 (and Hygon Dhyana, a Zen 1 licensee) implement PEXT/PDEP in microcode: up to ~300 cycles.
static bool hasSlowPext()
{
    unsigned a, b, c, d;
    if (!__get_cpuid(0, &a, &b, &c, &d)) return false;
    char vendor[13];
    std::memcpy(vendor, &b, 4); std::memcpy(vendor + 4, &d, 4); std::memcpy(vendor + 8, &c, 4); vendor[12] = 0;
    if (std::strcmp(vendor, "AuthenticAMD") != 0 && std::strcmp(vendor, "HygonGenuine") != 0) return false;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return true;
    unsigned family = (a >> 8) & 0xF;
    if (family == 0xF) family += (a >> 20) & 0xFF;
    return family < 0x19;     // 0x17 = Zen 1/+/2, 0x18 = Hygon; 0x19 = Zen 3/4, 0x1A = Zen 5
}

struct Build { const char* name; int (*run)(const char*); bool runnable; };

int main(int argc, char** argv)
{
    __builtin_cpu_init();
    const bool v2 = __builtin_cpu_supports("x86-64-v2");
    const bool v3 = v2 && __builtin_cpu_supports("x86-64-v3");   // also checks that the OS saves the AVX registers
    const bool slowPext = hasSlowPext();
    const Build builds[] = {                                      // fastest first
        { "x86-64-v3+pext", arch_x86_64_v3_pext::run, v3 },
        { "x86-64-v3",      arch_x86_64_v3::run,      v3 },
        { "x86-64-v2",      arch_x86_64_v2::run,      v2 },
        { "x86-64",         arch_x86_64::run,         true },
    };
    const Build* pick = nullptr;
    for (const Build& b : builds)
        if (b.runnable && !(slowPext && b.run == arch_x86_64_v3_pext::run)) { pick = &b; break; }

    const char* forced = std::getenv("CHESSICAL_ARCH");
    for (int i = 1; i < argc; i++)
        if (std::strncmp(argv[i], "--arch=", 7) == 0) forced = argv[i] + 7;
    if (forced && *forced)
    {
        const Build* want = nullptr;
        for (const Build& b : builds) if (std::strcmp(b.name, forced) == 0) want = &b;
        if (want && want->runnable) pick = want;
        else std::printf("info string arch '%s' is %s, using %s\n", forced, want ? "not supported by this CPU" : "unknown", pick->name);
    }
    return pick->run(pick->name);
}
#endif  // CHESSICAL_DEV

#else   // not x86-64 GCC: a single portable build
#define CHESSICAL_PEXT 0
#define CHESSICAL_AVX2 0
namespace arch_portable {
#include CHESSICAL_SELF
}
int main() { return arch_portable::run("portable"); }
#endif

#else   // ================================= CHESSICAL_BODY: the engine itself =================================
using u64 = uint64_t;
using u32 = uint32_t;
using u8  = uint8_t;
using i64 = int64_t;

// ---- experiment switches (defaults = release configuration)
#ifndef OPT_EXACT
#define OPT_EXACT 1
#endif
#ifndef OPT_HISTORY
#define OPT_HISTORY 1
#endif
#ifndef OPT_ASP
#define OPT_ASP 1
#endif

// ---- tunables. They change speed, never a score. Compile-time constants, so the compiler removes what is switched
// ---- off; built with -DCHESSICAL_TUNE they become variables: UCI "setoption name t_<name> value <n>" (experiments)
#ifdef CHESSICAL_TUNE
#define CHESSICAL_TUNABLE static int
#else
#define CHESSICAL_TUNABLE static constexpr int
#endif
namespace Tune
{
    CHESSICAL_TUNABLE SortQuiets1 = 0;      // quiet moves picked by history at remaining depth 1 (the rest: generation order)
    CHESSICAL_TUNABLE SortQuiets2 = 100;    // ... at remaining depth >= SortMinDepth (closer to the leaves sorting costs more time than it saves)
    CHESSICAL_TUNABLE DeferDepth = 4;       // parallel search: moves another thread is searching are deferred at remaining >= this (0 = off)
    CHESSICAL_TUNABLE DeferPasses = 1;      // ... and searched at the end: those no longer busy first (0 = in order)
    CHESSICAL_TUNABLE AbortDepth = 4;       // ... leave a subtree when another thread finished an ancestor with remaining >= this (0 = off)
    CHESSICAL_TUNABLE ShareAlpha = 1;       // ... PV nodes share the best score found so far through the hash table (0 = off)
    CHESSICAL_TUNABLE ETCDepth = 4;         // enhanced transposition cutoffs at remaining >= this (0 = off)
    CHESSICAL_TUNABLE TTMinDepth = 1;       // nodes with remaining >= this use the hash table
    CHESSICAL_TUNABLE EarlyPrefetch = 1;    // prefetch the child of the hash move right after the probe (see evaluateTT)
    CHESSICAL_TUNABLE PrefetchAhead = 2;    // hash buckets of siblings are requested this many moves ahead (1 or 2, see prefetchAhead)
    CHESSICAL_TUNABLE Grandchild = 1;       // ... and at remaining >= 3 the first grandchild of the next sibling
    CHESSICAL_TUNABLE Pregenerate = 1;      // generate killers + quiets while the last capture is searched (see prefetchAhead)
    CHESSICAL_TUNABLE Aspiration = 0;       // aspiration window in cp (0 = off)
    CHESSICAL_TUNABLE HistoryCap = 400;     // history bonus = min(depth^2, cap)
    CHESSICAL_TUNABLE SortMinDepth = 4;     // quiet moves are picked by history only at remaining >= this
    CHESSICAL_TUNABLE HistMinDepth = 3;     // history is updated at remaining >= this
    CHESSICAL_TUNABLE SeeDepth = 4;         // losing captures (SEE < 0) after the quiet moves at remaining >= this (0 = off)
    // time control (when to stop, never a score; see TimeControl)
    CHESSICAL_TUNABLE MovesToGo = 50;       // without "movestogo": the time left is planned for this many more moves at the start of the
    CHESSICAL_TUNABLE MovesLess = 50;       // ... game, with an increment for this many less after 100 moves, but at least 20 moves
    CHESSICAL_TUNABLE TimeStart = 200;      // with an increment the next iteration may be expected to end at this % of the target
    CHESSICAL_TUNABLE TimeHard = 300;       // hard limit in % of the target
    CHESSICAL_TUNABLE TimeChanged = 180;    // the target in % after an iteration that changed the best move ...
    CHESSICAL_TUNABLE TimeStable = 60;      // ... and when the last four iterations had the same best move
}

static const char* NAME_VERSION = "Chessical 2.1-dev";
static const char* AUTHOR = "Chessical authors, based on Leorik by Thomas Jahn";

// ------------------------------------------------------------------------------------------------
//  Pieces & moves
// ------------------------------------------------------------------------------------------------
namespace P
{
    constexpr int None = 0, Black = 1, White = 3;
    constexpr int Pawn = 4, Knight = 8, Bishop = 12, Rook = 16, Queen = 20, King = 24;
    constexpr int WhitePawn = White + Pawn, WhiteKnight = White + Knight, WhiteBishop = White + Bishop,
                  WhiteRook = White + Rook, WhiteQueen = White + Queen, WhiteKing = White + King;
    constexpr int BlackPawn = Black + Pawn, BlackKnight = Black + Knight, BlackBishop = Black + Bishop,
                  BlackRook = Black + Rook, BlackQueen = Black + Queen, BlackKing = Black + King;
    constexpr int EnPassant = 32 + Pawn, KnightPromotion = 64 + Pawn, BishopPromotion = 96 + Pawn,
                  RookPromotion = 128 + Pawn, QueenPromotion = 160 + Pawn, CastleShort = 192 + King,
                  CastleLong = 224 + King;
    constexpr int ColorMask = 3, TypeMask = 28, PieceMask = 31;
}

constexpr int WHITE = +1;
constexpr int BLACK = -1;

struct Move
{
    u8 flags = 0, target = 0, from = 0, to = 0;

    Move() = default;
    constexpr Move(int f, int fr, int t, int tg) : flags((u8)f), target((u8)tg), from((u8)fr), to((u8)t) {}

    u32 pack() const { return (u32)flags | ((u32)target << 8) | ((u32)from << 16) | ((u32)to << 24); }
    static Move unpack(u32 v) { Move m; m.flags = v & 0xFF; m.target = (v >> 8) & 0xFF; m.from = (v >> 16) & 0xFF; m.to = (v >> 24) & 0xFF; return m; }
    // 25 bits for the hash table: from 6 | to 6 | flags 8 | target 5 (a piece is < 32)
    u32 pack25() const { return (u32)from | ((u32)to << 6) | ((u32)flags << 12) | ((u32)target << 20); }
    static Move unpack25(u32 v) { Move m; m.from = v & 63; m.to = (v >> 6) & 63; m.flags = (v >> 12) & 0xFF; m.target = (v >> 20) & 31; return m; }

    bool operator==(const Move& o) const { return pack() == o.pack(); }
    bool operator!=(const Move& o) const { return pack() != o.pack(); }
    bool isNull() const { return pack() == 0; }

    int movingPiece() const { return flags & P::PieceMask; }
    int capturedPiece() const { return target; }
    bool isEnPassant() const { return (flags & ~P::ColorMask) == P::EnPassant; }
    bool isQuiet() const { return target == P::None && !isEnPassant(); }
    int newPiece() const
    {
        return (flags < P::KnightPromotion || flags >= P::CastleShort)
            ? (flags & P::PieceMask)
            : ((((int)flags >> 3) & ~P::ColorMask) | (flags & P::ColorMask));
    }
    //Most valuable Victim, Least valuable Attacker
    int mvvLva() const { return 6 * (target >> 2) - ((flags & P::PieceMask) >> 2); }
};

static constexpr Move BlackCastlingShort(P::BlackKing | P::CastleShort, 60, 62, P::None);
static constexpr Move BlackCastlingLong (P::BlackKing | P::CastleLong, 60, 58, P::None);
static constexpr Move WhiteCastlingShort(P::WhiteKing | P::CastleShort, 4, 6, P::None);
static constexpr Move WhiteCastlingLong (P::WhiteKing | P::CastleLong, 4, 2, P::None);

static std::string squareName(int sq) { std::string s; s += (char)('a' + (sq & 7)); s += (char)('1' + (sq >> 3)); return s; }

static char pieceChar(int piece) // lowercase = UCI style promotion letters
{
    switch (piece & ~P::ColorMask)
    {
        case P::Knight: return 'n'; case P::Bishop: return 'b'; case P::Rook: return 'r'; case P::Queen: return 'q';
        default: return ' ';
    }
}

static std::string moveName(const Move& m)
{
    if (m.isNull()) return "0000";
    std::string s = squareName(m.from) + squareName(m.to);
    if (m.newPiece() != m.movingPiece()) s += pieceChar(m.newPiece());
    return s;
}

// ------------------------------------------------------------------------------------------------
//  Bitboards
// ------------------------------------------------------------------------------------------------
static u64 KingTargets[64], KnightTargets[64], DiagonalMask[64], OrthogonalMask[64], Diagonals[64], AntiDiagonals[64];
static u64 Between[64][64];      // squares strictly between two squares on a common line, else 0

inline int LSB(u64 bb) { return std::countr_zero(bb); }          // 64 for bb == 0
inline u64 ClearLSB(u64 bb) { return bb & (bb - 1); }

#if CHESSICAL_PEXT
// (Measured: storing the attack sets as 16 bits + PDEP shrinks the tables to 210 KB but is slower - the extra
// 3-cycle PDEP costs more than the cache misses it saves, because the occupancies a search meets repeat a lot.)
struct SliderTable { u64 mask; u64* attacks; };
struct alignas(32) SliderPair { SliderTable rook, bishop; };   // queen lookups touch one cache line
static SliderPair SliderTables[64];
alignas(64) static u64 RookAttackStore[102400], BishopAttackStore[5248];

static u64 slideAttacks(int sq, u64 occ, const int (*dirs)[2])
{
    u64 result = 0;
    for (int d = 0; d < 4; d++)
    {
        int r = (sq >> 3) + dirs[d][0], f = (sq & 7) + dirs[d][1];
        while (r >= 0 && r < 8 && f >= 0 && f < 8)
        {
            u64 bit = 1ULL << (r * 8 + f);
            result |= bit;
            if (occ & bit) break;
            r += dirs[d][0]; f += dirs[d][1];
        }
    }
    return result;
}

static void initSliderTables()
{
    static const int rookDirs[4][2] = { {1,0},{-1,0},{0,1},{0,-1} };
    static const int bishopDirs[4][2] = { {1,1},{1,-1},{-1,1},{-1,-1} };
    u64* rookNext = RookAttackStore; u64* bishopNext = BishopAttackStore;
    for (int sq = 0; sq < 64; sq++)
    {
        for (int pass = 0; pass < 2; pass++)
        {
            const int (*dirs)[2] = pass == 0 ? rookDirs : bishopDirs;
            // relevant occupancy mask: every ray square except the last one on the board edge
            u64 mask = 0;
            for (int d = 0; d < 4; d++)
            {
                int r = (sq >> 3) + dirs[d][0], f = (sq & 7) + dirs[d][1];
                while (r + dirs[d][0] >= 0 && r + dirs[d][0] < 8 && f + dirs[d][1] >= 0 && f + dirs[d][1] < 8)
                {
                    mask |= 1ULL << (r * 8 + f);
                    r += dirs[d][0]; f += dirs[d][1];
                }
            }
            SliderTable& t = pass == 0 ? SliderTables[sq].rook : SliderTables[sq].bishop;
            t.mask = mask;
            t.attacks = pass == 0 ? rookNext : bishopNext;
            int bits = std::popcount(mask);
            for (u64 i = 0; i < (1ULL << bits); i++)
                t.attacks[i] = slideAttacks(sq, _pdep_u64(i, mask), dirs);
            (pass == 0 ? rookNext : bishopNext) += (1ULL << bits);
        }
    }
}
inline u64 GetBishopTargets(u64 occupation, int sq) { const SliderTable& t = SliderTables[sq].bishop; return t.attacks[_pext_u64(occupation, t.mask)]; }
inline u64 GetRookTargets(u64 occupation, int sq) { const SliderTable& t = SliderTables[sq].rook; return t.attacks[_pext_u64(occupation, t.mask)]; }
#else
inline u64 MaskHigh(u64 bb) { return 0x7FFFFFFFFFFFFFFFULL >> std::countl_zero(bb | 1); }
inline u64 MaskLow(u64 bb) { return bb ^ (bb - 1); }
inline u64 GenLine(u64 line, u64 blocker, u64 below) { return (MaskLow(blocker & ~below) ^ MaskHigh(blocker & below)) & line; }
inline u64 GetBishopTargets(u64 occupation, int sq)
{
    u64 piece = 1ULL << sq, blocker = occupation & ~piece, below = piece - 1;
    return GenLine(Diagonals[sq], blocker & Diagonals[sq], below) | GenLine(AntiDiagonals[sq], blocker & AntiDiagonals[sq], below);
}
inline u64 GetRookTargets(u64 occupation, int sq)
{
    u64 piece = 1ULL << sq, blocker = occupation & ~piece, below = piece - 1;
    u64 h = 0xFFULL << (sq & 56), v = 0x0101010101010101ULL << (sq & 7);
    return GenLine(h, blocker & h, below) | GenLine(v, blocker & v, below);
}
#endif
inline u64 GetQueenTargets(u64 occupation, int sq) { return GetBishopTargets(occupation, sq) | GetRookTargets(occupation, sq); }

static void initBitboards()
{
    for (int sq = 0; sq < 64; sq++)
    {
        int r = sq >> 3, f = sq & 7;
        u64 king = 0, knight = 0, diag = 0, anti = 0, orth = 0;
        for (int dr = -2; dr <= 2; dr++)
            for (int df = -2; df <= 2; df++)
            {
                int rr = r + dr, ff = f + df;
                if (rr < 0 || rr > 7 || ff < 0 || ff > 7) continue;
                int adr = std::abs(dr), adf = std::abs(df);
                if (adr <= 1 && adf <= 1 && (adr || adf)) king |= 1ULL << (rr * 8 + ff);
                if ((adr == 1 && adf == 2) || (adr == 2 && adf == 1)) knight |= 1ULL << (rr * 8 + ff);
            }
        for (int i = -7; i <= 7; i++)
        {
            int rr = r + i, ff = f + i;
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) diag |= 1ULL << (rr * 8 + ff);
            rr = r + i; ff = f - i;
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) anti |= 1ULL << (rr * 8 + ff);
        }
        orth = (0xFFULL << (sq & 56)) | (0x0101010101010101ULL << (sq & 7));
        KingTargets[sq] = king; KnightTargets[sq] = knight;
        Diagonals[sq] = diag; AntiDiagonals[sq] = anti;
        DiagonalMask[sq] = (diag | anti) & ~(1ULL << sq);
        OrthogonalMask[sq] = orth & ~(1ULL << sq);
    }
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++)
        {
            Between[a][b] = 0;
            int dr = (b >> 3) - (a >> 3), df = (b & 7) - (a & 7);
            if (a == b || !(dr == 0 || df == 0 || std::abs(dr) == std::abs(df))) continue;
            int sr = (dr > 0) - (dr < 0), sf = (df > 0) - (df < 0);
            for (int r = (a >> 3) + sr, f = (a & 7) + sf; r * 8 + f != b; r += sr, f += sf)
                Between[a][b] |= 1ULL << (r * 8 + f);
        }
#if CHESSICAL_PEXT
    initSliderTables();
#endif
}

// ------------------------------------------------------------------------------------------------
//  Zobrist
// ------------------------------------------------------------------------------------------------
static u64 ZobristBoard[64][14], ZobristFlags[64], ZobristSide;

static u64 splitmix64(u64& s)
{
    u64 z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void initZobrist()
{
    u64 seed = 228126;
    for (int sq = 0; sq < 64; sq++)
    {
        ZobristBoard[sq][0] = ZobristBoard[sq][1] = 0;
        for (int p = 2; p < 14; p++) ZobristBoard[sq][p] = splitmix64(seed);
        ZobristFlags[sq] = splitmix64(seed);
    }
    ZobristSide = splitmix64(seed);
}
inline u64 zPieceSquare(int piece, int sq) { return ZobristBoard[sq][piece >> 1]; }

// ------------------------------------------------------------------------------------------------
//  Evaluation: piece-square tables plus a small neural network, both in whole numbers and updated move by move
//
//  Seen by the side to move:   (phase * midgame + (1024 - phase) * endgame + 1024 * network) >> 10
//    * tables: a midgame and an endgame value for every piece on every square, blended by the material on the board
//    * network: every piece on its square adds a row of numbers to the 256 neurons of each side. A side sees the board
//      from its own end, and mirrored if its king is on the files e-h, so its king always stands on a-d. The neurons
//      are clipped to 0 .. 255 and squared; the squares are weighted, those of the side to move and those of the other side
//      differently. (The square is new in 2.1: about 35 Elo at equal depth, for one more multiplication.)
//      The result is limited to +-NetLimit centipawns. That limit is part of the evaluation: thanks to it many moves at
//      the leaves can be ruled out exactly by the tables alone (see Board::LeafView). With 300 instead of the 150 of 2.0
//      the engine needs about 11% more time to the same depth, but plays about 36 Elo better there; more than 300 only
//      costs time
//  All numbers were trained on games that Chessical played against itself.
// ------------------------------------------------------------------------------------------------
namespace Ev
{
    constexpr int CheckmateBase = 9000;
    constexpr int CheckmateScore = 9999;
    constexpr int MaxEval = CheckmateBase - 1;         // an evaluation never looks like a mate score
    inline bool isCheckmate(int score) { return std::abs(score) > CheckmateBase; }
    inline int checkmate(int ply) { return ply - CheckmateScore; }
    inline int mateDistance(int score) { int plies = CheckmateScore - std::abs(score); return (plies + 1) / 2; }

    constexpr int PhaseShift = 10, PhaseOne = 1 << PhaseShift;
    static const short PhaseValues[8] = { 0, 42, 42, 86, 172, 0, 0, 0 };   // all pieces of both sides: 1024 (6 and 7: no piece)
#ifndef CHESSICAL_HIDDEN     // (another size or limit needs a network trained for it: -DCHESSICAL_NETFILE)
#define CHESSICAL_HIDDEN 256
#endif
#ifndef CHESSICAL_LIMIT
#define CHESSICAL_LIMIT 300
#endif
    constexpr int Hidden = CHESSICAL_HIDDEN;           // neurons per side
    constexpr int NetMax = 255, NetShift = 14;         // a neuron is limited to 0 .. 255, and its square is what counts
    constexpr int NetLimit = CHESSICAL_LIMIT;          // the network adds or takes at most this many centipawns
    constexpr int NetRange = NetLimit * PhaseOne;      // the most the network can add, in the units of the scaled evaluation

    static int16_t MidgameTables[6 * 64], EndgameTables[6 * 64];       // [piece][square], the mover's 8th rank first
    alignas(64) static int16_t Features[12 * 64 + 1][Hidden];        // [own or other side's piece, square][neuron]; the last row is zero
    alignas(64) static int16_t FeatureBias[Hidden], Output[2][Hidden];  // Output: [side to move, other side]
    static int OutputBias = 0;
    constexpr int MaxOutput = 128;                     // an output weight is at most this large: weight * neuron fits into 16 bits

    // both tables in one int: midgame * 65536 + endgame. One load and one add per piece instead of two; the sums
    // stay far inside 16 bits, so unpacking gives exactly the two separate sums.
    static int PackedTables[8 * 64];               // (rows 6 and 7: no piece, zero)
    // [piece index][square, white's view]: the most a quiet move (no capture, no promotion) of that piece from that
    // square can add to the midgame and the endgame score of the side that moves it. The phase stays the same, so
    // blended with it this bounds the tables' part of the evaluation after the move
    static short QuietGainMg[6][64], QuietGainEg[6][64];
    // [single or double push][the pawn's new square]: what a pawn push adds to the scaled tables' part of the evaluation is
    // PushEg + phase * PushDiff. All pushes are compared with alpha at once (Board::LeafView::uselessPushes)
    alignas(32) static int PushEg[2][64], PushDiff[2][64];
    // the most a plain capture (no promotion, no en passant) can add to the mover's midgame and endgame score, by the
    // captured piece: pawn on its 2nd-5th / on its 6th-7th rank, knight, bishop, rook, queen (lanes 6 and 7: nothing);
    // and the phase the captured piece takes off the board. See Board::usefulVictims
    constexpr int CaptureGroups = 6;
    alignas(32) static int CaptureGainMg[8], CaptureGainEg[8], CapturePhase[8];

    // no sum of the network can leave 32 bits: every output weight fits, and so does the largest possible total
    static bool fitsInt()
    {
        i64 most = std::abs((i64)OutputBias);
        for (int side = 0; side < 2; side++)
            for (int i = 0; i < Hidden; i++) { const int w = std::abs((int)Output[side][i]); if (w > MaxOutput) return false; most += (i64)w * NetMax * NetMax; }
        return most <= INT_MAX;
    }

    // reads the network from the text at the end of this file: 6 bits per character ("A" .. "Z" "a" .. "z" "0" .. "9" "+" "-" =
    // 0 .. 63), the highest bit first. Every row of numbers starts with 4 bits, k. A number z is written as z >> k ones, a
    // zero and the lowest k bits of z - or, if that were 20 ones or more, as 20 ones and 24 bits. Its lowest bit is the sign.
    // The first number is the size of the network. False: it isn't the size this program was built for
    static bool readNetwork(const char* text)
    {
        u64 buffer = 0;             // the next bits, the first of them on top
        int have = 0;
        auto take = [&](int bits) -> u32
        {
            for (; have <= 56 && *text; have += 6)
            {
                const char c = *text++;
                const u64 d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : 63;
                buffer |= d << (58 - have);
            }
            const u32 v = bits ? (u32)(buffer >> (64 - bits)) : 0;
            buffer <<= bits; have -= bits;
            return v;
        };
        auto row = [&](int16_t* out, int count) -> int      // returns the last number
        {
            const int k = (int)take(4);
            int v = 0;
            for (int i = 0; i < count; i++)
            {
                take(0);                                    // fills the buffer: a number has 44 bits at most
                const int ones = std::countl_one(buffer);
                u32 z;
                if (ones < 20) { take(ones + 1); z = ((u32)ones << k) | take(k); }
                else { take(20); z = take(24); }
                v = (z & 1) ? -(int)(z >> 1) - 1 : (int)(z >> 1);
                if (out) out[i] = (int16_t)v;
            }
            return v;
        };
        if (row(nullptr, 1) != Hidden) return false;
        row(MidgameTables, 6 * 64);
        row(EndgameTables, 6 * 64);
        for (int i = 0; i < 12 * 64; i++) row(Features[i], Hidden);
        row(FeatureBias, Hidden);
        row(Output[0], Hidden);
        row(Output[1], Hidden);
        OutputBias = row(nullptr, 1);
        return fitsInt();
    }
#ifdef CHESSICAL_NETFILE   // builds for experiments: "chessical.net" in the working folder replaces the built-in network
    // the network file of the trainer: "CNT2", neurons, limit, shift, 1 (squares), 1, 1, 0, 64 bytes, tables, features, bias,
    // output weights, output bias
    static bool loadNetwork(const char* path)
    {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        int head[8] = {};
        char map[64];
        bool ok = std::fread(head, 4, 8, f) == 8 && std::fread(map, 1, 64, f) == 64 && head[0] == 0x32544E43 && head[1] == Hidden && head[2] == NetLimit &&
                  head[3] == NetShift && head[4] == 1 && head[5] == 1 && head[6] == 1;
        ok = ok && std::fread(MidgameTables, 2, 384, f) == 384 && std::fread(EndgameTables, 2, 384, f) == 384 && std::fread(Features, 2, 768 * Hidden, f) == 768 * Hidden &&
             std::fread(FeatureBias, 2, Hidden, f) == Hidden && std::fread(Output, 2, 2 * Hidden, f) == 2 * Hidden && std::fread(&OutputBias, 4, 1, f) == 1;
        std::fclose(f);
        return ok && fitsInt();
    }
#endif
    static void init()
    {
        for (int i = 0; i < 6 * 64; i++) PackedTables[i] = MidgameTables[i] * 65536 + EndgameTables[i];
        // the most a quiet move of piece type pi from (table) square f can gain, midgame or endgame
        for (int pi = 0; pi < 6; pi++)
            for (int f = 0; f < 64; f++)
            {
                u64 targets;
                switch (pi)
                {
                    case 0: targets = (f >= 8 ? 1ULL << (f - 8) : 0) | (f >= 48 ? 1ULL << (f - 16) : 0); break;
                    case 1: targets = KnightTargets[f]; break;
                    case 2: targets = DiagonalMask[f]; break;
                    case 3: targets = OrthogonalMask[f]; break;
                    case 4: targets = DiagonalMask[f] | OrthogonalMask[f]; break;
                    default: targets = KingTargets[f]; break;
                }
                int bestMg = -30000, bestEg = -30000;
                for (; targets; targets = ClearLSB(targets))
                {
                    int t = LSB(targets);
                    bestMg = std::max(bestMg, MidgameTables[pi * 64 + t] - MidgameTables[pi * 64 + f]);
                    bestEg = std::max(bestEg, EndgameTables[pi * 64 + t] - EndgameTables[pi * 64 + f]);
                }
                QuietGainMg[pi][f] = (short)bestMg; QuietGainEg[pi][f] = (short)bestEg;
            }
        for (int step = 0; step < 2; step++)
            for (int t = step ? 32 : 8; t < (step ? 40 : 48); t++)
            {
                const int f = t + (step ? 16 : 8), mg = MidgameTables[t] - MidgameTables[f], eg = EndgameTables[t] - EndgameTables[f];
                PushEg[step][t] = eg * PhaseOne; PushDiff[step][t] = mg - eg;
            }
        // every plain capture there is (table squares: row 0 is the mover's 8th rank, the victim sees the same square as t ^ 56)
        static const int victim[CaptureGroups] = { 0, 0, 1, 2, 3, 4 };
        for (int k = 0; k < 8; k++) { CaptureGainMg[k] = CaptureGainEg[k] = -30000; CapturePhase[k] = 0; }
        for (int k = 0; k < CaptureGroups; k++) CapturePhase[k] = PhaseValues[victim[k]];
        for (int pi = 0; pi < 6; pi++)
            for (int f = 0; f < 64; f++)
            {
                if (pi == 0 && (f < 16 || f >= 56)) continue;   // a pawn on its 7th rank promotes when it captures
                u64 targets = pi == 0 ? ((f & 7) != 7 ? 1ULL << (f - 7) : 0) | ((f & 7) != 0 ? 1ULL << (f - 9) : 0)
                            : pi == 1 ? KnightTargets[f] : pi == 5 ? KingTargets[f] : (pi != 3 ? DiagonalMask[f] : 0) | (pi != 2 ? OrthogonalMask[f] : 0);
                for (; targets; targets = ClearLSB(targets))
                {
                    const int t = LSB(targets), v = t ^ 56, row = v >> 3;
                    for (int k = 0; k < CaptureGroups; k++)
                    {
                        if (k < 2 && (row == 0 || row == 7 || (row >= 3) != (k == 0))) continue;
                        CaptureGainMg[k] = std::max(CaptureGainMg[k], MidgameTables[victim[k] * 64 + v] + MidgameTables[pi * 64 + t] - MidgameTables[pi * 64 + f]);
                        CaptureGainEg[k] = std::max(CaptureGainEg[k], EndgameTables[victim[k] * 64 + v] + EndgameTables[pi * 64 + t] - EndgameTables[pi * 64 + f]);
                    }
                }
            }
    }
    inline int pieceIndex(int piece) { return (piece >> 2) - 1; }
    inline int victimRow(int piece) { return ((piece >> 2) + 7) & 7; }     // pieceIndex, and 7 for no piece

    // ---- 16-bit vectors for the network: 16 numbers at a time with AVX2, 8 with SSE2 (every x86-64 CPU has it)
    // (always inlined: GCC for Windows may misalign 256-bit values that are passed to a function)
#define CHESSICAL_VECTOR __attribute__((always_inline)) inline
#if CHESSICAL_AVX2
    constexpr int Lanes = 16;
    using Vec = __m256i;
    CHESSICAL_VECTOR Vec load(const int16_t* p) { return _mm256_load_si256((const __m256i*)p); }
    CHESSICAL_VECTOR void store(int16_t* p, Vec v) { _mm256_store_si256((__m256i*)p, v); }
    CHESSICAL_VECTOR Vec add(Vec a, Vec b) { return _mm256_add_epi16(a, b); }
    CHESSICAL_VECTOR Vec sub(Vec a, Vec b) { return _mm256_sub_epi16(a, b); }
    CHESSICAL_VECTOR Vec clip(Vec a) { return _mm256_min_epi16(_mm256_max_epi16(a, _mm256_setzero_si256()), _mm256_set1_epi16(NetMax)); }
    CHESSICAL_VECTOR Vec weigh(Vec a, Vec w) { return _mm256_madd_epi16(_mm256_mullo_epi16(a, w), a); }     // a * a * w, two of them added up in 32 bits
    CHESSICAL_VECTOR Vec add32(Vec a, Vec b) { return _mm256_add_epi32(a, b); }
    CHESSICAL_VECTOR Vec zero() { return _mm256_setzero_si256(); }
    CHESSICAL_VECTOR int sum32(Vec v)
    {
        __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
        return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
    }
#elif defined(__SSE2__)
    constexpr int Lanes = 8;
    using Vec = __m128i;
    CHESSICAL_VECTOR Vec load(const int16_t* p) { return _mm_load_si128((const __m128i*)p); }
    CHESSICAL_VECTOR void store(int16_t* p, Vec v) { _mm_store_si128((__m128i*)p, v); }
    CHESSICAL_VECTOR Vec add(Vec a, Vec b) { return _mm_add_epi16(a, b); }
    CHESSICAL_VECTOR Vec sub(Vec a, Vec b) { return _mm_sub_epi16(a, b); }
    CHESSICAL_VECTOR Vec clip(Vec a) { return _mm_min_epi16(_mm_max_epi16(a, _mm_setzero_si128()), _mm_set1_epi16(NetMax)); }
    CHESSICAL_VECTOR Vec weigh(Vec a, Vec w) { return _mm_madd_epi16(_mm_mullo_epi16(a, w), a); }
    CHESSICAL_VECTOR Vec add32(Vec a, Vec b) { return _mm_add_epi32(a, b); }
    CHESSICAL_VECTOR Vec zero() { return _mm_setzero_si128(); }
    CHESSICAL_VECTOR int sum32(Vec a)
    {
        a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
        return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
    }
#else
    constexpr int Lanes = 1;
    using Vec = int;
    CHESSICAL_VECTOR Vec load(const int16_t* p) { return *p; }
    CHESSICAL_VECTOR void store(int16_t* p, Vec v) { *p = (int16_t)v; }
    CHESSICAL_VECTOR Vec add(Vec a, Vec b) { return a + b; }
    CHESSICAL_VECTOR Vec sub(Vec a, Vec b) { return a - b; }
    CHESSICAL_VECTOR Vec clip(Vec a) { return std::clamp(a, 0, NetMax); }
    CHESSICAL_VECTOR Vec weigh(Vec a, Vec w) { return a * w * a; }
    CHESSICAL_VECTOR Vec add32(Vec a, Vec b) { return a + b; }
    CHESSICAL_VECTOR Vec zero() { return 0; }
    CHESSICAL_VECTOR int sum32(Vec a) { return a; }
#endif
#undef CHESSICAL_VECTOR
    // the network's part of the evaluation in centipawns, from the neurons of the side to move and those of the other side
    inline int network(const int16_t* us, const int16_t* them)
    {
        Vec s = zero();
        for (int i = 0; i < Hidden; i += Lanes)
            s = add32(s, add32(weigh(clip(load(us + i)), load(Output[0] + i)), weigh(clip(load(them + i)), load(Output[1] + i))));
        return std::clamp((sum32(s) + OutputBias) >> NetShift, -NetLimit, NetLimit);
    }
}

// the tables' part of the evaluation
struct Evaluation
{
    int packed = 0;          // midgame * 65536 + endgame (white's point of view)
    int ph = 0;              // game phase: the sum of the PhaseValues of all pieces

    inline int mg() const { return (int16_t)(uint16_t)((uint32_t)(packed + 0x8000) >> 16); }
    inline int eg() const { return (int16_t)(uint16_t)(uint32_t)packed; }

    //1024 times both scores blended by the phase, white's point of view
    inline int scaled() const
    {
        const int m = mg(), e = eg();
        return Ev::PhaseOne * e + std::min(ph, Ev::PhaseOne) * (m - e);      // (promotions can lift the phase above 1024)
    }
    inline void addScore(int pieceIndex, int sq) { packed += Ev::PackedTables[(pieceIndex << 6) | sq]; }
    inline void subScore(int pieceIndex, int sq) { packed -= Ev::PackedTables[(pieceIndex << 6) | sq]; }
    inline void addPiece(int piece, int sq)
    {
        int pi = Ev::pieceIndex(piece);
        ph += Ev::PhaseValues[pi];
        if ((piece & P::ColorMask) == P::White) addScore(pi, sq ^ 56); else subScore(pi, sq);
    }
    inline void removePiece(int piece, int sq)
    {
        int pi = Ev::pieceIndex(piece);
        ph -= Ev::PhaseValues[pi];
        if ((piece & P::ColorMask) == P::White) subScore(pi, sq ^ 56); else addScore(pi, sq);
    }
    inline void update(const Move& m)
    {
        //the moving piece leaves 'from' and arrives on 'to', the captured one (row 7, zeros, if there is none) is gone:
        //one difference for the side to move, no branch. Black's tables are white's upside down.
        const bool white = (m.flags & P::ColorMask) == P::White;
        const int flip = white ? 56 : 0, to = m.to ^ flip, pm = Ev::pieceIndex(m.movingPiece()) << 6, victim = Ev::victimRow(m.target);
        const int gain = Ev::PackedTables[pm | to] - Ev::PackedTables[pm | (m.from ^ flip)] + Ev::PackedTables[(victim << 6) | (to ^ 56)];
        packed += white ? gain : -gain;
        ph -= Ev::PhaseValues[victim];
        if (m.flags >= 32) special(m);     // en passant, promotion or castling: rare, so this branch is predicted well
    }
    __attribute__((noinline)) void special(const Move& m)
    {
        switch (m.flags)
        {
            case P::EnPassant | P::BlackPawn: removePiece(P::WhitePawn, m.to + 8); break;
            case P::EnPassant | P::WhitePawn: removePiece(P::BlackPawn, m.to - 8); break;
            case P::CastleShort | P::Black: removePiece(P::BlackRook, 63); addPiece(P::BlackRook, 61); break;
            case P::CastleLong | P::Black:  removePiece(P::BlackRook, 56); addPiece(P::BlackRook, 59); break;
            case P::CastleShort | P::White: removePiece(P::WhiteRook, 7);  addPiece(P::WhiteRook, 5); break;
            case P::CastleLong | P::White:  removePiece(P::WhiteRook, 0);  addPiece(P::WhiteRook, 3); break;
            default: removePiece(m.movingPiece(), m.to); addPiece(m.newPiece(), m.to); break;      // the pawn that arrived turns into a piece
        }
    }
};

// ------------------------------------------------------------------------------------------------
//  Board state (copy & make)
// ------------------------------------------------------------------------------------------------
constexpr u64 BlackQueensideRookBit = 0x0100000000000000ULL;
constexpr u64 BlackKingsideRookBit  = 0x8000000000000000ULL;
constexpr u64 BlackCastlingBits = BlackQueensideRookBit | BlackKingsideRookBit;
constexpr u64 WhiteQueensideRookBit = 0x0000000000000001ULL;
constexpr u64 WhiteKingsideRookBit  = 0x0000000000000080ULL;
constexpr u64 WhiteCastlingBits = WhiteQueensideRookBit | WhiteKingsideRookBit;

inline void ttPrefetch(u64 hash);   // defined together with the transposition table

// A self-checking build (-DCHESSICAL_CHECK, about 100 times slower): every shortcut of the search is compared with the long
// way - each evaluation, each move judged without being played, each move left out, each hash key, each "certainly not in
// check". The command "selfcheck" prints how many were compared; the first difference stops the program
#ifdef CHESSICAL_CHECK
#define CHESSICAL_SELFCHECK(x) x
#else
#define CHESSICAL_SELFCHECK(x)
#endif
struct Board;
namespace Check
{
    enum Kind { Evaluations, Previews, LeftOut, HashKeys, NoCheck, Legal, Evasions, Kinds };
    static void evaluation(const Board& b, int value);                             // the evaluation of a position
    static void preview(const Board& b, const Move& m, int network);               // the network's part after a move
    static void leftOut(const Board& b, const Move& m, int alpha);                 // a move that can't score more than alpha
    static void captures(const Board& b, const Move* kept, int count, int alpha);  // the captures of a leaf that were kept
    static void quiets(const Board& b, int piece, int from, u64 targets, int alpha);   // quiet moves counted together
    static void hashKey(const Board& b);
    static void notInCheck(const Board& b);
    static void legal(const Board& b);                                             // a move played without the legality test
    static void evasions(const Board& b, u64 targets);
}

class Searcher;
struct Board
{
    //by name, and as an array: [0] white, [1] black, [2..7] pawns .. kings (piece type >> 2, plus 1)
    union { u64 BB[8] = {}; struct { u64 White, Black, Pawns, Knights, Bishops, Rooks, Queens, Kings; }; };
    u64 CastleFlags = 0, EnPassant = 0;
    int SideToMove = WHITE;
    Evaluation Eval;
    bool Safe = false;          // the side to move is certainly not in check (the last move certainly gave none)
    u64 ZobristHash = 0;
    // the neurons of the evaluation network, [0] seen by white, [1] by black. Computed only when an evaluation needs them
    // (NetReady), from the position before (see Searcher::needNet): most positions never do
    alignas(32) int16_t Net[2][Ev::Hidden];
    u8 View[2] = { 0, 56 };     // how that side sees a square (xor): upside down for black, mirrored if its king is on e-h
    bool NetReady = false;
    Move Last;                  // the move that led to this position

    //the evaluation, seen by the side to move. Needs the neurons
    inline int signedScore() const
    {
        const int us = SideToMove == WHITE ? 0 : 1;
        const int value = std::clamp((SideToMove * Eval.scaled() + Ev::PhaseOne * Ev::network(Net[us], Net[us ^ 1])) >> Ev::PhaseShift, -Ev::MaxEval, Ev::MaxEval);
        CHESSICAL_SELFCHECK(Check::evaluation(*this, value);)
        return value;
    }

    //the neurons of one side added up from its view of all pieces. 'cache' holds the last result for this side with the
    //same view and the pieces it belongs to: only the pieces that have changed since then are added and subtracted
    struct NetCache { alignas(32) int16_t n[2][2][Ev::Hidden]; u64 bb[2][2][2][6]; bool valid = false; };
    static void clearCache(NetCache& c)
    {
        for (int side = 0; side < 2; side++) for (int m = 0; m < 2; m++) std::memcpy(c.n[side][m], Ev::FeatureBias, sizeof Ev::FeatureBias);
        std::memset(c.bb, 0, sizeof c.bb);
        c.valid = true;
    }
    __attribute__((noinline)) void refreshNet(int side, NetCache& cache)
    {
        const int x = View[side], m = x & 1;
        int16_t* const n = cache.n[side][m];
        for (int c = 0; c < 2; c++)
            for (int t = 0; t < 6; t++)
            {
                u64& old = cache.bb[side][m][c][t];
                const u64 now = BB[c] & BB[t + 2];
                const int16_t (*rows)[Ev::Hidden] = Ev::Features + (c == side ? 0 : 384) + t * 64;
                for (u64 bits = now & ~old; bits; bits = ClearLSB(bits))
                {
                    const int16_t* const row = rows[LSB(bits) ^ x];
                    for (int i = 0; i < Ev::Hidden; i += Ev::Lanes) Ev::store(n + i, Ev::add(Ev::load(n + i), Ev::load(row + i)));
                }
                for (u64 bits = old & ~now; bits; bits = ClearLSB(bits))
                {
                    const int16_t* const row = rows[LSB(bits) ^ x];
                    for (int i = 0; i < Ev::Hidden; i += Ev::Lanes) Ev::store(n + i, Ev::sub(Ev::load(n + i), Ev::load(row + i)));
                }
                old = now;
            }
        for (int i = 0; i < Ev::Hidden; i += Ev::Lanes) Ev::store(Net[side] + i, Ev::load(n + i));
    }
    void refreshNet(NetCache& cache)
    {
        for (int side = 0; side < 2; side++)
        {
            View[side] = (u8)((side ? 56 : 0) ^ ((LSB(Kings & BB[side]) & 4) ? 7 : 0));
            refreshNet(side, cache);
        }
        NetReady = true;
    }
    //the neurons after the last move, from those of the position before: a piece leaves a square, arrives on another, and
    //a captured one disappears. Only when a king crosses the middle of the board (its side then sees everything
    //mirrored), and after promotions, castling and en passant, refreshNet does it
    inline void updateNet(const Board& from, NetCache& cache)
    {
        const Move m = Last;
        const int mover = (m.flags & P::ColorMask) == P::White ? 0 : 1, type = (m.flags & P::TypeMask) >> 2;
        const bool crossed = type == (P::King >> 2) && ((m.from ^ m.to) & 4);
        NetReady = true;
        View[0] = from.View[0]; View[1] = from.View[1];
        if (__builtin_expect(crossed, 0)) View[mover] ^= 7;
        if (__builtin_expect(m.flags >= 32, 0)) { refreshNet(0, cache); refreshNet(1, cache); return; }
        const int pm = (type - 1) << 6, victim = m.target ? ((m.target >> 2) - 1) << 6 : -1;
        for (int side = 0; side < 2; side++)
        {
            if (__builtin_expect(crossed && side == mover, 0)) { refreshNet(side, cache); continue; }
            const int x = View[side], own = side == mover ? 0 : 384;
            const int16_t* const left = Ev::Features[own + pm + (m.from ^ x)], * const arrived = Ev::Features[own + pm + (m.to ^ x)];
            const int16_t* const taken = Ev::Features[victim >= 0 ? (own ^ 384) + victim + (m.to ^ x) : 768];
            for (int i = 0; i < Ev::Hidden; i += Ev::Lanes)
                Ev::store(Net[side] + i, Ev::sub(Ev::add(Ev::load(from.Net[side] + i), Ev::load(arrived + i)), Ev::add(Ev::load(left + i), Ev::load(taken + i))));
        }
    }
    //the network's part of the evaluation after a plain move (no promotion, en passant or castling), seen by the
    //opponent, without playing the move
    inline int netAfter(const Move& m, NetCache& cache) const
    {
        const int mover = SideToMove == WHITE ? 0 : 1, pm = (((m.flags & P::TypeMask) >> 2) - 1) << 6, victim = m.target ? ((m.target >> 2) - 1) << 6 : -1;
        if (__builtin_expect((m.flags & P::TypeMask) == P::King && ((m.from ^ m.to) & 4), 0)) return netAfterPlaying(m, cache);
        Ev::Vec s = Ev::zero();
        for (int side = 0; side < 2; side++)
        {
            const int x = View[side], own = side == mover ? 0 : 384;
            const int16_t* const n = Net[side], * const weights = Ev::Output[side == mover ? 1 : 0];
            const int16_t* const left = Ev::Features[own + pm + (m.from ^ x)], * const arrived = Ev::Features[own + pm + (m.to ^ x)];
            const int16_t* const taken = Ev::Features[victim >= 0 ? (own ^ 384) + victim + (m.to ^ x) : 768];
            for (int i = 0; i < Ev::Hidden; i += Ev::Lanes)
                s = Ev::add32(s, Ev::weigh(Ev::clip(Ev::sub(Ev::add(Ev::load(n + i), Ev::load(arrived + i)), Ev::add(Ev::load(left + i), Ev::load(taken + i)))), Ev::load(weights + i)));
        }
        return std::clamp((Ev::sum32(s) + Ev::OutputBias) >> Ev::NetShift, -Ev::NetLimit, Ev::NetLimit);
    }
    //the same for all quiet moves of one piece: what they have in common, the neurons without the piece, is computed once
    struct Lifted { bool ready = false; const int16_t (*rows[2])[Ev::Hidden]; alignas(32) int16_t n[2][Ev::Hidden]; };
    inline int netAfterQuiet(const Move& m, Lifted& piece, NetCache& cache) const
    {
        if (__builtin_expect((m.flags & P::TypeMask) == P::King && ((m.from ^ m.to) & 4), 0)) return netAfterPlaying(m, cache);
        const int mover = SideToMove == WHITE ? 0 : 1;
        if (!piece.ready)
        {
            piece.ready = true;
            for (int side = 0; side < 2; side++)
            {
                piece.rows[side] = Ev::Features + (side == mover ? 0 : 384) + ((((m.flags & P::TypeMask) >> 2) - 1) << 6);
                const int16_t* const left = piece.rows[side][m.from ^ View[side]];
                for (int i = 0; i < Ev::Hidden; i += Ev::Lanes) Ev::store(piece.n[side] + i, Ev::sub(Ev::load(Net[side] + i), Ev::load(left + i)));
            }
        }
        Ev::Vec s = Ev::zero();
        for (int side = 0; side < 2; side++)
        {
            const int16_t* const n = piece.n[side], * const arrived = piece.rows[side][m.to ^ View[side]], * const weights = Ev::Output[side == mover ? 1 : 0];
            for (int i = 0; i < Ev::Hidden; i += Ev::Lanes)
                s = Ev::add32(s, Ev::weigh(Ev::clip(Ev::add(Ev::load(n + i), Ev::load(arrived + i))), Ev::load(weights + i)));
        }
        return std::clamp((Ev::sum32(s) + Ev::OutputBias) >> Ev::NetShift, -Ev::NetLimit, Ev::NetLimit);
    }
    __attribute__((noinline)) int netAfterPlaying(const Move& m, NetCache& cache) const
    {
        Board after;
        after.playMove(*this, m);
        after.updateNet(*this, cache);
        const int us = SideToMove == WHITE ? 0 : 1;
        return Ev::network(after.Net[us ^ 1], after.Net[us]);
    }

    bool canWhiteCastleLong()  const { return (CastleFlags & WhiteQueensideRookBit) && !((Black | White) & 0x000000000000000EULL); }
    bool canWhiteCastleShort() const { return (CastleFlags & WhiteKingsideRookBit)  && !((Black | White) & 0x0000000000000060ULL); }
    bool canBlackCastleLong()  const { return (CastleFlags & BlackQueensideRookBit) && !((Black | White) & 0x0E00000000000000ULL); }
    bool canBlackCastleShort() const { return (CastleFlags & BlackKingsideRookBit)  && !((Black | White) & 0x6000000000000000ULL); }

    inline int getPiece(int sq) const
    {
        auto bit = [&](u64 bb, int shift) { return (int)((bb >> sq) & 1) << shift; };
        return bit(Black | White, 0) | bit(White, 1) | bit(Pawns | Bishops | Queens, 2) |
               bit(Knights | Bishops | Kings, 3) | bit(Kings | Rooks | Queens, 4);
    }

    void setBit(int sq, int piece)
    {
        u64 bb = 1ULL << sq;
        switch (piece & P::ColorMask) { case P::Black: Black |= bb; break; case P::White: White |= bb; break; }
        switch (piece & P::TypeMask)
        {
            case P::Pawn: Pawns |= bb; break;     case P::Knight: Knights |= bb; break;
            case P::Bishop: Bishops |= bb; break; case P::Rook: Rooks |= bb; break;
            case P::Queen: Queens |= bb; break;   case P::King: Kings |= bb; break;
        }
    }

    void updateEval()
    {
        Eval = Evaluation();
        for (u64 bits = Black | White; bits; bits = ClearLSB(bits)) { int sq = LSB(bits); Eval.addPiece(getPiece(sq), sq); }
        NetReady = false;
    }

    void updateHash()
    {
        ZobristHash = (SideToMove == BLACK) ? ZobristSide : 0;
        for (u64 bits = White | Black; bits; bits = ClearLSB(bits)) { int sq = LSB(bits); ZobristHash ^= zPieceSquare(getPiece(sq), sq); }
        for (u64 bits = CastleFlags | EnPassant; bits; bits = ClearLSB(bits)) ZobristHash ^= ZobristFlags[LSB(bits)];
    }

    inline void copyBitboards(const Board& from, u64 mask)
    {
        const u64 keep = ~mask;
        White = from.White & keep; Black = from.Black & keep; Pawns = from.Pawns & keep; Knights = from.Knights & keep;
        Bishops = from.Bishops & keep; Rooks = from.Rooks & keep; Queens = from.Queens & keep; Kings = from.Kings & keep;
    }

    inline bool isAttackedByWhite(int sq) const
    {
        u64 pieces = White & Knights;
        if (pieces && (pieces & KnightTargets[sq])) return true;
        pieces = White & Kings;
        if (pieces && (pieces & KingTargets[sq])) return true;
        //Warning: pawn attacks do not consider en-passant!
        pieces = White & Pawns;
        u64 left = (pieces & 0xFEFEFEFEFEFEFEFEULL) << 7, right = (pieces & 0x7F7F7F7F7F7F7F7FULL) << 9;
        if ((left | right) & (1ULL << sq)) return true;
        //sliders last: the (relatively) expensive table lookup only happens if a slider stands on a ray through sq
        const u64 occ = Black | White;
        pieces = White & (Queens | Bishops) & DiagonalMask[sq];
        if (pieces && (pieces & GetBishopTargets(occ, sq))) return true;
        pieces = White & (Queens | Rooks) & OrthogonalMask[sq];
        return pieces && (pieces & GetRookTargets(occ, sq));
    }

    inline bool isAttackedByBlack(int sq) const
    {
        u64 pieces = Black & Knights;
        if (pieces && (pieces & KnightTargets[sq])) return true;
        pieces = Black & Kings;
        if (pieces && (pieces & KingTargets[sq])) return true;
        pieces = Black & Pawns;
        u64 left = (pieces & 0xFEFEFEFEFEFEFEFEULL) >> 9, right = (pieces & 0x7F7F7F7F7F7F7F7FULL) >> 7;
        if ((left | right) & (1ULL << sq)) return true;
        const u64 occ = Black | White;
        pieces = Black & (Queens | Bishops) & DiagonalMask[sq];
        if (pieces && (pieces & GetBishopTargets(occ, sq))) return true;
        pieces = Black & (Queens | Rooks) & OrthogonalMask[sq];
        return pieces && (pieces & GetRookTargets(occ, sq));
    }

    inline bool isChecked(int color) const
    {
        return color == WHITE ? isAttackedByBlack(LSB(Kings & White)) : isAttackedByWhite(LSB(Kings & Black));
    }

    // In check: the squares a piece other than the king must move to: that of the checking piece or one between it and
    // the king. With two checking pieces there is none - only the king can move. (En passant is always tested instead.)
    inline u64 evasionTargets() const
    {
        const bool white = SideToMove == WHITE;
        const u64 own = white ? White : Black, enemy = white ? Black : White, occ = White | Black, king = Kings & own;
        const int k = LSB(king);
        const u64 pawns = white ? ((king & 0xFEFEFEFEFEFEFEFEULL) << 7) | ((king & 0x7F7F7F7F7F7F7F7FULL) << 9)
                                : ((king & 0xFEFEFEFEFEFEFEFEULL) >> 9) | ((king & 0x7F7F7F7F7F7F7F7FULL) >> 7);
        const u64 checkers = enemy & ((pawns & Pawns) | (KnightTargets[k] & Knights) |
                                      (GetBishopTargets(occ, k) & (Bishops | Queens)) | (GetRookTargets(occ, k) & (Rooks | Queens)));
        return checkers & (checkers - 1) ? 0 : checkers | Between[k][LSB(checkers)];
    }

    // The squares of the side to move whose moves need the 'own king left in check?' test when that side is NOT in
    // check: the king itself and every piece that is pinned to it. Any other move is legal for sure (a capture can
    // never expose the king and en passant is tested separately), so the expensive attack test is skipped for it.
    inline u64 legalityTestMask() const
    {
        const u64 own = SideToMove == WHITE ? White : Black, enemy = (White | Black) ^ own, occ = White | Black;
        const u64 king = Kings & own;
        const int k = LSB(king);
        u64 mask = king;
        u64 snipers = ((Rooks | Queens) & enemy & OrthogonalMask[k]) | ((Bishops | Queens) & enemy & DiagonalMask[k]);
        for (; snipers; snipers = ClearLSB(snipers))
        {
            u64 blockers = Between[k][LSB(snipers)] & occ;
            if (!(blockers & (blockers - 1))) mask |= blockers & own;   // a single piece in between: pinned if it is ours
        }
        return mask;
    }
    static inline bool needsTest(const Move& m, u64 testMask) { return ((testMask >> m.from) & 1) || m.isEnPassant(); }

    // Which moves of the side to move can give check? 'discovered': own pieces that are the only piece between an own
    // slider and the enemy king (moving one may uncover a check). 'checkSquares[type]': the squares from which a piece
    // of that type attacks the enemy king, with the current occupancy.
    struct CheckInfo { u64 discovered; u64 checkSquares[8]; };
    inline void checkInfo(CheckInfo& ci) const
    {
        const u64 occ = White | Black, own = SideToMove == WHITE ? White : Black;
        const u64 enemyKing = Kings & ~own;
        const int ek = LSB(enemyKing);
        u64 disc = 0;
        u64 snipers = ((Rooks | Queens) & own & OrthogonalMask[ek]) | ((Bishops | Queens) & own & DiagonalMask[ek]);
        for (; snipers; snipers = ClearLSB(snipers))
        {
            u64 blockers = Between[ek][LSB(snipers)] & occ;
            if (!(blockers & (blockers - 1))) disc |= blockers & own;
        }
        ci.discovered = disc;
        //a pawn of the side to move gives check from the squares that an enemy pawn on the king square would attack
        ci.checkSquares[P::Pawn >> 2] = SideToMove == WHITE
            ? ((enemyKing & 0xFEFEFEFEFEFEFEFEULL) >> 9) | ((enemyKing & 0x7F7F7F7F7F7F7F7FULL) >> 7)
            : ((enemyKing & 0xFEFEFEFEFEFEFEFEULL) << 7) | ((enemyKing & 0x7F7F7F7F7F7F7F7FULL) << 9);
        ci.checkSquares[P::Knight >> 2] = KnightTargets[ek];
        const u64 b = GetBishopTargets(occ, ek), r = GetRookTargets(occ, ek);
        ci.checkSquares[P::Bishop >> 2] = b;
        ci.checkSquares[P::Rook >> 2] = r;
        ci.checkSquares[P::Queen >> 2] = b | r;
        ci.checkSquares[P::King >> 2] = 0;
        ci.checkSquares[0] = ci.checkSquares[7] = ~0ULL;
    }
    // True if 'm' certainly doesn't give check: a plain move (no promotion, en passant or castling) of a piece that
    // can't uncover a check and doesn't land on a checking square. Why the current occupancy is good enough for the
    // slider squares: if the moving piece stood on the line between its target and the king, that line was blocked
    // anyway (else the king of the side NOT to move would be in check).
    static inline bool givesNoCheck(const Move& m, const CheckInfo& ci)
    {
        return m.flags < 32 && !((ci.discovered >> m.from) & 1) && !((ci.checkSquares[(m.flags & P::TypeMask) >> 2] >> m.to) & 1);
    }

    // ---- moves that can't matter at a leaf (a quiescence node, or the parent of quiescence nodes, not in check).
    // After a plain move that gives no check the opponent can stand pat, so the move scores at most the evaluation it
    // leads to (seen from the side that moves). If that is <= alpha the move changes nothing: it needn't be played, nor
    // tested for legality, nor even generated. That comparison is what most of the time at the leaves goes into. With s =
    // the tables' part after the move (seen by the side that moves, times 1024) and n = the network's part (seen by the opponent),
    //     the move scores more than alpha   exactly if   s - 1024 * n > 1024 * alpha   (see Board::signedScore)
    // The network can't add more than NetLimit. So most moves are decided by the tables alone, and only for those close to
    // alpha the network is asked - without playing the move.
    struct LeafView
    {
        Searcher& self;
        const Board& b;
        const int ply;
        int packed, ph, flip, idx, limit, low, high, alpha;
        LeafView(Searcher& searcher, const Board& board, int atPly, int a)
            : self(searcher), b(board), ply(atPly), packed(b.SideToMove * b.Eval.packed), ph(b.Eval.ph), flip(b.SideToMove == WHITE ? 56 : 0), idx(phaseIndex(ph)) { setAlpha(a); }
        //limit: the smallest value of s that counts as > alpha if the network says 0; below 'low' nothing it says can help,
        //from 'high' on nothing can hurt. (Evaluations are cut off at MaxEval: below that every move beats alpha.)
        inline void setAlpha(int a)
        {
            alpha = a;
            limit = a < -Ev::MaxEval ? -(1 << 29) : a * Ev::PhaseOne + 1;
            low = limit - Ev::NetRange; high = limit + Ev::NetRange;
        }
        static inline int mgOf(int p) { return (int16_t)(uint16_t)((uint32_t)(p + 0x8000) >> 16); }
        static inline int egOf(int p) { return (int16_t)(uint16_t)(uint32_t)p; }
        static inline int phaseIndex(int ph) { return std::min(ph, Ev::PhaseOne); }
        static inline int blend(int i, int mg, int eg) { return Ev::PhaseOne * eg + i * (mg - eg); }
        inline bool atMostAlpha(int s, const Move& m)
        {
            const bool result = s < low || (s < high && s < limit + Ev::PhaseOne * netAfter(m));
            CHESSICAL_SELFCHECK(if (result) Check::leftOut(b, m, alpha);)
            return result;
        }
        inline int netAfter(const Move& m);                         // (both defined after Searcher)
        inline int netAfter(const Move& m, Board::Lifted& piece);
        inline bool atMostAlpha(int s, const Move& m, Board::Lifted& piece)      // a quiet move, 'piece' shared by all moves of it
        {
            const bool result = s < low || (s < high && s < limit + Ev::PhaseOne * netAfter(m, piece));
            CHESSICAL_SELFCHECK(if (result) Check::leftOut(b, m, alpha);)
            return result;
        }
        // the tables' part of the evaluation after a plain capture of the piece m.target
        inline int afterCapture(const Move& m) const
        {
            const int pm = Ev::pieceIndex(m.flags & P::PieceMask) << 6, pv = Ev::pieceIndex(m.target) << 6, to = m.to ^ flip;
            const int p = packed + Ev::PackedTables[pm | to] - Ev::PackedTables[pm | (m.from ^ flip)] + Ev::PackedTables[pv | (to ^ 56)];
            return blend(phaseIndex(ph - Ev::PhaseValues[pv >> 6]), mgOf(p), egOf(p));
        }
        // ... and after a plain quiet move (the phase stays the same)
        inline int afterQuiet(const Move& m) const
        {
            const int pm = Ev::pieceIndex(m.flags & P::PieceMask) << 6;
            const int p = packed + Ev::PackedTables[pm | (m.to ^ flip)] - Ev::PackedTables[pm | (m.from ^ flip)];
            return blend(idx, mgOf(p), egOf(p));
        }
        // Pawn pushes to 'targets' (single, or double with step = 1): those that score at most alpha whatever the network says.
        // The tables' part after a push is that of the position plus a number that only depends on the square and the phase
        inline u64 uselessPushes(int step, u64 targets) const
        {
            const int most = low - blend(idx, mgOf(packed), egOf(packed));          // useless if it adds less than this
            u64 useless = 0;
#if CHESSICAL_AVX2
            const __m256i phase = _mm256_set1_epi32(idx), limits = _mm256_set1_epi32(most);
            for (int row = step ? 4 : 1; row <= (step ? 4 : 5); row++)              // (table squares: row 0 is the mover's 8th rank)
            {
                const __m256i gain = _mm256_add_epi32(_mm256_load_si256((const __m256i*)(Ev::PushEg[step] + 8 * row)),
                                                      _mm256_mullo_epi32(phase, _mm256_load_si256((const __m256i*)(Ev::PushDiff[step] + 8 * row))));
                useless |= (u64)(u32)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(limits, gain))) << (8 * row);
            }
            return (flip ? __builtin_bswap64(useless) : useless) & targets;
#else
            for (u64 t = targets; t; t = ClearLSB(t)) { const int sq = LSB(t) ^ flip; if (Ev::PushEg[step][sq] + idx * Ev::PushDiff[step][sq] < most) useless |= t & (0 - t); }
            return useless;
#endif
        }
        // every plain quiet move that adds at most gainMg and gainEg
        inline bool quietGainAtMostAlpha(int gainMg, int gainEg) const { return blend(idx, mgOf(packed) + gainMg, egOf(packed) + gainEg) < low; }
    };

    // The enemy pieces whose capture could matter for the side to move, plus every piece whose capture might give check.
    // One bound per kind of victim: the most a plain capture of it can add (Ev::CaptureGainMg / Eg), blended with the
    // phase it leaves. When the side to move is far behind - half of all quiescence nodes are 400 or more below alpha -
    // most victims, often all of them, drop out before a single capture is generated.
    // idxOf[piece index]: the phase index after capturing that piece
    static inline u64 usefulVictims(const Board& b, const LeafView& v, const CheckInfo& ci, int (&idxOf)[6])
    {
        const bool white = b.SideToMove == WHITE;
        const u64 enemy = white ? b.Black : b.White;
        const int mg = LeafView::mgOf(v.packed), eg = LeafView::egOf(v.packed);
        const u64 advanced = white ? 0x0000000000FFFF00ULL : 0x00FFFF0000000000ULL;     // the enemy's 6th and 7th rank
        u64 t = 0;
#if CHESSICAL_AVX2
        const __m256i phase = _mm256_sub_epi32(_mm256_set1_epi32(v.ph), _mm256_load_si256((const __m256i*)Ev::CapturePhase));
        const __m256i i8 = _mm256_min_epi32(phase, _mm256_set1_epi32(Ev::PhaseOne));
        const __m256i e8 = _mm256_add_epi32(_mm256_set1_epi32(eg), _mm256_load_si256((const __m256i*)Ev::CaptureGainEg));
        const __m256i m8 = _mm256_add_epi32(_mm256_set1_epi32(mg), _mm256_load_si256((const __m256i*)Ev::CaptureGainMg));
        const __m256i s8 = _mm256_add_epi32(_mm256_slli_epi32(e8, Ev::PhaseShift), _mm256_mullo_epi32(i8, _mm256_sub_epi32(m8, e8)));
        const __m256i useful = _mm256_cmpgt_epi32(s8, _mm256_set1_epi32(v.low - 1));             // s >= low
        alignas(32) int lanes[8];
        _mm256_store_si256((__m256i*)lanes, i8);
        idxOf[0] = lanes[1]; idxOf[1] = lanes[2]; idxOf[2] = lanes[3]; idxOf[3] = lanes[4]; idxOf[4] = lanes[5];
        const int m = _mm256_movemask_ps(_mm256_castsi256_ps(useful));
        t = b.Pawns & (((0 - (u64)(m & 1)) & ~advanced) | ((0 - (u64)((m >> 1) & 1)) & advanced));
        //lanes 2..5 (knight .. queen) as 64-bit masks over the four bitboards
        const __m256i four = _mm256_and_si256(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(_mm256_permute4x64_epi64(useful, 0b1001))),
                                              _mm256_loadu_si256((const __m256i*)&b.BB[3]));
        const __m128i two = _mm_or_si128(_mm256_castsi256_si128(four), _mm256_extracti128_si256(four, 1));
        t |= (u64)_mm_cvtsi128_si64(_mm_or_si128(two, _mm_unpackhi_epi64(two, two)));
#else
        const u64 kind[Ev::CaptureGroups] = { b.Pawns & ~advanced, b.Pawns & advanced, b.Knights, b.Bishops, b.Rooks, b.Queens };
        for (int k = 0; k < Ev::CaptureGroups; k++)
        {
            const int i = LeafView::phaseIndex(v.ph - Ev::CapturePhase[k]);
            idxOf[k == 0 ? 0 : k - 1] = i;
            const int s = LeafView::blend(i, mg + Ev::CaptureGainMg[k], eg + Ev::CaptureGainEg[k]);
            t |= s >= v.low ? kind[k] : 0;
        }
#endif
        t |= ci.checkSquares[P::Pawn >> 2] | ci.checkSquares[P::Knight >> 2] | ci.checkSquares[P::Bishop >> 2] | ci.checkSquares[P::Rook >> 2];
        return enemy & (ci.discovered ? ~0ULL : t);
    }

    //Plays a move of 'from' into this board (without the hash key). A jump table over the kinds of moves would cost a
    //mispredicted branch every few moves, so the ordinary ones - pawn moves, captures, any piece - need none: the
    //bitboards are indexed by color and piece type. Castling rights: a move from or to a corner loses that right (only
    //the rook that has it can stand there, or an enemy takes it), a king move both.
    inline void playMove(const Board& from, const Move& move)
    {
        const bool white = from.SideToMove == WHITE;
        const int type = move.flags & P::TypeMask;
        const u64 bbTo = 1ULL << move.to, bbFrom = 1ULL << move.from, both = bbFrom | bbTo;
        copyBitboards(from, (white ? from.Black : from.White) & bbTo);      // a captured piece disappears
        BB[white ? 0 : 1] ^= both;
        BB[(type >> 2) + 1] ^= both;
        CastleFlags = from.CastleFlags & ~both & ~(type == P::King ? (white ? WhiteCastlingBits : BlackCastlingBits) : 0);
        EnPassant = type == P::Pawn ? (white ? (bbTo >> 8) & (bbFrom << 8) : (bbTo << 8) & (bbFrom >> 8)) : 0;   // a double push
        SideToMove = -from.SideToMove;
        Safe = false;
        NetReady = false;
        Last = move;
        if (move.flags >= 32) playSpecial(move, white, bbTo);
    }
    //the rest of a promotion, en passant capture or castling (the mover has already arrived, as a pawn or king)
    __attribute__((noinline)) void playSpecial(const Move& move, bool white, u64 bbTo)
    {
        switch (move.flags & ~P::ColorMask)
        {
            case P::QueenPromotion:  Pawns ^= bbTo; Queens  |= bbTo; break;
            case P::RookPromotion:   Pawns ^= bbTo; Rooks   |= bbTo; break;
            case P::BishopPromotion: Pawns ^= bbTo; Bishops |= bbTo; break;
            case P::KnightPromotion: Pawns ^= bbTo; Knights |= bbTo; break;
            case P::EnPassant: { const u64 x = white ? bbTo >> 8 : bbTo << 8; Pawns ^= x; BB[white ? 1 : 0] ^= x; break; }
            case P::CastleShort: { const u64 x = white ? 0x00000000000000A0ULL : 0xA000000000000000ULL; Rooks ^= x; BB[white ? 0 : 1] ^= x; break; }
            case P::CastleLong:  { const u64 x = white ? 0x0000000000000009ULL : 0x0900000000000000ULL; Rooks ^= x; BB[white ? 0 : 1] ^= x; break; }
        }
    }

    inline void updateHash(const Board& from, const Move& move)
    {
        ZobristHash = from.ZobristHash ^ ZobristSide;
        ZobristHash ^= zPieceSquare(move.movingPiece(), move.from);
        ZobristHash ^= zPieceSquare(move.capturedPiece(), move.to);
        ZobristHash ^= zPieceSquare(move.newPiece(), move.to);
        if (move.flags >= 32)   // en passant, promotion or castling: rare, so this branch is predicted well
        {
            switch (move.flags)
            {
                case P::EnPassant | P::BlackPawn: ZobristHash ^= zPieceSquare(P::WhitePawn, move.to + 8); break;
                case P::EnPassant | P::WhitePawn: ZobristHash ^= zPieceSquare(P::BlackPawn, move.to - 8); break;
                case P::CastleShort | P::Black: ZobristHash ^= zPieceSquare(P::BlackRook, 63) ^ zPieceSquare(P::BlackRook, 61); break;
                case P::CastleLong | P::Black:  ZobristHash ^= zPieceSquare(P::BlackRook, 56) ^ zPieceSquare(P::BlackRook, 59); break;
                case P::CastleShort | P::White: ZobristHash ^= zPieceSquare(P::WhiteRook, 7) ^ zPieceSquare(P::WhiteRook, 5); break;
                case P::CastleLong | P::White:  ZobristHash ^= zPieceSquare(P::WhiteRook, 0) ^ zPieceSquare(P::WhiteRook, 3); break;
            }
        }
        //(a loop, not table lookups: it almost never runs, so its branch is predicted perfectly - measured faster)
        for (u64 bits = (CastleFlags ^ from.CastleFlags) | (EnPassant ^ from.EnPassant); bits; bits = ClearLSB(bits))
            ZobristHash ^= ZobristFlags[LSB(bits)];
    }

    //the hash of the position after 'move', without playing it (only used to prefetch: a wrong value costs time, nothing else)
    inline u64 hashAfter(const Move& move) const
    {
        u64 castle = CastleFlags, ep = EnPassant;
        return hashStep(ZobristHash, castle, ep, move);
    }
    //...after 'm1' and then 'm2' (a move of the position after m1)
    inline u64 hashAfter2(const Move& m1, const Move& m2) const
    {
        u64 castle = CastleFlags, ep = EnPassant;
        const u64 h = hashStep(ZobristHash, castle, ep, m1);
        return hashStep(h, castle, ep, m2);
    }
    //one move: h, castle and ep (castling rights and en passant bits of the position) are advanced past 'move'.
    //Branch-light, as it runs for every prefetch: a move from or to a corner removes that castling right (in a legal
    //position only the rook that has it can stand there), a king move both rights of its side.
    static inline u64 hashStep(u64 hash, u64& castleFlags, u64& enPassant, const Move& move)
    {
        const u64 bbFrom = 1ULL << move.from, bbTo = 1ULL << move.to;
        const bool white = (move.flags & P::ColorMask) == P::White;
        const int type = move.flags & P::TypeMask;
        u64 h = hash ^ ZobristSide ^ zPieceSquare(move.movingPiece(), move.from) ^
                zPieceSquare(move.capturedPiece(), move.to) ^ zPieceSquare(move.newPiece(), move.to);
        u64 castle = castleFlags & ~(bbFrom | bbTo) & ~(type == P::King ? (white ? WhiteCastlingBits : BlackCastlingBits) : 0);
        u64 ep = 0;
        if (move.flags >= 32)
        {
            switch (move.flags)
            {
                case P::EnPassant | P::BlackPawn: h ^= zPieceSquare(P::WhitePawn, move.to + 8); break;
                case P::EnPassant | P::WhitePawn: h ^= zPieceSquare(P::BlackPawn, move.to - 8); break;
                case P::CastleShort | P::Black: h ^= zPieceSquare(P::BlackRook, 63) ^ zPieceSquare(P::BlackRook, 61); break;
                case P::CastleLong | P::Black:  h ^= zPieceSquare(P::BlackRook, 56) ^ zPieceSquare(P::BlackRook, 59); break;
                case P::CastleShort | P::White: h ^= zPieceSquare(P::WhiteRook, 7) ^ zPieceSquare(P::WhiteRook, 5); break;
                case P::CastleLong | P::White:  h ^= zPieceSquare(P::WhiteRook, 0) ^ zPieceSquare(P::WhiteRook, 3); break;
            }
        }
        else if (type == P::Pawn) ep = white ? (bbTo >> 8) & (bbFrom << 8) : (bbTo << 8) & (bbFrom >> 8);   // double push
        for (u64 bits = (castle ^ castleFlags) | (ep ^ enPassant); bits; bits = ClearLSB(bits)) h ^= ZobristFlags[LSB(bits)];
        castleFlags = castle; enPassant = ep;
        return h;
    }

    //plays 'move' (generated for 'from') into *this. Returns false if the move leaves the own king in check.
    inline bool play(const Board& from, const Move& move) { return playSearch(from, move, true, false); }

    //the search version: 'test' = false skips the legality test for moves that are known to be legal (see
    //legalityTestMask); with 'prefetch' the hash is computed first and its TT bucket is requested from memory right
    //away, so the load overlaps with the legality test and the eval update
    inline bool playSearch(const Board& from, const Move& move, bool test, bool prefetch, u64 known = 0)
    {
        playMove(from, move);
        //'known': the hash was already computed to prefetch its table bucket (Searcher::prefetchAhead)
        if (known) ZobristHash = known;
        else if (prefetch) { updateHash(from, move); ttPrefetch(ZobristHash); }
        if (test && isChecked(from.SideToMove)) return false;
        CHESSICAL_SELFCHECK(if (!test) Check::legal(*this);)
        Eval = from.Eval; Eval.update(move);
        if (!prefetch && !known) updateHash(from, move);
        CHESSICAL_SELFCHECK(Check::hashKey(*this);)
        return true;
    }

    //quiescence search version: no hash
    inline bool playQuiet(const Board& from, const Move& move, bool test)
    {
        playMove(from, move);
        if (test && isChecked(from.SideToMove)) return false;
        CHESSICAL_SELFCHECK(if (!test) Check::legal(*this);)
        Eval = from.Eval; Eval.update(move);
        return true;
    }
    inline bool playWithoutHash(const Board& from, const Move& move) { return playQuiet(from, move, true); }
};

// ------------------------------------------------------------------------------------------------
//  Move generator (staged: pv move, captures, killers, quiets)
// ------------------------------------------------------------------------------------------------
struct MoveGen
{
    Move* moves;
    int next;

    inline void add(const Move& m) { moves[next++] = m; }
    inline void add(int flags, int from, int to) { moves[next++] = Move(flags, from, to, P::None); }
    inline void addAll(int piece, int sq, u64 targets) { for (; targets; targets = ClearLSB(targets)) add(piece, sq, LSB(targets)); }
    // The captured piece, computed like Board::getPiece but with the color known and the three type bitboards loaded
    // once per node (stores to 'moves' are byte stores: they could alias the board, so it would be reloaded per move)
    struct Victims
    {
        u64 t2, t3, t4; int color;
        Victims(const Board& b, int enemyColor)
            : t2(b.Pawns | b.Bishops | b.Queens), t3(b.Knights | b.Bishops | b.Kings), t4(b.Kings | b.Rooks | b.Queens), color(enemyColor) {}
        inline int at(int sq) const { return color | (int)((t2 >> sq) & 1) << 2 | (int)((t3 >> sq) & 1) << 3 | (int)((t4 >> sq) & 1) << 4; }
    };
    inline void addCapture(int flags, int from, int to, const Victims& v) { moves[next++] = Move(flags, from, to, v.at(to)); }
    inline void addAllCaptures(int piece, int sq, u64 targets, const Victims& v) { for (; targets; targets = ClearLSB(targets)) addCapture(piece, sq, LSB(targets), v); }
    inline void pawnMove(int flags, u64 t, int offset) { int to = LSB(t); add(flags, to + offset, to); }
    inline void pawnPromotions(int flags, u64 t, int offset)
    {
        int to = LSB(t), from = to + offset;
        add(flags | P::QueenPromotion, from, to); add(flags | P::RookPromotion, from, to);
        add(flags | P::BishopPromotion, from, to); add(flags | P::KnightPromotion, from, to);
    }
    inline void pawnCapture(int flags, u64 t, int offset, const Victims& v) { int to = LSB(t); addCapture(flags, to + offset, to, v); }
    inline void pawnCapturePromotions(int flags, u64 t, int offset, const Victims& v)
    {
        int to = LSB(t), from = to + offset, target = v.at(to);
        moves[next++] = Move(flags | P::QueenPromotion, from, to, target);
        moves[next++] = Move(flags | P::RookPromotion, from, to, target);
        moves[next++] = Move(flags | P::BishopPromotion, from, to, target);
        moves[next++] = Move(flags | P::KnightPromotion, from, to, target);
    }

    inline int collect(const Move& pv) { int old = next; if (!pv.isNull()) add(pv); return old; }
    inline int collectAll(const Board& b) { int old = next; collectCaptures(b); collectQuiets(b); return old; }
    //'targets': only captures there (promotions and en passant always); 'kingTargets': the same for the king
    inline int collectCaptures(const Board& b, u64 targets = ~0ULL, u64 kingTargets = ~0ULL) { int old = next; if (b.SideToMove == WHITE) whiteCaptures(b, targets, kingTargets); else blackCaptures(b, targets, kingTargets); return old; }
    //'targets': only quiet moves there, except those of the king
    inline int collectQuiets(const Board& b, u64 targets = ~0ULL) { int old = next; if (b.SideToMove == WHITE) whiteQuiets(b, targets); else blackQuiets(b, targets); return old; }

    // captures of the enemy pieces in 'targets' (promotions and en passant always)
    void blackCaptures(const Board& b, u64 victims, u64 kingVictims)
    {
        const Victims v(b, P::White);
        const u64 occ = b.Black | b.White, all = b.White, enemy = all & victims, ep = b.EnPassant;
        const u64 knights = b.Knights & b.Black, bishops = b.Bishops & b.Black, rooks = b.Rooks & b.Black, queens = b.Queens & b.Black, pawns = b.Pawns & b.Black;
        int sq = LSB(b.Kings & b.Black);
        addAllCaptures(P::BlackKing, sq, KingTargets[sq] & all & kingVictims, v);
        for (u64 x = knights; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackKnight, sq, KnightTargets[sq] & enemy, v); }
        for (u64 x = bishops; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackBishop, sq, GetBishopTargets(occ, sq) & enemy, v); }
        for (u64 x = rooks; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackRook, sq, GetRookTargets(occ, sq) & enemy, v); }
        for (u64 x = queens; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackQueen, sq, GetQueenTargets(occ, sq) & enemy, v); }

        u64 t;
        u64 capL = ((pawns & 0xFEFEFEFEFEFEFEFEULL) >> 9) & all;
        for (t = capL & victims & 0xFFFFFFFFFFFFFF00ULL; t; t = ClearLSB(t)) pawnCapture(P::BlackPawn, t, +9, v);
        for (t = capL & 0x00000000000000FFULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::BlackPawn, t, +9, v);
        u64 capR = ((pawns & 0x7F7F7F7F7F7F7F7FULL) >> 7) & all;
        for (t = capR & victims & 0xFFFFFFFFFFFFFF00ULL; t; t = ClearLSB(t)) pawnCapture(P::BlackPawn, t, +7, v);
        for (t = capR & 0x00000000000000FFULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::BlackPawn, t, +7, v);
        capL = ((pawns & 0x00000000FE000000ULL) >> 9) & ep;
        if (capL) pawnMove(P::BlackPawn | P::EnPassant, capL, +9);
        capR = ((pawns & 0x000000007F000000ULL) >> 7) & ep;
        if (capR) pawnMove(P::BlackPawn | P::EnPassant, capR, +7);
    }

    void blackQuiets(const Board& b, u64 targets)
    {
        const u64 occ = b.Black | b.White, empty = ~occ & targets;
        int sq = LSB(b.Kings & b.Black);
        addAll(P::BlackKing, sq, KingTargets[sq] & ~occ);
        for (u64 x = b.Knights & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackKnight, sq, KnightTargets[sq] & empty); }
        for (u64 x = b.Bishops & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackBishop, sq, GetBishopTargets(occ, sq) & empty); }
        for (u64 x = b.Rooks & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackRook, sq, GetRookTargets(occ, sq) & empty); }
        for (u64 x = b.Queens & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackQueen, sq, GetQueenTargets(occ, sq) & empty); }

        u64 t, pawns = b.Pawns & b.Black;
        u64 one = (pawns >> 8) & ~occ;
        for (t = one & targets & 0xFFFFFFFFFFFFFF00ULL; t; t = ClearLSB(t)) pawnMove(P::BlackPawn, t, +8);
        for (t = one & targets & 0x00000000000000FFULL; t; t = ClearLSB(t)) pawnPromotions(P::BlackPawn, t, +8);
        u64 two = (one >> 8) & ~occ;
        for (t = two & targets & 0x000000FF00000000ULL; t; t = ClearLSB(t)) pawnMove(P::BlackPawn, t, +16);

        if (b.canBlackCastleLong() && !b.isAttackedByWhite(60) && !b.isAttackedByWhite(59)) add(BlackCastlingLong);
        if (b.canBlackCastleShort() && !b.isAttackedByWhite(60) && !b.isAttackedByWhite(61)) add(BlackCastlingShort);
    }

    void whiteCaptures(const Board& b, u64 victims, u64 kingVictims)
    {
        const Victims v(b, P::Black);
        const u64 occ = b.Black | b.White, all = b.Black, enemy = all & victims, ep = b.EnPassant;
        const u64 knights = b.Knights & b.White, bishops = b.Bishops & b.White, rooks = b.Rooks & b.White, queens = b.Queens & b.White, pawns = b.Pawns & b.White;
        int sq = LSB(b.Kings & b.White);
        addAllCaptures(P::WhiteKing, sq, KingTargets[sq] & all & kingVictims, v);
        for (u64 x = knights; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteKnight, sq, KnightTargets[sq] & enemy, v); }
        for (u64 x = bishops; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteBishop, sq, GetBishopTargets(occ, sq) & enemy, v); }
        for (u64 x = rooks; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteRook, sq, GetRookTargets(occ, sq) & enemy, v); }
        for (u64 x = queens; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteQueen, sq, GetQueenTargets(occ, sq) & enemy, v); }

        u64 t;
        u64 capL = ((pawns & 0xFEFEFEFEFEFEFEFEULL) << 7) & all;
        for (t = capL & victims & 0x00FFFFFFFFFFFFFFULL; t; t = ClearLSB(t)) pawnCapture(P::WhitePawn, t, -7, v);
        for (t = capL & 0xFF00000000000000ULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::WhitePawn, t, -7, v);
        u64 capR = ((pawns & 0x7F7F7F7F7F7F7F7FULL) << 9) & all;
        for (t = capR & victims & 0x00FFFFFFFFFFFFFFULL; t; t = ClearLSB(t)) pawnCapture(P::WhitePawn, t, -9, v);
        for (t = capR & 0xFF00000000000000ULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::WhitePawn, t, -9, v);
        capL = ((pawns & 0x000000FE00000000ULL) << 7) & ep;
        if (capL) pawnMove(P::WhitePawn | P::EnPassant, capL, -7);
        capR = ((pawns & 0x0000007F00000000ULL) << 9) & ep;
        if (capR) pawnMove(P::WhitePawn | P::EnPassant, capR, -9);
    }

    void whiteQuiets(const Board& b, u64 targets)
    {
        const u64 occ = b.Black | b.White, empty = ~occ & targets;
        int sq = LSB(b.Kings & b.White);
        addAll(P::WhiteKing, sq, KingTargets[sq] & ~occ);
        for (u64 x = b.Knights & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteKnight, sq, KnightTargets[sq] & empty); }
        for (u64 x = b.Bishops & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteBishop, sq, GetBishopTargets(occ, sq) & empty); }
        for (u64 x = b.Rooks & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteRook, sq, GetRookTargets(occ, sq) & empty); }
        for (u64 x = b.Queens & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteQueen, sq, GetQueenTargets(occ, sq) & empty); }

        u64 t, pawns = b.Pawns & b.White;
        u64 one = (pawns << 8) & ~occ;
        for (t = one & targets & 0x00FFFFFFFFFFFFFFULL; t; t = ClearLSB(t)) pawnMove(P::WhitePawn, t, -8);
        for (t = one & targets & 0xFF00000000000000ULL; t; t = ClearLSB(t)) pawnPromotions(P::WhitePawn, t, -8);
        u64 two = (one << 8) & ~occ;
        for (t = two & targets & 0x00000000FF000000ULL; t; t = ClearLSB(t)) pawnMove(P::WhitePawn, t, -16);

        if (b.canWhiteCastleLong() && !b.isAttackedByBlack(4) && !b.isAttackedByBlack(3)) add(WhiteCastlingLong);
        if (b.canWhiteCastleShort() && !b.isAttackedByBlack(4) && !b.isAttackedByBlack(5)) add(WhiteCastlingShort);
    }

    static bool isPlayableQuiet(const Board& b, const Move& m)
    {
        u64 occ = b.Black | b.White, bbTo = 1ULL << m.to, bbFrom = 1ULL << m.from;
        int sq;
        if (b.SideToMove == WHITE)
        {
            switch (m.flags)
            {
                case P::WhiteKing:   sq = LSB(b.Kings & b.White & bbFrom);   return sq < 64 && (KingTargets[sq] & ~occ & bbTo);
                case P::WhiteKnight: sq = LSB(b.Knights & b.White & bbFrom); return sq < 64 && (KnightTargets[sq] & ~occ & bbTo);
                case P::WhiteBishop: sq = LSB(b.Bishops & b.White & bbFrom); return sq < 64 && (GetBishopTargets(occ, sq) & ~occ & bbTo);
                case P::WhiteRook:   sq = LSB(b.Rooks & b.White & bbFrom);   return sq < 64 && (GetRookTargets(occ, sq) & ~occ & bbTo);
                case P::WhiteQueen:  sq = LSB(b.Queens & b.White & bbFrom);  return sq < 64 && (GetQueenTargets(occ, sq) & ~occ & bbTo);
                case P::White | P::CastleShort: return b.canWhiteCastleShort() && !b.isAttackedByBlack(4) && !b.isAttackedByBlack(5);
                case P::White | P::CastleLong:  return b.canWhiteCastleLong() && !b.isAttackedByBlack(4) && !b.isAttackedByBlack(3);
                case P::WhitePawn:
                case P::WhitePawn | P::KnightPromotion: case P::WhitePawn | P::BishopPromotion:
                case P::WhitePawn | P::RookPromotion:   case P::WhitePawn | P::QueenPromotion:
                {
                    u64 one = ((b.Pawns & b.White & bbFrom) << 8) & ~occ;
                    return (bbTo & (one | ((one << 8) & ~occ))) != 0;
                }
                default: return false;
            }
        }
        else
        {
            switch (m.flags)
            {
                case P::BlackKing:   sq = LSB(b.Kings & b.Black & bbFrom);   return sq < 64 && (KingTargets[sq] & ~occ & bbTo);
                case P::BlackKnight: sq = LSB(b.Knights & b.Black & bbFrom); return sq < 64 && (KnightTargets[sq] & ~occ & bbTo);
                case P::BlackBishop: sq = LSB(b.Bishops & b.Black & bbFrom); return sq < 64 && (GetBishopTargets(occ, sq) & ~occ & bbTo);
                case P::BlackRook:   sq = LSB(b.Rooks & b.Black & bbFrom);   return sq < 64 && (GetRookTargets(occ, sq) & ~occ & bbTo);
                case P::BlackQueen:  sq = LSB(b.Queens & b.Black & bbFrom);  return sq < 64 && (GetQueenTargets(occ, sq) & ~occ & bbTo);
                case P::Black | P::CastleShort: return b.canBlackCastleShort() && !b.isAttackedByWhite(60) && !b.isAttackedByWhite(61);
                case P::Black | P::CastleLong:  return b.canBlackCastleLong() && !b.isAttackedByWhite(60) && !b.isAttackedByWhite(59);
                case P::BlackPawn:
                case P::BlackPawn | P::KnightPromotion: case P::BlackPawn | P::BishopPromotion:
                case P::BlackPawn | P::RookPromotion:   case P::BlackPawn | P::QueenPromotion:
                {
                    u64 one = ((b.Pawns & b.Black & bbFrom) >> 8) & ~occ;
                    return (bbTo & (one | ((one >> 8) & ~occ))) != 0;
                }
                default: return false;
            }
        }
    }

    //Is 'm', a move of some position, also one of this position (it may leave the own king in check)? Moves from the
    //hash table are tested before they are played: two positions can have the same 64-bit key - about once in 10^12
    //lookups, hours of searching with many threads - and a move that doesn't belong here would wreck the board. The
    //way each piece moves needs no test, only what stands on the squares.
    static inline bool fits(const Board& b, const Move& m)
    {
        const bool white = b.SideToMove == WHITE;
        if ((m.flags & P::ColorMask) != (white ? P::White : P::Black)) return false;
        if (m.flags >= P::CastleShort) return isPlayableQuiet(b, m);
        const u64 own = white ? b.White : b.Black;
        if (!(((own & b.BB[((m.flags & P::TypeMask) >> 2) + 1]) >> m.from) & 1)) return false;
        if (m.isEnPassant()) return b.EnPassant == 1ULL << m.to;
        return b.getPiece(m.to) == m.target && !(Between[m.from][m.to] & (b.White | b.Black));
    }

    inline int collectPlayableKillers(const Board& b, const Move* killers, int count)
    {
        int old = next;
        for (int j = 0; j < count; j++)
            if (isPlayableQuiet(b, killers[j])) moves[next++] = killers[j];
        return old;
    }
};

// ------------------------------------------------------------------------------------------------
//  FEN / notation
// ------------------------------------------------------------------------------------------------
static const char* STARTING_POS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static int pieceFromChar(char c)
{
    switch (c)
    {
        case 'P': return P::WhitePawn; case 'N': return P::WhiteKnight; case 'B': return P::WhiteBishop;
        case 'R': return P::WhiteRook; case 'Q': return P::WhiteQueen;  case 'K': return P::WhiteKing;
        case 'p': return P::BlackPawn; case 'n': return P::BlackKnight; case 'b': return P::BlackBishop;
        case 'r': return P::BlackRook; case 'q': return P::BlackQueen;  case 'k': return P::BlackKing;
    }
    return P::None;
}

static bool boardFromFen(const std::string& fen, Board& out)
{
    std::istringstream ss(fen);
    std::string placement, side, castling, ep;
    if (!(ss >> placement >> side >> castling)) return false;
    if (!(ss >> ep)) ep = "-";
    Board b;
    int rank = 7, file = 0;
    for (char c : placement)
    {
        if (c == '/') { rank--; file = 0; }
        else if (c >= '1' && c <= '8') file += c - '0';
        else
        {
            int p = pieceFromChar(c);
            if (p == P::None || rank < 0 || file > 7) return false;
            b.setBit(rank * 8 + file, p);
            file++;
        }
    }
    if (std::popcount(b.Kings & b.White) != 1 || std::popcount(b.Kings & b.Black) != 1) return false;
    b.SideToMove = (side == "w" || side == "W") ? WHITE : BLACK;
    for (char c : castling)
    {
        if (c == 'K') b.CastleFlags |= WhiteKingsideRookBit;
        if (c == 'Q') b.CastleFlags |= WhiteQueensideRookBit;
        if (c == 'k') b.CastleFlags |= BlackKingsideRookBit;
        if (c == 'q') b.CastleFlags |= BlackQueensideRookBit;
    }
    b.EnPassant = 0;
    if (ep.size() >= 2 && ep[0] >= 'a' && ep[0] <= 'h' && ep[1] >= '1' && ep[1] <= '8')
        b.EnPassant = 1ULL << ((ep[1] - '1') * 8 + (ep[0] - 'a'));
    b.updateEval();
    b.updateHash();
    out = b;
    return true;
}

//finds the legal move that matches a UCI move string like "e2e4" or "e7e8q"
static Move parseUciMove(const Board& board, std::string s)
{
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    Move buffer[256];
    MoveGen gen{ buffer, 0 };
    gen.collectAll(board);
    Board next;
    for (int i = 0; i < gen.next; i++)
        if (moveName(buffer[i]) == s && next.play(board, buffer[i]))
            return buffer[i];
    return Move();
}

//************************************************************************************************
//  Transposition table: shared by all threads, lock-free ([hash ^ data][data] pairs), native memory.
//  A bucket is one 64-byte cache line with 4 entries.
//    data bits: 0..24 move | 25..40 score | 41..47 depth | 48..49 type | 50..63 generation
//
//  EXACT: a stored bound is only used for a cutoff when it was computed for exactly the remaining depth that is
//  searched (never a deeper one: that would make the result differ from a minimax search of the nominal depth)
//  and under the current game history (the generation changes whenever the game history changes, because the
//  draw-by-repetition rule makes the value of a position depend on it). Entries of other depths / older
//  generations still provide their best move for move ordering.
//************************************************************************************************
namespace TT
{
    enum ScoreType { GreaterOrEqual = 0, LessOrEqual = 1, Exact = 2 };
    constexpr int DEFAULT_SIZE_MB = 1024;    // (measured with 16 threads: 5% faster than 256 MB in searches of 2 seconds)

    // the default: 1/16 of the installed memory, at most 1 GB - a PC with 4 GB shouldn't give a quarter of it away
    static int defaultMB()
    {
        u64 bytes = 0;
#ifdef _WIN32
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof m;
        if (GlobalMemoryStatusEx(&m)) bytes = m.ullTotalPhys;
#elif defined(__linux__)
        bytes = (u64)sysconf(_SC_PHYS_PAGES) * (u64)sysconf(_SC_PAGE_SIZE);
#endif
        if (bytes == 0) return DEFAULT_SIZE_MB;
        return (int)std::clamp<u64>(((bytes >> 24) + 32) / 64 * 64, 64, DEFAULT_SIZE_MB);    // rounded to 64 MB
    }
    constexpr size_t MAX_SIZE_MB = 1u << 20; // 1 TB, the real limit is your RAM
    constexpr int WAYS = 4;
    constexpr int SCORE_SHIFT = 25, DEPTH_SHIFT = 41, TYPE_SHIFT = 48, GEN_SHIFT = 50;
    constexpr u64 GEN_MAX = 0x3FFF;
    constexpr int MAX_DEPTH = 127;

    struct Entry { std::atomic<u64> key; std::atomic<u64> data; };
    struct alignas(64) Bucket { Entry e[WAYS]; };
    static_assert(sizeof(Bucket) == 64);

    static Bucket* table = nullptr;
    static u64 bucketCount = 0;
    static u64 generation = 0;

    // Large pages (as Stockfish does): the table is touched at random, so with 4 KB pages nearly every probe also
    // misses the TLB. 2 MB pages make the TLB cover the whole table. Falls back to normal pages silently.
    static bool largePages = false;
#ifdef _WIN32
    static void* allocateLarge(size_t bytes)
    {
        // needs the "Lock pages in memory" user right (secpol.msc), otherwise this simply returns nullptr
        size_t page = GetLargePageMinimum();
        if (!page) return nullptr;
        HANDLE token;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) return nullptr;
        void* mem = nullptr;
        LUID luid;
        if (LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &luid))
        {
            TOKEN_PRIVILEGES tp{}, prev{};
            DWORD prevLen = 0;
            tp.PrivilegeCount = 1;
            tp.Privileges[0].Luid = luid;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            if (AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), &prev, &prevLen) && GetLastError() == ERROR_SUCCESS)
            {
                size_t size = (bytes + page - 1) & ~(page - 1);
                mem = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
                AdjustTokenPrivileges(token, FALSE, &prev, 0, nullptr, nullptr);
            }
        }
        CloseHandle(token);
        return mem;
    }
    static void* allocate(size_t bytes)
    {
        void* mem = allocateLarge(bytes);
        largePages = mem != nullptr;
        if (!mem) mem = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);   // 4 KB aligned
        return mem;
    }
    static void release(void* p) { VirtualFree(p, 0, MEM_RELEASE); }
#else
    static void* allocate(size_t bytes)
    {
        constexpr size_t HUGE_PAGE = 2u << 20;
        size_t size = (bytes + HUGE_PAGE - 1) & ~(HUGE_PAGE - 1);
        void* mem = std::aligned_alloc(HUGE_PAGE, size);
        largePages = false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (mem) largePages = madvise(mem, size, MADV_HUGEPAGE) == 0;   // transparent huge pages
#endif
        return mem;
    }
    static void release(void* p) { std::free(p); }
#endif

    inline Bucket* bucket(u64 hash) { return table + (u64)(((unsigned __int128)hash * bucketCount) >> 64); }   // uniform, no division
    //(measured: a write-intent prefetch, PREFETCHW, is no faster with 1 thread and slower with 16)
    inline void prefetch(u64 hash) { __builtin_prefetch(bucket(hash)); }

    //The table is allocated when it is first needed (isready, go, ucinewgame ...), not at start-up: a GUI sets the
    //Hash option right after starting the engine, and a tournament may start a dozen engines at once - each of them
    //allocating and clearing the default 1 GB first would cost seconds and could run out of memory.
    static size_t wantedMB = 0;      // 0: defaultMB()
    static int clearThreads = 1;     // threads that clear the table: the engine's search threads, not every core

    static void clear()
    {
        generation = 0;
        if (!table) return;
        size_t bytes = (size_t)bucketCount * sizeof(Bucket);
        unsigned threads = (unsigned)std::max(1, clearThreads);
        if (bytes < (64u << 20) || threads == 1) { std::memset((void*)table, 0, bytes); return; }
        std::vector<std::thread> pool;
        size_t chunk = ((bytes / threads) + 63) & ~size_t(63);
        for (unsigned t = 0; t < threads; t++)
        {
            size_t begin = (size_t)t * chunk;
            if (begin >= bytes) break;
            size_t len = std::min(chunk, bytes - begin);
            pool.emplace_back([=] { std::memset((char*)table + begin, 0, len); });
        }
        for (auto& th : pool) th.join();
    }

    static bool resize(size_t mb)
    {
        mb = std::clamp<size_t>(mb, 1, MAX_SIZE_MB);
        u64 buckets = ((u64)mb << 20) / sizeof(Bucket);
        if (buckets == 0) buckets = 1;
        if (table) { release(table); table = nullptr; bucketCount = 0; }   // free the old table first: room for the new one
        void* mem = allocate((size_t)buckets * sizeof(Bucket));
        if (!mem) return false;
        table = (Bucket*)mem;
        bucketCount = buckets;
        wantedMB = mb;
        //VirtualAlloc hands out zeroed memory. Large pages are there at once, but normal ones only when they are first
        //touched - 0.2 us each, on the clock of the first search. So those are touched now, by all threads.
#ifdef _WIN32
        if (largePages) generation = 0; else clear();
#else
        clear();
#endif
        return true;
    }

    //allocates the table if there is none yet (low on memory: something smaller). true = it was allocated just now
    static bool ensure()
    {
        if (table) return false;
        if (wantedMB == 0) wantedMB = (size_t)defaultMB();
        if (!resize(wantedMB)) for (size_t mb : { 256, 64, 16, 1 }) if (mb < wantedMB && resize(mb)) break;
        return true;
    }
    static size_t sizeMB() { return (size_t)((bucketCount * sizeof(Bucket)) >> 20); }

    // a new game history: the results of earlier searches may depend on the old one, so they no longer cut
    inline void newGeneration() { if (++generation > GEN_MAX) clear(); }

    //A new game (or "Clear Hash") forgets everything the table holds, and that at once: clearing 1 GB took 56 ms.
    //Every position of the game gets this key mixed into its hash (Engine::setupPosition), so none of them ever
    //matches an entry of an earlier game, and entries of an older generation are the first to be replaced.
    static u64 gameKey = 0;
    static void newGame()
    {
        static u64 seed = 0x3C6EF372FE94F82BULL;
        gameKey = splitmix64(seed);
        newGeneration();
    }

    inline u64 pack(const Move& m, int score, int depth, int type)
    {
        return (u64)m.pack25() | ((u64)(uint16_t)(int16_t)score << SCORE_SHIFT) | ((u64)depth << DEPTH_SHIFT) |
               ((u64)type << TYPE_SHIFT) | (generation << GEN_SHIFT);
    }
    inline Move dMove(u64 d) { return Move::unpack25((u32)(d & 0x1FFFFFF)); }
    inline int dScore(u64 d) { return (int16_t)(uint16_t)(d >> SCORE_SHIFT); }
    inline int dDepth(u64 d) { return (int)((d >> DEPTH_SHIFT) & 0x7F); }
    inline int dType(u64 d) { return (int)((d >> TYPE_SHIFT) & 3); }
    inline u64 dGen(u64 d) { return d >> GEN_SHIFT; }

    inline int adjustMateDistance(int score, int ply)
    {
        //store mate scores relative to the position instead of the root
        if (Ev::isCheckmate(score)) return (int16_t)(score + (score > 0 ? 1 : -1) * ply);
        return (int16_t)score;
    }

    static inline bool find(u64 hash, u64& data)
    {
        Bucket* b = bucket(hash);
        for (int i = 0; i < WAYS; i++)
        {
            u64 d = b->e[i].data.load(std::memory_order_relaxed);
            if ((b->e[i].key.load(std::memory_order_relaxed) ^ d) == hash) { data = d; return true; }
        }
        return false;
    }

    static void store(u64 hash, int depth, int ply, int alpha, int beta, int score, Move bestMove)
    {
        Bucket* b = bucket(hash);
        Entry* e = nullptr;
        u64 old = 0;
        bool same = false;
        int worst = INT_MAX;
        for (int i = 0; i < WAYS; i++)
        {
            u64 d = b->e[i].data.load(std::memory_order_relaxed);
            if ((b->e[i].key.load(std::memory_order_relaxed) ^ d) == hash) { e = &b->e[i]; old = d; same = true; break; }
            int value = dDepth(d) + (dGen(d) == generation ? 256 : 0);   // older searches first, then the shallowest
            if (value < worst) { worst = value; e = &b->e[i]; }
        }
        //don't overwrite a bestmove with 'default' unless it's a new position
        if (same && bestMove.isNull()) bestMove = dMove(old);

        int type, stored;
        if (score >= beta)       { type = GreaterOrEqual; stored = adjustMateDistance(beta, ply); }
        else if (score <= alpha) { type = LessOrEqual;    stored = adjustMateDistance(alpha, ply); }
        else                     { type = Exact;          stored = adjustMateDistance(score, ply); }
        u64 data = pack(bestMove, stored, std::clamp(depth, 0, MAX_DEPTH), type);
        e->data.store(data, std::memory_order_relaxed);
        e->key.store(hash ^ data, std::memory_order_relaxed);
    }

    //parallel search: a PV node found a move of exactly this score in the middle of its search, so its value is at
    //least that. Stored as a lower bound for the other threads at the same node (Searcher::adoptLower). Never
    //replaces a result that says more about the same search.
    static void storeLower(u64 hash, int depth, int ply, int score, Move bestMove)
    {
        u64 data;
        if (find(hash, data) && dDepth(data) == depth && dGen(data) == generation)
        {
            const int type = dType(data), v = adjustMateDistance(dScore(data), -ply);
            if (type == Exact || (type == GreaterOrEqual && v >= score)) return;
        }
        store(hash, depth, ply, score - 1, score, score, bestMove);   // score >= beta: a lower bound
    }

    // a lower bound for exactly this search (depth, game history): the value is >= score, 'bestMove' reaches it
    inline bool getLower(u64 hash, int depth, int ply, int& score, Move& bestMove)
    {
        u64 data;
        if (!find(hash, data) || dDepth(data) != depth || dGen(data) != generation || dType(data) != GreaterOrEqual) return false;
        score = adjustMateDistance(dScore(data), -ply);
        bestMove = dMove(data);
        return true;
    }

    inline bool getBestMove(const Board& pos, Move& best)
    {
        u64 data;
        best = find(pos.ZobristHash, data) ? dMove(data) : Move();
        return !best.isNull();
    }

    // true if the table proves that the value of the position (searched to 'depth', at 'ply') is <= bound
    inline bool provesAtMost(u64 hash, int depth, int ply, int bound)
    {
        u64 data;
        if (!find(hash, data)) return false;
        if (dDepth(data) != depth || dGen(data) != generation) return false;
        if (dType(data) == GreaterOrEqual) return false;
        return adjustMateDistance(dScore(data), -ply) <= bound;
    }

    inline bool getScore(u64 hash, int depth, int ply, int alpha, int beta, Move& bestMove, int& score)
    {
        u64 data;
        if (!find(hash, data)) { bestMove = Move(); return false; }
        bestMove = dMove(data);
#if OPT_EXACT
        if (dDepth(data) != depth || dGen(data) != generation) return false;
#else
        if (dDepth(data) < depth) return false;
#endif
        score = adjustMateDistance(dScore(data), -ply);
        int type = dType(data);
        if (type == Exact) return true;
        if (type == LessOrEqual && score <= alpha) return true;
        if (type == GreaterOrEqual && score >= beta) return true;
        return false;
    }
}

inline void ttPrefetch(u64 hash) { TT::prefetch(hash); }

// ------------------------------------------------------------------------------------------------
//  Game history: a position of the game reached again inside the search is scored as a draw
// ------------------------------------------------------------------------------------------------
struct HistorySet
{
    u64 filter[64] = {};          // 4096-bit filter: almost every lookup is answered without touching 'keys'
    std::vector<u64> keys;

    void clear() { std::memset(filter, 0, sizeof filter); keys.clear(); }
    void add(u64 h) { filter[h >> 58] |= 1ULL << ((h >> 52) & 63); keys.push_back(h); }
    inline bool contains(u64 h) const
    {
        if (!((filter[h >> 58] >> ((h >> 52) & 63)) & 1)) return false;
        for (u64 k : keys) if (k == h) return true;
        return false;
    }
};

// ------------------------------------------------------------------------------------------------
//  Parallel search (ABDADA style): which subtrees are being searched right now, by any thread.
//  A thread that meets a move whose subtree another thread is already searching postpones it to the end
//  of its move list: by then the other thread has usually stored the result in the hash table. This only
//  changes the ORDER in which a node searches its moves - every move is still searched - so it can never
//  change a score.
// ------------------------------------------------------------------------------------------------
//An entry belongs to the thread that made it until that thread removes it: a subtree near the root is searched for
//seconds while ~1 million short-lived entries per second come and go deeper in the tree. (A plain slot that every
//entry overwrites lost such a mark within ~40 ms, and then several threads searched the same root move at once.)
//8 entries per 64-byte line; a full line simply takes no more entries (that subtree is not deferred then).
namespace Busy
{
    constexpr int WAYS = 8, BUCKETS = 1 << 13;
    struct alignas(64) Bucket { std::atomic<u64> k[WAYS]; };
    static Bucket table[BUCKETS];
    inline u64 key(u64 childHash, int remaining) { return (childHash ^ ((u64)remaining * 0x9E3779B97F4A7C15ULL)) | (1ULL << 63); }
    inline Bucket& bucket(u64 k) { return table[(k >> 32) & (BUCKETS - 1)]; }
    inline bool isBusy(u64 k)
    {
        const Bucket& b = bucket(k);
        for (int i = 0; i < WAYS; i++) if (b.k[i].load(std::memory_order_relaxed) == k) return true;
        return false;
    }
    inline bool enter(u64 k)   // false: no free entry (then don't call leave)
    {
        Bucket& b = bucket(k);
        for (int i = 0; i < WAYS; i++)
        {
            u64 e = 0;
            if (b.k[i].load(std::memory_order_relaxed) == 0 && b.k[i].compare_exchange_strong(e, k, std::memory_order_relaxed)) return true;
        }
        return false;
    }
    inline void leave(u64 k)
    {
        Bucket& b = bucket(k);
        for (int i = 0; i < WAYS; i++) { u64 e = k; if (b.k[i].compare_exchange_strong(e, 0, std::memory_order_relaxed)) return; }
    }
}

// ------------------------------------------------------------------------------------------------
//  Output helper (the search thread and the UCI thread both print)
// ------------------------------------------------------------------------------------------------
static std::mutex g_outMutex;
static bool g_silent = false;
static void uciWrite(const std::string& s)
{
    if (g_silent) return;
    std::lock_guard<std::mutex> lock(g_outMutex);
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

// ------------------------------------------------------------------------------------------------
//  Search (iterative deepening PVS + quiescence), one instance per thread
// ------------------------------------------------------------------------------------------------
struct KillerMoves
{
    static constexpr int width = 2;
    static constexpr int MAX_DEPTH = 100;
    //inside the (cache-line aligned) Searcher instead of a heap vector that was re-allocated every iteration:
    //on Windows the heap places small blocks of different threads next to each other -> false sharing
    Move moves[MAX_DEPTH * width] = {};
    int depth = 0;
    void expand(int d) { depth = std::max(depth, d); }
    void add(int ply, const Move& m)
    {
        int index0 = width * ply, last = index0;
        for (; last < index0 + width - 1; last++) if (moves[last] == m) break;
        for (int i = last; i > index0; i--) moves[i] = moves[i - 1];
        moves[index0] = m;
    }
    const Move* span(int ply) const { return &moves[(size_t)width * ply]; }
};

//alignas(64): every thread writes its own counters on every node; padding the object to whole cache lines
//keeps two threads from ever writing to the same line (no false sharing, whatever the heap does)
class alignas(64) Searcher
{
public:
    static constexpr int MIN_ALPHA = -Ev::CheckmateScore;
    static constexpr int MAX_BETA = Ev::CheckmateScore;
    static constexpr int MAX_PLY = 99;
    static constexpr int MAX_MOVES = (MAX_PLY + 1) * 256;
    static constexpr int QUERY_INTERVAL = 256;
    static constexpr int ASPIRATION_DEPTH = 5, ASPIRATION_WINDOW = 30;

    int depth = 0;
    int score = 0;
    i64 nodes = 0;
    std::atomic<i64> publishedNodes{ 0 };   // nodes as seen by other threads (updated every QUERY_INTERVAL nodes)

    Searcher() = default;   // call reset() before searching
    Searcher(const Board& board, const HistorySet& gameHist, bool parallelSearch, i64 maxNodesLimit = INT64_MAX)
    {
        reset(board, gameHist, parallelSearch, maxNodesLimit);
    }

    //prepares the object for a new search: the same state as a newly constructed one. The engine keeps its
    //searchers between searches - allocating and initializing ~250 KB per thread for every 'go' cost ~50 us each.
    void reset(const Board& board, const HistorySet& gameHist, bool parallelSearch, i64 maxNodesLimit = INT64_MAX)
    {
        positions[0] = board;
        if (!netCache.valid) Board::clearCache(netCache);
        positions[0].refreshNet(netCache);
        maxNodes = maxNodesLimit; gameHistory = &gameHist; parallel = parallelSearch;
        depth = 0; score = 0; nodes = 0; publishedNodes.store(0, std::memory_order_relaxed);
        completed = false;
        killers = KillerMoves();
        std::fill(pvBuffer, pvBuffer + PV_SIZE, Move());
        std::memset(quietHistory, 0, sizeof quietHistory);
        std::fill(&counters[0][0], &counters[0][0] + 32 * 64, Move());
        std::fill(played, played + MAX_PLY + 1, Move());
        killFunc = nullptr; killAborted = false; killQuery = 0;
        fromTT = false; abortPly = NO_ABORT;
    }

    Move bestMove() const { return pvBuffer[0]; }
    bool aborted() { return nodes >= maxNodes || killGet(); }
    bool complete() const { return completed; }   // the last iteration was searched to the end (its score is exact)

    //continue from an iteration that another thread completed
    void adopt(int completedDepth, int whiteScore, const std::vector<Move>& pv)
    {
        std::fill(pvBuffer, pvBuffer + PV_SIZE, Move());
        depth = completedDepth;
        score = whiteScore;
        std::copy(pv.begin(), pv.end(), pvBuffer);
        completed = true;
    }

    //principal variation of the last completed iteration
    std::vector<Move> principalVariation() const
    {
        int end = 0;
        while (end < depth && !pvBuffer[end].isNull()) end++;
        return std::vector<Move>(pvBuffer, pvBuffer + end);
    }

    //searches the next iteration (depth + 1). killFn is polled every QUERY_INTERVAL nodes.
    void searchDeeper(std::function<bool()> killFn = nullptr)
    {
        storePVinTT();
        depth++;
        killers.expand(depth);
        killFunc = std::move(killFn);
        killAborted = killFunc && killFunc();
        killQuery = 0;
        abortPly = killAborted ? -1 : NO_ABORT;

        //aspiration window around the last score. It only decides how the root is searched: a score outside of the
        //window is searched again with a wider one, so the final score is exactly the same as with a full window.
        const int last = positions[0].SideToMove * score;
        int alpha = MIN_ALPHA, beta = MAX_BETA, delta = Tune::Aspiration;
        if (OPT_ASP && delta > 0 && depth >= ASPIRATION_DEPTH && !Ev::isCheckmate(last))
        {
            alpha = std::max(MIN_ALPHA, last - delta);
            beta = std::min(MAX_BETA, last + delta);
        }
        int s;
        while (true)
        {
            Move best = pvBuffer[0];
            MoveGen gen{ moves, 0 };
            s = depth == 1 ? evaluateLeafParent(0, alpha, beta, gen, best) : evaluate(0, depth, alpha, beta, gen, best);
            if (killAborted || nodes >= maxNodes) break;
            if (s <= alpha && alpha > MIN_ALPHA) { alpha = std::max(MIN_ALPHA, alpha - delta); delta *= 2; continue; }
            if (s >= beta && beta < MAX_BETA)    { beta = std::min(MAX_BETA, beta + delta);    delta *= 2; continue; }
            break;
        }
        completed = !(killAborted || nodes >= maxNodes);
        score = positions[0].SideToMove * s;
        publishedNodes.store(nodes, std::memory_order_relaxed);
    }

private:
    //plain arrays inside the object: addressed relative to 'this', no pointer to reload after every store
    static constexpr int PV_SIZE = ((MAX_PLY + 1) * (MAX_PLY + 1) + (MAX_PLY + 1)) / 2;
    Board positions[MAX_PLY + 1];
    Board::NetCache netCache;
    friend struct Board::LeafView;
    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];            // move ordering scores, parallel to 'moves'
    Move pvBuffer[PV_SIZE];
    KillerMoves killers;
    i64 maxNodes = INT64_MAX;
    const HistorySet* gameHistory = nullptr;
    bool parallel = false;            // other threads search the same tree: defer moves they are busy with
    bool completed = false;

    // move ordering only: none of this can change a score
    static constexpr int HISTORY_MAX = 1 << 14;
    static constexpr int COUNTER_BONUS = 1 << 15;
    int quietHistory[2][64 * 64];     // [side][from * 64 + to]: beta cutoffs of quiet moves
    Move counters[32][64] = {};       // [piece][to] of the previous move -> the quiet move that refuted it
    Move played[MAX_PLY + 1] = {};    // the move played at each ply

    std::function<bool()> killFunc;
    bool killAborted = false;
    int killQuery = 0;

    inline bool killGet()
    {
        if (!killAborted && ++killQuery >= QUERY_INTERVAL && killFunc)
        {
            killQuery = 0;
            killAborted = killFunc();
            publishedNodes.store(nodes, std::memory_order_relaxed);
        }
        return killAborted;
    }

    // ---- parallel search: leaving a subtree whose ancestor another thread has finished (Tune::AbortDepth).
    //Another thread at a CUT node finds the refutation while this one still searches a later move of it - deep down,
    //for a million nodes or more. Every QUERY_INTERVAL nodes this thread looks up the ancestors on its path: one that
    //the table now decides - its result for exactly its remaining depth, with the window it was entered with, as if
    //the result had been there when the node was entered - is where the search continues. Everything below it is
    //abandoned (those nodes return without a score and store nothing) and the ancestor returns the stored result.
    static constexpr int NO_ABORT = 1 << 30;
    int abortPly = NO_ABORT;          // the ply to unwind to
    int abortScore = 0;               // ... and its result
    int pathAlpha[MAX_PLY + 1], pathBeta[MAX_PLY + 1];   // the window each node of the current path was entered with
    bool fromTT = false;              // evaluate() returned a result from the table: don't store it again
    //the moves each node of the path deferred, and their Busy keys. Here and not on the stack: a smaller stack frame
    //for every node, and with one thread this memory is never touched
    struct Deferred { Move moves[64]; u64 keys[64]; };
    Deferred deferredAt[MAX_PLY + 1];

    void findFinishedAncestor(int ply)
    {
        for (int p = 1; p < ply; p++)                     // the top one first: it saves the most
        {
            const int r = depth - p;                      // no extensions: remaining depth = depth - ply
            if (r < std::max(2, Tune::AbortDepth)) return;
            Move ignored; int s;
            if (TT::getScore(positions[p].ZobristHash, r, p, pathAlpha[p], pathBeta[p], ignored, s)) { abortPly = p; abortScore = s; return; }
        }
    }

    //every QUERY_INTERVAL nodes. An abandoned iteration unwinds like an abandoned subtree, from the root on (abortPly -1)
    __attribute__((noinline)) void poll(int ply)
    {
        killQuery = 0;
        if (killAborted || !killFunc) return;
        killAborted = killFunc();
        publishedNodes.store(nodes, std::memory_order_relaxed);
        if (killAborted) abortPly = -1;
        else if (parallel && Tune::AbortDepth > 0 && abortPly == NO_ABORT) findFinishedAncestor(ply);
    }

    inline bool forcedCut(int ply)
    {
        if (ply >= MAX_PLY - 1 || nodes >= maxNodes) return true;
        if (++killQuery >= QUERY_INTERVAL) poll(ply);
        return ply > abortPly;
    }

    //called after a child returned: true if this node has to return at once, with 'score' (see findFinishedAncestor)
    inline bool unwinding(int ply, int& score)
    {
        if (abortPly > ply) return false;
        if (abortPly < ply) { score = 0; return true; }   // an ancestor is the node to go back to
        abortPly = NO_ABORT;
        truncatePV(ply);
        fromTT = true;
        score = abortScore;
        return true;
    }

    // ---- parallel search: the threads at a PV node share its best score (Tune::ShareAlpha)
    //a move of this PV node scored exactly 'score' (> the old alpha, < beta): tell the other threads at this node
    //(noinline, like the rest of this rarely used code: it would only make evaluate() bigger)
    __attribute__((noinline)) void publishLower(int ply, int remaining, int score, const Move& bm)
    {
        if (!killAborted && abortPly == NO_ABORT) TT::storeLower(positions[ply].ZobristHash, remaining, ply, score, bm);
    }

    //another thread at this PV node may have found a better move meanwhile (its exact score, so a lower bound of
    //this node). Taking it is exact: that move is still searched by this thread later on (it can't have been searched
    //yet, it would have raised alpha to at least that score already), with this alpha - a null window search that
    //confirms the score, or finds that the move is even better.
    __attribute__((noinline)) void adoptLower(int ply, int remaining, int& alpha, int beta, Move& bm)
    {
        int g; Move m;
        if (!TT::getLower(positions[ply].ZobristHash, remaining, ply, g, m) || g <= alpha || g >= beta || m.isNull() || !MoveGen::fits(positions[ply], m)) return;
        alpha = g;
        bm = m;
        const int index = indexPV(ply);
        pvBuffer[index] = m;
        if (depth - ply > 1) pvBuffer[index + 1] = Move();
    }

    //PVS for a later move of a PV node that shares its best score: when the null window search fails high, first
    //take a better score another thread found meanwhile - only a move better than that needs the (expensive) full
    //window search
    __attribute__((noinline)) int searchShared(int ply, int remaining, int& alpha, int beta, Move& bm, const MoveGen& gen)
    {
        adoptLower(ply, remaining, alpha, beta, bm);
        int s = -evaluateTT(ply + 1, remaining - 1, -alpha - 1, -alpha, gen);
        while (s > alpha && !killAborted && abortPly == NO_ABORT)
        {
            const int a = alpha;
            adoptLower(ply, remaining, alpha, beta, bm);
            if (alpha == a) return -evaluateTT(ply + 1, remaining - 1, -beta, -alpha, gen);
            s = -evaluateTT(ply + 1, remaining - 1, -alpha - 1, -alpha, gen);
        }
        return s;
    }

    //PV buffer layout depends on 'depth': the first PV always lives at [0 .. depth)
    inline int indexPV(int ply) const { return depth * ply - (ply * ply - ply) / 2; }
    inline void extendPV(int ply, const Move& m)
    {
        int index = indexPV(ply);
        pvBuffer[index] = m;
        int stride = depth - ply, from = index + stride - 1;
        for (int i = 1; i < stride; i++) pvBuffer[index + i] = pvBuffer[from + i];
    }
    inline void truncatePV(int ply) { pvBuffer[indexPV(ply)] = Move(); }

    void storePVinTT()
    {
        Board position = positions[0];
        std::vector<Move> pv = principalVariation();
        for (size_t ply = 0; ply < pv.size(); ply++)
        {
            int sideToMoveScore = position.SideToMove * score;
            Move bm; int ignored;
            if (!TT::getScore(position.ZobristHash, depth - (int)ply, (int)ply, MIN_ALPHA, MAX_BETA, bm, ignored))
                TT::store(position.ZobristHash, depth - (int)ply, (int)ply, MIN_ALPHA, MAX_BETA, sideToMoveScore, pv[ply]);
            Board next;
            if (!next.play(position, pv[ply])) break;
            position = next;
        }
    }

    // ---- move ordering
    inline void scoreCaptures(int first, int end) { for (int i = first; i < end; i++) scores[i] = moves[i].mvvLva(); }

    inline void scoreQuiets(int ply, int first, int end)
    {
        const int* h = quietHistory[positions[ply].SideToMove == WHITE ? 0 : 1];
        u32 counter = 0;
        if (ply > 0) { const Move& prev = played[ply - 1]; counter = counters[prev.flags & P::PieceMask][prev.to].pack(); }
        for (int i = first; i < end; i++)
        {
            const Move& m = moves[i];
            scores[i] = h[m.from * 64 + m.to] + (m.pack() == counter ? COUNTER_BONUS : 0);
        }
    }

    // selection sort step: the best remaining move goes to 'first' (on equal scores the later one, as the original)
    inline void pickBest(int first, int end)
    {
        int best = first, bestScore = scores[first];
        for (int i = first + 1; i < end; i++)
            if (scores[i] >= bestScore) { best = i; bestScore = scores[i]; }
        if (best != first) { std::swap(moves[best], moves[first]); std::swap(scores[best], scores[first]); }
    }

    static inline void historyUpdate(int& h, int bonus) { h += bonus - h * std::abs(bonus) / HISTORY_MAX; }

    inline void onQuietCutoff(int ply, int remaining, const Move& m, const Move* tried, int triedCount)
    {
        int* h = quietHistory[positions[ply].SideToMove == WHITE ? 0 : 1];
        const int bonus = std::min(remaining * remaining, Tune::HistoryCap);
        historyUpdate(h[m.from * 64 + m.to], bonus);
        for (int i = 0; i < triedCount; i++) historyUpdate(h[tried[i].from * 64 + tried[i].to], -bonus);
        if (ply > 0) { const Move& prev = played[ply - 1]; counters[prev.flags & P::PieceMask][prev.to] = m; }
    }

    //makes sure that the neurons of this position are there: from the last position that has them, move by move
    inline void needNet(int ply) { if (!positions[ply].NetReady) computeNet(ply); }
    __attribute__((noinline)) void computeNet(int ply)
    {
        int p = ply;
        while (!positions[p - 1].NetReady) p--;
        for (; p <= ply; p++) positions[p].updateNet(positions[p - 1], netCache);
    }
    //the evaluation, seen by the side to move
    inline int evaluationAt(int ply) { needNet(ply); return positions[ply].signedScore(); }

    int evaluateTT(int ply, int remaining, int alpha, int beta, MoveGen gen)
    {
        if (remaining == 0) return evaluateQuiet(ply, alpha, beta, gen);
        if (forcedCut(ply)) return evaluationAt(ply);

        if (beta - alpha > 1) truncatePV(ply);         // (only PV nodes ever extend or read it)
        u64 hash = positions[ply].ZobristHash;
        if (gameHistory->contains(hash)) return 0;     // a position of the game again: draw by repetition
        Move bm; int ttScore;
        if (remaining < Tune::TTMinDepth) return remaining == 1 ? evaluateLeafParent(ply, alpha, beta, gen, bm) : evaluate(ply, remaining, alpha, beta, gen, bm);
        if (TT::getScore(hash, remaining, ply, alpha, beta, bm, ttScore)) return ttScore;
        if (!bm.isNull() && !MoveGen::fits(positions[ply], bm)) bm = Move();      // another position with the same key
        //the stored best move is searched first and its child probes the table at once: start that memory access now
        if (Tune::EarlyPrefetch && remaining >= 2 && !bm.isNull()) TT::prefetch(positions[ply].hashAfter(bm));

        Move cut;
        if (Tune::ETCDepth > 0 && remaining >= Tune::ETCDepth && beta - alpha == 1 && transpositionCutoff(ply, remaining, beta, gen, cut))
        {
            if (!killAborted && nodes < maxNodes) TT::store(hash, remaining, ply, alpha, beta, beta, cut);
            return beta;
        }

        int s = remaining == 1 ? evaluateLeafParent(ply, alpha, beta, gen, bm) : evaluate(ply, remaining, alpha, beta, gen, bm);
        if (fromTT) { fromTT = false; return s; }      // another thread's result, the table has it already (unwinding)

        //an aborted search returns garbage scores while unwinding - never put those in the shared table
        if (!killAborted && nodes < maxNodes && abortPly == NO_ABORT) TT::store(hash, remaining, ply, alpha, beta, s, bm);
        return s;
    }

    //Enhanced transposition cutoff: if the table already proves that one of the children scores <= -beta (another
    //path led to the same position, searched to the same depth), this node fails high without searching anything.
    //Exactly what the search would find once it reached that move - only sooner.
    bool transpositionCutoff(int ply, int remaining, int beta, MoveGen gen, Move& cut)
    {
        const Board& current = positions[ply];
        if (ply + 1 >= MAX_PLY - 1 || current.isChecked(current.SideToMove)) return false;
        const u64 testMask = current.legalityTestMask();
        const int first = gen.collectAll(current);     // 'gen' is a copy: these moves are scratch space
        const int n = std::min(gen.next - first, 256);
        u64 hashes[256];
        for (int i = 0; i < n; i++) { hashes[i] = current.hashAfter(moves[first + i]); TT::prefetch(hashes[i]); }
        for (int i = 0; i < n; i++)
        {
            const Move& m = moves[first + i];
            if (Board::needsTest(m, testMask) || gameHistory->contains(hashes[i])) continue;   // keep it simple: always legal, no draw
            if (TT::provesAtMost(hashes[i], remaining - 1, ply + 1, -beta)) { cut = m; return true; }
        }
        return false;
    }

    static bool historyOn() { return OPT_HISTORY && (Tune::SortQuiets1 > 0 || Tune::SortQuiets2 > 0); }   // else nobody reads it

    enum Stage { TTMove, Captures, Killers, Quiets, BadCaptures };
    // bm / k0 / k1: packed moves that were already offered earlier in this node (0 = none) -> never search them twice
    // sorted: how many more quiet moves are picked by their history score (the rest follow in generation order)
    // picked: how many moves from 'next' on were already selected (by prefetchAhead)
    // ahead / ready: the last moves prefetchAhead computed the hash after, with that hash (packed moves, 0 = none). By
    // move and not by index: the moves of a node change places (losing captures are moved to the front, for example)
    // end: end of the current stage's moves; preKillers / preQuiets: where the killer and quiet stages start if they
    // were generated ahead of time (-1 = not yet, see prefetchAhead)
    // childHash: the children need their hash key (quiescence nodes never use it)
    struct PlayState { Stage stage; int next; int end; int played; u32 bm; u32 k0; u32 k1; int remaining; int sorted; int picked;
                       int preKillers; int preQuiets; bool childHash;
                       u32 ahead = 0, ready = 0; u64 aheadHash = 0, readyHash = 0;
                       int capFirst = 0, bad = 0;           // losing captures, moved to [capFirst, capFirst + bad): searched last
                       u64 evade = ~0ULL; };   // in check: where a piece other than the king has to go (Board::evasionTargets)
    //Static exchange evaluation: the material balance if both sides keep capturing on m.to with their least valuable
    //piece. Only for the order of moves. A capture of a piece worth at least the capturing one never loses: 0.
    static int see(const Board& b, const Move& m)
    {
        static const int V[8] = { 0, 100, 320, 330, 500, 900, 20000, 0 };   // by piece type >> 2: pawn 1 .. king 6
        const int attacker = V[(m.flags & P::TypeMask) >> 2], victim = V[(m.target & P::TypeMask) >> 2];
        if (m.flags >= 32 || attacker <= victim) return 0;     // en passant, promotions: never last
        const int to = m.to;
        const u64 toBit = 1ULL << to, diag = b.Bishops | b.Queens, orth = b.Rooks | b.Queens;
        const u64 whitePawns = (((toBit & 0xFEFEFEFEFEFEFEFEULL) >> 9) | ((toBit & 0x7F7F7F7F7F7F7F7FULL) >> 7)) & b.White;
        const u64 blackPawns = (((toBit & 0xFEFEFEFEFEFEFEFEULL) << 7) | ((toBit & 0x7F7F7F7F7F7F7F7FULL) << 9)) & b.Black;
        const u64 fixed = ((whitePawns | blackPawns) & b.Pawns) | (KnightTargets[to] & b.Knights) | (KingTargets[to] & b.Kings);
        u64 occ = (b.White | b.Black) ^ (1ULL << m.from);
        int gain[32], d = 0, onSquare = attacker;
        gain[0] = victim;
        bool white = b.SideToMove != WHITE;
        while (d < 31)
        {
            const u64 attackers = (fixed | (GetBishopTargets(occ, to) & diag) | (GetRookTargets(occ, to) & orth)) & occ & ~toBit;   // (some builds include the square itself)
            const u64 mine = attackers & (white ? b.White : b.Black);
            if (!mine) break;
            int type = 1;
            u64 x = mine & b.Pawns;
            for (; !x; x = mine & b.BB[++type + 1]) {}
            if (type == 6 && (attackers & (white ? b.Black : b.White))) break;       // the king can't capture a defended piece
            d++;
            gain[d] = onSquare - gain[d - 1];
            if (std::max(-gain[d - 1], gain[d]) < 0) break;                          // neither side gains by going on
            onSquare = V[type];
            occ ^= x & (0 - x);
            white = !white;
        }
        while (d > 0) { gain[d - 1] = -std::max(-gain[d - 1], gain[d]); d--; }
        return gain[0];
    }

    static int quietSorting(int remaining)
 { return OPT_HISTORY ? (remaining >= 2 ? (remaining >= Tune::SortMinDepth ? Tune::SortQuiets2 : 0) : Tune::SortQuiets1) : 0; }

    //alpha-beta bookkeeping of an interior node after a move returned score s; true = beta cutoff.
    struct NodeUpdate
    {
        Searcher& self;
        int& alpha;
        Move& bm;
        Move* tried;
        int& triedCount;
        const int beta, ply, remaining;
        const bool pvNode, history;

        inline bool operator()(const Move& m, int s)
        {
            if (s > alpha)
            {
                bm = m;
                if (pvNode) self.extendPV(ply, bm);
                if (m.isQuiet()) self.killers.add(ply, bm);
                alpha = s;
                if (s >= beta)
                {
                    if (history && m.isQuiet()) self.onQuietCutoff(ply, remaining, m, tried, triedCount);
                    return true;
                }
            }
            if (history && m.isQuiet() && triedCount < 64) tried[triedCount++] = m;
            return false;
        }
    };

    // plays the next move of the node into positions[ply + 1]; false: no moves left
    inline bool play(int ply, PlayState& st, MoveGen& gen, u64 testMask, bool prefetch)
    {
        const Board& current = positions[ply];
        Board& nxt = positions[ply + 1];
        while (true)
        {
            if (st.next == st.end)
            {
                switch (st.stage)
                {
                    case TTMove:
                        st.next = st.capFirst = gen.collectCaptures(current, st.evade); st.end = gen.next;
                        scoreCaptures(st.next, st.end);
                        st.stage = Captures; continue;
                    case Captures:
                        if (st.preKillers >= 0) { st.next = st.preKillers; st.end = st.preQuiets; }
                        else { st.next = gen.collectPlayableKillers(current, killers.span(ply), KillerMoves::width); st.end = gen.next; }
                        st.k0 = st.end - st.next > 0 ? moves[st.next].pack() : 0;
                        st.k1 = st.end - st.next > 1 ? moves[st.next + 1].pack() : 0;
                        st.stage = Killers; continue;
                    case Killers:
                        st.sorted = quietSorting(st.remaining);
                        if (st.preQuiets >= 0) { st.next = st.preQuiets; st.end = gen.next; }   // (only generated ahead when unsorted)
                        else
                        {
                            st.next = gen.collectQuiets(current, st.evade); st.end = gen.next;
                            if (st.sorted > 0) scoreQuiets(ply, st.next, st.end);
                        }
                        st.stage = Quiets; continue;
                    case Quiets:
                        if (st.bad > 0) { st.next = st.capFirst; st.end = st.capFirst + st.bad; st.stage = BadCaptures; st.picked = 0; continue; }
                        return false;
                    case BadCaptures: return false;
                }
            }
            if (st.stage == Captures) { if (!st.picked) pickBest(st.next, st.end); }
            else if (st.stage == Quiets && st.sorted > 0) { if (!st.picked) pickBest(st.next, st.end); st.sorted--; }
            if (st.picked) st.picked--;
            const Move m = moves[st.next++];
            const u32 pk = m.pack();
            //the TT move was already searched first; the killers were already searched in the Killers stage
            if (st.stage != TTMove && (pk == st.bm || (st.stage == Quiets && (pk == st.k0 || pk == st.k1)))) continue;
            if (st.stage == Captures && Tune::SeeDepth > 0 && st.remaining >= Tune::SeeDepth && see(current, m) < 0) { moves[st.capFirst + st.bad++] = m; continue; }
            const bool test = Board::needsTest(m, testMask);
            const u64 known = pk == st.ready ? st.readyHash : pk == st.ahead ? st.aheadHash : 0;
            if (st.childHash ? nxt.playSearch(current, m, test, prefetch, known) : nxt.playQuiet(current, m, test))
            {
                st.played++;
                if (prefetch) prefetchAhead(ply, st, gen);
                return true;
            }
        }
    }

    //The hash table bucket of a child is needed as soon as its search starts: a cache miss there (DRAM + page walk,
    //~500 cycles) stalls everything. Called right before the move just played is searched, with 'next' = the move
    //after it. Requests the bucket of the move after THAT one, so each bucket has the whole search of one sibling
    //to arrive. The bucket of 'next' was requested one call earlier and is in the cache by now: at remaining >= 3 its
    //stored best move tells which grandchild will be probed first when 'next' is searched - that bucket is requested
    //too. Moves are selected (pickBest) up to two ahead, which doesn't change their order. Only speed depends on this.
    inline void prefetchAhead(int ply, PlayState& st, MoveGen& gen)
    {
        const Board& b = positions[ply];
        //the last capture: generate the killers and quiet moves now, so the buckets of the first of them are in the
        //cache when they are searched. (Not after a quiet promotion: it may still change the killers. Not if the
        //quiet moves get sorted by history, which changes while the capture is searched.)
        if (st.stage == Captures && st.next == st.end && st.preKillers < 0 && Tune::Pregenerate &&
            !moves[st.next - 1].isQuiet() && quietSorting(st.remaining) == 0)
        {
            st.preKillers = gen.collectPlayableKillers(b, killers.span(ply), KillerMoves::width);
            st.preQuiets = gen.collectQuiets(b, st.evade);
        }
        const int avail = (st.stage == BadCaptures ? st.end : gen.next) - st.next;      // this stage and stages generated ahead of it
        if (avail <= 0) return;
        const bool sortedQuiets = st.stage == Quiets && st.sorted > 0;          // history picks: one ahead only
        const int reach = std::min(avail, sortedQuiets ? 1 : Tune::PrefetchAhead);
        if (st.stage == Captures || sortedQuiets)
            for (const int sorted = std::min(reach, st.end - st.next); st.picked < sorted; st.picked++) pickBest(st.next + st.picked, st.end);
        const u32 next = moves[st.next].pack();
        const bool arrived = st.ahead == next;            // requested one call ago
        st.readyHash = arrived ? st.aheadHash : b.hashAfter(moves[st.next]);
        st.ready = next;
        if (!arrived) TT::prefetch(st.readyHash);
        else if (Tune::Grandchild && st.remaining >= 3)     // so it is in the cache by now: peek
        {
            u64 data;
            if (TT::find(st.readyHash, data))
            {
                const Move g = TT::dMove(data);
                if (!g.isNull()) TT::prefetch(b.hashAfter2(moves[st.next], g));
            }
        }
        if (reach > 1)
        {
            st.aheadHash = b.hashAfter(moves[st.next + 1]);
            TT::prefetch(st.aheadHash);
            st.ahead = moves[st.next + 1].pack();
        }
    }

    // searches the move that was just played into positions[ply + 1]. PVS: the first move gets the full window,
    // every later one a null window first and the full window only if it beats alpha at a PV node.
    // (With a null window already, that first result is final.)
    // always_inline: once evaluate() had the parallel search code, GCC stopped inlining it - 2% slower with 1 thread
    __attribute__((always_inline)) inline int searchMove(int ply, int remaining, int alpha, int beta, bool first, bool pvNode, const MoveGen& gen)
    {
        if (!first && remaining >= 2)
        {
            int s = -evaluateTT(ply + 1, remaining - 1, -alpha - 1, -alpha, gen);
            if (s > alpha && pvNode && abortPly == NO_ABORT) s = -evaluateTT(ply + 1, remaining - 1, -beta, -alpha, gen);
            return s;
        }
        return -evaluateTT(ply + 1, remaining - 1, -beta, -alpha, gen);
    }

    int evaluate(int ply, int remaining, int alpha, int beta, MoveGen gen, Move& bm)
    {
        nodes++;
        const Board& current = positions[ply];
        const bool inCheck = current.isChecked(current.SideToMove);
        const u64 testMask = inCheck ? ~0ULL : current.legalityTestMask();
        const u64 evade = inCheck ? current.evasionTargets() : ~0ULL;
        CHESSICAL_SELFCHECK(if (inCheck) Check::evasions(current, evade);)
        const bool pvNode = beta - alpha > 1;
        const bool prefetch = remaining - 1 >= std::max(1, Tune::TTMinDepth);   // will the children probe the table?
        const bool mayDefer = parallel && Tune::DeferDepth > 0 && remaining >= Tune::DeferDepth;
        //(the root shares its best score even with one thread: the table then holds the best move of an unfinished
        //iteration, see Engine::takeUnfinishedIteration. Alone, the root only reads back its own score: same search)
        const bool share = pvNode && (parallel || ply == 0) && Tune::ShareAlpha && remaining >= 2;
        pathAlpha[ply] = alpha; pathBeta[ply] = beta;
        PlayState st{ TTMove, gen.collect(bm), gen.next, 0, bm.pack(), 0, 0, remaining, 0, 0, -1, -1, remaining >= 2 || mayDefer };
        st.evade = evade;
        Move tried[64];
        Move* const deferred = deferredAt[ply].moves;
        u64* const deferredKey = deferredAt[ply].keys;
        int triedCount = 0, deferredCount = 0;
        const bool history = historyOn() && remaining >= Tune::HistMinDepth;

        NodeUpdate update{ *this, alpha, bm, tried, triedCount, beta, ply, remaining, pvNode, history };

        while (play(ply, st, gen, testMask, prefetch))
        {
            const Move m = moves[st.next - 1];
            u64 busy = 0;
            if (mayDefer && st.played > 1)
            {
                //another thread is searching this subtree right now: come back to it at the end
                busy = Busy::key(positions[ply + 1].ZobristHash, remaining);
                if (deferredCount < 64 && Busy::isBusy(busy)) { deferredKey[deferredCount] = busy; deferred[deferredCount++] = m; continue; }
                if (!Busy::enter(busy)) busy = 0;
            }
            played[ply] = m;
            const int s = share && st.played > 1 ? searchShared(ply, remaining, alpha, beta, bm, gen)
                                                 : searchMove(ply, remaining, alpha, beta, st.played == 1, pvNode, gen);
            if (busy) Busy::leave(busy);
            { int u; if (unwinding(ply, u)) return u; }
            const int before = alpha;
            if (update(m, s)) return beta;
            if (share && alpha > before) publishLower(ply, remaining, alpha, bm);
        }
        //the deferred moves: first those no longer busy (their results are probably in the table by now), a move another
        //thread is still searching only when nothing else is left - then this thread helps with it
        for (int left = deferredCount; left > 0; left--)
        {
            int i = 0;
            while (deferred[i].isNull()) i++;
            if (Tune::DeferPasses)
                for (int j = i; j < deferredCount; j++)
                    if (!deferred[j].isNull() && !Busy::isBusy(deferredKey[j])) { i = j; break; }
            const Move m = deferred[i];
            deferred[i] = Move();
            positions[ply + 1].playSearch(current, m, false, prefetch);   // legal: it was played before
            played[ply] = m;
            const int s = share ? searchShared(ply, remaining, alpha, beta, bm, gen) : searchMove(ply, remaining, alpha, beta, false, pvNode, gen);
            { int u; if (unwinding(ply, u)) return u; }
            const int before = alpha;
            if (update(m, s)) return beta;
            if (share && alpha > before) publishLower(ply, remaining, alpha, bm);
        }
        //checkmate or draw?
        if (st.played == 0) return inCheck ? Ev::checkmate(ply) : 0;
        return alpha;
    }

    // ---- remaining == 1, not in check: every child is a quiescence node. Two thirds of all interior nodes are of this
    //kind, so they get a function of their own - the moves of evaluate() in the same order (hash table move, captures,
    //killers, quiet moves), without what only deeper nodes need: hash keys and prefetching for the children, moves
    //deferred for other threads, scores shared between threads, history. A move that certainly scores <= alpha (see
    //Board::LeafView) isn't played; quiet moves are dealt with whole pieces at a time.
    struct LeafParent
    {
        Searcher& self;
        const Board& current;
        Board& nxt;
        MoveGen gen;                        // the children generate their moves after ours
        const int ply, beta;
        const bool pvNode;
        int& alpha;
        Move& bm;
        const u64 testMask;
        const Board::CheckInfo& ci;
        Board::LeafView view;
        u32 done[3];                        // hash table move and killers: searched before the quiet moves
        int played = 0, result = 0;

        //true: the node is finished, its value is 'result' (a beta cutoff, or another thread finished an ancestor)
        inline bool search(const Move& m) { return search(m, m.flags >= 32 ? 0 : m.target != P::None ? view.afterCapture(m) : view.afterQuiet(m)); }
        //'s0': the tables' part of the evaluation after the move, if it is a plain one
        inline bool search(const Move& m, int s0)
        {
            const bool noCheck = Board::givesNoCheck(m, ci);
            if (noCheck && view.atMostAlpha(s0, m)) { self.nodes++; return false; }
            return searchChild(m, noCheck);
        }
        inline bool searchChild(const Move& m, bool noCheck)
        {
            if (!nxt.playQuiet(current, m, Board::needsTest(m, testMask))) return false;
            nxt.Safe = noCheck;
            played++;
            const int s = -self.evaluateQuiet(ply + 1, -beta, -alpha, gen);
            if (self.unwinding(ply, result)) return true;
            if (s <= alpha) return false;
            bm = m;
            if (pvNode) self.extendPV(ply, m);
            if (m.isQuiet()) self.killers.add(ply, m);
            alpha = s;
            if (s >= beta) { result = beta; return true; }
            view.setAlpha(alpha);
            return false;
        }

        //The quiet moves, in exactly the order collectQuiets produces them. Their children nearly always stand pat at
        //once. That is decided per PIECE: if even the most it could gain (Ev::QuietGainMg / Eg) leaves the evaluation
        //<= alpha, every move of it that certainly gives no check scores at most alpha - those are only counted, not
        //generated one by one. Everything else goes through search() move by move.
        inline bool single(const Move& m)
        {
            const u32 pk = m.pack();
            return pk != done[0] && pk != done[1] && pk != done[2] && search(m);
        }
        inline void count(u64 bits) { const int k = std::popcount(bits); self.nodes += k; played += k; }
        inline bool piece(int flags, int from, u64 targets, u64 noBulk, u64 searchedFrom)
        {
            const int pi = Ev::pieceIndex(flags), sq = from ^ view.flip;
            if (!((noBulk >> from) & 1) && view.quietGainAtMostAlpha(Ev::QuietGainMg[pi][sq], Ev::QuietGainEg[pi][sq]))
            {
                u64 one = targets & ci.checkSquares[(flags & P::TypeMask) >> 2];         // may give check: move by move
                if ((searchedFrom >> from) & 1)
                    for (u32 pk : done) if (pk) { const Move e = Move::unpack(pk); if (e.flags == flags && e.from == from) one |= targets & (1ULL << e.to); }
                u64 bulk = targets & ~one;
                for (; one; one = ClearLSB(one))
                {
                    const int to = LSB(one);
                    const u64 below = bulk & ((1ULL << to) - 1);
                    CHESSICAL_SELFCHECK(Check::quiets(current, flags, from, below, alpha);)
                    count(below); bulk ^= below;
                    if (single(Move(flags, from, to, P::None))) return true;
                }
                CHESSICAL_SELFCHECK(Check::quiets(current, flags, from, bulk, alpha);)
                count(bulk);
                return false;
            }
            //one by one: the tables and the neurons without the piece are the same for all its moves
            const int pm = pi << 6, base = view.packed - Ev::PackedTables[pm | sq];
            const u64 checks = ((ci.discovered >> from) & 1) ? ~0ULL : ci.checkSquares[(flags & P::TypeMask) >> 2];
            Board::Lifted lifted;
            for (; targets; targets = ClearLSB(targets))
            {
                const Move m(flags, from, LSB(targets), P::None);
                const u32 pk = m.pack();
                if (pk == done[0] || pk == done[1] || pk == done[2]) continue;
                const bool noCheck = !((checks >> m.to) & 1);
                if (noCheck)
                {
                    const int p = base + Ev::PackedTables[pm | (m.to ^ view.flip)];
                    if (view.atMostAlpha(Board::LeafView::blend(view.idx, Board::LeafView::mgOf(p), Board::LeafView::egOf(p)), m, lifted)) { self.nodes++; continue; }
                }
                if (searchChild(m, noCheck)) return true;
            }
            return false;
        }
        //pawn pushes ('step' 1: double). Those that can't matter are counted together, the others searched one by one
        inline bool pawnPushes(int flags, u64 targets, int step, int back, u64 special)
        {
            if (!targets) return false;
            const u64 bulk = view.uselessPushes(step, targets) & ~(ci.checkSquares[P::Pawn >> 2] | (back < 0 ? special << -back : special >> back));
            CHESSICAL_SELFCHECK(for (u64 t = bulk; t; t = ClearLSB(t)) Check::quiets(current, flags, LSB(t) + back, t & (0 - t), alpha);)
            count(bulk);
            for (u64 t = targets ^ bulk; t; t = ClearLSB(t)) { const int to = LSB(t); if (single(Move(flags, to + back, to, P::None))) return true; }
            return false;
        }
        bool quiets()
        {
            const bool white = current.SideToMove == WHITE;
            const int color = white ? P::White : P::Black;
            const u64 own = white ? current.White : current.Black, occ = current.White | current.Black, empty = ~occ;
            const u64 noBulk = testMask | ci.discovered;
            u64 searchedFrom = 0;
            for (u32 pk : done) if (pk) searchedFrom |= 1ULL << Move::unpack(pk).from;

            int sq = LSB(current.Kings & own);
            if (piece(color | P::King, sq, KingTargets[sq] & empty, noBulk, searchedFrom)) return true;
            for (u64 x = current.Knights & own; x; x = ClearLSB(x)) { sq = LSB(x); if (piece(color | P::Knight, sq, KnightTargets[sq] & empty, noBulk, searchedFrom)) return true; }
            for (u64 x = current.Bishops & own; x; x = ClearLSB(x)) { sq = LSB(x); if (piece(color | P::Bishop, sq, GetBishopTargets(occ, sq) & empty, noBulk, searchedFrom)) return true; }
            for (u64 x = current.Rooks & own; x; x = ClearLSB(x)) { sq = LSB(x); if (piece(color | P::Rook, sq, GetRookTargets(occ, sq) & empty, noBulk, searchedFrom)) return true; }
            for (u64 x = current.Queens & own; x; x = ClearLSB(x)) { sq = LSB(x); if (piece(color | P::Queen, sq, GetQueenTargets(occ, sq) & empty, noBulk, searchedFrom)) return true; }

            const int flags = color | P::Pawn, back = white ? -8 : 8;
            const u64 pawns = current.Pawns & own;
            const u64 one = (white ? pawns << 8 : pawns >> 8) & empty;
            const u64 promo = white ? 0xFF00000000000000ULL : 0x00000000000000FFULL;
            if (pawnPushes(flags, one & ~promo, 0, back, noBulk | searchedFrom)) return true;
            for (u64 t = one & promo; t; t = ClearLSB(t))
            {
                const int to = LSB(t), from = to + back;
                if (single(Move(flags | P::QueenPromotion, from, to, P::None)) || single(Move(flags | P::RookPromotion, from, to, P::None)) ||
                    single(Move(flags | P::BishopPromotion, from, to, P::None)) || single(Move(flags | P::KnightPromotion, from, to, P::None))) return true;
            }
            const u64 two = (white ? one << 8 : one >> 8) & empty & (white ? 0x00000000FF000000ULL : 0x000000FF00000000ULL);
            if (pawnPushes(flags, two, 1, 2 * back, noBulk | searchedFrom)) return true;

            if (current.CastleFlags & (white ? WhiteCastlingBits : BlackCastlingBits))
            {
                if (white)
                {
                    if (current.canWhiteCastleLong() && !current.isAttackedByBlack(4) && !current.isAttackedByBlack(3) && single(WhiteCastlingLong)) return true;
                    if (current.canWhiteCastleShort() && !current.isAttackedByBlack(4) && !current.isAttackedByBlack(5) && single(WhiteCastlingShort)) return true;
                }
                else
                {
                    if (current.canBlackCastleLong() && !current.isAttackedByWhite(60) && !current.isAttackedByWhite(59) && single(BlackCastlingLong)) return true;
                    if (current.canBlackCastleShort() && !current.isAttackedByWhite(60) && !current.isAttackedByWhite(61) && single(BlackCastlingShort)) return true;
                }
            }
            return false;
        }
    };

    int evaluateLeafParent(int ply, int alpha, int beta, MoveGen gen, Move& bm)
    {
        const Board& current = positions[ply];
        if (current.isChecked(current.SideToMove)) return evaluate(ply, 1, alpha, beta, gen, bm);
        nodes++;
        Board::CheckInfo ci;
        current.checkInfo(ci);
        const u32 hashMove = bm.pack();
        const Move first = bm;                                  // (bm changes when a move raises alpha)
        LeafParent node{ *this, current, positions[ply + 1], gen, ply, beta, beta - alpha > 1, alpha, bm,
                         current.legalityTestMask(), ci, Board::LeafView(*this, current, ply, alpha), { hashMove, 0, 0 } };

        if (hashMove && node.search(first)) return node.result;
        const int captures = leafCaptures(current, gen, node.view, ci);
        node.gen = gen;
        for (int i = captures; i < gen.next; i++)
        {
            if (gen.next - i > 1) pickBest(i, gen.next);
            if (moves[i].pack() != hashMove && node.search(moves[i], tablesAfter(scores[i]))) return node.result;
        }
        Move killer[KillerMoves::width];
        int count = 0;
        const Move* const k = killers.span(ply);
        for (int j = 0; j < KillerMoves::width; j++) if (MoveGen::isPlayableQuiet(current, k[j])) { node.done[1 + count] = k[j].pack(); killer[count++] = k[j]; }
        for (int j = 0; j < count; j++) if (node.done[1 + j] != hashMove && node.search(killer[j])) return node.result;
        if (node.quiets()) return node.result;
        //nothing played or counted: is there a legal move at all?
        if (node.played == 0 && !hasLegalMove(ply, gen)) return 0;
        return alpha;
    }

    //(rare: only when no move of a remaining == 1 node was played or counted)
    __attribute__((noinline)) bool hasLegalMove(int ply, MoveGen gen)
    {
        const Board& current = positions[ply];
        for (int i = gen.collectAll(current); i < gen.next; i++)
            if (positions[ply + 1].playQuiet(current, moves[i], true)) return true;
        return false;
    }

    //The captures of a leaf parent or quiescence node (not in check) that can matter: see Board::usefulVictims for the
    //kinds of victims, then every plain capture that scores <= alpha whatever the network says and gives no check is left
    //out, too (the network is asked when the others come up, see LeafView: after a cutoff nobody needs to know).
    //Written for the CPU: first the attackers are collected, then all their captures are generated, evaluated, tested for
    //check and scored in one tight loop - each capture is written, and kept by advancing the counter. Same order as
    //collectCaptures. The score of a capture holds its order (captureOrder) in the upper bits and the tables' part of the
    //evaluation after it in the lower ones, see tablesAfter. Returns the index of the first; the last is at gen.next - 1
    static constexpr int TABLE_BITS = 25;                    // (the tables' part, times 1024, stays far below 2^24)
    static inline int captureScore(int order, int s) { return (order << TABLE_BITS) + s + (1 << (TABLE_BITS - 1)); }
    static inline int tablesAfter(int score) { return (score & ((1 << TABLE_BITS) - 1)) - (1 << (TABLE_BITS - 1)); }
    inline int leafCaptures(const Board& b, MoveGen& gen, const Board::LeafView& view, const Board::CheckInfo& ci)
    {
        int idxOf[6];
        const u64 targets = Board::usefulVictims(b, view, ci, idxOf);
        const bool white = b.SideToMove == WHITE;
        const int color = white ? P::White : P::Black, enemyColor = white ? P::Black : P::White, flip = view.flip, packed = view.packed, low = view.low;
        const u64 own = white ? b.White : b.Black, all = white ? b.Black : b.White, occ = own | all, discovered = ci.discovered;
        const int first = gen.next;

        //type 0: a pawn that captures and promotes
        struct Attacker { u64 targets; int from, type; } attackers[32];
        int count = 0;
        auto attacker = [&](int type, int from, u64 x) { attackers[count] = { x, from, type }; count += x != 0; };
        int sq = LSB(b.Kings & own);
        attacker(P::King, sq, KingTargets[sq] & targets);
        for (u64 x = b.Knights & own; x; x = ClearLSB(x)) { sq = LSB(x); attacker(P::Knight, sq, KnightTargets[sq] & targets); }
        for (u64 x = b.Bishops & own; x; x = ClearLSB(x)) { sq = LSB(x); attacker(P::Bishop, sq, GetBishopTargets(occ, sq) & targets); }
        for (u64 x = b.Rooks & own; x; x = ClearLSB(x)) { sq = LSB(x); attacker(P::Rook, sq, GetRookTargets(occ, sq) & targets); }
        for (u64 x = b.Queens & own; x; x = ClearLSB(x)) { sq = LSB(x); attacker(P::Queen, sq, GetQueenTargets(occ, sq) & targets); }
        const u64 pawns = b.Pawns & own, lastRank = white ? 0xFF00000000000000ULL : 0x00000000000000FFULL;
        const u64 capL = (white ? (pawns & 0xFEFEFEFEFEFEFEFEULL) << 7 : (pawns & 0xFEFEFEFEFEFEFEFEULL) >> 9) & all;
        const u64 capR = (white ? (pawns & 0x7F7F7F7F7F7F7F7FULL) << 9 : (pawns & 0x7F7F7F7F7F7F7F7FULL) >> 7) & all;
        const int backL = white ? -7 : 9, backR = white ? -9 : 7;
        for (u64 x = capL & targets & ~lastRank; x; x = ClearLSB(x)) attacker(P::Pawn, LSB(x) + backL, x & (0 - x));
        for (u64 x = capL & lastRank; x; x = ClearLSB(x)) attacker(0, LSB(x) + backL, x & (0 - x));
        for (u64 x = capR & targets & ~lastRank; x; x = ClearLSB(x)) attacker(P::Pawn, LSB(x) + backR, x & (0 - x));
        for (u64 x = capR & lastRank; x; x = ClearLSB(x)) attacker(0, LSB(x) + backR, x & (0 - x));

        const u64 t2 = b.Pawns | b.Bishops | b.Queens, t3 = b.Knights | b.Bishops | b.Kings, t4 = b.Kings | b.Rooks | b.Queens;
        Move* const out = moves + first; int* const score = scores + first;
        int n = 0, seen = 0;
        for (int i = 0; i < count; i++)
        {
            const int type = attackers[i].type, from = attackers[i].from;
            u64 x = attackers[i].targets;
            if (__builtin_expect(type == 0, 0)) { promotions(b, from, LSB(x), out, score, n); seen += 4; continue; }
            const int kind = type >> 2, pm = (kind - 1) << 6, base = packed - Ev::PackedTables[pm | (from ^ flip)], flags = color | type;
            const u64 checks = ((discovered >> from) & 1) ? ~0ULL : ci.checkSquares[kind];
            do
            {
                const int to = LSB(x), at = to ^ flip;
                x = ClearLSB(x);
                const int victim = (int)((t2 >> to) & 1) | (int)((t3 >> to) & 1) << 1 | (int)((t4 >> to) & 1) << 2;   // piece type >> 2: pawn 1 .. queen 5
                const int p = base + Ev::PackedTables[pm | at] + Ev::PackedTables[((victim - 1) << 6) | (at ^ 56)];
                const int s = Board::LeafView::blend(idxOf[victim - 1], Board::LeafView::mgOf(p), Board::LeafView::egOf(p));
                out[n] = Move(flags, from, to, enemyColor | (victim << 2));
                score[n] = captureScore(6 * victim - kind, s);
                n += (s >= low) | (int)((checks >> to) & 1);
                seen++;
            } while (x);
        }
        if (b.EnPassant)
        {
            const u64 ep = b.EnPassant;
            const u64 epL = (white ? (pawns & 0x000000FE00000000ULL) << 7 : (pawns & 0x00000000FE000000ULL) >> 9) & ep;
            const u64 epR = (white ? (pawns & 0x0000007F00000000ULL) << 9 : (pawns & 0x000000007F000000ULL) >> 7) & ep;
            for (int side = 0; side < 2; side++)
                if (const u64 x = side == 0 ? epL : epR) { const int to = LSB(x); out[n] = Move(color | P::Pawn | P::EnPassant, to + (side == 0 ? backL : backR), to, P::None); score[n] = captureScore(out[n].mvvLva() + 1, 0); n++; seen++; }
        }
        nodes += seen - n;      // the captures left out one by one count as positions: each was evaluated
        gen.next = first + n;
        CHESSICAL_SELFCHECK(Check::captures(b, out, n, view.alpha);)
        return first;
    }

    static inline void promotions(const Board& b, int from, int to, Move* out, int* score, int& n)
    {
        const int color = b.SideToMove == WHITE ? P::White : P::Black, target = b.getPiece(to);
        for (int promotion : { P::QueenPromotion, P::RookPromotion, P::BishopPromotion, P::KnightPromotion })
        {
            out[n] = Move(color | P::Pawn | promotion, from, to, target);
            score[n] = captureScore(out[n].mvvLva(), 0);
            n++;
        }
    }

    int evaluateQuiet(int ply, int alpha, int beta, MoveGen gen)
    {
        nodes++;
        const Board& current = positions[ply];
        CHESSICAL_SELFCHECK(if (current.Safe) Check::notInCheck(current);)
        if (!current.Safe && current.isChecked(current.SideToMove)) return evaluateEvasions(ply, alpha, beta, gen);

        //stand pat. Often the tables alone show that it is at least beta, or at most alpha, whatever the network says
        const int tables = current.SideToMove * current.Eval.scaled();
        if (beta <= Ev::MaxEval && tables - Ev::NetRange >= beta * Ev::PhaseOne) return beta;
        if (alpha < -Ev::MaxEval || tables + Ev::NetRange > alpha * Ev::PhaseOne)
        {
            const int standPat = evaluationAt(ply);
            if (standPat >= beta) return beta;
            if (standPat > alpha) alpha = standPat;
        }
        if (forcedCut(ply)) return evaluationAt(ply);

        Board::CheckInfo ci;
        current.checkInfo(ci);
        Board::LeafView view(*this, current, ply, alpha);
        const int first = leafCaptures(current, gen, view, ci);
        const int end = gen.next;
        if (first == end) return alpha;
        const u64 testMask = current.legalityTestMask();
        Board& nxt = positions[ply + 1];
        for (int i = first; i < end; i++)
        {
            if (end - i > 1) pickBest(i, end);
            const Move m = moves[i];
            const bool noCheck = Board::givesNoCheck(m, ci);
            if (alpha != view.alpha) view.setAlpha(alpha);
            if (noCheck && view.atMostAlpha(tablesAfter(scores[i]), m)) { nodes++; continue; }
            if (!nxt.playQuiet(current, m, Board::needsTest(m, testMask))) continue;
            nxt.Safe = noCheck;
            const int s = -evaluateQuiet(ply + 1, -beta, -alpha, gen);
            if (s >= beta) return beta;
            if (s > alpha) alpha = s;
        }
        return alpha;
    }

    //in check there is no stand pat: every way out of check is searched
    int evaluateEvasions(int ply, int alpha, int beta, MoveGen gen)
    {
        const Board& current = positions[ply];
        if (forcedCut(ply)) return evaluationAt(ply);
        Board& nxt = positions[ply + 1];
        bool movesPlayed = false;
        const u64 evade = current.evasionTargets();
        CHESSICAL_SELFCHECK(Check::evasions(current, evade);)
        const int first = gen.collectCaptures(current, evade);
        scoreCaptures(first, gen.next);
        for (int i = first; i < gen.next; i++)
        {
            pickBest(i, gen.next);
            if (!nxt.playQuiet(current, moves[i], true)) continue;
            movesPlayed = true;
            const int s = -evaluateQuiet(ply + 1, -beta, -alpha, gen);
            if (s >= beta) return beta;
            if (s > alpha) alpha = s;
        }
        for (int i = gen.collectQuiets(current, evade); i < gen.next; i++)
        {
            if (!nxt.playQuiet(current, moves[i], true)) continue;
            movesPlayed = true;
            const int s = -evaluateQuiet(ply + 1, -beta, -alpha, gen);
            if (s >= beta) return beta;
            if (s > alpha) alpha = s;
        }
        if (!movesPlayed) return Ev::checkmate(ply);
        return alpha;
    }
};

inline int Board::LeafView::netAfter(const Move& m)
{
    self.needNet(ply);
    const int n = b.netAfter(m, self.netCache);
    CHESSICAL_SELFCHECK(Check::preview(b, m, n);)
    return n;
}
inline int Board::LeafView::netAfter(const Move& m, Board::Lifted& piece)
{
    self.needNet(ply);
    const int n = b.netAfterQuiet(m, piece, self.netCache);
    CHESSICAL_SELFCHECK(Check::preview(b, m, n);)
    return n;
}

// ------------------------------------------------------------------------------------------------
//  Time control. It only decides when the search stops - every completed iteration is exact all the same.
//    go wtime/btime ...   a target time for the move and a hard limit, at which the running iteration is abandoned
//    go movetime N        searches until N ms (minus the move overhead) are used
//    go depth / nodes / infinite: no time limit
//  Iterations of a full-width search grow by very different factors (see predictNext), so the next one is only
//  started when it is expected to end in time. The hard limit catches the rest: Leorik's time control had none
//  below the whole clock, and a single iteration that took far longer than expected could use up most of the game.
// ------------------------------------------------------------------------------------------------
class TimeControl
{
    using Clock = std::chrono::steady_clock;
    static constexpr i64 NO_LIMIT = INT64_MAX / 4;
    static constexpr int MAX_ITERATIONS = 128;

public:
    enum Mode { Unlimited, MoveTime, GameClock };

    void goUnlimited(int maxDepthLimit, bool infiniteSearch) { begin(Unlimited, maxDepthLimit); infinite = infiniteSearch; }

    void goMoveTime(int maxDepthLimit, int moveTimeMs, int overheadMs)
    {
        begin(MoveTime, maxDepthLimit);
        hardUs.store(1000 * (i64)std::max(1, moveTimeMs - overheadMs));
    }

    // timeLeft, increment in ms; movesToGo = 0: no time control ahead (sudden death); movesPlayed: by this side so far
    void goClock(int maxDepthLimit, int timeLeft, int increment, int movesToGo, int movesPlayed, int overheadMs)
    {
        begin(GameClock, maxDepthLimit);
        const double left = std::max(1, timeLeft - overheadMs);      // what this move may use without losing on time
        const int n = movesToGo > 0 ? movesToGo : std::max(20, Tune::MovesToGo - (increment > 0 ? movesPlayed * Tune::MovesLess / 100 : 0));
        //the target: an equal share of the time for the moves to go, never more than 80% of the clock
        const double target = std::min((left + (n - 1) * (double)std::max(0, increment)) / n, 0.8 * left);
        withIncrement = increment > 0;
        optUs = (i64)(1000 * target);
        mostUs = (i64)(1000 * 0.8 * left);
        hardUs.store(std::min(optUs * Tune::TimeHard / 100, mostUs));
    }

    void stop() { stopped.store(true); }                    // makes canSearchDeeper() false and checkTimeBudget() true
    bool isStopped() const { return stopped.load(); }
    bool isInfinite() const { return infinite; }
    Mode mode() const { return mode_; }
    int depthLimit() const { return maxDepth; }
    int elapsed() const { return (int)(elapsedUs() / 1000); }
    i64 elapsedUs() const { return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(); }

    //the running iteration has to be abandoned (polled by the main search thread every 256 nodes)
    inline bool checkTimeBudget() const { return stopped.load(std::memory_order_relaxed) || elapsedUs() >= hardUs.load(std::memory_order_relaxed); }

    //iteration 'depth' was completed (by any thread) with this best move
    void iterationDone(int depth, const Move& best)
    {
        if (depth <= 0 || depth >= MAX_ITERATIONS) return;
        bestAt[depth].store(best.pack(), std::memory_order_relaxed);
        doneUs[depth].store(elapsedUs(), std::memory_order_relaxed);
    }

    //start iteration completedDepth + 1? (asked by the main thread)
    bool canSearchDeeper(int completedDepth)
    {
        if (stopped.load() || completedDepth >= maxDepth) return false;
        if (mode_ == Unlimited) return true;
        const i64 el = elapsedUs(), hard = hardUs.load();
        if (el >= hard) return false;
        if (mode_ == MoveTime) return true;   // the time is there to be used: even an unfinished iteration may find a better move
        //game clock: the iteration has to be expected to end within the target - with an increment within twice the
        //target, as long as the target is not used up yet (Leorik's rules, with a measured instead of a fixed estimate)
        const i64 target = (i64)(share(completedDepth) * optUs);
        if (el >= target) return false;
        hardUs.store(std::min(target * Tune::TimeHard / 100, mostUs));
        const i64 limit = std::min(withIncrement ? target * Tune::TimeStart / 100 : target, mostUs);
        return el + predictNext(completedDepth) <= limit;
    }

private:
    Clock::time_point t0 = Clock::now();
    Mode mode_ = Unlimited;
    int maxDepth = 0;
    bool infinite = false, withIncrement = false;
    i64 optUs = NO_LIMIT, mostUs = NO_LIMIT;        // the target, and what the clock allows at most
    std::atomic<i64> hardUs{ NO_LIMIT };
    std::atomic<bool> stopped{ false };
    std::atomic<i64> doneUs[MAX_ITERATIONS];        // when iteration d was completed (us since 'go') ...
    std::atomic<u32> bestAt[MAX_ITERATIONS];        // ... and its best move (packed)

    void begin(Mode m, int maxDepthLimit)
    {
        t0 = Clock::now();
        mode_ = m; maxDepth = maxDepthLimit; infinite = false; withIncrement = false; optUs = NO_LIMIT;
        hardUs.store(NO_LIMIT); stopped.store(false);
        for (auto& d : doneUs) d.store(0, std::memory_order_relaxed);
        for (auto& b : bestAt) b.store(0, std::memory_order_relaxed);
    }

    //How much of the target this move deserves. Another iteration changes the move that is played far more often right after
    //the best move has changed than when it has been the same for a while. (Measured on 3200 positions of games, each move
    //judged by a much deeper search: this is worth as much as 30-50% more time for every move)
    double share(int depth) const
    {
        if (depth < 2) return 1;
        auto best = [&](int d) { return bestAt[d].load(std::memory_order_relaxed); };
        if (best(depth) != best(depth - 1)) return Tune::TimeChanged / 100.0;
        const bool stable = depth >= 4 && best(depth - 1) == best(depth - 2) && best(depth - 2) == best(depth - 3);
        return stable ? Tune::TimeStable / 100.0 : 1;
    }

    i64 iterationUs(int d) const { return doneUs[d].load(std::memory_order_relaxed) - (d > 1 ? doneUs[d - 1].load(std::memory_order_relaxed) : 0); }

    //How long iteration depth + 1 will take. Alpha-beta trees grow unevenly: in many positions going from an odd to an
    //even depth costs x7..14, from an even to an odd one only x1.4..2 (measured on the bench positions). The growth of
    //the step of the same parity two iterations back predicts that far better than one constant factor.
    i64 predictNext(int depth) const
    {
        const i64 last = std::max<i64>(iterationUs(depth), 100);
        double growth = 5;                                      // Leorik's estimate, while too little has been measured
        if (depth >= 3 && depth < MAX_ITERATIONS)
        {
            const i64 a = iterationUs(depth - 2), b = iterationUs(depth - 1);
            if (a >= 500) growth = std::clamp((double)b / a, 1.5, 16.0);
        }
        return (i64)(growth * (double)last);
    }
};

// ------------------------------------------------------------------------------------------------
//  Engine: owns the position, runs the main search thread + helper threads (cooperative, see Busy and helperSearch)
// ------------------------------------------------------------------------------------------------
class Engine
{
public:
    static constexpr int MAX_THREADS = 256;
    static int defaultThreads() { return std::clamp((int)std::thread::hardware_concurrency() - 2, 1, MAX_THREADS); }

    static constexpr int DEFAULT_MOVE_OVERHEAD = 10;   // ms
    int threads = defaultThreads();
    int moveOverhead = DEFAULT_MOVE_OVERHEAD;         // UCI "Move Overhead": the time between the engine and the clock
    bool running = false;

    int sideToMove() const { return board.SideToMove; }

    //(the C# original warmed up its JIT compiler with a 200 ms search here; native code doesn't need that, and a
    //tournament that starts many engines at once loses that time on every core)
    void init()
    {
        running = true;
        TT::clearThreads = threads;
        //room for a long game, so that nothing has to be allocated in the middle of one
        history.reserve(1024); lastHistory.reserve(1024); gameHistory.keys.reserve(1024);
        iterations.reserve(Searcher::MAX_PLY + 1); publishedPV.reserve(Searcher::MAX_PLY + 1);
        mainThread = std::thread([this] { mainWorker(); });
        setupPosition(STARTING_POS_FEN);
    }

    //Everything a search needs besides its parameters: made ahead of time, at 'isready', and not on the clock of the
    //first move
    void prepare()
    {
        while ((int)searchers.size() < threads) searchers.push_back(std::make_unique<Searcher>());
        while ((int)pool.size() < threads - 1) { const int id = (int)pool.size() + 1; pool.emplace_back([this, id] { poolWorker(id); }); }
    }

    void quit() { stop(); shutdownPool(); shutdownMain(); running = false; }

    void reset() { stop(); TT::newGame(); lastHistory.clear(); }
    bool setHash(int mb) { stop(); lastHistory.clear(); return TT::resize((size_t)std::max(1, mb)); }
    void setThreads(int n) { stop(); threads = std::clamp(n, 1, MAX_THREADS); TT::clearThreads = threads; }

    bool setupPosition(const std::string& fen)
    {
        stop();
        Board b;
        if (!boardFromFen(fen, b)) return false;
        b.ZobristHash ^= TT::gameKey;     // (kept by every move played from here on)
        board = b;
        history.clear();
        history.push_back(board);
        return true;
    }

    void play(const std::string& moveStr)
    {
        stop();
        Move m = parseUciMove(board, moveStr);
        if (m.isNull()) { uciWrite("info string illegal move " + moveStr); return; }
        Board next;
        next.play(board, m);
        board = next;
        history.push_back(board);
    }

    //no time limit (depth, nodes; 'infinite': the result is only reported after 'stop')
    void goUnlimited(int maxDepth, i64 maxNodes, bool infinite = false)
    {
        stop();
        time.goUnlimited(maxDepth, infinite);
        startSearch(maxNodes);
    }
    void goMoveTime(int moveTime, int maxDepth, i64 maxNodes)
    {
        stop();
        time.goMoveTime(maxDepth, moveTime, moveOverhead);
        startSearch(maxNodes);
    }
    void goClock(int timeLeft, int increment, int movesToGo, int maxDepth, i64 maxNodes)
    {
        stop();
        time.goClock(maxDepth, timeLeft, increment, movesToGo, (int)history.size() / 2, moveOverhead);
        startSearch(maxNodes);
    }

    void stop()
    {
        { std::lock_guard<std::mutex> lock(mainMutex); if (!searching) return; }
        { std::lock_guard<std::mutex> lock(stopMutex); time.stop(); }             // the search ends as soon as it can
        stopSignal.notify_all();
        waitForSearch();
    }

    void waitForSearch() { std::unique_lock<std::mutex> lock(mainMutex); mainIdle.wait(lock, [this] { return !searching; }); }

    i64 totalNodes() const
    {
        i64 n = mainSearch ? mainSearch->publishedNodes.load(std::memory_order_relaxed) : lastMainNodes;
        for (int id = 1; id <= helperCount; id++) n += searchers[id]->publishedNodes.load(std::memory_order_relaxed);
        return n;
    }
    int elapsedMs() const { return time.elapsed(); }

    struct Iteration { int depth, score; Move best; };
    std::vector<Iteration> iterations;     // every completed iteration of the last search (side-to-move score)
    const Board& rootBoard() const { return board; }
    std::vector<u64> historyHashes() const { std::vector<u64> h; for (auto& p : history) h.push_back(p.ZobristHash); return h; }

    void perft(int depth)
    {
        stop();
        auto t = std::chrono::steady_clock::now();
        std::vector<Move> buf(256 * (depth + 1));
        Board nxt;
        MoveGen gen{ buf.data(), 0 };
        gen.collectAll(board);
        u64 total = 0;
        std::vector<Board> stack(depth + 2);
        stack[0] = board;
        for (int i = 0; i < gen.next; i++)
        {
            if (!stack[1].play(stack[0], buf[i])) continue;
            u64 n = depth > 1 ? perftRec(stack, 1, depth - 1, gen.next, buf) : 1;
            uciWrite(moveName(buf[i]) + ": " + std::to_string(n));
            total += n;
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        uciWrite("Nodes searched: " + std::to_string(total) + "  (" + std::to_string((u64)(total / std::max(sec, 1e-9) / 1e6)) + " Mnps)");
    }

private:
    Board board;   // set up by init()
    std::vector<Board> history;
    HistorySet gameHistory;            // hashes of 'history', used by the search
    std::vector<u64> lastHistory;      // the game history of the previous search
    TimeControl time;
    Move best;

    //search state of every thread ([0] = main search, the rest helpers), kept from one search to the next
    std::vector<std::unique_ptr<Searcher>> searchers;
    Searcher* mainSearch = nullptr;
    int helperCount = 0;                  // helpers (searchers[1..helperCount]) taking part in the current search
    std::mutex stopMutex;
    std::condition_variable stopSignal;

    //The main search thread, which also watches the clock. It lives as long as the engine: a thread started for every
    //move had to wait for a CPU first - up to 2.6 seconds on a busy PC, while the helpers searched on without a clock.
    //All threads run at normal priority. Above it, the engine pushes the chess program off its CPU core; below it, the
    //helpers get no CPU at all on a busy PC, and the end of the search waited for them.
    std::thread mainThread;
    std::mutex mainMutex;
    std::condition_variable mainStart, mainIdle;
    bool searching = false, mainQuit = false;
    i64 searchNodes = INT64_MAX;          // node limit of the current search

    void mainWorker()
    {
        std::unique_lock<std::mutex> lock(mainMutex);
        while (true)
        {
            mainStart.wait(lock, [this] { return searching || mainQuit; });
            if (mainQuit) return;
            lock.unlock();
            searchThread();
            lock.lock();
            searching = false;
            mainIdle.notify_all();
        }
    }
    void shutdownMain()
    {
        { std::lock_guard<std::mutex> lock(mainMutex); mainQuit = true; }
        mainStart.notify_all();
        if (mainThread.joinable()) mainThread.join();
    }
    std::atomic<bool> stopHelpers{ false };
    i64 lastMainNodes = 0;

    //The helper threads live as long as the engine and sleep between searches. Creating, starting and joining 15
    //threads for every 'go' cost ~0.4 ms, plus ~0.7 ms for their search state: that matters when a move has to be
    //found in a few milliseconds.
    std::vector<std::thread> pool;        // pool[i] runs searchers[i + 1]
    std::mutex poolMutex;
    std::condition_variable poolStart, poolIdle;
    u64 poolGeneration = 0;               // +1 for every search: wakes the helpers
    int poolBusy = 0;                     // helpers that have not finished the current search yet
    bool poolQuit = false;

    void poolWorker(int id)
    {
        u64 seen = 0;
        std::unique_lock<std::mutex> lock(poolMutex);
        while (true)
        {
            poolStart.wait(lock, [&] { return poolQuit || (poolGeneration != seen && id <= helperCount); });
            if (poolQuit) return;
            seen = poolGeneration;
            lock.unlock();
            searchers[id]->reset(board, gameHistory, true);      // by the thread that uses it: in parallel, and in its caches
            helperSearch(*searchers[id]);
            lock.lock();
            if (--poolBusy == 0) poolIdle.notify_all();
        }
    }

    void shutdownPool()
    {
        {
            std::lock_guard<std::mutex> lock(poolMutex);
            poolQuit = true;
        }
        poolStart.notify_all();
        for (auto& t : pool) t.join();
        pool.clear();
        poolQuit = false;
    }

    u64 perftRec(std::vector<Board>& st, int ply, int remaining, int moveBase, std::vector<Move>& buf)
    {
        MoveGen gen{ buf.data(), moveBase };
        int first = gen.collectAll(st[ply]);
        u64 sum = 0;
        for (int i = first; i < gen.next; i++)
        {
            if (!st[ply + 1].play(st[ply], buf[i])) continue;
            sum += remaining > 1 ? perftRec(st, ply + 1, remaining - 1, gen.next, buf) : 1;
        }
        return sum;
    }

    void startSearch(i64 maxNodes)
    {
        TT::ensure();
        iterations.clear();
        helperCount = 0;
        lastMainNodes = 0;
        rootMoves = 0;
        {
            Move list[256];
            MoveGen gen{ list, 0 };
            gen.collectAll(board);
            Board next;
            for (int i = 0; i < gen.next; i++) if (next.play(board, list[i])) rootMoves++;
        }
        //the positions of the game score as a draw when they come up again in the search. Results computed under
        //a different game history must not be reused for cutoffs: they could be different now.
        gameHistory.clear();
        for (auto& p : history) gameHistory.add(p.ZobristHash);
        if (gameHistory.keys != lastHistory) { TT::newGeneration(); lastHistory = gameHistory.keys; }

        completedDepth = 0;
        resultClosed = false;
        publishedScore = 0;
        publishedPV.clear();
        best = Move();

        prepare();
        mainSearch = searchers[0].get();
        searchNodes = maxNodes;
        stopHelpers = false;
        {
            std::lock_guard<std::mutex> lock(poolMutex);
            helperCount = threads - 1;
            poolBusy = helperCount;
            poolGeneration++;
        }
        { std::lock_guard<std::mutex> lock(mainMutex); searching = true; }
        mainStart.notify_one();              // the main thread first: it watches the clock
        poolStart.notify_all();
    }

    //Every thread searches the same iteration; the moves other threads are busy with are deferred (see Busy), so
    //the threads spread over the tree and pick up each other's results from the hash table. Whichever thread
    //completes an iteration first publishes it - every completed iteration is exact, so it does not matter which -
    //and all other threads abandon that iteration and continue with the next one.
    void helperSearch(Searcher& s)
    {
        auto kill = [this, &s] { return stopHelpers.load(std::memory_order_relaxed) || completedDepth.load(std::memory_order_relaxed) >= s.depth; };
        while (!stopHelpers.load(std::memory_order_relaxed))
        {
            adopt(s);
            if (s.depth >= Searcher::MAX_PLY - 1 || s.depth >= time.depthLimit()) break;
            s.searchDeeper(kill);
            if (s.complete()) publish(s);
        }
    }

    void stopAllHelpers()
    {
        stopHelpers = true;
        std::unique_lock<std::mutex> lock(poolMutex);
        poolIdle.wait(lock, [&] { return poolBusy == 0; });
    }

    void searchThread()
    {
        //the first iteration without any limit: there is always a move to play
        mainSearch->reset(board, gameHistory, threads > 1, searchNodes);
        mainSearch->searchDeeper();
        if (mainSearch->complete()) publish(*mainSearch);
        else { std::lock_guard<std::mutex> lock(resultMutex); if (best.isNull()) best = mainSearch->bestMove(); }


        auto kill = [this] { return time.checkTimeBudget() || completedDepth.load(std::memory_order_relaxed) >= mainSearch->depth; };
        while (mainSearch)
        {
            adopt(*mainSearch);      // first: another thread may just have completed the last iteration allowed
            if (!time.canSearchDeeper(mainSearch->depth) || decided()) break;
            mainSearch->searchDeeper(kill);
            if (mainSearch->complete()) publish(*mainSearch);
            else if (completedDepth.load() < mainSearch->depth) break;   // out of time, 'stop' or node limit
        }
        //Done searching! The result is final now and announced without waiting for the helpers: each of them notices
        //within 256 nodes that it has to stop, but it needs a CPU for that first - on a busy PC that took seconds, with
        //the clock running.
        stopHelpers = true;
        { std::lock_guard<std::mutex> lock(resultMutex); resultClosed = true; }     // an iteration completed too late is ignored
        lastMainNodes = mainSearch->nodes;
        takeUnfinishedIteration();
        if (time.isInfinite())       // 'go infinite': the result only after 'stop'
        {
            std::unique_lock<std::mutex> lock(stopMutex);
            stopSignal.wait(lock, [this] { return time.isStopped(); });
        }
        uciWrite("bestmove " + moveName(best));
        stopAllHelpers();       // the next search uses their search states
    }

    //with a time limit: nothing a deeper iteration finds could change the move to play
    bool decided()
    {
        if (time.mode() == TimeControl::Unlimited) return false;
        std::lock_guard<std::mutex> lock(resultMutex);
        const int d = completedDepth.load();
        if (d == 0) return false;
        if (time.mode() == TimeControl::GameClock && rootMoves == 1) return true;     // the only legal move
        //a mate within the searched depth is the exact value of the game (every line of it ends inside the full-width
        //part of the tree), so every deeper iteration reports the same score
        return Ev::isCheckmate(publishedScore) && Ev::CheckmateScore - std::abs(publishedScore) <= d;
    }

    //The search stopped inside an iteration (time, 'stop' or node limit). Every root move that iteration finished has
    //its exact score for that depth, and the first move it searched was the best move of the last completed one: a
    //move that scored higher is the better move at the greater depth. The threads at the root share the best score
    //they have found through the hash table (Searcher::publishLower), so it holds the best of all of them.
    void takeUnfinishedIteration()
    {
        const int d = completedDepth.load() + 1;
        if (d < 2 || d > time.depthLimit()) return;
        int score; Move m;
        if (!TT::getLower(board.ZobristHash, d, 0, score, m) || m.isNull() || m == best) return;
        if (parseUciMove(board, moveName(m)) != m) return;   // a legal move of this position (not a hash collision)
        best = m;
        const int t = time.elapsed();
        const i64 nodes = totalNodes();
        std::string s = "info depth " + std::to_string(d) + " score ";
        if (Ev::isCheckmate(score)) s += "mate " + std::to_string((score > 0 ? 1 : -1) * Ev::mateDistance(score));
        else s += "cp " + std::to_string(score);
        s += " lowerbound nodes " + std::to_string(nodes) + " nps " + std::to_string((i64)(nodes / (std::max(1, t) / 1000.0))) +
             " time " + std::to_string(t) + " pv " + moveName(m);
        uciWrite(s);
    }

    // ---- results
    std::mutex resultMutex;
    std::atomic<int> completedDepth{ 0 };   // deepest iteration completed by any thread
    int publishedScore = 0;                 // its score (white's point of view)
    std::vector<Move> publishedPV;
    int rootMoves = 0;                      // legal moves in the root position
    bool resultClosed = false;              // the search is over, its result announced (or about to be)

    //a thread completed iteration s.depth: the first one to do so reports it
    void publish(Searcher& s)
    {
        std::lock_guard<std::mutex> lock(resultMutex);
        if (resultClosed || s.depth <= completedDepth.load()) return;
        publishedPV = s.principalVariation();
        publishedScore = s.score;
        if (!publishedPV.empty()) best = publishedPV[0];
        time.iterationDone(s.depth, best);
        completedDepth.store(s.depth);
        report(s.depth);
    }

    //a thread that is behind (or whose iteration was abandoned) continues from the latest completed iteration
    void adopt(Searcher& s)
    {
        std::lock_guard<std::mutex> lock(resultMutex);
        int d = completedDepth.load();
        if (d > s.depth || (d == s.depth && !s.complete())) s.adopt(d, publishedScore, publishedPV);
    }

    void report(int depth)
    {
        //the PV, extended with moves from the transposition table. It ends at a repetition: the game would end in a draw
        //there (GUIs and tournament managers object to a PV that continues after it). Only the line shown is cut.
        Board position = board;
        std::vector<u64> seen = historyHashes();
        std::vector<Move> full;
        auto extend = [&](const Move& mv)
        {
            Board nx;
            if (!nx.play(position, mv)) return false;
            position = nx; full.push_back(mv);
            if (std::find(seen.begin(), seen.end(), nx.ZobristHash) != seen.end()) return false;
            seen.push_back(nx.ZobristHash);
            return true;
        };
        bool open = true;
        for (const Move& mv : publishedPV) if (!(open = extend(mv))) break;
        Move m;
        while (open && (int)full.size() < depth && TT::getBestMove(position, m) && MoveGen::fits(position, m)) open = extend(m);

        int t = time.elapsed();
        i64 nodes = totalNodes();
        int score = sideToMove() * publishedScore;
        iterations.push_back({ depth, score, best });
        std::string s = "info depth " + std::to_string(depth) + " score ";
        if (Ev::isCheckmate(score)) s += "mate " + std::to_string((score > 0 ? 1 : -1) * Ev::mateDistance(score));
        else s += "cp " + std::to_string(score);
        s += " nodes " + std::to_string(nodes) + " nps " + std::to_string((i64)(nodes / (std::max(1, t) / 1000.0))) + " time " + std::to_string(t) + " pv";
        for (auto& mv : full) s += " " + moveName(mv);
        uciWrite(s);
    }
};

// ------------------------------------------------------------------------------------------------
//  UCI
// ------------------------------------------------------------------------------------------------
static Engine* g_engine = nullptr;   // created in run(): no engine code may execute before the CPU check
static const char* g_arch = "";

static std::vector<std::string> split(const std::string& s)
{
    std::vector<std::string> t; std::istringstream ss(s); std::string w;
    while (ss >> w) t.push_back(w);
    return t;
}

template <class T>
static bool tokenValue(const std::vector<std::string>& tokens, const char* name, T& value)
{
    for (size_t i = 0; i + 1 < tokens.size(); i++)
        if (tokens[i] == name)
        {
            try { value = (T)std::stoll(tokens[i + 1]); return true; } catch (...) { return false; }
        }
    return false;
}

static void uciPosition(const std::vector<std::string>& tokens)
{
    size_t i = 1;
    if (tokens.size() > 1 && tokens[1] == "startpos") { g_engine->setupPosition(STARTING_POS_FEN); i = 2; }
    else if (tokens.size() > 1 && tokens[1] == "fen")
    {
        std::string fen;
        for (i = 2; i < tokens.size() && tokens[i] != "moves"; i++) fen += tokens[i] + " ";
        if (!g_engine->setupPosition(fen)) { uciWrite("info string could not parse FEN"); return; }
    }
    else { uciWrite("info string 'position' parameters missing or not understood. Assuming 'startpos'."); g_engine->setupPosition(STARTING_POS_FEN); i = 1; }

    for (; i < tokens.size(); i++)
        if (tokens[i] == "moves") { for (size_t j = i + 1; j < tokens.size(); j++) g_engine->play(tokens[j]); break; }
}

//the hash table is allocated when it is first needed (see TT::ensure)
static void ensureHash()
{
    if (TT::ensure()) uciWrite("info string Hash " + std::to_string(TT::sizeMB()) + " MB, large pages " + (TT::largePages ? "yes" : "no"));
}

static void uciGo(const std::vector<std::string>& tokens)
{
    ensureHash();
    int maxDepth = Searcher::MAX_PLY, moveTime = 0, movesToGo = 0;
    i64 maxNodes = INT64_MAX;
    tokenValue(tokens, "depth", maxDepth);
    tokenValue(tokens, "movetime", moveTime);
    tokenValue(tokens, "nodes", maxNodes);
    tokenValue(tokens, "movestogo", movesToGo);
    maxDepth = std::clamp(maxDepth, 1, Searcher::MAX_PLY);
    const bool infinite = std::find(tokens.begin(), tokens.end(), "infinite") != tokens.end();

    const bool white = g_engine->sideToMove() == WHITE;
    int time = 0, inc = 0;
    if (!infinite && tokenValue(tokens, white ? "wtime" : "btime", time))
    {
        tokenValue(tokens, white ? "winc" : "binc", inc);
        g_engine->goClock(time, inc, movesToGo, maxDepth, maxNodes);
    }
    else if (!infinite && moveTime > 0) g_engine->goMoveTime(moveTime, maxDepth, maxNodes);
    else g_engine->goUnlimited(maxDepth, maxNodes, infinite);   // depth / nodes / infinite
}

static void uciSetOption(const std::vector<std::string>& tokens)
{
    //setoption name <id> [value <x>]
    size_t iName = 0, iValue = 0;
    for (size_t i = 0; i < tokens.size(); i++) { if (tokens[i] == "name" && !iName) iName = i; if (tokens[i] == "value" && !iValue) iValue = i; }
    if (!iName) return;
    std::string name;
    for (size_t i = iName + 1; i < (iValue ? iValue : tokens.size()); i++) name += (name.empty() ? "" : " ") + tokens[i];
    for (auto& c : name) c = (char)std::tolower((unsigned char)c);
    std::string value = iValue && iValue + 1 < tokens.size() ? tokens[iValue + 1] : "";

    if (name == "hash")
    {
        int mb = std::atoi(value.c_str());
        if (!g_engine->setHash(mb))
        {
            uciWrite("info string not enough memory for a " + std::to_string(mb) + " MB hash table");
            ensureHash();   // the old size again, or something smaller
        }
        else uciWrite("info string Hash " + std::to_string(TT::sizeMB()) + " MB, large pages " + (TT::largePages ? "yes" : "no"));
    }
    else if (name == "threads") g_engine->setThreads(std::atoi(value.c_str()));
    else if (name == "move overhead") g_engine->moveOverhead = std::clamp(std::atoi(value.c_str()), 0, 5000);
    else if (name == "clear hash") g_engine->reset();
#ifdef CHESSICAL_TUNE
    else if (name == "t_sq1") Tune::SortQuiets1 = std::atoi(value.c_str());
    else if (name == "t_sq2") Tune::SortQuiets2 = std::atoi(value.c_str());
    else if (name == "t_defer") Tune::DeferDepth = std::atoi(value.c_str());
    else if (name == "t_dpass") Tune::DeferPasses = std::atoi(value.c_str());
    else if (name == "t_abort") Tune::AbortDepth = std::atoi(value.c_str());
    else if (name == "t_share") Tune::ShareAlpha = std::atoi(value.c_str());
    else if (name == "t_etc") Tune::ETCDepth = std::atoi(value.c_str());
    else if (name == "t_ttmin") Tune::TTMinDepth = std::atoi(value.c_str());
    else if (name == "t_early") Tune::EarlyPrefetch = std::atoi(value.c_str());
    else if (name == "t_ahead") Tune::PrefetchAhead = std::clamp(std::atoi(value.c_str()), 1, 2);
    else if (name == "t_grand") Tune::Grandchild = std::atoi(value.c_str());
    else if (name == "t_pregen") Tune::Pregenerate = std::atoi(value.c_str());
    else if (name == "t_asp") Tune::Aspiration = std::atoi(value.c_str());
    else if (name == "t_hcap") Tune::HistoryCap = std::atoi(value.c_str());
    else if (name == "t_sqmin") Tune::SortMinDepth = std::atoi(value.c_str());
    else if (name == "t_hmin") Tune::HistMinDepth = std::atoi(value.c_str());
    else if (name == "t_see") Tune::SeeDepth = std::atoi(value.c_str());
    else if (name == "t_mtg") Tune::MovesToGo = std::max(1, std::atoi(value.c_str()));
    else if (name == "t_mless") Tune::MovesLess = std::max(0, std::atoi(value.c_str()));
    else if (name == "t_start") Tune::TimeStart = std::max(100, std::atoi(value.c_str()));
    else if (name == "t_hard") Tune::TimeHard = std::max(100, std::atoi(value.c_str()));
    else if (name == "t_changed") Tune::TimeChanged = std::max(10, std::atoi(value.c_str()));
    else if (name == "t_stable") Tune::TimeStable = std::max(10, std::atoi(value.c_str()));
#endif
}

// ------------------------------------------------------------------------------------------------
//  "verify": proves that the search is exact. For every completed iteration of the engine it computes
//  the same depth with an independent, deliberately simple reference search and compares:
//    * the score must equal a plain full-width alpha-beta search of the same depth (no hash table,
//      no PVS, no aspiration windows, no legality shortcuts, no parallel search), which adds up every
//      evaluation from scratch (Ref::evaluation),
//    * for depths <= minimaxDepth it must also equal a true minimax search (no cutoff anywhere in the tree,
//      every leaf gets its exact quiescence value),
//    * the reported best move must reach that score.
//  The value of a position is defined exactly as in the engine: depth-limited negamax over all legal moves,
//  quiescence search at the leaves, mate = ply - 9999, stalemate = 0, and a position of the game history
//  (including the root) reached again inside the search (ply >= 1, remaining depth >= 1) is a draw.
//  The reference sorts every complete move list (captures, killers, history) only to be faster: alpha-beta
//  returns the minimax value for any move order, and every legal move is still searched.
// ------------------------------------------------------------------------------------------------
namespace Ref
{
    constexpr int INF = 32000;

    // the evaluation from scratch, piece by piece and neuron by neuron: nothing is taken over from the parent position
    static int evaluation(const Board& b, int* networkPart = nullptr)
    {
        int mg = 0, eg = 0, phase = 0, king[2] = {}, piece[32], square[32], count = 0;
        for (int sq = 0; sq < 64; sq++)
            if (const int p = b.getPiece(sq)) { piece[count] = p; square[count++] = sq; if ((p & P::TypeMask) == P::King) king[(p & P::ColorMask) == P::White ? 0 : 1] = sq; }
        int16_t neuron[2][Ev::Hidden];
        for (int side = 0; side < 2; side++) for (int i = 0; i < Ev::Hidden; i++) neuron[side][i] = Ev::FeatureBias[i];
        for (int k = 0; k < count; k++)
        {
            const int type = (piece[k] >> 2) - 1, color = (piece[k] & P::ColorMask) == P::White ? 0 : 1, sign = color ? -1 : 1, table = type * 64 + (color ? square[k] : square[k] ^ 56);
            mg += sign * Ev::MidgameTables[table]; eg += sign * Ev::EndgameTables[table]; phase += Ev::PhaseValues[type];
            for (int side = 0; side < 2; side++)
            {
                int sq = side ? square[k] ^ 56 : square[k];
                if ((king[side] & 7) >= 4) sq ^= 7;
                const int16_t* row = Ev::Features[(color == side ? 0 : 384) + type * 64 + sq];
                for (int i = 0; i < Ev::Hidden; i++) neuron[side][i] = (int16_t)(neuron[side][i] + row[i]);
            }
        }
        const int us = b.SideToMove == WHITE ? 0 : 1;
        int out = Ev::OutputBias;
        for (int i = 0; i < Ev::Hidden; i++)
        {
            const int own = std::clamp((int)neuron[us][i], 0, 255), other = std::clamp((int)neuron[us ^ 1][i], 0, 255);
            out += own * own * Ev::Output[0][i] + other * other * Ev::Output[1][i];
        }
        const int net = std::clamp(out >> Ev::NetShift, -Ev::NetLimit, Ev::NetLimit);
        if (networkPart) *networkPart = net;
        phase = std::min(phase, 1024);
        return std::clamp((b.SideToMove * (phase * mg + (1024 - phase) * eg) + 1024 * net) >> 10, -Ev::MaxEval, Ev::MaxEval);
    }

    inline bool isCapture(const Move& m) { return m.capturedPiece() != P::None || (m.flags & ~P::ColorMask) == P::EnPassant; }

    struct Search
    {
        std::vector<Board> pos;
        std::vector<Move> buf;
        std::vector<int> val;
        std::vector<Move> killer;                 // 2 per ply
        std::vector<int> hist;                    // [side][from * 64 + to]
        const std::vector<u64>& history;
        const bool minimax;
        i64 nodes = 0;

        Search(const std::vector<u64>& h, bool mm)
            : pos(Searcher::MAX_PLY + 2), buf((size_t)(Searcher::MAX_PLY + 2) * 256), val(buf.size()),
              killer((Searcher::MAX_PLY + 2) * 2), hist(2 * 4096), history(h), minimax(mm) {}

        // sorts buf[first, end) by descending ordering value (insertion sort: stable, nothing is lost)
        void sort(int first, int end)
        {
            for (int i = first + 1; i < end; i++)
            {
                Move m = buf[i]; int v = val[i], j = i;
                for (; j > first && val[j - 1] < v; j--) { buf[j] = buf[j - 1]; val[j] = val[j - 1]; }
                buf[j] = m; val[j] = v;
            }
        }

        void order(int ply, int first, int end, int side)
        {
            for (int i = first; i < end; i++)
            {
                const Move& m = buf[i];
                if (isCapture(m)) val[i] = 1000000 + m.mvvLva();
                else if (m == killer[ply * 2]) val[i] = 900000;
                else if (m == killer[ply * 2 + 1]) val[i] = 800000;
                else val[i] = hist[side * 4096 + m.from * 64 + m.to];
            }
            sort(first, end);
        }

        void cutoff(int ply, int depth, const Move& m, int side)
        {
            if (isCapture(m)) return;
            if (killer[ply * 2] != m) { killer[ply * 2 + 1] = killer[ply * 2]; killer[ply * 2] = m; }
            int& h = hist[side * 4096 + m.from * 64 + m.to];
            h = std::min(h + depth * depth, 700000);
        }

        int quiescence(int ply, int alpha, int beta, int base)
        {
            nodes++;
            const Board& b = pos[ply];
            const int standPat = evaluation(b);
            if (ply >= Searcher::MAX_PLY - 1) return standPat;
            const bool inCheck = b.isChecked(b.SideToMove);
            int best = inCheck ? -INF : standPat;
            if (best >= beta) return best;
            MoveGen gen{ buf.data(), base };
            gen.collectCaptures(b);
            if (inCheck) gen.collectQuiets(b);
            for (int i = base; i < gen.next; i++) val[i] = isCapture(buf[i]) ? 1000000 + buf[i].mvvLva() : 0;
            sort(base, gen.next);
            for (int i = base; i < gen.next; i++)
            {
                if (!pos[ply + 1].playWithoutHash(b, buf[i])) continue;
                int s = -quiescence(ply + 1, -beta, -std::max(alpha, best), gen.next);
                if (s > best) { best = s; if (best >= beta) return best; }
            }
            return best == -INF ? Ev::checkmate(ply) : best;    // -INF is only possible in check: mated
        }

        int search(int ply, int depth, int alpha, int beta, int base)
        {
            //minimax: the exact quiescence value of every leaf (full window), no cutoff anywhere in the tree above
            if (depth == 0) return minimax ? quiescence(ply, -INF, INF, base) : quiescence(ply, alpha, beta, base);
            nodes++;
            const Board& b = pos[ply];
            if (ply >= Searcher::MAX_PLY - 1) return evaluation(b);
            if (ply > 0 && std::find(history.begin(), history.end(), b.ZobristHash) != history.end()) return 0;
            const int side = b.SideToMove == WHITE ? 0 : 1;
            MoveGen gen{ buf.data(), base };
            gen.collectAll(b);
            order(ply, base, gen.next, side);
            int best = -INF;
            for (int i = base; i < gen.next; i++)
            {
                if (!pos[ply + 1].play(b, buf[i])) continue;
                int s = -search(ply + 1, depth - 1, -beta, -std::max(alpha, best), gen.next);
                if (s > best)
                {
                    best = s;
                    if (!minimax && best >= beta) { cutoff(ply, depth, buf[i], side); return best; }
                }
            }
            if (best == -INF) return b.isChecked(b.SideToMove) ? Ev::checkmate(ply) : 0;
            return best;
        }
    };

    static unsigned poolSize() { return std::max(1u, std::thread::hardware_concurrency()); }

    // exact value of the root. The root moves are shared out to all cores; every root move is searched with
    // the best value found so far as its bound (a move that cannot beat it does not need an exact value).
    static int rootValue(const Board& root, const std::vector<u64>& history, int depth, bool minimax, i64& nodes)
    {
        Move list[256];
        MoveGen gen{ list, 0 };
        gen.collectAll(root);
        std::vector<Board> children;
        for (int i = 0; i < gen.next; i++) { Board c; if (c.play(root, list[i])) children.push_back(c); }
        if (children.empty()) return root.isChecked(root.SideToMove) ? Ev::checkmate(0) : 0;
        std::atomic<int> alpha{ -INF }, next{ 0 };
        std::atomic<i64> total{ 0 };
        auto worker = [&] {
            Search s(history, minimax);
            for (int i; (i = next.fetch_add(1)) < (int)children.size(); )
            {
                s.pos[1] = children[i];
                int v = -s.search(1, depth - 1, -INF, -alpha.load(), 0);
                for (int cur = alpha.load(); v > cur && !alpha.compare_exchange_weak(cur, v); ) {}
            }
            total += s.nodes;
        };
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < poolSize(); t++) pool.emplace_back(worker);
        for (auto& t : pool) t.join();
        nodes += total;
        return alpha.load();
    }

    // does root move m reach the score 'value'? (a null-window search: value(m) >= value  <=>  child <= -value)
    static bool moveReaches(const Board& root, const std::vector<u64>& history, int depth, const Move& m, int value, i64& nodes)
    {
        Search s(history, false);
        if (!s.pos[1].play(root, m)) return false;
        int r = s.search(1, depth - 1, -value, -value + 1, 0);
        nodes += s.nodes;
        return r <= -value;
    }
}

#ifdef CHESSICAL_CHECK
namespace Check
{
    static std::atomic<i64> done[Kinds];
    static void check(Kind kind, bool ok, const char* what, const Board& b, const Move& m = Move())
    {
        done[kind].fetch_add(1, std::memory_order_relaxed);
        if (ok) return;
        std::string s;
        for (int r = 7; r >= 0; r--) { for (int f = 0; f < 8; f++) { const int p = b.getPiece(r * 8 + f); s += !p ? '.' : (p & P::ColorMask) == P::White ? "PNBRQK"[(p >> 2) - 1] : "pnbrqk"[(p >> 2) - 1]; } s += '/'; }
        std::printf("SELFCHECK FAILED: %s, %s %s, move %s\n", what, s.c_str(), b.SideToMove == WHITE ? "w" : "b", moveName(m).c_str());
        std::fflush(stdout);
        std::abort();
    }
    static bool played(const Board& b, const Move& m, Board& after) { after.playMove(b, m); return !after.isChecked(b.SideToMove); }   // (from the rules alone: no test is skipped)
    static void evaluation(const Board& b, int value) { check(Evaluations, value == Ref::evaluation(b), "evaluation", b); }
    static void preview(const Board& b, const Move& m, int network) { Board after; played(b, m, after); int net; Ref::evaluation(after, &net); check(Previews, network == net, "network after a move", b, m); }
    //(an illegal move changes nothing: it may be left out in any case)
    static void leftOut(const Board& b, const Move& m, int alpha)
    {
        Board after;
        if (!played(b, m, after)) return;
        check(LeftOut, !after.isChecked(after.SideToMove) && -Ref::evaluation(after) <= alpha, "move left out", b, m);
    }
    static void captures(const Board& b, const Move* kept, int count, int alpha)
    {
        Move list[256]; MoveGen gen{ list, 0 };
        gen.collectCaptures(b);
        for (int i = 0; i < gen.next; i++) if (std::find(kept, kept + count, list[i]) == kept + count) leftOut(b, list[i], alpha);
    }
    static void quiets(const Board& b, int piece, int from, u64 targets, int alpha)
    {
        for (; targets; targets = ClearLSB(targets))
        {
            const Move m(piece, from, LSB(targets), P::None);
            Board after;
            check(LeftOut, MoveGen::fits(b, m) && played(b, m, after), "quiet move counted without a test", b, m);
            leftOut(b, m, alpha);
        }
    }
    static void hashKey(const Board& b) { Board c = b; c.updateHash(); check(HashKeys, (c.ZobristHash ^ TT::gameKey) == b.ZobristHash, "hash key", b); }
    static void notInCheck(const Board& b) { check(NoCheck, !b.isChecked(b.SideToMove), "marked as not in check", b); }
    static void legal(const Board& b) { check(Legal, !b.isChecked(-b.SideToMove), "move played without the legality test", b, b.Last); }
    static void evasions(const Board& b, u64 targets)
    {
        auto legalMoves = [&](u64 t) { Move list[256]; MoveGen gen{ list, 0 }; gen.collectCaptures(b, t); gen.collectQuiets(b, t); int n = 0; Board after; for (int i = 0; i < gen.next; i++) n += played(b, list[i], after); return n; };
        check(Evasions, legalMoves(targets) == legalMoves(~0ULL), "moves out of check", b);
    }
    static void report()
    {
        static const char* names[Kinds] = { "evaluations", "moves judged without playing them", "moves left out", "hash keys", "positions marked as not in check", "moves without a legality test", "positions in check" };
        for (int k = 0; k < Kinds; k++) uciWrite("selfcheck: " + std::to_string(done[k].load()) + " " + names[k] + ", no difference");
    }
}
#endif

static const char* VERIFY_SUITE[] = {
    "startpos",
    "startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",
    "startpos moves g1f3 g8f6 f3g1 f6g8",
    "startpos moves e2e4 e7e5 g1f3 b8c6 f3g1 c6b8 g1f3 b8c6",
    "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "fen r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
    "fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "fen r2q1rk1/ppp2ppp/2n1bn2/2b1p3/3pP3/3P1NPP/PPP1NPB1/R1BQ1RK1 b - - 0 9",
    "fen r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "fen rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "fen r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "fen 4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "fen r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "fen r1bbk1nr/pp3p1p/2n5/1N4p1/2Np1B2/8/PPP2PPP/2KR1B1R w kq - 0 13",
    "fen r1bq1rk1/ppp1nppp/4n3/3p3Q/3P4/1BP1B3/PP1N2PP/R4RK1 w - - 1 16",
    "fen 4r1k1/r1q2ppp/ppp2n2/4P3/5Rb1/1N1BQ3/PPP3PP/R5K1 w - - 1 17",
    "fen 2rqkb1r/ppp2p2/2npb1p1/1N1Nn2p/2P1PP2/8/PP2B1PP/R1BQK2R b KQ - 0 11",
    "fen r1bq1r1k/b1p1npp1/p2p3p/1p6/3PP3/1B2NN2/PP3PPP/R2Q1RK1 w - - 1 16",
    "fen 3r1rk1/p5pp/bpp1pp2/8/q1PP1P2/b3P3/P2NQRPP/1R2B1K1 b - - 6 22",
    "fen r1q2rk1/2p1bppp/2Pp4/p6b/Q1PNp3/4B3/PP1R1PPP/2K4R w - - 2 18",
    "fen 4k2r/1pb2ppp/1p2p3/1R1p4/3P4/2r1PN2/P4PPP/1R4K1 b - - 3 22",
    "fen 3q2k1/pb3p1p/4pbp1/2r5/PpN2N2/1P2P2P/5PP1/Q2R2K1 b - - 4 26",
    "fen 6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/8 b - - 0 1",
    "fen 8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 1",
    "fen 8/8/8/5N2/8/p7/8/2NK3k w - - 0 1",
    "fen 8/3k4/8/8/8/4B3/4KB2/2B5 w - - 0 1",
    "fen 8/8/1P6/5pr1/8/4R3/7k/2K5 w - - 0 1",
    "fen 8/2p4P/8/kr6/6R1/8/8/1K6 w - - 0 1",
    "fen 8/8/3P3k/8/1p6/8/1P6/1K3n2 b - - 0 1",
    "fen 8/R7/2q5/8/6k1/8/1P5p/K6R w - - 0 124",
    "fen 6k1/3b3r/1p1p4/p1n2p2/1PPNpP1q/P3Q1p1/1R1RB1P1/5K2 b - - 0 1",
    "fen r2r1n2/pp2bk2/2p1p2p/3q4/3PN1QP/2P3R1/P4PP1/5RK1 w - - 0 1",
    "fen 8/8/8/8/8/6k1/6p1/6K1 w - - 0 1",
    "fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "fen r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "fen k7/8/1K6/8/8/8/8/7R w - - 0 1",
    "fen k7/8/2K5/8/8/8/8/7R w - - 0 1",
    "fen rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "fen 8/8/3p4/KPp4r/1R3p1k/8/4P1P1/8 w - c6 0 2",
    "fen 4k3/1P6/8/8/8/8/K7/8 w - - 0 1",
    "fen 8/1P6/8/8/8/8/6pk/1K6 w - - 0 1",
    "fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "fen r3k2r/8/8/8/3q4/8/8/R3K2R w KQkq - 0 1",
    "fen 8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1",
};

static void verifyPrint(const std::string& s)
{
    std::lock_guard<std::mutex> lock(g_outMutex);
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

// verify [depth] [minimaxDepth] [keep] [first] [count]   keep = 1: the hash table is NOT cleared between positions
static void verify(int depth, int minimaxDepth, bool keepHash, int first, int count)
{
    using Clock = std::chrono::steady_clock;
    const bool silent = g_silent;
    g_silent = true;
    int positions = 0, checked = 0, failed = 0;
    i64 engineNodes = 0, refNodes = 0;
    double engineSec = 0, refSec = 0;
    g_engine->reset();
    const int total = (int)(sizeof(VERIFY_SUITE) / sizeof(VERIFY_SUITE[0]));
    for (int p = std::max(0, first); p < total && p < first + count; p++)
    {
        const char* spec = VERIFY_SUITE[p];
        if (!keepHash) g_engine->reset();
        uciPosition(split(std::string("position ") + spec));
        auto t0 = Clock::now();
        g_engine->goUnlimited(depth, INT64_MAX);
        g_engine->waitForSearch();
        engineSec += std::chrono::duration<double>(Clock::now() - t0).count();
        engineNodes += g_engine->totalNodes();

        const Board root = g_engine->rootBoard();
        const std::vector<u64> hist = g_engine->historyHashes();
        auto t1 = Clock::now();
        std::string report, scores;
        bool ok = true;
        for (const auto& it : g_engine->iterations)
        {
            int ref = Ref::rootValue(root, hist, it.depth, false, refNodes);
            bool moveOk = it.best.isNull() || Ref::moveReaches(root, hist, it.depth, it.best, ref, refNodes);
            int mm = it.depth <= minimaxDepth ? Ref::rootValue(root, hist, it.depth, true, refNodes) : ref;
            checked++;
            scores += (scores.empty() ? "" : " ") + std::to_string(it.score);
            if (ref != it.score || !moveOk || mm != ref)
            {
                ok = false; failed++;
                report += "\n       depth " + std::to_string(it.depth) + ": engine " + std::to_string(it.score) + " " + moveName(it.best) +
                          (moveOk ? "" : " (that move does NOT reach the reference score)") + ", alpha-beta " + std::to_string(ref) +
                          ", minimax " + (it.depth <= minimaxDepth ? std::to_string(mm) : std::string("-"));
            }
        }
        refSec += std::chrono::duration<double>(Clock::now() - t1).count();
        positions++;
        verifyPrint(std::string(ok ? "ok   " : "FAIL ") + std::to_string(p) + " " + spec + "\n       scores d1-" +
                    std::to_string(g_engine->iterations.size()) + ": " + scores + report);
    }
    g_silent = silent;
    char tail[300];
    std::snprintf(tail, sizeof tail, "verify: %d positions, %d iterations checked, %d mismatches  (engine %.2f s / %lld nodes, reference %.2f s / %lld nodes, %d threads)",
                  positions, checked, failed, engineSec, (long long)engineNodes, refSec, (long long)refNodes, g_engine->threads);
    verifyPrint(tail);
    g_engine->reset();
    g_engine->setupPosition(STARTING_POS_FEN);
}


static void bench(int depth, bool all)
{
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/3pP3/3P1NPP/PPP1NPB1/R1BQ1RK1 b - - 0 9",
    };
    std::vector<std::string> specs;
    if (all) for (const char* s : VERIFY_SUITE) specs.push_back(s);
    else for (const char* f : fens) specs.push_back(std::string("fen ") + f);
    bool silent = g_silent;
    i64 nodes = 0; int ms = 0;
    for (const std::string& spec : specs)
    {
        g_engine->reset();
        uciPosition(split("position " + spec));
        g_engine->goUnlimited(depth, INT64_MAX);
        g_engine->waitForSearch();
        nodes += g_engine->totalNodes(); ms += g_engine->elapsedMs();
    }
    g_silent = silent;
    uciWrite("bench: " + std::to_string(nodes) + " nodes " + std::to_string(ms) + " ms " +
             std::to_string((i64)(nodes / (std::max(1, ms) / 1000.0))) + " nps (" + std::to_string(g_engine->threads) + " threads)");
    g_engine->setupPosition(STARTING_POS_FEN);
}


int run(const char* arch)
{
    g_arch = arch;
    g_engine = new Engine();
    std::ios::sync_with_stdio(false);
    initBitboards();
    initZobrist();
    bool network = Ev::readNetwork(CHESSICAL_NETWORK);
#ifdef CHESSICAL_NETFILE
    {
        const char* file = std::getenv("CHESSICAL_NET");
        if (Ev::loadNetwork(file ? file : "chessical.net")) network = true;
        else std::printf("info string no matching network file, using the built-in network\n");
    }
#endif
    if (!network) { std::printf("info string the network doesn't have %d neurons\n", Ev::Hidden); return 1; }
    Ev::init();

#ifdef _WIN32
    //Windows 11 runs programs in the background in 'efficiency mode' (EcoQoS): on the E-cores and at low clocks, whenever
    //the chess GUI is not the foreground window. Opt out of that. (Looked up at run time: the call does not exist before
    //Windows 8.) The priority stays normal: 1.0 ran at high priority, and then the engine pushed the program that runs it
    //off its CPU core - the clock of a tournament manager started only when the engine had finished thinking.
    {
        struct ThrottlingState { ULONG Version, ControlMask, StateMask; };
        using SetInfoFn = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
        auto setInfo = (SetInfoFn)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetProcessInformation");
        if (setInfo)
        {
            ThrottlingState state{ 1 /*CURRENT_VERSION*/, 0x1 | 0x4 /*EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION*/, 0 /*= off*/ };
            setInfo(GetCurrentProcess(), 4 /*ProcessPowerThrottling*/, &state, sizeof(state));
        }
    }
#endif
    //(the hash table is allocated later, when it is first needed: after the GUI has set the Hash option)
    std::printf("%s [%s]\n", NAME_VERSION, g_arch);
    std::fflush(stdout);
    g_engine->init();

    std::string line;
    while (g_engine->running && std::getline(std::cin, line))
    {
        //a UTF-8 byte order mark: some shells put one in front of what they pipe into a program
        if (line.size() >= 3 && (unsigned char)line[0] == 0xEF && (unsigned char)line[1] == 0xBB && (unsigned char)line[2] == 0xBF) line.erase(0, 3);
        std::vector<std::string> tokens = split(line);
        if (tokens.empty()) continue;
        const std::string& cmd = tokens[0];
        if (cmd == "uci")
        {
            uciWrite(std::string("id name ") + NAME_VERSION + " [" + g_arch + "]");
            uciWrite(std::string("id author ") + AUTHOR);
            uciWrite("option name Hash type spin default " + std::to_string(TT::defaultMB()) + " min 1 max " + std::to_string(TT::MAX_SIZE_MB));
            uciWrite("option name Threads type spin default " + std::to_string(Engine::defaultThreads()) + " min 1 max " + std::to_string(Engine::MAX_THREADS));
            uciWrite("option name Move Overhead type spin default " + std::to_string(Engine::DEFAULT_MOVE_OVERHEAD) + " min 0 max 5000");
            uciWrite("option name Clear Hash type button");
#ifdef CHESSICAL_TUNE
            uciWrite("option name t_mtg type spin default " + std::to_string(Tune::MovesToGo) + " min 1 max 1000");
            uciWrite("option name t_mless type spin default " + std::to_string(Tune::MovesLess) + " min 0 max 100");
            uciWrite("option name t_start type spin default " + std::to_string(Tune::TimeStart) + " min 100 max 1000");
            uciWrite("option name t_hard type spin default " + std::to_string(Tune::TimeHard) + " min 100 max 1000");
            uciWrite("option name t_changed type spin default " + std::to_string(Tune::TimeChanged) + " min 10 max 1000");
            uciWrite("option name t_stable type spin default " + std::to_string(Tune::TimeStable) + " min 10 max 1000");
#endif
            uciWrite("uciok");
        }
        else if (cmd == "isready") { ensureHash(); g_engine->prepare(); uciWrite("readyok"); }
        else if (cmd == "wait") g_engine->waitForSearch();   // scripting: block until the running search is done
        else if (cmd == "position") uciPosition(tokens);
        else if (cmd == "go") uciGo(tokens);
        else if (cmd == "ucinewgame") g_engine->reset();
        CHESSICAL_SELFCHECK(else if (cmd == "selfcheck") Check::report();)
        else if (cmd == "stop") g_engine->stop();
        else if (cmd == "quit") g_engine->quit();
        else if (cmd == "setoption") uciSetOption(tokens);
        else if (cmd == "perft") { int d = 5; if (tokens.size() > 1) d = std::max(1, std::atoi(tokens[1].c_str())); g_engine->perft(d); }
        else if (cmd == "bench")
        {
            ensureHash();
            int d = 11; if (tokens.size() > 1) d = std::max(1, std::atoi(tokens[1].c_str()));
            bench(d, tokens.size() > 2 && tokens[2] == "all");
        }
        else if (cmd == "verify")
        {
            ensureHash();
            int d = 6, m = 3, keep = 0;
            if (tokens.size() > 1) d = std::max(1, std::atoi(tokens[1].c_str()));
            if (tokens.size() > 2) m = std::atoi(tokens[2].c_str());
            if (tokens.size() > 3) keep = std::atoi(tokens[3].c_str());
            int first = tokens.size() > 4 ? std::atoi(tokens[4].c_str()) : 0, count = tokens.size() > 5 ? std::atoi(tokens[5].c_str()) : 1000;
            verify(d, m, keep != 0, first, count);
        }
        else uciWrite("UNKNOWN INPUT " + line);
    }
    g_engine->quit();
    return 0;
}

#endif   // CHESSICAL_BODY

#if __INCLUDE_LEVEL__ == 0   // (this file includes itself, see the top)
// ------------------------------------------------------------------------------------------------
//  The evaluation network: size, tables, features, bias, output weights (format: Ev::readNetwork), trained on games that
//  Chessical played against itself
// ------------------------------------------------------------------------------------------------
extern const char CHESSICAL_NETWORK[] =
"jAEkAQBAEAQBAEAQCeH0jSbJUfhaH8QhRGAahlF4SQ-CgQBDFMVRMEAKAhDIPBHEgQg5CUKg+EQOA-EkUwuCIRhECYLRZFkKRAEAQBAEAQBAEAkzKNA8URmYbxRIBP5IKRUepNQEhZCSPEkpiTMk9I"
"SIUWIpSCkpJSSUZI3QIiVFSLUXotRigs9kFoQQ4h1CyFD6N49UAIAP5BJ9HaYhtHid51nubpin2fR6mmb51IBQKiNHSRUVovSGjpEyIEio9SyldJySkZo1RkkdKKVEjo9RyjBGCP0nJLSCjBHCNUhJ"
"CR2jxIiQUdI-SGj1FqLkfJHR4iNF6F0QocQui9EawlerLWmtBaKxFlK4Vir9YiwFhqzV4p1UqoldK5VYq5UyiVIqPUipZSSm1Jp6T+n9PyfVCKHT0mpP6dU8J-T0olOaW06p6TmnVPyfUvJlTunxQq"
"h0+J6TK4jccuRHKzlxzQ5KceuRHHTkxyK5OctOR3Kbk5yq5UctuYXM7nJzS5QcluS3JrlRy05XcwOOnHjkBx85BckuS3ITjNx848ceuP3IrklyA4zccOQHG7jlyM5AceOJHDziJxW4hcQuI3EJFE6O"
"QqC0OxWDgLAvDQNApi2LghhkFwRBOCwLg8DYGwfFccSJG0JRBFcZyjNs2S3IUcQLDUoTRNUpQ9BcTgWEcpSjEMHBUEoRgNIcQw1FIcJIAgCAIAgCAIAgJkTul5IKRUvp6TGiVFaED3PpBSKEPFsVJN"
"EKQpKlOV5EkMOY0DQOJBECPxCjgOY4DePg8EoSREEUQ5BESQ4gCAIAgCAIAgCAfyHkfJCR0jtCx9opSEkNLCWUhJDRKj5KCbEzJlTYk9HaTE1p5UOohPCbEmpITkoBQShE-pwSUkNMydlAp-TqmZI6"
"REoppTWmtM6T0go3RelVLKWUqowRwnpQadU+J6TqoNPSbFIqMUCn9RakU2J+UYpBSalFHKMT0nRSqlVXKuUqpJOidVHKjVMqZUKjk6p5UyqFUapFPqYTqn1RCi1FqJUSoZPag1FJtUGoRNyh1BtONN"
"tMtNNNNMNMNNNHtNNLNMNMtKtMNFtItItItHtHtHNHNGNHtPNKtJtJNJNMNFNJtMtLtJtKNKtKtJNFtLNLNMNLNKNJNENENGtHNJtJtGNFNDs9tHNINHtHNINGs9PgB8EPhx8VPip8FPfj3c97vhN8"
"gvkN8ivjd8HPeD3u+GHx0+PXx2+MnwM91vgB8IviV8bPjV8Pvg172e5HwQ+B3ww+E3wE99vc72o9svfL3g94PeL2o9lPVr169cvZj2U9bPV71I9WvUj1U9UPWz1K9PvVYiwfBMDwTA0GRzAsOAyBoJ"
"g+EgDgcFQXBEEoaBkDQAhAEgRBIFARgQCMDgsDQNAwBIGwtAIJg2DYJgCCkJQDAwIAgAgCQrD8MQzDUSQxD8WT5R5zqL5c8evBO222XBJQyraHJogRKvHk+IhXnrHnl2twn10zzpse1uvFhvc3wQ9Y"
"Uvvx0h1TjbFduCdOd+lIAEeeqdNNdMEvtBs8dIQ2nlMEhsmw4Jlzx3y2o+-ANNuhFbhyQOhaVLXfpSnIrnLl047Q6WDrtYw5bqGN+U6NskS3iscYdk6YdNp76R14ySGPDryyi-KfYJUw04Z75xKPPE"
"kg3bfknJOp8OW2k7U1vE4FfXgVsbbAG7JSem9JdMl6Sl2wRihknJsDDeWGWDJmvVdsIuY9O1j0PbiW2HVWlzhwwmVWR8C6Lt04x59emO0uHZxlpHjpbhBuXGlsq68ww68JQxzxh15whthCNdoa8Ipp"
"ovS9uKinTG123s1a4pDHLCPDTly4nz7Hz6Z9TtOO2k33HlnA93LtHDSsJa9cQ0tyfpfbHTjasD59A475Bc26PF+Fee2fPCoYSe2jLrueeZ76ddH5Yrwxe16z16a9KSqa4dOt+x8p37DGfDlpvtTs3X"
"nilKQ52yrVlz04Uw6c9r7abvXDGpcm6Rz05bJz24likadY9GfjV3yqiytsCb6hrps2aMFwfmm0ue-TmefBOyx4c58coLbPjFy1Fa9tG5dJXOem88U64uKYJThCF1Cr58LJpvxrjIOA26FPDDeEZYnL"
"pbCPXnTfSL9p76jXg-G78dnRYHDStEHlXhE3WS1yzLOPBZ742J0O-KV6jrccclhpCJ5RfjzY0Hlzny1XrvjmHXpz0pTthSUOynTDtw5I+8dOPGmc4nx6dKPy34hxGZbDxpue+xX27BguxdH4SKvPhy"
"w2StY9NueC1tcATLAcc9B3jqB8+uuUcN9uHDbXXbcRkOnSnW40r22qBBvhHrPl0rySdKYgWkOEb8+i9ufXrIek+QS68+jPW3YMtaX4vyr0mEhzfVNkn1DU0jwjzg+vPhkdb6hR6nC-QscLcZdgx0Nd"
"ssekt+C4utMOnRMOWHIOwcNevUIW3335abcSz5cMNGDCTQtIhCvC3DhbduXTnlqQQIcOFdOzRsK1yoBX7WzLhyhHGGW92TsMcxjqunYeK49tukobO5SUePDLW0MXtJ+kXz6dt0514yCu+E4rvz6VCU"
"wWPHtn0PHpM+r9tNdJ5VwKZx7Rjvyysk4Wlrkr9RsuEo3bfflY+GeHXYu3Djvzyw5SviEuV6LNuocxjacNsQ2bgkOS8OBjybKdivrLpaVktVMsB7dIS655Pry3xFQlbMuXW+45JKy7PHI358G5ZcrY"
"U69NQRBaNKR5hplbjzz7FId+U68ix6w0CM7QfHbPduo8k0GPEsrYEnW855S5R5Jm8s+Cc62z5R5Sdk5Qr148qdeeqQ1OU2PATESDtifSsWrviDVx0yiPTkXU+OpwLUj0oB2bLm9pU5p2Hk3XGue2Gl"
"cAoqHWvEI79b4lQtJ01prdYchh2jaF41uiZNhhxVdQrXm2uvPp14VXrKnHo+6b4z206O7T0tCUcc79Y6u2HUOOEn3LKEcOMeL7cHSuXHnn2zp15ZLrCkddFwaGDINeb3jTHnlzpKufatebYWfkvLc0"
"3z66Flao8ntXbDAMcsJ0DGss97Wj14ZcZ6S3Vc+gL2iVuGJJBoZaJXPg+2WeR1XLjtpSehdL7dOfOHLbLXqwyV6vyi+eUJ8M0HLDjGko3qpdOc72525QTdNeXG-HHbXropdMeXGGPOnXgfNcDSMYPH"
"enPgnLGnQ69Khy1nOXTDrOWs3J79W4wryxpCmvHl1ceOWHNrlhp0wvnp10nd8uGPLQujnkNA4FhviOwIavlvcuob1htnp12UK7XzROUTHS28+mluFbDx43iXTUW167N1bjrPnlzLafTCgJyTXVTMN1"
"o6xJYjCSXeliXAKBIf-8VQ5gTwByP-DiEBIKMGoSQgmo1pHOnEwfnlFTva--kgOvGNFGcb--q0CESBf--8AAycI2E0IcUGB+upMVGaPJBGwgVBr5ixcIrRbOoXGKX6w1oHZJtDwZbUANSKIS1EYNIU"
"Yn4AuCUKSZCvFyK3KEO4tiUdmMoGUyQWQvoGJDEEQ-IROBdeBPYJGjwjgoEaJ-8XsKoe+1nl6x+chz5Bmkgx5c7vgXnscrgbQTwKsVaQhEwgbeLFDaWD7Fd6ghKXCFIm3v--8AAz0VidIsEmwyTBHT"
"piKhEQwEpkNYsudN+QuDMhf+6sNuFnUqws3---AALNlKLHGqmTk0v-PEWJVguEdTLVHsf8v44FeoGt--85T2P4MVh036H9-2ApSB6CSoX0lZGyBC1iBi5Sf--8cS+ggUg-thnA2S4f2FPTgXPRqrrx"
"RjO7MKSFqKgFhw1tv+2dMkGix4n-DflfE8wUnEmRKs40gJmNEnv+BqzB2FAv2st4SS8GeZGdpaH--+AAcKWUhrfwZc85SWo7zt3hVMHBJ1O-Wnq-6Yt+hLh9xhVhdMc2dRI1vDowACbOYHcuvAkXET"
"11Jokb-5I0tz-aklr4p6kQtLFUoX8s9MdcuMGe-gI1rFL-s0MAjJdzjiTP--8AAtFE+lG6A72ZZH2g7ryJ0YLNCDS1HRSmeKMfGy5RP--+AAZqlG9ezEif+mGrfSnEhz2f9KycFunFXYf--IwksVE8"
"wsSuwAGpP7DgdZcj1GiBIcir6M4DUB---wAD3UyDyWnunMAv-kjpMvBF2rvaAcI6VJ1QskWVN4dFjpR8IRpVBgJ0eDEXnnIZArQF7uhrZ9+7KqHmlcp5B6r-9uG1Z918bHcDg19moAG4c3TM7wlLa5"
"gvzzQqTAqTIiyAcmCmKUwB5MFYnImjv65M9kZb8Fv+ZI3KMjuCYBqhEDRAcZxZruSpSkS0YY+zV-yv-TgrCXengf9ucFqE1CZFO3jYMYYpTwAk7MxJNifQyY5iJHAUSA4cLjk8JDm04xwnEkA5RAKT"
"nVH-y41OQFAD66HSDxJ9BgSg0WBFaGb7UbHwir-qTgMozK4UqFhz0E-Ixf7tbCiUKKdgx9-UBJaDXAgCcCOhqgWAADTGUXhWzkKNenwQ1YXIpETu3fGKiRfQR2Elf-9CYiRymMhiAMx--NzslB-Ykx"
"JYAwYMWJFIlepNT16FgdYRHVjJamQK8UhAFERMNKhfjjheZXNlZ28XHqAnJom0mBbrrVtF2ZUcUKqhpHOBXLsATZDpFCglWZT9LsZ+g-l-9bcyTBoNkvFuEJLKetzqeEOCQpYtA-+7FESLXz-M14iT"
"EpiyJsKMmi3lVTeS4KIM8eU61dciBjcuGPvC6BDHpzZgUEGGkhJn-ra4AwGDzxqOOhEiQB--j1i0gMIqUx8ha1T8IX8l49yx--r2lcCRA6wyKLlVhRuDM1ApaDFAHUNegv9aVERa6aBCtmLBFg56YC"
"mi6DNIKXo4EougDMKhBiQqj-+VKG19RI64dFUQSdTNa8n+HBCiYMPxY1QxBCxho5zYkoe26wIklRznUmnKxmbmJ55hv-5u1TKCYMAki1-+r59FR2cPaMtYjJhkx3DAx3DAGv7cCHO-7eqJaUXtx+Ww"
"aZxCw193yvMQPMR--+mWhz+HeGRXEHYagIjSXGVvjNbvzwNf8tbMIkJQzBsEaaEoXlkQDElnPq-w-8ux0sMCCAbEjKEmqeat-79KOrDOx0q8soqGIrqhT5eVcrHTQ9wmBOU8gloDc8WqUDqD0xBCY5"
"Y0urgAEf--4AB+Ix81cb0YhnkCD2tjk1xmNU1UiDHCc-6M2BwviilDFvH8NQsNPBqikha3+PSW7b+NOIioMgGary0UICfIFXUWL8D1SJwvrrQPLDAdEWFvtVz+SDWgfkVY5Ckx7QQQezEHvXvKf63k"
"zOLaGD2kikEVFFPmC0Mn---AAOrOhmyPw2mCEv--wcOoXBCQKgZhUVwcz0ifwv54QH-+G5zieYYdZncU1BAx3DBxRohanc-zsvTiwwpOS8K1cWdi1RnqnfGRM27YAFb-BJGJBeAGM---wAC46iC4fc"
"xzDlkFDEzcA4sAUS6R+uxm5sQBPhNF+eOAx---gAHkqXIQUo-48AL-m1SnMRVt6USXCrtthTucSN9URHXSRlknIGIhh1YyTNHIaKBr04Uo6NdDRUFC0dUhLKIHEbgdM5wyCh9lNY3T9JgHzh7MxTjK"
"3jN6VOlSXmlHOG+Tqfl0NOFAGIggQjUEyKSsvQ7REVfDCGCJBqFzEzCIykaWg2kYkhCnIpH-95B1aX---gAFpyhoQQUZoBCuBzCgSpX-R-k9u4s+MWKuCsdQND0ISSRlFNaNadWxP4IA488oe3a---"
"wAENaDLIGEEKEgCMU0cnWXDxgrcA8UjJgDa9Q4GkENMxCCYhzQeXMA7NdZrEbBDQKXgPHuOJFCA1DBclYcMKEATDCG+xYUB5tAsYugmSHWgfyA11lTMVVaJuxoBxgW65GiSZmDoqVj49QRCTQhEuv9"
"Jqged2B--dOOOQ5hYf9WgUKUdCLuRQWQHMg+Q8B-6-nkA2P2v-rhGkMIOkbX--+AAXK8oQMF--FGAiLC3ljzM8wrBImOjHlxDEBsMCEGolBEMwrQ0TxFgAUWZxKrYELQchrDhRlEUDnKspGQUaKLIp"
"EWOF3AzOPWkEgukOckBxnO+Ya4QMZH8wNoGbCFCWChHqfoFOOTv4PGdM-9VA8+1PxEseINtSnOuYSJ8RDJKQUHSFbo1EhFqid2Gn---gAGtwGifOw7VJigyKCYpc-+m4YpYVLFk1A2RwJUNiRwEsKC"
"FI9UDRLZYGZTjbAavPATz48PLf-KsCpA0OIiSTcF-xoVpFFwsIWw0ClIuv-+h4UMxPBTmQNVQBeaLBoIP4oO0MI2RE+KMlwgwMQokw8ssBEAzcgYCiyc6ODBJUexhh5sL8vwI4WXJgiY4oGHC1gBwR"
"CHkEf--ZjodUZSm00olNf-T4gaBBDlBsyVFASjAyHIYCPUCSiBTPFRI6ZQAAJAp--o2zQ4OXgm0iJlSwdeDHwjWsCyqYDDMSkC4YjuBEnxC7sR5pDDiwKgIk6C+ahS4bLrBZRiTVEqAeDHjhpKfgxz"
"RR+sWgTv+lWiZAEQAMCMyaMAPwAYqJHoZoKvBqJghFDYsU6olIT-5U4bjDokEiXHfz4Mtdo0YdMW9m3Cgmg5CYMhQx4YRmQPEohQeHUA-yZwwfWBj5YIUmiw55bjgUOldJSJs4OCngItEFBjl+MEoM"
"CZGGQxBCALIgiwc6EjGpwKMEkpcEBPmQQyZReZeKoWyHkohVGKzZkoGXAP-sHqoYdVBB4IyYAIA0ukGgiAOeLmAbSoGQg0qrQvAI0+8TnjC1IAICzp4yXLU3-4uP+rFakWOLJ-1v-aMiLB0LH5sL--"
"9+ZIC0SksOMUKss7G2oRJ7EmbbPBolOCAn0cqW5lhg6jK-+3FtV5wMHTmxARwgeAwyJB86DF0I--4dvK2U3--fjKmjAgzhr4f--xrIxJJBTdcZfLRJljkwQ0FTrxhtEBXkzSiyoz0OU-TDwIczFnRA"
"wGpADwqYUWbpChGVltasDgC7zMh0i5aT4BKOAnRC+5RARA-9zOpBM+qLQK+b-4FLKjPLplceiHWAM4aSLCYsmWOTAZybNgA5YgKJgD6kUFLrmLUYg---ByZY1aQKaACrof-60pEkTpgeeGJFn-KmFP"
"uS4EgHCGosIFtzubEQJUyCdrDQ4eanA+nkB41EVPAwpE9EFzaYc3ImKA0l--9TCiiTcH1hh+3to9rAommukUZUkdDp2dCnISpaVixnC9Klgf-T9PCuqMCWkO96MWaso9exL0SE8rEm9uTEuAjWI60q"
"-HhijAsRHnBn--OiBRCWCJSo24OMSAQyLDtyYoIvYujEBj1420OTSX-8fnAgACZAE5L1JtKDUeViEbYKVsXA9pRwisObDDkR7--9auZFItPZDUUyAmGhEv--6lgifji4czCAxIU6VAJVYYEMFnyQUs"
"KFJr4xERR5RBrThwCZDECIRUUtnpDAoTYdYSLyYoPJl-7ECNJqCNGPJXYduWDMVJkM64MgLcv1yP-nysiaIxJ1kiFgKsooQBx5iHYZAw4--+BdJbUwwaGRYxAaHGlIgsUMZ0MIU+hJAIgAXc-6UCmD"
"lCwhN+cPS2SGNzUH5sOGhYdXFnAp0GcMJCIZaWGltt7f-xLgFI9ieVCS5oYcIHQhcCGSM1RgZgjIyc--xeffUlODCjQo54aIEAWFInUAgIlSn1BtqcgCZQq0LCQfLwkYXJh6QSiImKQIgA22BKhg4E"
"OXG9r937kqFLw6T4s1+dRixjlZalBVcMLxiTib0IcgRJskHPh0Br-1YVUZGkwChUbsSwsOTgRBoGDSeTSBIc6UTCjZQyCEI1xYMdNIQoBeOLBhLU0QHXZhFchQTGEWFPxAxnjGEGim4gdcaU8iswQt"
"8HVg6nu0rtiEdWLQcJQPC0EeD2P--8AAoNKeRwPVQQ6SlqxhCiEKIPNFMuDyor1LmHB-9tAYOMWVGK-80dMpSXVD9JrRbJ+n-sPt4pIkEFNYZouXV8BrAlf-LXPS5pzpmd-w1wV5aR4rmDhEBh8rD1"
"iiMAxhP---AASpth4IMoW+qWK9HlBAetWDYFOhf--4AB6aRJJEpL--stRPbwTo1Q5sc4c2IgIKGdMCA8EZXJMCCPSPjACy-u70Ti14DCgIEsCohI8kCCcmZDqnSFg3VgwemhKOXI+qiq1HhQA8JGDA"
"jcxO4LlRlkjRiGktlU2h3Z12NAGa+6JWRKgmYDF4-1CJK1PQFQTLLIkFlhJJRk0osIiYTGgbbRv9RolhH---AAMDnCNVR2JhDUUPSGAjUOp---gAG+w7Q8MaKCeMoA8eMulyFLCJLHQjRyLH7IZyLh"
"wUGx---gAH1yg2xuYMCYSAkodGQ3lx6QzbXBD9GmoJt63-wxbhJFbjGFkAHRplBT+DPWMsHjjTB25gJAihxAAt4cXNMIHFlAhRRDToRz+jCBGkENkBGTP4ySrwogGusdoqNGHicNiY06l4+yrE3buD"
"VpsBQhdHS1lBZlRHZIaQR1j3OfULCWEIg3AQAF63ET0qCeV9cdS5-I-6oUmIUc+VufJWQDSa+eAlOSQmLHpUwkGjiqMYWxCKOEvnJFUAqJRly4FIzlHRkQdA6THiQswRE4dYIg8Qd6nyk5ppt8mhEr"
"XvF8IsKiNEFYfanOsjk0vcPWQMOf5kcgQ6ceQ4M07GEhWKjn4PiPkf+2IaPSg3P--8AA+f5LiHcPhcPeMY-kHdFKJQLaHChhVCUvGAkiOhJBB-8bJiWGpMEskLArQ5BkzQcIMze0oESlA02LOR5wkq"
"Jgxwo0TrA40cmkCLiAPLEjZu6+bZAg4EANJomIjxY5Y6GhaoFIUpFjBf--2OVHtygRAUMIigkgEVBUF4mcHijQ0hSIQ6IAaYgQrJO0GkgkeeAvGTsgeFwj8IESLwwoOKjQxNKgNPAYf-3IVQgOD0Dp"
"M1twRgEPbmVx7--79oXxAcSoDSQk8jQOUwA6j-zH-7NjJBiBYGKKhiVyqPFCgdIQgMSoDApqzUAiRh2INyCfMWXLjhQQEik3QMN-w6Q2OgEZNFMgPYjlYQE8PLwQD-2kEJhPggApMUAExS4dBplrYn"
"ETgYSBm5QwMIKCkYqQ349YuxEXkLoyxIbAkK8LaU--kqDMVan--+AAW-CCwlEzioxoQcf--nzFx8oojkorRgsMVsRiYcFFWzVBwwYlsoRY8Koa4JKegkRLLR---+AAW54ZA8w2QOyGBWUQUKu7wKIS"
"8v-VsGXhCH8aAfMnJG3BWhEMO1FzYK9IWEJ1KGH3F4t4HOeAXKU3BIVWBJlzIzwKRb9AbDlHhuC-4CZNW8qk9ktcEtQQlHO18IfpxGsoMyHuQAPcg8n--wWueWQaG6txlbnOooz8UgJQvvYpsZKS2N"
"9cGIE1iqMcQBf--u7oA8FJRj8NgUKfhQoqgn0KcGNWFVDxMyUJiWc-xZk4CM--LhqXJf9WGBhX93-9SCSSMEDP1hw5M2UXBFWYpiPSpCRBKKEnBQgSeAviawAYGQIASuZkgUESRFY2DYi2j+0HnBIP"
"KIgb5W2eiERMMOeLSCkKMQQAsWAowI6KE--XsBjMKtAl-y6YKm9b---PkzV0AAgBy5ALMjgUYMZjwtyEJB1BE2TOkhw9MtlUQxIZMAZawIRgkRB+pKPWSk4MBCiSIQUaggoswSVFHoYHIwNWDBFWp8"
"EIHFUpA0EHI1JIcvKAiZpl-aBFJQd-TpwFcYswNOBURY4CMSLRe887--yHMCUxZRojIGhjxt2Al--XAnmJRv-47M9ZtFKc-9olD8TfBsn6BA2raxZxqKJbP+V---DL-65aQ05EdZpnGomA0mnwkZR2"
"Wk2W6HOTCO---wAFAYf-COS0w7+A5u2-58oFRdNCBGQ-EVFHfahxMb-8sHef8jNWfITzzlVh4yNA4jnT5MNPO3EE3stB8QkO3B4v--+AAW2GKO2KWKC5fOUYcLNEvJ4mNd3vfqwggWzbqYdSNvwg3w"
"gASphPHWP8c3+eUs2OH24bWbDDHGi9mSnOUhEVeGt98KAGpz583CmQHPHSqcwABJJWN0w0aEJuikkR0EplGUh-yAQJEjP-itlf9ljP3gQoApjJyn--+AAjqtSK1-mbz2G-L8tQT---AASr0Uv8+YHg"
"AlJSBwYLBs6F-+W7uHX+2LcHJcknAyyyEiO5Lkca-nycpgJnI0pJRQbpi0r27OInAfl2xUQ0dhv-8Og0aRDSYfBeuUmIKXQExKCe1FeA-53jo1RRCkyfZHEVqBSdgxKekDCPUtmOahwGBuG5Y0Kqln"
"gAIBRmEGpySQYJRAOiweGr4MdRkIT6qzTM9wlRKJHYcHqDHKTFAQNlgkOKcciT3Wq2WWsEorA6sIkEE6NJoNwKu4wxI1UBIzEvOSyu3Q0cKQF6hcqoM51lO4XIOGSx52wSgEaruc7GE--65TRSkVZm"
"InGwZWt5TAoTkIuwBFAP-568BpT---AATlhh1+XIkvC-jJ5PJviJNjiQmJggkhJBr--TSRl79olys6SJDNORxlLGQYOlzOWphIUIj2opVWwxyjK530SFacCIP8L---AALUPicmNC6DXLhKZ1b-+7cM"
"4vbYhHCOg8BJG80MGIXkRwDXTeWoUSqMFEHFfxbVBui0mshUprQmFv--8ABKlx+wOVH-OScMbSSEO6cSlOvrf9V1VJ-SWIqHnxAwXcQKoolKOSjHKRXB+Nw5WDEeC2FxKgKTZlA930N4i-EycAY8JM"
"pWEKYAkgkPCThGzo0Ry0hD+cREEt---4ABftgB66DGaAzJ4SQbz5nZjQ5ziJQAgqhwKbdjOaaFQDRYW5ENbA8cc5ktI0uZ-h4hrJ3SJhBBSCoS0YGRhgYgiqCQ7UG4DDyHDahBE7OOoNBLC-4Ry0m6"
"coGcuNlPKzCEjmUnkh5xwOmoVINgFCOipZ84pPDSZOVjR0i0pX-iMD1kQgPgnRvouRmAAuydMYkwg8lSOP4JQlivhRhwb+p0jymKBLSqiVvhTo3BpLgJBUvXzkyDVxNY3a7Sul+aXIrfgeyBV5EIae"
"XQFkCQASE5hk4ZCgoODXEIQOJfaPKIDMI0Q4DBxWMsjYvAalTYBOOVGnVU3IjlMXwDVHhlSoMCfjFsgNnNxMobGU7x5Lqh6daGNwg---8AArEsbS-Kj5SiRg2NHtDISjwlgSi5ws6Iyb-r5VhL+Wqm"
"EOsV---gAG3-lzBBx2A-xBgv94GfAczMI9dj9MGoTa9pZMEAKWAR-2qczUcpwxSUz8aJoFvLQ1I3quPRpMCwUw4iLNCHQNk6NrqW0hSAF5DMSANQWCnv-367TrBgEEDWQbxGN4M2ytgrV8LI4l7YqA"
"oAw7FNkwlEOJBhwYKtDDGDY0iBECM0tG2zgxDLzg0yuMmAy8QMMLGtEZGGo8ggbGogDEpnaZSHAixTU-1UEcOnRhpMedi1BUcPZlkipgye4w-jVgWDk4Y6eapoUCRif-k17w0iOUYE66JJVC4KWDMq"
"w4kkoJdDYuY2JhElGtkC2c570KoVQUoMP0yoz-+xfY1A0RHzsqoUlocowuBgNctDgDHLfJBgVEQNERYMHIKEKICOI1YZ-iUqQzGBCksqlfnnmbCGkZPWJg91K9StIZW8wZi2szG---wAC6Wg4Qz9IA"
"nw0mT9OgnB5Q6nl3NyYtPJRQuZhDhsaKUAVLYQyEI0NBhNWJgFwkORg847sFVyInTxEghjETD4WkbaMbVRBSijnxh4VjszxQkoSEZSelmvedqhl1qECd9BhnoK-fRKny4Sa1qEYm7e--BiHJRFfKTq"
"wlJdICQ00PujZPodiXCCK-8hOo-OwIiQn--+AAer+HIenNJaP--4cxn5B+B--3zlRH+PGcR4UvV1O1DEz4P37LPqXRJEIBcLRK9o4LHyQ2eKLA+OfCyHlIEBTiIBydTlV4xoTa0EASBU7t6R-S-+22"
"nlSvZYdjPC1h20w0v5pMB0nOIc5+958AeSgrEgLAMHvKKAvaKlH---AAO1IkEwhiYygV4c4ADEId0aKCV3Yhm02-7mAlGXzs8YbOIkLgrSo4ArylLwf--8AAx0SHMCnYAFMDzfRCF6k2As8AF2H-mh"
"j2P5UxWg9WfEVO9c4L---AAK-aANHjtNHwmP--8AA00op7YOg1jJQ4uF-N-wYlvUKhK4kgcIWV1RVzlHjlvphCBDl4bARfJbnKIMmHGw04ZRgMghJfE7QmJAa-FOL4BslT7JCzYQyACl1dGO+Fkbxb"
"LDLQYN5ihlSCpyAQk8zzWMUGKYwzdD--81D3mKhIXmOLbOwrCCTL5JMj---AALdCgISCo0RKusVM33i3EM6y5pCpnOiPElGCBzASUnTYUKwlDlmoITCVwKxB1KbSsA4I8A8ZmkB-sdUxFTwslYq9pv"
"c0BNrqA5bhFhaUyspWhkrFn2LJzxrZsfxBUUP--6-uIGIeWqpgGtVPHmeQzWq6w5oZxNqAKIMG+wgw0rbgCUxc2Ocuyfq-jjZbpEcKmJDEPQpAk---4ABytrssQQJH-PYO41IRb6Z1LaFKxJCsUC5j"
"0YfyZA602cXUetTAwoh0BGAFg-bOS2b6f6HmC6DDH--+AAnix0J8Z5iJVnQygROURPzXhvYOcOSIMfccwO3--32bxXmgrBIGQM+viti7awH+lk4mCNm2yGXsShUJSIOOiQpk5FT9E3rH5khLRK0BHq"
"hZ4BJrxftB0GDFXOxqNxhp3WiCMZpyJNphhy2UuaCEjsHtOfK---wADSWoywMRbCiRVKXBYIrOxojECkvaeSfOElKJEnh-oyCGDyT5So5MsGRhxwVyh+GzGGanCRz8BdAsNgD-6LJ0pqV3wpS8EZqC"
"sBo+QEG6Chh6SswvMFRrNiVFIRDC7m-GsyABPleetzJDnWc3D8f3Jhlnd7BxwCmKRCzhXISwkBgSG4LWrVNbAU9zTMRKSQRPg-nrvzDqWasZIwx5BYyfFj45kAMRYY6KqHMlUwf-NrlsAvQZkBk1J1"
"FQetIc0HCnut4LMAiAHM-wlt8GqLAMJgHhvEvBi-EFAO--82IhhPWyGpwSRKWeOhCSI5gdh0ywwKkm3yqZN98VhZAAVpVYgIS3uQkYdJVp7lR5xj1KOCltIlS9CMv-wospK0x8dS5EspYshUKvjDCc"
"JOy4-AriLgWCrQ5Vo46LAB0teRFAKO-AoFTAjHUNYDhMQgpZ-wYxqpB0IhYdhwg4IWAa5IqPKUAjFfYakGByUAQKok9AqVBGuFw2R9w4jScMSgDLBMC4wmFqRKBPkFpnK+UqpjLpjOhnI6LxN5Wm90"
"O4bKGSAlQEn61k3gFFwhxVIe4gLsGIxqxNDrFZhAxgH70182CcZJiTUOMQzESCMVG6joYTYeSgY8GwyJPHRXsJVZqq5EcOGoixC--hThcQUgg5qF6JwLBQPtmUBl4WJ22HZPnxBMATxxhfC18NoplS"
"fgKgwKHF--2OAmrSjSRYoWiEeTsnQwrxAgWh7ScfkurOzg5wgNQuUgAC8LROAcTEM31DBOqJOCMkiBtABJODSomGTECjoUd2YwsBAPKyLfymYNLIDXRgo8G5fIOhqA8qxanLLCQR6eDYkc1EHihxfj"
"bUpCGUzOuGD5cZk19obM8tFf14AC+4gaPJATMhTJ+CADThcgiRAtpPFq59-04jyYKAA-Qj0XDjIToP8ri2gBkEQlOADH-vBZ8IkxXQDKFwuPGgc9mEgmlFgCK6Y3xEjljQ1KHLhmdA6zUlKSFqXguL"
"POFE6PGDGGT6hedrH88mRWG9mNPVLJSUhUUOHHf9nB-OXVuY6wqcB1DiehBpEwIrCXtcgZCac1kykA7DPMsvCS7FwGYQp42zPsaygZRgIsRJCTmMiGU1p4hkNyAxM3HuljFLG3CEFu-fsJ6arBAaUa"
"dWKix0EwA9jIiBqoLjyDAaKtT5xYVqQd0OhpZgfthHFrITL0VwfImhH9DDCFf-5m8cOmAY2KQ7MvFoJRKTAkE8IS1S789X+15ZgwTClHIuPGTWE8i8E9IfGsPLIhH-6+c9kfNKP-vYXgZy7IzYPAY5"
"+UZQaUhJfPd46EWS-1g0SEarilwIAKOyz+4Wc-GwDOCGQnv2UW6tEEXQ8IoEFrYvvQYtFBCYDLFAn-q6vmIqxCf-NpzQ1ELICggbZEsoPYPAhmdY1h1mvFOHU0sPMHzhM-WC3QkXJNEyECeMF00Czb"
"mIju0zxsdEj4CnkEykub4QcTpLqsHhyWIcMGHFjyoaZNLdLKySooMYwA5mfpRNU9KBIhsGSG3QWwO36eV+HUTCMBgJqtEw0RD5y3PjDZAKlnQQg0SjipxRGNDEJEZc5Ow30AOiV2ydQitvgbU6G72U"
"HwnrFy-dHf-mfw5QhXTOZpNQf2wosw4IM1o36CkdTzpc6UEU8o9J0A4oEkQuDGVxbfr2EtEhh2kY9Umi4QRMcSQiwY+GLtHRaa+1uk9L-lZvB7iIqwOw-8qvMcFOEakAk6DQXALodAHUVJIkXcM00N"
"NGTQGkNNjzuIG2obbf9eWHlAIONHRkw2DILhWGUEow8MJ26ZiECRYRAX-Utjk2UdHUYowBWPi0665DWwpgUSN-d2hR0FnQP--g8iFEvgoyOnl1NLH+7DCPL4OMBJoIKOFpmtey6s0gNOiadMJVjor-"
"34YQYQMxmcgpwEuiOIzrgZeXDiehEA4wRkMCjd5JoFjSXvBpjVCW+jrm0CHSrBEGIMFS5KFItC7i2T0heS4ACIOIJsE4Lg+KCdamVIkp6Ko2D3MPGDcBa6oYmeUaMssIFZDdEBjIIPBRNBJjRmRaxO"
"8NAHoQxz0JVCSkkXBMRidKaa13PQek--mx3-t1UAAlQ5FGAGlQQdrCCg82WpxDoXSTsyyFEzwJwyQQdHOhdAWKymVDXwFUEFqljqEQt4Afs6uvJtBTFS0Z+fKvzMxo1APDPxEEADA5Qri4xld8JEFB"
"fwsJVgKIAlAV5BEB3YaLqRQQaO+cJQAKyZCIg1aZtAw6KHeCWSxE0kjyIYLhBARFkigZYbq0hg0NTHXAYEyjfemMcFEghQf3xe+1cpHVCE1jAU4VZvvqQpSffaZ5zodQsFE0ksw2ap1xYai-xYSDFV"
"MbbxZYNNa9baBCwxinkJ0Ub-GjBPgvBALQaoni0cnzOSIpFMcHLmgiH-zKysaFjriILLWwscIZRDD-rUZMH-G4odbsqIFeYWXrj1wqQDpocs2lnPmZmRXYyCVqkzccBbASDCpwUtPKSgBceW79kGaE"
"io2McmAsREEkgEqFgl1OwXyZeGzlRdwCgNPBii-QggYIesJbAiVK8lGiVxb4O7lDJiZq5sBmDz5XIWAJbXDHjQG9RGc5BBDkKOOKCBoMsTrEwApnWwIkXBY0OqbDbyHTMmKMLJCEWMpG1hy6DQRFoQ"
"155wLQEFHFsAU1qYDMNeCNDwkCtlMoKlZ4aBBLDCKDgpKbGSX-q3JT0H5UNDWirYDMcJw0QBDN1dESKnaJ03bvlctBECEi2PDwAY63E0RIQD-7sIQhLJNH8HI--4ckUWHpA+DISZxVjApsT9WjZgJ4"
"IyUjmDRXbaQtztP+4JJlgTHNgbIe9HlDhBPgmgikDvYiU--t6lEyCDpL+CEihULRsjw1AXKsgh89B6RuFEDVTKcA78EkAIsxt16ewOQjKQ281MGikIUH5hCnruFDKzwVCIGDSo52momBIvBKFxge9E"
"oeGLnm5hpgyRuoApMPerA-1Q7uDGCScKifFiiB9mlMm-pQRvCh8GpP6VVIeXhQdqUfwnUmehES5qW-BZM-U+0LyIiB5vhAYvqWA4MX-dLLuk1VjYxBEYhDdoNirbSmoHP1B8-+IlMJLFsn4P841WU0"
"YOihAOuxFXROo1lSsRpEiMH2pzrsoPDFGnyjvcyQiBpYUNEeb7MZedLdjbXWOsDF2bHuGyYIkXtMIRCyKF30HiPeOirZDWBvBdyO5dpAeD5e7ZWWvyv--8AAsAeQUSdAF0Q4vyAlRYL2Wsc4msyqQN"
"R6OFQk3RM9WX0F7BYml-4E9fcEJ-MnSuh4Ma+5cE-ZCwn4VSh--dY3--k+RNS8bL9Q8Zkj-Cc9xOnsJJ8Styif-9HoOvyFyA40vHDq--4HJf9Cgf81Jaul+G7AZZ+Bym2FvfwPh4--+f2j9qBpKQYh"
"4ZA34nIKpI+Jkzbu97E5d9M06HKvgBZpUC5-8S+5LL4f-w95wdf4DKG9ob9RmimU6D-G-RYTWlQxr3rfgEYCcxYM76AgxlRrPiX73Rke02sUiyHgc5GrHv7zjhFS+rP-ft1slsk3KSjvE9NgtXMGTZ"
"FO8QGND5SyQaLoaM-8n3c5B9mc5HlcAgx2X26IbY+5hgn7kqI-ZQ+SPK46oO4tNVMzUQn4bwGAl0iFd+-4ColJ-LDO2U4ZPUmcUk2So5muN7BHzcVMLlFEuPsggX9OPB-8LmuioWitTn5hHjaD4tf8"
"Tenvmdpi83fpfBIgo0h4T5uuKCf-RuiyT-IQD8r4OT6+CzEWhksx4M+1q2Rs5k44nCvYHce8jrSEYvVHykJnJx90--O5JxI8i8CS68ZIPkc35SRofj-OkxSjrobWVA76ssEixIM5lYmxTSHB089Tf8"
"nj7PCw2wfF8vvCuIlsktzQdzDyH-H-fcITK4Q9-I0zfYvt5K3TUFpGXc9MAq0p2kbmsHz1NT6CT+kkfv8U0CZI5pOG21jfTWHrEOi0sL4Trl5-7uY6P35f2uMkfK12iAbPdZgn6-YFBq8ziPz2Qyh7"
"WbnyKCXQTfHMOygoVl5r8P4pR53KvKHOJin6Nlp+7c2+RkShBdgK+fV-AxFTTNIbUB2vzP-i98iuYXzdmHDNVOctwLnHV1+e+Cohr06XPG-h7ltkNtksO6-vBcY2t7iZkZkmjVkXR82bTsoN6LoEXW"
"uiSHipS3Amysb-h3ivXL9j-4-hCW8hMVyCBx4ToYLwP-25iWBel0oA4BpPb9ql+aTSauGhQFVgJ9HkIkbPZyT+doqa1-Rco5GoUtDFx3h5qsAQBuj8eCr7k1EkSG5pYZH7yIwWY-o4C9-X5jhkMwF1"
"nBzld3X-8uFdjDhYHrvrmSviCEt9fO6WYndffYQNpJTwk96TWN8bl8l2U8KxiO0edwVbRqO+iz4SFfT8zwRLwKMpoDdIftmR8jcuz8R8LqdIKnX7x2goV1FicEGuf97TiRjy9q+48m6nM93DgjJT2U"
"1Ttj9igN2rcqGR5gNkO0ttb-pSO2jJRZO8AA9LI4b8R9JDhRwMQYUBOY2zJOPjy7XiYSRrzMg6toG1UbS1-U8AF-vY5+ciiEYvFCA3mxPJb3dlQhht2OHI--I6e3U-+D-+rNpNDx53knS7OahJpZjP"
"eFqLiRlWgjmT4-wMjspoGkg0tr+5zZUIHstQ1ruv6HHec8c+z5Uuy9ZPy1nONqPWf08AfrXtF+PKiskaFWu1+p7ELkgqazyGPoz2U+RN-T5QWHr6PxYyBajslP+OTV3plemIWntRIaid+4h-M3yKZK"
"Mq74Nif-7vY3bHVhmgVpnr8WqvFHq7SohEon863CAB1XH9F-tY0NyW14+cDnMeKWJP8lqiwACwxJOGHqvdCfTf7lnTkhxyxnl2VjaL+VSf14Sdk1VvY-t82rDmuJnPmzU9VJT00hua2Z2umN5vPceM"
"8wFNCqg5vB2E1PzdxEZUbvx0wOC-+H7VX-44nQkGE-DgsM7H4alrk2Ce-Y6RYtaXg7-4n+7KYdbATmvqZQ2JJxLrJhxAZic-IA0Hf-xSDSxUflMelK+YFyTfBeiB8pESqZWkfJ2nJ-xqrDD4c0gMol"
"p4erqyW2o9SmwmUnY0jJdonUELPaSUqDoo2E+54Md9Luo5664R54U8cqBy5N7Vl8vwKM3PKbY8cK2JZEiAF7L2Oa7xaNBSnl7WdLmvQ9vDfK+waUUsG+UfGMX9fdQkYJwVQGiZVPIqeK8nKbF4IP5P"
"OIRK-XGB--8GXj3rTfS2xrLwfep4OZFaOUG5K8gRP+GMY2gg-4W5xW036JXbOBZ6OhTibjAnBaVVSQS7r-8PHR--xawQcvKyGOjGxOyInjloktRCcFP2l9FV8B-chKpEMQHAriTllkruA4fL2U4nkl"
"-vfCtKqu-5f86IwlkJVE4xkSye7gExiot143kuqAQ9oT9vHFGUSS3oHgznT1q0Tm8QJvTCP-Fm440taK0aScZTXb5IgV5OKO2EU05M3JZGsfWn-0rO-IcqKVyyn59iV26FXhOUnszgKcpZhko34Wbr"
"5UfPf4GRD-ZSpnxGKQOnzVB-NbylDK5VnmzqUMKGhIcDDRgRle84+cs4cuJ-wtUXuQ3-08NmxngIBH52z-XGmQ0qmgoHo-DhQWF82gGdnM5IcOKM09J8zprX8udkOnx-21BbJgX3CabjH8yn-1sMnf"
"4fHCRE3xATAcpX6BaK3VZ-oPdxjQWGZqmy4AhUJfWusD01GiCuqBi6J-rbNNh+WNfU22vyAa4C3Sx9pr-n1w9D81l0O8VgCWwNSIsZ8S1YAhthKYS-lwvuN0cxAYfohTT9OliPiYoJsj4f+Q70bw3z"
"DH8ngtNOeJWzTZdgue6pjvt914NLyhjqzLhjKrWuIM3t0SPmHp1VEs9rjy-6n-GgoBB7T1jjRJG8LYG-62sxwiZpZFn3aEKp92BEBAk0XHABIY4TwCLiIP4P7phH9wxwAkM+XysJ-vz-BlgWJ4IzBf"
"Vcl0ewkZ0HmqVOsoFhkkaE5lfvuekP8HmemdA5iSxR9W3ArwxL-GhF8qAd2EP42Uvv6PD7Yo56Cm8F26ab-chOuQiv-+zRKKjU59nSrUp0PKFoaI-uf7bHgcCj-nc7t9HfjnDuc-hXWCwTIU0hrJZQ"
"7S1R+scI5toQurMVCsv0aJfX1MZ6XQAq07c-CBKKMEyX2RyExRIBqMIKqujBXKaoddGZpl0Ai5r9afJnB8FPlujhw0OBqUV3w0z5c+mC8uZ1PJuZXxvgjdspcj2DnjELbJUeuJsl6705cOfBkr1Ht2"
"y443eebXxx00WeaLl1z4VxauF9tUF+Wrz45Vp2LA8QHFc3pyVu259uXOsOOEz453jrhC2+-PlanKeDdqhwDHKbpKlG3xPDHhy5kT89kFufPHLlryDK8LUbrXifRozpEIa89Q264cGpAH2XiV9jthuO"
"gy16PtkZgfXTrtw2y6culocuOkB5dupCnbiXSMZXxtwS7Da+EDx4V10jsOvB9BeM+uwpxy59Y69uCdUlyv1SmPN9ab9OHLeFT7dNOh8MG4T59u2bZV0ss6BsW+HKI9MeN0ljDr0nPOT8F61gOelLYv"
"jr0qfPnZEykvDrzx6cOmotl1KGzWj0d3qVRtY5cqc+vDRYhckyenTrnOGHHEV10YFhbniVqRbmsb2bcx6lfGV8Q7dpEirGsJSe6KgyjXUjS88KnQtgioUeYojQmmZXbBDPBAsR0wJjFMqlEK3yzpkh"
"cWCBclixUshoZbYho7EypsfWaewB4aERtrlhsTbNFWN6Vjme6GCGaESR0JnU6Er7ZoXlFEuiJ8zRkOEFyWS0RNlbCaQNlbpK5H0BgjsrkHBNGANwoFqFYywcAoI3UQELBNA+Op8qKJq7WtkGOpxZra"
"GOc4i7TUPI+uMhaqmvuLTRVbPTIem-Bu2Z9MmHns9q4Htyjx6VAefEYXK02ccNwO++enTpYbBypo8uOVeqUpx6SruvZJ5UuPbfd7BpfC0d9Mhx44tXgfPfPtrzfjPUtumi8mXWPDCGrwqPblGI2Pnw"
"4Fst+m5634YMRcOx9tOPanK98Nta8CxjEdc78+GfHfl2W-Socbbwzrh2qac+e+VuR4T4506UhSHGV2jNcMeS0TlpmOkOgUafNa9HDPpCaUHDmHUz44mlMkjaRZ1rO3LfDPXeUEJi7BQZyxwxRC2534"
"2DE1Tlixbp02y7dV48D7Fk2FNNsuocallj2XnIBi+HMd8Nx4ac6WrkR7h214a4BnPOmeFsKKnTKe1cEOSjnKnLjrrB49NeeaLyzOmx8s44Do7wbhV+HV4jheWrc8W4VtxWuN+vHHDfrrpGvJd+F524"
"dT1y4I-LaM1oWi9dbZLk+soacY5x7XFRzklqnt2mHU9Ob79jJm3rkXFanZAJg5Wsgpn0rNMFqKcH2wQ687yjZNo7citXBYnMuY0Tlbjzx6ypt1jr26a5cMs+VAvEOSabPp1W9eHHA62480wwkvWWev"
"TDdSETGmlsz4424xd900q+gG0eD5xDpDrE3hwgi3Cl+ga89qaT6jnq-PtnDKQM3HKGzq9JAF3u+i575Z25b9YhKU+fQeeXOOelMMydrsvHDlLr1z4YWvhTQ89V4Pjta-Y9+ktZtjJFxHpuqw5uOmlM"
"LdeluNOvbnuwQ0358Mx3DgPDeEMsuGN+jFyqXLqacM8dQya5nvp0C+M+vDO+99h574dOUaljjgdde24kF+WeMOjE0k6IdN+bge44byVucNOTTQ4EWfDTXpPlCHFNhLrXNa68+PKHKMctt3yzHGHNI1"
"0eCpiO8OiHGtRCxdtsdMMew3tw56K+WWtUosZpJ26a8L67Nzuh0rj2Drx0oNcppn2jw5OerlRKdetmHj1yR8qNtfWm0NlhpWUnfnZN5LspF26C4ZacuNYcQ4QlbqF586Qk-HBLa365XMT58ExuzLAt"
"b6tprxqmGcZbcNo7M++FbbuWfWnCWG+MK49Lcs+3TknOfGXVOGevFXHZ+teR9MMo7yWHSGW+1mGs48b684onPXpx3ymV9IX6T4MwYtfQMeiXiOh9XWG5J0pDY8IdEjnxyqz42xJNLQRfuJM1b33FwF"
"EwD6PFZ4g+spGUTUG3y+IBNZrKVLteAzugM5FZ8WIFYFdiapTzcTFz+vxD+uchGjxmPA--xIHLlc5N5rCLDS+kg+3Gn864lHKv+dFRhMpDwAhBI55YRwdTFwA7gX-6WqoUEnw4iEfvLv1beCVynVuF"
"khY3ex-iUY1o6sAgpHIVeNB3Dpxm+Af1zhgSwvPn2EnEilW9C2USBfIGQAgmcsLGjaJsdho4H6m3QHzdqDkeLCsx5uqvUygZPrR3DGZtqO+2c0klZSYSsNw09gJW3o0CWVoaOfmXb4HO5ISGilJiKh"
"vsYN1JGqviaA7JtimDVxLF0k-IkoWNJbk3q1sipy15luamp+RjXNrxcHY0kW5nRwq862mBP2P--dgG91mDYAoZ4ieqU+d+tuydrogm0yYNwiH+pmO1+E4vXAkUwBcXgXP-+rMSESlBEfdAiR8NPw1a"
"9iLA1eWpNMIhf2fGs5lasnyeKwtucPD09UeXdD0gAhK-ZsmaExDlf--P1YCdbCjWzRDYjuV8Ev8bJkWCOKuFCHDEo--1wrAPlbfS-dSh7uxm---Bsy0nsSEpD6NOmjC8b8G-MjcCq5tWPXVgp0uFO0"
"Wwawm7xxcXTFhV5efyV+qJF1Gm78jNX68vrZ4543JZMHpMZIF2yVxjkSOuVy7hxmX9EICg3ZcxS2H+DobCk3B0E7XhWAxmQm4796QJ0Y97Og0AU7g5+XZirpX28E1AsPnSVy2JL4QjDjxsJBxKBTFu"
"CdTmrBYuDnG1PHnre0dVaMBLmEc-ZuwEh2zNGCgtauNx69MPN2okVMYOXTv+rDFI+MsmcQrzLOmPTwtH-wLckYXQUDFuyMKMU0kqakm8C8kIIiBPOjAmNABUFHHGBkDDbsGoU+Btx4EMDCuV7c-GQq"
"2MSRrDUqFI2OkeXGiDZ5tHRdGbLBmMnGTIEUYqwkVEgAZ+DjBuGuQppjd42WXr4gPg262vGTirfCEKxoqL45SWcrE8iccNXy1AS8bUd+ppMUqKqqs0jJqxEo3GfRoGk2IO-vw7bg5NUrGGxLBgJUaN"
"IQIFQ0FDiYmQY0I82JzpSNw51mfKtP+VALhJ4NFTXChjdm-HTJr-70C9ij9eylV4x9f3UTJD4aFK0JBI+nT8ThwMTcmUAAasK59zAPIA9Tf52NLCG0M6cmZzixBn+yrWQx-GHB3-5UqRzKUPm4sQCV"
"Qk4ABVJRg9YRv96WIC0nNll5np7EKZCzFuTQD4BLCxTinIkxl5WK6dSKZPV8C5iV45ZEsby3dYVeWyyDQHoAahyILGAhuTAIWEDUEO+aiH76KNELwaJeRw4PMZ5DGT4cXcUX-Pzt020kKO6eQQvBbG"
"Ib4z140JTwS--1oaefn-b0IAmFlkjBohHGXM3MywnCxQWLHl0ie9WK4GIL1OEHNCwEQ2L48FrVQdTWuHJZDHvQ+MBttGrTQWPXYOElRDU1IldkemRbkNWp7+7hrgZPj7saoJRz57--fuwE9AOJeHED"
"8fFpUNDNoxo90mJDDyBGSlokZ8bHHcE4KgRMMCDnS2RaLRE3OhYXI4tO7aXzKnPvzS8LNMJlGte5iEJyMqjERXXwZ56IVLiZyygxcdPujoPRV8c2V4U-loN3Cgc23zKIkQgMkjMPtvJA2TdX+7hoSZ"
"F0Q8NSnmNxPcu5qJQO5R4vmFdZfpIRmW+NTTFqQj6UE65XSlhkQLVxUcJZOUw8g5FxQZR+DeI+ZOiRWlKcKrHKjeUilSCCAYv0qgVg7Vi5QxeZKkbKdIOOFRR8j-xsIMstqWay0aPrzWOWt0eJiSkq"
"E8rzPIHjijIwZI+koAPVw4GPiiDMsTxRMJDx0qNM3tg8A--16IaQDFP42dmJV1f5BnOdqcpGrImrHxR4o5DcO2+HIoxU-mBlLDTEdAswEWjNqRF1camrZopCffux5OQAF7FKAewGFUjv-w7vTOkWtC"
"alZpkIhIGEtJcmxjk0mMYov-+nin75Ri12GhokQxASG9Ln4p1-4ubqGDIKU0qJ7AN2oMraf9SKiNGVa-Plm1Ql-8FjWxEssgBllShELpehhIL9X+9nmuIs3ztGeRTYwNL0VEWRAlDI8HP3LsPkciKW"
"iJENAmgYWihVn6OSy9BFnIlwUC1o04rahHfeRS8+Ld0wSfPQ8LLAhhwp-1eHKjUCAulLpEfaw5OzMFFe3bOSYIsuBwRSbcfEtUFJZnciejDAbpzJcQjJFRQNKxQeLGMr4tVuKRoxTsLC5AgQE8qT4N"
"mhgHG-gTDMC2DG10NFh58GuqHVxAvHJ3NktZKx7ZJesg19hrknTY3COuJdT6xwFWF857e29HLWAqbgkC4FR9BODseBQjR04bwyB-lsqDdRMSY-p3We9SCNlsATSYZVEYSVJw6bPpvChjXz7pjobImk"
"iYhHZkNFF5dfECFgyp5mWgOW-yrexIXfYwc3JF5SWzn2dWTMRkvbavYci+jXjkM0-ejJlL7WmjeAUev8ECj1NnA57w5GS0m0fs-+DLbAalElDQGPgMOmApY0gm-2IVE4u0H9zXmLcfK2klbbqK3iWx"
"4-NX3ghDCHK3qHh09VFJM4Tb1WexETOQmtdGkeV5qs93i3hxUJJgRcuuiHBojWZe9aSACfk+MxyDI2PPxGW0c26mVrKjURmk1kJGFoQsGpEidUcEFfw6tKygNVKjKiLu7KmdQDKqKqTUqwOP3H+lB2"
"smxGw0G-p0pM2uhTSgegjp12J-+dXu1CoLnnSEaLCPRwaChVAShunH9m8JiRAgMV298kwL8rSlCmXUrkIsAVoZVplYR+eURiFzbqnUlRr35BInkY2MAH0BzayIh++iAFxBnIKImrbFveragDr7EmnE"
"nhI64gC61IxUQ7tTjJoMqFR3QxBhqfIxjNoAF2TYEhLCV16sykGxmb7UTaquCVahaOUSgyFTmfgY4-O2sXYv002ZjJUVjV-iZSIiJVxVi6EBMNW6EL1qpD+FxqHmLPDSIIPQN5ftIf9NSRCA2Rcrio"
"cr--4efysL1nnkK7+mu597Lrf-TYqZOYEbhjKpR6rn-gRNpCVoea1gRLfTpQsnrMq6PwKd0gKRfLwyNxTMOMjRqkvQ5fAQv4peTtYI-ZkI9WHhxAAufrTwJNSvD-LPW7XR4qDKM-C6eE-bDjZ7+VOz"
"tIRK3OD7FCfyaub2Tg9jklZ3NRuTGFWVa3-l9GylteZUyosr--+vSsT+lk5X0YYbXQk6vm-RyfA05PACHU6yUqQTZ9GWGqJwouXjgLaGrgm7piUDTQyLN0+Cz-slu0NLn1+u29uxZa8duhPmmTABDR"
"Zx8iEMBo1i06XQx1EpER78eesP-hVNgSkFSxGGPxQ8uskZLwpa9jVECxgRcO1oYGpEjIqNxcoLJi-za+TjDDfESBF6kPoMWEKR7wepQbx0NAApQykFg6oOGnQB8Pgf8iAUSBkwfi0jzh3T0oS+pOi5"
"URDtMK9d4SdHd7nYx2BkncjAlYegnphu1HJpYfKwpNRYhy7qHXxFGwPRB0vJojxqJS8DQFCVZujyVdFrYYjbMVxIYEPDTLVgikTzJONZJHkfE1ha9PnjBCWfSNDD2L4jEwZPRg1n-lUcAViotydKHq"
"4u4KkbsnFJTaUNr2aCJAxJ9MFJIpAAPokh0RBPT4GyawjOGANLb9KNsDxZGD+PKG0hloLFrv+LSSC8NAwac07TCGYxyWDOAih+wULz6NwvjVkcbXqwCU+ESqxAwVPQEAMSFhE2KOVMEGxs+UpS2jOG"
"xcyvkkZpIyHSk6AgUT09Mj20ZQuTPZwaOiRrrQWBHS5eaHtlSrF0rApFKoNWVh2K1Kel08ZUp2iz-8WTNLAHZwJtlLHBGMTGY-qUC9EboosUNOEV8vA6tzKjSSZEzTGjosMK-z-wItzYwWWPS7svMM"
"ad+yj3jBAPI+eVp5E+Gsjm4cgCI-Qo8BeoSQ6CaOazGMYIJbHiLqeRpqK3YSzIWWeqUG-dgKas-+dkaxgwdic+0buIGJVyajvz7SBFPf-SjAPvI2BSvBIGWaBoJ3IERMWnVHimAnlocNPTK00PiTx6"
"BmJb+NLBUA8B0ZnJhmDtiFoxc+pLqDMAgfq4CSyNI9UG4piorx78NJiX+YOpnIFkpImykqLBr3EUtv4P--y4poqcR5FAfx5+zmVxQrZQRSWCD00dDEa00RaGagrf5NYsNySOQGkCJ4rDKleIKDgonC"
"FUYIQiczLBNZiCMa8jLuLlRrqOB0bQvhQo+ZYxSMLpx5w4axAhwWw+VF6I05MCItkxso+r8QTFQjYgEdDAsVDSAlwLAj6FEboqb-jzNw8pNLa0scTSHKNpAuP8aYIS6JT-69EgQlYkVAFStQ+OPrl4"
"hMRq9ZZKZ1SlhBRCFWnD0GkUxp5ESGxIu2blJziTen0Y8LRgu9fMSDoEmHkPJoBFFGhE4+bH24ZkwhYVjt182QJcLUMRAujo4CkQXwtHKoGKRc7ep4c6UYxM6CKOY6nJf-6tu2cgEAYyemHQ66EodK"
"Ihno+DVJUh9pIRruZ8bGpAE5SGF6gxJSagy5pRZeFpIBRQnxKQY-g59CogC5FLRRI3AgljoXxgh9MpdKM1VytQGS7f8GJpJK09GiKosg2BshwFFSbAcymlKbTsEe+jP-+Vo5aGXNsFo8BHyEOx4J3M"
"fhw8hqSUP-8GSYfotXj3YceCmJYFhMuOMsnreufXU7MMYtqDi17CBiw2JYkkQIFBEZya-1ovzNsmE0osIJfSbkPVAFcuakIC-dBIgVDUcKvOQX-4U2PZiKirl--s4asBYOicjhYmAUQH0tL--hYSwM"
"W6sKpLXf8DRYVkwhcpBQ8MGzaORMQFLLaFx52M4gYtPWAkI9WQqtWq1yxinMYgoDvcQcwLg88VuTQCfQs8TnppNIoS8RJYWbfR5eYFuIO6i66olXU1hMVUOKOJzq3cGnJOx7Fhv-39sucbgcigv2Y8"
"60gQEYItKNOAMLtPSMM8uX4XHNjGhNTqYbCBNqXJeS-DykRZvQf3bSK16OAazRcLcPnkxuRZdNFjlpPyv9jPQvYQf-r4v-hamBjxTw-fRA43HNJI2xU+Viv-9Dwujby4P0IgAkgBcJHsPOxHBkJNgp"
"jFNhchhn6ki5q8JIT+F2-1dsOTmnLdgyFRDLXN3xJ0Iq6EMXJgD8zTixynO6UN--yqMFIEIyNCV3I4mPtquGyCamE6P7NgcJSaaiOxKeXEMDRi2UF3AKIZiJKSsTpHgaIRAyLUzUQFq1OMTiACbSTE"
"ORMBZTsg3TGJKFK6UZquhqZokTUPX0tSYcYTW1lgORKlu1vEJH4tli96387Q5VN3GnSybg9au5XxEtGZ--uuGZsOfvYlHVHVugOFWO2tja69v-8OWzmWJ-6W1NT0hIxo0LvzAsbY7sZRAeRiCmzfmC"
"Uc+ftg0PEo8InyxrMVCF9HKl8oNiHX448bc6bIP3VEy0dQIVaz159BjhWMZLPnNTLEvJwPn24Qt7FZwL4FSBhLitEfXBr-K8wZqlgVpMIfH60PrdfplgVJluvBv06uVtRadHc5zo2IRz23w0PAg6PH"
"LnblvJX18BUDZPsQzf8eD9-vQshhCiP2StLRMlo8NWkOFOazuJjysYqJ42flSbHGovfAKHIpGB8z35uknAkE1RHe6lDqWcL4om5ZMl5HpiQVIyoUEfgYsjSKEO--RJ8u1Ao+RYi8XKgaMUZMKJTh3q"
"TyQiViPCEF6wAVMslxyybz9fMMix2MTR3KPuw6zc-DTS4Xj-Xg7UrUiv503---AAP77W3JgrMYELNwcmZI6zDuaMdoiAWrYmFnwalZV9A4wBWjK5m8-ta0eyF3aqEHYkgO5Wgd7+qv0+0u1BS56O9r"
"T4QX-q91SRbC-hMcvHktY-u4Z2nLFkTpdIAUZMDiP+dg9ymN5vdpcHBQOBUbA1KnPoD+zKjMCWr1vGldAOH831X3+h+Ql0v-9O3W7TGenPE8mUy4zNnfTKcrsOsvEprro3zy3CqOV23Kf+GvgxhKfQ"
"sIhsBrY5S22er2eRsfvjIHgRIOF9-WW9FczqiO0j6S3gyCEinvx8jHmf0CqMnipBZnbgn-Py+K5r3sEsImjJZS0pnQ--RrhnYGl--+NVbk55kNrDrTrtKc4UnNWhSmN1TzlxeJ4Vj91J-LwJPIq6JI"
"wZuBZpDhhG0v-89CfSwz5ucX-3fZ0btjhXs2iPnWq+Cxiy1lGK+lknfLi3ZsSohMsn+rt5xYTKvlsolYwWiqBhwFLEIZYmtXCamGPqYKZXr5mNtP09HJIsxOsyNibMUeXnKklyoqPWmmbkkK54ziYN"
"eXVSzBU8YjRIlnBIIs6M-gj6UOmfzZ4SjWNbce8FJEjRgKSla+SCmIM05AFyJ0dQNhtWtLvp0iPchmIk-I1pSUnVMjUH6ViZUBP-9mIHRZkFAUCIL+ljcKLDAx8Wvkad6ChI+EIWoc1SeVgWnnxRhL"
"KhNZGMZ5gOnd2cHvAkMbBhyQn-8SJicbf1zk0jgIEGAkFJgVD3pULVxTwFJxpnKvBr0MvOqicjwFJLlzposiBXxFsgyufSX0mv74OMb81CFJCQvgiJdjIAUeBNkUROa9MAuztKmQwFV-uUMU8MXLrs"
"ccJdDYqeh3Hjzh6dCNZs6CxN3Ix5Yvd0jQlMPyxdLCpSoMJFPiYpNQC7VEQUxYYNnkA7-+lMJAd61E3bqhNqcXKgXqhWJXm5yhVSS5bKN03gADUzRoEZKhasSYOxK-+rPWAMOnq1IQO8PY4+7Fgqik"
"JjQZO5XBzcS6WStxViutM4UOmw4a1dZBaSeOhmBCKEdgblo0+UICqatg6GDRH10ITGJSZAjzbgjQwsevqqLGyLsigMo5mHJiwpm1O4KfLLV6KCSb5kmfis+Jwh8uKcxbEuLggJ6enCoSkHk4iSwai0"
"XMz0cEI06gEcrPjxkstWGB1XHN2gxCwnpD+PVQEuWnf-WhXjvCr3Kk+GaQhSAQniI6PrZcr-8LHQ0L2oF1EjUxOPOATYyCNDDSYxTPrG3xxFD5FIDAGRQEwCHhotoQkBY1aEhVRxHE0slBTYRLmjzh"
"ilwpwG1GNyskHkAx4xKtnapQrgiZdfn71nKoXjubhCXkRYhApCD4FVcIBFcTggINsBOL4SRMMyAj-+PBOTRYCAdSAabPEYxmmTZelEprGWioetjyKwVw8aTavWBBPzEIRd1aFoIhIpYWXjM+Kz3Et1"
"ksYYVAUyDKqmrF0KMGCAh20KV0OuBry2NoHaSY42NrGApa3wLwXIX4+eVvv+Bi4KnePfw4mKGx6GXBCZGWkgEw9RA1A88LErM08O68goNikB5iJPyLRkk--9vUm7GXIwF-9uws1zvCm5FalGJgY5NI"
"7CIAV2TNM4FeRwbYNp50uPoSaNRb6O2DKFCOZuhCZRIQi0CNE1SMWHLiE7M1RhjiXMOiHzYkmKZKDtSaqD8nKGz4Q86SjIOIQtEJhQDt2aaAakn9USItkDBupZKrECzL5SOyde5ASDpbImSYlJ--5t"
"7B2AsYtFsrYhaHII2J0ojYBRa5erZwGoHQgcCcqGCpLDGnLBJbC0BUiykU5Xn4IfgX0ESdu1YNS4fo20TgO7hH1aSZ-+vMNvzhEozEH5yYfDqClXHVECFjnc78+kYvh7xaHJjYExGy8GuPHixAvFGC"
"1+yU7mpEEQ1+GLljwgoDkkrK1ijowyufFosukjTIF3aEJssF-jbwSXMKX8UJQDBlBV-vyi49Bi1OrIbFjMVckmnYc8K+hIkP2qRA+dupcJeyQ7GIhzpySk4pA4VniSBIrkRkAMz2GNTsA+eOUiZRYi"
"Tr+iPGZ8yXdCcjJnV4ZNCGQs5AhB5yAoMYWUOmYvMitRWz5J9LsmFy1kDbEAJqQYCijlzeUVQhgNkZILroEVphquYoF0ISmnpsczNQUO+vSyZqrAPNJWpRpNOKGClwVVMRaQ4VZtT0MC0CJ+blJI6z"
"DqGLMmtiCH9m0ajEkcmiODqC1CTP4sQAcsyglO2Nzwx5z4hHcD4hW5tQx6mrwKXEJouiYxy3--28FLxLePX2gUNNR6ooIA2liUc1boBGW6ZlAy0kegDagsCPP3JPHUQiEfKH0ojVqG89E-2Jk2qRRc"
"OhscYTdu5fBlpzNeSHCEyFEPnSmup5e1DnsjE0ZKZUhFQli8rxcAANzRzIBjyERYyGIg18ADKMSZXWmNLnAYtQWAk1iGB8HiItxVU5gwjdSE9jd6QQTU6lFHxRZyNNQqTVppRWbCtsKTLkZlGSGCZy"
"KgIxWjWfKwOzKBkOmOhBJgi-4EAauzi+HKHFCRyHQ6JCoU5ApI5FeTCVGGAj1wqSl4M885UYp470Cwk7twGMYXJFegbvafFxBEoPQuV-Fy2GaRFdLghCLLBqf--80bkaQM2wZlsplmRwwLKoSQoTBx"
"e6Q1arXVC8s5m3jaAvZoKZYhVyF6mWBD+5TVx2EmjoMYA5lWGADiT57Ah--bVBd+wlSYY4xPVECjgxgSUtM1EtItNhwssvTuJnKr74UTSE5k60dmXJ2hCKBytoShiX1TM7RW5XtmVMJN3AKUHMHDxt"
"Wxy4ikMhsQubkn054y4nGCY0p5Ak1uaGIf8bSg1U8iHzSC5YJ3--gbkYYydEBah0D-CVd5quOkSWaVwd1LR43SifZhNsR6kl3fxytzjg--SvQ6aW7gTztwfNbU4HCiC4WexIvAQ+SXFwyTpnLxluWN"
"IXvvoDQPxBuPzfmblYzWFzWC5JSOhm-yVCBGv779HR6BJMRrpv5GJ9QkKO+eQPU7mvq9k2oPzcudnpWFLf5G5NWxZa+Fl-GXuDz-ZG4XDMrBoMcoJY8cSUndpE1Iffa6shg0tVooFExKgvBS1N6mjl"
"P509NrE7NiULhBJmG2pNkvLKXoc4gTk4N2Gn20MutCyOecv+GHkF9s6apQYKnEEEsuoTGSpgd--DiwqM0HhGdgSR6smFEiBw4IG8+2bxNAko0QcpIlSxsiZinFmTbjlP--vmbZxXqRwNyRn0VMuqqS"
"BHCHGOhQ4dfZx5B1KrmxfZMExVUtNATjnIhuGWFmQo9Dj0T28FRlysPpFSRMPPIyYlcERbiFiCdGPBOLFCqgYxQIl5MMaopuJFq0qgNHn7I4UyrEM9KUzQOdVZ2XppkM2N5VWiIkj--3ParZw9h+pW"
"H80ZKIO9Mou47UI-ldkZKcI1Jy8Ya9gEAYZ09LAp5F2q8DdKwbclcDKtAbnbiWjgq9fXjcjE5FdHkLS2svnyBMsGx-x09r---AAUeJ-Ir7nu7AXDP7f3RVhAYkXGIK8bkXPZzubrQ9lVPNxnpm6z-8"
"iWZdrc5wP---AAPvMW4fTLPiOTOBZefwsQI83PJyeTQ0ekJbIWK-15sz+O4Zp6sD8ToS4TkYoioXA0cbDpA2pnzwkz8-eSQzhPvrTAoubTV3wiNdeUPw77koPL21XHrTDuPzIa-j31iD+0hOhJfJQ+"
"V105RXOYo0TEEzg149YklhTpYzbLqwy8UTZ7KhALqe8rt3RSCH0SciPSf-+fJ2TuowY1k5KXf8uGRf-fSczHoSJKeYHJ5uMPjJmJaJQkMOXxYYxBsWSlWijZkYcNR0iDOORcRFwwKPQGQw1WTBhS0B"
"HGSFAi4UcONdIcJk16FsMjzsGQq4EEUN0RMYeZ+IqBriAvMI58kPBSCNGTKta8ask4odW9A6XKECcI2LI82wsghOEWLKcVARcB8NGQ4wqYSnJZyjIPBUJYMCh5gOQhgaShBvdjePCNDGjE0pDz4IwT"
"Rf-2JtXXRIIauZLthHUjgoC0orTGxLxJjWwsWcPDugWxRgWEEMCYEVIX0jaKgpKDioHGUCVFJUBCWix-OKIhkftKV5KhllaZnX7oXT6F+FcH7qykD1FekBZomIRIREBQahKxjT6WKh1rPhR99FCgyR"
"sOHHQs-PHpnE5-OgT5oiOmHkDmcgqknITt1Qt9qf8eHj5xZDlnqELJv9npYgzQJo97KqEEVoeilxhUUqBizpgKCJR1HEJp2w-+uNfT+fdUboAWh6KqloJd4W+z1JVNy2BhLpgeLMmFzF3p1tDDYg5H"
"zBaWVlhgjTp38W0ca+jmRbSrRwehJDHU-D+MtsOBpQYbeQtk+gmAHYqNxt4kxCjmIREs6RSZ5REIscVRPljhhcYsmeDtMHjF+ugAwWOHDsyicpk8R--92GuAcpryU5OjLP-Li5pdIpbtIXjYBwQvHc"
"M1fQ4rVoNqEmI+BHFl6dSEiTube4R4k--3aUk+PRIpmsEIGpEoToyyt0YFFn7voogIUAEYFGBmZklVb1CTj8QeX368-eEK2Eh-x0sscOj2ksTlWgbPUoCTRzpkxRt1EHLLBZt4gSFEw2RiqkbhDR5V"
"DGpiDhvrqh8YgUwwrYgHFVIohVgeePIJxCkhSTDlTvT7KgDW5lBITXl7eAIoJiGFBLBuIMRsJXahIZfKyO1CbpHAsjmJYMseaBA6VZZ1ESwE9DYx1CbLArnRdBDG0MVUAlsI+Hg2YoKDCLYYk9qok7"
"PPUMHEOhbsKeEyB85GQz7FMEaCJQwtISe5RNLu4IhJxwZWbAyMsIeJAZ59BEjhYhmDSHTkTJRgu8uXU1E8lBB02Fn0xAywfizC3BzFSBDtYCTfCIaoKxhN+dwEBUDAGcjWlkcskol4P7G+kJbUpWEi"
"8hECY6wBnP-z8mzQaroDBN4wtHxWfLVNcdTepcDT3uVpCEggqUsGhoaUoBCujQY0QQDwCQ9N3suEfz9Grs3gMliWbwMzbQJ6mn8ovMGSlXC5S7Eh3LlVmNwgaJraIUroRdDoSJXQ87BlRY40zvfpcb"
"jIhGzgQaky4eC8ZgX8IU9xmDH0OBNg1HRRRAokJ7KRBIjyZ8BY-868qrU4kOWkrw3isnCof-LUrOP8IkNPuSN+W3XPqbgMqv-i6Su1kYHXEF9AS1bdyV8jE44v-9iBW5B4eImJSm12eHK0NTreZlkb"
"GV6la+2yniC8bg5VbD3MJqE0YYwpjcHj-IsXr3tNWJDu7Od2l4s0niSsDFMgfKPgf--4ABeODqlblDTZQSuhgISMJ-h9cy5EN5IfF5MYyozkHD6NPBsZnSRvTIPo4-jQ0AT9NZCWR6HJ6wHWlLFApe"
"v29Qr4zO18BM4EitU4FXkgWHvZNK-+qRETF5mLY8UhR3hIzLU8dHBGMfVwCq3QlvkK6r8gOX7RDdHaeglsDJiC2zYTQEFiB8q3vcX1AtVGyMVGSUkl9bMtcZqJ5MJXQXMupChIbXTxZZUmXnZ9rtez"
"ezZuGhIlQPg+FRM4z2YXqo4unZe2uHqTuX3JShAqEsWgtx1el8j47sx6FADj6RnM+6vdx2D2vdj+HzhZc2B0y8CYACoV4adLhyku5v9lcbVpXy7sKwZSN8jdjynU4DnCku0BPV0c7ir3pi649CREfH"
"4HwyMCo0P06Z0T1m6Dv8SDDyMOBvP9VPYO3pGVSiJMzsy2PDOi15-l2wdf4guHlgwwq2MZ0sclcDs---22lAOdhc6CIiLpxMK7LE296l++oSwr73T0CeAH775-xRIGGjekiJ6NIHCwcauN-8qwOjLL"
"0Nzju+ma1n-i-dqCi1As037MLUxPseRg+LftXAduyWYBV0O34DXBrPYDPb--wTZgNT3wvgVMULcmNpMde9a1kIVRWo9kRy9OkdGuIRz7G97x7gzR-0Ueh53n698aqpzdUuLnIJuh9DlmYckRnQ+NAX"
"ON99nws0BRLx1jl5UxD8i9-gSrWtHpfSwoSnwmYHiGBt2jcjkR5dqFvKQYOjNhHuIbORVMiVXvJ23gtHDf1-slvcTApda3AJWwV1wfR7DUPywFqfLjYTqt2BqRDjJZfC3bM7V9KTF-w5MBcOJPYhaG"
"FVtOofB0T+AAgzOof7VzQ1Qx3L5u7PlT3aLsP2ojkSVs+p00THtYGWqvo4bDPol4WztYMSD+jvEnevt91r6XYJhY5mwHiT6X-ztxWcytea5fdZeyGpGQp4UjEiAjnob6MXl28yvzctkrQ289+LUtSe"
"z-G9z3xvv0bT5OxsRMR73TvW+uhlWBl9kSheoJ8r+mNi7EyFlUisb0P14icWZji6NbcZs2RwFOFJvFZnNa2uPa54nCyUp-LsNaPrhflsD+FoTGuoE0ehOJRLmjYXZ28RReniYsOD6QOZea+kLO4M6S"
"N0e0jq4svDK6KdFxDzYLon9jSTocwp2Zqlw0ohWK--+NaYM2+rEwiyJ1OC5OuIVuxXI5PE8KCgO-4fRDxNXOscfrEKI1Pw2bREfuwvwC8OB9oPlRsbb5kvhRrEGNyo32Qq0utAL5B129euWzxJ3ZbX"
"q+JOn83gi0KlfopibOMZPI9Rkj1ItTrejjDUqhHyRPseLPkH2VhJULWTznKtCRvS9xrw2LHwsGF0obG7SCubhXDpBlQDW0TcIWdqB8zBdysmBy8+IUBAgk0E1uFca3I94qBPp0hbuRiTfZmPwU71-0"
"dLwZ9PEiEIADeFLrT-OQ8PzTJJE+EbGMOwI3kPWP14XxY814Lh7wOADRbSylKOZJZ5hLYyvo1nlmOp8S6I1qXIbSeWtwYMTixGOX9CgRNbzBNFwCzcztQ+o8TxoUxnEHrcky3E2MWlbIwMOQ9xlDbW"
"cQ2A7S6IbEvrXtbt5L156PwT5zu8g6R0HzhFMDlfzsblQukl+GZ8jd58jIkMkAA6ANNiL0YVEogqPbzz-bLT1M5fRJ9tRTibZxRspCRBR8kmGa2YarNDEvptNb2IpB-EHk5F0zFQDwdgNTPKXD8KUW"
"Rks0xFSTdq4AyzZXPIVMhEKBiEZG6JPKMZ8LXnEeNThzBtgSbLy2Z66qkVCuGZ0zmblwctl1YJ2DhIVAxVUgo2SawKtmELtsoz8Dh5JMPFiMCUiw+0h7JVE5ZgQjUxRjSPEMrGXUtbMH90yaR07gn1"
"xCQhdM+EqacgVxB5q2UbN1GYJ2UoEG1BEYdgy19rhR0RAMpNkVgozqlrPHIR3GBX24KLImakgW7CboU5RD4doLHPM4vUjtysZSkqAQydo84womsDCQVLbHdTSTNuEKZXdxyefsQ7ZdIxE+X9TBw1zF"
"f8WTY0pddAP0zSiqIaFAnA2jNJlAnMOqF-KuT+Lg4oUOYryoog6GBI4Y3hHfCGrFTYljBYDB0gE2kPhI244+OCwMbUETqEjIGL0dRgIjHhqeOU--9mANtbH+h0VEk5Cqz5iigDKOru4h9IGVd+JqJd"
"cyxC4UDK9yc5dKW8BGfrZGqmn842zaq5wBnXb86sfQCho7rER97OgyRCYCJy1hXx50g4VC5+Xif5-jH86Y4UWggRKDTUtjy0yOvkLgvP5A1SxHGHfyrxbpWmGMFwBgEDwiQcaU00k5wUNyWLgkXPvi"
"CjfsJ5Vlj5pk8jFRoQiy8Z-H0cYzPHGLfjWR5ylKE42ySg5hwOvoMOaHd6KnESPkIAUQQJS7EROKQrQhBIXgYwiTWhB5ic8a0djE9CbJEGLpDNOhj4asoe9J5b5asRFZsl9m8qwzdRJRLAhCPhKRQ1"
"Vo3VMpktVHhE4ehZWZKfHvRFFx7pXPigTtI-JKwn-Jw0Gi1WakcTPXGBfIL+khYAv-vQZdw2HyJiWAAaXdhW2DxXafqIdsg8qG1cbKZqLkcjHpg5LWtI8xDQ9rCY6niV4JHXYbkDUKOAU5feY8lSFI"
"Rjh+Axg4822Kx5tqa2osw4vtcVjKYzTwUzM308OXg4oPi0qwGEcrU05PyUCJyqtXFqj8qkKoJFc-cQEhcVCkuKLUNydQU+6UPy9iQzuLJyUOwsUOShjgk5DC2zcrD3VBR-u1aZNCI4GMgdS6HzZWaR"
"hZiMF0Q+Hi7FdIVZPAxDxUXCPD5SyDLyPCuKYUbuJsHNQmKSgyp88IQX27WqsK8NKE0CLPwBZ5XkuEWde3vojNCWFbnl9xCU0uViqjZuYqYmEhzPga1BDMC5V6PvSpIwsSka27R1c54NuQkXygLK8J"
"RRJlepGWSWyGmZA9et9tlQsxh7FgLklmq2qPSi6CklMjtkDCS4K9qH8GXRTH1kZUGJj-2ocdL44Dw41sDzUNG0SUDQM1VugQJ9S1CKHQ4bCRkFMLRSkoA-8LGIiPCIELciyKlXUEzARwBRNLP-+phj"
"cptI8lW5wzo8uJ9GSNTlKTOpoo9jk6QipoW6N3NnVgX-9jFTIf-5irGM6fgVRg1DTDdm7jsUZitBdl0MtsBL8unREkltl5qmoYJoUHMcYvRf2dFNrOcnMAb0irAQw5XGD9Zah4lg+MeB34WAUJEVpB"
"edhYKOJkQDrIhJk-mjK+vtXLAQWgylSJaAMJl8QIHwrWAsGOUsG2CTZlNlurAIGSxhkE8bJRlN-2ZgfERxih9WkW658+oAbcQqZYikGdf-wrMdrVQkkHnuiEsGKqlHOoGE0olML8c0Bj58yKpIBhRK"
"UUSQ2uRl7c7cQjeFaH7FA+MpwUlB3ipQmnjwweZlqW8WSeRh1Q4Ekm0ii1CDjCOs8DOByV+oqUK0MvhI1OzaLD0egdGv-7k6DNp43VTALIYyP--m7KO3hMilFjIMZKYmBhLvcKgYwv6CBfJvcVNNlJ"
"CKcgayWKzFPmJfJB7KBjJY9kHJfVUToOsNPWUUqbqihpOdG06qWur2tMmIKWlyTlAuVgx+iDwkpQuppO8ZmMAQ0YfdE2KR0lZYeYdB2dYUnm0hEHjkbly6fNLDGyu0QmKBeCklGDI8WsBvJmIAwGSJ"
"F5FUfEPpEodhXAZ+4FsmZtJeTiyO6NUbTH3UahASST--iIGgRhoCMbF4OAb9BCNCho5AfKH4ZnJWeZjLHjVBeCSRCq4PLMk8XTJ+hcegXIYtOHkJZ3CsQB5Sbwa5dCsjRWPjZIGmQZZ6IPnrAy3DL3"
"qAUCuww+pU0agjJW8uiLfT4GQ4xcmORWGPKrCZqFToCwRspQwX2LIUMRK2TYe+iJguTCx3Clv4GbhlxK5m1JQs6qTwgeO-7MIU0EKqmSS7IUlhlEBgXrwO+1q+aAOmUJDlUBglDkEexjCRltjRLsgB"
"LrCUArTWtVGJin-Gx4IZizWeBvuLdY5qxiVtdKzPxci4MfbEBx2ijV0NLMsEnhK1pxJ47epZSSN4sCsj8FDB4nN+Pc6oUUhEIEwbqbRTlECXi2aMHanUcQgevpMqQliieGiBV8cPBbVVUkU+h2EBB8"
"WKZWxJPBD-+GYtJR48x25--1pyqigb+vk83iyElc6o5O4Q0OdQqg+SXZadWTkILmarFUVA8v9189LZy1n4JkgiQwtITWXkkQaNpaMTlla4OdG-8nykJYXcGMPFldSawriAo4HzF5fg2N3IaiWtk0VP"
"Et+U4I-bhk02wvGjs9AMHu0fECxw8RNPjWke4aoUrhPHTvBQyqBM5kda0AhZDRiVxA4OoFDqyFDnQhx3wocFIyi2lnoBBhq2uMrrMWjgjEtHDxzS4rZYYXTwIkP56eGf-9DOWjSgZi4-BevlfW9PzY"
"iHfBHz5RiiuGyEZ3y-Ytm67LhkpiGElx0jHGnMOyYPgY1Ytj0M0uOk9sxWStFexJAy-xojN1EnTQi2o7tEYMFTLhwJf1GGPooVTEIJq4p55FZI8AhlMcq8fQugkI2VTjfW2ldRCiQeQ69+xEVJfM3e"
"NtY796Ek2ByeQUH60xZNy4N862XMoJqewRniV2092dnD0a0dEKM0cE-0t6ahq5CK8hcXGA6Z5Sc6EjFxz+Gw0BEAOlMBB6JxCDDgZdU2dQfSho+Jl6qcGjnJCfPDUyzKTkIJHCDBQ45ESvHIDqdwli"
"1EcmhyYRXr7JkBhRs91axeX7JL8XxsLDkJaOn4aY9iYiNCOXG0dtfCox6nTFNU4l6GJyRoRzIOSLQdRgkYVFy3BU2K3T04cruiL0LkPAaKKrseueFffhUkM5iQy5p6J3e+oH9AJ8FKWFUzx9B5ugin"
"AdlBQAiv73SXSRtoG-eYO0fXJqFcj4WnZzMbaz8vq0WC4OnWdmGYAr41PQo83K4K60lgUInsBQiuq1KVZicazYKa5rLi9FZQxq2YwG-uqxDoEkdlA44ZDOoqMTS0jGDsJIPToewEGi6+wl1skhsnss"
"ac1NiRGPBdNNQFljIlKRLXZZ0Id448VR7bDT4N9V0aIjZwlFNDSh60JJJBPaCEvM8-JxXuUz00VNED0lTPP6MwccN54zYixHQXUCx-32+OlVmuhOHP3gxDLwaXKOUmYlTCqalBcmzSrVdlHXd1YaWu"
"sMauHQMTGA8Q9J+Ovuc0tlmmymGg5bc4D-GvG76Shv0ZVlVSjZTUTGVuH38aMOy7aECxQbx6TLY+R25LQuvEiFpd8eJP9FoZ-CX+EZa-QUzk0IrSPRYeIwhlg0FjE3BHaGOuYBpGblwLa6pzwXB3Aq"
"LjAJ-9pMSTDB5mlB4TJPsO5bNwUlFzEKIii5LMrhqemJmJUAFjiUBVZCLHCVHjV5t8E2VQ0PmZuH5QjJ60ZUTOnupA4+A5rJFnRHaQXKoZXzqFYSgksq3jkIkIwK4wIi+WpAViPC--E1UGWtx00kEL"
"2muNLDCcV4uaurTx2Qg06Y3NghrkBJTjrKcahnIsEkhzAj7ubp1zZ2m8QWivs7BhWTwDJ0gXCbG+XoIZRLQ8obknBK8VfxNdNOl8GMQExbdRoFsJL7teEVYC5GTolBCmYW6n334B6yOaDHVk7ln12f"
"zkeBHu5Njy+i4SXko6mTSgRiDE0OMHbJPUeQEITiZXaSThNvzhs3CZh+mG-5WKnIkpjSTRmpxZyKCfd08a4mAuQqoKQvJNIjMJ0638WZ4qc5A6IbG7hQBl6WFI7ikKFjKwZ9kXnNLHS+75uT7+OWGR"
"6iM2SCLoHEJRv8ffJKQlKk7-rKyJglcdAITm1aZb--v0UQ9g8Lvo5gMxUGSJvaxH0YMGBTFrzOxkFl40I0TfswcGEPdJHjt0sE-g0CrFcZlK2iZYRFg5tA6YUUGOLmngyJEZeShp7vEw2wUmwCHH4q"
"YvduzFyq+DIGWlQUMdBjs2peOh9xTVg6B0B7FhOIflyidkyjGnMs0Ym-ftn3NYEJw08sNbggYbtTRiyd9lGOgP97RlDxa+iEEt--exRuZgASGYZh7kgWcR3VpIMbArS1JcZIiUcnrMn3qIniFVCTLX"
"8mJkAXVhI+FkIJN--vwye-xBoOhqiMX+XZrrJYZKNH0oKHzaaIeEYyc8ICyrUBMZCMcoQip0tYatoBJNsUx+85fgNIevs07GYV1cMFoki-hHXIZ2cnNPLRAstDXcy-S85avvFFn34nuJqCmJ7jcFSU"
"nSBCqaiYcKFeOF0AAyQiULTHsCiduKSk9ie0CShtac2Hx3R1O0drmzbIhtJHw6EvBYzubQK8CvMmg5jrQdE-+BYMQIOyobcd0qdZRY82hOcpMErymsCIymAhq6GSazZ4kVEqkAJ5KRxoDRsmpqQavu"
"fMtAHKki0K2MnI6gBY4YgJoAcTUFjeqcQduMiofor4PSiu-BdZHLgQEFtI+TSIssdg-gzasDh6RHDYDElGc5nKKRJqss7pKH3amTrq5Wc-ceciiNJDNpwCZPKaNVNGJjO5KpVwmag5GpCrVJ4EovZq"
"cx45xEQ13CL0Qids5bsoIBgZpQfTxF+o0lln5SXTWRTp6eICLGngtoYGyVwiYh2Y9GXhH787aX9OTZV1vGwOld1x0D5THZMPB+jNZ4sRzVdhEWpMaanTmA7xiFQj1yYA68u2pmwHDTYey7Xcbm0mgb"
"YhXQG0kEUb5G7MGWjwUUvP6MSSj5aFysE-pCRqEByH-7Ed-G-z49fZPnFYAbRbSXCd-HItFBOVcA4g4CGiUSvjEdUkYRBY8A2WxknsE7yanAvyxWeZtAkamEneostLGM2tymRh2aL-j2ylTMVAtHOB"
"3WEMJBh1-C4hwHuNV8+7ITm8lY9mkno8-UT7lVY7aCRII76m1cuJZ-YYwtIxv+MzHfpLiP2wfGBrS9VUBTAQ8Q9BvAaQhKRz6gZ0TRt2pKQ5XcTivJ5FBWGIB6EOQ5r--U0dXaKQ-dFYLlJMfGQkke"
"y8HxxKDPb1wxAsk3BmmJ1CaSmRsPYtyQ3WI0k4QTABZ6CeNLsli0hLOTmueTUNByiFJx6dlat9i2TNMZYFjswCpsJXAM5uZh22vy7n-7uX2VV6bLkkoV8ah9Sk-AiPpJhUPqg431DoA6lp13Z6nNnL"
"c0InLKyUAXG0UVsNgcBR6RHHiCF5BHxtOgWYvkMU4wRfIhiuxazAaDqt1PhEuZBAHooGeoWuas59BoYZc6MeviBrZlsglhgsRH0v+1xS+wnH8d-Z1QKLh4hsXfToLOCYQ5xCxzJRGmBjCNZLieR-Oi"
"pSRua+VnDuebpFUJIRWGXWQwo7q7D7qojMUw3yjk4HTQZGMhBLEBDDHNNl2LGejB5SMYiXug7BTEcMvOpKLSsWjofqZo70nsnEDa7zgBIudCiKiKYixVoZi4ixfsYgqUxmqALdDLEmH0Zu+wjTopC9"
"oziGpduiMcnwwPKTyaGUp7i2Nq3F0P-Hya-DoqLEuS-KulD2fjqr5v2rTIbqUX1LcZxFhSmGzhNxP1S6WuBks3gdixih4vVbxCISxuAFH1EclKXEJ4VzaW6UICSFuseE60SZNeAh-wHjdSow9B+Cke"
"S5CqtvCjJZ8oITVdrc5oNX44z0lAyA-rsnHnkcy7mbaa5ZDh+-idNhMGwh6uIlSVRVZeDNgc1zVZzUfaxEFNkaKJdwSLv2oq1xAGfRZUleIIzgXgWWwn0-UR3DfhAUYAVR28lJDwOTbWBC2AiuNpMN"
"soPJ6bWjQQem+DdvuX2GRjVclcxlc2qMRH29PDZ04IIZ3INZwlQW6z2aTpT92mzqIoPb4b-x8dq33u97voD-My-8XWoaxmcc0DAXY+z-XyRObk+iIosW8AGXilGk2LZ5F7DVw0JowvD-2x5KBoBfcd"
"lx5NmZkaPiZXdSC7fVWPIwmXxor6esE8I5HJ14Y59FMWnauySnQerEgtJ0Q-qoFgoaHNKN+Uwbeo0jnkMlEGn9sWoPAO5Qfru-wpBrgbLB0G540+PbyJagA7ED2ahML7jJGOn+82VmM5L9bM6DTZNm"
"k9HchAVEIHgFlsXYFIy2Wc8CkIYS4MJ3dcufHfjd2nGyTa4FmvEcBYXM1KIoY2yxMEMkxHwYriZAduj85YQ3bvxby-dglKHjFCceAm5+U1lI7j-Kj-QYCab0gAFSZN7t8Ed+hx542EIGyRgtbCj3Hs"
"YhlZwE57mWK+zl0PzSyZE--Taxs6iQ8JbVIhNHyUTBZaSjN1bp0AhY2wJuCGi6xlscMsw9PPR8UM+HKkqPhsblvhMz81+XYyU3ZZ-G8JBRzDpRI66iubAPCEk4xANnXah5CfFatuaktSTXxeMO0OLX"
"vuuezNGACCXLqSsqNOYS5Q9x+uxAVUApTWe4tyq4MMxgi8oDg7NJK6kxAaPuGGgmc1q6aNc-PlDjzDRzL7v6VmIH7BmLMOI4C+2sMziYVnMSMNeSfI3JjBiDc5KAEkkFCoFlfcHircETPp1xWL2Z7E"
"j0FuJhZZYfhgs8KqRUHthMn186cRXSREHSQjhFe5DQfGn0ANHPGxbdPsrKLI6HBR1zZm4bLFHVw1cLKSWLALqvDyU1nTbuBaBJxJBatLZa9dIKnAVVi5ZBmyOo9ZCcx6vJ3XrNMhuaCFxWJHMQi4V9"
"rWrJTcTFrAByFY2gpEGvivgWbQJPqucxel+lcWye7K6FK2m9mQllLFNr5DmsOq20l1yDEieE6tzOa822ywwHIJuolp26oaJtX0v4N9X45G6uIWWJS3xhSGhMf-1M+gEZi6o57MRTa2jctexckVkvM4"
"AAz6sSj5sFeyImGOYT0sAshLcYjlKTdMMQtXfjTou8k8Ol4Z3-DYJ83cB2XCYNFA5qh5cSDyKdYCqghStDjGsNWd3GQrKHmm92CG+KKS5r-unyzSzQuE3Se0fRNjpxkfEEcNNqTJb0kvE38gIoHT61"
"iqbCi5BCwTpRHvxXPQ5jySZv-Q8FCRyacxfKfWw30Y6PB4IrcMJZJgqBXont1KKGikmjgVVHAWzZgktbmdD0kZaiWtWyYsxd83R9UBJbpdmtE5ZAceg5LMmbKLl2A20Z0RzDT3DSWIXvTL-48ViddT"
"upApgHQs-3zSK+--Q-lxqBvwkrfHMIR8Va2fekV0fsDsgoIzWzFC8khutFNV1dVqCKrt11v79HyBBoO4b2ZK60UH4vp-pc3-fXS4GFg03yUCexfQVVLty8IOETmmUVQIOyyZmqiFJPOOaCNRB33cWD"
"mDQhjTvNzEZh0ZCQnf4y3OwormMlHsk4Tkh2zbBE2lZy1OGQbtomZzBb1jPx6z-HnxTJd1PXxngjTeex-JfRchnSFbMViCiixU4Rhr18F5CYoqFjCbkOgyKSxL1Ay54ubqDCOncw8gYJ8-KaBnDESe"
"QOe6FPpWTgs+M6jhc7bRhpkrdR4gl+kAcrTNlms+rRL6KY4YYUJwE5NMZDiQEVAfR0Mz-ZE3TyEwFBhIh3mntpZYU8zTawUBPuguIwaqQjF7+VuCEdVlKR5bXxD--NLLushZmigDXs9md-3SyKjpUH"
"EfiNmjw-AN0+ZjebjHhnE3RYP1zuYnazG2ORzXTOGtjPrOQcAwVqpOI6EFGcYzKYpc2+3gnLJTiOfOZ-PfdCvwIDBn3fwtRsdHhKf7WWlEUL+da0Igw1d+ORHPwvg+OhonMUKhBafTCFwuSI+TH435"
"8dLajAS7vWTHCBPQnnrmbjRlVSeh5ut2NfwgXM1iayA9PoXFM1JniNB5rq4HqaH5P7PFwnMVpLHD0bH4CgEVHSE-yi4FIIwMZBhWd8JVUpPOKLqfKhICe9KKKS1ZWYjFLuEniG1otODiLvleXBAJyI"
"-LyFTFU4VNNDkgxUoqNuAh70f5wUvhY9MhkrYODt96IhoiGlBaaikZM8R0hnX-k0EEGnBC+VjgM6GOo6IojQRFNRAvDuhWwoBpTNUaSv17yegEYkim-xlHGHzWY4Tt9efLaY3Z1S0lLjIrhZctq+EM"
"jlw54kplywHAzmeSfl3HMa+UzVfjP+2FQKJDAbhXg3cNyBW4cMy2u56kTgHUu4oAFDe3RTtpNaWupCOu4kdB2FjI4a8iS3yvAsP9Iqxl8M5ZpyqpoZls5HG2SY0BeQHBZACaQMnf+BLNTA8Q4E7IaM"
"j-ZGRtcQUyTwJqFXJmf-8EEUK4KDF7hAOv5qRTIYAyMmhkd0T7HUKt9Dqm3--t9zu8JAA-x8hOGW0op2Ih++PVVXEMv9a6jWxygmiQJYaLC4Fzg5H40RigPKlirJhTIAA2Ga2UnLO8mRPSOJW8Eyku"
"ZCPsGnF+NVqS9-bR0-2z8FEwB3hJsSjDuRUJixSKltoBMowIglOQi6LX93kM4qwK-iW1MR5tH-hVaoqGycYDdxwG4pzNJxbtBlqYCQisBB8VK9-HaCGypmLWNLelLXYqDH3rqypDm6e323AggeSTgd"
"7B4ANY5UC9Y96zPoKHfUci8xsK9bCZS2lYodLGmoFeXHsaBujoA2Gm8bGuSuUViMQtyX-hw4u-DIIRnCQJfFxSYvC8AblEkmut-n5RaaBSeM1dDG4y0hLUQcx5tmQhuX0VaKhRaSCnJeaAxehuZ1SH"
"5JOV8Q6uFS22V4HOdbTG-CAQEqFSTGBk0+bNzIcyCrTIyEkZprKXioT-B0I6aQ1k6tVOwUMh-pcTXnL3GDgsWzvQTQhsUKZAlUFq6Swg3B4WYt8iQgECeMzaLG2v18C3BKznJK83KRsoyovoamOSQF"
"ZoMbgwTwMtpwRcQcZkEbQiDEjRNz8rt-TnlOS3q+2ZgKklVt07X-qXTzGwgweiKUowmnoQ8eqDRgs7Q09eksvyq2AYFKJZ-zjzqCwVfGS6eEMBo2QOo20wiT1BdLhUGWn-9vRQLTAZVrF5JAPmKAhK"
"mooXagAJdsCjaimVHHRw4iAyIkaSIw6U6mXyL0bB4fkm74E8jzESwmXUObiUpENn5M6nQObk3ALjbizZuXUo2GC-8jL7V7JPEESXi3NoXvMCfwGvhnT4s9OooYyFEeJeoHR4q6AvHrFWp-+BBBUgoi"
"yMp6ih4I2YWD7mCMvh7am9TYioWTaVzfMnzoAmQix1arAoaMP9uBpFMPBSa4oBpio3mQGQTyZYxCtbbweqMZp+WdJDz3JByksPRVrIKhhGaMzI13--w5uulLwq5jQBtsDgoA1kv+DFRUyEgZ0ECu4N"
"mfgSZmUmHEg5XOQjo7WBsWCiH50dEDotA4k4gSEzx3GDzRcFDMxD8Bl5uZlZ8bQyCMwSuCRN2IMSsEJZAxA4TkzA9dXmcudS28OTBNkD0s9LyGGmBobxsuovmzpWzGB06H+C-5adFvk8NPnsGXb1lA"
"KwrE4RCZVINm6+WZT84pL8bPBTREM6y5yHFzNivZbASEROyFY8r24FXeEsBnZMfCRx6BQJy85q6OLyR0E1WoQjmICGh+O5-A4qPR3bJyxzkUjaMbBtWBsy0LYIossAODXmgGlpkWt8nbf--Dp56aYR"
"RnVpP0hBKvoLd1MGn7mEDxsOLYv4g2WLjEDApRRMQLQ04-kE6ci6EpXMIhvXUeKmnUGajv48hOFDxbUlSC08li0IAhd92fdE+dbUpRTMYU+GfQcpMiFpmav8DBxYEhCo8QcoA5YGxl22PaREH--MuS"
"5iYmqZAbqW6oOir05RuDZTH1Kcr5+eZCU4eVJFHmcJq3B46BSpR6A8mjWT8+A1uiRo7iD25xg5BjrD+F16pjGSWGYZ9ylnz2pu6geJaG-XjFZAtxsOgeSzBxQMCHBptgVfziRS1ZHVbYU+ZkWn-86s"
"BTiwPVNqSfZEUL6zXpvGWns4GUaZhm4KJD6ZBkPHKcR-sRsBUgaMmiGUcPESKwOAWPjU4fYMzSk-bKk-tTcPPhdE5s0zDZnBa5QgSDUgZ4BKCYEk5zsq5oQDeMfjKacREgJgJnYqnCFQBcRj0BCXsU"
"9y15OPer8TXBFMFGl5QO8ji83FmHMUseyIJCoWFAmFCGJVeWGf--nw4ZVVcbKRrqpOyJYA1kzDpKQCmquWAtIEQGwf-XtfyIAHBDsY+gGrUGMlqNWdIQEAryJVSspG8agSkpYqrj5pWEACkAYfmI0Z"
"N--htmGxztfDsGbeX5eVz8NZcAgS--6uak1GRRo5TUX8MTHUFP87C39tBk5Y4J5aeQaL7CgDBht+6YTUw9OC+DSJJ1jPVckDIQEMguHKZCvd8fuAZX8q0ctQkKr--Cg8ukaxD34V5AIKSIGLbgsMzi"
"kddpZaB3PoyxiA4txAsqZdK+3n3c7FW8RXmU0fJqTrSYFDnGz47y5xmdjQFaKoMnoodHeSmeHRxVvZ0A2Ox8oHoRs80-9eEl-t2iq0epP-KnX8AkpByK0ItAJqupgQaxQPShzu8cASP0vJx2oZwEM2"
"YXsKLwQ6e3eTdtTl7Oyp4u1Ps4hgYnrK0XqAERABbKhKb0NuImRbix7IvYL3eZrjc6MClk9sCCW0Fw1KgzO1hpeEG7yoRQ+cGUhAzNmirp1xd-Kb7-Gk4SHR8udFFpF-KhJA6RqqRROJQkGiFB+laf"
"r-l4aj5sJ-8HH0cMmj4gCMRIkAlRcmp341OB--w+n4mpHSaEJEBDUsyS4p2YBxyo-TOij1pHkG1OnDLyxKBpYX--62YQQZCXRoS0M6O4qZTaKGWwMKUN2xz-+qeZlMQjbg8ixoQdSLlEBIx3yctUgJ"
"l1x5hUjMHBQ3OJWCztVsTSJJ4dBrg4mA1iZjBBap6RBzWElPP4kefgixiHhG5+ewR4viALYg7TLqDsYkVc+p3qLVQp0TFVzLPHXL4BnjawYgKBdAjJiHmeY8fKZWEn0kpUVBgnCbvBD6sXECSHxeg4"
"J7JfJlMxlVQ+ioUcSnFoKwCLuJ91glbCH--XwDvCLCuYjpEEbAVKEpAgR8rmhwGyLLTYM2fK7Ay5TyZ06UwGGOuluATGHsIRArC4LoIpmsnSUY+p8TUrz1WrUgGxKl1GPHvAtYOY5ZqmOQic7SyVjI"
"P9iLk0s1AxjCGkz+nLIf7ERE1BckUUW2QNKoq-TkqoMsHk8gObxssLT1pp0c5YJZPjIo0Tq5MN7c1N3FnLzM8mfxYTOxEgWo5GgMltzF8a1GdOunVXZaOpisShTsHLA6GaPsrrPHD5gxL1AlXnBHh5"
"IxmB5h7YJwVsHOrhRDRDFUF--RVoIi+k1VYBNYsSxSByw4sWLkvzRq248TDU7K0--r7-L5xcpiISWgeCCmVooZCjGytxGf3ZxYaQLyICOWCgjc+jmiN+IYjaUQEQsHUrLJVK2MYnY23WpsijG6BteL"
"kqb15dlJIXIUTRREbEKSKEcNxEOVmWNQRaT5jJZksmcLKmVMOo4oN8OJj00chOmDGbk5xi6QmkA6uMK7lNg9VvScR18SluhAso+DWNo-biqyxybM8CPF5GgofCp0YZQ+mHApuW9uZMraBuN3KGmHxY"
"0cla681ArtLWG0ZxIHM0ioS4Eb0QdAO3p1Sob3GtRxxTgBsmsoQk4EpucR13+ZE0kuALiRwguHtzgghMvpyrlkIhaBbWqY9NxVuvjYDOLOfWB410jGwX7phpSC8YSURXmXBOhfv48DPrkM0+SNKKrn"
"CuDdBUYX-RqwsumE0mNv5VbjZ8WJBVyVWyZwgJZTAFZ6jKJsErtU4StDoP0wqnB01W8ClkrFqYfGJlPSQEiJUVw6HimV+WcVANoVCPJ85cjHwiJJLx2sljBR+SeV+3gUA+eit1k41rHRTqPLQsTEI-"
"-lXawq4Gu0fCtXgUxR8vyejmpEaLO2bcDRmQiCglBSUuGhVDZKlOIVRDBEYybyMmWtv--KnXkAssl3jxX9AuBqZqXRYQNJo1B9GKIvhtYfk4UsGWAGUDYDW8y5yR42knARVyJK--+RLPVskPhX1R-B"
"mJJEYkgbMGzCkJNSTL6PTi0U3i-Su3Rx1wpg2Lg4I+UhT44TXvX7k-cixLgGDWADbOco3TpvXyfdgLoPTCz9mKLE4q5IkMGoXSxJinRREhAiRJkAGRXSJPzJZaHVxzNAuTDUz9HrYPgjLkc5swpIaJ"
"ioirzIqJYnsAQ0aMrLoBVC6i4IEXPivECFUDDlkgeUESgEHzqbQEWo8K3ay4hNCKG0PepJSUApnTO8S0EeenVKHQl2mCsP--m09M401qryoEu6bXEAOyn8ePeTYSHqwBe-dt5+yKi5J8gmoF0jNCyJ"
"YzmWwSJBGJyHbpILDxgldMDL4yGDLDv-6cXJvsS3ewdWLytE5UXVEMLCoYXuZQ6wHlFLCtOFSNO5tT+xqY8oDwBaEWNyLQRCGn4KdlqSYOP2oarODP8N8fVvxzvLT57-ejRaKi6kZSss2GAQQeFiWz"
"ZiOCySGiArjxyGu7CbYASqo9iFi0rBvxA6DXhdCilIXFxp9U4ZTcUrcwX1bGFmk55GPQBDtNAEjf-st6SyiVyVVBmy+-ti5ZlpqYeObMTQSPECMxGxGAAwGdQzNpcf827iKhVptdP6D6BE9EsreI2A"
"BRGzgz-vzAiLqXBmHOhS0YSsnKosvkb3qs8b5d0Pj1Y06nORaNsoVg4hEKfLlRc0Jqv15wYxdogHe50m2LSYCBPYWCi1a0XVwGdDzYto5r3qfEUTydaDHlqhEgYcECZXykrHm87JLSMgVgztYAjMGG"
"STuQjln-+pLhQRh0xgUDMe7kmVvHlGFCUjTysCSOSAwEwO2-OC6BQL2LIadfJjw2pFwsWgpiu1m4dRBl7VIrhwEq2IIIp8uu4xRNcRayiYTuwWynVI5IHau9ZARMjOmQabPIxjCMKUkloKGAlMOsp8"
"8W7CoBIaIdJEIWLRIYRIr5KMyH-RsoydY9b-FhjEXC--bp3xEnBNFFcIEsTyEhDB+X+FON+pVUj9ocDZuQcjmCI0hSRYgT-w51ngBPMuU8eRYhS4qAiBGCChQgygyZxcEOp6k4W--pZkBKgFEXW4P+"
"rqizNUtUpiDhNNyE-CcIsgn9WHhXiD-+iB5keebzRxP-9CNajKQI8h0m-TaMogi1JyCSoBM4VoEbqIrUsi0rDpapGBsM6ChotKDDQqs7WSSoXnUYdJEGZuAUlZxrTu6AGgTnTgygqApiv9HoQWiUpy"
"B1MzL0fNfFsslJWLKIMm6pEpEhvDaiYzgJ0h-RrJCmC49YQE9ZiIwlpWGZFKp8V4QY6q7oxkShzIQsE-kg5YhKELzGxzEKvAZhQ3RwAlYiYRoC1KtxlI1cCDRhM+-D+DgGJS3WNRyceVv4UoYTNTDa"
"M-cptCwqQ0S4hzULb1P+Li1dxwVAJRNv-+XlB6mHQqam1WAkLaT8DaRgxCkRuUOkM4TRijDH-gaomcfs1XBNk0uk-3Nj9K6ojRwNUSrGMbAUB8T6CCMo3kXthSCiAYOaOGQqBUPiwD-qny77XYm2Z5"
"DookzKsoBBTaYYCiKSBgrJVQhGmzA59NtArcAK26yPBwta1wMRVetL07Enwc5LlIbO4zS0UrqnYdbjQnPwiOdA--UXJo8TPT-CKk8WNjuQFSQ5lGh7kjoejE40UZX--mwRe5KP2twWPegTdk6lXxrR"
"+lgRCYykTQPPJ5Ckq7LplaQ6vAgaMJCCZe5MITpZeUNVpojIeLw-ne1YZ0odRb-+6snPqhR+9eH62uE6gRY27P2a-CFpdXQpduFga1YuSZU1uGn5dqwgCYF5kRLb2MO0jx8IG5GzTYmzxK8xaX8MCg"
"0A15iWOh0d8Pypvzd0Lp94vRQ680c+aFESC77eqcnGJ3gBPt2vGg9151hkXHAMMNfD0gwCwFVWhkj43eL59Jw4oEIiltpxrshyaq3izdgNv+rstE1tv8qWolK6PYdqXVryiNcTE0yBBRKjgv-0aQ3N"
"OnNtDQqW2nIF6SYqKBfkIMsABl08tkxZbSIA7GjMoSwrZRvA+Z4Y46IWRsDQI1ucIQ4iDSTVhlf-4eFzIONCChgu8qINSBGErxCxMLSQ2wePZV5raVO+gGrRphcMWlAhvhSz7h7ROonAiFFYDgY6vx"
"c0NwgnVt0IEK6rzElEUYeAAeKkWVs-UCzsO1OEVeexOdk5MGmRNw+HCwABhE2iMtxxEHNl6gl0gltw-9uAbiwDDEsDgTDk9WZqDcvA0eLqgAgvXQxKwXPW9FCg77-9i9GXDDBNEKr-90ALOG0euvhM"
"mjSAUCcKOPPhbsqCRI4VtFvHf--uWuPyiQi8eWi8KQGTZxYzg3jPjsRNpkSQxNJ0iOCICodm9OitGZjJLy542NhHhAAMjalcUOv8mRZakqPzzcXPHlm-KOJk+1RB6ptKhm49PADP+OFH8vKvgaaPBo"
"oWwVLDluDBwhhcnwMhKIngs4COQKtIhusrINhYxpJrwiXQNx8b-8rkSJyRLnLjA5VXLpQl1PZXBkMHIT7uOpfAoB8HFPKgcNOj+Jl1ANgMAcGGrFNKrMkWfdslpJFZU2J6AaBkxsdKGcExGAloubHS"
"UpffsUlBHeCOixpwDDIIDrH9p8qExjNg-RJikfE58pDnYVxEEHjkogGn5wcTg5T-FO4mECtT6A9RnhKY81GZUQlBAGpMmMR0KN3iw4WkSo5RsQSMZxjAGWrEf+PCk62EBwFbC5fWqb2DkQw62o1B2U"
"WFsMNgUkjFJJJTEuRPnVBb+OINwMRGqghz-6FCNVT3BjptFGYM2yinBPSlGLotYSMUXLRH-3LqT8aKaqQ7tVoo0SMiRwUbN0ox7ATADJy6l5nqNuoJvZ4ffxNUhFRrFIGg5gcBR-9Zy6fCQp31Aou3"
"56PYo6TQZSge0QehNQpIbJPkBbpGhHF9nIgbz-9DAtMM+4iI4ea+MgKcBOVLbRFUz+cX-HuhDq-lFJweKSJkEUxog6FjmaKdDt0xFGW0x3AhomNiR8DiJBRZLpIozejj0iuiIfPmiKepJmjOZ+Tn8U"
"uhHYBKFlYRWVhS8GWwb8nmgA8X+dST3nzQkDApIFVHM3kr3bqwdKJJXiwO6FRE+HQX7p0m79SH9KukDt6ctCMlGAHUwSaB4ZjhFQgacbWkDCv8D2Qu6NMdKaGycIdhvFwaMVlQVoLys2bEDI+hkC-z"
"IdbAkZyIUMMi8g0F8chm5rlymsFKypQ0wHxQiEiR5LoyWUGFqAevsCdpQtFO1D3JQ9G3X-HwSgxRWJlyyKxkQTjsdrv9OWdQJrE-+zEgb2jy5xiZH0CpZKTL4AYalPxJT-2qt5PnobFQLloWkbAUGD"
"pARVonLXGKo3dtxebbkZsfJnGqKeyCiGLTp0qfgRsESTB4mQYCaMzVnx9HKw-L3wwamVm6KBpEFrEScFZSShyiN58pH--puVj34hzwUiS-0og4PjDEFewEY9--4dkOQUKx1Csg9lQ4BWuYf-kVlbXI"
"Yw5lRATWPlJqROHIihgxdfDOpPKrxSwM5kZBG9mvp8fJ3BkLfhljMrQDTgPrN2H1DM2WVPmHedcOUnSEiYIsAKpC0eDK2G8uDg5li+RIJ6z-p6dYcYIlMWECIODKRUyK2X-gWDvDG8aYI9dk6I6VEE"
"HRxZCG44WLEgrapKJ4wD--y4EsFq0h0XhnDt3EHroOk8D0qEXIfEtloCBpy-Lzq1EmWARahZDYKQzsU9ilM-D5Ux-+xoUdtOAjIc57eoPYAoFoclgRbRfWRNutQpgS4BqyvIDqKlCkJWMVEOjdk-Dm"
"EkviyEMFpC8sjSIIZzK2cVVjBYRSw34xsl2wwWOMX8IBDCQglFPiDKC2xyHUsx56ESRKEujdRpjKNgYwyPgj+ixh6KCCuBWaxSbPLzLJtIYGBJomuTaBseqj9BbG8QllJsfEYvCBr6qBFY4A85Nwbk"
"iMggKborgP2qaMkRh1uDJ1LepJ0R03NLmGSqVCMs3C0xuR8+sY3DCWlXYWWlVj0MGdJv+7IBJYLZgWuioXeLyLcelIEUE5CGoYQqIHpgCAPByK6BSOPPxoeNbKpevq--DyBAa8gwKBPHJHddOx24ZJ"
"I0KIqZYN-bKs+dPWJKFA--zYnUuL4TXI4yZM3YhwLMJnE2uE5RSSj45QDDqXFFYkljAVtlQwe3DmmkelfkmCYTlVJV4kkpthAgIIJLxMwNOJI5hPVmQXIHq3Zitcbr0lY1ZZzQrDB+QK3prLLgV1vy"
"dZSXmR4sSvVERFdsKbxNbNA3DsYolCJzB1ky7ov9ah--kaEtRpqSbm4kWOODyEM0TRxUs7HsLGSYMYqIxqcQJL5MMkIEn6oCYxg4iBHo5Y9y8AjZ2J+NN0XKVOg7cwcEFRwNCMVIGJiFfzZRQkwOTe"
"mXj-5kuGpLJmojQLjCZQIjvsPCHMVIn6E9mSsx+GgK9DXULUskLwIQQXOnwtxkGVqUXIJuEF6vFAbCj-41M7QAk1XRIHsjStTXjgjJ4jgDYI+jPEm3vS+9g3aPkBTExYxUQss3OaHpXL0xEEJqyi4D"
"veDg6J+RgoQYxavCTSiSvjMbFKG7KCfoD00WN2igGjNYt5cf-gQ41MW0xYvOZMghQEnq7VHp5KjRJv-8+vCkoKVS0I4oMMNGbA1j0sfuEQvANCLkkWU6scfKsFQbVLvv1TgYZ30mIdPFxGpUo04fMl"
"lBH24sM+pITCgybafjkA5iPXHMep5jPHlZE08i-8iFTgmbc5cRQqMtzSM900BX---wErh-7UfITdUii6qGMKDUKAKD1qL-W0xhE3zUM+dFXMEYIYsYVEHGS0Q60eMNusCx1othOkl04bQvARMFmoDU"
"r1v-sIiThZS3HlwG5PEgAXJqytVF6wdhkQTg7jCGkMwbTtUcYinib4ERGInAHCBAUsUyRkoSxo6fCGMVYeXg0x66pUSMMEQOZrbM5z3o48lQBUQyHjRqsqTBFZ4oCgDoxX8qpkWw5jKDmaMYpJxpJO"
"xeH-sE8MEGDjCsPNos5AHY2Pg78UB3CGF-9HlohAirmeHXJx2YFPw7eOhoa9G1d3wcuJkRTggwFNwaBZYAh1c-PSWQUr5Er+HejfxR6PClHOUJIv-8KFpzTSNsIV1dKmYcQgcqg8iuHTnG-5sAfAmB"
"8K2OQAITVuMkNRCIdEjipkSIJuIajy8qjbQxVyukUMgLm4WcOkYdiMnwWIwwlP-2XGzNJJgqxdMtzcOOfwldpCL9Eiq2d4rRP552uslACLsI0baNU7P-PktkLoSX-64KzTBm6DlizxCfMu2hpyoZCw"
"Y0ZKEAyQe4Lf--Cs+Wti5l4800GUWpQBaBgyOEBgkH9HiBiggwTyhqMOoK1uXHDc+ZiAXEhlNkuTCD4M-Zww8-C5EacwK2h3Q3--vA0ei9vw76zBqyknXREjTS6GPjt4FCHcDr6QNNXJwE32T5R-ve"
"lFeRdGBNGZvMBFCgMLjAK0yOH1CwWAHEHRlGb6nXFZyhJZUS2JRwlweg3847PUzPLsxww0Tj6SDgYMSCuo7QLCUCk7uZtgrybKcqJyDkuaAjGJeeBNv9IFDSaA4pPqIRK8hboXDROnHW9dGV1kviTz"
"DGE3AfCCXw8nmJ-Df-0quAiSfGo0SJq41cCKU1NA0HS0umDC0M-MialsYl50lDRmXYBZOUDkYAHZYmI--3g1ZJQAZxFw6HI1JcbwT1AkgG0FGOI2laWbC2+5OkZOYBzFOlocjNyO-qszAUUi0U4Sqm"
"aIqnppNxROnzM2I0phb-98JnQoAzaEhFGoGECgnLU5TUA4VLCMgg9pKwDTAa+yYmGH7lUxYuKYErWpMARCB421hR2RShgbBspzJ8pBMsbCvBo6GWsZ+uEoVD9VMwMsDMHfLbsnoJUaeFBW6W5zJyK2"
"VJGnVkBEwSg7OqZzMGJBwEf+fHHLT-4+DTKDmsWVZbfvJ0kWoSPIAFDeYf+hXAf7c+sbhRg5UURKEMkDNi1dYNQ4CAW-w440TqTDWPoAaXSRyxwSZRZEQoYSNrYszcqdoTJ1YWU9mBkMs2nQTFE1lI"
"EWlu5KLpU+MqED9cT6eeIHAYORG0YGmNzz-uE7QWOGG8fS4IJSTY1Vf1UFBLkqkY+QELsdnmC4lCQShM+boHcwPbACwySlUAqF5gOOaDNqUNEjpYnoY8U0WyVcX06dCmMVcKoBh0hcdprY6WKjm2Tw"
"UMoeHinImNIjcqBCtrbLD5YT0y+LKSjMppByqUAYaRvM+ALZU8pylN-8+1tI6iOziGsD0DkdqAF5-TxM89rq+BKhUo5T-+-Eo8XIJlkxaww0sfBYsXpyUo7jS1RBq4aib1C8szXMP+lOIZQWualcNB"
"R9S9mwVjBNzzbLMpyMZg3qqvclVmfdi4qswcSB2J8Raj1mHpDpdsjIiA8kkZREm0z0EURqg3QzVb-gHNalGSeE-+qG3KzFy0QQVLXWsSU7M8jXSEIrmsHIRNhfvo6KC4W2SnyE-FDuGKJijcUglpNW"
"HFbgMV0MONjE7avZD711-t-R3N8pP4tcysLGYlGDvM8iU3ifQwTsQyjBvHjJMOYHExhbLD68odywgtpDItvBFrOs-7eBADCP8mwGKOAfULSmoZ7PHzVDQAatIsP9WabmAxZlDGLaNpB5Ofd4BSURKu"
"GJg0kja-wjtUpn68LEEJx4+yJ4mBM-28FhYuLCFb0UWLREu1CV0Y6Dt9FMVcsTbgR9N38m1h3SBf8WLQ5YKRIEY13sUirCwkuHR2xRPJLb1nOC3GREtjIX--n4bwulO6VQ2P3Ik8tnmgIO+NLKuWFM"
"ooGJYGpKduQudywGueJK2OMQZh5iIzHqA9Oqrge-alVVkEr7KXsBkgjZTw8UZEsq7pKIbHRQLVht4JesqQQyDYxl80tlGDOxSaLOURxoIsgMVsCBeBhN2qsP-9CKdMEHZVx9B-GCoVbPQbrLAImLbE"
"zLhUJUQwg6xDCIxJMSMIGH0OfwyIfBMg8KiFBbsQwcTghfnH3wqoMWVYw4WYZoxH6mBUBCnmXoxYhBN4wPSW72XiDcwidnTePNVJwbiFS+wHLh62kQL2I+NdVAicnwsUc9hjhtmLuckEHVrRQ-xEEe"
"PJwh99IYRjdx0ZeUMc8iS09Fmw5pWD86VTKjLlt3fLGwQiT0oFIYxhSyepwSVi1w0VtWsLzYSvjZTF0wpMcHUwhahNpBlbKf42wpkHGnNUEBGJgq0BzkBQA4w7QuJx4CtGYOQBbBSKi4lY-bA+CtOt"
"dxii6YoFCoiqNOLZrFerLlFZQuWkJmbeoVJMWFkoqChnaYqOYt0ARrXGH6Us7ATqRhMtlcQhVWwBIMHHloV3WN42jWxotXxT9J-a8DGGA6xPUiidENPKTtiKAQFjZ6MBHx-diA+SEGgJsq+TGplzhr"
"VcPjljeRU-IhVgtRSyLBXEEhH-jwIcRAZ+AjYyYQa89hIIuweWpwdMY-YAAT4c0gYgSULr--l0HiEyCRiyRNY1LgXoqmI5d6PfYAKlnp+rngk6fnDYbEp42DKZ6dHs--Fcba4aRiEwMG2rlzwFIW5I"
"fBwKStKWq+SIayxppJASmSYWUqEIleaJV0QqneXGG2CuDVcII3qMEPQ1R2THVylQrBJmKCGJrCViLb47DrRMUjh1wdizDL2MIbDQEIqTFFzGQXsmEcQM1ejCJF-KiBRcqdi6Skhqd+NIOZiFAK1Jgd"
"gRe22CoCGhllRaQGrEwKMNCSkJQSoU8AzxMCHIWP-tQ2Iq4xRV5qCRdqnG6coerbX93oJ6eI8MGgnj5G+nYwofFtYJ1UuUXJ88TjutE7U0cAUy1YyFAAxMDojOToZfua9pJyGBpCp0WRrItwsi3kGO"
"3xkcDF8a0xDMOPExLUnDFEX0ZWQMpJIMnaFh745mFqofqjVHULs1UDtWoaOqlgQIiklmy2DO6-z4uyJheHDpZVWSnWqBKjuDiqYJsm-dxf08AWjfjwk3HmE47brqtrKFi8aqyTUCnc0qGOwy6Du5UF"
"pSAPVH003eNDk4yVhkwhz-zhoaHdnoCOmX+HtSdf-Pv9TjAUGSgwhMRQN7q0asLSoEPUKG3cjP-qEkG0YUPTIlleHvzZ7oeOu0Wyr8KdsAlcJJZ2YDazSwiMYsBIpmEkowUbTotYDJHIdPBqEpFGbp"
"IqZwMivdEkz2Au4WgSSM7dVp+9HAsvKnuIS3vlePnb7mTlkoNsWt1QGM0XUFH76WmTVVjYIPWEAdgUROclbh6gONi3C7qHhcT-+kNS4AbQnOYOtkcRIm0yakUPjNeKLVBYs8FRUT--4EC9iGkrcRFR"
"lSSZevaSaue3wHgpLxZpEgOUhJsIoBrkyrLgzrUS+aBgrUQ+fBGCtJB102Ob90UF0K2uxhaEpovJ-gVYNCbl4WFLU3e4x-7MJLRqoCIp8-mh1RGiE1bso4sa9vFgayKltGheU2gDxaPaFFtO+TzkIe"
"HiCRifSqBuaGnC5DgRL54JKqDydeuDmMQx1dWhMTTt2gqQ6SfS8ZKY8+PLutqZAhIaIA86MySdq+lhbUm8r8xoYILw6hgMGHKCSrD2OOII12qj3iKqrF4RMOSNbNccF13uwHJF8Z8OgioVc0FFA06O"
"l-5l4tiZh0OqAAoyBUr70pXxgKHk2hQF4t0LhSrdD-KhDV0AJpoB5dW89e5e7Q4MO9un56KZRFccxkDRrqpwd+xSkzqI8ak5nGxqmHjTNXxJE5DO56aZwAIfiqlMTjATEas2dJgf6QBInxuB2HBgkc"
"FJnawQZjXGiCG3MkLgmEhWzTao0cQZJUB1w5dghQ0ULKapq2iIdMTWXKGfP3zKUxr8zHFpubAgZ2WTk0t8rLamtTEdjHDHC3veRQ7BTTxR9ov1dXPtVvOynHQMi+pdj3weFGe60OPo5tmZ2P-y8mRU"
"nfgBG0CNQSIZi1v3KZmPkDo0EPMz5QNAoypOBzKeo++Tg+QcQDkfwurAQk+PYE4L3Hybm1UEQQm+E21IfIu9uHw3+uJDUdm-55nYlUCWOHDk7yMciXqdHRro+JAzdWVC0DHhj9WXxacaHwtP6-j84Q"
"W1H9HjgkdjbtJeDzsLAleOOVIlcvsk6mJ81LcsvGXk+BfvNniKSMSjRO4v5RWzkA3ZlxwSpka-PKe-yeB4077NXHG3M30eEfoEX5q3rCxOm-kIfnTkeE0V++p9TDx0W47QniBOwH8JjYM1LOkCMY8s"
"sbkqthjypWVHXsNXf5crSNpadYLbczNL9HVDsF-6EZbUJkUjNiuBbwN-OmwtVDILS-rpcc3OpiESckrfHmgqHKl8EDdUBDIMhiMuFZeRqQAq0o5u1l9ONuYiZcS1wLYW2iE8COUvAskQJwpL-8mxTj"
"cKDOWruFBURKbFMdkWTVw5BITtUIcQCcqUpVVL-gOlxKmSoX1KoyqqkBPjEDCxSoBQQ4x9KVE9AzCGgdrrOgYARGbuh4IdPyCDnoRs2uVxyc3ZuHxdsxd6WrKShczbxQvNpscMZ5oeQtW6LceTkIqG"
"gNlvwmymU8VNImlMpKSRco7p1kgNiqRkRbHsg9nGrt1Dn7iqrOrDwWAzWxH0TIY0lKaKd3W3T6aFjM2AxQCpuY+7Fv0VRcRE0fWGiyccWAi7ZKxKrp8diUwONkDGIKB3ANAQOvmo4rnIurm5HGhFGk"
"U2ylMygBUEKuTST0YNBCh8qgODotLg5GFmb1yFoLaJPTYCQFLJ1DgJspuKLlSujEeZWVnmkEyRXUL44K--Fm4gck6GZc0WoTZuXdQ04y3WFaX7QXyCNMYPBXtRKEy44UN2hdAoZhaM9RoTYC4uFebg"
"VLhmHg6KRhbYGJgaJKbJp5KehsFBIwf-XcSm4SXW3CmtbO+PbEYqq8IofnkT8KQWYaUz1XSeALLo9tIxlMbQ6N40xCIq2nYBXFBUsJxD0pAkGNb-8eoj2FopnD5A0gDOKcwJR29zkBYQGBelxJ5HJq"
"HODmCUftDSooigjAEUIiII-VzL9UyECZMBPQro24YSFvZr0mFoDsSDHnSlLFiN8meFoNJG9yqFAlp2ZPVzjLRYssC+YMB1VSE1wmmvYpBK7qeAf+PeRXJnqRpUj3iTng+mmOCVEB+OvzSRfEIpB1jR"
"ZLa+MMy38qQl0Q8N-hATaOiT6y7QZBPm+L78rBTerlqGANB3jQ0GFn79JWguEwsopYcSG4JGDujzhorZHimHEnSctQICdoMcTxTPSL1v1cxZgcVkqAKHzGSBS4ugbEyShNkmOQ-87JzRlbhQph69OF"
"eFBPWjh1XQA1YaFae8HNr0m4n3Lw9D3bSLa4wEPhihYm+EFaWgKw1xD87RgdaObsNCs-K4mAqHQ0KzGxttDQC2BVkP-5Fk-hfTyZKT82M1cIFiy0LA07ABfpbjHsC0tJPwoSJmg3-3GKh7VNx+oOAo"
"cniFpJQGlcRugHUxeaRb5cOz+IlahP12RATz62b3EMyOKf9at5x4WAKwW9JdrGp0OEXb3H4O-UEAsTJU+xwyP4uptHIHsQKdmMwXW5d9R8m945icZOrNkWfNWUloOi9q-FR1GxWdXBPds1TSRIKh8u"
"Hx1YMV-3aIlloRBj++N9euHT5PuEOdSwmFYug8QQiDMIBeElpKIdtD8Oz--KsmIOmhIWrPkp3qVSJDaVUj1lE6viKSNPKzsI4Z4sBe2oFy0TsnBUGPrGkAng6shB0B8nF7N5Yw7f-89UBp9MjyLr-P"
"mLki7v1JaGhtJL6ehHcoVIt0o-PIcdInA2LvnTQ070wtBKWmD-83GKvQR+eJoKJEZvh8opbgCKRRkdDPWfGFxjMozLQl8NPjqzPlQSslEMN7ev93eKINty8gScgmVVOi8uNMC4LZM46AJdSq0xcm6k"
"ATTGyA5RjfFwQoseN2wpBRBdQGKUOnRR+QZcNUJFJ+zSYd0clAzCOUc45tuZW1kWwZtCrnAwZnPz7f9CqiI6kJvpvwqkQJaIQ0JLyri7M-pWkKfPBxubjmX+tBQ7Y1Ky2Ax0jL6t-tyjGkvRSEagZN"
"gSmVXBgE88ev2aK7HQ62x8uYnyYyRhqgkNer4UhSGYPWOxkJsI9aNQ7E7hf3TSBYptTx3HnGcPji8VYrrXAcNeBMqyi4WASY2WHWXW0UuHgiMVMwUJKD3oNZzgR0QYpnaSzI1snGoL3T40xCLsdVlp"
"+pcDtXA6qXYYcqUGKQ+uELZzm2Oca2rKmMs6UlHjDCc5uVcE4iUcRIrGskBFXA4BKxRc1QGZb-4Mys7o2HYf-mBIGQIUZTphzA7A0ZhkgTvHzSGJgYZ8NZDmw3--r04mggBsAs--9JHyE5UmnFHjYk"
"S59dPY0gQTCdtNrkiwpO8WjAF0N+IEEqVECCGpSGwMIdq7SBNjMPXK51uzzQBBHC0n04FmTPy8+3ELJ3HYsHexBdQYIxfKjR05LzA+pyDoeqrERlwya1JmOmgI8hCxAiAI4RVCI1qtIeRUMawp5RXA"
"IjTdo6KE1EIoOjzQ2AxE1x+ryKrEIZl1MnITFzcxlIEqKlz0CSyziOeCeLN7KDFxAZuyzwnR6rY1mFcJoaAFO7JhPA7ZyTEO0TNw6R1T8PFRFEjBBlgycKOe2idl-5uNnpmDDwwghR2+VnUiePjqQT"
"gJU9BgaEqzSK6xTA2Zg0B9KgVWaoSCwwIVlXDMgwUZqlgoXGrcrsQvB4zBtACBVJA8o-NmO-Dr+BFN0Lr-+pPN3O-1KCHO14lOVKwDX-uir6UThM1x8MRedVHrRXSwzr+gNTrNRs8IEPDy49rbBPcq"
"ZLFU8KLgZ7SNL6TsLW6e10XNKk5SlpQR0LBmE3FLmzZbDH5OXRm7WQhnGTv0bh4tqzjvBqP0sPF3A8Ty9KUb9GgwTYVF8+j2lS1SLzjQYV3opQzjJgAycSZ1OPsyddiFegIE4WdiV1d86zMkinVNMq"
"-qKSHII6N1wDsZKwlrJwQ3YHRjdcdRTyAJRTtRDp52VxEafnIyO+FXMJtAG3dO0D4vzE0gykgTP56KDNqMuLsX8MniadY2UfI4V2coITTjXFI7tmq4EhxSVizRyxSZIvYSgPygJeRVwKoJZxUTv1GI"
"cFCIfM288J7B+ZmsesaNlUDHjmCCSjYAkPjzxEI5fQzG0hpCykhqRJLBRBa11xMtOCN+ieFArSk4dKRhOTP64ZrXcOsESluymZpNVXYDGJWVoMlJThqaUZQhTizm0G24igets-AxEdcBOAolJ0hIxr"
"+KIxVxOyXAFkW3L5VxTAIWzHumh+ZWV5A9VA5U7hoWKarJ2jkCs6UhgMERDWUkaZWsoOK9HEcoLErFRQiFQGYw1ZpMUkB1GETSQgZQdyeeR1gRHYnKzRo1zMVZX1OkYyVVNZFzxJ1XNSOVXtTwKJV9"
"bWFM7pIZcz15+fTwY4ympC26k26K88kpRpcrC8IHnsznoJnopIPrasn3JQ5IWYiYiLZ3ginxTrRABA+ylACsFESDsUi8H0BbjAI3z7owB2gOWNRZmOGae2LaXXqYsu3lYrVgjkuADQeAMnX84Jl7iK"
"OVqnfjOElUqokja26AWUvQTSqjCCEMYja7gnei1soM83ObElZR0gEH30xDTeCQaQnomAreUPef+HRxw1xzIAOMu8Th3bKDmLAyagnsIKFXbrBUk+VGL1rQOEMnnPS5AgPOzSRDYBWWjlo6QmJW1XhN"
"O3+tyQmQTaIQUcI4WFnpYhLGLFGPXXSBGjA2YW54ue199XH0jNXFEk3VzmWo3HKUH-qRd2My7LP--tnF+SQZXDMhUqTcSolZNUcBoIT23E3yKEjg1iq6eqDdUEaPpCcF0Gylg2Z--MgMEOUEAIHF0m"
"ppcGH5rEX+hIwstwbHFmqeFxmNI3biRXrkrTt1yTu78Z3HGlfGbN+igpNl3wKLIQGA2ysy4NcasSSpxbrAEBHOIOh-o1pKkELyLoRyFkwVeuH0NAnpwnSRaBuqmYmZd2WIigroQalH0k4sZp2DHlph"
"UrlIhjMn1c3qykH-F6TiK2kro48XBI4EkqgH2D0K865ErQM6MnqdYZeTVFCqcTJXLxnyeVvcRi2bspbIoPNRF6GAunpGPPgRVBiNFbsSKTKI0Tlc56AtSYEKKh2cwkVHzUTBTmY2Pzd5BbwXWO6ZE0"
"cuurcNImNFiAnuT0kN9MbQBUVnpFDrDFQ7y5TvATbaVmv3NSqmiTWC9GGCtV1sOOj0KlBbk44iWvprlx24Evag3BNAdUznBqzAoIgJLkMcLUKg3CaV1axrehG3XLUgZs+jJip0TqYSuGYnjJ-Fedj5"
"JbJF1SCLsevmfxr1r6EkwkqATKQI6fhgipjKPLcYsRiv-2aQnAslI-D0yrWwwyumAJzE32DqeXHefQCDEe25OYaSFBCAZFEIhBKyto9PAPH8SvQYGKn9OGqbyKJwTFqZAMLWNwFSBWEJg-XiJ2gd-j"
"M1H4tl1OX8aeUnP6U0LQDI2k8AQwff2k-gOQZY+Uu7wLtJdY6TT0rbAS5pOhNdQLkoRbJGVCeD58sWAs97RooTEGqNZJ722ezeNyhMnbkS0Nx8BEPVPccu94CbOy0UUaAyIrOTUhqkJWgipseYyrwZ"
"mDVbXJL2ZBa-LVAaI-82OGeOGgpn0BjtcsgboOuDScTTXIIwPKxkslkyomOOoq6lkmNDyeJnFoiUhOGfnm3+BdIqOZmGVP1zJoqQIpbWJZRoWK8H3deODAVpZ5LPVUCKdw1OLRT1TGHy4I-oIuJobi"
"8LRoxEoVXoZmRa41bCTlLur9GApsAECzLPF2A+snWijU2EY8dT6xXUPOOjfA5BoIb4CD2gqeY1WnKIMXSh0DDUxry-tk9UQHIUDJyVIjEQ1eJsXUZBcTd97u8NKX7rUxz0+3eZR7Apb0Xh1lQkmDpT"
"mQvMEY10PatCcVI4IWkS4ZEJikmEBJWRfSX6aAsUl3IS2KpjFGHdw03rDcsKCE1XDSeI-HgqaVEnaZultbGNV4UJKwCIdNWcBE9-hQyZ0VvoCjNvgJPjW0ublGJDZuiB08pIRASMqCE6zkU-+JTOcl"
"EoudzC6AnMkjNrlsRlI5DF3a7-+pXQ7nkdOiv2RUM6DgkS-rDhKeQF9EtgBmMM0aUznzhhvLU8G2zuIZKBDJeLHPRsjWbbJwcuxVKmRi5hH8ZO11GkBDqWLomVCQDRizjHBodKgC6qPCJ6XAFAWtyJ"
"2ODLLk1b5dl-7V3hcU5Q7EIzG+radUQY8jx9DjKUQDccSx6jhMdATHWQgsoEayqwiqF1SkQcImn5aHn5oQW-g59p5SJOov-2xJaLDQqzvJ9g3K5s8uGiT0kdHM2FE4DSAiQX--y+ZdWgkVnpjLcrJG"
"UtpNVuBO5pL4am9bUECRh4InIXGB3uHoxCGB25iGCZswvmaJY-AJZLK2SNoAq5QMxkVeeMIFwhl-gRZ4uDiRiFc2t+E602DutGRsUt-IkhsxHrB8-oJosk8fj2cMeFm08homFCn2NYYLh6wscdLosg"
"TURb+Oy95BkIABkz0kHIhaJcvF0heO1SDjZsCenoCbadSTYVfH6yaLnuO4dV6kcBh5I4W4MrsjrUKpItBdQt5YiqvbEo0bBxlVJRHk8ABCH3qRWuuoqqUj5iassbHSnHELalYcRB4b6crTS5ARPJlG"
"PKY2xbMw76KGUmdjHIKdnyYGNyxmrXoiSvLomjEYaR8wiHQZLRw3bWlQJWO8yj2OlD0eYxarHJLCuT---0ECxaXc4V7cM7cwRQQjn6Po1t3Q60gOebVw77qUG4hLea6LjGgxk9LnrWFlP8UKk59bhd"
"gAIP2iUukhXEzFWyx-VulKSKrpFxzNhM0hwTGJHaHHzwcimjTmGKuNBJqk5y3VxZlJCa-QrXro9mKvbuQ6ZlJwtkKbzc+uOw+cblsf5PjTeexpyUgDrTW8McLr26TbmIaOWDOBKSMppHLY7O4LU2wj"
"TSCq-vpKel2UsuE2SyRh1-Af1q2CgwvZhQRuVX+bZVD1xTWzEVV2iFEnvuShuvh0lTPrNyd2oMCHjP+LCT8ADKicaD41gmmG2P7vch8KBTVBN6ciUYx0+eihZvYRjJDmVKDmpxqv4-BrX-o6Tr1yiz"
"ro0KqdQxzMJJ11qMQjU7mXymdVf-moClp2lCUdHE8OEjzBIU-zDhpTAoiGvm3lsePh+Aa6owBhH0ds7KWPG8fEhukkkE1nUq+MgTPk32I0Q3Bz4xlPMZN0tpz2fo6OGEwNm11AjV3ESNBkefBbRmRU"
"AJ1gvgQNIk4rdQAQVOHSCqpHz-AGikqkXRv26V3RFkP7+mC2nQNhU52GBPQMSE56XfGStzFmFIoxAOZaJKVh0NOY+USjiUyvqkOaIG9G-Nr-g5pBA4zspHpIRm2XxGV+ZQmRU5ydC7DOWZVdDHko5s"
"KaRSaHNiWzuKP+jxdfoLliXlJaGevDdzCAhI5STLGlEAG1UPWxUNzQxCMdpegJ7ybOTmlw0NHKg5CLQQHe7Mdlu7xxOsBunFw1LVJAGKAGhA3Biqhn0Ak6UA6tcOENwJo0rq5KClroDuVPDxF1s8TA"
"5eEfhxGojLFq4qahrSSlZUdlSdGY4DGZPGC3rQXCT+OH3jQaez7clCGLCGK6DAsE8PiseRioacDXPWtDy62STRiGAJOqk9d50bRH76hLEFfr-5eBydRGx0YmpGB+OQgsSQZRiWWdP0a6hJ+NZESkho"
"yd1gEH+PirOuDhpJFnL2fvSWxHgXhiCmZYwdSiX4qKyl+MopXBlTW2q0KXOgBmP-wZClVzR6WWi7oaJv9tsK9vitdwcfIr2soh-eYKXrxXI12pAyLX2Io46wh+Y5akwX97io2yVX0uJ43YXdM9mqoO"
"8qYCOhgk3lVXjuSjDTWJg7zIwsnTcgmmMvI1MJSUMyHuZ+UVrFcViQpONXZI3sG0uKRdeb7jA+FZDohiH+NOYya0h5MNgpSTSmOHgE+wSxuoA0y0RqctPA238CsguGCBoD5pdY4AFhVXaJWbmIuxiw"
"YWBtEcojCj5KOgMTIC18yoyRwrkojSLVJ6Re1CH6WqSXtBUEGJovHXHYthV4b7Gxhx40535wzDRZSLFD45ILwtplXwN2NG2F3Ax4OKgLnMhVGGEvgYnd9WHHvr7FWq-oUkM9GmZ-O5prWWMtJT49w8"
"WUehGVEJjJcBpC9O-oCsRxGkgdwKFGaEeoUJN6xdTviB+CLhqVAsSXyWGpoibXMF1NUcrkfxLiS+1r4q1hIYOUiLCdb1eHbWWKxG+qs0Z6kT2ASzO+JItmOOD4RD2w+0WRaxsXlXoSN0mZhsLZx0KU"
"rOUogRv+7BUyuCFC2Kj6FXjNLmv15GKeqMbELIXJz8Lb2jE04jjGCpYIeO3YQvLP9Eqv2rrtzHc2wpBBcSEupBUNRc3bGNWTew1iFiet-mRcOcNnvq6tA9XYQ6bN8DOVdA5f3KTlCcm35d2Q1eJUht"
"cKZvFfKc3HhQTW2vUxpdyjGTQXKRFyfHTP4OU8KTOKgJeOEExQs-GdAW8TnTEg9hJzB12fhvsfJYdFAB0SekDzpPQ51B7CIaQV+WOhufmyKDoqwnjbnlZxMFn4C16eo40O3ZSqPPlxtf1escJ2BPl2"
"fOadjRaVq0Fclto+lOApgs8axLlLKldLnqdWJAWTUb6vIUwQV-6tbHfjmxkP0w7cooCrmumaW7VZMiBbFC-wS6cAiSztNXXJ4XjdaW-380X1BSNPyR8AWJDA5vEVPgJxxEFyQfbGQoCSGwbm339OdG"
"3SqFOjiV-MnjpiaQfF2TnClx+mbzNXxU0gf1aqGzGLDJxa3q7+OkDOgrUClkPM4WjI1ecITEjGU2RsIyKgmqKXriCmd-x+CUQGFkoOEPLF8IxEKTkiAXIt2zfZuIPvyRStSRCNwZnF2SWx0eHoIvMz"
"-pd-JOaW0-VwxG34uo1S0jJwpD79XmNBEUzfi0HTOY2MJ7FlG4W6IbhkhE8ovUDaaZth+cwZIXi4x-bJKioRF-hzMYd381ekyRwhuJe6-nxVUvRQcAzF4GDl-7tk9KtohNVczAM-L7G3CyDm6YV9Ky"
"jUXgwyRybdLqKMHrJOTYJnBrhlCaXao9iYAz3Kic-nIBffRBUCqAVnZYLK4VKgyVhDw9T4E9if3-iw2YSBXzuXFL4oUS03Ni1FY+U04LiywrncRE+FmM++MDkIenDv-P6w2SvF8707ktul3lbeCgMJ"
"XsUJYK2JS9li0ROA0IPVHkiydaL1QmpNCOEiJPIztvEMWt+iiaVwn92A3WvkUZq7h5zBc0tCa3mZvDVa18OSsgqVyyY6jbUhOOHTJmAf2gO64NXIjoSP0GA3s8oXf35A5ykRGrP-2DQLDg5lJwCVaj"
"obuOCFFIs0dpBRC0ZFDT2Sh--s9iaxTZvxEdMMzFlQzpwxIuN+l8hRcSuBkoKIYzGVrh0HQ0a8uC8SsWVkDIBlLBU1FlL6nrpE+zocAfgbfB6YUfVAYTmTpELE1qoGebcXnq9LOykyRLCKVzoAlRW-"
"oxc2tkhDL61mEZRHZMYmKxycD5l31SJISW-E4JSTFHEM00CSibSN3ph7uUDRMCTyUZCh2wKUyQbUwLWUwXI2Y+nECCJrhrpERwalEDVRw6G4VJzdvnkc3XAwTRGt--8710RhoNfKKHKnGKyTxVwUv2"
"AoKC2eIg47TeXZYymBBSgpsZjIUwCpy-gz57NnY-ESP--+AAprAh44mCOz0l-+RiGBxEG--LiWF0SRuZ5Pa7aiJl0ka0jHDvBXy4s2JCiKJinFO8Knf1P3mSrEZBo+OwKVk4W0wt7L4RPQ4tUmituC"
"bxAWTFsrHPCRMcqazj4weaW0uCH6IefPh3Z86Nvvx-I-9bhaRRSZ02jZmlRa3Y3RhDMJKKdnonJmwv2gUEkOyjA80vJYGWLm1U6Q4SIT0UJMX5dDZE8dEf0czJFlB6NAaN1MJ8Ydyj1XHodzdLh6mY"
"vyHi8H30LRxUJn2gI30+cebyTLxFUKXoo1nLCpaPFjzAG-MTrrSeBCaKcTASNwyBhWo07Yof0auKz8MnsP-8LJHTj48L-nsB95-+BSOARaK0bw4SKnSNcxpZjECxCarwAKQV9tJccEChlByyk1rhri"
"5VvC8zRNVcgMNJIF7UUWbtBEi74pVw+dNDZrYy6+OnpeiQYdgFTiDzWY+9YAJT-w8SEpLxcVgTM2MSGMh8-lf7O7yShxuT5mLDLnEKNyEpEwSj9+vkNvvRJW4jLWMI0iwra4zEoT8KtLT4rPQRi+lq"
"bBjxnPAoo5-R2aqnbniqHJxy4z1KfCKy8qjlhD6Pq6+XPeVv+Ukbs5AQ7KsP--8v4BIUZj54OqcuMKa7SIZPTY5LF38QZcaroV2AlCxcgaNF8BGvDlCr7FGy4kNF0kQSSx6UDY2KLaRnsCSQk2+tZp"
"5R61DSR3DrqZwbWA4os6KchBEx0cADgQAseua3NC7h3IuCEkCQfyA2BaRzuKKq4WuEZHIkIqIz8GtiRSMOgtUQtZLHkcl-vVBoV+zkRS5MuMSYFGjiCuE8jjdRAgDU5iUMfFxgRlgYJ8ehahRx5LCM"
"uDMBE6kMWKFCgmJjFCl8YGBJeJ-05hjoliCPEJriCsn3-H3YYszWSIiVUFjoI-lhYpGrgIYRFJXkaE8yX56nxICW37UGP1d4Uhiyl0yPqaB6TwzrCRKK8Pg6kEvltB6VddUEwSdOgpGuf30BVyfz5V"
"1xLyfkAZUqtHgbGFWbqGwCpkHGfXx8vNPXpUORnxfCFbdACkB7BbpJ7iCyIWJAuGigQpoZuDiW62YOLhGLmQ1C0pJWcFjz9Uh1t2DdRWzMrJmFYKzV-YGU0E2RoHRwMh-Zy5eUDUKFKSbv2Q--913u"
"FtpMkgisWdk6SKFQWFfUS5PSFs3F4g5qY4UcEoAqI4EgcjcEg5QsqC2oLrzK-OQnay4k5RWk5cf4OHUKIeUqxkmDUJxZ----AAVZVCggCIjholfRLxXnYjtsPcxcZZtOteD7w6QKwswzZPaiRE6qa0"
"Rs8rVq+NUt3ms-flMJQFAooAmJ1SR9CT9fUj6rbtrOGAjzMuIGi4FJsIqqeHiBb8HBhzkDCgJAW-EFAbdMXxCpk-4LADgLg2Ggjysied28q-Fp4NwcNHAEvAOxUZyaIqfh457eyIb-8ui161eNHQp0"
"vR8UJSyEQXmmhAJB--o6dG+PNWYUQp26ou253T1UqYMNnKu5r4IVmN3RTDuChFXJq7xxo1QssnXA1jASxW1ThGiKwQ6XOd-Gve8wEcvPhLrYUyX-vbUo0NjK0DDxSaHXk7gXMH6eCSFBSOajxnnVHg"
"h1WUjKtqLR+JsDk4jHruDSO5YOPxUlriKB4GN4k6lhtRp4CwlGUkyKAydZTohUThdildcG2Z1QoE0Jny0CxAcJDUkUYSG-uXYrEscKNqKDVkJYRjUQPNCyUCoqlQ7BEF73Fm482p8i3rVa+ZIAjQoz"
"AjzWUrMnkIFM3pBODjwsUsyal2qYS4cbX8MDYRRo3NGR3+hKdrEs8c8cpw5ChhSpF10NDKZGABPP--Fu4f2cRLSFvIFFkHLELGVpIrWsBLjCSQZUUFUJaqTNTFEyCYk1yaB7lqDRPwZjSY6iE--71m"
"EhBcRekIemaQdGjvi4OFYxS4vBV1VoRno0nlNjfpMZBskhfD8EoqImFkJo87ZNRF8s3Bk0MBi87JJfrtNzp62gmhs0iYEa6BTd7IyMrEvtysUyhYGbVzI1i1dcVWVzAsqB-fvzh1epMzBfXvscX--7"
"lY3yRLhH9hcOhEsKDiV69K-BaGhj27mHnVShIHOjWshEOx0MFf0zfM0aK4vsOjiwEJJwJJ30RWdjFkJjAQlEQ96mJukCF2BFUsO2JqO-Fz1W0g5ZyzV6XrFG6tZBZJXtAm7tfaQlWwMHCdInSFTk7F"
"57--uyBzdEiVmi04+B0jSeelycROUBv-BuSEMYaYEpBto69UEcEfQTQ2AgpYsQko0D6NV4SXx6TaZ1mWr-9DyTJJGw6rhKKPgolzhlGwblgowzgS7vstN0qTMTSiSmlAorbKUwKpteNfwG5gmNIgHL"
"UP--1bGDduNtVWCJsGF-XtQjhuXkJwzn1mUFtP-HA8ZGSjfcVyo4eNISpQvH3MDq5mTTrVZpAmRO3IGHfTFvYK4p7aDr+vMYKstzbECyj0gr--8Luhp6IUF8YcNkkn9nAjWhQixFGm8aKMyXSo7rM2"
"AKQ0Jd3cNEFldx1QkfzAWjg7CGsRCgUuSHyAFRHq9Q2YHhTYFZmtOPh9g0sGo8+DzEgj-l5sHCAgtGKiUCLDiktYdCNRkk+BpwMZAj-UuPGaPEhshpWQZP5PORGkmxMJYNWMOVfSyoNJ9oWjjFaWXr"
"tJuR2kgD6svgiB8+SNEaF1Sio7BjUNsX-+jjWjYgm5agaf-28sUD1EF-z713SFB9XaQsujzRGPDOZCSWSfdFu+HSwoQsVCbsmTxa2Ln9IehSs3YKGNvtw1pFuoWXlbAif05BWD3MnA1DitProdCbvf"
"51JC0xaMKVHIadcE1QwW9Kbt6uDVmtpYOx4Jpgo0eJfi4xvsf42Y1DN1r9MxmJHB-Wj8JCM0QmygkUbjM5CBjGThoMjDdIXzFZ-5mrBlcMExnH-r34gdHUMyHzpaQLBgs81Ty7P-SyYE3ehFI7xdPy"
"VzNwhbp2cbnK99ZayXZTFUzgy2tIekB8TCwakOLpQ0zAaLjVGski5g8Ywi32ZShmKu1diHHAmi9Z4uEZj4AMJ8ZIcVTzSwfNRXC3hVsXb5W8N7O9lEE2MLzRuIpUaWgIPAQkWGRhUyOfn4eV3UkeDy"
"z9J+Jk485KM8Y-62JvAF-hxUYo4+rempKFwgCfhyUT1hQXbcXeZ0lmMGguJA9D158e9IFpjN2vprncKp6rXo4k5FYy7AXV4tlqUIxYUOVQgZCXrXQKNXXrfOf6so3lX5qjfxhhViKD62XTgsIdGUX9"
"zo31i4OGw2HioRbaK4wup16kCAtWbG1UhPJ8PqKvFwkli2mMv3+AYSk+2hOESwtszV1A6VfmqAjD49qdY6raqKqASChOYwqE0rpJinkc+GluDJI6QgOgyEKJrTWu2At0HApm3kR4U05cpaIvjSvIMt"
"GeoYJNJIGnTcaWNEKg8wQvopfc2a8+bMscxBFncSLoYC+QxiOpgUhTX6MYMSbWHM4KrZ25iLTIaRQwOw3r4aFyVNqwTIZTsnoVbGyg3Ab2L31HTFrSjOyOrkAY3kQVRLK6IBJh5IHm3JGOaIkQb7Es"
"ciZpTCT88dk58EQlFcZEQ8uyZYbDQ1h-P15w0TTTo7CjlTH-17FyZRTLeOFn4iBts2Q8iP10bfxibWsqM4nSEOkfR1lgBrusZuvrKpW5dukIvEiXrTTezgLrATyRoBAoY4jkpypuyZyMy49fLEAULI"
"lAUipfaIJXFVhSE79XVrIl-Gw425F0QH50hLwUkqoTaZceiBYVQSHNkEHgYWtelcDqJgC8R0R8y6oDsMpcOY6JoasBXKsmtZTeHhpCWi6wKuqGCes-NrCYGoix8gdcR5kdE92QBkNbp6StWMoyrAre"
"BZTEVxtBYKCmCWuXv36LOoF01KpAY770wz38sOHLSSIUtSiRjnTSX-I24s7KY6+Pf4eJOJgCC3SRbQpA1S35BURdCpA0LmObrE4fzo-kq3H49RMtNwPU3B2OX4GM0jSJjDbm0hFqlQNNr+HjVdhpP5"
"eOx0wilyUpQFbwxGKK+FgwjLInpOAMhIfNsUBVC61z6YHGXwbp0ZVjTl4WmJ5kM9BwoYjNOHkOMiu6USQVLFbsSEOH7OllyQPepWxgep5Oko6C4i3wUzEyA+5cgvqTmPYzeomXODIxOKA5KOaG64qe"
"gWuMoyjyKZtzBA2-FFbDT3chhd0ikBaWj71YW6DsZaQqKSonSoeKYZUGOeCo4IO-oyUeb0hmTMjywGXWiwsD4JNctU5ig0FlQ-7mZXQSkJctgsABh4oWSKwie1mjSEIdoP-zOd9Ky8AJz6x0DZgh3v"
"AELw3oLiuHwLxBGYKuhxAVQAU4WBMdpor+u1EUiUaAhDOZ5K2gksulKymnLQbgOLbHTy+fQiNIqlGA5cK6d+F1pHY5+uotuPVA9KIT1DyAYvpaUURxdre6mXGrxfGr7MyR43EPAQgj-dnR89MKZ5OG"
"o5Y3k4EJSLsOleijUjl4iv4gsFUFiqxSMpFnHUYuSaS60GAt15o+O2MraXNcEef7VORNvkkhp6wC0JQlOxg4yE1qozaRswPQd6ejUb4wXP2DZJKgT457qJj-S5sGnzWgaLP9HGmoZDBXZI7JIo9cZo"
"E40zIxiWEXBJ7gw3rSXaY3HiriZbDSPawzi2m71tFLIOAhSOUiEtmYZGAu3lgkNps+0pI4I2XQDwPOOyDa-Y4WZhMuQWshiShyqFs5azGmaWDwrCBOxgyN27LWs4j4kNthu1QL8JEeQX0McyZYRM7P"
"WrWdOO+LmZESC7NigErkPFhFZ66cnsgUc3kLPx5zTXWFOzLQc9u4hvwwyPfHJLHTqA7B8weAYyKaLY4FKwKxau4FXXSJCdnB5k36XdQQrIyQZhlb6-3czWPMSeKXzCiOluLZYU3eQCNXgjg7RgBxxv"
"oHn9zowgPsMw2YfzrNNFBc5oQpVwksSyGIMkZGPSG0g03KcSC9PEeM0uTaddPskif63WQmSi6eQ-vS8LaO4LRRF7Wis0QA08xB-ntpqU2kpl0hjHkIZoBDzM2MOiWwWdJSMssSS6lkTTlYjaY6gVJm"
"Q7zMOTMw4W8mGffgp4P-8j-5qFnCks-lKA0SsDCo0Cj4XqRXFwsKEZ2p9caGEr8e3kprTqv-vxTeqBO5WG4CkryMeyNSZsH-8XwheEhDgvBQIaQWddbljxBzBsh1exLn1G-N0VPAFI6zGhd7WNM5g7"
"5JKP5Iuvl5pJhREdaI7ZSyGsIV3ZLJdjjnBhiQIs5nknX-wLsG1+Uzksa-FnSk8LVW5B3IDta2X3TMaOtXjlcRCymdHepZd1hcy0xGnYKZA+QfTSszWLoUZdBRNks9wxLTYopKpHKzPCYO4rr5aKZJ"
"ToiDTJZ8TQl4rLjmNdrf-+HJomB00tYZT+NfQRaWB-9HiBiwpJ0RJbKvrZChIP5oZeRNZOTItoBEPoAo9kpWHq8CrAaROBeP5JHM0ZKiSW2LVvZiPH41dCB+d1sOLdv0nozNMPKfdJDM8RjBVBgtWs"
"TXESkLvKGEPAFGbV2l7sGk0ZhTTtRRLs367GKD0AI1EO64OrGh0kBTtQowcGP1S0o5DRfatxD7OI6KSAVLI9VKLqa-lWqQTgMjWgs28rgq0ngD4HcseHmoqHlYl6M9H4vOTcySdWLQJuhqIYxc1yaC"
"CCZzRjGI7jJE6kMAK8YfI6BDB2Si2GAVA9H+bBs2kDK3akVraI7WWZYQ+ll4mZTaQfQRUNEBc-hARQcphEic3nOIudaee5qkfKegjufPJFNBJZATJNGdDQw6NfVCQr6dbDWtDDXynBCv-mVtlKzuHO"
"PEW9y6FQBR06kyYnslRLENZyesOoLrPiAlYmoLGXbmbtQMztHwWV5xxYLVaJzCApi9+HwFFNmk7M+aL3YaIfTn+NVGTTwS7psiri0kTkdeMKTTqwtlt7YTVsi66u-n4dZXjD6Udv8hJD7oPWMS0mnF"
"TjASZpTCrzdbmIXNhx6FqEBh84yVwKa6xwM-Sb2M0xjZUsyFKFduHRZjWGWkxYbBFFTy6nUEtdLx+TRu22XTKbYilao3TNC7hM0WfLhzxBnSIEwNa1CVHWpsQFwpoqyjLpByWm4BQJBlFzQoNoql3I"
"zMm1jMwBYOJcIvgCVIInEWDk6SztdCSgC-JzbWHSx69ijKEweAhCtwrzBContmkSDbL-ZKzTFaKDP9uxzGPwDyyJjmcPHL8Bo3eYKL4ZcdEMllWqipRk5QE4YM-TthEVCqn3wsPkxlC5nEUHr6cReC"
"Mpiv6GfKLEA65SYsBKNTDO+QzF-AoDUUgSnDgDzuZzErO046rajV4mwVYCmjH2IHJ67AxN1JcFOhRgC7w5RzgNRLkGGG4QbSPEBtwlnnE7B8qnvMuFp6QGBTl3BFKl1m4QRARYeYYd+pQIYOO-oAd7"
"DYpXDg3c4miIvQRm3VPD7BLmInMIq2nvZ2dIxLaeANbe5g1oi8HRQaBEYAzh6VgSGaFnFZwBQTpJWPeL5KIdmguMIlJjAmjgMmiBEo8xmQhLblbzdxCqodp5NNFEqLciclCD5pO9xf8+skWUNNGDhI"
"Q6-ytTExDpgdNMIG-BhFSHGGsHVjcNCKMNXf3MyYZPJzDqouzMHxITKGj2DLnCDQ8LioLE+dIcdY2tE0Zt9gWq+AEZyJIVXBQLNsdQdVdcsdIuAgrgQAXYaT-UlMNnsUWwAqUKxAsouS42JaxWNTWp"
"hEDQ4OCfx61BuCU86WulWFJlyI-CrCAq5UXBJoWSQwHcRvNVGTiEwkqaGlg6yHzcnYjisqcngctC0mATgLwFjAAaNhoG-RjPcgNDS07WXpZOfX2TFhSRACiJ1RZFqNCGoFCQ8sMQIV0VHcDWwm10TK"
"MGrdTKxkNwXNqqAUelnog0wQUNQrzigMNPGEeBgccDXgNc0OqRwB7DzEUWjycDIc9oHn+RemHBB7kUw1SKdsReqbxiurHTuOnFaoaN9aF6oPAgjLdo9Xn2iaWA4p1MRL2MCx8dGcsWIQAQhkYs7l9c"
"XwUBXUlbAQGKYwmNjoQ1T8HHyGFjnrQgblK+GaiSa7dGpJYBqAt6GM8zh+zPw1VYuJ4ufRNaKGcR+XrodtAGI0BLYMQqN9DM6kELxamCTSxpmltj2Cg9AEEU8ZEOUqq8B4l2zfgKfJ5uDsgc1AKDM0"
"7mjnheWn3a5o9FJhuVLp5-McXi0WbzSxh+3St-D0iit2MFOmm0UlZOBgKJEUOQAhhaKA-vcWfTHTJJEQE4skLoFfKPoReGkoySrj3+ZjTkISnMumH0BZO0I3jkIxDoGuGz0MoJjPbpPBQMmazEiy9z"
"zu0MFI8hTVyp2QxbyWkOYjVAcEk17Aq00SFZWUlBmYA82EzDuISDIu5--BxmdCzqAsNawZI+NJyHARUI+Vyga5CkX4DchYQvNvrwLoWhXHTnsk7asAWhowb4s4-ImFuDjbVy3geLngyQ2NPzB6Gibb"
"VDo+kf4mPXTAfHoUaJHCn7EvniDikVW2oMLnQ-nBxFcJJCpIC7H1AEHzM3DXuYt44aTkp2WQJsKw8OHPSVetRwTSrFHtpL3SM0gFdG3nnAwpIQBG1PGnjeyQHTYAl2D6kQf1smojoLPaciXtlT84X0"
"gdkVMGAeypsksw4X2J7upOtC95atFxP+pjE0dFpUlszbspPCzERwEiALDjGJmFdHsE5THWExGTE8KNzCQWbH4HvaN1gxsbOSAS5WhQIwj7LgGk0kSUBbBkwIwnnScEr-foLJTL-9c71kRvleqrjqKO"
"DV4BlHxJE-ZztepQqzzQuUkZU2q-p7QZQSRihwi9zXmtpGWZVbFDW5Tkf-+L1wds6SHWg4KQU9FkSkI+Bq6QM5gToGqy5KmoYQrBIxQeeuF0pq1ygmwyB8bh555kxqTMBJA+oNJptPbPg5eoRGZcwc"
"rI-XHEyUKL6aakpX8bdgJB3OZMAjlGmbGIboykyLNg5gH1Y61ob2KryF3Qn81Xs+lRN8UlnLaEigwQgKzr5l3V2IOGCFbI5WM0g6G11A8z9rAFS5yDxwylFaMiEzISPsP-zvJQCBIdVIWGu-1sREJq"
"BN-xJ1MKBFcVPQMHXb5m3JPKwwovNVhO+IOjq6ogCSZlGyMrlW7-HFA5wKiKw8EkySrTOImDlM3J50AAmtOqPihYhulHhJwMgaP3yXLJJDZbMDHZBjD4ujyIJYaptrc6TO5oLhhZuJLnCrLE-s+GPU"
"cUzuKmY0-Omj2cqP9CHDzwgATplZomsz4HAmDzUzdPqKbEsKI5yiX+ZcmLnSbW3HWIm8IwRvMLA6lPj5JsMGSCBV7GK6xXOxSajaWFlfECMpL0VFmkAyMr96rmuiH07coCwpI-ks8KLUDpFTtYAoHy"
"JO6bTNLQpcxdlitY3CwzyKFkkZ7JAq5k2nHmpfnJIm7pKofY31cfo1Qe2GqtVksY+NHgCTSTRslLUcvo9KtNzQ1POF5syRKBKorghkPP0mzezZBQm3oxqAcSB4sNsFKCigmNpk8MURcNw4J8elqPQw"
"M2xkmkdwpvdcTuAlwDNhlME-4XGgeGKGTC0EKbDdHNH7zFfxJxiqFGDNVq26dUlT1aRlOx2GZHsKAU4i+30d-mcq8-9Furl+CvwVMYp1NkwGEVsfCEhZ6HpkXret1UGgiJA+18hk3Q526BOuQbCaSF"
"dnGXCE2bYEFyadr-z+iVmoSoDLFFI4Zvg2khn5dSpS3ZUBWSAu+FEGLc+w1RSqPIGSLA38DMhSeCiD9PGYKRzoQXCLh-7joNBaqpCDhtxAJLBdH2+Du4VK+NNHE6MLDLwhkAVwErZmqo52xSRBrjY2"
"fii8NVug563JLIh7fQuGLCcByK22FqG+ZYpUpoCw4GPorGcH2QQoLIy2II58H1URoVzKTNJgmdE1tcs-epFbIaFExFfXHcEUN4vPji6OECV2NaV2QX6YH-tZkvL+ahc6ItwkQNEp7yCDLSraIC5KKc"
"TQX06feRYtpCZtj0MH7gO4bOLy+Tk3CwqLYdoJiw4210YFDrNNlWRdOctUzVJAtgOYePamPFlqkHI0RIXPEFB0WRNZBBQKiTR9JydWmMzMpJHaOgoAObDNKaCPoJKqXQCSFkKR5fVThzA5mXfn1UMW"
"TfxfiyU5aAo5dWImhmUW19CAsk2xTyT0---sh1MTmDa6Khl88Yshk7mtDGzyRhXy4SP1YoOc4dDUY3AJ7wafwtDLOXe7VcpWLYwshe-q2lrAKMcFYnATQAJYwzc4GYSSSDCBsfC1DYAlFwkFjsUi-w"
"6lNB4Q3hzE2kZT413rpwIlOGI0jXRUUqJe5G8Jcqx4SbbJuY2k-KIqSJeXiRO6RalQS6JIUYggfcgzug1H15CKmDw3LHJpHLH3yjOp4kiSn1lG0ZE+GAgbvHr9JviBRdFsl1GhhaM-NzE8Rh3SgOPJ"
"nM04OALrCdkEqv-95Lbxa2mkCfF4XOhABWNhoJWjMvLR1iDmMnFsfjouvhQUaey6eRvB6yxKEcEkCVkEhoK+IDyGc1cTBLp2TQmXsmOfwHC9iYl4ilnAg-HrEhK24GiwVtiWhNPIKj2NNReIWhiQCK"
"4gY2qBIEE0UEcGMIpW9Aovp8y6YbzOB-8yzSH64nw6gqTNSccB0AZUTlYwiWrihaKHfBgO+kZFQsJsQHz-MBJwfgMVpCJcgdKZQr3Q4XAGBXBnsjuNALbIIY0lzSRAPmEpSEX52XBuKMtFiWgTnYqo"
"eiip3iiUpAJZQ1FohEjsaMpMZblaQGadh1EEsADnVtGCYw-KY0VLGGDHp7fyaU2DlWToM3yEVpllESoGreJRO5UqMqimLW0rhYuzZFTGGlbp4-nCBywGcxj9FBJACcKvxJtYLNcT0c1pcxdx37lWR3"
"JAPneFtshGKbgubVNoC1IO8xQAByR8EVoElwzGYZIayaYDl3eCRHqUMVaZLBDv8G5JAKxlmVw8QkVxcHoCAEukbDTmkpFjwD8KT8IxkzmAgWxEfwscBNI4JB0AYvFBgIig7AAZpgZrg08HiNUTCAaR"
"IzTPqxbUP1ktOp8b--7dBXzEqmhDu8hgRMGj8ptjSZ5X0AebGgEhXNnJ5CVqOEYkTQPAPuUS8xilxCIItsY8OAJw-r7+7fg0WtdHA5CBVb6gtCE9mEULYYONNlqIDg1smABgYtGZzgzDtIDUUzc0KH"
"84LM3Cg6-KL4VbAAt9sUspkcV-56KDgiQ6ETK+FVAENzQN58Cqbb+cM5qGpgo6WQGSbyuTnKokS4loS49-iGybTiQvZTk5bf1MKAObDnM2UNhk0aES4QECEEohDqM0SZbMJ7kf6i7zZjHW7Or-+t5I"
"YyLqZ60RlXxdlYTnYFxaIQ8yZlbptYrTWU8sRgVUQpol5g7Px+JZurVFn4qIC0kcXIIBrbbKIhkJnAtaVRQo1a0moHkYCWJsf7Z5yjKED0V8UsFQySC0zUe1T0tbci2cNAtiQJS7HZo9JMaqgNz9dn"
"YWdLYgZgT6l0MBGmf-9DjgBhkwibQkMkmXRX464HDEKYvIhK4aRzKOsuWlq+ChEVCUDhNnNEWmQygobp45Rw5eE2i6KLtHwx6vrqwWWwBoBaqiEi-0CwsBEodxJVyz+PpSJyC0mfCLVyr-7lWTxhEQ"
"lnIgjgM1jI6jFe3CeYM15rEaFoqFM+iLTEaVroiGJHRc7kEXmsWNRgwkmS47OaQE4kDUBqVpTIDnz2uO0YC5GuL8CDuM1HOwMAnMNUmO+9mpR5BRH8fnWUUmgZieRrUVEQHqjktgkMrVWAsqaFCqp0"
"hMRiPA1bs-O5BovNO0B9W2yk8PnAcmghoer2IJmszZbC6EBIxUoVnFpyQYHaQBHSV3yXCh1lEWj8viLHHuiyzZ3Ndr5JREAB4xmKuoTgz28ul42qkHkRn+ZAoskL9Tcp3jqhf3nDhzMBzYrl3yKNAx"
"0o42ZVNQLcQ5-uZEkTDP6+nxsVYEKcFyCUDAJbsUmWOnBgp7PP9cTC0S+lZ4XazkYDlUUlFUR4pp3IYh3C9+6XiaFx-56g0AsODAHoUPETQDc4Oqmp1jVgO7ozRHBODYGuWFQDMhhDeUkgEUFyfwoN"
"6YVyFQlk2mOHMSjG6cC6+cuPBBxwlRoMYJl45-d2svCrLhOxEzbUwrobrDH7aCLgp6hu5cWmfZ1Pwr509UJCaiLoIh4n20fbCEe84cowqIxXh8KZqbxcm15fIavgmlQIYpo+YAUXJkNdKbdhALcsuL"
"3JhBVWX6+UOuoibc0n3qNKLSLvenmR2WfRk8OIOow7xUF-wfDnl-60hRzWJSZQPMpsEjRsYNisHTUNBsAnrafooc80AuGXGhfrGESoR3GQgB1sRBHgPOQZRDIr8TBdxvs0fEIkBpDUSksVkmOwRTcf"
"MsweDKO7qQn5OYIDQjknqEVQ4FPgVb04dOQhbSMO0qxsYCoF7CieFsJeWYmSJNoCCAQNUpi9exnw7iSLA5UMDLgcxZAIgXDyVFL2OrFoimpW2qF1M-9nBEZCBgoqKb2xmCnkW64UQ+bZYnWhmPAxyi"
"c4Ox23DvFhsQHHrZIredKa8JUaEM2erFwi9SP5JRdxRdc2ZsYhnXFZwGA-F5lM7l7ApfEQEtDZ3KBv9zHjQk+pvxOleQBGjBaKNGuhcAEnq6eUGhXs5ngKNUuI7VqAq7VsKDhCEBvmRmYNuYwH1U2c"
"mPCZmvdELDQV4eJbMCsRCAwkFB0TK-s5cLiJtIrrlDVXJHFYRGc2B6sVDnTWDw-OoA0DVSymNlhRibHH5gsxoeQvumAyywNVHGWFYK87Nwa8BDRy0V-U68WIlNZnCVckP--nphzkY0u6aZdjMCwOGr"
"5UndM4o1DLWhCYfBt916aWeB3NeNUrxJtBsY+w4GqgJQOdRw8YoPeHUeQjLWAjh096M9kVB+uPYBYOcDtnjUhlOEgCzz50woFOYw06IBrpQm2UJ-3ty6JE5TUgqtBOA7WQ3A1XPhWxi0rMVBNEHtzn"
"gsKPIAsW2vNp-ZWbFxP22MgFU0Ij65x2lCCfOQ2beM8FmPLjEEM6d4AIUSykSmA1NrTrYivqp1c0WwqtRH5MzC8Ewioh3DBZ8qITh6uKhJGxcExUEFIy0k6i8ZRCgk9BiqAZKFahvU5EGjFqlyocAC"
"moghkqItihamUWRdmV8Zo3GHP5UMUjy-cmcQ-fTUATSB2Ega4zZj66U4t7BiTauEFKOb+bwnO8UuXAbfF3sVRYDs3HPRA51CHchLJNi8xOInFAwNDX1KJsEQstZRRLDoC0O1moCYUpYKcjsYC-18jD"
"MAgTPvGqNQlS5fiIUO5h1QmGtNdAThL34bwFfEzBOlauvb+yOFy11DREUEPkT9FU9kXEwAk1iYNFNaQmgTQRxnhIgSXmKWQUWtvyZ95TtDJiADS1ksx4Yb+04QxFQweYAy4dAh42bOSGy618QEMxTv"
"DVAaDCYA4AoIBrioZMnWE+5pWNWHcQLSAAnFZea1GQL2wGFBaxVJkEdMgv1LmoCQ9mxN1hEDQQlDUOg10B5DL3YBoZNy5dudgSNRvebut3xgGE9bYuceWWBOvqOOgItQCF6BskuWUbeWmCOIJplCu0"
"TwOY0wpNkWyB4x3TBRaiohBMYBx-n50MwkimtOSJh8nNzWYiz5uNoCOCw1U+WJPgxXlIWvZUTVkjPS+gKESdphM1qhBJjMbot31WDxCFRm6A7jNcNeA6hMPorJ2dni5xNe6PP--5k9UwEGwNE5NMWU"
"mCIXglixk1mi8mKPGwqkxVMxq7GDsSoSWUd3TmkxCYpELl10iTAx2JxtqvqRdQTaJDYXSBS3x04bpKwiUhk8yLFMndeZZohjki9L5omVcR24ugIScoeYYl3SQQhRg28G6Bntfscd1fVbNcKgwFC+Tf"
"Q+TvOMnL2yCWtZGQmnlhuSaWwIk4MPSFFqFJCQPGqVkqNobBMyjSAPcG8BHf4WTWLrLEa9UzmHDFqk4ZKPcPKo9eVxyAGkPgR3oKu7dWU6yB-6HDLNYlBPskOBrQy2GY95gyloEDXNesyGwIppq2aI"
"oqIfC6ZGRLZXK42bWWqaTrnAkzfC35YaL1h55JBpQJSkT0mJElZoD5NJDAFdMeqIIwnpMEGQNgjDorwAncF8DexNOBpjK4ghXwIKs4q+D2AM0LrE9uOCY4BanYeMCTrwd+FxBeIknS+aGp6pV2WHUW"
"TIylSAFKkMO5a-ldJuY4q0EhGeRwyKR6uwxkgkvB0fSS0FrzUdgpC+LMGi6RD2EQSObBcC7lcwGN8oHLSYlxzwOeHf39mESCLjHlpcY666zJZpCMUkJY9ktBSPuXLexNewldjFHJNpqpk+MZY61cur"
"ygNIAF-jj3gq+VgEgmhJOojRBX2OVQmXVQk+coBsUnrYXJrbbAnoOuwBQ8eKRYYOamvwOoeOaCc-ldCyECD8pHNntEuUgj0aEpAbe+xzB+WDoDySFMtjPH0salX4qPJjpcG1Z0bDZI3jIk3xDWJmxE"
"LKY2HBMidCVYEZKGaQDhtNGXyKu6jlXXAYpdB682rBJjWM6O9quL45ciLJXK+GaZzlYfeRAgbfPrqmr8GEE4hpHFmqpNQkLK-04EAtMeBUIAEpUML6HRzWOP2UN-U4VEqkzeRWXJ+2ILhm0FEQkDl3"
"lBNTjBkW9rQ+mk4e66+ha80bH3EhcLVVRhgiArCrqJp3EqkohgOXiG3DaINXR6aSwbwyTC-MrZAHd1OVWoa2mQ2DhqIgEVCYUqsUauLJrEINT0LVSSCxxZszgDhuRgEM4iCxcxFQw9oSCnah7H5SN1"
"sTJw4iwBQZiFvhI9DBWx2yivRyc5O83RnEjzDl1S6EqVhgjg1KJtCSlELNSG87zqTm0HYSL4ObatcJDMulv+K5XzERKBHaDCxVBReFOWkUiyZpRCUialxx6qolcIneQ02DuNiENkEh76l5BFuUqDWE"
"wJUteOck2-w-UgLnAkejYYWGwyeJH7oI5CNwCymgrKhcMvW5-uokXqI2xamkTt9LDRANx2ToxJPVckY7ChiLg2AlbgEw0CWCx88mPKr5IUjgswTwsHvV8VSnkNsqWjpQLZrTMxxibNRiWiRV+hDHgE"
"TZQFZUtIXAoVEa6ghb+EmodE6PRTJwll6qJ0NmTqRkwASOqM0-PBimcHPDgMPdB+f9KQtpbFzstDQVGlGjx1fAKJK+zylIebbDgw1EDuH-eowk3hEER43reI4niIZkSRtbW+FpvAqdc0Zz7gzw0wk0"
"N8pwW0QFjagYVhG0k0AyglX+f69Eerqwphl5G84Ibnsl-e4NeeDj9eVztFKKyp+6CizsuwG1i4wUqAvpRPhm72Ua9u0NwI-2TroKyKrtU7DkmoOwWeCzqCah-B26glfZqxktmPlFtYcck5oe6UYGZz"
"KuEsVknPPFrZIOVliLjYPrB4-MFY+d+9GAIdRFTkSyOnbFINfQGbnRNdAQkwZGqFQ67kF+XxMelJxVkbAfKh0p4iimi+EWEhFxO8SlAwDzHwP9CnbyD00XwCGsqpDJTEUsXZHZc2UkhdpmbVIZn5Ys"
"T6no7rc4xQ8Aob1nIVVVy9Z2UNJnRBip8yGp9sRxSeGIHEh7J6dgHcLi7hF15Ysyil0RoERmGiGeMuP+Xwc8skqrjSd7njAHEN+KFEwZeGQNLDkzVE09Wk8JFzNjs8izGvd3DGSXUsJgmA4IduYI53"
"AuMalRezrj01nPAsKM82rahsIBUhxoTw8bwJmKrYCLWRD8bEpI-wKfsuGYVjpfOAKGPEvTatxNaqVnv963HnhOGYEYHurBMJmAIWsFlsPMT+9xpGFNJnsE2EAkrgRAZAvXQBivqEujKl+LcY+DrLQT"
"M7+HM4JE2kIDNQUM8K6nPdeuUPGkTVnRrVYAluV-N2XI9AsmAzuD0s4ciu1Sc4gLDHRiynHWlsG2eyFcENzWcrwdkKPmp1YU5FwkdPrxBKCEdFiMxqpr-f29gwSMuNXX5x4pGuM4bWKrmYZw1QbhJo"
"f60t6xnYtAkS0Bq5HsFGWNYrATQ9gggxT5D3S1leFBeVmh-otENxAWOmBWucBhtUMhA9-qcbKuqF0-GKGappQV4hTQ80kpIiBrCUybKC+7ZkpChxsUiRgyUbAWn0LN1XSBOIATKJWDg4ZLrZ+-oSL5"
"ojVHEkejCtqIrXBy8nCFa8kQun12xmEgm5s4NL2R5xERHZLpwm0ouK5MfAGJJfkQbcyWFWHP+duOn8VAQ3jXWjNhk3a8rOcM6MoCwPHWUFkdgtzHGMiA6cPV5mSolpxsqFX7RQdSayMiEIUVHdDREP"
"8-doHlYc1769gEy8mL3hszGxtUjSYKwbTzr2Iv0TevpLa-Y1KyeIYSytZEZqYOJRYK6iPCS46sHGNGuh8ZriN5ArHA1JhhwqeCtlFjW6f--OxFO+IkHSUfLC4ccJ0XKIqKKX3BCPjQB4cvZTnFF5rP"
"AsG+gcxHZo35DADHUUJSJBBqDnufq7UXKlK4SZcNTQcsW5TFL3mITLeiDTq5pEPbM7UYoLKq2Z3llaOknv+glggwXNclq1iQ9PM482poYgHitTp8F3-sNXGAmOJydky9D3NNuGkiSVp8tKQ2fwjfMU"
"FcSTPCU6atLYikRGkHh1jAsFwiB1JgpLkLWuyn9-Mw0FGbjYpKuUfGYYHtgAkX09cmcYIIkCKvUpvVRd-GXlW0Nf9P3EBrGqOqqhhkISQcoX8JUl7AOWuzZfyWsJx0FZRhJpYOB84rNA8jq7evZWLS"
"Xoo4+PqGZkkXWbBdKSgGMGSYkeoDsxkROZ+qHjy-AKdJICVvAYwHDPgCbGWxVSjicPWxtuHpIAsWaqYAKcZTxe4Xs3tAfwrQdTJ6crAYQPVoDnxvUK4iKkM9HAE5KG5TMjqyWkndScJqUAq01s3kOX"
"1DCCCAoupxCB-285vpD3sU3P0U9AZ+GhLiaqhkA6SQY-ETg1ZnIApuYBwEGUTpcGAAuwI2kV-R1JZoBus+2rXDgEdF8MDBGVdIUmMUqiBo705j0EDp6jAbdkl2p8g+adWgoLwE+DJMfSUnWGxpUsdx"
"tJIXmeJrFoyEx5iKEJKKApKmlu8efksDAQdMPHLXyx+XJlsh9Pio4fTX38HzrggMS1E4fVuibVRHQbo9nIuIllgAiMcRTyVl4CLycXJyLfQGZUQmhSFjh6a0LPKAcVoJGptT0ZBadWtqktKMSIcETW"
"IFiXOVoBEo6DYg8lYKI27eq2CpBSc-L3WrzT5UFmcLRhknLdLRarLYNTlG2Mpm8ToHFAsePBMcci5mmtnwmIcAH6Y9ImayAuoIbFTRioov2dmIKQN3jwUiYmFB4Rx0GrD3vTpJB0uBbxV6WL6rJ1tl"
"Rz7OLUDbVQ74VgyWNFQzVocMN7C5IjRxKpNbYNohzcjCNIHVVTIT8uhhhFDlcOVhreurZQNGsTza1JpYrGAraaG0Q3X8WcAEB9lGF5d9wbNDHG0KnBOdFeGiCxAyoIiNdz2J83ncKZDYZWrBBIwatl"
"1GMHZLPTELZJcnqzFcuwY1SmaZOSUH1FMYlpB7ZQbYAX5rixmgiG6e1dkl8XLRHMzui4PioyOIgyNKaRSPal+GyXiPSxlFjGhmVyw+YdWBwE+hGcfNWS82PKLulGMCMhaJNAjC2FA0xVl-UyIqbBq-"
"SpsSsjDoANyAFyEj4wU4STmd6aK8-yvbYnq7qZxbUSkP5CIBTqis4QQbaZ8HNC+wozDFVV09FpiWgTlPlVEs-oMRBF7SCvInE6GtMwmJQZmePJaGEGTK1a02wesmidwDudPHg0bOSmHMTKb+BAUyVE"
"QxDd7jCJh4Kw0APer8ZD8XTwtuZwTBCIMsWLXVzlhHw0UhX0knj0xzKQWJSwYR9Zmgp+YYxDaKnajGkC5HZdKUqIDIRqcAwiZCCXcv-z+6yuERFgISZtZ4ga69l01pG-ocLIrp4nW1APCXQE0SVGg7"
"sdwyYFeMj+LEnpuBoj26OkMRIBLy6-l8eZNNCGbFZPVMDciTxiMbJL5KGlpaifdUr8rD8pG+Hir8+yjXhbRpuIigTZCpTWgMyqHdFchZqfg5VhcWGat6jv30RZlMlAIKo08A2NvOwMlVwE-PRBtxEA"
"Kk6v9pxQOwbIaqNiafo0x07OU0KVXfLl6VkZwjKkkaS8ICr42aqlwuPnHPI0uL1YaujpMJIvV5W3lMkStKJAJxTXL4Vh9fAYsLnJEcObrUt5FUUdBPahA8E2ue3JKyVaQe9DDblWmlNvC33R3SqWMi"
"1L2IKJ+RmvNDMTKg25zcrK3QMM5OYQGQUKrXTnrSYfOT7LzqI4sVxUFtNKl0EYKnlX8zJlFw9vxqLT3yQMeZ7o+rlg9ZdYKSKSGmA+VhPCYnfs2eDYLRq+ICDIdfZTQRhEA52elO4XGJ9AN2sJkorS"
"d-If8PIRFaApIA9XNFQ6z0saxkqm2sUEEHQuIQ3RmyWoKXD6LtDFvLwYEutjpxGrkP0IdDAE6hBmG8rcJJaARGIaNJm6iP0OfDmSUsOGDlDsKH6uGuAc5bJY+SZ4laA--DsMWtJpwlfJ8WpzQ9tAQU"
"fHCnBaF13DgN1NSyV6SPz8sulNr8DnuR4BdFHSFfp2SbnuPjN8KdRpBfbXTjD4QdtrS0AjGWKxMLKaBM8JGDmTTDisDEQERrzMBVb62xX8nNzDowe36rbg0R02KxTECcfzRJVGMG3PBPLgvMROpiqC"
"XZFnWqwdQROKpr6DPGqW1ykP11mcUHg+BJRWe1Q2i1sU2kcVgnQS2dUQizz+fbwlXKKRRALZHKZqOJxO+CTUcjshlTHg8-l2sBOYK-lCpVi0c4QhERMpkFiWkEIoBExZwBvs5eTbipYELSHkaMujgs"
"4NqIQe1njd2kbD0mDXjaI1jY+FV6hWekIyLuIIsiDajNl6QNjB8mELxow9Nb31tRr9cElPMxqG9OOOv5mk6jMN0IkhcVUZV5yC22iiBIGaYXJFFgjSy4HGOLQDJRrlFkJHoaiYaWlt-Xy6CKgBHDw2"
"Hhlw+PH7BSLUlZ4QOoB0VwSTzJz1UTjYi2zbRUPkeYhnEeurtYjfEVJDPQnWMTigYUyYd92W4F0XPyCQc+zikHfEFjynztT-7+GsaaPJJEqFgqZihZLfJJyqf0Q2ZrQjI+GaTw9PJXxCDjCNc4941U"
"YIZcUxo06DHCq7T6e-Ox4OGOG0BW-RI0ucrAslUBwFMfjzTIQhtVKesFUtSXS+QIKKCc0k1ICp8DvPWiHT7CHcmGSyaE1XbvqdR3fYWMUJEBtjGPP-wvR13IXkGzTS+alIi1yk9rqSKBoowcTU0GGh"
"FUoqMW6JQki5xMi8CDaZZ-hL7+RjbZs6ccHBa2CRJz6npipdlm6BRRVwlxkkHnRnoqPgZRw9ZdR6mIeWjdVDRAMEQWmbIR3E24QLAE67TZzcF4Q3aQjCEskgyuMujt-X4OPkrmCqaR8fK4BonLo9Jy"
"gyYtAlgmoY0EKJpxE4PzdUfFA+YS4RcKV1F8BXUw6A4jCTcawkcbX0NmBsFhgWFrWaGXoMMYtIgAV7ALEwCBMpvy5mQF1KpZ6PZF2CqULOB5tbDaa5HSTaWL4kYTj3aaY1e1yHC6ZNFDyg7Q2hyV61"
"hwWo6EwCRwlM8w958TnIa2FuohdKg7KMXIMRDDOZXEohrWOFE2KfcEOhHn8LFxjQVgNGyvXzKJbqOSGnCIWWdNm0VLbox5VB5KR2s5baNpTiW+2ZcFg-8aqx0AoUJvv4zLdwRFN2QHHyT8hlk5yESu"
"vOgqaKRMD1s3wNLjw8pXi2cIQZL2NJEgTKk56XHQB3AXn6n3KYARhZSWPgq6IgzS4TbDqBb1V8kTmwxXHWkKtkk+RzuB5UFnt+VQ85Isk9bwl9H0CgkpwyPHmzHjlF+P0YN3AwTVX6gKFJKistCmAE"
"V2jtJkLBLB86ARlliTScDKxmz0zaQPv9HhVEZlOPjsplGi2wBcE8q4-ZSk0UbtAso05+rVYBEIqKgB-ycEMiYmsaZSXAylo6zTL-9bWgwcU3zoytRQQMor3i9yxoRkVYRGaDZJ96MT2mb4nUWECzzn"
"w2yVTWvgBcsgCKNzAqJLmrN1Egi9rPYToMsloANE26-DNrol-vyTwzO9rfpTVS4h46sR4WWipEmtIOiNZZM5pdv+JGToInRLG5VMLVobZNZDlhuyuAaBYoJZi+EApqF8Lma-GlbqPBhjKSUI6cHSUt"
"UIgT89D4c+Y-iYKfFOV14lhnS8QPJuFjGiCDF8B11iUkE0Gr1oYFhaJEW4+Dx3R3SKyYp1c7KHLLl4zQUnXZ2qosRJFqfURE1lJVM2NHuRBVCImHcRjL9GIMwdVZGOQnQVFqI7BVH-jceOJyYfhUEa"
"sgnNan6QEbOmZ5I2MPhflFvpaPupf9zppDTtMS57gootDkWG8QN5jo6GqmOQcwzkPwtuD+bvMs7mNbMTC8DQTgqCdWz2vqZEOwuQsHBFgkGlLUadX8xpiWIkDFQ21PVhWEG3tpR7FqIVSDeFJRIIn-"
"lNFJrpRGWHoAyTIG9LezuBEY4CAfOhakLseApLOCdEIu4J4nkxHPNLMbJiYxK2aqyitMEaIH1ecBHuElRSjB5IbqywRLGKJzmfL12nYMo5CoxMjLNsR4Vhx2MCP0lHmGzy7jJ6kusiqdHCU+FMZQ6Y"
"wmGOeHrhd+jpi3JFiIrXLsNKf-icnCjmTS3AZuwlB4lDkDYMgllcJZWWISdkr8ag7Kz86uC17JINT1zLaTV1HaKnF1kGdgnHTVYFU-8PPwyHispna7+Bi5jC2V4qQRRO8f2MuhPzF6wt5LABgKYHKp"
"lJDUCLCsTwxrA5cVBvy6S4gRIB+EEOgF5PFndRIAB1cBBk6KUHtp3h7md34Kco4tHldOXbp8RLFYSAEx1w9wbld-+1nsCAbKBkQMh2-LAsVOKkdhKLhQfBT5JVAwLPHgSGVDDIjTvaTq0S6SPmi0fh"
"jAHZ67y14dfsK-ELQWfwEtbWE+PUDFmbpY6qgIxKQMdiFUEy8YQ2gEFRQhiuhv-l4tlFCDePSZu6UA-9ut2CVGCJQWmvM4NVcAN8nEdtV7OPcU7J6N7HGkB3xcJdPAUIDwso86h3INSh7LuglpnPM2"
"n3eGnr8NYAD1k5gG9T0cOvkrOGx6a+TKSB6H9CRf44HYVmdoIbQ4kiqWM4CORw854FiGiClQqtlPy2EjCqwet-oUAaHkJXN4eBixU0JBoHBFMjq8dbSLpkGb1Ba7DERL6rBzIgWrfz7XgCMRVRCeAD"
"EiTPiJcBFDolHkxAFy8MVW9-Hz2HsGksbKN8bgHnPbmg5i2wF7PTu0oleltqTMUx9ScZYzgwdJTBly4AYvzgwAAgBTRcdnMRsrCY--vcGojpy8vxmpAxBVONzUGGFVM8AwGIxLLhiHnynjFe1soSLZ"
"1l1e0GcAPfTVQvAJIm7zAzpHoqMCBcDUGIzOKZj9HCQ13UU0MHljEIKweHfp4qzAvSy4MWCQ02MO3OoAwk8puFmPkSg34OBjqimfxGXDhwxumnGBHVXxYjHFDcYZWK5pz2c-Z2Ie4JixFcdEDXr68X"
"zigOXlBM+YJf-cpLcPatB0ONZtdkDHOnClZLCUgLhIU4oO7SF0ocTfrDW24HgaDh7xFJdmnGUckuTdffdJDFvZtWnFUQrF2kdtKiGBjoJp6kM6pj7zNFjHJhBxoFohSB+FNSxecLf+ZqxSxwgq2lfV"
"ME4RnkJFiKETwCMwSxLyiDzIv10Xg4yyoWLO6GokKybs4DNCQhQtD5B91k2oOKAOtFgemziu0-KyTzBxVAZYRjWgQYPJxf-0MZaqK1RRAw6obMjGLjaCZqii7RlhbUgICAWVQZFRWYK1K4DVQHUIft"
"qwgKnigNXISA+Muc-hXdWOtHSIwkdvjbPwV9UnKRgDngEmcKefP2Y9fiBTlmjWgFJKYeayYUEomS6DXjAhOeW8mCJz9ABiNXkZLneCsaZCSF5eeZU-K23KT0SjMWu+kJXU3kVwFUiLiHQjPi66SbNq"
"goY6N4yPBZYkc4cbbbQIsyX+Ls3TxkMvyXBwjxenN55GRHYOEIaLgItNrAflTHpKXOwUJGsascDvlG8nbGQtF8KSAqLhN2GFTEEBm1UoPAaZm8ocMyRkrCYI1kaqK53CzsHEXoCzlJAxGzx4qgYsNQ"
"Anp6hsIDD4cYqM1Zmia3dZABGWgK46QiiOcwwI9cDyu2uIlSAgdHm73hRdNBBgwEiFTgLyqYuhxQfiiuNIJJMFVjUYsHFll-f-FHTSyCAzwQiMyWmr0hwTXIfJmBa0sPpNzgclwOKOTxdIAyfCGIrl"
"XnDUmZOKruemkWNgvd4h8PFMmzbbvLrBGFj4IM9S8UNA+CKJHgSE1wVtFf4uZDOC2wnRGHfEiqkJxy8uDJzi59ZIXmobebMeMicTNayNYZTff8w6xRrj5p3Q7JwF-wKmg+CL-BHDWQ+D5KwK8x2c5j"
"EkVMIPJMj0kOe6HY3NCfmOfVcLEVVZ7vcBmchup-Mfbn3iHw8r-yfV7bimj621hLu8rHUuAaPbmEMTu066zF2p0lWRz8l8V3o-kcf9Xqj1ZQSbqf1QvvZ64c4R8OfVGVQklNxhNWXUa+ywZqDyMlUp"
"HM4sAD1Au0-4KDZSewJytj63StrIB0n-V3-u-T6SYyWTYk+dAoA38ST8tLDcZ63kp4Z8d4HJ8z7jXLX5zcCkS3S5CQLCOKy+6Weixh+8ZcpwBVvLZTAeU--S7N09hN3q8bqcTAZXoqrsE5fXTIPkbH"
"TYAtxM1-Z1fqtb7E5gZVpzB7QAi5iZ7u0Y3+wOKcK3Hc9-y6wSUnvDxi1T4bAnLSYrKARUqqLkMLfZTT+Na2sx7cFOuCdQbhqGihP7iE91Rw01OotT-PxktKPBqaMg-6fnKpSUMXC0FXTfsMn4IaDO"
"HWa46Dvtny-U63Enx6wpGWhR611clkrXcZmxC+kZOR4VpmNyKWy2Wpf5PkGKQj+nsMxFY6HEwsxcXbLvIoDd+dFbVRyUznv63tcx62qPQ2He1PUwAKR-ndVoI7wc0ou-VTmA83azQC0iTxznkMDY64"
"mkDuj4zrJyHwjLIV2W0sXLQfBU2+-9Tt4UzA1KO+0vWBCf6YXio0JwsvnvkNV-6Hr5KtYf3-j+swv5NKf0rOZDV1DCIL3+KiY-LVlTWrsdosaoGpxn2bEIB9BdphFEynML9XAAtFMzkRpcLmScdq4j"
"OtJKEwxMSDOZsn2UpzEo-1zD+jfzFhADGGYTe9vhxJcsHDTTlPkqIIfFgSjK6vV9BhZ3l5fAwPAwwE6Lt-qm8HDOk2OPQBLARatSzcazXwaDB5CNoxc-HFfP2kUShv25QuZtsa5kkE8jyJa3sKJ7jv"
"4vq+09rTFtRi5eT1MgBwf5uGExmJsFSr1FhxHU4Er-hTwMZVaYnH0MAh6A08IKe09FK1xDNQQ24Wr8lYbLSf+-2agHPwfzuEw+CeTq5dJOWThTquWgPNjaqjWf4EP2Gj96fN6Voaf-oRo58fDnnL-K"
"SkTfwF10WvMOifZftW4WQ8ppz0JkIRhA7A8K4C74ptg02lg4rwsBkwBSCDrW4dLXl+k11h4tGuift6XNTRRGcqgPUz2IftA00-CAZfIRXbNVocSSHEw8Vg3PH2-Fs9jTNiERNkluHtMAPyQ804oBmL"
"MyKrAcm1KZMhNjREvwSNHYImmezgmAT5zEv5IeCh7dVu3EUT-99+d2+q72kK2FbLyKykEqfv8Y6lF+WOh7iu4bxZBKjAJndhtiqPQ3y+yj2VqJ4SCu1AGgmhBZSBnrbCab-63WohhV-4O+iax5sy6Z"
"ytNSxW07AR96qnvxLL-Rie01-lZFZLtCjv8XIA0YGlvNCBlJiPuYjluKu3h1+G+3oVFD4b0sEqsDyz97lB6PHN3lJmd7kXcl59diwLBDCIyg-aQIndWkR-Tt7if-u9achF7WTui27sBUe0EJgDxA-V"
"5S-kwAApBQ0appc3O8vb6Nj8LCSQGeqWKeDgkyeiQEhERTzqqNDTmjhUOHrnJuEhdQrP00EOoksDZAcVWyqCwWK5tB8nkQy99-A6PaenFC89kYUH-1uIErvzeOfK1d40jXSzbeVCHhdBGFZzLFaWpP"
"FdpOnYiJxllcoR5vBaPpkYbYSGSB--U2ZE6DtcTRGbSIxbR0XbpFtDjPaAf4F9Zf-9ya-2LT2VL2oU9JtHO--kQxEsPUEeDGbBwM18hzXnMnSJ0c92tTeZDqt3IILaOSdvyi0rqL-cYTElmtDJdyow"
"6iSHxEShSAmIHkMNCOR9xO-6ncxFZqoetroLvZSIixQaGJil5UnkGBuOFEFzszItMvV7W31rP8HFIB1MSJTb3KXCvVIzQCiW3sBJoqrXyq9UTdmiVn6BGYslBrFRrEeB5bSqbTSNp2bUatIyHqv3eT"
"wHtzwfMdXClv4ngAFV97nHCibwVJpTsltvSjmUpbTQuczBPI27oQIZwxNDoslozpWQddtybMr21hfOf-yeRBIpCJ7XZC94+sQaSoThuBnclygTi119-+RjP9TCe24fyb9wvaBDf8fWAM4gC0X1YS+U"
"1M+a6b33EySU-Mc+9RS3lPF2hSUZLfH8s+S7SLmr-buxsLMdSIvyLQZBGyIApGhOG2T6jTzUP-K6EQuEm5PRIPVzguH-04JkIDZKFucw6YkgBiGaHxtbW0fK4Pet-6eAglFg7CK9baJB5CsaIsJK17"
"x-Ac5nZNHI6ASOlLfspsBNRLbgjL2wCdBAPeY0UdWlz3m65kdvP43C6D5kUl0G5l2f-u+6KWnv+GMRkfZKn+Iquk79xGT01NHbScL4NPXf-Y7ofsgbu+yUGMVQU9inkTEcEyyS3-9ziwSgjR8rHFFl"
"ht655NH1WGK67uAm7rsZ62M-2M18hm-FtoCtYQS+FGLHSWvJDW2gljePQZr6jFzBUyK6lap0HWX5hxkKCugNceA8NhXs3FoT9vXfLrsOjiDqYozEKp1F0nRRiqRtrX9-j4YYDKNM4o9TkkdDVUSQw9"
"Ot7LSJoEY3JqJOFkJWf1-O53fwfiz1RIVQBgSkZSmnMhHsqyoFxcstEdNnVZoHmIVcP6X2jNlAODXOPFtoT46ja80KVZ9my8zbTB8d-H6XNfK3y-HZmZmy3OBM98rjNxwhuSUQc5jr7mTb7DRl9M12"
"ImZW9zmc0jSALi8RdT4gquVcAPIrwtNnMH-+ZxY18uf6VzMyUxr56SyBs1ykTfcMOANpbiYb-d4L4bhfUi3WNYYF6F1KMivR1EQz5gkDP4ED6aD8kaR4D-8+hZF-cZ8xpiBwhd2ZoTAabtL7Sg7WHs"
"OLO5OGX93WmChd5CjvOfiTl0bnrn-8nCkMZATGu2DSPiq6pLj5XQho5RlF3UK5GFpElQxfbqNmcbpehjqKYGTDOeVbWRUYwIuh191cYe9Jq8Io28+BmdpL53+Fqz07n7TJZ3Matof236iJXeA4b+Nn"
"6Me5w0QtJ-4vO5j1dZNcRRwJPlWLvwn27jyG48PiLHfc8W8hxfI5rw-IARJf5xFFgSPSAommaDOyvsNslVIDkaZ6Jyug2Fd-87hy8DfZmbPeDli0-9KJ3T+tYJ5H6jmFQr1enIf3uv7Td+1HdiKZQl"
"zApZumCrWRRWQOT+dygWer3AaNpP9yIxi3z16WkKAP4SbT1RmIgyk5q-J-9WNtPFscyIQuoGOZD13Pj-Qdmg2TGTE-q4cDkBIEVgIbS00AdzQAm-IwqsM+xLlCaUI1M+ncZGp52l49t-GhYhgGNjGP"
"U2zQVoJPxrCmkYE87WZTjbMZnsssHC4HArRvhsRKvsuuFyf3VSLhoCAJaV38rxkwNhP1db4DxLxJurmpO-ByAdp+5NYihd8AVPeYUAPBjwtoWlZSe+aAqbl1H6alu47G6qc0SaMll3OrpETWTmOkP-"
"0NnEUrG9g8BchUmRzWIrgodjC6I0W1qcikaf5233mB86qCW7OiEKLETSEoOkKuumhudNRlVJmWUee-3NHGRP22bCSkBlHF-wEOCw1LVbbGmuTT3WZNTIsoBHmioQtApucghqyLVxf+zhSC4sxPQBLw"
"NpFE6IyBeuiQ+E889h40fLBpJHHV1-d5+x2cb9m5wDaqhwQfRwmQB5KNxK5aRegoM9nuFjYVYxiQrWLulIXDcZLXQ8QSGeiwK0AYHt70Z7WkpE6j8jn+W9DHBtpOzb30t8vC-T02Oa5HGFk+0lNZ4V"
"mIWVjYHEcEjT26qKpouIv6nsPQNIoFARk2hIory0wHff2+hcESCWpqpuiZW-8SULJUTp7UZZzFw0Vh2H+fpd1S9+cQ8u0WQVpROUKPsYMW0iAPG3XDXV+abL-Kf3eDNRPuOnmEU9JTBWiVjchgcFnN"
"HO-Lr3WrWXo90arpd4EX4M-rLxt-MnaYH7fWx0UMfmXxjj54KdxwpuzkCrtnTTrlsHPUExDnorKo+Bwe1U-yaqaH0ETRP39cmRYoOAcPp+HHyY-NcKzPXJFGiATsIxbVG+NU2vNyUXzVvPsBUAhry3"
"if5EQXdfZ83vPgUgjPWrs-+ZwSwR9bkhYOf0UAqun+c8mXDPGxgXIdEOZ7dwi3jM9ExeWXKQQe8qqvbEVslLahp-9PVk5Ectz8AtuFF3TJPjC5IU7w3HAIVrFKD3+jJdla+Piwc6zMR+5Un3QTBsKg"
"vklw3XpLTZXslFvRn0tLYHvUf-AwTCcnoHm9ALJ6B3cRmDE5OJhu1HYcfABT0fODeEjTXFZR9+hR4yT8rizgVOVj7AZz8tUysQDUTNQYKiZjqo0CJAtr2FTymDgeB1OdU-WjpY9mIWfJp8BhFuKDAS"
"EA-n0j9vGblypQLYNmom+cV2lYuQYQWbVJdFw4KusIyloT3WsFxsD97p8R8rkIfLVsaD-9HbO9p+txQ+EKZpOBVKNJ4Ms4pMFOAJjijdHT6AgijwhdDwktSpyKRAbuYVFAPtBH--k8WGMOCeZ1BmwE"
"5WKYA06RDI4rsIWfbSX6dr-y7DyUP5mFRJ2gwvkTC0Y+4rBDYGWXHIUDxmSu5IErWcralLD6bxOEbUiyQpNY+U5zErqDF5vg4+M3rrAmmCySfkwCuHG5jLQH5tbdM-X7NE+6TF4XFMvLsiceIDlhMQ"
"agReOaQ5oOJJQcu0z8nQ7OzyL37mSoEkwfsWd3WMIykUGhUpc2cJDlI7RxKkVFGA5K32jUrLIjVgYg9UF7aNoRmmPzMSW7MJnkLb9Dk9V7mIE2H3bMV3OIHmPr9N6kPd5xVWtD2s9WOVQUs8hZLUBZ"
"tjLEdk9bCjucmJUY4joypPKyO6ksAZ--e5MOWMy+-FAoyKytcoMHyhavzG0MOC9s5Jf7dN7Lb+LEqKdoSE8qdCoj7sUsX4owL27LcZTPyFwrpujDr9B6DH0irLRBGHyg0LqJV-NWs-UxdNw4jdp5xY"
"6j6MIkjQ28xEJAmZaN+l1csqMrfvcEI+NioSJgyS6FdbRWMwEE3LDTprEwKWYreL6Ot1rXDjVAmsU1omRTY4NmLiQnpKjhZR+E3m5Zl4J0zQJcb2Q9TQYSQsDb2mkfhoAP5DGZK3alPpcdCByX6O50"
"njWkHhpmNO-9j0BA19nouHqs-iiEOsdZTpzkpIZSMt6zwCHFzuG1105XZlLwVdFpBYhovqVpHXWF0W--N4002VEceeKzDLXgGEsfCCpfJUzw8usPGrv9vBey0fkzSAuwBl9uLC7BXoazPtZbRLcemw"
"nBN4jGGYzRn7jPeQ1dIUoFVNluABOdlzYI3mf8uthYzjyz9yQsGC9kHiFareapxcxMtP-U3NEXIBqDRBvgbaAn4r-hiAYhIOU+YKN5wRn2IyRGS9P2ufuZ1P-QsIQLZK0wmrLPh84cSIrKjAQy9Rms"
"2zHEqRqIO+Z547XXy5VdAlNce-DCG+wpkdvGvuRWVTV9+9zNh53Lj6zSsU3heaA0HzfBA76Xvi87ERHCefjcRok2yk8J0AiRlZQhlpncaEo6yScUEkqzd0R+-7JNoP7H-9XoX0ImL6EQZ1UJvY6ymn"
"47QTug56MMrrr2sJ-o2nxmp8mIZS7D+p+V5h1IDQOmjq3GJ1urGxH5bconLuw-8ilhHvkI+Stpqs0CX-6s+BjrdxMaHC8m9ktHPZlchhRUatTzkuF7D3Ka2KWFn-XkpKglittIF+7hppnyCNPJkXjN"
"5hKNuMAtmDxbv8Fx7-R8PflZRdJCIxmAbwds0vK5FFwU1M+9AQ8doOVl5RNYPVMvKtHpr1GAATwBEII-hL8bmNRZte3OdKGcGnH8O-5L5OUaZp3FptKKRIvuUfSEcPbQlZuinTdWdhU+qvbcdWgzMq"
"ZDUmjlj+Tqq5M+cKo6F4QCwiZLOQn+5u1l2G2svB7W8wUeFfawW13Y8VyylDFaGcbf2ex4Cr+VEQZtkqHkxBREPuEKhzrkHSzJOE+kn6oLFxH-6dPOCvbW4yGHRjpbRNhM9Q1GExZHo4OU5m8w6adR"
"MkSxzCSL-tlriuNOIv-QwIaSZE7KgG4vjq6NmioZnXFJTBV2dYy62yB0hvMYTZneBpeVhRC54PEhQhmPrMo4wgXG6qWo9OofyW06ubCxKSLIU71xKclZcgGzx1IFc-HSKOWkkBvQsfRlgRIx+DwfEf"
"B5hxqE8eW2dxBwX2pPqorZ4A0a9EgvvHlJCEqv4U7GaMCcmzFFY0d02oeEcGJisqIaqsCgwVEcdUf9Do0Gnko02k4fQRWDxCjIIwd49feYHp8N+VVTH+X3uAyPsx52LaLcWJ8CueK9QwQ4SeSypCw8"
"tHxxYqg--l2cYJ+Km4Y5dW2SSZx8bjpPKQ2dv+LXykzHUpxYDgh402Lk0e4doq8vRL-vbFc0FLaxtMbeQEI9gDLKS7gRjtcBh0I5goXJy2K3Ynh7HkXbZRGFKzIvkqvJMJ5gRs3UI5doJMBouTTjmK"
"YYwXyPWsYJtyzCeOFJpN5i7R2hIZ+0pz3xf5GqBNPs8nvvTsE3HRb8Xq56BuvkzlU5P2Dae55BfdWBDW14EMMpgZb35GQ30nONfsd95AEVMQ2CndtZg75plKb-2uhITcJc52OpxdBgXkVWAxQmHwUQ"
"gCPCWiXf5mlwUz6WZBu2ejo1enklzhg6X4p1K4c3ivEULYw57z-3IvFKvisHiAuK5oQmwQgLkJW60GbQ-o5fWYc5mya4UqMsCIKthspXOPh0NcB7nAxywGrYf45JxeGOy8QDQs2SQTAQEjMnxrA1PW"
"t9DaFju8-1bN+Eui9ZYt29LcZqWeDz9UFARaZKdzW5lUyQIVhTcCgWGaLtqiOIkg4nwGJB1yYahi03T1kmIFfU3Oq+BlgFdSzoWLxEDOfb009CNdIgINBWQ5cxEWlc2Yus9h2N7CWTq7GF3+sZFSQa"
"ajKWTkXz5poFX-4vfgzNFd3eOcsGGTIJtYLVRbXFWEemjoSaT-6sHw2P8DeFk7esqO5EjccUoM9SY+qKRrGA6btp91HD2H9XjVCr4bwctFaiqkCjiKG47HnsJh4+NkXGHkuDiWA68xoAFwE6LzmehP"
"tV+WE+RqQB5bEloYp1c9GIZ4eaiS5yBuqybLBhhEuqHpZGfd6nncmv+ZMzh6u0aRWvwkkotAjA44pR6yPo8Jt6UGnTtQp6ReQr6q7BFbGx8wO7yTuZrCImpMx1Z7iCKz7nF6r5GqIW2VqVX+jwSCM-"
"K1wtTT54THaQtqORjEWq0DxHTZhFN0NhI6CF4gc9x04pYwxWW08UnQwkBqIr-5XEhgA7b5eWPmUlydjLRC4JVeExTSceSg5h-qQnjo3raEoraNXfAzrMwUwzZ9h9YmT61JgPXN8EOauvp8G3Keiv7Q"
"RJTzlznBw-PZ91cHa2FnZa5w2Rg4ZVcOxgctJluCsnnrW+ic-B1or-3eu5tHfQXEvBUfmAjRO+AP5PBKYd4pCw1ZkRLHOu+Dz+nc-AlYIVfKgoUxLahRaAYySSGFsoZBzGtfg20S-AyuD5YPSTGUXV"
"CUdaMfJV8jvrBhGjynqxmOJ131vH3nxtovlvBnQP-4PdC5763NSNthaQiC0irbdGUgNBMVT2klv08CxfUUEfD1rPgLqRDBZSEzAFewiJTLUP-2+LTGkVbn6R7TQHWqjVkzDiXN5FkoJDFBDX+xceau"
"-RvX0Ky89-y6dOYC0GUON75XC3qDFfDE5QmfkPczrKB9RVySKqpEDW0Ul9Fy4K6s+vF8TKalJm5VkDuKEmIJRI7aWjTwq3GRf6vHnkCeh-d4w57GAIN7gomPqumZ0OSEMkYSJzbGJQbPR83pc3ycfw"
"5OiJTjcafm4ZcB0mWkmEpCzMpGlqDLwr6GSNZaR2vSD8VfYqo2gFfYOvgm0jkD1NAt1nzKTNIQP4-E6z59JU12DmWX-ldcGhvoc1jwR2wQLbSI03PgV2ajJCfiCYHqW9dabAy6QjcNiiIYfPTUgiSi"
"O2jM0j--L408eaBcGaO1UphZqkknZSYM4zGXWKuKLArP9K0+GwvmxqKrY2y-Gw4KCIsksczxU9gbVVgPtLWoKBcJ2NYYTddPxAywlBUlzgEbqJcRbR9Lc2OE0LabUuFRZGrASkX6rbYqACy++t-rcT"
"OU43FlMgO9rUNLOqUyQoeij5LcIXbIrk5KjjRF1B2PV9fv3bemWBcApImZec0mYwkkoYTEubmlrDhMSlC4SMhYrzvg++Pw0oKGUjYrVNfrNqK8lfDbsow4e2uQEP+PxuY928e4rHsy7vAA8B83psFA"
"QeODn4BZruxMSGiTU13jogZhYGWx1YhQBl+40gsMbuqLEMC9TLBNBI--u+DPSEeg9PKP7qKu5RtWGzxChwnLPsldUkLAf7k18RnfKm8NkWTQpcQCeABZyQP7qIf9qV2X4i1xiI22--o4X7J157E0E5"
"PSHGwMoEM4rfzj-RiPZ07qtA0IxiZmCBA2cxJXtt7DTiLOSv8aReTAoZqMQb7XCRknLEZZG9i6i4uOOg8qjDsrRmSZeLyefx-GrY50qSHH7hyUYY4O8jP9CyoKX-S3Ma+3G-SjgUc-Ky8XjIA-OdMG"
"liixaR++uwtgsNv+Bb6kdbIjX63g9t52+A8BC0ZTVi5PAezI+sXfa0B-Cd5Hdp7MaRDar-0YtJaCQVSgORdjOevd+esDg4TKQ1dpokotjNQ4-3+1bW+K63WwV7TXEfALsYgMuaVV9Ujl8pkcRWf29P"
"y0D8q+katipkriAt0amNBWEd80WcqE3XzGVnoVHJf-9CR0Up8JeyRTGRBYPHBg+MmzUdn5Pxa+Ijy0mIyIdIEFQZSPgekl4jkREVE+ttzVUQY6bSCe131pN64KdizxKMqNRZq3AwrqkULcUmbpe-3P"
"IwcAFbKG2JUGCeIUDa4Fhz1RP+JDL5jHbc-hhk0OHnIky-fPugYTkE8HF-npVzqtWFhdPldL6+cTRX3sry31t0Y5CTKmtPRIU-v0-QGsHKQ1V1BbZeJPAZLosK7bLhQ1y6b8Rk65er10QOd4KWrFvY"
"CgTme1XEf6vRx3-XSUSvZbOcsJ9C0zy8NCNX3CT5ywQbai-uWusX+ZDjZdoQMAIkT8QVPQh3gsNN5EVnPoKWgOSMF-+ZZ6xh8RbwAGilFjWkFA6abkoa-Z+betnqCjFIktITUIxECF5pAm9KPko-73"
"DoGgdDhqIlx94Kg0xlahignSYbcW7sErW1k4L6ii1LfldX5djJQEsCCoAo11hOIiGyiJ00JF9bEM6bVcPEkK9arg1MSoUy0l201jiCo4G+Gg3uSRA1OXG3KqAFFPraO09PSCdVSw4XJ2xF98jSegiu"
"5w0c08M8vvHjGmS2keHPYIMrh5JJYRNBy4btO2Ayp6Mba5kHaPmVQS--pcnCWuOk6eU08JEZlFGWRwHTy9B0kDQVx3KFP8Xh76L79At6dqeSjzR-DRWA1Uc7xRKip4-MfHYN0hX91-70zcDvkrm8Tw"
"sImLS0NB11PNTVjCo42AgzNqliBzJEFAqI13sLBF3pWyE-ucrgIIillrK05+qTs6ggVLlDqAFWacoaIkZCuaXh7FheNp8q-fH4JVIITRgFYBMFCUzPNMn-hZifUZjl5OsFBv-+MCFZHlYugZeAFNGA"
"hwj8xF0NYWWT9CF363UEXX3eLzHscIX0Freh-ta6Rmvh8VyWqCzw43zCS+7sPCZTPHkcFgg5HDrM3rleKPgNwyB18xDSym4Q0iaWyx7-5+VXTchK4uMw4+MyddkNcjOHzN0Ub00JBZCK-zIHXUfTqg"
"EK0Wuq5P8wBph75FO6pcay5nCfNI8AojXX-9u5FIPbbtMctLZbHT1GVzFWspMvL1NPLUJTjbuIKa4xE2uqoY7VVCb6+dzAvyuzNH0JdlXB-Iy0aHqBCIqKfjZKy5Sxbf-8VM7BoNnoLLyud8js4mMj"
"KZVNIVx1ljt4U0QMpljy+BkIEFkOJoV6mHF18BX45EqjPDX1k-CgYrxVfHtEiWRmQnctJAeT+xy+M8zgpe4nyIXAzjPUfh9BuN9apFhTmlF52KKe30lBKYTTSRAm6USydVZi99DM4kecRZZohNSjTE"
"DP-h6lIZnK29mKFMq0raWpDxQvG3DyptHDDNOv9SD6yn70FAE2v1nCliFYqynANqPKK1UGNwHwR2uhB7b8bg1DHz07MHa6WcKpxUO0XTrIq19uAg4irgMfX0D6HHvgi5ut4C8UeDW7Qv78zBFNczbX"
"l59HWIQ+IBlY0MIRgMxLKyzOvOwiMae29r3fU7+ZWvpY5MAK4YT0j62wy5sUUS93ip1Nda2dhKyMIwUjh8MBgorcJggNDXAvUS89jIBdTwK7tSlMZMfX9vrPjbqlrtrWuPu80CSfO7BsswOGACt8o1"
"nWjZfjMVTQ8FICNiAfT2QP4Q2Ex2CFXIaQfBqxGRbONIr--W484QijeRiEdskyqTCWjsYMD5BZEUFNQTi7-JqvbO+5RIK9iTL5EyCpDE0bnrfZEjFqsz33TGshzrz-0cS7jvVauoE31AzD7YQZ13Ck"
"pah0Or3s5Wpse-lFGWNOGKiD9Ryks48-Q8FJ+fsZ4gIs63QJvW1jS7rhEEPO0iWczyJ2masxVAfPwVLa63sezblFLxtjhQ8Akzm0xWGuI6EOZOt3SNFUY2JF5qCgxBW14YqmnuUupIABiIb4IYb6SI"
"pLd2eycFICzH3uV1n08x-1llNo5KrwQXLfG6jZRf5+mN4nyFFw3TpKzaZbDaW8nmDWLntVEE3CULx2MEX4eyos5fnzlowySb-1OLHKj2C6V4bjHXBnD2MKgwyPAUAPHS0lh4T-PiPirn59kYm2FxX5"
"OuJwAS6wRwzZJGFSS4D8EtaSx9t6duUF+g6G0h5JwW9bWRYzZXchGYnh4bTzmXUXaGGeYgYWLIIkDprJJ6+L4qv+x2OGjDKNLmNJ+DuET-Af2yQ8PExoDeLFi4j8eWgk7IdM5Hmcrg4MASXJLQeIAD"
"5RUDprY4DosvU55rJSmHkxs9XBQhf-53oBpqAigKISNBEPpJFbSVSSVhRXK32GOjvt9-oPOl6PFY9GM-9bVAlvw+efHjmqQDwUNwnpRD7HYauVzkYLq4NMm1x2sBhHmKBx6Wi0GIIJVsUt2x7-7nVj"
"Ag2P3M4d1Ul5dBBXScWIHYyM0nFMqrIoP8eC+Sre5LQWVYRkAN8UQIebpkgzgAQW3G8x9VMoijlB--w7HwFR32twTBQ4Fn65QGlPXgHmRCYmbjGYWVbbiGOJxI8zYr91a01QSxEr+Hu6qKZGa66PeL"
"12KN44EHKUhUU20FHJzoR9mEhuY3nc3-g8HkWdkjgGKgIeehryEJOpchRUD--Go4lnnNShIRFdBiIWZhncEMzgFYyPzkJ+sxLXnDUhA6ORy-+1zB5x+-xuq+BhimOpYctsWhjbePGekZeXC2Gg2Sry"
"Xn1RNluhPNrroJG5cRB+Mb9BmXeYwgyNvn1Ub7w2DnKp1vP-F6FtUncfizetcW1TRTHBH3NqpReKwqsPNYio-vcT5Zbx54bWsqKhx6skIJpGAfnoS34tAq-HPcBT27L-+jX-7y+9VkcsJqIIO9ikQz"
"Ha8YSzL3N19FBpo8WEbMQCRGRrV-FOrThQdNgfy+RghCEffSAz2PAKl9QCJhxbQhHb7kn5gSm0SJawwnc4Hm9n4lbXC5xKAZnU4iw2RaaApLKyf-n0Tl9yG-UnQASDsTM7rmuKfeAbcwQBxYz5relc"
"E-bz-eweTNX0Ee-Bz+C+VvgGWoZGg18hT7j2cl7JVwMoqou4fZjuRaK4rnthGXhdZi1FDYR596F7i6XQeCjo6A3TUkelK55-+-6+qtUELB8Vk5rNY0bMah6zbRY7z0GMgjWEIf3sDy2R83NV4xrUkR"
"lkpSg53OPCOKlMS3K4D7DO5iTuX3-+jO9Q495e3xmUaDlVoicSnamp3IxvevU5tBeklBM4kinQhev4IQO3oNk7+v05w8WSx2EKafDAWtgKiSLaYjKDQQ7c4jDYqKOy1983qe93OXc1QMxDvhxBun2D"
"isQLQeQkqP-5k1XymK1sWwRxDNiYn1LGiLeYMNlAykCfAUMTPJgVTTlzuZpi1R93g998LjEVtjzIb2tI1sPkbH7IRerrK4+GPZ7x6PN1W+JkiEwNfr605z0DBa074DvimFwk1FU3FJwEE8hJD-o8G8"
"xYVPf0GFmL7Nm6jNJ0sE9vMALwxmI20R-egeAsd+JIZ9oaMJl5lJZFmDAnqmTe9FIPwlnyUkm6T--lYFxjvdX8RX2z44EuHQHMc6EHZNn-ws-mCpbEtYIyqQIQTCXFba8YfNqaaR+FuymONh6SsYaf"
"CPEYQOBMQYhPSZ7nouCwoiaKFpDVcal3NTu3dNBQyWEo64GYy2gvsAQBf802vd-hsjCa7bt9hGA2RGsp6aRMJvRRV0CbhLL1jMzbM0NPOkqeKdAXH2un0HxtYGvpd+W4WsauvlcB5w07D3wrVS2m9S"
"cAcobjrMRoHo+nwV1smdB0ZvsqQHemsgTbOjNgMlMMr-8fpbYOwW3MxqSU5p1G04AQOmQ85iBUFSLuKmP8y55rd9OaLM2rZuLFOaCsCZqUK45xMXbaw+uxttBS8x--hVuwHe24mkj46SnDGGKJ7zvW"
"EFk8Dbw8VDpujU1CS6aqgGkIx+OpojhwW6oftzKxoYhZ6w03B0yJLmkCeBaQwDYZRa9HyYysrglAarcPxd7wK+QVzCO6FlEz3PRTzOFynEHpG-zWSB8Fu4eybUUhKJrmNj7qg7xgOdQLRd8Nh5mcjL"
"2ZhTmDT4AJJfc4vZfC3Rairbdtmc0e576ee77LAG04a9kitO1kHm61FNEgaRAnhZ5pxxfCPlemvhj1E2hs1xyVNTPM1Ff8fVzhR5Q8jUbtFQevO76oLhZFjlD8XXSF93zr-CofMY3i4AbPsgjM+zAp"
"ySBxLQO+JHVK91+Ab0w1zMf8DKumHrNmLJzBRuf1wsfuO3OZTC0OjxNRYuGoCmkpYkUEwjn8Bur5x6cRqs39e7kHmihSE1dfucA5bljgAGHGycJqhQI0xZ4RUEAaL2OL6-W+9n540uETwuANFd1sJr"
"IK3FgRA8Ltp0tutnVoagU-MAK+yBkGXgMxODS4YH9UpPzFExibEpWuDJ9L9b1ee+pvMXWYdqK6O0HS3wuK8VjqNlFxXIOs5z5qI5oHdUMFbCksCRkpgfWWqjBYIgOVzQO4Ng0s9EVAD-4HeyS6LQ6M"
"DYul2R1uU1C8phdTgiQ2ghLwtGf6kd6iR9SQlplpcxv7wDqEmC5RQQzkWKAl4T6RrPTBt5--Aw8k-9ha2W7qGRY5vAQrYdOstMf5udv3WBPatTgnmuVm3CxSX3F9ARcXqLP7dPKURI4XwmO6-FEoHn"
"EjKDF56hNaZcZHBxbKaEha7K875HN8HD0yF4gPFaIOJ3h7KaSUXPn1blddFgbLIyId1EOXqSZ1g9BVdJmqhPAjQ33QGZrG15Wp4alRCx8J+Lu899fhIW+hak5tbo8l+T2zbCfZ4TQCeeQb7wpi74S0"
"lD8xdEKmRfabmhiSDBY7DGlI95RPhK8RPQuupP-e69A0REPH4K1nFG9VU2AjQBMVkG+mrjWImBX92P+OwvZgBmTYhJeNjjmOBhDCJXRHQ8qaHfdYfNNB7T4GR11B4Tb3kjOOKUzoEwnivGgry97d7e"
"zWXfw8HXOpJsXtxzlTnrZMiheOyP5tTXIBkauyDr1+IEV6QHaA18pBzG0Cvwx2s1kMlPyGtg+32vfsZI8saYIm0RBuq0R7KBZSEloWn2CE5VYubh8lSR8dU7-ppclbZDGKkSMxOfdPUuqnwtGxJZGQ"
"hAVF97l9B7N1e31yVC83SENh8babjBLZSsG+8hN90p55vhVZCzlIIi38kWzAWm9KL3mgGSMbQOoD3K8aLN5gz-8vw7JgnmuxKU6Yo3lJrJNzh57gKYBqpTHeFEf3J75zU+1loSzZlCVb4qLvflWUBD"
"cVHGNPEbj7Stj4ZTRf7dh11Z5zk7gZMRkJB65sZrp+a53Nt4+hrMXNZETKQmvMr4E5NxXLRt5AGIon+Z1LyGCkr6AbeP45k3JCK1PFQQuE4QnQ1IIdikTuyqu10-X9Xv0c4YhFhGSCHx2e1UNgmX-1"
"M5ZK-lXsuI5jUwLZsPgXT+t2EEQaZyOw0QPh5j9hewfjFfVxOzJZe6UVgP8zv9J6XODX1a1RZ28c5z4tF8xKfMxGW1HgC3KdKd4fEcJy9M22hFzgznCLVuisRHsrwGN7pw0iLx7ZT9w0G-+z5Wym4v"
"Z1uuwJzOQOcls4JGj8Gw54o0eMmDL-Es-fYX9LHYvHtGtpC4Hy04YlIpDuq5ytgHX4K-gpJKY--uQ++w3sMblOJpowt-1uzYHth4uYKatpvZd8-qM2GVGrFwOAx0qz5IYqhlctR-s6lIIMB8BVRXkd"
"pHFUQZXX0617huGKKWwcxTWJsNpv-d736PI2pVF-j3T+SF4gOUxTKWdQEk4qnP-Ds26zwXB43NYycpyeBqY6TjCHZW0orBWVV+K3cf3lLAzvMoMTh9s0jP0uJ1H194Ew2LNvO-YLOS+Zo-YUWxXVXE"
"e2ltB1L5LpJAE4JLFKmLOl-KI90-D6yQTKfoHgyI4KDEyjaW0X-J9ziL8FZ53+-y+SzXF1T7JOZcXPx3dTNKkTZCg-tY3xWZ6GMk6VoycTG5WGPW7aideAqL9bCUf4aByWwyqT--Uw-kJr4DT4wxiJ"
"hgg0AAphP2IPjMTkUuzcN2XAgZh+WIgQQ1uQ20oihpmyf-Yz8Z9OhHqrK08bxwLBzZRSIhaJ7ZapqrNXIuxh8uDjPN5-0tr362YTUgxTu5UC-JZTRGlen1kxA-i416H13A4Hwz5lJxMVczR04o8diu"
"E00yRVfQbNf2QPXX-Tgu9c4qUwX5-6fSe3kAtFjz47o1jeG8nZfdTF7FoI76yWwHkYhNlqjnM6IyRV4VhMhKCNdYzPPdsDH5QoWzVpDqqaK1QP-+J1uITt5ubqLvMYbuYht-asyNLh1HAZBleIeKpP"
"8S-7bK8yoDfsWbJJfLANRbDNseg8IxBUJBP+MyeCvJfjv-8qX0hj2WDtvoZCuKb-QB3mY-8nSNtf4EXlXCmO5l+oVyxsoaPQYfcKIIY7mJv4UCeWDScJhtpr7wJFiQMjQgFUPmtY2KoIMsQibdBlON"
"9TjcHZtbaAmkBixHtCTIpwk0KiNRXPf5us1Y3fa3U5uRCHaPGYuYieEB+W2loqdgwfyl7bvxcjk+pHNXBQ8y-M6nTe3Kh8dU34nGvjkj8C899u719aMq6Eym3VKOEgnjMVmhO9xuCcdknniYT4SaPA"
"rJdkNZxkvRMMRqLD-3+RiI1Ifx6Lt8ZWZFNtMhTmSsbUJlmWWU3DUn+XYee6XwoBxp2bmXp4yelFKQuS20xjdCSXfkA8pEUMN--zsCThPYc-KKS0UUA8BMgcZm0rrL5d7g57XgsGEfLIRWta2UH1W4"
"jI5+t1mj-W4OEDFD8LhNR-D4i9etIRfTgTJ+M3x6zU1JSROvWu6+F2e30Py5vAUTxsYcpiCO221RgDDjLGlf7vcVZvltvQ80DbSsHOY3cDikV5bmrCmGN-4f6q3HgdFR09StXnKQlAfZ+VzXy9QxwV"
"Ld6LEvoH1Ht8x8JoOboGVd1TzDdraNuMwmCjyGmwCKPqLqIFmhIDfWgqJrpiy1EgNRLRGUnP-0-E1ybmZHX4TPgEFzJYyuPhJe7xFZU7DdONZKf6kp7id8a6DeVYUMWyxiunMdwRQZpELyfyaT7KJh"
"NoZDf-Qr8dDdtf81-4UDFV2M1QJTpptZw+z6NrjajFym-VvsZUDBwBM9H8JXSBsLksX9qfjElZJgsZi-ocldWfCPlakfGj5jfL0opBGWYR+elrnw-reF+BPxCogYrAQM4JqKDYRwRYsrHNr103AZrV"
"t8VPSz8w5wqIzaTWs8oCETY5R+MZzobQIJXakkMdbA5L8Dc5b5vAEcRgxSPF2AnJ+-0Xx3AX8tzqr0E5lPF3WE5Ckyk3GQi7E4eqaYA-ZQrHaYY43UW15hnTUg+ueGgv-zu9iDFMi6nHcecVcfN7a6"
"Rk8LT4T3tRgMJgOOTf4sv7rE92wHdWwO6KaoPVQ9gWplWYToothF-fRs1VJ6D-xMfiKLxlzTWcpDPF2+3IXitCzz2jxcLx99v4u5QxSKYjJUkVUtNVOUBZ-sKX3ebPDyQ8HdZz4fCDo1GWHDylwvis"
"wgUx6kZJUQPTwXP6fE8b865UNFii4wLUsh1WQxWGLVD5ID4Hjjaewx8+2knF7RfK0vLK5y83H-dYIwH15z8h8mjksl0VfmX1LCIAx7831+q+lx0nYRM6a43ECFPrdF5K43qBEq-JTGI6FlbbpROSMJ"
"OI7N-IQWGAPKctxGgPOgElLVE2ZJsDmedf-v9nLFlavZhNOsbfTu32sBqt11NwzgmGipFhj-GoPjtP71QMz7Vs1+Dwxy+JqOQcK5I1UCiWA++OxmMYzH-7uDxzTyVzZf9S6dYYnlGRLUWcICzuxQ4u"
"CzbLm4nOU2uWG2jIyW12ETKDuehfiVKqYQkhuOzXwOoK0fcAlsiMYSem3hqQBCoDothDyh6z5-a8XdpYaGPopTTzwIZrAprOQFI8vjc-zTNllsLI1E1VTdkh2PJM5zMYbtoAKzhwX5ZfG7qqhr3nWm"
"nhgcPjPx-O4T6koPkJmlMZ3ZEV34PmOipurjMRcbZJqOjlshtqjXH6qsBE0s9I8MYqnYas0CgeWtJxM8WkFsTzV5-5XenpBaqudBjzjTpfR0GYXyT6JyERpMZYWWxgv8qY+awfkYg19CzWAKVzGwLt"
"chLQOmBOvtTvhvyUXMDFcX-IgzFl5alyHt566her7bRB6D7HVfyuL+nv0+ulUmZEmJIEwYG567V8QdvJpDZDv1eb6iCXCsRVAdzySJ-78aTPhUz1hvA9HEmYMEnl1GG69-zvUp1tQsLAiwvGWsryVt"
"tRabBVFlo-d5dnC8Zt4tnlJrK55hXzQYrk7gT2lkdKY79Ejh-DT3aW8ie4s-okk9+l3+k8zqBvDYmt-yvpRqfffjcNziT60jaZrlrDyXNm0OoZWDeSriQnGm4znFemcB-SYo5K2FdDWGuUwmFx2Az3"
"-h+n0GTST+t832cbgI+svNgAiWvXqN4FqFk1uMJ-j4P5Tk-ycos8S0oNdSePJeBywEUB7iM1-4eCkvy3BqnIGO-+lFc1kPHXMt5W2mJg5ijZnQf8LISeV9-dybhqusyZIzDZYQtgq93xWPfA0+Il-t"
"87eaA+Q9RhILO+IfyvCGqK-A9kfyWeDQY63TZDzNbIcN9f+X7nqbVeiGLgsMW0Vb8buOqmrTQZrisFV+hlw73iMfa5jTS1rWQmN5qMjSjJ7vMkKH3n55WO6CQDVti1jwWvAnPyup4T4P3AK2yMLdeP"
"jJ8p9XVegeYy92+s5SSw3nZpzzhfnD9FbBUUKPkKKJ4SpLcMyIL8ZjittnEpsPZaIJ-5vI5Jv48vW4kUNwH+bjDHJLS9Fp8JzBVxmluulP8Txfusj+bcLfUs0mmsEUwzu5tEhnosNs4k+u+oVqgJc-"
"--csrKy8tizPoSk478-xCcRmJm4ktrR2+RNVMttyMY9VvAy0ZMt9wwfSamyW-2tPQJCR2gwBf+Z1VnR2yY6E0uEV2XMM6d0jWAK+HktB6PwPh87T1clAShgjl3A7G8JHYiWcRUhRVf-gcdGwHMaF-e"
"NJqBWQuTkgjqv3S7UNvMgcR9lPpYpRhpWLVq50cciP0--f7L2J4dgK0eG1KpL3npRn1DfxvwOAgfLNNx2Z2-3UsMPl7RGDZrnXcAt8wBdV440-lBkBpusiYB8m0WO--s+9gIFGYkXdHlKT7HJRFlek"
"SmRzHBX0RSKuYUf4F-4q5-GxlHas6pJ0Gt3hOchoSL8JopvViWv4zw+TF3PAf-4Or8FzXotTUfh80STed4SlT6bsXI3Tx7HM1E7jIEJaTrJLehdSz8FsGByKM8di-qb1MGOL5K4Beh3xFnHGkLwbcR"
"tbriGPUDYDsR7dvRfc9fu8v52DqIygKeHm4ocdRa7ipYsuw1ZD-9TgjbjebuP4IcOW1+bwumLRAvuJ7MWWHQJ-qMazsNhzEvixJGGhRS79H+R0X4PAK9VSoeHtUh3Terw31nmeh1Jmr6TPcZycpMbp"
"Xon4W6KutOyy1YeRdyP6CyJDR0VKaIcVrD7bFSH-+toa4ASI3eShcC01o1NtABRgfRcpI47COttNf4tD7Di-Jyx3dtW7GVrgWMC2WgMJ+EgDXGm5L8MNiE5w1--0KfPS3iORx3+Xkq6JZawaay2PCO"
"NLkcjiYirouDpZJadgCyGUekdYKlERnZLfycShMiq-CZC23Oup53oKCbSwc8zut1CJURO0Zqo9hqOt3fo4d6fpJJQBSV8gm39pYZLGCskOnnf-4vgJc3wGvjeMv7SPvefwueQ0g3ri1hPMxuG-FX6v"
"fZD2FrNj5k7fFaL6nmdN7vYErK7lxFmMMYr07D5jF3-v5YLqkGg6fFZ3bQ2IUtM4Ydy9II0Q3mipLNYo5DgjVBousdwhbEYjaf-g8-VIXQr9DUfFyyjWlMVjo9uH2OUMorLZVmylv8Gi91e-i4w3xL"
"JGZ9ErmgeuoGT3iLCJ6s1AfjpWaplNB--claLPdFk7LHqFiPBa5oQxGJGLsvgcLS2WPuLNLQBG0IgeDFZ3gnzQOC31b-5+FHQc0CE11l5-YDoXSKBUqZ2A4lmAseKZ3hpwviNV43jfC4v8OzuqRFCU"
"BZoCa5bMazTUGWrqRjxvCG2e00LkKWpIuNZ3fSYOSkLzFClCk3dfeE41tqtlS6MY1m4w8G-B+7xnv9kJxmbMueTlkcZ5vCfFSXwLG-oPkkGw87PUO8Vax2UtB0-ehmGSCRGHDZTRHjo6gJXjMJKDKT"
"GRH-2+HxQJpEeNxHcjWWrTwmaasdPmb5Hgb5JRXSj+bgfcZfzdBAenZISgVx7KUnzXDT0zgglFHiyv4TD4x8RYf-0tDGS-dWeQ-6eumrKC7RgvzieKabX-W7XZ02nZeZdyEAekEotw9F8pEUgkTkH-"
"8fK1UMXDymCzH1N9XO+yZSZ0H65jVcFDwxkPOQ2IVh9xx-jej1+1Z3SEMMgt+6BelVJuWynAWEpVULHuE67RaGTGTV0pJwNmel7qggOAEwLOHwH5zvYvguI21vvy0DVbU6c-W6PcfU2zmuoya-GklL"
"z4XQfHVFqxOKPmoLMcfBW2mUW1C2iA0TlWExzyuStV-LaR8IHxFZeBYO4RXu4y3-3vO1BiyqsDHf4VpDcOF2WSnUPAHdZ+-eVm8wHIQH9mD+Sue9kiWLYe67+gEQCeaSLovCHjxM4S+45HOAB+M-Pg"
"HRLwF3Hf8HqIpdCbj+xYailPYzO4kzg5ziS2bExVEkhEr0u3kOSyFhhIncVf1tTDJgx8RbOv43pDMukKEgCrdKbrQBUQyr03otAhXbDj830PwPYr6a0CnMQrvFUbxmI1WwEabEPhfvdsjN6bG2oHhG"
"kKTHWuWPlpTGc9HAm6nivw0LT6Suhsr4mKuWyEXJfi+DxH1LiNzEWOfd3HG2n2uk5S271pjFXkobId2yG8pBT0HXaIJDzMdAaI0+PlbLHKqhPji1NfmT0tA3zz-5vPyRSLuotpbsl0-m5bfM5IyfwW"
"OD4TBZ5C0-wor5iz8+8kNK78WKpsGxAjRQGDBsuYiDO1SAcalsuEDc03WGBkCmEbPL2EGXCydXGBKWLYosQ2o1EbgjTA4ytwhakaQXgiMxktmayyBGbMQdfaUwsLjacMxjt9yNHsdSjIIF9ZE7NElI"
"xN1FXTg1bCbFkdvjtRuJ6qMyQNyJfmSTotaiz4lWCHP0CDeNgpnJOiQOB0OADMPVAyB0idwJtLSiKQgdfsK7EancOnji7zVYj8dUiaJcfx28cJgwbMlsxXIOHh7fsptrTp5O7g5FdEDUrrk4lWDsGD"
"lqUCJmglTxrIHTk8O0KVCkBamwlkjcAPkcp0IlX3WNoQXGMPgLDAzoki4oqWhTV097h9EYJ5NBGTSTwVI2CL8loBdE3CBwgPnFAEWc0gR5Su6pU5SqFxLDUKXkzB2lQvzVNsJCHNKThqNYIumxhzkh"
"xGKlNhWTxfLJ-B3wbiaYJgScqn92lqgZLbYk81LV5nEzmCKiLR51wc-sSIXG8l56cwSZREGFycLVQMDQGzNfAbPkdxH3h4Uj1Ugk2aWOmHJsmNEgfpEO4yDKdk8AczGPK0qf19EicoETgbVAA4UcFg"
"y1zAzO8+rUhi9LGEOEn7OxbnudK5PFBpch8NVYygCD5orhwJQxW1ylarSZKLGAmtoDxkFizQcrJ6er7sZw6pjeBJAgDRZmCqU-CtU50mViwfYZ+GKbFF1mo1ENdrWQSzJHVHO1di5UnOCAkR5m77Lc"
"6rPwuFAeRuSgwAvJKXsYcBS4Dn0agbupiG6QFzSCQh5yYxCPVyQp2hoiIWDqgHKcSZ4UUyt7XSVKheB2MGPkQXSyccC3XNKQwGgI3xxR6qxpCUfJ6NCLDw2UYrM3JoZEFdLTfUI4KlpgLstxEIn56v"
"cd6bP6u9lTImERUjMzIpOClLFp8FBMMWIz8LgSHZMEhdhK5o+RGFskTeEIWMWBspgMShLVyRvnswPB4ll4YOvwyCRThP0OSaPLmmCOoaCRWEBLRs6xoxFaWs0PdWWplPxjXZkmmCwaRYJNxcik06Ch"
"5OAsk1wNPUrSzasQ4Pn42fvTJ9VuZAWzRBRZnJ5YjNKMjTIxeaZA1DPl+BTxatTZ4uOZlHcZRDrM2OYiRQK9JODcZaTeglgeFENvtsTNFh-Bf-6cjJW3KZ-jv8jiLYLm-JR6zRejuMrwdjQ-Vx2Jxk"
"eaWAXxuNMpouF5AFBQUbnMz-Un8scBJbSMxVPhr0+cnFJNnL0ZrZD7cJu5C1Skm3Hfd874eN3s3YOIg1CXqCYXW2EKUlrpu0qB3-+zrA11jMff7DdHJkVF4HnHM0NkIiUuL8LrP0GnOaIFwlfgxIfG"
"pZld-M2+6+xjiuMyLUT53KI-xfv6D77zOj+fiovwWIHcm8CdFS0h8hnGKONiuK7JEevy3SURqXsG8Zmu8I2UpiNdef-m6eHEQjXV33mxjTU01RxUSnOQcRw0trtRXdRcf4sh857Px8cw-DtW0MLRUa"
"V+OVO1dUTndbAE-yymElRDL-+9E9pjuC5+w7-IS1PA4CjCbTz4jyez+bxOFkLklgX9oJ2puFJb+HN8RPJuLk+23P8PDut6JxdhaAPjdM2wYCMWFZfOsc9vDWNU3o+YKx9zw3U1fg+D5FXVJnQGme4K"
"hJcNgK+edRlZjEX7PdRfLbbG5V6YeXZYlleMkQ2U67ijVJX0Rz9VieFEawZI5EbH7vUIsp+J+bsvra6D1FSlgOFkgc17mQ9NKer7MdIyUZUdOD5Lbe1yAZnrDS6HAGIQFMeJF85gDCaQ4AtlkTWapL"
"jMbb-73pyE4Bt+lyWlNHvNz+W0FKni83SBp3huqlrqL-26j4yV9TYVP8SySHuc4zlG0BMTE3QSq65zL78tvaxJE4T-8PGcHecBg8N-0Ky6G4TECHWc6Fd8br+na3sRV00KntixhOjYYKX4-gkVkYne"
"qwP8y3wBoNN5C+rPye6-gXN4gd0UCpY7DjgkmwAJVehDotd-6XQ9X4P+pjZ68hFEkwywdLvIKE4bcZiTug3+v4hPLaS-y9RUTjku3wfbIVFjRb5iQj56c-NHEby+2FPzcCFAUibHfied0329AA1GpH"
"qoF8HF+vSe0OCfof9GY9kq5bgVVH4KMnVITQDIejaeX6QfUSYfmsIa-PkEkRqraXE5BRz3Qf-wuprCbiB5XJbUoB82Cus0Tgwm3xk1C8tno6YU-26j7rB+ZvCfsWhkOJqHMBUzw+Yh9EYm8uii-12l"
"vlgbHf-Tgd3wG0zcN-hyEJGeB5KUK56Rzz7O5VfmXGLZbNA0tHhxacqJuT6IuO4Ol4ix-sb8fLyAzNThz-ucxeGxVAibpyxfwm8YsZSjLcXbLcR1Ha6vP5P9S5rpiEEVgFgnzqLFIqqKymkwBX9byh"
"Goy2Xx8VgJJv8iwv-BJ4bCBuQyyKhcGvzjef2UN0F39KDn+HImsR+v0-QfWoGuEwbsVQvDPHel0Xpmn-i3P8jlP31tmPCq6rsGpYOhwB0LVwTDVFL4mn7pg+gzDQ9sBQuCxQvMZb-9PtVw4tR-q7j5"
"GYOczwM0UxMvLwe06QJsPNRmyQf6MJ8pxvjbgxzbGs9zapJ5LFRuMxWHlirbLyEp958vxTZjoPyYhMU4iZJ-9OOsp6s88yfcBEwF3lf3utsX3akNqcKYK2igkDgl4jksc8zlnspn8ji8pFYxDiNMD+"
"Z5Lc1+K0hAUH4c-qukdoTiNRbOL9b5DS1-I6XwcHfE3gm6Q6QHH4T4XaThx4wyxHD7Zmo2WTShMRgkbqZ1swpeYJrJCFcvEab8tOs8VLdRk9Cmq4ZuGsP1fqcl+PAD99JoYLE44v0no995LfcH2apV"
"95XarxudmO+cyMDBZBsCp+I4DQM2wGzxWUiDBBIKwlRG0Fk4zWO--X6csgcD+XjuBniXh+TyE0zJTq-ccIS8hlstwi7-Sj-stfzMdUfEsfmIqAVhoeRIGDSOBTk9OViC32bsrI5xmlDtrKlZvz5h3f"
"KtT8GCDRIkO3Em+lODL6fGgyqAKAXcjab4lBxw6r--+NXRqtO5gJNWe2Dk3XxoViEINf-H-+39SrKMR6kGUZxh84kGD+SkIj-2a+5TpUgklky08MpTP-42pZR5IBARlNTpf1tCoOgK4HxbxSrlnTUE"
"xrBR0fI2+Bi73oALyr+htBBycCzIYsydsQbOpXG2MuGF+oqBP-0MljGon+db4GKre1mUE9OJVf3KeVlEd77r3ZPAWnnYe3fl7+pYUU5Et5EPHGtWUWHSQS-RD4sJ2AWF6+Lk6e9nErl4ddiQzOyy3H"
"oYFyffiSiuDGhYMlEEEKsFD4KdXn2yqTMgBCKVqDOjygIQVFtb8Oxhh5aYr0wMgEfDoCHyTkOhVYbX--Chat65JNnJ8hoouhpYU8zJBn-PnKZ3KGSY8MDRtiZxYmDZAIsXNbUVMhh5UWRqAKM38oEF"
"UYQsmgMhQhCzEiXEcKXPJiZ+MZRqIK0LKQs-Oy6GPxErAUf0+CbsqKJqyBI9CvQh2xjJOhTAR3aAz3--B3tIMK--7di5ZWdHAhqQ8sU-k3LVkxw-qOZPzE53UrKx5ubncDTPqE7JiZJAxJjkpYLiSA"
"KlCjetF7GlKlL2iRo0gZ6jVMvReDsFqte-hmTprDqwW0XEQQ6rH4NQ6Oi4b-TypgSWNXv-3oDO4s4IakSFODW3yNUeW4huXFMDSzI--+xgP+rGBtJM0KS1VoRVA-Zr7WBweFWnoMcana0lzqeULh4c"
"kSi3g9w+bLCn8OImCXTnfLFn5mRVxQAGz--v3RitJVSqyoKnQ8E-HhBiwJIS5VLUSKtcMFDCgCKHyJ+REyIGt+HpL-goaNoQxc5Kv0AfWwgC9j1hTNv2P-fu5RMC-+ZCQLrGrWZAhtXVbj2udpGMh3"
"ntUs1FdO1s7OTEp8jYRWrV6dzNAyBMOVeg14g9QlhNSjU3MSMwMQYZlDMqpHMij+VbtZmVhzM1AP52FV7JslGl1J4L-tU6NtJf-+bOIjyyET-yY-R--9+bdkhor-5UPB5IeW-705--6FrArDULP3P-"
"s64mugeOj8ILFrzaDAE1cH2bVWEi4OtOBpeXg5ASWJHQA6KHkDgcMeJeD-+LV4gZ5Ov--RmpVG24l4jSm-6PMA7kImW0hi197gFMCNA152aIG19gOAEDJcYLkDEzBoaXXyoyz-ywgZ-8zwmbgwu1SP"
"9kgG0oC19abDIMejV-NMTBc7-5sWJGW6MGNY49xsZhGXlp2ftvKm5a+7BjHiqNJc1l9KfHt92zgImihRxtQXLgjWBD9qjZspV3eYdRZSLR7OgEhz4FGIZrPUbj2wyDhTaUEmHUOzVzCJ6Y4YW0jn1l"
"rQpctJ3bataQaqXhKvHMljxwTHCXTG-CvCXKvHZ+FB5cuARtzrlQA5b6ba6AbBTryssIdQ1ylnbE+fTo1z5V37HrAY56c00bIR3xDDsYLgugWkssgpTR8q16Wy0wznCXKfLtMiW1+z4cS6a3CHTd3Y"
"ocs8+sdIguN9bJF26tWwWzjwhF6dY8O2Yaduh34HDnuGdu2NwEa7T1vTdNEYdzfjlljXtguvXR55a8uVu0i3w2wqNRx64x0TGWq6i2efNotLUT558cm6a1oMd98uoY6z4xbJNkdJ74otsWDkOnWk+f"
"LTPg+-aHGW0eVw5YypHjbCUhxyw58Eu3HlbllCNKVprlHnnnbSnCs9DntSg9N+grhz5aZx15VaE53PWp4knYdeTvnGb5jHrUMCHt04ddOe3S9OAcOVdZY8+SU6KYiHKIHCXbhlTSM1RLLjjNr49A2i"
"hAPE2yh046YF0xLifR4T4RDryBWlwx57YbyMcuxKV95LphRAlqWPSm-TsOSrDO3DOkpdOWksMY11LHaPDty1Klq2xhwOWPDfhi0a57SSemlA49efZrZ4PrcwtlfYOnbo8ch66UprPhhzdra8pW1LDU"
"Y4DKL73363q5q-Om3Dh0imGD1jPZUu0tMUWHQ+nTpA9OIbqmN8N6mm-OjK69TlUI4buS1fnrftW2oi+VdLW0wHhh05dqJPbl07StwLPTabx1xOFyyJs7xhxz59rLfleMqcseGGGF7Bj2Fn0Xq3Lhtj"
"MixSTrSGa6V04csNcDsEhXM14b8eEs+WkgstJ7pZNpJtv1hhXq3Xl1w5a8K9n4dOrarW-BefTSqRDLPsnPIN9Ihrpo-HlQxKTtJJ4745yxzS+44dk5Yc+les+XaPBuwp12jnGoM-HUG7To25W7NsEJ"
"VpA--iSGYOf6Vi+rccdYkJKYl2IZiDL4yG1+PiGIwexOkRyctBVl6PGgjRCFl9Xbf-2oeRgjWP--vWUu7kxwxudNWUqJJuRxZMiiUnG1jcw9JoxJNeaQroRMRP2D3-5ObSWMGCBlRg50Ih1f-4mBSX"
"IJ+kVILWAHwIpCP1YmDEhk6wHAqJfixCVj-Q6O5atc8NUVPt6QXBQA+vbBkD1OBEUuK8axRDBOUEmP-1dxOOw0wzmaQu6iSdVJAhW7GU8Q1u--+Nujcpbfj5GXKELs0wlohzjcPAyyjQpDpmAA6MCX"
"fkNREj-Qz5AJc0SMpIAkLUwyMxUMl49WtODQRmMTvgJysIHBpu-mj4srLBhxsUBPE5R9s8ZDLA40qhDy9wRBRVeFHjhYY37rSj8iZJkqZb-+3JN1sCKMK2YTOUbGpbwC0oQh+jB-NsaQ6PpQAlOoJo"
"GCIxg6DKHJmXKUoFqHxJGcJw7P-92bC4VQzcQVVXgcJEwiMWWDk8mSQtqJfBOcyEJhkOROrytAtcXvrcE2wChTTsgLqlYjEWnzXdrdmXWR8Ol--f38pTC6gLT0BfnHJo8cNH9ujU0TGZ-+3QL3Up+3"
"jcLfi9KRWyDB3TpREY4QoG6VMXxKcjZhhh0X2duEIV9FwqOEPPzZJlgAhiWo9vHxpoobn6MRexxwsJIA6ldqWJ2e52HZJqiOn5WF0L0kcBlTbsGQwA2SVMYZCGAMAB1n--4ct1J4tYXu-ZXsmdCuIt"
"uhTiUtu3PUakTJm-hvowaQSJDLFylgLKtmTqtd4vKIB9jqRV6CYPzBFm59U+QVIhw6kpKzKXiOIeg5kjCNSyuaPCo5LNghIeup0IWdEZEJb+Txgv-6W+vZtohJY1yUT5OioY9CxLaW3O-X9modARZh"
"OqgeOaiVMKej4RnCukvCf5HWL4Ka-3cDr00KNK2E9GZelfjookkMz5nHpTZkgrStc63xsqjWZOIDD1g4YTZtzZMbMWYmRwMcwbn-VgcJ8I0gRrE0AjP9Oew8DXf-7tZLIMQoP--rQOZ--+NbLRBkSW"
"KEcsaZVqrLLbMigie10---+AApOKOoHOAQzwejxZkO8MxsXZrSCuDW5tDIzOhsftSZYChJkA7cMRLRUBEbPrS+UXf1uJoDL0CrwsEfKuf-28kirxDwpIHcv-VzSE+fLhhN1WjldNTiizPDjD8gKVsU"
"Fri-r1eF6Gwwv-+XkImZN8aWi5EQuZg3-Skbc5157Q-Df-fujzUIak0tHwBpbR3cFN2Q1iqfw9yFTsoj-6Pl6-VxqDp5ysuP7GBSu2zmsN4cqTV80dRY0T+FRDWlLRxmlVIoNIX2IMCfB+nK9uV5KV"
"u0A56acL8ctePEek6x667dsL4zXjOnHnAtMIVrHbaOtKJqnR3468EtufUuvPPRutMO3Cpyd5nueeOK51hrOikHLKe9YcClwHt2RNm27JpU+sYvrnscdO2AVELJbrjxhLi-bV99BJ3yHfHXHc3GWu22"
"-XSoZLw69FON4UTN4dTnW0o4dF60mq9ZPxy6mHNdtY9c0yXQu1ejWw58ckpHhuMoZFu94IdMuYU1oGHTqjSTfGd5dOsuuGL1Uekub79uePS9umG+3benB5dbvoRGOu2OnCHZKcsYYcM+m9aceVsuuO"
"l7GG86XeEc6Dhw05jLTi+W9s+aTm22G6YmMs89ec8tuV99exaY46Z0lbnx0vJIduJgCc0wjvz0bK+qz4K5PRs5S42ovPa-WuBbHaNa4Zg9zwULiHGe9+O-LojpHTHKja8bx15W5deXYq83ii7U0xxT"
"HbAz58qz26qobcmnTlpSGeNXXsVebC9j25V344Y1KeUFkOW25bbOGhbZ10GmUEflA4YZBwvppnjReOq2Sy9g48defPrgiZLw3yx06PhurcTtpXhhr0xS48w4xOx43jHt00j2hwlrPW-LprLXO+2Jy4"
"2fOvNydZvhLKkdOud2wry3vAuxdFrtO2Mch4HY+qYYofWGwI3IefaDacOvASny1fpvxty51VO1rU1vmhHTrhZDgeqWmKCeNM0aUgspWkkyRKXac1brhxyxPTEUipIlUPVXSmalUtSiVwU2RFnSxst1"
"NNlpY2yXAdZHaOqSa2kFojRLdC2FZ7FWWDXZXAGdy6bJStMgIrFVQU0CbayEsgK4Z40lmkrZDIIdI2wXXKLYs1NzpojlgqkjufGWMbzIPZUBI6n22SJpRcl5aSLDXEYEJzNmWCyqhNq6inHSQ74hkn"
"ottTRGoD5KxmYpkArVUIYE4bYJOtk0tIgNAk4v8r-zKiZC-+hXitDUXcOSorjI4VEfHC7oLh2qI4KDhUp2bpEjqivwC2fbBaGP5--X--doDI8CS--Ewz8vhQZVSnXTWDaejeyguKM3-j--wevR0jGH"
"PwJ2LcDVRRob+Higf+BfqjBUqRZ-RxTiLAQ--9yne4kMNWMspSo-q6ugdBaFD3eFVGaB1AirdqJRn-0Nrw5NNLOIa99-NBZAkMqcMgSRY0q03NlfBoyBPupo7-1OeiMDBtHPS6SC72HWQGCmQDyACx"
"Cvqf-8DNMVV8XlaftzFXIYeEYUHO8lMtmn+3hFh+XZ4WBRxo8ZH2udF5k7W016UlIJu-OMPUSFOzr8qvnT8IEY6OZ-+DWESgcuK1s98S3u6xMXpwwuGR2CnT1yioMIyokb4W6ay0dkUBUISL2v9zif"
"h9afOHiA-ydI7FYcMEGtUCJiJ--l19A2hAKnAZXwY+ENnxrEWhKAxwEsazqq-Xy4KgRqQRtUJbLxcr-cnDuLBF3UROWaiWgwIsFoUkPnXh9YSLsL2NFrShXe4NaQTXMZh-T2jzrTwKXpihoixRVbXC"
"ToGIDFSZQj-icCDDrWjfoaaS6uDHhhQoFhFA6CGu--7XdQLS4I09bFNu7qv37yODdnWSKyIrTQ8-HLYN6RNFwAprhUn96Lxc94cQ6bPz49ok9ESFG7G0M4pOAfZi2Cl0ANKgwadXrMTg7LNmVgCAgh"
"h9-5WjgpQEfAoAYfJAWC4-ZMQA9Oh4vX--7cJ-qVghcXmyuZgY0qKgZsrjTtBFo6TRv161Zz8yrbApHAhSGdLA4QRCCMyEMDGSX4mvMiCtmZUD4md-+jaAb8IobRk9Y62gUqYMDj4vt-zcA1eJA74W"
"tHh4qsoewFQ6OngMb4uWNeFhiFK4ItlJUbkcvFDS+sVhOdNufxf-m1xl6Eh9qicfHqQ0CiHn8YBf-yr-hv-3McxQNmsz4T8KZv1ZmaUHuJmJ9kcIPS516vLFQos0lX39yRw5-PwkaLTDg6Uu2PCNI-"
"ob1fTp0J8n6mRQ-7cwrBMIdjNf-y5LG8feebJDA1AAn-mR2p--5eI-1Yc+bbBGWWdpJGC3EHGiQcP4U3--9uVHQCc0GspOf6mbQh-xj1TnQTRlBmN6thUM54vs3oUtPiRUUmGgyhAgq6-a3Kgset+D"
"AJ0sUEQL5Nn4SSE3ppygkje5mUdZk3ovDtvwfEvnYaVXJgcGBJIo7c3LjT1flweV5VYg+NYAZ8jr0QCkBzpFKvw+GmTHwILg-ef+-SAqt6bsUaD+zgi6WdYQuKWPzRdPxfJK4JcE0tXtJWv7-jaRt-"
"9PN1xFg1wknLnbONmEJypAfvairfgvLnPjzzhSQc9cVVGW9NBl0aHTi0epBpjY4qWp1j1jqNjohRtSWa0fHGyacOp9n7Y8OGbV0g8cccpZdq7Ma48mw7FnxzhxXhDjyykPGchskArK29+D1uAc+W2-"
"PntCmIUhC1sdeAdXx55zy515ZJgPHbeiVvB9dhvpDSGOEC5z5VSHXLnPj07QbPK29ijQavlaDYcZrbpwASprEjl15ZKcOW+OJbUDjQs59uUKLah569MmyhbWfLjh1SE91009MT3URWUpRNQuczAWNY"
"CmuJ1dsw5bFSKqJA+umGWmF1KI6JZLq7hNqqmasqbaFxwSS0jrbBHTRUlEFTQ211HRRdOOYVoIWzOriohfYW6c8hS2sclDiSucSB9UpULMRELy1QiXRNQFRKw1qgdXCp0So2uDROthoBOapM9r3SBd"
"NQcVgh1qRJXXa9pLDLnkognS50kCx1kPO08oBvopnTEeuR8dLIxJgshTcmh7KjLh2nhyrl1xBTzg-CnToalNZw0ffnjDKnDjvp1blxsAcM+q6CvTta0NOgi4bz4Ydc32DHG2eHbgmuRrrwK97VrPRs"
"oaTsvCW1kyDbgnEOU49n4bY8Swj163poZ78c07Z3i54nHpsL836znyGux88OCyLgpT5QptptPDLLlrPSXbaCX524RAZcQ2bTa2LGK8uydqm+cbD2w2IOdxrVL1bfPHc605bT4ZdoLLZsbdcD3Re2yd"
"c+A8eFeXRQty4cN8Y9ob9F4zaWAcMeDTvUeGukgpDATWdetsg324SIz6dNL8eb2bhCHIUXV+HB+E6Ph15zJB65hc7c+pblfhr1tHfpy0TPg0+XZeh89Ryj1wtbWUsex22q+Ee3Rt0Pj0wVmW5816dI"
"8wuUh6ZcOXOR8X0nOC8NbWZk7c5b7Wg2nDTfAbiXPNK3OEt9lvvz5QbUdq8y5ydeJ71vnGWUZYczZWAruHCO+ZHDirgidyWF-70p--JoS9eO8rRQWknaLDa3+FiHsQRpGeXTi4N8VAj2P+DsmsBRf+"
"Egok3PTfC-wOr--ajZ48tJXEsgUv96cBg0bDC8-DeBUvAM8j1eS-5+yPjBAFSBqScMXOJCEL+bSu-8PRUAwnRlKmECn4faKf5eV2+fAioBhMWcBkcaGxgjRw3jx8gZMB5vh-qbciDoP0MB2oUXEU1R"
"W7UAsw5M1Q1CJ0Dfhho+cU0wiTGrsEh8Tgh+38-Kf2O912a--GyLktYa0pRUQSYS9X-2aRfDHiFajqj2XmfjZAfsvOmItVXdfqowb5tr29GFoIkInw4Ej-NraGgizVowhVoZhZa+dAAMe3wSYAWtD2"
"P-8PIe3d1xULu2UgBV2VQj92wVuBUpgcqyVskhMo4TqbiXmqCp2jMhEYf1f9v0P--jereJBpq0bSKcz35wAPo0Wbu7SkGrgscJwuQ-+z+jF1BSvbpTvGoEINakM-4eTAf6WoMLkb9wD-Zhw93FQf-Q"
"it-bkwb5piMvKSkPt4QJfy-v-dzxWDQiV29vUYKKGz3Bl+WPWE5ifBm6y-dmJNQUdBJNxfrbYg6xBIIaeH-8XWrZWrovR5fDaT--lXIErFYFNoIQFHSc3-+jw6E8oO6VSqMeBBZeMCc8MHQJ660swg"
"H-62LOz6EAkLp86YAf+f+51c1sxdZgrFuhYwBcc-KjZ6xh8GsKUKna--4lxxam2HOYcyeY8fcUET0aw9CG1Ov3PLhP8mwYgGwnV3g1EyA6xKLcSeJ-N5H-0pX+7hDLd1JeJmZvHoiN7KlPbxOEQFyg"
"t0F7bgv5PxZwS8yORHjpMGSSqWgvv4EB+ZbGYxvF1zWYYnmssa-wc7e4EJKPnBrUhk1U93YTX3voV9MpUrza729+hB1FpE+XFx41MyyvHlyX8HFAIs8KgAEmACFgJEHiKUZyYSB+L-hUKKbqP6W7dW"
"n--wq9mPjMy82EEbsGe0-8qHakhgu3R7YBv-yvhY5DoONTBVUkCRBgG3pyUKKBkAtIBFRv9Ht-7N8-EwiyCWjWyY2eoNu922byETVgPo5gl-m1PRpdtIM6b-2MtL3eAoBPgRI5g3+XV-O-06vRrApm"
"aIB8EbHKWnEDY0t-Ijfp+t--4UPLSyc06wEvBcrNg0VTInPKgLSsgTVuLMvT39T79IZNbHhXOW-CuiTofKG+dw6P+7xTXX04eGWZk+umRzT9bk8HVwak1EGbtuM87f5ULcyvwNnYPV8aHTZGNLxaC0"
"3veuLFv-Tgs63j3XPhy0OCTjTGjHYU3v0LPTS4fwa0X8F-kS8XtYrwda5mP--boksS2oU+QmHdRV1fB-cuzwI793G6wf+9-M4+Ogt9Mp4lAKmAClX8Gctg4wyw380xOw-+V9LkSQR6iByCNqe61zxL"
"bmI81xgOuR6Z1cOmsq8gbRIZAfXHIpy6ddtqtl1fnv22wA+j461pDDXTpvp1tzsFuT8K9uB4tt2vPrttxAdd1HtJO2p3reMBWOhXsOnXbgNOfHfjKm1LaZ84mlOEItXj13OWvIavkUi4aTlrzKfLl1"
"gelhRoVn1dHlvx6J25ac45hx1dsuN7JbO23OHHA+NbYHjQsMscMZy1ccOg4hwDllrVNIFblXjt000Ptnp2rnboegvjzl0y2s3aFeuGmmdZlz35520DLpDCWkBZKEnXDfQscOsM9rcL21GGQ3Z8q8g6"
"cqjy6T4875cjw3LLG49eUz4dJdILYZcOvXOFGltbEW6b5jHa1Vnhy48goF+ibpURhy7bKrzrzk+d7Wcu3Z90rgeXCXCeZbplvy0HeMoULM9ZASEHI+mzCraVd932re-bPV+F5jtw485Ldkz58eVOc+"
"XBM5Z9I3c+t8qz4b6Q4cApfQeIb5b78rY56yTrXPtllz4dG036dnQ6RlsvC1OePCO5SxHeUgor5lhx4vtzNt2twCuOmF9uWIwvbou2ePOnDqWVMKcOccc8NtudmjoiUprtDXjVF4dZbD2e6DRJYbY9"
"XU+I8+GGFeWW-EY5deh57Tnv2xcuYwuCtltxBOPOb5X35aZ8OWkoTqWdEtTOOfaq8ExtbkluetM7Z5cctrQ247YofbLeVpYGkCnw6RWaQ1w3lVeslQLBy69iTWVsevPQDEkXWmnDI+A9sMuEWBbXjw"
"hUZpvx51txDDePTKucw6Q58dm055Fw7VluOj6b4gBx44zVlnhhwqPDTlLok9tp7ZgdhPt1x25Zyotp8bxEcJYjWENdO0+ODbbaPzsOrlpcbNnw1rhWkNijPYMr0HK2nLB83l2amleWG2nSnJ+nJR7T"
"xgy9NulNsIPtvjmW3NOUTqONtGFHqhYVV1KDMABrFfjgn-pW--+zoY2sIc-DVzaLmq6z-wtEvkiV5H53B1OnRBlxyLN1hKIrt1XGMDhJvz-c9L-Vgs4PWpOe1G3hYHgYoGPZzXyd3BYY4ORTCnna3-"
"M8CdEF8Z6kbL7NwhkWAFvv9eA-e4i255HlwQn6Wij+RzF7-uQ3l8CSUMhf1O5rsPv87fAL0R8G0rkr0jzv-mf+FlUKWq9-YftQDLGbSky+5MwUavN0acoHG6WyiIpYQukKs9dX1n+p0A4B-NxWHS7T"
"mv-rZ8E0x3sZKggpBZDav-r4PrklGV9vHwUN8HP-39Bu+y9yL49NMbm6ZCv-wLGHnTd8WE5E7bVP-X9rraYqZeDLWRBOEEEUjo2AjJEhFIYCg6V8L+ml-29ZSCgFtY0we39zamJJ7GgE4MORTnMhA2"
"VPbg08JAMrailsboBNBA1kR3NfisJ-CSl2NlsGr0Aup+SUEuH0l5ROgqLk4BhmmOQpE5d4iqEDeHFGZkZyVhi62n5sg3WOhve1gQkQYzpxSvELO014VzdAxdxCyREE-X4bEA+B7iyAzzD4aWPwfEYj"
"IfK7HHR8phgGPewheCr1KToy8oopvI2UqouQCi1QUKJrA8MPgCDmxsqKu3tZ2SMbNirTKJ5+Gqugmj9p7hEg4nHA459DEWihtIDdV16Rn-Dd3SprhlpBDgGeqi4Igdy87RyUdmg0TggtIFnxv3nO1p"
"PITBKGScTaBAtLJikzyHDYdybUn6L-Eh--BzPAU0TkQVZT97bVyn9m0oRDIto9DrX+RaCylA-e0QSGkIbiHuBw2h4P9j9D-6FNWSyNpzV15tHT8zSCUOHTeBP5TTHiwmgD2u4-9rwYp+kU+nRgePNJ"
"Y1rIFebx5f-gWAfYPy1FK+tFSbeeDf-VhP9LNhXUAG8SMtCE7qYQNF5vpay+gepocb4-1c6jKzFxhP7EmTYZye3e12Zz+ZIjJcGScQW-JOS2XOVURCugaeX+L-Rii0vEfPwiDbf-+fYm2VZ3sRjhY2"
"GBar-0utxgKNY-2cSYLdv+z+BlPG+Q53iXZqww8kaTf-AyMRv3LxwHsGdp2v-k-8L7OANQ4+mGwMyxI1Pdf6tj3Grk8mnQyMpb-9CO-wbfVQ0HCSdpve5vrj9b+jPQap-lczoe1d9TTCDDgWojAgwB"
"FcMBmYbn534fe-8KMrqhOm4rEd2Rt7mSMUcmG+JLTl8JKIKVZvc5-bplunko3m38tCyx2TwuCh9-Tm-8DkgUQzW01HCCZ92b+N-xZj+xh28GGNeXMzVPg8iQFP9H9iVwy3z-ldjqeJtzowHkKP+nSa"
"kP4A55clgS-jYNNQmjEJKcGr26fv5M6Okx3Dpa3gP+Hr47Z4z83O4Wg--4Wlwa896uTyF8rkCUn4HUqQMer+Lf7BT538r5GGg-JSMmcPLixiNOelcBUY58g1uuiX27-9z-yupJOGIkdFQ4s2pziFrY"
"zbcc+l58bByz4QPtzpm3HeLccM+0uthjowz1Llx16zxI6vn06AtX58jLLWUc9Z8wDpXGfSuM6456xG155XC1K5dU4LpxvTtpsEOWJJmyjbLlRbaMMA64aZU4w4y68lboKXCvM8dL56Tu3bTpmnLi-b"
"jpyHfKXPHePC02y27NhBzjSvTWPTCcgqV6wMpjo+PZOeAzfrx3r0O-O+mcGhWOOUdnyOWfRNMOhh0zd78deVA6bvj22Xnwnl1SCyyhjCXPjz3y7G2OwMMa8ufDmPSGueVTxjltwXPh25vwPTXGvPGD"
"cda8M+Lb8NhKycpdcxnzy50TbPLjgfUcWDXgS8U54Y9H7Whwx167a8r15B2g+udtB5v0KGU06NY4Sx12zx3PVkaq8s6Dy2wg1ZcdsuMi1wfVjKOdB688OLx6Rxvee1qR16nt06NO-CwE2U8V61iQty"
"156jnw7QAZnSKP06T6SyhvfnDFK6w6Zhz0raanCRZV6SmIijco8cJbFi-Lty101dOKTntcIUtzflZc49NumnTNEw45r10TXjnitZcW3y2lDnq+WPQ+MMdKaFgRs-A+Euexcr77cBwrxlKEO225vjTG"
"sOscywSQDM3bbfbWDc8usqOoZJ268sDryNx0rilOwRvtHis4PCOXaT9suXFwZl4pEOm+VV4ZX4Q05c+0o9J8979cNuMMD59uMCrlx26Hbr0K+g8dT5dMA10zXGsEXrhnKHHR+PLnt1YN8s+3DrrpSn"
"EpW4VyJmWcVmuRS657Vx15cTjyv1DlqXZO2vCcaKeJYzQODYYz7baMGHUDgDWgo5ddMAnybCvOdufSBUd51FlyyurdD4OMTDi+lO3XaY9p4SSN8nLDlj1xq+GEIPyXPLnt1grJk7Haej2kdrNLaE8s"
"eKZxwvpWigzSnnpnA5U27OqhydBxtRj7ApUkTJ5PSgHyEx-KTIDTg6fpUIxXp6UqR3M3Q9LxKcQ+T8RM4+fBI8JCpktDwhCoE2JrzGOs0vb5Xr5jEg3ETq0SaRnoJyc+MQNZEHnHQZQElM0JH+ls2z"
"qa3XxxYqI4NkiYYjIGGtehvKDu8Glk4ApKPELgpUdX0E9wcBpsFA1k6A+M2GHSuI5q-A4a1V8QeAamwPL-Xd5ZylHSMXY+-g6FMpU3SmslNe2c1e2WoiQdBI2jCzMpzGRRmZiRtAg6i0AQJoWgSoVn"
"GDff08jToZhLksLoCj19x8tSCxz7KvxGQ0RiF+Q9lFr3ZIyaA4QlQdqj4AJAdpTE2VDNBj4AqQz4Xf4arDR6QWUpOwlwUOggGTBh-FpZVRMLNodUPEw38tZIEpFWFmEAMuarShbesuCaBtStdZqcRH"
"pK4HOi8BGCUKFMCJpYCos6e1nheC6y8sw08nFmkHN2WCZ6pAKbExr3UjOKEEBS0uGOSknNXsG2MCSMpFF96TDenzkyEpzlphydyPrYpT0oJ72eVtbhJr7KIXOGh7mcCPgKbDoLTbG1AAYiwcOhx3xW"
"O7P5zsr2nhNgv+odTFBxUsUCocjNdN3sbjKykhiMQ0MwOkpvQYJDQmFHx1AaebCZlRyavK1Qwz8-K7CAQqR0psI3sDJl-3dzvtFoZrpbKjP0xxW6lWV35vTzE3emmBH4JlImhxVtrRJUSoWfsN6-97"
"h60UsIrTxAfHHFDRwsoaBJgGaY23ltfZGLtpB+ip1Idl-RxCKTHlrYqZj38sbUAylTrORk51lmNzw+QTYQMiZuNKEKqMMoqPisp1skgxtdUK+Qa9kxlGUIrNWkIp5WRPwMKHC8Q4+mcxqpJZ0APjYS"
"Vn6wI0krYIPI7yY+TrBxKi4ETGcyILXA1Y35OZcdgI4MIAPuI7IJTF7uIhgIc0mDQyQ+t1PYfGaWvnYSkIeZeLhI4RYYtVV-sun6Oq0lRl4IZYNISItXKuywwSeVgSCjNZp6S8PrhXjcss39bJ06FN"
"3yGmPAOYhB7DvPU4i4niZrZYyeJ05y3jo9zW8Lu7noRALypCpKljIZPXGJFy65C6tDfV-X2lCQJSPhQ2NjblIVLHZhE5ZgaZCXlTyOIGXQVT7yA2BUGVolgh-n7ovM-fz2QhpbJw6K+isfB1gFJGgh"
"Sgs6gbAkWwbhbBNRHd6j4GUODg0nmDO0bFUGEpQVB1EQooQoQgXZC4rQbuo9nh5JbTIHxk7ChN+PHmAgaXUW1u8jbkyZDQafCr2XbmylpBy1s9FNk-bSoG5H8dq0dsMJOwolm9fkkOmfgPjOC9rYXE"
"lFZun7J4WDxMKxYVj6Lorjn7KPqIeLHxZH2UOPKWdrQeVryCaxkI8DEWyntiISfY1j+GpNFAIt2uMQROAiQGg+H4eUpczN9BRSYZ1-gOSkkfvxbooWMIUNKISX9rOyxnU4cA2GwCJJ3X2-02XjiNH0"
"uWgAKho2F5orDkfbQsja1UxrogVPUOoM0Eb13UlqUu5tVdiDiC2iSyCxdcUZJSCuA+G1DowtDNENUQhVyVpthWSVgXrTHIaplahQAoShhkUNQGFYLLBhe4BEiJUStT4knbWKkL5ygFOBFVMMs4564w"
"KjgsCFNCCKI46YZpyRyWUQ1zRVUunnjgXbURRI2yphBdDPUupqQRKsUC4S1ArkrbLcOCWiWWEj6rK3xBmursJZLO9qZEjlLZdREuSQ9LISBtljqPZK+pCxHddNTNRRZcqAUAEUMHZaZzblDJZQy50U"
"yIVrFHUgUkEzKpobIomUiYax0Sobo4axLPTHchErJVSskjRJcSJRJkrcyGlKoWNibAgEMZDyQpJYBZxsZNYCc66BPOCOOSNcLiFU5qxUw2RHqkrU4z5zUwKmJKeqe21daCWttfKJ4KWhFa+aSWOeSx"
"01dEFxgWOsSpF0VMMVhJYyCQQwKTttbm++9+XXrwLbOdSwxrj1snNmw66dOjhKISXhkvXUN2z7Xo3LhISGPS2+UISy14Ydp6jK8ZamXS9enMuHPjqeeXWE0prvvlUtNr477RHW+-HbjDhxzhri+Vce"
"0w6dd+VJFxhdw7WpDRUmeV+CSvLt0yhjyDmEEvS69OMsex7Zcgla9YFuG6Vmmet94dX6ywvnum+rZZlpZ8scM9+WwVzw4BHmVea0LBJdOnDPfKaZnhttjzOkuA6hPrfo1hhRHSRxvfqvLeURbjNuoi"
"srUwnvLGV9emkeO8+W9sdsNE4Y8N0578uQ1fr0vOpWlhvO+GeLyjTjxVd8o9W6Utvpsa8Vx5addIdsMoU4a7utJy4yw6p2pnphCGMdXW58O1U7ccNY5HXlJYPvlyV71SGlm3k09+d0w66x7H0y506Z"
"YcNuTWxDXe7rLWWhXaNp79eOXR8r9Ske-SWgGhtz1mPTo6CrQxxO0PKpNQkmDi4tMqJWQv9XqkTkRRh5Mzcd5GRKVbt7oUn6dLhCl+OlXOWszAgWGhiQNjrgYvgOfyx7vtPqezw+UDMVDsamwYeMVf"
"MQkleRx5TUVoVR9UeBk3MfA56I5SfybUTUDNB4qOWo0leW4mDaHNGidYFEQaaqrxOVWFHPw0QyuNlzikBnxXFVSAz9RehcsSojN3oCuo-a+w7LaR0fArfGt5cH2SYNCovG8rmiGHzJl2cHF8EhYMAs"
"z3l8Q63nYauAKLfcCOzCXpWNCl4u3rYpGQaOeN0SCBRsxv1B9PgAPIdx6jXcNlDwR+T8PDZfiRXEqOJuxvAFEmn5it5PI8WG8vBw0PJOh5W3qQ6+gmtmiqgvDXiNZmPAJzGHKfmIEK2BW7yg-P4YzK"
"xdcw5I8P7WWIiTlK4fq9gnnmcR1HE8XaCEwLsHKigwe3QGiiOayBHKZnGcll7AKSkSxSPcVJmC6tReEQEw8xjJpNEUKSoAOX8U2OMolzBnIVCB5+REPZchA5Hf9VMubvkGwyTUcKoceVqjMXlr7WS8"
"zgolmpoCYTW55AafjsEAjRIZ3aCC+HzmA5HjM5QzuccB4FwlMRY5kkgnaTFe21k7a22Yg6LIpqZC0ozcHmk3v5kiKCLj8JOwKHk2SGlsxT7KYlhxDM-uEIG2+Ynsj210PsNwNlncVhi0c1f0cdw+2C"
"JgMzN4vMaU0EERT9HVbkF8NNAM44z0nkNJShKL73sbKcpbqJ5EH03Ox9wikZlcd0NObPSRf8ZZpspBvZQafVXL0hS9Lx9Gl4C4XnE4739jlKwanSIolQQNGbkXeNn8jgCaIYLXeOjUANNJQM6ZvP5C"
"TGpYRm8BIqWFiUQRUYAjUnp5fmb6eZCMAbuHogcuFNDGREtyfJRjhL4-TRyFUies4buKbqs79lR+b3lAczwT0svnxPeae6BZMJtbtEDXT5H1f0ubw8-GiG88K8BHMZaLwlUmh8fxnKTessNvCkbDKO"
"VAYtnpfEim3zAOLYujhgyMEcQz5KAcE-KWOMrkC57YmozI39gMPGSsXiNZoPG6yCq2H57no1v90Q0IMCYhcUw-NYCz+UuLTYhp7WIef5f2XtNTRATD0-gJmjgDuq1DsjQxYwbR3EZWs43Gjb08Y+2l"
"CNFReCl0AYcrXFg34aBu5WVm6fMfCcr5XAD8UNFFySQlJagSwDrywT-VcROuFhRwVQ0wxJwr4wBSs+EitZHeDiiYnE7oYGmLu8W8TsopVTxjU6abELkKUFhefI5jgor1EaNEgYPyRJRALK0O7ufG2j"
"iLmUdRBADP162QHK3ElAQ8cqtUiTb814rt-xGxwchG6PxfiWbpuDg9iapHGcDbeOrfhpyJhyZxdHAgtiwNLUKyAPSaUm+djIywNcAsxt01I-o6uql0I4vGHIHIBHlsfzGGhQ7T1PeT9IPut5jwEIkN"
"WNdDXxwDgKZSSNrnJSzodWHMptBWx8n8t8NnoMqZXkPf08pAjXbFKxwx7DbscMOEy6552yHqnANX5hxw7cX5Al8zPjLphDlLlyOrc8Iht1Dpge2uXPHJss6BwDhiRbTnPlAefJiivVq8+Y9N8nynY9"
"el1XHk3bfpziRYHssEK18Gry0xgubwxTY3yjx43ffbNefEsudseAE-OYdoc9cXTbXHOHLflDGoU6lN+0HPaXF9ZQnjPp2pxPOQ6dXGWccIZpl2pkM0331vw5cW4cOcB5ci41OPGB77kUO2i8V5Uale"
"OXbY59H4Ek+d+K7AXPCxy5dN9usVXaljaGxYNHhTPs2dr8BIuuu3Ctt99r6NrwR8+vOL9OOp4Zau-TKkOjzeAKXCkbnXHKWacuvLEaybXTi9uqwz134Vn0x1yydN5Q6arTTHrFs8hDqPQuhY8DlOQ8"
"nDRcePJOd036NxWvPi08LYR3qHbhwueXLry4x6o0t9eV6FrlxIOubPww1xyviO9hI3j26aZcIXwQcs7vDjWL7xtjPCWWteS6cGv0BSwod4y1xl0dcNqHhbLbFumvLpztYeC72HLKc+kadi7Pr04c+d"
"r7Z8+cUUcKFlxZM+Z8DAcq4LnMOL4Q13DflGOIimxnQ8yXUL4AEs78H4YxvzDPPl2hze9OOs+2G8q0quuOnMM9K8J9cXzsB4vKvOV3HbkfDPLjDPre4Fw68cq3g5T6YTGXKXPPLHlbgd6JzyhuR9ZP"
"sMtOOenHTsYMnHBuNuyZdNuzR4cY8i568oZUvfRMSsfTTdt8Y4Spj113ela07WPljtpSi4Y5TTblvjPpsJBPJo6E2vGvTgzcO3CWU7IluewNXphG7yHtjzzBeOQSk2G3I8JdD5l14JnPKg9aQKrbYQ"
"2G50pS2uEuHDmS4QNTfTonHn04MGmfGWWiIDdOVK7pxAtl0064bjPTk+lGOmfLh14hjHlx7W5ccORW31m8D3GrYmAR+VzpeJI6Q4dbpYuzn6X1GFWxyWQyVZLG1QC8J20kv5neJE13vBWzeWNNBxJK"
"UxwCLWC9ij7hLpoPIzHD6TtMaXbeUVqOH8aasDi5KS0U4W1dBdISMPzp9H4EVUV3dqequiqQREgbq3w2qi-G4nwEvzl5Npk0YDm+Mm0iQWDurPuMI3mii7WREFL0FESXc9Eg9cEeAxZMVd7Aitd+A-"
"Rx3P0zyGkYjLJe3XQux9po5h8Pl7BFcBASTaIWSM8UXBUmyvETMi0t8e8W6y5Q8fywtolSxEku5chZ3giQ3cX7HAsNx2mAbuHy-rdNyiXF-0XHzNjsSzHlEdNOZy6Hu-Wxrfxeb6kEdPKC9zIM98l5"
"bAHeBivSe7j6G9V-cZVEx8n2+NNAuwk4NIA-N6f9lZjuWCBmCSSa6iVG07G3ZPQUB0osTw9tqbWBvRpk5qVGl5cjjcVWGtjmUAj-VYyiItpHNEi0losAooUCL97PPN3dWjziqjDlicL8Pb8hQLni8A"
"q6ErEYwV7b20LksV8rAPRVRunU6lrcWmLhQyv2OD9FUfDa2VaWDDO9na0c4a2qwutAjemrgLe5qz4XNZeXlIxu+TYCVSeHZZdri9ts3mcHL4Hj4OM3RvDxdW38Ml3e6GFQJVLnMiGCLT0q+RA7nnGY"
"WEpsO4LZlZHKs-UqTuaYm0s5mun5CnL3E6nzsXs+LElAgsJYMtTH8CGHWD0Fnsww3mgMw-Ce346zpRvac15i81dTdJjkeysJTWcXklzbz+D1rwHfY-6i+Jh8SYKGmmw8bJFDzW9oiaGGT01tcJwnC5"
"UQmQCqk4GbAKYU5ay4anEwdnYxsZqeMkRIMGgHoYYjAwHCQONhmbl4fVltAqT13GFjeZ1UU1UUDcdE1ZoBi7isnY4uwzkX9bLlbApdU9DwmDIVvZaHAexgeYjo9zVCI6i4zJXp8xCxc7E1fEIAixnP"
"73X4mtoIkrVndOui2hn3iNkqcv4DkchXcLP4uIFVegKeIJm0r7p7-NxJ5G4rJ87N3AxJNMpx9EPmczsKdAl2gNSuhwtab-OUdDYaTQ-HWFAg2V5HGSaL1AxqA+GlzWnNqfejWGwuM1Qg7a-AGC951c"
"NoaMmfA1nvabCTt67EJdEWOhytcbqDPVetrw3huj-byJbjJcijMua+tlykx9XBGuRASLgbme1WYj8VbD5VCFFGN1gCqEnwtofSXWWngJcbDkNLMCetXBTobCiZNQRi6rbBuJewEQuTz84+Q3ss1eyj"
"pAitno7Qi9BP2vK0nTSP4ioM8QimEquagYFI0NtkPyVMu8NRuamwlo+P0aJ5vORgFHQQ-tkAa99del5bzFhOwmT4jz4cd66S0KOyWK4iX+LteRp4eKGCLTQobZMphL50ETBaWzno1TRNy9XRtoo3XV"
"7UUk-VpwmQJ8EhZBHOD5WwhKbGe33Oh7q3YPc+hlljmx6tNIoEZ2twWL83ZSKOh9yBbTUliJ9Lj-c18WMsvOcvR6mpHDHptyxlzTJRHLhpxotbbWzKl8tKz11fTbjlxDpgG68bZcL8s98H6bY9NV0r"
"F7cx306dMo0x7ceD9dmz2wPrnxXgYSNIJzzxxnnmPO4jhi2NeO5b551lSOu+mERPfXXpoFcQ55Lv149j2473LqEcDCxbQnDlwhnqXLis1Ls3Xdbtlvw2blrrDn1x4YqztafUA06c+t6YqWsu3XfWd+"
"jR2rxyyodMNuD4GL59VrnntfDricS4Yvz24VjvnGSpjviGpAMcsk49qcs7zBjyloF4Q6ZVF541LsGhbR34JcOXXpj1rEd+OERzzGQ3ylujaYbcL314cJ21tj057Uv15wAB6ns0jtzjsuM+Bac+srT6"
"W3YOmHAICzzw35U484Yrx7a7Fr2Hcd+K4c159L5dMeErltPXAOZ74nqnTljg+FescdZdLkjduZR47pSBYZch5z7YVLhDfo2i4denPoa7cpcONK26mfJMeGO0hQ+c9bYpy30kZ8KyPpyS-MOXDfdo02"
"liKxw6SSJ704dG169AnwS-Bti4Z75rvad9C5bJrqLcnuQwMcOq77c8NSyrblhwxsHA12gPa8NU4ZPC3HKciwOj653aB6F2wraLD0w49R7altdLAnQB5KkZ9OJSLOHR8Cqx8toHqG7JxzUS5ab1Trq1"
"46YkWPKW-XFGCytevNLbrwofCgwyhw33fqxa62yOuHF+Niw3yvaRV4cMcbrh121SE+PG8S6dM40jtrz5Wp0a-Xqj6pLTinNaWHPRBGNcMUXLR6LnLkGvboQQXXcsuHbnW9Om4QOblvPXtfoHTTPlwj"
"l10enPtMIKhBPlfKCb9d6Y55x0jiNjwjnxDbl1qTVrn1zzSoLcr7MdcZ6EnFHnzjQue3LfgfRcEzrxth1vWRYZ54cQYt46b2LltXGnTbaeHYyw3z6zjjANxw3PHCFxwyPFNojbhTj2xnz5aKeF9Arz"
"m3ahby5Z5JlTfDqI86JXfM+mzjLtzyz1tDlKeHDUHtPp1xThqDRB+tFwdp1LZ759n6a8y2bG87a4ciTBS4V6a0w55r048eSZNqFe0YV0vlLjDthNe3XNGC5tau3aOPG3R4xwwnHNbXwqetOcc3vZ9D"
"15bwx4Y2x2CEOCWSVem3bnaRSXjPCOhSfhygEw7bcSwbng+e1sZb8D203Tmt58QerZX2PqC2DRenLMXhwbtzDPPTtHkkA36YXhoT64tlnDbSFOyQ06lTtfA+2UOfOdOgbcNYcuL8Oe3DLfUDXVmcJx"
"ruB8WPGEuHJtbP0trTemvReu2rU4dekb1tGPFZW3k2EMOe9uuUuwwy4dqcs5Rhjx6XztDUuevFtMk2zpzjnDOdQ46p015aZDdtL5a1z6Fzbroyba4jvLFKovDKWi26dcJdaYXybLMzPDfbh0zZul01"
"z0jKt88321I8o5C9+1L8Okz23oex7coLN+CjuXPTa2OrcI4HnryZmjys3PivY66Txw68xzmXJZvnw15LtqNeXXAbrMOPOtuR548DAIboEe1NcueAolU5Uvo7QaHLPPgNdCO-XW3TnUl7JHF8j5XwIK"
"5Y6BrjIci4vDHGxa9M9s69IM7pxGMY21lUufRLvbonMoXnl0nQemJPzrJOk+Ou+qcL7Hrwx7ay0n0w3Tjy4UlTLfXTFRftzAsHXQ0HpWfShZkvZdJ8eWCl2iiRn1zwFeQPw3pLmHIOgbZxzXpJJQCo"
"aZLDj24X1r07WjPPG8HS199uvHoPblDbXgXHGMa8+mI9cdepy4vvt0hXbri-HmWPHTCi3PIMFLRX2vwy1TXtlAJZMVd94FERyhlytTRCy65acSnwmWE33DI7Z760lpHpzCkqcT5PXnO1eRHd533ytI"
"+mvLfO-Ls2UVSfV4R53ynnXcVEq7RHTHHhuGktRTPflOeO8ecuktOnWfJ9KUjwl2kmUW6DjoWvPY6da34DXjw5R4rVG6ZwvgPDXlDtrzPhaPB0sa71hpLMLEkOMI6rTrW0CLXTDLPXDsAYUpwbPgfa"
"vSfGW1eA8h5i+uR8sHyO9mnGQ7dSqkbZN0pHe3GkoTlrrzHCWXHHTpzSB0Iut5JlXhwmlQxOonjCla9c0OkSKuXDkPHideeFZ3pTo3SChy0ktNy3LjGvRMQnec+2ZFOvO2lqO9OsF5nyDLFLIaQe1Y"
"DhnDilOjcbb1TVnrWyvfXPrhbLnjhz0ptWvKKWeFVPlB9L7Vrl17Fa2HHrwc62pvnPq2ZbaEUD5a76idq57rkN6YSqmJ5Y6816U400HfDPn0wx5wXWmba1pPjx47hDt0578qgtLdK6Zp05lvkL48KV"
"y5q+eS49W13Qci1tYaxRHOqgPW6wNpJKlVU2TAJcCuB6K02NScstwnOfROK14pjpSqo4JLJ3wwVRsiFK65KaGUEBEiUVs8Cpq0PidWV4xyjddbII9on3TyygSYbq4qJJKrRDWpKKq6IKinOMtDD0Rl"
"iSqwTaKIqQwwy1PWg9yJDMXBVEya2NjILSRodaOyySu0y5X0gSWpSoTGtjruhFHHPdCCZSyIpumqFVTBXOaCaqc0QlJssthqtNJcemnGVOr87y6wzhzHHItRNuGz0ybfLtrg+nPbaib471ytru-LZ9"
"tLE92HrDoa5YlOnC7sHCHDPbGVh144y6vovCVLb0hEDy63vHUueuWOm8d45Sx3YQ7ba4VRNN94Sw6bdNtC4ht0bpw1ScQhOkZRDIMZdn5TDphvxLfDE2yrIb85P1M+T8ZW10hkD759uxcY6Xy4MfPe"
"UrrREyz2puXE4nTfHZOu1o2znFuvFyFmMPPQjwILggCGB4slNI5oBa5nfn5kVl1TxKPmtDHI2Wdxdx4-jhHAJIijXysNCPKIynygSnM6eDY2V4SLpQZAv4F+-wjGNFN3P3QHmyYjFFpBxWo3rjRb3s"
"bw+aQLvwpwmEm4uzBArIPTx6r6eZLFTfQld+femdDlraBfms7+6nxU2ZbG-CQkOlTqLB-axsW5iK-mMoU1QoFIcD5yp+3xfJGICIu6iROPeHgWaCLkmO069vZcv6GbHhyhqIoXA7sbfGxeZ8LDCeFD"
"hvQasjDn3+F3XAjuAIail5UeOUjnzur+Tt7siQI4wEaBzjPKhBwZwxn3ODx0yjoeHGnCxWFzKizwN8sM4GEhoSpfrY5K5743jUbLkypLqjhoCTuDhiGmUsnwhSwCEk4CIRLLV6pNvi-poeIlxUmzNl"
"O4KPWO1uT4RKtm4DJvioQOpZQCYs4sJpVmGKz6YlbyKNqCAEe6FxbhUTm7I-PT-nsOawgpEiBT3CmUURGWCR4YgxDOCQxVis+ENEV1YAU2i6rpwdTojgbCD23KnOkLIFMrczJU3BUEqDk4XBzvrIOn"
"kw3aOwkQyIxjFfA1ChrwtRPNJQmqh5ke7GbMOe6y+5D-q3SY38uzd6ASQgODxYJVzVrqraDBsFQP5SP4y8UbtasH6G0gaqkCxakDPafvO6+z192bg6MV1RDEi8NQyRRqqHIMnBBWhA9slZSNJQjMAy"
"GiMV+6ttmR4YSBG97a38YN1BmEwmPl66AurULwzMZ+n02qHjkALy6sishQE0VRPzEHngEiouYQ-EoMxKBiQEMr4KNJyClFozOfWkZ0L+oleugP2ltpEN46CilRy0DF5kLxORjxNRBAKbZcdGcAqHhJ"
"Vt4mHWKZSYpsvgTcDNCTGOSCxfjwImvc9UQ9CBEH9aXZADLgd74LFCkwnYeX8HKGAtMk+xB7VE-sUvLQlkCddRhnqPXxWZfO3sRpkaIxLz2ZaXFkYt0r2lMF-yzp7d1LJddAQEeIU4AXFPVpHj3JeU"
"rlRJq0OGjcJrVh3Uw76xo30Mux0fsM2F91dkcIfRhxDx0G0bPmoTyIrM-4cDhuz4QP18PJ9DMed2wthcPTymZMbcyDY94BLozeHgyphCymBZGTR3p+Qzxk24ixx-y6DHwUO1vOD6mogqalRRIhZAiU"
"f6Yut5PLjsE+sw8vAXgmv4Gi+yE5YzzZPuoh+WdTShH5DVG5qmIX29IgxctHU-H+8HBh6qTJ8Kd-ei67xxTsm+q5WK8LLAqiCr1A6FS8H-YwInQ7njLcDzZkJvrWXfVA-hx+vRRK5milYA8irADi5C"
"IvacJjkk6kuirWVdQFvsZbhHikXMlimILoeEfBQFNmLLtf52ERkpA6PyXqowHKgR9JhMMYMAVVg2qRhNKkjZB8jRKPRsqi9bmgqB-5b2kwp3iKY1wS7gBwExpWdRRlkmkUFIQ1MJWeFguYyY9jC4gk"
"9nxG8G2HA-97EvMz5FbpCe8If1C4E5IQE4HqaymQx4zZIPPnLWyfzs6KShWd9NZ2I2eSS7TcCmm8A4BkF38seM4hDkjjH5HPjsB7LDzAzbPIFsYs6op+mqhgK4lBZ5uhQElZsLRqZJ7ynDtkI4MvV4"
"sZ3Clnorog1f1oUqwg9G42NnQiBNH1cHInMeQbLlcjHUzMkstHZ9dkaUYanZh4nBCAZAVl2Chzj0HCy5f7YCg07XxQvS5aBfbwTZrmmkct4YZojuZ-Ew1nYRzb5aL-dt-1xzk-rJeSuirEliMAsFAw"
"++6iPrSUtiI2Qleh6muaO7EaB-qPShN0KsJWTqes8PTDigOQHcaBfiAPyyL9qH6+JDxaKkOwEaX0mqzociZnpBbeIi3ACHO8GHQjQsUHxQzDuq1bRUZxfZrfXDGhI2EB6OrHgEmIK9VYGoGCujJmiW"
"MqL8-glSKwYk4mIhkUCgbxcSDiYD80i4SZwOF-ExkXY9qO5dficLPRpKhlCiJUybuzJF4YfETqLzAJdDbJTnrOxL9NEeNSEjFrcRSXWLiIGXip1hw6VE5dGizDxPTauZIFZgowsVLCahgpdBWAcAg+"
"3iJQ-wZSJ8OxAEZSuvJH5jQWoBOegnMYTRiGsLGWGKqeFpCBGI7GMTDkwDX-PAOCvLOB+GBAHg61EJJapmrjC2QooAHcYwKggv2uS0gyv9ZwsizIZCWAKrSgCXh3dgglQvM7EklAYxkoaPAgOG5-f8"
"ENsdGiAVWzdRK3NI1aBBNNkhiFL52psO-L7hk4q+mDffy6ABD8OIy+R+QsU0jYNLuihI9mhpD4TqI5ngMbgq6boVMKwEQD-ppO6d68mMUMfT+tgImJgTTFCQIIgtSCmosBRdAEy1gqUo81DTmDi3jA"
"JlsVyGBLeKC2RE48IzSLNe7IwONf1HPB+FJfFTKccIdUNqCBaiA2IJZJz0WkIoWgD0eH2t-bRAoFf2MYAO8hLknkf76d-nrVg03ArpC0Bffmk9r7QpwF6w2X0osDRTJRdYWF2KWvgMqcBt7Def56BI"
"lYtQ4ch2SuoTni5EcSOHJ5DzQMMPoKigZgXkrAKXAuOO3gFahxQ+VhWWw9ADJWYw5+HwzAZJYnrqh4kimBZRNBRa8LapSDHsrCh1xjtaG-xWZOI7N+gwYNqShy8e7LJGz+8GV7ApvAypiLBVIyDHoX"
"0-QSIWiz8lm9ebqIRDL6GOqkUePVJlC5zQhQ8Rxkk-d1t6cxQdASqcGMdbRzAR3GZAyfnriT3Bb9vY7TrDvj69hhCqq6mcA4ev0q-VihfneSLRYb5UHTj4egtpS99aZCDdV2ugmXIxWKoEYNAG8-38"
"sMSGIICTsBh1gVB8ks-854DXAs6ao1XisSIR-2kabzkRKrPJCYZOXAXLwSklybAVaqI7oqCuJl8Kkz4eh5KNRiu9TJprUhweJimkU0qPpK6YoliFiY6tkqW-WGtTgfB8wVo3gTEhhYzmWWgZXyFRYL"
"TDAElLQjtJiZwTcgyIDM-IyUlY1taEcaSmIuiMSANpigRhInsGWCcRXHSX-kRChYdrIx1yKBM5cmBkXFIgcghw6cwHGhE01iEhXaYdA2XtIL+eFFf5KOtMmaYf2QweRihhkwDNeuwBz1IMzMtAyKZ3"
"YoHBCUl2BKxGRUkgEPH-BADYn4WRcCoWjGoIidDIjAgE2QBC54x+TKa6WEnywUqzkf-D8udI5A-TW8ieEaOXMmpKc-mfgjQshZxWTAqhh4QJaN2ojGfmf-2ojJRs--sRgFT--E2fuVPZDRntytwMmp"
"mQwxbxeqGEU0khzJJhrgIQmXpS4anGKWQGcHCOZtK6KIE0yk2i3Lf-2K0m0fFxARlKJ0btKnTMFLkjYrRGIgwdiWmgum00FBp7f+fSRisuKo+BManw7WeCyeStJL-FrdDNkodME4mnhgjucdtntYum"
"tQJHFJbKT+d9-nLgmXTQCcEOZfO+hrOXWKIo-ggvg-myQqABZeTzxLdTjMwSGF-lPKb3-5eFqi1jJ5GhW6TUVVGBKW1I2SXBRj-oxHIYmB8hTCecguDxfdirzjoxxCDACJdj3hosh-6n9D3RE1D7HD"
"uDZ-jikPbg6BR8B-lbqfU3Lb9hshq7AfM6Z98Z-9yxw56KHltzhv-7Ur-J4dGaYVwfxI6C8rGQx7NNNPiPYFMqhSHUpP0z7FgRX-EBpsyjp5CW5IgK33B0D5NwCWd+FXJT7lY9Tlcd5WfLq3KAVIy2"
"WEvKqUzDr1IkheHbAUIVToyJG0hKDQkNNfzVaQsWVwEGoYoE-E5CYnKoKvS91UvPu5GwWAqroAqNkWlCadtOhacDhMbQzNPBbGDLWgB8ENFP6f+rlgggo2plZO7GxCZA5gDFwDnImDjAuZhEeAkB6e"
"RcYBhgISEwnFAJfqILAL6S8zQgv8xHhvuvg4QHiq03AqOCAE7ix34UCJGH7ipCZ5IcP-l8TOwZ-HQkKTYwGFdrG6pzhcrYBLghIahtRXcw8AB4K5DwGmB33fUCPLacYAAt6mU4CHB9GLyCv5GPAwm+"
"E0JkglQzwA-UZ+cow1-UwTQU2tS9UgA5HYFEhWlCYw-D5BubML0ph0BpkhPhCPGKoyKaVt57PsJ46P7Xiw--ycw2ZPut-CZz-0OZ9cIEf-9mUOLj---P2hdqFZItfTHtu4TlSfP62guKxnACLSaHtj"
"jrZNmSIE1P01XJ0X9WFaZStLr03-4NoHnDxe895mfaf-ajOVEn6ULiMr--hwf-4bxVIo9aagfEAogiw-+x4+WhEjNQd5cd9xpbj+EtjI41szH-3K2C7LRGg5YCTpIPCrjBWr83+JVSeXOZuZryFIKR"
"oI2SXTWBPary2qGCSYX-lTZ2E47qv-Qh5snKdLkMh-87wY2MfsM02ihliqeV-hlSjOC4h7og21fnUHIArcq+iI3-GLNsd+t97RretNbDJJqD-9+jiIei7WTD2zf-Edt1OtA8CE-BqaYq4K66i80yhw"
"Oo2CLAfHAh5rzv8dkshgKC3Z-+l3yQTowHy6NgdLIufINP-2JgwSqOvjv-3cScDRUFisYJGHnYT-6eghshHEJJ7SOP4JAM1kTZAQcyJZAQajUf+xh5CLChFHu3IXHGq8ifk+RJkJ6S-VMp6GUFuDbH"
"CfOGHLMb7-QCMz8wPVJYa1-+rbWf58Q8T+pKBgDt+kqgZFbtQIPC12H9-SGS4Efgo2yKYBw0l7sBDvrJSgU5PyKNkIWPzST+eGx22UhSIKDCNiFcsEf-l2gtok-4XOe-O7IWAGjWvlBUON+LGsv69R"
"-CtfOaVctwKxxuhPWYb-YxycVI3iieYL6QQ+Q4x95o85MKkuWnct+fkaAQrJpvVRabH-BxHcad1db+qVyAoBzYpbMAgvFg+nIPf-OgQst3YctghgORipzAVg4muPkvKf7vZf4MhA9wiyo3l44e+ybc"
"V3zkayJAHvlv4DHoP9ye5YPArhOolothKxBVZif48j6iEVCQApishGV8fNvRPQEiW0HG1p8Ik-+BHGNUqrsRuwy77-AlyStGyZ3P-53A63VZ19YES-9cgnDf-8CV98FLckuZ5KFBQsM7CcmkgCMUED"
"gMnKUvldiANeOfnbAXDExnPau2tADv-7ueC44bAkiLXsGH7PX+hLDB7DMiLlKHZ6dl5Tj0dwI-1rh-um6XqFbCeKzPhCf71VEFvuMlCZ1sjk9FFwdETHDvadee0-18PymZqTD+2bY4gPOQA8QO0H-5"
"Y3oYeG-oTgoGQzrgOraSpI5mhBoOMwJiGoE-+9Jg4IJ-FDvxChCwH9sOXhiEBTL2MIzQCtf6-IRDeSF6D4wy5YZEXFNccLrYqfmgwtpLJhCX-+1JgwuMKllsAkdyv-woT-4FgHyKsDt9eCfUcHethy"
"18hwscUOqIkS4eQZaniS14ZIFYmrr89k4LhBAUJlxERBa3KDQpA3IEVXzDEx-wtmcyA6Qlin4kPHZBFA-jDZt3NPUhM7vkALQ4IjAShpaMyWjBF1mxlrgqCQ-4kBGyrIR-+xXMl5zLvj-OApEd8zQz"
"BstzomJcklmuBnuK9Ei437Frukcoc4fNJIYEJgjHCinY5ILp5+wdKhNtkcWHdFoJuKLaDDHCARm67GUJf06Uj-Jl-+fH-ixFMYEBQrpeBEnyuo1miOz---5-kKx6MpiWMNrbtZNpYbfzYIfYfJRoRC"
"-xigQF--50QaENAS+od-yCMLIP--yYkiYZp2+VKAhsogLHBNYy50sASVQu6dh4U2FPRtYlmApaJUsbgy+QBkPG92nFLYeUGCwpIeeOj4jyxElxgBkRApI+2VCDX7YLdoMUZODWUCw-52dXlfuwqx6L"
"Se9y6NNzgOsFqlH+nMwt7cFNlKMPGhVYssOLqmSUxgYCKMFFQT5kcGMBUTIT58uKJjDgqJCQQEQwNpTy0WCGDCptD--yPBqIgGFTLw53+WWMlQ8d5iYMJzRxqMDCNAnP8KEBwCheiaGwouSGh4U6Ad"
"MxD5oGbR0+iE7x3FADp0aNmlrbSBhq40eBlSZf4UCwOhHCkqIFMxmXBIp4QdAlUApFk1CB5FWvPRAkWIRQ5guT7sGNIHRyKOTgjkEJjfizIwr--yoMiZMyMBtWCRGFLLoVHMgZMrXHicgcGWkDAgVy"
"Mr-7kouBByuFZgdjDDywudMCQZ3FmPo6hk2Pf-pQQxR2405-pQ6c4y9ANDCU6p4ZDxqzDhiVGykDjfnSyAoYEte-NmV+TWJJNUOMf9iYQ4IYaUiv+qLqB7WCq5aGaFnDwAiPnGw6dKibzAFTyAWCPM"
"OxZmIkYjGXCIAyJOCsyQDBgRdUDBFDgYE1bTEX9W8nQQlWeRSBJBiwAMgOZAocXD-xZhc-XH4EqATKv-8PlSRCQsCp8yKBqNLIf4Ig22ufBj0JCClxzsr0QIU2EtChI7TpIJ6Dy5AQNMExZiVR7TRo"
"zAEpBBN2WtQHS7WeLDJhcYzJv5v-6N+iKWOQVDgn-2+SADQoxUoASpAocIfREU9oX0wCRHAi3CExty6H2DAQiQYCQh4M4TEAkPQhlxBAbASBQkS+hqx-mwkAjwH-iwUDMiFwxn9F-+7USJkwDVz7Jz"
"YLGURh0BRWUbuIVFPI7gDXTTkwab-9uaZGBmNmxkBMUI7bRcipI2hUmdVkfig5MA8LriYBwzrhmQAHJNBA8AZRYAIKbtkxYKtjfThmTdOqtjIGEZhOJMI0doSwStMGCqk+0OFcbf0RgiCjk528O-82"
"PEkk7b--k5hO2vrIBlU1oRACzqEG4oYZOKhAyA5ykkJEsESpN-0q9oWZy2LcWIgcE-+5rDDsGZ5Y4Oy5HLgwOLKBQaD8+9HZQLJTn-yrT8qeEv0+j6sXnG4wdFSI2Jg0cGpOEGIVxoF48OE1FB-Lhx"
"YqN7GePSv-qdAddWPA--+zDCP-sQh5stEKJV4kQsg0AE-UjRRAo9PHG0pSyAUR--9qjJFmCwOWUkyQAIVmqpwIfRKg4XHDxbldxwUNDOMr48XgJmNgY5KnHMiIDvhoQMLEnWC4sFJw5Uf9kR-6yM2x"
"WdTFxefJHpieQJy5Q6mixn+gpmcPV04g+KBmyqsfFFwQcWSMyR1NkOOIFBz6p--yIFJBnFcvNEQhb--Lig3-60bOmzRT-8XQElaUKueoTn-lYMWei1xyLMGXRUcRXdsvT9KOLWPi4M2E-bkTQE6fgG"
"Yoy6E7ohZN3umMhf9+cQGQSs2MDulpQGfhhd4iEcVQOA3o+M0hpN--hSZvyo0gCDKux-GyrMWDZpyv-zIIJHU+7Xf-zYtyTTCnhCZhg4FxEEvbhf+LGSCNKVhRS+GvXTQqtKqFhctgMX4MSBEWqj-w"
"Jcbmj8ydamgUWGPE-xzaYNJvzeWkiDgQTLkSQIkEkPxgsyISBtmKgU+ADSS9IacxIRlOCYdaW-hw5AgXXAh4IGSKIWgZ0HFXgI+ph2ScGPfHRgAAFBmxn-XRx-w6MITOCS6YQZPDP-96BbnEhqQyKd"
"YNEtBa5EmawnowAlqGlzHKMxpMWuJYwbQHP+xFGapxiSOcbhttMlR8EXnTYluSMgXlP3ruSLmiBTkpMov9uJgOFftq3EMW5wLMmosvBQ8aTU4Np-40SM+0w-Pl2QVU1BHISIMjBSJNFf2tgrRp++Kq"
"Q1CgGq2ECLRGRcsYDaTLnmYRRU4iK7tsXuiyk8GHeLXQVCWPRpU+UDKIYUHkwhtWESrQmCPFRgyNh9eYJOEjRGtMf--GxaGKXXhUAX-3pgOABGQKYSm+UGAg--2I+AIDthZAooTsE6ICiaFlhQ8KJl"
"fMnUS8ORCVBERUBk4cRqBIJowMf-+ZAlyogmuKxmicGxlaQIYUkzSdHVkiKLJFM2HpC3+BFHUDwNeG2HyVKMPxxREKBYtdBqz5KYRhElGCOdxZAlvyqfNFxSJHIOosIKPICXPSMb--rQI+MBf4EGNM"
"V44geDFEowJEDgxIAZLWhzgXgA1-EBo9KsKn3BGyGKQ4JRAF6KYZ4EB--W--9HIB3coDnC58ygXBVldqgUK25UUaB0UIAIJ--fjxhrOABihOFJgRA-UoE4psNGuxyzsx4EZgDaZXvjnQiWB89lv-9I"
"BBCDQ2COyzZHXFOgNl7weGDoUQAoHTgD6dEgbtaYoS+TQg7YohFlnJMCUAg+SWlxsAdUDzEw6In3wEwpHCREpl4YWP3jRAPRFP+FKI4koE-+vAKvpXTBUisI0RKQUJ3zNl8hdksz5msHF-8uj0sFA7"
"q9CRoDApSJaVAP4oLtc8cpnKY+WY4VOlmD8LhATFTWEIB3-nrhfTV9FjAZoZAP+6UiqexGR85XOxW2PxaGYc0b2HCLqYk9QOWRxYP-xLaA8PuLDM---4ABi5phSZIKjv-1ETz6f78Lbki4tXdQKM70"
"yJWVmN--+ScdY6Q+hVMTgmxovaPUUANd0Kjn5h4L9lEgbGdkEhrZbonFGa-sGk+sInWahAhMGKczh55ncbjGqRrhBuCz6p8AsMqvjHn8RqMvhDf--zTos3UT5mIqKxxIKsx0UGGlonprFrh+HHAGPh"
"4gP-sw2i1Tgpbc44CInmrFxSKB04hn---AAPF5MSICOgaCWm81KEB8aUU2U1RLWUkDkZI2LWEREmLmlVCRgjxIRYrUQEg7FeScZhAkDDHLQVpkI889wANObHMPbQ6k123ERQ6qUSwkAAysSbVWMI--"
"-wAFKbf3jgyXHIrmKX918KgmCGICPPIkw-JMPN---wADeywgSGGP--76AqOYwwTVu0flr8JJGVSCYG-PEwVE+KnjMGfoYSif+DhFQixJAwwEAbthGFImNARCE2CwWUlRHcSPkpKGSxT4I2PHRRNVqn"
"DLbeYf-z4J8-DKKisBnf-4rH--+AAXvmLGx1MkYWJRpc+5hGgJIGFvlIUqpQvOwIrEBctpbniSIhEmskD--6Cwo5sglSEMZGcDsLHVILYj1sLJNNrLLoDACyDTybwA9vHwzuLZC7YC66LSffOVS5gA"
"ZbBCHb4rZHX-8Moks+xSvkKP+M6KwvMoHMYh-dNV-fJYASTaoZKH-A19ts3DREiTq5n-+XX2DATB3RFyhDSBv2V4jhmv5Uf3f-7eRySg5jRKhjidutPoaPDGtqU4srFbBylXPVtmi+WLVXGlvizBYp"
"ZY7DRAhtZv-nptNe1jvjo5pxcD73lpJUTogRUB8l6dMgokEm7rOadWfeTLuYqQLdU4oBF+EBo4EEPiB13QVoJZZYWgCRoREREzVzTLeaBWnFC40OBYnHzFLwIK+XmjGR---8AA6e5vK+T---gAGomY"
"vwzkU9puGmkFfk0CjP--8ABK-x8hFGCx3nypqf--oqmCGhYKoHXKgI4KS84gcleRJLnX5IMF6IbgYbKOm-4H--+AAXmy8u-PbZAQAMtjQASOx6UcO7OwgT4MJ3---AAKBhaJ4dSOmXVugEHy1mgTek"
"wRQlFOYF0EBSZ2FhQoRShAjgIb--v-24YNQLfPjD7--5FklXDKcELJ--+rZhk5sQTEJkwUQNTPrV6BDkoMUQGGIkITCf-y4Mo3TmQRQOHOAAL1kZLe-JERJhh---gALlgS0aC98MGGFh0URUHDY9K1"
"E-dohrWgIom3aFyi4oHTpVpCF86jClcsTDCAxPGiqNHJDC6EkRJtxzM8PxYt79KlKJCoQWTgA4wmTBNmwcMU-+LJiCBzJ--78+IKhDJiIAhS5daEqywgaNMK1xlPBiUBROcDjmLB+NMGkRuaBGgSYq"
"CNoSBWQj0ZML2aFaVTnRKsWvMOC4isaPXFJWvDy41uzAFx4wQBOD-8+XKmhsNDkFfv3guouptXOB7n--z5UE2lwQMmYFgE4SDAhv-7c1fif--PiB70KEJBGpQaOkDYMqlPiyR12BRhY1EdbEhyUyKY"
"QaZITCGTwdccgw5N1BoToACfxCQeBywZQALI2DYB-+PEnToQcmN--NgD43ixgAPiRBsK0NlE5x5Aw74C2FRZtKCQlJMmaRkSwA6+DnhpYCYkBZ1nDnR4AOWAM3J44MCIyohFkQhoGNBo3gguEHf+RO"
"gzRxtI5cuXHDDQmIDqgcIwIgHeShf-ah144F-mREKmClBWxGmXUYlCvlP1LpkZ9xoaHNRpmGt32Xj1DBO50KVf-uj1LarFfSA-8EIP9u1mrs256olcD--9UMH2JGT--8s4X--NqiERA4so9wiF---g"
"AFloiRYPcHiqGDcFonRGHfN---wAC2wv--8ABbdFa6aMSRIsf+7iF5QocE0U3t4mE3oT8Yhr+Kw0SNXMVKUINOmdJOmeIj3S6MCEpPhnbuGGsJGIDb-7JHHSMdiF+MlevBvzyX0gtBelGCh0iC5SUo"
"tEV4BdFgarHxDogAtIJuSp1EybRgX-LLfkOIOO1utQHuY7JMWRJSxXbiZAHPmqyCP--DBVIjG1sRTdQOaHIVjQz2GlXo3JWiuNWjBOJ7KEv-wZOUOYDo845Y4PdoJpyJoJKVB39MlP---AAR3NHAIQ"
"GqgAsQ03iQDsJmaou5TFJP4HFQpA4gVNMAXMPkXhU1j+TmYE3CJsCQG0jdtbgQGNE7-9+JEDlisgqdVsQ5IVLCFHbDQN8E51Rx0Of4M7yUSkuQoorxxl4Sxcax0zRxYQspGwCvzgMBsjSrhGrvYJI5"
"8Y98mRhQbKTHNRI9gx1VbPdDtQBPjR54mAZIbiZ2FEkEDqD3FSo3l-eNF-AfQTnFf-80B9SgL---gAGVjq2M+aHZCtAGttBAkg5b5grYpXIQeg-9eTlQzBvLsQFARUWpaUufXJCVNFVRYiYIoRB1UE"
"XAkCyEWDDHEdc9KWTzw8iSNkGcsomWS5KFsV3lwvBsQAUrR+YE0ySMNCuWh1RPzpswnVmKCp--4KZx0QcoAD+FHGUX7My3BBlyb46ofGFO4gLzfsjN0Ng+5B-cEbJHk2BWnDRBdKMtYHEPhqMRzRaA"
"o6dFBCTagewaP5wQpLQAAiRwOBBli8Q1QVrKuQlo4v+W24iCkr0BRgIOqveC---gjMuzk-KCVd0xcOSAYcaQJktFlIslZ+KGKQv---gAIUif-1Wzi0zhrZoxhiiOalVDINOtRD83NoYD5QxoRtc5KM"
"QsiA5TEYqmoHPHhZITKYaYTSaIOMStEXFiDAIRhFELJQgsuygBCZFHPgbsQk8uYOevLXUiiocBNWOSeNzVFqBgI7KgLOWqC5p3fEhAExjp7FkmGuRKXBJjCl45Kc+yBRL---wADCTRhh8LC-H3QETg"
"AWm4cv65PCMAEsFhG8QmHEFyauAHABcEf--XxA5gobBQYnrB1wWIYg+FjwG0XsYFPCUcGGEPXSlBQQR7dsV2mi7TBJASjxYv-pulr0xJLJyJn+WDRHcYkpVT1JU+BHYaNSEgDyY9ccoVIQOYucomSU"
"PiqnbJUlCWSi4qWWCm2KykMgZjAFUj4uK0SiefBlQxHRkpyB6KOIIzHntiVVwgoz8ehBU7JRZuESo-ACv4dB0ObtrFkxaCEkotHUZChGoDKB2o+2mFkjlBpKcZinzup8H89UU8g34H28M3-olessCL"
"-GPCX-98ARyMWdMIddiw--s--+TUfjBXJi6JzJ8U6Ci5TBFOPXS6yoOIp4xM3BFlYBsWB00b58dNEQmTwDjz---8AAxcL-xVWZyS6RJU0pUrQtvGGqHgiEv5YkDCihgAoX4McoZE8dVKq4Gu2IEqUY"
"CXfiLskoswQLHDGRZGRWGQiHFNvsIh9nVXHiGqxLL3V---wAEd0VWt50aHhtnRUQuEQjbioO+agkjcV-z20gWceSYLj-785n+Cm1cimS0cU0pFEktocaC8BTqH+EGyWZGj2HKPJRROLk5HIsq9dOt-"
"--gAGQpupI5rI4J7idWS0MQXCjn-btGGgjnQZYbb8-XMw6c9LRGlyZHYXMlKaFRlp0da0-fbt7ZZKMlfgimVf--8AA2kSSnZ-7JKWPrlySAbBbKP78UIeyc+TJkEliQqTuKgWXhnzwEESTxP--8AAo"
"E5KauumEyaPBHckVY48BscRSGWAbKJRGrPBEMqjtmzwzTqjoQ4Rg+YWiO9mRVZqH-2E3TFQUx4SOT6IGrboE7lFIU2WlDHN8GhLJRUoIklD1ly5poxYgvNI+2VCpE4v--+AAbvDBhMMggLHup0WrcT"
"x21xz-yAm47S0otFKUbrR34Rh2CTNlAQGAgJv--qjGiVxyeyBnvx+WWuPJO1II0Jd+IAHv4h0UA8CukoPNyDxy2cg6ImhV-8dGDEpRV8KB5YZP8kyCZFnpElrkHlDInb7---+AAY+v---gAIH2QSii"
"oISYKzoy76cAGe2wqCfCdMRdspqTPNrBERqyjJDigJ68NtmaQqa1-bgvHwjv--8ABFOqCpRxwW1wqwZYKn0x4JBo-gpVA3s39GjKQ59GY2KNtimp+KsEqZlzxAHf--8AA980Ff74oZc5VVzySi1yVB"
"LuAGcI7bFQijYRaJLpRLMk7wUQAhB1-ur0WALhLE6MpsQGxHeRr4aJEkv-RGzfHBHT5p8uVejnIILJxnLhm0vzokwxQx9tftBVOLQ5vj---aWrlrH-8fJZj--lL-t1dpoPXGkvyzbwo+Lwb-lUPDte"
"aqKWJeYEv--+AAarTHb---gAEzThzjGz5Q4xLqjXnTPvVjowzxepNuaWEUNayUq9kpd09CQ0mDy+renOyIL4NCV-tAKX88m95lTYa9LryFqAo-85bZuWOKARC---4ABVuGWd+KYe7j0zdKZhFqyXa2"
"9uhhZRQcO3ANpJf9BIVUWVksiV45KbsAqF7A6KPE1pb---8AAo3beIuYP4xe-jGwv--zhvBmKBSnvCKLyhbgMBRhkm4ruNmuHlFRJ5zv-JZpIkB5sKUAIX2XroY9tQ8Z6xlgmsgmwwg5E8cQgFcEmI"
"M4MKOrGfRCG509OUl1RHYI8bIbkH0RXlJoCQzgcNN6KAIspY---wAFDRbYghE6CWIGjPbgkGFlrIphYosZ3g--hR0w4bb--2weKK+VIDIqpFQZiD8KO6ICREJsp45Y8B1geQAoGSMVBjhuzBlTTCGz"
"mDJaIdQNsJg+WRQOV1mTS7AdA97kVGqSCOMOwyEJhmGk3ZpTNpL-++FHHhG0zkf1cpSdpvU2VmQ4IcvtttFVCTuhYL--8Ov1Qkd-4bKiAKTFtRJ7YWw17Wijo93KYBU8MYd2ItzeKAtgPteTW3zk-B"
"xqUlpI8Jx4i8XwUFBvZgKqQRln0vbpZ+K0jz--gfQk5Tgy-vhgumXEhhdodU-4fm28dOGm2emH5Ms34FYowEn1fgnyVuZLVJlsSCIwohRZG1EPrm6LXByKa1pYPpuzfENP-MFaKBQBkZN-JXLwfqhi"
"KSfdqxHD+E+R4Zj+YJvwVlb6if--4ABE45cbJ9R1RIXNBxXCyF3a1VIFwdtCSmiKGWIN--wV4xK5wuCiCUYkTbS8PPEPBrUB7u7CuCrGHhjQQmFlHiU4kkRAcVYi8ufBEZIEPNYPNA2AzEgxoCQB1Q"
"pAjHFKKixwEHDxoBFS+gOIkoOiHVXeEPQvQVYoKJ-ZOUsDoLtpBy5cwFamn3igA0ho6GuW+2MceKXYGTfBbkwx5qP--9cUcZCJM78sZOQc1O24I3li7RAbX--+AAVKCkaSHTEVst7T8QlBD3f-z4yF"
"I0BpAEjpFRT5UUZPQNaRNIyjV7ijlgHk3RJwmGZiY4IMEVkHDXHNCm82L-4aprckMmHLBO+qg+e5EbMmmpFR3Jp1Ak8liNHg5KwQ05ACcqQsqAUBDAFySLo7IdEockAJEY0QdlJJglZ5vDhlLnzxw2"
"iTwxQ3k0S1+0HBbdjyrb5k6M26kbC8EUx94YWqkBTjjLnt9dsXXVkQ5KQIrSolgcA5g6lpw0zJLhhJ4FYRPpAXfhukzVgMSXTK-vl-fUHP1AaxuCOKYA6-aKHkiSf--8AA+f-y4xLR2UcWGQunDECk"
"jMiySCz1OwyEyookwUDFcokyy445KBpauS6EUwi7Jg-+KK3eYVjikPgkrhUzAMNYgIp5mOQcYOSICnPRAKSKSIXDDQQIRGMJBXIJmkqyYBASJuEaiaYIoOHgTCiG7azJt1MBCcOGEezNTPJS+EIyzD"
"J---wACl1WxSJROaAnB8skABpOfTMQrxaSScfkoPgQ2LUk58fNHEHPRgpgiohCugiSRHQkXjfKQk4J49URu9Kjk7YPqf--4ABpaLf-9dGSz-90hyINVPtGmgoJ-p+KUAioGnBphYJaMkngn0RVQy4J"
"OwulqKIT5q8UHiaAuWmn4oacWDDhhh9f---AANTKk6uf-gls+zljsOApFMg7bpl3HIZNrzDTTg5nFzyk---8AA53VBjiBlihlf--4ABWI6BZTKRuDALFCGKGEdQhii50cUAMzPQDTKgAqyWkw30ptl"
"CUWwJBhazIGDMQRnkqeQo6tCcLVKYT65XZFOI7lEgf8ls6OCf3R25+q0pLI-gxVGx2jSgumSHwffmRMz+j-A-3VzYYh8Agt8tclyHMUZEwy---XDiu2AaUuQMVj6E1tgKc+hgvBxlxSDemJUCxSYNl"
"-wY82vXDwY9i9TaHXbq1Q933Wv0xZa6jkovL3kdkGqkcsZYt-6pVKBSo-6uEPo5oOSFFOW+aE6jFgDjMasJBL---AAKLLdvnlNHgoDgB4ZxdVf---AAMvZsySyxUGjo4ytssAPdoDGOARz5QKjqcF9"
"FuPMFwEt1a2pMK3XU5eryUg2Sv--8ABAGuaen9ctUGSj540aI6mxgzir4GEWATq54AM2FTywxhTzFv--8AA388E-TAxwpVjBwIPwiHSKGIfOcUBg4KaGjQ0xU0zeMIvg0E6ZOIBCX-0V4L0GZPEjRG"
"MrHXWT6W7nqyVQfBDy2SxActl1rMgkUEf8GtJ+N3-uHOfdnhjh34QByENqXm1---pHV4Sg8+Y3WRe+jrYbPaVf0keQ4Bj-CJOPON1A2sWMMH--+AAZutM+CqnhPidtc0qZYyzyt1hndNRFRmZ3P4yk"
"OnPbLotTXCkbsIpfWTpppggjWbiGfC1UP9f--+AAZHeAODL1--+e+SGRp1Xr407bor7vxqAnPQs4ZFu0HXsRd6gPA3--z4aI4oh1qsLj3KaJHMFO1CzQ+YQUt0+DwQ6l4OyhXUO2N+fa2G8YY9vD8I"
"OgH--9oa8BjqekNkYA5wln1A4sNd192PPAwA+LPQT--zz+J8w---8AAWUdFH-4W75ABH+ULQEk2pb0-EgZyN4yGwGWGGBwQJW3---AAQ-wvtbVp3KB--xDPaFnUGrgjTYrpIcUze8QIyA7UfJ0q2o-"
"QVUqQZ1vz1xJHCzGk3jMin9v6FAjGfn---wADmw7x+8BjGrmJDo210QZVgwELOlwxbggQkcZWwk5NeNdkUZZn2+Q0wTL-uLSFkuMWiBX0Kxz+5-EmSLZuzXrUVNKS-oQWn+CftbUL---AAGNHWxGFZ"
"EXVesH9ZvxJBkwHct-rteRzzdxak---hz+y1wv+nZzGQWuzhQKcYYZNcha1+LWAI072h5s0EjckCaA-phZwn85fmCygk6L7St6mzaOAFXwlwEFYFSDXkC9nNEgqP9w+JsnAxMvnnJFuLJsiDlNZH+f"
"---AAUjlrnlw2--LLq+KuD5GFdvC-F9Vd3ChTyUWwnIIxGa6ppIDLzq---wACy70RWKSnGBXfqu-ihT-gRDA5KlKgR-Jv15v3PuLVuyaKAE-lLAslirxwYNYT-gH---gADIilLI129GzApJaE8I0AA"
"dVkMbpKYXIDLYqKKEEFYDU2VURLKuRhILG1zzV1DDOCCiCI1TpE2NmVOWFtjVyLtuRUSUgp6bq66xnmqtQ2FaH0gY6csFcU9xEhXZOaicILJFtgfSgc1D4BGsue9jGQEFQU872CqfNWhkpqaEGmASt"
"bBFNbLOO2sRJkxQFbO5FMEUoKyw02WSIfPFbQStEDqFGgKCK1M9xoixS2yFjuJRBauZdNRFXQVoiqMdrE2TukskIqmZUFcMy5IZ3IGCVkoEUzvqNAK5JK5QWwIrrpuikskqubZOKSCprJ4bZYTWNuh"
"NC46WGU511oSXKGapktFFBiyhuiles0UaaAVHmngfNIA5BttAqBxS0vsJQmaOqhUrp454YLIHySOmOVYR3LgMk1U8kdVQJ4jidLKMclSXSEhG6lMMTK5YhRzEouiVXbaKimmaoMFByTyvGCgCJx1QL"
"nNaSVgJ0rXIw1IOmY9tL5Qy0556JHV5pxgsN+RlhwLHhwv0x1tq89Y2zNgy0XKO0K424Vzjz58KtvxhG78rTBOKQbptxzLabcsEnKWZjW3Hjjxg2nAxPhrbbPtppxrSvLnKNEqcM759cn6ujmkKUwy"
"vz2arwrB9cj3S-YOM+OVR2hIy2z5R4j2l0tMuJTHWmMDkGfWc7dtj1hyz5hKGZTcObwThPjPVM+Lj1TLLWjY4ppw1pnM+ltenHPnw6cudsaLr2HWtpTDGckHJrhqupHjpRc1bbrWWSdA26GGGWvLnN"
"z4BwIpvyzoJ9iWVccIlwPtu78IcONNon2uotfjy36bxtuHbQt9aawGm-HfdbngNr5Y9edOlcpJPazBzTl0pDcLSngnPDKwQTatuY76NlnlMT7dstw20Hpbt1tR+Z9KQ3Dj02hsWkudeUh5RiPPavTb"
"V59LDjlLqG+PKvTtnnK-PPnJqpJKuSlUslNAplRwoauZdlrFRvuMGJroIytririaVlgKGTtnrpdaULqGNaY5zuFDCGS1kEcLZWsG46K6qY5AVVLZEYJ56qoY4a1DTc1byx2nrApr3rsnhdIsTTPuqO"
"VkapWRzplXWSUq66jjiFS2KcpRSV1QoS1j6Z502CLbRaasblPujuDSWhc1llJq7azFDBVLSKKSW57hKLCtz5B1KkjVCpoLpjndK+OULqnzPgPKZxnIeOONt4HXjwDDiucdo45S3yjtq5Uly2HOnPjv"
"PNNeG6skum-DaunR40zCmV9j6DuBR7Y3Bz00foh8B6pRefZWEc77wiMr0254YIuVcM06RPtQOa3DU6FHmGlOOPbfgUz0HDhhIo8ZplvytZSapD0HXDrgcEa3Pj2xrpnjiC7HHpLToXbI5sRV1bpAcN"
"xvTTXpnFC7c+fLk68teN7X59SnbPRNoZHHHfprbicZ5wyjHHnufGexWzLKJy5dnnnTts0F48eGNKdOg0sJ8cOXIpEGVMs3fkdBw23bnz5c+g35jxiGlKapvHnuHOoWDbh0bhrp23vQ7RhuMeGOvPok"
"YZZ6Y0wx5ylzvgojbnbGE7SMOaYYcW530jHMb49OAc46aa9MMLuapy7co7hnwwtjBH7co8eaUEeojo0ce0l5cYSbDeex7k-LTHlqXIN9QnNXpxtYs8c+Wrcq8ersd+vFN+2faTt0nz5gsVDW3aN1Gr"
"FrhsuHSw2XQxnKOlNU5T6w7X42zy6ztLLKHNuOc9MOc+GW+w9kLbEd8R5acU5nmPHTkEq8N+O-bnzrhn158a112HnoWI4tTXVL3om-DoiZ9NeG68thYtzPXlyylxPnpWPAsnxejT3KBa9j6g07njmW"
"MUtsXI0zoluS89jHp2mrRtlbHjQuUQ0h2ppvx4PVZa8335bNyJt8J8Uwq1xdXWLY-gmxavahxyrIz+as+De9Hx18QmZy9V-E0voUyeGaawep0FXc90nD0812cICFWf7HCnSMj0-syk3tP-6pJjpzzP"
"G6YVglZldMdabihvK8oo0CjIJvT9c25nuxUdfChPw6NZa-34IT4UJhV-suD-yfm98H8IuhHzT8BN7DmTRg3JGBn9GGsORQ-2JBf9Y9NzAD6eVzoc8DCaj2ghxJreKgaCWlPM-tiUEn-Ovf4uRwl3AC"
"zkZd-IjeA+xOdnbgVpewLVRr9ihzf-+w8AmgTC+NRbmy+B7xlpeUy11tp-yRK0zsNIQWa8wk3W+vqiRp3PvCm9mpG0ccnHFQItkz---iuKhCJTxpxk33QBF+BEYBY3fxf4D-r9gWMe+Ohyo3OhuNj4"
"-3ZEJzEtSfm6NHcficCsGl7Xz-1di-F5TksB-7UNG5hZQlNeUwcn724Bw47K-h9gPsNNQhju-G5vOYSJD+lbVTd1MRmKpx2ixPAIl32f-LCsML0GG8knA+Z0Oq9LiAHJ7btvRIPEWGzDJp4yaK6b51"
"NhS8Fno393wGks2HRlqD1APHvc6glOvnOT3lIzU+ZdEfoemF-2mqTt7qPhv53519qJPyebO4OHo5Sf0B85+0S8bfUfeQCQdIyKT8tkchx2Gu75euB0X5wlj04wpSYTSp8EYj-hvzCvtcxTm1Bgibet"
"AkF8awI4QF3knvYFFPJTHs8ActVYdM6gAU1kwxyoZ3rD6y1-X6iY1oqaK-D7XX6Z01aKSA5dfWfgN9+VuerD1bzYBTCqOK4Thi5XwOqVTgrg6LYt49Tx5TwMEhr-7d9uVbeVbizB0ht8KF-xtE2VSd"
"BDUsIJgdZktL9Nw6nPIBecxHO4b4NbrOnlcqmmzGMtYcX-+wOYAfXPI2IkSfGz-AbQErtc9j1HG6zg+WrKsDTeo-tuTvNHun2PyFGu1kwqJ16SSoY7uzVXm9V-iRf9Kj6t2LEl6hIUl0O1-+Lyxk4D"
"4xyUnzbw7yRGGtpSldW1b0js7QjTXyFIn5qi8-o8X7aWh9F4pSuyWGywDQIRUy74OohejxUZYFmwPJBPK7CGy19AIhcXHeD-Go883+ESS2pktQQhoq+VSnwoxZ4uxCgI-2UVgAvdgfqvysXZT-lxH+"
"H-MVcOWjFd1y4gZJYVGRnxkW7MtDpH8WH2JT8ywWVpaJbnxRf-jzAuV1oqMb9Y2yTmfIDbaA4KB-3ESRR8N4GONdJ-BtcwTl-tSZDPfyShBvGIoskEzXxqjDHCs26sG8aJmleo5qHxGE5+fnQvuknQ"
"x3jbyo0OwxLw9goT862spD9PVfvQKyh6CtTMF5ORLQ0Ykltk8W2Lut+FnqaFtVdXyddD954XEmmlWYtmuiQpLk9m4xghKNFb8R8tXPy90H9tILMNk+kjnyvzOAnhfQTGOjCPRNbRfLX0Ya2UYKicG+"
"gXNjumC6rwHRYPpeIRjPl-72S8za8LH2MbB2+qPVWSk81H-kbfkrg8I-2fz4zQPiMPmb+CA47NUSQpBr40siqprMY5FDf8+QYY2KdpBjzJNzdiJ8WWSXf-wZYrOz105aUzgddj5IZO0RbztZ-+BwK5"
"Iv7MZKaf7ZUdqhO4PetqrDC1VRNIZfgtkkZW8hgsN+IoFeCt5XHCfSZjiQ3U84Pzt7LyhCGLbvZS2G4BYj4XOgWGPLwUKrQyo2LwLfmQizq80q-gay1zFPuUIjAN8ffnFRuAjsUQ8IKhG6+mYiAeWc"
"DWfZ-gpQq43zPoqaMsEvRcw4C-zdtHF-QXgamDeUh4V1MX3+h4fAa9JLZGehM7lIpv-8OUNc+N+73HFSC47QY-igfmPC14xz1ha6eczdcJ+XUukStaY00DuKhF+BUoo5FnpeqdPgk38St4tBFmskU4"
"Ts8fKcmuqYNOJuoqEM+vDvqhPfrP9tOwl270+F6Lwq+QJn-W0jhPTl21tgOVl1O4HCxJD4y-45ZQz+c8D-zihCmbbzFJI4fBYIV-6qpXEePkZUj9LwfIoPC89oM-hMuOpzzG6fSGQ5dI0Cy6CBqMZd"
"tYHUunQRTMS0FB6NF6PL57d8pk3Z3GilfrLuOBRxuaeHR0iFEZk8hQMp2Ipj-Kdk+jfq8bldFPHMjYrMcwZ-iWYfi7hLmQN9kLlR39BmK0Oy8gyD4ualDPBYJqcPhyrXE1muz-wsUG1KYDTUmbiuZF"
"CgdFxPhN-+bo9F-DlR0J-DnmhD6vPMuB0Wf1XhCxpegdvhHDN4TZZ4L1iKWnNm4p-gyutxPFQFTq5G4quJ74tSdHN9WQnp5LSznXhRVD6hsaK-n6ESoSFzvKQBdDnM6oHW3tX5LI7YHlUaDDZBZ6Ga"
"1xw7v0gukg4WRG+fJdXnveyzzM+Qz8lDU2lwrNsbSwMUwWwBmWrfjZnJtY+Cif+Nzf3kRioWt+Eve85M2oOtCXBAsEBMGmHOiBUL+sXBzECOtc+24O4yo6H9UHI-lOW8r2BQ9U6-jbB1I5nhIrlcVF"
"YdCD9ZUYfn5rBQ1Hg1ji8nws8WxRxq+M5BRMLN1oEETHWFGWjcYCwJ1ytqZfMZu4+e-Dqay2sb1-7ggzYTeAisSDXOgUI+KoJ8wtm5xHZui1VfSKzKrs-dWc+br65dyvgzMon-oxRzllzvb+9EewG4"
"9e2iZedtBk-vcgYJ4Ecx-hKYGYVLPQs522jfOfj6qPkE2dw1EtjRiRhgsgvgn870dDViyfdm8vhsB6XbMVCamd8iMKgv9I6keEonDCinZU32b82d+afcfywE2dgNdb6mLozcqCx-NaLykIMiY3uSN6"
"AmaIDU-Pwl0PMULjapfBYZlX-80NM8ZUGGMnvLOQk-AlCHxPDRze+lJTPlJe+ovKACNAfnbWdussStm71gR5cJpojooAQoz3IY+cnvgZTub5tRTHz+F189+DH7Irbo2kp-J1io1HS1xBAbx-wxBHX9"
"6D0kHAo5JZx7zGwv2NfxeFsubjKyZEMPD3bwDkqC+GO0GWsydpuNn-00HXI8dP+YhcJ-6N7zEvR6va44RDwNh8v5oIVBA+ua4SkJQrmWshHPv7z8DWWCwNrsE-xRpd3XP1Wd+6I4S4-JrJh1C0HgaT"
"hPF3HqVBtzA7oHtIUc7ZEyT+FlvyLTEp0PV4BnwCSAzNvOby0ierjqx7UJyeYaBgNTA4S01+MCTZRJ7rU8xVGp37ykxXA--6BVyxDaz3prIh-thzMcvqBvlMn0snZQHYGy+s2eR4uF6joGiwJrZL8X"
"uuqLyN+63Ymw-QbsRWnrAs4Bps8S-ItdJzvW-5GuAPMgBdC-iOJgk9V-ytxBEszk3UIO-E4NCYm4KMFEKvi8iQhf92XShgjPyc4Q4TxOO+iM9JGTHBan9zWA-L+KQ5zv513478Cr4gCCQrMVZZkKxj"
"vg4LqLVlwALXZiixLzd6o4jZznJYjUxmI6DjIPFzxKU5ETxfRRH3ua9CgEUSOhASDrP4lis+y59AVm9TGja8OLnqD5TiEed6P-I5DL4LlrEeEm+59FgsZ8PMGueX1OQG8A-h0o8UREyphAGoeY+axD"
"uQpix+WFbze9Z5sV3toWXTv-7iWx+hDOptPMPRGcxz-KF8s9ov5n6BJjm-poyyLyNCshoCHsc1-mwv8ub4k7eNsUHS4hfpuZ-HxYsh8LgnqvzuvXDFHGWbxvslusXeXb5lM5xlTN+BYduehywzSisH"
"RoJjGYd7XigZoNGDMkSG77lLODiMxZ70nhMHzzvmm-ov-xa1GzoafPJ8T--AJ9FBGcI4aJzbVZ1E8KqeO1xnewtx-Qg4rG+B-KNou6IfSFudefkUdHBem6lUcmHfSgMNovxNcEGLuxaaAGhNimYAcT"
"TlL5BpK0xG9Kg8ToARpGzEVIocGBYyNWCIu6FIbADMHpT33iBgXtWXdMeuoJTyv6SglqyKzEAcsf3vVQwn+ccIA856p84CheGqrPALCEk3yg8sH0jRaeVvj5e09wT9U2CDhkVhjpPY2c8fJKpeYEfi"
"63kDEbnZBBxfgyiB+XmxZfAfXp0M6DxMYIpcVa6KEulUCTO2sNHzI2Shs9BP2pqXsP8SDbaJK0whM3ACIcSZff-6UKQjJXrvyeyLTEPBAX1Z-joaY8EVt+amYi0+p2kIK0LdRSDY+1pghDcM2gJ41o"
"Qlow7VF-Q9cTDeSk2jW+hMCQlkujdbEhgbEsmJc-Wx5QnQORPvOiNQ0yk2GHyyu8QJg3NzRb7OkAS1gGGSR35w0+oS57mXVrhGErTufaYDozWQG7GiwlQ97bTKk--k9nHU-ujSoSYuHWkCw6SLostD"
"sDFncTmwWYJsLIW9CNrkp+0nhNJoPVvL-BtclVuwxCad6TiPxfha4EniqAJ--05tEu58VgDxzJB2YgsxARYfcrSxIGdRws9-mbOcoWoPKcAXFAdijVJ5cDYf+6FLdob+Vrpz6f-gEdSMOys0Cgtm0X"
"ECnuyM4f8cJw0p--lsBjH4LgB-9rINCttFaxvTL6AMQxjL+92sFKvQcBDdyP8j4gJmzkug6zMCKns5w1-iRmLFy8-HfxYR1Es2tTYJ--08PfRhdynnPC7aH5RaBMYMHRdJqWBaKroq2guauU1WxHpo"
"TB4qq0pup+bAbRp6bd1UwmP2YT1jgn-BrK4gmRwVINgExA7aRDt808cwaWJcJhrS6aJjHuGhnDLNHjewRq9uvSWMOZh82slIp-HYT8ir0h7r-3PA-YD7QQCXUEfZuq54URQKjGlXqjlmGPGiGSJAgu"
"ctX1SsnQd2pWb36kIiQfhy9Ts-T67Jxtx540bMVH-9GOgUYvRf99gMtgbUQTium2MMvcdCutUizgPLwVqNL7aEqApdS6OBQeAEcW2EhV2ypudWaHWqaHeUcEuFB+rhqABfFrw9-+YIcVfgBtox-+BL"
"DfgMKR76Yxunmh2NTeF0aurxXy7ye3QoMAgFozEE4kag4LKmbNlNi4o8hXRyjn-IDCPbSVaQJ7JG2C-p0xO745B--+OTPPOZIDP0fxEg7kiTaYwcKc7D6mcb+YqKWJYpRmMkP5uVQZXJ21BdkXwTaA"
"QVYIjOp-PknzfMmb-8PGbQcxBnMq4MbDkFS6rVwcCj-iGhLTZBM0TDC2lyV6iGkMoSBwX6enKTEUehFSMkqLbKU6KVj1x4HRDZhk4iXIsULix3EHpBfGLoPBcJOMymLFcJDJQDCeBdfMwzLJDi1QJg"
"GphLWHePOkiVgV21my7yMXlpjiJimy1RijihAYxWERpUbcKdfiPhyEW5eeY1slveDMWKXZ2wFMHIMhXSmBVPMM04J6FbB48s+9reo2MhHazOy-SSgpjMlMlACfscorJfiBYRUt5i--rWdQSoVKqeXR"
"2Ty0RVv8Yxs+coKtvmsMc-vMqUANDVZx-G983eBAdl-8VrIL7uz3Q-EhV26i5BpRqH3-a-MrvBMdKupQZmRSx0mv6yUDir+fDcLCYtnA3on3UoC3cGN+Ac--RgfVWnQTmSsDFejj11SOxfEEbkL9bm"
"mj5mBS+A624NTuyPB+Q+FGf8-ye0upQyV4iogO-NGi8xdmpaugeLEys1xfCxlrRXQf2mnXU+WNN4bXHqDnrkIrAjqqCcf-3jsk7HDxo-NYAi7UhZnRCsYOSD8O2ZUR+ASDE8ocwXsOoHl5UKEi8nV0"
"R9eVzBU5LJ0dI4eDbfTeehEdqIOcL+2cZspLeKVYulQBgknhEqZRpzd8RR3zZ3yvsIer8LQSwPsdOElyrAtA8jVD8UoU7eajan7nGzsVg5ME7v7ZsaxxRmwyslBoDfbvbXFIqDOEXSp2g-biz2TWwK"
"3EiMImcQu1iklIB2651T4r7sZkP4Pzv-euYG4BmgJ8r1H1r-LJhcRVBc1pUDrlcDNJb19-l9TymMYGLyUxjHY6XGf9qo1hkWpx0PDKc9mPAkeZ8IZS4dqaVjjB2Sygz+3yG7DyPyLS6MUFCDMiSqMZ"
"+Ama3pu5QM6u0f4RIdDZem4IvXICtsN6eUufOBnkyhQzuCmIgu5iw-usM3F3Kr8pGBkVLulyD7PFKmz32gXfi8LgJCDT9fae8SMq4Nlp+m-6dYe800iob5ETnSwiCjEmKVPsUki0qo7bD4qWjbwT93"
"VxwMbKWCfxqFcKEcFpYIy4HAF8Zh9fuFEnSv3SyhSLov-v3p2fHkeQ6JimiJmfkpCV1Ex5ojWajzt9GT94xJGwh0LbcX8N+BesJI-g-lNxUpMeiaf8AazTtK00LyUHLR2a2RoLh57-2IMzD+9EmJFh"
"0HwILzdFzfdEWm8DnjtUM0FEc2U+wnAmbjdP-jEXyY8tC3ZStClvrN+04EDbudQ6rg4B63ynDcIpGVNYTns8Jr35CSi5qsRLeGnomt+Amhx7eZIP7KarAS0NTCZ0LLlaX5sR-P24jbbPDcmO31d9TP"
"MDiu5qsCaG0DTpdmP72XnoA91MqD0x6Guq17JIJLQJiID3rT71nBHPczsFsPmZwK6JAQ4hXRLhGJ+RWY0nXYCImSsdKH8yeIGQkfXj4hWwInT8KZK8FyRzaHHEcrzJKn8D-9g9tv-8nHSPBJdV4M1t"
"lCN3fh5b5Q5CFBJhJO4hJvZhd--U6k7eZyNvH9tCAezqCk5rqvUjcrUeXLY3im17p6cAaXZBv-LLg-5097UR+uvR2BG4-BmYk8TtyR7iZusv4GY7O2f0UjFCfg6QZFvRaBNAwgeP8d5O8t0csnHmYM"
"9J5v5v6DT-gYzy6Hoop02FiVRazjktYV9g8IjaqUcUAOPzHzgRstQKs+H1PIRmcaNptmaLv01LUL6psGf-pW-Q5c+iEhM-JHkUN9eVyXexffHDed3p8VbCvGxB18T2UHDHK8eCJgsLUuPBoTxP+Bwo"
"GrbF45lzq5oO4MoE0ec+-UnyU5sTbDuNgZO4sgFAYaB+q+ZFzwNMZGw3C4KurmxDGQsJD6ahruMgmcHjuCoqOpkitFKjn01cQ6vQcFS+FkHe2lsDlEqjcRRSbpoC09amZiDq05+JOPEsy1W2fgKsOC"
"NpMLccxws1MnHAS943gqDKK3zi8w+quoNlcwWSesFaYzhFGlvVWSitxODe9opSahr6vxQKt-sb5wP9pn0CJb5SjJCy+QwAwXHILK9vESxa8b-xBteFhxD66J-+9qyIqsPGu1lyLPjtE2qsvERP3rGK"
"TF2+B1jW8PBYHC3ccsxBFERm4mXXqSusZkMKySBRYLK4abFMX1R3ZhMiPDU8d+7XdUHj2AwFQwcfC1D9QwlbweA8DfS0NbhBVJEyQ5VgqPQNpGWBcL2Fd--QjxmAqi+TGyjhA6LpPoyUfRG4JN3qTD"
"+JZ0lEjJICa+7wU464fJNwn7ojUDWUFND1ZNGDZ9xoFy+PmJnWw0WLDCT3txjN+-BioqxAF2dRLJIMivnYRWfYVE63yjbNn5sN56GnF5njOOQD86vjhP9Q2xxjissHDuQMRGG+ObMG2RYKEL-UM7EP"
"aUTRwnBNPyUQULI7yu83gUtiOiZSmL3GJ+9i9UAlTYKXodMjPhkSpEdxUcBPVspi05Q7jxN9UMB2TITWDhLVyddy20h0almq1wvujX--NYu24gNHS2H3rcgrM+N8YKWnmpM9HQUkGzCNwqdeEFzEpm"
"XsOlGVBYWl2WKyUC1eBHmZSfnYAMbw5HIUPOgPa+aQRPTTqyBrAUg8sFGp66jEZEuQgqCwMy9-iUFX--OkkEc2djMFkeIu2gSbW15CI2xtYeprveVRz-89HnyC8AtIWaqCgZH5TKGDECSdsXUEFZ4b"
"yDAjzcOEe+E-S+BQPaxLg8i+qoYuyXQwOrkpwA+jmJgoN8ugoLrEvFaZ1hsdsboJLsmZM8SisPgst+Bb8AvXrzvMGJoxB8W6PMKzAebgSklfY1QBTXTzvYZQqix7zd4CRkWLCYHQkJGsSOpPOXGzi5"
"WQnSERBAx+6e--v4xH3hAHNtNJMNc0IzhGAEwjJ3QUh1s+-a8b+BRG3VhgHagmaAxTcyQL6IvGhf-egebcfh55XGTehRIkoMEaWJ3J4Mqjx8cFWxqVCNIwR7BNfiExUM-lI2hy9+YDTmjmFn-5+RYC"
"WUaUWxsdIkS12IKh51jDEC6DUQTvwVHFWcsVGwOQYLA2ViBMo+ZVqJFgooy-YzTKvzDFlTalSa56L2TaOogIRTgZLCPp+8vG5cw5Hx4jH14IpQUWegPwcf3jubwt9qsBEOGPSPOGVBshQMTjkWHm8f"
"gfv0WWAgIhe6A7fI79A5BweAJCejt4QTjfUCq-DYDgDi2c4oeRCh2shmikRcbmhptZHwj-rJxkCQ8XN2lbgy2KwazMBhapm2A8CJEFIbR25aEhtbm4jliXJl52vgM+8yr757ADr9XwEAeIMy00A2qh"
"MBUsTNbK8N-7+Z5aw1JdAR1+YlSBQGRt65Z3FKgXFxsBCCOkevcHjZaAbycO+r0EBkHwjvnFDJRTlC3KNoQH7VQKcu0B6iBDUi+HpMJyFHGQiaxyejnC0kkaLLS3Nh3SLQNjgOQtU3FZSTr2Diijg0"
"3odVHfZwOMByatO5-BvUpCaKDnkTBBgFWGUcfDADmwkQzT61VhQDqxt3bwbjYYmEYQ8idjhV1HMBMPLwiUtJ2v+yNpTI-ycYi5DpTFowfJFUvnAhzWW0iyg7MvCbk9rgDF8iuhmdgY7gIC6MgfDy06"
"89cE3veqIWSFRaI2gBkn2dkaqC+pZ8OSJB2AVUthYWLklEeJKeEm28KEWZtHQV4CPM0pUw2AYJPqAqUtW8Rs6i6AYmYaCUOjhW4vcLJwJXYBi4hpojvEkr1dZzB5Xg2jkNCcQQGsoGi3mcNMD2kuSn"
"9WcU2zAldigQwq4oXizp5pJ4OZi8GCIiNIWGlXa-5uBsC8Hv2xbQrgkueo41Q-SAvHVcSkxcykNUUKMRIpwOAOxKiPlmNxbTpBRm8SUTdnEM0gyApoEdIWpkKTCDl0HdF6z2aWOXQE6RW+H-8+Klka"
"MXQkmnAFLDpv--JiSNNeGsfY20Ko7zFCcECkyENtLruV1SBnQcRLnDg6t2ZCG+M7NtAjm5y6-+xKpnoJqMcMTZ1uIH+NfIZkCeWFGQE8KA4+iRgICFfWh2vlZBPMl8HGCDBRbiavPv00EFpdgulCn-"
"+Wqh0HzaJgyIe2KAUADyB2Kev6C4DLCjDLUMMBCT2Ib56RC50jItE88gdrIlSw+i29qCRTxiAcYVjK-N2+Emub09nCnVjUw96ruXQ46CO5sAmi2BJBeTrRBfjnpstg3TEUELxA8stSjghojWCuqBwQ"
"1DBc9P4dW-4NysLw6byHiYCSbDb5iiDDGNJ5wXONgUjjO5gooCFmrbAUgG5oh3g+3Nwn+bOQMqYi--W+hjOf44Qex16SXvZ7G3EwG+foODA3J0gOgFSOlRmpqTEflp4RiqFhV19gWmI1Av5cvAX9IM"
"K4aRAGkGszchBFwbVeTrqs6V+ygHQMtgmq2KSOG-aWT3iQSkTJt8z5M864IIuUoSHFZ4pPJD2BYG5oNRNIloGSShMrOQvXhSFYzIqydLHCkKKtiBNfifp1MYFGuLKfcj61CO-n6hwnkByYvDyESIBj"
"MpDhYQgsPkndKclYAbHWEAie6sOePDYg1xg1JSXKeKydWBgBhOlNoDl51IgkSrtuOmMPIRMZhQ1U2dwFAZH54w3UZCcCEa+QLldgx-zEFnHYYp-61R4VZoZYOHy1qYCxRuHgaRh87NERYIgGGGtGpk"
"VpFW-Lj3x9pZ3kFNvDEAEPEAa0oyOPgiY-MFEsVVgjgIFoYhSERWbmvw35M42cRs82yzB+LwB+5WqlAMsNH5fNmJAx3s2pmhRxk0gLm+MHgGgbNvwe1--8QwWEaCMLhJRo2gBrcszxKB5RejPUX2b3"
"HMOL41h12V6Qgzj09PGHkiVKvHOK8WPRwM-WZMKtzI5ZJsoEi1WxT58QLVP8fLMpJlvBkNFUYZFfQf+eJRMbSV1shxzpdHGKlcTxw5WFhOADKZgqdeblCsQU6eQkjKZbEF92zg2F3mHIjBWJzxJjR7"
"BeSnoESRqGDlfXNvP2UDDyrISCGW7cGZOmvNAk18cDyOBDwscOgQARXixi7pmQQbHT5OOLC7MRXXqtoSrSSabV-iK5NMqTBddEAql7NUQ5Ph6taXqyXLpsBiAhQQ2BviY0c0F5OyB900jmm5ovAM2Q"
"9Wr-kWhl4TcU6fEqIGJxg6MiIzu-vVu4Hq8WAKHjLhCmUU8cDrnwkQqCnY9H-NJFTZ8HCjg4rEzmBDoxsMO05ZxgwS8leDv0pMqsQ2bR8ZUjIERiK-1goR9CHy0M2kweGftRYITz81XDWFhSpy3-+9"
"WhsNUJZs62AxR3NGMtHN36qGOdn68ZPCiGWi3v9EGozqjLCLVdKDIOASPx5B+3Tsxkb--iWuIODQxrJZ2W0csTkSFGhPggJoEUbtJ4+kgw5N+bFh2o+Iry+P5hpLDpw22gmY9Gg3yxTJiBL7MGiNRU"
"2RwPUwAu5KuDjwFkwTKFXYBvtImJbnVo4MyhY1UeVKhUnag1N8mA0B11rPsXOAAW8f-R+qMQYKBgzhciciMKRPFgEeNaohDFsqDFUo8xqzkycWlUihsoKP+tzQzCkUR2IeSBgxyxmJRAzcQDDBQv5z"
"xTSMdxhPMMkRdaMpVkUDfgre6jAyERZQVwXhSyN1j0r443RwoVFG9OKiYAStqrs+RXKNy0plXszxIDWumxKcqv-7JetKPPkmQpACL5UgGoau5fgF63hRpW2iQYAVHxgdQqeoeJkwA0+1g3SZqJjkBj"
"wY2B4BwXCNxeseB9CMOo8NqTyQZJC3sKShZIDCFnA3RpnF--l4xlSiHgl4aC64B9aajsMCnBt7h1AXggp6gG2EP9ql5ZaxaHnaC2VFwCrPwFLyWIPihqtCpD4ru21ECDlJvThuNAW5RqDSVww9cq4p"
"tB4OeKWE09keFUEm53jEZqG4rmzQT+rVS1UUngOkKyDwCOjZRYwBT8-KWDB-UZzLDP+xGASckLJLsLTytGpcAuP-9zh2RZv8pkYUrICLBUgOBooalhyS1A0CL2crHiZ--tU+kfEHJ7MYWIey4yJfZE"
"y5vrE4WE6sEmDUoKRQbEHFNY0vMKXsnxCZYy0qBk6cTDUXOOAvkwRnM6BVdnBHBBGvXxjjHQdsiTLdrCMhkNOMXMmGkXQmDaN2niGaOmJW+PZFlZoGOCNpH7XkzStC3WHJW3QHWRV3DQLYLFG5kxa2"
"Ugolq2CGwohWXK1s49lHbTAKxozam5A7gTw4sFC0GBQM6s2zLlCamtFQG26kAOjFFsLWoKAyL2hchBQ7C0x6524iWITEAqHVzEARWKQRgZAxZ7+jL9zFTYomkzFKyUhTIaSoPHfzrJ+Ej10sbPC2tr"
"JjXzcP9EoPibEASvWJrfIcKuz6iXleA3ZOUZ4AwOJCgB9kQ-hwTm+XAWNDz0BQWZSHRw2SdO1wv+5z8g7apxCR+MQexGwUWLdXUVCBjCe7fNURIAx8KT0ZFdB5p4rpxmEgAIc63INx6Aunm1y-5mdN"
"gNKgILf+3qgJRVwqSCux5oMhzLLVkIxHgptIuh3FOGIPxMW-Ux2wRiC0iOYNhucWcAPD45OJ9u84f-cACrVK3kAGa6EeiVMlhtdRKJemBDjRMetyDdQKDEbAZpAom5mIvi3af9bbuIuaGp5bx6zhcE"
"5ToqE4rRLCeZmkPZppE7Svix62expV2BJvSTLkivWZnSi7VkKxzUUqt4yrQGxAuSE4NYve+FPG-Kya5klCrDsWNRO5hQygeyinkZF2yNnwaKYEE440FLAecIHzWRPaZDL1yQvh10C2yGaXVTHqZz5h"
"VMJVGjxTJ9XtykxyBVJQVv-39nwCOD-w3N7P4YE1YvVWw6AkLt1kOPWMpdD47ouLAj4b+jYu1ocPwiRb235oE7VDS7QwfSujcK6BHblpOozo-jfsipbSNYsChWUBiOxHsGF8D0WtRKeOVpNX-J0qik"
"boUMzvYer-+tca-x5WPqCtrc1ghoC-uWul-LxCgc-OwrqWTg+Linc6mO3gL7vzbE2++X04NeppiK3nhoeUlYkFodsTWLPp368ZPNq-k8iBvTpB8jAxrWHyl-+fx8Kuqb04XF--2aVNnGhx6WQWmRUv"
"ePKVPQoL-9STo+nBiyomZ1b49yLcK93fuCcLO28QiQP-8OjiE+WjdN+igK7g-5OXSxQgdJnBlYIrtmxi6TSpPVTGnuddCfKLghLR5-FNjSJF9OREcMQ7W3--9SPm809-yoH-U-ZIhNXJ5eNApM8bJ5"
"JDSub51Op53+xZsamgHbzca7GFxa0SDfmUqBn91rkwHQ42rJ+9QPvZPgbn-19bVcz7BIloOmHRtEc3VQ+gKPx5Zvr5r32F0XPVIyanNOLS6uqlfzvokXaufkJYIeiv5ohKhyqEv-SuUIGdsJS+6LWo"
"g-xGDuQ36RYeOmV5CO2NcR8nmFa875DVcIDhpsvBSbWBRv6+HTQLvP-682jAB5i1YVP1MDopTB+BkI5PExoUqBqw7moICQCOGiRqEfQQ9BwJ8orFiYkhJwy8vih4YvL48HWBBZiGMk6w+WHSZGLIGQ"
"o1dE2t1u5otKASQWsq1hRbFSecAE0GMGz1EgaqIhgBFx7gi6qcIgFnVdWkhAPa3r14PPxE6-LvyQWQmkH3cUCEo5gspPQ8Atak2DEb30oeHaVhO19KUXFR6DkcylaLRppFVgmRs4DDI34L2JGDgU1G"
"ps8EQdHy5tQ4MFlckeMz7qNbn5DooP-7N5tBhOzTmsgHUCYI3kdAuhx1Qv-2Mc3yx8DTNc3ZKlRi4Vg+PnNgTD9L3Ws--6NPQNTaw6k-UDq-fhv3EzSJa0VI+LbqFVf-9eAJiy6YfHqbosON5E32RN"
"EGUY8S4GbQzm---0VAcmL-87hsgV8YbeCueBekPBepJkRwix2NLOowOTgtVuDmc4hnVn2C-wc-V20OHPpm9mH-De8+UAx5HJ-+Lq8jfqRMydvzvHJ4OdQKwI9M9kVSjXE2oBevA6m6-16xdfK+Wtfn"
"PoCG9VBuTjassDZIlD16liZDZ6CXCdybvqYECFf2PagW8eVFS+MhHlYe1x5PDwvl0mYkK8P8F6YBTzF6OhAnb2-2O5Z7iUqJxdDtj-F5vJstv9Dn97n--Lf-WuZePC-GdzDIu9Kxacz2qEM43qL06q"
"tRPpTFiPJNY8Gnx5lMK98KMJgurZ2TGzE92tsK5FL589FKeVf+xo6Mb8-OyuB03xeAJwolUnvoNxIUjPxekQvC8CqdXhhFNEwV9zQr5KBqf6OhyeUMD9DL4K7BgTntNH-Wwh8-Ss3soDXDu1dpHkx5"
"UqAX059tF9JKSp31aPnNw1sMYqtVMwY9Xos+Cb1YOAvNg-pTCsiMhA1IF7DqfEpScexhu8rE6eBCN8KT8FK79bbqm1lPmgVqWNpM1Psr8YHFUwIqfnoIGKRm4UAnSolckror362PtEbVWDnjUSFdwr"
"rcuicYcNqHwBerd8q3CBiK4jIyIjiWFOqZmD0ebMejh-9XQjTzSVEIoqb--sWw9WpJCjIZfvCoUZGPpYfGAdwzbA0pYbGJlhkdX+VZkmY3GTR0YeKhZB2vmGJljGgQA-j5bJwTtEuzv-a+snhyBhUI"
"jFYuNQsYwBsG6N+hbOIula2hJOhgP-lomjtWRFOeg6I+8DAUKcurBS5V4dbYMDVHZOthkRJLWOIgFAjU8wLZI6aWiCoE2t-9w+PG5IrYYE3hYKzhUMQWgAufbzz2PwTM4KkpyZAwKHsUpIAYE1Nzsa"
"wmJHB8nQiIf7OtDH37VYIwbk89PMqGS-9aMEc0CWQXCxdEiqIsgrHhW5BHNmpMcTglS1Cg4+rgI2HXqHAM9iCIGGClCIkEnYmThpR2IWjPHKIZ8DJvk74qRKBxLmBj1GUIKyAegGm5GOETVaKaQiaF"
"Q+sGgO9jKUSbwpFa6OgYEyieZb4WyNtpt1gnrqnaytCAPMSbkCBLzqwK3FHh5-bvlJR+wFf9OPn3LR5DqeHHD5kgMiV8gyZwbsKFlC6CbZOlkVokRL-723kEsKZkkS0eeqgR6XLlJZCXnAwO-VHkaA"
"kr5a+vDXgc52PXn9EGAL1fHmYgP2l1+Xds-+717xtXNCN4tlDBxv82fa6+EEiWW12XGBsrklI3xreKltqUUKMIqPBtd1cCthwsrIRg0AYGm-rnx56bh6YON91EXCiON+vyKRt4-FPPpp+13cYr---A"
"APXus6vaar7tTpFK3dRhm-dwK2H-DwPbFSigZ7wApaCVJz-qw-XP0cikXQdqqYJ2FbX-2DFEubeX92PRvw5cbrkeazM-kUS77bVXQ7oJerD-DEwUvtMqiuaVEVMbvxJGZL+If--4vN5QseXMlYrhnW"
"ZEiKDyMZEWRS8exh0wNJaMGL0cXPwa4OGjpo5Qmru+uzRZlQS88bN-93DwlZdkAm7hl5oJLux7cYT2kYPgd+EQh4HLoVQ0La5OvEwZjuZ8qjDA9vLaD5YYCjYORdf1FXY4rI81RZzM-LESjSJwCvLt"
"QViYthKTfOw2PECnuEdTsW+jWAxO+vtjB1eO5RI-noY8VPF7WeA+BHKTzsz3+c2pg6lpVjXd3aIp09MoVoTvyibNcL9BmOwupdLmWUcGyHIjyqKfNmwMTZs5UrD3bf0QudgLZOdMvYliMt-+XVymrL"
"ux8mWmViIh5N2LjQc0i1h+bzrktLOUPJWx8KNE+-XPj6r82dju+W8Tgq+6BD+Xq-+zN5RODw3O1qzhqK+vy2L9QC+UrpY4CWptZL41cq-HGwXs2lHP8txWVzRBr0mpqUA6XULKq08l3rTVAEha-yOK"
"l0tQbjM1EnI5h9U2FRMlfjwI0q3Uo1gsHq0kf-7mHfnSN63NuCO-6MT+eciTC10cWo6be4C-zWuS7r8CAXsM1Q4a0DFX-pesYVy+OpfinwbMHY8UjRDBYcDAhzuCP8UsO23DLyy1KS+bsVGnKMu9ee"
"pbvQV-x+-eGPVFS5thDakr643LmBY7dpn0REg7nMXq4QXLr4nDxVH3YtbNxMF3wypKaFHMl7Wb-8GDcjyZ82F0xQaNgJjY6KcaKVMuX20-fwtfc-yRvu03X817dnQcb6T4MDk79YcsqZ4L7FST8nIf"
"oyZV0WLFCGjfzVwbUp4+VuwAShcG4RfuqYLri2ToQrt+LsxgMBO3-j9qRRt-eDB-prV6j8n8Ld-5v0nK5Au5Wv9AwPq5jCkaTsx6cf6Gnl090MPu9rT6s3f9A2vExcTHQfkHYcHOuVYnhzzuC7YRx5"
"zh8O2I950B7bYxJWRi4ngM6plTTHm4WaInFck-FBs5xWC9lN-BlaA1zpKWuVmxsuQPDh5JrRgU2n5dLNX+NVyvdKL-9XDxKOTzZf+1DFLs2wYpgkp9Nw166y7W8bNOmmq8eaHsvceRJMZL8epmyf--"
"6wzKeQgPg4B5IpFuKfvqExk3w-f+F5mg3hBHEzkWXMtfIHPX8FAP-RtnXhloMmIm1rydBrtSeWgsN-LwOLOTo8PT--RCWaVgaET9etXLt6QBeAReNg-cmaJ6vjDAeLV5+WtB8qLLtcFDl0KYQuOUtK"
"nysOGlyR0pt9NKRFzdqxYz6dfKtKUIIzh48BOvOtB5uYRkIQfBX8uyzhKYSvug1K8OMt+av8GfUOdO9ErCnsWtXm8XVk0oTbwcjn--Hv6UnVgxA1ZpOHgSH9jnp8qjIUYlsi-00Zu1ipp4+iHy53Bn"
"PovWWw+busIRzLnDbAsY81ROurcqutEQRnvr3zoAGUrCXIAl2t+cbGg2d+tmLaJtq95z9klm1LwbhiOHuj0kP1--eGeCm8Lm---s-1KsNZqQ58tBhTX4VU6RfqvwZs7L99W4KXj5f2PBd83IJr2MU3"
"myiBgh77mFu1Mma7fLvO07ORt2Z95rYpOMvXqEyzS-QpMtTbM3sfzZpx3KgS+XwvBvU4j1A-6JmJZYxFKHb3V-rpZ0GvhnCjgU+D4M6-eEksb7g3-w+jiT6pvC-pS0MK3knZZ1-9jFXcUNdXq7nMw6"
"MkofbzyeOBw60HGLRyTvy8dYt261SHj5D-1ZR9GH+UaJLfUEkQ-5R2RsdoSwVqBohQ5FTHo8figx0rtXEVWPAioqcmvOUFr88mBL-BxuqAhk1r---8XJUDce0HC8CuJVqXm+QR0CcVydxYUPMgK6LU"
"3fgnOS6t7k8LpiOpMy+TWtaaz9M3jl0sOKziRppPMaQh4+Djcg6JRx1cQ2wn0YvSQdqAeMGfv4-T6B+M1aR+Ti6FnumLt8K90WyJnQo2w3oI0bZt+7pPyDKcfs---k4v-19liXhr3PHw8aUFGho6n-"
"u0gW6iuxv9eRaxtHePjx81RW3MdrNzuJHoj-j0cTH0ZynSfa4VdY-k4cdu03JMbreV4cBLetWDuTIyBbGzVnEBr5mnxPDuU8Q34AVXNQPSAVAesy99WAh-FveO63o7Hlzk3jYMekV9n8rlrV3J03WP"
"1Y80kiiHH8q1G+byQ9u5yf51H6t7Fe01DyYezZz7nrn22rHLD8uLN04Qt0j5SFYp7Hh3EOI25I6-g9oGOnxoVE6NzGR-x0xehPyijl-bGmbeB9ZU3h7ua5MjK57HEinOS5+zejoq0c-bI3f-l0+5Zx"
"dnzw9+-G9ez1f36WvWdVFGpezkQLntebMJH-7t+G3FgRzsM6pXfler0dZKme5ygSuZtztYhvNguS5G3Yha38G0-YC7kVKRcNFyrJvGhtkdPIh6TYvJ94fT6ciJ--6PRv4yHIp8H-GiifmwMNVDq8bg"
"2G6Cs4zE7nx+FQrZO4kjaCy9HJP0oZoO5IA78Gjd--i5X801-K11j+MPqweC+gozM35oO2jep0eRkU6oXbqepDwLYmZncSOgd--xc+0yqCdWghiWM3DIl4JRhRLVP05EJSDJWCbMs0axQjMWXJVZTj"
"6vp5ElD6kNO7-1d3-4c0UOLDxC2Zqzc6y7pfNqNQZRHI64rSmRbkDKwerNBvscFw+VO10xfXigjbt7EJRT5kEHJbwR47jarcyVO+yrzL1wEnsvQqsYfBhkGtgcU2H---gAGG1UpvjL1eOc7ers3MiJ"
"NtxEmv2ZHbPh0TtUoGFJUe0APX2lB8u1yAqW3Xn2QdrDHqwFqXpo8XgvRfxH5Mp9jH50EJndx49jfkxA0a8eH7c-DmT9O--LU0IQ2fhSAeUKoz0eHvYFFXoRtesutDvyZdfCZtLzKPiysSbqe0t1iz"
"yQaEppN91uK0Ri8-xaKYIn4a2LK1--g1eQ3V49kBnBTmiSMe1-HRNgwGrnRCUndr7MpmD6e3bJxZFmg3I1YcEf39f6JGbFqSD1aVEakoy-Relrxk0Mf30H8YrQDjq3lUfCqvKG30OWVrIWYUHU9BXt"
"oLb3Jl6S4U3H-tUAf5sarKdxcLRTi5qaL0Cl-TxF2u3nYUmd+LNkyYlayWRCKR6ZEzVz1fzvDo0KdrFnq3gMl8B63oaMuX0z0J9M74b8fNlSr1tDFl3qVKfvC---4ABQ+jhXZLLn9evFiNCus0-jww"
"1ULiPy6GFzyqau5JWflyxrLfLiiDQK2Hq9-kOn-Wgma8rk--Dz6FfDVaEdDYlvg6+J+i6MzOHvZpqLWs+7-uphcG63gwsvCmkyIcsT7tdJO2VMaXFsF6oQ2LN9h8GPXPiXvmm3K1qIHrwbU8ci3JUx"
"06+yOd---gAJP2zlTz280FPKhu0CeXfwy4xP9f+PyxXbLvN---wACsw45Zwmk5+C-7rOToFlwqMV2ushq6MHetR+zkic8B--QbqmP+Tsojik5PVOvcNbixdnhu2XY9WQpDt+M9jMzcGdeeoV0pkuLj"
"LZYvUIv2CbDcPnudnejyCrkv4tbMxyuMt3gCa7MWt+E3mjwMVVC7T4fVpxD484Vjh--HweMrh4ef2pOKJRRlq1q6AMmlHvapiamJ4elLLl4eqPVapypOUib+TD2cGBE0YNKFXXvVSoD9tc3FdLzvRG"
"7-y4kqgnoA549hPPiasg8SGFy9Q2RRDBhepL1wE--T0deUeVF5YDdH9nibrkufxN3-8XXXNCjRgvDxqK27wFxtYN0hkS1wSjMw9fj8Hu78WarHk2JcSuDdaDz47EjRk79Gbun9KXBVoCB18B7jDg3S"
"M4qNl0JiVHQTyc+h-2ZpjVLKZ4aXf1hzErzfzTrnBtVWVmBLU-iRiJifW2xoqOz7WfxXSrUqtZ2bBP9GvplrsUmgj4uybuYKhmvj6Bg5RDYZG5jYieyruBIFYkynn20+OOyAQQ7ccPAjcSTPRSwDKx"
"0LmimFdn+eEhS+pRHpLClYoGoXDEDuJXRK7DtrKZT-c4uSwrxKWDSEDIlwpltEiwZpUznWhVH0eA14ojbuLf-7kbTFTLauUCZLGkvqZZSVfSEyds03nKMTF0gkbHlPGK9NrcUATqJd9jSg0IjM1o4E"
"-hlJWP1JxkdemZYIjgIhISYAy+FmDjpaIAPF8dRTqpQ8nYQ-0lKP8W+MiQowQ8O7sVDWbR0u7mYe3F-F3sYsLE3geDS5eHl0WYAsGUHwtH-6NuBg8VfgfSKlxs1Ay7eTMp65wxGDm30lYOFJQZ6++R"
"6OB1ZSvKCntt-x6v--2-EZAwtY2cfAqRCa8l9EIS445h--DmOAKzmsQHARZ7GreLPfP6rkpauU91H478kXWZVwvSHjmtNN-d5VWtVy0uz-Li3OSXS5ViD8C7Cs0NhGVxQ39PmDdtjRhMH07v9XT3nf"
"QivuS1M-TfpCwcN0LHEuh63pw-M5dfn71G25zrUTOh2fd6EuhRc4FYytm7uv40inYe-D1j-VUjStPOnRAvskcRk3iN7XAYBTlxg-EOGa6u-ZhsAt1+7wDRqqMfSqpDk-p0VyaarOA8Kqp4RR678vya"
"TnrfIqjhgTrX6ZFQQt1BrwS9ICSxydxUif3oMkVl3vAdWLaJhUCWoGHKFetyNG7KIl0RHCyH+pn8FRT1wS2e8PHbrD92S675epFRdF-qWCGQ4fjjNNHyI-VebhzQbvxOZmWpq1uuteoZfg1cEtMzJW"
"MhRPj4xrHbkRBMYADImwxGIVoKiaVXNDAYbP1B9gA9CgLoPQ5hrDQOHhSkHS9oGaDR46jrzO5-dhqNh8audTYgNYRRaQyuI57S4-ANJmr4qk6uaK5WPX1t+w3mTmiAZNZpAkraaJoUH1tKdIIIh67J"
"hQcA6e0eJWKQRGDjW7yT+-YrouTZqiNebINxTBHOf-NqC7I0ekticLOqzftHogzCsQtmkn1Q9cPgT4no509i5sukVCTlArA00WhJo4JanFAVgrwoKZQIpQQTSzAUIUoY5MJY5x7BPIp2OicIiSxpgb"
"VKUIuSJp5WGLjujjIkqnr66BYKdi1DDFUBfwT2GnVk5PpMKvgVoo81EoyyonhyR+tagaiDPtlbRWRJG0IeRFpMS8kSZ2DCKZ2VZpDMfQ0hSeYBIk08QRAYoZ--J6OEkXKGSTtTBTIDUMChdrBMoEBl"
"86udMS2BV9R7fXpwrJ8VrG07Ebi7vVWJHWwd3+zx8H-4M3WNzRajuakk6Tp0cD9-jlyagup20UQ-Gi4D7Ma3Bc04jMRFS2pDib8HCL09aIQedrLxhG7JS0h+ZFOP2OWZwNKtlIyIE7BekLIzJ9cfg7"
"D5OHAq-MTWzy4P--Ny9u05bf5IL8f++F65oGbG4ocNbD9tSEh6PP3yODzhJ-Kt4cGCNboo0vgTiZ8uHikVrw7eFmpYOJhbSbskN7yc731bf8En1BYtv8sd2DImeICmyLgMca-6ljt8vhRp88yVxchj"
"+lnw9GT9Uc9ZNhH2bWJppYS5YCVvFOar5OOLhNjkX6-hubOtBxwfZU8f-5tUSXRZe43Frxr-MIZ1s-ENbcNtbswprnY8KCVm+PXTp1tNgux6HBx3Pv7+4vdXmRFztCuXG+3RgkkMppq2HP2QH8h6cF"
"kUeFTniZ8Z5JviYfpRlqqmH2wtHjkqrXQ3MZqfk5AwH8Gxqkg4-5HTBi09+aLK2sG1mt8PnQAqXg2wqbv8aiBPVmB-No1cm01+hk4uNDiOuT4SOPTua0EjDJp3w-g6sl7Gklk0GuYedi7WFE40-FJ-"
"-R19qFgrykM1pYVyX8+7x4xsoqYN8kbakpU1lyxuvbByoUO+rYxWcaOX5d6WATZF-B0+b-8FWMNdtx+hJeEw+KF38L-k8sB3KG0PDCJgexxbzc1-otn3SMGxBxLs+vE4sfxbd-mJYEGxIH-xSz76ci"
"JXeZUQW+2HwMSVuM6K2FPRgUyjr8Mjw25IFEJSXilyzjf-Fl4-ESMp5bsMv+Te+C1B25-H--+Lf0k78DEhT8bLO9-iNJ8YGivh70bRqm5kYXZ6Pk4O4-Bqw8DJeoyxEksvBaQww+2jZ7oPlUx04A89"
"N3G4gIMWZmI72vaqBQcaHbRcS28IG1o0XYHN0m2BojPyRN7Zgby4aUCHV6NzwrPJxZhbXE9Gr5peyUrsxvDgdP-3dGELmvi6GPwRJPgWKOYDUpRaAmZ1Rguh4XPuXx7-P7J+rUy5gRGNx4Jfbwawsm"
"dke9VIrcneS1cfZvrppQvq4lv+KqDhBjCHdu4dNi-VqbWPPjLzMqZipkqLeH0wX+din6UBvZzakef+T--58UM-Z6ni+3Ywa70ilc+TtAvcXSaKtT7qGqR+t4Ik2tBP+SHD9PTE9SubpMlviu7Al221"
"Yp8mGGxgmEV13qGeyX9RzMUkF8fnVtjPEuWw9gTyc3GgN3HKUJ317HXwJPIjTC-jxsjk3Y7TZD4+lR5VlRJXac4KBJHMjM2y0ksh2uRlGP1Y0lLz6U0qMjYR6RKR6r-+vmSKVwGSRolO+oLkjMi19y"
"vE3KinUJ3AtzUiPDwP-+3coSqyAEhIYmASF3a8AtGmWgENOcrGFWyKWKOAkoZLtpVEqPtcrOthsfEjqpoRAvza+OoXMMiNt6kKoAalNdhUcefc--+VQoDghMoUa0ZlSEmYYSLhmBHk64LVoV4pATlw"
"2Pw5I-ANXKaPkMCbLiD9bKkiGtKJ0IGzDrItavgjClvaOGBNm-LTAZs9PjEUu0hZEHKNJeSHujq2rAQcMfyRg8p0JuYqx5hihjAsXefyX4gjLtpT82VIs2b02MeEiCT+ByFL8rJyS2bX2DyAwNkcnF"
"Ea0rNs-OLnsAHOguYMsLxSm4WXZhhKyxjC7iBwZ-C-awdRXkKt1xLocmk0FpobchFjBQoKigPM9TRu4wy0aiqiqIARXjVAWENiLczoqIq77d1GPTYOeQzIsWiZ1evgchA6-4zDyrRcpxv1LjlldIXj"
"I0UgzYrbhgZ9xo5UI9Q6TW28uXwS9eHb2swWxwanhGTMngoqYHJFoghp-IsXf+T15S+dh2gG3FoPeSxXtsFJ8bWEpaDljjp5aQGhSgIGTEPJNH-52CxymErccsDL+VFYRPQSDdGOFT9D1vBkPNoi8U"
"QDaLi4vP+NznU1JTJmAMr+FRzVQp42LDCbP+HARwCCcckPiwzZvDaNsXW43VqkXAg8uEKQfG8i2o3DlGSNl083l+Sy1thhUJXR4CqpfkSkagJ4bDRTyR6umgncbs+T7zhFp-A916+kxD+0K6PdRDyN"
"cA4aCBs0jeWo0VrBENTuEISu9PjFe2KUIYD-+1RIxvG-J5YtT5IiikRj6Gc0r2nV0C2RhZURPmmt5l6uhVFxrBT3tdcybdeMQv0wgBrtHD4ub7bGIszAHBeJTqP416Zl4fim2OChZIA-1MJtGGB4n8"
"DiiKrBEJ4lBtVwwsebKtGyABC00wixtWtlV4qJvsbJovUyCfAi5NrBx1sE1IHoB-3sL6-Tl9Lhl-4tQOkpgj4Wd-p7KDbnqVQvNLYrwZ342MLf3mYQjp397J4p+mJcKoTVpiIXdL86BspfDcxEtM9d"
"fpv2r0GDqcQEJ8t4dhgL+UPoZ3J-8jcRZ+V6m6R-9nsQ0POm--MWiTLIf0cGouXn6gVFbyhjTMXJf4H4X5n-sbxSMm9z6UqGzn2eoy0bebUGeFBUX9AfpZednQaIKGDYlJXhf+v8Pmfpdlxt+0LOHu"
"NSPMAFnDFAMz8RuEamvOQqxf1FBlZnUfhL6uIm2Lk9kIWn1m1AXcRYR0L-PYyfnUdoziHJQc5kRNowrEsIV3iBk0VsEXrKuTefkf8PgF0NPj2mu2rfa8sxVkwFVLdx+Dk9b+Hjyn4t9+Tu327OWii2"
"9Au+DPpIu6nUMtG8vmfq7PpwfxI1jV8rh1Qu68ju4EhIyIKQPEuuWqyvwuPUHqTqkE+FL8VkDBJpv2ddIw7C-G5L9MmsNDqY7xUtgMQFiL5tPrY7LF2VyB-4+Ql7Ejw7eL0qTTfD+fpP+p7KA0+Goy"
"OaLxQg4aZJ899WLlxD6HDnU8qvFvbvJxZo7xW-ZIeFwKCuBx8nNx1Pok1eFoi4WUd03hVL2srMhCJ4JoH4va-gFH+p-M+k+b8hGPsQz5T-AlRvIyTSFPKn4sBls3jnurms5iwaR8R2qaFRrEbYFr-1"
"3Cs0xXtdtkXMZg5z8-8iQlehKdNGCQ3WqvX-h7VXcw8HnHf+f-ElhZ3mcflP-kbASMOTzndnUn-zPIFm6kssLQ6OTISI9uWpLoNNP0tAhm9OW-4-KiuGnWExOefnYMSp8fSRze46nfXluW2YtQf7ZF"
"soVvAYxn-5sdj5X8LUNJ+qnk7KfWRQT6ANac8de0owLb+1EdvEkTFBjVUnADNy4nJFM9BpOeSbEw-3uUyb9oME493UkOJlf-Mx2VlbhOVcr8u8oaQ3-zopHGyVhY56oFAmZQXBQfeQhQJm-RVWgk+M"
"4eBPBpS5Duj237FIYy3651cAxEUsb0tUkSFckaXIpNJUgy6hrnptFTRfhzl--4MtM4w3QSG4t5kqD4cu8pCmfy-4fc9l9Tgwtz5UundHdUjn4zsKicxgxrHdGcwijG5caJZjHxmTrRFeaToWUizhNK"
"hRKk2moFhuy3FWIJOKFdoYIMFNZWlTi5RzDULSZlOyxlTqDjEPyiG8JTJHFLE-A02INojZIw+No1P+B28+UFW2w+BjuL4Id8LvW6oe6KK9SHww-xXWhNrTZrv2WfoYeZHA8qRZ+bGsM+swmfDPsByJ"
"ormyk7iJnLkTFqslomN+zX1LuXxBIswOsbmhrj-hRoD4HzyBVeWhI0dyv+ZYX0qswXRpCk5lyxReJzVPDFoQpxOSEEWJdsOzq7MGTVCtxzIR5fzznyZPJl2tISVNiH1eL-Gt22htfZ+A8X8KjKQosl"
"1MN83FPyKaIisHCG5aTzTyUQXi1yztWmLJAwxqxGY4N1csGEfEynm8GQpKV4J55FdhTZut7x4Ykv-fztEFCUwacGbQZW6FzIZia-x8N1-Is3Vo6JdArGmFRrGf7gtIfW9zAjJeA9H8Skw6CtiM1pWR"
"bg4H0ayOgYmpwiSJeSQY-Zw6-TkR0PK4Lgi3E1v-d0+nLzO9bqK6peJetZPI1Erd4zuQ3ECxsCxDIhF8gBk1nITWARHrrYtlUhZ6iiD9H+zekj2yhpEDP1xYYEtmSiXPYB1IVJeUQYrGM08tx1038H"
"tcb-G2eTeS+AllGJm6SlkBIJ5EUCr8fB-CweJPERbvJwT1stspjkBkIdWJJrLvHLiX6P144O-Hwg7T5vGkh7OyxI6Q82-gACbGRGW--8iOS1Zw1dVs6nyx-+ntM2L-4EcHNwxq+n7Sj1RNAs5KepMf"
"rAOrynPSjNXIZhEJSrANJIyeFeXr9LgIWY9HRaFRCYX9z7E5F00-j0JSUwrzcrtzQbgvMU8qZShI2BYRvph0IxrPc+3TmKSTaINjilGwfoK97O2QSv7bk5n4-cxkwvBlseAg+jEQ5vxoz9fligx8RO"
"xP9PN6eGmmthLAyTfICqkNOPIqBCgYiB1IobB6Ze1aU4pjYG7DkaKvDGr8xi4SRy5pyOwRU21qf7X8XCp1lPi9pnO1jIosDM+v-M-3tw+RuGtZhyUXaBQPy5YPi2VuSn8fIjAq6k5ZNJO38Ypcyh7o"
"5YB7utbEKcGSCgBmtzGyB1m9garCougZgyekI5R+1yOCY+7JZFxY-C6CYgMxFmh6ofNcAFhuuDSdilSLfSm-ZmTz6KFjD52nEIHRmVetfweyeMI8DLhjrsOog9eV86ZqzsbLy-t3GoEoKyttGPGvI6"
"PgT0Q+zJrYEnVGCxIR8MTChUrQIpgzCJUhZhAS8YJ-A5X+jPhwFxIFEy7QLl8Dw4PnkIdhBHNSURNMAnaNxs3-pyssK8rxWFFphQzFDL35MEFHaAh+bxElf-dqVMmGi5jkeLZBgVRKhQ3095gQQqfN"
"aP-wSow+sYg-lt5GEVkX4mRsOP-kWwlWkm0uSqc3StvQF3DQyC-3PxVUPMAJTH6jsQWh8i7wA0ZhOPxsUW-i8dKqmEdP-ycWhiMbg3APU0U3pWM4ubRpSU2wGJ14z1--f+vMT-KF57-Lv--cj4sk-u"
"IJjU0usGDZOLNi9-FnacKmiVvVEWtui+JO2uPMYaTVQY+C8NEHI5eHRNp9nvuSDxka+xM9l-vF07A+U9JmOAICfXfhYqqwBvrK0vgboEZX-99PACQcYAV6chHbL8UZDsPlquG9efeEGSx0XirXc1GE"
"-7Eb0cp1MLKeCyo2-rtmOgfvfwnKJPwrMIw06KRA--7Tj-4N8y1FMq8JJMRjCIg+LkgUp+1z9HInC38kJ6mJ-kbtWUonftVUWNkYksOTSxkfw3e72-DZfKhlJIlrj7KEPfDweMr50iy3vQRWOYRxxd"
"TNdQXleMuLLAxuPuKI0UeROAf9nen5V3xIv6Kq8fMbfumjdrT--SpiCcl9Trj+DG+5cRsWIshh1jPw5I1Xm1fuY2OkXS-Vi7wUuSKfU94Z1DnHqNRLlOs5tJyaPrZyY4BTG22CS-T6DFepXcRjvw-2"
"y6SupXBdS1NaZfmIffp0LR74YODUt6jfdOIMQR2LlD7p3QNY8ftdforaMZYb062elajkRIgrAiMEkLJKfCXf41jleDg9Tlv97-i7oW+1eWqVP3dZMxZ8zHcLevGXPv445GfSJ26QuR26VGoLKi5oKt"
"tFGF-7d9fBw3PATRjy2ogQLBJCxmFSe87VBiBIKDQWP9f-+4f4QpBpLwx9TC960CuIIhOykrkbuWoZIDcIDQF3Diuo2PteN6m2N2WX1P78TRcB5O4vh637FIB-gqMM1A5dvzcGdLHYExoFhSZ9CO07"
"5Yfv3SyLyrv1F2LL4ANLA7nyVpLjIFxCOAPioyrQi-OQXFJBLIMmmqzEyRcZ6f7HAxhH+IeYpEFzi6EozNIR-gcYTXZ6-dfxN1OoWvPGI+grXSHdf9HDE6QnwuU-eYd6YjMjOhZCD1BD8ajP-p9OIx"
"NbJUSR4waEoDqJAfYGVDeFQ4b8ei42JVQbBGc-9HR2kKpU1yb-tS7yPiTDSC8lUT0rUb7gacXWT5zaogcsUrJGp5kSiSRLUaQ6z3BHLWH-9kN1BDVNx9FaDrWbC6YPg8qSDtsOGZ4IhJwbDbaj41N-"
"+n+KLXstZjJZXRYnIoFS-6TWpLcrMefHXcnh4EZK7M3LxBSyu9ILuYiKlCS4zoeUDe-XdmKjNGUrrHHZldk6lrnnJu9gFPBg-0qHyPWn5-sjQ2Sw0ImO8z-nVmEq+wF-3LrIqjJwptmmIISgRwO0OE"
"dPmRptSp3dyKEFn+edrpqfRa3GjbMnJ448JfFK37n8urzU0x97y1L5+CKCMvifpVX93BFI88GPXZ4-WVn+-1wSg6E6Lfw6SfKoX9w4FSAxWmFUfizeEhSO2JtlnCLEZpuxwJ0KdrvKvrpnI82AmAnO"
"AgyiGGcZpf+VHc-TCm2OInMw-KN0wi854ai7utX5WL6il+BYY2bKNK5OmAvVv72AtKlXJwxr+YOD4EymvHYMuca28pBPIeF-gYHJyY0pQp4yTEqosfOYmUUxeCS4rOHSliNGE2-PQxc-qN1QaaF8eH"
"foAWMwpbBBtr+Zcqo76YA2UU2qHCkzBkEK5hFAYDKmIWO-+zzjS3kGGsl7ruzH-ZomuATDc113oZVk1rxAyurKgx+PT4C1yZSz9-Cbtsvqi0FJcY0RiljcdaoAR4DoyT4cFGISGNpsiUR1OI0p8Hya"
"VcoPRTSuCEuma-HspLXsy8UZS5sar4cpJV0kmMRNVwAFibR4qomEeyPAI3NTSeNTYwFXsFBuE04m-k8s-QSmYuPUtP-UsBPat6UwWgDkG5wUtJ8BjTliWtpW2KQ6nOi2Xy7WF88OmXdlaXLFfnyZuA"
"2sYE3xVOAI0qIji+g7tqXhZaeBtwt7GY9P-1ZIl+bWT8ELAxAAZPdnTzdlUBHguRKxpBHLsxihArWJIwBp3UsEtKtp1gjhZATFaDRV0IWpw3T0ouvChSOuGTAH1vW-kXOECvaHlkUHuh0DLlq38H9X"
"HKIFMEpMCGZ3kQ4nmBj8TThzuhYVLoqkKWgOSwcfIMJfOUmJx6Hmou+DNBbkkZQ3egcCbr8a6TBB2KJSURpDjf40nJRGa-6s77mSjdrhIhtbOZeEYDJ75UJYW5IcbSjXfn1mDGD9FpsSmT0b-R0Fsh"
"rQWG-wdoSdDzQEWZBJ3J+VVbgsvV9PT6HBr+gLys5f8ci-Y3g2VYuAeC1JzNF6i1C06GfrF0qHJVAHCTGJaBgw6IhSkn8TwfblBKbeLihJJ5hQYewTJbEunEZCZFq0jv-5eiY3zii6lVT+E-7E9fvj"
"Gd1GGz+Lk7WhZiX2ySaj8GpCqJkLGQCu7IF2wvcUHOKpJe6ZzqMaL8iczbcYVXNQLvSuMfHLw0F4d9cdW3AUQP8bQeez01emMqJCZErBiVPQGlzLLATQ2IGCo+ovfkXok1zTDSRWM48fw+2lE5WDym"
"mwbk8v1ODQGc4Xt4FMqKejTROqRFVr0ptjhgII924H5azKbspRMZKkdlZ8afh+-f9lRJ4dthL9UvEI4Wgz+3OSk6JXm2o2AS-Nftw3-Iy8Rpgp-UrmeNK48ggWYy38occQELjqD-5nL0qg9D1eb-+Z"
"WAvW30SGtowxYhAjyHzZiqKTABk9kb4x-esMN-s3LHBPFrz3QfJo9ZGhAivCb4t97UjFtu2ckpCPLUwUebkuilEeQBrCevqABENv3RLoxzZlQzIjj3cSqdVaQ9ZrQBDGT1JOAFJUg2cZvgRBnRgZi9"
"sjijkwQVI8Gwlz1lV4RtxXCPKoVjEM3OYCOTk1lIbGy7qu4ugdCCdg-EiAfpPaxWV-kgEyXsQ5g1Yiw9F88shNuiSt7-8nRUkipZiN2vFzcrO-+sycA0k9LlOAGm22tEdwoCi4THJ5CyM771MxTGAN"
"QyET5iNJ4P1T1zAyRvYOgWExElloHt8deWT0oAoS5vloAarSwnCVeSNInGhQkTYUy2VS-8v0pVYw+b6rv17wJpO9oQmZh1PDTxYVhcVT-gTuHai29tm8rLNg42-9K2-+XkiREEWAf-r0xmuIQ7wVjs"
"6nbhKdnuwDOSZKxlE3Lyhbjf4n5vKGWnVH4DqcFzT8uhff+VhxpPTb05HIh-H0UhG-7vrY4dCgTQz-4t8xm3XsyYaIlFebw7T-o5g0DhvIZlWPKf-J5H2YqzkqvKDE--IjVbDj8M4LyUu2MfyD23Qq"
"rFCCdi1a1vmMmtB8j1oLZn82SFOptSp3FoFDL8EVmldTyPHACrlr1MEQolzVjOe0kOCFQvGSybILKcWRASLLIhzSg9YJimCVyhoU4o-MqDTLiMrjMCWOFGwPeN0L-C5m6-4+vdhaqK2n5oRE3+CtUr"
"iQe0iL7lmFSoVkb7trpf-d2QOWlAXWRA+oBR6-v2x2TOPU7ToycVEGmMcfqwchHW6QSVF6cJ1XqmaUBhNFYsx+t1P--+AAr5Fo0EB3qTW0w1CYJmMKMwOw3ybNZ-TwGareCJnajuL5fb6rVDOjMTT+"
"wpYv7deamejNWHmPn4Al0Ce04J--VmY26+Nv5qKM-pgRy-EV-AxKSh1NqzU5OQA-+RncZf2DjSgy9cysFqgEwy2W9PN0FLJ2cd6jXnMwhY6h6I6UPE6GV0Xm-vX8VL+6MNR2cS-9a5nwqb5ByC63Tm"
"ThINDdG-tOuGTgdUuyI7M7B9Otj1+R8nKO3ijZDySSJoPiU47EmyRmAiVjDL87+Lh6S-W46o9f-wLAMyI--r-UkP9fXMDrFgUysoXhMJRRlJIfsAhsJIntiQI01R6RFjBkjFBDvqf5t+HuNteowvAZ"
"RakyP+9q9BBNfqPKkrQIJFnLAn-354pgU7WU-wv-p0vHvoRx-9gwVaJ7-P3bQnwXvAl4PbRJcZ9rkfl7WZ00DRf9TI8GZGQfd46mXlXKosBlTps9Xo40kkOmQmQlED4TzsvwrGHpR7wm-P1XJ4emT3"
"DM1wmJ0nXEkyUUvqg-KOBcC+6qUmCEaePIp6QqzHXAPK-9beql--JXC41D9MSGZkmBmgUpDNLzIuhSoVVN-7L0UnqKGdzdT-rwkbIUA3Bfnv7OpMqsGJXW0CDvvwcvnFqdC9acBo0wOWhMFMdAmiDJ"
"MDFRp8h49dp1nEpSJQTsYuYuTTmwzV2cpGIEYGht1BcQOWQG9wYBRUhRcqaRM4yHyo1Y4vLFotosAcWiJr-GWGKMaaDDOLzQJQDi+Ft5VIpktSJ8Xt+EcpkldPetYZP0he94qXA2g45YiYSEvdhNir"
"cbVdSSIw8C3XztmZa3AC8NnsHqZU7CBSBLpYBVrg4cjHUMYId+Q+lHfI5GEwgEPP3cAd3coC28ZGJdwIjIIOdvPw+HnTkUf6lD-1beWLRA1bwhfcQqw9ABNOcijJAmydnQi7wlAbbJYugGBVHrXR3E"
"nZ2DyhWSUg-rfw4vgJGps+eFdznjjUoLr1H-k6RY9Bp2FKZY67+3WTR4cNfkwLnU4MoPGLuiz+kMjY4EXcuk0POc9F6YjjSwZMDgpHbccMpMDBZKaB5AYtBag0kElxE57n+Tgde+c7vIEj2aPiwiAI"
"4yBiQuLgBApfG4H26nhS4k5nI0hfnh72kwhCDm43i-6oGpLUSXRG8KULiPGp+UOIy+Npqe1B4oCtN6lCCoFMpiUQ2sjsPlsoZw0yTyY9HkpaAQRWYWW0-5VocFC1E6F2H8zgc-Fm4pZlIpIDLDj7EI"
"A4ZnvAUdRYlEmmjbZkfQQmGe6gvHf4VonWDzOA4Ti7lrCkBJe4RDBn3YO+w+RUUootlyzkoQBUHGYpiKICWVKaAycRpVTg4RJhxc64xo9vAwlmkZbNSPONOIgpyFGZKFxiwhQsVZQnlBz1qaClDhwz"
"XQsZvMibl2-XQybHY5Si-3eggHseKoLTLskBOXjzAsgeWoDpak9GkBkiGLycGi2g4dFx4KWGaB+4gzSyZlparFq4eOJnoXqiw0Uo32FyJsaZgRameRqalStJTo4HG4r+XG-Kj2GgUqT5q34dCBHUP-"
"bm0u4PDmBGrov-L1JBs4CY-bzYdAaFQ62YKwTegCxQDamoo2UkWm1D+dTgpqUxwOuZaWurbk1oSKNSiayEjHdn+Fa5wqtf5BjhSaJ+lfQ4X-C4qmhzSyGZpVE1EnNYORf+wgRgTH6GzXKwSbqiERTv"
"2w6B3Ep47MJumBExUsWO16MTn8huK5FraSkqJjTDgFh1A5jYvkMt4v9KEyPmIhRlhTjXScACKBcBtD897oLXp2aCZ9eNh55XVfDWZGV58YVkN8LFnAQjdMEoN4oRGzxVGjclt0Bhz7N-hWg3NKQy7l"
"xwvkSp6RHG6rTWM1iocjAgzI1neMjJUtwDCqTZ1abOTpanM8YCxvo8WEc81UBHzS+ZowPp0s8JSMHkFo0cEY-r8s0rW+HzZMg47XOUYllRlZKJM0Ks10yQkvBf-62z+1ImNqfcgCwhQCNwFCxWfS4A"
"yZLtUljNObbSKRgCA6IlchKVlUww7+bfHDEY3W0RbO-6lj7oUezCNgHjo9KcmjWRr-Fot56tVIQy5USQU--6GnOEUbo8f-+jKS8JRmEjoHaOdbNzFVvPGFIjWO4kSb--c9r70dg0Yl4wfoJEjh7OWh"
"qOZiwJHEETQCOnSLONApAkyEBxjvC16re7lLxR2vPSberukzoFJFwrBiW54ogQvoekN+UklIwV2EpqmiTQQ7B8QWu7wFtUXAhiPdQlgEJ0IEQhGTC7JRpo532TVaMYAimQ8URrjOJG4b-17ERGHkcJ"
"1EWvWymzEJIKhogH2qWIbw5YmDnJsgPfHVy7pkR7jl9Wo8TAAHwzo1yRObDEwdjBZMVAykRBmhlGnGPiTDCNxFlaSo2WqYNlBtwhQ2DdqrUiNFFWiOQ745O4SYeksgRzzhbAUVo5fxkYHx52IEeT05"
"4IRCwookYxn1MBhyEDPxy0YMxZAZlZq9g-89BjIMcCiZpdGjXKJAfIn65dsLmyNys6ojwSAIhXWM1kvrUM01EgkT7uRM45v9YqNnQEvZw-yuVmSYyR5gBMHv-+2PGB-YmlEMfAC8WWA75CpfngFUvI"
"gTBDcwQlIQmmnbng+POgph1yBkaHZoWbNDGvGIHQFH0D-9Pofp25WvGdbXbvyrU8EC6C3mP7usOs0Zu2-+PXQyJEMxD4sLdnFtWOwp8XVoiiK2FQccH0poBJFJjMRKyqiniEDXgiNpVROg4UksrgGy"
"CfmTDwnPmiSGEl-+NJYtgo-UyCgTVMaGbgBu68YGZaCRhbFCM0-0ZaLcQug6+7-827f0HP6ZNF+Xi6wUMBqEQStV4sCPaGwX-oOoVmwng3OhydnHDapWRZv16FQ5klYWs1YnTJhkWPFGwPHSB0ZFc5"
"JY4HASu1OPIqVxzAHyIq-Qlt5SICkT2gN1Kik9w8yqJsmzMJI1hKKaM885rG-N8bK--ZyNbMRQTQWx9uTJVa6-WS20mvo4vNHKFU3Kdf6v-+BcJPzss67YeCAv0azAshzmq41McjQARcxxczahFSrg"
"Othkwc-XoC2wijAJxgGfQ0AzLsoFWLA+BcIpEO+dZhFP0qfxRpzeJZKSZQeqXHYXeDk5OMnIixnXEO6Eqf8pmY56fJGr717SPgGNqekf-1ocaVxvq4Suy+yqxVOA11eqwcLQoQlTEhzOEX3k7ww-S4"
"EVIq0z7o0xsIeAoXzFMBL+m-AvN2zUYQYhIZ1bPxrb-yODJ2UPzAbGPDMUL--AzpuoulvR6EQ2qVTIJx9o2gIsCcbGdaPJP2aprtDhZP--kFiTd5zNtxQUDB4szcnh4XXHo4mA0P2IdUON+FwUL-wv"
"FCSp0Rpfwf7FA0Yw8oyhwp3FQWIL6mW-qJEmBg3TUQLgqTKFpgsRfCi6tNGCVmEmYIcJRq3TF6-nPG5P4znwUUhj8QBGYf-8vMY1uQOjaH-PwtaiGeZ-wmipq4HSgmxO8+ECPuUZC3Je6e+l6eZsq2"
"M-1Mf-EkVqHZwGSD0Lt58HFNRZMBBkQi2FRn4UJpx4WR-4Fipj0uAKgCl35cc0GoF89FGLqhiMo0sKEp7GYK6JYCDhrBRRQRR0sFEAUmSff-Y2ZsQRLfHLjxYwqAFIMI4vl7gXAV2TnlzQ0TaO9EV0"
"SXxM3bf9LiRqKGrdt9Fwtr42MsErqQnBjD7NXkCUGGy9RWeRBoRJSOqOYPrggBEnaw6H8M3zppg9DJkS+fH26Y-hEVrq1DdnConGkkqg68ExuvMAH4+ZiUOexfMx6oApUSCxcdgMZHiiUr-tKKcHYo"
"PUmWmKaj57KYa9SmH-a34QBu1h0AK-+nw-q4aB8ASHoGov-6B4LNhY5gl5x2utYaHmT0dBwps-Rt7FG8Q1QCEtcvHnooSzGZuYF6CtPoYRivJFw-7kPwMamtgLFmkLyM-0Lhn-+3JTPBFnEA5Vqv-2"
"sfPixAQp2fnUAFdJTJPZIpyLOhYJtu3r49TJGg3N-WkXwywz0PCrBCDNtxWBSLxzQHANQW7+vB3EGjreGzNquQORK0-636WGJwI8VOHwIvSEymAbGv-gEZULQnKUiPaRFsYjGaGINiR6KURjdkfhBT"
"0wXHIjT6mQGxmn4JQbdUgM4XKlihcQGsvL-06XE6NqiuESqQWxJokSmvTn32Ggm78roYf4sbahggzjI8QJ3oN68yBkFD0AD6ocbQwAD--OFx5eMUowT4SpCi8UnpXDIynJ5kkbrjrwOwR0BbDgsshY"
"TJGdGP5J4DNydQqoEh8hBgB7aDD6wBmVaknkEDSOJCBEIxk1lfVApYNEPNC+MMP-0dAxfjom+kRY4N-0oIHNKofbcg1jQZW-JibbRT819ibwVngy7uVsh6KRokk3DcZjIBAqf37c8uASmZilwguVMs"
"9CooxjMZKas1faVnt+oloie02MbVUHEsC9qDQtAGWyYgOtrzgLBC1MC+UZMWJwGMTQVpnGrvy9VEKSRiCAcS5PCVmBGEDop25LQg-0rRejK4uagSYEcDAD5NMNxFGIhyjorEC2psrMTCXLzrGEUQ6j"
"jLV2FanYUaVjk8-eg0cHLkQt-Ofw7NC1ScEIQoG13m3coiSfdm290uEPjIqKhSLhw8vZwdSiC1UjU17ilHY1SFhBO7lqpYsIsN4BEoZ70bhP+pGk5AK8lvNQsWXqqcAccK5Bn9vGrJPGrZcnDZs0Le"
"YMO06IQgxQfBx23qKQ06zJ0mrLEwB7JvqOETpdlBlYKDXl55GWtgYqa0FufIZ2RFH3YCLZG0SHSre7YRYMAi8EQmcNxFiKsHmIrksMxiHJVBghtrGnlTLp2QbRyUHCIk1R5t5e5ZzreDOpBUGOwujw"
"n5hV9wtNK2BiDmCNXFxZFOnVsWBqg08ckjcDHSwRyMdpp2FwXxbUUnzBONafk69JUU+eUVYanPdWn9nmz8j-yLrsmDQ0OZIMu3dQAiLSyliSSRh4XE4aItLM4KaM9uoDokxJoOR0unQDXT-MQ5ZYTV"
"VcOXwY+7kDg4DVGsb9WlIwcD6HGVPcpAkiHH4VZ83eDF48auyqZZHUT6AXMqqbIsad1txo8lJFi8EXbwj7GpR1YEKbRuM-+HgFBcEQANaqki8l3aqegDEcOEgGg3DlVoasb-6GtdrjQiAcOc8hfxLo"
"dbewXMLQVBiyp7O-QkrssWwmQfmk-DnN2kgqWfuZI6eWFiw5iXbjypYcnpIJc1N6VztZ8qxGIEBlKl+XEjacwtjcA5suQUxHBmsiSi8o4AAE3DUVkdNuKMMsiI11GA-9mSvVY6OQK1z2WTL3bsxqCI"
"hAktMvWT5ExmGqNIpvHtPuXv-4VTLvk09JF8nKj5LfkBMIIfTH1MHZGYMFAFiPy5QqCFhYjnkYxc7bGqcQHGitCuDGRotCZw5TCgFZi4kWR4TIjGQSWis4BbIqUngBEuZQw4UopjF75egjnRqoNpMk"
"qdnlWUhjAXKPkolhGNzaCWFEZFgZ-B41DiVdI3hf-80psvjWVGELzIujBkrIbStX1pc4rQiJsNgncRSxciVIl2IlTBD7S5qDcPiQyciDcZFsjWwCUGKg4JoH6rz5LCsY7GUJ8txqGbh0xBHTk4emKM"
"oSSjE--yYEhVIB6YUn-4WPpASPXhh9NFiiTAztybCCVUrXpSH1sQ0mvjdRMmSas2VoydewQvKSXXFEHD-MsYgSBK3QbXmiQuc7GRD-490FUtY3CMVwKMimGNEtkcGfhaVxIng6CntmGCGC2wjm2AA4"
"DRYzEju3yQMuOexE7QBov23OisIaSWyP-5cLdVDyBa5eiK-24upiBnaPpAQsWzKGEPuNAPVcwCJxoc5nfYkelLkGWopf-UxoQrgQ08R3ODluzZBodbBOQsqhO0ydXaT4FLS-gyknoYffOQDCFEsYwQ"
"XTjykrGa9hfEoYig6sIN2UU1IB7qA0ylSJYhr6giYAz+p5cBGkTBFQMkjcMiYYWlNXiAiVaItCXHgBYFpnyjaKlZ2zyX-wqOPSAMfZIkEH-2pjAhg8EyWqPmYW4wkCH29pN4v-4UUMxsRLc8uLGn4s"
"NFukGxsq1dzqcQtWE5c-NniVFrOxNU16f494ElKQoLIEkP5kNXzIgqtS11PHgCJwUJvh46vIwRoqDI7jRAUeYCYeNrHz8XLJjRUm8T+lkyORy51GvLRtR6eCI6Y-Bkpn-87RD2YO-nFVLnn6C5OEpW"
"ahXqVSkKM5lbSH5h3LApe1LJCo5FiVycVNvyh5yKgKUD9XCGx560KFUYibq3IMyA-9nFSOiJSUUnvAf--MxrhEOBYHilf-6EjDKldrBNCLM2CgBelrmRA8QZyvo7GYOwivFMZ9olLVcyLxM0hDwwiA"
"PrMn9GOfK0PX4wJ-53QBEqsFqRvapEi9q+nGZsZhL6K-+9ENv-rpdGJcg2qgCqoBOTpmoCAHUpxUoPhdA3RGEApf--x0LGSZy1T8F3tBYR0gmBg5v--wKxynFSchIf+dwM+BJlPxE8slAy8W8AYLyw"
"FhOMV5k6Yb+797euJFI8kfxa0q7Tx1cGNkwIeuUFQ5yHnD5cbPK1YA+PGwuTUyI8vZC0KCjxpnVBDRdQoUVgMVRIiMCXxsMPvlAISLwiKgQG1A4NABWYPhBhMxBuSNk2BEKOyHjrtgNhkJQC8pM-Fm"
"Dj0C2S5qHyz-HnSv-A6mOmJp-ivhOPk+naJwK6Kpp62+3U6JDLs-Fw2azoQnOBj0tviiIyMIoYloQ7FxoVQgubPj4WbAYcwzuqy9SUz2D4sGY0EFhH5qCOAXS2nBP0ofOFI9SPcyNFENQ5eObDAwo9"
"-khQt1mlkz+vcLG82DpgU-NmmsdLiw6IkxpRX-zqL0bgnzBAqgYhahqXTAo6Imcc1HwbRfBySpOtByzlXHk5kdTMwI6ni2KwHQinsODOkyIkdJo2AEtwoeFjTWSSLQh6Hj5fDDInnXVHvgjBknBZs6"
"Fm3DFPqAFyKYrMZAmZBXmJ1MMgCmzoIApPNWoX+9zZd4UY5ynibQrPa9CyzdGndSAggRiud+-F8U5bueWejGxKPNmqGB-7OcgqcEEk50SzzwFBKPB-xiMibo1EC0SomWAF2FqTnlCBnFT0wlwEyDQE"
"RQk4HPxrw+LoJfISwltQApAYPcD16QzjMr-0ILBxa9RlHQKqPkRypFCVgea4hkrzImclfU-D3Z4ci6ST7tLt17muuDMLBvCX3jB6RaPhqc20BqwISmDu0LPw1XocEVNig2PhG+wHMpMcdfutvYaI+X"
"BCUp0XfMoMuXmlWKrmJwqqMBI1hgiF-CmDv--cDFlQDR6THmR4FbOFWxJUe3bI8RiQrLT2L4UCYVROgnSUZQyQu7a3pwQraCgeQ--9ji-vYWCZr-gdsLmx5xiQVzMB-+lxwNeAGnKMADnqZ3ADBndL"
"U7uxWXo5OJYJEMNGnZQfSoDD4WO1D851MMsXghYgQHxyNBo1DZ1AThgASRMZ0uVClhf5fOzqYoWTJleMWuY0YuVeEbSVNVL4c2gre-eWYIQ6DP2yVaMCtoYQsm7YMDHTw8wAInRBSWNp8RGIBqf-3s"
"pp4V-VgreCWjJP8+wVgxbmRxUud8ATSCyMiKc2iwEqGappRBS5mRaKC0eLzX-b9mwtTo1w6CrE+mMhIUOfFMZ6kVNsiyQFlWIaS3kPNPU+TN-+xMuQC+cSCa2pJOMGBIMIFWm+rdzSdabMCxv78hOh"
"hraY2DUCPIjI65OBScZjVgtWAcrTeBRT7IIKzD8g6h4MdWCHkALHKj0GNTm78qnmRYG7HFS6kkXkGSJSi4447HArhEOO3hxyAvsQ3Xi7JQfZnGZxqV5NVbQ61oSee3aYWcS7tfFqAzqJZFaSOD6CbG"
"TrRMxlL2BVjSyZKJk9cBmnMsLocSQ-7kAXeTuGQhIeYrUqGgOLdt-7mB1L2Q4oGfFa4TGzenBA8jA0GIWKIiDfH--iYNRaNjeRcQ9atLlEtGwJwWboQ0UL1IaGhECRnMHN3+OAHO5vmaupgcHezMvj"
"yycdil5wN--a6P5tjgE72NuCUSEDSYArgUX42UNQp8TaQY0tST0YXOlueRmz8+GpSRVAOnCGGGrUye7CKnQ1LdRpI2YFmzh2IMshqk-sQyrDBaomRGxUCzQvX+GH--RisbDLv9S+RJcIncmUAOMxg2"
"SApB7UmcsfhRmZCE0lNPhE61O1bRhelhXnnVTQ4tYOwpVaInjqceBdKZvgRk6PV4pGdmjYRmMVF4k+chF17BcYhSUJPP0aGgRB2olciqhTsadCDqCnVpP-6vIwykiQmbAiWS0YYzWxSN8Amwb6SzZY"
"MFFxjCa5FQRrlrSf-JzrtKSDmqRjW1aB6FxbZNhhHz59IdhTrMxkaUIJOoTMhuiKI0fFqoEca0cZoWxsGIPp3dKUpzSuCr6UYYvXpNMGmohkNIGF8jAS9GRSrV7YucCqiIo8kOQSERaCh4yS1SAikv"
"MfOhp6UemQDDDJyJJr+MgybpKGPvS0nGfAtrdoSp0VGRslAc2ZhpxCytyUqsJu2whrIpTCg+5bxhfCUZBVH4N4FpzMRDlocYLVgDKsgyQsu5GUZsJwQ0+JFQOLfwJI---4UHW1hR1LXi5V--EwcQPG"
"iIzOvSAWSbJSaIqSW4MJCCtqVkBqSLa9J8blYEYQ-4fISblq3AgrMZh6heI0Sd0RgMb82pmotav3w3cnSCXFW8y8+hhizs2KvKlY60jKPcaEN-6yVOkZU5CgxMIWIh4h6vihGnLoJgaNySsTM3RdeO"
"gTFSeIoez4GIZRTSAN-42NloSEOLQ8M7-xszXqmf-6OcIqQq9qfYB7jhi7zjo1nQoRNP8GFqwQQL2mL--41q5IjYR8TlSQ4LLNiq1kHnIUyD5pOlkjLErO6MDQw5Lsk4FEGER5woSDD06tZpQ18Cfz"
"53Qji+YTFUZmSUSy0uTpzEo+Tqlgi7aO2qAJQI1wa4bqGYFCmGIQjxxlVTIAMEsbqCEVHzeBAf9-FmXQiWw0VJz5k9hRwJZPLlnzqvOCgyXrS4ET-KggjUTEaooMIjXqqvZFDdNTsipsnCgUMmqjwA"
"aw1WNyZqlX-80GCvlyFW1ihX2MJG2YlbSo2HlYEiKfk5Y0cYRZqWND26nZDlgPEDYX8PaWjMAVL3VKzYE4SBM4kwAWjlSeS+BdSZYUjTT--w5MbAmpFw8f4qlDXcQUbrJ2JSrd4gUh0dWTkIcPGY+c"
"HvhJ9M5fRY8ibDgYkNAU4nSpJV6izANKAQMcjKwA1JYtJHjjkBEEYREXXrLgcjIduvjTLZwxDkyJyPAjng7boGgUu5ZTC1+JwFEiq8dLwsMfA6u9EW6YWwgBLZGXtfqxc89H63JBulqhB--+ICbUR-"
"8jEQjEyEnJsCSzWgRPEij-QQ5AU3PO4YTDRwExmqEI8WTJpg8Wl91EsQskGUqJ2QlZzmYHpsuXrkksXMIsL--BkqF+Y2LBn5H72-yUIK-PUARYvWy6YbAdsLjDjQ2fACXvvfwD9VShG0P-4djU5uhn"
"roS9Tgg66GBLS0OVUrTcQlIhVw8yx7knPxJaQBhpJvsgeWHiI80mPTUbRaA1NwYEy4T5yOGIwskgsjoNIJLLiTdB4Y5CyA5nFMq4ISn0htTM0kXpmokI8mNWTRFHUy1lGWtMn0bGx-+nlWtAOhRn1n"
"FxvdjIMGKlN9FBPs3cYrtQ9GJ4SRJB1ioHMc1FoT4cODmTZL1M1h1wlyJPoFM6ytUy-BKIMk2v3qGSWQ0cZRNoBz4GGJlx5OvIvApw0AnQCOSULBMQQdoSkp-jFB2ByUJe-xKJUvUTEseiYEWLZITo"
"6MmlKUCfZeFeAOsAP0VL-8TXZV2aB0SSPtKU49QLmLZ49eo4h0fZowoJ4eAnbeXAvCitpHmi5xUAKljM4YZOeJJI5VNwQNGrbQb17SIINUEoaKABNAAaZCoyYxbChBzkEniB6F4Hh8BAlhTghp1kga"
"OvmYZAFMQ4-bwXuxMrWDZoApzuHQAZsMLTHOub-h39gljyZog2-nTB94JaS2ioxD0lkJKRFBxldj2gI6PPgDedQQbxmaqMWhZVMOKop2LkscaokUakNCJki5jwaUsKRHmY5bGTRVL5vMLoty4TSB4n"
"hjEKHpI6BMsqx0ZgRMLMABudo5RepDhpjq5iHTB8mBbrkmOkxIiEgM3gAIqHTRQaW6tyDRs37UA38AQBgYZNV4dr3YH7OMiXBlYgPFWK8gkk+U-DjiqmQ5wSjB69LThVo5zHkQSp43iHLRZ-+l4VFh"
"oILIzDvEyvTojZ+O-zdNU1Bh001rOCBEadabfD0esAk12KImdtrTc234aw5XiU2jo-j--Pl4lkvL6wuWqh2RDdtT--P4AVsFjUTCLpUNTBirfwJMuzz2uHaAFe3k+ozBhQc2NYiA4va0YkuQSuofaE"
"Xeh2-koXlBO8Xw485FVNPTqO-99vy4Ef8mBWi+43DdMD9D60HGtSE7K96X-ySMPVJjuc9ZVFkKZKAaHvaai0SXeGIXkncBuaNQgR+-rwt9dX-hzZek6tTOnxtmS1e5nsme8Sb+ej-wYb+VYCEJkQti"
"JXNVeqYF15L---AANh+LgBx1oEaCTl0CneXkaOYG0HKc9UDeASVV-0htaXyY6X--ZdfjrqTtLq9Pw1mTQpQWsP-68OZT4r9+cJ65d26uJmfciyDQi867Ihb4XnnFqi6dmP4NznuSczM9Vgjh6LeQu9"
"ESIrK7e3Cz758sl2s+asoyTAuD3op3eCgxJWgRe5Pgc-FWS8aWUH+B4Hlggv-fthuI8SWaRwzP+K1x0hNXwOGpvUIeyXWoVPGw1ufUrT7BNnLojcCrJo2rEJkPB3+qHcdn1GblHsJT5sursq7+X98v"
"xwwfyOKzN9dXml+ySD88eXwIRnMlnJf--4ABZfF3GEUxv39dMaxeuo6aKW6yFYK+qT5kGQo0SRw+FBnH0NYQqEXBgk8uT04YqHKW7Ar-+vw-16dlGq4XTCZEcSh1RShVfk5wRFlg1FUhikww14huc-"
"+yg0JmvbRpZDAZdcZiIdvADr8SCQDxeQXjBJAejAnBQMMlHNNfCHoplGBQBN0bLuVYKOm-+bc4kEYOSgiBjmbEiSHaLHD6RMNYuSKCB9+FsyowZhqUQjwbkiwgDMaVCmZKIGP31HEI3JqGMvxr401w"
"KVBTsy2MxLlolNRrQ2BLkyaCcxaTgiL9eH9mLWvqAeHU0jKWEPwp0gSmHqOLDXsdBqVRSsMkCIYeFfqpdqEVjXENpUTg2WSLHwC+xr46fi---4ABfODBqJTpGhr80Iqa+vGuYxH-07OZXus9kw98g9"
"waDpe5njMHW2vPsTC8jn5H1XV6eHH2RuC1L6VrHDc+Lk-roTwMABmdOx0amHvmv9VER2m1My0RLDmc+pnPKpcbwpEhXxPXwxVvEvpu0X345C--h8dc6zHvzzDcb-o7GTOH187dZAbHERpZnqr9dDP0"
"hZdQu3ixdiYyrZ8crzM9fY8vTqIJnzA-WtiuPlM7KTGja-vsad9D+U22Q1P59fpAh9nxruJES2tyBYi4d5hchgKyaTuWoeFA2a1uehjEfVS1AWj2evtLj4VkmxWWiyaKbGuY1JiTos5llYSbHVP07G"
"ebhmr57iUoA2yT3bj-39MAlQRmE4+WZT01PmgI7zsuTIzcE9HGXS4bczDU3LA8yILJATvLQqKfwgVOJgxguMnwPA681XYZZMAfL609JTiErF2Fz-283kSiv-+dnCBkI9lY8whznOB4RAKW0aMPh-W-"
"F160KtuJX-5WPZsX6x0roSJsAoeA4txUn51Sqpma+cZHT8b4c5UgTtotSkk8bC1jAMGLpQ0ZmSGEHLVYjLjT9ouPmwaZhbDVYZWkjEz2ALCm9UlgZBVPER6kYAKoGUzBDLgI4UZGaVF1iNhIQNGN9v"
"byP-rXMXPBTVRPZmflRUGDMnlzJR9OtwCEif0pkcXy4N4DNRG4UihoErKaFAoNxDMKfdn6MKVkxUOaEUkpPly2Pa4cEaAtihU-FR-fJic2EUy5UoPhxIvKgwSI4eXrbQSTCPtsNnk9sZc4SaKK1AZh"
"YKZdEATHVMivhF74shgvUyAFkDt00r--DhIUqdcooKRdRIKTfRRdkoh1KmcgiaUzv1bSHGrLk4AqSJF4vaK0QgAJbn4x9Oxl+2GmYDAE0oNQVjYF8JR7NNK2D5tNCmQ4aPkogU5B69DGmfFBGNZLLw"
"kGYFLimjLuiC4MzM3y8jTCJoTfDTKJS0d3ZGfJlGsYPNDgq378XLYGD4HkpP4OyHI4t7mzX+BvD0qtaFb0yqsqBERVwX-EL3YWvVNVgOqULAsxVjmS2HMlBwCTzUmAdEgUSEARAVNwLfRY9DQMqZcU"
"zpn--dgj4chm6i18L8TYxEHHfXTCzSN2suQg5zmhUtOYJOzSgbHx+TwcRTiGI3-+TXlcjl7rFFzqhKOPCSQ0xBmSaNbzEKFAQwQfD+f4OhypJmlXgbv9GGdASwiDdAoqbR5plalBh9Af4KGetQ0RGW"
"hyDIRsY4VR64yYHxQrAu1MYZG0OZSh0Wyr+ijYZQqnteodKpgEzczFl9kRKWsYnOOn5aCNn9uDOlN8jNA4TK-fsbSpTud8TrQaKTCKp0l9rlCS0sImlsUrxQNX-o0oLLqXJ27iI0gnXC2wW2Ql10Hb"
"ygUiaDzRUiEoE4MY7HDjEAnhfTjxcAB4hD-7EZGAWzZa-YMerFOWU34F8sK5Y6AAkX9FlkM9rB4PXw5ix8OQu9CfJsJswZoXIOUiG5RYPKlFbKliEYU2dHWSsyZgzz2bo95WhfKxQaZtBdcKycOem0"
"5qEoGIrhjEBrSvw5t6EfACDPQKIY8vGedUEqh2iZf5Xx7wArWAmBYY3gEheTAlaiJliLxJnUdUciq1kO4A0zPjYHhv-agS5ocajiHM4PHk9zCpWwmOSfZq9AFmQa18gkyFSgIla7VDDCIGDOS4MHk7"
"yjFDWdOPMoZVBeoiJqWxpqSxcWchIU20cCbydd9GB4WhGs3xuSSKgZQYLRJhTwhEqMrcy87+5ETRyykbMsSgHJfF+WxSEsMk-vRrkjJFD9KfpYLwslqcQa04mPSShqD8aTaLOpwzJBFpH0XEMF71GD"
"KGVsjxBKFRmFF+TLKKcLSUL6d0G-GAZFjQHsPs-QgGMaUvGZ+NLRefi0Z7D-dy5u4YSN5Juz3--m8esiE5PjebLkg-w54abgtKil4EQ0K6+lukYVKuTIb55ZlrV70uHgX0ma5PtqNlQI84aT2f-iyY"
"Wfdw-zCd8ZTTrBdGd-9PgAYbyfApmnbUrw3r7X--+AAZRXqw++tgtDJRWId63VtE+azCpFg+dVeHPPljYByUwBQT38JjQnbRzrtAAMVdre4--hh+is6VnAzfhYbbY4P0vUf3NpObTkwpv+atyXTT-I"
"7Ixv8+mnauAvETF9605x7X4eUvHEpPwQ9w6XikG8vZ+B-Hz4uViwMFrBWThvxNLtnfKEpySfN+DbS0nxZvSmdAvNGWgE8KjRI-+-q52bhvLZ0NxVZMGzEpzTEhJy3yzrz4iiq9Y7xqc90---LzzMYd"
"jescXjnj91-ZjQrFf-4bfQusx-gxCMsGXtBUcT4mmOvKVP4OIpM1O6g6OjdRh8OxroT+t0uzBtcPF+6YSriYp8igSLE2+CFTEXDuSwcrTDTzIEh3aCqWRNCextI8zQtlRAK7iMYzPkizVPTNhNX7-b"
"Jh3v9dLRyoXNy9kAObHgn1so7kfDel7EarcPqzbehKPg4ebCiZ82V4ZJAH06p0nGVtgZ6dO+8h4-C-1Sb9tL9yO259Gz257gMfxxckmgRyoJ9P1eLgRCz7h2ii1BMl9PCJKxT0MBz65u8+eG0OTp8q"
"RlnGBvrUrHLSg+3FYs8CglDVNM--jcT9ahnLuLh7pi7aLIMCw2779DLF5FYPlq8oIpNR-0b4yMYv1p2ZTRJxOelRiV8jftotubFKh8bfSdghHByYsMPX19iKJaMxUDHlwFjwEELAiI0VTX-+JH24hm"
"mtCiE3Bgoc0Q2G8I0wQGvoSrKp8--G5kyAE2lL08W5TwL6Sb3pIubeRwaFaYk6jWjpozIk2gRHZ0p6hmUFMbPwUTpSKYYDPlyKKCxq7XC24onuxbHGPG4ljvFFIMeDEqIVHNxsAYjW0WtsHhGhCQ6w"
"cSxrKXhBckMWTnBwEUPCGlf0EuVf+eCD--xb8fENkXud3eSEHVl3WhNx--6O2FZzW-FXuhIOhLK53oZozEKbQ58igJmZ9jPov23YfJja6FPsOcngqfNzwCqKGNWE0NbP-m0sfNPs8OeEgqFCzSV8SF"
"wBTt6MqxU8yI874ANWjOzLJM1QRnZHN--bHgmJi075GXkf8PK05yPDzMX-9ME+C4vK3qafZI35XoYeMti1bbSjK9P7eP4njs4viixN+23em+tslyF08HVMneftf8OFJxzvyrdVaJP28nsKAYORq5mN"
"M5W88Ifj1I08GoBZBJPQs8MDP2JtoicZ82fhJlJtIq8npU5dZwWKDj1lSyG4EbXiSa3hDYqvLdT9ydopEQRuEsnoxw+WY4Vp-+jsiycFDxHK1kJNbRGKlyXVL0YCroGpQmoAA0spOs5B-xNomqjgOg"
"wL6dtiTcbIgRFJu3PxNiTSCw0gX-5s7PQmEIvJG6QeZ+NwvUVPqZYccVxqu3QI5jbNYo9ALcyNFYfuzejXjzXyrP--ZyY2RvaiIN25goArYCAq4DeqaF+a5xeLkKmDDxft+Lw+bEXCciIQ3tfUGx5R"
"enCA8KG45MBxIdYlB5Zo-Shkx6+bHQqKClstLiQ4JvLPZcvqYgWBHgGY4xXJ7ggUINJDE2T5ckGsZFP4pf5-eoONPqYwIvtgdjKzI2LDCSkQkI-bkxigNA6dKnpQQSgoTkFpOpGJwhE9s0Q8jFQbBm"
"rDSosbYk2pEtDPsGLRMVetNSBl5oA4vNDwlVg7UpIvRxQ-aiC-PiD8I4CRuhnk0CQQAnIDqYLfwICaWLyQ2WyymjYHXkqNk2kUzoDTxx5m0Ingz1FK--nS9MNhFtAgo8xNgsOewkaYeQYWZ0kkjYob"
"8magQUPXwwTJkIt5IxRfShxgqzT0wK-ML3g4i+ygyVSMh9uZ4wMUSH7XGSASaXnlxdrVPD1zveLJwocuPo1FMMqpGGIMgmzJQQIi4YmgmtjFuz2aETiCu-+T5NDxWpcQDhiElAMXguy-oYEtQrXfiS"
"Ng48wnaCYuWH-pQjkXQoMLYYrOXuZuIy6AZbcbH-m02FUuYhU4tsQFv1243Q5fnqGcGGJm4-f60bZ0grRYpYJUYMhfYRReYrVfh-7mfyUFg4xdICazEvsXXcOg7zeESgmWpJbxOOaeSyTkyd+Sgvcs"
"P+36oL59LJ1InF4iKfDQWUoL1MdF1Xy0JeMW61WOaS5Wq9jFR+NptvMMsRO+sfH-OZaLPny2WPswMvrpaLPREFukWLhl3I3v45AscJ-R2+ilKTMCKCLj35FntC9I2iDBqJOdBktBBcn-LmpLWbDgws"
"rrKvNMjAptjMm466UmzmM1yvI-UaEFsBpkQ208WiwH87CwmhQjqsg0YKuueVwmcxulII2wNRiZgxgBmJD0HQArqck--neHlzUkVSHKpsJt2mq40se3yuqvrc3Ka9CWpwjFLNOgVRZtMpMwBLg5UNXh"
"8JDICkQgO3mHpP-rcRBttVDH0pWYlIL2dJKUkdBul39Bnfb23-6-jnvU8U8x4WH3D2amo+8p4lwnP6TqEkNEp1Y1TaYkrYc+imbm+t7YtlqfCUTY5lrnkAxXPGk83B4Q9M3McI0kR+CVls7v-y2wAj"
"RH4n+ti6jJa6ywCHk1LwvqmxRwqbKBaygzFbUfF9zYbXYXHkVn1OiJcAx8fEceREinANpBaBkx-iQN2qgoBuaipBnDV39C3rXA1rH1F5mh4ymqEsdX+BPwajI4DQ0AK0tsf+JAZqB35Kx-+ZfNwaym"
"WdPPKiU7HcF4fp4JMrFyj-IoIzyiGdEj8Jkz6EbKqLZtUG+8kP7P0i-eGnko8nieO+3sP1OQ29b5TbJ4MTIMoL52WTHJCPw0J89Be7cfAlV-ayhzKjhXLQMMqI2EWxUBoeM8gUUIamDG6Gsq0GWlf1"
"aX9ngOVlkVcj4CQFxXROIUUKy0WfOUvaN70DMSk11m0CoNex+kyWjbAvmScFQT2iC4S5e2Yd7lHBKiKoKAMHms96-Qfa-P2UXnsBw9AdtgGOY26nM2ZdU-GJ5pxvJ5J0vw1KoFP2yjWQEWh3n9HRxF"
"-Kn7lKagDRWEFEbq105WNRAEli8TDOkNr57SHu3Azv-ixlOlgIjGVJy2GypbfaMYaaGXFdc5OCNeLKxLQIIjJiNO24+YX1kXyWSx+Jb+-GsEsROEYbl6r-LyWhBem4gaxHyEdvcvPHu4UOZQD9ZiPh"
"VH-6V9AyvAA7NIM2iOSXFbZrh3U5B8s0GHnsO9ATlFMjzh8eMA4baoMBafBIK6I8FkD4QEmSV8NHM-AHFOjhlkYu+Y6Nhc3-4KqDly368p6OUmlAnEH2M7K0eANQxri54mTisRzzDkpKJliOiccesQ"
"YZNqmdPjWxrBpxCXQR3GQReZA6FJiA8akAEE9defzeHdQR8nYhJa6hkMEkK01Dz6MyIWFsLgmDbYLYLUXwXi0S3-8Ort1BKgSMcVnDMemyGlNmeaNRk0vewRX-uaFCvHsZQ4lZSaLUNzyDmtMlpk+Q"
"ikxiIOI9J-x-UbO+u8P6ayAPRsFAVnE1TSXMNSAf46O+PVdL-Lt83SLrMaGuuPsEiXYN68khN3jJ5IQcOVSAJZPB7gyZH0dVxsA21COEoABnjOD-7UEG5BlRNnOoRKz5yEYEfloqOwdb+Y-wZKOZMD"
"BCaRIgOAcvZ3l1tQ4fKJAoMbkp7jm109ucgB1j7xqtpnk+WZWdjMS5fBuEHsR+goBh3Zb09NKRBoQ4Z7RJ-MrQq0eV3MdAHnwkrKFIjJ+LbJxg3BQ9FBBUjHIUmSC4tYX-+TxN6EgLoQf1lYTg0Ook"
"acnZHr6EcDl0P-mS7AOFw+4Fi2jtVVUUYo3HNBQaOOGkoaCgT-JbWrW4KbTdleHauDjlUVM2FEBxUD4sZ8FiPmWX-G-3qP+9jsRX1CuenYYmJpJtGGhCuKEFqpTO4eAG0HGo-yMDJnQM5x8diB0uFg"
"kDnlpz8GSDd4ZBQ2TokUSsgjFFFfJOpqH3v5bpQb4V+9SOqCGZhSUlEzPL8DSDsHAEiyuzfSHFRXOaHQ0nxWmGd6BtLxVgmn4SYyY8K+xRWDBZLODk15XjJBnEliAaLlPo-50jTy59nyL5hlrhWNeP"
"cEv26yTNNKLMxCTBVB2sfXxHn5CR--Agq0pBRAHUymygamivsP2DOoSw1IVr4j-+LyaWFHgOHzQZFBAYrjMGaQbTuAdIXAA6gGoiCs94nv-f5azZeE0w2dHRiakvZiA-9HZNdye-yc58qJ--W+hDf9"
"SouPsQoTdW8YhK12Lm4q0azSRddXkKpQyslgRegSvVittnYDbXlDdUCrrOYxpYoI8s5eI8THwWXkCxgA4+mbUmVtfyGcNMGX+JHT1IofHYAu3a69LjBeew0IyQICRPcc1WdHp8NGaZZ4FZMVkjvGEg"
"ClC9WKoQjpROkNXt5loEgaRzJocbjUV--Oo34oqXhYqO6BYjLOFLTH-uYSTBDhtfHOqZwzyjjfAqdRb--PwunJQF1AM6qezNC0z2BFo9w6caYbKPON4tKxkxOD4pONVqQe4kJDO5rqqAkscKQxxsaP"
"3Gxhp+ckQPwmeLyoqAYMORgG3AVVb50R4qK+RZf+h-4VJsbTlMGkA4bI1y0fXYOE88AG2W4cRiuFQhEmWyZm8wsHMAuC1+WxEEtnnAD-kews3RpB3Bs4IwOCOfy+HLItgU-ABXFHxP47sQkAWHwpG2"
"FCQtxrnbXt2sh3QtZAJCdeyTbiR0QTJ2wrVLuzipbAM+KYBB7LkWdCU0kWXSYjGdFqwW5vh7XDgnX8eN660-l9GumU8bt2VsKtDmIqIOmA-8CpTqzazB6Ai+63Lwjj-hyn57gmf7uE6Wj4UyWnkWON"
"TcVmvkB2Dj1dkcVs4bE8IKjXzOcmEIBleh+A4hMs1nWb38etrIDPxwlcPtNaegcphzXlOGEmCF5ILtW+dNtFIxQD+etPbz39PJQLWID1prowtNEOCmScyaSb057S0EQ5WzIs66GhkP4-NduWpp1A+F"
"H-OShbJazUwpdV-FJUspN5SCJAmGGvjw24OU63oTcoLSfiW3gK7ESBs1KQ9uFg5oNNSjQAR4KQuMhEKsDu6oxlsBz4aN0EfrGLxd9oU42okn4IHcRwn8fWdvPLFBkM+Lj8RhP5Xa7ICjBc+ClsR9xw"
"FpsGNBU-DixA5w+hYI7XczVwQ3kz-obCZ-zfm965S9WaYSU8RkV2e4JQY-ZraJJsw7Rf6ZKxxDPjckcA1WFPbAxBcKV8hr-Vx3KAy8IbYQsFe8IFjnYDw3AE14C2l7buZig2UVXny37j4f2Mx07e5A"
"comlyu5xSHYTE1tOPrTDntc95KELL096gXoq1O46evy7+EyqkKQY4KUjMQ4Mrwb7-BDzaifgkBLDxFlAPNSTC3+nI9gwqo7hTlRhNlko4TZc3L47m44pyGKmmxkA-lthSLE-UpEmapOldefvJXhmZw"
"+M9KVPx1VFjxWgJlvWmrt1IhCgGOZM7zGfyvG8CWpV0PKOMc0IZDTRLjC9+ZoxELjJ-UJHgafnxseJn55r9zO8TQ0ZgRJtGDRyu2FjcWX-bnVlSvFuwP-rAMCsg1UKKo4x+NiHkh+nNdBy--4pxvg1"
"NQHTB243uagJAHm-hOkMtS10BnpPXMP+DgLkcs+aNe3IbG7u-+-3g2jBG+m17o88wXMs2VLi8VR3EY9b4EbVsHsBAEzEy+E+PEK65ukYDwopLoRyr-BN5WCtecYvCEMIh-CWXbnJl-1c81XEIcx2WA"
"2W0N0XGH8nB5uUjERYEmjgywbmh8My7vPQmSiOdhodAr1jPR-Abk67G9AfoFd8ghLGbz405JyyjMPgkzjv5fgbJlFh3KI3wAh7FfqYHBZH8uVbp0EFGxRA3dEUkAmRZ8ll-iw9eriw1s+oLxRMkt5I"
"xDD-vVLYBex7CDEG4eEV9mEqAk5ekTiSq4Vh2nH86I-8WYlUROei6r5mqUGpWT77cFS56YGDBhIfOD70CR8k0+PQGedx--x-LCp0oN5z2+UaKqzI148aR2CSOFr3d6QUm0YACWHJVhXlXhCI9UpiJQ"
"gMDKzkl-mpUVSTINjaNXGS38FVGHUPMlvVLGHV7JFcVmaPm1GGOxOfsVkcDhhM0ZCAQfNU2arLvHINM05WAGOD2kYSD47haR+sLtwyHeWVhcr9KSqC1AeZHBVFOfxvR5hmfLMXAO+MI4pJx8lm-vYN"
"OdnpSHjEwuoFZaoXJp9Za-wIfEi5kQ+k5LGKgRDiGbpVwB04eYiJRG7BKbl3WnC83SHSG4AUw9l6LFsAGEliTlKaKyX-P1giAlY-114UlxUMcpEj6C-Nha8aE8Qi+pZFfDv--Y+MQVIVITyrYqWsNH"
"OlsLI2R+0jHtTChy4seRUwSmjEPOZmh2UuQOKGjjGPwpgL-msoSmF5AthptJAJIjGPHEG-wY2STY1EC305bFnbzRG0vqePCQ0aXhliw2TMchbTWEqec+c2ijtXT5JDZRnZjisvBhVW8Yr1OUnMA7E8"
"6GPA6hI4MIKak-hcSyHjRk-POni428dU9RR-n1yEBDUz+uKOaQriLJ8sbuI--2LDCog5AtSVUodTq7wXApOjFjiKFnDVcajBMz-Kx0YzpAYDCXGcdtvLZkSFwAN-LWsO5jvJq5JdJlvPVCfJppIpSH"
"XSL-D2lDlSXbQX1LY6hK-9ToiE-YC2OTnBAye3sKGl1LIfNVRmN8i86GPyYvk0x0w2j+zhJIO-eRx8zIQg9EB-4oyYuKngVlZLCGwyQwGUbG5ULVHF0jGDNtSYQmVjLw237-kwLSrmlyAImSM9YU1h"
"7D6ZlrEniWUk+jrhmIDoNed1IzdFYKL1ktSDS2HKVAsGIPEhyqL-idi0oZMfybyC2Dgm4iE+Kpf2qJCFjs9RyBANTD3F8mKTMRF--HmNaYDrCyaU2TmDcaIJyiRqZLNwR9ZDpTq+jJ+zkHxOMA4DQA"
"ZY6c915UAAGCg8chVMaLq-hUFtPnfNYATzYeMMREaojP1cBA1Zz-ewXzrFLuw3Q3ib8aCGJ8emnzU9wLvzRGDUGbi8pIWNGV5JiGIhkJJtW83DQTwqysiBx1gVKId-wStYIm7kTUHAB6wfYCekp2bK"
"ySgUnpAXRVFNEnz22Kxfh8idIpXxSGYSpJXuOessve5iK1irt8c2DHcsxVDzmbbwbTSJyCDBGpxwHZjGQrAmGTJbCf6X+HzIte3HwLqm45UxAR0HcTP1YhOBKQlC+JNKyPjqJQck2S--0uD2aQCKOF"
"YiSv41R4IamRUsYmLO5yK9StFk83G-iThoNJAx+c4ymVmvFXYcyTCN0w9jCktyKDwUqu+sxguLJwgpAfRNIENx-Bg7gD8mwN-Jit-jEGRJCnc6wwY6Gx8KgTz44pMOEMDYihZDBiwp57HMrLg1E0JU"
"ppR3-Z1kaYWEv+EPpA1PQgqQ+GNYpxfMmDGlN64cTFRRfeVUIBSwHTFVvF4Nn4pDYClyBjAEOSEz0licYM1EF4nBHnx-JNHUNNk1dCKmg6JXSeUnzkz3ZKqCHQybIkeStf5nUzHkYtbwqrCTVUmiCW"
"HmGPNhGhUS2seQ8s48nx-QLODS8b2QbzIvsaunm8NgISCOLXm66JUbGua69JmIpMhEuccMLgYt6+277Na5YuycEBgD3BAbGWLjoPnHcQnnKdlvuAKrRdNktRgV0lnqi56sAJgPVxXW+EwoVuirSNbP"
"kFtQP0Dm3HQaFYyrpSPj7NLBDmJYJ+D5jawYHA2kcYV+cfApSyKOyJr2DPma6BKOCAtJSEglTuDlrUqfJNycB8v6LcTWEnA3QUsLFikbRpjJwEakOlCc1MWRNT6C8VZzktuQ4loQ4BoZfYcShKpFEK"
"MZ8dylytJQZzKYZkFPfyMvvhP8no+Gn4sPw455+DmuiqI+zhM7CsoALIsGugw18t06wzXgdqaU9Ph+DJwdPNSDSAi0rLmsDBb84nIgoFNiEPUI51S55njwM7pOjOeCYNvK2+2Lz9Hvrwy2eoBeo0t4"
"vqIPPZjVDasdWTspytQqywbFjAi6P9LAbXSfow1ZW1JODxzmbyGfpq+XbTI3aLHE9DjNiMJrosVov7HusbKVWNzhqCgYwCjppx3ACEHlDrlpTmopQLrDiaEY5ZvQ1tRtMPXw2ZzTm80m8y0YN5GRnj"
"48pfjlzRsAHx2OhLr-3-ktQgzlJ4cx7eoI8Exg4Y4Oney0MnGgbbYGX+nlQUdEUYweOgSDP+Xx5EZPwe9nZ6O-KLHXZblVifBvDKDDop2aiH1Vf1xHqTjcIN4OS3t-Xl5BUuKYMC25g3hC0STfGMWp"
"rrAV9LV1kDmeRaLeK377kh0hnxm2s+SnOIJE54BZS+ymzEbmoey8Z2gB+EmF0tVtjkuky7E13eC9W4w9F8mqEEIlQg3XXh7Juk1MCGoVflWFZHQM7syxcZIyh-O9d3aCn7esB0kOAlrEHULlhOI5xD"
"G4KZdw8w3WOwPYEs8cm7dD1CsO8CodNdSGUQriTGtEb1hDaKSpmhi9UUHNGCwMZSKs1AdvBeNQCtAyZFjOVkbmtPSJCPyiRVqd7Rhh1gqEbZhg85Q-yt7uoc-pNuRFa8ADkPJ4euz9rDGRzFFA1TqI"
"fVsgmMuYMZB51dz5-Ak+kqi1Axq3HLPYro71fANotLTFOAS1M6j9efFOaabccQWhPqw3FdSChFoR8gHySveVMVCL38l23ZJ9iwZBhbUA6r6-Hr0WsWfBy2NjtnCi002MHYQI2wAstXxoEUgogM5Ozt"
"zdoDyjHtZFPaD5yd4+YWDu4QwV3wR4U2LQ3gNyAlrVsFGD2ANs4tMcgey7GweV6DhloSm5TAPb5IRr-8KXMSm3rBuQhBrhFsKJk+Fw3ptMU6lYjphW0bn1FppcoHKKiYsfZHodKCmxPCRTMQKPRL7l"
"f5W5kgUqzWwYjXLC4F5R2Vnl0TESSjoeEhp3MIeK0SIHDh2+1jNykwIKAXArSNKkOqQwAA0LJ0UqdZHIEHI6snoYd8hjpWY5wcGOrN1EsWAGoQygI5A11DnAeko5jvKgNwqxwigGq5V5+fxY8JWKPl"
"W06zrdCOlKdKdDcCdlE4LTyomdjHReqGLbGxPSSu5AJCLIoHmNikH0C8NPZFbEBT55J5SuhKbOgYwcpdISSKs4CUmcmB0gMKcLFw0okGI9Y+N0-8rQgmzg1TJMovNGNoeoBq-QOtks7WMVBkmYY0Qx"
"2BWllUzDmAuSljoRTlwtAqkUxMkXzn6H+Rp94nfp9esBnCw0GW8XMaHIy0+Qw8xCxTQ4PwewmDxufYDfGg8qJjyNxbTxN6Te7RHqCMYBmK6WPNjLk2bnQfI3EoDcBlGo5bFS47gpeCJenAKBTli72G"
"JypyOk5Tw2MT7FEyQWikc09GVw+dMThL5t4xMrc2cgp-NOqViECBS1TlfOU8lkC1QsU0uxUIFHy4z+rUgGBDleTsKgAtw8ZLllDRM8DekTjLydXlDAAsrml1xsnz2VH8ADUqKI+FhqJcL4AMZnfqZN"
"SYT4J8oTZkaW3jhlsbG6nNoA78lEKoLHM8FX1iZjFTJGhjbKeUzmnjRcpRAzTUgFqPhf4vLzx+TN86CeVlQpAQ1apo-Q3ikhCWD1goHjonFHkwebPB-LqsOMiQK4IYzwWBcYQnfAkCc1CqAEYFQlY2"
"5H8rPywpTodBxwqIJkuUZg2lmbcyAK0S4J3+VQQlbjvCaAvuzTYtZZNE8+9F1vSkkKb5m3W9C1nR7b781o2c2MDuyU27HKVDQbHZ7STM3GqQ3+xEkha2CbS+Pqra4Xm81CyorKhDgP0R8RBYHGoCka"
"VUgSmE4KYldOg5QwuB5AWyloIeZ4IkXo-5cKdIzLg4+dfdnCfTdcyS1esea4Z52EgoiVzTOguIl4cUayCcO9y05N5Ry1KwzCRGCxRgx-p-5HQul8eRtykZkkCVJATp7g+XzicQLWLW0VJGqu6NIktm"
"qM+F2ujBqyi4+KXdLHw3ljM4Bhr2QmBEdBG0Z+Hx7NW4Eg2EVAcRhpgEA6SNhAakQ2hnUu9xSVqeiKHZfWboTfr1Q6ClyTxOv4v-TnnQD414d68alBKLcoLib0rBHVULhzy+IBjJicGUtuBaFOHK0A"
"NPCBcdyM1kmgFXAWf8m2uyKYD6QnEQWHaoyiswjzyi0yUFL7c9pCC47ZQ7SWhBh-aVx2H-FqWvfTbwgycZUCC4RJJOpO2iNQN8SwdGgeOZfBxmPSM1dMfeNc8WnKCd5-FzEehBCtCX56L-lc7RVaGR"
"twV8geREpcE4iB4EjghpVpq+q4SUDcO8ErBtr4INxM52IiKlZiuC0Qtu802JiIT-8edfB0EMvnQLduwI5Y-xYJdoQu+zS6yT6OBlo-YLIVoyAI2atHhr6NFq9wBAiYrnjmVdQ2opr-yI04P9fIefaF"
"xsUbq3GJjckDxXAYoBvwj8UmwdIwGytqWBMhroNyesqWynInIi6AeokDTHDZPHFQF4V4Obxcm0hApKg1xw71DyRchsyAjpY7VYyQutxur77drBsl5c0gYE0KLrGXITx9pkNMRgtVecfMfmb4zwjK6t"
"JxMUgXgS66LxmMQyx7l+DYQl2OIRMt-wKT+Lxukwr1OjQRT2j4CEfi4yn7Xk+wCAR2JXd4uktWRJQpezihmNE9ahCXdU+hJ7RnVW0+XHtPj08ZHM32TWJ2YAgGpDdaHrsjQcVPQjONizgojoL4m2UK"
"TbK7SdFsKNZD5xzPp5zFHufGK4yAq8mYJ6X166dDZWObOZlhY0jVzUc9SP68JOlrwzKWx0flxFEVo7QZfweHqILfxScAEyAePRLsX4AyIvADYXC4WGqgppYyfA8dB2KVoA-zeEeKZYBRaLlOv2Qjt6"
"OoAl1TFhAMyCsLmNYGwVvylue0WU8DSflXyPZMzrYTC3wd7TI3KHDGyhWZ4WnOktmQSQ27aRf8TWiWMi-ACoSeHMEvICY6Pw9qeJuWWBaKCGgxLZIfJq0IyJQZtqds4w8yqLMZDaKzeSBUqaIoYDMM"
"8OJAxpSmc0srmseolsVEHigx3mXvSOlUSSJIVS2Bx0JLmp-mhsadjozJWppIlQ4MS0mxPtWx0vnUhuNjYi50nH5vGOnFPYjIM8Fh5oSumcCFSC3--lEb9Ry+Kg9DYT904TECapJuYxGKjBagJKzAuc"
"BtG2W3yzDOpGDR1sjNsBwTyFxeXW4rDKGVgDKFkUrEQkg8E1lRBH+oy0H5bTUng6rVwwa+avJ5jo8MU+FVwJmlaERxSH5m1nCBtFtKAZcSv8WT0EXf1cilg23qAEzv93BU+lggJ4cBnQJYnyFu0WAk"
"VCkUzqzbj2pXghY3bUopRfQOAOSZtVYYeYJCW5sqHNZJNoxXNyKC4tIT4VtjCqtuwgHwtkGi10WZzSeTHBtcXgw7qO0r8R-IIWFvLpGgX4NI3CuQk4Ej5p-jpUbNUU5S15ExTUheaIHs7cl6IdHzAk"
"8WS2yrYtG7TzyQcIFOKd8REZRKcBM3wVgTCQQJIynmmJo23Dfzo2cghsNJabKX0kLas1de3hkiaV2xU82pMw6JFEnx5nYNO7ngCQDqmbC9Fn--8Ua1siVjXN4gmk0vsTuGAMQYNtFaDD-xJmgQX6Nz"
"kUt0BBPQKfwep7FYrJJCa1w+rZJzKcMaO05ENLxWTUw6OwjDVdFkkGUh6hVDg00A5vBYqHYp4kJgIka7eAy3XDwjpFjEocuNTLDpMdCuMDB0EVOgH1kmYimjzQLShaKNXPOhIBN8PBI41WQzSq50A5"
"tTpKJw4TyvYSs0WGUCqkiZGDpEcOClAStoq1lyVZwCZ8Oj5WC1IQ6RvjMQw1cZJHIU9AYRFEVkBKv0uaIEGSUkpkIaUjJh+hd4kzXuKYrBBQQwWo0iqnhR6BdtBfnc4IUHHTOxOSxuKdSvbt5WToFk"
"FSUOxY3AAWcSsg9dN-xM-tgAVDFwg6wgD78E3kXNzjC54C+bkpL7pth88IgAFWHN6cxvVMiGnmmOughnH6iNpAVOFPKki4ABhUcJFoNAJixaApory+0jkFjCRR6PHtQjwuxN2dmmwUqShnynMg2UAu"
"5MQXKvq-SjJot8zBCyKmLwQmV-5gCUKxUkcVU78G9uFgt4swUmgHRgLoSAsUtbLKjErmzRalVMQBqnTkjeIFFZa1IGFwYCQOFoakiKutC9QUyTC0Ctoq2cJJwyZc5Vu9cKpBMAEvVgTnDKMKfilmwP"
"+hEtgj+AZONxmrqskOJnavA5ykOLluFfoi-EiArq+qvI-xOXlCbk-jQIXbNkIAJN-ha-Y5BmmcPHZRkpplc8FXK60aI4Ok5UU3DhhKjTPWsFbSKZNjx64adWoMGzekHKjnjLc8aYeq0SRwoDb4+rL2"
"JECFHun4C79yaoI8lqJpfs2DaMkmZqM4UPV8OQbIvkeJXzokeMHfp8xqXEIqMpCmFpRlTPBTdRqPfx8WNUC+pBSTKXaOOSxcwqzRQRGRIMlyZsUdrBZIdrxaQ4lBmMUukLCCrbkXNBq4daI85ASmSU"
"XisbH93B2qYLhFpBZqyAnabaRYsTxjWB-R2BYT6nHNFlNBo3gstQK6UpQVy6OqX6cAnYgS6onWfhf5G9WQ9GpoVQjbNkYeKFvLPL46BQOBcGeWUGudqiLgbkQAncx-LiGrA-MkM98fDqOKYkWBjMiS"
"SFEKpTbVOlI6oJHrhTjqtBsJQaCwQRMnlQCpkQRse3q4kjASMh1m4P+bj2TyEsRjBONU8ORFCvi4JralKFoQt6TY1Cx0qMDpuNML4SAM2VQUi68xVO8+Q1RwnCFlGjW1F0HPJnvoS2BYnhNYDjF2nO"
"kjjlkWmlEVdS1niResDw0Lik8NJSVMcK4wuVm4HE+SgKISuAOTpPbNjpqBYJtk19vJChGVwTLTIngQBd5HFyTe0kjK+L1+xCFuTXGK+519z-I6G4iVqulUooJpAB17WkR8eYHgDbbiew4IUm4GYVHz"
"u16ghp5LgUWKhjwRAom28JSUothZBwBY8eXrXZUFOEnluHEKM+HoMVOLkPy5ZcgyDqJno5s-x9nKT5CLNzeAIB0K7HYinoIy6ATbkTME-ZstLbFxc6vmTdvEtoKO67VDtOCOgn1LFQSnA4MdGKEaeM"
"YzGrEgdzCeJwgT3FIXmAG-zWJEDmqAhRyL4sOUBQJ4fhlWJZ1-oBhgBDzmogoTdJYiagY2cduwzcwJECJgJxRbIRlwdXottacy2uyamcZvYor2FGnINaYBZZEzCGMPxaBVFsHyXQ5Zz-H4PCX4tbIm"
"YgyD4QwfR3VnjwwEiHNc7pM8XqtaONMwlGwFYOO5MO4OjRTKKqWqSW+7BwjwmveBQHwqCtKgzYs2COMp7KnGCyWExM+CgA2m7g6uHDVOttXzdxSx0PlDyunaLMFDoEQJhS4OISez9OwpTFK2vlsWp0"
"thBqMJtoQbnwcO0hksozb39iuZIFod6lYYdDIUscc1x7JLADFLa7waCun+dN0PJxskIuE05JL7yZj17LHloEPg5LGTmE7jbAg3wMrojoZRaCBY9ZKMqrAEcl5Z50flt8r6u460cV0DJz6jFpwQ3EMU"
"JNk1Hicfh9+1PbesdGIvj9b-G2toJZt1qE4DKPH021knutFNRBOMzM4yCymnEGio6pHJ6WCx4IE6IJwslNwpyYgx6y6BD0B0dlWm5FiUYkTCw4+K2pJpHSiQc-s-iWlZEJWDIO5I0q5CVn2gbPIl8y"
"2oBbFM2PkZdz-8YMQezNUIqhWTcfDgoOu9u1sF0hW2ZWPiAsPIJoGtoUQEGldEVpXgXBPSvL2EaUiRbGD+HkoMMcfyraT045tABzOF6wBPFod2rNnQRUU046moMsNi0jGPlsencHlR-txxME2qoQ1r"
"iHLiNwo72axqENpGY5FhQybvJ0CcivjDxI5I3N+UQI7nkpSVEBP4cPnEYluzVhcUBQL+p0NpP4s8vLNZDHrExeatY6GEALcWHl4LclKM9onJiKbrUFM9VHCogKqRmWZSTZjyJaHXGxQnHorQldSYgs"
"xEjpCWZ6E4HgWUGcXe0oVhnCR0TIg22XvSDmiA08WyhG-sWknJzIzdFacExrLcVaLIC5o+MUyCNHNHXszVhqQNJrQJoNbki+FLJ5zyjRwlLQFi7FjC027aQpx+sJk2mmjFT51HwYAKoCkoRFto6i0z"
"dcRXvwB+fYQcHQmVagGs0RId7YzyKjfE-BrCyQJJNGCJrA4xwOxC8uAimU+chcHX2wSlkkDgdRaP+JGZKGs1acuRgPXDRAWJtLP1IN6IdRT+UeR99Q1nNHglmCBS57XhIkY8NzWcewYOkVzSpiNdS0"
"CSGEY9OLawSqCGBfWvyGymlyxFURKUM6TJ6EWoNwmvJDy8mEC1GjaxYxE8eppIkgmcuSML-gUx125BwQ+5Sr0FC6nCzZjci3tYrexytDFvzkkAUveELJT7cVWonaRYmMX75hdswBmcVml2pTCBx0wT"
"Iqnk4mwNKbwBYg9AjATRZKORbJHEl4mLnpDwhz+3LnwJbJKKfZMWozZGfDzjAGunmT0uAj35otdsXMPfTi4fE5+No1QNMLiB+Me-x93TQKEJRw0DdEgy0kEWVvS00esT0REU0ZnuT3CYZV14sHk225"
"ALVSQb0lEab4HOM8gguxZxAcXFjNWv-95CpiRKGaQLMlMSlAeBWw0sGHvibcLIv4jaiYULh1h0tCTaUsm3UWcYDDsL34dkV+bZLwicAoQ2OYCBK15GGESXChqmIaI4KiX07hJPBdubCFk44CuxIocg"
"HGHE+KQGUoBPFPwoPBz4sVBrjt8cmph1doVOMEKEUcLmoxleIQcMblczj6msUN1kIHWQRHjph7koUsm2g3x7JoBUwzNR05hVYgVVM6udxENQHrOHrXpKRMKYSJsuf-j9HiHaU7lQqNVNFQQKLqLP3K"
"Zy0sJRmaLFYCdxg1FD5lGNzLrhRi8ZP3ZjVN49lMTK5EVUgh5-nTka7VlEKN1AlKIMx4rPS0kUHUhuEJm0A1xKqB5rD-y4QHFqIa6JZkeuUTzVhKYuPe8+QGgfk+XQiQ0HJhf4UBVugp4CqNVdSMj7"
"AWvjs5TTLUMCC6VLaC6tYLwVnMIsMfKTU6WJZ16glaiRBvM-TkBBo+lVNl1tCVdCpwxhhNyRiaWLM8tJnycK5mW-BQhgBEHNaHKcpxGFyliCHaYf7V5IDftbhlZWu1LVy22j2Tg8lMRFRV4OhWGrEc"
"AeC3mt-ld7gjcmDkZYjjhBVccm6iX2tRLqjSynfFCyCnuBKo3gy5nQutWIkZYbUnGnn6s5wjc4QnNLEIlpVNLuVohu5NIItwjHC6A9LXwGwTrHZQO8cHxjMtfv4lBOy2TxgbBozh6Kow0YAUtPjxTx"
"D8XIUdCDQnx+DE2MUFdMgQyJwKB3BDX7LVEYmXQUAx23wxSTVD4bRyjySADWkz-34pUlERuCkQsFo4VAMWlBdssaIISljUc8UCSrKJeSUFUMSMEVQyObpfIQhQZCCCteH5iEk8NOgwWuBedCUxs7MM"
"7HvMnGnE08bRh9BEtF0nlc3gGUyThCNajh-4-T2FbFhMSpmGjiqiI8rWSunPJxopZxfquESXGlkEVLC5nTEsPHdq+wihgEBsJ2RAAcTEi54DHTSA48csT7EaXSjSJ5dmQ9NUT0wf8uTjIi6Au7hsdT"
"0FqBrK6HjjWiEiC4Q1O4stTVQqfwJFKM92A0ZxWVLPZMXCr4ZNNPEEZkUyEVZVM80c18qkhnAAysBNN6uZYWMw8EO+koAjAq9rmhIYvjx+Hj0pZmMP5KOEBdTQu8+dClkSdNjIRhqjMUTh5ukS0paO"
"glK5Rii9gSZIjxdL5zcOOhfLQqJ8zeVgtuzbQlM7GE7gcNNHnPC4iWkRMMDI--8ep-kcbiKurbo20MLScdOGyVlheDGBD8y+38tnFE9oWB56fkUSazaZ+CgCIiHcPKNqtLf+fbkxA0sWUgRouTGo40"
"KbjxQtNrw886nFULJqg5q2pE9UPJH7LUmNNsJtMGyBci1POJlWgVVUlL6kYg1fvS+1BzrLBZGDI1J6PHSkgVdqSw94QczBR7O36yoLBQ92LDbE+Cw9xIOEV44Ux0OWJlpYKVGqondl4IlvjSyQOwnS"
"UMudSgWQFrOYqelOE0RJV+FR2gwE+XTxMc+XBYTGYLBUqLxJDbMOxjv4csyMMVLgJOPgHDRqxJwD0Obm2upYGKULEENKjzv8bY4alZxsKbKRBKIgsviazW5MgpLyMlnxCyQ0GdnFhEVUgD8S6xLI3G"
"PK+KmJeRYtpl+acC3hpAhbjMaNM06syKGGkuVIQGalgoOlnfuVkdRD3yQu-VY+IZS0agaaZKNkxDji8mKeI4OXi2S2I9TJ1YehMkK+fHGTieJwwdMWq9BEzBuRiJJXkZ81gFR9QMMCc6WTVcAYAykl"
"dLZ5fKhj1E-TgR0GKsXCO4Bc15QGsyM7Nl3IQWqSoOAknmkUknjNvSSrcAFtD7QkKAjMYQUtBelktgm7-IaEOLdMfSzmVaqcG4k0pWALgUWtR6mQHB1nYTEjET-8WAsK2HjXIcBAMnT7P4mgp9iUgx"
"A1taoFQW+oYyCHm7ccMg4bRpE5njKU1ER6eNgI8QMZk5KoaMCBu5OuxIQ6NJidriWEY8jAg5LJjzkFNBCwpYjmLcg2JyMEDlEcbSiEn5IqYZ01DN04QuP9ba5tq-GYi1lxqcepaVgRJZw4MLLBVsZB"
"QdjKsOOEP2ZBQlwKk3m1cvlfKRU87FlguvVPBTOaXRIoa2MMhMZFIGzVvgSKw4mDogsc6fYBnVKn8iiHUJytaUaBCUJotM8OzAfCkNoi7uMUIiwtbVvK4-A1rONJXR6yF6Rnq+D86UMBiYx2Nxf-8t"
"rxGebj3-ujrKRqlIboer8+FfIO0qakJrlbfnf8wrT24Ydtz5ti-GmdfC41Hb2epfWlfllxIEMSdI35MXdjNPqDjXYnnZkS4tOuuELSEs0qxbse7xo9jog23pFHbDUr+21mcKhk+am-F-8Hu5OPLv-5"
"EnbDVIZtWkMoTtm6+MFj61S-fq4HqBVZtBqDTi2vVFSgXJXC5K1L7-msJOUyI3o2EyB8RfcpCBj7-Hl0IwE2yRqSomhL42tf06tXdgZBaOAFwIonQ4VfxMPfwPtL-5pGkHAnLVD8T7OiNa+DlwyfMn"
"YSfJye3KNit0sQQjzf-8fb6nvx4u3rCeN-5QGIRPqW+PewVM-OdMlP6n1-0IzTPRVt8He+m8WVhBf3OJNzf--Y8KfGIpgRpB5rE3jxanNHFGdjEz63YxO1YMhU5DLBClaqHFsfRoueZqzmmIObLFOp"
"+KLgHG5v9ECVD-9PzcFNG3yLubxAZY8rcGKd5oWntR5+Fcg4NLQ9Zj49HKrUVYGfzwPWWSJ5G3UQz+KxJyKIeBw9FZ5vSEBqLVjOThxSGpQQC3hPVutPPTx79WzyzolZjQCdAN9Zr5Pb2RzvlH-5ut"
"nFLxmcmpLOn5ZcuR18LrGC4vMtcPRDJEGajgcJzP8bh5h21A1ZofJPBsETHT2F9DFMTwJhAiDi5JU1yg0VqyJ3PvN+UUwiJzDTzd2ruEqlNFjcAvE+XOU8anRyqM1BF4YQ7zGKqiwpE+alE6IMLiK2"
"GVzVz8SClK+KnKiBvwRpI5qRdNEtXOVIn1PyPkK0m3Pi4P9aKpxkYoIlEUCrRSdUMZwm0ioNqyxxS1YlED02RLak9TQBgBeTuKAsc2eZpG4ADoQhEYvigUpBFiCCZy722FIouod7xQgtoNDtIODXw9"
"SgDYoDHHvhS6vktBHiW6oLrgPmSkMNsaRlaaGz5tXBahW9d4CETNJtnhaQchQnJxLBcD-H4FRN2oEBVCOKjgREVbyT3cw0WgGLNiONJJadnhzA7g1KHFiOXMrTgwA2ZamVX2i0yNGTK5EtfsI+JamX"
"psZHM4I0RcWmCbSBYQ7jBrKaIwg9SvOU4Riqo6yPwS2xHjigexBVzcS66UPBIfj2duBHRpmhvxPA2h90YHiJduaVuEcWqiBLu9ksQITraJJMiTZ3WkHwtEIlI2lPuYFIrJq4oxiV5YkRVD7pwBEOKW"
"lgcUQBoSD0hMIsZGwZiBYqpO52hlsPfQwYsv5bVWLGnKCNw38nKUBGXxDTr55g3ISInEMWxzUCrR3bXa3TIIFYH6fhOH-icTDZdXO7WIAR0k8hMu1hldaHkV4RVkdNijT7F2kQ9gdrkBtGi4Vjkgix"
"+gAYmTbCcafWSwMFnhb19aqUI0QLPHIMoqw4jDUjRIN40i+lIzJGaQSFj4LUvBbqLklfQFzzEYkuoMmytC8fiToAZ6+Etx516vpexJv4vKFjyho6vSiGAsNXIR0Hhb8Q8TDXIpIAwZp7TlZGsNfspR"
"vAK6SXNNlKcaYxKloagbwrZXACIGT6+-kBgok-X8ZCQWeDnoRvhcE3zpKAnF7hRQFTUUQAxCQEF1zju4pcDCzTOy8dn5UJBQA9i01hMYIkX-B2TSZDRT8JwNP-H1clHqZfn0xwoQ3wnOnZ6-1JcMTK"
"yWJcUwXCZmARGTrMQIbtuFNhVbQu0KS8C4Mf+7Gmj40G+Jow8u3KnY0ylCojkhrRUcSTOlZeVCOIQ89gmzNDdVoWAVWMAD7Iydk1RC6mQrJ4ThaUcJofRqrV6fg53P7kGBEVhaqVRQOZ5BHLQF3MQi"
"ultRiNUABohqKrfcnQ1i4+oz0ULhE8dKKJYYtmDtKWFwkT5Q9BVhlps7+dixZUOTKlMVOYTkpycbfI2dwzhzyR03YATpE1eSBQAM067WLu-mDZUEKZGvgtajOMLmBjS6yRHComT39E2chIwDDxmL-j"
"Y2QkVNO1EK2UYidzJ2ew-HoIlWVos22VKoy7nGwATdgjsnGaNghTQ0y+YVrExKTZCITj0zZZmz97Wnzdqnox6lAQtyV0ysmw6NbuZKAmBjQAUXzVCrGVknAAPRD1M6kbSiUlAGC0XOoiKTz6LDwsaI"
"MZHejJVj-In5gXCAbEEdojcPIH1ejsSEQYFkpk8Nzof+ppRZQHCVGAShHJuJAWhRHEmo9K2XCJ4IE9oNDGJWFd5cDDIjwHDTVxiBY103o3EDDlLJYdUCoEEdqB61gN5ETpm3fwh42fhmJl4rNoWUqV"
"ZmRUEjTIOLgdjMGnLDwyRW1wP8eFsnL+ZnUhVIKAMvM4ekzM+LZkWsBblmhKypYZMMqb8EpgYjchkLrpIt5NWqslhI9KeBEZogTuz0fFo2sSHZmB4epsUElCSBsALxIINCQyQYWEM6LHsR4GtRB4RG"
"RnQI6JWhApIRBzZAEp9GordClQgqnlRNnBukEkFpCNGSd0zKVtGL2rnRk4iYqYgohx5gTcoGp-zkpWFSyCNaoIwwnPLHp0GwYvkG+pgwZlBxKsQQhokgXHLn2ET0yK9awBGpNU89BpB9OLSzTYfQOd"
"+Y3gfxcVNKhypjT19xcpBBLFajL2SdMamUOpoAoYC8RH7fi-4VFbHZmXMggKhEEQGTtVY8mOahXdM-BtCe6k4ryhIrZlUbVZvVSchDRMlOYmJBWlWwVZUPILlPJlNHTryd+AbjCJaFrTWQbKopAqGK"
"Ba4kVcqgi+quTjG8mRR5yaSyYYLCW6SESUjebNozfqUki9Ytaqt3YG1KjWzQS6I9WKZ1BuHmoFbIwJDdEka++cMa8Ktu1JYFEIro3WCmM6KaQaF9BXqs2UeyweUkCkJHUM651RB1XpwzIlLWj81FY+"
"lRCqdYZICXSGDGG6YSTdNbcDvAfjSlUfDMlw5HgffwakgnLXl+IGXC6un5azNkPMyJe92--8m-zla9f1ZVecsDUaVxvF5drhj9uw+jYVzPm9CgtJ6qOLm1PqnQ41hj-jcZ-JL8rgorf881Ko1iyPp8"
"W-A+WcXqBCR5MDU8zShBOYr0lok8zFUwfM-fz5p3PmDw36NkoL0nyKk4-H9lJo3-wVLZl2HB1+raSk2JzRGwH4MCLsZmL2jjePOY0IHFlsFYctzD4Met8GBS6lVZbxfJoQo686Z0XSlNvkF+NjSCrG"
"zt44qF5d+XmYVznW8C54PTS7-RYE5htw-tmQ+xpavjZa076U3-V2uweq4zltEbUyyWWavBzNUFbKMbA6+oFT4s1PObrr-4m-wjedSwYiJnvgEp5RAylXwbChOAp5qFOD8FgaA8OR4c6fo3nOlBCxsR"
"jnFXNgKqFmzz46kEsWLCbjXZ+lDsQ4CIDM7zAQRY8MVH2iUSeNzCY0bopu3QvKesSLkdShNArbUiZByCgcOAaQPvVdWXJuyNH-PmJ9VNKgRJxJyJ5nKQ6uEsllLFiaoZTq5o1MuSQSTARkEmBXkGXM"
"xIBkCkFMkWu5EQCw8cRdKmENHUse1yBgLcmBbZQ4rGK8Zh59RO1q4koCNjiserzmCm4y1MDN0x8ewsEdrhltxNL3aezejS9m-3gMjqdfx-T2iO6RGxNnrf5--+T3ZDOWbr7GPUYTkjRs72-7eNqnTe"
"Fy2KTwnF5hjU3wUYezG-RLqtH18Aj09FjO1dkVjF3Navv1K-Fkz6NNcsTCJCP1tAzQCgweAuhcpY1mFVzO-Lr6m3AxeZHyRTIedtlaxmHa-ZKDz-+inV4ods3r7rufUyJx4cpLVMq503Z2Dm9-vsZA"
"2jfuJcnVEv9HQoNGAeFf--81uDLhA9e-CY7q8MtfaZ-EwhlNDV5L-jETOSbhxuFY3MOd5Hk2ZG74vOYmE4yhTVn86aThc+gp+BT-37niGu-MZqZjM+nlVjxHBhbJGbHVOPy80sLhYaFl7C9-i69xCt"
"258ABTOEUFKxs1r82WXkAs1qbyOURWLnnyNHiagTRsuTBaBgIhYI5vY+CorVaknCJaCIMkymTMo0wpEQGAyWfQRzaKkCvShUzyIhickBIQ8rZyxLER5JfuDZw+WMUUGJnGApzlxRMx5N9hSTWDBWvu"
"ScnO8YoVJkyq51zFFGXcIXd42BNIEwNGSDAbdo80YJHcJP0FUJAF2g8Q+FPzrK7BqziXCAMFcEQURawr9sQQASYrFRVNhCb5Zf5Wcf3JYXBL1grYBwDoofZL0Y3VIO5VLCI24ZSPebVOrhqRKlQ6Au"
"GAQcrtYBpGgqBWXjcL-L1dhMwavOqDDRpqIiJZ0mv1IAEJB22Xqr5lMYuOcQJuPYA41dvw6AyfcwD7kX6qE-qT6AGTRqAwQKdkTpmrAg2wICo0Z6GdOApPMg1zKIii74sKf0FXALoKXRLewKjVLYxB"
"JRb6sUscCQJtfKrqMbAkyGF8CVuT5A9JIBgqFON4DGY+EMPYuDSPkgsyVFC60tmqPAC6RBbUSUXA4ZCIwDBKkSQJl+0P98WgKY6SU259e6BMhrlw2grzUPhUp+1r65fGmCFgdWEkwVBQJCJYZaiMwo"
"7OOOFBksskOV6K+q8VLry94JgXj5f37TkUrmOybPh--6ufIvx8vZMNzIhR3D09z7vtqVyRd7u0qRvA4OlMOd7ITOeh6rwYdSjwIHdwWLXFbUMixcowsKfvrqvjFwxx3+3Q0trQuA698KUxKSeCPxTe"
"LIfsbcJX-wlR8mI93KImAaNT4aBQn+-Ghp69nJ9H-1QMNHkH4wek94rV3MWydhmj7eKlchTRV0I-isP88UijWyulFAh0IJGkTBArURaMRGspS-+IaViadeTnpYE8lfuVsjxl8iR3eDlZePAqSIKxSg"
"p9qRx7kf4ZHrKf3+FlJjcRWTdL4KcfZoU3Zekm8x3dn49aFm1P-CaTV5f-+eFwr7urTcu5FAgHxdvY+b5IllM3gdOtYSwNvGuIL8UxOu1+rKCD-rTeNa8mSdvbp9hV8TUTPIxd+HDjpDqCg8HnyNLY"
"rEgj8OuEthPDBAVbHBiBF6+MLDVPuhHeLDGPUFo9sxRH-gpU482fhd3+mVjzdCJWO6iu2tf5AkfaHn8HFI8iJVghRovw4N-omN1f6VDeXBQQjtYByr1aGjRgBQgDOUlAqX77-IMzNM0C9I0OlFOY-L"
"y8wPVcyUr4A5IpfWrcVCn6JXuFf3cq0AX1FiL0Ph5iBB0uG-yoMZjR0-djNaKmhKO8z6f-+LO4RuXl2QT0oRJSMfU-xfyWsMNvSsmWm+ZLqf-gMK80N-BvfXoCgJT97A7eOZ0tFSQ0+1MivJb+vHh4"
"6yyMRcnoyu5hSoQ7F1MGM8PRHPv8DuxDYm20FJQpVSmOxniYErsU-FLDV-3YEOC-kxOT-tiX1dCNQM5SHZYp8qZT0g4PDkqfQcpzch67srTeShBHqVuVFtjCKuVJyMql4qdc6zqEbHIUpTJujFQazN"
"t8-nTsjcpziv1eO9j57zAALTsIZX1JnFyMXbkfGD-wZmQubMWWTvfntzYCF-Lq9Q2ch0+X7agN0DIwnb3m--5NvMt6L9uRD4FwWgNXufR8+dojbfEiqUH73TvUloPNVX16316Rz0h3-0NjLzbPhboE"
"riKy8Q4xrX4sMT1zIawREOuliaWoqXEfmDg5hzwoFPY6MIadtnKw0b8Uhy5VEsRAKvroBwf+nCilz7JfZ+bSlO5FCkDYV4q1PckS9icjw70jrNcGLkxL+6hL55MagxU4SfcGMw6Uiw+M91581BfGXo"
"bEZyxix6f3iqU2CBUvWuNgrYP6fbpZvJlNXGZBlISD5Uzl0NG8x8wn-DvbAbfOZWqkNKtgUzJbP0OeNRhajg8vCErMZJTSVJyP8bNzx+VP27ZTkowOiaL4rxPNpJcwEMQpJYIbTscqVJbMyfo3HAog"
"pIsnqFmBmQ0RHn1DhCcICYVxMxKtTHgxiUi4HwtFUOoKMCunK4EKElkkWiVtLmPc2VG4dJDsGJHA4CXEQCsGv0IAY39Ktg4FPFnZ--8OCvwmMUBxNMxDroGYcu4KcXT7EwsQWKUgyhY0YfnX09jhR6"
"4a3ZtDKnCig7DHMu5fmldETqJI4BjKO5Y4QhNBRaPCMmF01SD+JtVUDOohDAmyGOy4-RS1nHVag9shPi4yYNs9Qy0pGZM7bqr53AvcQPCLKujzb4JKh5KGWzWZ-j49dAz7MAsU1nqCpYU7mMTq1kmc"
"W4SzMHjhrDzhRAtuTpelJcKSBAhDGySeFmzkpMly28alHC8ymg5NWVqQoxYtQC3aCaoGyoQMXrDI44WeDwr0Zh1g+GoTX-52GMw5EkFiL8BLJBrrHhAav16SJYlYdje82FIprJQEAxCeBONYiXh5g0"
"TmYspAJItqoNRNGBb4EY0eDD18jwR0A7OLETOSWY1KhPGpIHERwElBTsetyCAkzJsYaebUDkoW5OtgoevpDloRgBQxEb1yKbiJ+EGa4z4dVJK2tk4xi4cAlcLksahcQBtcQVHVsW5rMAjJVJ+ch6ns"
"mXfHcBEY+froIDM8A0aWPh0JtDqtw1zXwJCDPn84IAp5cpNNUTd8GeMdRuKsZ0uCQoNFwJB5KTvQeKYUQuDO8iD4cLAwOEkJlVEAJFKMrLkgZt9CvubQYoMMGjVPg1aDobJLi3dVLYeuU6lDF9FtWU"
"BSkOj7oU0ZdaQ5RuXgpXiLes9X4dctFcDU7oBVgwlUSNjSI3GNGkGIAgzF1NEZAuUvhImTaglMKm7S9Xo0CFQpwUGP0d7ELck1g0KGJTJqSnVSgIERiRpCZCgYzKlYrgIPkYiTQIHqjlG6ScBWHVEq"
"VOAtyEbq+pNgLSpvOeZEcuoEkhGKjS3SHutNZhJjGX6MQ2cRLJIE3VPCIfFnObg58USiC2SxfC85GF0vHUdoj5De7BFLoaUJFk5jItnX2godlEjlQ+XyYiSJalOGSoWTsaFHH+fDqIeUNbjMe8DKKI"
"YmgMssj06YoHOD8HnSVrIzmG1thRusX4O-iIfRE2MDkFZsyJ5uuVNS3kEjy1KpojOIno1qV4wwCwGELdsXcuxbxck13zPsvKUaUa62XMH3e5Z8Nu9FyEJiOHY82TxtD2eQlx8bFZgfPUUp+Op8VrSg"
"6Mx4xg8PIMpG1UX2wZrBzw+QkrhDTmfQB2xQxLnmqxStRLwUM6q8eZx+4GytHFmrwd4F5QsSU+ptlT4W6smPxOjcBWwAskT1Okimyru9Sfo46it0LMikgrLtPMochGO8stLAA284amTg73Fsw+Y0GR"
"jS3IWkAKZ02QZfixQuJ8p0uwzFtbDJXMo+lFjBHoILGCyG8ZcOji65NDgVFFcFdy1VIksPkzeECEdAxyFTgmAxKitmFbSccEtc2E4CCr1wmQQf92MhLnLFZiJ7ccNKAYChsomjoICTHrFAN4AMEFtm"
"bKPEalUPHx3Ib6J+d8HumbpULVCZktAh2ldNlQ5hWEKEoHT+Ez0FcJsmxrCUDfm-ewrDWebKS5BEw+MpUELbyLRwkgR1I8HQR67oMsKpg3yYIe6-HXJmjoIjD9wAqQ9DFmDYTdQY9ogZO0T42IrIya"
"PjEs4Qb4zuovMIlQh7qIcWwpvjebxpcSHFspWsrO6LYSZ+u9fXBcSIpHjiI0XkP-L1b+Oy9H43ewNCLF6olNZA7ekGs20AixEpEcEw0t1ZXGU+7ov-Ayv2dym5wmiOwyypkack6A5hSqKyZvNSFEGj"
"UReGVSJ3vL9dIX7Ld5rwhyVY-f20M24Ah27rwOi4s6tUei6BInP-ZIuTtNdPLu3o+OC9vyX9iC1f-a7f5XYeU8-Nandf5-VdcesqHDz0XKZplwXi2FnbwUltlsQLpuKU5HynwpLIZi9rpaEMVzmCw5"
"yhA2h-rZVyy3ZjUHqrpu+WVPcwvorYA6+BrjSzPCRXACeD2+ThN8zpoCtL2ekhOEAZ35AAyL3PhuA32Kb4aLvmGcr8LKPwmU9fubrMeKbAdN-XdXNGHUSmZaTa5jkP-I2PE7kuvqvj9HPCabSXBHPC"
"WOfZcmYwg6MFVN0DkZDXKMkTzX8-6-9ehH5qWAUVVgtLm07wOo0yOM8Tv0klKRBISvhbJdTo8ZiwMYjC4PDemRbbltNfKUngDDuQ9D1TebKpdxljiR78JmISUrC-xtLc9AVwXnP8K39f7tf8zHfCd+"
"m5UOLQc8cRhO7cAOe6qG4pGlwKFphcpEoMzAaDKwsfyJ3goScrIgQyyT+MQlNlQokWN-k7kl04nVIoLnPFHOTzcf22iv1+eaA9XIIVmyU43ypF7mIy-RZONi1L3RVyXxQxBgvt-ERWIwG-Nm+SaQrJ"
"WLlxwWyt7593lJjLLnO5kkWtVwhriM9quO-8vk4+Unz9B-vcCgNQUrZM8YdX5+76MfhiLBkHYr9xYYAxoHEN-Z+p+jSVmuRbdVhpinT0Av7uGIH6C5t9y2wVEeIZeZCe+hUvjNz7HHIZYfuPmHeWnP"
"zZeSyXbE+dnuhdfawBFp0XYLrpT8BIIIjIVGDwt3w8Hwmg-oSve4dxxPK+y8jOcmJ9XjIUYs3qqAl+24Saz0YEwdnLA+oa6zkYiYu8nafmaXRV09aZJT4uIh20600j8gC5mfHC+Pp7qQnOy900W5fB"
"9ZRPvlYawSFtAEWbie4uv86z0G--auNvMTNUNiOPyXmulLmPDdhR4q88OjJYxsrlE7SzSFU2xPsO6yGSUeY7+Wmod1WCOsT89mP-G5nYnLGRWfqdfjDUBitYY4ASbkiHTzElImoCCmoKKbYCC1jnOf"
"7PwP4tVTXRp4W0CHBo9Im75d6zxMF6nT4NZbQUqppVJ-DGxHAZtysT9N67NfsqrCYbr3lJRZaRn5jye+ODpmg6LiFjqR8pXNtJWHCopOGQfwvgP78z3f18d87pfgva1UfH+-nlUQI7-ASSjeeuhOaw"
"L65al1GsuUd3LJOp-5W28TSaAHVaDOHtJJIdU7cNRMhO+pH71TyYvGPmHjuSSbvfweorJPT56EUW8cxB5YH1Ot7MXwHCvdZ-KhE09raZThPgBJ+Cad8PbaZZJx-FMcgv3MlC8+B0mJGYbxGKpjnYcr"
"EOBbq+P7oHDX3-mf8b9iuzMXnMvoekAUGc5KN56hoFAvkSGWH+vNiSgpZOXxS0yeU-+F-sfztROXBZiN-0ifRi98mKUnGHjn5Xa3Uh-s5oIOcwsjqhYBhn+PQZlrg9N9N8PZKM3CFgHIRmxWfFoLkY"
"ULdx4YMMH+UhknIXEhrCsns2ct1n9Otz-m5TwvpfouTrlozEzVYGpMec+Wluc8Jltd-mxVHfuHG67dFxrJqPyfkuJjNx0EdWQArd4Q3xBdgTMyA71pJfN6VnDYaC8J1EtR8yh+sqmgeCWEbPCN7vZB"
"+F+pzuJ3jcxbWd4Omlo5b7X0nRNmrHlB56SwEfH2DjAKfISOPGoUv2aKXwYmx1COZzBH7mFRhQl8Tnlk+p-I1oNc5GTJoLWByyPjmBxC6hHdQAXcaDQ-3fsCuWhRKjPShPbIgYaeaqVBpqmQIuTEhT"
"C59pBHE7xBRtyXTc0IzYQQ4gXy6HFMWwSrrQGRqShcXIzmnMdMen1WuRrG8IX4T8bCYaLR6ZNj+A7M0F9sPCyQNifqytl117eJ8DzWu9LyJszc8zMVPza9EjGr2tGM1CjcfogsL2WBwY3MlWbGJtRI"
"m5otVCGGaHspaD4LhytB6SqYRB6YnEpAQvkjFcQmTR7rIDKsk+vQKZQyFX0OwsWhw4N1KVT9tQMtgwhrCsalIPDjTepCg5gLAkuArFVJwidFiRzTnLjUSBU7qIQnUekEWIYWJoVOz1wJ7HSIkzEzEd"
"R74D5y1CQSKIwyzHPSLhLyshhyBTUxI6KwAJzh0eYGsuAJJC3ImWF7FzHN5bBMYA0I4gQSmnMYD4og6iri97mcHkw5AEJUNUuYBLulTTrBo8Rvb1nnWbUKFE1WZoKaEwhK5hqozw0ThZGyUZQp7js1"
"AWdZHmWpHjPlQZAgLtLjhOjgPd9on2VzyZvrytWhXGHFtOA2MYA71pCFJPoIpGDo3KrYXXxj56Fxe0rU4OgSGAN4ikaP2VI1IGPGaNEEPgkVgm-DjoVYQS0dTrEsnEUONxburu9kjTwCm1hfxkwiHV"
"QI-Lx4JA3tWXle+AvRZ5XYBAKgQYDKvQcsc3EdtLzYJUIQsyw8w4DeMdL8reGlYdkZoBlqRcU+L4CEHF33tcRkWhEcYn-eSVkb6nYiLHU0mmwQWD2ANfhpR5jFpAiRjGznYQd0ESNQIjYqm5WLL3Ex"
"e8BgFpMBo6dRkiWCg6yh503m2RaHCoUnQYxpV2RldAoWSTNOgxjTyyxhm7plDOopUAnAQ3aoZAYxThKD6KyzBGlkq8RV5zxsB3uHxbCz8rPAESgQyJ12WpDcdUA6qBahy11OFRcU4sJvVwK1E+qLQ4"
"PUCUmI06eTGRvBTrBEYjGk-exRUSy6SIxxWsQJI-W7nVC5cRdNViUWkiggNDVXc5FmlkN9MJi4UQaYC0TAWvGIjB18KuU+qVi5CTAtSbAPx4lq1r8ds+qntkf1SqT+Tlldi5tjlJKdB47-y--0seEn"
"Yuw-Uk0CtsOOmtYPHiarp3bKaw2A7nfBobBXyDVAp7-Rrf6vcoM0bty2GvJFO8PYZ1-ybOE-zfs+VwGWmIAOEV0XhXQak7OMBw1xM3HzAHM0VZqnMRoBGPrvH9ts6NMI8Nyj6RwP23DXrCyl+XU0Pq"
"CEF139Sv63hbP+7y2w+Lttu1-jZKMhKIfj2XHqNwk4KsBVM2aJ1T1x6O26J0Iw3y4KkzH5isEXimiCstOO7Sboo5jgVs9o6Xkn2Y32qJX-BndVbYejyAx1r8NcMukx2n+p6PS2h7EUnYvK3OENMw1n"
"MTyZ0i5aA3WkX2EDyDEul+RwYgAgoaHhnGqnrodOeFhldnnHTDDYjQRv-kbNQAjZ9hoWOYetKl+R1BCjQj+jgkgQkiC76qYIMsPxlae-9SM-B4VcntG8djoBKDnxNaP+mVlPQz6uo5ykAsImBJVrNL"
"wQfFIGsp62g+WH+aKANAXQdQA7Wu+pw36E4JMd1rpTbMfjsMV4zFEn3m8HcJA8R-Ps5XwqL833nBeBlufwfw9hlgjvC681ACb5R1gw1yKNMayT-Cf4XspwP0oL3tlxTLYNqw6rooWYQgvHKE54rXK5"
"bjYzGKsVy3YRnj49b7TERCvQWElX3kkKKy2v0eFmcpWf6NLAqAM0CxwTIbrDQfCfQeWjsgwq6y56RpiQztE9NFI7lSkl0VlpKbGejfX0mhYJuK4zjMl-52t4s7WoTH-zZ8ceIVmQlMYQalCW-GOnVo"
"Z7nw0YizkREaosi-+fh-hUVUkeBRlAUp1vYMBzoxAvujqYm07guVRAm+NjIEdmK2mVPN9-I3H3SrVCNFXXNR+vSYtx4sgaGDQe245onLeawRSotm-maidtFHKYD+RY0tK0-d5jXerrhIkZHYsUKb5d"
"wu1GoE9RBGLP-hyiZbkTltwQdwKJfIi74ZdPLw3FzGCrp9B54miv9LEm21OI2ACY7CqbSeNb5SKad-BJprVwEgupO+0OR+b29tHYWcMvsbKGHzbKeAwSOqE+2HVWcnLgRSMyPxJxC1YcdK-8FdbSGw"
"iS68C0wlfA5A95jAIPG-+L9fInsqAh6eF7pCDG6SbmDQOmGbszpnMkpP4Ki4GihkmqBiv-Jyv1abJNLItGckWzpXwTzGUXyOHldbZxTzqGgaAAStLWPYa+T0gyihn2G++EbwLqHHyN8sz3VsP4FHEl"
"VBbqt9BS7Pw0NBe+eBtOET0JDs7r+XQ2effULbhPHwGXewuevxIm-vNhfdZ0wnlH0tYpZQZiJGOQ8saQIpD4ERnMJMFMxKyU1K7Qas84wXJNn-CiEkqD2yCI66OjMXowPkj1ly8ZCYJTOO1L-xnAm-"
"5MWwoNw0VuFPSMkzkJ5qyd1Rz2SeUvMRQBc8ywXUTAktabjk1KDuI7RbrYdawXVMO8JchtNxpv-L+rMnp8WHryesIJ8RgIbZHOLmCOPYqIGAQ1OaYwUREBLixff+t3-62gwQN5hSUlJ4dL9BAIGHfa"
"SA82jYy3EBBiypFhViRpyDucHbpYQlPx0XkMLAZBXMII7C2vvaFKiLvfHb7CP5-sIR9rIQLkDWHGE02K-pVYO7mvL4Lhun2kuXA4D6sIz1cBVQGQ8ER67jCFTNis6w6dFJegSHMe14E1nnmCN2lrn7"
"hVggxjxCgwh0-ACzG7fTixNzVC6w+hF9kiVZfXDOcRwg6DKc5rfG-6GjptEZfYOIE5mAMX8z4CiJ75n761UbbYWSyuYId9SqxZGW8Byt9C+YbuMZ7j9K2jNNOXwbErPCYD-y9vUL8G5mMqj6CKwkbI"
"bW+4OFgdNx4qQ4n5b56PLa-gIrgYLjPaabuWn9Tm-f6Q4+JUzY+7Ni6JN4sStrgZuC08MQcNUFl34+S2n+rGhdFKMF8dvu6rPmoJnHEh9T5KPgO1QO4CE5ZVZ4P47lKfqrwUqrsD3kgF8J-Rme3p8j"
"-qcZOcS1Tv61pxQv07-ysYhymS9p1mSY7e1ZXEQJrvEiPwnpU+f4+yvNgm1EAhbgwDcptO4K1maIqpvWKE2IFuO9NCMbCxDILPdLHtf+tEQUpjuSh8-2p1rbTjp5IlZygN-bf0Yrw05uLBLpOM5jId"
"3UZ3CMaxc6gjWRq0qdgx6KonOvM+LzE1QdRhHH35DdX3-s-nYa34lNKyMpMRL6+oK3JB8CumNTQz5bx2E5fMBzSZrjM1nJrZufzMfdZ+BAJMwgqxZf8qZKffE5EzByjby-vMknepCPG8TM+S5t7IHI"
"Ll1EYaDC-hJqJUZKD4fTSpXA1ZTGf9Hrmnn7n6rjHXkqIH+SIx-rh-Cof8COJf3vmfA4DDeRI8zA6cT0yvc63FhrLgs9IcVEJ6-CsEFcRyga68liefK628oMsMoGAHC4fFKY3OcYOxc4Dwo2Wcw1gG"
"xlFes9XU9J6SGeAf-Q8ZhRnER0lD5Tl9m21dNi08AQbI7FltODKeA62HqmfJdhzmW+ROOdY7IQEs0HcFBoxXzYelzM8SyYX9UHmQdKlDYaZPp58Ln7e8Pq+8U1cvWyPjepHjMCLOTpkpiIkJxSrO8g"
"NkaUPZNYKhCreg8nvoTHEgSB2JCS5q4LDOPCBuZbfJ1tBaFTSSAVA2ikmR-QK7P3RyVJS1WyyaZTKVdvPZopQ9XCWOVYSQBEMaqsuC8J3KjN9cgT3r5I46wGomRd1NbiNaLnrdBMjUpLD52UTqIlsb"
"VzgKjw4S0IIJ7asgKQuAM+rZlmy2RoVFLm6jNzoGmgN4+ULsPRnhBNlIH+wrcenadYlaBNQQJ1WfpJuMgoqSjmTjzMuIC4TQOzgcRkwCZBqCiCp2pYAXDuDLSMMCV8dJ5NsFgwjbGwE782KISuBQUu"
"wHWCzPIeGwtESwNIuR+xKsE--gcHAFennkU6ayx+gRpkeCpZFEI5s5RUlcWM7waCw1BHZqciP-Wxv8CEbpsArmsNZUIbQOJDqctJ2Eubg1mO9FSCq3uxbBXe+cz6x0C2T2m85AfazC-kIc9MH-O1l3"
"Lf3sHlNBwHVMBc-8tYWfhrAar5e78A6yNd-T6uXmebI--U6Tw6bbp-GuMoRxO5XokfVZZBygQbjYccwhpnUC8FrhvW1nxuGx0dVNDQKCBR2BBTUULB0GhnUNU3P4YDgtd6Ylc8H4bqMJmWtxcO13IF"
"CDPqM-633oCieyklsYpzaGMtUj-GQ628+M8ZbbrSfidE78sxOmztQVdw1T37y01FNdQnRdfQZwiAhoqYVSEl-5+VsKGRn4SjM2xEwhqiPJCunNE+HVXzJ4A+N5RVkhF4i1kAi-41f9yrEyyguu3gxH"
"I8FBNlVk-S5HXmZqqUIiVGdcaXALxa3JR0MNz5z5Ce4KYJ80Egmz1-AaHJTFAsxHjtIswEf77EEsZplfJx03zBjQVH9eEhzyfxsxsuzwTvDuZAADJ0su2YdtwBLwkwJwJuYhoapiMrgsEb8W86sdhm"
"1okuEBeASFTM1Oby6T4mOGTm5WZZXEbLKHVvMt30pC62krlETMQCPAZrA8b8aqmBeBGYEFIC57CGh3orgnsjnvIrIXXGwhfCNWBv1JJENSSUzI12UqJgXoMzKPrUPikmAvMQQ-8XH5AXVi2nQ4+cLq"
"W1FgcoEl75rs+BgJCUjSY22rKaYP6iHUf+bd-LnY63iIId00Mvic0gDHsZd1USDKYiUYCGkLfsc80VPjVpZYznhtB9kF6h0jkI0d+3O+Hy33KcKxjp7fcRGM0vgJCM6qUIHOMi6BJqpT+lW1ObaYld"
"vuFzFro3TLSDWxP0-hpjynLGPGVkpT0a5XYfDpiG4JAO1kujnsNqqAe0ZjMFPY4uIUGFB4XFkYg0pyQF9y3KIMfPx-tKgHFsJ6URsJxa61mhyv+RrQGIBTwxcTkD1Ecr+u8obyh73gDAQ0NYH6ZoCI"
"1+OB5IxPdXPCeMqpLksBysVMCJ6MF81ZYbKf+Z8iIPzYAhxJmqOAKbLQNk+G1QbYj6Y6cA6fhF0FIUAOqKMP-0pb9bJQC+MJPq5FcxfIRzgHZq3H3a9dGY48XIq0JKiCQ+CudkQZSTSG+gnMk0p5I9"
"YYmaiYqjzY4cUvuO4iYAleopH1VZBc7OJZ9NFVX9LSwuRMeFFbjyN9vVO1gDYoqSQRkF7rdAu27qWqTaBDYbkkY4okmsU3EqMwonjd1Sk64vAJGVoKrhVDWxa4FAXBaM5zJPMH4W56CMAbeQmqQgtk"
"iLygwvK-7sQEluhdSJIHiXDyeD4rSJeYJ+2TyFVqMMHtmlE3yaoyKkNhazGQ8BZNshCY1w8RiIoBrp689P-5udmhOHHL-I5fVJBjrrldRAteKM4UKyGgocnTCMo2hBmS06T-1Nn-TniRNVnhVxr61-"
"7JBuI7QZi4XERcVVMgYbelxsUEkNAxLQ3JaBddfVTnIEy9MnxB6D6Og5s+bGRme5bioIZK8kmtO0jKySx1HzYiCGfyJWbKim8Zx2fQacjZtGgJCXmYay908D9lhprQmRH9jWcKu9jghqVvWeHgNdPS"
"BfDTIDIK54yjeCZCEyd8cgk5aWDNNxTLLO3H+SjmSYQMlCYhIrIYrE8H-w9OY0QRs7qAEmvqpahzVJI6Ix5KVmF22sjOQYfA402BMD7SdwBHwFLirKW+BKzyTcSyT42awR7-4-x76BtV4HDneCZ0zh"
"w4ySi1DXG5DvqXlu2EX0qygHUNsPWWXflP6O00n6tccJ4JlJn2yiemoxLHnIgqAjKJaJJHoAnkwOu-r0CjLVmeEvEHWOfZWz2CPP8+wu3CBiAhB3FLOXn-juyT+efDD8Z9TxxCCRf0pvb6+3zdhsu1"
"Kc36ONotZAcO17FUc6LlJrrBALm48kgiIe2eR3Gfy+nK8SsedAawWCNUtSYhHeEPFvhzhto+zhCS3wGiQeGNYtamWVVoZU5zpy2iktIcUcH+RKXo4OXQDRhle4+CbqfREsoBB8557nozy8FI6JjcKj"
"glK8ZlOH0yjkqCY2nCexDNiy9g6-TuIzNf+v6PCSZ0BYa0zjC2cRr6C6iXOtzmbQknfkvBEcELE2UWmw24vPgz-4FjfRjhUMhEVO3NZW+osiHRQFXSBYqGhBhcRiOPMnbji6hzvrjDQltosE+8Z0Q2"
"ASUsTYS91PnmcVBclKSNn846jc82Z1wqZ8VJEtN-gW72Dwef6rTdbOe-OSpXmsd-xKDQrIXtM8k3yxDk60xLTRrePMJ6bi0KvYvIqiloQ8yglKqmo8cwOETojO0OyjTMxJMGXYQuHxoe5nChCmssOl"
"uHn--yS9hsfgWE6IjqKIWrGYkH1GjqPOWlAIS8pz3Aaz4OuveWY1QsQSyBFYyDwxzHBpgZMdbASRIlkCVPFpY7-xuLLGNSriI1HiGsoG0hrIbfJrjnIn98rwUxyOeioCMEJtZHYr+DO-cj8ZIOmbjD"
"QAtLfOBLwyjeFUpz6f0DaAVNzumBWtL23ethXTWD6Ioj+6H-BWELMHEfRy0fgLvBjIKY5BFFxvzFY48BkAL0Lf+OLSEF-Rn28XzZp1guRXUqjLvuGLosnDpj3prwzxBFR4mHXV1Yn-8Mrzmcq8aP5M"
"XCLIBsiaHL98SgYpcjPtI2YJx16ZyguaxHoB2V1LPzk9VVOssFwLdVUs1db-XrqtsJPRRlwzzwHisCo8oJgpbzXouQ4LNfn8Y1pmUGsbYKLP-g4v+HJH6gsy5Cg69taCVVYx5HQbjaf93M81Jy6vIe"
"rkXnZTCck20RheBL8qFkAUdbYvFQSKiWINtunX29-+BUxmMxD1lxkk1vWhPRUgaFkON8ehdWySENuTdZwIUfZZ2sjuOznEqtRwmqnuW8BdyC3Xt30XAIK+Cxma4C6haH5KikdlrP5ZhiKv00oqsP6U"
"Jo6ljfx2M83gHcSIM3yLYszCaC+m4ZLuGjbh42iN20joC9xjhc2Z1cdinWsiphctRgTlHgKwuXFDLKflMSs0B5BUapjodKJhur3o1VMThTCaKWIWGH3pnA3B4Pjc7sWM1EXQW27KUKxwf1EdoOO9Lh"
"J3MNTAOvQf-7REzVM8BOXDqCMZbVoLqjc1RKwipoH-6OFAo8DQyHfwcYVKJZg-27rx80R24jCEhiHC5yqXF7yI00G6-pWX1quuC3ARBgmwwrsDzg5iolV1tmsXZaKL1AWnilcOnIrZKuGCpyc9cN5q"
"SlrYRjpub87bdCNA0PIY7dZKwjHfvqaw7i6AWCSL4QVHWH9rXy4eBb0uU7nSRp01PcMgCv2HaQnjOuFcxFz2XeuBRihkluuZLP2OKuQOI20wElJPlQDcKTcI4Z6Fw+uKxxYHlomaoOcUM6kj3jycAY"
"KkCwNZKEoPltPpf8ibKzSkkfeD7iMzDQHqskaDnPcSGc0EFfNbpoA1T3iYXMzvct4zLKCm8xXOtpufq2wi82GCyH-icTjDsatePXMgOIy0UixiidthOLYwjQAb7SQWS0xNQG8IjP+xC-IktnAQhNDi"
"k0jb8kUMLIqPRRrUa83ypi6Xl9MahS85D2ltlusuYj3k9jAyZ6YTbUTTw0+gpIyMOdBpq4dH9hOSeoWBLGal+YFSE1-gSszTDsbisZ2P-0huJQQm+HGh2BfLPktEN6KQtrEbWDFnUwBPlg4w6u5chw"
"l9VG6oGFXGVVqiIoiiG5ARcloyGaWQU5jnlXvY3TQwXDxklEBklghKXV3k+LpRNoqV0pSBDJr4YVyndFtsh+aI2EVoKRGUYCcx745YQjyfUSe8sFSrMalA2n0UEk4DJbRT-4-9aSW4lK66lrlCAN1k"
"rX2qi7qFObEWyAIbQ4o8ujpYhZRIX-m478eOcJShYJqi1OTZnQD4CFVT5MZHMFR+gIjdBiuFTVhfxjhFpG8V7aqvDU5aAW3s874UN35NKMpI7XaBsPFdNYLNpEMBUgvVtGCz+9oYFM2i6LhPL4bmRb"
"LIcceHwod9uPmtIV5zrHuFeyFZgLV5kOibgGPMbuE4qscNc9LxsY7ZAR0OAQvIvQlVzfF4IAMxXcQGF5eZ85AUFyMjIYRUVSEjKYHe-8DjWfXC4guiIikVgais9UEdkr98AprbikR+WZIKYygEXJYj"
"q4+E6KMhO43mjXSS2DglHMbzST3-p9OsQzMDQfnx3GCAkRsh+IbuOGV4EW2VlgYnhIIRJQRiyvVX-4md-YuuVCJsuK5ZfOtfNOmiygtDEnFu6SmFGTzB7UKLk3ksroAnaaoGq+AwGaeQ3MCpKfkJE3"
"2r+AKLnG00ksEt+qkpbjqQoJLgc6fcT38uYasmWLvuU18lkRqOmmVh+vHQ0R7K0KdRuoqPR1zSUuS0J0Ak1KcJ0LTROmS3HFwUU3Qr0j80LlcqZWpn9LdSBzTWEB0vT3veLFUuulMEXpMsjZ0FXt-M"
"v2fCHnEeGYtsjLYRNz3CBMsV+G3sptt9CFahh5ooriUkxdYXCGu2CzEdrPJowsgQpFX-Z7G6hP-mfi4q5qSIsu3wEHYZg6H0DYaH0GXk8NT+W3mFLV6CeRDsB4rDffmP4fJSFlHCRVcAu09IfVVxVO"
"CiotRGUTJcMFkVX61Kk1H-BuFfdaawGFe8vojwGan4zdFo+P4OEgTA2QUchKAsn8JqEfeWSA3JY-1zKa57-Bi9TVx+FoOS6NXy5ugNbLqsylBpJXlNML56AL43Ax0bUDI4BgPYUIMFzsgzkGWSoh51"
"KFXI9kjX2gIaO8HUY9PREkCLhjcbg2PGNnFPD02PFSkoUxGS2NGgjU4MIos0jNai9gJ3nZd8qwxPtMRvOA+nVSumYQRsyrl3MMLWiAccfaT3GdjLpgM5dHP93VRTz-xvQxEPeiwZvA3kLlHjRHoGsi"
"cQXZNMP4rMCa4FDPn8hgstPfKlP6FNgp4eAD1Q+VVy3iZaGvGamgkyv9vhAIBMSFrDho9xH-awklis08NaAJtoblNpIwGgV8a8k4jerzeWP8NPH9L8JDLvRWxh9HYOyjpKp-kWfIoqMbkrLbgtaJaO"
"uMgNvgZ0wc9tyhjnlw-a4ltRSRnWK9pVX-J2fOzTTGOm0IJMaUUOe5IuXuZoz5VK0zJ64XrnXTReLm2yumMBXuU6MFbXWINz2x6+w3rVpMIJuEAVzTghZf0maIUXaeMyG6zH5vJB+SZQgJqHK2rrOj"
"qAuIDabFWXFo4A8lyAbA5AVbf+Bwdwvqy7bB34gNKKJwTmim-LJM+bwAO+rCNYbeNiiTSZDHftxP5t1gMRKQ6CaT2qlwgkH145fR1CSWbAKUOJQTC1Kp4DxMkF3GiNJoqIzEd0W+kZxGpczmTjJObB"
"Ug-oqZba+0vtHFOiquile+-+2hsd-pV+HeztDKTXJrlKH-BptRGY3LqUwP0nDDewgAPJrVSaiW5wjkOaeqWW9GRy6khsoLWC1CyhwSEOKYZV70s4EQ4aJaLOguaGzesVAmrk5yIP1GOTSEFxOhDT4R"
"FGBA-XkQbLPT7zrOKMRAv3zrSbD7OcX0zFk4xUBImQVfQBLoTgrxpwIBsvLQCE+WEsv+5jbBLOlw+l4nVGSyhRG4B5jYY3Yz+4LViIzYRgBI8jsU4bfu137uYtUVEXLZ5pQwOknYB9UPwxGBUwG6Lr"
"UUEYDA0D-nPA3UtVZBowzhrljXdYoCQhovp1FemWpnGEK5asibv0zBjykozQtonpFDZl-Xn9+IXyaCm9OXYrIiO5gQWyo7lEXyXHFOyZjMPHurh1j7TZ6ywa8WL3ZOk3mGOWwcWBKAm9gfFQcRG1wJ"
"0Ha6JyMlO8QU9SMxFgGpQeEIGLq4RlojN+VIUp2QXF7FdN1TTAJInyXlCwg58RhM5aFKRXgmjJ5fVHIxrtPFpDdkKK7aYyqPIIdnjhBTQTVh-4UvnISrlXFbajvbJIaUSbZhMpCdenuhqBNx+QDRRw"
"cw1WEaffq-vYSvvJapIcgBmcTsA4SSzTmoxLtzILQryIHpqRfGoShWgvNoeSKOOttJUcBphEklFvy3NnwjmSok2MPOMT5aonZicJw+Ci-UJntp-hwacYhhVdpysJFuahNuCy1mOWAfedhN9UQHZGBy"
"yyQyYwPrJgVj3W7aRGAcF6ozCJTgSBjkg4w6mWWpkpl7rGpJNbIi+du4psvybCSkEMJVD5TBZPOijKm8oJqD8rBnn01zhbkNQjjGPyRTAajARQC+Y4Kt0Q8ssHVMMXzDJgLuuJEqIUhJAIKmxVR-4e"
"7jIOhBRUzW74SCusQYrjPV2AWNMzyYO9o64IqURlbgH57-WmPzKwsyOXsLeJWOP4wCbeDkKAlAqnGSTI--xyFCSjGoGayNllMVvICG6AHpp7OZoBTkUHNnMrCxKfoJgtGXAiB7ySjuUhAxrHSfOGFR"
"L-D5nDqGaFBLdnYKG8dbcQLBmJ+MkvgOiBd9ATWZFVmAmMaAU8EFLebK8nIWSCYd3zN2VgColdWkj46tRCXSUTLCYiCxSKnt0PZLFDc40FBaaQLie2w+N-2LWDyEGJOqJ+kcQF1OcJwQSKFfLOMFJa"
"yyKwjKnAHFIQZSo8CjgN5USGG0G-SWqsrVEqrHbiS-8vq5hbPn1Fy9jAIiGqh+kKauEQ252SBlFevsk1IsbAMpHpP6UF9u89nDRjkNhDNLeyQJM0Y1p9qDU0lYyW0AkTmDNCqfafEQGmslUJ659hCm"
"CzjqK0a+LacvUo0kgcitJXGXfTRkNWLANC4d5pQChv7Gzk5hxH4LRelmta1jKR4SEPRkI2+I4Q-5jBTF+ZpkkdGpJjeNU0XhuLKaJtNB8RDlUUCcFpJ0iXqsLTzcsGk6YoGTSTLI8nY9kyf9eWOTFi"
"o0CUldXeBRgGuuuB0SySkqhxZQ2Y7RDwCf3FXPajhFClEwcv3YFKjYS1uTU8MEgISQsRkhViHQXDSWiXf+jvckltSd0vuaQWhot1n7Sxe3SWXHngriVSxQk40gjVZQrv9SK-fyiMgShQtlM4FLQIYZ"
"dsEiZGXMST4ilghgRSivYyYBahw2rOIgvho7CSGyhjz4LI8Se4kAYFUUBiMJIPkvYKkFtBAGVQKWpMsW-j5u-KAps9yXkV3Kh301rihKDfy3Le65BJ3VVCVcnMPI6lDwfVD0mf23KwWaxDCXqHsy6n"
"ChALQi2stoRY9k7kYgYdkthEUfB4H2kMc48uBcXtVEPT8pp8eZ0Kn-89SKBMUTNbtlqorotYT3z32h2Y1W6ExN8xSMQD3I6cpqWaIeeDx0g0+D4OcTBFyLhbipP-+j9yNX5MjtzHg9EnoLA4J1iTDn"
"G3AqaSr5Thl+ArWCYMgvOknP70T-1NBiLREkCyBnBx7lqoiJouCw2DNwOKaLzhdy0s0Krdfr0UDkNRWCMUqxBPiGmTuLKp4EJoTioWKzA-qFAjL+kbCuUyRi7wlvxgp9Yf1I3ewhXG6TXcWXu7ldLd"
"oq5FyhBk+488D660a6GJjJC8H2ivkN1SzN-wKhqATcJlndcHsaaQwUinX1z2Vi4bNjYi-fTcI1nUMNbRzA0ZrI1AyxygZFZ-2IGLSgaKQxrRWRcdlRxnLSR6q9B4a631dn99A88w6MAInqojab+eH8"
"c312QyW9088UZxSj+TkLGw-8779U7j4VonVpBucSPGW+DexMtrmBnHuqnh7TImFzUtdQlZ9+C-zt9gHkI9Az0jft22VeRUgrBoMqAjpxaRLNRBbdkhWC5e4m8xrHxphuMMk3WcC0Qijo3GtLC5RvcY"
"vlnRHV+SXaGMTD4zCUfUOoim-t3vAj5nV5KA3o12ZERXEJvhQqwUx9xoAfiIZTXxa5dWQ7hdwUxD0tbyNxcCIZ1kCUxemlLfnIEKMgnPE8fHYOOyUSCBXA6VvR6OKIvUOkl5+mpJi6cezwMMNIOkT5"
"mbFLIDOAa70zY6PH+OgtBgBtUEoGDTbokKLNIKvqhWOcsA0JxuNoAoHACvMmHR3-ocbPQ+VdnFfE3i19BHq3CDUqIXj4XUG6gg7zyAkoHLM4qpvnzX7+MuMMcTgsUVu4+2nQ0heLSjgiTNWx8MkFrI"
"IQLVSXiZBJ3FtVRB5BnnnaZQqenpfkwWlWPYlJAJ+uXC7vwkpkc4aLaWUa8coLQ39C32oKJwOKKZtA1lUsx2AFzGqeeNe+2AXsmAPZyctaXVfXA+SnKniymleRGCfFN0BVMycYv1GVFGH2DBt3ETEW"
"1vHNN1fyNKzupItCmZpMMqKoKeuud8G6n3KI1PLZRWRcZ49Dc1bGlhr4q60Fh6dsfwzBhyJI3ESqbwccGwgqg01Vl6FQlB2BRXAbCS-7V+co5tSdJ6lcKdPE17tAdG4S5UbgC9tNaHERcUqPFsBUPP"
"xaD+HtCSrUJQNhC1tfiA0ZOLWbBcJXzUMRJgnoVgfRg2u5lA9tgqJtppbBTG44B3AFhseNzaYm3HWErvrhDqfERneY5cXYKn-KOBU9-g5PgxompxCDUxTONxT7gnDGRSrjvyG0C9ZQE8vNx1FQXZgH"
"0XAVtvRcOGEZjcDMoOQuRotXkIkrNR2RBbmynxVMpBNMRF0+rNmIpnoTaYUdlLqMrMFb+bMM4GkpCs6qLxSau0RTlJRMEN-CAsliMZPG2TFDolwdcC527kgmECSTQ9d5fLRo-FCd-ITBj-pRk0xu4s"
"tc6WASmMRXKcgp2sEjnxN4RkAYW2SzUUsgbwMk+5Lfx8hOTjyXG1DG3u8JDz8RHHzIMDApuqGrWzsQSKNQyjN1klvJ68YVBTXKustjYCEa8yO0Japp4x9a1FY+s-BRULyiwZiqCL0xIcq-weHuSiWh"
"5xV2pQCdrKzDCTJlSoJfLckL66UYW8DWdJLT8Ze8pFT-dvubcF7p4UywBq5SlRGEhRqNlfqnsFNo5avBuO4DtcLM8lIJK+EYIReChj7y20vnVkq-nGxSXjk8omiN0u4LSDpoJ8ZRY5xvpARKMQCKa5"
"-GLRPlSYTjCtpqGGVt3UnMuj36+OpLT-weRvkMSpD08nnvPGJSeR6QtrZA2vrcQHEKsPFQOWYEi22TFv07b87DKoSOoydc7t-32qKp0Q97BJY1LPUwsc8Wlwju7TSmFgIDJZq6abbOY5ZpmAMtDlJ8"
"XvbcYwkoqBE2D3E+GYQ9EgPj5KV+SNKqr+91NmkNVNRBeLqIudYFtQOUn36QL81z0n0lkNx57nsFeak4G4A8Hy9FvazIHIQPkAOlgyACFcQY1BJTJTNwUnQ6AYTOTBahsbXHKj0aRhpYHEWxVNPY+n"
"Bq09JAB0aCBvI4Z5qKzWuX0Rv4wFTYzbTB88wNDgzyKwkFtWiM8MHWDpTGv5KZHtALqYkgn-ifUoFtmLLVMbglYnNTg3CN+ZZI3LXEGUkuYxDsw2dLrZ+S-fovzdAHjlkOLtJmTwuYDCmypScRQMjK"
"WQZm4fjCjjWgaqzummCsmTqZKZx9kMYILCTfM1nVojpvrJpNENBZ-nmgjhkR6PrnOKQJzX+R0kOkQ2sFIe1QdLNprLAACsCfhJT47gBPgpyOxqWqrsAtAEeeDiPL03BwFsUaI9NAoXZY4QVVooZAa0"
"hEvCqegRBjmcgpfZ0PlnjirIKDBGqlG5DiMXrUimlspyQfsIFZGMOihLjijuCa-AIqxJxmCSUjMCnwMATMTSzq0YDtiMlQdtlyArAvzQe24TSRn-rd2YT15NwhN5w6dgri3zBMRGJ7VLIDXZ7W4Biu"
"OQQHLTpb+fH-wssjlpRyFTb-A0+MLLFyEkbL0fN1TA4pXMSZ4xN0Fpk5QJqsJcKvCNp5FqtZMTn7W9l8p0tSiNMslLZyKA0PKYIUgLNCtsIjkmYgv69fK0yydWU3S2nHrFjDSDEeBEziTttUx8JUGL"
"2PtsJUUJ0h1AVrclOVQTgGGX5Y3Rg2IJSkszygZwpRHHLYWmjgzwZEX+htfgIIbKjA4+YiqaJKv7XRoZOj3i2Em3hZlDAuKxGCihvAG-PaOW2HNJkKpg2A0Z6dKh3mjNAPFOM8mT-s8CmoYpoPxuC1"
"g7-2uxfSt-L-PvtWSCTEtlL3UQ1z-sR29iJT+V21hgUlXPHQKiY8RTf3Yf-5+cssMnFi7aRw4hNDvpigOHYZHocdXJT4ulKsWhpLdfSzV71XgoYRBXmAz15yXH4bFPbf6fueYaA0+iE+OQaTE+cBOt"
"UwDsIDC8UFrLL-BmtTm3fMyGO71AliXkZZRH8-YA0zfyHjE-KKofY1M0moMe067w2ietOZ9O2FwEhvMwRjEq5XCaCHIGBWlgPXgq1xnuBbglTGdo5uIqqHVnsgmFvskiksdj-VkXM6VkZSFKmAZLjv"
"Y4LnsIUwwXtKTQZzARC-RMJN5MgpKspaFnoTvJ10uivR+VrADK4B-wM47Gf+L4NdG0bvFmMTiit8etpXECyAITMp8AbrMYtoi70XMy2Klor7MJ-jbRZRB+RE7DP17Nz+dgGAQjAso+FhDyNfJISjQE"
"fTRn2aoJkGXALII9hFnGSUzPYzA8HjMbPUbMtlLf2ioDV9IDrK488XQClohfQ39ml3rlzjf--C-83xYmNlY6OzA640un6Id67mGPVTSPA0Moowlmq3XERVbys-0NYe1lRCYoSys5JlN6oCJMW1qHdx"
"Fzjoj3oxllp2VxYieFQhwDTS4es0Q3WVX975WOrZOMiXUKcBK11I50GW3AesCd5PZa8SOj8QxOMBpkYQat5WIE6hHXX01welCLWk0U-4uuyBb-s-RwVDSw6JHj3A5pKUEjmgQBoj2quua4BI-qNW2G"
"CQlYAnP5E1+dvrLDQUmBjMjgX95GiZB2fbD28a+kG5lkhOigcq4rNjEJMZlNI8wzrARWW3EnLUB2nhtOXqYJPFAfVWRfQ8lHVdUMERd836BRARH8qX5k+zgdUV4eGa2buGxxBSlDlgPvtYd7SeP8zK"
"vqy+p0A3xU9r4FHvUAhq6CaQYIXlQ0noG4mXlNOJzM5PopSlogdVRwuNjwcUaqzbIy6rtQQhMNpdnBNYd5PG5NAPy7C+JFOAsgI9X2zLGVmegA9swkCLBrWhAhe1yTdBaCYUbXn6R+BsAP-HljJj-q"
"U7J3RrSJfp6xGeMKn+Y1du0U4VXIK5xVG2k22LKm+UELPzrr+rqjthwysnZRt2ptKUi+FK6As5k2GAOoTxMTCCEaCE83cEdVlJ6CIlLhRwXMNSFNT86a3I9OxdU0DvlxC97CYjeUVDoeKhcQURNP7F"
"znTYTD0wXbhru5jobMAoyhoVRz5ruFPlg5DQ4OQxFhOloLmILZ16Dj45bUb43ngKRbCj1+QuQaTEYEpTx1eopMSLMXiqDuX-ERg3PzrIXiZC0EoFmr61NAzsgJmoVMTFkMxVNuCYEjID1UFjrDUVQ+"
"AYUqWLD5xhb9C0LcIruraS1OlgoUksFG7SUXf9yYcQc3OnY-K1yc9DJkuaMxLYzMx+QZzFBV5q7dVCQDURSL70J-T2hqIgocJIVuFytEzg4ImzokkPFyFAVTtqsmNXxLyG3coayU5jmWctswo12oUv"
"JyTtUG-Ft4A5FO4SihMf11FOwQpBC00jwxohMf4kLlwBu7ugmvGZmNXR2ANHbm3dCfossp7hEJwaeu11lPnEnjuAyNHPcOJNI4gjoj2okSgNTbOxIZxwIXj5ybcziYeavDQ2rieWRDuJnGwnr5rGGm"
"VxienaAo+qjAsaWJtZ6Q1ATcYAU6N-IA7yO4pYrfMVcl10CUfKsOaF9oNiLKAtd7LTczWFUqSCLf9rt4A7LxLmt1cA5Dx2em9Br6GKU5eDqi80UrWBA4UbCr4Eq-YsP6OgmD0JHlLbF3N3VS8CYKNT"
"JQnPmMwJVuIkALqMCwHcfFEOS0Vw4GgbxFtrwaUFIeNPcLEvZFtBO45gBse2ioTeKkBaog8cgJIP9Tl8CiK6WCPeHONysdIXQUDU9zEKPmOmB+SXB79FeYy0xqQfzyid7UJxc0iOrGuAI5GFRlQM5O"
"kQTzKqIN0tS0SMym45VH6mP9hAMtS7CH-qaK2XwkRs9y+s5-IIpyDTMRbAl0kRjvCBKoFuH2I1XDEAEYwRegqk4kMC7lmf8YOgsci4-BxDebWAv3NZcDP-F97XJZmLDTcfmOsEMrQ-lkZqKLyrnHPZ"
"Q-hbaFOKDwXTHHH82M-MzCmMbHxBrQ2+BzgFa+gGZidl99HY42gA3I0smyLSy3eGTWWQgnmiy1sOzG2NSGsYy9NysQ3JtLKReUkHV8k2UKlgBrNP-gFBoR-qcLEgAV60N-4F95dGaHSA2ffkHT733F"
"TPdY4dwcHlriul0wvqgknSkNbbZQA8M44loYmBWC5QeXB1WJNN5zSlscaVwW0eWti31jxvz4kQw4WoxiUDTYfgZZrA1R1OvCt8kqB-YMJzVQ90l9YDlKrhkiIoxgp5VonOxxjKsoDvD0pfQ2Zl6YNJ"
"uD9u4vnX-f860U60C0G4PjiYULqqnGZNTKH8ShfZcIdKzVeZGQgyw4Eh-BgvzMBKN5ZyLjvm6WHpBQdRliicFjR9dZFDYp2lAna8hgsXLOrLhsoy6RjlAGU5SdHIo3h1XiTLNV1ShbhnAhbrhUVyio"
"1ScQO0BAgc-1tjgwpG1dCvFtqGvE47gDYylAUEB5jpCHhkyDJq32atKMSg8cam-RmOxmsg+iGukY-o2IB0HQYsC-jNmRLqDR2QkCRTJQkf0q3snk9JqTY3T1U47E5TjZstLo8g1bPYx7kGDThH0JxT"
"HMB-RGJbAcpRPZBpOR5+Pg7+CoK2QkOUbYC4cdn0eCxqGyUfAiJD2P-r5XVWO1Cm0UT0EGi2UVe2zYemR+5M5CFvpScYOT5MBDW3TSXyp3-R1Ekoic6Eruxxbyyo-o1hsoGhtrDVloHHyCA7kkwtoN"
"9rIAMdWbwirXbBt2XSQ9xnOd7fmMm6BCy1ZU+mdS2h8gtUdNcWGYkYnYLFbb-BjOXhQ-a3SPpz7-P4RRxEwI6tx4BZ6DgmfoMFS5XL4LIB48uu6LbZtY33oOW2Ut8FvsOaHYjEwDiJYVAnwLR2pDC5"
"zmQYLGAtTdw5ec1Ae8puL66gwwDHUHe-Up0sKS2OCTwRnVPN19WvuNUU5YP6qwxE1SFE+WY3EU5FXIxGY6mZL8EoqLye4-YuqtSoHe3xXZBv-C-kaYpfmbuM4+oKYrHXFjrhKJ4x5dLMSchVTrZHbH"
"xR7OTEN+BG-6uuusQ5rRkxr86Q327Oygc+xaMys8yWh4Z0xQMR9lqOtnpPQc1iA3NIr580xEvJYAdiWXRhzrydsnf10sUxvNJ4NiUJUiKZvER6c-pw360wf7dBgeVZ5XR7uE4AwT6XTJuR9B6aF7p8"
"PvdzSUmCfjchzRbjWX6HbxwvTXE1kAi2j1SaB1wdf1E18Gb79pd56McgJHfJcfi7n8K8TrCGyZ5RZtl1hUef9bbUbemRyUqsAOIqK63gKabmcIh7KqrJrEVS7KMbKU4h+epF+BeGvCL7qUDa-s5oua"
"jB2nLTD--w8WglZVvFod-gCqC6aY-OYNYae4mHx29mJglfAo5QAhJRW2-Rgv5ugxFEebiXEnkTbSVbxxtqUcAjkBNJwqaASoCpyAw3wdMX5LLcceK0N862mqn47RSPfsM+ytSEAWI-CMg9jyBWysEZ"
"SHnnuePMJD+rN8SUO0tI950pg58Y01x8v0MCedfGcoV7yRCdq9kNJiItBddgWyZBZu0yhMcaawSaRkH6fVKwqi03pQHLaExTa-giFUUo8rdpZKI3ogg7TTmuMgsB1vYhJuFWEZStXBcACthEM6nCVk"
"F9E2wWQ3zYTmmDwQoU7JASfLiGHGDX2ShuD7O0MlajAePin0B-5VrAScutfteJhgqqEpsrqsnSsEsapcUuQUT8dYtEw4tcCUn6sd-mZwVhPSOxs9h8HbyzMbGUK01HTYCIJLR6YqjEEAbSw4WAN46+"
"koCeNY5pmOsZvJxPdttWApYEFTQeqgD171DqNrihQK4b5YocWf40bk0wLJpi3WiZmtHQVoItM7j2RH6bgiPjgxPMsZS4qoM1SeQcZ3JquTVQIzbD7ggKgSZ9PeSpstnNuS5eqalpJKdRHImBzZeucL"
"8DQlB59xmgiyG3OrYMaWShgWLTCoYxkMhHaCICMkfogN1ebqYDpmHJ-wpAqOhNDk4YZzxegom2h5mmhwz4Hxqy0Ff9qOLObmNBRvA0QEM+hoHDYuBcM4mDmpGMYXOO1pb1yQbVD0H5d5-W2gKSdRpe"
"EocO-pM6tYTikOoPjmkIVOlCpkSLStMV6OWC1FRpnlZGXy7Ubp-CVUrxd1wJuPfrpCZlpqyveepnVYUVGZ6Tokhpt-rc-g2RHLtC3EhtPEvJy4GJqOnXEPlukL+KYh86tjNleVYw75R1u5cVswB6pU"
"PcwL9LTpRwGOnw4qa7cRTw0ebksCxCb5cDwMn8NKGq1wQMipS+MjIrteTdVNblJAjIolrptlMA+zE4DyAv11FgoDfEDcYwEfYQ0bFxArrRYzli91pnnL4uwYyLYZ-39FfJP+-sYgfVv4uFv9slNQFJ"
"B57ha+CX-g5GeCy05H4DRkFywJgJ5d-AtP4PACbB1Y6Se3eFqZxXCsJh6OCJ7Gcgj5MwvTlTkjFYTq44hoM9NKtZZYhRuOmKzShNW0m-MsxbCETw0AMr+onjcmqOHHkPtoAHFf5dThxIunjO959EBj"
"XwjaDoer4WUO-EcNF+cljeNQTkZXY0xn+q4azmRG-mJpE2F5wHqIduWEzzMqCHcWD8rHPYWMiAshrF2DuUfwT5JzKVQFh4jUDnDrkerhHsvUPGEygMogFVJKtNngGgF+QR3VhygwPRMNI4Yw1gIYRr"
"0AHmguAvnmZ1dFG0dMAo2mMxv-d8DFMbVmRY4PTDCWA2Uzli5Nwf52FqJeiPH9YGEskQaqjUX92+-o7KAODoUC4kcjW1VKpfZqLVk6muNZYibKJwrNFXvh3rbYHnMdoG0EUy0FqqIXJR0fxtN4WMoQ"
"Ly4VMIA7leaAUXQUUMlXQOOWIBX-P0NaIA0J5R9CiXt5CQvhIOpUww74bdDPKVBLRysdvL6RWSfhCG1-VouVxl5WLjmaKt0N3Gw1ZTgAqjJgoWCO4WaHAWHWRF3sYP5qImrMyMKSdVqDIZhytbJO5e"
"sWqI9od1i51xjLIXwGmH+gqqTbcsySWTDJcnSI8SYrOfWkuqPwm6OcDYxFXEtgCPCMj--sfLzoCDeiGMblPcEht9G565rYZbp4XXKxKqrcLWEIeF6Rwo-82z-s4aMHLHIOC5HF1bQ2sPSBUQWhY+or"
"h7A4rNizgGIyXk2xzEYREkssc6A6LlEkgnbWMN5OBEpEVV5m6nid-4BlUYFUDmFib4wlAOP9y3wKVtjZ4Z2bYyKlkXVHEuDQ0Bby3aUvLXwDLzN5KS2NAtOoB7VVGaHFZpJRCdwbln+TDEY4+FipTf"
"3lSUuvK30YKkpyCl8OD5pMfwdWNwk-KVEHBbD+J8W+Wid0EJQpoS2cgv2RCOslu4O+UHqLDjphPmHPWtWrrOanCwAC1X87R9AZrjDp1zmoDA2OocFw9FOhKWj+4n5tEK9DZhg6DfqIADLwblASbPU8"
"uc-h8lUcNJvBcrlpzqsHsIW6TEcn58K0V9sNpEylrRihwZ4yE4LY1PxnFYrQA26BIrR5fBKMnFs3KIlyD8zRmzX8OqbWCUEWas7bdh5jC01giIOUREiD5SH7KBtZuSJwBx-m022GdxxRv-mKyMGA+g"
"f32Fkofjci8-m8QCVEwA8Dl7S9F4VXqfRZNMYAd8Fet5VDzhMZCkeJ9F8LBOAToU4TgEgpLqVE4YLQU5pyq9YfXZQaJLGQLcTI42NgqVRa+rZhGoaKUSnhK3n6oriYss5tII8czrF5qGw+n2HntTdx"
"bi7pPvpPhMDNVzAJVATqGOrZE6K5QzaZFhg48NqRcXxUFIG-qYnsiwEiLGOjysX00omUfEIG5krRyXO-H6KSaHTedsM+aOdyMZBARAsko4epurGyh5PWaK4YkUTJkOIEdmeC5WyxITZHWRtuJLsSPD"
"t1jbR+TnvKzXUXSZuDtFhRqT1YlDWEwDeDqLQ4HmBwj-c0I8SFA66TZ23yCUan1dQrbAP6OTMY6ZAl7BrMaUC62n+64XGaezkNfJTZZgMIxmfyI1gWt1Mk6aoCm36CNUEHluipdBlTFkJhJlsA4iSu"
"mH2mhnJ2AD0PHnfk46Q8ZNYLls0NxhhT0VKWQSKU6kmQlPyF7JBk4cTy-fYec8J2Mj9THr-EykKMxlqn-+TJO6OnTDorVy+mdYFL6NFFJs9cZmEjJbw-7GOA5WDlrPzGsXayFq24DiDx7HD8ypLnHE"
"7fp5OYR2PE-v2X+N4ORUDyb680Ofl5Hn5FncTElIbZFKVmSfAJOZ0eByiCXk72Ri40gkXq03K78f8uMJyC-cf-A4cGM6O4530u32LX3cmNw4rgxuKCGZg6TwebHl9pV-52Nz-q-8V27K5m3XOeJ72K"
"3WmWep8w7F3ZXifXkgCfE6Cn3uTtv-4HQ-3tJV4hypzvhWJNBj7j7HOaD9jyNsn4zwjeakNKxJOsz3vavvd-+LxAybynW-+Bpg6uC4+j9FIYaibG3y9sZb9OeeeNjU1zxv53+n8rDEsCdvxvoQbok8"
"PIbBxo6xVcr5tFpgqEyCrk0mDoErmRwbnbOwIZZJSme44jftt4wPu+0wrJIFBFoxORZUO1x1ALAoQzQ7q-1uUFgjwG+DyKYh4sftaezsKrOK3L4dkkATJ0PFBOZAruVvx0YhNEs+FqAoLId1kby4uP"
"mYYhiRJfvDb2EIEzaEY7b8rT9DFHc4Gh2GWI4WTimANJIxI4kTv2Wkxuu5UnkyCJx5Ir626TZyiFXOAOywEb1mhgZMZppENiiREPbYnx2vPfrLbh8fKyAhKLDl6bXnTA2eVK2bQREIVKUlUWAR-H1G"
"NJ-huXixaA5jlamAHLLPSfUHqPQ2FRkhOxTE6nlqEJqIsILclF-JQZOHuIk8nG0UUYlmjlHf+jDbVchGRVjIQfl8Kl5apJwfl4Nt5P7eG49wcF5uMxOgS+n+r-0ue-0AKWedHTv7ghfZcK0v5b1dnO"
"wdertfA8YHGDiYXwseeWxonMEbGm7XOThQVRj-dsInJiMHlfJ68jOLJ1bBcvLvbGpW4a8Y4Gy53+1QRXWr+l-M73ofyv83M1Umym-8PhDz-PVwWjh-g5bIYP9b5cp+DYRTzFitkb7f6sNmsRx3OxoP"
"AwaLidmdNzf8nTXg3yG+2-8LO836E2+5lroWeKxBdk4tker28RiPhA1k7MbdW0U+3bJaRP-2KMcCi-zufwJVMU5vyPGVU5k8Y-eysx-m2eXw0D51B4Hx4mrxvpZLqc6NCvPLn2T-+HGyFqCzRFaNKp"
"kFVRfu1Uj3HrYUCVNOpXgYAG6mXLNtw5O23f4X+tQERcC3-h8ClvMTnu37sl3dlrI+F9-FqqXk8UWDi69VM3cNxnPhymj4qDsl8ng4j6sNIXNbZloTm-y3g04Y3Gy4D72s2d2wIYSVEEs59qDkWHek"
"d-3faxP4X9-W-Z7Q9xf9LjmzqIoib9uNU5D+P8TofI4eKIovC4SS3tH9nE12E4bV8HFunKKU5URzr38Cw3mJpuK-1+5DufM3Kg7H61+6kq+AiJ5j8jjwASI7q0nfH6OhXeB5fcm+uK-+5ryAKP-yJo"
"CdgCur5WIrIr1PC51mFghRfzqgPmQ-t8GMqv6XN1znBlTS-R2LS7wlXQrkP8-D-jb1R-tQLHLvIfxmDi41SPw2dqHBIqDUl5QLGVnM43-Bpx5iWh-DrxtdZbihI1W-zRqKW8-yZkH9uJCpwDGjzheu"
"yFvnQJ-z1fRf+P+tzM1+LZf9z4mv1sDFbnHjf9O1RHog54kpO+ZCE+I+lCLLL4Xx9DP5M1zPjfdx7P8zhZvog9n+vmFDXmBhn7mP-CmdB+n-wpYuem7OqndxWdLH6l-ZIOIscGOAHZRN0ZYU-+dWbR"
"eWnvv83kLf-ChVQKJ8HUvh2bwVNLKpXPwAYZ3m0c-I+Fk1X5NivG-8eF-8rfoNv9yzFhBMExlf2M-IYzHicKBduigKzH+v8nJVHF5mgy-8-SdDs8G85G3h3hK082LIcXqbEFd74fBAd9QMDUZygCIu"
"7wU8Wefoy0QvOFa67qWGdjaNl1kDNxg0ZwzDMfYZZ6-Lm3KWHF4cSkxSAzkzMeDxUdHxQ1sROZwqRD9jhZPjxpkPieBu46aI5TF56plAmnwTAXu0y4-DU2bwe82eICb9uNP46qMNnL4DF1iwZbAZnD"
"MvFEWVAyB0nGGOaAFloqrZQmKzbSR9gbKEXys0oaswgOOoJpnKJHIRyMyi0BauLvq0YGdZMCILswbv+kwBN57sY5uY2EQ0yRnU0Fm4zmomsrdgnjQRzOJvaANEgUA5+AP8FEIB4aMqecixMIIM3I1Q"
"YSFiVH1okJaADIONr4xGT+bQPWcxVQ2NlQ4oj1gZ4tGsNPk5htKF6mSbSjKJPQj-znH8Gl49byoBowfsKYqZ0V78rWyYy0pXh-Fc2EYJ+Dh935nkfC875yIZ0+c+7Hb3w7BbheKcQNsZj4HOz3Qds5"
"6aPrH9-vxY-8zgw2UlnyHDoh27jsUrJ5otk8DQbb7uaocXEcGkoZEH-NW0TQQo5yzFxG7Wc9Is1TUBuqnR9hoP4OHntfC-1uXlA+7SfCQ+Cgv931UH7dngfS2Ibvf7OJlTPrch-m9PMkbKz1vcgg4i"
"TncXs47Bws9p8pTZnSz0Wi6jBZSBJB4hEigPkZJX-0a6cBBEGDHDNNAm2eT1ExzEs5QZ-x4Qk2VlOO+c4rDu5C9Si8t4nkf356J7tp3-7E57W99qv1EkU2bgD1PAf17PRTfYeMYgFEj39RANvK-1PV"
"MEEYsn8BhZvwtUgPRTgJAkDrazgPhxk5jCRqbpsBLvT5s8S9tjO5HLmhsPggezMYY7HSS39Kiae1m6uylBNTPtXkPWGBRwpQevPf3eFk5YPXPs+sLQu60ISJA3cKv-+LFRX83MZQ0iCBg-Pyq7-+Qv"
"mLe66nO-W8iFgalpuL9jFgsNJ96cG8G+QDNaLAE8rXFXOq9KA-O5tWEdDqMy1l47peNNfC-C4zXjmI4Rr+GtndeYbAn+EwoDwP-k99jyoZD08SEsn8j8vua7EZz4iEA0TaGew-NcXkbCMJ7350f6Uf"
"IR+NqUfLxzYTPGMTncy9kp7PueAlG-CU4WClea8RgzkUu+-w74PTeDfeVYepy26pf3ub4fkXbRYmcLZ+Nls6NC4t8pgf+Puem--yOV+7zxw8qQDP5UqaP7NVmrishOYWVkIkJkqOvO6OaZ-EQHr0ey"
"1OEUktGI8-J5novMApCe1n3aA2y-oV2GNPZ3r-sYFMEcG5XSUEXt74i7tdaExEoYp-Y-H-Q6lNEib6Y9ylJ95mprnWArY-p1t3wvVhSf6-mkRXhIAwj-8K-U8wfmaMEFliNKy8DgtF-q8SESeSUaDE"
"W2LX3CLymfy9kYyJ0TAJNP8vTFEme19Vx1dhGkkCKqND8amqS1L61NMY2z-V+X+HbE7ktFv82MbVcgaJ4WM2-jpJMVznHD10doSdtYaBSdTNfyPyMw7yHh+Tf5jZabwF-+z-Ex2oMsoZRsVMMBsMmR"
"Qa3DI4Ef19AQ7vh8YvkyFAJYV8HAr0mSGU0N8HXSHkBw8qaL2K1pGGWHrc7NO1kEzxr6Lr7Dk--A-ytUK1QGzocJUqYzI29SxigVEtcaDIbJ5s+r3CFbvcBosJVnwnoc31ilkCTQmw9XVwXAY7QdHi"
"TvKw6DD6cykFbu6hB+8osqx-3Zq35YPyf53DsIhJhxHmdllv8Pw9BPchczGCL7VBUejkx+P7Br-9-EO3kV-1-p4sc7lLP3PprbGS-DDEPAHf17Dm8pIndOFSfkcz9rdxDbKvtryvL2TbLgiBBz+7Ld"
"6eURWmBAbv7WHkeOkssFRi4D3u-go3GQCOjaS2Iler-peDqJ06uP9rVvcs-33HgXXE4qwAyfZr0iXkcwpHpYC4rflzMJQmcJYe9E+nlnzBppRHEn-WwYpBo-p7OXmMUBr1HvSBC1pSwWozFRgNSkPz"
"F+SkfqcTG-T-ZxOtCtp7-7WgNY-+N0hmHiZoLeW8jt-N-EzImeewDLIv3ancZzWbWeIHhqpNcrQ4L52G0A78zcf3eD-0Or-37ZR1-z8ipS5DE12j1AGn0NZjt9P4Q9+Fw6PQL6FGN5YUZ+dZxQr8-d"
"xJEZEZ2l5GsjNfx8UpNhdGN1GMt4s+Jr1jvD7Kkwt-ENnH6vAMe7hiUmSlrHL4BM8j1oet5m73S3SSZUFgvYsXBZl8TeuVRnmlv7+r+ZlMUsVM-8OZN5AhwFaFd9DijQpjiZkRB-J6iABkZ9is-mQV"
"wrDpt3+NXx6g3ZPP9yDzJe9lDpLbxBS-APogKG8bHP5WZnCwlqSafQkAM8bMTPJ4FX-J-n6OB3jo5-3s1UL-R1g0RI1sjXfT-bseHsT4ucpZQPxM7fzOKmtpL5E-EBo6Wpw-kSPg3W4Q7jBfl3ZrB-"
"6dVCDT+PL1KitsPdyAfZ828Crk+SM+PoydQVqS6L3APxcaEk2-8iT9+nGD9ufH2VFrxYEy3bR4XgWEHVsgDHh8zmf5W0b8CrgpGZQND7QLHAdTD-KiOIwiTepQvO38-KSYxKATWH4dS4MUGJ3Kd0ax"
"k14fw-uQ2mIFm--vQr-PIuMdmS-g9xSRkHHvxy39+8ggQO1EW2XmKxqGW+D8gz5P-9jLtW2ZT5Hj7vBxI-U1m9ah4TelobToHsPJiFXEmIHCfyNy7l-A13QxORMe-8u9leoWTP+p+-MCtXlyLJv8Sa"
"spt+wqVM6Fto3mg+HS-Sx+idcFttqNtFchKR6AKT-jaSSWDrL-W9ThN--pQV8wj86JZZqr-Xq4wTo69+MdM0krwaO1eJZkmg48gF1b1ok7kxKwrC3s0JWotIWzGDvNwQYUMpnfQkpFHv4N-8naR9bC"
"3g8AZbThb8vQ53hcIf-y5k3b6dJu9LQzliaPzYLScmhgi3Gz9ipxx6YJdD+-5Uv-iWwy9-K8SEwjjjLFEjzdAkNI6uPEzP9WUdPC1CQQdHgClPIm+D-WvYiz5cK8brUN7mXat58jzQVXjaK5BwnwNQ"
"Z97ARSL0NmEwTf97B4Pg+xlPhcOp6-1pkPxiqb-4FlCJk5jk4SlkR9p-6v6eVnhsC1xWZik2TtdrWxhfioXiwdZb4aIapCT-68AHSSDr8rq3QT-Ih8BwMPMyiKBhbLQxSi7dNSrIXWN-d6urYQMHCj"
"M2h-8TbwOnZCi--Vw4PzuzhyF1fCgEW54mCEJ4LlTufZWfCiYF38nbY-+JPYYvhHbSf-9GM-W2eHbZpQSasqF3kMXOSkdtB4OhUy1NvGif8z7vgiBL5MZt4mC-a2GvXAuczrhARu7N---KhaLC7R94"
"ub6r+X9Lo+fLFSGsfAbeASzoc7svIoMEzQF2wQQe+nS2eYhKr5ta0OAIDIVVNl+72bSCluFcZNJVZVAfB0MPHSqys60aAIusT7SLICvjeHPoQaqguHpSq-Q8EBp4ofz9xgqEdDcNupn8ijGc2tOT+X"
"3JWS93bA2VJgfAmQv5uB--MzFQA8SHdTP-VwEt+dki8ScUNIiE2S3biJ7GEPt+3QH7Ucs5MhT4-lTmaXXCchljOWwB0Z5XjVAta2Q9Pqqgjj7i58iM5Jy569-7dQweLa8HwezMxTKaT+wAN3lyoywH"
"guKW6iOc-uYA8JyuJ5EZAUOkN0Pp4vw48wBSTIAASLI3--n+L8UGuiHw+N4wOlt51BARnxg-InwABnExFR+15HDWql9UI3co2ibHEURudyKOK2rTYLmmv3frZ3-9vjGs5MyGxj4GETUXmxj1jPfMj5"
"CFgDnFSBQDLCBtmq40VQSUdefT8V-N82qNTI7OcHuczgNlm-auk3AmFPK3MSTe-uR1gm+bGuuZ-q2ii+RqjH7s1srfw7rKV9QjRSgquw9FpFszLYJSuxPCwzHvdtFdS6M2Ltdhn2AJTWOpMV92HL6P"
"y4FhHoc7vOWt2kfTT3ZqGE+79SJPxzEP-40RMi9-6OoF6IV3kqmO8e0fD942VxskU6CPPJkKyeKRgXDaT8Fqd2J+BOFlWZQDV55dmzwInGIrDZsZKi7uZ0h0EeqWkhcp2OvPHMt-GyumemCDLQrMzq"
"v1ISIPKcH6eYz0m+xRPMq+FMv5LSHbIZpIFrFi5i0qEFqceBh-25eQx2AkJb0vb3iHPmP4X2FETwnvf4PvdGIdDvRnOautyH4DaPenNkvY14bqdHMjUHt8FLsKBl-+5v9PbqsshFD1dNFK9ngl1JkI"
"jMyCK8u2EdmlYeU+lSb3StBnAzl-RWlP6vIopRJjobkqKqgO+ZMFi-+BtMWqo5gW-K5HHtd24ExJHJ6-AhWReAHTK4Zl+YVWkB4awHELGsPbC2BgunkJOX+JeQEJwtLF6LcYbntDu-ZxSimWDnPJrH"
"B6ugwRXw8MMS8viaRpE1dNHjgpaYZByEfDBZ6F9m-0kJdbY0ut0qOhMQTSDOpj-UExOaYaWSdnsdjp6-eKdJXs4NwsgZxp-6O1WUCr8uMdbqUyiLW+D0CG1UanUVyaOFaE-oR8sjiNfxXa1I7jqDUd"
"rdkfEpWCWlIgBXR3GMWY6Q-1OD-5OWwfLLKH4ulQQU1X2Gf1GSG8GOB6TsckcRgXGm0Kr+L-K9MJ-T4M0YrvztjjElhYP9f6KwquJ4h0XSMuVpkOMUoGJBhh8Ot3kMTQxGN8f7FQxHthBlhP0O3BLT"
"2ieCIX8zzKOOmnZQ+QTaPbqhTf4OPgYq+uK30fk8HFAahwHaR5HACrrJjvHzNMSxMizGpA1zkmbQOMM6D8SgKwYq2jfwMKWgJy2CZcD4FXTi1DPZwwmXzjAEBdcCmFiJM4+H3QrGFhA+qLTQbo6lOO"
"-Sq5kpEV3+BkJ7n-E5ofRrXZqgv4AJ7U1VhK6fmFUtvedR5Suy21kQQgE6jsGvBF8mGywP-zM5w8ji9LoT6pyjuSobJVNM53xRbh7KszT2qAefXiq4QGwrjTLPBwJBE4+NHyBqCkM35fOWEVCdsYQ3"
"8Z+dBdFMC5c-KqcDQq+ZmDEXCDaPR2jPP-jTYtZL19AC0s9gP+lFLJ+Jg6hLiREoXhruDaHDHw96NqqDRLfn4X1bB+OcRP--GgguKQbizLLW+AVD41KXFBO1lH0ILNs+W+dB1RkgS0-+JA-wLIbGYD"
"7VXYyd6EJiJl9SMYLDKAFJ1rqZYnL5YVHAMF7dKTTTrUru7O50vw8KpyDZJ-4+ilhPD0gVumtyc92-7eE4UFzZauFXgVaZ-iYvDPM1wnkTFYGog001qVX4NZEIdVgOvQnvJ-t36yMK-oWIA-ZtFNou"
"meJtj0d2NM1ybkjdQYhiQ7JRVrwwAR8eLBBYgXo69jfThuPQLcrIQYtXLJ4UalY+PzqfobZDSr55n52EZn-mRKE7O2cnBkYjT4kLVZVO3wTHUMQ63ZfVyLhIJS5VlPaksx8Tlf4dBgAJxrQFC-NDuC"
"dwXufU114XCsCYAF3Lpc8Ez7W09TMbZmh-I5-KFkf-425LvOXT+boYUKuWR+AicifDyzAbqzluXKwEhFgCMh4v83AioluG7Xg5nd-Pkx-GMh3cwL4N-PixsC15eFmru3P3s3blcJFKI8an7k7KGtgz"
"3avWMarHJBwFT9yYTB6us+H5cBf-7svNEoXJh6Seh2ouAgqPHnF0tZyhH29KciF79GG9nAKfYjKHlMKgjwdZr6UfBX1A9tghISuAJ2nLnsGXhZ-8LoX3W4KBnz8FI+dRNv76MKROH-p1wbQmKXUkFu"
"NB1covgl5AzTfJnXQg-2ODOSGnutV7fn-mVwYrFHWB8XyyzbVIg37nMDKsDMxZtn-QnwpoYaC7DW7RWhO1GP8seff-4HDk4L2bHE4+tBGEfobDJpFXeB3YyNxFbE0kIL3Mqe4bd-7FbvbmWhPW1IyB"
"+5Dl+UNM-1J9kM87K4tKry6yW86LcZs8QR4q1ukObqfDhYBDZP820hoXTVGIHMEHzInZpIvMe79PVYH+xR46QY7V1hJhuDZwyybn4Qisq6oj29mWMi1NCMDqB8qbA-yPIEL2LA2b9LB3EMKABpfkzT"
"0niMuVlRmvWzrzY9zbQ92zlk-Z1rOVZLqbVGJxTBsE12KHRVDQTC7jgoUSjZY4U4Z2+NrkE13rp3xJK1AebcCaZXPQCtFh--H9wvhDKYpA2em9G3d0I40QkXDsQqOCHYfF8W17JnDEXTIfIwsqTvIa"
"Y1cnLVhmEyThdO1snW1eez+KRmLm3CyUMP-OwkWCpv2oHwqFtkKarICfAQofm0xeEkjD6i9zmkcbNEvzNckXwGbD1n6newbQaMUV9PDgz2+knAYUZ94DR1sz-gW8MK-5c02sq1ZooNnYo-RppiJX0l"
"W4gFUZOpYFgVkyKP1ouzHIXUlM6J4hxnKyUaIFbH6UsbIwKtDqp-F1e4HQZK8gV3+7keHgGXyzRHl8+tfBM4i8YJOKOHmMdj8cjQTSrjwYRAMx680gVYUCJzfhYddJFliILl4QjOVpjjhIlfQPu-Qg"
"CpiLwo9cOywfWgBDEQZKFvSzdpKlWAZG6KA4tG4XPJ1qaRLY7OLoQfq41yRmHtoVYTPDlm0whzuUmx0N8WOi4WawGMNSTOFaISEkaxC4poKb97NDn8cIyKDhutg3yfrnfXuUU2qRbPHkWJL2FZJV0c"
"EtA0iWMoxo0zPpHkXS1HMf70i5BRsNXcatohhdBaP29BHmEl+wf4Uxzo8U8pl9TY63JZVEeDgiqtIwOrFc3oMbBhsA2tWFQzMf8HA3s4w2iVYlbP4uWJLDHvlIArexjI1UIpximiRVekKVZOYGwCVE"
"84nO-8GUUiALw9Jx2FYA5WIEuT+WipXCqHH-BgDgEEEx9pPinIJ6XFltyAppGnlnyWL9iBkSCBLLYfKsLAWadQREFYyJKEkPG0QbAIauLmpiNVwFeYjFwT-q42IwmmS0Ezwrgz5tgXkIAhng3tbbNs"
"ZKDMzeu0OzWqtFEd7SqkyRN6HCwY9gLQUHo2hiLE-zM6v44Y2As4Ik1qZSYnHhWXhkltfjGQDGQWG9GbRhJaY8Phz2XpJL6u8jrJLwkJDXh9L4EKDch8TTCrILNQrGDD7o52zwCvZFfbu0TPP-968T"
"vhfU2zOggOwph7WNEHcQmDVH9-UY+-u3Rx5oBqNxvHBbzn8Xm44UIFOBsvHFk05Aqg2XDTRnMw8GKAmRhksABCZIxEqaE66L6MHCFUNsgJhXoqvAsJ9tGmx1ceEWgGdRSYt8wKcuAE1gmjA5psTfR8"
"egYctFf5MjCaSSvo6l+bcA8zJKZ6EXShvuyfNp6B6MqZTb4cRln2U7-sS2xw8Fn8OPITteokoy6PVJi3LQvETAz93j5xYqycMnyV0B06R9iomQGbdFIPIscJJMITn-4USIuqKHYPrB8HwfCYqAf2Qh"
"aoAdfpBGGKP69bIw8DDTMkYQwkv24GKay20EcxNjrRyweU4QefATMrA2yJHQD0Q-0smoKeVSDY+WmIyO6mB0KxDGQEWPoYSMDYCTlm+RYUn-L1ORPgwpOmQmhY41uieZAhy6xbPoIIxUTgMUXpStuU"
"Jb3U609A1AwDDGh5hKtPLhW5tieUki7Oilkhv631cQg+RprE3DUH41VOc2ZoB+tGwJZ8HIwP3LjAgLKEYKy2FIu4p1Ga7xpIczbU8ejKLebTuCK9FEgel4ePrlg1rkUyiTS0BHCTwOPnFDyzjAzGPU"
"YQKTl2WMgr8cLKSnXKWCCUc5Wz+vxEgW4RYtjSP4OAFSgaFfg19nSsOpoCtXHLsq9nGwmaBS9QwiSrNuojEiU5k5V3AGowQ5OIeFkWRwiBXokz6SjfG0PLzTKUZPYqJdYIRgoFVBZmGOBBYoyBJ06J"
"ImIkBLj-Ux4YyfM3vRmmK9Y+nPQi-I5mnAH6HBf1oWpbRAOqIwro+hEIVsqQhWyDtR5qYbhrWTGWd-BKXy6A-u4J0PwJgO7CQLuCSvy3LgPkxFt2dYTEr-Vt4ZVEVPJrmA+iJTDMXR8fBt06J1h0bH"
"C3LhhkiMyiWfa04HNzUAj06ogwsaIZ38GYcMTBVplCEnEgSRB4pWIGinak73JRBMEIEV6bahkyKGPgvr4ljl4DY2g+fMHn6WGY7mEhUeil0g0oaQImJ1+OYuB2nEqFU58vOtkVbTsTFU7oQnjYX9y2"
"tpp9JrD8Zxz7YPTi+FeRS2ra1oMTn2ZKWFqjGux8OaMvVXX92QO5dMhmBDu7xdnUQQDd+3Aw7SsplklHrG5VBAjcGgTx1ZrUIB0IZevt4Xc-iR7HVEln0aZ4Q68qKz53iSbS39aJrTvYk8ZMGATdD5"
"cy8Qyj-WwFgTtsM1MlCX+Xa6lbRxEXRoBu1Ntq5PRixIOlxIeKQKcSmPlpt4Ri6cyusziIoJIHf9vIyJ7QQ6cUYm8jNz2OgFEIMuomilwksHqmYgmzmUbDI4gHajhDG7ONPzz5jeg5MCdlSOXTz4Kd"
"GUa44cWqRC-+3lYI0tzebHo+tB5zpcb4fVSC9kNwTMdkC2sgV07DTkprVZa3Ggc3KljgoUtF08pcs091C+oMV32bGJA2cXCWt-WghrnzIV-IEIS6eWdsxyMcqL9zTkm0lyYVKohzf3tTKfH-ZhezqB"
"ZH8S8FGPY2J+vMiwsF4lCo59urB3hacd+VherFQgF1Q4FNko+kzWOGGGf+1HdSXlX3JozSzhwKAQtyI1MQc1o8YmbjjQoWhlBA3TgpFiDUiUI1T-AxbX6XVJINOGv6N7H5igZHEcHpXRkZHcO4MnYA"
"T5VBzedwxuxWPhf5OrZiCQI17WOMCC5Ki1YE8ReQI6ALgwU+X6RBBDc-rVSqg3LOPpS4UvYKEdJA0EgSIT+09g7WnxRITYyLMAFFMjg2LFHBT4EFIJVLuKoC5AMqURa+pewbiCis+BdKDMQehGCtGp"
"DHSAOoBKlmxNVtYkNWEaWsP8+Ckx6yW0T1gZPEiNaiBsDxeWOY2OOr6gR7VAPlQwpCTveZRukxohN0oMAo2AsQLCCyi4KUbpbVsV-ozyoyGDaKH5ubMoxhZrDrFmMGRI+pgtqxNJDet8+N6-Ja19QX"
"v5yjXyn-RqI0qQHSokAtuCqPLVsfz6siOIYQyq-71X-8ykWixag6f58EFAu9-GlsCS3sMNUQxaTPgdGo77cWkVS82TD+z6KM0R5XEi624riaMb5ElKNAPJ5eOIkUvYhA79TdBUSBfUi4LmxmsQDniN"
"Pq+C+AHG9MaRrEZEHEjAB4uiaZ7OhAEPNDB4lU-a4cbU-HUybtDK+lPlWwVm8PlWoCRvei+b6nXd5SH77Mm2-q0cID6+-aHdC+XzwwY2USTU+7M-n2PDDxzacabFcQGb3vndfu92D4MovJmwmgcKdf"
"6MauBnLbPj1ZXbAn2tD5PuFcnsf-7Mz3wki-HJGRvNOam6XCe-k-yp2hRtf-68v4cxcGlqW2ZP9PGfm6H9SaVUVItx6h+cWEh0OfULpzcAqoETL8vbBBSKYmFZXQUqS1OBrx9Feszg00KQLlyCzTvN"
"rh0Co4QP4NzoWfm2lAhW6vDthg5nLTk4hGphQD6MO+nkLf6oZoWKWoHtAJVtm4pkUrubMypYrX4+Okrsi4eIoN6UHP43kw+MJUr-gfLTEE2JH1+fiPGsevujgxqiq3UUY-XxNuswld4GDJzIKkuRGt"
"L7M2ahO17Y+R6HIhfq33OfQxMjt9Oc9RxKeJlfF9Ic-G5oMCOA5JxyJOEpFFoxcTX4d+8hZifTv8vUXD42FN3Svd4wFTU-xM2NMs2b8oh5----AAKPzpFF3CDoXt5GV5iMjz+e9Trz2okC-ytPkVH5"
"zfDcTHk7+CM4RSWSPv+HeD3XI1l6OMAozV5UAT3e7u8sahpkfZVL6kSpeEPIXr4mE1-1UldAqJPmcQCED0XA-W6kWnA3mIiX6cPkG93KZPmFbWbT73Rp7C53V4mHa0dRip6Hk5i6Nbs8FohPCizlMk"
"LwdDxyQdhrN7-B4U8yzCxdrIrjyCMoSQmPe71jk3bCC1ysrl4F6RJascRXJIl8q1s1AoefD4eRTyr03kjC-Az5MPUhV1od8-KY6mhDdwQ9WYhSp7iBb1SNSyMACQTjlsM3J9cJ6lEoIGK4st661bNQ"
"6N8RhDtAkCRgOQ0bMad-4ErD0JQaDYMAwkAHVKRyIVQiIV2ymmJSaYMHe3rcnBNNHkI9WsOhA0dBCQjlSrQH+-jj8AedCSDwML793KOfIsyBNwk-4cMU5E9DCd6QDAlga0HTMhzYt5bJl6irDV8kiT"
"VfDuCi+AcvQ5wLwMS1FsgJdpn-8uwnFg1faojJVaiK0ThelNDDjk4EFuzDQiTCKoo0yiFZOQpB0I2mFc+yBYx1CrhzefY4uwHhixm5t5nQUob2s4Jg8ZDQZWaWLgWjajng1jXUvKfg2uzLxeYmsQRU"
"ZB6tRLFpTD63ULhfs6-yQjPZxqdYXjbmd3qMT7aGA2lJ-+vnqurryJBYTX2P+akcdZL8-yWokXCA4XGd-m+DllLQpn3TA4MbsVkmpDM0xzL-DxpLHEJqj6i6n5v4blv-9Ggwg1K--gznM2SwZbfWYn"
"fbUN653qqjfMwpC9nj5MwHK7-2bCWnwCftWTnv7O3VgyYiJ0-gj42N6VPtliT7Yk-QtceryioXZyBAue9EzVKxnYBJ-RVmINYPAiQsvngV-cwAHUA8UzpgTJGBJbc34nFe-x+wPuwjLfH0lfoLPvwJ"
"cWHNXxVmzMFHFhSN6jHiMcku80X2wGgUlfE-m8fRH7DMqryGdjxl+5da8GvgBoq5fHVLxbplYVSHvTdwA34afb6oEnNvXdKcv5-NzeVKg+h--VHTOe8LsBS4lXDfDz+mfq0K1ABmNkrfzeGP4f--nh"
"FaSFz--f7RRPsvsX6vxQ6We8b+6d+CXwOwRgE2eKbcBveL2cI+70HvSflMf-0dX65tyRZRH5ZRmFjUc-VQ7lXPUpJa-HiPCfydAQjdIlzTjDHq6-6o4W3wfRGWLp8-Ak+9hLwlOonI3zNLV6WCJMx7"
"HPM-h943fnLdW6w0-ESguZAkzgN2zIxg4lQwztdCEoEKBeflx8UYdvVJgLFy-RebasXuAxo9jZFoSuG2A1MBfxAM+PSvyo0uIKRAGKOOSbCdPy5DlwzKI7sBqXzoyZlZ+AVQuGZyp5dJY5NDhhRmn0"
"k3d+HCKaIIgOyJJqF9XOy3A4MnEzQFZ-SvhBn41SQgSMqAgPJhivcufbrTSE828mTuYFEciqvY0VDC2l99kHUOvk1ebCloby6k1ioM7UA4ORlTiiBZvV0QrnyQgD4sQQCVpShj2SpmRnQn5taH1+Up"
"akqAxOrh9nnKZYJBbahQAQthcsALxJI4uHJdXdBcSZZL3pVZpGVfg8NL4oLeRkUxilTNs4I8VFc3r0dYBmHSiTfXg+L8c8qaQJ7uAXD2M8Kr7XzkW4hZReTy44bR2YYbJN4IJSjpcVwNTGy4U0EK-i"
"z8mm4MF+aM8u9K45mATBVDxShVI6RlMCnEo4uZpwlv--slf-yyqCnneKxd+i6TZijWyA3jUuARL6RkeB-9uSEYmZP+PlxnM2sflxFrGhZcL-PcbYnWHK+zbr-z6E44csf5P8XXJ8cwEThvQfMiAwcc"
"vkiwCvi9WuLycvXuVo9flxf--8AAt3-sgSwk83-7IBL8YVrMmy+Pr7v3CYEFHLbzbi3xHIraz8ZsapYvuMTY23FdSJFkirx84XPVKUcwVS+X0427AaZvKgchqxd8DgT0GA0A5-LLYpIVMQa6BRHNKH"
"EDP9FKHDju218n28vHgjhs-FgRJsaw+tgEw6uS+5JUdPd30uzWNN8LZGJ---wACkzGyaDXItvYK9pOzlAGiNaRIdLiWegTJPu6JtFnFkc3XrQqrgOukItzrLcHNQDjLsSpubKlyaiyyuRLp+-2XbOE"
"ZHxRXp2B6N3PB-so4zFHFPO+S9bsEo2eGP--k-3YEYMNCrNZLtoBFbaKPi89GAfPkdOi64t1rCp0Zctcd6V9LmwgsGNlrnhcocKT--2+biIidUgx5Cih+Hd0oocBfEAi9afYpoXkdyZHBLxZJ9qgzg"
"Flj8HgspPFglL5KU+bDdpN9H3dfnltjrxXlNuo9ZmPSVYYDUC2QfnvhiwYQV0ThnR4DwwLTVHolX99NPd6z0sDAvTz8CxR3CRS08cq-Ny5n7GLUcTUb05AUD2KoiPNEfhCFSBJtG-JwEzWzdedZ4qK"
"ISJSqsrgWLv07Y3JbwpG-ipUtunt3B6uLJW---wAC5eDGmotpUHS6OakGXDIc4PVEsC24QEvDzFwZWUqyx8XyJ6RXwOvEKswOH30aHS-DwBKF3ODp7esEw02v5ezSqojIXho-UgYSCMBmWmOe3o74o"
"0wm4ASr+2sWO8jdElETJcUhywQXb4eqaI7EbrOfHSeQDmCP3X3kvJAv9F4oWfeBn1cNqz+t3Cywq16e1XkySYewrNalXL4z2pToMwK-Uy2OPiAyvr8O8AyUDtsEr62KCjpz-VwhatigXO4dmxLFddb"
"sWM11qUgquOZ2sCHbgoHARDhL5GFJkm2lj+nD5H--+AAVbGRmBKoIyUYp9JXyXx4HXr28Arg1Cqp7i5oeocGRjxQ4S35D60WrM26b4nkUaiH+STUA2wmgiBBKv05KoQDMxW4P1BLUo7COUFz-bT-9l"
"lFWQPhJjsz-PGAqI+iAAQsRJKlQpE-5Ozu5huCzjjSuXYTKcvGP5ojU30eQf0Q0aMvQkSernha-6O1eNWY---wACs1zNvE3QjwzLbhkwZPiDu---PCKVjZKXBcKV6-t0gXXgNl6BI-8-BSkrkhuGx4"
"XCcx5+LIaHQRBqHXYq8VKWAWFoykoK6FzceeKto5US-iUFJOzQx+UcTCBdSJ4KNpRUfmwW+J2RP-4+Uhw7G4qHlLNCiMwZmS9RhsJbLYWahp1TICStKd--ir1nNNSQoLBRif2LKhmIDadYL6yUrWdv"
"bIh1Us+fPBpkXrww6Dav-wzHAf3C0Ux3W9aLYtu78+-4R2KCbKvY85i9DclV8kWRDy5DOGyezbQ986xltcv9nkJuKIf--HjC8cCKFbRgATvNuJR6TMX---AAM5ArRaGSJmvMY3z+TUt06wtMBip-Px"
"UXeOWOaP8GlMUpQeCM8zRS25kbmy3GitW4Ml1aBqohuRgEjVwTIBsFasRh6atn0Mie8YHOGrsxtPkK4NtC9t5f-H4Qu7KrJzAVkvJKZudDDBOVmsMv8F7dJjKgN1Av--RMwmuirUmZcVur9WyDg7B+"
"BRMY4liRkEzhX5AB5F3TFohnRihGBVcOpAD+SuvMITv5X161DBu0Z+8G+7xB6lWs2sk1Ok1xHYvZnGUZj776suv4PDe3fkiRa0Ab--5uYrg-nrtXZoQlb-JWJ3UPbv---xQCnH5Mmigvne309jqy8Y"
"OedK4n--doos-64kO2-+7QcTOm4cN5-LyadZDF1RD0fivCE92ddmjgQEjQ--JrhN2evBmKZPDsp-C3qaQ3a2cYkXUs3GyLVHAwaf-+TxiNF1iThKMpCliLksLWH42d-1aVPGjzkOzDEDZNQM-7+jlE"
"CsmKL+JXrVXTyoSZdCzDooDiJq5YHV0m9gHJNIvjUKUS4IHg0dAn4GARiVb92TArIGmdjSsPgZlyEDnylJEPIWAnzxksKg5sY3PzZcEBBwod2ro1fk2r6R-2Y0RDIGX7+0AKUwU0lRrDD7pY5G1l9i"
"v-zJNUK4VyNKmFTLHzapiFnhrUQoWf-IxJcD7UHUnRZJMTP1qdqZOWaWlVpi0LKsggPuYoUqszUy5OMhjICI6VyxnSE+-TB4mVT+xzEsZBmcZerjRGctaYZHS7VoRyvgaIDFqCR0JLrNFyFVRwUzCo"
"H--8l10hvWy0HqCZc0b8o-mKW2YxHG7oy-LOzp4gvizAF+JwWIsTKPV41cV-V2wR7iOo80rRwQVggqYh00gOqNggQsFGbVbDWCtlBYch5Vi0nFrnaMQYQ8pI9iDQAMgZMIL--tnZVTIYzBjrNEMp00"
"V1VOohLcj1dopljyasGGfVh5+XE1IdCrh0imsCKWr1ZEtiZxLhc2vX-p2ENGeNs78vNTAeMaXcI+Re-Dn1a-z0zAzt3bi5eXxcRIfN1Rf--8AAvH-hkFOp3-xY46+ApAa1VfTrnPwSIY01E1VZJMyL"
"VZLNODSoUThoOFqjAAij0yvKm8Q51mEM5TZ2-g28rPOIwZwcfqHxpNi5BAyKIZN3pgAZAdpBiCjkjkqA2RYj4HHok7JsKvPy8uLFAYy5QluU5jq42-TbI5ZhNcNdGGI3nFw9DNiH---4ABl5z1KpC-"
"CsjGsogxxQIrKuAEuNj4OsFIFn1X6MHFF+NZoQo8we6wg5xJoCtF6aRY2phtNeavOB1afH6bujvor0hgt1IW5M992nL9eHGQ7PHnx8vJx7yUnRTS---wADdfxSxcUvg+mM3RPMUUdB+LgjLmFUaUGC"
"PHWKJeTbPIonsBv5JyEG9n4a85EYOX9SfvECzQToU0G-uy+Mm2cnUWd8QeY6BKCkZzpIOrpj0MgSsYAjXvjiTF3xqk8UB1C21jSaODgxxm1c2ZCo0FBzeIjLZARBkgRWWxDmTlGfEzSo+UwLKYa34J"
"CIIBNs4Cu2CAqe9YwdpGgr7M0HL3cVbp0YBlMw7PEAhd6mfL570kFqRiXW8JmLjJyxRembB2Uc9AVXhmWtDA8f5c8fj14UzCplDcO-PuHyeS2l---gAFk9UQWSjADdPh5qy2HppZu6FTiAX0FHRAlq"
"rXm5cgWwrKY4GfeEycTLupqkd+Mn5mjtFBacIY5x2P8OjwmQni3Al+sLMABiHjsS0xf--8AAr3ZEBxA8RMMD7OufMhL4cAgs+abhTWNR2Pq48WBJibOE9k2AsEDUQg3Shzp8kW+AQnhwJ3DnZsDj-n"
"LSow6nLphjV7IoQQl0RSZTJYharCKhqslDFeEC9XftK15mHxyhrHIugr0RZbmU9hcQ2F5ceNTFbbwUoXDTssFoAFC6lDv0YojRVQybkwkuTbBlDw9NaB---gAFltAwjZZOEWxHCrD88pi7ohuVEc-C"
"lUTjlkt6DN3fUdPXXwoYNfRwst8FIi24BAy8BafVnKmkSZ-1WdQdoWIAQD3qUiMFoF1n6fDC7M0eTlE7S44qe6MpSX8MRCaGuflNiTMlG3jti8OLdGsaKhZplQezHfKLvrHih0kdtrczeZh2MtgLAM"
"Qjf--4ABUsUZXA7oMA9e6gllKjyjbP--+AAYCjsMl0UvBQPJ9HBuQ3zE9GJGyNeuxBilUR1sXAeLNj32AugSIM4ZqsqvED1wo3BYZjgpUsBAjeyxJULbqxiU+iUlvOoxlQ4FB0mxBpO7N+Iljwv8PA"
"YwbFY9u8rpRhFcdXhDJjvw0YeDK0XQKqku8-+2DhMaKNAno3R2-hyZQ7w1RkYrpUQrCFIFSVJDBsw3b84S8UCvT4--HmVjfywRSSzExr8BnBhT64JE2yYVO1YUuPEuKUaqEVGOhBpz04e3SryxbrnP"
"dHEYWE46JlcnFERNDlueviMPiyav--+AAWqjjJm5JWuxGQ4tPE7sGll46Tmp-Fvlw-zTDzXvRtRgE4OOaIiGHDSaxabMgXBKOH9Wk66jFOeaB-dsqxNPyy6hDuqld9CRFWRok6QDsCeMTLjDdbBU-0"
"9QjJiQj2B1NJiNwacHDNdu--x2SZvFC2TWTxqdQ----AALVBzIkuTGV19c7F9KnY5eNdUTSC4kYqdDxCVK1MkTBz4suZLYQIDh491OIl9U2C6MDbzuWTuQ4EvBIEbwzTWpeRJSltFN+CLtxTSiY5pY"
"kcCjR+PRWzapotac5-9tdrDPLgBQ3Isj39oGO5h5f--+AAamdoPfJnxZritD1c+p-qn2Ads7Cpf-8uaunohRbNLwbAwPw6NUw6y23NAG5cWG0Fk1EkX3MmaCoGC0JzcFVHB0z3FreXg7vlZkVSSLh0"
"kIu0RYAUtC1YM39HKQsgiTyEmRzLwbPpD5AQrQ+3GlDadBHhB1GLPvgf-YiKBBrYUASsYMbL2KuOr6BOORjDsJBa2IWsGJGCQlzjONOwaAZCHAZEW5dmHgJ6hNOTKBioxqjGxY9-EkUDkPHtEEHPSZ"
"QUBNC48RXkCZ0odDHwUCAo1-p36SB-VhBzx4E--iTyaDCIUghuVQnvcjBIcbycH-8yjiB2fpTLlAkVUrVdZg4CZehGCL+RepyuhIwNeLOmDr-GtXYoZ-tUbuXOgKVa7bE4uRII16QC5DEDJoAS-8DE"
"gEb2Fo2TCZiZePxVBDjS5PLtxxGQbpgLBIfgxNb5t8OgxhxSTBrLjrOwVS-riuSP--5NOIoXoX2UIp5qInaR5Ch4dgKdulYfviPYKov6ZBRL3HqQ1M4knUqwW9fXBA0J+YAUFPwVY14eiLCFJ9mWdm"
"pB4qMm7XEAirtBWWHlbOpPq7MjdMQTRTtgyEKGS34F+Q9--9tzEuZzVhkJ3RHGLVRZhmjjPmUrvhDZFO3qhtiswa1OxUFpW8uUlE86CEfz4U0yl6WNBfEHxcZzNbomqxuWCSRCiU6Rnys6RHbmwH3T"
"-5+i63Dmn8CIzgji---4ABavzzDYp-3f5IFWjJlPSqM75tkXJgiQQiUUoqwxVFT5ArJBUb--355ixM7LggjkmzQMB-qQBQbh0aS9q9lfAvqm+jtGK7E8J9SQmLzI7pO3ojgZEHIISLn01VIQ89Sgmj"
"RhlYsCdhq1bbMliPBlKaNZptXAl0ZZGCsRVHollLDRAAJWK4F---gAHFqXplZy8Ka7CVGJDAfikxkEwkbviBNSWcFN8Gm5jzZUBmZl3ZyETMgkq57z5VLqYkO3TVp1BtF+rimCZaQZEA3xZBGFc8WK"
"+GaykJn6NVPHk1c5SfjwQf--8ABC-5ID0k3PTPg1ZJggcmN2cdGmeFDOECAXWCE5Piywe6YlC65JhkXUx4IBTIRsGU3xEG2Wli4Y0X4NWUaWN8nWUt9RkSykwIjlIql83DfG0h6Tow9vFhrLNwyoWG"
"gyuHVEer3cm3DZDiy1FM9pSq7pKRxzs1Y44CXFcHEae5eNi0I-GOhUIED4xYiIpp4hJC7MLKVTelweUBqO92efVevSPZk1ln5lHVHIjeBZMT7sifI2OVib6ITp8JGi+7mjua5qSQC3lwIGBjU9eGaV"
"HSI-s4J4c2+beEi4JCH--+AAZLjmiS4rMckO-HmAEQa022++UBXiMAwH1muKMrpg9ssNr-qshkM5WGMqkj+PmRW5u8cJDpGUG3CejRzljAcPxCnfIIoLuRlRazcc-ZTXCwprzYSmzkw3EUyTEDEtkK"
"PBiC4Id27LOHj36UrBTeXA1A3XWL6RIIjq6Qd6RGdoYrmd+sZMvGMYj4pq2OucQxfMQ6FUkvhuwC+JNi0Vb+VEhezNxqLyjG-CBseJLMRUIlrdTBzoLEXFNOlV2YssiZtjkPBLZcTMtUubZhqWjIxX"
"0rN9bP0a85B-RVF-XtDtMsvuiJX4kx3fByMGTclnGXVgh3BVbAuUy0yPmhsna7+EfTwsmUjBG14DPMv4ELFgxicuLMo-Vm60copIxQ3wnFGi+lFPGILV13018YrQfZHl6Z8LCDozMK2qQiS3FjV05N"
"NdePg74jmu0zHn1ARUQcEsiQcqrmDvsXtEGbCrCH4CCUqCMldleiKoOt11rngSCEVVf-44-gB9fPkbfEtGdWTeJMMM21pB3PmtS80J8nIu6wxP35ddC1NH1WAwZ4ee4apxSmvJejUTbw1qEdAzRjit"
"WnSOr7Y33+xFAmAEgtPI1jYg2GYZs1cr---AAMNhPUaUJgdFWcVfFNJFujqof-BbNIk1ssUHNYqwg-9PJvRpacgkO2kD+DHws1NGdhHB9KcEw5tLG0oqAWLTJl4jOESuqvu9GNCOfdYujxEQ4oXHqp"
"J2YYFWvspQt+ZFJK2AVZIGKiDNFlhYAqUaaWvdaZ5aIbkKN-8lYrLhAgUg1U2mL0U8WrD---wACoR9Anr3zuDIGS8+-EVBgW9eEdE-vvlow4Bd2I-Sae9+HHYC8xcWeGxthw4TirKWdjwOi2OWMe8M"
"jbVD8GbRuRJuPN6PsUI+cTFz5RFuNwzmxjIxz4f1ah0soIg+EomOOq+VH10F0---30WlbMzdbE47FekZ--XVyJng04Rvv69abw5ORfjQYU4kbIHBYCzoZ2MEmjl3YcvQg6gAx6fPsiZhHHokKkx65m"
"aT2dlA-Di0X7Nd6Rn0GU6coNOuZy4qL4EkAIGOxgsm2Zz-+eSlIrOf-qhsY4SLBxoo8IWkqed4dH---AAOHJhAeLop46bFrr04mSA5V0Uqy3--BfkI6YSfJgcGEQfw157j381cme+Nuor0liLKAGTa"
"xZJBElFY3-28N87N0dfMlXapOz8SlFYJh0xTr9LBHJWkJQWef+LSSklEBEDMBYx7VmCSoTGRb--FmxSN6okyJO7LEwpb97IxxrhRoZqj2Yyr0B2EyKRXWQxEGwC4s0Tjo0aaBoRL9WHjYpHZKChcBD"
"zbKVOGT65KLIsx0ST1MeWIw6syJeiRpRjWNToVoBDyqSxNhWqJezhRTsDhxnewKRL9ybSJoxV+bMkHbgqQdIQ58YJQQ5FfzbH-50+sJwtWEeiDQTQxoO5FmnMqKPEPEiC594cWyIDwK4qcjzrFcKOm"
"2dOFLwY8pJGIsqDOaVBj1YQEbCgxPn4ECXTv4+cjFq9bV6Bs3GkzsHMFlrK3CnJpcFiQbHz8IbWiCAx6BdfRHwri66poYSPpUvcTAT43CtPVAEhDYOTlE1vfFF2ksrEQKTKRPPUZ2ZKq4AmFNKzPjy"
"IZTwA4wswvDi2sz3ecBU28qHciBJOMw2BvqU+MeMjaLHysHirRO04PynI77upmmCqzHyaUU2HJ40XRoFxffye9tmKhtBSVltBTGLJ6S65DAojtomaXa6UbEyALqbmcms3N1c1gj3FCmBlFFv4SeyhV"
"e+DwGp2JiwjpOm1I5ca1X7evOLkgzU6XbvNp-l5a1pSoA0fa8NsxRWcJb7TOjDor6BPliZTVaOVuQRmpzdhP0yXS-O5G2ieI3Wu2SQYrjNjwFBBgA2e1WEkcnbQRUbrK0xeq5HKZjxPPjG4rQE9qos"
"jUrLSh6JlPyKSuN2VbEw2zlU3+X0vUyRCTK8207jSwUwwzubEk6mqbK2WZtlEdC-K16p2qmsXAh6InNcqM8meeSRiVNWp64Wtw2LyOhO+NKpkuUqDjXD2Sjd0PiOmpCftXKpn9kSFRqQn-+KFTEww1"
"LUbyR1pc8093reedlJ5Y3ILAk68+eNU0SFLjx2LSpDLGPbBbCe50B+SVanOTrjjlSv-5JIWXwqmdXQhtZ0uVAzN7I+V72OSkyHRUJgPSuArVMib6mPRVowKHF-B-5FNbCdiU5e5CU0SxSQQLdKpRUN"
"ddBgnmwywTyf-odA3BAum1z1zHjS5qZnR+6ZNK1JiQuBzmKurYVcioolLpU86V-mgdhwMf54HowVlZ-2WTJX9cK0zLTxfLMdrJoLVLPy4JFPsTRP-4okfuXYaqRqURqcrycEzzvOl1GK9kTzrrXFAn"
"Rc6lsdENDkthVqokqYj8cMSYIDtfVKV2JyI0wrt+Gr+Z0EbXB---hVxRA";
#endif
