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
#include <cmath>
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
// NO TEMPLATES IN HOT CODE: GCC instantiates them at the end of the file, where the baseline target applies again.
#ifdef CHESSICAL_DEV   // development builds: only the x86-64-v3+pext engine (4x faster to compile)
#pragma GCC push_options
#pragma GCC reset_options
#pragma GCC target("arch=x86-64-v3")
#define CHESSICAL_PEXT 1
namespace arch_x86_64_v3_pext {
#include CHESSICAL_SELF
}
#pragma GCC pop_options
int main() { return arch_x86_64_v3_pext::run("x86-64-v3+pext dev"); }
#else

// ---- the engine, compiled once per CPU level. Each copy lives in its own namespace and gets its
// ---- instruction set from '#pragma GCC target', so a single g++ call produces all of them.
#define CHESSICAL_PEXT 0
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
    CHESSICAL_TUNABLE MovesToGo = 40;       // without "movestogo": the target is the time left divided by this (+ increment)
    CHESSICAL_TUNABLE TimeStart = 200;      // with an increment the next iteration may be expected to end at this % of the target
    CHESSICAL_TUNABLE TimeHard = 300;       // hard limit in % of the target
    // the selective search (Searcher::strong). These do change scores: that search isn't exact
#define CHESSICAL_STRONG_TUNABLES(X) \
    X(RfpDepth, 8) X(Rfp, 75) X(Razor, 200) X(NullBase, 4) X(NullDiv, 200) X(ProbCut, 180) \
    X(LmrBase, 80) X(LmrDiv, 230) X(LmpBase, 4) X(FutBase, 90) X(Fut, 90) X(HistPrune, 3500) X(HistDiv, 9000) \
    X(SeeQuiet, 25) X(SeeCapture, 90) X(SingularDepth, 7) X(Singular, 24) X(Double, 25) X(CutNode, 24) \
    X(Bonus, 170) X(Corr, 64) X(Window, 14) X(TimeDiv, 24) X(TimeSoft, 70)
#define X(name, value) CHESSICAL_TUNABLE S_##name = value;
    CHESSICAL_STRONG_TUNABLES(X)
#undef X
}

static const char* NAME_VERSION = "Chessical 2.0";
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
//      are clipped to 0 .. 255 and weighted, those of the side to move and those of the other side differently.
//      The result is limited to +-NetLimit centipawns. That limit is part of the evaluation: thanks to it most moves at
//      the leaves can be ruled out exactly by the tables alone (see Board::LeafView)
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
#ifndef CHESSICAL_HIDDEN     // (another size needs a network of that size: -DCHESSICAL_NETFILE)
#define CHESSICAL_HIDDEN 256
#endif
    constexpr int Hidden = CHESSICAL_HIDDEN;           // neurons per side
    constexpr int NetMax = 255, NetShift = 9;          // a neuron counts at most this much; its weights are 512ths of a centipawn
    constexpr int NetLimit = 150;                      // the network adds or takes at most this many centipawns
    constexpr int NetRange = NetLimit * PhaseOne;      // the most the network can add, in the units of the scaled evaluation

    static int16_t MidgameTables[6 * 64], EndgameTables[6 * 64];       // [piece][square], the mover's 8th rank first
    alignas(64) static int16_t Features[12 * 64 + 1][Hidden];        // [own or other side's piece, square][neuron]; the last row is zero
    alignas(64) static int16_t FeatureBias[Hidden], Output[2][Hidden];  // Output: [side to move, other side]
    static int OutputBias = 0;

    // both tables in one int: midgame * 65536 + endgame. One load and one add per piece instead of two; the sums
    // stay far inside 16 bits, so unpacking gives exactly the two separate sums.
    static int PackedTables[8 * 64];               // (rows 6 and 7: no piece, zero)
    // [piece index][square, white's view]: the most a quiet move (no capture, no promotion) of that piece from that
    // square can add to the midgame and the endgame score of the side that moves it. The phase stays the same, so
    // blended with it this bounds the tables' part of the evaluation after the move
    static short QuietGainMg[6][64], QuietGainEg[6][64];
    // the most a plain capture (no promotion, no en passant) can add to the mover's midgame and endgame score, by the
    // captured piece: pawn on its 2nd-5th / on its 6th-7th rank, knight, bishop, rook, queen (lanes 6 and 7: nothing);
    // and the phase the captured piece takes off the board. See Board::usefulVictims
    constexpr int CaptureGroups = 6;
    alignas(32) static int CaptureGainMg[8], CaptureGainEg[8], CapturePhase[8];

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
        return true;
    }
#ifdef CHESSICAL_NETFILE   // builds for experiments: "chessical.net" in the working folder replaces the built-in network
    // the network file of the trainer: "CNET", neurons, limit, shift, tables, features, bias, output weights, output bias
    static bool loadNetwork(const char* path)
    {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        int head[4] = {};
        bool ok = std::fread(head, 4, 4, f) == 4 && head[0] == 0x54454E43 && head[1] == Hidden && head[2] == NetLimit && head[3] == NetShift;
        ok = ok && std::fread(MidgameTables, 2, 384, f) == 384 && std::fread(EndgameTables, 2, 384, f) == 384 && std::fread(Features, 2, 768 * Hidden, f) == 768 * Hidden &&
             std::fread(FeatureBias, 2, Hidden, f) == Hidden && std::fread(Output, 2, 2 * Hidden, f) == 2 * Hidden && std::fread(&OutputBias, 4, 1, f) == 1;
        std::fclose(f);
        return ok;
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
#if defined(__AVX2__)
    constexpr int Lanes = 16;
    using Vec = __m256i;
    CHESSICAL_VECTOR Vec load(const int16_t* p) { return _mm256_load_si256((const __m256i*)p); }
    CHESSICAL_VECTOR void store(int16_t* p, Vec v) { _mm256_store_si256((__m256i*)p, v); }
    CHESSICAL_VECTOR Vec add(Vec a, Vec b) { return _mm256_add_epi16(a, b); }
    CHESSICAL_VECTOR Vec sub(Vec a, Vec b) { return _mm256_sub_epi16(a, b); }
    CHESSICAL_VECTOR Vec clip(Vec a) { return _mm256_min_epi16(_mm256_max_epi16(a, _mm256_setzero_si256()), _mm256_set1_epi16(NetMax)); }
    CHESSICAL_VECTOR Vec weigh(Vec a, Vec w) { return _mm256_madd_epi16(a, w); }                    // 32-bit sums of two products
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
    CHESSICAL_VECTOR Vec weigh(Vec a, Vec w) { return _mm_madd_epi16(a, w); }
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
    CHESSICAL_VECTOR Vec weigh(Vec a, Vec w) { return a * w; }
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
        return std::clamp((SideToMove * Eval.scaled() + Ev::PhaseOne * Ev::network(Net[us], Net[us ^ 1])) >> Ev::PhaseShift, -Ev::MaxEval, Ev::MaxEval);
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
            if (s < low) return true;
            if (s >= high) return false;
            return s < limit + Ev::PhaseOne * netAfter(m);
        }
        inline int netAfter(const Move& m);                         // (both defined after Searcher)
        inline int netAfter(const Move& m, Board::Lifted& piece);
        inline bool atMostAlpha(int s, const Move& m, Board::Lifted& piece)      // a quiet move, 'piece' shared by all moves of it
        {
            if (s < low) return true;
            if (s >= high) return false;
            return s < limit + Ev::PhaseOne * netAfter(m, piece);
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
#ifdef __AVX2__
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
        Eval = from.Eval; Eval.update(move);
        if (!prefetch && !known) updateHash(from, move);
        return true;
    }

    //quiescence search version: no hash
    inline bool playQuiet(const Board& from, const Move& move, bool test)
    {
        playMove(from, move);
        if (test && isChecked(from.SideToMove)) return false;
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

namespace TT   // for the selective search: results of any depth and any point of the game count
{
    inline bool cuts(int type, int score, int alpha, int beta) { return type == Exact || (type == GreaterOrEqual ? score >= beta : score <= alpha); }
    inline bool strongProbe(u64 hash, int ply, Move& bestMove, int& score, int& depth, int& type)
    {
        u64 data;
        if (!find(hash, data)) return false;
        bestMove = dMove(data); score = adjustMateDistance(dScore(data), -ply); depth = dDepth(data); type = dType(data);
        return true;
    }
    static void strongStore(u64 hash, int depth, int ply, int type, int score, Move bestMove)
    {
        Bucket* b = bucket(hash);
        Entry* e = nullptr;
        int worst = INT_MAX;
        for (int i = 0; i < WAYS; i++)
        {
            const u64 d = b->e[i].data.load(std::memory_order_relaxed);
            if ((b->e[i].key.load(std::memory_order_relaxed) ^ d) == hash)
            {
                if (bestMove.isNull()) bestMove = dMove(d);
                if (type != Exact && dGen(d) == generation && dDepth(d) > depth + 3) return;      // that one says more
                e = &b->e[i]; break;
            }
            const int value = dDepth(d) - 4 * (int)std::min<u64>((generation - dGen(d)) & GEN_MAX, 60);
            if (value < worst) { worst = value; e = &b->e[i]; }
        }
        const u64 data = pack(bestMove, adjustMateDistance(score, ply), std::clamp(depth, 0, MAX_DEPTH), type);
        e->data.store(data, std::memory_order_relaxed);
        e->key.store(hash ^ data, std::memory_order_relaxed);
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
        selective = false;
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
        if (selective) { strongDeeper(std::move(killFn)); return; }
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
                    count(below); bulk ^= below;
                    if (single(Move(flags, from, to, P::None))) return true;
                }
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
        inline bool pawnPush(int flags, int from, int to, u64 noBulk, u64 searchedFrom)
        {
            const int sq = from ^ view.flip;
            if (!(((noBulk | searchedFrom) >> from) & 1) && !((ci.checkSquares[P::Pawn >> 2] >> to) & 1) &&
                view.quietGainAtMostAlpha(Ev::QuietGainMg[0][sq], Ev::QuietGainEg[0][sq])) { count(1ULL); return false; }
            return single(Move(flags, from, to, P::None));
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
            for (u64 t = one & ~promo; t; t = ClearLSB(t)) { const int to = LSB(t); if (pawnPush(flags, to + back, to, noBulk, searchedFrom)) return true; }
            for (u64 t = one & promo; t; t = ClearLSB(t))
            {
                const int to = LSB(t), from = to + back;
                if (single(Move(flags | P::QueenPromotion, from, to, P::None)) || single(Move(flags | P::RookPromotion, from, to, P::None)) ||
                    single(Move(flags | P::BishopPromotion, from, to, P::None)) || single(Move(flags | P::KnightPromotion, from, to, P::None))) return true;
            }
            const u64 two = (white ? one << 8 : one >> 8) & empty & (white ? 0x00000000FF000000ULL : 0x000000FF00000000ULL);
            for (u64 t = two; t; t = ClearLSB(t)) { const int to = LSB(t); if (pawnPush(flags, to + 2 * back, to, noBulk, searchedFrom)) return true; }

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

    // ============================================================================================
    //  The selective search ("Search Strong"). It is built for playing games, not for exact values: it guesses which
    //  moves can't matter and searches those less deeply or not at all. Nothing of it runs in the exact mode, and nothing
    //  above is changed by it; it shares the board, the move generator, the evaluation and the hash table.
    // ============================================================================================
public:
    struct Strong
    {
        static constexpr int NO_PIECE = 768, HIST_MAX = 16384, CORR_SIZE = 1 << 14, CORR_MAX = 1024;
        struct Ply { int eval = 0, halfmoves = 0, cont = NO_PIECE, pvLength = 0, cutoffs = 0; Move excluded, killers[2]; Move pv[MAX_PLY + 1]; };
        Ply ply[MAX_PLY + 3];
        int16_t quiet[2][64 * 64], capture[12][64][8];
        int16_t cont[769][768];                 // [piece and square of an earlier move][of this one]
        int16_t corrPawn[2][CORR_SIZE], corrPieces[2][2][CORR_SIZE];   // how far the evaluation was off in similar positions
        Move counter[769];
        u64 game = ~0ULL;                       // the game all this was learned in
        Move rootBest;                          // the best move of the running iteration so far (null: none has proven better)
        void forget() { std::memset((void*)quiet, 0, sizeof quiet); std::memset((void*)capture, 0, sizeof capture); std::memset((void*)cont, 0, sizeof cont);
                        std::memset((void*)corrPawn, 0, sizeof corrPawn); std::memset((void*)corrPieces, 0, sizeof corrPieces); for (auto& c : counter) c = Move(); }
    };

    //called after reset(): this search is a selective one. rootHalfmoves: for the 50-move rule
    void makeSelective(int rootHalfmoves)
    {
        if (!strongState) strongState = std::make_unique<Strong>();
        Strong& S = *strongState;
        if (S.game != TT::gameKey) { S.forget(); S.game = TT::gameKey; }
        for (auto& p : S.ply) { p.excluded = p.killers[0] = p.killers[1] = Move(); p.cont = Strong::NO_PIECE; p.cutoffs = 0; }
        S.ply[0].halfmoves = rootHalfmoves;
        S.rootBest = Move();
        selective = true;
        parallel = false;       // (the threads only share the hash table)
    }
    //the search was stopped in the middle of an iteration: a move that had already proven better, or none
    Move unfinishedBest() const { return selective ? strongState->rootBest : Move(); }

private:
    std::unique_ptr<Strong> strongState;
    bool selective = false;

    static int reduction(int d, int n)
    {
        struct Table { u8 r[64][64]; Table() { for (int i = 0; i < 64; i++) for (int j = 0; j < 64; j++)
            r[i][j] = i && j ? (u8)(16 * (Tune::S_LmrBase / 100.0 + std::log(i) * std::log(j) * 100.0 / Tune::S_LmrDiv)) : 0; } };
#ifdef CHESSICAL_TUNE
        static Table t; static int base = Tune::S_LmrBase, div = Tune::S_LmrDiv;
        if (base != Tune::S_LmrBase || div != Tune::S_LmrDiv) { base = Tune::S_LmrBase; div = Tune::S_LmrDiv; t = Table(); }
#else
        static const Table t;
#endif
        return t.r[std::min(d, 63)][std::min(n, 63)];       // in 16ths of a ply
    }
    static inline int pieceTo(const Move& m) { return ((m.flags & P::ColorMask) == P::White ? 0 : 384) + ((((m.flags & P::TypeMask) >> 2) - 1) << 6) + m.to; }
    static inline void learn(int16_t& h, int bonus, int max) { h = (int16_t)(h + bonus - h * std::abs(bonus) / max); }
    static inline u32 mix(u64 a) { return (u32)((a * 0x9E3779B97F4A7C15ULL) >> 50); }
    static inline u64 fold(u64 a, u64 b) { return (a ^ (b >> 31)) * 0xD6E8FEB86659FD93ULL + b; }
    static u32 pawnIndex(const Board& b) { return mix(fold(b.Pawns & b.White, b.Pawns & b.Black)); }
    static u32 piecesIndex(const Board& b, u64 side) { return mix(fold(fold(fold(b.Knights & side, b.Bishops & side), fold(b.Rooks & side, b.Queens & side)), b.Kings & side)); }

    inline bool searchStopped() const { return abortPly != NO_ABORT || nodes >= maxNodes; }

    int strongCorrection(const Board& b) const
    {
        const Strong& S = *strongState;
        const int us = b.SideToMove == WHITE ? 0 : 1;
        return (S.corrPawn[us][pawnIndex(b)] + S.corrPieces[us][0][piecesIndex(b, b.White)] + S.corrPieces[us][1][piecesIndex(b, b.Black)]) * Tune::S_Corr / 1024;
    }
    int strongEval(int ply, int& correction)
    {
        const int raw = evaluationAt(ply);
        correction = strongCorrection(positions[ply]);
        return std::clamp(raw * (200 - strongState->ply[ply].halfmoves) / 200 + correction, -Ev::MaxEval, Ev::MaxEval);
    }

    //the same position earlier on this path or in the game, 50 moves without progress, or nobody can win
    bool strongDraw(int ply) const
    {
        const Board& b = positions[ply];
        if (gameHistory->contains(b.ZobristHash)) return true;
        const int reach = std::min(strongState->ply[ply].halfmoves, ply);
        for (int i = 4; i <= reach; i += 2) if (positions[ply - i].ZobristHash == b.ZobristHash) return true;
        if (!(b.Pawns | b.Rooks | b.Queens) && std::popcount(b.Knights | b.Bishops) <= 1) return true;
        return false;
    }

    inline void strongPlayed(int ply, const Move& m)
    {
        auto* p = strongState->ply;
        played[ply] = m;
        p[ply].cont = pieceTo(m);
        p[ply + 1].halfmoves = m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? p[ply].halfmoves + 1 : 0;
    }

    inline int quietScore(int ply, const Move& m) const
    {
        const Strong& S = *strongState;
        const int pt = pieceTo(m);
        int s = S.quiet[positions[ply].SideToMove == WHITE ? 0 : 1][m.from * 64 + m.to];
        if (ply > 0) s += S.cont[S.ply[ply - 1].cont][pt];
        if (ply > 1) s += S.cont[S.ply[ply - 2].cont][pt];
        if (ply > 3) s += S.cont[S.ply[ply - 4].cont][pt] / 2;
        return s;
    }
    void learnQuiet(int ply, const Move& m, int bonus)
    {
        Strong& S = *strongState;
        const int pt = pieceTo(m);
        learn(S.quiet[positions[ply].SideToMove == WHITE ? 0 : 1][m.from * 64 + m.to], bonus, Strong::HIST_MAX);
        if (ply > 0) learn(S.cont[S.ply[ply - 1].cont][pt], bonus, Strong::HIST_MAX);
        if (ply > 1) learn(S.cont[S.ply[ply - 2].cont][pt], bonus, Strong::HIST_MAX);
        if (ply > 3) learn(S.cont[S.ply[ply - 4].cont][pt], bonus, Strong::HIST_MAX);
    }
    inline int16_t& captureHistory(const Move& m) { return strongState->capture[pieceTo(m) >> 6][m.to][m.target >> 2]; }

    int strongQuiet(int ply, int alpha, int beta, MoveGen gen)
    {
        const Board& current = positions[ply];
        const bool pv = beta - alpha > 1;
        if (pv) strongState->ply[ply].pvLength = 0;
        nodes++;
        if (forcedCut(ply)) return evaluationAt(ply);
        if (strongDraw(ply)) return 0;

        Move bm; int ttScore = 0, ttDepth = 0, ttType = 0;
        const bool hit = TT::strongProbe(current.ZobristHash, ply, bm, ttScore, ttDepth, ttType);
        if (hit && !pv && TT::cuts(ttType, ttScore, alpha, beta)) return ttScore;

        const bool inCheck = !current.Safe && current.isChecked(current.SideToMove);
        const int alpha0 = alpha;
        Board& nxt = positions[ply + 1];
        int best = -Ev::CheckmateScore;
        Move bestMove;

        if (inCheck)
        {
            const u64 evade = current.evasionTargets();
            const int first = gen.collectCaptures(current, evade);
            scoreCaptures(first, gen.next);
            for (int i = first; i < gen.next; i++) scores[i] += 1 << 20;
            const int q = gen.collectQuiets(current, evade);
            for (int i = q; i < gen.next; i++) scores[i] = quietScore(ply, moves[i]);
            bool any = false;
            for (int i = first; i < gen.next; i++)
            {
                pickBest(i, gen.next);
                const Move m = moves[i];
                if (best > -Ev::CheckmateBase && i >= q && any) break;              // one quiet way out that isn't mate is enough
                if (!nxt.playSearch(current, m, true, true)) continue;
                any = true;
                strongPlayed(ply, m);
                const int s = -strongQuiet(ply + 1, -beta, -alpha, gen);
                if (searchStopped()) return 0;
                if (s > best) { best = s; if (s > alpha) { alpha = s; bestMove = m; if (pv) strongPV(ply, m); if (s >= beta) break; } }
            }
            if (!any) return Ev::checkmate(ply);
        }
        else
        {
            int correction;
            best = strongEval(ply, correction);
            if (hit && TT::cuts(ttType, ttScore, best, best + 1) && !Ev::isCheckmate(ttScore)) best = ttScore;
            if (best >= beta) return best;
            if (best > alpha) alpha = best;

            Board::CheckInfo ci;
            current.checkInfo(ci);
            Board::LeafView view(*this, current, ply, std::max(-Ev::MaxEval, alpha - correction - 30));     // (a margin: that evaluation isn't corrected)
            const int first = leafCaptures(current, gen, view, ci), end = gen.next;
            const u64 testMask = current.legalityTestMask();
            for (int i = first; i < end; i++)
            {
                pickBest(i, end);
                const Move m = moves[i];
                const bool noCheck = Board::givesNoCheck(m, ci);
                if (noCheck && view.atMostAlpha(tablesAfter(scores[i]), m)) continue;
                if (see(current, m) < 0) continue;
                if (!nxt.playSearch(current, m, Board::needsTest(m, testMask), true)) continue;
                nxt.Safe = noCheck;
                strongPlayed(ply, m);
                const int s = -strongQuiet(ply + 1, -beta, -alpha, gen);
                if (searchStopped()) return 0;
                if (s > best) { best = s; if (s > alpha) { alpha = s; bestMove = m; if (pv) strongPV(ply, m); if (s >= beta) break; } }
            }
        }
        TT::strongStore(current.ZobristHash, 0, ply, best >= beta ? TT::GreaterOrEqual : best > alpha0 ? TT::Exact : TT::LessOrEqual, best, bestMove);
        return best;
    }

    inline void strongPV(int ply, const Move& m)
    {
        Strong::Ply& p = strongState->ply[ply], & c = strongState->ply[ply + 1];
        p.pv[0] = m;
        const int n = std::min(c.pvLength, MAX_PLY - 1);
        std::copy(c.pv, c.pv + n, p.pv + 1);
        p.pvLength = n + 1;
    }

    int strong(int ply, int d, int alpha, int beta, bool cutNode, MoveGen gen)
    {
        if (d <= 0) return strongQuiet(ply, alpha, beta, gen);
        Strong& S = *strongState;
        Strong::Ply& here = S.ply[ply];
        const Board& current = positions[ply];
        const bool pv = beta - alpha > 1, root = ply == 0;
        const Move excluded = here.excluded;
        const bool singular = !excluded.isNull();
        if (pv) here.pvLength = 0;
        nodes++;
        if (forcedCut(ply)) return evaluationAt(ply);
        if (!root)
        {
            if (strongDraw(ply)) return 0;
            alpha = std::max(alpha, Ev::checkmate(ply));
            beta = std::min(beta, -Ev::checkmate(ply + 1));
            if (alpha >= beta) return alpha;
        }

        Move bm; int ttScore = 0, ttDepth = 0, ttType = 0;
        const bool hit = !singular && TT::strongProbe(current.ZobristHash, ply, bm, ttScore, ttDepth, ttType);
        if (hit && !pv && ttDepth >= d && here.halfmoves < 90 && TT::cuts(ttType, ttScore, alpha, beta)) return ttScore;
        if (!bm.isNull() && !MoveGen::fits(current, bm)) bm = Move();
        if (root && pvBuffer[0].isNull() == false && bm.isNull()) bm = pvBuffer[0];
        const bool ttCapture = !bm.isNull() && !bm.isQuiet();

        const bool inCheck = !current.Safe && current.isChecked(current.SideToMove);
        if (!root && inCheck && here.halfmoves >= 100 && !hasLegalMove(ply, gen)) return Ev::checkmate(ply);
        if (!root && here.halfmoves >= 100) return 0;

        S.ply[ply + 1].killers[0] = S.ply[ply + 1].killers[1] = Move();
        S.ply[ply + 2].cutoffs = 0;
        int correction = 0, eval = 0;
        bool improving = false;
        if (inCheck) here.eval = NO_EVAL;
        else
        {
            if (!singular) here.eval = strongEval(ply, correction);
            eval = here.eval;
            if (hit && TT::cuts(ttType, ttScore, eval, eval + 1) && !Ev::isCheckmate(ttScore)) eval = ttScore;
            const int before = ply >= 2 && S.ply[ply - 2].eval != NO_EVAL ? S.ply[ply - 2].eval : ply >= 4 ? S.ply[ply - 4].eval : NO_EVAL;
            improving = before != NO_EVAL && here.eval > before;
        }
        const u64 own = current.SideToMove == WHITE ? current.White : current.Black;
        const bool pieces = (own & ~(current.Pawns | current.Kings)) != 0;

        if (!pv && !inCheck && !singular)
        {
            //far above beta already: it will hold
            if (d <= Tune::S_RfpDepth && !Ev::isCheckmate(beta) && eval - Tune::S_Rfp * (d - improving) >= beta && eval < Ev::MaxEval) return (eval + beta) / 2;
            //far below alpha: only captures could help
            if (d <= 3 && !Ev::isCheckmate(alpha) && eval + Tune::S_Razor * d + 100 < alpha)
            {
                const int s = strongQuiet(ply, alpha, alpha + 1, gen);
                if (searchStopped()) return 0;
                if (s <= alpha) return s;
            }
            //the opponent may move twice, and it still isn't enough
            if (d >= 3 && eval >= beta && here.eval >= beta - 20 * d + 120 && pieces && !played[ply - 1].isNull() && !Ev::isCheckmate(beta))
            {
                const int r = Tune::S_NullBase + d / 3 + std::min((eval - beta) / Tune::S_NullDiv, 3);
                Board& nxt = positions[ply + 1];
                needNet(ply);
                nxt = current;
                nxt.SideToMove = -current.SideToMove;
                nxt.ZobristHash ^= ZobristSide;
                if (nxt.EnPassant) { nxt.ZobristHash ^= ZobristFlags[LSB(nxt.EnPassant)]; nxt.EnPassant = 0; }
                nxt.Last = Move(); nxt.Safe = true;
                TT::prefetch(nxt.ZobristHash);
                played[ply] = Move(); here.cont = Strong::NO_PIECE; S.ply[ply + 1].halfmoves = 0;      // (0: no repetition across a null move)
                const int s = -strong(ply + 1, d - r, -beta, -beta + 1, !cutNode, gen);
                if (searchStopped()) return 0;
                if (s >= beta)
                {
                    if (d < 14) return Ev::isCheckmate(s) ? beta : s;
                    const Move keep = played[ply - 1];
                    played[ply - 1] = Move();                                    // deep down: check it without a null move here
                    const int v = strong(ply, d - r, beta - 1, beta, false, gen);
                    played[ply - 1] = keep;
                    if (searchStopped()) return 0;
                    if (v >= beta) return Ev::isCheckmate(s) ? beta : s;
                }
            }
            //a good capture that beats beta by a lot in a shallow search
            const int high = beta + Tune::S_ProbCut;
            if (d >= 5 && !Ev::isCheckmate(beta) && !(hit && ttDepth >= d - 3 && ttScore < high))
            {
                MoveGen g = gen;
                const int first = g.collectCaptures(current);
                scoreCaptures(first, g.next);
                const u64 test = current.legalityTestMask();
                for (int i = first; i < g.next; i++)
                {
                    pickBest(i, g.next);
                    const Move m = moves[i];
                    if (see(current, m) < 0) continue;
                    if (m.target != P::None && here.eval + SeeValue[m.target >> 2] + 60 < high) continue;
                    if (!positions[ply + 1].playSearch(current, m, Board::needsTest(m, test), true)) continue;
                    strongPlayed(ply, m);
                    int s = -strongQuiet(ply + 1, -high, -high + 1, g);
                    if (s >= high && !searchStopped()) s = -strong(ply + 1, d - 4, -high, -high + 1, !cutNode, g);
                    if (searchStopped()) return 0;
                    if (s >= high) { TT::strongStore(current.ZobristHash, d - 3, ply, TT::GreaterOrEqual, s, m); return s; }
                }
            }
        }
        if (d >= 4 && bm.isNull() && (pv || cutNode) && !singular) d--;             // no idea what to try first: find out with less effort

        Board::CheckInfo ci;
        current.checkInfo(ci);
        const u64 testMask = inCheck ? ~0ULL : current.legalityTestMask(), evade = inCheck ? current.evasionTargets() : ~0ULL;
        const int us = current.SideToMove == WHITE ? 0 : 1, alpha0 = alpha;
        const Move counterMove = ply > 0 ? S.counter[S.ply[ply - 1].cont] : Move();
        Board& nxt = positions[ply + 1];
        int best = -Ev::CheckmateScore, count = 0, triedQuiets = 0, triedCaptures = 0;
        Move bestMove, quietsTried[64], capturesTried[32];
        const int firstMove = gen.next;
        int next = firstMove, end = firstMove, badFirst = 0, bad = 0;
        enum { Hash, GenCaptures, GoodCaptures, GenQuiets, QuietMoves, Bad, Done } stage = bm.isNull() ? GenCaptures : Hash;
        bool skipQuiets = false;

        while (stage != Done)
        {
            Move m; int order = 0;
            if (stage == Hash) { m = bm; stage = GenCaptures; }
            else if (stage == GenCaptures)
            {
                next = badFirst = gen.collectCaptures(current, evade); end = gen.next;
                for (int i = next; i < end; i++) scores[i] = SeeValue[moves[i].target >> 2] * 16 + captureHistory(moves[i]) + (moves[i].flags >= P::KnightPromotion ? ((moves[i].flags & 0xE0) == 160 ? 20000 : -30000) : 0);
                stage = GoodCaptures; continue;
            }
            else if (stage == GoodCaptures)
            {
                if (next == end) { stage = GenQuiets; continue; }
                pickBest(next, end);
                order = scores[next]; m = moves[next++];
                if (m == bm) continue;
                if (see(current, m) < 0) { moves[badFirst + bad] = m; scores[badFirst + bad] = order; bad++; continue; }
            }
            else if (stage == GenQuiets)
            {
                if (skipQuiets) { stage = Bad; next = badFirst; end = badFirst + bad; continue; }
                next = gen.collectQuiets(current, evade); end = gen.next;
                for (int i = next; i < end; i++)
                {
                    const Move& q = moves[i];
                    scores[i] = quietScore(ply, q) + (q == here.killers[0] ? 60000 : q == here.killers[1] ? 50000 : q == counterMove ? 40000 : 0) +
                                (q.flags >= P::KnightPromotion && q.flags < P::CastleShort ? ((q.flags & 0xE0) == 160 ? 200000 : -200000) : 0) +
                                (((ci.checkSquares[(q.flags & P::TypeMask) >> 2] >> q.to) & 1) ? 6000 : 0);
                }
                stage = QuietMoves; continue;
            }
            else if (stage == QuietMoves)
            {
                if (next == end || skipQuiets) { stage = Bad; next = badFirst; end = badFirst + bad; continue; }
                pickBest(next, end);
                order = scores[next]; m = moves[next++];
                if (m == bm) continue;
            }
            else
            {
                if (next == end) { stage = Done; continue; }
                order = scores[next]; m = moves[next++];
            }
            if (m == excluded) continue;

            const bool quiet = m.isQuiet(), noCheck = Board::givesNoCheck(m, ci);
            const int history = quiet ? quietScore(ply, m) : captureHistory(m);
            // ---- moves that hardly ever matter are skipped
            if (!root && best > -Ev::CheckmateBase && pieces)
            {
                const int lmrDepth = std::max(0, d - reduction(d, count + 1) / 16);
                if (quiet)
                {
                    if (count >= (Tune::S_LmpBase + d * d) / (improving ? 1 : 2)) skipQuiets = true;
                    if (!inCheck && noCheck && lmrDepth <= 8 && here.eval + Tune::S_FutBase + Tune::S_Fut * lmrDepth + history / 128 <= alpha) { skipQuiets = true; continue; }
                    if (lmrDepth <= 4 && history < -Tune::S_HistPrune * d) { continue; }
                    if (m.flags < 32 && lmrDepth <= 8 && see(current, m) < -Tune::S_SeeQuiet * lmrDepth * lmrDepth) continue;
                }
                else if (stage == Bad && d <= 8 && see(current, m) < -Tune::S_SeeCapture * d) continue;
            }

            // ---- is the hash move the only good one? Then it is searched deeper
            int extension = 0;
            if (!root && !singular && m == bm && hit && d >= Tune::S_SingularDepth && ply < 2 * depth && ttDepth >= d - 3 && ttType != TT::LessOrEqual && !Ev::isCheckmate(ttScore))
            {
                const int target = ttScore - d * Tune::S_Singular / 16;
                here.excluded = m;
                const int s = strong(ply, (d - 1) / 2, target - 1, target, cutNode, gen);
                here.excluded = Move();
                if (searchStopped()) return 0;
                if (s < target) extension = !pv && s < target - Tune::S_Double ? 2 : 1;
                else if (target >= beta) return target;                          // several moves beat beta
                else if (ttScore >= beta) extension = -2;
                else if (cutNode) extension = -1;
            }

            if (!nxt.playSearch(current, m, Board::needsTest(m, testMask), true)) continue;
            nxt.Safe = noCheck;
            count++;
            strongPlayed(ply, m);
            const i64 nodesBefore = nodes;
            const int newDepth = d - 1 + extension;
            int s;
            if (d >= 2 && count > 1 + (pv ? 1 : 0) && (quiet || stage == Bad || cutNode))
            {
                int r = reduction(d, count);
                if (!quiet) r -= 16;
                if (pv) r -= 16;
                if (cutNode) r += Tune::S_CutNode;
                if (!improving) r += 12;
                if (ttCapture && quiet) r += 12;
                if (!noCheck) r -= 12;
                if (S.ply[ply + 1].cutoffs > 3) r += 12;
                if (quiet && order >= 30000) r -= 14;
                r -= history * 16 / Tune::S_HistDiv;
                const int reduced = std::clamp(newDepth - r / 16, 1, std::max(1, newDepth));
                s = -strong(ply + 1, reduced, -alpha - 1, -alpha, true, gen);
                if (s > alpha && reduced < newDepth && !searchStopped()) s = -strong(ply + 1, newDepth, -alpha - 1, -alpha, !cutNode, gen);
            }
            else if (!pv || count > 1) s = -strong(ply + 1, newDepth, -alpha - 1, -alpha, !cutNode, gen);
            else s = alpha + 1;
            if (pv && !searchStopped() && (count == 1 || s > alpha)) s = -strong(ply + 1, newDepth, -beta, -alpha, false, gen);
            if (searchStopped()) return 0;
            if (root) rootNodes[m.from * 64 + m.to] += nodes - nodesBefore;

            if (s > best)
            {
                best = s;
                if (s > alpha)
                {
                    bestMove = m;
                    if (root) S.rootBest = m;
                    if (pv) strongPV(ply, m);
                    if (s >= beta)
                    {
                        here.cutoffs++;
                        const int bonus = std::min(Tune::S_Bonus * d - 60, 1600);
                        if (quiet)
                        {
                            if (here.killers[0] != m) { here.killers[1] = here.killers[0]; here.killers[0] = m; }
                            if (ply > 0) S.counter[S.ply[ply - 1].cont] = m;
                            learnQuiet(ply, m, bonus);
                            for (int i = 0; i < triedQuiets; i++) learnQuiet(ply, quietsTried[i], -bonus);
                        }
                        else learn(captureHistory(m), bonus, Strong::HIST_MAX);
                        for (int i = 0; i < triedCaptures; i++) learn(captureHistory(capturesTried[i]), -bonus, Strong::HIST_MAX);
                        break;
                    }
                    alpha = s;
                }
            }
            if (quiet) { if (triedQuiets < 64) quietsTried[triedQuiets++] = m; }
            else if (triedCaptures < 32) capturesTried[triedCaptures++] = m;
        }
        if (count == 0) return singular ? alpha : inCheck ? Ev::checkmate(ply) : 0;

        const int type = best >= beta ? TT::GreaterOrEqual : best > alpha0 ? TT::Exact : TT::LessOrEqual;
        if (!singular)
        {
            TT::strongStore(current.ZobristHash, d, ply, type, best, bestMove);
            //what did the evaluation miss here? (only what the search says for sure, and not what a capture wins)
            if (!inCheck && (bestMove.isNull() || bestMove.isQuiet()) && !Ev::isCheckmate(best) &&
                (type == TT::Exact || (type == TT::GreaterOrEqual ? best > here.eval : best < here.eval)))
            {
                const int bonus = std::clamp((best - here.eval) * d / 8, -Strong::CORR_MAX / 4, Strong::CORR_MAX / 4);
                learn(S.corrPawn[us][pawnIndex(current)], bonus, Strong::CORR_MAX);
                learn(S.corrPieces[us][0][piecesIndex(current, current.White)], bonus, Strong::CORR_MAX);
                learn(S.corrPieces[us][1][piecesIndex(current, current.Black)], bonus, Strong::CORR_MAX);
            }
        }
        return best;
    }

    static constexpr int NO_EVAL = 1 << 20;
    static constexpr int SeeValue[8] = { 0, 100, 320, 330, 500, 900, 0, 0 };
    i64 rootNodes[64 * 64] = {};

    //one iteration of the selective search, with a window around the last score that widens until the score is inside
    void strongDeeper(std::function<bool()> killFn)
    {
        Strong& S = *strongState;
        depth++;
        killFunc = std::move(killFn);
        killAborted = killFunc && killFunc();
        killQuery = 0;
        abortPly = killAborted ? -1 : NO_ABORT;
        S.rootBest = Move();
        if (depth == 1) std::fill(std::begin(rootNodes), std::end(rootNodes), 0);
        const int last = positions[0].SideToMove * score;
        int alpha = MIN_ALPHA, beta = MAX_BETA, delta = Tune::S_Window, s, d = depth;
        if (depth >= 5 && !Ev::isCheckmate(last)) { alpha = std::max(MIN_ALPHA, last - delta); beta = std::min(MAX_BETA, last + delta); }
        while (true)
        {
            MoveGen gen{ moves, 0 };
            s = strong(0, std::max(1, d), alpha, beta, false, gen);
            if (searchStopped()) break;
            if (s <= alpha && alpha > MIN_ALPHA) { beta = (alpha + beta) / 2; alpha = std::max(MIN_ALPHA, s - delta); d = depth; S.rootBest = Move(); }
            else if (s >= beta && beta < MAX_BETA) { beta = std::min(MAX_BETA, s + delta); if (d > depth - 3) d--; if (!S.rootBest.isNull()) pvBuffer[0] = S.rootBest; }
            else break;
            delta += delta / 2;
            if (delta > 600) { alpha = MIN_ALPHA; beta = MAX_BETA; }
        }
        completed = !searchStopped();
        publishedNodes.store(nodes, std::memory_order_relaxed);
        if (!completed) return;
        score = positions[0].SideToMove * s;
        const Strong::Ply& p = S.ply[0];
        if (p.pvLength > 0)
        {
            std::fill(pvBuffer, pvBuffer + MAX_PLY + 1, Move());
            std::copy(p.pv, p.pv + std::min(p.pvLength, depth), pvBuffer);
        }
    }
public:
    //how much of the work went into the best move (0 .. 1): much of it means the choice is clear
    double bestMoveShare() const { const Move& m = pvBuffer[0]; return (double)rootNodes[m.from * 64 + m.to] / (double)std::max<i64>(1, nodes); }
};

inline int Board::LeafView::netAfter(const Move& m) { self.needNet(ply); return b.netAfter(m, self.netCache); }
inline int Board::LeafView::netAfter(const Move& m, Board::Lifted& piece) { self.needNet(ply); return b.netAfterQuiet(m, piece, self.netCache); }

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

    // timeLeft, increment in ms; movesToGo = 0: no time control ahead (sudden death)
    void goClock(int maxDepthLimit, int timeLeft, int increment, int movesToGo, int overheadMs)
    {
        begin(GameClock, maxDepthLimit);
        const double left = std::max(1, timeLeft - overheadMs);      // what this move may use without losing on time
        const int n = movesToGo > 0 ? movesToGo : std::max(1, Tune::MovesToGo);   // no "movestogo": plan for 40 more moves
        //the target: an equal share of the time for the moves to go, never more than 80% of the clock
        const double target = std::min((left + (n - 1) * (double)std::max(0, increment)) / n, 0.8 * left);
        withIncrement = increment > 0;
        optUs = (i64)(1000 * target);
        hardUs.store((i64)(1000 * std::min(Tune::TimeHard / 100.0 * target, 0.8 * left)));
    }

    //the selective search: its iterations are short, so it simply stops after one when enough time is used
    void goSelective(int timeLeft, int increment, int movesToGo, int overheadMs)
    {
        const double left = std::max(1, timeLeft - overheadMs), n = movesToGo > 0 ? std::min(movesToGo, Tune::S_TimeDiv) : Tune::S_TimeDiv;
        const double target = std::min(left / n + 0.75 * std::max(0, increment), 0.7 * left);
        optUs = (i64)(1000 * target);
        hardUs.store((i64)(1000 * std::min(Tune::TimeHard / 100.0 * target, 0.75 * left)));
    }
    //'factor': how much of the target this position deserves
    bool selectiveDeeper(int completedDepth, double factor) const
    {
        if (stopped.load() || completedDepth >= maxDepth) return false;
        if (mode_ == Unlimited) return true;
        const i64 el = elapsedUs();
        return el < hardUs.load() && (mode_ == MoveTime || el < (i64)(optUs * factor * Tune::S_TimeSoft / 100));
    }

    void stop() { stopped.store(true); hardUs.store(0); }   // makes canSearchDeeper() false and checkTimeBudget() true
    bool isStopped() const { return stopped.load(); }
    bool isInfinite() const { return infinite; }
    Mode mode() const { return mode_; }
    int depthLimit() const { return maxDepth; }
    int elapsed() const { return (int)(elapsedUs() / 1000); }
    i64 elapsedUs() const { return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(); }

    //the running iteration has to be abandoned (polled by the main search thread every 256 nodes)
    inline bool checkTimeBudget() const { return elapsedUs() >= hardUs.load(std::memory_order_relaxed); }

    //iteration 'depth' was completed (by any thread)
    void iterationDone(int depth) { if (depth > 0 && depth < MAX_ITERATIONS) doneUs[depth].store(elapsedUs(), std::memory_order_relaxed); }

    //start iteration completedDepth + 1?
    bool canSearchDeeper(int completedDepth) const
    {
        if (stopped.load() || completedDepth >= maxDepth) return false;
        if (mode_ == Unlimited) return true;
        const i64 el = elapsedUs(), hard = hardUs.load();
        if (el >= hard) return false;
        if (mode_ == MoveTime) return true;   // the time is there to be used: even an unfinished iteration may find a better move
        //game clock: the iteration has to be expected to end within the target - with an increment within twice the
        //target, as long as the target is not used up yet (Leorik's rules, with a measured instead of a fixed estimate)
        if (el >= optUs) return false;
        const i64 limit = std::min(withIncrement ? optUs * Tune::TimeStart / 100 : optUs, hard);
        return el + predictNext(completedDepth) <= limit;
    }

private:
    Clock::time_point t0 = Clock::now();
    Mode mode_ = Unlimited;
    int maxDepth = 0;
    bool infinite = false, withIncrement = false;
    i64 optUs = NO_LIMIT;
    std::atomic<i64> hardUs{ NO_LIMIT };
    std::atomic<bool> stopped{ false };
    std::atomic<i64> doneUs[MAX_ITERATIONS];        // when iteration d was completed (us since 'go')

    void begin(Mode m, int maxDepthLimit)
    {
        t0 = Clock::now();
        mode_ = m; maxDepth = maxDepthLimit; infinite = false; withIncrement = false; optUs = NO_LIMIT;
        hardUs.store(NO_LIMIT); stopped.store(false);
        for (auto& d : doneUs) d.store(0, std::memory_order_relaxed);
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
    bool strong = false;                              // UCI "Search": the selective search instead of the exact one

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
        std::istringstream ss(fen); std::string skip; int fifty = 0;
        for (int i = 0; i < 4; i++) ss >> skip;
        startHalfmoves = ss >> fifty ? std::clamp(fifty, 0, 100) : 0;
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
        time.goClock(maxDepth, timeLeft, increment, movesToGo, moveOverhead);
        if (strong) time.goSelective(timeLeft, increment, movesToGo, moveOverhead);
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
    int startHalfmoves = 0;            // since the last capture or pawn move, as the FEN says
    int rootHalfmoves() const
    {
        int n = 0;
        for (size_t i = history.size(); i-- > 0; n++)
        {
            const Move& m = history[i].Last;
            if (i == 0) return n + startHalfmoves;
            if (!m.isQuiet() || (m.flags & P::TypeMask) == P::Pawn) return n;
        }
        return n;
    }
    int stableIterations = 0;             // how often in a row the same move was best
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
            if (strong) searchers[id]->makeSelective(rootHalfmoves());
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
        if (strong) mainSearch->makeSelective(rootHalfmoves());
        mainSearch->searchDeeper();
        if (mainSearch->complete()) publish(*mainSearch);
        else { std::lock_guard<std::mutex> lock(resultMutex); if (best.isNull()) best = mainSearch->bestMove(); if (best.isNull()) best = firstLegalMove(); }


        auto kill = [this] { return time.checkTimeBudget() || completedDepth.load(std::memory_order_relaxed) >= mainSearch->depth; };
        while (mainSearch)
        {
            adopt(*mainSearch);      // first: another thread may just have completed the last iteration allowed
            if (!(strong ? time.selectiveDeeper(mainSearch->depth, timeFactor()) : time.canSearchDeeper(mainSearch->depth)) || decided()) break;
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

    //the selective search on a game clock: less time when the best move is clear, more when it isn't
    double timeFactor()
    {
        std::lock_guard<std::mutex> lock(resultMutex);
        static const double stable[5] = { 1.6, 1.25, 1.05, 0.95, 0.85 };
        return stable[std::min(stableIterations, 4)] * std::clamp(1.8 - 1.1 * mainSearch->bestMoveShare(), 0.7, 1.6);
    }

    //for a search that was stopped before it had found anything
    Move firstLegalMove() const
    {
        Move list[256];
        MoveGen gen{ list, 0 };
        gen.collectAll(board);
        Board next;
        for (int i = 0; i < gen.next; i++) if (next.play(board, list[i])) return list[i];
        return Move();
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
        if (strong) { const Move m = mainSearch->unfinishedBest(); if (mainSearch->depth == d && !m.isNull()) best = m; return; }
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
        time.iterationDone(s.depth);
        publishedPV = s.principalVariation();
        publishedScore = s.score;
        if (!publishedPV.empty()) { stableIterations = s.depth > 1 && best == publishedPV[0] ? stableIterations + 1 : 0; best = publishedPV[0]; }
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
    else if (name == "search")
    {
        const bool strong = value == "Strong" || value == "strong";
        if (strong != g_engine->strong) { g_engine->reset(); g_engine->strong = strong; }     // (neither search may use the other's results)
    }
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
    else if (name == "t_start") Tune::TimeStart = std::max(100, std::atoi(value.c_str()));
    else if (name == "t_hard") Tune::TimeHard = std::max(100, std::atoi(value.c_str()));
#define X(n, v) else if (tokens[iName + 1] == "s_" #n) Tune::S_##n = std::atoi(value.c_str());
    CHESSICAL_STRONG_TUNABLES(X)
#undef X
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
    static int evaluation(const Board& b)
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
        for (int i = 0; i < Ev::Hidden; i++) out += std::clamp((int)neuron[us][i], 0, 255) * Ev::Output[0][i] + std::clamp((int)neuron[us ^ 1][i], 0, 255) * Ev::Output[1][i];
        const int net = std::clamp(out >> Ev::NetShift, -Ev::NetLimit, Ev::NetLimit);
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
    const bool silent = g_silent, wasStrong = g_engine->strong;
    g_silent = true;
    g_engine->strong = false;                      // only the exact search has exact values to check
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
    g_engine->strong = wasStrong;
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
            uciWrite("option name Search type combo default Exact var Exact var Strong");
#ifdef CHESSICAL_TUNE
            uciWrite("option name t_mtg type spin default " + std::to_string(Tune::MovesToGo) + " min 1 max 1000");
            uciWrite("option name t_start type spin default " + std::to_string(Tune::TimeStart) + " min 100 max 1000");
            uciWrite("option name t_hard type spin default " + std::to_string(Tune::TimeHard) + " min 100 max 1000");
#endif
            uciWrite("uciok");
        }
        else if (cmd == "isready") { ensureHash(); g_engine->prepare(); uciWrite("readyok"); }
        else if (cmd == "wait") g_engine->waitForSearch();   // scripting: block until the running search is done
        else if (cmd == "position") uciPosition(tokens);
        else if (cmd == "go") uciGo(tokens);
        else if (cmd == "ucinewgame") g_engine->reset();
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
"jAEAAAAAAAAAAAAMBMK5xNQ8DJCEIvIJZKxNGImDA6GxHJJBHweCwvGA6HY3HIbDQyGYsGQ4JggB4yFQVDxCJIXAAAAAAAAAAAAOSSokqC6oCmqKqaobDWEL6xlOleVRhzA2RsoYyxNYFrWhgDBWAs"
"MW9e1NVdaVnWpbViVZOlSVdX1fVtXE-ShMFGUdR1STZN0RS1Nk1TlPk0RFUFKSxEU7QpW1TW1e2Arqvi+L6sq7MXYgyVjrJWJMNYEwBibIGNsXYKwFdF6YQxFh7BF4W9eGBsGX1emDMCXxf18Xlcly"
"XlgK8rCtqvq8rywLMrreHBHCnEXD3B3C3AG3Nnb44G4I35srdGltga42tuLZm2tTZ20VpLSGnNQakz9lDMGZMxZmzZoTK2PM0ZQyNkzKmgMjYYyZkbJWUMmZawtjTK2WM1ZuyllTFHo72R7a9ie5Pi"
"D217Q9YenvW3rj2R7W9fe1vV3sL1l7C9se5veHt7096Y9NepvVHrz1Z669GegvSHpL0d6W9PelPPXpT0N6I9CekvUHpDz56G9JegvRHpr016E8zecPNXnrzZ5e8-ealpBzqTS4iKPHUokkzlMkHgZB"
"kThURiMYDcNgOCxKIRuRxWLxaXyqmUmjU2ZzqJxKeU6oTuKxGOAYIzSZQ6GiEMikEiyHQyWi9IAAAAAAAAAAAABFSKkMH4fiF0YIjOY3zNLAsTANo3SZIwgxwG4fCHI8eB1GgYhhGUbhuHAchiGYZR"
"iGcZx6HUcxxG8axrGsAAAAAAAAAAAAANg-kQoUQYh8-TMQAh9D6JUQodQ+fqF0VI8RyjdGyKkKIlSAkhJCTEiJBRCiNHiTEjpISUjxEKGUao+SQklHqMULIPRGjVGyNUYIjQofJ3ohRKiNEB2HkltK"
"qWUupYS6lNLaPUvJdSulZL6XEepMS2mVLiXkxJdSUklMaX00prS0mJJiTEwJnTKmJNKX0mpPTAmhMiZ0yJdSWk5JyUkqJTSgkpJiTkfopSWktFiP0nMfMfMeMcscMdscsdshMlMjsjMiMjMjMfMmsl"
"MlMhsgskMhMislMosksksjMjsksjMkMlsksiMiMisesiMesfsiMhshMgscMcMYMZsdMdMcsasWsVsSsbsdMbsascMbMQPJbyU8yPQ7z08qvJLyG8wPQL0y9JPR7089CvMLzE8-PTL0y9KvTj0O8zvM"
"jz09IPTj009EPPrzc8rPNbzw9DPRDzu8yvMryS8kvNLy28vPMTyQ8cPFzxa8TPHLxi8SPBDxC8avCrwi8EvBbwG8DvFQhQbAUDQVA0FyBBMIgiB4JAgDgHgCCoMAqCILAmBwEwuDALAyDQNALCkCgw"
"CoKAwBAIQnAIHAmCYGgACsOwVAUCAIAsHw-FEUxNEMXxJF0ZztId85y58+y8sX5b87JsHTjw6ZY6aZw3xJs4VvrLVefTM+fWi8lfpz54zv25b7UlOLcYw10bhz55DoT7Snu7LpXTK2bXC7LEETCNH6"
"6c45zAseMN9wh07bZlleO+O9E659Ix500zGhdGrcOhX4455N0xvS2JR1XpouoAON7Yyabww7dcHvxxO3FoDzQFthiYa8Jcs105z1bnyOUo36xxig3169jFtOQadadeu-Lrx7Hw2wHnHiumnPjyqUnk"
"euq70TDkeR4236cyy0z5Pdu2XXjyxy7QllvOfDCaREM+iSq8t9+mF15RXEToFt249dV0qPPfQtaDxFONlfFscZ8C56z3rxLpwLpn04c+CbZZ8S5dhxzbrrJ5BeK456EUbpwuG9HHgOtI34hvkUI1nA"
"T6QDEuicaz6VyG-BW2KKZb9g0wXYePNeRTtyLXlThWbay7ay17agMtqR4dNcWIeeZ64RQTphal+WWlZjPrbnXfpjDmE234RFzic+c5JwwemWXJqu3AujlM452zwQ7U1zCm4YphDXiANMRvv2n05Lfa"
"1xTtbjRc47U0x2SvAeGfTj252hPFoFMSmGU+ET4UBNte1Cw5x48yds+pjiuHCVpU5rhzrvh2vdYzqJ7CdMO0O2pJgEMNs8j0479uDcuWGM+uxV0wPrfJynxw34YZW6XuQ8h5hitupW4z5361PsHbWs"
"A2ih1rbS8r8KduEw25iTWwle8+vXLjz69FK-GeI53WOVeiVJ7T60125p1iy9LajfXnlvdo7gx8+eXUU5XHS+mUOOiQ48dOdc69cnPq2OWnCXBOHTIqW604Sacz166byUOFa8zalq7cZb9M34Nie8sk"
"358Ky6YPhlDo0gEpIa8r5Phh0XPm2762Tlt0eeXBy5R2PjXWKaatee3QemcFDhZNeqcd9x4qXZt+Z8z7M9M+LR5a6JaWPHZMe3R2Ow3xxhsfPHFD1zTXDtxXi79Idd+B9ePPJjly162yvo3Xp25V4a"
"nwuUK9ttab9Hcuh49hjqWl85Qrn1wgTcw59JapjRNuo9eyInO0C65Qz5vOmJct2euHVeDdNI5rzzvrhsNb0RTz30lrkRsTWHhE8OteWL6wp1nPMrUxy3zi3GXLi2L76Wz6S5lGq9pHlWp6q1N+NLlL"
"Tdr689wtqfTtyyyF+NeCcOHDq2g8O3a+bU4hLjjnPnHFM6ZhOvWMOJU1kvVLR4a53hjjvN+fO9Awd8yjfVbmY6U3y51iPSGhWS+k8+Q0Dl0HhTTa-ThtNgDmZXnV0rTto-Plzt0i5IVemZ8ucd34ZV"
"xvbpSIjQ15K3Asa2nunXHHF99ZdLi2mWW2HE92U5x4R3kb1KePKE8ekwjPFtcVDTM+MoWzgueukArVsdYcmlUiFj7VTYoVvbMMd9+A59QHhLrXLlrnDjtwLhiGI79b5GWts8Kds8ephtjfrzpx7S56"
"O9sKsfDDfePF88N5y578+E0414JbpttbLjScc9T5Bpz1yovKdOXHtxta0+eWQ3euLqG-ENhnrv2eQ4Ro+VHkMOubbcmHXhTl1bfM+sp4Dtea44U6LjdsJ55Vnk4vzBL2Di8Xfl05cOfZ5lbTF95c+0"
"ecrFwnBec931i4vXrpLidj47a9uUi5cuOZY4vjUDphHjwcF1ytC+nGWowzbij9nvbJ8Lrx3ChYbXxx7Tp1S-LnEOhZcIdKcJypry0JlbfbDrDpxnSTXXPbnhKuI5cd6uR10Yp1hOuenIs9FxrdZzw3"
"ar6aZYdC6rmTc86J0v1xl0PpPfBotrTNebb4coY9N4Hu0I8sIV336qBdr5bdgtadr57Jw4HXeSGPaO+HHnZL60OVN3x4QC3Hhtt2w5SBuiDzgM0TZ6gXPQUwPgWgyGTjmwVkjhiWcNlhxwkvIhggvb"
"rYI+YdphxsaEPjJArcdSFYTxV1-6YUsIRxH-oRShPhpYWqeByK7liI+wCoSUKCG-6xtSJlTPFJlQgYYb0hptyUU9uVlhQLBoAZgxCSEL4wOlYJBvsyKgBTtkDBki8XOkco-5mAYvSs4OqST8XxTIP9"
"uBDjFagugCCW5dwYLBYQeIdo3VELqSEUSJmGZAICiGxqoBm--8WENZg4YQy4wVCCVJDQR0Kaq7xQ6EGTB39+D0pxcdWKTQacigBgKQoCAiADBlDGSnCBU2qB6lA3SdFUN0ReYQBAbBIPpvN--iixnl"
"Rg-kXZQkwzNIe20aEGlp42tFC-yM8vZvXEeVFkogQDASguE04ao0QZ9xAccF+EN-866hDryqaioAaGQVYgtGHfzJmqEqOstOoMtD2adUxcp-4EwPJUfZHyyFFqCYJOYBNz7kch9S4KWViz+FxtTAQu"
"5IviPqzilemZk5yPXDVzWUPZsd+FGMbN+hBcnQjVBelPPaCRpieGWS4tuo88ClDhq4ftxo+MLkHiJOPNMAQqSCAARcQ3IJLp0jSs2877v4eCHFRNP8Pm+1Gmkh6ACnMNAjQw3TXgAYfJjxEyX8MGEL"
"ZP--sdKDaHcwOaMIpo9gimhQlDxpCElZU4S2MxGAT0A+hyTOLMs2zMC0I+7WxteHY7On4NsyDHTTYcuGjJbfBgAcewHwQl+MUWqqqIhiAst--1KP5ExLGLoxrxxpJV-1y4HMvmBZYNgCL58jvAg8pG"
"XawwzAXcGvpIZPaa0JXR0WS4aHTEZAjFHaaOpZNo3S5FmfLmQT37WuJFijKlLIQ7hSPRQwBybYAIwTOPkgEqTmoYZ--14Ux-goSDOc4PQSh7--p26T-kx4---sRzcsjCYIEWXSAPIMIaDBpHBBG1J+"
"P-2TcadJjgQKpiMSOKgMNivvQztxHJQAfHCTi1ik--7E4gvrZQyszHMwJjSKFotzS3YHH--9jJbGj5tQ2qv-+xUBwcWCi0J0veq+HKfCcHBh2uTlxiX-SlCDYgZbFanHBArMYPm0iAouSr7TJNURSD"
"fpmqrNov-+xYAnTKuRxI1H-8u30qZBcAodS9c9lJBBZAFNggzlanPtT-hkaHFyk1tXUgl2ECGTQ4PF-SkGZRmRH--8ClHQvJ0yqI5kk0qjgU4NG5SJXJgCXgt7znK5sXpjF0Cldu5lyZF1EJteRZ4Y"
"WnE8AjQAZQSEfkpDQIgEqP5P1v5ktd46TwRHl44EipVdjs48GwLyg4mTmtQQcgaqy--5UKnDg1QsQMRCaMkg1p8Bgw8U02FmpGyxmI4kesHitNr54J3FecuBBQaiEzJPICRlZAxld-50mII--9ju4w"
"R1LYN-xPDPxkQ4B4cDm3GR492rOOZhWc3n-5N+eRgTCw+vKSvwpVUMQZvbrGhkIPI-5dEbn8WKHHiZ0VCZZWnFeYBpExkDycSfEG0ZiC1wvFHVU-dFG7pEM4gsYGf-2tvW4PKBi1DloKT--0cyMD65"
"GVNxf2vBPwH-Hw-nxBNffzAsuYvkxr8vi4JKrHuRfeVabHjUH-NvAFQhiB45JCTs71ZEG1AYjj-e1AESNKYD+BENQMBp1AmP8TUYkrQm3lR-9bLADkR--Xh1KGiE--YuEzVUYoERMDCI7syzWNSA5K"
"KygxHEnB8ns9oB9ioKb0hMScqWEH05EpKFEQSHBBoUeTazOrRDM3961NfysAy3hha2JmAa3WSI4CSvBwZZfAE3AJRSQSSNIiRIRZf-9iYMAVZX0KRPCuWS0NPaoIvbTwoFYnBr1KBAtxI5cAD0KWgR"
"6RUkuAZkwwgZcwYUVmDTKcSQ2eNh2ycNpXJDSsx6S3Z7Slkk7z51IZXaM6pGpc5Cjg0SWigAh6DVJJ0SAKf-T1yoN1KIb--rTVmcmdGNNlJVTkZWRQkAw0Z--2MgE+Jw2vOg8hcM5B8nBhIAYxElKj"
"uwBorICc4zlt8PD7siPTRgiwTMfAEWdNmp4OKhUAFMlvhX2IQ4uHf-9jHKR5d5gHDaMKngHy5IsgQ8WyFmRxilRCRn--YipKbt16YryJ0wZgDEUiGvg1MyFELYSEAGiwlsIMddXqIAMgamExEiYdEP"
"-+xUbFU0JJ8XGivzTqF0--Ti-+BsTaC5Pj4P-PgoCjRLJeZP7EYj0wYfBOzeWuJQzrr1AsgRSckJCRIIkEbcUKQzfZlmySawJASGAWwBWSIljhbRgFSSRmI+hV-LvgQa+UEbJ09AIdGBJQhdOX9nRm"
"qnuzkl+JWAMCcwKcI7w2bFFdaGBtgoUoipi56bWegTCbot-5NigAgxIq+DUDxgIlUQgjxhyDPWwU6fOBnDVBRBv-+xEKTRsaQCjVx4CU9s0gCQmjAcIiIhXJY---G-nXFdP9kcHDzYK8AT5SxVA4YT"
"spwAaKBxpoAhFpDRaYAsmwJAfKQwIEmzhOGFdIBnEQCIGiEyYGb-9qGFBTNJgD4U14VEfoCB80LlQhcOVBHw4xaJBBVZOnIJF4YaMBigTtMZIBjG0QBuSdrkjoQMBpT-uTahYkDjEIAsMOUJMyGu1w"
"gF+1KE--+xUWih9DgGrhjEvAZG8iWgcIiaAcu9u04gdJnnACMDNI4cEAD8Q2EVi5w7UK6KwPhBYQAWiBMVBNjB8IEZDxWMDzF0JOrUIyIWqgf9O6h4hBjjJYY4JCyphBLTsCPVsHo9YHChU4iIOy2x"
"AwUsJff9YDOCywD6cc8h5BZEpGgcMwpigY8GgyWRBB-x1cJVRH--Y3SaiFnIlDUBD2UgEPi4hM8cCMYAmyLp8Nhg5cVABfvUIYhXqR0lGHO3fgJjF6WAYjzpQ69FMUKBonZoRQdDJNFBQujHuDJAay"
"RSC8bCWQHFgYpMoXpxBINKPiEkHAJgaa6RKEDcQGbIx1hRNsfHXOugIpIhMCfyp7oyTpSgQkHjqcCCgTbSGgkUlTnoOKxyAOnBfBI4ISc3Ec2gMwBQ8DWWJGaqfNEIkQYYJ--9C0TPJu4J+CgRadso"
"VORZ6Qmx2LqZxQ+gwNMmJBZR7KYUxJXwRtyQCCL-00PvzjBAoYDUNEFJrHwYw0D-+9qtoEElP-0aZpDRls8TGTSJpkiMfmFp2RhEUKAFxgV+ZRgRv--YtDzqDFSvgbdeVr4V4vFr358YXFprmIGqsG"
"CHZgL-hjA2JOuSFzqyUMHGNQKLMwaeKPPjSWc1jI+iKeOBRRFPJDbhMBp3JLywQphiBCHAPtaqcGmESAZGK3--seFiiisTN-jaX2oUDNPqheP8J+DBEA+UyC4kLg2D+FR4ogxYy5SFUzoYskYyZEpS"
"yyKwIRF+vcTj7XrxXK2C7--o1jsksFRLkZWrErksEXFylKLl8H1+KMQgulJQwM0aCotATZhgDoXGBwbRPsWlpMj10U3--7Hp-9DyiIwKUcmYnFBU4VWf-8jm1AQwTIE0JKWDlUZyO-iQooikB3KVmj"
"KyUmGtKjgRKU+GK14hMZ-mIpnQlCryWw9qjJmc2HWhBIIyFDKQQguFDKBMOEUYsgzssk3EOJ0oOqAQOpMW6kbaAm5qG+hfQxX+PCXaD--sdQDaunP0K9cR20hlZEGvbKv-8CrF-A--3WNKFhCYKq--"
"7KeMjgIHXaBEGSkBAS-AaAQR0gwYWPLEe8ZM5ACbdIizWpEjq0Px73C--zpOl--6+vLNCy2DAjNrUtwRZj-+Kg20yamd6XjUcKeJgYQNCABQovBwkQIAmoKLKOTDiNcygEvBScOZKMaSvaf-9Sg--7"
"EeWTC1OLLPzMajn3gRcvfqGVEhNho2VMA0Znj2v--Iigwq1--68cawoQ17xHz46EyZYilLc3fFEKfy7mRdwJwj-hFhsnMLD757qYguCQRgnjBeExcICkCSIQh-5eLjRX2pY0oBm0sQPQ3m4WgkDAIB"
"eIZokIYcivgf6WRS7-CJx6WXeLg0Wn8HQqSh8SLIMX7KQHf4shCYyAAgyRhb37oigVTJJIlNpP-+xmzzCycLGnIHeVaoXxJ3WQB1fRW4qAAMBxNQnSSjU-ZUMAkhEBGWVyak-6soX4v+SkykBPIA5H"
"HyFrMBz2Mr3SRBdf-9HSqHQkoenASKm--j9YGKCjYkRNCS4dn96mR2PNwAU03nU9cVhaMRKTKgsZAUMa6j3g4fQSwC4p1S04GZlMmxeiEpL--sfRsVNyWW0I+UboNeZOYJ6GVH-9noGaUabx6T0oOl"
"0psoOi0h+pPy9WRU1IxGXJDC5j7+gScraLhxYkd--4ebxIhTX0qPi43jgI0oAhm8Z-8jPGPNvgX--Y6wKZCqwJac--7GgCSFoiJBqV+---Up4KTCdJRARJu9C8mIY7Eo0aqCyxRjAkyP+z0vbACVku"
"9eImDZt2DDf-9WCLDFCA+7OCxyNYjwMoeQxIVGcWhW2ECx7RRPg2k0SIJjDJaPcSgmI8MTJopEQIMAkENoP6GAFjibQOXO1+hYR5TFXSIyWhA4yngJSPVmaeR--awAoKg-04RoihBlk6NBwukchhIU"
"BfV8DGsynZ5Um8Ah4UoJzMuQUQKDTYXBfwvK83DEA3Xphw4-j586iQjoAy3OhxFrn06wJ-1csecbBEBDpNeMtQIJqCj8RB+70ZEogCgv-+viCvaofvSI-CWCxQsemTCQT-mf4VZYEv8OECxMnrUprx"
"zBDpTpEkEoYwawYCGMuA1IgnhxAaVgdwMwRcsVIZOCUsIuKEM1UZbxRajVCAw1+dYG3BirOHxP-6sUyZ8OPVEbwiumhAxIgSxBmCTljyEaTHHzQxMKHYqCOHBQg2QZCRoxE8--7E94MGmFGb38mkwC"
"NfletJolIvNgXKoV-1MPFACBcKTQwdqarSgwbD1rAwWT5LTtWzMZe+RFKySoIIB3jq+MJ+FYDIrLgR4afQCTJAcuAis2eINRvdHY8N5WQGJv9SwE-mCVYePwoAVIGUDSTWvrHHmJ6zYHzNpXlxf--Y"
"wODWHduCFLjA4CerCzTWHLAy0FYj-9WLOZMggE7yK0uAUoMx2AG4YA1yivr7+sR3ZLEAT---AAPxyIKVto5eYGZUe6krAjA80v1AcqJgtE---4AB0-s0OcF-eYjAAC7RVeRoyjcpn0LADz48s6gKKo"
"M90ErkYJySxkGp4m8Hyjv-3G6CRdDgKUo1rq-9ECzHBzrzMiZ-qiHaQCZUq3Nsi4x2G+Ae8I1F0e6TY01MWuKXKVWFrSrHucnhzp+JLHcIWCg-+mXgHKGGf01ZQlfbkqYlCoFe7zB-CsU3DERwlHZx"
"X2Rfea5yMOdeOD7PnusHXTDiRTJlRYgI-kDf--dhDZyMQ-rfUKMnhCNcw4ykvMH+EPOIY5wmdetz99A7S7d6QNeybyX2oeRJVBtkLMZnDrijr+nhZyDYLrGcjwP1w8zITQ--QJvDztn3W6z3UMGkXi"
"XqX-CjIQhDd7koJ+Z2QomRwudM5CbReLvRBve0pP7ONnWKk5Sp9EE5qb4RR1rOM-8M6457PN5XO7wu3z15nA6dDD37-MGiiSzHNKHFOipU0F5GUFooHATkazOpNk7HWY47GcYFwLtJIHU3lLSEBYBj"
"kVpAmziRZxfD9T1Hg+Vf-G7uk1FyIv-hq+3OcZkFzAvY-SYSKa-QUEymztrd2PaMHXYAp---4AB5+cJ+JWbZFzYqOfPkZPgK6yrwoYdDYA80-7SAu8o69UJjBwkU2CJL6y8+8cgEkm0ERrRA6KTUlE"
"a84whhbbCDqxnwsKvkoBzZViUDTDQKz8oqYIiHt6iCHYCWS0SCG6COjIBKaxAyGECv-27ejHwxlEmIfwxUQGyIJDkwyRjW1aYdFlKEmHfJw1cQJFlS+azMdDxooYMdMhtwfJKDaKD1NU23kSMFpmY9"
"TKf-qaIEpbBQMMSD4Ai2hYWgSuphAhh4oaMEZAOucNRThJIykEVrGgvB--8-30Qmdz1--Is-+BFGnkdADT7b0wMoGbc4YIIYKWO3s1zQoq3O59FRNDEgAZoZygdMhxlmTIxIJ5pcWLQ-G-eIASbK4J"
"bUTtGnYpj4SaMUEaWkVmN61zY44AJ+BKQztARGKpoFBNhFwSOOAYw1-+0hhQoQOAlP-9TvBB5UuDQ1WgPHLk+cXBJ+KWQo18ZVHkcOPiwiBnEPhQoTbqm0wZqhxzHbbVi-5eRiBwAQ0WpxASLMlyKD"
"DvY+RU5wFPiVWCm0EgpMRs8yXIEeRBxFOdO3CQKOI--9iOvpoIfdkqhKybCUBRphRZi3DGB5E0eGf-4eAElt+WdS3CYK3OH4IUBQL-0NwrGKDpYMRCZBSaFnpTjDAxyYnDKR4SHPRwlTYK9EPjphjK"
"ccKPI5jOgAv1I6Df1fbmcoQ4MEoFEzRgqmGFY0uuBEIjEzzHnzlvAy2+gQH-eAYBUSTBxkkHFrGxhqCBCDJe7qkRtkD--iyghBlv-rjH-VhqI0iTBJAq3OGKMNejzJo-bwYqTWkRArX0RQSTQg15Be"
"SQgg8a3fAKqRGHyEWPapXHTDOaKgAVuvjVTxVEwcCDnhRE5S3Nth4JAJFaAZlHrYugHPToerK-gRgEoug1YHDrBkDWc4A2sEE--lygwn4KAlUSEc9qH56Ppko0ypXIv8zAL-9-o3AxIF0hB-CsJQaG"
"DKN4wGJ8Gbw51uCSCrZ2bMEgZsQjZWRoP7MsfgvViI96OXK8W3mi4zWEm0SHfxLKTiy5JzZMoB9TvksWlj4I6Og7---sTTBgU148Km--5n1BppeQsIUJdJIQBg+GOMBIFhewBgsVGGWpOqKEhhSZHI"
"djxr0EQPwTcQ3kUIjMCOKFCRQedxogESKNBTPHSYQuOEjRuXOKwIY78-18CpkRr6zYRXhhWFAgNgZJCmfr8AGECtrx4Y8m8KVEhQ9SDMz8eUlf2ZcSVPN4sEHWKAYTyEYYBFCwcoMxxSXsz+ZhyNEQ"
"CWotsIkFWND-8SSQg1RT7kY1Gqj3--X-4T-6uE0ygAphSggKWWDyRqJJNF2Fw4VuxVrFRzI9NK--8CyKiSelthNlHJMiajEKkUVOxGVcT5cgY5tgpZBubFv5VZypEAqTCG6jXBhJIf+hJQ1VmQ6U9-"
"-14oA4bDDxVKKHARSYEmMTUx-1qBE+LqRyYy7K1wYeSdYpKBttWIeHcscfjQLEasDHwicMRLBCSJpDG3VXBzKI-VVnzR4GRmNrnwsdAhnsKMrB5RhP9DJPUAq96mHqW2TlUZMjhYNwSNA4AH2aU0nm"
"ZEekAfI1yg7FLiDMKATVtuNCHoF8PiT5EtYmJjv4D2sXVf8iZR-OPmeeG04F06RDAYDLCBmuAlZ8QGkJIil6kqKNUxL6kUwsdCf5WAo6g2EgCaCFU5odcWZqKKPpwaYRykFDpBi9EYxjaQbDqdoLHD"
"DwQIHEdnezVf--2I8kAzgNYiWDssax0AZqoQoMQlRbJA8CGhCa6Elmhpg-NQSUzKzZrOFurDHjxC5+RLRRKn--Hx5UxiUEk9bkzgtWwiSDg2gkTtg1ZHkrzSx8sGDox2dWvAo59-35546BCamotL6e"
"C7evGnBMSiLCjBmRYvGDSsY-pgK6FQ6CBiwh90AQCFgwYGWJDQUEBZAGAlFeqMb4MpBAVhowwzosqcaFwymhDNGxYgYAaJF-4bTssEOFd1HGVCDQkEajjFmGZKkrGegGxB40rtCG4MgxB+FnIf-y3F"
"RL5q0wAaeU95FhHAS6tjiPDyBUmf--8AA9GO3wF--aUQJfQ4GZ-REnzsOIB6zRSWoPHWWKFeShcJSoyVhAsYxhSWkp1DOCl2ACmrZ2A4sx9VEmiPtJU0I3VKA3gQBAYp9ENMQCjeCBBQEteu-iWwuT"
"ulPdYCZBsVke05YJzTYQoz5ip38G5hXK1Qr---AAPvZiQJWi3zB5UAKh-utCzjNiRImkX5BDoyLPOthjSqAibdjjrh4AgFqSmCJcEMAP9IhpIHcMyqm9tBI2wIIfSA2shooSpRthcdEC39oH87j3Qi"
"AGjKwImkLYVyz0oRGwf-+LWoB7SxQ3D0boVUs4jxQdJBQlZ+BGQU0ZgNwJBoYdcvnURrTNhjKMJmqT9kQOQigPTV5hXeIyRKWuJI5MEQY4WmklvcYQvxcRBbxAugsE6HLcQTwTMGgVrDx6KwnH5+Co"
"J4gOrgyQQKiIyxxrpBTilgAOfVx8sZQkD1McxgQm+DulZsvinR0NGRCI0WlrRrzFjXDBCa+OJoYoIBEqpIsotSIfp8CbsoS2qDFzivFwgGNRR+BN4kYMeiW8EE5pYkHEEPKKhBYs6XYkl0yBNY4Y4b"
"--7G+KcJBNhjcMSjBUcXGHmArE4uWIBbxoMSskemO+YFZSFopPJ6UtsJD8qLwV4ZieVdCl6IUeiiz7n4RlDAXQQwMD+BSnQEJt5xYJ--7GMB5A98pCQhE96PaDCzQDb0EI6hgzDKcqDYRS7QgP-+fr"
"9eItrykhkDUeXCw3ERSQkSrwN+4XGLq1urRdOvllgq7dEzOSeq18GOpTR6Be1-VyKiHUo6fBLKQIMKAu7NIVHnHA1FZA2kgDRRh3qB5tYSjKQ+XDtRQAxniiZnAsEBBMktLSGkqbViuFhCYYhN-t4T"
"LljIOCyDI1gCawceD804AO2loEPRW6EoyC9duvwQ4dHkGYGXheaocweMybMYT+dOA4OGQVis4XwyTMN382c0t+IXEJZ6hwmXUdSw1HpnYa-YQkcaEGGEIiTJJIzxcXlg7I1upQH8ujNg+e--U+cogI"
"M0AkE5yePQCMUsBKmDLjzBwzEbSI8fYVYSIAeyXEHBjeBAMcDmDbquLXJ4iEzkLyJ2SGifCISdVdSLSj+V4GdFZgZlJKGCkGddFlL1P1hy4qbsPmvxUYVtotUQuC5iopCivUSvm0eEhF4tISO+hGAA"
"g9QBBsp91uVJIObrI6iwkfIPWwGcdNP9GGQAoo-hFHMB1SNMSPHOEEDndVUQS6UVIhoaurcZ--sVkTy2ZYWPkkxpRAVBZV8+OBiS3OmQJKBGmGJhrJASQgAoE+gLUUAuqElGxL4tX8IjAZQYmCkHAp"
"Q+HQEU0liiPEA-3IXRyA5t--KhkVISmP-+LwAz92GbFDkgBHyTA4qTk5vtwBgIiQFMiGQCkrz4IYMQDNWrLUR48IT6uUEtBQAEI0GjHoQAb5K0-lQZeBp4jVgDFghRDCWehUsknVcRvyqIsxjClp+p"
"JGWj9IINxqHSAQZiBRiD9SwCGTB48gRFxCxcNQKIAknCO3beiEvo65PkFAWKCLf9unghysbUDgpFhFFhf8a83QwdjzcZfxtZJhBmgBD+CZC0atYwtkTdLnMYfFxkmOKwIkyx6IloByihYsp9iTj22z"
"x8ECdwyiAJZsBgb8loTDfrUCx6YkyB5wmfGpYmBijQDvECQ4rPJG4wUSkYhwYHFIQaghi1k7YjjCr4MSfEIAw1unD69CMIP-2SIMJhyLEeRIIG5AkUIImQ8KVYjU86IpLZzUE0ZkEV09lERA29WgrQ"
"yyUcmPIHpRBlcWMEjeaLf-pBQgiBpYIWVJjBAM6+E3YOANJFRrL1BL-0YI1FJnAM5IzsKAhWIp5VZwJShjU5Znv+LJBQUQ3ViWRU0+--cuTj7NHA4ZMAwSs5MABziCMIGXDH23Hsot0XLDECojUUA4"
"RwAOvBHGJ6-CsoILByJd4SjocjnjhOQETwoZk2sqmFmBBOAENT3glDYkb7kZWIP+jGcMg--7E4SuLhEToRCIVIPCCxsYmmX8+NLNgKYsUQL-oVkcSRRjwXZVkAoARWYKOwSGtUyTJeA--7EqphLZYq"
"LMg4SDNkCzM8ojT0wjOT+50McFLUsuDjGwEOtMzCxODAxbNchy7ZWUSUqk8ScBaQ6WInphqjUs5KH8mWqmCJYgJ-UnoBkIHAyU0T9bWM2sSY6hANBwHTf82RHilaeUC+mDwgZgQPA844d4tOPmT14e"
"BDjvBkRnHvisk7YVeEkzpvkEJhaCJYWz4ARAaBljkBpEdhIdSAXKjiUOaRTAqIPXKlCZGomSgu0EJ4wEUQIjEIMwSz8EQlkmmlHaAcMKzhEmunJAYeQGI4iyiU0gnFNFpL7VYzmiFA5QBZT6P6NQ+U"
"DU8CrNyQhkbKojCkgkhkg+cES8q7NukR18ZKSG+Nw3iefJRTc5I9SGmNUBJczBZ4-nFwPJpybi+N--8UgesyrtQcXYg5yx2CpS0Mg--7HkiIMllByKEcAhBKISCniwxCKK2hhLWBMB0QwCgmMevGog"
"cmEgeICKK6OCiheakD4QQRMz3TRgpWKqzS6w3Sw1cKcQUgdZcdemdKJua+UpH5pUAqV5gplMGk53CYLi3KvZBU5XwcCC+mychRVu9I3-+FGYRpOfSifJR6cqbMD97KBmHFiNbBhahEzSDlR1LUmNWV"
"pYWsZ+YMqh-Gl87S+lGAhbsrJThPrt+1ZBgyacDhIgKIcl3sl-AKq6pwgvpIxNT-k+HoW1u7yVguRHoRg4ljaKbF141rVapvCCfv8LKsTkR+JoOcNP4LFvglxwsjIUKeSyHpWaFzxTUyLNTzJCAmZM"
"i6Ubf2TGXIXPknYA8xiYKDL5EBJSv4hdj3mnhIuGQNB9KpnbzXhQjBRwuuqJntK4h-xfl6MgtRBvlCpag3kBXDxJHN2v50qulZYyH5LUo+zKCgf--YhB7RhBUHtXsRohPVCX12P+psS-cIZzyV8Mwm"
"AI-BZYcliogUePn3DyK2MoKmqIsAGvnDgSu5Rn6z1hv7-1V95I0TMc07M8jMEKgNMvrcdvAUO-7NQ+lPoALTONuUYSwonTcH0zzhAiwCtx0X1f-GTK5Blr5nXFJPTO2wYDgdJXGISgtMZZrCUBCdJO"
"vC4NBYA7bXNUJRgGVRlT0Yqx5PTDspZoIolMw34FhP8bRZaThg47JUP--Y42fA9ZvIYiSC8Y8CVWRcabg0PdKLaB9xROPm-GLnkQ4eAa0byIhpkdE28zRh1stY8B9VDI0BAm0UIwhTc5Dl+1n+31IK"
"nTBGQK8bI+L-iJtDv7ibIQeKMYBmY6uQQJorweeuhHHQIxrAin0yJN0X2gF-ma5t1OShaCG8EESAtFFcMTkAJAAeVYGZH2fYdIIZ8z8hI1wOiVmmwUVzbQBd6gCYUn6Bx+yg5ME3LDrO+S2GSMKA9Q"
"nEhJDpKyULnOEv19J66iI9AqcDtSQZANZI1a5ISGDFpKXEZMVhBO8sCEkCBwUDQ33CN-3E4EZEhSiLZUTAwwBIxQFvUphAS4iwRLOUPRmQZiBa6MDYdhpHzsklhzJBNmQtTXjhOgw+qKtWXi2DEVQG"
"a5UtUDXy5l65DrNVVApxZscN9C2rrzfAFcx3oKvab8Qy6BVoGIKY3RkYdfjAHkcjWHJacD3HXf-9e81cdUdF--16AQqQTYvp1lBkEOEQUH2+ZFgAf1jHYbyuH8kwF-8V--2PFRWYBahFnuNZQUDWRx"
"w5GRyJfwMo4kmmC-WaXyjOE3masg8iTrv+-SHcFSCkVCX5u2z26z2AUyEoyArQ3upixUoQe+Ge93sRsD+g4BfIovk-BHptbnOOMdSvyMKq-oqIDKTkx4LT7CkvrQw-oYH4LVsxUiUZnJqeOCQKbOU5"
"Sa4V8ss54fmrjgYjLZsr7dNg-63cG-9zPXyiHExA0SQgwOKJiwPGCj7x1DGo5N0hQDqbyy0m3tiP-ezjJltdxkA36T9IAN8K8pa2PhyWHMY4wKnkEtMyeiK13FzS5FbYD8+evPPYpHmF2eYo-jAhNk"
"J2QCIoGgI1kPwc8oWjfnBZnMSf--X6FymwEB0H-+hnJ7+zOFNzGUIDdSiAhFIsMd-hxBAcOQJHeKGxxq6pscrksx+eWv8FVQcuQLipSGgOW7YAqq7zKsuAuHH-h4dK32YbycM8am35sFlei7mCxY7m"
"PhRRr-v1bEos81gG9cZrIiAYTWA4YJf8VJPAlzFF2Y3-39lHyTBYFN+jZDRqqdoUwMhxFXEPOlE4ABFzHl-oP9a2LC4iJtRiwrL5jAEmz7TAjmJXyWli-NeyBxqLCx+yxHno3B07CWJD--r2FrcGUT"
"jwJIGSiQ0pRFpYcAUH0cr-+LExUF1MTgj1jUHcNoMfzIeJlgqtiBEBEoNKUDRQSKbXV3KOAgr95aMQSbHRgAhoCnMOKJhKHsY+kt6YWmCgEE8B+j4OYCXmg--50oCuYth30doAUSSs9jGgfePjiB3C"
"Cu0iHHKDDgTH12LjAfLAPDNMVBSwPzOeghQDjoPDzajgy-DNLzvPoknerWD5DeJjEAIOHJNsmUWRABlXs1cWZsS2j+nC9fFDigwURSZjw5G2+nk8PGXWYminUgYIHE64Z9B-s2wcHjx0im6glANP71"
"yeNa5EH8W5zW23cEMGu7-7NMgTdroyXjWaf-xO3YVTWW6494h80+YzFIk3--60cXQJOFh5YuQiktXzahIE02EnMlfPFnLo2D0amNOg-WQH5mxPJED4xlK-NtJAN4oa0pIoF3McXgkujTFjkI4xBaRg"
"Ql5BJRKBFjDv+BMH6cnCRPMcllHHspzlqLEsjHYNiyIcoUaSPgLpA25DrKt0el-TtqulFdOUgDNv-A+T0MYdMn+UHYHIFYj-+vIZzN48x+J4P6VXddML9q6wKO63eeaEjBLMRjC2hKkeZTi9GA33-v"
"TgqVYWQvNdYKYjEIcgpQifMXCjAtEpwv+2-4VwU1xJtv4DiFUhIYwyUiJwwbO42N8T8F8Ybby1N4OWvG3bGeRqGKFqqWlCQlFLPrZXzpZgD-idcEzw0Lmi77O1pvGWnnR9sm--R1wqyiuCGUYeKYpo"
"kNHEJpcUxrp4LlVPEWn+QSZ5FUK8mcwBVULAjHGxGiiyhFuO7wWNCThSaHaPee1rZHGCVwqlUxXofoobbGFfMeHGyMs3yWGBqwTcSnbIY-PGX+P46BmDFDqH5TNcIypAvn9VHWKTLf-6PBe6lnoEcR"
"0hiSdHcC-ebZpbCE2OCQmywK41COv-anlHqfATCn-W8og--KxlcZPXhIjuj0MTCPzeZGsb2mhO36c344hSiCll+BoTC2UAURMWZZ5q2IhTeAYNye3gsgr7YhmDQGxCLcJtpRqmZUdwIioa0KcLUrJj"
"y1lMJcd-3Y+fIGxyUBdmggNCLqYot9JfSGOoPGk5wi34WFFgFyVNksj7CGMA0sliDlCUx548GeeAQCw+CDIHwR0AIPl2SUU1yctlgA4XaIINVYL2pHmu-5rSElV6arpa7GTcK7ktYVglz+NQdcrdch"
"AcK1pwskI1s8-Fress-7e2+hhZIiEw+yNwZbAtdiFjRvSIJK75O8kvwJ0mwesHvIwj6KkEnOaaAksZ78XynqRB8bMDCCoAODNnAcjMl9yKx83hFX4yyapSF2yC+JdyU+MMFo22-8cZvNRQERADAFgJ"
"uHUD8RyUABuhis8FA5aavIh1IMCQKQNuDI4hJnaIcb7brxCJnNR1aTgYp-YQ3SJwqQnp2z-3LyQG93gA64YRwEd1c3lo5-cQE3cAe9tGkwgKSQ3hRsZK4xYX+L5MI65sjgHiUMGZ1ZtGUIoQHF90VL"
"GPyOKDnVxVGMcZVg7dj7uwnvefIWOUiK9NDaI9BX8-A7tUAGAhZAdtMEKv5maaRr2zPX9hHo-APGFCCSaPZFwoUOCHPLf4dFPSDPdmz+4kTl2b45SR7Hm+JRiAKgrmgajJBkTWQ6St5gypPpkKE6Kr"
"YPt9umI0bOAG1UoprYoGi-9xaLP-Kzxg16pAtG5HfFwLmwJNyJb-uOXWOQwziGA0AXTkjVxGreHPgDTOpVAKBZJUsE4J+Kwu6Q6pSOVolFM0ha40MOmLeSMqsK4FlJjBHw07JTkRosXg81PTsF6Ty4"
"Y-A4wHPny5W-f+KAx7MPggnoUAL4nC1S0f1swUCoLoBRSS1Y0cI-XWpO-uNL4jn-8Z2IKQ-FpAqXXtBv7dNq5Mo0VSA-P-4alf1GL1IzlRsRJKDwSRqKBdM24JzgAxPi+ZLkoz4S8-GJ5AAQZl1EI4"
"lP4q0pDpiOPYZ-KSKhvnlhDvfgxHwOMcI5ih0b+4-2uORFMp68Tb56ncO-IhYyetBLM5wyFoH72OQgTg0ZjA1R1SBdPgjQHVIM5B+CfuL1voq3BE+yhkIC0WDndpvMJiyP-TcKWK0-CVq2jPQOCgmB"
"-2-+Znvla1pkFk341dsu14wNC8MQYl6lggkJw3DVdi7BLpqLU63nYEvvWdBXDIM4gFoX0ROKotk6I9SmWHdeeCVw1IT0yLkIBCMMBKsQtl22ed+vKDHGp0FVLCZhndE-t61-aTYSehf6+HfP0wwhB1"
"VNOREFz-A7Ut88BJV7FGEmzJSp6ofHSI4DWGCorgaAVPBDYREAXAIcDt7J1KcA-6XwIfqH8pDnadMhZs+23CRTC36TJGopHcg08CvXeturlTrkAtPYBs9fl8iL4W81jdP7j9lNPzM3xbAiI1SOBKkt"
"z8WmkqAEGZMZaNUYkC0YtTMM+23QOcdcQWYln3mWT1R0Mp40g9OsjwOrosoJxl2mcq185ofA-ErNchKqRna2Qa4n5T+MIfVdCyhioI0c3jOwaAABYix7vF2FgrXf7SdHM3OB8malmT4Ujf3FpDf7Pu"
"jswRWtYOiH0bgjVzLcYRl0jkRUt73R9uHweWdVLlAoRrVmVJpOciTJIMwuU4JOxwfajLLxJBizcIWxnsxuJZAK7qZNfjsApvNTdCUlGPZME9p6kzJgRRuufzNBrCAPSoF-lalgjQdaq2DKxUfIw4g4"
"srf3CKBmMEuMDmNMEM5znb8NAiNKKhNzLNRma5klwLgFehqvnEmDFeeV5dnvGNRDF+V8Bi6g2xWe5qZRSGfJiDjhluXMIsVBdcJif927NWx8NOTDBGaVP+pDxEOaEOZt8mIZIYTspnadEngfBKVD+z"
"qqlARpP99BvcX6Y+exBeOAMhF3W--3EW8VFkGmt6D7jOtMVmXkGsC4fuE4cSI2Rl6Y-3HCLQCgfk9X8ghk6-VZ5GPwtx8ZXCkKRdMKUVbfyCazi5aaNd5o5OMAm3A7IayxDn05W-w8tR3+LGgpTvJK"
"EZllZ87meaD41Dc-B4nxZcfBraCVmb7BbChVouNCrc3d2xoRZAlY1bBwJItig8iUQsYNWpaeo6gSSof9-Bjo9wT7muL9Bus+0QVyomts0pZSKuHqs0nBSA9gXX7mvAOTDIIgHjp8qLjeSLkQSYTg02"
"+TfAYoqHKTaPtJJMTyZX7w4GiDNfiSaJIJkRt0QOCBgEMbd6vZDyz4QR-E4Azf2-9GAyF-Txr+3qT4bLgoGC64y3r+WlMy9kay8hDuYEVli4+Ho9nCax414qTUH+S-3GcMkG70lERT4MaoWNRYBY-I"
"8LL7gyyZ4UCXNel-bwD9LEihUKncCuml+YRTBNUfvsYmM7tToyZqv9xDRM7B-haaiwGaKksXLz9Ap67jUypMjgXyNLJ+OnwSHH86DRL6krWwDWiqNWAgVLPqdCkxHpQodSSSzj+0swcKjg0GSBccEC"
"SqWcclTsUpSDFbk0ecgFVThuenRBcUzQFoV+qIGMM31fXF3By3Eq5BNOWJNrItrSvAM0fG0sRgW0lPhz9IvmcQwilXLEc3njsVC1to4eQ16UfhsvhHAsJt0ydB-BXXUrJRVUjDiPPqeoCXiqgG8uww"
"6tHnFkJEyIMNnDGqRnDx1ETimFobuDxj+dwG8WxI-FbdK-Go+kKtR93H4f4GSmi56ad+awzPFIBtE0Gx6ULQUO84bjZHpDiJ2IQa6STblGoA8JU1cyOKEeyA9EfyFOXuRE8NwoWExjGBmEBwrmQO6N"
"PkZagJ-11PvQR+71RBKJhEB3ebLyDb6+an8MRRw0hfzsKRCaag0wX-FDGBg8Y2U7n8202huI6ZmA2RqAKvQYiz2yfxlcVCxHJYmTAvI4S9CAuGV1Rpmb5gpeyAOtZV-JY0IxEL6oyFQ3CFvJv7XgcV"
"SqdPi8hj2nevFq9PwBhxrDEXxL53kfGGzFwTsnfAUPunDLWhs1MO3tMQD6jYsER7dlFIojTJP7jKlCvyQU-uJeI7T8cw4y4oBL+ImnIMRULUgIqWTg9+IZ-ISdgg1xx4G+SEKLyYfhMlJCBDr6N5br"
"MudHLEhNMlTUshxxIixRPf7ibONa5lR0xEY44JEPm48sUHTXXB9CJooQ1GeAbG6EHGopHmr0byP+Lg4GAZwVDULmSwzHET+5XBW5VRtPbI52+Lw7CyErNkfdJwY+TNW68uemQGsUQzTsdBHBgJiYpe"
"ceD1Mn3o5LombQdmBzZ2CjdSQyJMOJCGPS1b5Lj9GN6CM-I-7POrRjVA-ATx0yjSSab1kp1yiAkKOojMTRYVfVUrhAebfBIr-XwsfnUxS7DsHiO9eVYKSyC8lXtfyckhJOURCpiS0OXQ4Lshyv7SF9"
"PBQoFjAz4XohKwtyMjFWBBQx9glolXNrHZ2Cpw6ibB-bynbiww6CNM5F8r+s8ezUx1Pn0A-tfDT0GigJL0WmW-WcAtxLVudgRhiS0EB0Afh95hnAV+r2d8E8AhwOJA4pWPP6sbKJ8o5toGZJHC+3CX"
"TlyywrvnQI8uZcEx522o0optxrvOnMH55hyfK1umnLHtzmNttSTS3W8cZUrpg5crTCmR1347EGVYq22mfHlVJ8ccF5RlXGHDA3Z83qm2mUS4yy49M7XtvbiOEu2fHbnw5Ul2fnR9nw5b48eUOui68c"
"bwDJQ307ck36VZSYMYI-KR54H0N826v2vxwwthwwcV7Yra2Oukn34TTAddjj0uVOE4ddQPtnhpp21LKb1hzTWMHyTjt0ttsz3mLHCvLpjtx4dOsTz669seHXKcpJONr8m03jEZS2ryjw1t0Cc4P0zj"
"fOXRpQTA37Xhwy54Z86Xhr0ftlTcuNH4w2G7tw0jw4FyrxtPHQeevN6OS2G+kj0E91w35zwtXXGvDHDeAnnZ4io5Yca8L1fTKFdsducZTbLXDPPPJkxbaOvOt47HwmPS22HAMN4cihjSHKZ4I+PTtS"
"Xbsd6cdr4X5YHw5nHleHCD549U7YXGFolrN9U5cNiTXXnbDfZ+sQps+GfIBjxaNc+XAeJDwx4a704VMuANWajWb0x1vli46M2vHSFGz6hq9Z016czqGibb1nDNcMs9uLZaWeG2Z9Hou-Pt2znhSw5b"
"v11CvPG+VLcePLl10tyfReMusHvlr0lnjlMqEGYYc6hgo35B252tPbQ949c36R6V5wyjn259HXORke+gDwo2k0fPKyo0lQhRRSlibTDJFU1oLWMora8JjSKepUMobI0jLPFY1tVk89zLlzUPVGaREz"
"4gUTzQKUxdUNTxsPTUyg9dwLAlmTM2wJZiQ0jfQd4JmLgkhtjnROKZcK1ibDDXa8Rbp61ULLK6I4DVxpOqyVqaUCeYCZpEWSKsWuaewJLDjXKiCA0KKBTBWtki6ZLXJfBK6V6VU1AaSJFrJo6GIXWl"
"dMdQljgodJICmMC5ZyW0HMe3TWsb4ZQZY7U63Euz6ggteT8OVlDo4HxUyuxSx3PrnjM+dm0pnzeMtepdadOE8YPLGKvhz135Brx5YS2rwkISHrzbjbWemm-TQcsONu2yFpwrjofHE+YrulOQPavAFD"
"Trv2CF4cJ8a0PMFnx69eA749A5348+OpDvtn0TTl0jwzhAOmEOQ8y17c8Au2pVHXjfnDYMcD2yx4vgKbZYkdOVVryAMNz26Z8MdctQqfPaQ2G8t+0wVktdgVBz57l24dEjGfLsfK-SVMqxss3h1acI"
"hPHpjxw5xXk-NKDhyy0KMNJrHFeeZDm3WfTTrnxzKQw5c4z35DThlLTG9MZbVtw5T5u3QuXPRJa7c+r4awDGgsMb5j1vrLnlrmVKRLStekOr7zDPi-XRoH0Vs+eiyy68qce2EG0umqw4W5pU8ocIcn"
"p1364Ryjz4WIuFgLXO8Vwtvzo1cpynzjw2FIbJh0ymsprBAGVQJpQKhopFVXQiOxMBjGa2F5jEOdk1SK4nxsXOetCBUARTbTFdZTNHIWG2wssCp5UvhkdLEFaiXEYgYrC2zGqttHBKuMoTPQkzJELl"
"sdOGUtlR4LFhVGGhSLInQqNbVctUsNUki6RVGfNMOOFzbZIJbH3EiZO1FlFUEwZDEUZkgp46Z5AnGOlaaqFArmSuuOU0rKoTQIghgiDay2kZIjQxLouupnCd6z7caZ4pXlNco5wTLNgeEemjc+Q2w3"
"534ZN2248irccZX2Q05NXmPCsd+JR7YYF20lV+mXOj7cCi+ku0+PTXtVpy4Y8a13DrmWOcIdYFtTOgOD9cqI+HFZZJuoc9mWu8s8MuhrUKmm9+3QG3iz7v1hpNm4FfCGeCcoCXC4dU5bcIiW4z2TpJ"
"ewJDSWjU1jN9E46HnHpwXDLrgiT444ZifSvaXSEN+WfJ+eY0Z84uJIGpyChJIF+lA4VwAchFUqAA0LcE4NDFZrXpFD5rG1uEM0km6RYH7B3vEnftddqFeaz4bQwhWdEo5R8g1YT0PLlC5HVsvngp8d"
"qbotlh7ix3-MeH5pXbxU4dPp1fVClRouhJZ4Xsf00diiEG4T8s0amRe+YbdZUWxDhgW4i3pvJyInOY3lIYITgjB1FmlGUBOh9Nkt4WrIRvfk-AS6V2-iMBzObXFgTsW-jQnBJKAYTYPAkYgu5qqQ0n"
"eARxBE6Y67qfg4DIAyGDEKqv8hRdPu8+zPm+qW6kEDpkZnFhizBdN2VdluMvvaT6hgsa2mGWPB4clKZLTGxVH0qznrlQU13xyBtEsUDobM3zg40pI8KuAhyPDo9FL9i4JVrzhbI1HDlwcVoLeuWksA"
"mIQiNV-ITNHkUGgkf-kaCPpYc3h9M2y0kb-73+Ab2snWZXx7ZncyGdCYyUwlILuPTA2I5jKKJAt-dzZZ2mRihE5Km8zYqQ3FDaQDtSm86aDlVn8Wa8sRRJhOQn9UFa+Vv8KVz6j6xNkVJle2LZClDv"
"xrehQTciVx2mEC301+lgdqtgk5GLDDY+WyEDFVkMgQxZ1uHQZmGrLyS25OTb7EbB--W1hSpNk-32GpIxw9pBYvPwDXAYzHBqYE2ZzEiAivGuYRI442XF2m9hszWipDJ1kXb8i8en0ToQJFnWW0dgh5"
"vWcqoWNcMwSwIHKA603j--+ZGARCOofMFj4F5WeiU9UmiqQWk0cZEdB4c4HAzXHk8Eg4lo8heOG6ERBaeMG-1uJBziijfjGTUgs7+kqSq7jp1yQNmMjRQX-KiQ29Uih4GeH1EprLO2xq1tgIcPwWaN"
"6kz86U5COuucou5HeQqPlYw2Oq8JwWuc79q3c0PN9s5400ootghWm3X0+gW43YMia4iro+NaVnPJr1NqBf-MwENReLBQt21oOzZ1EtiTi3YIs5opv-gZ+sj5PiaB8CDpozruoaReEt5pjrvp8Zynbp"
"a8rDOYSOasmGHyN-OOLzM9AElgyabpxlo3p0eErnz25k+A96pnivEePGsEXaSiHGlq5SrUOwX4kXktlxqphUjShMZfQESnoGsoLWS8wbZieSUKJL8TjIPRzeuP8VVc00GwJ3KdvDj4iTkQlP-H4Uo0"
"43DbJId2CMOFb2BTHYvzozsCODbEC+crRQ37Oioxy1aLxIfeSgoIu-2LiGlN2+OKIH5Ft--I5ClraDxvzv7BZjwxdGAgvPDKaTdOH4RxOhPKQx1J0BX6WA7Ub4VLM0uLpcCC4CLJRBWH1PR8LkxTyH"
"DQn-PQdo-grzKB1-+Dw3eYkWqXeihllcpPQOIwcWX6r-xuqB8IIzQuYFFol7nZgTMf5vmeXxvRpPjX68h-q3Rl3zdIvBHB54WVNwHfEHQobRfe+zGBoB3nZWj2Bv-+hbZUhQiMQk6rYMMg0cVvn3-P"
"zCfITCyPawga86FEdZWwOIpHan4kxKGG0WzjJTMvP-+jcqqi50UiKAEkn-+5OazVAreUxubaPqQby2hL1CjPggQdl1DHjx+AycyPES2+qQmkx24W03-25lUYjOKWS1B4Rp9LpJnXzE11HtKv1rvg8e"
"XtOjoXZGTwcg-JXEpDtEfCwuOiJhzAZq3wreihNGMyn4nc4fNAOHjgRWDwWJXECPEk5ee9h8VlIs6v4q5bZPGxGiMZPYxlt4lLg3mg--L+eSFv8bVPVl5MQMMjTBILak--lXcF4DGawP7axoMKW2kI"
"KQAq7pLTCpndt4v+RWI9ByPRzx59tOpb53xXF9GThi1-Q23ksDoHGz-cQ+HJMxvkdbv6WVjCJkRlv4+JBaYsuZnOkNFKeCzNKcGl4FTLAhCeDLQCwIQ4+I7rCyK6+q3SRJ4MxEJ4XCVYpI4BgSHsQQ"
"4Cp0SxKB7icrZYUkJ7AhIXEcUSz4xZOFrCUH5SiJAUScddFScHNHK4IoRxg-iLeXNJAk2aAuwHSwqHqi42C8ccixnSoQZB5viI9HUvtqh8Dwn32yF5NP8QHDD5qMzP4SIaDp9ClUyKk6WwZ7+po58-"
"KiaE4USukPeHJNYUuQQkqdZE12RvnnHzRT-p454CXAI4H5aqZ+y7bhUvaKCjk-2-5CPPrWxJxGwBxDnaEMNAjJHpGCxsitsLBEJsoxJc0VYcXM7YTg-aYcsHuLMQfzJZD--2P+BxBIRgCJSbzSz7-J"
"w2-Wf9q9g767ztyfi6xMYru+yESu--7HHzGpSHYunlsWy--7Gq1UufxCZzxYb2x5tklyqxCzN5nxyaefo6URQyQGPeIONZ8hQQ2JQf-G1Sh-iM5UyxbMEIei6eXgAuYcJv-0Iv-+gz6a9JSI6q6Eic"
"DnmrPDVwJHZ2gRtUmMubgtjZEIWA4gnNYVgDWw41aNk8KGlJL+rvoFxCgop6JXcxozUC5pjjZ9j8p--q-5+3lU2Ol8wXkMnKO45z--0tKl2Ys5JV-vPZpzLqrMC9F4-DYH-6EcZrWaOGooyhdhKJEr"
"fLaTYqHCqomuj6lLjoUiWZJIyD3ryNwTi3B0FUYrL+twWX+JTGX8Zw7WpsKheGD7JtMdKhIJR5R9bEBHg0+Wk7HvAKAM1tcIy7CYynzwnhRMu3SlJnLWlYg2k7PfJyreLEwi+ONonsemfTwkQ6nyrJ"
"7LBEIYpVveJRD3NECmHDp8dnm-EbAHdrlk3JznwGALq9NHD+344RjDcCXLs406+EhP4lcKHcOC6WMYbownPrzBsKwfXYyLf2Gncj+107VBomPz-ruOLGMf2FnbM3bCeDbiKwHl-svIqtLbdaBzg+p7"
"8m2aFiezeBl0c8OFHJ-kHuusUpz93WwPuBgxXAIyvUTsvLpG7Cv9xxYMkUH6d+H4IGgj0gAoY2kgPTWKdr00DUBICUr1X0WY6vfSPHhHGek-znLcZ6-ufhtUQhao8YYyVXoHncXHileC+CfznFj6zw"
"n0cg98bCGsLin+hyYiJnk2+VJ4F5NYGvFgLcCVSSm1M20hmnorwHFGzH0DjZVG4l--u6s8rClwYOgk3eH93LjD8GxpMmPx26ywMpx-ysgtXBC7hDCIxP-78-Szg+JaFtyFP4d4Y7jEiJeiNjrcCV6V"
"jVL3V9yX-ibXg7UKbFVnCTtHwmMzIGVCPApf-3eJY1m-snGM9L1ECUC-fnIXBxCTd9zZb7HfK0genwXFh+LGP9BptpBMrCERloZGm36stvhnuTMFf4mF0-RixCdspm5+mO92BaOFLxvQbiuOwxXXeN"
"qJiAbfbnkWY5gzpkJn3--5OhkiXsp5pR34+U3XadVdCjPF-8RUQWRqOmff8TnUmy-5W-RNcm2-0J3cSAoYj9T7CqxM+m2mZ9UjTug7yEYWnXteK2EKvEYfOSvGeSn47fdAKKHlTA3tHvrtiLORqPqO"
"VEwkVhreL-9LDazpDeCff6319Jki4KNcCAvjOhCV6uqDPfCwWDs4oxL9D8HB2grlEEXATDYkJs5gEts-O4DN0Iqq4n-L+nS--fuLPkwC9n4vve7yHpVIsTrP+R+ypfTTum5umH+YxVQqN8LORXBF0g"
"juJG61G0uDZUpThllvvvTcA8-U3yDQ9rbQ2LGykRDT8bN0lyecEKKFDH01l48AqC8ZudxMZb094cyz7tIfqZqrLcMCw-hNczYZAkiW0qmVkbnMAYce9SNPNcGilsjScfHwmdrTu0--7G+n8tXPv6Go"
"MeHp6EZxakSU9C1XRxGW4InPccdrwBqQu7iR-+LDaSZDQhtZeOi38vwMP4gYXloTsTHAYqrzQ7-7m3mqKjFDkgQer0OG6GlTvcLBBMrC9qNbVSm3sUYWaRQt7sDWSkv-4Nm0RPoyBBVNPASXTU+PgK"
"ZI2SQRBrOtx609dyzuclcAxnKqdj5FwUymRx8woil3UpqX8ERS4vWRuGKcBo2FBINWz9R-ta23joK--+Z5h8IX+I2r2TRCRBBqBpnxU0ZDGwCOTzgcowI9VehDls2bVss2rGplo5-1f--Ykr6Y9CcY"
"4zy4yo02eKr4ThnIl1iN-ELPzOblnna6mWU1Nuwf3QZBYK0N75y5T5zKZSQAKZiXVNJuikhtzwWKbqS88DZbrkxiA8eUDEFRAyJMthT2d+rOEjBriEVFJqv6uKN3hbJChbu+ezdJW1pYeJNHPh4NsZ"
"KvPw1vL4kExrSSShJf-3qA4hVFkVvelRz1f-6XglOzuNgllG0U+FllTZI6i2MnDUeNO5DwljIQNsJ76zJzBiSKpG0rMZtHk0xNg31xSUac6feZ8M6TIPWT8J7H6H-XjOLuo9Splv-+tPZvOmaqDLum"
"6ChKknO0JisuZ1FqJaBY64VPy-MGexc4eGhxIFEUgmHO0RHRcYilO4gIIATK4BNxUrLSjqWDG66Nx9E6vcgZd3VkWGBf-+xwspph10u7GKdpv-+xYSlRCk90pLOqS2K4APIx4SBA3IqAURwlbiL3sr"
"0a2J48xsoawtw3-+5npg-DKLKwNtRzGuo51kaKTQP--oRZOdfbllfjAj8NhJ1MVAjnAn8OVpPAkcagXHQnIY45veG5CLktnSEEwSUZsyFiWuBGT8mXVWPRho2chMtSxLcLZZN5RYPRP38mzY7b--h9"
"8NzHwahn-ek4j--scfGgaAFY+63LOPiuxIkLyAOXYl1PJV--+HqEQJvQS2cC--18MfvpUhFD4jFfG1ALDMc+2TCNqCskklIMchcuhnjRHnBeU2hC9+5vEjE7AOUFTjZmUo0LoWRoggON3iRlJXOHwC"
"2IpgKdxNsuNodVfKb6c2RJmQ7AtsMwdgjDko0INpijWy+RNhc+lceKgfa6SKXcfCf7WjyF2s2S1cJ9UopYIgpipPARhn--sVb1a1WemlZXl8uCmDKpcY-bub6cZzJ8xn4ucg7n6sGp8eq6R78fbDnB"
"2vPCciJKYlRAD40SaqK+egdYN95Rk4WgoNILRdnCZwxcwaaQ--7HjnlAnno3cGP7G8l58FNn+Fr-W5nk467tFGC--5u0g-b1jqZjyAHqrMWlJy0dB6tHXfvb7j8My0kFmIXcFvXj92AJR+wrh2qePH"
"4arSoMsuCbAdKYhGDFuLjX+BpiYaKEim6VGW+iNkBVmBqcjSWMsExXEx4qqulT+c-ha+YdZnVqjDDKkSBkaugaBYESDBwFmUEPjoaIIlOxQXZhlV-UV0y4Iqh0cOg0tJP5bLrhDHMxnKlH60exA7tY"
"g3WqaWU58bEfR1tiGbvKTyWfdRMGSEiSD53cDn9pL1Auxv8lJVp3tBEMmFD8tywkfDhdLxbjg7Temu2q3-BFr4urkZkzkYvEWqDXrQw5COKBEXQghaCRQg1CS65f28sieKTBeh6IoQQ0kqWGviNo-M"
"9Lx8GULx-FR9TBxqGvkIZmci-a48LmQUchlK+NnSF5CpQWWFDUESot2U+SGEZVluADVd3ROYrA4mFOJAuePjcuI3TOgKAT+mCfeSgU8-ZIzen8kj66vnqMTA+aPnHg4kDqknna7XCQiFyR54TLwOvF"
"CFDEoTcWVCQHswHwsmTBpgYAg6jC69BpXLUEuGD5IWwiNIypB0rOTCWQfRphJCqm2JyA1h5Bm6H2rCRT8dQrsmFBdOoGojH4ORwDk5GgJEocoNEA3REaImJybfIYo8scL-kpraDRgGIwcBHIQ0KQ1T"
"4O5B44NUIgkJJxRCF6gK5lwFaKRA6LDJqj5JcE-AUcqFPoMIBpIsNCDJj8OLg3+4h68fM8eh9QB4U6vRK5fpLIx7WhD7DGyH+44IDT3z1PWEwDQCFK423Y-Lk1+Re7llixKGqAkSCDGnlapBmaTNOF"
"lOEjuARiNQwXCv8u6-AbvyMK2uH6WMyNXDu8DkjHEVxOynhUTM4Alo0BUuRdrI6gWMCOI2Ss5khddEOK7-7uHLTUsNqj+kczQnfzbK0LMkHswV46lqSYizyxNKRQKUleeNZ-+f2pdxjWXVjp+EKJUC"
"ozU2A1Zo+5ArzoljmLRHXRURZ1oWmWCCjaCo6ymfyC6sYLJPd3S1lc8JKUkRozIrWiSMXaQnYYeJoIyKfKj1z--2PNlLFQX5iYy2knNtDN6acRJFXA-lOUYTP6mSlonIf4G3WYyoaZ27T0DCmeDHxg"
"kpc7h6CYEd5zKloa2DaTjTWsD0zCn-Cb8EE6PTQDGIH1Iu4voD1C+U5Q0CQyIr1UMyuyExFvbKPuzBtVJEE8oPorxfneZymY5bbED6A0AnJGEkFuQ4QMDdH2WR-AQP--Ypnz86kG0WAmhr-ovP+yXk"
"5uwUFtA2xN2g51FWXASdAsAKY5B4CZ5OpiKfiClu7M+XQajbKf+lOHKDwkaSobn4FNFkOMlA7iGQhScK74yOzapcCUDzP4SNn93MAHmp8u-phqxGh7inZxNp+N2mblz7B+liAAq+sEk3CPcRHYqKB1"
"HxkPKHz3-kxIGAGz+p0knAtO2xQe1m2yqhG1ddqVaJpNK8OOCfcc2DOD9spUMFkBdwNLEbJG6yDUJJv+AIWY5gDEsnw1dtseFhd2KMsRB7XTsIkjpSHXzD2rqVknRA+KjloIRNf8fez2In0ItCYyZi"
"SkJLKCajpq47ELoonHTX5Mu6y5WJKLZh2C4nicC4ZjXRm-CaiiYM1n-gVC6KAgm0MnvrC9KuY1zT6GCK92ZIoBQ3AKz27WZXTiRcGdMOEkSAOf5bjfMjhCNzwgMnnZAO3TTCo2ePv45GKxtkIoAOdM"
"osjt8JG66U467BqojqEZwY1x0SVyMAZxzOugT1Y415IyeAF7h1CGNzmScd0c54sqgzAEY250bQETokstsTRX-4Lw2lP4cz12tZsjJYZoYcXfAEYBeQngod-bSjIUrkNoOO6D7bbHqQ6ps2upiJKUD7"
"+OTzcgVtZyeeiZVX--zhpxycx--2Obg657wiJa+rWDacqkcPocoHp0A1hP3kBk4GMpRKxaKoqk+dMzB2D06DmqU5soaOuSP9L7nYNoRAEICvHh82RgzJZqhwgv8DU3PE--6GN1AbDw4J9sl6HNWHx6"
"THzIhgiywNgFx9-scY64txlIX-yzGtKO425eN5bzfwdBQbuxrS2AzcQdsqfYTony6x9CKHWJOY5xSkDtczrK5mmdJ5IsLlh+9gtsux9YmwQSHe2y5j+hIWLPt6S5V+BoHgiPvFd10gZ0E0laGMSi5P"
"V3JrIPWo5GILkM1tr9ozxDhb-jNBupZqDPkOYoo5NtPe+jkBUdfwsBB40GO8CUpu2isBgEWoy8z7DHfUpsnsf+I5OA5l-OXBVjrquhHxl0UqEKd12imtwoZuQnUgCh2a4GPaYy9gLSAMA5L-d2WqVf"
"-mTDSKQDOm7covkz33KraBfyYevVV3kN1DqjU3rXnFJviRJtdAI2EsFi+Z4GdNx8XMWetwGIzspC1hRaGRF+t-4H0tNCPqoUOqokFkJ3IS3LNxZyIyQpAT5sFPBrONgdthd1KeKZLgzqsjlTlD5B+L"
"rQOz6WLwwKrQzHEwE8801FpQhOgljQdQL0T78nMAdJOi9qpWS2c+7D0ycawRGAkVyxwphGIw8iK3Ws1HcK4gIAWGY4RT4AP7FlS3cLTRed8WWhQJkDIZGokiEhQJgri2b3aaDXfl6rABRIGuAhxDIS"
"6lCYRIgJkCQw9y7Z+1kMX4hGtgqLE6PXQUNTjv+xRUFRmt0HpluUmc6C-qZdlPgBWS--qw8bwv--X2dU3Rn3YyU4p8QLigQkPC1w5RLx0Gbgpu2c79VyS9N1IolAV7wrn8RGnSTLyPCpX8ICQD1QNx"
"kbQJCAz7p1h6qVaZ9Lxwz-+XxjTSY5UlTCWXubH58QAorP6StqmVlyqgjOedVY2lFz0GxgJ6KhjciN0SYGo0eQjw8MJukEyghMBgEEcdQQEfYtB1AwKD8-g9sdeJAuC4AJBqcNAcI5aRrxLFwOcuVJ"
"6q2McyeRTPKZTGU3IxT4kVJdegesP-5fQ5DKf-9eEqswhJ1GAR4Y4JgYabk6MSgNPaERFDcN+RMz2wrW19BSzVl+xnscT--7HYVlEX01GJCOvnyixN4Gj--2II2WPJpRrAdH+ZJ6KGeHJmJfGiEcvH"
"lqGtpBZeeqjPH4bnuckujuD0RwUET6Fb8CYZsGWDDVrWcjLfYOoSP0dU2hBZeIdoq+WkQsrqv-5nwRfPf-kbpD+2LdUGV5wFKamvEdGB9SPg7MOK-AtJsd5CSQIDoOP17xWIwWeGasjXKwjDv5q6SS"
"jSM+1bhnZp8M2ALjOmYsxV3EkkFaj5gxHE09fsGX6cVGQqb-v2cvPaXAxYmDdKBT4jxzWO22jzZWeIrjLSxV-t9BgFMMWSCUBs8wzGWnCESmT-8eEJJsdZp3Y4iSboZLFZEpspiAz5jBxFoOkN0eli"
"-Sujr7Y1EICdArz-+-O1f0LrBiINSy+VXy0JLLDlpaOFTnx545TnEyNxGYwBtQfRLgKuhZDTwWLh4rWh8hdefj1Y4VNJgFIoqvlbII6zhg42dzyXfYsB7yo--62ePEMTQH1hfyZ7EmARGOn6Yvnh9t"
"geiEXn+JiA9qZIVoH8LQXCFyPJyQwaKN0XKrmUSi93i8TI6biAY2iQAUbwRq9Eyxv05CC2mk2QX--r1zOQChpz9IQCCjVA2y81NT88Ph1G9PKAnBbSAHU8ZsqPlFSaAyJi+7yiLNctugZuIlqg1hPG"
"e3Yz2QAFnk4VnfkAX64sonIAxskoyystKYRkMkoiScbGjC6bVU+RXgaYAaRQliFg1RlfyzPKDoCW4-WyMc7qJ+PAYAj42urSyze5nF-+TlJk50lEo5WPTwkL7Xmi0t-8DGqrQu-GT3aYL0U3OYjmuf"
"zUVGfLNI48vK6jUUZJV4IpoqoJnJIHNHawAFLTXha4Jz1Es6uO81iuMz0swIS6ScGdo6fNxYnB8J-LbwIBEee5EjNAK4hXTcETdIq6CJhgQQB6gc14Z1iPBNPmPggOI9cWLOehWbjiwwv-y1N2J6yY"
"7sJIF4zzmLl5DEDZhTYm+Sy4EciXZkFTZKq8A7z3SUdi4QRUAZP-+XtlWvnYrPEsc-ncQ4xZQAgiqpiBwEQHQhKFzhDT725W4N4RhxsR08fM6d5KB7P--ssDtDsl0SEokOH1HpZDtFnPjumhTpZ5Hx"
"gDi-c1ROiv8z8MiFzeXDqlMrm1XSuDU5mIiCjQOG3GZsEr7J8xIz91YYjQEiHQ0TxNyOeq-oJSioJ26UIkmWzqKjhAnwGky66MdJ5aX8DK+GioFNv8fTWf-+3CAcIKBwYk3IOlij0laohM2WOcXwoq"
"SYpDE3v5b-G85mujhGHN-mSNh03KXDn--Q+QEXkDBiuSuvuNSqpqOfjhliVi6Vfk56qjbBi2kYXlsIG8VCMcnOrpaGktwFkOkBm3xqOjclkOJhrT-tCUKYmoqP5Kr0VTGPAgOgwIYwyIhT+-RaC+Ct"
"EyYCMrOZRZ+-C8yi7AZgyM7YgrjlC7plNQSXjwvAi2QLN3fWYRlfZInKYmPO4Mvteakql5y9MBqC93jDb-s+IwloYFjFFphnLPHS3RSeS1Bi6xzYdf-+3IntHDQ-SJZigqq5eReP8M6QQH+8oUjMSI"
"PwOWh8+Ydlz0Sb3M9R0gWiXCICUL8g2YFj3SX8S4iMEPkrUTQChTSLxYGA-Sj7hQxyFTT+GdfBJ2uioiFF7nw7bdFWW-ISFeBWH8GMNPz1NkIxbhENsJtZjnIWQSQK5OKfIKpIHDapjfip5RII1tiT"
"FgiL0phDX--ZS56U8l8k04cEHlYxskHm2379NQNh5cBEO8ou2arfhhhxp5J935vL6xJzj6Il05N1+LwkIkF+uOMsfQGC6NsO6s0jNRyPg-KWU8eo8QjECauaPBBrHaWm3gXRYtY0D2+JbqzMrWH--H"
"5AUamWFeQqQTvGOa54jymJxYhVjvDFHkpvtNAmYeuBQG1WACB91qQ52oWqUJFwKgqaNxlyYXDOUxoNZgT+A87qBWCZiNENFnFPxwUzYMKqmRPTWHhkZWi2QM43yJqmvgPGpo7MvaJmQcLZ2gmsFaGZ"
"wLRUCsMsm-DTU68j4An7SSJEDmo--57DqqIDWxWCLpJbAwc2NMq5lM6Qx6oAIfLN-IMz1IZb+XhMckdknj4jwXGF2lL5FcNB+udfxIXN+J6vm-MAy2epVWSSHKFgILMZOOiYc8HysgJ2KbUYPj47mp"
"pcrGDYLryygeX05qNqJPrRcPvNE+DRDKw2-jkxrHYcFYycJsD2RGUHXYFsQkEDQlz4GScQAVFSiMfQw5vlTErhDEB2pzC8GkmEK8xqk-Ql6EthDXy--TbfMYseUk6LuSXLAcMjOJqdpQCElHLjWMvw"
"RbcGN1iP+YmD57aU8wairNw0QA-Mtxi1zCRVaOuvWBpnTFKLludl9wwnCN2UsYj7UHURn--YgahbSlKyozSqKI-1cVHoa1ghgJEeZwD2gBkJjaS+Vx1AYq1n5NFoFdl0TiKlKhhm8JlIGUp7jpIj7u"
"LwZx8xDETJaHN9QQaZBQ0UjJiLaBT86Wel3gzmCXCuOAST-P+lM5bnhDZfKdnI3U58PxoWSlP8fZTdgkC6GEgwl7SpPQbGMtojoQkRgP-+vy0EugIwE8AYaAFUBTLQ1Pkpc5ZQ1AaHQwegjNPx0hQu"
"-njUAeB-QCMs0VKDdwziYiJWbj7WeFzkqkaMYJsM+2yFXvHJKRX3iYFl6eBeXPgmgwloPJoYCySeIb43ujyUr2rwkWux6pClu002xBZEAlmF7iDpeCwDL3yjWFdgSkFiCpUEoZWKkBnlsEhRABwkqY"
"dfOsHDhYMGkh0IHSRrj9NRlLlFme+Nxt4DP6HFFCKnnBbCbdTGVya-mIsljQvFsANR4u7msN00GoY4ToMqxVDJ8gXRtuZKdtpCbkdbjl8vZUDoJtTI+b-qNZWsPaoJIhcoCpGpaoGsjQ0alQaMst2A"
"VYkiT+sc1vmbkcbtn9xig1bIkbGDECk4Wh0Eml8khYAHsXc4VKXYsc-kYcEK9kPoyTAI8bw6LvImIMBsVBUaazT6cREk8GpjrE4O5YwF8qWBBSNEiHMsjfUqcJBD8IYnM8BNXrSGk-WwGOeRcK-jJF"
"7px4ccalp4rtMJKfFXt0IXd-ArSEec--7G64BBDShiJcp9ZZeuov+Ldf-9jSGVxkM+-eyZADLD8RHGYrBS7KMmMtl6DQ3DhoLwkFFSHJWMqqjJaI2vZDHn9mZgy6-vrMDJgf0reOgYSaUJRs1tcH5C"
"al6kxGzOmCgsb4HXeAFyXc9KKaf-xh5mrTZOo-iJ7xP7VIwzTo5Fzg91sSJpwFTP-jO-eSc15kZZQ3-51oeRc-gD6AL6aKeMhWGzmLzkKovpDirUBwzu8wNFKNI0DARss1Bf6ojwkEaYCZ6veJEWC6"
"y6I83mMWOEatddZHJKuW6RjyP828ulncKIVfisYlqunkOiX--G3oye4OHTDdSv+Rn+FzTGKndtvk2IR4CWW+cnGK56MvJcPjhHAc4LtJGaeeRwjTjeXk6qnfRnkoxXBTUNF3At8BjKA-m0F5LhzWEV"
"ZDVcQOoIJVHf43AfZr57IKPTWcqyipADw3CMxmCsIrTYjHZhuRqAsBrMVIXPCAWtMQYCj8z0Gi+Vhq8dC4LvvkXOdHWP40JtpwxFojdtXVdNzvBVsfBZicLwUNUw3lhm1mEPkpgRnLjPeRKzR9RFCE"
"HvPjbtSYuEkuJBIV2-iLYlRSdpt9dQZihXqsaIUePeB5j10yudT0pEXNSGpl4qasiZL60GB+hWtHLTQbBXHtMgRfwop1esFXfFWWVTRlKKmjelBsrYdMdxKPtoULZYvkoqBoOqWPF57CYBl90i12mD"
"g02e4ZhwD3F9pBXpl+ylIKuisp5mD80OpnDbs4jhIwzjQyWCaSRI+YXR9VnqSLydXL8HSeCYzLu9gyFtRCjCyUe+BdrcKzmE2mw+CYaEUulc-Aik7hDrU1Y2nJuihQc7regORGX6T9Fmt4GWWF7KKk"
"9xz3cWcwYkL4NCJhp7LEsyOg3mIfRFZnkyuOCvv-+v5EVgKCAk8wwCQuQ68lcSjYFA1d-OEj4GYvE8wiitsWQAgnhJuOeHNxYdnAIrx3UTxv7kenwl3CRjRZdYAykx0XJCQk8cMlggzss4qyICc9iM"
"hnPAgxJSAvvHhjHQbLDbbrYeAmuUeQ8ds2VJ3EZECbTkqIdgKYElNaqBfrl+nS6SSyDNdYvmYKyqhjLRSidBFiVhszJNvjxYJwq+U3k-xhnch9Iq5qWuxtj0NCn80dFoVFx9BFIdUzXJBL3cEhOC0J"
"+MV9qZJ1ez1MPwmd75nBXuxs6SRYWIuUrrcovgvQPbyh4S3jrWknKCoGHJz8TGcsflZQ39wAE3n+h3GNAIFIsVsrxHvxml62GeRFJFn85-GlFgASnnCtwACKf-+xRdAlMaewxq7nNqsbRyM8g4QFwk"
"SgFaQbAJ9EQ4cExSaBh8FnNN9dXJpk2o2rCQ6Dtx13mY6kk6DDVIGEK3mS9dSUXVHcxIdzoM88FwDWfmYKG2VMamwPOGciU4LCUkV-Gi9CwzM-gSg11M5CoN--415IW5rDScJLHBdSPvxmIH0v9y0i"
"Azr0likgzo-8XF8okxcHTshOVlH60I07XDZ8k9sMhKAdOu0c+IgnBB3fqzijd4WavUfRwAZoP4mapXXn7x1fU+BmG1pVRgXTaS+wY6KSdoHdPsXYDmXvVwv2jMZMYbKBkkcDUtLSmRQVs-mnADjYir"
"XjdcbVAeZyE0x0HUpSwNpyxXqnVUNg-DVaRBehRHI52+vha7QSZnEZiigzWiYdY59FmnHVYA3IcQbQkg4Kojvm-Fg4bD2cRavR4jJvStSm1-eDa7BU+o6B7WcPUyv6OeMUdMOKl9IjEKJZIHymLCwj"
"Kew9mMUjEpphIYOUYSAMVt8lFRUhWxRJxsn1c8CVizfI+tkvxM2wtXneRHanehtBec+WNqWMUE9UhYR2SzYiGIlWoeEWxq6buKcUL5-tN955vg2oyiEDGT83-i83643M9qKccYNis5TUzSjLVgN5FG"
"EnLmKIr784u1sfDW3N1CJjCIwwW8p6zPSWFbCVcRlsjBioyLTDZnASU2HAxDigKfeDbhZgTyLiErqJ3FNRe4hZrRCUcpqRWmPUkE8iWfYv8j8ZqCnACYWAXCcFgUjDcvQH2MAoV4u0Hy+EzvCj4rGQ"
"xvgIzjuqsUwcG8NrdDgcA5nqz-kngzLNdyn1gL7eyfhpm2cOW56YiiihULIcg+RNhkOxiAGEJRtDgNsf0L6YLcnAZanyUG0HfkYTki-9KYh4s7usREqlCjHUOYnq6auo5Pq2sJTGs+VSyenLaKP428"
"6ZRPYHpD91zQFb--uyMLfXF9E6FiLg988c2DCajzclBAWCZgLfXeswqo-57xPd0CTRXBL34X+W--Aq14XFVjLbGnB2i3n-EsDR6Mqw-joilbhgGNYEdodrA89CHc4jfD+7ttp3pU6cMkcR6WEbQuUb"
"xvEMeg2RrHS2apAEcCAAD+YUeR9M40LhHztPJIxXZtHc8k1U1I8RBTnnoPQ4DLlBh1NByEXjpxDQGprOJi+mKfVPs8qmI4RLjRwITEjhUYfsGyCs4L2uE2Uo2h5oGqvonOUlLNQl8ilwH8byL6OolU"
"d71bDGCrnVGRr2RORGGNJsIFTmEJ2oODVyCVuagLJBPAx3QWktNedHapOFG4OSt60-Xcrw8My5C0SOZY6tgdVPJAgRJ89n6QJTU4z-mvObvKSzpLMAnwGECriQMDrFOYnQLfNSPigndXMIfmYiAlbE"
"kSiMPA+HAyTKCvzuEmaxJBrs5SOUmyDhTU0mpL3omEBvmdZjQqMdccjkPtpLTRV1huMtpO3WZCyuFTvRK6+aXU6546nHvOUHZXn7PKwCuieqSkKItc5hDncaaWesyG4LStBOOIGWE38EyAmI+LRcYM"
"DsF0dwmcjGE0ih4c-oqEDa6LWQ2vXXSo8-rcNBV3XWHLpBQ01ydtA4RR+tN9ZOGt5zkhFNYrckiYwTU7dx5FDFEfmbLosRKf0-FHKtkeftLZv54ToEKeDrdQElqmoqKj4v42ahJbxctl8SUrvtp3ID"
"sNgYo3gtPUVH-xs78cipEzWUTR9gq45Nov6hkk-ws3jhgWGcK9XU7HmRSrdHhuOnCcHLVMFDfxvT7rr4KTNWsWZmeSirL7ScC8E4oDkiBTkzjGzBZzCiLmbsXvUKycMZOKw69ksmaeyhsVADIvkRw2"
"0YkSl7ms+aB1flg6YFoOrRAC8gMYxECmSEahDlV3gwMICy-ootQKYPQVbowYQkEAGAgggY-ydNB0sOHO1sYYQ-T8NVuK5082SYDojfpYicxdEP+4JQGaSaXAY5GT0mEpS4VqKE4hEmkZgkHlJ9MbdY"
"Q5BphWp4njw8GSBrHSRLy0h29+udEeC1zbEsszR7Ukeycn4WckUCm1mYoAZCsiukkeyEDvlcPGay4UWk5pckMv-HZwSTxSkImyF5o1bAI-y0RcmGFWW0MBK0HA24M-9xiAiYOkIOBDKDEmFAgO0DDy"
"0PuyClUxYYyvX4dFacZOjI5OKyZYxjci3+1ogFhkIPzzGCL8hu4Q0VUGGRHAyaSD-aUFuPibHDhKlSsIxo9x4xDSyFhkEiRIiINMwADZ0yfCNiBbcC3UGQA5RShseP8IOpUMCB4jG38bPSasj5mimy"
"QkHUm0YBLCw0zihIo98xjxP2dqgwKwtCKCAZZTAtqen5FOtJRwuOhuBIWWygyA2aPt8ROzIJ9XGoHoUimBpQxAfPLXZ8eUSq13Agg1-GwQqOul0CE0RAqD+hYMMCM4VFTXfGaszdhDmPYEDo8wSIwc"
"CCdAQQkKiHNoT-cfi5rVBDcwYZClToyAIFNFTGiEnQAZUnbRJaFXKBJwGUZw1tRJcDEsokAYKgVFsrh5QmaJTR4rQmAq-JpMdFfMK1857BvZ-h4Uz0HanO11NB2S-IHfEiCb+zhq7EJfGf-h9JyHU0"
"l53lcDRmmI6wnor+WZZjyEXc4iacEMsrEoKoHA2JyMFAIlFjv4P5CcwAUpk0haQh+JKDP+XFHNV4GGRQ2QGysh-oawMhPcBzNXK2G+YaTcBWeIVaKbyS8TcN5iAd6YKyppXempWSFUhu99pmOiTSK1"
"Nk9VPiS5X+-Y+6wBuyIqgeE6wXiEWkrcecLeA56SyWlsBcZ3doMmln-d7DG+AjkLxA4--H317Ca6aSOukqK7FeJ8jp9vLVAMykmnt6CQQEkL2U3A19sSHfeTbyC+Fjus-wYjifKYEtZSwTJKb1j0q5"
"nkf-UrdYU8liXcJuG3jAmRwm8xH8b0MdOfX488N0Kjw+G8fzRyi0PXF7rLbqoth3ZZkCqqJaU9pXemo89wlZpAOOM7cgCGHFinGYHhsR4971Eg7-N6aUYvr7yOSz7RTjTRiQOaB-UBpD5vRcJ84A3f"
"rQGXgOMY3Mfd3J7VWECq5+Qzwc-MXrbdA6i96BkE6DiY-TiyAxZAbn0XPdxJIssZ1H00zObGQ6fnqjIP715BOdRMXN0Y5zrd9priOygo5JjcxQ79ZI+QVf-83npvAUR+qwqEEzAUm4--7Hu8qXK-8j"
"02htp68WPD2rsJyxlmOMcd3DQAuXXX2jHeCk2wooGiOmzK0gGDEuJRYiblKdYdZcVjMNmnHGEu4ltcJPOBLHRKlVKLjCvZ8AQwJgiUTTGkTQfYX3Sct4nrMsEquUSvB05LctSTcTgMwzp1tkqHWxgx"
"6Rc13-VkIoOg0Oaw37-3lI+gADbaVBuYw7V1grhDPyLam8v897cThOFW10OCP02NQ4eDB-jUz2dPJl2lxCjjsQ8J2i+l5EpFv6eoQawPJ-fcuf6rECpDOQH9bbjFlNGf4mysMBFLBKQ9sKK91QXNfs"
"Q0ldUmyNbX2c5QZjnzWeDkf+DuoPgKgFCDDX-XlKaF5TLR0YPy3IH8Vj0lwQyGOt+Sknav--P3rP2qKEA459Pk2nDAZyUJZPpv-+Z03iSZEj111UKO1652tjHBf7k5hMejkM1gLCMOEnDIAYsY2QqR"
"TZc6C5qiKStRcmTnGKQfENQGIhfLTnC5XH5XHiVbUjLeFxW-rpY6Hy8EvA5NIqPEDgzQGvw8aPR2CiIS6GQO7RxgFD0oFDoBQQc+gk8Gw69oDQOZMGCKAZYDHvssOUAW7ji2ewfB5oKkJ6Pfu-tBWG"
"TymePD7U1pxeIEkpj4YHI4hM-nOIxXEIkgDQMYFUkoqgwCy2lyw8Y4-XwvfnuEYK8J0I+T1AqIvC7oVHD-PHiuQlmFPHHcJjDMyIiEIGZaCoB6VpdF8da4g8YquP+UMB2COgvJcAQgYzNHCzspMjiw"
"oUyLRwmCDrhCVYS5Yc+E4tIJDQ7fjoMbRDAXDGm12YfKWRuaBDBNsdbkR+kw66HwteQyrDwtrmAwJpuI+dVGrjFDPs-oTyeYgU8sXJJl1DSTSlxY8O2zdH2CPTONsLoxRRiOyB7OCh9XS8Oqr7DFG6"
"BYPKFRWsDehXsIfJ+BmTMwLgUflBQtOGNcvMMFuCxeFzNlSQnJElH1jTgwZnEBVY0pF1WqBmvUeA0H7CeXVoXU2xNRbHt0xWVWa+qlw-uJMdT4aOm50yeIySaeW-gq0FGsmkCiDN0UPzcQHn0hRpd4"
"THFWRf3E2GIQk-2NuwiBKgwbCY0VIIeUQaXbJKC6kLZ9Sb+HOiFDsHhdMSoqJfz8eziIQPghLIHByPBiGByYet3gcSEJMxBAEusWzM9iouzA05yh25H8jukwDLJw4lwKNCTjKNRiS4igXo6EaEDK5M"
"KiHsmqxsgmSAKYRAAmfLOiJfqCR7yEnRujKR8rOzE9LCyIJLVgejxAhGqcQUxCAyA+b4iWgASCMwCNEDGtzoniGDKZ0HMCM27+41hWyWPRL6iWd5cRhrWMyNHVMXQ8tUa8JOA9T6PTgUqpl8BGa-Kc"
"YwxMnsNp8qmcY85OptnfCcCVnzj6QYX5lNIJrZfrLhDGI3dthhVcn1y+U3IyOrDYiA+9DywyoE-lhBR5ecB+gFQQ+uCEiGWktcYAJZsIx4uyB6ijTodmWSW4RtS1QGhDRjBBXVCnOZmJChlFShSHDV"
"gHU7k5o1cUybkeEyVTNiKsrlSZkbMUaCvIGWLkk+GOGWYUI5ctChDosO2i+FmngbsyHMGBPT3sBsCU7WxEU8s9bQN8MRVETA08CI0wJDptbB8UXoJBmcAM5QGxxAmo5HF42jpCV-3F2W27CNQJsYaI"
"BTpoc1O3iVQoAygRcPqNoHZYtcNBZtix9HdUC7eG7JJzshIM6brBxMJ4vdiwI8XQoYgQmugkKEY8CEJWHHMoRJt-GT-yo7862CWQT9bmPGR1uZf7gBDQ43SqdZ4Go4jHtoGERqsVCABydSgboBlc5E"
"dLSVna8QaEpdDlDpNjABXhY6C4KyKGzOjrDrdrP4fPhTSu4ODoQPPh5IvFIIQOZDmZ552oDCOkryhmz6gMShgWNRfDz2sGcs-uJLZRcq3kchIi4MQ9xboAH7BtthZqGstw9xEixyVCivCGrwtPeDGB"
"lH9tdLjKiQcDrJ8Ar0MCIIAh10oyiOR86dK9WvQASSQBBBAIFVZuHlhAIjFxAzKDRauDIa9PzywK1Kdo6nA-w1PD5CgJRYjA8gvadQJvjEcLSjs8TZqQV5EALM6T8jAMOYlU5ajgcuByeMaU2MZinz"
"qJEFuLYexOh8xu4pAfk+UNRNRgpuSNeo82FEnK53QFZCfMtE5JAM+KZUQYFQ43OK5CFyECFpZc2lr2E3PcodgLxGcsW0AFS5sVYykrXp-EJpqBPoS2MH1vcvta0tEsmqLBDbdDMsgZIuexmYmHjQQ8"
"aMAsxhGIPWpVXGRTJeB7gDEEYnN0YewXFxQ6rjtfgrjWkICtUQSyTaJLUsm5MPC71cT9+3iNmdsSj7ItmOgicXeKTis+zsEiEpQKAk7GGLMIRnXJ6FKiPAzyXAcEkcIMpifIuLiMCBAY4DrQZsog0H"
"jZYPA1CexW7wEALHo4rMy83WS6DYol6wvSMqdYv0CpACijrP4yOTkeQTuNSKtnR8OCD1wycJSyVmYiwD67mJRxUaY44qkdgiyNJswEV84Jk2flexvUUkwstES8gyCbOtqKlDnoMpNzVXGxY4LTHwl9"
"zIkvaDY7hUUnRU3kiGePw9iwGLfyuotAoQ8vtPsj0zNZc4CuwwVWXjwqko5qKgUIQkXR4DUsULZMmODrRIvLs0mASeK0bcoQcihK61hy6uGuNPFIxqvLfq9IBWoe8WlHDDc8aA1uEZLPAx7kC7ZI7B"
"ZykDWUQ16iU4tFSfJoBl5k8jzp8ShCwPWCiBl8ZnwYyCZyQkocAV6blv08kPj1gaokeBahBhG+UWKfX0yeB4sUOVcFWXSYMZQS8EoHwbkO2wBKADRWY4DQdVGy6IPqsAiwFxyyx23ZdbFQJEr8wnSF"
"G2lPnC+ZO2qSHV6cArgHASVopDBuFfDf7jZoYrPRUqjfAsQtTxehA04TCh5OEvTHZ1iK8HLEZaGzvxMj2Tv80gyJEKGdGtCWTid60GN7oP4nBFxbXEtcdDiOyZSd+ZwIGiwMTPA8jJTYHjWcYCnIww"
"UblCvEwArfwpuK5I8L45KaA6u9Gub4fRBPCvpRmtzA-O3amq0az8B5yhFmTPaM52Nmg+GobQbMkEpmnJGVUeSYY5FOxorc-ukOpEm+AJVCZjODBiITGISYG30s+Ja6h9+BpGbrTV740yZ2MD4A9jiH"
"6XIKI-jixjCQkEn5GuKjw+1RjmH7KIrHjJZ8WCWkBNawE7ZlISCFBlf5VijIAMyu-NGjKAOrM4uvyhoiRej6JTdsygFNvkcRuEanQ20UMS9Rk-hl80ZSYBoZlEKN5pEg2QqpMhf3HMgiIM7EzxbTZ0"
"tZcR-2uKPkApzsQOZI1t19TtYtWDg80eilIbSIOvzlIAiP3hOhZ0HtpscTLRIIKPCcDD1mCmwmv4nzrtO2iAIHDR9jafhBDQFQ+ojrij5ukWCQYlXk9wqQeNRYWGaFAAJzNGbCabHAX0dILhqRzmxj"
"ifOpmwaNAtoCyc6JQga4TAo1jE6zgBlB8gHgjBnntbhnxRqTY3Hs3IAoSJ1w8vHWVaBQ48EZfCPGS6ycJGTqVQgQCAoiZqK+Vjk550cZRqQ5Y8vRM8Tx0VDFY9IYlFsMiDcWTiMEUEyRlH3YszKBBM"
"ImmKw72CSVP06fGxBsnbQ2OEx04F7lyEU0Zqvz2knciSGJUjlyKWWvWKiHjIeSNzEBA5+3okagZzppsyRSDGgULTokVB4S07Dsq+cPKxm-BKuCpGhE9UHQIETmcDB3z5QgJhMbqkiLCYQmgM9EtKRJ"
"ZrECXwMbadsQ3SbQVKPUwZc8TYMP1hK36IQhG4s+2+WVpsjhImRKPKhSAhzWogBCegGSY88ClWx63Z8wyA4IWI8bwyRxx22KKfoX9xekwW-MUOmQvE61cBj9TIRW5t6kJ-n56fgK5Kz6DGyIBu7EVK"
"qY5DKGiLmjfOzByZvyEKQODQoGEzw4AEJd0GAGh8lwRQGRy7FkMKjx4AEFoVpT4eIlyRIECOx8Xropt0bmsMzKUQglwg3bdSPPyf+4n19EsUfleT4M4C2A2SnixvFMHzNRG1aBJSWMLinlhNIp95AJ"
"5fCpW+zBQQ13Vj7dTYBF-wN-nyxRrKm5QlgSM3GyrLZUnAcBD562NbmuErso4gKBcAIEha438TzDU1KHLWkwuEDtbE0GmC8WbnH9USixAIAa6AH4n6cxTDh2bNnaAgcbBiMBxCgRIkpcUVmxMskwRI"
"8AMGlGXNHLLW+rMY0IBCl4ZGv62WQaYQLGT3EC-eEWpFgQXthe2JDunro8r1I8S4AST545XdJG2N9TVHakYJmVSirNBiiiXvpeGXdHeqtKeV0a1k+UAbAQwA3DIcFfW2UnK8UkUaIkzKGfpiwN1amw"
"dT1gOoUc0tXtAVAHP00WlgaNNhDINHggvCJ37b5mPVIehX9yjzIaf3GCXk-Y9GaP2fNZkw8MqJx0rkAnQhmHSNmqR8+zgFnjMe46cb+ZC02jva3fiSuHjsYSTHFCJX5qBPxeUgHjpeceIwZHKIoSTI"
"QMUIsbOzCc1mfpoirLD4Vn7pNgxzAKtg1XlT1SUMf0uBT-sw+yKGLfng6TqjEEXVc2FO5c8TQF2reFiASLElSzFOyQKUc9d00Zr4FNODVbwGdhj0ruhIkEi0X7YrLw4Kiulix0fCvhV02aVoEaYJol"
"6gCVcpK6qNTQBDoU0Y-ro04pyJM3JjF9yKcSzo6J0j93nRed5kPLwClo7MosBjWFBPAwHZoyVTYUYWlWPat5DCF6vMkORE4OknDx97-pU-V3PEp8iRGNfiMSXoKHl9WYuxRcvJ0vGuEIw2FkOWYMOp"
"wxsly81lEuipOdg8mtQ2dwUzpmgWLBp0pLqSUxRd4EcAH9xxnPFAsmzXlaoLU6aHThJGWGME8MmA4m0AFHl54poClBNHRZZ3o4nR7BKC8VUkxDyAV5l9IFM0nSNlEYOypgL4n+umVADdJzTNf6LOUQ"
"9HX7Dowu0K45qM-psQJIfXjSvx5vODT9DBy6H0bKvib4IRq55t+r4gqJ0JcWBCY6U3aXEdIFqlJ1pAauEer5n4zkwYdIxQXy7ho-UYOoWxutU4UOljXl+BVaLOTSRx-3BAkXj0pljQpiXfLAA1D44A"
"6DIDNm04PXJ15PhuY9WpXEWCZ+pYoYPG4zOeTolyRi-E5MdLNIySAq1hK+GcjsUR1atKT+ZwTZl66xDIubI2HwrmZLz+bwXKVo3rgl8fQhnxEf4E5IdLMggzIq532FbgRKEtao+U+p21aw3QkUY5ge"
"i9xC-hZiaEUa6p+KETV5nq+TUntPlBeLsaJQJQPcE4u5MWJOmBN9kWJE-oEKOPMwxadpmbAemSIixckiGN-U54+HZRyN+8bplij0mvX9xZNENoFOEyzkpU-T9cZqEhY2bD+HGOxgejDMRZ5UlUiUhr"
"2bhewJSphGlEKu9F80pUYhKH0sZsT+6O2OZzTBqdRgd0FasEuSs5IPcd1w6Tfmpatn0ohcOPl4HrAQj1b5OQUwRTSqFE2Gy0tzZjJowSyJ61vFlXQoRdHo-62zJ2oXM2xtXj-ilgDMuOg6SR5GHpqw"
"Q52BtZxpqA4BGCIRNpXUt-eFuvHnSWg2hsYdKYMpKKJTwmkHLBCrXTDHvSDy5qWZpRRxnxdhRqPC5mOZdidDl4mcFi1CE6iFZwZQFAAiDKf7jDAIueEI4Ep5AHdvdHSCX+ijGfQrMtGzXN0o9nzaiy"
"hAAwnAQVs0uLzgivumiMhIenoCAE0wC2AqgMKVCqdwxtXjRQaoAufO0mlTpHRYc5vMLMZaZCk40SrvoBokHfyOPPShhD1gSFCOOuHJ3zepKoHSBDx3U52E2wJxxxhjZ+JgLpIqhNs5jsFTm5ctZg3K"
"TkITS0csRFzaAmQTRNi1KhWZLInn+3gY9KqRFdq4MAJFcxdaz4gVJEfg-9vl3SJc1Ub5GLfRaBkkvVoCvNdbdIYdYgLVSi0Z6Uv7TZCo2Vuep1Fqlwgy6R1AXlhinQLQvB5ZK26BNVGYxy7KzVSI8U"
"rhCyCpUR-2+uc7QVKalEUYsMXXhU4R5bi3IMdec3CSjpzBWK83XlLFxlyfAIQOWDMc0CjkJ5tKMMqXHijWoSeEyeed7zVEeoqXJ8NU+vOT8DOjXkVG1HnlGRmyREFaF2aRcAnXnAzgUWT-g4ZWHxA5"
"eRFEePg9nXdFHCq2h1IrciAnCWQSLEbpv9OiUDBWTzxLpYXZZ60VinXa4YE7BJxNIQhHbOiEsKbPh-SmeORIr5bSV0Od1NW1SCYjdsqSgMZGHmrljozE89guOMUgRcoUgGPVxj6-DvZaNBJwAybEyf"
"vskI4ahnzBZftKZTLbAky9GqVmGbbu2QDaql+7rjK5JjUp+ch50bLQYT5Qlg94E8njGtNcd8tBKX-bxfElRGpbXykF42ieynrY63omPI0BQZ8lM5yowBRzqv9xcjYGPDZGfDgHPXfB4JRLRDFpmj04"
"2QRRMng8b7YPjcpoUayuBwyVt7Qh0Wg6tk0CCZxkleu3yX7xPrFSiETVn-EF7UJApYqIw4pIxPGlv6JFb2qU1g5vOVHiDpFYnVYlRBQjfIAcXLIaJmsoPGgbMlqNLS30XfUbANEEEJWm9tCACfSASZ"
"6FF8Eo3juTfz1wUUtdnVlN1KHYXJAeHAOIgKnlJ7cWDLQWGUnZ-v86doFiXm7Y31NAry2J-1eACzB62kr43kydnTDMtsIoXqc-Ze6rqsKfT2SARI0YJRYhv+4uzdm0eEiBRo95jkqAWPBI71HRp8q4"
"NnEXDkJ+MEgnwoomv2Vm+L-ZSnfdSG5wlLh4bKzDMFQjReIefQaOdNMXFecKEI1eDQhinTpX27c2HHLZyLGs1o3DNdfRiWT+CchBpbYV7uUjQFofxSg5Ol9QgkcYpJ4DNmgW8wjedRHhob5WupCB4d"
"dneMxWIMTpCIdOwyJpiIgXQtHa4DtlcS8mN7VOKs6QanTyCCHMWrHK6DoXEsxkInO254CK1bar9t4zCMGRqtShthnouP-f6P4VR13ycW+lxPJVzvFHjqgJrUWgwI4qsVecv7n-F8GULrhWlWhk-JUW"
"AZjaIxGuW3Hy3gywRKdq+Q4x9PSGyV4Zg0vFARU0DnepT0qlJPr9OikcNuyGfosDp2VXZculDk7ChUgwSsGNWnePtbLII5GCjejIDJBPVjrXyirXK4UAdgUURoBvgR4iomsAAQQrOwhM9a6qcPa5hv"
"1E9Hv6-IqbDHaFrLVKTRTJigBM-gg-SB9GINYCwBMWRYz5a1PmJo6AKlvHgUeboQEHmBNMyxSw1S98FDErAq9C9ggEhRDpPF1V6V6mDlZxHFjvA6qoQ0wiK6fWiANrwxMyQ60zqoAeVfIAZWWwU78P"
"QUxiYjBV+r+5jR5VL9MKgXvkPZha38cE6TQhgPm0krQwSR6Ai06C9MBEARKLG8W6gW5EW04ual54UyMdskOr-b0IIgWXEM90luOD9bZArFsYoUSbFsCUKIiVnL3QI3s2Kr1YRWWq2IVg40A2IBpN8x"
"Mwkq0AIUDxSZiPlPzqt7o6O85Q6HMofl8Vh0lu8i+CAzkSN5PqY9gToKSyCo1UhIlHQoYW9JjnRCw+YKpOnNFI2RDycfG2QgeordBiawdW0USUBw+eH+Txh5jYwMExrBI6ucboE6RLvCx0I1JS4sNH"
"6wWGjVEMjK8Wlh2mD5LbjLGGH+4rFeW2bBA4nwSHMqGdXPmwMCi0+DjBqZvschHwY8Pny5xwwpZcKGSNEUtfmE6cLQTTUhRkdcHNQlb9YFuE6nxXM0JTjCjm8MEVK43Fku+RTFUC21SkqLhXg7wlwj"
"xNSsTemuDYToUmgi11uQtWiS0SZP5XLHmrh0GMI5UVQhZYVUIdXz1ja7muPjVDUD+4BiGgN9+oIwdNKnph1AgAVr1ETcjGD45WkyETFoQKka4q4iGhWooIzoirkHUWKVDCsOGGLfwdCG8GmsXKarUl"
"r6sSPl7zNBti-uL3EILCC+DfST3fSq1VEKJEqLCR6LSWbnou68ARwzx1DE+tGWk0VTAqrGnlTJxAZMiJClhGfV5ynw0kMHVZI+cjWkYZio4PidqfQ8FpMvVhydnxN8rhyAaTCIMktq2OJ2gPbsApX9"
"xjk7gM-6eZgToNjc7Kuv0rZdOzKqlnUTOWGC1BdyFqoSao8MvCKAW5PlNek-3WLumr0OpSZ3o7UVzrneUn-r6jAn3g-2v2nHV9GOnrTpc5p8sC4eGrkIvzhtz2XW9YDioSb5hREjCgEwVGyEGObFk8"
"1wWMi+05CRIjSd6R-bxVIIiRYovocAR1wXZAGJyn67gt8G2C0tc2a1RIo7ODUs-uoIros5KJNZBPlGNLLA0EZWlJKc83lExZfwpDwcFCcxw6IqBmgv--YzB3KuAlHCLhN9l5-Kd7tZvce30pSKR+PT"
"joSexyCBxnjIVCHDwQbaS-g29NOlJoE24SNE+rBysA-ANsMAJZTBTYp79Kf8g4isc0l2spFz5nDwrsN5IOo4tfCZN9D-b4frYqDA37Xt71kpyEW7hj4kRJQavYyboEi7GM54FhJVhbEC4aJgWHnw4H"
"ZXXZrfCa6KQrf+vTAseyJcpghzpPh8BwnZVuOURk-Xf-Z2ROmSiMCWAsVoklAZu+-+EHK888yKhiLlo1FZ125FeDPAAtKJQaTAE5gbzmJMwA5ksYudhMAMHNG-i4QHKTWFuGOvzUP0nVdXsFuWH1TP"
"iQ9kONnCqpZ5Xm4CTwvx4oWgEn5gTcreK4HH+KTWJaSobqFiBEleYn8zKZYqtQEiyW4oL+VlHx7NBAnhK8WZoByTJRc8qxcpgIjMYJt--1OEQRmC81pISi+JMG5CfVwGhXeilvJh1XGNgfMWZ1-DyF"
"MQhqIhz2U5oBec9PCX+R8+fr3yf2fHtNMuS9Iiw2FjhgceGl-LQ3+IT8O5cKcrkgGVLV2Rk22GynTFuLpF3RlfCkCPz37vDY6ec+peiBEyODZIlTRW1sakTg3djPJJaljisf8rjH0cejKEiJJx9dLh"
"QvKbCHCZcbU3WJsBf1gvobPFPl53mozI6hiwKDD4qzcmUMsGwCs10CBjZ2RCvJ0dXTF15qG7N7lmOAIxx1h--d4UWV4vDSblQznPArsJ8Neu8NXig6zVazMeTe5n4UuRJDIr5CVB0euDqoYCy2E6FL"
"TyKXC--9j-4u6WZXTTQeNyubkXXFm3DodLTncgGnrxCGJ5GlpPWp9fvnmD1+Dbfd689xHY0iA1kPveNCbyT6Hd+SvcYjwQffZQZCO-PZuSvowHbUIjoDU67+F1S7i9EdA951sZyNnHHJTn3p6Bkekj"
"NJ+zmPgv3bejSNrkG6EmU8qHPd1wrUEn-d3Eyn2+A0+SToXFKVe5D0UxNRRS+o62CpMH-5N7juO9816OZOqW95glDpExafZo+w-6P8+Lk5I0WnFeocfpXvkWKar2J5VlbGRkY+WFGX8ntC8p+7raDr"
"RU+Hqbp3Fe3OaRXBspY7y6wraQ64kMZPpS43Igd0VSKl1sKZzUHBfjvZ--8S0llmPTf6moVAEG4ykIKwygeqw-IvNjgoN9-5Ua8wQkVpNnSr-wqXhKUpwjeKuj0OKuFiiNncDclf-8W1zWH1msE-Hx"
"IQtOy657di37OyVKmZssvubihNg99nU3NBrSTEtrmC--lb3EuW91Q5ZVcMlRV4XU0ClMwthGHDkHtvhETA8O--7F8V+pmbybLD8Y0XhVDm6WCQUJfYcOQkCH2FbOveCoWsPHrpo058oSoHARfexp0-"
"uP9xfgVyEgdIKDYi-DRhCkpSnrCyrBpK7LxB8vzQsXj3DrYuLjv5yIlycINOVkgl+1ty5Sl2dCjuKA6ojUGWNoCb8yZU0wA1qsMkGOwPzXAA4UIg2xDkKPGLCQdLODoDaJkRqhNwKcSmHSOSugEOVM"
"n-uJ7JKiGq+VYenmVHM8RiAKYc-jCNe3poSku3SRnOf7jnMMiSlkNdyQkQGkiQi6KjA5MZdV1jQpotVppPBafCgewEF4yluQE+gYecJqauHM6bWnFTFDHHbCHwa14fNiH+f1F9IW0vRQc7kD1UsKyU"
"sYf4SENYXgbdY3UHt46hG8RJnRWAlQgaPKxRUtUWk8bZssaAP8HyZKloKU4+9-PWNyBfXQAyiHsKgrzJHPANPlQNj8OVKOYf3FLGwSHqv7q+KDMaQREB6ERJmxTGAYbb3CcHJketXgc-k1RMlxOqgS"
"XFQC8URXDYVBAyYCBEBRJFhijEmgCDAGGN66iCSEm2EJO1qEKggvKBI-5dGKBg2Fi7ZNUi1sn9xJC8bpItVIeONsZgWDKcSfqzigFOulpcyKloFBbzA4tRDiETMStj6i9JRAxRGc14uqxZSHNuMGNw"
"Dyb8xg7UprBt8l3Eo4K-A8hFQtIWnyg4OdF5YfpkShH6S-ElgU4kPBm1EhiGgkILREApi1ZwSfTmqI-NXmEZKtJn8HZaaSSgUo01C6D-Vmp9hxMDI0+aZCRUwis4HHmZiL7A1AVCZ8z5FTPZaTpDeq"
"Y0UQRqEzh7-n5rOCJ1kvT+Ld6vqWEzgqR9xCOI4SlCkf4N9INGQUkVxuC5ApynCLoTYJIzwWvGf-8f+Hsu4dZkud85Shot9QpfJS5fMRx6U7z3WNTeZ6DGHwmGZbgdiweqqaXw-LfrdwfaYnJTPuHL"
"nJbHK56xrvDXrKf+Qd4Tqp8d5KQ9r5g3O+ZkmWC2G3lv0Kos1v--k8JIf-In43z0n6-ZGv2vlczQayMt6dxgvO8Ov5DiP92kwQ60e8jlK2AdclRarkpoHbirA9GQlZ9AkbJlqd0qFz5DbTPuR0glf5"
"3RZUc4OFJcHfUsYZRFuHy1-yko6HfbaJMb9sFIQaxMAZdJ7SCqGmm02UtGVOINIPr--bDOlvUCAzcOxw42rnoXLhFw3FY2vnKH0vpi+CyNpSAsX--2MWThlkIQXPoPkvIGyZoDZFbaa--5dleHVDQG"
"811AZd7rY+SJIZG0xZ7VZa2GVLsbuJKAjlH7uHbl5PI41LOnRydBsW6SpNG81Nq6xGSjbfh0SshcX9HVNudX5ZfyD3VnJglr5DBQFpkYLAESZs2SEdWOY4qC4WGgdod8saUSIfgYMLwWwlYgZiZDNX"
"G5hoc5NUzzJFUH-+4FFXm7-ayZakBUvYOE1bEQUifv2wRUqR3m-yo1GpwcWT4zVOBDgLzjfNNnAZpMIffcACV8w7-G2obJOPDAWNsyWhz3jsfhD9N04XgZXSTWuHnEyoIMXgLnY49t--2LCDnrWF+B"
"YoiedioJ5PzDmOqXzRRNdsQ5rosMJnIoRdvKvuz3eD8Q5UxCqTlPM-CzbBcJsuwduF0ZPUxb-m6SkO3UpcQRCkg3u6sZMCvmswV4GR-jeGnzmM430v+9mg2ar7jqNbExxiGHcIuw--1uNpacHEDoPg"
"dBXZi7zkoJ6FO1gI8yFDR1FXZstARwU9WyPFwWDyveSUoA-lwy7-mGSHk8g97xVtAGNz29HrBgq0K+WQNIutujDe3wTNNHCEBCu4mHxCfEEtMz9yuwmJmi4Da8J5ChiAwcr0eDWlPdXNy1x+W-+Pn7"
"r12DqmBm78Jik+JFHnwMbEdKy4OOf3RW7gKflZorvyCYYQGq8cdhYfuMqbyjKmWWFPrVcEk3S7ZNTGkfrRZO0LaSEmxs5KkHxFR0FWwT6aPhMPz7LOJE08eiK+f--7H78VgKLlIYQjgpFpldaTKRm5"
"IgOtj8xi1gzTcersIGxl3gCVGHpbqx9Ms8XHiJGC--7GB--1dwB8biOqm7ZUMRCG1IDDTSdcb0BCLheF5aDgFNwKgqGQUj85jZJra4S6psfINgE-RPIri8B-HHaFUm5qnFRwrCrP3r571nByaI4HSU"
"ajh77JuPi4GbBQa+k5LOCpILtM2GYIE8MAR6i2H+vmkcTEyGipE7pgcCKS7LEaEHL8McEEdXqICKD+hlVRp6cMY2z3b2prAAEWNyg2k--7GFuOiuYKQzuKevCriCI-1r-UQfSwyZpPwDcvGVUMK2ow"
"HLWJR2sOqywOKxHeyFYkQ0ID--sYicZX1lopiCtEoEzlYmG--B5zOuP+dGvc4mL4Dg5FDIwW0XrPCVMhJYb--d5Lw04vxbF3Jo95AYziazjjXR38oYMXiBTWyYG33n4115GJG7Oh0VGqfUWLjuSZJq"
"UcaMuKw-c2rHGf-9jroCYAJB8oeXY5r1SxcT2eA3+p3e0Zpigb-ZqjJtpgptpLTwwynaJZqE-gUX8xfRsdejMPtvTuI-SCNTXhkiiE03dCHzE4HMtthq--+xQNx1qa8x4nDMOjLQXPrQl-bzBWnyEd"
"qjd2uiprtFN7DY8tMfUkry-ydIs-58hSQGLA4CluEa-zz+uWjdvSD05ctMfBR1sdNeB8w8IvKITi8EYmr+d-9zNRRS5hjC7J-bA7Mjr10pfqZ9Z--s1LTtRRTfdXQxWHViUg9agjjgOjwvLI0Wgn04"
"fGy4aT5Fv0GnxEmdWZEwCWb-tr9NuOC4JE7H7yOfUcxT67OhQjTqB0pIaFtrNlf14wT--2LpN4D+tlvqPwIX3f-9S96MnWqmuMk+PiOMhqRtsv-wOWhWljgtHapbvnmxGJOS0YNhAVwvYS1gp5Sc4D"
"208P8n338DMhgnEYIC5YDC1MLltN6mcgcUhEQszhoT9vsCk6442BRkcTf--9iYwdUutQFnqiZ6IZ66Nr0WUhaIyk--yoHHR17QVFtj1QBZTUUCTdUzaGWDFdBLliZJgTOoZbzHdsGEQqnxVzHTCmwx"
"l9KDvYN017c9XZcVrONqf-+xK--B65y8D4EZ2v-+vA8Rn3WymxdxK-+Dg-DMkpWvxsBtLafyGbvOW7wxMtyR0AGVWf8SsWoBifmgxVFu6KdiEnoL0MlYKg5QRYvjNb+NKox3-6HAQTTaPiN8VKJGv1"
"SJQtzOCj87pZwfx6CW--6+aP+3A3AVpHLKnxpMqztBprP--6rINdwQKQnkBncjMEozpXaEBh-st922EcKBGMLahb1M1claICVCg96Oj4AWBon-uJWuiB-M246gichyNCBc4gxm7T1Wggeh8AESgz47"
"-JXFwyoJWlAZNwEeBnyUJwXXYgVnKqmA9oAWthRUKhOJChOx0lPQAm0MVIWhsVPtZfSEDFd4Lq27ChM2Q8DobJ-cSlCnbgUza8t4h72T1MKICszDmocjlFLhslfFPOLLK5RpaHZQy9VpI-gaMLN7e1"
"ithTMPYz6eaRw5PMKlEE4bgAB7TtZhBC4M9tUsjnZvbIwhwh7z+Lj0scoGdK6Ej-PzqCl4HlM71+xBUSacYDJQG1pHdoKUIsEdX7LXiUJp+4FDwxERkQpXG70+dnAC8iA8eszRm+JWgsgSNwEq++sz"
"QQfFhqLSJ7AE1zVMzARbKKtqIgAnn2djgXVzsbo6LESE1f4byAK8o9BfdjFfKXJ5Wynr7AdA5yXTRYVJe4R3sOi-5N0MVAJ6ybaJOTSzZjHVMYn76RqDuiQJZNv--2N5H9FwgQsxtNFxYSTyVFiNho"
"3PCvDFacy-zmDm8QeyqXQ41smAylkIMTyvPgRz6v04bwzjf4LScBBRI+eS1MPCMSWP6wnmIXzqgu89kYk4zEIOLUQmQS83RCG8ljNFp5YtuniTHJqhR-pHho+cE78dyBO7+orgc0iyZgecqFke67y+"
"v+uRDCSXbydd6bzVU4B8IGEuIRUeLzPmMIhRYQ7saIH0QryA5hk6UgbQSo-BHfapxR-h+JjuSjfN5QksAtGZDh87C3Rhjn66YzFNBDt3AayyNVjmgiT7gfZTCfoO6fTmiI5lv-oIf-Q-+bXeaeKgpv"
"hI+gGprUI2VQPrMFaajHP38N42GlpQuVsrJ5vpSpIS-kfC+70BgRpym-5gp11sZ--p2YfUfWakd9zoGcB5jP9VnCtn84ZhjuSB+E8JsflysoIqb-+2XNfMmi9Jvf-5egfCZd2u0kOpX3H+hdIKvtD3"
"cwIcHnpgYq0MgQ8JTEM5zWZ+AGmAlddDNlSSUtV+pjHqvJf80OY-mT0xhp2hzWbAiOInKs3OI-aeNOCsR6qBFro5vh4J93vXEA4o+9yYvyV1rwLMZ6jX31Qfwaic5+srPHyKaQ0EsWrXxOPok9qcLh"
"pOtmZTF1zCcV0-oH3m+mGx4WSimGEcDl911yciNISU3SeK--6E9tm4ucHsOEAreHqsv0TVCOgoeIw1FCmcf--2P-8vSZifxUdHojQN79DwYM6D1akP6kjRetcBtxIjmBKz9uiiQ8JHDOLq55J-4IXH"
"wPw3GoZApIcvnrp66uKBGJiyiEcB4PERk9OU75lng8Uc1lXbUIuSCeCxMYum9FrJbG0gebNQRGcGNv-8MjW5r--r-+lyZrRCeT9gu3ljeVZVsNJEKqWPX2tAj0yM7NvP-z3XYBZGDfdP4Nc0m86lQ+"
"4pDgDgJ-sWSbeRlhCMferpnKbB1sJPkFwGJqcvZ6QvyeXji2-NN7F2-DcjsaeN--wDXQPoi9KRk8Z0KyjjoGEDBnSB3K4rGEGTpLzo6D1skknp5yCFWViOLvZpKU7mG+co5iaTECgf--g99PKg1RhH"
"wvgAEllYndjt3jkKP6Nn4X1H-8mqjp-G-IwC7RG1W4DNzAAXpdwufgcexlyWhKwXV4nRTn-jIdLCI0A8ps56B5tLCGmrEm0Gy0PUKctn3NNSZg7+BH1sTaisjDI+wCaaKmowEQZU1NUI-nIDyATk-I"
"k1GNpKmIiEnmRBnKxNxxJ5wLKduWlpXJQo6v91wGXbACsvni8CEwkTFcG+UZkZx34pXVMDLxZLgMtPPyAfCkLaqqEGDGVBobCAa+QE1dwUwMeBZPKO4w00W1vmHG9UTlD-xSZd-6tSmVHb3OTLMGbw"
"jmcXtdj8dW7PDjnGmNQAyC1vihoWGuJFhqGRozY--0q6cmf-6PSOHQ1rNSPE5d6iAPwTL--sZnJc3XX3pKE-nD5bS6wFGihEF4e3XMBRu+-BuPH5UVNz-c0HjCM0aTiER1s85FXzZBLwXluFO-U-ju"
"EbP8oLyW7vECTyHH0WJ5+O2mmsTsUA-tYCWzn+vTZMahC--v-2PUk4gbtc5rW7TeLMesuP-2ZZHuoy2v6n9vuOcyRWRfdFuOTqBXCf5lvKTEkty2l-TWkbg9lRBVBHJW3KhmG35lXvtVosdF+WjQ1f"
"8nkITj6wlNsDtukX7d7--14qdhZTnUHjMUZ0SbiCMsEB57Wlp2I--hb6WDf0IKovL6YSLHllPm84CAIVYJL29iIOyBo9RiJqEn8LCLnQs9--2LTQHtJ319bIRNzRn2u5gv8XjLtV--2JPu+Q--7FCt"
"i1dvvxfz0ZKaiRjpZPwAj4g8VbveZqQl8LtuTs+opjHQpi2PwxABlawVP0Pdy69sDJ4m4l7gljNLWQA+2RgYSVWWEZ5Nefpv-+xrILgt9CB5gbV5zK-mIg0Nd5SdxVXxnq8IMvP-+vECtre3zcgouO"
"x34ZsxphgLI--zW2ozlmTyd9s2zm4sKEfZTFor+A1FdZOCAOdjFUaKJHI8dHpM8ZvVDBfNEg7FM1mtVWjsfli8FmRcbNH9vuDSRSiyml7cmDdF0RAUL+47O4RxBDWI3VxJOBMmbA0hjLgZ0uBi4oYA"
"7GqG7xGCQQWpoxnRwbEiyGf3E8jTV-cbMnLB80j6uoibqgNET9-G-jKXIMFICPJJyiGn9vG2pSe0EDIF4VpuBKgEcK0916GqZ0uotjfMCnSMsqBoAxcExeyj05wWYxblBcGn74gAQHAFhsR5IGnQfs"
"6omAa4HzR7L5Gw-3FSYnzgao2dELToFDcbHJEJFNAOA6Hgk9lBMU6yWEZkoQwbHsTBD8NEZOKWCJHBcFRQbiZtz8dDVJSbqt-SYyASUOXEqFMmm0BhjlKz0m8xqxG8DjNtzthLYF0J8ig--6PD4U9d"
"xJsJg4ifTuMJySqEtjpDNCpCEm3CE7--2LzJY4vdSRTXuJpx3VVEi81lETLfFDHYUoM2BrCUhMQnsmM0KTU21CaNVmttvOc0iAy7IYYNqZqM--Y8Vltl--1rvW-UIazPRrkp-2q3wjKkyTzOREZzIO"
"wlKSX93j7m+XY+a1ofkNkaSkBRoWmA6OLd4-HymJUjZrxNDRN8BS1H+PVI2ERMi6qxfOeB35orFaHFXXQXkUKeER7yV9YEgg2H0Q5xb7AN8AoVf-7uwZlMvaQIqEQUHHueOOrB8gX-WWU-jEcn+v5R"
"f-C-B89WTsD+udNMLXQHyF46oo1UJdrgTQId-I5YQCBvJmYwgw2F-3EWtI2KAMNToDd4Vc2k8FadJ6M9a+mThXoSoouxCFqQDAgNUrEmCyGkGROSSXm1FGiXmUeih9-caMaqUMyRJIYoaEhspEFDRp"
"gXD3F3JNhQ++pygtzA98VjaGuUi6zxwjFdDSXWgYIsDTE1UgcanVRXa4YazfeA8fZgDreggdvdwp0yUPmOeyqfhI4oeyxI0FJxm8wIUZAgzFNRFV2ljjgmVTFYmZfLoQdOhE7n0VnIdw9OD8UBnRik"
"ic3iBoOLYwOT4muArSYkmTkPjyAOnQkFJSMUh8MhPgyombujDsLGe1KBUC6VsySQICzol8w9WnNSKXgeVnifoSVpB9UGjR4JristkGjeu6Y1X602asJNNPf9lEOTd0a5UYf8bH-1FnHTeMzTABmfeR"
"C+8hJkxgX0B9JHfniPCdkxW55VhtndRnSy04DnMgskOoMxJxbe1FDIXFgbsn+WXcjpf-7M1bSj4seC0dx6TxOX6-Kyqt-hy3c--9gP-NvJ-rp9dWSs-636nbvsReKsD-5n4+24ELCi-GX+NJcZB9fz"
"G+2E8qkA14Hb4J2YkemJbz--r-NkRmmyCx3QSOmTYY1lrnjYJ-TxX01ltaRWVuIyOJGVnyJBoMHYFWoxkQTzSfaCgUkv--6+4OCyJwPeP+lRmtEhfhLrhOqjIoJ5IiacEpcR4UN9QQLu6TA--rWuz+"
"qYGH7E4GLk8ZnrKogf-+fKrI5W+bYzP7YEwZdaSRr5VKfx5XtVx8jw1qki8qMnsVQRVrSUrQ04ASwWS2hkrGJmpU7Wf-SqzH6yoSjj8dGq71DmUjoYO6YzcT0BGsQ39HWUzIHTTzQpolxH83U3+F-7"
"fmtc0+5XueGGhlUSnPymC6CvA--6lNZEPrtLFYxZX-gjqWLPF8DuOxbTUN0fBr8xxhVfDM3k7G0VJWpTbgs1kImuFbCFKcogyCUY2v4yGC8aeN9FITzCyW+jRRA-SWAPyX-+OqK6T8GLK7HcRYJY1-"
"1ISQl9feB0QyjGUMxUH5BSqDH9lhxxiFM9I9wtX2Q84mPOMpNbjjgKJjWy0YjfQGYsAy5idA6Xi46xgozRgG05LzlBKwDJXyeui3mDzwiafVvMUVDju9ke5upj-sccQiaFFyj2RPxT65bC--7W90Ay"
"nahJ7Yf-9haCBnffoD-Sg8RJyys1Dh9fhQ8RHSbZwCTdTgvak832Y1nNtJb--sZGU9uUU6RTnUUD4jP3gNUr+GF9Lj+klOhWRGlZo+Hlgz-r-0Wq2UEIzCepj26qkJ59EQ4K2wtZIcJ3RS6zifMTOk"
"OQn--F2cohwJCSxl2KPj7HHw1wGpP-6QsfXaCxx6HiCGf+C146CyillGcD--Ah6jaY26l10XD8d--2KqjN5q0NLjnRSMLAA5f7ezgOMNGhu6w8PONPFFvjqthFKms+AH8BLI-IPHPEUf6k1mlhH2cc"
"z3Y2vvU3--Xgm91mEAArdE6K8qctFK7yCw7qZgP-9LtDVABptJ--hJGAmHPeiTvawYiHs8yQVk5dCVRz5oySqPGRc50r6ApCNzTSDg7TKoxN80URvYn0aLZ4xCm--7ED53wH-mcWkdtZskE1AtkJRL"
"E3LYDD8xFKK7tztiMDPKTmaLfOOlI3KpA2PQkhm4Sdszj+kpgRrBZC7uKKE2+ikjmAr-xoHHiM0g+DDrITFzkx6K+PFqgflK4B+AaURP0uXoZEVea69dX16CdS+LujDBAyD8K2dE4wx9L-1H-6bnMX"
"EBROX8lN8E5wHRhzL6wHH+A5h5AMlW0I7NYTVRX-+sPRYCm6uyaZ4PDDx2zv8jOCYHUBldKD5lp-9vfUU1lLnwgWLFfVIebiZD--H1yakYsroioLVGe6y0qluZnAKPKgnmElaOyHu8kYdMKbn5GQRH"
"oGt-k6auOU0g4hDsNJz+Fcp4qfI-CtP-+vU1H18lOcIzBtOfwwxoSjmGCCBKkzOAj9QR8VrY0PKLOtxHXYqkU2YpRqSD46zjQRzgPXYOByPBbbAlsUqP09xSTSzK0Ele1m2zXKqNw2-3KC2vOVivG-"
"5lXggkLyohlRbfrEbehpnpCESoyRbI8ddToDtiqBIKesuI3EFFCLb51FESsegJBPDSiaHykqsMLMI+3uWcMcSVLnUgpx4WzAwCZxiaQyKiEKOZ9B6aMj8nWuSxWpvA8lNwlQhKeCOU-3FGn0QiVDdF"
"locR5ufPk8chRL-b3IeJi1uCxGJgjkbKwUPUVxFUJRjQONoz5nCnArqsOxcI-3EijVaNvkakpfGdwCZ8I3V-SG2IalT+JjpvpB4saNCxVD9NI9GwBgahuqB61javSDwaJaHloybyhXiFtn2KYQClIc"
"VAwOjAg8SmdPGCTDZUKgHA1CcS2NEco214hhm5Joxli-KF1Pp7DLXx7tR9bIECBpYLQlQjsyKpufDUwfUCMzye5MFTqFqUll-B3B-HQlKhprIaabnIEvBHUpclunyQSl9MRlebYwdlJ3IjYe6jj02Q"
"NWcwt1fSo1Zh93Daa3CRBC5wH5CwuRYNraHA0QMqKBOym3xgAFOmziBxyCHMDTqArIpeBlv4lrdGeDkciyAhppDChbFoh4uEwFQg5HgoUDoBiikrxMziLmSlfgdQiS4qVch-ZZ0XRyJIjsITXv8NHi"
"V3z5Sbm3RswvqqKF6MdJ0XHQ7b3tGhwK6QhGZiodq7YGxmAJNSf4vg5M90cawbDnSEQsxYebBbjzNKttorFOZxyFjeyLwNUD+HLl5gSoQge-qV+maUWMWDlmHHnz84KgX+4wKrc-F4AUICCEYFHJqj"
"GXeYFRpq6ExfkaYkxqKOw+lDr5dCMJpgZtBKxEQNQiNK-ivmKnKX5C4nk0RttxTBchkSAks4QxkPbpYJdmLo8t4ACh-VywzlS+GyvCkNDn6q63Z69aSv4K+kB-AdhGYC09VZY4dUWbUC6N+ehswH1G"
"iTrpOk0lP3nZB82zFtJBgJ5AjptRoMjoAeAgO65bIZEZSUtz-4--9bPbzYEyhNSyw2jN8fxO0B1b556vgeM+3qHnQULCSLlYullL7sssq+7B+a3l3LWQ5bq+VRf8-7Lu9xx3R1GinQnnUCm2OtP-rb"
"zh9R8g7nRPhuAlhM9MVUTmnwmcDKoqltN9eEVg7-EIT+WucRDfYGcqLCKO9NRXb2XQAJwFMA8xWe8BwFkIusFR+GZ1eqj0wzab4GimDXfYmScchN13IuP1VYOTyGsy+C-W-DVW8JsTiSqXCb58EW91"
"GlhCsFJb669HhWijt4YnN4da90eIOZUSZ7ArPPOjHboxIaTX2DdwUiCHxTqUzQvd5qm2JIh-qUJs9hmpoJ--2MpL+ShuCZoJyStsZdxxiGOwZr4uMlIR3mKioS7w-kfW7cur6HmL5b-Qt+p+4JzXcS"
"NTFiiX-zePYf+xGbil8MhnsNSfhfFvU2HLLJWs7fc2wnWoRk5CxJbKXsNQwv5SaDPTAzDw8hH22y6qJGYwxQIixx62oU1iYh+eSVVZkmgMM6MAcVmd0m3Fx3MPFKae60ZPBYbr0re5B4B-GEqeVW9J"
"iCNF7+GCyPKF2B5mc91HqI3hoduVwukq3jKKRqWLj78LtK+YXIZMOkVfayD7qYNFU+xeP0dZNZ+MJ8vzvsJKEu+uyVdyyH3glTNUz36-UqP+z0Bz1RLFcczNW01fGZZlrzqIFWrV2Augdlm2bvzyx4"
"AXGICHjuFia3E--8GwrsR2aOcBwXdeFrNvsTHxdGkff-9W7sPlYIByFOnXHl2IhcaUTZCM1ehJKATwx9iKifu2UFJ8+3ptHZCDgmAMIaSrMc7DPNp--jcOOAPttGRcUZ76x4yUHWmTroAeS4KEcxRO"
"Wh7eUkY+U6d8agO16D7EEleRucihMQDquH4jI-Ti8KB0V0-tT6fGf-pRRYr1WmtIBJyUnSKDaAc3z2mki9P7IP-w8Al94yzu3ZDWr4XPV3Pc5B6jVgbJBvqT--LivjfhYZDwIGRD4P--sVPAyiC2LI"
"eyfyk18T8mogZXvr-GSJ7--So0BovWc5QSc9CRoDY-r-72hhbPDz7JW2p76gb--iT0Rm3wQniIyQiH5pPpp5EnjALRp7SwJlMS3k-wOsONv-+xq8T2mhC0Se3AA2f3HUleDpswq-Kamj1khK5Je5u4"
"RkA9Ry9HPQxboXDTsCw0YICqPyOUsMvD0gCc3UVP5wfQX9dVLL5ECjOLuj0L-FlALADaVWYxnNrKJPbShH2j51dd-GCn-v+8wwcsl3IOyrXt4auJRuH6XNTRuwBTHb--lOQoQxK7f+wXcvFzEHUz2e"
"w2Aa8tcMsQyzIb9lkJ7BLmxSFdBc-2qK0tsEMIVpufjh+-hCt7jeLmZTH6Thqa2GfBHv-3LrdQrX-7Wg--3fQMHeNw2clRhGEMUt1ff-9izAAi-RgxENNNc0-g+mFNgjBTRJGkhR6tWaTEY4lNIDMQ"
"s72Jk+9Pvdfg8Z--2JlZ48JG46NVtJOmvGIPZT26NDomFJcTUwhv6GNh0UthvA9hvOwmAvDHRfAiq6Fjcu+0G688hRHdZ9UT9VfQnYi1BgY41tkAzsZrsZ+vE0bHTgprFKIb-+K-4d6I78rxZScmqP"
"lJ0MPVXEPFcOHLdbVhLQ2V-QjLoMJiZLvD3gYID0nnV0IsT3+0ofcWCuT9lNOai94498VWtDYWXp9lqsFPaO4jCuOxvwa7YRwHbvKntycjBoaVTlSzvnD-d77NR2Aa--9iA5hgDzdJNy1zgknvjcpj"
"rz4krYTPzqYpvfgRS+RLFYDyM20hoMOvkrSU+ALUP+-IQmqJ5+gtEifpshOfbdZm8pc8vaRXM7b10-9eAsewzOS4qzq+5JFKbBUmSOZSGYU47VNLHJ1Ow7fsUPAwvMynKd1dzbt4z8SGBhUw3h-WrO"
"Fwsg9uUHFZG+EpOJCTjabEe5MaegiDsq+F-OUsJjKzdRi5k+8Bot32QGOwHz-ycKGhclxNBDfRFlAjqwddgxQr50DY4nmBttPxmvd4KnrOzC3PgOVtYucG6UuHjhfxvkMA+1TMeyOisc6qYh1gUYLS"
"+xHnsbHyQICkNT8gbnyzaTMsL2Kgd1HT2il66X7OStaX40fgB3qoCkPS0cVPD7zDeYwxKFOtGMLnQpHkIdEo2GFjmQyw0mttFSBhwNb+nMTl9WFQx5-hobs4Ln4d9hFOMA-2M6+wNpRcVOvLpymbYx"
"0IwV8KRsU3CEAb6fhtjBrdRc+JovFS2ACV4SM54EzzdVyOQwG+pfj8bx-nrKv+G64PNwOewA-DcPSeIzdMP0zGW-iOexKrCY72rb5WZiUxXqr0HnNFteKC9LWrOx8qq7coQIDfLXTUFwM6Bi71Cy47"
"IWkMOoIW0defiU5x185lldLWS5GogOAbeDyTi0PfQugPyIgM8KuRHPoX2pOfgADgSYTQtPI6CCTUcTHq8SZixusTG7Ew3DqYOKjQutQ2NBXD4ENK7lLB+Lsikk4-DLOFpMcTY4MAZanRWNqKqMkYWC"
"o0mTo5+OigpDRX4altT1CEeOQCvp2yzAL0ExePv9UAHr5KjBe1GEesRm2x1-NLpDFxekEcPo5tp3YHI9YYHe4+UUgUepLhVirAZeccIBfggG4gBlwNW6IPxu+wIF0XiFmc4crP3pNcZEioHxZDRskF"
"aQhkpVrUbNFxHZGgFWCvJkrD9+FBD+40EyB3CGsm2z4PZrWpU8NDHJrkRkakAgLVgja3t8BezIRqXR81db0fG0-G6MV5+GngcMZkjIFIabR5UJzUR5RqrQS52KrCUduMP6OjYA5+XYb21Q14SS79il"
"W8M-hnGpJxnNPNFqcQxiF1VeewXgNIvnVeOwdNxMWAUofqjlEYPJsXUWQAQBkpyK5DyrLxdhZoQfz+kgFnhdy8tD3MYHrr+-ovipHz2yl-Q0s-7AIJwOb70tN5ZyRJRxXhsF+YnUttHd1ijkXwe8mk"
"X2ur+A+E8hyuJoC9B4AOr6log5XCXBWqfH18tzg+g9PxHM5bmprcRpmVwrdZBcGyE8VRRmo5zzC4M2ykdDN8wo+NF6HrabhMTHBNNntH-+tVPOP6TIVNgRKmb+S0ZPw0AeFSHLUIUF0rpAwnJuMkYz"
"XxktNwHCdt+1XOKAmWkFWFH4SNwFVUDYOhIo5j0WZyU8pbK+Re7sCzAPrfTKkGDM8DlqxC2MCJIiIynjZk0ctLhLYkEPhhaOpZIxCloaScIPWXrcJLpA8LX4szWTxu-ArI-KFdNqgcj4bJ1d2G1KEB"
"7SQGqxiBeky8jcHEncF785Q4pcTJyvg+WtkJICE9JXIaOgZqCzSVSUkzCQottQ0aNp9nYbU8l0PcwBjuo2tNC5O05EsmuQGxjusYdQEsuAdesIgkSqKe3pCLQ3CUSxtbgwGZ4yrEkAgGsgok2QGMZS"
"DHoYMXgcnTIWDm2-3HiX9xC05JA3YzhkDEJ0fGbafRjFTpeGoIBryRKIE7Cahi0MGibVI+jo2DZMwNBg4AnjJ7EKVkzkn64dj50YxFIA0MUWx4-aTUvQd9-tMN4i60AYDAytUOTSLHQN+4kcYBByat"
"g3jZmmcUM5JRDa0yZGkYXzvZR9BNo3STFwXAxJhA60KToZlyY+WEW-pasOgoYR0AvIIhsIqCCGLc9lRjZRd58rlRgef28dY+6BI4hO8nAwPacnojnwmVYxJqg5GOkDwWKP+1z1YgDSgWmmYVPCfbcY"
"OqvXHaJcNFwSLyCaEYQbjKYyVA7ZH7EJOlPBvi08HB6ijiwd8JFIOPOpg+SRqFCR4K4bEJLLCRn9frJyXMHFYd2GgpyvGyA1yn+yuj+NBRsh12QUoPHL2rVX8mwhBQiQ3MdkFEIzsWez1bhDwL1nPW"
"TBQ1wUvycgi0DiksIi9zag3peFzZWKosEaWprxa2G3HZ1F6Q97YcRJjuCI6UoJ6AhIC1WB8ug7F7PGFKJP80kSGgEUCi08j04Z9HT5iF8JHzI1Q4BFjv00QUBEMehmHSlOGVmijtvEXaARULTovTCc"
"NMBkrIw4oOax-cXl+BCXs+AC72seqmAEF0WJTDCECZbm0IZAgpX6Tc5jrrAaUiz0pcBWRorQIiFpqZHZFe34NlVoBQkjljgbG7cbWplpEYTCmHsAazs0CYO4lTTJH-8JSPZ15Qtt3FgQaklfNm6iTO"
"sAD0PjlJi4JbQdSWaHrz81yqVhcCOB8WBm7EJEfC08EUIijsfsGjlckdBY7mkL-EUTM5gEbu1M4lWOxzSzzXaUdgBLu+bESykP4vOwUX-7c6jT+LgfC5NdtcPAP+qkMhfbP19hLY59o6CrpIl9AYJT"
"mN01-CzjaP1KCA+36I0i0+RbCVeDlHDiHa4bAT3dQ0NQ0CQIbE0wN1MY3hq7ZdlB8Et9mUZ-9zymyz34XIpecB7DcKybga4TbY9mbhckstjPYohqZihjP-4fBSWx9t2YjSd5FevqZLuqscyCKPLque"
"F8LC8gAM+5RWt4Gt73BYBF--iybPea3DclCdKSkeEgoWu4LLbNk8BUGQu+kcV5PY484N5flr37B9-zLeWwF3A3xyyEeF53-pb-GCzyregaXjK+c92EB-zmrV8LDAGbM9uGkN0kl0ky5t-cjULgEYSH"
"49GDUpMSvsYTN0I8KxIOPzxaF6uGlaPq8HWUrC4VEGqjCPjh87sFBlov-W4kDbArTKgvkkS1YyHjSCtzV5jbA0vyczBUKbCQ7ASWK2QsTBoGrpGPkI-sK2PyIWIZk9tw-CWjCs-Pv6uUFFuNyAZzUz"
"EkU8Q40ixNMHCaDQMjXsErwWAEc7hCeXypbVhiKmkWDbjEK8eMjtJUlWnTaVHBXBVxTn1L3V3YOFS4+QYcPKg3EbUYcj2dyg9vPld23MKJHBf-oaULNLF+uKZGT4zp0tF2KzHVCSRxAaEDE2TWzguX"
"x2xOiJDRmHURUecXIU6GOSQEQpLDERpIxulwr1giIxXXrqquwPNjGt2BiFSCjcxcZ51H5ibQQB1mq4SAJB3CjnaNTx8fgeJb1u0kw-xOgls5tBfTaWBBLaE9Dzy7OVkl-+juspDNQjwb+RgDm-C0Cl"
"AfVumMvDjaA8aml1B+KN6bdsFk8izK1s5cPLyY5rptOM-0PT3Lbl8Z+Vr-4mDo+MuQG2Ui-y6iC44ZTe71A9yFt5GERJT3Tj-2+YOHavc+067mmuUiEG4+mORv8fupHMxwkPyuUQMf3HLU9MNmv-6d"
"jaMvsI6ZAcu6-9HtoE45+UuLqKwlsGRMBFQo+F-3BFb--1voa8fSfyek536U9-YHB1HsY+86GaVNjfz4RcpTbmo8nGbJHVCHoTQQHgYknm-8T-fyuItoHFbAjXOBni8KSJqbtdIkSWzFqqc6PtGYyA"
"BJkhsLUK17iNGesx+SSlk+DpVQllQa+gQUqeEVPxWgmxzziSIwlBFYtExhSK8aWnyVwFxl8uSz4Bwh9Cg6Wm9MGTBQO3d+eEA6o8nzlZRgRgKCoeW3IYkMLYUo4PighbOFgit3t2BI4NlgOPgdxkI6"
"LyYMihRBAuAhYmXSvNDqVqn2M7ttktV6iR0kJjNG3xcd3aiz4WyC6V0xbdOlCsfQgsiX9lAYgrVOTplIWVZMv2pqD9kzr-WYQ6tr5ajOHpSzTIqHAjZVoYP0mPSbKA0+jZ-HCsjuEAl8R0NSj7435s"
"ISyROBoGQyftiI2hgTAAzmCTjbvYDaiEg5SlCX-D3ENh6GQyijVIYM1eaMcDnO6jRQAiJK3pC9e4EmbjAjx23nMrsMX+lbJvskgIWfADGCy9bRjv18ZhUkvZnRpDAAEhDVWaDTSIBjO4upYOcmt+eM"
"CQD7lGjZMMKUFcJkff2F1iZY5OGCAQSMvkUaPRxWs7zYnQ+HVD+xnNQp8Qv2GLZPClGbZq9HaXb5EY3uCCkCeXuJPZFkH5qgDajOYpn1KHipubQcYjxk22vecKjDhjQymkmGeiGtjlDDm2nxpkbDt-"
"YM76W9CSMxwYIhxlKag9N5OzgyqqDRpg4PDoqHYwiiblONt7E5V6SnTdvlXeCCCB59GP1lQmoGD3REVmrDtJFV6GRJUhRudNieVcOGIZgQpoSAq+FuHvZgAShV0CTQvFNNj+kB5oySNhLeSwYVwsYk"
"v8h4fvrBM5F-cQMAiWAZo4Ryzp6DQnrwibw4tKP0ERhG4H8WkQjiY8u2ss+piyWUmiTjoKVf2t6gKcOo6ALqRpBIx+lqH7WUI8vASlkWzJ0GUiFUS9J-HsLrLUtF0ceB7+wtGG7kaZJKg0xQSCr6wO"
"t9GHogTRzFEfoC0FVQD+op06YieWW+g7BPDCNwBggM9qQjpJGcJ9ccnlGPieeNzM4woKv0PoiTFAN6Jgm6tAoxf28fjtiU9UZrQ9PgMmGqPCimyA3wuhZzBk5SqoHbttLZFGWEIgOLvRkCHJtEVkAG"
"T9AXwyy-nWREaIUDsjpGvQ5iNLbv5dLikaO9+iUwMHUhPcxaFH0SjUiV-JTSKdJBBCEID0Rl6mRw2EEHCTgCUEm2JDQFYBTBa4AeUMxgJYhgYoxxb8RnDRmDTEIcnpzWjQppkVCHRk+MYiikjhDVPJ"
"EavEcWZoMVzL6afEr4zxWTi7AkgqEMGgFzFwcJWxJ9jHDMsRmr9DR3BDcAWqKaKKV0whoqNAL1BjBXBJ4uAbOdQuGBTS7OlIuKtZj9STsETBFDdEqFJO2nTtWt2ii2jQyvOA6iKEi4HEJdPCgfMgx1"
"AdMiDqTBLRD0Niuyw8QbiYVFhNlayiCSToNqPHM3WiRBY7UAhKHU1tuDJcgwdCCgeLisybhxCNpoWjxKQh6UBwjUo8FonOCv+4tSL01D-t9QaIoYL5fBTHx28wOCyAHELrDiuMCLTzhzclw9j8ONIR"
"tB4ZXcPOeKrOOvhuE5YMe8XZAcNga7GdRsemwRj-k8YG-RsvzYhrZ8ysrVAj--l4LMuMYPyQOcZOPFFQf7G+3VkHF4yi5qmm4qW9r7rj98+2oiu9XpMER-Ko2P2wPWUSHT+jm4M2iNf9XMaCsnj7Lw"
"BYvk4n53-pTMkvuPA0HBVEN4syI3xO0X--9j0BR-nsMxSWSw2mjM+IxEN-ibqEQ0WOnM1yOKBoMHG1Phhd5kk3STweAGIrCZziBBBu8Ie8b-+n4byuoVYstBZHWiL5G-EsX-E38UwhjPAF0X0UDGfK"
"3hb9YDn8D00aF63OeEaEG80l4lyqrTMLbnbHAcW9PTUje0mL08TF0wA2EcM4GjLmurUAZfjefRtWN7kpXiMXDMgVlIf6bNxK0wIdOHCqRHEHw1NF42MgOzIFVpJAylcZZjiMGrUQo0bfroyEyAswTC"
"UIK+MooWFsbFbmMaLtNTGLJRfaT4Qw0+tFLwt1Uhtee4REXNCNDghCYrlUkokQFIOXLiHNXSZ8SLYrSMk3Cv1iXZ+3SIVBK4Kow9fFbnMyMYtFo32OGXSNOrIuQqGfy8Vv0iNEQ6O6ubX2ZQUxwTYl"
"P9Dj2F2d4cyE0fjzGJ6hx6SOFwN0uwAL9L1L91FFSFs+EPU-Kysc34DXS8YiTsrRQyrAShFDAVp0vnXZO9lZLmTd-cYVwOyFYUxufRNzHmZmplmZ4Eeh2aGQe5K8zhZsWF0fg4hT3EDlJQpp58YBNq"
"Vp1NLTrZWRNI+6szGwJxolBn5nApIiodGNGHHwaGeOko9MjEYDyk+YSg+rCaRtwwgqTofftLsDvIGGp0OIkmARJWpkiU3E5hMtVf7jdG5y5SOBjQHH74Xhi8KCmZPSNNxZICoRCULGBgjIytzc5o-B"
"gdU06JQIYXR2r+DZosT5liV1VYMZJCeqDqEjKUtfCn4-7aYQpKhUaPhbTYQltzKKFmrLxTFIgNeaoAYOtkUueVIyl-R6STizR-CZVtONIe4B7MDTU1ghKGOgka8rRnots627HsrWjkWZncs5EBQOn1"
"wjXRp1eGkju08xI+c6kh6nRxsjA0AMUvZPIxnTwnxjGjKeJyNBHUFgf8JIqBb3-3EzYN7fjZwyo43Sb+zozuFgd5cBa4NWRNc0himBDrUgiK1YPmKKRm5CAIAGmGg+AiyNjgYbAzwAOXwtYohecquS"
"kalytkLhOEtBE9rP5KFpWMMwKW8ZIGCLuAyRA4nGgMqjcRK1BmnQUh8zhsW42OP0daa5OTLoC3O82mi1BqQgI1jM1grhpZc5c0VQRKQICllodOPQxkO7-H7M4fG2lc-ntzUp1DP1Uzg18Nv5+3QpcN"
"P0xSgpw+jclEcaeq9WCNLDeJc0MjjVwRUH1WBwq4hzyL2oAHLoVtkMeEoTqwiwtjWKIg4jeLP7KW7gKq9KiduhR8IuVOJqutCBPOZLLEoGc8skDDL0voekmz0imBWdyRbmM3AkudF5LGCESXBWrUJU"
"aj1DdECODHPpVmhMpJlIyNUwcG3kZgmDgZ4HSJJRRRmXS0pfAsTCjFS5g6QKlgAOxCtDaIdBm4ziEAmAtO4QopLI7f3FopNYr8TwuvAtsBy0b29+aNCnSpPhd0MFS2SlahTmQZ7HmFqY0N+ptorWsI"
"-RQoAaX5z-nNVORfBxROmRtFVCWzZ8KUBJj21iJkWUweudz7iFEaGYshd2gwWCztzscQ4cEf7hEBbai0BIGPqZoabPBAagF2pA8Oda2Ewx-aR6B0lbUqucKXyM+PyNS8FbicM9nwKyuIm5QXh-hJMd"
"DjnbK45Sh0IpCzqMFs5liHEogBphXEDJUg4rMkg9CQRJXQ3wciLGagzgXILRbmY6ur9KEzIpFh5wRBv0Hk8sEeqqVOTnpEHGa44yqiZIHrYIvhf4biC68xBtQFRyTsssAaT-VYs1E7iVskGcCg5Xoo"
"PF8381xKI3TPPR6FXVj+3hUDxZOXXZXko6N-nbVicg2laRFV4kRviwSzxBIuuYwKDAAHY5LNFEHOf564AkdkTVlMfwZ0zQJk0UpxO2GMkeZVNMUc45LZMeChBkrj9pmUQ5yN3M1SWQvl6s4HjkUyCA"
"XfGhZKwCUnQkfXmpMguJZk25ubQmTNx8NA5K5w9AXwaLCTc0-jkUjpUTDQ1VFmXU23DDsEtjEjs00smNJrgjHIQWFV7QP4iDptFHEjWXBGnxy9FQ0kji+mGcBwK1XuY5UhMz3Nv7jYsGjOdJEqrrg4"
"zOmo3zf7qpEUToS4aw8aekJqjS4JlzQ6xeigjVAV3I4Ja2WbQkyHCqviIojKOcio3DKgFoa+WG2ZuhMw1+BKEuEzQtNv66hl0JoJ1cHEJQOqzTSAGp2-hUquUCwmCIUFB5YPBd9e7xFPpdbN7o4PR1"
"hhtOqKrHQojWxCnUo7MLPCEBRRzZlh6sHb4vFBiYTlYNx3t+uST5u2M60o8pEhx4okE0cbNAgawFQelCYyImGx8zOZ6J44SiSkRn0QhrjDy6rmAZh4BfOxgSg9ygjH0IgIAPhx9+Q6AS2vRGopv0qu"
"hB+NpDoa+TkUODMaWG+eERFdlVBSIlZijKU455aXsukjvhqU-Huu06SDlsxoIrRfoSNaJgxzN8qalCft7NPDuPRBdh4gfNKP4j6ONwtJXA0VPDynxmMRwHBCkwSHzsytFv1dwlAUhAYyGwgsqDguX8"
"pGJoOSVuCBrRrgh-gIAi5oL1TBGMkmynJhSNk10baJeG9UunBIxGjaEazbSgYFjrJSfEsVRpcuhhoiTbMvzEjo9VlCY7uCAQmqFclGSR+ACeX3Ca7YEKgZ6i2Soi6e8EnLinrsUgWJALIQFrtJA7Dg"
"UreCdaBMzxnDhqfAdUIIyKB38Legpqh5q+-e91EwwZogGcpFIM0TDxFZwJGFdAvxwS2aVJAlB6IvfkebOmbFN1iRGm9SwBxubkCP3lcBXAtEaZCxCLxOMLmkhRg-SF8li8QYQdyxEziNDsnWDZrXqT"
"NgitQjFhu8Nz24EQw5PWPTkjVWRvS3sETL0ft1YolIlkwbg21eVj9DTgOpwNbcppEHLOQwsusWOMLLpfGVAyjiVdcF0M8UYtH8steAlyTK0NUBaVYJ1Isd-uOGP0IRR5zHUkbHHcXw+aadPI4262Yt"
"V0aCzIRz+3uLlBIwR9XUpcTRg2FpdIOXiVOsWOkZhSW0svk6irRvmxB31HFcELGCQCRBV06DfHW+IUgwggVyUknTz20duhELc7rMqdlcUYaLCpC5mIPkCLGkQgxYQanAudawhK2aGA0C2R-DF6DVAE"
"atWckSQJCl0O0Ycjt+KZcAw-Vo5Ui8k9XODr6ughCboZELCxHEGJaY6tJCK5GTpBOapU8RXConyEjMyRj9MjxLCYJKnHrPLxEx6+Sj4YOi39xxmH1ciBpSTwKAFTkUF38XGxwTDgnMTB6RvA006mDd"
"8XHgFpxl2a1YCk+zp6fqTN2-PNHQHBTbTwaQu2uQiwTb7mY4s0FwLY57xtAVsKZ8XyzQpI1fJ95jEZgCwctMGw8lwzAIpJ3EkXWe0ucOlF2qK2saE8RRil+zpkPiGStSZlAV+wmIKuCxMTLcYkWFvw"
"VI510tTdAL43OnMpFs+PigMTa68UEoO-kPxuoHYIDxR4gR5udYF1YkCnvgEaytnsUzTA1uRP7jdUKvVl+dERfl4xAq9FCoOZvIS82eXhOw59DHXDV4KW4sy-2+LIvxuq1gFToPaiycRiT96ITmuhyC"
"SajUhW-M046DRF6DsBZTnQHPg7EdRdMhRgUFkP5SIh8UgKMugkcAZ4kOXz8wFoeJAvaVj0HwPHy4xq8QuxS7Hkuin9hgAEAVGzv3wkWKNAv4GdmqcEi87dVJ2MJIKs12eg2FZvT0eIvmYD17vGUEDZ"
"ruyQazOzAjZ3OqjF7tjUOF+Z1VmoCCIn0KxKN+tvEWQSly0ttBUubekkQp14L+bxowkUUgSUUq6gPAQHdoNcnx2jPe9MEr+JLRsDbeElMCCYoDKKvNVLHz-OosTJke1oNKEQ91W9Dky9cKyFT40yf2"
"ko3XYJ9DylzUtmcbcEaQzZ7yEcgtvhJYlQBV+k0tOfJOllx2ZsPyOLn5uZG3N2JetVkQqAbK4GXMph00aNtYKleZzSTCvz10dH+qRvZfH8Hjt6Z0A2-t6bFQR2OpXDnJEc82Wx65zKEFhINkxA9CNK"
"LmR8MKvaIK4gVpF3bGHzN0WnyQDN5ZBSWaK6BwDK053qF5B4c+OcUUGquI9j1eOkEd1KoyrLqAKQF9jTRJSyQKwZroH6vAgYYSU4mnyofxR0IuuuA0pdpH2JO1mtG0S6-fw7CD7x9bGIwXvEKH9GkA"
"HbD5biEnjZpOavDGChJPAlQ0DZyGxQOk5bIfNUwqowWzCgMZ9hmxmeHQwKZhbP03EYIhRgCklRICBMoEc2BzCtNxzHMQSmYEWRJnSqbPyi5MJrGkpCPVlUhtLOJQcHfNc5aBGcCTRAkvIkv6jlA2Uj"
"RmiDAfEuAwGVPEDBFOlWdZdxf+440HEb534iYIhCrUhw2ERkwAHQuk4hJx5YnIYqoyQsGoeUM4JCPhrmF0cfEqsBJMQw1eVt1YkTGoafypCQQ8KWqxjNgMXMrhVQPm21vfRcxkzQTeFWWnIjTAnnib"
"FPKqLM1nRlkGWqVmQ80oHU+YVzTDGwQpFLllj-t6A5OG1ti7VmkqhqRWO8mWZA5t+YFi-ZuG+IyEMIbNWHwRA43YvL5wPRIeBhuGgz1dXOAx4w2sJ2ORZoVngsYZUPhowGobfdgOQMRNBseLiuPtu6"
"Q7VDp+kHaqjXxeTqgVoGBCoGczCDarFypzB0cB9JQI3gYAilkuCkqDHtAFnzZk+gfyUmOAbD26BlU1CaI2HuaYkrln9xSF4Higl2drYlebqo6STJZJoEuiwi-BLg+BR9g39xLI60fR0yCgbdcED96F"
"dgsrmHRdTETSUZmaezhzQJihZRsNEIotAMWRf5qHvLcySIlC0o4Wg+GqIXGmR+AOalepEjUfQZMHRJ8lg+zWk5e4kang8Psyw5Lfjx+Pz05QP7i5AsIHgWFB2eyNOP9GxK+QGFA7AHgA0VRJ6sIwQM"
"lXKGAsq9Ugq2PtzmEwuDpMWKcaCWYEIHskM6hbyBYGXbM3Q+XyanK4sEZQqzxZT1GMI0qFbMov2BJlMQwZoOI8X5CE-3EWSyWEUE-GHFddTC3wAltYkJxeLB08gD28Y+sQ9N0R9FCheoqsYjljGHoF"
"R9yzIxdkcKLANTesZEUJDt4KFlaAtmIeoiQXHyUcUqkqX54LCRYwUF9adoDggt2g6lKuTYHS19vRsOtwR9zHmh7HySrXWN4gJkculP9vKkiDETi0CzsGPJBGXcppLILqm7h+dUhiFIo+xOeCsaJG64"
"lAzFhZEKgwOaowz6IOw2qoof-cUrpcGLA58EWFLgRnhV6vlUg0KjYoBAyonVyvlwahZvZIV8NlNMg4n-cc7hok01M0hx7xwJmWBgUbSAF8rpYjBUMzeRIiMNUoPRmDwNThxGbIZExYE5QxPb+Te5sF"
"+uBC4IjNLKETh5vXCfcj5dFOm-zc5U8u3claZIWpKu2nNF1cTyn-+lKQ1Xwbxm88SAmKKz+y+CgVQxY+p6Zh93B0BL4OrJgOIhXn+YAV5D9LKZjAPLbvqjbNLzekPYTzjZXjg1FdSbD8Kfog+sbyH-"
"9iBB1ImUvN3TijT5pc3SIOuhtg1olI+nNaGffgiWqA-S9X8Zw1ReTE4CGvmGXxy2NJzAwGp8suznjJtHBz2vfruOqv+5vCMq6k+X8X9cj-HcF5j-TYglKESPiFEkR49snwmFl130uJULZeItJ2p2uX"
"V5Q0cIki0HjzwHZL45oZuNKUgltVbKZxZdVJkyqguIgRILlKRvRreJOfuogrCH6qAYojE9WJJEF3qilqe1uM-xbVlc0DsGZz+oW--9iTleY2Y0IA5uELruLEV0xN5jzx88aHKsrngHiXeim8bhQBLH"
"ECkBH6mo+n-sLTHOLrxlVjL9p-jw3wUoVdSxRvxPM58f1peQEtOWlP-6lQQ2KULVcGntDCgWttj1qYjuStoarJOG27axpDPRVx83xf1XhqfqoiaerSIyhzB4Dmf-9gtRuIv4K510aAag8LX8BmsImn"
"B93YJcz0-8677jQeK2ySnxxVfhFSqj59I3aN5mc43QjEHgRiidc42-X2j8vC8QVm9iKb6rNQxIzolqR8nUeEkUGQ5ChSoA7zTPxt4UxTcS7uzn6JHD3qFYsIkcT3GYBb0EmgI2f4mUy+5cw0nA3sPL"
"N+0S4b-A4-vIUujL-EtZOEwM5XVlTgPDFlCaMgluoO-YrvCTP5PzZYVeSpExfvSHs2FVdZDAaCgz2Bov-G7z1WGKcNMODDjuf5M1wcnPJ95xEV--m0By-XqnHJwMcjRUAFM8s8VdYAA1sVAKS2pIaq"
"hCme+p0P3nHR1PMPn4dGV3vyDRUOwRrOBIuhBa6FBwpbBztBvKh1NT+-zVXyPa7sr9RjPGaqQMZYTD1Q4lURJov--17UKK+TRsBVWinAJ-V4FzgCsJPoc7v7k3H8NiP-OOS+IhWDAjacJPl4ThMLSl"
"VtBGRMoPTc43cwXm0v8FIiVjLjHjdhqv5LJB0NN8eyndNxOAzuxGzPf4JCUwnE9AcxU4nw38qgiim-iJlBDgrCIwOs7RbBKpj-7-d8oo-Cl8pG-AqxTjRz5MpBpyOZXYKa1X9556WzWHgN-Le+tAF1"
"LNLYGzzLXT0cApx3LdF--EklW7EocJw+FYFwVMcaDf7fAYKS+jttOqKnOdi+RYaKFKfoYf8hkIyXZTWAgh8ba4SkouSwRKUVxc4zqE7aShty+cXUNsaafzuC6PJ6ndr+G8RzmUYOdQBZ2WKbTHqWiq"
"wo7gll8PKY1OJ0X-27fH-R8XjF8tHkq630I1XwGSbIBt1OuAVq03BGCxHRYmdH3zS4FGLSY4ZufZ82W-aZZK2F9hYCTBX8xoFm9aXcMdQ7Ws4O3p4w0lK2F5M9oukqfM6zwbK0FdCop6D-yqCakN3y"
"W4gxpimyERsmvu2eCieNhRAYnMgAKgAcjYTIfY67ScdRU29ounLfPTCjyH2kNMeMLdql6HGUFpw3Xdx-+3UD7M6s7jxZmm4o7cOIJslcznHl8+ldAQ2FM--9j--1NVnPhP39H91hpx30kk0EzALU8w"
"0S8BgMcrJj0DCOeshVHn49xwT4reUMTprb0MXrcd4jceS4LJZXHCdLAT15fXZ5VuDomC+BxZPkLphglKfL71-lGNA5tuGheD0jngM5GMhcR-oTUGhMfwlPGJdB6uDh2lRCCoRossG5lz3ZL9B4iqAm"
"cZmFdMz+Yy1pw7rCw3--YsOdw2r2NFJJsYRusBt-EKJbyr-lP4VFCU23dSf-9tGuNUd3fkNk1kQ---YwVXvsd6svhoNTZgh2QmS6g+xEwsJlG1FruWqNJp1XVyXxF8S8FXQGaxQy3T9PA0RPhJbhP-"
"uVn--Y58erRdiT66+YpoKqUNdVWSBOw0bIWMztqciuMfZL9LU-hNtYR+MmgY5EBxPIJW-aaxB9fSiyxbBTqW6a39i+3VEPuFOFw15E3uJCfOcd5TdVnI5IuVioiMeejQEeOXlnU6vDOeRJQ0+Vyfh4"
"TKVsMtyVKp34BHfZBhDFWH-Wqi1ao+MPottstDGxLqQgiOIiku+eDDbavUZ+OOaI4e8f3EIHxNkSZieKIacpQxKmG7kxwCzCBvUWWyiGtFwPdY-aY5CFytjD6UVFujjyQ8015nFOuKxchG53yMRPG1"
"bHA0SsURQESHBwqGCxuUEyhsH8busXBc9ZH0fXsOGPGMNzV9JYA43sz9J0gYEPV1MyU0hKo1Jp7Uer9Of-wU+NP0FUjYMkBkInii5rw9flpQQeFqeVO5F0UJxCOy4xxALpBqCjcIOokHtqMiTJ5aku"
"l3+oyT43XGFAGBICs07nL057RIsSkSIPBwMAp5unUIGB4k+a7ugeTyXHKPAwPt6qryWSh0WANGAIgTCYsgELxPTpOEEjbTc6SDqCOsCVJEAAsTNZTJiDVBObgr5ES7ShZBIIFajM7PtOA2RPYp2DqC"
"-KYPf2+hP+XoLuRWBbSIZ9RAZLUZ8Ulj6STD+4x1qU2J-Z5FAwnaODH74NEjX6OBFe4mBcMuKuMGNea4oKiAMYbIMaeWKsKwiJdCYY5cyrEGF9vwsR-bc+VzB0hozAWm9YoWfvpSuUEpnS5I1uFTkY"
"Qm93X0DmqZLAABBBjvKQwylN-uK9HkTZfcbZAHyiLGdoOst82MD6BskfRAl2PtFCTjdD2JXFRxunsfu0stbwXORFJDWAxZb704YxQscUsBiIITrwwj2EQbI5juPDhu93ZEe-ht0FzExzNniFm6oDjP"
"mJujriySclZj4BxCBxU+Aks4TEXKsPGyIVmAZRjjYA2SBLt6KEXTbMIUNCJYUT0R-usCXpPL0UBIkEXhNAjs3K+zf2US6HxZ8xUV7K6ukVYonImozxdqTTiDpaAhE++cYKQ5GOi83kGC76HS5ekKKN"
"mpGNhnPlpBIS0aFIsZpVam1QWEC9tF0GrUYoj4QVGd4iRWthCrOk3BQ+utf8rq4sDNmFqcgi5IY1NVKX-QkhHuVOWVNQYE1NMwYssSzp6leKA7Wh6ToN-GQkoDTk9Y9fdHJOHbDPDkWO2Smg01qNSy"
"4l21mg4TvUWseE3Z1kEm1BS5+pLQmDcgOmBFdU4hKMz3jJgcAtWBogImFajO5O4wYQoRveEg7io6tCyA4GA7MgveTSDJKggMk+wBjEW8CDfwM3lToAxRpt3w5D0lejWt4o3XJ+Kaf-5PKuX16oR-Mw"
"th4nsXdxQQnyTvo-CkHvzkgWdUOQdFOnngsxp4bCEKXhPpJFsqKBgnUe0-jZTQZPC8qmids6Uth2jtl3xj7ojVd7iY7LM7709F3nkuA8UyJD--0ex-uwWTF0GJpMMN--oWwefW3nvPjaeyUxtouVOO"
"q--hVnpqryh8F5XgNy71+3kN9Qfc7f4IVG5hRjODNpbbT6Ram2KSCnDU16YP-lrG0omR8vtMluv-+tunwIas4HZvgWkzXbcpMB5omduryyk064watw8hg05FNzpYfI0OBdyOQTWAXBvhWnsK3wzC4b"
"FcQU-VwSOo7rJaa+5SL0qaY3lWax2Iso5yMpbz7RqgZmJXajEkLHChJUpRB6WJhiHUOhUlvCk4wEcDd41V3JPrPbx0lEYdHmLTR9bSI-gjYEqsKzYoeCaIB8bgy7sahnUB6XcwYAKEEgNGBVLyNOZF"
"4hcnxYYKS5dNBMyv0qqTkWJHES2pkc3MkLxePEI96yVFETIxqKWc7KldGOCJaHf5-CiohO84gKQYks3SzQRnDJz7kqxxRqRoDaGpbCQss1-gg+ShsgWRgS-USwntiXAjYffX+UKUSEV6Dwtyi8xj5M"
"K403YdLmYbgwGXlUSXhWYjAp2X+4wImbVaXRC3hUQC3V3ZQOFJciLaefw+qiyvRtWyZFJZJC95OC1YnXvKpgMES7uyuBkNGmPCQJyJncFyKP9hghBSq8ZFFrSA6yuiyrbk013h73AZHR9+6krLY2ma"
"8Ky-4OOtKaI7nlT4DNwV6sm+p2CG133DVrWKku2AcR7n4lRvpnnXpgrMV5iOqyo4U4vOAyH5TaYzKYnUXNF3W4gB2KwDL76L5kbZqZb+xxGa0X-2pGczITLTHn8yyLwecZFo-4vlWm28ThONIHZiJP"
"e7OqHLD9yW+ohsZU3GEemhF3zeGTZoTFGslA-+3vuh3CHYOV1+0ecdhod8hw9kE8vn9O55LwXvNlymlxicCQaVWGwcgBniOmlvLgy17mwnvv8SE2-Fl8QG0BXO9FU4tI1wE5REBdU-7M9Jx3svLbpR"
"nuB+-iaCQJj+CuBfBObo+AknQhQyTBm8BQEPQrSIIdGa5GUgNAcFjzKwuhdBxtfhrVl6o-uy0FRe0xwFrNjZEk48bG4wmTueUhpai5KCieTYrw84pzPW1EFHy1jAAcWCBEAN2aGI0oyiIOy+O1Fu0x"
"wpFkz4+XCc3ZRKgyA2JaNatS9RIh22hI9dMND7ZGCxgtSQR4TtcCQ1mQs5s1qcBb6+gPh4TczgO+PDon70bDDaiIt5ZJ+q3Jmfs2DfQZBS5kmzyCIsLPUydHsdhREsoAQBu8xkEgYrFJooKRwVzFIM"
"zZOkYcDN39xwBsvqzDBwQHtGFROm1dDhAdIgqrSJpj6sd1oHZDBZZDenwdbcrxayIamWB3uA0ZaNUWdnc2njxFboJpti6CQIlxiOFFSjWgP2UDBkFI39xL5PDIrCwtEBkoAfItobg5tlSZXZXFjVTr"
"Yg1-xIFbocBTGsTRFdToqtAvOgTa25qc0U+Dg4wYUlPU08AQDB0PTF+oz5Cqy7T1GzIRKJ9iCcRZgfqK-CfgpRBLZUqp6idS5lEn65X01SqIFsAO7IsR-rb1MwSnT8DTxamy-+Ph6coQTq67wqaPGF"
"sUAGz08wef3SHqnkcIQaY3-uN+hkuT4kIFKzKSOfMSO6QWCxYPzurxVdvFGxSkTLb4MFrYlLIpDJynDESBSxsipCeBR6gVaEj9VnsMigupEQ43C1LixjPFoQXAAY1c5Ji4J8y9DYI5nkjJ0FEjEBAm"
"lQm1gc4N46AVhYercekqO3E-qcUZnQWSC4YD4FFYJUb6Kkwncn0yLjXem5AilTq0fOXYujY0zoB6VQwyF8q1xdS+lwRSIHOSddMZ0xlbboyVMl0aICwJAGgRKkV8PMewrx7yFYW2y5QyQYQpDcl0wO"
"MTt-d3U0Yp8M-V48mNwOB4VV46KRVLkjJdRw0tNIJ0mTQR1VRiQn9JGp1EC7iNCqkHO4RQvgbuRmNUB5s+jqyZJ5OKM72jqimIj9djbKdcYaEuHFjQrSa3nrUh9Otl+px8DWEpGSY7YHZlEYo7T0xT"
"1yS3LC3XD-ezcxdUuWxYdrwsPCSowypunXeTAyAKdt6MbKqxAq3y9+xIdjQWd8QNoLdK45gjkZbP6jSJ4V5Qa+Z1AAj8hRVZ4WAUcfwSAFF6P5KVAlKohItBK-iiVvMAgO-P9eg2MIIOrkwiBSyJm+"
"EcSTRQuJFlDDHXEXKbMoLJyQxijOHHzyJjaUNeLvUURJxNJFvJsg+O1KkR6ONAyTDzorssDETdrl2eLXr4ukZWJR54ruEk09iUEYddQmaYnIw7c2YaLntogKvj9nctKzDnPV7IjKbkkYlGVNCpDI5A"
"qqYi-jKYhFbg4IZ3IP7iF4imjGkHnsqsAmykRraHGE3MpRl1edhLZAlZDRKEbYqljanNN2cll42oiBoCzkokf10ui0P7cUz5JM4Xj0y1KFrxsTYo5n40wPgLcLTEow4qz2ScNO2jYrtOSV2NZm4ZgV"
"gcIoCuSQWokZJGB8J3NSVgmTF86Y6+7x1mukMlB7EbUVUqMFNuwVvZj6zl76gFqY6WJrr3Fk0hbgJCNnAMp6fgkcOyOEEqIllWUQ5tBgJSNF00gUKilWlNMO51SpRSsqfhIWxJquYVDzgmoKlaBT5u"
"vNCmjsSBX6qPIpTmLgWk0COyLHEpyqPvQqLV8hUYjOL9NOJ-K6wOpt0pxoVjZvAjGRNUzM+vqEGKzdSimMJMSw1ck6Fk16Mtjhhyv2qVdRX3I55tOjWZJzEsvbS8IS900DVlIhWSF+AyFYqcrYXMfA"
"TF3OI90GPCsgDgifsX0zVPB3BCEZpJwgyKhWGS+4x6pTskElNZ+soGHWxPkjupvttouVmGuPHa4XkqURg35qON5oynxCDQG1O9PjOhLrsClX6kn4QEyBMOYQIyG6D17Tx1OhKGfPJy-bsahwwtsIPK"
"lWurOwQEMnpAeuxAyjiEpsBFfjaNCB9lBlNqycc3OsuYq5RGwQWwc4CAGvjKwpwCHGn0keRp-5qR5BW5-jAmoAkkJoO9JwQhaApxEjG8Cws7mopBLdDt-1vQlb4dBDODLkfG2qhzYsLdFAs-OjhbGO"
"Jwxhkg2zE6e3WC5QmfGLiWI2CxVUVaJKP3mgSgjRxWIjCMKK1FFJQHD+MJAJHinwmSqrefqqmbkcitMsEjYJFaCyNmUQ5MSgCzJIIjR56qzgyntehuerw2cmoLStoNQBpNr7+A912AFlBheVaY5lkr"
"JaxKQzg2Eo+Km8Db5LL8Q1iyFD7oVEGuv-EaMAkOfI-2E7LWbm60NDXecUQcpAEh2Od9vTeSwvL+7XDWWRDEB0eLAMqbfLMt0UdzCvNf-T03rMRquKyUVIfJYeBG7+MuNztJIP-15pVicLTcVt7Mul"
"5clxxOehgzaJleYlZGTPeTAw57KZ-jP1KL4j0gOK3mGT2QCE6eY63L-86aXWU9kKRt+qf5Y3jMm3puA3jOQJrcUW9nk06X3mC85wlk9Ggfz8hAltKBDCP4c2LeRry2E4cLvwb2K0vDY53VG4r9Jck+"
"MPfBbb-FRpnbEYBld8t10Pxf2nCdrjcuKbRkD7LoIi6Y-GfUzn12OD22AaCyGwu4GiAmWUrCTYjE7ifn8yiJeYc-6WG5nwzt5zVZxrk3fKeHa5N1PqdJCUOq3zd1ARzY9acLzd3553zuhJM-vaeFFY"
"+hJAqamrnn0nHVHnLOeyeU9xiEfOYp0Nm1YKN48uoztJPd1-4NPedz+9g8xq+BmCttsuobzjPUwlDlstzaaGZetVZNKoN+9-f737aIHv8Bos9U30H5-84uiPU9dWxxd3ssksFZ4Pw3b6ykHab9nBGp"
"1wG8rGqFPIZjJaDql8oL8aLX1WY3qqqeBOqdUguAWvzATzpev52LzGL1lbhJCHkfgz3ZXGMXS9c5to63qkFtn+pz3B2J8xOYyT85sN+ocZSfia5vClwViJbVJxh2mvZEwBWwIjNhFDf4VCyrR688OD"
"m3OgxihXLIcgrEhN5AdZ+WgjZ8D0uPSN7qVIfS0kaGKwQJnvI7el+rx8DEoiegIYMrIueDkEnEGiWCKkMtr4djWfVbCNYqD4mWQIYReS4kfVOIYdrHioKBm4bKkC3i6Y+rM6y4sNKPCZJ-KxZYTxRF"
"SrDL18AkyE+9Vo+7JhMb9Qh1oP5tNwUSL1nFVh635MJ1NSeDOaGFQgsIdm4XNXhhC4I-ZWrrdQ5Q9YhSKcfowtlQoNFUaNzZQRCC-KhKFk8mJSB2JwuJp9UjS7FC8asxAz4MMUZSOiwJhTiVPpiQVo"
"9xOLyrzsdZaufEoDTpcGGzop3p+jXaKBc+PVyFBLsd606AUvQFdK-uKHJ6I1wF9GDeODM5auQ5sVm1KQ616ernglgYUz-jQYTUZZnd+hiK8LX9xQFqJR6-s1yZVG1gAszP4qRiZKUlQItH0ii2NHli"
"cSqHkW5AN6qk4SqnjAOeoVvmS410RwoX5eZDvJSJrSqeQwSPATJkA4RTEXbB9ocY+bLKDDYOYxKGR4M6j7nyx0PonbIZXDVCl8vvRCAkciM9sDQGBUsUb7A6Gi2URGZKlldH0zixNG0kNEQeFYREJA"
"0txHBwH+ynUSUTZhiRDmSkcIYK5vJMoHoAynJxGFM0DWxwRHNNHro2ChUOkeQwgNrKIoGdNlEsnKfA0RICDuBPgxJGGPzsNrvGVC49+fwSnRysvXTleyj9mW5aF4jQ5sBQgu0M5jJI-rtVlIJV6hgv"
"oAHP1x5Iw8JpLgd9N+UNQ+vS5Cv1lN-X18V54C1NOpYghLNIBlbIBzaOiOO1kd08wPOe8wzSYro2D6YcY1ezRe1i8Z7mH-86VeYOJm8d4smjmpBN0fwsRjHc9gIeQnXi2iybPAxu6ZW-6NX8BLUl23"
"8giiz-1lNxhF3uMFV75shsPn6Kl8gjOwNd5TKZbrdNKHbYxscmwmestvBdMAR0g0wIgmmsLqMMr41fhBlH2SUb--N8IGPpZNnnIPtjCw9Jb3jivtvEGFgP4hLRCY6a6a28bM8EjwmvIcTMD9ZMf1uU"
"Z-SuSOm4jcS4b+L6S0lXqqUpsyXp-+wCriu8b9aEx-f6LBbSu4-6bLarXDWaBHYLs7UIiCj9xqM2r9Z+iRYGyF3x-4HKe3IU37JTufijOARQmMLNKCgofibTPMIrJcFQ4AdfdoQvMwqrifdD8rmeJm"
"Tp7UfP0n+-bQHKv4GC9HIjCAA7T-ahoqseeCd1RBt6+k8-Yk+tw2Y6v92N5TdVBThHxzxRL5hBxWpvsRhmFBosF3cpGNeC5OJt5z2nrq7u7gl3-JQ2n0JwV7S+Zz2eeZsiIeogOOtZznK79DksETuw"
"eujG+CFKqvJqMZMyBC4RN--DY6L6TLwQpx+qOXzcHgL7vEEZzjGOO0kElK-BKtPDMfg6knvPtqa2Mf-9f7QU7RcSwwDn55px47TFemga8FNBeqLYSy1-nFFRxWJ9NIjM9T8fNNCKT91VZiL9J84wIS"
"BnSWXOXvCiE3-DUL4lFQEYY+UfUOkLOKCm5ZRAYrlL2WYouafYrtraKdxiSqK8etgLOcBLv-+xhCuneudpnfQuzu+Ke1NavtFAfOejbS+TFem8CHmdjQXkL+vz-TIIaTQvhBR7nF3RTWs1WKI+Gv2l"
"5lt9W6gGKreG+e0TiLxj3h9ZfFexwS-+JvJya5ZgMetBQuGDUn-7L7aEf0WC8nnaSCYxHJAKnK7cJivyuuR0BDHwmPmPrjTIMS8xINDc8R--MuAmG57M3zxoa7M9y0c5YM5m3KLvOw1x4gdmAUcbKe"
"jLVMb5vOk2K2sYtdO2k8JjDpjofdWWGwFLwxZrmPN9+6bGhPIYg2b573VQmYCnUFxGI08LCSmH2MMKvv-98HgIt+xqO0lr5tTZqkIX-Ecbi9hiN5kIaukfSPuBJeFXTEVsMy9-+zIGuDjUHBdzAkmP"
"BcqCA--87QVojyCLOXo-i8xpV8nT2XFVH7ltwHwWRyksGOnKvLYriIwkXQQ1loDt9MvLPcMdBM9J4q88nB0UtV4BNqePbM-ur6x5rVKZq7HwBz4z43AT3ko6paDfK8OBUBBuNOt0sDL5AeOxKIH0cU"
"ap+qipImT6KIdRJUB4SgwVH4JuUXOAjh9uCMDPNDwZnsPoN9NbXYX8s320MWkoYYrDIRZ5fvtGHKaKn6arpLyP+0bXELj+Qgtb0k5-b8eODBfhrCJy+m9Z-85hXkMBOYqdz9rYPvG8uGMzkYAkgEvk"
"gzCuRY6alKimZ2X7MR7jnmWAtiwbqv-CxZja55Va3WGkv+HSUHR5T3e2zaf4BHhpdJMFyPdD+P8GBi4gz8x1IAu3x0gs-a-JfNeSpLmouBlMKUgvRWrwFYC0yRMdBkZHYN4DE5jXSlpZ7gxY7w5pfJ"
"lw3ZSGe12GHzjdaYWMhtegyim55Kqy8ZQVJhxBDmM7vQuWw8XUwhKQR-ahd1kO6-gMjmCkFs8gy6rehO14CJJMANEIJ6yEp-cMfrpmR+WwGy-C--vBYQXqjkRZDgYfBp1-JQOKako1J8TxxSmoPQ-L"
"UUt0jOMWqcUM8+IcpD9jsDr-McdHSUck445WRudmXFRx5lMO+ZUERh8PMRzyUmiPoOgzGUZ7RvnvadJHMGGCtEGTVoN7BzmZwinHf+NF1WFW4bx2RzbvAnMpET5KErA7AhDk32T5T8KPt9VANNr-En"
"fsuoqHYaiEuHRbfcsFSYmMsFDfSdYM8EDvCWI8TxUNhM5m2Fcjz1f6-2ODO+YAdJVWSuqFkis9KT6dNFTELZVXg4vILa6A9B-wYen18XhsHjM5pdhrQs2ByB6QPiIptNbMpndVpIIVwmLMqIacsjfv"
"K45unJkFLx7jGiOetyCtGwkzIlOVhmclQQBFsBhsweQNfhAmjDYbCFHWIQlWLDYVDyVoDcPLF9S4vilGR2O1SABIh5eLqo2SmYgKICzOhiwYcFovCjoPaloNbGZ+fsCKFqAsA7JuBZU8YRAJBiNkCI"
"CdXefHU5Fadg3soWPZeFHitURtKj59dqYGmezqSpGQLHQ9OhKJRYa3kMUI37qahxqrRKtZ8vKtSbhFymDSE+S5NLsQNByzLdFSbIkUKJ3J+mFOBHKKIcYG+b5iM40nIEMUp9Ao8JdZRgY6MEk4uDlM"
"ZQqTEJbo8hqFsAhPAYiVQ6JlIVhUCUXmkBZ4ILwWErQUie8LAXCGwECpp-byGMrkQHga1IkhC2FzO3Semyi3j5S2DgphbIVjDhWG6Jf-8vd4fLT8CRqudZAKTCdX9ASivMbmi+DC3GC5kxI-8JMoNU"
"V-9D6bQCn0ZpeY32ig9-LygoHrRi4InQurci0gjlIk5jDemvuUyOUZvu+sM57iOnPX5qpp12nHzDfbfd8F-9qgC6UBguQ4N7JTZ96qIYTuaWYgIJh6dxMpu5M8DmrBZQ-zK79twFJX6ymOw1lJ4DtK"
"HWurae4rVv+M8brMDw0DqOX1VVwkcnoMJo9Eu6Xr2974aa5TZdJB56LQK3jiYw6ykiaHIYQ-egy8FHVRlT6e5iM9W00tQaQ3HwAHwglocBSEROYWkkueek8R2leKoei0EQzEQFvlGFvdiJ47cbpLJ-"
"h18Ns7vMW1MBZGWYBrY5De9zA+F-1Nopg7qX+yir7sGuMGJcAR7uUU4JV4rXc0x-Eegi5EmyznoarxH7X42aM7FXKNc4vXkfcuzk0BLOoacmb6K1dAZ47hMl03qo5Qu8hI9yO069u8iJUL+3yAqrLY"
"DcdvC5QCA23V-gXGMbYJZA6xlOdqa0-Jm+H2TCm-K871TGupXVxmgJP6SP1kyOqOIWMMkLRym0oeUyajEpAfDHfE2wrZwRDi690v-YarnM5pBUANSIL6Ww1bCIh87x9xAZnmn4nQfowg4jzvweKocQ"
"SltEx0jYnWf97LOEHoAtoepQ3fTcpZ1Sesm1Id5c4igv6NzYxyMusB5Eho999Ul9Fw0wWGaFIk3nYChMs+StTLxrX48pDzQl6gYuVgX82QUaRBEdUI3CC7lVGyYL0DQA9ETCKEKoueYX29ylaTYwqX"
"sBuUr0ABBpwncDoEMNp01LAMhCWMzDCIVnTgBxi1K05Rb2aF6xBqIt-mc3NvLR6BCc9Q1o2TnCkmISiSFjc6VHhdO01GkZqjetrCZj3F++5wguB1HzKYLQFsydEP7bDNAgEuhwCbm0ClpzFiEeZ0wC"
"zIuM2gdztAJpCujEb4BCpTApoTqooWMdkpFbXVj9-UaPUpY3iU6jRIcNQ0EwGVkEKRaEUSw9l8qHwKyFqgWInZDheJEYekgBSAOqGq4TXIoB6puQcTamzBPPzvOcR5rjo+1iiLSzs4A9bkIEuUTlc0"
"96WTJ5nTd9jJDO+6EWG8yfDL52OL82swcoaosl66f9p8AnSxyrFVWe-4Xb48yc5nrfJT7Sld9JSY0jXOKZBKDoLFNq3WAOI4bvrxFgMl2nzySRNc+cAMeMPWP-78aW-Rk8xMdjMuncs0-Lm07DTFOQ"
"mtVg8frXOXnUW1snPefk-R7y8kliaauKAHx2x10qT8BymIqBcyPfoWOedotvedFzHRoaCP9fyGc5nZqAv57GQWW4aajJlYq4h1zITOYMn8yE0QfgYybUqkppy30exwWHDD5RTU4jBpOA--qZ6EKe4i"
"oJxBL-UADzbjItVyE2k3bDYOFv41iMD9DY+K8t7LwzumXF2Goz3m3xghwocVKyvORfd00f0uGrFC6v+KxFxyF38MlA6g1zMUXYJPlMNxxfsvMNc3SCZZRkFFa9tOZ5X70+p7aCPUWI-FwEVwziEA13"
"DWlE1rMjoPGcdAbK8lhmMI60x5EeyXwFJBf-4cUM-o36LmuVo3wPeZrWm18A8O8gIy1au2Of0tKhiXW0uP0Pu-otls4xNLCpQoqW45WTy2iNYCyk9FpOiN5oyS3OCjNEua1xHq76Je4uOB-4fDc-po"
"QHJDxKrjFzyPQSi7e94MLmJ5mRGEjlHkePF4RDToKahDXHKzvSb6aCQvMSEQkwjPoq7n30kRhOWJiBASCLDALB73co-DcBXKZWiQj+Cpit0mMUSw4FiDuYqbnAnNXxkbzFxR-ZLK7aa-vBrvKVHr-E"
"+JREtJmuQx992BqLPa64aZgvY7WQsfZ-RzQcRUiwlTMyUNMRVAChKyCojOS9bxHMcpOaK4xWS-AfauUXQ1chY8ZgiH+rQguXsIqo0L0Uh2m4ypzBnM0iaILBRDSIRDXxuLw0p9R+t-4n6DkshP6iGz"
"nVHK7pd5A5fqpIO47wDxGCvonfPYK1l5rgFRdwrwNNDb-Rj6z+UjrS2lhtodIVnPSzXIoIz8mkrhlfe1BHrzjMlMpdSlulLZuvhvnzP4FfqtF7yPA6SGmiySg9t7G3xusGD5YbXVgb4aIukTNctzf+"
"C+aqNV01tEOz+2P46GjmTo+IF+AzO6yNuVJN9JMz9l8j8Fc33oCkwhzeAnOTgIVMFqMMXUvuoh86sqMctkHmLxcZK-D-Mkz45ypfBJMO8dyUAu3XSQnZV9oL2nuuIDcA0qKaax+hdepVqg0oW0X-yo"
"CY+HCuoDV0eEX0HJY0kDzc5CHirTm4i1a5c5l38pgj36cf+o5i8+DZ3WwvHQmo6zKsOmzSGAFOfGdNOcdmAWY7WQtMhHM9Ex6WqYQ+HYdV8k2us4Ad5A2KMcFWBOdcclkCXHSRHg4bcyInlPw8jh+X"
"ucVbgaOeoJUl+3AZaomBQCqZUQmvudVjirO+x7pBM3mAM9RYGpxjNDYhPWbzBPBfARgyedSV0B1sQxkBoCxoNrrTusi3QPO44v9gVyXnsDXWuJwyjp1Ces9uY0wOL8luloiG2Wk4S8SUM7pHvd+FHD"
"xtjLQGOftL4ViMU4uOUnNxjcMInvbfBTnUXV19N0V2KiN+UbejxAXlv-+hUpexO8pccSRN1chxgoodVnlHzNewibpqf19nR7TRYL-9H+5JfsuStA3mJh31Ek-U5jwKmErsI01GUkvWfKXHJZu6tdIe"
"21F7Gu7YtVYDxvTofsvxzxhpKoVmjHuwP-MXGEbxnaMMvfYBzCwWONptAUAX9bm8hOyorMPMPicGUz1JfMAVBKUnYl2XwhYYbrP7U8YV4Bkq+UjhMEw1zw5nxVJxmsCbxiOhBWCuDiVILXfpz2B01v"
"wb3c-B3UaOzX3PzgvWeeRcJ485mtFxYqV0xn2mopvTem2TsG87Cguq7x16xwzfZ-pQ4UpYizEqhOLAkxZMAXOVWagZYFDem5LnuMy1Br9xcro73KqOQ3HucR-9KYC-6chYbLrUecJylFkikT-ClsNA"
"clRdnKS43XrxZWSywT92z-SYjGTpeQkDlJJwmkaj8JxybwjFj76AOpdIgvMPlozxmcrZQ5A3xjV6ED234Ky6jEaQnhiRQJ2koQzJgHiOX0GAjdLWJmaJOQD8Tc0WSu2xam5iD6n34mQzlAmArF1Elb"
"aHw2JD4y80842oqRcwuLjsaJgQfwMh12W7xWNKSAoZ62Din1S2wZATT6HbW-Slu7q2Ra+wi-55-kvaILI9sXgrg6AVROlWc+CN-KeaV4tTmN0dbAP05Wyo7HgUiJxa4OmONzUFFNlCCgtsBjMTBAtJ"
"8fmHk4wURvhNjNqLkB+xHWn8J4H-Cybb8+GJWHS624ipKe+j-pwOMdTEmJ745Pb8XZ6sn69Aw578-3n4KeySSGzUJLk-LHcxD+d10BuNkyN2kNis-zSc14UKa7gvW0g38q+63X5mkEfw2a8Jz0dACw"
"TIrKSg+ZgMik7M9mF0jlMC9MhAISv8b-k8Fd9wMoLa1reqX5Du1zx54wDROHhTvINYO2yfOUOG72iqNc+anWGpOPSc1eeysyfMUBg1mUNMOzdBwebJQDfGa-1eg8rs+m46Qmk-zTvReQrBjyRxWCx8"
"ghWOpHlL5P8J6zF8rZbjKUEe18OGjcz1-alO7nq-dzWxfj4R525CeeCo5xftBllnJ4lyFIggvIRq8J4nCv2PDeun--rZwZ8GM4oty5+qLxXRZfW1+eqDhBbdQ77mTOfbyvz+O2mI-M1vivSYRhW6im"
"tCcEWzniyHmp7XXWELd1ORF7soE-2c7EeEC-8LZB-5VYd1cy3SfmrRF0ERULQk4ZwF0wxsRla7wMNhGeD5C+yQC2TGTPvbXCNdQkzEHFh+sb8xMgyyjyzaGcWKTstACkp4zlqbEQJTFfojSGRYNQal"
"xxnlPZYYqEy0qb3qmoQffjal8M0EbyExz5KtL+y6y6upP2hHlPVK6YQGimmxrkucQLtt5rG-aeejZ+S8ZbWWtw+vDKzvc+FWipyryvmsBizrqaunm8wlBKEreSO4TwUlnumwmQssd-zrOE5MCYAxX8"
"tvf78bBfv0oXmO-z98U1Gi6+cox3GYzIP85D3e38zoyVvkMUen-yJ7zklgstbujh49vImu3--s-DYjosc2jfbd0Ue5xaK7nEcV0mUW4bV-C67YeN08cG-IT1H0UNQOmKxhGVlVizWJuPx7KiJR57QY"
"9ptE0T2-hdbcduKbHS2fz4MZ4oW8mgPxktHPCJfbSTXwG0mzRbBbFq4+GSYirZbNfNqPTYLz1UfksAMLP2PamPTxHKwQL7NvNav7VVT32c8Jh1RX5jDwngHk4iPYbyfUyEPdFjOyxUT5T0iNOm7SGX"
"VTrEg2GbzP0fuqe2O37gj3KCw6Z1gqvJdhCYzAxWhsO+TWXNS1Ul23K0pL5GzFm6j8pq--+xfMevN1nzGzlbQEsqENT5nfSADbRXRGx+po8-ucXBQ3Je2-M4r5brCXKcDKehiiWMiswBN7qox2s3kr"
"5bs9Zd6JAu0MlsNUmdXR35mMotjsZpx4aY8vxmlgJIYVHOmXwknBY45C0yYrDz2Q17KHGI832szWRs0cTT+xxu+vdkivHTTNSE0ivS-jJwfTCGNNtlGqyAHSMmlOwfUd-1nsOE5K8K31wXL8TPXBwW"
"0QJjemneiwfJxhr4fjhHiZzK-OE47ySr2yDlcpyHqZ3SxwNJwWwk+q74dd13sNA2RI7HFZKR+v92afEbNMlcQKiKlnQS0rLqSw0XJe1lvIXFtlrhwo9N-2PkYbZqqrgbLvh-+TYLOTliu0z8-xqKiw"
"mzYTGYzBcxD6YrOKTkuxkISS46m-M8l+YzEkfbXE52Ucq0PJcPW5jObDMc4buuU6RdliU1yIrIcISqp6V7OWa8XyoZF2R7wfDKprHPihqTyROtBlVs-koafhYo76Gm-Wg4vR9vCXUvQCv-+to8vRyD"
"-wF13g8ZuHmGgiM50n0dLcKKWSDGIC8L9IUcZxoHr+PU-PCOSiGWAmkOORZKutK1Y9KJe84XAOfWmA2X03DUGK4X5J1dfAU0oXQ4Sw5GGkZhfQcNiJHYcpByq7wneCwkXazgSx1vztQZptGlLjwiCq"
"SWwiD8Vy1JUY3KD9B6CkjohhcXG08vvwfChVwHpPjMp-+zGNvalMN5ba426gQuc4sTFZCwdcUzsCNtp0Xc0c64faTO-pYH89qrzN4GyxT+kAA+cVuVmI1kE6Z+I1VV2uuOYbhVkBoJASwseNxivh9i"
"sMfgAHJdAesrRi6JNqaY96enMVc5jSC4lxZ3cpqvgR-D8rxN4vlGL9BvbdAfzCjTND14mtnHC6v+M8NYvshxqodIQ2EH-jsFOMWA7Li4LznVdByyXkgA9rPZqyBcXKUsARjs7nMf2JQ2JmKrAYSb+k"
"UaD3FtxgCRbQHKniuc8DKaihkek5aBYxnqILBIF9qFMO-E+5ROt1Sv5ECNXQCqwSYjDdlLZ6zgiuO998NkvKXEhnsh0uRabHFVXB7jzmo-40mQ-fqdFsuhg+uDzV5EwDtFHTWt-5mfm6CFOY1L16eM"
"WbX9mD-WcNhNtpr5Vy9oeqMRzczpsVdbjYE-IeUfZLeBr7eyGSzkQjyn-+319FvPg86S4T3wKTzxAtXGuxQYhJy0emttd9P4rXDhozol7QMVB4-QosIlFsMQmr+jqD+KwVUkIXEpZb2FoPoHxt8k--"
"KzUPHU2CafWGhdWweK1rLvsl13XM9AIfSyvVXQvmVRtd9KDzeO2vp3Gj5flHXLY7q-hg2u+ifeG8rT0Ga37Jz8gPlN4eQeA4JChkPphIymz1miIFaf8yqQcBOu5AO1UQkZSPIqW6C43l-TCID1xLVb"
"zGZJ9yGtgbLqWKQt1n3WS--fnmv503OeI7VbQLWkpt0hEOSwlxiLyHkCMJnZnDwk5jsb+tGfotxeWyeaZMpikluUiy6jYMuqEEPSYLVSvBEaqtxmH6qcOzEDg8hiO10cDafEWXCWGeh8gSNHN1EOKM"
"w7qq3mtQ3428KOVUMICbHNvsVFmx4aiF8DiifHYa8killXXzQPp-30rN5jKZusR3mMoJLdYhTKMAmfTl+s2GafMbgcoLGrjNNqVtmRIU1b5DS78jm8-oCV3jEvwmh5D4zIlGHheQsuthrfMHGOg99L"
"-Yc0vsY7ygBTmLb8+pdu9H0sMMtr8nkjiWSVEHVAS1W3UYT5eClc8OlHWsfQjDXTKkfrZzbmMV8kl--sx0lq1uT7bqaW6iN9hG38LsvWDsQnPYb2Mhm19DG9ui3wnwX5Wo9NGSUFUXz4KsRn9R0-Tp"
"oZcguBMHlpy-6g6M4vLwW01+DxRH--n5hF-4nFqkv6DPcNsn7osWYUo+49Rw7JYUjxO8c5meEeFl6cgYzvhwF4t4Yfg4JvO1w3GTeWiJDoi+AhpzBeEhXuFhEOI93ioCGru4kHC9nRG3GcRguih0+w"
"gyGoYsaghbzX4tmDpGeWa8PeaGQ7SqbY5z8sW5jyAfhlzToLLjY5n7Bpym8y0z8J2031Oo8kGTs9J6uO0NTve1hUanCoLK1EInFVyM4-ymGoOI8TEC5bNWFDy1VOV3IFBo7+nnKxr1ngMP--LsZ7yp"
"MFkOvjaA9nNMhg4juhOOqEVp+lUdSZk-v4+gxC7jfxv-6vvpG0gN9cErhnVPOSyIDgshXGFDDMWhOpxEkk8bqb73RavwS-2PVYP9rmWwP81SOuONJBgxpNqqjnONgMvwXw8BuhCeowQEFs1A9-9rOX"
"DWsMmwMD+jSFdRk8dAKuuiJqMCuu4mgJSqp5at2yKSmPoEw58xMrSoOo2nikRGaoyFkuFUxZSO5c8ZfQOIl9PBVtPgvjou2gfVLec8xp+GKBMkR5GMqcIYL6akZ-Od8zDsPbJA5yJ2ZZOm9Ly4Nopm"
"QXhCJkcsw0oXI23g6Sao5AvptxXHfAV2aWb7-qe5jtzGFgG09Ah-bh47zKM9puTajzmMVFCojmqTQZYRYerK05DY87C550YMfb-3emLVk1vr42fLWgTJSsmOzEc4KYlZxBjE5ydkfF-I9NyUB7u8j-"
"G8FpP-o8LYG-PTxuwtJRoGYA46o5Dy6LExHt1u2qcGa0G1B6ogE4XuR11VmDn5NTp+3PFrC0xhpp0UZLSi8xjIbzK+ybx0-tCT4h6COSxrF3PM-JeC5z0HoimOaEZ3lKjEnNKw6U8hB1ugwPpV3Ijq"
"7ns-CN-bQ2u8pjIy0G6wZ38YzgiHgNJaD-gO+dnH3jHOUyQHdlUEb0-u2xvFCyFYB4WElsVKQCC2xTqiyKzW1nGOvibaKzhBiGyKb5l1eM7K6c--UlKD+pfyvUdCxCjOE4Ag3g-XHOY2xbFc+Uy+t4"
"W14fPJMoG+--x-yQYPLcxUEvaso7ebSFN-x-JTSpZa7YZqsXfNAnX0OiwDjyNVK5+25L-udWoKaKm9Lygs7inzIDo5T13MsmH-e37-NeHlTmy7ktIIY3Y-A8RYDjIv+3ZgMuRD7jx28YNOcRzEAsf9"
"pQeT6XHXMNf0CrXBe+njFU6C94KNYdVJIXCc2AwUPGY02MyGSGpgfkiHAKnmpSXaaGSqDwQ50orWs2ZV8MBXB+u5-MToACpU+HtmrwJAzbLgQukgNL2IeN8xzfPjqjv545SVfQEZ2UAdWkxUuMzOxX"
"uNVB0oseRIkKWj5vW0K1uxgsx6dRr6uNE0bLikWtpKTBDIjiZIrYsJRoDQ1ixoCeZrI0vmRwgWLdVLgiEuHmcPS3ElaAG0UlOqk8SeFi-B7BNKJHZ8RCtJ2OSSSBIi09zmQSa3zkkQ9CAvodaaEaBF"
"BYeoakxYaGVL8p2Mzl0PMZRUpGlIxGwzerxx4R0YF5bG4-N4uJrDw9EgxFBx2QDZCtSP8jcYQnpDa4G0CG8odFTHmD3nO4v4Ky6DjpjGR0Tll3WW2OhZbCpIHjMfos-4Mlo5-LeoyN9p-glHKeoRV4"
"YTkrDlYCrlDdhwyZHvOEg3Db4pQGwT-P4q-gen5GEX-h7VBGKmcdJZKoGPNljLLdYtIpwHKYj0+MM0UcrtfEnubOAQei8Zsv-CnJb26HB8528XKKN1x2VNqvBSmi1lRcfJxmLD6et4HDRMtsfwKP8x"
"FUF52UwNlYaOeeOrQfN6R4hum+qy2GJboO+0PmYjBWC2IH6+67T-K49MLxkHveoqjmYDJkjeCxnn1mOpORC+KX522ps6+wXoROb6HJXzmEFL4qj3qgThLbZQCLYF7AU183ivFeHqb7IwSfEUWgq-UQ"
"Re+YzAz473HbdEVG5oMAQX2OrIiHYaVsrmMjRcL1ImBc2VooyFP9MT0nqAFWHgcpRcjIQug5nlOIw0n3m6qRCD3U-gMQx0MUrd+P6lYBmLsXklqdVLVldcFNZrpDZZ+wT1XovvonTNMREYSvWktvpI"
"at1HHXH-aoJTLp4Bl0omiR76cixrXjJrfBx8ts6SVE4HD5fPAoz+n-FzH6Zxcc1+MlpFyUWRGq4Xb--9jwR1ZuBAz0XitTyAaG4XA3GqlCuA-r9bkuq-3dObw3wAkjrmRbMCL9RpK7hMKiyT74Pqus"
"k+BnuqbheAUi9jx+YvplsikJxvt+OJ6RRwzpRigFth4h17iQ7sRYf-J02Z1V9pBXiGxR+xsr3+Q6zcd14YLliIR8U6LHb-Dtpll8jqt3hs-4+GjYnOXGCwnU-CQW4+aCnoETw1RzqaH9gd-KcNinfq"
"uMi0MB+ODLtYyyah+X5f2ZEQ4sVFtO4VdAXlYcUYTsprAYdwXpO8+B5DVYiutNFlcea6GqhEPHQmm-+nJQ3mWazrOzW8AGhppqboe+PbCW4yg8DOR4Xk5tUYpsp+b-Nnfx0taLqqemtI6WXGaP-o8X"
"ujPQJGsNqslY66GfYFWo0mAt74XocloPwOnELfAVA7QRyPNHhwS2mtZs1g50N3m0Z6-kIvFrOjFmp-Q8FimqQClaI9P9aPjsRwEcYwi6+OCcb8oyHdhkuDjksxVZRdz0pnUzu6PgMLolgbEiHpBUdk"
"dSzw+CztIdxorOorBmOnkdJK5MADr0a5Yb0jfA7kB0v0hmm6cykYWRRDCh3l1qKXVAxxMgxnZOSlrSR6XHRsqkUHc19jFm5qRkJ+aIU+NUYt5I3xa1yY5kyc3HDgTrYhdYc2olgyhU8ldGj7mFs9st"
"bS6ACcLT3z3AsCMiGCuUiYzKUqNbGiBibIpkHEYdoRBIAAfnEyXzQoFrNj5cYuEgFi04NKAISmiFQvX7zOI5kYS4BPIY0tK9TES3j0UmmHYwQGgoKQVMfMizkcsmRRgMrUFpMQjJeo6cMkFDsZwyFs"
"iDTSIBXZ4wMMBlclpGpBm0HDtGKp4XUaLCiecFos6LUkwaAAqQ5gH5Oe16cWyForArH8inDMuBDWVWcpCZUQnCXVSm7+uwD87fIUw6ZOzrRHbPpUQ2x0jp07pgqyQiOKeyYcE7CnYoEKGK1LF1ALaf"
"v+h-xEHBWkYKAMZOFRQ+HtwjEpw4EeHlgvTCgQxdcbhRyuRrr5Rf6FNkDCtGJfzk5ROZjJY7ZaRJxw-EiWw5nSGJ+DGBUoIsSrVnn5nSItUAzivad2ZoARK0OGCVOviJKMrQZY+HUROl4HpQu5xQfE"
"LjGw2cTJRgTNxt0GfA42VD2yQZGr1cjbEtKT7jM+pGflyl8HWzC3DtTPAc8QgAPEIX-cRJog7YWH4NEffZgMPWK0hiRH4-Tia2O1acBo-IoG6FsMQoESYs2KjG4VC-fcaqEUxYyNYmBEp8scnODBdb"
"lsSGXxlOlPEQEtVliUnbgh4xGYdpBVy6dAulPVPNpKyFbS2Uw-4ZTCNALcuBhQgO5qUGar02vqYK8PLjjjEKlSAMIQEPF3w2PQB5CV+PR4iJVl8hSxRP7jRzbE1g6A7VhyT+7gKF+ni67FLuZsASrG"
"AgDNlglUcNCiY0U-ZQjPVMzwRyPkjhtJyhoggVZnB4SVqrOM4sIFrbcTJC2DidiEGuZDQt67Oa8nMEDZmr4fg0QVaGwGm0PhNXIsQHikpM9UgVKyUYi0MOwKOR2zmUpHhGlDqDMbuMt2CkSMdKo1jL"
"0PCxMLHxEvHKciGkAzIiTZhVC90UBh8iJWGPU1XHOUPNU69PFsai9AkCOmYJDBoGkIk5nA6PS82GfNwK6+mzb9-iaIP6hHZNk0ArVKF8QxeakVnXEcETLMf7pdh0ZBMKABRaIqWanD7-b7K1h6EaMU"
"EIikqfmxoKEyEIionUFWp8EpyVJVRaiSJGhyphGNuS4AXLLij9jJnTGyuS2LCUVaNmASGGEy1JQkiEjK0JKZSEZjCTWuD1aJt59hyIyAEODR6uqp1TDaeXMr-srwnxRmAqxerRR4sZtXhchnTVGyyF"
"L2BxwKmNnUk3UFy93hyZzpORh+KNSVqoNmnoaKLPFH+hkQlHAnHw1bqfORxogMCNE9Ya6GTC9koUaTESdIpoLTYk2SKCbGeC7EOEMijBG3MxlMnLVn0VNxhstxYSiT8ljUOyhmDnFOmY4iuSO+UP3m"
"Kn97bvRXteM8oB4tsDJ1aNCcEeLqBz+LFfS4NGDfSKgBo4FnxUXOQBWaCsG-8J1EvGEdjWB0RVyZsKnIfHHj6yCEUBBL7KKdAp-+HsjQ7VL+4wFRuMALD2pURc9fH0K+p2Mk2bj8ERHIKUxFsyiKS5"
"uBmKktjGo4u7lkqPnjTt7iXDiRcB6AYTNuAJxO7FkbTF5EIpz8SRjMolE4kNq1JpcAdqYcMwDbZkJYjcw5uzAD4rZoMKuiEGvrY8BenhGMGpPAEzjsVPBOJGW6h6PPbWoNDzSA3fYEQx0IDYEzJRIf"
"Sg1ZDaiS6sVcLhbMUrAGwDFIT8KSETKHLU74L47cDKuRooZB4hhydjhcPFaM7mCjqERhEn4K5x97jUECnZ71IPlWiHnMoEJvy9BQ6ZiSKELyUe1KrIoMCZAeQA4XrWYZuN9p23AjN6Z0QxZg8ajywv"
"GjhHt9HjZTKnfApoPfe4OKN1KKs3mZ3i7UNAto0aOeoj7RxcZU5hd0msCRccW0FZbpDJApFiQwnVBSKi2qU4EHoj4ek8iQG59bFxWJEgYkdk3tMu8OTgJ2GJhSGBLlAJAL2+waNHwOYCV9hizgNDBC"
"rcByRzyoGsAAk4NUHZK6GCXqki04lwbVVwtUDqaYmQ4Lhqe2Ka8tSWqa-IY4SqzxDixOqB64Fj+BZNejdtsCWdFBHDJEh1hGeFJwlRhsjyqoRx4CTRShpBEvO4cGDZlHyQ5mmCsSXoYgigA5-V0iJG"
"O4EdG2aFdChAM5IGKhzWhXFrfIYy5Jbk1HJ8qJ7Y6MVxi4Ic+D0taB4c9gmPgsnTFg2IE5OC3I+mi+HrZIwPiHRn5aqidG8fJ7XQBZNwydSb46NCmEhoPAMXG1otoRcKgN7ySNQJJXF1TTn9EjoFIa"
"I-S7ceCgXPkZ6kWFQjmYKhTIImm6l3w2mVZKoDEhX6eP8wGoRJZ+UwZsCG72fEVSDWXBTRAwRM4nIgkonQKfl9cdGCKg8KjPE7FNpjUVexKCRXEkDtuFlj05nQJghgB32cAbkIyg6PpkeuyyvWTTOA"
"gkVkng6UDoUAVpPBj4hIHAXnoJZTItdMoBE40AkxwpC9A1U+LUTaT+HpSzkoMmwtqdnSLRfdECHbUGbEvDUGZKCQPeeDMKhihH9mnhGYjm9JAFCn6mkMjZd9zWOgwdBUaAzELQIEcQwcLJ1OpQPxMw"
"PZ1ZnC6XarK0Iq2+iB3Y0AJM8YZJh9hSELz9bmFkzFjvSYqGHDxYkvUMbjuVShlPB9PyO3iC5EJ4ZclMuXLEQR4g9RuXMzgUQC0m3mtAo0MMA4qjTpU4kmwKYnxlGpEPPhxS3xQ1OmjIJqBlCK1Fid"
"4Sg9BEHhuy0oYHYqMoEj-28QfmxAbg8doc9dHJDZCQrWk+AvwqWAcwSkKJCLcFExVqkjU36GHrsSmUIHDJufp+FP3QbsYnQKXwycRfqm8-jZ963uk0wx4CsvM8b3b62Nen7XLMcyKiBViwTq+OQFK9"
"Aku3ROo0oP-NwJ9yT+o5gd-KdR7t5pBWn6eOQLL75Qv6jFMKwOi-ouUxntArHovlEYoHLM4ct7k8E8m-td+RZpjNwmhqG9IiFizWZSLFpXjtIy5b3jqyz9d6mY6dG-f+EfLaDxhQMIicaScBqJhkWX"
"h7GcQaHxFhQHUtzZLly228EziRDVesgxQfY9i4Zg0DsFAukCTbbFMKAGwl+YX7pnsOyl3w-AhxsLPkssxAf9DgVGtnxXblKrQBUhTDnzI3fgZyYyqfF3T6cU2NY0vnLd187EjHJazpQGzNBfOMZu8P"
"gfXXCWByPAh63ZwqdosE9m7lqFZBX1pBj0NwaheQcSe-srOCxZdRPBmxOv30NYamm5Ynx1vzd9iMaxHzjX72I1b41TEHKFj1flD9HNyecUpXi9YkuntgIo5GfruBBfMMgCaA2Sqlr00m-8HMbFA+M3"
"1TurdgeqFPSBYjzzEaRHkmiU7auiKmgS3FPJN6xjwJWrK5mLaOIX9vz2jSbhXamf5v6bp4mPx32ryGxmnMY5Bspg+kF-NqNgJJ4f9HTCsowf+43qUMxbzHrtp4ZaCHKERA-q-9p7fnSVnX4jOD7unU"
"E++j8r37GJO7Vv+w+htS5hhxu+rfwNb1X3OnFGEUd0bc85cYXoZKLW2AA11Db4gLmWhwz9V9fyuDbTdgrTKuzF3CXjZML0ZHLqNf-m8SzNsxWAKQmW79RnBj-aS6o6Zo2u1sxJdKAY5JqFXF7kj10R"
"4q49cDPM608YdPlEtAMGtkfQTGhhsJZ-ga-5HVRdcWK4HSasV+nUpT4M97Np6tjydrpbIzz9ZXWLVs-69xweshkflCNhiV-ITjigJjfMzWp4wl1Dco9CpdnUSk1sBLNiVeoj3h3cSbpkqwKQX6Gw5Y"
"tO3PGrnGWJnCsYYvfzhtuUBJXz0WE0xei-N7CJNRnbJKLSGGh4CWwyP4ywoaOMynrOg74aMw0YY0SinKSJl5dv7UL6ZZgYS5MjcsYov3VwE+Nu8u3TMvhscm5jUo8Y5LqjXQFvTPHExdKlqi-3CdAW"
"hSNaTRyDMP5qiZTVA5Bi+ADSU64uNa5h8ksJXLj3ooyv3p+bIEbwCi2ZmTNknm-o3Aqo5cdfMhM7rOcMewGVPeSOQqvjSEy0hEtGxBR-X8MiRzAi+mlDve-GYx7nAzggIbAGKDVNbY10vijvbvTZTU"
"In7iXNp5S2axqWt8A0wpLI0c2pVvxp8nNs0T9n4awyuwMuFgW5TyVZBxavTqEyDdsoyaDgeosHKooybJdGhDIaPFIFrYlYAvAI9CP7ibFrchgE89NicaJmxGOxZS+D5sCrBUXTgDeYRVettQijBsM8"
"BZeGHx3HCaUBiNKHKGw6x7ZAf4Q4SM5aB4koUfD1j836bYZxuGCFTxK6mnCRrnIoLFy-m2TKQ+BjkbkycCJWNohQrSaFwa25q3uHVR3Fpn3nE1uC5tQ0QvlCJD9nhzzfECKBRPPIBAgFcQpULBkQyq"
"S7uSrM8WDGnTIryJ4mM29b86hNVFEalaQsaLN+ZULOxcxrZGJqnCQPvcpWzIqgwcdRgtz4GgM4fTL6mqlxzy1Tj6pDXaLZBO8Q4kbDdMSc4c8SBOkn21HP9v7WjxWnK6+5ygbdMARpBdk2IYFYrFhM"
"2tswziJVa3WaHBJjEZzrO0mdkIskx6BfJ1SFgrOWqnoMDqguRhQELIX9xWPiZMmEtXQVlwrdrBEM7Ahrp8P7YRKym3V5MDvhqRE4pPYAkUQXuCzAQUUhD2Mwb6fq7nPN6rh60LvAZ8oA+dq6IiHuKX"
"RO2FuBsrDgUlsE1bgEVxyAtkfucgS+Ci9a3v9Vp8LgO0RNUm4GSQ-PTxXxqbbYAH8ikUcII5ngjQ0yFYVSfioaBQhXFKgMss+fBw7T2XzzPcRrTBmmBMTKPfPsImLsJcDKG2fcdjXh6ySs8NmQOwNm"
"g9MKxDkR2of3ENsAzq5AxqEvYoxcKHauEBoFLiiCIOTP3W0LJgb7vtKS63JlhMhwZSet8PLVrSTyDQLJgmJi3pb9pi1XM0zyTCg2THhXm4raFXWrVMP7i0OIGsyGTd9s7sgEzQOnSp+Y4FRnAESFQN"
"EUC8+el5ELnEQ9bPOwApVKSZ2OjXgIddYM-yh4pSdLGMmVxGiSu5QT8T4Gi5J1KmIcGNdxslvqcpYQQdbq5gTNOXQsj56ZBeOZDBkoSR2LPIjm+LfgsgFMkc-wnF4-adik5EpwSfQnfWqP5ply4BCe"
"LXedCjNcq8INgxVp38DFFSUXZelUYFsUeMpOKlfgghAQgy2Q4cI2Ee5YMehaJZTiTyjnIp52yqom1ID4Lya4+DEo5xyWoPoqZXBeDpcxgCLLETRrzhlYCBVolmsLOJX3tYpwwv-c8rYZTSBmAnq0PW"
"DeGq4J5RLMiwbCMPiFzeM8KLZwDq0yFtoE5hxficUtUI8ixiXfqJ9WkiKne6ePseMZUeB6oSRJns1MIi5huqNjGDan2fKf4KXwy5fBX3xICh2S3hOvyr6HUMNly3nmLYkaT5lBAvnkQfdYgX9v3m5p"
"nLNigMyVcjr1ubn8jYpQbYFhVkyWLF1dIWwQm0xcikBml7xCT7LUKpBAbAMz+d2VnOdKoevxtnsDvq90h+VaFICIJlGo2AHqmdHz3MCQJnP9vTKxTks6ZAg5kDzsKw9J8WTFpeUNc86GieD+qZokhJ"
"RV0DH1zkNM8zlMRf45BkKrVgd7kFsfjDHdDOF+RJPIRWR45lMWmkgk+QUQoNaF-N9gnOQTT+Hh1Chrnb2umxRZBUF6kk40qHYEFM9AumNW7Ny6HonHrlg2hccuh5TJjOMz5+HYAnblihx-cV4qdF+E"
"0buKBjVwd36ir1As+BccFJgcHoAfxS2y+DaMQxqxfKxzx5ogUpotAK4sBS2dlNTmGUYtRtpcWIxa26OyakAfVz2Ga1sQBVkfG68hRORoJA0qGtWRV53MkaFjTcOUyBzIVgDooQjA7GBzJBCJR-cb2s"
"2HAs+vo+7oE+jeO0p9wbgEeMgx+wHDB4Yj2xPZzvmFV-qJn26PUlP4FgSrIngkXyM1YIBxjozQUd0lRPdXSXSijCsNScRsnFbB0-+TmAV4HXP7jemByyYqwTulV1qe85sS9+oriPAGHR8jQqLyrjEz"
"iXCiBatwCU-wOiMAtFeen8BoyXrl-4c6EDbLFbMjuOULGNom8Uys+rloxDmFmsC4XEOSKGEiW5fovEtPz-4+PqR4HhFa9jk4B42GQCS2EVDoZxWJwC0jROSOGqvCIuVfx6acvLss0cqw2RfZyjqO74"
"5Ya0P9HyfHinlcNNAX3gVxui1SU+0ttq2qOVOHR9Mdw8xgLEulGF55BrMoG6AFmZ+qPi3JnCJbcVfRT7qMABZsahEtw6ksA7pEXxpaDUq64-t0N34BTBtH0hOpThuizNvJffYMwT3Ch-XpZLTXeFpt"
"oD0oATQjMIQiLC9ckjbpimyayRBkG7qxxOFfLWD8HfSanT7gA+szAnuWsSvoEVcNYOiv+X+DhCGoCL6cPVP7Zz4bElKOvcbhuOe1z7AiSF+kld7rQjFlvqSDZH6HTKXWGDbtiWgTfWLnJOgGEI6tPI"
"YpuADxb0vGT9gxzDIYkf3H+CiUWC5TnXsa-kQ8xpUpC2q6CmGkb2DOY6o1qS4apTs5fDH1NL0QWYiw5alY49feilqE6Nd8GLChZIyGAagIAbDNeX3F059YsLg2PKI7XgXDZcApyxg0m5Memjxcc0eE"
"vnoWvAIhSdKyEBqr4d-pq-SEPHhE5aNQcasbqm4wPIQAIu3YzIPEeXLGkQxOB2JLh3ehia+6lxw3qN8xZIfI46WbyUD4pbA+vKlaGCyrrdyqELF2UGFDdc7PePY4ah2j4DKARmTFHFlFLnRy8OQtJi"
"j2EciasthUbjVN5dx48K6VBpVDY8Gfh4bkjFguNtrW2KoqWPxBDnBIj3JIu8aFZsGbQc7pG7WCsX6rKhi8SdQULOpzQ3xhkLP20rRcCNYngXxWJ2JoCQ0pH2yOqnW-OQkknxfA7RUT0wTgaGS31Nez"
"44C5UEQgr4P9LtiOqWGTDd0Uy8pHUZaboaERcV4rwWocSIjMiMZLeqM91WtJwtUdenQuvlJYx8MaDY-U44JrJdqmJQOxuEqkwO3PLYn2kz4wv5MhmTdlut0Y5waFQQnJbFxqYDlUhwAWwHAMYj-6eP"
"etsGdo7tesJrjr5vh7zxZA-A358jzsKoyXEHRZYBRpL1M-5+Y91m5+YM0+JlNaX78I1jMi8glTNJC7q5iztCTFvTZZTcI3ILEoYJ4YX368fwcdz4j3PcSmc14xVym-Jl0fhSIZIoxLUKll1LtW0v2V"
"ZJZsqmgQPJM-0GU6yW2IrvSkyftqErnCGHco97h8mLpOhAYUvAidqYK7TY7H8TeLzd14MF4cR-KwDfBcxVh24Cwh8LRqzcKPOojQgwYOZM0OWcQGAIj3ianKNmo2ltxjk6pGKXj8AiyGv3a8PzW7EE"
"hB2AArT2vEBjCFdmZcdMC9dGFaR+6zE7C90eZFITNcfdrbE-PocwDQzbC2wF0AsSMBNMqpEf8tHypaPySoTKCzp4md3Ux6tmGsgqFl2bHkZA94oWmmBycjjLCt-uHjMfRQEQggmTOTLpUDl+dtKTfy"
"W2GPRVNvYl2ZZPKqvMNsNBeCJVmp9uRv4G1cgA-0Htay5vDTOVulFbUoJlatEXp2RUahYKJeCuGpXTRLphz8Muo+-fOeHpV2-O9CjzF6KuJx0ttdo9Jj7wIpQ8smUg4GwfbQ17wgwGoS0YvYVYBkEK"
"oHxFi5cWgTKeShEOOJmVRhy+5QZ+I5+t5CqxhKiMuiUxxlZvHAJENtxjhrUV3G7nhgTP+JYUpWU8FHc6gh5HqCzISSyvDsH0+pDCCATKj+C00CauFTEFP20umPB3iP4ZjDoDjdkWMAJ26DSzg7Qb3y"
"m-k4G4tB06cekizMHjoViqz05i-taFCsANFiXH-YqFipES8fBHVa3cy8XlbOeQhcaU6XSHPKHL9SEYBgMPByrhZ3AUDQTJZr1rmmhC4C7DXAhnBmz38ry417jnqLH64EhwuFEVgLECpVwXmmLWDAtV"
"jHcWjBn6OTSrSJJ4MmiPEddHLJVdsQoN-cSYGeEEVxT2F1bjETgBKiG2D07Y0p1PtfBDuiWXEzg3JmsG+ZhvXgxkFQ6XKyBRySt1aHz4SrFQnjbGVZLcqDDFCIau9qm8YwWviHxmrQak2kZPC5WxCq"
"UzPYIJYuMHwPPKu9DYzHm6NQmdzYFFxDTqf+FxOFgHNllHgZbkUT1eKQ+3SJUBifBkOTDUIzLIq4pOlGo-9xKASGAQplDUL0Z4+FZOf+FNHbbkebIFPTcAeOWj5PYgTXySAxzgtE8tjo2YItAPHOUc"
"P403i2uBIDl6XIA+8i0Bhnr79jkUxVuyY6Hn4E0YErTtvopdFX+36Sg1UiU0RVhQs6FS1TNSJ55mFyzzYRulxDTK9Os23hWCaIGL37jxtI1TJ+PHFI-uKY7tSmp0zwElrEmKxwzEI1Yz3On1tG4ONL"
"susfCZTOAyDK32s48SbkwOySVG3H1FHyMkuaYsS4T6oUxEenkmb69VJJwWU3vbMiK2gw4zIpBEcXG5JN4vgFKCU16OMNABQUgFHlxAGx2saVD8RyRKgCRull7Ldc5ftsWVRRaJJVdPsUr2DAHwJEn7"
"LbUermpWYaXhyZVfysXzyeSNtlCwO251sWx8f6kLmQA+bleFClFXlkcmtJCp+UY+i4rDvmNTYIc-NAUUTij4gUGmdHqozrUUEMDW239ur7UoSCv6tMkUBKiDoADkm0bTHaQt9RvLTJ1RXFyp5BUyTI"
"E+UHmZYlhmsc1pHT1TdqB1GPdmpgPeE+E-3G9mGgGfGI5Sv7iKcr42gsesfBxKyRBZjiajK2CrWcT5t0T89PDG1YDgLuEv6s0fLQzxTGJd9-TLwdETzf5nTFGPKWJGVah5esTKkOuKSKu8HqMSz7AD"
"CkQfE5RQFTGT80Dh21YdNjGdGlNi5MjWhroQ87Y4TdocSfTokPhUMw-i73zV21Jpk0nN+FYDptYc9WqEiKClQl2ICyYG75b2Bg2Sd+OxUzjGIlPKWQGWnVzOrvcU1Iu5sjJkOmhfGRygNgESoq-6rL"
"O2i3pO6w0fAKt2VMaiHyJcWvHJPmH6TKZU3ekma6CMjYn3R35trimJ4ErVbDYPdPyMZow3F951BJqxaNFZ0XQSlRR2nh-LM8x7rFdvFrknOh7jXLpZFmUAIiPA8rjW6axjBEjfz8g+InRei6t4StxC"
"9A4mD7u-ZISx8SmoFEzBnAMJ0dqqeVwwH+RzyrJgM2SL8NCT-4bl2GuUd3Z5uGkwcAIlWQVSYwPkZDxEOl3ap1pcYn5DJjNhV04qypn169C5KMpEpkkUImyZw5CSKgJf3F9stw-uLWgoo7XnFKwPTg"
"rIDIFHXfperkucEkiCAXPlrVVw22AYa+N4BdMjlAEUQU6peBZVRcEd5KZPK80kzRuBtWcKLmdtRp0uBy7CYPB45sNQ9vw8pX4hRCBWOE-qVSEdemOjeng2rO39tD4GkctaIHarvxjUgUjqhIYS9Pfv"
"oppgyNg+pnM7fFmBBUWLpVXGyiakUxrML9fLuJmqprWEZlVKAcGs0Qy-6HjYDIs9xaiBf9fJ4TKCM6iHY4HDoED2SOvZZnR9ko8FdyQHddvmLjB9JifTi75vj9YZCMpY90vhD8Rpg9GrmkGM2yPiYU"
"hB-ZnF1o39xuer1W-b1CFOFKNveu22GwvgWqIW7Zo+GrscM7c+Fj08tR4hMQvdmOi07lFoGQTbYAGEa9mRziyq+ToO5zMjd6Do0BF2mSAmEKcEtU4nrBpUtHECiv8zCOtTBvwR38swGS5dRJLLHp6I"
"gsqOTyWRQ2Y0RPD5BtYN5nL0UKVpUJuy0r70ODm6PN66CIsh5-cTdHUr6oKl+ouwcMD0V6NrUywaif3FW0pAvM1AZPEgwzOMEALpNFRmmzTOtwpzdC7QiyjUMueMiqkYAbJA-x-8h4GC1JRui0if3F"
"uvscWSHRuqtsiZGFlOAV+0BsIC0+Shv04XfqODyYcK5wWfWVu1KQTLkqbFQ5I5wxziS4gWVgDjyOKBdgMmWTXse1NRwrh1uEnSI47SLoD4nEEIDTrNeJFGz0Sf4BKAt7BoIxF8wBaYMYCxBgeDh5P+"
"FhI4mah0WPOoPImXioF4pkQDABQDx67lh4-GwHN43l1YeyBIR3dpB6BQojPHhZbfxTarBDN+ILsvCRs+yCVK0SgNdAg0h4jhHY6615g-mw6-GVJ44KPmsAUcqLniB78LX3VGlMA4XAL-ZNYA01wCJF"
"baQZ9vBcCPpLyNtjsGFVkziTlWHAKmmuTulZlYsawtOt860a9XShZFDh+GEcg4bmaTbtryaNI39NSgpAxVNyTttLsVCeF5IPkCDKVrmsyAU0Lf8819LQFIYbDr6W+5oeeoMZJbn4VX6NZ7g6ypNqS+"
"MwklUgE2jdWERXlMbpm3YgAJD7mIZD7DbWQJBM-jF8o1NAEStiE0F5QVvkcVQFLnyngKU4uAalLfg8bHTDVKO4M7nBKftcoZ8wijcYg2lXBeGrdiUebpCKY9TZGaQYChJxvGYTGEPESO8rfILhBVBm"
"wA6EoAUXyYOyIBEosTxzT3bqMja24-VA6ALED2SPhOrMOFWV9vRn3XtErTJOdyEDn8s0YwF4gPYEb15g99HueI-Md9MYHPE0TFa4VXSdG06w6HxDIq1ok5t0nhGRXZev12gA3fh1GxHIya2M84Npt-"
"cRAZAy8+3rxWJyg4MR+MDSw1GUlTUZ2RRpnhGpkooRpgEj-fSrkyIJBRtXFp4jbBfZJa2x9rmsZ+msFazLFoDenw44OryTi2WF7lV+Fw6vYDgaIqBHNcKwCubKpGETJCYXx0FcgBNZA2cN8XnxkLhT"
"hA-c2tFh3FEEcpatyxX1dOU8opT8Ih+JY9TDaFcoWEYZwitXXt4SCDQuAbxNHGSPBR7IQHyKKSOvQzXMVKBjDeOVbYRgdn5FDVrJci9BlOAsq8RCGVuBz1Sqg+kEgKtnN2IPgL3IXa5yAeQ95SK0jF"
"NgML4e1jEv5mN3pr-Jbms038HX8-A3Y6iFWdqtcEejUKeYVbxSMxjUNMWrNn0oDXolKfxXLVC7RPAHutf29Ua3zLbLDOduM8Ey5QJAyEKRKZxXOr1PxRViW+zc8QGZGHfsLfySBBV7DJ0LhbYJZLbl"
"ujPdupyYpsMEphhIZU6RrWQN22irFp8NYLGp2e2cuVBdVzazTi+uBlt6UtKykUsTAfnV4tDFNaVCXoW4lf-5KxpIBrEnjEREDprvLky6FpTwNhtuSawVoEklBQnlKQv+AhqhIBuq6pXo3ZnfQLlo-8"
"Mj17D4FcEg+SIb5xTP5+HD+FkmXqOqo3a4a90p2ghE8TTefFmUA50jmf9xQVo05eazN8xV11arTWAToGIYsaXQwmlG-UYXfE39Xxd3mbIvwkRHhaPVxgrWVU+QYxWMIzO1a-BtQwZI1DSIcdXBpRP6"
"DicsrQ3mDBPP7iQNpwqieNeMv8sFSl8TAw4mtYxI5Tc64eHI9a0lREFBkhSZ9vTe+TBaougVShC0QeMJlFHkjfTs20Q1KQDFIxEYJIKlpMHauCPxTBDnP5kjZvdQ9+Y5raKIsdvdipkER4EpCjBoIN"
"rzZcEPAzapC4lMFXxmU0XANwhKO5ic4fcpWHfXJdEAglp1sXFFYhDUuXU2gHW+7g7JKhoxuzhVXR2MmzPAOJTgHhzZmzkKyhl88wCuw4xtJNnKfguHdvrcvPghudzCUab4s-EXpwllFpo6QCbuOxMa"
"b51Yl7L4NQBeBwwmxwqn2hfyVo25L3u6t6L1tv1kHFpQ-UyJUhQg8aw6iTTC0OW3zYMSJ8S8AqU32CbjwlveiZ9adyZL9-cSZLPjMDxzpYbNkyHy6jQqFcP1rJogZJQegXEJ43c3ifJGSaF9nkfiGh"
"NEHwzDqxDYg5YLYpSROFIv8sCwZrf1ym49GJt6nCSzRNEJJov4jQmrY8RPXoWr9ou0KCqowRcGUA3Il92xUgDYRXCyWq04SgG2VnwvwNOku3OMSUzyFSfMVtR1x2nA6KzDXbMThjRTh-v8k8YRTN54"
"1MkYzmEWEXpzU-gYTgWLRKZJnrvRBHCRZ8sUGBwEgk9zVM-pXXb+rLRfApyUPF584r6d6QHZQ9-w+XGf9HJDZSzGFYzkF14luRwIzhY-MVuK2DwVlVM+ea6Cr74lgI1zhXoU+g0kHHmGXydZFEwIPl"
"nKpVAABaZBCyQEmw3v964lF8UohJ9BS2ObKqbYPLWWkYIPHYdztmmE28TGAaVF5cLs1NpZagKOJHX2W+25DIDlmBZI4-n-LG2pVWHRytbBWRpeAcaNaCXfH5Pi5XiW2MWUOkDP0Y2Y8zaFk8D8U0CD"
"BKOPHLkkPCRyNQIEEYJFzDcDFKjDhFOG6opwW4aAHcQT1V2h-osbh-NL9FAooxpqxIoF9whwo8x3llPjSQ+DLMndeGtFxh5CeusvulyiC4lJm4CSUEWuZRhINUnzZ1qGwhXUeIlY0AMC8sSbPe7TQG"
"4wJ0LCx65IH9xDndOs+SH+DQXhGhAAK1GkghMas3iY3WJtI4rcIjRhF6AWBbpmBO0snwdOMsj2IYnXJi-alDJBcl5yM8kJf4nkPVwawJ2cOiZ-cWXpI+6nOXdxH6kvNsmr7jDtmpVLBCIZmoir3C7w"
"+UEMfzJ9-A0SpPh8wTKiRQt-X9sN5U64NcrhlFDRDJRwo6hM2Gz7EyOxdC2gskybjNQjlNwVOMrBD+BZ8FELGWS9Oixa9F9OdhfHjWQNujhRE9EOeEvR0cHHM4J4tCzJebeDtD7iTvABRC24ARDRoo"
"Tgkn7BSp2JBNit+d1PbEB-mDq4XXWnMsSJppCNbzoMA4A2VA4UyFFjZTbs-x7oODuLAZJUJniNNewPSfzY1x40Gaon-z8yP0KdrVlsFJyrRgQxeoMCSNGMvGUCoXKi003i5sAF4LTlutVSCRy+A1O4"
"JLLRARaFxrOolnWhTSRFMkA2KF4SVUS60KbInjaRP5ohyO0d-mYDCn63TMhLNkU-d4ULriJB3fvmatZUFF6otfgIHSA4rV1+YEQx9xxgSnQncohgTMoD4Gw7YpO9QSmTgolhW0VQ+cGPR8IHhngqsL"
"MAnRtKdsXfVyAqzoAOwV+WPzknUmuKvD5IT4gjRZl2lXQDDYi2GQEUVqjteAwnjkOkQ2TbQYqAsyUJkCzFI1KcrQkWuUPLtclQnInZ0B1jupQh+gy1UkIOKys0qQPQ2e2wV1jWto3gdbL0AgMxdCgD"
"v0YWQuCC8okh7jy7-cSt9Wnle5iVUfGNKQmRankme6hePaw7GHy+4iCw+3fuD6VMcenTsFx65Lcqu1EcIrYnsEwzAIlglMjBZjgkAYznpjTiVSlkI-uIRg4W0kfHPJ4G4EkImBsNC18wIzADbCgNDQ"
"dspKuYJJtAjf6vfL1kgkaDphRBD+Dw4DowJajS3ZgMlxgicGGCmXMEo4mITzdn40gDlhrJUJviKstJkjsV8lFhQAyDjC4yMh9GkotLDaGY-j8oc3BQFJX8PG5sOaUmpVDdcstut0R5yiOSoKB8igQA"
"IpUacAYFbnO1k0qPDphJtaZCKUO5k8POOOQp8WpxaF4eYp-YqYZVJVpISkiWo491Nxg8YBasHxJqj-am883aG2RY5jlB3-cW9XYpfaFvForCMo+UUNMqCrP68BeHzuRC+06O-z+PBj2H1gCr1caoNV"
"JbWLdHqg+qHIZpjWlQS0WiFFFAWWjD8pDah8DoEAqX9xOIjUIBk+tdbL8SABFOJyQ2q2QNalCGZXBFvcuKiZacDEqdvlLVt08CjURgyVNdZDBSkPcwEaJPG9xHiTGlSl3STPmNphdrmUCDITZu5I1H"
"0MQWovnNQuEI8zVBw-E34HPieDISWJPFca56tA7IIVSU9hX0OKaY1wKBrsMDtLsELlx4xFYnjFIgTKxWSgQmeHsukqohHUKU1HHKkGyB4SgYqu8EgEa5X+3bI0BAYl5BTjEFC4eDPYpl5px2hmMeKK"
"ADD0Yv-hDCDdOFVwyN6MicjbYbIoOgRkxtdGniYdLz1kBpbKp9DltuJ+FzE9jaofgRhQmivVyBUSaRU03CtUyt5E3ybIL5ZHzCosnY5cxKv6m8XRtwZsj39lZqqBCoDrnVTVSKSCJBJpFIhOjgRYI5"
"NxtFnXQUgkaIygTn7SR9cyZYxtrnFOWZ2pBdkoOVJtSpyuawyYF0aI82qDJw1zoG9Xw9ehePySca-j4tVp6V27GIdy2CHm2n8eBWxlihGSFjBj1XldiLWJMyTHf0ltU4ptAOHB8-lTbl4q361Uo8Qg"
"GPQSPNJVXnpSOAPucJj5pNIAPgecRRhjju4Xa6BxCSUBHlWfZ2XF8S7s+LtkJoqRMZda8c7HD5KFptSXk6tbz4ll6x2xFBONqrMH-z8LhtG-spP8rsmW4RNjasrCtRDBSOvxcPrAjo+Itq2LJthBI9"
"FJ9gDlfqAyVSfSSmUXiuAxTZuFTawWaBf2fTFlGK9rumATG5EEk-uKwimJW+4J4iS2RkFYAjMVg2mjZwuj1QR0AOh2s6bHm5QgVq+tp3YqVFk28XgGin9xdpjjExlr9cGoKEBhR3BNn+UYBnHEwiza"
"tvWUmlcmc2StLwMjlgQvwyzLPfXQW2kZjRg5ErwOy4EtmeGWawos0KBcyLeGyM7ftOk6wyxCQQ-e7pD8khE0EAWuQeweeRyBYoPo10OsNHBvII00UewSi8vTqMEzU54ggcHgsaxAlNiQh8UrThSxIp"
"EP0OcbeNcvlbCaDa0GAcuofqAYTegHa00v7kq6OJuf2iwu1Bcs92aPBSMuQSdNV8SPgJrGC3930lfn8kO46YtF8mEmgFivgNOtWlGTYzWMdLsuuk+tGoQpzzyotkHxfJsmVMkrlW-uIc+kpiQYR46-"
"24ugM6gpoxY3hyIFPg6fmUpv2SsJA4Dagp-MyrxK8ORqlWyOUT+tgqTfiHEI1TKFNG9vjgJOIHkCdUNFLbtp2LA8GMuO1SGVXSQ2eQDD51UAWExBQx1BXC7AimOKoQKtFWB6TKj2VFlMkPFY+SrGvN"
"6lBQSuOdRpTntDtKAIjmyqdLJxjlMDJmUO+PzOG5JGMDgLEfDx056L2+X3SiaIADyRuQJXUS6RJoUA9MkdTStLPOx+BoN9Jh5siESZ-RNYYPRjxyzc7lA9-SR15VGmXUGxQng2FGoMUCu1VW5RrkPh"
"NUON3eQ6DyBbpSdPmW9WaRRiNMkeHq9TpTTJHMtep3LLA+PyBpg37yI-D4jzQJ4VBHj39bGSB5etC8rRbk3NdAY93lV8ywI5q9MD+CchrlnbYwyp61gH72qZovv0CKMMIyP+46ZO5Bi98ZL00EB4uA"
"FAiy7RiA6ylZpHFLwhQwpw2MTCMydQDZMV6JljwmpxwcskuEIctphWo5gLwQ7r6Q+jUMw4NMo6uq+eKeEOKN1yj4HkpvAp-KCI8lhpWEpQ3ymV+fzyXQ1qT5gO4T5rhz98Fy52E9N5Hl1AxaaFRhbE"
"AeUsOnzsL0GqwWAj1fxrruww9iGKg0ixFY-PFpo8GM7MlIefRX+4kj+0YbHPV+MVXaLkJwFyBPU5LFirbbvXkyJ6ajmIOq1A+t0TkUYnFmVIXas8pGCStMgNE0iNXbikEPGaRLBaK9DXq9yHOqpa-I"
"3fKZMYpuieXwW8Z4rQL+R3uQZ1UuAqCPDNDCR0TtJAxQVdYoh9f67cm4MaFw+sIFfeJT2CNqtVKENWtun1B5BNZjlFYTdFTm7arsgSZj1efQ4Dw1AbYgW2zHp9FSsqeWR2RHzMYkGFEQseqMeSg4xU"
"CiYUPZ22Lj2YAdEh8PFIPr6RFdsKKIKOXToEgEE6OpUryYU5RkKYQMwFwngl2ZjSgO+ndBleLXjCC9iSgAyAnOcS6URNfPZ++x7O1y+9fbd-BgAonEoj-iAMkdqftYxDH5Usfr5OWqzmTl++a-sGnA"
"sUhkAuSveJt1PF8aSMnvtihMCIRwedx-CJFEoYGJuGV6kQTGbxBXTIt6XqpUo0aakIDatqqnfoJkWQJnjNpIkI3fsi8Bp9SMFufIq+1ZhrGR2tCvE4Nwa5bHORks+SuwT9R7HdEpuLnSYB0T-uNye5"
"lDaBIsIVZ0RF8D3KdyPDDgB0tmpGmUhGhBPm86nAfu74D4Y5oVSOKefGwZKIwUx6XzAeBFBRqxlL5OAEaktN+Fk0TQsyNSVnXNQVbvS1vFohMBwUqk2dhgRtDtK+Ht18kLVbAr4OVjlyVkGnOrmM7C"
"eVTCWZEZaApPiVDptYhQke9tBD8ys9e6vu46AMtUEGR2lflAMccOjM+sRjkj1-b0BldMbfPhNQvutaIVDy9ZDR1jBr+dodGDcZzE7teIAgYeSwwrU2BJdFlvBpVULc5w5-oF4zS9ZhBKYIULA4oLZH"
"AbxjOCZQsf3Ebf5skvu5eHw1IoAVmTmVGemZRAwF2iETCWKDaCBJcCEl6dfQeN44-AoelwJYOonQgWiBk6hF6PTFUejBiGZDph-DMXVrFq1iPlKU4PQkjFeClzNGNtJsIcjMzWpOGWIRcpbKHxcOsC"
"jivzlqAONDGixPzOgx9UyQtiUTqxpn97sjbPpBYlkMwxufBF0JKEDtw23Mq0kJwkvo+DMDDUnQY9fZjqj9fCmOVZ4Hiqi06hQ4tGy8Ta17N3jQdpK4wUWq0yiLTfyIBWeNFOgEjzkEv-uJzCYRcZ17"
"nzblOIZAXLT5l0+hdOq3nfZZ8M8lx8hrMgIo9DJk14dLJM8PldozZQnq71THZdarxDMKwClDuMJp1A7WJUApwLBlD+4o0HDRhF4J1WZyB0FsoPhRuzLkFMDB6dE4yTW6Q0d0OhGOWz8TBeHYMpF1cb"
"mAYZXKf54uwwQpECcgofI+MFgNi0+duQrb5plOS2Rxt8ss0VoKMSB8Rh2NKmAqQflJdHks+h6k3NssRq4l6fRkUharBDdxGZLDMuZUhfEcYze9jTbhkWKDYSvyE-BUokE6g5VDKBN1SLERpG5HrTxF"
"Y072nM+Ja5DIlEZ0gKAWeBORVKeoRRfTSZjOr4N1+yt5A90B-TVbEfRmlY74HxBHe9OTfEwmC1KvrkDrGl4dflJDMMyYqrWiLzmdzqa+Y299gZweioYPmC5fHKZaoNyCwSxWbYBfX7RrNw2PW6ZI6c"
"4ioXrsHmz3mFKn39xWhpiJyXGO0tJlBASWQMakkF0KNKjEWQc+kMMwMgAA8DRpJ9XiPXJ0TQVYYC2IyNIW74ciBrXAMKLTaAbMTJeLQiSdBCFDRnZBVq-VaMnTWygTAXosiz4eHnaCPqhrCE2B7FB0"
"grmWMKGc3jNa0Y75K+sqKKPZlE6g3s49gON0BTYJNIBgsr1SxiBy48gUqU1uaS1EIWZSLUpiJCFic7iGAnuXRYcIZxWqWPGRj2SVfNcJAxRKa4Bo6FxPNxuSCkwOzuJNvmBIVecAVCbDmtF39xMbbH"
"lWLUvGrrl1SDwWEXCcLmIVL1v4zgzbmdriM3tDmMHvSGqwXCNTRICbVl1Ky7O8arqxfMoQnzDpQUVxTflPOYJhjZoRBGP6vEI-JjOTb54rNcAUFGeFwuFRLBo2Xk+CQ8TNkbE09uoCBeo389KvANET"
"pdh0aC0qLomv4s4z48wBZgyxHLFp12MNuh0i4WMkmkYpK0asSmBUjpuLi3Hnq7rFcJlmAR7JT+mCRVMZgnNVZTsQmK-KAlggGmDuh2ertWcKqxIQhCy+oxKB69dqUCDeNcbsBOuXB4hxa0MOKmh9Ap"
"MfhsEhiXG3dyPFSrkEyqBuJWIwAh6R9MsB+lGFBPoCd53mna5HsYcP0ZyzqYa351V2rwwFoB7i+PRf4OPU9iccgXcMMeWT4hVyy9ARnesC6uvuy-jubt9XIo-rcjkkUk1IglexQ1vFMlEsytOyOBZB"
"0LAHTCppkcg4GxHW4wKzQvMIPcv6i9MYImi2ad3HuCBwtDh9KgUgtV0CV2KGZwNml-lcqJqeFYN9PJu4RaGW+vJyw6fwOnK+TMYieTjCVJ1T0SUSaa41g2hcVRx7aMgAXZHoNWBDSYk-CJAP1TUG6p"
"zhygKHrwqJgCQPHGQ3q0T3t-HxuYF1WhMPksBgGaVMPZSulYjzHPoPVMaswOEQaX1Rl254sFlqYS4JZsPmEcj6AtUiztTtIjWVfQJl1Z1MvoekDTS-5JNrATQmZm83rGs7B57cXwqkDNkcODvhfpXD"
"ox6AODYC62BY+kgKnDP4nQOn7wq7FiQEYoFOi5-EDz8FLZ0KYTNz+lwgxjatAodbLdAIJd2+2ZBWqlEQ+q61pU6olU3pIRGhv17g+uvGyR3TvAjkLBbTLHOExbrtX1xMwLJhuRwi4a4fwoPkqyi7C8"
"Z7PWWXT2unP4Goa4JERTtEWopaRdA1OgbryvbpAOI82dZZHEaNyT6LcbmaRTaL0yT7F+VrBkOaeOC+MATtUKcBoxoHrEIDIEksQnQsSsWFBWn62z627ItnVQ0Xdc4CtiT5hq2P+fgMtpAXKAmHTjDM"
"KZo5mGDbPEzaSQ9S1OMEiQ6SaPUTQnFxjA73wynXxcEKJahL4ri2CXzIHE3RZPgK9+5iFt0kmSK09-r9Kj3wn0YMbu1UC8Sh7yZW-uIMESRxlb3sT7rWlCBJQv2edQO6UjrfVWwgld7D62OCkmqXyu"
"hYdNJtZiAaq2LWiNUGocnpGSY4HZRHFgT3KC7PGPbR60RakW5U-HxISqyLgF45-u9qamNCQ2WYaxnRv73VbZUjU5zzQ+UhjbHUSUfF2fID5mShZioBj4PiA22BE0x6YYQixowj3gRdhtsYsD1Uww7L"
"K46zKT5Pdt+4bOZ0IpWYzTDswCjw6HZxRDO1DzklZBPrNS82X7fCwkW2BdloTmonjApni2j5JqPTxWM0AmkA0yaVVDk8lkmmTiPBkyuZPSCoh9fkg1KIHsjs6AagvKqd1yOJGMRhtY3ydXBQ3fHbWM"
"uJ9Z7R4TZUVXUwdkTjze-NJ-+29SCEqpTeuNv9xMobBqrxlMwDqu0XQuFcYjgYUnw-4r4TbifGbWOw31dt2lYw1KmF6t1CwJHrjJepFET51j02RKlxp2YBeWeSyX7Pdw+-FFsHwr+wgl7gz+2qPM5n"
"eJcw1WItMVqHUMmjmC37LQUnN8jJoaGUMsmXzf+454MlZznVWFlv47siSEBEYtFeoi9PGzjmAF1BfFMOr5lMMS0CgQrGc-pi5i-FWIpgdDrFSxJWCXi0ixChSipIASYQadV45-uIJr9bChDC5TwWig"
"mQO9KVQDCsD42kJNoi+GCaNyZ+jRtxIOiX9xSXKdb6SDrIycvZ8opkliDlbFfYTvUSr0ugEUGQYuiuLTJaj4ZW4rPzza26W8tBp02WoCcptC-RDle78Q3iOWeH13+4hmXwxxHfCdY4Xt06SyZ6zjMI"
"G-JXa9fkELjfR9IrNWPSioLydPGpmpVmG740Uo9nd4qpxh1kOMChlCBMGvcSDYi1xJKiG0SL+4ucVoheZ8U8-kuNTAgjWllLFrGVRCGQ-dvdU6QJmRwWBhQG8Tn6eTbVkSoQVxCQSSm5MOswd0p6w5"
"QkKAcX6BXKL8AxJXyFMs2SacCwJXmNIvUF1cAE17Qb3SBEYKEyvgUMS5pBiJQjjcR1oPOYBLSpsG42-+38Xwy+CbpUTiwcL2WFYTkGXXQOGOgBlcMI4jX4jkhajLK0AhMTSZe+QCS4s6StTe7bU8XR"
"4bKxAmIzEsKn3W81U7yLPY1nNw6fl66-nlQ57ucO-iPtA8m+BDDFKCTMkT+4ncjtlb9X+Mm+G61kggVyTXp2toSX+ajsqMtj7Wgx+DQV0aMEBaFJqxSgic3wwr04qrhpIpkGRDGIUCaVq2aiMCHC5C"
"5TvMsYFv4GJy9EBZHKOmqbVgQdGI+OonDsOnTIUJlXGDGuaKXjk2ECfhnzuS8gmgCKxCjRRDCcqT4gdw2UVyySkMFlTVlqB3q5TzHTNguyUKMTPjc4b8-4yKX4Yf8mvk4KgdMqp46IxwUyLdyaTDta"
"iGe5JyvihhbnHc6fEXzEHeRRumlUJ7-SnXUrIyARJnTxhh7Gg24TMOt8GERQvLYhPWTJJ8f2B2HLczQ+JGlmTo5s11JKs4RaiC83BryBRk82Ne7r9DDUYaszORVhz9SOBHwaqKFGCb4Y-00PxmWYz-"
"KYDEcPyK8BKSuX7GFSMWb+eh64apuog0tGoqVAyokWR+glEMG+rVScMmF4As27HMaPENanQfcBYkVvyMChS-0DHp9+wqE7hSe7cG7XS6FLiCPY2E27uTIkUSBwDXzc5z6rhkeKgfbi-7KqdI0hoK5T"
"CrEcxOaEmcX2QC1qumzyMfuGxEoxoFkmWQlr1pGGWN6w2aza7YTq8AgSBA9hs0iiMODYzBEoIHg+JJhceVaeBmt9E-KXUqw5-0XedpIMUbaJmZxeuS22fLfIIVbhUGwydxBQw4CmwGOw4YydKglolR"
"Ut8ymyoSuVu2Cje-YNuFMCo5w1YHB-PsOQBow3VwO5fb6d5zpcl4TlOJWg5eM39EPrB6snU7LAHLrp-cQJfPMPwa01b5bq1mVoAEXjgYZXBD11FtgNZamnwtUjZ03CBDVrYxVTNhu4Fs+wjO1a7xTA"
"M+LMGvVOZtAkI8NYSOLxbyzJr59RmW22g1AsS7rM74XBiQwkluu2WBkVnl0q7kvs-HWnZyiAPhF8ZhHcLJCkDGEqjP9hvAlVKTj6tLnJ+hxi9fUlYpwabSDoo7G9IwQwbQHf71iV-ophSMaKy7IpH1"
"tEmGIob0JDQs6cRfyCqYog8DxAOq0AwZ9EF3S4RkUjqyS7LT3xuWLt0mFqEgHAGSWCtE1fKKB3UsMMvRj+IWwGIr9HC5kdbZl0Z25eUsOk3HloQfhDiEebW00jcKWWLo6B6DzckUvsOTQCjTaO+mBa"
"N6hQc0DUOuB-8rGYOsL-HMhzrVd2oBUHIGrdzjlmwj5OYyshvfLzE-kkb-sIlgj7GqlFqBBqnQKNgGKNuITWrWrAi+4ZQ9KF6ir0p4mgUbF+AYRGP7iyIcTMVLnXp4JphAuqVPWDadO2jU7MLQlk0M"
"aOgl+IGcZ2iJfRyjsUQhUmvj1KEKW5wdXLCadVcAK4KVt+2Y0wE+TZlDOUxGwbVYLC6QuV07Kr3g55TjYM9TojhqcchDuDR4KPCePP4jJoBWgmIiSoRUDGJiW0eJxbclVelIheKzn+nOuvVynAwXOK"
"pegeXQjMB8sYJRQXxc1B8hR0sPFTdXOzS14vxSaWSIO2QagF731OtYFHGUHxGO1lc6nXP2-tZMEpp9dok8PPrFyePZAmqQuK3p14OaJIbWS75urYntGyIkQl2kO2T2zm3wfL8iNsHuoDHbQ8jc6+M6"
"hkWNRaQauJ1gPj0HqK5Y8Mv12wW3AkEC9sc3jl-PUroEeqHBIF-JSiy2Y71-Xu4sN40CYRgwxOCRgE+NlYhJv7iP83Ddrb91Kw20Zp9PuHFitYgzO6XHPyb2Y4dm-OlLOMk4q8GEE7YeUfCmy2flbZ"
"l2qX7FptxVzeqJ9XydyUrA8PWiVRZix8vMUgDxoHEqIGbBVuIRWVkml5c+SfGU3+2qNGzAr4Mbi10cfg5g14Zk9AAXKqGl8PMj82qSfWpETFRgjUBa-uMayZg4XgjgQfJ3HmiTwjh6pszqDCT1pWFb"
"NAmuau8D9t4HoX9TagGAXTDpRGlgO9g4VLvVCPOgZdxAM-J3DCY94HpWd7z-ceVWxPgpJj1ZSZFDu5-lt8Hsfv4jXX4AlyZj6UjWSOVovp9UHq5ummoF3t2JVyEcYarg104aioF1+mZUC2DdIp-byo"
"VpQHx3hn9xiYXDIMzAZSJYwWPx12WwfRShk8E1vG4kD5qnt-zXwvTDQgI88eDNz-uOfQZqH9IilSkItXp8fcqNoTg0ucOh4+hblKMisSry+XEN5jZEFWDRYXgzEBL4XIVC-HFLJjr7ykzLENCQpGSa"
"R28emjzwPyfXyzHhXnAAIzCC8PgM9yJJsgSVRodSQWiNdA3yrduwptMMLBx1RIvgiYob44gg3Nh6RSuTU94oS0FcHkvVJoJ30PCimpsmb4NE8LJ0iKY8jC6pCfJDgw8Us8cXC9wBv7iC5bFqbNGvvH"
"a+ASY9GHjbow0x7Wvj48-BON6GWqdkWZofczk2LVDAKNLCK3czrXJZPEFvQM6nnK+dLT8qYx6T0nJMzhVuLsqww85boJuLAsW4Jy9tuVmIi2oSsY5FvTwxweYcjCGqtZemN1nU4pJPo9t2BACJ9kzk"
"XGn2PDiNI0-agO8KQ4KMz3whigN+p0S2ktnWqRxgh2W4-hGSdFtpcKGS2VtDIJHTEwuFkD9Ct6Cd5ZDsg4Rt67Dp6cMHAnf6n-cfBxPGAWTReb3K78BNjXYOl1IjVsoanYukmAZgjPUtsWJohxMDFR"
"q1EZofhzupuYu2+NmgLzNxqrIFPRsakAxeSi1oU1drrpmy0ciDI69ciIpNnfpjWPeGAklgT33-kf9vIgPBL3-JfYcA43wjCjk3jWEYgJPWj9jqcsUHfXQTBawkq2lQQUw6nTSdJkgrHH7wAVeBJsus"
"AOgYxjbNDal0EKmn1EoyT9l4lgzf+kn+AuROe6d1XPyitBUcLH+f4NVM0ESJkhJppplmPi6KhBbkqfK8R5RnWRgESijwbVTVEeKEOFex6tnIevD-9v2o6quYYpBtnMXLPNIMIM953Vnaep-9BaozT-"
"W2KimT8fHMdLyoxgi5bymKULcpbI7dU6MNPRPgv33hcOpQceSt-R+m9ltUb1SqYseDVmQ7Qi0g+rgoaplSd15Jh78ExfciKH0pwhAwEJ2KD5hHVSLKh+D3fPn5suxfeSuTzm62jrf5e9nLbIqwXWwJ"
"9IH494khTZkT7Tyf+3mGHvkzQvPVLJdqwhUVnbbAaaz4Q12BZIVzPT5JOTiD2mhMm46dWrZLidxt3N5FA5nFpPkGJXaw3SBXARya9mRJvMun3McwwJO-MySxlomz794Gd6ldFqq5M-oHFplgFINq05"
"i03XKjGnSIByNNPoI31aCQCKP02gTj+i3RqbJItXVMl0PSmKBZMbSfKsKh1v-I6tesAGWrJ8bnkWgtpgR0rcX99nGWRuSFBuQOxVkRy6HYws4XxzGVzOn8oeMSQ0-83wswwo1wCGyDIvufQ0uT36AU"
"IGHNWwHBADUrFRjiEpcWm6kdyJvZGm+UyC50762aet5lDLIWL2WEw3bgDo1u8xrKvoo7NyPecQw3ZV2ZndChzNNP7j6IdiHix04UB3zwz-nIhS4NuKJ8NNe87VTBMaUMW3-2OlBP6aJLThkNncZCXw"
"lofJEr1DIIRXEoDnxtPLVQZdRaRo2aGESo1CRpN1ljVMtCDnh-CpVTvQRSD0pxebd2+K2bBFCxVUFKuKWCQQxmiGqohNlFJbEOPYLFK187HOhOCdKccj00PvxvciS4O5Vx+vVq6lUnkHJiaY6RboZ4"
"-N4lnF8jTJoMhq1Q9lbzyyCETjckB72cRKRgYoDNdJKiMSA75ZKVjOpUvECbXFO5ucZqGIFlaD5rEvwO+iTW+FGMAQpnUVsxFlDRXsCPxbOGlCS0IsWwnYHaopTjKphYDjFkx4kYKJrotOrrsUQWs0"
"DgdYGT7QzDwf+pqbMm4BOohKPUfICMM84eJcRwGoQX+4jmVwTNY9od4w-fqcPRxO2BCq1cSPNUqoE+k1VNu4MtxFMzY4yLGpVOFI0rwJMM6oOCRliyrx69vUsuh3sSbrUe5WoQxw4QDTr+gsXH5YPq"
"3MO9zfZHR8jdHWFjPpZnqWYaJ+Fox5Xt3e4dgkbyYK+krXZnqOIXhE+WB4RvgLjANLoBljrgCQAgXcJB-VbJLsu23iNS1aqRNmjOM1S9VmciGkR27-3GoRYaiTcKByAEmy0uUaJa1CNcoNB4YafSXi"
"wLOO57T5toxzMI6S0r+44fm0FyKoXASC+HWegFM8wdM9gE26DQ2dLnAIdDmcigGYmLnZLg6ZplqxLBF7CJoPmi-lV+4fBgGEkSu6cFknquDu4bLbgBb02a-5FGgr2YMz5VjuYFv9tHYOTdN71p-aAj"
"aqA6E5lwYOH8GPvAW2fH8-395wGmR8aUNeS8ooTtWNKLLZBqBKKyLbPIMo8omFCoj4lWjbzWgZmxVTmu9I+rfyNaBEAxkHBPhqdtVEDZghqE0rXEH9H1pOMW5qpnbZ2rLjS+ax9XgnUohDKPAHh+gC"
"jTAjTo+v-2GXNykFy4M0oNueSY1ROnoJRiG0BhZm9jp2ifEc-LJ1Pnfgt6VTdilR6WTRmCgV8v6Mh4BiyeAsU3ryRuw2vO9xgmTQubUW-p+R2HKGNMzigCYthRZKk3jCzNKiDUws0+QG8wdBiF1i2A"
"sLdVL6vS+HMnnWg32-EDHAA7jWCZ8bqPVaR3tO4LdvxGLj5NAcmFxmWVP1zZGb1yq+XKjDi3o-p4ZlahZ0CIzCF8cpAKtrFUuRCRdK8Lk+DGf0v2WH0vGpPOZFpWH0i4RydYMjYl+Q7IjT8X3eGaJe"
"o5uiNlDpcAGfxrU80zT0brWwO39xXjfyIx3HOPX8tyr86qWkSpnUpFsnf65gt+bHh2yzruahhCoWwH+Xv3QPI45ZsbnkcSv7fw4-tmd+e2YmmAHemop6gbQ3lGOahu-8Ls2xGt+iQ7h88-uPx26nxc"
"cbv++5E-AAWlMLVwyAJZW99Czy7RaHx3F6lTZa3UZvcP5ruqxzEexgi1XKoj5-9hfaFKGROgWFP8GCzqfWLQzT4FhwVFBOMU4yl2PQDwyZOU5HY7jxqCefQvOSPzBsim+8wswMMMPmLzDYbgqN-Y9V"
"vmXDlKDRFcBPQOZcK9km+oPSLqiR-X2bpNk3mR2mfYr1aTB8JomfZwdz7PvMf4DTBvC9jgVDG4aDQj4yGxq+TSE67NLZx3QlHcXhHu3MKI0NC02QyqcLLrhT8K1TlnwThix-cQatqjD47wjyWw2rhV"
"64kx3tsbb8mXBdyoxA12bd-+IrAMx2BC+NsnDlhWyDmc4nzX-b8UIgym8G9X0Y1+TPyNT9MlcV4tdsq6OH3LSlxHogZpsq4K73tepBJD4pyqgIy4-NBjtiZoePuGTeCHIFqRRr+eG13LqZVbPP+Yz3"
"mZ9aST6Pi381-rMDfcSss4WUqSb6YAADx5i8byL2XgRWEIWSS4YPuFMnxGIPa7LCcI37COpYGVrXTDuESbFLYI1k4rZVwOm6jfun-T1kpbJ8FxGWcl80XVzyQA5sfHa51vz8Goe3WvysIpkz5NGDE0"
"NCxe3+daL9Pg+aFuh8Lkppd29-u2hv5FQphTAv4TbPCbomcDhEZ4RQKbXuARpO9tjX9vztA0c8uw-t3hti-uLuPuVYJIf8Tke5awL2Ji1VIzjTL9CxsE2EHYfZ-1XEZlXhLcHX5biPdsScJyEK0IXv"
"7ihvtZguVZfWHWxyNOJPAGbN9SKpFlcUkmZciZotIMFk1uFxrvawUwUhgnYKtIGgyMsOCN0CKsmcotSx4rgOSoHGmO1bkb4b-C+IwylMWXQ+rz6g97-i5rpGhpQIpHVMijvlX3HBBfqSxkBSJfi9yS"
"Pjao1ashCjkwpU73ypo0wpYJJhAWBZr2ZoZvMwOGqsVhOD2b+3+WqxZSbUiW5sMPSDRH86WlpYtu38P-mb5F4FoZVOsq9V5JTls-mGRN4C9Hn8de5gr8r3-BwqprNEo2YMWrU6KWxXZox+A4tCLTJJ"
"qaTiqTnSIdAod0WH8Jh1ZovwmZ82nlI-uJBSbUnpWcek6PsDoTQaAj894dHCWhDykSJgarz+Lm1uArd2v6H+q9ayCEPCFXlzjX9xn1FD47fv0vRlY-wNdQeEZReb5olouohmVmmTLLma05dQsNn49F"
"ohP8dnzuvExgrEhwCpx1Gka2ZhkkehNZwjI2sHrUBtf9xm55EgvGlEBxTM9hQpXsDxjEDLERSRkSnZZjiwNreDfi5kLCCdH1mSYlBdKdPF9zFebRC6N0b3ChEX9xEo9UBDCx28qsZx3jeEdR7ejBr7"
"BOeldUovuE3UvFD+SQLLaN+F-3FR0XQq3MPk5pxPbrcWBMOxpk+N44oez-D6oPXnI-Y338NuahGs4DXy4UqeSkFtxZdse7SEwXcMSTnyI1QlgkAwsXgGEjFw-t-PMWBf0HA5zRi9rr3nec8Uv34nbm"
"tAgWHVZ2BQukZqeLT3y1foo4+1wr-GxTryq6JGOxbFJePwh7tj-OPuM+iWTMjQafKC7M80pGfXUopjtKm6BR+Sz4Yn-9vEX6nYX7jcLrBX5BjJnIhEqmcGKELdFSrJvA9m1l5RKgu7v57bYNwkMePL"
"ydsgsd2CA8OUmhhPJtfZ0AhWRQAdLKWOEsOS-0+lIwRPHpT1RyNAvI30KHaNn8MZ9UD8AYcCgA8FgGskcxStXfOc4zRwiM4VOsewbEfagW1etDm0HEBzBA-rq7q79CyNO+h3fiUEhsaOr9PP12nE30"
"vFQMz33F8MR2p5fBvHniKS6XOQ2pTrzm7BvYfL3m4YJ1iBoxFFB6rW+fDU3vVuSc2QqJ-HdPkYqDkuIev5jnkOcs8r6AqQi9dSrnI6z7KPKbdufYcGlr9w7BfroJ4NIWbCnlCpGDOk6rMO-G9a-uNU"
"MCqMWR+1oo0vFC2UScX1isY8tOUhpd0hT7H0jYSeI5HmmGnLMzFAfTFi1ZjTudbFcNEpxX9VwxpDcY3hDWeM3vhuEOYqu-C7x6jaTEA2ik2I3FurThKDFisYsVXlJZImJnLUCxKJyZ6B4Q7ea3074c"
"8ShGWoZkyy7r3ik2LhA25aVStY6fjG--koIJbHGqUwYB+e+9OEN8uMe4OvQQ2Y-oIvZWyIk63-B8T5NWo+jJWfPztPsN8vhE8NtD3mU8VMmHKnyhSW5YhLItRr3hyrGo1gN1hO1XTQkbdAzVpcZLcB"
"cLewXKX9cfnL95JIPuiWEZZ6ao5pfiusbWlmlopX2tcZhqJNTpxaqyGAqx1dMI+skXhzPMJhi8RkIHitAlFyzPOOb3I5BkxckHygkrfVN2iErceTT6nJsEI8z1isRq-nDhHW-qsyuULbsJQwoCOEAl"
"lFmPcmxhUNPUc2qkSbgpZT-1Gb0rAoWtYSPRCM23Em+4WBEGQzVNKqSxxa32SASvGM6YY5BdaBVisAytZIs4q7TVI16ZYRTGzHsqVMS-o9csgsuhl7RJCOaHV-TcFYlrQdsuUcr1N9gjKV6g268QL3"
"h3OcdG+z0DBZBklIC+8Sg8H1fRI8nXCIcLTqId9J5auvssUYgYcmKqxgD9lho0S57omqa3PmeCZZ+MGyTXIdac+5u3C9-jVqyXfNXp3yc2cc-Sf0X1L2G8cQ16XY1s7EVulWSgsynkHKjJo3n7m5WS"
"icSpH28U6MTQjgV9dpdmCHBkY2hMvzXFs7qrGq1bhDtnelZRtWA0HhGzZJC3j+4z-IEf796+jpGBVv99vkEkTlFqLEoATNwYFJzNRNEwAS-l94bkyrRlZKL2y2zBGWKE6MrMsVclPHjSfDQ5yCjQ4G"
"tGKSLstZtB7W5tHswdPga7DrgF09-ADWdV03YpXgaWnk8uOR2W-yExK0lMST9JpUdFIGk5SZwagh9LDyZA0E+D-ZxmL4aS1wfRmMvYX6NDf9vQSEnxwjGoWAhH9xCTYRiAVTTlHZ76w1NxFeJHM9is"
"rPR2yAx2jvyZggjO5QxxA9mSODYAVIJsLffwcnSoGglkNeTxwQ-7apTm52WvUF3loswgVvNlf+VrJgBU1dHJ2jwqQ21sXzgckUxiy6Bi6xDI039JRHG2nsvV8hKeOqOmsjWXNkzLP7a1xbm8BY0L+4"
"gALQikKLRhSdx3pg+UEDQouJwIp7FAh+kz0qM3kKbQgYezQ9hRiYwMqAQ6aycBV0N3WXfrLOKAAghrIeYiIcxkJNqMFDVulwdvzUDQR50D6fMuZHs-wFOH7f--sVJxytct7u6EvH56FX67Jodm3Kdh"
"zq6L72PxaGj1E2wpR7OWwkH--15lSo2B9wZitD-17dfByERwsjbxvQ0+TwZv4B7zimZakspT+h5d0J7Qg1mEv--YiYGl6HGDQm7Kf-zbWRPSZl3Wj5-kttgkmTn+PLY0nzzpabEvZVG-SQ1OBHidrK"
"QvMqZ-hVhfMmK9mEaQcLj-69FW9zQ50PXof-+xg+bpKMpXMV38wVBzGdELP-9+h6GeUk4lc6wJ8ujMgmrXPsgOFnCw-L1p+ToxUmEA5U9s6V65tzBtfZ3trOm8DK+BxdunLYFuzN4MRNwIGN+ZGyKn"
"pcG3pqeAzaWc+hsY2v8-6zDoQP--YwleHYvWrkxg94tNwU-NSIrgdSVLiXed3ff3PQ0dVIvo9PiXmpiW8OtgDB1Q9UDcKYY37QhtY2Pp9j2Pi8it9cB4XD2KcMHzfwIX86r--4tQOXAiBnleT6VEKe"
"cOBWQa0LWxsXHxITWIhyDr87n5z2I7j2wmAtp3Rmr2SE6MN4UXyMBke3WO9GyxMuuySeFhMHhb--Kq8H7vnvBj75j--BqY0ppXvmg0v-+7DWFVpSojPR7AAq--1Z4emsR8iRBtVDP08cC5v-+7xYsf"
"jRUTt1pU2esyX3MaUg6lQSqdGZSRKvA1vqYmpczmJYpBNyD8+LFkP9CEyI5gPcIUxF7ImTtNbS0UJcXESW+BRpIMQRJaYH+mFDwJCiMQo0lIYHHV+cn8fGaHg4iqwX+DoIevr6usPaWxHKCXf3EfKl"
"cIhbgok6erC0xXT1hnZuHBx-NKb-cS2fmYZgZFDXX+mm-5ieFLgG6Ajx9Xad5FxqKpP9tPA8Xe1aSm6edw4ANJDFbLLZFkc+0I8dx5IOWVJXQqNm67J0JxILLmo4rxQJSVNFgjLI0JrFR-kwZWeJ-v"
"7OdmR79-TVAPncJ8xEUPx87BifU01l2I1M-vKU9haWvQ8ZBzUIicFK5SQE+i+8v4mMx1nGTO9hDqEq5E8sKWQq40osrq1li+YwdDrbChjCIvsr0xXMJ-jMBpk1vsFmYapqST0WusMJNwY4QKkfDYmg"
"slccz43SyyOkGGAFgaLQQlqiEOEKqQ0RrFPQxE1z0kFMtExHBiUuYlwZaraRlCi2AFFoqK2xvTHQsAUtkZU8lcDalVQmpOAEcdcdhS0MPdYxb0w1wwDTQ26qaVqKEIqpayMjihjgURSbmVUVBmpCAp"
"hnZDEqSWOUljW0ouqqoVBHU5rJpV2TxypmphgFOlMkA4piPOpTZLpUwwArY6scM4mENjM5YZccUPTCxY5FHbfoPHkGHSF8OmPFtt9qdrx6GFHXprhG-G0uEa3Xphzlo2Gu1KcnwtZ8Chy5hvZ+et+x"
"1qXHprhtHgXaeWMehZnlDPkHW-HBDru0n1eA8MJY6wwyZcEonbTrthnAeaV315VxJ+I3jZOXLSdhS130nGWnTXYJJoNj4Ww055D0rhXHmczz2XCueN30y4NAdx0PJej7jVijz616dMOG1efWefBong"
"E5U6WDTnDjwlhvDl0Oxz1awWDAOGUce2lsLUGlobYbQ4pppwjj1iEwWhQxrj255cdrQyx68Z78m1CURDXWwIbdemBlnlLj2u+-GuPSp1q748L9G2l0n0rMevNqwqOzJuTnHdtsd368d71y314CU8oa"
"py7cejtve6tAuBcNZx5Jj20G9iyylzLSnHfBdsMK3243lw42yznYpr0tw1lHLrx051xbc9Z5dunbbLKSaVS1EBTVU102NRQQMapjHEOllM6ZrEujie181QYVKsmhLIoCS2QThnAps1lI7armqSOhEk"
"c7ZTUVUIU+glqbaoWSHqfUCRECLIYCGaltkIYWLkpoKFDwTU2qeotBSzAopdDO4cF064pTsXYE4gIcJJJ0LnCJ9ymVtZWBFTETjTXBOIcUM0rZG3V1Q3XSzPla9ykQNijuGEFc1l067m0prSu2a2RV"
"JCtXSksjTJHah5AyN-9W3J7sm-zINvI17yFNZ3--sasEWeXMXgVAhLtZTlSKz-6G506GIivyNOhWvIWGk9xPh41KSmjU7--1YZbZ+iF3EPFQP-784lq57iNGVo6XWzeFx8j-iWsyXJIwvoEvZ+zwDa"
"4VibaJETvYp4PWOidhJ-+N08KYr06u5vU+WL-+3bP+55X--sbaD8OfoZnSqWf8nCqk2LBKBtrPH4fCxag16LY1tq-TxnkBrv+NWP+fhdPFf-8Shvsf+vomoawybb-7kem+fk4OC-8rC8-ZOQbwfX49"
"nxQJWwOyvpWFiu0G5C--W8mZg705Vmi2jNV9NGtxpFAz1qCfmWuJs6sbdsSTFzgUwkO+wtD638mGbafzt+3-Vy9txZkdh5mDn8L-00iq8n--j42lIlJ2J1cNyamJW3KWG7Mrp7dFefJyZ-h6zR83rc"
"hBxcCn5dZuZP--rQq9Tyx+SxsFHf-9iYXo4rIaORh6no5vpbEz+dU80HrVZaK7Hq1JIC-JoVj-M1+lXZfLQzvch8xFsziGBsbkGT3192Zbr5XD3ebL+xcRUa7c9-E5E4DxIhsH72Iyerlou3RYjaoU"
"iueRMm+H-Hg5HO0NurGx9Vw-rbjbouGCYD+rOzyqtUov-+xeipwvFuh2J3Ld8HKHwyW-A6uRns+PL8efnfRl5l+Gyqra4mBz51Q+R4td+DjVuLnan11XZgoM3bj4ocqbpfi8+IjX+J8i3-u5kcdNzH"
"A7yDl9m+xMU9--boLtbZTMvG0TpcELuqNB187k4uLLMY+nl4q3F8DdN3MK3cqu-aoCS10UUwlCYpP5UYYi5C43a3Aydz7vydfC9yZ0LvtVYil0sF0v6M7-5s6fiC95P-B1-n2Qc91s65RvyVyZjamH"
"G4YpyjCx+DQnI4v--2JDx9Q7i-Wr5GIK4E9Jutus296a63MDIV+PwCdiSBZnE-wavU+X9LVu-TsyNPg6j3J7--JnSv6p7NflOFbgv+DexaZ1--jZs-Z407pU4OPhUvDnC0Iz87KSnHt2tfIoZc-Vsv"
"5unUmpc4OeV5DLuYPA3e556lFxHJxL9Vjw8rAjt3cuc+J-Kn3x9tQ6KojlnAVGYqeWopQB7wPG4KcobezpTTLGpBMDxMRV1djcBwWiS0quZcTgr30e8oJq1wsgt5rLgI9GElfPB8WYTJERUVuRGt7j"
"qjeTvBU8d03m-9vZ5mHi1pRgE6-uIZ-bSiDwAElABvNB+WtZ4dbSwoBiIidFE5eith8yHIMYbPh4SWfMZJ-SUhbKGQPurbKToFUS5HCVkcm+GwHB5kwsr+DOzDOwlJlv1Pm8dSf4OPptNzxPNDESFn"
"mA-Axeg-P18wTaPB0+qE6PjLUtjSKJRUfSREJw0PLTsSnfef7ifExxOQAQx3ZwBpJAMuwUhN2tdMjtBX7uKlp3A1GpzptOV6Ot7KX8zLfEZCoBLatu8IFws2lrxbphsJTXEjz1hyY+WnDPng8tzvco"
"1y59Mj2JdOEuNtZmG22GF2K9z65z6W3LHhI9858s+WPTMc+nSfPjvwjTfXgQ4jbrlHbh0w0q0uc+QKM9cr0UJa8g5s-HpyvqsuPDrTK731r2534Y9eF2zSGi88+J5ULdm3zly5zxfFhTn00ZuoT49m"
"6N17E9HxDsa16JzCtLdBWC9JywpVh5ayK93TrjjrhXjbXjDfhwr1wNxzLKCdJdi4Z4SjwTHl0N6vTiceYcEtekcZ255LezlysfTPXqNeGnaWiF1zzu3Z8MC56uM7SyC2bcF216JOnDjhfpKlAx4gXS"
"2dn5xwl23yhpHhfDn2ReelDGU+mEKti+a5bcIdFlw5T5Ytw3N5UEmjPnm4x5vlxveI8eCUveGmnDlw68apafbsSRRdpcuuDwLOs8MdukT5Igvj2piF88M568eecunSpTytHmu+7m2qWhA5JvPpz7Y8"
"uKS1m+nDfp014nnvfSBR6W3lND4ry5BvkVuW-Prea5bFrBuB2UhsExPduV+EodlxyNa4YZ8cO2PTSYTywniu3ROp336bS7JG3XDLXos+OcWz45Js9sucN8+mWmnGO21d4r0DqnUIDLauw5bw2pthrp"
"w7dOMOXAOtdb8udGSnXjwxs3NuJ4cUu-O57gGulqZhxXtxwrz4Y8hhwbQMhDrj0PDSov0zCh8AxvbfaM4a7W6ZnI74Ry1Vu1sePYj7cEzzbJH4LktDXFeGWRprppKvTU52g-Q0Pj2tHonMyXSrQrNh"
"fXW6ZXCZZ9aw3za0MuGMuvCnPrKsK49Sx6dd34deGOuRXwmuJ7UntXqZcst759OiNMsz4D1N+fKz9e0X1NI5RxhlwLbG1oLFjx5bbZ9KAduWhbcJ8XJts06UwLZcdLbhiGmO2rlrVunR0A+O2DbJzh"
"m-9pUwzQSk4bSdX3Wc8RKwPE-2FTEBRkp5+zkfCZ78VAbq6mcthsDQX96wU1pOijjYeDUICVkfA2s0Dlv+3iIqm44BwKatYd+IgiY9uU+jwqRQFtDw1JE-7iUlI0FjKKMXc8KI1T-x1KSpEOpBTuI0"
"jwIihK1HUSDpIkLEQFA-ro2sXD+4lX2FBhv9lbUNnQlGGwdZYfCZyFFXEb2dB2nqS+clATAxeDAB+inK+J5KlGO1ghrDBSQqvlKuuA20n0zB8SDFzkoSudZRy0C62DtzZgJgDhjDET0afRBbA2etBD"
"eIvBeL8R3kNVIGNM6uKR0yNFJlylcECAZwt8jp2bxOLoOXucBiA0nkRDAgI6ro1CAx2InnIe1t+BmRPQqZeXkIX48l-l6Mfyf+bUyOLpvj3+3cpqvMjKd8-8ro7Oti3Gvj7XLPJOAwOCBwKdCChouh"
"50KzVvmJax--7GA-hXQwrAZ7NlydXR9m7zKP--sXeudGF8nB+ZrPMtP-pf8iGnHQucL-gQvi0CGX6GrU59eeIH0tTu92e6L--r1AAnQ-i0sTRrse7s5-g2kmMT--04sJFV8R+DUzMb8yE5SNiVpUgO"
"JSUD8SUI4Ffuy3-zruijcfDA7T8WJIeFHmMnetQf-oUrmec4lMd+tuxYa7NwZ0k2Cl7t4vIHYsN3-rxRuhIaVt-+nuZ9yfTNrvJyn61yjy9el0dW7ca0-h6YwGO96k9iihB2d+D-gW-xNaf9G3gZcV"
"A97gfzKdxo--xJqP4s5zMXydnctTB+jkQsqnw+pq7dFwqMGih8VYpZ2Neqbk95OLnizNuPh3md4Uh-Iulj0tbX5ehV4XX8X0dB--Qxu7l-Dp3fF--4PEPNv--Q--9ijryxFsP51N42BCp8vFxhlWOk"
"YHL26Uy64ypIf-8P-9CkAbGvwcgTKdzHoWHz5oRNkpAtz67sWs31YBLlY2JMNxieaF1Pwoo7Q83iakRanuPzqiNferCzH06spf4ehW7dGWQKP9vejcv8+E38jJ-5M7OTj3G73jxrG01IKV+xYgIOCG"
"Ov-+xIt3rECEjf5wT7mFe42dS8vT4Npz-R8qI+ZBBwEIzywylLJL19rbUMHOx9tnyfjofZV8msOdAKrHQFRVWcZZDaIQ9Lj5RiqH6dDZfIT68iQAJF8Amf8NsraurJOReslNaEwsxTYGHPJfOUo4Tw"
"1QSbKS9zTm+Gwt1ZMx2X+4oPTzEEz0teoDd4v7zEVkGFacO+EgnkMnAS3121n8bIQ2-uMBOlFTPEWLC2FZ2JCyaDM5FXwv18tzsuGj0IDw5TCVMO3lzoPJZ6htpBGxyFyUFDMbpPG3cf8dzNzvOQtp"
"+7mIe39n3dhpPDl1TxXRUsnQjFldSIZLUsXkoKvs7i9pZYzPu33Hg46Ak3FyEKX8-HLCDAB1h4uVwsKPV9Rie2xMrkcVNWfz1zhpZlLXvIF+0hOXpKkDtCfBSgHtZ3vnpHHtPPrgeGvMpcGaJ8jfOE"
"uvLjfBtN8cMMpVYOVMNzDDaQphx1qOGW8TzeXbsA5Sr01yZRZd9ojt05tPtptflrx6Z04Fzfpo7B126444RhlrUsaWTHjgsRhlw4pp0vsOmWfIUpkLV5TBcL8Lz69OMsdHzzy3suw43jXjt1mqphTG"
"MtOYyXW0d82bpwHiBz46a4ddUC2PEGpnPU88dodd65r123x2z4Z7o5NPQDpZdq9Z89edNOoU4S14JyLFdqpF1hxxkz1vyjzsWG-Z5dgKUYVjiWiTvy5jrnhrLCvWXLbomO+XDlK7x58eWXPKlMMcWt"
"Hlk2dz4x46ENrdtZ59ee8cc9LbZcwtufPK3PHflsexPddDty4xUuiW4Zbc86bBLRoGsey4c50ptnfCWGbds0y17Q489+cLDjrwi+kM5dHZ8iaCpvZhRtnrMp8Nb59GlbnPjyw45cde2m0jPtOHHEuD"
"ufGGPbnPmvXrbDm1+RL2GGSvTp2LAOVeHLM+XFNRlxvqx74cAtVbnpPQtc5y7SyttnRtN6Rnvxwa8i0ty3mpM-HhLTI79uvUtsC6LyoHOO5DANemWT1ShdqS1pj05RynbsB8c5nz58JMvbKfQobqK5"
"MnKI9ct1Ppz32x3l0PnCe3Gh8b2OGcdOQqem2tDjl015lj16Ydtjgm-btGjYz14HtHWHbCuPCAFcw48AjgXRsM8NLhk9d62x33emNM7VEHvNdAhh058scbNWvbpjbYwvhnhTtw27T4c+XTN9ATetoa"
"lpDiD04crrzOW69Q5oEcGz1z3TrOM649eDbpzKHGRwPbe8tM8ud+xaa26VmVMAHjroFMeOXDgK7cYPs-Ps8dB6deeezUTlbPbOOOEKdWTrxvvq-Xc9sTudufV7TFOfbh2DgeOVWvw1Sdb9sePNrdeX"
"N7VfWWDDi789OWVPFw0uB2P+42+xhqdXeJr4kLMH9vK9fp7lXf2d-4XV0ki8ZgpB2eicdV4egAQ4BkTwUtaSCoqM6Kv9hKyvKT0jNsD-CxIahp1DTiwIICLtogE1g-oP9xZRt6AzE3b4DSECLQLxE2"
"KG5nKEmAjg9KguOsQ0RNo2MFcEKX+pzmOiXqZgWBbrCVYFM38es8vSStjXQkT7ri8CLlJKkydrovcQUIGYyskK5X+wk6E-twElHuJyf+4nKVHD9QRh-goMn0FZDfCWwFIJCxnsS+mnDEc2NxdRfSwi"
"gcbAZKCpTTQB+h9-ciH2rOTAjBSH7SdI0QEO3vh8X-E9DYc1SQyDz0w-tb7aTpPwMYBoY1j9naAQqsEgoJcjv+Ouopi4Uegt-W0d100PEdB8PGS91GuEkva7b0V7azOR+aucS4PVRfA5ufkqK8GRMy"
"FDgRrJ6By8qWjuSiLLwlrAI9g-9x6KZm6Vn7fVmgKYoCrKsEkI3-cStYCJyQk8f2WhQSEDH9xBDhHM4AAq6lFgQGw+Vm0ALzkcJyxhX9VNe6659LAVRPYbLE7S1jSfAbGGU0B3UQiYFMUACf0ANCV1"
"JubHHQ+XjIXAl1bHliFugnGCbBU-53C3I8QgB6FLOHBmsh535iIH4nSTsaamUY20SkL+jnbyDm42ASciaxY4ATWJtb5j4kRAL+PYuhf3EBC76NA8KM7aOOK+Dvf9pIv6iu6icCFvFQObKshmL4lwBk"
"fTsm1d9Fb4bewengYKi28AwdffdP56KvsGhWjl+u21Of2ozoOhkZzz25o+R00mdw9QGh12KEcja0sNUza-mKYGhuKp5e-A-9xppAXmmridGo47I0QR+Bh2Mnn7qZ4uJT9DB8lAcGoqwK-w+GnISMvB"
"u1qgQAhsZwmGnjmMiRuMKbHtstz8s89CpcGnbnb3+BhxUv+PhNNdpWgP5DDywRjJUwhmG6nwUAPVeCjryjIJEZm0BFgg4SZOo-l7eaBJMJLn2-pJhEdvE8V9Ho62Oi5C1iVr+X5eA1WVmry9mI6NjE"
"NGRlPZRMRWE07b6OFB1ZA3NCdzQWp4EDGkV031OqnKTEamhf29dy0OXcryVYHDeJzJ8GZIVOK6ERF3VtL8ZDsjH-tKvaSfbU8VteYA0Bp8VR0nnOE3NJkBPS+OhybAbXIcNzeKWMtSQYdiSX+c4WYs"
"pbkpxfz+SD5l-b1dfRIP-YcViAOCtNX3Gdjm+uI8lwFfqfjf9j8bHYOQvOFgMyWCqR-2v32Z3MhlRAAwb46lgZ3nY66BB+Bw1PrYGa22vpf72PrFfMwGX7GzoBC25mq+BzD0VqOxJtDyiuiC6AcXqM"
"VY5WVlZY-jzCpT3AVMOMWhDHSn29ZKkcgR0CM8ba835iKqvo6a7npuftqisk0PIMV3c9hJ+ClqOaT89xuK8-Y4aaQ8UEvG4KeLZeboi+aos7UncCu+O+fr7vW46QlH9lWddF6jKeTn37SEUusIQ3PE"
"emiaNsp9tavWda9MA5dOdQLAccJJjFDiNenCefAhkE+13w2rwnopjDnzXSo7ULhXnePbisI1sW8OIa8F4x0x2jpDLty6cI78nkvDNtY3tICO+KTF9r9Bqe2eITy1lLrHk7cCZK4OvSeGMJdd2TM85a"
"YsHW9eOO67D1naXHmGXDfTDhbkGkbceWWvDtrGbz1M8M9xvLqZPx0zt2LfdY79W5YcMddZ8uW+sa4U3HppoWtrx3keE+yryreNlDHPCfGuiu0du2iNjo9Y4hSXLQnKAPy15ngGsK7dhaEeEeXPSwce"
"U8dJjktelM9OtR2x5cpDMLa8Z9o3PLPa2U5lxdNuGG2GbLDOmsN+gFbASyDcR59tEqI6hx5c8CbLdLcoO8N9bGgdQkhhxzvmzNgNNp8cOmGHTPYssOfJtM9I46RjGXEtO2bx7PgfDrznze13v20ith"
"nwtnhwLSqR4drZ8+Ue0TveJdY5YhJkrjuLBzDDAV69QSWydds1zXLhmA9VfpqC8Rjonbl05X4NOZXVp87Z9Z06dqgnXLmM5YqNCy41dM60vJ+ERKXRdJV5ypTOnSFIS611qMdetdz0Rd+nLLNN9IYd"
"eFUh22wpgzv2uXSvGENXyKTc70wXnw7Cu0uwac9JDHh1PpmPSfTlzhxaJ8I48SzSec24pfOQ20svTfhlxwrttWPbKG7M3MxLp14dD5Wve15b9cno8uVt+1bHGXC9Txu+LlDLsV+XLrvll0wTFE6lIY"
"ddrmOefOuM92KcoJLry4Ri89K9eb57YZT4cb47Zxjv1nCfCNx6Y89dL5R1260lmlIV7cMs9e2W2Gu3WrHy6b67tq2lGOz8ueGwQlcuTc7bXt00w25R1qvXfpbna7WDhKW+XbOVi0OWIBlGENtmRS3K"
"et6u2vImKKhvl151GZJzz2rU+r9t+N7Ui-9nWWeum1dZGFVG7vn6gE4D9XQTU803g43ouo5jb4nEcJ+1wdu8ngrJ+jz9VW7HBWyrYWaIA6WmgJraVSg-+4nbjl5uDe51X+wnVMLQnjqAeQ8DOoTKnN"
"2GMN-OxcnVoEdo8RgSNUI4l-g4-Bm14Tg-IQDCoMJ8lWJ5DiCQlBPCjgsJlX0nO-4WFFk8H-golGQirgU58NKyZX38zNSz+zwSjiihMAr4OGedtdxioS5GgUftosJk8qNIcPv6f+twVWlDEuyZB4+g"
"-n+hhGn91hSKdS05iTl5vMEwXxeCqozGx1gYHEfDNlkjtRlv229CtUohkDCAJ3k01wkN7mTiZX8H1Ht9LRUOLtal-cZPAsdXyedQq7QO5xVQNMjp0CBzQpfsb3+8qYRpZllJiEZbWxB9zfzUTG4LO8"
"vKeZ4+SSvo62t9Bz2EeK21g-tv7KZk8TM4sDC8GCxUOIQbOw5iGraSpeso47-cTf+443MgdGzfMSa0kQu9yb0WMR0z+OlhA4IGYi+kmeONEWTvfzM6kZw8H5vrt6N4Hr5NSEoLayBdhgs1-ppb8N+Z"
"+ngsYcg+Gy3+4vb7M43WRUHLBMpBkrylwj54kXgqxEP8BT464zcsPQWWyGWyI6PjbCoYPzH+H0E2zSKK9IM-tp4R5yFYLyE6cwSjoYepeizLuo2z08zDYmJhwyCO6pkcqigk-3maIKsjEgQHqv5OeZ"
"cSIqLcYmfcv4rXbyYkMle4F-cWFIjPnMpbkOXHMtGXQDVNKS46NVN+-vIlkJ19XDvzFPKI5mYvJ8xSxegr934+X9f0eov8zTbT+nw+lYzHSDkPuJYtgz8YAo4LSUlupWB5CXAJiBD5vg5+B8VTflNJ"
"nEBRcT+I4DFskITedfE4kehviJ7YRpIgYLo4tZKJGMj-U7WEWcVhgO5FuKBRyw87SpgfLYwrwIBKRKC5jP-koOUUIz-uNR4KKU+Iw+vl4JAraq3+XTtahs1OEcVlJHwVrruE0U0A1WHwGFkIo1CFKG"
"Q2c-2+Mvw03P8ke-OQLLfwMu+v+2qByOQM1Dxz7zRLiiK+SgBHnauKhgBv5FtsYl7yviphaTrHSZAYZi7oV4ZyGMxUzFDHn-h4C9ps7qME-uKPiLTd3cBEJUR02LNRRCgs-Z3rLX1Fl31-GqTD9LH1"
"M0x1bE76DkdjqOVkJL-NeEmA+zPcf8xk7rjMzDf6v8DhCblMfRpafjktJQNZD+noGdgzIIhvV3Ub-hs5-gq3LJCC6r5jnNzIuEkM6krdNRH5D-C+Uoi1FxnYxuzZbImPpt5je4idGCBVmxI1LyfX4n"
"SCBTHKW7DZXN4XjuH+3iuCJVTLqj-Gwx5Jdb6OolKo7rwgoeUpcq9VIHI7sZLqIfltTbxiKjK6rbGHmxuqwINZKj+iyk2GFapql56KQbvlo5u-dbmNj9rPZCK-3F25KZdXh4Sb09lIRQBpoFwsSE2u"
"OkE2wMCuYYbYrAwFIwBpCYWJntHzHn-i7Bh9dsqbCv7ew2U7s9h8hm2kCD7iAtJ5lP3-I2qInOmCYvKVBmTvjluHRpo3ZpxwjxWPCfHOlM6Lm8cyw5trxs6rVDjYZbKPCeMCsZ8M+liLpsuHFrQR9J"
"WKk9s4A1uNodcM+aQTXfVsp7apllwxrqVXgxcd+19sA4WyPLbRMmeW3XLLKGGDWvtd58XbWcLatiU6YjFseceTdCppx5jnbSVedOLnmVLb9Gp2PWJ5Ez311p1yv0LkvXXog9J7nHtbeEt+EbtOGCQT"
"0wxPcO4cbZ5UXUCIWBKT0turM9LiWSXVTyTrgkYaGgzLKlyU2kpK5Sk3PKiMc8ta2SUpC+muaY0ZHTsYWSANAIJAINVTJEepcDDVXJZdFcSwg7gGTKhd1x3zLJTamB4kSzTteYFIq7p0T1RWOSO0lD"
"QTViDdZPTSxKwAjmqitEtK0IjY6eWkxDuYQ7KaSxOosem2GuSQJowTMaSZwpI23VBjlqFRGlQXroTHdMay0w2sladJQAt6yIZQ6x5cpbUz30j2Y0hx4tq+BcbBBbYH0mmNdBHllUSyztpeCplThLDD"
"khLovNCwDXXSHKG82nLlnzjpr14b348cemuXZsqT5Cu2UqRBeUOuNcUrxRtH7Xmcz5NfDLjYZFWQz0XhtGmnCnWumxLXeEuN677Nfg+2XGm2deA0npLj0CkOQNjlzpw1EmY+koZVS3RCoHMn0yDSu+"
"Q8T0TWpdez9j5T5XiXEybpxHnlvwPKHPDnusxV+sMa1jDeHR1326h0NJcg5459OUpm94WmfHXLhKcZ0m24ur78MUrllpUoadONHzSrYWbXXjVJbw3gE303wdahEG6HZwy41iqk9nxnthhtylDgHFd4"
"XyXfpkj816rjuoBlvwymOesukeG3QoHhXSFusw07YcutrcuG3boJIG-K63wA8eb4tbl0Y9uo25dE2iUs89hnj23Zd7P66600hFK2pDaSN13R4ZSQrj6yViy++ntK09U1M72eVozuX9dbWH+45Ds8dq"
"Y8zPm7sTQLkQKH9HHKkQ-fRuQ52Gr-5HMf7ja68h8niue2F5wQzncfc3YmMf3VjUzqSQUNzdQPqFFpzreZRr9rHEItb7dq1UQ97tx9jh+Pii9Jt9jySN7T-XfbS7Er8U-3F0xHjPRWg5yM8OA+mK8D"
"WtBUugpSt0aR-jJB5bfcfjXV1LgqPK56BGiiAIkuXK8Y-3HBWrdQLyFAuPtsCp+MjuO+p65B8SK1GPq3ltKeCnXYin8Fo6CrT59Sl-h86p1Kg-7ftFlA88IBuFBOZk25Qwzprj+9-k-iO8+Phjyh2V"
"wev7etqlz47CIB-cczmPW2gxzsEwTSXepJb-MZX4vqYHmZ5+zq7oM4queo0U9IV0D-CSkpsHwGx7Xc1mu8d89zbutbTP7j+1mb3TSiUUDVYMzkRYIiPfwUYY-dRmO6G64v+TofYWmod5957H4vIbmm"
"P9beq-Sh3H-4i8HBJOEkM-uIUQXSSftuZzc8-UyBCxOPfLcOBhtZYqZgAPLyA6nSIpUAL03H-k5GeZEAfk5Z8PLraXyWfoA8KUJlEpNz+CbKXKlChfHQTw9bvr-IyQbw-DW+joNSgDRmkepEX0-ASi"
"FpH9xKsJ-japqedgf9v5zpC6JP8BQVz6DUt1IvrOAqKvUYDPjai4uL-iN+VCoj6fSm9Z5EWG7lwmZmm7TlbJGn+33Hy-vuu0ktI6aCxD8bfY9q-Q3iZMswVbamvHm7BnVNbWogfhbC8tYV8hB4aNo8"
"OyFQa87bUGnp8nJyPKtbPOwyc34XD-53k2P2cQ-tvyum1XpovAlwtcHszAgcGwcKNgl9M3OLq5j-K4D4HgNAyH5j3f6HwvqOCIlZkXr94LyX5ygG6hMLKH73sUKi0kI8Vv6N0UVjkJTPXdaM4zSVcw"
"ukZdRAulEzNEAV5fS2EsMqYEnpv+Hm0FksB0UlK4oVLNKh3z9o5WxpUyheejfouH03NaeqfvbfYy3MQZ6YjKRIVkRf7jG4gyLWywTsv09G-uO7nHMfm9gG0aqo-pZd-b75s5DlOMict3FxRpMs+Qnm"
"LyyhPbyTtsNMIkIID1y8jPt4ws3X213aTfwH8jJVUvxUSjn9jXcLz3vaDfSZHLc3UKKo06LzG2yKGv+gsPa7GuXM7-S3UopGoyfo-aa+b30rioQHh252MK+MmX23lef0CmzNI-t-n4pN4WktVI8XIN"
"rYd1eyWrnwQshpKN02Hgn9hUe8ySVajhvMfA9ZK9KDafVNjhw-D-47svDYQxX0y1m1VQokEb726x-r5rNDwYScwLZWn-SU2uKFLCqSRIayMh+85n302IIxpJgE-NQnB35p46ghLoluZBFub0pbASyN"
"QmJoPcez4H7PQXJxoctSKfsJAMoLkeTKI-zO9tVfFry5YvmYd+M-cQnf+yyQrBaeI6uQf3GMRks-TZiFsuFrYAFDNN-K9XkQY9tJzUqyKdTHkxP00mSsctpaspfzO58r93+wwC7pdFJI5-S22Sutz0"
"34r-b5yU0GaQf5XSv1vC9XdPy8+0d+PF9037YceGvHKiYYdJcpvxr0gE+cYZ5s4Zz24KBXvel0HGA67XLheGu-PhgNBph12ykLa9oNlmCwvzxLjbfegbbW2555nr1LMMBDCOOoYbBHpnnk8t2HCute"
"d7lV8s41WJ70XsKtrDproeemEHpPXjjvKtVblr0Xsd+O1M9+fO8Q543yxynw4Q7bb8YdRtLKVDyzLsd+h4z2KTbItkKJAe+PYctc506T7dSPpBeUeHAu3Ou68ktq-LqfXoN9uSN2Br89QGGj58+ufb"
"XSCUs9udVwvtyMG2Ltu07ceG9eZvo6Nz16DodeR8cYdUIcD7KE9LTtbMtwlDbLRup2wlyYqRHE8CvEFy2Xad+fHnO7ZGtuy9es9tenFC5KtT25RgolCmeemO2nLmtK8OSjkGN4Z5AuvJJ0baTE20aY"
"Tww4Y15Y66Ve2e9MuM9Fy2vz679ZaP258BHlLU4Sz54yjhvvwtxDkHHnnu4y67deE+uXGSU5usueXC+fWs8S4cO2RYEvDK1YcBXlx0loN9bvTXIocCw44dsMMzugLy3gW-Km5smktOQ8+O8DKGAXnt"
"bWl1vDY7cq825Rfna3aLLnWHLlMpw6a8kxyzl14zm2fXHqfXZ+nSeYJrhPbt1065QwgpQ5jfgeDcOQNbAg0tXjx3xej0XCtLw5zbXl2nOWKxWzdMBk1opx6Uw2PpY6wuXbsGefTjtguUauNOklVunD"
"qi68V6U7RKd+tBr04Sfnlg3bbty44cNeM8ueQ4ZCAhg-M+u05843XG4bb0vPXd+Vy7BJMudsYcGz431hli+cbYUlw7WTdmhpLJ0577Y3wSmmO8t1hWOeMac01hHnEM+eUeOqdsG4badk58x2iG5B1Z"
"uBW5w45ac+fTlaOkd4VbfUqBXAtJ8xx6c9chK8q1nS+PTt1eKoZSmUhf4i+yk5ALKXlASBnnCVy4kq+Sv6TjJGj0jmI7yWAXX4rNf7iCex2kv-uM3-fcfntKmTt-LXAMB7W-lf9XOhgC-uLHOXc1df"
"G2-5Cx2SmfmtY-suwt8wi2Ao0DaHCC++ifhtRVjUlyfS41MItBdTGAz6CQPywtVrQG5y9JxiKTgvmoCSwqARyPJHGfxX8Xuhhi1L-AZtXf7j1dGcbaGoX29yYY45-C4d-NwRW3bnaOZ-nqroIpMaRq"
"Pwm1jZRdxCETLAolaGVvwNeXDr8tMP6j9BWo35qlkHu-ADdADEmkknn8QiiL7zMfiP13uoWpOcdlInI5lfvrab6Tw4OVdqKi84o3HSjchGczUt-uPVZPkv9xUsDSaTUoR-cQdI4b-ba8If3F4-h-O+"
"dG5HYORSAWyQYfka6AzMmu6kDO4g8Y3wrYRvuuc08M-cywn37XyTi+Xouky2-6FS85Rv7j-cb-s5YZSDAMVSj8QbCELys-KDnVQRr3VJpvtpj4XstY8R-jMh-j+5yPKBzBX4lrDxI-2Uc67Brg7g3X"
"cKXnyMbjfQ1a+DhEg4WefoPFhz81heShtetbaCJ8aaThaHv7jOQ0gh18av6LRvId18DCQOKisLJChdJLFd07VUxcwyV+Yhv3t2uf6GMpXqrzZ5zxPMwmUCGaSqWJ35qvmWyqPt7Xxft8y9772Fdhme"
"tHPtY8f7mieVzjspNabOY+Y8ZlL5Nl2Wch47KodDGP+16Ipn-Ggxvmm28xKOWVuP4GGrnM5XwH5K8xkntJtKv7jKa3iPTaJEP7im-2-NReJQm+cmaxCKIsXWm+8YdGXXYkfpxBhoktWOcU7TOIRBXC"
"o5GccPFCqFBhtfonvGgGK4Qd0buXueJdblBUPY2IxDlMng0TukUicg5-E57GhbLfd7P0iiWkrd47P6jp85zoTHu6iunEKp83i6dT0pEGG5taQ0fyAe85yyxOqxQmsWtCn6wBCPWInATyBbtA-OKgR4"
"yTDF7vhXGYCC70KRfEHVoFwKKHiRQGJC8OCWG1lHqOZ5rNkHTeoWScYPftev8td457VMrv13lAWCSkh0wDDnU-lihTnmEjTq3VNmObwdznV8FFUDv8T59A-PYZvEaZdZ6lgm6RSWEAnXAX5jZVZtc8"
"5faHEYLfwwNh4uU6DanlOBWbA-SLhKuH+K6NDQtpc6KTs9Ht+s6BUhmG3UYRYYKbp9ZQ7lG90A93jNbyUQJPkoNXVsyqE7nO3tvjslaBnyMVG9g8RVrg4klblvwHaOg5HQf7bp63zGbhFA0DHwqGxu"
"5s4vPypvKXkRhNfiJv+chP9xj02wXlaT-cbuj6MA57TvSwyp4v4ab8ZoE2qolpvDEaSxCt5r3E2-MWeUSsf4fvCy9IxbSZwB56CYm1epnsQpfwnRUtAOUDm4oneKpH5quf115OYu3CLaGJrvcGaTG0"
"m-uOiuep5DkP9xvrlD-d4vQ+G8FYpkRmUOzVT5XN1D1Mr-aS3Vf7ig-rfgIzx-zO2GLLRVfx8a-PTXTUL4Hi7vw+x0NAflnlPU57giQv-lv2GcZWaJBUdM2-zQ+yTWW+asvRfTcD+b-2lYo6vE2KSf"
"xdV1N1f8R8pIfqo3Rx7OZzLNP+vyWkeOnDp213z68cbBrx14axDSp8FYjycNsMd9lgC7yWfYqJl0THrrrnthfJ+mxcKB240jZGOs9Q5U14rz7cOMlvEcgy6UWnDnhSXPiKW2tafSHLR6cLYFxLWsSx"
"20k27bU2rvRC4VUSRV5GOm8302iTbVV5BE5KdYsPOc4C8+ULakp7y4pHKnbTphpZF4c6xBOXK8umWPWYjg1YYYcLrfhiGmlJv14MGO3Dg3G8t+x7NpPfhDVsteO4YBbDe48cUwjrAa6z6dIZ5ytG8a"
"UkGbwHqLReOfThyDKe2ltp9rUo5Yy5rz5BTkI8IuJ6dIJ17U63ul3o-PLbjtj01ZtWTSemuJ57jvS889ZcCwhw6Yvz4PiG-QNYdJrfKc+mZz0pXhxQ8sZrdB0zpuTbhwTFevXryws07W3mL9I4c+QY"
"wbPehB0wrh0LefDpxtyWcce3PA804uy4dL8IU48+C5qlI6Yz0gohXHUiFaILpxhiskTceKIBqxUzWlkrujLPEWC2qy1xprDyTVRKnqKmMZCkKmwstBkSMoUWOMTggRNCmGVlzKbDktdcBUqQTMcG11"
"aAIXBBRXSR1MBlxPpNW6m50ACoISJiBntgpqJdGdEdlrlsaaRoIg2zwz1IqmjnIVBZaaAmnCewdE9jbYUTXTUxTHWW6imwDIqQoSehZK1jVQOgllk47lKBQ0bZoZRHTVGk0VBmsrjGOqVFYqWSlrhi"
"DMms6TDQltJLJIFRiWRVVMkCIwzgjnugkYimecZmpgOKyC6uQscxgRRzT0WzRQvGgwTEsqSp44p1XRLNXMFrmy2mgoBQaO6MCoY6zXEikGKGOS2WRSxUorQqmaqSh9TIK5mRkjG1wysIKmSO5Ms9oE"
"VWXGeqiQzzjoMJCnutoqTGRwbJJZULRPAyS07px1U11ppqtYRlK66jBXVCck9TZFWRicm8UpUGrKd6gJKNH++bILdFAnu5TK1LhgUgTu8A8341VblTARendpXWXTcawzmOTYEgoBYxbytExQRpPSYM"
"IylrvTNG04QIFzuW3+B3UGOR8LD6DLjk9EWCBoTCZgAtlioSChVBwl9Sv8vgxHP-j3kEmVKCC9qe5S-ID0p1wTZg8dLc9hIplaGGxARr1fa4cWxOMQey7KEclWqcEqFxBVhz2rBLKZg6TV21RYlK2f"
"uAxLON9yuSiFSneMZ0fLs8LuSqhgqNlY5kwfV6Ou1SL3jhzhnp0cdVssK0XdrgEWBYtUcVmbHYyJgwZrRr9GWa82t3i0yqk8xlY-xbZcPycFupZCEY7PQtnMMUcDMGp0q9R8gxmoe71mGCnHMjhZIo"
"92cbkw-E028to4T9lpIolhAJyeYSLUBlmn9th4fjRfAVlFq+3pNJCJofU6Ls00E+lkWJe8QiVdWpmA40j2sQB3j3ie6PAWZ1cwuCWYowIvxuOb1AYmQcPgiyQgnR-zuc+8US5rXr9f94yKgezzAuS0"
"MOC1-Er5GhCNpSr0FJc-jIGEY+mdvqvV42K1Cs+X4MNXB5gHZqhoLPMTJ0eAVYdAm-g290qiFXahuzGIFG82WUhLJJnANAgFdmKDIZVUbnA3TxnEwonCO3YV4nGMHRuM47rfgHJKGjJ2TYUIMTGIy6"
"CcDjHrkzVKsVhkWdUKIH-YAS2zW4op8ONvX-eJ04jifnfXaPJJOgyU7cOhtNDsIms+8Ywy+HaQE57Y0exGDtoPMMQb3Hv-Bc8mts9n0+mZ-FKK2+dYakW6UcHGyBIBj-JaZITEEjnXKuimNjxL3iTR"
"BqsvKczxEtl6CoXCleyOHSe1imR6S1g0mMq47mtFRTUkQqsZ5D7x3fI-dSrWEZc0ldRnFak8cscCn0HX+Xxy7jG9cHtm-RS3J7TOFe79uxbEUNukIl4IFW2c3g4oqpvRGLaLoA-SQZJP6JffGarXq+"
"2+JybbwZerZWI7WQ+bIYk0aCcad4wD3jwLVK6ZsvHJX0iF3O7xQqQaK7L7xC63i5WIFGDtMFhKc+hYJqXIOmbHKZq7xy2XXTvXMZak5JTI7owbs3gN7wDV+d6jNNXtTDcviLN5xlQgmHrMV9nnBOt+"
"owHpNutdgwy22FIkCux8xCglMnbv0m9oxKNJAYcKR8sgHUw3RgmwIjuFRPdsKmMPn2IzWlMpjNgwnDqGH0ozCQVmGlfxK8h7WtZqALRMKbSZnA+TVYZG-VTCH5wBRJPZvhwKC4Ei+qqkFLAxSOdDt3"
"LNOR+Kgt3f2ygZvY6mPDQ1rw6GZFn8xjFcF-lXK5xHZhXCdb+7213eR1URZxCfGs6r22BZCt-TqVzPE-RZOGmWaMIIliGJj9oE2ICe8K9Q2mHWkd4t0zOhd4BQoTgNKb5k8DSUJmKLOj4hzX3jOpE7"
"vPwMF2H5Xjthm54kEKCUz4rILk4vVkELcElyFu8cZjqHQg-bhdhugHOYFx-rfvE6VmGoQdRsWsku+14BQO+WqK+FYnSMkgFX4HSwN1+iaZy6KtTmTUYLudTxHFPK8e021GiXL1NaWHYzvvN5yi0eH4"
"UhhRd3tAJSs61OizpwLhXWrT7xCkltOA0ohuQUKX+g8erJBjK1+7X3Acr0nO0y2PIs8Kk+ic9uHCHDPB1lM91pvFq9OJH1feecgy4cMd+KjyLKucuVuDbzCe2Ok+2Q167UqXCPI58gxO2HCmN1Ttrw"
"4QvvdX657cFPhq8Ofbbpytuq14DrxnlhwwzMAhXWHPN8QbQZOuPFBHLHryvy2MX226rdE2thHecgxrwxqVc586deeka0xr1vIo66PxLgGuUMi4ddS7Zryxz4y0fTLheWeJ86ENZ5to9BwKmHS-Tj03"
"ifUz17MGPLXhyl12ylh06Chyx3x4aDU8k47Z9Omu-DQYwhfdeiPpZy4c23154c+vPS2ckSnKvGU6BkkK67VznnkVL9uNtqZ2eB7lkB6dMuWgjjTp1bDGMSjz114RSUqc9ufHpp1zLeOvQtRA+WO5wU"
"912re+4V48Muu+wctegJIR644cK4cGbQu0O0R6N2se+iw0Tj2MY1hxfU90UOsywz43HXrw6YPlRI0TtKeOmrrbcxtGG-ONcn10GttO2A7DJVLgPTn134hQ+kY6v0ry1LlaIYprvuHIeXYeiW05ALnt"
"27Z8+hYw66zj022beQ9hrSM50yUc+Etd+y78de2uHYK89MEIdLdM+Llz4bHbptxyjINsx4BnfVk61HCkRy7FiFmheHO+t+gS3s+fG2O4ZPnbnKcO2jJN8GVYVpznjCVOfYecdaGZ256xx6TcqatoOX"
"Go9I4gui4pyOnXidGOEduJ74nxfjaELL15adA678sJZbW7Triy1whnqi5Gl62rxbpleOh3jJl6WWvbg640bjaV0DfhJeGtueXXPHnhq5S69B3sj3xUunLDAVnnh0z3Io9MOfPNrZZHvuOW-XTgVJ9I"
"zLjx7dcr8ywchww4BTnlCM5TLAufHd7aYbde20M7Rz5w6X4jvDrv1KuGW2969OhRnoxdJXhh1j1yrliuuh34ht1ysOnHPKG6zeNetKn0KceQ5sbNWlZlnxpm5U06yKPQ+elSZOKhLLVum2YdjXYxk-"
"TriGW9SycOOujS4Ux651Om3Se8je88Jcaxrw41C3TrpytHpXnnxrXG+uwkXbVLbPCGPUL59Mcoc5y4VynvZq88bvTEVhw2c+HDTeWvNk3Vd6qXW+ukhLOY5TxmuPLa-bnqMd9647JacKbnDLJgwDdM"
"e3aLUjKUufSCTylvlnr2lxke0WjJ8a4JDPKoM0KYEtkTMJ7ZSU21kuruisoZEKCaJMD11BqPRBRVbBEimFVi5hyXShasd1SbbKi2vUC6iuZt1T00OPQu2WeSWQrqTAmgnBSiZcwaTljC58ZZ6IUWKM"
"6WVcbpxpFWuasCp4HIQkY7SwMBRC4Z5n1BugXIWOYlT0JtglRSW1p0yMjpS57I7EtlRPVRcWprHUy2LiZW5tYST3DI+R4qUQVhENwT0tZOxMtctFlQK4hpKdU9LKSJisldKeBJH2LjtBZWOmimBUdN"
"SbGuuoUBMZySsMCyAkC447S1FjLQt8lxaY56bXwQhFO6sscF1qyQgWUqaJ5n2ESyykEDCkgBFcKN7Y6hWURPrbGammV5XpoguI56jxytrgM+OBy3tQJpiOVdQ+djYKUFhjWKgToIqEmnWCueZzXqrU"
"iZQqK3PhJOGqW61q4FNepNMiJETLC+NaLGCNZIyeqoVDog2wwNTcfXPj0FtND4V5Ny4csbvxlGGbhy5Xq3HZsg7S32ik54XCddetdAjaOfHar9OuPMOd9wGvXYOPGHHlph05z4TOjjoq48ZbvbHiHO"
"vRxhqloc+OOTdNplgu9Y5cbpJdMst8uMpWNcuzBx7VjQaZ8pHpoPO7Nhzy358X00DjzCV6XnIcteJZda7j27YqO25NjsNcd9X6XpsGw1DcuevKw3lvK7lYJNZ+U7X233n0lvw36H05bJvrj05dMroX"
"EKVPOYzVkQu249OuFdrdOM9ITWVIYnffG+r7cW148rcumwPjpSHbpsGi5balYtcI9RojQffhw51znlw7SywDg9FfZMmDjvm2cC5tjvpwUj6a8A2w5kXPbnk8uMduZQfOuvCi7144cbxx4DCGPPl0jp"
"LU7EHSNbBbjy6ccEJtsXholSEX4b2XYOFKZaCEEwxwCYE-HakONt78uy14hwrn0rvrfge-bZeXFJcITx7desg60auFr05dOcOvQ+ivltGx4ofDSe+NO2JZWmnWUBGGOwrliox02rG2ygcy0Z8XjSxd"
"aaYy4ZcCyvXXWu1L6W36WnjpB4OvUZZFyDR9Ufhpx0qFq510nnt2hOl6V6ZccGxTVOowLfTXC09ssrphj123hwgnDrThMKchw0Zc+kWveuw8tnZbdM2ilJ8+2WicenZSrzMdOF79E7XXHql8E7cOOZ"
"9utcNZ026TTF8ac0zCs77W0GYavPmO+Ns9s92N9empqWmvC9unHDfp2HC2PTJtTHo3HPhHbsW8eBy4Une+semh5aZR3Hh256b2li7549eupdZyy35wTPgHbXHn1lLnwtvn2F8mwAY9VGB8cez724vT"
"jhHtxWPDNdkw5ce2vEtMuEIjGlqYke-Fd8eWTE-AqhPbEM9uHCXZNuKLbLpbSGjV621vC8dqVSoqE4Y8xrbn0O1eq8ZERY8+mlemPO2ELrnLjWw5QPWnHNXQ7zANn1lfINox0zG2sHGUchalM4nOuu"
"dahhwnvzN8qU10gG-IXF+OHFuXTPmHEcMgzy4nFN+gco4156rrx5mF27c+K88E24Tx069JPz2r0phW23G+q88uVKbBtplhxaFYDZ2Y3yu+-PHndeQdgXoDczSS9IVXpzVxXtDbLkyYR3xnbadeGjT4"
"4wXCp4ccbth2vg0LMDVWdxjFzJ7xba2KzoPgMfgzVLyAICB5ONmPlwKXdmWtemCpijj1RX+LbYK7fA-EgMCZ67v26JX0kTRDDahM27zIppEYZotVYLMy8xUmB0mS3MoDBg9BLwDnbKqDbeGa6wQARa"
"TsGL8pBJaB3sKY2gour8IigLz5QCwusyZTiqsJ7aMSpMg0dK0TZI7xYu2UoV3c+MsOsCXxJm9uB+30IR9u9WgCXc+x49kO01JaZDnM1JG6sMc4DnvInjVPaVfDc5c27DoMzcC2U7O73Lrllmm-juN9"
"gw93khtploYJgbd5QvzPT0iQMj8yp2Du79XlYZW03kOeKBW-VsXNhaggDKE4YRPEtEY9Xq4QXdg7uKLCRjW+gsOMeBINActc-zEm0iQRkIimCxwZu8kmySQ2BkOYH0R3e7SoZSlkrnbbiA1Vimlt8A"
"s9C5APtE1WShV56bf3GgYK9welci-SjqwddhsrWjqBL0chnOhBu+TtY4PVr8tNKiKmxHsgxq3McA7Rmwglq39x1EmTLWNeDwXMCpfuKV5GpyEPgnnm0-u0Nq0V0Kffrpkz-3EU-tTfZf7K6nMwpn2a"
"cW12ZfVc6cQl8-uP7rkFHwLv9mWlTzTUsWnneKZwYAtNAf-7je-yP1RI7dBP4OiVMXa4B-csf8CBeTcRDQsJyj9Q4RXFznw9wHkxzYSbRZLkCd+fKNqARFA8SjI4bfFiYo-FqD-Y-6WTHlurc+d2CK"
"hxFSB1Z2m4TMH-LeOGUGJkbrnRc8DZybxmFe2MMQm4jCMFwRPJznCP7PSluAXio5t99y6Bw9qaP12afzRvetIPTKB4NHHn1SubvFIi-vE7CR14jfJIaiiBRQAoablWh6SURHfeT1OUfsIKRUMNBENF"
"MJ31dGuxe8R4ODLumj9VJaFjE5xEC61X8I3ak+8jwnlW2SxpenVoXT4IdMaHBaQIr4EiUI5E6HHsl3byGA5MhzteuLKkY+Nk2z9lDtlRAgTGJxvNxN1BHVnnVQDJa94j2VIOq5gCXrdPTxhqVsR7BA"
"5XqRAXpVIs7xgQ+uyLC8yDCNBscywZwQHHILRoAzEo4c6wkUf42QWy5pVoRlEh66yXpAX4spLu3Vb6ibgoHKAZB1VpPvHgIz5+kALg8XzbCwktcVlbYJ5VXGDJrZHxRKcBwOZTFJQoGJWRPIA7KjlQ"
"mkWrRqq7y4WGxHFkrck16b2FJE2SlG5NktSC9q4PzlBNCwi1Iu6NhyBJFIAD19QHOKt7yukoMbYSP4XfL4YT1BgjKPeLwTp5iAG5gmudRFAUvARZ6DMiSBHd+DI4DqiSguLJHcpQsZCBEeHage8ePa"
"WZiOtwOx0OIJIq1GwNsw06jKLuWKflTr0laRdA4XUpneFAjkqKGvBFk4aQEtTlwc5qZRAFXpVU3eVfCNAG8CDzUcS4I4L7xAAVAOvL1BezrciRMJS4sNCUbBG+Eqnmaf2TFg2Aa0KYO0FhlsuULdes"
"QmaBMZCjy8FP3iCu8ufKDURwW67ItuW3GhV7xmvh4GLYc8bHEWnZZnBmFXQ-S+2axPhPEZZUL9WoJLhKBSpC-TcmGUBDeHQ2Gg5FAqSozU7qR525eGMOXzkQIDAV3OghGIun+8Qghh+0sfKGMnj3iB"
"xoEm5UhvlFDGLPDhC6ypE9lexii6PhKTAviptEdUxQJvRY1ff-m1GnGT5V-LJX-afPa2mXbM+x+af0RO3zFZXgcg7YZogDHZhDqsyQtMNcQV+TelR8NjaFf-7inSZnehWLkjGa1yUJfmEnEIvGug9-"
"p79-L418espux8D98kE+hCvyD+40Od4wb4lRxD3OYIiqjfCi7zn+4uHOxXxrin9rKB7h2iRjNP7jL4ghOg3CQHn38fbgjHTVKB4EcRcWdeh5NSgDqmS58j+9f0DM+8QfwpREhsyJILiw3Wpq-5R7iS"
"JB-ewmwRa1ynnHzHjzRehdxP5AVCj9V3QTJOBcArH6PAcFEsD5MJXxyrWRex+BV0iSo5+tgb5+o8LBCpI+Mmw88f239xP+8XDCvw81hu5mzgkx1iEl-2CLHXxx1grtCAqx1IcAO1Y2AIftQgu+TkQz"
"dgoN9sJEJootI7a-9kMWgDpjOWvU-qHPqjfEwV1JRp6lLvIINjBFiw4kxoy-uP4TWiTUGbYzwOxEPalg9MQB+WXT+49wRRyFdq-uMGoeER8gzTXa2J-P4s4kiV-YkgzNqns5ToFVUOrRDE8ZeDFBz7"
"+4ywa47MdnkSxrPd7lXsq43GEwcWFWpEibX9R4b7ISFjbfBB+4bB4Jz1srvwLYosWcwEmH+Tjdmc4rHP7C445644fyUNwNc6qPIOr4-U7QKGXc6d8l-pImmZCYlAtyfnZvo-gkXV0-OWhdwcFP8xhY"
"oVevUgyyTwum1WRx4J7Nq37uwgIpZJOjiUY-svz8I1v0E73DLPgYSqUCPX0jdqS8YA1257Qe1ABlsvkc3MuZYxC5f5MrgHym0H+4hcO28iDItuPVv6J8e9hnzCrxmewEPM+MejTclEA7kRUAuvrXJs"
"SrBs8kgbOC-yqZYKFc-EGiEB1cMw1bTyAqWLEGu3TBQK-nsw3XfoehWweE0yMx6A4c1EqBXT3+4gi-Zun71C-Yf7f2JrgKtgHV+F+arlc-ruFZ6mGfSnnVI17ViX9dki5vBkLgoF83KiAtDDJL2j6S"
"Xy5TwUY2B1Pf7iOLXuDLzHINdgu4YinEZNLaMT5WZ5qRfrIHoEZaZreD+xDvUPC5OH6R+kma3zpVyYouzoPHnP75-LTBa-T23k1bKLXNsUgY3VrGDtyx6J5ZCMC1hwy3IJ2lV5E-srqcuF09pRIJP7"
"n6BXHxN+S4YFY9+F6kevBi-Pgir-Nw3gqrwLOhc+to6A-lbM18-lflnCxB-GuA5xf60Zf3GjL+MMMFFqaYTr88gmYtUuJT-XNOaIJdo67hCFKXiDYFwQb5wdI7cR0qNN0m3EH7PIMoBHfugQa532sR"
"q0R5rLh0eIBTYZBuFMkih+fq1mA7hkQSBEfz3gnsyT-Q7kpdTtXwxGM-iZzkMtDW7H8aRP7Lk2kRQxVIAwPZyLjVDBCngSOoFupYgiQT3HOP7Wf0KKjHPCXK+8F3cjmZqoACJCL-b4ejhlKgIMN4nL"
"zPoUmsSrxKHUrIzj+k++jnxSj9ZjKJwIZ650VSgMqHdEaf7jDygQU+HVoy8CyX+pqgl-IefKSBr5T+C-xcCEKoM-3FCFETY-d89izeq4dhFaDwmtFdJc+5X56ILkR8ySCNw0LEAX9nuMlSB8aBCioi"
"AUuSEaM58IDaT5SKA4e3KfBoyCBw+Yk1otLWCgASCmIZjqcAL4E3VwFkyGHpfcjgsGor-cWQAUg83ABCDEZqEJA-i5Cu-NPKaUCvDEmEUEYhHOjWAInoHbXxt-nLNXT1BPjTKSwCbSdR19YRG6DKnv"
"hLPCDQiHKykyAvhqwBR3MbFEgZwUGdhKQ0TKfWlL3P8Thq0uSvQAphcnuHGKIw92CsaGlqexldx+uzIHgrhDzVjUgtRjzciuwzSzwKA81JSykQ4PygrModGGCay15gtYBglqShOH1Eg8KMgjZoBh6y"
"jII2BC4ief3HBBk0waCBAAX1EMC0xv87-t85El7GGR6UHqCAiNqIsm8CyrgC35NxYTZksmfWMk+E0s4bQJU-Jfth5RBoEoyc0x8jB6O78qvUNIy9TGRisG3RpIhHg5NHESvjBOeebMIQctJ-Q0ZLBy"
"P+1gP0JQK4cWdPeZCcMH8f+V-yQVaLAKKhFHgnF0D+43n+495QA48D2slV04lDHoFjTN5--U58F4VuFPnWHQDPIQ3vGvp0TzGGEs7RfgqxcMyNuHDdPAuFUTsAv0r+YvTOKfFGLV6nswq+yHrRUOiX"
"TpSnSdvwP+5FseQBC2b7MnSAjTQ8Rf56FXJu-uJ4KEhKA6ulFjENVjWJYWQHS9h2wGwgzmQgxAFj1j+rklD4+W-3GSKmJXozCg4X-KxRHq8ODU40GFI7xoHEJd9m4uhYEO5i4EKmhQqJl+xFAyce-p"
"Mclv6mzalKAr+3hIl2J7MojBwyDf29prbkUAx1wKrv7RCWb+38YCBNlwkYF-Lz0tVR2SBMhO068BpBm8iAJ4wQvy8YJsTPvGOh-0VI-uKkOQgJ8CMNpfPd-7aq15WXVG-KJVSCvQfzvyXXRgRKA+aP"
"ja1Kv7OFxYu8J-uKeFolvVFciPrAmy6lhXRzn+xYJNj00YeIfJOzjhJXBxEMEd4-t7Fe2cFrBkWYmJNQsU25NzAV88FtWHIBr7lUv7iNMR8JRb+4UmGjx8g8ng46Wu0sevooscMK4uIAZRSItrQUmY"
"jrEhOKNxNRYrsPHFB+xVAa0Tfon9VYfYFjOk47IcI-WYgMqmHTBXmw3V0AiKmNV-uLKhwDoSq40CVB4NmHmBICvdRFxfxpN-uKxDDStB5NWdwLf7idhn6H7MPaWN7FTg1lsxxGDxF9y3iV1YUjZOL2"
"wNZBAIgR1ax7R4UdDfNjA88vTw7KTwQbhqggAg6Sk076LPCWdGxaSh4R0icYaJedy5GPUYEL9XIBY8EDt81QHakO4yLhNp0b23yVFHLFrR2hfyiEaZKnr2jJUscjtcf5ruYP-R7JBku7FJh-ZIJASg"
"OE3xqxlMnRzdBfO3p6QwxiYATKsZyhixn+ritZ2T9-dRr9rHZxENSJmSB+unRp-cQkBQXAmAAFDLD8lz7hH9xfRNNyESGoAJxo0MXm2+UBJYNuo5-XawBrqkZAJU6fz+LAJDlCNg2PA1pIIVP1JC+s"
"DyNyiCWBzYHCTYfTGqLlABERE4-r8YSsejBANCAO2f3KQOi7GCTZ3YRPlyzKsS13+zU50yX2tETebfsjCJAV8ByUkG3ILTRDBooiG2PsE92RBK0xMCf7ijKpQCvh8YAYjwnUhKkh9fnor4cYmFxkMX"
"agM6FVwdRyqUF51bwVSE2Ldy7za+bX+mpZsEeHp8OND-RhOyMX9tX7gZ4sD+ElX0Az74ijngugD7EbZlBAeALCAEQT+33xGbjAlw4Lsc8OeKGhoEHzYYFzzmHz0WNy+ClQgsIwfyP52yE10KkkWQ1J"
"iPMvpwufiBS69zCJet4HqA1fCikTwZ7pioYuHFoCqYtj5AYQz+Qi4DGv6mgB6RhyRwflibKxKoN50CuhaRx5epLoBHgAQUF+eKaCgIoZAJG+EHopeP48LCJYIljxzvEoGyU5wuAjpi+Eqr7sliKZA+"
"HeSA46cG24AZS1gbIIFwBn5DBjWOGjbVVVyOSI9jgmCpX9HPDAOFRcdXO8zI0oRKAXgfdWfO1r+2nST2USRzkTei1GBV7eihHpMSrqfLv0cYPyE+xR-LABCFB1o80mZuWmw2Z06suuTlXKLWwGswIb"
"5g6PTVMaRu18AB03mH9bmf7WBBarM4Mjlwx6xCCIux+LZMDJZKiglYIXIzAv7jpqEBekiIZuBrykc4bVicIC1DKnkqAGugtxkYeUUAmqDFj7BJQ+49ePjc5JEH+3jgf-cZJ-ST42rvd1vlA3Dy7+43"
"AZ62MgINVrtBgZygMZjwN7kOHBQMMAubUwrDv4jKgMzTzChkwHGr7oRc04M6201JWEABG3aA2fqwSJ7MEBwr6ENgjwtBaIOVIFuEoaSUdBDSGOqGABxGZEcAVokvBzSDBpoZBC+BxYIKEQJieJJcYk"
"CA2aJIWMkmEIfOsufT-7DtAFKVxmT8X+1iRZ-b5i8hIxFxZRmnoVj8hcnm0DLrBvKsAVncHkMIT8CN4PiwGAF4ijFNxoLJxxO4r4ouKZMqMxgTMCQsLLMMi+sg2FCoGGKo4oJmJfxfVRKiSsDEfukP"
"wAHkFCEIWZ3SBHEEkSDMeKjC9KrsmwbRMhEjtg9i-D44NAqcXIxkCnDJ-cQAODtUkJ6nSfKfhEqgjyJX4amihWw1xAGiU0BfISxnJjCrCrlH4KF+hvSDZRv24FNlwiwOmVdXiAYun-q6aBhrDEHRhQ"
"ApEuRWHCOXXoXkHp6KFHkIAJ4pXpNWgEEEQXHQUGI+hjaalf21gDzUiDk0LH6AAJZsUBgk9w+6EF8NuBxBgkho35EHCBDtuoeMIszviFhtiMBpJ-uIxQ5AYIR1DzpP3CkGIK6HRYQcrkZBNTKpharB"
"iktVSpOOzSNZyOHsFbDHV-UjQNskHUQYqkYL8KgcaC4o5goYuLqXfAKHGSdDlcDGv7iTifshTjLOixwvQ1tgGigfYpMv64aHyDnyNKq5mq0-sH8f5ggLgyGx0QCgEFNv6KYCk+RYDPQKMisOjQWYlO"
"AEI2abooMPDrRyLVGNYkTYoXE2RoCJjDUsKLryAFNhnwjm48zEBWQLtBZIPgIWTOHw5dAVT6MX24cmGAlpwiNNf-5-VeiEk7gbeuD0CUsSwAsSHDjkXjBuB--ONodgdmkSLhoIoJRIWnoPByjj--sR"
"YokKVSgfLN+EaMPxJwQ80GC-wSM9E9JHPeBDg-aviAnx8qe4V0ILQONJylP-7OEgftxuYFynvD7PSAoIvVS40VDcxglCEODNZIGn2D2zfBAwsuHCsDD2AHD3h0MCPg9DNlWRJHGdX9XX--9f6MGcuq"
"KX5E5-KEGJZ5--xcqu--K--9iCHhaDuUQ1BZKYFKZp1VbIH8DK8rmRi4AyQsMJkK3DThjVct2EfRuh8hiEBr--sh4lZADJo-JrilNrwyxl+JXuGz4p+enqEQdMFC6o61IBLI0EfKBK8zm9M4EHSyki"
"PlXz1R9FykMZSf7XNXIxZwv--WwZ1n-93GMB7wgzA5Syp+dlHLibr5FE+yopABB4058SEM6v1bZ6OYkAkBch2XzQVE0GN+-Y+YXE0aXBjuqjvyAiC-i4SoSJQrkmAcFCnlaG5SfnbPlmS8cZueYCuc"
"dJRxMC+AXBOTjlzGLMB5w9EKpAtzUzbprIW49H-LfSCYoEijJIlsfSf-9iTXrj2tG-9R5PaAxI-lLdYLhM8ZguvFW4GKXSUzB8vMZLFgmalkgFM-47XHnmcf3fTdqIW9V--2MscC7GeUo2hg74sP0v"
"Lf-9jbCiDgCwcov-+v8VyIwQBLrUsCiIHuIXSgNM2T--6vdIjaLrnGTXD9GXN--nf+zmDBQca-87eGPtTj9zBB4q3ZDK1ICNEoSR2+CwCahFT0FSEUrQ9KNoL+Heq7TPQjTKJP5esYQfgcPr6r+Oar"
"Sctjv-+b5Q3+Vkz-eVhDsTuXVmEEWD+0Vm9MLcjcESIDBHmJIZr-5Kr+MSrKfIAQ9JMQQdYBkIWEhJVkhVGwXF03oPAH0ji9inSz--oeloqw+q5oko0P-HaQTs2IvLjJ7-4M2sAiPJcLEJ4soa2cAS"
"uRjtm4nqGfjf-+x--nTDFQLYooD9I1QTH-0okKCg--xsByAjbGSK8cuExjKDlS6W1SVQ86fOwVRFfpto1NewwIODYxagyZziJazPBo1qMGC--+RDNDqQpG-85KitF--2Pihn6cPKYopENVctA3khjx"
"KYYELFvB3kLuYCJKVrJ+Qijv9Lkv-+xzXQqCqA-wLHmkzwsLVwNjVwXkCVN+tAi03976p5UqE8dhcZOCxA7k2wZ5LCRAG9vZhHyWJ7IlCkpKECf-7d3--D6gIjlIm7DHjRabF5sJpW5X--VoeaLf-8"
"H7w0WWH5v66fqPD4eP0iqkYqP4bIQOv--7GcCvUkZMl-++x6ouHBWmvHnz7OTheURrzW06maZSx9T203JNEgIw2eP5S6eF3QHZ9pBhVPFAYgGNplR1YC--7HWyro1ff-9jLCREPG7hUB-9jWXPlvKm"
"BhGOg71FFlvxlUWYRBYmLarrQgiEBi8weAAxttELxof1okFPg6Fkq+ScjYX-y9LCJZNhAkYFxVATrMW6DDNSg--2zk4AW--9eGKsqg9I6CFgrXA0VuNMRP-+BmELvmSaz-VzCdh5RYqGziodAZn--l"
"SEkDErHxwrpg5IsOSJVRucKwUX-5MWpZptYBgEAX-61QMJyxMkPnkyCN5IXAVZ+P9TwUVk5ssHiGM4qy7zwqZmuUmNo+JEVIz--kf-+u+dhuvDIZhMDG-0gJ6R2iVKQfkif--YuN2xlHFtoBv21L+Y"
"DJhPDX98SSry64ePqmCaUY+OwtOnXRK2kYvSbGWyVTdYbB7DuGB6Z0q-BTkGaJTZ4ID3xvvEdL--140gASCzDB9ALXyg2mLvZX+VihUeSYkikfM-6Bj--1IlQDSkIXfAi6W1y2kJCO7wH-4vTEkQxk"
"dFGfECzewiwgF-VwhFOg+h3TnAzvlon-8bFCbIedlUPiXqSOl-IBVnSg--y--7ll6VpM4NMCOtoa4aG7PkBTY+FNEvEGIxz-9TlzmPsjp6AFGwXF8sQqKt6K5e+QjbsATP-kL64yUr4+aFf-9iPxU1"
"QZI8nlhQxFFf-2r0h0n6NTXlsOZ0+WYqUixlIttiGYaQSAZBTumLaLrwuM4BwBsiBfjwKcscHQUDnV8PFIBof2i19IxvdRPEpFh7rCIWZ-eQy1IiZmpyFGVAn9UZskbJgDI2gIDQDhDoHMIDqQIfmD"
"ik2TVkhq+X5jj8TzBT--JzbZ+mjfBgbdHf--87gCgqgoocosPU3--NnbznlEocHjImrQTaMSLxaG2mJnNgf8LCuY5CfxRVclLUCWjKvifb+8zDwZ36tIGNSzuXwSw2cAAP-azQ8TyiZiHL--9fFjsf"
"--2IcJQkemU4BoDKVZTmJhJVPenGBWctYFqDEePPE10f-yKZRnwwokoADIrSnf-+y13dB0WHgdv--HXhH70HPKeGeMBrLzFeqQQpmUSPUguIeLg36FodkTv+esjkMqFwGZeyYCXRh2rkWvskulawAb"
"hm5Zbsr+hjN3KhWzJpRQNxCj1ppOBr5EGjhgqo9WRRIaGAnWgSqE28sPkQUSQyVLxyx2kwwwpTfuGMrF1mO6wPw+6FamEGygT--sS9MUFi5SNgBkJIrA9SlVomkuJDtv-8CAS6Imd6NPpflAMs-bJz"
"K4r--RooBOHUgwwKZVf5oa6KzlWHw1AnRGBgV8fh4k+GMrQ-JGzr+TQGUykUPdcAE7gpcFhbHEBFzPzpipgt-9EuqFBbf4wKJDrP-9WMCX121pEtu17-NJSQLEDFIhxSqYplCHVgriR+VM7OBwRR6g"
"uZ-EhyHonO6lBB3hxgx6Cekqjaxl2xjDTRBY+JP9lJN4Qv5QkFdr1O4ECQYokLgqc95x5pcxbxcYaqYpVEfKTcQpDPkTS-8j6OAx---gAGO6afQBA---wAD8SdJl06UO0jn8KFWhHWdziHAIGffkLH"
"4MVn8eeRNhtkonw6LHD9XQR50xxnGlYCZ+uEst1q3IYlo3Zw9W1JPWPBCPMPiXIISzZjhEyZUxMONtooRPBxOn---gAF++A69WvIf1zP-wmCIjg8cG6sUWL2vqjE8SQbJj5vxxd9i7D+n--8H12p5b"
"BhFWEB9fTNx3+GqpKPhZwDE4iyvplGxgBHMYqoRSij4UsZPB8unkWhCRmvdiCAIYSG3g-p0gKoROUgASWn-kVBAl-7g0WMOVIaRD2544XlP3N1EEEmHSsiRU+kIFh6YSWK4hV7uYdrr8qeBpJUebN1"
"7OKnSkCN3ZVa7BBXGEUKAQbAkFzeWPD-GCCId-nwr0CC2Yy1bxhkjwTU2heJDr1AtNWcVGUij--q5NO+AJcwyePi5IQgDuRR5BIkg04UBxaT--r8EjPacAsnOHkfCJ49CToMoO2sB--yZw4cDwd0X-"
"0rsKdG8tgzZdMxSEyQCJLLxAKYq1ukDw5diIo4VNC2wNIHtgzE18OeO9FFlcIbi6gJtIRKHSu0ETBvgUu-BAAVzFyRUgZ--68KfVE4IcEmkg8O+Wz6m8OAD1caO--9eOw---Ozf-+RSTH+xMgxvcsA"
"1WjHuBJN7iRCtuMICW++uNWOaDi+rwQJl--2KWYQwgOgs0rclmQQxfKkSg2QKIqVtICp8A8P-r25MzDrEplmrNqX4iESsvkxTNlHKFIRAOKH6ozFPsBF8kLEow8ihRGjDZSDhtC-FEQxdUPaUgrDaZ"
"vSqjyxFSn+DErzojqM0u2YzphTkKOKSTKfdhCZPbYcUbMsSaCInyZpf5GF5dLA9jcxbBjYWLIEsKiFsjnxImIGMf-+lUwEhJGzYJREnrT--fjQ4oMfQyQgUbasRh+B--7EQeAkgats-igBOA--7EIE"
"UJgMPQg2OB8yGUhGoyMDFzX-4HeEP6czAmgkwTZrCQUHkR4CrCHgpVsv8eqUKcaQqhLYc-cQauJUEizMorEEMGNxIhVLiJleV-ujcAYNSdo6VtIVwxOmhEKOerJ4FNE7c6Dt1wU5HqQDdgLgm3--Xw"
"P+ZYjYEWAMklxYgTCV5ShFV4gjIElKSw--7GWkU-0YVkIhzxUadImvVUSPUyjAEpafqJ5LG0ZMXOfK3VSdQrSa1rSEMGQcLpQwQAt1j2qZ6PUh0VfKOP-+xYfypKips+Ek8UXwREqmVFkV8405k64g"
"JdaHbu2ZmUf8SW5+Iqf-+VPsRi+fAJ114zKJGsMNLm3o0OLUHhD--rWwi1tP78ilOoRBetIigkfZF79D1KE8FMPdqXtUCEClwZwUUEy8ZBjDNAew4qeV0AIQcCDZtAYCqzAdr--qTILGw8pozS2mM4"
"Uo7tIYYaBf+HSSZVzJvVQo2kHylOQ2qJgeH7AcbRj6OYJklp7MzeqBbnFEf-8K7WLSGAjEEVajapeoPzqRuPkQCj7CczupIMIaNZ3NZoQzMn-+JqQ0Bix5u8jFJAFbhSCCnwZQA+meHt+vYapmP-wb"
"yLjpuknXzPJEUIlhZG04kSYRE0WWPhwLdlJtZwzIk3KQMvlVJeKHghhcVBpQBsF--2P5kkaCQzFQd5OPFjRwEHAFngyCmkQQMXpz3z8wTj44cERve9hiiUGlIA0pltMB4FKBMEkDcu5c2c4UCrGcBN"
"DANURFCX5oSLhyH-9OgXO198N-5GMFpCayzCTJY+epMMOE6dv8z34AuCpCC1KMyYeeXTYOW9SEQJ4jPCUJAV-X2Zr-BgAosAUxB2PuCCaVQDQnlco-nePHFeQjm1tKd2ACzbOi-sFWsCk04HECClyF"
"sjoK3YYwLGz8ARYmgKB6+TFmGCCRyOD6p---2JM+P0l8OGhhY8MRDpIBIYdLCh1cHUn6M+GGq7x6xNFytcLD6XgqyfRoFI1Q4MGgfykjoieJOGi5cSPujlAeMElSUYGBjC0qVUo0MCCmc1NuXhZCxP"
"wZLVf+hNpT6j-9aBTDskHlFTo4cwJFBolUc8BhAQ6qbDaJzExFEtJh1X-h0DFEPO6AMu--1bFQOpwU-RJW98CwuWd7uIYhcK7xh4WwpBf-YCgpUTGnfUJ-NqwLxEVLWIcGRJRBfEOeAGH2NhAfrRJl"
"2ibHriC78UtjiluBlv-OirluiHiIDFjZOeiipgSQZhWUH5ceoLMAnXqVLUnlQmKEdi2KPY1Aw-pxV3Bf-rCzISkyDBfDg0Tw5dEtnGu4PDaa5z5l-KzfDkf-JLRjLLbFNiWcu8IhgpDk0ioyHSuFPg"
"CP5Q2sBltH2yOPn5zvGc-6b2wHEF+Uv09Nb5nMHy+82ZhxlA-wRKX3DpVYW8p2mpLpRQk65mvcJ----AALRXgxh1u3D7f-ITsQoElRWD+mZKLqogwIuXf-8biJMvckH97I4Op8hPFrYeHbOR-ZLJUJ"
"5D+TdTmG6x0qIp8g-ZCcb1DcYz8tggPz-ylJUgrVtCElOeKD-QQvydoT9++fgAao2oBdeOnrEUqIKKYJDVBQLyQNMnHtDoBJ71gP1O1EAFg04oCytoyTYFlpnAFFqgO8bHmrMxjAbhi8gn3BWSQD2w"
"Hts6PCy2Cxzit2+FloMBMLzkQDZBEMI935Xtwhf--8AAwds+QSxXhxG2IDxrA+jjzN2jUJ5lKfdzUCIA8PnxH6dE5ODHBzZYxrAX--+AAWn0k3C+InSpZhHm9UhRq3k8SNNr05wcWM-gOODmEmmmDj"
"lnItAj0pZWlN1tUQaB5f6zOHsspQjsD+eH-6Ci6Q3OXIq54SYXuffGN7ENxgBX44M8WXN0-o8ec+mpSx5JfTKdI9rE4mjxxyyeMUZHV+Ryo3+piI0s7OxnDVEf+y-DOG7OZt9VQlEZcx3iqQbjAxE6"
"nb254FkqygURNyRMoX9W0APC-+qtWL2H5CQ8uOjl8uROLiRBA-bcacSn2HUGofrBxtWhXBmmjUce7hiRuno4MYmmu1s5PzIPtHhbcX5ICRw0u1myTjPT-YTPMrUXyS4qmz1hNDEVVBzg0Qwv2cCwQp"
"Wvr2x3L5xkYIfNEn1cH8GyZGys83xAfTgq8T0Ot89H81x-BR+BoGkURSyfrfFVXXkiULXfy4yK0Oxm-dJRz4ShBxmkIIlBArzwY7n0QA0h5BLcz0Kv5nU1V2uCJ-89+czt44vLjhC8z8cs90WKiPnT"
"IOA5PCM1ZTf8gA4CmDgh---4ABxPXN+D--XjNUz2U-BeL6tuHtEKt+bkoPAkCq+Jpf-g5xa-d4sIKErTtmo4mpP6NU3b13fbrmsWBaI+f9LPhVs-qa-t6QPi5vyzwKpu3Hir5QPY-93hOneM4zi+pH"
"c1-R8XgZmFtxJZcU-H6yQBCy9VTk91J0QiMyLWvUsiTT560gXnq-2bb8sXaoF-qne8o2NC+ME5yeabP-R+t+OQbyponcOLxQhtLFL78-fN6sFkI9aEITZFyWE6MQKqkP--YtagYXhSYKCDTEQMi4ck"
"EjmIovMlHLhBSouz+pCl2olGcF644lWQdCAUFAMW7BLY8+7R--9e1CoghmZ--zsMU-AqWIYJUPakURCxt3JlL8OYOzoFt4UO0YyNPJlUQcn3hcVQrDCNPWLAhmDkcCJAnZk+XHDyHxacoEkgI121mJ"
"GBWt6FAzJwSKSFgB6cSYbtFDN2rPaWYkuJh8TLk1IIjzbgcDA0IG5jVwlaCGqDIMSadsZlOAEBxC1a3E4cuGwRDPc6RSDjqUBVJl7tGpCjZTJlSa9+5UYGnyoELMKtbCjiCaTvmXlgP-woMmHSnzP-"
"7Me2iqUS3FmTQIXEHGoCmJw4JTGZ1aOJyuBegD+DCzW3IaOvElyoWKCQZZVdhSVGEEMEP1cCzanw8AdNlArBNHh25l6LH0ZtS4KhTtKxfxgUZMFRRDHllwmrf-Ii0Q42VbkJyEFvwxlsfAmxI0ohiB"
"J02waHCj1ADJ8PEg2vTl51UH6MgLCvODfOMDFkyVAVCF2Mk-P3KoiUd44ZCjTFO2TEGogClSFOTLKTJeG+fKrGwxli1pkF-Ig3pO-FQIIRjgMHwIIQYJAjsNAsWaH5uTGurEVG5zMC5H6WJFCgyzXg"
"kJCvi0vvVi--+FJNhZ8RuJR+WPY5ueXEebVFFTaUg4SZ589ECXdVwhMGQffncuHIHqlhO4P4Z65lPTSGKnQSFffxW445CUdDIBfGqGBK64v-VqH304YA2r--+6kumQA-xyhde82jZxYbThPgMQ+XeI"
"JSkFEAr86+ieWUcu3Dd7p3LCUpfxVnajZEAfPfRGWlM8lyHXdUXhYSf--+AAXFFc4K3SalxCV5hcmfjJS---8AA-Gfk5oUc9f9sM59+OQ3jYc+O9HEsyPnodcTAyMjI+2KIy2iWZ+Y6PHAFLU6Ipuq"
"j2cWD0cuHZMBaNQgEZ+4o7zsiMlqPx5qZtq0+E4GvCRMvRERcpgaECXZkx4od1vQozb0tusOvfYV4OJhUQVJLgJO-brJ8ddBmWec4xcAlNKGnJ5ucm6JBpPSTdXgLzd86Hfj6aETXZ9dljNRGBYL1l"
"qyBNknA4ViBOlh5e+w0HjJhHcTjL2+H--04c-AXmwQtL-HbMhPjdHQh416QjNfKSlyoo3GSmhHzcepBG6lpv-nRLd1ZKsaFPJ---wAD8TTqQu9H5xRkmklnpDEIvOzhPlsLkJcWJaDOTRQTCc4J9nm"
"fkQVjHE4Ac31RiHmzu6ypJRpMgmUgCSM+dcth-TRLTJlyFoSs4WieVfppts3yBca3by4zlCCNn0Oh59auOC0dIrR-qQVAR0Bt9MEshDAIrSGESgZ9NKYdmmM0TOPn1pN4BgzyEpCPpEyZuYtMMA-KT"
"H15RxUdSF+wydOP0j+daIHkHJw8LywbED--+zBTTAqPjRfcDmZSRZR6aXpTotaOnDlgVf9r0krK2mJ+BnYfKVwaP--+AAfjNkwyBM1Ucwsd05csFfxgmkzvjMWVFE9pEhb+SQCR6fuRCPgGVZRgYi2"
"qAsxwQu5G8PJBIChuXDJ7nHhqExlJRiBMhiciNv8TPLUqEwh0eMcpsag5C8mlDDeJ7RxW0C6ELEaPDGTjbuOgvYKOyCh5FHQFgpnt0Uz5pn-8VL10BiUjMsQ7NIDREHIWqAHAOkG0-1N2pif--4AB7"
"8BHfLSZAsLhuwgFmMFAqjRvCfCCAL9lSKEEofgQY8URdtkRUNBUqD---gAH38Q+CfmDrQMw+bfgIYWXk6lyDRu7hKqgaRsowJYIQcEYNQVwU+tSLDlmGmQ2uHoFWVkUpkyR-ZC+EtDvB8xEI2+IuR5"
"nyzB+EJIHIv+aXfkUcuvs68BdlQCorB+rp9EpoveugEEra5g81nsSB-8LShgVgqbgTEnBdbNnn3o-gmknlEq26jkvAEuwBk14oBDouSywCfNA-zuH-m4A6L39t2KNuVYxCJ8UBPq4yTpzG7x-pgmlw"
"7v80E41f+6DK2aXRIwR+3H07+DevDMoygeq3KRrvS9o8YVPDNpvCQcRsopZX-IqIkrCEs5s06rA2dClXhsiANtJbqC4rEO3D1wicco5hoWyvRKlzdenhGb+H-84L5bIcRr8T+efdIAGD9zCLozwXdn"
"3PqsosEQshbt6q3LYFsZOaRDwQ1HEnwQKpvHcY8NJnO+uBCxJ+2GX4VYrqSBByauNkxUpYdma8qPwFOGiG6aykK8QzAOTJJvl3QjqLrxsU0+an---gAH408QbPNsl9WCndbToKil5emVLLQXL5S39U"
"IIMvh-3QjDhvCHrcGsfhuzF8kbJfv6kgyCni0k0v0wfW1e-NFp33kW882S6NuqDp-5aMef4zbsEs0iDd-BqWq+aAEbHhh94BoJJGnlS1wHQh5z6KsQ5KH+GWIohb8Xmt220FspX+uS21JGjahy23pt"
"igeF+WWexNJp2LZ7Wqhrs483is9sdmowV--2JuvXmwqPwZgpx034eiVCGpcapHnbKwPvToEJZLag-EkAkEF163c8KzCugQAiO5Q8FKPcirFoCb8YQTnVdGfNsyZDLWOL-8+mGbtCNHA8ROxY0evS51"
"mm5MQqCLUqvrz60BhXP-4M2cCwv+jPiQ7ZOzXuixUStKsTQd2XoUoq-TZseHKFcmMjZuzhYEYNgYIE+eM4rIQ60rbtk4zdFxCVBM0BWjmaMQnVg04V88GiTavbyJhOhEB1QJCTRvYpGIXhv96KPgcY"
"thRogkd321J0gEaMMTAdbMzbEerXY0vCv0sHqmSHuxz2u+zAhCf7sDF45m---YiTYRzE61KwWj3khIgG9EdZRIA4EZHrA1VtC7qMhybXa0IOsCJY5BVgsLiUo1KLlgqcGoDlQECcKiRT8yHiyf-+JI"
"UpW+TTQ9KRIj08A5yK1mBAhV9rQRIIKQIobE31shFrYFz-qTBouF1USF93ME5EXDRykSleAww4EtSBJBKAwamUJ8SHBt0aAaFXjTdQwfNgCbdm071fIBTb6Vgl6ehXKmcrPUBcqOekhDaDGv05g1o3"
"IurJtL9btwYEStMJRKiPQ2LUVamHEqG2O7UwRaHD8fEIBbt30suAJZFyNtrSL0fB8eSMmUwCpTlhNex+lVGBePIuwu6Qq8jeaniqRSwExGAhINodAbHUxY+LJ5bd1I-gqXb5SLoJA9EZU1Sn4I2Os8"
"7AHu21dGaSIeRgBGQARDWdmVLxH68ZBFPP-uzoo5yAYM3FKgl7cf-HiqRBVyAsmQYdTJHHYZ50d4tFQ4xVxJmxowGJfhhtok2I5OTVjitURwr8cOjjQZWsRmT7zbDRWK8ZDGCfLypE3-PEk8UTRgLk"
"vlR1z-MAuTzl7BWErk+eZFCtKpPfslHFy4QBP6J6ZMsEMn4ZYGvDy-wC8-Xh4ocWIQf+OlbCVH---AAM7gGxGplqSuAWjxL5ONVLNDaNcGRnBKx2HbKuu+Cehwi5tRU1ombjkbHHZSTKOcUxW-ellE"
"13xb7ZiVciUxjCwB0mQb9GefPcBdD0-+FfNirI2cEUMhFHmsxV2UDOAKpDxgC4YNBSE04iwa5ZjDhwUxR+RN8c7--y8eSWrL-zjZPmo1N5mZy0lcy1EXhZKalUeXQ8pyipYPknIzE1G-9IyjVQYKN-"
"TujXT+WIGQzCHFosBedjF5Z04MYL91IAKHTWiLCNslBiTOmPdtcpQar-x8MmCMqVCCMB8EZURK6MZBQwkqcLCcVB9myHCJAjCLDyE54pNvNTgp0zQ7VdW7ErPKmCTAvPxK5p0QSBYq2qfABVBSya4I"
"o50JSFAIFGAlrA4AF8hWSZqnzj0I0yF62MIj5gmnFJAgCJesmh8GAcaQtM+0PI1l-AA-YjaYcKESTneOFeF--91tk0IquRfAgwLBRc7KXk9a0qI6bIbE4v-M4TU8i+AbMq8SJRh--9WeBJGH7YJAIs"
"aCpPNSL8aVhEIfOFBOjL4k07a-TEDP8P7QSn-kjXbBx4iHNOMawyfO0PBzXCxrimUNwWotU+HbldD4pYNtu2C8LcXAAJbseacHlgWJZ5FrDHp0LVl55N0LivM4dNsrLlkuUtt86Fy6SK3TcddbcA3k"
"+fDYqDypHpxNeNlx3CeFV5cKcR7ceu6wtvLjurdb7cM4V2I4ZcTTKuHXPtzi6PxJEnmW2V1nLqZ841LVxzmsn5Rrw4NwmOWV4DsluxDv2hhPWnR+Vu2+V5QpLbXj1DN+tA15YHjJEJ+A5w26Zx5ZY2"
"4nulBzjhjjpwz6T4Xfg2ueOrQrbtxbmMU6aShxwSrZZT6cc9ZLELcOPIdQ12F3m2eOPRaPyeQItLxjy26WY45cnDny5pzvw59dOvSOLYX4x2sUpbdrTjpjHtDYaD0kuNEzLTmNOVeD4c5bRpIBzBsn"
"pc9ATnTalu2FduIcOPU+lmhgfTk8BtML0TSvAOstgvn0QQc8525dV47zop9NtGpLTTFNC5t14Z4dsV5Se9Dx6nz34K3bJkzjfg3HXPbrrOycR51xxrnjLE9NMAW9+w87z32nXfppwpipPltrGrhPlQ"
"MdjzbHsI0DHLfgvDXjscoGUg6zPfG1tez7dEO8donNb8Mc2jtQMcpxdbLLQxjJuHPlCjcsc1z4t2rHDHtx5cH2xPSvbDnn06cC4aNlfjp0nPGwbW0G1+WWgFPhlBI8GnOVbdhfDZueEdw15QoXLXTj"
"np2phv1MOR04VlTE5cKWOfaFs9eN+g8egnMacujcYdssteFuBJcl58dTwPaPA054VA5aZNnOtR7GHKr6Y2hqeaT0wj0ad3q+mw11hEdt+QY6Z6z17bAYyoMi6b8cbqIy1vcn7cJHw4Z834c9efTaIz"
"uWc+PLecLJHnbHKunLqzc9hB+W9+LyCZ8uc8mw0fTjToUj5qfLeGtBftwzYemaLDHHqcHHC-WIbI8+nA+HDqlOlGafBxhw5ElFdjGLtQZkw2yySHYalsVQ4qo6Zo6LTvhFG2igEtryAEANYQONdXDJ"
"SG00JlUhiqmnuHTTM6xEtZZHrHMiEJ7YGV0Ula1kFYUIa4qYFU2qjBLCGhA0CJCesjn2TWtrXDYEBBrpXRJHBMFgYZmLS8S0rgAh0diY4iqsigY1rhyqYVFFjY4J4LJg2DASSOOiwBkKqlTbVcOhNY"
"IajguPIOsDT1pVZc4s1dVVrIplUwQwSGYveR9c+AY07cs8JyssH53lfF1vtqWPMesC6rtwws8LaBz6DbQeQ3lt11Dh0lLptwgWlNIcYYc9+gx7a9eUFDa3Vdku69tJw610tacucOXbYunHbPTKIvwG"
"kMehhj0jnVaPTOvTDnw1w58jtxI+14JHnx7aYFwlhIK8I8utbH1xpjbGcY8z4Q0jJ8ehbxzumTYZYkPIA10zfhofSs+E4LeQ6ci5DXTn1zIdMgoOFAM99+mpt1Ihj1mYdI81qlaxn16RpGtIwwlbDo"
"eaduZTCWePbLhZZ25Di26Qy69Meduy3z2vtSO2VHCMnLTbjbcNetb9iSmmnWONhzyhhklaqWWHLPFVvakeWEuEZ2V6hjWzhfSPLrYx6qHPqNZ8qTx6YEdo4WO9MyzwjzSUM062jlvhddWHhwpytpwe"
"1q7cNOFux4q5dmtxFm6NbEHe1uOnHrz7KC9Mt7p0y0rwOIIufCJLHIEx3xV8Nura8EeN65bcVw6EMtcKW3iyducbJKvXLe05RDpvIZYmx6zzLKU8VlItZ4bUtnTnnTFL0re+le3Htxx6Q5NvjbXjYr"
"a6X52zzCoCPZunTo7LXPPtSXKV8rBKXMz4D13OhHk0o4duBdp245V31bqHQAthWHHLnieV6352tLs5x34SryA+S8pB014Z78dk62d9S4249LZCmd+u9t8acdqQhlwflYWqGQQCfiebIfrXTJvVDHxZ"
"mVbqBSYrAOyWkSKKFK-o7UHM+YAa0DX4HCPg4OaB01pcPen2FFO5jBbJBmeltvbwGXUOb5tLNHVieG5SvC6WbCJ3riSK4WEmQFZnivVYXxDT-dQP+5KQVPNz9AuU0Fv0D7DV8AIzvLObroLgHsPBj0"
"ZqX8jv9sOI41ZDkC8pFqP2ec919jH4KrUkn4dDVhmuBXryRBA7Nrlw7EqUr5cMOFoA4aYmgztTxOuhn63+tRlTx9Gyj8dmUADxhOAmqGbP-cinN+g9F44gfG-hUWtvlUJmWAPTC+TfH-brz-cQ+-fw"
"nhDb9VJBQBPQq92-z5fjh4kZ7dEYBuESUxLifm-7aSiFpNRV8Upz-cZk-Tbiz2FJcCMYhF5mRb0RCwcPEDEVKQc2Ltu66BAvzoOJLRK17vZQmxyAyFpvWDCBRdUTgs8uATBc6j6JBTSpM0W-VCX9-z"
"MEUE8Virw7QKKGZZdmOs7GEkBaTSPw7HiJDINPTO5nUw4RbMFvbtCChPmZTkOS0Kk4UAIBj-oGQ1pJywcTlBYkEQ+gMzAgIAQawcQnGgOzYPR2Suqz3iaCLiXTQIl-bAo9BS1gk08Bgboq5mszU+Ei"
"2Jj+p1hBgJAbENBTlQcEqxkt3IAhWAjeShBFKqLF+m2cRpbk8aEqyOUGuzSHibUspIPic-4CMC5PYJIjGSkUDHvErwWzrnzkJ887mB8uJ9CBknBkpN9pDWP+ijXJG7oKj-l-gjXQLOzSgAUSbxuOoz"
"sErDzUEMcIyHipsIGh9lCIHyqCofWTs9Q2cFBXKM6QQsVYx4IswmMTFMdyYioNyE7Ni4QND8LlzZgHESw3QGMCMKhLIB9rp2xNJWNvdY0kLAFApl9xXfA-7jebhzY3UbfoUv89gxEJPofSvlatf3B0"
"kiIviiVBfdkbJWteh9n3K-i2x95ahcj5rBTycdlhQs0g82A-QJUj9L-qOWhB36qrpTT9lheEuk5yzVvb-7ifXwCrHqU00kRxkSz1AbPmChrgqabYlMxJoIN+Y74Cf12vYh+JQKkIsiU+P1g-cufe0o"
"GkU1s0H0xwpWU1xyalk8bcU-qvaGQJmkc1X+04MQ5IQ+ufkR5RAE8vI7B-X2ewHSYAaSTw3Bs64To-p9WDmtewYuW2nA1xliEawh2smXXeECWKPFMs4lwdYTsicmLtzVQjMNdv4J1hq-ivJrdQI2J5"
"whXrB8fuWqDAz83WuNds-k-wN4o+KGKFyDecU4QaYZCbUQekKQA-2OYjZNS29npI4g89WL5JjeHPj5UjYc-o-KY0VzrOYAzHVFaAsRKs1n8-ljYj2z5i7iH3cGzbveCaERb+C1EP773XBeJnqKCwaS"
"Q5g-lOWrqDOUS3u9QvFWOQ7CPAJ98cgsMai3uGUEctqAFywDwgh3oE-Syfowe+GxXDoU3Vb6ScXBx4Vp-ppPLWbDv6PEzYf-uIjspd9bzlNrPqcAYKmFN6L5-JRqGohdJjWlDd-tC76xnkd6RfV5l7"
"MNbMn+JzinQTM35qlM4c2jbxEGIMxhACsYzde3hQS18Wj2B996O2hbNUhN15fKXfa8MeCDkmhzvoeVxRlrJKxaL4LnERhgfKNmBJSlIz9+w+6yXyb8S4D81FrDNJek1Yp2qkehGbth2tDb1OY-Uo-u"
"niJwGmBUCO7S4c12wpd5-gAYwFHWRkRL8GvUkq5e-TzyfSJhx-CYkSCcf179h2iL3d-WfE2Eiwy+SDJs3wtq+39al8InBTlFL+E-2uANjnWYImJuIT7G0PGS-yJLV-6eJNByd8IPXC4gvt5PfPZlI7"
"pP8FSkWvaQ5sXcOX1dOY14Tg1+cTMXtUyk7+0oZHxQK95j0b20l9xLw8CPauQ2T9jPoE6uXh43dsQS5MRelekQ01zEk2z+gxfb0vSZNNqNkpJEDX08aARFGqER0YGN46-62CTNSm5fMf33+C2+zN1U"
"hXRjpkW1XgeOPPFqXr2KtVHUDr8h+kj2Ya2oj-K8GIHp3QYJZh6x-PS2P4xyNGjh9SsXQNHDJ9Np8NGyVBvwiVr9lljPUKPPgnT5QwqbXsDu1kNTMpDphA9LUrTocoRKeDjDQo0k8JyXOU7+4np03n"
"mHhlry9lLb3LoWnb7BvuUmAneC0Yj0C7zoSMv3f+3s0MPvkd4izCOCe-hdLsEbm0FUxl-S-qyI8NUqAN+tY8ql-oJ7C6WGuw7LvWaUEQEKxsUE+Gd+4FUzXikGxIbQ3BS60HdzE73k2v97DoFwUzgZ"
"RKioqMPPIlsISk41gdeOXjxxtiACNPgF4H-cariLg1I2axJOA7ksD4WQAzKKIUnJi-+P0gO5u837s3r8B8rqdSuzskj8W8TEyfcXtEMVsayv1uJmpgWn4LaeK-QR60qpiAylT1IHeCH0uBrl++dlFU"
"Re+XHe-iqvyAbK98-q8c7cPz-I7XYmniFJH+kQqYH0rqNQhOzQmLfZ7o5SXgogcJAxsTRJ2CF1L13yPM16vx8e2-KRLdX0flf1H9jm4whf3EEqsm0SCdrNfY8mP0pb0+F1Oazqf9PWMnQ7lRqJzV1C"
"Z41fktDl56fTDBMO92+o-3H1oTycNikz1jAgvHmaDgwdnrFsHZEcv+GVV2zWKAVMJF0ZVX2lWCEZQw2nmcDIHH4zDhBMlH9xIm-4387ghDn81gUMiSGBmMLWyZHOcB9mDTWav9NjngVg1v1-VCPxaE"
"G7XeDML2O5BxIqVE0lvijE89EXpPmvPNgSLJZJLXvyWCa9xp1QgyFehrHTaAVbg2L4jqA+2fpo6IsBP4HwxWSXOj-zT1PgGk+JiBIy1dKaCRu2rhwgyh1UmqbeqmKwX1v+GmQtgO1mc-dyaKMohmGC"
"M2hIiac6i7CGpD4C2MqAA3vLx4nG2eRrW2mlEvJThrpF3rBIzVPWKblRFyuJqmIeniM-Tu-nMgOi5fgWMw4PLIWqc+JbloB5HRCIi4VXykO-ln3mcEcI4-2c+cP7iU4VEbWqH8PX51iwzNfnAdtrhG"
"7IJOX5m8M0nSoYN8YOtAieLkvv-IrEhacjZpZ8lkvHzj152JIN5dMkq4AO0cEBgAUGzR7EIuYW1+mmUXVkhQ58HAqhLOQKi3l8cLGIAHYGOWB2+AWpbhexyfaLNMlfF3GZ934bR3-jJ1LHpsGlG2GZ"
"-eYu4dS4wrTnLHmBfwp-081UEe8QE8-gDS5WA93RKzKW-lbZCqDLTtGsbKnndhS2uyN0RGxi1aXAZ5n470KGpNTOn34-AGphNMinfGVBJz5TBiS5RLZcmxzwSKT38uefx-waZmlRSgU4AYihuywif1"
"A1SgvMBLmQAPWj+4-ytchGMfsa1WpJJtEXxzwhEP-lS4fTFJZ9GxLNncoc6HECbInvoU0NQI8o8-kvglM2vkNGpPLnq3NBT6tG6r+KlWSC693rGaxPwRRS+08aLPmd5Yf56w-CRh+jdkn7zKrIahNL"
"6shfFTJFOKRUBitKp45awv5TqrtCqtCiLUehwfp-FgpxLpfxOpIvGtjRNSl2Z5F+S4YNjVibvP+QDAyAPM2T2czfBPxsDE-33BMyYNwJQRy4V70ijr2xfaXqgyY9t-7crdPmTW4I0AY8T5VW0rPkhJ"
"LAX+A4uXj6TvweBQkHgzHPdXUMrjU5PThdYU9nCtjpGA3jdeXr+On7FtKkx-CSOjuCsLRrLNHsGIpS-lKRZP4r6elXeHHz12GjBNgLf5MeMSD-b+lYgg-ZUTAFoKVa0+TjazxZZTXkiRl3o0dWIhOB"
"r5vhKX96EJBTMixYYXMpd2p2o-49DLE4SHiHH-KiWaEEs9fjXiHi9XtAX7X8ZeIi1er0pAPl2NgrB+OjeAf3HQme60C-f0HiRr71Ids3IrlWVbdMGTc2F2zCTZyhQRg8mulB+Uw6EB0qihGRfvuGtw"
"TDIeC6dujxN3eVRBI1+LjvWfaQc-f40kZkHjLHn+6U4wplpj59nQIFYMuQp6hJVOwyj7+e+9dCi9H4USY4g8SGA+UYZizFLbjaPWEgtmPVY60KLi7ryaKQeCq9fphCf+FtAbncUJ2-xkjlSFrUCxdG"
"evoOyLuj-rSgLFjb4My9w4f9pP-7jL2JA3zM8ZowlnEnp5wE7Mn-O4zwcG-mvlbgJ4Iz0wP4lyKSCNYwrvSRNWDKOkniMaDckmwxixDAlXdO0oUueG2KeBlAmgPDMxUiWB8usU1P4HSM4-uNSatyGY"
"SQj0ejq3DT8iVpTz1NJul-yEpMB94Ps+cMaJKdmqTKtBSxloxj2IHNIS18WCMkyOElIsnRQGPQkGwFu-C4SbXe1uDPybSxmpKtv6qauxnyK0P7SOWYBizhwTD6oW8UDzkynU0erUsuwaqDPFJcpofy"
"cAdk-9RAMat208D5NNKNAef0QC4QvWV5jzXGBGEBrmTK9SScziv6bEJ+420I+D0tVB5moOrMrAfYG6CJgFcLaPI1Ao+hdDq5yGtIXJTSS2+EfroWMCclm0mhc4yBMLxWaiYKIEOoxIlbfq9RrK7oe1"
"B40Rvx2WumeHBAC5+yfw1rkfnj8lJAIBTVzedzPHs6YIOfRBthH5SIl8FZCb+5OOYVwlWZ03Q2bcFGynhguXOuxNkXWJoQgUrFDn+D+I7YJGwyEsmukX8v5AL-At0zVuAr1cDBHwMXXwVQJ8rHquGQ"
"YOpRCnLwnAg2DEkr0lMRxcoinCIZaJfzs0oFux4nELz4jIaU9LNkGXEK8+1z+466f00BgUGM5-HIatjrTGv7eTgP2UR8qnkBzmfJaoczdcscEplhjHdROJEsqWnfC4vkVTbUVMXj0542AqepgOrisk"
"TX5OMqF5yXqR9XCSGBKcf2Aq6PlMOrEowtbmsH-hPCf7fRoRekR63Ws9TIpA3lVYHXQyDjAaATlXBRihCJ5MKFHDxXJxDBsg8aBqsQQD7p7IrazXBjXYThRJCujpMPfJq9E07ii5aKv8VFg-+yGvbP"
"OwWsUwj+44IW7rIvMAEnzy+g8xHFBfIqAg-3HeYqCjnriJO86QQEGGqh+uxL+4kf9xgxvqAUqG4-Uo4gZmoUzVF7xF-JIio3WbiYCBC2KjB+vFYUCyxiGSemI9gqFDFItJKfsz0MSKzJBDY6NmxdHD"
"XoXOmNpZX9XgaOk64GksU-PZdG8g0OJ6xH8yhNE-sUBwDcAXNIsWLSe7xWBpkNosZQoT9l1VR-nC7NZbbS00WAThgcLFE7bBuiFLt-cSVVV0VgUpjHXKBww9Mi2s2nP3scTapiXD4AWhiWEQ6rpeIk"
"LJFnkAND2afxo75Oe0CDJYf5ws9S-t+kJhUysVDj6Tk74pdMHO613jHPMshcJZKNfxQrFaw7Jn9s0zIp1-cgOwgKAxIncJRn4CDcTKw4eCicAILpNTjUqSAGqh+UMY0Aj6I4hhop2BNr0vk36-Hoxu"
"XHj+a+XrLBmGA5ea2Ye8j2K1DJCrFAa0ORpDa+IoCYqYZJi-9vBJFQjUG0NJiq97LkKK6GB2APf-ETl47tbFpPFcW7eReAtQrjgq80a9DJbx9uRvYg2GZE5ujGWXFjBfEoKcgDLLvjEYG-IVOCqjVE"
"iMmiwrCyGDI8xIQUf1gyUQ9vQGSQjEAnialIRXEXtH0MbT6wzIJDEYYghEtUQe2l+bWQiRlYXLaaym6kFVyp5oXOB+5BmECfDg70B5EF1Y5tPoEFT6gEmUEQGWmXIyTOZPtw9UIwROl1ncypX02bRR"
"zChDcitHE2k0cC5gNBKLBgZ93Kkn7LN3cjlv4e9K4iJio8RGYoYRsHFJjSsMDVrmJ5gbgKsojqgWxpUJXZ1EnDKySCd6TzoYiRdONtfP7iJxgc00iPYtMZrAqZefxnWqgTUjhJKii5logY76G60rRP"
"hUOTzCGGMItiHJCBfbAvDAXtotAi6banWqp5902S8eQ-hC+i1njdgYL5ISc+qheVOT+2ZLUS8JRQ7ggbC+tUkvi0-vCve70UTcJ6EwBtQj8EC5A-HP7qdf3JfQ6GKJRKX1OHzCcwEX62241x42Gs+C"
"v7hk5HFeowQuah0kJC7zs2BF25ETdNU7lslccKFXCHlYdlPrHAtao3GOFBNimJK18wHqmAX-u4PTTh2P+4gVNLSJb450qLStAIjaKVIsXKDtg02WVZ8QCIE5AlEUXljc97bxxvhX9vKjw6AdKsIGNJ"
"vHA9L9yNReOq5C6O23ZWjPqP-bxghXglRa78MDo7+rQlN-boxpOCTQmfy0U4JxgaiVJBhUe-iU9fnCl9xUBbD8rsilFmMPRLVkzxjPSPPB0VNUygHQ1VOcxnrkdH9bWpwa-xTiO7v03gxLjAL+zkog"
"hztbf5oHi8nK4MTlxzh4edV1YUfJ6Lir5BXARAJN7bWRaVCw695eFy2zu2VOCpa+cp3ZuWqzemC1MnX0cn1gumCja5cCsyOuMJBwH+p8dqs-Wer8C3QHPE4M2r0-GrmIskQEIFhCdq9sNAJLjIIF8U"
"gTroH11CA+PEURjKqNecyd0nNou2YtU+HKR-ax+zf3KB8qNshoH2WQLPz+MGRSAk0gbJaRETTXICSMQZ-adO8R9O4lVYdFsY9Z4JaKX56akDFOMlmAxS8LXGX5aQBEs3gDWxbbdfkDiRamOhEGQgD6"
"Oyrxd4ZhbCzK70hPyBWpBAisLLjg0cgkFEt6HRqukIFQhhP68mh0qD0-hR7fYBWE1ND1DqcjJ22FkRm7WJPQyl5L4CuIoGWlitCTcRRPr50ciCu6GOTlANZ-j7PZx+eWmkPQnou7CTz-cJ74qrHqiu"
"Gv9xuamn3h+hMo81cAEiXT-6YgBFOdZSd3bE3-+3y61rDpBDRpZniC3-CHk9XbR1gHy-Upm4UneC80ZxlNrwt25ymUJZBN48rj3X5XGMOHfWMOak9ArynUMwsT19Sd-w4UKMgjQw9w1kZKqC4j-cYL"
"k-TBRoREXi1TPh9Rm9ic8ZhEfLLdSMwp8LBsMa69kqzA4fJlxg21QfFiKjJ2NuOyzYxPnE8Eyg8Bq9UASKEsZVMBcjaCOkliA6iVxWfBzeBs6ZStqVYHB98j-ETlrMIxEFE2dsw0w50PhIpClnuX9m"
"a08Hwl8bXcsb3YfqvH319VWUj8xW7OJx8wLhgTY1Ks4LhpEhvjgUgv6CeLGCajIACsEv9xk9amqY7wr2PcWSagcvdX2oVrr4mOQRpGPA2gXjg3dlyJz1LJPb0D8FFr3SLcNhhZasU-gor+dXB0Xzee"
"cqmoLooLEobcGuNIZDslTSQAaeWp1K824rWjfQZVmVAVGkJwb20Kb9BaeGKsmpVH5qS5TtUYXzBtAlHURssMRYiO57FTtsfPsQjPfoL3YI-iR6DScNn3SMpxmbKjFEASuYvSvFE3DhZgDJDucCfz2y"
"x7cOqJMkT3xooxNpBLW9lLf7i8dGq4dFKHDQL+HkBD8LMPAIOyxwqIzRia8uAX8Q66GCtcYOb500WZzJT4AQrNa5wsDbkEkQTN0Kd4AFgCqQQcxF6CrwoSR3qLVSPV8kPtTVhALw2TP9OhR9M5gMYn"
"JfSfyGNOfYhGpzdzkoH7230eOZrAasOYyx18bB48i1Oxw0vxEtcSOvLZUKb8LJjma5hqy6BYl45LI3qMGQFEPAspd5J+eSRz-kOFToPCBvLaY-xiHo9cwoKY2VzBG64Rpnhb5w3nM6gpUKYYOqf9JN"
"DKJM-9x9j-IdHPAkoGnAnQooTosZllHINXg65yLLivIl91gTlHsrP51XuCZVNXxegUfZlMrHUXgsuETGUv269EcR0XihbFCAZLCHmhMcuPiLcHEf8xFY6Of3GvouVfyXJg2gcA0JaDYeacAeh36C1Y"
"V7xF9bSCIVf6tUj+vKnQ8VZptBPpzIKvsTnp0yKqiBL4jGZUDoP0M3gWBELI5EwAlrDMIi0YEjo1Hc-PtD09BEzwYW1iQkVJVUVLHS9UzgaROQA2pFXupiBjCcHDoWKk4wKJHb6pDgIfyIDhLjpiwO"
"hhMJH6rWnSMnjIWYVReMAW7FCJMlNtLts0SfLoF0oZG1J-nhmcHgaXFRcBpZII-rICcpFfiQUNzou7y5h4fWrGBAACeuKjLBn+U4VAYIzPZtBVOWQQymzaAyaExLMzxISPb2eXCwfAovdBJHB3-E2J"
"GeImMIA-k9-DYsmDQ0De6s0Zp4m6KfZ0YKeaH7yBIMBJmsglBAMkQzbhUn0JmSwz8xUK3lkuh2lIfzSasLav6wplfPwMTlCSRfwFd3SN82DRxBFsMF3H+245QYImmbqsEYMJhsk-uLhJDHLJCqoxy0"
"d8NmM5hqQXG5nIZPCP7j-awxnP1v2SxuwoykhbeahWTpai89SrrIz5AAz9AyZABVpPKY-E88LCXtJyzAH9q-YLJXQ8YhbDciE9YmVOe63VpL1VUbGCc1UhGCQzwiLOCngzhFDA7AMz3ADT5noakKzM"
"dt5LG3cMCXAkCWUlr8sxWRL8SvZTKzthDRZw4Oa2nGTMQVpZkaIJEO+XAILLKbV3S8xFSwX2d+Ef3fUVfbnhSy2xYgYRouaWSgQozHXipQHog9vhh09QKyhL2q0w5dLYUHlyKM-P1gcPsnr0kJNLV0"
"sQyOkoX9vguMCoaROsTkQy1S3V41QZCGGxl+M1EJHpw4662nIGSP1cNTIgpp4mLSpDiQ+pCmYiPiaqlnAOgSmspayg53JnWeYLsEgOR4PK1NPniWQlqIWC8vDn4kmzcejCzDAfim7YjSOifhZ8WkSe"
"DSf8ZLTUo7UAdmxE4Z+HgRfjUlf3jbEa6RjvDOdfOLOSyfE4YkGnvdMdjAdP5nckN5RC0Wg+hFDJJGdLFRaA20Q+GAvw8OzQDE5QD4YKwhCXJ2Z1Ydl6Wh0KsG+Mi5OAF1ozg7A0hA5YcOgwIZCqGM"
"edKResoBI1rt0iQ8Vz9iBc9ssheLwK4SpVtJa2-3GZy5JwywDYnhomJ97ab7uzoAl2Tm3gt6r0gkEDPged8Q8ptxtEDGPAbcvzq3SlYue9SsRGoNl0GTec5AspRTnhGdNwEIjtuYJimRU3VIaLC3Eu"
"NDmKpMsmE+Q3dIILhT-2dHqUo4baBeLXCkw3V4gXcFNkeUqWJxM3NXQpVLPziBN9nHggpDeDJ7Ta1OLMF5t0Uo+AFjRLWBFngGRYcjcBPv57O8mKtoIIL3AWEASN2eoLVitiG3oBJX4uD-hjVLwOko"
"K556VFE1JRKK4ydFpdkZDisWY9uxfKqDPsjUCFOE4bkbPReZZBFNNBhrl3FgWPQZmIjveXoODyi3oQ7VoPfXzyg5jDtsANsxdwWbPobhwa78kVsWKSATbQYLnXu5cYUIMYZkbU5PTVzJABrpRIrE6P"
"8vAldsHQhcF8SVzyxWz+5fAWNBP6HZ6eRwFtZydrECSOls26Ci0p0I5rVTIFVDyIQaezRJXCdGUSEN1M1kMUNKmPY2NixuF0QBVKQJf3GCELHmZvB7CErCinC0qZxi+CoAuGSfKM2JiaFziXJYH06G"
"Sh2BwbJkXiN8FeGy08H5GGySYQoUNrgkwwTNYyFh8QnceLMcMHjClTg7CrAUzzQpH8DYcJeT5MfKbkqiXavgZoBv59IUWxGS3glluwL9d8cTSTRK5aM+p8doSgT4y4ZQMIWcFX9xa184uRADCVv-s9"
"qIxdjFqwIScrDKUYIQsK2CBsPkaqxJ5RTkX435WYNFnsOI33qA7u4CT3-+ao3wdIPmqL-+H+ujJUdNmIcqwmeMj2O5VQJc0YFYeRuyiSV1JwvjUoqRQwlCGB4Z03C56tJR6MpxB0Syvy-hBsrD8R06"
"7N-iloIpbkasnXyFtzsttp5nE-e4oJ-FHdC-5F7+N5m8wKBO4ykRMS0n59Nvjpu+dSw-LyJ0onKDI8h+M6yXdYQnEbHgl4Zpi6kPjHxk9FYeQG9RzDC5vf-4XCjC1bthMYNqD1YZ2MLs6T-1MKLZpH"
"BhMMFyjue+IkRhyz-vizPoZU-aDsF6v-m-+rLQGtRJicPr+iPlyHA-4HATbKWEKUDcIsEEOCrf9J-6lV1ezOOUkwKTDowxlp8GPfnYR-cW0hW8i9MTh9nWZUxv47PXMw1P+2yxmiRqiR9FxiIov2mH"
"H5tiCw0zt5e24EPbqRIiyNJwROvfRUlJGYuXwdHFGANh2axQaSw1UzdKEdrP-6+yUKdlb6J-3G6hi0Hko0vctajJMJ-tebnREIiBKTlXF0GyLB2l5QVxCXG9IkMSRbWIw+2YIEru6b0LMdqIg2alB2"
"oQRYx6lrAlOEyDCvK5LYUiLL6NEuhFCI4PnnYLhhb6LqRKBk89N5qflRwhxMDLR2hgQWhxBIM0MUJ+PKtEfSBEfmTfsMWExdAiRgWsbnT2gtRwAn87cB8UMxkC3fl9ULwXRWySnHhsnHEgaRp5BS2p"
"zsCnDIVnLUVLyejqDC-HyNX-KQj-5fmgGOCTqqEbNAGDyjyFz-WAclY0AGZ763if-y8Jz8tHuztmKtcUyI15BBO15TJgCJ1Z-K1Ubhyw2Q-ywoEQ6L-HESyHYc4xxsiqhDM2fkVf-S8fH36bn5vsv1"
"Ik3AbWD8mOCvh1a3JS7uFZV5W9vk11YFJXMtv+dwYHVZLWegwFwVtewUXuNwFXmouHDO86Q10KkkCSmv3GKMrayRgimmGYRZ4ETmHzcz4z-8r4mcbVTizR2tDg+x7JCHeM-4TlroUMnVvzi+09zX0M"
"Usub9X88PufT--59IOEOgbm3+HwdElXhNb+FhDosjgdZ6yeEVCD5naVkCc+Fvq2ebmfvZEalwR-u3AESH+i4JIhXc4D4hXW+UtEYLuTC3-7HM8XaSmEs+Qx9r7qqwfx3BztFu5oljaTAgFRiP9FXFX"
"DjNZP8TBy9IL8VJjh+gihEsznBoxuZy+ol8aZFJMxZtbn-h+b58NTS1lM4z28QzMt8jzqgHFH6r8KMQtRBEfyu21Ecd8P8AXEdp9vBfPTVFypEq50SvUIBvN+BkewEhRItrSDdPTUqXSzK+JXbWzxV"
"QMhL3GOA4j4HkuLSunc-g8E4V6lOOK8dnCgreElJH0JuRzFjyQ3W76Q0GOtGBKVcuOel-LtCg6a7JKaAxMzr5n-+CMtfuWh3KSmyGV1BiCPkA3YOsWTtf1-pQ7DS+CEV-+nM5L8twfH2OlauTOu6ZK"
"4VwccUQMtTRf5PnB09zWd0uXTqMf3CqDhg87fI95K3uv0fCMja2KiT2-MUlbOKXntwxE+IAQ7IjQYfNISiZvj9AA1MHMJkzmFAveNEf-9ihwTCF5ri47w9LGN6eUcgcdBxemNyzpYC5iz4wULoMjMs"
"-wXHDxk7gyrD-+lSxvh-LKLne67vrLiS+PxOdiobq+48FAR757A6MC45OCFi6+KTMVOfiDZhc-29n--N0AmfRydXj+ls1EzZBaVh5JjrPf-jnCazpX5agT8PgaOq57K+rLIv+21UejNI1Q8irMlIX8"
"LUO-RXv4VQaS0XMcAZqCJ1BRtc9PNA3OGAj86ZyZZKtkPpvg0om0rAtkficZRTbL6kzM-Dbn4e+lem0fTRHv-IesfyhgplPaT07UvdvlxUUnClTz+ns4tAplSRn65SOfuowVMKYIi3DPy2on9mAn4q"
"8kSMOWO1Lob--e+YxF5i8V5B2Gq+---5mRdJk0TQTr2HdIVskkhcjFj08MKlOKPxIWH6GkVJi8QkPcnABvKATcUDw+AjCRWSxrN9i1kziBjFyejvcwUSYA87rEMNg4tBq8g+McOrELY--9JImMjOFE"
"uK06lHb3WbVn5ic2nojWiibNBOc77Gsjguh-akGHkTUnxJIMCQ-Alf-9kLJ9xFoP-+Pgtf5AsORP1JzIo0LhScVlRbY4-ZyFP6ae7KePIe54AarSLZZYUHQDo5edUwVknRjdgfxhX2vsUGE5qKsMuD"
"lqkMc6ouvFSOAGkIGZOfyq8r7WqvICSFwEfz4WbEplJTM7aFl7JxxRiangQlAw1pHPt-EfbWOoC+V2zA7dZsxaHkYfJO2tDNSWg3JBoaiB9T41n8OaC91KeLzj+4kdCRjqiCiSqDECE0iitxLEMFSc"
"8w702gfPZkUzjDXuAaUMGNUMJurLYyA2ASPhbBdbMVe1stFYf5SiB5IiztPaKrTwgsGwIQploBIp8fnRuYGo0D4ItG7yy288BHrCzIcHRWORpqgQYsmJOTjYps5ICKkntODZ2pyzeFxUCLfRyJHYju"
"PsPmIAQbpxO6ZdYnwpHcAlft4X+Y6wbXy5xg84YVHLOfi+0C3+rvcw1cGTP8yz--wI0uYZ+dg5nBgamzFGefd3CQA3T3RBxgcKetH8MOXfyHSf-9jXkDNTyg3g3S-gzUOJKoMjxK2joKHJXx-AV3ag"
"nno2gf1S-82hnNPBNN7j81gsculUrudkj3--KpZfwngG3MhZp149c1j8eDg46c51YEnV+WNs9f9vdzSPiIM-wUy+ocvPPEDXA5NQ9X5RfTfY8QXDkxqFD4Hzv1Qt7QMxo7pf-+xnsv5yNyJSGd-z9Z"
"5T-8zRw+WgIn08hOwoMSbs+PhmefDRoPE-jYSBFcbL19ke5WWQxsxLW-0aUXg3zNYr--Tgyc3v9YHrSe3h02YEVf2ERZVMXfxil501SajO1TWI7RPYOTdmLQttNbH41Tgie7Zyb1NP2sAIx4djI0v-"
"9PNkuD--Gu4sMnDeB8Cz0PZY0SSCZzIGZPVoICWsUmLB5j6k0v2EvhJj2J6SiG1X+ZxRAz4uHMR5NU9NxaH1PIaa47kwK4zlO9Y-1QclljPlIopD-ACo7jW0P+YL9T8EPmLbpAdxti9S9p90xp+kQx"
"VGhD2UJwI830xnBwn--Yp6NY6kltLbkWXRoz0vy1L6hOCSc92vNGP-+xiJC0-ZcAFyEyZ8xhKbyK7EsOKRY-Y81dkMurMnd7+lbJxWKs-JIiIo1HUem+kxsRi77--TzTDSmqdQMH1McgL0c3NaLAqZ"
"eAXyTPL66qEQGEmhzu1U4qTlMGzSvfJGaWaJPC0j--xKnQt5l6MXzpNLIs6qti3qVOWqI3Oq58TJRqJTyEzBjxer1SXJj10WCsS7kvCsSI8Rs5qI8Tnp4RIgtqaNbDCpSI6FeLFEfim0xS0PD9+6wc"
"c00o3VQAfI0AIB1q5B+X1dZ5Kif0csoUoeYwazj53CixEAjo7yPVIYZ5PQEXj+v2QeHGDGcHUGSeHpQUf3+z7YGBtJtr04kFtm+Ak62SonmLkK74nLqcZDH-Oh4mCXYx5i6GKn0B3UA8n+bvm7+FOx"
"NZCV6lolqInQy3hf9XGhGg3qcbD+Ld4v--VzPRsVH8PRRpP0g3QQ1jbTysjTF23SLDs4zH0KwjjdFhO3T5cNSfFYxjh29vIxhuTDFS9rAlVMFH39rBr7FE1e4JfC8C8UAhpUjgE-Hl0ACSm85qVIe1"
"nQoYLAbD+VNyg29W7uOEZAjLZGanVESPU2+lxQ6Qya0Is5LAO-xyL3FBRRcxCr4hkw4fs3vsr8xyiAVRV0SlVwtrqXspOxnDFjT9lGHJP6sjFvlcTNcnncDYE23Br4OZsvFyp43XAKXPWpWMd+MIb+"
"UaqvSaITtMCMoq7d+hnkHaINm2HhCdC7g1bJb+LfP9+dg8Fh-x4FNFE9AirhtOnsXLEyipVF6flwA6zz70Qx2ZdGZ8R4oHH65UYAUVDW+ECBt5J9Zo0TXE-rMzc+DmNfVUf-+lc1JG9xpaDjZzKD1b"
"dpU0NnE1Q8glCkRUMKJQvYMak6vX+Muduhezx2vPU8kxOjQifSqN58HTYBDEl9KFTjF3Q5sfPyBKhZhclyB7OhtOF4kzKVsT44er--xtdHQYPGPMbnc55KCTm8M1DU2I-ZoAs7DpG51ilxFXTS9cxi"
"r86j+rfFVoSFjJGeBEIGD7yF3c2tB38lCIZvtP-+fwVPWehd7pcV+cqlRyRE4pEb9GMaGHB-AoktI5hxUSBA-bxUsBgrvSx7i7B55ADWedO5n+NjV7KZYuBU8zfu4p3yIi6o3JUfFA9FAxrqMWjHbM"
"nzwK80AUjlcoN43MCIcIZZ1XymGUyelxaayGmxX-KhN2F0Clw9-lVaBFejT7d66cBO85u9QzdPhCtenI0EJLqVIJ-4U7KxU7BVGFyAVWExf7HVlYQ7RZt9PllUCCOMdIXLgzMjI8l52SOoo7LIJRRG"
"g1TLYcDgGvSf-6cLIP4PBZo1Q22Nt-dhWSFdkCk4jP8XJRj9DUvr3+fTYlLlZIqowMMNjZK6Ogf10JcW2GTBuAZ3gyP2NBrbFsNIx6Ex4DI+tUQhkU5TUxMDp5F2bArfwoKBZoqeA08-BGM9lckAtX"
"Nay7t2y+IfHZuQJUAhH+9NdBJ7UM3GHpNK-rq5kxVKsNRbczHAsxtWOVrf4LY1uY2JbXY+w4ud4anJFyL87vA3-19JquJLQf9NCOSYwWz91IKtRf6Iv1KaDKeml9SfvVzq5wfc3BdM7B4Rb0-9ZgLz"
"wor629u+ILs6CYLwdTdMs4kH6P4hv9LAhU7H8HgXlz8Hv-Q+disXg4-om3L8KYrdlkt-3kdV6au70li4mFLWGwq8fpKHjNDMJGSSylG-RCf-+yhpfvdjYMvNV8SBD-m-QhCgWhllZzhpHtKvBRRy2U"
"rV4Q9-F1c7ynz2i8-KNmnIIpfCASpuQLbwdP-GiDNV8sZ4DgJOJy2AyiyQfnZTQmBzH-8u7YJ6NlF--9iwTHt9ocWN7vw1zHuYe4WAIqMoON32PAxUf-g8vaFuF4atkwq5-sIeyZNXebqf-fWq1AaP"
"YdTSN5I+AD0gufPqeTnH2CVxpxmYgdDHBcDLp6ZV1oWbAQvCjTZqRWeYjNN52fEZnM58+ME0Rg8rzjAVinGCsjI3EsG8L9k99edPUoU9Rn3M74hYZ4-BCb--92IS9t1uCWQFZ8hjaNxySYuZxznBi6"
"nE9wLQHq+mW+5tqOI-uyxMo1hqlvlR1SU-zjg5M--DogV4TdBScruEUnqU-S0s2qBdX5uigP32sTPbqqhqVSMClCn8HBsYctOsFaEZAZ5-4iC1YROzwb9iktUDadfoTapXMzY1VHpfg5V-puS18kRU"
"sNIhdSWJBQs3g975UHdrEZ3MqUsudcgJE7k2ZrM6FQqz4fGjLl7VxAPVP4MQkZzWNalLadszUHG9wUxrcWwQZvgpMWRz6mPYK8pyn6PZYDu0p3hYRfumcQ3hw2CBt084anslDFY9unXBtm5CCz2kEE"
"a3izaVLlSoSwg0JAZrP0+8Y3Aa-t6zLYhTk1WDrm-VJ8UySXvQuisnRLPg-8LfK5zB5ejazfmTYwjDG5cKiOSyMUAHgbJT4gvJi9OtgocR5t0BSqw4aBlymlvxJdNb-iV8G7u34kIOQw3HktOCy3--"
"Y8GCqTLJzyALR4+VXhaEdal-Tllc7xH1wFnBpES9ztoQLYSYMgRguFxsWC5KH8Dkgz7gStIzyc7RjzEWVEP4dGrD2AunhjWXDUZUi-tswVmHwWFDYETdLeXocDmgefC1K97mQpcLmW4b+TwlUfwagk"
"BGPNLWuQ5WazkjHwp1QRlrGBR+8IwGrNaxwmiareU5N+dxvA7NrMqgbdbAwOQG8ROXNrD8DvJ2ZtMC4sZKysHvsTNbFQtTGYs6zDnQs-OryLPQuQx+gKw7gZ--2POP8oFg1Ek27ySgoGhgWCqB8rOQ"
"oSODHnrOUZ6pefBSPxYh2ms5URoVVOSVhN1CS-5gfJ8TAsjUHD1Xe3MiiON0sLTQJvjWgHHTVWPWStNpk6C2Sgs5Lu9P3IOh2B1-0oMSMgQg3Egp+paVMW0KL4Fqxt42NLwtcXuRv5qdj5kYN7je1q"
"GJZ8MpeyLhASoai7Y1PDnZkVh0XlPQ2UQlkQXAohFtBuBKebqn9TF20flGiLSlQWjdYd-GpjGCemTjm-OjoLfsgOOnR64+MIcdQ3l7gbsxnMAjt+uxbaPxjfRDQB9W7Ur8E9Q+v6Ie4wPKq4WZxZsI"
"bTKcwuGiX0rD7FasSH7LMnJO-c4Acv8yGAFQXWp4pmXj+dlYsxZ+xYqQ7OTDlSFXRPaUgOLQeZbzqBiqQJMQ5+vJwTv6mx5qfyuv6vXeiQxdHH1AkBtnDMhypJ+mtuJwczR6h7B0kSdNGdIF497KxL"
"7Rz92tVs1YsqZdv3mDJo9W9NX02CEik92Ee4vnruPtW+wOVL2VHqvEh2ttsyFt+JhjzM4F3rgOrg2qVafoCiirXSu6K9ji8GnaHwevWZTLEtOMmXbq4MaPk8rP6QsBLTZ8fzBbASUvl8qGmm79rqa7"
"FnqvaIotbz5tS7N3e5-kdkSYQdnOg3qeJBp5irTiJP--U6LG8QRlYTZBp5MOuo8HiNNYeXmBpHCJqAyThGs3F3xGn-x5VzFHrmZlnlyQoXMZFcKDN8buxbMYS07dmtbu--+vU+tbl4RuXkVkHMMYV6"
"ghQeAjRBF6c+sp3+bVPdLylMtToDNZRlIOrQ1sTHcDK1kgRm2LpmriZajlpmBSI3fSgIeC+C38uPgwskdxMDEsjiWXKhteFdzr6NC8B4uUArcS7VsglEtQBRhmUcO5XAG+SBAysOQ5VaCpXJgEuE72"
"Cj9nwrhvysOr1HvbuYM0MBaT54eKztWsmgrPxEDHJwvD2RAUrX00mex0nH5fpivB6Nrg5PI8ilFlXkPpHGKE3W9qjOjpSmBzLg-j6FjsD5X0dsm9RILdTMQwnHwpCBJTP35KpSyPX7nWVbnAV17DBL"
"2UIB+RkGP-754Cm1sSrSQ+XK-fexyalaoYjzMCQnCY7LSA6049o7SgtHAIdn1kWljqejbAro-HwlWxxUi3xpsVOx5ebERufEIRrEgIZzyEoREiok7Azemi8CxA3xmlAYn--l4HJgm41e-RQuqaN1tT"
"PyoBE1NH0sreD6pKma1RM2oiU5FGMYDp1OHOhg+VD9QuC8jp1OMHratrgYbyziaEaGZradpCxvnJf--n5sr4PNUTUfm2jEFBT+D--4XaF5buRc-Bj9O9MAZoXAo4UaCiage7GY6WiE4AXgWMtsun87"
"RGBZRhkoBYeh6VrYAbf5tfWT4GZGyRclEkVioRLpyfM+bi2AwwQJT+ZJ-wf--Y5rfn06fMsYS6P2T2-4icQkJ4SR6xau2kqaoXxve5h6nVzIKocoldzAaurEYEPKYIAjJ4qngolIMdW7ceDTzCM8DW"
"O3aNyryx3pXaTAAol-P4b8TG8nE1mBh4x7ZTiHoburA9W2EqD+QDXgcmPkraSHxyLLsWid5DlS8OGQBmVvtThA9z6AXRQ8DIJ+5mJ7qZAkVm4TAHgjbqadlkYq7kpcOW5cTTiRcbR-1dIH1F694F3I"
"6WhJG4ZMlhQBnMRPJTrsTaHuEVF-I1rWKa3Pn2lN98HvQ8l3Qy7GDYEKJ+DFrUi3V7WPIv+GlCHDhd+HfIGIpgKSiTDNiFq2ErlTnyEvvU+fyb+xWoxSSReZYWAsqGGWUdBS+pEVPEF4NAWoCgqoCX"
"MD18KVs2YoiKc0NvHj37U8wXvTq0TDFKQo7TnxUbk4atwtGNpj3ch5eDc6+uX0MC2nFecSKVvP3ePtVmxtrVL9XSFkc8ZY0xw64wLOKKh-sVaV5pHaI9hx8IyM8CciZz-6VPBbvMuuuLD5ytZ5W4lL"
"eycRcxMoeT2ioAZtQ62u0Emw-V0Ay65Xc4ESEeQcNAy2LSrhQUWf3FGQAa5FirUJOU72GhML5eMpAbURipw0UiYEafGRvrReyg4GDCYeSAo4wpEG78SVRUd60tVD0bntdHt2Dv08X-wskNhfi+iyKo"
"6-pjyk1wiSmNQLjlG-4He+Bcf8vXEczx83VTK+4Twp+dmW1qzplWfI2ovH7Fe+YFB7w7SABycerwxnDpTEH1R3W4tTECLWvlURPrx8fXRYL777uU4L-h4rR-7+OEjjGtLviGAQD0Y7tbrDQHPIwGcF"
"mv-+vRUF5tGe+ItczhhGN3M6hMtt3dRcb-fw0kDCUDtfZbpCR8oLuGrOg880St8qzicjNQu9-8T0wTFQtbl4MfZvWFf4gmKhMtI3zPkmwjuaYp1X5QiA1ILJr1-rxuaZ0jCDR1LY8aKqTSv69aXzQH"
"J6QnND1MtBYKK4YrXRWBiGC01d-haGxk5GuPXZEqUcAvBkCWuQw+41DWusCKlQTNxz93T9+Y9mJHs+iFp5uRdBLl2h--gbLI2ZLJQYe1Mwf6OxcSe+3csCw5W83kNoZrGwifX+d4AzJ40TAo4P71qj"
"+zw4BtoJMh778O1wU7+7ZGlQGiqYt6DW6yUDk9c8llj1aSOYn00CokS5d0sQyllkKiHT5P7mZ5rG5Nvgq+702peaTKM-PBPhsq-93HwiXQz-GaLx7Ov3KnBzSnS+X5yHomblHFlr+lCDcph5ujlVJD"
"PipPQ0FUON4LVG5+5hK6v8q2NDdw2TZTEzS38aMKyRv7UHKyEbi99PfH5mix+QtMNifz+y-Q+xXstOPmsfboe5BRdDHoKGbO4n4JnbE084GMwnHBnnITcGib4fA4dzu1Emoc0MRElJJSZF4OAXTqNg"
"iczNihDMSoWplRzMqOydB-n9xCSB9accqegF41ekria03uZmz0IBXEexaYjyOchCcZr+7fC3CerjWZ66Qt3uQs81LPhWjgKojPf-24ZIejqbMmNjzcWCS8H4mF1Ao3AOcGV1ECaDgK2UhuCPzuyrZZ"
"HT+74YC1b3+rYm5rA8NJ8kBB5Pt0sbY6+NDS8hDo4BWGiEq8QirYQ7dXKHJ4lKolBHn2gR1VImksFNY93apSjXkz8XFA8fA2nBG6B6ONTlI4h2D0mxve0nq5PA4eNTG9CpXPIfY63PgbQzeozEWk6R"
"6UqGMjES6jT+hBYP7hNTvxxaaeiSNamtTR6-emEh06lQxNDAkRD6JszMjG3ANc5qZGjlF8LeTPEvw6BbMibNHTyJVvIUd5oN7kJpm5OkoMTPe9hD5ErnATO1pLoEVQi6k4TCNvz5klRkPamJJuTDkJ"
"XuYFPZkwdSBPuumT6KOvcDEm5SxS-HVY2RgvY7CVCOdrVR8blkY7-I54au1-ByLXTzJ9eZiBsvq4QbcKx21GamcMhowQtpWeoi2-k5I2JPrz9JKJlqUQJERPsS6krP7t4IY1qjnXVGG4Oe8Ld40Ux0"
"84KQODzuFSIerRwhS1U9rqoEe7pw6ZDGa4iJ3yVYXh9vucfI5G4E1MLCk4Q7ZJWMHiTsRl15KJOireCbgYXShgE6i9jQT77GOcGyfpykHlc4Axa1DGBLUfiYhzqZN3CU627-hcMshUc7aky65OVx56"
"tontermpHRFQjZqdTpynXlZY1rIZASwcvILiXJ9K-4yxLxjCvM6pZQRORs-e6OyhTPwEvLRo-a4oYdL38axgQM-U5HUHXGlp8W-P9fBmhS7TqzCUSqjdlDx5Rs0iZ0GysRqwCM8eephAy7iqynCWNO"
"ykz6P1cyhapd+52rErFQI0urpyp0nn6NiLC0TxOFj9WWV5tniorFpRPHpVbGPXRAFbuDgS4sSVJG2Wdgz9L0yyv4+xtbCVkJ+DQZPSoKG3BJhFiAuqVzcjqKwR2p86BtKk8WHDYde7f1UxfsytYG4f"
"Mv5-H6sYMEVaeCb5hg7pXasYfARPEKQuDvIiFYxzaSlFMxXgYX8fU+vd6GZrf7dOCmwEIKneTYRdEBe3ArT4SiNwRjG6evg6yZc2au0gSMLqgUOZswEThN1Jz-9jxDOZvZeBZz+DpRLVxAPSsVM3Cs"
"XiSuQlBWQaLGc6L0lUP9XHEA4ODXxmHZR+VDHQg-3tC-GTPc+stvG8bHQdMxZedInrfCrGUMtSYE27A2YEfp8HmPdRrXkVpPwFLDhTQd5vJ7RyFLFy1Lj8H+ldlfjunuL01--v2LbdCfF-kdT+q3kO"
"chk8Ep2eMC9i5SP5KlLmW+PD5ecB9kSEiH+jxENm3qIckUjZPPdDkR2nFQi+oPA8UU8eNVrwLj-+zc8is52gFfPzktsNBGf-9jzWVQ-B427+7YQO1hsEO70Xj7AGO-TwZP+5+kdpe54HQeOsaJ0D-+"
"NTloxcsw0nJQ7s9ovuiSKMzg4xgmKj-9HnH-gsEQvRQ3L2N8ceZ05z0O23i1h-a2oBc8-570SNjtxvy4vQ+tC6JXjql9PJIRMjiV7iG1bej3L9kgWlu-9VKj8pMuSgfHcbIsm--7GUi1yRF-zodTpy"
"UVDcyx4Wl2aMHD-8mGXzW63c1steecOe+y+ULiq1iflNgSg5+wDX7z5OfhIm4UTgkxU4yvwEuCrM95eQQxOhUVucAbdAkUAJtuz4+AztpcQYSh-+dyeFMnile++Sg8RrABt-1sqHTRk9UhujwldZap"
"-4TESJqPYU1pyR5ZOiDintyVH2LzOCiO3Ci-xpgrLf9Lf5wnargMfUzuo7anUpGMnrcUJxT-q4PmaRz9hqHuN+rpw3--Y9G-zu9C-6unlDZ+cfhOmh2CvjjgohgtiZ1gzmbXh1lNN+DloQqADrcMUQ"
"SpA8tYUWltxyy7P76iwQbEzx7SQX9Kgsk3iYF5OtIBK81WX+gjt9GGMVmv76ym1SlFuiYTiFpa5RgDbAKkuEv87X-m6jPSWTpYZgkEHjLyv4LWF8eb7eDJOxlMuQ4OBFdTiL5C-WINV4ceMYZgMAWg"
"RQ-oYYSC4FeVR8w2RjZYFhp0UIqLbwkfWKybckz0WzawyfJ7DFkkQhflNBqUHjwVZ8mFtHoti0avHjnq3q2O-KiidkEyNlviUDytOi5P+jhM-UvEFq5SynTmKBOdWSVzmva7WL2k7ohsGZ9fzrGtY9"
"rG01YH6aJ3ufEjGGgqonhsn+y-CxgIJehZSPCdAHIBgHCXkMNlAXELApIGwkbUkYHgZKwgVqDSsqaYlI18PWQnpcrc0UCgeMpCBi1V13VRiH57JUBUqw4FsjVLkZffzMm2bWotWa5Fr-oVtHJGtmFR"
"ysxqH7zAKx1dK+xtxTYfCSP+n5sRRA3LwMNEcKyeWod0WHlcC1uySMACrnLZXzUiwPQ1-CwtyCmZXQDeVlXC5HZjp1ih0aVm0vZziDExhjaCx-k2TeutS7E0d0COxZUgEUcCqIN+MJy--+5cuA7oGw"
"MR8mvDreDVSd9DjDEnj4fXF9UfK2tzsqh2tWUcQRiN7ughKr0JpXT4A2h--keAH21-nb9fF-9rMhE8weUoVYoUIrJviQkYx8VBCL3xOntEc-7Fo6ehKWvPDyz2TCQbq98O7gymfh+SYqJFZiw1GWkQ"
"MaXuxTH4AMSqYkhxaio-ewOROeZO8ywI4aBiaB5HruqWyAIGd5M2xxNfa9vzyXs8EXFl29IhreDnzM9zqFxgiuPoaOHHVN2TA6YiONmMBia6Lan1pWpH85B4WJCURO5TPfbit2sIvNe0WbGMujcZ3q"
"GTMnAuYaw4-aAoaDzEKoKWRCfgJQkTBhxizRSZvECS2cNwXI37uOfOsrA--6fI44Ptporb+BMbRevCi6CPka3sILcs9XCwN6+iWIjADqQpkZEPScXCrEMwEIwGaW9ktKs6XWXhb-VYYDmrebYXVN6W"
"+gw8Jh1b6akIWPmxwE54mNjWhPwYIljultH41g6naw6N-RuWQUWUBxs-hXZ5-q7vlJwdrf5+Jl6IjmWR5GotMvrhdKu6KjT3fD0c3t-ix7Wzc4qfXJ9yWwePxHInUT1mWW+3n6+V7oYs25tR3nGwnG"
"CdT7p2PmEKSikdGtS55TiZEuLO0IW5lvV0WA08NGV6VzmwJFpGgxVDkb4rZo99sNAVFikra5jG-5e1q2EUyh-QndajBK9-wcr01mEK8O5A6SfQcKAqVcN56pNdMxkpGU8zw0wvFIwDmcusOX-4vRM0"
"s3t4Wpw-i0pKVyAgbYEBJGbM3vKqROLrfCnBHWsZAI89zBcaRH4bV4JAga58tBjTn4WVgzNDvfRqgTuCkEA2WjnmBOV45gPW7A-PyYfl00jq52MKff0+LtoPsY+VDwwwj4IgQlpW5y7m9txMCt+YIy"
"vI9D6Euv1ymrIYcDBa9rFHDLXs3w1JkTE5Joy4YGkuBsXxxqO27KVwIIlm17fAG--5lBF-7Fnt2ZOA0sAGMdM7I8xiftYEQ8p+mgTlLkgRLd7J46VTGBrQE48Of+XWxX7EdhwGjpvR16krvU7H2Fyz"
"iIvxZT3kxRNge9lcjsAGd9Xi0aKnweerpVPXtqtfko-S--9jwhBexNlzqwYjJxtotPiUQXKI+Oc1rJ0w4-KBeIwZOg0Ev8LBCD+Kit9mqxpGtQjUi97OjhyCHieUiEWFybDODgk+TGG7F4wuGtCTut"
"h-MDDP1ZWyldLO5Pt7OAkY1ea0JbNbdAUJhXjllX6gRdzKJ3x8V-hZKZmD8fiNfegPbxMwPl0ON3F7sVuyWzXF2JoB-UxmBpoMwvBARULkH25VudIDxJGH8B-9LbgEvTGMr+K0+0EFoWTMyP8GuL45"
"7zynPLqGrDXrwg1KhG1H-jZ49T6mAq3iLwbMc4FW3NzMThN1arZGe03dRvORBClR3m49Wy4pHNG2X+95S6AI9aotfxuImyPg+WliPL68kpvWMaMjVhWD4SSc1+f5rv3u8pFKClDDZkfhELDu2g+2Ra"
"RflvMKoSKYMUCfyMCXMB9XopA3xekBBzVFj90qCfRvGH--y9IlBQsG-QQvdl0mB1a3-7-72Jbr2qxDS1myRqshi5YJDgMPxbeSho---r24cH+Bi8Yz0qb2sK8z4IE7DXOHDT5F+xVKJMWhBWssyVRI"
"AOBlIGrrDnGx4bCA3Jml--n6Han1IihJPqmmgINrZ4seUZZFxRlO9xxVPFNhDxmJzASZAM1H--Ymx6KSx1YMsZiDDP+FJxN8lTrg3-8280jakAUNXL10NDksS7X3YCB5wsKi9OHch6CXd--9jqm4fI"
"3urTm-wamMazSuNwLYHFpeSdo0uyjrwUQQxdrbYvn-NyUQbKqk04dQS8OXNiqXY4kQzg6WMzowUSIPiwdALCLfjbl1RUknkJUlzeSTKoMErwoDzuQ-WQsUEEdby7YzJQxLx8PqAu-bhAxx-zSl99er"
"rkKqLRsoFCEDlNkjMAg4MQOU8tsTJuDYfFTVbFYhCOsGKRkp4vnopAoUDtCnA-Pw4dPoGgFEBrTeiJflNHbaFtbKcVkz4r4LBP7iDHxn95ySrsabOUuYZjUQ-1-LKSW5cQKYFpFy5BZUblZ9QMny2U"
"yFJW+g0cGNxSC7jLkfM7o6L8kNmyx6rfKRO8o3ZdMKPpF2ant6czbPxounXDx37bHwdLtR3Ay8H7qs4ELRhrs7ULgSpwv2CEQz6i+QL7LAtN3yBpGEC7lY6McINt-nf63VC23F5O6KpQextkdoMZAv"
"wQDPP7jjI3eq1eWn3bAaD4bNH3ckDsKTTS7Pq3jldiLQbaxmLEsDKQIL4jd58gsEsEMjWYCKpKH6LTsuXCMngBcpQAX3efhOM6VWyolCKW+FSQ1xUXUQ45bJLbFzZ9gCJC-i8Lr+J18ehzIoXMQb8Y"
"kle5apxrLdxUpfgfz0Kw6Uc43lKQJVvOnRc5EKYpxAPoHFZcMAK-pJhpkqjqrxUs44igfUuV8om7Lh5jIFH+41wkbuEvENtzuiJ29C1WbSiCIVlCFVKmWVvc5KBVvniP-M1CC3Ws7Q4x1d6bA-2mSJ"
"6MW8dSlrDd-h-W4zoQl-VvjH9xQq4EnQdEFrD4xDL4868YgdJ1Sj4jz0kOlxcl4lgWp5iKPCeT0XU18Ix4zhtGEyf5WR4pzdVqU3+snnzUTkbvodM40gnEstEeqbMODeWkY7F21dwx9N6Lxf8VNgOz"
"Zj2As9B9z34PirYM7GeRLQ4n8nieKxumv7HDJT+MlJy1sviLF7Xd443YcEolxoQEqUr9J7W+N2A9Ntxk1W5Iy-NBrxfX+X6pWGWpxtjB-7iFWkzjNjktOpX8VJuqr4JRhMyDRgwnf8J-Y1n4RA2BZf"
"ll7S9am38f42L+0-ltx3o8VdQm2IijKeboH9zqVMjXzPM04WuXwPt+zzRhZJcVR-5jEAgiOo7ud4-RZN8T546Vz82VdD9EhmdfA6GwnysfCyJ9PejIrzp+AlrByHHor3Daub+LVjg2C6IYJb+NkWbJ"
"F9Lyor81DaZYVaMUzl2VpxCm8jBkvppqcJ+owAjSEpUJ4e-1JbscBwt4qI+7goKhPvvPjcX4i14BJiEerWftsMA3fFGSjCvx1fyxAyUXvjLAlXsGCWsqGQHxkyEUMOExyP3yklXQTNVINjgKXNfYy0"
"HYwn38+GkWfF1fQwSRKna+Lwq4RkP7+XXvdf7iGfeWMo6qE1f+4npB-b+6n-mMV9FeAnoP9wAUgSDojpSk3ab-cfpPw1n-uLWUv9EiXxMVmkB37nCZ6BQo1Oe3VYlvqiQVFKUm3jwz-cc+uRQZ-O2K"
"UBiDqvdeU1IETN8+0xTS1KCew6dGstw90aQh35R8-zXxE4adGBfzX4CH1UCHkZyKn3YMmD7cv-IIP8wVmh2hRg9M0NichtXp+Q6fjeaVCPxLNRtk-ZYpVkFYe+z6IfyqM8G8NouP+D-3FeCDTPJ2Bb"
"qQY9yh0sDSMILYOj45mojH1AznrWPGFWT86rsbigV-AYn7mibl37DelrBuKR0fxxdfkb1bd-SYQnMZBG3NhiazTCMzVH2V7aNB-8JsyOSLrcMBsCAsidDHdfra8Kf3GPQh5kQHMUh2gN4c6vD2bDee"
"4+u87PcL0lq9zMgPaVu8g4CEv7fCfMQr4qgaoJSB3WEeuVR2FhE+H-vslreHnH1HtcKaYv38Q5AAwgLmBxC5YREUKz5ShRogSg0jliVdYThGfgGhipCOczclkiNCIU4G8aV+arQwf6iduv7b3GkCbP"
"FDJ-4KolZY2+GcK8X4lPYuBSRX-ocXCWObZnlbREkH9nC1bfXJO1v+4sw0IGfS1qBdPuFJhLe7a28Y2uQwdKfxfPx3pN4eFFRkUx+tX98JfgpgO0ssw6TyOBqOkPjTjEkqgB89QtefNd0HUVdr0meR"
"fH+UBfEt3OE+SGZoDy2WQdKJIIbnjqnkfc03yf+1sOEDlEF4SahOGigxdNpmTfjcUVsxyIKaXKwXH9nnNemzDX9rBGKjuUC4EynVqaC2hSGAgNepNSirlif6epZypYiSVZWDkzwMbqXF8mxzcrFfUl"
"9EmmItpiDDq+wueYTU8pnFWVDOybphBzPA-n8I8iNKjKNCfge7AN+tUXxOa9GE8dS8B1ni-awtP5PlfprDlUWDETJIyLk41zo9l4NHm0DNUx6gFoDJ0or8NMpnjdnkp-RISXET-NfpPpIwtgBr21KV"
"0dpZElbffq9AjkppjgDI4CXpNldKOmLXIChDsgi0OTiIDqY4GSZ+tQkxvrOXf1ebeDybGrNzX+t7YuhaCTyOMq8ivKL+zrRpB0I9kesQNyijkhijoMrq1Hpb-DTeGjbDGBYHBOamESl2K1aE-2uABf"
"8d-c4v91mnupblUF0vQl3hdFR12wUai-t5vJFqUXKFlOTBrtej9ptZPcjupMjVd0s2MoOAGtvAst9Dgt9p56B5ONfS1-iw1k1fXJITCoLbCQiikhDYjVOmHVInn9xGC1ZnqkIqEOx4aP5F76XPCmFu"
"HStymAQWK1LWDcM-n5wnKsMzSgz4E46tPPqHoHXQCgE6gjo1ksLXdUxGxNWTVT+2senDkAeh8iiTMRH2vtwS+w7gNg-uNenITboJkdbrOEf0O45ADu5GdOnEBuKgIEqHrC8aWp3J+MkmCyphUaw-V4"
"YHDqFY1Q+L+6rscNxPC81l9g+LRUbTYA4Av5qq02C2M4LT9C8RE5D4vXl6AJ80JUBaBzej2fB4akTWWQn0UkFAurpdVAW49-J4qSUCVVP+pnh227toj3K4JmSKzgZpOgC+Rl0Elji65V8zDbugGSuK"
"BV3SPzH+r6LhVlG-pZUH2DJHWBa4falIyNdfAQ+GJY8vtvCkYJ1mj8ZgZdn1nxRwBDDxpqNsdYwTjLIGZeoUXOfZXgDPoe0hUF1dWoJoLstR0J20BMS0VLBT0+dKfEuLk4jEeKuxSMX8kWiTWIyvJZ"
"kQ-MdDgziOHPBS1B6zeYtsIGBTkEglxdh9vk0vEAPFHdEhsjctkN5L1SA4izcKCfMw1mDwUlS1N5AO+wL97-uWscCoI+6JAzS4oNC0je8uaMJcRBHIcKHcwlu7hGKidPy8BQY1EXOvJ4qMgWfN5tAW"
"x4QwnH6wpRFKLN9-B3Q4S7j2uXXtktU10fi5PDZQAViOxnj8WE+o-OxAWMTQvkJdoKCuEeVCsD5iN-guXIYvLG-Bnn+oqoTxw8kjAVOJf+Bm1Mc4mctkCnOMFcYB2he-UTeR3ZBNhgTA8kEGRaNzBR"
"IDIsbz6DPaqi5Vq0iijhKai0CfH4K1MhAn2RnRo+KzTAOzao1zLIm+8TMVksTRYu0EuOtqQOMli3ALi57NSZocPS0nhdFQvJ5b9nXYjk1p1YIAyvD4YKxHDxCqPB3TG4cDTfDPFgGwlis5stZI3FU0"
"6LHqXaO96mQY0dCfyYem3ooyb5OiuMbgOQQ010-6b-JydAfz-emnRWOKxUgoBunojN2KrLcQF-4mjujcNwJweWbppqSFgifM2TBe11P+q+aSp3q65CTQkdfKIV46tRoTMJgwRE08ZGjBZ57LYJYhT0"
"n+mNQdiDyjnF6hfqjmZc599-SaT0E1Omecbknf2WhHVEab6RTWDcitzQnpxE76qgCEn8KZKsBqzchEFW4KcffWg6kRhtBWq-L8e1KXSO6AGw57L8SI+C4sZJmKR0P10bleHUf6Igo2O2qGZjRvSpvq"
"ouzSJoxkWiJ+r6A3-VazGtW+3Hi2GIuZxQZ8tY8Z8Foisw-2lj0ZiNi4h4OKzwSfgoT+KhKExsNSVWFyLCLQgEcWEAXCA9jPMzizpRDHGqrV6QEPOJzlzQa+0o4KlJVg+cg4go0OBzuelTDF0xsOEO"
"bgWPgxqMyBeA7LmQjt7uAtCapZ-4BBCRALQLGcsK7d-RX8W+LYxG89OWfFe1IbAEK26ORPSieZkzoutZ1Dul-3F6yORLT94QoRCHat-cebV7Qt6xLYm5-vsWEht162UV9dSWv1TjP9tm3DhTEpurcZ"
"yu7ou77owoYE4aMsSarSD81lkO1rOcmeWGvFe4-3H03FAatFJFE9Ppozp5Ia23MPzyID04gO9CH8w7lLDLUJ1CsUeQr9lljxidx-rJBgm19d0XFN77+NMLCeGnX0hVzDjr5nAk9-Qxg1PAirYqpB7Z"
"2CWOJGCdx41uL3jS1Goehfp8dfzch+BgDExw-kS1zkN7ri3JPSLf6b3-QCF-qXOreUDuQ9L99pYrPzZd0NVn4y8I6fASe685XQX1esotFYUwaC3I1MZMURb9dqCcVuMOtOSCHV1ERbMskoVKznU9LQ"
"SWTE96+ynkFcXRRwljVxyBIo9IPP2Ljem0jKd+g8NDuEQIiFeU7Dft3IpNog-J06zFcX7UVYYtvj8zJh3e7gth9xUUEDrvkxUXWwWo2PlYoj0WbeOw52CzquU5JoB5ItkeokFttx5iJRZ5twyscdjk"
"B5jFwyEWneBD+prSZgHKHRXn76bmFUQMtGUYQ-i61wD6vK44T6wdQIHgfKQM2Vk6Z8HTXaEoB8UY8ZdnOPzmrr2yvHzaJGqjIluN8zLhtkX-MjRhNTlh2yKOugzG9AP4-BuNZs6wuCOrgZpXZfyPps"
"ASZlihSQSqMF8XGIvOKm3iICCz+L4bSi2kLp78JBIOo7QW-UxNMpnh74JTQ6XlrOBQ5htosHf6PkxrA7X-cTloN6YZfMHk4yQgaItBQMBv5HepflSx-YwYflO0jJG3SxURobjWuULgHXO0SvuanJMS"
"ns5SBB9lo+pm1hQeMRHOwWmSdsGlSLu-Ty7+0cjwb0ZKRgq8Ydbif5zrP4MdordA8D8x9z9Rxu9LPdf7Ou0uKpwkFGQs0c4FAFj8d+axJKjuFOcrgrFA0sOSA7Iz5JA8qt8cbeQKtPflVfHBvo6w-k"
"3SW20L282FWaLXFKgsvLCJIBA4w2JOqmcTReiR7HSQnV+nzGApU0qBmXob1tHn4t8ttW7eSV37OyK01rbCTSPuQ5j-jP4uRwpXbARpMpigyQQTSC+Ca7kUoONNRdnoBs3UweaJ8pFgPmosrA3MUTF8"
"OtetrJWo5dR8z8JDo5cYWJ0caDsRsf5HPl4wm8n-k4BI-Mw5pzUlCw-FgrjABmQ4LVhyaxPR9A6So2s77LNYFGhaYogsDTUQygtQIezUBlFCCz5EmOE0jipZphLlZLUnBWQ2-JiUvt6yuCMTNOabgF"
"R8INbfMCHP-NT4TQYBc1WgvO74ascqjGXs2ci+HRARta2ABE63bJYqTE35agRaOjZ9jMkDwcQaegnz5H4V28gX5hrLowBjxcYrDHiZw7L3RziMH0pRRhXI0QMU6T0qgCN-eWcCKVPMolSGiVi91ShD"
"DQFFhkHFKnSUCyBIlCgWXTSBEaD9RlbbFl9lHA8Jluct0PFE9eZVgFqfLTeJ1dVaI3XqOuCR+qawDQcTZBD+nyUkFYwg+yqI2FZUlccJXCLs1wVnGLNbM2vC-bnadgg-BJiXa1My6BRc-yQRsmGBht"
"YQ4MXuIVtKxooHK6hRFuqZEQ7Th8BUCDHq+oHuT8VlwZieB2hKBMCnl6ik1puTsxDJQKn2+U1gGR8+qvQVH+41pZJNeTUFCQuUIA9S-5LZ3SikS5V96G5HK28NuB1hcyFkQAhoDWlMfscN+Rqo8Fcp"
"GVnvPaVx4hRWOCke8T1IIY1lbSIMNPASBC4+68mKS+BRA0IniUIKuGAr9XWEA19g-e419f+zcA4trJtbA9Io6aCktaoiODPcbiT6EIJ7jlBkIkKHsxiidELED1nQ2NcN1OCCZcGx5UJRCKwwWPRQpi"
"ODdP8vPFOEYZBSqujVVoocm1QqKquJqBCGTKuvP46qp+vSYK7ebyIB2i7M31fDEUZddklL0+Fe+lY-YgMjiYM7gxIkZ-bcQKVaDHcpFksVYgeJLGzKWkXCEAoxEmtmDP7jVDNFC0GwuSULrifsHAL5"
"JDgDdW6BwrexgqY27UlMKL0kAFzzxkPv04O9qj5e2NLGNwCYYeyBITlVAQGTLjiQwAtdOijW+loIplHC3gdjmNyaDLAoUiZG4P7lhrgoS1C0JSEjKdZD3qokvE-C2+KvYeGuc1iDlEAPp4J-ceZlmB"
"AqGKREA-uMVt6rgAMY4CvA61GmkompepqqmvaSkRVJtRHNjsoCJIuGESDvLw5-r8vmDyHLopkguwvoy8G39dPZ67xpdC4qpyzCodqgpPNFYcekl9k1pgWC5Mp2xUDbKBgZTPvP4AqE6eH9jhMsy4A7"
"6bU4M7RiyqN8QUum4GMtvDMFC3RRqYsqw+qJFfzXnbkxEljgi41EkAoVwkyCKndqNSeFf3Hve-18wIlQEQFXobZGQf2BsHVkY40JVh9zPLyqJjkmw+fE0BP0sNq-CMXNP7jnmD+JtkSqY-vvw0mHws"
"y8VOT+X1uPEFFJUOCTAsqEaW4QIFekODhwM2CTSRwInKXUh8dAsYfBkfztVD2xhD+LxYXphBKIZGQI8UZHf2wtMWjUQ9Phn6kDiCWR2UTraTHZ65ia4VBqvo5S4wEuMH6c1f5kcuJ8di1t9J-t+cBM"
"EbR8nl9tyjyfz2s2oilQJhoIbBvFOJmT5Wjw3MONQQiKNoreVEoPg4vKg1LM8McKZClATjuIMh-xSGdiUB7H5tvz5t7uEE83Jj-DGrpuDfH1kRDD6pD3dYnTSSIIjXTO2AOgWSGfx9cKPz-9H9eHTH"
"cv0n9H7T-WTNMxhxChep-RysXGnIEKas1P0qOUopeMghb-WDcm3IXN1x1McZHpuRZRxBOPWgdgZORoYgp+KwYpOpuQtWeN9WXnQNa-7IboeEJWUGTwZqgmRr-0csaEFInKcSAk6XR+IUKnHKqfGv9x"
"BJxmHzv5s0-0cVPj2CwCKTENCPlpZzMnSpO5EL-L5-tqoNQMAJVkfGmpr5E2hYe9wcqYkFyTE6EXl6VCwKgvS8CW-BxrqP9szxxNhOZ-2ldacHIdlV0AoZyJSbZP21YJAZFgoFxs2v-7mGxXKis9Ls"
"KLcAAR6l-3H5XD8zBg65iTCHZuLA-s03IhbjGWcchPIKgPKYRAaD9Z5YKRwaGuTFzSCOR0vGZa6oQpmRFU508ZVlVjngB-Pf5qklN6nPYCIkgDAs29D9N4nnvPmqt9HpoVKJgAUN-hYXGCrJ2W+n3k"
"owYOtDqlg1wSVQyW7-Kiv+0oBn301H3NuyRAn1LUJSyhQiZuKqv8TD1HBQjdRefBI5-cQ+hDApSoK-1BxkTXg1nIkrKPF4jn+5L6vM+bC6+W0dncZw4OQqDFu8s8RhJTIz06gEHJ1GDgBw+rjQtQml"
"t7TM+EvmLbjEOV1RWpErugzj5F5F5j5ay0ZIHhT9nQr413Dq-sTvO8ajyCkqpiNAzrQiOjf3H8ReJSzfZwg0sDwIOktzpnqGEf0zbCozgo7vV8m-9xJDSLidT7NJfEcQhqjU6HQ5kjxWS5rXQBvxGh"
"b8WQTFJl-cY8iRXcd6W22zUH+Q-2-uJsduXu6uWOI8d-lJAn5KBnGlCESlcjtcLgw+1RuiICQnmKpAibF+afoolrVsOCEUy8vHRVlHl-rsGaxh8cN6oHPxUahtXWLgkdxscmxJsckcrN8YgLiO4pBm"
"0nQsz-DYpIZURVI6I2XpqbzmVfwWifL-Uij0X+K9QIYHsTQDvkis8Pu6aIs6WgtMmo6aWQlJ8JQkuamC25hRq8gzaHGRUb9KelgR-B4YbnzYmX3NPH+Il9d8bxyGjwQa0EzQQfA0Wbv8bFoQNC15mI"
"GAERIF1Xt5N8bFuLCMA1empitgGdUX460a--DUFE8SPo6GxiEpMgIscpKT-KjwPF2bwwTTAUkbACMGMirCIxvrWTTRmPJU-h39xGIrTvrAjHH3esQLkpCu8-1t14DylEPBE+-XzXTT38PpPY-Kudfm"
"pe+AmoUECnRyELDFnWLpcXANbaBeLu0mRsuaGQAe+9uweqVacjsAfBQ2mg+7LFYkRSCjju72WSwQXRAa9Jyd3i52ZAaoACFLKYUGq8qpFwA5GgDjuxSLJg+Vx2lf2-B7EWaP1VSAot9uhJChmdJ1VI"
"AX0gqBDQ63gz391TSSLA0dSwVHptnl6g01TG5ULAj40DmompMzfgr6rGR--bZqFuCMyQjiC26AQRACqWmQKaSV+M2ry+X4q0n+8vVKGhWBUk7sxMW4MI5klL8J0TqyZjIwbMdbkDXnSeOzwkXzJgQI"
"8mDlRo8kSfYtDwDyhsNIIKK0kNP7j0HwQ-bq1E9VlcQQ5qQnOK+o5Kfn5AaBJjYINvi0qqoNrvCJOFOBEQskdcQkQP7ljcGJpdkX6GmIEPD02gNUFCE-osiOyb8LjxzXAYqUqYcpkgNJMABZZDHH2C"
"oUET4mG4C9R+BgQnyFDQ0hRBzA3G3Y0+8y77bn1YsB6KuiAozeTbU9750WaiOVjLI6nRqS1CHiCoFmOKxgAMYmkTczTSEiaQovEBXAEgVYuVy5GXQwfb8OWAAHBxnCkFrja-Fud5-T3Pq7xkb6nR8R"
"1eKnkaB0lKIj3x0BQRLnwS9NehK79ZFIZWJF53-b291xIj5Gj2hXb70WAtPBg20SRzyqFSMK-Gw7+3i869KKWYjU9HcBBQLGeLOJcRQXN2BYIUhAxbeBLMiwOeb2RhRysihOaVFxJYCZwOW9giVhld"
"eAxuMDsPmIwU1iW5OqI6iDadYA1bIBGIEDpSwni7tNGkDwPqECwoYypCAA4oR4JARlQ8bcnJlh8N0QYZWVXDICcQZuMTebspYBHK2YYAcfZ2L1tLk0nMm0fhNCmq3EhacFj9b4UHLEDjJPcbCAs6Gj"
"QYVffRUKXwBbImAFJRCUANJEm45FKoVkAOvwmLAeAhsCPP4uNu6HEm0bLAU1ymC7Q7x79ZNjl+mptscaVZQr2R2i4GszTjpTqqMluAex51SWmiApFDiqEsEEj9ktyE92tsrKVDBqdcjS3c4zXSt5eo"
"aSfnqITwEJ0Z+H7pH1AWE5XL1ZTBAih-Af7exCjTFJLF2spbHUO+YCDwQyzQC8xmova1gEqwyZbsNMymjqgAaYepGuPUT6ikSAUAxLnt5KTQp8LJDEg0NKloNBVmmsA+5FVBEg2JWZJcVOKR+CQWDx"
"s9j0bbRKW-2MxQ0e9BXX2e3rZ9x3TPouWaRtWUw-OCcMfTgKl+HHTytjsLLC0bw6R4da8qUBsrNOFOIBSgl5zh7WEMXuaQUFmxKBUnY7VAQMCCtK4VU-z8qC6ReuLhcVNy+VupGZQN7TJHHOSDjt89"
"kvW56qTSJo+AlpKBJCElbLwIDo5M1wGwbU2cnBy8ArApyZLDjypAQNYcDF1Btc3Yrjaw6vn6aC5VWpqoDLUPyBfjCkeA4XLCBvQZdEJ4avF43KURIQMUlaORu095OgdF5esy92DxJF37LpbcZxj8+m"
"QS3GQzT6pasThAQP8cODFoFhSetRqWiYn39XYt5Ie8lzNvWf0aFRZJXT8jKFmVR9wVWkGzI+Og-MlwqeBrH3CCNMHYBNdBX24F39nAq1avD1R5LnIrHJ3KLVIUl6je+6Gwi66OE6j9Tju9ohqUhiU2"
"lqsGVZwQ5AngASkJ1ACk4cIofJDIRMwtPSwzLxnD4bsElk6oYgockwt30Edgdzhg0fyGF9hPCA-9xNQBGYqLtEoBMKblOR1AEgBOl8P8NsKmh0qaBWTDAH+UkQv6fO6wFREaWBQBY2LSCAlGFsHTeF"
"OAdulyP1Rs-OgRgdyMdLE4UkfqvDdaujEvI1pov9nHBbhelCwWIEwR9TmoGgcP6dpz21Zh8zWQDqSYsv4gSbPm68oh-yERPP2WZplk4wdiKPPesvgJF4jUcpXeewWFEYgVj8UKJCXjD2w1RBjI8y3m"
"SWkGQJPVTgelxRn03--XUdZDeEKME3IHG9gsf0EuKz+R30Wn6eAwNQHVHe5he9KCpViUGRYTzYiTD18oGuCJb-+su8iDKLPR4yliIiDkOwNzsDoJD--obH5oXO4vk0r9k6D--6DPqsQwmJbm3TYR+Z"
"4hHCdSlQKR+hQ6SEoHuTtfOTbLlvznvBpGhwPCPsXkm2T7s-l-XPRFtp0pQUxvMTi7mBoXwHL8L7pByvPUGwyDPL0vhIePzUX4f3uSBmLD-UtQQQpemBclHpMFwgHBU---A-M+EQXFT6z7x8sVm6DB"
"2Hlf-T--9aWwkpVULLG3tfGmTl7+-qHILFy-GDrN6F5qlPe85LmbY5j51ydeDoqyjZDHDS-s5d1uc7aYzAk-IiIFle0kP9tlSBJBrYoL9Vhr4OqJiBI5guaTJ9rjJIkuwbB41caGbEqeLRpTid0NJp"
"TF8wfxB1VVQnR14Tj39teipLIkbD64g7Db+iu9+dUN1DTlxdWVF0VMyW30hmhERu7G9CQuHhwLXQsdmYk24Il4OhbiSiqyuQRz9bZU6TEZuYN2N-C7QRTGGx+uYHFAK6QaMHjmOszA4B9egAKhDLYN"
"pS6NS4jJFQKYYoXTvK17Qs6cjIPhP9nuI3QZfUCwKbEmL9vU27WonnWyNKPTpFlmNlQCenZUp1DJRx5BUceSZP0+BAt8Cj8Gde-xABoqCw0kzauHqPrZOHEIQmcZs6MBOvqasaJ7i2opiUgi3JaMrJ"
"8AcAUPEoKJuVAWQU+k0dAlMkUxRjqyFPzpc5KoTJMHpcQlLz1Gp5qPx+TmRoXs8DTlPGU1C5fGoK2jyzgfpxCYMuiNZ88HFERkWwn70z-3GAqgOhQ9rJ5IP7tiWqQeyN50KJEFIBCgIsGIo5xtrU5D"
"JclicEHlArd2PHio80jamBvRi9C6oIDGCEl1rbJJdOzF5NEc5E3xLaFkmY8zHEwwKCmXJy3gw9BRys23WQBBbZFjPhvwmFAqLEpiMrcNKjn6KbFCH8cyrlQ8BM5Mk2dNnaMANi1W1VT5MaoGI-28RA"
"IB1UCUVfha6TkZCHJPU4sNysMTD21SsqIQ97cFzDRvNSpalTr6cfe6PrjB86THWzjwkSFSDMEcRViNLLgT+4uHj98+85Mpxv4vKgiA0YMY4Eb2fNPQSsydTIHGT2bs7E1uuLBRiSugHC8gTVsjCywT"
"EmGxJmEiWb0QHVQMrw1wAVk9DRnDkdpmI30XAYuyip2hyeQnoEXHVniK2xpd+NVKvhEdT+8BLKizAO6fBtMhvov9Ni3z1HQ+tR0KVC9XJk8uC43BMCGJJG59nQEwBbmMSp0UJgTC5a-ktFfhI2hRLC"
"Q93j9E8kZ6ZA45qjEJJE5WZFD6ZDyccCgTOT1VD4KnQE61r4PErUESBIV4S3gQkmG+KtguIGVIlBfh5MgTon-hFZivPWofu5LltXaJwbwgBBiU8mgPS+FwFGdlKyUKVYeYzfXoKriMc-Rw4YgRKX4u"
"HneGGFMKAwqq5OI1BwKRZ9EL68xqQz3Z3YZWJcqNqXpM-ipUXqJ8WAsjEMkScZd4lHzQIbd7leCqUmD3c0YY4KBIiElV-Y-7iveop5caX3RZL4SMw4kxvYkmNKJJdWRNkgqEwuaBOPePqpWdn4XSaM"
"QAZlXVGSZL-Ra0PYUCoU5iQEwfRSZi4De3RdzbBQ+pCTK2b6pwOvZPM4P-cQH3IulHbCwSaQZaaAOgzHlCSGXov8z+G-z8YfVhnaS22hZ2RRAWXgCXcMJUmk8DxvBj1OeSHLCTOV0EQg6P427FH8Yx"
"L43AkZTA4ebBZidOvirYT458fWG5HzNEVJM3wh2jC8SDSxCGjaCK--dO+50q989xLKly+DY4iYM9lC1+KH--9XLO9xtISvrfGBkNrXbbP8Rt+jnhRaIl3Emvsu-R8sBh0usD0IJBJyEamgYXLxKAjy"
"TwzEfI5xHIysHR9MToT9uG7g6bR4sfma1---2O1FV4gaaS0-kxf--ApQK2HhfWrDaHrmWYk7IINvql-Tmfu-0I9aGqH6dhc1Nwik+dWjANk3V8jY0ykNdG1P5rgk0UEjGTuSdDeRXTTkRgeAsN5OB+"
"s-Db7ykRPiKleoeAUVO49WvMR7OQtbr-5Gp8tYKDXNCCTsMd3BrzMAjJmq7SC3EQv2AEgNk-9LZf-8IsyWP77sOyLw0hL26mXXPcDibdjHNr1UXbFbdbU6NZh858uL6mpq8UQyf+ZNdsoZXH43Rz7-"
"UR-wWhwEPUicCjEtK3ZLJrjrX-B+JGMImNki8OxseY8HsamWUlYWp7YFyKg1FHM5T1hmnY9IJ7Gzg77--I4ePZrTjv1I-fR0L-DY-5DRm5zJdOa-8DOWKGx8lVsib8SApJuPbceORwgeC5oWVhSQPS"
"X3dniqgN7kbV+G0oNQU9COg8fpMT-U6fJ-l3APwrjgvOoXl7qFQFhy7B3CYfnf-w--7n6tsH7K1-k5cBGH2XsjG8Dy-3gC8+R3HF3TWyzRBoiJ421KL33i9Afx2AvYeaiztiz9abHNf486F6LAhszF"
"yMRXeyX5akDEvKqO2VvAxiOCcBFnHDxByBQwOrsKHCuTFdETpuJoFKp0egi8Atn9xR09emYO+yNz1mrhtCztuTwwVpYPNcrMkt5F7GSi11wTC3lDggdCHcxtqeBAB4xY9jTqWoAKh6ASsrYWYx-Qab"
"nwItHcVdY+APEa+MeKPAlkv4fEG8rJ9YuclV6hykYToYQUVO64q2YKY4n0z+4u2UcK4EEz2lo2JMKGAkIBP6Ke2KDKssQgsPekS2L-R4fgiBMhB-ROIIQycsR8DV3A8J749vBm8-3Hv64nMqBc0VCX"
"7CqpAEHrhVh25QZgjPgs3LLBwGPJ0guX0NFHy76Sl4mgYOPplgTgwFhpF8RGzUunfa2ZlQyEttkwa04Cej0dmwd7LCEWx+EuanXCwt7kpNjgsgNhVD-1ucAqBuU0fjFf-uIP+W4ckVa3ww1udmAnKZ"
"t6yMrKxeYPcyQpM2o1oMcm5GhApWHLSaY0JFI5kkgb3-bTcoTnRiRAcn-uLcSPoS0zevAe-mflq3eDOj0VOUeKpJOmlsKaYDUFINCnXHZsVPJZFwWCn4I1y1pplVDTRruqmPGObNHIVPUZEWh+CCkp"
"DbIPFNjcbcAChnJCAprQeSvFOwoEPgMwDyQHTzQAIrVJJsRpSm4mkbQxDJsGHThittZI46r1UFCCqeBKHssB93KpzrGvIYPQnw2YwZCOQtaMlPEy1rDqkbAk1KnwIshyNC4n2sxFwkO9vJxzLLmJva"
"bex0qgwhqeUMrQqCONSeflR54INSmdMZRpMK1Py2DyNFygpMXhn0QoQypjCyhTV7IL6GovlERmv-5FDK6PocaQpYeOLQ8-u4bPwdeju8YQw--12X0d3m5Rp2HDuBodSsR3sPiBn-63Kyythu8aORrf"
"OZDznL1S88WM+HKEOKwvJN6D5Febr8S7gr48xA19TuobB94n84pxFXdfQKJfMKOq8OcsYx+ZTWaEfEFct6cHX9ji5gTp9+LYI1SV4kV5fjYh+zIzP3v-e64KgVc7Cuf-+xdRYxUgPZ7Ldwmy0TKble"
"khBUVhoz9DA0sdTMPG7TSvtF9mqOWMXF+XQvSjv+zVNyvtS0XpkhVFrtfpuS0brMjT5lgkFg6SHvZGUyXBm5wJb9-i8xNaTcsZUAj--5ecL+i6Ll3NDxRwzsUtlb0Fx6WX-8DMjq+yZp5bs9uytZP5"
"v83Gw8I0N+yp88n9OXIMAfRVj4B4GCCV6ojtcVHxNr5Ef4KLh51v8--IhbknIsYnj3lcQE8XCkBACg6Vp0rMFF8JN5j298JGcXn14PSK--Xz-K-yVUoQKru7ensXl9TBglGf+Yw1YXcbM4QmIDppds"
"lmvnsKunX0Rm7LSqXgJhFsCjz3GEKDudpYPh3mz0xgxkA1npR-4uEe9NwH6UbtDHWdKAxMq5e3Anx7PXgQ89yFz7s8SWPy2bK-vwADUuOL-tXMhm7b--nSSwZMWPoY2KSujxlHNEEaBqTkZqIqp5Aw"
"8ThbSVwwDUSRsmj3KF5HbcbMpKmmyePiM5kzmSGkSWTpJ-t6C1zmd3Euq8fUFwvj97Qke0sJAphhmN4w463YTQPRLFFQMXGFIxWZW-2Is-srqzFKo3mTDGBOzL39xlODQsqC3ashJWUB8yXzrfTsTk"
"o4nsKoRLMPf1MbgMfr2WUhhEf7i0HllW1pO5-fZpD718pDGg8OSiaUWYXWnvdH87Bx+5mhUvQF4MHNDqcrwHLkWDyaZ99-uKEKMrU+2Q1qd+WdDnCIGxZe40uSZ1ULGuhoCyjV0MIKllsIEMjwdaOI"
"04A35KTqMlkdDNFUeT-D2JBuDURTo1nJ4jvUHFF6MpsrC1ZoaJlM5--aU9jc30o0vwZYtGHWQooyM1fhBP-+NwzTtv-+xz0alSQx+-OEqmKB9DpsGUcP4CPemNabeW9-8r--ZvZNFoonDT-IvxLtCk"
"QlZZkMa6A5RrW-hfHANLJxY-sko3H1fpcTWtWL8lhrmkUEMPp8XsRoXSX5Li9HTwv+KKS2z3AZCInlOj7OY+nPh-dYYk2H0sC1VTmtQdNGHKvCa5gi3kTu-OYmKjqYGpVY63wRAJAoIKADtdB++42e"
"PgPmEySp0+HiZnZedKkCZ4s3qUJWoH8F8B--2MdkJtlbja2PEgsUd8e6QCH1hyydHWIoo7PAbH-CxlZiRXboNf4aLxAwGKLbKAofWvUrkt3UTwXNwGL-bSYzRXTGywMK3MCwgNR2mWUQfCD5dzqYqT"
"Emt0fohLSakc9fKUoyYqkBxMpZZSlkoAfo0yG6aPySx0dzqy6YBQqQQ-+xmw3DhKnEEoHxCWIBrGSWKrX4SLlTT5PJpYrkC1+O4rxIggnXxXK4Yr14BC1l+S7FXyUpGx2FmZSOjwnP3sy4--W6cRXZ"
"tr57VIOhMEPRk66rMJujOF3zb5OBTB5Dp3oMNFcnHvOFU08IAAYOkIs+p0jkPVEH8KrxrzG2ydZ2pqL3EpnYofkBwNSA2Cd+CUOB3TyuzGdSE1euDn8JNSlhpEcx1GCKdsFxrCZcTd7Tjs9BgflKEN"
"wbnNmMzfgbsVSRdqLgPg5BXdWgzlMMHfPj15g5xIjpbRAeIqqivwwVhjKS4AB+t0q+wp9jS-e8yDiqyiGLD2ATHOYbr8NFklCjw3TKCqf3JRLwSlE2OohwR9oOxSRmcrFSBFFjRmgGQhASqhyrW6YE"
"Mo-AQu5F4Skmv6uRljWHs9njsVMq+9i1vf7mBppGalOAhBk-Phtbp7lwcxLHAQ0gogJ8jSwOwJHg8wvCW35MAVSjuo4vYe53ZcjsaiQqLO3Le5IT8SqNcUFtQIRySxqaEBF-b06WLqwEYBqGH6ExX+"
"2tZ-Fh8DNilyjK6MGJPUwlmoVcit+fzSAhI2jiFDmRtj4oMAKctwIzkKskGygYBRfu5EAUOxdNII9sxXbGwfezdPLqQlgMrYnDEfhqf-83KXAxJIC2X8CqM5-suYgns7+FAf2u8mHxwoZJSJxdyY5U"
"YuZZxi-+LITzGkO3NBtzdBIsR1w3SwzfEx0GOl-iSYVBqA8VFnfHomNLJNZfdEefZ8+q5abdx9xheXx82hjdM8ncBgdC2zvt54WiwpVjOuHCEGP3T3HGJe8chV3vC--6mJTXQVaebT85bFpbNxO+Qu"
"pGHX8Lc6JLruexRf2VAIpsv1OvkgwoNtBk+XBrWhkjTfwnoMU6lO7yNzhb3hTKJNKZeVJi-59RQ7rqKlO8bQlYrgT7OBzSrx6RWUAw09e5plDzjYIVM-JjAFS18Cslr7T0kgMnjrQQJ-zP8ILaRUZ4"
"9T1KlqW-wfQn7MvsQp9gn0wWfIYLVMhDBJBo-hJWZvr1LF5HLXO-dZAbEYafUzfhd3mZKjr0hdOA5nIeBRM2GxB2ruPj9rm9nh-4jgPWsiWBD5oXgy4HBf8XZpXqra7sm3gvDVWIvdQFRlIDGuiQr+"
"b+wPoMSIP5MyjlPbEZ5T8Dc-EEE3lGHvrWetZz46Bb+EPYrv52L5YxS1l3RqKJD3xPg6Nj+zfHu---C6eGX6TC00GSvbWckUUTof-K-a4IA2H4OFg-6GttyA4PF7DKdpPUEHmuXhChYuoxUUab4kYe"
"vvAzUOYivoVzbsEbStJMyw-+BAH83q0RrXAR7phsdtgrP5iXf9zzLFW2w9tS3+BRQk-qVReDl2p4sVVSrcDJf-4PhJL5hsnw4SeKjtfgT0XpBvawf0LcYvbD4ERuVdRavcnh1K+KfF36MS3Miwhz-9"
"9WVn--YwEvmJSzh43C6wzQ0OrG8lBv5d6e93PuwS1BueJ4KUalOJ004EJVGTBehOSRPSCcJp6yDPzMegckSP9zOuZFYdVZ7Lj1qz9nye1BEUiXKIBFLgkpbIokWyGTgd0+wso1SC6THQLnD4OACpG-"
"OeM4oNBUcqjsw2hGECzgBD2frwedo8hyDOt1hfo8SIu3bsMU1Pe2mDISTjhE5V5Q2jPNYGB-djQBQ36HhUWk4+GZOcy-fx+-jYKdZyAUILnIo7vmYeRWlXGN0edsY0XjofBxmWF3xzgZbbnC8mazaV"
"zO3GZValkSdDYpnTzPE7tVxs-IQyc-28dI4PD3L8a1R--nLXRvPJ4WVzcayMk5uehb+5yll--oZWgahFPJxJ8tQTsxndZFoxUVYGDGK1-lDpzLvntGRk8dJAxmt7nI4pjm+eGcwLNcm6AL1PSNj-Wm"
"8TeWpmUTq3VtX223weR5n--scc2qae4ZUL4HNP2NTyc1Gv5zG-f-6nPAA8Ave0fY4KXA6JIuVocxfTFC60fY21IZaY4wZr4F8h6Xy+S0uw22NRQQ5vp5+Dhx0b-kya+OAJchC9WVeNo2W7KVIwNiDX"
"tH0nB--XWedrX2WITA6B0uVhxwbNVBmPbHf+5cZLsNlMYVT4ZDm96MLXeeynwPjfftE1binsaY2bOowtiUls+dHVSnjo3qIe9o0MAsg6BsEuQa6feodL11bl7vdoeMt1+Tm+v1tPd1+lJktfOTATO8"
"mvFighPpU92tSIZ8bmgbYBDWcypP163-9Oxs7uaXDTWLkxCYfrfSg8mzxbpPGQDaHIOjEBLpZY+n9xhZzfi584y3Ll64qIfFJe88BjlURz+byreFy+QJFYBvI1bjzbqtrNx8GqgG67o4LGt1qweO8m"
"oRjQqjDLBrYbXCVYJn-uTeW+Dlur-+xtch1Mt--17UGZgjE6rQgGK-8EMBL58i1KIbjLzMSKLwPzZmGIRczdc0AhmhKExoismxONPsJ3quZiETs66IvaOB-w-DoH2jzrQ4zpb9Fd5drHI4JG3+oL83"
"hXkFf7bxIs6LTYYz29eWhv-1cSKjf-O5fBkUiy0f6BL2X8SOM1kqvJQS3sHeY504IWv10W6cTcB09fUAz-Hb55EoOjqZnUitq8Aduml-oPwM2m--Co4zitryVSSufjdXgg-kzMh--2MbhLdpgmN61s"
"IE3yGN7H--ocUb5VXVooGPAtfSiIwTeQ20G22HwWVkaaKj5LPVy+-W6PIKvBxgIoevahJE3NrHwcKaqf51FIv08MNpfp1xkNyp28zOhocjYHGfy0F-757X1Om3xyUHUGNmnbLSoIhbY+KRf-y+Gnt9"
"-wfeaFeYZY7c8GWt+whfb5LD5FAfHDYPPb1roMLW+LqIuBkuku0Df-10qdNzcAFJSFxHRKoXzqYP4P02Dw6ulA+ChwtXlYEqlqUEihmaOI5A05xNyXFCEgcL4tIIBf8BC5r-6s2gr6SAXwf-8bF--y"
"Kcv-AVhbGcpzPhyCLZeR--o9xkpeR+i5pVotdyI3HeDSQSGKB57DYu8CSQyOLqiuXy38lU6Ifbek7BXitXh-St32BEmltZXx4G7ZvAmC6b-uabK5sY9Mf+BfnxcZxXezx5ouxvwCn+2oA9odvAV3+Z"
"EC8bTaVHke+O5pcwwJaG1Uz18OFaNH4gU9yqDgf-GnZ5qOAiQ8KAK7AIlCW3MCMFb19C5hIOJlsiqhZ-jGvjfBwoBNqhEhKzvK-Mi3c6esibm-D5URjUnPlIlb5CTv21RhoMaLUJjsGiS+LodS0--7"
"HhTwPtYliLiVASg8ILjP-8GtC8xVSoVRl+MBOflaQIrJ4vDQReRkufq2Z-z-iEFxi5j9qT1t8V35Kr589P31a78B4vF109a1qjma1HjcB-yULhP7gcnScHeGYKt3P8Ud1HwQ-rfIgSM3GP72NqQ705"
"OPhcloNc9mcHvo-8EZwCanFhWUGlehOW9HdRvNZzMupZIRmV0gpUX-82gf0H1bT+l2Q6LG8hb-26AAKci-YPmzs0BBTdivWCSM1CkA1wG09LI7YFX7VDvCrioPEaH8jlo3y+J8arudBLGE1F-06Cu-"
"Qi417u+vcVbOQDqYLkfTYeukVGbUyJf9JA9Pg+vboM96OIhltMNDCylZZdnl1BrDeJgSdfjuKhPIYvpIf5vgmeaetyOd90xJe1eVAimPZbln2bjjkrFUgPxTK+Dc8C2XhtWH9QMP8nxNbhtIYvD-87"
"+7zxkhP59vJXOmHyszgpjjuE--P8pcIZP1+0bhH07--0f--Y8gbx3FWcmv-g-CsVBcqV4aszCNUVhuFVcvdivyNiKCUteLdEfCzCweHeTWYTi6uBDLz0x9yJP0qPBtuEtyVd4Hme8yPGUnYx65cxtZ"
"muai3+rCsG50cZJVsWcdiFLNmGPf+V5iY81HBMCFCDTmnHh5HHHeVBSpss9DBZ9n1KOQ2aut51ClS5hrJD2+HLzbYh-sH0dtFfKxyG3HaPc4IPh5GrWaiZgW6XcxcTOinpdJDwzBez086kIgrz2Jut"
"FSDXUB4rYqHrVrArVQ5Z7FbBZVQ9DIM+gIqAm-0oxvHParACCcAHm9RICtwInA7D7mzjkMzj8QwOiRt+cMkEvqMtmEUZXv5m7I6dqcEzSdSAg4lkTLcszPcADJMQFvAwKk2W8XBLBcsp8FDCET1MPt"
"oU7-FlxDRfrcMYgMzDQIeoNpy4+DGQbQY+JWSZUP8LtUOiJHo9MT0oWL6cjC8JEZawpCm5iC9HxWJOcv6Xf1ek6+QjQBJIDSKaGp5uTRU69USVBOnmbG-iWqk8HXd9ezaj-idJVlItjNsxgkWbsx+E"
"-9Pc3eBieX3LMpTFrr4J9jjAM1QSowOgV+GA23u5gBLmA0C6WNRi29jgWptpWwosHgSJuz0N4mk-U19Hrp1GH73Ci8AQy3haPhUcndYUKK2FJL0CvfFIOxmaaVC2C-k--+x55mSC5VmX7XiIEBaKk4"
"4V6Ai3p+1qV6mkb1NU8cq6uoNDezoOP6Zz+HktZBH3eFIJShT-LqxrbaxpecKiFByX5CqL5meKglbJZjAf-5CjqefUvFJMkLjIvoYtYNnmcuJUf7fIaq8rKLSi5ZyjzMOIs+KOaNuzmZiHdL6EP1IC"
"ku40GsemRN8dURqSDCvVSK0PW2mC1eXARs870vHIc-H4sbqK9rbpZnbxcShwLgRtdozav8-xYoGI-b-Nm5WyhBMcBzHjXgcEGw5QbAkP-8nPwQiouyo6dN4YWz5cSbRg42FAB1xZGHrliaRhZSBQX0"
"-KR5qxhogw7ax8pQ3D33nSc1EDs3r8jWteLCnA8Bj4NWhZqVchUI85bL4PIiF9LRmIZt5uINizCXPEHUUlw0qEMh-8KvrqQ91eyY7rZwih10pmNI+lXo5tl-QrgcTCr7sQAcy75mtO9ipg+AprcYJ5"
"AbZJSMdiQk1Qg9HhzqmcwZx0hkYpmSh5Ob6WddZWpbKo8bvYSF1r+ECmD7H--GQeJPFjWHuHYRWZkZSN5+vORX--Yu0EW3z+9NpTFM9d8LohA8a24cCOljv2E3KcPRObNQXnlwUsQwsXbI62kIRAVt"
"EqyV6n6dc451VZuAce2BQZbPLbLlZfA+l2+AFRMPQP2bSNhoRHM5uckw3TTPzv+H2Qu7UXtfDxbt6DBIBLF7mg09G7riQlhjGIbwsQZpWY2d2ng8EjiiNSWmLZTOnZaVMTP9qTbxuzD4uNtQ5ZdLje"
"2px447ksIyOGVKleVwNYSQfNEkWh1MyjnNp4J-T4ot-8zEZzurRFwdHVLUfAx5dZzmG4N7-K8ugg4J7GjOnxuMlaESoypcJeBC8GPb8Lfw55BPyx2ItWgN6AQ9H8NcYOf2Ynrs+BzeZ4fs1u-E2rXd"
"5-VDAFrj2Yg4Kn9G5vcUmDA7fqJUmHqMVmGPjYc3--T0sb1sp9WQ10f7W8ModL4smfTzvmnsVFbZPlqrtSAo-XDVHSQtd1KJsysqG-SoaSZrnfmuetBpzq+PxMrzefujSnBU87t4Ds46NtMNNw+mXy"
"hV5o59ilvi3jz0UBiKu+KZVgcqKcWDE-nUp+7ovVy0A8e3X9u1cp5oTKvXKNgtHhgC+VjTBUh01jo4oUn+ffoYIY-ExXAFLoWVDzssMjTWxxUEnzh8RIyrNYNYr7NPy4EjxtyGNy9Tys9U5GBto9kj"
"38Ax0btVKGwPTqThkiif8DViGn-+hny-A9T07s2KNPpawu5rCIYXLSi4ZCF+kPoPctE7ldL0yo0plGN3dDp3bXDO7ht+NgOj0fmSUD1ImltPAP3N6FbWFHSOYe-LM8QgQSd5WswC+4tE0XStHKPkKf"
"F-+HzBd1juLo5OVu4vFt44nOV0EGdPbrXrBaIn-FWkgmi0uDGMvEyCk0EoaplxzWvDg25Kt9iIg1+vPCyfoTqaH4MmCrSk5YoIRyxQhH4UGvz1phRIU53BiWqJvd-bxFeN4fEB70VggVS-TWSmqLwr"
"Dju8pFdokiXDzGwEMEQcSFwy7hYUhixyTzeLDd6K8AJWMdGDcVHg9gYn1gk5YlFI8AVGYBaGnoqTcl8WCqyJZKLqqFJTZRX3BwHyFRhoGOHBRLx97Ah4v9cgixw2vAwLMBRMJ-G0-3MRQb1JlpSEvJ"
"RmbE1Mo+g1QJEy3OL39vilkW5bRLct8qJmg1EaIqoiG9xWOGlFG1d45QKQwczzfjZNw7YaHP0tuxmDkhAdOJu3yElWBWOSL8nTplS4WLqejoZaWMmMYCzKwxEIDsxNAX4ZnRlQByL7eQGsMMDE1h2H"
"DNElqc-HEHYJm+qBiztxWeNrY+hx9tM7adt8P-qX+GcQPMvzs-l-iflt5yGM8fiO+SFB2Ldxj30ALyrWbpnwdxIJ+DydPoo2L3P-72DrGRNvkKUAuGw8EE-3Wmkom0-W8Aj6tND6HcBq3yJnn8lhU4"
"aaY-Csouc5eM6bC1045znvZ7fNylR7kk9Xa7p-uEDhpyjFxWQAYVVUv-9DCD3KqJauuFtPtzjvh+-C-5uUkcgHheclnRfRzCZ4owCljmM6akPxt13ETmdTqStuFVxe632itLw5euebqeHZgY3Ly8yW"
"qa-R57kOQyK-2iegDnOuwOdmIHUd68xEZTclz0YWiqVUjzR22-AsS7ie2I8N5yXxH7uNVLsOET8TIAncBuTLDSayb+T4PVX6AqeoyN1eWWS76SqfAExehJc0fGfoqvzksZVrA8rTXWycxCRFc6SzCb"
"QrsYHXQNgmY2QBFJLe6jQynbTBE9yUTbQGNnAPR46sxBZEwyQtchBY+pllM-VWkYC4nKbGfjz5jztOqrlAENIqNDTopHYDXG+ZYvFAk7D6zSQeQ9VNGOJtUet7dP9Rjq5iM6h63PdYLotWSdlOABZk"
"QF6jhNOab94jM0m1hta8n-uI4TiX9xkvI5IdJK2V2BTAig9Pfx27QFwET06ZU3iQmPzxsWj3FMibRVliQa3mg8Zk0seoCivf9tQ03B16WiEMNWmmJQQViACMlSJx8IH4R7q668ZUs0UiS1qGDmIvfn"
"cvirN4iW--6SFocHArpdOeEheToyDgq6UwaI--D6DIWFNIZMnUN9fq7sbmzDOpPhyM5DwiudbcvlbzetQbRKLP3hkkTw0iHmShJMRnMlLSakdMkYnO8oL5mrh3GUhZWVXwOtYv1Llc6LbRIZC7GzIH"
"xH1tyZYh64ckTYgnBEzReJNiALD-jZcO1oEohBOgVwxn0eaB2h2Lb0wqeXPQ3QDkVdBUgVJ8i7mGcDH3ksOh5cNPGSj32HFbSIfYW9xtO34UqYOyWPhcLfO7UFNPH-8lwykrNE6mttxV0o8nVCQZNT"
"kDAJ4VSAxqOR-j4+oaRG5cn9Zn4gEQ+JDiRHm2amJZbjZoFI06t2DB+jXs7she5vBwPSI6lW26CfrBSwhKzFDT32VoInX6bwf--Yg9HWzy1kptT3As6DgYGcI2bH08k3kZmqYYpmNzzNCuuQSzwCZU"
"yJxsQP6NrVdp--kcfy9nrZNXDi4DO3XxR-khQY5Xa8GSnsP30ToNzlPjcbIQo6L1bgpAx6Fjmag9iBMRW9rvtOATiEPpdPdtW61W7DOtBT81q0Tfi0-opOLY4qFhzifeJFcW5YtSOyt-xf-RkF73zW"
"R1NTesa08EjAZ0BQFk0vbezn9NQAiYOWzWHhUGvqu5uMaexOlXS2AE0oBKtQKv14B+R6NYXixsqH0D3b44M6Z61ABZbURmxkcL734CQJW4OXYDT6M4FwDODZMP+Fx1tXSW204QAdc8-APSOUC6NNr0"
"QmHRNcz97zofputehNNhR4THYmMX3Slq3AznMTWKqm3tSzDlQL-vcQp3dDyqXpo0Szcx-hamZgqPOs5EMNU6bwrd+OEf8TyI1yuHIMgx2mTnoOd6j-SoSvToP-YvcUWTMTktgUNIBGcXOD47KDVS4A"
"N8YnBy1ybCNOWZ4bEJLg8gP5LDF6t6vtgNIG9FuOSuprC6viyJb6cMyi8V41fq4k7JiuO44vK4C1ZPFgyrWustL+VrJgUKG5xR52QptBEAhbP+xpxs7BdjYkt9K0CqGfhw5Dxa924Y2kXFVMvGpAQP"
"+xqWOsiYP09HFoaKJFgtcGrn5KIjYJVOjNjnyM2GxK0irh2CNElozvfp23IuViKBd7M-I28qgFtkOT--6h-nVDyAVvG86iWrcUY5G5GyXK8fIP3mT1LE6SLZxvjdYZSiCEuHCSkz46RbfO1i6VvVL4"
"82SLsLp6ATb2JxYVkG7S+qYnmyybpSFbKePj4JW-bRCmo0pe-xdnTKG43HLq9c74g4Cr87io9L4yB8f-qcQVJwz2vhUcizGIYIaXBTwmMQ8Ihw4rVNb2Oim9jAgA4LzeGOhRVSGhJYjcggMKOq-ycH"
"GhN3FuFu9n002tiN5OmHzEe8cvajbkSyEhWVAs5H0c2S1uQ8rI2iAEb2wOv9tC6JgF8OZOy+9jNVtM5HE2wEdZCOXn72vmQE9mVV6SpTVpG0WClZjTiqiDcEgNfWTlSDGdudiI9QCfDS4NuYsE01tx"
"kBpBuqn6FhOhnae29pSD0EOr0EtGBu6sMFziNnq-f1BdHq3kkflxTDgk4D0zmIH81F+B95SmtEW1MaTC+TS+lkp0ROteXUVavFnQlhAF8SlFQNYEJIcuqZ6jPUmC4aQ5qcWmBHu7dpGkV7jPn8ZW8f"
"TYYnHKEDwNrLdbO2ufWybk4SiKT2hKDvHxdkG8bXyqBvx9PB7BUYAoQgMkhJpYwPmcOtqUNsGFxzwcIvqAnNt3GWluYDp9g+disdPm4Ksz6Wp1CdbtXuYWyedMMGnLOpXE3vpH0eu0PDWxm28LAm1Z"
"VDHnQmhw+5Yq5uPVI8iG0fFNy0DljHFO5vkwHTsZFkhdfg3dITkJovsd3ko7N0vC+j-4vXk2wGW8V3Eho9JNB-Y7DIPUDLA8AMrf0Mdc8eLPtuKrKigI3a-cuJ7nJ9wz-DsNprRH+bXG-Q8GtzBiKW"
"pSJDbWvFbWn4cchgigria7qYFcAVZ-dx9eCT6O8xtX--qRpZ7EeDu1pH42VC1-Bf87LGMIxfF+kwum-E452Xyj6G1Znl2093+MhJhA71WOqr3kRJQaIS-z-Ls8JF9CziOnHRaP4-BXRQlqpl7KOsqn"
"vp5UyoeATZol0WSghOWx69DMrT2uYxAriDcvfx2SOoGrMeAJnFCJWYPOy0fRcnIxhOJYO6fiN6IEu8wSOVWN-3Gbf2eBFIKuyakfl5QRibhHmuj2hU+HdRY3GCINHkUvCSuNpOFdLBftLafoBEIkic"
"pB28VoG00Pkp4u5kDa-A-6W3E0MXDkGrEsR+XAH9xAL8MkkZMx6b0K1FSPcJFh9zDS1YISoBG54l-xm11hUFK3Y5NBJ7QScCKKB4i1fp4PAeTJtU4PClSC2JZaKsEbrX4rh70LkVAPMMjAk0IR7DCA"
"F56iXGQSKRxpIZnf+dsUcZuBnMJdhAtcIDiEADJY3kJAa7TDkMM1GKL1ik8qj+LAtXxjJUd2caR6u5wvYSkX0tSfL0p0gGKEYfdIa6RIP4-BlfjdKEcEigTr4ZQ5-JCm-AYiRzCdH8ZysdEVMjSAyY"
"0j9tBD0vvL45x2L-EcF-g6YQi8LgFo3c4MR92UZNX5MQexKdUD4Ic2W4RuJLMlKPyHcWH+40uFR7+4yC5yD6-RrlpwnMSORsiOzJVDV-UVh2YDAJBrEoAXxJ9KJ115bJioBcq1nEaLxKYRoz2GRKbC"
"fv+C3SeG0V0nSaPWnNZkGZAUDCssDKZyGGfq4ZFOTBNIN14wRXIg-O5swZLTa-oqwN1qSDVamQeFE81dIHlXL5BXrnLJXThqJXX8fXlWHb6zX+CXgvHvP56UChMWr5U97ndF0df5BTsspKq27OSFrR"
"n4gOEKN5q88dEAmva0IHcEhdQciD+45g2tDcoA46+o1keXAISL04aXawFLoAoTkCpawgOr-9XhYYQx4ToOC-3EAgC7UTj9bjdl-tf1uwtJCa30IyjbeWj3kp8B+15TIAj2qa2E1l0zxU5hc+LaD4ru"
"4iZ8lVQi2SdJcWJqkVSwwVhZQYChDFSbwlj-mZKHuxglmzN0CEedH9nDMcdRysAcQX841gMCniFPdfMi+iX8t+2wZkXYNMVw4uDLTWzVECkiu6sV6+Mz7+3yIe1wdd2VQbv7jBSGZVJC3vLVHLZkJv"
"jQuOECE5SfPcsiejfgsAp47iCuwLj9K-6TBBK2cHm4kxS83GOfl4mfHwGABxfv8wR5xNS5uVqionNIVGD0H+4jIInhn0l98ZBJexeVRj+TlytkXBFMXl00CLEHlwE7hgCBxC0m3jIZxWAqQhiQpm-L"
"0yLN4gcFkhjAywG8pgH9xE+Qwmvqxm0xtQNNXhROUjsUkTWMKElBDZzwfRiX27EY2W0SF2tGQ0RPs4N-WwSV-3FhSXaJwIVfv7jeibDBczUSQ0OnkG-o4z-XWbn8wXGtSkXyUW7VUbq1YwzmwcVmy3"
"NsMAyaSRql6H4CiavAX1YkKUZWDm8QCK4W32HemxKFDO-I1c8ZqnyGtYij2uwUlmkQYaGpVyA032lwH+VsWst5k4MEORIWAIOHazoGNj2FTWbVEUMHqL-0UdJDzhakqtDBMWOj3RSBJYeiJ5M+Arim"
"K7LEMIrM9nBZkTCjTi6qQe3l5U+fLVsNdrDm5LDf6TWqFB+Nyylli0m6ertvIaEQrHzcgxiQf1UBdiFWFv2MaMo5iocGj6hFgSaI9lbP66BhhHXWA+a2NVgPG83JTy5pzNOzpAH2Yq-nuCpgF8KgNh"
"kK0h4mgH0KD6ig-BYvjfI4yMtUobqjQHvNlPBgaXk+PoyY4MGGy356UJLlBj2GxR0hXZrW7jWdAwETgi02ZNKj9LzSYKvMY4fmMBZ5HXCRWlmrrQjbpLt8kSG61shMuYUvzD7KdP5ce7q0vjF47JDW"
"P0Q45DXxakrgaYLSFDhIzipMvukt-uPF0x8CpJkN4InBn-uLalVrgLIggy2pzZ-ja8QRRvShCc8NkRyRnpWHOM5EjrHAKLLH9xHToWqLA+lGkIAcxL4wcmH9xxKJGSt+EwE2phvycZd6AgCto3NO4r"
"n-JQV6QbcJ+VqkQreCkDEjwm2CsCFpGee+mTQV2kqsBrDf7CJcvqJGCyODUqmrAtcUC0P81tIb74NwdGepDo5U2JxfPxHayNX-tOTtoecqsVeocZiV2CbKHbWZjkOKxxH6CZKCA1UVFeJ4pc4a4Cc4"
"wOBImHqyUATijpP83lxVqIQoioWm7XERAshDybzGGJ66fKBxHSuUMGOId+uaQQOB3+ly9qjXhcEPsYxYUytxca2IJJwAn0egYHNUAvQkNhvqtMAlY2FoMArB-7iDYjMt9SobIiBNWkzU1I6NRVfGJ3"
"zeyDvU+Bhl4PJiHq2yKRkFX8MPB4k0t+LMEOiO00daEWRgmzUMHfB0UhxQjDD89yleHYZ4K+WrVPMZGKtsUFo2VwR7-uIyErJ3PltgZdtHvjrl4KT0VkVmNt-ofJMJ-uIePnK4tSMiRklKbkTQ5Uae"
"6EbK8wCK3UqiECN5LHf7KIGP9vwcWEloMtsqs6PRsaG7ycwnoJ9PklpaeBoQLQg49n8iytO6VG5OEv4oHEasgFRETwcYg8WS9JFyepQspla+jME+orKuYIeqrURRbexCfKmPeMzrwsuEpgX66jkVAo"
"8uQ8EwoMy2btM9oB0rll2QIcWqtEVV9vIJajYpMUyOjSVKJb-cUuqTDeUKwi2ESBUY3ZYBiE7LUo-4bfhzFXn9zlClCyhY5A7Qh242UDyH3v8jfPDakB+69DoQ4iTqMZBSJPhslwu+CkSLZHNS45Yu"
"ktXrpH-cQpQZXYB0EseEnKywsAzWdDcWgmolHncA3hNncSyJ-m+AwmQrRaJFrRTraTD9rMHhEzGMA3ygTZSrbEnKzpIlxG4wfPVGU+C4HFR1aZKvLoqGwluDZmBW1CMaINliz8tFjSyJERAYsRlfAq"
"SZAd8PRYZG2xe2q5SEhUpx8L6GOpdXC0HJ6ueODA3w0cfC9MggAd4GEwBG06Kzz7KcDceZ-lMVmkMssMTJnhwh4-XyXCa8OpRg9JzaCLccLwRP837+SXxBC7iIBMNc-qpNUOOcFkwwzGsREEI-fIS1"
"HRPAkPkd0Q2uc2NQW4fUpBwx1vQR6iqBITdHN3VK9ZJsTjsxhBBCaFIQIMxpDDr0JppS5zMWHzpyYAzFm+eRELjyp2xKCGqYnRY76P8ZCSors6p7yrM1hy9WXJBL9tklTPoyguMAkX9vTK2QLTBGLj"
"biLFFFjjaUxyvkFh8tmNVSn8Fg-aw6lyPwNk0OESgQrVsCpm4-o4mxuRN8Bvf7yUmw8DlN4plOKKeTMoh2gcVoQXGC2hzQYImmJRK7gpDljKehquLR17gdSPJ5hbuN8Hss3FQlglxupf28KVvg4PmE"
"jdgPSoEjqTqA12C0e0oxTDoMOU4VA4+UD2e0OibrjktMmFWKqwoQ-zFYqgpuqtSVhCERG025yLb8VjoYC733xJAcNOppHqfIkDjgou2JHD2RDiXBX0Eocheuh0HYUCLswGNhkgYx+eEaesQdXvkB2G"
"XGV-1rZ7bMhTBDKgUxOmGvniibpUdGQJTyWDfN0c8luqtwuyzvaT61qReCqMUomtqhvBIFdzmqxpaiBTAlNkUa-N-2sMMcXGKmNYblrf8pHaKgZXKiGAUa0CVNgtLajdfLPQV323ls6iiAN3qPWZUW"
"TzW4d4sVkGQGz1NM7hBCxHcmNMFMgNSMf7i4XgSIjhhIkGIUlZbtalspL1wDbAR89JRYt3IJIBcj6LsBKE-M0IA4Snt+lxUOrV2UoVEhOUw042uz0Kl3R80FuOosPPlt3uUSI+20Va1YvNSz8nyKnB"
"SUlqo4S8F96bYjDSi2TKjpjLxRYeTkfYDOPGnjrgBkLBmy1lp-WTaX0ClrfJWh-UGxwPmWMvqcdkaGLYBMOF4WlHGCBVuKizSTtWhb8JuS2oLusyP4y9xA6yVWD3fFfisHcf5+igFTY3CagAqhvSr2"
"flawATBHTJnIS3M9lGosR4StYCNRGtiAUXgdyuJRKKQ5UYIKUPXYMR2Fq8Lgv3H7uZshZoprFM+vGXlchCOJIs2yQ+boL-C7o9l5NKCzEWcRnib-cXgbIiSKg+OStm08xBNSOaCNaoiDUmhnXx4BIg"
"eCrLkLeTVFBjhEVaG2g24pQMHgI8dAyzHZBF3fNXyAmQTpvJAwVSMWpfwN6gQxvIsJO0CMEji7wQHRMOspY18P9UiJNI3i-LDLE7-yQwmCx-GTsILBUZdkQih+6GHinURxPj0VM1SGFZpKhl8EYioL"
"jmFXVinLV9n3HMBjDhsSoxTXIvNDdUjq40oTrj9t9HBIQl4isFqvXfCUqhwVXbXFuDBkTAhI3QRjBc4I5gYuuEm0v664oowg5eE1sykstLSJLhcSoJBeFQqbgEPAPjo4HRMbysV-uLKwYRIEclXvxt"
"6XRvaZpKFMAsAJPFn+kkhmkTmRRbKT+RVoCgM0P2RQygpoh4CYSR7iGrbE4-Rzxokk+-uNN+FklTt6CzKEMDQ0DeDDe0kF-uJlSQIABFBOFmM8FFHCZ4ZrtKo9CGDFYN6v-YWpu8x3GoKbdQLyLN6i"
"3ELw5k4Ci8n9qc+Tx+dXKWxk-ed+EHIuhhZEVxNgjbJZhlX+bUkVLTS8FkSE3jsDLYojND8zl-0QZN-FzEgA--7Fz55l6wC92A-Tet5JoviKJ5OSvy5X-cnMQL6VJEVPP--5thv-+BjY7U5aej1BqH"
"mDqyZWQnBM8-+7H2Prb1ALT-g0+PK8fT0sBOyJHf0095ZloKaJA+1ARE-sNnwv-+PC33hgYBbBd55jnaXm+ohF5rfCdFTcIXZw-wO8xny-Ik-AWafQQAGE6DT0CpR4fD3O5Q4Se3dQceXV9Fi1K-7m"
"jRwwl4lyFcA9-TofawBZufFMgR-ekJGz9O8OHii1dw+6lJ3K--8nOaK6+pxiWUw+nwDHQxREjBxzST-c-989tZlQ-+-TH2f5xBwETeNFEEysmumFo6-4WhyCxDne2p0wG3sZbzQQkbxeC5izzHz5Dc"
"Lf8zU+eP+KPrtQuQePvDsEVri6xX1pT-uQ2kHcvBJJnzP--Hgur-g1LrB20tTxx6keGBmpTHuEO1u9V8P9nB2kYX7c7ZifFzPYnPE9eJ+zJbavaaZE7wn0aJ9bl62j-+XSFL6n4+lpOA4DPx-J4DKB"
"iXHDtlHep7WLa0+65b3ZgbYYGPiMLDlO6V4KFM+HExYrJn3OjNT1N0QPUkVpV7K7bQIxSPYZgB7OFqedOgEIBJTeHG+Lro-N+rPopTjle7P2wwd+L--28dISH1NQ55jA3U0y+poip56zAJ-3P-kFv-"
"3vci-DRB2AjP305VN8IefUDR87QkRYg7SGx4hVG21PowK5uypNIGpcEp89qT+0djcKtBN-wmQEN2DThOSoVYaICCpC2Bpop81RPSzJQFaWkFzvK-KdOn-9xIxkrRjwpMhpoZDBCYDwZkxGtwsegvOW"
"dOTB+9r8PYIrDV0F+Xxs06qGHcnLYYOObfmYUNAY0H2fxEbP3gBKecwpaoVBc-7jCuviwDYmZ2XBEXPwtAjlC0kFA94oZrczc5XKkXsyZG6OUB8LZUsbQTBINpEWv4sAsMhbRSdAjIP4RXmXfVdpmN"
"ofkkcxBATgBtXh9l1NgBzyPR0xUYMdOFJ-MYNTplsscBSi2GgsEkTE2ylBQZAT9f+VKX9fg5jhwHSQeAdUIF4VqBczCgebO7J0kJuLmNqAiwAm0Bfg3mrbdZUQOg-mczflNgK0CfEfCUVCRd+FUAsO"
"CD8VmxaLjLoFuSFoID52T7wOTlUUG2f7aETvqp2YBbJGEdaTompAC9L0wMiAqvrqct7OqgygDYuj0UVmK-bwpnnI5sJJYo+KDBG7sO3hYhGAAilP0ktPm45Z8dRvEWxpnI-Kp4aB2MGtICL-O1UVhU"
"obtzBQrWCIbcOBm80nw+ZhBXTQaDI7z9xDwVyUAubfHwkmIo7ibLDo8ThhBDKsS7Kzs81oRcSgkmZJCATmKCpnJYAKw6VAc7h5IZIOE-0V+kmubPGD5CEy9AFNPcIDB0UbKAHl-yAr21H-uM+kp6WP"
"XHERoV5ksHwwOMj72ifFX2fs4JpA0jasSz0ufT8QqSM2G0FU7a7kS8LOVUZYQQFNwCPYlkJrR0dCJVhPGzZ8PcbPfhZQB4re2iOcJaxqgYQZTEvH4APfORSN15uToVSc8B91MSTHc9LcHOLehmNHCs"
"HURfmcxjqnfxEEg1WGeEEofjI6PClFEwZTff6nizAYBh-UJleEyzrD6FHoTSo4CuDQCmAMRoUw7-W2YCnweVdxM0zBdLk+CVKh0kpiybPfxsHBWiyDKd+7jpIVHO2G4i6qsCec8ATjTYHfYOgkN8To"
"hlC0QqweQYsU5FAXp8hTD+Mt2tR6o57Zs4D9rC6ePCUsCNxjB3zy4FhKLjWw2JTS5fXUKBT3CI5Ji8LxplMYYsjHeXRjj4a02Evi5cPwKbZ+SIoa7oE+IJnIozHxk9DKEB2+OZ3RYoqaoBe5uA-JHV"
"mKXhp+blTYe5Lff09cKi3LySKeEwmECGMEhikIdEaO3lSK1IUNi09qBd87Q8CC4+X5+04+Cvu+nuihdF5Wxpd4ieDYehTRwgTcAQ8DIrK1twEJNf9rScsar7RMAvGTDCALZWyQwHVLQ7QKzQZYFSeN"
"RaO6y1HAjMDr99aBVip7W3YSYsavNMQd7S6gCgBjrl9xOykZi+WQeImGIOEjkRMZ7qp2OK-3GB5MIUJCQj1EgZPJq-nlpRJ112XN8sh10xOywrgyrsMnhpUbNgt+30Yl7gQm6GPH+q04-yEFQYgye1"
"6JCrYgwHEqKFAo0Zy9w5wLCCi5rLaInF0ieeBiBA1icwjgiAyd9DlciEEGtcuPdxJ2TME1rkhOfOjNEzRbFxwsWc5bfj529EePtw3R8LAR8yyNbx2EuBlpYU-LCkzweUz49aC9Kuagd+Yko8KgNZdy"
"UjU8xm67E5LVcJJYtBmh6d4CLt4St5aOqYt+tiEweoSI3BYlQYLl2et24jtOswXMio9TivWcdn1JwVkj0GP5D9BFRo+hCSmNoLT4jWLFGoqzfg6kSlzp-bSlQWRVGM0c8QHtHnAQPfN1tbxMjXdA2a"
"8IRg34+wO6jhtyHyabDXNJ+0HRhJXF2oUe3uiAaMnC8I3mvy4riQ+ThRXxGkKrrDVM2Dm8GimaPjhkxUUh0zpPJXRlxDOsleR4zPAexHrWMNNQH6sWi4lLV2FGaB20WlkfIzUSeseQ4AqDNgS5IHuh"
"XEopSnPT4-8LMJEXUdCEprR31mIllNCEUm4-IUYiQFpiGL-pi2lFp-FX51195javCcBEztDE7LJRFiiJNNyCURZmbCdDI8JO3lAxmp4SilxbOAFQuQRTJkPD9bPEAyilwJKIAlrA-l+g0KW5nLZDbE"
"utiSm2u0YpMK7LiZG0yZaHCEPBXgOPDLhajl5HOXCIrFAuRWQXiXB-I0+BvP9JK6QN4gyLSAAVhzrGj0rDQQ057ANBZpMt19hbM2u23pzKTVoHSIzmAXDzlLQxQz4Hdl-+4kIZCJbqZY2Z4lyqdH6R"
"x+fPrA1s05Jd6Gpknhob4IEo0MBP1fOCRxPY5njo1d-8ecZcIRwOUZeIdwOqP84LsHMzAVmDTQfwIT-wqrHHNrCdls9Dyp6x-wtTrBbzX8uwJMIREC4vII4huj-k9BO9DwLJcM9e-c739fufFr9VrR"
"u1msR3GFxzPPtvDu1YK4iTSqypukOT1AqE233KWj6SedY7yDispIZX63lcJtun+lustbj7OKEXKrkvj+UiTOFm9JdHrFFw9c4KaQDAz07neZkYGkW5Ar22CO-GncvgdsJng-gNkPtdjaCLL-+X6hmj"
"zlDPfK5CKjOFpxHkIL6-HRIDLPL6FUuVo2HxA5X+75BHeofAiseX6u66SAoLilfyYnbgWjhtcl+Tm7r3xoFwDNRyvpblFji5sBoQ3TQ9h-8iktKNRN2Y7sonE3UNNJWwU4TssFJU-wJ--s6COBZ2A5"
"K50O3ltL-j5lnj8lEwap3DSExRcXww40GX-9P0mh8XbgCCXr5vN52ujfoyrxPDYtZ02vRoGWVoOLQmyifCqc1eUPLTc3SJP-xOU2bniZbRJNp3AzknQ4Ls0P6-aM-d0OEtmWP-6PMydooidAZ4fj-0"
"N0jiXqmzUCKhVX4dUzyIPKxMMhaMNcOIeDAXNSNksID+m0Rqbk5IjxHiY6TI66x+hw9U2-+f+-9HGctoPs9oA9h4oC8VFw7-2LVP6Qd-C+Yj-4-h+z+jfVrLceEnsRJQsRfkFJlnklQEfX4PdcY6R+"
"uakdL-A3rzQDsUBr-6-OTsd-2tJsL2otY8nkJURCRz4ZTBDAS6iMpD-ocr-27S0AbuOqJ2Fh+27n4ejqdPFZFGNHWUo0I6+8Oqg1XHzbf2LOWhC-tcTpcKGp-+BN7avqa1ah-2Z7kJmxh-HuVDGVLU"
"vZVkx2AHy+mtv-+f563w+d2B9RgPbIBswj2ezmZLTP-zrrCUlVgxDmfgBFCFXY-PnZr+JcMT-LxA2SObGnmkOZ2dSesFxyb8lUa3pWcy51T--wb7-y28x0yA3U3lPY7TWnNc1E-c8AmM8L8Oo8l4b7"
"XSK6bZGXww61m7OVFHBH7X0lF42H-+3VG-2aLqvbB-xLSPCkFcXbOXKyMIZuQ0ROaBTNAKCZX+WnM-YA1YDdFwWbKZd5WaPjqkAhqW7gzgQaLMhtLC4yBGhmcGvMyb0sD5Ecz9waJHX00HlNHMxWEw"
"pCFxYDS2QgWkuaAKCDk4U+Kefj5QdBOcuMDP5yq8HE-7jLQcjLLkd6qRAbqJ-RwoXdAB6DcaOCKMAtVcn6IuSHF6SHB4nGLAmwxEh1JlZGsSCp9nGGQNNX0P7qfyhZZ62VxWG4jLmFKFw2xvgegNH9"
"jCjwRo+KvbSjB6qepUeHdfJ32J1qvQ0axKwGIKgtyDevi8CvadWh0XmcaLJLba+3XS-bfWBFaLi5JBYqZxvCS8FKA7h+kEtTJfkbBJcRgF0zgih4WukioDJzU8HZLWRV1DMY0fGrMOwREexlPqj9Cp"
"k+-E6WSpkqPGoLX1JDHYVIcWbE-CiECHGzF-wMpJUuunfvLIIUG-ugnuYeMIEOGgUkRVOA-LThlgzcSKjpFEWTlLFB2lHwUz0VaG6rs0NgVN19tTQO0wYTdId9F4YcDsRTL7csBvQyea7hVeGWR8ao"
"JXrZRxwKYeQzQGDCEJcgz+fsZSzl0uiVpU2mXGAxYp6gcDNm2EYskzmbtmMK81XqejUyTYB-BVIav5jgiqIDTHQC2uDIVwF9wsBQm0YJE6tGJ4P0t1Oond8txQSTlOWO2nHkDX36tFO0g+NyIeSh-8"
"rl4LwepBIoRD21mizIM3D2gaS5kR6yjxexN5qoOsscXhqtMkSogw84AaNdNdDlFhU42qVB0NYvPSoZ-uNkRCqRUulAgVgkj-uMyO8WOAw8IjYhbwBxpYn9TBk6q2lOK9-Y6ULTgMP0CP4ywVkMPas0"
"G6dtNAWyR5yAlniDu4b8bTh2+++TEAtdbkLobGuyJI0vKkqTlXXz+S5w2hZccDLrbsJZMEQqRCq9yENEIeb2cDIbEvSZQ8NGFUAxGYR3VRR3N4wemK6AAU8e36LUuv3+BbEo2cCFVYD26Aba5VNtM1"
"R3PbCORIgogqQ8Vje8hweW1BrX4ZDx4OpK+iM7dvZooYrIJvXmQWqozUsmLtlP5bcHZqbPurlHYQyI5kKJO9pwbQLaRUOAPPdv385GxsSHGc8JZc+skntRgru3xeSZNoTH2mRMISrz-6TgL7Q-NuYl"
"N0yIDnpX-N9OO3nNqs8jpokXX6h+yLwdPzY3-40deTvh5Kx6OPiKqa5cbu8LxAPEgwxqcP2vQ6Tg1K+UMv3v5cqqzwrH+is1d-C2Y2B8aLvQWek7hcMwLnGoMDkVWV0IfBRUN9-eag5894NiBd-N0Y"
"LmOgiuWO8PsgOH1PET3x52-+MpmnDbtoI2EnHfu8Pv7Vt2An5mc19YJ+Qwv-YhorRwdLNvRedysFkKER8zf0IjkqePIMHT2m4eTcxMTh+baF4nvhuKfOO9EcRPDvm0OZ8RTVEZ-H83l2PcTNMSX-mZ"
"B1oPrepsnSh1-zIMLl7Rk-fM-FqGQSElgrnQsAJ9LwDNxWBfUG9VxTK0yvgzrHXDLTiZbQxOMtMt38hgYnoIchj6JjcTvIW-rV3-0cE6TbdUcucy1hBBCF4dqrCAyTWa-vCALQ+Q9YBlTn-xuSufjV"
"uNML4PKbub7OPxaAP5mm2MhzwmGGTufR8nFV8m2TQ81OJmDSqlFx7-rSy-czLJ+PYbvBSH7PoAJ872Ar3+DvqiwDw2pVvPdd732WxoWbstMuKzY26KbacdOv1sr53EyqPIKKXedjgT36Gf5mpnCofn"
"oioA--XR4q1nNHUcncouv8E4gAcH27CCyGU+tDv+yxkNvu59Ts4VJH4ooA-O2h7VfP4OAEpdhGTiKGLST-D3d-VNTMsIiz9-FOSoLZFZH-C7trJkFnbR2R1+0yLzqUzuuxNzpozjtKovDe2X5JU4RY"
"6wjJXl9b-82anEOT20Jt7Enqp3F1PnfvwlbEjDDiYHwVv0kSCPnQRm986nWyB9jb8vA-xNDoxzG1EmYvPBgz875sP+pMDPBMA0mansHjCFRfKnvF+nJ6IRROWKQvlroRpOnAR3MYz4kZmeJcA8Wod5"
"bnuVlEQrO5fMXhL0cZrbxbgH8gDBzNrZ71SegYdVIUSb86JXCddVU4A-NAKCpwOzo+HTexixh5oewj4hryjfzAX6uyFfFY4BGwfDhwWpX--0nVGvztxWcZ2PCjl0HYFvbSriOMYPkUKBSzB6YgvG5+"
"yrOiy-ESOQ-J-Mq4gRGJorMrYx7yFDvMRKQMbhB++1LPMDuArziJwTw1mSjefzP-qYLUIc+myFTf8ug0PGwpHfljyRYD3iYpaaewyawIFjdBwvNv38YZ1ZvG4dzC+pJIdakhQfFfOv6pfhyP-wZJyi"
"WRlDkHzOw232vIMFwA61UaVQKXyAvxGQ-chcDP1G8cfdz72fho39D8TPxXDVfqsV9TO93oiZHBuvkaaIznEjoAqZCVNSHeO7sTeQaPxaff1PGSE2SparBhaNnTz-wZftUPhkeRHyJQLZi4TICvoYSH"
"-9NVQuELepKFPSxeIEOP724vOU9Xwen3iqo6jwQmGammceH0GAdkYlAVw+lrj8LhcuOYBxd5Fw98FKYdPPG2w9NOCwqvhSnJiwdilNFGERlhmgBykbyJTCE2ag-wcpjz7STopb4iq1qO5WgyknEidK"
"JidSTCRo4LJGUaKiFxEVvK1tJOAGSgs5GYjD7qH+6mxROSWAeXheoDbziubpALXiNIhESXjmVTD+40EDm4c3obaCDgUVxhshQCaoM3UQiOVTk7ofwBkLaS+t45gVVxRK-TYe0ituJsDgxrDBUMprkD"
"gorIxU9a5EQvYm7Ky-sJKpi+UVKGpWuHhQRvoYpt1pQdTIVQ-gHqepHhzKS1Sp1C2tuWdSCQhbaO2hcTQy1sLBbiYRreYZH9ND8LhswcskCm9NAx1ABZFGmN02KiPM8HUOZql8Mn5Le+Bgfm5KAsAG"
"t2845ymnwF6eldlBvfac6MYEuS19IJmBtdKw3m+Di--A7f9pg9-aAcjnbfJYva16fJn3ZIxGSdtBR0DnFc2VwMlwEX8qtbwy7x4TgR3d8n48BhqeoHCPTakOrIs8quaNcELE0euRRuCkMnbmFCYTmb"
"Lh0A5-JG9MUhMLoxuU2Uh+fn5+meRcZDzOQ7qT-kbTe5G5HcBCXNN1dlCUkz9Cfnhetr7MzXB40Ekw0N7l-mRPLWmzQA6KJJaHpH4r+Xi-pSvgo++1uJcEdbSzXgtx9XDNewNTrOS9KDqWrNEiIfa4"
"wZtK-+VzVD1dl23jqzlz5QFSC6a6YnHVBrd3sTRLqBjlxpLCw+vlpXGAav59fT03EX7ZZkfRc2-ueTNpiPiptAQU9NvWNsP0eF-4GEFfG8HQX3VyaLKLpWEAGdastZoTQVCyEymgDbMXIYHJMfw+Ln"
"borwqX4WAc9vBl2WJom1l1GJ-QJi+EFdzQceNT9WfzWuQCyxDUa7ymZ3q5l0mKqAcIF0HhbLcjd6a4yh8CFS-NGs-5rfs--ZguH2WUw+HIP-EXv4XhNXNC53ae1yU74Gl2UC+wm5xBblB43jeZ40rT"
"jwMEw2kZYtrMgTieIg4fycE3dTPxxDB4UWf2vzcdzYddaNf53VSmS90fYlh3y8vQ5z8HLqlwnQH-9vKanjF-Spiusy7KY7mXW94XF5MJ1Go8OGzooPSvg2+4zG62HG--9j0iJ6kg3yCV1Hs--17pP4"
"YKaCN2nC1bwLypH-w8RRcr2JyT9nDksQtUCl+L7EdclFZphYwDw7EmUvph1JK+Nd-tTbHoUvjyGJ4+dou4eqRTrRR2qxUG1VfE4zxsg1HXe2xFgDI+mebr0H8bMI5vkK4bOZqkxmP6jp8b4uX2H+d9"
"j2OBcXmZ-uoNvWdRe9xjLHE8+O-YK7EKXmnpX1zKun8WlzEnFZbVhqDDEUmp9f0aNZjdElF8sA51EhU7+PvsmgjkVEvO95UZNHnIHo-qYC7dByD3-M6QF5DzcTKonfw+Ifp92rHzQOFqo0tg56Ig3m"
"PmK9gsBn3WbxrnLBLrKaVdocAhneAy2yK4nYpI-J7xN9rrM78TEp8942LfQfWEBVWwxxO9tSfS8r-g7vguH5eepKmVmpSR0oMyC27x6JiHkte8zeolo9LHQcs--DrRMM-1tLj6Pb6k2HM-4HJ2rSyj"
"ahYvFTXiYyF3MnFOQthRM59F5SU5D-czJnkYtBLdN4QhyXWuG632+G4T7H2snA9grlfvPiYKC0UXadbbbVTpfXSP0K03DLGq4kr4HRpeDry1l3OR0ldxIOnrbmn4HlxZw7jBuLtbvL-2uFEt4f6fAz"
"UAa451oSEbazH06Q7ENO0hvP4uhnP-52DRgIf6NpMnun8nrnwCHQ+rOiWzydzEv4+qZ1AXM1oaMMPZBusdmnD32zvrYdIlx9HQV6Qk3sRxXp-RFHHPs2vO99Ehw5vEY5K7L9+z-+rC6iBx7iAe7lYk"
"kYWlS0Jdm5XPcGMfoNDzVaXGipeKp-Rwtadcu2-yNPG5uZGjJMTlzlEzhHgxCc-kyEPnHYzk3gyleSst4aEhMKRgeN3sDFMY7F9FGoZwbPvNob-DzlRiErf+SYu5LgupwUjdxdyi8MAy4CRikjAI2S"
"fX25Kpo7rJTKuY7pWV8-lbGxlszalRe2vCw+hHrupzXamYbM8RJHcggvTH-7HDcP9HYBlQc3juXhBECAJt+qMf4tpN-b+RK7geFhKCy7+ulGhmDg7sW0symk1vPyR85Bzzkxrc6HwYA+6H1+BroPRU"
"McrymXl+HU6L2MbLOfFZdUVqdZeV3+3V7k--3r7XUdG6qJ-BnxWj0L9Fh6PGxp4EIlkEspsCZEyNp6Cz37WbUQYdPycz8yQiT9t25e9U6qSNzdPl1H8KJaya9iYXTg52khZAXqntmp3OyChRvUf-0e"
"Q8BaqNqb4zmvK-T8-WvT838UZqabjvu77X3MzfodgQ8PcZPIFgk+4CQ9-lYjEvrDFq8d2CopyblJHm6iF9wA1FhS8v9qBZ-J3Pg5NAgb37xwFxI9RxSb5eOVjKjBYoGQdCZ8JZCXn6dI5La-f+erD0"
"8O2ydQVDR-l6MhesId0tbxtCi3Ku33Qes7n+dI0XKxdsPq7WKn+m--NthBTb2dwP6zXyWmQeI6UMpB4nHS8NH8Sa-9bC8thcW6+Eqc6uotr0+dd1ITLrDyBTERFlYxQE6NZvkWp8CttQ8Lnbvj59bH"
"8qWhqltohm4mfYzRZ4z+hQxtA1e1swAhQ6l9AvKhF3IdTHPgKGW-geMdqoGFj-O8Ab-Q9rNrjrPxGzb5xd2LqM53Y+ZKd4obkMWAsuttboqOhRrrambK1F6reUQ69CWbsodrwCekmJ38b--2KVLi1U"
"m35qkAOgNBghtPKTx-6UgB81oMrCVQYpKxp1yekP7FRCl+v4NNhgXKZzKShwPBHoNZL6ZlEYsN9-wuGYHr-vF4Pf7ljGpFJYrW-A6BjqJXCeVQTs56mRW8HCCzPpPnUCjFic9G0kbD2P-d6T3Xc28d"
"DPa+b8F6fb08OMT184PUQsMptuLwIaiGDYFWz+lap4BXwup5sTV6vVjoziwLAjoPTsM0BW-T+bJydDbwBPhobB6quSmQT2Hf0Y+oHqGXFJsU9zdzyq-4zJF-vcCd3n9PS5ir27PAamijO30LnJ-FS+"
"TYcLGLBc-rG4ALh7abhNBKwcN3lE+6eN3rvNQXA13iM5ca8bDKU-V4L0q-GIbL8rxFN9jMuc1lvPfRrrUVKNP-6GKoUkVYszYiI-IoL5tofD2x9a+uslPS6ARE65XQAWdS0AL7v0e0y9VA+cc8kt-P"
"l-yaWLao2UbsEMBl3jZRWpYWX4bk8qTW+GxtpKw6nIJa72t+0-8HUf8hucDIKrHg0UJz+DzcIrJHKIco+vlmUk1CF8+kSmYhz8aftwgXr8D2qfC7nGj0d+MeOeSyKmlTO7dIdlYBfhLHWIB81BT90A"
"eQbXGlKGECBeKS4SJnNTkSMNvGH5fFwuAj63Rdtl+AjI-IOuFzeTY+AkMGmj6JBG5lW3INYcTM--9jrp9jluQhA3m8nPw9ZeY9Qvun1zkXCdrh8x52D5LIdF1KCCO5+3XYjw30s83VtFv-9zovAgLV"
"qljWjD62MFZmn-b94kXmuYqJClm0cjyybHQTEygkvtd3AB7KOqMaf4vPlBsEvcEMfU3I+k2SSovrOGJVeD3--8axl-BRMIOHyCtPVEun+9-3vPSnh+TpKb1LuF2XKoGSYHhrCVgOyFXmfkFG2FYsvt"
"qLkmNToZNUv4uvycah9OKNkuZpuQC4gN-IVUCPRa2I0ukp0zLXXEWOfTMZqrjifH4SjP5fDA-gCOyHVSurs+w46G9LkqnhIDGkWun--7HAVKrAGZmZ4ztKfEnpeCO4auyhR1atMpRn7KJNucoEccX4"
"XtTCevDpI2UU4UDDn1VSlyqL7Oqg+Q7f46OyuTKKFv0NJlzEu7K+NBMpywUx7Qb9H1saB09vGJs3JuP0cFo6ZDTCQ1nXsRI6wjkZuTpYItaeNFff-ejIl+rhuawOLQg--+x31Hl4by9lvF4Ll--8qc"
"x+SLmkVrdlXqpfx-4X-u9kL6nnW0h4uH32SATzTRCFeOAQXrmrYE+5TSHnZL0ExaSPc0Pwcul5+Xs3or1IXBB9vr6vW678fouqCgIjTnPBzxUGcuoBasiKLiKDWbXRt9hGNoUt9guuKTNXMDpfx-KX"
"Pj76tvg+-bkeBvtlR+QYgqOJz3xwbi70nCSey8pMA3+JP5CjMwbPLiqAPDf5P7v5M1Z29ITQ6g1LqJ+aQSZmfb5KKI2TnitvXlGx6n+jcYuKBpM54fphnJB0r8tG-Vw0jLM6l03m72BlQ8EQMY5Gt-"
"R7tgRN4m0KO5Hz3gIjDmv0sskT+JwnyyGnixVme6CKQp4lroZVX63oxVf7R0jsZawBoZYv19B-b9HMZHkYZtX3ZMhXzobHM7XCT5D5ijqiun5SUCTZ2s7fZO-Ew6hoV4MHlX6XhYVPjmb23IeK3V84"
"O4USvMb-0kXpZikPDNqdA9lLcJ3vJuZGGsU2G0ACqmXSxV97Rc05+vuJXimNqN49Sy9FA6j9D9L1LQ-6odt8ijogfEK7ZX5PRy8FMwNdrfTgN9AtuP5GbIM4lGSObgiry5wLW5UB7c3tJOSA-M7Jdk"
"2iIbWfKtmjqtGlf+hzQsFlk8r1Uj+TVQb+R7FQyOw85OxWChIKqqND5VWxWB1xO1Qq88a6-CUobNgvjtT+Dd5Rrk4E47G00RIs9vbWAyQ8Lmi+T6z0ZiBwfMVBG8R9Gd-9r--15rT6eEIYvRhsxK4L"
"GqtKUQCsjxXqW9WiKfPK4cbWVemW+NlZmum43C8nI0HgWJxxsbPBi8I6JZpHwLxLQWKw6LA1UfArzZXiEjL3otPBpYE4XuPHyl+3izZZJxQT5GbdTjapBczzMt47W4YatvXLTxBRX+jtWUVrkt0G9j"
"E4vaydOLrbc7XLyvC6XmSo+5egVuidN4UsogtDAY+xphGTANTwLiTUbSbj6ecAhTVAabqjgYxEtQQz8eei6Unge0byO1TBbmsJja6Qz-FjGbJaabqaYRuZjC0alfuZtJk8DL8yZudLIVNkMeOWV-Fe"
"sobDnywqr9RljENAoJ6w2Dvfuf-AnJSVxchtqXZ7+Az6DhbTPyhrEuLTKyTEsOlioAysEEX-h50-CLQFDr7-ycKpVxGlPeBPcxpguCDUKzGmovNOSyLYHhz0ZOilWMu-Tx4qafrQrBBhPirlX6Mey5"
"iy-C+Tl7qrwfbTfL1XFeJkkrXm+lOYwKthXq8858jlKldg6WXt6my1MIp3AIl5EQSG0ZvajhmGxVfk60-Bf3oz4mNgYcpZYYEowpYdFN-l2AFQDgMAcnnALsQsMaKfkWUacY+9CV0jcvBMHAVpIwyp"
"RVyw7-PBT+pTt4VHx9RF4z4njwTjHxKhbY7moa8kidUV55fMwkbMeTBJrf1SwPbk8niH+iF7H1v-8-e6TD2MJ95V7Vei2Mrh81SkXBNhbH4xaqrsEKWiwVHsrPnacDQVMftdj4+Cude1YWtLr4XNH2"
"Lal5Gx+NENRb3Dsa4fMnFff2hmkFl2IVY7RIwGB7SklNbkSm65Kc+Zp4m2BT-Gp8vMbrhd1uJXE-a0XERluXsf-+xigHm7i1AzsExmUcdk9SR6YG+--69D1aexB5X5YrSF6mHy6Wdt7HkYv319zbvg"
"YC2ABaS66r52Sse8AC89UcswdX6uNIOv24xHR42Rm46QutZcZQK7ASJVPOmGMiawL2+fqsTccbaHUX0-+5HzucR4uDtfm8FDmIFweksjIQjFZ4WOLZ-RXcGyl7eeb0kKnhv-WjHnH5eS3Gdw9f3mbt"
"YXaLg5ZAAKaW4BgqXGDhZZYDYJ-xYGrsA3GzvH25Hx9atxA+8qVPBY0jUILHE-r30XwisDKaJc5yTy92q8tC7XY2ck5ED6oLBYKvgtfNwWsuPmSbfst-A37TVyUBi9x0v-idWpT7Aw7gY+bPHLfAel"
"ZQsugzZvxlLrXHOPgPlaXBoZiG0tBxzzeXOtcBp+5gtCfkimK-XsGyejd1DboPo90zIDRsS66ormVsfAhiH71pWQ+Q-pdZkeBYNMQg8WrHRHpDU7gmNptwc621wz01N84XmIXhQXdvicc9dQ9UrsNc"
"Rpn2ZjltPhunOGNfXMchmbmBwkXQbOrif+VSe26XFzBizY2vpudk26YZaCijCEL4ISylh7KxBDtiaX9i9AKi-ZxPD7HW5+fF8FZkepS9ooHVQDQ07ATT8kdDVPBChdhsz2hP8hHusTD82bvAtFD1At"
"FQ6tZrOOffYhofafA2aM-obrtLvBEfJ50QI5pKHXUoIsd6OFg2VHbjaFnGZF+R9VGDur5vh0emor+sO4i7q5nRF+p0Om0bXRXnpm2XVSGto2WMQfR3j80jQQN51yjLx5tKoF-h2qGLfed4JrXQmQgA"
"3s4FK0pjwtGyOMli+Ro5U7DYnERdkQlSujoJ+UR4HrhkuL4SLyy7x-aNpPI737lrXzFnnKQqw+N0OaP7+K-8GTsPkc7RZjpWp9VLP2Qlzog1aSi1uCPC3a661aCameQa4vdigIvx9LlTva7s8e3XG0"
"2BWVw3-qsfu-8DKf-Ag8rmEsvHcRAA3Swmc0yCI62uLn0R2BpJPBcBuB0XyOc45L705R+k8H59o5z--709V+S67-hakHZekPnJC5oBwDNbgHmd6ig59fMP8ojzRFhzf1PvyoEzFw0TPE4dBRMTJlQt"
"4yOCN5fAcNGaHR122P-T13Ijomw2tbMJC1MBPjBXv+vdySf18DB-29mu-Ow3DuKIQwt5zPtAwmOFaWni8EY0m08CUn9msrU5HYXlDySCDH5oYRb3PWfh5PW9z--2KzP4rz9NrriwR0Mgd5Nn-xvSQn"
"h+VkhvdydPUV9GsHOwmA24J2veM59jhF8Kj8Qv3V-s5HrT5L0JGtw+rr18ks3qKQAMT1x8HF8jH9WsytAlKavCYLEvTzSKzFZ9PIscrgDGhVdMZScZQ006JgOEY-Pgp-TYXF64N4F947c+o0RHO8GC"
"+iLvzGJnmKqWvoel4dU4pa+2KxhjsGcN53H+FBJaWIHJdcjo7OLX8oTrcOJvJaNgX2kz3AniDPovm3m1RM3qXm44jET5OJ4hJ9ajmY-C501B4OdSVNRTDSUwGQjdqyuaEPNLkbPg5Tdvm+N2b4QLiH"
"i4Ri59fUwGiBxvRZH9TGRtH4vjTXP5T8W2UzvfT6FhC8zof-59Pqtjt319P7kivlWLDO6ES9YJpz2NJj7AncU+VfknsBI8LZsJqbq0vLzeA9CxD4DP8OqOG6k9YT-iyG3Q42TDIm-GQzrfy1tuEFBu"
"+hsz-EvXMJnqfDcpmVKn+Lx-JEvm5J-stbcotTS4zYXuc6u9nzkV4aBPwedaQ8ljWg3C5kv8XNu6KFhvL+6dmvS9j07E2MYsAuWDUtKmL0eLAM7VGqh8D0s9B8KgQ5TWfOwiqIqeIFPZFPDvLWLAhf"
"pVcnL8P4+ZFt7VcCUzpQtREtXm7Jopcsr8SCn16CD3EqsKx3tKHJtbRPWtx0OQrCUboYe6ehsx14YTyfuO9A0CoaUbwi3Ym--IiTnZ49pfYnar4rFyJbG2sJMbM2yrxjSJwH00+7TAYO2nfAzObtHK"
"VnwJXOd3Ivxn6ssEsOKgykpC42K+PFcr2RMfWcwIZ8zDP3y6Y2unxcz507xJuc+DnDViFA9y66xJ+9iYjnLnJhLHa6btr3ZOOHxf7-F+mA5dhztIgib6YEfncr3eLtYvWWY850yFFzPP38O41uDIDc"
"oBSpUQ-pi4yVh9-kbXOkCtttQKuawHzMg4eTIFhUVhKriY1KCYfUxszSqdGEBZkecPlU7GEstjk7+ZZQ43hfJr4UmU0eKLxmhgEnh2z3MxdrFUUK2pCFuF5UJlpGA9KzQV-Ofaw0kQTpJzDS-Nr--q"
"eJXReJTZyR9aYeZ-f4kBpWyWN96Ep5BJLinEiEXkSHKRPazNriEodbxZ+15OxhX1LqZtnnM0vrcPkRWVWu+KVnV3KKhq+O5nGIkSunr7WQ2+fT0z3Gb7+LX8K95DhCn4kzC8Fk8fkM10MB8J7-AXi-"
"J-+j1fiBOTDa2GIghbpofq4fxduTadbGi-QQSb52VoXeBC4tIlwgape8fDiOjK2drQtsTm-Fi0FOUW6LwHzMoRMRmIxk0AaGc66hhib8TFwO9ofS+tUBIs8YN4ubMQCTfkZth46sF8urMTpDqZxLVf"
"M4EugTmzi+l+hmqU1QTlNjPPwWVkey9yNwkv2WTlBJKdtJ3ORO-d-8jO2Ho7stzVT1Z3tM-AxNbDpGtaoTZGCVtanWBsi7UoaAJt6t7DA8+r4fy85ndWvVF7YHEdZcwkw16Nr1Y7F8EtXkeiKJUEHA"
"mzeAoIDR1tu40L9VtdlFa+Gs4sVvM-+FO1ucK2Ouh8+63mB2xTwOD-QhM4O1v6k+ETJ4eop0E+BTZmlzmfcyXuI6A9KHybnel70edorLE-hYwE7as+ZlUS6xyYcUcNECDUh9HTNLpkZoKSSiLOdfvU"
"xr70uRmcz7mkqPAk8pNXxOdH0FdzouTZWuijvY9DUbJoM4wmS8H82HZ4pPJKcm7oIFdroqHP7PiLujDexxCqD8Z0bigP1cAjwUyXY-8mxzHa176Klb1X2Hq0bEvZzSM8NBJ6pvCVtVDGi8HbsnupSr"
"0yvh8Twsg-yO1Y1jTxdjFbS9gbbB+bn-w47n6I-VVGyLhpRJ2-Ej74VA9eKTnEknmMTI32QMzv63utAw+leTPFEAecpdy+ymxrqLr9naBugn8q47fIDALHJGjEbqdXTlrzLr4b2iZxy+N5mTAmq-3G"
"cXDa01jBbHJ9lk+HkAF1yQcZ1keYil3bfXqqNla-25Oa2UInm5eHERn3b1xgRn4mlXybe4whjrcb8mvwww4ZYu0wgnjyOv70pW8VD6yp96vyfIWNg3de5nkrTCZV5bYHRWsXrvZgLzn8tyb7s7Eo8o"
"cBlY9--o1Ow+N0ea4DL1NSp8PcgG6dpBJUBnG3Q+GJnGkGVINu0O8y52q4pxNnqwajY6EeOud2uE8hbtsI77cA4DRP1TXEbXsEb2OiovdqmMJJ8aD7jI8ytlDIfDDjep--zthyHCfh5K-mPSzZWH-E"
"4ZpGnj0Hm5nN9JBePjcPfBnK0RbgI29J09Sc0eL4jnIAt1-U1MGDmN-BFawfL4emSjJvhdG1VS1kRyhKu1qUDluS+brhsWzzdfqOHJXPFu5tdOfQw6WLzP4vouZ+RH1kcyD3-WqA6zBl2N0hY-lcuB"
"wa5bgK8FdSYf29IvWA7FxC1rLigc0Qz-dE4ui8K1HX+Ee2iYLxm9c1S-Hof-3pyA7PF0VZ0uDny2ZJyz6LSOLsMvvbZWwsZ4bCjUGn3SX0-EnRyvsaHf1aDtTJeKx8lNObLDf9IT2-CgOzVa3ZN1Ff"
"zRZS+mhkdPSUDrSymqa-hytopsJzKCK+7lMwP+XAPcgdnzUv4H--B4LM4LGSeB3uK4gdU3GJqk5sVijcrj6Gwj2NNVjP-7PvF6jtfE8qXEcCnVNdk6oXtOViHSPLmyUFleCzllGV8-ER0Z9G8owz8g"
"pXyxoQkWweSH+5bxsF1vX1g+LvYrz7zOg0yJm5bzrHYSoP425KlSyug4mq8Hgw3n3ydTNXPIPZXQ90ZsnG9snrO+9D--1ozC9U9lp5Dbe9exjPmR3-+rMFOB41807fLvZ5yLWFokNGSKIZQ0iOSzNM"
"BThPJQ+Kf8DZ0YcL3a3D0+XxIxtFbXgL1hUDJKzj+TOefOV6UDIzNkoaoYhJNYSS4XZxZa0Ly4cE5wUZklLdsq10j8uShbgjqxFDj2O0t+e9ZO4ULNeMG0OGmaalSOKJDF8WbqpNuuiwP--X9svAeb"
"8T2qczXwCpDksZTrYFeGLtatyySUsT9dlNdlQCIFvPpX2fBATQk7hh0subuUxf4UHDhav4m2ov2ONeZ0cpfxzZjFxW1Y+6oBGdxMSdRVskxLiVQ7SoDDonVmBORCcEnGvrfaT8PPedlSe9ulpmgUOn"
"7t1F8PP--71PDc-nYikwOPn4DCx4sTYijNaKgrGU5mZslkCvcgePzFb5-Nmxa3Yu9-UptHGhYjDwMwvwk8VJRMGR--mw1bOG4PE7pgRkWxaAgILm6dDJqAsOuuJW+ZNGDPzqHQDvratnoMXQ1UnLte"
"Oy9EZxeTxLrkiE-I4+Uh0d7fI8Dm5eTr4tFiZmf5qXP+l3vDxJKVmShnBIImnRNXwmLfpSKTFxMBGItWIATVJ9bTN1QJ4FJHhM+ZtVZwH9TFvVuH8PCC52NTRc9dm6RRbx+BkWAMqoxn4+3OGJnNOT"
"DB3zXBgk6JPRl667SbQRMj83nhI0j6cOX0+Sv1jZmzPF0kD4OJ--7HPstTh1U1c7+TlrUIph60AIlyERiwa8Y5-ISsymE9PkKfi62huolPU7GvIcjPhIjdk6U5tIhWTr92T-ensSmBNavPBl6VwSFI"
"gOlE1tSgV1Zmq5+KPD3wpGj2Qb7mnXSz+zNxfwZSm0OMJYnIxsr4YNb0uNsjoFveDM7U0uJq4F5fyOP2U2E9L4Hh4sph588PyS5iWLP3MCwxr09c5+NCSRq9JQJTHfW1hlAJnnQEQoqZuzOlgH34iB"
"Y6Pwtwhyt+6X3ZdrHIr-HrSrDmE8I0KOFKjJ-DLUtJQkPJyLHPp7NbYUtdaEgtRkZwlG57zda6rdVrV0MShFkpVQ-X3f-+jh6TS25iitdzjYrcu35fj0R+PFJLeMkxhdctfvR9XSTPW2NzOKUEPuaP"
"B39exSbFQJfV1IXdS-wZ--3I9LpAJmjxAICSZRoAMwidPhTc8d9mfpJ+MlFg3j7M5qG-4XTxO4KStlFbsNyWJz1Fqcn4NTpgunkbOGRgeF1h1XfkTlSvSXMLP55UR+HXwcfI0taQD6IzH7NS-JVCuV"
"UiFVC1olQ3Bkh18i+rtkZoIquFQ5dZya50aNfcs4E7P+lI20+7hK5RPyrQdJ3rPHsILsgGTxbtGO4toZMO+-LhHDkWvozldOwmkBwxjgclMyfBd2nkMvmO7QBhYyAQxU3xJn--r8rJcbiWV1R7mNEd"
"CpVrMagEnQzrHzC0gnbK0bkXq5p-x9fh5JPXzvE8KSweJOtOtN1qnDBVYaF7dv48RPnB4vQ6YofKUTxQYKw1nGm0EDPoTT-dPs0TwrO-3UF969m6APBrMz8eJxGDmLalxPiTvMFsizxaQIk43LJQcn"
"Do6cBIZWNk-BGhvyZHUwqcvYwAmwaUsmoYp4vNS8e+xNamwa6AKDXgbBfX1kfVHSCiMrjzmXi2pIp+VKm7Ph-Qpks-a2E8ykJURWAJ+hpWDtskL43Vn-VlMTni9RjM+P0O8XyCWPXzD+GoAg1Fd8tP"
"zMD3qsDqeK2rCyKsqpHMTZlv-7NRQc7h5icmeBqcF0aU6Ni4QUIAFF9ARSJnwQmjH28FC9m9n75PoaXLmVu90pUVE0uxAbR2p20qCg-uQ0fPHwmP1xtbNYDM0JpoCu79-ZAv6U6yI0ga+K7f6dVmoT"
"7k-I+guY-QXvzs9eYeyGc-l4Zl4RZwucrZAjGy9xp5JnbkK17FTIcN2SqM+VxdyvkCt3PYialJGLzD08xlsPNvGxC7+kYQ0+dbEMt9fII0CiNPuIA5R41+3XDvxrFcDe-hwaHt189gIDg4WSDZwTPx"
"bAZDLE9bPxONXZfol8oY3Z3-a7Z+lWrjkhPznAF30hqeex9DivE7Vlp9JhaSJaE55bgLuJF-+dkcx2drJWlvsZ2w5s+BCSrIsAAIMHbJ0hKKBOUIvI5qZ72To7pLm7Pe28vpcKlOXu-ajOMgksnhWb"
"tEc0t4bQcbwQ5CWXHUKBQ4dzI8eF8uXkFc445iHxItJvF314KFjLGRjpf+1dWVrOWnN5Fuy4o5paCnwCsXbjkZCVw8fYtWF69-L-UHo3f9jwK9Ent-cA65RL0OORoYXvOJnzTKaGvlBzVvaCyffT1h"
"E0byg2Mlm07fyLs4M+lXpSOb9DrFKmXgoBcLmZp4sh4t7GXSFMTyi1nHZsFXmlhAsItG0g2rUYykMVzaupgSo1RAGtbDVHwVOB1guKNDdFvpORDjek0fc+byikmHFMWd3n+gTpt9WShB-ePKIkoU2E"
"5ThI0DQLQYxCaDHs+iSJTjAATmIwmwnziWI6JitzedBqfOx8RnvSKmPDScXVaFhxaNFKCyecQtsW3sHcNVrt2cuWcsPJ5TtozS0YWIoIyf7QhcpNsd3nYsgCuAlELX4sXULjHLY54Tx-3SSe71SX1o"
"ZGS5zoAqM7dUTKm5IADu+DuY50VahgcxjCL38ARJ3jpuDZNRq0g0vQS0yrAhdx4GnpI0SjdfMHIIByu3EwFikduG22YW+wSt3fdPeKhSgHs9QT6i0IhTgVQ0MpP4-VRHS2ZYkhh5Qo62PLACIsoEga"
"lNT93wi+qA3khJhqljuZmn4H-b8iIvhPNkeHJEgzimU0W55BXiQTnXCRO+n6st6TQu5QNa0o4ytk3H9tDr752a+Lzj625aM7fmtpin7-g-9nDUixvSaBT72uUYF+XjQYfBu8zUc8E8h3ILnsH6iJ2y"
"MsdPqXU25M-uLL8-h-UcCMdD2O5MH8V3Se958RUZtwA+g998t9e1Kydpt3DubePA8+6fnng86qTj6Leuu2jxSygL9Yq4HX5ypv5Sb8rmOUgUnyi-zx+wBTiebQtzP6dqicf93wwi59SiIj-D4tza4b"
"tJDedv-7vQjQzJ+z4ruVvIe6G0SmdDjZ9XcYhUFgnz8DR9wzL6DpeNjI0Z9pI73l2W4bz6k0fdgN2IFOCbX+D8OM69o8iyQPp1ZaJELUWDI2bzEbxv+TxEAfoIk8RikQk8d3WYlyVQxGYTVzMeSZGL"
"RI1VBuz4UNhyR8So5AlO5zZqDMr6QcBI2bm3Bck6Fn2C3PLXeNAlSKtAmlGd4932SMZrQKcMpvKryGJ4FhjPBqZEmp4QyqwYAIgrCbpRRsLsF6LIyoGJd7xFu205mtELPpucQwbW8pFKCIpMDCekid"
"ivfS9MZDgJw2qWosxnxKwMqrffofJhGc9oHyVoWsM-Erol9UW2oyP8cAru9C6nG7LHsupBDoJUoFZRJzit1hha1m856kpduF4A4dPrlG1sVUXmBPIUzyfD8Se8Rte8bDKZI2KTckERdctYNOJXEG7o"
"IhZLm2Nws+e7TGptk4B0-N9ZCzokK5FejgHpIYYBAMh8KrIHMLvGMF1Oa7XXKtPD0y14MIjCwT2CGHgCLvlE0WkBo1BxHADrzkh2IgnSK3cmLoud1SnyDI4xYMW999Xojt7rBuaT+0RCKcBxzk7gVf"
"3FuluKh-9xVdO174ugEvXf5v8DIbWBtVmE7xIo+5QsiwQmuBr6PT9i7GVSwmee-xVILCvnrIoJtv7iY6ewE8MjYCY9aBMZyKP2fwsjrlUcqde+n8lfkB6rsG-ioiGyb0tEcLHkRDM55NnmLUzkbtCd"
"ic8QdoRgVfFk4DaIJw6zwP6vk3pqDRqqPhR9zZiav4-qn7zxjOTHRfaTvfNksUkkwbMP7j-b9aX3saAcCi9Q48ZxZLP0fXnPakqs0K24grEkYknh-9d+0RwE7Onemz5YwkK83UdQT9YDwkm1-01oMq"
"bc8arWg-g77XOrTXZ8KdPfdNk1y1dwXEZNHORikvr0phoLANbk16G9MnAinv8lW+lOsk9rlWoRH2GkmT-OHjWs9xLPSzx+20fA9Qmfj8B3Ul-isfzDSPk4MMZzlfoKxK9FOAx9ilwNX4PL2CA4gL3b"
"J+6DEiecflOMx2PYRGdnwpYIu5+Mv-oskBrNA7r6TwB+S841NV+npxpYJZ-Zc1-r9Mn8uDFniFqxQ+iPFSAyRkoR2yzSYLpmXj4JBdyE4VVke9WvGfrfCX4EBsJq8LyLW+mp0IOGk82ZkIFS3fbcUc"
"BOm5aIu2VLUfhXmrVdS4y4KwEicmMNk2QcHAMtmOHRiqHsBnhWDDOLQqwQn28Orxh1v+4yd4Ysll3dV3AmR33MZSMf+ox6ypWblB-U8iU6X2YIt9Ym27h73R5k+OF+jhH0t2S+RKGVXl0-O63+TvcO"
"EtKhBVESLbq-RAnCM69h8h1lJSxpCyT+469iL5xlyvdsyIcm1hYb999Cu28G+Hj2oVH5z4vnl3114ns7aO5DSELLoX4HvnI8GsPHiCCUuwVP99KyiWA2o7WOGH6XxeM2F+vVG4nF3tSDtVjUGMPw9p"
"yCyCQjS+BnBFFGb0U50D8JMsF1-F0uEKIJu8sywAiTOjnE5zjXpcaqcgxO5rMGAqQ9Amc4Npy6ZQ9yD1cmnEkIvsvUv5S5HIfaUkFvG+GiIBpXMvz2dgKj+shAC9LvGOYDyqZ1gviih1g7g-jE0h9i"
"Lkj+J5z-cTUQ2fufbXGlcl5Wt8f5rchF3FSE3yH5XbCCo6SA1LA1ZQ7b6UTFIcGgNeo2UOT4gIbRGvoIhVxlAegdR+dwYtSRDDAPj1cfUbGIWoCGuQ5m89w+Fw-RjrtVT4RFa0KJX9xo21T+xZbYxb"
"8rtcA4h7qmAdnu-z2ARvZ4M6GsS+XB7ldG04Ezxbsa3yhobktUgeoh5dLJ7U6OQJ2l+A8p2tKcMq0Vl-IeWTw4yT+2wX7jUM+ywGGX+XxIeT5iseP3FrTKL7yU2OVtic8wTalD8mxiSyZf17SFubiK"
"dmPWcl8hidwAPO8faLZJ6UmPZ4yvqhlCgEdqED22LUp01jW8aiQuddj5FPQKLaubhMOiIT3z+3gN+CsonJPVLADvcw5tKVFClnA9V-OxscXOl4Or2ry7BcJgTVxxSx0JYSiS-3E+HaL-cf4HmirURX"
"mnwAUf26kIclhfsIQ4khRrjnuLNFocW5xkIjB9Y9PQSOoAfck2b0iPZvDvx-9w2JS0HV95eYULcq4DyQb5b-bz-JybwIlwpEc1L+4vGl7Z4aBrQzlvMT4fEHiOT0s9AJHbFOhsk35V+ltgr6oDiDD6"
"zHeol12aDf7mjJUPa7TuPKTAO1b5uX-Xx5GO3hAXPytsDuVNz9OfQ1qiAxTMeIhML9Bqudp7kbSY1gwvDN95halc+peeBwe3j8IUX3ACwQnGeaPrOvTYPNfgkwFU7Fl6KRTK+aR2GVhKyc7JsCSHJP"
"oVq6RB2ZWc12lAo+K6Z-DW5wld2y-LL5-cIJlsWmIlmilQ6DxX63gVQv3VfEZiJUVJXoVFdShZ0kjnDNn-pIMN871kh60LiyFbPODbARp2CPkJelFMdggeyo2jeKgKyTXgGcbFM6PlxDj5NRcYg8pz"
"gLoLZqyQU-TEuUhCxjOUTaMAYApAOsl7O2G0cO6Xervb3PZqYjv22FUZb-XfeKeRwkGyG5rMeBYjh5sFQNDGAnrDwcHi-qRK0YE1Tm8PMQe8zlktGJQ3qbWTFUeyUP1bXKNGQ6YVErXKp1WmSAmRRP"
"hWjmhi5CkCAMIUgDq8RRvIsAaXN3HJDQHPcQQq7BMF4KiB8HQP94l3QkMdzj5-tjvFtGYTNnQ9cWczTsuiAPER1vUXVctGC2yrl1ggPj8SgptDOEVuf8HoNRlI2xYIBPNzDR3aJKGbkfqcgiCa-egf"
"JIB7xLE+p1thM15FLzHWwpwu7tJg5eE3ABKOIqgXP6sI4BdL4JEqIs78sqIAMOsIpkNGmVzxi83Ys6jXAjuNcYX33Fv2uEIW3KNU8WjS-EsBZl6B-HTLBa9uXq5Rrjj+K0QRaJJKCzguJcL0fYUAja"
"9Je-ruR5eYfVz5Uz+T-3HLrfSB7IwlUsRLep5OAHR7IjxQF9IhW6EYtN+b2+U7ddf43kx9iWK-mL-pYLMqYvxw+TjqOdyLu1+62vEMmJAf299z7xl8xxs0rpWuVTDP5TEGc+rxCyFHb7xzORVyEv1w"
"TrdooBTRX+FjrdPP7ilf01fcsGRaXSMIvtGmFghkQ6H077WYPdOQA8BxzimUScMjtl2leamQi47+bZ1klyyqeaNqkkA9FrOdeFqnAsuNi2xXaJdfg8F55tHqssWcun34jQnuzVS0RZLaDTWfcZ875t"
"gMCz5hav7ThW7LERpE1FDAHMuNxJAYbbc36REEllD3DBsmmh4JAXIZTNjERqhWPHhh3PoSTBrtrN9DJ9ejkzX89lcBXlm9KT28QmBS0mb-K+h2REkZaZMOl536F7xcOayaHq5Mo2lZLsTt8dBMwSIa"
"00Q0mg2oDF6Z+2z+JTYoeuSk3AjK8RgvvFEwgGFbQLfOSQhFnTCCuPyND72L0grep5oVlhBhoSrFjgc+LevTiPC2CO8S8Y4IML+7xjTvE9ThV0EAAkxU1U6EBOlnRQSDWxhU8VnAKwsFCcvgGXoSwv"
"UnDbM43CHeOsa3yETKsJrCDa5rs8bOKogVF9tBAsiIgiClOeiA3CbGx-1-BARV1XEgcPa+2OlnwtMS94klJavh+VJZk1nBaYBOXjJE+CYcKrx4zhKGM-ofDt1XcN1hXkr4RRtniblt+aDF0oH4DfJx"
"FI2WJsR0fqmscckGuCHMkyirFstpxL5Rpa94-9f4EHjy5PDV0lShU0Sp5ChwZEif3viP4KBjGrfFQ+8Yb-cfU9IluG8xF5brjI5pj1HzRck3WTZFE4orWv5KT9PuJ9CI3+X3CyP3TeQuf1cQqmVS0d"
"vXEC1h0DGEJtjjsyHCXa+T6BAIwHWpEoRU5G-lIs5CWFISYKcsPIiORKyYjnmbVwuhzt-caqEa+dH3WICHWEs+ipipJreEmgKaQxrzj2Vuys14P+khSVfmRECNXM97bAjbyE-QJs01LWlRWlKEosBH"
"wQaCtYIHXeh5Yn19+RzYUDvPYRU8ewj2WZfdXW7N9KIwsim-3XaoygcfryVz2EIY9xjZ+E4lVEs-TgamPzYMcHz85eJpizKGDbiKTtaKrFQIkfD2QjfAtfmFYdtS8N9rONeFvlItGEy0Y5XPAcsz9l"
"rkpek37HrP4nGM85l8XI55d-zPrN2oooDwV-s3XpZbnJfZBeTWGjNomYC9rIZz2dhNmhL6+eSLtnyLFaXRY4eGEXooBKDggmzYr-FS+mNDo5lf9DzYZSEWMG7gMwLqvTTVuPyFKeHTZHraGieJmj7d"
"mEovK9ZjlFkQU9QDdtDhzpSi99LsmBrENCAsLfkeUeXzgBMwfExGIYnDjxmAcmy8pHgmBqUcohznHECAcnvF0nEZpwYshPJqfnc2rRPOJ--U7BNlnwuWIeDEM5fKvq8qAOxx5QSnf9L7EpyPbdLbLe"
"Oor1zZ+y8IFgsaxXgAm+tHFSi34HAcOhB6QEx7-DfDAMHbKsiXgJkM6yh5p3YdhxI1ycOMlG0FGLJUqbs2ymBBK0EHEMgNna-6qnbVzL0cZcoP9z+x51RfayQulcmxw1ZpgYrxVZMpnTqWHgAJ3cU7"
"2plyhZc9A48dRvIZHmZtmFWL2HiC0jMMKjz9+IicEmhExLM6vwVFGIh4aSZIrZX3OLnWAQVApzXyRaUpaEDyFwDdiJeCoUXxGxA+I0jjQskIUyiqJjuBQ13IGJ+TgvIM0+ItUtkt7DXKHJIHpBNrHU"
"XxYqbzJZwdCHEM6U2Kp1aMnhiiS4T1z8NTEc4VLD6z-b4sJH-iOMUGVCinROQ22vCPjoQclUp-CdkEun7ugTJcCCCHebGLI-DjGrI0ATH1IUZrF+f-VsCNRBgIoKiZxYT+COEUcjiPg2GdDnXbflnb"
"sc-qpwmQ2+AnEgbBmCaYjjh2O7UOSB3-uNC-t8hyLj3kpLC01Ag7vm8joKjO5F7ULu1W204ndqjQGrlJYPzOJwH4-E2+uEmRl0GWlnb226rFixyvrOmEwTIgPFkv6+kZpcIdIWfWgs6RJIZ-XzBu6L"
"Cv4yGslhhBBEDqKXTcfhKE7DvOtyNHQh5UuTOqGKO7cEPRMg0oCjCzCfIamuQ6cNxrszuoUgTzMXENOhwtxJ+lXCrmmWtTgbZfDg18IsHYB6AySAlD72DhQ-uwWy5tEogQ2H+m0JovXloLY4BXiXH7"
"wR1J15CbguHQf9d5gcSXpIlsFn1ks3T04mlY8+IVUL5bGHxZCwZG-Kxe-ctF416PD07YOJmpsLs84J-K0izQ+RepwXEnLydgJ5HuBLugbOjyPLZHRZBmh1SLYyxz9-HqNr3TwxaFcRylWi8CMJklYV"
"4FbEZanag714jJndBHwMAwNhwdZhRHV1ULbosFp+X6XB8Mv2JzHZW2DwQ6NBj66NFOJG04n8+OTmdgiJ++rN6HtF53zfBGiuMsoaMeqPgGYECYdcM4t9nJWPpyGj2DO6vNtKyFcoEyoYUsZIqt75NI"
"tAD2faaipAPMUsEvl+c45IJNsWaogIAq4tEjU98K0xANqLbnOZG1kUhCjBa18rT078L6L+Aiz9gHiNUlPNEfDRjHDWaN-jZCPSB--f9QCcHtLBi0vn41hXqyoGC+qu1GAHyFPdRKOUyyqinm6DZfB8"
"jVj9qfacUWbAohD1Jvm9aviVt2YXWP3oVxdE9XDXbUp-ubdG5ZORwsifgPnv8zLE5a+Bk+3e82H+w0w+d0SIx168bmbBGh8aWrMARBpgIXGuM3ItxNf3JIxni+sLj0J5Gsk+fE8AKf5XdJBTPHeGJO"
"biKr1MPrw-G03hTYgxaVUjmXHnSVemxr5mPAdS4waHCh4PEKM7h2zImSAZtq4wgZN-cRptbWFsUH+s72716kySaVhAQpLqX9xMVOXIaGm5aoFpZ-a5pc9LTb7PWKUAHOgoT+CDh4yoZ9hEnM8gKJsj"
"l73HPMnyZmLoWn3joJl79CrEeazXVaC4wDFbRvP9LvCKmdDXI1AIzdzgBAo-5sYGMoMGaDu1CdkjXySUE2K2t-odzOlLcEWRImAAcqM7BjWFtroxZtQEHb7cDWG5dFxhCRPqerv8ZE8HAiaq7zxn+3"
"tMIC-oa6d+x-ZfTUyeax4m8ROephjVJlHxATpjzAoScp4vRxM532Sv-o4NldImj7jSOp6W9NeALf5rJyKfXqPWKA-B571e0Qj4WMDFsmxKfn2WbJyTHUr3kXXW2tVwoi3OBb15SlSoJZQP4gyQhDCJ"
"OVd-NFiSVPOi6VAnDd6eInjWBBJZ8p7Ts39xvwScTH+4roPGdgnR5+bwr+4iobha+g6z4BH699er5J8XAhM48JzbMEPQkd5zUfxK4UFFNZdW-OWC8lQMn5h7yjrDlME41MNd+o68s+P5bKqfNlEHvl"
"aOo3sn8fDgkMHveXflfgzl4eHybh8p8vWrPm+Fb8L5cC6hwK-T1SejdZC1rpwmRHisGmapgFajxmVwVexuEcbhRUw9Rd-Z0NuyT6yIWba-pfXWiI-naZH4LTxFdD3UJFg7aoCj5fXQOeF+Xxnm9rEh"
"bHarlUSc8ZxUHyl1gU4nWK3Immjz5lOIj1eA4I+Oh5-bfrexIwmXTbimTShxMv7jy4uKNE3bggZfoHOv7iqHfPdEr1Yrk01usztEYFCfbJEVYjfnOLuVE-sqFABRa+xyHgW0oT-EYu2kJTqkCA3GMu"
"MxlGzOZi-AWmULRtQl9yht0VX4TGQuueKfj5Tb17BiCF1eoxIg8LmHmdqm9FuXmYQPiNUeylmzP4idBUUwGrSYe2i8+U5UaAGbGG7mhKvXV64WzKIekxocrhDERxjWBbEslnkivW4J0zE59TRz2WTM"
"URnvSfzMOgKNOsBlnJFrw2Me1mHkYwsNN-bf1Myh3Gvk7HEsX9rx2WUPBdbCV0beyGSTYGOCegclwaYkEQjkngFD-ssLpysWStojy+S0Fx6m+JpxIcfnzYuJDwNpPxUZRDZiL6XMKdsgSq6pwKg5Ke"
"4R-XYAtcFjrQGjXHGnWjaCOTRtVKwhlezwleXp5OkLPB+PlrfTS06ZRMbiE+blf8RmXxdBcUXu6OoUJko1Kk3CVw7s-Al0rLjCXHecbUc0QZxAdS0DggzQbo-gNWC5tONZ-tP77BME8XmCSmYEbUTq"
"4vOAShChEQWX8XhAB7LQQo45OJBc25hur-qHOFltcDkPeSENmk3xs3rgRF7auw8p0KSErgDOyoTUGXX5llXjMwohPfYOQgxSZZgkSTJFjNRPT4SlJodOavS-38JVOKeahEWw-t-8Rjz3MygFGETEJ3"
"RJlESRItC1CJOGgw9MS2C8LjprFN14eVY8I5PAcJ8huQgkLlX4AQHqjaJigfs4qAFGAFfHdOWI5WCtu6TdIkf13xeqLiNQFzh2V2SAR7FAxezHjWEPkdOqA4TOtSMfiW4QHQYBAJjg40eE3vITPGwC"
"GNmjiItQlNViI6tRyNTSvYNydzwzF+FmNAmibom9AsOKVKE4MmOw4N4lKUtzja1JHn1lskC14rYrTikm3-IPosZkB4KXoSHpX+k0QMbVUkykgmhzjHbF93wImHheSsi0+EI0IaviqfSko9HFI7eT6F"
"IdywRAuRDg8AzLZ5B3PpnNuP-2UQPkEvGsuuUSwYnzck6S2zY8j0dS5h-b2bmnIOt0+BN9Z4zUIjy+shUnim-C8ilWhsiZauayCZsJip4axOllgMhFxjgZzFn1a4DvuQvT5iTpUWJfGX+sacT-ezmx"
"Jg8VOueUisSgRH35AEBWK8ZCm49iS4PnfMouqoEkYp1wyrLH1ss0RYh+sBpdIpU+-3HAJkKZ6mNBFDhAOqEiofAlDy9cT9lcySoHRBOIlaNkgaTDIrVzWHChjzDBB8dG4YsiiRqWSQHIhfsLBg7Rfc"
"j-hbWvGflcgT9GGSQotS1NCLI30m0pL8lSlQxi7VMpM5Qy7eHBM1dCaRg4Jixs+EA2XVT1k1uFCWRxpabeb8vB5lajCKCRiC6JJ4R8xml4KDECAIXhQFlSTAnycfGUVpOdsEm5z-b4V-cUCHca7eMp"
"zTnv7GSXGA4G9MsIxQeSIEGoTDoRSrQshPB+f8NddBWRwEvf7iDQZMAE2y4TJFGAXqRypVYThGgBv++gobBg8fAtUqBbJE9--hMg09k3343CsAAlBAzKp4FVgR+DJ5FuYXhhBQzUrRC9kkuPwbRHsU"
"FSQ5mVpZk9iOxWARZcdoju6A42-T1WiMwiKWbasyg8mHHnl4EYGg-+NdSAj6ZWx3FyPOg5nz4BkeL1g4mlh+gz5UUPM1Kq5dClDTrYEzgy3dnOEAj+xpB8EyNcA5W5x-VvDiRtpABC2woXhp8YDnih"
"e-vLUtizarQ35DR83c+OsxpoDPd8-iWp3j63ROnVq7gp1AcAN9eBJ4XvFJHwBYySgT6mY-SP5Cf8gzLdQCCOclgo44yTV58pxizpEUtTI0Clc-EwiBsocPPqg+5KMt8iCJaWUI6lsBzfT8AImEKgOk"
"OgP1E+hMh76BTCNGUYh+tP0-Clb0HDU8nkVR4jKhtZLo5NGLqk4yJ4UYIMa5JOPk5NhSbRZou2FM0arptc2JDvOvIQITA8PkU4KXjHwidRO6ggssSgcWIMnbAYksaZWdGi5uR0LRkYeB4U7xg2mTVk"
"dsnwn+UnkCiuN-M0qgOneYcYWC-DyJfFK6WOTg4ceYH-ZYInRGssrlZPH4NpHkC1dzmnhlOcgwZeOjiHSMNfvKakxt8InsHqtgc45AoxJpp9RhyBQ-utWjWnUKGsKYipinwiuS7Jhbms6rtrqYymU3"
"d5r+dgZMfe1hCZ13tednDVb6-HF0Vpp-MsOV2oij1vh0PycYfoKXHuizstjSj2nGFggitho9XmniOKAGLxxSoCVfNdb-GRaNmywmwkf1SSCrgbYNyDejEd9RDfwGTKxQuuHCjDAEqxLKBxjGMYPjFv"
"Xwdc8jHiyuHtEOqrCeNuF+hZ1ZEOQLTl1z9-ZjtQi4ecollQlqH1o74vac9zkvCIPjCjCu2RdwMwNFVO9sWYJNQxL+2swVt0SOY7QAvW-N8CvpFIiiZfH5rapVZiMBQOA-jKsNnX9vikcdD9nYCAT8"
"f3KqC0ZQViHv52aNEkzdEa4sig9T3Vvp2IMuGYhnWIf3KM2arIv3GITDDJMzw2uK6YAhkUoW2FG7lormjeEu0zyHrP9tFRScevhoV0-nc1mSAjTcOktdOHNEPxkRw24R2WR+vilKZpQa42rwChV36b"
"3iYAvN6C05egTvAnLzVyn0WlM+Ts-5jCgRhh0MrZXrwoIUJ8yTKsOIQT+ulwcFMto3IEy5P5PZ6BJFLpjtgx0ekJVBUC+iJJFDuXNzRWcZozkmH7VVEIVE+tfxteV3EIFoa1SpKUTi4CsZT6XPzNSH"
"bYQt3kQbJmhRO0IXFiM9zpsFGon5ki-eWUgjBR5jRr2nTB5kns5VMlaoO4KYZL6mCK8e+ixiWBKoIa7VEY95o5H5iBCyO7sFikE67NASWMuh+Kys7hewINIgn4pFpZR0ZosYIuVbBJpGVdoeAsB1ZG"
"kmVUbf2DBVzRyJmk-8HPP0kUtV29jCWDe-fRnDkQ3dYrSfMReSPUAlpgVb5l+TTO3iLwxk7Lymfp8QNuv2iJF1ptbnq48NnwK74wOwojhzngvxs+njAoRnD59khMEPCddNC3xBvf2eHtwQM1avB+iP"
"4hh0YT4XzR1vRquFZdAz5mZFzjT+OSHNnsdL3kIiuHLEOw3X+VCImjPtDMh0QmC0U+A2ZUyeAicpEBep5of1Lmh7aEsKtYQPSrJBu-SxCh12h04oMtQBYm7-bKyiALXZvcavEAiQI6ofav8XNgIs8T"
"dIgJkC-hGGDs7sD4olYJmLo8EHaJKu+m9kMIrXbFMe-+CZwfRzSr1LHzS5lYFUkhmNZNQo6PQYdGhDmRM2csOKvgdFBVtAxenz+m-28Eo2Ye5l65afyGsyiPijMCSUaOlVWSpr1gesy7QD1rvUOMSV"
"7vY6nBX4r-cUqbNnB6vF0EBhWIHRnuEoVluqPFH8tUJRPmyqZfuFcbJUBuyPjF0XwX5bUhIkXL1jU2th+g2qeGydxCOVpFSqwg5WuEYwW4czhTORVFOikMARQdlzcYkFogL6-zWL4+KGOYJAF4TKJZ"
"UT2DO6GkIxdEnzZkn49EUR7GCNCo9L1CawuSRWsJXaf3P43FnTxdYyWZT6OxKomYYojRCZHlV-MZEMR7X5IiuU6iQvsnw8euEIQylXQkJ5EYM1O9TuViKGN-EiJVrc8b7VKYVyQ6pKPeuYkn5uqacQ"
"aC7ZGjDA3zYqTp0Fb3POLkdUbpRBcLFP6G95JunlpuZ1OB1eEMsjXMfj42FwGFQoeNG6rbXjErmYYECuTntXibJLm6suDkrxVlyG3huEz6vyOfHwYiy5o034aY5tgyUWXPAI1ZB9KplgZli2pOklRM"
"XgIMgc3ukgr12GCgS4NRp4dHFkToDJnR8i2fJq2eXhXC8CCAKKiRA-LdnygCl5Ye8lT5tHoMrTKkY9JGEKuyfH4nRFQhoWzF9AWYXF6efQJGcb9GE-LpMWTGP8NkEcU-L5VH8Cgh0e6fP6UAnlC-SK"
"9M-3V4QlrR5PCg5qC7RgA8ILFeSR1xWjh3YLQJt2UZoz09X0WZwCSGAK3UtGugRHYJjzi-ef4lQlR7pTUax4V3I+i27O2uzszFYUxSya20D-srNgm2eCkaJT+B8RlDX2WOtymMRiCLkAD3Adv17g1T"
"WRARtorCtHlJDGsBoINTIEzxvUa6qAc6rFZ0oJPViCHxPjolPG6CU6p5Q6NRYvctrAbAF2P-192pc3jRgUF-NHgSEQigGnPL0fCJzZA1L0BAA49l0zIRnR1u1l0wBeLzwSLDdICq9H2aMzmHHT5bBU"
"jWL5WOCx7QMFwllrgODY1yAxMDyPN5s14IwSHmAOkoQySJFR+CtFKMe81LLf0Zupd0bJHLhNVUyZEc-0U2PC7FyhMgwWyZVzgTHoINLYWb8eSHpghBIN43I5FmwaQqRSusKCw258Wt4IXU8yzfYN9z"
"xLEnzlNKqCT7S8ziGSigMV-f1lA3oNiyLM1z+KkXlm0c1HxWJ2FrmUbod-bH0KcoguNxOmLFiy9ea2cWI9bkMBwd3dZ4efyVqiBAjx+L4f3WNgSfl8W5Or9ynEKjfwcFhkqdio04Y1KFaTiJuFKqzR"
"n3MmzEkiA4MRjbEQpawsHmHLEYQXgG2J0pDpHgt2nEJkRKVxC9wbFCUMixzNAkmDMcyVqaeOsiBMJQjQDFLRhVtJUyL0VUsw2R55vEtNgKjHY+r7stXfqE0DMG1APTt38BfKwR+f26P6lOAN22QVgy"
"6gA60USf+4m4EZZrcSKVAcOpnQl7MVqgS1iaOzG74AHSCHd9rcWJguSgy7cYBsqa-EJHoiq3g1yM79V1RAcspSq0i3Cp5MsQa0YMoxiCIWoC0YdMfMPytB8EzrvK8Pz-EdrsGKtuDizvEtkDVp6NVq"
"I3K0txWVhoymoK74CmjClLztWYGZNot-x0c4zFTWt9imr242YLZeJlrOqK2aYvoVQjJIUlPhMMl0rmvjJMvk6oVGBdhRFck4eXh7aI99jHlGvVer4INKdGwyNmQZ9vITFyxpfjaCwEzRJLNBc-QFWZ"
"gIL7KMrY3iHpuWG62+XN9rkOSkXjnPBheDsSm5QDYI1RnVps1QeLx4a6D+QvkcAO2snYcYVk3+04lQ6MNZWljSQ1-n4+9A8DEnbrJCtb13weUXj83E14X5UeuMD1QdtDJFiAJpxTbWDVd0L0RCYtSZ"
"LnCkBn-Dbo5VydWGwLDzS4XCjaUcyl4wysov6yHyih3n3P9TVIlmvjoHHt35LVcIL8X5LXG1qMDarSQbOLHRsUVIrYTqHFLE26bc6tKoH63xhweEfA43g9YzHKlyF70jPlJ0LE0X4XMMrVGJfkI3tg"
"-j00Bp9t23TQS-t+dMy5cqRkRdmH8rflh4BQDimWYIMNpiT-Ndc-tqSdF0fw4cl8bDQS4CMXPk5kidJ4t-cdYPZ7TUJXNZULUntOnGWih6rpqau+HniyYcUZgOFA5hbiE6gE9mToJNi-rxJT9XXEjk"
"PitQ+xrx4OqHi5ZHi9iQR8w3f+4rqSR+EihJBBZFKjlY8L6IYJ4qf1HCXFyZNi3Ix4SiDW2nXF4uzyAxdrBeqBEsBZv7jpf9xpEmuEiVSdYZ4pluTiVCpDYIh-HTP20GlUzyML-RwyNWLyktasvqtH"
"UDdxYAWR8TzG3R6tJ5R9vbOAri362OUYtwqC73U8hjRyfhqIUzXF4LM0ir0Q+7zlApAnuPfEwP2kFT5WyJUn0LGCIoB16yZ9XBoO-uK7dnKNLSUTZsOWDrcERx7XrBbpGZYeBXWzSslMKdRaQ5RKV5"
"TJKIBwhci0kLZ-xDGKo-pL+bIciwwQhJaFqt5R4ds6jDe025dVO5EhOampiiDM8qE7xyCAYFeqtBPWZuzSQz8XoVFHqFvL9+ZjFsHkQ5FTTMf3NgIRPbx+PDAdHVCjAt9jWJPJGlkSm7IERyYcBH1x"
"iT2sBy276lfEmaO2HVRijrk-KfxGjS7JIdIeVnyuCw-lx0obQ5CkHk5xkKQmTG36X-awl4t3nIeN6z5DS741xdAXpWUOSkZQg5CoLzqwz51wsDhQJSIXjs7jEEw3DURsh1NsLrsooEyw1s92iy0OYA"
"MM-NU63khUXLeDYkJAJylTzBMErcV-uJ0Qrskn3FDXGJHbCpkPjnk3FKQIFtwmtnilBkrVKoHKiUGkMqWpgSr5AUOwBRdmeIKqtdHjqGSaYHWPMbsUU+O2uslSmKgKvOuCJc2FTo9ZBkqKZ7jlNHiu"
"HVg7juV2YhgXgNu0GWRotk38BY4cK7qRlJ1ffwkVMSXf0BcRTBjjUTk6NjEUh6Mvhb674MJEu4qSJjkL2+MPsbuBwLUKnVaQDUhNIZrYYVYdwB+T4EJkqo72oeROJMR2ga+c0Elj0NvYb-KW9wvHh4"
"+vYnj+MwBbGsPeKmQCEUhkeeSYkim6vUZyu8CCOSQ-AaPMXBZVRKQObToM9u44448k2vCm9gIZQ3Ev30FlTUmHU7zBokSW8o2SSLOEEJ8zKYgLrgbJY5epjKqpUlyS8QwifCyNJjmA7MRAaptjeKFs"
"SWQ1dhRUU2wxhyXB+nRJyATcpAQRkmALPGzQHCHnMah8VFme0IL5z44mUvaF+CHV0LuB4ZYk3QlajNUVyk5Wpv5bJnd0hD9bMzGJYCIyGYXiR-vZGGyfCZmbASXA5NOMrOIovPY+bjQs7YZyRu3cwi"
"xJJWu9OrzAKMgmTSQWIyi7JImtqrVotkAwGZEqW4xelEixtCDOyfJQWNMT5I-OTf+yhePYx6CEMEjsdZl1ZPOVoEBUgR8gD8xnRFMB+aSWqgZoi1+I39lfEbYxcAjkcV2281cYIKxL8nxAIMResLBP"
"8fT3pwIFyo6lFDIESAzJqFKEO4+uwopGZ9IqEUwCpZFCDUPQeaLjsAJNMlNHngqEQrPHWFp4tF34Ufie404BRmtrkSBFTuQxF4MGLGimYwq-MjuiLhPNRmsEdAwbGBKZDVqBDYDUQ3E8WZm+rxqYPU"
"d4bdqwKeO5ddaQhJ8QY3WBC5-XDQ0bf7iRAUKho9gkWaIDCs2UxGjQBZU5GfgDnhPFAnn5pSg0-L4M2ny1Ul8OWhiBArPQHbQYd2+EbEHyuNOwgeR-Koc1bUsA82r57GhiYOfKUj9dq+UZd3cjTKbG"
"bLl0ZgNNLIaWCEGgTJgqk7WTUVhjRwcAN49AM-bXcAJcHIXoli9bynBUSiu1Qc7ZEy8MdoxGfqpjxWeEym55gfXINSFi1DkUWz-mJGLoT2DFCvklQYIARIOB7tIExrMJMtx+7MwzjWfU8ShQ61laYZ"
"DI0Dm6cIscWrgqqLMXlFCWqAAg1GxKRVMTUI-TUzECY9p2dFhsQuy+OjlMZM53R2b40WI2Irf4fUpMx+Ny6c5MBqGtTo-qQEDEY0bQX+To5RDaKhM08WAOsZEnIQROgMXYEgldgT3xg7CuwJkZy-XG"
"swFDhdByUY4gGTkQ0RFm14CMAnWH15Ihq1KY9DnjLjd-Jo-Bqw1TqW01D-mJZo2YdJAX7AafKc6weF2UAQzq6Nzc9JbMxVrLZhS4OUAclrrTwnIcHcMdibzQgJvO3echV3qRNmOjQ2AjtOvBz4eEHx"
"4OIlH3KZLskLwWrsmWB17+inkBqaUwKiHIMJWr+8njNrGTB7gVyyx4HhjXD0qcW0BjtxO2wPmD4wgkMSA87MME81HUet4gYbNjgSvyK8XYeMCK542wqAaL6JnxwagU+WSQF4xDoboQsXhkSREWJ+dy"
"qPYV57gWa5o-BO5YkMTQldz0BNIf9lEDpelYE7ORAMYd0pAkooLM6KT6AZvBBiAQDrs5oUYAh6OR1UCMfWYyEEG5DYbIppd5FDG7IqZmo8JvustNYpi9w4TrcfrotDg6dEhmhfwMc-Gsm2MTZn2U1+"
"bTsuhEaf1hGrS9FElKm2FJuKwOog7bkYnGchksjBC-8VGokQoGAwm4hkHcjKGyJHXRwxGaLNxkBdIYJUPZlhXaCxrpBFFizR-A4ki0CKkggB50uXYwYxIKx6oDxGo0QCjuRUyKyKkNIsvGEAWxqPKj"
"YYorQSB8xwoSOF3OWRIN7YTsWjPWHS0tKJvMwvfgMhD8URxN7iyOaKWgH9pzjKgkPIoJb5T+XwCZAPnc4TViiOOEVjTZtZRchDWCZ-bQ5EpsPJ4JFL0z2jxZI52KIkFRBrDk9-ZUIqgXE2wyhK-R4X"
"Yxs-ZHNG2yoNiJezHltXRq9IaxHJ62KSOj9vR2+NR6IJlGuJ-CCWTUmFzX8xhgmjeAhFQ3-CeI4st5-0mNLoAPbJDsoMlQ4wJrrDbqIMwGd2SajMRuYB2JoDwE7jlsJ0lEm-Oqx+b4yjUBkhR4T+Dl"
"0NL05WmdWPhXCINKaNvVEKgj1eBSM7oSNRjTIIxVBJsdIdwKcYlKESloNbjGBvZrskLkAI+0eq49OI+IDpOyHBToHuNklaXQTgRUMsao-6nOlnLXPrtvc2Hf0YtbuPLY1N7IW07HRfbsBgkOBYL8Hw"
"yvQ3mIizS-wmjOfRWRrQf4+cTQbbDgNOsl-VSJpBubli9VJXAw20STtOjBdGLzzQHt0QFxJo2UjHABVwdR38MImI9ghsiUKEVnBJVF-7jaCW0LmB51jD+k8T4CCml8nHH2ClkvkosWQGj-N-2eTSSX"
"d7FUDNX3FcWjIGNK0JSh7HIFgzeBZDKj+CUfYyikBZEx3eVm6pb629TgKmepw+tkwwbFfNaYUGyBQkxR7OP9VhLMWONqwxvSYM6bNYJY8wn+s41GmCwKlkUt4izYpjQWgYtoVWRBGOotxkcR9nbqI7"
"8yGyaQx7Cqk9z23n0Yc4HsluYXWPwWJI45TCGhskyJB-0Nl0VLBnCmJq524lXkLBjTECWACzrhS0AqEUqwrO8VH1hi8Zsh6UGVTuH8tj0WUgQTDSrP-6eOpo1soNaIdHpnO6ocyhcjG2mR3T5e7EDO"
"kM1kmE1xXCwWXh5DTk2LTKgWwclqQla+JWCwWgsiKOYMY3o5IkDu1MEzHNTLEcGnEBy0S-uMVSJp10NO73A9FYlnaYckTc0hUYfPgS+nYf1ADaDm3iaVC5Q64rPTN2E-6SDxQSVK-N8dRqLYpaf7I2"
"DjHMocr9xF1AqQnlP07ClhFeFrLnq5E8B-HS8wH79LigPwiHWhSog+D8QgVMlI-XC+jsS-BRzgSmoQUxb3EMmxI2owZHDyQ0qmSIBld1RDNIug-DYtrRtA0R-rpCBNaIjunJnEUlJUwmJzMn7c7JWl"
"FKLpEXSXP4ZBh-v9sQ15Mktu+jj1EKYUJi16zn+Qn5GU63mb1DEzIZ85BI3VJURvcVH1V1QrvEA1dmHFKKzOcXUUYnJIGWUqiClD4DIi2DU6CRp6sMQhyuteT2YEF8qCo9M8PikNGphEa2D-z+aviZ"
"00QRslUcPgg6yeipshikvxhRsS2Vc1csHv0TpuJJDrZmnI62ByTK19QkgCI7HZ8VflOqP5fj0EA0qSLiXmrp6GlCxlH9wqxmnrUEyqwVzITX+BiYbH05Eh1LsAIbPJ0-RjhEagQYBKBnOYwx7e+bFL"
"Wo3UZGjE14DQksMIAljsemAI1wPBUoTSsiG6jF8yMkkuOKTBxIfLhfBuDACAcg4bVi2XQvkd+epHAlpUhEHyeiORJ3+0S2IQ43hz1AZoMnaGKnVF-uKCPgUvDMSCTuK5BZHN2z6HHx0vrx664UsAvw"
"kqWlwHjMqlbSMsySHpT88CkrJl7a26jQLQppZYBliyPfWY4AmWpYcVElhcPhp1WoDJUL+hiVqkXNQSLYa54LFHdahrI3qTkRQKdPKwizKcthzRRsMdRJ-ymzwWDQULHoQQy2Fz+onEzpS3E84RhZvd"
"CwNmZCHjwIILutPkCP04gi0Gw4ZwX5G801PCCwmttkuEWOEkEd98k0owUhWJnE6JTxCFZw0xIGOonN0xaACGQF60m43GsCUjpJmcWBmTMCcqx-JHpdJUGXx8BTJknxDVh0FXyJ9dkqfJWbmVggrJGo"
"wVJeWtECk-hNWe3iOw2gY5AZ0roFwBj6o-vZ+LQmfpL2bEeC0iXPapAJsVAKijB7pHYoU+cdA4E+KNN1CMkSvKEkydDC1A1jmk6hMaTDDEIxSXovawDUZ07K-BHITPWdNxUiYJDPw7+3omHVrlopLq"
"DJcloFtlO5icFZoJOmCqRc4LqgywyR08DJI+nN21zkxcOw5WY0JtS9btN-XAWcD2S6xKR0MmAgR-XQ1MnBJBFPkEUITRehdamzsFx3yOjLY06QJJa9YVUoMB4sPcUrBUbqt8YcxwRVwuTbFDaVGCWb"
"6KHY0O4OkAf85XxFjoy2FwtnLjiTZMap8E2JuaT4egNraHARu0K1Y2RGp2X5MuzAhhPOJ1wkKGZdlBr1M+mxp4jKLfUjdTs2bEsMDZuagKNN-3stHYfO4INyw0T8ssy25QbmM5O4zCHF1YrlEc6aMU"
"aeCAzRmUFEjZhEnAFgw75+fSzJ5xOoJslSyV0RDdOyPVA1NoSNvc4+JgkECoA+iLl-ARe9VLi4OPx8zm+VWF51fEJisQSQNUaa1qnUpHRH+chI2zkkT5nLYbFg78ZHYpHYXMXHFQqox6rrdoCE9IHG"
"gj8nMz+ZESiJ642Ta+MQg-DY2OOfvYw3n8GKGRAx5alDk6o51qVMIAUAj0LpuBDdjuGFL5gsRlFmBkyBwjNRM0Ankp0QXMEfP36qTa9DqTlmDRaRoxreaWISoUObtrAeVNZ8lhpHYopc6odQ13Hmxv"
"vPvcGAy7wWUOcYGgTOr9eJglgiGbJVb-RbOZEcjXwhyZ5jStVjGzhbIGC4rNCV1gboEY4TvIfA4O24QsyzjMjReTjLLvxmVxnREm1RCd1YU4LPDSCrjTuhoDYJEO8k0zSEpaiQvHSn8pZd8mmshoK0"
"o9h2agrKQNRlcw7OnyfGJcBZ5L0ZFKyAAz8bQd5mKyl4OqjkEq85Z4zTZp+r4gJbruirBZ7ZIUh6+ux2HJxPH9AhEtDDmPApXXo1c+0yi3unZRiUGu6B60bWs8Os6fh8aQ4NyuvzwyRatokDXJVA47"
"GqlMNYQVqvMA4FvcR6WXPMp4AZTbPhsFhtez6LnSHg8bjSgvmcUmD2KCGHPqgH9EPQnUq01CYgmCMH-RY9EgPwWyYni0wra5pwVDhbwElFGSr+ngQ6AxkOHaxFPK7F4kYT8+UCAADc6NnLgYkbt9ha"
"QKMZGT6SPPiIFH5Sk4IsaDVP7iX-sqg-uSXrL8Aqto6HjTjYpFEo68xAoNFVwOa6Mf3GJNgb4WYUjJV3FbtfdxAKFMY9OscXkYxUCDMs9Sk3BTRKnq845zR5NMnfJwcIQvF8H6-l6O4vVo-hu9D0u-"
"oNggZR1U4Rd1QB+U49Dj2xQpkwTg0nv3VePg84wbaDhkA90flJsH0zVtm1SjT4kVuE6zYMX+94y0BUqSo3AbgnTjRwYuPlIEouqYNnjBK9B85Ub6LFdXT+bUYtg367I1Fu5qcAPO-LIO5TvQJrDIoR"
"UbZ8NcUuIXfGiqr4+NgBT6LQE4spR9JZ9Ips0LAgZojb+pgJzk-hbzhUWzWJ-2u1AcUqQvzLByd6RXiSBQqdb3cXw4xEBrbwcKMyFwOhfKD7N84PLCaVLCsCCnmCf3FJIul-kaT-JbZCv7ar0FG7uN"
"PRelw-9FuwEGcVJwPaaLkugRldJzmYsyxcGqzTk04DdmcfMaeBSin5I78ll9Slg-RUCQAlbmuE4aMyfJpS+RgiGI7KAAz8LJ3-p4sym+AJC9ET9JwLLo9GFv+py0iMGwVYDO7UY9g0FYMGtjFOh0SG"
"ySivSB8PfscTYVZqReaG0WxnDQdTfILP55kmQCT7hbq7yHMk3pWu6AJRe95rncdJu9zBbEO3J4xHzdr1Qje5BaejZxCyabcMaIfvLQRJ3js4Eg1oU7R8DmU0ZhgBFcExH+UsgKU6utzjGLS77BFnqI"
"LWlIKoLTSSuwCIEWZOfaakrslaqq21WbFKCQnWGEzukRZxgVmcjC2YGByZ7Wd1rD5L8gA8PD5Gje3hsYb8dFvQUyXK-SQVEtorY2mI5PUA63q1SyRspklNIb4s1lUFzMPOqaMJeF1MxVqv+Fhy8Uxv"
"juR4mrOo0bk0QRyKS0yfg-voj6e2okAtO3TIfK3SGUo4MCjZ-grvooTZGyvAuDIABJhmCgkMyx+gRi-EuYhcN-I4RhjjGI65Rs9GrIKkE3BnxPgtmrVeL4Ddz1RhWDI7HC94S3MtxmatrKUAgLhHaH"
"cQL5ssvQOQB2AwaFW2JrdQEvPdDtAg6eD0i0viqLvD8xzQCK1sAKKf++lp6h8-YUiKIUPsF2VHl2WHceZSYtdwHKkU6WmYCBqs3llHD04CQEUoFLsCsrXANDm1cOJYIWFeCGkd5W1F2B68+AwEnlvk"
"oa4RmOh-31Gmyz0UnhWOyvLZslvIcX0lkTq8vWJZTBZ4iOIQec5sETksc+D1NFdGn+4ltCCg-Y63e0qY6xV1bXHYZOQopJ7GJ5eEDwkHas4BKiWQyiP1YN4T9bChMU9FKAIRyxEWoUGwF6m0qo1-EF"
"KdysggcpnF4ZUAOYF+-nlQAhtcM4okwOoWS3BsdrKABiWSIoD8twgSqYef3GSgcPHkFO2pJKDdkgb8aRx02cPcruWJzcLVPiLUlG3gtKd04EgNOsgPHlsKUR00q-9vSQIOwdjTEp5kdAlg8VqkqVYO"
"fm1LdqWZYda6eCMDXZvXpiQlBUVrpOdQgkcaYpQU4phdRkbI0xmeSrsKgLSPBAQVGYCES8wbo-+XmP9xgsQh29j5pkM5wt4d4LyVAhLJPowYwZXQHaUWuLQOvmYc+u0F3O8gNKtZAbLgQ557M6+sLs"
"kx91zKIFrXMlM799Ea3FDQ0s-FqQJBxImRqkUI3mP2dWJ4CklR0D1aJKyFPxyEaRToILJa0u19CGNDhWqFc0JiiT9VVbcFFd3Q3Rja75MKgQwWzoxKzV4lk-o+kGjaA1W+ykQGwxLVNgGRcmdGV0Ys"
"KEsPlk6qYtlc0hUd5nEpNYPF5VK1Rtf4xrA5IEWa4ALoFf-BWEdjegjc7ghzUaRhCQs51PG8iotGTnVE2KNW4giJMm2E7dJU15irqgpSFnQXOSyJZLBLBDpQ7VtMAHU+7zDjJ-r1WHljLXYpGXKMvK"
"t83ZsEg27i5Nb5bt9uYWlyI5udIV4VJRG1CDTyyhjPSxMRmMAjma1WSx5FgIasUt9utxv4BXcEpct5IEEKuOEI-fxsNJToaedebiEHKDaPHlSgxr6e00cE-EQElvOqOR9Ao3NSLtMGhiqhwa41XYln"
"7HEqcp0CZJcFzuE0INQ28TWmOVp12XkRRkrMHMFEWQbdcMgSiaONZianJ3BPXNCRQRrCXVIarU0VuCVh1KRiKKobraYYIvgMyRWwZPa5jjbMIuJupSqUv9dl47DYKS1SPTNlsEvghiZNyjAVc8f3QE"
"2RIG1x9CoziAbxIz2LPDSrwUKhw1IUSnJp9UnvEI5iMUGGsEt+UNzrtEYjwUajvtoKuQ8bR-7idSpa7qcj8vgd-j0nVezyemrx1BIhQIufSinSmsQVvIAegtsBzmxn8W6rdU+TQ9RpMrycgVblG-w+"
"AWQHBLwCgF-GVKGAcmgPBJQbJhCCHCxUIYB-IZZkZjD3ILKtUC2oqb72IWiwGr8R1imV2tBNHo0kqowlTeHkfiMmGD9zLkSh2WT3zCgCGyM2BrBfDcSUM6nRrJFfFY2jPizLIVsxKhCS4kjxLRMTGr"
"ImzNQxRwqkp3c+bkTw2VWFQgMNimRGjMei4kLsEb-TcNAG+zg6MVGdnwy2CcrZOWkMUj7MmuMCZC2dbFiuIEbbFKiSuU8Z6aToeTBovMLBU8KapFRJFk74pGpdYdGNuFwQ+22wYGqerhMiJ8NAvyUu"
"wB22EJRpiU1nIF1cmVjsKBSLRQo8MrE4whllxfjICOw02TdXTY+IK-Z16ABKDQ3+yncNvF-iOzK5bBYxcVkwATWmNECk+HENQsBwXx8cs1SUf4mtrjrxEoLHro1uR5s1wuPXbDnWmhIhA8bmTaKXiv"
"Q0xhEWupzNqwDW9iOWYiKTPEpoAAmLglUaicALUWcT59ENFqNFRIcHmopuweHTs2YSEUoVMruUF44DEo79FxHtKlMKZ4yn28MAhDQMMyG7T8qFzR2h-8Ddw430kTjW1IUjwzn0uGA5lMQ0okxi+ZqH"
"iypcTxOkSO4+PkNWBD1-+38aMEIGOcghcd8hlnmE2PjU+wqVhX47DKh8F4cScpaqEx+UiIkY8jE-5OoGMW6WIGHJTP4zHVlqn4aQzjymFVLikVMHPRpXAHnH4IIUE9it3x+hxME+JrsWFP7f7K+9bh"
"4Hq38PUYwT9i0XBM1AuizQC6OUEWZ6AW4kQasNTzixYB9h+HljGYhpZ6ng6s9ALArvRHu0uXl4m-PTPD+2Nn0HC8EKsv6kVYfypY0YBBqVHZAeWlewitSNLoZOLPhwSwALeqMFDNc8-h9s0MkhdC+Q"
"UmNGJnd3YcLOgUmAV7mvMP4+4eTel6rxoEtvnNG8kev6+7NAUOVBYm4qA45Xfz+XwWkS+Q6FlpIr7dWZKI5difHjdJFDJ7PGOzAXC5KAjNPEGnLY5hBgos9iU7YBNd6FkHK8SHo47eCp8QUXrofl+2"
"5iR0jZQIGjlfBAAzfyf+Tp+BR7noENvpjmuBJISGME1UgG8J6IcszDSmvHJLLUKbX1OIew+KsWeQH8Dbc+itB+c4re8EoVs3OTUDd1z4TYv7i1WNsuBjIibP8WewGlFiVXt+k00Tv7j4LJCxAOtlO9"
"6jU0JP0laDcwxqLNQztgNB0Ov9hXrwO4NTi-tfmAvoSyx05WkUDx9krEAC22Wi1NH8id9VxHUHSA4LUYvbWw4bsrcNghQC27sV2KN8vAcj7ZsXH9d5FUHg90V+UDfyfOjsHIG9h1ZljRpZkhBNFv+A"
"wtzHd9wPCMi5fWdu0wSFGJYbZJDq7cXFAl4wC8iq2boN7H4WcqSU3pNmfqcMnOLE+ht0yAcMXeBxJ2Rw7XZML4TZIN-BSASILyku0HV1-3VFA5fwcOxLM5bkceRXU3GLmkVKmQKySN2PeAWtAj8TLg"
"eD1A92uHqMwgPRSc6hAHk7nV1DkLMchHLA3Yai5YKE5OM25tQg936EJYqpuRXLC+8Nk15rpraejEauBxwpErRZX6-dsoXlQKDSCB31Ak-9teqYt1QTcidljlsh5oYsMUbabpuIacAHOQkICNR5yLET"
"cG47efhs-AiKSnCKi84i4PHb4br0IF5divhGgL47EKhctz7iwYEueC7xJy4sey7RFqjYSjCAqPW3+1koGb5arhrINZC4QKKRkIhRrL3MPjbuSDbGjF1PD0JXn8gt5ehPIw+to9yIKnIlUnVywAUkiN"
"cXwcg5n6OCh2Cw4b1EQsZHfQFybQwP-qt5bMl28pHa-PdXpUVNfh6bKXLAM8UIwjpmBy6X7lD+x3pGvc2X89g8JjV5NC9mMZHvMvpLhRcsg+hYgDEdFVBYgwMAx8dTm6t7ZAkc+Q3Z+LK0eDfykdXB"
"UHCokY5tJDiSAZI-ZU-RA7DQuJ19SFsbYJAV4cdvE3K1K+BxOLmKlX6nPsGkALBbu8EpdoifazJuI38E+j3GslJmHn5htAgInMqk6gOQQVn+kO15E4ZRFpl4TKixj8tu2KgQNE3bKCGOObG2k6Bcf7"
"itnZDgYqVhx7Q4JqQs8uyoCRmRy66u3AdCQLONO86eYWcyNtdFFjnp2FOQrXw1QweTTAmrUGt6UbPpX4GOhVPpApwMbl6hcRhqhfiJP-HV3GFLcyM+yWM5jHpW18BMKClYFblK3OK1KqVU0BnmJuRz"
"cenOv3Fzi0LUA9WU2fF7HZT6m3SNoluFEtFGZym5yRzsxLi6d69KgYfXlCCLkuStp+TnSaF+ulhMZXytTQwp8FIrhQKEGJKcT1NgDlKXaUJxSEEMTnYxPgkZuZTGqa+wDYKoiu9deAtUphi20WyH0z"
"K4bf5mY18GRUDUFkHfQttFodVB7J0i7R1cjEAGEPrsSlx73mjFJwFx2SXiyyyJnmLBphVf7i-lcFpanQ0wXmtMdohc15OL7e-lpO7UQyw+x07FrgWut5m45gyac+ngo1kAk6uTM2t1odoUIV1MZIuQ"
"YalDfg+QFRuYv4p1EDfJP7iM-g4jdoRto2DZy61k2cUe1i09lFejEaq07PHisafGITezQmkoK8afj67FLeBuDFLTvKbjcW6C37CTO8EhbrOVD47VQvzlkKkDFdsySSqydRLRdGyHS-6CI0OOtaAgmH"
"DhSfKXAy+j3bAFQOg84qt5fk2W1CVHNYmR1DbnQ7UOntVHXyGqtWziLC8HsYEEp2lI8ZcMeepKbM9nfQaMgx3ANyIBkxXF92EtKD6TLK44wpInCAM+CxpBXPBbIku0NXadnwjCGETM0dQk-9NcTOS6"
"eYoIcjyW2YQMTzPowYCKa+Q9wMMblTqqcgUBRouUSsljzy+yXNlrowCRrD1jMAqgBfDDc5wVN5fmMYHPMcWPMSLPj5reRiQW+Nnn9vFK9FNvPw-BaTQZkvo7OC1FclWBSbBJiiIrIuxBfVyUJx+VOf"
"H4ThMEYQ1HgQv73GYXrK42410MJxaqB9XXIoA9NQIjCEQaM9mNJSWQgylRhckaK+HwcZI28cmqniAdLFpPgYFlkyWhtZuwRT6dKVVWy6ux5oLqSGwS-CZ3LSucNc1xTHJg+Gc9yQIVCFfqQDZodB0u"
"C31PCqy9HFi3KPgrI3S9SB8sjk5jmlClmyqOQzgvE4AvH3m8KDzswllMvxHDryThZGpUn+Ny0IV5S2kM0jq7gQI6F7cAKI8Mthu8CKdMMuisLnKld38gjJAQ1ZJlcUAIIOpQkNN8SuBfZItndwhTmC"
"cFrBYZ1p8DKHiQlFhZMGZCXfv45wxE5yEQupNeFs2WonBYBP4xWgmQSK2qFV2JbOV1XAjjDaMt4awt6pf9FaZoxw2mzeFsA-NsNbZEFBAVbjc583ganmTVLq-xiSFZkPVTLLYxSYH+HtkoBTGaYyI5"
"4G41RI+6APCMI+2yBLyRLxFuh8Zwq4XEcqFPjK3J7UC66gNhhQ5DPIKlrz+urgqfvjuQWfXqNJQ5OsNBNwczw4M488KA7In+KMdefY3YLdJq4OSS2X39bJ58m9-mtRmQ5RmrGoq7PORlxmrSP+3nYm"
"zwuZwRdVaHHoREXBsLiNeW4Azv2HX997-ynsH5P+BExeffpNa5s+gU9z2j8Xw9TEPXWL4vNeFjZo8xT+0+wgEkuiN47K6aPVv83hBHVYivCIUuBhrhqzGfvf9x-heKhOjrZqhcCjpX9kzvjH3karkO"
"fvN1j4WkkcQ0e-5WM9W353Gl8eWs8NNr454Pty9s30vdRWBbKr4wnB4wSmUOjDjYXBMdxjLgP+4m-R-5gE-3HSxm48XGQwltQDiv9xeI452zR2LH8GS+90rIf3v2G2DCGwKemF1AjGl+lP+X-gu2+F"
"vdQvsmEYPJhbEEb18FowYY-KOqs8l8tDi7W8hh-gP3dkpVYSPf5nsM2xwwOtdOJj+m68Pb7Pf3PChaJcvTgQF-l+NX8sSP0XG5KUo06V1PripBQnu9Q-BX3LH7kUW-H5v23w+p9PiJIUC8a4jdapBY"
"tHJwbpkQDR36FVrOotJoEH1ticTuxhR2ngIAheoRGEUHQtq3OASfScyumFUDKOZSiPy+NF4zSyoaBlGnxSPOp2YEoDljKIll972HtE5EqQw+xCbhUJJpAImqyob+KEfEhCqk2JzR+rYztfkWGC5Wgi"
"QcBPRPk4fksYTsiAeJlR3finNbpFZgqK3sn6ZSMepHvHg0TZBzqvhMAY0g7q8yiAVctrbB8dpkxZCyrOY7K1S36FTsfNo1BkFTNcmp2QYCfl8vrsDifP-Fd150GRkAC+pEONwPhKL4VIUTZTeLU1WN"
"DRBcj87y9FSLuUBRFSBWMeYRIt433PBaVy+A0exxcVwJotNR7SOPYfEEgXfLqzdqLeFDrV5RuGpgLTwzqzex4YALqQIUwKgZyCkK1xkzA9KisAbdSlxmez0d3Tg02gFIm95p0rmAqlpMwryzpXabBt"
"jYxHEZkjUkWLQplKqWhctFRyGjgESwyHSwnXSu5dDIGYtT2jbN+Dp0rTvFLG9NoztEAgeoV8a3QW2aKcbFxNOnLa7XBAA9FwQzEFttyicP9ksy2nMSzdgd9lpAqMHQ8fHUEsgRCmeGRmRUYbLd7fgv"
"vHvIRWvR946lE5SFzxQQznjnXXQMIUMoU2BwwSVlNHRu61LXYmQUoXLTjAjociEjsM0htan1U6d7FaugUxgEeqgYTaDBjDDCEp8HmPNExaEdrodKjuBRalYiOeSScro+F97lQoDOLwelwBvc2muMw0"
"rymMg8VSjX8MDvP5jQwdiEwuzHugVFR9M2Lu+bnZc7BH+yuhYFREtwmPYjdoobh7HUQLL-N1zVYOrNOlclHyErn+gOod-cTeE83yfw-+z679Lrm-GdEN-S-ZaPJq4M-q-JVM0tAoRCoOgfwEgldXtd"
"HV7-DYAqx4q+d9PCTCZEeDe+xugcXciqgf1fXey4le6d0oa5qf0gO7Dyw8QvGQAM-XfS+sWq+ctZCCThtTMw7FmJ-UINLaznZxOylO9h2GR9B9xW3H9MqtdYzXF6LyzNpF9TQ6m-dG-jIm2nxOJKFn"
"z0k41EtCFPT9MpwMaMpjQ6SobulM-zXQ5gl+v931mp1nu5NWNuOtDYHDgZ28WKs5LEi-tczo08C4-LvptI-k3msoYndSd3kS+lhZmklQcIHKvJuCyXNuowHngJGY6H4x0segni-7TwP4JqDg4Rs+Ve"
"fwLFHO2tfwl42IFgKlo29+ulMfzinIfb-hOL2mJn5EqiqAZvYQZ5PoxURWeeAlCMcD+SkZ14qxeUq8E4KLT6WBspHauxZz0dBx1AY9JO7HYAX4-q-DVuUZmq-qpReLqGOJH-cVD7b8WZUPw9wawSKF"
"vpPYazkPCZlHQwG6qLMg4b8X8pYMZfR4UTMnwvwP3mj5KEVfGfTxGEtH9x7LIYzIoG1cz89BrSsfJSLiEv8OctU7LLnGu-ZTNDFg2Y83KId030WdVDc6VJTau+a7OC8--t-4JEbgWkP817Pr9RfzxT"
"cqT9rxiNZAok61jtDElz+4tKBGGD6iTGwzjB2JzpqjGN6+Lc3cjP2cWwvXxnLXgpPWZLSzbKaDEXmscPhvMPznjdxhEVZZ3JYyB6WiwDV8B0z8herkwDq8HL+N-F+SthyF8nt+y9v1iMr5PGUPKGlz"
"ZwDA-q7z9bEQyHgyjkI2TEmtJpjIVI1Dvu-w1A-BJvqJjpdXOUZbf7DX-SsAO-yfzgkWsOZ8P+7kkQGStc4b+eofE5jN-YbXfaP9phLe3pRtxXBVznJt9XAymiUNZF4oDrU3LmyJHGzyz9ZXfScbgw"
"rwFehP0Pq-7f6+tZUVcfR6XL8Lw7CK0mU28QCx5jgL7jn5O2yNtE7DyOzAqRwmPlX1EticBMf1ui8biuijfESMhZ8DgfynL7q3QKSO408VxCYezGbN5nG3YHnd1nyF1v4+TmAQqo2hy0n-c+dzOjml"
"XPBopjPL+YeUlRF0Kmi-gPhsnZTWZfO5Xe89IRilB5plqvhWFfvMVlQWh2r9hcvHjSTlv4b8jbx+qI-8lJYBLarPtFACEYPZMZq5P9fhTpov7PW8zgYcvvq8a7b6MsykvlkFj7L6icZuu2kG89spfd"
"9pgNksHXrwPf3Gbx8MnlLob6ZJ1PDQMt-uJPM-hoqe9xr99+V3EiwsbnI383XM1kJYBRIRNgr7vVaiiQdjhTomk2ciq2-hPQvJ-cephXTxD+k3ls8j+4gajj9LuL1eN8WInMHjV-Gcg0uze2nDrzWB"
"+q8v-mZWU4-hePfrYGRosAoPxMqY9TTdFgbN7+98b+YqmUnwLAPPXuTVpITagAyHz-8B-tfS53+8qMW+usqEJPPBfRf3fwYEJ+Bic7ch+rlAGFaP5l2-L5rsoRv-Y3N1lKlGkuh8P6Kcd2wCBadwXq"
"cOyr5erzSHUPSHCD0tbNMiBo2kQCib3KbnGwzQLrYNOEtgKlkt4Ql0vvRhM8jvF1A1HwWLy+UieixE6ypO5iKCdQi3FVCp3WbWzi1QLcMpsdCEV8JEQDZJSCLQycovpkUNZO95TQf+8QVh2xUAB5th"
"8k80iwHFsRK6YRG24FI6WFuBsTt-L48mdBc2GWgWcMkgIwRzOZ0eYGAA9otiJdPmG7ySip1apcp0MDt4kM+iCBIrvbovBPFeFNslyS79nSGQxsXgHn8VFe8rFZWf+8dAtyB9jillwwPygWwwzWuKzC"
"XU+vSoO4ltVS4cfyoCpOgB94jAfENw871yT0kyR-kFJcLiQUwi5zgEniUG62UzocsNObXy9uOwMAG5h2B8kg4yhJjmhxsmE+2dVQBd4AIDQ6DVNkclzbZNgqUiu5xWGmkfT0D7-j5+y7tW9wdK7idD"
"y+wx0zUzD4mUdHsn9x8Gw8SvH8njbqWYlDmdnewlvpq308cX-Gyu+oV+jOaobhzbKZDJ5cXY8I-I7U5ypXhOMF6fgTyPEYN8xHFYXUGFA-G5GgMBF-SbMuZDmvPbV1nfrrt33P8-oBvV1hdLhKMJ6-"
"FzjXcx+KzpVYdmWrHsZv1Vv-Xf6be4PgOwPqkAI0kNCWNjjfl-jedxSl-w+mfktY+01tIVSD23i2xpRFZ9z1vhOjn3xKS-xfKgWzmwjC6YMdPgzxfVN70RhXZTsddfjOlpwsq4lHp1BreZTjrI-jH9"
"mJbbvPl7DO1JQ7SMUmgHPblGJfAzhg0qpWdd3FbkUD-j5REUlHj+Pa+r4OzSMS+dquP1u9i7xg8F9BGR7R04O-Vc6h0WDwWNrpHT+Zm7aoAxeQXpY+o6kvC3z13BhcEVPI+-xMx2zI2tpLDggTc9YY"
"YGja2FYuK8rxmA+wyFE3-Qgw0-p9duHzEyduYiDcaazrug-28rmdIjf8QYSAkkedRy-kv9xSRvnyC-GRfXl3wc+in4mjBxVDpQuf0cn-Rd1Wa7k2vmEXhf6TfXu73qHGGvPQcbp0tMos2FXgp6LYyf"
"+6-3H3GGyrgamqQAi2vboOY1UZwQo-Ubezw0j-uI9R+BesHRu+5NqJk6GUX4HgZR-cV3O7mFOABEpv-W86hUazv5fYK5iZIBnPGHemqKm4gxvISIw+egkyw9V9z+e2v1e5bKt9thMuaJjoOJm9s-C4"
"Z+rzH2EVqa4uf1UhaWyzPwp-LuFjSvPPU6Xs4f33pf5me5i80GL+CnttflvK0ue8Ptw57fPrbqLbGJx3GftLmB96+a10OeBJTScKccYONflsFRx7afz8d8fycmwvkC6yC6r4X6nBQCUHomp3X0v6f1"
"-+3oh9J-Bg5wJGPHoocv0RG8nxyvV4wDYoWemgx47oAknF0qt2MtW5-f3MwnHz-5HFzPI5r2H27yF-RtQVoL1cXX9ELcEZPE-oeEGSL8b-tonkf67G+giUQvzHRgZnbqpbtFbytnkDX-ce8z-vtDsY"
"AALX7OTnWWFLdx8n+afooniunmLpMJHgbMsDUOa7s0Jf6mHTK0bew5Wo-ES8Wl4wpxcXamZz-He8qvtdN1lXiqZHv5Dw381q-zWxw6HOn9x5G7y82-tPyud5OFsz8MURWZnPQwIAQ2H9LhZVovE+rg"
"c7e4jE0vVYXC7Od13x3HtjwCBXsfE8f-n7isT4t+3YSGFGuIrMY24LiTdrcziLaRbb3+LA0fEvg-8VPUjSDmVeNx+ncNcBE8Ieg97iGAYBr8l6ZH2oimvFEJrRG0d4HPLWaXoKYk-fQ+ywsuOI4JYe"
"IPUBFw1XDkrbYD-O+3-zOFzPYQ02iDIdR0g6PR9SVZ81MPpMOVmU1LPrpZe59Fx4+q2nkyttlgJ0nMblIcRXzEsNStVr-sD62iGupxNCpY+SWYfwlHYtD8PiJayC49zSQGWYwpOlUC5+zFkYga0omH"
"kpZe2skgBWHmHtNh5nkUf9J3jCy2RpM48zSzDluaySzXI0mcfcRLB1jDgkAKfxV0cGhEfxcKA-J0Xqa-CxO31fwuLDhKoTEDkjeukFPGrMu-xV-iK6aDlxsf9xZs1T-AcFZjJUIhMP+njNVPuYxdhQ"
"jYW+e20x-mILy-0AuMsQgZH-TZG9QEeJxbusv-KzAvyn+vqtrYCscV7KwHvmJEprUQC4NBIM4vevocF+hng9AF7T-lqzn4PF7mGRTYZylcBlKfsONOipdYWbUGGZiCbpmvkLZ5Cqigcm5aBwZyQeGz"
"OuCMN4OySZ1MlB177w2GwkW1UuD05epfkarWVm-qRIZTFGELYDMNHfKfCyl6Ex-+yxwg9-UfD6E8ASoF8ww6y-qYD5CKPeXDBG-rPs-paKgq1ngOo+AxeD0mWcFiL7Hfr++uVYXOkhblbO2o54D-kZ"
"T+MuwAL9AcBe8J01--hqSOjgh4Dl79H1d3pIa9ZGPhUNMvmqD-b42kxU9g93+QgCNN2mQl8UDggIGCLrqCpqfucTgqw2XfS2IDuYPQ9zsqU9OI7Xz2VRc3n5L81GvxMcG0DtOUlauzgwpFZlv-0luR"
"x41fCpKSIPz-NjcVxcFJ5MH461is5NNb4R1fyuJnpPFdfT9Rxwlaj2UgMlHqijlFlz6LRnXTiA+h+smMhl53rfM-ACuYU0eK-5btYkUt2l6rLQpJQqe-DfEwEtsq27y4tNrONOGnaGAQkRV5jkKj+z"
"tvv9cKtLaTZGghBiLbyEuSfO8X-iqvl93HoDlM58Z8pVTWtFJ+k3+AssbdMXecF3sZuA3OIdY7mK3Lxt5C8aW4t-b3xshOz-L+ZfNf2sjFiJrMWEh8-mcLDARbAv5jiuptvO86afW-1UCvMTQT+shg"
"MsZGog8WQDFLo-57HcpL3kp9Fg4YgLiih2OT7+Bf3HD4GlVB3O301VTUdC4D-LR7yV+d7H+e0EanI6NzH7eh+--OXDGS+TWCIFAA+2mQhh3BcvpMSdn-Cf7S+-G6Dyg743c185mSnV8J4X5uDXGmoF"
"BrUjEGpvn0sne64dP0jI1vwMZF4T6vWQUGEqHFFLf4KVpVp6TQRCOj36+GTH1EmX6nhK2oNUOjpFDtC-Vx1eVg+tkRcTud-hTQarIP0VgoRnz9TEE+WiH9XB1eblkllNRzb5K1wKhE4R8tEElcpccz"
"UL-P9VCfdpLOkDL53osK-LZKBIrjXhlzvYVNhhOw8Vm5p38RShEAHJKQ6WTYff85QAvQTsffsJnua-WYqumNPgLAQwuvt5KBKgJbYKsAosU3k9yWJniONzUpT0KkD3GTGww3wVRZS+Jn4ovq005qU+"
"q-nKR33Q57QSlzMLX9jJvP-hbG6tcNJiFbC-6XJ+MhctWuB6qDQ4KlO7y356j+xTW87OAJ7d8hIakdTNqteX1246xbr8H7qdRKY-NebX3oJEiwqTlqjwHvM1h-uuK1IQjJuep-n-Q8nTkshiKW36TY"
"cR38JosGfZ8HMHGLxDi+NiXS6S3hamT90axwxfnNRHcySi3wOKs6ejfxsUEE4swfS5rtOs1Uj9BGThl0GHxXx+NR1J8d8HhUsbaJhwBvPG2jioPhcBWzobfMW9twMvJYP6uI0fNKHwNwxzgcFxNf-i"
"9EIVAMUI0oWPaJikRgqhIMeTq9IG6sJy8yEOXTQhIRf+Qg-E04rdw5e-uMdhgKmfjRB-cX4YOsth+SOoDgG6v82BAvvo34rc5CZCk2ykiFwepKS6blxUC7Ey15+PgX0HrsaoU7S2YpJHa8YrYZWoDd"
"1rH3W+xDs-U2qs+qzZMOeaAwA9HwxGIrEg-H6jBdHN4Bh+f1fNGAjSuN1b5fuhWBmuGp51xWB-E7SiHI8tYjAKeJjMi77BFejkPv-7OOM-wGciE6KWlwGIOicMXlLwtljIgbS+SH7CyIC7KxucUUaq"
"aCOa6VWTquigXU6d+NsfqJcxEDSPATpFurjqEklsos4D-Yf4PJ5LbEdygbKprQ5kMtKeC9C99AF+Ev63NSYpVoGDlZPImBK91iqAdZ-CRV6Zr59fpe9KOgT+EgAohOv9xaUtmtri-gSVVUucQ3UCg0"
"4+j9nSJyJrH8VI-e-Jw6Rnid32j+a-N8lVIW+cHThVD0Q+q7IP5lzOKW+9DaFJOr4WeGdtRsPAIpRotAXlX5u94LcPUyDoKOSUnwvB-Rw7ccEvDe1pHP2aTfmohifNbE5n+u42MWubPu7KFOln9xgi"
"Cc+C4PoE4W+Ydl7yTf3H9P-qYFiO3Hdj5ZLS9aJQNv4y+ztTkvR5vL306luB-2sWrd0Z-hRMMM9Pms+eRcxh5Wwz4FCEmih-MfBxPG47e57IvFYDPyZacIP9pgbfQDyweZmOmiM-HtE-K5a7hE0fgJ"
"SwPcJ0D8Z4+UQNX-DRTm-3G8kYSeV2DW-jySAJXXaG447a6Vw32OirUA-uJOYL4VoBBK3JQYAV1OT+oQeTttJWynN91kolmJBa9wRsWhsfQpngMksiCzbyJi-Y-7jxttUVfyJ-OiSwwRal75-Fet3f"
"GrHxwkrqMV-3E4B8BQhkaDqNBr7D1JBiJvFOdnny+JlJr+v-yv+3h-Gc6fn-E1a0xwAjiQgyNqTq75uf7zjJdAzdIUAD5GPiSYEGV8bI3Q+wi4f+m4-LqKm6ew-3GHFd-OH4EMf2MSp3S1hBBGo3Ll"
"eDgWGEONZDnwsdu-nPFZ5MTPb0sfbHy3CCOApfQ55Xjeo4wwnENWaCPK0EjMHZw1wIgmVwFPRZb9xFHL7WVEpc6XaWW2rMEnPNX1pd1nRLr+y-gsVKhgmT00ol8JJXEQemRRs1n3+AFHZbjRQAIBr5"
"9FC4BCAUaUVoJxZlncJrLWreA1VLReVhP1kPFmiFka89N4d8FRpsGGqp2tymi8cEI1ytQLqWdLXYCJKIUFv1emSQ1ErWlqsTxU6B1yQXOEE0Fmn3U-vY9E0TCyLiIwdKOJt5qiE0LlhZOYw-sjBhcX"
"VJKtFYF0cSgp1Ec03waRCeRQDfiBJFqjQYyFy0FZzGb5KEeSrMQ46CqDpminS4paUHMoX8LpKrKgYQErFKfGQOQ1Je56wdT1BqcJSItZUTmg0hhDfwWIoBuhRXn51qY1H5A+K8rF3XzGdRSJTY5UVF"
"Z+qo12Kuyj6e5+Qw6QvpaO-S4zLV91MkOj+VkUkBC+chNUIRUTbShdmfzkxEz+HDsP-uJAiZeE-29LdApvGzYjjQcYjcbjYiDmQa8rLXtI1PfUBaBQovPn3CUjT0Fe0OmjvzkQSEr+ViJa0jYUvtYo"
"shKYW8OYFw0Fg4yx99Vajw0+Vk4mt+lovF6WPnrRGraB8tB+OpMZxw7L3EuiHsYYhoeeKfnKoi7ixPwqCrBaVR2qqpMWQybuMMCaEK81X8-O3kSQWxaRFwd8BdR1ed3hEVrCvmtQTCslgT-koBTCwa"
"3y1EnE4LuJIBmb5bMKZDfjoLPQBTXxRX1cV8zuMiBCKEiRzDWikmroADLH313xWXwqTGhUMjvdzVEPScED3FAK6QWj135f3uHyVbr5rEaDWY4DD5nIQUY0dbOl1wpm1-3Gnztvk8TzVLPA2GltYTYM"
"GlQUJBTqWoKGMwMfOhBngrG5+Gg2+wdTEpkPkicUgvb46akNtP2lTGJLxMCUJedljOdHgH9PLjXBw2OAxgBTn8JX29VzMLfZFDt1Mztjw+l7QXuPXwSVn81Gd3ZD1WzFnKMbNugqooLzB6xe5pCXH9"
"BaMfWzOa03PIATYeSxAZ00HyscE2W2yt9GPk6Qa7GsMaDIQWBLwXg4AiXyfh524IeJniKBRve58bIpudtRYPjBShT1Jnc78fP2H5qKSlfIvefq4arG7agyF3BIErnhm-a3qMdLDeYG3TQK1wzjMDIQ"
"FBfP6O5+JogxI4zgar-ccJdwyZj2M+b5k9najOx1rdUEuMIYW1-i+B8Lguku8PHxQhpJuk01KGydB+-m6QIwk+k7GbkKtkdLn+s-28K-C4qzh82Mx7wEgrk9ISRz4T5O6kK+z-2dBpKLCTANI9m2Xa"
"z9fNaUJRltDSsrNi8rymQgcoZCEcbYG22-VDHtdfFxMCbXMPfcVPIjA5LV1gn3NqGxCGQvObpNbPzkdz9hKon6TpsBYDKMwDKOGpIgpTGH2lvbUS9mDDyVXRZ51lzJDoBMyjS4wmoZUHo+n9MM-ZRX"
"DAQgI3rWX8dEi8r7qOq7qH6igh28i0x3c2y7gJ2HAD7aLvT1mHqKAirUf4nFTNHjyZ-b2mI0CVmaKWTaeNDisTKlVrxf+w4PLafCAqvgh7YWXR09fdd7F4PXww5tQd6DZRxnbVqJ7+YisRU1zn7wRJ"
"dt4P1EIAwPM-zXiKuMHT1NQWf4RJybzciYYlXH1cxIHUPSQIgZfdYWm0YkavF0fRpETGxMX9dnqXCS36inKLK8iEZrOph4x++4HJpI4Dn5njJjC5fxY9gaCpnZfRxPeCzgIWIEEMs4cDXcVxueyAf4"
"nl1TgU9CDgjHM7-uL7xGH2qYvGh2kBdKNG2F7ERaU5SOL5S3Fri9nq2qiDqOP045Cq3ruhtUZgA-Z0X+4lQWBhVKJXR+jEzaj8dHzL6Xs8RFySQoYXtXmrCAVBxMIvt7Gvup8gq333L8LXofWLyYtf"
"0x+-uJk-BsLep85Gf4W4o62cFYkJWRJ8FkVrjNHFT8ikQvn4uB4EGAfAfG6ZYUoJZSh6iQup7iaGc5YiQbASM7ydW9XHGk9JtN6Sp4JNd4qhFhLcTp1BkNS+IiMIw+-gygh+QhHR+D8-nA2va2MK6e"
"pQStq50QB04EaR-PzRM+hiofhFxJqePoAIwYuhNSfJemhAJ6qiwfNw-G-5WCmUVcjoBA0yikBSjgFTVYW76u7Rv6yNQ6wWktlZV4OL-wkX+ltLCuCtb1Pmdf0VdV19cJJyCwAMO3pmLh389a81OScj"
"s1L-rdoFRP0UHck7y98loLD3VMM+7-k9Cp8ZHbVGx6I4YgAWFkfmKg8zWPXFlioieKtdZ0i0yzj9EmBiammH6Z-V3XAzI-P3obSWwctujDLQ6lSqy3WAMstF4NIP0W1uLmcFF0GnhxR44GDsTfUSCH"
"qqKmZuNW0Bbw8hgLPlZlvo+kwUBBLrCZhsK1iZhKQ1UMELl6thorDm7DSpLRUv7TNzf5nRDWlQsYJ-tIvGI-SFAQSR1z4o9lhKtxU5XbCaZytlCOQB8LPiqB4yiUtioqPZR9H-n5CbbWeQsZWSbVRA"
"eAxLJ0koK5qUruQgqUUpLM78FuocMBUFbYsxZ24+wtcN9jdVFnB6Grr+8HkNFjQSdfzV-hCa-mLUch8sXWWPhlJwWU0AlY1+i1-CUcMQIygvTwXAyzOQLT7q+9Vl9fCrHjL3a1YSO5KPiRDED2KSMV"
"OxShi8Y89jJ0L0d3c7UFcbqgzYxgmJWUmhH2ljNz+Oym5O6cXpqwutt1xO-DRWVHINTGEPyVraIRqNxFABAb2GAoFoJxdbLyVvv7897BIyT7SMidAWfvJVP09uUJrJuKpfn-zlLAK2FupWjmg-ioc+"
"NlOXiIDEF-CAVGVDExYwZPOA0BhVCDjVBYhGb1lu8NXsdQVEyZ6+7isoVE5FDzTMUiHqaQDINAYhxLb4CdiDcdnwqnG6yEA13OJQneMhnV3OErjDGychBjOMlIwjrCkirOYmuXd7FmdrnKHXiMU+om"
"Aab-g+Uh4qFG+z0CVgDi3gLsvCwVKxo7n4+7fa+V0f+3uMdJ5mKCSvRY2KHbtGFwqBx8rXdNEoE3gp7HmA6GL4NrqBXjyAgaE9QQ9z-+nZ7agB3KlqBCQP-ZyhkXbPoHYn5-e-LpYljNbjkxhzNXIG"
"LwLDUO77CnWtR5UvgW3+-WfcsJmCzcbEUiwF-69DAe5uf+t-w92TF0tLGUY5BxdCBQZiKB7VFh7KmEh8Tg42J2bRcSivSuVpG6bVvzcZ--z5T6cftXT+jr4z8eFIveGUYuSi5Gi8nW6bKRblRcqrWE"
"0Jr4CsGcjRYTTByhKBA+hupeMHSNTgevjbNGAcyFFFl6XAeAaloVTME8x0cywyXB-N--9j-wMRGDFv4fnqpTyYETrDjAhEoAtrhcZWzPhyZe3zHLqkkHJjHfU0XgKKWi5XFufxpbNf-4F5r8EwqFxX"
"Q4VEdve5mzZlcc-S+BC4Jq0yLPMBTo2mB09Wkt8UrTbHhad1A3MRxHnXBqyJpWcC6WD5K9AiVWpRldvnznr4Ys2l5tLvN7EE8qc8uzEZFvEEIc-bkC5ZSAMNBgxDKFFTtc7eWdebz--MsjsAYs0k+x"
"q-+LhRMM5C--5NHBnZ3BYEhkRJVmeU8LFWdrBWf1fqrxelabOAR0-pUxIjK4vDPPOivDqMap1quvsiBQSIB8qffm8xGR9LAX+8VP1aSX8STqpltaZADs+V6mEeAIYVxkVCvyQcRLx4RHiyl+2JNJHi"
"TWDkP+FxzMYAgxPZ4Xb7a0jly-BuNHLhH8Lc7prESqmcC7h9H4W5g5Uap9bqaAdGw+HB1CFyPRCz-JrOp9XLs9zQ5kRJcq-AN4I1KF6tF7lkACJ5PXuKybP9Hx-uSG-h0cu0pwchOxUGpALadzerRH"
"JGV8nrbNcvfj4qiYnyD9CkaN-M480zqRg+Zthk-SwYihexT0f+LFakcSPoU+-ZUZWZ05pn+HAQ52u4fs2T0X2bxhBle3wLwaug+vgjPiwuzD9KVzZuNDnrQ-kVMCihZ2ycUbl+LylBQoTkDzOeG-59"
"jkNk62er-P4YksZMZ8q9-p0NiThZsNO8f4f3f2vz4T8PxYGNpR2BvyzXUT2p9P7dKAWVj+H0X-Kjh2-ikPAMoY3HH2tPTqN37F64wpuDw7lPA5XKhrc9iT6iPoubL-f-va-O4Xm51EfvRQkeMAwoTz"
"qD+nVMdt83KoThZXk6flf8ic9yN3tXVUIDsCsRw7k8v0v-Nw-MB0X8XBh4JLCGWKrcf+l2MTw6EftTE7Gyf-0cC-ocTOwyB+hBuRHP+Q+va4ePj-Gn3MdBepz0iBh50ih4dL2MjlOB-H5y-2fmFW5z"
"LfB4tBp8La9fnpL70rrclzLHw6u-JjG1HfyE7uCp0WonokMm7A1TsOmBaHzBGre3HJH4vB-lVDs0yzvTyEb+xXYO7L3Iw-lZbY5kIgqoWeyvPu8OUPY8Jy8r--iQSG6IJIPG0HlyB5rG5KudEURKTo"
"6-BYGhp6ClOKZG18Z1sC7HHW3hJNN8DeLBVsfHuGncPHILwcbR1vQhQ2bAdpm6vx8a8nKGv1muiQJFIYumdE0zOyZzE1UtOovCKkVDQkD1Uwdern6pOCeuq4oeCKoaSTGyWGxEjrUjoAMTDMfxGtxM"
"I-gimyIFNORBlYBbZ6xT6PAQAv8LW0UKL7KsHa4i7CUp1LDH2YyCvwPTlchOa35nHUHra2encr2nE0bkO0lJdDrCyxtic1eLjzaRjCKZmZyxJ5FJRaILm3ss+wNThemJ3jZ2TD5MGSP7-GBNWjinc2"
"0v3VIk9pElguDVcZ71FTF4kjiIiJGrwdfZhk0kcWxuSjIwFXiH1U1ykTMpc4h4g3cgxi0C3NQ8HcTA7rT-0NqAHxJr+em45kJ6yPgQ63Tdm5di5vbpZjjf1JrOkaKlYxL6Fz9B6ElrzphxyoIHM6ZY"
"K8DLWdUOqchOH4rQ8bnbKj-93e5yOr2VGdVF4Gwl0yGYnMNQC1AwlqvA-OvI85-jRFY5QqSSNA2q4H-50KyJL0lQDnoJQwXnl4w0AlRpZAGHqQcjw7k-4lZRA9m-FXX--W4HJw-pQ+-xNYVYQcgUgs"
"SKogZ0VeQL+xYH3PVxviSjmxe9GZRGy4OLdUfPw3yq3o8LBJ-s+AqOREoMt2aa9CAwz6B--7Hp7313jvlYHjQIad4FVQNuFwdnmS5cb5Vk2yZ2Tif+hbfqdHjwaNf3I8a+ab85+TvVTVVYcFLmKY70"
"QhDLxfRYm-erYvMsWep5GEKpf-5WRi3cSrkZCnCYcMKc25XzVPjl6LRw07SNsGiav4wP--FsDcab62Cknsa-vUJpvERZF1WRS43bsesl4LEi2iGjnXTefoh7KZhhLGt-h4yFBeF51UhtdOMGWN2XO4"
"Gaw6Azlyzd7fQejJnb+JoDS0CLk-+vawADhycOckXJKZAqlWFx6GFhQEVI4NE4k2utnZQW3OwPQt3glP78DidLw4FmbRqbOnNsp6FO6xNz5qbWHEJ+J--dk9WIpsC7yYsjf6k3DXpMjKepD0MH2P--"
"YoNzq0730LTLEvEgJ0OPAvdqWME6WbNSmQf3kmInhlELIgV2ap5lqjj0aOlhfXqH8ylZ08OzX09FeCC48HGh1NQdqWqIwVn4ZH-YrZDb0fTcaqu50hKkAZ8u9dtmp3p5E+O0Egkn6E2mLomMivS4mt"
"eNYdrZqHb41Jy9bFMQX53Wz0udkWZ6BPVZUaewYJqDjEM+SbiXYRErpgdqrXQMBdlGHr1pl1gRMjM42GC3syP2NrVzp3LzjTQgaGjpyB+Lh+BbxzUTBi8-Gu42DoZ3dxIVuWlJUJsERsdAggHi7Zx7"
"+L6+2x9Sl2J0Je4tk+oytcpwMCzx8NwuDNWJuHRtN0oW3Y46OFjpV665Iv-s-azmyMIouBMmsqvdiASm4cBEqal0djJsfN4yM6mnMq5JFM6+UlCcuUkblsxyg9DNrh4LzstYx4DdeDLaUjU+Jl7SBG"
"VgkatjWg4-HjIGMvDyiXmcuRmA4elJ29DEvg6FVG0UjFE4Pc8rO2R-U5coDGXcaa1deNL8gjfglfiaKWueSOw4FlKLxUFp4OyLtYcdKLAc+lwJZuANqFmNex1TFoWrlnHQWXRciS1xV8Nkd2XYEYwK"
"qXhpnLgxZUrCzwwvGDyWIia0dHiSb1HtoWByaks3TcIMJQtWFx6FZtAsWZx-Aplq221oHCzTVdG8foZEsG1defqg9P--y9qJxiGeqzpNUSPu5IpJiCXt5M3gw12vMfFw0pYmx0fMKR-LyCt3VsZnNo"
"IklrbNSaD6V2ygakRKdeFjxbedmQG5eEDpErjWVGJtwDhRsnYsrJhh4gnrb2ru+LCwleIQ5nMn2g-h1ciQwpvq7M0dfsYmCwZJa3LFc2Hk4p8g7vNKQsactj08vGwtnQCuvRmqEdiR2BLwsvFtpp2D"
"S183DsaceKexoSlkg5fGhp-cK4yjCTtEWk1vOnDwKYhUD6FtyCrjmeJCxLddfjv-+vKd-uxNnNa7SxZJ67+QL8WtusOjiL2ddTrVZUjU+UaTu6r6lvp6OC2OTAqHEbn7cnBJxmLBYU1RvYc1E9LGQb"
"ZvI43g+bMoOzOYQ+KbRYEIo4+YgW-ChpEyiNo9bze7MfCjjfGk59-qI8ZwpuXZ2cPHgxHBGyNm4VlIuhiWyjEivO0+BMtF9LVzdDXz5pi0h5NbKsgn9vFBR+fA-5NqlGumK9hZtTLOeD0cTqaugtej"
"rptfNLHTVNt5ddTjw-TpCuHRhtNkZm9OVcBZR1+Jo7uAQ48ZAQb2LKYow9KBp3pw5AJM9DLHrEZu6g3MFiASEtwqgqDR5sZWyu26Gthh3A3MvsULziW4Or8EWhf-1JEnCnh1ruXk2NSVKPJlGk9OW4"
"dr17GZze7SPI2P-1ebYcK1EU5zRtkcGpYD+zuOvAqY3gbHWhV3nxz6FiUkG-jYb5tYj0WnOKbFghWwlH6FYNQO5EJgzyhWm-+VAHg8vgZ-RDR0epcL3LhDJxFkNwpX8-M1ptlP+ryf--QzMCZCyZhv"
"hY8ZQNO5yFzxd+O6sE+jwjeBYP2wvIz6L50BhwVQj6GMv5q4liruA8OgY0s-R9LNc7flXmc4-l61VTmJqPPiVcL4IRdpDydjUWuEP1LSTL+RGLPAvzKZWql5W2HzwdF1IyN9TBJ1tAYQAKmcna0CAD"
"WLnl4+T0aUZC81GB8vx+JXroitQhJ0FDP0Kk01jl2-FzP4s1QTIJBQAN-7PL08EVBp2HC6KT4cqOwHv0H4X6-AwefyZOXatRiI3MxUXW-Dvt-WXftsKIGUJZNfpoPgTn-RyykkopYXsZOz+BH7MJS-"
"wLvkDY8DFhJBYgh4-gUPC-v0-HzdnITkBk59jL8zZlQxRartxVpDIUUXe+HZGcqwbzQjmbzl47wd7EyP7d+xm5Lk-E85hS8UmgNORyv-4OD97K8vwc1-kfszlRqvW6O1lMmYhJTPyfg43AK4erB8jx"
"pmZpvqcP6a6C+NywKBDnAguvJ--9fPVb7CR3IlM75l5D3rEIsTm42P1fLiOpt9Xh+Pnbk-CW-0EVIbGDFjDVRKlK3CtEvnjh7kmwJPM5UM-P4N7AWibjw3--B0pIU7EB05VQF6B+f0IDFeHWMyubRh"
"hnck4pHXCK1TUuZ-v6jh0OHIC1FOQ3D-v78JxZ-IxFhBqY+PjergUpin40YsXO4Kns4Yq3z-B4k+GOXzSP0l+SJ+T6E0DqsyuIj2xU5MiqyHL-Y4sAUq0KhgiSnCDtjNaJBKRBbDd2LSnS7+tcEdWg"
"4r6PGnHRcXdwLHIxYB2boTWnBniLHN85HR4RQFg4E9kxKyfrVHAkDvMuVrcK9rS-D-38Hg18mso71Xw1uhViIO1TWYw5DlY0-MSa07IlcDOzcvXvskV6Vz5PIs2a+BRtOPMEYvhWuRa2LATqngw+Ll"
"XVuMD0YxVCkF8SOwwbmEtO0ZC+5hlqXPz8aX8Hv0kCKdx8jBlV7GStUNW4AR50ec73nYs0uBUpJtGgE0bsZ-LhwFjG5skisY42JWLSuP0NCJUHlwLuX-w9qksVsUXRJ2kav-SqRkEiHQ7FDX7URb08"
"ABUuT5aThS0hDlBAI6JcOomfd6FIUftrzArQhJdjcTAPY+Vo4GRJgIsquS2eLJBIeFESfwpcRAowuFXmeXGT+VgWlmdaY8bgxMS70InVwNexbM2KqWOz547LF5OAPhT9qyzcGxv2MHh7kPKO1suG49"
"XKyOTdlZ8upi9auWJuujGxwQNfRWi4-8fjlQmSMHNq8yfwnhiqkybXxT-H2YenX9XmdMo63gny8kzaVL5NwK6Sx4FvR-HE2Lv0w6vR-mo5P-s-zOPyyOy-ZUuuwkcPQbw-XJ3YC0iVCiv-+e7KhqrK"
"i6tq3Jx6uizUH5NNLDor5-RyIZPXpxOn4v37D4DQZWzaLZ+nisthg4+8NE1aVvJ9E4HRXXJrl3dmC8l2+3Jc35LOL3zkueTi7+3eWN5v8vNgOxerPg4oXN+Xyfx7bv5o4FynI51X8VYhROyq603swv"
"Dr1f4RGT2eXnuff4cCT+y3k38CmbOHb8X4K6N9npivQwoPv-fjSL9P-mi2IqWa-5cyjBTCjG6mU3z5Pg+Lj5P0dvxI4NVTdKfiz+UVN14wnfhA0Jvq+KtnJv4-l--+nl42vv91n-ydfs-O2xmn5BfX"
"jR0bMHV0ikQV-J9Py+AO3Vjc+mPjdVPX5Ml64B81ubi6yeL+KeqbPhzOOz4I3u9vVfNm7EjR-V7PRsi3Neg4ZPPnMdcqACPRwOuZNFnr36Ou-q74d-s4IbXkkemJ4qvjiaPx6cUkOLCvAC1uuzLByV"
"KTGsa51mcE6SrTkwtI1Hil4tOf82vJ7PPac3+Nmxe+tV98z3aN5u6P7a4e3V--vq3b+Y90e6VS2-xdcdzLU9eCZS5qjszwsneU9DuzfPb7eCH+Pyl5qkjkuNk7-AKG6oyIDx3Q-Z4uIhIlQRbvBn9H"
"TH99f-sw+7NyXgG5AeDoMoZa98a8UaFi5uyVij80HH46OV0Sw8nx6cQDxy3xwVeL3XCKfv2VtNfJmW0dk+fH0KXF--o77ZaWI7WNZA0Zofp8UL5bqRfp7YsefQl4t1GPbCw9miO3ooSZDyeapq-Pu2"
"eDb0X3Xim8tnBz6KmpHsqTPKq+2ETHD3avUzC-h1eP2jfg32dXhv3vV-P4fzfJla6sR9VTZf5O403+GSwYS5iZ+hubccDwvTzpgE7EU5GVLNbuHTkCxhBBRbXK7uPRofXpCSlLBVaki0SwgGBy4gVA"
"nBoGP0NSSWBh58q9Gm6kb60lQgZeLp5hXyDJfMn9Kgy6XLvDQtOOqevftsz192pclxjSlnjsKVAvn2nRSE3JF52njZ9DDiY6XITYlfD6F7YzNJp9T9fWgsqesodBPi3qsIvxYGhnWMDMa-+fclwTxq"
"TRsIeN1TOjGi2MiFNzghCPMPfGM15GZLpSc+v6EFBsCi-m1DdGQUCnlKQWiDa842eR+xn7tu52rEFZlx7HTlp2hXgrsIUUq0VKbMw7S-BgoEub4siQW0IBrj9zHiQqMhOoNysq5NrBi14HgR0DN2-U"
"5OfL-k2IJrXop8oxfODU1aZMOAFjDL+h7-hTjZEzmxVPclosn-IgdCPu5mFvgqNwTjxgNdoTLV8CDJbHiehDJIWF1rODChwMaoaSetArm3E0BBYNJ8yzEtczK3dFSz1jU2Y3ha-T-5es7ni8Xg3Z0z"
"IF4TdlYnO5Xq9e2P34t6us9e5QSphTE0aSNkeKfxZENOyphGeUu066Lz8i35MfLqS-Ez96HwIk0hzZxrEwBGDprUwCWC0o98ektrpZmPU79iqmWNCBmU0XzoJGrWj9+9iiQGFnWDTI-xoXqX8bEkia"
"HMqczVx-Dj00nFfTnkdmad0ak16NWzE4GZobPV+hUoEOlQZmJxboqmFaKVPCk4divYuQaSXFAJddhVKd-W7Oax5jBucOQp4U0HYV7FZM87MlWRkLh-vSU3dT-z5EHb5A6UFvqONoZaycHZSBGiV7fu"
"6tHVX0IGemkxnz9lob2B+9qvH7MVgTGfClyQ-48yKXg-T+Z1xn-9WeKOmc7bosyfFH42oGH99SUdQn7Hp05E9i1KWMY5tWSFvdjJh9qT8-npGnpnUTE5kpDDa09NMpHD18GHnVut0s3M-l2Otwc1Ws"
"xZyNGB4pvAy7lFuwSCbDm+fatclpsMhTWqd+UN5mi5mlAs1KSXGl0ZZUXR3tCm8apVkciHMtbd3PM6KBj4Mw1W2thDxuDIGZUiEJTsHNpNJAs1CZ+QCNaPC4OPoKWVIOS7VU1WkwpF-l8LQlDs0PtZ"
"jIqIx55FQxCI4KPrOfRy7RgIVoKt3bwI+ox-NHhBlOfhdLTUBEcYUSYgidDO9XKIOdZNET1SF16WVBPWsKf3tKpCq2rxoxn6J43EJ27SfJy8GKk0Z8iGF59ipYlwW9e6dw5TiQKM7NdWDtT8JSr+TU"
"JcGRz8w7f5+puXtCVbzd3GzLDZB7sq+ZsYVbqVLjH15oI7XZjm23tHL8Unf5LXBCx8c6nRW3Ve2c7zptfzftyF-bov-DZUtx828N3lZ+LLpzfr8rNzfPkNYJJA9efruJeLltyKZvxcfu7vwad3xc-F"
"ImxcLVHOCRy-uzc+AElF9GX8e3A6IYMB0LC5o-RZwSsAjgr7f59dmfIw+VRegy7-V8-EpbMFjW03C8G3o+DmK-qyrn7MGaB4c3VQ5su3s8HPlx9e6gnh7eZSyW4+Ty+LF7tF-pwwOOti-Rnr5KsHxY"
"uK5o8e3H1QZoAqp97Ho4kQKUiriqhp7-r7MG31MnL5++L4Vmzt+j8mHyY8SXiEuF+v31z3eDFoJ4ICXt-blU6fTszIuPwd+LlwEqy9UmlDqnY5fv8aC7Fg6HRjQUdceXF+Toerd3cw-NUUC4-XwyO9"
"4MmS-pmL2fz--Io2Tu3gs8uqnUl9mRJNZ6Oig+ElF+CB9nHFPLzAOKhkZrn+Ximr0CMuTIr59ODn2XBEYOfp9v4PYnqFxbtGlF28fP37Q-VPkZrSo3H4uuIx5tXLazYY7bpGLb6fR38Up93Dy2MM36"
"ODV0MvIxfl4cGPL4e6Dy4ju6fmxeH3YZ6LeliijwgL8vP4yaXg1bMmDF8UHX5fDxysHpiNZrEsPSbpBtSc35Ky5c3---AAPxauezIGo-1UEDafiiQabXNV8+lk8Faa+yJSv6anm6r8+Axzm-GpqZOo"
"7B+LzLk3flBMzAKdm6UpufFf28vpi6MmLvwvuibf0n4nLNcj4eUOIUBbkjFgS-T6OjCEqOzjeCRiZIvBdz9qxGmuoeu4fzclMhaHD8Wjq4fI-z9chLi-bytjf-+PxZMI-uq6S5OmBlp4+KzNZ6OJyU"
"UU6LNlfowt22Cdn8HFa3zMtmWKIgv8OHVlMtjKOLE5N-+rP8WnpNvE2n8HHSDKZiszYztGz5Nub6ubR5vTEocEaqW6HkgaUFkvZX2eWtf0QuaE96ISsH3QjNfo44nK04Xlx4pShFsO6qvvV90vwVsu"
"HvAZhcqpG5Jb4Y-AJd660BGFGGHqsoepBo9sz--giycd+rV58DNutwXZpUuzMgnSdeTM4xlc-8Px-gkQYmfMt9FPQ8MqPN8OzAkTRcfTpQ7vdfGj6PjzcWL4ehw8nTRGI0G8f4u33Wia9zIF3lpdeP"
"dxTNujfi+H1ynUm7efbC17Yrevv-DVvm8GBNm5q+76pF0mqPHRRsXO-irTd3Net01sBNMFAiQr6cjs4l-r6d30tX0Zr+3q4cTP-g-Z5Pfe4+NuAkog6dHgM91ZFq+Z04JAnj3A0yRepEcqSrw8WqQw"
"bVCtnVgWJmUeFkR9LElaQOhwbpabSsAKQenwJ4FSpmqtg-WFoZKO4sFKqZuLW5ElgXtOvSqRfdIW610VUPX7t86PgUFvwoZHBVsuKYz4OKtUwZTJrlEg-Fsy5ZCrOgTmFi4UBSqcewjRkilpfUuC9j"
"-j6WuYjsQHEXK2BYiqGbfgp+Pg1NPMmR7YDlwsSyj3I+VUh4eFlZdaiOk7lxU5N-DlzYV2LOj+L42JIAC+1dGYUo8q2decNi18SNSuJvX+Db2K-Duy9PJ4cZTx0L8m3GzYHZNQIqHKz-KtJ8eJbnKG"
"xqiMPLk6MRFwKJq-o6Fty48HJw5nCnTlny4-J4NejswQJggN8WwMycfLMFCcvgzA8i4u2N8RMoqAfKzKC1WwLsLA0FWyh27cJLx40LDnkLhndsY9YIRzvV--9eGY27W1J0JNwgp4xILJxqYqGhCc7r"
"41K7uwYDCxZVePqUsav0KPIys4in7GFs+GEYUzHcezb5vE+p0cdR3K17wPP4dG1Ypo4vMmsSbNRKW0uX6WplUMulIQEPnnsDHrTtmL34ro-wKd8bWiES8tFQk2XcolJdXPk2h8FldXSzJvUsRWPqVY"
"ivJ0dnalcaRnloWZAn7WpZFj159JR5WhRspoaPIE5FtnWc9BsMWbGwbdvU4E3-g-DvWebr8HoetxaPLRN+HVoB9xoRSeR0I90GRjS0RbyIyLkx8qamWq2Rae7rplDnbWtqvByqcyCOoJbydz5FIBNl"
"+B6HOoCIZWxFVpM0SkXDgymOgCSN0J52FDP60vEBW9uM4tlnY23GE1Q7419UzeVn8Pk5Dg6uc15UHw97C4Ftq9CR5PD2tK-RMaIqrhYSziSyYHrzfYu4M2ZJyMy9MkVcyOFv7ud6U-7F5JpxMBBGHp"
"UUCvzjlhGtZmBlU9D+53t3az8ns4cHX0448XOOp3h6GvJNLcyMkZIgtXPtlYIdmFbdT41HR5xsX4nzTYuav1ztLshAePT6AzEVvvuP0bfV8aY3nxqd9enNrafVy3RIMO8mfd55+bq7OtiYYVvH9fgy"
"6+HjxXpfNb1KcnhhQxunyxHGGg+zeOpMbICo0WLpL2PUT4PZxHgJWLzTnSonh-nZl6aWOLP96l7dzea9cnlChYaLQn0T+F-jBRzvqk8eO8qzw5PBmjc-GN5tG7Ccmx8eenx8aW7Bp0gOmwP9dWTqq+"
"X8GGXhff5J9Sbqzf-8EltWhydfk1oeWvvyIMu-z399OLhaf-4uvp19zxf-flk7Mavp7GOox443aeXDgm4qFtfZh6KYVPK5dORns291HiwXJYLq9V4zmyy-R1EcOjHpAAhEzbqdWzwN2rguQctxx-V1"
"3K1zk4datlyMe3+348-Db5clePpz60nPqhQzfkzwh0XrPy6l0xBSMIFPI1MWJ8FGOZlRscuH6dW7LjVcR-Qn-Tb4P0e4fNy5FDBPAZ9uzDzl-yw7nRs4sH4qeqBn5b-L8XNln57AS9XHjRppM2v1f3"
"bumTBNLF0Yz-sx8-HBE039nI2cds6HyZvDj4peJtj15z6kuXNGF3+rB2x3c-Z9PbySc7Pzc03jiZIB67RmuQNqrirmKvBwbJ9-lyqd9vRKtzYOS-wQC7ounzWXsvh06-dLiywQPIE6FdZ2KFRr7nmt"
"6ZA816ka7i1cAXh3W6WuVzbv-X7kuanz7c2C6EO-bIAASxcGlwkhp-PyPAxqkjI5BnKcnYatR1GHhcC2SvB93Ba7sXCEUF-+q7n+z0luKTMW-FS1cX+biwcQnxRsYBm2T-HxOSDj56s-t5ctPwaz02"
"DigaMuOtZ7fVJyzZvltzjxcf58eCSmZlhDELw5eDga-b3oaw2pv2+PGW1bLhDZ0nNwc06P4uzh8fXXyMvx8XoojUVO8S0XCKh81ckGFNhI27Ap-zzIeHDv+HwYpvHm8EmC+Jd30zBfVySuu1ZyTUIm"
"f5kHlW0CsHd6kObs5QEOEbTVVhPTMvR10N2Jz5MzkwP88rk9SuzmjTIOSUWJEPonQCAkfNybvMypAggJJk7ZJ-zbemRzMi3Is7uPw2SlgCrjNtXP4-mc7ttFpwYB0X5eTo2U83WZPIkpacDHrpwZ+D"
"dxzS7bQYKjJmvdKJt-N---ZG3ZFvdlq4PPt+DTopB2p1HT3qmzoyFfgy6xAilavBfaMckygrb2Hr+fVhx-P4M3q7NGRk+7zTUS9GxsGqLHsu+ytPXv2Xkt2oWL-zWLPFztF6XTyuXk9GpFmERO-FGz"
"5tFPiq1dnAXzA8xJC+2dB7fUwzunOOGenVY+a3M5EuTl2uGW7X19FLdh4cubL5I4B90FFQF2SXQSjucU9LNfhVfQ18QLc5o4x1EqxWglsCXcGhiqBQPPv9GPyaOBKsGlUPbibEH-lzeDtF-o5DR2VA"
"t-Bo4KQO6fb-i8nqpGzsLG8e2JVfcGs+f---gAGB5M2D4dF0ni79H4L+2YHL5MuP4U10CBR29NNlw2wvi81RaMVzVObCt-j8mf60-t038XJu7mf-P+3xcexNgJjuN1aaZqxYdWm54fy4hUuGEfvLYK"
"COPH4aLiL9+Ovx8egv331fXBR28vDmN1pcy-qhwMe4TV4IIvisoSH36xPjaqfH2Lp6uTb+6Lu39NuLNr+wXJnwZd5TiwtWdDFH-s5LblCFb5mCOz0OTQ+-GybFzImrQfkmz7LZLrebp1zdvv8z7ONX"
"SqevWCi-2a8PknWMNp-bwbo5FmDF1W5P6fi+K+jsRpOXZp-9eqimbVnxcvdvzA1wAqPowd8g-kcWffZyjKeAyv+WkYUZtb7lFosKnZ5AIs-v6t-NZ8fgu7fFu0OvPrxNW1y0cYAgAV2btqn57dOJk8"
"1lW3FXRCkWQJkUbFKz0kcE2X822-Z+PV6PdE3d-sl50KP8O5Hw9ORgucvJ6ZJakCfMWnywlMfqydTZwd-X1-9mt1ZPFuxy9PPWJVHSeB5Pf4uBGfh-f7r9mODr4xrD+ZpuGytNmVETtXfF8PD0a91h"
"Xp1fmph+TU+CeXoPbby0H6eLf90jJi8Dn4t3k-hx+CFZ80-6fj9-y8dcdNJPNhezbj5pcXtu6fw58ifJzU6NmzTniG92fpkefgo2yZPfgM1FtrwaubMDdjx1YMur8Hs9eav7u6HyeLg0Nnik-waYFk"
"rnR2NXJl5+iy5uubmcDDwp96ACPQbBKvhxsBKrP5d5BM4lU-PiFX5cNkbmCbgFbVenR+xqCsa-no86BR0JNOdSiDLiQzSiqj6eIF5FPZz7Hn8RAipeLGxXRjBAI-brn0dKzN-AHy52H1d25cfAx+Qt"
"6NeQP3HkSUjGHrcOZDzsclF2C9tqyR8WLWYW0gDM3NIRlclB28GLOsoOCzyVYrQbHq+FdTrdj1PuaFvS0h+hnN3kxr975lKyqnnD5lDel0yHiaJbxRvIypi3tx-iZbqa+QU1E-9vEEJgbQd-C1MoUn"
"4UrULIl5rw+jg2eji0NnLg5RWmsoJNVnWqMbAuGrEBDxZcxpnNJ3YeYY7fdKxCO3macC1yS1XJLnpdMssqNMis08yHPIGXdL2evblb8izHR9QpwLwKoUnFrLoM31KomXEeZT+wXCQ3mV5dl2IWGZU7"
"XahOWdQDNchqXOKhoeCeFajs1H0DOYfm01pFBv+I8Tr0YgQtpdm3LE5XMhhWd5oeY2zCZLlVmQezW7DZ4Bt4pSK4ZveN8F0XEpJY6bhVN2Wg5-MAPU8Riwh1HKB7qmMaVolYs+l2S1sG0KN1jEtN1G"
"gGjhl1uuKdV1Hh93zGMWrIsknGO8HlVu1644VLO23THp8i2Q4vCNQ6tg+CYHcpLA7Nr0aRihUu31DQqVTJvZqhP6ZNM5qqD4fleRZdQ7ToXWuF5jtmL835ZG2z4-aIYv+CUmGZ7VuO12kLLUpEr1Wm"
"212o+UY29VBRTXGNmrZ66p-YtGuRZ5X5tovqFcO5koh0teYJ-1sBHVcG-iWTqEu8PW3XwbfaN5PX2Wofvqpk5imH+rXw0i9f7F3AcpHcgynYz3fPe9ZOeEcQThjQf1cnUQSxdGQTOdatIF+88izkWE"
"V-+DwUVGaRu6h4GviHbF7NycJAyTNk4iMWyiXKuAeQjpv5hfwbnUv2Txw8fUD+KVwDnJqnkbg2r3A0tk4kmLmMjFjr51u-mGVY34mQeyTq+YOuF+ClVsJdsHOAdnZR66ZuXy5tDr-yNc1hXH--zLOU"
"r3DhLDvMTBRPDav8g4+u6HItm1C2YsGTnYQ7SxhGrSIWwTVXNusRHvZdxiXMAzgmdp8Q3dZRlmv55qqr1kZCQsG1YOcbDfyjmJ3jyEgmLeDyWMsMD-OPNy0lPSW+jgIGxatItb-+oZQspCQG6fQPGx"
"POt5yN5jofcN23EvYdm2qf+omK16raxb1tFMGcA6b+KcXi2L--5q7jYHTuoGCgr6FcMHFZIQ7yHdLWtLhGsA2YM28Ozae-XfeNtc+av3r2Vm3D9E5bZJe5grZhAWFFOt5doyfxrNv9Y6eSbXGuOAl4"
"qbc3rNzw3o5po-wC9tgXUI5ePXDh6rZxTb-bWbiAe---CNJWweu0kI5yULBcXrvyML8jvMw1Y0zFstawWfiF9c-aO4VhC5vUg"
;
#endif
