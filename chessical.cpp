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
    // the selective search (Searcher::strong). These do change scores: that search isn't exact
#define CHESSICAL_STRONG_TUNABLES(X) \
    X(RfpDepth, 8) X(Rfp, 75) X(RfpPv, 1) X(RfpWorse, 20) X(RfpMove, 1) X(Razor, 60) X(RazorBase, 150) X(IirDepth, 4) \
    X(NullBase, 4) X(NullDiv, 200) X(NullMargin, 120) X(NullCut, 1) X(ProbCut, 180) X(ProbDepth, 5) \
    X(LmrBase, 80) X(LmrDiv, 230) X(LmrCapture, 70) X(LmrPv, 20) X(LmrImprove, 12) X(LmrTTCap, 12) X(LmrCheck, 12) X(LmrCutoffs, 12) \
    X(LmrKiller, 14) X(LmrCorr, 4) X(CutNode, 24) X(HistDiv, 10000) X(HistDiv2, 10000) X(Deeper, 40) \
    X(LmpBase, 4) X(FutBase, 90) X(Fut, 90) X(FutCapture, 120) X(HistPrune, 3500) X(SeeQuiet, 25) X(SeeCapture, 90) \
    X(SingularDepth, 6) X(Singular, 24) X(Double, 25) X(Triple, 90) X(Negative, 2) \
    X(Bonus, 170) X(BonusMax, 1600) X(Malus, 170) X(MalusMax, 1600) X(TTHist, 100) X(PriorBonus, 60) X(EvalHist, 6) X(PawnHist, 64) \
    X(CorrPawn, 56) X(CorrPieces, 48) X(CorrMinor, 32) X(CorrCont, 40) X(OrderCheck, 60) X(OrderThreat, 100) \
    X(Repeat, 0) X(Threefold, 0) X(Hindsight, 1) X(AlphaDepth, 1) X(TTCutNode, 1) X(Delta, 30) X(DeltaBig, 150) X(QSee, 0) X(Window, 14) \
    X(TimeDiv, 24) X(TimeInc, 75) X(TimeSoft, 70) X(TimeMost, 300) X(TimeEarly, 100) X(TimeStable, 160) X(TimeStep, 19) X(TimeNodes, 180) X(TimeShare, 110) X(TimeFall, 0) X(TimeFallNow, 0)
#define X(name, value) CHESSICAL_TUNABLE S_##name = value;
    CHESSICAL_STRONG_TUNABLES(X)
#undef X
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
    constexpr int NetMax = 255, NetShift = 14;         // a neuron is limited to 0 .. 255, and its square is what counts
#ifndef CHESSICAL_LIMIT      // (builds for experiments)
#define CHESSICAL_LIMIT 150
#endif
#ifndef CHESSICAL_AREAS
#define CHESSICAL_AREAS 1
#endif
#ifndef CHESSICAL_SETS
#define CHESSICAL_SETS 1
#endif
    constexpr int NetLimit = CHESSICAL_LIMIT;          // the network adds or takes at most this many centipawns
    constexpr int Areas = CHESSICAL_AREAS;             // a side has its own rows of numbers for each area its king can stand in (see KingArea)
    constexpr int OutputSets = CHESSICAL_SETS;         // sets of output weights, by the number of pieces on the board
    constexpr int NetRange = NetLimit * PhaseOne;      // the most the network can add, in the units of the scaled evaluation

    static int16_t MidgameTables[6 * 64], EndgameTables[6 * 64];       // [piece][square], the mover's 8th rank first
    alignas(64) static int16_t Features[Areas][12 * 64][Hidden];     // [area of the own king][own or other side's piece, square][neuron]
    alignas(64) static int16_t FeatureBias[Hidden], NoFeature[Hidden];  // (NoFeature: zeros)
    alignas(64) static int16_t Output[OutputSets][2][Hidden];         // [set][side to move, other side]
    static int OutputBias[OutputSets];
    static u8 KingArea[64];                                           // by the king's square seen from its own end, on the files a-d
    inline int outputSet(int pieces) { return OutputSets == 1 ? 0 : std::min((pieces - 2) * OutputSets / 31, OutputSets - 1); }
    constexpr int MaxOutput = 128;                     // an output weight is at most this large: weight * neuron fits into 16 bits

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

    // no sum of the network can leave 32 bits: every output weight fits, and so does the largest possible total
    static bool fitsInt()
    {
        for (int set = 0; set < OutputSets; set++)
        {
            i64 most = std::abs((i64)OutputBias[set]);
            for (int side = 0; side < 2; side++)
                for (int i = 0; i < Hidden; i++) { const int w = std::abs((int)Output[set][side][i]); if (w > MaxOutput) return false; most += (i64)w * NetMax * NetMax; }
            if (most > INT_MAX) return false;
        }
        return true;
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
        for (int a = 0; a < Areas; a++) for (int i = 0; i < 12 * 64; i++) row(Features[a][i], Hidden);
        row(FeatureBias, Hidden);
        for (int set = 0; set < OutputSets; set++) { row(Output[set][0], Hidden); row(Output[set][1], Hidden); }
        for (int set = 0; set < OutputSets; set++) OutputBias[set] = row(nullptr, 1);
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
                  head[3] == NetShift && head[4] == 1 && head[5] == Areas && head[6] == OutputSets;
        std::memcpy(KingArea, map, 64);
        ok = ok && std::fread(MidgameTables, 2, 384, f) == 384 && std::fread(EndgameTables, 2, 384, f) == 384 && std::fread(Features, 2, Areas * 768 * Hidden, f) == Areas * 768 * Hidden &&
             std::fread(FeatureBias, 2, Hidden, f) == Hidden && std::fread(Output, 2, OutputSets * 2 * Hidden, f) == OutputSets * 2 * Hidden && std::fread(OutputBias, 4, OutputSets, f) == OutputSets;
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
    inline int network(const int16_t* us, const int16_t* them, int set)
    {
        Vec s = zero();
        for (int i = 0; i < Hidden; i += Lanes)
            s = add32(s, add32(weigh(clip(load(us + i)), load(Output[set][0] + i)), weigh(clip(load(them + i)), load(Output[set][1] + i))));
        return std::clamp((sum32(s) + OutputBias[set]) >> NetShift, -NetLimit, NetLimit);
    }
}

// ------------------------------------------------------------------------------------------------
//  The network of strong mode. Larger than the one above and the whole evaluation by itself: no tables, no limit. (The exact
//  search needs that limit to rule out moves at the leaves for certain; the selective search doesn't have to be certain.)
//  A side sees the board as above, from its own end and with its king on the files a-d. It has its own rows of numbers for
//  each area its king can stand in, and there is a set of output weights for each range of the number of pieces.
//  Until such a network is loaded, strong mode uses the evaluation above.
// ------------------------------------------------------------------------------------------------
namespace Big
{
#ifndef CHESSICAL_BIG
#define CHESSICAL_BIG 512
#endif
    constexpr int Hidden = CHESSICAL_BIG, Areas = 4, Sets = 8;
    alignas(64) static int16_t Features[Areas][12 * 64][Hidden];     // [area of the own king][own or other side's piece, square][neuron]
    alignas(64) static int16_t Bias[Hidden], Output[Sets][2][Hidden];  // Output: [set][side to move, other side]
    static int OutputBias[Sets], Multiplier = 0, Shift = 0;           // centipawns = sum * Multiplier >> Shift
    static u8 KingArea[64];                                           // by the king's square seen from its own end, on the files a-d
    static bool ready = false;

    inline int outputSet(int pieces) { return std::min((pieces - 2) * Sets / 31, Sets - 1); }

    //"CBN1", neurons, areas, sets, multiplier, shift, 0, 0, the 64 areas, features, bias, output weights, output biases
    static bool load(const char* path)
    {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        int head[8] = {};
        const size_t rows = Areas * 768 * Hidden, outs = Sets * 2 * Hidden;
        bool ok = std::fread(head, 4, 8, f) == 8 && head[0] == 0x314E4243 && head[1] == Hidden && head[2] == Areas && head[3] == Sets && std::fread(KingArea, 1, 64, f) == 64 &&
                  std::fread(Features, 2, rows, f) == rows && std::fread(Bias, 2, Hidden, f) == Hidden && std::fread(Output, 2, outs, f) == outs && std::fread(OutputBias, 4, Sets, f) == Sets;
        std::fclose(f);
        for (size_t i = 0; ok && i < outs; i++) ok = std::abs((int)(&Output[0][0][0])[i]) <= Ev::MaxOutput;    // (a weight times a neuron has to fit into 16 bits)
        Multiplier = head[4]; Shift = head[5];
        return ready = ok;
    }

    inline int evaluate(const int16_t* us, const int16_t* them, int set)
    {
        Ev::Vec s = Ev::zero();
        for (int i = 0; i < Hidden; i += Ev::Lanes)
            s = Ev::add32(s, Ev::add32(Ev::weigh(Ev::clip(Ev::load(us + i)), Ev::load(Output[set][0] + i)), Ev::weigh(Ev::clip(Ev::load(them + i)), Ev::load(Output[set][1] + i))));
        return (int)std::clamp<i64>((i64)(Ev::sum32(s) + OutputBias[set]) * Multiplier >> Shift, -Ev::MaxEval, Ev::MaxEval);
    }
    //n = from + a - b (- c)
    inline void change(int16_t* n, const int16_t* from, const int16_t* a, const int16_t* b)
    {
        for (int i = 0; i < Hidden; i += Ev::Lanes) Ev::store(n + i, Ev::sub(Ev::add(Ev::load(from + i), Ev::load(a + i)), Ev::load(b + i)));
    }
    inline void change(int16_t* n, const int16_t* from, const int16_t* a, const int16_t* b, const int16_t* c)
    {
        for (int i = 0; i < Hidden; i += Ev::Lanes) Ev::store(n + i, Ev::sub(Ev::add(Ev::load(from + i), Ev::load(a + i)), Ev::add(Ev::load(b + i), Ev::load(c + i))));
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
    static void strongEvaluation(const Board& b, int value);                       // ... by strong mode's network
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
    u8 Area[2] = { 0, 0 };      // the area its king stands in (Ev::KingArea)
    bool NetReady = false;
    Move Last;                  // the move that led to this position
    // the same for the network of strong mode
    bool BigReady = false;
    u8 BigView[2] = { 0, 56 }, BigArea[2] = { 0, 0 };
    alignas(32) int16_t BigNet[2][Big::Hidden];

    //the evaluation by strong mode's network, seen by the side to move. Needs its neurons
    inline int bigScore() const { const int us = SideToMove == WHITE ? 0 : 1; return Big::evaluate(BigNet[us], BigNet[us ^ 1], Big::outputSet(std::popcount(White | Black))); }

    struct BigCache { alignas(32) int16_t n[2][2 * Big::Areas][Big::Hidden]; u64 bb[2][2 * Big::Areas][2][6]; bool valid = false; };
    static void clearCache(BigCache& c)
    {
        for (int side = 0; side < 2; side++) for (int m = 0; m < 2 * Big::Areas; m++) std::memcpy(c.n[side][m], Big::Bias, sizeof Big::Bias);
        std::memset(c.bb, 0, sizeof c.bb);
        c.valid = true;
    }
    inline void setBigView(int side) { const int king = LSB(Kings & BB[side]); BigView[side] = (u8)((side ? 56 : 0) ^ ((king & 4) ? 7 : 0)); BigArea[side] = Big::KingArea[king ^ BigView[side]]; }
    __attribute__((noinline)) void refreshBig(int side, BigCache& cache)
    {
        const int x = BigView[side], m = 2 * BigArea[side] + (x & 1);
        int16_t* const n = cache.n[side][m];
        for (int c = 0; c < 2; c++)
            for (int t = 0; t < 6; t++)
            {
                u64& old = cache.bb[side][m][c][t];
                const u64 now = BB[c] & BB[t + 2];
                const int16_t (*rows)[Big::Hidden] = Big::Features[BigArea[side]] + (c == side ? 0 : 384) + t * 64;
                for (u64 bits = now & ~old; bits; bits = ClearLSB(bits)) { const int16_t* const row = rows[LSB(bits) ^ x]; for (int i = 0; i < Big::Hidden; i += Ev::Lanes) Ev::store(n + i, Ev::add(Ev::load(n + i), Ev::load(row + i))); }
                for (u64 bits = old & ~now; bits; bits = ClearLSB(bits)) { const int16_t* const row = rows[LSB(bits) ^ x]; for (int i = 0; i < Big::Hidden; i += Ev::Lanes) Ev::store(n + i, Ev::sub(Ev::load(n + i), Ev::load(row + i))); }
                old = now;
            }
        std::memcpy(BigNet[side], n, sizeof BigNet[side]);
    }
    void refreshBig(BigCache& cache) { for (int side = 0; side < 2; side++) { setBigView(side); refreshBig(side, cache); } BigReady = true; }
    //from the position before, by the move that led here
    inline void updateBig(const Board& from, BigCache& cache)
    {
        const Move m = Last;
        const int mover = (m.flags & P::ColorMask) == P::White ? 0 : 1, type = (m.flags & P::TypeMask) >> 2, special = m.flags >> 5;
        const int arrives = special >= 2 && special <= 5 ? special : type;           // (special 2 .. 5: promotions, knight .. queen)
        const int taken = special == 1 ? P::Pawn >> 2 : m.target >> 2, takenAt = special == 1 ? m.to ^ 8 : m.to;
        BigReady = true;
        for (int side = 0; side < 2; side++)
        {
            BigView[side] = from.BigView[side]; BigArea[side] = from.BigArea[side];
            if (type == P::King >> 2 && side == mover)
            {
                setBigView(side);
                if (BigView[side] != from.BigView[side] || BigArea[side] != from.BigArea[side]) { refreshBig(side, cache); continue; }
            }
            const int x = BigView[side], own = side == mover ? 0 : 384;
            const int16_t (*rows)[Big::Hidden] = Big::Features[BigArea[side]];
            const int16_t* const a = rows[own + ((arrives - 1) << 6) + (m.to ^ x)], * const b = rows[own + ((type - 1) << 6) + (m.from ^ x)];
            if (taken) Big::change(BigNet[side], from.BigNet[side], a, b, rows[(own ^ 384) + ((taken - 1) << 6) + (takenAt ^ x)]);
            else Big::change(BigNet[side], from.BigNet[side], a, b);
            if (special >= 6)                                                         // castling: the rook, too
            {
                const int row = m.to & 56, rook = own + (((P::Rook >> 2) - 1) << 6);
                Big::change(BigNet[side], BigNet[side], rows[rook + ((row + (special == 6 ? 5 : 3)) ^ x)], rows[rook + ((row + (special == 6 ? 7 : 0)) ^ x)]);
            }
        }
    }

    inline int pieceSet() const { return Ev::OutputSets == 1 ? 0 : Ev::outputSet(std::popcount(White | Black)); }
    inline int pieceSetAfter(const Move& m) const { return Ev::OutputSets == 1 ? 0 : Ev::outputSet(std::popcount(White | Black) - (m.target != P::None)); }

    //the evaluation, seen by the side to move. Needs the neurons
    inline int signedScore() const
    {
        const int us = SideToMove == WHITE ? 0 : 1;
        const int value = std::clamp((SideToMove * Eval.scaled() + Ev::PhaseOne * Ev::network(Net[us], Net[us ^ 1], pieceSet())) >> Ev::PhaseShift, -Ev::MaxEval, Ev::MaxEval);
        CHESSICAL_SELFCHECK(Check::evaluation(*this, value);)
        return value;
    }

    //the neurons of one side added up from its view of all pieces. 'cache' holds the last result for this side with the
    //same view and the pieces it belongs to: only the pieces that have changed since then are added and subtracted
    struct NetCache { alignas(32) int16_t n[2][2 * Ev::Areas][Ev::Hidden]; u64 bb[2][2 * Ev::Areas][2][6]; bool valid = false; };
    static void clearCache(NetCache& c)
    {
        for (int side = 0; side < 2; side++) for (int m = 0; m < 2 * Ev::Areas; m++) std::memcpy(c.n[side][m], Ev::FeatureBias, sizeof Ev::FeatureBias);
        std::memset(c.bb, 0, sizeof c.bb);
        c.valid = true;
    }
    __attribute__((noinline)) void refreshNet(int side, NetCache& cache)
    {
        const int x = View[side], m = 2 * Area[side] + (x & 1);
        int16_t* const n = cache.n[side][m];
        for (int c = 0; c < 2; c++)
            for (int t = 0; t < 6; t++)
            {
                u64& old = cache.bb[side][m][c][t];
                const u64 now = BB[c] & BB[t + 2];
                const int16_t (*rows)[Ev::Hidden] = Ev::Features[Area[side]] + (c == side ? 0 : 384) + t * 64;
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
    inline void setView(int side, int king) { View[side] = (u8)((side ? 56 : 0) ^ ((king & 4) ? 7 : 0)); Area[side] = Ev::Areas == 1 ? 0 : Ev::KingArea[king ^ View[side]]; }
    //does a king move change the way its side sees the board: another half (mirrored) or another area?
    static inline bool changesView(int side, const Move& m)
    {
        if ((m.from ^ m.to) & 4) return true;
        if (Ev::Areas == 1) return false;
        const int x = (side ? 56 : 0) ^ ((m.from & 4) ? 7 : 0);
        return Ev::KingArea[m.from ^ x] != Ev::KingArea[m.to ^ x];
    }
    void refreshNet(NetCache& cache)
    {
        for (int side = 0; side < 2; side++)
        {
            setView(side, LSB(Kings & BB[side]));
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
        const bool crossed = type == (P::King >> 2) && changesView(mover, m);
        NetReady = true;
        View[0] = from.View[0]; View[1] = from.View[1]; Area[0] = from.Area[0]; Area[1] = from.Area[1];
        if (__builtin_expect(crossed, 0)) setView(mover, m.to);
        if (__builtin_expect(m.flags >= 32, 0)) { refreshNet(0, cache); refreshNet(1, cache); return; }
        const int pm = (type - 1) << 6, victim = m.target ? ((m.target >> 2) - 1) << 6 : -1;
        for (int side = 0; side < 2; side++)
        {
            if (__builtin_expect(crossed && side == mover, 0)) { refreshNet(side, cache); continue; }
            const int x = View[side], own = side == mover ? 0 : 384;
            const int16_t (*rows)[Ev::Hidden] = Ev::Features[Area[side]];
            const int16_t* const left = rows[own + pm + (m.from ^ x)], * const arrived = rows[own + pm + (m.to ^ x)];
            const int16_t* const taken = victim >= 0 ? rows[(own ^ 384) + victim + (m.to ^ x)] : Ev::NoFeature;
            for (int i = 0; i < Ev::Hidden; i += Ev::Lanes)
                Ev::store(Net[side] + i, Ev::sub(Ev::add(Ev::load(from.Net[side] + i), Ev::load(arrived + i)), Ev::add(Ev::load(left + i), Ev::load(taken + i))));
        }
    }
    //the network's part of the evaluation after a plain move (no promotion, en passant or castling), seen by the
    //opponent, without playing the move
    inline int netAfter(const Move& m, NetCache& cache) const
    {
        const int mover = SideToMove == WHITE ? 0 : 1, pm = (((m.flags & P::TypeMask) >> 2) - 1) << 6, victim = m.target ? ((m.target >> 2) - 1) << 6 : -1;
        if (__builtin_expect((m.flags & P::TypeMask) == P::King && changesView(mover, m), 0)) return netAfterPlaying(m, cache);
        const int set = pieceSetAfter(m);
        Ev::Vec s = Ev::zero();
        for (int side = 0; side < 2; side++)
        {
            const int x = View[side], own = side == mover ? 0 : 384;
            const int16_t (*rows)[Ev::Hidden] = Ev::Features[Area[side]];
            const int16_t* const n = Net[side], * const weights = Ev::Output[set][side == mover ? 1 : 0];
            const int16_t* const left = rows[own + pm + (m.from ^ x)], * const arrived = rows[own + pm + (m.to ^ x)];
            const int16_t* const taken = victim >= 0 ? rows[(own ^ 384) + victim + (m.to ^ x)] : Ev::NoFeature;
            for (int i = 0; i < Ev::Hidden; i += Ev::Lanes)
                s = Ev::add32(s, Ev::weigh(Ev::clip(Ev::sub(Ev::add(Ev::load(n + i), Ev::load(arrived + i)), Ev::add(Ev::load(left + i), Ev::load(taken + i)))), Ev::load(weights + i)));
        }
        return std::clamp((Ev::sum32(s) + Ev::OutputBias[set]) >> Ev::NetShift, -Ev::NetLimit, Ev::NetLimit);
    }
    //the same for all quiet moves of one piece: what they have in common, the neurons without the piece, is computed once
    struct Lifted { bool ready = false; const int16_t (*rows[2])[Ev::Hidden]; alignas(32) int16_t n[2][Ev::Hidden]; };
    inline int netAfterQuiet(const Move& m, Lifted& piece, NetCache& cache) const
    {
        const int mover = SideToMove == WHITE ? 0 : 1, set = pieceSet();
        if (__builtin_expect((m.flags & P::TypeMask) == P::King && changesView(mover, m), 0)) return netAfterPlaying(m, cache);
        if (!piece.ready)
        {
            piece.ready = true;
            for (int side = 0; side < 2; side++)
            {
                piece.rows[side] = Ev::Features[Area[side]] + (side == mover ? 0 : 384) + ((((m.flags & P::TypeMask) >> 2) - 1) << 6);
                const int16_t* const left = piece.rows[side][m.from ^ View[side]];
                for (int i = 0; i < Ev::Hidden; i += Ev::Lanes) Ev::store(piece.n[side] + i, Ev::sub(Ev::load(Net[side] + i), Ev::load(left + i)));
            }
        }
        Ev::Vec s = Ev::zero();
        for (int side = 0; side < 2; side++)
        {
            const int16_t* const n = piece.n[side], * const arrived = piece.rows[side][m.to ^ View[side]], * const weights = Ev::Output[set][side == mover ? 1 : 0];
            for (int i = 0; i < Ev::Hidden; i += Ev::Lanes)
                s = Ev::add32(s, Ev::weigh(Ev::clip(Ev::add(Ev::load(n + i), Ev::load(arrived + i))), Ev::load(weights + i)));
        }
        return std::clamp((Ev::sum32(s) + Ev::OutputBias[set]) >> Ev::NetShift, -Ev::NetLimit, Ev::NetLimit);
    }
    __attribute__((noinline)) int netAfterPlaying(const Move& m, NetCache& cache) const
    {
        Board after;
        after.playMove(*this, m);
        after.updateNet(*this, cache);
        const int us = SideToMove == WHITE ? 0 : 1;
        return Ev::network(after.Net[us ^ 1], after.Net[us], after.pieceSet());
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
        NetReady = BigReady = false;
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

namespace TT   // for the selective search: a layout of its own, with the evaluation. Results of any depth and any point of the game count
{
    //bits: 0 move (16) | 16 score (16) | 32 evaluation (16) | 48 depth (7) | 55 type (2) | 57 part of a principal variation | 58 generation (6)
    constexpr int None = 3, NO_EVAL = -32768;           // None: only the evaluation is known
    struct Known { u32 move = 0; int score = 0, depth = 0, type = None, eval = NO_EVAL; bool pv = false; };
    inline bool cuts(int type, int score, int alpha, int beta) { return type == Exact || (type == GreaterOrEqual ? score >= beta : type == LessOrEqual && score <= alpha); }

    //a move in 16 bits: from, to and what is special about it (1 en passant, 2 .. 5 promotions, 6 and 7 castling); the pieces are on the board
    inline u32 move16(const Move& m) { return m.isNull() ? 0 : (u32)m.from | (u32)m.to << 6 | (u32)(m.flags >> 5) << 12; }
    static Move fromMove16(const Board& b, u32 v)
    {
        if (!v) return Move();
        const int from = v & 63, to = (v >> 6) & 63, special = (v >> 12) & 7, piece = b.getPiece(from), type = piece & P::TypeMask;
        const bool last = to >= 56 || to < 8;
        if (!type || (special >= 1 && special <= 5 && type != P::Pawn) || (special >= 6 && type != P::King) || (type == P::Pawn && last != (special >= 2))) return Move();
        const Move m((special << 5) | piece, from, to, special == 1 ? P::None : b.getPiece(to));
        return (m.target & P::TypeMask) != P::King && MoveGen::fits(b, m) ? m : Move();
    }
    inline bool strongProbe(u64 hash, int ply, Known& k)
    {
        u64 d;
        if (!find(hash, d)) return false;
        k.move = (u32)(d & 0xFFFF); k.score = adjustMateDistance((int16_t)(uint16_t)(d >> 16), -ply); k.eval = (int16_t)(uint16_t)(d >> 32);
        k.depth = (int)((d >> 48) & 0x7F); k.type = (int)((d >> 55) & 3); k.pv = (d >> 57) & 1;
        return true;
    }
    static void strongStore(u64 hash, int depth, int ply, int type, int score, int eval, bool pv, const Move& best)
    {
        Bucket* b = bucket(hash);
        Entry* e = nullptr;
        u32 move = move16(best);
        int worst = INT_MAX;
        for (int i = 0; i < WAYS; i++)
        {
            const u64 d = b->e[i].data.load(std::memory_order_relaxed);
            const int oldDepth = (int)((d >> 48) & 0x7F), age = (int)((generation - (d >> 58)) & 63);
            if ((b->e[i].key.load(std::memory_order_relaxed) ^ d) == hash)
            {
                if (type == None) return;
                if (!move) move = (u32)(d & 0xFFFF);
                if (type != Exact && age == 0 && oldDepth > depth + 3 + 2 * pv) return;           // that one says more
                e = &b->e[i]; break;
            }
            const int value = oldDepth - 8 * age;
            if (value < worst) { worst = value; e = &b->e[i]; }
        }
        const u64 data = (u64)move | (u64)(uint16_t)(int16_t)adjustMateDistance(score, ply) << 16 | (u64)(uint16_t)(int16_t)eval << 32 |
                         (u64)std::clamp(depth, 0, MAX_DEPTH) << 48 | (u64)type << 55 | (u64)pv << 57 | (generation & 63) << 58;
        e->data.store(data, std::memory_order_relaxed);
        e->key.store(hash ^ data, std::memory_order_relaxed);
    }
    inline bool strongBestMove(const Board& pos, Move& best) { Known k; best = strongProbe(pos.ZobristHash, 0, k) ? fromMove16(pos, k.move) : Move(); return !best.isNull(); }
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
        inline bool pawnPush(int flags, int from, int to, u64 noBulk, u64 searchedFrom)
        {
            const int sq = from ^ view.flip;
            if (!(((noBulk | searchedFrom) >> from) & 1) && !((ci.checkSquares[P::Pawn >> 2] >> to) & 1) &&
                view.quietGainAtMostAlpha(Ev::QuietGainMg[0][sq], Ev::QuietGainEg[0][sq]))
            {
                CHESSICAL_SELFCHECK(Check::quiets(current, flags, from, 1ULL << to, alpha);)
                count(1ULL);
                return false;
            }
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

    // ============================================================================================
    //  The selective search (UCI "Search" = Strong). It is built for playing games, not for exact values: it guesses which
    //  moves can't matter and searches those less deeply or not at all. Nothing of it runs in the exact mode, and nothing
    //  above is changed by it; it shares the board, the move generator, the evaluation and the hash table's memory.
    // ============================================================================================
public:
    struct Strong
    {
        static constexpr int NO_PIECE = 768, HIST_MAX = 16384, CORR_SIZE = 1 << 14, CORR_MAX = 1024, PAWN_SIZE = 512;
        struct Ply
        {
            int eval = 0, halfmoves = 0, cont = NO_PIECE, pvLength = 0, cutoffs = 0, reduced = 0;
            bool ttPv = false, inCheck = false;
            u64 threats = 0;                    // the squares the opponent attacks
            u64 lesser[3] = {};                 // ... with a piece worth less than a knight or bishop, a rook, a queen
            Move excluded, killers[2];
            Move pv[MAX_PLY + 1];
        };
        Ply ply[MAX_PLY + 3];
        int16_t quiet[2][4][64 * 64];           // [side][leaves an attacked square * 2 + arrives on one][from, to]
        int16_t capture[12][64][8];             // [piece][to][captured piece]
        int16_t cont[769][768];                 // [piece and square of an earlier move][of this one]
        int16_t pawns[PAWN_SIZE][768];          // [pawn structure][piece and square]
        int16_t corrPawn[2][CORR_SIZE], corrPieces[2][2][CORR_SIZE], corrMinor[2][CORR_SIZE];   // how far the evaluation was off in similar positions
        int16_t corrCont[769][768];             // ... and after the same two moves
        Move counter[769];
        u64 game = ~0ULL;                       // the game all this was learned in
        Move rootBest;                          // the best move of the running iteration so far (null: none has proven better)
        void forget()
        {
            std::memset((void*)quiet, 0, sizeof quiet); std::memset((void*)capture, 0, sizeof capture); std::memset((void*)cont, 0, sizeof cont);
            std::memset((void*)pawns, 0, sizeof pawns); std::memset((void*)corrPawn, 0, sizeof corrPawn); std::memset((void*)corrPieces, 0, sizeof corrPieces);
            std::memset((void*)corrMinor, 0, sizeof corrMinor); std::memset((void*)corrCont, 0, sizeof corrCont);
            for (auto& c : counter) c = Move();
        }
    };

    //called after reset(): this search is a selective one. rootHalfmoves: for the 50-move rule
    void makeSelective(int rootHalfmoves)
    {
        if (!strongState) strongState = std::make_unique<Strong>();
        Strong& S = *strongState;
        if (S.game != TT::gameKey) { S.forget(); S.game = TT::gameKey; }
        for (auto& p : S.ply) { p.excluded = p.killers[0] = p.killers[1] = Move(); p.cont = Strong::NO_PIECE; p.cutoffs = p.reduced = 0; p.ttPv = false; }
        S.ply[0].halfmoves = rootHalfmoves;
        S.rootBest = Move();
        selective = true;
        parallel = false;       // (the threads only share the hash table)
        if (Big::ready)
        {
            if (!bigCache) { bigCache = std::make_unique<Board::BigCache>(); }
            if (!bigCache->valid) Board::clearCache(*bigCache);
            positions[0].refreshBig(*bigCache);
        }
    }
    //the search was stopped in the middle of an iteration: a move that had already proven better, or none
    Move unfinishedBest() const { return selective ? strongState->rootBest : Move(); }

private:
    std::unique_ptr<Strong> strongState;
    std::unique_ptr<Board::BigCache> bigCache;
    bool selective = false;

    //the evaluation of strong mode, before anything learned is added: by its own network if there is one
    __attribute__((noinline)) void computeBig(int ply)
    {
        int p = ply;
        while (!positions[p - 1].BigReady) p--;
        for (; p <= ply; p++) positions[p].updateBig(positions[p - 1], *bigCache);
    }
    inline int strongRaw(int ply)
    {
        if (!Big::ready) return evaluationAt(ply);
        if (!positions[ply].BigReady) computeBig(ply);
        const int value = positions[ply].bigScore();
        CHESSICAL_SELFCHECK(Check::strongEvaluation(positions[ply], value);)
        return value;
    }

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
    static u32 minorIndex(const Board& b) { return mix(fold(fold(fold(b.Knights & b.White, b.Knights & b.Black), fold(b.Bishops & b.White, b.Bishops & b.Black)), b.Kings)); }
    static u32 piecesIndex(const Board& b, u64 side) { return mix(fold(fold(fold(b.Knights & side, b.Bishops & side), fold(b.Rooks & side, b.Queens & side)), b.Kings & side)); }

    //every square the opponent attacks, and which of them with a less valuable piece
    static void findThreats(const Board& b, Strong::Ply& p)
    {
        const bool white = b.SideToMove != WHITE;
        const u64 own = white ? b.White : b.Black, occ = b.White | b.Black, pawns = b.Pawns & own;
        u64 a = white ? ((pawns & 0xFEFEFEFEFEFEFEFEULL) << 7) | ((pawns & 0x7F7F7F7F7F7F7F7FULL) << 9) : ((pawns & 0xFEFEFEFEFEFEFEFEULL) >> 9) | ((pawns & 0x7F7F7F7F7F7F7F7FULL) >> 7);
        p.lesser[0] = a;
        for (u64 x = b.Knights & own; x; x = ClearLSB(x)) a |= KnightTargets[LSB(x)];
        for (u64 x = b.Bishops & own; x; x = ClearLSB(x)) a |= GetBishopTargets(occ, LSB(x));
        p.lesser[1] = a;
        for (u64 x = b.Rooks & own; x; x = ClearLSB(x)) a |= GetRookTargets(occ, LSB(x));
        p.lesser[2] = a;
        for (u64 x = b.Queens & own; x; x = ClearLSB(x)) a |= GetQueenTargets(occ, LSB(x));
        p.threats = a | KingTargets[LSB(b.Kings & own)];
    }

    //Static exchange evaluation: does the move win at least 'threshold' if both sides keep capturing on its square with
    //their least valuable piece?
    static bool seeAtLeast(const Board& b, const Move& m, int threshold)
    {
        const int special = m.flags >> 5;
        if (special >= 6) return threshold <= 0;                                     // castling
        const int to = m.to;
        const bool promotes = special >= 2, white = b.SideToMove == WHITE;
        const int arrives = promotes ? special : (m.flags & P::TypeMask) >> 2;       // (special 2 .. 5: knight .. queen, like the piece types)
        int swap = (special == 1 ? SeeValue[1] : SeeValue[m.target >> 2]) + (promotes ? SeeValue[special] - SeeValue[1] : 0) - threshold;
        if (swap < 0) return false;
        swap = SeeValue[arrives] - swap;
        if (swap <= 0) return true;
        const u64 toBit = 1ULL << to, diag = b.Bishops | b.Queens, orth = b.Rooks | b.Queens;
        u64 occ = (b.White | b.Black | toBit) ^ (1ULL << m.from);
        if (special == 1) occ ^= white ? toBit >> 8 : toBit << 8;
        const u64 whitePawns = (((toBit & 0xFEFEFEFEFEFEFEFEULL) >> 9) | ((toBit & 0x7F7F7F7F7F7F7F7FULL) >> 7)) & b.White;
        const u64 blackPawns = (((toBit & 0xFEFEFEFEFEFEFEFEULL) << 7) | ((toBit & 0x7F7F7F7F7F7F7F7FULL) << 9)) & b.Black;
        u64 attackers = ((whitePawns | blackPawns) & b.Pawns) | (KnightTargets[to] & b.Knights) | (KingTargets[to] & b.Kings) |
                        (GetBishopTargets(occ, to) & diag) | (GetRookTargets(occ, to) & orth);
        bool side = white, res = true;
        while (true)
        {
            side = !side;
            attackers &= occ & ~toBit;
            const u64 mine = attackers & (side ? b.White : b.Black);
            if (!mine) break;
            res = !res;
            int type = 1;
            u64 x = mine & b.Pawns;
            for (; !x; x = mine & b.BB[++type + 1]) {}
            if (type == 6) return (attackers & (side ? b.Black : b.White)) ? !res : res;     // the king can't capture a defended piece
            swap = SeeValue[type] - swap;
            if (swap < (int)res) break;
            occ ^= x & (0 - x);
            if (type == 1 || type == 3 || type == 5) attackers |= GetBishopTargets(occ, to) & diag;
            if (type == 4 || type == 5) attackers |= GetRookTargets(occ, to) & orth;
        }
        return res;
    }

    inline bool searchStopped() const { return abortPly != NO_ABORT || nodes >= maxNodes; }

    int strongCorrection(int ply) const
    {
        const Strong& S = *strongState;
        const Board& b = positions[ply];
        const int us = b.SideToMove == WHITE ? 0 : 1;
        int c = S.corrPawn[us][pawnIndex(b)] * Tune::S_CorrPawn + (S.corrPieces[us][0][piecesIndex(b, b.White)] + S.corrPieces[us][1][piecesIndex(b, b.Black)]) * Tune::S_CorrPieces +
                S.corrMinor[us][minorIndex(b)] * Tune::S_CorrMinor;
        if (ply > 1) c += S.corrCont[S.ply[ply - 2].cont][S.ply[ply - 1].cont == Strong::NO_PIECE ? 0 : S.ply[ply - 1].cont] * Tune::S_CorrCont;
        return c / 1024;
    }
    void learnCorrection(int ply, int bonus)
    {
        Strong& S = *strongState;
        const Board& b = positions[ply];
        const int us = b.SideToMove == WHITE ? 0 : 1;
        bonus = std::clamp(bonus, -Strong::CORR_MAX / 4, Strong::CORR_MAX / 4);
        learn(S.corrPawn[us][pawnIndex(b)], bonus, Strong::CORR_MAX);
        learn(S.corrPieces[us][0][piecesIndex(b, b.White)], bonus, Strong::CORR_MAX);
        learn(S.corrPieces[us][1][piecesIndex(b, b.Black)], bonus, Strong::CORR_MAX);
        learn(S.corrMinor[us][minorIndex(b)], bonus, Strong::CORR_MAX);
        if (ply > 1 && S.ply[ply - 1].cont != Strong::NO_PIECE) learn(S.corrCont[S.ply[ply - 2].cont][S.ply[ply - 1].cont], bonus, Strong::CORR_MAX);
    }
    //the evaluation with what was learned; 'raw' is the evaluation itself
    inline int corrected(int ply, int raw, int correction) const
    {
        return std::clamp(raw * (200 - strongState->ply[ply].halfmoves) / 200 + correction, -Ev::MaxEval, Ev::MaxEval);
    }

    //the same position earlier on this path or in the game, 50 moves without progress, or nobody can win
    bool strongDraw(int ply) const
    {
        const Board& b = positions[ply];
        const int reach = std::min(strongState->ply[ply].halfmoves, ply);
        for (int i = 4; i <= reach; i += 2) if (positions[ply - i].ZobristHash == b.ZobristHash) return true;
        if (gameHistory->contains(b.ZobristHash) && (!Tune::S_Threefold || std::count(gameHistory->keys.begin(), gameHistory->keys.end(), b.ZobristHash) >= 2)) return true;
        if (!(b.Pawns | b.Rooks | b.Queens) && std::popcount(b.Knights | b.Bishops) <= 1) return true;
        return false;
    }
    //Can the side to move go back to an earlier position with one move? Then it has at least a draw here. A move changes the
    //key by the same number in both directions, so the moves of all pieces but pawns are kept in a table by that number
    //(a cuckoo hash table, two places for each: the method of M. van Kervinck)
    struct Reversible
    {
        static constexpr int SIZE = 1 << 13;
        u64 key[SIZE] = {}; uint16_t squares[SIZE] = {};
        static inline int first(u64 k) { return (int)(k & (SIZE - 1)); }
        static inline int second(u64 k) { return (int)((k >> 16) & (SIZE - 1)); }
        Reversible()
        {
            for (int color : { P::White, P::Black })
                for (int type = P::Knight; type <= P::King; type += 4)
                    for (int a = 0; a < 64; a++)
                    {
                        const u64 to = type == P::Knight ? KnightTargets[a] : type == P::Bishop ? GetBishopTargets(0, a) : type == P::Rook ? GetRookTargets(0, a) : type == P::Queen ? GetQueenTargets(0, a) : KingTargets[a];
                        for (int b = a + 1; b < 64; b++)
                        {
                            if (!((to >> b) & 1)) continue;
                            u64 k = zPieceSquare(color | type, a) ^ zPieceSquare(color | type, b) ^ ZobristSide;
                            uint16_t sq = (uint16_t)(a | b << 8);
                            for (int i = first(k); ; i = i == first(k) ? second(k) : first(k)) { std::swap(key[i], k); std::swap(squares[i], sq); if (!k) break; }
                        }
                    }
        }
    };
    bool canRepeat(int ply) const
    {
        const int reach = strongState->ply[ply].halfmoves;
        if (reach < 3) return false;
        static const Reversible table;
        const std::vector<u64>& game = gameHistory->keys;                            // (the last one is the root)
        auto before = [&](int i) { return i <= ply ? positions[ply - i].ZobristHash : game[game.size() - 1 - (i - ply)]; };
        const int end = std::min(reach, ply + (int)game.size() - 1);
        const u64 now = positions[ply].ZobristHash;
        u64 other = now ^ before(1) ^ ZobristSide;
        for (int i = 3; i <= end; i += 2)
        {
            const u64 then = before(i);
            other ^= before(i - 1) ^ then ^ ZobristSide;
            if (other != 0) continue;                                                // (the opponent's pieces have to stand where they stood)
            const u64 k = now ^ then;
            const int j = table.key[Reversible::first(k)] == k ? Reversible::first(k) : Reversible::second(k);
            if (table.key[j] == k && !(Between[table.squares[j] & 63][table.squares[j] >> 8] & (positions[ply].White | positions[ply].Black))) return true;
        }
        return false;
    }

    inline int drawScore() const { return (int)(nodes & 2) - 1; }       // (never exactly the same: the search keeps looking for other ways)

    inline void strongPlayed(int ply, const Move& m)
    {
        auto* p = strongState->ply;
        played[ply] = m;
        p[ply].cont = pieceTo(m);
        p[ply + 1].halfmoves = m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? p[ply].halfmoves + 1 : 0;
    }

    inline int threatIndex(int ply, const Move& m) const { const u64 t = strongState->ply[ply].threats; return (int)((t >> m.from) & 1) * 2 + (int)((t >> m.to) & 1); }
    inline int quietScore(int ply, const Move& m, u32 pawnKey) const
    {
        const Strong& S = *strongState;
        const int pt = pieceTo(m);
        int s = S.quiet[positions[ply].SideToMove == WHITE ? 0 : 1][threatIndex(ply, m)][m.from * 64 + m.to] + S.pawns[pawnKey % Strong::PAWN_SIZE][pt] * Tune::S_PawnHist / 64;
        if (ply > 0) s += S.cont[S.ply[ply - 1].cont][pt];
        if (ply > 1) s += S.cont[S.ply[ply - 2].cont][pt];
        if (ply > 3) s += S.cont[S.ply[ply - 4].cont][pt] / 2;
        return s;
    }
    void learnQuiet(int ply, const Move& m, int bonus)
    {
        Strong& S = *strongState;
        const int pt = pieceTo(m);
        learn(S.quiet[positions[ply].SideToMove == WHITE ? 0 : 1][threatIndex(ply, m)][m.from * 64 + m.to], bonus, Strong::HIST_MAX);
        learn(S.pawns[pawnIndex(positions[ply]) % Strong::PAWN_SIZE][pt], bonus, Strong::HIST_MAX);
        if (ply > 0) learn(S.cont[S.ply[ply - 1].cont][pt], bonus, Strong::HIST_MAX);
        if (ply > 1) learn(S.cont[S.ply[ply - 2].cont][pt], bonus, Strong::HIST_MAX);
        if (ply > 3) learn(S.cont[S.ply[ply - 4].cont][pt], bonus, Strong::HIST_MAX);
    }
    inline int16_t& captureHistory(const Move& m) { return strongState->capture[pieceTo(m) >> 6][m.to][m.target >> 2]; }
    static inline int bonusFor(int d) { return std::min(Tune::S_Bonus * d - 60, Tune::S_BonusMax); }
    static inline int malusFor(int d) { return std::min(Tune::S_Malus * d - 60, Tune::S_MalusMax); }

    int strongQuiet(int ply, int alpha, int beta, MoveGen gen)
    {
        const Board& current = positions[ply];
        const bool pv = beta - alpha > 1;
        if (pv) strongState->ply[ply].pvLength = 0;
        nodes++;
        if (forcedCut(ply)) return strongRaw(ply);
        if (strongDraw(ply)) return drawScore();
        if (Tune::S_Repeat && alpha < 0 && canRepeat(ply)) { alpha = drawScore(); if (alpha >= beta) return alpha; }

        TT::Known tt;
        const bool hit = TT::strongProbe(current.ZobristHash, ply, tt);
        if (hit && !pv && TT::cuts(tt.type, tt.score, alpha, beta)) return tt.score;

        CHESSICAL_SELFCHECK(if (current.Safe) Check::notInCheck(current);)
        const bool inCheck = !current.Safe && current.isChecked(current.SideToMove);
        const int alpha0 = alpha;
        Board& nxt = positions[ply + 1];
        int best = -Ev::CheckmateScore, raw = TT::NO_EVAL;
        Move bestMove;

        if (inCheck)
        {
            const u64 evade = current.evasionTargets();
            CHESSICAL_SELFCHECK(Check::evasions(current, evade);)
            const int first = gen.collectCaptures(current, evade);
            scoreCaptures(first, gen.next);
            for (int i = first; i < gen.next; i++) scores[i] += 1 << 20;
            const int q = gen.collectQuiets(current, evade);
            if (q < gen.next)
            {
                findThreats(current, strongState->ply[ply]);
                const u32 pawnKey = pawnIndex(current);
                for (int i = q; i < gen.next; i++) scores[i] = quietScore(ply, moves[i], pawnKey);
            }
            bool any = false;
            for (int i = first; i < gen.next; i++)
            {
                pickBest(i, gen.next);
                const Move m = moves[i];
                if (any && best > -Ev::CheckmateBase && scores[i] < 1 << 19) break;         // one quiet way out that isn't mate is enough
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
            raw = hit && tt.eval != TT::NO_EVAL ? tt.eval : strongRaw(ply);
            const int correction = strongCorrection(ply);
            best = corrected(ply, raw, correction);
            const int stand = best;
            if (hit && TT::cuts(tt.type, tt.score, best, best + 1) && !Ev::isCheckmate(tt.score)) best = tt.score;
            if (best >= beta)
            {
                if (!hit) TT::strongStore(current.ZobristHash, 0, ply, TT::GreaterOrEqual, best, raw, false, Move());
                return best;
            }
            if (best > alpha) alpha = best;

            Board::CheckInfo ci;
            current.checkInfo(ci);
            //captures that can't lift the evaluation to alpha are left out. The gain is judged by the tables of the exact
            //evaluation, so this bound is certain only for that evaluation itself, not for strong mode's network
            const int bound = Big::ready ? alpha - stand + ((current.SideToMove * current.Eval.scaled()) >> Ev::PhaseShift) + Ev::NetLimit - Tune::S_DeltaBig
                                         : alpha - correction - Tune::S_Delta;     // (a margin: that evaluation isn't corrected)
            Board::LeafView view(*this, current, ply, std::clamp(bound, -Ev::MaxEval, Ev::MaxEval));
            const int first = leafCaptures(current, gen, view, ci), end = gen.next;
            const u64 testMask = current.legalityTestMask();
            for (int i = first; i < end; i++)
            {
                pickBest(i, end);
                const Move m = moves[i];
                const bool noCheck = Board::givesNoCheck(m, ci);
                if (!Big::ready && noCheck && view.atMostAlpha(tablesAfter(scores[i]), m)) continue;
                if (!seeAtLeast(current, m, Tune::S_QSee)) continue;
                if (!nxt.playSearch(current, m, Board::needsTest(m, testMask), true)) continue;
                nxt.Safe = noCheck;
                strongPlayed(ply, m);
                const int s = -strongQuiet(ply + 1, -beta, -alpha, gen);
                if (searchStopped()) return 0;
                if (s > best) { best = s; if (s > alpha) { alpha = s; bestMove = m; if (pv) strongPV(ply, m); if (s >= beta) break; } }
            }
        }
        TT::strongStore(current.ZobristHash, 0, ply, best >= beta ? TT::GreaterOrEqual : best > alpha0 ? TT::Exact : TT::LessOrEqual, best, raw, pv, bestMove);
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
        const int cameReduced = ply > 0 ? S.ply[ply - 1].reduced : 0;
        if (ply > 0) S.ply[ply - 1].reduced = 0;
        if (pv) here.pvLength = 0;
        nodes++;
        if (forcedCut(ply)) return strongRaw(ply);
        if (!root)
        {
            if (strongDraw(ply)) return drawScore();
            if (Tune::S_Repeat && alpha < 0 && canRepeat(ply)) { alpha = drawScore(); if (alpha >= beta) return alpha; }
            alpha = std::max(alpha, Ev::checkmate(ply));
            beta = std::min(beta, -Ev::checkmate(ply + 1));
            if (alpha >= beta) return alpha;
        }

        TT::Known tt;
        const bool hit = !singular && TT::strongProbe(current.ZobristHash, ply, tt);
        Move bm = hit ? TT::fromMove16(current, tt.move) : Move();
        const Move previous = ply > 0 ? played[ply - 1] : Move();
        if (!bm.isNull()) TT::prefetch(current.hashAfter(bm));
        if (hit && !pv && tt.depth >= d && here.halfmoves < 90 && TT::cuts(tt.type, tt.score, alpha, beta) && (d > 5 || !Tune::S_TTCutNode || cutNode == (tt.score >= beta)))
        {
            if (tt.score >= beta && !bm.isNull() && bm.isQuiet() && Tune::S_TTHist) { findThreats(current, here); learnQuiet(ply, bm, bonusFor(d) * Tune::S_TTHist / 100); }
            return tt.score;
        }
        if (!singular) here.ttPv = pv || (hit && tt.pv);
        if (root && bm.isNull()) bm = pvBuffer[0];
        const bool ttCapture = !bm.isNull() && !bm.isQuiet();

        CHESSICAL_SELFCHECK(if (current.Safe) Check::notInCheck(current);)
        const bool inCheck = !current.Safe && current.isChecked(current.SideToMove);
        if (!root && here.halfmoves >= 100) return inCheck && !hasLegalMove(ply, gen) ? Ev::checkmate(ply) : 0;

        S.ply[ply + 1].killers[0] = S.ply[ply + 1].killers[1] = Move();
        S.ply[ply + 2].cutoffs = 0;
        int correction = 0, eval = 0, raw = TT::NO_EVAL;
        bool improving = false, worsening = false;
        here.inCheck = inCheck;
        if (inCheck) here.eval = NO_EVAL;
        else
        {
            if (!singular)
            {
                raw = hit && tt.eval != TT::NO_EVAL ? tt.eval : strongRaw(ply);
                correction = strongCorrection(ply);
                here.eval = corrected(ply, raw, correction);
                if (!hit) TT::strongStore(current.ZobristHash, 0, ply, TT::None, 0, raw, here.ttPv, Move());
            }
            eval = here.eval;
            if (hit && TT::cuts(tt.type, tt.score, eval, eval + 1) && !Ev::isCheckmate(tt.score)) eval = tt.score;
            const int before = ply >= 2 && S.ply[ply - 2].eval != NO_EVAL ? S.ply[ply - 2].eval : ply >= 4 ? S.ply[ply - 4].eval : NO_EVAL;
            improving = before != NO_EVAL && here.eval > before;
            if (ply > 0 && S.ply[ply - 1].eval != NO_EVAL)
            {
                worsening = here.eval > 5 - S.ply[ply - 1].eval;                        // the opponent's last move made it worse for them
                //a quiet move that made the evaluation better than it was: worth trying earlier next time
                if (Tune::S_EvalHist && !singular && !previous.isNull() && previous.isQuiet())
                {
                    const int gain = std::clamp(-(S.ply[ply - 1].eval + here.eval) * Tune::S_EvalHist, -1400, 1400);
                    learn(S.quiet[current.SideToMove == WHITE ? 1 : 0][threatIndex(ply - 1, previous)][previous.from * 64 + previous.to], gain, Strong::HIST_MAX);
                }
            }
        }
        const u64 own = current.SideToMove == WHITE ? current.White : current.Black;
        const bool pieces = (own & ~(current.Pawns | current.Kings)) != 0;

        if (Tune::S_Hindsight && !singular && !root && !inCheck)
        {
            if (cameReduced >= 48 && !worsening) d++;                                       // the reduction was too much
            else if (cameReduced >= 16 && d >= 2 && S.ply[ply - 1].eval != NO_EVAL && here.eval + S.ply[ply - 1].eval > 110) d--;
        }

        if (!pv && !inCheck && !singular)
        {
            //far above beta already: it will hold
            if (d <= Tune::S_RfpDepth && !(Tune::S_RfpPv && here.ttPv) && !Ev::isCheckmate(beta) && eval < Ev::MaxEval &&
                eval - Tune::S_Rfp * (d - improving) + (worsening ? Tune::S_RfpWorse : 0) >= beta && eval >= beta && (bm.isNull() || ttCapture || !Tune::S_RfpMove)) return (2 * beta + eval) / 3;
            //far below alpha: only captures could help
            if (d <= 4 && !Ev::isCheckmate(alpha) && eval + Tune::S_Razor * d * d + Tune::S_RazorBase < alpha)
            {
                const int s = strongQuiet(ply, alpha, alpha + 1, gen);
                if (searchStopped()) return 0;
                if (s <= alpha) return s;
            }
            //the opponent may move twice, and it still isn't enough
            if (d >= 2 && (cutNode || !Tune::S_NullCut) && eval >= beta && here.eval >= beta - 20 * d + Tune::S_NullMargin && pieces && !previous.isNull() && !Ev::isCheckmate(beta))
            {
                const int r = Tune::S_NullBase + d / 3 + std::min((eval - beta) / Tune::S_NullDiv, 3);
                Board& nxt = positions[ply + 1];
                if (!Big::ready) needNet(ply); else if (!current.BigReady) computeBig(ply);
                nxt = current;
                nxt.SideToMove = -current.SideToMove;
                nxt.ZobristHash ^= ZobristSide;
                if (nxt.EnPassant) { nxt.ZobristHash ^= ZobristFlags[LSB(nxt.EnPassant)]; nxt.EnPassant = 0; }
                nxt.Last = Move(); nxt.Safe = true;
                TT::prefetch(nxt.ZobristHash);
                played[ply] = Move(); here.cont = Strong::NO_PIECE; S.ply[ply + 1].halfmoves = 0;      // (0: no repetition across a null move)
                const int s = -strong(ply + 1, d - r, -beta, -beta + 1, false, gen);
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
        }
        if (d >= Tune::S_IirDepth && bm.isNull() && (pv || cutNode) && !singular) d--;             // no idea what to try first: find out with less effort

        Board::CheckInfo ci;
        current.checkInfo(ci);
        const u64 testMask = inCheck ? ~0ULL : current.legalityTestMask(), evade = inCheck ? current.evasionTargets() : ~0ULL;
        CHESSICAL_SELFCHECK(if (inCheck) Check::evasions(current, evade);)

        //a good capture that beats beta by a lot in a shallower search
        const int high = beta + Tune::S_ProbCut - (improving ? 30 : 0);
        if (!pv && !inCheck && !singular && d >= Tune::S_ProbDepth && !Ev::isCheckmate(beta) && !(hit && tt.type != TT::None && tt.score < high))
        {
            MoveGen g = gen;
            const int first = g.collectCaptures(current);
            scoreCaptures(first, g.next);
            for (int i = first; i < g.next; i++)
            {
                pickBest(i, g.next);
                const Move m = moves[i];
                if (!seeAtLeast(current, m, std::max(1, high - here.eval))) continue;
                if (!positions[ply + 1].playSearch(current, m, Board::needsTest(m, testMask), true)) continue;
                positions[ply + 1].Safe = Board::givesNoCheck(m, ci);
                strongPlayed(ply, m);
                int s = -strongQuiet(ply + 1, -high, -high + 1, g);
                if (s >= high && !searchStopped() && d > 4) s = -strong(ply + 1, d - 4, -high, -high + 1, !cutNode, g);
                if (searchStopped()) return 0;
                if (s >= high) { TT::strongStore(current.ZobristHash, d - 3, ply, TT::GreaterOrEqual, s, raw, here.ttPv, m); return Ev::isCheckmate(s) ? s : s - (high - beta); }
            }
        }

        const int alpha0 = alpha;
        const Move counterMove = ply > 0 ? S.counter[S.ply[ply - 1].cont] : Move();
        Board& nxt = positions[ply + 1];
        findThreats(current, here);
        const u32 pawnKey = pawnIndex(current);
        int best = -Ev::CheckmateScore, count = 0, triedQuiets = 0, triedCaptures = 0;
        Move bestMove, quietsTried[64], capturesTried[32];
        const int firstMove = gen.next;
        int next = firstMove, end = firstMove, badFirst = 0, bad = 0;
        enum { Hash, GenCaptures, GoodCaptures, GenQuiets, QuietMoves, Bad, Done } stage = bm.isNull() ? GenCaptures : Hash;
        bool skipQuiets = false, picked = false;            // picked: the best of the remaining moves is already in front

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
                if (!picked) pickBest(next, end);
                picked = false;
                order = scores[next]; m = moves[next++];
                if (m == bm) continue;
                if (!seeAtLeast(current, m, -order / 64)) { moves[badFirst + bad] = m; scores[badFirst + bad] = order; bad++; continue; }
            }
            else if (stage == GenQuiets)
            {
                if (skipQuiets) { stage = Bad; next = badFirst; end = badFirst + bad; continue; }
                next = gen.collectQuiets(current, evade); end = gen.next;
                scoreStrongQuiets(ply, next, end, ci, counterMove, pawnKey);
                stage = QuietMoves; continue;
            }
            else if (stage == QuietMoves)
            {
                if (next == end || skipQuiets) { stage = Bad; next = badFirst; end = badFirst + bad; continue; }
                if (!picked) pickBest(next, end);
                picked = false;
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
            const int history = quiet ? quietScore(ply, m, pawnKey) : captureHistory(m);
            // ---- moves that hardly ever matter are skipped
            if (!root && best > -Ev::CheckmateBase && pieces)
            {
                const int lmrDepth = std::max(0, d - (reduction(d, count + 1) - history * 16 / Tune::S_HistDiv2) / 16);
                if (quiet)
                {
                    if (count >= (Tune::S_LmpBase + d * d) / (improving ? 1 : 2)) skipQuiets = true;
                    if (!inCheck && noCheck && lmrDepth <= 9 && here.eval + Tune::S_FutBase + Tune::S_Fut * lmrDepth <= alpha) { skipQuiets = true; continue; }
                    if (lmrDepth <= 5 && history < -Tune::S_HistPrune * d) continue;
                    if (m.flags < 32 && lmrDepth <= 9 && !seeAtLeast(current, m, -Tune::S_SeeQuiet * lmrDepth * lmrDepth)) continue;
                }
                else
                {
                    if (!inCheck && noCheck && lmrDepth <= 6 && stage == Bad && here.eval + Tune::S_FutCapture + Tune::S_FutCapture * lmrDepth + SeeValue[m.target >> 2] <= alpha) continue;
                    if (stage == Bad && d <= 9 && !seeAtLeast(current, m, -Tune::S_SeeCapture * d)) continue;
                }
            }

            // ---- is the hash move the only good one? Then it is searched deeper
            int extension = 0;
            if (!root && !singular && m == bm && hit && d >= Tune::S_SingularDepth + (here.ttPv ? 1 : 0) && ply < 2 * depth && tt.depth >= d - 3 &&
                (tt.type == TT::Exact || tt.type == TT::GreaterOrEqual) && !Ev::isCheckmate(tt.score))
            {
                const int target = tt.score - d * (here.ttPv && !pv ? 2 : 1) * Tune::S_Singular / 16;
                here.excluded = m;
                const int s = strong(ply, (d - 1) / 2, target - 1, target, cutNode, gen);
                here.excluded = Move();
                if (searchStopped()) return 0;
                if (s < target) extension = 1 + (!pv && s < target - Tune::S_Double) + (!pv && quiet && s < target - Tune::S_Triple);
                else if (s >= beta && !Ev::isCheckmate(s)) return s;                          // several moves beat beta
                else if (tt.score >= beta) extension = -Tune::S_Negative;
                else if (cutNode) extension = -2;
            }

            if (!nxt.playSearch(current, m, Board::needsTest(m, testMask), true)) continue;
            nxt.Safe = noCheck;
            count++;
            strongPlayed(ply, m);
            //the table's entry for the next move: requested now, it is there when that move's turn comes
            if (next < end && (stage == GoodCaptures || (stage == QuietMoves && !skipQuiets) || stage == Bad)) { if (stage != Bad) { pickBest(next, end); picked = true; } TT::prefetch(current.hashAfter(moves[next])); }
            const i64 nodesBefore = nodes;
            int newDepth = d - 1 + extension;
            int s;
            if (d >= 2 && count > 1 + (root ? 1 : 0))
            {
                int r = reduction(d, count);
                if (!quiet) r = r * Tune::S_LmrCapture / 100;
                if (here.ttPv) r -= Tune::S_LmrPv + (hit && tt.type != TT::None && tt.score > alpha ? 8 : 0);
                if (cutNode) r += Tune::S_CutNode;
                if (!improving) r += Tune::S_LmrImprove;
                if (ttCapture) r += Tune::S_LmrTTCap;
                if (!noCheck) r -= Tune::S_LmrCheck;
                if (S.ply[ply + 1].cutoffs > 2) r += Tune::S_LmrCutoffs;
                if (quiet && order >= 30000) r -= Tune::S_LmrKiller;
                r -= std::abs(correction) * Tune::S_LmrCorr / 16;
                r -= quiet ? history * 16 / Tune::S_HistDiv : history * 16 / (Tune::S_HistDiv / 2);
                const int reduced = std::clamp(newDepth - r / 16, 1, std::max(1, newDepth + (pv ? 1 : 0)));
                here.reduced = (newDepth - reduced) * 16;
                s = -strong(ply + 1, reduced, -alpha - 1, -alpha, true, gen);
                here.reduced = 0;
                if (s > alpha && reduced < newDepth && !searchStopped())
                {
                    newDepth += (s > best + Tune::S_Deeper + 2 * newDepth) - (s < best + 8);
                    if (newDepth > reduced) s = -strong(ply + 1, newDepth, -alpha - 1, -alpha, !cutNode, gen);
                    if (quiet && !searchStopped() && (s <= alpha || s >= beta)) learnContinuation(ply, m, s <= alpha ? -malusFor(newDepth) : bonusFor(newDepth));
                }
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
                        const int bonus = bonusFor(d + (best > beta + 60 ? 1 : 0)), malus = malusFor(d);
                        if (quiet)
                        {
                            if (here.killers[0] != m) { here.killers[1] = here.killers[0]; here.killers[0] = m; }
                            if (ply > 0) S.counter[S.ply[ply - 1].cont] = m;
                            learnQuiet(ply, m, bonus);
                            for (int i = 0; i < triedQuiets; i++) learnQuiet(ply, quietsTried[i], -malus);
                        }
                        else learn(captureHistory(m), bonus, Strong::HIST_MAX);
                        for (int i = 0; i < triedCaptures; i++) learn(captureHistory(capturesTried[i]), -malus, Strong::HIST_MAX);
                        break;
                    }
                    if (d > 2 && d < 12 && !Ev::isCheckmate(s) && Tune::S_AlphaDepth) d -= 1;      // the others are less likely to be better still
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
            //nothing worked here: the move that led to this position was a good one
            if (type == TT::LessOrEqual && !previous.isNull() && previous.isQuiet() && Tune::S_PriorBonus) learnQuiet(ply - 1, previous, bonusFor(d) * Tune::S_PriorBonus / 100);
            if (type == TT::LessOrEqual) here.ttPv = here.ttPv || (ply > 0 && S.ply[ply - 1].ttPv && d > 3);
            TT::strongStore(current.ZobristHash, d, ply, type, best, raw, here.ttPv, bestMove);
            //what did the evaluation miss here? (only what the search says for sure, and not what a capture wins)
            if (!inCheck && (bestMove.isNull() || bestMove.isQuiet()) && !Ev::isCheckmate(best) &&
                (type == TT::Exact || (type == TT::GreaterOrEqual ? best > here.eval : best < here.eval)))
                learnCorrection(ply, (best - here.eval) * d / 8);
        }
        return best;
    }

    void learnContinuation(int ply, const Move& m, int bonus)
    {
        Strong& S = *strongState;
        const int pt = pieceTo(m);
        if (ply > 0) learn(S.cont[S.ply[ply - 1].cont][pt], bonus, Strong::HIST_MAX);
        if (ply > 1) learn(S.cont[S.ply[ply - 2].cont][pt], bonus, Strong::HIST_MAX);
    }

    void scoreStrongQuiets(int ply, int first, int end, const Board::CheckInfo& ci, const Move& counterMove, u32 pawnKey)
    {
        const Strong::Ply& here = strongState->ply[ply];
        for (int i = first; i < end; i++)
        {
            const Move& q = moves[i];
            const int type = (q.flags & P::TypeMask) >> 2;
            int s = quietScore(ply, q, pawnKey);
            if (q == here.killers[0]) s += 60000; else if (q == here.killers[1]) s += 50000; else if (q == counterMove) s += 40000;
            if (q.flags >= P::KnightPromotion && q.flags < P::CastleShort) s += (q.flags & 0xE0) == 160 ? 200000 : -200000;
            if ((ci.checkSquares[type] >> q.to) & 1) s += Tune::S_OrderCheck * 100;
            if (type >= 2 && type <= 5)
            {
                static const int worth[6] = { 0, 0, 40, 40, 70, 110 };
                const u64 t = here.lesser[type <= 3 ? 0 : type - 3];
                s += (((t >> q.from) & 1) - ((t >> q.to) & 1)) * worth[type] * Tune::S_OrderThreat;
            }
            scores[i] = s;
        }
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

    //the selective search: its iterations are short, so it simply stops after one when enough time is used
    //(S_TimeEarly: the share of the target, in %, that the first move gets; it grows to all of it at move 25)
    void goSelective(int maxDepthLimit, int timeLeft, int increment, int movesToGo, int movesPlayed, int overheadMs)
    {
        begin(GameClock, maxDepthLimit);
        const double left = std::max(1, timeLeft - overheadMs), n = movesToGo > 0 ? std::min(movesToGo, Tune::S_TimeDiv) : Tune::S_TimeDiv;
        const double early = movesToGo > 0 ? 1 : (Tune::S_TimeEarly + (100 - Tune::S_TimeEarly) * std::min(movesPlayed, 25) / 25.0) / 100;
        const double target = std::min((left / n + Tune::S_TimeInc / 100.0 * std::max(0, increment)) * early, 0.7 * left);
        optUs = (i64)(1000 * target);
        hardUs.store((i64)(1000 * std::min(Tune::S_TimeMost / 100.0 * target, 0.75 * left)));
    }
    //'factor': how much of the target this position deserves
    bool selectiveDeeper(int completedDepth, double factor) const
    {
        if (stopped.load() || completedDepth >= maxDepth) return false;
        if (mode_ == Unlimited) return true;
        const i64 el = elapsedUs();
        return el < hardUs.load() && (mode_ == MoveTime || el < (i64)(optUs * factor * Tune::S_TimeSoft / 100));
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

    void reset() { stop(); TT::newGame(); lastHistory.clear(); lastScoreAt = -10; }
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
        if (strong) time.goSelective(maxDepth, timeLeft, increment, movesToGo, (int)history.size() / 2, moveOverhead);
        else time.goClock(maxDepth, timeLeft, increment, movesToGo, (int)history.size() / 2, moveOverhead);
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
        lastScore = sideToMove() * publishedScore; lastScoreAt = (int)history.size();
        uciWrite("bestmove " + moveName(best));
        stopAllHelpers();       // the next search uses their search states
    }

    //the selective search on a game clock: less time when the best move is clear, more when it isn't or when the score falls
    double timeFactor()
    {
        std::lock_guard<std::mutex> lock(resultMutex);
        double f = std::max(Tune::S_TimeStable - Tune::S_TimeStep * stableIterations, 75) / 100.0 *
                   std::clamp(Tune::S_TimeNodes - Tune::S_TimeShare * mainSearch->bestMoveShare(), 65.0, 170.0) / 100.0;
        if (!iterations.empty() && !Ev::isCheckmate(iterations.back().score))
        {
            const int now = iterations.back().score, then = iterations.size() > 3 ? iterations[iterations.size() - 4].score : now;
            double fall = Tune::S_TimeFallNow * (then - now) / 1000.0;
            if (lastScoreAt + 2 == (int)history.size() && !Ev::isCheckmate(lastScore)) fall += Tune::S_TimeFall * (lastScore - now) / 1000.0;   // (the score of the move before)
            f *= std::clamp(1 + fall, 0.65, 1.7);
        }
        return f;
    }
    int lastScore = 0, lastScoreAt = -10;       // the score of the last search and the length of the game then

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
        publishedPV = s.principalVariation();
        publishedScore = s.score;
        if (!publishedPV.empty()) { stableIterations = s.depth > 1 && best == publishedPV[0] ? stableIterations + 1 : 0; best = publishedPV[0]; }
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
        while (open && (int)full.size() < depth && (strong ? TT::strongBestMove(position, m) : TT::getBestMove(position, m) && MoveGen::fits(position, m))) open = extend(m);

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
    else if (name == "t_mless") Tune::MovesLess = std::max(0, std::atoi(value.c_str()));
    else if (name == "t_start") Tune::TimeStart = std::max(100, std::atoi(value.c_str()));
    else if (name == "t_hard") Tune::TimeHard = std::max(100, std::atoi(value.c_str()));
    else if (name == "t_changed") Tune::TimeChanged = std::max(10, std::atoi(value.c_str()));
    else if (name == "t_stable") Tune::TimeStable = std::max(10, std::atoi(value.c_str()));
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
                int sq = side ? square[k] ^ 56 : square[k], home = side ? king[side] ^ 56 : king[side];
                if ((king[side] & 7) >= 4) { sq ^= 7; home ^= 7; }
                const int16_t* row = Ev::Features[Ev::Areas > 1 ? Ev::KingArea[home] : 0][(color == side ? 0 : 384) + type * 64 + sq];
                for (int i = 0; i < Ev::Hidden; i++) neuron[side][i] = (int16_t)(neuron[side][i] + row[i]);
            }
        }
        const int us = b.SideToMove == WHITE ? 0 : 1;
        const int set = Ev::OutputSets > 1 ? std::min((count - 2) * Ev::OutputSets / 31, Ev::OutputSets - 1) : 0;
        int out = Ev::OutputBias[set];
        for (int i = 0; i < Ev::Hidden; i++)
        {
            const int own = std::clamp((int)neuron[us][i], 0, 255), other = std::clamp((int)neuron[us ^ 1][i], 0, 255);
            out += own * own * Ev::Output[set][0][i] + other * other * Ev::Output[set][1][i];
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
    static void strongEvaluation(const Board& b, int value)       // (the long way: every piece, every neuron, in 64 bits)
    {
        const int us = b.SideToMove == WHITE ? 0 : 1, set = std::min((std::popcount(b.White | b.Black) - 2) * Big::Sets / 31, Big::Sets - 1);
        i64 out = Big::OutputBias[set];
        for (int side = 0; side < 2; side++)
        {
            const int king = LSB(b.Kings & b.BB[side]), turn = (side ? 56 : 0) + ((king & 7) >= 4 ? 7 : 0), area = Big::KingArea[king ^ turn];
            for (int i = 0; i < Big::Hidden; i++)
            {
                int n = Big::Bias[i];
                for (int sq = 0; sq < 64; sq++)
                    if (const int piece = b.getPiece(sq)) n += Big::Features[area][((piece & P::ColorMask) == P::White) == (side == 0) ? ((piece >> 2) - 1) * 64 + (sq ^ turn) : 384 + ((piece >> 2) - 1) * 64 + (sq ^ turn)][i];
                n = std::clamp(n, 0, 255);
                out += (i64)n * n * Big::Output[set][side == us ? 0 : 1][i];
            }
        }
        check(Evaluations, value == (int)std::clamp<i64>(out * Big::Multiplier >> Big::Shift, -Ev::MaxEval, Ev::MaxEval), "strong mode's evaluation", b);
    }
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
#ifdef CHESSICAL_NETFILE   // builds for experiments: strong mode's network from a file
    if (const char* file = std::getenv("CHESSICAL_STRONG_NET")) if (!Big::load(file)) { std::printf("info string %s doesn't fit\n", file); return 1; }
#endif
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

#ifndef CHESSICAL_LEVEL    // (a tool that includes this file defines it as 1, see tools/)
#define CHESSICAL_LEVEL 0
#endif
#if __INCLUDE_LEVEL__ == CHESSICAL_LEVEL   // (this file includes itself, see the top)
// ------------------------------------------------------------------------------------------------
//  The evaluation network: size, tables, features, bias, output weights (format: Ev::readNetwork), trained on games that
//  Chessical played against itself
// ------------------------------------------------------------------------------------------------
extern const char CHESSICAL_NETWORK[] =
"jAEkAQBAEAQBAEAQCoIEiiyKIaAzGUPxUGYaB9GwUQzCMRBEFQVxTEYIQdDYPBGEkRBBCUIg5D4NxAEUWwsBgOA2B8LBUFoJBAEAQBAEAQBAEAiTANo90blgZhYIAPpJiTUeJePVDCDUhJGS8mFM6T"
"UXIiRQjdJKQ0mIzR2glECJUUovROjFC55oHQkhxDqF0Ln0bx+ICP9AKDTyO0uzjOk8jyPY6jFPY9kBHAdpyIiQqh1HqREZpCRwkNGCOUoJOTem5PCYUoI5SAlZLiWUvpHSMi5HKTEnpOSOjtFqNkfJ"
"BSCj9ICOUeo5R2jRF6NkbJBRyhpEyHUSIbQ8iVEC0lsLiXIuZei5V2q+V8tNbS3FwLSWwp1WitFmrVWcsdWqhVHqmVSqlVar1Lp5UCoRRCh1EqaUEm9Pqf08J9T+p5O6Xk6J8TsnxQykEup0UEoVRK"
"jVAKHTk4kcfubnMTnZ0i5pczuRHHrkhyK5YcvuSnNbkJyG5EcpuZnODnpzW47cbOPHIbkFyo5JcqOMXErjVxu4ycaOP3H7ihxk4scYOMnG7j9x44tcaOMnFzjBx+5FceOJHETiBxW4icOOJ3DobjmL"
"QtDkM43B6H4micN4tB6FgNhGDoYiIIIagbDMJw5DMLxHFMMw1IESx-LEnSpHEnQ7D8iShKkkxJDMOgIDskyDEEDg0AIRgWH0Lw5FAVpIAgCAIAgCAIAgIrSAik9T8RekBFB8nscRomWbB3HYVpSkwQ"
"BBEgUhSEWRA6jaNw6kGQRBkCNo6joN47D4SxHkUSBEkAQZDCAIAgCAIAgCAIB-IqSWktIaRkWnYjBKCSEnpQSIlhFCQkqJjTImFLqVUcJITGnVOScU3JkSEkRLqdE4J3TsllIKN0oJkTinJMKT0cor"
"R8k9L6V0mpERQgxDaQUfo-SEhxA6fE6J0UAntOib09pgT+npPieE+qDS+mNQChE9p5T+oBM6cVCqBUYoxPihE4JiT2otRKiFFp9TUmxO6ilCqHUOnZNCbU2J1TynROia0zJ1TalVNqbkrpqTczszcz"
"ezWzWzUzOzSz60Izwz2zuzmzuzi0E0Cz2zqzizizmzu0E0Q0Az2z0z0z0zqz2z2z8zyz2z6zizozczczmzmzozay+zOzSzSzIzYzQzAy+zYy2zMzKzOzKzOzIys87vPb0O9NPRjz085vOLzg9LvV71"
"k9aPVT0g81POD0i9TvVj1i9WvQTze84vST1Y9bvYL1C9OvNryo8-PRj1G9RPTbz085PLDym9APO7zk86vKzyS8bPG7x+8hvIjxk8EvEzxk8TPDjwq8MPCzwK8ViBBMHAUAwJgCHMChCD4LA0FgXgqC"
"YfhmFAUBoJATgQFIVhMFIXhWBoEQcDoQhAD4JAJCECggCwLAmAwHwtBUAASA4BQZDUNRJE8QxhEEWRtO-CFueOOPHrB6azzWEjh2ng0c+UdV16XlKXDtx2roHCSwpkXRg0eV9ZYdr3Ooj0634O+HXX"
"fTYwlPHFibTtQ9+e9OPCFyg12gicwtyxgHS+M71w5u-OXJGSx4H17BwLhq+uB8d68eVYn24WTi1M+G+18N+kMcOOnbkb88rGRSt1ot7wttwlBjKCcsKZ8HfDjmXHXl058ek1wHhp1j13KW2++R8eC3"
"Sh5dj4BpwyCeJpzrnPPHplDtw6kFpQljw3fjOYYYW6JbAm5wxC6nrYIw6Y8et9xrmE3Th2oW2OhynDDTDltj2hDTbtlj0JNsX58eoYYJ24dH10NYpdHx54QxXq3Tk3DBHG53bfbE5NpC2cOD6NtfTk"
"nPSGnZ4Z6A-Wc3wDhLMIdXjfppZdNk436nLmuHZtYY3e+nbflgRV3y3PA6a3hxXGOFchpQOHAN7z2l2gsJF2RcM+e0Y48MzzsFo424lvny6ym9Q34Py7GijHhmWeuycZ4NLd7ct25lK4NbaBw59Ncj"
"zO1+3N8KZllB+PUq15acDdahw7YNtOfHQNWxoW984Za9eGPDbpgl7DvXTlhoGcIa89LsL44at13xLG1ueYdY78yNrBbmenHSYy59ur1y59b0PjXgcpgmt583h04672VBnTbrbhKcr1a9adumHTfJMq"
"bBrHYu3S96ZyHQ+28IZXny5dry5IR8BpDAlhPdBDWWqmahdhYRihgmmsdBVUd6a0KnXU+MqFjrsFXIItR3gEl1M0Eci0IiglZTGShjoQiNFBMVwIUIlorKmKuRU1N0JQMdTMWCyVYo3jKctMpKmMgl"
"MmCm4NNs0ibRjmuiuK6qqViSKodOE9YKIpmS2ShPPdCh1hK0tPJLdMS6Ytb2tsubBYSZ1sdwLRPgrtmqphuOhYiPKidlkUQXvphorU0jDOUo9iqILjjZcdGyc8Q7cqrnzxN2wEefB6S4c9ONEr1IdI"
"9OeusLa526dss9tOI9B5v1o2B6c7S2nsnAAhZ6B03nwryAKPQ+cGLk95BXXjGodZw25U68kJcIbx2x31vivLkOLtymHTPBOPXJ8+g9OozlQqh1rtKG9eWq64MvBOD668evTbAkqWWnU9b5rw4b4YQt"
"jsHBj6ZdaaC6aYdg6abdrUx5yzvnWu9s558lri1CvxwDh14HmIGTZtppzcNw0Vta78TKsKHk8o7X3nfnlhn22utNDR+l78tgPgc6OE9H5cK9ct+PbXnhSVra9AKnHrfbba3WqP10sPPeyccelue2GA"
"9dNZRDrjPgQVynradNQ4YXgk96850TfhuScNp5Qy5FHSe54RfHDe+MdaPhyKPajRrxxptvcuYcsg7XvYuANjy6S6LyWFbt0wsOzKOA9earvkfTFbc68YNxbWWzz68sC5GvBFltsiIPB+W-TTk-C0N9"
"UaeI10j21reVQzpDTHTilMDyiYAJDqPQOHXCIS68tN58OtOQsGO8CY4cq1yBa7iTs+k5dcOb4nvz4duPLj22DPDTPDVIWvGXaOYah0PPjxBtpjwpvO+0ra8eC6D2wCXDHnhLnjrrKmnGq5Rr23HnPp"
"SKZY8o4dIZWHmRbUvZsNcIY8ccsOCde3O-O+fHlHrHLjy5QgNOOTXwxHmnTjjxOBzsdVyxrp2AFvHfY7Y9tttFsfZMKQlCcIby2jDhpl1bpSW8NSHTj14dpvx40thTQ9j6cm4Wl2wOo61558Q47cNM"
"7b9utBx5TZyjwXcsOvBuTDTcOO-JIbl0aidOmGnOXHnrjzxm1huGeHJeUl59IsM7ZadMKI3CfHNenIOGsUrHHgnLhxwJbDt11hWR84PvY9oY4ArZXlk+xnx5gfaqE+lt4Ic89tt4HTgQJjOYdVTjBA"
"4UBjsiSsgY+8JidhEaAkXrxccFckEo2YZI-wb9AkaCpBBOYPwBQCEAKBsrkIyljif++U5MhHIhHLRVMgMcJEFuC8QMh2iLyKXBrdQpBI04YSOCc+we0pFwolVUUPQR43wFWp8JGN7+BWWrNGRhEojZ"
"WAgJUEICYgQWAg-kzogizUDSIQI---wACvymhec9NjBcliubSH26uhBEHYYeDRuTz4iUwbwGYAz0ZpaImcU+sQJDL7tVg14s2vrnIRCUin7SzbRUJCEkCuOgFpDoK1kJgIzhm2+vB1FDIhqQzm14wD"
"E4FC58deE6UlDQDFxEADJdHD--8l3CbGhimM0HyxYLPBdrfFOTRkC0CP-F-VfoFxxnsaWFfAjF21JZmWE4UhCwFLQNLJso-s0NSBClHrHNxRHz+KKlx0BuXvPNfM+hTrzGgTba9ICUNAcSWo04Y-83"
"nqHrgPycMAVT2U7CsOtiSZTDOg5jbH4VX-4JAvzeLWAalR5yUggy2dFHgRo4rOHA2P7IY0XDQK--+WOcJRmxYkWQmKbUMSBLxuNMwsycgDo66mMbFCvUEpYl0hPAkMFQRqEILjn4stVJhTih7zN3eW"
"HsxKJ1JkbAJlY5ow4gdGTQhppf-7YOS6cEjyx---7uUHmNhFDseuHExFxYxH-njoo4qxWjaddREeSHGKFkg1P-ZJwspycssIJfmYDI-u2p8IUmI9AanfkpOa48iMqpe0K+GHjVaEkrIYIPBDxwfYTB"
"Szr4DefgFAJAZ8Mi5UuyrD3--+AAXS5mKf-9nVA4WA9tKif-PppWX7RUo3fPFTVENpEV79GAqwTBVsHtTiMGUzuGxN5KKjtwZQUYs2odQsPnyhMTRiYOngpRnCv-gTky2mI5ArcvAALohz31-LmSbS"
"xq6EPndvGy0VJAc+ghaL5lt4OnBJgZScpL+qJhoGTkYqytWTEsx7cPNzSTw4MfCq-uzIa1NqKTJZ6lILvQadJCBZg0ciNKyELyOu8fv4PSdreKyJkTG---8AAtODciH8T7aMBxzmt6MoS99EmChHp3"
"0DzdGBUEGyJ8St-r8MihgpAg6t74I4yOUGTCQggK6fELRwBwpl8DD7KV18gFnZjfsBQZ7oerAbjfsiuKnB7OnOznzCbcDDiYMhSf3yzUgqBfzZMKk9HshDJgVoqssXrzT0idEz--7Oqr+7QuknIPLC"
"BDKXAzWImNW-3fWAR2njRhT4Wc779+l66dvo6CgSlndX-79iQI+Z-w2E1X1teHrjXcHBaGR50tpCvgTBIQ82zbj6OjhcUybQkTC5Pzf--4uinMmWJ5+lH4uVKNFrhVyM8yFy0VzfjqClBqSpjNwi5w"
"Uqcqx0UiB-8n69cm1aFbA8uNqC1M-pRMBLt--9+OnsGreU23G4U7YyMNTQ5L2BgxqcXxzPVOaiJX0EEcoFNoAKOG9hAzsHhSluFuncy-GYc8L4PoicsH0YQQh0fl+L-9WcCow03fYLIOnsBHMUke+T"
"--1Zn-8lV2ecmIpo8WgrZfE6kBF1rgQxBxGjalaN---gAFakRNWMizJZqjeWpJLtf4OqHJl0popQABNkN41RV+bTVolHNvVCl8iPwRfhkxMwb---AAKlbemBQT2UX11Y1o9EUrFxCdVgykPlmmAxID"
"a7pjJAMCrJMDRXYxVRAzaYmBLDSqjKKMHzPBiJAxH+NAwxfGQdDgEE9Mw95uf+egUD7+CQpFnBxCk2ggVYdKA-PxztFKsSKeU7JF0RRHsQQujgf--vgmUe7ZgeLW1doGhJJ4vNXvjiL0TJ+wTRs32Y"
"SStVCCNNh--XrHjQ5SAxkxtUz3--wWQKcSeOUbPiJS51WFXFloBBaiufNFFFEh+bdtFuFtfO0UhlEBwRPgTWofj5L2N++dIeQTiPSG61UFrA-8VQukd7I3L5YH100pVQzfQxV4X-fKna5DHpUUiBEp"
"98O+aKlUiMlpE43VOovyV5kQf0RKiUqZis4FFJRZoUyRgATYcuAq88qQqUhyvlQIIHiloFO8QSJfOjvOBWs88okVdanCoAwKfclMPoW1kmRMwP0oEin5ab-t4fw---8AA6nEgEAp6+mSlBHGhw7kWi"
"JpcCCVEWBWQxbl+WOmKtkgiBcdPBPF-g9k3W3IRCS4rPzfNF5kbmxqJp0txfiii50--1usYbxRVYTE-w4AkDxXfRg0gd4JqIKlEnsvHlu4H3baGQEoMfzXLu4qr8AZOLUL--O36ujM2PLTo0RYUArn"
"pgTQ+iIoP5rdMh-BqmS9GT4Bn56fv-hTydXMq-Y0FXOea2nJDACZ4UDZxdrghy+wgf9Hsywk668uDBYJy6NlUIpDsXf4OoX4mS5hf--4ABkpqaosGT6SL---wACm8I1+39oMXr4urVm8084WTspy6G"
"8YzBuJ+ZEpAxauPvgcsHSaYmCAYZk7Mh15QlrGPJjNFQxTBi3ZZzpS43+SjjDglCQxR5DEJkoEwaJgyAVZV5DW--nguGCDS4gEKqHoGQDzQ4LZpESJyntghDRiQApmMMIImASaONg0DAZk6H--TaOx"
"j6m8eXvsCoeGNELtDBVJsiMFEYEYwME9ZCokhHW9UUU16BgYC0OVMIaG6CEukLBHgr3hf27KlM4IdysRIoRxLEC0l9QVRozCnfyllVGJLTAwKf-hi0iSE+Tu6q0wZkw4sRSKMFMgCnvV+DAR2g4A4x"
"F5Q0oVXJWzxH1Lg8a07cxixSCSqXVCmWSfhsyxktaQYDHghf-+-P6KcDqwBqsRN7MfBNmPZYQMlyBYQsUR791mJMMhnElyiH2op2ieeky1SenQNCPlwObKzVGgDcaZ98F8NbPZLRwilV68P-rZ1s0E"
"1+UVKabSiOQEIQXroW0gTNu6nPzKomap7JyRuam1uh9B79RzBC4gf--0VCuLyZAc2tsgSMQ2NFWOXQhYYxBsq5--TOFrwx5CxpD3--+AAWbtt1qHiJ6dCk44EqnMlZ0KVURze3gbk2yORsErogtCcC"
"9QjLKEHrY8HNCV6dRBwtOdIG5HBg9Wrl4CnoJYIRAYMAQNSoNwMN4f--j25oElpYJRSniZWG56rj-367y-NmznKhZJvFUF+jaC---wADP7o9xZd5CB0WUyxMCtQa7XXuJ-TmwJi1wTxeIdhwBRgjv+"
"S9h-N---wADCWGDsbMHuycjisvYJlYwWy8NfOJrgJ--O--B4lGHWiCzoDYQMX6OjgpfK-unLrHvxxEJaywIBSj3XHWeszyhZqSLde0zo7s+HSqZohNsRd980HlSeFCaAZqr4Q0YHLspm7TuDUihCcD"
"BrSpmllgramjKg5ENqb80w6gdwzzNNgBaZIBBwBaMMHUpMiwKFEoYXCFlTlXWq5Q9DxANKZ+7hR64aNlz4-2v+xKhAZoP8SXsSgsYjYspdAHsxqU4SIGBUoMNNl50onVm0c5-PC5JYyWGJWsJsBZ4W"
"gWxEDRkgn-iWYt5EnuXOKgY441OHCMFiRjsSVAiUQ8XuTaQKfMo2SomZRga2KNYGTGVr1mYACsuPJmUwBaokxI42SNM0AKPQjMmTHnSIgkIN-0KcQMJbkwNPJzo0HzI1YenVlzaov-uQd6sGN4GxXs"
"hkYAX1IAomhQbg4ujWDkSVajCYw0RKj--Fi2IkUJl1AMZJFJeRX9sb8OWSef7KJD7SufbXcHAocUxz-1xZf5+tmFRE8kX-0emEjmmf4JM08+ZMpwScUTm4g9W50RrUQTARSU5Oj14n--+AAY7DXuNZ"
"+JPAl5ftxIsjEkVHlSG4qFhKdX4fs57MI-3Z-NR-+esfhkmMqfNMErELvyIN1UiZsYfLCAUkUStU2aRMM6h4JP--+AAbynbRdGa1lz5ECFwp2CS6GHIyyo4J8OaW-Bi2oyoOYm2IEarunLVTl8xXay"
"hUsjfQaT52-z6vVSSzDr1ib+HpsgIkqQiLNoS7C3xIq4URU2vnv-pv0wo9syfB056x1anlBkCZ8xY2SyxgVHqH--v1YHFiHQyS2iumpffQ-+HgmzoJyknVV5KgI8Y2lpo5+eS6f6M2FG--CoPQX0wh"
"Q8IH-glMMZfLAP76foqwMCggW1PxC2zplFmKQyCmNXYprCgInXbijhCsZFGZLoYpjB+fExx2S8xModkuy95Ocfsg9SNOFKjSum6qgpP48yiBnulQn10jsRmQSUqjWiUY--9UbZSSWjXDzXVp8I4HYZ"
"L--wYIzwnN+ezK77vB0P-+a5X9MG--n-LBFqENefiQZq-Tjrjl1QnRbo-ySIXdvBgTBbwKot0v-XCSjtbh4O6geNguV1j2GpxB82Stm4x6so35eaUa6O2ZbBgUIB9MqcnKC6+DAyunKcUCbcx3WVZK"
"WMx-xy4trG8kb-ikQC4BVqsWWCQXgf++NIvKL6wMMKpCdgqW8WWMMQWOUVnR2RlXa7DUzQcONJVip3MVYPIrEsa0QT---AANBDIFLctQAIYlDM70ZNL4ITgjji1QtMZsHAOUGJPOlh16xmAaDWIAZJ"
"4MHASQSo-+tCMo0Un+ijndPeU6QPAtjQ4jDsTHKxF239hqW4Iw86YW1WPJHyzL8m8l6axEwPkRkBKOyUmiCRCvaEDGUalR4CN+mq0ZIOcnfLjwqisasF-lpF9m4YkBaT1qPNFOMvhKUG6Z7UcTUGMb"
"jOByShpQdCBITlIRGZCyhUQT4sAjjvGTXYR1AhSukjByTlEGwWhxi4Z5isydOVFWiYxELtu6JZk6tWsjjMrNE2XCG5ywowiRozR8DogQiT5AC-U0C4Z0VheRQKMYFSWlBwimUFVdigxhIEzE9aBHGV"
"RrbrDv--+AAX7--nwH4YBmnxalhiFqBkiNPnQrdYjBNjkQBtYg5UoiK5ZdlLAmGu3Jh+jcmYxp5BV7WfAUeZMQGDl1ICANZ434eLukp-7ZB5qhEdI3PEoG2OjOgWIUoSh-fIMptGW6kCpDLyk4UQ8Q"
"EiUCdG86FsMnJicDROiA8qhJqG7c1eEOS3QDVMWGVj4UirjxViRobTDkCMNhVJ2iTGMDfmDjwlNy08KQCUsXcWlPFUTkmg1tqKTAeTBlmDL+GjlYKAx6ywCakmI8dQE-YbHYHiUlJxQsjHLDkNYP4M"
"ecYQB0bcowFOfORjMBRXGJGAkSNJIKWwtGsjqGSDDziIpy2cSUctRQafnJLxUYBc7BO5Fer3A-yIi0SKYpX34f-+W3xlVrCNkRJx7CfCVS+3lIB0mHKVLGMMOl5JAGMdOvn4BubGqoX04xJ0rgKbAD"
"i4inGqAIY0Z65IkoJG1papdSL-+coF5pejjQ2TZrZjBycxQ16lHysXlyDlMuUwOM5tf--4ABsqQTTqZx1KSwyYDcqrBGCdX-10M6w-ue+J47sqhJjcEQHEjnsVCku5KzP-8e4EWM8xrzBAbHTEtB4u"
"viyajkY3l6J0LCygqCu3Nk8SFFoPSXx2bMonQnWj4SVLKWoCJRVCnWlKS1uE-yIbtIj-58SA1O+A8WulDgu7Slf6IoKv-9W6SommRIZehpxIIra-Rth3oBJ8ChlDkEpzgsdyXYnwYDjMiEDZpxTQ6V"
"KRaLvWPDDHnIsaFJOGfHoBttrgZyjKUi+aNCAgiN5M1NWMcXU---wACtTKRwx60fOg---TPkoqXKHiKInprTocpgLDOnQbpIQ7aKEUPYyXF+CknEU0WjgUK0EHgNuAGQamJ-urCSoES3RKa-7AER6C"
"xnml0mnj50Uki1k9uZRYNO4IsVTcKEIROgK0goWiU3oLBY5jR6hmFvB-+OtDhgR6kk72hHqqiYEyoMXKOSJbhUSBv-XyyIOy5k2ywZLMJWb-8dCL-rukKtnM---4ABVeAQHCTXRPnK-5HEPrf-7cV5"
"8yWrlRVI0CMdNwcQnTLazpj1-ivVH---l78WDydTkyCwpzR5yT7DBjfwV4ctq+Bz4eA4c5gylIYcacNMBp---4ABtIyr7ObAKxAXQMEsECI-BCSUNKuZMN+ycGjZNjR8kIy2EP7BkJZMMn-+Vdqj3o"
"iDV+AcXJDWFw55bzUY7u8NIIxwGUEzKLNRsD6ASS7ccb8ENqAcdIsBEQB6PgqC0oikkbciFjrrD--puxFQZPJCA--9tlfLWnCXQc2r-f20vmcEz+SWb-9vXLnMpjH0eXARbmbcXypECAYUhNkrPymi"
"YhR9QMSc3gkf--3S4FywEM10WjIQNJ9blJkTmQwlEdBwpozBAaYiL2BBLoo7bhyH9jBxxHm10JfCCUiRODicN+QEzhqzDRRUVxRwQqn-kosTWhhQR4qj-JBIEaHUxwf+NfhkL4NFEq0sl-9U0U7GNV"
"x746hWYDwY-RnuPLUiuuMuohJrwIaOagBTLVksMswxyqsMZOTS-4LQKcELg1VxdNTQBbOm6Ec1AReZMhGf--JGqd8skHbJ1Tmjqd4L-9HZBk5aXvi2yTywJJpEJ0B0CIcYR---gAFe1CC16lDt0TR3"
"r07bHCvvj1+vvnPqLY0aHZEk2iCC8ifA92m7RcaSY2xTgqY2mRAPFhnYcuR9-gVU1C--7KOCRNPkL4WDAKFsDUIGGZ-5BmeKFAgPoPpDNmVrTTUIQxkgyCC+iZCJNgZxrbg02IfEQClCsBBlLDqAA0"
"h55SUfJTG9mCbeSS---RGmNk50qDIcdGwHykquQAwQKtRHVUfECkRDAIi+M2sTH8LBLHlhXiDI6uwRDzLZgN2IIojLFqSrAp+NX+fw8hrFAxHvzIIe5HkzRuAQlc--+DizoDci9AcggVoFVgtaDrdc"
"XViYnGzv+Py3iYRjUpk0q2MpNJyMINqxyiqLVzczXDWS5ArjQ6QeoxpMIlyZwLnKD494qBySKE6Y1KkHaDkFaoLRGnODAPPmtKZ1D-92MbOChw6RCecNJisaWsu0g4FlgsIVpIZsrAKRQJ4D+sTGjy"
"iYvhncGH4Kqul--AKIPlYzIbDZIq7GI2GwLCBGjIxEGAaEyLGZC1dkhhnhrBJndhgKkkKkMoUQZGxBqAuNOADMZsktTlATnfTnjXhSD2hkiO+CSalaS8KWC23KhSIAaB4aPzxZQsaN4V4iiI7clASB"
"kaBxB4jqS9BLPI40AoeNxwYyihYBIsWiENAHgACgsjqlGNOICMwIk4V6jhx6oMBCUMFcGSwHB0YM+kMvHeOWyEkLB6jigqBwvKzIrMIdYqYhFOEHJhAlVgwWUVdRq9tRE0EIUQ6ZEIn81y5-66gDyp"
"81bOgQB5lSig+dRsUANoO2O8AFoWlC3r01Y3jkNLwAIx847y-NnRZAjw5l7lEnmsYAJMSSQ5hwWrVwHm5d0g7-+fRCCkHvkVx5ukTieOWXeNOLFMOiT8adXiWhp420QEvDELLRLOA-ab5mGAyXqfBm"
"XDuxjBk2W2W4cPurzIDwfIhfJaOobrOvjxw4dpynMeX1NakAiNhGMVozWExeMQcNCqMHEvTpmFEKUgkYGhp3c4UuJZ9PAL3xsplqNCMgMZPKqNaYHSa+YNUpNXthwI0awrOuEb-b+bFgLBz--h5rcD"
"NvzbwlqzmxA8eFAjVCaLzDAhM47OevCnIG8isosI9zOkaqKSWUkGRlEQozvM3-gyiEx7tHEjjgXOp+rkrjgoM7sQxRKQP8cvY9l7+O9sLF8KhlQDMqysNiQngssrIPFbjKwvTIKkc77B+Q3YJhXGMa"
"4batC+ZnQBQplCaQVG4cHzLQuD7-ODjFzx5yFbP0qlJQPnhf1bJMxbOgFN3tbpJLZAN54VxzCplD+CIQdAgOfQ-buehtY0ri4mEk1rT1PxSzvSdV4GYDQdlQfFaCEgl8xDSuQcxFDlEdfvvV5RjLce"
"WdU2K1C5iw75dph9JQbz1TD0CrmvQeHxIVlq3L5ASoJnRFsYaPlQIhNcVQNhitqFTiL2JwwcT-LAYzUtP--+TXX05XkpVEC9uGAkjClfVRHYBbLWAqEEmCIc7BccA80t6BjqGq5C0xNx1o5EYC9827"
"BxCQLHoN5cl1q7dQ0YiB2ATvNPK75u7ZePr6ER4rlsEJXCYkKfo4jn--RpJE71D4v8IPSXKyLGISMenf0ERmNFISnNxB+NJbupeOBpQuGFkZwG4Xr4Me0WCDXwpYGwVoOc+FjHyj70BYP5qMOEsEF1"
"IuQo+9-ZxgRF-sksNpOMcCXT-f4lVf5UCbeiclJuLaapK0RaAEoNUeJYJFgYv+JmOXYW8NBcpmJf2ndIP-5+zzRvw9FiIMqV+GkM2fMaHIY1-49UQZJJ-IxoyamW+AbKEOqHLUp-kPwOVURg---4AB"
"bYEw0a201+bjPklRksiclMyP-8mrQmk--+Dbk5YuxEXaGLGapRCozNrBrRoOGJJO6-D-mkDMBRuqpKz6VZN6aXBTNJVhTQhRIAQSnORbytJqh2bU2QMSLpf6pgN6TJP9RbjkiEC9Yazoblw+JjSJGE"
"4zKi-Zt04A1SMpWoQI0A6IJf4xLoeED2GosdRwPzyqaAIQEkc6MBExFKB2AAg3sMqoZRBysJtgtycudK---NOV-6cSTmLLCSPs5tBU1IpsAUWnXX4-7MwbphVhodOD-7FpwmhtCmB3J9J6ZYcxfw5L"
"Hg00QDVoA0KMKoFlzijOszSsGOwgorXVinAwOMYkCRKxFUVlhv-BiZQUzTpVv9E6QugfEuCksWPl4xNUiBA0wrDaDrSxTa4rWEQGDEMNBiOS6KODSOksRoyumLwsb9HUswnRDEvlyFMhraOAi4iTiX"
"i0g-lhBNCqFSwxCUAf-poLs5cVuUN-N5SJsGahKkm8YTLNDCbFPzTJCyslQMNA+RcIqE8VNzetBf-64caecY7hedj5XmyYQML7euhucGi0Kbxb6VkOROEQ2QoVtUgmJWBX87l0OPfoCQMkE5q+xp3M"
"WDHMUNrA7nm4hzLTwtP0kqRev-D2hkmYBU4SK3IZcgY0YRk+wUfiZ8JlT22Ou4BD0hHDzOMdMFnEcAkRDbh5x5RAfBPpuRDvEoR6kbClxMKq8aVrpT+BewJhECz74ElPKt3CYI6YQvC08xCdhFCFXJ"
"-FveiXn1DD+NvdqZJ4nIncN16y0mJCypE2ZAFNglvb6WINeM1aBbqu0tpgAjIKxBdQRhLgFGY9rbhBiw60y2LHH7YRR6r-n8EzgEH3NC4wwIXD4KtYAC-bhRgoXC4AwTimV9YG5eifM-nQDpV-iXkP"
"+2ygbCmSArW4nSZrX5PUoGj7HzNKFAdUi0I8MlYs4DWhSAuhFIJDMhNi3C-66UIeYFWYgKQnj7HlC0KlZ1GhKyjZMA9fUAHiAwCjak3ROWUxnWEoFxWoHFKT6C4NS6ZMlZwjuwvwLVKEtPhWmItOQn"
"7cqbgECBqAAMQdpeBD78EHln393KyOZjKwo8AbOgMUhV+IvEn2Q1SNU4CyiU7bFOPEoJUuNGvB2rYq8M+WhASlz6nQ+GrHwr945gUNjxzwRxXjmm5SireZWjAh7zLXVFzg4HZ-lPJqt+vOY8IlZWgs"
"S2UE2qdGPP4kQpGfdfjJCTMQsaeakVAx6QAbDaZWIcFKOrESJcCO4KBCqgYmROhuWuHMfiPwTtncnCtoUnqQoB1SYytI1iX+B2lmQ6MQ24UW7iJYiUAPGCcBPPAhxGnmzrUQzNnGgS-utNquLlQLM0"
"HQ2mpkQhe3smS85ojtM3SmjrSqihhMG8Nby7UxehKtg5x79-zJe0Y4nL73AYhes0cpihCRPByD1vEFwPB4M250+vJfdjTlW2kYIIhX+raxud6p8GZiHZP+dyuBk8KTuaad5WjjSEfRw5hcKD-1ppw5"
"J-VuJjJbupCfUK5zIZOh-VorT9XDmDc3K-P7kZH7evXf2o2c7+FOj1OxC-ywieNXiHOB40z1BAbTWodX0Ja+FO0PhdKyC0Zaz9XSyUL-r6dZT9nhu0kH8hOlia+hiKFYObC9ZmJw0fA0D4FtY3PwJ3"
"e4P1RIqEq4OuGUENOw5QYf-58nAyleDaW87UjjdCl--2dzEeh3A678SS56TQUCLEukjNTjizG8B7RfQowhzBi4SIIEGovGlCLOkzDLTzZamNzkqTGg0ZdsgXKmHuVtTdRQQLyL54uFHpNUbEFCR-lR"
"65zcLxhbNSNcnjCXhFEAWAR7vjkhJQPkkQexjKG0QqjLiArj8uPliF2X5t0FSz2XUT1-QCdBzrObE18Vb15aIGopaUFWR88dn5I4yQXRi1kldEIuSUxF5ZAPygohqlShRjrOfWTrLjyrnYIVhcHpog"
"0-R3hm7ORU-EKh4zGMnjRFBHlyPOor0AVyZS18PRRzXyFNjCT+V8SVIUtgqROH8DPHC0bOpobAqAs2H6MX-t6pjBiPLKJRpV8kGNJnc2CHgX6aOnjcHmi5UXeHSiDHT+Q15cCQlhkzYxLxWXBkJQOS"
"8jy7IFBIG6JCwiCTKgnThMAHB8vYCiOHyQsoGUyaH+PUPJmtBOpYfXFyqS3bUUiIC2mOSlsdx8cOC5ubdEV4yXLCK44xI4j4uIm6PAME19bh-9WNJOFvk75gPUGv0IAtXT7HlPYin4iBIV-NL0ck+p"
"EkfCORLZxWskQtgTyXJ3S-aiI0B5vWYwsdEOaQGYOY4EmvCKbIAzwxHLOIDw+m50oSUDtYqgTtGQ+zAUMXQY1wJkmkkxVonzVgn83qhbjMMqCjoo3Nw0QwRPPDrxCM4nyzxxKYGrVrgTWAATyiKLTS"
"JoYD1dGDBNs2PuC-g5ZdlYYwxkVkISFT0fn868xcdcoI6qHK7KQlVwGQqIiIslAzAEREVlVxceUgSQQvjxjzq0TZQTMMqTGbewyv97A0Rcx+rRJ4YSTMVSIY0rhMyql2jEELyEpFHsOmAwytNeBWge"
"SvYy0DpCE1Cljk5JI4oW8q8HJOMcB15wGPAvKKggOIOYOIhoCGnGzIfiKmdWPizMoYDw-dP8yEx78nVXiRCEBx7fE+fhlpIxjxlVnZQDBUWlPkVIH6NjBmjqmKmp6E+fzVi8TD104CpsqyWiOKTtXW"
"EwjVgyGr7Jo2HNsYHu0CeoQgcJUf-Flcx-5+DxggcKxAXJhtNakzL4kBK170wQ0YV1P69Ek6aa+PgQK5MMENRFwGC1J7l5YEuKyFUil5N8vHtFC8XON0NGeKwpKoUqBqKtJTUtndRAgwNgnHomwwIm"
"I8zYt8mxpiRhhRk2SYI7WwoWjtlTq6aUtFBC34h9UqtQKJwq6zBYM+HGeTQNQ4UVZKWmoSsUEJiCBHEXx5gnbikvy9ofnMTBEoIVkCCFyyIp4A1BkQ0oLlO1Egg4m7JOKXOkxOI+pkCZOSyccBfFlk"
"CNcyWYlxaJ4QQuFxvDkC8Hrt4wMICUxwACp8MnZTJeZM8QMcS4ZJgh4l88REqksoGt7qrk64fr4q2VVqIQ8DrSPysYjSuwCcueLKWhqFNK1YSFdvBf9KiACJCb38gQsHqlEEeVJLJuQ6YcNHNdBml+"
"gWnhEQRdCmSRTIQx6nLiUzB8aCgVAkTBhCE24RFm7GVIwa9RVBlk5FqICAgcQiBlNxeBD5YUusVMsII0dcqUPH-CRE+PMWieOKzIagoKZaC+9BymDR3Z9w3IVUeywXLv4iYrq8CgmsDQrsmKDGmq0K"
"dCiwcRjNPijmP-0uJkh4z1YE4zaR6Z4aAwA9nXSM1SOoPGTsYuBsQxnEdLj61S92YPSOQzJ32KgomZsBbHEwIWJBB8pf6d2CRdKm+OfmRpeGr263cyKm5ztUsC05yNgO5Ir7j0qIHtf-nDR8yvsGdv"
"-KAWEkwI-WKwgKY2UgN9y9RT-M8xXGPh+17J4pcQg8Pnwh1EYkJr+ns5mNKpwTP+PAOA0wn+PWS4EaMnwpBiVSxrcqVE7MXxJfg9asbUghxnagnwfL-I5rjVWfY+Eh4BjI0S09B1uMfcQSnoF6fof+"
"HTQCRnDCQn2SfLq4imDXuVl--y4GqbCwoovjzfVRYgZ1iMepb2Gm-kJqyd-0d0TyHSPhLQFDQjSN9D5UaCd92fo8TvaPWc1IwrAbE1LzYYVZj6nmjBQD6CVyvEjT7N6qlkFio1oL2q1jZABe90Otn6"
"JhNL-b--hFoBR+-sE+E+rG0rmDikcXk9WZNlTNwSJkSbuws85uww2155QlqDyIxQ1hupwM7dCXoP1Z+Mu3KjlcCUgDeKa5QBtBUa7pv5l4AI7EIaBQ7YDFhDW+8v-7fAjRsQCe92pVfRAcR869UI3P"
"MZeLZxthP-1etCLnsuUcrrlD-zdFRURMSb4tzW5HF52U6rw6u7yb2LFvrhQWcEJSm9GDuxQbGn3eU01ModGT6ESsrwSc+um5qmpGbwTdtKWCjBeY5+R8X0s0dstDN+L11lqZYgtvw5uY8LZRHz+tgs"
"fLZLn+K3d+8dA+pus4wl6bBsytsoUpoMJsf2OhUpdoe+GRuwM-ncaLNIlwrhbTa3sXsy9nPYr9yqbej8HP09DuUG7nLbN7EVjW1Vfssn9oVT3RXGa2FLeAgBYGowTI3rOxrSRTfX2LyndyV0+EdZht"
"6S66mkimzX3uF-HucKRn+FaJ3ZAs6r8wPf-G1khi7iFx-ZJU+J+j5wGurO--d+piIPvtEX0qpujEy6ZtjXKHvbiywbXW-X-V5xEt9z42V84zEseCn-9TIDgyBArlbTQf8b4d+0treDBxVnAqlWQM71"
"jkMysvYe6GooO3jGbTeCd5SXOEnJ7Kq5uQIQgxbCxxYdjoCEkSq9B9nHAHz-r21hSsU-WJHjrnCi373AHEuMqhj6IN28Vgtl33c-Kqztx8rOQg9ILsuTZcZpNzafibQvS6ER61NLq8-oeLBjNED5r-"
"FiYDwfAHeCMPksALBzVoW7ChrSAe7kElfAbUrl8494RN3YL2uyy9-hLqR3g6kmyMP4ja8bhR3h3eG2QLq4-hhSPHaUF+jvpjj9BmeTsw05Ctewc5dWNdSeGF464jfd4P6oyE1JfKe-eYDPb6KGbULk"
"-I5M1o8tED0MGKU5AV5cUtctaCWsDf6tL-P0TCPQChcdHWnt1aSInme5iAkzgSe8vtEDBgI2oAKpJfmKmAyMAMaY1pY0vtwBlLYuOyW4D3uzgxnIYDwgBTWPIKCTXZk+pnxgywamDGoT87usKmjS99"
"Ad6Yrg0tuZq+cIyoHBgYST0XlB-4OGxJScIV+LlPe+OsEpFpDHzNdAceEJ5G6qie62ucNiZrrK7bzk4H1AY4chQjkbnPf9B1b4jefB+AbYr7K65gL+3i0W1T-NyNl5-myD+7vxqLCHeDO89K6CzrSo"
"C0KkIl-lN5n2IBIvFpb7rraZ+BZQsqA3MdwHeV0Vn5zKxVfGzdnEcX1Sg3ITxxPQuj+pKwroTgierTOcDB9Qxykp18cJzHG-jE9RHcFkeD1liGd2U00k-Q8Xht1j6zm86xbZTVvCmc0KyA1sweYlag"
"TPxOJo-D8fdn9x59ysDUcbFDTOBKppGFz84zbogUVl6qqD1cCaJjdC+6tfx8wiPmAOAjIVRkjbISCzDXWQySYg8un3iKLkI7z-Z+jvYH6p9j8c4kpgPTN+wuAXEU9HhaRz7YcBW2pLOyLJ9t4UoVKS"
"eRzwzFZjr19hFDYI30UIC6-n+UjwFGiUEEemMqvysRNGr+K2APKVPF-yONVddDdZ-7-iU+D6SCkfp2VkPL6XCaLB+KGWXdcznxSsiRqYDSTJs75iUgqHlT6z2r9NKbQGUW2dB3e5a0yFUsb4YJ9H5K"
"Bht0Krsz4eLQbJ5lKKS-DwngL-j8tUiI-AT8rNSjgrzbqDbHB9HwEC3wZDS4-EouKzHwxtFTM4NcwKsA2k-Hs8DOSqK3IYHBtnKCcu5qq2cdaV8zf6-q8HS4ydRfofOdS56YnZ227+tiHRcXCpkicY"
"aS+9LCm4nwLy3gfFLgSOzT8Ec6eYhGTIbI5IZxS3XrjepVGJ4Tnnp8vFaQ3OmYBdAnUO-KKJCvo4vPbXX4qQqauH51qy18NaQJy4WYvbawr7d10p9jTnfgQVttEnrfTxHnoOh+vW9l+JvYzy6j3ab9"
"rsvMNIwrqs1OQ-8HM574gvvzj96sKRPB-RzwTQ89l2f2jHzqCD1x78JHqtcmh5PYFIz3ncVm0w3V6pRc8Fgvy-Adw84GJXT9p8LD10JkVxKWCmeIYgW4C9MeX2v9uqw+CFgJ6U5r7FgwymLtMQyPuI"
"WJg-iW3Hm5aaZVdPHzy-zaFgpLcFWBJH7mq0CKFjUnM23G5Lcgk+Dv5m6lLvrqfXTjhdTBI-iioY9kjs5g-Mwk7XQ7ZRstRqpmKYTyu0PKZfiEsJ8zY2jKj3-xMRrtAO9gstMVeyxcXOiTQMhj7nsR"
"oGXci8nXarYg4H0faH8ZNy8Ar-Og4yAondduZzigNf0cMez-j6jwXeet81R9P9jypgaG5MsaDr1NgBfmhO76lrJ5PYG+r9pIeeZdKYcvYliHxPbLF0EUykIPMJeIadjgG0OUql0FUwqUtZEZN9nd5q"
"kD7h6lI7ScTD6nCZPH9Zpuc7fAR4uHxmbxtFIs-HUUV9G1wHyg1HdSuOi-zXmMmsxZyEC605sTw+BcP5LRGHmj7pJzJyrxpDh08LzJUzewmbvMUVFzUtkmxYiOOwCZlzEI8VsmNVJCDDUoSbTwlB+F"
"Apt5cUk5-AzccFVK64096EW2o6jqaGxzH+3-2Psep5q-5FvgrOCDctKZnKQJ4LZAwaSOB32e+td2sVoawYr5HzGYM8zSFBdvvzXruV+XjzrJ4gyrPW9rWrEX4krRcubWwsUTCYpq0nTjJOXBdjis0w"
"ZFHMrImT3ABuC3mGFzsUsUTHfWfpMqczuGH3Aj5j9aKdS-CwnAyG2QQQ1tJa4Wnl8DkuhKNOjLQs-LpC9wRP1TfZ8qjI88fr-3wE-ghdHkglsmcTnx8ITTttTkYFMBbwfEQHjTvZpkUxvw8Vw2HCEj"
"xITKACh6Kgnt811Ynm42DB1kihtA4aC0fggY2Q7+cZWgBqX+tax+PszmthlpEVdGN0FYEnTPYNsltlfi21QYwKJvZ3UwKNKTQdA4fEDNRbgsPcQnlJ3xcYiEu-yPY2dL1lnH+R0dc1i6c5CeBAB+Cd"
"SSwDmfNsfR3nbMGtdBrXLmhHj92VU8urGCOCj8BheKPSPREGPSXG2coY8Lx3hN8c970nvpbpDPpwrzczz4F0xutNMKbEeHZ+Gercg05HpsF8u3bqYU2x5aJPbfPrhUNZahv2yhPPhyvfXDlqWtyPbH"
"mlhtzw41lbiJTTIqc8I9p2TVh5x33iMaopbh0qld9E7U62KOxZR4o9cumWsZBntv0wxrr1yHeeDY2wgXDXjXgPLC+FFnKunK2q81OZ9duS1CZN06dql241tw2xecrJZGNoXBqtAI5GwQV1IRdEySmy"
"ItAVQLVOKJMJqmIRLNPdGpNp2QuiK4FtkFU4luVKeaCZCgFrgjTJYutk7kqDUyS0cJ6WlsJYyUMlFD4nwvRQKmsbIIzuqpNTHCiSWNlAAxVS1CDa+GWWCueU8FAZYqCyQQKlGCqtE1AUjtfLDAesLF"
"EslZQZNNdkg6KnsPDOtkVMTZ4oaJi2VTvTW+RpFVzuM+U7I4X2vkayocA6nzgrPhvE9qLzoBU3lPnsmXG2FOvEdMt5U6149GXSuQa4YMWvBsW0tsvZ+2CPDLXtz49FznXPJ9VcqztSRFh0PMpTq1os"
"RVrj2sDty7dp81CUD7ceGOQU4YJhDO-TjYbap2PSGeUsnw4LvwwvTAI9R3zxafV3TaeIU167YJyljqQy54dOwaPKWfHkHHsc3ft2l1pGHDs+Ivxx5gqdea8M8udtc24tn04yyx54HET3wc26Hw53Ll"
"PNua58uazsRcKbtdiI+nHY3y0xulezhz3PPl2TrbPoseEca3jTPj16T57bkhPZ7B1LGEIWXl0fHYq68dmHpyz57pJBNt2z4YS6C1iug9L483PG+PCwkF8+tcRbXkfXTbMw607cc+1X03mOZWw5K55P"
"KGGOkaRfLbQCuJceU21TclKMI55S2rRg48p9cecrBCmnOzRKp2rPmfaeHHDpl1S1jaOebZdehu1Fy5l16066pZY58I7lHSgZciZ+da3jz0xC1eWfA9Ne0eMs+i64dtOQ35YnHHHsfTr25hnu5F2124"
"hyeXbpWMrZOw9K31bqGmJaHhtdOk+Czyj06477XWoa9bhOOWzW6TRlz5cklisE5c+eM+o8CfgTdI4R5ZU6Y5ZUrUb7brDnx6Zx0K-Iq8B4T258N8r8nzLF464cog4Dw2pzrz2wg+luGoPwB6wq4E-D"
"rrLbHeZp25jK3I+OmHZ2C4hhfE141W-MeLy568u1t5Y2jPhOE8dLYcd2PG2fNOPOfUF48rQzmu+W2qQMqJOq9ORX0x5a5GicC1h1so8dBl2313eebT07WVeEq1242bpftadeeXLnKq7cqOR4Tk2kod"
"Xa7S53g0OmDBnyLbbDhHnTpyDfAax6lxoaV4W26334r0kNOWDtNAvw40zwyqfTGuw9kdR4w45Ww13LgU76ZTNmM+vEM+W4hm+s8N3LLWOy0fLbr0lDhTDQelur4cZc4dsIY5tr2Q657tvbkcLw678g"
"xtPHhKeM4Y8NM+WW1EipWwzy4Tw6cYS0y6c9spGUsiy255U57XjPDmXOWemzb0bjxtjIOWUWTDpy5bBsYa4ljmee2ddOJLhC2O1Ia5FNoH1Qi68l67U6rpOOW3O2HTWI49r42jpwopBJ2TdmPtlCvL"
"jEm7aVUNzHTjTlebW0Kmp5do9jz2HhHi5YWDbfC4UxTirxzCFhkFBXLjkUYdN+O+9M93442jPna8OfLB+du0M5sXII6dJX3w6nTaTmkj05Kt92hfnexR5LJMUu85zeg48ObU7UfguXHtEuHXovXc+u"
"2cJ6dVQbrvx6hyOsTDblfeZBCfOHE8Cvko58+PDesW105vlPGQzrs9OfQnPQd+ddkcONt9ON+WapMe0B3x15z7WM8M+FuGJLUcINw6x7JkgKkTQVGjRNB+NEMuJYGMPhKV9GP-ErEGGWrwhNJFtF8h"
"SIGBWHqbNl7MowaMMJMny8X1OHTOMCQpQrFE3XUJKXm7hKSWGsew0t5OFMLYvskdEXXGGyc8ECrwzkIMO46wbM4GpfBV9FydUEZ4SjAYTTOsijxJYRudns7FmSkuvys5lywAXfDEEbaJp5ARoxI5jV"
"W+WhAz4P7+MetjQCARqtibwJGAiWwxQ+WCpCokDTjEQfRxfnZxjCoYduyKYN5N5ikwD4PGlydDzOFTC2BiMxZSlZg7OKQMw5bIu2lTFRBqr7UVKxAFOhtWy6KrAHQh2cOumfOQxMoZn6P--n-wpDA7"
"9OUQKtgySiJCeKh6I8SGTVaXHhSKQBUYjdu191bCl76WWir4eIy9-z+yxJPLXu7pdiHryI6-AXbqxfLxFVOfnQMlyQNlrVFpoYFMUodTEmnYDPJTPcGJj46z9OkYPGnd2VjgY4JJrzEs5LB-6NiPke"
"7hpW5VL5Lh1nVwRYsCntMgyGk6f7CWdN08nzRynOMBBAgBhtQwDyjtkPkqU3GNmUWZes--2zELC+Rnq+CDTSmbl6gqNh4iVKnPWUfXhYzxSUoBFKewpQ88775-dmQGFZulAvr6Ep2r0Abj-v--w9hr"
"0AXIka-quM0qNvwEr5CZ5QUqfiLJdlKcvW2rMKrS6OSzW2wJeHMmjtBe-0diZlL6jsDrnWSZTuthNyHTCf-25Qv043ORcgMJEKQT-u5lWz0Vaolo07VwT34EE-WqwezL93OdhZhcRsGr6uFJP6FTtr"
"DjyICgE69vDJflwg2UMyIdM9PxhpX6fA46PSMJeJ-r+GYBExNGTn6hsl3cM2cHxJI2FoiOCVfuyYtjMq4NLTPdqX7eVkz0tatgJ93v01xcNbrSjJijT83KoRr-YRguBDsf8OftTphg1W-0-7K7Un6Q"
"GMVCwZf-2YAMeU2RxsfHaM+aMliZXTq8VRp2mXnccNKALZlAuKbq-Dfn+axOGqI9fQZZ+y0xkQRqh-78KDf2f8Hi1s7wTwae60Jld-Q6lfS0E-R5a1S7FmcvyYVHLYdiMyqKLUwu-ZkaSWLCn8AS-Q"
"mZubo0nGK5086BZ-1w6OsutRDWyB1Oo7fNAxcBiX8NLMGo83EMhZY3moo0PdmI+LJnTM6gywmpWn2RzTwYHPrdyFmAJeDZKNg3ccwfybqEAvAf8E7N-MABF5ONV0Rt3RWLkK1Y9eoxKDrf-glZZZUV"
"PJzl9hbWEPs8gih+iDw4h60GRfuY4Ja-Et6dIZqF9E+hFiHSqaLaRFgh4zqZbuWia8d4EFdB7pYJ3DUO3Fl4SM0E3+P0-358bWOkE3XO7Ni4u9MX0sCI54i86Z5Oby5q+tvFbXFKtx95s5x1peFBiz"
"YjiRlZKDi5-PjDS3OugDL0vBnxuhuurq5n--HrBZO6rwSnxKl+NY1Ls6+fnOg-unYwUQVxivNZOaLpKvZjOPKRD1qR1OnxOcgJ+npyGkKG7KX54oHcqFTc38eFZqrTLSlEvtRR+e5fuxFpstaFFD-b"
"4NitiCwd1P-jzGQIZZ-WIJeXwxGEgS1a8O1UXi1Cn9Wwnowljz5cMEuYaZXRZxhVJihFBMBIdinmkCGI8e8cYNnJCHkUTcHEskRCc3ArOXq-6c60w1qHR62GKCJCVhGmRlIxK4k51U+JFFq6CqZ3CQ"
"tfMCUJuvtDcyXfMB4N6-k0hiXhlL9NILSKscnoWAEGRX00gvt5IU2ONSAkeMhG696TMiUTAbBl1s41fAAFWkaPhef1+IuDRtOCTAaCBBAo8ajZI558DlgpcW9-+5SQUTIpi97AmacRIZ-27NeJXnBA"
"srFioqnj5tudi0cOzTS0YUF+nNqw50nDkSk81UOGI3nTmeL0zEzp8utrwos8F9FFCMLknej9HG56j5H560ZgSjUuYkyri8GGmdV5TizOjCmm7UQIQqpBT+LP6ZfJ--griWlBcsmjWlLcflF5c6oNGl"
"AtVveB6qQdjDafilNjladxxI1Gsc-oHzSjPTka4Htw5KedH7iUz6ZS0Tyvtebwf+jMX-t64OauOBZhPeesXgIIGBDQkTh30nulhVCw10yxEBy7GFHtyzJKVijeHScrxO6AFeOI7YlI+z+v-7sDKGc-"
"6uRFjKTqGgZm4WVmpSOvHXxtFQwL13uHdlZyy8UsJKa0jKo9OolEzCrvmz+kSkB88RhiAGffqKBcKFxHJwnCvqubq6QAq2k5yqNk7bz4uIgoaxa0+BibWQmYbTciOS2pOLGYE5wgZ7Vm43Za6CD+1R"
"RFRRTO0lqnRIsJDYb7UbIQN0a4GDUFkSQHGmxF+ZoF2AgdSyg5teX0sTtcyuxbhVX1OdoCXqZYJtWUrJ3jN+EmmESwOcIxtyINugw0X5FhTgnDcTw7f4FkeWwtRA2VJeQOc44WSmnPIiRzmbIk+7Im"
"o1K6dzTMS2oPpnmJ8nAc+m-2uZJcXEssfnQlxY7Ha6ejgFnyotkCVbXn2fFV2pwV9WL9P6FrJKiL6Kc8VAPVy3eZEzHiMXqIVihqgrfcA4oOHP1Kj2V3YfdrjapbOZrsH8vClZOFAfNN5spxDq9J8S"
"huqTpnj+LlSMXGVzeMyAtD1s8uM5SJwf1c9KJ9HodBmhacDd2rWf-JiL3scoDETpFHoibf-HaMeycgHL9a0sZyj1ZdgOEuNgx-5YI43-FMcxDd4ujw4OzicW+3BhtYR0DbGyMorG0s3mln-+vBAZvO"
"KYalBINw4MbBte3v0YWDzK38Mg7i7EHs39BjSGdcSvTefmdDGMR-G-8WmvQy2ipGSjncRfy4W9ycepq4AAC1El0V5OpjQI3zTmhmx5WucI2c1rraHaPhqeixMvgVQwuClDQWCWiQaOw8TIDqAcJhye"
"uSOttDiNmcDYYMVGTrS7QJzPp5siwZC44rJiln-CwcVAM8APZQ5kt485Pa1RKVLaQWOUlhokoWAgUqRxWg0U+Pr0LKzRMc88GLoYunRpLmpXoYOrrwJoyXos2JHHRTZie6NwrORb7D0CiFpqaZdh5B"
"WRRlin3JegkVNekw8QcVAZlWkYLKa7NRxZrWVaOpljZm0BNjyFkFJikRFh-fvEuxVT9fSuqBAjB7kEDLHLYlCO8OjOHrqDYSikOEoaIeeTYGZ4UTSPi42pgCIBcDC0htbnoYs7rA1qmLD1Zz78NmWB"
"PmcQZ6OphO00s4bipVyHxyPfFVOy2p0zsYC8LfwfJac-y92UTPjL4eWL--+mHBWqSrVNxwu+IpI2dDIPCuM8u1iUMb-1dIIF6PJ0oPIC79u-N7KmqR+rMIjkF86FwEh3cfw7EAsbjaLUWoxrBwKlY6"
"Cpe7NNnrqN5lGxj4zDcJV9pQatx4HrwTIO8kbd4JxRU14sCyUNr00VOQuzfhVOZV-DsmpQ1qmYoTn+O1gWNaq0H8dZNVEKY2klXt0w-Adq+NdJmJU+3-Jw7NRRhubTwcVawe8BxJWZC6nEnwQ4jb+A"
"THAjow0ph0MlnAhaLC+Uc4RWBJ3JjEs+Jy6ZwovuNsAYMJQXtpBVohgKv4OLIowf+yWNSy34uzQUPqaN7oU7eBt6oAZFstTH5cDA-luVTF7MkPbyoSrTpDk-n0mTBsAejNDzoktbgX7dBKIAzxmdKB"
"Lb0umoFfBnDY54hJxfx3MtuQyaaj0bZS8NgQcbofIKp-PBAtDYYWnNKMToyVH8AvM6-Fuf9Wpd-PTZ76Xq6EDmSaKvbIoR3+phDgkVsJSP6OfKervD8+LG-9XJjBOREQSpaSou1a+EatdCsERLGeVG"
"iFG4TcxTkHUCAqtIbHDVwgnGnkBW8ypF0adtM+TujBi1SxDA4bFCEE5Lmncf--0TfN-upQ9I6xdZ-HAlIdeZxoM7nUs+0bazIZWqvTnlQCUBsm23HtRnQ8WYNLgUS6mlRSy2KcffJ0Nho2L0-snIcz"
"SUkKu---2frz0SyDBqNIfWGCoMS3BIG8o87ZQIkb04gGkVLNF8mfKlbcfRhV3rTEqi9SBBYyf-i7jx344kjyck3rY1r6yqcfjhqdCJEi4tS0aqZCcl51UTAWwx-3eTWsCy6JVJm6r+rxI2kpICrci0"
"nghyEesn-nhE8s2oc1bZp-370mZn5nFLT2LYa72bmVUsUdSBieFbLYTUBOkRnkqQSBnw073o0--ZxZxuiDffnf+zLzM3WObj9rqzUNti5Hp5ZYIYOVPqieb0dzFFg4CkeYQVoPjVLtKNwYKAnLlu3O"
"bbHkxYgnjZoCIAETH6i1LDieHpoNXenPykQYTkpjrxMRnGwJTRDTovaZU-VGLWQmonmacvQl+rAX2BIkMeoNnI8WBi++L4OD5eEqrx078soubAtwrWNCkzCSNxKim5Ugm-+rVNw6BfFOkS+YxpPFSY"
"AxDZExhDlyfgSObwhZKBU9NCrSrOIHdLKHYOOrlGBdSQ4RKLYE0oduyNiEnjpofB3MGbkhnTGqIVJxgaXuXxy9r-wrW3hGS+JFRKaKTl6iuiXVNj4Az2qYB-B5SrlmstDzzciLYuRwWChOhIyIlM5l"
"I4wAnw4Jimi3C4fKERU-JIiE0Q3C5+nuJz-j-0tHMJxb5IfZr1CeepiwKHKkizvh4Bysqpwqs4OV3xyGIOgIXBuO3pTKdjiCw8gUETQ9BkjCMOVMQY+-1-FuwUYg9JB5HQG3r2MgpBKpmi0EFSqLEc"
"50IG+cMQ06L1Jd-CUPE7JkMZODBz0tCLPlVm2UEcyedTMZwc4rQ+tWjCR6Vl6UvOB0hKH8OUXllB6ITUz9C2Qr3hzEc4+dz8y6aijwkqfv4aOLzrCAu0vzZsbBH4C-IkiiU0jtsBYicQaih-8yyiAD"
"pHAweLPJJdOMMzLs3NFpTHrSQhD4BKFUJqxNNn5NKSGREsdBjj6e6TY6PTLyYdMkbmYKHTQFmvIJKmxyBhBpwkSOiRy2EuFEBj4LzKlsTPHyg8SygoSvC46LV0QIiBUWl65KsrZfs0FO0he-U8Pc+b"
"ZJUB20RxJezU10GPPSErDjsKPgS+DfBTiop43OvHYUewUriDpWAJBXIpNvinFhTYEfig8clzLVdWyjDlJuIsgf+TQFIcrKQREi-P0+LuuzFSNpsChrxAR-W+POPYIUsyobxjugwrtHSsER+0Ta5drM"
"7sh6-PSwCL9SR4ajdyAKSLqSbaXVWjePfOGAnzC4wsTX1K9CBqEKzIH03qhELpyNn1O8amxwv4qg1OhNiPGTuFNqyFm41wEcmf4dXgp2LSZM4MpiOoXf35WHFhicGtYRpGC70b7EFGp+D2m5Umbpwd"
"rwoAsfbfjiwlP395wQUbMt3iHoWD8OfyFs48C5L83MOeQvzPPmqaPgKylVHw1rGWogMgMrfIdPNw7lSsNlitMGZ0xVdkOOgoglFfMz4Say07caqaPToDZTMxaMJDthav--+AAWmxq7GxqSqp4OnwiF"
"sjT8jYLmcCN6e-vBq6eoJnN3UDBFfX-N8fZPOoYcLzf4CRd6-INjCSIeLSataqdor-XeajmvHn1o0r---AAMJoYIIcWWQUisdxs4z+0p5JcQDNXyclmPuc4qTBrXExSUTB7TbiaTxkmbC6I8nhR1ll"
"OI8Wwe852-PU5z2I3Ny+2AkEtcNBKk4VyAdIjDKYbqRlkll-hCRLkI2Hy0VsK7wfCvG8lLiFjLEeXMwAXYnNPh7LLkPVcLkxbaOYCAyIymXEaz+KxjrvKtT91WHxQFGJr5UQNNDlnFkTeHQPR0kYgu"
"jpuE1t2RSXjoZ921AiJu1g4xEcPAyakGy6y9AgFZ9uIhZgQRZlI+xdxnyICaMz3Y2TL-+cK3BndB-HnB-z4BVfj2NkM2fmLzYxdE6ApeYRltwTOPnbNeDYvMFeqaaEt74ezBqvWLJjDS0mDr2T4mJ2"
"UMEzp1wZkrAIONsphHi8iBJhlaFXWFQWXmBQIkKCTyy5b7xLO3rZtNaQkC31HLzd-OxA6lkUKZvrjiKZnBlbFJUDBiF4F-IiY5IYfASwjOBlmqw5KYMCMSEKof54cN8BBcXJBF2oeL0bsYPIF-DDa-"
"-8pePq4mgZn8pXk2SsKRquX8WqRPlx8Uiv15kXyX1VG3pY8leNTYNZxcHg-NMby419VxGQLcyHfczBv--8AAuf8X-fgDw5sqGyFEPvk1G8VR0ic5Ex7qrHqAn9XTfMjx0RYW0KyTkFYewPd-RAl6UY"
"uJZIQxqxI4ng+SbEK2vpab8F6jiIWnHSxqZkVjQntI2bMDgjr--wWy0LGiNpSujhLiWswvEYtfHQ3OA-l6Hm0JBsLu3ZsBWFkb980rT4J7uMqLrSoXrvCNU7Z+LywD4K3Jm+y2E0o1ByhxpEd38ccz"
"Ny-15c7S06SSOy5D5WHxOF18TKz88yTOvbshXTN4VWkiKbuoasqgAOq-EcO4E00ahhZXJ09eNtH8lpi5ti1893iZMqNxEBM2i9bv5XQDUwAUVMDj7+vYlXF51GOZyoyk6RQwvMNlYDpAWIRJ5cvDkK"
"c-Q7Do7hsme59WJK7uEp6+qfI4KldPi6z989FCrTCcCnJ93GuxIttjSYf3vj1+7PRYos4PdkKKQw1kI5kOi0LMXA1PZsX-VUJqjRSFAJe2KdFcItHqVm08YHMgL02F8806DANqN6eEh5+oJ-+7MDwI"
"NF4v-z52b-szgxnEeLP3x0FOPjPbIvUPZMFpYF83zcjAx6J0Ie1syqee8gijPGLZl6aG7jMoYteuulTUkJG2kBEEuZp5ht83OBnTKYsI3pkJXJOeSIZ6M5mM0dBeRa7WJWkhjQCBE7qLSKdVKRh2pA"
"xuCzcmyPj69BM7I-klEeehh587QiufNNp5zUKVlB1RgyJhmHfoDRWmpdcX4p+JiJMuiC2eWo5-M-ttqkVPGzIkPEHbkSkynpOBUTVhYM+PrVNF1Z4qcShNA4U-Fls483QIaL5BOLHb5eNIxswCHhuR"
"a-4OnNmh---jg4dDPuYPtw5jDnl6FrzUEMOrE-4oPjJQhj06R3OKuYrDdHV5QuSAxUeruQymmCo0Hgwp8uegLFwcZ5NkzuelgbAEoLCi7yJFxJunH8yKXnW0NNPK6yZV7LTnW7mpvJ4WoDxPdpovVC"
"c3Db8MrMZx8KlKiFTVv9iwZy79kPy8vUg1OYhgjgB++yioI7derTQltMuSI6ppMT8T8WOxPjIUZuhJ4qsS2MKphVIacwwdYU2PwtNeE7tIGxCs5uP9ukJhGESxa1J65EYSXr0sWbBxB+AXec3byoXm"
"WKkoxe2ZFQgYlP-49EMYqVN0C9Fpzq6iNvMoYcyd-9PExOmTbcoCrFBloxnQKOFUEOjxDKvECbcg7p0sKMKXH0EtIStj0sap2k8ZfJhf-N3DIVGeQ-vhEUnTdTjBHSOPpXy+F4ctaQxKflqyGMl91W"
"FO16ciXVlZTqjINCBCTwcKsUR6eC77M6d-9+lyv+V8AnAepYW5EmOiWrkmkuoNWR8NJIKLL-Bj5g0ZlW2TFbXUrWpmEbu1uVeIr17Dr1SvT1g5yuBkYZcV+LbW3GrC9nwzbi61VZerXhrOVNDUnTje"
"3gIuYGzG3V9Sv4-oQ4m63nC34gNkxSrPI8-J2OZm8zc4eu3hXtELKBMtWvAeWmb+eFfnCMJBVcBhtnmiPsN5E3JFB5tGyhhYlPt-uuY3U7POP4n--+AAY2FilmzruEV7tZrwoF3gKeK9SokL3N9YXG"
"2rD1K0HcfyEMwoS-0cKbcdjdiCTuGNcorlSMB-icdIH4+XyehocKnj8f8loq5cjRiqG3h3DxoxeJmIw7kTUIIrcWtMlmCJ6ExhUIw8D3J-v-ug1MaV0png8NCDWDXD+hg-9YCx9Wnu8uTABgDIYeNZ"
"xnISUqut351ulhfqbjXGoLWrlyTQNBXL+CNuhoI7CnGyri-UST-yTDI+wit6Ehbli87ddw0uuRoxq0ephp3-HpCf-GzusSaitbxNAm90mJGbU464Ks0r9GCHnNDnKOeZSjumRFsN9sBIa1MxgWaXDt"
"jhJVMkc21Id+xczaXLkcYzpRYdrPl1+zt87HyhNv4pMydcoskoF9XQrFQOX-Hm7160ZgceioIAR30vdZnw8Uy19gaIByeg+W-0VShyFOrma2lAHVKpAJiULY3K7Gk5NqY8WJiidgoiPt9aDFO8WsNB"
"sx8CBBSrShVkZnHezCx4LQvnMpN6bAWWRhlEVOFl21e2hq4NiHvqAm+KXFfas5ut8r252Jd04OVqGt+pJ805J61VFed097BuLT6p8qMgCgFvxIRmfuw9xAjH0DXBuxIUyqyvmVA5SpNk4tEgBsQMR5"
"2Kzo77mWUcLh3qMqkyNUqWqDJkmPXUm0nlcmKfawdLuQ4D22eLI-meREgcTr+mDeiEJ2y+L8UEOxN5irHEFW6Efqon6HBlzpCsuN9PVclFV4WvouRlqdy5NYxT4o20sEzgWMW1YhQwKy-gyLn-lVZA"
"gIcES8WrZXQQrFM48GIIEovKnJqatPyAZN68M05PXZNl-0FceV---gAF5QdqZAtpZZ7TG7qeBo4wWMUapFhcVIfHkw-Xh81NzgeKWOUwQcTPSZJb7AnYZqY9DHljljCSn0cYWyTM4HxrheW0qSLF3u"
"ViXcoDCcv2cs++tvNY8Kb-DblIJM8AaZxgM5VUdNqNjyVcFqBz7fKWpDrkpyAU0OyYR3fiu7Uypl9YuSYJOQkU8FAXeVil3k4tGmgwdLf-F2TazF1vRUe1V68SwCprcp3ISiW8yDZAa46174pYLsRb"
"Z5YTgkPFyMgk-1PuBSUBVebVyDagr6W9isQsV0TicKcAS46QfVakB8fp003rTmr7pZknMzcL1uLldyny5jbEbWJgIctQJqbbjW9MPblRyxMBRKF0GotY4Mt+35Zz2XMvaJzxm2VA6xXkVLX--9Wg3A"
"FJNgIeekqg3fSOhxSIPWoQ1IgFSXIwsjmSO14Bf-gI9RbNnhiZdE-YJyYCwdw5onssQcuy9gdmqJCGEEyiTDoGFZrbnN2cFaUrtNQ+9F3Td5jFhf38ENlPBvpg04S2AeBRcShmi42A1Ex8OZE2-Pwq"
"NItmLgf9CX0qHRQmJ1iYIMU6U3OhB4+0GRPvLA1sqM+XUF7xtzMjgXzWXsZxHiqjXB7BonT+C4rP5nANOyI9wvLT5jbC5-FAKQzosObPhOUK8JdB4czLp7hnIm4lPjaePxac+NqJE5SGA10gqXaFnf"
"9JqNO2ROMVvixqQRdi4c+3ftKcxb8Psu4zJ0J-Wyg4QyMXWoIzbdf13cR2ji4ytBy1QUvTdj-Ry8b6fx8ZPUW--2qhvDl1Y1iMo-BzsgWMvjVYgt2B2Z2-Brm3LGIAq-3tY5p15hl9kgWV8tC2EOXZ"
"OLOSvaIspEAxkRO5WtMwbzv7x8WBwZyjMACvESB+jGln4BgoUV9+2p6KYveARPEyx5nXOHWFtzH9LNop1yN8iJCsYHBKX1Jl4iwFy5veyFwYmaMyVTJcUUQnR4yXf0h5G7dOAkVQJRWrhMMSI5Uape"
"hDihtbOAJDMGpQBOPzRcBVPlDY26osG+FDZGRgLaXFgr4+lOJARywNDppneT1dCDR1PsjZ-BmwpiFFrsShCQRPeyQUPTJxKdom4fDvWkP9YDWomJ4WCz6OTnlPs7MeDB50Me2kCxNh5oSeyp-KgL9N"
"gVplXVqFI1hmmJRCdSMHm44g2165OkPa4VwB2ajzPwHaeEhI9V56JTxvIMp19tWG8Feu9YDe2N2pyDPxCtn0Onvsaa40Cer-HxXYGuFRxNOIIV0eRK5Mms8Zhf11MrFpdXmw+RRkGNR1Rc4qkM-aMm"
"Equ7MNLnYWdDX8ONHhprcK91DkDXPMXH86+hxO8+IlZgWEus0lNbzotTvNZWMnwORLou5QsZGL1IAHlC5a8obiphxPm415dQT25LG1r2gMz2dL79ih90HxVw6Fbs4MJs1jaCgz7kZrL0F3AXVeHWoV"
"DR9QEURc0ri2-qfZUPY1opFDQ36+da9PW2KJBox3y4NCFEnbOzz5de8Nu+k5TsJAenXXFnWWcBpgwbK0Pm35tvL8Cr+Mw5e3IcLNlct6bzeBFUadg+haWuSyfF4nle+7iU9Pz9zfj8bOr8GdAGtcKA"
"Hz-ss58IKG1mQhIcoXKbyB0vL9HnXijd+pW9tx6hpVrCO5xlcHGwhpxqWFI+PTAzGJ3+K9TBa6y-bw7-I6Zc+vmE0trMp4pQuqNtrTQbxulpCMMcnS40Z3Qgf-8XgTpnjZnZ5PWyphnh9E+0mHVXnQ"
"lM7axrNzVAbUX5vgH9LLJafLY-wbpHJZvYai1uYeSf64XQwiK5zhnJc1nOhlmEGnlRG5QsWdkj1rSouECtpZBVPLjQHQ4VYg8+bmqc4HKkqQFdljf4iP--F21dTATvDzmJVoJt2zQBojeBpNraExCr"
"GknArZ1IJ84fhzBkPMIW3daRs7mhtSYUGNzeooRKljErYklD+6CHtF-oGX8o6VQHGi7zCeUpiWVy2gJZ0qpeqU3EEq2sPksnziYB7wAkIFSEn1Vgxo1YKKn9u6PgQsqrOLA83Hnbk7Eb8arzMSJ5Hm"
"8BhbPu3PEhoXB4ZPPuZUxThTko7jBDnBjcTPUatgRWuRUn2vlUvy0y4YJ3NlWYvB5yG4B-U46SJ0hXUpA7ujBmRCpD5UUpS2VSYaExvCxSbUD3r6-ldCgtyScudEGlYMSJoGcTvt59Xt8XenKeICFg"
"-i1CJg+Y6gTa+BRrtSkfpm9cEhPEBzYUuBMmL4hk675Np4DzbJxvq08QXYvZtP0gDNMy4lkR8qNs-9dfG4h9vwVoaMDcBmY1PKdhrCWGsbt-IkdfjkiabGi4IaKF1HdPgORAYrmAg0S7S9Ctn4oXCt"
"Nz-tWuelefsSuC89bhSDkJTm45r+ZHJ34sCLElHl1cOx0012FsBCtzl+bjciFRQr-jKWLq2lu0HMdLMTgxw-8duBSqJHwtv0i2YErm8V2RDFLE4uyXXf2IivIQGyjZmLpkBiWuuNTtcT3zpSyt+Hc1"
"9aNi8ThcnqoxLWZbV5Yph-ycdEAr--l3YznirSBVKjRMqksH2IQu-C25GDJ592wf-wdD1ZLGJvZ1NCl54LBCreUrdIOYc0Qgp4Jp1rB7lP8kYbwKnDEFJ7Uq1Fm9I+8afg7O3oSuTUPWadPJKiVxas"
"SNs+2Dka1R7iDI4wdVKzHE8kfBRXg1bSVaV05wWBB3MPX1qQ+Gwf5VbGUWTqQM5zCLzOFgFZ+wR7MT6tQkGVM5+Ah9ES4JsdrGbsGH58UEPTHYiQwU4dWSh2CsDGnyGv+15TF7GewG-xc9eIUADKHg"
"8F3kkZdMkfj6WkiIc+CunOnYpjbOuHnFSFAuPi0s9z7ZiYyxQtbTv+LWW1ufvyZWJLngR0A+MJwN7jaf1MI7xZ71ulTbyGPFGvX+L7JTVDgicaRgsYHQiyuEg4XOb70bKYbqkctVnw4CELC+vLGjb8"
"NBWHkftxsifAseLr58DRTFYZGZgUYESVgnwMCIRhq9mI7FcVj5+1Pz8jYn1Sn2efKUNTGviUuAj2HMr3andjy4DPXcqxFpZVCifDzb+bCyqS1DkSzHMJUHBxxV6xi4eIzn8kjxIt7gRozXR6XH8u3Z"
"--5d26JPFG5eQsknY4DHB0sjn9rAVjxgN3gaoMFHHi2ozNWfTT4okotToJGVkL0bAa5kIjRP1xK5bb3hbxQmBkYnjH+hoRSANhegRMEoGWJjRvFwv6Hj9Wh4HY9uJW-d2YliQFQvfS+BCwip2jnZ3N"
"uj0-28m9HP0GYrjUDT-TTMnbL-T74kWoROw+Yxxn9XDh1MUuKatrp4M4LaEnyOYXZSnAAIdBUOiWFwlqQIzJAaVPEh5A89djzYWb0IEOegEbE-1LOdOQ8KpnVL6t1J9ifoATXYFaY2VMG363gat5Qf"
"40WLNM3+8ZVoHOBx6L0Q0j7ft+SMTl5t7pavmcCEjkU5niOxXdBstypYCGP2+foznlhawEZKVfbTgn7FOgFgaefgA8bo0PiBKQuxzeVePSvcCEVNEuJfn4kCI0nxDll4B2pyz8baDSpEnTC6ONiWPf"
"fPCyFcluJAk8pY2dCDoWvwcEgRxP-vwXP2ZS58DaqQIwAqEeLzuNGmPaQspd9PuMa6EWAjcWqjZ+dhYL7+uQs-2ZtUEvclZHWimm0Toc7d1toCNvKZlyJDxsRqZpflAW6R5bGELmZDWqyZXu8wXnWM"
"LuSVRXvWjZyuJ8jh6v0xlr+GDTsygvWvL33Hsyf0q1vtL0Y7Pzdv6VjTxtTx52tO4OjSIyfFx6morXakWFTblnGa4cmn2xU82-wBkeZacMxJ3mXAozD3XO1fiKxuc0uvLyoE7jBpp0ujhIbg-s5lIx"
"PrSI+sE3kMw-M-MWhomqd+L0D0xoEETcC5X-gwMdqTyWf4sOFIjJf+9mK-Zncfnxdebgx42xqRh4HbRL2ZELKg8GsLMhdwjtePvYy7I2imPBo530+G2ky9wRycwbiwy4bIlOSWcxdvtWMKDwsMcdCa"
"e5YgJ7JUFQhK54dRHWJa8itMTm2gzPsrpKei1M94E1wYKWUqIfkJI7+BKni6tOLy88MA5rcGiWDUDhQxmAz5HBHEKpuKT5mDr-AoA6w+pouBZZpEq118yyb8mUNsh4VsMyGVe1hgkawDUN0sIOPFpC"
"XhiW7mGyySig66QVqgy+IcVbIOJhMnINMrL3BphIvTFjcqxcPVGlhIVd0uKdUwidNJ3EbLTshN1fInrZUrh9rRFncqAwaIF9GUanNSjLa6CNMOBpieABuwwBJNE8CYmlgCxZEEUyQmKwrjEPoS3CyO"
"z5thUjzy2TBxzI8FURWdDhrh24JSBWh2zVZEKhkGyDAgU2Uli4JZe+tHitENIPbO4EKbIcL-zL+sM8rAGyIDHNk5WfY5Y1dzUDvxEk2TKBSyhAxOYvCsKEFtA6kQBYEl6kiwlYSoozM5CHqElm6xof"
"aqckgmWhjuabEMpaFEIQIZUUzrCqSaUMoO2NDWK6ImpjD2LoKGqjK3MKWYxbP3F0rZtoAcGyZYAwa5S2FOJ98UqIhQQbf4cRm5qkNUObBYKOz8mNizo6IgBtpZwNeDjZQ6zjCcJ5WpYBhJTOosfPC5"
"lxXD2k0bZm4QAUrWVPzWGKkBNMW6FJtTOxoZAxQRTRLahnzYzAAWSeXMjjLycRwmXmbQKGPgEl9kwOKpZyi-P5xpAUhPh6eVgLn-YjjcMygokzKKqA2PamKfDLtq6ljVSQgESO0h9yvoHUE0s5KHh8"
"akY7eMD4SWMn+NsoMTl9tLHuFa0rYiq6sRfU8jImGL58MunQIA0qhRp+-lNFs4rDENFFwRqeftVx3ekxuTEc8mNLZaAUDgpAYLXki6nTr5x6JJNZsnFDwgOFPRh02Hh6adh8SOXYxw9xSEEsctZ+Yx"
"sbRO7SdOx4+jOizLqjHpVAMJWTS-p1E84RI2KpkwYVCRy-MTSbFxAsrzZqXjMdB6LFD1BGf0crWsiiw0+OL6JCyD3FIXmwNE-espKGvmMvo9b9eGo+SUGVoqVTws1pUBc6iCSpl8j2EnHyCEGXyEnq"
"7RYP0dseQoElsBDjzIFzYElPA6FCvbJD2BBwZzhxMswKySqEYkKrDYxvBQA81kBEmglCzKyMH2Y5TRIhyxFH4WiyCgfcxkqnnZ7JHtSmaZZlHcDWytHLNMQoPdCqlwih2um+LtzqoAJ5wB5VShphUF"
"9CPs6AFNYFCeaAA+D3lnGJR05TyUW9gIEFWAzTX8eUAavMDsMRKF9DJqwCYTCjhEqxeOGkxbEQn47RLrNHnkuDmB2WTO48IDDpP+WwcQtNBGTBwVigB2rcIihgBs0C42XNhqqJCEE8I9N6RSunCT9r"
"WqoH9CXChTRxUciJezUlgMOITDIdfVGBroAQtI+LQXa9DQSROTTb2bObF1KDMxSA0S1gsxBsbIC40+1Dn5tiduIJjIKiYy6OQkTqP+p-5VMUiCxO6c70coaNHIAeqLGAtgMJKdqrEGgJShqclGRTJG"
"1OHA4YEjQS5lw4wIFFvTskNkgQNI9PSgLUyKysUD+M1GU7s4XoFUcFt+2T5ihihFUq2Z7IzCcgTpIDAumc1tVoawWqGCEpEOcZEL1xQJN-VD0qRFxYuMkSOS4VpQx4YCQMyC5w2VlxjeIky6gosV2Q"
"QmiWRmQ3db5zc+1AsNc0ho5A4qceuxjLGu14d4dAwwbxZwvBoF8ZBYHioBzOxJMFKNBIRTLxFksbQlVUQfCJ1J2IhYA6OL12eMoRFsKR40gGN8WsLgQcDCKtowww5wYZK5RZARkcgqH4agQMYPX10F"
"RkRVNhl2+bclgE5hBRETx7KAoPh5D--BEtXQjLM+Uf2ztVMyG9IF3lpFg3fK0Z-RY88yYLc6HQhCSt8od2AQC9kahPH7hUPkLLnYiIPC1iTh1yCXpO-jekhX7EjOCEkBYwWFmoJ9D59EZiq0RKKNhF"
"xQaIU5e0qjqikgVwFZjmVTKB3lI1WpY5GFVF6SJYQ8bcJP8zhE0JOGvB7itAZkJgZ+UfhqfAxYB9CqgII3ojxQW+cNgj9oiVjquasUF0OtZw-AtVmVXMTzE9FByrKCpMeCWKn4OCFUr1qNXJkjAsan"
"L52lkocv-p7ipdDGuOI7usaRI9lJR1eKaRUFj8RxiQ1juAIigYuckoeZhkJ+H6RgswOw5dZGTYf06P6uPVGVTokeudG4yvL8WWFHKHyWgOzK6RLvUp1jBEZIk6hyysUsZijgUpYSQ+wqFn3pMsMCY5"
"iCwk3G1WAiYvGYx3ySCNXuC9cYHQPINkXP3q2FNQdBLcGDThqCrsFFY3Y+By7WPgn0eIrETh1k7Q3GWCYQOy-FYG9JwwfmbFtWgynm8UiVlnE5WUeYvudxygbhyw+gdEtCIsUGqjE2vi5SMV1lqyxs"
"ZCzj5gBUCsK6SupaRKmjocVvj3Y0RXlayITCvo8MQXHECiWKXOjjmgnXNy4+9Z2mlTwFhVYWQ4BhBdhUTKlwCeWVwrkwELxIW1JpaRRegEebU3PgUWIHcvxsiTQavTRPlTfFrsK6l0VW2otTnfK59i"
"jxOjp4maccO-bAMKsqnA80C0frY-jXWCiU8MKZXTLA4FB+7HclTD5R4LGLZxlDyONUTkMqIYcLnGkUwiXCYjYrNOPTxFw0xrXvJ4qiDSm6yNeg6PCSRHcElhllQpMuG8yQd+R3S-Ih8LjOQ90pBLlU"
"iYdcDLJiL0HCGwcAzRmZL8nMHKDDT0FK7ehZB2Q7QD3W9eeAHDMRjAl-jjSmpmbcUosHVvP+x3W2qOcsfEmGPKVwt494xnXMEQKuEoWlwFPcJrJAzTxMihrpgLFAhxArNSVUCTma5qjkO-Hmh6Cwwr"
"rHACIRUakp95hupSiX4yOVS2q+JigACcUvhoMTP7a0t8VPYc3R40MJppeJqhki+48BHqC30PKtIkDlKrfG50plIv4kCQe5u2NhzqGOqsU+Pqd7r3Iqb3bg0hHnKxIihY5BLreCiDqBS8AHJadvfFHI"
"rcRgbR6SJBzdhXvqFe6SVJS7gzVFRia6PvzVJj3kEcO+nlK5+iPpYs1ZWAqGDc9n8q4zqYUewUlHmfF9lZdAcqzDatsWhli+zphXkQeUT755cVkMi3GLaU0K+TllkvWq5iKLFTlYHjpaYwR7ALb6Cy"
"LLiURgyursAuaY0NTSp25DImpltYDpDDsqpk40KIfgD6CgylLGQsVGeXu+fTqFwLWYqYZoqbu7iajQjTjRnB4+S6hjIsHnGqtdWNyOHbJpNkmISED46hoczgGTkqunufgoeWa6Nzr9rCWH4bYxk1gy"
"zgOqYPBpJY-8cMgmGFDkL+KVzUnj5rmZX-G0jCIMKVpZyu1cdcWhh6YPHEwdBsJIwCZu2uoR5nJIxKwHDBKqWWueBytoqDDXOqmcbwoUTTSnNDDqevjO64ZEYhn1fSXKnUiYtHeXclrr3JQGqveOX8"
"NTOpgSiAIE87l8ZNNtaVgKSCOlrGEO5AcwIL7KfL28iZ0xukbGUg8YCk1LDgRAKNIjcktJQkk4PIWfViAMBOrUUlHXYvRO4yKKzh2SFpbizXuovfiAkrGeJjA04EOxWXDQkNrqS15Sy-bsjgDMkWYX"
"F6q0V9NMUZ2bnvjZh3JgdMtZETW5HYSkjI5oQRRE2gOnhjqig707Aa+AmahFr6q6jewFe-4JWmsiphdjXdcriRShGFiVEO3t5A5J7uhzGCfjqqB3YBSAnG1dOhBpmOZO7LHQpfDulkWqpgt-BU+ZM9"
"j6+0tC0npdQLB2II-iBYGGhpptsg2mgXH-ezkKFfCoBLF5OYURPJDlm8nlp6ClW8Uj8MxjEVXoqagq9AkHnYjNKmbE5SxBhg1WrDMD+-qcw6gkxCDieAlICZlycsDwpF9uUSaYaNwSkfMowS51Bq7q"
"Kf2v6mNhAUU+xLKKJwweJ5gNBsNJqyb+GAhaaglICi2YSHxWLgAzt2zSCisKfTH784uPDjWKgu7VD6CcXqN+MDu0lWRstGapnekDpuAdGhzU5od2qlaH8zqXj1Unwq-JOq1WDGV+GssfVFE0HHQjcc"
"jZbt21EPJUPJUCEaTlBxdNIR2NAR5dQvMW0lXMVbA2ydzY+qRxsMCiEXAP9QUxSBRGDB7k-GPixiOpdwX5TSyi2a2Ep-A8tBPYSg7IOGmmu8EkK42LNTlQPtcLGeZDGquIbGfyodpDZmKCH02CPNcK"
"TGoFKdZGUcViOBtXYjrZNFm1OJsMQAKugUr+CjnRQfVKowMGEDLuwuVrJR7RjgxGeNt8c4aEBYz798FhHjfVui2UlHrUvjFkNkGSw0TFcBLhD0BUY-fhYYuUnYqsi0QPG7YR6-BF1AAHkeWlU-BhG8"
"HTHReVBng4HjVbC6Z547ZxcswO4BgHhBPJWcth47XWIGSd+Xx9B4OKkxuBjiTp2v8bwXarIhlQ1rPBRaLWQtFZC4Qk8fRgzZSQ4-F1geoceN0yjx-QC6EzD5KWN08lqMhUlMVjJsx0lLGCdpEFkmaN"
"WYx8AZDp1YP8HJda-4wp8LAyUlDvAAprGyIzSnYB0PH3-XInA5So7nCF5HI43SOlqo-KtnMSyoF5bVSnEwhtNhXsWPw2eZMaN78uYlC19NNPm9sRMYbJIpqYp9ZBf2sQi-wSZ6LvWr358sHYTxgFkj"
"l8wT5HRJJ6uAhecm0-Lm8nh5jmodIKrbeZl3rk8-ucoJRoHV95wIgwVY-sZBbh8gOPGooOt2ypdVifX5C8jzosuoqe-X1RioBoljCTITUilqFwlWLtWOyiBSA6WiA88XEUwGiiK+WNonWqm99RHcG8"
"VPEyHACYDKwIx0ZKAWE-VnGpKRb9lNGdkiZ0qicWacvOqrGaWyeifeDlMuYqgMNAqxCWI1r2ynG0MuiB0VAbnVynMVIXIl6myhxxx2cD+HTGxgCuUL1N+mSEnfBKphmRK8dTAqQNwgbAbKLjkb+u9L"
"RRXcgI86RnYwbA8Va5w7kz4M2DOJOScCsAfQpG3O002p-VcW912hhgorNFxszCPkl6l2VaJwcEXafEgkTQj5eSbYuZhjluq4LEF8mtFbrSaEOX1zoVH4M7VE1JQQyCyClMrPKfhcABjshRoHPJ+J29"
"oHqFuQw+GwkhNRuEwuQaRr45LXL02dFLub2CA9gtFmmABkEN20xBmPmIjFLjh4qz4+un8+3vPgon0Yara3StAhZCF532-FQUSJKHRML4poR8qltDQkqkwIXhCI2MMOLzV3KyS9LlI2V6zRG-Pipo8v"
"TSm9CyXHwyFmF5Fg2sJByAmK-G7LccC4haogwj+QwYaHzstVOLWK2EKbpKMfGgiUjD6fWnEXFPJioc77GQ6DTBucWygEfzx84oHCRsVikcf02Q0buboFcpMFsywwWcQZQTPjJfI7plpQOii3qZ9VdT"
"UmESJnS2WEy9drVpaNLzBmVfgqtLRl1C90d5UGDwwHQkbfACNxHB7SimkSSuHoVxXppciWo51JgjCkYuZhh0vUeObyEjZ3SqL-V+qitfdTkNRl8hSvlSP3tKq38VBw+YzI11hsBSTZBmOwc3eSgKnd"
"4Aw3wbdX8WmI4TEIo+ToeNJYS5iiiQmY+DReZfcaUgvp8sSPY28T6ro860pcKlK56ezbG+tM3CEwYNRoaMLFmhOSDZRiZWym5fMqQnPsIDjdpHNiNhLLYzgm0N4RlsIZVYP6AfT5ZVGYjBPHT-nPOg"
"5XT2XG4rFJur9ha4OChZGxJSGD5+OwC0hiks5dVhYPrJZXw4V5gR2NtWoQ4ojuqlIerWU9GEiH9xL6+UAFafTFlXWkURCY6jig-IQWU3I9IHTYcdDd7E8NBW4o20Q0BfaHc0VTV-P7fbKS977shLRl"
"FiTUpmKVRZ4lDBwGkrMHYVvYDhPjJNK6t7xmf4QBH9f1+gL3Y+e3WwRQe4MB7MdbZ1Fgw4NbYoeDUtp285MfTKwsFXKy66OvC7SxXOmyQqVd-Q4KID8alAl5SrxZxWqGd8oblz92oLWssJNVwZEkPr"
"oiqZZPZ8AdAMTjSqNbcIp91bb-NFHAm0KY+bCu4lnemnWtKtWVxgc+CjgFeYjfg4VotmHc1HuGWkx7ZHHXGTlb9dEih6gzlhcy2WgggcbiVpONSZFeBuOQL1wd+caOjGalMENxgRA0awRAg-g6jrXo"
"BRFrL2ihEBwtYvJ+LWBxjh5N5HUNVRpW8gghOJvHZkGT7EPH+NB4pmKIVwTqTUSlxOOrE029caRpv0y3pWRQ5PQswzQJPofIuoSueBeVGFR+SdB8IqkTp3j8mWmxweeY9okw6PgVPwdBANm-DiS1nI"
"H8cgHy0JjIR--HYE1pvF5g6HVPpBhxtGwLjFwXg4BlOqrOUEF9PpYvrJCdgJdVxa7fq5GL9CVu58ValEwBhTKcbfr+1hxoi3WX0ILXTQhwg0E-Y4MF0j7AjhwuDVcWvn8SwhiJ-GomfHxxKMss3awr"
"VvTzww5U68QgJBKRjntRNYHHio7GpmEY8EhxDxZJ64c0dktUkj+xOv6oLbJZakFL9oMJivxMGK43WxqqzJxtVEyzU39vB4gUAVKCb0jsoCHLiqRlV63x1fssgxsRchgWPASJ40sBG+twbCnYCcMbGk"
"svGUWznxVmnt+BYPE8yHMwUhb-DIUWXIg6NTKTFlFTasfgAlwTcr+th4NLUgL7CIdMltOWGg5-B+g3yWpRk+Y7kgks+ejR1kJeydFBWcW6VoNzW1WvSmEweZbmpjBCwQd3g6rTQrIEy1u0H2BeIm4L"
"AP9-9nFUyGHiV0CWkIDgSejolM5A6SdKQctZJoG-0hJ9dZwthMw62gymX2x+zhgVKFbRSyhiB6im24soVS98ZLMsEA6WKuoPh32tKz2MjcYOsumYCzRk7U7WvgQ0MMIeFLpiBgqVsY2gf6q5m67DJt"
"fP1GZ8FKGfBcXNE3ei-dvFE3dphKJhibfAYI2LLcPQP6ADTh6jDQLPxzE3v9XXQ-dbau-MwF1h42Gi90deuJSeq3DHBXQfJr7duBgAQ6As4wDi5wnhdHKdObJKIC9cUHL9AoyddC1cQH211bsaXIsr"
"9A-SOeQhmDuQokTmpRDuFmqzcHnE1ExmXoJFHl0VkCLaCZUmAVnBPD6mOdw0PBW65EIoV0fK3OdrdXgQBCDx7WALW2oy6kbMw7DEHygVZmh+XEHsM+YTmsDiS-YwRXJFOg376OcoxnEho6oEDcbLVY"
"LK7386wXR7VOP61Pnzko7LLTutNyOWkvBgo6eovQ4b1JqVB1hbrwVTUnIPFV7g9VZtNEYH5SVClNtMerwRi+OiZvRdynbyxMPMz0Mcdms5sxox6LgI5OAPscW44Z5F7Ur5vwd9h9cygYLu4KJlJaUK"
"jGL3JJO9DYqAx3Jqdjs-GLSWaKQSjV5h1OhjNbiYGaI1A83ETgvs0CK6Ptz-Q9M6pebMGlOmKRm9ol8OPCd+4ItuzBH6HlwO-HcaXB4ArGceFTAYXq8A6K0KIFr655OzXHSWOokl5GNxq2aYolQ6Ia"
"kA8jopXrLGrwu+O6Spjl50B8I+CUgyQJSyW238d-rNzosmllaUCaLCALXre1s51hn6Qlm0cc2A5UlhyC2797s7l6XgIWPbXISB9iano9vAKcXW+9NxxFSnVMc1mpC6kTuYr07VXEQj0Pi3i-2h1Pn1"
"5qM+RwUnsE8PPPMZETmbIC3m280oZijVELxmuqjl8yNa0LhsnZKc7+Ac8RQH+kqYc9JLt1KIK575JVD5fY2FGgITCcwSwYQ8YX1dg-XPLELPBNtEW3U2qmJhCUKcy3cn4lMxB6VTR2pw9VlsL7-bMi"
"+UFZ+XDIbF4u8bRiBOG1i9xTYpnST3XqDh3Jy1ULGAxeNnco0PD6tU2lh0dQWzhwwjzquEiIR8iipYoKV2s-B6KPNyTs7Ul-eyF00UqkUbIZSXxULC9jMGuRPeHt6CYl4HJ4sfhQdcx1Uio3oMqoUw"
"WQ2CthFL373M79-EzIC7aQI0zCaKy2H0Hg4AUOQAiUcDgmEC7PQt3YhyPUhJupVbKOkQQSVzICMgMIqnY0EnWxWfnQSoHycPE2tlu0UQfGRWRJhrOrBg4JQHJHkLsjVSmNx65wJgTcAn1KxHIHrYoR"
"FHBIsUdkd+9yrcpGKwXp7Z2TypyBvcXahwi0gXhG9i246OLzPGvHDIt2axcpEYEDV5fyYIgb2QgRJtrSGdjkF6lTjLtQoPzwagcmqJkAlXgSyggwq9ybiMkXmiTMdMmORpI9IsEQbB2ALD1KhkalkW"
"uK0IB0aBD4K9rXltS1JQWKjhQwE2TsDkolgJ9UeWUeGPB2PB5pm0QjCq2x2y8jKNxozZ0lpl-P2JUVapGGeNGefjlkspQRpYGkvUnMW1OWazqiyiYyIJWzWJRmneFMnhw2nMq48eFdriZZA2qPkZnO"
"8LLkbmUX0+WAEh5JQFSO5uBmONQ5mCe1YEdsxYyWVUlxRTXGn9oqlDUDSRxMvYTApjDx2jP18TxlCObDCdgfx8IhqKmqBt+BFs7rAWqK0QlAdxYVWdaBEvmydcupb9f7muLV3tQRltEXp1QPIuJGJj"
"wBREqkK0XPF4yAZVc7H14NkereZkAWWyejAUp8pcXOGm1CdzbNGP7mJQgIp2nwMWNowjq3gMaHQrzDYbHGM3I-O--f9B8QhRfO0VcQt-MSMbls+PDaEPOzkc852oPijwpy+-k8EWNdNgIMeONBg7Ps"
"52iyOv2ai4Rrrg9TGbtBw5ugObq6AGO1WiWfPcvT+lkBDCKs0gED7Mo+mhpQbGVQWRm3cFI0oaW6ySRZQD4glikVkWOp-+3BsAL-k4qxP98ACRFqdW9Zc3Jz+v4yKFdWOswTkTia+5nf1RIsogdGJQ"
"u-j4ABhEKuycsV+eoeQGkizIJ+vF6mRYlRAscyQNRFKQh4NCwQCJmFLTpajzWjjYckhwSiXVjVDleY4hhzU6GJVNkL3o9zAzXKnnugH7kJ3E8S2IR7Xa41+I3KDCOwXJnNa68ULJjrpzLZeclOYoJD"
"wpyUlObcvsklk4SnoUK4vLp3H+ZAt9iPj9tzj4xViRw4CIkW7P1cITtpz8zMkRnpFOP4jfKHz3krIyMUMsatPiQMDcRd53xtFzvlbnm5WvoVKwNefwq3c1-9VClbuUJHLJ9V9vJ1DsaJctbmFwAkF4"
"N7Fw8aP1+grJgIqpaa346GAm7o3QsL5r6AVl67-HyvB2jguGtSNl4AXFiVgu6LN5+lSyM-E-9WKiNBX208DMWXJ1Y4nCRicDV-ohzwHpGbCNFxHuJhGZDL9fs54DMdLiT81yN2tTQ8WcO0Rk219zn4"
"N9TK-D37gBmVrBC2srp4OCpJ5f26okTeb4oOHenHa-WygW342nB9+QaC9b6aYGrUqMxXoFHX4aZBzzx7QFvJriHGwemBEuyY+MrzMbwv5JZ2wbkzQ4bPo0h-5o70Hi2FL8PCvGAcOeW5Tbirkvc+K5"
"bBgHr93AoycIoJD8O7KxJ8yTT6V7RkpB--nnBa+I8T5fTFMf1vHNo1DZVfDwsbjsxhpfHbZhKUrNhZgcD-5drAypERDkyvh0VgR8C3sHNIkpjBJkDR86T+rA6KAaeEsW0FhszdQra0ylF3hKkKj5HN"
"A2zyfhRZku1RpNwplxCMhcKXTaV3E4--23S7Ru0zpzf-JDpJ6kfJUNGvNfFEFxy8vvzW80Y13Cg7eUS9CpEgJtTY47cTBkpb8Hr9SCMjQ8G-A6ORSR0uD+fo80BCvAj5UOFo4YxWLeRYCOjiEZFnIt"
"5d9YfIwpzevgLylWMkIPgw52L9UVZGiaWtGnTddr+ayCxziu7+GV2QwteytZjtK22cxQLGYjo0J9aOrRhTZll3-4uuyEOcXlDYVhYnu+Yf6F3s285QmyiPifPlOvJtZOFA4GtxeT-482ca45qaNPzo"
"peg6ST8fF3X4+RA8v0-Gt9-+WS5b8QPIB37A1G5C---Xmm---ZG4w5sfePPaUTLnVOTKpTw080wcxVu2X3ZE7CwP5-n4aOvmoMpytJGcS7A5+KrPF24pFSf8G58KoxKVcA9L9uKAX-4LOhYl--Zw2V"
"KbfCot5Src9DLYwi8g6dhPG4vQ5eZeHN9kg8HhY62L-ryVMWhpO+b2A6eXzKOzrCoQ-Cr+X14i8LWnaXl3lDYr+tyqP6YK9n0eTDuvae2vDYhSfhsVD9DYA449r-otACSReWSCZUkwrhESaxql8PQT"
"HDjZ5bCDhwqyMzNDJEZx+jCCA8RvbIARqW5EqqBFdaPAZtNIsh-FRGTTCjqEUqaoL8-4cmglsLhGiocllyRXULnoptGtjkukMNDz-WQpEeyasSY9XDR7zALlZkWoBkIIXfn7skbRBqE6gRy0kvQjaa"
"CXVh75XXJWE1ALRsAnRWtGDhgMU1kg7IzALKKFQEIKcnHU88GiSRVU025ivHVSufyiGzeMEbCEMS5IV-Kp+GEMIRbKUuVR6v-9eMLUprQgIEbaAzMNXv1xiJSzjAuKN0bIyrk5OxbxePlJpUKWYC6V"
"g5qfvNedWM7m1jY+bwQLW2yd4MjPp+ZgyNLgUemje4vC+-hVBAd4g7K-iaZMLVLSOC9Wm-PVl6XqBxiplIZmll4Q+OVs39YpP1ffuDyZHi8iJ3879-PzufOzgiNZrmReP2ys9Wt8Gq4-kZHJyuV88n"
"j8DlCl2PGiE1Znve7skif8X9EaPYPq8Gcf5HJahRdDvwq6VyGyxgexwfXINp2nWlMvj+brTu5G5QFbCxNbAwT1fJK8hUXO6uNmUHa+6YjneCDY--XOE8D9kvt6MCQnkB2en81-DyF4dYn97YHVguJI"
"29-y5FKcvRnX6Gflu2p4ODYVuCwpyp9RziHaUe4gZFkYYeASdpJgkFtXTjwFUcwGA7DIi4BmwE3ttz8GRw-ttFt-Jhm-V-k+-GkOsk+LQ7P059GlzqhEMjhl1agHC18JRE+UV8vr5HIjQKhtcISa8F"
"q08EfTz0Kv6Ef-TnbDrARnlxb-NblvrEwYk5gsin9mjXGbijvUwipHV-8P5bM8-cQ0skpRqCx2E+7Bf+HpBmzmNHw+IawJLeF4HIC3M3nugyInCk225Dn8MdMuxIllP6Pm-iwpTUw4qzMZVwGG2NdG"
"Upn8ces04oakawfJhcOAyowP4tqKUrcbMu7i2xRw+mJaFsTZ6y8qN9FGIbCgOZXhclTJ3GeBf0wQFjXNX-5vgZNymBY4CPJA6e7Odb2v7MiFoGonJvdPhTeneo8-mC6Xgy1vmzwuLaW160Q4OVKnbx"
"84iJr8dfYpzq2P6steQpwmMlk8WtgAr5kICHjweZugG8r-z5xGhYnXzvLJayjmPBpT9RhK3J0a+p2ov5vDdw9BbnWy-6rZ2GYoPiMtTJeB9364jbH4+K4lusxcOrwV6UnU2xJg86-D9gH4Piww339X"
"Onr0abnL4cLCx7zPPYBuf8W3+1XBzql3BttqdvpbiVSVxQVyRymNYGVdjUJrqVEJsxNPKTcjU1AJenlw0EJy+dNip4HaubA2FYLBr4ZrHJRQgp+zFwIr83SVqmN+jwUWHnXJ5kxLAFbu4Qa1XQxKM2"
"ZY8eGAQnraFvl4xnyQjFJh1O+nm7zkOxKDmvaZ8cS1rs8c0dyOvYdsQLX2xzMqrbqKBf5e7SD-6MudSwUhQsuhzGoMsA+lHanxWWWTjsedgaz2nYIBvDhQfvjkHMNMvkoZZ4hL+hcATYS+vRlcI7Ua"
"jat0hKcEFgVRdDYn24JJeU8iKj7b4v-fh8ZaOgjLBp01Agzl7AdzD3LDgwQ4EtKLGY2Sa28UnJ0vpKLg+Ne1NUpWGhlgSxvMw0M8wYTLAspPrMoLYBoQthiKmNm87Pf79F3GjegqNyf2TMDJ0tjjvJ"
"ihgZMQTBUny1dEy0uNqRcm8JUrUoyRAEXgNjgEFA+Cb5PgAohaFXRO5fIlYvUE8HMnDcj-nkA9BqBD0XQp1DTURctgUsZJwurVbvZWMkhi0DCBQXYj+LZ2m-HJMXaCPKWY6fp1P54UVE4z18Wixjub"
"PBibf-8MZofJsDGzBSody4hXwdew9Wrvf-69VNa4azCJZWUwvgE+hwc5SHoFIFiPcWMf880pePpvb1HX-t8WA3o5mpJN3hL29L5PGOhipdMA328GlXJ8cCpE2FNp3Ssi8f+iz--+WOv--35G9sSh3B"
"YvYtdt31ondXwHsOr+PqRItjhq3+fZm4FOPjoqjDwZA+DGDJ6TZ2rWDbr1yqZODHwPiZwbJTczmUfwy5PriPAl-91KI9pyFgSUqSwF2OhU1cSVTwt2PLvN9QAMH+bGzjZg+sh8srSTwvoY+bDrS1+R"
"xf9NoRoKoF6PdAnIY2GX+LWCk2HnxuPpWjptnB4ITwWrOMcpxv-gnRIUaRJ78j1cpTVQBYhYBtvGuLYNrhs1BygPfU1qWxWam9jR46uUJwM9Aptns+dgNxufty21OdFtQ9WGtNqMewvfcyKl2jMz4A"
"Bv--5+eI9y9CTzUC-inO9CTPhj+SxA9tQv8NsP6TuYDhAHQgb7GDC3FhAUGZ9LEetVdUOfg1VHWSN7x+CqlU5kfrfL1fILFuQ13uMDheD66gjGs1ARB2Z0KsXAJTijNYVZ0wOBO4niivjxEsOJJ3To"
"BwckoAMP---AAK5KxgsJTb6y3bG+T8+A1hzWqWnjzJ71QbTOVNr3+Iei7sqQCo5V-ZTwcEQ2Eu04wePgCko9dXNlhBKMQUFxK4omfCWFQQGh73O4f60ZOlmshgV4Vk3juPwQI6Po5yrFywVJpgcVf9"
"yolccWVKS1QGo28uaFzv0II1GJXlWNVKCQtjii8bJsFTFfra5pBTYZG9BJQ8+KZji4MSWx0tZoTgMpPTTypt8AoO19XEYBmpQPEqckMkIG6JfxqzCGfmRa9B+rRSraPlCgkfCJkz1WpGghwgIIWFV0"
"BKb1ci0qbJum6qMaODfYmZWSRh3Mftljc1XTRYsht0Uhg8aFiP-YyybCPnLBDGaRELLOykOpxJjNgSI6poZhUqDMEwygdVUHEJZxXKLYAaF5GLvA9Z7Gh6VdVSttvVYq3SsQs8gTz+PBIayNY8ldWw"
"byka0litLxycSqtnS0PwVXBXvbuaMmPO+XvYIF7NjAyaFuXxcyjKgNM6mwljQBc2S5abZqKvwg9Q1T8nFWD5WObMqffr1g7uXnNi1n+K3SdsZ9kyml8iMO6HM1h0ToX-8E8RIL+Huzi35kzuS2iytm"
"HGUlrqVa6QOsbiZ91vkN8eIKI9LAX5KTqmJYAOO6bE2vUpZ3sWIDEzxa-KmTJwv8r7NGW2OEhW5-n5AcsuBqeAZCxYBXEXgQejimWMU4djceWNOZj7QfDuWuJlBgZX7sahbMd+Ox4bAV-iWvnJ6cr8"
"zU1A9XnT9WJp6JsjNgK5CHUAVCIZJrKVh6KQo7PT3w-1-KaxdJN65CnSfDyLaOdd7UwbwBWK36u83jb+NVGgyz9bZo4vF8WuQ+5r3J--APmtaqOEBhK5N1XjDnF1P2-wX-iKapHwwY2JzMI5iJ4YQn"
"MXeEkZ3iB-woPy6MjhZ8X3fN75HC8zK-LUq8SgJeHSx2dWRc3jeux0bLmasjSjfDyHP0TqoxW5y6LWkSwU9UnsOZwWsXD8C5240h3I5yJh8LOoZu-ydPhVy1nrJFm8s9Zs7vG6mPe5k7ZJXsHpX7xm"
"COVmvHRTPsiktka3CW47I1wK2poKbY2Pg-4anL4YJ4-9OTC-ondnYei0Wvk5XJ---wACt32SmFkBJ10bHSDoW9Ac3qwq3noyIwOtwIm6MNh4xwd3o3clrqsNDfjrGYNGXU+-Sc79WTIkVG5eRiPIyP"
"-9hZ+AMDjbxwdYU--yfVGqH3qvKxXuJD7bsKKePlg8xZ+OzBv6E3SqbbTHgGN4a-pgOSEuw3wYGHh+7K33alLBqYU-58lnWlbEguXj0AKDNCh260z2iuAOQBahYhquARY-RMy5z9ZSmT2VlGiKYvUj"
"WlhtKVFcKgoETyFebUSrs0pTviJsvuA6kU6FAfyp8H-o-tcGjNlo8S-iFzTLhVypsLSWzEK8kGnwDW-bbLkDdi7j6X--xII2viStfjecbWtEBUuGVhp5N--joc074T3xzy9qgwRGXLG3T8IWoJEx4I"
"2Y6bFofq2cDOhdvDaIoe5KzNrfhk8KBO+PNxRpyWCTTHmzIudimbePTk50FaI27IPzuy3BNRo5txf0cwI3-PevqMsb-vpfvnGHuw-ktzxT7mjTD66bcX4+RaibSAfZPgZMmj+PRIidHBo--stE7rWH"
"Xq3DoC-PU5Tuti1uzW6gd-j5WZnknxnVaFY4CFwzPF4oLR-e1kzYwoTOnNiSG6MPvnH9nz5wRHz29QHSL5GWCXu+n34---+AAV37sX--qjsWmRTqevgHxp9oXF3c6LslYvgNbW4BD45cnKxJmXijTS"
"jhXk-w0jSgoqoxMzq5uDsi0cke9xpDkwEhvjIMIeB-n--JQJ0f7skEqXWOmaetOUwSWB9Cm8nNw0rKETp1GNpXw8yyPOttRfBQCbS3HsgwU8bW8fN0CRbvcjfbiuWrGgngT3CBh8HgQnUUbUuPjg6f"
"URTUkARcz-zwkMraFJrt+bOVKUtm40K9BPwNA9C96oSWr+PI+WOLBcFjh+p6PsukS9oM64Vp5W74UHUzw66qSM27DU4tZVzQ3jP--JCaxOCrQN8Zez--7stId3ofT0eOX9sa3qPbKml-VlJcOdGDKo"
"qytcbAAjfKNdWChfWAxRJQ0ToD2IZxRfi387IgY4Xc6IqsJCB6-Mjk-K0tzuQPKi7CG1t2RJyw3zc6FM9skjQkLEzcjX1gpESDQ0p0X2+TwYTebvgbfF050LPbIk6Ln--7MesTKO3xKPr8fo4vmocX"
"Yxgv8mDiFBjk4PKk6da5rYMAXmvFWtPB--NwUpJTejGIgcBmamy4WIx6yRgqISxq1JCPgLMHQOpCsEDCSaz5l-HVKg9ESa0OyKJDtvEWU7CRTM4owci5hbbOnjHU5CNZJFcWcjz4IUgr-SmwMhQgMv"
"QyAUfPTcxBSbPHHZ+z-iZxBTQ0tdzgoi4N4-cxC59DlZIcVWvBYTUoTV2HIFoHByaN1iWjbOFo5mWLDLAGQMGCfg6ZYE+tMHHjuyeCyKoMARphg1sRMlC6tAoSU2FXMISInQwVgbjrYjwuVMonShey"
"WOE7KWR-IFCSGKipDQu02lKQ1Mow8oEGxx09JSbODBjZ+HSrmgIU0g0QtbfvEVArGPw6KoJNGO0gNghjjqbERR5dPBB0o7HS2NFyDqcmMQmwUSRHqoamgVNQhXkdNGFwjGSNjxBxvWAJommHiD0UmN"
"DYoejlUgFEBX-68ARIQNg1mj5c0yX4CJt4gUObIt+0fcCjkR6ZJEE7FjgGUPOvT0cODgzBJJopslPTsiGVuXq6EBgjXmbcBP0EIXsqFLWVriWHjxtsxphU2CSRwU7LCRismwSQqlhV0TaXqHkctSUg"
"iqBK1YFnK3JCpzNcwINCSk9p11bVxBVoFBWWBrSNL-+JiWTeDfVyMqAD2qSFhECgGzOwAZQpt1BeqiT923ZV5GCEQrArUM7liq0wH8GLjBwOIxsIPBGMW0C4VKbFJOzV73KNRrq0DzAhICND7iVag4"
"wlFBF7pY3x0OFMqatUt1Aw1XCpJrgUWRTCl6x6mkppYuRMByoerqpjJ8ZPFwBMFTHrBsNwBUOqd07ZizxMcX8-BOOpLeBCp54QWSRsMUoTRPHNBsAs7EyllxBljUTLLARtgwEm1aZLbCYn+RCuOqMb"
"9JLtZ6QC0NhsYsFv4EVjNYzkDV-jK9+EV1vFrMQN7mYJC5BhPnLIYWMSQboij1s5zsrANh78PJgK4wJJHsFDEiNG8nGh+aC5NvUmnOYG4mxlTUmmPJpEPJtGd3EymnmuKgQbwwhijLbHhQKLHJQvGK"
"-ROgRu-GGgxiyghJefy4uCr1M04LShCcLno2MKF1V2aTKV2FZQarKmuvC17Jy9nlqaeYZHYp165CIKxhcu-WLbO3ItYdOwO4tDRqEFRoxDcY6ZfZEnFCKqFt2zomUNEEl7dCXJGlRoMTiGsJ05AS0A"
"A5aB-ZnkUG596xCAalABtkMM8BZVA0InFradDqiii9o0cwCyDzbqgrBDOp1nU3CCAzZtbVhXJTzJ9wWWaMEEexHBv1cowOo7RYOUMg41ig5ONlwbUCBwh7EDAzKAD4eG2PP3RqmAwAI2NArKxh6eNK"
"IuFZgQFaZ7ZycGtyN-MvsmG-CN-IG9epOp5hzMbRNuUgBedspCXGMCSwE5DJcwMDrJLF5TwePC7fEH2--DXt1AvAFfyPbFlbOh61-iZHLtMuFwWi5s0+peqUcX3sH4fleXMoBOpSRhoLCrRoQHLrW-"
"oHoR3vl98PnRpReM7A51K4RyZ13EIiIq0w6HIp-5bMGGA9M247PVPzrkjPpUHAYwk91sWNzALivsvTo9B3HH5UaWSl4nmZZ9DB+futsGcGrmcSiWGv2cZqt1HC3sBOnfYMstUa0Hxf-+bf3F5E03Zt"
"jfAVKBOY630WXZfWgtpw7nRMy5kSctiPhEePJ5aeQ-E9jOheG14KQKVphuKwrwfXpX-VFAm-4IYX8-cfQdFx2L+U-9ZBH--5f--+AAYBGffgNeWGlCJ4+RSoHcQj6PFlVsTWRldHRn+avojE-Kolbx"
"oAEolaDainZHm6EbJh5t8yVLOO-jdRbidHHj5xW1kT-8srIzJX9vaB0pOoBEyenkDeynnMkD5tXSSGXticvOt6Q-uxl-EW92BR5JSb5XQ2TQ19E-c6NCIND3-cI+f54t5hZD3M-IBNn4piZgGDwHRx"
"3k+1knE0bg-G7N8PUqFIcmbDssEooPAhIB02OwiiCSC9amFr4xn7MQJgDTozP8EK5uPgeglCCniuOOjYQ57mEpUFHGMr5G4GgwMEXD1g4QKULyDUwGn3ULH+NZy1FG1Evxqnk-TrGprGadikyrM8AU"
"SBBDBhascaRUbOWR6ctSx0cUr2QslPBgAJMWmAs+EXgi03AyWjWCSENbqcBgYDhoagihi4raDIyUtzgpEW6GSj3TtSDgmBMkw2J6COw2OGmWSqK+CVuwitbG2rHu5cS3Guicm9cf+zMwxu1QBa41jw"
"JB+SfkZ7FOyJVLPpcUvnjiIU83hBKIXtSDEFFl14FRzZRK-GTK6OXmrqlSGe1R4XGaph4+BxzI+ruFxsxCVLzYf5MV6jSJzmD5DSi+invDz70qagl2dHiJcbZgDfo8xHmZ8V1LFt0xfEE2ZOZCTXy0"
"3aC9yrczsGLreLi4f5uUDKIY6KK1h8SvJgkbBsa0JhjLR7C5OR8uEFfLsjYVrX2rn6DYvmQUHMrjrZH3Ff6WApL-8sGpBm-OcynWcyZPKJYaThTx13sCHUPiObR-btaoZkDKC4pxYIjRECwwpE4AH+"
"axGVnYkb4cfM31sT---AALkb9fWhTZUvWMcuk6V3XyzHkGrYUFgvhfroucwwPnwcpsFkY1dsx4xcDEYikjZR0WDNj10tuz4FbJOeKXbDArRsxLRkqtqn1qutOsRLE9sJCAZKjPMKWBCoHCxIcQQpNU"
"ZfmgUYzsyIaPCUueBnQyI1COYArqbRQbHzWHpix8gZdRYa0Qp2wg8vNpYqyIozYoLVbSI2A+hkybcf-ZjKAuSkMTLn0FNCQeIMAs0HZFz4C7sCcszu2ZKcVL4LCqNitAUgIJAEaLSqRE9tANZWKcoB"
"KtUmMwasnN4MrCFTyRQ8amO1EPH4YwbDY-Ou+J3v5Q6xnpyncxGTQ5WEMgEjYWmjHBcEqsza2EwMjkyLKlZ4NjCgTqZiYS6FYpVBw8-qQpNinRaFxxaY8q3UFHLANHA8OoFwcRqpaJMFSwMRIfzdU3"
"j2w2fMUEqNJ8dvtvkjwuSUzwBbt0WNwJWkjr2HJrVqcw-wDRw2gsPJKHqtkxMR-pdQejVpdfjIQapYSUMwSl40UYZmEiIWMgBUvA4CeKpY0+eZWIpxwuc6xsJFD84pgCLpm5IKhnIkIJVY64MbhZaw"
"Q3cCZHrCdMreq3cGDRe-1uKiLM2LL4KYaBb2XxrMgEUI5IBqUhFkt4OKJASJUFt8aDO8rioHMJi6rNkoNdG5P6EYcGBN-MiogqxIIJ0An69VIEsCOpnM0rmGhSB8MAJQunWZBOAZgUmPaJpCMQQW2M"
"hJ0GGyd+PRrYiQDu0aC7Y0cTaIA60jkXrCfrNMAm+Bx8gGihiajsI8lrSQEHB0boNJJpEfbKXtsouUtIjFvnFxizxQ0UmHQZmKn4wFSOwtK1GKMyidVk5lCmXZDQUmpSRa3ViRSKn8aAuIih0+hjll"
"hAU1BJMzGIHP-n5RtWzKwmytQDgSjSDGaJaJJPgFYIVWD+wP22IhU0E6wleGivjUagQQREKWMO4cCNMlbygiQ+OjOXgwEkgRJpyRHKlRoilfQcZi8xqz8RFGryKMnIEydDdWtwh5vHlZHKQ2HV5x-m"
"9iEkG5jSn1aEmSTbqKeq3R9eaSoD5XnyyJXnaQZ4LK+dnUBcjLMPASejzcnVTsyqQP6wwojFiZxaxHMh4PhuzcDQ6ig1XwWYUOVmX9riW8rCIiWuXHwaAQlQPktbwnwW+GsoSNMnwlcIQfTqQXPFA7"
"eZoKYcDRhlP8pzTKoqcJaYWBcf5WBtKhnwDsyOMnYht5GIixrhrRWPAj8gAXgcngS0pNvj8EXsGe-tBV0OBtw7FIOOp+bEdYoBfFtvNBr5fUkYpGHLci5ikIFeW2vMm882aMW9y4f-wcOYS+3Mz+dE"
"8ZbNbSj9JkXyXY0P6pgdDihBXuATs7U4xGOV-N8-UR387GWrxtLOxZ1fiERYhluNP2Q1pw+7ATb-EHgKiYsjs8Kf-i4Ev--18fyoRuH7tPJYyMlPI1rJ+oZyeOKIV5W9J-+qX494gri2cOm3S+6sHp"
"PYlPHVxE5etdbr+LB6AevpmeRap2Km0S8TCTR8wnuK2-5daEB4IMpju5vG0v5ItV67XqUyI7A-7Y-jiQONH-6p-El8LqhLc-CiYVBvivJcVf+vyFQAp0zP2jfh8NfaOKV1reZMGNOaOVbDWF9NlM2B"
"y287E1IvQ9Xq1OgJJAPatureoIY69AFm-6VyPGY944GhuVPVgUhLcHgI+NV5M4nJ1nLMSLZyu2IOR8c6bUIyjvPTnDYngYdLyCoArqmDfvb+Ajq-+KGnpef0EioUn--4LkmczosqeTFhOQ8TFg3Y7c"
"Pg6rzJH9P5Mbr1OgC+DmuyapVYd5QPy9bF2os+LlYPig4VxbD3uDM9TrZWxEU0dZ3Ae+DRY0PnbPtk1pLXiTmVg9V0DpGYc3BR2oG1-Ho4+zIqQbynijkA2Iu7xzSv--3yJX086-H7j3q7fNwTJAP6"
"nc01KUq-KLJV2uP047tIsqTphnwq-ml9G5DsbRdeRncRhCkyztEQSZvqoWtoaNhw5ja0EEOETFqEk4eL9qpKqy2tkECEYom2rkVQAIOIDzvwo6dk4Js24GMEeCZO4wiuCHMei4X1d812cJHZd+F8-y"
"sPUDhyOAwh6Tqrja6M+kdInqq9Yi20OYgViFHhrmCXSplJBGAbG4wX6WfTSMLUlzwG3aFs9EDUtSJXQGXaSU8v72INA92ChWr3GTlgdl4xlFwIc0fqFj9YsBwQufLvIZ0SfoDNlAY2SF5cdBmll+5l"
"cpJvWDQX6+ESAzwVlnTKKBhEjCyv6A4XFjowgP4N7aBVM7AD5oQnQiAwGsIIYWyBAW9K2mTCxxsrkjbvmWqe1pfd5fGuqNM80nXk6kwKJnWvMXr5esNlD152PDyBa-6fO3Xi5i21XkJI2xvG31uNce"
"R8WBN3ca53O70U4ezWr-U39CD6Jqe3elav4lI4PSJw+IO9u5n7JMqh8XNLk-D4urKeoYRKohATHpI1PAWx-i-djMVaeVzYOznKadPSjsfAAecmWOTnW3vy+zozAw+2vdwvXKkakdVCqD18C5ncIze4"
"hvlf8Xd7LuV38-Vs83dBt3JhOqoHl51RfJWb+JV+jTA2f4Or187heXk1a90EeF5F6bDRsRL6+SuhZhVfp6a2Z3UUeispdvLzQ6Wr1BBTeFzCT4sUOW9s2oTFzyiJE-jr+T54+DiQuFL1YeShgVT9YE"
"uNBpqSvj3USsL+HkXIO0piO0D97deSZj7Li8hOwrhYvh6SFDBneJb0JwVnl9PoI5RSMRIDAxZi2A8uzfFsNvb0LFC7WWWv5xROm+LWzqa4vzsKRqGTpfrZ6tg1j8HEg9P9sG5Ox9JiUNR3IFksFHE8"
"vWb-fAicIdzRlMcAHm1n-5AVq87+KeViA3u3Mcx0Gs4I+Y03sluea7UDYwEsg1+pPCjkFbv+OtxCndnNocillmTgzep88tqVvjyX5p8Bih02OQNYYxZFlyFJIRKWwL0RbX22Q9S0imQ7GMFUMH5KSH"
"lARGrmqC+My0PSFjYUa-jpyOsTv8u9A5BIxgN6Mo48CZitPjReDFL2OiAIWiN0DhZY5i+WqrVtjpdLEJDDcLXvCabNyqoS9k5MikWX0KhJMpucKYYLBMou10MYwHIIpKMZ1VA0O0EcLnjcdEGQaqoV"
"1xGXJtCD6HUFKhUUisFZL100OwEi8nlM7RWkpNDbROGNSKOCn+ZCwjWCYz7p2OftpgkcwJMrL6eBK47ZwtDqMJ1+rCHymRmCUiQBTY-HCg5kjmSyCUWlvozYlJnCcglflJJjDm2bnk26GZBoe4MQuw"
"qyQbkAVTBIh8wfkIWuAOU5iqpHpuQTIsEEwgLAO9IOkBgOrKwVCFRocqblESR+3GA6kMFeRHV51XOk5LJLHyLq2Z9zKMNXGMhVxQihYIGgrzCCxRQZ4FRAMeqOxmAXRZi3iXsAgbIXi5RrUr3MBY20"
"Ra-Kpoh5Hi9NCmKqPpmgc4mkCuIV59o2EconSCiNeBSPCho6EW2IghwiCcHpEqxGpi9GTAUYSp0JCePx+OPtL0AQBRnhzh8NPNNetdmF86VtF0SJGKcWWULi4xy9cUJ9cHs5VtLwyuV9+gSHJEGBiZ"
"U30y5NTOkzio-NFzOzF+TEU5aYc9g9fGykM-4+H+Tu6QFv+lcaoVxfEOgwpjWasHtpUtEKHnJ-PE6SnzgxufMzwxYHP-Fq83-L8y00qD2r5oRGjl0i2du0R6+Uv6UDkAyMWuLuUoVlP8+sVutO5yvg"
"egr3w5CkXrZtPr92Dwx+SfjXNpX0O6Xrdi1WK2P4sf4iKvxWMgnp+JMWk1UpSJ87I9IeaNNo+Qxx299YYjb+aDEinDZVr+iPpY-+z0vVCoeXexrXFa6F+0H4Sfy88zgRsxmJ5bzxG1x1k5cjlx+Hg8"
"sor5WnfhW1ndzr0dhamhA4PiUoTJB5qHsFxOJnaIP4ubmPXz4KRRuOhntiOcFkvU8N0uhZMEEAGKMZoRCVLRRL4FE5bniBoijKMUf-h0M1TPxDCjSWNSKC3ye-yqlRWBZagKjUvkxat8d3op4-UBRJ"
"eOau07JqXXiqOCQArulNyGQaRN34sTFilFhEWQAjxJSZbRgyTmKmjaljU4WwzuQy2OgmFkhF0CK2l8DAHgmQyqtpiDYk9BGRavBlZtNPAEDFVjqOY2ZeH9LgT+RRw8a0UQthZICki8-TrlyMOAZUEt"
"rxYqXHRuJyAiXVworBn2MyYHEqkGQKcGMQ5NBRm6PMoyc0pMQauJeJ9M0HGVzOciKDL99govWyveiZEw9zBkTRYzCKkPKlRxE0YhQ8EJR5vAPV5m3YC5OcU9CrZzJUM+YaHIQ3E45udU5NGx1pDhYi"
"uUzremCsZWFblqI4lSz0xKhAIit19+zFMgoFDAo4TQoL8Nah45f1MJEKkkgr4tO4jG9MKkcOzMT1FA6dhiLx+wAEwhqtaGr75WPXH5f2cATN9fHHmraKgHUzdGoAWRsitPU6Cu4EXAjH2GvP3rACVG"
"AWwnb1oa5igtfs4P8Sx4+ipuNrpyZk0NlwNmOHsIkphb8YMLYDKhG62t9GOPAENEkrBGZioa+lZJskUEHkrPIpNpdrUcUoi0g+Ef4GVn+t9zFwkpgc7BtbCdMf--8439aB90X7nr5VOTyPJz9g9Kch"
"z-AbBwAmBtWlIKzc1v3FF53g5ebmhSfgV+id0UjjPeDyYkKGB1+9soNWOLw1C6aVtNvR2R8hiyVGj-qmca1qBMRyIv3aEDY2Bc5ndT-k2lsmD4HF+K31kuhi2lNqx1PGhFS+XejZmN1ZtZT5Xo8-w0"
"PBK2OVYhKuEgSAF+Zbd9IzYlp1e6Ft2wRObjAGzIRnjt7nbzlf46VseV7fpsUa-mwcPWc80mOcc7sdjzvzxEI6vW5tZIvsI87X+CF4-Cds+mSXMH2mBJGoeedxF6Rqg0aHBrtmKgtDEh4CegFsvnTm"
"hFsX54lHDVpBOiYO7FI7oUormexXYGPlqPRaHACfn5IQqHsp2c4sDwfTyE7KHCNbizRxsIjlxyFkozpTAgtQ60qUZPFIpFjQxitQF4YztaLp3g2vUTREzBkm9l0chBQ68iohIuPpxGSspawehC1wPi"
"N0CQo2xdHpRZJtJ0EAFnxtYqvYtA1f+pnHsuSiNFEkk59JdBoUWm--nEDRwT70SuaSWZ6WVnPxuBCwAerURiHyZZptZ+QDKDLUGJNiFIAu1u8HW6Xjj0ryauSljFqAlha3kA+BOrUQhLeoAEIz46Dw"
"8MGOE1ylQ7iyAo1IH7Yz43LWupUW8iP1B1UnhA005DQAKZxTUJjY7Jt3jZhxladkJ-1ZD-OoqieAKH60CUhXR8YUxc9JiBCHJTOngL1CKkURKx1gTMib44chEAQOrxs6umpIYXK4Nfn4QfVTmjUIGa"
"xdvWw-KFoUnCkEJCjPf8e1SYJFBXcxAghkCaikSQvhE0FJt48CaRQcBFnp8UShjdSarlywqoIV1CYyVyy8LGx7Odl+LQo5U8STo3sPwJw5IlShlJJwTOu0qcUsAY+htk1tcyr6VaEKog3TJUJRfFk0"
"tOhiFT1gVky+Ri0uTIxQNIyksTjcENy2HnIxFiwbsFk5abrjR98uLH4mZxfCoiEUhWRwORhT75YYh5htHwIyrHkONzaFphOJgCACIiag1GhE+HvQmLZw5V3EMGZWjgE04kEReGWPXzUbA4UBHDXxMm"
"HFtKzWm0TI2vraMLTBRUUofvSJLJx1xDRLswUEFlZCqVImRgJMC31FFyUIE-dtHTSVkVryfzmGgLs0qQDwIkAqE4g5Ez8inw4Tcs3jxXRxE+yL-JmcDLoHoGgXrSyr4tnfFp6PIDCU3FGNSvmpCIVD"
"eYo6KWEn05Yat5k3hJc5cgWd40zb6UDr894EO8lmSnYAsQ+NNVxU1Jwl-JZ-S1CASWdDO3UToOOXw84mJjS9f6U2QqRdDGEMmNCWnPkQ4asL0hCrUoKO+NHFvH53LKpQDNDtsEIZUeBaSMb9zh65Bv"
"0PVbGwgkW9ws4XHOXQBILMmSuyRDvk2b1ZHHE-bmHVS0dsSi0wuW606j46gSQy3W8PaVixSnoFWOJVlDWt9l16ygZyJ7INpjRoDuYBjoIrXJVSSJFK7oQVV0CYfLB4WWRJgsCH-NiRJOAdpEOpXJsP"
"CUXC4MccfqMpjZ5DSIjVkuyMChnERshx0j6M3vX5peUBh1cXAveDWHMYQYwsUsi7qAb4xsMMqIEARw7Eg4dquN6gLmUkNwYkBRjU0WPnMvBjW7REZAconHJhs5KD7k2INSmPiFx7K0UrayDYdh4MeL"
"DZZDUZrDoh0nLSpVodppTO6VffTmHNBkS5B0JJW72cjqR0SSMDw0Irk6eXhyxAyxKHDuxtx9pxSsFMeDB-c3lRDIFwgBSjujJIcrK0ETRpCDbDU+QzK7iNJKFzBJi6YyiLIhYEgffx18kKjcJlClUq"
"q5KgNE1+kq1rQrSY+FISu9hYEPB2KIYMdIiMslAeptqgIqMtMNd6EvyZk5txvIE8iVRg7FGEOxk5g4WNSFr06asSExFT8aLQh14h8zMkWvQKRabrgEE9MJKSNNw5X3ZxdgWAHqPHqSxOXAMg3w8RfF"
"MPJ5LTdoHZxDvPvheT+rjROr3fG5H8f4mOnp4qjW+5+29d48Pbhd5mZS1cF6GKPQC9vgOcbBF6-AetbFX7e3BwhVOPhWZnI1y5EcDcqDf4ObJ7Xmk0oMfmnYHM2YVLkYSFgDznPMvsCdgPH6mc-8cK"
"IL7u89I5EWFGBg7EO+BgV4TUzgYIX68BBalxTHNTUMEF-j6yLJ3F9WHgW5Of2Df+DzsziwuUJ+f1a2KXeyrX6O0d6MDk-GUy8H9PiZMAFfKs6qskZj1fSuX7HaE2dtdHGsMeh4CLHGElFLmpiHxRJD"
"DMCBKoxcNs62OgMAxyFPCysFTyRk+YwIHhBQ55IHeCo14KmCKsXD78fMx7zgBTJkfVROVkg8VHuUmvgYaWjJZBNljjJbTPczOLFqQmRCrpmuqTNu9spVe-vDKHp5UOfGwi-vXRFVQB4KjRMJlR82Sk"
"n9UqfxZeIJRSKmv4ovOLzAaS0sUCgC0OCig0EGAc3cbEZmDiRgrVPZ0EmYSSElDSues0h3pYGjszN7h44xgWkUJ0+tgiN0AryPCoGiDRrRDPuevt9sL2JEqFsVEV1t4Dv2zJ9BYtAAqzPC0VvJupWk"
"eP5u-wLzPtmNojpycfVVemaApurgQX2ZCPvpsXAxEzEnEwjRjBJgcHkioeXTsDAGHpKGnlCvQwA6ZiUevtvtZoZB1j0lR0BZBu4LQiIKFnpUkAMLQtcXBDYFfTQUmIhXjfD1aMTITiHa8ehCl4KXZK"
"IM+T602oAx0gTixgVVK2gYzh8jKKIxHGAsxSDMJtc28ljssUXeVfxzxDwa9HL3ctWQTwSoE3eDWw8YxCRJ5BRHqFsliCa6iuYqJ2FRkUhzt51EIOk2aLKf0OrPnB0AKqj5iQUb2ZaPAJlaElVroxgV"
"J1OlraG6iyYw0SeO+5tsBwIG4HR9Ui01uTCS78YwJqtv0ziCHU8Q8Q3QO1mCTkEZz9h1vzs0YpA94Po554HlGLPBO0+kgU1QulVwkoSPiEZA5Ypf-Pu2lxJBSmJAVsvWEhC1u4hWswqqDePZE3RdjU"
"TVbHAsfPLAxoQgvsDybd8aAlR80v0MDTjwSlQVpQwlu4QhlJY1i1aNctcvIrG5NpcMhmdwAhO2SSlU6NI5JBEJ5Ecync0D+5H1UuCihKh8xXSj20xWdwhWAjB9AIPvZMbhcyhw9OnQTcQVgTsNBEGj"
"jh33Q3C6Sx6kq6S2Y6ScS8DEyU-FSQzUDR61eTaXMuez6tFMP9SJwpo65dhpW4KyjEUjU7HG4xi0gCN8tGkM2yZiiqss4BhR1b9nxbMUvZN5JU7kowuGJNqhJDn3FjxI9bPimJ7i4KV5fAC54IYU0G"
"5UZHRgk7iixS1KQqyxOSbQFPAXqpY0FM40QMmnBdKt2os9Ns41G6qWdjALzePaKnmjcwGQRuJY+ZwsIymkMWmsq5mR42Lg6xMqpGpka+iZy9LTRe9npKewqq6pNTIhxoweDa+ePRyDEk9jjk1UxQhh"
"eGiiFBFW5uLJGCF2XkPTjcjBKEws+RqKJNemQMAuWxt5KgnXBi4Ns2lfB6vJYSWqQI1Amu5gsUT5AFcoz7glIq1U3KMWAIeRIlVVkNVRWHrqFWUlCsIL7s1KxUdQkTNEEOYmQCT0GLuDHBwE-N3M1c"
"vmKhBwkjUMlghGdga6iaINiuGx9GFqKifpWB-JmpPCTZ49rxsflaZFu+YVQwwo8REDApeZ58k5Zb0LjEUijSvrCeZogUYaV8xFjQIyGM5OtKOFa+E9qqPTUBxcnUA1hpwifOjRyYJj4NmRSkCYR1Pt"
"7UljmUY9hcQ0y2odQUhc2zxbxGjKETUVuYsS-6VLVmYSG4HNgx0-FuLnKzrws1yMKSlEBdqGYYE+M38PBX5KKiszLjuMJGJ93lwoJoVn6k3GAJMFtEA0ZSNQVIpmIAiIVSqymBIyMa9hp+XjNm3ApJ"
"QRPpds-v51ZGRSzFNap4+z+sMErOGKJmyEANjabKrtEqQVEwmq2GcZm6hHEQeL-JmLiQoWndgXTjeg2-JlGbuQdwGGap30zkYV-j9DIFMaKikcTCUstjEWNcNyRCVUB4gzS4GJJjwimfg8UWNFYI9k"
"+R1hePqD1hSWQVbSWYJGbtwdxhJ+mkASeQDcgktpN6RpyoDnoCLLQRSEcyCEXGrOZJ0cesEHnB2LDxav3J+soBsW-jON1Oti4srpZGzYVKXeiVdkizZCsFxmJaAC2NYoYLB4zBs0EnJD27QhWrNCOY"
"HMhScYZkfUnYS6kwcWE07wm0mlAElSgJodDcyhlDYiplh8OLyWMi9yJji1zVOKV3au7VFMrLVoQwPOQ56Lm8wq4dpKtqLS4VDKJY1jkQ+DwwWDYyiO3aSzA-JyqI-OPj3f9rVpLmnzMWJtNAooE5Wf"
"aAblbCvkGVF6NdQ3cjSDJtdTO8QMz21vQ1BIxBbKZyz0F4N61URg8m0mnARDvo9uStITnCbkFFkli9vrKEaAYA-wofwMGRDLMD5sVMC4dbGqJTTsjtVf2aJFMxASR0byiOpiwgxodUREZF7DCSZzQj"
"Qs7PX4Q5zMi9XDl5iYBNFjY6pgxbBgyA7poNyFqDRO0lG6WKqaSQhTzCzn7SkabAZCjYOpx8QQeQUsccAbp7RwRGx4IxJGDyo9Kv-XrlUKsywYLT3KbP5G0gdI9jWONaUBptKDQAeKiG5Gz5Gux0wA"
"kBsS8c0kTw1q0OMhDZOo5fb1rwqwGHtTB4dBgKoUTLREyd5uwaAcjSQIliG0S6UloptDZhjjXCaFqj8Ik1Imekl8DCz95h6URqF5NoqsJeHgg9fJ1CiKrIYizIthvg4dvlzh4e6AcOMOwmzJLjJy5R"
"piPE9WBXzvMq5QJx4lwyuePNFsgXtiJJa4XgitehhZy3euuFTHV2xCJwkPMsYlzp-ACtniVd4sQ0MOq7FpRsiwG4rqiVQDWtvdtQGAnowU3dbOYG1MykwsjMGenLwTGJp-gZzO4p8slJtkTCQYSZiH"
"cQDsxS2ePHXXEFSlUSw8HCKoFTXWiQfc1QpXJSJkGUiHI3H7TADH9WZSAUVhxUV60p4stNpkaF7dkgE9Eq1XeRTOoP8qiyQ+WIwCcOmg286BhpWPtpmETMoYfKZspg1XAlHbVhbKjpjA20q2gioLS+"
"aHU5+b5mZlHwKjxpsSDoTjpeiAlAomQge1naQ8kVaF-0YFoqmKE2bDwsHJEDb99nNYV27Y4If55I3pF4yrBWI0Bl2h3LqpRM9EruHTXG56nSklQ51P73PAwEQ0gSOca9-csk0kSQHyEzbCcCYWZeWG"
"4V6DRJSYGxT5JA+1TYMC1q7obGmZmqlTDZ8tHIIyvzYYCkXM3Bfesm0SmFrROIoV16w+fL4Slq-Eq+TrczzqYM7aTc3EZM8BKgHxsWfi410mO37zH2bnnCSwHqjY6obmIooBw806wyTDoLOcisDEBp"
"yT2BNlKH9jcFDZnPzgThw+GpYoNMqfewY+1tc3BkT3b3xgf8uNYIxohWFlVSppsyrYAiv9+IG16NmpVljrGgKr0alu+wPp4bhwsFPBblZx83H8749EBkBvKMwPxZ2WUck3uQ1Fm5uHY5OCE5iUSkIz"
"VMY2B5HrRFkXbSkAIk2EJSJhdq0mpswWvxUEC1rV+XxuGjJ+IowEG3ij2hipsfbTdQcqCpMY4hsTPB2LeQU4Gu0B02-LjlAplO-sYlIq2LeUSwMDMV+ns2cKIgDn2bQdNDCZqcUmDhBLC6OEsjU2fn"
"JJuOdPh+n7l86HI9rOU0WEaJsUFRPgvkb+OKwtK6InBpGR09g3jsBbLNmOgVrPXoWfxqFAZYKZcih-xdrF3B1QVMIFdRT6mVaYBN2rIBf6CCJm8SbjePmfb5hq8q8MNiIyZhdUoLzSDg2w+4vQSFN0"
"vPsCkBRlSeTJoxoNNxoWNTMmgyA6G6Q4gS9Ki9QA7kMkiowMEMD2t5dy0diqs9QJZAklVSsk4oZILEZKgMDYfUHQg5DgJA6Hwrl1FoGBpgZjEmHOFdqSJExlELoUAQGpapW4efEZ9ShwsFlQUANNgM"
"iOes49sZeAA8DA-pWEvWmJ65pQkRKWpSaqwGuJ0DM0b2NAHzGFgaxighFLEbGK4qXjV7k+xYH21lp4u1l7QyqX4VeuoD5HDiSc0l6eUuTfV0EGLtZT+FEOQWEh87FuZCYhxTZlduD0pdzUdHa6XfPT"
"YFUZkaC5Dt6aF4dJ0smmE2f2OTOTMU1VNBQ4KLSKV0dFW8iAdaNg3JjtGcPyxc+O2PFpHy2ECQD4-KJqdAuWUBiTYHeR2LY3EsExDo+6WZu4wdckMD4Di5bd-BsjMFJFIUcR5SDhhGACU6oESWuryh"
"pZJoeMraSJSkAq84YKGuPk5NUPg2T0ubYwpRno7soSdmyULaHXklYlD4kmjYSAKWqGbFPWQ6S3JLA8TgjOCkXDUPm7cjFUCRLQ02opbE0vFrq+8j+xXEc8NwCnG6VWaOxRoje037ejORAQmhJDVDR1"
"r+Bnj0ZDhJ-oTEESTPysIn3otlJRfOrYxbGPwsglesj2j0YmnKxFSrBxKzabEu9gSxS--kWaEjjKDE17Q+qt3zdhk23-HKhCQBPA+iC01OS7rnhH6eP2Q+NjYvYEU5lWkpieh---gAFn4zaRmR4cLr"
"+BHi-how9KvIAJ61SFsXJxvBodbuDwuwKKHc7dmRUVvJULBlEDJjFa-6T0T-0JOBWcHmdPY9HVkLJ39DmQ6Vzq0FhvOxMKpCA0shK5NtYRWaDzZEo3Yyk9v--t8yARJxstNXhZicxCRwlIdQwniRWx"
"+f4JxTUshAvGGstYTySF2Xj4n81vL2ZFKiJ+SGcvhfBoaWqXUCPRzjIgVDsiw9b6dfinLZUMQ1FLXOVM4bHexvJyh-mf-KiO6ExWD928FuwMGXIKjccNZ2Kkt4UuNQiVSjLvkIWdLihnBaMRkWs1K0"
"IR3--9GQYXcDr8rVwOfu7ue5oYo0wHgKIdES1h5el2LE315xwnvMYtm5CvY0RDPaD5KtvGe9Fzr-4nJtT9haYJve-2dhDI-L0Nbt0NDyxEtj4HSvaSJWV+3M7zZV7FB0sZSBX7vM6eD-goTk35quFU"
"qbV2CptcZUWY0G9xZV2uOzg+aoFo+Fyp2mjjND8qy7Q3vt58vloSLJN3QUnc-qp1NGKj9bk6hKfJxlMUZPG+i105YFZkUzmv+lQXygI0fWWcjLZfjG1uk++3B3H5pR1+goTyYLpce11+5rsTKGS9Lm"
"aR13D2VD7lOg+XET3Mo4OdOlSicbx8aasMZ3RzZy9pMlZYUFNdbH6GNwuHnajDD8afTNQysYXGhuzY99S41Xhkf+7pjBWAcRbnebyXGHvPw9Yoelxweyh1hjAXj5n8elI01GFV73-iUshviQtH6-Y1"
"O9dpvLwSY0q8CRAvCAJUT6xUfdv0b6MB6SydA4jhu0UycGKAt-FaI7M7KXQ9MQcmF8tLaqC1nHzgyIg5fNFT8DxQOTBahFPye2sFMXTK3MORAqLLUvMJIlJ1RWdoenD1ubyg1vDvmceCdi+BrlmrZN"
"qTEqVumrPZJxMPOrAzp41BPgOY3SeRmcNa+ZFZl5xkIe5gjTPVAiYVJHDoTmPhwtrWaNDwe2vc--ElZSkfZ4b9lYmJRx5n66N2ToLpETvX3XM5jm6drr7BvmwCJnqZaRbYQOzgFS7rU3nhciFUK6Vi"
"bwdqtxslagng7cjQtBzqWeAWNLOcepWTweCVeyMl2hcuSmYuCmJBVyF-xUgeXEsPk-ZF-5RBH5JF5qEkIvea4Ak4DZMla2qjy2xyqSYlWOkwtVKdfnQEA4C-jT0synpnh7D+jDlYWpA7EfDRiy6GL2"
"PJFoYEPxLImBB2b8kQWVy5k8qs5---gAGB2j-UGcYlVq-mhWTSAr5IUULAo5OIIQY7KNzehkRuHoTJ2c1lWdXNdtalK4S7g3VcjgJHI0vlsoT4E9yJU-T5NQq9y3LR+Q9qwHGvpTDo0EGn+DnLnxoU"
"-ZYxI0BvpAxcPC2NCnPkSa7qdK42herPBw5sArAAx7sO7pVikjwoWRSXRnunJOaSv6ba-hk6UfX8GPpwwI8DWoGrOWa11h4G9070DidsL99VIXGiL05KR62yy6OBGmKR4HwA20g91UX-+QRomPW6jI"
"Xwd3GXxYyXa6IsqAK1PL4B2i7TcCQzxXOxKs2qg3CYEiJocXfpQ6CPP-0Z+mcnuYou1EUwA3qWSbtd6jeqUph8DP48vFpXktKWBFTrzIFhKBc-gz54se8AMh4ubIAofNi6yECJgxHoX3hXG8EcILCT"
"fTpaevkXBWuLwAKu7UtdgJ+QVaVO3MqrW7GIiON2e4-KSXlq22sJQQ9ydhSoNSXKBlmCPfwcHNyY-AcKLSvsy-LhcwjDHfcvSWMnAnYLwWBj4-56dAClDRGj4jijFvd3EyuhvQZXmciPSA7o0PrXUY"
"0zDws0nk+KKmjlCeF04LEbFnP1cYfi690lj+7tpQfCEgaXvYHiAzsShWS4ocXaCsf6dkbCL70vMuAZhCM4rLI5XEl8rEclC0dm6ce1GyrEMnb0ZrCUmCxS8ltzPFasD4nu3RloHi16zuYBtgonfcUo"
"RnCzLvGZDEFi0xdrM2rHaaPu52J4hmkwquauNmMr4GIiioyN3iB481CeJKcDkzcKZavyN8wQOwKh-JwMHButH2sHkcG2Zu0t6WO4oQhApVKErVUxu1nnY5uMthUXa+Of7isvgZZ2lgQoCfWKIKK5to"
"nypOTFjbeE4FXzTBVZgnkfDWUtL4mqDrCebF0TgEcHeoUjoPUxmPEkZkByXB5rsPGTub88CozInj8CF+4dVcobvE5FJ3O6EoSy9m7rREChUiWS6cuXhHKqiRPNmmHw0pgMLk26JEjix9Ln2trHlMMf"
"hHZXAeAA+PrZ00SzJgnZ3KoE+NIbp61LxG4WAlJZg86w-QpSAjaVENZwXBmk57OQlKbiaECVMoMj0jGi4n65Uv---AAPpHwDev6Lkd0rvi1lC7mFNuF4lCJC3TpGxwyMF8xSYXJg6-CJXpnOrUNwrD"
"0bDmw3leMUp3YdTojX6EaXr5Ojkkmyvc6nRwypsK1LI2EdkLuySplU6uFYf5Th43--7+hXCg5fk9jV1q9t-58qZj4kDo7S63PNWxebW6iVj-uweTD7wXsgJchfe0dNIBDBxQKm5zCr-c12jM611ure"
"7fwTkvfn63MrGYAABuZ8K5K1uc7Yere0u9iYqUjOaK45XAd5P-VypKWTspYNL+BsScveB3sBuBGkFaPFB5oXJUJYPYM8JDVC2gg4MPB7VX9tOdvxMCbj11VBD8k7awwsbjTm8LgEIF+mHrhYa2m-4H"
"jCGIo1UZDeJhhNi6lNqcJUXMJ1OQhwTjf2UW1x5ZCrrRLOdGSpyKlbiB0FApD3rkjCK2ZniwmGIRLYOQuUcIIKq6F0kAoD8HEXa+3Hr41g8kzyCOrIl2NHh5Wl2XBDIUehrnmihpfm50ozVJ3Qg6MW"
"zsCLy1OOzO0xakVq25qDupuRnAefj2VxMU1glWRI6qTqqIsRCIISOSXmAj5VQoqhlX0LJjX-FYrL4Grh6uGJLg8vwOIULk0UYHA1DQPAhaXBxtWsjxjqudikdUJZRwfgRsBwcCYu4CcDkNa8SBz+TQ"
"qE7YBaDQix53JaFchsWyu2k6tKwXMwZPRgKJWvtk1E8bYrsFzPQyuU5BXeu4E2ThhY4n5A4PLpV7Sv-X8C7plKEdf+jf0LWSL2XndLdYXbuIgcwL8MuVVGLje7ucnrc+rNCY3BZi+CoDWChmRoMLU+"
"95enS5CHkuCop37U8-IXMs+vpocCromnW4PNI-EWjD4Hp+jkdBrVWwsFQWH3b07QPxL0QkBLCJR0aA1u5evAT6X1EMX7lGB8sb5N8-B+BrRf4aJiRPDW8VetKkcvN3NVc207h7WgeLDGSxQhy2kP2c"
"H29EPiQFeOyJwAPf4PCNF47XFyZW16s3mNg5FD83z5PF2KlkB32+jYaXUL2C+4RUD39rlDcn5mudQ4vMjzc87D2BlJW6l8fE9Ybwq+9b0lszkmTs7im66o2tjixSDquBjC4sm1lNSInJiO6lDFh9TE"
"gSAatyfbNhAhWN80aVx96okVO0tvtl4X9apG3HkOiPNxrnMh5djhx+zAAcPkel6-DS5XW7PwdjHOC4Kt9DqUXhSIko3uHA5e8z5N-K3q9dDY4dupnYxsDdOPcBnHYdSt8qRhwkQ9xK9p2+jglSNb7N"
"tDhbmMP4qkiVxq9YT9sXg5Ymcvr13dUq948KVayycQW9BTyUrMelr-5fj4-Jp4VSBUFuhQil-67SL3GjdxbXre1VNuEb6Pj8KnxTfQkaDHYvw8Zvg5RfapghsBfA8cidb5tVaMfS2wAYL7f7q9+Wgx"
"Jw7XJ4rVnOB0SFgJg2lJcgEwqV9HE8eBvOS9itGzAtYvbv1cj0ieIsGjug3oRByVaqF1ST+jUoZ3xcHOS5nTPyLQSH07D9r5wJ3Yplqfn+ZATZrH3bVTarN+9lS8MqN4wQwl6nDLzGn6WE3gZ9EqIX"
"1g8vqr5uBjJMLYPQEWQvnmRlBJU-8-uy81KsH9Hy4psPQtxNYADRKXLo0GaqdWBiQvPW-f6OwY1DTJweG8v-x4RuXKziJE3gdTn2soF9QT-Gg2+pPw4uFd7O-lMfBX4vgW8ihpM2uTRxlNPRish3OK"
"ri5ikXI8KPZn3hAnI3LC8HpM7-+fFgyMuIenKEAsUZzPTC6XcsfAmY0S5qVfmpgsIWlJXFSbq3qweqtau367cV6691OvfAFwv5oXSCqcQw2jK-ERo60O8nKlDYvLgW7oEoVrR5Qsvq6XUxATZ6y08H"
"aKsysBKFBRh+9XcQ4OPc3xWE1J+fgQnOKDEAhIOyhPzUeP32L3A3a-Ikgp+qvwsVRSjXAn2IlRKmUzzOfzfvwz6HlVIIea9zF-+bp5viztTMlafA5gmHQpd0NP1MMtLa4eMla8OLLybszL8jwS4W1m"
"jp8vCs8sH6bMWRs6Nv5CEUPePPN4HEL+hU7r8mBfa-1ZhVofqQfMWlf4V6qcRjrc71un87EgawQ02Ws0TlXvANIgy8+JkJLytQ98OnBz2iQOPntZepyyd5ONIq5xKX4UJajgI4kHGJADo6+vielc1g"
"vI5jfX5VaMKfbqhwXuMl16yE6XwdC2C1gQJaVrdjCALsidADc0Iv4qQhc4G9-JqK39PUi2YtiruxOHpcJqgoe0AnQL0K8kLsed1a8cGI9keiDmo4sVv-UiSULQSB6SXaKeMgoQ0teLxyFLTCoNwrMV"
"cG2PR6iFw23CFowJEGx84Jx8HmQYFXgwsE8EjLLORkpCSURBKDOFAgKoWMbmzi6xoKf4WgiizhaYjJ1tDXwW+nlq90aRuQ6AYugIwSBkwMPAKIZOelp2Ruy9GivA05J3aNTHyYSkNyhILHCH24jQRK"
"FMRgjGJzpN-XowsdKSBvBTRuRaIGyeYauBUiiiDCBYaKEyEFPraaUb4kS6ftlgMQEFjET4Y+jyAMQ6cLvCli--9yUggD0jKuwBnFkLwoxRBC7ZMACKkzMYapGahzNrGiJXGzLG3WLgzcSPc0vl-JRq"
"62ZzHUcAfF1LWS-tq7wsfW9nxzMq8j4FX+0dwIsCrVmcyOZ3ePO+vr2snJRm7GBU-O-5+xvbBGB8fG4O9D1yW91j25TmnpYLUZKBXV7Qfaj4ZSQdDMt+Qzrx-AvYHDSiuKGZkSar8O9hyZ2G1OwZX4"
"vLk8N59zjZsRTV8u4jzv-HlK9ATrBcxEWX4V+uvtTMDU-ZA0pf+JaKUz7tblgV8bkhTLlpLfUFMNyhTMnFNHio8Mw6hrfaz5zPAyuTxtsj+-wbU95xE-wYZHlRPnm0K+xT71GFlI6UpbX-5lcRDPCc"
"EkWhhXz5nFazIGH7KK8XGoUW25SgoxzoO3NXlPNRUK7qUbRfaj3S6pvAsSyDChu5AtNMQKjosioqbwcrA2JU9LXHu6JdLPyelRXtwmLroUoKeiSJRBdhmZaor2DSSpJe3KMlU1kEsm5aj4iwiKsTO4"
"F03Cn40-sUohKR04pSMabXJo07abi6yzEvWuxBVUYIcFoR0CN6oZDN5LGxqhtaN23iBreX5Y3-YiAHHzkFSZCITvTUMLLVJU2OlnLZeANJcGtB8GVRQibBm12Xbwyg-CQPfwaIWyercr0pl6wxvJiW"
"hayhZI6MFFJZwpjQbohQoQKCcYWJZ5AiYq4WPI8azUoPT4e150Y5KHczmfAT5oB91zVCxhYN8jKl+VLUM42FMhj8D4ntr8Pm9br13k7tXpyYGJ3K8RSh4u97vM4+dT4JxonoJR2s5HbMxiLHFd8g7W"
"DmRKMO98zwZZdnUwBJQZ12mZW4Q2fdQT5Oiy7uaCnS8nVd+NcL39QjXb4--+x9GA5hWDPKohT+AmTy-E83lgxNIip1Wvz+71MQwEvqkV+E9oYXfUe0i1QlBORHZZqwnQ1sfdaHjNY9F7l2To-Gy4v8"
"sB6CHShLvhfNcqfz63gF2C95PEqcDU3Nap3lpXbhw2rMSJBS5e0D6ylDcbF6wxJqXG+RPzBxRZUnOCv66mnndx5WGVweoxB8qq7wOcRieuJ2P8b4qN3PXAAx+g7j14uI96xA+hjQNLmwpdAOyvzCFC"
"oydNL--QNdVYpOg+5Aw3pGNI6mBhwaNn+Bxh4QNXbJZgQpXn5ehXSg59szQgKfP88ZpyzD0imQDpdTseUoBjSI2lj5kKIJawdXIxtKA9l8qTDyKsq7iR5fLT8zEpQZhGxCp3N2RrF+Ni5y2H4DlDbp"
"xBcB7Lw9kqdrc5ez+qM-PN5W-RfjeKwBzfS3iRoGsbhpbUnebZqQvo8HRwZtFsuKXwaJ-cXelWODyIA1SJieR6Gj8RWTQ8fhOeaQFKndT2pIei2XOc7GbCd3nzcGxQ2OzFg-L2eBn-NOeBR--Vzpvy"
"JumRWtTOmSalD4IEtMXXeMrCPgbgKUTp+RYqM5LkbWBQQRz1InM1Okld04qKwO9v-FhHELg+r0czQ9L5sng5Tnki7EiULnOvTuRyjtAOZam5w0996jHkcbtYiAYBHg7SLz6bANG0x3ml9YWkRYTLmW"
"IB+v16d-haRxsjh5LU6at-w6BmUNiSP6ouzNmaELL7OlgyqWLU0moB3IwoJGIhKGdoTKHFqbYy8T4EY3f8U-4CuP0OHqPYmzB7XqYlo+5TwNX-KlYYaRZ2SE6mlEZhqedTp8TA4vYYoSPCx8Ub1UiO"
"PVseBaRpbWh8Ly--xVLEwXfjA8Z3xfitu6WjDVznF-7GBg3Ks3N87iI3xNK1mZGDihS7Gp1EOhpqQ0VMSIXWKDuFW+XGMcgfF9uVchfDF6VqJ4wIAOV7yZ8k4sDQ9qeCLysvPsUIAi8wF3PibOoPHI"
"jsHZHgUb6UhytyaHk-CTNTXwZvRxDmckCvyVt7z9P66BBRpgX9EHu5NTG6H2S-CHlWfFfpWjGduRzWUKHerEpsRN+zrpKyKlsKz20W1XJF-mgdgz0eR2vY7j1xO2l1-cBg59wPSxEsd3y4zac-yNdh"
"oBfm-LYnZWHD10WKW+gr+smsn1M7sI4+hP853RpEYUeN+O+q18EzN+8GjAUxSKWrzon0C+ICJtdTAplSIeR2MCuAoQa-OQqYsYNG9GRwydBrqfb49u5wPg7vpakTie+-jg-mdDTd5RgU6wvHPmG1z5"
"FTIBBzA4IxXCrh2+eIrhdY9vBxtTGx5xqNLJXLLxtOpwnqVQ2GUR5sL8YcBRISJ-dP5a+7Ubi4e1rkS-j4NypKY6Upa01IvS9FOlUy4mACDwPMoC8fg6f4y2UH8mRa5eWj0Plb0qGpzxT8iEho9YKc"
"tUgTv56Ldnb9DmpE+Fj9bh3OhibreuEwTikAyi6+Z4Ub5T7mkohmz04MwdgWvm1NnwhOhjFbFW2BqeGc96CudqUO13ot0HQ6oeF5W9QfM59-M5FiGqdTgbc336EA1rq9vaixvRk5zDmU+piVPneIDl"
"2GYE68yq357JgsweIZ5X+pya+1gVJ8ckm+vheEqjqYTzVljZKlG2+CNQ9vYlVL1cx4uJwVck6Q2SWv-XT+f---gAFSleEV0yFiY1ruwKhcvUNfkXs6Fyi76Ube4ZxAsTI1MzN4ssDQXDgUxd4xq2H9"
"buY0-CQCnFpvY61zOBbbsLwaFjgankJ5BB0i5rnZ1i2t6PeDY7fSnZ6UWakp+p-47F0hDO+-lZa9biyB1s6BpdriZWUVeHxAfbT53GCWmZAFqZN2Ql9QmFrVYEUi7vjxDZMDHy8bD-lyNovI-FEq+1"
"oY9zjdOziZSU7M2olbmdRo5Lldqi11sT3SL3AmyLFrNJ0i6OGXJpQZePA+D23Jkqh91iC-yp8Gw-Uc0kol+LB1ost+cpGmS6Wb3f4+bIVTraE3g5+K+f+uNpRmFuQnsXKOJ0FqsDJcwaELd1z4JMo1"
"VHxV0PCoo9a6nZWteBemwHKOdqqfV470g6d93LjhbpVLhB+EJyAYhkbkwSK8sbqgnMdXhF1Rc-O0LH6Xro7uMcR9XAkvQ+vlYUDSlI8gChdn1gYk7d2AMzBMlUqmdoVWcvQ5a9DkezHlihf-rF5P03"
"LbAOSF4PMyKvU+Lw8f5D1WZsR8qHXg4mVzNnO3sDVAQ4UCD2MqXzXV-Q+aWm51Y-QR-9MxLir5FXyRdPxYuVeyPdbMFSLPaWK2eInwqOOpWWVYlncly7MEM-2ZaARblUszh5KlX4r8aEzCWCeL4Gjx"
"Igv9QfM69LG45QNLNH5uh5nAVTas36C5UON3OJ5Hl2QuPCRJo7K2KhzJOOKZn8Vh5jzAJGZlTt63X9whcgX5RKN37ztkrPpa0r0CUmcSS52+V59gXtgc6ricylUXIYn7SUrgd2-5nKrm1NaM1Fo4dL"
"Nj6momnp9P1OrvwlufJSXc926lgRidb8PFL-M2Io-aSsRhPl-g+VuGZ2J9LqiY1g+TC8LVw7S16ABFoD-p9KyayL3xeICIKBfx8jYkzXTOG0H4FqdK4-Y2spbC0LWZn0TRfoc6Cw2j-Nyy0Had4iZD"
"2VIHt2My5K2ONqUMgWjylraVtbkhFbMjL5m6l8ESZwFzdZd1K0U4d1MowXCE5NC1mUccLhbrlBi-Sj4POxh-GPbfLcwkY9oSe9dP8axk6nYfQ0cbIJ-ABeoA4q8Ny--zpnz63--+AAWIJchqR5DXg2"
"dYUiRj9LSnVTWqBXAWB+vih-ArUyW+Py8y7t1APV2UIJFuWUHKicD4pMzuRsmxsWL43nynJG8rhWDyYM3kT38DaQ8NSlrKHc65w+z1sCUWUgiHKeQnsRIOJiI5clDECyCo4GmNKS77r3ElQsd1Xhsw"
"Wgcb+aTEfj2iPryKzpKPqowiyZTUColChkiM+BJ-h+uVZowADNMDNLZzF0u47FlJKXe1qczU6yR9tg-Ad8HkXNHgGepfZpQKM-7XmUUf2v6FDcZyecjtpS7FGd09qkmNRvwJf8ICUPLpMXRiMHi7tL"
"YJiTYyvKQg-teNfD1O+hGi+zeE8apIzVdOugdkNqJKxwpZrZB+yQ3mN+DO6fhYAv4enshUuaB5m7QwqPKE4H1PG1MQMSHg6DR-MEA2eFCwoHfA70v3eNwbQdksr582Hajz2sTjcT93-kUZl3mca32X"
"N1uNUINuLPVhYMKeJQTiZn8FJlnbF73P0s18jKo5-wm9A7wmJmp1CybnTInUc9XqyQ++8FHi39Mxcqd1BtQcfAJ+B52QVML5tCH+FTxZ0UKHF091a5nU9BrzkRB5QmU-y4R0WjB8JA-fBwDthC5pL-"
"xtU80ISBnnbNj6-j+rsFPL48sDGan3OWFCV+d2uNfqXeV1ucSz8VeW8hNsQLbMyShS4Glpymdo0XFUIwvA8vo5EzpeH0u1aYgMUnoH8ideAySvKheYpTs2AvdcgObdH4VMD2bzd4lXZZnXe7F1qt29"
"3DZtGP7BcLjK09rLZwjceGZtwqFtV3RWTJIW-uucXd3-A---lD4ncxyOX-Ff5GVz5lqBRFZ1RQs-ao0MXT+aTp4rkyNwZj-kKAQl-dwqHEiia3vc6gcPy6DvSns+ZciwB-DqoRweL6MbzLcDU1E6XL"
"51yHnvZ81DW6raG59xHKysj+YBA7BvYN5fKiIT2fR0-B5leJzcSG1rZh8aRFqcLjc24atxtAhuDQIq3uwNF22X0aGsxx2BHOY8bIxpKUz8OiVnfleXc72YJqLUNCN-QCySJT+ZmINmzVZPP61qkXCw"
"P3h8FbFtRxk-x1G+qQphqciRAHassWhUx9nM6rljSEsZTlUrFxv99AvPCFL-ycb4MX-wrn2KuWbE0t-58aMUtayIUOlE3eRmcWIdDw4w2u1PztUT9Hrn8JRTjpNBx6lU6nqaERxjPSr4T7MzHUUrLj"
"qRJ3o5RHoe+EXwAKV9rlPYZe7SpBdtruWuczt8BD+orWxoSE3RtPZWOJMHD4mzhI2dwprQvtKboPU87FhYOxgbkzV6aTz1DtdLdQWAzVtCVwwyHXseC3qWCMD3+CNMc7d7eQoYlERpL9BgwwlHEI95"
"kKb4+ffyMYeaX3L2SfwAeA9lEYJPkl4U7LY-CgSKMCHBwODBekE+GFkLU2jsczMk6hR+dj6mEh-pq9H--5+HwtripBd1L2-dXhH2-SuJxsDOOwom2rM0q5Kd8x2Be9Huq93mKbcmK7BHXLy-scLQxM"
"IO3gAjC8FfTCuRS-ThoLwgczwguBsBYIpyo9LRxPhtpl6ZenlhYIVDQ-mf+neH50Qrl432WhufOIt42C90qnWhQ+QfWxuKdC8CsnQGWlG8Ow-oT1s3MgV9GHbhYhOEfIM6Ki9EWAZrfj7+LsWtcDQK"
"SwOmNjQO10OJoUPm0JXwFE-IpDcs97QHwsQjyensdzUJtP-GByRTYvKnc7CufgyObHG+TrpbcLdznMbB4cjV0INFub4mpj+lL0f5-46WbCYovyPAxIOn89uN5Vi5ameA8pFd4-V4wNTq37lsNq9xV+"
"HlzsVicZEgkwTv0TGe1mQj1c-TwSAQthaBFix4pxPkqBe4l4HANkpI86UzYmMFt5aRlSrCxhCFmfyMvfLuSZho8M+Dyb57gtHCmodA6REcAwTIJWARsHGHMKoqLzMwkrIyBj8XFleTDj4AChxvCwd2"
"PJAkp8lrZU+RDJHzri8mOBWFfb3k8ybcrCUzyiRSk8ssYSI4h4GvrAPWwRiqHw1GZ1NvrqzJpxEXKQSJfQXYtA9CAOnKQ4TFbG1aMDcu2ghbUvCU5BcSYGDUEuhqpzzLNMPFKodupKTJ3H49sHfB0z"
"6sdRUAXhFJsEjRVcgOzZptQoybuAENl0606rGKrutdD1udR-V5a9iZezdmuV4aSYHRhdo2MAP3mGdAGJjLL7BujwBEdurNhIYsGbxfWC-Sh1PfShyMfa8lKxw8STra0WF5W8pWRsAYnC9XmNSo70yl"
"naD+We+phRomo9i+7Xvjc7FmG4bvBo-XO4cCZxP5vtl8zOzcvQxl34PR-T1OEhtcrxPRziOsyRhSpuXmRLW5UY4NfzflaELjDQeFCXcvUF353Oc34jeFjd3PT22n4ErAV1ZnHBYCWiHKa-Ydn-vwSQ"
"yTN-YGIXUndGlnWiiNSZHUzmjblP+IzK8XnwPFUYV6+jw+Zueavhwin0ioN0Xa8g7LZ-I+HKJCs+qtgZNLgb80T1u6xa2-IZamGvaxKdo-NxI5Z85GQlx+vsw+ZB-IRoVoro2fsdePoem4GdKsvNxZ"
"-q-YwiyMrX1+dCrgTtjUYUXp4oPuVF40rh-miNsHGONOE75OOY2gLkf2cemH3PLt8CFX-drYky59BjzMap27xnWjLi0jdtbmchobUkzcHQKxFGmVbe9aOQPWoc6Nk182MF4PTPYB7crSjAocRONhoR"
"mynFqExX+HJXqlczF0yeA+rwePzB2m50B6tKEs5ylEjX-s8PLR5qkBsiH5IPKpKVGdsZlSiVa8TmMaXAxfR0sfcNd1M6u9odAU+BxzJMbpQRKnREXwYBVPxaRWh7EHm18ehwZ--h4H5X6VG4GxSD3Q"
"9vajaLBpjP03MFHNnD7l2L6mH1OVFMNSveArgtvhgxDug4nFw7oKS4qwRI0+Wc7x9Zz4X+D93XrfI67EKBfrzAdhDe8DpUq0VONztjPuNQ4shzatO8Lig-h72IxIbG3BLJqZLI+p1KmnNx9vC4cTd0"
"3fB7UDwRQRjYtO7ahZVpW0ZH-z4tNceNinRCiaUW25jXNa9c2HKfGRhpcfsHmd1Dj0YY6lCvp6gpCu1uMbnN3tWz5HlQuwQX4rtH9aTk7kZ5yDb8EHmW+iRjeEgbCuUNAPR4C2aaqUeHsgtbBCvAxA"
"-1ofhQd2dF4dwfA+X7+-TU8lVmrcG4TFiu7vA5nUSkxFe9odY3DswwDsZSIebDy76T2pcjMO1yaIR+NmZ3m-Lxw+x92Nzo1lwONGxPzpXgCBgY9j5V9EGURhiy9jGwfM-60jguGRDp0LSKU7mZIt3N"
"7CJzyRvmY9VnfV1qdKARROd-v6mkIgqS8CUbU-tnXYsfsdiROYhycDlhsLs7VJ5wMehOcsi1ZmXB5ObfQGr49l4qs1AXE8KDXQQkbjITUWQhWlEV8wZN31BAphq+vZbpe-NjsMFFJ3iclgdXHJC9cH"
"HD1ESTJ4pQVEGS-LEYh40soiXnrdpCyNSZr7fIwvKwQ5osXhgpZXmM1MTNEjfaiSAq5clVMZJpEMxT+lQkoyKMoABGBNJz0QplrLh8mkU+EmWlpDFjaWWfItxHTFRgFa66WQYoeuJp2EFhmyjFKik3"
"eM6IySZcCQB1jwjlRM80nWa5rAnJdK9cq1IeMeM4CxpbqWD2Hz5IPORAGA7sC+Z3rgo4E4CXSl6WUmIA3QUxo3ITUIafRbZEslYeOhxgWaOCL2FZOFHLnEWEJl5joda1oS2uHUVUNm1spGxLOIxtSf"
"-nzAvKRzoncShZvR3JW-5FNMlrjiS62Nn4Wsh+0D2oMMw3k40HIFn2giIGH6lXnak4KMS1cv+J1LyZjud4nEtbMsZQOA1YkRS8ltTqZTkkgzNyatWEoZvfg9Ed-K9tywfUJ16it796lgKwB9JzkJHD"
"Fs7etU1i3OdQn4vUj5G+NGr48Mgp93A5GkTwYEuZgTX6KyMF7EaArSvfIwk8KWU4BtQ6-9tqT--dC6TO+4Imvzftq4V+3ewOg1aqB4E7fHbalzHKZhGsny+LwwddigRwaQVymXqbQlUgQtAXHN42dQ"
"zmHBnyrRCQby54e1xzTHkT0RULys40wqqVWqHR+YUbMLBtaJhy31bRwzFu4mu3KZBm3DVUYJyGENQQmkvp2KjNmsTbQpV1EooXKZubflTIEJCVS9TyMuONIRBBSHf0GJmTtgWea3FwJuSw5aWvUIRA"
"+hD3BWmQtib6CrqYsGYU0DKmqaqlCSeigJOsgj6ciDsn4AikscPFEaZkhSVoaKxKDBz6BmrFMFYtmwUUZeGhiUZC1Esb6E3MDZwog3sjEyZmRxclHBSzgkYZSL2FHK0dQYjK0VMKX751pUK93bV6mE"
"wRTNwaa-c6D2lOj4s5CuKrkCQZLvMvgdjxXocXyJV2VwtJeXayk6ukfnwqMtIb06cFn6FL+RVkVo0uvh5WfgU9udHI8yehmQZChsDPKQ7uJrcBPHuGaXEl08V3mXJp1HIkw--dd29ZX2a3wXbrUTwU"
"eIpxvu+q9Wwv28LIwTSvCzPAhdad8j1s432LnhTCRRMv7KeQp0UF8zx+vgeF-jsuNxKGhPgAeLsD9qtjoSbQHw59UOH1U50CatekNE9DcyDYlkbUX-bmkg1jGwfjwPFp6OyCng4cJqcxl+kwNjQeVV"
"awxr3vsbW5ln8XWyqSpyltnAlIc2nuaW1yc0vJcz6QivDZX1-Lc34rD0JpbuRJEzE1qj9jwqXDpZM0gZ1KZsjGxOUh+ELOFqug5+Vz9ap4N5cXacAoMSsr+EHPmY3f9TIid3DzmPhaBXwYsRe0-MnP"
"68O+PK8JGvyNtWvlsgsULDn2-+C7Wye3A50UAI3s+Tha2v7y3Ss9bjdAAFaV1-h3t7jFzz43X-R8CAcdfjsv9LS6BPq6FDyoOre+f8Ctx8HRzShb1RIMfUCheSc8gDWjzqLv4suYbMRLkulGtgduNO"
"VW4c7MQ79o5mNpxDK27OW9lu0-w7cHcqeAuLQOptYm9g0+5zkn9az6NLmziRKaFPKF9zHf20MbCD8wOYEGrOgyOUx7eBD+ijWHxuF+q8JY4T37x8Ctdok6cjjvJ-ZrRKQoCUGgdbAAP0EcfaxvACf0"
"ieoYPl+-ywfqFB429x+XJvj51CvjQkBzlV6nI5Ol+bli4zfl3spacjBuA5nyFfrShdfWD512hs3p-s0+lzIDWxK0eDjWBEKM5crGgZSLOQx8wrkxhesN6-Dq78PdfociLGH-krNUtJUS+mTcQ-XMFJ"
"JBqvoxkYdfqxykth3OKmGzmDA7P72383rwSPPSrGgv35RbSy+ZJhwK2JbzfE8bqA0mvBxg5yiMBvTjTSK4Mu+5S0fEBgzIxlCramJ8dvZJMfk4wtcIj07Ub6DHAQ6Y83NicPxMv9dCDjP8ljJflIR4"
"kkHCyVtxPD+2IF9K1tUcPHywOBBwAwZsaaQ5EDsEYOXmSUqfuaGl+z47w2V9mVsRN2VBYcwvc1vmaAoNbU1noU5x-PicTGI09r9BnH53AhS9eRpZYuxOUw+RxPCkRs2p9jDrseyGAzoWqIomv8WNMU"
"qILzaYFiv+vU4ZJ0iDyPX+DVVHvi5EEHX1swbk5Fq2Huzr7lWHm81Fo46zRl9BRXrUK-lbEoGf5nvYF7QixZGX-GpQ6whTmbSz7monZiT+gVfWBU5FUcXUx0lzvANzQdhoQfwPAD-ADQ8JGlo9m1XW"
"yfb+zzehkSx--pkzpw+E7QxOr3sbOCzCL3qYm9ly5uUdJKcOVomuvcLjTbwVny2UI4dgXhfF+6q4B9sfcgW2GsL0LH5Ej1uEPKHyNqO5i1AYovI1g4udd8vdjdKtq0pQQZ8DWiQ8jS8Bzx7lHs9nyb"
"BHNnFlRosd2T49QS3mDqDswz4H9FzPhwuFge9nwFR1fJSjUhhpD0KHxMY610e4IxV2cvusOA5mrx8gWMqcRX1QvCTno8zqPD3BdkfNoZTJKuvjHUKY0bN1xSvClIwXkEPkxfKQ7tKEqBgZKQrGAdtG"
"Nf1I1jnQN5rJrcvYQ+H1aqwDUj-38adpTITb1AmNxsjfBmk-MtePqwYM+zP6j3Ro4I41KoMFuWQ4LDlGrtal77vTq0vyPVl0mzJUXIxp35Vrrbnhaux62hNrFZlHfkbGserQ6mbn8AH2u26T4-xd3K"
"yrHFqdDEJJKN-IO6KWb28CPUjRl4IP-z0sBHufbzoqIAq36IHXL+LlL8SjzzvVv8eRmVHb3QDPOyCksbTCibFNaR8cNoPTJs7qXgKiGvRtchZCvzvAQEeIqtSVEU-CsHLE5F0PnWePK0PML5Km1OWx"
"x4mFv711c-Ehum0NNm9lZH8ofEkIDDZOlt9KD6symdEs9rjqanclELsHTdDe6BDA9b4m8p38nXalJmUiDyQg4nS2l7z6nritcMogHmertg9nj+jJrG1jceZrWP1InW0kwEOBzggGcaD4eNA0kyN4zb"
"v62BYwyqln39nI8RBmt1O5ezcDJ4ijM5XDisnYi0c9hsx4jkEgv7OAAX-JgWf-sg9z4udNnkhfy-Dj4jGu51O9AoYGYPC6fQW0MGu9tv5Wsvjx5YegxxQzQwUQ1R2umY2M+OQQpwLATJXCSqmBvw+j"
"TdLUyCGFxT6tRKjQwCglpabog8qaWNxbMSsjXIUBwH3t5JPRr5jMbdkspUiWejIeooXw4nRQ2JdD8PeTWaEBpyApNdB17udbXUoiYKn83xcOV00mcmGYVrEBaN-ojijE2s6EfZ9RHJaF8MOVE9RLM5"
"UO20A2jIdWehImxTNnEpAUS1Rt6RlJRI4c+FVyuY0ZI7HOGmpWT7xMxu9qlnKNQsjJONAybAWXKFglBXxQthyYK5XyiVvGJW60uMq5KEakwjs+6hkR4iugw82+yNC4pyS4578W7qSpdp44KYwkcjs+"
"bfVAQjUPqOCJHUBnHCczCwpmzNiSF1f8XjHT+EFGpKlX3jyntMXAAH78AHTz2PlKp1yUjUYYu9Hu3GxZCoNlPgoBBFUiZDBaxPPij9m2gskexsEagJ6irTWFDWzgPQUxJSrNk54QEsN2Hgxq7Ii8Mn"
"AaOrj0wTKowC5VRWM5VWmSu9NcOp6amLZC3HUEnUk5KKSi4oyFnZx1z-jVggjJTxycHmXiDKZqlROmw+hV4saWa2T4kHKD5FMdrDKxAGEyCQVxJdOPYSRJe3rJMyZSlGj6ERGhyRmYaF3VKOfPMmHP"
"YFQsHJZSPhQmGWXiD5vAQgfn+jxtydw9oz08yxG9mTkQWYWjL9N3Z7NQf3-E4g-MOCBdj9pzp-nD+JBbTzEODocFm4h+g6FOrfTW5dry6QHsgzolwPtdhKgDZEj5kvkyKnOd1ORQ5HWkbOX6epzNpr"
"qUCPT776PSxz+BFr8MRjtoaF6p+zzxtRTbKQQb41-D-8es4X63sbnRyMiZJheTvc-byKWs4gh0NH9HgC5Gu+cDQUjYGfumxPOJhl58TFRZ6OHcjsSFzQfPGuHUohDrmXUoFflhcU-eXrmj5SK2b82L"
"Wy+htuYRB52Vtk8k+6hyZsbda0wPu4nFplbjI1AmDkmzw3Lapczk2g+pKlbgcZGBAToSqlwiveuhx-FVRuMYC2ViCVTGNxTlqAUFwwThbxL16gHrkoG0SYdfBkbVgM0LonBQxDCce6YH5mQWiBq8Hs"
"pwiLbOrLJD6EitEWjaCaFEIOZGTGWTOXAVbJoYJiqgDgTS3axlKcymJ10C2hmyiiwyvLSVJARlNgJM5Dwwi3QT0pCjMlwxXb3AiIt0pZMjxkweVA0ZbSU3Pk14NSPq26GkTMH0NCjLHnXxhEFGmBw1"
"sIH8ek4VmSeMLFLHBAAmVdBDDeAkA7Z8GTTQS5rpGhp9PP1J1dRUICDnVR5ioiLGxziItXGMqq1bTBLNs92AgS6BMW0XXT76RoWyUnhsBi4aOVkhJdMqt2ginDolrGRLzUf8eBGbotgAuPOWMqL4+K"
"U82ObyDJasmtM9lHIidAnZHHS0IxNQArCRy6dNtUcpWWlAFQkVMuKspYQJLRblGCsafEDYjVzLIA+2oMICC4CCgiTzWZbYVWANDFTIaYoJKnWsJa4ClbZsJra4Aycz5RdgzbAemNm9c8VIwqt2sSCb"
"duyizxIwsF4f8SjgV5toeDgUioTzop3MhQ4Se1bNqaa4UjANGj2AcxEC0T61kd45ROVOjsb06AmBZsiJoiC1wiNXcwNDooeJ3keQcVDkF-OlxQ4CTEWvm5mv1+aZb8LegrczTnQNHMxPHCySyUc8x5"
"LS36RLf6gdjSOaq11-bzCuj8HVjShihLB7T6NnUj043a4kuVhdjwNhi7JRX9RZb2uAM3HJ2NrQLzqcHPMKV2Xid70eTeqaH6Yd9ixclYSep+tW9ylzEA9T7Qh1HsWcGlucTZI2qIXdyD7BbMy5Dsyu"
"IVfQc9pSaV4PemBlYu-4h-IYGu6nJ-27HCJrSZEcWBYlfsodmvB0OxcQr8lZf4NFAKnltVoSbzzMbv6De9n2fJ66Mij6rcWNW6DAAYHZkHBfAsslNDU10WEGCd4JC3wuZJromNFD4MYDY5KAKKIgfO"
"S8zHC9LEGpO8HQLJSbjmaoC44ArQaLQrCS9VUxxiz0sHBJC0JW4oRFGAKmCewOUpLxzFFV2EqozAnhiSQZQEEaK0MWFhLxpP3y4aXUCFaq2lq7T16qS67Or2ckjmuZSIknNLr6uxEYYqjwIiA4Z+3X"
"RFwmOWwSXsZQ3CRNXJIovKlaKE4sKSzUBt0QlE2k4U7EzBt46HHaKj-MnJ4TMSagKHGDynJnMmzmSRC6gBqMpH28NHQCIrbIREVJDSLKrjAE1VqVXGrKhdbkkbdtLKmxl6cJQADL9jncfgJSJLyf1C"
"dHoOQZlFsEwNXHSs+pYEewIM7Bg-AgdPgJFShJODFkRrMmwV-Oo8LKb6bU-Gj0DfNMyeRwKnjf-+bvZFhVaTkVYPI5naZVA8b6GxheDNolegpveQ8g-wcFrzuNz60KTbJG1T8BjG83300IPxQyZ0+W"
"prbWl8LB9ToRCCpXUOOmdavq8hCs3G7WZ0+X0sb1LMV653eDwMQtbhdbyux7Og3iXMtVF92DQ1EA6hEslQhxcGVfvX0vx7mL-4rlKTyjAK5nB4+7xEejExvEcLqZluxqlTI23xUOHhanADKp25POa6"
"MFTAV1AtFdcFNS9rgG5iJlJ7Oo28PGEG96UaocIpe1jJzeToKUGDMEwt7I4bA10CuAx0dV91IwXCezXccmoE2JDUd0LGLo+UsA4yppjEVrKS1mg+HCBZQpSMpCsy1SziX5qEWDZhIBI2d+1fDcUJTw"
"b8OvLB3xwf0eTe0i7qwAyPK1htsGDaTPZ5lrxKykkhI2GFD3ttmEWUIoIk-wssbGXOdB2lZgIk+zhNaSghFOwDj1ku35vW1Vq2WFhkm1RDcAZhhA68kchFdjx4oY-SP8PEDz58G4j2wxOBhRc0kqAc"
"cYREYbiZCDGq6Ns0g92TKN1G2aMQoAZ+W2tLKkYhkyUMJ0wRlkzmG9WMPXZTAkOHFpim1osEGgC40WlhIgtK2iCFAvF6qNK1DnmcBZbbKpq5LPvL0bqcUmJi4OkglxGxlkkswCKwiG3gG0ED0aSeqK"
"h1JmXaZNRBK7AIn9KjAKw795zZC71ZU+QqAT3d6W9VEupaCRWLZQSKOM7KQ0FsilcxMTAs04lLXc3dA0IhxM4l2+MJft5UsDbTzaNKBsmFnroRKi4AaSyqSDyaZjKIBTeMhrJ9GEEh5AaleYwQbjwa"
"hiWHzaavDAACW9GsELUNKZSeqm7Jq+v-XgkDsAg1bawCepZYtbOcYxMIPHqzlPNjZqGWJ7sLbkJeBOGRymyXG3OhFp52CSbWmwAWqaAoJCIVTFzcN5l0lZij0nVP7pdC20yihjkQt0byNvjo2FP11g"
"vL47PHY4UIKnrfB2QSIfllWayEAvh9-D3BNjHBDQTBj6kCSKi0jE-UlwxY2mop3L8GHwDfVzK-To3CNCDJaK8uME4CIKAgAGozjfEsp6UmJOC9455OoQVUyeFrqAggAueDjW0Ad24iCmQcOJ83sbQT"
"AHAgipJMrKKBQjopFV+ihjPCikzVI5U5CIugzcbnQ5yvdauYyhBULQtWWXHUIeVCh7F0MQrBR8yUwSsdGLFw6WSB0cz2IntwUfhnyelhYsTMRFyLX1TJNXvb3D4WZzbBsfuLYephd-EH-Zs4Rm8Zfc"
"5f-9WVH-Auja0hIr38nkoZNOF63CxH0f+OdH0TFFYU18OslfPMR0N6Xk-TfJ9SU32uJFwZ9e0k0PLpE8vryFWyZkT9nzwNjifxxlcOiNN07Q-wDvhcblYwUzchAF2Iu7F9qxSinIXf46HE2n5k6Qgw"
"dIV23xdaV0Zk9fCgo28-QTh51xZn9+Ol5zmQCJV835XO1P14BWfjiiQd-MxRPXp2DwSFBPE6Uqgx2C9v2YGViy8P13pU3n30yp3GV4JhHw7WbPU2DvxXNQr241Xgc6-xG+bKU5X4ewRk6UXZ5Gtq9b"
"eqvS+PCztuQDHUMkwAGMB+ilS-OMerHnZXlg8mhfmwjetpcczxRY8qMdhwSO-Q1mst-Ua+RsQMuTrrt5QmxoCaeDZsJ4CtFwv1a5qbPelC-t-Ty9DK-ozQLc8jVG+OP9jrfa8JEtDI0GBDPGMs6XIi"
"bHk2vri3eYxE+zuqYWO05mqaOPyiDNmkgGpKh19fscuoQHvNwv+nOicPUKQH8P8jxq34amPySiVPQ0Ux46e7Nd4jfFrb1S1RjevK5pVXAV3dnbGuRo5KBvxvuKu7G12LhXnn+pGblXoE+Jy-GNwRz6"
"7D5vXO6eMNKb6Xc3crxKuVwcvSiefpW3woSpMJjiav-JJQ-lSY3iBBC+2J4fCcL9WDtcweHL5AlLEfhzMLFOsUm039jsbRl-FTsOVAvE1kfXKf5jWdmoZWr8Mx7GdlYCX6fz62BG+2qfOj7GxcbL-h"
"an4ThRe9icwdOHqD3QUgcKzxP-+WB8GFmbU9UnILP2gt1MTnVovpqa3sRaJFXf9TJtBFzc1P16XUTiBgtn-A2CPxUuHnpr3KVu5JNo+iZLikr1sTankGSVM3-GTmvz9P4ImYx6snioY32GGMSlnInJ"
"GHWXEI6cPlTkMbewC+M4XSlzoGxaATLAhC1VUUIQB1dgSNENpZyAyayIhTyIhKQtmJkuMFyEdkbA9h3UrjmkbsaOWxjJV5HADIoYROnh7UG4gJ9g3kdNLSdKluXMbWMqqAaJcW7MBlzMMmIYceQYS+"
"GfIOx1cWqvOFNhBQWegjUMg5aOxlkWBNMMlOFhEs5amDDCWM0lLAeHXDgMLKggKmtWjnOxpb5sfoSjYM+y5MBctIMIadHCMhByjJTDR4dJB6h0a4NVGw87CqTJIsbNZV3MJEyWEhIJY4SHMmUxbBGB"
"dpjWPoAgfpZVndzW4UclN0xy5AQ62pBhLzvZeo+xO-P70V7O1TySsnv7EbH6WwVI5Etg+X2ONd858D6mltsx+EHd5UbG-ek7WVvPPfPeB8LWvhX9Q7F6yfM1rAc0Yyft6khibxQSvxp0fm4d0HWLkd"
"6grFKg6DB1vcHN-u8VG5C5WwV+z+yfqbX8UtUZ5xxz4F7+1S2NCRPjdzuFKwKw27uRrmkJlHa-m1OF3hEnBNNr1CAkF8roSL8AqU9DgH9HMdNpCBuDftwLhtpeNa-w-iBK-o7G7-48d5a4Gdqwf9-n"
"hP7rCeJzBYh72WN38d-Yr2Yn3RJ0Gu8qG97zNU-OZe6yx2ZjeQiDDZIvbz2JVn+V9qBayNBXKZieOvOKiO6tImAIDxj-jbAv0c1QBbLN9Lna4LwHZ6LILazv6QcmGTXF3GrsHTNGsGOmMeKc1JKfgx"
"oxdy+s47g1OdjC4XseF0Z5vJcwMqo2eKzLnpxkkGipEH8Rj6+H4tYuw9l8nua8BB9fFWAmsJ9ewO7u+6L0EhBUue4YfqreToKeHlCdRk6FWKF9b8GjLSp8gu+xjWU9MZY9qdFheGXaCeU1xLyORfQY"
"-MWUNgczMQxlZMQ6FFZ+F4Ovw7E98LtMxyMmzcBb3IcStnsjSgYgPFnl9aAFe11L8p4uos2YueWwm1i1NKbb1s6pi57jliCEyXYQnPoh9DgZeQf2auxG8CoJX-CFw5ThKr4pO0GyLaQuJPspboY2sR"
"DQdrjAMa5zbgtG6bEnpCumJKf46lRxz-e7N7hidJRenNQe1mw8pF0uAtGiWlfVGc9iG1IWnReTR1c4-aTelOv6x9uN4MwvOjv3O0jijvcfZ-H4cBjObe7yYTUABWy5p5INnBeKi33SctEjs9DzMzvI"
"pQCl1Xp+vwVqg-Ru6ZBZF+ubAvDw2nNZauUPIQ3fXPTvu5E7UJsLHH88qCRIt9B0pzV-NvMviSeo6EQNSWVBMPIN1R9DWQtm0sMjYMtxyoXn+xb42W+-uDM68kqiaJwMx1kU3VWoYhw1tklsx-X99E"
"0N5hbNhrZ5bHm42TajyZ9rJHXzC+9gVrHCMHxkGzhDuljjQqvaVrJ+pn8fYaIRPPLYGGOFJEgxRBiECWgNBEvsMFIAZ+dx8NFZXOKJ52ChGNbsxGTIQKy8PUUNUykqtxpmMLPU0xet62mTHFx3PfM2"
"fUVEZ4+-1jrKZJct2DisTuXQ4TWkgk4py8Moiz-kpYnEqXY-6HAP6rEnYSmRgslZUizBSxZIuQQEwGRLuj+VBxsoJNWNGDUapsSfVachV9Lg9vy+HYWoEJcETc8rztp40xoiIMGIjHwq+bjYrDggxT"
"w563akZSGpsrXhtM7aSpb5PCUWYCgCvMFF6aZq5Cxgl1PICMjNKR2HJyB4KsjPWMoZtAr4wgbglHBzyiHLnOZzRZ4PnaLHKc8DtJbZDB8qgjxKI6tArLYOylDgfXwMth9nIWLAGVvwCi2FQJS3IxMd"
"8gcdTcU8ycrFlgs4ctH21VrRtUJPC0X1ONRYqC6EXgmtpEFz7CMznk5IG+lTxw7JQr9AGw6a4rA4JbDwGzvAGo5tHKFbl-johBFOD8K0slrykSURbV3qzW1xhNXyoy0fUBI9Rt0GXkWp-v0wXVxscf"
"xbshNCQuVBvi6qyTBXCHSE2o3cgp6k7EFdzrZ1JUlzAv4ivajrZKltMZIFeTlcIqJqHOPtAkAajSrzopR8qyLElIBkzX2SMhGHUyweFXK8CYoiq9tz+Eqy0hVk7CTkAM9DWwpvRtR7MUhnxAaWCEpJ"
"EuGwLrQamWw8AQJVqBNHATpSzoZs+wfXTBmnuSasFEPBlJOT7FENEhXQCe-X41DYUnQhb7mZSKPl3wPZU8MhejZECkURsKqU60pbLnL2aWwWdxAmcys7JWBlGQDOgtAcBQhx-ITVcgP2OvMYOMVOJt"
"OzhGlotY61mPo15JP49zA2atsiKMzFHl1He1mMgQEMBJlJeugltFjwUEo0b81Wsnk8ypdGnmYdlNLAYum1mUBrJzPSUSGM48Yh8oEp4Fs-qio+xWvTie2f+MAKGx0kGRP4ia5GypCo+S9DXUqYXEkr"
"qF3gqMuL5hKxKQiIH9HKk7HME4SccGFN7EFcTPbs8yN1KiCnp6NA7HJlU6SybIEY+bjJ0lKRyjMXmXEo4lYgRFT3vcaZwxbw4PkETquwriauOAoAJunTDjUMMK0pIrtyEQZHW8QPaZ3GFcJDgJ4pEq"
"DjacG3AlI4XF466mmEnei3nLwz6gPqxU0+kAa+PIi7EejPfAlh1vIzxZHxp2Nu33Qvs0VNzw2cfU+CmUctjxMJmO5hZHEsoyQJXb0-xDNkUGwv8JaQSgbeaTLHiYPhZcyGNmaZ8fxSZNa0picDMknj"
"EqiGMVzxYNwRPPzxYCzX+70l+2A5GGxkLykJJTE1LUtWLWhqgrTmlsAIx1Jog4IJJRMuH6-EWE0eYVVFwlcmt2tKOsG2Utp8Bj08WiroYnIU0atnBwlBYOh30+RaTBTr2fBDc0MXRgKG8ZuahaFM16"
"WIcTo2oBcOTrtM4AWCOgyeKAbKJGnYhOSEB2CSMbYQoNK7JVlmUZM4GK6NwwGJ0p1hCZYbG4d8MgRcEn+5HiuphWSoti4gVu77xuU10eZmFLQsvmiMXJaGbAXFy1y8rLQWMm8bg5nAJGgLWKwKDgLI"
"G4CcoHhh7mFMEaolhYzHDJx4od5kNJwspL-JBSgGm79Q+L2Djl5wUCMIff-LDw4fOvuig+UpFk5iiMTYl1s1bU+ZETF8JpuYgghjORCHAvLUQSDnUl5LXFVGOxRU7fARkAFB0dDbxFEIrYSomSqyiH"
"lI6jTfJ8OJwmW6sdvMBSZ5Ufx206yKwTzenUmyFyB1SSK4E7TYaIFYRSY5O6PbKpZYJgrVEKBUqjHC7VXB89LSQ4NDsZDU5pdOGAeWmLS2xIAuK1E6KiFf6dUs6EnAFOT1s8Jw7rKnMBTkZiIklEbJ"
"L06Del1DrEpJfErC0ZKgTKtJEMNNnQtVBONfHlcdmsniwUPtSqo3yenlQ0zPYkbD48UEhgntClZSGYe+NIsRD8ToGxdSm0-xSexHzdAgFSHGyklTJlulwn2topFSZuFkGLSgWJ4WTmcrhICrptU4ah"
"H9g3n8lK54vAbBhUAFcFY5CobhBbJ5KoY2ewcfzgsaa-f+BzmiJelK5S28H4W+O2kVTOcdMaNHZYDFcUF6XcdAKaRXYLo4kHEeZw0ud4O9xsqrzFLMNh8yxmLCMJlp3CNtOnzNQijAzC9LSYwesLVB"
"52G8z41ep14QJyddLYTTUqF7c8Fd6PGL+KeILCwiywGXf7sU4WaNXC9fxR+EZSpMfnyrEl8JMyVRIBoza+SakT0zUlFKNtQsp8gzDFyrPFKMZPU-sGV9sh+mG4CGsknDwuMHQzTvzYdoVzcRgEYpmS"
"HZoHAR+E3s+gu4NljKqFjtIptRKeUdarPNSlEm3sbdRrffzZ+Wxs9aLEBZU3wcPNoz9JLktvlDOKTcCJoMbuvzvaoKKR8y6zniajDe5LvOHWCowXlgCKgH4A+GsnUKNhtYhflnxjo94iRUavUtAuTW"
"Ib-xvET1M7pnMwmzUkc0db4WVkgKzN9SypsyVii7+Pwmp3O5C9+KwnY0hQnfGkFShrksfOG2cMUn3krEA5UJawBGEuyHG5-OEJHiIPnUmot2WWc0Trp6qgTwjRQAhe-WjgouCx6FgfO1g85GAApS4W"
"-QDzRGNBxWTgztpn3UQ3e2XF4kEhcR5XYD3h2Sjqo0DyeY0rKbYkpRPOPW1hKtbdTgDF9UVrpEBdhMtjj0q0i3WHWzUcURhC+B9mNBQBAchSFQ8gJmHggEE-E8KWtDWfE8Za00lWC-PDmBOWHH0RdK"
"2bR4PQG4OcG1yk8zGvOP5zvZ7Xo9OYXnaCeAQRAWVgI5+iMaQeYtaHJcqoJFsvaoMI6tH5I3jzNz16zM-I3KSfCyBBPNtRVu0sXmuIIGji5MtdI7N4jSk3E1g3sW-RDICelxIVOxY1Ry0DbUEEjQHL"
"p47bJ51s1XBJFQMh1TAfAiCKUM6F+qGukCt1XEGLCWxc1RSMDCYVNMgi8aVsFsguuLyWCut7QLRBaDn00JPGmmSEoZWTrmQaor4VUqYlZyGyNmwo0MCUIHKpkWMUoBudgpRhESkaZAmRI4OkwX5vDo"
"LTNc7H7ahrkxY+fRySluUSv152csuDjxiDch6igMws9Fo87jJec18XB4CjRjEjQhKSmiiEzecXRhgbf8yG4tAcsHLlHBYyAboZMDDRqBkx+vckJFnVS1RGj0MLQaOQ0T84yDJkS2sOEx1eqeT9zc6u"
"jqpB5KQNehVFWrcHKM7zEOD4MZjihAA7z9InuDlWiktAcEAkoiSRBb415oq4WCVzAuvLTmzWSjs+i-E3WpEFbUDkFtsKfUEQKnaOQg4ZKxqwAyMJw01SJamvwzGZ12VOZp2rQHIyWBhouVkUrbMRDQ"
"KPq4YmYlhRa4iKODqgLEjWRhf7fRi9BTcOP5iNgKAKiKSGstwkghDpHNZAMVcwJybqYrAUKyBPNneK6inNxgF6kbGI5sqPomwSDmoSUUIbmHdb1Y6RLYNzBEIoa1TwKhuyNu-oTAXIr5IEqzpPB0cd"
"fipZySDS4x4fzQgmDqRVAky9PmZ2MZSiinNSKMi2Ppa6xylBJFQg2QhjDZ-jxoOCGw9FDQYxoA3MmAaIFBD5YA8mA5csVoYZNl21MvPpPi0Rk0MqRPGSuuqJZNgEDO7BpUI1n064lcAoK6aKAsvJIq"
"1xv0mEKAow1SMldRRpZ8fKDLKUDgLUfUlpJkKnpadb10SGQjnL73+JZxCjuRuyL00MKFAJbRAVJe0fr0QSS2cOoDY81fSiqvfH4DM1hKyvTyuKZkYh1GSE4iSSEEZqpp8UHTtrYYkcufSrda6YTyU5"
"kTapaRCF-kb07oYZ9EAJdyzi8prYTBYE9GGARR7pGAGUzo4w81cnydSOeXkxY4Um+lGO2oGbmMgwmgTTRTxgufyqRnPGp0LEEbaeVYEBPrwLI15L52sCigKHNH3DjZrjBFSg-FxqGkC3oC0U3DaewS"
"CwB1ZqpSs2HKoGsAMroKYOBqq0B61Vj09AYF2FFUSEqWu5adlSDiqXTqmdg71htJplOXknIrrxwuHDT-08eEBYbuV3JceSqIZpMWHSRRB5dJzjga8A05PE7srKVQeNwA11saQNXW4Wvj5FbnGhgoof"
"MKzBDsxZUwY7Jizlu6qIAYDORhWUbr7kIsOwz4v-Ox-X0KuWpJfkzcPZoudqMJTsEwpwuibQ0NRYF-ZNMeGn8+ImnVvUjwk9eMum0ELBHobJI6LcQ6SAJ6dwGQI4eAODTkgAracA+iCxHzErLXwZJC"
"MAkQK8KCxAVKG+bspKOeVd9qBOIJTEAPtiOFVq7ZUbkSQ6aocwq4og6LVW514TgT2Ecpm1wulN2sx+JUjXQu6rHgfB3uHWGDTew0jlMAqLGJspCg+nwpGGiuzAbI1mlVIeuLTlDnBM44Cjltcz26PN"
"zeFSvJKCJ2hh5XwUzjIEkHsB0ONrsI6qGWCinUJDaDDPICzm7rR3ywyJRp4AXgoKgvy5wmDrA34M7EeNw7JFo8+aARb7ByF9LjAC0IiDMIhWYy5R0Cj6vF28tFWysbJkMFLMhkVVGsdMOXEq+MyEFd"
"wqWqnZBBDiptWXLE7fdtiw4oU9gL0EDtrtNRE5bHXuUwlrCzXu0cLEaPYxjpt23yMQ-BV4fchOJAvbWAeBaaJByjCLXxJFFpq7F8lHQg+b3Tgv9yQo6pumxjTEQxJTZ0EjBzhC9OZk6zgM7RuMaDtv"
"c8mPURnR3gSUwljhRjxWpLVzavC46GZZLGr80Hp1WS1A2exJULh9cFOZmp5N1JrK4LTSl0upitGSaTlYaM513ZczTDCknMlyV9JjUJsjKPZlvK-mz1r+jSRBcYcqEie84NdQR2dBUwEJF11m+ba32S"
"hv+lEU61HKZ6ClYFRbAmg2NJIyEhIGWUxuMcZAXM7vWMACoVkTKqUsKlCJ7OowR3zVAEZYkzFPRctDUKSsX0tZ3sYLrT2JdWjvkKeiqsohC7Oo+Pnnbfh1CycjyWAjVmLbjC1JjKNJSJCdDXYKN4fH"
"Tt7EgaakbDIuGl9idi5aHGGuntUJJ7VpkgQ-8Lp4vgMZpyl5n4Ey4IhaJLH5hRpaJOUiIK9r7gqtH12GVn1WLIa3jCcVXt-SyTttxFoSZZRpQYoY1cVTQMmpTpTek28Vg6ci0XRYwVBws1AsCs35cO"
"nyq9ETupeGLpYbDgqRa+HAMwjMY5gDJ4syojPHoTvB4agQYZvFmcktZ-Cz0PGKky0k8wzQwFP2cYjkgdrPEH8dFAS5yMOu1SL2VkBcAQ6oETdT29MY6JEIs6OBn31uVgIvDEYxlLU4LldUnDMzY3DZ"
"iQRgswsSN6uQi4lNiwaoDJlr5oH2M8bO0o2GkKR4PGTJEatOE1aMdH50tRmzLxlpPi8SB02uz4XUDaBVZfgsNMhiF0knkYp8ujOD6WyGTYCkwjdHYt4Xc6oKAu8HYyEXCzhhBFZRZlMVCRMdiDxo1n"
"XcxKyyqWi4VBLQEyEHQNmQxY0ev-CuwisXHUTBS0E0c1ZzWMkVwyuaa466VGoI60BFuXLgQaqIdOJ3Si4p4z2LLWNFkLRSIfYh0Lcy9aRP0DGnCqjcppoBSYomap4b9ooiqRYqhK0Sh47iRT6XDtr+"
"rAl2cuHyAHaFIxRWKw1Sig2469MrKiGL32eBxf65a9OUM1oTtQmUra6YTG3lXj5c6ihnFIAM2q+NfUxgNMIp0aQ3pwCwkpT6mxH5C43oDLQcQ0fRo3ZJoTFQhOcIOq4ZPsaodYgcZeE1J8JAcbln9B"
"k1r+IowFsaOKiw24xSFSkqkAiUwoGa7PTAIDEmx0xFKi7edy7qJHDAX38g+gQEwNRQ55rJwzXWVQu+IHogaDuh5KPyK2WXcG1l3Z40sL1Me5ZVjKKG4q8JGXTtw6uIJjCAMqXGsF1rOF9U0ummHLD1"
"JARmPWOmmEBRKmffrrTKsqi5KsuNAghSehS6xTmIKUiMAbUVoSZegasEHjHU6y1yabFyd0UK0WrLOA6FwlxUGjmGcTiS0dcYq+GAU8q3LUFEiJT0ifDgkzu0iNx8XnQU5UcmZ6QK4dWAg4mtFI0dJL"
"YeGdUWzv4YlnV2Aqko8glltDijby-Bk6jIhgwhkHQCcMuHvz11BG3OVh0Vy2WAb9cKQ0BI+1pXoSLm4gh9yOe0YiaVQitAZlz21wmAhwAgA2fI8IaXJpkFPIKUnVtRSLJJq2XGy9gxmDoMrWYrGQPU"
"w2KbVSOnwuPgVTzAmhQWIXB0aQo5dxj-1DBhEQBGiVCRFxu3lBCnYb0PVlqiMjxukG6518vdS0UZmxytMp7VWnkGweUPIFaPeTQqrebdBjq9g+HKAIqO0IQBcxTiKiopG1KnTm8loZlGVIQc1CgYAE"
"a+d5cNYa7gQnOcO+noww6rs1fE0lokGhsFCXqWMRZmGw0UZnRyA1y8gpoj4cRJDXtlDRWaiBcNgIKTX0kkopZ1uD2o1woiVKEw6yFqizcXEO7wBK-xZ4bjaGUgjUK0jYGKz7SSJAwZeMREcpVK0GlC"
"1UtkQsG7ICZhvg68-VB2DVqrrQuOmhos9gnBwedw9spWGC5hofsM0Ix8iTwhIdBekiXBhJOlkRc0o0IbRHVaj1qqXhJTBmssp9EwjJxseI2sfYhiFNPoCdRg4hNskg2hwhXq4i7EQ0EHhJc5hru4Zj"
"68CweRhCDQyOLoWko+Qy0NGkg6kvS5ZRmvn9GigKjs6PfDbK0gDEQm5CGQHlAJjQNIbEsUBTmT1JDAX80KdSuiC46-DBWAIOipkiF8OlpA6RwE4+Pi5O1SacA+QJxZwpZS1bD0S1UTx0QA+3gvH+bu"
"aow8JJqXHmOvwlVUiRIhsQsaiQLvsazUNuhgQgOigKhhWx41xGMxd2F+ix0Mbl5jUQQw0n5kifkISjbogUxWTFmmBwR5kw90DkpyGs0wopESmJ5Ksctx2nZTuGYWaLgifiMRHPIZ5icqWXh2si1Cn6"
"C5xGi6ZmXt0yCFhNSZOTwuAcTlFs327LEgcseeQSaCUz6OWokUVITzk1iAOBgiSF17XOlW2E26fPNyE9AtMpfd1LVA0rFltAOijuPil+HYRW2QIZTlnXP4w5iikuuiy0UnqHhXOFJh46JI6qQUo6ti"
"Q97QGiC4mGOtZK1Qu4OkMijUz+NmKX4uvxDyGyojRk1HN1kxKlDUEqsp8sETQmPgT1Rk0c7YgR0g3hzqLHEGjAIJflLJpE5hxtLhOQb6eHl5AzhXJ2XePQE6FgK6aywL3WIiKZqgrGpl8hz8BEOoVl"
"c6BytRU7C4c+g3KJJIIcr4OMj6JoQxoNoIESvrtZgFo3NkMpPcXhrBykPZieW8Kiyts1m94YeLLUzqS4UfDhL+WzZ1yw1dSIlD0p8-dqt0+tTdJHZw1cMnRgwG2i6bsDHNPAt231DrElLzHAXUrGy3"
"6HDJ7q5UvzmnvwcVdbSE0WAGUC1EeV6hvcgoL07SAeZnb2r541uEgePjqHLldT+JbUm5WjIrmZVHB3Lj0+UwRoPF0TycW2SRMUly2XkPhw4qjfk3r6VxMjPQLQYUVEuAro3gJjcRUsTc7EQvrldGRB"
"xZhY6ly5x6+nkXiGB6KAlHAI7ITGHAaolRlrfSE1YWRK1wfvIGEoKyDB9DAaErC3MXgnFooTZyEEC42ifi8VSxz6mFgICMisLioME7cVQzYSy13cxTD4YSDMzieTnYcSJCyYPYfC40lhDXJuKaTmFo"
"VWGYDQvNAnCcZRRyKnKNhmzET1puWPP3IHh9IKqE6PQzAsG1fTWYsoTLUw4KCNBgaiByMNuYoQRldabnrqxMQ2fNi6VioIfp4QPx6KqPYoYeOvYTbxkZTuCkdD0jfWE4R1b8gOFeLMGrHQGK4xC6Mf"
"cCGIjQFGqlG9XH211nDRaBpa9TOLM3OAA1QulsCUOzuioIz2WWbKhc5IHgoK2uy1gaJyVuuTzJehuMw35gtERF8ZGW8FvT7rDw9FAFjcVmDQwrN4LFiNVh8lklsu-msFOb09j2rM5iMQHAFzGTsq+T"
"qj42sN37MZNxqyRZPvY40TySrNnb7WgQLx7otIhkucPkVg9lZQAWZwTSPkri0L0cHOpNHspuei53MmSQU8UjIQtPIKaIbgbwXAS0SXc8+FAzhXRnIiAwDVElS7TYsCp-7XjbCbfwgs0vX0MrYbe2tI"
"TAHANlYAMgsLSF6CECPLgj+pmicgoytrE4IYw9DCZ2guJYQVmMdZPQr3A0JWIko+ceHy0EDTwsVdpKxZ47KJTBGsVHho8RX1Vo3uFl+AULidy5wE3zTaKYSikvPzVSahiR3-6DIBD7rfDFc+tlJ9ga"
"BzkhP0JmUZNLXIFc3iXwIoAoBBLDxj+PbCQ+CMSrudw7bDvIzKe3qTWMrONHZqxZRzQiOMjgG0mIKbgZiKgvEvcNAaMrIYpXgSlaQ3d0BtDtGnFq2UA8INrBbkpgG3HaRcmqmt284U86ykq7IT4ecC"
"kANeSry7FF+JfHN+BkIwvFkhr9NTx0Q3CuABp9C7ALAAcXEMUF6ipa94QtisPjQEYYZhEsMm801Vjn1JjMs6lYWlsVNgd6kjG7CgpLB3KRD9w4x3hI4blI6ZaN2JKkz9VUJhZ7Rg0564Xq76B7onIU"
"z541kSDUY7hXsoiVJ4S+Jpweqx0PY03CwLBnj3B7DQBCUY4eFgZzBIFZQPpSVOC1wmCoEUSZEXdhD56QKfR4W7VXWtT64rETVYOB4qOrthMQQYNHKiT9PmsFjYBlVIejDLD2TrjddEp2VVp7WEkkEg"
"IaV3KKIIxYUQ5lAyoXJpCNgRnwdVAWUbSk8qieswQD8SRLZWTeYpG9A28XLVYu6PxkoWjJCeyAw4Rx5tos25OpavYQBT7mPJyghqbI46juJioZOc1LMliAnrStycOZE8yCNkEdiZaAfRR6C7yufQzs"
"YqFoSE1TwmgGIw+BMEoDHW7S2K9VQHoQ3NPbuZgSD-I167WWEnMYKKNhkcdMzcRRt8oSOgAtFhNOgOvVZaQDHaAaoARcaC1U4XrLKBAQgc-CwlxsPU42gyVl38ttpCeUV0zIZjPVsAWVBT0lGQWrDs"
"oLf0FtWHNO+ahOlmg0lpzw+UbgyoqYkqJtNIoiXUapMqYRePCYUAmKL0wZvUWBkRsZc-JxiwT9i3DanK0n-vCRt8-jXW1pLoylHuyCEPRRhV5hQK6Oy5FqxcFF5K3x5BZMMEnWW3jKpcKhJTXBmgQz"
"t5UPhgl3dBRtxhobItQ8NBKIT5pcwBzm9uCSgNcUMxulKuS6XEoFBARbUFn5Samp4tSAZ9FMli4GngHFticNvOyAAWd56W3nNGCuJIPhLB1ASsxQkRyVkwbg58Mxl1KDNKIqkdPzWGELlVA6q-cxtb"
"hsp0IbkAUpNQE9OV20jaZhIAYDXVR4-Dmie3SMskCv5bEH5O+Z5x+hnM2kNt7x5EhKBY4TFYyAFpy+FWj+JLxCIKajpUHRUIXjw5U+JLD-mRoTB+YyVJxjOhe0bTfnKxCvXW1hbGqooSluFd1iLgal"
"bk3y-LX+bPvwq5lZN1f1mGmkNXusxQIII7hUtfKXFDzFozNPik-DkoQbTSnwwocERM7SFKwQnLz0siPz2ZOP4qGwYzAAvjm1hVQ0JP5uRNqG8rEpgb5HETHMHwEnEStm60byeCn5I9oMJv0EiLAuMg"
"hTXCGMoW1eA2TIJgoZqPCOiLyKFmPheVcQGw8WizCPMUGKPVxzeNqKHqjQXFSCaHFwgfV1F5TQ524VmjdYAwykOIoa3M5OEnMCZppaEkjqjrIi1Sr8jZZ04cfQ9OLey2Gj4SFFPqWlKCvz8Ar+flYi"
"MA34SBkyfL0E4nUXEMSuBMtBiaTUwLKqzp-G4WQJBqgJozkcaZEAfT8tQJFIug21VIh2exrSc4Ej1GjEpYEhVtDZMwsD8hfS9ki5MhKEKJ1Znba5G0GPwk6CbVI1Mf81zMkQyxtT52iyI32vpQB6uV"
"RJ3pHMlM58Z5tFeWMtHOEwWSLOsGK2brPx2kH5a0IEpc6li0aKkvnS-z8WDMDnxrYfG8uP0EZryMVMRjwasdB5bBdA2LHTGyrHWLQWEnv0lxyxc08w9VyeOLSx03X7B+IUIs9kmE9KQRw+NCYp8WJ6"
"2AuYCKlpWjwbjHJRYUJX3EW3yhj8y+juNq1gftFccPr5LkQmqEs8iKfTz3KKgRbZnIo58G-LrZKKbCGt2iyh9oh+ozOORSrGTjqigHC5POn3k1r8KMBBLQ0A8WeWB6jGIOgxB5sJz0J5E1DQmxzGEM"
"KS9OmTY9VJ1VJf-GbtdPXwYlepsSQXTWDgn0s9LcIgaRsmj6HOzngUlFj5EDmKwxwMBI7-Mq9xUPnhVru4FfdhE8xbICcTtdmUHo30h52Dp6Q128bKBJ4mGPMMImabRcMXocM2LpojDO8a6oNoIHR8"
"nDc-gl1QvRejGSC89fWVs+hoRAuUuj7xtI4MAL3LCJN17skiuoJ+JW7nKJ4t8M+bIGs2IoIFQf1lbZ4CtmKiejBwWeFFbaDSRWBWrl3l0inxtgYJDIWNU0VOxAjeQMJYD2K+01Bog7galeB3x-DunT"
"1gVadeANmAM4s7DdRNAMRC0hpc4ypyqkV725bETz+LcaTH91HnCjwgJyOc58b+bUX8xZYbEpu6JlEDlNZrYCfhISxiXT6aKr6i9eoAeSHYidgH8WvER88bhLJw9qYOFHOYo3xXxfE22+0Wxj6iyEmy"
"tjuqYAa6Qw+wreKTSm3bSyroycZdMZUXehNbggjKLZkYwEARkn0cwgahpawbB9UQcY5z8NkWxclahVtDHcavYLIuSxs6oFftW0ZVtmSDMUO0HZOObtophQAwaMSTfGgVpoeoYMfwIJvBhhwdpB8apB"
"n2UIZ7GyUBios9lsUmUCy+hiUfLKdrbA690tH25Wk6+kvpbtto3xVOVMpygI1q8ZdFl66ZTABuTlYaevfgEdVhsoch92Wl3JsBT0k0Qq4SyAA6vGVFCtEWc9Mb2Xi6iKvNOw045atdnKZ0pAcqCg12"
"OB2VMvoQ1HowYSSGTXt40ltuG7kHgj4yFjQjispILmEwKLA3EEWSz+GA7lPObRViaNFEbWYSVwdREByg7AUzxtACK7JXWLIVTIlBvTRfjY4mDU2MyGEHAsPMxMVp5FhX-hYJvh4VBayCXZO8TiGdJY"
"DH7RsFfDbZ3NDMepcJu5ap72MfgZKnypmyeM1dyODqMZKbs7aSVQfqU+7ARuIkGM0aulTZpuzZ0RcYKa6LooCSJE5pyDfBN3BYxeaZ5kZNlUM7K44t75DPPEaKWxdNtWpZ6pksEIxs1FHWAEnQJXry"
"zNTTTJs4JFWS9ZJt3LXFDq6ItoPDs6c1aQDicgIHiygbDehkorNev24uO329AYhUuFnhbRhhpjrBk0UMyldNbljsmu-hqa0eWr5fCb-JMoAmNP3zFcIhFCaorDF0DRsPSPjw53oQVbhICKu1ldWlY4"
"FBVsqIjSsCK-Fjm3BiEEtTQr2L09VJusIRVHYbKHl8oIZyHZrmgHgRUrBlII9Q5-OwKQUwS5iNnXVkRE0Oyy0o4VYelm1rxxHxk41qlQA7MODVAWTeArB5xusggjs2d2NpXCIPLRIABRCV+Skl-uBM"
"UPiGnX3uOyMJg83s4SYkrmwyFm9FMYZjmT03EYqVch2Vtipo1Sjz6vLSgmSQQWXbyp6kFG6yENrT+RpiEYonvM2JmGqN+x2kcemM8HNNt1aZQHXBymKwz6-Q8Aqyra+xkC7iOALd-dQGkk9CgFwqNV"
"hgbCGESigUTXcUcDnKFics4Bk2NkRcvQR1SMwalcLejQ-4EtBcDtZDPCQJ427SPxGCcxIo0KeGHys3LYmlXPLcVO366GjG+9hQ2ApmSUMNayUdIH0e8sph+GU53BweKtL-FNizqmO-p1l9PLGmk904"
"ZMlYG0IyKKCuZ7DX7d-R+pHkmlS8WSvjBcw+xC7NaGynVY6jAmIQpk6Z5ikgckyaiqDUxFUjGyDKavpmK4GJISGMMlQ78Ddzt-HWVEshIBO-LSJt5WWXKfV5kkAy23VQzqaWcQ0eEec1U1CxTuN3Uk"
"6nX+qT60fGZgkLWO2HmaA3fIUFhnUUCWoopUaPW1RICDnRJNSIl+Hk9KPGBUNA0N4isAQ2jOnwF+LPfMgEuTa2EdtGsgpaxWNirgmFiESATh8IUKTVnc3yTsTwJWwRu11nVlCx5hUK0jcJPXEgJ01Z"
"RAUwPMxYvUQUzjqqLllgaRd4ZXPFMl57RMlw0dSTXLykJvbCyk0by5MqclKx6gsm9gJcRGSXRuHaVJM3yoEURqrvYUEAmHO1mBR2mp2GAbB4aEjOcdxFfiwCu6DJYNJSWux4Upss1POJx3Di4UyO0g"
"Ud7nEwYrznm2-Jb+COlF1U02m6vEkdTnOCvhD0jLXfBkpKqFh8ECzmbuBvQR4lpHxaIZTRoAlIXEZBB9UbkigjBuzutklRciA17vHXVGOVl4CvFAn-1scN6+JwTJ+JGt6mfn3ExB6sVRQSgYNBM5zW"
"5Nka8jTp4GcJFLscSJ5yWbSoBdTKWlYrZzWoUUZbNzvT4GcAxsBzZFYgB4e3+DOUAQf0WGe1jQ8AVSldYXMFmr9637HfdmjGU8YZO-jtnBdKOv2+twDEsf62VBHoR2G8JpH0mNobXVIuN0yowTGy15"
"gqPnwsHpaLIQ1pdOhmf9KdEduSxGYF0sKMwMa2UUij3fgTuCzG5RQmiXI5TFjjGqU+yjRMMC0kc1Jy7wXs8Iq5gKDIBsR5myjVjZshtpfMih+uVNZSQnKiJgmCQK49WUoO3oFNBWl6w8SWUisjxeax"
"uNYI-pW1F8CBbEM936y7ys1f6JhJQRsLnIJ7jjw8ngx9gT93Ow+HGATuQn2ZXNNWpAcdMxlhcdu2aY4Y2VO+Xw4SKC7ck+Run1Bqzl9hbKB03Rb6JWGmwmbjrqUw7zUR8aXwckDg2XDzlZa+YZun1o"
"qIX7LaoN2JmYTHZj8KQ+AYCqXRkvv0d5e6JcqgylVAgPhZIvu2MzzBrKJ1s9gx+Bj5cZlII01t0hoFk3h7FfU8y3wkt79JmraYNMoEpq54D3QiiibHUI12Zk767qU9RkBQYFlaj1ddMSErXzqp9BN2"
"EYiNZLLTUUvJTWwHCk+xop+K5mg7mRPhtQlnmCqpxmR-R2hHzNWl4Uuqx9hZ1hH9vSRop8rqt6Ez0AWbKDjK3JnTn4mTCV4cKupV+bU1nAM2AluLVCnlJTSE8uIAszkwEbZBnqvpdzGNa7MlVdvxjv"
"G8ZxgIMhArlA6WiuJzFhAw7GRmnJzTZGmMG-BQbRIsvQe7uNC4P42HBRDvCusMUhDstOEC5rFhLgEEZ4ZZYcWXxoyDke0w1I7dKNbZqyRl9lNwVQm249DkxxuK8XgzUcV4uZKqEEJXR4eoJVnYMMIH"
"WUFoKQvbAfnVg2klQK0rqPDxVDfN5HXz9PVnDU5Tc7SI7aao4+sssTb42NHZe0VPIHfqc6OLAwEX1dF6uPvqb5sszzpsuecR54jp4hyowgF1GApCYa5gLRrsaParPj6Y3oR0xSLYPNn4jBs+m5rKuF"
"VdCPMxJQqCJm9ahp8UWh84OVsMQ5w6epH4qc0285YKc09IxaqVwTNwmumbWSl3cs4oFc9hp-4QzHIF6zB7+0y6VwEuQmqkrkVQNwj+jkkJ91eyUghbl5rQzGLqtHNgiWiFBQiDHQ5Pt15J0SzU1K34"
"bl7gFLCuC-H5+KykF59yoTXgqgdMh9Ae54ZDBSGOCLpka6gdu5XWgwwuwOCytw5iK1TLNFsnbDigrQx1cyPG8RvBjom7vSeD2w6RwtG4+XAmiTpmTUO07lh+lQBdiZRRiSmLB5faLVgqq7XakABhHx"
"ECCpML1klQfBp3u9DkhkfX0ZkhcMAs2ycHBDVcdeYyfKDx+-RZPgrzGj0GaEjcqHilyDJIITls5IqEIRUVKijXZ77RO1bWRiohO8wdhjh30RiUsJC6ocTRcbLYGVsRN5OBFz3NkofRzg+tnqNgulUO"
"PkCHCPX2pOqqHimiR1ZibmDQkgoU3RMIuX+xUnmNYYB-Ez8rAUnIt0jsA41F5KL8pPcAwwwd-lFVkFC3g-GrtNCG9CO0UZ1twywxiZFg0b4+aHzoeemspFKxvLCIxTfuYDZjkgIjrZtuKnjMtk6WCY"
"rYKb+PZJ+Fz4yMCSsjAzMtf6g8iC1JGevJsQ4dx1e7giPiwJ-PiAyZfV5eX4YEyqfFaGcjIYT1OexC0YLH8bYgZTEW89WPWw49z+6JLcU2ZbzdNh1CRtMyjwkBxuo4abrl53j5oCe1cZpvg-WFYyKj"
"iBHarM6nrS9Sv5zeScM1OyZpnhPUi46njo6pGDrC402pD09yXhOGHAwbEFUgupRTDIG+kI-F4IGeeWiKW8LWlaDCdWUlgbwDlmqBbrKrmDMNRzuMeQ3DpdEr0tdqNZgbnYCDnAyRnktPm0ELDw8EKI"
"JnyDTZwUluFQWDIApeEp5ZGiQy4v7VTmiZklX1Cfey5j7Ugu1oFoMghraNw4TRyVVd5ejkJ5wIvsW5msHiLSu0J0ZszQQBKzeRYm0bVrV1uylkubrtlaJxREziUoSgLbMtAVsBbIJ2MOJo6MkOsyVQ"
"ednRk9oxDrldhmFdHFX4CipEUTag3PrF0YI0iql0tM-LQkbRoyiQLjlcasOQYLBxzzW21gpOzBq2yCeczMe1IXTiJFEzevk35jYUQyqniFbSOnYXBLwXnc62tec8ihoubEaq6ip5901hvqC4qzV1US"
"kLR7h3n2VBrhjmAeWlbeI8Ehg4q+Wg7SWcgnQLSTAs9dZAVOqMaPIcPJGECcaOn7jOPyjMGUr6usUfWtGWvlWjO2hYbp93D7OmlD9WcosJkgsxHsbLoTuOFcmRT26wLDGrc7IBqRow7jFNtUVkhdai"
"wIiB8bsYAtPQUbfahhYCrpqEFNgJq69RROLwhVRDW9vFG5zGKzIKPoYWBNXDlVHJe8WUEskmDOtEZ8Hle-k081IUOQRFiJ6bKC2pazwz48jXRUdwVaBq4WBjs1CwsEQLQ83rY6UsreokG9a4jC4rNR"
"VB+PkxGYKetRKK4pGQEBFv95mMUgWBxHFSiyja7Rhr1gzLEUssVI8rOD8pXt6hNkZeqgAqyqY5BZOG6DhJzAhIHPgt6UkCqsJP7+WIPkViVNNZdKp9XCZ-RsbzOXwYPQh9TuZimLgwe22ENCB9uIwX"
"NlWhjYq5vQwUFlG47PxxqSaSZrJ2GNZIlmxWQYHGT-CsH7bLUuk-nyyfNRVzkeXjJCWuPKawNLIXg4yCjNRiwFptxLXvXnTzlp1KXVFPuORlo2kw29wMR4FFLyrcNoAAQzXBMkfZGLR1DdaIlCQyyt"
"AWE9nO3ZTi4XZBM4+PY6vJ9XG9yUns1NJSDTewKHPD8t+FrQ2ErunlC09jmmgDrG9p5frgszEQuoqLbWmM0kwdZktcAh2EnWcPNNIqF+T7fFWtEEw+iwxzz0lkCQfJJooLDdmToLVInyHf+PRFqvfI"
"r08A3lSysD33LSL6lXMB7xnBGXZ-brKY7r4vNbQxFWFs+UeTNFHXh1a+tVKzSuZH87RSjXR22zroHJYUJYcJ9PUmYfIsF9MPyKbj40hjg6GRJi+KG7rjvAdmly60PsKC4tO3QXRcWE53AkxOFu3Qu-"
"+K1ZIvKcgDxMpkZLew7Wo0QpOZNcBjuD0U5KjkOrzE0tHspisTbVT8XpxSTUIpYkYj-g2PL0Cttng1IrwX6Nydm46NH-IwOvprb1tkZLYIG2JqN5IeX6ZA4fGNBVPrGJ4iV48FGc13KiLk6D9LoOtt"
"suQ1Y6+Pl7SAphUXPdUeIiZBkspfjf0cx+zXtRmL92VGnuDMCmuTntzdl0H42Qd51OTAawnwlH8Xun4BWuMGzUdjjUM53sBybyyA83wSPNhGK-aXM3xdTcM1EwHxL98ydibzSKxhkv4vQ0WQERKIm-"
"hUY7h57OMrJZzXGZYXIH9sulKSAIeHpN8RdQEPgsCmmuV5TWFfLAR+WgGBGfPZ9x+hC50foLKdc5KihCMOl4UKQp8E8SEUMxYzF7iPnWK8Bwjovbl3ni5HGlx1Cr0kojcmN-MCFKHReL5cnrLrzOhg"
"xEkRujVIQYTXnJmPRlqoNKYdvfHeFThNZStAsrYcTgiFJwPgznBbuYkEL6ABuMxqjsu4gnhwRydWUxuGHDrHDpepJSZQDAzdFg5xwJ+3tw2VSsLTyZgev4+kqXQiQ87s8xnlHBvJhDGcDISMTi3cbo"
"QiAN52Dy6ui4dl9+kyYDKYQYQpMZ2JMIC8e7t6pRj4CTv7TNXHR2Rr2eOhprlOmmWejmTjcRQIebjK5jAyZ+eA+JHR8MgufhgxyWzAyt7mEi4KEU1Jh8oOk7ZM29HM1CxaJ0NhhgztWkRQWRgtu9HH"
"JY4jbH0WhT1YcDIFK5FKoCd6tJkiCDzdqLFi-Bz9EsGUCg3CZ-IaLqud5BW1yFY5N4-jNTf41LqgGDPba+7+enYqBwc5BWo4dIyUOhUcBYYA6RRCAiG3sWHo9A9bU-A4X2plVbIoteTy-K5e8+rXQP"
"VzK2q3U6Ahc3e50dFOgufuobUStYL4mo6llsyXsbMry6aGpsjWx-tczzLRQwRDusDVYe0wGYUCKIPwN0T1EfSyyjTTQ1f1OWmrpVOi+W3DBxOx5XV2t9JcrSXnV27+dACj2s39tfSvlC84jxWwv9TP"
"e9XZnhXa-DFGohi3Ttdm66e6HycoQfE8XOTnGXuQ1s2WecE8qt-SWeRzNmUqoMRtLhizP8mEDyGLmPg7+Cir716lpSbxZjhKZNsM9zRjOFZC0bFr11cPcyvuMoPS3UZhObjlOQ2uLiEEbhxbUQZcEq"
"aqHrhl4Hrz7HV461rLABCw4nanmBMwjO1CDD1L752EJYmLTKDsfWYO9mr3FL1VKRhpbHHKbJqwN7wh8X6l294loEgJNTJghEQy3C1nCgKxJckctdKYc5f8bBuU0djWAN3QCRk38qNYaqGD85rA81Wl"
"SiNqfrt-ittKt0c2ChgQq5VaQT88euhirVcvNnOPVhSsOs4IKfPVwxCKN0n1JANGxW6KpF1NrsFc75HYmjZosSdKyeD4NyAQb5VvmTV7rSBlhFc7Den4mCisd6c8dGA0+YrGCfmsFrCdhQx3AYakf2"
"+oGy9OrND9aJwOi5nIAs5S70syW3dsbenZhblpSOnaLXEMawnbMRcw0iWIwOj+Tqro8I087gk+fDmPcmQ+1iS7G0gStL+LN0riQNcK5eWjQpKHQ9VPtlTruZ1D6uensRG1tfALwjHzMhZnsJcCIbJa"
"KQeCw3BjobKRW1Jlpe6ujFrwgEdTYr1-KaAxbF49ZGiqbBcPhsYJxzGP0IaiC8iktpL105ZBSt4L1tx82voqFmmywUvGRks6WTeCm2wvNla5IgBmcBqO7mKcQzr+aDcKoOwfQ5fagdMiK2VMDwsnBy"
"2I0CLDef2tJZey8eDV+OYRGQYZhfyltlFKBrC76UdSpKwk9uzVcFsYCcDF+RxheU6vKmvSNUp62guv5I1QOp43VYYtyZwvfynn10MHy+AZ-RrYaEEsKGEahIYF9DOEeFOgQLZTl5-pfS6tcuN9eI47"
"FSjLDmQrLPg6xzmZmD8iG0GAF3NahE3DAsaDq5Y3nsYcvNQcGNA2Nz6eoktO4Dr4KkAD4acQ2GK47y2CSApuHsqdLOLvH5jQYsTKQIEjjIBzKXxDzS48F3zCryOWO4ZIcwYwJMS-EZ4pajxsoNhg2r"
"w2chRIpoY0R6YcxLcJWFKtkhN5uDxpS8vjTRYTYCGzSYkpi-8Ly6w9818GTeOAsFloZkS2TrWRWUl43sk2oLhuGAXNNhnwoJRGqD3tQMuNnhRGGb0eOlDSDnSldmmcTjMAw40OZxZ7HkCqgGUx-s0E"
"wAFvXsMwk5MV7Umvs780o6suadycXpZCWDFV2YqtAEJD6ew8THyVxwtOH7mShKoDDQ4uAuGJTJr6mEgstifK6TgrSPMVc+L9rLSPpcZNw9lnM3GjpgRXQnR7LBGCn2Im25RLLYLf4xogJIbHbeHUUH"
"k+y3GC+swqDt02JUblTGwmSxOpThgtnCeC9CMS+uNKySr09ljI9fhJOFHbdvo7m1V1gxJbDFfmaH7WGXj8dfYdnj-FjVWlSDdn+f24HZLOhETAopH9oBMVOK+8881+lESWyrqi3B8dU3Nge2gtxOge"
"C-X3F3Kdrh3tQud2gDghFB02aOcU0gZYFXovh5nhO-IWBVDE+XicjCDq8DM0mr7vnB36vCt+rcnPd8Zn+Mb5lVTrtTYwtPMVlbLdRnnFn2qeHfbcM43uGavUBOhzNUIa829Z8eihofpxGo8F2tkzfd"
"zU5nKH63ZeXlZfBFd-x4uEluJhcljqszh8cmym54LJY2swmnIIwXonUJEXPhspK+29eR4SVZ4nW46bpryl4EcEMMTHoOmoUUXZF3spi9JkhCIfKS+u9varcrr1ee0AxPXI7PGeFD4h9zxgmn2PVBeY"
"Vb7Fpvy8HS5oz8WPNJ8iKJMBFNMZzqkmZcVXRFLSzpecg8-muA0nNycZCzn6PfJoMlayo6pNtF7iewiywMi5dlm0zNf6nwL-PrncDib-GaGQQcU7wmdSfQx3hNH7lM+5eCgfj+1+LpBmRor102skBb"
"fbxDst02HWPA54mk8a+CaGe37l1idmJxHNtPdHD+TC4ibmr3YXzswEoedXyWepePxPE5uSsUfcy9JyeMz6jjM0cwUoOcSl4gstXQYQQAQwfkNnAMJHstMx+E6GqNSy1PsUXKtwxmdEe2CatMCKjDLm"
"gWE4Lm+IC2YrG+CkIoyzyvR38rnGnS5sRh8SF1byba8xQJ8Pw8gQziBll7b7PH6i0gvUn0MA6ykgLXkcFhOih4c0Z0USwubmsW72GScJTqajiLji5pLmPRzdDFhgkJHhThbbbrIIRIiVSy-Z8PXwnG"
"uJtVJ6Od2ZMgJRg5nNaXZ6bZfhVLzh5OTyO1MIpvRxPu4SprObBUU9gCTZdxZfp4V6g5-n4vheQ8mrd5OX6mkrGSV+h+tMXhyLp7rFbVohrcK6t6KCuwLp6+efjczVKouWkbjfZRuBm55xUwWQsNvy"
"WCyatm3qBI+uxeyjqHyg05BVQFHMznlRmdX62gAB5slC2a53e0T8XksXjnvl7Vm8qNlHwlzi0wbIDwIoCqd4HNsZybJS0hF5MybWHAD7PfB0YDIX3rTcwqqiQIvYQuIxXAYCAhqTOCD2bw-BS-CrI5"
"0fSwGV13i6YpkGL8Cg4cnjK8yMqIZZHAr0TrgsyCxcSc4uSE1mFXzHR3CCch4xePxq6gtvjwcDuWsWkC9jktP6uHz4c8jF8fmsQ+Gyjt9GbHUwTHk1MDbji81cpbudC4NqbyKbLp1wne+vwldqXDmP"
"kQFZTcHAuNv1N9dRu5eF+FvlkLUZC1asWZDV8Ton3bx2OtROlN2EilI5FC0q-ojSOyw1FM14SNPNMLB0fRIKGAzxYSekcMMX4Tm9kM7mxJyRy0z4vcu40RvBRsAbUY9VOkQRJ7PRxnOq5cDjQEW6+B"
"y8NRT3Nk2QuOLxRuwN77iOAyxHm+d2kUexZvTC97XxDaZtYprvubhsnkMDO2DbGyfDRYPDTzjUU2OgZGukMqHxe9tPZmYghTnJfI2lxNMDtCm3OoqFH78Kq5VKul8ghbY-E7PFlhSaErXmQGmyQvIu"
"OPxZWg9br627QGT8Td7stFQrVzm3z5K2ucTirqUM3AE3xJJ3gEWXzlSQobpj2oNg-1VJI89joPXmsuDWLy0Fweeyy+rLW+OhB57U9xxE-9AslJrTPn-PqH+KMeDWn8xAUoTI5pcDb7hGAtLfZEN-Fn"
"6qYzykZzKcnK4yimzyiw2NhaoEJe86xIdjR1XXtI58n8-Y5DGbb37ArbaC6lG9or6Cy7bJBg8FyxM9Kyuqm8mCqHg8fLQML3to-OX8nsHFLzLCRMPFM2wKDofQZQBNiLG3X6mYgCGtWkefXyKzJiV8"
"M7aHMt9ngLfiz9+JsCL7A381cwCI-l+BrMRTOMpB4GQ1PjtfQ4unjfC4CFrL-heHIzgtlIQ5s009iMdvukwUeJqnGXj8rmKrF4RjXOsMZi1KudXJXvgN9MzyW6jHoeCxGLtLCdxMzC2A7F9hwtg2Of"
"UD6a0gMZZ6+8rXk9fyaainGcsfspR1jWAwAyV7ak0djYhkXNM03Q28Se4ZSaKGqGfGa+UjgwHroatj-qdTIXVEUA-Q8aL+AXczi8BV6zJYyEJt-BRnBBF1KRz0jWO6XCDJ1+ywSLiwKOE7PAdPFc2t"
"XBMWObMmQGXoS7q8FC3WmEFUcuI7+UuCAGjwPqR4lNMoC0DwqeCO-OvyXiQ8ya5InhL-V9-AmsQ9uUnGYyAgqbIqqrkYG+jOTbsftcICLJfD5Pys7YMgJ32JGGjmz6LhNpXmk5rVlIh5dbneR6OYxg"
"-IzSleR2yHmo53IQh82A08dhuJ7jDDbQZA5CGyRK5gLTS-JFaTTLnT-p8Y5KW1CZhZRV17BuWhWiKSOVFxobCOwZnSxCfdcG0JxMvcRRXf1RhVdmpWYQYAZjEQuLRlKw744BLfgZ2E1Bf2aaGIBGGc"
"or6q1QjSZY5g0mow9I1R4ZHs6bcYYVVwjrCb2Y1fFeHAmIirK5ShaSgaEvL+TNc1bT6G40f1shwL9MGKQxfCzMcUl6EKN5uGqT-5VZru3YmYRtt8gxGM6NLCVI07wl8ohoC5lbry8eMjMi6Y8nQTaC"
"JxvM+d0GKVauuK4u7KT-6uddl8k+k5Ex6LHUsF4-9F2ZGWqvUhOBxIyGGHcp6X-82aIEyBSZ5CbaqGJGIdpf2D2KB6D2EBUwTl67xUoZsL3MXZ2RpsVqXt516jwiIFvi5UxWXgtES7wFKnFmw-hoHX"
"f-C188uTQgYEDoZUdYrrJnWOdQHu+zL4NqCgEbVuUu7kXHGBPjgeYGWR4q7w+R-JdqfpmCT9utWr1iapINOKGBvnpFKXn351NMBODEMUgyaCgOGh63nPSJMUVENPdHHvI2spEX2fw3pbnD1f-+yx5M"
"f--h7VukhdJIELyEThFLppjohpDT---yeUK9bKCwuhHGUoRV2BIthkEOVIKyNYY98+Bbnf0nqA0mNZO4G2THjNXEJdAAtNeDBnKHHCGlFvKEMX7livmgoNjOe-T4kc+s5WSDUOeCigzIcJ2wCuZk8P"
"cHB-xq8MqO4Lc8veysCJe40pYpxA9H3UeDwYJ8CHVgOc2MEkgRnjbC6bIYOYRI+IHE-kxkwbvE4ZD0+2GgYqHOySKRIlQURikRBvuIxlD44NBCON1PYvEU1ix4VPqgE5TqzY4LoRCMKBTWD5sX--qx"
"lxgo7smGRwFsyivxO24a0LUPm---4ABd---txhZyC2JvIkxh4zMSNdlYYVq1KN3qXDwCoOUir-RuYy9djsuw7ts8N7mGniRERcEhq983aFQTEXVKCWXlIr9tE4rAYnAY2YjIEyop8JZCYepsZzcuV4"
"ZibUw0KP8gBAjsgSNyNhULBEzaAhOAKSqqfL0V82LouoW4jxAJcmFt-z7zl0am-W6yHokSv+GonjLzODGgZphR4Sk8hV0gq6CcyctJHo3oEKUg8hO22a3Q1LDD4E0GpwPDdDmAKEkJEGiI4Mru4CfX"
"F--5cWZ8FKWFPhNY2VUPX4ILIckcCM----F---VaPwVl7UqWAxs4kmPrZM3bEeFkP7xh5wnLvd+9-LlYhaqnvgf9VqmYbQnHJmuLLiK7C3-l9xYFLHhjMCSKNbydXHcCSTlCxN7HkaZGtODJx0w-ml"
"+AGrEzEjqZ2lx1XevTyCt7EnX+fWkYDuta39yms1Pf6tnzZfDQy4sPydq9ETadgUiRg0rklj0--+mB---gAGMyWvLscVDk0N1eBmmDsl0wTgEt-uQE7RYukHLsm4J3gJun3iKIM7cWJZMm1MUP-sDQ"
"MYeACceimlJ1YujRP3Qf9T-Njf-tzzwWayEEj8GKeHFGLkHTXhMt5a0eVIzUMZwqeFtC3M5pfoOhz0ipZTmvbHt0zfnTlcoHtscNwptXRo1POq8ocBPDGnJ8e2sOHXnfNcLdMusZltw3nGSZ8ena9r"
"Wx5di07KuueUG07RxnuUNsug6hafHCIDpTBMVThUN9bYViPRtIddsMiPkHAuTa61s8c9xlZR68ueWceptz5DylpkPJbHXYtixQR4corgLjFU5Sa2ELOOOxr2ftfDnz5EnPPG987pU57UhhysfHDVzL"
"bejkm0u2HAu2dNc9b8LzKI3KkN9eWNuleZmFdMM9ohPYucmGnN8pyW2L3ny68c9u01HkGkt47HxbHau2OtKstpw6LTXXtpO-PWWZYdq8L9bZNd0vghVGE+mnXDDdp06HVU5mzYntzx4wgRry558pj0"
"5Bsm-AuvDBe3OfHaOGlDwjfTIo55suHPS3AoPK+SWBdeWOx6npvnflm-PSBUXDTSIvPXngOYw0rpEH5TomtSOF+xY2gPLbmI9NYUvk6cNYnZS3os+ekuepVDUR3pLlHaFOPDHnJImhLsuZ8tM8DblG"
"OxHmva6UzxQNNZPhcuN+eeicc91y0B+2bss4ZdN3XTLMum3Kkge2cufBb9Jb76w7U4yzcKwsIE+RHY6T048k4cJ35YZc+PPlosz55apkXXovXFlxXNIiGWVdObbQOB4j16jfN8pU2z4Hl0trbDGuXC"
"Ur7Ps-OOfOsM44YcM9eXGbBieGUpcV03z48bSpLlHguvbsfQ+C6dsND4IPHn0jJb9HorABA9soLGk8dumFr24Bq9sNetwx5tVcACugnEMultr3llwTliu2HCfSdeoda6Ct3PplbjLbGr7QeXOeHTl2"
"lYNJ9e2MEm25BvsW3O+i8s+pzhjy5lC+KGekNSHhRqgrDA9to8tb4Rp03WPJRUEjx02rFCaH07EqJuSRpB0lWn5OSNYja5GNB4WYeYWBgXTP-+yjkM0UckfjW5gsC9lJQ8L---AAK5NFfgjIai0cNI"
"RswlpjJzulDlpxlaIH6fXrM8dwk8qy1EuV24SWLIVoNH4Ov0+sM5-+L0ZC2uc-ifd5h0dsbCxECERm5XfmLOmHsD0wKXyXLDUI7zXNJZ7yeejerEcuY5-oltRYkLvSJ0rksvtxgiMUuUedetTz0pHJ"
"24v6PeFk41CsdPT532LkHDcPOG4+2CfmTcKQAJNpKUeJOD-7K2Sb-83lZEJMASDKPzu+iyr67ZMAlMheh5LpVIWhQjCmFTsmzSX2diYyjCHF5Gs-YFpSFGf-opXL+iLzqmNijvyMSksrncNEzFwWLl"
"JZgQEm3KMrodEHYV5uo4koYmnSnRZVLAaIMnKfejykkwwsCmTV5dFwFD-o1az3osLtE9DWwHBMLGcBLhavZ7-fZOUxUIMO2t+GjMEs4Xtk5ycvn+CztcSl5S4-qjhWWsjszsAeS6ciRNU4MPIrutYA"
"F2RPp6sDyTgQRikle2DwvGsL3SgDcTB47w3EtC1Z6XLs0mudEth0OGv--Nylo5sFrXkrgUaTK+GmcqUQqBfn--81mxNShaUo8WEdFzbFLXOpD3knB+RI78m7HStk-mVGiJcnjxmemHFIA0ibowaNaS"
"u1OmrJEnST0QjSseoJ+bRIBSMpYeAwyphGUBRoUQ2xVobEzmhC24UExBNs3-+OEcXogyjvF0GqUBzectWYzOH8P1BBZysMBoejMvOaC8HGR-+exwQe+Hfgf7eH7e-X2+AQ-42V24C3RSFAD07dqKaa"
"crNkjT5SAWepwbM4eWPIKwBMKdGHh5kV8ljtjIZkixRpllUrSigsP8pri2v+vAC4bl+CPNHwIOvDU6i0PHSPuru--+uslUGrYxcFOQlHzYMLlnSpbj84PpOdWMNwSij-+z7FKiB1-Zw-Xf04aSxiDt"
"ckaNVgaR36-KhkDefHhEhldep3fxdklpyMpWYMUgiAOkz6joHA-6Zml2BQeNEEZhbUPp3f+C4FE9mUMBQyMSdNwsyvtG4rDvf6PLz8KmZJFk-BwMRYWGW1koSr4wV1T7P--fm---4ABSt9NDO13iYX"
"4Oa70-lK0XIdeyFFq24NF0MeGtXJrQYfODgXKWuY9E5oENtxUUG5dyS8K3GfFGHiUDeazh5cpOf-jerw--2YkKSCWCYZ4uedOHSM69M9D3HDrNw6Q7I7R1w4U4co5da3ToK3BC7aU48Y0VdLdQ0Lqs"
"R7PtpdqUXLErb24b56y55x0FS4b60yjlh15c+nXbtrgHCeoZUW-OVaz678KvHhuQFfSKxjy5nxx7GsGGm7aPzhdt8ODlhw6y0jTGE4dsM+tsefXPbdOJsY033DpZI4TvsM+KIXHkA88r4ZTfducM9H"
"lqXCEsdqti3KUNalfCdunDhs0Kmi5j2uJaAEVNd1sYTysA6RCJoVtQWi6dMxrmTAVFVHXcSyWFMY56pAkrZDJHUKKcCoa2VonFamUdVaJaFOmsBLIqKpY001KbDHSSostJGxJnhDGGOE0tNg4bpK1E"
"eQiTS3DofLA+dA4ByoglogLEorixGqgPWOu1BzCsJUFUrqD2GbTLG9r4bYY6obksriGBCmwCfCCeGmimeRtlbCggptsqmrsiQeWUFNTVFlqHAoE9cQjhiF7ac0LHjLpO+fTpvkGkI4WimLpldsJRLO"
"dc3y7cyHHGDjr2t1vmKPSvB9Y1nz6ZlJqcY5N261hpj0p07ct9E6BuSVs08umEF7Z52tk5Uzk2w8c8Cy267DGOg7TNlTnuEY9LQ59UjCWxNjyy5ylnR+fbG8KzrBuTpzVhvPA+vbnvKfPPlwn0058V"
"vy7B1nbMb574bcl1jlz5dJhmr856dd30x4c8uFaYaRqa9OeUzy5mGET6PeBL2wvybfrwsqZMEh426DtBNt8uuLa4COFi58ekuKDtx7MOb9NsOQdOZcZvd8c6Ks4At5DfXLtaBbwTlUo4YYbBpeHGS2"
"lhR56b4bW0LiN24xfActuWWAV6ajfHbArdB5rumO0G7HyqEV4cKxpnpy488ewnj0ihUv1FK9evWmXXFcue9w4z048B5mkuU+c9V0bGvHKbZ2Kr9rUpy2hx1r2ID522oPbVTCJFCgVk-Lvs--827jyk"
"UJ1NmbjA2asbg7bItv4bIZnQ6y5wH6A0EL--nxYnJw5u+Fnb52HnqUI0mb--lh-Tzc-PfzrYpo1SeguAR7OT5hGvEUZrEYqYe5jvMoBa5yxXyhslnbdMiMCeej-R58jn---L-j20t20Cbpbkq2bAzN"
"KZCyBqNH88CA0lLKh1WHPryusYxW-FjXjler+PxY2tQ8uNcYjN9suBpS0V4rC+Os-FrqyB+NCvaV17Jj-r9Y2thgqYlnACvdTpZCMmj0zaHrkhIQrTG6IhfzANb4Uhv-FElF--0bVPCzO9Scf3d5fO"
"PUsdWM0pvw+C5--4LLd8tGEsExKa8Pq1Kvgk8bb24OVK625t4jcYivb-45OhbwRPNczlCVacxq8bV--yRjM3B18YSiQaEdj5wXGI6796H0c2ItOO0dTgBbcxwQySZBhYQQiECS0U09+Sl-5uQF-5P-"
"+zHVs6oAq-B0hw62JhTpB6iGnw-DmIHQqq42iK54MBxQfGmzcR+R1+b5-K9FvqBEEM5QedI8MtadJnHrjVbHx1a1gc2JFXSkzbtrTnNEd8hJxBbicbURhkRfTkJYbMligxBLTBzqBviRMjzUuCh-Lo"
"GBBHDuQ0abL3FXg2TwGSCaKb--4+vWeJMvMM06jMuuWjTevQ5uTIM7mZnhZ8Q0RL-4IAdXLrfEAhiywx1y3oZIyJsso5GChpqoATSGgS-LcA+D3c+RUxVMDgT7IUS4AtvgZb28yILGv67jlj2Q+n4P"
"P6v-8czVM-Zsgp2M6xf4SVpuQuPVu3d66pYYUf1X2YGEHDdQjdX-z8pUzzfR+LC5qv-hzjda4gi0x6NEW7azKLqt+zzfTWz4qc1SLKDaqmcMoUr2W46KyOwGsLNVR48y9LKgwqFp2CLqWOoDiVQ-u5"
"E+F21xLehZLxBKMm9O4LYlmxCIxE-RkZv+HxIVnAknxc3Duq9Pfkx8+ueHa2pCXOAgl5witEQJ3XKgE-TwGlbzMMUKoRGDZoZlQbS4U1LqLEhPtQ1bhGhJgcx4B3k6WdJRAVwB0iWjbmoYQbcmY9-M"
"-oRox0sMkoISfWISKHJ+9sO1D3MmQnci4CkQjlFVw3Dpzxu53ZIueGh4NU914SwbDhJFdCGEB0pGg4PW-Sw-+rOw88LrQBQr39W4zKMHgcLy6UZXpEotDEliB+FXQfWkCKkqUwYwDQiOHXZUCPYwQe"
"jQxUjQuVC6ycQMK6OQDZbNpv5ENWg+cyJDs5Qk7diyokqRWIW4BGnVZBMdEM01MTKG1iRJIodzoi0UDaAzLFPSBa32KhUNF1kAWXUklrYIM9zKwTLqbEsIlronceyNclrnshaGdVcrwxTEAiNsZWDH"
"auepVAoSsmiUtcjaaRUDYiGiJqJraaa5Y5iwzU21HPPWSNB6qo47KZiBG5IFlTNZJZas1gYkyz0rsCscLbJyAgOlNsQV3CRK6mkYoGWEeCoFKwjVPQdpZlKlptsmZDFFc+yQ9pc9uXbcsKlvhp0yDe"
"vOfPffHDXrtuzQEw6x6681ba8ec9S4WS4lvy7OXFunBS0n1G8rJjaa7cgtnx11lylLHpILtLfKSBSkjjPtCjEWHSEeILB5Y4OwT2nzzvyjJd+XA+ca1gXXHpu+vXqPLbkXJcV32160jrrcuHR84Q4P"
"v2MgreNVLEeWO23DnqvC-GueXGyz49p7k-HjsnLVcuMHzSW16Y9rbcsmwml0w35HxOUyfHZteHXGVaZ9MoBoUFtky9H476lTmnS3WZW45LW2T75txljIeAx433ypx4kp8Ah2ptOUMQcq9jqqZDHlwl"
"ocGDgMulL14FHpyzwmdlWcqm+NqcOic8deWfHbLj16DZMaHzTLPXfI0jHLlzLr0J0jA8L8NI9Mc83ljGIcKl2Hl0Npxctdr2h2wLtwpu+OW+OXbtly4RiW2ct3OU3HHPtTLbZ9u1582hxw420vkewZ"
"jnefF+kLb34add+lky58OWqwbsnKu1m1e8m0zDbG8S2yppDjcM59ocuq80tOeOoWjjxyjHSg8uWWvLJ+2fXqXKe2h7Ydtp6Zlwyyl0RMJXwPaxa9s5nyxwwjHmAINrY8O0a45FjDlvHTXpF+O+W-CQ"
"bbcKvfrgpRys-ExyWHLOHOemuXK-DeMOKo3DMFZ99ZBDWNxdY8c9gDGqvbfrqm0OovnxPAX2jyOfBuEpssUxRpGuSEjqzs5FOfDrVTAslUYvW8WL5WFVmcP5ezOFrKU4PDCOKvRBDo7U-gUqPi1tBb"
"waGhBMLAx8yNR8XV9+5KTGZIY9qag7g7ABnMfiix2jTCCFfbvVx7QvgY64m2wRMLjW58+wWgAdr4dh2PYSfrfnYPQQsJRpzoR1C9SNrFC6GaUTIDGbXEQDZxSzk0oPCcC4zD5YEKPqg7Ea3EyGC0IT"
"GySaUCDRQRySxZ9NEiMmIhVY+VHIgykw4ntGGpej-C7CbLWLcBGS4ZggoMbYEo0LJhkfPoj58sBVTD3w6NGXjIpWO4scLifLuhNsaw0FeDU4PPyyRUQaCxBHw0ALX-z1cU9aDKcDl3PrwfDoYfV597"
"k-rhCg9q98P78DoZLhH-3cWnu7LX6pOMXgr66EasB5fps1ZcXdI1KoxIwnHIVxIX9-5fgR+3p1pWJj4lmHCStFpNX0GacIN8ctXPiyHoWp7t8T-j--k5YiUgrN6vlRmf7KSBe9rLQIpf4ao7jTmWzi"
"nMQICPUUIPJgQpsz6fxSPeq04OptbU7C0-wVcnNFy3HPhyVMnX+H6MyvIoYyEdzt-p-V8bLR2cXzSPDuSsjQpZRs1fPxjnDgww3LSvR5qYTE7iUcD--3YGkp-HM1tS7tSsLRVjvXC2MgASYQ8hzskC"
"-k42Vdr4lY2rwTB3qceonYl7STP+H0pkzhoKX0JCagQAbq06F-Kos+RQQCCOnwyAUd0JsAGlS+xOJka1sAC4qMD3BzuRoPsY+XeOFw4TOEx1quIlhWBGu1ZqXHwg5vm4t9X5GS8SgY-U-dym3DIMKP"
"k6kQ5qQsK7Axw0RGgb2miihRIbx+TZiFjwLHLhxGa9iOCBtXe0ch08r5tEYtE8cNIhbcA0TxYdzAimYrUpyqQSrGPKEMVe-F3wY2ANtiA4csoYRSiLuST2TtUy0A1FyQxwJamwpwIax7z7UpLglrM4"
"2ZxgGIPF68YDQsxhwyAnKFcyoM+x86cnoseoXKYeEozLMFeyr1NK+JwtrX4xNj5kcLoxQntUbVrAtsZIq5JwOOzrsDZ9GyNBQbAUMDw7MsCg9WSBOzvsS6-H27eGlGMAJKIUliUJLH8-N0MuV-vyo+"
"QnSABciNsu5dpvW7uo5kONpSGHeHYf9fa28+Zllp0e153TtWrIc1r7udGFsg5fEqw+ohDw0FzvF-Rv-Nm-ZqD2UCOaXh0Ov3q+tJQODxulR0Otyq96BBhXwaHIJ8fCDwo8bpTs2-VJT2FIgj4xCZgY"
"oMtwIJPIMKubMOhC1pO0n4M7B2PBY8oejZ4-KxYWVfWqk0LpbfBMscE4cceD69RbXpnXTPovAsFz6cuO9+uoV0hYOPBIKU6c910ifDOufawb9my6bwS2M3Ia6uF9kfkXXpHpDbXrjGhr2w416MdssK"
"RzhjPd8OuWm3bPbKXXHJk5z6ZDXjbnvwWElyrvqFixG5vBuNt7JzxOb1r0jlLKfJETXDTiU9MelL8+PJNpqfavBtmfEyTpQ+iZ9dY15Q6jlZcdl45c7Tftlnlvou1bcDPHeOh2wvzExryTDfBA34DU"
"0uUcuPVeCFz3fXh16YYY7dIZ6a5vvnEbCcuWup9NZNw7cCpe2eC5QzjBeR4h00xyTVb9DvnaPToeerb7mzbwtRa4aJwjRUp13pNudOPXZuGibLSHXCt8igvHjZuV8d9epbcYZUflHTis4ha1d4zOza"
"xzvryokORUpy12DjngfXe3am09cSaFeF8eAXfmcLZB001zw4bcznynrvtnoAmKrjlrLj1Tsky46ZrhkkdHHLasgOR3xk7cMO3O97577oXDrDn1Zy6nd66w14RmY7mbcOfTj03ur2xnZtlxz0uZaz0H"
"Wr47jLR4dlVeAlLNqzntlVY6xtw46Z8MV1dBw59MNgyonOL2xg2xcuV8VTJKBnKOW21niOXGhFDK3TTBsBQOAyjGGGOOo51vDnDoXDlryywxvjXDW+5I3Fg4lnoMYFkvGuuB4h2jJK3IaJqZIUvqG+"
"5BY1HK4UViW1vMGxp2TTkTJWFyI45qHKlhQeYZlzvCepVSmRMgdFAJt1FM8tdKapWJQmaZzR2EqHDdXEgtJJAHiDLFKyqQRYKYBBJZIWgY6SAsSZFlssY6IQ03VtOqatrq4ARhipfU+2gE8tEqY5T1"
"1kfI+2ae622VLJwU0ljlc+AkslJLYkUvmrlBOqiAo4gOroNTQ8tYwmBSi6WSd9EI4WGhtYoNTNK1cPIHXTw8qwISJGBzaR6tpR29f+RHZ8UkKWvw9zjxthHZ8Ey10mgCcWcNAzNnqR9JU0nR9+VirZ"
"V-UmaPRoVfhzcxw5zUFEUS+Fz4urS4JBLvXxGeoVzVCdiI4AwpGcdTZG9KebyKOeTi1uE6tt+RisP+D5WB0hGOpAnF5oo3zelnr1M+hh0cAlOVwSZ-SbNEyS0AJSGkGxzK1GUBWJT5XGxDB2O6MRDz"
"QBNFCncMnOGB5zDtW6OZQcLjy52eiNUnVt8T28YEgbso6L7ccVtqTOuiNGbctYO9kq8-AZNU6a7GpnTY4JoSGfSO0PxJ4HLbOMZICIA9HL8M0IwlisUghTkAY5UdAvTMOYE+b7kp1dfz5qTQ40lK-h"
"7dbA3EVwNHKaabQBfi4VidX9LzY2uKkDeZcBHxb1b1erwpvrXktsx9AWGSoYIEJePwoRILCzChdPhF82MNwC5ZFHJiZAy7b9Dm6MYlg4XT6OupYAn8v9-d5ju7gQS41Yj5HRvyXBvqJouXCk0FqA8J"
"QMUNLDxBsm6UDzaPQXgufPa+VSMO5FQZMDXC5o6jZwOxbUBVRRr1qNzYpKlIbClV70TF2unojCjjyNWum6pYGlsWcGk0pN9U344-8C+fGMJncbK39COcN8D48to2nLlG0sIpFCN+cEyJkixBWELNKD"
"Yj65B0sfs6CHRnIKBJykuu7WUYyfAjL38bkZ0Hijhsmwpp1gR9PLtZHc0-PrJbDFDWbjCkYK+tSCQ+fK6Eii8TXnBY5SFAB3X4-KuCM+flmQJnNIpEY7YCnAMNLggp2dyKoRVgkhMLs5Tk5tR9b9rA"
"p7e0sQW-vHOb6m1P9uVppihXGxp+OeroyZwq0q2DNh7ZUqd4KQnWJC96vepvqU-tYpNeR8MHl5nL6s2NJoZkXArYUzQ5lFbxRNJYij-MztMyNQ42jmwrQhMSXsw4JuzMqJM8AYnnsmmghePMtw4eUT"
"sPjRL9m-WtGGzQKrWJI06qPTsidwBJRcVbWiRejhblGfAunuHw54COjU2bgMyw53X93CwuKeUsvRM600k7fKqZlOI27k1bEFsyrZlpf8HABV6yJ1oKu7OndDCI6JDUJvyZWHI1x6EaYkKXIRbyTZRF"
"BHEYl3Z1-7WTEMO-AQ9PzIwAjmYD1upFfv83TSq7w72Vs-U0OJ6sRUJ0qx0K62QBlkWZyuHPJreuhDqZTW7qyRlSf3ORp0viVf4c+-1A8vKrYHP39S4FYeXuamT39ba1rgWslyhQUA1NbVQIcoHy4g"
"yFLFFX058C9Bl0BMSiW4NILQ4QxzqRCfAEOJL-hUNO-o69I0t2CBfNwtG3nShrxptgklpm2Wwba367capvW2mMulB58eqMwjys8AquEJ1hylDGmuIzjw3gWxaVvfo71lK2UctOnPKHJJRoO0x012Dj"
"XWACqb7zXLhjB78+QhpriHXRg68M6Mms1y4dir27cc6DSWWRa9a8YYY55Htx1x4JdjxyIovlTfh1zx58ycuNs+sU449OzjhVq9YcWrw0mlNujdR51e5677w5dKcJSxWL8c7E+5mxdeXamZlBZEx7b2"
"3XoW1+vMOl3vlbpwww3gmLHr1q+e-XlwVE1noVuGK8Zi+G3HidNG5a0vqdZX06a8OvKLwHZ+WHKnbeZqeDZhzomnCO78w5lA5aYaPp1lwmFBnbrXUdMN8t+1OceoR112SptyutIQ0e+6XtiNtePS+d"
"rW3j07V07Jy6sOAhksOhZgzlyxHjPSQhjMp3Piy88edqT1pimIb3wOF9AGR7Q3dWHl0nqR65UtLoFOZX6aQic3mJGT6pefECrtplYutu2nRqLhg1Z78EDXBLwz233IM8qcum-WPS-HkY06C9t8evUI"
"vXGWe+Q53y6jxne9uPR+fDBX69deXDnwz5A+HSnJ+XAOMpO8IRe2Jav0k2OMAlUdi34rDllvylrbri+JQ13nnx4Yb5ca4z1yx6osa5RrNMYZNnfWmWu5yv0RHQly2vTUe3DhpjDicE56Npjt00HBNg"
"44GpFyiPAUI9JGnFOb1pBoS2zhx1Rm0mGTPyu-Wmypz7c540sutErz4wyvDtqocax7dTfS8Ona8Gy357Jrlwpc6V5gKSUuCQA+IhbKQc15q+mnAcRj0zv0HZsulOgdcti14HsC8lfpPShVPhz68tsA"
"lhHTBsOUb8i1gNghfmNrjnrx7CjbkOIW6JbNN616dH257Jys+g705WHK67nfW05WlyUc7dJOwYT59lYlhwEySFJDEIQgSZnCJ2CG36OtGevU6NgtBA2gf2d+Thp6MYqshpLHlHte3yKhhC6FdXZHZW"
"-kSKoAK-C0puf0LF+IbR4HqBYbWtAooQoyoZOShohAqy7HZyJs9TRURQAFCzwcKI-Dj0uWCsyFZV5B-WQ3teD5tVc0Ak3mbhKb9jhcRtWjTjmbJkuf8Vk5CM39BBPYQoJN-IjKptsMcu5GA9GmvxnA"
"gHOr62CCF8s51-EUo2sxpKffmotX0aLy7YSnRpJGPNb8skjYHgQBAvEpLbY2VTJj8mxdh4TI41zzIbIrSkZ9-f2M20uxYL26s7LMYRES9-JXBOLPrjvD4hojZwLmyB0YhA51eoE4gOGJHbt+E5ePob"
"gJKflzQnc52LTU0hFxuI4Db6R38iWIk4TS6M-gi2YMzAafAnv1Nnh2mJ3flUFRv53XBTjU-FwJOPxqJKvDUyiFKmDuNTVM8JETkU8TNX+M3enOGol2Mij8xKQjL7vzfAsN7RNEvmeMc7vC+llfk8iF"
"0C1xgrLU8JhwcpQ7raizA9Hq-KjQ03dWTvjSH+J24BZ862ieTytglMZdLVuMqIxj0oFEk8ydNC-u3hx5g9K1BhbH1c6qQWJIq3ZlJQJVYkmFXw2DH4E+En+VZYmDgH25w+ffqzsGU78S7PmzMs842W"
"ok796LlmDpjHJkENhAaNNXTGJqrdZg5ccp6XDkd6loZY7nO-im-5XFoaa0LLVspQSeIZcrm6HWh+f6UBgMtqhJ0QebwPq45LCIKHlTcdoaOkCAL2hwIMVWpcLAg3l5DDtWDQaslZzUo6uLx0XN58Zo"
"51mWHwculc1kpG1XS+1XxOb5aRST9tP5vA8zF-Vryi6XSJn+XqKuDcVI8BPsmZgR1YwSDrNliwAno53NpflyqdH1egw4yvhsWn79TgkszChgj3Is6e9MP33GpypBVa5MoWY062l0c3EMD1h52hASIY"
"rCUsqAB92UJpZAz8TA79fUoMT+T9ul-UnsCzXygPCQV-vyR09-hUTKMq8FXkxwdbaFvBkMieLM3DHp+XPdqB86G2LLOrqfW82rJXg5TCwhreulvo8-ZxPIx-Up8BuIJbdxfx4bnfnVFWikI-wNfhPc"
"1L4QV1daEjZPPi4cVxMBLMMivTR1a2wLSDtENkQP0dD2fXibChQulphJKUGFDa-y8KT4nEKynT31LY6nKi+3q1zzJjVQb8bXR7aAm29iNYXtNG406RyNpeXceo-nbfkQ2pKdHHROMieJD7Wz8bK8y2"
"h0crhV521wob4lfgbDBmupwed3pSmJpGLwlG4NTFvnXy58M7c0NpKlizc1bLx0MR4059XngUoVS9qt2ZVXX0bgnXPsz16UsTuYE8tuXPgEteuAceJY8K561n1zlvx7ddonxPV3qmtzz6Pwvlwk+F8d"
"QxicK6Is1EDplJkLm2ctNs+xGMsec25nMR4vp2ry6csOva05hRNCiRz3evHhhkByfbPSGXKWc6lrxCizwrHjxtnzda3fq+-C-HClL8tuB8ItzpNrc22hwjjhxLOz2HUescHi1aRxfSW+xbhGyUwseX"
"Yrc9zPoEq8utMp8eQcxhrbGO-WFczNeZrLOUZbpPrpu2kpbNzHQuVsestiTPjDoWvGq88ek68OmjalwhDj1l27cG3JN65bsdtMZZ9rIc49lbHLtPpjN7YcNxhbU+Gna+RRDla7cs8BfqvbljsE33q2"
"3bfDqk06WiSxfVp565xjPO6J0xil8lTjs0uGExvlzduvI9IJZoR0pltw4c+tuqWwzbOCdh58VSB4Sx25cdQvxEZY104z6pg0n5x2Yl472XGnINDxgsF3vfrXSZFDe+DdQvpz23zsw7gfafTiLsNZDs"
"bFn0LOMMGx459Oc+obc8OmMJDjryjhw5NybgF48i55Uhnecs2ttzwWtZU4wt06hzcOCc00zds+FQlmWxx4ccrj0Bq4R4dsMd+KPjGKhy03Tjl2k9MOmm3FHoGM0vE2DXNsM8pz4FSVcr30607HSWeG"
"Wu0eA59ZVmuHS2vaFwBye44z16xQhvUcoljanPG54TyPY9IY4U163xpjZ8T3RK2zPXCZdModsufTfDnwznj14dem2UaH0vj1w1ZNuQV32fseucO3LfPXYSptKHLlMorLpn1THdZ7aG3FI8gvrjz3hi"
"O1gt206pzbjyagYRXSeJc4AEBpPbtLeat2PpTmNOvbrlzBgbi-LW+elD54xlXnrEOG-OET5oi89NJLv04jwvxCXM8xuwa7YJXbrLBUDrGpPh2ZMuQhpOXLca9uWDFMeRz90RKkhCi-vDxQ3JIOPO8b"
"R8uaMlufkLY2U52RjOAmn3j4qg0GH7gXzYObPuqHoxugf9MBb6WHRN-8XEye3zodSrQAGfNIkWdnRTEmS2YEfD1D6nhTZ3iT5NIcoIikcTwjn4dl9yPycF4EThcgbeOJKG4-wo5-zO6EOefwBjesu3"
"B3ciy2XJlk1EMpvD1bX3dBDMQwnZxPyqfSC+ex1hiCX60PSIfEjNGdze+IkKMn7PYPEWQ1agBoZanTmpLncYQtZHhc3Jinu4g4aFo-Iq2WpZRmBtAacQlIlaJVH0ML0tJyd+OCcLd7sDCSdS2xZufD"
"6006KTLa8a-c9uglOH55l39uW9-eDqVaeZ9DjpfLDhRbp9+TP26vh4BLqLeiB7luEwVUJ3Ob0mK5fgIHW3duXb9fwcBkHXBCVsTyMu6+LfvZFax27acAR+SbkJWvZkpGPr187qQcpLAutgIUYa42Qr"
"AF5THhbvxoX05cRBcjq4m+LYIHrXHvzpc33+KIPuNyCdn7Pcp+-YI9lJpMRheXyWXoYzyu+0VaBRDsHcxm+geQyysGc7sqm5HwKG5EaG0g4AIL8PP8LJFO1hD6QPN-b5NFuapREQvIwpA4r1bYGExM"
"6xteJdGSlpd+HTsyV+ukyCuv-BjpvSgr4zv97s4Lfx+986CoZIEg42ClbyivZ8YCXcjZMT+FfLZqi7Wi7oR3O8yM8x7kM5bp2Ophb2Ll+G6kOB6Pj5GSsjkf2egKR+ik7X0NvOIfQ5mAupbWSL7LnE"
"kJ-bkrNeVu8HY00jKyUGM28qvVtplXe9TCjryEf+LgBuzTiGwo0stl1uNWo-u2MRYw8CidQbqUyrDz+dvX1XOFVWfwC2th83S-MiwkFZhGVYfXfA8ThuhuNuyCpQLv+piRKOQoq0mm8fjYEjz4evc+"
"J3WnyNuC4MPlzWq39Kmn7Y7P78X7l96WY07-pX8ZE2p2GQ-ayJ3MuezZMMFZt08qXTQguHY2diM6nwMkySvepfA4OpgPNxJE54-ejXRUASpdWaHB-DsmRcWwk5iQg0+sMT9JJzS4Oki+N297z8n24N"
"l6waKW8Pr0ZayNQEfLOevr0-b9XH3vekMaUvNBdF3rvrxwL0rChuY-d7ePosnvypwr2vxI7Q4HRtpvocvQVi478isZU9eVIT9ICuiFuE1cOjn5DK7mM6vszifGW8Z2PR6latzD7DVoUnS9P5md-Wvw"
"shhVSi783gvhffxHOijw0ifqwHHpR7HXQ2Zduvz6jGzu1EKVW5wGxm5Vf2YLds6bcwcfKx7Nd2JzoVGBTZ8Jqb8NvRbRmm9CQSs+foXGXgvgYc2va1shC4869QShLelBX4E96vbTUQb+n+j+zQnc6t"
"69xi2kpyfbgoqRyJ80HCNpumkunG-JqlLGD7a8N8ISm+tOz6Q2srjwySfLW9Ns6cu098NeFtQy7Qwq9jx6Z9uutNtz4T2aSUwPhr2Ss+vPOjcArgmGvO+1e2O0ur8OfG+2x0pPbjDVcuTb0pCqBwSu"
"3Mii+RrVBx7QKMqlHDnu+PBZbcLw4wOu-TeHDPphQZ5Wy03ZgLgnHbt2PC2u66HlGZb04E3TUJW36c1rybskNnyKMukX4Q6c724m77v0aOvPj12214Yy0MjsMeeI1TLj1y7RvBCz24B0hlrtNb2wfn"
"111hyFOHSiZX48Z5Hhnjy4aV5XwvyS23aJJflDtlyKK9eLbccTtxtfC9MOVd31nAC5l1Mnx7b248wwyzXoMlzty16B0wHES4b5bpxy5aGpckeE8umt6KPDGvPswbE8rx0569J5WDknS0N7vnj1bUKR"
"4Ch9KcezgRUjz4dpDhzpYO2vDt255XHAMrGA352ifI4lvjvz4n15XiXap5FQNMEXC3aGuXbp0TXXtWo1oqdtW7cei13aiw6b8eETz6nnAm0427ddi07dEy65nNep9luKbcp1jbexVytntK0eV7vXKu"
"lsb9J74h04PG+UH52nnx4uMOfJlz4Ydtt8LyhmqPlCIZdtBvlp2xuwy6KfTPK2HLbFn4SwR5ajGJcAhAdRVxTemC9NI9a4HOPWL7csF7QvpHbPe+DUicuh4KkyPLTlymawj05lDlpy2ny4TOByrvsm"
"ky1lGkqS05acIdDVLrphY6no0dVoZ6vz5aM0NtqRvz4YcArkU+RcQkQ8iyKzY0ylz49UPqRT0Aui41hSb01Q5zwtPgraXvY89U6RbbgJ27ZY76tvHOeuWW1+KYcd6M2AaU0Phnyv25XHN6dMx22zx2"
"49MdunItuBvvwuSUbqU5zSFtn411bHkGTYkXC+Z8l6dmJEQZZo6+RWZeIe-AvC9zoIy-TZ8njZNY98-ymsawWHcq8lQIvHq+pKicdAyIIrJouBfymKsukWfJz83gWf0uPAxop70a0UA9b7pM-v9YZ1"
"IpMxXdijKOtrl5APzbXFyePFIpYLKJxK+B-oUH0sX8Cl9CmQc1oNvMdCE48Nu8xqqXEzQDzfKfD+va4ArSUtQsU724yvD+V8rhMNy8tR8uM+fp80Eg0R3ZT8SxSj-0r0Vi2cVZvQMlB8VycjiO7TiG"
"qSNC8E+ATXH9nacWDowEN-h8Cff83+TEUWN-0+qp9xp6mHa5RyVkPM5vTrprs9Hg+E04DC78P38noaHeh7UcYszSswkjc6yiwKnoGdcTSyYpIJOR0G1mNmgZu23jfg5k7Yl+fzPS6DC4+e5uTzOEpI"
"rvcPhiufuHvgc3Kmz-ncXEbhFqE5-tR2xFe3t9YlxrXgwV1g1vJAmN-4MkXjI9obzaF1MQ-JhYo0GVhyzQzWYKIGwerhsmgWYjyrCiQlsoUyInXpN7wdPloYojph0Hl+l8ntdQXlKNWjztjkOnNHrX"
"dNTBsuVyaYQehIBSZZ8H+dkfA9Pfo0wvuWGhUm+F3-JpXRLWvRZUDz4SKS+zmfBgYr0MO+J00zryr2rUwfL+DjoIDoq1CvnVzs9ZsShvzI2VjxEJ8Kx5svfU5cLkXIpadZXKqQpbiLtZOM2FPHtcfL"
"4+HeZCtYa4FC2XjUQUWc9D0-A+D69TMVrHgsShx3C8LidXMKsiRrKlzuszu3KFYl6-d6V9gpjGkNH5cbmfg4qv4fV7lUscbPj0ytvoQxLMxcLetZ8+woI6LoR5hzCnJZGFwFMOGSqNpwbPhILIhZKi"
"BJKLL6SVw8fJ51YygtPhgdGQ0dLiwY-jlZKmv+z5L8D+ZpsHjJZmpRVezj8TFTuGHU6cb+XWJcjesYlf6uc29VLy-L73C5-IZEeUhR+5jbFvvVXLxyMXhT-VzYmb86V93CiWva1Z2uxmf7kq+UZ8KM"
"oyYQNnMjC-RuvZ1foTE5iY-xuTd0ozoV1ik1KYDKdyOxkb4Vq2K7F+YpoLMsNZbWoJ+GDw6LrR8-4v1-IqIKFyggDwQu3iw0cgsAZ2LVPub4vyOpZNeP8vtS26w2Tf8H7VLf-p56F8Kb92LyNRufcj"
"CqvJujq-a+Dl4fA6Uq+LwPJyF9v2kbL9OWkMks4szNuPSt9kzooCfPA4PKfHz2F1LmJBl0Jp9FG3Jtb8bzNmWZadOOl93Cdzb0nF3l3Mp7+vTn09ELO5DP48Zm5fAw3sWsSEi7SzPm85+VgVo+Qq6U"
"87kb1dKp+VyZYQTTXtKlhdj3ONt-wfm6uX3+He4m89-7MFerbsZpQAkNI8QjK52Y7WF5fkMZryfqe1mydRnRXhwGrbSG3+TPjhG3xJ4U5zflx1pjhiPPHievRbSqRzy4c8pdK67a9SXPsyDEYQ4PHH"
"jLnloYZcyM+eTdKpuudsh5FgXPlxz12l16TzIeGGO945GeletNdA69cxjz26dN3vm+lqlyjzHE8p66Q11O+PPDLhh021AtNm4QzbjBw4cuuS6S1c+GsezcS04cmE4s2XbLg72zxDLd8m58RN+vLQc6"
"DTpwaVKAueMZm3TdduHJE22221y5Ja3I8s4bGOU14HWFJZz5Uj2vYaSymjbXyjPpr02rHqc8+rl1vlek8N7W7RqZ8gz4ZIM5Byyrz69lyF9ukK77mnJrdO2EsMc9Q5YbZ7w4ZV5y6c59Ijp0ycG4cH"
"w1LhLUdOcteNw4DUMO0x0eVtsY1hLJQnjLLflpbVeWcU5YUaG23TbV+UVwbYcuCxpjLpBeTTfHRN4c+2Ouw7NYNIR7Qx7bhhuHVplfFbcR34vy5UMATSWfQ9OnVix4NxtbmWr0nbs0743Htrhyvz4V"
"6DmuqV7Ujjjztz3GRaca8eEItnpa+cM+U68+eOwatENh5B0vwuHSldwBnwUFVOeo8TJtYQe1er8LcCMNJdWXPom1uOFW5VW7YwxlqvARwssB4dsC7G+NJZPPPF+FA2TDllj1ctNOM+NsIPwCHHh20w"
"1z5Tq-alCTblNA21XLbDth1LpTR7ZnviWnMbJuWGOFOKpRE6xN9IhPlHLluK7Q1GMqcuPLeGXAe2Ot2Rb6Fz33nh0x58sBztMeMy6ZgvXq15a7apw4T4ckzy6QfNZxLI+mEElkWNjK5vlhphxnw3ln"
"KY9bVvftO3Eh44cNebbBx68micy5XXt2eHLt1pHjcoxuM9IZYdbYDhrsWXCbb26AG3GT9o81xxzw6a1z2Cg6x3bO-G94YBdefGm2DXgEuJHHHcthpXpp15cOe2XTKXC-anXYYUPXI9J72465hxiPPn"
"u5HwbovO2makNevaXFCzWsodGe+wiQ5X7H2Lhz65a8XlfrfG8ob7rWiRa2HOGL7txvu2-QTpwyPSmO-Pll1y33sPKuLpHXXa+LaVx2r0xl1waya9Gx2fDpuA1WudVy2MeVOzhjtx0Ukqyy7bZbZVwy"
"S+fOo576DHbhTXFotwz0CQhlSvLfS3PfpxoFe1AyyXN+CgBU10y7Zcljrx069uA8MeZthVaQnXhhh2s-HHkemvJuHPbc541oO+lsei6TF8g5WfYerdjl0wTh1btlGXPj2zNO1Q10rpy4Nvjx3k5b6F"
"PCFNenHlouSnzzSh889SU9OnLkN5cnXDiXVNuNKpPLlpht05hxhvoY6cuDduG1I34ZdJDTB4cNm0y49OTlDJN4048+XFd0zUM7cJa1vzVC36ddZ6Ty0z6aFwbnzkyW49J2d6P14tvpXlbJ7wu19Ihf"
"ZMj014X45LyvXtjbpQ+I1w69R49OfC8AflWueoZVvOCx203rCW4w6YW6bD2aHZQiJXx4Ya9I1npx24Rt2ar2nlhQOvO-LKmU+W+NtiriD4OWsT6RyvyLqYFbpbTHSHGExeATj2rbSm9deK7RxIek6R"
"2jk8+WKQwtvyvA8d7jTXGhdRgyQbpLPlXjPiHHiGa32hkWfJ+Ux1vy3fU+WCXx6Jz7Pr0Nsu1oWXha+cuR8h5HgufbEaPLSrngk8j4o-GOsB6xzPY+OYbBxi48B605I2vOgHyyLpeXHhLtQFII69E4"
"PemSNjQnWu3Ughjfnp0bnKHLnDhG+RFJSqmfFnzxzsFceGu3OF3yfihMkUrLlvhUXhvphxSdb7w0XbPTGz0delct12v15DTfRx6ZzSaiC57RzlpxntW88r4JwI0wcelCThwalz7Byvn1GHDWWuXDDh"
"bPrjeUOHapn2Oj6wJe1Yw4JbEJ7WDk+esp3wWiYtML5bTq0cdQ24BHUK0pPV0nwhuWKnrxCI1PrYxmgaJ15cjZ9Ljpijjv1xprSGhFm3PLTlzggS7LnljeHGukbLnbLjx7cu1Ry4BvKkt+WXFUy7Zv"
"nDtpLTiG9avyWs16UTDVTx679OxadU67kKy433vIcOE6hzpbg4Xm2CpsPXFjtlxk2ibz68aUaVuPNpXhxt2lTmJ46nDXlw4u+deMaBx4dsJ5ceyQr1xCHHZ25jyaTBxu7VvHaU3k3COcWhKGLM+0cH"
"hgMMOXLhGD5ZVzrwwdFHjDsOvbqkTwzes9U6SHe4bWptTiEr9U34znC+izHrx2x5JWPIF48cO23TbXtyzhxfDkQ7yy0JO3QhlzbTC3DrocZ69uPFL3qvTLlXlpx6g0N+EO3Y4rVWHbW4cueXDhOvCn"
"E+eN6Z4UtsNtQx7KFlx7a6ElT4BQPHNIeuiGiZlEdFEsjWQPnI+ty4K2RJpusgQO6Z5yQKFGQjpZLUnY56YguUwxKKUFmNTHHcgr2UVnOcpJKULtZNINTIpkjkLWFsk9NNKwwCXGet0s1cstiZqhoV"
"bXEuR9IUQPotVTYieU0k8k7yyW0wSzTznYJ8oSurqfNQZ7lw2VVzUSUPttROiMUl1aSuiTXHbNc6RA7qltqqAM7Ko4lXUMphVZIxkkb47H1XRUoVcFh0NgVNRSaalh56LrjMPHChzKI4HMjsrHIaZU"
"0wGRhqZYCwJYSXTzTwTLrShNlzaq640hAFDXLLGckoxicBByVVKtbYyYslVEd0p6ZkQJjupkSsUtC4YFDBTTAo1cVDnMdNSi5Z2zIulUiUMNS4rX1QhZQqZNDYqaZ7pxTWKtMylcs8iJVyQxJgrlij"
"ctA4pqHKcMbYYZro2S0orGC5rZyTVzsYmWMTXTlCZyCPXS+iQXNYIt0hYWnGH6JNTPDgVTk0ZCJyWVpDenvioYUKM2U6KVMMzg+MMdTAVzDwtAVwjQR3C3DAJK4LL0L3NtiKyF8UFpNfICcGVqCiCV"
"BoQUiAFka85MHMg5EMJi8T9xxDL9oRg6ISLm9xwNbheM9jQMOce4zEOa4Y7C3P92NaLIKfBpIRtxKV09sj9TBVcHZ5rRbg1P2JC1Cw9RVjN0G21dXU-l7xvrBhZlml2qXGYFY4CemcmNVQfLOWvyjF"
"reTXdAUyEZAhE2q5tRSWn5HMF+Ss7mvsAynaXO0CIo+GgqcSTjm+IuVe99Mg2wqbTCnipbfq7sgOuApUa0SP9lUBIqL+RxENM4ze1RmpM7EZpGTZntgAfvFKrChWBy9KG7jSdcChugTkqACkvQizCC"
"6Qi5KVRojcRIccDKwguKeCgwYorB8Nt0FjggFIQc4tkus8ngJhDXaZoAilsOUjAaARRSHhtwMSaBmju8EkdExa-7LQgLldCGE8kCJdCkNKC4rYoX1MIckEvX6aaQwTR5vYhedXGulqk+DyOxo6HH7C"
"7HTlzmTiq8v1NdZmpMQqEALgGdHSZj3YSu8jdCfcUfaEIVh0lN9Du1Df02ywfyVxLsv2vZoVdViQLJO4E2ACcsMynezReTT0R2eQ4y9KOZoUrsaSpSmf9PlXH-o7ligmRA8D6+TFODDdvaD-I63IZS"
"SGhelXATa87oYZt7ETrz4Vm0VhBck6iQPkmeDVNoSjzM9Eg1r1OZyB+uKAQggroMLOAOqud96IkpCCflp7z3B5PL-AyMrBy7Oz9pMLHtoYVJg81JjRE9zo8hNVIAbB-O9x3VBwGpsBhAlvVU8tjTjG"
"Iya5zNjuo08KiwJE0SDEqOFtuW43fUyzCd-e8ogkKFDAdlD8CRZNOsB8bFGeGtEUrKFV3BBPdNDTTCVh1MlJloGOFW6jT0KslhXjWJabZU4BbK1VwE9oigDFp3dW3IAuOJTdK9VhWFweELxbMao2q4"
"+nDBvx3dYsYlExNiENMhgFMMI22XC625qLNGYvsNj8ZwCoKhmkvvN0qmtDzRQ6NChLIAYLsgexSl4PPUJfBEmQDcBkD2slYpUTmsogIRPyjY6gCQ-ZYLGFcporzE04AFCSwmsEdaja6RRNQ66baffA"
"xQhCFN6OQqdbiCqEJRDThWzrhIbU9qhIckhyAX3EgURk9t1TeZDPcrtNHypnDA-mdNUEWMUk17gF36zuB7jdLoSJWgA1LoapR+SppEe+dy+zRs0CZWTHKMiKzUaQiqDMXCdZoKbLsdUB3N4jFbSnNM"
"0RmdXYEbHQOXvEkL0dkqi8Jqj8hTLVWDe8XoRARFEIZNlqxSBSJ96bVKj3fMneOwqyCTBbkIQebFhIFHZODypnOwmH5vLJbzcxXpiCzyBlaME1fAb1PWsoG4zbLnvM3FTCgrPE5YMnRxC2w1tcjHN-"
"m64bWebHWeGsZMopmZmfRbMGt3rZ9rdzGiqt+18kBZ7ZggSHnJU7O9Ps0L94Z+qDC4hy+7m1tk1TeQKvbzkqmyBDIEgWugraLJNQTnqIhEXzo2Kr+oUoxNsScQukwOOOw5FwpkVS6BR4-pKkU5XZUo"
"mI5YmYyfcTk8nJcZSj8YUTCe0x4RkF0jbUovQHxd-nZ0zEh1IdlN1pyHUyeyJbBGlbbzd0lc5CyxJGNGDT6CrMgxyux1QN4UEDEjIpaSjQMNsKsr40AClOHJLeEsf6uqjOztQW7yUdXIPBeDOLVLEu"
"AOwgPIRHH77Dy+FPZMVIBdMx4U8n4SgqxvcaeoVI5zYhO62-x6gRQ8hjpSbbotEBMZyGHG4DWo9p2RhLKIZgAgjzoQS1dM8MM1COe8VCiYH-G4vhTUysvPi0elCzWiScwOjvDx3Xx+k47vcGySUhhd"
"9q-B6gv6Oz+HhJ-jL1KkxoOrw4zX7KRNTfpwONH-Sm8sD-SI6Tv3GjoPJoQ1RtsrQGPpSSj-V+tZfC3Su3UcXTyuWs-r-7uRyZf2tawzt1q-UzjzoKr8+kXIvs8QDOW2qSNhXp4+slb6raQ0KPXidr"
"6VljEPLBjWcxUBkypD-J9lmj5zZ8JV1wXpkY8maiCvYY0ibxxJaab+tM+np8KvgoWa5M81nODkT1kgjttGPTOx34RblZHqTbCwex6tQXacJZW7un84R2GE18l+H1vb4nGs8iVxVB+U6-UoiP4cnCIX"
"GecLuLpSgWChlieUocuBMY0WOqCJzcmdWldTFiAr9SBxx5YOTgGBuchgxwN0FeeyG+jnVzJyDBleYk+iH9tw9HGEcnd5QIVZpiJ1x0Jqir0gYXBsghwdNi2izbA5-jWgy2snVLLqD4fkpIBy0ewF4p"
"DdGoJZWp9LUJKEHlPTI24Qyjr+2omBtowNIhq6D8WFnGB13MozSCgQF0sG8jmC0ml0xptbVo8qJtJqIHhOLoY6h18kuLUJEj0qLioiG5tP2acgEPiZMIP0BXAIUgM4Gjk1U18rEU6Po6hq2m6Yn57L"
"9ndoTNxkhjyJGzjIaYTxZoCcTQzleStegk910XDL3HwJJJ28GgjJv6y3EL8NAkork5N21AX73EULPCYrz8kiT8-q3GCIGVO9bf0vp9UOyjkf1-zd53YDi-C626a76GCvkiYIQw9Zwsd4NPfS3OURnw"
"bmKgYaI15nx7QHhPnSPvK2iJcNT3Xgq-cVAXPT234zN5lMu-tdPifsTcMibhNxATLTwR9MXB9njYNnXbKmVtNNxei1vQweVskgLBBjPmcprUcM5h+0oUfhXNdSzMGIPh6qoIRnwMtPI7uX2sn86FPl"
"GTsExB0E57i70OEQVEvBiN9BRocyxIBffgNSzlacqN+FoM1Los1a-eI0yPZQrCDfTP+oHQQbfdajUuoj57chMh0AFhmrdxB2mUd42QAqFVh8jgbLotEqz0-yz327A5EuDBQTBdY+MCnCQBoyJZVmLP"
"8HMGlLkOqI0I+NomXNwPb0B7NtukizkZTxKgAeTbGFhj9VCnziiv-oiwnA3qILOcqwYnlg6GOUc62waQUV5PfzEmGaeJnMTNgmP53+Rq2MDIxMLCDwBnDImNaoruq0iAJqo7IKdZTQyENCyIGfJZ2e"
"o1cxObk5DQRukVvKssSbJPQuhQxmbrqg88CShLFke7ZoBAT-I6F2-2b3-weBe5nRijZVcHv5l9KznZEB9rChxYnMm-5kWURHNtyLxhIovdSI8olR0Z7TCIFCWATkKiZhbx4ujEqdubUWB8xRtCwgEX"
"SEqm+rZNpPNpY96zBzCv4aPWiQaYoe9Wykg3dV7KV2Z+E6UR93WKJjlWv117JFFRE3TZ6BSoCVwdw903EIgtQ+SD4BPRCM6jZheVVUgxpA0SlICVC6MaADcLhpRQJgpSqmA6Xu+M0Z+aAfoWEof0dM"
"oHHs2R+F+SvlWJyRPlpHzHl58eKgZ9xh5K1Uuz8el3eHwWjAzi13hmiA3gPiwc4d0kD3gEzPMP9uOvXPO5P-Ru3X+nwOb8TIsUX3O4HHQT5XDHG3uYzawetrrQFodbTdf6+GZIDbglM3uFOmTHYvg4"
"9y3iLHGGD3Gn6ypsqJF7fvoZVVbyP8biWnFgTzmeL+2LWsKs8CG0cU0d8GPjAhVRvPg-NLb6K2DIQj+rBxvEhoiQJlYXPZXg-5VsjhePlf8HYEoxhriZqg4V2YdFQrsLbH4mDIL4OGlC3C9jEisGbk"
"4BmLwqZfEWKqWhKMCE6WflH4b1pNlcT7ZsE4vBjcFZezR20xyE4MjLcImquKaJwKYcjaaS54pDkYN-Q8ohtyyeQ4TX0f+n-vSwdHfNkCQDWeLOhqevXdHqQqxQLjJLaxf9S7tLiM-y7pXDzOYqgvf9"
"8GEEluhPY-S5jg4fSWEOoEVcLyiXftXGjMGGfdl6IsFrpJuYt76yF8jEV21sh0xnILTxkRrA6DAG-8jRptowNx+6L-wJuSkCxYYB+lbBH6SCBEsBuiPtKUU8RM04i9WP5Hg6KsfeGT5LUxsGkzDfl6"
"meckYY0pT-5X2DspV06A5RZdKhwYSLkmB1tG2G4OMuj93gwmdatRxSBcJVByb-wbiha56Zj01M5vsEAxexTcimjIGV-wfsU52ubVa9KHJZYM1QinURh+W0O1HDYvK3vj5DH6Q3jJV47KRHAnbOsSZi"
"QA9ZjggDNFFKXjhufqnwfAHODEUChdYd3IznUpmZC4dYawptIlswZBDba05fz2HPQJMB+b-l9BBkyr2cEhDd7lam+MGRUW5YH8SaQGweSu6Rsj7HioKW8Hm4X+vNwHr-9jxAn5ISvGxnkQzrmTj1mq"
"WXIy4UL2kFPGEd5BNlhaAZaTRpH-1oMeDSrZo1UWJ7zuVRaA+E8fAX6KmSkrGVL93fJ3J7NM6abQYmehHaxsq1Ol7eQVJHZqcQumgSM8XBD4ONll2R78Zxs1QVMss-H2KXED1BnUNIKfFH6KIEN-BM"
"KMggp6B6EadFXFSVirhtynZxsuIO6GFcRpn5x8nhkqL9RyqAWXivBgZcC0TXiN1lxa2UBSjQxT5RXgUZfi+ZiNCpaFRACrhUZTMpRFsUJhGll6nyMJGFH5Bfb+hgoj-wtvqwUTQjtnkpBRFcH4-v0C"
"CgMsw02EF9VjtewWdEu4bC-TO+HOUNqGcBMlLtMveApZoU4DJphDxrB+EUoAnsam74WGrGUpMajbzcchXsPRxoRXOFbzYjivmHtCy8WXaKisBxAaDI3IqNrMTj0XY5K753Okmab9MUjHtR6UCeAr4h"
"Kz2hrCnDm9xONzOClZ2JMtjbhyW8DR5wKPvM4DizAeVEwmZcPsLJkRKiNsiR4AuSkYMtWZ8FKoT-U80P-dilEvvmyLMXk+tsp7zsJfF0YOqzroliCa6lgqgvYFjyIoFNSC0Ap2odGTjECDiV6KaZiF"
"Ykzsg3QDj7DvcWg+dWY9GXwi6-ZSmHtD0sMza5PHRb4FbaEiAQGjHJi6JR+MkfwbGipikQuW2jPz9T9Fu34cRQz0XoEY4lEA7oskiYGLnIbASu8hsBSzV7R+tp75sZmKOZxpyKLEzFSNvJAq43qRun"
"6Mc7Pi8dUYy4ZotzDM1P5YsOWKImRmtOMmtnH9dc8fwRS7bB-5mrNRPiwfjVlGctKLg5hVwcIEBiBs2PLItSqBIUxUyyBEc5BdYHawsGqjDyVJCs2V3ObYRGDbmuMFqACZaOirrNp0j-SAmSOWExFN"
"iKsreDGSKiRu7gHMtB2AMYmYperoh4cQAg7dON0GB-2gJhE72GGeT0evNFrNIpZMYo8GLhYIszUztTnYmGDS6ciCygKSX37BkDc6NdGHI25ZrCERsA3GXjsOxALCJ-dimA0gJjVhKHKhjD9-JBKMz6"
"3MkKWGbhlRAg0lnVAWRVa1AZ3z+nQkxSNIIvZkS8gZa1hWi88fnJ85sEHjFhiOopXWY27nGxR2B-Uv47DwoDHWA0Q8gWhKQuy0NBNlbA+VGxtvtZMQvMgxQSawFGht0+SztDuhz9oZCYGLJp1imKhC"
"EtKEiiRVM0QE7WLBgxOCUEa5R4e7FEmQPFxQ7CIpengVcTFkTkuHlUIkHZmlgZDpFP6QcbMZwgG9vAEv9sghITvskKIvkjLAnrMkYl+SLg9C0FwbYZiz8hULz8-OSwgQ0lIuKW2o4IqVCQvgQIo0wa"
"kvhjcsGP-T1pxyOQjhmx04f+C3MJB+qVKyUix5AFRIDPsTn4CZ7LJX-1m3r+LGggXRIUYMtcjTwIFyQSCX5eEFaJ8GWp4be1LNspuwOeKy3k00iFq1DQExov--+AAUihqZUos+1UqIvuixMdo2L+QL"
"dKtJxxl18sJdg3+eLrwFYJ8ArErTgIXP0RJDnB9eSu5oT---w4WTjDSqKkcSfTuVjOxMlf88sR0mqpmuBBH-wqkY8Ij+pAPFz0v5tWySbqjF5F+BZGCtQGfFAUZaJBiXYR3BRl54E8vVlq5dmq7qpz"
"4XxSy7pC20J+Spl88-rVNLRe2KegOpIoftj+a5B-3RJVcHtcM5AWAZH84YKUqb7itCqUt7KeNw5+E1KSTGnZ8ldRSYkfJ5KgWhE4EpHKi38F7x1ONE-9vARRnze0IAl--6I+P4YdGdFOvlwqCbd3wg"
"gMSCi-z-w5Rf+5nWA7WMrz7Dhcb-wXe+xGMRxEZYdWAMTdL--JQq-5s67kbmDYHx4enYPH1j8QGsMFs0oXLVhQOfk+h4LKdsf9fBxcCGt-82NFEOKMS8ubAboe7xUYRXG3P5r2F8NSdsWWlLllXK-W"
"txDEFNqHYVDKCCdUmaw5NvBbEMxL-hiStnorQDq7fhTYuHF99L90mTNbdAQFK--8de8GSB-4p+MbgEx0n2StIxTwxUMkciWqwiiXJibDehu-uIsacLdoSPtt8icBhJxOTUyKv6bGFkWjKAKyMik0Of"
"--9dOfWwHtGOJKouHf94yXHQu-pW4n4f--w+-LhaE2fkNh4Mo1MenmUIJQxc8eQfl4KHVV6oeSRpYAgWZUzEkIscHhqfOseMNBXdV9lfEmx8gM1v--++5ewLRwUmgyD5Ki8PpjpaLPB0OB8bRixOdG"
"zHB7qUbquJVa21--nxuWoMgJEfYis9SBrRhayPgZ9QmgIgsLEtBcqSLiUhUPBTb+GR4qn48UsBkT1lToTXEUcUNlf164n-jwIqZn1oBIFaRogOqQYcMZ-+fmxiv9EtIQxAe5tMacYmTBoyZSCpWaEr"
"zvqdDlCrQp-getL3IX+-lHe+DAp5jwDcewmog0OSwNmtNt-RliYtq9drCnZMDASXrjmTLr6R0OkezgD6ZeSJpYY+SHbNObGSzBmkYQ4UyTOrQx8PBAS4ciaxgpQerBToHGRk+ncBCmlUlwW1ElX0nD"
"q0adYQqcEdUDxbB29T3SR9CT5fB17qDwyCZ-m5IZeTmWZh6kjGxDY6ySCcBWJpXzjJ4lHgwUYgGlR1UdOA-9GexMOAqxodh0M15UcFq5cR+1Xnf73-u5EmNmQm7XRDIqDgpk06Ulv0Rk05lGuxQLnB"
"oaMsg0wcWWnS+i-byRtUkZm8KTgii9EsrYmAPAl4nJDpTXIGAYkJj1wONBpbIqmZPEhwoJl3j4oFRy-ThQUQlJOR842zMQYGj9+ePiC30okMQFpixdi7NhxbGIHwYpIrmjLA09TExi3-EwhxzSr1OG"
"gXFKTXa80XRtQP9fHjSb2qlaSW-9OOin4ORTDsAoEiaV6TNH3TMqyXujLwtLvggo7YAeutMKepWwAgONnF+3Cy-TuMQMCeO+fqXB5wMT-P29fKKxkscxDrmFsVpf-Df338Qn8bhyiOEniXYKSHODid"
"achR+upfUl6mgMeTFYZxAv8pOlXL91ZH64oOKTyDy-BAmsr7NU71cHcdlIwPZ5vZexKhpRLo1vRFWYbgKP6WNgnUTWJJ6Yz+AMUejDa-wfaV8kL---AAL5n-ElZpHQOuVDIsfwD0h+VBCao30pJO0Y"
"SOKCFDyoSo8e2ErHXaydtk4n2miadz41G4O-T-n9PI---RnfRABpf-cpcjvH4EojdpzIXKyY2t5s2TsPZWVHI5B39DoRg8WHCkKIkLLgVP-+LwyMnThEUYUBINI9Aoguc1uOuQpS3gUKTpH-jsqQVN"
"Xl8r-0CZA+kJ2Ui7kMz-8USPo-z0kxtOMK0PF+GMPCN-6gu4oFnIeSU1IUl3mMMm888r--8sbG5yq1j4g5PCpwdyFQAsJ8WWQi+y1xJQhAVEUXVPQ-YLKu+pA8dQG0PHNeRyBciRZejTuNWWTSN2uS"
"uBX8gWKKljzNXiRl32GDDHzp7HtKYLzgmYFt6NE5JOP2ylOn8nuhmSNTC6---7aPKxf--fw8jJw-hZf9ifHChFsGzRejCDfvAHBZykgLXkOle2bKqHC+quGdN+noJIL-Babk1oJKEExOwd8Zu5Fus4"
"jUtjAetf8OXTyGi7CEh8N7QGsE5LDa1ZdIM+FBFA2RIMSLtcefrYpqt7TV4Bn-rHzagy+5nthuDJ2v-tnC-sjoEaCcqGv0lsQ65hCc4eLk4ooI+W7AMfBIh4VoWD0xfah7Yst0MmmPm4oEgmw4pgeA"
"SRWI2blPLlHcoKMX2HHlMtulNZl1YxeNENLSA4ZEiVKtlMGCgha7wF5PrR0R4pEz--g-Jw---GDeE+KPkBRFnOqnNBiFeJLlSQYhuceahYV3WD4WIVHMYwMhVWlippwsMVcUU48MimMtoimDKflhzo"
"JDQccKt-4I2WcL-tkBDHhnLXLQj42NCfdqVYp7uAODJObzzcQGE0KEMIpQHGEhnlfFhD2GdNMF4mgaRNGNQoBNukogIXGvMSiXxyjKE21ph2rJYVK2OQCwDyb0oFCJhFrBGkXkYIfBXEmnSUWKeyU2"
"nAATvjwDdUSLorlf--4ABXbcGcWQCjNerQ1MykCXF-4K6s8CO+KMguL+QhVhDme9MhpyVLdIJVssBSJuygSgloXqrgntlAEy1U1KZs2OfeQpylq6Qy8fs7TDffFTyjh1i+PY1SJHrlVcKNAvwk2HqX"
"9mosRBTfUukOSJTlx6p2YTrCT7VY0M4HK-F6tCqaCEOZdPpRdBAY-RCEveeJ6pBp71Z9903psuOQptRomu+xG6BHJGw-Bc1yJXDvEm0F1E3If--+AAXm+wyrDvHAovQ3QFBGI8ibpbZY78hqe0S9Nq"
"gZh9OT--XdE8EyE2yG4JdQT509+os5JJ6HGl4oGqQyDZRqyJ0VjhfXaFhfFW-+2K+XwIHjgyXlmx-LNyJB6XPn1bm-MKmWiikjwjsJLp4qQ+TLmLB1pjh-1oStSPs6-PkDpvmuGkjjMc+GPA6JBwu7"
"xf6pGDDwOWQoSr6IEo7IG58OUMZLiiPrigvwsVw+fYalKgx---8AAoVOrgMfw5w0MTLrtSEm8vT3RZ7D+CHIDZ30qkKAxwCZhmA+pP7k9mM4pQwy4U0CBD8RA5UWXPCn8H---AAKlAjzS37X--+AAW"
"WOmwVlpv1mlePyyRAzYhdd+eolPcPUlUBCo5irsSbNajGGYxyZsvB---PwYyMGb5tE+jZ5h0KQMkWA+DNgArIzatcCCgehDTFAmdVPWp4X--9NlhymgZohWwD0DhJiq4UsM-2487FwceHQO--+6Iy2"
"5LvwGyyWhGNXDJF6kP+mXK9H-dFQ06JWcNoKwi48n+2iCNBmlkGxDy3y1rRAFtKRh2IDNg7SpFU--8sWaZfTSxcAyQ-np83NytE9H-83u4zDn-b09AMscmTmQX4ipdQWgAou5N---mqBiWfXLlzkYH"
"l0eeHfKAMwZwYJYTE4NZQdW6goE7Ni4Ra4snGDgu8Ginj0XOQuBN0P4S0gMB8iMjCZPBK--+KmRlECwLKTemeivkNZPwgVRaI8Xww-CMm-VvzAybROclB-+zAMDnB6wxpYQq85YEhEsfyh52eBwdNY"
"I4clBOVFrk---4ABdom3wYO2w4JFT-wUBOHIgf-BdJd8kWpZb---gimf7JJt1vdh---4ABRKpTqIgds7HSmVKQH--FzoaSwyl0YJWKdIldt0+ieMOA+J8xEt+DmKTMjQXeqJ65cDsDP4gUYGdfYok0"
"nyIR0qCgiXVbcqw-Xvb9R7GZqlbtoqEHQGgyXC2Q1yXV8AIZlXOeHKD33L6o-TIKV9s8ByGDIP--+a+tpwLJBzMc9t1MWp9UcOLJq---4ABnemcMifrjBwISx8aoGcSDAryjpotwqxmcHknlwiw4pS"
"r7iOKKa3yADa666ZOIKF-utc3mLnADMVYuM7Iyuf-0wEf-P-+2Dyq1n7qyFlc5G2pYFQhPU4ox5I8YY9xxOEHPH6hEx9cs3W65MjghSrKsRtk1CzNExWI0Uuok3MGpVKiqSpwwMuCPlKBtD1ikQR-+"
"-E7Yp82eMTPHMNEw8BlcfskoFMBjRjxDhX9Fn--++cJNCTzs8WnEK3QSFZYVd1bMiMw0FjBEnTCWbo4EtZVvDhNzqWO3E---wACj2ZVGRS6WDIwKaUIBrfKPmBSTuBLTnQ7Bjo9wTCuB-kSA4wwboq"
"+jCiKwQpjBitdStJDmSVyM0T7J50EWGkLEqTGev-lijFkS7LvxR4EKJGSgCTGI3-7OUBb9dgUdTmwBCiqNhN3X8hqtDAxLX--BuqkAJPPNz4AsMj311bB6zWxQeeQs4REBTGl0UxDr4kqI4KukdFRm"
"TpXtFmQbEnm80dIdsmhn4gEpmy4aNgSgtowBqW2IfvANj2qgnBnR465WVUjImEH8ZjVHjglB8HRXMZSkNQX4TeWnCOyIk7--68G3D3dP---AAN-HW44toiK9jD0mH02U8O5gMuC1DAW49otVbXQNeZ"
"hrHCo4dg8UvLPxW42MvRqrDmGfIYJOmwFp-KFxJ7H-LOgjGKDpcgJSxYjRyz6gc7xii0ZYbJqt9zgoIFEHm+XTJyqcWEX1mi0NVilRPJaDPH+3OSkwg8HedeMMvE0rkycDjBMP1V6RyRIgx5yUoRRs"
"BM+ERLFnlqslIIwUAqsisPE5SiMw6KInBBUzBwBHJVRIcOPUVVf2mYkIE4U26LWpS5IRCZJs9ekaSeo2AaMPN--81uV-+F70QAp2JXtIXTTxqRQvOijwwmrdAI45QODGIaQY--0TootxRp0EyuTiNY"
"7IsBwQYfJyE9US4eDRBnCnto4IWJ-54UklrwQFxSYw2poACTXFNk+6pLbCDyQ8BsBkA7SJpWIJryc6VjoggBlf8ONLEkoHBogxE1VDhAZQg1HRACBeNIhuUzGQqTUyHCxgzm7xhrqQRqBVIRQKgnJR"
"VmDDhF8ddXbIOUIp9EAUPFIbZMiEUQIe6hi--82JJNAkAE65EAczGmTmwOHNHtiTW2zGXYfGPfgU3oxjKsVTyVoR5qoSsZpkqAPSUilxQzhyUSzza191ckYM6JuLDnVTFYaKJWK7EILXNRGAGbSIaG"
"SnLuwiWRFf8FVpgDxzG5JJMAWgkeFjyiD48EfCMNVXwv0wA0IcSKKxRT44iEb4Y1s1Bz+K7pyoh2WTPRSXzVWAIYEZHBZqmJAJRx0YjF04GGyAI0qCWWhDJMlv+LvHADzjUyQnS4CyJ3ZZrPVgA5dV"
"FvBNrTk2f-VDjduo7IdJDNv578ywa2EyVTtCRVDIIMU8JmywZJhqUwjQ30O+RHRyGEYHRKMXRpryHGljA3pohhkSMOFEkmqMmLyxAmpVBRM4XEZp4w8C3xbdGTyDS4B0tdNUwplmN0yeo64P-oimz6"
"kkjbBJWc4kcJeP7fNh3oJL4kk+aWSAsjAAQVLSihyvLAkRQq6P-8fHopHRC3QJrZsYvVmBTAYYcqtLjqSYxqkFivAhjzlDYx9lMFSpZkSRLabOnmIw---zaMXDHD8DLHHRfhAX2o0+vhxh0RroLpY9"
"QTTafESHUXSPP-VfwWRklMeQYXgix66GEIflgyUC1VFzqVcqqZNJfC8MaKzVDg6ONiwR4cbIItiKm3jiyyVGz6pcNtG7MrUljyuitLdRABi55S8HomglKGnGLgASWkwVezbxgf78GLUrrA1YoM4EfL"
"eYJ6PxQhJrttDSRJTg03WxI4iMxiPK0cxVr8iAhsgMRS81bHm08ei2qqVJuVRm-9VGioR--3wrQMFmbixnTzHaqWhkJllwc-2b6R0F1bdjpykG5YtEmYESIHdE0hVTG2w5tckKdBDo1BMlbGaRAFyy"
"wVUMYeCrq2gZAddT0QT6q3BISovgQlUzhFxEZoLYVBhksB1WqOjXCKRFohN6qKQeh---gAFln--+yq0NADCllCoRtWorFC25CJRnBO4ohsvmQR0FBIs8T--7JNn-4Cc--r+MnfI-rhl9-gDdWXPxcE"
"WdZykWZf--zwjarHBgdtU88tBXJMmwB6wB8lL6KcHFMTfKJRGbmONiAST0QYSMmCEg7ekGSjDGSDsOfKgEI4C7B3Js84I2dxQqYocm-E7zZDyEuexmgwVpuCQ6FMCeDgB07bv-9sOGiM-DG1ZIUJcN"
"vFdWXh1eGU4R9N6hEDUqg8MwGHQlhkgkoowKG2V25wEHN24uHgUb6mX24saUe7LvQI9-ii2WHbwIXVWIIr4MuQJjRxlhzqYZ0NsqUzDRhR47qdH-nroBjrAHR2z4pcwWX-VbJJpqqYstE+w-bH--Td"
"iXzq4hUdvSFLVYdAAHfCPeCUBe8huNesRTAKpiyOIXNjCvlw4LbgcXBYUMVdkFjQBA1oY0k1OFID31E14sUDogf-uwogAaMMw1JwYkwUxminSMOLcOPOFnjisoiAyyjhIZhkxE1YxqqOeGAEp--Gct"
"Eo22XlzoLqLqFIY8VQkBUOcZ905GKYXEg8hp1YyKj4rVVMyWlttx4zsARMYRV56kOcqsCBDOUKAqEMBjhgt5IzsEE6ycioD+uhQdAPH2fovciuj-h34ob4Aha9FSgvQlEx6RczTJIfVLbDAKuY76w9"
"qWp-TqHUiz4o2iK6mkMccGENfKAiwJJRCbwZpAcRdhKshcg4K9B98RKSi0WQY43BVe4hEFFq+LwQyhG4aGmqAEfVUZGINafcjt1S3IL0cAA0iC4wIeiCe1SfOx4NpjRrknQgs2K2ojMEUaSUHiqoFn"
"BKf-3UgCp990yI0CBiBIWFpYqcmZUbfBAwBXiRRG7gwwx8IuiRFVUqCJEMaw6curNrEji6ITlIOow0SU01KpQNAFP-okooPIBrJCSnniCgl4CcEqEegI0ueIeDiyChqD5n+2gFnGiSkvAlLlOlXDwD"
"mojc66mfjWJMHKmGgzbTFhyEwbiETJbJ8iHEILgokA0CJFlNBNIyy0e0SbnPJwRDQ2M5k+ceLUAvtGmqyakdNQw5w+q0caKcFIbhSBWAjZ571hNgIAcNTfOukCCGLkSBJgH-8-BjooBhRtqQ6aCjhw"
"5FVILQRpRoOA6wQKJCNViDuHC--75m2RgK5CSWtj2J10JadMVPNy1EMUutFFlkQn12S8FCV-58W6UK7AdHPYDoUhAbbjGCW7OfNPPBBnTT1gU9A95osiVDImWQVTy53+jaquDRwapyTQwUkhhoEws+"
"yeYkQ4PSuHjVQjmMJlSg4MAkcjKAJr9VVQIQWUaCGOkMQUtlvrbqBpCcXxSjSSUKck7MLkkn18Rn--89IxcNYIeSDCigXK2AmFdklvzZ8GG26qXqAjH0RmpU9UIyCzNXFzTB5AWK0HAYOw0R0ymXBW"
"TGVpNFFQ5KdjQEJo44tpbY93W3IhtatZDZCyhnlACPnEPh03f-5eniH08KIEFw5KOKGmHrXQFpuW4tuV+7kflm4YjhLfp-8oRD-PH5xUP--+Fvlgno+M-DLE++gcsF6gX8kKCjiy-17Q1DO3y3RRN5"
"YRK9-OmTTrz-1L4jaLRi9bPAhMns4QgEiMntJRLzxCBST-9NbvypBR53pj8um37v108A6C15nEgBxlWSfSGhap2TVy4PKf3wYY-4DcLush73cr4mDJBBB9qoaoJpiTV0+iQc+sVI-PSj9AslDe1gab"
"80IxrYU+ngfCmJsObhpp4fB+n--bw2s28IzkDFM21U-P9-Pm0dKrdqdJBKxwZ6C2Tnhht2a4Jv8AOM7w-tgmqiz49c9LEW504nn8MWi9BsBEqHiyqwtbMTE3Lww2jnPnqt0-r-piz9f--+AAWTz0r8"
"6f9UOwoF++jbAmFfGHGvOjk1iDGD64Dyct08vjp104AzJ1Nv5HmMPXvl6KdnzwnO2uw+R1Av5TDpBNDn7d+P959vdmYnC-yA5ccDPMOESrCywzNPFlgS1V2O6COesttdfJZZL93LLFgSKmDkozA---"
"3wPZS67OxgfdALO2XJeLHfuJrLmmnfV6pQ5Bw74tPDV0W5JgE85Vca21ZuLIZcni5qiz6maQJLE0T4L8+esMmG358WFID-+rTktqtw4ZpMGspEXVmBMjk+PslhxKIOVy-IRuLTbfVz9Q5CxAjEA74k"
"JujdBk3---02ncEsBuHioQqFmWZrqECwN0lpRC9owgnVfLdOkmz4tBiyoAdAMtEzmCCyIcJnxvZnSSaeSzgh5seOWgdmhIu1K8z-RhlhJXTSX4RAExhZ8YkIwFCz-+nVsz4lspmfAbEMyXf--8AAoO"
"RT+tn+FyVOJfP-pyRcvFYQSw5N1f8eKgGlH7NpG+FVX808dlCI3wwEYw+YVXnzp94S+NdRshq2GpBN71zp9F+FAPJ5bXNdyCpFBgWRCiny5FNGDkVMDPn5-EcDrPx+lpypOrfaRFDRXHZdptzEraEx"
"rALjliXJr58OpNzQYlxvo7g-Cvw3YHwyPbxROjhf--4ABTaX-LvGKDyhwMsthUWXliQGVVJaLR9Fl6Avi6b3goWQ2-BT2gRhQNNifdAX01P--8AAodtwxmG5latm+0XY6WclNld+yb0Ir28NkEJLKW"
"vFV20vIv--8JvG22avf--X6Syr08vDTjPmhjkPGKy30mol8a68R6eWrPJOPWT3oRdA+8sYRTY8fITijCjKaOX1iIDXpgXSSPY2ANiyFNS12guImXPE7e78Mv-8IeGRMkbFM3GA-tgx75psXA6+1usO"
"1M1OPJ3c5ZQvPJ4dfrUaMqp4dNmYkco0X6LdaMs8N+s8QfUVaIsHFg-8IzPcqL6zbecWL34fPUoQxQApmwSxTqNHm4jUEnvi0K-p0pDkkKc-ClefeeWkkPTs20p8qIiCdis5YPzeOL-8+8cARkwxx3"
"TZwuoH0IVH2MX3nx4hgyUXpvinR---gACq2Jtx7B1O6XwnHslHh5ogjpD56MePcgHBRD6dzFbPNTbWv2tHJtEkOvWl4sjP-8S4X9vnhhBNhTwJvsMCf2sDXMaLBNuNxiQeAYbxzs+aLXE4XF-lDnnV"
"Lo---wAC52wF0Y7pb7X5a-vMQcB8rTW4ki---pxKFx79uNnjBDc2Bl17EbbOj0vshJJIKdnTBcod+zHxq7lFBESOPnN8M+mLeEZi5ZQIyixBIceIHzbDkaKN+vFgh0pxqrCCCzjEAp+4OLJjBmY5Kb"
"I+qOzOBYuK4P-yXWNaCC0PwmigSRsiSYMVWHYmgIVnBcMpgIqzlDEHDAD0gjiIoBysgUnBOMPcHaZHIr4xke8akYAxCdOSBAqZhqdY4tQJlCWqiOmvQPpJNIW0ChSDoeRRmKDuEjySKxQ80JMssoh0"
"dQd0gkpjCoH--PQjzUBo9iiUWccYrTMgNLbR8h4yNBaIPMeRZpILUIf--DN7cqwZQx5xDtAbKUpcInknTFY9cVtxdKZFE+HDSdq57cUXMbbHzxCkdWw46ducg4ZX7Pg2UdOmOl8LMNo9oB0z4xfGfG"
"tsscOt24YZywW7Q4559crHWF9JbhnvOvbOkdwCl5ygF6vvhjukIHw4dePA8eE7Uz4dOPHtHCgdM8+kOHE0AOVuAZ135jyPWXOceGZZprDjHK-bk2YNBMq7dbD1F5j1mvGe8C5ZU3jppaxUkern0x7N"
"y4ZToW5Q6t0yfPpSvEehueOJaHlDDLnDZ+M2yh0jGemnPlAeWyZ8eeJR6IJ468O2d7kNqW5y1plLtVZYcsOVYHplSm-A6bkVhN+PKDddsoD0x0evS9el6pFQWo346ZFPVMjXjkDdOecuV4Vrnyx6zD"
"Q8kkNMsKScxrw5cx57cihcW4YdeOdi5vso7DCVS7TFU2zbhe22HMu3HluU+W3AVfoZbcOSAcOO9wNKi4caNPPWuLcOee3FUwv1V8uwZcF3vxxucM9V5a5U7E1cNJ01fghrvSg9NdF6XTKU1ucML9l4"
"Wwtw3htjxfknbLaA0jYY4cK169KFx13PaW2Qt2jzt125acrY9E55HbbpWN99NnqUQLbGtZ6Zj23SfbpSW9MJ8jz0x2vzz6nWLbLXhzj2Prn0hOfDQa49OWsy5dtcRptiHLBNErfrbjybsLZY7awOGr"
"8bcI6WNNEU15LlZ9ETnpR2seQX49KdZZyvvqZ8JcQyjJNJYTzz55ZdtMBy1HDGOmk9ue3KhXx5dBztlvAV2nPdccS5S3bXlvr1tzvq9mDTnS3bbVHHJBOwc5JvSfNc7rfILNxDmVQWzcoNvwGVZAvK"
"FNg2vpxMASXJp7llik5wPTPaorLtwlou8K152DrDiHDrxBx5ql9dOmvPflTjhl1y6aHfpiHRowLhsXDtDlK95tnvvY468YYU5FllpzLpBD69LaZUPEJ3xjxh0Trrpo3PCm3F+Q8XGNFjnvMsJadcpS"
"7dOZyG8uS9XfULh2ltI36oPJFuefSi4cYcz3Viy0K-YL3hrvUO1pFzyv05Qp2jhnng0SasmDQrvpXF89unOdGz6U5I+POOxEnW3EZbtnAO3XS+++0u2w4FGPUuHHrKk+d+uY10gp8ONMk16vz2nPLh"
"Ndh4Z8to64y26ym8d4jrpzQCY4GzQw2Elc6qpaJCRVwTNsfOW5EgWOgNTKuh4BQjRLY2McyqSVgtFTLPNM+qKdppJnVTWNZaBTLpEEldAdkyhHsdFVHZMNIboROeu11EcpqjsqGKycpIZyOHHHcA8l"
"Nz1EpXVROqlhJ4rAWwmAOuWUSKpgWreGqui17zGQ+WptEjIrGpritobHZJZCtVN1xyKW47GWJPE0LUimnjkqliLGA9dj5rrTAaxRRMJMCVZjhzrz1r2pl1d+GNj0z2ZsrRe22u2A1y47ShjapQ4a4n"
"lvhtvalJyw1xGeUeRz0x49Wtfii9T4YLnTLXfrCB9OnTO3A+uyWbKRkOWq4b68w7aZpza2DY6vhwoQ3psuYyMh563kipfYuNJc78qcrzQwIekdgDQ9JsLduGY9esNtU4vz7T4aA3XbhpgtobNMudst"
"8Z6zsDU2wynO+Z7HSVG6phKdeY67cDh21gz06Hnnr1ScJ7adKVLSM4dYn1TNL69qdMaDm7vyhq+60rSOuuG54YvyDXTte0eFgy2hl1RsMeHTpnTZZadrZnLW2+FM9H0iGdV5HPhPXeOVeI9ppds+OE"
"9itJEbjly7T40EGhrpx05b1zw0YuGs1l12144Ntzr2vyx5USLZwlFoljwnGGu+fW9FtCzzmO2fSGe21dK2nw7bdeWwW64jyHSHSS8VUtOY1Sxtmm+104VtcG89L5efq9Q4mO1X5xS4ldGVS7tpGMsV"
"nMFztznUPzNYqsjch2IHy0fo4rdZbCr4JVSCnOkqsfcXNN3Ko3Y68DyCX2KqVCwP8Ai8l0rgS0B5u9uZDQ20dZt1cJyKeJwNNMKYvj4VvdzDPice4jva7k8LR50+tn+cHY9yvFy4zH2mQ5Yz8Wv5Pk"
"PJ0JO5nrnLZ602E2y-Mc7j-jgB2vhp-GV6UCJ5Lnh8YW-2Fj0-awaVb1umMZ7P0NhFgX-BVUdh1l7OX7WvjDegyWVp3XMsdHwE8cpLXgNKSgYRUm5Pt5xjf40Yr54r75JeuoccL34iEUOFT4dCAOFW"
"1D41wpFCH41biGTTx+0oxbCdGS01rC08adI5L2fMcjVv3aY7hl-YDiUT46CEwe8feAZ1nqzs5SkcIouQIjnpWVfY0BIOZRFkN3i97Rv+Bz0PSMWVdbyZWUOEvQ1sPQtKXtAwzLrqdzd9itltrUq8YF"
"IITLJgbwnE7oJDu0zie+OO7-l8qAHd-uVYP5a2cXLYkZd9uSvMrWo0GlsMT+0ouRzHNX+rQb9pf6uWhPy9-oK93mC6LfSXYHr-sks9orZLw19iavjBHhA3HKV3trS9LXRyi8a6xAQ7pPXynFv+JL89"
"UncUL13U1+5Q7XgsXx8mbwejLWPZVCeni+B9rbGB3AWgWLsq2Rm-Cdg2k97FxUn7kOPiLnVNcQ3M4Xtb5b42LgU0q11EBDTgqHQhpANhiU8o7ieyEMY6LEJr3x+PzG3cWk-MUda+auqjk31MNLwtB6"
"se6+ji0zgkmvvNpvE6nqaotRG16BGQi+cRSn-WA8MfaOfi9ZXs6DD2+l185NBSELm8sstqB+txqAuBiqD4MnpmaydsM-mGe0za-tcOaazMZnZTFyvYXuCOOk4Tf+XI9lkTtFWVJ9wZWAsHadP+krTR"
"7ds3Ehtsjt9QwY0zKiwaK1Y8dfSriA2yRutGAHYmgf9vwGJumNSfjjATLsy7MPt-L5s3u9HM2hUmDjZje7mPgOry8aG1lfjSv8gbkG8JvtlWiON9ibaBMSs-dimSwM4rmdimvsLc+lXQ-l1i12DeMH"
"9NEklfSO9FYGuKx2JzXx4XAvuDjpUaidjdDAZjE31cdRdAEwoGlyacEbG5hnJVimp+tU7tRHxxnneThajq2sNhLdf29HsaVbgE0qjgb138fTC+rbceVd7D44lB4SN1tFWdGH2wSvqoSw1gUm0WKvHl"
"qIQuCtkVzlf4wlv21Fz5D6WQj8I08fRoE6gQ5n83zHFHZFlYnbzaMMsjAkuFvTMhx0+lnXkqLHuwfG0mJI5UlSXcfqvwqQQSI100OaRvRns9BwNM99qFx6YqZC11Awl42LTd5C2+sIEPncIkdkRmKj"
"GF3TtUGtqFkRK-gyMm078+q3WrFtZeYT8WB0KeHYF2GS3KtjbcA98VgETaJ1yq5xnoT5QKi6rwuDdq2Fn8PAR6cVEY8BQbdPyJDDwbPFlufvzOLm-w8aobZGTtpluKwFMW-4pcrBehVoo7M-xsgkdo"
"4eYlqCsbx2cyM-c4ikN0Zwtgk6o9mUnNs93rCHY2FCFchZfMAn07guoy7tDpDU1kuZwf2KEc1J5UVEI4R8cqGd24ohmGaFtnXYyyFhNMvz1mz74jYc6+Vn-EQwu+tKTXWUVuYtcxc1Whi5RyHq7QBg"
"VI3w6ukm6kG-DAYSKn7LeEIXi5mI1pnkqbS4nmIDMEDq4nngwSMEpzMkYNkpfPMmj4iX6-keLXj5vR06w0RKPfGeFmLvY+LaI0ziGcXx4bgYj1LFZhPIqUkdjy9Ih+3tvyMKTfYOEjfsVwYihz9vHg"
"b1p2W5IexIKKo6QnJ-5-heO-0FMzOZdf5XnczypOt3Lssu2rcAck4P4qqwaWmrI6faR40tgtzgEGC8q5N1y6TRAgiCCNRLNAdLNKoNFwiteN04WJwyWUalox7RsF9LKYuO2Qo+tT0XNulmqNcFcZ+C"
"a4Lm7S-7UDpn8hUmehJPh8JB4RPW6p+T7YoiYvvZR0DRymVDSNFx5sF36Y1Da29uoqwLaE8Z05VfQmoO4O9TJZDilOoXNd2t2sRidkQwN+CYesT5DmVMTEY7TKdUh1sW7qalgHB31NbUM0PSb9EqmU"
"-OeV5EQBTbq-5mrrW1bi6AX1OWUILvVOn6sQxkeIOxGs6V8YG+Z2ENESqwFxuC5nsMwZ6-ZdelzPA2paRsVZeOia0txxcBaANRy5DJrODfB9hi1PIxUBNvKUsBBY76f5qFH51BXHKwzyKGMyxXGx7A"
"xhFftQhkn1IWUX23fwc9PWXP4Xl9XNTTFJebO8Wu8V1yGjq9FWIoC9tgp3OFeNuIPnQWEMtM+2NTuRwdLOEp8hUtPB3Oigp-T52nSqXGbqYi0CH01FQiJIyn8SQh8iXOphfLkw+mj5FYOKZqCqChcD"
"NNA0CZ4zDxOpWZLkufP+-m5sbk9sZo2N0ra5mHtrSiD1naiuVAc0EnjPD8bdpvpw3GpsPzu-jrMHnOVLBjUSrt-70VzrSoIkPp9tWXXOxwSvDt+eyxEJiK0Pwut0LoTC3OuPPk6iIHT5wzjA5GQtDM"
"GsnYsLCaN6cbcnx9YpiNWjnEa-lyZU95l3j0vWtk+EqlfADwGqog0MHrIqEw5h2SQa3dSHW4aazWC1ld2tgI5iOy9IXlrJF2NnCNIiGK1kEduw1gAx8J5HFxN84OEf30H-FB6ultnEwvzHk-6N5zog"
"L0X5komb+dZBxrsHuKiR4hfSNp+Sq4IpWT-kceHJwZ2g82ldUTaaxjB0PbCil78xvT6zGRwZXAwUuLzEEyaICRbi7o-YI5jwLvWLdOLD1XIxpLY-D0UfYXTMLntwSjq0Bi8hsodj4pgQvU4nE9KyMT"
"Dq-eW+g5gXkLd4zBcXjc1E75ueQwMygrddjPJ+pgxWzm-3ubIh3H+4YtPz56gtZHC5DGON3ksZm5EjMNMDjV-k4Sjdf5DcFqfylqdxL2u2aoEaLwfkLXG-QxaanHTnVePpMemDG1wqygMl5mk6IyNg"
"shXBqAhOUonwZWnpnfF2c7DGPW4Ue0fHhD6zCDpyJ4roa1d4eHEtoKGwBgXW18godPsFPQTFRMafRuISOsNlOk9aorLyhLRKTs2QQ9HF1O909+UxmsS3WWlRiMI1gKrhMMyj-Aj2Z1hBDI+t8aL4oT"
"OgQRKZMft585LAcU-i7qE67a-NwM0-oCUb1oHQUHHwkz2rk5k5TF4We+f0ULo--eQGgY73Y38V1vY0dNO596GLDgykNo3N6055AHvtSeqfARrMySTzZ-ZdS2iSbnBru0H3-1Ls2HmuZw98wu-LcbW2"
"1XvMvCyQCrv6KJoGw5gYhSGVLWelsp+yBdvL7HK47Ce4SJtSB1RCosGVX0X4Wn3mNA1gdiQoKOXxcza5P+4xb+iPbEovi0rH15DHQkv6aVQj70RK9ANq9wPxUH1mCaFiU0Sa1IqjRlbP0MZBw3hrxq"
"Ox28PtcnHfSjq-O2e4VFjhvHVLC7Rh4x575zVWQDaRWZz3l1WskTNnGTJk14Sb5fBdi0bORzABGRmTdgDU9rz3WpuCqfiZ35R7FVP8yohRK1tMJTcj7MDkYGtUTp0CL2efrUoHEZzS-F2HBqaawyj2"
"ShnUsL3Thr9oOqJ-vMcThAh+ji0nRQdlUzQLf8Lyuip4QxytZYSpoC-S3Giu89BGiQwYobs7Sx+EYzgok5JMsDfZ1dATMFNqsFF84AeisJrVWWsG8O7KD+SqGCpPRxVIJ5uTu5Wdpr-EytrzmcSf+D"
"dWxwLj7NpIVPC81fDMzXBlCnKQqqsmIdvHoYPYK5SzEzLemyNqh2epHe51YpGtzJifSM2f0LermXton8IRwlg2jsADBeng4MHDPqeHvwXs66S1ioxNtUyO+i6RXnSTtnJBCGiKUNLt47YLI1PPM1j3"
"KaBBG01iZjefVHBSrIg8Hv9KiihMa4YHv5URz1E6ohHVrWxQZJ82Up0rwUMwtBIlY6m8DFzKJvit-nTcTjOlAtNDYcWPXHPEyyobEvAaNGpkh-32E4QiAh95LCk9rhAoJiyB5KuGBsxgoSzV6CiBos"
"Ir2kCKWdjATVnxTmMNfOQcGmauE512qDQo9s0zELWP93cWZ-FWKp5GXlO3rPRBJTICpRhNyZ3GhrYkahdpMN77Vgxni53q7C5wml6ulKBBhW3TBTGMJsDHKQ1MGmqrGKaj1t7CojgdQ2jwcoZB8BWv"
"shPpXuscwek0IkZfDWlxOSEXmfhe6ycRQ-nXnuSGzM-hzhSEtntqtxsmv5EXqhk-gyYMk+oHYnmcrttbWRaPgSmQ7eFlAz-4+8zVdhNzulQxmqCS6WjLaA4Vsf10JViuClQeJofQK8DjrTcNsMXFeT"
"s7we7WcoW-Wu6plY0MRfcBmsKatzoODOfrwB0X8z2ldOZCXqsAyJAS2whtLWIaL89i4GHPrqhamxuvV2-+RN6SYfhR0bN5dkymU0HDoJlSe7GlDWUWEz3B5aFy89eVgEky-0Lf+SxyIGWdvo6PTFFN"
"X405KpZSqjKHwDoFg+1STTiuzVtBFvHtctUdylh8Y2dfAsdTROScvBEvDIlwhO4JEIhEfC9Imb4DZ0PCSXh4pNyq-s+KJnPzFAaATsn73bVd4RbRuJ5OcCIFfGYSDLZmuk4BiIYuThw42FvS5bjsxO"
"VUlLHqb35p8u0q2JNXNGyVAYG0rSKNGJ6ciZCukDdZgSUnRBgp7LFSU9MjJ5C5M+j5P38e0sU7yrW9VULrqOiJWbrLPoxzLBLrnHkcigjUBQbkONcJnMcaDPocfQJNj+U036NXvj0b2nM7wpn7QTB7"
"R9gRzlu622Fe7IOBzQN7R-fXTQM8Y5CnGSesHMER6ngs2OSkGknErgnZBKJTBPpiMnADry8P4wblQu3tw6aQQqAc05RJjcURZPfWrUTuazaipouJoUc3n6t92ZLKBkFfDEJxJCYETUxKJsNMGyTbu+"
"BcBapJtbQHv3e5aWz1I6mRDW8GQoAqI+ZPLMWFtEmhLCssVxErniRGhGgl9aOv9Oqh-ir9oMKB4tOACtA+BkoIkwADUtu9Wt+rBR0UhdGh72Dhg7zNGg+SbOM5IE9zHnkEt5+oJVIPASq13BwodaTr"
"N6xTY36jr7S+iL4K9mUOUOOwDQKVXxyhIUTCyNlPCYSPzerI6Rckjm7ZG83dTvX0aqOSmHeDaAMc0OZ-ubXJtEUITyjsixk+C9VGSXelxWH4xwf9r8QFMGK6A-m3QmcNdliQ9Jeiba-sIWT9-6EZeu"
"uVM9MiRyggRLgdR7RaUxlqEe1ZrDrJcJAgo6rMaVpIwe7vlESG6qvp4GMscLOTMgiLxbDFp1+ZtTCd-5YGcaVMzhrOr7k61kM-iZ+nQzaGXVVFEO1ORg0rOu0JWXdYAaZra3GcxodjUXjmNUUHaSEr"
"CTYD0kJDSi7SK8ssjgTHyeCgXkbmhUVSsX8utg-m0eeB-rf+Pw99aOsVIe60kRCzPkZAAKTFJjFYyUW3wNuuyGf9yWxfLqpITXAIXaMawaBKiMnZsG23P3vhLqJYrXYWwX6tqui8pOUA2qGxc3r-aw"
"LaYCQoxEHQ17nctJa22XmTR3cdRD4fYhImkyou9lkBeHgFdyC7lHFAZ1Vbe+xi8qWjcHyYfA4-6NDoNuQUyu7z2wDCj9KAIOt+gY8KtL7gZIGu6ootHdFz8kGqScISVYdxo9UTjwpzcRKuQvyeAW+J"
"tI4CUzMTwUZjIgoThlUmKZo41EcPR7LX-L91-jyHirRA-cESt02lxeS8LGQ0wnlouXQ+B2bXwnchM7-EQ4SP+Nv5HnJI4dYgYNFkp6N0V8DYzsEsFaTgS+D9wsp1kdXQ0sembBmgqxVytf+dxTfeXs"
"ai6Uosph184gEGWi8YRHnqohZROYiF8BkDCFeCNd52sr1Ju4YFsoNLVRBvlBaiNNngd5Hk402SHk0qQxASSWXJfKQZIf+5RqysOBmbwU8C3IdG4FjenOO9OYqytDVDZif0hjAAR+YFlWDwdL7ww9zk"
"W6JA2m-10UHodYmTARrlxGQOUSwI+bhlOBX+Ol41bGEF69ICcfya8gN+wraKJ-MREokK5XEW9tsIV0ahlXy5W4ZZwNnymOW0uostBB9fo5vWDkkaOugwzXwjENZL7OrZxujh2NOyD1mHj6Tz9ZIXJo"
"9UInrAPsg5PAFJL282Yg1vHZhIlHkLtoaDQRO7yLl5My-iRCCIrkRnGy2ByIXTThyafHjZ9RDWfr-L0NZiB7VIKB2fhSNHkh4ienzo7DQMPxgECUjFNfcXEsGm8pjaeg6MIV7NCKdW0dax-Ey+Z0qW"
"AkEULMTMWjmXIJQOuP16uttjc2SDijo7ZGwM43QvYKYTd3EHSYatkX8iZCYRCKo-+yPx1bPan4OhZxReDilABzjjHEtqN55NDk8FF6sXfGp5kQ7k+hJ3nAW10GNB9FhxLaWjtORjZwq0dsyEuFUy1A"
"lID01yjQg4E4c1fCmz8g8rfQYQtFuo9viJq5ySBJrzx+rly2GyYqSlSqclJQkWV2++GNlx0wJ7cMgaS1ENVa8MEgatZSERdk0XJLl9RREJLwtl03e28Vyo5hi6c1M9gBjZwo8NzpyhfSKpe3voNdJg"
"sGczUOH3LmZOWNBIv8xgT6q4-+CAqYu1UK7t+7BOr9u9BgcE6nzEdM8TZGoaPw9xvqbVW4aomZVgjJ2x2ChLGZq6CtkOaTiDCcOnmkoWCNuIN9tBl+QfVz+RNmPBgJhumj9I-5OQMR7ZQjihBErGGq"
"vAGpPv8G1FxFzmn4asoa0IMhanGW+JpWsgiCtYoPRQbkwNmUNX-9q0nI8bCKmaBGAzWlyeCnmkrr7-fTadQsQWSs8SqZCFUB9aCJthwasS5oYVgWKFr90IwAhrGfczUv2Y6Pt8EgsHMFlnRWW8SzA4"
"gw44DESdGzFs5DOwUeAlZYujNDF4dfZp+rwaeQrXqursTSsHhGKXG5LksCpN+9OtWKrxMnPmGgLcw7JhaSjXISZ7M5KWsCDwUMa5RMGMp5VLyPCGmIgkWnELUeXQI5QJVRZ6ieBeSh1V5kVRGvCQyG"
"jiZEqMB46yRB8wCKKSJUc6ZBi72fNycuukAUmLoHsEVkAd1NRQIkmiC2dqHYGYsnHmGNiB6lEPQIq9E7IUDgly1YT2LkaH20Of0G-NVPYMMXCHhBIgdW1tufH6YFdBLhyyRTUzHjz7DRL1Svl7UJKp"
"mKKAwoult7SrYM5hHKY7KOsz5ebpGk9fZc0Jimg8NCDC-PDIONsCgzgeRlOfWVsWE4sFMlgOEbLrP-jy8JHeFvqUYMnh4tuxeCKffgjTcfYhVAAnCRVBPhwlpdWp6aBlC9fLkJHpxuC0wlPjmB6H0C"
"CzIVL+h0escMxRkaKemk4XHhNmkqsYJdjxRUVHhDIMIQYG1eyDEeM0wt7NQC605qzCpQOYE-f0oK2aYCBJm4RGoiKzUgI6SoSg9tK8+DO14QfKmaR0UyUe0xkDB39G6yLUdqFYCbO6swGSiJSNm4iz"
"mcAugo8N8jpGQoKqPn6l7UQq5PmG6EYtiR39-DAOzxEUdix4AMLlNNmdf6NLVLPm1jD8TVr8-n7m4IMKQEUQJ7U5CKm+7WDVrCsuzCKdGbM1l0BjfxEH4CbsJkw5N4Opr6QyRjCd+-i0R4BMmyV9h5"
"oRMxxLODx7fASCLOv7UOEx+B0ooIbJciqFAexc44ZsRAIwwwsELfmhjUdWqnTgoqGSUM531nboml0PX8jHSF+oduPF7+1CiKNC-22U1ZWa82pHA6ZRrChqqY6UxMsJxn-PASCA4LkIOwsQR4XFH+EZ"
"36Kru9Bs0UJxYa44OYLk2DC6OPl80iZgwoWbuqDGZ-BXzA5qvjuThZ-TUdtHefvaEBOzLhdFwfIhGEBiJBUpPCxzqB86xOglcQ3JikoNNiKLIjdQcHv0jwfN4mBETWhtXwTWAmw1WUZMWCalxnP3A6"
"EbmIhV4kNgwHDoXy3akHadpARNVVBcuuiMRQS4GQSzA6zsTcrdnLCqkYkrGMrjlJDWMqJ6WsdY9zoIJZ4YS5Ru-wnWpoyTwENdCahuLZdzatucNnLIzHVvNpXkclYIRFblKtE1SQxH6NoMwMtEZB90"
"dcTAaZ4DctjcilHt6SGdNwxXIsxf-vdwUsbJpzMpWiU8QGhNJOCLs9EEz9GNgHS3M2QMYKhRR+ZUyDWtKiMAwsZQa1hm7DPpIiviV8UGPNM4iucWCBYDCmxJIj6uVCRJJMBMjTbt24YGkxYrZRZeWa"
"XJAhANletk5R88Cj259VPvasC9n5AogNFuT0ONaE+trz5jAbdiOALZoBizEVg5mg21NBWESIObZKAvGz4dAEGkq2SQso5HYQmiWp7hCj-INkj3ITI-k-SCEgiOKZNOBcSa6tOEhQRlDlAUQcE1S2Zm"
"0sJD7iRfowVyOJxlS0pG+AhMcanALq2SoRKEefDwjPM9TnKt6y1o+PyZDAFKJIdOwrRan6YbU76teY2SAj501RDZ0jAp5YFsgI8FS56cWzqnNZc106AIJxcOj4R9cSkrEG7A-2uOR5E1DKJIJ-t5P5"
"156aTfXkeygqA6-U5LNrmN850GopyKcSt3Kiv1RZUt3RqwMdBsmpT-+kjxvx+rRfmcPe4Ev1yRWWMywj5MDGZeb+NA5Ox--+lWD9tqw9jOKs5GL5Rcm2rl4SHIn6w9CwV3lxm-Ra+Xvb1abDnGZ75m"
"fwUMyrn3u9D-xf5dEjkf1iOhwfSZ7zhWxABGM+UKZmbikqE9iy49cKNFxunwm6tAiSwuZdhC81fX3qi2BDOjT8fkk8CAd5DU-N7Fh6OmCFMWm6HhwQoMRg-UprWXz1-PxULmzaRM5E4esO4H7I-07u"
"E7yYfiXvA6HTD+b-g8X7sKjbesFqV8Tn2kcbhkp4vsSFq+Hxj7Uf+CPIBVHEpsK052qOdX86wWFB83Bw-Xyl8vuu+50efB4oF5YfyD1xGPWrYB9VtD5F3W4g9WrftaTnO9IzKQ+taJh2cFArC5uTVz"
"fscWd7ePFqeT6i5-DCGKWl1+8SlErrQKVTYhZ0RSInK6W2x5sZ2ZxCMPjda67+YHiWMahjEB9HIz4gH-+ZwWNQpldiaqNfmSsbCajVb6i+h0Gb-EGDg+Vc6sALa3cpnzZXl6M4gxlXpTVohdOZ0cGi"
"wAhRs8NUzDo8MKGoVxNqF4W34jLOgn9XA-wbsAQUK-riT-gT8exLk8T09uF0A4clc3klOio4WM8HX-+VbwHf8Box4cqKls0EHcMkFCLz8bwZ8LxTNv4UFDBN-dpR6-Oi4v2k81+rwjknHPIkXv+G9N"
"dzaWaJOQwyFJdofS1KLXDpzUDwfNytCxTcpc3NwcGf+poUjITafKGwZ2Bs52DOxyLVUFwXQD6fAys7STwPCVNZByM6NKqjRT9Xqp682HQN47bErzOVqQkB4mRbG0HgNjKsbclHphIkmtPWcC+ePFjY"
"0VuOpa8Qazsx9BS5k8uvugxcPl5LcebyYpvX4Lt2JlY36af+a295iMq+qdv-+bEh4+WpB4JN5YXsQVyNU3qLexMpOqMzYjyiFq7yMvO8cKaatk9-PuyYZeTtZqXF6v37Ho2uLJjR-lfWB0qHqqspUp"
"x9H5+B9C5ALY2hl8hz-+qhbyRreLT-xpVnRahkej1mTGniIR-zkD49LS3oz-K5CFBrA6itWYTl-FTPJU1V9z-k6--jztDlSQ96Rjy624nCzJp0L3PhCw+w+o87jZdE6zAYS0COJ7vk-IBi5THWH-Nt"
"Y+CsDcM8gRTJqoWt3e60ZDZ8ZRdek57nmqdHoQGrUXVc6EjD7kRDieNpZRv6vp7C8ugcQn-q8dbhyH-FlZNMMjuiMEhxfHxeBkgfxefFz8CnjBYdoW-5NlVuKCwWR-t+V18b+RcWu7KZyfP3ntYS78"
"XiGchCFP1PiwPDwrEdK0O4-EupH3dHBQROjKnJQXQhzroWtQ+TCOsYaLeWC---1BeE3lPLiGJPN3zx0+xqQbEvC-LCvLXtqDq5E-aPnASG4i-taqXY52h8-X4RgTkh9ewWsEr16msVBeLwU93-zNzv"
"TDCQJfFlpQ+ZvzOp0+HKexs5iy5jakXOEXv6FyA9pX1w6USvHmt5XdkxDwXDkMU7Jzgev1cp9lMB1OptblL-Pmo1pRp-B+cBlnGm-nz-ICi+t-18exB6PqddqqGJ1uRj+9zwCsFF7LGlr0PjWalDRl"
"9dvXu5rK+4Xb-RiYMzb8vSaoUbXcOTSeNEygsJU6vAedxCYtgpeahEE19G2gBWPTZ8vqW4bsonBSPxmQSMiQe1Y4VV+thiVt+9iHHqGH-TVYPKUobqXxPJiRIOFe59pTXxoVIfMWEcod8XHYhnKYfI"
"vXf--1t2p5Wq7a+xxI7Mk8KvtVmdaF8ytMtAYqWVadNAu8G1MIRwftr8vCj-ObxPL6CIdV0XBh6leBhW7363RD2cZ94vxHeFq8b-Lg7tKnj4TFK-rEbtTbhETu3k9q0X-zVbtv8HHMKl4lmyI9tdNI"
"nSe53q-hcbyNnCCjfwUJnZ1UVq2gx4aEjE5CEDa-Pv2dzbF-NwM+TL-PGz5vpxDLGCpgCEIMPwWMfNnUnsBFXey5d-fJGPlS7GRSjeylci8fvn9tuE2svlrM+j4SUAPL-u0pkLpxskOdUi5QPBB2mO"
"tl41twQuJ0S3MaCeuJ5-gRff4vDVv6OLucqFo52b1V+AbCj7jo+jGBHvN-m4OA1vy99upak7zytZV5bWF5cvchxfju-r1NSHAvxi4EAfhwOEZASsi4xvssf5evlYIv1TAQNcfAKBDWt-ZBwKXB2N++"
"XhwF8cxSDB7rdU3G8Oo8tCHxpT8lzl-8-xfF4hPBh8ro5MOODOkGFYVSXKjM9Y5WwA0PYVqM8zFk0avm9hd7OkQ5hsDXFZps4+lryblFdgy20k40TPvah8qK6N-3lHIt2ZTt3TYHr+J5Hh+WlgRoun"
"JJ0O9DodYwb2pVbhGws3nW+S0QwP-9rRx9uvkJoQ+PFd8D2LWRdRRYHaytKfVpqT9cDEqSiOpRrH+-GzdtTIDxwzp7CwU-HJ5vRhjJCDlgK84bZgEdghhs3LOxCSESVQ2dS2fk5tIUBJoulGK6CCx4"
"4PNOuBCvtc-O2JJ+YlkNs00khgu1YeqKjdj4U-AyoGYDdMCol31rOFopMdX3F9Tqj9mWrlOhxpJ7XNJagu8o6fngJQSMl5SIGGl3H4Q8VFmeRNhz0CBIBYb6yYY0tlDjoN2bkGtsRIZOCYUIuVkiA4"
"20mZgpIDq2KoJdfWV6q4HFHpQmCEsqucShEx9UTlz5Quplj3HCQLGIl3XWoXpNdTtWMas2Uwxgy4SpRWqFE4nnGBTVZ2a-HpiCcmEYRcZK4EpPO5zBlqBeKBkWNUcIvHhO3tkdB52IHhYlSUhIV+bi"
"DHEUuOz-b4sjn0ZXdzhjf-3cYOzmFFcGDXGTlGtNcUcF2EMiLXoghXnWpcGdHzaSH+FGT+Ppx9ClFRUN801+mrhX05aJ6SDXanZuMLKfi44NWZKsRQn8yPFuZL0KmxVtY6phknLwQPwZIn-vEyDLDY"
"GGpM47+aZV-jAQF8dBvWBkdpNtAV+U2RFoEetkjHYhaT+9pRXP-z8kWsdj9NQ6PfvhQKSx5wfhyX9ASJoI5kTTDl4HWpsZRAuaTGysbFkKJMZ8IuHgGJBncyKpEEfGj3cuBXB0wcAP2Jcm3NSHzLti"
"WQtsUZOgMI7-Vn3utWbf4ujDpquyHGrXT7MLWNmIGB16UthStoRvjh3+GbNysW-Dm60LiKx83Vnjn15uNM5EcOqQnUSkxExaJuQUjGlaWJGLCMviQrdgXwc7CFKA-xQ0IVMN0uP-6larv5fBp99T6R"
"RSeg1ZFTATHhVpqXGfFdUgSUkhJDUMB409cFIep8FOB8BLpLdRtPYC5WZnXm8Mg1SY3n4Jp6M3dA+D--+3uHRTMRvDRx27EaVpPxY+JUy+cW-BhTj4Fu7AOWgKwPdVWoQ338kuFRzSY1llmFmxvTIW"
"27f7I3HHgPah3Bzq3+DuycUpf-PPGn-+GBZkg8NAnvuKaOBRu--w+Stpq0CIyPPA0yjbdJmu8bVwi-6Bh0uvj0hea1ImZsDZBO+MytkQ1xJHxPIiP7Bge7mwoq+ZOR1OiLuNvueBB1AAMPbOjE2zJt"
"8K3FRJHB829yHjdHOQTo8nQfKzIQHFTzq9VveZmQkIsPKVKbl8wqIos5k4VyMD-+fFoYFSGHHM5P9ZdgiRBGJ138CihkaAIqWN8tUxQ2Tm1CnAJUIqAwEbhKdEjizSPIlaaNHHVetBD2bcnp9mvTs1"
"FDJE+QuTcWkhwWYrp042tHn-4+WHxm8nIkv7PAXwXSUiA-BI7J8Y1Ibpn2+PMoA0J8D5FrXy8+oKCP5G3hzWPTn80dh+PfpOGVezhyYw+XtUeiXvHchIl6PZyiYxSd2ioZY-x62ZVr--XPCN15+snh"
"tj5U6+NHw8u5q5PNkI2rI1AcksXuE18K4UnvtYdlZ0o3v1eNCApgaxh0CPPU4Wsc3pQY2FuSMKplsSf-KHADqZ-APC2cF9vEnFXU8iQfVFgAuFBCMcuNME4xTIwkarMt5-XIrVgoOCqOpJyOf5-IUg"
"0fX2rPF2QckQDw1dGX3La-3drDB0MzwXf9fZyNOUb+ihlodXUn4nTJMi4OdyH01M8jHFU-X8Db6GZ7atI7-5IewNVhZe1+v5wrBEHuySp-X2wqoAH2bz3Ir6Ux4OYV6RQRrw-g4Ys7Pk1tVUUbQZzR"
"3PWleM7hoobsTryZBP4dzbOShiQNETe0pHtQ6Ia9MZGX4VG4V5PwD-FewojElNaTC18Oz8rvPePTq65mdk7eL3NkD7GETCpVAtI67BbwEZx+6-gyedhVGUn-w+oiv8oWFLxVe7I4dUbLxiYnq2cggA"
"gHOz5x7TXUxQRSedgW8KOYj55qXGwdI8Qvl1MNpZk6CKRzfKV8548k1FwjkKsHwoCVEx5U+xEmydqcVLDgCJGB50BTbsQDERajy9a+KHEp+S8SNLryKXbsThZKpFV6YfmR695AS79ArirZcmjDAIBJ"
"BItyXGoApAGSx5JAkSmlxgrKv6iMgKFOCQ1YelaMTH2giIqZigr34x0mOxksNLyQ8ObgQMfpR9naXrsBQAicWKaAZn+DpE8NhEx0AIMpGEc6KoAkdP-oFdfbZEqoQ0WJs0df--iZ8buT9QMEVdaRhg"
"8fISUoMqQqeuajhRINn5JSBFy8TWJzufW265cujOw4hcNXkoo0sc9AWEM1mwAJ8KRxHnS1f81ecrHx6+SeQTW14mEQL0THpkjOaokfm9qm+xChueaDNprbYxWfOFJvPxtuF-z+eZlTa+8+Xz0oZOGf"
"2UYIOLRUJlSHcr6xWKbXJbys9WMFzZ7NVxegs4x3+gUbOWf6MnX9U3-2-+5pgAVoV7PDgY8mrCIfbwoOTnvlq96944p5vzUgqDc3CG0MhGMJpFxqh4+rBisP4BobkbinzBdkaDMycGPZ1Os18TLNgi"
"j5YJYcS0hD8FOpwJg8SWuNhvduHgSYVhntvqzTMYx8Htox+SGDzAPiWskIDhxoECtZi0D19begJwP8fBxY6-oSclfHn5RsrShCfPmmTt4SMexrv1ccBThh4J82YRVe8cx7XNqXY5Wb8m-HtQMfK0ed"
"8OPo+voPQTRsYM2LYxIAZbdCHFd3ne1VB5berUmiaBn+WGXPm8Uxp5bTk0a8kT48zm2Hu81M6p+1fnMkovjTvfKc3ZskQqOQe2xUoWJOUUKFAiqRG7lqMqFEDowUAT6zCv-wOXE2T9s-hyb7eakDW2"
"kTYuvNgu4OGyVvuA0I6PWNtVRhY9YN6EhFpNRoayyAYVl0KDu4su7RLMdpijgXJ9eKoHD2H3E6MUn-Fzcg21Z1QasNmddCahiTy0q1Fo0D0OrQvpitQMKax958flz34wpTmFvsdsb8vVt3s-Hb4B-J"
"lU88+pfj4s-XuMse4Ql4HCmTSIT4uBopFZXRxnQb4yEVrkZq81FOLrs7ObwwkIDbjIljSw1bVGj6oZ6YSRQPdy3odoI5bDdR1W3G-0RK-gLYOQtEksvEAAFi2EQhFYpuE+NrwWmxl+aFNteVFHbJco"
"hHoKoyIEgrTpRlMZFc8EO3Q67ZcACAcvPWCOoDl+THEykZaMNG6GAVV5KT8Fp-i4C7hTo6fd-pvuFFI1sIef2c4CDmUpH1fZKzNtb2RAdMkxnIUSpT1mRZIVi7VJn8YStthcfyc2e8aGYXkcPN4+vl"
"XlJ9Cpqsj1gDpRWmPFSIBsziieLDZxywrQYIDNPbJlWZ9dqzyW9cXBnS523cOOr3sQWcjZSjxL6ACYA7l3W4ydzupBJdDNwuj5UOyRM2pcnJyN0-CE1okNN7AaJ-qZdQbhoo4+bmng3uMkhZddOlAg"
"eQ6kdhxK5FAvwvN9a2Z1bPckjECQEJMmGunYLc02y0+XfEvo0k48WEDQWOC-91dr-+c8h0TVzTv6uKpFGEqgF23LQZJzpmD+OTaRf8m73eDUljvjSOhpq-UTv6-X7q1qT6cXoOAjzc1TSk7NmwLx0-"
"Lrq8Zqp1TyXODS+IHN60WaRBjkj6WbuCj9XEPRSxrAgYN1Z2i3LimbpmrCI-U-mHFCYlySbpBn3YqpX6+IzAh1TU1DaCTslFkJmqW8XIkZMxxTeAheGbEq8IaIm2W9HbIFK25D4QbN+D---gAFt+lt"
"SzAgrOCyyKK41mRNduIlWKJNahIzF-Bz3FtAou6sWIkGxRjnXa8dMmT52Ffwp4i02qfDtqPny7HCpgf1b6lo0ixTxW-bodFIbnhv+Hwp4EpdlSuOUARkR7FWJNt-+zJjCwVpsYxUpufr6uCHbh+NVW"
"ly+jw30t-HJir5IWxFaIjBt0R3Ey7nBBmmwYTYNjFV---Pgo1fECwIQ0fR6-R8tmLOfLTMvHu6EJNE1wrBRnTT36dY1+tLOPNPOAM0RV-I0f-405M3WFWhTKOIdK0AKQcSNNJErPlIK8Q6n6Vsy1MH"
"K4SfBJ4ZmNwTMKrwM9AJHQEElwsPHlAPn0GJJSJ618BDoUwKLnn9NvgurNTM0g1WU6dp3Shkzog6x8L-TJDXBmd0VfPehPNQGVRdN-EAtIh-gaNunlI8U8TdsOrf+KeoODiG5kqxAPQb5I+B8mWvIg"
"zOz48qFxhmJsGTo93GnVtbIy4uiPRhnKHk7-ILSFEH4AusAnr1kqemhqR-gx2Tyl-8z8euFiVINXQvBU4ODNj4U5IBAt3fFws3nz7JViUbCJRhPO5TQW9cr49FY5wpDASP8OSJNmhpuI2QtVTL---d"
"jzG6dvYy7djAwq4KO1w9fcCl8QafBkyNEf30XJUK8QHx1wXCgZrNOJgttkj2CWuOxPmaHLpm2dWIT8GvFigZ-+OuRqTQDmIdfOYoPCQVKFXncESAMWVy469OFGZ0EQJ8v-1Y7GsC7DeWClnz5PJilZ"
"M3n6eJYXv+HVkcOOsNDExqUlabkRQkyZRaMCOh4o1tFlvAQSnsR+Hwp0ULDjp9FuurHF36dkipjc1OpVBNhTp58KOWJHSA9mhIi8HBfqaTOymk4Eqi+dsIFxsYWdNStPMNhyYeivpBO0B8aDj-amzD"
"uG658K4OZgoRKtVhFx+QophTYbJzl2JhIAxo587P4Kx2EWeTD83gY3EfmxJtosUkKrMLLu3aAofYlR33i-6tmiGcbi4du70NbFytIUL7Pd3OsWWcHI9vpaeIbSD1snQk1a7t3I0Yk7qJQw9EH+nPf4"
"gkt7N4HPERtjrSm4ibGKn3aFQXcPICqU8cGd0x3Uv8sptNx7NWvDd9sGPvOeDV0+T0xsPN1aAkpg-n8u9llfVpIFacBwcpbaz4RRnmo6---HglVAtF0xQ7ZxMwKsZoVwJklXlJcUwztgvxQgevXj9q"
"Hj369TzPFixgsCJGTnZ40adNA9diENqQY3HPM18Lu1Rtof0L-R4qim7B3njXoNDZL2ABa483YNiMAZZuWFUhcP1lqnfnf17480no8GVOJ9nYa1Fq-t-H4ewX83c3XLq7C8D5WMja9G8aETZV3biEvI"
"KzuWf29fd6fnVZbG0NZx7-VXlJus5J1bIzqyUbkHnfmsJXAZcvE1rw31b45WpLUc07KdNx07m8G2730vJ-EVqJwYIxNTAMuVSoFv+C8-VvdHla-JxjekT59OWy3d29OSxUhpLdoDiZVOtizxRKT4EQ"
"4vFp73aSTP8PFg1S5-9f2k7NLX69MbG8Iu1wDXfmsWhNJtcsbyeuWVuw9Zerg04K7bUGU+nlxmmLY4eT41iXRgrHamGkvE-TTSTLOzd-+vjksyoOm6BXpZkyZAuwOLhwMT014l23NqZtwcDmaHwUp-"
"ApYOdgF2kvjHJiqb-8-VRhQ4+sTb5MS-h1C14cyFnwtUrAJ1PCJEh6J8gzhXFYFXbbgvzqWzfxFvBDo0Pon-k07PZ92HcoExp6kQuWTM8kAHGlc3NZBFpZIx9BjFp2WXqsShXiUn2hXCcGJaLwpoGR"
"pvQMmjWw0+OPDTQwwGzcHVs4a-pfCLv1EvhqjIVIMa8ji8ksib52edDt2tOpDgyT3DRU8FeWYwDomksS8+7FBXDKq0tcOFSdEAgUl65dOweB-XJibJOtlgYrOOdDUmJzd-ggiwbQ0H3qMCnJjHS4mC"
"BHlnsyubQRkqyM8iKr+rh1dBXTqZhGHFZ44mZmzJOInFoXotA6YDIx0S3g9jpgTHAxLI0hBJZVLHiDGew67we27hu7v9zBHPwphmmpjAl+CGNJ8moUm-VBV2WDqDLDpQ6sGcEDZ9OKdr8R0bEsJh5o"
"KcOgSumIJplFjBl2s-Zr4d4rMmuhKTyrMCTHGyCyUUXwuFdZ4MRLgkVcEwtQp-IxVx0I5WbHt6PLZt90gv2C8MCg3UGv--wxI+FF90VrEi2f8tEOp0zGrs2W9SenRGx+v6NQ4GVJZFyy9dwp82Vl3H"
"6nk3VZ22DPa1xaubZ4sdVaHTnmiZJMG67RMkmQoI0M5MGdkJzTRRiTYn24M6DL9RMxDTKcBEz4lERIBXn+H+j4uL3eCWSMJgA6eLkBw9cdTRKiZJMnbEwRMhopWqoVITjz6+HjDV2GJzSFZLPyHIwC"
"Yb8jHlZ45fi0yFYmLpxceR1CXnU8bwUWK2Vjtqi4-JpIF6n4IysoCPY5oLkZqk9H8tW5V8XLpxLk8cia7rwzK5XUw2EM9qaghES1KfgL1f7+emE04yVs0TfY5aBTb83DHynaSi-52OoPTDu40jfnUb"
"v8lExyMi70JlIWXovzW86v4IRK-Dh6cULjACFcEi1W6RVxbMm2cNkMBrMfjUpTuzDu3Ki8NlmblKwZqRz-RV3ZOazg9EVzGrRQ2AIFmmRg4oChZs+4v8--bhM7ohkSjAlhJD8ydw3q8BJpHumxMGkw"
"20KEU+lVkTnJBo+Tpl04X0CO5BMRgoVaGQHdj3THZBxW068VYij3teqmsY-UuVGAlrVhGreRJAtiHbFyfGsUb5wFnG+OUy8D-Rk7ivaoLVt18SeUlJ+ZHkTdsupVCnTtnnKmBcGPW16GhcKy1kuBzU"
"CsgNHxfdyZcGgVaCaLuaPCiLt+WIsyZgGkDUNOz4s8imYBc4DvJCGvCFOTeDJBDCn8LKCiWXrhQgxUtc0KhE7BIi0rIGj3ZMCcbiVTQqeaYxkErot+yRGK1fgZEVHTIF8lnK8e5Rth4lfQjMAMBoFi"
"13bDqpMoZwxqKCMoKZpES5ydgzlujPznekqmJxWyj7PU1Fq7UpYKyl8esB1j06WaWBWUi08tCyk2DDaZ8iTDniiaztXBxc87E46nzWeeNG6-kiQwe7lQC5UoISYfGkyf7IM68EHT+BT4b2FXwl0C0+"
"LKTgDtkkej00WVCkw-P8Dvo--N4pQcHNuwWHuPN9NP5u7fk4OEcy2fqigcSStxSOKdzgab8KEnUqtp2QKnhWhJMvZidWMVJ+myV4fC8ojSe3Rev8ToiX1Hxow3oMgZzTl0vMonRagEloky15O9gdri"
"0VITxGGDecrf-XSwca5eOqk7PCJ0GqkSyv12uXGxvrcQ7P0v1c2127veS8JuAukB5dLBxby1GXmgc3moP7rJsv3coJHoo-tw1TITHzlTo3dX2MFvtmLmjeORSUq7lCKRxA8FKpnwGkdtZQHIeJnAyg"
"ZGw7k8A4JmkPSTwd1sKinK07qila32DM-JjZQ9TgrO-61FAJtjVMY6u-F4M6csaG5gl8il16V8YXRM26YQw9QxByMzledWMGqaiU8edk8QCu61STzBiBuMPSu3EdDzN4tGR-I3b9VCyPX4WpeOc+QJ"
"4WBScPJ4dQ2Rph9Y5RDgR9FTl6hrF3riwZWtZrb+Hx2JL2xyCxwl4vipYveUdXoeVoUXKE2kkbx+HxW9Owcu9MoMPPzUCkHQ6OgM8adz6-blJGRwwS2d7MS9TOIGojnY+1MYxcUtojPutKT5oOqU23"
"Q2QEC5Uk5MC0lDzp0FY8P-i+GZHqltxibJORNwsAUjHy2rwZUyAl5MbPxRUR5X5KyD-6-unzCZg9WN+GJFF-L+78Xaiyb9CXJOn98vQdjxwqPFKgiLQOlEMurPgwdD2SIw1dTx6FRTMEEU-RLDh42-"
"VC7svspAzOjaGJMtYtOVJr5Iakl+Bwc80sEBGdXGCTFdgAhe2HNfFrnD8A9LAiLmIpZD9ouymVsjyJARset--z-Vv7u4ibEXJe8sNNkgETEOBusQjMKSHHmiMwvj1wTBw7fxVVT0mmOX4NvHLCrwwv"
"H0kc012jQf802TiRnMdIqpUP-07JqHhrKOztMPSMtRFpX5v8s0CjvIDxeuZXsX+DNYbKDz8DDiLc3KZ7GQU2HI+-5+m0IqlL6XN0-FVhZgkAuvviT3GzdnZq12MhYybQ3XqBkE5mNC5z-6rmXR4czz"
"4gLXTzdPJrgZ-LdwY3Yb1S+Ac9dPwAZw5pMWnWitNUYXZxYjSex4vK1s4Z-lsYhcDBUs4tRges2Kcp5Mlw+lpjn64x-F7OjpdTG4DtlFVW5xOJUHSMnavMHF5gr26G2zILt5gjTOXA6C0dJZqOU6Dq"
"jhES2+mdNP6KPCxR5yKn-74ophPxfTY-s6NZ91LXjY7MyhTlOBAM-59itixDZEvLMv4Y4+drR4Q7pckrkqLLP4Vd-DN5PuxcTJf0So3zZ93DErdt1gVA2rs94GlyIoAuowXiRPVwLo7p-dMxI7Rjfm"
"cPCl0NG-Nj+X-Pyw7u4SnYzeBSz4FLnwNObTXy7yTVXDyGoTWcJIgxyylcnwbWr1KmHAQKSWtShtBGhxOfdDDTy79dsWrBVi-v8FV2R1vx9qDGD2yKtSXn4KNpfhxlKPEboTeZS8G5PzSfEOdG5Plr"
"SDDej793RIY2Zlrwd1fBSWaMiG+SG+48URgakDM-vzz6UUrhN68dfMg4MSW9N88gKljZDfTxzKab1qBxubO2a3Rf6UBmBX8a6GfAHg7PTkT2z+Da2TcdEyX6mbq3EsnA4mnGEYhZPgmasYnW7UGw1v"
"iLj6x0X-m0KmnrDn-xaZe3nreDREEkwaac6fTR1BcBCD2s2kZpphHRNevrV1I6JXlOYmSTwoIf-FZsdfwCB8508jR8A6AlDSmKNVlJokh-jbO7Qz+hztCzhxpHbPC2uoCOubtPlRjNqSlVcl5cYq2t"
"awNTW4FBfHtS2Exzp8ESvb7MSzmc+ZcUrQVndXe--LoWfm17AXt-2aecB4mB3dbm6pGhw7lrN1ZP-wUVCJCrdOSXBGP-Tkcri3MEH-JApATNoCZpcA9mbi4uT2vL7fMTqxaN3j1s4Jbsgc1CJFMOM1"
"Ojd0vLtjstMhD1jSsFOfJK8Ka9fsRJf4EVsivHwzocpgKLI6kYpDQToS+bhSVTGlUEoSZOXnbVaDjYXhRWb-GSQF2-Wwedns2IzDSFhyNaQlDRPHw6uNgIl3sU3h6L3SNRb1ur+XHwZwfL2+ZKFFyw"
"a+JYqU8vjQy+C3bYOuWJwanKNPVdu6nyfZdjnqJTPg0pQeINDPmoZkVeOxtA3f9HDUlIxASE4s+1zcBSuPT9mE9CyiHcdsuarMYt3NGttn--H8FbSfjQw0i4tldX1+XCi313S4tHp-TOlUK9SNXswI"
"Tqx96LHBabJTpd11qD5L5b418f-8Va-j9QA8qCjR47Gqf-hv7d6RS0A0zYg4fdco4Muh8N0vVtiO-99gGfl6cK4R5MF9Qz--8GCkPlYRlSldwAXVlYkk98XNOsMtGA+8LivZb2Vh9k21GaBhnYGqHM"
"gxs8p4DakwqqRiVCbRAFhMsNitu66fq8+MCbqDwJ73c0lTV1LmCR4HKBTG5A1ULHAedepdj07lrreRrn4qSOaUfN4rJUuN1uxbB2awifI6EXiTSchOB8SwrSH0OXD56hVR+k63LCxSsqpNhfoUuLJk"
"qVlGlo2YTmb2eVkdpiVZVw6BNpmTh41JYGR7uKgcabKMNEFoiBoFhaJyTs-A4zEhFZ+k+Pl4QbXJ2TuTIVU-Hr1Eb+Dms-Jx6RzTZW2lTrAzze3SQ1Kdwlyehre7Cgy2vZpcLq1QiMpiTcwcIRCxI4"
"gh2FitbTlY-bWH4POc2VS8i3wsTxsPi5qVGOQ0ng6ARj6U9D6GaofSqwsw3oqagbxL-IlFoTIpRMvg0-Q0jWGreTfVrU8qniUc8GyQm2PDZTyoOqaJuJMWcCx5mPzwgh+ormcFaR+vgAo4tyLxCfra"
"yA0WTa+aefxqMXEoK-IaNJ0EmZ4HBnV231kiZuMJNpM3Tpll7MsrRu-VBGVJxWeJW8Ri8cLu84byn5-EKD-HkXTmP1JFyXcyOfbTWMtDc8zgC+zUrE0EEmlOsB7NYBeQWtLGiNxTDhLWHa8b9jDC5D"
"CX6yJskLUuIxYgeRwF7yc7F+dV8VlufZrqyOkU4kjPySFnGfMw5cRnVyuMH4cCMP7sNMyURgHZHP+TgudjdAYv3dy9L4GBSzC5QsI+3bJ2JkHOyJrNnCE6X1kHCL4WVL4uGwl3HVufrV7-PyFxSyfj"
"4moYzkNxYXT+8s6n6+c4eDqV9nPZikvfx99zOVYhNKRks5s-sVRkh7tu4RDRAOju6yakhVaT4N42bjgg+5e1qScCR2FM84-mR52C0FBgRrTKSj00jihffJFr67vjGD4OXNAQEDaoo2wb5j6FkLAKVZ"
"7l0-G3mY5g24ReMQXZuUE-FRCm95W+1UtUl2PI0GfCc8zkJeRnsoUApH+46OH9CmDq0NgdVYqpMWGYcwaG59XxsE5UOMixn21yIlxLcZOCntvGcbFCBQZDMLvqCeQnR8vf5EpyZq5uYWHJ15Zh-Ovy"
"unOmuzq-Z+hXRmMrSrGRwVEP2DGPB8Q8n6Zq64R+U86boU7u+SIGuVYTjiYSydXC82WS+3GN-pbc+EGaGhyuMqXdjgSurfwWPwqVrvr4vpTQ3IzrTlfWM-Pissnv8ulwxW3la3bceJozHWxFkoTpmG"
"blM3Z-Onpr+HlilB+VHmMLdMEGeD3EZ62GVWiKE4tCcxOBxSMbORnNEBqh9yZ2wNjT9gi50d0ZwDh4Oq291ALNkQjosbtG+nK5eQg-Uyry2CmWLO5vMSCshtETwMKZZqCqFqzu2tb7dhUehRzC95k+"
"Xwh707+YQxmpVPvUOTqwrJQt+z51Lb09Jp3tPn2ja2LaPzukQBDUbhSfRwkXC2wwYy31HUU9NgMsaR4jDU6XxaOaMkGYDmXzQ7N8HopkE5CyN9BPjFerlxKCbaUaM1xf9PFtyASFkEkfF7vHQSSJPS"
"tPbyqQVr4cJ1J-k4NWVFVw5BFcPJwDZ1Kzyhqkc3Xiciegp0PQHczaWBi7BvS4fjMCmP3apjkPUjWBeOrKP8-ENY0ZS42C7O+NSevxegmqgjiuBbXRYPCx0q01pyyxOChH2FmJRCXwlzqX3a3AInTy"
"-RyqnLNYKKLBlF-mT7mVqstA56B+HTUhYBPQDcgfwEV6GawtBOZuqcYs3AOydY18nW8qVijVk91cxybFJ2TfWLPAQJsQmwSuSjXUXRND5nO4d42MMJyGIjJB9X+TUOph-TnhhgWRGmlXnTK+DOiRsB"
"SAMmNNyWnARsZuoF3w4DgD8WXyuVrx6nTQe5eYe929bx7VKocchM5HC6Pl0JVi-xDZbFTEUawFtTYOG6+in6bEj6KxjWY-oQ6nKyoqRrDKRJiw-wRJ43etSm-g4sWUEQF8Gm4udTlwOQOkwRCZSVQZ"
"erG1nMgkgWmOcxxrQmNIIrGeyZVdCCIiUCQrdl7ufn3V7qncPEAiyObpPH4V6IPtHBajgJSRi8uDBZGQcHQOLeSE6giZDZqFlrK3NTPjiEeIxv+raDhpJi7n8dgrINID2eDGMq8F4M0fvJx5S4ZzAD"
"t4OqMjI+hHQIXIqFq4nbZ8Ly7DQlNzP1ENzgbIr6JnWwFSeVlj2F-L2urqECcfJU97BxYzaWhuH5WXjUYu1PoIs7YxJ8690lgBmLu0WwNUQha0QvUBBMHFdPuzMrRkQukCSs4lOGG9HI0iPGRrTyNv"
"ChsdKXcNBGY6UYW651XAKVZMW3JLF2AMLctqcPB4QJXcCuKT51W8HUSqiOQ0KJgAyJSoKqAgBSo5HOMBPAcPj7RDoI810USj2c4rAefZP82rIOZ6bu0USWT6Foix1pgImBEOvK7dvEg3Kh+6OS7PAc"
"OE40YmRS4C2UNGMA+hXJejm1HF490TQWM5l5hTgN958+krtPaCzLcAREojh5gkCYA9Mb8kZrTkGppx8ay3zF1Y8JrDkH7Wni+JP1ewAnxvV-H8yfxcfwvOzm1obfXwLOcvBCqiLCYo0Ip4+YjwtDRx"
"wVYDyFlvW1KU-HjIC9J8QBCD83gcLx1aCF414aN-SyilrWilkdYr8YhxONRMNTSbYZZgCEwLs3tQZFlT5VmWqwEIzg7VTLcPiyxGhBwvBlSueW4sNXJlPYiHr+pq3Krby54Wr445hyoBQHQY1NDS8q"
"DeNtOGjE7KtfDlkRsSxSbFXsiTD4vr2aPVeMrw8pDglWUQouNKxciCKZ9aqj9lWjiMAPAaCOu13jwrkPHVKKqazHSuMbdbkw5q73XNqdHujbnY-f9wwRcSDoJE3qYYetko6EQUdgoxhT+q5X+XXi8O"
"QhSpsSPpy6Mirl3FzrHOM0CaELXp8aZhLeRXl-zONsEL12AXDB3vQiOCaVOmBWtQae5djAT91PL5mGjH7yR5l4BIDI3bvcRakGMJJh0lkLgGVeMzZCmZ41ngSu6GpAsxQMkVWupwweI5t-uCxjgnwn"
"BBD29Ixh9XrrlC7LchMJMMUZyAVy6UUuOpYgXNxU5Xun8CmKia2tHxOkMNAiW7CNIhhNYtINWBvzE1f2jjlMlLypiCIHMUa7914elizELJDmPiQx93BVShyBR1KZRqrwES1cWytroc50lr78Ap5HGj"
"mt+7J5PB429hqhBkmJINugtDgs3Qw6z0eP5cmJ4H5e387zLL8PLliJ2QFgy4xFwtnr7bLaH7bF7zADOm2dAbwD-sbo+EDr8OuLxlJfjuvFGBfh9R83s25CClr3e3nCUHKA+RZcQy+D7jO0s0eLc7tM"
"vrPJEYqq1n+FY4N+-KzCMuLveFHYco9PQEbXjiGHONJb2R9Ksgb8zNqq1C1MPdHY2u7RD7KBkN7NXVKjQzPLIvXW+Ms5PEgeTp7cTpsvMx8RYQ7eh5ccG7MAT5dLIfyljSZDKi5lWvCQ8kxAmsdkIC"
"i4OkwD+G8eSz0PvVjLjw1bECeOohH+UZJTFc90ABXKhpVdP1BnRabX1JPqKn+Fn3PH8r4vE2XjpfBie-v5Mtl8Qy-rcBsqEBfkESIVeyuibORgWqeecIq3rxRrt3hM9HamNvJ8r8yC255tFAqYx1Hf"
"0Oa5yF7wXCrXlalM1oJo8ykaMCySsXprxSF1EXhiac4707GRKwjmOKQdYVH94-yDEjaSHCtpinuRC2zpLbK0uCg5iiL2o+b0lIn9PcuY-D4d+FJDINkQ8HxZNB4eOoHN1RnVtjDopxYKkfDnZe1B5A"
"tzOYuKNlGJdgjfFuNUSj6MLYcqnpIF6djWMA8Ty+WDoRPEc8Uf2ngxgOWTHDdSY7TfrHN5lyL5jR2z-kQzkXajA8aq1NY8pcv7WxovmW7yiZh8jXZ1-OS1XZo51UIgRBqMnety9XUOU7Lq9r+VPUQC"
"cBhxCdskT9GXPu3odSfg5HZCQ4qIClZqndEWKqovv6kw1j5uKkY0z8WXVAb2QJYyOMSzy0z1QOBYeOXDjA0x1cxs6bJEcAON+T4hwiAVWE2ayjxkib242hrH5ZHbAjhA7R8mvDQbauYlbWGK1yTmBk"
"4AqjYAAQFg5ENk5zAdpK1gtSLvcPNyIKlIxRjhZ5G3+IaxSHYhQuPgeGNh0XDTKqVUjCEq15PrnXjLLFTUoHmrLS+TdtI5C1Tsg7lopR2EqPxxVeRmn9dY8GiTyGVOK5SOjYFKY6LB5O3KgAhu-zV3"
"MnSePxd7iYDDO1GorVfB16RyCMYIVvdvxs2kVghG4wd5kbwgZu27CIfXPpP4MWAs16mhBHsNK+zoPSGpKB2bt8fZm9u4tj1YpLH8v+xDTRKjtu+nPFloC8YsYPHafjZCgrKvNVhxZQ6EK7qrW7n+Ev"
"MSrE0dfccD61lWYUxIjVKZysZs7+LSvf25GQRqTtU7n-IyCLt6ySaS+l9e2o4eO3USqJYWULNY9vML7OIyrVwpeK6sqNTEaDvVKPMgVdLJedKhMIYdd-jBhQum3GwpcL5s01NFxmFtxV1dgofRehBU"
"8ST23Oh9a8sonYpItGwxotf-Ht265CRK1CulgclcEeSCfJ9u9h69Glt4VChwseTxDGJyDP3eFER18KaCYBaHMQLmyZGGo+Ji3Gk1Bwh1mzuAAyVppCQDiUGHkaCXdEa1uq8eYTLbGOQ0UafeAlQnGN"
"GKsHYBYcJWG8pbyhQ7ZBg0i22kkA3CI7LFKSCg2d9h2eHb3+KNG8UPwPBztitLaaFjMfsHQrU1DyAqatlWYatKS8WNH4rJZImqSYFhM5NfwZuQzVYS4XWPWFyigovDzTAiJHTarYEgs-NGwZeJU0yf"
"UxhsUHNnVQTzY58BtSpSfVlUSIs4CG0Awbl4aOqMqXhHr-EuoWhnmYKdqM0Pl+jS14wThYGTxMwF+f15w3FM19gaJKeXmUL9EbBRVTiTDWqlZQotBk97liZkuo3SPAL7T2ZlekM6KRkwsle6emgSN9"
"qY9CIsVRxGggJyyfBibs-KnHlCApKqVtpnSUeNIxSUjBFgoPWC5ZWvwMtnR+VbV2efvSQ1QFbNcmyFN+qYhjJ-Po1tP3NDHsGdE4zyyUOhaHVly3qz0Q4p0ruDs2l2wBwl1byi2bZiRxcfiaNomQCQ"
"0uYVRTA1U6KWmSj+N2X9WZRpEZCT5wTCKIbDIptf41nTKg7WPIxcs1EhIgGfKITWYXVVKaaCsnEcpmLzUXKAawy4IshREIW3DWw6cIf5Tgf7OhX1J6vBQzpPkQAhKRzFxcpteCkzscuetQeHFg3783"
"taNwak3GptBzfIKKQg1y6go+qD8TBz6ix45Q7sS07LtjSsxGEH6seWmlYlJEzNLnrMKqaXJL06oBiZ5r16zKXAGCcZZqKTklsiHwDpT8iOqfhBjnUNV4EFbJ9llg6bhbCoyDGScciEdYWu2CNoGdr3"
"yO2JEIw0LHKLs6Df0GelAKB8wbRSyFBgSsK2PxCuRooqlqqEfP5ZTm079KRbAA+W5vCx3c96o0FihCocE3OqmkMHc4CsaPO5upWatSvHVdZEx9nR4IqBhmtA6K16aNu5vLZe4ezUF5-QnICAP4F5Cz"
"p2htx0czyChKt0MQCFs0GwoaFOBoMub5MwlPYKDW+JJQ-ixUoMkQ2xiZqYNm0uVQLeBCJuabiM4EiG0OlSqkJkbCjWlYpSCwddf9zMlSoMkehiz5ZPH51Rc1xlOUiiZdIKCYxLUE1FRIfvlaMy3aDQ"
"cHyt3CzvU1hygp0gWNx8TMQ8CnOMGUeDc-tR03BD1UItUxqnW9WWPhpfetDTIYNqVGJj23ZMqipywQXRxIcDCgDTbjmEIoEATG3hU3lxu2IMyI3CKRFYrg4SqKtW7s2V0pAivQ9nPMZiSLvJJItj0h"
"l6BJSsOFRSheXmo-DswaWuR0+awlfQTuXsggGJmIeTnpeApVuASUSPiOB5JmQojb6FxFPFfRx9zfQmGDYRVxR7XjgR5pOzCQx0McuDCpCmHMxBPKikNAXLtOKr-wuawARXYgYkmHStZqtoASBahQDw"
"0YwSx3APgEcZGpVxM--4RDLLDYGFACKCBrfMvXMrDyStOmhFKsTi0kJU6Ouq7wDH1-Hy-x2GcKS9vQA19RzgkBdaKMZyjdixUOksmVck-k4yPksZRsHoIRgphJM6dLEx8JvJwNznarXz20g4kvgw5B"
"dGIZNpo4NLoqLFxHeyJeVB0bGfg8Ext7sMi4NG0fD0vH2xmYdMcbgZ+RQXO-+HN4HC9Czy7NRwa75FOGVspsShoVszC2DLUu4TPAqrcb3jWWWFL1S0uhrrVbOuKLC4jPzI4Y1VCyT+rbuul3L4-HSg"
"+BmPw0DArEmxE2qqAYz8fHEH2itmDqFJKnwuYD3UiU9XQNlYI8tE0EBpdRQFsNIt0uRJIc-hDbODe2RCj5bbb+pZHwJlI34F-KZHgg-CNJqzkyCLoXM6JvH8lS4NMIYdH5mt4uDoklLyig4wRJdDD0"
"MZjaeBUjpykeVkFi1TFVD+ZO5iEfc7h7FyRphnHzkb-PI0M7WjBrSBRQFfkKGoVZjLWYONnJ7+3qfK4MH2Ls1AV+1gZm-bh5k6X+BMZLAz17j4QTIUPHzAAreDYAn0SfmszgMPhpQcYE2xfLAqz-Ko"
"cOEfZEnAAwCebov-uKWWR9KEb7lk3GN4RdTI55vwqaDcJHJvzTah1WkpnUAyQFPMw1oUtby-jI6R-g+Fxr5Bl0tY0hXYKxSbTAysgmHB42Uk+JKVcz70EdcnTpCyMKhwsImM8Eo4GZxksZWka-Bp5H"
"pHk8fgyDnOhHzOXPzu-Y3vzsFoaUBPEqJt5Hx7sBISZP5OPDqZOkkY9uOi-gdlbGb3yqOAsXCRhwtj++JJ52C4Ngvr6sG9vR-96SIoZhGYkKAIf5taJjflSNtooup4fgF1t-+wfA+zd+BGY8-wrEcj"
"517DaJFWR0LyWz4KoSvrdmUOsFkLSnV0sTiVAIMS0QtXZftwyquuWWEDti959arHoYANBiXHmV1UggyrvoH4Yi9dfPKsAb5O6rEDwxNC8NwKAEV301LRGYnCcQj8gJT42QcB73JSpPh2QGmDxeeh5l"
"7JsX8FdB1mDrgmglxAEhLxhkKqjhTBzDIfOEzwtNThxY2XyONYyhOAyV7sGjemQ5GE3aiTeS8VQUZPcI4CBdEoZ3KoLFouUCB0gdRx6rx9bKgMqSmuY4M2QgiLwC-wwGJq1yGOA6tLHmnb0sD3DIAX"
"z22Wn8y4y5nMl2KifjEXsaEucEoZeiik7e-ZhDwonhC9xPjDs9PLSIe531DfG0r04JVXhPdfqVsRipQZKuUeEJH7YGDmG-BAAsi8irHC0C4ohKB7Prz9s+XiscY26g9eTonO11di24SXexOXZNJPDg"
"MDKSbU0mHGHO9bzPeO8mMlizwEhe5QKyRh34NfG9PUKGgd5wOND591C40I4LvSOFC6kwI4RG8LGY7dxrmDlhCW5mWiUqmmOIC0MKDDQdPJyQiZWTykcoMPtDnCUcX+J4Q430vlx7SMlGJPl4SElxDK"
"O6tJBM7GyxBWXhTzvFyiMpbU0USkS2JQg6+Enq0L8jGZmGQf47m-6FirKuIlsVzYZjIhpGLQLhJDXryEwWTwpB27hlkmZDhSQR9KlDOONzmOWuhGjyYh2LLROR1tjBOYdAveooeVoiAUaTvBq0EMs8"
"e3liM+GqlMHDqpQ-FyDghrrgqE2AAweQYKJWNgZCrJUi+q0qCX5oedozYrDtTaenzQTCEq6kMF-cCGC9kWNRTmpetlZtBlJ4ISoTY0BVix7rQawSUUGtMxVMYT6kJZDnSY1FOdUpE27Q5dGeHTVS6t"
"ALDVtzLtMs8CEgHT8tV0WHY3hpIiiCqRKUq4IzBTNfXXoLIgHTyMDKWYNcKbm15afGq-P6XGy1FvalIPismQhiQLO38bLi1JpIyk9bMubwlBXSfL1DNZBjNyOdu8IvTelVn9cH3TnKsyaArAC3+A15"
"IqSJHOSXl5ps2nFMjXsDwKyoW1PbMbq7uoGnCEsjPuEmQGvC0sKQsRRaGEmQkQnkVYtYzWqLfS1kZ-gKUU2gToUAm08HDv0NxJATEcpGrJ1tCS8jPtJI3co6F5QRDN4St1ANvdkIxiaJu2ZEGUVsVc"
"GEv7aNEuAkYon7TIyMIwEIp-Xb0Wj42wNBq3yLC8BFBEM-peSp4IfITKmuMxcN1rytEhmuPXGIXeSrYXQtINcPdjrBfkrFVz0Rdz9XFm6WdjoO5mYNSdPkgkWDlMqAlZyCKLgo5rIoVRw+WJ6Mg8hN"
"KCYawFaeyLCTdXMzNhFJiwzQz91Zk0Z3UqIcZhECkwUWI158V3v8dLHBRSDyGFcqWlQKz5UCm7BCoVyE8MPKAqWaJRxSHKFpuE8yBV8AUQGGxkZQxT9NMZmWzOKyzgvhIyiQN6+GdQQ2EhNHH1zK0A"
"MDZUSY4uMOEbTeEwwd2WZ25w7AbbroiRdQTd+phpNfmED6KXSgjUiEcExhjahLgO1avCaeMPxISwLyAtoZIHqeE0GIrBHSza9XInZUw+XZe5AmwKCtXL2OxlcEPAjp0Ds9eIMZvG2K8FB97F4XlWh1"
"m6el7WLJOoWTNlRlQezvXKYZGNGtxbXjAYBgKBh20u4T2GISwGjf3lbLpyEGyhLBwYnaQ5kERvGhfCNtrTIdKcZrV75ke4iDAKmA6SqyDSqKM4soVlPTxG8fV5BZqZvBUcogDxA9cuW0MO4NX6TWpn"
"GHjlJ+uAAANdxGCjxMhPE4SEv4qki0ZiGai6MIq9+Gso+eCqvf66D7u0bkx6j0NYd7NpmhR5k6R7W9G1NTGLjJWP9UXmaFv82HcPFaoX6OiXuHwYus37GHRRvuV6kIDxGMCC97EFODHdm3P9Gh2fDM"
"3f5fFr0YGpE1I27E3-+XkpOREI9SLGxdrc+Mp---W5+1m84gOAilFenVP+vLKivSoeQP+eqq1-5Gd8DZkbaeGdUhui1lLpKHnxCIDGKP96xze1TteHhUBpmC25kdHrSVoknKleqy+9jBVAHA8GbhW-"
"6PxGpcQPdfAliV-5fi4OmrG2kzgSIPTP8XMQepcaq2j4IB4n-+QEfStvta7snQHt1SWWM2JAXSkC7K63M+RIFchkqc5Qx6EhDAaUZ5dpK5fOCuNm-CoSaOACFujr5jo2VEiiGlbPkTWg4tvWwM2RbL"
"cDOxkuv7kTn8NoyzBJCiJdEeJc0CquNhypWpAAoMzW1MjFiwIkfkWlaiApxcERuUqtojU2wOCNz-F5F6wlDrfZQileMesRTAAdZ-MoYcmOUO4tFY4qepd6cgijJOpQ5LjzsgKqVlQPQ4182iqnOOlB"
"d1OJkDCYJkKibupFowDtpgWBSj0eILM--SFgys-Jo6nNYNnj2AJLZwQd4DRvXxGWgm64SrpFG0gEVC1OK4mHZj7wqMgA0NFsHY1J+fGw2aIsTyM3RIDkibCNAG-MpLZ9BTRNXIUM0H7OlZD5l-Cydi"
"RVCYo4p-oJCNlSyI9TWefzR2QOjTcJoJh7R-8Ao-t5f0yOTaxXG1p+PVUv2eZTWcEFsbotNx9SXl8ACpQkpPqWDjnhspCOwTqdqhxtxEYiR2iW2+XcjpaXHqRydpBqazx1NjMagowmpBGEqFdApl8a"
"w1L1HWEYthiBNDDRUoGg1rZi7FRSzRhRbqUE4XH3qijPyxYwmAv8DQLmIeIJAQw6RzYEkUFrJ96hDOxi6aPWY0MlqYF9pxlU6h+LCvNOhEBl7oHahUZ2njC4okLmWPqzTCXQkpi8gIHE4trim8egCq"
"I8DS8ny-ndKkY6HmijuW7eTiph0YNsj-7bzpqPZL2lOh0sgIbqFsWNpR2mFvIAii5XJyZr5lWHkp9RpbrA23Cf0Cz9GlXFCSlgeTBHYZ8oTYyMuyLN+kJSWUjR0SKEHwxMyKhgbgmlFZwPCsB45wsv"
"b5Y2hJum6F6ZW1N+EZmMiDbRUHaMDaMgQQC-KDFDnGz8kKYK1h2woQVIGcFhargHAKahukm2K6kgxg7MSIolDiOeiirg5gJHNwRstnl6cHMXlEYhBgQ1MJYewKxAduJpwjg4GVU4REqxKJsJyVI6c6"
"uHaN74xw9tyaY6KarrzE4rhkJhq+bXjbPT5oN7NwqSKGcO2Fd+-C06kWyy1qZXU0GAsL4iWPv8kDJP53HP66np0qHXCi27DZTAhAx8tv+NqodXVqF-OzJ2ZtJFrIGSpLa0cXpiVBJGDOB-XjgEhAVy"
"tjvKEgpPp0jPU46TrvuR7NmclYdSZMzkHxkFPRWXoF4EOL-5uHn5gaQMNDs+JMoZOJTOnXCoAsBaot+HBpeDHOMir3aIqXiY2zeNZl7ioh0rRFV2miMSYgJS2KRLqKVnidvJj3+9+2URWCGyTLgyeZ"
"wie8C5c0kbzqsKG7eUWnBMOcmxcWLhhU2l4tXFqeAsGOhIyB5vybNS-rzh11vyzuxk6n8-El-Nwrk5z-JDEiDUhyfyt6CJiUNcNQ3HwP+vDDvtt66zyDXQXGLxY+1n4djgF7HNmL96ViYfXi370aeP"
"PEqTfXycd2ftKzZ9OMNhIHRMdm8wGfHLs2rRj6nQPR-MBNbC7L0TTiCS-w9UxlciHTw90WdQz4rF5m6JAX--5xdgLb5PmT4-XHpL4ObEIvMJYcCc0GajQ6kmE9PZTZ7ljQl6z0lxMeKaUHC-En---g"
"E61zM+X-wO9WauQsbgQOTGXFFLsaWYUUDaT6dafOi5EyVyYnOWQwoBwbeysoKtEdpX-tdfEHolnwR3P4exdxPtfXhCDf4KjHlSTvi7DTmAZqYF7-xMpz3wdjgaH6-Vtyz+eILq5hQwBmQ3FqiwE4Nz"
"wxt9DkZurdC0gW+Ygvn+jo6t5bTcxYpOCDIX8LeawU8mF0W-niDypRHwv-8t3ihuJgiYu4PH8YW-pero4MDfCztGhgJd4KalZJTCY0YmFgI2sdg-w7fMKEgxcKriimZa38P8FY2SFW4WRWGil4HkEc"
"s-KK9LsvZ0acMqf+Twyc06lU9zQhyB0O-mcir3KUlTPIq6Z3uIw9D0-mp4myiPHh1uXkshBQ4mNMvos8BH2fR0j0dejEThmyjQGuB0lFNXxwNJzPhVeiP0ncyUoKLiWdac5PEDkrC1frqxujPw4VOk"
"WmLiavaAwWEkxXAmWE9vRMczNn+fjSJiEgQLAhjW73gwqiivkSaFswBKMFBcYi3tFPbqxg7A8FvDtBcbeDXYsQHYugEQ7bgfbXl9OysGF1rabqSg6GD0KFV18UJQsY9qEgK-XPW7FzOfIv3NHSykJu"
"r9uZcmhWPZqohpcOoqQYBVACbypQZFNUehk68UdoY-RxsXHjRTKYAiiZc9e11syD+ALxMDY3BU6MwwbDcXfgnECO3UavQG7tRJdJzRELSimXwtqjQyOGYwskxVyOWehyzkrs42T-vgv4ZRl-Zl8j6s"
"TI4mNBBWIZ9Lo5vfLr-TqYOqnjADcsTRlD7tjOVh09QCt+FytL09PxbHw+HQUk9G7zVDQXY3Th9mwjTyG-gFQzN5Tx8K21cB05c1DpHaPgWcQ-r9Xxjosxl78vgtZpkl+vL2+dC8H+POs8YqfFwndm"
"jhNv9H2j2ZfCN85-I1B8CNYkrH0MMfmQ8ZvnWVI25Wbwd3r5WUV7hGVJZ9tPd+Jul-TaMKG6GmgaB1eJEnxATwqHW8DE0BOS0lwo87ln7jjnI27GitUTule647er5rSR+wOFz6AiggJ8boBdDOakJa"
"4UD-Di6GuFZihR0ZmgRWMSnY9fH4DdKHRPj0J5wQeNMibPItNv6dV1tj--By0+KtF--z91SngJS8qXmp82T0ViZZ5uHFcnXj-ArakXL6-IgiHE8qUVo6n-9UVIe1GLWGl81jMc097wej4sHi---4AB"
"Zk5NXGF4SImBgwYuFargbkbR4BWZz11Fs5FaNZHORwMRWODfsXQcBavCQ--7OW1wK+nsRmjb-JNUVeb-Jw55YqH4kiSy9JbFrpCGj1rEzkqkQ2P-2MJ20aqoQZR2mYhOTqrgxKzAKzjsjx7M3zov1g"
"9-lzdyIijA8Hgf+-MZv6TG-m-zem8StRxZU25L6WUXUXb4uPYOdqmhibJc4hjJlSv3xaa358epJJzovYiZCv--jMf--u8kk2WvIng5OjflUYLGZ5ZNsqEMPjhCzUW5YFBgYYSkSg3zhnf-k-NrnxOX"
"Vwi8rd4Xy-TVy17ebNO9t20p68SpU16Ord+J2xI0PyR+liyGKj9Dg60d3EY9VPpEYjN79KLEF404WJYFzqEIX0shv8iG9p8HLj-X8KGRg+cViEXDWcErZ2syqBwYWFts954WUJ14d73bzFrcxJwEeL"
"QYUqyI6dMxAq1ix9Y9CI0UHIEWBk4b+ZVFVUsmTGIeGjOxhUEWLUQqzAlx5g+XiP8E0oRSYk-lpe-68ikkWMFcUjCZEYAf-zovF5vZ1ZeIj2lSmD9DPk3UQhxOaLEFVuaS8A0YgBNCnrLTLJAlAKeq"
"o8abi2CV-dz9XJftRriEj4BuDan1JZN2BU5d4UCAuVlsh4llD55EIOU7LAxiK-QVRaFBoS0vD3cgppT7A5mSUq8TLZfiWZBaLkZoESC-uzJlCqHkraOzkPGHZfFY9Kq8KtYlefnGkqfVxZcEnTRIm3"
"OrJobkwEWEFT7dYtvUQAmUlkmLKtMOqsWutzWyQFV48HgvyHtPrADPdzLlY-4fbleHOyDisP+-Jqcp8Evzb--0vtrefLz1tEDug5qhEVNHRMjCGVLjXyZ03K--FZmVk4ubcPJ+pqp9PZl6FlPHeDj5"
"+DEzgKVzTvq6w1za1rZSoDkM+sLvQZhxbu96h9n--JIDrzsfcsNc5-Y-i4u1Zm4rLIG7DFqYNwSYDDKBT--9avED+3Z3MO1HjYvlcUqFOBKZ63gXXCDvnC5EiAhDj8AWkwPR8hYHGReCv5C8zsVYEu"
"F6WBm2uFsEo3cRo7QvxaHLNvZTCkhVgvVlQOE6noWnovmt7JAnEY0UCboIpIwptoAgJUmbPreFKGSnWtrx5hjAwTifKwqw0Koq2HwY3G2iGQec1cFGqTJOoaFnTUzLVPFiVPFMUm1I0NeDDSsHh52Q"
"-OqEK4LLu58FRKyNdg5FvxJVOlHoMMmYgudNWgzCXwbo7RTIZ9OXrw8OZAoP7ckGwyrgVsU7x0WfqAwuWrYJjKFULyPgQrxwWbQhtGtFxoobkib1KXjlheFPCqErKSVisKxCaTQdy3ESKUJgkQxeFE"
"Bt0lm1kdABSiGYsJ0SjGwYkDi-41cqIGgN9i9dO1TwsQHj1ZeO2ZZQnWLp7etxx0vZRsobKwESyKaLUWLZ-AhLMkUx71nXDrmkCO4KgX1mTTjATjh+J0i5f42HNLgSNCYy+YGT8tBZMeKCx8xGqQbN"
"BM8rHEAkWUOOL8bUyVybRSxpCow0vKDjBGdXv5wlH1ZVYTY5uDYKCWWRomt5YXR2CENJ2JRyYwEdLIooGWIGLgUt3UouWyWtID8MSvYXC4dLOycu5PwmjWrL0+sewQQFJlBPskAYeREylqOiEgIpo3"
"uUjKC0OmjxVM9sUVImt8d514nwBDgpGcb0TxsegZwFs4J7NaYqsH56Ix8v6JZOoh89MCFApCEblE7CCqDCuXRy8jSVLKCoR6K7uCykJxA5KJa0KWfPyEeoDp2mvOtKPa1F5QS557xIbX+bHeu1jYuE"
"lyv-BiE0NgYlNp7qT0ruNh8ViuJyT9Mrsk8HmQorGNPL6fa8-I+Z-WY--y6e3Y25uQuKjk35uEUrkYOFusLV3p2MLmqSr8erLrWLYnNEk+MKpyuP5zIn6ql5ndy1P+3j+OaYMvxZ0OlrQvuwdbcnl4"
"dCf7FveHl5fYZLBmZGJb9OEVwM4OOd1i03KSmJr9R2XmcytIZhlDire5mmQFzataVss3VoVyhQNFXgy7nEAhRTwVJ3A0OREvuDTPw03SOA-C4DfbLUWVXA1dL78mcutI07SPM3VqWIW4K5YWeo4X1Y"
"FcWj-d7+TghfGrQDb4MpyNM6G9i-FfvLQLaMS+hhslSMTwArPwvKJm-L6ctkb-VWAry+X-+v68wtqX3-jUPHov9eEGC-AL49uKzrOetxZdcMvqfDti6KUggnzP-FAuKx4k2MOonw+kTB3uftbYvp8J"
"i6knPyE2b2LDzcTUzQ2HG9Ldub+zbzF+O8DtLGY+h4hDMfyefL09wIwSr24rfAuuvQKFRHo6L0oU9dvdJhgPb3HJqfTUX37bWDlZTtlMLVh8DkxWJ3wejxIROvqLxF+L5KtyhXqseTURgyT9DX3pWb"
"YeiQhCUtliHBpm6FE5L+npwWgNEmUJnK1jXrSS0Hl97KCA2QIfRuwuO8xGU78SbcAoylk6F3ehML--+ZX--8XlkUheL3HbaMVMxR61U0ZujyhYdrQzdTNITRknixtWZq2SJfSEEVkokm8EXm3e5f5-"
"m6ujrudeuHYNsymMuI1mL5qZT0yS+1z+z5DcEDEmHOgvyQIn-HH6EaVFiCj3C7EkZICPCBKh-IqPxbbZMJKj83sFjz9J6ClEZV07LfQFPlw0I0ZnKkXDIS5anxzN2gEMwkFkVFeWDa0zmz9vpvngM4"
"+dwXHepgGFLYUuIcZne7bXh-2xTgYmzZXHiskCRZn9gqXBOoJaWbk+d0RcEcwyhuSYeD0DG0Pdj31-sW0eedd-g8suZYiy+wYuduyTljLUqfTnkPadaIRep3psIRfSAmYvAssf+CqwoYgVJADimxCW"
"X-FWdH+SL0GYNwXExIJviz64lSyTqYVdYGhhnT9Qq-VavTkpcrmYtKLLniQSG8D6obzrSs2n3LhvEbEj2Q2B-b6atdv9npJxnQzkpFtzYlmaROFT6+zd1v-7HC4YOn4OphyatphLOt5SkoQUKdVsKb"
"y6asdfzBPBnbsxxxr0e7of-sYHdZ0CJo-9vDImnOY7MvpL6iKMFSDZKyBiSKLuz9mBJRJF8EH88Ljpe66K+SdwS2L43x9ng6IOVNl2ssEvjx5a8zM3paOrkGAkzmGouacdFiC72fap+XG8jqHzeZ5p"
"56O72JWl2t219PJ2b73NotoeehhCcuL5ho0fFI5n-9B6UbtzcCmTIi8xzphboVKAhGjqaTwOmPiQIGaPGrUMRDjF8B6T0my+jVJh-V7VHgM-A1E39JOt6pZ8wifGkzBQX8Bo5gnBUC7sDVKPZnLUZU"
"lWmj0yLRmTZxwyM6EbI6OBTtyPfOwYgy+NwkGaJiv83gwqh1emRddj4QLGx--8I5PQvJ0tKTH8Tgi4IM7K5mVy9PjKf--Bp-DkodEn4X8OvfiF8nBAZ0dN3oaje-gkEEwUBjh7fwUuFY9RZV9qrvOs"
"4jsfb8TF2P-fbhjzP--bPjS1uaY90IO55PNrm-JoJ2ZbwNK4PW81vLavbYulGw5Ut6+7Zo2cM1bA4+QqlSj1--5UxmbYkBYDCuK3ezGwHpjiFVNsetYZU8WnFqsaGAkyrZnEYPavctKMuZdd4Ne1wJ"
"ocLh8GkvPVDyk4lrVUKILc4uX8uu4bL6P-xV97C5-ifHZwpj-Gs8V-G+yrI4UTb-x+7cypdzo+LP--A+C1VyvfU8lSZpSL0Sc5wfm1GulReyrn7Mjhjf-qvuK29qroeRxPqbKfZq1NwRueAvj+Lqtw"
"M4zwt-Cf+YdeezjL6t3NYNTFyOMFBBuGedBy5Ubun9rFMOhF3aV-z0N+djgJzv5LUaArGjZCV0+M3-6E4hX4tO0ReryLfC98MUJecxe+EWdH1fxDQru04LZxuQVJ3HpTgsyb8Hoy6rcq9bk3fuZzG9"
"eKQGxTS3Fu1fTn66g7koZcKHr+fUlc5rbzGDN9lf-lAejH5IcAa5hXk6nyDc7VOhoB-JQHNy8bOQYRo26f9s-CYhhIxnVwUgK17hTnLRiySWfjxsNuPnnxOVCnV4yn-zZ46MHRN+x-81PgvEz9eHhc"
"oXR3MqH0+zl44rUruQHaMugVrXsgzf62TmU9WpZ1ZMSVwP--hqyM6d6IeKfzog-rG2dDj7RkxIvtMgXgU968Yifn6iqZ0RhOTF2DGlcygVoo2inb5XG1eDktxLLUPEsH158ELlbfrtkDToxULtN6i6"
"-0YOzq--8l4azRgbpLvR8IQBEPC5TtyfID8s1wyz1TunTOXhogcnvsOhHpCzkksgmbHIh3JgyFqzPQS2M16JsCOJ3ipG9T3vhz7+vmy6L4k7Ar4ZLjFcTICh8uJJRhVIQXgrsJKpEEIUNcZKJ19-j1"
"qEpncnRYVtH-M34AXPOyb4eQh4cJRUkggQ1C+loWYlIifs3hPGxzlGvkQSSSIn+JAnGsNhkIpbjFKakB08Rh47Az-82lXhyjAnLwWVohbDMyEoVo7iyKykDdehwasdPOiXqcAmC06aoLTJLKzxiKGR"
"pNaY5tMPtqerAxwhPTvcvTLVJ2Pd4kiPO8UB4NOGJgAjekLhS1EOo+7pcQ3Oc5dpXJSfLLEJRABYOC9esaZXuZYJyWAoApmO9ozJjRpzDkMXPmReG4t5kDdof4c9g5AWTyC8RusxSIBPly+chSOBnH"
"9N9ID1g01J8xWcD1UraLWDOcxZ3--6nF--y9uXKDwcgBdODhysSS1Y04mTjRGhdK0RfqrqBsAQK4oQjL-AEI8GSfEb+CVpWtqHJ83dr58oA91Y09g7omYlafdhgp-ExzUn+-uMl18BaFyW232pX-do"
"8RZCO9DWMX4gUu68yI0G-8aGXIjjBwzkRtYAKSpWHhVAwGwYsoU0VSMDZBcnXhD2zFL9TX3BRZVRCDNV2hGW1a09aRhx9TfTJnZJcRRP3U5lD8XclSmbMOLz-4N9YOX79zlB5qLzAcT7SBHCJzn8wp"
"PofLsTZKNOtrVU5qgkVuGHmgeMilZzp-+D1SwoLEvtPBJ78+eotKZxdcfViWUUMR+hIrxmWZ0VlTpSQP-JqkMRzazOGnw4srN-BoePDbK4RngOnx24qApPfht5AmSNtbEeUktJi0EPo-H45eCzn4oV"
"bbaE+Oa7nSMtPlzlZVTCLmx9xnSo6N67HZb9P5K+rL+z3Jils1rm2IvgXpNUK1cfkAqdKipRudHZhZZNmAxBl6vHWu9LrXaciO1XXqxAEAPJxlw+AQUJm4X1bbas6AWt-hx0TxxR+evxG6zNaAMvTi"
"4kbkmGk4fHhqg2MA9DxUMW8KrhKFqcdanPC-Em9vlvyG7Zd0YYWL92lKJ2ouc-oJC6K0eJfLcfhlG7WDQTyUitRYiEEGSVz9ZJG5tiavLTzV4MGiRthRDtVyNcN5LEwz--uV1psvR60uJhwthCrbxS"
"5DA-HBlVgjHDcAuoYXBFMnG3othF0WjDmv2V1M7JtarnAEE2AJkuabaxCQlWQq9GgdrAG9OgxXYHiDMzIBVisppFWZZMTw0KMGHBtR4ndLpmrih-9ugTtG8QrjtH1-8XNvELzTW59tOZLczP+NMhV2"
"IyEi3i4-favxmTJWpkgwULe6LDGAifKRU3xJeTqnwKSWP0kKs-tlH1jQloq1d0F4TkOYmyVqrDh5kM7Lginf8td+IhRB4GKxug8RBmt19PHW+GpQx24DxErLuU5+nAjX2dhKSk5rGhTBCxATLkE+WZ"
"ysMD8m7zCZlI20CYiq80f5fUPSGkoyNtGsTq+7gx76cgAiDChkp295LplXEJ3PnXQL3--jQ13M3ptIT6xkwWcYktwUGUybPlP-Lmmp+35FbfW4GEtJba92d-R2IsfwPA8m--l4MU3W0asHJ7wWxMjG"
"0AqvczA4zj9Xv+qVJMfrpXPPb18bvqhYjbMsEHHk8DJ4bpnI7OuLqm03+T+vfXtLWz7fYgpqUL1LVw7jD9Zbjebz+Bhkz-SDuqQcmeNx7F7EgYcnN1f+DPmAZuPwuidSG79LMGhP4j29XfjYv5NXaN"
"ifx6M891iCZQSKmmE2q9fLlPvXuisAc1ROnFcZLJ-E02EsUurdyNF-LqAqr3GYrFlTK0MvA2zHKZDsRgVcC1A6POn0g4OcmPKEXEiUYmbAXcgCyRx85+xz5EtcDlmMwhNCdzFX9ZVL-HtyMZaBTXDx"
"TUpZ73--8qIdxDKjVI2-4XFWumNdB7YxbmNlf--z5vHhpr3vIxF1SMlnJvvcodDkWmePk2ZvTiRlmpGXyQpUrnRiXQ+LyESJ1gQ-5mTG-8dWPJkNoEar6sV3WHU6fmw7RjzBZU5ixEIQgnp5C+jDzJ"
"ocAUQpM9CuPosOeSs2R1qeT6LVjgyF4W9DM1dGUCzHFcMTKqxR0bkmN8+ffqwz42KWXigP8eMVbRFnbxggSKn+eWHmPezKyyMAYOg92gGQCquIRgwgVTLFmcSMijtuBFxabG+taQ-1IjSTLqwYn5Xt"
"ZUkcHioFWK+uUijdoUhWJuOaFTgNVCSNq0VMywF4W9W8Tj-93fpiRIEjIwmUxRWNv4lTDakIRNgR5QNAvMrJVHFvdLmCTaZNjSiuOSYlkjTSS-ElD5InWOQ7rF2pWy4vNLo5tq8rjZtgQo6ClRKVIN"
"eRCW19ln6+EL1f6I66ex4TTTEYDOENBryxt0DOMD+WdIHsbz0oJilxsKdjDsMjKjLQiQdUUbp1zZPPYYbFrSHOHL2rptI6WhY+pCQk+19a9VjqpUMLpUJyriHmEIvPjVGHjCa3+BJztd47h-0t6M2+"
"15FTT7Ci0qYng68y6XXr-cgGK-27KsOkeEVg2W4XCUpIMW-gUO487xr7PB0bw-hRSEM-cZzIDoQyMQTyKVbG---vdX--r+PuhdFHztFluJVCjgTGPs4uXFL1ErThm+lVBbU08ZcYRBSP6Rk3+uyyX7"
"Po0Pg+v-hCpaer-wUX42eVgjR8ihdu1InFjy9BX4vj3btvs7y7CnOLwc3h8xtIP-f-Z5x9hfEwZXC4eVpYqsbRv88Cf8qqa6VzqQOgr3dQG-B8LiRt4W2Tf5JGghnnjlQbtmMcbEtz67XoqauJkKRt"
"iBhnN6WEN2SMpgYSj7dZwzZdIsrMC0jBzo-VA8CHIsnmjm8BzvdwYRApI0JJLGw5ykXvg0dA1ErIFZgFb0lyCiTmH0q2YWwJ5qBHioV6jA91LqKm+zPgduVXMNnm5AqiSZVvJSiJ7lRATDulwGTHKE"
"p88xwycmKR6EblmtP-Kip4wJ1puXlW-h598rTj9T4kIVsBB8eqOQ6QhXrDMydggqMSCmC9fpcNBw9Kny9Xm42AO0NyieEPn4869bnlygHPAUTqmyQeDlkFXjGJ5fEYUOl-N-FgUrnwd4ptSZLHmpeP"
"kEooaXMxlfr2qxwMDiqS9Ll4sBsXQcwyWw6pzn0MemLF6x65hII+ljgGAYTyEzZvf1x0YMBYaZ-gziDxQES0OE-wIlwQU0OHQYceETp9UF1fKhHA4sTBPGkygF2NtdHw0P2aP+v09vOb2X2G4NOLBU"
"pKNQybsi8ENCYUyY6sIRgS8bULJgKYxkO0C4Uh7aO9De2-k93wUeOG5XirU2yZXFMRYi+mbIN---OtwKsG785l+iEUrvp20ISZccKY4scyRYKwgVSx3jg6jOYyhSgqTKYb4+Q7a4c79uAzjFUuCo7Y"
"zFx8AsMhGsFmBA6OBK9dwVZ8qICWFFWlkNyM2TLkLChxRhydDjzmghbupgZTPkK5TWO4T7v8Ou8erjCI1F8HYhhWO4C5tmvI5QMsODRosuaYeZuxoKkHzxY0uCzvGN+OZN+-vnQOw7B2s67J4euAcd"
"Go6BWi2+YJc43JfgKWll1Tuv80cbkf9lWAjL80uZPrVyEoI972+bll8O-CkwTcRSZp4iO3PHsd8XyA4carOFFg16uWegiEHZbxK6vxVR5HESw8adGYReWxd+cQUV7eDsFVXUx+7li3R5TMqQKtRexd"
"ZwQx+EdLHCxanpm+HjcWvQT5sAfIkoxZi9upq3n+LfjfgpGeyqYQD6O8yxkMMI6ZSyCHJxw5Vb-B4ojCydN4vyAaD0BxSf4fw+Yqzcyn6vPVhyy6kDK1wvFoW-L4Vg13wxESgvam8HBD4G-Tgb6MGL"
"T-RbqZGEY7g+BBFFQeWn2YlkI447x0FzxaXcUL2k6INLfqEnWb9TyfF19EGmA7mYeBQb83axqxC5HGLu5MqbP3cLpzJaznnQWQ2ywIPdKMCPiZBGEz60qBTfFiEobuNn01qcu8ATmra1uX4-IzLDul"
"i1rc8jexC3a5BLekxhdaEaeE5rzOmuUHmUH1m1ilEka50+XxVyV75FOF2aigCA5nZQS6SFQrD2jbv+SjEqRQXVHa6lDiyrXHak-voOCahWCz0bWqY4exY3yoPG-wdUoenPO9ijHvhU9nfi5WQRt2I2"
"zJy+C2hOIKDNwwtNZxSpeZHlyAAcZAldXswv8Oa8sDgEqcu1ViyIWvJ7PVrofVCNTDrGUNYa9hu551unN2s+ukasKN--8OSfCkp6FtyybtYLYNu9NMmMPTRoOvjLP83kDMlWZuBsiTGUfn7uTlh5Cy"
"IYcOPFw5Q0k0rGM2aBQmB--+0LRhHdGBg0XyHGIBZy4qXv3slkDI-DzU4-Cp+MD6agct7xRHPLG83Wo6u9LP5f+jFHMec6uVi5Vmho7A8CRot8Ch6JvDQ5vZNR3YNipa4+TD8L-+3l5hohfNzM7hpY"
"4Gr11nMNfgq531+TV-rufVA9G-veHoVrIhbEx9Z+jj2AO9k6Mu37+rhBjxYeYdqbsDGrZQ6Xk216hyQXRTmxS2+Xci+ExZGJ4nyHZfRyXOc7lD-VI+Ftw5eIvi11YamlXPyU6WJ9rCIlQjjdXOA7lE"
"-GlAf-NtNQf4vh930eDe1t+jJw82E3HhdfwyKJ-VyUrT0rjE-BVc8PEH5SlUQ327XmMccP4SBXEV8ucpZkPEIQGdLBwg7MsCZIoFQZj8fBY4Iu7dqKTYCCGmjYsAaiE1N-1yeHiIZA7qFMrsLc7GsB"
"z8KsoSUA0-8q1bxw0aQ1Q9NSmF8nLw6piNaGIpiVPzMxKsiau+BTMItZwBpNKs0NPWFGNkQGl8g-hJtyvjZPvQL2VkdbGmuOigWXSD0xBWMeg01lbCirxWUs5YVg1KKnWrQygQc3Yi0nVszCYmqe0z"
"R3P52XPCT08JOAgTcUiJRI8ayGzpGaD2qVI1hhdSbl2do-ETMKxQncPQzd+yOgBUShC4kUVaoishJxyCRBBUABYpAMsh0MOFo+n7oV1WOfTytQO-AkUbuYIFssQKiA8iK7FJHoPqR5IWWjpNJCcWvC"
"mIZ5APmVkWeNRzOhF1FtYp2uCmp4srWiYGlSZQvBRfLHgY02F3-zsPEQ+nV5ogvidvVuj8lds-GqOhYh8sckCJXB1DmP87yyp5HAgcrsgqCV1QTFqKmxUyLNaaHmW8BXhaRMQNT7bRV62SjS8zKhKS"
"QQEyfoJ3LmsdKqiQZPC9RYHFI8zbilDDW2Z2ZZpwJpwcKUr8ZO02kn3wwULgcillHAs+ng4yKF305B5qAiLFvERcyDIgmaQ+VARDRSFESIN2flaGBQT26jmfWq9XE5vW5p91TMLEChkD+H8CjnMxbJ"
"6CFBBMpIxSThoEv9qJxmdtGzUC2GCCFRFUkJmj1UFrhJBfaksFRZV3Myh6UHL1JmVx5hRAjMrP10aHgo3O-eqXAA2GYJou7w7GuWS8eHgSmXWNJIxTPbqlzRd373sitdGGAoAUEGG8mihwSezbdPGj"
"oypR9WazrHEB10UTVZpPMkAzLJ5WPuMlHdXkcE4zj68zLwuh7mV47OSTNjf0gmEBlUpvmVwF8xfE5TMoij+mkIpETk8fwpHgXA5WlZn5xAHuoyNsGF3c3ob5UdDCYQHhj4dezpq1G3mUVHavbUkklM"
"hs2zleVEKbFDFBO6x55kvTIfxedvYeGlkQw9BG8kSUYh1OhvqQH4VNDZCHJY2REJ01wLXYgpGRCgtNVaMTFRF6zfY47MEr16Pw9KQPU6IBNNOxjjCnB-m5M0FJj4RsxucybwyQE9md2cncIArFM47X"
"jYKUZ4HikiadwLc1jhg+h+LCkBJe-PjJkOOzDmBFUolAYkqLZjskgi6iZgIGjbXkwqOieSD6snKYUzgB9LT81uMGCLT6N8Sg+pSGEbptRBxKKI8X2NUf3M8PJygfN4t361ESp682XeITd8uSyi48pB"
"o59RBiA9LpGq+v-V3GRJNo19brfZgjhSa1wFrBSsMxOJnQ6zoO1SBhqYl9GTahqI7E6ATuDboTPP5Bsn-Ah-27h4ys6aI0bQm4wgyCFDsciPAxnElx09KY+ABcEhqCcnHE3NG5TSeMzMVjpGcVuMz-"
"ibmEVm0RR1Ivde5lERSCNWaGdUEsEBugpAnIEGfG+Iwo1pmWNbipEYMy9aAXYvCwxW3OMMI-vwS+EeH0EwzdXEuTRXZvK49ZUMYqHeAbeVY6LfjARLv7Mf1hRuaKWTQuko4c8CCQ2SEpFkF5uS1c+q"
"fVzg0T0cwMWqFUDGxqFYpaLIgs4rKLKwSTdmizRE3MiJVlAPJCCMyp5SADO1Bui4BO1tSi3tbm-N5p50n+7nbQcaW-LjAq62lAM9b2RDIAkQbIX9j9OrZmlFJt44zgzSMLqnSxEkwQVQyBT50NFEo8"
"DPYwJPGc3Cxt7lWcBMnwtpuhop8Ayv8LfwUeFHyBePr8ydkoEo3dlE03MBFCUjLxamAx2d6H4zTws+5TBMcFFQw9utDsMTcBU7gI1rdfaGVAsGRTHU2qZKYK7UhMTLEAL0DEUkztV1FuxBARL7UbCY"
"UElX8NKQwj0K5MTsguCPlC2AxrM4DMNnQpexs144JDF1rlEnXITMYfPVFMPgzA75sOVqX1rrg-0JlSm29IBo4gerVaxSErucpWhEcIdS4mzumnfTNurMHXX18XrUNEUrZhvYFppjQ1c5Gk-sWtaXon"
"GHllT2cRBsQwpKSOqkssrgRL0dGQU3axo5FBJNCXjY-Txzi7Dm1yU+VOAL39W9Is5VzUXJMfr0NgrpH5uCY60clhFjAMAS4x5U5XuuJrjEkVg0yc8LoKgAUb6mGKi0kjvYOHZNR4FxOYoykwx5ggoQ"
"R+5iUTR-zIm+Txoi60L+smouVDk416nTukMtD+DKHCCI3bQpiEdQcphE6FgwHqgxg+0ZpJcrAiU5armAGkVMoZLZ0Yj6EAuSmYnAI-vX8UaWxB9+Pj6nN4HGuthsFTTlSsUmb-JqoLrvNoTBYwN-Dt"
"7MGYJJdJK0RmsqaJ-MX7H71mJGzCy3WRAsygieUJuHirFXzZSOYlR8ZAZtFHdBiphFz6MT1u7GKmOejaedGspbheL-Y3sgEpxKxAPwepgyq-FSsCaAOwaxwnwULAn8VKR9r657HUp0eW1TEYFTFjz4"
"bi4x0pYHEoLjSjtrHLlja3IUhoZJSInH5NtCO8yvVYS318kA6lhAFqubzCitDKy90HoFZ02PBQgawmQRuy5WpcXpVAq3QtnkY8hAoEsWbPRtUcIvDji6wSDCz65rFyIAylkcPf08qgZmFMKWDs4AZC"
"HcxyT1qZIHnq-K8nZE-VavuTZtkE+Zq5MfCTau0AXCq+pWHKujb-7UqyQ7KsKkD7VQBU2EfHClmei5rblwyUlGDLkwypBixZFlfD+ZvzpqrKVclWoE6izwv7PS1AS7ayiEaTsXqxVAzZkJGQsY0nKx"
"U9Oz98DE0O+ypypZxOFzB0RJ3ixzBQuPeIUBYmXl8aIlQqhqsfA0EExI3GXa2fBwU9eM0OKxxiRkr758WKsFNyUxzOIAL9AGDHZE0wUUVXBW7M40JpaJOCEDBKiFUgjXKlBau7VkC0SFiKINJYpS5u"
"2n42NtzJArkkcLOjhbcwrUnD7UfH54HZYi-aXxJ0yVl+JdSXCaozeAmRz6+mo5qYuIuoEyQJAEKnWFSW+XZiQqDXROYEcCXYhErl5dBtIzCNYSThVmUtGqdTVZR42EpQE3m0tRLzwfWKH0dCEtj83g"
"1oe1xsxZMR+V3+cCl2sjWiOLVioqUhixOZoCVScNoOcvqcNF5KZFVah4fdE8igoW-3sBig9WAwIZQHZ7tHTiLGFKKU6MQ8uMcGoq-83qQtVJIW9GWNFuuxwOoSiYAXZDCFao60DSDS7Qi4o1rAZVMg"
"aBYXejr08SrHcmvnVLClEjnOKbHZ8ywQcWUOD32UB8IleHkK4xTwzETetKCoYTa9neXKNUt2nVAN9SwK4yRD-atD4iO3GLhBhoVEUqnJbwJMfKu1b1I2pcM9VSR0fOuK6OlrxYgLJJepEYa8Tm4+b0"
"lICl4VPg9qWYTsKWskSBMeRb-361cOMo8BLEIHVo+sARUTKvUW-JE0B8oYkKWEMq3vBssg+fysW6TzVeEiA4ddl1zzJzMEgj7ewwMgUPKRztbGAZdfiVjPOz5zUKUOv+uw84onAoZRFJUOKqox9OKC"
"7yoCrLmioWB9QlIMKh-D3EuhPawAaHOZ17LuBuvvzE+FGjFxzgyGGsqdXhF8WJDtCNIn8wTeV6lGt4u-FwfBwLSWZpg7A+rew9SVHAg9o9GFiThN8nCHpFYUEVzpAInCdqBumyD5ULJyirTKPAUp++"
"Xx8lO65oRyhieNsJnnwV9NWN6PtlEMS3M7BwuNjH0GTCrmQssiB2v5EeiBnkUFCBz+3h9E4w0ziUoO1XQi442GnCOUhS4Y7J7QFD14jQN3hOdWCzOw2KQk9f4baI6tI-lDFG4MUokUyEg6NFy8q2tn"
"yqUWiF81oWQSHFZPRlgFps1jc-XhBkLYoVMm4QRUGVDUS+EcVYkhIK7wD3peJrYyBF27OjLBppaFtZYVWYUPCUfL5owyiaBD+KhCrAHnmWfq6OtLOFDaLqy6r-6YQnfyfoUv29jPQmz5yX-n+JsqcQ"
"3D7zcJSZWW8HqEHf+nfoCtfCZ-cAt8pGZePCkQO4ZmXXPhtk7Snh8OB50DMwf4+A1b92y9n4K-S0GPnZTO--5qPK75cTYtzEffZvQ+0Ms8N7IF7uNdSKup8zMdwaXj7AAvf2fyrNx7d91CH4nbznWa"
"6XgbO7Em+Y4wERTUzgsmdUT8Hr0qhQbt-Y9XV82VKXYh9F1-C56eMlAkc+-9GkNTxjtTLiwMbB8bEfOtaVm4L6LXDh2tK-gwfhjoDRxsHheB8jJF51cusRQ-Hjp+EHHF+h6Afh4OmKCMCURntqqqNL"
"8PP7bItp-roPh2f-b7VXQtTKuZnlcH1Fx2-SLI-8ebjaEr0rv9aTfiTpLXLoeqD0Ccwa9+3xXtzU4vXmciBxDP48ADJ5I1TXszMr7C9AbL8n-89dTuuP2sMCD9Mco3EksziTVsQVyYZGY4SGuPreP4"
"l-DtE-ERsH7WvJe6X4viYA0uPyKfj9KPQezwG6sisU7UxbfLvtXAFOceFw9MyBpWjt9DuyhZYQ6YGReT5-ctSp03gFGifC4tidwfDxMBQpfbGgl1okTjtaMgeE4FDP6UjBc0v+r+Hs0zncyDiSknfT"
"8B-6azKp5gGlgYsxmMvFOqWhKWxfQARxeLW1nxuaPh54S3uCMg2wxqjOQwAl8i9IAY7GJOgDzN00UupGGZu7xlwyNtQ5d3HNoGz3wBdEFMnEl3-Mn0lqRgzlatEPnOJ-kwAl+bWz2nHKejkEBzIMgh"
"km1VRCMu2LiA1EPpXcZw+eOhUubykKEGxgYgYvtTkJiCOrpLD4OCHomTHQNCQY8SPIKxPbu5dZOSDBqDxpV6uaBXRWWwMVvX50aeYmnEnE0iAckJgH4QjKA64I1RkJw4mdxLR+DYDAt6Jgz8++cGih"
"KeKZM-TelUp34STDW7pMyf0Ns3ysezkwKQbUIn8MyMaYQrZ9cDCY5XPG2JUz+TlIMxDHxnIKKoDjDRDA1i0p8OrtoolVGOaBSMBMRYmHVJwPHXSlCy6mXE0kVKn8kcxEAk608F5HlxcAXrh8RxpRVC"
"cnkfr37S7RRp6HAgcKTuZzcJiZgUVf2w4wDUBzGIHn6OW7XpJerVp90JJIk0NcBcFk0BhWSeHJvUxSG6jABtUxQlkQxVICB+JMUxUIygQV7EvTuAoizsQnfPVuRkTJoioGEaxwUDL3R82MhokdER5O"
"obbaES34he3cFkBNlZzS9IqXIKiSfVbeAxMOBhbQOOQxRIioNomeFixi0+mZTiDbll2WaV7g7KgUDpT0IMMnuf9nILCjer5d577BnePfe2gEf-Ni8ZXe+UZ-Ybp3DZeZjwpovCWoXZ3PVq7UTV+HoB"
"UNTI8MD8v-h9s7icF7PmclKFWq+z--NRzOOkJK75tP5N+GPAz9OLaId4RYUw4en+MmJHoZ-6Hlyc-h+1FBc3s4fSY8mFSA04GtN92k+j1iTyRxhiUOoS3w+vjpSlIcrga-JDxdit7Go9giFZcIeYUW"
"8P7s5l6pr2eHopcyBCl-FXvOdKhS0WDODEQV-Xhyye6wNUlebyFeqlS+j4+bdjNjT2l6Gj6PKwfwW492rQ51pw2KxH05coBzNKmisENQQiRU6-Jrgl9aTSfMAX5QOmU1DxrJfPtT8CiRF0bYiXerYQ"
"4eKBtxs30OigUbWytJsm4OVhwBJGx9PhRAII+RuIQAeXKtro52Dha9XMcENidTjVFUqdn0ALm+tnJCmiLVpQzOFQ+ozqjNbqPZP7gShe3EECH2t6ISyOvrg0q7mJ0IwKoyp3Irne50UNQrS-PynPFa"
"SL0HUxyoE0SjG2Cke2MAm4oKCACm9yDEeRqItzLXzwwYKxK2ahAektFQ+QmaFY-gWJ+3DJKaSO8TFQjLLro4kIIRB1RnFIAyVLRcWh0ZhWbAj4faJj0S0n69baUsTGuTU5pxAaCATv0YVYiwRhExDN"
"DXAaWH208QUfToS+FLNQTVsOZwAJoKHFSdYtQEYzTq0sFQU6ldFIHwJg1S43g00Mh9LIgQFwyUmdvhZMUkVJKbMAX+-nYRtABpUm406uujMVJWlY9S6Fx7SIXb6oDgUJN+iBo1RgG60cstq0tEVg+l"
"UT8IKI40pj2CqX3t0gUhszH2G8f4rd4oD2AqOJLbp+IZxWuolqg3Mmh5xeZuL+mNqaKmipCJp2j-ZGJhsataFqWmUkDrbdDlx4nAKgFOUtNRHldVDPYgUxGQx3qK2QUK8qR08iGXkGwy2XnmrSHFzb"
"5jHmTQiWMnKRqtK-t1CFA6jicUYZFMth1c0Hw776EONIiBYNlAhau8FQyxZIgZBVMQbrT058eyZgoq8IlA8GllL-pRFQ7RP7A4S4qWka2bxZYEDEFrAjH6tysUVC2xMtaE8fiC2VSFWiCdN5Q4B0Wi"
"WpV+6mVepydMVKRmHEhrtHotVn83gK2KVNX5sS0fdXc4KIMy+VJTXUQDpeWqYyXiXT2svWBecKQ0IXBSZqaSM46Qb4w9KFRYesUIn3BzkbHYLNIY0KAXxkKB4uDkQB6Ct0-Ug8dBQ7R1YEySUHK2xO"
"YFMx9GshKeauakhHHpYJJI2ms3Wto9eZZOFwMwMYnmnrZy3czQ52JBY55TKCu4tEE38vD4R2mmH+WPv7qcgnzFsHH6iSlD7zIp1sAA3bKEthVEaWwlo-0clIL0N6DvqDgQlfW34xopmIYfFDanr4UT"
"MKAJfEpcGZvtZSRApiAZCR6qKw9pnABY7jnJgRVUasPCbcA9xZKcqE9Osh6J8Wn1FaHPzupwBpytwMLUYSApm4N3fgDLo6BDHwjIhetCsbCKcWii88uDTxEKqhME6qwrcXKDDGYOw+dSCxT4Cbzo6D"
"gpmMKVyk5pFlWlZHAsQNJzoYr0Qy0pMZmhtnLKY+IGC462fF1fbjTuDioyqmQhXoLHm-+-CppY1k7xHa3f8g7ZgYFUj-1ZZ2Ipc2cZKqZ2AFBluGvwA9ZHqf-8OuPUlOi87nP1sHl4uBz-6Y3ExHMP"
"oewh9jiJeD4JfYjrZD2YlP-XVNInDIzYq9QuRQGOdXXNGWzPp8KPiscPSASJ+xAuh2O-tXers3Be72ZXDieBJVueHg73w4PlRL73bOe6QWFDDmkKPslaE3Cr0TJOINTX621n7e8nU61XaICP7gMdjx"
"xIU79gSTbhN8bOqwNVngleWUOksZxCGxPQwGRN1yz4DoRwaruY1x9rXQPcQqBdJdZrsvE4O2sKxMbIV0Y3O-9vA4JuNJq7SEB5qGyLzpOX-8GSOvlYEftM6d7YmEnxPRA+Ex4UW5+f3c0-hbMTIeNy"
"KnPzeBd-dUzG3-B6Xyxtw7F9-6MFpirHzu-U5v7ObpvOSoOmNrwYG1gOMOTjduDDxP3-MBtLF9xsMbuPR1r3L6ERFfxkfX69KLyoBf4EizEUom+NzjaHJ9u5yFe9bW0XTpkRPzL+8M8XmkVZeAPKvo"
"3keRY9+jCjYRwA2V9ENZ7+8o3NGNwsaSr6tdWD6KUVVXG4Wzs78ankqKQ5IiRlCJeg86j+eDopTWj0veSy1sHidbRZNjIYx9yCESn-8NYcphNGVCWUKgxEVvX0--ZD1MzEt6OVTm52xwqkEeBD-GrC"
"R2Pw-TZlWg5vclaXSbx9cD+D6ITEfI-Dwv--fsda9P8v+HLkChhY49in5Zy0r0tYeMnzf187WqIgBy0-rqP3v9P2p5hEHckmt8rA1cCh7eFNpncYvH-goSfKxD5jCsqtdqbkoPA+rf7H-lzeMnMw+n"
"PmrWomJ0jU1uz66zHfQSRp-jR42Ny9DhqUJiUArqn2r3-9qg1JEbMrT3qfjaOFolWht2hUNweLhNbaSdWfNXxBkypOJL9n4F8tHEErdzY81azQXvbt0sCFyoJptSJQ-+Xhw4VT0aOAbGYGqi2s43B-"
"9lfiMKZB+dUdgTuBKxVDw-6wC1eJ-k8NeJIt83YjWY2B7J+X-r+Cs9Dg+Kcir0EK-m-Ls8Qc+QNZnT-y8GblUULgtwrq+ltb0JB9e4iZRufZ8LJtw+z0HxQ40aHmUueViw4uhW4PmsJ1qREIWC9L5Y"
"njeVhqfHm5gqfhCs7M-WxVIfoagBf5tYGOIThJzRez7SkTvQwUy0GPQEmc2LSofqDG1ciPFuBq-25zuNJQkQpGV43ZVFe5OnL5Kr+BLxDVh5t4D28wXZv4XQIE1j1R4eTCd2eWw59purgwUAf-hijZ"
"nMbWg4mVM9nJZaN2YH-o2x1U6wGLoZePE29gmdCnYDekrU+XRrl+RVjtRtDAxydwT5vo3JmLtAjf+uHdlTPzezHS69W7OgYPN+jy6OJp9NRkX-JVNQ5ErA+Iv08Sb87Z4XKWytB-jQwwLhGwjW2VkL"
"vLDzVc3r8Usl7QVo0caDl63S7OFw16xJFbt83Pe0HKUq7C7i-9SLszBr4Vr3kr9TGhX1sTieJ4uQpvMs9x-KkZAMDaXm2sGhmmc+5uMQzkUMIb2eJC1tPhDNxpyRNBA4X-tvdvQjXTKT9ZzY5TNfQw"
"oAvauHSRdJ6GTMoFv9GREXEs3HxGAqrx8ha2wfWn-kYcS-RJUV5DRowaJJA4yOMSz0lWbIUzXL5wbkV6odaWMMObxuRBs18EnniD9uND8nRoxo0W0apAmp3MCEgnqcLOkcmFRXxVJRYwScardQVplU"
"YIjkQJCWHKVpyvymlZJ4PoW8lB51dAjB0xPEiwRhP5XSWEHLZmZXUCq4t16DrnqyaBu1pK5yy4ngHkE9abIzbxBUtLCTGiZGSpXMbe7NnMAd4DT5MJBQMQhwOfc48AwXRARqNoEVeutswtqpFe+IRy"
"QCvjEEqJkT0qDieZLUSplLqh5unvrx5y9qcd0+7BQB--tlu6W9-443aJzGrDs70ss+d-56-CqQysvSuAWQoVblYVqosFcna0OeLw6TvFmfS0JlmBlWq-nu2dHAHQXWRJi927ojHBGSsLRJ7eDt9iM7"
"TjC+WLL8Rq5K5x8GE71o3I63C4bzWNTg43F9huX7HNeZe0fgfIi-f4HnlZTnkRVLwLc3yLXr1uG8zPsdYYnr9zx38r0dbdKFzCePjPVOLhby1HwszKwlgZlTFWIoeX6bFLzDP--6BfJzCP4uEE-+jW"
"ybVOCMKAdcO9OJwOZg6lcRqQjyVs+TciO+XhWUAnAqy+5ossWp0S9qOfq2TfChaGWefhzhIqDKz7gsEUHWKfcHQ4r49S4Bq2oSSkh6UZTJFBLxpyyWSQR1bsxD9oXr0F8PSGF--iKLF8zpiUIkxc0K"
"RURAXp4OLEZ0EcmTTNPlWaCgXAQD0jiwrDPUzYbXPzTRlMNoXGNjoAzfGyyJzRmDEFcxgx0FCUkXj7YqqOQmULo2EFE3c0GxIg7IxMGMwCcCpQQQoxBDKkmQB1Z1glDOHzCRIYh3fMiGKXwQZkXgh+"
"FgH00x1kvCoJiVkE7Has3ZC9TFcUhGPpJSTMB3tAVUQ8IaiGRIl00wYZqEMQ5gwMQwCm1jV8kHHlh4h-GP6PDQcO-8ObbUrcET9p0v-5qR2340jNM-9WLWmFDLdaVxUw4s2BMUjdCZwMjqZeDtU8rA"
"fscbCwnItbjW-wbXEe8TRxNcCfBM4dOXYzVoCUYDm-BqmKyJ+YS1pymbXKsIVAWVComp-q+JVU8DP3mQyRNJuNyvNqAHcGHheT92LLmEIf0jdWlW7d-5V4ngX4OJ+GdsQkqDPGitvp5NG+sF57LZ2B"
"4eYLgmcCBWubUEwvwtUVjfn7VrXjLXgIruZuhe-Qnm+jhTCaRcClFv4k5Odow++rumZwNiF2HuPUb4N1SjqcfgRVpkZfY25pu9kZz+rwVAtT-9FjuqNQcHoH7GUD7sCebHd-9uDYjSDTS5FW1hAA1s"
"6a571piWb7+zBdKgUfqKP94qPUlY-bZoOlfPK+zH3yRev1Ul9XHiHcmlg-i59+02xUyBMWmpHo0YEqPTjVBiJ5FO0dmq24VbuH5MLe+njGVScvEn9sm72UQP-+Itmq3rZXCuEJ0ddyyR0tBJomRZSk"
"tUwA+UzXgpUHOZme3L9iHkL3YUyO21geNW8OKJ2mdiChhLat59f0+c-8zIImSKjXAFPTnJTwb+zbXytKc2rDjW9vGPsdXDFzAYMlhh4mwVow0BKRULoRoUGR-GqEaoSzELDl2T0si2OFQQ359mmuIO"
"Pi76WUwiacmop03OaYdpaMxl86HZuz1aoiLigF4dHltvcpEka+szX82Whjxq7k4vBY8qPdYuEX4sClUSFgMQSkvUrgYxCmIZViAHC0Xxb6zpgxtYpQQwZVIFsBfoIWpNkpCN60wRIFYLgg7cSUiClw"
"mQkrcoqiXNc8aO4tXwpwEzHjKkABo2a1tAUBcbO8A6ikAB9DrFYGBQ1VCZsHnXNG5VVH1ryJD0cDeghxFUmHJlGVcrhMQpJJRsONq1F8PTAWiCrwhODGkwC5oWhlMrT-wLbMFS-scdXNSN7n-8Gfml"
"0F3d4wEaoXj6RkLR-99-GU1Vw8yXsjH6WtSkRBvCwM1AT-u9Gzhst+nBxoncXsRH-9vuypHJR89biwAm6Pd4t-0tsGGL9Ewj793DerOuA4x8HsXabOY-mviacNzP3NsFXd8AAy9TjORuV6MUNlwqTR"
"-JonwWrvnQJNA2u57Wdk43blueqV1KCxcmcyfDxuAPtgvTXUo2RGqQNXwCCrxeAISk5kDiRyt7auVDwlINGxAI24A8ZpehhQ96xFuyZzW6Jspny9-OORIvsofPwkG9eLzpE6JPU9BdKHPiWOOh5Pp4"
"9l5b-24FvzMo+xZh5VbJuLEZOCx-7PBGfXe0Rx5ahz3SbcIijNdpmIc1Il9aSQYvwuhj2t2jl+Kclg2CJFdjBmiff15tqJ1eTFldW34PT2KhdGc4V-b6OXsb2m4gDd9WLoGbG9aiJ4fKgzkNSbSJJ0"
"bjIP5523F7aXloXA9eVNqepb92bcxsDq5dTHmnnceJlc65COAe0vv-6FTO4Vhj2ymmTxUvi41SlhcYpXLmYOf4gaTpc9K2WlgfTz6ZnxSCd2sDho8pf7fCw8afMTPDuRG5gbCn49nu5VSGVzkdpLlX"
"FCz2Jwpj7akLwRvk9MwL-8OcH8zexieBi+dIsXCL2P4PV-9HTh2KlQa4LjyehnZWQrUnXie4DztmjhfD4F3Tixb3jeva8XPp9UbtwQmZCEhQPF-BzRczsziBVO3v-T+2JYlcTpFVKOtuB0C-C3jKXJ"
"r7CfSR69iDNjTT6+3N0sGlx-cRB-XtVJvo4uWrmHUWIOJ0IN3q+pbvdHh+h6kRmhJve0eXrEmux-H7WYPAOH2b+hXBJjVCGMrocQIgGF3YrB3GddXxGcnJxDM3bB5NAytcUz-f4VbjytzUHkL3GY2l"
"BgBTKFUrd3gReMlA0I1r21Xl3JnBkNK4jUdeTf1H--x6dyFvZvzwUHZEfXoucePL-9lvLjtakE8OHVwiIYoYqXYucJrnVY5nf0H5exlZmM2Pfu2eTBfJDeww45Kd-tyZYTMGHJrcVz09ujrdbIsQps"
"USvKT3dgG+WohnB71tZ2Ty8zPMycTmx2XcWTVLC6n7Wb4eZ4aD3--8YNyfcxuP9UsHVT5vViutQWKdLeAg5jp0Wdu9Ctv8aBA47WwV4ulQLGoY0KRUnAAY-VVSyAPIRcl99-WzYOy-xZiN+S-zbmhY"
"18rg5i9K-TEuR-fiAwww2qPOdCme4TY8UIFX4ITW3YXWv6W-TvaJbv-RE29zvLysyzIwVZ5DFTbxf-VntTuPefJW4cPhdjoCO9mpyBNyTsYuvxNFjz5twLjdx+lGld39Nl0Klr9++1pckvv6J25Jrw"
"ZhHBH9e+XBd2Mincpj43hLTBI+ZyXJspyJU5yEjVe0bVi-8MiHlcdqEnNL4G7+Tgy9JHqGpIoq0b62wVP6N8migPtzWR4mrM2UW1+DGoXWqvF2kXozcLmxm73AuBcWVLULXYC4hTTnNa0Y+1xX+Lrw"
"4n48XIUidmY1xUFmhmrR3Nq4AF5bB-ibzOvjSaVR9WBRlOKOMVveDyULA+VlwteTgUv-34Xk+VGTN-KGp-fa67mViK0--PvzzGUPZgK4ImQw5YmjvKAchPM7vL0x2zYfzMKBzI9vV9OvqjFU9SJUBI"
"pxw-Dnm8hF1iQpbhfN14co8GgQ3vyLSzXi7ym+SMPNhd9XTPw-x9ReF2IWHDmxOmnBG26dTd+X5LYxQ22p7ZmRT1eFtOr889TpztRRdNGsSTSdi07IaHmwLhcrabu5onFwI2hgBD-2+JMQu788YMYC"
"UPBjl8Thq82S7G6NBm8GtS7GvaACwUtVBHjDv6BWOtMy49JPiBRBwPF6QK0Y2Va8GHNoTexTAzcethf-Bq+KrU3SsSDStlXR8G4Fz--HxfZDJkYOAZzwsB8+mveqcQCtLAs9vY8WRk48Kj3uYoEnO0"
"9sOXFi0wd9kNOnz8EbwCOKoJKhz-1+Tx3x8ZKAOGKc8ZWwDSRVvBh2P+j5UGPKx5ASmP+EzFUK8nAhnDw5PF+2XBTrQ-mA5KTQcqVSZJirybvz9qJRxYiiww1yI9xeT8rVjVL5WPS35+Rm+E8pyHBD"
"Lheodn1I2NfQhyFKqWBdLr679-XSskSGRIvDiWtLdxsFPB4uCN1gncAzdurCzJtdSZra2+vu9IzWJ6+Hylc67NF9WZmf-XKk+BldHSlI8uYRXuQUXOr-7dFgKvEfYKdB1lNQ82IR9axx1lt3bJ0+73"
"-B5WdpcazD9WB9OfLhKwZ9b-tnBw7-X7a-ACumC7bSv4fv2ZnIuQJBMPD2EieDnbfBhiWvn8Dp0yVVBelFmZBMN8m532cPNlsQMP+H82DsOErD6ou5BlVuRwxfi05HR8PEygRBbGiTwsCYhzWO1jsi"
"4Bdvddl8qXaeL4UUe04EWRfKpMfQkSyy6Ksqebh72vCPANpS1p3C2QrVCClRBov48nObmzQuTz70uBNZYWucwZRNAXnXcPVKpaGHq3lFWP-hiKpYF7hLJBXqc3xViKx--rquv-XGS8RZ+Q5jZBhkpb"
"5xwGCNRHK9k3T9EBrQiUIkEz-m-VvEVYLvU82-S5Mvt8PF6WeJyaHPGs-k0Q97JuIzM46ZqTFzWhz77EXolT8wDHg9+5D0m8hA0KBvnZs3upi4-2bdeMU1iRePOgM3rlYmF4a+VRm8yw40y1DVp1No"
"-Ho+JbAqOKEUBZsKl2sqacGexlbmt168+NQJYH2CcmXhDTec98G5kW4B0StzLOLgKVEDvDNmzMczQCcyKX8n+zvIhAtfxGy+dw1eSwEoOr4POVG6YUp9qN-9VJ3A3NJznN8BdQUXrYrLn-tm4-brdb"
"F0nk4l7B1NhbrDVoWVCqNTFJvEu6V3cwO9VT5fZv5L3gx5hXEz9tdvJ+T8WWHl3RfBKow-X48LgVaF3In+n++tYkd1gDOxeXLPHtLK0EG9REal2EjqEX4ekFT6ZYsb0UZsvBuvlNia2726HhEdrdaU"
"V3bnZyw-uUqcwiNjF6f-qUuJSX1+dn8DZ7+SM7gYedH6AUijwJ+fadWmz8uJlYO3U4cHj6-JkX2CLBsHEwId6VDsPC39vKqZ3CmITPvwujIXz-IxBqAC2kxuRglKdbSk2EyXDsWaMx+zglbaojiMkC"
"oJFgNIrkfBznzLchjQWoFhFBQ880M5GCrw9AILhtoDsoZ2I6LQq8oGzF6jHStfLisC9LE6TBmVSZHzMWHD159+pGVJfD5ngooQsmEDLGs20MSQgr58JqUMw9jEx0SnGEoMFBLGo8RiNmBS26BZUALO"
"YWsBJtfBp6pxnVqrHAs1R2cNQHeZl4uG4hm4ZMZV7ATeEbVTCbjRDHKS8O9SZvFCxICWMv9S-v7E0zNJUNKBCBLyOP2cHDz6idQNhg45FB2pCWBs1imZFQTZUoMClkSdnYBEdCDwa59fM10WZEDNg5"
"MGUFFp9l2HM-9El3ha0On6kHzt9JnNyt+Ljf++a+ZM42JKPF4qBPlbBvhmwiNal0hZ+b4OJy40TII6zsq7m2-TkefllFb1jBF+mbxU4OFaFbiROOv7-R1O4vkYhalsHYyFFOgHJonGGM9yreE25u8v"
"IzLnFEPqd3j8vFE1P7xvXgbPW08XM24NqZ3WxoATHm3dB9HQMmr8RCjazYIWGtvbFLaB6PgNepp6Kx0g8rYwxXrgJTHBhaWZgZiUMFKdlSC7tPyQ-+Cc9jvS68jP0Oc5BBz7SNeRgj51tpQb18hm7G"
"kB9BHux1ClK6UOi-Qk+BTLxAhsj-4sNTkcy-T0m8bmhEcfcnl0f-Tj6hvW6AOhZXi5UXEiOZcjeQ6AXY5I5HJ2urwTsZPEr07afL9PP-DWyMGIhJ86bV6ssboMmtYgPHP+vzaXAycAFyeL4tT5kq+I"
"2lPUVmHtUPWZLDKqwvExt0k0TxStCdomsv+yLzZR4D+DdqvVZPcMLB0Zt5scwUKzzDQlMs+VM9upo2JkBXmKyN+DY8VuQ7pfdJqYXPNcst1qAKNZnCDhakufVPmk-i482ZIfWGxYxOfJC4Z67Th+x-"
"VS-erb+TmJQ6PXGhGLfCWcZG0N-X4uhDsLsVjA6v-7KyvCxiNH-5HHmf-hQ9FRM6SN-7M+vLWPskp1dPKTaMsb2BIh7HiWP-bltY+Vfq8YjIyn9Pk+T7vixBtoq1-A7yoJQ3g79HUNktx35ff-blnF"
"M4VyM2NTJatamYnq4KGWGFbInmeh4MGqc95AVMQrwcNtqSrfr-j7NWQvyYp3mtNcsuF8wu1pwqXs82I9FtwJE-V5U+dz9kedbawFcDAwvX5t0XvcChncMfCyKmLWx+2LNYPDzWQcrAj2dGvJuQ48TD"
"YNj0KMA+fFeMkIwcWLpS99aIVVNHDPzi+tKwLy18BfAj+D6dSNY0Rl06sz-6eMWdKl-B5WPG3b3JSHw9XF-9eSuugdB57mmTEZbxcV6g1kGfu0IVGrotTY0hCJ5ka-1fTz8MY7NvY-O1aISGH59WBU"
"9vh6Eaorv-p5s3gaOZJJEr2SLTZQ2O+XnuyZSrOjQGTZv5XG-jWv2WpnfNwAWaqEX+PR1YbEL4CvxXp22vM8Rox+7pcuTlPHpo4CzswtpTLi1VqlKRjYtj-znSEbA9feZA4BUfwr7ZV6hNMZDtJlUo"
"bOqcfsnXr8jMBHT8vO7Rz5CEe2dyyXr4NBRxGlgCQ8rT0lG4S5EyYtp5OvgE1nSyx0Yn-xcRtydHlVKJXXJ6uAtCfS-9fLJncuFFiB-jpQomhGlQmuoSMtSP8nX3Wd9tAHhcDTH+Gf+LTxNHPoU2vn"
"1VsCP5fXW5XHEZPVUy-o373KnZl6RCvi0sJge9L3YmabdgV+pPTFm64VjCwGOHS1ubKJy8HR5zf6otHyrFfC2+LkqKztTGXQ5ZM63XKVBnxo2GzDL2bd+JEBQlGRk9PfBkAc7Uj8bVBbq8q8+O2pJ4"
"DsdcfJQrZ8Pi53u5iuytSI1MCvXEalBmau-NLowZmegYq9wxMPFu4VC1rDDqjWG41ngtxYcLVOOow7n-4YBjsWWxxh8iKP8XgnMcED-24atTL5l+0fZQmS8g6VPxvaehhYkVmz6ZuPmgFWOxZsa8f+"
"D4etwDHGoEB6GbA4-Fr+FRn+-kMjYP6vfgaSFgy1Cfm7CemKZgw08MqDd6inxZVE1sbEEjQrLQ3boSFWefqWfz2qIa+lQ2eSHgUbQVRmd0TtKfJhZE8TA8bN65Egjh58jO4U9UfWTZ154KuRUydSCK"
"IfwWCHoobr5GrSpjbmUXRxFseQDNp2tapAUslWrYlDj102dm3GSC0rG-45kWecF-4gHQTtLWvECYPj+XgfDL6utO5cvS--m7Yq2lgiYQfgRoUqWRl1-A-9suOerc05wZGPOC+9nPETYkhQYuBdn+L5"
"2DQmj9zpEv8O7-weubW4cRYSbdXD1-z-DX7zEvD7uBpufXu5He9NfFKyvz7bR8ibMkqYI+TuKeZy+FG0qHxCZRfOp4BK-l5W8LN1RRf763yzeZ5KmDNCjcH2TqybV2RmO13PL5pmhgwciDZdyO3-9L"
"EwMyquVctGzcswjMoDQek9bjv8UA-HeycHNiKWVnuPv5aM2pN2pzkemhhosYlO2BbzfFAMlbDJJPDd+Xo06rJxtQGrYWCHXbLg8eNQmGrRiKfx--5avdytYuG5QUnVpj7GO9k-+71SNHr9LbEK9GuI"
"b8jUnNE41HAd52Pxcvx5VfOz1rHEyQm0Pr+SNx8kwGRNPMAk-Z4sXYzzfFwSvLxfs+TX3BXeaibmk0jJzFyJYfDpwsHQgiZWPm9iDcGqDz8S9+ngbV2TAcyfnw9sawMrnlgLejgh+YjmafX2NzNrdv"
"Bn-yntXG3Z+B1uLvRrEpCQ+KMbwV7UIMPnVvKYT-r6bunEohRTvFSfqX9Ls5r80UPFUYJu+TzJLM-SnPGcPHk4TK2RliamO175yVs7rqakjhWljG2Bq5V3K9TNhi4scvK-8NnB1tIUrCdWzChS3PFu"
"l-+3xzJgeM7nkZdvIS9Sgm5YnF1qGFk36vo2MezL9VjC1xaun9X5dyFs2ErFHDVGq+zZOzoNmOa318X5ftlZE0mlXfBMI6mFkhHxjQj0YdyqcIHl87TVj+tqruZHjwwMHJpf5T-sl+Tga11fPlu3rf"
"V0ugjM8XkkH240LDQIyZLUwTir1+ZwZLQW+4fzHdfMJdrD+wSlJD4A0-tnNvKQmmzVjMbJv9U26lVzlUOfxOQbZoFqjCac6P1I8PlCqXsWjxQJfhkr0N78XLIUGBJSrzYdwUm6RFvkTP-m3J5GZjl6"
"wGBH0SgvAEgHf+3jkRUdREiDt4edL0Hhr8icNEv5lSjk-PH4qKUInoUZeGJ6fNT80nEZ97ZR0AKf7PDb+Qzl6YnQ1Y-l+HB2c2VRMN1cPa-laU3Oij8cOmQxSZFlOg6FOBSyPlhEY3ZOzLvjjuDfx7"
"vn3NNdGPVOcBy6XnAn56Naq6e7F0Wirdz58bTnIC5E0yE91pC1vTBo7xo0CfHHkPSQ7QcSGGjUvzY6WZr5eHPojVyjwoS25bmtiRwjK+G3SvhzqJX85ZDBUkN+H7IgRlKApJmYZPku9pIC-BXBdd-8"
"+dfcibnF-oQxceMN1Ux2nv-VxYtmgVi1jsnN0JO4wfasZT2ViEYLdj78hWW2Ba8zHY7JH9-yy4e-iXQuQSg2X7NtbxPHA0SJ3T1-sv9luTZvxU4YNTCMjqY7I-jl12Mgff1eRupQaDWQDlm7nbm70n"
"PXhR-w-p9cqSFDF+-XqUVak4JbVXLoo2ZL89at2z+YHwde+6d6KwIWxacB7I0DIwCsoBO1W3pEHj8Fwg4RCPk9MzYaDw68cH5stpaCdKXv1EGUGhVJNa7f7H+6pOuc1Eoevz0w51YchVBpuY7vszMy"
"BTCqulWv-jyDEIELJsCTgtDiuscY5L-4OavZY2HYLUuTSiiVSoz1R2+-OuScXz5iJrhOB8B2vzSPRXml8m9T0N+nlxfR-XyzOFx9HFWBj8X93lzZzdQPByreviZmtHqU2bvJ+LPAMwu7iA4oT5S-eQ"
"-RUV6vlKLn7Iw-z1dc6KTCi4bCYQLHaXH4eGpHl7DAccepjGR2HxScDcCMeSvhPQbeQfnY0TgLJ2CtKBpjN6gAxVSFeQZvZsN0KOb-s5QzlXa2hOmbrN1WdWv22V5cS6qhGxRWCFrKAOJxN8xYZ2Gk"
"Ly0+5eRm6ebwWZ3-P05MY+Knwn9nKWwURb3VY-9f04pvk43hiM1cKFg9hoVWN8g8tGZd3wfRBx0Qqml4z9rNd-8UDYA4MBUL9uafOtfh45eM+z0TUQeH8NXlyD7Q2NLAz2OAkRAbC2aq++IpA1a4mj"
"ar4kS9iCJSPu3sbksc8Kv9lLn3t2cY-wzJnPGKyM8HJhYmfNa2IjoEzy+HoTmpl2jpJUTqTMGIL37kW8GT53lixhFt4ddVxPrMIRH2btrZfx6nRPkzLeYXCrIybm4Db699O3Q5Y85qqGL0f67DOrZ1"
"nsrjB-5a3IwGdJ22EjJ0W7lq24H+2OPNH3UQx6zs3Hkl8a3xv-ZzT05OgX0ldvmZhvoHIXq2o0hycZmyz7MDJ4qOZClckdHP-28fIn4ZRtLv58e-m-n8FXmHh8cY+BZ+3J496OMvqrduiBOnQKmPKw"
"RIPhkuaGTGN8npJQGuE6bCmfTuC2ezDl2f93O4MHHRxVd20OU4VtTwPPkyuCIFQZBP4mrycMwHVp1vG9eUNgZzokd0dobEkPyRMZbvICPeC-1xJMk-bNLvZ4nIPuxmCpaiHkYhUkKODMm18tEvp2do"
"OEVG7v4YW-up4X-yJW4ttqUE6Bxa58R8fXtTDAyf--XHILzE0Cycqo6Ykhvp1v-g4ecSOhbPXlo3G-gZwQ5GBgWHx9Ae71+Ngu0aQvAxRs0-8HRQSyaUngY3wSiJv5fXz9qPx93LSmyfy9sjQmnUwA"
"vl5MC9MZOZoTRZYT+xepSCWbVs87pElrKfyYB1-pn7Qv3RMN2IDBLwSYmf6JfImwvswHgm5GvPYhF1ZApGEP0--4wikYSNnFMgwR2AYQ1o+44Gg5HoplH4Z8lR1RzCr+7Rf8fKJrDJPt9oTNCsDBou"
"r+LAAD0g5CHqwfPOfsxdRy0JJ4ixlMWVh4sXiJHM+owCLA--RBNzN6qfnD6kqVkSKFvHW-+L26CUGoGMxZGnEfW6SxZUKV3pOIdBT8PwqbFVax4Hfax5f6N8DV7+Az7RHNo0rf2bMmZ28Hb26Xdu-Z"
"0TphIxqim+YEpCXkTDRB1a1PvSBZBeP6TIVDMhpEY336GpLfD0832VcWBalSYo44yOy3ytmB4O7AqTzM3bT+1YSyJKyTnp8jALqKyO2lcDipBLRFOInqGFt2H5dE1meNNZzoisbo--+CTNXlQqbTh3"
"l7h+u3qKc0t1DNkNi0IbErbgccWVZixYd4vExFYOZkYpM+FPn1Zg7KIH--gpU2camniD0BBxzZmnDG-+bw0FqdaOwjoq3EOxaFx2knHk7TmCT92Ni1cA+RrNhW0-4+i1R3dAPelZLAgvv2W+A-sw5S"
"3Fg-D1SKicEqXHjp4lQyEIvJwyaJaesUgYsvWulE6COC4p+jCNsixP-cR+eb4IwpEmK6bWJ49K82D3RyZ8GIJhyZkrDxseC1Kv0KTsosigthJvuFuDiZAQTsAUZHLkoiQ1G1aaQ0jdxcdvLafxmoUE"
"a0RpgIkiBW8HZbowbA586+zrqBWbrS2EQU0pLFO5kiq2oL2HOUw7GB-902eNImr3gQIhysrSAgVv-f6LzJERHWQt1eBV1JB2jlcoignCXZX8FKrkwg4WtFEqzvn8lHqq6m3xi-b3AX-5MNPoYN2MUJ"
"LF9fPBMNikSh8VEj9qglSjn8UuAGluR0JCxudRYkVMmi7E-mkRJMU-ED9-P8VAyiA9DCeWvztirA7N1iqXCXNpsUKeY6OJNtiAuitr5RAyNM7qrXAaG2uvvClSZ7aR6bZlECexe0+nizTTuCRIwCMG"
"MXlrRc2PRNl35BcXEGB-KA1yyBGUaZ8RYDqKXAnwpNmSdLgR5lCKWD--TYioUIMH--WjwIYRZtJ66p-7vulSYQiZy2Pi42noQhgXNCXA1s7xMWh3TKs1yU143Jk4s-7fBSxbsQviXL5Bkn-Lm09Lhl"
"wZgIWj9EeKJIErxQwHTKEqlhRY4d2TPBQaEianhw5aUSkmuhH90gwCqFOxfs8XrjHohH074ImPKmTxPXuqY54Y8mGwVhpXwADsWNUnkML5GBOd4Y7qjaGQ+uCKQdLmy2ixkRQUcNWQrZzYuGH44Aqj"
"qigkMYamqvTk5cVMruIImMWY8gEDDOcpAnAqCPqxqNWTBAoWaE00OJ-+m4mBWDg0JtygtzWnK2TP-9-jolnc6jEjY5VTZzJhC5kQZplQWuP696aWjIA8QQK3Y9toxTT0NW8bbDK2f0csXIr8VEtNPP"
"-Tt7+MQgOU5XjlSCK0jBGlkF0xJ2RiNDWQZtZSwbokTvmsPUdNXKV+aF4Y4w1g-TBSSKtayonLVEsmsKOyWJ1Eh+FWjVzIyYax4o8jk5JhJk5zjCwYlDCoN5cuhlllLn3lkq3F23xcExMhOpXnZRvT"
"ksGH4I03HIZL3nQFq3XBNDPEkgB2lmFhTHYGTq5b2iS6UKMC5-++GuK1PV1KIrZ8fCP4FF7-39VM6DQCyib9TGo9KAW3C7ygVWEpts8MGPg3pml1MfH38r-NHci6Mq7ocFsUNf83HH4Gu-knoE4f4N"
"cqkGy2q1hy1nJ0WNffskO4pJxJKg2fvUVJlSUs81+feDrypdaL92TPSsBqt9EuMMWVncM7zerIyTXVCK8-A7MRwaFw8tL0sseG1YHOH4Y2ZWSicSGGojaaWbnyCuoBJrT7IFLhyarnFUiERlEdaoRt"
"u3CzkSsvPgc8K0jAUucHXSQbrtCUrFSqsCg+1fzZ7GGXXjQw2ZX-89KOCJZRlRakKe2gDSBZ-+Lnjhg3CmCs93S5fnJB1dz5gqcmoflo897RsqFr9aPS0wv-D1ZVzPjWcid11QC-y9+TpN06pDKO-9"
"uS3nbM66ibom0HJQjGHbVKm44MxxUkbg4CYD2sNtgSPw0ZCe3flQfzc3ZSmkrxdVRoqoDzprXxQzNluOsrJh4WjkZRMDDzzeVCZRKeFeDurQlhoGUie8Y5eG054roadMdlKRcPydI3VnMnUWGKEoDT"
"aWgmzC8fPGpkxkw3ArvVadikl--gb3aNAbP6PUr93z5OWkEXKEMFqMMa-wesgdCp6UnkMeiRw3iUhPHcTz-83DrsSCwvGwzCbHZn8HnpjxhfxOOZHajMXefW-lvPSIfFyNXe1K2Y5Hm8P3NhsyzzTY"
"ZitbZP5f4+fnmObynXRmVofubXAFlufEBj+FTWtVPclFMw+OnPy+tpsQZroed35KHFT-FVNjS4zlSPRedimXNSfnPQYkyMhUGEvSvKLIKd5mEqpfcEUfHF4fKXXyXe9BCS2hWYjC7oTCv-kwGSgk1X"
"V4-CAoeprMLMuWk3Kcoh4RKDBbwlO7vStV-3XTmgPvYUfZfvi+OcYeT+Bgfvfi9eeDjNW-iJBlJMUk0kShMT+Zz8QPNWbZ42v5F7Fc7u9rs9U68NPapUJJ-gxGJt4a9Y-MbWalYgJTIdNhfF-1ObyP"
"28Rp0ssiYJnSfltB4D6HElSLuM4Bng6P3nLS6-xprOObuEUcvuePgcr5HLwArNYWKJfV+99-iYysN5K6tn-A-rdy9HUJHngO17WHj1QQOmoK-IYXj4sJgIYozlmXOWcNmZ7aeJgqDhcDCfgVDzpKns"
"Oy8L0-sTWAnqUE6s18X0ZK20uOkvAM+L+VwmY+MPeKzQypGT5Nh00ZZZmtnjLrG8qX85xEXnVIaYx8d4nm76ZungQjwm1rK-zJGpwUGB4T0sa4c7bbDoArJ6Ou8-82o7VX0HLzk35a+vlDzW6KFvpG"
"L+BpDMNYOKtsbZKmPa9Lm9n3E1mPi1UhE3P15tqOUQ6kcLiqvhtnSN86VQf6mnzvxar5OfawwB9C9fvMpthWBZ5oXRLrzKhvXdLjaVXfqp2NLdh43Q4d6b4krQ7QdCzJld-L-s+fUcdR3M9Wp3f9+w"
"d1SMljM2svxOS0GA4pWNJ+ptdnl8V2XLvcrfcDWcjGC9zobMdRcHSzH5EeM8Yr7zGeTKwQPgMdU3WAahqUWRYUtdUe2iYpLgrbuLPBaav7EWFP0UBXjJfT46+Y69cSyx4NQii74TipGfDSfQafCYj0"
"WrFDBeOwdxmdyB-L8CPJDJBXBj+16OO6ny+YGjbKbkn-tLNJiWfNxVyq5OlxbfLTPierkWl-u3NtmdfGFnnAa6mhsJfKvmVB9PVcjrMc3dHTkQNtZzE3f-KzpxDuYMMmWCEhwHnpjaEsnpGIlqcT35"
"bzQ7g9HVVk0p1-fgtns+1yVjyLUKf5hpuo6J-A-i2+SrAD3GYQRl-j52RziltN7WXlWm1Sc5FKzJPAVk7c5bI8HJNZrD8VexFtoeDxsBQexIQFy4Ndch91rNykGFZzQdus4rDnwUzWiPKqCvmsodjK"
"CWYbHqNVB5N0io8d2DltgVcdLWk+hTcEyg5OPlQV7SXuTMi7qAxSae0sTzcKzNB0tmC4drTuHkxhKQ6a4OiD6HTdrx9Fm1DjTHFn62au11uHkkLOVuCiiosmf8Shf8Xi6bC1lRsmWCAl7f-hW5HX21"
"bNRQGu3OgSwlvJeNb-2+BN4fxtLz4OgPCYSV3xLSBJlSgquXmMJzNp5JNo4UcKYK4X1ZjN52hh4XT1B-Ra+PIl8b9P9atYajhSt5koeR+Xn8ewaux6ZVjSDOuNKJfR6GmQdTP+EoUifAh19du6AI9c"
"TdBjvhTSy-gqbEQPZcR5lXCIxOwyLbUNhs1SjOAw9YMjn1MDyyDgNzpsgCocnVWe0Pa1j4VLmmAP4-SgNAZgs-wZdEhoNT8-FXcMQsMNEa0BL3b2eERK9FudnC11BAoANfjd2YN8TRR+hiOB4h1aH7"
"I7oJ4efjoEzPkrJDdbzfsa2ZZit0OiX4qs3BGADnkX9jfhUU4sCchZv7HBETwR8dNf29CApxFGR9OUTYaoL6JlywubNwwyPv7QmI4S68Pk5rh7RNA-NmNrxs7tRPCw8rKQFJYJYf9j+VKONJ28rqtK"
"Kxf4WLBQ1zScIkWt4G-qpykj4kjkJKBP+wtw9fDksOiV4I5iDh-VJvhdBJG6CSbTe04zhZZuEddk1FcYeDgj65vxZJK2XpLrIQ+aheOw10ifWWHzhhPLeXfzAgfd43CYItxuXr5NmWMe7pqiSJMth0"
"3kN7n71Mvb4CFbhcqae2kZcImMq54kyJ2uc51zx2zdPscOaAVTItfj4GjVBjhW2YyzQsfB4Tc8bCD8ZXclm5ScZab+lPKxFdy6UYYo1PFAovKuOPk-6Oj1zHvyNHp5K2Iw2V2Wp0UTK02sQ7cRyWlx"
"fLZndsoO6woMl4fPBN7i2mXwOV6+My2QjMLc-T-ycOekPF1uyfsW--K4MMsHc7TVmleh1A83OeTqoMXTFEXND4Ndx7jAvcfbTAZ9ddQB9irrr-cGNlB3PYdGiwklZd13qLgHpf6UOUrPYgwJdlVT28"
"iuiX5zJcVLCoo-4LnMqQ1+T6C1exd+fMKYJqZyoc7rPPnyNuuGb76iSrcZhxFSsyjUbkI9plaYxHSTiUn+PTMfM8A7eg6uIKY4EaRTTiufwa-QxJqib3W3FNEl5l9seD4ihaclzRfESyOg9yPA4vWD"
"32YHVmtvrhoNLeR3P93RzmBnKvEnUNZPAtT2SbIIuNNLZjKl+2tyXbCdi85ppqCLjR6zb6e3To-kUCEpIYIHJKfy-1rcxnnPi6CGDUPqcPxMF+d8uKMUZxRglGAzDaXZ7qWxYP1XLsfn-2e-3uElZ4"
"QOoCuYue91wWxuC+0wPb+a28wgLmPrOP7X0VTg0I+yNfpdnaL6Jv6DTEX3BzCFZydgGa5LwmphsLR+ekre7wOLZHjF-k+vqaKzYwkfRjP12y4hJX-xOTzBEn4Czk0lKmQ-W6zbAtsCwPN4MlvzUHP8"
"l0tsciiapCG10w7pTVHDayIq8d4zhWgLlil1fjetfPqKgldpMYoX+JmmTlBu+C4j2+sZ54AFfSgwn-tUp6KWa3wMPaspNCkoAG2IycDBVRKwvbOo-EeArciWgMDCdGWjKvQ8DDzW10gcjQ5aObH+P9"
"rJwhsYM89UQv4mvp7kjlTwnudz8qgzeGSDcUNiclO9Sw4OK93EJww3dWcQ6YRVuvLeL39r-mzzjuMv8h7Dx7nhAsJxj0Hrm5JT3+YRRqR35a8GRdOi9dUcciqc1Ll0tQYRNmJniswLTkMx2Fkrzo7P"
"uPT1xdfTH+ICmdH44-BRH09Rh+Um2KiJqcV+xSGWQjL+Z6vc-S-qVY2K6nCl76cheU34540wrzK1vAi64j1b3VMVIAF3zPd-R7qq4LkqG8bVCf+tSO1mqvMT7TocYMrADJdg-A8Z-j-Apvj8DAcLaw"
"ldIHn+afASW7wQn5VsW4evSee80nu4WGus5l6HtN-wOrNt8-iQ+aq4UGK4PufkfifH546F8JeSH4X0vDumjO-hkzP7XBzzZRhjK4EF44TxqAuY7HEk6eH1awqJALAdVqw2IjZ1POB-efJd-oPXhuY0"
"X1Z7mhtJ8ad4K+5ugacdFQlaWosQLSXlkyw9Z1+yCrTPGg5zJYh6H8yVqmFPebmeO75VeboHEaePvGx0tpTaovUeRwp-anE5780g2LnYt82XhvwN7TwHjAdFKcti6Y2mXajLqqcr5PkIw7iiVGy-Yk"
"PHXvg3UuqoumT7BnbE-06KUIooi8ylb1LjEXaya1GRmP8LdiOdrMHYZM05iVXkeyScAW8qXxS4pJUaK39JgkOlTL+Cj9n4E97Pj+jh9D0szb4hYgIzGj+7x+PjpIYtttxsJ--C-IonnEic9gWvS2Vs"
"0dZrduPLlbLyOL6QTKMIA3h8lq6Ce2fO2uY03zK1sGVQXKY3z1dxJqqjIrFYHVQwutn6kBjt3dTGi2UrGaYZ0GDAYrTcvxrSn6SBL1UjmZTVCoutkjGhaaVv3+QVH6fSXQHpGPULOM3bMZGwWN3BDD"
"qvZ6vd0uMdR2S1JrsZO6-Bsa2NoNDwEocwlNTuqZFpTIMFQ2GMnrHzPMtt-oS8Ve0OGNkNlpvGiQbIT-nx+K2M4DfZSVqgm2AWG-Wj5j-n6txmeXLObAfKSCY7hkO0g9CqSllEUG7cr6aW5ONxAHaT"
"oHLymH4Gvbzdub5FjwRC6QGvp-0tbhJSVF1z5Uh-augEIyegOGztGXUSnGFIwZc5plQveoi7qVykptaLiWxQjm1h7cfUq4CZ2Rrto70nTYvQKnvLUkuu46ql3MY0gN2sjNsuoK3AIOam6DRJkzdtOu"
"LQPPZmd2mNyq+NTp5q2GoKmakbatwEqxvFGWwCzj1fj5dYJ0wWrH7GHAxTHDwcEfB+NiBmRYT9DaSKUxnApqnhrB1I7+1fi4rEIGRgKyXrXuG3OPkOxsLjbJrwWFaf8HgFZemK0uu3eOutsmjF-JA5"
"b-J608aEj8XiiIebfVUBfPJnEl+Ci3Dqs0Y7qCNT2KTH1xeNr06HJ8CKRdnuZ1cfnueOBOT-Tw5dohp0nFi4X-xIFgwHDbAYpr5kvgraMNjwE800rHyjjQI97bIdYpok0oU9rmt59GFpJOSwnVL+q5"
"KFoAAO42V2Yx0NcsD8oI0ZbFXDGQgM9iDwaOuoqiVQUvjJ6VqH6HDQUjF7uwms7DMFgViowmhZUuNaNOMx2O4lfP4erhjh7Or+flYfpYquaZ6HT4uIbVYnp6XORoSY00xdGYSGgDfBqVYxVTRiKoOt"
"vXaTIS8-eOKik3FucHEcR-NlZRHbBcn1FLZCuQVWhCWT1H+Pl4LLn6moFsDChgfyiLJHQ4FHnDVlc3JLlkdPuyoOqjQHR2EfN8ONQ+TlqHUSaqylCnt-5lDIYKvidEFLK--A2ZjMFyQgst+JMsM0ji"
"CZRnoMcxh+ksbaakI6tqujrIq0WCeGxXdwcE33wLnlu2pAEI5H2GcGh7xcsa0jwdic42cNOUvrKiKpJ7VZakcZCf4zZh1OZGuHTGnw849irRXEt2h5tM6IzKkb-jvLLNXI0OzwMJKaKFMYunLU+kim"
"AJUry46G8XWCHeciVxs-IBGNJmqqRRyasaMmEC0q2bYmA+ek8DwEO96zglhTUsif6OEP2Zskg4QzHAoaK0wekn8V-q5OeKH8kbgqh03ksbWFhBG3UZx1Mr2CWE6Bpk4XKZacWPO7BI+t4FNV9i1lZZ"
"5HPqaj-I-St5ie0LuwGCWP8bG2tVXQN0wl1hdvko7CHFHB6iqkWvXfG+GiRac+YW4CWfwGU5xl7VrbYvCS3EUOmmDfSZwIP4iv9moogkLVZ4NeitUUKHJisOBW9pSSFgokNrFaaHRMR+2jL+zFz1Am"
"WQrMi8V5ZTiGdyS81w3tMd9ar8fVk3heYA3nWspSfac4IlicH43SRty+Z1uyTojVhPAYpRWSE7M4Y-CVmoNTzFsysy3qMD9vQYemylUfeJLiK+7vo0K0QrtdD6x7oo7EN1xcN-n7nGObgjb57jibqc"
"QX1XQNBIezgm0Qpd5bRYneuWFJrlCb4WOJ0ebawV2Tb6Y-IEFkf2PzrvBURHiaRHFh-8beojVno49mIfE740+SMCUfoJ5C-7DD9cNLK+R1FHxllMUEV4pJ36eSnqQbzHAz2UqwUsF4rYRZXLJR8M2a"
"JrEcaTGwcVrFgfC7iZxmcTCXchhp1xdxltOEwXTqI5pTYE-gWwqrAU2mzppZ4LzkgSjw5U-RA3H4ltOwMl8uiooaazBvhVJojMM8fUEBsSmhJokc4SszK+pQEkXMLqzd+LaCiTidzOxQmV0mKjo-MH"
"iX8iAOBbBwj3C+sAyUfZG4fCgv62jaLAuPuy08AtFpXHFuwewtTa59JfPy4HvvOSLXgBy1Dw9dFYmtxdbKcbFP8ZPXmyaen8f6kSd8yVc8JyVzjf2f1MLkMgAZFwfU8a9yE0SBYKjml2vNUpYmOyzA"
"zsM2xRaSNzT5l2LlZcgeIjj-xngsWqIIafrLsXfWFuLdA+A5-cM-ymo3kT2SPfbOGaP3-wJQzwnXt5qPnTJgbQwbrIVVUZQscRC5aTjEuv8gjTIukSpciPxBHddjBorVG2B-eLyNTh9jiWdNZ-iYAm"
"jK58eEjSAmChC9XROqOxy19KTkE7YxHkMAr8fn6AjX6TtADVdsf1twyew2flMpvdJASHDp8RhjKn-W93UAIgXMoXkQkdVU0v4SLRt2lBjiHw9WU+m4rMrZJiQdXrJ187Ez5+N06Q-aAWmaaZH8jVoH"
"kDj2uo3w2V8D5kLBV0Zdi1vUqIKklmbdoVnI7W8YmYwuMklmh1RKq02XO8yg0nM-pZ-Q2fAdJX+w81lTrWuY6hnPIX9+Xs1kZyaqq-TZA9peGWvH+sNsTnicOF5KYEwwCNDMluBgcfz2VCyL4HmBm2"
"SS5ZzkIS21mmoRJkyTJ0EgnzOfh0kn7CqlS-nbvlTMBF0NiEwRdrOdgjsDSrEQMucgx9XISjLKvtc2n4FSZ1Ld3LyXG8sVjjwdN+1bHLWMGLOcb8tSaSEdjpSjnP7HNzVmUoyA0qIKnEUYm4icm66y"
"AMqBbxNt228dn8c2ppwOrrClrp4tHyqFHDFIDhMFI+r8nZh9xJnd5inbn-M6EZciJG8FsSNXlE0UC4uqwv5+CkyGaykUISpsvmvIwURWVcOi5Tv7kXi8NvMok99suFiFNkUtsPBY5pUi25UVd4qu+K"
"XYJ+qkuwieEvsPb3cCJyXUqhXxM6MZtOXHzc1jBKujUa7T0hM5gM7uJS4w3lrPKxdMbiDT2nF9-gZ1xMLsbhZt718pBT+PssXHRc7g+E6GlxopxhjdApLWYo9BZ5BoWHWIbJXqMlBk8Nrro4HANP0M"
"BW6G2fCeMnYs3acydipSlq-7mBnpN2SNOo7QOsdBRT-VGLcCIE1xYyAM80ak43MM2U2Kn+gn8f9K1e8zG3p6kw1mSA-O-UzMM6pXdFmBeH-wP40tls0JgrRjLgFGi0Q8pMetioivMYCVeDJJ9M75Pd"
"VTxOpQOPJxYMnSFOYX+433MxixjdYKlJ2FzhyI9VOUL6i1kA6UX0t2U885zXL2tRo9JDSeonwtABP6udDDoC4N1t6On+AW3UmPmp7qsZz0SNyKU80fNr0vhwKxVlL4kR1NHqYWCelru5xWTtjHFH5K"
"tIrBYgtBq4YhPNBSqaZNx5XhtjCgwDTDdBnQEAkuv6tSCGW1uJ0Bc4HzGzjiNBXvv87exR8GThliaW3eQW1DRwXKm1dc0bXHFynbWi2pWQE9HF+bxB2ln0choxEbjkALZREz83+hm4YJJhdVIQkn-n"
"614BIyEICBtY0jRbBUif2dhSTaTZbnAIwo-zaDS210qGpnDz1r+ymYAdQG-AYQuHjH1trM6W2UTdsmEkx1McT1Sy+uYYVaYUzGBtguNteGhbFHElEBwfe62o1NBjr10QDUMwTpJONuIig6Kq0sknW6"
"jFYC6e10zl+VstZmjRSGP7umWPZwuriodOziq6+HHh6A22JDgrignuGuGzQyJvqrG3JUEZ03ES4crPOP29JiC-CAkeqR0x+4kQuY4KFe-5GJVwvDNRzS0tI6ATmIqaxItdQMgxaIvYjnKMWaNh9ABX"
"bcqzsV5xH5U9p9tZi6YDsfU-8HMtqLnYnhog9j-6OXQR0TjFT0JKmzkFMVSO5u1UwvH7LXiW45XIzwXRZSCdFdMI86lDfDwxG4Z13ZQ8JAkqzjLGrsrkKOeVxHRo8osN5bCXlc8lbSgnAsc6sYDEW9"
"UjF11oAk7dMKdX1vNqiWAfH9FUjn3ht11SrTlcuHPaCWYJYZO-LK2nFDW7wnYjD2JYNVg93NxVIydF5aoGi161AWjMRWSkfBMBhhGYj72aazmkwWep21lgP8jFByi5+zzEeyF4DOzjK2h03+Ne2S2M"
"hSAR8OqAclzkxBCfEnpBc6SM7OE1DYmESS08wG+HXGu3nwbaLBQ-SWs5RNKn1v27thoGuDwBgpV-f4sQulZOiJKGuZAQSyUcG8yHolh-MYnCAYQUtP8zyFpCJZTdVHuZFZP4ia4hfRdgvD20pnsFTm"
"rIJI7WCUaOrNV0dittfV1w4klVVjFwTDVclpq-i1ZgJMOZHDmE6IfMokKpuSwKxTkWGq5j-bGnae1oR9xgoxRJXsCILQ28EMhktm4yUiZoBoQkXNhZIwwPQjJpF1MaaPRhx1YQNsxZTD8NiVZMA481"
"wFpHR8pffq646rnGovDN84bJNp+cnA2X-pXOCQ1IuJF6iGqMAC0U5DMIXNY5DYFskCcbJsvc8tIYgKTNhzeJrTgTE3EioENqKiu-s-i8jvKS1wqQcx4P9GXucBjWZKrkwd2GUUgymgY+eiErnecmBm"
"V4uXuCO2VWUJaclDdDNJoPGYCuhQ-Hbc0IEstlyKjFFCpwC4htHcyzFJBI0Fs0OzLJfLQEFSrKorkiqygXQ0u3jFCywnwgYWSNPri7xtDHaCwop8Dv693OYCIdrHYDa04jcEILmo3H1SwLZNpNghiI"
"GgSNCklaLl6a-IwB7CXFAMHsM7NSeh6UgJKyFdJLyNAh-g4xVLZDB3jbZ2C2Ej3AVoHEf2O3WDVwkWlUDByyryzLABCVNJDZ5l+-L3uY8E-1clJKkWfC30Pq9GlOTp5ziFymilIHzPjy7QNv9Lms5q"
"63-R-Fna4QQiqpzwZ1S6yAMfaRYRM5wjt1gaOWCHdElngqqJDKgPKqZ3HrG2WD-HZL8mmEIj-VWrKkf16pJhKjGpj3DV0VDZI-oj8tzk8ai7AF1gOpQqBJq2YScGfxjC7cLj2+J6IMOK3u4UO1myrZ"
"ZVUiUEoX-MjcKHTrbS4FvpOH1808XnJNWsmSdhpgEwiMDjm1xAtbpwKTgqN4CaEXkyGRiZUWcWaZJnXUFUfEhwrCEGV2oqMBDXB8xBPOdFf3OjsgmigwDuPamBgOoYa60pcSm19plD5FxrtVVpUE4J"
"pMSKy1jyvxseAuQ0OwouZtJBj2PMryAZOBwFktn-9nnwkdQTDwbE4OZuJDFSob-yGFqK6fwGBJEIGFIIajRssYnpVguM4NielSm6tk-tuo3aysVBuOgYrNCY8Q0o7SZhDXZRFQ8sKjtjziwMFwRSV5"
"qzTrjw6qjpaHQM2R5ElgymCc5w9LKvT8EjzF556LUPZ4WaxEK1QycHbzGyCl5eIV5GOdIeRgkI2vG1WiULhIBOcayhYrHwD7DA4Des9vzFhOr1xgsr0QE6Rnpj8SySlZBPOQkSBBwA5jUOBB7+lyrA"
"TZkxJUEWUXACeeZiGNcXKciaZJlMFxGgn26iKSy06Q1Wrz+zC2e7nsjcDryKTIfG6snMOiczVYgrR-9ayX0F1GMCJWrMB6TMRC2GsUNIbwFQnAM3qeZKROATJohgorO1P2cHAY7DRPmM1wMcVykpmC"
"cYuHzZqUSZ6DFwnWOHUEyI46MvLbFXBHGLewNZVoNcurQlNlZp5EAGUkfUB6KAqifPykdwSD-xGRWSVzf5KwVa0LWpRz6+volPBuciRknMFX07iVPwG+JRgKOwDqJmEovl5ATiiBVi0bXhZh61HoXK"
"DfWZWGIHv4+1P6m25ETcK5ZhQASlYFtSn+Ls8EPnI0scIQBbMKmlJdRw2MSVbSmc4d1zG0n3YFTQS1GF-5rT1PkeUpQ86rPVl9hKYz8D8y9GJhMRqsUCo-86kg1VEIQb5STR2mozTC0xEvbLIErUQh"
"sQ1Ir0nm7qIjpUaqEeZkCyWQ2GiP+I4pS2npKkiMqFgD+rAvhjiJnigKUtjDC61EfUZyII0ah-sLezIsam+iKXAjTVI+XY1y-kMecb3UDj8tXa5RzE2MZky8pbLsTVKcyhkR1IQgF97jSeKoyyxvaR"
"cYvgixAzhoQZSqYNKNwCppVQ1Y0yPW2U3IzStROaRcykKI1-hYqE0dFC2jDBxzfQQJvMJtrT-09DIHjYZsJhNtE3S2om5oGPeJXo0KscwmyHW1bAR1NCHxesvcjnVcjxcpkSzC4olTP5f7+PdYqPA2"
"whBT9ioFxBRBPTlyMBgMVfHjkBTwy4sQtMHEM0CzG1BfKQAgDXy0h6uMAGcor3WT6qQi8QdC1EJmzNgPj2llpgU6ZrN9YJt9PJLgiG4BvWnhLXKDYF1ADaj9MPf0LByKwSAwfeics3tkHMrpSspMUt"
"lBYJrgklgnPEIEXJk9ZAn5JXNjwI9ZF4tTExaKUokwl5XSVGJZirZlMJo6AsmJqnOcn8Cbipic1iAxjh9p+TIcoRtJA9bEsdJYSLpiTZmq-l1rOBjDbUTMYoNaE4B0qJKzAo4BkHcua4SKRUoIHhGg"
"tyyIw8eZLTazk+GOzi66qfM-NgzWchWlZjA1D+ln5MkxQYSOHh6mexVg2lDymSThwFpyYAFUJr2y1u4log0uvk3lU4BfcLMQE02Scq1Cz-pNJ0NLLAXYWGTPY24XKGHGRDKWgpIDCTTAxEW5iDkZFC"
"wH3yXAx9kcbRAw4FIHFCq8S3txWclbViUMLFg9UHqhlBK1DFxQVAQFOC8reXMCeW0LZmRJymGMEMRjjmZJHSoKG1g5gBQNE0wjBS9SEGp8NhA4ZMWRfqxKNHCQgKk26WDpJKrJzFoj-tZ2ZdJJUxJd"
"JJS1ALljuIl8+kHCYo6Pp21wOTJcJvo6KJjilJ4NmoDY+4k5Lx6aqvsH9P9yI0EVTkegLQS-6FGemrIzwB4fow0s4hCzBblwRylG6JecANCbNGS318DkEExVd2WMcLkC0ZEz15DqDRDXai90MVDHwK"
"GGI52q2EHMYrCRR6GalWVhp8huMLA4KVooYEClA48-NWGginqpWOggNLDQMSLxHEbSwm3VCkhcQPoEzLUvZuNQeANREBqci8QhVhbEzEONE12QbRSaynH8JgXxA1loSKFYRiVQE5CfnSWvWZzHLibC"
"a7r6OeUhXhFFPVoNYECySUWmJ-49ikPSiCpVcZBTz6u4ychCrdUXYXV0PU3WccScaOjEkIIh7YlwPkZeCpaPS4Dj64XfDeh-OpcY+icLpJ4Wn+zkx1oqs6w6Kak8A2tJOeh8agQInOcexEPYuHarG6"
"p5G0WWzxzwZ+qApBqpPI32LIRAW2zVSC5omIOMHRS1eMkwPVQ0pYMiUlIcE9YGFKCyKJyqIxRO7deMxlQdiRwZQtpIzKNPBgpjeeIBx7LOt2c9AyQbCVpKFI0VkNW4qOe3Dgy+PYvBQISxWPk0MysL"
"xLFExUuRmGy49KsZoz4jYxc7f+NM105wcRZRn+BqAc1ZYltVBogVwShkbDaHY-1bFsiR7FO6ZKDsBrc42zyw1b30bJ4QORmormrcMMicjgsetTYqtxsGDsdAceBlw1Ox-H-RiQyiTi8NYTrP-J5NBU"
"CCbJOn6eVnIq60UROAjBSTCgMUy5GBchM9ClqSgXrBmozLUO-mX2AR+qhM28uCUDzBcZUPI9HaKKyzoDImAomTSWzGNorCQBU0Zt9EaKxj1QpDDnJE7nPi2TQbLTxe+FFked4JAfKUmpGSIVueSTPN"
"o9i3AU0tDRU0qF8rBDrc5GLx9rBkMwmuIBxCyNjlj0OVUWTC6wT1gbNTeZ3ClnkKsmohEbjIj9mmU4i6WjtFa3hactCYyeTn-5eTOK7MupKUBspmkm6nNNPC1EMDn4SJOAZjgrFyVOHpTRnDa6r1rG"
"ng1EjeJ5TQE0-0-Bnc0nct5Sskbf-G4t7RRUtGICj8C4ByT7LLIthgJU0TPS3bgAUDOJ4gkusQZms69wvg80Sksr1HDc6oHVh++KwwjN7mQgmU1anqjopJUKeIugSTlNTTbXAWfFAytAXGgED5KrMV"
"RydJ3SDDENwljBtfEXmcTdZKnrhqTtmAjJm92rEoSwqexsfD82ALgXYw3YS560pqacHDYWwlcM5drVVRYSEpeM6izlRladLdn4jRHxZkQ4-LmXYzNP1sEWeJHi4ukJZVd-fwcxCw27XuRS+HAsIIpi"
"KwScWPwOOcFTTbEUIaEWY6m1ufyFHzNyTuasS5GsFUcyJdL4kDBUo2PsNNKmf7-S0+EeVVMWC4sxSYK0WTkVZoIqfLqJ481QFanEZ22hFFfOFnXDskc7KZg4f8NxmDrhv-HRmER1GAH6EDgILIN4wT"
"TMBpNY21DJpRYge9UZe+CEaQYUExgnOlRr6aEjkwwpE1wSKAbfLKmxjxGJVyoYBAKDVywuTYJOwVH6Ecj6Elk1aR9a2wA06rJQWIrGgOHskdWRqAuMAZAa0OZZUGTlWrduLvspBA8Qk+RFt3mcdTV9"
"S0TGEONi1JZ4z-D1dkACPRhaoogeQgI6DtHyq0IUCGMMIbDKUEzepTctBWsZtCa3Wu4uZpKusA0GAIQPgfHo1RsnR4rEQMb6U1NkDU444JXRqXzrAPgTw2wpD6igDV0ScKZM1J5JgiNjiEFy8SLsSg"
"yaxfWTj9hHhyN1Bg0kbqYDCRDqTHnt1eH4xcE0DIlWDQgEDb5JmtKpVpKoYwpmM3kQ+E0CNwRnJykCWt5pMlDboiqVsVkAoXCy2JMDX8zKDD8ew4EJWz8QhCF2oiQjKqGMupRRP3zefESDq0KLsMyQ"
"ibcVtmDWnAuIcQslNYL7lNNxjwWQCXqI-qDccuRRbD+rq2wrHSJoPNQjOUCpgMxQZfCGmQSQAD-8VfREjW3EJQYabCZbRzeNo7O1RS9oUVFqxD4P0b+MgsCWrJhOc6EeJwAtpDBYFohH7LIHIxhDjI"
"outQGDUW5DS9Nv9FglTGcOQHJiCytxMY5vykchiA7iqoLE1jC4stYVxCxppxLLKK4k4IHxMFFrRRiDgikCxIhF10p17Ve6mo5HDsCzcMQOATsVMW2Ypm4iTBkax1APRRnCrIYQyCElAHNly5UuLcqq"
"8iZGQjSbSOFxWsQo3ttEUByqfM0YBLSxvRwYE8wj5SAnm34F5sFugpA1df4aZuDAk8OCJP37NlFPk6lqw45xCEXi66hEu+XFwSQzMxEggh4M7HS1gnaQiyLtzJHJzCvDQcNRUFH2PxZnJTU7J1gKDq"
"9-+xcxyyKaL4GPNMBGWiGwiJNLHZIEXTP1pKVUEs8QJjImEcehXyC2WFcBQ8ZMFAFLFTmS5GpZEBJZ5jhDm+iiIJBHRD1Y4nqx6lLEIldPW5VhIzjSVsbVpAbKuKRipEHpCcAK5E1Da7FVTcpFgnmU"
"wB4GJlwqkE8tMAryFLiS79XRJW6S9cmIysSHzzB8IeHw4MfZDMU0dtloZPZV9SiHRUZsjxsXLYr-IpgISYYtsJOnktJLrBhwIO-0ceGIBz9LjJy4F3weOrKoip6q4kJMkkXzVkSs8zgm0hiHowRjb9"
"fNpqtlg+kt2RKaBex-JqcNhj8PdWAhj+fm0tEEjMwkUiZW4x18g1i+9pkhtuskEe1AlW57e7DEQDGCxUZx-lRmvySi+X2HBRp4MannkHf5wwDXRCifw+WjHBfBYw9KIjcBIPl7iK0cJGV5p0JuxzPN"
"6dJDUx2MIlpZoBTXxHAs0MFwVI7RpZVjSLkROWw8KuAUGYV5YxZcWIARIEPRsI18VutY8t0ZqLLhgQaWBtqyYMRDE0UDlN7lWsWT219EI3QUX8qyHrYqGWYa7VBZCyJm8siIf1Kk2RGqYMXRUCCMQX"
"BkHf6moWzuKMMi8NYR87p4Ku2EsgXLGPc7FCWuSQzIQ5mgmofyP9Gpwyrb6G0dELn0OBC1B9kDRQawWcB4IBIHYVcdtyr5YNYL0OpFgOKnCwl-jJz4FGKHyhq8xeW2kCBS0imKxZZpEhUU1kjsmkkm"
"sFPYiankjR9eFKzATk3Ta6KOGgLkYzlaVPQWg6ReKTkw6NYx6FHxG+OjauKievKtZsrRArVRER5v0UBnsNC5EK1gwQWZhNSTAA6oYDXNBhjAVpCcXfQSDkBFMCVyBHc69a8p6CKVZyMDWX3spgHDyX"
"tJIO6PniiJGFGjv40-CGUKwmsdQsFjEOQw00brybqCqC0yAQ0Pgrks8DY-DdTLMBXE0MzB483DioQfeSBHxv7uLkojGp7CeysL-S92UUJrIS-rZd+rpJwNYUghHNWpalrhmHkBQzJOZykuo0QThtfl"
"xjFIctqH13BQZXPieh5CjrHGZy4eWHz21KFNoudUoOU5Bscw1g+Tydb1ki2xhSRaBw0HOkss-iT9Jf3zOYDCink8FvR7LvlIaAPiRDJ-lyeNmelbZKEYWpWt0LjZy88M2eCzYK4zVw6EslF5FxifOh"
"ly2ipNbYNVgUhyvnejBPXuyaZGIZEfi6R0Dyj9HNVqQUEugoV07df3c2YezjELeQQZrBC7iouopRJmYd9OJRZ+RylimRWTO86dWmz0PE0uLtRF3VFIqAjMr8P8fahjMOB46MrQf5X8rCQSA1hGwaxe"
"YhFQQxOyckqaPBjqJ2bYIkbDG03GBCDKiwHl-hY3ftk0MR6TcQbQJfMRR988k4kxqLR1czj7EQh-DOrbpBwsgPKKi9-jHMFREFdkQAiIdvWDJyRr8bRV9MfcFtjTQchFXmfWiD9sLMEod1l0oLAaAo"
"BnZMDr3KmtCAKs4vBmY6OYIoZJIvc4JBwqg5XGYCkZYJM12LzIVkrhLiqWIJag+7dDQmIGQmC0LhG0Gk1FnMy383diyMYLMvDAx-mBV9AURom5lBUHCM2JOzjKNWUpG1liySSB4nlR8nBwlXQKjbwq"
"14v3L24wGRP2VtQp-S4MHgE8QbHs3IJ9gMlUKhEGdul76MoG25ID17O53VADVwkFQcCMQzcRgNdge+xmFzFa0d3hl8SYxJjBB2laPnoCeI4p8eoHhKsbS5NCzwwArAJObnohxN0oGcfAwBIzDMIxQS"
"gMLVZRIw1GBYPVZ6kKBCArJz4ydcX0Q3Ty+nirVq+dwb5yPpn0YkCBWiK5xhdafeHsMLg6RljA9fXsePi6FpgiAJdASH9eDMtMEkYWAYKhEQwF0FqXn+Fh3SGKAr8EMWBYwQmS2RpFdUhA+8g4Wuxc"
"ZNtXRxNGTLg4Nc4svrZNFdwDiOXOD-K+rn7x8vEYLLSq3r+VavF1A65YvU42ezlYiooBylvgD6geF72IQUMBsdNqh7sdXMODIvXb5w6j+ovHbiNTFIhadrhc+LilCI7gFhhcFgBjbDECaaDtoJnFtC"
"KAwVDjHiO5Fog+QZMUE62MTAmeUyeekIqqVFw0ucjIplNoQV7MhSat4aVQSrcqmVaMGU9ZLlwATEZOOzh1NO5DUs15xxJMiyZgJ0zaZfOvYdLIYSSZFLas-TywcZBEz09rbL4a6FRhdCfgv5eROPVg"
"gZDSV1B4ghXBKKSKZJ5VEZQ8-lOlho9iaRT1xRuDBPOsyY+NkpO2MJliix9n4MjURLcjNY6ZsezRoZhswIF1JtGYkNkumh6kESXiHDpArBEMqqlcMAlCBtwE6+nfnzQTBXPDAockzCDZSvFSQuXMZ6"
"yMTcMqxR1hRQy6MGwklRFIAliaYq9eACCaMH5FGmF6CkZtEZIUGfTkIhTW1RBZBa0rU8BBWkqfPWJpC-WSyGAlp2ZgIWVTAX80tRoClEolyCy+IwxWVFvF1gyYjGNxjm4NyLGTInNUIHrhE5+VJZQv"
"QLCFlYpJmeQrgZuLU-0tGcI01W9lHEcH1D1RQWDRFuqYEBcFUt8rhpMiUVRWAkQkEC2rWPO3oKx4KDeDpBr5v7lKeqFoS+4ifseVwZ8hO0xdFUobFtVZB8oM4uCfhjbxRavXC5ac8roMNyhJvVVHZ4"
"mQECo6uG6THm0EeOhCGfY3yQSGqoR6vwkoLVKKAxVMFlMFeA25qNjFj8mkIyQwfxiMYi3jKjTEDaquWY4I3iDGWgn1iAtyAqsnotOZqwaUaUZMoCSl72eHZuIDQtZLxQeAzDhuecJDGCFkBLyGwToU"
"4Y84Gor-JkEYtdWHC6aKuv9jRHQNI1SSWvnHbypUEoIq8-4uHOD1ZISOiuYXYyfmjU8UMbI06fOkK14iESsIcooaqrYJRAY2BcjIeqjcMMaDHjXyv5Engpx+ZrC4vA8-pQmmaXRxUtgRhQ5TGHhnQx"
"iwqleQ0Ndpl7MQH3U0KBYHGVHu1ZSPrDUkjwCqpTHpAJAaGRTwRViQ2R+hmGh+kioY02PJoTEOEzKgqZCeFDlyiKrhupgTb7MPEUglCJ6BhWOhJ9pRWTSjC7U+BiMoL5N5v3iuXpMUUpgTenKTcXaS"
"t-JXKNbKRxJSVEMs7IDyQwrDWUdNmm1zpfgsbl3ydM8zxpdOFOI-HxSA8alT+UlTCWQNnFUMwhP5+bPJiEJO0sFUR10mtJiOwcfYUhQooTQ9Q+v4na2SqAohsCoOcj0pVRLl0PEVM40qDv2-6GPxVs"
"Nzt8cQ6X3PKh5rErsoYlQq6oNUFlkAWZnp8yClDk5vxROJA5fhqwg2f2WY8fqICT1RKKd328szq1xKR3DxtE4mmOYugzm6ziuCykROYCAuqpZAXF49kYZgwBkA7JUr3c6KVXl81A7FQilliaLrz1WQ"
"bKX+0ENiAxcyLF5uHQU8JaPFSWdyZxRaoAMS+jSa+uHGgBqEypZ1Uw7YgSprhlMNo4pRS8XrxScRUYbGy69yu-sYN46cDc1nM-LmyOEg183yon-D7Eg1gWM6aOHhCDobLVRRzWso5Eb0AzyNWH9ZnR"
"5WUiID8ulilvXnC+BHwdGhMNcpEXv9f1I+W7Cr0lNMFo-+-+tL55xiF5gTncrSHtM+qEKYVVaeLgIi6fgJ0TkrPTM6gqMFLvH6U9EQDslOd91U3IARtLqgzDONeLauiiTd4YDONsIYcG5yAH-0tjqo"
"1zP9odOvJkc2jIkti6zFcrGITMTaBVyoXpfobAGn97FaUfm5JgRVI9ebxar3yCXpMIRunfIhzszUNKNP9WEHAMQOSLoNx2KDLzYZY+ttpJ1TDRdbUa1+fHKzewnChC4kP37sS+rBA6GytEH4ClpUyJ"
"TM-5PjbpqNsqPslA8ZbLu0HRQE4QVSehgjpA5870C0SEB2VV8u8gVdHGkNPm0+LUL20RBXv9769WqNYEfFbqfP+RqSkoPhIlGxOhblJlBVoKArc8vGtFWLZ5ZVWzKzOaRKjJyjT1ZQiViGMpb9RaH9"
"Mgs711jX0yfWw3FRDjE0k1bVGVKFzfeTwSwGso1hb4jKncMCJF5R3Xn2VlglL9ILOP12HYSHidFVKxhbb1HOrXF3PSIcTSrYxq+bD2s4a046BWrA1nkMLAyDrAHyE0dqKnBPQ7M6WqIzN1DJSzOi0N"
"nhZBM0iggVg2WfLvk4uQAoZgiNDNroAPh7HD-3ejXBHGdKSKAAX2hDJUU9JAoJwonYg6ZZXMNUggauObaVkZEvfNn28qmZw9qxhIrB-X-SkbikXnOMosKK-A8+-wyWwtCrUORQDqx1ZQg0FSAGhaGI"
"YuhMQ5DU6hw2BjJxZ6s3I06CIzT3gNd4ugEwkYYeoXiVWGiJpZH0wQOOTKHUBeIEhiWhmJNrKWsSqHvW81gbuZFT0RfQMM9wS+KCHTXOtiEOujrsUXVymNVDHYCPG0lB0LBKoMEcG8F52EIMb6vULC"
"0ZILwNiEn6heLgThaeJvwDA1DnBVehEOgJC+CEFNdLfr8ETBXB1BSQJiLDrJU6SDlv7HgxQttBmg0YsG2CiynJ5M+jjUUneQUeSzt5OiJBlBVHAnkBu78irqZ8fVyxA9CLm-zvs4e8PSsCypJFv4Xl"
"y7QHJDu6axq51kNdNWASZjYCHUKIICzPHp13C8RnKQO6npLlVwHFoliKf4Y5m3FyOHuKUOZIy8hVTwTMyk4gPlGhIxfQy6cAjGxRLFCh8AQhy4ZXCwLWCtmyM4dIQLKTUpIGCdQaiMkQdqFYK6SRCE"
"tOBLFQ0o2WpaPCxjWDKG8LKPxKxlJCwtsleEcMrMvT6yYBDqxkhJXNReBYqCJ6OHo3QmA-jYwWROGj88hIL5x5Epy0qQ-q86+FHItsYiChnQF8Y4wyI9dUBpZOUUzKaWip4toBCX2jmAdPncWNF2ry"
"3yDI6SfOeX-Ihc06exOmvqWf9TvXdAfhoQq5GjkTqCKKDEqSMLRsBKBIcAGH0Oj2UsJFtrC69zLzDMwHXJ+Iir14lQCBVWcqFsDAUBAbM0CAwmfACEhTUgs9lkAcdRuFEGERDHDyJ1q2GiNNdSIolE"
"K1SA8Hx+OCt0EJSjcaBhkiRSCBYWBjWUNFB3kBJ5+sH0qxPG0TWQgJCeh0pKIdqpAezDETCZ8KJMpNJ8NU5ksohAdoiEDaim-b0XPBKhooYSsGzRUKBxIVZn+N1ZwyTEgnM9CDcwkvISICqOCDgSDx"
"JGiuLIWLsAuy0RbuAJbycqvQWbKrkkIYCWr-p-agpiGoYeKYV9L6GxUrBEsaHH4E+aisUuiltOaLRZCUQHWt0LuxUjtmRwNd1jr3oMIzfEgSXeLtOPsVAF9SrYMPpxM9JAK83KQUA4WRQl0UtBR8Si"
"gqGUaKRI4QUIQOJtTLXTNgykOEIwS6JCLxSaOcWCNtUoSVrpHYIJlWdXUmYYzBSQu5IIalk5mZKpLQR6cCMRkE0B4SBLuwaaOkjABgawbeTOBDBGSLMKhYKGOfszxkRJO3ltOjDt0ZmBUxibz-B8uy"
"aBB1DGyUwNxT-cQVwLiu6JKBEIRvYY6mk6sxNW2av462T-Fwp0bsRg-OIrZlJG8n27+CsJkHkMthYvq1K1PD1BIhGsYFFHTTTHG9i1INXoiucT4c7Qj-e8NFE1ErglH1srNH1EgaA0yJDQECR+Wg0V"
"EJNmllkFj7iaRoDFIkqnCqyv7Y44oKvLTzedEhxThjy6sU84BgMfFCli2IFHC1zo6JNSS4izj4ZFZLxIPGvQ944klrzQCNXKTbFO-weMxMO6VRBIDCNW2-bE6OOHPqiUtEbMEQPGXefVk2UxYHHix5"
"KfkWC6dwwVBgMqFVjt2phx1iK-ax6xM2JCDU53U1lK3OHHACbuqBbgRY9mIQBnbOGW5iMswY0x9n0qdhgQDmilY6CdZHr-XzK6CYcHeBwM-v5+T01KfkhLFC2PYzAEGCGpRj17VMYOEjRLCkjNhcB2"
"QHLQ3yoAAZoEyqBqLKxBuJhLH5EcDCkhFNjCzuatGphBRXlFVUFlgcCaLVTNlaMTA1iKuH1qlR6DUZCoXEKkDjKBsHh6eaYGhDddyatGRoGtRRaNGKMMUCqUgmNjB4uNXWeVwWdWvmVNjJdEafVMkf"
"ERAn88PPwYpgcs+13C7G5opnVZzKMjk8o-sTui4nJH7uu6cUTjSaUxDXqz-a2OQPVXCEYigumPJAt1rihohX5DYS4DjL175nrrEAMv6Flt5Gkz+70YNjYwVWygLiarDv4P2cK6ov1fg0O8yZrk50tI"
"Qieh4Y+9W3D2sisYLwLWwfhomKHtYrjDpsn1m2XamacR32ZLXIQMKNg+A6ahNysDFt4+xF7vEuj-JEJ0xImzh+5mJKKsMT+Ftt8BxXg-0yCWfGCBigDhat2-C6KGCqp8K9LwQyvqOucEESOFp67TS+"
"SgwzqfZlO5dFXg8Pd8Wgh8WCnJeAzd+BQVz3EwD2Mqz9nK4NDhtAO-h5BpHTMx1PnYlR2MHvkB51AYD8baUhZLKJc0tOLopTeOYO90-+T5kKGaGdLDQCFBDTeMiDEYHKTUs-vLWQH3PLWYdyw2ER68"
"BPk7ORjA3HqIeUnQ2CSZX2PV2+OSaPr8A00YvycYzqB7uZNF-VtIGI3kUKWGSkVKthzY4BDZTBhcX2kcQbw6qG+5joYL1EhFczwnHWcRnpfhZSJDQhGtNW0U7HziiCi+5jngvopY7lefEHYnj+Gosm"
"y3om5Kw4qpqXzloRRvY6JIW1NiNnKsXTwXnx5e8bWJSNHQuLp5xqRNINnjYTxMUa5+UPX+e6FIgUwHC1pIxITtY1q+Xw1vNPFeUaDgLMBi82vnoI5AXzKCgqj25RoZ0BhdglIJWGdEQpeXU-4Pt0TB"
"IFdka6aqdsX1UI8BMYWaiq9ZFG3964k3MEKTKPi2BSXx+nbgc2ik4BdJgq5--D+Ds7xRMwOCx2-q+5OFNURhjJGrJHhGGSUkMXh2aom2GDlU0oSxsZieqzGcLylco+vrI2lnojzF7y2SjRwsRf4tDL"
"UaS5CQkBhrWgwQuEgGVFI12uhIujPDMjIm1KGMiwZqIVWokJrKRUGLpRRA4dwAOTZpFr8dV1yWdpoeIIlRGpgBVkq0kWYS4nVxxiPICHeCxrYHRYKIbi0V1Dz0ejn5pxIGmsMz5sThMXen2iFdJAGS"
"6Ivv40CAVxB4jLBQYxJVDYVstH-5WzLNZ4KDaPBCnDSdVfSw220TaMjaBQJJ-syVKnRu3j7AvCjWxRkk+PlcLID4sNORP4n8vG3Qqnvc5qncX2NvExxnII+kVxIUbrsYarAlHDsFoVw4R054SxG8H3"
"FcCCicI2-GyLmXTAJh-wVprykuPpxbtNPCLs3PGgWZXRwU0i0Daemss8C0LoHFTtpAFxismCMANGCQ1GOjhS1PURNoJXMsDEEGpWYuSR4cPk1jleHysLiQFusXhMeu3K5HXklpWQr3wQ4kCKd4KFS2"
"uo2YkSYUBYd4xM41lqnNp1AIjNAAAAw0-iaKHAUBKM9FPmGdVAvSZGBTfwupKF3hldBvFTu6V66OkADx5IA1kdcN4jy5ing0ChtbbdIRM+RoVIXItLnAH34Mkv-Q-YrbZlT3+KaP8Pwu9Y2BOOZH41"
"aXHlqxVNFaEOYjw7qGlRbs7r2dX2k4WOj6Jx+jsVjscAf4HhpyxGPxRFlRwlG9s0xaAF7sc8IDHCyCaIiwSIzZQxFRrQ4xQr1YVxE28+iqMYDjSh9UVVCDxJe0EOwra1lDYMYEoKfSgbeJvxgOOEWU"
"Yv084NuRxmljMOcoHWUCNRBRwquKliVTQE8EDimYhbHFVd2lGnD9gFNtmTL+PPcgcspagkJUqokCxAXmGJP-F4+WDlBSZo8KiJJrhpqmOvAIFU5hFhkM3gq82HQw1pLti4vF40aQs4TC4xU3l3kH8L"
"9rBzFodv8dWV9P1rWBbM5KsZKZsbBW1QLxh7Avy5EG4sMelAkdG55PsoQehq8hgPysnKYsc0pLPdZuPGJ0RvoaWYXD1oC0mkEy+ZLAccTOPsgYBRjs-CIK9xGJwhc+PWCNG-RwWCqCY9yUFrDAVRP5"
"4W9ooKBiNKWVDUlWUQ41afYM4hY0ggmbpAy1Udk5rk65oQrJAPDIVAaIZv6k5HJh18mY2mVzWDvyTIUJxFxFUFw6-nXi0BKH6DEZ0RJ0AZ7HSWrL-2uHLg3QmLRVT6AxEjNErgQ85xxIX9URAQ2XQP"
"W8dHIr7TxweFU5FCGweIpZDJUg85N+P8apnnGNrcVQR9vy8-E5ifFKECtqnn3yo46L9SCEswI7AFg64BcuXO0pEsoEvE3nyLqFvoAtV4yQryKUlVyufbICqNaNlrTh9W0YSwg-FCZaUAiZdxHZCNjN"
"kJMDk4iOVZ9yyaXRBdaK6xfDxAVgtfLpq8glN4oKjzUYnSFdudjowfEMTHDBeHPFY11XtVnFk65JLTyAqrgIGwfqUwLFNHEzmm28UFhKW3Bt96c2UBVTgWC-awRJq4oLxhiQ4Q0AvJuWx83-c3o3D9"
"FFo1FwwRzD3MEcJN1vxEoUiWM7W2FvaC5dFNWman6bTAeVk7WG409N7IAOYkq-5-8u1xGcp8DVaaJp-kcTXvKcQIEo5sKQaX0JIBtfARR03KCg0QZJ52C1tdmMDCMbol9uKilr2uOD4rPUpU6seNL-"
"OUQwaEnGQ+3vGQkgOwAWQqlEGLYtlLTc2GsQxRscUNFOrBCCVBgCo5uBH2TzBFlYpxjpl5XgaFwQojF-tD8fQoqNXBPQFQO2rKKh4a8DzXHrYQMwmhMkaASs0Xj18f4TOZJ9SNyY2LVRZyW9OR413n"
"of16WqPs5vN+Ni8MbyQnfBHSDf22jzSg78qPFbKE3dP+jwPA4abrJdE4ObZSeb4uXrar+DcY8SSqTvlYon7vfw9fnSoxjWQVhBtd9w2X2ML9vtS5EH835-Z2srnYhh9amiM5d9E1dyxk78LyeHHQcF"
"FqONkMy8VpdTkQqW0c6Bx4fiZ93bzbTK-pbq5uyI-gXyv0tYt3TOcv2qiIPZvrb8LTAGJUWbrutn88j5n2PjIg4A6vZq7lPY7kVrcFCFd38y7BHZrBZ85B4lGn9rczEPXH6iy6fayx4KZd1Rrl5oTu"
"B+RowuxACPF9LtYPQLCtzcdXRAqDlK+5+Dk5tpfzaHNyt9BZjkvX5FK8N8Phqv39jks+Mt3XOfs5CfETQ2XTysc12sfDGM2a2rFqpxuDC08AscSfK9Sb2XzMWexkP8jikEcOuJz1dU-CDNyB6vf0mq"
"5hVa7jRaHm5pXj+MOSfueEtxO8E39P8nM+lRXlwsGA27zE1KUJ3sBxXnw88AuZvmKGJJGYYnLVQZZl8bE+c1nG+lptGVS3vjUfip3zfMvrH8F2bwZHfF4kXlfc5CM48KzbzPwov1+Mw0LGVKWqRzMs"
"jvdT5lfP5rSJ8+HGTeJymQe3109oexKsZ6l2A+YsciNgOA8vaw4WaGcZnbPn-kcjLHtjtDf9DwtbiNGMjZGT8C-ezeS2uNZUrW9eiwlpMb99wk2ULIgfe7p3PxzKfspsriMk9RCvF++izuNhAT6feZ"
"5WEW6XVyPnQYWp4TMRhEOWsWnMgAOMPRbPy-rcC6vW+amJFrET1Ps-XuMcl1a7acOYXY59v9fuRW3TfO+s1a8B156H63Fxa85HrMm8+D9-xfZgSOiNwRzBzt0iRPbuwga2MzDeJDYnAF8jJiPT+7jx"
"uDbbiZbxolqbsc3KyHyPq8jxfvVSfI36MUx3vl-V2OgcwTynxh2s0+58HtfH0RDtHUM0fNcEw56al8-jQHWla3N9RHJP4GRy4nNQsRLqp+YDWuChFvUsNvj6NNuy8TicDzgCMYnK3cP7HCEBsGyn2u"
"dCKjF20WGs1UqHUI24WGQQ+g5HEzmTCDDNaRXOvcts3Aww51o73glJRlieNUeJqOp2b7CTfgZNljRtg9PuiM2O8-d2uR4fV7KChsPJoNZwu6aRFDdx+y8vCKyGlugKU03BsIy1y8XuLFmVGh5UaPV6"
"s+vsfZxefz1Dpes5Ct4XIG3fC0RAvQQlYppMPFvcBsfp0vydI0Bp13rPb6n1NDGUdSpcBPBkfYrzALhWfq4vi6xng+BRQJOFyqqEg6KnH1+JjInIstsB6WA5Exx7RXJx4a1b4dH5nhMY2cqJfWDJfW"
"VAukPNNI2nlr8963FbHCGjfZUyvILpJ685-AZfhY47pMz6f3bNV3WyQRUy9djCMGSVwOvuWpvuQGJNb84IhoolJ7efz-78VAC8HH0MAa6F7nWaBO418TIYSSmWM9k9pAYkDlalK2XF9ajsYGBzyRfU"
"nPPo-VmWGdWzuC3ZjgZzX2krnwRSk8xznN7GIDweVg+abwM+xpfCgnblTsXqDb4MGC5PZ5hIqraSLu3xpKbcmcua0nQ-q5GVxrEnUlojU2-rfh7KYh499MejN62BAkuPgMvjSltNmq3x8PUhe5yfY6"
"tUcovyZuEupKJyXW4UP0sxyEtpzelPjuBViVq-OSOjd3LaA2Z74k8N8i0igqiCp8Ke2QPGShGng+b3G7yGhAfIgvI-Cp4PCFpWMbHjFUG5G38bmPgaODhTS37Nze8TwuPmtaZKhUiCbvtb+VO5iCT3"
"ljNyOfKotzgR2F8vqYvt6oYC4HhlFdMeTDDft8B7Pnz+bgwDGm1SG8iT+yufVo2WrbmK7ejw5ux2jeFnAslmmEGfOtM2tX5wfg1uZX4sZna1PHm5uX2YQ141jN2HIiHwVKETEE5ALB4Ef6n5cyQc1u"
"lifb1XT2dT9mqFQrY0kX9D9Xl6vQc2Mf2IPVHLOxlZaLo4Hw8fF6lhpvu4vHS9pf+v6vM8CrOuISRSOycbYu7CplcpDWJXS5n5cqOJEQnPpkQdCx4v6EFPQCIiY2sHNw0nYTNvcm87G9CgjoT60+2B"
"D0oPUkMLZaCl7M2AggBckUDlodrrzKkT8-4-IxOc2dHjpJPhTr+lNbWRn7NNJq-U1-VvLV8QohstuKdWIvXkIn02dI8Kr4SkCor9VLgduSXd7d0NBkWWpT5UBE5WMsQ81ClSUl5k1j5aazFRU7GpwK"
"3RnrC+seFQGsqUn5S5Kg34rLiPEvOSQTh2b1I-6+PfzM8Bfs9fa0M2d+lqL81wchx+X4PyqwSyEQNeUEVwHM5nqYGE6shh4qRDuHLHwuNVZxiZ9rBC8rQX+I2eacxRtDi+f8qqw14TIzdmJfnBeLnP"
"l5TFdqDn-l8bBVkhjLs-5W5rwG1e3jrlyPB8GRHLOVBaBqWnToeltCV1EUYLp0NPD9eFM1cVq8Wd5GIDiATZsZ+ZTNrZAt1epV0WWtYVis+J8PkGuRpCmZk4piaJ8u9och02Cszmh9jE52G4x8+5nn"
"5GT3Odv+j0srca-QdnmyUmX5WODBoyrAQmYGh4GH9wY1AN7j93IsY7ZkcGY28NjXfYtyjLpZwEf52OfIdw3n+Xm-y-A9Cxp0MnrQtH4mB1OXDhTtqztJtosnJDR12PHd-Fz4Z-sq9P5kF4WyZ8PiyW"
"-1xGd8uugDNvEtg2BN5URE4rd4AfkOtqAEHIbHY4Vhy+RoLTFUdX5-CcZCPQtWJqReTdE-YT-i7KpyqSjJH5xnQpcBNMPK6xu1jcDayVlKjoZaf5LrDeRZLHKzC3v5XZCJwljIqFHz7aTKOCYvETyf"
"ENX6eOwvh1+WRhozQZxvR0+Lq9-ivj4HQqZ22B7Om6PhnwCtRr28Laxk9wNyw4qp4e8re1dtLOMxcbj7XR4b1dCtv6jhId3fbKpx07iJQbgDOeDPICJ5fLtMHOcdQTxGLOGFXiwe7oDFzix8aur0OD"
"p+6f2+ZlnPUycjwuWaMfCwvHgHTn2JPmAB7g99L8X09ctlEQasIcXV2-0aHv3ODduQqwPlJJ-lyJ7F4bE9aH0huIiz-r1pYJTenm+hG7LA20zJDSjtwAK-Z8ev0arlOnC3qEdFwfaYC6+ZIwS9rF6c"
"JYQdouomsDJM5iCdwRPf1Pq-CwVvAopp1hAz+EwRyefBBy6s0oqs3e5BofV5MIvTyAxBxNvieTtW4OYCTvNZSlvwNp8-wQteCFCPc+t+k7GIzuJYaqTA6qGNfkS1mapWI70VzNHO7mcSIjIqmdOsLY"
"93bF73k1eCawsg8f8rUDr5iORIRUEIjStEfPJbfb6H72FGgRrzojNjBTVf6EUPRFjsLmfG9wEizguMDyr8d5sTddXNQMZlIvCUCYdq+JacfYW8no4TDw7OsUCbRpP2I3H1oEcUobHE3gIpHrc-sYTN"
"Qqvk2fuSNbBgh6zmwXO5fgnanFwUTnoDdxtETGXCpvT8HriW8yYbIe9T5SKzWAaJiV6V0PIuyNkG5dJuz1atkPnaKIKUp9eGgB-B8nwc3h8Cf0N7aGz2951HRrZPWKK-mcjNA+dIM53IJGamlMXkVp"
"AWgimN9pvR4AVBY2amqIOUItuUcFyEqhjTwHhqWBo0i+e3-C8P5+5hz0ymjdS1ln2KZNzTK7Ox0YflQWyjPOo5kbRw8CDU8ZwOPnQICCGikVJ8Pm+08HoUW3EPr7nyvwaWRbPjJvMuM0O8blxFgKm5"
"Kx4J6EO2e74f3OcS8rAsCQ9Ln5u2sqAjyfHmn+c0fxtY5IuPg5owEL5POxU1DcR6mMq3-UZ207WAuKyGUbJDXV8h7pvNoR4NO0Ebqy26ybR0hkKYg9J63DkKlTATTJij0vLtGsTLQ7PvYuQm3C8jJh"
"uzSciz7bJa-eq5GDYSg2UD4GhqrUxv6oud3iiCx8wRyEHWMhkVb12Szdboe3bbixdx0VT1GqIWPs753sy4rDU58-DtbALzImTVoALVdKWOZvi6g1GTSrUoJ6CPmIKdxTn6cKWLRYCINlDAh+3hBiWN"
"jo72PM5JRhBlyQNg8SwqnEnWiH1V1sxwFG+hsIGpTOGldFD06J4hP39tJw+zAKyIm0E6bKMIsBgy9mCF1aIpwFoATspoRKUJvSApDC-Gs52S7uqtxlBygsDSFbBNKMWKd26kQcKCoIbP2NNL7WtMlC"
"WHV6HELUCmgkELuxg0hd1CAY3jORoq6HATfuyU+D+xy4K4h2GZSWYWIuW0HuYGtn97mWgUzjdQQTx3YrqLau5rDkfytJ7ddjQRbaR2hFFAGS5Qohk4DixbLBJhugrXi+cy4OvzLlGZ6NNhTfi2lNEv"
"mjNGFKUlwHTcKKsszk2seYwOTDJYDNouNx4o3m2GOFbFzi2Lxl5mSOnINlegSLHW8vPytLPpcTqq3EpMFbE4xlp0SwrB5l5nyOJRgr0seFiMYWOi+h1LeFNmYCS25QksBwnzaXytNA4yMc4Ej7E3yt"
"k4MRpDf-HzDEEtA5ZiZyulxQt-lJZnbmRJ8OriFD+H4OfQh8br8P1ca-4XMqpZoKr+L25nBQa-F4EUHEXuTqmhMrp5ijG66jeqdfKm+lN8ei6lCy0FabAUIxZ7NCcu+PzMV5txzqEnwVl2uGlGPBAQ"
"8J3St10srRMt2FJoI0pCllMWUzfMmVaJCfMxw5IwqBtXBKllSMMwbTuUZ2mNYNOIlpcApN+bAhGubRRzWvoxuJKVYdvVqJDAI7HesmnKoTdzW8DRNf5PNv5QhwrHDoUkGwzM5ayk7Oqb3p8B4slnDw"
"RHg87byqKiArmqyQkw6z8j4uzy2PhkPH4MJm83O0Tpntzed9L7-Jpp+XVtkZd5gc2OZgKqB1NhQikuzFI5kvOreJCMqFjqTgHxfKnr6UQ9aqwoFdW2U7qSIsrGp5AG4OUsRQoeMGjgPGlcNWAd6k+B"
"vb7iqUvjZkS9zLsJS0+lhtbMfIkFd0v86sGPtNvSrXwR8BFgQLc9ehWuVO7PoZix151LA9a0y+DTIDlol5eToYwEJlrLlylV1KfQ85hOpwabJ6soLb16ZO369cEQr3ETu7Tw9NVyvKhDmbh-I+-JK6"
"N6sr2bRx1NfLFIbAtqkjPakd6ErseEMxiQ2tMYmw1QcCpnOlbl6DYFB-PxGqk3CToZ3E5otks6eJNehM+fvlrIojx-GyagvbmpRiYSYb4VBjYCUkcXV0N7wPrzayEuJcrZsaWI52emdDsZHgchGPBI"
"1XanIOS35KI+9xZlzHwTSSKzzCa2GhSxsGhDow-j5EXrctoBxZTo8jDCOrRaMHq2GjE+-REGWFW4CNrjTsCSvM+BIIVzsSOxIXUpdH4HjEnyN-g6Ts67FzKRFx7nDhYfUlok6-V28459SOc4fSVjtJ"
"C4Evm6vUozA1zdc7arKWYsTHqbSHLydwGUZ06z1nG5UkRrQG7I9D0IpcdTh1fTp-k3zM4Ox1G1TAkl88mswZgfytNmV8DBb4DKVz6omRMtMsI2MuLlVN0-I3J9SE1KTAwIcnbCj2l3aRuzxNJOy01H"
"R+y-FxUY0WGLZNgM78yPbARiphHJlUu5ddGrgDzqhjPqU90zrRA8VL28v8WAxgfwrLIztKzlOvgbVc6pItzZlaiGAEDZeLKURgV0PhwGu4nk6yMiQ2QFAOfY0O4zc8D3eVpC9EYNTmsLY4ReGwkj1K"
"pbLKs-cjiCqOhpDLIIZd3NRC-t8LjgNDxtz380pRT6LSKL2PLbnMW70cnabPM83E40tp+1pvc9-k-A5C3k+VCzdULL49T412q3chUIJKa6VFQ7a6nC7FM5jwJLhVviSl85uYlGRkdegO7PEXSdQ-nu"
"dehaqUXCfC9jiz7z6GC2I2lvxzHQMAFETUNyfPxYdxO2VQ67nQbQldYmKYYfkdLZ8-mExEDtBjMyImqKaVDID3rrBiT71WBBYeTVSZCAkrXicjf3oR-vIKt5Py0sQ5dLVr45dwYQ6E53e44eiqbnSZ"
"KAc2jCmyZzza+pAUsoBiI-e4XdmixZKswjqkkSnZ4lRr81KE9QYeGDy7iHJNJLHQqueyYDvb4d9nLkMvcTsS1ZcBDtY9Imio0YE3fT34fgYjpfQ2ul1w7iWEuoUzPc2xSSlKWjfRtFDbJcxzFkFCwe"
"b9a9CA0ksZWECOd5l9FWQGlMioNgVj4EjUSzweUL0IUZ3MEydd7T41AnGR0mSwN4EqMOPMCNVkG+X8Czn6LW2GM1XpZqcU55g2EHFvzdrw9HBgyzqoEUsmXlC6o3Dry6BcOy79XP+TYDc6lqKd1+HP"
"4XyJOhjD1b2t96cxQw2Wte8mDfM40w0akIOo03TpsIMM4fci9EMcqwKEbiGCs6eS4ok0NMU-ewd9UpIebzsG6I1iBqMnph4DPQUJnsWSSzyEHgybrVuYXo8ZAwKUl0QeXaU0gM1bt3vRT+G4XB1Pbm"
"q68xkCyq6gLt4Qz154YvQp-PyQ7MpJw8cPJj30onx5j6PFkldQIs7fFwM5lmmZx+RJzn1+-DWcsAw8UBM5xQMutEZhJEmUhR0nUcC8EPImbbUkUD3XcNB7W7Lol6zLcFbg+IUusuRVELj5vZgJWZQy"
"aolDnedeCbBwLczr2obDjv0qQGMiuVvTN8hS1dzBtsZNWg6xQ8ShgL2ivEdoyRYkEWoIrSLV1zgbLAPRPKpV0weIPBj0xqsR8TIpDEVPIFg9OQFmUEOXgUoqFiil9OL0UMQjp8gClPhRDg0FwJVoiI"
"2c6GpAwIQWosGPgSJUooERYr8XtcdoRbq3KkDj8uQJqrtGwPcbNXCteTbbA6LqFZ44iGURNn9CE4cIqfjorGLMDprxo6Dw4fNg4gvBHYqWt1jQMyFQuZ5xksq-GlZk52MAZfQ2qqXckWgvl3nJMg52"
"eC4tjZVF5fqnD+-Z0i4QQW5kCGDxCUqWE3vdiCEw4ILZAlhpxEC4FGnGK7tyuqpcFaz9W1zlnGANDg+nPh+PwkYmhqwhw8xR5SqQGUGwwslCatlq0q7bRiFkBYguAZFMgIrYiIbAwkcFPu6huQDsU8"
"PCOWBgWHpAos3aC4KMHDH0E52p5ROiA7mGvRrDItlMLB08OvNjxxzZjakUKNetkhA4CulRCPSzLFT0t1HFLti68mmyKhszG0pkkray4DNgoEEGnUWIOgLhOiaia2VFzkIKsNKerpsTfAUWRlDLZgah"
"QWTGlIpIqMHbHmWxth5MPxLIaudp3yIHhMppau0VPTZEcG2LnMv4uJTEXcSqFI164a2F7MZGruadrpMwwILMnvzkUPF4GCXrYaxXiserU96r6nMM8CQxDUKAxsAE0uDgMrejFW-bbUsMPKIvMChNwV"
"iSpkRNpQUYbYj5N8nSS8JJ6UlE4-esXeJWg1EkYfU74m6cYAkq8f6NM9zbN0Lk2kBjrVGKK8iDGq1aSLN4m1Kqzye0GzqmIWK9X+DlyGHz6Q8ns6BF3o1mHDvS9+wTx+Zo6270Sm+PgHiMkYwkC0NA"
"vJz8-JTBKEh3GkEm6P4U-QzA+Wkh787Vs1b4YUOxELeqkAiDrRTVZ1wTYnZq4rIXehJgUTybZAcITvHy+hOSaPNhdLhaGqtnwyJf97TqRSGHZFc+pazsWeMpMbaPW1BbiU8eI5lut70YxdgNQtgbtB"
"BiXAF5by6ILy4XZ5Efim+X1jUXSEVGNrovA1rqnnxw9ZFVJJQmqghkn4uB8W-7GbTUAqEVdEiPQSE4AQcbkU3XwNeHGatccR2qsIJ584cW6WDVvY6rKVofidE1JebEBRGvYyajUz4hQikaNXM5lomc"
"8WBpw7bPwx+VN0AD4aRF4c4MT5wgVHwWZ-fpOIyQBfDmZZnIE9XldDhkGWlQhekPktHBG02vM1PvZNytm2QhsSCLsJ0IDS4aB2+mkjOxEoLB9ETeZ+9Y6CLk6qay-n+fnpCCHTxQ+EEPoxfKkIc0QU"
"1k9HcFd2GFiLRaFFhFFtIjLsZhYWW4RIG7EBC5US1hNfh7tl36Ho7p+sO7fPVhZZbvFbIJc8zUSEfiFQQLPkMDwYCWSCTSvi4K7zK9cAKJ6uQ4UktQ48lE3sBzIaDCeQma0TT04I4SDS0FcypPbxVn"
"VMGITZxxcsroCOXf9fiaDd8XNx0nkSY0AXIpYAcFd2qSxkbd81ouBslpyhqsPZZJEh+xgouhijiSBDtLSKn76VeRfHuihoQrUl4EwdlrE9akN-1sFLi7FZnGD-iTFS8HwK8b4+GCbB+Rc0kJhbWvZw"
"CWBaqEhsnza6bHtjRGxfcGCr2t3CRBTHhQWZAZBVG16L1pka4g4lPiCpcvU40RJKm4nJpVqKuXXmVuQlIp16CYGC4LeADU-nYo2og4j9-BHGlzULvHGNYRH9fgewtbO1rJFTEhC6aH9SAwGMeCgIwD"
"TYkjBPTYjLhYQEPXc1g9O9sCZxiayKTSZnC69ThzkM9sJRywiY7-NoV44kcKrWA90Jhn55KywiZsgKSeydhws9zZiKHKAXMgSTJuBSVdizl1sDksUxHV5OWgyaa8VEf8fmfFx42PEcDZ4SFRLjwmGv"
"M6QbP+npWqozmlyj06GsyKIoOcRX1tjiVbJfMG45uGi4OuOk1BaXYs+zyErFpXw3HQq2dswFdFL0psigp8EDq5XYGzZtacV1EMIQJUAdguXFlfB5ZlbkzgIoURGJeWDvVUhMIzGRYJowhkhCNLkcmE"
"1JfAaVbMsGTZxRFFyY0iy2WMHYcHWpKc6uiyjGNFJiq9HvF1+tsmJkABcQZadST8mn+rp3mQylGwAxVHzKunk0EQPjovTQKZRSKnl8PFlh76OCz4d0f4I3a9XMwRKeSK8CDBl35gNXnw06USPJKCD4"
"O8opLFgvC5EqvQ8CZCphmTJUykrZMmp-UnU54vbRDDtR2Oq1zBq8TdiZP1ImFOTsEoXlTIRSdZHmKJ07fJgsuMDoJSgv9DDLaZmpN-MyCuaESs3HIg5kFKApZZbv4ISwfYJ9dSFLhqh9DkjawoJzqt"
"wpgRktOtai1kIayWy0C6R7Zmin5fkIWbcLojPUuOJS2APQ5CMxpdE8nTWG2Z7NjUCkEeZkQ2uhTCOUbVPHwi0sXpRNKGee-bAJiSSNY2Kk6mxJ1IqoFjReCnG2ZlhZglCSS2lj8ovo6d8FqZoCDtdR"
"UTUMvbn0QJxky79NZM0hSW0CLmz9U6geLALvqdfHmlCKvZXeXLNIolfSTX-tSWLXYGyvKLdr5567KAVxeV9ONJW8GOQyR4ekhk0IRaCtjPKsouRHW65KejoPVzNMDx23x5Dyc46EHShDFS8IUpjVm-"
"hB7VNFRD6SDSWeRjrgIOtVr+AQNR1UUmFFgWYtvu6pCAsJFjKpS7I3EuA4bKmYZ1aKRDgUBJBHkNUm5wPKIGtG8QuQXIqoIAfY0x5hDsBd64C7ldTwcGFj4rya8QLYOrkA4Ky6FXzuOkC0pZtsocm7"
"BUHDBgYCLNTAyDJAh1MkjEjhdfIhz+nhRJHXPqdVgWxFOVWVzSBg6oAN1MeQZ2voUzg5j6YiKGrsxOnPTsv+tCpTha+bUGHH4rfy6QtEMw8zeo6-djBMqhR0co4Tgmh4dXUFxBHFXRh4QgoewsFKVc"
"wrk6Pj6oQiBLgW7pU9fQPGwrAA7GWSGnjBFgsdrcJLGTWVLQjis0oscMUTlNBSdcvi31k4WYwYQtX2RRDKkCQlEha+n3RQ0lERSFwbNsjEM2wNegs9mMGJDIZcpTU6xjGkM+zcX6gbn5EGKZD6AghF"
"EBaiDoVZMnv1xDwYBgQfl2qWlQDad4qvciZJJ5YaSdvBZw2MwAYiBiQM3ELnyu4ftghYNbGlVuekYpIvfqI8vxZyeCYV1m6AolDxYfl1x-91NSFLalcbJz2svXxcOoTlAcF3-p-XZdCvhqfsr5ylha"
"Dwa+oICR34lrnFC65W4few1F-Hzqc9fyZ5nN3+XmOT8D0FpNBJBOTNxEcelkMt0UJfeI-1+E5H3rlRLO6F1xHPVYuNKUVuGVX4cOTgym52PAHJTgTuTGpndRW4PN7OAbpp81bh-goUrgDImCqZqjZf"
"bq8uypmks9h+NdqPR6t-1cl35cXJgJ0cXoUcvoP4PSqnKb8o-BmrR-iapw0VWZ3i3jeYV8foWPiTVuS6zzRHodnoyBq2Vl-JnbK9OlOyocob5aBsDdheSt38d6oEFub21r8WZpg3cHAOQdH4YcOZlf"
"8-k7S+rzY1q5E3htdfMpb3DjkY9ivs-WzikPTnQ-hqduPw7cGkGj270ejE9p6n5cDr2+mi1bDQkb6c-Mlq1PyfgYoXMBp834Cv8EcyLXvQOXh8EyHOc1TEfyU17AckwtbCra1afA4DAalf+Grk+XBx"
"fUdpQtsqi9eySGej1Y7b3b8vlZbMGd25iBjVX2YYWpn9Why+zItm86qVdLnodGSF2cP4bIehh-Q6NACFWq+lybyien8HA9ToQbWCE-GjWUQeS9-E7A609jNVp0LWkivjwsnIl-TiuNNg1ioQ0qBzKV"
"+tPjU8qxCg08RS6XhZWyrL98SY838eRNQzBuYPGSq+iZjCjOjiGtZIJc942sfmyk+xMApDWQaDImCM7nc8UABzWh0-GvDYuZj6hSMED8XICuZ0Ug2ZI35zmEGZtTAvegA8aKEIS1fcWgw4FTWoqBwa"
"RNFZp4vZbts6Q4DWRtnDSZgvDZiNs4Kvh1j1DMTl2lkSszHpS54ln8W0gwlHKHgRzxYWmnalrapXCMbLqPT0ipejMwJMfNxctC5yH8pRylPmX8dmM+EftvNq67hqBe1FmhzDCYVmo2YZhVeVZCk9nB"
"mIAUQGTeXm8fwqJietVJ-g5w0N-+DeNY4usWAfeiJeL5OzWoZkYWFt71bhwE5dKF2Esn7qkBmfCPYx6raoHhJ-wQ9jo4co11Kv8bX46+jyGeA8qpgvBh+dik38lIdd+lJPmhJr821rl0pU0D-lgo2A"
"0jdOr-yFhwnfA7cErXCNtay5wmVP7lwMi+pUIuiDAomf2dI-NjXPKaEx8iwSchCnRTKhkJr9VKFoa0O7FC-x8nbJy5AWzUEgfRF2EozXe7S2sVmoAQGONi59ETVGwQ4ikuWnX8UghubQqDsZU+Q+p2"
"nrjcAhA6Uj4vHzyFRIEoK1saX--TUT-8uC7Kt0qwgHB2FG0F6FX5q5ubU1eaNWoRJGKRy58aJEIrwVDTuXNi8bx4rtCzYnGuUPixcEh+yvvRDY2+wgTmWYQSgjQXbexSekY+K5CmATgtVoTXlTr8-M"
"q6Cp0G8KQ97k0XB4fgYIT7q+4-kQWmwMGJY1RgawEPhpl8VoLDg4z42xpIvwYi1cRDRB6-DGc35PniVqlaryxLQp8OvKGZHgA7hYGsegIuYPA4+Dzov-bxpBMAbcucY9g7KpwWR5Leubb3SOOxsJVB"
"pEQrAsz4sPRB54tLXYfk5lRJe8p--rq78fu1Wg3gozYEh8is-oE7cNOjRYcOlTmEaBVsipKbpSWkDr+3kR73cW5Zcq7ELbhB0lEQEbPCNK51-Iqay27x7qqOxQ4J3L5PElILQyw+kXOyZFAutgM22p"
"rUgVBgSEZxptGAtx5OGwTxNa9cGwmnMc+s-KpEagIHot7ILnBeHHGqY3Oxl4Er2dDElwoeqOibeokPh4gTFhKXHOw4OEA3arhGMp1kkQ5g2Zd2VGf0b8JfpRpAVqjjSmIcUcU9stW2rPWjYZEw+JLj"
"Muiz2v+rL599gMIAuVIBBAc66odMF2UqLCJDm0o2sNN0gwcidvmKb8-zYZp+RIWJtVnOkB0Fc9PDsK8rgZvDPpbvM1ahUPI6y8mt28ItDWQzOBUvaPy6HamFLFPSfw8jpFBu8USIZBXsRA1r2CEx2I"
"lQm0qMlilzo-XiAvy9xK58iqkHoLwN+NEnpZEjGL34ZEGTKQ4WQLXjaEuQPIwNedsVU5OTNkafjWZDcfqEzRCDpQejRLdnAJ2NhYFwygO5jTlX0HsVLCVHepY0gjpJWgbJT0jgc22hNK2Vs-qXj5bo"
"03vly4lWb7aUw0ilGHrF4lknTWd+PdnMP4k4dPVwBiIk7Yuq8AFMHbUf9PBIrdSQhLram2yprWiCeGUxtUjvxZlbLkKefkQoU26BQzc87gxpWJC9DzEvlyrUxqRgZS9vrYS1oLdueAZyTC6hFz0Adm"
"JaIYp7BjiCl+HBCq9sfgsCVtBeVgsHcNiDQpkXDvqH+z3bfhiQtHGNBJpWMZQSs865e21Y8F-hDY-VWRQsSjcjkx-fjj-HgIcIPFzMYclAAKdBwgXdPfFl8DkFKwgjdAjtBLA45XszKW+fSmx5WJdH"
"xnhJVmGzxdWc7T5MzAaDkZB7lkaiRHXRBKhQJA7WRH2VGTZ13KT+IROg4K6WZ5M1QXjGJY+FOwZkWlyoSu69I5DnB68jSA0PBlwnpRmSOwWPvgARuUmhiRj1NgkLRBgU49jAIpLNLRJvzdasNWcNro"
"vbKijZU94pi+DzaU-8+XNg2m4GegcPS2SoZUc3nC60Dh3R4qIeHM+H7ArqVdGQUMfnxMO7o-Xo6mDI35j4uIAWx5vwSJkXxxvPnYC7N9paHulRuSpF5eWe5ZkSQdFiI9S5vhW6BvxsDw+Z1MZ3McHI"
"f6IB0NkmqYRb+fQk1Kta5KLSN7apgmuhNW-LvERG+8x3I-mrn26K4FSNNpYOf+nQ2PdgHDE0a1bEpYsrLjDV5yY7G1Sp12IULkRWpEGl1++DfIIAv6MTAf9OZcrk8K3nwf+-U5tcvaBIy3Bhmf4PmL"
"gHXKGX61bDmh+nzYTRo8kPTCsqA66Hgo64ME8UcAfUnTQs53oZVv+TL8PDPiXunkVJUxqWFpCU93i49sn1eh43PwdsDLYlEHR8VSUVeRoCEUO3FKD79x3FyJ5SdnL2i0-GqEj0LNWtV9KzpEedZ4PY"
"nJbZsUk+Uvq1fbi4NvMrQ9vMXs8PIbCTNpgQ3Q+6ESszAgdyhH09p22Fk1uz2x4wrOhyvpr-1XNjZt6wGDh7AOQcgc1Nxi2OGxNiEy8XyJFS5-PiCXh-nxVaN5mlwuPK9pGbjYmCsdB-2wsHxbvw8j"
"aRk4eQoN9f+36VEgTZho7G54f4i6+brRMNfi0WUVcPHngYODb+iBhJruiJB+CRkZGhE6-9vK7r2qLhcmLzIu3n8fOE9CuNl984H82T3LMewvhygyMzw-Tdy4PFfiauT5vi6LIgbWrXCVhSJvy+jGhY"
"AVabSvYy3+f2OjQ0P8wfD4UaNJO287NQn77sMmXMN8E2nI+j9WjE2njY-N8WQmzNn0V4u2MWhM7-p9FrZjBI14kwTyxpWLjRBzOQJ3MDphqQLlQfii+btAm7YZhH+eFowpC0qKpY-9O+JbdKqeN9WZ"
"kL9sXo6UNfEIj2GKsTVAY93DNqIxrMGiNWkQVStswX78wOH8cJCu6spjQav8HL272xVgISlcynWhxS7s4ieBUPlT0iTAKjLMIPKkiRRc4CuSnKdsgztHSQq3sxBC+CH+rx81mQOLZzHIfFkJbrTVLj"
"QZUFD8kCi21Di9XAROjAi4BJx2-+HownW8nSZ1hIug7aSwFCYxBgsOOzGI0CZSUqpVj9X9dT68yeo338El7BE35CoEx73WjZGZcs4VqflIZroylisZJompSwqL8Q3RK16TKdKi-ETVF0QB5DByOddR"
"XaoLwzlgTe5tnZtdr9U5V6HSwToaYlyyWBNWjeGseMeCc2uSCgGd15MSEeyAJKwbzs1+Sotc9kuuwmFLwRjr43iYagsTGuBHo0Bhh503B3SN+95oc5KjLar15+nPjxDPRDlQFvNGhRCEHZC5s9OKah"
"VcnjuITTq7xXKNXhQZ8efV0YMopYFGetGrMtVhk6FO7w9kM1wABzEMJ0wWFhBRw7Bkt3ikAjMC7RWQfTwIgBmFXgMQLxAzY0yxOqlNyoMHS9Nkha4TPHJdxcOEyiOXikDiiOE6ycYkJANGsBGCHxTc"
"37sbqzKlw4LwH5NUiMo7eZSLwycSrF0zmjX2jUxcNfEQksWCIQdyMzmny7saw+0jxcFNkNyIv8yK1QDKRGQQBjOAztFHHj58biitJWIYC7RQZ6b3BYk4oEbZr4DDmEZMMEBo5QQciZFfWWLW0cCJSD"
"nr3VVT2aIzeuoe0rbpAjsTzxZ2iXzYIteRRnGATgGUiVgPZSSZ7NuSXTkgSOMztB+fgXrfXxJ6jK1ANBmjxbmwyDkbxEcTJlCzulWpozPXCk3XhbHAfNDBHGW4QkC0pKPXiYxjZogPh8drMenQo7nC"
"ormSJhCtQKep2FJFl7DUQmKqiLaGyKDPcW8ZSBDYGyQ5cZLIqSBeSrPi2TMa3hcKGU1B4FCAwkIXuI0p-g-P2mx+HOeyajREwYACsdQjGLrY9K-BZSOlOxpw2LT+vkerg8AGHMoL4y+4M4NZhaKKkl"
"t0s1SAJjQUcYVebiw49b-3QPruLR8AasgQTgYwKCiEFWpMJHt+iu2pjJcJvKGy+VlavN-9eTzuVazPDviaClS9ojSKmtekTT0MC5C3Z0T12tW+cZctZpadZliNgCxMehEqUwJyEQOAJR4qVyI05frR"
"iRQpSBo3AR4tg9GwMR6tA1gOc22xhsmi0D8YfSRKBCMKSLxtoa8jwf7cHNoRij8EOJGUkGIIZxLnO3Qk-+Lf0l4TJcYXeejYAWCQEVXzRwC8mpJPPo0cSIs4HF0-PmH42gvXYNpUB8zHwnIqgHkFWz"
"awNUSBBltTwU4s4JvDekt4ZAJOBlHRrEERBekrMqQ1nODjozVQLUVAPCY+ZGvYeF-5tgH-wwirl1AzCwOEIBSOXhQNFdRYxT4r0TFQQRWRlZWCJVvlw42MGZlr--7OBgiHACYt87lxWsShGOKjVkMG"
"oAa5EEthj5obkmjaAAZNr3T26dd1GBq0Bw9WcwnbzY0alvFZxWL+7N2aos7h4IY1Ye5EFwpEe+V5a76YudDdkiY6GMy7OkTcWQMdXq4aX71SrnnGhm5DJr0U3rh4KSpbtJY3qQup6c6FBtZuMAmEc5"
"TCGpLY5h50UTM35uZXdixE0gTSNckSxCooqXeaCUQqOwp+XTP+COs1GxzVo8z5cKd8PEFovR+pp4WYTWpPPGwMlrSUH2tuaE0EUihjs38eLNgYrDwtiQQR--ycYKPQdh-x4jzrePgQFJVJTmuLbWAf"
"11DdDD3O+Pic3TqwKIs9euaDo7O7HzTenC7ceglxTYJzMzUdsF0f9cnPk35Ti8JC2QLOrZhSnRC6777rmdJEYlvnMC+GOjghwoVXuqcFfxU+mZtm80UpcuPg--B7cbNKrgZcIqEC9yh3tZe-Q0iBDY"
"2OZhQcPgyFmaF9BPghFbNKPAyzTTDIc9HHX+fzVPUzHEo9BPSZ0xqX+C7m0mJeIO3K+C12P5twfIP--y869pYmYP1aGTxMM9qg34YeDPqVcU39VbWR5NWIj7-wd4iAZsTVP-s3HRlK6--+H0YPV03s"
"iNaY6WJJfG4RoHfzscitsRY0Dw+zFEZEosYZ5uK28Xiqf9ks2HkZCvAgrUrHAtYmlT-du9NLQqw9mSmUOY5N4GS07rkV1c-D2sjF1Rst4mfqZz6XlyIUdAHD+bp6+pMhWAgCWLOap1fBzEUoxwrZDT"
"dXcB1to+dw0jVlUhMJaJ0-gsdeh040yfZNNjy55eCuQZJfpgB9VoxUK5TEp4-CcYy0AY2e8RC227SRMCBIOYSYRikB5jARS3LkmyEzKGf-snPkhgqS4mFabXwUUq9mS9KTlhqiSQDoyYH0pBKsmB-w"
"60WQbAlliTDLxQxL20FRQyJRScrjJy6UGJp1YcqABt50BJHQKlvyWIUD9vDQXhkShYEqXjqwxBQqAs8IEl9pLCIDh0JsiRPmZRqWSLwv5+7IRHBuuQnRh3Y2AQa3WBSVZ3YMFcIOmCJCRPbjUBjbmS"
"+jvs2ezyB2jyzyICo0C-KTci5Pl6YzqBKj0IOA51+KgOnjfoWeOy3npiiSi67tN7npyT1sX8TJM+Y-s6h49PIA+jpfuT9a8c5Y7AomZvZ6Rki3eFPk9ueHp1WwpsCLVae-9fH--x0V7uPVCCag3Fg3"
"Q5QT-rYzfMfulNrghLz8cuVSeA4ta-Qqs4NBZvwtJot8hBlOPPopQyH5QzwRZ7d1QeHrO3f1f4fXo4OViL8EUzIdUjV4zk14akwVbZs-JRl1lxpHfxuTjfKq7xSP+C-5cbQ1-8-FVou8c1OColl7fD"
"VCv8fOa-QklasUOT9vemR98O63+-hhH59xHRr92h8nk1dn3SG-Bm6KR5cafJ91PO6AQqtosmk2TKO--4+ZKuo04fTJAL5+P5fNNfjsyQtQSJ3YZPfO7--n4JoP5YPENdUXu5NoKZge+-uJtx9G+frU"
"bFL9MYPGQXJNaKiyHesVHBjSu+3-56ctxZdbfCDxWfIyIoq9nzAq+nO3JCo1IwDs7NNRW3fK5nCEss3zji0XSFYoz6s5xhgl0gyS0j3dHsVpkKZU8iZ0gyUP249UZ8eZ-Gbwv0lqwwRjJMTE7nvVBY"
"od6Lb7e+rRljNnwedOGh70J-AdT7NbGdfajDYnYtnTKz9lC+KEJ7Q7qWd9OSAU1rJgSwh0A4ZuI1FEfAFlEEPP-x7TGyYjQcQiYNrjJTrkScNqwAh3NYFZFGvMKGp5yJ0aaIAiG1xLRZeJYbVHEOvW"
"sYThiCP4cAlh10uLgQ7kQ4eYJjwLq1H-k2yMOmemHH6CESLWYwiEsKrhHkOqeGoiEngJAZhCR+DkDiMQabFQR8qwRebdJj9aOnZBjDwZwMIC-lHj3Dad8bHF58wKrhExoZ5ji1xhbUkhYUzX07oRJC"
"qgz1gbio3HiP6soj64puRl4A5FboW3H9CcoGXin7fnEY6sT3YR+zhYjVGefNuHwxcqIFZo1HgTgqlbx+MhTl2bGY5kaZ1qMK4kBWozjx4MdPGIMCAGw5MaapgVYJ82gvg5Ty2JIeKrV8zKLEkDY--z"
"0Irwh02DLPjZGo-kJX0AtbZpauzlmALjaRkXqPYVZY6csIUYRBb5ONOflQ2rFRWsxEk-zRVFDDCbkHVOp2qUiNLSH2IJswCu3B1DilUIj7B8yHi4n--guVZUE9QCS7HKY2IVxVAziFpQmLywTbwQhm"
"BlMfCoZihX-+WxK-fFdDmyBiL3Y02EqiRiOSxKJgTc9+BrojuPNC7eGRBqHOpSBHpgf-38AIugct+7w6Vsti5mM3EYBga8KVLZ2WowIMWDUSNmplCr5EcJDJDOPwlZUKePSCRigoAbyIs6Er-5LUeU"
"qryt90dES8YfIGRtyMlDnszyJYhZo6rDcE-ClsqSIQzMHl-dQ4Y0rJCWEOKhzc34usMQNJw3kqFtjUml1lx6WNjxTALmqDEs6ZEwsq+pn8dRCqTBmGoIKHB4sd6FK4KkDlEn2kDWJc1OdBaIChX1R9"
"UH-+yPC-oyljJ4EizpcqHWKGgCHyycSnNs+HNUnIHYVLQbx28tMSDbOpCwjyP--8AAo3eFxzMKR-olRIeWbnaCyEEKQpFvQ82i4RlSL2a5SH5NGJwYUdSeVakpPlRe3zw9tXUj4zUwBy9i4B9J-+OQ"
"BbQMeomNrupKPO1b12g9B76s8FGMOMKNm4qHAxIodqSBQHg0-nyHTIcuOUmNJLTr-gjDDFv0Y-Vk06fSqxLWGSth0o-FAMmIrHX0A6YxEyv35L26LfFknz2pYdRuwfmWlkUyyAybRjKq+MKzGUjrqu"
"kcFH-diRvxcDshvfr2BdzcmZ8JqlORTjXDeniT3dLSFGeLDK+P0SW1-NQrrjOWI3-+LiX6-h9tHzzmt3fOnQFpRKwZF3axFM6OHJxMzVQLkgo4NaMrLXTYg0gTD6fixSGoCQh-2wicQJYlv5--041c"
"iXFc580tpWOZwONF1teUXRxz4rjKNUixUzdXFAoBQ8oFPu7C2LwQb6D03VCdTkXEtPRjOzAxN+SlP5PwdQiNS1Z4RX18KFGT7xGQ7-HPg1FH3GtffPRG0WKiV7cVj0gFv7p56lTwjDJUdBZrJFknA5"
"0EzbJqRAZEqPyI3QXdJEr5SVRHMOs8KxBBYt-45bIczvY4MpDERnX6AbvZAhYxYgKoJtGA0A8PJjXbaH-p4kBKdS36QCQ3QoVw10EX3kLQrp8kITjBMcuKnItSIcCQkhvUpEEfAqMduzLjBYDqms6F"
"tnNjTKKeJWViAR4Q6s+vGyi5FAGQItgRxdyzkinhzcAQkdR4psheCDGqxERN8NGAu+WydyAVIup0Hm1UxlfRZcg8aNMMdagGZTtwUBuM7FSfcHjnWCRZ4s92imjS0uTUJDU+29K5Kt1X0v+IdeCoeT"
"JFQ6ucHkyBx2TUuya5pvX-ytvIheFEfJ5qVeM9hv8oI-ke5wfqbrWN7b7PFfbh---wABp2QqDVt4FwN-Bslpg05eGgNa20JVWk+Y+1p9h1kgAz8nohvV4kG6YelEkGwXVJ0-Hg05Oh-YasiQR+6cld"
"aKoVhILQco4aNkvEezw+E2los9aG42NqXM4NMwaijjHJAq3Lm5rHj28pGjn5fEaTDcqevZfJW-CzOHlnxaa+LuhYIOTy8KVI0DqLT9feZcvoGmT0bK3+6AHMffE5xyJ1d-xfkhf0ex9NmfTo1nFT4Q"
"c8G6TA7jN22Zo9Y6sEGOT5anx-Ly0K8eKrhXd-Psi4I6TfVxKj8gBoQGT124NHpL0GDv4BUavSVil7fc51P3bKJECzc2bw5PjUl8foxC+0z0eD31YthKni0SX99dvZDHyx3TQOROjZoTlofPv-fGvK"
"ew-f6IbAKkr+NAo9FHTm6tW67NGSOtUN2r3G2loFkVKi2aqTQyPpDnr8LMWFLcGaIhk9oFzHRhliE6PPHka9EV17anMn4hBlpynoKKSJdKsZoczdjRGg0JEM1rAIMLkqdtE4yVQgLw2xdY7Vt6SQgo"
"4ypuQ2DG+bpbuaWbiMQHggaEWhKrAyMtyoYcMBjQDL9oRoWMjOOAXbNfEJtIG8Z7itIqFH4Uo-LOaPD0GDskzJdeN5C5AlYSHKEbkwWzCjGRjKnUmAwKF9RgVwiWuLQUrpxxWJEojCEJgV2BR5ydGx"
"MgjEUMuWAbhV1q8VxYy2csC82aHQLnuv0xKbs-rFVxlEomOHCiOIrUNFkBqR8nizuLq8qewpSSFFwpifimwf-HW0ozbRjNboeDH4gVitjDyR7EJPDm9T24sZN28s7ghw87lkmzDn1J1JqG5g4CH7N6"
"QyCjkXF1tFyHCYyKmdWyZGfJiQSREEYLBoZ5jQw+W6qhMngAkC8op6TDUoH7RpGKP+O4r0HIeJgtSEDGmO1MYDGnYKa8Mp2GtVDCL+jAOsXiRIy8BTGVVfFdOcx0tTUpsSp0Px5RQd5SLAaSAyVj5i"
"eCsDiFYGIXGjgOEKtGuCbdKcfpwsOFZmJAmLpx0M2ha52ApwqtYCY-p+fFxX8QqpjRGMJ6gthf+HK6PVgR7RgV5Gh0HSBISm9nUZLk2AFFiwFh5cc4qxw8dUyMjLz8xCWwD9tZ9xcV7-9eHENkpZkJ"
"YgxV448BpxQ2BGiSC1axa8GIEyvEiLIEjG1pgNClkzeFCpmYGEpYrSniQ-16wYQA6gceKOlIxSqQkB2kIlDi2dAZWOKxIFJOEcTZCbI0JSUUEOWmKXmvTggglQePUWhWWU5zy76UDIjSqYkoyd7cZE"
"OWvChFAAWE9EpQd4dOefKsnHBwLxMc7mJhKfJGiKSgB9O+mzgYNAV87VEuDw--FkM-68Lvrm9G83WsRRgkWNqFjoCZOfB0y6jQgKZTj0vxRzxVYZ0wUSA1--04i4NEyN-fJYhvxsBjAmPwreYAURKY"
"LcpymrI4cdNcyIuIgSUpDWbRFLjxK4WQCW5PUiYDgIkaX-zWBgIoT2zZm0IbYAdpBqbiSTcMs+qGYySRiZoEjGeddkDiSkBleOrbFYrrlJDQXpiHfkSHSKK4bkskF4mDgVw1-oqXXIVHQnEC54qFUW"
"zINpjBc26uDCQLBgU6ufQxxY6zK5OG3iQGqebLw8ckQbj3i4InJu--VsN-1yvP4OlwCfVwMoePyrWxGJHmypvui9FE6t4YxyHaS8GeSWfkioSFmJfpf--R3gOFxZJf+f09E2PTrXCcDl0tXOkRMZg4"
"Nnclpce6TO0QW0kF+OnKJMWBC+-fkz301JuVk17mw5sMG+bF--FmEInwoWn4N6IM7W1C4Z1XAXmsxRXm8Gn2H4WjdWfSG6vhdEQGyaqooDAPgT99Gfl1HM-+KucIW7NtL4p-p4GRDrYt4Lx1u7awuB"
"vME4Hf0Z3AFojS88gfH3SbvTq0BSYlv1W8P6mWw6-VAmCovEGu10bCGQg1WwzG1V45uB8uOW6ko0NIy9M4+O9INenqCApILmwueja0l5EDpg8E5QSVlJLfo1IMRLjQfdRVVNun6OHOoJAl0KOY4f4W"
"OUCh0kNVWCSZ1CCIyw6UPOMB2Zu2JHLeUFJq1Rn4A7S7WHIOm0M+XquUqD5ULdLO8hBywv3Pp3HDj4dK1R3o6ELFFjmEkEud4Iai4HqXqyzScexDY5sUgAVN0Z2Ij6FsHcpdjRM34J0kSODw2iFC7W"
"ieni0Dgz08oTPPzw9hjUqyFMOFVurb8UBqDSIaiRwwSsHU9q260HxYOEQgKoGVkluiKHwqQxufJI5bJKHMfDDqbQ6N0NsEETZXOmUr-pwwOcty28bo3cDetVK1wPhK6Pjhkgkc+OJ71-2baIIluic6"
"PSz+iZ0LYHNhmguYx8LV4oGObK9L54J2wQTva5cDnuteuJk7aGuY+PC7hkmcpr44JHria9tED220xQwQ63vkS1bXa4oHwMiniwOdC9roWRxtfE50rYWyxNc5fBgdzywQNWmuGB7pGtc2Ri2Ohgjpg2"
"0t44XTOdG1a1JFE2KOVrFx1rXFRBtZO+JcmB7Xqga96U-8VkL3wNdB7myNrd4l2QOe6JDaPiqlfC2KSOKJHh9U7YXNjS2jiX75XwRPbJJK+lq4IGOvhat0zmRVNmc+GiCBamtdDdAx66nVsa1k2h-z"
"QzwrdFY+OJ0booKYXRZLoYHwcDnRqcxz9jVujbDghta2BjmxLmkic9qZnSQUQuWtnHbH8E0L2MdgkbAuNznwPW5q4HyWP7rnfJE2dq4oGOSH--+FdcE";
#endif
