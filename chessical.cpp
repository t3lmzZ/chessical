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
extern const char CHESSICAL_STRONG_NETWORK[];   // that of strong mode, as text; empty: there is none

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
    X(OrderKiller, 600) X(OrderKiller2, 500) X(OrderCounter, 400) X(OrderVictim, 64) X(HistMain, 64) X(HistCont1, 64) X(HistCont2, 64) X(HistCont4, 32) \
    X(Repeat, 0) X(Threefold, 0) X(BlendMain, 0) X(BlendQuiet, 0) X(BlendRfp, 33) X(SeeHist, 0) X(FutHist, 0) X(SmallProb, 1000) \
    X(QNew, 2) X(QCeiling, 1) X(QNeed, 0) X(QChecks, 1) X(QOrder, 0) X(DeltaNew, 150) X(FutSoft, 1) X(Smp, 0) X(Hindsight, 1) X(AlphaDepth, 1) X(TTCutNode, 1) X(Delta, 30) X(DeltaBig, 150) X(QSee, 0) X(Window, 14) \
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
#ifndef CHESSICAL_HIDDEN     // (another size or limit needs a network trained for it: -DCHESSICAL_NETFILE)
#define CHESSICAL_HIDDEN 256
#endif
#ifndef CHESSICAL_LIMIT
#define CHESSICAL_LIMIT 150
#endif
    constexpr int Hidden = CHESSICAL_HIDDEN;           // neurons per side
    constexpr int NetMax = 255, NetShift = 14;         // a neuron is limited to 0 .. 255, and its square is what counts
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

    //reads the network from the text at the end of this file, in the format of Ev::readNetwork. The rows of the areas after the
    //first one hold the difference to the first. False: there is none, or it isn't of this shape
    static bool readNetwork(const char* text)
    {
        if (!*text) return false;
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
        auto row = [&](auto&& put, int count)
        {
            const int k = (int)take(4);
            for (int i = 0; i < count; i++)
            {
                take(0);                                    // fills the buffer: a number has 44 bits at most
                const int ones = std::countl_one(buffer);
                u32 z;
                if (ones < 20) { take(ones + 1); z = ((u32)ones << k) | take(k); }
                else { take(20); z = take(24); }
                put(i, (z & 1) ? -(int)(z >> 1) - 1 : (int)(z >> 1));
            }
        };
        int head[5];
        row([&](int i, int v) { head[i] = v; }, 5);
        if (head[0] != Hidden || head[1] != Areas || head[2] != Sets) return false;
        Multiplier = head[3]; Shift = head[4];
        row([&](int i, int v) { KingArea[i] = (u8)v; }, 64);
        for (int a = 0; a < Areas; a++)
            for (int f = 0; f < 12 * 64; f++) row([&](int i, int v) { Features[a][f][i] = (int16_t)(v + (a ? Features[0][f][i] : 0)); }, Hidden);
        row([&](int i, int v) { Bias[i] = (int16_t)v; }, Hidden);
        for (int o = 0; o < 2 * Sets; o++) row([&](int i, int v) { Output[o >> 1][o & 1][i] = (int16_t)v; }, Hidden);
        int half[2 * Sets];
        row([&](int i, int v) { half[i] = v; }, 2 * Sets);
        for (int i = 0; i < Sets; i++) OutputBias[i] = half[2 * i] * 65536 + half[2 * i + 1] + 32768;
        return ready = true;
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
            int judged = -32768;                // the evaluation, if the node before has asked for it already (else TT::NO_EVAL)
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
        int s = S.quiet[positions[ply].SideToMove == WHITE ? 0 : 1][threatIndex(ply, m)][m.from * 64 + m.to] * Tune::S_HistMain + S.pawns[pawnKey % Strong::PAWN_SIZE][pt] * Tune::S_PawnHist;
        if (ply > 0) s += S.cont[S.ply[ply - 1].cont][pt] * Tune::S_HistCont1;
        if (ply > 1) s += S.cont[S.ply[ply - 2].cont][pt] * Tune::S_HistCont2;
        if (ply > 3) s += S.cont[S.ply[ply - 4].cont][pt] * Tune::S_HistCont4;
        return s / 64;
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
        const int judged = strongState->ply[ply].judged;
        strongState->ply[ply].judged = TT::NO_EVAL;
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
            raw = judged != TT::NO_EVAL ? judged : hit && tt.eval != TT::NO_EVAL ? tt.eval : strongRaw(ply);
            const int correction = strongCorrection(ply);
            best = corrected(ply, raw, correction);
            const int stand = best;
            if (hit && TT::cuts(tt.type, tt.score, best, best + 1) && !Ev::isCheckmate(tt.score)) best = tt.score;
            if (best >= beta)
            {
                if (!Ev::isCheckmate(best)) best -= (best - beta) * Tune::S_BlendQuiet / 100;
                if (!hit) TT::strongStore(current.ZobristHash, 0, ply, TT::GreaterOrEqual, best, raw, false, Move());
                return best;
            }
            if (best > alpha) alpha = best;
            if (Tune::S_QNew == 1 || (Tune::S_QNew == 2 && Big::ready))          // (the small network can judge a capture without playing it, see below)
            {
                //Captures that can't matter are left out in two steps. First those of pieces that can't lift the evaluation to alpha,
                //even with a margin. Then, once a capture is played, the position after it is judged before anything else is done:
                //the opponent can stand pat there, so a capture that leads to an evaluation <= alpha changes nothing. 'ceiling' is
                //what the captures left out could reach
                const u64 enemy = current.SideToMove == WHITE ? current.Black : current.White;
                const int need = alpha - stand - Tune::S_DeltaNew;
                int ceiling = best;
                Board::CheckInfo ci;
                current.checkInfo(ci);
                u64 victims = enemy;
                for (int t = P::Pawn >> 2; t <= P::Queen >> 2; t++)
                    if (MostGain[t] <= need) if (const u64 x = enemy & current.BB[t + 1]) { victims &= ~x; ceiling = std::max(ceiling, stand + Tune::S_DeltaNew + MostGain[t]); }
                if (Tune::S_QChecks) victims |= ci.discovered ? enemy : enemy & (ci.checkSquares[P::Pawn >> 2] | ci.checkSquares[P::Knight >> 2] | ci.checkSquares[P::Bishop >> 2] | ci.checkSquares[P::Rook >> 2]);
                const int first = gen.collectCaptures(current, victims, victims), end = gen.next;
                if (first < end)
                {
                    const u64 testMask = current.legalityTestMask();
                    if (Tune::S_QOrder) for (int i = first; i < end; i++) scores[i] = SeeValue[moves[i].target >> 2] * Tune::S_OrderVictim / 4 + captureHistory(moves[i]) + (moves[i].flags >= P::KnightPromotion ? ((moves[i].flags & 0xE0) == 160 ? 20000 : -60000) : 0);
                    else scoreCaptures(first, end);
                    for (int i = first; i < end; i++)
                    {
                        pickBest(i, end);
                        const Move m = moves[i];
                        if (m.flags >= P::KnightPromotion && (m.flags & 0xE0) != 160) continue;
                        const int least = Tune::S_QNeed ? std::max(Tune::S_QSee, need) : Tune::S_QSee;
                        if (!seeAtLeast(current, m, least)) { if (least > Tune::S_QSee) ceiling = std::max(ceiling, std::min(alpha, stand + Tune::S_DeltaNew)); continue; }
                        if (!nxt.playSearch(current, m, Board::needsTest(m, testMask), true)) continue;
                        nxt.Safe = Board::givesNoCheck(m, ci);
                        if (nxt.Safe)
                        {
                            const int theirs = strongRaw(ply + 1), after = correction + Tune::S_Delta - theirs;
                            if (after <= alpha) { ceiling = std::max(ceiling, after); continue; }
                            strongState->ply[ply + 1].judged = theirs;
                        }
                        strongPlayed(ply, m);
                        const int s = -strongQuiet(ply + 1, -beta, -alpha, gen);
                        if (searchStopped()) return 0;
                        if (s > best) { best = s; if (s > alpha) { alpha = s; bestMove = m; if (pv) strongPV(ply, m); if (s >= beta) break; } }
                    }
                }
                if (Tune::S_QCeiling && best <= alpha0) best = std::max(best, std::min(ceiling, alpha0));
                TT::strongStore(current.ZobristHash, 0, ply, best >= beta ? TT::GreaterOrEqual : best > alpha0 ? TT::Exact : TT::LessOrEqual, best, raw, pv, bestMove);
                return best;
            }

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
                eval - Tune::S_Rfp * (d - improving) + (worsening ? Tune::S_RfpWorse : 0) >= beta && eval >= beta && (bm.isNull() || ttCapture || !Tune::S_RfpMove)) return beta + (eval - beta) * Tune::S_BlendRfp / 100;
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

        if (!pv && !singular && hit && tt.depth >= d - 4 && tt.type != TT::LessOrEqual && tt.type != TT::None && tt.score >= beta + Tune::S_SmallProb && !Ev::isCheckmate(tt.score) && !Ev::isCheckmate(beta)) return beta + Tune::S_SmallProb;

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
                for (int i = next; i < end; i++) scores[i] = SeeValue[moves[i].target >> 2] * Tune::S_OrderVictim / 4 + captureHistory(moves[i]) + (moves[i].flags >= P::KnightPromotion ? ((moves[i].flags & 0xE0) == 160 ? 20000 : -30000) : 0);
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
                    if (!inCheck && noCheck && lmrDepth <= 9)
                    {
                        const int reach = here.eval + Tune::S_FutBase + Tune::S_Fut * lmrDepth + history * Tune::S_FutHist / 4096;
                        if (reach <= alpha) { if (Tune::S_FutSoft) best = std::max(best, reach); skipQuiets = true; continue; }     // (it might reach that much)
                    }
                    if (lmrDepth <= 5 && history < -Tune::S_HistPrune * d) continue;
                    if (m.flags < 32 && lmrDepth <= 9 && !seeAtLeast(current, m, -Tune::S_SeeQuiet * lmrDepth * lmrDepth)) continue;
                }
                else
                {
                    if (!inCheck && noCheck && lmrDepth <= 6 && stage == Bad && here.eval + Tune::S_FutCapture + Tune::S_FutCapture * lmrDepth + SeeValue[m.target >> 2] <= alpha) continue;
                    if (stage == Bad && d <= 9 && !seeAtLeast(current, m, -Tune::S_SeeCapture * d - history * Tune::S_SeeHist / 4096)) continue;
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
                if (m == here.killers[0] || m == here.killers[1] || m == counterMove) r -= Tune::S_LmrKiller;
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

        if (best > beta && !Ev::isCheckmate(best) && !Ev::isCheckmate(beta)) best -= (best - beta) * Tune::S_BlendMain / (100 * (d + 1));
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
            if (q == here.killers[0]) s += Tune::S_OrderKiller * 100; else if (q == here.killers[1]) s += Tune::S_OrderKiller2 * 100; else if (q == counterMove) s += Tune::S_OrderCounter * 100;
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
    static constexpr int MostGain[8] = { 0, 160, 400, 420, 580, 1130, 0, 0 };      // what taking a piece can add to the evaluation, on a good day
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
            helperSearch(*searchers[id], id);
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
    //(strong mode: half of the helpers search one iteration ahead, so that not everybody does the same)
    void helperSearch(Searcher& s, int id)
    {
        auto kill = [this, &s] { return stopHelpers.load(std::memory_order_relaxed) || completedDepth.load(std::memory_order_relaxed) >= s.depth; };
        while (!stopHelpers.load(std::memory_order_relaxed))
        {
            adopt(s);
            if (s.depth >= Searcher::MAX_PLY - 1 || s.depth >= time.depthLimit()) break;
            if (strong && Tune::S_Smp && s.depth >= 4 && ((s.depth + id) & 1) && s.depth + 1 < std::min(Searcher::MAX_PLY - 1, time.depthLimit())) s.depth++;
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
    Big::readNetwork(CHESSICAL_STRONG_NETWORK);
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
"jAEkAQBAEAQBAEAQCqIQmCpJYbAuGkOhSGEbxyGMTwzCIQxCFMVhSEcJAdDUOxGEcQxACIIw6DwNQ-EMWgrBcOg1B8KxVFgIhAEAQBAEAQBAEAiDJN5BqSzOO8vEFIPSMmBKSXEBoqRWkxKaZk6JsS"
"mjNFSLUipQSalZG6O0HojRWjFGyL0bIdPlCCGETomQ+hxABunggNA6B0KHyeZhHSdp5nkex4mQgFBKCzxQQeiBkKIvSIk5HySUko-RijZKyVE0JqTqmJKiN0jJaTKmpLyTkhI3R+k5LaWUlJBR2jhJ"
"KRkiJDSOkRHyQkfI8RqjlH6RkdogRaiJESHkSIpRIt9cK4V4LzXkudfSyllLbXEt9dS1VrKiVwrtZa2lqrRVqo1S6pFWKwVaqtT6elAKIUMolRikFAJxUCntPafk-KWT2l5PCfU8p8UIoNLydlAqGU"
"WoxQSg05OOnKDm9zU5ydNOa3NblNx+5UcnuXXOblZzk5QcpOVHLLm90S6Hc+uR3ITkZyc5YcvuWnMDj5xm4-cfuQnJDklyO44cfuOHHbj1yG5NcluN3Hrj9x049cjuTHIjjdxW4qccOKXEjjZxwTRe"
"F0QZNGOZIyikLQgDgKwYiAIwNA8DwOg4DIDQpBwAQlFMZw7BMNRfCkcybKUhxTHsKQ9IspyxJkRw5CwARLJ8mRDAgLAGEQCCHDkQxME6SAIAgCAIAgCAICRksI6Qqh1HyYUhIMQUexum4dKBEAF0WB"
"QkcRpMlYWBLEoQI9DyP5HkaRhHj2QY-j4QhBk+TJJkwSRFEaRwgCAIAgCAIAgCAiRK6bkypYTOkZCSTkzppTgnBM6aEipYTuohQygVAp1SomRQqklKKXUcoZMiY1BqYUopVSygEypVTooRSKkFBJzS"
"wlBNCd09p5TimhJyO0YJfTImRLqM0gqcU2p1UCnVPKaUyoZUqn1PqdU+qZQ6j1RqpVGqNUipFGqUVSqpVyr1SqnUooxUqrlXKsVcqRRyjlQqrVWqxVCnlEqNUgphTqmVKKNUUpJSSd1IKQTyo1R7V7"
"VbVzVjVbVLUzUzWTXDWzWrWbVzWLVjXzXLWjWLVTVjVrWTXjYbXzXDWrW7XLWTXTXjXrXbXjXbWTWbVbVjWTWLWLVzUbU7VbUjUzVTVLUDUDVDS7UTUbUbULUDUDST4RfCr4gfFL4ofBz4UfBD34+J"
"nyC+Tnye+N3xW9+Pe74afFb5EfHT4hfCT3s+BHxE+PnyK+Rnx4+KnwM94vhx8Pvjh8YviV8IvgF7he53wo+B3wS+C3uZ7aex3tB7Me23th7JeqnrB69evnrZ6fet3rJ6ferxkiGEoDgiEYXlKAoeCc"
"FAeDALQKBcOw3DALw+EgJwECUKgsDALwpA4CINB0IwjB8EQGhGBgVBkGgVAYEIVgeAwLAsAIMhmHojiSI4yh+K44nglsV0Buonztz3CIrbbjfBgB4Wep45XugQkya84S59sMecg4V35i28LcJb9D6P"
"G88JbPry5ZT26vsnC+3V023jtNddt+owE5L1lw5MWOAb5ZkG1uGFd5ZaU4T5XscNZR4aXtDZn36tbDgQCFaZ4dXypDj0p26SwtcWZkTHbllfjjr2O3bhHpTLHTigKvC689UzHoO-XPDfjzKO3IsMOK"
"nw4uWYYXfHoOzpBdYRSWVUtxR0AbRNZWqauOGJdctbJVgFMuENY00Rgcaaqqiiy4gVvSu5wjxIXdSG2cFUT6kUFqJPc8amulO4iZnusKKWC5zH0QFqUQgJ47aHUSCccLX1VQS0lRUEk1i3xlbNXCaB"
"ULALQ2yOQ6SCZRFVQ+5VtMdw4aExIjehwAEaBtAmWDkXW1QI3xkdZSi1MxqalGojpotfKSBDpVFkKy25bXwR0ufNMcxWyIAYyhuRHSc0lTlzBe3Pjl1ljFQhQNU2nlxdobvrLsvNdITw4baa8s35px"
"HhyjjLTCGgcmhBuG8onfLkPUOKzwDIJrTLRd9h36a47QlyiXHtcY7zxwqq5XYtdssJTwrrw7K-HqpZctYmolHXsow69K4mPFcY41yyvzjPXpE+u+S9abdOFMpdQ48U4Uzrey6wHrMMWYOdQ6ly1LlC"
"Jc+kzNa5134NrzeWWWWWUsN56MeW98uRbKdQuXAceel4sTtvoFodExtLTdwpjgRHgfAyrJ3vfRMtYvrtu8cM8adt8t+cK572l046oo65LXM7XGq6JbnlwvCvSoZRz2fddOe081kFY4ovQSgGYT04Uy"
"w3wjzTbO-E04vbloAS6BxXHfoWa9S58elefTlnXqRtnwmoajy5zymcemkKQUK2yvwwHmGnMs1XefDRNZo-Oa9OLnz0479LEo725ZnZOe3Aq533DmdsGhxzifXFd0rx7Z0rDbYuer5162HmW9+ZvvjU"
"uy3CG+0m6aS2viddONGPGBJmRcOjrhpz3cn1HnLhThlXpbjTppylppw7PnxvHm7tblv1ONNh11hSfI68Zx6Yzbp0whXANIcErTKGzbTA34YsHMw1HPthrTaC9sDVAJU6YhyKHaotpvfPPfVeMeiiuc"
"9g4bddqb1w0z5tzZu3Q7359MsNeXDDA+lIPx1kynwd8TtQnfTOQmOfPeGuD3omqDLXKRSonJJwlLlso8cIb4bBy0zXDfaSb1POfCk+VMuHPPPCG2ZW7Q5J1hbCVtl4Z9g2wnz1thHaB681jx6bdKzC"
"1dRhOkIBjzKb3LS+uwxQuKbY5BpbhzZ5adaKTdstkzlg+bC+2PADgtNuw9LvHWtcdOea6nxjlyy7PTPDll166zftxwmmulze0pinWeO2G0MHHPj0n0OPHPPCzQQjN+VF7ZW44yq3MsI6bHwwnsevUV"
"GOXbDfXSOXPXpzjy05cKw0wzUiM8tQ4cpx6b8eHPlrJnjDn0pXrXMsnw6adOMd+nLfHJMnfPLTrAedseNsgw2gER258YSPLfkEAPtFNdttMW6YX65vjmk3ee-EuXS6r1LLt0S8s3rjxrWx4LmteuES"
"niubcA4JyfLHnW-O-FeT7HFeGOcNjgEN7Jtu2GnHG2Qzwt15v0wngnW6V45Ha09hZ+fHDHPIOHTFIa8O2B8L6HfLtkm8eWGu1OBcNElW8MNIhbHni7YcOF+Xas+W-XlXmZzHlfkc7Y2w55ZAZY8etp"
"2oFONLYa88eWclrjrHoeF99trBkusukY8X4XC+DYX57C-Qs+tqJtDATsENemA56LrCUsNDTnuMhlZ9p4c+ShO97SvxDnTWj35t049FonaG2qhi+supxpXGq0wz55iluFBbnxdOUeEMwlyio8sldI4k"
"cH8ZgZImsFRrfDyP4ocQyMYVVwDoCIOuzEoODyTVvfeJpEYC1QubOOYhvTFKFYVyA80QJyP--8AAomRwqTxOBZBiIcz8O2wH4TxuLQ04uQXEpIn+AGP---gAFSiEtIhdx0JyxdBdifjypVAiVjMVU5"
"Q8Tlhm0mNQ0jDYqBSg81kXWCL8XNDr--dV8IZZBbPXBVG8GCrvCn1v--4Mc--5Y8qDD5plL-8Ikwi4kVC-4z0BhcsVFPL-mcv8UPaMegmJnrvDqlLaWEYZiIan+7MUUHlrBcQH8-4USUFCXqKwKRS0"
"2RICihNxGKkxocYRKmUGoZAR4qXIBzEZWGFI4sOjjxgmGBAxCkqmYeHH0yAuHFOfUlcECUNTKcwkBmExAWiUh5o5XKzv-N-9mVHhzQCAEQqcYDxo4XlfNijcCHWnfCOUhESU7f7lO4BZcTJjMFc-8A"
"kkLV4fab1aIxIeminiUiWFlJkGJ9igchCzvPZQ2cZtEQT-+RVgLlSOEn1L4yDMOma8rFnDpYVxQMxDf4EyA6kE0Ns40WA2ALMjlkACoNIdjFn0Y9i0hCAmA--vUWSGJlKTchqE+mH2SQivWgR4NRlB"
"7AlBjAJnJI6XSWLMUoQjiMiDAjI0MaDByaUOxJECIBxcCAyNYUISIedinBha2oP6I2DEkBw0YNlZsoRMmHmXL3YoIZNDJCChTiUgpyiYoxJBjxQBUpyjfNC4RB-246WTORJ1KxmjRmVIHpwXGRaU8p"
"DxQ9knAEaK2R-58jvCsUSxOtFS6bExR2GbvUkYEdTH--6c2ExgsqtIIq4kWSE8KOlABhTFhJEoQyP-9HJgFxgasAKHxsICn3+PPCljgG0PATpoAKFCxoEmHTenmYeAuhCokfYYv59ZXAZBOdPV5JkN"
"0pts7KKxKZBbBJ5LLFhgJv--F--K2agyiMmLhGxaBxBT8+qrQzj6UsSEwRsUtX8TYMDRgRxM4-MD1wAoGaQiCaXRUw6UFxi+vUBgEKNKl6xYMMYU60BwQ3--6Nzbi51GXRjae0N4JE9HIwqU6lQIgR"
"Vh-m5EOzuRZEghDF2g8sitTMqUHiYMcoewQFMQQwzWODUqiqB2eLbP4yH9mXLNcKAJAqgCbSGy5X-sRAl1+1GBxLSRbREe+9V5csCNTOnmzSIQJWpixelaGDNCZcpBM0PUyDY9JjnArguxMmRBkzHS"
"qELJf7v-9KXoAmV5c7GrTxF0NBQVKCVxoZKbBC40UepDZOTNI5MHUG--3saRCRS+kaIjMiEqpr-9jw6PC--8uMYyZWMTC4YtStlDwE4sbrS5+S-ypQEwgkQgecSEAqCPy5jaNxLoqlFzkyqEU627BO"
"qUWQwAYR+hYVlDdPAgdWMWlAo0eLGU40kP-v4UAV+FHkD8IQEdCN5No-LQYcxAtamEBfZmZ+qCHutcCCsKlSl7sTBMXvnyB4v--41E0CjP96jUwIAn-JhnItEMciRQsmwC8MW4gOiF8dStJWugphIu"
"-8DiU1KKnj5BYilBkybjqQpct2RiFJjTqaHA9DXS6BDzAw9ePayPjQ6r9rknYOLphJTkW0YdCmqLSBS2GAYE8exAELODtNAezI0KOUTWYtubI--78YxcyX-25gJ-0rapD4mLSHmTDEoNnimoYWLEf-"
"oR69MdVpBJAwBMhwJmiKoIAcBZVyF1pgpOKRpi4QUqOCG7EYmiYwYikwbFoBPh1xJe-lQfz4fQBCBJmGNEBleLx+51IMDbKiD0saA--mURQiDGWp4wiLwoEskFR8kXmQJwSCIjggf-pxEaNp6W3PB2"
"xZJGUwudTnG+DK1YgKLRCwm5Jj0gwuMCKCxkITnDgSILNwmE+PPZseggljFDR--9izEGsoGW2nxrsWZf2J4MfR6vdkJgEHIhmA+ICGwAmZ9iAsQuBHEpM2AcGNOI8CLJL5ANiBK1TeBj2LIof0o6Za"
"DY7IJ4JYCbeLCa0kdFiC79EUFQIogYRFBgVAD4urREKdPBCAws0J--hQAxHA--6lFhhg55ShhBzvLpyyBgQpoCnIH1RQA1jRQbTsQyQHIkVb5Q570+-WjS3Np0RqJFkhHOwovPjhn5sUKCbtglUFSV"
"kAGgwYcGrhLc5CebCT4uVBtlA0cEUSuPzzIcgFbsocGjCqtWQOt1wyHrgm+Aj2YIIQPqrAQFdrP--rTGFpyQCbJGYvCLCBqOWwoxE5XiXikgIJIbnELghP9mBGfaloI4DcXCCiSG1As9PzmhGIhzoQ"
"IdCBWACYEWKYduDAiQLYmQbGlsV-6kqpVBlGxDFOEYaEmvSrFhTsPnTimgFBAkThE1zTCjCI---+AAia1pSwbFYRol6XAOF0n16xFHCMWWIPFVkA23xPrxSLEhEZsPA-iSU8XQLDh6i1xsJQCR1CUg"
"UP+A9HODQNWimKVi2j5ByNYEMNtpIGyzYeCLOjYHzAfcEmQhnIqp5AgxEtUEgnylqBgO6KAgaZIFWWO-2UuvkzCPEwMOn---gAKd8sMHKEFEchyXuApahNja589Q--HQKhAsByRpC--RWYEYQkR55q"
"C0Rz9Y6wFanb5kafEUYuRyJX--+AAWbftMy-GF+NsNrFDEPCDFLle9IEERuUuTE6uh+y0sZCFap6A8R8-XNpOTB75SvRcGtMcQixk5sYr1BxMyRMrJqSGIhQxX--74e9OaCvUXqyWEjhls-EoRV3qd"
"srDlQgz9pcOtGh3LKE6aNAhZfAhxvyywop1TKFVHaJxNsImZQ0n3sOZMIxmRQIP-cwYqiIeP-no7xiA5GbHbOof54i-KRKvf+7VC---BJedr6qin-rCFGUFCJX-MYoQOcYLHJp+F48IDarLQz2zYIZ"
"ZZ8K5SkAXIe5IcecPZkGdQf9O8g1aePLXoSDIFWnOWVgUmmAIUpUcDSjQeyQEFaP-nR6BklnmIcoYMQpAMVDByQIuRUQUqLwgxuZJNdOB-+FCQQECXB0R1E6GwyFWAXB1gIn+4-8anqlEEKohJEaSE"
"sywG2--gywaHdF1f4wGqGhHH-53-rQ3hnfShFoZEQtw7SlLUtd0tOPdgGkAqDmxQ9xWgDZAdRnig3tO2IQQcjKAkzpqMdsS1ihTB6JUWdpyMKrfx4bBExURi0otKHBAhkuaKOjr40yUGqbJC2ENPM9"
"K-gngIS5JYAiUWiCpKZCIhcUaEH--+ZFlY0CnHjgI0mWI4KLTtsqhgghGmIijwEAtiCJgmH5NIpi1NYdJkn--SKCckkiZ0S8PoWowLBYCy8wDB8Xa71+Jc-tq+KSTMs2nfn5qUmKP71KtVsYqG2Qgi"
"1K0ksAz--+WOQbvhE5ZapDogwbsBrz08fBm4l+gOeHaLaIBddVH-z-0ceLU14WWH14pvBCtUhiRYkGU2iL-9qAQZQ22dpKghbT-4MnhwjGqAsalYIPFssydUzrSMzKELYylpIEMhZGHMDMqf-834K8"
"bgBGALUsXaKhR8TZ9XiCj6f+qd7jkNKq-mUL1jyI3UWluh+v+awJNof--4ACFd7sKNoohpBzP+GnuSBo2afahf--4ABl5bLbEAAYOEMGSEK+dmGYhoeumDUwYLf682HeKCg+jhEY1i6XOpMaHLDC--"
"+DjYUONtwhVTjbQnho9CLWiSc6ldoj0uO-6lKBEfYgExUIMMig5QMQUvCfEg1ZQsRaDvLBZFIXdL-FNgBpnSlaks5py7QqtLMizCI+zHxceDoUgJUdSIx4OXaJIMQu-zJYEaAcPBSJhGXAPFH-gZFY"
"RQx7taoGEGoKuhk0mhFCBwgwTNBQk5EzJhgGDihkT-9XAV+h2ouBRADgxiE09WEJIyzDQkk1IKmf--gyBxSEMi+7-wEOPmnt8BQH2IGm-kv-9DKo41kGJ+dAkFREcp--o2MpQ4Id--7WtPFh3-8WII"
"m4hUKFxZsgBPFYS5rjIrBv4kjGMWlhRoR5V47gTEkBV-kYkbD6h0RFQZeXEjW50geRlYgR-z8XlTb8mJSiF5MkPnTluGi14LBzZNEPhUFiaLjlByDQhyiGBrwiZE17koAAK51EALeXKoTLU79SgUng"
"jZyxCH06hwajBYEQaaoGKou2FGRn-pzcvVj2UyXeIG7ISzwD5tUuRUI67UylOWIT-+VNQ6kr98XHuMfNMDKdBn1k9TgpQWtg+GklptQxy1kSqGp8o+JhjCA1RgaeE--qY6y4c4BADbBQU9excEDgz-"
"9e6yjH7Vm-KM0JBVozKKURUSh-wY8a8GoTw0eABf5XY2oZodVZiWFsACOCsghWucrFYhGqCByrpyzx8gAbWJAiFBHSigqzYwZT8yZUEBBo+FFxwz15BPrZEJzYIgHgxh4L-78l7pAUObVpMy0CjaHr"
"IX--36YypFSx1UeF-6U59GPTjV9GCIA1QtkysA+HNkDZ4hFASAc5Vi78w7UD0wRIBDnzDUKUVDjo8JgG5TMh1CAgDIwqAgGRahCLXCB4Anl-9OiEEU8vu15kEGEhY8+MMPSA3+1to6HDx7IwWDl3Bi"
"DB+TLBB88swhFCZrAQFkTHGDFr0oJtww90bfqsUnq1P--8AA9t0Eu7cMN-6L0cnaEHKMOErCM--BtzSg0EGenmUJeB---gAHW0ElFOFpuHw5mAbWBMMkBKKYNOA4+oYF8fNlDBZ4HBk7fw9FK71Plq"
"EvAak+Yopg+A76rh3swFRu6tbDRIcjssOjliORwFPshbbtk+1ITvHStf+jwMRaUt3iKb5IkEwFtuQPp8iBsQBbMA3aWre1AEs4H--+AAXnI8HNMEGSbxf-sKLVuAOXVgLrvvQmpsgvt4jo4H--dAYl"
"KWDA7kY3-j0G2zFofVww5iCCH6a0A3nCFjtLdgIgN+dAL+RmOq---bLd0llIaGcnMLhktxLQVuYv40RwVeMAWwULhCjRgDHk---8AA8NCk6VxMRBQCUtEWoZw8egNJrXAMI49kVI1QsD4MVN6EwVhr"
"5H8z9VOLbML5dKc4uMYBewjXnjPqQg0vz6AkK+REQgsJlEMpChLYTBA9M3AgIAISqH-YOyhYyGu5YNHHCPZ1xxyg-SaykoeCkrdgJZAICB+nO6dlo+opHg8DTHuOKzSSFzyq06AZGOx4oTQH8Mo6qO"
"AnBO43X3EDmYDxGBHDcUlQiXpA3M2KKEI-20HBGXBP--8AAxXJworPyDPawCFdJDXVQAAJ8qIQoL+cgXIu8bhoMEEDES5VCJSX4KNKtYh4YBV9ypT0uioYdCWA0JqTcrA---wADyTKeU49LJI+WBqR"
"MAedZPSgcqBXYe-ciJS2uLJjB2KjMbrJNTIAqWGZkddzElZPEES91aU6s9xGEftJj5HyRS5EDUvi88TxBZUfHJGyuJJBkzLvRh9prGeWtlkr2vv4AfSFaxPxdNX-BVoIX9sxLqRkCtiYY5-aNmRMBZ"
"MqHP-5UuCVrBzosVs9lDBETyq1SIp2FqFVyw8QzER7kz8OwKlKSPuO1EkrldRwieHigMeNjRJAoJDE--+rYHDprcf+Nmg2hcICooQiLOlqQ0cdjlRxZFTx9cMRIy3-+1xw6BKKmxA8Q-hAZYGFUZB6"
"MDpGTUeY-7F2mMPguiKsF545KPwwf--4WwdonRdPPwLQaJQYvwrxiCPBDpIpOQ7aIh4DOyH78OsCjI6ESF5FkXWeVErzyByBNQdtSMmwMQwF5GADsEIIY5T0gSOImGLgw1KEQgUKTZSSmdKGGx4G9l"
"QYukUHTUpGlLa0RvnE1Ozg5JCe2SOTDwk0WkTo02SHjCUImPrjQCzQgQiRQANMh+SoY1tpS84QEWC-GjE0ix2pwIrQsCSx6SZpTGPeWvjMN035HSziPOtLHrQGRbLEP---AAVN---wACiBzv3ZHGxa"
"NsM8svxjeVrha7x-UmPb9Z01ZeKndTwM1pL---AAKRhlPf-+CQFzsGxAlJJGKmUMVcezyVFJypZu0Uhql-+fN4Mxf9temDkvbO5n2QSY3UgDP955eRwztvDCJZG-Bs96YJQ6aVPg5EvuXYuCSFoJaG"
"gG6Zh48EvjMDo0LD2u4Hh7CylJqQkZ+WJkeglxok2NC0DkKAe78rULOtvkLViRstJYU7xG53-gDC0Y2n5NCxXrTkfCXRAxDsgKJFp9YwqgjSrKAjSYrPWaUNJGjaJnJh0AVOoCzgVegglI0YhcFl9Y"
"T6rDu8v-dLjXzos4AZAur--+1OqzE6NJhDOMBqlgmRVhlrCeIIhjlJ-5uLvVdGIOIEZ4ScTpQRtOgMagKfVFh7IuAPLQhAm1nCyJlh0xc4YbrUqoYfZjgZxwCJH0sCLCtQZFAnCmoFEU---IjIQYcB"
"BRaRkdOEw42uBQn+-IITx8XZBmAMmNhlyahQgyAMYOTDioykpyAlaUFFCJ1NLCxQ5OjSDCoJOjHuodKRAjx8EIqgxs4Qh3LZKLGkBsh4L53BPxhupEx0j-l48+3ggUO3LxCT+zMBy7QJkqUjiR8cdW"
"ricGVNBiz2RfBgv+4--wfVDOCR5yT-41sNgPJppTDmT5KCKx66AWDuvbi0MsWAnaFaKFGgYUCNGDyQf-r0bQlRgS-DGxYmEExxmrA35tnO3Z9sGBD9iHFGliQoFDv---24lSNdmUpUBJCRZsH-+fPr"
"P2pYihNm0H+fQh4JqVEZsWy5hJEUJAOAOf-ybAIWMAyaT--lQhtyrrAQ00qJs2JE0oJYkeGFMAQo6Epy0kV+lWD8OAFM7EA8BtScHGPXaMmXEOohAjQvIFxAEJgWgSFI1uNTEHKbg4wQFquKvTLALG"
"DCa5hTKDS024kgDIOlZsZjmZpZ889HGyoL-jV7tIEGEj7BaaHC-uav--Mz9VFwQclTGoCmAm1Q10QCmHQB1yYogER0Q4-RoD4AIjmVpo6geif+tWOiaQkuQnkwM2AuQ7MpiwccCMzA4NytszMgC2jY"
"M1XqUdsJaAjgouDPTCEAkCBUPkwA06jfnkTWCTMKgUGWp2H--7+KVFhYEEjnhNGWJjHzwogFAUoFbSLDC7-8aCso4CixcmQNlsqJbkYE0moog2rOCwJUWcPJShVzlVEUBCAxSg3BlgAYOMVQjxbgSy"
"CzSgHwwGQ4M0gN0wTHAgJbcCkxVCGTGn6Zg0kvCnlyBbuEP---gAG82nix282kFD--8HCHOlTqTKwwniTOZ--g+HjRE1Dj7SActLcqKNDYHJeUD1NDL0Do-TtBLQm7r5kGgyB8EWVEiclpCLgf--4A"
"COYog8pRT6sGZU08hQ47zz46UC8wa9-9rI---wAEQ400nMmGjC4Q5pDrRE+mwq6JS1EhYz3R-p0CiLkTeyHqZgtXCJPAIaHvOdKFFwRilo0D5CsrJ1P9uN6NVDkqysWfQhIYHe--5IiZAh5129QKQc"
"hzZU4ZcBbYLMipYGUHPlWozkSDey0LBhClvOYB6RX0QdDvQFgForUAXW3igFmuN4wyg5iP0OVOigFnjYAdsN-ctIwililTQW3TYjRCkl3-+PkaT5mhiIHBzA5CyXObPoEYsSUgURLpOIBUB2u6-EjS"
"NK9FCc-9R0qjpQyYnWIqWbyQ14SGgcx7FBBL--18qRUhhrPGqJzj4QwaI0h6AS7HoVjiAXIU1LUZciXLTqpYzEIe2wMBI9BCdQAxVk7x52kYt+4CXE9OK1JjGw2bHzwJFooclZsSDIpSo1FifEOQE7"
"4xQroKsUWhJ+StOGPeSb4MZQ5Bi2BQD6U49B6F5iERCWZC---wADOc+MKxyidDKPUOwVRQEoiwfwAlEk6HqDYWerAbaGrAHq7RExYEAZ4TiI0X5EiEp8OKcmwJKwiu8Cg1Okf--4ABmsJXIgMFpH6+"
"g9QUKbqtqsYFnyZBHtd6N4BUyiOZcoFCcIw1ZhqY85oChUI2DhYGl2d5AGkDtJOh8Uat74q8YLnNk9vM+cZMFyYJkT+0+l+fag5Y3ejbEym-Bia6Xj9QvKLlY1v14s61sXNumQzyGNZfGiHZHsTTrl"
"gGntYPJ-+cY-ArDczF383Fqi-kixGuJ7xwGx1JXHgaDQEdI-vB-9NI4zrIQMSzJgGYGqagXVp7pjBpUyTKDjLwJ+zYJjDkVqIZFxN8mdiIaqB2uPioaIl6YqQPCWhAaPNG0jrTujqVY0hlRp+ljIgK"
"S+Y1blsHPOTan-0MfGRE8MH4eYXQmGlSohkLnoW6Tv0vyI1EMMqwu3rhAOMIERk5gg8s6U10S+zMIcjnTiGROf-zoRSm8GH3J4VnXQiDYZASLUhKxui8sGpsK0NPQ8RDZAcRL088lSDALMEXklxXIw"
"Rw-hEky0HAyEMaMQGrPS0QPqFMt--9kadEbzzgI8oeATAWFfx58XYtxIGVy0w41JMGLLFkB58QJ4QDycRj1TAokcl5EIWhWkYaJkJXUimgdENLSDoaoH+tGmBSwfWwlqBfYpiGjjjw0L5RmM3Ss1Gm"
"lZsFMkERAn2iXKBjbR4moGEddvIQSR--4U6bSFkUWAVf+pPF0DsafiErhI2ycGVzQ5cTOi9tiVv0pwgZdtibA8YGDUq41BGGo2HOuwRxkwcoLZssHjiy8thR3RhRlUULTuAdIDQpS8Ey-3YrKPRtOi"
"sHRZhBAmqNQirDy4ujDVkcS0NW0loxM3ZBcuJikxR1hlVIQVQBGAfUdNP3PcGAI9AhNHL0vQI061AUDot4AWBeJikdWWUQ9YBK32zXARim2GqIZAZQHmjTnXgEfEHnLCgJ9MkeDWQG-Jmn4BdJxjpP"
"CIEqH--z54h-AsPIRPjI0RU5Q005kGJFKiXEpA1MCFMUgNW0OBRyw0KiqMsjBqE49b-59WZKLysNTPDQCoenCTAmQa+CMYEEBhFU2NUDjEkNo17AISeHQ5QspUwt0sQGab-3sASAHC8GXNGS2xGAA4"
"heUnU0MOvMmXNlUQLCR58wdKwCBJbFkfLLBKI0B92dKiTxrWomQ+mELkyg4M--Hjhw21DIjQdKLeRBVgHtBwoLEpQ6ymKy--+nKxweCNVyNKeJBcPWFyCM0nxgJBdLgoNuBYG-ysz-+DUFik3MhQoJ"
"4xQl1xYf--5aG4ohUdjiQFQdByF+3KBUFnwrk79pD-5C8w4mF5qjnpgIDXG1yDqUimsMicofD-zWILIg6NHCGB05P+yREi4UaxzOusbIFh6WOrdua3w1e9SmEFKNtNQzszApQ8RXYhkSV67nwYt6AX"
"AkxlA1c+8pKNxzXOeLA6ItD-1hdqeIuZQ0JUUxUqvA---wACn5ytmXgUoQdb7X--56sVqI18nBrWwoCY5QD2tFoR0nabzK8+snFYXy7cqSmga3S7eWu-lC5QdozoGSmR6yZhAWn0HlOdk-oj7RXhIt"
"bf--8IyAhtzw9ydAIJMXDHB73EBDWWMC--lpyTUh6a0FOZAU-BC---wADocqIuMAyWjcIlmt2rVgBj3ha0DlxVgOjEwZprkj0ZeADNDagC---4ABRbVSs1g5hGZQD-22bX-6PjpO8Q8Th6iDkrZAph"
"RDhc1IVj-ytrRChXEYYHOz2lyGFE6slMzyRLSJISXKSNoiWrlTKaXIUyvAcFjIiwO1OxIYsf3A-hUMyp-sukOLMe+StIUmDpNf-z3OI79qamBLOme--+7oAi4QXLhUALcZnfApqMI5HCXxBIMljQMX"
"WlEHqd2c5D7XG+U0V3hAJUf-w2nI1WdcqmGpEOtBx3-if-vboh6cuBUNGB-gY6ReIEjwq8IBTwDHdiChQI08UGknEOPAGIjFJETTNyCIe3QUJYQX8+yJ4RMjXD3AOYpyeHPDgxz-+fUsz7ptHgCS4E"
"mQxT4lJZowIMQJGRgEAA4RI8METHLAKBDHTw6iVrDr0UOLDipNHplkMgQni2riKYICVMC00tOmA7dwmixhBwbFy0cBGrwpyQcrtFEkf-7BQDMaVCGAoycbCoPWAmWULHiqI6ENAXT5DQDjF-UVhxao"
"EFSIkIUJSmdOvI5AHXIBhsYKBMRmPFIhOIqIEYHwHGCmCFkkTFrSkJI4BCFXBlo9wv1vrCHBu1FsAOzKf416k5FUJPJpKcR264kpDAUqC0SetkeQgXO5zBkXkBQFQosCAbkm1yQmGIkBLhgF0Mju1A"
"6oP-8AVOvjZ4qV5GZDnChMRBc84j3Bl1ud2DsrkgGMQTFaRM4cQtABqYaCDMjGEpF5jpO1UecNxAxUzFabDDQoWx7VrQhHU3j14a3ADhRoybn6sUKfvWMEfA46kqINDTCbcF2gcKlfMr-OSxG13hLk"
"2isiB1o24Y0n0lInoWYACjB2qzAR7WMWYttNGISQ1iH-23FniFO5jQmR1RjNuEIH+kabo-AInF9uDkJIRhZIQH6whrieQDuIAHgC4SHriRsFBRAIv8TA4kOqmpiCQVCUW9Uk-1Y8W4TINrPraP0CoC"
"0aeIzGFox4WzzLyeGLmm8xZFF7EsoZEpFQiRo76EGRAW8MGWVJE4AdPkeEvZAcnghkCgu2jRSjLA3-ihRjoXXOEThkVlQz7johta2SBCS3lFXxkSAl3wU343wVPLBqxsb0bOgWktZfvArRIfjAiZcY"
"vgaoRDJqoAY5OWgMWpQzSnHP8nEl18P-h42KyE9wYRJ2XkGgsM4FJiq4firD6VokbgCJYaKxawDIcmrKLbV+leMBhFcLBJXlVIf9rh0YWOp1tHxXi+2nDoq6u0klR9ZAN4+gj1APr7WYwpqgxzqS-T"
"klpeE4KAjH0QwL+WMCt9aiYhBCadQd6P7juKqQEiN7VYp31kng6i5E6YnuIH4DT97KGqBE9Qg6CMkLgl5Zrmv9+Kqoa7ygCe0WajEU9FPnFuKwhBN40b2IVL-jfFORca6kkl8ooI0x7hDMALgTK3sh"
"PYKKKFsQaqZZR4VCBM6YWtzfGJT98l4UayZneMOq810aI6MMYQrUXDG4-w4v0FFJpko-qm-mRaSMiVNWJ5rflTlT7HIRn86SPCZACknc9VexlOlFVgdJ4Vz3qxB4Xy3tsBIqSlkaZk6hBbQgR2T7bo"
"36fHK6R8YIfp6A8l-426ouOe4wGCziVU7I+Lp5Ls0hgqsEeDw09YkmQIyYmockgIFvvWsG9FApxGH-9n5oaQrCbbBI1i5dzOLnegs8Xmuqjf5f-FvToB8wli0QHwMJmBax9hOAGNQlnwhrJVmkLXRu"
"GAGIs5JNAEGA36FLzGSFr06BGo4pOHBoPiEeKOGhUogw0RuD0SGpIovCLoJrKBrw0d5WlvEUBI29UW3Y811ryOqiUlFco8hEVgMUfC2ElPEKFwGtMP6cPyZ3gosJBDLunPGgw+W-dQqxIzwSonVEOP"
"kLKLhQ2YOeM60WqPGuVkQmJVyKxszfDy9gcTWxuJDvK+CcHyrnfsOIGvQLWk7w9SJo+Bm8J4Qt0OfQQJ5tkamCosBGT+WoDMz1KA6UmIkffMVy6KhMIIncj8YFVXR9peqDYGmwc3xcau-6VBNCvcDB"
"X-mVUuDPsQlcDy5AmFd56tBwFXHjCeZjqYHLNDisQTNt6eNZKeDEX9ZEJ0nZO4YHaYUYrdZzu9g3gmQAK20mCIHxaLGe8fQVQeKpeYFjPG5hgq0E0dnoxYf-rTWMRERIMPOEgtxss-llsVvpKrOIhe"
"IWbvO6BjgD8YtJkcAsLca9qpE09SEcs+QTVHwxz7mG4gF+7yXWqy5xOf8PJCYofxRlon+NZCxi9oTLP5CMwIx4L1XwL5McFqR1pIfFI+ImRRYOUCE83uZROcYMnr1QGOvBtkqnMScfAiISCBlTE8OE"
"T1YPyNlmCk8hmCDEZIOpPm026MrchZcTq--rV2MT1ZcGZcceUrmRc0yaEAAQk3FKBL3CakSYEBhjlOOSwoYRfkHvByDAGxZJYTdYMQXhQlhLPxMywuS397RN78bfTXwkHmM7+LICYYoF7GtEYHUHBE"
"AoNBoYz-+TNMEUCyhuXEQkaRYLAdE8apVRkn6nhVQf-1O+PoHVSFOnQcC0GCQzAktlBqSA25UFbWTA-BUf6YCKBtw5HQo6YMHZtiYBz01Zjv7-TiKplv3tFMI5+miD8KkAkHkV3kBihoZcLJIiR3DF"
"EKCaQGCzHOEiWKRDpXw8txdJTiz4xmwjZR49mR3-mzw8YWU6Q+ISvz72gsE4Xwdk5iJ4PBLhgwnPJsFwwX8aayGTHWHt4dZRlSjPgA0cTgSJoSQVo0H-HklE9Xkj+o4Vxr5Y2Tg5wbHLXWWzhrhqSI"
"C4Oj20QIBmzsx7AVQayAkAE+DH8qXA8cCEVdkT6sPeAhZxW3jRhaFl45mbkBXw62kbFDRJFZZU3ih3gOe-g0sZLq0xPTjzx4MMJ8rMBxc9nPMqpe65Ii6gfOzDYmQ9MSgyxhihiWEOWf-idQdeEko1"
"vLR--8CsjDS3D3mFQFRqtrnPms3QUwKNFpRjiEE-X4ZxaLhPLZ9IbCouca-8aoI+dlHGYmg2IXpDig6a9veMixH18GnS7KLXxLfDVhUUitErOkExZKAGKFYL-+FHYRP-5uQTQ2ugMOwNrWkxJxm5hQ"
"pJEKh1KFgMslt6Mm+dMQC9PMgXtsZWOXmL0Rw1SEjWgAxWYIPRN8c3UdNYwvCRhUmG40WERLnkL1ZH9kLFZCAjQhNWCHGcRcIUEGU2OHXSKSiBmkdOkJxPpPx5sF3gSfLhs8LJIi60cYOiENdfUgxg"
"sSjo6RGBzyrLU6M+4K2-oBa6-0LXzvnP4fiieBL8yL-nNTS0qWTwbSsOJER7XGlGwb0pJErQRHgdT+M1VU-7GUJgwBqF3Yq8W6d88rx7EZiU1hhcMQ+g56GnQStf9zP5enL7L4vpZh8P-9lqkrGbLu"
"Ff6jRVrzsBKx--swcPLAK8fwM3Wi6qyxUjxUi80gswUbZ3msHodSlMzOlEyF6CGg9tcpKX6P1tTYNOut0-HTg+clWflppfzyJJG1yvR08HTUmVCkefWRzIleR0KEU6nlVUcMwQFmJrwp0T73oIOx8p"
"sPM0MFAwTdR4-noI+Jhbczpeh+tJtBRjpQn8fUgbUwLyKCT5fZFApO8P37oCviQGsF4DoU4AEIJPlYOH5tpxJhGskCePrCFZhELP6EKPp42CqHX5uIt7ANvFsqz6mGhVqDW+XkAvbIWlxmAk0R4TAy"
"weYoRuFBrYAf5mH99wQLlDZhVYj2Ys7OBrAvCzlz-DbzPrhTR0Mqz7f1KEFLot07Oqg+LEQSkRJ-WBe+j4c6p9QGi6sH5JG2aMEYoyEpANoxmVYTjtiTw6e1BYjKgWInJALV8P0scNRRlagKmy24u2"
"cjGZR+y-9ZPoGxZMLxlEDZLT0YCayQ4sEc9pi1EgCOhjDBlE1wPORMbz35GhmpK2P2N3vlmaCqeINwOPRFIMZU1aOiN5HRjkJF3T4mdLFU77KHQ0q56ukLhtAMd-AAn1q+JSAPRyD06On6ENdUuk9D"
"Vt23+dWbA8KOIebpFtGh3w8DcvZTFQsyEkY3ZlhLF6S9BodAwRL9aW4u1UO0S4NSO2mA9KeXul0KdLmSzWGDV2CeCKfETJZW+ZZqu6TgpoBn5F5VEz5vGDaml9HhsG5quFhc2zY3xrAKRHRh6ijMoH"
"oRF18LqpW8xWR6jozqp0ItrCJD0ivRllumRkJ5HgdzheNAimB4+5bcFJKrfsIelpBiSfR-MaYVSAODvIQNSTT-EiAfUm10sKBZqQKuzUHpXc7MkMOWyOomNm6qiGZCnKk0HxefKoaNJ-qU6jd-THNS"
"iDPOx2kO2HllvJh43NkFDnIGSeF6pnp4G0+gjwa6dk507sgtRZUWLaWePc4bR+q05HggQUF4laqFsWQoRenlWC7WQjsbVS7LWU4sCGQma8RSGtNz-SmRvUBqPCIX72akkijwAKEZhGfExMcghmYdtl"
"eMxxA4AngmLc5D6BOPWYAY1dkDUdEK1FRez9Dz46PEeGUUXBYc54osJT9bt9A2YbBhFJPQ1QJaW1dfmDnVsYCzktSEE+fj8+Ea92x9E5dBg28dv1BSOCxfgm0Bgp2c8ktFFZvZgVp8vhr9k8-G6Wao"
"4+DL0M6lA7sLxc2mxORry1kgr6ToARJIeaEwLTlXhapMakHRUkVSKJtLwdccMkpFQGE0cmFoKZBSP2EVcG0jH8eLFZ7gJY4TG6gx1OVp8THhvwYpVgCJpoEbxuVsuDnseeSrTXJIOoC6yHP8jfIA+L"
"UJHafBM6E-E5O+QUBRksDM2eTRxeX5VIuR+e2sUSK8Hy2fYm3CRtGL5SD+Fw9ucJ0zY84gLIehlRovquAriQTPmXzndOKnJS3A52ptTtFIvCDOiO71I3sHu1BVBDGSqIHcECycbAEU1p5RNwtHy8NI"
"8e2hrRcqXwYVmXxGBZHyKVD8qbU16AlRkzg5oj6sRmZSc2SM7qslCM0XT3XU5zjUOcCuUEpkOagzQQyEFeJidodwODBI7PDNNPGqCyMIG3b2207LvCxQJdOhFAi3SX8Xw0yt5WTCQVRsNWQqDAq8VY"
"dLEhNIKdssD2MeU+H+n4m45fgdjZmmfyJH+nwHt-HnCHA8xbXf8qJzOv7eYQC8ICiflDDn5fefi4lckMmQIzm7DBonHHjtCq8rNMlA-ge6-6XnO4pJ8lpv7vq9ckuDYz0RajM5orrsI1S7ffbI9pPi"
"claE3Fhjv8YZSuvjkv7MN2GOI8ij3n5T97wkqI79GKRz6NN7-P5T9KJlG64MrbRtXHv1Pn2tb4vVIAHNIbdXHR+od-X79wauoIPOfRyH9RganJzS2O+QZ1Ue3mMrmreV8Kjudv4PjkM8G7oj9TxWLf"
"e41TtUhZR+G38pIVf7Su6TBwRQNQ8utpsyoiPjYf4eLV2Hdsf4aGk1Y6ap-MjosTiiE6dxUFtHMdM-PaFVDgWu5+5NVY38vJsjHl-2FFirV6IWQ-isDhZybaXtDJ8wLSONtG-iFVgl7kyhEYpbi5PS"
"OMBgNQaRkN3zGMCEcf9D6mS+R-v5aJZdNqwQU2SuM4Hp8+IyeuZfNjtDxwnQ4qv6DkZuUyUH-D9TLz3Rd7-ARhzHM+4eZ5H999ysef-o7Mz15npiHgslfNIQTKlUn1MVQuFccpXTqPms+w0fJSf16Q"
"pAZSjW66q+ioo8DSvp3nsf60dUQZ5aEUUMgrCag9I9G+of84qQ2Px-gdfTHZ8Biv7MXcuTK0-tuns3iuTcJ46UM3r7V9GfxOA8t7xNK1cRmjM3w8CGcLsVS7HQ1qLFBmkJq43HA4Dy-yeQuYXPBt7o"
"zH53e-3MI47oY95bGveQFjRXz4fZB-clVmn8fMbUOB5fKyWQKW3UpOE2HCWsBD26-AWepjQqECfSuZGDAtVOlUzqqJGqTc42gegxVIMD4ahySTtKoAkEOyBrm8OzTqLXzaRG3bAAr2W8uCdHWDNRET"
"HnIVE-hqdjbt9vwwXZsEECkcHRqjKqJPOFvauZE4lc1+LmQ20OqHAzm3xp8qouzwkAbGy6K5wroxA3ISE9cPgJoBWOF164AoJoE8UFUUUZXhJHe0ANWhyPEVhVOgANLcGavPwrDw5I7yMRJaUViC+5"
"kkmNzVcHHlP3sdCzCZB2QieBl+1nMd9qBhUJIBMLDO7hJXAKomhoIiVwITNtDtNHhiSTAWhIkHYazQhxyknFYtmWsQAD2QjmUEkY0MVsLjKkPk6ukCAa+zBwwaGlq5kcUN9qZA8nZJVkBwax+-XIIJ"
"paMJe-ozrA5GY9bulNJlBKGA5Xl0xbwYxWqAeWG7YNrWEittu2y8FbKxWKCGS8kHCVUgNqRC7HGuj08kyBzROJiKZexfamowj79eTYEKilKZSl9fyQ5AywbH7Zb+nw56ATrJGLzOkNo0mHkiniwglt"
"6mWOKBMGxCQIoql1bhoiPgVHDSe84SJc8jnLxDyX+cjhkswSHZ2vkZ+oEIywQZtDYwG+TEkeYDsDDIiEVsPFJIz5MHxdtJeU7uBeJirDgINUyKUrqEgx4c202GIa9DEEzFECQksheZ+Mx5qAn4gRDu"
"WeG-KXJbUGNr0nSfDrPBeXKYV6acanhnhtKlL875pXpRtwy7NNKT4569pKCdqTbIkLnvLjl24WLLTAlTmnHCwddJzS2HMuT36U4wLgArHDNms8Dj23Atl7Rz6Y9R1rrw4duIcr9ucZkkr9mvLnLnjZ"
"emTNih5X6Ml9uNsAUuddsTrmZ48uTcdactOJwXhpXpDpfqlAvLiIcHsm2EY8+PXdt3HrlWpdrRcul8dD0vGsdh5bcOio-LhlkSrzAK4t12v2g3HhneXHnwLfh055yCmmObNSqS5bhCK4Wg2OJaa0FF"
"5codMYaZXyl2WgctMuzo6y6SZ2z53lmupwWWvPPIZ8ueltufUwybF+159nlYo1lpKnWr9OWb53zwNetuuMe0wPLOl9K5N051tDavbpTthlyzg3PrGmMaSqlOGWbBtYTjhhzVumWPUsEPOxaUFOMZ9A"
"yvaMW6JCluR6X2OmivfTHfHPbJDqfHLpHs3Xp20lJY88c7dc3y66R0yvWmTYjlJExXKJLTDlEeIG3MFG3ONjxlprSPXRuw0k9U4hfDLham2L8M6LhLi3E+pbzvtzrHZpLFMU1jVtLa9I6lUZcpcOSx"
"z5plzlhbpveoHvvDWWPDBcuALK+aZdL8ylhDoGvXZuABenN6aabcclJxjtm+4RZ+HNJ8926dpZUPp1g1d7n11Ppt1mB5xIs35w5Lvk3HjLgPDo67DuGsR4vLCT7znCZce29umhwOGHHTOo12tx6a4O"
"3VN8hW6rljq15QDbtblvzbtwS3S94WqWW8OYjfpF84bpwKKJv1vWD43lbDDIMenRO2mm2PaUeGvOO8sTwJpdb8edhLCOWQdKAfDht0JI8bdey8X6ntp0wZ5daL2MsKmzDrjRniUcsY782Pjbc220bS"
"UNE54QDtMtM+mnaA5DjLE472qrYyx0Dflvhwxpu0p8qcd8YBv1152bWXCW1X23kyaR7X3w59JFfq+NIy27VLhrpPprW0IVThprTlnt037YKmu-Xgu-GqcOXQ+HaUWC5nfpUT7arWMb7dcdo7tvHLTr"
"rW3ad79HmlcOR8MWHK+IWbfLhW+-C+Mua8mtwYr6du0erVRRz3uT12w4wrvpsvGWmHLhHmuQ8OvKmwYy5Eav2omAczy68qLKolXrfbWW0je-S3HVsU7Lljzy2q3Dnl2fCdocdbJeTtKBcmyFO1qrrK"
"XMjgx9XzwzwPpxmXWcsBfDhw0wvwc982xynVOm22fIoF16AfSHXC1MOb8uZ8EvPRDGu3TZTXlw0MMW05cIBiGo9KVntqteU+EIzsOeMWhv1zivRNZaZdaZ4j25896ZE2HSoYzkz8W0qyZ9Ms8ORb8G"
"6y4Jprthhhui9sN9uq7SDl04atSPXPnZI6z4MLHXLWkAq-XouSs20J0njhyK-Ho+OY2nybJeGnPjwHoaSHPPjj1QGtIds12sMceU7T6ceduj9YBDI9E0bCVp4abLnAY4Dvvxwz2oczXfTplCcY0Thg"
"3NsQgj7F0XVo248eQ9XLTF55ZXng3XWo64cek8se3EOHbZuWoYU4sUbaFz44bdec+3bo-Gp8K9dLJ0wzkOnPnW49ojTZtso6vRJVy7S35bUJsufJrcs+tnYH2PQi48711jv245cuvCEpy4LzFmffW2"
"V9Vfr0640yC+mUU31Tn2plyhhfivJLV5ce2PNJ49rKceHGEMVtSeE+N5xcemjX5z54cxhTfYunNO2R6o+WCcp1rILnytje9XrgPSd97aZwzvivEYoO3XpFcw46z42lo+eFaRrrsI345ujdNSnzngGE"
"5NPfHTRhXrw4hSvTmescc5cF7c+um90jvwhnjzxvHFmVefHDiOlpb74NarzOYFaLI2bfZSjI4y9bzekUJ8nlP-D1l18flIRyMZpCVLjBFJBdIn6ULmMEEOcj8jGZ72469x-IH-G8rSUsHpciRRGsFc"
"4n7WI8f6pIu0MPLk6CkmcLwazKcLR2Ne-538HVCpD3eRpnkdNf4O1zVhg04-CmsHh+Vq1wvG9I435OUzjB3awSDi1lIFXjsf-cQN3q9dwmUkvc7fh3RWq9-8Nwzfa9bVJss-d6XaxGSsAmBslTM3Lf"
"+jxf1oEwUoYTRVBa+9qXyzuMgK-B43ZblOwLxWu7W+itvGfoQ-6PCCuLfWevC2woU7-e2kJuONQAHFfnqiGcAZ8OKnjYTiLLLcZ2KQ6n1+4VTvdysV6n27XSVm0Ump8WGijwQYmp4xge9QJAPAQqXS"
"PY-PGV7tjeWtkbkmr03ggqoA007sTDFgWJfACiBiEsCgMEZWU1CbOuAcQ+SsUqsGdSOMBDmZQWJKcK8ZqVxJaRDqlp48sJMyzFAMnyo97Z0M0Hu7l8Fb-wssiwY5gp-qUQw563FL2JXXoaoNvpWXHW"
"P--kR7Bke3dXKEmCMRYSuruBErUM1JD8Mzk8dpatLNyVcKmF0sOuD7Q4Wg2n-pToV8x7uCTQBYTlaz14ngArkTgB4SZQDRZhmDeoXwbKsjzUs+2JSSf5FYRUvE--9vZAsDH1L4rWiFjgfBvLSHbaVB"
"MMoNSbGtDjxgwZmYp0ZABeGtJYcPTEgyhyDwsuMZzSFYVycNZJHyGuaiVFpAlWtYxHJkBqEgW44DMYBm-iJwHRLAcSTSIYt9AMwKCihol67iHIsurUSE6ooW0R3tKodOWWG5kVIGc6euHj3+fwHAry"
"8C4NQ6zF+TAmop7KPxEPNQDINdJJcUtd7SJ3JdDDkU6OBrkD+Rs78OXkQVRdSalF+J05Wz1ZTuKgiJyOKj8MAnoA4Ba0LSB8qwkLs6PxUhNMJJJqaQorG5G0QMB07Mvy0xceHFkgxYixlAq7o5KRK5"
"8Jzf8KvQB8gbNI5MfCMb2Bh9I0FDSohOug0JzGcY3NK08AGyARudORQ5yEFv81HPQ5mgvXh1QzajNFMzgAbxrCtLa2rqbBGbkgya6ImcAQnpWdlTE5N-FrJZqqkUBiGYt86tBv40rkcdKytYg--Vgx"
"a4UKxOUlUrAWZNpUplLkWqNWoiQw1-8L+Plgb1sn6kCcCfwcgtEpXi6uXB9F0ZKZhzJMsO-u5EGxKqzu6R4OSWvysZCGhE2fgLfN4dEb1RZ8jMOAqCaS4gB6nk4-re5V9G9C1xGZl6xiimGhZtXOSL"
"f4EyIfHV6YIah58vTF2KJQDBLfLyigKxG8Wi2oEbl7k5FybgS2Rtrs02GULRcUNnWMaaJCCjb40pcWxMHkHBAHNxRrbpD1JatYGVqAzATEn85uURjrKp5FQWCrx90eBL2TrCycabmJh6IkxEoDDQT0"
"BAfHjWjZsgyp9Ge1cLb6KNIUCKDmGOCAqpiMV9M3PEMlqQ-Cw9v-9rFYQF-29Y3V43-rW0OnKO-qQQ9sunMOuEG7VwIimkzNj0hc3jXcrJwQRV9fVDTk3Cr7DjFx44NE-X-zbPOgAcRs2zLPLgrbm4"
"4MWWnpAjhUmjj0E8kH2GExiahLBNHCMGMTO5hj1skgNhUENEWLL4chJrb0mYeQ4CODBE-53chw8KrxtEStxJOZyqaYzDYkOTj5EpSl1YjaGGA6QioLHPPMoZB00lejke3mGxMLG5yVo3H1akaW1iym"
"D-7cminyWIb8bRK5gDoXlUQlyqS8U7G1QwhP28NjIE1XnjIPKQEZ-5XOhUgm3rKHq5ZV--TmyXqUfDQs8IwzSTXCgMJFVNvvVjhtwmSnnpcjaWdnTDfCpFRk5IC2JUsvtEnoVkOYZx0JS40KfiQczQ"
"RiiKpcPQ6OYVoIzRuhrvhQ+-TzGBppuomf--sYcwr7o6sN-QtAAPEvHwDWnif3MjIkOVgmh4NEED7U3M8eAy1OkaU2Ivxgsv-7mYvUUk91-ICpa5K8DKQuWN3NKci-JiVh5vjdoob-86kMheGDx8aA"
"gj68EAPQzSWkVaiYdSGReS6MgZARacLP04+6g59bxT6EFWzlkvmgBRXMBiIE+OUPyo0hNIM+7Gh6mKdC0h5aItySMp6f-+RPhP70hh3j83GGMy+cnkUJ1U9ZjFYM5MRJbr7OHxYiDhf--S4ANEmuVh"
"hsGEgf4UYjjkmg0ICTxbVUv1rztj4IZ-8DdHpudsQCKulQiqh4kjDC719u4gGA-t-8vLZV3BLk98sQNLBU-nDi8vLHVYSWhIIy2aX54oaTUpwZ-+GRIgR2PLIX4463ew01hMWwIC6GUhlj0-nXmxWH"
"A-+JpJElRwBc8nbxBwjhWWkbPGxi8kPPQaO1cmqKeeAYSvW58sluMQFESrAKDxjjYALMSCFMGW5GVC9RzGmyQ6hiRgVGKzySqBNj+ULCIumRcxMj7oOXrQDPwTVxQDwsufGvxxeZniIAMMKyx5iDTH"
"JsRRmljEA8fPWcBF1x2gLRFrNHEqNCxDJH06kjnNSJKIRSOyDaTuagppmaqtiC8o0wNagln02kHjbLtLIltReCfNXIhg9aNZQTy5SmcjtzQeFMULC8ZCjGIi2YzuA2WUeTw7GeeV0XyOnCQKrRAnkY"
"On8fyxWl8xD7i6bC1cdhkQYofRho0Vych+FkN+iMsCXK4XMbDwjprkStVkRdzU8yNngz85aAYuQX3BZ4bQq+C8PTKVwRQbEDxslPCDdjRfhxooiYFsoc60EqYYsmQI4NtjhxNmZisXURlZK2qnALIp"
"rXBVFIs7kPi65WTUF3ddThMeFir4evbzwuKJ0TGAOmgQK07ctfmA+lE-AoIs1LCI4OftkZpGYBFSteyacuegAeFhmzTg2h7jU4bENC4CCF8WxMCP9GuPiBdkXhBG6KHAEfO6Ex-v8HaXNLiUgFhORe"
"DIBi04aJClD2qwn-zdC1iU3KIoZrDUUxRuWlZXrMiIRNlt6a1UGylevzLpsmgNOAgJMjbrWGWA3peblhwDyMpTA6Jg8UjE+ZHDXBl53r2d4Eq0rBVOxMoSc2gsKZqY0BXx7ixChZUoMHJ3Y2gCYiDB"
"GYpVP9c2mVCYbPUP4t7MRX4XC3Y+OzeqGysWQgEyJvP5hGQ2Ekm1gVr-gwi3WPy--S1kCPHMyHFxrSJTp178dFgptyBJjAFIEI0gA29mwcIDfIenZUDr-MEBuleYBJa4PZw6lxGxAVC8K-oYYG4SJC"
"XDpeOpYoNknjg1Gn1RTjA0-kTrRUU7CqIyI0Mb44vsQeWn67HZ3ArWMpccy8fWE6y4sPCOhihRDjHcL9Dy90rKLcBbc-cYJYHfCosLe5pcIH2kKO-r0SiDaCChkydoppLRlNLUWMd2P5HEx8ThYZmv"
"t8c9JKQwPmmmhyGmTAIl7J11oKLG4E9cGFA+g8g4CQuVFFwiYexf8IZjHUZG3ZyYGOALKfn0qII9J30CDG--ybWaUxOAhn1dFrUE0lhUhRiuFGVCoo11MsOj179XiV8moCjoAnLApgVEF7hJTn8Xkw"
"45FmQNhIDehNfasygbn3ZuOC-sxgwfhqK5Mr1B+mH5gHlkUv-kTzT-Jx51Kibh0kYxU0Lg+MSVMkmQIbxB7vFkY0WgANhZw3EQ6ENYIPBjw9GoL-wZ3AUQHL4lQfBWkJNyDpGNenAFlFDIO1NNKzDi"
"Ozs1EIEBf9rFTcF0h54q8i8gfSsZQogoWbeBFzIGbgmqg48qThLUKnghBIUMbsnzKPXhpLHpVLwxMqC0Cgl807aGMVDgy+UU5dGeNkiFhHG8nVAzgwhCFCT9EUeDjp4VUTJJE6Ekn51EYEQiU8aXvy"
"NOMiS5ZB-7kZYGk6Y9wouDBx4FDkkU2Hwv5+KpbXfuDauoMsjKdcn-UjaZoiioNGptonLCWHjO-MNSXIzbcNradASRDQp4bXhcOCMBAJBc1pg1bqSqo-6aERAFAtRI45QoVuGa0mWy7EHQ-qyJVMDq"
"kBkMoExBQnJ5KNQSiE6I+pqKDfqk4n-x8ZkWjhHHpgihmI-+BjuvrDZ8CQpQg0qDyopgeaYZIUUF--CxLlM2FCEBBTCInhuOLUTxoDUS8aO3596R7o-BIGE-HyGmSNhdtNsA0I2PN6ICFeszdYfARU"
"NGAC8KDlCogYZShHcriRL2alYjCosar1oJClfEIARBniUFYMOxCAhxpLHhp61obVJFYn--r1wFHPerkJODCL-9aJGDPb0Ssm1mJuSZzSLFJypNg81IvPx5Aya-70yqwNHJuVFwworQElOf-zr3dvUQ"
"dImXGfHtk0vOBh5uWDFxB0QOFqi+rJW0WEI0BgHRNDq+HjCJ0wqBRcw0gOVUXAvLSVyy--DzErHECyYbjYYmBtZ5ecUtlEkpqVvDGmSQg1ofOXMadfCP2rCboqhhXFmaJBhxZyigHrqUIOX8XRzMxP"
"QbcdwEO2g3gsO8pJAVVzAQ1tViiKKh4caWQd-Rho5boHVK0lM2FPH4Guf-SjQQlDwZxhAUgH--idxVagqUppoHCFKtimRCkwOLwJcExqlgOBov+dMkaMid+pdUUUItih17BY9oiBzkSHeqVXs6z832"
"daNWChc0uX2LsZBShC0Yjm8RYiN+vIm90PXtccKeKZIEYHGm7MLA+vHCz-x8Kr4HLR0bLEkImUFkzspwoOMWWZls0MZscjA+bnWpKQZ4dcmLcLC-mfeiZpaSgj0LcEFiRWkISjB01e-A--8D8GZi2-"
"cDT2H+dPUW0owbsJwm2HhyoD9iVItDMdGtjTCdZ5-mMsocZozgFQGHVIaADAxkIAnqWPkESLDey2dW28uOLSgFkDipcefZwq4Oj-hwv4l1Q5XDID65EGWlAkRP+Qjo6u6b-x4vZLYe3FgAHzLKD-lR"
"n-PzErkyUH-+RVFw05eZPt0U9q7gsdnCwgPTUmwqAlJY0S5kV6h5Y1cw6McRKcspIPcr-yJLU69x0H04uQdOpx8LCvEdP-di4VB8XfcwenJGxlMVgRf-pcQ6-bzERHlIfZVmOlo4dzoYngMClhh9pO"
"V89ZSrvfXAz4UF-tT3h8Sd0esgpf-J5unbxrZMQb+PSOXJRIvXw5QAqF0ELNWGUf8P1c8+DkzxmrOPzyYVxjfkymur+Druc1UUXgKcSDjaLwPC0zQXq2wUTi2ahvRLPpcCkAZtky+TMCMnaKijSw-E"
"4FiKM-qcWiKlIpd-4+oWoIOO+qzyDGN3h3imA9G6h+HpobH9wUVNcN9ngDoJ1f1IYVhFFta7vFx7cye2dBKPxJjuObA53j8nbQg4GnLrZPcUQlmaysyQGZ3VlszoW7LiI+DjcQEpHO0KvhLeheosAF"
"SuLB3ChKKOSf9-NBohoBDH34VLUAjTfl4Rh3GjUEFXd1j4a2wsDFOgVZI8bTIml3XT3F3O7Nf6O2w+iqFDY4CLfRLy1YS-8eINj00DiJJJEO0PnWiRiTCCxIGTmAejS2wq0T5sG4DPh0h0aspMGiSW"
"ElgJaXgLZG9JAlUoOBHJBrORR4-QwJYAkUKNygUMpoHDpJ8S8prZNGwyJwdsEok1IhmBYGBP59fBa9zC0jYzTVSJbsrSDsxA0EOmJs7R4SNpAO0PcKinec7ec92g0UnEpzRtQUscLHGw0AKAnmi+2b"
"f+Xv2c3PSRWCDyzooT9CcnosaRACHCzmPLXDOAA6FNx4pYiTmmSNNVhwe8KQwBjrXFBY0FiUCuqcOsC8i4LMrIV6mmF8HL5kYYnRSAQAsQqS-a4HFyFCwoUghpNEgUL4u-0SXAaGoVMhwli2d2wAgF"
"wKwJNA75eYSooMN--7eFBZUxombAG8MmwckZjhlaQER1NTl+UkMLRpg4t4TF1iA-clAUxUozqOHrQ3GBhqAXLenoYnzjcKfUg0C4UMPY2nxR1nRuqcHWSDgGLEteTPAS6GeUiR0gM7QTmjNpDyoNQ1"
"SuREiEPpAsUvI26sFZ10rRRSp3DXXxOzUimNwecGYIUq6UyUz0AQExqdMWqgZn1JwfngxdlNEROKONT9LAF4YsrX2pRlVZ8AgLJlR8F-+xrkYOCQYMH50sppkekfC0YoUPIx5mWPKxkVYU4fDK+1RQ"
"HYP7-AtVEOJg6HghidIbq9JX0-Rwvc4OAK-Z02qR8JHI9MebuPq+y4iVYAF3C8y8BUyIMtHcmzJFJ-gqnQ0lNFhis4ml-NhRId6AunpCHWAMLVMNtjc3yxLuv4+Gwvr--x4AM3xl3snKaf-jp61v-8"
"LIGm0eUF5QPWws+N-gix8WlVD2WzTYI3S7+-1oool+fhSmfAqf9f5M8jS0AIzIyEjnxgo10MVl9X4OZ+NjTVw+yIbWQ-4gDGJPez9TB61acuRKsWuXEya-AoeHAE4uLL7yGBT-LvK3Y-LVEyc24QnA"
"e3zWsjhKAFcm7JCW7YWBbyS1KkvRuKBBDi+OiWrIQso52Lt4ACDTqxmIn2P--Ju49EgEycSGdIyJKDGMk7W4lpo8gTmKSd8ONlQAECJJpUAGFFwY1yJoYxa8ki-g4KjjlbxceE4weKMXcMGjDtPB3U"
"5D-9GF24SIOhJGRMG9SMPkW0gzCp6CXWV7aGClWJWmaw78-SjC0mWtmROHGh+xviEEyEsdgYn9vTgIS0DPgqIQuBHXBhosPhZ9IVMNZ7bq3B+IIR1YDzZOHkUMzFQscMCvxbaOjq1cAVQ-+YVmJidk"
"Ys4RqyP3P+szZ0nWa1Q-ClVhvBrdNXNfXC+kmC+fAmU+iVDFhR1LTRS7YGqAcpnIGNuG8KQJ6axUHopjKrKwagEJoFf0PJNzrOUEEnV+SxxAbCSUk9lenJUAOLdNIUXfjL4ExhjdQhBCIyHVNjrB13"
"aKjmFKSQfJIMDR--5dZjzhqNq+PTI0Ks4UNlqk9xcG2I+PFgyJGyWo6Gal6CSwWkLFFYM49UxB2Jbwgv42QkJupmheIAGsYgjLPSalvp2qSBqp5ZEjgByfz1yGd-xyk27-uYZ1DkLediYkyEIzTKTG"
"KG4aLonEkPLJ3GJik1uml01G8bgy0LK8lkmgw1fululXjyjiL-xbhwHLDSAZqZiEZwkUzGjRqipDHwh6GpACds2KGGbw0PDvkw1fPIZ9mYPw63YNhQNVeopAsPWAooIDYGC7ObpVwmIE2cuPmL2OIA"
"91AL3FOiPOulMS4vjcZWx0qOVHvZvJV0KccGoZlgkScB4Ad4MnX37bgIeOoFOhC--Bvt6fMwPzIoBNKoj3Jl+6o4K3ilW2HqywJcNXxFyYfKlKyJM2IVqQiGHLgn0ZmPcndbZQ0xPGhQZNVJpWAIKR"
"w4e3J5YnIEDAuFkXAEgHggA6Wekh8jcI9A2mDRkPaYDKnlooNBTa7wMtFzUqKEkP4U83fEUxdpDtWTA9Xip5IwMHDhaQvGvwkO6NC0Zp8TtBGzhHWFCERUTg+NRNU7NSbJlKKZetOEQKiEoeOJZwM4"
"52cFIjSsNPKT9c1oHWGx4yOn5Y4Jg6yaZAv-6uNUQHAelXKQuBfiG7459rL1WPPVS2uKqph3--3s8ODUkfH78BAg6CCTr5j-mVa+RkHPUnn1cIpoYMbKC45tVWxF0rHaOZuEJGHOTosBLEofE3Q-iD"
"7rBInima-2YDi37yVeAjSnzy0QO2TG4CFCEeI-tc3SHYixwY86HMcvDIJITXGQh1Ij-sWwMf4t0ousa8gQLZsbWLAS0ZLCBxD-j0g96xulCRqqcA9Wrj5gKw6OEWLr+TPzaM0SLnKUa4grxoSfDD0M"
"McRcduVAePbx0f-WhWDmLEcYaQB7JQcTTvUplbAadSETUIvQphiQSAdhnUL69oE8g6LhoOIwB6RhWZLQuMa0jyUgW-TpwNoFdTk9PmAidUQIHoE2xHwT2F2BoA7rv-iUFS7dpy54ZHTlBNhoUSzUN4"
"GkeLQZCKATGXDYE9LdObeSy-Fn4rag2UHhjlkg-ahsvEwkkGZOlkdvHDiuqA4l4Au1RM5REiY1yci4sNzMYLVDExNe9vlsO6jj4VtDLc2wKB1ZyViFUXLm8WcDHdCaUw1jJNWMGCTEohPWZ4o1YaSw"
"BBxD0WKbpAI9W8zBNLGSeELgQw3bH1NQHoyFnrse4USRcMMyULYf-97AOsq6JQcjp4wYVMkBeSUi1RJBRQY8hMXpQG+L-+dCpQqp-xKMxS6QCr8rNIQ8EwkCyU6gMBH0lGQh9lERBhkl084GLUBXEG"
"QsFFVk8Zy0ibsXNn9bWD1oKuM7ZhzDLgE1OJwUnAhSz2DpDQ+UwSPCh2AeYKQBGMWy1xweFZxuM0kYW16ZUgicyKtIhkzUkyjDaYi5SJG-tFSlYBXUtEF04KhQG8VSPjV00ioq5VPEQ4sBbHo+3D3S"
"6HASakQAD4e2DXot+gCAZz4BGx6NbwyJJsSQfADzQnLmGh4QPRIgpQ+lYQKmaTUtLLrJGUTAoPNtlUosK5Y1oUbo6jHJv--hqoEDIc1tQac1dQBRCUgM-nhJBPqCZ-cI5LQ1M7IG8BlYfTXVUBwA5C"
"RhqBYBTSYUDNjoAKEIhMe4fUH-Ql4gsYqoyKMyM8MwqO7xJR9vYOlxWFbpthVLhA25ghIaVzk6zOw8NZVD2RQgZsfNuizBr30l8PmdnUbJlFDo91GDuV9ynHjjzIm5DtLplaZ9NfzDKPESxzfvDicN"
"hTzGKslzN0mEvO7I+BcBV8ORAqZ+16Qg2O-A4tBatmh8jE3b1gHNoOQrGrpJCUijDuoAnagcVFHZrCCoXoYR+UAA4hNU6Q2x-KUYmThBGMVxKKuUoBy0WgQ4oShkVQ4NRJSmuZLRp5VJTZ8NRIiwE4"
"d--x82feJHN2Pw3FlU1OsgrkdJLC6YyEQFjZFFr0CcxJ4oEagbMWpjlCJVHiMEEgId6sX04k0eTWFCKi20Xii+wkotRQ8qSj2z8hQwd8WHYS4Q0K4o9xAmDQknt1GY-Yy4mGwgYEfNQLpe5GbiEwIw"
"+NWmJB85DhwthSUMJbAlrJGjFzdZLXy6UGOu4LPsCBMCT8IPFmouhTTyrAEOJQGiZafOiqWvOyBYyfyABlCA3isYOdlkJMYgS1GfPRj5wQAiUyqrmA4fgFccBU8Zu5YgTAUZmsIqF6O7ChUig8TdEI"
"IKVVyS8qcaNoQ4hdTjWOMHB7oIVzQsIRE4oEKs1BmA4wWHMQr1amboBkbx6gZH--9WUYgU0nbzNFFaViQEC4IyNKtJZ714wzEkpLCqWdkrUFaq6TQyoJMwAHAg78o5imQ3-h8rQ4gIfhDPSFER-lES"
"HboW0QYiFD1EeRdRya9VNKg5WnPjKLkLi6G1rCqHDoBCNrik1Cv74laOoI9BpC0xj1mpRRTZqG6D--tDqWeRLkexWZu5qeNPmk91AC5ObeZJUzyYWi6hEBMF1aIwVDkYA8nXsFBj-klKVhab-uFsLF"
"xsY-YDBSXJnOQi1n-9jZRbpiH4MdnQw0iJVvMwLgxYCKLTo0PQFRwkNWNmQvPwCdYJhlLCJRZcDswb4F4c-o5crEQsYYgQMadp75dIN6mJdHoMYIG4+Yfl4Ne+osfGdAAwM4MHm3SVZJU1ldl68thv"
"+5TAoitDZgTr1DR-RwxRthHSVyChtsZH68mc5bkAaoNduxQs+chBKYGZYKrScOKQk27rRoEXZC3tAiNgRXQRa5oomTRpO8wbIMSGRU28ZQtLOQKw6nv4I9F5GaBpldk4wR1yVQM2UQymjlPRLxhIZJ"
"U5upRPICcauDTIsIcxX-ToJZEnp3NpOk1QhKbXcJDMDLKQdFLdQNAyA9kLRhmwZHSExAjDRIuWakkROCQM3YD--CjIxZlpkRv2UCkfEY50jAqUDN5GuPd2l1jWkwAAPMbQoW1lHyjx2CwH-w7jUxZx"
"38qxMzRa8kAEbHY9sLeThZsbObSGBRJidLBlCDGI5OpyQrPQybvIYGxw3Fgt-WqAIeEMKEHQKsi0UBEKI21Qjw+AD1Qy7VvsqUCvghGAHHxQVLDLH2ik1y7CWVmOZFDQfkTbpXAhkBpms3OFIMsjmr"
"GU08FNB2KFdLPmGSDrEcUBb86lMTlIK1c1TACGPzd5AFEjY1SdKRMBJuDouRo5SGXgHnAA2R8bOpGVtmIj3swEj2LEFpCzvUjZ4RyPMsIS7RBHBp9s01RidEexMJcvICeibiA8s4V+1OwYsomQxFda"
"C55+SPRVUhlxdfrIPaK8MCs--w6DSpwWaSqw78xkvr--2+bQZVFpcMeIl422bu84i3Fmc5JRBTyJ3OvxUowyBvsXzHFWqjZoAZ-mEo5ZZS5Zz0U0oMYeFg3fl22GecXIJwfY6hZy+UYq0Ck7ED-KD4"
"4JgH9oJhc5SpBybCviBUXF5XQfEwSCqowxhcmwxye1dePGkV4HKTjHgpGL2ARKHbuXwgrhUwkJvD9GbeEgvC4D-5NAz0pAmDFT8ik4gitEc9fNBOYdTzrIYgMgaCIB6LKmJtWIASUR-5yXHtIoFIUS"
"6Aj0EhZUUYL8sBc70o7tKCZbIlotu-C0FHVIYLLDv-9DpLcVg3KtrAjqHlJx4noP5NTh1qGZSkBcRDZwcyKyGZpCU-CYwAPhiI+ej1MaqZ0yOwEyOHWDEBGawREwRr-+pPac3DTV+ICCX2wRB7Q-Wk"
"iIUqjIo+YI2jovn4yqOa+CDsJYoHbx84LiVjQRwMdlMp1payAHID0MSQQ2o3HMAoi-nlrhe6NB8WbeJy8qUyAlgoMInIRy0vGgwJWHpcrIO1Vh8fINhkOqWTYDbCgtRe0w+OK2SUnB20ZbE7NpgWN0"
"YkpcfKQ7rFtMB6ef-jXa668FDvIqedjpzRxvNz+OA1vnUcwfPQ1tbVdQmkr6YkluvANlOFBXF1mycxgzdCXyqCWqpZ8wFW1NMKDqCGj19mVlI7PZEgAQEyieokJtMzL6yHOpUmTgClnGL3FvjUzKp4"
"xQeITAyqpp-JkcUdggrwme40RjxEVmjiIYZt+MedINzbVJm0Qg7IXAPRMMas1On6yAhMQ6JQP-8ubtMmHlG0cYwpw4Hk3XTPPWmeTkhUm3XEBsif+3LQoAzeJ2SVBmywgdriFB1dED2l-wkoGdLhKg"
"YOMNLCJ7hWfTjUwuEkmQm1MXCCADBcePIaRsSaqw8IuooeKNzrplEWUOfN0A2kNiIFmZXzTAdGiopO+xCEA6oTck6FKx8MVMKk0ijMWJxcJCOr+vnmUMKpMswQxkgoE--wUAVER55ftYZC-l8QBsBu"
"KSNqyP-gZ7hUjs1oxk4SZIFV3a5KEl0Uu0gBErvK6h2IAVhDDYMRZHCUOcETQAIGKtnkFlvETEAqC9OCENAQaFrgY2jsdY0wREeMpEDS0uxlS0hpIg2--5uqauOwirwgHeRxBjzcAOo4qfiJGJdCCr"
"RmKOoKY5MqGpQ5IKz-KtsIxvKqaPaufWY5vW5YWBF58pdxRdolSH3z8oE+5FDRaVACDliolvWQ26X0dMKLSULIz00y4otHBr3jCjOEJa0Ub2GMfpamI4d4FyC8pUIy6aDm11I6+dAsEoMuvsygbGJL"
"YQGJYRQYLxc1JvYEYtX2g0cTmNiOWZ66TqKWtxiMY8oqETVUdFMIqmX+lNJLZJuAZiPxEIt2pMnrtkDYFHAIqUghOqxiYEld-ncPyy-UgRJrIWEC8qh0agTEytDVS-CTzO5bQjCyw9EqTEw5U8CkYP"
"8OWLXMH6fF2zCD5hImBGLkIB6lxQKmhr4IuznCmFwYqaYGRi+obUUCsjHiWBhXGLY6a366xqWWZeRyMTDjsAfiAjKnBBIQMI5NKxcL2ZTPSz8kQcOgEiTmIZOAjCZaHW0b8hXlB3jVI2lIV1AoNMAY"
"sfJAFB91XjQhQ4BuRxTP3eCMBhtgIrWtkbiL2FkpKZk0d3V4IaGv6LI3wrDWSiImSo15FS7y7Nlj9RNaSFp+YL4IAJBYgwh0RRXoathvgSyMQprYR--QsARC9i0K0wxN7YbGLApxQkTvIQaZ0EA3OR"
"OuP5RfWFAg9oLoVgFIQTQsKmjYW+wSB1HBoOxeNWQApzOJnUqMbVQglpYtKCKBajiApBY6XpwsQ6C3OZlCTZAiZIIXGH2SajId2uAC0LdHthwZOguwpm6QH0TQeWsH8BmRilymUFjtaEnmkIkgjh7U"
"S+YPpY7andG6UiIEVgLxgSb74q+EFsmQ55EQZhmy4gctZcSo3E3qDA4ZMRrDEoyEC7QHSwa4-UnK2YxsV0E5fIpyjKTzOaFG8SchgluNVJ5-HpnWAeEcSOV3TA1q4ktkeghAQBIfcQahg3CzqlifCo"
"8kR1A9eJSTwZ1WBaOumyJqfinOGjKQrK9jmBUi2QGgaCnGE0J+-FHFt5dxtJC-zdFBSGVexIYdPvdUkZTUB4DACJ96BaJq+N0jZdVZqU6OGbKIT1JaJFYAGKQM3Tk4Qml69Nx2LODWWykhg2SQQ922"
"Crb0BmFtOVipB5tsqjnmkoHjF8EJWZ5sYPH-goUZZ12tjDwFY+GHV4JLKHazIzSA72ShqqKTtDDw2am85NEU47k1WTWuMq3CLzEVYMNvnYRVDLEu4JM2ZTBsoaviJ8EFZUDRFi7uQG8VHCBgw8PkIc"
"Zt0cFHMmhqH5PXtitduhBilMr2e7DYI-RPpFWHhDQmMJAsYJADVOoZXygQOwClZjJmCPiJCUZj--4EzKgv3zhBPTcg+Pz-T0VkPfhU5tmf8gtZdHJv-mcUEYigxkxICfHojcdTFoYg+xZQLJQmtkhi"
"kXDwSMOUAldvU8MwfBs07UAI00io6IrCHAbLAQ8nDG4BpJrwM4RfLnH1CyME0soGjNGAiGnO2kTPIso2RVYq8MEpCloAaTmKU0I2Si1RwcSohqXAJhKmOkz06-QUJwasik01yskjkpdATCxVsxVlIJ"
"bXIHNuyywiKwQSHwtIWrJ5VcQ4b-9MIShuBMtMFgFwQcK7ZsXumgcsFEpxFVa7h8iIzJ5W5QL6wkkeFmSU9kLldkNpOuyB6+j0xIYfcYuGQMU5TBpBpqxkhEbB0kJLRbvw69K3PyhxnGUfzXYcmjFG"
"3rwwRiLQ9QS1S7Kth4INoq0lODidHYinI6nzzcVfdV36wht-AAq4PpIArFRBdXUrJK+etI6yjphWXfSeCOk3jWQUedzWUSsOg9OQeg8fXI9lfNifrw8aiKhni5FQZwVOaMHTL1ICTAdrUZEcnor+sb"
"p4TGBk06euNxHR7HEGyoEXtogvFwmk31FoqWZZfRnQF8bc6sprpw9OWSh8Qlb+I3semjCdrAYPo0qF-bERCIcMpQNO04wO2YDwGu9ay3qAehROGpIjgJzJsE8y9OFD7USoDyTKzioIFBws6g7gt0sh"
"PIex0SwRUu+05vEk8+vAMA8eotHD5tJmXCGxY5k7tYc6iEosgbNNJwFF8eIuJmBxErhhO+TWLPkmN5--r6vvtuZlOyhzpr--2xyBTg8F0K-MtpQwS2615wGKi5gLZSUyEElMG8tVv8aLIolRTMcCUA"
"4Y-ZAciCtye42i1cboz6EXkS1hkKAizgjOwktNibOojBTNb0YuKZcDGyTezXawXZfIwoySgn+5XaclaVNpS2nP2pBNCuFhi-ts30WIGWOlfZaQiJyRVrQEQUfAtpDQoKqrcfgm11YB9KUwiE2SAvNg"
"vELcaEwfUFGQ3mJanlu3MVGCRoE8wl6t7W+qfZilVpjYZSlmOXw93Gi1MQt-eIGKUwOcuImB2ThWdMRKJvqIs5IjcR-szwe9znBnnQL-u4LIw0fJA3yViKy0VIBN4BS6MYPB-R-NzxOolTPTFMSVDy"
"01y8ibjsRhCWK0v+bROIaFNS7ONh3UvC9bwZ-wq6cYUh+LeAT0xhnTiSVzlpMNMPoaDramRZHDwm2RTT0KOlkD0qJYMvLwGNrutwyjgMECxl6asv4NQUkMLTmlVh-14mLi0kxAY5P1MqrP6qaDYlk-"
"qLgLNQLjQW5RnBrufaIV531Wu2l2BGDTrLCaKQyjctJybkbxoKwOC1JDcf+RweOr8UQdHFGDmHFbKmG0BijwYRRJpMtYE-QjOaFC3I7xyxkQgXoLRp9g4BrHwZOY7msdMPw+HG1wWT34I0ntDI5vi6"
"B2eh+UCtwfKUzERXhy5KamFIn8SzbDRAjBE4lLEUm0xEi6lPKkUGGLxGIS5hs2BtXRVQNcVeSttoiiDkzLzEOrJuPiWqq+AoWIuPk8+0cdoywjySSEG1EnNkIEqfv9yKovVgnsJf+z-8TtMEgkKFCL"
"I5xrPeTjxZN8axmBr75EctC6OvIYvmJYlj5lwDspJ9ERRA50ePnLB4iegoEvmuOnt87NHVVJJJiY2Ikj5FfvxE50BOsP-oxD7HZ18xjrKYFCP+ZxEiR7hRGjZNBiNBI1MQd5GS1Zng7RV-NEGI5IQI"
"pjeFxx8hI31DPGSlxioT2++F6e50kIf3eCCzL2hGM4JVNF3ry6pMkl1kfErZwQ07XzZAoGpD-QNK2dHvMB4i5V0kFIRmQEpYwJgnKvXx8+1EgD1T7ngfLh5wsknEyA9lZiUEuA3-9yKukk9kb8lXVy"
"2mqlxe2ZL5E0eCB5iGQOK7o8arhhEuu2Tw4W1KVsPrGrTztRcTmWzizc1LSS1We4ksqz0-iGQzTrJ7hs04AVsF5cp+9ZyW+yAkwN4xew3XrLC+AyrGSUHHxwge3ouR0Ly2yExgoKO-z7GYn1xREchE"
"oSuawu-5aSaUZFZJsLOHnlljDy4Vm8B6CDZJgZ-DwH-4P74YDuH04PipcKNUUWUWGiKceu9QvKDDa3VxT+IEWUe4dctpFn--NwFNiB0ZkiRj+dNyECuPQehkzMBhph+jSTTnWCyNhiKw58Hi84+sCd"
"1BGYw+Cv11ZBDRQslczkG2+zhpmpHFYgkDy9yBEjC0hIiJiGg02DRul5IGIiaa8wY+BecTEBJ7dInT-FYy1GMIDenEUjcphGBwNU06QtSYSfB0m6THt3pyGSl1ypiHHnbubFQ4Yg1QiyqzcYzUHA3j"
"HUIeXYo2rpIBqZvc4f2U5Q3Mmsikt6sEmADqRI--xtM-JlBBBvGlYSCzrcsa4MlJv5Mljs82YRht3xVQBxbwiifIz8NNzDhWiqXTb9vK0UZjOnDi--f0dDMaN8HqmZNdzAthMouJBM+26Jt3uTU-Lt"
"Rhj4SUAZwq+LQD9XHObAIuVnHm98P-o2wJuqir4QnSrTPmkK4KswmFDwlHssxuGsWXwGUkF1TYmAJ4PXWFcaOHQlGref-9UQPDot5gKo3XxmtmiQq6BFMPGQTCq3RrUwFRZ4iB-7NJb4iu6SwYF6QQ"
"p0jA9wOZUfAVxUr6mp4IBQGmTr+hHNYdOfcarAxvaCf9LUaBqepmCkc3qxR-gm+GwmSaoQBlVQoQ6Zk83cskn18QebCE2LYbiy1PvIhBH8P0zGJNZRSsam7A6jnv-8G3UOFTIYZ9uyxUNzE7HIUSxO"
"c2EvhOy1M8tyIbEmE0gAXtuUkpZvOMc1HewtMhO-9WdTQZNDsItLHNLINCS6uIroBegPdvsWcWNyUUHYjh3pRUk0zxGoZqJZj6hS25ucO2mQ8xPKsDLDMOnjUVAvzHexIqKbwkifLm3gE07hMpwLZC"
"6928-+3jKawEo9zBleamJvEvoWZqOA4GjlYe2np6s6yPZCtSsQcjZzU-HEJbkZ4MiicYqDuQ9ulg2O2rtLWWozXASXkMfFCIa68CiRY3Je70Uc8F-yMYC-xeHfPhEO89SpASZ+m4KOS4aZURWAfk4R"
"5-x6pSSJ5VN0Atn1Fy-NXyQLitmmr8kEoI7AbKhLZd5oDWGTZYHx-GeJsStzEKTd-4AnZzXUWlUKvIrBOPuvTCNSCSeXh-uWGUbZlCgrJpLSwJJirosAb0zTHnusiknz+q1IWV1VjZX+cTUCaQx4OU"
"KTkhgnGwqf-+9tMPcA49OjkdxH8ZG1mV1hiG7EPOS5dbCRMJzH-T+7mR+LcxA4BEosWU1yOuaBePUZYdDa37E7RpxTcuHW3LRTkKJd1-xZXYSVVCVtrwecUa-hj1eFkzYL40rXOf+Xk1gcJaR3D2Cc"
"pgOXI0II4EoE+wU9aKH6qnGBUX1K5-GBLGBV0zaWV38oy-TBM5JR0nIzmCdtlHQV7KoY5jM5U+nIYV0uEzsAgxl4kzdiASyQDnazEcx4zXIZOfSB6p9xAunynRXmeS0SzHRMlhEU--3+FI-I3Vb7JJ"
"k4hI02AU3Rw3-BcCKkD0s6wvEQns3KZp5nVbzNWPiPeHZFvdXx-xdfeQJnUrENcFyWyHkKnI3CHule+rmEluo49rf-6yYBvsmLrguCoet7O22z5hti5zDczLji4UOV+BE6eZlsFF5GnxRvDBKH29qj"
"r-oLBlNqNdypc8vnYqaxeM24u8QQRJeClGXnvwnz2LE-nohkLHzUZtv18I6K-4viqDhJoELuAlfERI-FLvK0ErAAnqV18lnuA8nez2Uqiv+5nB2HyryBj0YP+WOsKLYPSYkn-IegTLSdeJOFZxxg-y"
"H8zqmYI9hs9Im-EEq2d5XyvTyxKPOuch4S4eYT-8rjoCDF4DnFfkajOrMwt6plV8ewkk3w2BPNtcgVOPw8Xkm3uDPcVuVruExRwFC9Vv-pXGmjmA-Fl7ioyjJ-qPbhGE9TQiWzQ3fYchmm7-IWmEOD"
"bPGFWiQpA4668acAR3UnXFZPZrGNXO8kJ5Z+J5uMBJwBclJ0t0aX6AltMvEROKhlmJBg8NhrcvSs5tfTcDFZykplUGJkIy+5byoZ+ZBNmUtUUs-zEmMl8zkMJiq7tMnPhtak8m4klhFBKi0yIv2f6K"
"wkgFqPptIXBmxu357YkkONVfslbOCjefnoGmQXkE4gHO2sRUXVertpyMIOrXjJVTdQH-8yb8nlszVCYNz+VR6i7inVr+2g2vp8hmPSsw5DizrftmO1xEA6D1OBWwmZwQGwP0i052dXTT2SntVBQUhL"
"f+J9fvzDAbogL8FBCwyEMAy5Htq9sWo6tRgxVLJHczMLlkRHgNIYJO0PEl5KpDUs1wNHodJpNlcXc4QgsNnOE3qOJf01MR8vN-CZCTgcflXcRE+WfIs3ZjvIPYbFf8zBckbrfCRSHemisDxF9Ic59p"
"jO2EgAvDa6CJjQj7WRJqD7es5Kjmh3zyzg3nrTkdCQ0oZhpI69PcQyVXHPlSBWzH1Qr9TgOD+dbxu0Dv2qL4obVMjmg0M9KYqVG1kMN+JlYaGqhZbXZzy-0aVW-Y9-znOyCQHS+3kOcscB--3efHxS"
"PhOYhPjZMbkyusovssfL9GLjF1hhWUZEXhPjKj3Y4msKChdiMMWx3Zv-gCfTW-+3cEMPJXQ+JdYyIijawTTRDKbs0EtcdXnsMOM6pJjs7N3WoAhD7N9vvpZpDkrGg--e7Ljr8Dv9YXeWmhzWncUVGH"
"tDZq9QmOILWk36+UyOQqEWrFDP6gg0WRA7zxs-8xUcEmNAjItfGbBIHvg2ohvuIiAzimDlGPYk5fNRWypsUBPGyQfWrGM8krmEaOfzfsSBbGMt2CxzyU9wGQY34n86oo4N9+wlWS5hvwi4dhbCUWFg"
"TGtsOSlpbFeTGR0gfRa7-08D-JUX5UqP9RVnlG0d-IuO+ptVFNqfFO5DoJrB-kUU4pyYTlLh+CJyWg2HIj4TUMlCVDNiEnRWkcE52I-5V-Scck81zVRefMHunXrxbhBoMi61mM--2dlx9lmCOFjnAY"
"uuaNmAwFk7PDjKeOOu4OW5z8e8wccFMThOGjsE5qcflqKMBdiWp5OWS7XMzOqttVBIAQcJP8lAFNno4DwWZKR3-QtVWmoYpS0-bojcOlHYTcJ-ORIDDf1XRQF1WqWipXDg8eeDTjLhmWYx+bttSBMT"
"kJBJ1ZoOdQ-4KMMi4EhaUmUxhg57XS63V1qQb-c2jNm2s38tG--XLMuZHOl-5WAZdZq2u78hJLhUPSWxnUcfBSHG5Xdsl28NuQ+0wZpJqtGqmOoCcZO+dwR4EIWSsjEzsnqJjH1cDGPOESQkVWPLUw"
"NJTwvMeGiJAoc4qg6mKkpTkn-+mjBXD7pRffJ6syI00E0zs3H8521bmg1oEvIuwz9CQGujibBAeQ9n5GaWVLL--A6TAe8grGKAyumEHeBPbwEbplmdv-5-WcSWXLc3cHd9AJNTCrLaXEFnZT2a7u+w"
"hNXZDGsX3ceYyk-1EcFUVxhZZZg20+Q1s1F-rcuf1kVrH6Y1fzk-DASdsDxdYGQw+S5KQkCAaRyhYzGmKb5lt6dwFi8+FWtVQVnwOUtyr8ZwQt4lGa1Q1huEqOIIn8V-63Df5OTWcirK5Hc17ze+QO"
"sB-fcDEGoj32AxGky0c5-L5LleAWhfliJusnI6M7bcp2AqIi4a4uKUIb-5nsI6X5AywgcpD-rbSOmlSjpT9ouyTrUfA2wgd8kKmo5Hc2KSIwGJ8R-u0ye9OnsrYi4eEACS9lTCP8CrNL8VOZblm0HB"
"nz3pFTR5ctoPK6Cjjd7j+gZaaQw2Aub0topKO3uDkNtYKiX6uJBtcK0TR3DQQVXjtnrNoft8YQLRfUQ6k0jUUSTCkLFiQg45owGyTwtAjmSmOQdOmLP08Z-zhp41+T00xE+npbJQKw9R6PevyEqOYI"
"P7z2-mDjtirnq2+Ff9LyfTeLEHGkntMS8y5VhEfg6oCkxOocuH-+Gd8me2nYIEjyjUTn7akzkIyhpNnzx-wkmXxn07FYoLEURueBcj33jVFFv55tVTu0zslsStoADfPPrxFCWWTOSTTmtF4D9O4LxR"
"mshRE7lq6e-s9kFUT-FRWIwtXsPMOnY4gP23O6GRhPexS7OWSwbJ5JL7pZhMfnYo0XaGsKf06yL8cLxlhu5X-94OroTufJremlsgK4fFdI1M9JbA-PiUGjS8R4QGp8rQHHHOb4+a1wzaRuQw9AwzQq"
"Dy2yGqmC3OM5xwng8R-NvGNDB6j-51lWL36xR+PT5C2M+t+Y3S6nIxUcMbHb3EAFEnp--8xAEtKngY4fiMKTTVHBRUViEkFnl3ginJ5CRwetmoC6D6TrcEfrIj1HXSPT+8LH7udlP094EB+sV8SU5H"
"WGI7xvSrv-6aaEKoboeMw4BzDSz3lrQydPXHeZyxAtKLjMCbWZKidB7siqoJjl9V67ycSOD4aM4TTdinacIw-jW6S-hNF6Hdni+DA3FRF+KN8RfbrURtRzxHoZPHfAm9mdoDnDCy-vA+u4v+Y3H8Gy"
"Vdhqg8HmZ5pxW2KVtpku9U4qBtBuB9H8bFm7jktivcQoPWfqQmMyl1qf8Gcp1YnvfxA1PCw-kpDr6GnhljzRWmEwiwvE4r60r0Wqv84O7jJILmQzdZQ3MZ0shYr3WHJPDsYguVJVHm0Roqq2l1egGa"
"BTPDJWkTgejEenQQ-sLvJw1PnBWEN+XiFCsl4J5yTtcSasiuux3PF1GDjpczIlVz4TijFCqiLk17HShsKsELYUNWURLo-0fYVo5Yl8e4w28vIlhRSLMVHznAECcYMFTWNEMC1UngomNRbNBv3l7xBu"
"xcohtfAaIKT7iLuRqs9uBUyfFVZ1FRcBT5-FoTAiXb1JzE8rSmVUAEcJ1qrrT5jeHryJD9ocExRLGKg54-lXUwWJA7NgJkmlrRkJ1oqKHWort6of1eG0gFJMCM31jQ4aJ2kNrTFEkg1gWHhEsn+JoU"
"CBW5arIhU+QV2miS3HsbVotNRelSisQm1usyu8nlO7OTCOK2chkAF5Edq0FAZ-8PTTGkA-ierrMpLbr1cdxxG8e-Sv9rWfD0iAeqNFuO2miyKBJRSfyRLHaHVqcPTWT2mwGH-PyVVVcV1ZZYWMGPER"
"XQyCC0DabB924hUkhh-G-lCEyEDCgF7xUy0R6ZdeBTFT6Dmpqu0Oh2XU2FHHEZWkMGX2dDCcqHR35tGUuztbwF3ik-mOG+EOVKytB5S9ad+o9W2keWveJtfKD+X7nlwsW+lvuKpRPia6mCCHmXnGM3"
"f6qA9erivGnGtPxG45jwkWP5CK4JQKrTRHDbdD6OLg4bNKoa791nfs6DRjQOCslzqMRzUXAcXOfqBFYGwC85HFfFfK48ACk8yG-1mVbaRaX60scQR2tWTETL-rc-R5QNA-mWipFwY-TIR4N2X+c3u1"
"7GA9jsBUSA6SksksZgrY9wGU2cu1Lc+JRkckixc8OvIjHc+ljIn7SytrR6RXRI3PDnO25KowHUI-QRXv8xhhXXb3ryDpsKrt1SMXPUTp9LX39LAYhHjvnVkhMlmHt9CIqU2LZ0bi45smRjqeoi8F4j"
"dGLvXZhtqp2S8-6KzQmdZxv9HhVrZ8kW6dE2tfFVxzQ6F4-N6aC-w43H1xwSatJ5aPC3LPLcpF8EVKbiG9JlbJk1deELQuR9u03WkSd5HkmzXFXdM1Fn0+Alwe1WlezVYCulxnxFdVyExVfF7f9Wwm"
"-em-+Gt208Xw+U8IIn8KCoFFk3gijLODzngISKTR3fu+Ao1XK+7ecDHaeyz2Gvdn63yWiwzut8ZKBP5Jcy4v+PW8fwY4BgoflwMzIUlR4EOoucowTpq5LDf2sg6joZRrxkEd2veNsL-vexYVgMbfY6"
"B0U-E5LwcrtIlMPD3umY5ZrUX8lOD8YF5OXst46YCyOwgKCAW03Uy0Bda6+lI0AFI0ih15nFeXK84+DZOpdRWwnlRZxxWr8RkIjQimDj8dh6B3EbNfR+2O3yLLY-QvV0FlNd6Xmy1JN3UZDsxw-fZO"
"KEZsLiLB1rpvwBj7-1VK8Y1MYBwwyK24+Z-KDaZ5PxHWUwKbpH2-wnJ6HpfM5z+6BtkI3n9lziO5TH5oHmDn-h8dipg76xREcZNZac7inq-ipEn9fldt1LDU817-X-I+Cx+jicjTPEn99wksg9mUgR"
"8Ow5jKyOcxN1Rff3sQkvd9FCsJJDEn+ZwKR5XrOwXfuV+T7b2WN0ftqZBQ+dAC5So89BQ0vMbQfEAyd7y0PQ-8r5axdydNHsJOR45hAGnGDYQnFnEeU9zuPN+ayjvd4FWpIB9L2vkRlzytByn5GRo9"
"cA9UK4at6OjzsaiUdbuVGw8sLIZ2++N0A9lxRe9AlT9HAgq6MUZuc6WCgyTHCFQS-zLVdwL4RrqrgPFgxCtXg11EVkDvPxMzidv14C4hLL5MREdlicFjNItlemw4iOfsgzvmYsOkRwAS8YKeG50GgT"
"2qL1QOlFXZCBcJp9Mjg1gHHRSGzFTC05ZzZ3Jg2ccrvrjSAtkkfKgyJ0fKVGSzWdl+3AzaHRQKlkmoraDvBIFQ6ozAwMgOJrECjprb3Rhi6vLE4GpZOG3kZx5PIqZRNJ1RWqQpPKOQWKOr98ZogG0o"
"JTebtisoYvicS-TnZ5b3stNoyVrqVE3U4fIUFip7jupyZQNnWs0ooBxRwHGeetl13pPJs1GsAt9KQESJoo7wLil0hva2wzE4RCFGmRmFm7KZiWV6AAyZfPgFcz4QNbu0ipFFbaLqq8e6AWbKk30oP4"
"cDgIk30lKS7qIHoqT5y0KTIgrQziTGQJUcXlS42pyUTWDJDR1rGeg81vxM4S-8K2tFNGFopfZRUrP33DUixNaQ3wnT4XyDXBsk2J-5acdnYzkkEn4b4ck+zigLK6-JAUyPxMyIi18PHQXeeBODfeA8"
"Rp+4ODeg9Xk8I6zoDtFrmUc9dsv1JiFMJCF-S3imK5bWQYTKcR29wUdh9ZCQ3jeMtWXyYBayDE2hnEQUWBSo-9fzTrUfdmh3VdcPjLMDraP6Iphs3NtmzSOPeDY2iyN9M4MxIUqQ0E5yJHHdF2Drg3"
"EWNySCyTXUfY8StB3-gJSVNQhqxqK4QWjgp+COakPwcFFZqjkj4plPeM8SyYr1g3v+5LhchssPLWkJ+-bVIaVwVtcNYf4flF3d9H4os2IN0DwcSCWPKU+EkFAgAxYmFl8ZdPFl4oeAWlA-s3+MjIjG"
"dHj7iMxDiuQ+rwnVqZgtEu4xfrRmBDlJFkbjr7gtoT+HspTBhJAyqk-kywbdnKNoAMlKOKGjJDaElWCYsRpZ3mglA9l2lpNdtMDKF3GQ71Os86e5s5QRr29xQZrPuvgbJOEYMpfNd-9OM8xldHC2Bd"
"-lxc2JDLA80HC6MucL022zCJAM8Ku--0+rT8jbb6KF8GkNxnws20GQJELEoqWs1xGsxSKEIb3pXiRJUcEbo1V3wy8YaWPB7oez2cxMuVcdxaTO5h+vo3R5xsKwh3wbO8Sc16LZVg4pisIeb6kAVXIz"
"Dtnn2paEBtc7GAQvPSj3-D+xLWEos9Gsrrt1Z4aAdEj1j7sdZZuCAL9hVIn4TGwd4eLWswAxRSHjzEHuMOf5Cq+l9Csnl5PNnPUQM5SdZoLqfgAnP2vPIxIvC5F48Qsihib-eDZ7Fp5UufPZOzrmEB"
"Rq8pTlfBeyg1bJqnGQVLhi1-VOWqyQHX0L4V01zREuZHvaMSCPPto7Z5l7CSt4PrhuQOiCX4XciJfHcg2tlzj+9WFPwc+MECT6EZmvuSCxg2Z+pOl1Kf0hj8bT++BTs7FeTqtNyrf-WlEW89bdcmPy"
"PV0aAkvpVkh0-own-+X+Fo+nT5Z6HJG-x+ylYLT5TZMsSjUBjwtNAvIukFKhcAMqF18FUV0sYIwp2BjSpJrV0ptsRTy4JBvHcodpT+HSZYCxTwwViFgWYY4XJhX2EUwNZTIVgIu0LlSa0LAQSUSRHQ"
"hMUNhy1gSHKpN9RnMPPLZNSMSc1AunUBvf+Gik4nFmLMX4Nescu1gP8aPMqBlxGpR+Xg6xLBffsC733d0XYZsBOlGDILSPHOhDsYs05iFmOkM+I8Hype3jKvoKJMFQVlK2ROB-i--7ePGIIbPxqqZO"
"lFAzBG88cjoYVah6tUcStD0GnJJjOLlrqbvpLjyJJXLtoo0cbcJlBD0DAlQECxVHBKUFRImjJg+qDPDJ1qkXLHAjnZYNPID0JLojz2WXtLw6cQHSq0ZCq7FfEaRvbNnwacaawYmo3hwhNIy2aO2pe0"
"OC5JjBVytK+ikccXGjMDchbgFnEIMvHhNsnVIK9EQiRbI-4EjSXeJbtCoH4ERgVpqvhNXK31Wm-LqJk-JOf-vVBSMyVBEgcCNHNGAi4xZNKOgalfarXq2DkA0PQS+dKsNGSjJZc4OgVE7z4GcJWgJo"
"TXJlRDLCwzPICnIy8diW9k0c9mhkAA5EiNrVTMHCwFiOyjgCAHTHCaEDkXkkc7E8irVMBDgc9Pf8qZp1J-JBDFWHWKiBaRJXzN3pscii1QW+kSwU84VNr5NKooiiro4CyHjUsCilVdkLBRlZi08R1m"
"hkB6tC4wy35fKoL4u5OfCpEJF-NOIAvGCWl0oxqMOVCL3Y5CsMWMbDI4zGFU8mcwCL6OKmQCEcIKQosySZMgAmaU3NfFaKu--6lD86MLu6I2zLhv+1dBRvc1Eq5OCKPFDC5hvDzo-rhJYNp3ZGCAlc"
"tAIce3kw80HaJAZuP6EpyZ9wgCRUFCfkbAebyh4YCWTMmKEqgBkN9CpT31mv2L48ixc+1AABbXoQ1QlyEgu0XHwUUJgoROcOJYW85phAErayT35OTAyFbaEywxG2xhhv-5ckxCgQc6ragFkyAIiS04"
"iIklwoUglbpNgTLQDOO3renjk0-yNJnC7QEeXRBVJyy+ZjhwtMLJKipuTkgYWBmVF41nDmaTtA7RUNHyQp9QrlDdiayU6EIf--LrBYBWcGuEu8Ly5mQOlGtvdpjD1T+HMOJsAwET84ZleJfGn0JZSI"
"OVwMuwRb95Lkkaj-0rl87B0YEPWRvqoit1YAO7OwkGsKS-K+hGbMmaFVjaUGxAdMV2wcOVukh1ciTsJ6kDS+CRoT3alAzh6gIhIOrQDVyNLFdvJZ7j3RgB-+hYlxNNS1Ms1WESn9j8C3ePb5Kum5WI"
"nGJ0nfcY3--L2jOmbDcyOUL+oTBmzk3nGfZeLxgRgIOpAKvEz0JJz+8hLcML19If7z4eK4F7QIZT9fx-lZKEF4NcybsUkamMlsH6HJj65KMSgb14rQFp9kW2sQfBYi+YCeFfzhL+vpj6SlzUaAKtL2"
"YBkWI2oQyqpdF-H6C0r2kQRpgg+LM0oGVDI6q1mgwSbtGfZv6Q+ZKyGbiEf61rLYqTZkxbvgVMNGikkfNL4H-W--4MJxquaKSU02YgyJjwNcpnlnuSYuHPAfFO4-dH5+D5U74k0Kwm4-9fLwbHolUs"
"jNU+ohorEZtoVFW0VUMv9bhH-WYSMc0UToDQlvk8KOZLoj2aK5tJBix99HvQzSjwJPVX1IJHlMVktA8g5Ilya9rTYIT7X5-m2wyvGf-+NUO7N2M4SGuAnQRl7FBp6BRwjQRXEgcuOhQEgRRGY0PYA7"
"BT9KAywhc8kh2P66c-Pj0KeVchLeQGbVlcQsAyWYCLfJwiWu2ij--ElXuHJQCDphgv--LbZegJyMi3Hi7Ibis1oW612CXA39pAQjXDQHflNeP3buVhlvelsfm4BEteYKOaNIn+--8Cc3YrQXs9BLm1"
"wqjFE8siRwtelmJKh9gxLBkdJtMyrZwQEOKQGBUHe+X--H4AERgTQzzXb2wIfvlk8gXM4kfVxDiC--48UKhTvWH5TjcTpsu7RQltRMNFTMNgkjODY7t0qX4PWwkgFTn+hnTUpQNfj62HNZHhI-owBY"
"WOsUj8pFICZmJ2zaDro2VIZaHM2cJgCcKrPTsE2a-+nvsI0YXQTfEAqZjfc3hIJSf8ilzkB3w+hH1ZyAaToAtvck3SRLvYFcLDiqeAnmCCaO5q1hslRFjrdGSDQl9AWFamx8LLLpCumLUVVtngZzOo"
"JmDlVzG4+HB4uGSy4XVXAisCgob-8LsV9bo8ZUMIKc6zBUumD3aaUVLWQO04xZOCy-JZBk8gqYovNPC5Lfopfd3hGLR-ZzGyq1WVMTkVtz1VOw8JuJLZgv1JY3+vDcVIGbEl69QvIlst4pgodUkGDV"
"1XlqmaKDiDReoH7omHcPEQbsCwSfLhRMf9TJGoDraGROW0u+Y2dI2EzCU4zaDzBRlnVZZGMqorKOVP-+puhkLIjiaQ5SlSYAPLxFSHZQcAxay2CLCpCBVkK9ewPCABNEWLf9EONbu0tlOJPAMaRmj0"
"lHvYmaIgAYrq5BTBi30HgM7QCK47h-Z4RmTwIrGzkXIBqhkX0NWtD4epBmsoSPrP-6XWp8GptgM8mCgJ7f4kxVAS4eHINobz5G2Ckz2gO-8+IpCQbkoDtwtSwChkw0eyoHWCs0jQimaTprV3kPCEq4"
"zKYS2ahRy++MUqWEFnWxJUSa8NQ4N4u49JjxOIikxLIw+alCEpG-ruLFlixhuBoi5itPNRBDxOrq1Vkdmi5cjaHpCHQxcIOBy--8qFoIWDBpBOKdwbC6j6YHpp1U8EiC55l0khikhpX92h6iLGAjiL"
"EI8TZS+dicsTLcCTPCpsHoTghqkTmYakvmf5OnNi4fEmqQrRRjsXTjFD51WGpuWQxQyL-7tqtg0dm2Z5wjF6sUROsQVRExBlQIk+HiZQxkoqUFqq8FM4qNgyVEKgxtJ-R9Cu13mWMT0MMGtphFi5Wj"
"MsVsVPzWMXgexAPJj5eG-ztCuzMWuuArVDqgyFl--U86ITqtUqUSoabwTlkrK9M0GrHJCfuaBbQWcwWfD5w5llAFKJmog0JEgTa8MFha+8GuEQqvAtN4bzpkOzFR10G-9GZhgSVoMYCYQuCVQjJIDJ"
"VCtM9FxhSFDEg8s4jxUMFVNAYKfaVQ4Sskase2AYILHwadBakwZxFne3lEhjrwXHhFDeGgY0gB--gyA2A719DlQgOHxyNpwyxLTs8cnKVfcxJJ0HE11Mt2KOXfiwMxQB5BOOK9GFIWVJ4eKTqUwqJC"
"krZ3v3cLDOJgqzkEsSTqtqBgRpC6njbErZyxypApF46mPA9yqkhf-wMlUljUyjQYQEoltxZZtcTh0KqDLnHJ1uOfRjUiuDcGpCJNvxcI0VJCr6wLC3SQskPZXDOGeD-zoCAJlX4IeVveLotIvfIhQM"
"ZEy1MOqZYKHSLSCYXBxs4ZVuIE1VA2hzEK8AcDKfqX4DBVEagJDY8hmGYJB-PmDY+rghay36wnMn44kI5uzwcmimxf-8DF338xTcygPzyeT-+fUDDE9KRq7EkjcIsQOjQoeQWPYa50t2lKCvi3irA5"
"kHBqi7rFGg0LmQRfjwhoJIKYw3QAlQHIGZQdkgyGIsCNhQPC1fUFI9hLtBkPHtjIlrNMUj6oAWPdwnFcG2ZEswR6cPjqlKYNB4Mz+93I0FC3jJM5ZQE4RCG89vmiRUSkYrSzs5WsqMCqGQc8mFD5Bx"
"DGFhC7Es3ww7O9xAAuA2ejbiumXw1zUMj1ggtGAqAZBQFpWpxsjeSDhu8mxV9rd8zaiRCcMTWxY7m-hyKTJUVwHx6GYbf-4+uq9FEgCkRGK2iNFPphGCX3t7PZo94URbmkn+hQQcOfV-elkJEZqlNi"
"IhI+uD63U2BtOByXA0WZ79zBEz4Y1ljfA3ZtaHLVUYWM5P-1Y7cvShi2Inav4mAFb8CQAscnFry1TNZRXDhX+TSR5uvRDJTeXKMzHz01+daUMbmp4VmOZTIDB9dw6b-a2AnnLwGcIcpTFJ+RawC5nX"
"RocS3TAIRtsVaoGENHgVMTKHDx9S6cQxsrEFLPBnbo5v8fr8DARJ0TyZaQmdrLbzMOhTBSs2tRmICZkipwlToZs3BhBgg4AoV1dBxQJifoOAeQULOqeAJIRwCZNqdNUojX-Sg8AzALLN4gy0GdZ008"
"m--SnbebCHQdguhf-8dQZcYBWJ3IFtMGFFklBDFjNAa42AhgR8hC7OkMuaMGFWAcQFwuVrUDM5aYxoag7H--OgdqWNE2oOEK01UcNWxGTH0BVOintzsDA5fH20CrI--1MEj-+BJrnT5q8m7bDADxAs"
"G3HXwBshWFNsURUadEyAE23-26YmYCb6gQd7gzCcsDTksYzReVlLz8HM0pprpIYhQDz2GjEM6gt4goyCehptiUBJXYwb--07XNcKK5jpqtyIsJibvBiNBUkoWZvcwK+-SuQDCEy3t6UfXYvgFllUwW"
"GJwMzRR-D-zf+FZcoLA-xLm8jpg39GV4a1MI8kRN8KOZJiqPaQrlY-jrRNMasw+p4BjDjRBZAMKwd8qyc3zzsFpwBumIpW3FOKhfpZFHICArePJ6G3JOdXbfxeqkBv9n-8Wo2sqktw6c5LzeCLjaBV"
"59eqZtWP9DHeKGLz574Ep2KT+rRoqzNPDpKVuKAPKJjfYOig-t2TQpjH3PVCYA3jOmY1wrokS8XBYvnMGOHadgSidNdJGkMYFeUYxUTkM6mTEwFxkAovDI5N1AOBk0gAZ2BDErXLhDSyadlzWol6j+"
"FBRYQNiARNukIAhV+RgGR8zNLsAqEz2IawUa0PP8owiVRpS-F0ZuCpUI2-SW1MmJM5KXZihUrGBnQe4eEFIfWsMYOnG0E6IljEsOnWAQiBEuoO4WyYtUTyQWAGclM2ux5IzJL6qdZq2Ta6HXuhVi8V"
"MTnBPhhNRIf-T8Sr5VheHZo2ODSTBGoRWYEVLluGwzwFeHTMv0Oj8SQlnj26RZ1ri0MOyGNRFxJC1dDNXZxxIdKkFiH66qVYqs2UQahT8CeRQdC6PmVoicLMwiC6wOQbjT9vEPhaf5-53IIaaaqTA9"
"MDZ+nxLIh7PVUv+Jh3WTwK+UjEeEDWH835KPKCwhkyeYGVVAC0AONK0g+kC3vxWAUGmGUAcC4M6QcExMNeRefKM9pEeOkfhg66IKqv-RtVvgKD8OBVFZLhRXLjs+ysuFDigGw3NwUDSKsxN69+iMkY"
"S3ST5SczRqWstK0myD6FwuROKT4BEH5bf2eVkSxOG63MKhr3APv8Lv7FDg5QTNE4hDEL7MTrGSA6jVg6CwEtG4rUO5tpMVwirFtplRwL6bHwBOBgeRiMV4tBsTjyGyY7DORNc+gP+xE-brhmWC+GSq"
"dC6x2CJzxI00aGUFohUTVGd9t5Z8EfRDl8KAgEVwyRFlUoMGq5BWSLVi45N0JUtXQMACxJG7LeEuQbUsAUIk7vGy0QTjHkUBamcEGQ1sMfgB0OQXoB8jVVwKYkpUjhYCMQBAkaEYEYNtCxymJXaltN"
"gE21HtgaVa18WKvjTo-TxVd-nwYxR-cRUyPYNleCzaQdnqH3PR5ybdQ6aNcFR5aOtD+joQR9o3xB5oAUEP-u+LQwdhoGwBcFQmL+VDwRcirVhC8BLJ9EFVvqAnZhC3z1RzBu-Kz7xQqJAio6CZRFm2"
"7+FWMloL--6NAbYDREse2jJH60tqSL5qEXGE7IxiDzWRs2khpiLHWfo0zAMXcibJ0elB03TkAD6ul8CCLw06Xeg40FG0dFhDlHglCUoIUQQK5mCJUHgRG6atwaZ6WTUKy0g8sUihuALKZQOuD7a4h2"
"xgqCG+EqVJb+RD0R+PnMGSV4Yhi9jBB1EejsRZ6VEQc+Q5bBAf1Z+ySRf9OacJo6MLjq9Alom2Aab9kfBJd7IwsVDk0rgb4Skkb+TCt5stXEohzIFJ-kzTwPBMnRF1nS0hcsblA0LOYRZxuktN8-jy"
"RIWSiGw2XzNifGnVjUVVCj7ndqMV8Gqty0--smI+ilW5wsXrzH6f-cbcyVxhwxNiwItKdHAu6akTKwaD5+oPNsjxCA4Roh9QEcIw0FXImJ1ixd0cQ7sfDODSaRl2YblJdR4WMmiYLgntWuXI0ZmRpT"
"IeJEOIhOFyaOureDtxUAGewDwoHeVqZMu4SqRCdeKgCX-RvJnVI5Z+SgneLTYRmoI303jbcFXtXEBbmL7q2UWncOf+vLAThaEem3Ya9ngJ1ZiD8mJ2WCpBoJKkrmfiazMAM3BgiKWAdY5hcVX-yq3o"
"bM8j2Xk4K3Enx2JFHFSb+eMq0X-2tJHGRDuHl4TStwg5FIcVVyad-OQHOmila0sIKo7cIyPHDXCrv-nTweUQCUGC5iuRhUbNMab8G8xUKXOwU026jT4ExIVa13owdW+gGInCJCximXYv6WQqLDEhd9"
"oQ6FktqzZ+FnZzbLZhYwy6yAWnht60JsEVadNmWokgnGKLEBXS4oJHQe0CnAvz70JxUjjSjOsn0WktUxr-EpoqrKWGMltTtFEqHupwx--h4O9hREQDF2pj-9lkPqyGBDBKH-Otk0kMmk5PkREuGeKb"
"QYQPupzGw1mpq4sYnHtgVzm+7LIV7zmAIuRKf-OgeHyyy6Lg22hULERrGGTg06sWgtNj8QWGjrE0Az7F-JHt+ArTYY3rMvTZYGBJnGHIeviDxrALokRiKNLHGB6sH--KnCYJXvhK7KqYRkcQOYXANT"
"Q4gjZblALiq2UiARS6eLrYNu76GVFkomZd-8CLRKaFCJ86O2uBMFeeANCADYhhXIhT8ycJD6KWGQspew1QwQw9WLsD3uwAJmLCy4dqTOcrGOR3iIjBB7NDFB-Y9vIkWhL-+7ZBRgpDhjowPkN7Fohl"
"E1nDOhKxH-R00bAnQn9eAKappHKi5doV03k16GoPIy3CWhz1etg46YM00U2W50otrqCWTPCR+4-+xGdLp1fe6Rm6x35DnBVlwxXGHYXCnxfSpNRK5YI7mYv403-9+wF4ihGvzLOqUfPmJCD5o8iiOv"
"qqJVNQQpYdIE1GGKt1vEJkChg2r0RaaQpP+LhcnbRTZAGfm5h49Duyc9CDDRYzNCE42uICFy3SSDwC-PHluiAf-24eenaeu4zVPiQVVAO42sbL3AQnQPx0FFxYiqCuovNjbi6LBWCBFSMq6AQh9xeF"
"Qp8TBse8eqD3-mZAVACpDDPkWimgf7vCI0hV5MpQUWHwT1L-OZDAk78oTRk5xVGUWgZgcS8twjbWyTpeRaN-lZgAK38mGDJMAPyOnKI+NCySYoHkRv-1pDVh5JDBIri0cYQ0Sogwc2of3dddJrZ4sE"
"S9gifjf9DWE4kEYDizu2ZaCwggvBk7TQfdtFByETJmLp-A7g8Wn7PsXjKQAZS0F4XHwEYFQ5ZxWNoiTGNRKIGOTsyw0agAB6YwzUdixVvJ6QOy0wnF-XG3zslLqa9M+wiLLWACinqxVmqV6kKlKDgW"
"HQAsHv8IXoE9j0NcWgClkA-4PDk4QERaTkQfwDjI-eh-ug-ZhE7Inez547Kyfp6mDNx0oHbptDcDf8Hx1hwnYecujqApQLsP4l28jwlZNsad80-RQTTrCMBH1Au7l4rJLX5FkSJrMLwsYeEJKI1jZ6"
"BQQWV29CBT6STDOlwwqRlAseHpIZFjwgrccZvsWls+iyx8CaHz4CSM+V5lIdcSD6Bfp2Fhp4JmM0iaiBrIGLmmZ7EE-qTaZkCThgurKf29ZIyR-+jUM83gS4cCIAxOdKmqltVzkIZKzA4CafAcTjhm"
"JexqwlmzrF1YWBskY3lHJfxtceQnO+M2LAT--9AnG5MCchzk3COLQaVg7quDTsoKmMEJflyie1xEp-5X-8fryCTsZrCEDwx-AFiD14hKyJNcfx4AjUZcFgoD2Y9L3pdY4jCdrJB-4VMgqejKaVePOV"
"fDDc8gyzGn-zu0iUlypapbRQ4qICFy78yiV6-kFg4ZUEOB5VjE9haCJoSRp5TCuXHaoyYFxDkoyuC7yUd4WGGtYdAwdXWZEr9SRDEFKhpuhwWqq3xYdVGE8maInwPxgTIR3NRDi3K9+4gMDLUKxWGO"
"ckcZUaP0zg5Ftg-71BVByuHWYQCxFJ0w9ANtn87GO8z4CfPtxRcFHpaSyaOCh9cfNK8Uon2A8xEOR2IQRLWGdyDejfWQ+aH4wJ-vwDEkUjgGKzV6sEneiQa52ZSf-fpwsARPR-lxv-+zA+NIyEWCiR"
"WPKDRIJiT2niKgUED0Axzy70EkRPoFJi5aNWSF4238lBmJTk1zGAdg1CIxnoaHzbJJYyU-oIwFKuh3-b8u5BCjk08SuhqCNGnWRDAATgFUZ0DjAIH+ClkS6CNF2JIieaJ8McnpzgDMEeYXnRrBBdAB"
"Nkl1LFtIAJRiv5f4NNhovZByF3btRYU8oK5xmElPNLBHLMg6eAfF8o0L2x3AGWwegWAEzW9oFMdJUvkMAeaWJ0uo3WBfcbv0GdGyGvSFZVHNBqWXashMzNIly0qDtp3wNOCBy6zeli4MEbSIIjVJBC"
"-A56SE--ajluOSmy8NCiGrKwt4wjmDuDavJhWwh4MDDVcRHs0GSkxg0Pw7a1Fj2D2Yq3jDcHHanZTkpUu87DVUyihv9y9zbEInlk-DJDgLCf-N--neVekJ7VFE9iZqUHhOTA47hNu5V8aQKXgCYwik"
"W0rwRI4doNheh5mFMDzixFJZI80qOJNMRkcqh6nQf-9YCCjik848Umy+fHWZtAVDo1Y4Ky2AxhcDCma6Co1MPoVsAIFm1EooEtjzn-oP603HC9mjirdRD1DuLdjXNOR4KYD0BAOe4vDYSPAQgNYaOu"
"jcDHpWEGCBRQyic7I0NHao4JcjATLqrhocmxVYVz3Qn1V2nxN6ASUpYGWic-tSCms--1M3bsDwqFeZvZf-fZR7+vnQZ6vbk-KE4yIaBsaYduslRUzclLxGM--UtlKCzbwkPyOSeZXJlnSdJSY4SMnc"
"1-9TT8yOLPDEQw0MZzpJLsXptGGBQMRiOVlqyeKxNQtnTkREK82IWF1xKayFdTUJ3EjyeQ2oQgSHh0VDVP43bLAbdN-+-7U1iZ2CYMN3bWiynBx4zJMwOsMTgOowhplUykuYW2AZs8OtVURFBwMDXn"
"d2UkBlOSP7l1UwLkpzTNoCehx4jeAYOJeERoZISBLi5NI2htqlF11IFRwFwSpoNcGhjFrUJz3OOmTbHlYYsVp1LgAi-+zkmrRU1msmwF5bV1u-lhAeYo6k1Pe3nKlSll-iTAEIWJCWM+Te2GXvorIC"
"HZPkMEq6lWnMTwEUoXRO9qylMEgrioZON1-pRfX3oQtnNC+K-hckSS0BpBScPGuV5llhlUcwGjMVt3eTVEKzIQY8G7mg3OkWiPAJCJ7gUgFpOLIF0UYr55oJh6Ly04SKsDwFNOpBaEAhIYaUa6B3tw"
"YUG3Y2NH0hiBDlaLbFC+OcCYr-8-0TGHsl4I9BpKHHmR8aPoOiT4oRxkTFKP+bsSNfXLWWg5FLFeFiedmB7omkFVC7wB9Xh7TfCl3-ClnWKlcie09RNru2-bkEV3AJa0XbETA3Bc1c+5kEEx8+arxo"
"WQL7G1mPymGMtLVG0gf8HGNousqsL-c4UQzUxhq4IaU6oV8WGHtMLBylAy0Epr87gkH3bI5wlORM57DiOhSrEvJEozj3R11VNLkwEik0rdRBDPEsSG19QSNv-YvAhlGofqRkgkqKSYelS3c4zHxDxZ"
"0E0aSR0ub0BFgbRdmUlPHVOctJy7YaCyblRlFgGkpug3McL+4kUQSAcCLmUiHih3rQjiYSRaTO5rPBwWNgZRLQvVmDatOWSjAl7oYQUB1NCJICGrAUqLLLOGUTDzzGBZ00H+fPNsdvckWIZYjFQNRK"
"CIqkicEGJXAzi5FjQRLrBzjyUmJrANULPAZuJFQlVjzgk+3wPH2kLLiOC-6dwpHNDw3oxkRb7hi-hmJ9rAuK1By8fA3VIi0FtJBeFZmoIdNUUYaVruxN8GSR2iA7IAO-45FR8gki28heuVMxFag7wQ"
"5DNsuRXfs4pfLTOthS2f2BH+JdUoyyeTXDbUDHAMCiu2U9NgTiAJkHPfPEvGEYKU-ePYlXqE7cPzAdoaqOvHhVyigFrfNOMyTqEhWKK4SMig9RIS6mlFTSeF4o2YxhxfaD+UjQcbrky4BzD6RNF+vr"
"3gaOuu7jrltZSxeDMXC4hCj5YjR2LwVgHepXy2C4Igs8DzrjgFSLWRukNC1cE7giSJ0ehXsCboRi4tSSQP8KcLD5IMZuCf-yZEq-5uMrw0AsxuiLKjmcMZut5ZLWcylzsdXHoCyjmOVeDGjx51y5s-"
"xwJ-166I01wFgAo2fD8zhaPHBBDO1SZy0xic8Vd9VaRa8gXpJpk3LkdmsI4p-4k-66MHwFXCIDD5oIJpAC283RSqkuuyT40PXjgB0M1gQ8cR7I011HoWFI2XmivrUEAVDb+wdC8WaNpAJIPEGUrIcR"
"uCkfBhMa5bz56gVShQsxagIPcD4dAdeREqnwCzW0eIXssLgz1UhhDjxrriqBRAFllxDScs0wOLF+kFoQPw6oSnpygpjM--1ZHOjcVBAS6W3rmNWMpD+gz8AAVAf-9Mqme1Mgkl82tQOHw0XSOsNDN8"
"1VxhbHowISdkyq1k6XWuNgUjV4cNCgcSEKQ-Pv2z7PQC5-JHnB0ChhgEIOFECxHiu0yyidMYQUkjlQWFXkzXnb+eX1jIK1ndeyqODSFIKuMaGFoJdHbcsMBEfy+RfPF-l0RpC2IUuDHFfk6psPijMB"
"QBo6APQ0BOB1l8hRUtNYy0pCKJPKPRNdEugGb1DNpEBAZmLxnkY7PSsti1+0FzDLhRYeSjU1u2WxNdSFiKGZruhi63DTKHCjZmOFFKUEMxn-680rB05yQDePF1eCECK+mhVSIEWYjyd5L5lw8PN201"
"g02OSQh97ETtDAl4FI4xYinIBNlcxJzKKo-8X0wMpW1uDG3gukagVuFAiDIdl4imaFcV--wdbypuFuMQpKUZAEcytYHlnXp5UI-rm2WDmY5zD57HnUkKRxHSdfBncGJII3ZGt4BgQtOnJJhiKAnVXz"
"IVTP+QDYBh31QoGly7A8JpPWio0IA5iQaMlGryIaWJZWDH2BMzvQlxRBQ4JJ+L-93Q1zGR3SnNK4G0X0pWbboWlFRFFMLEICOBzhqxRR8Emmwg6v1JRkhaLVIiwl+GBICWQbR4FongH1cjPm2NtHbz"
"LuYDlWeKLgCUjZksaKxNjaF4D-+pf1pKMWTF0L7D-7LVK0js2XxJBaQYNq5K+2cU-ROlcgNpMG2XRLhWiuUdcJkgkBS2648Ki43gERib2H-979Hx8G4FxaKgwrxu8-z+4IpV9cjMFIwxwFhSJLXeIj"
"9BDXTkBbEjhy7CksBZaxdHbsltvOrplZFDLMfXZeLGliO3Z-z6TDwhnskBTxq2fKO2A53OMradMYy3z6hEsbn3xXiIRw0K3U6lcThYSeItQQQSbv77oaMHBwJOC1EqQP5uEHBfHO5UaGPCRA+Qoaty"
"WES0V06ULVQkjPyh072ng6PHkITAviBTgEkJIanwksICwB+6BIMyolLggYWX8shdZeng7BUCCr3rKQi5yPo6e0CNBp+xeBKWzgmuizzyowwuhPcEsda9fVxx0D6NBIS+T5uKQuHOQVgGc1-8P-9TzY"
"MNjrwBBZf8OVWLfIwTFc7btYt8VyR-JUhmWCI5NDJB67ywuLJY8cLhkoNR30gTMacP59RPQTFl1MgfJZWKgKryUsm78dDCobMgotQr3qQ2Hack7usumlWYg8mEdj7uFUI56IQHFHPkPodNw7LGKgZN"
"XGVNHLnXYGu1ia8G8lClFn-6+e9qtjDwQZKiNApFsR9rIbVeXrllkgHLwmqC56BdmrTnHC6xjt3BZIWRREQOSDqc1Phxpit4vhFV9KUsvRsqkLD55eseVjv0NW1QYN-B0U0qsInxGPMvyEdYVnk8i3"
"LSGhMYUjY1sUllO6GZHCkAqMDVcgeo3uqg5nlX74rgpagkXHcpG+5vxcHQCWdQh9DnJiXPPdXEo2g6GTWKSlDwoGGtbjUNQFOsG7L5shSQxwSAm6jCwLjhDMq6-qe7eYi3trKCRws0HSjjPu4piUN0"
"X-4Nx8T909gDriib3M0ntIwsENVDyENYkdBn0ZMrJ0yECwRNXZPpH5wplaMoqeACTFgnlX1e2lDkmGiHzLKaMBbRhKNTd9NuDLIlZ0jMhMPAVcutHegxCQtkYkPB0EvIESnDFpAOMIpLWLHUSiLrhA"
"ktfH5hTNkuq-AjBcmUZVKMoBZ4SLFYTgC7cTnE8ls08aU1iGqmEi-lxCzMAX1E2Rf-0iwmd7OPHbie7FUdle+AwsA0RLOjUy4186aKeCBE7PhNmAvwByetnseMg2y+pDGKVBBQGM7l0eAXTDxbUCtL"
"lJoueuvZSQbKmXEpCP3kKPXhzWGfNDWtCMgqZ-gzsDYTDTUYt9bZJAqZNARizgCZFufQIx4EuwX1zcWs4I3YJsBtSzCi2S3j4xI0fSSvymThQGEJktRXlLqflD1pC4jBNLgNEEsxYWKu5EDv9z7Lo0"
"QjUzBexE2XMy0rkN3fo90iioEezmVkfhGsiS-NXzOYSkGlL-ob4qOssJh+P2sBNw5BZyB8dGxGhOpEgPSzeAppZY0yelrni8HNSgswfkB57iVzD+PzFHEUdpz4Sn6wItJ0S6zsOWN3mPkQSeygLQFr"
"ZZ0j+Hlj5wtk8BeLIwJKQTzCZnLQCLaTXqV7DDzYqoOFIn-4UcEcT9IeOETUhk6YxAYKcbCNzJucHMpwZ78iqBzBnJqEYUzwC0weqTEIgYKSPRO+6cqYFFqbkV1kRPUkdnjJyWrJuvABw0VBk8gnaz"
"KYG8G481ceY5hhTGMt1zIpBODAwZE2hDBkZrwF7mZb-y-GlQ9mSdwh+hZxYWu06xQIs4gFIqywbgtQOhBQWgRlOJOLiklAUYbMtGueVaSq1KqVJJr9QgHi22SDPm2Yvcq7GOFnLZbIBZPaCAvEx8g8"
"z5+cJ2lQiko0HJuqqHi8A9Darsv06KNrVJWCCnhKHEjQ86dh02o0VwGg+vm7zgaYsmmqMQvoImT3mwSx+r838zEaojBQzK-Ou9PUwjnSbhk+sdh5J--ISUxYrzh89FwR2KQa2QcHH1j4abEPFcEfzv"
"ZFFllr1dCT5hjZaH2ziRW9kYVTnIxlXHNEHKxFDycpTKA6EPVZRnGk4yFVjJIiUpNTDAf2fHF6qd2rjeSH-S6RPcQo9AucQmLWyOBUHs9Z2Y9C4NcYuamAy20I09svmVTaPRpp9+vKdfwBU0R3jqtL"
"7q7JM2WPhGU3EQ1AI0NoEJA4Xz0pCBJT9-H82MQTURFQWzBhwf9XvSFQ27FWlATjfjoU3OKwOA8+ADVoLVea7cLG2aVvPCm7XOZKsvudUPDE4ouQfl5AJAdwNNGu4noAYxBUzY6A3thCwzb0gZqD6M"
"SPhnXscopxZZABzmtlNAFraqHKeT-9Xp46rcwzbYiNLWXtSlM3OpB8hLAwNJrZ0WI8U77HIAocj7ta-r1q+qAYya8OXnuMwwzHAdQ2vZwAmmsZa9aWkckC-0vtMz8CkyaSgRQ6CTFOeNCFYPcJ4L+r"
"l5Oec1AnAALj-6auKrjm2MtyZBp1t8+nzvhzWRBNCG8l8ZRwRHGvBr21M00Dop7MZuzjWH37ltcyoGDyX7c71rMFp5hLYX74GMCtTUdx7YkcrFDzacQ2yUWrlqQmkEsybU+8S93nUUQu4uDGmT-Jc3"
"ZGFl4+fodJZvQ-EGO1Cf+tbQHZUu9BBPY6CFDWZxbKQzNbIJB8Zv3z48txcE7vsBpDVi44uCiJwgfffNoVEKCz-Ix8jcnqla3H7jV1X4fH9XkYPrIjWsfPubcI+WA6mnZppimtypOuwgeNslWBTAP5"
"NMsG4kWYH8lrx65b8FMXwHK6mib1dDZSM8eI2x8sNqNbEhpSOcTDt8rkI+aTmWDcZBrsPBQBLcyaGDI6OAwmIZL-Q5gM+7WxtYC0ZxlYNa511Cd9FErpKeZx3-Zu+xaO7C0KQXC4F88-+FIsrQeRNv"
"QmcHcUj3WeK4pxypPjyLuwxlGpBetrlDRvBMfQSVqc25QiwlHR2cbZ0r-I5glqHnqrw3TLawHGatp9OdjVa79FDMpn2bKYFdy4lxKhtC34Kx0Aa6SKUCOa0sIySwUPmUzWKj58qsoQ0tsn0tJezSpG"
"fW+W9Xu0avJTHIgYilX5ECjkMzLl7YRwi2aCYLPKa4pampqQ05XvQ8YC2EyqZBQQqbehMr2LqJZbv4+qEDI+blyygrcyiOi5KydKsKoIwYcGOayk5v9JtQMaAaTlR9nLzdJIQ1ZuYPDs8FZ2eU-k9P"
"jZFwAUErjiScDwy-3fE0d4F6IVWGFx1wbU6dDW0h1WeyFFrjIEVD1hRFPLI4oneqV6PB4RDuMZ4Se1sXI5zsZprAUzZqDy0fBwGUOTpPbnIqKIzUsyysXXc7IqjTqubEaqe3TiH-tGZ6HbwZ8miBCD"
"WkL2MEMZJMNHCHsvOO+dx3CkAwBjlzHOC0RrxNQVhvgDAoJ-zap3oYkRRIyJxhaYDSBTtA6gLHhoCHbGTvd2pazfQzoSguLgx1EwaMHp3OUu5HzkvKo51FkRMK6I3ZchjNLFEAKoUrwg2Xf--+mPqx"
"jGBmv-S4EPHcjgN7B1m8F0sHCd+gvUsibXiJKCj0+vjVnIMojLPhGwHIf-qenbvOWoCQqjnwrsj8qbciiwF-gYDDR0BnIhuOR5uXQIBct3n3aajtZhedSwkKllhjjLrio+kiMvJebeIy-MQFxfeQFE"
"5dW5OPPKsLqKEr6H0SpryRiz6yYw8q79WUqC9XrXMUsBGrcH6tF4PcLNvnVIErem48OdBucvMcNUEinDenQz2qNUu3ZHgIRHP+GDM+Rpi7LgM6drh9kms21VoLMD-15eI8FHUhoWSuf-j99JkBBxHS"
"LxKT6OMCjm8zl4xIejRb0kMm1t4YpuIsqCrOlW1DdyzBJEX1PvKWzr2llFLO7ZxMd421fBvyOxQpg+Q85SZnLyY4wkkhgQnj8Ywf8mhmFHKAU2JlPryKK7TyA1IeS5xZ+BuLB-sX+dK3RxZHDp--wL"
"8I3CSwkFotcPuw4POe3CBAgNr9zAg93FkDDCfPf-Mz6ydt31Qua250hGp1qiiZUDsv+90XY8kvUb1lPGG0pNaiFhGxiQokR2307rdyi7K5+Up3wvOyN6R3WHbA7HaMkn0gt5QU6tqc9yu7gfL2piIR"
"R+1jLS0UAx2MZREEcxQSCRwDuE3xIPho3zlBCDYSBEAHH-o7hYFeZzHIDJVmfgV5eSt+UFx42ElYoXlUcJ7uAFJSmIrZd7NnaBHZYJJQwMNmMM8vZ+NfX7qmFw5-ZlRmeVE5KggDEtLj+ZzbPuk9LJ"
"Yeb9ANmeuFR0hhzUm1JZqwrwz+NX3e1phUsIuvdTrMNo7wtVtCDNGikl+vIQhhSyw52fwK-8HhgechvUVRIot5toDzph+Q6cZkOuMMCCQrYcgIMB2lWJW6mIxuaQ8wlSZbVPXzR35vocAqhMfy0wwV"
"LEL49zH0cRYxzW3lRKRlglagMBBvxULFrjscuPWoek+MFQb4yNiDGE2Y28h4ieAdpBHMrhcBZHNHMSdMND4kjDUzlpVLGzvJXNrYovESXLYzu2WSOSxKVwBIuWTPouM1JqReda9lay1zEk9H9FGdtl"
"aHbyWAi9eNVv9TzxbvTvGcEymA8x-8qA5VmOt9lSgsMTXtID2ZcZip9y7QYqm6biZiExZ3DZtRIwBHqPefLmK33OVzMJgaqS7xbEhNiIJJq4kOk43Pycl01BFE+Ozgnih7cAIa8OpSNaoR6xYxeSp+"
"HcjsDBbf86PCLDRmojs9UIoqK-N-aseUSRkRKfYtcrSS8nz-PxuxFdhvrTOREEClGKYV8jwTBQHYvbBNr7N9Kx3R+bOSmI4Yw2O8xm3XDPW3OahB0ZGpv5biOO9--6VxY4Ep+pWxhiyeUx7gWfPY+g"
"+vV1odn0klKYmE--bYQZNF8WIRhS6QMeSR5nLiu-1FQrGi4fOlpjy4a59Ty8RfBzXJSV7m6BF8LZM+IBBBuy-Fj+hQoRagM2TY5XSA0+SjfP84Ee5RlK9xdcC6xOCOxQModqYGQWAvvdOBxlZWcLK7"
"RZh-lOpkCRCWQOlWI4tzwnPFsJB-9-VQnFSvLQgz-kazTKT8eR1kQ0NhgCVgY9RGBQcawDYCWiGMsI8e4npQXHpjutOT8dd6OjwMbBYEd-XpO6QsmPEQ8iJyAKFlTyUobTJGcibKPsUsBLaeoyZCD4"
"aLTzYwuZeuszPPK36404yUXSRhV1c3tFYgzwJFNDgAFPLYdpvZ+EfUizRTNe0cSK4GhpkAJefK3sVD9bgXrGwzNUHwh9v-3PTS8F9KwvUyowjrlSnUioIXOW9WHlGrb-m1fct3ErfSkd+f+xEjKXil"
"lVkKWdu4OWJbgzkD1DtsECm7kIY1nhnLuK+X258HCEsXOVC+O+NQuHUZXD5h9djZ7xAJ8k7KgrkQGZYxD22r497KnPBL2IcXKjiBmXrGoczDOcDl6AL6F2gDSAwl-G4h6ekBdaIvfET9v-FmoMW85h"
"XpHmZzNFSS-We-+XXQNlbaGdmiudJzgxoGxtbScZxT59Y1ENJTBXzc5lE2jiNWcO4vvP8b6ECnxiFkAslGEO-sYZP6eSgR4UrT1Cx6zxxiP30MOjI+CUVoxKMcgZyX+r50Ff16yExBtPW5g3ZgIUZS"
"w7wPjPIJuN2-m2EW2P1P4NcR55mV6NuwpFS3MVbqJigsp08x4GKpBOIZcfznIXEVhRI1IhSslJfLjXPA8HX2WMktsMaTezvu3goQDmIQLSx0qjwHLSwmL-pQctmONilkY3HJQ1mKVfh5xooCu-86yA"
"+0dw2Np7wUQlMhBCx9-jYRggIDcqAbLYbG93G7cDgnYEOO6rIwvrfUh60jzk4TtvmdzuyESusNCD0iOAFZaVQ2W2cj+i47-D4U3qz40RK4HBKpCmPYh8g6aMhuo1PuLcfZvsX2TY-CLW0bMS8ONhFh"
"Owdv6g8DnklSG0hoyLmWFp+10snCfH4g6jltsdk-1OXzozAid7DeDsCLAvP8DkXG2DMey-lQt92Auf5ljT4iUSSRMFkojIvYUOYJBkszsoTMQ8kToeIx21NmxACM8Z-Bh5PX32XDhbAXvH0bhMPFGG"
"1E44NJEZ1CT5BEe0XgoZarb0KS8qXX86kgL+G74q0Mdp9wMWFBxe-PEAh0m+1mSbW8E6QvhsEvYzCWfpq3m8yYSnZEUE1ypgYymJJNvj9FJ-+VTmRomknfHJcP0IpvEc9TrbYnkhy8dlpTPpv-CqJh"
"9AFE9lbBv-Y6Z7GriTkdckuTwP-DluLNZcnll5YoHmxA28PXROquQEw8gQKy7KLGjLAZbjZ7QzfChlgBYtjKfJV8kNWx+xx7A3XZoajx4OMJ2uTyQOMP4Jp-F8fL2DVMHaU6H08wtEUNpW2gEYLsin"
"JSacJa4SSjocAYiYFMtSo0preJM1+GJVl2j1GTpD5h8K2YSUm0+euWSVL7M02eZHeHDUvsz06vL0XxN0zJh13-x94VmsqM364kEizwbWKnUK0lJIcoqGcvF60cJ2+Ys1wOhKyoPnr05e7PQQQH8Mjl"
"Fn0IyJKuVey05+qmhTRipF2ERTTO4jE0ZUi4dCEhZa0HKQy4xFrGmKEFDMAfDd+gKGf-LsLIFtsaoI0oCiSxeqe0ZCMbSyajk++AuCDD8-Yf-XpVwrDymf5JZjj9rudFKtBI7kTEmLkF3z+F1ocpe5"
"xc6n0Qa0Pf73jRZjONlxiSRQCJt6+EISAESh1-fxWWJ4KWOyg8I1XxDHGeU0+-SfKkKWcJx580gBw3VsFReqbIwm1EFSOCQZjPeWsovxobPxM9zcpQCM3g0HXJGjPuWckDlLmxE07SMVCvTkJbESFT"
"hRO-G87kIGN6+KRrwJgegXEac-PcJEWk5oIE5BZgF6vy7Y+lznLwfrGinDnV8VpH7CymsUPAFJDrqfNNJ9ZsuD7VNJVAGN5r35JQtCPEI-HAYKX3jEHWgjLBjEycQzb4-Xf7E9gsJDWIAYmoaOLyE5"
"OWgvQeLrtCwhOmZdDWRc4eEF75B4M+lxQLriw-U5Z9K7agooo1IiIqF4su094ivLTP4r7EdjdKOevcRAE8UC0dQSnMSKaRTw9BKkPufjShpySr3DCOxNqvZu9Vw8lMBT4WXSNJeX76qAZHS-CqDwJ-"
"gMEJc92ZexII5+9pGk2sU9RCi+GI3AZAk-J1W40gvFWgAL1f42O22OZbOC86EDIy9efJx8tC+Cir6I2g5pHjtIv8jpGcdsCBKzZ4GPorWC6HaxUpViJuzK8diwoilirrESx1Ai7GAxXdQOrlMqJJCT"
"IyjitX5PKt1O+mVH68zLjHGgoa4cV--NWAWYHBBzdE5PEFPhcTPdK2qdBcEzolXSnYDlUBeA4+a2gjAyEhmbeuDDMJ6Su4dcAc-uzXYoabS0USFAaDpYqAwSiN1sQUiV6AXkjWSuuJUhXT93KJeVIj"
"rfeQTHCpZI8UwgnZ+E16AGQoFWW9nVTbVm+FEsD-+BHPoKjmoFt2b4DWxpN3w+WbEVYGycSuEaGu9FHgOS3KyooupFqf484N1eox8he2KCt4cRqXZzJo6FbxRMck1DiHEee3uxb9Okj3bearSEfQWh"
"pN1sK9styHA4JQLpitqkbKOBo6hd84BkM1wuHymeHwNCQIeEf5aw0Y13roDMnbzk6Fyk1h1ABij8vBwgUWlYkIBfAsZKQ-pcyGhjnjXTbho1Cv4ozWcjFzKjHmEoKqweJFQpKZ9VvGkJg7T-70N17K"
"3+L44DlAfoYwTV9QDlgHAkmI8NB9Q9Xvk-9b78zj-0+ge4TkODbo6W-jA2Xz0bgpQLVfEhHTrroSw2LZar4LYBJhT2Uw5zS8ABfeVxcrg2ki09dSN4nkVMTNOeH5qtYqqox1euL5jfKFWYigVx4nno"
"8jYbcKkucd1sbi761AC-FUxKqXN9Q3kNF5H1oyOh6DfGrzoc2rOOcMHsyUtzZaEYt+A8G45YxX3GurZhQNyYKK7Dk-14dAkPvx9cMvBHBOY-4HJY5l+FKR5IDdR3gpUNoMsgrpceKvROoD30oFX0Ke"
"JzoMUlCVOxZ4KezsqxNWLHAl4732i3uFxCL8+ojGWaC3tpHi-Cy6Lk81NYiBSU8QTlKqijZgQt4A54zeWFLC251g0S4FTGI5ZwZiZ+5ymCwAVv70J4PruPPPsJSUgKKxxtSegCns3n928toKFjmVcb"
"pKonDI+l+QcMMmhBzGXuAHM27uiIzOJpKaEnORr4i8oR0VoVrDGpIvb4XfhocXr-DhfNUORHZJyMA9NOLSnm-T-AtrQ1nEUedcZqS6qzfTkCmcyXomOuS+XdPT2neJF5p8ArlFVgESBPO8Vj1xG0Bd"
"FWltuIFgmVrKgC3yxq8wPyIgyQooORifICAR3ZhJQvz5mUs6wbhMtIF4Uhyn+vjs+BtR5craWGDX72ojoZJiLYE8xnQAm-jYAV2VgQecCqzGAiOKPtgZQOzR3QPYUNdRScBWQberiWTbrPozy-o9IV"
"ko3NLeOPRbDmWOZgngo+afTpnMUQdbmO2ZYBVDihsRVh1rgbvY-8UDaN+DuSmaG16IL1YJgdwZXihnBNDzYzSvJEho-CjvJpW2Hrtaiaq9LXRPgkiLhy2tzGQdbwx87-GyXAzEDa76t5GeljdJBW9F"
"RUXPGkJ7lEMX+z04q6sNx-Lzh0eflvSM6cDHV0v1bCGu3WK-QofLpbSlAm19rcMCayooU1bYQz7kcgupUJkViV1g547OtuDokdw2fF699oVcuQHZWbjimGuL7U52hB8jOZZ9yPCR-EOE-SjrIxyRCM"
"pxnmwcngHsCxsAoN0oHZCiMsYWNjQQ8OgKSLkg29e1STDh5Y18813e+zswgeR0g9HQWnO4UFEIxX9ueAatuzwFsrn+rhYUrYyGqaysDVljDzaMRC32AEZSo6zwAKCyLLLA3TZz62cEXYKHyLPUvICr"
"06Sc5J2e6sOA35vyGIE6n-qZ9D+5wJnjBOHfGJDTOBLSok2RScg0cIMgokqDB34ETtsWOxGP6eaJLC7OwCgTUZjEnHrGTpXAvisyTz1tHiPUo5wqCsBUC7iyhCl6G0kCTmlT3M8AwUpGMZn97Au2T8"
"5ix3GykROQs7m9WysrdhyC2mgcsk0PXmNLtM0jgJ8StbIKMofsgjBjR4VNmO1upzN1cHQx+rBKojmLXEvv7tAHeTson7JVk+Ex6RyfwUkvSplK-KZxgpVew11xJxZoHhoG0+9y4oit8xPM8s4G644X"
"DsB1Xa2CJDGRjDmrOXlGFTTf8nTJVloFUutnqvpWBkZD4cfpuVlMJTI5Q7ssN2e39W0qYjw4WUYM-kbwoR0cPqLIxdHYJJqyB0QUqxMBiOrhXdrkNFuNHs7YJBYeJZu+Ji5rsz5YPlmZwGYp0NHaiL"
"yZ0CW0LXzliXhRh+myz6iv6K5nelYqLLeeRF5+E4wtDX6ri31cPGuv4+RwcM4ApudWJ653IGvV86KwUsdWDHOU8lrOneB4ltQI0rwbuIiAIwsj5DEwR8KVP0omBIvUa+lsozwwtH-1sjoNmuNgY49R"
"XOOo5sXq2XJrP+ddUS3R0BlPg--FtOpFG4Lrc83oOV85RYCF9cUkostdBsmTuBqdVkg2IqL5TznUAtaUeManoIBEWCT-v32egngNfpRD3zXWosn+-JbeqggQ0XJtKp9otrs1VJWLRCExSmNeJhZFNF"
"47D2XTGJOSi+IKaAk4sWsayVzWCuDLuYhGGPceom5d9VYHbINK8AWU0Wa3+CHGCdC5HYeHkG3c5DM44pRAcC9ijUDKste8K3RW087scX8DF8rvE0kQViQKr-M86JFVXhly7GH4Ry+2ZRVEXCe7j8OO"
"tABdhV+QOgQ5XaGzXpgdKLqeLqD2zjilbA7XBcWsxpG6qj+j-hS0u8-m4Ywi4gbkvu0Lh-RVokNQXY454SAYttTZKKGPZ4Xh1EwgadGFyS9QW1EdVQCq0bl-OmBi-P5CdizW+2LIt5qYwwQIbbR2sg"
"mGTwRq2ExEByCa-Rnl2uKB47MCOGmHA0sDjowS5qM2sqDIFMCgBJ+WDbUm-WpIyFsnsUIRB8FYt1Fbyr6+AdFywWML+U1WYs0JZ77tmYqHjIiao--n5LJNhNALdwMWAeb6b2Wx-5EE7KRkZJ-58wHK"
"igsYu--ysjYeD-qfdmv-14vIQ6rkATL-+nVV002BUn6eLCT15wB9tDZlHown-42SDEaCDmkZfMqH64GcST8BIHo2XVOspPRCLERYaAdfjFZL-s7Z4wT7CoUPUWuNVMulEEWlsiBTDCDeaGMUEosGcS"
"IwyfFnh6SeeXFcbVaKQeKZmIi6UOa2OaT+E4-PEfgUauO+AUNMfsAVBHdjKaaexYGLpOQnE27ySk1CEAHU0kwdVfVxl3UKv--UhhBps3G7MhbopnO1acrmTcEcnBHODeaRT-E1k1Fe2yIrIkOc4TdV"
"KyAU7mBORzBpKvI-YvIgoImKCDcwbFSsZ5DZ2jejTJj1H-6dMuiHFHpLD9jFyWJ5H3o--489PIIJuIipIYtqsIUhrmVeNeuhgYI9XiLH9n-9yS94Wto2Y04vTsAE1RQo9y6tmGvri7rXUmCYSU2BfH"
"v+Rauv4eqeKEM1lDCGEXUV7N0p08wK9SiogHAiCAlxiiiqHClHw56CPOkCrxz82VPJWU+dTzo8Bl2kJ3C7KC3RqwvuiFILG+KFiwBZ4QJw4AnKeeeypjLAg9YoBosQoghPKwmXMZyQQJQU8tFrhVqA"
"OlWeAwuQDxxUUArODtkuT3KrDDD23bQhuazV1yKGya8yJOSAMbIoqf-86rqgCyak5+pTPXFQxnH49rqVU0ywf-0oOhBNowA+1EKa8T8L7s1DDp7pIoQFM0jevWXSJtu5kk0WOmJ4bagjP+-UQWyDCC"
"JYMHw6QegLA3EGIpiN7UbPzl46gAsMfBvB3rWJCnpriGGvCiq9aTiCXqQa0o0NPlzComhMIVNNfFg1YSN2ACBvmSJck3TUTloxWryoItLoW2VcKvOFr4yFlJS65K4H2d5JRDxKkzgDcoE1JQwLldnB"
"hlhmh7LXHEAPFo8zAbgcDKNik2htDluCHhhNZf4I+yNowCqJTEc-p6aeMD8amsjcpfWGnTmFvjxw4E6FTIeJr5GYBqv--8ABRebpcqgZgMAeCRYKJfpJR8z-qz8OdQRxmCzzFxvfV-AnoYI61MgWbj"
"Zq1gnEMgkrOLGE47BJwpe3oF6OCacwoAoBBwPZtgocEEAhxFgbn2gia3C886PKiBIdz6xxE2v5xIUFmCVeMwGOq5MKBmGM40ACim8OPMn9BgizJ8CPbAszkp5OiJbo05nESVfaq2MCvVYOSdewOaAF"
"GFqjnugglBHLNDkoAedYJyMsgin6u1NZZMTmnwkNqiwo714CFMDVD6GA--2q8fVPnoJYESywjFM5R+NJ4zJsjfD6spFQUF-zsxGJWltOcbCn1fzIFpRCETc9j6WdtDKaKPwsDGN10NYn2LCV5v-ZRi"
"zU-+-mSZl3NEGGEcnOl+V+NGLpApHyyxWPdDfJHjKBvam8aUYZZaChO3tpdcKBbwVAE40iPq56DBExopEFkIHi5gRNYh5XBDUGYLSGxYMpOerKAGubKrk9eK52biSAhsGdRHaZKpEkbWi-HOiEI6NZ"
"YHV1EsmjGWKegabKllNq4h4X-8iSxOQgvhFmCIzCeswGOuk93UKlE5ZxFYI15IjZL18WcyUg3ZMA89RQwhzqw2juipoAuB2VSQrlH--agCeGP2GjzQdBN3AioEKjtrl1yICsYKCZmU4Cq72JZxWXLI"
"Hyho1pKvj5uoLqKIDL2sRmwM5RMad08qUxRFa-9qUP0ouKCW1kVLV-2vzLJ4Bz0fFH18WyF-YB4ps+j3qpPYXy+CIVrQTjxRDnADgfKMAUzMAxYjXAVdFUWvXxSWC4SebLHEuTOxmxbRmhkICgBShJ"
"JGro43b0ILLPmuigKBsiLcWlg5LLOtc6RDJxVNspxlSBq5rUYwuKc1umh2ZSQzOC671n-ndcHSaSYvst5z-7GTwj4k4lITBF9iuHSw8jdosYkiJxlGWlAmUYPqWVbHC1ktBB6hmEmFz8ob1Qyyg85C"
"wEmdB5bNsk9nZgL5VFXITfmaLZUXgYEq9z74RjkxaRiDuzZzyCKlEtTBw0sKiBoifONX4z4c9o-9WYMD4CYOusUcSf-p-iflRkwZySmcS1aqGAfALKcGkgY0gGruCj2wPA8IPhx1N0QAU-j2Ax-FG0"
"4OkBaldkgnxbINEZSOMDK6XGEDGDFFHcZJJhs0HXIYLNPuFo0MwebkAA1v-+1BqwBdS8zzCkkJgfjklbAS0V7hvkDZlskZO7mEif--6NDJYWaYfDJtYFYFprFcJuKaBzDQ0seRXECceuIURhbIns4M"
"NNFBB5aAT+Dy6besgCgRCI8NJnaJNvSrEEPut7oJ2WWiimI1rqKwdq+mi0p4sAATwGervKw4J3swJjDNkVDTRvm3csgwC6BpamIVJIaRL1LqHPCgyzR-3q4AWLSjhVjk85g-Q-MkKIwmewxoWzgAHq"
"l08EbS8CdC81tIc1ZW8kBXwWE4I1--9a7glRGtiFmXaqoGbRNs-5uSJxXKRGjYSUiQKEcCjfcvMTgY6wO-+QJlrq6y8iU0hpsFYvUWCjhtQMwMBHUBfTzOyJ3Y7YTcFKJJwlPyqLSQuFlU8WGR4N0J"
"67iMsN5O74Oq9MgdS+mBqASgp0xyvElaLokoTFYwJ+dHST+3wInHRDZ7FgPrWiYLJwQwPpTEK0j6CFNwoGjohNQQ4693hGR4XEWWc7bcONeO0Ga0mnPhInVqS1RtBg7Byv5mY1QS9ouiEwv4-EctBc"
"DEcH+XqQ4GQZL-xNEUIYhVmGH5uHjsD-i-am--rZziF76GIluJS29EgckgOQJKIZlX03Q2LoEK-15Gpa4itaAgeLJE4Y3ApV8U0kIdk2eW1dlA0xkRC3X1gYN+NsFHIKZwCKNgeOdKc2eDn2ZSo4Fn"
"BLPJQLMbJTwj87gckd7Hl86btHEx8ddYauNODNOcP0+hQU74DxXqbglFCukpkrIyf45hMQnASnzEttUyKI6D+LT-U3kNCSnBs7Uk8sJYZM1M9wH7N1SxlFCwnXuLcXJ9qj+D+D+tfIVrEp3xX5pXn+"
"dQ3xL0EEPLCsxgMUxmDy3Uqz7xMOR--c3NPjj4lrgREngT05RRyqgpSsDSmpRZh-7cKBIkr3xDb9YtmsH8P7cdWmcN52ok0PwcQx69tUzjgfNsOdcZkRjvk1aIPg+71fBAE0DJY8vszJhdWGjk1HY4"
"dY1BSI2VppisBVkcpvdUFoIW+Cqmc1GjAcViiLezasV7bpyRITR8eGOU9lRGlj+tG332MJRekeIh1EDOZx0OjL1YvetSGlCsOCS1hMsJviSq-Tn7wfBHP-PmM48jfVAcZ4r-8KTGYwR7OQlGKyeTxw"
"SzG4mG3RaKEPIiHcxgOrxBcQJXY+iMTE+UCA7tLA4-k+O4acrHTl6VtMtOWJ2Gb50cogJtXHjsneiyxCJhb6Jz4PDWn-X04lqPvcSslER3+v7B+pXFG150ke2x-zfsTxARSP5h6dT1Aia5DJNIRjUi"
"cVlqMmuymXJgf7m1hdMe-i8GBk1GJbMYaEOFpMzMHdOfk8JkqScL4AOKwp0HNwHI1FFWCVf3aCtkNLiK29xqRUyqdWsDAIHFQMHSTiQwGmmdhqxsCjXAUX9UqGw043wOFLloGJHbV0w6oh-lxRi4yG"
"SL3kSj200+xlxAFDVvonU40jbeMyU12eEyQCIHBMIbpYdvYXSMYyvrJSNwzi5Fm5RLGaeKrLx5CnGzUgt4PFjMZQRT6G5INiq6cxbtMN8OKDTSYufL3MadjgRvxg+PqaJElE1EfIhhNjHWmGi-5Usl"
"ZmnQKQqnMNlfQ-ByCGQ6YTCFwQp9WukmqAKFMzG1U8tdrPa4d4k-wocduGjpwJJnsLphw4dYnVc1RQO1CNaTLWYBtMWQRBPm1UUFM+SrlcJ69RI2WKasaGbKVDYImdAvgWpbl4fcYxtgr4pou4Mu3j"
"6BQTGWKDsItGTs+xhXdKj1YVZ5o3OC2yyQ75VGE12gmEWMXRVkKpaaQxxBrkSWSbfC0VIVhMUHEB1LOVpjoUrAFNK5dxSQSJZNCeKzuY0rW9FiqoeFJcTkWkw6ov500xE4igjOdehVv2pA9HRRGRRc"
"Xam8UWC5mgwMO2o6B0vx71JO8L3RyWzv+vpXJqIoMk6iH6657X4ldIXB7-8C2r08eyKWUJ3lAAh4UrSWgsiEF9TwwYmrK8coWTsTBiUt0CBjBJNkMWJcy2joDgp6AD2xMicYik4qddR2kPjv35CDsp"
"Lwsm1paQAzBKDH1x17hQOTqPZR0hGHF2eyc6BUAkS3BQY2ch4JXN8TL1tBA6m4feaUaxdsCVZiH20en9AMWWB6ctpvCi5CuVmc60yDTx2KZIcVgAdBC8CEiWxQEfOIKgbQVjz9ieR8sTjuZsLw9c60"
"LRBYLicXiQ8RE5LEQUENyVxLcu7X0kGgQOjigiqvcLWrBxc4Sr4UwfgjAT0MGSOTMJBMmf82YMBCqSkrM4LJN-Q-JxwdnVf72SPHxDIX2RJkjPNXYdVjmihp+dm0z-SrQfEFbQYSYF4GunJsg6OiUy"
"Zrj1Bd9IV3BJnUOXaQIuCVK6Kq2IWo-OsrHSSjerpzO1VNZETbe0BJQLXE1melvAaB8+wzHDqEir4aiyynOZjFwCNzESa8zd5ew5D46E6Ibtlko6ia5GrrFjKOgYpQZ1aIfig0PlRWMSUKg5hstWCw"
"mB0MnclQKSCuk8xozE8YQgFeyLMuRznTjHJAMcm1lpj7FBiHFMoVcKVvrTAehZuZmtNGtMwPTuQnY0PEHBqCAk5miX2gmQ9+-Ki3sQkXO-4G5ERqOIfrrBMc-W+L+NSJgWQ8nFYXWiopB4i2kxWSd1"
"5x9UKqsB5HQnkkmKruYKBqOhChD+eMPiBgRLPNFK37B-FYyU8Ishm42qBDKEETpkEkNkvdon9hlp7L6UDYAm+7AAh1WIM4dzmaC0hnjIoOun7kBFUjxfsH37e+PQTunWS---r2RjDns97I3gBemp6T"
"dKvkvjQO2nC7tRYbY7Slw1oWgcbFZwLdShYjjJ6GmLvakZ-CPVB9tC3BVnim2LiEN8LoPN6rqQWJNlcQ3GLKGfbSUw01AqdT5zHXHdxIufy6IdUGHB2MR9PQ011plByZib6jtEYtKrHz4gTTgkf5eG"
"WVAZxG0OKTkhfxfzpq4TbD+HgGkqIhiHqo7HCGimBGG4A03Kfy+FwAK5AZLjHE01CoA8aAtPdgKABXxUxwOFIMoLCSnfBKyPGuKE+4lkkw+nJeuS-+uw85kjeDyo9A0Z4gHIKKMCWkte1DKAbdyGth"
"DpSkHQUsbyh16qEOJW7nIsmeqLesGbQFgCf-B7P8RZXhQ-Q22srHABV2kKbkDVVkggX-ncUdwEMJb28qWgHWgUyuFxGhKTRp9GOK38MVJqT+Lt8X7WtPFII2-UjxOR4XCwxfZShjIm2GCusCDfs0YJ"
"5LR41-ZyI-EW0ZMVSsPn-kKgo40-OTvNrRyaRnMf-XjSmZpBzqi2kyuI-sffv+lJYhzdSDdhzhvPMtEDCI46EvnHpEdppU7oDMtVueZZIHcBAm1Up1xBejVXllNXctpV04DioqcfgFZqOQz2biSSZi"
"yBPAfmVB6RqWK2yY0FPOmwwFcZqlgqqEmtn--tdkXaRM6IorJ4tdCNlhhznBgJMnq9Jl9VMZz0KKI83LYxx467Zh9kPyFdJYC0hF7ucwWOIw+Oy1a-hLuX-8CAmsQh4cdPutRZ-o6nNHeBlAUFI0w8"
"Ny-3bHpMMVJsClwkqSszyazYVX4qCDVKxxrJah1QtidOmpanTRYeTb5DiITXYWgI6-+BN3SovdVauzKngQe7-kXJ7IRhPyFJzU+0b9-8Cj691FZk1ncXb4Y4ZReg4JuaSx1RMa5AUozOWkfj65PxU1"
"gtbFPxGpZE4gEBgypSSh6uouFl4AwSzVS4s1FDTsk9C320QYomVCyZ51WzLZrnGwR5CLHLH89dJdNhi1N6HVr6YBhyNJLKA+qiGHEAIykhTE2nAxmTiozlEtkImYtdBcxGFjKgcsqq5xwwJRdlrjQF"
"6shqgonKZQmwWzlobFjHrbREkkpMWSRAsxBM0FmpMBia-NvFs0gfK4SDr+ZsuGbUEkg0RLCY7GRI9e9Kp4DYf2TxahgdOb0BS0UD4-u8vfRvg7GgNr3gsopqMX+rmAogcs0GC00HQQ-D+5dHYoylCx"
"9q4oAoiOcGolkfoYZ1nglwdxeIceNDE7D5zEFqAekyOckISgc04R6krcjJK76+o8MmhmIpRJJ5thN5+wKkT4wAX2c8s08zEHuabPGH8EhZR0AQi99DDjJ5O-ggmJig01EIdM5lHmCKNdL4kmxwJfKv"
"o7unH79Vm9K2rKwgLVn4CGgGMRkiUn45BkqxzF3GitjraYMAgcwXKLRUiycBvJ4i8WQr+yZQMNHxNWyx7WWg14IDLGSEbodXPbCgpGB4cAzGo00G9Zn8iDBHFIire0sOr0TzMYaoj9WGXMkU-Jxb+h"
"LLG2UwP8WKYr8ZTV0BgIGeZ3fw74Q94peJDYNpOWqnOAaRiBlXFdnOiV8MltWwdcqMcpBXElGJA1bFLmMVHCRqqikdCim4Lcf3xYQuhAUxDh59w1-13oh5MacPToHEB39q1utw2kiUpmMFraIE7toZ"
"VslhJ9iku7bOAzCV+mdGFhEpI5kbLoz+-1bKY8ZMWifKnsNDeaJRkljoiClHhXknKPYR2QfNOLcZRtvqCOHqt0wXHQ4wyKongTMBfgyWBJPgwGQ8RDpsOWU5Ju0gMUlFZ-V7dI+YLF1pIm7Kew1WlE"
"n-HrnGGekoOM168zxRKWmHSTMjSGyfBh6kCnqf4Rphrn+njQ+KPQjJlFRMdJ6v5MsPKXVYaD9XjoBHhjGWZ-QAZVcyV+EMTy3R5o-TzZrhH0FTxCkkxzyqJhsSvm4ie4XbrksN0BZUoXXpigPixEpE"
"lGhgySYOo+PFTGdHqz2mbKTIaNtK1TQqr3UecgCZiGJMILfpp5N+CLXD2OntRCCcPB0cGuf27aU9tZywgg4w3RYOXHgp4WNwSZxUTs+SHZgdi6mk0FlpWwuABrHTcqalLWGGBQmYQU1LHQTj5eLhYZ"
"LLWtw01x2NAQQlBkdno5plALNYmuZ3RWkxav6eoYqkE84cT7LIlymObFZYg5mw+PlrgGchSuYyNEmHSf+F-7VKwjhFlwyQ+Ogcz87PJztVm21j0uKiAvYxXGUAUUrngGU7p7jKmz8SH86Df9AQyELq"
"lxwvlpwpRRx2AcPK-gyQRouhCx6gcjbxGENM9SDriSkIwLS+3pT2Lya0njmikKHI0BtSfCS+cw0J5IU4pX0R6Mo8iJozOL-AcIyrFM+5Wl4Yrg+QwHpmFVER1tUDox8RL4x9FYRpWcVI5XYA5yKhcC"
"2y0oqrqam5CMTTjV7RXoc8cy20UOIc28OIyqncHIAPGB8Er5GgjpMx3eTyMBRCLbghHy5reVVVrY8czIrlecFqndNhcyFooRJgM0vn4yCBJJcriUc5SsJQBmf5dWN3TJYwTJH2f-1ef+lWHOxFsZR-"
"4DjDRvyFVYCYkWtotlhOeBSHuc6-AGiUr3y45ZyR8sDkgA6E5Ye3XW3H8SUJOJ5ZzihdSl8F26sie5NC0kGdsxbRMvQDP8PPsdNLNaCU8fvRkLGgCeouITMIpIpdYHFhIRdkjAyKnHhhITg0kX--zo"
"1Zc7y8+kGXgK0mcBoKLFoJfTLDUMUsixnVmJu6mjMzcaCKwChqHK0gebtTwyN-9CbkgO6R4aZHVTZbqQ9sMnv6-HIXFToxNRgykjjcTLSwptx1E1J5iyyFPIwjNusTRCZVV9fS9mXsmxiopCM2wIoj"
"jkFJkwYZAbVRf68MUNU8pXSVIBIq7v51Y8LppeKrZeYeAue9JJF1INnJYjGbpWvs8S1G8aQ0niGEBbzUMbekA9aTywMi4qMrvWJCK30NxUAmnw4GNBJ3WTSQVAzgkn-UOfUw0ZrbF7aWDWxYyJgwiX"
"ykDrwYeInpBjvDWiNJEyok3IBynYwsl2mr1QULGX2zuoDyB3JGpCditVtnRCH3im6oryMjGULmQmqzGPBarFHxUxrhP9iLM0sUoCM6iH--Lk2949Vg4iOIvCbwMChYZQAeZoVBBQ7aV4-CSnkazLGj"
"yCmwWaSmzMiefsFE8oUq7FG7xCbFTAILR-BjOHikWYd6+AhBA2Arf5NsdfGsjhGWee1Q79-9LLfN3UQNWCEiKqloeMVWEEP1Lg4x8UZvAkXHs-D4JtsFjQheEIW1YYmWTKDoRRcR0KssIjWUVwcjmp"
"JeaD5dVY3QwMTh6YJV6OYqGL8z6Jc2eHLYCoGL94jrwVYqC1+VmLDBSyW+D0rXgVOZxqYr4bP8cUGwUJvdg05Dfx03BYbGY7cZEhOruOzwVDPaBbi6OYxGMoCTjHDqqm0QL07AdYoFY2pM1QGOi3T-"
"0cZ9r8cGOBKgbucfi5QUsji2aIR8Tq+zltJaUGgxgNZgJKoU6hwPVSbhY4STsHKpb+0PY6GxH1krYq8GZQYKNSQAasJot7-j1aVwEx-PRXaE8Ug9D82IwPCWgWIiyy+cgCBS8AFjEm-vs56SK3gLS-"
"Mh8uUC54QkapqU3M4iJtl0cVx6c8l0c5LSGimM4+YMjxTxYgo8wccNtntKmqKkudYZWjHAlzd0GGk4RHE2AEWFNqGqHXnJMMXBZgMVIwCYZNomn4DEkDACKy2dtJzktnRVNBGZTCdVQgEKQo0VEy3+"
"3HQdc21F0pMMsobp67ohH3qJYxH60slBk8MYk91IZ8TJJh+AMKKMdowjWAauDzoqMUF+zylAzCShigGYTAahyvXMT8HDZTNiZ0JYjcPskEweIrqFfIYdqwpF4uyETh6Gv-714HOOgnTUWAf64fk-k0"
"z3qsQJbV5+2lpXmZSIwkkgbzloT4Z39NHce3UCoYDkCxKsigJKbwRKOhMQYEYAcX1ZgFjMVDZrGro5pFVwxtII3h0c-nhBCdNfr4ilr0BuEa2asQcRDsZCbhTFlGDBkUNoJwcbhAIAZnFZbFtjUBn5"
"lQbAMMvWLOic-OpeZjkmEuHDGVIwl08JuNdQI4ppIWTsIiy1hfYDUFleIFQyO1CGkUYqloXLWQFXQTwVBPMgozSzRL-GuVDJwbWPd-x4ncAXFQkrkeAoshQoSSXhQrJIWA5OJlWj-BGpjJOYJyRFAb"
"IU6n5usFkKLG2P8eNKr1zrCZZxE6oNK-Wui1hqhBZ2Ti2kShcU1tEBbMpaCvCL+Ya6s5r2qM-skRZEknBC-HDFwqCdHYOEj8ueOymWOMhnUf-6Z4NuRBcIbz-MJCq80wy9x7t0-Bg8MEau9mljsBNg"
"GUOXnnDKKllT7wDSKcU3+A89anIOmRjSzjAoDY0fBY3NBvdFSwiuIPMNvM0yVSkZCVQQ8gMNcVmMQyRMyGapIB8WJl7YvnXa1YZRF1SxhUN4UakOA8lzsAVmkL6ng2w46GXOmWn4l5eag5yIzg4PPQ"
"WetUZiB9DN9A6oi8uJ1YdrRDay6SI7OkGcUkMtp0TEUfJIlFH-nTII9XEZS4cLbZvQ-Zh0nYTyVlLi304lrN4gVZ2Nj10B1Xnk+GrOpgiU2TEdQSWKtoADI7SyKBIwyWUKm+VlnwraQBgibfFuWUhi"
"KRnGGGyF2gBbkBkQdPGxYl41lj2g1RMYsoUr47hogkhFKNUQXn0gY6s1w9AmSQjLGww1rBArEcY+WjJQvcK4DPXFZRKbIWS0lWKxEJIxDKqKIzTbIZRPjlAgFqF0sGh4YpdKUUA+LYTCgS01-s5iQ2"
"BOU8bWVDKYwUC+ENinB5mAgnkhoJuVG4Z5FbsWUwgsZNTh45K6zbixtAWaXAYXJsnNOIRhJVRySM0gHRv9+TLK7CawmajofQN4v6cmFf3kI0qRQq+YQysCLIIXYGi0-oIfJWeR4Mu7FufPHsMgjkA4"
"JXHB0leDoABKL59JBKmE4rKIoQhEZMaaPWdYueo1zwjhbQl4W7m3yqcbkBFL9rpC9OCFPYCkkOoURCukhi7GKDWAQWKwkxdKANLKHRoB7dyRr4phIBs9CRmK5zFRVLNCTHig8FfQ1LpIqyRcYEQZai"
"kBjrQaLLP54po5ZrEcA+WWgxZV+jjng9JAYwRcRuUzAugiAYx3HRvI5PDTV4S5Rp0pnmICy5l6TUpQmQooxhM+n3s+jeL5aOeMZeMWyqoY6qQfAFzr5ot-mZ4UjiSldkoaqWfcxf1b1TvEx+Exvs9h"
"CH853H6UJJPYk7GSHjBGccal00GlZnvhkpJhEAc-gIm8eGGOmdTET0qBk4XUHATCh6UgNuiBpLHBCyjnLUT6-VW0x--i7k0mSNeMXY3TgHcKLFkgUtVGl4QGUanZwYMRZSbhtjSSQKppWP-+BugOD4"
"5p8pirgFWBVmgvNQxV6AwVxFDBPik3WBMY2cOj2cSOrosVitxJ4D-2695DxjRxMQw0XXwcIDNQwDljdx5vAQrCMPOslMkAWtyccSjpbMQVWJ0FBQVK1bfxoxNcNCjX8Dm-Pq8waVWEctq2gB1MBYiD"
"FapwFDl5f+DcLkQk0sksMZQ0eB+1EJjNxi2VKe5KaOXERJPVit-YWlp2Tt9t8uVJmWqfqlg4W+PBousZD1WOcy43Fdv2IIg4vorUQT4UUlKEoTUNaA06i1jD+GzIspgrHgTkc0aQQhWFIQv-KFGrqC"
"dFP1Ku2Bolc2Oin0vzmnFZmCli9reNStYKzpxpxz-DD4u2imXCXgqFjumvknd1XEYXPp8RQbixK1mM5jAUHAB-6kTNg4yin6WyQxCK9Irul0Tp0IFIaAI8K22HUJVibgh55-f71NSddMapMDRYTGWU"
"HWHWYaLeUUAacvLUQ7OErjqNHQM0R6JQB+UkbFYjAggHA-4HApI+kMyQOOS4wb+5+bWf0ukeUtdDpKk4vvhGUooQNw7uqOeG5KoJxqDMlacRbOZROBHH8bLWs0VvD-FYaKZM30k43FQeS2kCasMMsE"
"jC9kWHk4psWsYLAEyqFX0sc0ZWOZa2KCuORh4xooc7t-iPPmzuTgKqvJRXiY5pgANbX5UuRlJ7CkU2+7+QCsMY2ebKaIE9zh8JrtGs33FdCFlMxgr5fBYjRQbB0z-Dki0lJIxdP0UUolrGlW-T+gHu"
"hhGToC3maUnhJ+NtDqaWkV+x1rrBd1hNsa28RFYaWe-I3isVJxW0wEFU4R6G0cohwDKgqKkYRFDDO+kzJZO8oFON-xpmEFosHyxzdDNAm735Osie+LQEYfQHWDMwn468nm+JKicJ3H85-IgofCR1TP"
"Q26G2RCqqS-A6R7VQEU5fCWQbAjlU5bPpqDyESittpELkOXwjvUFSZhEniLJUdxZWmItPJAhRsF7nHDFY+IJSHg62An5pOlwU0ACa6Bmn0A9cR8AVCmoDG1V9yWxDwTSRaVUtgJDKigtFkgRzkIzNg"
"ZLPZpOXiMYjtrbJD5HDBZAOvOA9pTMobIy4DxryA80UqmbQcPz7AoFLGyuipXDnhc-DA46U3DcI2sMdZK9QZSlwCq2zKDE6TCj6eee5TPQeIwLh9ByJfEY9CcSso4PQ-1dEwzc4mKYTYJu0CUvzbEH"
"vFB1gChJiImcSlspKWCUJ3YIOswBJtkdws2qZjmCTLMSzLQeBaFJRHaArgjR1OVHl7jKOBTNVasqbLClEg9uJRMeMsjzMc4mJ+LHyZBuUIGAVQITTw1swSQ2NKEYhIerSTZR1SiugzlQS7TO5MqBDu"
"jViUfegAfx83q0DCA6RwUg9+GzW6qaj+9AbPSymCooIAiwRqaUNFWctIMAqMpmvDRBAE34NT4l5NKA0U1NjWCmqSY9qtdsDE0d5vgXEtSHuIiXCnHWlxKywqZ1K8W0uEE+Ivy9flgVBeLilekAlWUF"
"oq8rHN1kEGif+BUDj755eUkYJ7ADL-MjRHCZ6KYaMxCTm9UPMNsMkPkZYEF8EwoEFyATv1arkCZ7aQhoJj5wAKDRh-PHoaP3ZxNDWxxkHLYRU63ipGcf2-PDh9A2M0taeeTePTRRBpz17ZFxBl-goM"
"O6HOqY6XeV0FKhVCkqX7o4SkkEPG0rirJkE+VKPvGEYyjypGMnOKlJwqsF4acKjOKRWKyWvICoypi80HVUzoJC6RWhESaSJ8RJwAYgk62z10hACTWQvFaxHTV5cEsK3gh9E9np2zrpprloYGysEQSd"
"eGbXbs30VWGGJnEpU+Y1E5dHAETWNZqgYSFC+O4foGrS--3+QYIUBLZIM9PYhHP-QgRE4OaQHOqkSoUTf02U8WXiZIck80paRG10xpOvUcotVTVQsE0MkoTPLg5VWhGJ342CA5R0WEKq1QjkkglBD1"
"S40phBw3C8rFr1NutkoBgcPuBuSxqGJBDYrXNo9+DRNkLNPPIohjVTZYxjAwW9WT59YLwskG+KJUi1kYgt5dSCLcpCBjNRazZCbk0kzBCoAnMdSEoyi101KH0wbEtMnmjopi9gYzkbQYs+DsRu4Arv"
"C4ygiNDDLFxpwT87lc9IXw3ksajFYgxrtaQEahOMGZa4Nw9dj4GvbRd1CTg2PhjWgbH4h6aJRtUAHUf-E0ZBrAQmm01FMZBDM-SjStIklWXXlYRszJfgoy6eP40c01Hjp7aDcSrFllAvwhaoZVgghi"
"5yQESW8GykNBcv35iSiJyYVoLi-QMVhIWbi4R1CFF0oehblK4g8SjWMGylfrPS9AOiQ41HFT0htDDdwMCSr2ymqBp5w-PEhg5DL1z9CiD5GYpvkry+U3lBAQCyUXWI8dAeUpYD4ofZ10ZSDMUlGZKg"
"rLwZ4a65Cf0xLXx1L+emATRsjI9fkopUGZEb49VAMcuBeqhgm8gQaPt7XFSWAAd404cLlJysy4obdkSjzFOAMT2FzJoK5uGuEiWjiizuEEWFmguL8ZCFr--R8e4Szw7nk2s8buPcz-06QdQKrJhy-v"
"8xIQGYdEIKQRu1k8V88h3D3M+9EKVcPvgrxWUXlKGdSGUEIAtn0xufqxlI83EdZUlAtWFXR4OmsVQYgUeCHisOwgP2K9HaFGuF5W19IYR0IltgHEVSzSxgqdU6KSjJwvOCRXTyz43XwUT+JJELeKx3"
"2RC8MiI6WyTRcEv7gUF2iWA5hVnRoiuwDRoqzFpKTSnoLy6byXrKsVI8BVrkUMniODoXCQAmW7oNhvA4Y7ThGxjELVC3xdrDUm+F8xSsSuAwFphyTc2HINMAUNW5u95Ni6III5JI280eHqhumRr45O"
"6RZCL-zKRVKViaclto7wTOX+pOluyyRWG9ifzyolxDeumljmHlt1tvDG3iOlOoqEEX4JdDPZZILxsRNHTVtH4Qk2z-hzUcgzE1rLiUoTihkwVAa+OQwyGulLR+lvqDR38DCUDTTVmD7pdN84NJoSjK"
"F6ctjo91HvZ5xxjeyfGe8hsNS5EwZGvo69RJviOnrpZBCDLYS6KSeEFxVleSXhlGJv8BpuE1MHGYrVV0VABWYKzGywON2MwYhhj8lX97uHK404YnrN0ngJEqVlWdg9YAeL1NY48hhOkivp3mEttEZH"
"lCgWBEvphw1H04Tq4Z1VcAkWV4XZ3Egq0FnDQZSENF6--dgkFa82ewIUzPPBv1-xc56+GkJ+arZxLCQDGs4IxWJd68rFXnBhWIcwj4dEthpqCFqVhjMmlM8OnDnlD0QDjQ0k6uI6UfxlOkQ88a3shy"
"OGmKkagjm1iGNmUamJ7aQa0NUoTtjGpGTrKpvERbUtbwEiFNTkcmS3RxXnhIzT8TDiQ99LY2UZekydYUrEQ2ypKB1P-EiaBOqpuUqNGvnrbbRACgwzDnoYqhoJRllgMLH3OKRqtRzelq-G9InmDlLG"
"wyP+HSrHAsvJDaASajvG6m+1nvo7skEHFQVlVO7CQWHptQYUQVDN1JXwYENQZYCgx8m+tggXUPRZg3CjVWN-uc4cOZht6Q5skOyEeL+NPUbQwCgKU9SFZ+VmMgUmklCLJvvEArmIrVNXVtVVIVhpxK"
"DisPiB2iSb4FWPCEnnRRxhol1wrjrFgPYIHUR6+aiJg1jiJVa+YwS0ai3S5uY7k6m74tS6RuqR6BJFnU8jfwCecOS33TO6nRniAYkNsYwiNAwtToqjpCEoxyx2MdYJ8ByaeljBOOnssei78hqt47wI"
"zHbKAdVAMxhkiCfqXEHLZItxHNy9l-A9QLPLEjXDORD04NMQOgGNOpkinv9TAUHNQnmCIoxZWGstYV5IFR4PNO01HRVImpzQiSxg1Tj+tlDQHy99q0EtWkEi6--zY5ho2xjaUnWHckMufgUBzaY6bz"
"GdMbZkeQx0kyfBlsLhKLrkU7CUrYQJjIbKMG0FUDnHDiKOwKD6DJEZMd6Eve4ikeY4-OScRGShq90EnwBxEHREhWjfs1dXh4jgATW3IxLbrCzugrQkUKRe5GCoy9X4FMamADPlhqLslwiD1qu1KrGl"
"yyYfATXcyopJoqARXCXPZw2yC0mgzCavYuqTSGx4HCIn1xDGC8QepFxOAs0HGQCqbp2DvbBPQBKPc3ZGUO1U5Zl61ZXZFEY7PTrMB5A5VJL5hbW2CjXayEwrok0JTWBoZkh3OKIR0Y+H4WUFh9gdsM"
"6vKG2GGkMj-F+rlM-NBoKKsrH0xGn+LePQ2Sj30WKQRW3YEtYwri6loMiPME6wFi+mlRyNhrA4XZSCGK0PAFIia6NGgiFUr9WFpJ64LBL1xSNj6geay06H7RlnZgeSY005ocizLRwprz-AqoL3BqjP"
"SJjEFFkbIAyloQzLqUh3AqsvqreMSqPErpsXKuLvBFvgEckK-uxctebRnDR-hW2WuCsRxA+7mKTIW2awZzCYTdRCgwyVQ9iKFjIebeMGyVu5yOUgHwtS4cw8pDyz9s1kAUJCyTTq8-ETXPQXQSWpO3"
"kFiqVWe23bqQwGCGQLrHiG+YSVTigd4+6H6CGy7TBoB+j8EPMcP-n4+OSGjXAOq4VwjOz+bRkT5KDiMqJjlBbEbqsxBsmFlKhn5gLEPuXvoBoKddkePEtEGC4k0PmiLYhMEkUXwdRQQVMwtltFNtoX"
"dGtWu8TMRwSAiqQ1akq-+dua+T3UA0p5+ukvFD6ssJRm+AguNKvny+ZnSkdEDE9E2deCSQi-elo1KBH41wL+ecXRqEPXXFXntoaHLCJBSNkukOXbusunGtCNMFbLLZeAfQxDOCY+E6+AOpE1mpntjR"
"MrrxengyE-gK3BVAzf4gBtrWWBdzjbac4I92jFSkxw41lRQ7lRZcxBVhgHSa8QhvJBljhM7iWj9LKMZahNKFeeXks7-oVzSlUGOuvsQL5wbV-QiYqXyxec5FICaBLwjcAZCNmWlNSeQP1j7a96duLI"
"DsAVkujBQbQvJi0GagvwCiIxPPnmzrIQyIHLX6oMyeSsFl6KIDnU0U8Ql24XT1YltPNttLmDPwig8KLgSeGhtgSNGNS0tTU8spIdw+ptIxiBOPUH0cGqyuWpvlBlg-rLrGU3ZTh174sHguICXHBOKc"
"dPYhVCmymKjpiMbUWGgJOoITMBG6DLQjCVh4zg9MyOCURNUfpmMUQV-9K8KYaFJBuNxOSrMsa5qUtQeWadJhTobjgaQhPRUE702HJo5BsUgNRK3biMPUTjaVaZBFmAiKh-xJKaIvmXNEMVXa7yMT8K"
"QDQUIbguZwdUaT6rZTsgQTvz2Ew3nD9IW0vnRicTI94FXAwwoZn4iPgFh6DwCxtP41xWQmAbZAjVS8AbDOtTWUeAyMobgLakAAIaS-9jCzvINmopEsE+uFA6YagYDHweiCCAqJOWwkACQeGDB9VMRz"
"XQpUv0oIDi668+MgtATjgKyO22YJyeQbHHgei7BBLx7KkwkAkOY6YsI5e+pHTuupKNJe3GAmjTMuk8K6fVhR9C55FWamISkyC5JqrN8H8HV1Flok3cZFqM0WAQSaNzLE5hhXOkWZJ5XIoYZkGyl5Q2"
"piggqoLnosJELdI8fTP8rlIxlIPNAy0hPQRcj8uAGX2KaSGLLxBpbcPMQaioli4tHXohyVJh+hClDp3DHAwZVMBcq1NxIh5PjjkBlefbPIbRSG8bT1rASRtgJotHZUQKZZxGenSMIdytni6hw2ss3L"
"30QNfIgHIdoOitaDPGQ1OAiproo2KIvOwIW0fq28ObCIbk0U6zAahcBoIKwkJAXkXZO+WhNJ4xln-C319mhpFVgu0xVVZO2kKHxMlPq8+Ywy+MEQoRfkDAgTiD9ExSGJiBohsAH3Ee4X7-M3SbvsRu"
"MExaYawsKVaIXg2EdXQ0FDim479WkkKjgCKKvNMROgXdBr22HQ2CA3g-1KwUPsrPCTk4jzQ7838KC-sQlw6gD7qKJD7hUohjwyloqhV1hMMrw+qgplVFQCyU5lGeA1MUfpg+AF3hJZn9GWsJi6tMEI"
"lLEwN4Ixl4qDmsoJdsF18tNaaPt0trMNGqikaK9UofJoss7lG2A4esokIdbY2UtZYfZTWAxCCIncWVLnQjW3k0XmKKkwnGiZ7Ed4YM0ZgjVRk9juofcTQqqrDRxGCx3DXTKIJxBq6hhkvJ6uOuBgsO"
"tZdLNYcwCNHV5byZ0ZDVRVaMwSNJRd-l9dVPpzhByGSmJrUMYowhNAGVAJE8bDRI7b5CAqNoX5PB4sAkqhtJt4nRkUiBda-2pADE7Jt3mq2Afjgva-E0ELPSg3NSZ4QsPL6LAZxUtewCmm5qAiwV73"
"bg-OFKIdgtjSBAezORF4AlM7sWkRqdPJa11KVjIMSyLC0pkjUjwMtTXhNBBW0+KuReLg4bBBG036l289AcU1g0pDzQXCKUCSHHHjsdHDJEoYgNsCdHdG8jyYgdVup7aayKm4yegrZ8FTZHAoroqbjO"
"Ihru1TVVlVtx19Hwjy4h5Je6KCcqY3s90wRQtS1TVdGGECx3IpZ6dcKIgviidkJDQm-xtkUggfHETcdgsdjF5mUAJxirLSsQ7ePznAnkktxUr5nC0WQk5SS1GHP-J3tAfRdz-Hx7gBmMLlKDhmfEC9"
"T8SaLXV5f44EEHRR9ICkNAwCOVBiG8gWUFsiSJ5U8s4pljFZVkOwfOlMM2Pi48Iz3vQv19JNQyRTKL4JkcPWcRW0GQlFD4Qw3pfnd-g6mU4xg22WMYbsl3Eni7ARbAazDIIi6wWnHFIRANihRzNAgs"
"7w4iDXyZq9nBHxGGz6i-urigeWRTi+jTVAeQxQ9tmehgr7KPSTjBRDFBIR8IUwQmU0IazWlkigjR-tff+MMJh9NA7UniDts0vXpYmqn6wR5PK8BDME3ALTEplrqqlRYiZxYdJDEDt2Mi00-IKrLbJ4"
"3NzEcxwE5WY+h17HFTCqj-sTchEYSMoNhUOfFALf4HTG8Vxi-LAhMME7nQdJksgyAqUquS8EWkQdjagMOuLdwAyEM2OuOnyGHeMGR3NkE2j178QmcMCaMQUTOEQ6hL8mB6J8jqDUFmYnA-O7G1McFA"
"NKeTHy3lhuRbBAbzRPO2ggdJpH2VYLC6iHxhbFPB88HwOqXr36HK6J97SiyieBoD2Alco2c-kwOMD37CYWWLaKwkkNNmsIyiqZ8AjhjzLmbUNO02IAME9nwtTN2HmDJhoPTzj3BGmg2yhNMVqg-hcT"
"gpC6bdhSQ7jUFKSzVoGPHnx1RSNk8VpXlSESXEUgr69NUUGQAYTKhPf6HDEW2X-j4kxhlTDZYy6heAN2fxKIpJOjNlViJBBN+KYXGAeqX6bHtfFCeEHdvskJ5OgwSasx6tgb8+0FVxw4EDwWz8D0pY"
"ZVLIa4Ew1OyfY4JQr1r7hkGqcKrSN8eY5GhmT+MpGtOXJZb2B3p5Y0ii8M0QFoCSoHyEVeIiQ7KMqi0qpxTjwkGvCxGfxR75K+yTm0mJ7aYw8u2fdqoSQx9MfH4PEltRDHz6DAYLpZTNFSku+aix5z"
"AosE4FIGprIyCaI8rQNZYljNjgNYFG6pCmp2hHibvRRlgA4qlULssmirMWe1gUWXmJJg9tsGJE4BhJYpM-kRE8oyhq4lyVHT5wHGYX+PmZq6xRTFaTNCekh6n4F0UstNR4zhw7yWgdE-LZocLkY-A7"
"L0RrHUtz3p6BnI7nCGIR0ycvo7bGIiRxXJSERifDinDAjOEwbq5NHApx6Eg7bAQgTIOoZXjcLU3uDGOpBthLxJz1hhmJDkHtg081BJIDIwQA1TQCBjuj11WBKodp7qBdx6zF4SC+MusoBpthaZCMxD"
"rkerE6DpH8pyTC-UwVdFNTajISQiKVTENGg4xVdmKG055A7w9yaQ4KEskcFF3QDASOMpg-z89RaobDLeBwOyvt4w5KMbrOufX2RCohZNccnHEA7jKMjeyVNAZ7NSNXAZhdnmF1fhnuL6hkwz-8iBos"
"NHDeclsdQcR4mV92mKcMIUZDF1MwmLeOLS1o4O2JY9nOqG20jp-jR45pB6h1GactDhdHODSDoTAmIiE5f60HJNJiOeKKyLfFUSrgcRX0kwqXmnFAckat5-g1bGQFNPZ1K0+6FL6RWGDYhcSvjeqU2V"
"HMTkQMV7QlAJkGAS5c6z+RGlMLBT3vBmkG7UxNYyyQxmPEGEmVVzGkB3b8hjraIaLMpaOJJUisix6SO1Y+ZTQj5RPwIuhcuBQJJgcgUxW9niytZOBJqzcJvB3d9jKgD440KWaau6xWlDhQ8MgeKK57"
"iMTNrVDJTsIJvhRBJ1HBNdIr4GZZHIi3-bti2ayy7aY7XLeYo7f36pDx2ib5jAkEEYG4jBXUMsew4rXbbzSeWMy-wIKDAu90aeDJ5IkwdQaEG88-CCpyl68EQdX05qJSsevliYFvYzK2UgJDoLDuip"
"6Og8Kzg4ps2EI50z7wIcVkoUPdIBJMLKPk17L0FV4g1BaFFw2MwC3kbJ65QHLG2A+IzFsQ5otMVH1AeO1oHHAIgzDc8Qm+lxmY2k-j5Kw5qHHaZTJRJ-oZQCH1uCxkc6kUu0-2o6hnAFwzwUmnjWnT"
"+YhQ4ToirIpicLvLyM33oqrCoIKC2jUymSgEwaSZTHBgAqb+rnDklyw3lcOuJ-J5phxFnSYHQ3gO1xf-lQIJnWAuClIqV0Cf+L+Dgu3mNcScCki+WOfXRMxjoh3cpgvEeoDVgip5JizoS1msiJWSlz"
"c29bwwLEFlTzBZPlXlFZVVRNFb6fGVHgmtigqVwAsvh2z52zhE6vAjl0k2EOr3ntlWEwAAmAYNIXvQIWhV4EbKMrprJVEZrny5v0YZC7Ku9TTSnxGMxTOlWQcxz15JeDzNAobeBUdM2zuDhGk8CC3V"
"d6a0UyQEeBuhCWvE6n7easlEes3PxOUmf7OnDYVmi-yMCqWZkhpmXDJx0hpcLqMgahPhKx-UPtFORc9OYMqBcRiGS4lFF4bHwEZDawf+3zI2FzUggtt68vYvjKKUzP-x7ZEqzVxiNFiJPMH+7+Hjk6"
"vDS0o7RJJJvB1zrNNDMLG2M53VxYmq+nBiZA8maZChjAqWpwqhjDJnPr4KIucHXC4S2nMU8tkaPOZhylA5HNCGQskIsNDwFGzxt-Eeqhm2X-wNnhPxzgJbE2O5BCahYqKp4fjQlFjlOFXxWU3FQQn9"
"LYN1pF9kbKc7DUMn84kurL55BDd3HzCFOubeWhqtC7ksMA5dtYfgmgHEBOPrFnpVWNWXN5wS6cWouC8j96FnwueW3IInEzAqsUxBbgEL5B1ejxlg7xXw0kheSVZkmZXCSZtAUCQ6rmYaFkP2KgTITz"
"H09TDDAkhVaDKsIFXcF4Dp-7OdhEvEHDmE1ADXQvB+9PLQ7QNERRrJPDkD8MXQWi+XgoSO5QPJTmByBSPDQCC+lltkME7MWNdSDRKeUA7HGgB2UzERtF9I9DSFIHR5bH6aGpGJ81CQcTrTU3hZ7zWA"
"a8orc34BeMuDbCMygay0kyDrKGJQI7IBF7xcEzCAMl4uuo1KWSr6xB2nQORM6SES3GYiU-f-r2gCF-7Gu0wad04i4xglrCW3yUdRaQKHUUxony47aogtcxSmP+z7NNOETdMxIDLA5ERWrycU76qVUC"
"vG5d5tHER2SKiwFFfXkCbPF8mKUwQmSsTcXiOLMTEZQGsTodYmp9ZbZDYhl-D+AVPcj--AiZp3wwOsnoaP8sbxfrxz8jqE1oqAnngPaJLrEUkfagBsZ3Q7AJIkwLWTUFnGE9iI4mFxuqoo2m5VDYmG"
"0-PqHVNQOFVO+nBRakTNUUiR3zrdxoCKjxZE3e4cx7CWZ5-7tDNfFACFoLHoJgxIFwgzcT-WzFEm00XrneI0gNU5xc9OsQaDM1CjxFZukBlYywXjMxSa3+LaRgezCayDpwLzJYKmn1lt81ENMISgYC"
"An2nNjdihKSwOPHquD09QGMjkDoRjkuCr0TqCK5oaTR8PlYiAlqLjKY442CZtRvUUT15A88UOImAtYzNxAZ1hGVXejhcBlp6q4kfO6-EO5rA--0Kd5GQkZrH0kV0ynO+-PGP4eMFVTcLIKAfEIcZYL"
"1NeiEGPcJOmVV-NDHAEjWDJiLskiP6XRGFRaVgWbZxkbGqqls9CXFfAG1zacCFDMnOYyWxCgdXSJsN4GV07n3uOaO7cC69tJS94ZQcXzCaYqXRYCF9uJgiMw44Q5Ad86mBnRha12GYaWaUfQYrGFsB"
"ISGu+KopTD-gRZgHayWsZzNqs0WeOS7q68kAZSBIwGD4k4XTVJt9HEqFz-zfF8Gu+i9eUQ7oAqn80oZHs8OyRssv7-E5au4+g9QKQTGQOOqkmqsgggK8rnl3RWrCpNQhzHAp2-iAYi8A0laqP4ngEc"
"FT-97VvGmGiLpVjBXCPdT8KkOitclqs3AolZk17nGUBiJ24j+B3Xmq+wPTdbELBS+yhK5EwGkMn6OaLHZo2VPRWDm215CQUcuHW0OamKQQIDS8Y2ih8AMKqY3b6vg7sdz8s284WvUeeBNrAqzbSSDS"
"Xc43YFOFAvKTHJ9IZ0k1rqwPs5SVWx57O4pD8RiM8hlMRHUXy2iH2-Rgq5RFyGMh6cQUsLRUPVWH0BgdYQUwRT4ULoW0Ptu0mKR2B0fAo0FJF1kq8CMjtFm9r+toF2wKxRzxN3dXW4beW2jRVwEdJY"
"dPGN2pQVLPICtwEKFqX08iyGmtceDVCII9aZs1g96ecYyV-4NFWJ3TvBTUNmM95uj92cFkYSIlq2z4gbJkKc-pCa2xaKbTkCcAUxOHAY2sv9oegMCslTPFvXapd49uAcT2L6ckKgMhLWR7EXaA-jBQ"
"FtGyzSIr2CiOhzmZSfn78VFqmyGjHwXuDUDLH0NXsl2KEBpPmy2dIQkJIFMYJjsY+uCOvbSfjRJbD1F59lhsQHTQyyi8JQV3oTp4IQk4bsjETAwtdWZwAuvPxnGNlxYcHoNAblWlreMJxRdkmPc0aw"
"ENYRekIbDL4ydBGxgPko0VDdHewmg2BzyUEOGZLCIoMaQmxS6UuoqQvxWpZT6t8tziJXjVhZzBOdhlwcbj7QTgJn-PhYjCQwWsktsz30rX+3eI5juD8gfQyyAl45dMWkk7s6bGY7sC+aIV9ApaEhma"
"SNIkHEHOLliaMXz58bHX2d6eYiICuptUWjoFVgLQNJU1nmJpofwLrZNRGLT4PCyf3qJ8PBkY6ihQk26IxkmLwSpWGFUqKJ6fdogQEQIPMkC0AiD5rpNSG8LH6TIRxj0aONzTKwgJWqYIM1PVOjv4-D"
"Bp0TYXQl9OyLh70aYoNP6oIiE4iABQ29C3VXRMIbhoZIRvPImAhlHcAJOUXjQ4EXowFalvOAu1KWk3XVsSNk-tl6dobwyQyyMQFQarW0iaNLJglZPZcLwWKItIlSLR6+62p8AerqWMwLOSOTRUrl-2"
"FeckmGRQ2MO13ezfq-uPQ0vf8MrDgJig0o+spk0AFJLMOx4SVCOeZVGnoM4eALQwFpyqROIzAjEyVSoiyo4djipSombyA0Dg6iw4DJgRVn5rxXjx1XchTIVfR4cwyfX+chqxjsLjirAnn5uRw52L8N"
"fDnIQ6QVZe0VBjUyVAVIxGdKcsOjLqNEGAgbuOrEyG+27ExcFtyhNBcMK7ZaMmKF7hq5SQWdd8pSQEW2XCdk41z8IDtsxnmc2miWhFz0OrmQ8VY1a0AGKVV3RMCEwU1EwJzbSpr4Gh67jHg7JJ9Uss"
"MQJDOfF5EeQrq07QY2OF3EsUJxQlSz0os0OZPpZhMcuckZnSDJW3d9PN3FnxFCs9UB93LIELQv0uYUg4RDZ82pmjswqvkvh7Cam+2Gs3rINjS4JPqdu+QG0J00vtibXDSXkFN5DlHM2-EdICwZlhxu"
"8XdNC8acfQ3EWDIl5WEWJZUpkPPaOEyGNQ4Nb0J8CD269DGpFhQePZ9JEytzMB4LTG1OfWgnbNVMFZnhKjXY0oDxTjpktRVVRlYkUGt41aoO7oK3Av+c9StlvLHagmbhtNnNVDUnaqKxQWznOBNX1d"
"pALPWUsLFewg22MySCkAWzmF3n+Vm6LmCmUwJhJ1U1hljV1C2hnXe7N+Rjr0ap9gPwEt+BxP-C3AGV7joAaFwpzEbC3hjD5gaJBc9j8txunjt8TSrOD5XGpIoRG1+t5Oem8CqrGu--K1E4PnucnL7s"
"Bab-1--1-+7NDg8N9BWD5miw1tcG+hkaf7v9P6S8qihNGH9atGeB0FV2RTKOlkDRSJ3LwwA1F0ZhkN7XbEeePU1PGiIPCXHGWuYzFfScRzDzL8Ui1o3JK2teRm0jLdCnV3SUXsG8-bR2GSoRkHYTyE"
"SUaP20Upmq4ggg-U0VrZnvTenbwHkDt0p0WE3Bbtqqo8zUZyashW2Pt9eVzWAyhGvafKCWArjB+oIDp-Bk4S-uOQBtU7Z1yh6SOQaAPJILjIo1mUgepc6IiLH-A8LpDTdv7ielkc9MWzkHYIdjmiOq"
"jv4ffl-Cy8XoIOO3vA7nO2zeImLnL6WS5NSPEsNP-AjbKJeZyIgsobUfg-8b-zILHCn05EVzGi1Gk5peGXRnie9mpKkyjowe-3ZXSUAw13SgKEkiMs7GTYOXykiHJ4qwi913MVgFHFgBcmOgLOb6a2"
"v5-5S2LlKIxkSb7DZPfmqRc2puUbE9jy2QO-wugiO0HKF14+gF5iwJpR0oJQbIenX9mZsYW25L1Ye2+kW1y2UR5oIOyLrjWmcVKKLqCZXRxmyKTRuhnvPcHb5DIJKQG4btS-+3wbAw2DiEY3BDqwVZ"
"0gtW3sGNMh1VWss9FBhzH4fkZjIDkuO5wK7sBDworShtzdBLJX-Y48hzvyfC4zEkr-Y4-K3jSQC0Po9eQmf+5+gnIrlf+VF46Bc5YVMZoip0v9v-tQNc6MJYZhvT1ED84VDIneJ7ljhLjgBzJz8mBo"
"E4NTuDSMYkBRyEd+HwNHmLO6CxHUwGmrlUxHaAqndmRTRHXUHHpoKiAM88QydRKA9-jVHTAW8+HFrcQ5ACnvZ4btOiweCUai4kYOKqkM6ufDTfAa00C6uYk72H7zxJXVfRDdYdtOlyRKsvG-PutIiC"
"lPCMRmRW6C2WNcTXcknsQflmW4LqLVXS9r18MAjpgbdpMUTrhHDvgEM-03O4QHuKG0a5YsPgvm9v2W4bqee4B8h4iKtsOLAKPgbZnipT0tig5n1PT12jMmgelvcR4+IktVxfTsIHJkOeOdT--FnsQn"
"VUS7QZgWf5P+3-5cLRNIBRbBmYqULfoDsBSKNL43EWkF0TK6oORqtlgZQ1snT4lIF4QngNuTjdJV9EOtJyT4qqQAoi6AiSqJDPSd0ugRaJwKba41Y0Dx10PAgfRTTZtqHJdhVqNpN-yeujOguuMYa7"
"AXCnkMsBJNIaDyHMVrlP3qavzeqwXrxXkPzHs+ALwnTWB4qt-U8+NwUM013NKBmrDVRpANwK35KDSRGSVNHR+fq5P-O4OKT1QbQVyaAEUwvz+cP4Sb1mryhXnAd9N+oDFAHk97daJx+P8Fwiorskmc"
"sUrsb4-IDaKa9Dn1mJX6W4gYwD8DibnVaAMjVfne1Zcz-e12lRd---DmtRAvs9C2F0QAc3-Y-8uj2gblm05HXZeslfhkxbEI9-1vaUWw9BChorgckL8HDaDjEkpQWp6aHxnJ5F74Szw0dhG8jySBYm"
"sPvBKJwHxWiL5hMLgsB6JOvUOMvuLYry-MvPVFmKGQUT9mfBADv-l1mK7Lz+2cPnQpxlrIl4ItYRbNwRgzPIx1PzeQ956s1vPxnNbiVuOYykDxFpqPLvMcawURvurg+Xy+4WTmAxozwR9UUjAt1LRm"
"FtbHe1ZrC0h6LsDG+PxyTwdqKoAO4u94N4zFlcH1gUYD9nY67TFvG-vNZGFe6cXWDMjQzGgcYA31+phOBN0tkT1UUA1eJigk+T3vtfRzAGKjk9R4P-8XXchZbB1lMNZF9x8v-b-9Sl46AMgclen0cs"
"D-CAkToz7vhdFkpD2i3VYr08lnGV9tPPNEIdWKy1Opwcmv4ifvEWSur3oubC5ik8mXhD7RPWRdNwg2mmMWHymOolcVgKLxc7JUlg5YlpYC9JDthiXQzwQtC5cViXQ6eAcqobclt1BdHaoszSkZmWRW"
"Mm+DWNPg14hBsno00slE0YUBsliBmPFOM1Q1J4iVjUYtlrddN2grFUCLOAbK2MTLAbipXWS8SRhOHRCXAy6fKeHJbc1mEYHcJCpC2OuNKgtDNvtvMaATFnOpXHW0TB4JaIMLDzuoGEsLLgWo1zoolH"
"FWOSpeoMHYm9CFYHklZKjcMEJEOz3x2kQQMSI9FHq6LOFYH9x8JPYrJUaJS-DCiiHTs9GSq5CsdO0BKg2BIhlhPjM6rFZT5TQkg0RkQPgXzduprEnxSCtiBKIdN1YOFnKDCTTFCukRLAbBt6JuMCrU"
"DEx3FCwr5iVjMPjK1YwtppGQxsCBLTQP9Wyht8R-W4+waaiUHvSQMvwDQ-uHYA906hbNxYfx4WM5zY6CJNh+kUVlfedKg-8LPAvTb63nM70EQO8ZfnGHtBr-onaKYbBSVLuvMwOC46NFPX4-lur4+a"
"WQlf+rBoAI9jljBhb6BB1G2-g+l43qnOQ-GHZM-3URlB0XHQ1TcKeSdd1i0+9wgWaq647lLPXwtsV2oz-ocbTdupES1RwP1a3PEKtmZruse7qB-1f-WoB257SPLkLUBknbo9EJBXY+LzmO1UpTQGP-"
"50d8183aovLZZVaZjfzljG-n9IBxDXgBW6wZSA+1UbKEWMIcqA4Q5oOG4D1bbMQgo38AY5kiABb8FOOa9oJuCgKQ6Jxhvyuaktkve8KXlppES7YGAdIgbc4MPtPIwlDLuhP4GRy1QctnrOu6AZSJ3H"
"B0kNPAf5vYL4eFy09hPPfAsYz81Cz5G0MaycgqUAN-Yi6bph1slsnnumwJatqEBArTZd2BxRdxG30+jF+R5PgOEAa7yhjj3+KoQsgEjgUTvh3GBtRJhfmQFvrK0srD6HWwCx187M--L6GA7HDh9Upy"
"P0rCqsRVgywneKazs-97-yKeCr8AtNQ50E8Fb4UoVAcv5Wo4BFNUR7J-I4vNLJC07KePDGzWIYxncoHtNhQjGIlF2Y8aWjGD9QsX1SZCUiMVyr3HRgVrbBIcfKnM-PrVGOYpalz5qzXWRnyeajuUSs"
"i4OQgkI+AFK1WmXrI40RS9-mpGvolnsyNd3BYvGg2WUphp-Ncecqhktkue0LO7kNMB0gGxjviguFzWUsni1YJLxHmaWoyTwGHTJ8UuglGJojpEfeG7Z9jiJiRrCD4L53kY7kg5brt4OM3wuEYo4gnz"
"dcVvh-62zHcjPa3MVJ7nMLo8vTGjgEv43PzyfdpMMy3P-q420Trsoe1mkJbXX+T-15CqbdlJRiyniqKIVJ9YLe6fla-AYiaWLLf5EzsuRkIDcJmSRRFxjWmr1lSSoWTqOvdDnCKaAPOjAcvAB1w26t"
"P9bCwWSCieAOYdTNNeLm5W4nmwUC5N0R0BBSv5fSVXlCcRLUEgEh0zhvElHyGCtMGnFduDpalVkPNz+Q94BplMVKYw0ORYLYwWSZSkRwVeIn4TKaScbY2K9s14sNlGWSJSFnGwH9jJ4QvGTwsME2Sa"
"UAzswNTqbqNlp3pI85N5QoPOfheDrpwNU8jbACvPCYg8GGgPQ1gq+ef2+zQdrhbnGSISxh8rXzjkYDc+B4UtE-gU0Es6n-9iVrkSjaaxVpE67vf43-vSuChrB-SIirGkYbw1y18T2PN1nGS3FQlUn9"
"vbTiCMB8kqQDDlmUM4TmRVnjJVK1qEPO6ow05yCzIVkpXCwSOUE-5lXMUhGBzQivfEJng6kBsJBjL92OZVo6Ua-4vGSHJRJolsIpVGiqwTHoCTGSrrsO57cpJ5vYXHx4O6+iMyzu8hsUmgpaS1bzDF"
"oDIb5nA6Gk3Q6cEYmM-dL-DVEZGXxY8MldDFzcQzhsEOiie4EURr69Apkk+A5mq1GGn31jxhgyl9Dw+opB-F+K5wq1knU1g360dzdQXwhT+NtUvaw-T4bHs9GlyOJwSZ5MBuF49xU-CiJCG0f-l014"
"kW4yc22WI+75--N-8SFwATWY1w00stPJOcJriTvQ9XBYqsvDiQVtzZgssD4g8MkCIiaKwxvfxuaocMTfb25zEgstKbPCmbBxXIlOIkP6NlHKkY7IDJUtEO+hjw-AOmtkZMbEGRwV7-8XPWXebQ1VZS"
"GN25iUCbQnBHtE+49CF6N5M8fOXHgXfTfYcByiXjKTgBlgie8q0whpIX4itzuXxVphnWlzr71FaPqcXbcdJGrGpK4WRQE7y2JTAnoiGOE62iRXASi9-rtDxh2cg-MQChT9Lxu43Sc98VfacJwyJ5Eg"
"wZ+Z4ABaMOD1cdq0vD5qzTlITT4XfEjLkx9DyvASPFsHUVu--3rPHW0ZlILKZQduf-gfn--dqssXnnNYV0co8P+kFOR5TU7XIHLTriJbvbmG5JmRpNYcqTEYIuFOs0NkruGfBJrgL9ntmSystPgAg8"
"ZGibRHWODUcwzDMJ2TDRtKQtw+xC7i2aXqWMvcWI2Ne--odI45wDDQWsLVEnCYBgDBQEfsm0SSgeLw1-7-jPivpZfnPwEpUH1nGZ6OUVUhg1WOZWmw8BNo9DEbKWzCfLj-HSUVbRUN5S8ORbmDg5GG"
"-8uROnIALEaSqKZUUf9UCzHp8Vg6adpWvptCWdfA2++rikF9tgE6vngd9exIkphdgcnD1-Zn9mDyvAT9UTk9-m8UHKbe+-3fN6SzycQJWYP-+DsK47Tbz-peaqg0dz-wf-Yh6AP3UDgoq9kIZZyjzr"
"GRe37fEbO28NQOMvl7iWTCILRQTYnAsGAwU2So8ZhbBxVfbqMBiHh-CaoUmb8q+1BzgqhHPIskRoPOf85h5OaRdjJpOeaNjl7MrTEmPgAeVLREMQK73ISjJgUjk0+wO4OizBtSn9m7sf78g67fExuc"
"aiJed9j88Y7qP3FDVYiahJLgrjo8-uIpx0k3W9r1VVqdFOEJ0uRjyA7-Y43KYgtu5+PtstQdT+gY1zsMbE8fH23QGT2H6pcObfM7v-I8ALafxk8kZEEE90SZjBBboPcE+aq8Pt7Oj1x3IMjXg9n4l9"
"iqEVxHBsA4SkQhuR-kU+ilYLkLMr1CPMIP7P-gTPjZTSasOsGktENwit5dKdzucpoKT6qsD3v-Btz0633HMFv-QqrJqm05CLEk6YTJ1QHR5Os3sR5lxpXhFMHj0gXwmC-0r+0LCrf5sJK-6EAX1LFI"
"RimOMVpOOkUPLGv-E4TAVxDvf-6fZQHHQzJMLmSaYY41CRHceDxqudu+Y7UHNSFNWMuz4LIU3XBsB2chJVFllOslXePJcZcbZetrPVH5ANoKb+JIEB8Oa-zLuW5prDvcE65ZNhQpfYAJwXICqLJa7G"
"mFPHDjLbwvJ4bxBKs+WnBy7ZSE1WKHjFbGFdNldppSPOwsHIO9k0JcDvbf3brs4Gu38dkWrSGAcH-0JCuE6bMcdhuSK8x43-b-8Sjbmb5S0G48PWEDmD+CfAtXyM9w116Kyee7--YzrAFAVHYQidJg"
"LWy0bLXmsT0kGiFUR6f2HCw1kSxL5RC757hj9RbYulw18ZjHZW-0YqK6U-JQUM0c3BsZibVZAp-7m8qNIrudSEmIoM6uikaTKoFRRO6Fc3QO4+ObdCLnrRBNRb9MyQdxF8tyZK8ZUV9oKlqCuOCTbq"
"NtQnqgTDgOAOUiQA5UsOZS6bOMIRY6AbpcRbK5Y7kgbB-GmNhn4aVtg4IN2vO8Bzwpt85GDimwfUl4fNRS+aBX35zD4FPlVN7sJ3VGSvA+Dg5yEaw+IsaA-ernijY--hU2sJGMUomtkTqMr-P-86YY"
"AcIGpGUbGUQ4otdPGOH6HwYq67AdhCv-uxVU6NSWm+kob5Raupu2i2ynLVMQ3iCvAuvn3iAw2NF0xh5iA-KXkCzrpgBtYwlkXseT26QdMTzT0OtGZpKRtIPyecuuKAAWpKYuCZg47NkQL9yHLOwfkc"
"VGwYme7m5wnENKQwkLZSWmDF1ryWSQTgLnr2bqfHbDNY47l33zSElKZxpRLF1mjF0Mjqpw4FLYhjsFjABK6wCri6bLp47SGTmRskxgf8Pv91igIPwmUeiuyTjqJMeOP8UTwxviast4UvlclRz1o7yO"
"jWSZ9HLz+9hlIZ1UUmZ--Lmr4bRYTARmyL6rf9f-4VZNI6jHwg3NtZp4IYFdA9xfJ4TSbD0EZrNz-7lthgjrObaGDKCoeQn4i1FGdhXlnscfp8h2bK4+mRLEZLOXCgjLOtT+WWEVIXDAp9eMZ+Dw5G"
"Y1TXiNWcvr0lZMfY9FMdEjAUmCMRDdS6MqTVZFwwQWaW+dy1jUyj70s3Xe+j4hiTZY5hnjVpqZTADoBHormbs7zkKyyLaeS98Cmtk2XXQi6NK0VieyF8W56QSl9ULbEszKHu6Z3D1JLcE-nhxgQSJ-"
"D8Hgsswn-EdtVlfXXL5onbAM7hk1kN9jKkO5Q526k4w9N3uxTGs5BrPv8uue58RTYi9-+hCY44S2VRfaJcPw-yP-Qj7qp5RJIPtTETUNJDaYX8Fq+bsi2A6IhTSv06vXAljrHQWrSLVaYDfT-Gq9JE"
"45ZWavm8IbfbJAxHPVvDUVqbqJrzZuYfjYHVAqdRZUna1oDMWjNKdCVkqtKmd--7vJTHRT7TDaSoLNcA0J+0KAF7jI1UOp8GGucfVZXswWq+QnsAdwiTIUQhPiOHhMcozjzdVcnhVNBongfDxngJE0"
"wqF2AcT2Zw6o1A0VbPYIERK9EjeBOxFNY8NSTMxYdxakI3RT47Q9zsdNScFH9lAUYnkDrarGvT1vcCcIo+hy4nxN-jcAlLHnmRv8thcGxPf2fAyBP6Mc8JZX-7vB1kFitZBYaqD03K-8X-2NNaVksL"
"xAXt46gQ9ES300vn+ZgL6S9kbPan5VqMp3CbpFxoYCC5gRwE7jxdJAqhdRUn74IyeSSgo6XqYCXN1zgGHvrRLNOi2VLrEfd2JyIsmgp0+ZtpeIlCf--DyE96DYS1UicMNPSTgJmYeSeCwkeDU+lSXf"
"hayU9Gd3H31JOCWHJaBpDo8h1I7NMMpiOYp2ep3mYQRwjUxntDp-IIpiweImblePXkELbaSjAZnDUEpqVwmYM5rta5VoC4ghuGIY38HldBkktb9Zoosn6ZnIEXo8dB2gXePP425caXJ6XLUc+nfWuH"
"ykUEQ0PleTvqP-RxWYVdn-5sNjsohqozBbqKEeR-1--Rk77h66HxiCQxk0C5oh1CVvkeJyCXBfiE2AI-GkRL+EL7ZMdKLgd4hZT-waPnp3LIpLmVmoiGGyoOkEAWLZ8GC01VcHJSkIirdVX4ewAfe2"
"7-VTjZiZA064oMoFvM5bAbJJX0GSKjCFBigMehUIvSXV+EU9DpJX089ynGgdd+gymIk0mGvCGAyS-lYjdJNMx6yz0u-pMdtKLQ7+a9dHYAigeSGQrDUnAIlc5NxFrUDEe+YUAG7eA6YdgOlyS7y2DY"
"2-pCgZT3uX4TuFgv89w0YX9QFqjcCXJUewNXCxLFxvj9-U8gUXCVmf0ssAHWSea6GoqcvPKIbmf-sTd8KA4aGtsMKG8P-tf+rc6yIxUhXYKFtLKw8p1jYXA2PP8VMFPzj6Lwmn32GmLrAbBUDIUCV0"
"CcIh0f2lXiUVRHWuKpJbSTikSHN8+NMCsVJYNRSOBcdMO6nvbBR7n+BFfJYJobDyMb0y4381J-1ZOQqIQr-9mhXI1ReCWMTVFS4KWkjGk8HuneDzPmvVllOchNA6s+fzl54ZPLebwkZmq6w8IzbcPB"
"ajNctWyuJ8k3XMOeD-8beqeREsP+51M9NVXPWcAE8Mu8ysVmmd8GouvVJsB+BdQPSGj+s7fXwHeBMp+U7w-JSwSCwAKQpVcgYdU3YZ8Lz4YN0hPJSCnwOXBL-9mNw2+zJQE2jAg7vf+Pa2zox4Dhhf"
"ULe65--n-+1OYGDBLJsKLCrp+ukSVY4keptGVt+S9lSZ-8eq5qujKjjgqpk8vyVned3bGegD3dzdU-R4LQwVlQZmBfRdMkjAyaV6cPiviw7mcGZfS5aC6UiQUBmqFJMiYwZTlAnvXFljJDoeFga7OT"
"UVTBJ1JEGylsgFaTr5yPtzmi7MJPTACYhZLfR0p5qG0HE2TG+cUG0RZOzhN4T56rckvQQEFiMsJKXCReYgP0NDhNsPyDfABc9MAPRPSIMkbmvM1s5wCPiovTEjYjl+Rddcywn0HBU7rEIa6wrkrkKs"
"BWSD9P0JnmVexwzXjlFnyed7OYNeHR6rQygQnOOpLwP-Rksw3mNNwEVzgHmmP+T-5UQn226CICTF7PXGJiZJOZyPR4+s1Xw1JSDf-3L2SkjCroHXRmJyNbY3KNY659MEuh8o1TYL+vnKq486XXizAS"
"SDdtEcyquCjUnfBtmVLQnP2JHDPGuhwIPoott2AXlXGE4iByoEDBUyGquFZdbJYgt3AJrwHj4wnKirTmQtNKEZQuwp6KI2R+m9yKkIptVb4TKSNtqOE46ZfqPgAYoVoqr0pE1xYZx-Lr7JU6onvNLu"
"crCJS7wQ4rbos7Bi+GjYxHdceVp+l2NdxWHR-JbycGWwaWpnCY4lglXEHUF6H8zlsPpD+qLWeFp5RhciaLQWLaIEMkC7if-kYDaDp643EZhCvguj-O-86PYOowVAD166sOTANxbMNPmb7wF58NZawv"
"-h0m2EOqrpIBi6b5-BafhtmUc9UPxByGdYHGV7CebSB+DEXDDTFclXf6cRQaQrBWRTR0P7mg4tnOArBpguEZ7KDGPoXo3U50VnAkLCQxkUdcB2Za0u8Jxgsig6vmGdmee+ZN0G4rV0v7OGmIrTSN5z"
"YbGUUReZChJxOY007oHowN7AZHZSmrHkkWDGZX9OKsqiW5IHkAHPD4yWwawNhDsVia55KL442XZhQPg+J2nFEqP5DTRp-jLVsydso57TGz2BweNLbd5zOUgcoWc5eLoJRy7Mari7pZAykcF0f-sZfL"
"KcVrrqcrgXScH+x-7cDHIeATFGd6MnMgUX8Bjoux5WkcPvmnFgJ--KpeBlGDLZMtPeAYOEycdJgrntgU8-ont3CCnGYkJA-R--8BqqZQ7y1YXhVCRNEXhyxsw1PzYOT6w8wC1hw3MT46Us-4ldguW5"
"uZjJAxGlHjTtOwerDpKWLQI7odUjxb2G4MTLeWISAjZLswswDiU2rqwBcIK4re2d-nuM5KqHhEHqs-JRkRNU0o6waV56ElqJyASBc8n6ouwQ4cViRiN9ws0C2TllnbKkaH-b7PCcFZE-Ic4tI8FmVB"
"xmOC5lhzFtHfKxZTwMxw9dS3SUPncbeGbJYmqtzDJsOCpKDY--wc9PPLJBWQGOA9Ji-xf-h18JqsUCeHDLuiUTEFghNTM6Pmr7iPuCO+Qf6-cVyOybbI4LhLqXkC++DUOftKEKTyBvV6B2YzEIAkwD"
"qylIYrZKEDmk8GbQbAVvay2eeDWsdjfMix6Q3mmEdcLermj3ReReVwlpN3NZTAx0U86GqOC1Jrt8BJ6GqgO5k818xEWQ3EQmOhEBfeZtZlkhTAcZpZ2Z466bTlOzXewMQWquLS61QUlGjkcLqn0pTE"
"SZeolZQZuagVkCNh41tSZRSmd5AIqJej1uUx1lFeWzBMH3U-AQBU1PI6IMmZeF48F3IIfiKW2TTVjUzGSJTMcJxu8Q4GANDt7-6dNJVFvqOU1myZWHi-lf+BP0CbXPLiY1eyTRHWCdIjo5Xp5iQWfK"
"CGQD9jZ4QhCFMpGE2B4FOCpJ3WiOYoWJ6Yjb3dCHjCgAkAIzMR2dJ7CYUvL4kKrpJxrzsxc5eFUeKoGoH8W3rDJI9U5WcuusmG2MyhYeSaYwmAUkgGOkJcZm+76yhu5r0PeyUt9dSbAP6Ro8sowRkP"
"Nq8IQxy7tuR7HGzme21lARrD1gW8J3lloM4di8+L60PeWUwOUC12ykIJ7avBOcO4Lp9Qe7Ag4m9oSXWfF3OgzSYz+anuPa8xEmA0OLIWeYRVTzK0-+B8qiw+QAhiEFmbW8hx0NjsN5d8YVxGcjO9-5"
"OewTvB0GEmM5QeY-+L-0v-Ts8NN3yCsgeFvqxt5juqh0Jk+d1G4nP0xCgaf+NSZNLDNt0SHJrQQiC2mvShsRRmCs1p5zZH4TJYiSGLpMPHxwc3IHYCOmi9NjjDuToH3jc6V8ZimBzZ6p3ET004PqW0"
"94gXm5SShTN6ywyeFlHwPjOMLIn-LhZX--GohflReU-IV2sL4ZJVYCuIa7Lirh5pingASXAusotwFhFrvkKpZgoCazzoohwMl4liwNQGYR1DZIJnAOROkKqRyHSyU-zEbaDeu7MxGe1scp4xUb+s7y"
"ff-BYOsEQqvKZeOK3Uxc28nx+V5HYTahVT1OJzmqPaMc+0uoZ-axmERZH-2InhBjTiC2c3ghB5n9z-4MDNLLLibA1R6BNovCB0Y2F1vB8lDTn6I8a0no9awAWgTUJpsE4HVSvcYc272UPAGMl3aDDG"
"1Aqm5AdAAx0CPEc1hsIiyC0gw0H81q4F4a+hgTPmoBjUWamwDsN44jqU0ZiqXSnC1x5ZAbxRyNBNPtUEodeVne8tW5es6zv8Aa8QddD3Rwoxz1R0G1mA+KiIznpv6-XgeIquQt8XBctfYigAKIk4HK"
"lpL-xoPMeOtqiVigGESRhqVuB-kFiTVuFtE5vK30C9wK6W9vs0RjP4jvJ2ICz1djK5QAl6Q7IFKriRWpj+LGO6KypRe9h7hdlzGe1tQZiUTw5zP-5WU3FLDe8sKjWDfpvM-k--AuKuszg3ABC2TwGA"
"TTuWIstX2s37C8-HcUKgP-s6AjvlQDULo8ohZuvJ8p8qbVzx+EFtlfj54FYX0dby8TLqa7mjfCX3Hk8xhIh9ogtbd3rrzcuqWOGVHCPH2gfhfJE+L5i2viczOWMskZX0sLV08diapoXmbzi7Szw-J8"
"lwpsRywHcU6TgpyF1UtivMpjmsJuucpMd0bDRbjUQEa78ZAzxeYfEETyzd6zg4-QY51MfO3w7tsk4IWOgIJQuO41Jm0WXL6XAMAIjs9rrOOTU-1T4TKUgSqJ--9wKEq4R31xHm8XL+ZnMrQUuwhJXE"
"4mUgof83ynIStpXSmgkyfX--bs8NeyWq5Ci0UP8t9D2f-S0ETFVU4y9KFh1y2wwO0ph6vxrbSbT9189HJ--O8R5zAV1tpGQ+iUYcByeg6e+pRwmyy89V0M51tpXQ35M0KP4bJd42kojPgM1oDiyMQV"
"6KttetG2EEma+YneFpsq4xT0fbaLDHHUlQ2yoLTYgsfihLmP9EZ0pzq+2jcTRMu1S3G0z5qAp6wBEdQAmtOAKXG0kOmrIDK+vzTLig8yy9B4XSZxQ0SgCSKBkP61zjpiMaOmz7WOy3ru3mCO8n3kCQ"
"G8pO4jEh6VCW8bmVlh5nnfoO2owXZO5IK+Mr7s47UDznMuezwm1yV3hpDHscP3uWh5UL0GxqjEKuLXPI-9240Eoy01tRaQN89i-sf+zfH3GgCposskoqO+T6o8lv82Sy0N+E1AqM--hxYyYfHuiMcJ"
"SBl7DTpAIKVhEeUZkrzS3ih9-P4CyVt4jRYLrjOSmuDgtt7tvLEjXDk1DTdsE3EKmoo1Hi-ZUZvaV509lNUbZhj8UiH9dPQ+SLhZEdniIxz4VdT2Z0Vv3YzjGFRR3tBGZi+ooz58zSYLgkmqg-G7st"
"pMRohFXIemAKIqsvprpCe7oRuNAdRhJJikLOvcFVSDDwjIytoN-cuLg3L28oNdx3l97ZeUbYr4yEJt+adpCsNFmpuAUbaU9jsTXv5qrqLPMT2GndXLaw074S6vyEJE0kNgMj-+dmphYe1000zEBvOP"
"-X-9KzrKrqpiOItRlcyxRKIvBET2eEjFH7hVmhf-8PRWk8SmtBBCOQjKmm8PopforvdSM4BdO7N9sWXGOIPHycp1m2zhhXHf04iFVu5bYHMKkXDO-8jNYBUzQzsNT8NJy1dH8iRxGqdA8QgXOnuOjh"
"BfNV30Y-zyqdL9zuFelxFV4voeC9MmdDTclIWneHKrvzOInISQ4zsYu-iJrkL4ZDlvIVEhmNAEwmGgZPfwROLw1NOSmgsjOwhoBVpYgTJApCDNMMVsYK3lvXpyvg97WbBReeqwT0Ry1-BRCJPxG1DO"
"JKC8GxGePeL81G77KyznPtrSuZk5rgVU7jRdEFx--8+ow0lgMFhrTMTHiON-G-8mCVMOoK4JXNoJZPRXfZR0Li-FtCCX9skzGk--J4aurKy22EM1rpobac-OX6VXcNZsozrS6RpGcdZEEEW62Un1x7"
"VZpRGYqmr0E807FZEEOXKpNZgGtO5CRPuGofqEbmKnrqrYRGag2h8ZlCjceA4nI84639r3-bTOvAwXJg4z5BxUBN0jnK7MU2W7sloHGElcth5XCsH2szWHazHjH0BCQl9QUwRBN3EqS5I+bFXLoRou"
"Moi+FmmCETwHv9pMbjj0aDnqcEz8bi9VUUU19s0hwXjiQcYSOVV+sYaxL7-MwHTl3sJDg6644vK3UPGG5DRZ9YBma7XJNz-+RFWwGksIzZY6k9R5v7v-k8LnAlZeWj6NpXUZWegz01NS-XupdZ+iI8"
"eo-b4QW-htRoAZMtAKMA9zG5kEM9b1zSOncnntK+VREVBuJXKMnp7OhyZtxlEEOshH8jKTu9PpeYEMau+os9lG9NvIPS3l9wmUjrI9H7aOqLYoSlEH-AknFGba+h2FbtSfN8m3uPxEhhFMdOcJjlwn"
"ntXo+IGcQ0wzOT2uw3x66kOLW+UmFHSGPURWASRD0Zb7nzXeboIsbx28qq6jP4KTLDddl7ADgOUnJvuvBnj-V2vWdAqp-wllMnPFWrB5Is8kroBPACkevDcalU9JgzaJHC6PDEbWQR7Dm8EB1Limdc"
"3-9KH5QTWZ6O0V5sshwf8v-xdbTJ+4lLiKr+aosFxCHGQLOP+P0BDgvnnVJGf7ng7iTiKbOKoEtjmdlek2NULzVTkkkpK2eWdIMxPKIh7gT7zpDAueji00+DEKiC7MtKOfn8+t5yCaM1KcD7I-CVTW"
"hNa7opoBx3wY+pS5DJETNaq0JJykgpXwcFN8a9zvm47SfkmGMg+gnoyMvkh7h4rGS3HJMsKQZeh1XBZi4pbbuNNABg3VYTKBTKpt4EL5xjjIY5iw99BxzGx6aVknG+-ezw+i6WRi+aLkNf72PvOCNk"
"-lkmBF-XDpgubTl8zIHnUVJa3i+vlVuqQuIi44-L3yCJOq6LrcAnZ5LGF9b-+9322K7y0ncNwzzhsf-jf+VcWV5wSu6iJuiSVnCQMROIJ-t-RUUx+GsDTH-6fUQDS0G7CgERSiEllpiLDReutUgKkj"
"zeaTng9FVC1acGIthtgFUhsU4eIMM+jasCH182O4S6YhHh6niNT0v9I9yuE3zCYxv+n8TWfNE+V0gxcFtNes-1VLLu-U1Dvh-C7bxaPGfdcojXcjsMQIEcML5kEI2yDJcFJcRwfMbTjNFdwtZ0gQie"
"VM9mDp2OOwgNcGIapIoujHWaIwD5nPG1lqa+jiF8Pa0WPqA5TLd7kdsWy-gP4beB8leDJYXSKC+NVBcU9znDr-BoPh2hnGSDD53XoEchASnOY22ooWM4kvuf-uwGwuzGobUE9R-Jfh-3v-HwyeIfxu"
"edRrCwoMRMWfaFrn2u6uOc-QdFPy30dyswCyq6AZ3t+blYLL7Lj8wDnBHT25CRzuIr01iYPkGaPQYz4YP+nVf+rW2Egg4biBXFkedjtiDLxck7AkkIz89m4FigioiFEPDWWrj62ADWsRoQaRJb5iMS"
"Q5lIvnLkg0VuiFriJ5mwjEorNGI2OL0uR6olKdWMmomLFB5D06NHFctJKXW7r8scI4cOpiCp1fwDxUBmzYUTJrSJBKjwOP4ucIrhjL97WcvVWtpCPyCPlyRsMLDrcLgPGGLwFUrh+vSE+OVxjIUt0C"
"l-RxPFzqSisBuUOZq-PVW6IXM7AsUl+ZlUMRVKu+m3h2A4xQCBmkh3bk3gfoaMaY+HMQR9vf1g+ihxCXJRD4nleggMe6ImHkU9neP1NIKZtMjJ8nFTP0CAnP3+BHsiB+sq4HZAlGImgqOlUkLS1alk"
"gMooeT8aaG0RADEOVYugj8vDT7KFJoL7c-Y6SzguqY-6uW3EMX87QY+AUKMY8e5Icu-0Mqtw-dn-d5CXw4DVY0hGc870juHo8sT0BgD8HBpO4gsb4KTK9eI32C5wTdlfDf5eEBZSC4YAyEWJb7NcAw"
"E9stbZy3EUz9Nr-BRV1g5L0qT51F5N9vYj8G6M+ZyPLTjwH+2yJKe0gi4h4YjdSq6V0iDW4tX4Ws5WKWyX3pLG69pAThl9KbVkYpd1xU1x--0+10R7WYjNVWYd-bcj-A-8+DRc-Hz2skVsE8pLpE0b"
"nZvbrN1mv0GAY5z-2KDx-LGOMzxYQmqwdRn5CRhH+ibyciLkezuCpaRrkU3B0u0iLwHRZDyoHro6dn1Sr518Zgve8uNSVzFsWwwPlvDz-QVc-AYhkakM0HoHmdurx7PyQP-xpPuA+zT-L7Tn8+og-F"
"4Un6JvoiwefWF7iYvKfh4KghKy2CYPN-BVgXiiD9B2y9BqKR1McsyoerD82EiI7PQkLOPvkKSE8JlcQpeZOaydQ+5KFCIabhRKD4XA85uEkN9VCUKLxkXSIJ5brIeQl7wheKeB73DOzWPmlUDwdyju"
"OTzWPynDjERjnrDCc3-9Cgwmgj9kNx2cf9xwvn--BujHk99MWSLAlSWsiofPYhO987cUu+-cQFRbf-35bAFSWauBVibcSXIf39pk9IMxCvDGAn5O5bA4jhqJLsxwzXM-GEvCaqSsZQldm64Nk7i7qO"
"h-fwvVEGTePPWX00OU8YnFFLLHEpYRvqKwWyWGH05oTxcb5SdiRPJvLnh+9iulds-hNlfBFrNpFcQe5T5V6CyFUKvjKqpouW5zNK4MZ4CchjgvcV2ewePj89XvTusNcYLTCMdHOk2Nvm21GYrj2qqw"
"2dNwN59jKFer0eouqlL-AGxynqhros9UZLsxinNHvk+TNeNiMfTc2YdF6fgb7HjmoXZcfuFGJZNyPi--n-ibCetNVrpDIT-nPB--A-9OBjPr+qT6xw9w9tPct0XFABtL3cc8yn8IL9OA-+7zW2nmXS"
"VGEb3gl3aZ-DUfcN-SYdixxGno54rIaCWGZmAG8EAlSBwiaA8UQIONxBfN3DXL97Y2woIxFzEP-CXuStktCDvMZxcnYeaycwPvs0hClDsq+5ihlUvn9Ricnff1PE1xD5KkyTEj4tlPF57nOx-4+SB8"
"dB4a7bZfXZTJbJ8fddlpMNoq6O7jtEJ42QqT9IChrq3cBc8ovstxvEA6yf3HyuMsu463GL+g7MAS9Dp7rYWgP85WvwXSJ7YNORfs6VZAtoTQfQpOLeY-OfZ21BKSOxxi4NHWWU4O6DEss5Ga--7ELw"
"Gt0kxlvHZCO9d7H8L-yrOmyvXBYIAvzzCEtgb5wOvfR8BPch+cL8JB--N4VbVsLTdKLvighKM7tFY1Rn1zfeBFvqaeYraJ1MXbY3Z7IJ5U440WhYUFVOPDkJ6O5hsN6Xz+j+mQNVZGmAdUZtuMe1sh"
"ktJkjVBQM0zkJpigIbDNSGUhCx3m8JI1-9jpfKgMB+CptJSzWQlozMbjOe5i+ATRVbuKi9uQmazmAw7Fxy1VQVKHnjVcZnfhznRnNcqtlNHqcbzwtg5q8ovLxO4+lz0xQWqej9JQ1UH9nE6qaxcR+G"
"TuR+eKigsfC8xduGGchslWx3V8N43iOBGwFDqeJ4AxLYwFadHeDdfqMVgtj-37rlKTPVkhhLZ59x5H8D-yptxZTWdQMR+UiIn2BbqqAFL+Jooeg-POuTHf7NipRjsNYAdq5oFcpwt9PiCe61eANNjd"
"nxDl91zrNKx+hg9muZcXJRZWqKmJ3YCqv-EkQP5eLB2mMZRWvuZ+QZ0HNUsjBYzOYAnmLT4maVYrXCRghmxiugwAir8jlKPE0anyuJ3n4Li5yTtN1rH1tLesV--L45Rgv73XPQ2VxVdgclXE5LuNZi"
"N5pG3YaII25EMYGXndbx-8KoXbLSSDxrVA88OuO5w0xDcGfL+q+hjKD93hdd3Th1-NDCEf1TO+Ko5fksy4B1yjMSqz3u7e91hy5wXg+B0GaCgZracbDAaWqHAt3-+3oqiyfTGB3zqG6TQ-Q-8yL1nE"
"dljuEE5nzD5-uAmuHL974PMR3efujwEp-8uY7BvITmUOQGCtHUZs0fJmTnRUJc62YymgDDlll6kKgWuJ7tiVokRwDiqMueIBYkURsfR0rn90KdobxUSyp9Ve1AOilytHI3EUYIBMeajpwBQsKAcLWs"
"iFT4tw+rIc9HBDAZG1aglw4TmY9JUR6NnGkyk1uxYJWYqY6m-IClMpiUotMwaBSSVNkWC0NbMxpXOqFnhxZocvy3DMoFjOf09DegoKi8oUBzUWqD2R5UBDT4PcLkETbxzVDN6kAswOaqcFUdpgzaI2"
"9cvd81SJWqPsAVgzUYObgWL4+CRTc7gEPMA4uO1X56qO0wcNCXmJoa41d+7+mmBOKQQ8YuSg6ulUqfLY5DgGZ3EgL7NyYvblHf699tvS9oFMEiIwczALx2CUVehLQaxVzD-GVsKc4oYHy2IBqCZTjP"
"EiaGr2YwwwcX6HGtHjC0Uqu7kd+cnHydT1mLMwO6HcDhUyk10qcoIq9wIBhhkD8Ga2Trd6wiCwkwtZxDZuxlPL2VM0RYmTUdJkiRNQBoJMaalWo60JqDBLD0R8u0WQTdrqEylwueHVKiaZr9ngngJ7"
"SlRswOfPxVkToiBlbViVVPWI3lenR4tcR2wOhUCXOHw4ZUqlxJhjp5UlOSHLYTCqDFhyJBUzqrvPTKg0Zdry0yQGRloZEioTcMpiHwW-vAwR432+PUR3gAdxjCaARZJlOt+8nAhKKc1O0rkoMWUauJ"
"JKcLjniK0rQDqEsAhft9Ty1WZp5Mih64SWOLo7Rh1iy2EwUcQ5B2lsl05SjVsG11VKmtr2sM1KTWWAzKNN6YZgE7m0dLZLirJYCZ17jY6UX4kC70roQ1EJFAt7VgmaWYUv0YFisUHScwgAwbg+E2it"
"xdWkVTIo1jjeuAEeJZ+dyxOXDFL0ejRLHK8Uv0pbnCTUIEZTivY0FQ7InhSA1ZT47B62W4VFnARQHiSRrTEIicVairAs9Q9GNWg5YqDOGVuPcpc4NNpUzc0gg2XW4bckc8iBwqwU0fj6Y31yh7VJ1Q"
"5YDAaxWEobpGTKJxCvxQapqo4QK6-lLnKgs-u0atGCEvGsl8L+KhgeU1CSJTOYk54Bas70p2LCGkl1plnGhM9bvwEN1VqikSoS+KGgg8tDKpeJqArOEGLEI3J8HJlxSNlBiLzo9TzrOi3NFxNNatCB"
"N3VghlOknP9P+Kj+cFjwjX0Fj15fDqsergLJipmRpxSHgJDCN6UVsGSbe1UIooYTguBFUnGZRKaVVdITHQOP52khkWUESR+hoC4RjD5dyekyayX6nFhKpWpaCw4sfuAVY2AIW6mSLcVYe2kzDAfEgQ"
"BOm1oKU8fWLugKFZoLfLaFdVp8ucLqkcPRHXn0RCsWa2ILBBRrQygtiClL8Nh+pmVLdhORRBNpNZtwlBhQellXTiMOlCKiXP9JBogzcjok+okqpunVPh-ragQe63IkqxoNt60fTqaLQSDyHA0oljXQ"
"IgehvxuVS6OQKdSRIEpSXv8GMWXKUg3vFDUhJEP4mnMaUZP0Wj5mJ17VWQHpTJId7gBaFB8MAgOX46ZZn1Fw0SJtlaE+x9xAQnOUcLBaYkFK8ZtJTIHREs-ypUgtOdcAtMv8PqsPl+hH+NOmPrEyki"
"2te9RcVjOwZ+j1FljAGITNdW74qkpI1GC4aekM4mttB5ghz62J-86b32sfSRhecxmQltBx-th2iB4ShuMBUdLi2-BZAg77m78NhrLdfvs8UmfVbeubABLzmwo7KTWMv4T2Li1yk7lsZ8z5-CjJRQma"
"4r0Nt6+xhEFpwf+xETCLCx2I1WIIfPe1-Q-9iqiYnfFr7NOsELp6RNWXzHL+LDGOy-QCLwF-+PZQzamxG2FPS99Dbz+VE1N0b6pfuC0tuQGIp5zZYS7swnUsAIELiGzuL3AEj-O1EFR8mEwnv-+HVe"
"cwTGuVC6b3zgB6xLECrKc0Ufy2yRY5LaYRyAghsa2JAy7ztcld5PI03bqcd9tcQmJxRyeiBM5feN-paqU1Rq0Wr7eZ0240iNSV1mK0jyKEXHAB8rgYz6+JnMkqyXBtIbGM6ZRK80jLjMJ-zJbmrjel"
"dn5TeiaPlc3gsJE3n8BhiUM8JQTaVXPOfEAMlJMt-gvqT1bKbM7ZANf1JKwylWM5bjcY-S4g-WYn-y8dkt4cpnWeeFuy-w--x-+3VPEN9jaZ7X-V0gXkFNo4GWPcpajHfqIKdzP-zYp5BQW+yzpmGU"
"IcZ4PFuGROqtYWNF9nzcY3ir2m8+dkQDhhXpQ7qlXaSukbTFF4OxjanwtOdTA3cmPrYBjBVKIocorZSjC9ET1jS+MjcGhhIEFkDIE5MKAQ1yuRVGPpO04iKCG-OD4auWRITRFnGYYv8phkaxgNUKDC"
"5fEoAcSJCER+3MypIqAvB0gX4wEmhiQMVyg0HtcYGrt3t4WovCi1YEFyowrjUQjpmCViODIxh73ZsAEEro0hVwO8KMsQC1DdIbEjUWAQmqpM3BIOZQmBE4RAbycT4oQQS4YzCMPJWSJLWM+iyyhQRe"
"lgUMwgi1C-6P6GiRoOhxNIqWJ1AwPqIUUCNEKrg9IILRyYulSB9ZFJEPk0UqRhNUQ0Vy71d3P2APwQ-iQiS-BwpGjbEvPBOTkLSHHQAcUqhWskjyYpy1OUh0DXDLD5vgtyXGxHJ3L-7aFEcIxFO8Rl"
"B0tx2m2fbYPfWysIHUWO2EIAy-w+Ym8qyuvlRk5+EqKp3skVJwXbMekgfu+I1H8w2zAZJagcNkLwUxbd9aSw8baazeFNZgijkTpDxElFwSqA2OKua36Q6xe1H4mSnfLM64v7o+uivO2fbabAsvyUq0"
"GHntIUk1rgnkiUJnu2ztJ8651dhGkaaUq9HlMwWogXgvK7ahd3VlFav-+L8NmJ51cSWqsgfsPW-jf96nqvXdRmLwmNioiPiETjGReP8egRcl+wtpum-gZrgBeu3XTQSqBZJUWrFQlZU8JlwbSecxl1"
"AyjKwooGAPhvJ9FPBShMtlmolbkLC7iWWF87cl9M2duPxvhtMRhjRh83Xio98dZqAqZVjxbDKUlUAdel3HsYE0EUzG+X+ivThazwy3RGkDDErabjXFHhA1WjzK9QIfcigFrM8YZNRG9JqUWjAAGxho"
"yLN0HaQpagrHjWMM2KSR0y7g1dKXSEi4SVS9ApaWz2wYSHvEE0YBtNa4DTmSSeKVR+EdYL1j6SBpgxc6gdwwSyxrfKm-K6oZTqfKWMy2Odh95KFZwweNeF6vUijcY787LZkcQauKxLRCbeNj5n6SdH"
"wAPFgRBRaNTgSXDl6Ph6O5rH3SQdyg2TQbtMWy6LOHuEIjTocq05Zh4kOzieyAfUloeQydlJjSSJh5rsEopdHFww6DCdRIqM+qKFADHWwcfGpXv4N4mBubcHQt11gmgEQPAUNkz1yfG6xhApiBuDKl"
"-lbqcecsVOsp0J8TnkFmcC26VkatnBXbo0lKgWTri8qeSkNoIQKANxWWRvRDq7xhNJKxEGw9FHhIKxhs8zFQTyOjzzBCZDxtAwyCVKHHUPLlFuYnl7fGGhH+Hi+PGqe7Ym954hKc58yw4jP8yd1wSi"
"hAp2N0ZzwdY5+bVGMOr4vtHBov528qyvFgwKiGbzp2YV6xsvHfZUCVAotKKNk9OJ+Ian1v1NLWwmeHAtTjB2JH7RJevQwXUZueH7N0ahUiLfISjeR2D9YxSSxdyDk4J6nAoe9QGWMJyouYxO3ZjbjF"
"A7Fcz2XjDCGEOoEHFwSOF6YtGxdp92x2Rx+4xXaIY5p6qdg7obiyIIII3Wl4VzU-RZDBi8yQCmMIyMShfTdFCjXpMakM7dtMo+bumwXKADwxugp5zjgUcMMpLV7lJDIImKRctNLJVGtrh8okzWrVYU"
"i0cZ1MnK+hjNkxKYM4h4fk18hpyIyuQJpgMsHjMEYDpwIo7esJeJTksP6bDiBo7hc5WR5QIrC+PvWlqMmWoIFELn0ngLAj0RhqjUeX9pVI1LM-N16-oTQxkQIxVH3tFiSQZ2xkDSoC0jiPy32tThum"
"2MagUiF5eaD12uw7TTJfyVGmlo58fUpi3+D10domyV4NnlpBB4FyemkVgaceW6yNAUhtYkQES41HLmHl82tj8TXSWEEQsSI7VoGpTXPJ7Saf7CCQZ+dqcTDS8qHKHUFcECkpOipjTHCELwRPHyLwdO"
"asZY4dH2yD4q9ReU1FcqIiga5ToI30yDtxqxEgVVdrkTO1AdaKQvB5xDjzCM6k6HJJIjxbTJg9XRKApmgrr09ZIZgUFgt+lDc2WWOwYLXpfGlUEfj5FhNlyC4iwtcXVqwhAO+qOR6QxoFlA2Hnkob3"
"4rQh4EqJdZWyVzC+xYYglXo5g8NJvEZpZ5YuKtmgrZL-v9QiRRPYCiLz8DbRmP1H0UfDcDqg41F4WeIVAz5HZCIgjNrTHV2509Hw36rscwXD1Cnh8siKAXg22iMxuVFanlgFFoyUzpiamIoG+DiQDA"
"lmaHUWXiIhkSqpnjlMhdIjZJ5r8hErdMHF+hwM5smzuaAPiQzGEq4uyVi0sOiF2di1xKgje1hGkZWPY7DLLV3t4ppGNcUCpcNuTBgk+R3AHznHWsgFm+IByfRySoQCETeOuEKByRUeFSIKYW0w9AY2"
"GSV5omBEEzq0ESgsw+RAIeJzy6xwEimryG95VPY1ArzBxijAwLvzcXgVml6smnzMI20pHHx1oLe5aerKcaksEty-KaW2FS2+okqzWAFUrIqKkUP8NGpQUwAQWh5AIrZmvgvxMXEQUdbAxEQyNAQYQK"
"3SpjJnnsSKME6BkxlKf5KiUyXD0okAcoH5IBMFbW95ZmnIlVyAEbg9JhlTQFRmtTuUGYPQRN0UFYnGqoshqkpVzh7gGs136GuxI+dAdaiG4ctgrENkJmvB9PRZFLFMfJJE7Mq60NdhogQZhBXrL0Ss"
"qPArCnrXEhQsL6gDla5bn6XaHmuaxKaIkql9JjIQ1Cs6l0zLYA8JxMwO7GJqppITRqJb5iUuQKChWKuErBRKDAipkq8gzdiRG6rlYrSIe-M+ZweiRJHnvh0wWnKVAMgdxskYKDDAAyAjZLRLXTFNkI"
"IkpSqNwNcAJOgkFmxWaArvFMlLLH73JjLCXCnExRGEjQofx-0khiSWtQZ+ESHa4ZKrdRYKTF7Xjp4WxDmWLyoU+5xWgHiy5UoBHonHlQipJCHMhDjT3TAwZ1ErICtEt0MWRMsDx7Mfw88tD9Zx5ifl"
"UAQhV3n7HI8J11n44SPBI-H5TojOD2JVTm5sSqihWasGB8RNkejL+oMStGmQbIym9is7lqbGLyan3DIhbFtBEKJEt4Dy3U+GwiHExXGClqoMIkkCmUqZW+uH1VHMYdmS0pErkr7Xx1ByQ6NOI2KA4s"
"SDkba2QlWA5o46gF8OTWgszwVJmK6v5hNnEl5IFoolhwC-HJwSFR2KBeGHkOHWS5i1jdiuML7Yu21wWENygV2yGeMsFAE8JnPzU8lhwHzYJmlQNpRnPf-eRMCgaQJBBaQuUgc+NBxxPERRz9uguEda"
"MHI54fNASKmj9IBQgwNgXkby9zqcGxXDpS8Eh4iIZURJzsqSaIqAeEtn3EuoRMEsDwfmaZVH6n2HE2rH-ATlCB3dri6i+wI4ZUDNpSmAmyEDiigVDwJFqsBrELVBCFYe3mZfnObPs7Y3DBWMo4dYJ1"
"KZ7p1AIcGAIZpPlsqKZeRyRXxF1CYtYbJFjcJqk8SpRQjSJJ6102UgAOFCdEnCHiJslU9TcHFRZCciapFvccZV79LgLjYo2BLWEts0hEEUeYXYnEcQHVgPfwsajLMSlskgiW92FgkJA9xoRnAfYYoI"
"cLjIpk2typnlNUgSPgv6GgWSCYIqCYfQmutR3gfw1FKJ5oDYS3hNmjIgIyIfR5boOl2gC0Tpi8KDWVrmrI6DMLwEKLsxNhEhszddke1Sk0OF0ZJzezoWAQhtoJQUpM6lSY+hqOiMVAESCXOnK8nA0f"
"F3VG5C5M2SIyYArVgm-aIkbYwIj8Pi8RYf+L-5mv1oLMgRpIqZRwCEsJEA5K5J6ER--TkZ-GksR-KlMiZn8KTDgmyQcm82Mzf+7rk2KhieKCrhVK2WRLe03c0OJPZTCi3CjNp+BBMNCdPfBuGjvHr1"
"5X-5Vv5uTSUyog5krYCGyf9-nP-1NVQsVttNjpp3RuolMkpMOeGZMrA2wV+E5UsSgOQOpquJ0bKCFBoG9hDcMWnWKL-8zhD-YJVCmOOC87SQtHtc3hxmAnGGP--zJUBTvcpS3sZ6q2whADUygKszcW"
"9iIBmPi5c4ffLqEIwqYdGqwJkXlPuHSTH2ciDAPfSwcQZThwyZJzr1hpcmdCo5kuGwAtPgiD07Pz+6PD3D-MrJMoJIKxxuAdmBCjlcA7B5st--PrVseTgOBSsQkXArwAdRQrllPDCf-4dQihFyt-iy"
"gCFcxw1mOjwhHVxrCVAthFyQ05AXv5vLZoKEL4MW-U--v1HyaaEeTyoWrnlQzI-8XLfXUlfGnyk6aolbMoReKwFG7FZEahrI92F8+wchc0bBUpkqshiLKzHZd66YP7lF-taROUYq6OSEnU8ZL2seWx"
"alc2OjpwmVv9pkLlnCdZDYYQ2d1g3AKTb2GIK4c-GkIm0O7UWGi2YkjGo42s+OPps7Ot4cCIxr84ZAuQaQHZiWcV7ksXORaNCFDD8IOGEpY+iFNIKZ4U9jDQgYKNxs0FMBDnU1ESWzKj-8aVvZ1y0q"
"VsGCOucOSgyholFCFFPeHg45ZL2LAGTn0UcdazusVB9SpUw87QEbk-mT4nTyqzgY18z8WSDE3xnx4Z1Wf-3aSFUlI5tg--ow---B21jMu-+bzIKi0IwwZWULoeGfBLsLlg1qU7Mp6Fn4KPMNbUCYiF"
"S6jx+dmWG4k8qYs4Q7RXorw0ZeEjcDg11zQadGIVwMEPnYfhbmeyuTc9dLf-2YSPStA2OJApUYgn5FSdDTd1P-Q4vh429Rh5FeW3PLTJSTFp0rMe3VohBk2YEFpNA2EBrxJ4rB5MN348vhjEwPKNMS"
"xXq4fHmJY2ihBZ5vTDSItUblMaU4UL7Bmgk4aYpRig8OqenNBQIqDGuk0RxUubt30nay8OPfkDUGrY3zuJvhgXCyI2pwInQ8OP1r0t--tZuUE+PKnQ3-+rSOxxSS-zrYPFn44jh-6H-o-+1zVnBK-+"
"7mSFwxcEINlZrZcrPCezh4qz4GG2ZT-8yw-8PbsoNOQaRgW2ag8-ew3-T1u9F5ZAToE7X-5eCWAXvjwIOpiqsR-y0ycHKLFHne+-9XLgXf-5PA-+lVHp01FWDY0lJrmastIi1sNy4wPbrceDCSMCj1"
"eTTx3kaXiU6WLj4FOsMgDy2eXDkjdGYaK2KpW2GuVECrK5IBAdLM9yYIV2rpeyKG61VN0MEQlxQtpJVQSmGeyM9xBnoBIW1lFcQw0T003PYimFQYqVwgtkraYNCG1QRBXSmCaEx6ojRENLPVEl6gxv"
"jSqIMMynJkLAaMi63zXWBkrjFK8ENR63ugnQVSawJbUJNUrkjoigdXAUFdaFVskNFAtUiLW1gpYhgjxTzlnI1UIkhXaGOaCypVlCF0xREXYGO4KAHrmfKa631x1a7Z4jvx7YcuWlLdMg7FjCdJxhx5"
"cONcsMeVhaxcBGFNZci2v21fG-TtTgHCUQvqXCtdNNuO+T32pG0unLpNXbbhTXKeRduw06a8O284hdX49t+McMF4RHfBYcuoHCscV5LhrHCWGZR013nCuI8db413wiB34c2Nem710hzpjty6zJU5Z4"
"QCBWDHag7u51PPHnEMx7V5U62w4LbTpHXHnLPPiHTa6bHy5o1Us76BkKuiob7anQQ1JmqTG+ZNoUtM5M1FdwiqhsuhM2hUp3yBRciOoJoYDsqTFNE4c5A0KhaeoqgLgUGAFwR3KbVVFI2YKYCuhQmo"
"wpjVCnLKmap9ViKopLVyTRPZFWp8FcEsoA0qpEqsZKBFouHNFFGik5UhHEltqmiuA1klFVx6UriCmyeq2MZWBpidXBNDPBWCywcsbabCvqOqikNDrHNWakcwFVoVRTUSe50K0gBdGa1FLRXJkrOdcV"
"0klddFldAphRV2xyUyqmhtZUKaO4ynoQ0phVQvIwdCqLlDgFHc97bmAFPXBQd9bX2hlCCaaJLQRQSztYYjBT1kiUiCWex0sMdLaRtktFC46hTBjVbZVTBTVcNFhBJIOOq2VsYZQoNbC6o6XtpqmXTG"
"ieWOVjEJllppleGxMcYHJINTg0NurPMiislSj1XOtRFIqsL1yNpSRJmAhPGc9zZ1xwUTsRFF1o8LQjHugAH2hwPI-6G1moH9bo5XKlf-zbYvCt10GyxI87RE4oKTVnv-+HFzMKdcLyA8xD0KNa8hrU"
"Y88fAGv79uSyD6BZ9WDL1NeIq4cyQMCjkmoq1ZUDkUWXGFteQGYcbpTsoYqV--tRVnKZpxqJB7EI1ETlV1t-+BxVy7OzBMtfCo+EmVEcsVIxPUwQOe8WOhvItKSEuCqizKQIZ5bg7MTSCGyiLcmv-p"
"6h3-+7DCWJGoPq9RH1enj25ENVEgn-EkG-O7-DaMag9o8jASilJQ01h7MEoXuQ9qICr0DybMvnqt6fhyo8x-clE0jEwoQDkQqNs75OJFpg6+FYo6enxou5Jl74WDpCW-px+lvGzEHI7UuhlAx1C1Qs"
"HasfBT9UlH2bz-+vQ82h9Gu4MBGg1ZMOhLvGT55i47P-oQbzFQkXcjFBOXNAikbPyyQPH4M49bl0uTRaEEL3cnUYYThz9mcizOCEfygHFMqx4-blTEJlT0d-+Hsq2nhw5Us47VXIQMJNRBQAX4Fgin"
"O9gSerdSTKGlTUCRLnnSEJK4XHsSk4zQkP-uaIrJx5CVdCFcCsodDmyfIhyzYyBtRa2X4nBcXI3A2WXliC1UBuEcaISEo9nFm1DOGN8KDTPXbARXiClP-0YxJVm28ujh+2Vmo2FpxJclGk2PD2JcGC"
"fkUaBURtgB0fQEwhFp8NC3qrSsgQUEFavFyMfJZuSvRcud+zFqUb88xt16wTW4lXZnmYyKEgoAaMBjpKV6fAqELM8KCp6W6Hg4pOEETsUvlS+tUkNbIup9XRtyx8IgjZGbX0yZ22BS42cncerRfIXm"
"FDSvInyk978MgRqIJkiYtg5QbMaHC0uZbSs0L5Fg7DFIiGOqnZPM3cR-62NlxXl4YWELgfJptgNgaurMN2UeEZI7cHgJFjW-Iz1zTmeEjv-h54vHgz9wqTyIqCd5lbDml9AJ2PEr5OlWFocU54X+rm"
"Y6D6U2tF73jGIRXHhRSsA1nGWZWtRtzdCrJ5MQHvIUCPDIebhTO1odeB+IgAI8cbkWhxGtTD3mRFY198Ih3tmFQcnHkGSyt-hxoQE-ZxToC92CeJk5qV42MgRNDLirgSyuiguGUPwb04zyb2Z4tDxb"
"dP--5WTUF-8+fUgqZDAm0Rz--vxpmBs5AHlQW7-4fSVZab--HxoHFcWMjhMQ0CexGst5-OysUYwvozc99mu-z9GKbpz0VLRIE0Q-pU8J-NyuJb1y5IgWgiskSCM9TchMvfdD0oDI7+lPaXDmf-F-ws"
"Xx9f+XOf--GsD+PQEMZTPgQohOxKUKgTySR+Vj2t6PKwIU-wvgYcCj6v4VGj1eoTjb0EnLJYKFyB31eW2axx640oZ0wBR2GZ0TeHHYhBtw2nLkmGD666w1gfQMdwnMg4LB8GxhrrypkvLTDEdr9adt"
"qnJM9Oq6yQXqmHbfK8bcXkdqB05bdMlhbn24BEJc8NefHEr2GPOukaceWXaETvxM+MYa8JRA7Su2+G3OWZzWugr0vhRunZuRDWXR9ceYhg5mlr3GJBKO-XbhnCYdGPXZAXjEOFltrzKk+1OOPSRddR"
"12Nuc7iOWvDCGfMcJD05hlg24J2ri0Tpwz6nO3LhfiPK9V3x30G-GsELAuFS24bTyZLyx5QlmvHIseG0oYda1x6R21k78Nc89uCctl0HhlF89X1zlClsuGunCISwZIlEJJyypyzRuOcRalIaUOp5Fj"
"rGGRYZZa1skA5Ct9Mt4jkWWtd9qvQOEInlyx6cXqqjjtE9eGfbeL9tG48Y17RHfnDTjXfXXjcT15FXOD6hgbjy58u1a69d9qG76a35pbmJ676PLO3Gtc2Ks6celOuPBdRTQH4buW1E3zLA4yw0Tpk+"
"uJS5CkwtrPfTiNNYBre++j9t77S59XxNtN+xXm1Yvt1LGSY35Sj0w6BDSEsV6VXh2mfbpidA3xwsL6bCh9cM2ObWfnxwPpDfWG0Q12LTZDw16hxThyxsL7J0nYJZa9dNOsuk8Laa69qcYxjblLHPHn"
"04a8V4abLrXsvXtijaZHkopHIyUdzIKILajWzvGYBlROkpsSylloxBDBMR9TET3DVDbNFVXOVMKKrYQpCtEU1po6HNhjFTFRMW2MDT2RRVkAwtUUaSMthjfQIkD4j2HjonFMCZZpKHgsuEItC2Peyc"
"QII7lwVpgpstPBbWkqpHUBkldK8TZERRR22GoVBE+do5KaLpbLDluZXQKQK2xLihhlbYlq3GgutlmZdEdFIaxUwKaaCm21gF0wXOA9DMFZu5IpcHm9TSQQqsHzZr9vtZhJ+9-wcj4F3-l5qHXkTWXa"
"U9+Hnpc0JUsdb-7UXFwuTCfAmq1HtXkIkqVl9mmFGH-V--ZmBryaH5GWLofm59Z-861LHBdDhZmau78IX5vR2SaT5WM0D8xhSZg07YgQtq8w0JWTTV4GdNdG0sP-rV1HACbDHBqabeviYlogyAkpRn"
"4qYljLJWGlnEYDpoFGWRuJcbUwVcFSUEWDSf-Q00T-pxJskqFBK0Zi-pfB7HpyBWmJPP-P6lLLQdBwopx5mY-6keQyYYNQfm6UaynzJ+jTBTEDONj1szIR4izOA1f9KwhFol3ij53iyqKq19SQXxPW"
"xrP4R7AhIfMn5VoOGVADtwZj2cwKXa+FyI--8rBMbkiFKlELsHVEykogYnP7sZSjvLiM1d-kQVyWGqlCQLSGsyAaengzUBTMev1sMZ6lKaxLlE6HVfwezTZEyDC3f+NxYxXyqquuDvxJsMIqQhE+MR"
"ZBpFUx9WKgEuxaR35OGlwR9BWBnHChBqYDFHK4uEajSFJlWc66WMrI2oXKVxQE6pxbcZjSTr8-CgTn8fSF+ZEFSK58GTjm6vOwKAGdBwtV-u8G3fGbQYHGcfLfr0RfrSaOqm+LIiUoeLrdaXMlkGRP"
"uDpdmUoWBiR-s6Z0hOn0J83Yn0hPRqwqMdwpNoE9auV6erWxDEcjpkMvl4zJzYyG6GV6WfDTDMqTToZhCTCpnZbMgXob8PQ62P-qQxDEhhAGJKB05sYgtMGctyYdFK1SfeykAd38mNHPRrIcHHqWAb"
"yaqbo9HJkyfDr7ypR8nC+5JdSXwxEKBoml+0i1LVEc1KRZ-xtBLvqfNySYlMriyqMgAIdKcWIwI0-FtcYaMQWRFGJNqNGQhcYOvuHUivewZkVwcUPRWZ-CsFwyjzvE4HX8L-8ulayNyjAyse6Ti1d2"
"a9u6-wNYnbgUM5FQ5dEfTtHvFjkcpBZnuYx2Eh379lU4n+RLBhm9Rqzv2fJoRLnErQZ0NhzzABEacXiL2VkbE6AqBQW5NeLxa8pw-kc6r+7wEHMjZNmeCGULJwo8CEfhfaLJPj71Em7VgFi9f6nM6U"
"PVo2DdBRZ56Tp67G+nlf6FPq5MsZNgmBJfwqZyoRRKeZ0+l4WJrxRv-+dSo5GBUuRYxWJlVsF9aSDi8iSh8ynm-XSGLTSvTpBsBwsIqBjI6P+pEIJabk3SalxtYi6OI-WsXTcahdSB08RnP2b1Z8-U"
"qUdsqaNnMXz6BICv-J423T-e9Ru2t7j1+Gw6+cN--ciH+d9fIf-58W1mRBeuyGHwbEMPFg8uMVxwBuPM-qhrOxqGlD+393rS4X9T+-hWeN-JyIng9bAg9WVgLY07HWfQ9dEGHO2fW47vrqGUg5cMsM"
"Oz9T1PBTJ5Uz5lfYN+mGsLTg2YrmUcevFcLxxTQpU7JYhTheOvLA9MbY7iOFcdenbjlrbge-NcWjxbYOfaO2Zb6uXTo-Trku8WSEcKwrY9ZQ24QyCVsOfO+nS8t7ctetuN7SfOj6dd16TK99OaZhPn"
"ltxZdY4j25Huh4DbpLHGCl2QnLjSN67Y1XtXrpplflJcusdFPK-WRx35Xly26YPuy1127c6JkNypVsOnJqaTtpwHtw52rTSnCOPF6nhpC-K-a+lx48dMW7Y9ESraWwWxaRzlXj0nPnTFta5FxXtw5h"
"tvUe1+PY5VzDOfIIdcVO89D0168dKnhi3TltDrny5KAQ5tfh12zrzeGSZ7ddsmz0ApH1tjn0yeIFi+2sdcnlptBcLrjn0641zpuOkA5OZFHSeJ15jLh2kKWvzHnvLlj26Ztwhw0zfY9TNLEl7AWvGe"
"OPDnYuT6pvhNOE4BtsGHVMceHDUNV259pDPQteaDhLetQgHXpDHfPkbdOWBSlnIUTSTYDbnGUc8OsuPDSO-QdaYUvHtjtvRuJXg222BolaB1zdMbhnw1TpxjeLya1MOWz9qpz6jliEC5ZVDXOtNQ59"
"eyYS663153rsYc9tOGjBlyx5486894cpO3OCo9LcMY4takeMWp0TEI9Ot8brybrhLEZcnSB763y2LUZKZjwyugHc41Q54UgVQNAiWUVxJlpiVOhLaDQLifWWepAQUEktsiUWigdyKHonrLTM9rYKQl"
"W+MlFo7LG0Q1MmgmVUOiFgJaXTzQRqiYFSJY5FscdZ2vrtMiAk61TJsorJcYCTV3CqAGhc41tiUmg0B3wTQsnpmiMYVA6QxUPXAlEFlVI0sRXAGqI1rXLjLFdQBgY2PQI4pQDcu10b3WqBcgL64o46"
"lkawwFQ-+9GGN3L5GqYN6wfa5j2+FXLS--Cja-A--q2UTsbUJlwkbhwUDH9iEGmfC+dTKaAPGxQ0M5-YgJiSztpZ7QP-tVNR-awMoxmkUTCUr+V6eR6NbGBFeL+n-67IUpeABZ3+rgYCN+rwBBG82p"
"esW-kV7JhBp6R1qqSMYHGUzXy1J+BHflI4-hNQKjHgksRHPJ3hRpSBkiEdJizhYoJlk0JRQ74IHcf5Nz86hrIIV8besGUVNLQhKNDiRS-ud6J1-M4VsAxpeeYfq-9nfU5uwks418nRf-0Zee8LkzkV"
"-c4UCU8OFtsSRWj5F1CJMUnEU561mhUR9iMPSIEBVPx--141JPf4fhyKKhl8KzG2vat8FwpzFnHQCuI28lL8-gyCr-o3voeP-7M9lZ8CJ4VA0jRdkv9SAPN8f-1MLICOPU0A6sO-harCLv6d8wriWb"
"KfQ-97rZLydAIxOgVGTWHR6tDDBhQ3OzdIp9K2n7--r5BZp+3iOcHIOJnRJruSO2FVxPNMo5MNoRzAvk7iW-4N1dSFfaYoS96twDFpIyFACCgtFYQT9YFwhVyoNYAVhySoe45drp6ZzAu+Dp2y5ZMA"
"+NMkEiZqZzu-qff9byN8Oq62EoPN+RnKka+z+aIeJbf-5lGSua8FJReLVuK0naZvbikw5gsIWU6PvTObms+q+tDCQzMq0bxv-+hDhnXjZce9T4MK3FxFS3Gg+JV8HGrIukEtyEZpfUzeE-b0vD9L-+"
"fIz71vjz7gpDg7CE8C3IF8--j8SXNBg9xTxyLNqazA49RfsluZJQh2jOYmuwtfO-9SLrd-P8qlLhSTHlSyhTycIpW-5nTjsbu3gH0Zf1fC1Zb3I7JHY4fCPk4ESgFtBWzrkH+1RaS2r5iOChMyyakE"
"bLs-9yvEOjq5ozYheCKvbR7gD4lUweNPoSQak8ano-3c+OJWkIIgbmVlWDcqG8zL-K4H0fDCsnhXy-9b5OGalTsFNQ+Fcf+RlVWOVoIxsLkxz3A5wK8JE2A8f+Zrrt+-X1FF2-P-y4YEizoRdOh--+"
"3KgdL7upe7eCvTTVbintS8rz87wsKRRTUKGSx3ifdwNt-+R7Pg--F-BjrMRE3rdAfSjWDLe15KBv-EVvoRMIzR9LLDfR6++8r-Qk0bsV5kFxOAkUXN22xKVnCp7HJvyzGPgkQBvKKgv+Lqcvgv8Tfs"
"fk1s5N-woetu68BuYTipMwN9fGeTcAy6Uqx4WGV-+jXWKSthkghX9DQQJOElrn+t046UjxBwGtwm6M5kbtctTyYtrHOOHRNcF+jzZvu5liC2CA8c8OnwsUvT5-h0eZ7f0+mt9rb5Nj3fiRNqL-RyKf"
"5vdoP-ZxoHij0Eux2nZwTWVuFGneyMhFChVBTh4+B4Guser5WbJvtz-2Iwnvf-83Hr9f2edMUJDTgz4YdePbPDLOydMwOnJdcOGYQwgmOZW2s+gprxfp2wpz6E83O+-Tj2iVOh5rkNx3THXTnzWlkc"
"8MNKykU79Vr1vPRD548+C4cN9OJzyvySPDeW3HSJTjrrxEJFQMs49eBa8JvxlwGjBo4XexUwx0ptphTgVCpkOUpc+dkfDYXGXPPjxj1jtpz2DGuu-Vn24Pwhz5004rS7V0y1o8iCHSGZcz0wjrwPpH"
"S3NlpRrjueksU16PGR4dj4cLtJn452t1pNa6SlHE8udOcMgtwiKRXPLAYS4lw6Yv0zrLflZd6kvHbkup0Ad8y63125aYP1PC0c8s3bXbPt2TrpnQdO2eFh4tLDCnSFsuuGM0KEc57cJ8Oli0h0z7ao"
"2gaQ51edeMeXbhhKbhig523t07WOr0ma5AG5b88JQvXa2-E0vlmga67ch5Yp15RhvSnPrpzy5VxR96EtNMUblz1hwkcjFtZUtjDtthYca4cq7Hy5SzkjvDinOKpp1jv1ppaOXDdd+u9rc3mvTpjbpF"
"efapZK3Gi8r4PjCR6zjs3UuQ1zwZ9eIThk7wu8OAoHBNuXXh0s5VPe8MuGUUcLHvJaWYufbiqsT25vyJn5DhF9dXhry0w4zz1qucM4ttwpyXQ+mM9Ml7YPZZ5H0jXnvsVtMcN4cuZ0fLWE4g68xfh0"
"ThfW3LDtHpZKcZ9Nc8seVzzzzyhz689J85QfTpDWI49h03onaYQ6R6b8esNW5nLYbz33bn2lz00lhhmuj9I6V058uPbRMuww58QG1oHhxSnbG9Nb9ZdrQM9dCKdX1lsN+wVqd+BdYTjppOgwq3Gmmx"
"TIThzABmZoaDBIT0Y+oa9GvaTBw7c8CLnj2rnpEJ89y1xqttKYvhDpsSYY9LZy3sgcivtXlyiQlXPaXJucJ7dmz5Y0y6dGnHo8+3GwOimsXmKARDaVlLgRD6pEZO4dXG5yBRHGU2u4X4yIwkaQQHbT"
"cSERPEYPmawrEeJ+tkWTTyLFIoesSv8HPIUKdlXkiSAGiomN+gpKovpjaCzzMQUYzdtTCejPSA3+fzyDFkjEA+y+go44+TMpt8DdOKlIYlCJ7Hg4wz0qIJEU0QHEa+OxlMePJy6FKUHfpMAMYAFFwC"
"oOVzl48No7ojBxucFIGWq4ECpxidgQwsHngsJu7qkLR7T298LqkzG1rgYKGJtxO5HTQagrvKY0C3M9kyt4--JRiAoxEQSLH5aVfvqOiL9pQEqdkJkkUVXhiKWC4C5tkAVo8trSeAx9gi8Kx07KwQND"
"6UPyD9JCURWz3CRdYIU0BdPkMDLTYxNU-cxqAStUJ5rcFFv4rro9g6fdXf76isZgjjMZDAcCAuohPVzYDTdT8dpalVBRZJMvQnPw+ioQzs6E2yxjmY5AOqxNajLB8FAniTkLHWV-4+BEBMAN+6pycH"
"hEkE4z57I0JEtot4GdvkDBDdUspFCFJcXUImjh7LiFOTT2BrjVh5IPQ5pYI0ALIIaEIEDRTgq+Rih7AAIgjz4oqi2uoA4xX1DMDYWGNrf-IzABMVv8Pg7MORhMJFWKiJQbkgyBfA43BS+tzQObXOaN"
"mW-0vxUbDi9uiEhnKh+WtMYAL62FktgZwCMLHUJDIx48CSiTG0ggYoQgznAvJSboqKShwAPPS-GvoYQMKFrYxcPOxlbb+tbUcOSCU7f+bFr6+YQslEB3-2626-VxPM+1-+dAYOYd2suPXakFmcR8Sh"
"P2szneVKvDl7guD1z3-an81S-9WJJL2fp0Xjfy9yW5Gs-Wy1pl1oTHrYYw7oCu77WWogtTAN8j-pZ9RwPakfB+HOSsPPpPYleK1dol3rCDDyBloZb+RZR3-m0GGyWHrtAAzrOery8NMf0Pxbs1LaiW"
"QMlArLU82Fh9h+Z1rowAWdO-bsu7Vq-3eFcJMw8JBe-CA1c2ZjflQub9biVBvB3+UXfs-5mB5lUvyeow7M1-0unxme1uEu4UaMfY-7vNZ+VFDjFosn6SPSI7uxwGvN-md7KqCtzkFsN--oyCgvqUaf"
"EpPwIF30sidJKBS6yflqefn6QUtRgPar4HB1Lue12TA-uYioqkVkchFgYYBXlSv5EFtfLUiLiLMAPq9CXJV6Crp2J9rBKfLwu+i60cQ8Ny967CMpOhlrnU1FXNDuADz7maUQBCSIkhP9Tu44zkKVg8"
"-GPB5DRSisgFAZY0f5WcDxMQq6KUjmlqQN6iEQtqfWIyI+KibtIxAuYui-YYKGsCk4haSwwyMGraLxNak7OQFIsXX0QFAngsjL+Vw15GpoVCYNLU0tBUc7feTu8fh99ogfK2+LCvf+0sMHHonJWDAc"
"tCeTr7pTJLBB5Aw1HOE+qzaVzk5BTo8RBkkVWNYYymFTnJcdhIYRBP2VTqK1-VxtTU6WukdhZ-K2k+XDC2-IZE2N+OLu1mok15adMOl+ipvx64yhy434GiSZ+lK9OkNy5TjdpQgMctOy8a87n07KWP"
"ToO9OTA2B3LLYKQx40DosVFNuOvawuzAm9ux1Ox1hCXGVuW2QNeu-GRTGvYMyjLUZZSNbaZcOtsBdrcb8Dxn15g940nNBrww2pgm6buPS+WF+mtrcp8u18r9ebRHLPq0Nej8gMe0p9nthXkXK-Lhyn"
"zrw14bHjRodh4byPl2bkXXpyhln2fSIrylxW48seJ7pt16c465cumVhmlKZ4b2zgGtNYDuJ9o3mXMKLywiib4DhyLKc6XC8uk9drW5Sa3bjwlRr45Y1h23Om92r2xpw559cDpTDjvfnrzZm68cd217"
"abU3iHXnwbhpxIL6bzW0nUy3lzmqVtz16g3XTAuVeduPXlwzPDWI1dcsAtyN617OmuOUn01x350EeWnLtp0LtNqU7SmfAduQc2zSvOSimWqxs7YSDk291qA79ETE16b27OfXhuFOlz6Bju+PPPHThr"
"LEZY67xponUNDy5ux5npPDILJ2Y9nvG3SpWUpUtLpx5ryjzp26XLLnTWgtXXXDTtg+mPLOcTz54P2rvjXCr5RyLhlNteR3W+VojTLhTEevHheU+TYcdzznTaYY26yVdlidO2EteUV6x4LxfhIQ1sFb"
"csIFLLfVw7c6SOWp4tzzSudtroVUhmJDGOgVZ4DjmrJcysUlUbjmJRYxSkrjVSyVBLp5BpoBFVQg1YbJ7KGojICuGieqg1kclthYq5bpU1UHTACVNkFNr5aRDkQVE1EksFhxxWARCqehthKQTQQKI2"
"exdhQVVojXIMoZmPsMi6oM4YKKT2LQR9j4CrmTG844xje8cSEGhuIxs85bUHJUsyqrK3zWwCsqnnKUR4rCtrsAeY0QDSx21AaeiCiet0iXvL4hK5GFufLZv02aTmDlE9SYDoJurxFq4San8b42UtIA"
"fjGCrbgtCu2o+qnhYX0WTnGWX4Ul6VS0CS87Ui6rSiFYjLiDF1B64L3M+cUTcTyUR0hpvgMpRgSSOQ8f-KVRQRl6Hl4f6Woji9I3nq9TC+kxJmNKdAW4nYpvHTSSGMoP53g45Eyp41k2Hj8zXKoS1s"
"eEhwdQptSdLRwOtwzdTOxuk4Jai6upNApmCASMLjk-k7yd0KIhNvfXAatDQSUmImcSylxBQnrb8CAFDnSLS1GgLHtP4Wkuz6bQp0qIWKdlDZIz5WjKcTS6IjL7FRsxLjEyRYw8KT0FwoRistdiJywu"
"81FFHgmGEtg9zA5kpet4aDRYxv668Jx+suJGai9pgaVQQQhf7Oc95PfnPVXz1cxidj1-nMnDEso5uyj5aD91PuJvAZGy2nwfTMULMFXun3Ag2kgeJPua0r4Eu00DYfQ8rdL2mdPbq5xeLgWBxG0DYS"
"vCRdpY9ChtSnKkm7LJ0Bst4zzOEhXs8Qcg65ItCD1hfbxhoeTw-V1UerphAuejgs4RFOrh7ooCnMK26STw2cho4CT6oouP1phSOJwkzgBhzORkRkmC3gp2r3s0S5z5LCXgHoyoVxXrozNqWHk4LxkB"
"e8FiK4C4-abMZeW-0MP2seGTSQYSaj3eXelPeEwJVBeKpSJFWk0RSMaiiu-cvJpM0wBMU6DIOdrmd0eAqxeeQBJvnwsCEijv5mCxQr6rB34vyeH5mBksN2fx01wW8mpyQNA+49TDoxw9lOKv2EbjpM"
"wx-MzsWcwDT3zOWAQhfSZOv1yZRiujnC5MV-ARRKu7uYbaOm8rAmb0PEwepr24gsO6WqxFXgsIY3FMTpf5myGRmKKT6k+h81Fhibhegoqx2c2SgC0DUMOUIpt5lIHeCL46RquQozZ2kcbmJ5WqIH7y"
"Sr1Dn4VCs98LQRehzBrJyGFAMewu9rbG6a6UQgmKAKepocQmtLgveYOlD08TL2YyEhQl0jHW-axJzc3UuM8HmuJJEt-CU-xMmHzCJfBRxEzGzyBm9Lg0fOT9AJDGF0LM2EmHAOGPhY+JJNBAyUyToo"
"JvcfRR4LNWyEwb6eNhgn5iGqJMi1CKvHY3O+ZnwC2uu+heGzFBo74EBF33WmtXbY-NZ7v8HNxqFi+SweGyEO12jau8IdJ6fBaaixq9RU3j8GZ+ayEmieShx39nAPk4pAfUaCFaO0TMNeNBN0NJTXs-"
"d2oSJdXRCcTFeKiJt1NZKpTiILqvrYB8TkZOFkQbdnN0BMJOCErRYymkJFX1xS5SGNbQ2pyIC9XDHbDRMIh2k89k4KiTTH3m6s0ket7jpOjwKA5uKFoGCRMxfMR77P9L43AQMGnxITjWQnqxHREOK8"
"BEHOUz0JO63G7sG4T9jkuCmyWWPHsbmlZGNtFA4O3PamilZ9HctknjoeJCxBAkgkiz2Wwhfw2KN5XwNxNUon4bILrPv2UtL8TyE5ChWI7fLTfhxLhtjnn24YK9h4ywy7cc54cuJ0EL5ZT53xRMKdnw"
"TmHZq7LePPls-CvYcHKGKb7147WDiMeTdtNC2c6FLivUcuVpLCh3qUOk34abytEThHHQljDYHhzUcuc5Xh21r0x6cFR77bbUisYBrsmeek3vJ5cE5QxhHKc856ozJyFt+s+UlLt10PLhqxc8cm5QtW"
"Fo8+UO1dCvDLfhQuMenGnS2w7cu0Oz5nXLfbbPoduOEGjPLXlC2HWnVbEPMTmGLL11h0zzrDTLHLTlXekor2DXnHjXjqWj8NuOQdlaenXnLXpPiu74C81x0XhimlKrlHkV+nFJcOez9NsecsYdI81P"
"I9C4Uw1zHBNuuRZahs-QNzlvyvaHPLnh0bd768dl666rfsmPauXPfDny52DVk5bw69eQPNNNu3OmTqOPbk3A5YS060Pa2CW6VSbsqTxl04Rxpztc7vwjod9ulOXLojTU3BuljMWyKKdrmqktllotmR"
"NSGOFq5IXETWidlZap0MFLBTAiiulQF0BE2ts5ZFxosUi6NxoWpoNNLCg87itW+OO1jowjMWokSrE1vumriAqNcUTyUQ22KQRYoYakXWKhIqlMQECIy2wkcToKEQjPbU4lpD1MRNC6Z0tldRw2UtJR"
"agEMyaDIdbMYbLFgicN6ZnMYmsdNlQBhGCcjj0ULrnFW2RAFlgjiKFZZnURpWma5qpRz3HAxp3xIZa9r22qksLDCyBTYzrtIUUlFdS1sYyVk0F1ctKELosbIGcgbXQAVCGwKnuA0K0OnLbQmoTY4YS"
"uhjIw63uVHJCRC4WwxIoIBwn1EdZTbDbNOwIw0jmVaqyihSzIjc9NAww2RywTUTVyMtufGap9zQ0IdOWmiWIiEuoYIM6mPFSIs8lMjrF1VyzSKhY9QIzpojFVY6KcaJK7J6bYAUSzpilpOWp3u5r4-"
"CwHiOPwuiYC1jcpBGjET698lwfk56Ly-bYdGRIzLjhflqUD8LUPOYgX2Hc7q0bFvElvr93sKkNHlaIaH7FofPgzS2pT1lVLs9JrbGpp1eRgru+oh8w1gekvFQ9eV5EcxBz7nhoY9SEL817+Zd1gTsH"
"XAnWg6FM9LKKxCU4kv7acx1QevZQ6KlCGnX5hsJmElyWQRpK3dPBeMv3SWOm0KLzbJZrv5KW+Jwe+o04GuM3+3jOHKR3W6aAEFoZIXichDMS6if9bY8BLi0diNId1VzqSL4n8nsctzESjUMe1d+7LB"
"Yt5vyN8Ika30QdUnKKZKDZ6NyOcWgkij-Tixh3N4YK9lYrIRxTHWCG4Z87M3F9GUwrfm0IAnifBVPksjU3vSeCqFTppSGBrfroF5KYPXkJiAb70vlNZSYuCb6ojzoN5GgesyooluI01G0jSIpmZX4D"
"Iqbgpq5CoK0UvMhhtPIZd5eRWEwoq1JNtEBbpKDKil+Xo5xP2kOfhxOq6nG-XYeGJNHLc-2kqvsKkATiQ+XWWJQG4kkIVcpxfBd1BbuennZQ6esCuoVZB1GKnmhx0Ei3rOFgZSrzjU4GN1Qhdtvibm"
"MBmursMRkQbw+Y42nlKiTWetwopqDUA4aBwicaWHoIVx8+THt1sD7oMfxxEXPzO1icnCZg8RstdM1ZZUK5WxJsHquRIBHuJs0EoIlWFuiyBNDFqUmWyxipwrGaGzoiSsPApVuqkctRvgM7iNGSQ6Kv"
"0ng+q02DgBn1nr6RgY4p5ST0XLTPyPyeEenscVdayVhaUFlt-o8BWwfE3b02qH2uw0-L7lZESmn97kBP3-Z4Vl5O3bKWA+Li1F5KynWoolJPIkxgQzN1PBA1bhw1puZhRSQEkFGOU99o41KbfecF0U"
"+4urJQPiQjHB0gNN5MMJl8JjM96Wu8DfFrwcOncafU66GO7hyAh+Djzx4f72PEv2GHbzDT+LWWMXeA6HKXLDzlafA4Ez+ShwuaYPS7zW3gDrSVj6++gaJxcCM3GEqZ9cRtkja-2GyMXEfycvNAgIS3"
"iPjotv7TBi-mLxYXuav0kIMXi1jdy4THY8iCdEdypcCbXKFEAzWuhqU0kkao9E+zhoSWfb2sjYAkN2F8vwGB32Fq9FPdzDcHS4fj59B+u9Py+okXE393sPS6mSKEVCl83kL2E9dfuDmBzs+q9FBH6f"
"RKYi24v3g+v19fzMxNsV0MmwU+hXLcjEsvSPmaGq8fK1vGycAjYSuDRnyEIUISb4La032k3IKHaan4XxtL8-RQMuqQxFEIGI8DMC9El+F1VjAIWFJnAS5-eqiuFSXjrCyGYWNQqq8BKSkBnHH53FYc"
"xSTb4-OYqK5DGS4iMg0hhMKmZl0eY6+6jgbPCY9BDM3g07Uz1WwctDWo5OXHHcVnhLZfP1f4mPGiMndBCULX4GkDHU1R-x2spqgKy18jIABgA9AmSJy5tBIVAdbkDaQ2l7L2AdP0qyxz8FLRS7oI2r"
"rUXh8BPKOttdN8sM753vOvUdt+O+dtJ7vJQLlzx3ZKV27S3wlhzfA65BhfjzuOfa9cG4xTaddrZU2hDbderS6HvTlXfhg3anDblDlyXOvK3UmmHYX4aSHltgFpa9swNLyGei8ky1z5dUx6c6VG6dtu"
"LHyx25rv0AN+gSW7BpLXixYYRlRI9X6ZKzPGcM4pB8Z6674bZlXDoXTsYY58OnCNsD37abZjfqxxlCB4Wz2l1LbkprhGXE1mmXGm++W1Y9FnxrNuOE6a9bctcefXCs9OvXWGXMUlrtww1fKmfAoaR5"
"CnLByznYSUG4YULh14vfTJeHDS7YaApyjvwd8unG-LC22mt5l0bhDbjwrksZdiw24ajiWSLzifPLcR7Teo9N2kVtw4NXhlMrzLrzfpkMQ3tjLkdee8ep5zkuFo63ZenbCLQkWL4SPCUo16ba8lxw4Z"
"XaxZ8Mdy0aVeOrmm3UnU06Z8lCtix45ZK3LLps4X4SyOq05cm3wSdYNz7ZyBOVi7bFoD0rvOp22qNq9M7PlxPlg-Kmq1xWnW-HTPR0S1aYRlIb2kfTO78sg5hjo-Mm58OS5VzCQ8O2UkwO6de1eWPX"
"fW0R0vw2jrxtjtx4lxzeWdZbJDlnSUbdYdB4JxTbWhWseU0S2csOvFt8OMy3wvHblHMmfpa2epF1ffAZ25UtkW96vmUcXW18Mxc8WcNNMx5cthjrzLIrc4c00yzrSWPTLPqWpQAcCPkdQHfrEnpvyp"
"xx6LDPSlw0UKdC4hiwdaaFzdOTgu-TcHelcxjSukOVBvnz343LktuFYPbhimzBwtDK4QPDbDLlfhCzbYqfEJnhM2107U6dteG73fp14nJaFyl0vPhkPQck0nveEzfBcgCj60EMcqceA88w3TDGT5Zb"
"l0pneG++o7TBted+lON5Sn14vDo+pY24qeL1v6jzGdwhHBWHTdl7j1deTOp3PDykM+Tj4suINdjGSNeplA7r6h5PCie2tElCb9rl1gatu4uFxG6pPhNKiFnlibxFUaOuksghaRxX4bNfL09k7CjohG"
"hZtMM9znNUVmfCdkbevyEXdk9hz-TS6cuA0OYQjNRDEBkMBkuswFV8F5SU+EqrpsIljJaOoFOtcrx1fb7WX15N9VNJPi8Wz3gcT0QVmSTC8hTM2fU4kMq0e93yvQ3fOkaL9JN8dVZlCpLXykoeqfAd"
"lAK6aYBT3rAoSB02iG+x-pZEqTMKsDdkeu+B1u5sW68N6nUVN5qguIpRsuwGIlEnkzcDH0TqU2ruRnVJmFZcLCEQNiXmyOGJHkZD00yNAaG13pL0HJeNoZOJ-L5bXZxp-Z2Op++3XF+O+Ikz-bx+Dk"
"e84GEKgGMur3UZaNyOaZDBAjy9FDSTNn-Y4+j8Xi2dnK6cNpuHQlmKuDjqJL3s-SzbHWtI0VaZlOh46JCMWg0L5G3ZAGm8BQtZ4+Zmtqvf6vsryUdHw5eitsErlY6M07aHSYBS5jIcPM8Ta1rx0PhI"
"xoLtasTip2P6D1cEjRHi9NCYO4eTyEhsw0cQPY9HEpBhPkKKDpwvXYyK52+19tvcXozLPn5LAI-O51PyX2UXRRZWjJK8OctUa4crX3+v54OoohvsXZXCGsaNjvMwa42-qpkQNnhK9EWnPRyIvBwUwy"
"9zQ+ZdrZuv0ilkLiVvaQyAlIzFlv6hndNwFu6KoyN+YxGezGJjELp9rCsD4Os0kFbWfH-U9XMsLHIOgYvm627IYCp0GM1U-uLt4LZl-7TjLPO8WvWXSeP4G5LqvhILjL8zeGxlSt7zGstnpbm5JgLX"
"hDaUIwmZ+pjI0Oyi45CKYqWNkLNsR6KYlSTVVnuLWV6GtcPIsuFoJXxMrw0AhgHG83XdjCKyYvmekU7iWPsTsV09-kjj5mjLnkfZwIR19m+Lz+h0oykXLQuTr8lpKq+Ux2K4PO6ZwE1zeZ3empAVMF"
"bCYbD6fYLOAt6P66DuQ64mE-OtftlRx-8L8DXltDLDznKxFvGWM+EudnUxvJGeEB5QyHrpPwkwRVCFvdAm8mEaTq8mpZOW6qEjAuJzI1snpomqk29NpHDm0Dyl8rz2SpMfAc7xU1GarG18JWrby-YY"
"nY1TrafQzbM8DiMvj7A0punxUP0GYddwAy9jEisgjlCzRfcOdg2h7KcZPwdyQKXxky7CaPPA41IbOSe6i7Gyidy4yI4nQ2iMQDn9BWMLr+b8rIMf0dJKrXSQDKzcQoZCswCpGF8ck02yE0Ww8NttJ8"
"JQ6PaXzi5BO4QfuECe+BqJZcYyXxSt89PSEfkHmdVjMM0qEbCM0cJK57kNjAJ4H77J55kLHx+I46WqQrPCY7UlGf07Kw57BI6fHbKkU20s2q27X4P8HmYRyljdh0PHYhawNmkPOwl54apCZkFbuAam"
"X7uXA0CQge4OcAmlZ3mEcrltX1vBSxNKo5kb56+e1N36+1os2V+poqTsUiRlFlKAhgdDAqawFD4G3TPonGh7HDfIg7kywQrgomQ1cqB0mcyOylZ7rLboYJ6oaJppro4VyQww12HSsUdr1S1z0ylqA4"
"6YlhCWuhFk9o4YmKfSGtFEKJ4IpKwVFogoCyM8YbaFMtWGVUobIkNgkqLO4jxPhtosSaaFdg21DAlR4JIRiibXQylEz20HMipUUVkxpRvorpnrmnBEaBURZrRFU5CjwwRvpPUQ8MJ1pab8umvLr2jz"
"HkNdG5zz13DsFtdqw6Y8OAsPC5ttzrxPrEVPqHHHHgeWmfHjLTbEcVSoBKrYc4XvwsJya+tutN9+ZDar2u9OQXr0Hfrp2Prgtl4WiVyYb72Ct8dDuPEua345Yx36WXpw1nwI8+m1cM4hWMt+nPPO04"
"TCPanavQ63HfhtV9eC9c9MOgZJdzjznx69WDPDqG1w0HhqBDTQL16WLM8uSc0u8RzOemRczUtuYFj1n146cZKFD6t0plbqHXcF6PLdL1HR+a8g7Ydo4wNOOKXx4roMMO3Xlwp01PXjvhlvW8H57wHp"
"0yh0HPHDTCe0N4bcgwz36by5z0zfeGnJoZ9Bz423g3Eq04BPXfC+nbt2JaR5HQOGV+nCPAj1VJ9MAvOyTtbU+EsL8Y4YOGsC01hn0lI9ttpcuum-LrTnxoycZ1y5IV9+dAiUdSn1fcsa49Almd+kIx"
"jWc8uB9pzHa3G+unM6APUt+WGZ8+s+XTPXHPRj3rPlnhwKidLLKWV456ZaZbcb8k21bHHjPCVorlB+hT2yrHlLJVxlrXOeeQ3olJEet6ahiHOAvwUcxlOu-TTJMuEjpg3R896a8gwRFGE9pYcILw6L"
"XthRNlID0pluWvblnPoPK+EsBpmD8sePHscOhaQ2003ntAD68ZBhSnHOB8CDDLtXXpWx898qbcG6XWWVdbdujcc7GWNRO2enDhtWDhImrvtSCW4JLXmfNdlnwzrzy7U5tq+9w241SPHS2mEIyqMMNo"
"bbwiHDtzutHwrw1j0hsvPfjp1153loEd7T346U4j1K+sYFZ+GkytreFMS2yxfTXfWGnDGNacJY2a2XSbZc8o57W4sWL82WHLDkXHW3EhlWA9H4b8JiuWgVz1y5lZtMSjSmsV67T0eUk6F0G2hVrrrr"
"y47anxLTO2l1vy5jEOMNDzzjTdErw4IZsfXgPLtXfCNipjo+tKTXln14DWHR85BPQJpjhsFGvesZw4PzaN4QKNb4qscu3PC9uWdBtLs-MeMz35bAfHTCGeL0PtaD4cH6WTPWPa3CvIXjtCCjp1zvlt"
"pfjV5U450W2GKdV4Sbjjub4NtHbtxxrUehdArlyML5Zo-M9OJ6Z4n2589rvxn22aPCmbapobcu06PEuuTnXhQIpjHHtLmUe2PDhrzN1z2mdx6wmOGKDjYAybI7ZQr2vl0HPkWQaaYUwU88J5ccKh1n"
"c8F7WlOqzOmMo3h069s2zx56Btwi252haCSsj88OPTq0NeWWOuZz2pr1jLbOTQ3WXN4Q6ZwnIsd3de1eFW3nRcd+uQ10pzbfDmxBpw47W0u5dKddmz5ZQxgOU+fOvCyhpzXfdKcMsY8rBxs++88uUF"
"3zyDlbgIPx227SpjXQcuEOY0rgvMQjz0PPTYuKUh149dYJR69OnSnPLeWdOHZcq55VmdRy5xWHRapFINlUi0htpjlnyynlztgr8+SpXjS3Yr8DAa9eEYcOPCmD8ua9Kdq8Y3xNHuHUKjdN9Nzy3Gwb"
"QwXfMuWZcei064D0ZOeMO3PkfbgOt9hsNcMx1y5noIMOW23bhr1KEe3SvPLPBOvEe2eUccceHHlyjDQqrpyrLLhjga13x2S0Q0G6RSZ46hfHnWjnO9Oh4cOBT684cYhuWey3UO3BcinoHbFsr79NJ3"
"WZSal9Uxx0pd8xr2hhaXE34tvxQOnTUp8ZvoKDCOEDrg4cqw48tchanaG1s3xywGhJlUdTn24bvPZr2y5cOvHerHgHQV0DHTXVM1265lpw6ZOlZhqHbOF+QdoVbS+HLnfY8sX48HRCakN+HaXGKbVX"
"Qe29cuGfHtzhqj9qQwtGHKQPyPeli131luHPhpZMdNjQiOD8tWqSUbiPPHLsSwfkZ5RQeJaY0ibN1PmXQ950TJxhmZULr0VQrd6aW3tVt82jv16YWwDtjOHFctYU1mYaJgrz22njxBz5jlToGFBTpo"
"DU5aAHRn5Y0A8d9ZPkL8b5UF9cNZUaZNy4lCy8sE48+tHlyfS-CbRaEF15HwvINOt2THn2TignnCWi41lq0Cv0y36cg6Q1TpxeYbH2XllF0EQ5rbYqQtRDMem-K8uJPnenMr8r8ZBTtmfBOle3B+uT"
"0wbnbDHbd9+ac7S1l02XA48G21jbnnpXpunDd4UvaYz7Yb8KBIpdo6XO7RHPhjwv0vIEd+Gc2XhwM9JDXTfjLC1ajxDTGCGhQnkSnHKm-AQ31nzq-Wud9pnsWcbNIcgyerV4ySHTARheQYc6Zy2inL"
"afS-Dj0W-SWXAn6cer9tcOOyiGfFeceHPDtt24xhC9+m3LLtJjveJ8rw4rbDlyTtphlbps-PeaphcUz0bePXTTtfneD656143pwZLcl6dFpgPUYb2hhOwYV42pfhDHk9NY9N78epVTCfDLq8+Nbvpn"
"hGnbnXfqxdOq2ZZ9Meb1fptzjltyoHbpjsMM8+T4cySmjddMuFx4wieV85QnxTCV9MzRgtnouOOcdtpkqVty5vcEui8M9064dXCONeeD7s++sONONdeGSQz5yM0putcTPaiuoWVxinu4MrYmb0IoGq"
"DsU5JkHrcmQ+mqp2pIlACV3H8icwEYdAE6CB-4DDNDcZRcxCYxuZrXbgbjKP4eM3FR9SsbeEVnxExDEtdcLNSaGEhAeZwrncKjibXv8paKIcvXodItPda46YInniQNtFpuGRnJ-uKI3DMWmyuGTcWu"
"iWP9KADqLuIvkiuiyWBCYQwPJoSXi0mDSZx01B5e7-hOjxVsR596aS-dI3k+AwAX4d11zKO5xLa3L3EITzQadYB6E2A3Uq1p3mUw4OdrfFMgnj9jcqBMurM8AfMorXahgWv2PirctoX6MSx01KSZgn"
"QIbbDgXoBI+v7ouRd0pTJgRRvI2kD+B4HG6PmUYcWATf2c8woRnYkczqWFTnMmt4mATskHSScbRGfy91I02GRgD7CNvLDrO-Bg0D1ZX0HDE1gfhs9+skl6au7vScAc9RgEetGxqUKGMDIHsqX5Mash"
"8+8LUxwUkWMLPgkTe+CqZ4wKevg6wmGXlKEtnEOyoYHYaG41NktYAoKw8b97Omi6OBQNAvazf6pjo6czCeeST9YFa8P7n-Dx1eEakbHDMJBjRn0VIX8mMO7lVbluC3EBmgbwvoGnUlBz2kDCS4pevm"
"OfmLQ4RYthX4AWcJIK0sG5YZyTVmjydD+n6EQRHE6FBjw9aXvwWSfWVxSpSTyqVRqeqfStMwMiiliHHqUN6A0cRUgx+TY1tt-6oy580DSEhAfwdd8V-yZUSPEE4FqJ7urxCRKF4b49fd9g8MoT2CsB"
"4fy0jgxbGMMovG5zFPRiC5cT52xoX2qMj3gK3R2jovUzwSvqEbgGxxLtc0NjMwWnxgi-h7hhOBYeMYmV3i-SPl5jUcZ-lwqNZnjJKstJtyYacUjHYWRCJNzSJQxWDzuXm3AGNXlXrJaaGL8Sx+IODO"
"EgcmbFxTjxeb2MRrsY7fcZ1rGah+h8T9FCCFpZbxLKZQM+k0rA1nCpF+1KUGXxcck-DqGxaKbwOfzbuAmIrt6dwGbCKZjMefRfKhSdgwiVRNX5YugtCPp3P67FpbPUPXj4AW8ZrGIFyf13Vluddt1X"
"qrh8pxaw5+KIwsNQkXlggAWSoucjY7-G9JQ8fOLGXowF7jTakBTWLDMMXcHKSn5HSTJAxHkL8Ke8ls0fvy-MyXM58UQJIVmoaIV8XhVl8EwmSSb4elAXCdukB7omJLRWn+H1lHpnDfc7crKoz6uWOA"
"LMk0JYKecU9r8Atmrh+oxGb1d4aBb09RRpTB-REMQPER51-PUwSi2AUH7WZwe67ktl4U6ObMaNM9wEH0gkzbxYu3Mo-G78YTgPFfQWpNgeAAoOP1-ycJbF13f+dEJBrJdWgONZOCzE3Oz-3VOmY5jR"
"nY7Zdbe2zzOG-jt3iUHEI0U1eaH1ZOvlalZGEUBzP-+jHYt9MdjYdjr3EZKVcKa4h91lDfv4JCyOYYtOFZUgIgFQkyQVEvNxOd5MsajXIvFLhHrArofwEixV9iEZVJODfNc515axBQ809K+e7DQ0f9"
"TVZFD-5F8oUyyWiD88FxqCAHIIUYjaIF+K+pqKIeDjF9z0sITFGeEmQFvoKlh8BYRee1Y1PPusL8-klEU5CIwGIc9g2n4ZLKco8KG4AXoef5QUYb+CPbdC6ReoXgos3Q6tz88VCYUOkOpOg+xoWB42"
"K6YJABBBIFiiPByQ+oSj38bX8LgKa-FeKKJT9HZ6YPfjlm24JdfHyONA0bGuwAwnNjiGTMZLneVtx28dGiQY1swfNkFliycN0h242swpFJ8bVOnZrA9aZpWG11zGGMwZGLq+6HzccVvj+HCoOq4jv4"
"yd8733Qw9CiOOcGzUs4DSE0mPL2F95ZtN1fLoyRxZnhTgM2+RA4q7lBCPefmLkQfA6dRpwz03z4466ql2Df21KWCPxnq6K6ALbEHTXxkC-U1aKS0bnjd8pgcbtVgM8amM2D+ep8+kgDdeV2SQqArKc"
"YGynK8V+e8+g6iGhwukRWJZ9nGetpByvnp6B4bV79Wyz4TGx5c53XkW+wP9MPzLynDoRCUk8S4UnWU4Bh0OJU9kFzRA9ysohyBiH6Yz4J1dn6gTQ1fHpIAB43ZRCgrfoMECAP46VB5EDnbgawYgGYQ"
"0tAda9LcRXmcOboCWqrbgLof1AEkvoIhCXROlIksDnAYUJo0wxtZU3BaI3pC7ZVpMQX04UquxCKY7FRAJEY96qbRejH0Izz1gauox4ChusfSt4JGu0sgprselATBDG4BE-MwJc3E2+5hhkb-MVbZrZ"
"GnXxCABi4sZv7GTg+NHsOq5JFJDSnmA7HMc40XABwzSSWc-jtmbA0WnpXWr8NhNYiCQJI2y5oGDCG2A0Mk0e+dxpKZ99wE6WXIu7-zJyZ9hD0tVhnSDfZA8v+hhw2PSE1YcZfyE1GR-ONQLvPxcpgk"
"UyJRHMZfWDP2JLGUWZQwq5MVJuSq6bl2hTVAgqIKbgPAodNyOOE987hTirnMpMiZGbRpfqsGIbsVopUeozq2afAfHcEE8LQ02rYs9LI0axxZ+3iDyB10Fmh7B5BNDtbl-rBkB14dwDgYKWpPPPa7Gh"
"aqJ-oYsSi5TlcziVxgLTHsoYIxiKp+ZmIzST7vKYAb+uCH6GhcXBe7jGNL2MhKubFCbSH4PKPleCSifPR94h76Is5CNMr+qow-3HlR+SF7i-6egj+GBoWJdJCEIJFl-OoXEmVSI7IGBqXggg6L+gfC"
"-exspE0WD+WTaaeN9BnCafSUkXPA8pRjDuY7WJ4tuuR4Ak6ULCU36OlkHjpydaiR-FS5egOlKyps6yUQB6zepI1zhs23+0WA6iwAGIfPISGZdquApwVu4UgnwtOIwXND6aCcnwFtpUSEyo0HBwSCQw"
"eKXO1DE6UkWfw0g8vTQqSAhYsn8uhs2s5SeujJI68brEiEOYQ0La4PAjkXw4UKxuc1KqckO4n5RuyqXxsezYxVDEgKIdT4aXcCxSNDMuM5d8LERL9TnTxExPcVeJfrp9BgCkJcaXsnOFxMUoXoAiXv"
"fzmAQ6oHkf9eYyomPdVGN0PGrsXV6Nj2DeKhTYZMNMNQBWLivypQe9OQROpUdFUf8fxIsMW+GCDzYZ9AFHZsLWH4Wbm1-KPTaOx-s4KvTcjUoZyiOt0kFsQchAkgv9-Jf--W8yhtkezRjOPUl2RT-9"
"+4lZfiB0IMXhp5VLKFAny3v5YpPSWPQnSPm2n3T770hSB4j88R3D9LhhJY+QFAUxkKaLSzIMJViDJATb7TgRX-qSPDf7XDurW3jeVag6mKgMaOXZr-+lTJN6WGiP89EA-94vGQGAKl3P+QJziiJQDJ"
"XVechwie1y0AzmKu8-+jXpixOa-k9yIsJ29yNdPDAgoQYT4bggNkGo5Fk74dH18x3EJMo0sStwXPIZxR1bAe5T5KAc9Tw+EVNWAZIjcnMxRRaKU95HGz8UuOGkSGtCIMfABsmT8VSSEePsi8BKgYh5"
"CUJyZk+IkyanO67ycwjop3oDo2qtPG0oRCeHCG5WMRv4tOx8Uo8hKAy0fhYYF8cjFYj5stJOcwsJQp6gJvgfbYV+ukFgB9xB0tL2Mr6qXs06l-4SlA1RM6MrmQKTggWOExYzGMMAlInIa1lBE1tts8"
"jCZkkAHxLWrUy0mRn7e3rc+B1JfNGoqMo19tGhUA3AoMUBseh1Uz9mOJGoZYZPtEC3l74erwwgFRyqFNM8CYO8hySUHostRxGSJ0duVCMrAIpgMkq7v9nIIQGIzUgn-jMS3Z0hA21j4pxocoTEuL55"
"7TwEkfG1nenj3KR0aBCcYArpKyROq4TZDm9BmLG0O-J0kUifckY4GZ2uGhDfFEAejz1vPGorzJIAOd3X2VEns4mI5U4y7MP7ysz2li82wE+g1dWP4rZUjK1ekBISoLriqvwGDNqUZQpjpD0ROwSSip"
"cHZtYXA6PmFiNOzCFglFANriVsM3kjcb1qqk82TSQdBNnIJpBlwY-fnwlHQtalgWU4pQ5JrtLO4XF-4jcSein0IOSgCB2QWNkV+w6LEkW-w0WfhpqFBY6rfwdbHlccdQ6WfnalmOfqaGY5jjEjZkuO"
"hwgm-ztQ9NEFe2ddigqDgI7iboDrD1fDkOl4siWvxhT7YQGy2pDXrMGYDaUojWGjXrpUIKwaEoCfkwxYBCJOTjB8YrnJyIabAkx1MeHVkUIS2cCqo0-sYEIQGIDxJhmNFxqHKU3GVal-GUYWP4P+Tp"
"koxEDOAIO0ME8DAGF07kpQYNBv1OUo7sQh4tb4g-C34yLDcYDtBbSI3EihMSNPAq0WpCmlJAaJiln6akVAqk36EV9LAnSWFkito3-gpVOZipVI7FohF-7ehj4od8IGwUjVpkolULXDRPUDqkcK8RCh"
"oK4n4JpC8OTTH0IEXC1VCBeVnNuVRY0hoTOh4qLTRaqVcIDaGkIGrtzm-W2iDFyPm-LRkTEnOwKR0U54SqUDaN5wU9UhiH60dfiaoB1rDDxYKSdVjRR-BQB6DGQU99PIUgF4yR-oOz9+LcMjhKYUoK"
"jZgCTOHaQ2Grjx-wktBWzwj6otF3V8Va+JLHddkRrIz8ZobhD-RrndnTLxK7C-5-ppYrPni+C4+X-8jksV85UsigrG-J7HW2J1EPpiilcp7mEi37xKgyUPqiAxhwWI7wnoYigaEEZRxDPkKJ2MxBTK"
"6WOXE9-UMrKAD-5GJHiP-0XFIByT-+JLMCuBFfri8cFN8EYKRHnaULCYb4PQlkp8niGv5HYC4tZA--x-yf-596CpDP4JTAsikacUnVns0EN0H8XzdV-5E+nUkqCAS8H-7T--2IIT2o4yRCD-wAM1-g"
"6wIeHbsngGUSFGE4ZNbFm4cHhFh9wq+ykOwKsCn-h+6EyRd7dPBf-qQzV04IeuPuAuKMxNo1XECqL8yYWvAgnuf1Mv0M7IbXABN83TwcReTnhbae-JKXorpgLVhj--Mm--qy+NmFb6DmvddgnHLqGr"
"PZFTv4SzbEaEk04HLifZvP+bGBsLirjb5kYqwGs-9LmEkXKn5lQMNoP9xDi-lBSnvg-3V24RNnciv8MVBxMim6+T72M-70H--Gkp8coS0022RCNctt0xxehkP6HK9pgw7MfNjNPtnjVbmjhagqSuUT"
"x2sWYqQ8GZ3VFAeh1EJ7rEHGpX5isCHoQCgiww0YX8GFjyzms8p+W--+V+Ihg7t9PxGqVFt6N3n9S27+Myk3lDs0P3UF9eE--KgkBX-gcIYluTv4UAqeCO6CVRQ2xq70pVi+Eb88-jtJXRwYK0qrgp"
"K9tQWQkuCCwDMRqoo2eV-K4IiZEwQhQqiv-Nopo76IvWuexrPctZnwElu14TSRQ7sCsLhHowEahzv1pL4IJGMcljsWGWVRrFfCRaL5lJEQG20pxJgHQT-mzR9mh7Mj9kNdQ98I7pMCjLFUHe8t+wiF"
"H+RFXamEWI1ZUHM9UIqtPn+BBrPp2MUgO1bFLuuG1zkuaTLEQsRBYkb7CPaUjkzu2-+kIZu4LgvwoqUrP+ixZkSskv48EFYAlNKCqzAET6pvjta0--G4Nn6Gm3h9Jo94VF4FcOqTsbDQyBAECF-20Q"
"ZT+h2HUBGlB2AlYFM2JFNOIqr--qf9dJRUFQN-xcc7OawQ+ZAFyYW5bxs-TMzFwDeoaJINLfOaFIPZnt2h-44HCEJDLPZMYrl9DkWWAad3VK25QELX3BhPO40MJv8u2+nOyxSiHIuGHdH-txCSEwJe"
"Q8qwE2PRMHI5zjgf4ACX-PqU7ZsnQC5oTpFhY9Inr2blTCoHFA0wuoNwoU0RU9ts87WYdQlUftSI6qAii9RsL+cVo7O-mq+qZS0qpzRtjAjARA74AP8DRJOW4Qi7hv+G2Ba6xuSxTwESYSnAP1roRh"
"eGgf+bOwH-+-Njtuc4YAow-H5b--wsnHWBqFylbIV8I2kCv9sCocD-xKS4FY-X3C0gRO9WlFixyD7uMvPhYlI2iQAlScOWSitCBCNYv-9rkuFK+US92hIhBS8ewQAQKwaBLH01QSihBuZSgun+5gEU"
"wn4lgpdKGWxUI+JZCEgUG9Je182LMuHIIRJqaoOz+xCIYT--1s86kmc4E--oWAsWWJfFljk0zJoVpU20QJp9Ga0JL8ATmHBNGrEkwZsQLRBBxQgoLBQtt-9KPLmT3-6sXOsYSfeXoPuYFiXkx5B4TF"
"yJr-+tNiyYgST9QiA-w2ZAkbjFhn3-GqhwV2kCGZjMYIOghKNaZeP7oSEcOCaCBgiVRVyL1SoONDBIO5vl6ZsMPmS4bKvORNcsSTqTESAxzIESC--Phw0ALozjM6QYsJBTDH-zfEgiieG1mL15fvYA"
"CqHjTU28GETCwradGYIh7BIOPH-OkzyD7b-NnpJqvKs7swLJFXHvbJGCYAxbj6bw52SFDynON5YUMBf48Cu0DpMqaTpqMdrxDACW+V-0Z61gEh8iDh76ZYvZFNxjL-50HKFh8GfCgBhgkAjVBjySKA"
"DECuE5EUMQ2GZ5+NJ3sS1lA1KTLosBTzaomxGJISkBKz0sVthiJ20jzAV0AE5XLDxQJvCikj2NGPHdMABBOmxnLioj-Urzxw0CbSD92NKlVhwysKyvGLkYUxAqkG9lIMcsVsSR74IZysAMA8LTsQcU"
"rNyzJ449DDiwsHTW4w05VC+cXA10RLRo1oIbGpqYcm8U-8IMIwWMhJKEm7hJES36UKbOqEL4qdIKONi7ZqVAGHJ7Jiez6+WmUn44kMBB2RPFDQImajo5B8YnMGP-2LZO3GifgS05Px+ELzIdtyxUCn"
"m8T9OqlCBxcOSlyRUSCVGl6BnyJqUHRKbHf-y8BAnW23exQSMue6IoA9WEgP9rmiSDHOzWEGjiWBWXAsgIlJiVXFqLJjYFe6+TLY26KmjalUREN+s6E5hv96dyDGVukoMKLOGzz0E2gPFyH--DxpUu"
"U8FhdN-zctowJPNsExfyTQTskX+hJWkERcVDWpE6YQD-uWGzgYC2Fmpj-0cX-8SonXihdHwEeaEQYgUT5okLBlcMIKe9wI8x-1YymJFRP-8ecgka+GwEKI9PQlSyTN0z1HgJmLEBiRkB2pHw8f-9yO"
"dQxuSUuL08Fmm2TuI4BeAWpgqHFElY6gOkXSkykFZI+iVo7+uJnh82RLIUYYaJGFa4iMKcIoHAiUBDSpAcP+2M6VdN-Voi99GQAwiLOf0K4gTKqdgEW3Sc1ihpFOSNDKs7GyBMuR--6EoMi2feJQb0"
"qqLAIQ0APQFotBwv-qf4n9CJCkWV+HMRwwFVCR80hS3Rj9ekIhv-53-0GDvXhuBDjc3+V+kIwpAEkwxNaO+SCs+SZ2PAxDAsUWFj94GlXQoBQ8GTbCX-8n-wdQRfTw3JpE0HukQ1QkMCII3NgjBIyx"
"-6k8EJogxR8vn9S3AxVKqBhWWbIeXQEyFMkrbpErR2wrFEFCNtWOWZg6HCCDn-+ungCCaEiI8keTF+IPf-zJcP5MZFj1JKB-wpf-0v9DCjlBbqiOqgUsccEjS51vkCas3DLUBTPPbbRQxkme--qfHs"
"mgGSExgwiSJkQdkLU9nol00wiHWfKsj+Gdq2gz69YSc-+D--8KFKFWvCXhCrDjyobDkYikBOMztVmckMM7AvaWAXgh3O-+lrk5YLjUbky6UM-CBv+BZPiw5V98TFjJhXH-+zYmCRHAv--xZVU0Ff-C"
"-n2bd0STjDFKZZn1THSzqawCBhMLDphaQ0wX--Dl504cHz5PvLiBrwOvMnp2TZhwQuHQmgLlib9mOAG0T5ZeMKoNrm185EgP-B5INBvrEic-KZA-kDonli5ECacS1ulBdsSG1tdMScz60SiI-+PA5c"
"MeElgQUGulsZFCo0MTWJQotkVGJgZ6JujwKyEiE7MyMSnY3NCia5Kn1kSG-CmgOLivJlGEZjCcFDPmobsixxB+kSLQVZE6xCM54OrblPCr0aICYDZ6MQY9AWF0FE2Qrjk2j-k1AlRnUZISCeyZtJgk"
"A0Os0FwSO2dQPK0jFzgsi8UQEkUnoZRB6YQgHk0ggaDGwA0wg6-Opwx4kQMF07d4ygmaYIDO8SNh34wtGPR4LjJUkVGAQpwobJNyHyrcmKJF8SeXRpp04acEDC9VnBs-PShMo6xBr-JhEHsjYJ5-mz"
"ioqTJ8rNG4g6kRFbiBKC-+DA480cWO08JBrZZH--4V7szh0VGNeUHKi4QwgrLCNO1gt0mNL4wEhvhB3MQ5snYfrh-7fvjCiCKOBUX7hKMFEBhsKSMUPh0yFCfCdICIIFf-xbcWWJUQ4wPr8B-+HNB5"
"ownz+1oh6cVTgsJIH0mLmzCMsgiwCYEQeI1ZHNlcn-ysJDDDCv7B2B2mFrzmYyVF+W1P8zfJq5Lo6Agcb-7wwpp4MEL--yJaqmJ50Pkiimr37RIhp+CXUsXbJTkPZRSM-5B8X-yQmRt6Br8SH4-3-h"
"MxlIZH--DeSW+YhPNw9oX-1ICenN8yL6nKSv6gOQiCgXct3cWowjVD1Q8JyWTCvi8LMRY49LXM-2xg9IQxBzhP+kNaH2zj5h-O2aMEqCusaQJ4i---+AAUvpBQYEdZz4WoBIUwKJ7YGcT5hbMNyv7R"
"Ghjif--4ACF8cP+WhjmrEFagw9GYRJvYnAfEKMVUOxVfq3No-Bq9RcjPXODZPt2fh-ZR-DVIW8IFlEkvaoXkwBs19qp1V+Ne7ccsUApJLhBliFXRopQUTAIVXVmbWUUJYHzwXf--8ABPOoKnUM---w"
"ACo4zyCh4DUH-82kyEqwamYWaV45TDP--+AAbDSUsL4yBRk1RhOOGQeeZNYOdgHxE5s-5u5-4BaWAmHHXUEgtQYI0RVJ4Fs+t2wY6kUNGTDc6L3fc++pBK07J+EcCeL---gAFl7JccJd-7EYZZw9mw"
"eeUrOxTC8dc7idQRNGhpOmpn0m0T2ELVcBPYb05c907kHkIf9FhAwQKkYOpyZW+LeXrzQIoG8UIJbLDJqGFGL7+oUMUpIkn-+ycJircVPwS+3o0zjxHck514wD--rQE0FX5mBiUpZiBNkaObIJlRov"
"kpHUsO9pwDSxwDKhH+zeJgf--4ABvJH-9zZbnrUtlaoSQKjCCuZHXQkykmun--mztWhTstKheIvkEcED4Wd---gAFF1Q5BvPskEf--2g3HfFSNEFQKpr9D-2zy1-Xhh8Z4jx9OXsZLAZnEtlTDCT-X"
"jbkK6co-QSGZzqbplgQ3q1KCAhJOEcs2+v2vIfgDfFpdOyPbt0pTZmxWgxCOuEXkGn2SwoSycQM0TyXPuh-lNxXaERTyZqw4o5Ui03opMLxAw0gBHphZenC0OGczTUGjIMo8mWLmEgOaJLKoEh-+dL"
"nZKSZEFr4t--Hnq92DKBQZJF--6dYGG1A2tFKV4sUJWL-K0U6f0yAk4IPhpAuDCIAwRhAF7AQx-7MuHKGakEKKkqkmbH2OkCpwMmA+5C64KtAGXpcyXGChBWPLCZMMqEA3YeZHi1ZJUZzI0baj4EwO"
"WKDWJ0SBNHtYBUrzcarFHCogQQBAhYE49Pp0MZ+LDiBRWUARC8UTWbIqINkQ5U-ejjvIoRIZUGHqFo0hDxpJAdNgr0mjcOV3--53Vt2xHixDFKsXqqssEJQimDQcAtFWrSMoTFGgRCAX7OlQPQouGV"
"xQCVGhGH-+xak4k1PRP--m-fmzcYTVdeuLHGoj--YghJ5ioENxCSJGKgJM2KAGCrFOEJrC-iwAsR--4MQUAGFpUErHFTIE2S-DIXgVqDAl78QOHmLNDJnwpAVHAv-4UOjOSFggUl1X2a8QhTgQg0sV"
"-w82PAmCSl2KlzAUz2b4yMD0TkOiTGUARI3-qzhYOFG-+7KgVy8YNRj1I0ckgQg0ORCAP-Uk0RMcQUDhatsDaRz808ZLUamlqbFwAMpIzItBQOBIV8MZgy6WCJU586UgRl-ZtDpA6Tb-zLs21Oi02c"
"PsRnfOyqhmtOwEKJgcqHT4gi-iAoyh4uCVo39KEABTJeKCqBQ-a-+fEq-5GSONioQUIUlQf-HjD6sRgg6oPCxF6SSY+jAHWgIv6UGxi1i4NXMQQYSIlBMqHg5YYhMIwJwRNAloIuNLjBAdAMu8AlLG"
"jYspVjIFg1FT8WJPiEQOQBQyFSkOKBoQYh--tZGTbTQco64sPCGlQBUL-1anbCRUAztwJN36VGFYIQW1BATBQCNVwZArVV4sLBSpIOJxeLACViR5TQpouGmRL+pJCQFRDykIdNJubNswZIuEEZ9WSS"
"sP-d4u7lTLcTAlwuRwpE2JGDlc6a+KFE8mueg2FK6YEg0F--u4-TRagpLqSXeox-+KH9-WRgnmjdVJFaxhGxy5JyYUuD7SGGhzJpgP4MOGggsTDTjhYwH-XdZOrEU35lcn5bnA0mAv+fOCdhsKi-sL"
"+bSEH4UFg8pT---AANVn3HEDB08CSwSQ+tD---l-6vhpSo653--9FkKVjU16aU2sIKg4CZyv7yVnGOR3IJGWFKkY9XAJTR4kcjMBZ-+3tFDbJp0QxBd6v---gAGCwlWxCS40E+BYo7jczARpWQoojZ"
"5Gx0esiprjkG4iMSGgJZn-zUVzuz--+iKnimasONogMUUjuZJp7bQ8OcxsAc-9mMYA3hZooOPcAFBEiYlciIgRBzK2f-5UYaFGi25EATI2ISMjbcCRC+nSw7cY6ijpoFhB4lCqELCCIr--OjxfqUh9"
"G875OmJpixIC2SDSMjXEQ+GenQRqgRUYgUlRkBH+GPGGocM+IhxzFMrPkgwM-yYPizQQo1EsiJFRhmZ1ONgxYo2SfAhIMSkkJY4EygJAESNoIuvMFTb63M-9VPcoR-1bIcyeR4yoj+iJgxQCIEByxw"
"vOnWqWELShxFVMcLFkEQ1suPKJ3JAjykWUP36ySJAADE3TQBEDaqipF+WYlyAowaO3p80xerUhxUKVTnJD8ouQ4ZGOMj+ekr6jqc1G+SAM4L8Q0U0gqGJ-+FJFjYGdFniBuryVlUYESGJAPmuxYxA4"
"wCv-nMRf-FASGtUqcIKF-1YTr-QEN9PgGQfAtLgy3EvOMDdN2g-xl3hzQAGAWnpJBF0Q6TFBogNPWxTG3cov-qz5c6iT6qFyQRF0rWsNjLNcCmo-CD4VFEEBkGcbGtYA---7t4DRrkNUFFjZgMJYKi"
"dMI5R88l5PkFZlEP+Dig2RgaSzGHA+aj0WJEGcnoNrkRk6yT4fRDjGrbZJYGCNCNinlYPPrnySUFiIEZA5MT--8cLwRjMtvH6PdJpOFspknCzVJj6pM5UdsZyJBDREZJr+0QIOJ3UC+zWPZhA-fWWA"
"FNakFf-7NAdAuFIbFYBRzZKODbaWETnNFgKzkocsggZCKjaGh6wsZWaLVuf8g8MYmC6W5---gAFggtP88oRgRYSSiJrsyVI+sZFFyOi0rK6bEMrdor4U8AYL---AAMJnj4I8V2E8Bl2DmsywCMA1RU"
"XlvnbHIPRR---wAD+bFVRHm0gywhJrCIauc7xS8MtzWLRh--x3HEDSJyB4XVInkPjssl1xp6QiQ9uCe4O2ku2wipIQkUU+yMBPUs62OR+SFgnhimKpwJj5tULLRfjyKDTifWBwNVFwYIvhzj6K8OVR"
"W-kjVjUB4hCn-N1IAjonkeCCwc9PGDXPRLbl9KVjlPtkTX--DCw7FNfaRl6mKiFfC4EX7MmHxy+TfBSkOHSf1wwTyxQFNMU8gVmP7ANT8sndrkxsGlDREZSnKD6mXAPHluLQ1EnG0NtcgYCTJnKC6J"
"gWEMDokp7VWC4P-04FeOu3ViMFo0JM1RcGT90GRS5IbCZ59aImB5od0D+1JbFgRhpKpi1awutpJ0iFV3BFDAEYwn-3UkqKd3H1x4YWtFr--+a2PMWeM3pMLqsry+PYDHq9AJ0+K2OcjPBtY9KetCZu"
"lzR4JIEJX-n8KGHiHIaLbqyyREVDNfxeK+mRDKJrCgurqM73t2cYGTETwycknum+EbDjfo6NdMP---AANbDFi+2FIyRKB0UcjLdJqx+wAD62X8kmC0bQJNn0iXv-mxwLzLO3TMbdASttwah9RFVZ+l"
"+y9FON4hsoqyX---gAHc1AjcIKWIz11pMrXI---wADRcwB2JFqpY7ozBYt-Zy0fQXPR9Pd3Ef-bxKLYl0LVCFNenxUN4X-nkrZQuvLKNTH-06aSc11ZniP4KrJZOG2eVDr5b6fJTVc6MpA2Wh---gA"
"GZxsuzxWmsGe1hgnTc82i0VsnjGlRHf+OpjgfzySt5MMwA1CHfLmioS-nYdX---AAQ9VrhpmOsz6z4QxfRuIsnRSM5VfBhkgWTUUxYrp8Xt7oDwi8HDAxeFDDH3ie--Jr8XUhtI4UFVfotMdR70vz4"
"Z2dNNYXGJZVkX5qtcAA3---AAKnVDo1kayNQEA2OW6SNP1WyctWTtKKMVvFOBbsmeW2sM-dRdmtvCkwO6h5TMh3J5v-mxP--zVYIZ3HIkqcpF0ZSxZyDUJFqDlwQsdYtnF-i9EUTF3VWY--y2v5bXI"
"fDX3wtv---AALFwBEJICYUsd-XbCnnwlcySe0MS1NHgqhhA-80PNNDan8nNAI-8t7G-+ngoFnzoMdIZcDkPFpimUas+HjOXTAURx0i9wyjqKo58GqKNClElRpDaj1RWGSTj4uiPUECyvDq2EZgxyf-"
"Zo8xA75Jst6Dw---8AA8uKIKzL48EIXqIrNoqsws3---AAOrVD+GOOK7yT0hG3v7LSwwueFLkQ3o+tdmTHfosZZq5sMAMweHWEJL7f03lwwsd2XF2DDggv9XJhncoVnDXLz---oZpbf-wVA4Ef-XRW"
"BTorAPpqgj8dnbkGKx3Svjrjgfj0kQ4uOoAzIbmHcE86KQh--244U0RAlQZtNo3-XiiNlf--4ABWtUDNZTfjNNjB49Sbs8z9otIbLEJUMixbqFgiXPkAJjFiFfjwF4ooUGjF0Qhf--tGraK4dKqFGx"
"woO8e67MCEHy07O+cDwL60kE6JEO0LpF7wov-w3jj-8d4mTNHMALgFpZK8RwNEE45SWjiasxUB9Fy2C6cWO3anRgj74o6eVGFJAHPdMPPc37Om3hg8FtJH---AANfjDFPFwKZOkSioqwRvz4psBQpw"
"AemC+ocnXXgPvrti8nVwETDpXLMEVNxpVWXQGBM78tlVPSYbJWvBH3pABIoDP+GOL-bhghmf5Ed4-CxEDTv--8AAqkkNycQ2NbgkiZzmeofZHSRmjYzoogMU1w8U675UMNezH8tY6gmUxHisPSZZdB"
"EVG204UehNMxl4Bec+xPMMuWTzXRYNGas84X--6s45OgOZ0LfHAcRkGKqimYKM08ewpA5axbjeOIcKKKTiCYDBTAgidUdpo8SOvylIqnBCsM4JlGORSGUr29IGGAwMLCKVnwA-ZeP9WA9hILMrhi+g"
"zthhQRFxIaPwqQS6JCpR7olJuon3yg2FWTkUpCABUS6OIAkXFgFJ-MmBf90INWJ---gAF9nqKlb8cUQdoxb1DSfaMDEDmGdBQRcfUX9hAE0KAmAMhCDXD3QykQxeyWklVOCin4DJxtOpLC81gYog2R"
"MwFhFjOtktDsQOU2a9GBTCm--LUlD---fiH422LQ0AfCCSjgZEJdaILeTbNOKzAKV9jNtporFTknKaOKnTNhtwBIQpIIx-mKpqcM+IXOo765GGrAl08NMXqwT9GTIVYUG8aXK---wAD7yrYh2eff7O"
"Ojzs59tECAwzAxYE10pQJVoxoFA+g6ItykQTmoaR+3OgN0DO+YcgUSGoJ--p5xAQK0I1tQI-glLy8UZZd2ZAmoovNQDTHBosUfGALyBC3aqtmd5gozYZrKbRIqieOQhAAcQPVMkomwEuILZn51XSoo"
"cuZVC088DWXFMR---wADaao1coFExAGG5DF61YiEbQqpOyXRrm4OLBvjLmNevjQyHCA7B5JFSDwRq66HWXX4f-+yoAGGMMciV3RJoOC-ZXGbELhCUB2Y4MocI5ePomlGAQMY33SRoMKbGtsy4u6caB"
"NfCF+aWnktUy2URJBZBMgVbo4bxwECuQTVFPoIzZLCk0sAxBD-w-KWALGrQ6cQ7eVZWqlMR8uX9W0WJLLUSyf3XMHEuq7BMmnJdUq48x2qSHP3b9UeAkGAn8EhgUgUQdFJ8wNuz5i17JC12OrIwYEM"
"UaKleQo+RNNOddOpxWDDlztsdYIIe3UPiGgh0BquiFTkESiDf+XHfhuwZsggQ6cDLOCXXZKhSv-XCiUwAVIAoXpqKD-7E1cAyUby5JgsyEqZCiyDVj6CLhLxD6X476Y9WzJvkI3ShyTS1I6-6KxRiU"
"10eDr0nx5fKDHo8OGEMiOHlQQcUkA+eVDAGLZWH-8HURDBUOKGYcOWOfJkv0T5PrE1xxxw2WQWkWeSD0DbOsyOjRf7MOzHovAU5KYATBJeWCFnjtSyAyaIws0jeID4VbsxtVgeg+zphDWLp6Sy+zp0"
"wZq7AggSeqFmUxiY6v8s2KoPUVLbk0+HAdhxUppKNFYhqHCJeJXRRnouSyFbrIhdsvmEhn+KXCJ-ruapsEYd8k1i1hz2I0luC1KhMrBod5RKeHQgC6d2uR1w4maImyMmhDyf+la6NyXw64SktRQYI-"
"BerGu4lybOrzJbEh1htGEECS0KfBBIJYJ4mmIiJsSMXnzI7-WpiQJ+1SEI8j-RlHK9m1ArgxtErpmZ8aRUswKsAPFi27hKNBK3Y1XVGhIEI1l8KZSGQKulBx6CEHmoAYGg3sHaOUiAwVKgrUcKzFFs"
"OLB+9UNQMGSXARrEMHchXIIez-+db--4MsQBji4EYWdyapG12MujPL6k3gbIFCNnycQVIvRUoBFxOZfqUJoy7QGUmRCZIjjAqyNypt21UDmCYiEMLDfRh2cz7hw8Nf+ZUB9CAMoakaMP-I4kaMl6Va"
"un1JL-jzQgCLMyagvK1RoUddBBrmPXmh6dO3SIyFEAfjQh56NYFRAIDy5kiITrBRRSZOOXSG3UjIMOCAWxYX--KiZyAHhywsXcpyKQGjZHVgYCqWmnROuDhSa0jNFCP--CmyYgYJaFBIk2WV07GHHN"
"glW1YmIQMUJKBulN1QIxYQWZdPSX-9PFhBBMIlBER+rJmDbMMfGzKE7DWKc3At7tSHEg0SCujliKHHQCAqSS2lzEUbd2M2YcuOgwZkhHo2oIGfxcfXJ70vemwcEaaHCLDVr5USdCkUq0xT4umrFKBT"
"ktgVzoFMJNRt1VPdBXf-hmlnids0KE1IEOZhiKt3ZLokuVUzUKX3VxVQGEAgoYoK--DdVAZ-VZMimsjvaEPYHJOFdX+UOSDdCYULDg-SZlTn7L5DA4AJ-+epTZdPZVl5pkw4aFgiiSpwIvfRsgnWzi"
"DHBeSFXyRGnsOfbgOXG5TAwvv7UUe0kj-JqCARZpUpVVsquvCBgshGSIFE69JWToRi6MsYYSKOfOIgWjck+IIkMu+mEY3PSXB7t+grPVmnjGQ1gymBHr8UY9VJZkMD4PBC00hghocX+U+aC5ZUBjhq"
"hr1TjQATCM8kZ1zCdRb4Ro4+xBTTMXWdGrfxp9FqEUeIgb1Vnf88sR0r+YmWmsoCjCtwRoQ5RedrHwCICjpgvHRCXmouS1QylxyJuaCXQALNXT55jf--+AAci+ACQTOANXjoSRxFTCSQVBoVzBpE8y"
"igWUxoHruhtjxZqUZ4---xXFpx+idqYfYPITLBQTXOLuv01QBahfEiMx65EIghkmBwyC0arsklcosEYqSrWETE5Khb+Hydk8yoeobPYjknjiECjKp4C1O02YQcYgIXZKH603JogQRSwD5vOksCimNl"
"D1UqBDhvfGJOKnkJkUEIIExYFAxQeOGgqA8r-8WK4DG-zzElTuWnJIwogBvOiD9igOEXIW+EaCyD2BYjgY7pBqptiBsusbYwk0Ykg85S2kIeThDzHW5V9H0WsJYInhJYRASBWc-CmmCciuPiMCRUFX"
"LSiH-8+YWN5JWlwDIwaBpVIKCYtAwI8cRIHKNxGRZdkkdQeMohklcGLHJhqvy13xSCk+pWlqdUnILQyzUVKrIyJU2sJ0z17+GgYtQudsoL0pflhz0TiXDtftJmwnnqOJx2svSA11Ltz7Z57Ly6MNOX"
"TDDn05x1N5c45NoPJJBQn48sa9oXSOMNp5nRL1Vm5J0Ptxzxz7HTAL9LabQplRWl1wHRyzI9G1loWEeNuh8ZdMJJW-PnB575H0584zjDovLHsdEdsb7Sy5U58G024UOMKjzJraS4nM99wvvnpxQLT1"
"Vt1dca10pwlrp0pV7w5UfnKXNuJ1RMVltsxXrHJJEEL7rDXUwuQlUroHyzQRHlgmgNVO5jFMGelD3Sw21WPhUyyeeGGRIpaE3AXPFE1kK7kTS3VjWU1FctqWCljnLJaBQJl21lSMVJ7akKLBHDZSJt"
"boooyThttqdFMMpJCjrqDGq2qwUrAWWqsDIyaR865rIBAJBA01b4Q0CSYDZ3x0z3IWyElMlNdjJ5K7aiVzVVVgoJWtwqAAoslfFMp7KUUHhYCcZYAyxnvrbA9tyfpNqwpSPV7anxrDO+sekuGW2fXt"
"pBMYcdlDbTXHjzStw40AOW-C-DZWz6cdHTLqG8MI4V4hnmBHiEHnxitLcm5dOuusulc8tuXDjqxwECljWMg36cY8i045c2ZNuOls8JWwLCMuTbbDubQ14cd8RfoOeD5SHgHHsyCEdscqBrzqjNmFxp"
"HIsNBtx6k3BenXj2PmWnRX2HVV53oWfTK3avblHfj1F+Sy05HBeua9Neu8suWfCOnYOJdpcFyblHDobEZba5wjzbUd6821aSNmNuFH7Lz3Lj2523e8MDTpwquL6YadFxz4z364a8DbnSsF1q68eFXw"
"7DxTJcOU76XfPma5a9NOM4Ydue1rZ3311TkUcNn0w574aa4hHhng48qUDmkb9YCPHDaXPtu2zbci4TThi1dNoDLg3HrWwSim+NoUyrNmxxXhrWsb0kN4xjOR0n1rx6xbjHCpx6LhyngOFc9IpgeUdC"
"KvXOnTfXhY15z5bS42ANb6KFYmK9OGu23HoWBVGdtLded9eB2ly4lHeqa8m5XBVwplvr26IXOhduQmLtmCpx4ZyguvPCx55c9uk4LvA82jXF8t+BlWh78OEur8ttdKdbCSY3tLsfEefG-TSE+C8Nsa"
"466z5u+VGMMOfJekOuHHTQIb5634xwhkecUyPpzxJVCWqFvici63GKyyxHqWGFjLfMLdJ45acl02Cmt9r5csJhQo6x2jpCuU4dbHl1hzltpuTcMNOG0+N8uY5bdOMuHGK4Jrjx5upYZTz0I5HhPlFu"
"TWOOGPPlvDjJDblw65XHaApbNa2yJh7X5NtDlXtoo768OVLUTj24c8tsNkzrxh0tjzPZJ6yym896c9GyvwUICeJtr0lHXkR8d9Dra7HqmFotvXrHSJiWCXTHe07Urx5a71IcgwwOWSJy5BEzXlkmUt"
"F5bry46lLlY1yppp0x6VqJ3hjxlTjjmkzxpVumeD9em900fM03W-PXU9dOnEB3kHXMuAnjDG3It6tvXkXCvSlMeZ6TzQS459Iww0bRue1JbSrlfG+vEusueYcjy5t1xFsMUi9OMOGuWrdJ8wmbJS-L"
"Ttu2WHXpBZrwy3jGWlaJy4Sx0tYQ24r242GS1lgR8NpZZ13HbrlLhjxlGnTNaoPEMenIkw2XLpcuR7atlaeO45Y8X4Sp2C9bnK258FiZXyKHVy34awTnLNcTPjIB2WXDKWaWnKHB8pUrCevPTPbtzn"
"HjRksd+IrzTTHim9UblXjpreD8q6bHz6btoGYarq2PU89s+jPaWU+uPLXnviBHlvbDnsCnvxro-TQpdqdE6cwyjzFH3lTFdp8O3HWXFevOPbhyp0PjoevOM8rtLnfhtyXpryDntTnPCPVz59Nlttse"
"vLtxfhwLkAQcBUpzLjeFpU2POPil4W71gmRwYaCjSly9LgP-FlbqbZhKidMi6RnJYTYB6mebOWUdApOA2GS04AK4YMgESicXYTUIE3vvt7TKjHJDzzKYdStDqxVgylKkmQCi3BlDImRNUSrm9MNai4"
"DoTEBvewxU+KEDkUyhqp0pMB7a4AxgAfqTtPdtUOoHKLK12PIay8KYRJkbUW47QFJUxOJuXqM3Z8WXF1bMoBL5HIgfALqTCEcVp4yDpcQyFDCsHPUgIiKNiNUsQPl1jAKdU+BQgVPlKi5PvDXFGs4I"
"G8zYudgYUo-owl4-BBMHOZ9ZtI81UC4ogSgyZG3hnsVeRD0WXr0K0mP2qSpwVPkOZ4nRVDwFC3EpKzOMzU5bsccebDZoElqWGkn4bYYwO5AiYrDgJWg2AiEmDr-lZdhRD1Z2ssWxk9a4CDeKvGnsUD"
"P46uIcZiSlJm4TqLdQSHEAbKSgvCIegxSdPCTsO0Rgd4sB4xrsR2ef6cgq49dksRBxV5IBZAniXz98BE14LEnHNcX4c0WtoGnBrVtddYKHYiMUJDUW0V7GCxYIq70VFPchwIXF8+b3zdarnoDIdJ82"
"A4Tg8PhiYsNVcjlhUt-Jk-QZI2md5lurAc1xFPQhuXUA9CQGjWDUCEOumyH+8ys4z1+8FXq6y5xJNdsed6ZCbcscKBjbEn4iMYXqNVz0rmmILUCQEiX9dgUwFoFLC+M53gt7poIVidLkkLZgtshPI6"
"cI86Pllse1pzh+HW3XYFHwCC8NjbO+3hgJz5ofrif78hpc5tsPZoEdFlAFwBwpejlXwNlMm1QRTAUPvFNtm2La0clbZCCUgQRyEBLV1dWIKkILu61Buwu1OB1WD0-dyFBkx8Hmfpag7BmCCE2C00PR"
"NXvasb9akFDhNoM0uIHkRzsSIVPAwIvemsjAJeJjYQe1B7iAsW-DVY7v7OcH6iqIBltugrpNEiCMzaYjpUjFkmRyZlepUsHfzVQurt42Jw1nADqaOTRY-wpN35OjOGoreBX6PtJeMIMeIwumUCj1TE"
"-w+-TehzswEbwETUGLC8B7G2XVIrx2Fbu7xUoHKHyPHIhjsZq82h4vuZGcfaD4rkh3EojUXBw4I2KRAdHb1bDBjF1UWEB5Q9DTjppdG80bokat7Xx11gm07+lWOiz52GJmSgELroT6qlpx7ThVz51A"
"s5IKVsCnRayItzfgTjcchLdAWRtv4gSe27vkFCclqM4YBBpMPXQGPZVqEB0HVbkzGgFOjc1Xl+X3erT4RWjoHlU15DlkoME4+MxWYF9pMWtukJ2uwEQN1JheYHF-Tq+s6PD1iv0gUA8CRryr1FlQYi"
"8DLJUJ6zQS7+YoixKA8+eBFTBRBCtbODBCMmR9GX13figWIzSBAmqD-picMHwsZhyngEmFI422bQRXXzRlRMBA53ES3NN9Wl2Pw5CiKYOsYbAaG0ixCbpFZhJoD4Roa1O6XDARO7OIc9C7-ihHgwH0"
"sQfsaYEnEzE6EvRCKO7sdjOJKTdhh+TSVqhLsOg5jdPXQEwkEhHVBla4H7jJGkBl0DHYrSiCFngSOT9JkyBp3sTHDCkG48GMj0msGI76Dko6RnMp1AnzWApsHjW4nlJM0Q-3VeR7CVkJ84EhYUXRLE"
"5R3t0DmoUACEiAlNNd1AW1WC6+RlD2Vl5eRwNASq7L7uRUE1fmpfWiiJaQGKOITMpdtTRGSpQUYPt3jrkfIorUlrJQoJLgCIxMMIo0NltlVVWFAw5VVSyIluA1dIGjq-jBHQlrO51mdEiErW-eTgwn"
"ELSgjlttov5XR-AY+wGIY1hJGDCwhHXaJmtdo9q0A0wCD457o3KcRBDKk234-FMXegd8j5+8isoGUNbmdBQXzFw5iXxlDglLIYHK6LYwtSesU0n4VE2I9tdHMbWlruE+8wEbjJUBRnvZNe3ayYNz4y"
"K8ubxDMsFzWDOwVQSlQAwyG7jECpaK0TMawQkt1sJLLpK9a6WDJ8umDujRJ-zcbEiJ+oR9ixhy12fgRwkqaSAACuwtieS15CJWtiLM7EDfDQUJkojla4ihy5T1sPoei8WiSaJi11GtBbCVSLccYhQw"
"QolSAoMMSypoj4pNtNAT4Tv6FrtjgtM2yKCi1E5FxO--IJYqBIiwNIVWjlmwYLsEqAmFjuM+2dALfOW-IhQVKzSKMCbIg6BS80Sl7V28IEqyqSIskyiBGsOIzxQfF1trNQpi2oaXn4u+nm7gByVCUC"
"RnU7iWBcaBCnFawMkGLxcblkuZnqaaLiSCWBDsQpbC9hqN0s3gwigWuqLU-g4sVLfX2JHFtIGo8BhFEnYSHQpHKtxwiU2OQB03y6BzOxyEHHTnNoqjgJyh1OJC3bYDFmyfDWb0jncG1odfrKiqBhAy"
"QYCcVRLUluDopNYY7wACvZwoj0Dwuj4yagB5MbbP0x97GqwQpXg9hdTGoFLaCEU62dduY9HKy-ZmcYyyy5GdR0FKhoYuGSkRSUHLAx6XodY2VRJwxIT7GSUWtQdvsWLAUCSYBjtdGnBzOnuqkvAfY+"
"GhY1QsFJWcOFmJQcVH0ZCxwKmpNwQ0mwvTI-ErsXHcylpjLmTNtECXRVhDiQq3Qqpkh4JTLok6oQ+lvpoa66CGosDpFy0EorzhdHp3pgIDk3c7yRnIO9WOdroOB0JSifFObGhhghu1aThzTdkQTsaG"
"rQRNIXPVTJ0gyc769XUkY10Bx81ILM6X81tahGksoKzVomYyYNKXeU5DmUqUMRGwG1gYEBNZpEEoLUpAbASwfpB8UiAKZS8f1+LhqBpmlgyy45rXsyWYbDJSm3rdieNpOVUiuiam+S6SxAwXnkzTAK"
"BzE1BC5rPlDXxvHOhFwYpr92SrnFxxQfL+uu7lUL9lFkFK0rPyssxHEMNFVXP3w+qJpHI2PQ9JTB01DkDn6f7MDwJUteG2MtlgzYxhAWEwcuNkg0LCwVgXCoAyV3JoxOd2NiWhTrZjdy5bertEVxfp"
"SoLPa1Clw4AEZ-mykyFASWA9muPtcAgUHeFAsVDfLDSVRxZcSKNbjafigxyXN0lKECoRg0tB9XxAYUlYyHYoHQI5EzBMDtmJ6iSMFzVBkYcqHdodMPYT27IOrGyZMQEPwI8EtFUPrL14TTPQeVoalH"
"o3CZiuV5UJ4APj-sR6nlkFKKbYzmjhatN0Z43tGNtOiUIgwMUHowgqTMoEQzh65i0RbCPDaXOR4Yy7D8K4wS5Eb3eMUq6EEUwa9iuljFkjB01gks09B+W7MVDDriYs5o465tETinkcCUsJ0qLrbuQ0"
"02o4jBYYCDRtVyy9XHkivJIAdYuId5hUZoYmDLwAUhyeruNgAMTUMggxUveOgKwZwDQhZyhsoPRtQhpkG4EeA3JUdonMjbOYn+px75aXFCPLEOBSCJI6muzaDGSCbK8h9sm+ADYZo8PeoVlxwQcFCT"
"Ag1w58rDww5BIIWlI6tEwbGLpG+OrkFL4aIhMa340B11EWabLC2AYZZDFJEM6ZKwZQ8-rANCI2VoqhIo8OmxIv03OyGgjAL7yjiaHH5nUanb9PbmOfR5cOqYQNWD8BJUaBBapt5RS2HhKxU18tIiIB"
"VZi4lOjcBUVzU30YgOMttVewkcChKEc4ihkU53XKe7xwqdZIVOzy3Ulx9LGcKdMP4M4rsLVlxGAkVoBTm4Vk6kC1HmXEfgxeERkSsyHo9wljyYO5LJvi7wlfsIZYyCKKAb3XAVcz7G3J6JFMemwMHs"
"Y7KdfNYxgaMZmim3hjGIIXqNiPghaH1dmiEEUKItkCUN5URZRwwUd01N9YPzlefi+E72qHrMjCCMvBvESy+pIoacKGC02oRVjNLUYMt34AdPT16GKMO5lISZZS402OYAdUMe5Kz0PkJqyINdDIWQKA"
"u2h69vez3-DzxBGmjHQk-OIBETfAnVTfyxLYxoog30F9tpSwcIQZkbnxzDY8dNLqDmAgXV8EiCX6+TH-tmGXoarFK8EQw1svpUBOEaMoZFi4iNCJVG6+aiJ4BMbbR-rYsCtGMCcXGwkzRGZDEMIa9y"
"z+u4CuYVFpa3H5C9h4pFisBA6UiAWIBLe-N5JYEbDsHwx55WgPxb9BlN9ba70ITW5hxDVGEfee4eQMQjvDOH5N1+D30Vd-UDmEPywgjnNBYOqMMC6POcbCRVV57QyRPGQgP6fxlurKt6KXDht6ZnTb"
"n8fEwMHvAl7oMqdVgSKwHhNF8J5QgZlc+xVFGZ6Mw6PQ3cKGhkgqtWmy5LGzdF-B-FtdTiGqFyqLMn1VkmoPRSFuFQFH8NgBYT5V3X239URZFKqdxq62OzdG4gmTyb--6yP3Qt+EjCyAJ6MgVXWjzh"
"1BLvnQMKK-NbnB3c5I6z4s8R-5ct33-AmlA2u+Y9HGk1NUHMXmMi4aq6P6XgBX-iY2ipyzARrrazOYC6qIWARVH49m0ohDXPqLpt8z3b8ZJ-4dSDovQBGsF7chTTX+R+p7l9IDLwfVU1Hzt1W7T-7O"
"p-nKcXmnGms1UV9BGxqO5w+nlSBBf-aGggbkGon5vOaDYMw3X9EkpoW7uwIu2i-+JcUHyBjjVwKFLSndi5yxVieCd8Yuz8hNCCJ7-+Bk+V2Xa8vlT6YYtYKYSY8CLdbP-NXu1xSbZ57DpdemppEvOQ"
"5oDLYw3CYKRobKje6a2NufzY6Dn-Unq3BhYQ9qsGD--sLFN+MYQ8FHpsFjL-xoA--jaZFMQxLBKT381y0-S+5PQ+BZHP8bqYLbzmPYfRd7Q7YDDkL0GRnOX8d+d8H+F6it0AugkzEReY60TSlIg3Bc"
"EQrcsxHHQxr-9e8nIyuykskUnegSaTD1Qt2+0Uh-VkVNrN+PClqNmkHhAxO+X5m7O3G-0nVFvgOKwLqKk9NoeOyviH5fT8zDEspLdX9u730MqF8l6L+dr93c51FWdVQ4Cw66DBxbEB72Mr+MENLwwy"
"xKXyx18MmJhIIw2tusRSnvcDFHMlhDCygn7QIhTYm7H3wwpCio---il54-w9LXCPPXRGa0-DYCj-7+5tNFJl1Fe4WQJ1PgRrTMVreU-3MP-o2OlsVZ+W4j8XJjQ8Up-91B6zZfpoLcss+oEui6aY9X"
"kmvyea+G-4QjEH55ri45jlc6mOZP2AXO5jiR-QxMR8HdfrCvmC9IZt9M+2-ysxSZ70H37ORaej2-3CbTQVJj4iPyVk4ax5RgOsRERWKD+QqbA7JG8u6fiSN490craISK7lh39z9tDldSz0UjRfpJ4N"
"TJoijVpr+aPfgbb3uWKRPrPdDMACr7nZVnuDvFeUGfN33-gZ+BOuDz4voRL1F+U--1KQLfBi8idbODeNmJ-awWeOEUZfQWBNejPkajIzI5GAL61N6HAvQUH7FL50lhk2Yydwx-82693vrDwjgO-OTl"
"7HNCP3Y2AwFwAPip8hO1Svbfj23DX3+aDNqQiAJoF6u6+fKqVAdEWR0p+ULf4V+DdsbfAJkteQFQdOep4fxnM9TVcLmMcbsqv5xsOCm7TMSPF3mgc6p-OcLBN+uzkhVd7BRWeF5ZJ-8DCzHXLLAkEm"
"Kc3J4LvpiW8UA1ImDvZMZ4--6GNG1xbD-XQXQ-j+m9nFB9p4aQSIE+p-uD2qITnWJ4IhftYv5kRjYYqnmsblMZ4WW7cb7GGo9C6SM1TuhgjfZqIxe5-OSNgaHctUQfDNZS0EwZyFhOH+vu2Q56LGWG"
"fI-xcWqveHzZr-z7Rx8y7Aye71KBjMf4hAaDdI14fhCzL-ElTsp+uAcgOVh5F5EE9iKOcU3wQrhVcRtUqmvMCF23ORDue6ozic9WbGmyTPETGu1LOX-3PysMJ3rzwX+X1Go5DuhevpilPYrN4-NU7c"
"FzsJEROyn-zgaYCg8VFY4broP-AqQIX7+jdxOiwAFFs-WoZ4yMGBTIrMhDEV+0aed4nO3VugIFo3Jd9YuGnIEGDZOq+K97AVduTlFjN5gng5DNnhIUjZEvxi5hUAEwskNrbMh-c79Dy4sJKI4Fi4rh"
"x6jx3hT9jdooUhssdXh5TEhslnqkzC4lFFsvgr7o0r8jjqg+nUFkcjLZtAQeqgarpIotIZSEV9BcVIBSgQKhgyqy+7fT4vlQ9Ho+oS8uJBRLCW86jDBOwVOlCyQUfjqdIyFXRozbGHA0OMuC3kMBUZ"
"kPF0RmagPjlCRH-8zegZNCfEdmnKniKtBSbFY2GQjFWLYTWpHl054Wx1lSIMNZunAaWjBt5IhabPUDZjkEhoWGyQf7jVhq752rIEbFGiIcoDQk7jeSkqdWQ4rH7OOpMMAP6gYTnL6pKf7AaJjLH925"
"mbWMrewIW-Hs+2YzgMEXPeUky+Kia-V4Xei23hmMyAovV7D5m6PQS6KcoA1pyqIEuI+Y3nCOvlq8tGfBs51-FTn-zZSU-KCGUj5g2Ndwgzh56Hwvi9arFacEaGmJkLmoyvemOTi0sl3wsFwlMcg9HE"
"9bSQkL7Xj5pQCQ3gQ18S7fWWeBb4U2z9C-BBVYhdoq0jzP+kH--8SOjvWeUhR35NJXyZqY93yUCKO4DkvRYr+23GfrouDNWaNUsilH0Jq+ie+JGKelqcp-Az0r7Bz7b-zv3sWw3TB3gmd5P2UBrg4Q"
"ET5zGQnT-SyTVuAHcSSiMQGhfiSgs+h4pLmOV9E9lPj6xnO8UdhPh+Q3RlRnG1n59jc3kZl++5teDV3la50EwaE2VD+ZvIWTMAPIEJ4dhQ6D5-SAQUrSSE9jiD2r2KgPooP4HZ85tkcsaEeDvA5Y9k"
"KINfEJQaQdZy2xWjoLtrIj8W7xBysi0rEOeN1Iwna--kGsGHLUOCCxqH-6R-7UzivlcQV8cWiYpEJMDNKsguxOS9Lll5vTvO72JNEtuAxerr+QQwEHXYk39j9XBwQZIf9KS96wWsv5n6v0QUfXhqXA"
"ZsABmDu88627oLgA+HQA58yLwp3xW1NsuzoUUWhwsNY-Cxzhmcsl3oMldCZInD5lk6e+Sl9xCVVtyc0AamabaJgW35CgxTsd4MvkICNtLyqSnIiL2a3Q10-p44hlvhPMfudz2GG-Vsv-b5ySnfTKrg"
"4OjG8jBcZE--G-M00BSLC0Jpg+bT5M-lJTmEcOY+Qt+X0cgCiSrTPLHk8sueOfXE7Fle+hZ2Iw9rc2Tv4vQkS1Kvekty8k0AMYVzKv9jM2JD4fQFEnvwTAVB7U35aSfKuVXQvQ+jQ0nMNF1lHSYD1Z"
"ylxpJdBNmd-2sn-7VJAn8cYF8htKHZw5Kr+7n7CVuJBqX1ny1WMKP35Ucc-73kCf2K7APg4kdXvcLbasY-0wCLtux-0twNS1sR-+yTRiVjdPbfgnHogU5LO-kG--UrliitI5xLiGvCd6hOZ5Vam89G"
"TeRjV4QGJ8p-1LjgMHTyiSr3EvpRw3JpAErcXgTnpo40cimCQ9-JH-N-4FR0QzFEJ7RA-n+mAmkMh-O+UMBTsWNBi++YZXPDb2v37lFD1FQEFAngNUPwaPQSneQ0xIRUypO0F-cggwuBLyaoAIhygC"
"HLXZYpAYcMFMFNRLFUom0gDf4umnmSiaS1YFdSPjmmbE84-HIIWnNujw4A6M3usMjClNuHkN+T-6LNNtxah4nEd0+uuGYdGFWU8WEqtnZRv-GwPUeLMUSJT5TsXh21GBEJZ-06+E63cOAlf1tpGs-z"
"MFkLILGmEn-syNwmHn2-LH4o3Vh4jGREfOpJnEa2OGUS3ceX9eEuMlvj4HMzGLhCffyg-7PkWfpP-5XT-8AgHyOse5nkb3-445RhwGB6ChhoQLBnoc+MpX-1qgZHLcHaYSvkFKfFtujGpdruIARSwh"
"eJ1-+nK6BEH-lGeQqB0UNHAJmaXNp3G5OLKcHIgkV+Ui1hkdPth-Yx9vHRcSPcx+0lcHWiShFeMcrqyUqo4BM4bUi4L0T7JLhOMwrjCoYMJGZgn0FKRm3r+0H7hUE7BXWtk3rsEn4WClHEoeI-CbOJ"
"hU5GGuHxz8qreimRRZyBqvEGZmceAUalbpP-9jwsR8o9nj+WRnOjLVmY-ArLYp6TAGGX6lg3ZbSi3ggZksdDVIz8XIr-gv8LA1bRb1ZLCCPh99kVsB4hnHEslEAIBrDQmK6ksPP+7uYQVJdR9XpmYk"
"fEMgURTNtRGxRkveF-qQfHiXRMJdcDTkiFCm416NelwtAKQ5mGX2C3JEcX-g4WcspH+b8hhdElmpURQUK2WF0xQoHkWs+cqRNqR-2eZntyH0D46GTQdX0aWBDxglbbwtoPCVD6ufIc7eUP1qNKriAw"
"lYz49-CXCu2PTN-pv8RRiLqILf-TqFZhozY6hnotNkKT2ENx0+yDn6iM+DFlsaj5CbM2F3ip+H0CrtSaKTWfuCwpxzYCbcwifcTs8qCxkVY8d4aHU+PyjfYdi0Pzd9B8H+gMUzgemeS4H6GqMZjq8R"
"dpDOk5ADzlp0BJcZSOslof1qAp6z-0Nb9cqK08+4W6p7VoYWEjR0xS8xSE60tPiZT3tR9um8hCMv5EbsgO9HQfpxH19JTs-II-qQnG9KJkWUtqzdGgysxP-+Y5ZOZ4VoQBmI7h9LQePUuhJxgHr7Qv"
"CL4xXH6H4uKtiLZmfLXvKadcgv50Fg6j2hnnzpjJeezsvhuSUXGKzafbnvRl3ZaW3F1HV+JU4iFzCYrZznoriza0S7OGcvpLaGhmUfo1-FoXwNZXQaTxOEyW5GTlF9R0eFTGj6QASk-trEdsutPcpI"
"shh6hqGZbr5rSCc4z-VJPDXXCn2aZwohaA44E--3cAKlZrWQmAzgf+xop8OOT7o0N6GcaCSVofl8TNHOxA3OuGek4CsT1Ofjo1swaWi3DoNv3wpyTNmikBj-r6a4HGiTdfZZwD4pNAZvEQV+u0Xh00"
"FygjfzRTqslGVRXWaAg4chWHWPvEwH+1m6rthYfRInHThsWEBAI0YpK-45myTkktfkhzFdbelWA-Iw8kjli77OwrDF6GUdC2QKgCzYNBRcTRxroZGY0Lk8eaJ2Key0CAXRL4oDFpuhZwHPYrgVz3pv"
"-iQXG5PL121Wm9AGS-SxeSOommTDBhGWgh8PPwpMN1fOnlJm5RBCukHVGkGnllxNILwkJYsRoFyVa+sKet5ssGEvuswy0OEfKAJlON4EG27EPwEQrMmI0cJ4PDHJmbOUG99holN+Ir4sB9MgceWIpv"
"4+O-0I9k5WLGPyeGaAMGqtExvpyQVEdLaBnDtryZvwAY2pEBpmjpWWJENn5sSQyxJkErnanA-9aFTdKKDTYpW4i0A8kQVgq0kTBEb7Mw2rL9cvlF7Hsfx2ebIKyLDvWeJwC6QZOg1FSQv-8nIc7hTL"
"ZJKT6cdBw6+JDy22lp5QACmCwt8dM0lcC4dauGQIMqVCRx6-poaE9ShnLeUFm2eVydkvewsIYMDezkpQgkdy35YdnxS+qEIpRlQRVkCFX7NhRqqAPYhPSfyJ46lyR4xSaJS7cYeJCjPlgLrkYMrwQo"
"FAN6hmjWIsTqpcPssd--LgpOQxERIITSB-MxqmMSwKkR1qo18PtJXBa49YR1hIUb5AFQqzG-SdkxtXWePxbgxHZw9aFN7kE3du-o9xhqFHNF0L+Ne69O6VWYp+QTjZVUnxuPu2TQVjUMXqJXs+Dpyv"
"bXaTm-+tbnowIlH9r8aejsojgClNMsUTp3MhYA0oBcXK2d4MUzb52B6+F8Vhj8N-uTS0L33IIKra+s+j0cWGYhtfIQRXcpuhT8UAmv4jAlZEAXCHnTzk1Mx4cntGqLVix6n-rYXfa4+ddCrR8sk1ep"
"bg5M0ctSE0Y+d+1-yYVmzoqZrSLoaI-ly6Y8vQDduKOQh1zs4EBw42QDX9cRTYMmoo8TVyFGErHwVoRShJDQKmxI+8J-K5zPtfGilFwrAl2GJilrxJqaBoSv2hQ-Lj20FIn8R0T5gDZTSTFE6OVlib"
"vJoIlUnHoTcKZkVK6LFBZ8vWxYoqvzTtNxJLmldke58nf+kgjT5NBoao0wgNE0k1jS7KMEGXlxMISVkZd3IqDN6T1gFt-9WUZoCxD+NUTvDiCEdugOAVW6HZqPOhxpAli5HTnww-wxJLBwb-im58Px"
"h74b-KeDK4xjWCKa3M-69Biyw0hoDLg53ig7WNTRcVIIAaBIG8y6kU6Bm6NP84blYP8+xvnAmn08kODhIF9AzRdJlimzhz9M+yjapuuCetJpNO-1-y+Pvw1Ja2Zs0BLs-kbrVWCdu0uYNYnhL1UswQ"
"qJdVRMwUkQTeg--9FnEICwHNJ41wAyDyAkKFjqlfCiYt4+j17mZIiIL41qZR5X6S3MRCJ6GKAQnnUsHLOl4zPyG4lkFFZbWL5NfMXEBawoyxYlJWBwKVZXFpY7B0orUZJDIG3udN8fEIEmFXSabIeu"
"gMcj0BqLuZO3LSq4Jyb-1nQI58aqCLTw7DypoUiIYlia8njphuXHgmpvQHNMuBOLYRnAChvW-xbfzI9oGxP8s2LSiPl0TPKvwZuUtlDUHHknuRniBjmrgs4G4aDcSYSG-9-pVDEoeZQlC65-6NqRAm"
"y+kCLACD28emQ05g39PdSgEUIjdZYwirD9Hgp2WrchkLPHwLkcTZ5x5Wj3vs5sSDGEE8ljklEBWPq8XHKXrUtHg48a+ALEZo4JJYUZeTTkoQFzUYiODFWdeyJHXFBlxRg4lunoIIhJkaOjCyKlbClY"
"iEHYFHz82YWhRVQnVzEY7CRR7eibekmD7K6i0kEXVDEUXA0BSdwJTjTXFujz9WrBOQhJDSjxNmU7Nf0RGWP23hIY0uRyTmbtE2AqKaKHS7K4I7BSp1dPInqY2pZTp+eJ5phEpRYhIZcut6HIHAwWEX"
"m0YScYbEGLAXkM-LdRyF-LEGQdx1hWfSoAZt6uCAgnzInxkQDWNYoe2CatezD6o3PRECCHjBYtuNIfx9nJ807C3baEOOVhkmAVCJtzWdqZVAQbcazfQXyrUUELteNff-NrZmFS6w1Wc2CBk3AS-4fg"
"JhyK55Q+yNpDZ5xpwJe6VkkCmfEsJSRR17ODlMCjGAqMzCO-PGiA1k6k3yNxJJIWUOr3ZspCOXgzdl-FfzggEWaAcPEEwkSeQQvBiV8B1cGdby2vDCiAJ6+dL3wVnxOHLCgVW3J2YMdfgeari0CPKR"
"fY4uFZhB6lAvH2URIu6yVnT5JCYKWJ-Vqr3-O8ahXqYEKnNWQmDpl5lYk8UcnpygGMCofjotF9LoDJUYdJ5BncamD4u2WQi81cFPEsC8SKyJSGsgR15pdIYPWnlJPSFwcAdAix911PVjYPMwK17POk"
"UOIM4VP2LbZQT8MdcPdbjXowhK5HXobaqpB0TFXqE02+SR1w4+FHtjmdQzrDSZPBMx+LPRMkhtRiy0iIpMPmvG4mpgIpewwEJTh4qvOUkkKfJPg7ul+xZayOZMSncirOsGRg-wFe3hNXpM0K2Bf30X"
"NYmJWlsZp6ebHcRHDPjZBoW6KF48fWIZalBCGLLZuxbiUYRh1ehTC5SI6tecAlA7Z-WDHmWBW6Nmq-wv4OdU0aMLNAOKiDhUaD-299cZGCZuDWN+r661BzJTuGJJQ5FMx0-J6ZFMdxH-u1AALgRkM7"
"fARXxEu9X4UbPbmCFTN1Y5c-T4ObmBUfVvX45DXWog47k8KWBJkzpy4oSEG5UMnCvock3QaJIvGhRCqayCg+1yJsbB30XSoVDELK5l7CskYdFvo8R-8LKCVIYDH1Ne4NVpAvsI4fx8Kin5-HqrfAQI"
"DkXcwcffmrO19TG8kCBgyO5dquduaWDLiNIpH+nEQ0MPRRE2YLZB5CiWyaxsGXucdCZPzsaFVh3a8xNYf59D+NCGEaMtPe9dDudRXtVOwLwNCFNGXhxqDWQAtWevpYYQvGDY63QShaVFx7M5O-Iz-H"
"x2NDVLxRNtksEoOfNFysJUEkEFFha8qLcRqS4h9REZE0Gne4La8bTf9+Q8PdgG0YjE7sJL-7ZRMYUUR0v9JKxEAVo2iYBFhBXNvvZdnlb0AcVFEkKJolraSUnIKxbFi8gc08ebgEbDKjhMXQA+vW6T"
"nHnDshsFImUURDx8kkP9Vjei+opan7vY8Tnz0FIFyHtYnRDuMIGsT-1sfNnp9FOEfCfc9qsEiV0GWHlDIKllAcQQ0HcBt9kdOyYqMTHhpBoPjOlPG0rmaRCSSeKrj2CEuZUOalYYfMMgf-m5VcNJaI"
"pi3pn9BgyaCVcpD00uvHQHY1Zs80nHJyBfWWH+NiHJUmJSRgVMpcM0cTMRC4ZfCHp8DFy4ijvDBeO7wY7XxQ2MNPCD2Od5US4yoQ4EhWY3BrDYSPMrxJarhCzwQCImrFTHWYmngV+9fJoJgmNi5nIm"
"pCKVKQaOPGQpj4WJQyE01Q3Iw2AUw5fHWZQhPQogeewN1p0Ge9eHnoOoMSaVBkRManhJKIrOjwJxDbIWMbepbZCZlVoRLAdfqRSPhytB54+CLGLgYYkNW8A0AFD8e2DEAR9v1koXMfm1odOxYg0wee"
"5s3hY+Lbm2bKdtP-MoQFXhoMjcmqSPz5I+kuMskOzgDAjA9ISSaRDVlJR1qXY14ANfFxxaS9Oo0sy4UEREGHEc8Cn5L4hGATDwEbarsnQkQ2BTQRNCDH8kFInYTJsUriViYBwhcux5aMnQTRvf-y0a"
"eFkLsYLZNVDJimTbWFdejSRBIwmiw83joyYWNS4UuZLIpdinkiBtnE4+ZwARmQTSQVoT+aSFDQBDTnoZUy22fhjjPF4lCejgQp8zXceApkC0Uln5MrFh5tOhFRc138AZekKV9GsW6zBsAog4wEoEgg"
"KGaNSOmzUQwGQ3hZSDhxRugeDIQPFGaEBOVplFpZMAICrP-ItScuszhbGlDaJJyxzdxsuzcZRMPXWCcSJmkIdtBqlCv4c8bOrTUjrMmGBuG9wrjjcNRPm-Jw4sBFnyxpQO6YmcsQKAw2KmJck0Um97"
"QTqq7ATa9aZRAzUOqkBDGhgg4OHCp---SSrO3GKhMIy1eTwV4BGsTpfbgI7JLEJIXm58OWw8ODlMUaC3MGrI36c3sKsQOH4NoWeRuBr6aYawGcbrkKdeqTjIoeDjCbjKmaQeJ8IthzZFECWxrFqXad"
"nGpwQEBlvKKcH71pRJZwUJWMrgk37Vr2SdIrGlWTwilRpTP-8KLWy6vDKVMSZK-yp-uQ34GmJChnybxisiUU8z3IcAValGL4sCIwxhUQLYpIxTPgcaTY16Ij9OwoYByQFumd0urcaFMXBvg6Y47HoD"
"6NKnOLSLMUnUJ+tEfqhlUNKl1k6xuabYjJUM1G4d4yHLGqaNlVd2SlE6gCzMzIhmNCB5MPjRF9JEWxp2ZGRFFxAaHeK2YMkssXKmAjJuLGloN59VHEdI1gcmS+GAOi7kdmxUw5gEAt4KRtTp2vClEy"
"fP1A4UYQGBh88JjxIU8Ql1Oiy-V4QGrTF1kiHgxxgabgMKCYAyg1KmbBZGKHf+BRkaos5VC1ukbLHaJiREs9RSVnB-eX8bSyIFRzkk7ada+2kb4ECAffoUIVP9KkdoFRAbpsYHX0pryBU0aSPIP7E3"
"4UOowAEPm0wSHxuGFZYzedEBjwEJewsjPnBBqdhB1Jj--4zNBwSQWeaDGi+3yivWGF1WjMwsI4GM0VWrqamEVKXYYSBxsKwCIHi8XuZtIBkS8CSVyKao3w-Oc+lWdeq-7yGcgITUB9JN59zYGZgpiq"
"kWPE3JMVqMHms3LY5hSRjPMLxfWjQ9YXbkxA-wnU0NEsENQsYMVim0aF0gaVM8vV0Bcy31SsvMUE3h8HWWgXeNtE+8zLtRvJ81d-iIKchGiBEH-DsXoGZjo9SjGw5F-B-Gk940mBGOkkoOLcTUvq4M"
"+Gz6VamGi8DQKRCC-dR7EqimRIKNthQT62mcrCgdg0Cnv+4D9urhINyukI1zNfjVcbAngIgxB-zdm+a5E8+ueGQiEIt5RyGGuxAUwRJwIukYf9fOhgd+L4OUBRkguDmOpfOkiYA4k8qWmGgKERjODU"
"q7CMU8ymTmUiJJHyYWQvL+Bfqp2W-XRyF9frdOsckoiaIwLm80EEayEK0s3UWYVn5E4qZBbx2IyYiuj2PhXV2+QDWdk5w91wORVndYwQISiByFcoIgWWtmkQhmYVkdYwXwaF14NF5kAegRxiuVhO-Z"
"CzyWBD4mSpMmuByhylBzs6Qrt4hr49T8cvqhbNq1ASRHNRA9kfq--29MeLxMGJnkf09EpRKjgJ63Pm1EGWKSClgeLDG0M5It2ZhKJZ4FjKwiNEPJ6UtOm6Q7RzcolwqVhF86LWogcZizZJ2JxrpERk"
"pR6S5szJzMgJzrYfRb9s8AL0T+7dQCVCGIY3jQE7QR9iRPAo5qVRtYQAvVlLc+-aIWK9gfZ9qFiCPgTMCciia1C3FIXwmuJnuJOsDmEiWP1v+ndmDtjBmwLOU5+DDC7EuaJINyqJ1odxLIxBh8zpXq"
"x5xJUsW5PxP+u4fRme8NCAyR8LZlwSV2OEip-Wy62bU0TcrUeR93Sw9oTYgo0V6EQiBuV1rtH-kYQN0lkyoX-6fsW0f-HKR9tU0sentG+nW67l5n5eRxmcPMKc8LpvY9ReumvkeBgCxcLgq0IJuX8g"
"p-k18lyUBijqbpG2gajoknwuOOxtr3vVcP-J+f2IkerNI5eJgUNnXeN03CbXP8mnalZL+f9nTAkj5eRAHW5uDLMNZ4vhufjMUar9gmjli8tTPiBeFx5H4NXAxPrf+hxb---siIpYJvxdGvrfx6szB9"
"BvzHyYwlFpODrqIJWlce2suoUbkswlR-nx3YcfZ0FWPwSVT8XxWPDjzOifU4AP9Ejhk7uJ3gvfQhxop0TRm22XgMjGU5iPHp9CVl4ebCyov-u96iQjCgXuOaO8udT4RVO1uSzI1tvlzcDnp4ua2SM7"
"RQRmBbJd673-y8iDXyXNPtw6uUe5roTNePz1lhhbVf3vbF9lbmDLgv9CPOQFn5I697G9Ip1ZvRDHpd3t1bjCjm7FdHj36-6HNM8XhNrCWuLg-RFqImOgy0quLBk55iH-P5Fk-5+aRgHhE+P--1Z6Ze"
"Tdyivgcn+vm2WZYeUa7+OfDNZ0iRHp3gS-59lQC3mKOHAPufxZFOe0eGnJS05Wr0mcubg8Dvmo5uBn5mPI4+l7wPu9HVoPZCNjfmj9JIdpH2adeaI7lqY-u6lP-ycbll6rCTsIIqNh4aek-z9z2NGq"
"cN82OxmzAM3Qp+Dyb5fsC8SoKpWZqN06aSMOfk32ft0Aq8Tz-FnYNKxSYlowPPjgPiSv7ZX5-2zNqDAr4+XyZ2oyBE1UQKQ1LLz4uFxoyIsWmk2Lm6v9NxNd94ZMDpef5PjGv+xgwdDl23dUnmn3u5"
"3fzpdNGL-e-5Vfl-+bFrjarg8sjM-xRE6OML4HBBw--ZywCOlWj+UTna-k9VccOxR2f7xekV5-LLm-weTFbygdyOnbj4XL0EqI62VE9eJNT8OtyH-hrM-eo8tM2Nye7MJqUrFk7DcpcAXHpsY27-7v"
"Qx41uSA8vkE9vw+Jj5S+Xe8enEghoU05VgfNuv5YZqspusDJTmdHRp9bqq7JV2fpiuCY0fEmDXeXjVCFsbF1+7NnSohHxxfHaxqBTmrVBh2uF-eGV5GGDzTPg9ejR0shIByirPwwJf8Cf8NPhc0pih"
"-Hf9vCgQZ1XC5lbxX4t3hqjjbTVzzcNwqTlye7jkSJu-dNA+9-5v9HDy6Jwacd9TqX05-E2Ma5rek-ny2Hh+3oqU2heCj4pG3CM0K6PmhtW7qnrVjCsp8rsjqBPTK1+LhJoJuzbEwWMAmisirrkJw1"
"-+9TM8adZEkYWBBY4j8jODk7U87lxJF0bxIVXAHYtoJJiOlTgULefCCXYGDAtRhwzEhBAg0kCnztRaiwQOreu5Vom-6KhMRrM5Gyg4AQBHzzNOEBEE2DPyeFCVSeUg3bWZdSy8dl40+NjAcJYrUs0g"
"SjJN3HpDKsifuUoFoNFGh7HcTbAjJuMUPZCBtSFqyGBTDJgF8Nes1qWkOpwcSvKgZ9G9Ht67lQYomKH5ZGNOf-l17kXETxFUhmAkjoV7uWJz4P-WjXAVSx37OKgCoZdfhzTeN16nO4I0ZnO08DPu7e"
"NqfX-JZjwcHcmdmCP5fIjxIGF9Cv8FDATHi6sRBf-2-Q3Tj+dnHH6k-J+68LOr1kpVcaLdJigWOCfxwtPF0QJWRn8YOiYerq+bytWfSa04eHXzhpmDGyDze+9tCjUav5G3FPqMGQmvXnXs7CNuvm+X"
"S0PYZI1zROWxhbduDnbVXCicW-haOZBa9ck7pSzcLJ6-g47mh3ytDdvGJ0UiQBJiN7x7Pyw2rjZJv7Mc-dM+nj8bm3cL7snXn9ALQLN6515BnAuqGeUpEgirj4FTWd4fA0ITD1On--+-RxSs2zAxa5"
"snTzW8LLINhJNZGnXxdI6t9UmSXjaC9bXML8KLAiZveD3wrUSLFv93cX-9uxDJQAuxLLD5n9nB+ulVDpEEk3I7+jXjKr4cyu5HvD-8bzwS5JxMITo9KXj0IXZPhv1NpDnqv8PF+LnRReXUome6V8nE"
"YKNG6vRGxhLW2Nbs87QvTfpnY7jEd7Du3bF6DD-XAp2uDorxfDHTHiY7SGHF8uJjx2LBQ0FiuzuiU8wDKt-nbhW4hmXcPxxuPLC6eCJLbxPyyjxxEv5GupDiHkoyL74e3CLtuNpSzINEiIb8Sd8SSJ"
"DRUvvxiDxrtWdGy+GQ1NB5k0ApZBTCUrX9LgMoAxKStOkLQwjdxcpEDW8tIGk45PEVFuZwZqaq-vWmPAH5IOmbiAXAytkL0rcAoxBa9lJMrOzz54pH+hha55Uug53lAUOFKvVNjgvC4eILRMzA4Pv4"
"yWmSQI2sq4yUDIhw0X5s5QFVDKJtJKOt2GEWESSlzWTlwWmaH-WzAky+ZnhbaGUBRq9GosV032g5i0pK0iTwUTB8D+bDEUtcTOAksGMWxjctY5pn53cg7hPloFL-738qFXqaVagfikvgUQwAwS0z0R"
"uZKlPtcsQDZavDhc2IaNIrKeBBThd16FqeoW3x-atA0akWjZtaMDCbyLfK2Ud6txAxpmQ0RDFmgXoh6AohVT67PIMFpgSBGz+zmDrVLhx7C9+H8xqVVi6lPx8W0byCckEA0GMIU2BhJI8nxLYtHNuD"
"JShSL2sApfEhLckwwZFjLWalUgXwYImeD2zcUbXj4dFghA6MnxN+BViUENlZbM4Zk2U7QUa8zYvLjKCxSA7TJT8xj42ZUEDI+LgRggdl1d11f-T4OcSYgnrsOKtRidEr4jtak9AuQl7CDmSpQeO9CD"
"14wmwh4-PvWAYjEmJ17Ba+t-5dSweyRnI0iWqRq3mqjGiLCMfM5dUcCUtdm2poP791DhoaufXM-bFPkyz3Gxr380v9LBoW9DPjgaHWO7Y9Vrq3Yw2bXkoKQuUb6xXBUoWuCLRZoJ-+ztCo+KDX-Vd4"
"YsHf8HJzGbGdmE7ugvN3x41hWaX2-HWkxncH8Jb7ZM53BU4WjweMvz-t3bvoyicuHI2WNNiZQMxsOXs6MORA3JFNuZ5vEUet7eLRuYlsI2ThvgnKdeWjgV0koGGrg7uTPgeLdSzFSTSsn0fn-nhWws"
"ONwcDL8HFPA17TfkQ1PritTPMyZ-9P--9PDgSvx4dhNm5-FhuL8MqlHY67S-tk7nKm97Wrev-57a4vOPCpv4kCN+HC0dEVGAU1npBHhSxeuhajNswoFUG+-R4GsX+OD5-+BHZARKgr7BEh7XQs8Paz"
"siHl44noaf-m9gVlqQPHiuv5dHalzxyyYIsJJOeuutNQfTEcx7OvJI30M0+hF2fi0uTjgxL-frm6xH49dYhGjswIUUOMz8D5JclCEk7W6OV9nUKi45sfb0tjmWr5jPwVX7nl8srGzL86vvuhNycHi4"
"v4MbSuvn1ten38LkW5jE3CSt7aH58CbAY6ji3y8PfQOGs-+j-15pY3k49evf7n8PpyTcIrFg4k2TgDJ3nQk0PAP-u7a4sWUGqRlgHfrgDVcWyMPPXFMt7OHr8XDKrpfSBQ-H1tGX4OVsbf3z6L4lR9"
"qJnyYFmBc3O8jnn4zGOnwYGNT-9XK5ccegfv23Dl9G7ychX+3sWKb5UP8fZm52qnh8mnFg6cf9LH5RScQZWOv4Hvtmv9XNrqzlFOKPF1Rt2dIUoTb4v14s2YoXHicVzx9KoXl1M-j6WcIKbxZsGYPh"
"d+nX0DDauLfs5gRkmV5Ywl5leN1zdH16SxcprZPPo7JsMmvjUeNuqfHRjUomLV-zb8WWn4s39WSjU-vwh2SQ3KpV2hb128Tou3Fljc1Re7RrP4+G-50ru2q1E6LflNLvZua3ThFiY2L6uTaxK8jDNp"
"6FwP5e+uyTtXzo-49HqRypnvxqNt57MXX6tChB-+DpXT9f04Ee7I1ZWHuURWb+tgxdByPLdgxrrVGhk-S7foQV+jsgxYIjp38ngboADge7R12rzkuIXZRn4UWkZej-4mjgqyJBmCD+z2P8PhGA+3Cx"
"9PE3MQwDFXajpeb+rk5OtzH0uLFko7NymDxTUdTdXoI7r-tl7ErGjHwCNGSRycpCi55Hd8D4YVJDCXj-364aYezPdp4uB+HNwZI9NajLp5qmjd2igE2twmnDaFQlj8+DAT0hj6+Ae+QM9yyGkvP83c"
"kdbT7ttHYEy3XAc3OKamxmqYbz5lOgiemYMuPkBTCRfW0VCBXB09ibVTG8S44P6uwz4Q7bCQ0aEzSXsY3S2d-c6gsTXAU1PnehfXqqj616S2Yec9NjSh1opKxTOU9RtxG9KXJxO3TRiJS1Sll1Odeq"
"FlZPYPT0PFzzImGDN8ctjpPWT4LMqg1hZRECmM7ReAhomxcpox9yfxczI0S5sCylOFjzUCNZKn9rT02uWNo6DkAJcEA-+jDYd2ruF+gt4HIrcxTi-+N3LWtMz8r1CmYd6Vz7I+MP3lDIjXBqAN1l9D"
"7DQaubl45hYq1BsBZauiAabHn7ZHJVLM41zbFqRWQZJjKrpeEgJqAjYH29QhTca9JjmuNlbOfmQE5CyUt-4HXTdiVU4BvW2fOvUv05yBB5--9O5GHVlDg-xsZNbeL2cY2k5IzRg59k2ShnuUpeMi+2"
"iw8PIOnqZOaiM-VV1HWPjMOJ8LZTn-fwdWCWou7XK0wykJhfQqBFolArzfm8IKcJTHs8tA5dblKRiVGE9nFm5uhmRrIUDgJfqXTg7DITAVWQgseCLWQUV5WEyzSYkhNA0DPRlU+pVRrAYnivmwAwfg"
"NbkdmFQ3BunVkEblhv0bINBqRKVcKGxjceVOVqiDyh6ZFt9WAroZcrqOLqo3ghFT8kr-WwonUrAuN9aAGKv33SS+MJ2MkGyjlsitHCmt7aBg57CLRVu7KQU84rFQyLJUFA4j263GFxPzLfhR3-W4bi"
"2tOQ1rrzFx-n+oAa6TnuG9rNN1HcydxTSYf-hWsBoNPuh-U5CszbBNYpsTnAWn8sw8LRqp+Cj9cogbE-Fl9iqKZp2TU5vpfo4EL8yT+h4Eu9kqTtFUdi6l5Uf0K9dLel3h8xBKhlGhncRa8-DyeJd+"
"Dh-7XysluTP60eY90ZD6VbrLz+LowWANCxQaDT11jZ3TGY-5sJvE39tw2Xk-82c6ExVob2dq8RMg0S7hogK5kmdtu5XhxkGZwTMO-2Mc0PQFAI9bLMAupBjX7EGqKkNOJAm3sOJkQIrwYNfKKtW4ys"
"XB1WOBbktFzEbklAdzBkWzd0oS1COlDR00hav1MIH+9-0qODeQyxhFpBgDasBEIWFlGSAhBJ0sCPfQI6R62Nljp9uJr8OCqRR7H0+LvImRVQmP0adC8QqMCJQOZPhzh44TbQ8ZxoapGMABxlElmMgH"
"URYQjYsnVMZdojcSLi3WFLiXRoAWBVq2QlW7UxIqYWqWrS55-E86GJq6cViQhks5JSIMEi09oGE-+laqB0ZHu-+p59WZJV8LbGQqTkWIFCnFNJFV5l0PHC5pSODCJBnqTbPQzBBIvcRtXHhThaVF29"
"+hR8-ByEefLy073ug1MMQHwzC2dj-hYrGG9aqao817AWIg8egsDASsA3iljNSkNKr6EGiTfP--P96n8DSSjl7BM4z+9ZP1BPHzrQZplANXMjpxTVoWJ1HEWM8YUySBqYH24uDgbciSTzeb06Js2poN"
"CxkRdqyYAThRzY7mJYkYJdZxdDKpcIuaK0rvXyUkKNqlKQqFIvBMehSRwM+TaqJJHfycbrTx6mcomAEimtW-MGZvxDdiZBizwdsjIH6rDwPCxNyW6AnB6f9qEXIKky+kZF91oUyZmAIt+pjAJUADpj"
"haiQRFbpWTQrCYgIsX+6LCYsc9sSleckxVTSTKHAqWxHTY6hRyphdAzDOPxMwoCcGBbwAgYWh8nOpXAttiBQMsdqE2cMiYV5OM-m--I0r8SRhx6dGWDMyMJmksfcIgTEoNOwcDDQDVzIiMzCnD5tbN"
"odSVHZuHAiaVTVrT9KxMtF+CeoQEDOyYO6JEog+M9PDkn0McU61++qpANjOJFE5+UnN0wCK1tqqQFM-jXaoSVUrYsMRV6M3aIcKvtHY9wyyOVwrQYmMVudbTDduCRgwovN2BTpOrPAoyhhQWTk0aEc"
"VjT0WvXbd+EACkuYlUE+kBU8LPQhgskhMHAgWPNF4wPEtmhIvFGYWRY1aRwcbRJu-RkycmQx85pzsEyjm5PIyz53w4+7Q4h4tIC9fFOhzCq9umW1ZlY5ixMWEwEL8yjnS4V2ByK10Uafj2TGaY0NJf"
"ubbEDjMDSJFDVzYtZB9Hrw2XrlQVZARdW-XbESPBPJlqpJJORVhgjdMnopBYfrnfB2Z1VQGEYAmjGI8M8TMYHN1dpFTL7Y4daicI6KXkSqh0CFhklqmBCFoPIw6uiGgQyQPieLF3TQcYTDLxrBkuzi"
"ksYc1xdFj2JgjLFWP8ijCHSM2jSjafGbtcsAoibNvCTsaaUNdROJdYRCIi7VteZgIonLX1QQ8iJf6e6hAICajm-c1LMICmcYoF4N+aab24lYfnZqgKcfjY0hJms3TtbGYZIRMZ2B4PlaaGVD5nFirY"
"h7eUXNYp+1XEcBNwyeQWmlbEQlKVzhmHwMTMRUKvIBLKtqy7lLUnMfiVmTInSAKXfoHN6rr1yeqPx0EWnZW+tBTyuNDcuMgZ5xPLV2VJFZConq9U9ysJirBzDGDFzellWjdlpAtP4Bj82HRQMIdGWo"
"N3aROpmMV9r9DgWSZpMWwN8Nn8ipfmrAMPrgDjwqF6k1kGbBNV0KGEm4qDRxHDwuPQVCjZGwEW+g8O5sI9DPVlM7kVjL3yMsOaglDCNSEqcnEi3DcAMZvUsXEyZ1t3oZEWSdTXSsrm6aOI60e-EqXg"
"tpKsUmAlTyL--a00nFglUQZe0L6YGfazce1DkCIgesMHf8yZLojvjSmGEj4RqpoQoAcdnWsS+LmS7avWiC4AIWUf-ytszZjijNfDqnjr--506lHwqHcrgov48o3W+LYk3yYHE0NGjST0mcwKuVq4SY"
"Bl8yYeiz0K2x+BOmlCMxjZtbipUmfY51yDTSNWGhzo2TiqlXoQKMsQRUIPIrKFgRno1N79SwIuHsX--Au2KcFysDHMY+e1oUERKhuFexAQiTxI2Ajw5IFFGa1S0fKh-Ap57LTGKgRMPPzFL3wrIYg3"
"JV4uc4R214M-0oysVrFqE5UMIGd5Xd1s-8t9G1m9WB+JaSP-vYKKnj-FfbJ2BR1N82zs-ifYe5diNTlngFc5r7FEhcDS2E-ldrYeBvY0PCQv-Gn5U3J-tjD-yGLmz-G+bygy6JIt91bLWLsWCmNjLU"
"9crfNeNWE1maYsaTEjLejM7oJ1fT-hZPdBq7RQCiqAK11RsMvhBOr5Xl1Z9N06Qak6MBq-EistD7YUV6--U2CoTjxevSevW7C4nkHBlo2cj35nXYy-lQ3VJIbxouEdBaE-wQV7DtMWv5ZTQteNR4w6"
"+K7KTw2NQN5iyAq+M2eJrL+CatOU2PI8mSeSH9zt4aUo3826yGt5CK4zxuVXHaSSWEQGLx0uhxPR4mXhhinc8QAIYwfsle7q4-qTQqAf-O1GH+pGE8fRUvtijr6mwruxwphxcBPiKlqMVaHmmUngJE"
"Kq8MCCmeYlp5OEzfm66jqwHA6qMsDkXDArUzaKZXzRKh+T4M-MOrdqeGZ36kmGc69er9HDK+q6Vfnqa98PyYfaD+RqHgSM5U3gCxdLMVgvO5vJD+3r3EFad1y-LyYRFis1d9E4OTuNJJIiyhmdFFXO"
"Zz3xvdYM1o-Qzt7gYQBxWFvviShgQIidb7DvXtSoHikwP--0XO-d4VL4e0Nz0P2ErgEGCKJD-x7t7+nF6HfuJMZoy-AQt2AEqKWtUSYdhFRsimWgLD4Ndg-QwFDgDR2dOdDphKWlTh3ksWVhlNtpQR"
"kjuyuCs2GkxRcZnvJjdW1RWISHw++txd0XVQ1CVuDktZpbI71faDCsiDsVA9CpGvipGIxoj8NFxlDwQSKRU1FSGJopA0SAMHvo52iut7KuHn7um-Vhl2Bho1InLKfU2sY0sHYeLo5cWtoJeQ86k0VC"
"zViFldCOMTmZodHSyXGU9VBI48MdHpfAlKQwkunODpL0JSLP3RWPR9oJ7yNQ9d2y3xiKTreZHjawIpoghDsMSB8LbF2V-U1dhGBktnvVQNnLXKX0Iwahh812Md5Gx4bjVao0fP2x0WcxZ4tMS8EDcZ"
"kryqHS5omtgRkYPmPL0I9FX40J9Ak2T4FlCeHZ2MrkSF46zkpYdNZ3Pdj+U7mPqpQXmEooxWJJWUYJduXhTgTCIXs1dFb1I6kRVrH-W9XCJ353ACRPZVSUU1UELxLuIHOzs6sg1Kay2LHLQFpfy-S1"
"hdVQWEQxj-Jm2eTkhBfW5OrX+1z9uUlEVr6q6IYwekRPDQhPqvwtvCmL2ddKAh9iJDl3Pe4wUYWRluzw+hwxTwVmVi3E1pJcTaz11rWzNsdzN8wNeaWwL4Kn7qBCOBHrQcG6VO+dg8MqDSnsatWENR"
"93F5LBYkHCvqISaTUsixIXm6jrhXKQRHa2HkqzHRnRSclYwaaxq44VDwY7wJHu5t8Nk2AiIhZSpvQ+XD-G9Wjvqo4Yt1EPiIn-dp8pEyWVqWJ6n+BDYbKz0s6JxwSNG9P-epOZa0g+zu34NWBIbn3M"
"iZx05+Qq9r-9-IflIX-1fQ8ZMVf14WA6D8iisMAn-tctWS6pu1Jkqpqpz-Kfx5jK5t8OItVO6Q-JVSTa7HYTLwBKf70zw8QUwEWioeTuXoOXrL8Err+jtfwvqWZwnbv3O8-OceNg+MeDzDG6BMheQ2"
"anMNGTKB-icX6Onhnku1FwyGPOl5EMkj8MWqmm41t0ZHNr38f4yZcSMEaL-9uZ8WZSOu5F+LMYfd45X9jTnHCXA1f-k7+hwQKZFUQGx5j2v3uvLRiuYM4b7UD3qi1-n-t9p+PIIRbmTa6rpaZ05WQH"
"ycK+Bt1mpsGRVYokMeWDYHFc4MO4-rXxuPSU-82e-yvFOuJk+JSXyjwzGVALDX+BzT6CZBf83PsvSafMOe3pZL6Gm95-yMLK-w+9mtFC1FX2hHwkl-OrqV-Rb39zxtHy9Zmycsh7l+gx+S1OowsWWR"
"NmdmPw-0-B0yjN9mpPyRk5wbAbV6a7kMTW5TS-o0Od-L0KAdi-2vGpGBKygNI0qsroc-Jfw816+UgMfZ-AoMvtUstzAq0+DCwLzWTcRhKhZgvvwdQQ4bgyengaPrVHN5v9UYJcFze7X9LTCv8SAUKn"
"L6AQV9-2EzYnwkGMtkokj+vyXRMDR-Aa9h6FtCExxb1eB9RNeL3PZpmy8ddRPgSWKoojUhx8mteF5I8QbaVsG0Fh48xXO3SsEIyTORRW1V7N37GHP5OalvwZrHS+3ZvCMrcXVuO7pxsG--f6PrpUx9"
"a40m2yqKaEnaOIdkBqoLNchB8Wng-24ie0a81q0+LN88EucJ4VBzOiN6Bgm8-iylW-mNy6gYecA8avsF-Cj7O1rRGcwVrqaWFaGf+uWm-S91eRrOcSw9BKKv9r61LIeigqj9TQeb8XIQUq3EwmHG88"
"FWPzas9VYJ4+ES0e6Hfm+p5bM+JuHi7FezNMaq2JdlPeBGEf9yX8D+drU1Zhu0i-nf7FWUO--g8jecD8fHfT0DI4udTWkqGd61YTNJ-0PhU6iHr9NybeX1iRh5GJsNfHysOQl12B+au3jO2B3dmH-3"
"cBcYYU1TjisEcT4Xns58GU5vzCnDKk0QumGjWGC6QRooRbeRzbjsX11CgpRn1fIfAf4V2+Er60IaWUfnq3AEOhw3kSwPlQFOz+7D9DO6UtZt39-sE7AotDxSypHqwHp-M9qgB0oQwYMNIkqSz5D69l"
"UqhYnmaLk97a0cNlPBqNXzlAEICnNke9y8df8i4A2QqvYyKKptwEVjVcB+N9ESjVOcICEtJrfbuIZORjfy8DXFlsh6C9zE2vks7o-vfm7Bpi8AEEIkDisysX5D+ZhYQrnT+tF8lrfc7m9I826bQ9lt"
"SQM7--v2qDG8dWO8zhYhtWmLUC8PRNwke9iJmO0gTFvnoGjR7j-4D4NQKUo89y5w5wQWdH8uF-rT9ubaJvncNMlfn8nm+U3gY8Lx1utLUnspHzZuLlrP63aEdtMij-sUGle1w5BxEzHoj9oyxM5TgM"
"r4kdgjIA7QH95K9GBwfHl-4EyOmWM3ULY0p-KjMDaNhAOuxL+V3Mze-5NEMzFNDwIMRyDg5ve28DOh70cPKnHX+D3cJHaA6y8rPS42xhN2pDxTnn9UA5IDWQ+hjUn8zw8HPVIgHnfxvfdyX76kX8rx"
"8pFg-CDiME-v3X+-j-Oael5gCEQNf-W-+Vx9K7yI6db2KTz4-IpkinMU++RRnu9zeayVn77OAi1lq3mYC5M1xN3ZOZCknD1s69UgIcJUU9rMqEYZUgR0HshN6t6KfYIMK5sAzEcMW3OJqUIzD9ZT8S"
"i+AWqSssGGvQpH4GfQQouvMw5+Y5psLNoNGHxt-K3JSEVY6BJHpfjFQUIakyHMOEE4v28yePWUUtwKywhphaE5hluSgA6CkqLBUnfYUCn2PorqA06sH5EchZ+ciysH0-2HhGTjISN8nRl+jOII48F3"
"8hcgM+UkBJUuIkgVisK5vbUCOBUhNVhXS6wAoQaegQGFVFbnuR0qB7a-hLK6aaeZpzDzE8e88DRVqAKbi5o3iMeWQvl5zHkwZ0xX8fT3eAGBOJvhrMwnLzLi4nIgdcmrPBhxpDS21wq8N7KGMaWNsm"
"pwb+LX4Ib-Bh6we79bd1zmiV1+o0p+aUcJReoMXunOzsg9WnQ3-RvkFSgVJdhpiyapqnU9CxJvgA1ZksUG6wXpB3pk+Z+bsPy3-uchStWGA1iHrA1hg-2WA8rtIYXeaX7e60vpJLoRBXCtttUAJBTO"
"bjaRtyW-8-S0v-2ff7P6KATaOfhYgVYmZlNg+ehSv6+FW+O-hcNK3o6tiuG5v+Pleo+ber6AGpTedhY5CNeQiU1W5ay1vZiJ4O+Dbc5wP-8Cj0fbGlDX00oVHmpfQvcLqu0qrP6td8Rctv2SNWPLWF"
"9xT8azUKKTTPaHvsbc1Q+Hd9AW5DI+-8TawX52xaFsgfyk8kK9DQ-sYq1-5FN42Kbo80HKfMgrAG+GQ6hq5+G1vDJ84hecBWXEMQ40Kr-IuwFNnkWBIw-532RFf3TONL6jK0ekExsN+TEqiP9JFz7w"
"P9pJ+xDYQGG+rCzPCNjeYhlnRjYB6hAzi0rMfRZvRgv+tYRsnoz+x7ANoorsnPOLv6v+vl-AJpL-s9eNU4ue-nxMj4fGYcyFmloryMDEFPFxSHqYoTlx+0BfzZfOcka1OFBPwNMP0T2G4iGTl47xNl"
"-WhEpOvUhICEQsDit3zgtZAwFbJeI47Mtj3m9X5KLXTwcF0X-u9pT6nAzhdVtRp7+NbUOTdztFLR2b+5s9v2E5iZAZ4PNnvk74EQsou+tp39Cj0s4oSGWfw+XJK8XzbZ7VUA3axGEdYd7-TijuxRkM"
"tkMAkvsqtUof6J5kCuEqTJuuLzJaG-5Plg+9wiGUzEb3wmEaCiXAn8ID8FAfCQMF+k3+61+ZjHn3abkP9DW7cOUguop3FP4gzACOdh93E10CA8lfqbrkx5AnyOoxD34Xn6aHElUzSk38ntf+--D8A8"
"gVOTmUmJEOSZni-xnBqiyO3UU4JT-l+vBrqz8TqTe4Q0GKy2RpxnCy6rjsnA8RSYlR-3vo43QoXiyggQ3-77A5SamEgonJRn5PQD3vqvU+FA3hxFBQvxf9Vw-UktTsx5mUcf72WlcffcEdqBBfirnS"
"g9fi1f05A01-ZsqR7AqaipIATDiI53t22e+AJCwufANflJi-h4+UpJjJvN3W1GadQf9nl0OZiBWf6jPxG2p9qZVIsZZO-YCWPAWeZvOJ0YvFLoGq83aex5KNzgD2UqbsE3oBH8qw5B4b+9cK9cHMc6"
"GNbNgrQlZda0qN9YQw3gi7R34M+FNwQXMtiDKNE3u4f8hJKP5lvWqgd0PIDsDmEPm5M07v0repjfauj0za6VqEZdJnRKPurSNj5AIm4ZK1+XRpGnaEdd-vcFpoF-DZNuBkmR8MxlrEMzBSNpxNH5zt"
"GdkD2NS06PFmK66sPq-JuyIl1-3Y6LD1--D4JH58qllF2o8X-t-xdTBR8a8dw9W8976d6Dn4Ge5b8XpwIIfpVeFutaaSLITu2YYBNmN2uFJWMKtWxe5s9Q8tK4kSxtLKQdhJQ8iMSRSA9Jx-owj31g"
"fV88Lpt6Tz1MsgmVViclEZo8Gx0GPt4fioHTk130M98Z+7VrwQJ7tItP8D22bdjsPtvH5OSk1NbofjXD6DDSjmAWKsFC2WdOKULYlIT7OV-8n0RSBoyKMsDnJUYs7t3mzgqCVebpTHO36HAQxLK9Hj"
"fHOIiUvgf-dnu9sWGPeDschQTNvBHz6melAHlY64nf+37ooL5CYQd5s5yGGbgLWtUAa3yHnsfLHGwEXkf1YXDKhITr4KsaZbDTtT0X0cWfM1IP8ObxmT93-i9DE78vGcuSMhkywLmKLTzhJZM5dc3j"
"gjjPoBLotTcW-6ujzUJ+nP1chGiwFx-57HMRsRQzGuMp2g4JxyKo21Pu2rd3l8REzY7ztvrpLFgbbulIw8q+sM-60NHSDL6GoNcZPnKzqiHk0wQKh2WEEcRht8xc467XGaEPnpWziAFhGE-doNiOB-"
"9ceTJ2bV2AYEf2MDa1EgsDKj61evk7MvhIoQ4b0p8R+XLGs-9lj1OMcCAoQUVxetEPuYGZDan4TRnTydeVgHSDbVbZTWEedgs49-ciVVezhsvxfrNfyJ-sqqg708AyleruG2heAfnSOm+Vi86eMMsf"
"+1-+dciC2LW5Brub728RdrQE1JRp2XP+jA9PlLr2uueBTmWo2YW0FJafxyWQPAKQ676Xb65RzDoNhci1stncLPA9uhn5KBvHGFLAZZJld3iDtFl-j12ZFV2yJJboh1X-DkpYfTfvc7iAas-l-nbbvv"
"-I04DWw2W4ZMM4nTFOwFyP8jmNLpqJ-b6XRIP63AjxmHBhJpdH47WwmaRIEzXE-9afx+jJ7VazKGHg1SgCkxFrMaJkcksrvsX-2fHyjpp-u4RuxXNEnOS9t6zDv67MlOaAJ7LSyale7QxiBybWVUjI"
"fnuAKvOVaZRJNpCEkGo9CkrA4rvtP4rLGl8L8bdw4Yv9HTqlhWe03IAdv0Xm3qoLYhcpTmy-s8y1s+Bm1EPNMX8sayXAmcOrtMvC28E1XzZCVQmkDDBi6x+rtha6ptFQnTbmnOS365S0BQyDYIk7Of"
"h0w2pmN7wguE5TgPhrPxMcaelfZVVc8wXPFxe21OIq8eL7v6Gs6b9uZej8OuScfjLfNSneSkO2ZQbwe--6hHCTHuq64DpeOcTMWn8h7ca57WOluDKgDbnrmFJXpcnDJwFTKFqUlTrB8TreknY2VoxQ"
"ZF--If5FO3jPLux2evyTvhRlJNry81O7Ql-xZOQ0Ld4+WSOfRX-QrOxnfB2DavRie1G1vIofq9EYTijLH+6-jkMYt6t5RkZbdVDb9faYLDC0Mn5Z3g8UvfRaApFkPP3bVwjl3WNQLw3kNME43vvq90"
"APRXyNE3yNPG2XKl3zSuOFF1PJeWnh3l7K81tsHv7bm5epzqUx3LKYXMYCnw-IQudvYmpjbTr6ffQg5qrj2en-rMf+TX0H-azv-3qjzUb475m47HtHYg44lvw9l706BjOyTA1MJ8z63HXrhP-8KBb-"
"+NWk-zH24rTzTvC31D3kxKcGZFY35ssmBoP-nTkG8hccbkAUja5nPh1P1cVtpef2zr0pXY8J36aH6xgsDk4r+xUaZ1IwFB87NX8WQhm8GrgLUgjXKj45VACUAKf-D6K9z5SF9PsMCIB9AbEeT9p59K"
"DWwqRUULxlZJ9iI4PBSGK6v-R6MP8kemTUFAwcR6282MUzg45hAmWGhzRmXwPTf4tJD-k2Yl6jKQlXeQ6TKMPEXIgGxIEYmBY4V8TilNaQsy0pShSC5jw8MQdyRTgv9bZFKO6ATKgOR7E0mNGFyxBC"
"g+I+0jiRt6fqUTnwQluV71OXZ12VKeVouXLhCY854VIeMLGWhyQcrEYFrO8ki5Gi6LAwBTBx-FoKcmkVCXtIbZjm-XYyv2IoOPyEjfTBZi5WCnEH-RmF9x+BsrkPq53K5aQkMw+MwMOHISRoVGWRkp"
"wFhJoMCIcCZGNbmYAU2kZQD2XB-2tvlv66RRsDih0PTz0sLSTK4FMZS3KJAyZ4vQcGYVwPAkefl6gDn9-j7CwQ4SuEHh9OawBoLBIjXQ841-i8-Zz55UQ2PtmKhBg2HvjZfNtABA5lztmcSl6xAnEJ"
"mCdUCMD9zTxGbExiIPBkQTSMBrEWr584lwoRCwiQvKRBei1YEaUIrKRTAHlasGHmZLGTt2FOvKp3AIBqpv5uT70tJO1tinVvuoHM3GKekqpCiiPzM9YkJM16oh5InmQAPQ9IY40QhA1QyaoikxZAGn"
"Exd4eu463nqJ87FjCO-oQRC5CqHY3HS0vhJ9XRidqBcdgjRjQ2dMmJR0JiNIOTYLGW49QwRG4+TSp9RDn2lKMFUfBj5BHX5LDIuYAoyszqTeGcDQZyYB0xi++Ovq5PNgRc+iwRzX0M4Kg4dLjvxE9u"
"+kr64yUyZW-wmTmtOArm0Ni-L3zb7KKHwWZxr8TVIun3eMAhTJpNXSwsMVVEZTTOshm7yqRPV9IkZwK5M8mNhdQkDlQhL94qJSaFKEBepl4-OwtqjK63tE8NQ0DDOYTNXD5OcXLPUlppgSDZffBQIh"
"19jjPMebPMcCuOXAFXT+AXeMdWc1s5O0jYfu4WOjv-HlRgVqdMxVE7hLG+ZJWnoNTFhMz-6vEDiClejPCjUKXCXKCvXWxHI5pafS-m8mqgpb5uOxoasbT2Ywc1trFq+7IBoKJiSP-3viWKNHFLGUb3"
"P9xYo1WgKaRAAP+R-908O3X+Xu5s1D5uuUu-sHj+OQ9PpbauUcqAlkoaMB3lXS95-gZ9CpHhtgpquz+D9Hjys8XdU4b+dSXlUliua8bwldIBcmnb8SOnBrOtvGRY+ejI3quIkwf+L11pbrL7-wWUUC"
"3MJXXk2uumQsT1MjznidXghaFsMhUnsfUr+Cn1EAZSSpLkBvXMf-0oiw0sD9fTIdwkkBtgC+PgL9+x3eQcscBjl+ryFGhyN3b+AKv0dz8MbhEg7O1qPzShx4dOxKg3RDjytbWPXgSaJt8rUyreE51u"
"tS1jlbmqqFJl9Eai+FIhRV8ChJnapWGCDx-FjkdKleGyYGMxx7UNi6nDHUU5dNc3-bzlKlXZGE+ep7L4HgGl16UpEoBphcPNqSX+3xAjBk8IsHG1v-7n-rZ0Y2zqYjDyp74G2SNyyi8GByzqtpolpY"
"YNTXBoBYTaKBSBbb+SgYMiMPRVLBcfrABKYHJ7WXPWXPFP-DtRQ0YO6gEt3oul0Azq46BYzTvDa2DnDVZO6I5HUJjML0v-7GF2gjiUhb5kVC-+FNt5W0gugRke34isnmRv0LyPkGanFqcIk+tR2LYf"
"Cy4cTEw314hwPhoNQ7DJf87sIgPRwptM5SKTpoqyv0DwoWi6HbTMPQzTa5-5+CldBSNl8EzahMiqdL1lVPB1GvyosNGhYyMBj8QOeqf9QqUYgGHd3YEa+yyet1YB8esPbGlynDOUtvWxS47XyTphCM"
"rRVj1fBff4mZDW7X8qbi5f5F6PifobHFdOQBoYWGsVBXfaILJzeJnGyvT0mAJSvTGIJ+AjYmnlD0rhxD6hJPeE9VwJX1kP1wQ6+gIKb1wUh3RXgVETI1FsneSng+CrgI18c5JvClV3jon6EcDYDfoc"
"Eu5AYah+NQ8+FEXI76EsKM9oDqIl4mki3TgIC5rasuIY0XzIHq4YNwEIgzJ0a44sPzxGnk9A-ETlITzoGvJ17CYMPnviZPAw0tEEhfiMRk-oVhwvpN6fOn4KU6IE6xcmweiW0rJk4Y1EckVwTNIM7E"
"PeIv-KWFJfgzeNhdRbz5G0TTni9JXqo2GFwlmXf-4MIk4krMNBdF9L+vma-HksCtvnuHlPPsuMLxklnnYGFvsym0E9lgPns03cagq3KjKDEN4OKeOsK3Av2Xgv-oPHqSQh70o-fFN-3Q752lii7VYU"
"b3g6z4p7q49uxEHblzjJvcajs0co-x2ByZRR-TyP-WrHQxZ9Gd5PvgdoI4KkhNLE04Mmv-JDQGu5fdkpiUg+dYhsEDje09XLQs0Sw4ojiIieDwIKPv7li9JSKinyb68BBq19D6U1Agq--b90Nh+E+K"
"-vSCXbCKKIalpQ3IuSQTaOqhtU7tjya0weR3Zdoshd+cPSvDgAzOGyBH+p11m1QZ13npX8zM6ahTehvp1yYD-96oKgZ+IoEXx70WyPHcny+lh+YADT+ci0p72JjYikGNmFFLhzC3UGA0f7j-egpeKu"
"DjKYQcJSingD9axEFVIAZOAg6QPXL34dJ0B5tEoSBqAQkGd7CsdkE41kIhD2azUPShcrJK6MA1Pj3XDmqSN2SXLjCHzsduv+bOmcwJKSA94T2QPJSEvLKczXD4v-wxkockj5WkscIkkWELMQEEedTH"
"GJ2f-9aZle8OZ-v3udSG0BkSpgfqK9aiVmSE2mY0PNp67uOtJHYSGvnOgPwLiNKjI4rKMklI5pV17u5Fo+PPczN40IuPB4BQTmZsSFHfyyspSmGEm2vvg5ydGKrftY8JTNCWVQw46SayZ932CWVnCg"
"xOlLkB-7VcwZ2L3KY8Hx4AtdAYBWxtlTij07htKPFmI9jopTEZVL2dzbZYPJHyiYvLD8rriLNVTqscGmDTBfwj1PviPDgGsSJzHLo44+cxUnQmU3Na-Mughpz-8SZ4o+T+PC9D0xRl5OTG2a7DsktX"
"jT3GGsZNspbGDUdKYHSLQfKB+FZ9uJ4GoZ6Y7EZXI4-4kG7UAIvnYCP9iRljcSgUw+NlpFlkXUylC0HirEeo2glGR-DhBzhi21eIAJsyZ6L8rUeD+BnlFLcj44c6rikEvozqDAnul71TqJ17F48dHL"
"--Z8JLRnaf-Cnpmbbgk7CRKDDAHMh2ssCmv-psH-oc6-ziHrYLFG8PXfOwsKWfKMB46cw7KLvFEhHwaAUWAz+daj3iJNVj5Yj-oYfWsU+nZ5ABbYQdKW7EFBYKcvcyacWBtRFVNaPp4whufLR77FjO"
"GZwNIJkzVw0gtyoy0GillvGGwLln8bIflP-gfOs07hpYEWwTyE-gF1fFcDV1hQFwzV7NcnO0QuLOiW72FIBc0Yn5LLy8mBi3mUCN8CrUy0fP2qAC981marAkNiydzQF0zk3m0-Okef0j8wyjHIbDYO"
"EbLEeK0UJn3dKqetzDyMnOt7OEyMceBQPio4Mo1NVICb4VQmcVGRpLBHVUROjODr0YaiRA7N2NBmlc8J0fRfUnght6XCu-9t-nPfu9TEtRaXPzwiFg5gOutsTvkX2w-dumv39E0DA75VJS8OSdiNIW"
"MmrojSpfb-+IPa9TLk9PuCJbCJFssPxeEr8uNdjSFZPzJbjyt9AM8Cy7CLJArr-9zN-6tv7qEH-GyhXhAQZFxzheQDl2H1Y4phst9tX4GMQnpOP--5jXR78aQm-yaQrBZ0FA+QKtv-i2bUnZheD-Dg"
"oP-KLgRamCGm02zn8eNCY3IQBBNFewTUkpyjOOkZOMaKWdz4VXYIufxof1Kq7Pm5S1IEIQ4QZHEmRahz5XEHv7yAEYdISt-k-spVER6hJgenwmXNtwmwFGVQnxJh16kjkMYuTSf+n-+zozwnCzkMAn"
"5D1+eTgJBXRbpXlAiu0AwCzA1V5DKCfwrV9iQic--8oCsDjNOiYo1xGDiEGHnG68dc-eKmEjjYMoAjBBUWHSnfV9mbOnuDLfyKVvdRTRqKH4VOEkkhaNqdUtgpch8zZb7-lRtHAxFF4QArt-JEtAhg"
"ZodM6T7eZ+XU7x98TBwca-pp0tHRuAHTioiy3Wf4sIv0Ouil6dqjiqhvBjzNmZnZhgTr76L0j3iS7ZNSe7ygSvrCBHNN5BxKpoBClByUbVCKnmbONQyj6szv8D-hIGNotohfViH-3cfVPTms59W-KK"
"c3AU0376qE0DWVdgIpUfIWSQlfMMcdleU9OxHhA53-OvyKr6-g8a3oruZr0Hs16u6k+FlcX5KOEAuzaNmQ6Y7Cn76yRCgApvEa6fPlLqUm0RU5iGqe3Nt3ic8CQQJLFkOSd6MYdXwtDXocLxbeKMrR"
"BxwnkZww+I-9W0wJB38vPO+Ck2BIlN8bqJ7CgPZrCWUOMG87fCzCuCOkwis8Qsk+EwSreiX-BK2EGthBOjolQ4mzprkctigIEM-N1sP-+zFXKwu1Z6b+3CggnVUkG9loBBUJQQaHhD26EPy7tbOjox"
"ybATFgGgmC6HBs7RDhhf-nPBzUaYSa+9112AOIkUZz4LNpFZYAxWsiJ-HhrEuekEJST-I5dqrLWIo4WZz3wMpNv0yqkJxsnPYldE1ksTJECgTA4VrwFkZCVOe5YMbmQP19SJmIZVnDE3jX7YlyyJfM"
"xkyKAcwuocn0pWSxfOwBl1Kkr-gQ88YAfgYpEqMK-NKEH-yIvbBwKBX8PgOA-9iT1vNgqbfPWPw-RYa6AzeFteNopvr-XH8ouRx9P4CdyJl75GfxG3dUxthXASYyDqVoq3Qm6uWA9ipaAW5LY7rNAS"
"MiCXYmLc0Adj+RxtnnHUIunofr9Pr5WgqJYVAGQMDgYVvNqYySa87DzT-ieYxBlZ5cI1DHY5BKYh-OwrAvRYqDwY8aPLOS48skKlqlBDHbC9zJnpsLBxYzbtf4UKCB+JFAT797bZ3J4BDFCqL93M1m"
"EDC6-enmUC2UQBRpJ7xPgDQylJdXIw3ydDDYC1iVcr8M5YRJ0DEMMK7W9ehWcoD3NUilv-j1T5huSjeBF+2LSFaKmufUYKz4ASNrhvzbLPf-E6M5olMlqsHhnPCCegriPVQGztFWVgZdKoRGAei4vH"
"YqmFh0jpMIFPFQcr1eBxPknSv4F7F9qnITYIe391oSFJNzObZCROX69HPZD8jo7+mk6wQKNwqDlVkNVmLWwgyJPdi+Jr2L5dIoujLZMCaxTjjrIeawY8Ey8VKyJX---AAVbEMII5bfQULldq9iBknh"
"68y8NwK+cI3UGJtjN6xbYU+hYhSHnbXt87MkXjGALp5iaKKrhzCQgIZPzrP1wc4ZP4SujGuRI3KThIZAnF8zmzzbLz2XBkeFRDf1bBo0f2k0Q6iJ045Mdno7fztdcoqom-eYSgxurUnneJ-+PKnIoj"
"8mmq+EAHhTAjlXweJkREnEUjrXU+X2AILc04lglmViGpy8r+XLQ-CPcs2hMDBwUStHgRrPS0UP-zj2KI3Y67A2r5Cyp8GqiwkP2XUrgOqwA2dp5KhpDoejIomnFRS3tWlnDhpBjkx7wkOwAEkjYkTI"
"DICZWSvEJsHt06ylJGjjrAf-rZuvn9CieKAJFeGVO+3DT0g0ks76HCwM0brwsKrnXH1LriVuqNVXLDYExCiTIOG+SbLI5gc3rVt0woossoGu5WrItSkimCEz6jbRsqPJBnoDBwwa0XMf6V-RzpRYD6"
"nklP-6ybPUgAHHGpg-lFUYedKAJ6Gd6ZjIojfwtR8h-8HFpWCYxgGpQzsARRJxscAAWgap-4hGiiO3Nj3V6dBoZFaQtywFvDBJ+HwN3uaIk-hTsCkHGrVAoWkMnEBQ82zXkAYudFOMt825uahIai0B"
"c+ZxYI8vFA7pRSm5dJkaFm+aCaPoR9OAMFhuklwu5Y4YsVXS8LVi7KLkrIo3VQIAbh+JWV1EuUoximAkmz2N3X-Tx5AEBcwp2yy-xv9LhUe3PIMCKcLIKIH2lVi8YOhm8GHatPijU29noADpVbeBJT"
"woyfLczetMh-6zjfiViVmf--y2RMWVYloI8toge5ZUYsm62aeu4mDjCSNkB1tLyr8F5Rn-9inyiql+FnIviuDCLZ9NpQIc4MPh33EUnusv1qYcSV29imhS6XBeBLO2AexPN+CVNvKu5DHo5QTq3adw"
"iHN4yFH0fbz9yth0Wvig4NkoymNbBNEfJB-1qx5lA6Nm+nF1UnYf9LCbebHRVCNBPigSORFSpBvHTKLWzLXHXZkbY6PhnbSsPIjvegKtvAihDw6ZVJXcZ6elsIBViGP-f-+fvWxXIikcJZw3vyeVA2"
"j+YgTlmyyaIFaE8QKbJGiNuxsEwOOaYs2scGEUrf5F-OBKwgDYR8aaVSBSj7FyFCDIH-do9acAo1vLmypA0kuMvWkjIDTBpLWasy0QuAcvsj6CGe-H3Gk-wO9cwsdCSQVxO+MV8FFR4RFlarRvwr14"
"sGRKJ9L3kG7FH3GtpIAXVXLGtLUt5MQRuXWs4hL2NGcELO2ncIeGk5KB--uKc6fOQ1d+pH6didgHykmKqsC9bQYjuaZhU52nJJ4s5AIHGV6vRTMDsAiXXIwW9TwqQIVS5N2jgocpdKfCJhZnKm83Xv"
"oC4buNJCIFxpWV5TtTJAZw5f+BE5zkftdnysLetXWFEDdi2WGxI8TnADgN4Mcx0NEPIM-ZIIpWnJr0WgDxZoQioSFUm-s8Ps3J+vjBw6IOL2VrQ7xHqUCkjWwTsyzjx0YBDh5+4gWNNYf8Kp-+jKx0"
"hA-EtInghcy6rUNGMnQzGKbF2l14xrpY4iMlcjcriZ8MjEW83iP-4C7Brd4hhP+jJ2bC7QYcFOxP5h0EIRBBfiYtq3JBRdyoPD07bvAAoBMZSgFghxqCkyOxc0yR4widaVegw7SRUlnCwELoSUGyDz"
"x+oiP-dMoadElgWv+0yY0u6NIiV0ZPxqy0JKTYFgJadq-bFlYqj5nWuQImlMNgbuK+DxSsziiktpCeCpq2SWtKNLVRiIS359q8YPncnaFzSULBras4Lbk6iaiwdXJn5r8ZoP+lF3J9xDLhRkitPJiv"
"CpRJz-PlWUu-8xJSwFwI7-rjeKL0i+d0AH5OICfM3XN-9GZ6Q0nB9EpU0PZWW8SQoSnwOy+fe6kMKB582FbLR6P+k9iAwV7GMBKrpgsK4c69oMVpWePgJ7y8CPbUCWRMQFOhxkWnk6O7EIL7wOhk08"
"s2MsR4eO1YFgeLUkMQkMa--5QvBs5SSF1fJ-4izwwrDBeESr-swm2NtKZNf2sRD4GKyLT4yci4EXCpD5C2mY9oFD56qoBaPiFKsklCq-StBYX1dyhWyuPjKk3HhlSa5rVhviCD1sEdsXx5rHblnKVw"
"IPQj8LC5bAyqFAhSjB0zlr0LawJwMcEUwJrNJwuGOa+KwYkw6WuyOXdYyBIs5W2A19BMebG-8nKV0sl+fAP+KUFlAQtw---bIqcbyMsyKaThIAXhlYiN34R++gYydIOXu6FbMQK5RmyZF5dqTtJRcx"
"2uSkQyUElkR1Lu9XQhRmlCkldLnoaBgWPUHja9VHD8ZItuF2chDdkkCcSEYPS3-wtOpUuIhVJb43FkT8K3eYn4KE00+RhJn-2fEcnUHTo+q+FU0qgMcoJNXYGtnkT87M8BWGTFn-+DkYUCM8mA5yPk"
"Z70KaFIRWevB6DiZLIkqSpkBSjMTc-uwbf73BQxaRhWDuIHtzmZwF8TPEa+RCsAHePLFMA3uKZebMT0xGz0I43TfQrSoUTJXoZ9nWDJCHH1UNY2cHgKWJ-q256SN-Plr3ijraGaiE5G1BKDMaYwDio"
"NuZx2Qc40u0Gw6lKev1nah6HMBTQMYHHSgpKZSGKvEunLsDOHW4O3ubNggYFRC+RDoPJV64l9wohcy6IHTBc9IhwFNHmR-7G3s1YRQhjW7xcrOCga+GHwqWgp-ni1whXkIlWasfqREoi02NKJ3MeMm"
"xi8sjZEnWHkQuqrMA1-4f-UuwauZGK2sKy786dd7wtNbiCrT1+-Kk+GiIY0Oej-QsdBDGSlA8IizFaibwxmqcRYuopsTE04qhGEEogDBuDdG7pZcqAA73hgdcCfQxkKkOqhp6iopltU7p8wrbxO+HM"
"vj4767-KkTfkxEOMIgcnwUfADInHQQXpsxm9ULSsNaZnZ6nRG3iJHCIDw88yTNV6LmbnaFkerVkRQuAjbsFLtdbOBglW5jEwmrRsJi+-3JLjW5581IxMAyi1sxYlqSWOLQMugexoWOqBfU5GuxJtcD"
"F3CEeRgaRwAnJnT1scg9fNaz4a+EwaWb9Pm32weMIsIVGmWPNSoTsuzDmkq1nqwuM8P8n-j93DlCByvPPQKQmHnNwZlCTUB071os1EAE6d1YoqNOGiaTcGmJSxroUTnv-iH9ebFRg7LPxgeCJzSF5m"
"C+1mmoF3k51WCwa+aABZp1Bx7UyeOIf-So6hsj97GUOuMqieDA8ecDp3qdmFkDw6T38UFFQ5mxjjMWtK71mEHMqMcd650gkRs9p3Lcf8itg4qDvzj5u9xORiaGQCKsKaUoSaDnHKBr2WKTy5WCI54a"
"pqTsUcuC9TpwUG5StLdyZfPhJYiGUpEso9oqfRVM8rXDaMHqrX4WPYlhvlQUaFPgpQM-C--hWTEJpZeOgFYKP+Z--Zy5Yjjx6UHH23yINqLeqJQXO2LLAlwdQMdwCgoYo2rW7dABQ45IgMvy5tmzMt"
"gp0UCWUticZUzUa+NnzyhisP42FbNF-Kg8SuPlLJ-rSBlYBqHws4PdJYSRp8pAlYob8TOWX-VzoUEPkCBqqeyiKgKYlEYc7ZEj-5RqYea9iAATtQRPW68tp0xYEs4uVs8TEkagpgVbs24DA3YxJPhb"
"U0WCmhkXx1mRpZBxwHfp5UeshASuJmW9KIYNiT9YIPWtWHq1rOOXD2NrUYlbghTfBwpbOxoNQEPnY3M4xhMpraRoFxwLD5GddzUZUJCCBoCgtcxP67Uu1jeHY--3IRG0+LydSpyrkJiTt3-29AGQwg"
"il00Q8O1qVn4OMUI4eoiDWFawNGvoE6sChnYEXB38Vh9UPHtd9TotVQJ3SA5rhujBwZtrNVpHAPyMwTMhj5yDqUktsDf-wo9QYkfh7bA7KtcIMuadjCRZhB2awiex87zswMRN-ixSEqzi6T+XVMyyb"
"Iowu6Dw3as55BnWRMHe4GuUiic0pNBqGxpRyML18EfmYUtmiRQHtmhdr--LzTpxTjKFvLNOIMAubRDeZKymFhyEMqCCgBB2-PsocdA-9tG01ynFxeZHYVAOg1hjHg4MFOlFIa7MN6JCg0ceFjmuCa-"
"m82tpA2JLv2lHLebLPTsAAviZfpbqbAiZqvCGYiWUQLVnp7u5SVU+jZTsCCCwPkxZxaYFEWVHCjx+ELexWrQUU41Llml1A6iGdmLExhgZKUuFnnqgEklv8uFJJBssZe5pn--3eMqfeznAf-G2eXPpo"
"jTK2y+gB8YyzYcHA5z-Ew6iFFvMidSBo99rwtW3nNbILEs8HY1aJTMyB6FtSNiob-8gZFIneKj5J4fGz0z0kuEjT1NHcniXK0OyNUTVCdEoHlQ0JAVz9C9m4W1CPGgjtcLbXY0Kojc8ECnyhWMPMgC"
"XMnoTHrtWbKLDs-am9jA30FCUQAzFFJa+Rr9lAkQoni2OrNz29+Ri3ku0h3DkkA--Eu0jtoGEKAkKfvzbHYeWCw7mspGxszAz4DeLtOU07YgSzECdzP-Kc0Yn6QukLnDqLAD+mO7eYDletEuWJrSwi"
"UuLY4vNNZWkhvh0v5E7rp4T8TdBuMSSiT7czka52OA16YUtOeyCo8g3WR8bh-OgIOIRr+dCSjCVtXeuFwX41OWLYuAuxhNf-ATawnDA4e3GUbUQ8F8LJMo9yw4wOgE5rjISpPNlg+BNYkPloy8fX3I"
"mhEWrDQcKKioJOiJBaOkgdYXF2H+uPzxkClrc3+Gz6pJeMLJ+Wfn5sRGHVtcCcQ9ZLyPBRiwi6-8nXycMQ1YxpT0LT51dSiQWIssIcpn3pXCfYYUfIWDGHl9i1-IB80r2QNcHo71PO0o8+PKHz5w-A"
"kn36g7-ypkg1XEoMgtq55gyK7vLlAqmjUOW7yNoI1s65c+ZtgktOx+qAQ8JH-Hxwj-9Sji0i4+FYktXMRrgJakG9nzmMi8s3PEmoYQMwtSt7AGhuiz6rLJvloFMnw-nxiQbDp2MUyVnyiEGGrQSxWj"
"1EnLOYEKQHV3czLOXjlQ0XAsJnNqpZAoogrFDu1LlQfMqphxA8z-jKm6hoyhI1pODhc4LCtIOtVtHtS2nQ3xySBAj5eHDKiEtIl7mVqoxora+iLgZISYg0BpYE8rGyqFtFIZktqyeEItkbQNglKUBs"
"xbaN9BYxQ8a+-M2OFUV+KHKjIi98Oqg69e4gzGJLxpaGVFtrK8WDRRJno7ASEBcTJFUvYunsCuXZDDltlgpiPb9chnIag+lT9duSQaNmcWwg1-6lkApwFtbbpBwXNV-np9-VRcMzhy8ATqYufjLks6"
"FnFSMjPPY0MQrYOjT4RQeoWMWEieFjoJy6Dg6ZKzNxwwZ-yLmePWq6FkDYy604emxzcZOfd8adbmhEOKaVhSM4WXwbwdwAiUQERamqHkRiMfu4SXdLvsleUhEoIHxPch8RKCANPK2j6qwztb4D-7NO"
"JL+hdu0O24Xsf5n+brwBA7XxRBJKGRWq5S3lzg+BQu2TmUgE2vhCZInPnm9FBLRy83MARld-9lZzJEHTjcovbCwqkdJwWCV6ETCgTYl2MCNS+EPjXgYuxRoJKcof5FzbLCPzMgL0RdEPs1MmOLUYIi"
"EBWQTGrelugIN2PrzD3NoQ8sxFIVlnPheadF2puIWNSpeBgWqwEATLC9HTt39WVXHnKsCFCC+IWEEPlLIuivXhFxEgZcPPRAeFGRKdg-DtMa3PukicWnNQ4dTGKUmL84enEZ0AVk8Nl0JYsGR7ePNh"
"0IUwUbrP8q+TjNjOsnFqQf-yf-5d2dS8CNAH38J8CJCG8ISwRQ9FiJ9aEqj0S+RGw0LLsMkikSpxA5G5lEpZqSlxYdTl7V4fZph9Y-SGWY9EolSZ2fOTClT49vFll7UOS17Th5A2YsgEAPVM0mRp8s"
"ZFOA-vY3If-GzLUBNg3A4ttc9h3DCLWPmOKGwcyTgG3wakGEvQLMQ8DUkqXYNgZOtyO3t7fELEdqthZIKdia83I3fBtmSgZJI9hS6vc4AlCdvPMW7JxRtA4orStEGoQTDAUWx6Uixg1slQJJ3Yr62X"
"oMTTogITw6EiYAykvK52IQCwk9JtD0o1T8eMaSBiwKmjBCjlLJ6K1GPfgzVLD4FUDBeR1YpHtSBedf38bFoxEFGbkc+FW49G0uAXDUK+4YJqN6DnR2cKsVMO0GgCvPEKM8h2L8arQYtA7MF320Z7kr"
"ozKmbix4yXU0CU28IHI+HZOJxX-DnUBhb8TUL9U4NITYShaUwQRkS5JacWGfS3BIDHjhL07PoxscdLiU2LNJ7xkucr4AhGmAxGPoaJTHhIZ2lVy9fVwwkRYwBVm-B5AAmN9hbG10rGHGSV3Gl2yikD"
"GoWLz7ta8y7kewWDy5gmzbn5JzqYP-4gJhpEkTVyMZlfcs6FFOTZKVWR4P-hWEWYazTMltXcnLFwUn-zsnBuBOVMhQMnSfDjGp2sYUxmUnW25El5YaXONCQibVtAhE7JOM-Unj+HGK5cSADBL6DCNo"
"unIqp5MFqScikVRYSBsykAgL8uFSnErKIMx6pLRQsNEJwwWMJuhTHQRJuUifiWGE-+5M2YwwoaGIRa8BQU1tzxBjzRB3-7puDlps+DCxuLFKpWFqkqhWIZD4ccPoam+PV9bF2LILxMSkLw5CpikhkB"
"SRZvCpbWENbzobOtBwkEkjncEli1zbIHsUMBAQK2Zax4WMXGXePeQK8REM0UihpR7EgIi523vSQ6jbZ1SySBF5NavRwBiONhwqYNHNYNDcYFuGK42Fg3I0T8K5cl8ajD2qEQJWG18IOElCR1vVj2mQ"
"6IdJ2OGxiZ-F1VeZjG40FbiaUcf8UYkwJh+fsItdSHmqLVEOkX51dDtyBvbp6yLDY4q7VatpIx42SxQj-15trNUfydNE75ikrtaHr6wGDqoUPCIwmZJ4-li4aDZhn7E29sElBF0g+fDDdozhJ+7bWS"
"SayJ2n6GyWhitYXGL5PBzOQSns7QIJcuh4Yg2V6paTof6eeaRE3b4EkwlAxkr5krm3tLMY2BEwigkyjCDde7wz01lcG30iksVgZmAz4ADNBkD2fqZeFBacBGml9VFCOXQwAcDgIf+P6eBNDMCPZI51"
"x6+NkycoIwgBcpKS-Mm6RBFskQYktYtSqNGBsxRlFB49ijmeYOlB7q+jEsjEp1OMcWUMxPklUfEpcryyxED4FQhOHPJQjd3JQqxTITnepT2qbRR9zmJF7LRfyN5hv-yaE0YNxVFNrBq1-RJpcm-k8k"
"0j-qWZtlMgAIm1Usyq1TMAJBnMuEVT04wLm5wAjz7Pg0QfPvwZsbLTahYbU00fpsGEMqHTCzSyLwiiA1CdgNPy1UwBKjqOomVaJzRnWE4cB9HKXbczPN0hhSlWgFQMDUpadM6TqPdsVFsHv2orAhbI"
"tSKY-ZiGbIYlB8VCvQgDct6dy2pfjWpxOBiU8GUh6FhVk6hYGVLKl-en2BBroZUDcxOUCvOgWrWepaeDzooRDS2jUn4vNcvE3hqCaF609jF08A3I42Rj-E1dy+ODaAqbSTqpbAqm3-xcj-x9b8riG3"
"z67u+CzLR-0KKBah+vb5MY5ksx02Io4pOMYsdb5vIkQzcvDv2UFD-KkdIxBf51qxsuxPQZFLvfuKsKwlB667ua+vYYgra0yfV6MVyCIcF+Q8kyA-YosA8lyEKKlKJBY770IQK7R5YQ3NOjRQ5Xi1oh"
"jyBUKw-0ESWgXwccM-pqFcglg2EB5ZiPJMI6OzoJTNCC-H8DzFBkQZX9fD1Mmg+zgmpqDjuzw1eogIjDZx5nqyVGFh9Zl3E4lpU+5ZGSglK5XGWzaFEpD4yK7Ee7xKwEj03-8J-5uDCOpyG4oQS6FQ"
"AoA000J8TgEUiRuMGHuGIDYPYeUSP4kwnhrwb4kvfBZv6P+zkaACOj9aHJIM7VgLf-kbKWtJ3IehurdJAr53JVN3PqenAvtaO08qG5yAE0IKgisO3EhGcOrjwgeCkczDzKHAmJhYoEmw54tlI4wf6j"
"lCct-9KQhDFbaWcq2gowAch40rpWtpEmyME2x8OEZs4RCpyIj-e8rV0g+xFRUbtJmBOlT9j7epYNgwmUCBl3zOIbNvDz6Rk4Nn-+D-YkRaHalmglPQebOm09+63Bk6-HP8mQcJaDPQggHiRbOHz4Qp"
"lqmDTScOhX2p2fjcX3q4FKn4g0POIenBCo5BwEor8TVSEeJ5ub69NjVbJb-iZCqZC6iwPf6N0zQlPja24HzmKtflcH4T+HmXHDiEGwSjP-xuUE5Z8nQM6CGVS9kxxEVN53x6DH7z9OMsCea2r5GyMZ"
"s3w+l3P4POJLu5CUJw0KavEdjO8zjrw+DDmeAjRQPHCMzjxcfzakNCQFSR4t2FiHEKloHNRFu4QnDr5C6ELcf-Xpw2EBlop5J-O6kqHVDHa3oyyFK+8lF88FGDmq1uIWJJjSjfmld46nMKFiP2J9Ov"
"xuDSxKmH8CzNBsmNKV6PI6mNCj5hM0oM5--qT-SoWUlHwyFF55ogPLQ1O4nolah2bAeFLiTULbCoM+QMpDzBaYlZrPD+BA16WDSuSbOLG1TcXCClE+1ZPI5n9idpByn5H-8uh1AJMlhCptd7pfDZGS"
"MyCYiH2eGJBZk8BUnamfKvzoYIcpQRvBLAEilSDIEkFKybm0bhA0Uhbm6GdzcMDFjz4BeRIZoKGA8kWLpo2ELR0mVi1qqGrDqwqD49zEwU7JmHhQmgBgja5DDQJvJ--hiFpCqSABWkxqOlHmq6fASa"
"5eD8GuoTBuOYluBO2cBaDpf+1-dtzIOvQwhOflPBiY8brmGkGlQ8IhMk5QGDIJgA+ngWk3kHJR4n+UYlVgUJRvkZ46hVJoSvehlNBADkZUG6jo84zz+TohSnr6bSpbKbqEMm64to-NXVrJndJBri0H"
"mLkfaPvZlVv9vA4Nqdmc4VYUchKopbEkYIXtpRPXwZl9mcXKsqUWhERsveIwI8OaEL0mxicDBsJGld0M0a0aeHFO3uJgGCMrKSIvMq9DHNln1-ZrUGqnoaukU7UQWjCYacMhDsivv3O3mYqUqZ7Sj6"
"0mHjmcdUr4OLVqg0pf38C+Bz5aiMSowsRTq14JQijJ8c7VMqikow+metzKnj50ijAFvHvyjfg5dDmVlWDP2ZNQpD0Y4JMr4Npu-ioBXP4po2xdOrt81xgNSqFDQwUf3TytuDljjQh9YLFMZb2abdT-"
"MyECdcBKUmwoz9Y7R0mBdT8WIkFzv-qYFplo35OPT7hsiOAV6PCH2o3Qy7aKRAjfi9EpTYGdLQIGDjxG9IgmwLmWivBKXFGRBYzJngq1fS4iLkQS4qRa3NnQhwxqRkF0qLx-CHFiXhmQw9iaBpeOab"
"bn56SiBnY5VzmZqHbX8ObcJlvE1xSPYUdUvTne3aYC-FDxErBZPv3vr0Gkx87cp0Yn-Ztql1frih-mwp8AaS1f3cLYthuNVtoG1y3qYBChJHMhJhodVQuT9U+qjRh0tEJ2i8MQlnoMCoNpwgpz4U0i"
"Wx1CDLQs+dQYAGnbh4VUemyD3A+3hpYPy8hHnmsvAG78CZsncdDTCYPVEFBhrlqGVeRvypOS9SNNsCAGKDlkr4rCLNuPIid5SNf-xh0HHR4w6QiXAgcZk4hi2VzaCpd9eLoc3KDLtO7zqgGcyoMa-G"
"VbQIZW4SNP606SVCMl7O-W1RN4AZJQq+jZUUYPYGyM1CyJyRlUrBkUF9iakQhcA3KN1uHNnUKWpaycyqKRJ7av5SmflzM2jBygyaXwcSGOSzeBNrjMisE6WJj48aF9qXHjbN7H0p4WEWXYGMEh2Sgr"
"W4s6yGakHRWloqM9T4FDQkcszWDubP4k4Z5x2xfc50vI77UlD7STkpBFKCtGnAAGUHpVNth46gcmccUhUfGk7Tgg-4vgfU4CX+nQ8biCTMj9GDvSskAFpJiYoJD+xQy-GCYR6Ih4ShG+1x0ZfT5wtk"
"WarrKM9YxqwwZDvE1nr8gTEK6xGUB7UvgdGFBbFZA0ulObqGWD-HC7ov+ZpEEU9EToptSfn5cb+NU+ToYWcTwJV9NDTenKm+JO4SloLPwkLsq8ifAS8m-EW6QFbJn6LJt2dmsxsTA30ycIsY4YSSN-"
"-wNrShDGhOxjmbqO9we-BBAmYRKtjdTdcUZQ265S+Kb+TBsAyHo5qHJVRQ73I44-wyk4GT2lYrxaMGPsLINqLNrTComVbubyqzUPz8YBCX05GVOxUBqBW8Uf+ToxW+miAnExk67mDXz8L4bT4GrIXd"
"Y8sQosd9rDA4iaPgay5i-Rn4otq4sU-xMidvd3FvnMkAnYyIJ+JZS79IOR2bPB2ATqS70+T0lbLIpM0yk+aUvmLRouS1JtdEpD92NJJRzC0tjUMUw8EJkZoO1EupQtF+hFyudf6aTmAg2iEFy0K5fg"
"9aVaIQn4d6u1mXs6en+DkcJLYgEK0oApATB0pwlKTcDOxUhhtA59-Bto+-Q9zE4xz0Jq5LkiS1af9iTJtWwREO04sMiW0mkiY254vpO9xXyPlk5vkSoDeWihT0I1fPEI6Se-gch-pw0vn8lEoGniw9"
"n+h6BhmNyZlPT5rH+FKqP9XPjRhA5B-w9YCLtQ5nAaz+BSu2D51dUFjblpHmJn86EkayQbpg+0RS1pIUp1hnMbjv4e6tNL1IiSzsbCQmN-BxYBEefmUPm2n+pTTE4hgxyQu0+hr5zPSwzxZrihmIYZ"
"yVJvwdEKaFVPwWk5P80uiYkRshnAS0-o29ZCajPctg7rxCxWKZoR6pZMZT8gUppnnA8VpAc2gTgHgAohk2FO-DhSJ-0+TgzLOFQG5Wa83lOI+M5pXiUfowLI7xXBt-Tfjc8IHYxwvYEkF2-FkFeyHa"
"gK3vUm493nPo57GrcHUrqX2RTDcWvSuilFIQf73Jf8TgLv6mon3DqRrebocMqY60fxDFYTysMq-1MeGbd5ihf8q4513mBXXMLrtxuchkVFHtJMfEI5EV4kPL24cbAfAc92UZqH2TWncUfdeVoLI38m"
"j3nLywKSyPo3dmgNzb4t5O6-9H93ts41PETBea-M-83Sb6IwvdifyJrfV11BwiEJNcVDSL-rLDpfuFVXi0nCNsRcP11PhD1-NYzAIfugIOac48nMJshyn8twuiS89-lT1CoysQltSD2YKSIH2IbPjZ"
"+v4fTliNfGzRJTNeNYOon0eb6e-3MCHYtls7kuBlKyclgJRmjR9EcvDKg+LtK1LZ2OU-e8RR6OXiBZOM-2fNueiwuBcnx+isoX6u6-2Oej8P33IwlUvE2tRLBo+BG7IAZr-ehlmsByaBdkAv8qwGvY"
"Q41EYL+vUIWkUg2lZpc3S6dup8nZz8SahAobjsNDeKlHiENXS5+-nlmx9GD0Gv4cTIcLswrxc+j3xfKzP-zLHhI4JKPAIN91t3Wf2c-Q-9LraiIkoyAIGRSeIcVFdxfDMPA-JVBvGutYBgOZmYapOj"
"P+1ocRyQL4w6lEqrkuhiFmi-KA8lj63n5IeE0LDr27VEDgHaybPuSz-L7ed06tyHVCDoDzeAbeuJ0cyWxsycnckdmpD7vaxeIruBQtkpYMY4VoRnD2KWa2rjcx+3xHBfUkKtu7URfgjWoJhhLYcYyE"
"DDcB-W4qP1+y3AlI5fa0X2Rbj503s4wFqcuiHfwJESWH80T-kYKSqYNWY-GwXm6-bJ3kN695mT6HX29t51g3pW9yqg+8jeq-IsERkdyFi8e2Biv-DjZrodbDUmxxr58ZWVYk7+RSf+r-iYzYHnio0q"
"3PMyshXFsa-osgcsrBZh10ueiPDTkkSyyG3ICoq-A6yKiCRaw1MxUOF3FaoF5IaGdstjA+VgEum-eCdZm33LyH-lQ8qT8iDMbXAPq15g3VaHSreJr8U2BBKYasA+tZxHbTE-qZToyYHF7BC9AQMYQl"
"u40kawiwAqNGS0FNbby1B26DWaPWGf8eqe-H4BlhgMh0FaCGNnmsmImV6z-ocQO+jtOPQHOZbal-IYQXhBpZzzXH9e+Pe4pXKyyxgn+JzGqdoQH-9nmLrjVqAI8JBZrlWrStVLehIJYIoTCR84oA4L"
"JcuPiNxjWEjKHcb4kDgj7kJRVfAuJ4wwyJBzgXX-8bkZagKUFgoHTF7J4Y5OYP+RA8E-gnkxqRDsZDYCC4zC5umt3DoPmQm2MnGDGyypwVFtFGSG+MnHzpFZz6ZtDY78E29RnePgWH0o0mW-+DDE-E"
"20enwXjzaKBzof5EK0HNx+ULOTvtd8Q99G8jzopUogHvfCUh--kyZ3C5aKOMUDILjV5ZtOLsQv5W-DLQsRQeNXUP3MTOV2eBtUv6tIQOrGUT5HGf8jSYne4Lg20xWy1Tg4JeSmIF4W3O34uMMf-jX7"
"mqdZYv-D74uZgjX+FVbbNi5ZPGK8jII37KFGventNL-ZtIYeD4SG3GsxWKgiWmx5GboLzJ8qGwXJt01lc2cxDFhknaivk2f-0a6EywW8gjZ8MLLQkuAj-FwHUC47BXU7QGW1VfYCmWonWNcRhKvbbQ"
"1MSSRHhyRchGMLMJ2zhmPETY7Mvsom-ESmXU-8nypDgTqMdxJ5n5WiXS89z7dw5f5Xu8XJBNmJtKlHIelSQXwFRg+dhQ6kJl-RFJbYf8C4njMsioGGDFVheuJqqiK5RI4scY+hzjnRzGFEkbCKbLuH"
"hUBgwivppn83jv4-BWfn72HA5ZE6o-5fJrrmF+TOY7zUzrxi6iEl6ILbJP4fSQD1OQsIjMN-Q74FKCchNcnCyQ0ON26O1+JcUwxnspSU709x6kdwESBlY5da8XV3UnBvsRydq4YF8QbLwNqO-+DxcN"
"fHrRIlqVUetkB+IP-5m38IYBtKJbOv2cM2lpS94gpGz0yE7uM3iFZfMb7h7LlPUVVwFnXc89gDHZo4RYoT-WQDqL5n42o-6uVCSn-MtzHqwssSbe7HRAMWp8HWgGM25mF5uI8-pE3wxCF16tmvGTfr"
"Duww3-l+QxQe88XKti4aoovAgq62jtwSr79O6lcUY+5lq3HrUcVwmBvK+lCliiaSocXnv+FxHS9LQc+FwvJ0BP7lxhpOKJnAgKj5WKaf6m-iYbzNcp-m5q0anEsofnlHXXQjFA4GCWZ8bjYwPckUfH"
"pl6T3PINLRNedKCgtJy8Zs4ySoe5EU06E6bXZ+HbUVNJQpgnlYb-5VHBFiWCBo8G+8ywjFEdkf8aF7gBgFWAUGjcBbKoT1D+cNZXWEF3Fvt0LJShcHnz5WfIXVaOyBY2zBcDClE0lZeuSRHJ-2P09Z"
"t5l2p-+7NwH3o+mKzUyPthOzx-E1MMau19kBJsvT6hd4QHQ8KhjV8RD+enrt5hnuiG7hmNabANmeZGtI2GxkTH50z2iJb2vjLdN8MpAWEkPlKsepjqyShnOJ0X+dRIc-XQZHBBYepj7yZiIcLo22eo"
"c2ynGh0b8SFX6X9bRWuJxw6tlKb-1ImLajYLluEoYpRfoJqFaycIeUIHHDYqkyE4zZtNpmVH+R1nDI-NjgmZEqmEXhRI+pmMbAB-Kk-6Wwl7yipzAoY68rt5rlJRDAzvsDL4TSJ9jCErQMIgZny0xS"
"-+RQZna4fcFs1dZPZxt5EHvqpDSUH0ieTxorLj3WgCxep5m52-snkd4oxZkVlEwMQEhXy9LOGhKE5+LUnxUiLNMRkt4-JSDkhV-JoKleZJ-whEZjuvmmmMwicSwaEi-zvQoZSyeaQpE59DFI3Gt6Kb"
"lP0g8lGJkkAVxglpGPJajnaL8KON+ptKstiHP6eHM1nJy7rEDgnbW-Rx013ouPX98O-5n9XjHLvPU+Zvsl-biYwCAfSEFFz2g49-M-Fmqfr2V7-c76myHFc5FQYEpouQNfhdRqj-5MrYW+5PCZdYfi"
"1LXOwQHQgf9K-otAq-0+4OguIz-9vWSrzCgTHipiaGwkGUXEsJ5KGMs+Shpn8RLS-Mq9dPX041KydcizRnPWSf4bQNlcp7OZ00kyi4nVkasCK0XCwimsgx7magSCWlINkJQ-L-K2MESqQ9IbO4ry6s"
"FK7ev9qzhYdMV-4xz6eOXRI8lqK1s1PpC4vsUkdFOlGvY4cxHQ3dDrRTFf0TtKL3xPYLSs23ZDITB-8-gP+H6sb1O8XoPFCgqR3zX735kxDLAwfJ7cRhvUMx6BCP-n-4NcZs5Ab24C01tAwCYCF2FJ"
"NmWXBwuJlX+Dq8YT-6XDeEhNtnkAqRAb7QNZfMQk72slaVe-QKJ1WcEXZbVyg+pmP-nxySgcQeYAlGwPV2lhK4H--lUHWX0NIwkJLlF2YzASWZGrK5KRU72rXZBbyRx4qXqh2F0stHQ3ywAqBA7VA6"
"gKTkW6Rt+n4sXITofKkuNVuTCOQDpTF0AluF0+tw87mZN04AlYLzfBJCHpY38HMD8SCe-7CJfW3BdROg4jhcs05hFKv3bY4kfSzOBvT1JceMxhg8tcH5w5-p1cUPoApZwT1WD-7Piv9WZM8aajCqQq"
"Yi2+y+Vr6RgwwFXR+LrJyBX0cOK0B39jqhbf9GEIlRXTx2eMQFpRRDudmtfs8Rp5HM-bkZOnje+BbT-6OKikKDHQEwnxBGP4uphqPelhFOxpjEiY3NIjxqL+fhhOKjHQwkgijsjcF4tjFS3lKKyo34"
"qDkXF12QXFuh2Ll4gGO797slT2FPpblcEi5ngDyrNSx8vFY+DPhwVKtRBJ3tYrTZWGdkP9LTK1r6CjX0oqInldTk3sRKxIHSzoq99jin8Uaw-3uysWYbK-6hzT6fKZKakNRArmGCYKy34qAqFFFDwt"
"O0tGQeIIOXh22NWF6x44ekLxUMohrP-t7T9CYM+FjYEGZAHpOLoKRwhFnVsX3OJI4jBR4sJgLoB+r4wuTQCaGPacysgnYuizTClo4Tveb+jyYWX3qeFbzPRQoCkkCamM3xysO2iKB5EoMAPWgGfmeA"
"ZIAnXij41d--Qop28wEFDEGEISo8dtQ0JfVPkJC2fyD32IbBXXPCagiLompSwx-cyu8ZKHuxA2PEslS24kAWyPpsYaztjiGkUVWwEyh-raDEU5QG2--v3QP7VECJk77ACAeLh-SsyEPBkhcC7QfNxU"
"pfIZX4kAJd1x7-kiLzbyxxqLbV6RgggLecnplipYaiXeDOQyzm31seDE0IOqOhqsHHBpJUWWTP9zafrwWX9vt7kblw8AHw5TZ08gVJsNbwurHYTDTMWqNZAX+l0gmFjjx2QsMneSkfJVMM6Ou22rg-"
"8DzqrxP+zgHg9PxAjsttklSxFyDAWSwFNc+DL1Hb4NVCSs7y0EKA5cSGhWn-+fugOIjKhY-g7wsEsmb5fCMfaLA-VojOLgry86oMoREKp6HQAtSA4R1PQgaVlxJYEZb7l5pAa1ceze-QLKQWVJMa2b"
"uMAbAEZj-z5wN5eupmI4FRRwGhf42JMJ6MgntVIT3+ReUymT96aU6s1e-9YOmM5ZBIZdIS8oyIESbaETDTDJJEwePBTjMteHnywGdGQSAN9Ghlk5o9lJJn4nuv8qrh-NqbNEUxo5vrRL+FLkgGkT5f"
"rzmI4JDFuGEwn-S4CdKxE-QzSwaZnAdIe6yEf39h8yxutqKwP-Pzhxut31rpHCORPutoMkC19QVN+0kJv97uoitseOWBo7VrxpMR-+tT-b4bESQUbPyBtLRQppPRCfbRh6rIuWdPEXFY61Bpnlosxe"
"ovmwO4G2lFxcHgYLwHeDZrqR3+5Cj4Idjz4RgqDRIoNNMaygwLEes+VJi-qZyoMGNzYDGVPc6sSvB058XXkJj4HbVkdN1P7c6bp0ND-yy3eSklx1AkhvyI5gYGYw2rNFcQeiAMfY30dH0sAQFRiVOw"
"lgJUczYK4ictqzkfb67-fgdT4nXy4I-Quyvk+3xbVcEbwx2p7GezGOt4GY9HRG-2uSiUeCNsiYBh5CaMonPgjTPoyuVjoLWur-u0zRTF-DCdZ3cZQjx10DIALrCYm9nJYi5VQljW4qgYVmPEA42E--"
"Y5JMDyEYCEYuMalaI2lVyS30gV5h1QVW3kLquG6oUBnpGKeVGfIboOYC2c-k4LANjsR6MHkAbMYk2KemVFB41JRRvg7hFJhWsdubt-hYaAAKDDLEEsjG3LEuMpx9tNqVXrcoofJX-cmXceLlf+oJLJ"
"FA2kJ7bPFjMlI-xeZLMvH4XdPRvDsOyBy-o-kP9TDTaMfsMbBqOdbMpJgkhLVPyX+L18nqRdOq7rJpbtVfsA3gZnqZfYQuLPzRgnF7ca8AftYrPk7gAB0kpRvqgyBWTWspaSEMh13jAGtXqjmqnOW1"
"DqyetE5-JakL+Z02cq+-bhsaPIMp+XHuDaroQUDgaD+5uMfJQXF-EDho-T-S47uILayrZY+nJdIDyZQ9PNEzUR8dlHoKE1vA4vSQ3HO4PrTtthKia7L0NK-W3FP8K9RIKKs7ih+rgrH5x9GXJzIqmB"
"gBKEicfy9Gjx7yBP-yMW8MHx7gW5uPL5aEwZ6znXBl6ej-bVMhfQWKhKysiSLHJBL5vvwIik4mSdmNPIU0vlkH-keDyXokoFlOupQuAJVEE0UXtBaf87YzvuyRVJ7ouVfjTaxzkfB6xEKgehcwl61A"
"82udzX62wn5sNe4KevFkhhomPZWttP0WA41zA+uPb-SjX0P1XpoSC7SnMLR15hHH1PCQi-jyagrkyio61g9fh5zOsGF246lbTWS7L+qDocNF-h8V7qswqlvwAiGPspcpgdVdV1AnbZjfD5zBcfzsLq"
"I6m0oJXY6jHDzM4URntaSJ7ffneIcXRzDeZ0jt5PZbg0unbcqeGcAiYcPrf7VUEiFqn1+ZHAMSyxlqzVeT2NhG-P6XI3FXWvmnQQt9soRlYXCbwYFofcn8d8Se2xQGQizuNeZJn9t60yNnCVTLsv+R"
"h4yPLVbJRORGlIb7+LhoXyI2zUSmN2UKYDF5FlBj32y0-06Om4IHRtQl1lf3OMwLGSsVURUR5gOIeTz5NK3Ga8f4GaDCcfpZo0NuO87SK4LMl1oyMTL8-jIyN5000gZ0s-o3LtY9QVc4XpeG68YxrI"
"amNAQ9kP9669Zc7FEK1EZJUJwv0YOAw0mLGi8kAZsqbM61juAJouRKRurZakxYHpDe5uAgUPMscADmNCD1eD1JrCVUG+p7xlKL3ENqdbO-oXFZfP8ry7vb402kzXCgXHkx7qCu8nyvGCteiF8EHtLT"
"vN9wGkludJtHCyvP96PMVkG8B1udSDkmc22ET1HDWK-aV4zKDXYI0a6naZnA7KTlpPtWmSFgMKmPwqiBzYErgnx134UjMDqE+ibxk-+3vLuV9+YUYvKeTgFk-cUxTFYG0D8WgcAp7L-7c4aAw-aYLJ"
"HYydOj8oWYI8Au0vTgYo-KjCkLIgiTkdaugMTmMSSQT1VFMwJ0OS6GGygbpVQrVRF9E8aNc428wGOJR0VSYFSeSM+nheCqApa3QWMlyiRz4CjNAs3JQAjRpSY6IsBrjzdSBpuCqRuDuQcEc2M5OQdq"
"Skl7Wl3-ey6wfc4qwasFnpfpaqI+-raPD-EpWQf0Uq88DdR2SBTnc8swOJdQHDnZKmHsGtPbkLIOsmsjVTBnLQGqSiuuvZIyuadBDWev1QO6f+Bn6MCsV0WdILWxNAzKo5rQ6UXGF1sSdXVzn9rxA0"
"iUYnIKCq3g+xaFBjiRcNf8-Z8iNQ0+ZNQAkX55oiLngsOMkiiYraKq3SgZIgIAhIWDYKBK6-jmsSI042okMNODwLu8VM6yQyQtXB4yuYGM3W8KtLXTZ9INyTR+Oqk-197wAMUWahWuR56KQxTAzTTm"
"NiILe+JtBhbXBVQ7ZlWGQly4F62MEv62GhIkuIIOhWDV96xaDvFmOSiYVt7WkkFW5hcfljMnkIrrJdRmW8xfC6LKiGssAF1mf4iwtp11F6mtqDomdLD1FMVOr9dBxfIzKpNGQ1RDYud10BsON8W7Ui"
"-u9CkLyu1ClxNm3YlMDh7DMTkHAos20g-2OIIQMMamlcZjxVEzcMEFBrXabjXJdm06fxogOmG8NLYP+lRgSEhlA0AftGkzcmjm3m-aD19DkIQYto1gcyg9XmJqmkkSOVjcIRJRhtcDLzuGgE1mTE7W"
"HtI4AHugV2huSkoc7dTuoyQnBAqfrvEDlNl8eTmFIaOK6GQBmMRgB6L2uhPTWGwMjZwhs0G9ziIJUeyKg2SOz-ZxJpFnSlo7oYr5MNfGDbO-vFci0IeuCPh8Z0VABmJkCwBIUylGqzzQWmqxOpYAQQ"
"qYkUEgOIDqbhx3+Dh4gRFBdBMTsD3Gsj-+B+b4EaHe-O0zN5-gZkIddwoMOvx4CmwwY6oWlnf7XAOEdZqSrSKZjZxS2upg4LYA9CvipMXT9qBVll+Y-+7Nf-pyGPJlLoHHM7BdLu17KLKkG63C3TQd"
"BYU00VsPc2M9dWxp+rUywECcQMCSdTsJxNP0oefobKsLw3XLGtZLpNrPerg98dYBoM1d7b-hOwgaT3IWHfElgzLsVhTLbZKeTae3CYaPapUKg2W-n6BFUhcG4sCGVlehWkkGtIDi7tx8DpIhxTp+xw"
"iSVLcL7w-yjKe0m6KTXnQDGbWm5riUE5ilcM1lcTbUJCRri0RdIVY+wYi20e2BvqRtRcy-67NUXc+Rq2Z7A+NuE539WkqQKdGts6XRpLKGg5Ex-mTkP+1tAhueRmVNRNeYnDIM4dRZdQS-p5ohPgs-"
"BrIA+J8xB32LKTaU9GERIqmtsa5HwjVeyRn7O0jHlZVqAI991N58+cpl0uVzaaZSxCmbOscH3BhciJCAreksnbLRNPW3limgoTbud0klAKGYpcxrFRIx9CzagoSKATMzCE4jhExhslvVExdtZmCeQo"
"vc4KmZBD57HB6HY+hlw4veo7QKhgPb5q6NP6-wNIGpUyn461A49ME4yG3D8YxOXNQ8vKRlWrygs7uZbjIATG4jx+DHRTgx3pL9HL4FzjXRoTPqsphih3n8OjDykUjjVTdrWXuempphp-iztZZFStbF"
"soD9bhkcXSA2QRcaTzjReFsuazucF19AIzgba3BABjM9th6zgD+ZRuMouB+PwV9c5-Ep+HACjmFn8alFYLSgUNLg+JdNIYZC059+q0fc5bxERMwKbo2k1KPC6RdDVwxchovlslZ68ZK6EJwg-YRrt6"
"HVC2oie+5F3EMKwvXm4sJUzgVRhZ5lzRaIu2PbgDMbETkjbaO9kpwFWYdV+JChSFeZwk2mnvIymqp4yP8jly6YQ6ULWlUNpo+MBxNGxbNEeR6OyaBvs5gWS0OS57YaAr92HmGE0nblzrTjzwD7GCsi"
"E7pugDvp-4fq1LwAm8-CpMdPlL-tLIGdq+l0M9ho0rDubRf+5qhpXCh+oKShAsLi7EQPTYmgTIKNRwAalwQqaiu64LSNcxkaUIvy2CXeVzE8OwJ8hz4xmTyr-C3aWYu8gHh2t6KqCLnq8tCxOw0P-p"
"coeLWpfB+dkKqAnoUSsrLKKVGJDcYKzfqCOzMcE4qudTKTcYMdPdVekYXZCTG3b4lXmf5+EGsS1vLH217K59UKoy-CJ7y71LGYo9Vt3PMrygmLF1kaQFedHZhjINdLXgzKpJnF9kYiJ6vxCX3sSxlY"
"fksLrskM1sBDjM3OazYc02WgpSrvk4eVqwGdcgIiYGprVgWwZef9e+LQEEKvo1HJ7M3ByA5cDredgYwSbib9JlEH6l8DQzCuOwKAfASZwEJ7KWr7rCVtipygnLxiS0lqbVScR67B4dKColQpXjrqnY"
"jZ3sSZhfj2ebLiXmDbBQnFFZ4OOVAWZ5-VQv0eCkoMvSW8rOExBxPcO4S60YVpbSQk7S1mR5lNvsKeoZE8jTnrx9ioh1q-q24lTS5Udapk7w1W5s5dOELmDhxqtHZRuSkcHnHx7-zmRY9OVfs41o8b"
"xjfyusXOOZCv49CzLBJ4-IGdlKMZwv3pVmpVAu5u6WQHyd8Ra2MxishnKaSAllWKDAROxC5VSSXyHAcJg4TFSVpV+3ynuhRQCMhYGa+R+du4iCFJLH5tPkODOTp+hwhD8-RP4Xzpi2KiwsISQvD04H"
"hXMToz2IiCGF2gGZJSVQNGDV9mIWagZZELJzUwLEL0JMePcyZVpOkhLWBKr0c09TOgMetmTvI8fWNF9OYLsJYwoGyP4W-sryoVVmSkm9OVnjfSjeYTUkchCPR5DLAdcRQF3mLhTWdu4ypIHspHN0oW"
"QpMWWxtOMJkw7WMDxZYTlMhd5nsY1OVkaCiH-9h-CerYrIjJMQlhwMGFNZIudRnNJPZwT2LljJCMusD2FceVNNq5t5AgiQQa9cQa-Kx+KnZGLaoyYWs3y6rgrRxMUfyokogihKLMj7XFx1AKCS8Fke"
"bG4qvzdCaDbAh+t0ysmQLAbBYtiCbEkuduI9BGTpgAzRz9J--3Q8qawWnrVCjYo2EMMtg9FD0cqPB9LHd0DBW7VsFiHaKRI39W4czVIAkE2fiI9vlAqWfJanUVyiaqZ9NL0FVwjwrRQUulBlhO-ieO"
"FhELoDO5MnGAd1XgwZa+giEH5mTe1wZq4imNizdXpWbuUaRP7WRqSJ07mGLDK3-i7WHLdW8jhMYE9bVGIgO728mML4AueUgmcjfPjwOACtDjyWIyP+MuqRVBK83oVU+Fi9FGsxzPEMdFYxdXFwpEC8"
"ygepyd1QPOn+RHxosI9B3MjY6ccKECBpiP2bGYIOToPE2x39LoGqsmsmw8NHDEESAxaMVj6whIq1yk49zyYOeL7Ch6c2Yi3xE4UqBkw0i86HeZtUUEt6d0iAXuFKJV4a-wBmWWAw02lwFmRdHDNsOv"
"Yp0WshgJmUxFRkBQxRZUjkgXVZE3wUQKLA7k+akwheM+RNSFMlrB1edKVNBElhwBnYiZSNS2daPGgJ2Ez0c12cNRLJ9nxN7QlMiInAxoL7PAVA6qhbcusEGs3IH6AQO0nBMnBsc1uXZYq-6K6cEFxd"
"vjTgdXJUSOCOnboiqjaf9+dYlww7NOqmD1mKX9f9ShIRBDtQ13t-1OFagiUM0WZvlS99LlVpOFzx-9jhJRjFUsKegIoHIKVi7jEye1Xa+00rUlK8AaRRACuvSA1z+ZHMKxjYPJQrPtRwHYoUR8zaui"
"RmAwrUyMX5ND-v8JdQA-CmQ50tPAVq0ls99RPlrkTaxIGsZnNQ2O20e41pS7G8NAFYPRC7PadJimLx2jJYQmkG39iSs4SOPslGjzaq0u4WNbSNSW8mLw0gl9DSEiG3m-k9yRTcWHBCgMN7fhAxYbN5"
"8SgZgfC4QzNV4OU44CjYmGR4BhjN7gt9ZDDBl7lzu7Mvr4CWQE4ICIvUOFALTImkvqCpL6aUYZv8rdrwMB2sFC+7-Ax6u1HPJrLY3ajsNKt2ow1TI-2c8XQ3C56WPlvONlMcXXGK2Xo-4V1jaUZP5Y"
"8dUP+cpaKVb4MOWqGuCKTgKNjQcEvgkh+FiTS4NHbMCbj0+1ssAIpmSGL+bfcmfjhCwqvyewUPB8iJgmuWsCxTESwPBUoYW6vxHACEZs2MlTBLDHUXkRTV41IBKGXi9yFCkkGmltyomtSxcwwdiRJz"
"GEpjJ1BPFMra6-IvQXBnQxJBOej3UKZMQd2zSy7ZbynLiY2TV84mwHjTbPSazj6cWt+HIbgGr3Zrrp8HTzxsA-IimWNIsGDhRVyxmEuXRN0Yc8njRrQMaZ3aGJjhWDuLSuR0dPoaCGczerauqv9P3B"
"B7Vj7RVTR479GXGVDTrpu2RIS5wGctbZgUmLCyJrtlNeDiiawOzd3ADPsYcPlYJcC0dXe4M9WdmslalHzs0OmkgjRFK2OjfRy2gnszKy37WetpA8wVghEkXXZ8L8NfbPPhK-Ty3BRmigR-dpbgHdSd"
"U5H0TAPazNK5I37Fn1PjcEW3hwZz5nXzRFq5vkBSJPtml+5j034ketNQqGUkamc8SGnHKSBVhUMCCHqyk0IpZYMLgtyFYLOwuEzK1mJERwxvnXHazfOb3+fw6hmtakQrBlNsIXzbpwQq211MSiPw-D"
"3eSQQ3gYE+YDpomw4CEZWeVDy1M5Y14hpd-r9AHgYsRy2VFORlsFi4me0mbSThsTZAiVytiJJh31RgluYtIc8ZrrQ7Q2QPk4WfOXcKVK+bwvD-9ZAkMrqjsm8wqrfPEKjYRELfRf39hKXK90rgaqcC"
"ARbAWmqnUpOhNgX0eTJ0+TacUSnmlCdnWzuLTgLFge2bOjy416h1tBKs15CLmGsFnxPmWxkOIrlEdg0PWQ1qrr3vHzrhA-OwSGVhPRvjbk8JlXp8+5uKJWbMUCYpUYClNti3YZBjSzYNP3guBv4byM"
"3hlA2pcalqEoMinMEmdho2kJNR81lF8Aj9POhP-dESJdvIyrSXOIrqAXZHLlajoZVvhcu2B-raj5dboyconNAKbQkYlVDWFvcIHtLejAcHbluWVYC+V0WQUa9UI0CBErmEWb50aDvb8aPxcTe6ULCT"
"awut31PFLyB8RNKLeEO+9kj8e6QSOVzSwSlXswi60Lw2Ggpw5l2p-N5tBx1Aw49PkZnox7aXkrABTzsahM1sWo4E7-Wv24re2ucm6WJiRZ0PE0jYNg5O8AoJKZA5sGZmZuHFTtu87fHzDfo1KWVHX8"
"CafhTFUDpFgwMMTsKTJNzuwPCwTS+bztiaiYDMPi+LXt5mFMIRcGyR0IWU4MDMtMpCXjn5Mb47BMBIuFhVgXapCFkINve3GUTfTuY8bbFfzOgGH-i3KV-HJG0tAy5THBmMZD52AHjQWJ8S+OuGUpd2"
"Spxcugt+wdmUlPUqywPYp+CR19HS2JRsNiINq5jUhSGFuDVJDyOZ1s1BKxraLDTBSIgz9mBjpjkIwqqhA1WzCtens+WiFEdFwMS8AWCXVCBbIcPDh7tnA7-1NWUkMBi16CJ2Ke77dYyDIQmGg5-wzL"
"OwrGZ1sK3FwJKQRkJPydJBhF5OProOjNnqsBdHIOMsvxJAgDYo3NTGpFqkh5JOxeBKiQkszENGhGwnX1qXKQ4uQEtA-38uGeRVQY8+AQEji8F07ed8GQtAyYJfS+VfuoehDoXV0H-M7DPr2YQf+zCn"
"ZgGnRsg6OlL-u8DfuZ829ThSxQiisbqyfYmYKoDLgM2K4-DlnFeUCGz8bizKEMFBxp0zDw1wqONGn-0kqoxpNYpOMhtqomkxaXchhbqQNkEJ8HV3snjR+ZteQlg5ttArTjlAKhMuCAwGSOBtrMhuFg"
"NyXXbB+GgDeNE1a0CZHkWs0oc7Yhco4lv1Zk6Y8CtCkrmK9C8gCk-A4VieF5Kbvi7oyPxypQy4UwwwwthNPyyeALJJ-Z4dEDry1cSckYlyZ6qHy8qJFKwKhDOQIXKSAzd-UzoAIfHocOdbRqoMBmAz"
"qtqTlVKTLkzLxxn9PiDRtqKF-g0qWafScXCTBCtbeBmVH08GFZN4LNigXRYNgavMv-6BoKHsk1AdwubghG5KFAI7boSwy3wph2pL4k4gZMLxZGDLCHKngZg4Ru6xo4ctUyhRTXD5E2FIinhWd2J5Ub"
"wBokiZq3Y8PCDV-M7cKiiYQIrOZGbvF8jBbWbNOjcyJ62IhwRn1J60WQYdJ9Cza0-P07sZZvyC2Pkvb56xDBo-tZ0udcsjROGfRWqzEMHAJG5tiZvtmCvqA0gAJ8H0JStUJCKuRAPU7LiXPj6ssgFE"
"h8RDr+gvNnnfn5V2gz-+NBud-pZ0ShLYAxGSeFFYSYhTcC5oif6nDFnqnACQycJtEUrDRU8Dn2Mrwoa3wYmBENgaZ5J42Kkz3R0QaaQQFRHJYuTPhokiRBuascgUSWFDqmoqjiI6qmHkQCarOfKnDA"
"UgIozEg0r7UXhSdFTUILfGR+GyK--NJgwXdEE6+jh8Ow5ziEt7k2ZCKZyxzKn3mjDlqVpdT8A7ssKliXzlgtj50YamS0NxKubR+VpWJbcu50JTz3pZbDJjYf6F+YgXYoRA5S3yeIqmyPgzbYVi8vMa"
"sgsUIKFEOpuzcnuFSsAFQsWOYxKRbTlQiRllcBDLO4okTn4nHhSx-Jt4tzVvposHXGqbS9ONsGCt-C4xcl-TzlixVJyQOUuvmqJe-MTk1lQNXi2y-DgatnCcHAitQ3yEV-9C0cJlIJDKRhCzixiKpB"
"RROrtwxwdMbs+bjR+nSUQqiiFqzj5DAwCaTO0qWZ0BiSo4lISTymAZouWAt9xp29Wej1fAQQkU5EXrIEfchvFmyCZ2OK3MqjoYoPOPIIETOzGXTy7IjYBUYLJLi7SCs2tXL+VcnRVHGwcPZwHsaY4F"
"rSerCPLUNdz3EwAE6g0UdJYlkxWqUDo0DDf-VlGw9rr0GOsiaH-pUOKnY83kKMIGRgHrKqJxkaVYRWIHeRTjUtpgI2bHhyUFgQcQFxDvN2F4yera1HHT-609pRr9KgzzksTazZA-decwtEHT1SyJFS"
"9fBMwW2IFDyCRsQI4wSHDKiezcnWvcCkbKe7l9OcODJ9EDrV96WhnSo9NLYs1H4emgg+dvRXv2UkYgkTRHHUkgtpTn55xk8imrcbguOksBVmhNHhhqCBrjuNwaiDV4unCW+Hko2H8nipC0LEoERhXR"
"MXS2y9NlXKE1pmoYRxZkQWr3+QOz+Q8GRyUeSY9XSgkJB+jGoAl6cjJKH4cExi1QWeTGEZ4UOCEciieZJpU-+FksRF4V7AB46rkzMivTF4ybwmETQRryuBKBxJifJhEgspGir4qqofTzEgTXmZ9mYn"
"f1MgUpce+DSz4JROIkWYwUxKsgsRKGHBKrEIByr0ljOIqAwgBIUs4hj8MMv8vR2ImWOAOPpZnMyZ2X0CXHopV8ukAA3FBTKJb-P1RnL4cjhfE30ILSIYpi+wWqYDiOubNb1tsaue4KMlMrTGIssSLT"
"J79eOLOnYCFx5YT5G-nxBfnZiormS1HyYyrE6uwZuJ2LPo-MKyNDsW4ZlGk7KZl0XpVPAF0R0+nCrWDQ8ZGEJM40PAEp1ka8Iow6bmTzdsRV4ddCKohjrQFFgZPU3TNlPSYCHrxwegeqJg8oV+dBx0"
"YIoZwu3jxzmPa4Bc5vcLTahCze3aWeG-qaoc5+TK5hIloVCA+8KZSCI1zB7mDZsrGqVT4DeRUGKpCN+cgmpgUPmJHXz9JoWNfxxnUu5swoRycUazchI1ktDJnSaZjX29-Yzzzn8Cgo1eGilhNDtzsB"
"bEws4UFDJvCx3Ay67hHg5JLQMDPphYSowBORHgnKxuVOcuHkQwcVDS2CjbM7k1S8f3uILkolOAI0UIhkbMA0jQDMgTh3nZwgENmX+9co3ZJgABqDOMHlmkIHfsTiQBrYjyFgeoo1vm3kdaAWis0jw7"
"1LAYNcsuyIIIqwbydOX1FYNfgSnhlMUCag+BckRVSKtCtq9tZq6BU6+hubh7+pqhVH1cbx8yiFpH79MeKEYeQ5mhokIL07mBHPgFdJG3Dx+lTk-4dcuEyk7Gm3kCdgyYWLlWaoRAh6xRYl2Z6AmHz1"
"0VgxQUrKGlK8hg1NgeAlXuXfz1lwiKmB0kNMu31TlyPFKDh8Q2agCYJP4Y6Xk359CaxJKH42OooKQvg8zWStavZ6sECn0xlhKkxB7vp+hD7cOLHSowqsetfBtuLKtDsXSVsP8GGCC5atJvoCrIQ0ut"
"wTlj-VcO2nup6s-v08vq8qbDebq7SvqJ8jeTdglZETsW5MjoBTf-Zj1I8C8ru1PB-uoWoJkPU3ezgcRLh4uDC+dV--j4AkuYI-+TjiG4fLu868n+vko7uVv9Ee3HntBbnjb+aIJ6pSFEasTULl+6kK"
"uOnEZ9fT2AOGGSdRVo4VbxKDmhgYKPrhWkyk6oJcCwG6WtD9La-0tumZnWuvydCDzRf0sIx3ah2Y7Gw7iZueqX5Qh-l-TC6uRIgUBkoKNnTp5fLszq9Hph2aeYfPw4fj-z6-fC-Rv5Fji2v89rBTP2"
"fLkuIcX0chX2sDD0MxZGFusvo13La3PZINALCUHn2b4zMkDROdlX7-xCXHTuZHR45YKuH7mcrLCj9rdggshJn6k7IszkORnODSV-9CXuBieFNhqRT+jzz+RClK2jN6cRzlyPHzQzgZaZHkf8C-Oopt"
"8RHm8JS2ZVloa6TswJQMgRsd60BTYEY3L3oGEEf4RqZBJwkHSPqZkksqMjYcymlhyQIl4EJRRjsgRciXkdhkeoYRsR25t4NsSnBOj0udMQKMUgYi-BqzLqPHENTAFeXO0JKOgggJAcxKfC1GNRHy77"
"OKie3jt1QgIL0c7Si51rVC72I9S0uwwElyrsNpf0sXUAMUfX02UvFQZS1i6vfKZVgPwwKAJC8HwqqFoJ5MkESMehlN3Jfg6M4jHrCVQ9K6jCHY34lwgGiPgz9DU7-AhH6EbK3WD2oGmaAHsS0ojP6X"
"NDAod3jxMQTOWEWMjOoBjqVLB0G-r1qlimTjAkFUpVxbkTZaOINCUUqqVaSJRrQNLQ5ETNDGeZVIFMXEtry2BUTuZmxejAyz2tnSvEmp5hRvzZJC+w0892AFn1GLZ2Y4ED3wZORiB2TyltkA8d3rOl"
"IzcMO6UOJ40Hbw5qYNonFFk1tjGBwUKSQ0Akjp0GIRxJ-p4MmF1588Xy6z1bJgOiyOhCMoUjFnlOKizL+4bNzZVi8DD5iVEzzACeEK9PZm6vlFQWADN3ZlpbhhMyroTyyjvJ5nzF8Na-Pv0BhdNoYu"
"fryy6BYzlqdv7s1eHA7GNjsox-Y0UKhDj5VQQWcFCR99MwhwFgQkTVErENi495Fq4bIS+UlBFixKzQ0C2dBm6MXswbFlI6OdW1QAm-BHLGNna6SjJAMnscyO2KJJAiMrUw5uUioujEp0dRcNEIIKbn"
"sjUlQsKj4ooZgocBiWhPmkpm3QxsiRQHNjh6nXmNPNOKaFbGabHoZd89AP6yOxBo7ZttgtgSPoXJ0Tp4eEb1+M8znI8+qMa2hBaM8gB3M4AiTOGhqaXMNEzE4yvQOU-+hFQhmPyaveE18StChjblJa"
"XoXEf2sHbng5Sek4++x2qEfCvSA3iN2pm7e9glmTBRgVw7rTklRTr3nVJi5-X44e9VmMbRErUADlZhBy2ilTKeAbRDoLjSsgmKw0fXmggTBD8usQJwtQOy+H1+jMlQCfD0d2eLFLuAJ3oW7OWjCSED"
"zsuGdn1z6usW5DxMQ4IDQ4lTgqxoKz4f+QoqvuW0jU47cAcEceL25wqCn2EjJqQVC9MyPBmdveJ8SpAOT0AE3rOjYbOPptgotsnAkUWkZs2fyoIMVvYesP1sJ3MUkU10OQVgJGQCWpuIpZltQGgOxY"
"tIhERrIhnUADoi9LnzNc4Oq--49dIAZlrNK82WvRq0HDA46FQ7jAaoD6dEoKXVva1OPj7mWh0meBAZmtaTxu9F1Iuuk-2+oekNe6tjoE9Oy1S8B30lz847OpxpMrt7WEjUHikMcLTGqwLZuZJm1rF9"
"HCxeBxMv1S3A51nSqbSNug1WEkVcBGIBM8ThW0ipnppVgzgmReNA5YE2EV114UhgIDMLl+dMVPGsOOJUg2dXwYoqRe5KpSnyh8tH1LvW7MtMAM3XJlTKrIvcnDL4NRiBeQ0eLXNMMBBdP8SATjMSpi"
"Hb9h2ICumcFcsZsOXlCiQLRQgxIGlo7hZdmrswA4MdYUDuij5W5j8oLkXS2tVJWr3AReNTZMLKi4AbAS5qUtJQL6N2ydJ8rHYP19PFinaOER3U7lzF0Xem8O3piv7k5JrcCDx64ISLKrd0ktopu+jT"
"w+NHCpWpRVSJ4kiVbwMhYhxKwaBpq3zs2To8ahFTObu5FcreQOWT4l47RzzgYoBF6NkdayAxNOg7Xd4QQXl68aQvJIAckjccgazIzB1LTWJoRW9H2q8Uvj4qoSwsUXMhk40J29BGhpNaT4VJH4dDx4"
"Bizq1wtI-VqobaIoPY9uIAAYU+yd4Wg7c8QPwqE+bl3qBs4Q1Q7LiLBwjr27GkxgtmQhCmB2lXC5u5Hs040mtVIyYuE6ccVmUYpdMSraRFaa0dL-lx-lCEdBzrmhh7tqZB0TDKs9mooIFyzj0+Ef-r"
"8VNrfiQx2FPiwOXsYJFhAOjHcmBrLRy3rW6oAGNXUCBpiSMennwRha0gcTItsG3MlI2pydDFFShFYLu4tqcjJQM6Uv7cIECTxQURTM4mqUFir+dq7iKGYWYHsn9faw1DLiuYbBAT4ljR4QhE+SQRa+"
"WCKQ6l8d37aygSFxFaFg5wqHgasIVOrJaoj3KuUIpW+N+dHw59SUvRLsl27YkLim8fDBiRwMdK5aVqkUVQgZ2BYktGOOZQOHRA5Byeh0s+dewKM8OjY5PKVaykpw5EnSPp5+mqK64X+nlYIaMjRvB+"
"Hn+rSComSAwb-kTVtTuWafPbyh-WknJ92GFxKcgTicKPBTRX-Bh3tCuMMfFxefQqHKC4xO1WJTo+NBDDQl0EmVIiVavihWDt3skBRFoQnWz7FJCXQsOaTYeK5FEyaw9y7kzywNGRowQFvF10logwMV"
"dx56rr3fGMgxNdA08mHCO3jMHMyEkRNYuVAdmRHGBHHOLdYzwqOTLoSZhwSiloogJRK2O7+bJzR-YtbczEwnZq9+WplMWGejTLEOV0x6JuEEqU--Dz7IWim88DCOooDIG0+fGl2MyvDHIOlpWuqu0b"
"mTOo1Ehp7RiZhrCOqfiQAVsnp0cra4+7OFyrazCZPqYSgTM49eUlFf63EL1KhJz9bBEydZma6Kmi+Zt5cCmqadasOsnI45gJ8wsKdnKHRp2qExzPH5N9Ex6tdAncaKeGDEi8Lq693jjE0oiEcuvsoN"
"s8Lj2BH3KKshrG7jQSumpK9y6GRkpByJQHBlOAjiiQ0MxJodOJbK5WjQ0moORLxLzrIrDFgjYgxK0YfK0G5HCUWKihLuSSDjofN9-AnUefZkg9Wu9iIUCihnGvWrc03gweoeYM7YE4Qs3axwMhzGLM"
"HjKDFP43Ol6WxiH7dwSpVZTLa0uXjRydUcx89Hh6aSCyfw8+GAXy8vg9-KoRsCNmGwq13LbQG1aWLe5gL+1pArlcbRGGRYlhuRQMkCUdXqRYbQ4kXAwqjdiwsVduTQgqNK7QiaORwDxNCUJk4g9Cqc"
"GHlIphp2oSxXuy2SmkUUQi82+Ypj2FJztHCsqBkskcSps6Cci2ucDENo9QxqE0s3RSLFEDOZ209shuO9yVghECOPdGzi+jgk69FhJkGYhMeFyboavJzAU4tXpCVBGwsb+1XhUtXB5lDO1XnaZyDZAJ"
"leEg10qtY6J6DY2EEo-ix7NZ+OyGdu1VYEAhW+Dx-O0ccIPAwMjIp7qtqV+dFwKKYU104LyGGzEH+LVnSTAnj5m59KvjhLdINCX9ykvDiWBn180z-Wxy0ORRORSjESyTezEtDJoOzKid1F7Mxi5uWU"
"ypSG27hAcckTuKCyJGAp+N8qkkcKXQSNzSqagkyuUAyTdvaokwkCjV7g6CFnHzdHY+HPiWTK3WtaR-IZhi-wxAkcqWrCPOkeeRCT8y4wbolEmVnzKteUh3AZaPl83CMky4wIw48RdtadolCk4ZxkFx"
"0XVLI1rq-n4suDx7u5Q0tZ4mGaH0k718eFw7x3g6HDTufj8UkQI1TX6hQyxZug--NoGB1To21UVp09KveRsCTqq09lseaiRzhFOOUsRgKoB68OaJJKIPRtatRELzDQiLob0dQR0nI24eEi-2P6qJg3"
"YoMwKEyo3lQTqUsseWZnIiahQsKshgBNpYL3S4eqM4+eQDTMQF2L9zA5U9qoHezbM8ilszBCKM3gyCyIhHSKH5UHPl4QI4enajyME4OiydmRlqoMvfBP6QUruWzmPym6DTxW3Au6RuJuw1efYpkcyt"
"EkDetYEpG-hq+QokmFT6Ng-WIKxvCZl6FBcwri+h-QkRobAsY4xOy3blkSFwlrVpUegCqyNQPGhIpEK1qVo3CGgOvD4YOEjFaHFkr4mLe-+BIgFbszFRKBBkzTUi8MyS0TiJKoDebJolmGHwMOryJR"
"i7EThEhK4s5RYKZj79C0s-3frC7WlBhGTJqFcU6ZlFVmLVHEZMOSGLxMYYO9MSVUVkRqCcy8mjIOkU0Ohn4GTDJpPgaeXlxMFkccFbn51gmhlAKuD71EtX0g9bbhcbr5quDo1a0nFSx8lOJp6AncfP"
"Na2g0ziYNVYKPmFriJK1qmFQB6VbJsQHNyDN7hWilsSCRZ3IpF5kDiCM1L48isClVuX4cTNiHZ0MYj4DwLSAW81Wq1IiKOGCiO6Tpii4FJcmlWimdY+6J0Dg4l-J9VO1dqh74a2HJN2umLrZI66cSJ"
"WzRtDibFH-pmzJS3LKz8XzQaFN2wWTw-VS8BCvq8cXlU--7Pbj2+WjZrn2Q3vJrIamx6qmabC1Kp+vPrQgp1bRkTm1CUZAMUDWD-LzV-P1Q1vP9Hg1YR1bV6AM+JjypGQ0mXD90wk-aPZ08KDv6Uwl"
"nT6s3kWN1jeaazdvZleDpjfSMOk+GRl3l2tnCpOswoMUUEqD-HFMh209p2Rd67-dYbIu8CDC3eqxCzhsP4v-903Wfx46KeXif4utIPu4fqq3SCCR3+swglkNj8G6wsqWWbUJ-8AoJXEDH6E2WFuwBN"
"KDfnx8NnRzivDnAsE9KNQeMlKCD9iN6ogSfl2MjSq1K8E6S36PWkLCBk3tmXnl-6sC7d3YNCXBkw6PiUhBsyoyOBEi2zcrFtV0gJQMHsEWGmxrF4aDCmD21iyUXTi0CfHy8iyaJAMsbhQqmAaQyAID"
"H4sqjCxANW1RAoWmaDzMnYpZyGknNk5GBKtGww8i02TIgLozlqCLoIH2TEelQDSwWvAm9SHaqAJYsfJD603dzKEWtmFsJQy6t4HOu+d-9udEBzom9DrQPbvGoBEpZvhRcGINpawUpTQDMMrpVRjEbH"
"rxLDTXjdfF9NwiyyzxQQL94mB0yOV9OYiDnGYVV3rZl6z-y3XBin5t-q-DpjRmaSp3T+6VyouTm0cLzIf-8c7NokrweeSEY-+Kgfwlvp02dak5zyXQII8ErpctWYAy7BHGWOwofZzTpssRqbX4O-gL"
"UrlIfBVozIGo2YtC9esyduYZpYc4DSIiyXJbOhenTXEjH9XBiafNifUwg15YPZtmRqsLHLAwMhpK-il-g9Yi2NlEThCOm3nqUSF7ztDbptRu7Hy-4v-9tNQv6NvVhadr+21HVtQfHVovF57UXYzpIv"
"AZSq2Vx24-wvk3NY0Stfl+a0qXj3VV6OXLT1O3lHdE2aNtX9C7L0NbG2f+nPEcSz7OH93x5l2y3I0TdH9WF0qWTg05-CR--psaNtU3PpgEjaX4MIWMx7o11uDX7aOZj2mAHPwOGoyHEhRcgsSxOt9f"
"-JQ3-HClQ5-Dbzq0GPYZnxcmdCwshIhvDvLuVK90Uae1nTjjcXDq5mFLU5QxOF5M0Kzo3PvOKG6qGrSGIr5Xuny6jKg-HWq-h1H1YlkAAQjrm8WRprO7krWr8sOU5Zo9P--+vjwy+zVRRw6H+jgXxq"
"RfZrutiAYzfeIBB8KljzT17fVG+V+WDciKcaDl-Jw3bbCcuxNl02d7rhyXyY8BojQlo-E6ELm-919srM+Pm7-N-nvyi18IRnu-ZC8Be3Rvk7xf-9MFmbUGVPgBC6n4eBO8qEhy0ocJXvowRcCjTaY5"
"J0cSKvT8okq9jI+37YOjdNobeby5+RQhcXCQ2z8+kX1JgQc-wUqqFqrzzUcjSzqHm4dPN2YHEso9CUP7nBbu48o38CIbNza3h8zkaUHieGfH4D8ATjjy-VYIFtJZxAN7w3eao+sviB4WaCxgVn9n8n"
"--hzxg-btpBbuF-v+RAKCs-b005A3pjTd4DFhdJSnpmLZ8mx4nqg8CwxhRcv05cfPxF78qvg0U+BzSa3Ho20sLD52gf+xzszR-7dVNBzDs2+P1eIxLJmXyN-x0O4NdwebRkT--6+Hj30MWKFEUwsb8"
"3OiRGLeCRXaY7cHfRwOk6RudfnBIMH6Osa-Mc2eX6L3F6ZsC73eWLsXsTHvA3ZuroTGFgoNH+3a6amFNg6Nw5HEem3curX2uph0Z0YfG6dMLXNofkKNoeOtxfUMoR5Hz4LKUMEPix5PqznSpBCC4S3"
"dX+i1hwz+YVzJ8U6wLRy-wf--brwwu-hnF6+5-u6T6NRf16se2cyXj-Ymqk61rGwVXnkOOxL89XGK8zqDxoByVAuFJLgXlF4zd4PDjKNahLoY0UaTnhWi0b9LLPB2SQ4kQICg-QvYg8mmEEqEZspdV"
"q1tK8nyajZTSYb4S7+F+t2qISXC8LscCh2QeBpBOaq9H0MktzRA7oV5W-UdeZOclGxaPJiLikpkjvQGx3MyLgBO+z+RyrqscgEHE395PCIyuMsEMNIOeiqIE0VDJWyX4LWvM6BjwlSTc6jhksYQihi"
"YuvgLq0gr4LIEjNWxKcZS8USh6QuHfttd0RLfyDFedGEymi7Ys3gfysM0ojoGPT2NVGFxDoDubMbPK3KBjOco27o3QTsGmkNVd-0skpyYZnBo5V-p6yiTOfLOBqcjqcZolKTxieQURA89FrFCXXpsN"
"VTY2qZEVSlcNQ8vi0Wspp4P7TNKnu0dTxzVKeDucDeFCBZfSy3xGp+IoYJaIPEA9pR4xhMAiUwobatwcSl+W0Aam2JSuRqOmoWi+r8sT7HlVpgsWD63HAVdcUHlNSgeDVI-nE-BH6DsAFxXBMSp9+Q"
"MItQOuZFPsDZ55vCqIUkQaOQzIZL41Ek8Fp56amalWyus8nN2hzGoBMkYrSG1GWkyxpFHT6QP75NxKCER9Zzi0KdRYkPOVAerPU3SVJFkbGuO4rIi45CdBxDE41324pTnPXXEMKNpZiTlIKvB6BXGh"
"IAVaMWa2hQdUPH32uwWtwKBgXE8vQ1iA4jViVeC-d5niEsEpyaj2ezF5SsqHQIGP-EVRYg1nPHEA+AI36zNkKD3TTRMWw0qxRpIk-hkkdcAe4fPO3P58v2Wlnc6uEZnPp9Kz0PEMC4qhP0ajdAkOSa"
"IlDDkiAZAo3uvV8+YqqtzK+sflPssEtMhDNZX6YASsRRrQ3ImGQOBzTxSUPg3f4NRXYYxV8xLe8EKK6dFiVWJcoS2KZYvj8zmN27uaOjHFIiMG8pP5OFumqqH0nA2x0gteJrck77YuVtXZBa7lQ3Ll"
"bpMsYktcDApnfa9d8BjQj3cgt7zi79kQ04aoNfS+PxChTErnSFfVKr8HsDbU81iM0aMAQOLnrDqLlkk6OWCq7DQpaGHwzI16J0OWvxqQ9x39+eSKBz5oXA-vLthZkYwkie5jwViJJo5peqp19hppQk"
"WLvJG4TdP6uuAorhTMVj+Nn3Ku62bic2Uq3bB1Sw3iF005bMy5ksUGQjX6jiG3kx1kTwnhrsT3B1m21Gw+wAcTAVa9y+xqCLA8BCAucH3q+FHC7Q+YnQasPCUmAyQarRMyg+IQUXgxuaUt9b1eCq1R"
"qRsx2wfF8aGzGBH3EqPG33Ja1cYBKi2JJ85IRMrlbMEwuOfJ+wma5ObJNj8ZpLFU4Rwh6ZhxTtR0cb8oNzYBCQCmWpSbZMsohI3Cu2qvBEkGDgEbt5k5HI7EeIHVlpPQSRWj+OrFChzhgz1m4L4+ym"
"FEGXBznak1RWSLcbaBU-WTqsv3MYa+KnjobACNUyzv4ChuXhdhg9E00wXUF8R0XhqkktHjixxIZcenAOBcRBHIMqAK4uOXjAaNGkkyAWjB8Bw+n6pAZ5gYCyyqYcwi7b30dl+GltaR3ISlUds03BZk"
"OjhKBKqpVcVeMxcsGm5bSMzM576PNo1VU6FwA0IQoIKCsPMB5y2lelUkTMrJDRZIlOOxSYLgRa6IlQ+N4lHj1SBNgEY-DZXfNBg0IdRwAP6GiS9-fhuw0Xx2ng71pciNAAJzlAweMVhvr7Qv1RUP6I"
"8REEID+vlVUQ5vSFrTWgusuem23CbcKY+CZCaUYcESRwT0RjSbNGpbnprYItOqxJjCSvoWuYIrErn4iTjq6GtKPCsFwNuT4q37Hc1R8O1s+RnYT7WsCGQUEldaab6mNA9cY4+V66st0LWpQIvaJcmQ"
"L4+hJhBEiQKf8fCIFrJnIJsWu7kWkU8bImErWUj7FVHyWSnEVHt5cN1YVWFa5nFKGX6JC10FgUUkXuuJiYxLsCx2c0pyITP2G3ZIOlVrwwnBmD3fQCl4Th0LhiViDERALTQ5Prre-q0IL14y7WsDDJ"
"VBUCkkE0aR1+eveLZqgOCmuvaZh64JKqsAW0P+35vEpta6tGCwZ9Pr2wpAuzWc1GdiEw5GqCsRmaxCxXKBut0yGWlaEa+RzLLCBczIJNaHVL0kKTtYU5+N5lFkrJbyiTg4JkaiOOXwWOp1kIx6gyUv"
"Q4CkazMaRCU3r904-J9TmYsQOaeTn83PvHVMYvSEaiKkzEJa0tiWx3UwCkY9BIksOPY4bO3F3RoZqoXBY3ms3kI0cnVwUoi7YC1mQayVDxF1OjqNbgPFPhYtlNnuqqmOBVLarcsPTIFYtAjkMDZQe2"
"NqJJdKIKg1rnY5MfTd6kznLGnQC0hNG2yYrOg0jP1zU3wbYn0SELvI0amxKlHwMYZSrgypkloQ3peyxpoKu84ptpDDLOSD45ADo1qsKE8hLvA-T4fRE0mNB9NhqURtl8CGMAHubDkvB79RAGUtWIxm"
"cDGH14KO4IQx-dYVlRO505DRupz7GIsCTvBnlLqqbYizfd1m00fotFNKngPazYrlifjyHwlEi4oIE0HnnGyGQkNjcuOuo6YWkvU0i2GPy9Ajc+CzeFMSsTqKiQ7LP19C1C2Qk+lAO7RRBmhaadozQ8"
"BAWJYqlRCOjYE6LgIbAx0EuxQ1mQgkHkcgiQ06aQ+A7XhdNiRccpTBLpT1nQEwkgxGzIzpb9Qa5hLNbrdsUywf9HtE4d6AG3zK0izTmJUMNdkTcxoPOqVggqqF+Z2mWloFCgM7qXgOPLalVJ0f-YhT"
"NmmRhjXn1roOxL4yKkAM4BtrdhqvjX6fxUrhFJcUIHaV12UCJ9DfIxgG0oOKUCAFY-fRp75HRNEgdK420sASLE8qvA6FViclWXsVcraE1M5AjOQcU27f4viFoRrc9x4U67JSI8vRsDB-SazO+dxgOA"
"6VPnG8IMHN7O8pzhMYbk0kYETo9Cp1Ok0-88Ew1zVDoOpBk62RZlVEdJsavYIoX0L4-HiKE2jIfvZhj4D4h+NsVn45TMBLCFSdCRGb0sVOiydJWWy32Nf63TkPDDeYsh1AwzV0TEok+AiSBt3CszEd"
"nj25cZp9T+unHnvz-dHV5BM50mEGzMW3OGGLX4nhO5zRAiduU3aLcbJ2jX4BuC5cAPWoZKkOTRiPC9F4AYjKYVKVlqQeFr+UqMrSD-eace8XIsN23CkaU72AUA4KLNzedYY6YPb0MDBdI3oxhgwWQq"
"W0p6hZ2dMk9vYLY5iLVgVwaKF01gbBAUyFzjbAuwDyaCK6+F17RMAn3HpAAUvcdS2IsFlA3ZHqLlLYt6CnGJIV1Q553qtZugwnoupIaUW8lZKVXWoFpI-m7URUS2QcfpFSJNPXwezUtyKhIZJbY8jd"
"1gApIG-Z0ODZyRczS0pZ4NckMoYHk7MmJwpxp4jGm3w+3bTGgjHA4sFrMuqM7h0wiOUAr+XVymbG5MaIpRETP4URdf+wxTAqvDZqM8ZElnw06iCmLeQ49M8AGJedAeZslVhGF7XYMEW6stq0AaijeO"
"yW-V0nlyFOdJfVi11RyIzEHfndyJW+iRDfQi-vR26YPZLE3Mih09qdM6hKSmhG8T6blIi7m0oslpvl6rlRUJQp1sAfcxg1EDsQEN5a+UzxwhDbHMYEFeTRBblDjNcLygvv+DTunTXQ1GaYJDMEhvQ5"
"cllKpMOtGC6Et5pnoRpN9h6cvDcEi29Dvj+e4jpFABoOMFVQRlrNg5PXbFJJkL0QxQnrUQaSP5OpWiAMzmKB+mv-AttNmFwuIeIrAnkIpOz55FAUelFcjj-7-w3BXsLzyuxYS2qBSBvZubL0uKA0QB"
"su2u8V21byf2OZQmxAXpde3JH89wHMwZj4a+DlAkzDFImpjKczuC9XQmsrptE6ddEGMLBB3h+OqRBjAqJ9s6O562FrXOYfFHnk0LTnGGjNRXAaL-J7bM2lO3FRLBeC1BJ5StcQEQOJpOSRAPk06BmL"
"lcYCM-lwSTxYbf15WKOLrXEDKoKSGvcDKRw1FkWYVJDdC54SoTTzC7OiuiaXeE3seDXCtI-DwfNzDFRFwhWMtMjSl2vUtL1eY0aHQy0keypiD1N8iCEKaLc12rxhPoGDBMX7jgyfzYuK5Rs7w6uE8B"
"-sssnApaIxDyHAc-xZnfptDnAZfHURVB4BzTUgVEg04iD5F+lwztPJU3HE3XganVaQPsOw7Fx8MCWJ2WsrRILVk+yweDaHGgH5mtZlgum8ZaAd3OyksS0whbnYFHUiHnZSfv0pMEXE5ZDiZuoACpBJ"
"5xacCEiNdwFkesx9s1FcHldaKpggSsmq5ACS2ZfGTOBRJhlguxB8RIMtyLIhfiM2t2WHxsRFUffiEGn9ylDA4yCnNq4nE-lM5yALC9PjNn5uWhD0zj9McCd5iBsELMJRrYxPSqo1HQ9jTIJejAP0fw"
"Egh-I3Tms9gAomDhvEYZtdPXkwwASslg0z6uLH0eNT8BSphHV9mmTff8hwCvL0SGToHckHgYG+cuxXSqUduTjkJiBe81FeVlObnCkFiTfwlSry+7SaVJj5A9BYOblJzXm4UWI8LR6e2IyiB2YNbVq2"
"i6POUI4151pt2Eq4leq0iKJJls65iqKHDkMTYSGtT-PUKyTaRhqTKoOZt6vEmDWWYxi70jJFMpQLILJrCHD6Or0qHiDBBwQ2hz6LjLOFETTGPobKgXS3nK0NHRxdLqxGESkBKB3YCabU5RpBMKVU75"
"QBSduiYanT4K7OqaITH0THRvcVejNxfIL1Az4-y3FF7WfFotMoBfySXautssUaKkJMBRyMbecRWHwhiAhOkGDXOI4HPwguFAKUgIUnc5LIhNigRZ5MDAR8acQAK-3m1E9YRIoYz1mdRTYT-97cO02e"
"EOUHhZv9mxZHshYsC6eixBowM1Q4nsug8llrf-N5wpC4-eYeikkdjeNuo0nD+HAXbDZeT8f3ljovKStX4QN1Ud-zfqua9fmsjAWUPwhXEbPNHqolKd6Dw4-Y5UR8P+vIHpiA5RNFXl9sBHTbRB+TyX"
"mluD4nF4j1dtgKOaYLJMausaQDfgv+bjLLlvFzd9CGV3Jfr9MqKGgvAfaXAmhkg1Mrps2k0UNR1XDTJoelmYT7bSwihWT-BzftNcXlICw4IGMuuE38ugzllVGck0x-yt9gOUGpIvy4GH-sdp05qYGV"
"lQx9uk+148E40bHs5+oA-mz4-dCpnladdhSx37o3EzSSKrCEcZOP9AjSIpKKFDBKHEwgq6jYIezn49ihNT1wWJkd0nNZpiA3IkuwCWGpqL0aasca3MJQlhAQjWnF+2yx4AoCdUbBYk7SrkEny+0G0Q"
"O-WbdQEmOQWsGkBGRFmbQn8FwZOaMvekswAUMVTWNSMgF8xI-dDq5BEEhSUEdabMWFRvI32RYGoZIRPpVNg4JD+GtBXDwj8JFjBImpafRRJLqhUJk0WhTXalsitOxqfHDrJ4tXxKPTAymD9c0QcDfq"
"pxvQeGMTn0PiK5klTK4Ifh6egBDtEOAhU2gB4AzCOCTo-xCLUhZOjLd1B78ZhBQRQgncA5ikcAzuYjyE7nsNAj5m5e7GMgZpelhIWtFBfrDLBsPeGjHFY8twQ47TlShfA6ExQ6CEwoW4SBaGJsidEG"
"Q3DypYNmRKN3ZqQDLHqI1SWY8xE87oPJ60yEnkuHj1VmjMKLEGSTBmKbTEEJYeJrM6NdWwW+HyzQKW5UmGJ4ZYjxswOECEmWHDf3JfchsEKMntIbXR8xxYJPoVflYPiyITSm-ZYdMNjgs6k9XmAmmg"
"9KIQgip7UKirv+Y8lPYwTqjFWI7HSZegjQcWc9WuFOKKGSIxVgt8zdwdKUKkmEV1gTzkVVt4DVtUV63yc6riCIT57bD4WOHCYZCXpSs6Ck5qxEpleFFckI8TkGGjTD4qrKyi0NxDAjiDg3BYuaJzKi"
"jqwyDPZxqEI0OgayegLSNM2oTg1KSRUxQCgT+QPfosYMeMn43aSnqJMo52WZ9QQdXioBcBhPBpljAfEhsKVpg8FwCm+v4Ho7MHZcaBatNp7szixx4JHCbVQ54g1htR++ZxGXFh+ijkb9PKCScnVTDz"
"o7GDwiFSQB1XoGm0Bya6Ki3Ajw0eNsUpWAS-hzlpGFxpM1yEgQGL78Rz83G2Tv+LOBkhgw2cnBvM6cS1mrVF4XHzx2TDKEZDa5nMM6sEkcIGBKWVp2s64+iE8osoagttq1+J8WOLa703TE61YLB5Xl"
"6IgBojSMOWD5kGJ3wFfXZlUH6hZwBBL+4YM51YBz0dLnJ1GBxG1FSakYVZojL8Bg8LhSCEF8NQiXf6QfRkUR4hGAYPLCq6C45PKbSjo6D44LPkiYCqn6KGq4SaeZiQXt41rUFf-ls-LhbUE1MXRYkU"
"RcYQgCLYIXOOews9ZWzMAAjArlaS5jxF4syYIRNNQkjBxZKMiDDaST4aiKPwVuIQcH1M7AQfvpLMJoJnrLPJPMsEyUGl7YaJOIiIRclis6MIZYnPQXEBVITJRw5KbzmxrmispotyMwfmWjmlJZk8Zj"
"FpUahctHE7RWASnZVpLhuT8E5vND+gSigVtADxXNlOPIhCvxxigrALKsnsuiRGlPoiGcnVHJZAkzQmKUroGYC3EYNUNgXI5lwqdpOnowJBgh3N4JJFUsjhxzES5q7TCbNKh0uRxA0FA1aQw0766rAZ"
"gJWOWwgrOTdSzIrh7NKVTOBE0uCI8SPjQU9xDWgRJC0wM9Hbs0lMFDqAwSJwWxtMXqbGo4eUFMqEmlzXn6h1-q5JgXmLYF0qNyyIg2mAcTWFM-QR7cbdlZNjFbIx0ugD-53EsQpsXt99fiWdCM+jEM"
"de2z6DzKGFoDsISnwtmCkeBWSBaUdSBFfGj4VBobHkvaKVD2vGYdOckhXUVwPODd7VX9WUbj1jNz1DdpPIgGFBTo3dJnmmF6BBBguRokPBRWSCDwgRKSNoLXJc2kR49+VpGnWmgBvCcB1sykAEDge5"
"CJaPvzMyNsllEiRlVW73d6CCRyD4oDpS3SK1CEGGR+VgwKftEuttSw17vZEZmK4XSJH5O7Piw+o5TTiRlDEwsBsVO7tABSGhNYMHXG0sSvMytSILNOQY-1Ervn09JaVQTk+mB7igMiE9NxEvj9cbl4"
"1V54ODjDgCY1kcMKhYCnAS8SlgRTlCDqyiQOPH7nkMqKaIq+Y4wiKZ9WWtfWWxbSlSFBaWmMNAxIfMTwqLpPtaqUQqlAkMTcTOn5WhWHECMSaghuOfgsclLcEPdiVCRhJCx5tBUQoX6eEGUezM0ZmA"
"bm6VzeTVh+Va5TcCUBNNcUAzoNinfSX5YUWpyR1Y4adB4HqzoXCAga6mPXxULKdshpirTBlKgXkTyqkG2E6Im2bH1cmPJghneGiTkt9NeJxP2hDfSyXdBccHcyJghcfHWunN-FaMoJwY2iM7fCcYjl"
"KQ+F5eezLPu6nAYbMStATj-5PYGhGmg9xkfZ02WgNfqOWtnEAjfNsMfqAgl8e81YQCntVkQPv+Wx1Eo6y5slpKa4AEAlRWKleTxFDlNRjSfLZnUJv-F5rCbOG6WrrH80z2E-kBwU1m5eB0AXFJ5he3"
"JaUxVDqrzJu2UNu6gAtsP94dwtDZ6St3kNL3yyiWH2M7TMlYv-m6jjrDDxFFASovjOf3GQHOsYP+KTHa4p0k+0Wcfccw+6fNVUqBmZXmYz8gaWX-avvk--E7rFBKDkBEg142m4qb73oOIQckChOVmZ"
"pJmOiZk1uTmt3+lujpuUyig8s7uc+T5mwCTYkO-tjf8O8GyRUJU5gBPkcNgKu4S-gcNwz64hMq232AjXdTsoCWrjsKk9LVfWlP1eexCyxNQhU9HSETnAt10HWVFM9ystSROr3AqyD2Ue4wef6KLmic"
"GEAaXjbwhbfstf8L2G1EPf+R7y0OisLwX5PkQOCuKeMjuQkudVNHg2xr0WPQhM1EOVMpdTekbSXOb5r6SY8JkbX4eDyGbeeiZuo6QnokmNvm2Jaf4cpVbTzcXLVAZR8QqjBmioCYf8VYAfjcFEVsHd"
"cTCaYB42Qw3JvAJMOL-BZKp0jOv-Pp+435PeSHHtjVlCeOwtttNZLRONrMQKD3mC4AxFA-hYaP-4X5aRKTFljo1pwMF-j9jVLlBOONJFn8bK31laL+NyFGbMh5qtLUVQL0mzvL5k1NASGe9LmEb7HC"
"xMX8bstGEc2HFCYKSKYgLhg35HBRVg0470U0O-6+e3X09zHJGCLGertHvCc0-5xZnykpxeV7oBguom8Lxz-ZA-9n5rdcbkL-CYiHgF1Z4s9SYwBPcCknUFKxSBwpNElrvPA672uKdJvFZQ-ksd5yD2"
"O5ASW9to4IXXTVQ-ia2QRpzH-xp-Bbr5t7EbIOB2VZKSwjABUP3UNQ6VY-hZfpi0lZXmfouC5ukhQWpxv4x0ClGwz9yl-4zwrO4EpEw9VLaqdPLMxGREXyksMdxGe0S2rmZAUt-Y10C7pmTbnD13Sf"
"6HciHGJe+XdUA-+NYXmMdz9eupI8Dkd07htLDVXPSmEJFmgndUgwthHKMcZJ2vk1+NTGCPVNTMcyhoKnnG09khkx20RwlCczG6j8rSFqCAi-h5GP3yEVrgrc3eUnN8Alz34TP+bzmHmjH-K6DF0O6J"
"yR+zZa7FeLpDvKH+b+dzlERJw7jJyYbEB4jaDnnGzCe4vMBAYbFeWobGD0m+52eqKBbKQ0MeOP4xvh+A--kbCi4ziRUzfcfEddBXwXVWK3K+8dHZ6UBIz2y2qXCdwiG810Jcy7XpPvkmPiAjj+niOQ"
"u3xno2w4Jho64n4s-mn1AJ2zv9q1wER1A9+EkaOP-4vDa-G2kFDbaI0Mjs+Z+peUMT2TJRNfnbzjsxdWaVVG34JwFz1YoI7775paY6ubGZyIdf9KAki2i0IRL8uq8tAf-0MDzHG8nsBS50VNzHRvaZ"
"H2Uww+ft4LSka-2mGPxnSJRUzIdYs3BsuyyTTrT4rDdVX4UR7PCEv+1pJ+Vrfzpu2Ehefw1Yis-d8x9bYbDwI0FWTEGKS5DWcNS8Ae6oi8OcM8iCY784K8WLY9J8DVSkzkyOdHEAfu+aQ3oHzaTUcV"
"-K+Zwx5Vjue-2eK8VyFyhLmYTYS3zoNKB67HvqbS9v2h8PJEv4P4NR84S99T3I71ZkVH4mg85NUEgAOtk9D1DCabUn5HFaNLmFe8G8-Olpy1dZYx8GyinhLNbch2sj5S+DIx6OMB-y8RGUquhgWzkK"
"UmIKFTEqi0tqKH3whrK+Weh-4fETgwP5MDX+35r0AOIfrbTNYQRIVegGyDg+bJ9xuLaLv8q1ph3oL05EaYNyxgZyFTuisVFyE1ytQBqtxTx5YzCTv-U4BJo6HJ01PT3DTfUzBjp-iNLpBk8pN1iX96"
"6Amcd1HQ8Yq8cysBXntxaRnI-cPaOj9DiP8P1jaz0b8TYhQ+13QGh4Lz+6fRnT32Sio3UFfo85+AlYzLNRdhzBEGgpIa44fjtMon+gbQ4ZlwvzL34KW3nnZlx9zGZieNDfBQkjXAXhjd6tPQTS7hOR"
"fbOF7Sa2w9CIKWCm62QPFsLkFXdxxOa+Zz95RHGe+ZTT-8-dEi1UKfEBvzsxaLgkQbl91IjbnimDd04TNv-I4jVBK4DWn-ex3lsqw0nOF8JmkjieTv11AUiPx-lOInKuc3sGEX+IQDLjOLmELxm60-"
"GArFfWYD0aDH3HAXPemklcm-4es0DuA9a3fHBL24vh5OHxFjOVj4+JbCk8ctpdVnB-VTXoJV06zWoRYbmvsjHPnuDvvG1dJCnmBrgzQ38PkDKHRfk6phivZjGEdEIvCfU56yfcCU2b6+SYo82GJclI"
"gtA4V9s01Kims--Fpvph2ywGVK+dgpjWJem+qaIniSbzWjudZfBIOZ6UxbyFkb4QoEZkbzEmcZV9iSoasd-6DQseLr9tjkDSsP2z78nNbiG0anK0CCZQ4CSO4qtvD3HADNEpYTfHy3-7PKXFEEhyNj"
"5OB2UErddUYuqx9JGnUmLon1ca2hGnqyO6pp2J7jIVGIML64kh4ab2qCjNTwfzOuK5jymLqcQS0HN-9f5rpv8az7EjQYXXQ1UongBXZELvkK+YFJTFrTJ0KTfWoYNsjbgPy3TRmcrvniOTF17zsdg6"
"xcxIJABizgeELxfVfx+WYZ70eupMEkgbj8-oO4tJpZ7bgnkJxYcZbQGkaPNw8zNxeUKdAWvbL8JsM9X5tr87PbbQFN50iyBzKt5nqu50GephyT2L6DRhK7rBcf-5UjZKa9G7y7g1djNFjW373JwENU"
"BkxD-mP7D-b1WWXWbuIxm01MnGcJOgDklrkP70smLNHa5FddzojmYxD8UP8DfUQfA4zSSuJpPgxEGkk4+GdMJLvOIwiOhaJu3w-PUT4cDHQEDZFIDdLqMoSEcfIEbr3Xmfh9Fcccj-7XloMOdyaSIZ"
"1hfJKqc-HNimk07BOuFml5b--nIB40h5xoNCVui5QiArpT3wu3S7Wcp1Xnt7BbZwQWBtXhrlKp-u2CLQdvVQ2EIrfIfrc9dYLgbrb8xkK67ndIGk8hp83tEvyZ4E1CxwKXkvoizqaLjPRjshCRem8I"
"kVvKZ5zHgbfoL6IyaxVKdatPm+SHYwLxeUhf4M61YBIiIRgLMB83d1Bbl4LKBdcM-iY+YiKyf1PCPhUpbXkHROYes8cqwXOWLAt0Pw3I--EHp7iLYbkPD2jEoZ1WMhcewPIJRwjBlUCwR2Gctm+ZxW"
"YqfL5qQsnXObeka119Cl6diaQD97zlvdZSjwOsXWzT-l95ddKb5EXgZXEZziJlMeaXPC54AiHJkMhn9cE694GABxq2qD1nNdKntOk8FQ4+r9fUS+uaVOKsnyZE7hZQvn7L-zOWC8N7VQO1EGD4Ke0E"
"hAhKZB5yab0qZ0dXabjb66GR5y6uVt60ufF-qJ6URdLTfkSnggw+cxzBWCiDWoTP8NeEEc68Wi1URBeOCkL9GmhfodYGFoNBGQEtiwf4vX4pUjO2ZCOefqR8sqYI9ODGbtRiePa5Soi5DWVQWrOtvY"
"hlMeVzjSs0CcM79bBWxYC6kldjYLIIC2juVhL1FEajOWBuFA6JLic1xqBdDDmT+ihwNc4XlNYt4-NcffckY8nuF8JW-9vvgCXFP56AIwHgNV8Kaicwsh85QJHagWT2sUAnqQV-tVkJn9wAxWaUFKjb"
"d5icS30tlz81PMSk4LlkZr0OwAwKj-zo39j5LrY6QrBEhyFhEK5yK1iP02ALfx7Wg7lvsMXxGADCnuayJYybapPyU5S650S-FymwRNyJQ0GRGW3OeDj8lLJsekxVp790EvMsfiiGdOGfsaibDjj0FX"
"pM3Mfj+XSMJ2BQGD0R+Z2lFXPROZMqBJZwtKw2eDRXMDFmfHtg066y+Hqj1NoM6wGePhNKKeDMlMv5gxHKdUt8SwPKrDurZsZl+AxFzczAYgunLvBUNdxh7FBD6rRCeD3UZpspLy+kM0y3-he03O7u"
"ot6Ng+69BGKZBukhjH5OACQku3DYsstT0D-OHG1p+TCQXdThTVaL4I5Vnux12nWWk3LvBlJHrdrjk9CI--s+0YcQFk8tXSarDbTQLIJb+TsPZUjmZjkKdnkqXAZLRc002V2axMzjzv4ykDoJ1b9i48"
"1cBKD86slWQ4vur-C72ioF0HtJTwOKuAN4niXXOysP52Qkk9VWLDg7SmPQ62fgMijiDMgr-wtBxk5hi+aCB5+KJJ6rx-6nWT32jJ5lTbZqwOJf9fRU0xHKks-+NwmIjxQ+PhK6Yo3ChBhoTJxFcM8V"
"NRGfkStfPQfqownIXyHvAWbgo2wr4o0irNaPX6K6wtjc--Tvr--m70HOkfF1Uc3CqQTWEssv6Z-hNESp3wOKNDgGz5jcW6ae9UqrJj6aClKyY-UEcCO+T23k-porFwZRezJn9zwxuvyH9rqKKKXSCi"
"qbwwL8vrvtMncksnG1lxyWveDgGcYAJbmyeUwVeCXV-NhvhobzX2Kav-Z0OTsnsNnIQ9ICw4CnWhpuO3F1-E11IUyGGrhn1aybkMjIJOc--Ww28WY6cteS0OpwlAolzJMiL-pyXFKRNmBBHONQDKsj"
"wlc9mBiYUwh2kni4t50hhoLSebXpfdmOi6UGK8P9WSVE2kRBQAr9PmJL5XeHLTNhjlhrDfcVri666Pm3OIyDOGh36I1OeVWXNhuOx68hO0GD-5ucx7WIwev0evhEN1dpAX8btqHSbQ9bnjTb0JMl5m"
"84x1ukV0ocQ3NcpDQnDfUTOzG4HhPSgob6GTIAP94jLYXkAG9VfC3U9vDOWzGMOlfFf93cVhanulUhrLjHdPLE0OuY7LFNvR5yCkXEJV7F39JJaBI3K8eCzDdqBw1s2HAtuWtbOYo1oHaene5nTYZb"
"dCsKnaYiRkuAzn-esoCGjtdhYL3+7gnQRHmHKhh-WrnB1k9d0gqvKvJ4uPkZ7NcFBGvIDGgoYYE-1c9ORVZapan1MQIpYQn5QnbSTVAFQBp5QgxyzvtBlbm5krysge6TNv-qrIXWA7CkjkAMmurJji"
"bq1wFtLx53Q2kz-wfeajiz+dXQljWMo6nkK2O5Itogpu-QKUO9LDoTGZgC0IbqIQUXhkkZETnzGh257u4rysFIZdKCU5EcP4vgBjXNfu6a4x2byUlaC1hr-qdJ212qUaaTuMQfBhrJfmL9BmopDrK7"
"Bohxfocl9lOUDGhR-Y10tGBbjoKSVgYAfdY-saJvJSAX97LKVu6SbxrQ0sXnI9MUf48FEXUxxGRSe54VReFktYrxxn-LsVxx2TDBTWdRTUA1tgxXMXmizLle09oh097cpkGGgSvZXx6bpnYlkaXvWi"
"YOYOnonKGppJx1xVQtPzmgXSfOWU442GeHx+SgoDRDHIrMPvCuE+A9Fpe9hCW+df9XgnVyGpx5wxJLMlDrV4+sBX3gA49QIZR+VV4ohgG+aBcVeJZDkJh1utV8F2tLjmNdw8T4DBqnwirKD7HKHcqt"
"-Q1j7WG4KwzTJbwHf4bcTmJAqsRjI6Uq1QohdB4jAVd-lMNPngdfh5T7DXUCBGr+DN0jZvVXVIbXjWGWxrPMFlMrLeL3vgSssX3z8Tz5aimQTwt05aigKS4tyHr9+CaGyKUBgn-+NWGkEcrSWXSUYe"
"DGqeGRAM90hYZIG2usofqu1xh5ZYL2dP7mTXEjbbFPQIiKdEDwBwaNZqg3GU42PP5asp5niKY0s6zI5wxd3guWnJEppIbM2hvEbTN0c86wWT-2+6xHl4rEkp6WmKwwJwS+YlqzHLA5sdEhKcY7kw0R"
"F0Oi4imUW3cYNBYTHotDpxvJz1HkLDBjZw2XlrmFhiwnCf5-TSm6sctcf-uAJdU91E83HAE1FTBFUX0FkbmPgcHUJuxE0mtCkwNmb-PZyMwZ9586e3EQVoNQyYuZoB10uzMBJybvwJkfQSjHogh1Xi"
"1kC+OG2A44diC1jBfu8WfTVrk6IzQ--vXCYZCkoVOZTgXk9T5iAjpLCZiUQ17RmgIQnV7AFQYAqtvPAwSwdAqsZP5WAgliNEGa3BuUNcVWSkWHxlom1+inCihYMBZWUrBtUXQpSJHe2AeI3Dfv463w"
"zH-n+EiWZbszzkidsrg6ekIpLN3VlTBtm1KA4c7DIoJoQKUUVhP-x2KAGyll6Lg9iP0LDb01dWkuiGRpNzgRxOvYf8TfDOaLsnmiiZriMVWBagS0YZ6oJyM3DUzPvtfTZJDgy8ZyLaRC-qYH9NiImW"
"TlvkSWAzwo9rHYYyAEcsMzO8D1Thc4CcLR4RpwDH4F5WvIH-Y3gJiJSQHEgtfL-6vX3RbDgJcqJYfyNQhIV0GbaHT5amEs6pMcWdYuSFFzRtgf0nax0hObRmMk-Cq83iQ0hXNRK4iwV3AjickWzFRx"
"XCUhVf0XGe9j8B1ZeEl9GRvYi2D1xdvFS2QxvBBOG3VHE6r38BK--O8Es7NoUbQVHhOC5ZfKQ6oXNY20chRUK8R1RMVDKBCaIznBHaztlDRhSdMCrVFqsyMg+zJu0Tri3G7NsOWjP8fgCucooxhw2N"
"SZqSxAKpWClvvqKC71QXhYGoy+UmLJOOTbkh-liaHxf5S6mdGPwHzJTZPIuaE0OnjYxp0HBqVSbJH+FtMJwemwTTNFTJPIylTSUxqJYZTGbklZov63wt6mmYOZNBBv8WuvjnNneVfnpko2QzOeZLJ7"
"tI4VOrW4MMJuOnVDoquFhp-2Y4eEMi8JA0IYDCSBZZAgo2OouG0uGgq-pMcFiYoQaeFcDA0ZlxPd0PjwZHDeRBweW3lzzOSnJaj-6-fB6HAR80TOuv+u0XQojqKKKyFxABUj0Nv+-FFRiKpTiqCjpL"
"JYQNTXOeAyNzODtpQ01dIlbhGoXkT8ghu1n-0IIjznO0w++rXFZQWR2qRRCn8FVRIEmNyZfXbFleJa1Xw2tdQ6PMwXxklassi4+THAQT1mkWY4MwCaCtLAizoy7pBAFSqmsozJhKdw1A7Q8sRWkhCN"
"eNj-kbUyk6+RxoAaH-Ok9oMeKsCBG69Mxm1RjTQ2Y8ccEtgjDu2Nl-wOXvi9V-3JQR8jN+AQrz8-UtqpaeWQs8EKHkGZ9EWqsLM4A1yDXyRlQJ1l-NJcYWtOGOiwNdSb9jvtxQR-LkbnUKf+3716ZB"
"c-bbKDHcSGtQlK901-gMBg9nOE2mfUJiUxsuPoG11CJILz3onWr5747ocDKIcN-B6Jto-MldCxWFvudY1tWP8jN5TVTWqqF7-hfVf6+A80d70BM4DAU2QV2mA3eu8RkJ6F1vePMOGlNX4vIfhLPUQc"
"fO+5m1rxjiM9NC5YHG1FP8zd+XTA6R-ZMEnWQ2kIO0Cs1p5AZsvU0U1sqjMQMN9XZ8ochYGgbpkH+BEwTvDTrSklFRV5Bl4rIZ2SphLbgnDUkEWWeFCtoa2-sxo-07SsOppX-GtJIa9JhoZqyrDxJp"
"2Xghk7bk8cBb81k0EVaPXw28dDLpLKqMYX2+TY4jSZnBhefpr--jdZbZ1JF49RN00JZe1yVrhaJB0WGFsSxMhlQJrF1XNFcFxF0gnpzx0xeS-Je6K4Uurife+YgutUv1NbBIez7QPo2n38EY3UTJYh"
"kUXYz5XDZLgzACtDYqGgx1JLIcFFaimim+SxlqWcUcC0+SQUH+rm6H9K1YYBiezkBANwrKGi96+9aJyCLy566jqqP0Bjw96p1WnnIZ5Il0sx5iCUov9zf1TLBwO+Q1y-8qy8UlDnkhCecrqSfN12wh"
"HzoMhz0O1tkF1ZpUlAqxSFXA+jmucet0RsUZLARkS8MJFSiwGcRDZpbbrMNWRfVKDzrJKWByMxc5aOaFVPIOVqAmWw1ryY4Bklf-QzTWJHcq2Uzq1jAS5JWLrmPMMjcyWBIq8EDTyVsNcDtpRPJ7fJ"
"oDXYzwHi9HLN2vjYLusnSnBcKaW+f3jWx1H6HWRGkJ46AESLjqP-xuKyhGzshMXmHFINUQ7XQUM5ZP9DYMGYmYxep4D8RfSyY8i+vKyEMrfaRMLHGE+w0IvDedRG0XMhmuM0gTXAgqwbWfnyUBTbU+"
"shpq6pU3-M2ri4lYeSg0xT9TFCzikHHjAUODlqVjpqQlDbikbcU1a0lB0Nu2wq0riD976Ocgj8SIukzJE1WHjT8ZDFJSC7ARPM6-Ya62udwlz0BSA6QihuovDRIeMgBmbpBuEmL2XDAMtW-6-ADe-A"
"2MKCFtmVMjEgBFIEzljMrUCCls35yFCVwYO4wigi+4Ju6Vb7y3K16YGd1+OoNiJKIRKhuh1SrUvP3dpYZ5tHRGko0tdCZLtM3F8c8OXVQLViDpnKdXtJITTtryfCKK-F3-2EpBMF6X6VbjksDuqIxG"
"gTYzDbfKmP2ekyh7G4biUOmZ8or6XUq7rKsCVlSvDtRgg1y09jkzSivWx4iYW-7FlnXAmfzozlPA1esRQckgI5LirwITLtsrIjBZGAgoK2Ugp-yKfMVbdpOJ35IIckEbgg6LYB1zGuvndHsMkEl9U+"
"OII44ES6KITbYpHi0kpwdVDYjqK3uzlPlGf+trH87BI2uLUCRx2vRiTbJ7OUcBWiApZrUhY9NGD7DJ5y2PU2atlllgO84uljDhC-Ew2DSyxkIWoxewAUIz8vkFWaRYphuLER1VxdXjidkBpHUGpy17"
"5Cj1mT4Scoelmpzh0DLauUX4aIHEAtL8mblCjWMTRdCgeKdtq8rivwaxYp9bO3cdZAtknwpGvns6UpizcA0mGk1g0f8TZ1ibjYEQCQEv1oo4KXP7kIASKAiNftlQmZ4SiBz0izzCbe+1tlUQkhbwd1"
"5FIbAyoxYdm1USMxB5DbmEoptwyCWm7n1XBBtfVAzibwUK+Rx22g9YJn5huG1Nk31GAr7OO0uMxv-b66A9iuow0ASoIjhs+ANCF0vNDwZf-qYtAejzasNEEwAJ9vKa67BQUa9F46NtTh0-ocJIY+Hl"
"KVoC-DM5oHq7j-2ttCZxtRR3LVLTyF5lLAyqXN95glOLNrqNdiuJfRDepWR2nTo0saK-PVCQW5afIy8giayHBGJWCPRW+Yu4zoYRoa-LshhKuG9oRj7d-VXJJBGBR0ZMPBEPQf8HiX4iphbBfHQf8r"
"JaAlOAJcEBL-ehpdnlnyMvyh4CPctBTjfAcCsbTmQrxtP9upmkcWwyA9awbKiI2oCtCbic3SSah2vFZI1E4ACBeQb88TdOo+EEzYNnRcLJDst3Fb2MwmuGP-K4R61NZ2SEDj7xYfKD0oNY6WDyiWZO"
"KUpN8YbXBWZMbIdTayoFr+A6zD8rkxKHLtKq5T9hHnDFn3tYAekP9rCNNZ5+wWRVWF2FNXQxNPdE-mcsRBnyxWB2VFDEEHBjs5oSUilMNvsH0vRMEX0JzEKn76iaI3wgHwHVx-JO1gJQrnMjYONdqm"
"K+Mw8dNuDQdSQtBUEDjZf-pbkmU1qONcpgP+FoEwsYTdjGh4dFcmt02abEt5OGLIk1DaPdde6RzgI40lT+r8fy7G8N1USlaEzQHlFcvvOzV0nMArIhJ9xbKY-LDlEtGaEMXpClzipmNRTt-2PCEdtz"
"GFh8MJzyP-2sF9Dx801PmgpCqHbnWIV8TaNBChl82NWQ6tmvmjXMF6OQykzWdFAn4PpOukZEqkLVN1VSc+qydUny6OYTQ8d-gc1iMJs1WGLaN-ktVhnhLH1X1fxUk9-1rqA14Djs0CZTEynqu3Lvc3"
"Qv-iJ63QTPLeRHMs0LfR6ICWlr7ZZ3DsJDFJJUMZ091DMt0lq6C3jMO-vLjEqjm6PVs73fid+PkLmTgjZwB+bzEWOioB2QkM7CYByYfX0jNc5HZLHHnjEwFpfxMSWOMwLsYIA7GM0QEazQ+gpudl5U"
"+JUGUnZgS0S4YUqQWbrqYFVe2NAweRJFgAAaJQeqAAaWSqG2nVMCpkSlJyJ8RFDn5Tlro4lD2VwYAz+Dx3VZQEoobAmBebM7aB0FnPGXZeH2xKBqNq8tpUGyQSJInhGfAcfHGSveSwhmmPwlBiIkdo"
"EbkCmbsXQ0AfgV5LJo4j4lgEYSsaOgyEkSpKEq8Fp03vtSGXsWlp5bjankEaVZnVMcML8eQ2X1dZ8LgC6pGAssDo7iKYA0E8wm5CCKfXi653Xjx6BZHVcRJiEbTZlrZwYKVqGoyqdfg8ARLqqoBCoI"
"HgZPEAICdSE8aF8YlDqZViHpkMiqC+xoUbGZxDFeVC1hxtLWs79u2zEWbI--UgSwI-YSrJ2KOgZyQ6CSfLd+qwl1a9MobUPqMPSIyYZFyT97BOt-5MiC0HUcf1ZOmrs--0IVYHWFw6e-j9XpPS1s-m"
"80b3UAI9y+IhMKCDaFnsK3MUWmC4SM6q8pOW5rpoOrZpv-wf0ZjmvnYEP4eHhIOzxQmzlf3MBIcV6eyxDSZcdJ-mZ5N7SB563N4auyAPJXa7cQ3+5bQCfdUAmWVdXu-EdhHaCfqUfs6UPCW4mankSQ"
"RY0Hne3yX9HAZ7KLe858ltIvEPaeaBEis5dBv-2I3AUW0CUcf+ByMc6+Ph4SNiWv92Zyyhpa+MFPtqEJCw+WiEkRylIWfsWrLxQTvaJgqqJ9TE+lVKMDPtrSfMgw8E0CjFpulENukiqR3IxesCYPgr"
"IOsw3RyAso4S55jFzhqO1tFY5hVg6UpX5DB-92GH9Kmi1EkhxEYu-6WkgSlsBwjIIpWh0X8OJEhIiwQhBiSElFnKRzxRx3hs-twWdsehjGmBsWvTp2iXxfHB9qS-oX0ZiAGGhspgw1sypNBOwkU3gM"
"cU3woRBo9pH7J0EWylc-HptL2d9ooIk2n5H2dfjJFmk0SQeSCAsJmbVBweiDyH8yBvcDhkmaD-5lbJ0HDxQ4hi1JWQ1yDEmvK6eYrti9dIyaf9iGxhqPSlCQXYirQsrvIwWC1Fovfv24bZKH29ITEl"
"fXUaz9yXloPRu3qB+aOhjQ82BUjLJZ0RCGS2+K0yqP4Z5jmEUpeALIcKwRN28dDeHnluOwUP3ZFHhm--M0iOXDX6undlGln1ZaTLwGvtGEY-THA-gTBgaKomYpjlEwucmEC55x3bcnv0i2d2JSUxOX"
"UTKcYFgcYl16r+fzEFqlOqbREq656WxWGT8m2BReqWYpOBXi9E9nEqiJZFqUMq4PB837acROBML9mTPJIninyM+bFic1oWbr9KCdGvxMFg09wV5BL9GLoZLRyVxGd+Cg7Iggr9z5HEmzVPDzLs8R-m"
"XlUYHV4lB55WWnJtrfNnBjlDR6gTtQSQ5F15BDDWhAbC-MliTeXsrhGpQEwCYvDFJ8SLgu8BTUXS2WwlKvSEnS6+n4qEbTBPcG3sM2C7egM4jORtuIPZ6p-09Yj4MBNsSA2ONFHLqVEXGloIiiPISd"
"ifmwQyalDwvK3khNPt4OUDuI67Y1uIIl9zhKLS48DLsA2LQ54bnUn8bQR2ayco40WjBS2MzXjsDc0CXLYxVmD-LCSOw8znEOwtU2EswB3Y-z8v+GiFgeLAfbi4gs-bXhRSTFG8Zr4es7U4muUei14W"
"aO5hXlS2NqoVZbQ0jBG4Q+GszH+708Cg7eR3MSaE-24jBika3oR5WlFxVrE6CyLMddBBx2BZZjCtJzLaowF9BpdF9GVlK+DUtjM2SfhTSgnDmkNIa56JjHt78JsHGB1VIfihVOfM3yo3qC9SohVXLy"
"QPPXWJ5uGgYqZ-37KHqZ5mrhxbyIE7UCnKS2zoiTRmgIjyUagTLlhSCbXEg0qqBUukue8pwehQzx27T1mXbtJNQCm9TYE7Ul+31wnIAXwJdi0XUWWEqkTMO54PTDxx8jUhcxw4Nsd6MCMtTgzWlZrB"
"xAWiZs-w5mAloVcjMHTA0RqNS5fdOmNSmvioeIjiusT1KK5gL+C2hLbhMtCVh67-p-9Xg3Bi3hfMjRIb-EgcoKTVsCLDsQD6ha3EgvQ8wKK2D9rnCCtx2sRDEmELOx-3-hCUG+Ja6bpxAskLFLdRXr"
"E8p4RlFPYf4jXcy3mh5CI7CfS3NpEHaIfS0QJBp9kH03AWsHII8Zo-+Fig-l0lvSThWmOMODMJ5BIxo8AXILIcFU047TklBtOVKeGOuOqhU0blueNdLyNrC63AU2PPzVLFLK-zOaHz8Z-FlIDMTZ4r"
"uOLZXExngwrlYd9HUxPwEu2kze8UmHSQuBzGZIpW5zm-jIgNCQZL6k3PKk9RxQkS9FrOA8TRg6mEi038y6MwThx1xeHgbWatZBHMbEC+aEDET4-+v0YNVu3PjxbgT-4vUaIngk500HdgRkir0UhGAP"
"KEhvNuWkrQZdXok5UaYjFs-zcrBG2aXRU4FYVFw6TAvxs0dx3JCsxEJ99WHn84wnIjf0cPXkscYwie1FLaDWyEpiJDS8Oup5y7-1O6DUaChVN+HwExDZ9YVqZc7DTkcegY2S62VA5gFIPi6bAUwiAx"
"gUjCcN33T433uXx-D2s1b-U9Zyr45C4MyEsSn6OoN5LHyIyM5c93FhgixlqDTddjFOkdS1XTygm8nYA+AwF28O7XVxXxjYaUw6X7MxGRBbKeOAhVQhdnr+n6CRIjWnoZ7AizFJuCdLXdfKHQdhMYsO"
"6TD3fQ-b-X5naFNq-OLxYT+zqNIjWAxBgtUJCHlSDbtibbxkYP8JMPEJkO7m1xuUUs2CUR15aFI8zyNIEotvq4TBoiwoqPz30tQRMMDjCT7rSZsguNGmg42ceBjQOgA5G48ynIwIUudm0oagqP6GvJ"
"g5Wfh-jlGEUItlJE5iKui5OVNfR27BIdARjIasIFvOYYBCcNGBZTflIEu0AwKYAluqmYDryb8y3mkgOOKJQC5+CNA0xxw+r4Jl5w8wTPUtIbau-bo-tGSSpY20BwWJEdMo48VwW4Wy8QLVYh0puHzN"
"2T5GXYlNrU0QNG66FQijpJiKzIziQK6yLecrIediDFBTmaT9ValOuAwEgtDZOTBcxK6usWhU+Gmd59Lx0iYr-B0wlVmTwGqOFDyonGxFWjZBBMDRjaHsExoUOaJQjNb8sAi83wfFJZyeuU36GSoNn8"
"aj5XtOJNQcUWhEk7-79cSmOg9tARtqL2WmFZqwaT1t9CAJYaCXZ4YRfYsp7HRncdVc7YpujIkv+-TZDkXkKcihdNAek7O8wldpPxmYBoZN9L3PatIBWf5SoQZAUA4Ck8pCWyvwHktDgfZh-S-PykV7"
"OzBd+dZQ3I8sc4m+97pqTMdbstZosXJ4hhUYjyP-8i7uHUZG0nozMePlpwcwdruG81dpHHa4HIeEXa7R6-v9jHaDpsnqLajcBxa+M87pZrrYrJT-K3R9lrqTvjz9F7MCKz3Ac9lxX2e43UPVwX+152"
"4ZfcuxES1pv1NsoqeQ3-YGFyQWyIq1TPdwWSRg+5aNFQhhBgxSnBYa8oxv698RpUZWgBGHzussFMdC1rI1DddJS0S7xmSul+mrold8VHxQZkEmfZG51pPGdq6I5DzU75uHyNE9-+b9L4nOlI2JbrQd"
"zuP87hsjaj6HJayi5GgErqt2il42CIiL3LGXFVgMpFO9N57X9fArPE8biRV7-8-Nf9m6HEeN4ARtaT+p6AhfdKmSQGJh9JKYCOYcOKEkc5ad0PNaObyiy2JhTyHg7M3AbHJivggEGRMqO9BvQBAlYU"
"mDiDcXPdrOgfOwKwFd99XvkynTI8ZAROsx4ldPelCh8lzBK-lf9bsYak83SrnYc3+PlK48Hk5IscLCEEIlvmss7goQJHR7OMcPT70f-rnWG6RGl-GuiODh3IgudEKUwkoUAGpCOhPIYuYi7vcajDPd"
"dLZRVvlRAugsqHIHXNVAEtvRCcJoMXduVUNe--IliPNmlbMi9ql+m+nsBcbjM6upjUyUAkZmJSGKasmQIbFUDiCpC0MX8F02PzazIyfDqojY-82B--2IVHVr7IPpy39nhLiq4fkhcdsRecpLK0yPL4"
"IJksgfrnJfekdNVlODWVbYJJniHsdD4D7A4OKStT8uubDDvaSQyTSg6TCcTDhP9GwOW3xuUy9hPPtgT8iboZa-WY-HXYlfRaojN7-6PaoS3axZRykE-8SCdnENK9Pd1vwxqDLrCytFuJQxsn7XWMIS"
"m-OKqjBYZXX-nYbLTM-FCw71AJCBwRxjDklibmGshd0NZrB1ntmAFxKAWSpEgQcIjk3AJd06AfntJZ8eJYYKT-0LmJwoLGnTR99YA1zGZXxFjFY6sozBsLEz5IDANjg-p5yUOQVEGQDeW4Le8Ohqg9"
"jQRGpxJTowANiJlheFWf0aBpuvpaothtCEwFBhLqZp4xhYbANmjHhn7XVTCL-lWM+FTtxR7r-8e59pKAQicz+DAKDUS6WhQxIsjymRhYb08oTq7lhnZqaE5g33LilmNSqeOvEqhLZQKyf-Z-6-Rhj3"
"rZlexAmv+1SEDEVFyiMzwJmco19tHKBPCSEH4aTZlkgNt1LpVISk2fxnz6sU1nxc2bcnGpwECGpoNOcoOyUPjca42By7vHQGSup+EMrhy3dA39JaotzgIK2utfgUSGQlf-B2R3xrTBpDU3fQ01ErjE"
"FLanLTCBRAFYZVVqmsdIURlHUPmSj1SY0R13gsPgzSn4noZjCczLlONeEJUBYF8aE-WoJLaNcQSUXZ+YpMN5rY+BwmEzmWtqQgTk6HJbFIJLRoiioxYGp-Hy-2EUsOUbH9XRRxSflLZJRnCa+66d3t"
"bOCAdjwM3kSNwF3jP864i6S-mGV1xZQdFOhVXy-+1zNGw9PO412NDf0tE8NRFTo4tZem7ifl7h8Kg+egsG0lWjMsqTdOKzFpKEX83+BynDZt+GkAqEVCtY8e+mJ5HGL+CjKBHA7zRQkDgiSA9XVkTA"
"2TW04hC7fRaPS0Q7iNZW+HgBeagf+x6RRR4q9GpEz4obuT0fipgfFRci9ID03v5cTLY+gSNAVA+VwnVdE8McFwmT50LCf7PgcPBG-SylrLDcaNnhzt9-r4ZPWZxUHqMWW4bVaK+TdG2osHxAG2MrMe"
"-wGTLBwHSothuYodpy0n8QWd0BJv9expFrHFUBiloD52u9XuzW3QABefNkM0aI0ifSxXMqrWEbTHy6gxglyjB5n+PwqxZu53KLRE5-Yz0AbhG5omWciQGnl5bRUTLpni2yGsvupcb4eQnGDafgUvys"
"TmQEJK1BypCGVQwuBsU9cNxHggUk0xf9BtLi593CIkHHK2cTgIPGZ5ILJO1HFsGmW6TY24yPeXv-oyyLytQ7Q7QFqrCq8CRzm0gkl5ilcgrNtJXSx3iAM4GWniHNiwXRbaUG6jvLFSPfxV7tqTwI+K"
"pWipXawx9Ldf-SsKTLEoKPvN2kL8Nnr6u7Niyjm3R6k4qysRw1NGUlXoDVtj2JTP7mB+8lYpll4Ty4xvOo+B8QJbmy8xed73ofGxkxqKCeVCHAjliuXS6eoKz1DMb+ut0iQLd+x+-xcgy-Ov7FNNAv"
"8TIRBbqodJCQM+16Ygd4JvKXW6n7aAEvE8rRTDiqXl0RU+-6oEBLCf3cjhISHjXjMxme08nARu3aDucHCvfauN9XdtJ5encpg6+p34BvsmIRsPJGdIjK0CLOsFYhNMBQW3FyDH1YI6WzQKGWUTc5aH"
"MU-D9dUIT8hk4U2h1S1u+piFWUYCyU2pBcDUpeLYLoq95qSDEkhNJ8JWx0cg+exBvDThXnZNdqk26mGVUWAUIPaTlHYoiKQHJqbE7DxL+Xhtp0kAMiifzYOZ8D4jiMIi7udDNuOC8LhH5LUUjRRit4"
"GBoEpZa3T15-NVGIYb1uTTtJ8CjoHHKx11rTIqSiL7PHsMkkCJj-xmgVR5nY1UoOTKZvdwxrJZJPk4YyppHI5OSvQWNSz9OMY6RQ2nhgdi8FeT+B4UQ8HyGQG8flmubKBZUbCyFFBQ7ZOYmjvf7EX2"
"Q59TRykq8XS2qVu3iLnYd5Fey43MxisljCdUhljkctsYXolpJLnu1yUo6GSCWhqFqo1sA0K3l-KZdJANQfABCpNT0K5FidrvA7SCRAVy-iJ20R0T8rg8LfxmAgUQla8PCs9WM-c8hebHKpvEDg5BAd"
"4TufvMhG+PrpIrT0NpMl-OdLwmDHsmCoD8jqLf6SLwEdlrIL9FdcnjMmNFHL5uhwFA9LnaNlpA3kRBDFgViVBwmvvii28zVNjvqVLZ3qlnHBCnNphViGLN1XgFTpFRCYNy0CHrJjvXcnhCzScXwVxj"
"ks02TQqIukoqhfSltszeALVlg4FCshpJoBDDXAXMD8xh+Ol8GihvXtIeh+lFwbKsjHQhu3dPd6rYRQ+5Pp46oqeSm7qwmMFPXmahq7QwAyCR4UoM+AaehUNgemwMfKDyFnBhwHqn5auZNxeMMcH5+d"
"xDnIFV1GsTGZDb9QRWRUQavIFP5dM0erm820kAz0+08tGAuFQU4PHhUlclrOkrO1mZxQ0xZX1oKbCrAS93dZSuDzz7vgK6Dd5s8l5PH58e6ripyy+wgVU2Ty1wJPOHsn33OZ3Xe4yg5ZD5As-xOUhB"
"uGQKF4CFyMH89XQEmXzyPw1kII9W9wbo7OLmkN6Q3w4dpp2ZEO5qTXpJKgKBnZfWZcwAdNhrbXrUOg86IH4lnhOoSvEZ0mwDVSVMovaYYVirLIXFyOdyaq3+IvQYv0y7zYCQsGhLFc66YiPlaye6rD"
"+WypN6-rpGIl6yDnpULy1LX42qrNFBL6vKyJhAjoNyb3h5fLPpQj8fAELkJMkF6tJvBYpVIDH25XYC6S4epXdEosqDp6pMh0tL4m9mMEF+ywrN8NoOCm7Omp4bwl4JuHiMTQJDz9pwUrGLbGCq+kAK"
"mKqTI7PN5WGNgFHnsR21a19-9JKMcMZkwksakIUX0KxvKZpEHR8nEYmnu6Pg5cZLEGptSGwdtHiCriBZTZrIxWZJB9GHsSVSWRv74kyKgtpdw6IUaQeqwY7htND2KZykaDXGOjUsOLIF6XDx7ACxXi"
"w793SUgsqXFWX12FRrYVqraj6zrJBOWtA4S7NEamRX1NrdxU360sYTH0vprVheyidpGoGp8FwHw8vb+znuAiwuqFeLyijyidbDF7-BV1cTS7PVusnJrCVYBlqJiC0Y+Mn4pTR4XPUDTy6EQZueC1r2"
"taRYSuDY7OdXyGCMjjGcDt5DFJLHhTRVrDeniujtlxUzVYntcSqc7EAgLZqu29MyTD01ngpdCwVXX9-2sJIj8ym8LeYT5OAQM1zd22dLmqKfwm1jI75GAoA8bqt-EDEW5qOKWkhwu5F5+6tt9Z48LZ"
"+ahFTD3VFJHtuZBmXnZHIfd9-x463cWYwqCKzHN4MdlS6UiKgnrwOGwtOckppAdQF4afRUHhiK11E9bKagvp3AT3wWWQJk6yfhIuV6PLXhpnM1Nb295m6k2d8dy-l8HLTLH56846qvMpeuC8HOTaXQ"
"cJSJqIDqxL1vC6xZ2TR1PBSsKnS4PoJ5hjKRwSLHQ2tBHzmWv8rOITRUql3OKkwsbY+tgJ2DVmkPU6zuTI53u6tgPJK7Q7LH8prfUwVIt+ws-R9NRZyErtiLmAd4KsiE3GIaR4lipEPn4iFBStAZLr"
"Li4lg3CxOi6IktQwAcVdCZPEhlJVKGCbLfV0oE4Efmiylt+0nibjIQRO0QSWzY2HHyhOz2TzSk5uMo5QCgrhsbeNQeS8JB0JTxsDPmFCWpNrI7cl0IjYpN4mlTOettxiQZtqiGUPgLUNTZ0kFLKx54"
"0-B1EGPwGa3Ezbshsk3gLZy+KvcSm4jDji6n2doZE+zj3cfVwnPctP3Mru4Tf46JZORsEyt7CsOqgAYQSxuTSzYR9-R8zXLX6LWlJACkpRQKrbxyKcdFQssKWmMrd1UqymP9fNwuCMvVTxrkIl7WGt"
"M+rvHy8UlN2ykbnK-xO58TSc3yjrfuazM7LbQyKXAIRzryETmYxJm1Rp3Axwoz8gLAd8oeA8VLJK6BaIqQGQJjkjl+9pQyJKuEy8i3HntJmdTUkCYmNZHtdUkVHCtdcwRuTlI9ZW0GbHZc62aWeL56"
"d1mbo43E0l5VlPg6XZijHTnx+AqEcRujoddpMfIY8rjokdNvgqJBDLh9jD3-t5NH0yEQE5rZcMePzMaea6SFP21iPpngj2RQ7h7q-IRtKQb6o4PQ0bRR+4lphT6tX0+l7mPbCQe0vWP3Etp7DGzMGn"
"YpCRxaCZE54jEcZpbqowEGMKpdZScI0dq04sOjAVHqKQz5655Xl7hrqQgCl1i++CS4dHTWPcDmJ-AIsKwwgw+UEgXCwvyed5XQ5L5j18pxCsjmkRuNACN30Xq4SA6unU6IwJ7DJSP1kjFoRL+J4vKb"
"GkxW24LX7M8HZUIcNghVGYH4GaMZpw8IveLmJtARZTEYts7PI5zn4IOetsniMT1-01DGjCKDuBXkSawTQ4C84HSXchdcpxV0v1XiT3aBwZgA9mp6OJjiwX4Wpy7WFeupC8n5erukX7fJI7TItgdBHr"
"qxCfBQ85I1G7oKnGRNkE28+M3FyC-ssJf2VyvZfwu2KIDMZ5yDXEm1PtK7mivuHSXyFgUkJrJUjHSwhQ+EYWy53wunYfE8hnBgTCkTdhFGED0mAzuJCgzxpfKRHv8MxkynDsqKRTc+usTGCHOUHyVJ"
"ODy1CDaOMUaIIo4LwUT8JZCNcT4HkiAnAMxCvOTx4awU5vQSI0Xq6SVyUENz0LFp8yT2wob6+mwInqBnH1CtenvomtVrm6pXchPKdGMlb4+HhBUG4HibHw8gPBliRUkOqfCexiVlE8VioX2kOHzMvG"
"SQXxegUWGNQZHrnL223FmGh4LGjckDpc5345xCq8vbjBwg4icxYifhsFTy4IRZ3HOMxq5Eg5JMfAl17jGKpbi-jOXgFDCCMrdgoei6vTWuRUXBYBQIWvTlahpIdVpdsW7rNBHeT3mFHTmvkKoOlhrk"
"c4K0aajGAlbq0x6jhK+FNh-XSYZeJc1U-QU3wEoPk00F6KkRTOFK8y2JlY07HTtMmjJzVxVTxY2OVUW-u4GWoeM9ly8EYmqH5nDF9VNrIK62sHxdO-R+AwlZup2KyckKSYFNHokaxAGnOEqQ9yT00W"
"D6pea7LUiHYsoC1ra1NQUuh8JyR6CZaKxfFxtPPMUQ76GIAoQt0nZytjjzMuCaE4+SkxOBobQTZCkiFHPNOMT6REFwE4VIzYILgyIwgEEIHgr-EbtIdzeF4EpgGkMYhVvtZk4NMscKQRI1JovQo27N"
"40Q4WeBkVWooOkTqze74Dez0wQ5zHMusA+5gi9TqzHotgkLj4Y06SsrRL2mWrJUnoVbjpunRsnroRo9LjNKBGKMEq0lYsznD8HQSX93CdWfkkFwVc-RUjMJNBqKJb7ox1Riuc9LkB6iPMSmr8FR5a4"
"3T13LVsbVdPWOCns5msgGTkeTpOIIj5D+mjNRn9hr7iNAIwFpsbFkQyDXy+oYOTHkBBD9Pnv9HEq2UCkQ+s4HERtanMoFYWqxgDoaiLc5H6+X5GKO7ibJUE9ZmwupFswQGsfA1a11kBJjckjz8IzIw"
"hD2QSAmjMmLLIPOQLhqhDR-I89yHm5MRx97SgpSU8QbckXTqLHcLh0SwYBjAugPm7-ISWfcRLjqUZ2jFrC3xuzu0TvgdB8lGnAyVYtz8oCAyORVoh8NPByhp7y+6RyGHykJMz2Ipjui0Gqj2BN3T5H"
"3W+q92vlgSk0pBOGrkClkGQnuwM+Gh9DMngMOFbJh5qfyhPpw2nDtHlbpX1snigqkEyEKQF5Fhyd3Fw6OrN9Q6K5hJ2PuCvLZYrPAXW0Rx1tll63aHsVInUlE4gsl4pu63RwomRtLPV3w2QcLZ4GMC"
"ToqsqALObVwWYW1qNi51ttzlY8irw8DlpEoLEnDB4UQZMxgjiqwiX0ZSzAnBIMNOIK6aLydcUIdBasgzAVjQFEQMKTxUGiOwlqYWg6OuCJBSB+9FMQfEmMvhVNlC6HzMXLfNUagcbdh68SdsLG4RDD"
"FhY39D8qEvfI+XFcd-huhPO+B4ddpRtoTwM35uY-1-8WSOf+BMty0WJc+3Hwt7iOTF-an-9XzmR4Czr9emyjuUsKEVUYJp65bL-nUSNRAIemfMI7kzgT2IyHm0Bvo-N6jAsC2i7u1xpCX5-+3nv+FK"
"C9-RSOgzavFGcVtJTcQvzMv6vb+95UF2nQohCdsYXlVOZ-HwfCGQz1-pYz73DExOZxWpx2JODoxnbQJHiWx7lT6b8WFXxYZvAhglI4L-7fetoHKq6WtT+Z5NYRkFBCuwFC3Cfp6EvwYr7V+ZDVWGW-"
"83lDerEvHkpMNPnQX62qgljkB5RMoozknNczJ5G8B8PIfP-RwWU7toBrv1sxXp0v8LWsc00z0vnan7HHoJT+T405-N4ux53na2KWrc3+pPyP49WD-ixQduEUjsaon0uE97G8rG5-ib37SJLUMT5314"
"FRHy0AqP-4UuBr0s-UwH4te1WBT6ItX0ZCVvvS-26XXCWAIdiVe563zfa-L0n8aUHaoZFmbWZUMdZlqTfA+VzIz+-4mjdeKudE9XwZJCSbzP92fEzRGZbva7-b4i+D+RyCkWrBOQfKiv4M1lVhPGlP"
"ex-4HaEDRHNoGeCqifSwz3HwUYuy+VBZXO-oZomMLaHB9iji-XiMQMTM--kci8y1--q4Cw04NGNoFrirP-r4iOTUZcrgfmQ9mSlvQnOZ00B+-vZCKu-sepYYi63MBzMjbdOfbw3EcTm4Od9nw4KM-t"
"xyr5f8XX8LW8bs0+Xgfm56rVwGLsjBlBpTZRUsThqSXAUMD18qX1vZgLkJ41mvabk9miaSXIRvTj+rdQ1HTL508t65HVn5QDaaE8t4ThT0w+-rZfmS-9HzP8jF-7eVf-8J1NTO4OVxMbrFkMqO+33p"
"X7PxPAEPGeFx0SpEARBkLsf+LJg6RT7nUlp6CO8EA8zBH4cBNj4Dsx3Q0GPuYnXhpFlsXPKq3P4utFZbHD1fQ5t3go51YhR2h+fibWeTgrHr5+tqUJjVVFg7-pfRvM5a-5MVdWdIK10Lw73LkP9+Oq"
"hFGtiKkWxy+DkGVDtSGY4Pz6xlMh+3-9Cuqej898GVtPCk30GI4qnyeOmcFFjC2rBdIWtYAtBqMtW2en9RZ7vB-azWZxk7FwAczFDOH1eDvE8El4+czuEyM1F5FUHiG02iyFQ0YeYDUuwlnpqTKlKd"
"vq3VTjU8W4yDDqUTsmv+3x+rSvfZQeZGuHZ5xMR4zG7668-mWG4DHldnHY3TJekPQRcZbAeBtCuXzCsoZCV5GOGJL1-L6e6jYI-nSkIvjdDokU+Gr1rKen+VhwI5iPDfd4-AQFlBxwUbUWSkcZrIGe"
"SRIHRERNzWGtKM8w4TN1+J6GFtYYPn8ND0XvpkGGpAO9DYTF8ue7ibImC7ojCECEYkPrakiCe+iwtGViSxs-WBBzLw4+vNhQFyxl5iJpCmkhmRjh5LStrmvRweNNFAENdVH3YaC30TdP-dIfhPs4ed"
"wWd-KlYbSi31FXRkfMc94-mVFii-kbVpA2QKPsr6xuwWJrpXAej-0orSSJaJTRHNvrqMPUHh+Hu7SMPTnQG0etMGezEL8cEEECrvpQ56lW0yCUQPCzjKxXl8jVOoWecpRbvn-MhcSf4u6Ok7Z0zm+X"
"NSB5lsJ88h4aH-3KfKgln-5F9hauhUpv6v+16QsEwZSVlvvQZKjnXxsMwu-tf5nh-v4ILVzyGKzHYksbUvvDUSMLQKnvGtWFKFljk9mBgGe2BHFIcOuE8qBcRrRBETmUBT2lgckeKWV--y4TtlfAWv"
"4mZB6BpFo4O5-ZtREBDtGsO9+AtWYrHJVsZu+RCePiPYwQfCKOysbnpx3c3+ERf6vI3s2uyDk52V-b23-J-oZE7nLxZHeDZYBWc5cakkh-8P-mS3-6coz8n8fnrdR1QER5V-bMJLAAkuijgO7nUH4+"
"aVPA3MRMvhXv28ZsxF+B8X-WrGMFV4RB081aAt6h5dT8TxsDOxcRtwAAdJP12zqV-ZhSfwVeVLZYN+rSx6iA7KN+Bv8p6+Y-gYnf1Br+hdI-G-IhYpsIZamUTW9BY0PFleoBRJ1eB4-5fsUcN2NlNQ"
"+uBkUc55+W+sKSPIAkS2KXH8kIT-t+FFL-xIICwgpzSD3Uq2zigVIDsoP2yuCtf3PvNZkG5t7RRHYh5WY9O2bsux8Oq4WdqtPQ3m6jD-mzCQNK3U90VEn96M+328COGTDJoiwFj5FvalzNyZ8aP4fS"
"dfBbW+qOLyQMK69DHdbgIweGAzP5NHsUXnEzAjuR9werCvej9E9GVaj1fHfkYrlNrFhHengra-xNBiPwfz-XPBD3CYu2qohzYlJcFwvg-o0FqciTQhdbHsN2MHyOPOBYrZo4n+fhPS3f5E1gmQw4fY"
"dnfHvhYUic6lvoIWn83Haulwq9os0d0Q9qJEtKOJgRHJqv-O5qeMks4NE01lzWnrLeT+LaD75Y0t7IQj-tdy+pflejLAhY5tKYKsJ8R5muZUvVzms4rHsjjgJz-ODMtXJKDGFDADGLvdjmz3hf6fw-"
"8PEnkqnmqKWGRROW-qXf5Vbsr1hLpKnNlB3DjtSxDHHOLjR8Rnjtz+lG3um4TZFePhqQPHZgMYnrfgAv5WEt44LpQDbnAOAQB+lkJB+-XU+6j1gPfciEJ3jjz-FiyX177kv4HBbPMLqW+Dvbjj5IHL"
"YIXElPKo67uZ+Y-v2BRMpdaBGgzL0WxIAGn0b5B9bmOFHfzNQRfWZt9HcDwmzNZ2Lec6td-qaNIMGH2rsTJHIYBAWYqYuYMnwn7eR9bB0xNEez2fkiH-O7OisKKA8MYygQLc20Qf-LnOga6m5RflxM"
"msiG3eDOcNZYmgq47jvAE44w89Cuz0e21Jae32h05bTSX1cayWhubPRnZ07DyH5QMKe0NKSxuPlMI7gv05j+vq21LipQ6KGTKWFl9zeZahb8zH-H9sNsOj15p5NrKqE5WYJ0S7KuymBA6mQTTt8ehE"
"cTRSVuhH0uYGgXecxOyJzWDSz57W9LvaLvZLk96Egc5Iw+UrytRQXhf3valPvZPbj9Nr3w5EHHMAqLP3YfyBQKKUQ7b9nFCWHiaK1JuXyYSVrqYtSijCMBpT-szKBkBhxIGaqhzyNg4Aec169vgSsG"
"QVwoqCDPzYf5Pzor-jYDR1zZguhnv-ZyRp3e0AWhjynFk9iwjDAcRyEPVRIHZwyGEC5hJtYQJ-wvJzReCjDPd-n2lES-yplsbGHNmZJxo2AeLmaLzN-HjTf4WapX4368Af-Q2MFYHU4+pHlJVARMPl"
"rq7BMYKD7Yzo+hjvFzsS45MDDVDIjIAqFbjy7R3RA4Zkpuo9RV4ZLjm0vC33i4wZkO3c2eV8DxfowLtOMmoWbhpWPMU+s00UYY-pQxTWweYN95gdkCdAkwWB6v0viR0qiL1YOT0jsdhBn7+28WMsQw"
"9F-KvPBoKWNAfdmvdpfzqR2Lo3ZQLcRw-Pk1LCqpL1EPi7+zIS1+oXa6fwI1fOrRxbWJOMqwttk-5tRIIZEcuD8WMXwN+ipEWjFPmMHHnzK4kfBBmHq+NCZjCscDAB6DjRv7szXe1ANm5LX-i-nZ75"
"nu1q4MwEfp83hSFd4WEmY8l-fhND9alIGiKNX5HLhqcOakUe5ZxOvt5G-8f3c+EcVg-0fIcnLTK5xNxTGN43PkH2H3FKUOFeMzs4fYTyr-d6WH47tfka6A4P70Iqa3v1ZP2-g3+RDbwNe1amTzWKhr"
"wHQ7M9Pr4UB01HyTUE5VMFRGX6FM-klGfREaQCjtCP3MRvzsYCDy3IjMCYp4SHfzVqJ4eo+Rdp+Ni3+OGCBU7EkAH6ClQBZs10NnR6uGB3s6zNjA53Lyitj8RRiKi1+NJXxYcVTU+zFu5O7oqJR14M"
"9Q--05RKnPO5MKe67G62-nqvkaP-5UYM-A9U3agP5V025IGaWbifl9CvDQSKOc0L6j0Fysanxn58FQ-rxAJBcmYTlXc+Com1HD9r16EufxCi1m28puu3nqPD-laQUqgsa02eJl83XwGLTJYAm42ld+"
"f-8HIApD-pytXgNHQUSH9z54K8+5nfWw+JoBkdwdKmsbfQkZq+cSiqtsS6rdQY7RRdFr7bephqxu5-n1-YokgMpQmCjqmX-h5SphFDMUo6dl2c0qdT40pjXmThO1o8TYrgeQLLwnr4dpEXUOBCD8D6"
"8vq59kppaUjm62LZhZC8o+cVB8J-T0sdonbbA-GMpoI5e9jISB+57ciC-R-LnBrzrsCIINH+38TpZENV-hQeV+7995fj8hzJFiCGdBcKqZXC6ZdXIFkU-n6T2efe6iHrYfwp3j02wl2hUhVBEdx0Sr"
"z6jh6EIF2RF5CV8zjt3yeb3JDnQ3PhabqUSPHg3LFlRYhxAhKKOwD4w5uitDr+N-Eu6zn7k17KpgT1n2dhWEM5HZsVxaAAMZuZWmhI+e6gg8t+F+xpYUJ-m3YNjDnDNXmYEwVaNtW6Aaaf-8G+98bn"
"f-42EapXuBQeB8LXFnkS66GN-7GfBHZMPKoj1j+tU3NnCRX9Pn4PKdffgf04Ce+fBsXsoHcV5yH3uibNdRDFYLvkznQC8aRa-OkYcS8nqQFxSWMJ9jfCY9ww-97Jog2KzPy5mXdL5fhOffCJdtFW6J"
"uW8jgWUKDwWnY0dJ2aAkkXo+xrsLOXWzHtvl7tWa+dghJYKua2mOxsYkd8eCssM64yY7kWmuYj4XU4Tdlrf8jPVgM1AsCMKm2yJQexeyDywoUggKCxYkQHtS0fhpyy4OzirehtP5GDdw25l5ggTsGb"
"hBWEiIjFyrhH2bPsYth2qROArXsx6PRgK9i09o2vxBpV-nSFfD0mYsA8+6u6DXkDrhkboCcGzzc4hZtRhxE9OdOGiRDgTy6BNGx63xZuss+6OmriKqcCRPeVM8VA8gGK0NFNJ4gsVW6eQSscAmjLpL"
"oA0knAMVMOeGf28SpOSWB15JPVHaNVIFvduckSlSjbSrcqKl62ylqQlIU83NwMqajsMOQM6We+D-uxMNn54TDZKWmY65UrqS14dKiGZY4WuVL5xilMjLaM76PFR31rM63ekXqzppFN6upIY6EGzKqO"
"ZSsYLAfWxX+94x32WvTu8G7w3jx+PtPL4eYaPymHzJ+cLIY8oGaGep7dLvXH4cgGFJC2G2SkdgYiYg-514wgU-926-divVrhbEMcczGdJiEUpr4AF9DN93TJGI1mSivFwVO1VLpiDmUNx-oa0afQop"
"vYX21adOsyrRXuy1hIkir9PhlgKpXmJ3EohXh-S4kPgAHMTtMVOA22dSPuauViqiqL+mZ2hyFbYTXfKn6xZ6sk2Y9u7w-xrPOAe-xGUYKiIlh2tdOmALKMCnLvlS9vYup0fRalWgrRcQiS1v+nRJd1"
"siETl2Vh1EULgmgSJ3hgGyIJQGDUPt5ICUAmDVDsapniueuw6vRfGyX0tx3pynHNve5vLY1gZpOnNzARHOWcStnmBM6XThyvI72MVtlJ5qcxSNlr48js0jBmqFLvrahq+5OAWmQDZYbRYCdVy5SIIs"
"IjWkvqcwAm4R6JkGRW3H2YpyjhzJd2vc8nBB2CS8ODVH7vVyRQRC88nEE0bVdFBvf1fNAJnr4fmY4y2wTzoBFpa44BjzbBhyEqsORFN9jTSM8HJyWQOZcRyyD9OXY2UrxLOI9iebsIaWVMa9IPxVbZ"
"SC73v3bjP9+PCwUERDU6AyEMhkDTAq2apRWO3UXVpo6+KxcgxbTMxNSaYmtNYE0u9y6dSDSP4Aapo2QvRbk1O1kqJy85I1eVPcCCIqJFIljPiacwBZ66tJB5hAf5Mm4wcP0hTSehrj5pKStEpTKs1j"
"YvEJqR8d7GSlIgreeTHHTLgHMAHSsORRFzGL+1m3YY1CnAYeuIjMaYlzQxclk0XY0M+5wiJSOjPAyYLP4105WupQY0ABMOweLhWPvhdDcif05uBaXkFEvYQnEAYzgVQ1NB2RizRLckFWQSNNqrHIqL"
"Md-0aNjJzB42D-I-4+BAvJDLRXUvx7GSh0S65mvxLLv-B0K0DHgj3SowgIcWhGtrp5k72YSlXefflDnXUsOOwJ4jIMEaQUbe2MQ2x4Ea0O0+ml2QWEB778i7VwXy55iN+rn9qdYeL92gYhVrUSWVBW"
"MRh5BM4oGe5wos+nsyGag9YZholJORL8TNv0JBjWphRLAySgl82+JOCo8U6nFleDTkyWDSoZWvFNVX05x0LtIwj82HEgTW+iUetlZPgaG6RMiWQCNVOVZqoIMeiskKYUzfAMIQCreHicCdn6VvFYQZ"
"2p0k9HXKtuc2cEHkDv17djDMQ6OFITgfHziZt-zcQ2ZaGfyqvCfjUr9EfWIOinao7TdOEYZEn+lHavzK0DaA1bDBijCOSiqnj8rCyr6hqw4qD86BeUFDLyXAqISsgg9sRfxM6sffjU4RgBHpnIXNPh"
"+S1srS6StSQY3t6-IquhxuFMI36whY7AmpwMTi3UwqGx8CzEKAcOQ5ijvJOGFmihCPy+TKfg4E4vSIwxlRJAdOwaqkg1PTML3tayzGpfwaiBBIT12ImYFcBylEp-hzNOCNbgAyPQeD2-3JIa4Q5baz"
"Y2NPzg4IYZ9VmzLDBkFz4xOyddOP2f0tm-kqAn3JEqxCMo0SSI6cI1pLGr-mZaZDo+LvkvF7kKnS-XpGL4gN5tbGfgfGxoK3Opmd7OIabz9iqyM38bsj+xo75tgcGDmY1WCDSkR0OBOQ5nVq3Fv2Qe"
"Iy2nkuP2tawz0UmzyQP1ciJWx3VhSuusV3Zbsn+7kjSH8riZ-Kb+qc1t+4pYxzH1tWxnpFbLmNPj1MnX3VoSnQetJTrpFait41wCG0JwQt5Xsac8qm0QLDQdia2VQl83Hc3MBxOBBppdvWVoUOSEWy"
"T53uOVjPYl4ADlGTn-gYEEy5n4CuLu+JAzPIv3bBQV7enlTOzGbeCkRG4ACYKFIhDGOyOTrVvy7uHhV8BeBPBmSkn69i1eLtl3aWNEfB0Pox97E6f6cQJ878BqOzpv19CzkbbpkoGeRNUYXQwUNmBV"
"B-N358E1wJ6Csy70YDBwrCeKnUG4TPgRc3Yiod4SP+-ULIX4l3x6AIKyb9wKOBqktBmo6gRja1jwTODMnH7wpx-mdtchb+lY2ERCx5KhlqjEhVIV+NVAKcSbGjoqpK3hW0jgHwcPhZmI+VOHRPClXg"
"oLtBIyGMYgeJJpf-n3Ta7vBgAq0BUjryOirDz6tYJSPtz8gYZxCkAGqRnL5MG0slMqfSYe1Gf+zO3nX20GAuf--51rJLW35+JLhXcINIbQPFmkMiRA+HB5oiIBWBikMiTpBaOEjwHP40Ws1FT-x6lu"
"UqRqPH4KIwccOZFmOwq0edKMVj+RWduHbQjoqhxMDo6ejKhGZGRgQIckishJ-OUhKORO38PIWU8lLdXAlDqKl5FaWm7mPSCAQJuxECG3ZRIrdt9kSNiwudtgsIxaKqMnuwENBV48dczcRtz2PFYUtB"
"OwJuRFlowiQuALxYn1OdjZFIdYq09OMimIaMLDL5CEJhDj--qW3+bjyhEi3UCS0B6eCLNHhJk9JlMDZV5MoNAnt+Bc41cKeLa0hBcDfwnVztZs6wDVu6qvID8f-40A-R7uCNocUeXFoZOGaQJRI8Rh"
"44Vgk4866JlXIBLi79qAqqN6tSps2jDS3tgI-RJS41avXo8ia2dZ-FDvS85bRlv4du2g-y8+r7r8OzM4lvEgZavjW8qwRiweGMbyJgng-p5Xo5M78++DGlxhzogHdrhoVvuIx8e0OCVgI0+pCp78Yy"
"bG08azf-+mHvenc5HDXmxv-49-coh6G7JBvJG41aDvQv4+fPxYX83UiokEd6jFHgZ3ev8xydwbns4X4-HuvxL+Q8-c8Vka9reK8ZFx+LtFaqDp9rnlP4qqwe7uq4XfrriZ+YPhE-D5pYXiGpff4eJh"
"iic--3+BI5kVtYfFyj+p1Gp3GBqYEgWNx43kmRXL5oVCjprygdt9jU1P9kD5hPpELqcOKci2AeJjQhNQGRoc-hZp3d28j7OT4ZSN3Lo-jhczQV+JxYlKxk1f0cTA6kd-8HfPK0H83QyTuL3luMFLwZ"
"dcTG+5jg4Z3j9YXarzsLeCaNzMgO3a8GTfLL-g8Xe80jg4X+zFHSi9SDSoxEFqDEHycj9Q17ZmZ4dMXEh6nHCky5nhSbnaneLWLxkVLJk7suPrICAiTsYCpP4NXk+oVfuRZ+skGaOuo3fIIT-o8t0P"
"BynHaFnRspMWJsJVuLbWL-2+E1tdvF+odR9xP-knCQuMF3h6iXOZ0v8l7O4lmY5Ml97WpRsE+18DUBS6EbZJYa5BlT8psVsSqcno4VAh098xaGcbcfyL2vBAsmEqHYTnRhmWjUzCT09DiSTVgPQc3h"
"UA7QUOfDHxUfLPAsMSXwwsIs5+RiQBZzjC5OPFRzgGTAoIlizKdvNx5rqObl2lSVMo9CBDOE9Fg3x+ADBMmXjyELasKRO2LsnpWMBZCbGwjghPCoLYgdjCCIJCVYijTtkhWEEAmgANLGO5nG2MDQr7"
"lYIHUj0plygIJYi34A96+xPQb1sHTU0jN5UqUJQxggILBgQe1BC7qNv7ZgHxQ-yYEkqviXTsQ5dkJVcac4k0tUGrd6mniSo3Fiqbx7WY5IJ-KgmdmuDqxm4-3sjFrmWcrMRBgARfIqkN-Fe-h+P3Lk"
"PNNUqzqSJZe+ioeBv8vRm3Lhnit3+FaKsxYwM7JlTjx80rIG-VtQzb8GfDOCs7DNzN3GDlxAS3IX4RAP8zUy6YFt6tILWuwPclAEbKwFW4HJkc-xYt7DqMyMzGvlB81aiphgqqw4z4sDFKwMMQ1tYc"
"OA5BmqNjVQq4q28kenjQZ5Shtyph7v1qxkIwxE7oR5kDWggaQcr+5FnQR4kcgsrGlUZuSRki4mwSiXF7eGrgmD0AEjcwvC3L+KwTXVszoU+HUyJZkEFtiFy7x7g+siwZQdyrFcCA-y4RrNnZ-SvGHs"
"686iBShgxYmnVWDVEKGR-51DmTfNiK7KiwKkqeSgIQ3lc-6ufi+hiUQH38CMUFAr+ooQgVE6OJicinZOoTvZ8iktKG0Hl5o8mdAKGbltmOIFu-gYl9SYPEpHcCOZ4PjMGyqT9e2SIICjz6lDBM7dJm"
"Ic8NjPMihgQO7s2P+nTmi8GpGV+oQC4+Ym1wtiieWEXtdgAAmkDKATlyni11ebfB8cRHbkOpEGAz5WI-Y9Pa0LcQ0FjsDHnUbmKCkxEhirODRUt5DUD+CBA1IIvv0qJxii2BiW5vnQ7U6SLq2IMj7m"
"d14KzF1LezcoKCERhudDNp0d7MzQb9nDgFmKxbK8flqLNSdOSax-+DTxJG3QwXNhSnbg10mumMD-icz8vKgPE4EMLQ4u0oM217mRwZE8+hok0Mv-HsSkhnX0lFnJF9Gr9pTAGj8+jqM2xPsOhl2rau"
"waFpgVkqCrUj0tVys6suChEn3cDD5a8nx1NuaI7DPwqiEG9LH4Lv2YaIZsT6FoWLMcTV0yxWSVbxzY4p7CjM+8hixfLeNrf+NCRg26BAjo1Ik05EVLBOhraPWz4oZCGSsjqfbgStec3o-KAADBEXjq"
"Iu-HxSKZJSdeIGYQyKE3qn8mESzLLzWdVhzPq6viZ+RJ3Pg5ORQ21Vcjf60EsTUxRGi-6erDeiR9KVQ59L0cfbSi0agZ1327gAWzwOU6r0LSjaoLGXf4JOm9x09QjHGy8VIDZ7JP7d4PmkgMaH0M0m"
"afJHAoE8v6Xl+X6P1seg3-ybuf8mmPK9OsOOXZ8nBclxTqGvfxoUEzWRDjC+fLxdtD8lWSL+PDk168K5WeCzXwip+LaZ6PmRDotYgVbyS+0xc2lYMr-+Lkehwapdl03hm-i9PRxOFBzZa3-Pjjfft7"
"XPMGZ9Hp7bxnn+iefU2zVz+MrpAQ-d1sL1SoU21P--+mdlX27q58nNL+T9nbyS+do-LHz4t3nmR7RcuPIUFXfDm8iI78O+BwWNvYCt0b-1QqcXDzbbO7nS4QCuu14UN1jLiOgTRMfGfNTH+fVQns9c"
"yPCiZ8lKAcp4MhjAzv1oMPdX2ZJMouHuN5OPyHMeKR9GtxdlWL55RHyUeOHBeYJkRuPZpKbLHWqNQrftyeDn0P5KRY-57ZduoTUvYSeoWBTs+nKT-F0HiC42CEFxSyjsjtAGrM0+VtwR5Jr3HLVkZc"
"6hg-BNKVfGVu9qT0YLPv---4ABo-h3r+T1xgmNWVd16zG5COijZiqH3KshL--VH0IMB+GvN0xbe7i4T3Ms9O+mt4tuJMr3Y-ILwnVaAVUvQ-q1mcmWHzDLoI1m-n1+Lv+Pd7O02cX2vXctCL8Si5jo"
"KiefpUOfos-t9uZT8G6DJxAKvGMCuB8c2sxhZE1OqFw90B9OnzEzNNIBfJEF3au2a-6cI-io7qfxxYRpljPTJSFY+cQtCyv8LkyebG+uYO7dhidG8sBhdYUmqJBotsK8XkK2ZqDazMswOBnECceND6"
"vYwcUyC7WbfiVRmlLdc3Z-4OTGUu7AHLxun0f--zeXsETbIcIq-KG7o4P--+AAUDGzItyFOG6DrBP-sq1s492NVRpgrq2zY3E4OiCXQ6tURTIZX5Eikota7HMOt+DLq4yFXsAWVa-RuvA6uT1Y-x+Y"
"SYL4T7TbYsL6dpAXiv-ZwIUqyvi7aE+-kuVR6GrpULExXBgiwMa1No6KlP8895caJGO4Zgx2mxf-0+b-5Ycb25M700dHoerIxz1cq6FkhoxOAEigL-DGaxXKNbHTkGwLMLF16XOu3+sdfHRc5dEo1W"
"jIjmN4q607KIWZfPdSZyVj4OBFVTlQ0m4OWB+jTwWR83SWOa-v8W0XQvCnXxHODYT+zmBdJWZYnTJ1D-jQQYC6E6CbBqEQM9TP0E7lbK3+ljazXVmymOfSE9bia56rp7ouUF-6szg5kaj0mkA5u8zP"
"C8+D--5+PVMcIP6DL3-mth53q5FKN4JeCdWrOwvFrPEB8fVN8mgvextC9TzY5DE7xwyWTGPbY1b8iJFz5ii48tlD-z9PuxIfwRWFW4vV+CMtOS1NNhVgyl9dGDUR7eJYnzn4HlnhBa1uYUDK7EPPzn"
"sc+JhGCcWHj3ZUF2LwAokqtSjeabn0f8WDtqGJZxQx5UG9bP6IPyef--7cBePhOmpR+Xgk2Lk9F5ohpIfg7jvqPrUmHeEXj6sKpuC+3TFk7Az-PQt0m8gSXis3LuRTbGxf-wU7XmEf-++mxjMnN6mE"
"-8zPyKwPqJSLDjp8XQsVj176k-fnqkycgSh7VuQxaHig5vGl3oEgpBiOtnScEOp43mWiJC8MJYIXElVwR1+VLybFTE0bUq3QQyJSjgSxsWZB-GzMGidZMsoLr0JKtqENYzQ2JkoKFlfoQsWKHa1pSQ"
"pgA2+IIIooEJLNQ6RkIT2hCZjAsBOtuhKAKMEFbs2sYqAuAjZuho4f0KnrQCYJUGwyqGQlXbeBJqREmUIIQSJVLV+T0IMO2+dTC6q8LxTI68MYBnQwC4LGJEca+RWw6-epYMudS0ZwCPgYAE5tVY50"
"EsSYKP08OklBX92GaGycX96TKf+x6OPTJltIUOo3FzwIuOb0P9qV1L5GNDLUKTGnUxdosrTcP7uDBAa9yP7+DMLIvH5tK7FAHiQUeO3pM0Xhvlas5CjA7E1c1R4wYAqwrYeXNpsTg27QTu2oBfEowm"
"NvpNNEr49OsNIDXEhZ9BG6U5NVK5XPa1EeApokMboTJANuT66pKIJiNWWqoirGH07-L4RUcbQzYgblRPlYv7k2yEVg5DMDQoY8vLgrPbtX5kuWFkglHN9rUxsh8WsIi6RKVbChqbWD0o+YC1An7dna"
"OMMSvZt6vJtXN2KqGi+HdScfYhos2lViLmDOmXY--BqmyNmpjQ4L9X2tGmqKGWxKk0FMZFgKpZf8iVwZQYYVK3Jb9jEuhrRoDO1uHZvXuBZB+1YhhytPo6PgQ8oiba2SDT4wgmlPwdGlLsSsqso7AE"
"4CKZW-psGsND-t4nnVQXHopZacWnq3nNvPyNTP1Ywo3Qf2r+NIBL+AdW8NGtJVMZGNKUkz+FEnsZJlSBzIEjw+A0s4UkV0ODg+JHjWzDPkr4SYt-iSvjRsUKrAErMY5afiVaA29l6UZD6UAOWAgsLn"
"+rdqu7HNI20tQBYacKUgfqS9Y1BFX4ESJimVHqZUq0CG7NhDj3pwt+T0aVthYLH4mbaj5kxZhvnz6na0MbAT-ixFVIdmlnJg1YsKVLv3UbfJ7hZCVWfK-kLGNKzo559Di3x7j5Z4iJKJJeenCl89Lk"
"hwM2csFtf2KZe2z38YUctVy7b6tqGfjofZpv56s7yYhCQ5dE8iIQyjdTkTCdTgY5nAM48m7bsd8uSRmtlSdDEEzuEhzYsPFRuzKcfwNbEjuAvBYYsTAyLOHF1P-59-jH5sAN6CO3ZoRfe0J-i1WYts"
"7j1ypMm3f8fhdPVfxfLAhZXNS0K5jOMIBspVPgm-EwQvB--55qcfCd3Whb8c2XT8NzoYPDspg49UY34-RA3biIKoiYKSCf3+Ge3dF8LGhm2+3Eil6-Fm4NG1Rovx5+VzkQEmZ0MyWLkt55dMfPIXwY"
"eiTL8OAOJc5KJ-NoVCMz9bim4cvmoqs0dOdXX79h-D3Uuendnks+KGdqgWZ8EqecdDzZcpgmx3p7FxTpZdfZrclqKBniypecgFW1j9kEQwCrkU+bjVFJ8xOGKqdErZnbxamM6VsN4YMUgwg3dFPuNu"
"5M0ETBCu1XHaOnR896mxF4PvzVbHgjFOqSOgBQy4Uzxx1K703---AAKTIUhmRdNMtmLg9mvwyeZj656tvVvmrwc01+dDRUpCPOrTfpwwuDzwfE0jFKvPrYtGzps2cPjQqrC7LnYPHa34lcmqjpw5sn"
"Pn5L70Hbs0wKA2qQocEhvszpGZ0KrtUTpn5gSbMqWRbKA4sVr17t3bEr9HYOwy93g7o1RNYXFTWFJOzpo8KJ79+nkl7Ir44CsePmCDYHKdwyWleiHIF7-UlNLwlgXUa7cjQYCekJi9yjiwWSYxku28"
"ZGFR9lXg+3RBrV9A6iZk+f1umWJZXh4dDXSoHKjdhdGzeuVQ-8bFMb---jhg5B8M0NOq7VyZqIfAw7+6UJx2WihsVouJ0DV7UsGdMZ-TgG3ro-hZ0ODj8mC2Vo2wo-p9qhdmKt1qU4k72ZkFbdQ9F+"
"qfBZbsulbdk9OQ9BmNIXKePHaSyvmeG+ULX+6CqzHrCHFthIU9jR7sfvqrd+2RjtW1MFyoawXqlnlxWuos-QA+zXCwxW27oOM6DFzAWYXSYyXVgpqkxFtgYiDCOqyZtJR7CIpVdxSn6lGjgin0iDz9"
"wCRMdHX-Lzf--8AA0VQfNzEGgMXr7RLkq2LDHtZID00l7gOTFrjC4+FfqM8eAFBGlwB0jSU-SLdAqcPaNwODw04TekaMutHNUGrx9vKV9OZBzCbvjPBm82AKA1d2f-92Bi70bRTVijIxz1vwbAtjVO"
"zSA8Eexg3UDcH044B1biyoxd4FsSwtO--bhhshBcuRogHTAYHNLhHadSN-Fxf-+aQ3lpLEwM3B74YuPFqckY5azK92lmzh-k7BWTaiwPZQevamHmJRDvKT5MGZZPW1oNXTLBshG8mjjVAp0xbKfmcd"
"dKXTnkEYwzsZE+BXB7bd2j075ODKZf3q-H8kJaICvLN3rM1WQTK8B+zQkCX5Ttu9QeD6rI9eYKXTMwZ0ckeXvngZ8DmgwsH--VvqAIfy+2p1uT9EF--f3b9BP2uRJUDf8l2NMo5--5sfZkUc0lVut9"
"-LCVdlRVcmnjkwJoZy+HcOzdsXZl4BhiysSTkpMDYX--D8FglRX9Vazk1IFFJk9YiSch-6sfikE+OXIpz7d58099PB05UhSKL-7p2bAQ4tLSrnr3Pyyo2ZlP8KckhrCf56MgGTDwD4X9thPPaO4Ojw"
"3gYVrxZHZb8Pb+Hg5oFQzWCdeZBCjv4dHbfkwgZeIBeUd9Xg30JHwcxSNpDlSp9jA7ALqkgvrCfj6OpE6QXw6YtepkkYKDDiNhOvx3Z1V7gmH8P+iaKmZ--+uAtH-9-X-o88j-D+DZvDZOl2DpKOqc"
"aQPt--3X-j5nLQiYbcz+zfkNwpmmPZg64azipZJYLHF2cXDsyLM2Vn3AMmbYGyP--oxQZOnx-NWzbYUwMcZUXkojQP-jyc20T6uvQZZzyX6FUEGXrmgsTmf-mzZ7MX7fA0pL1GN+iABIoYulHhrTCf"
"78ViLmxJjDHlwK-jlLMU6ZDGI9k2WVc0b-rz+Dk0CtojPWkjIJx+EHLLviAuxziRdPo-n-JO2PX2IKPO6ooE+IH2F-io0q-bt-Zw8IXmD-flmN4OWFqjR58U0b-0dnZK13M3J5sv2cc6ZR-kusZi5X"
"3J5b+3ysKwQU8Juw5Yxn1NGwLyP1ZpHixIEpGg2XwbNIEkitOEbxsa5BYYOiUhHSa1t1OnixQ+PMJQwqhhSzGc-zr9hjxb3DqjNTi6BaJpyxJSVHvPQoaWIiMGOcox61pCyFrHxqGjDI3EWJ-8edg2"
"AK5lpZuDMk6sMYlFVmiaVY5YDvRpxnTCKChwbdUDn0gM4NgXgwzAcqzBn0qvGlMXB0geCANaUaphp8qyH08VP1qKVPKDCYbd8zpQUB1tkUs8Q-PzESOZUju1PQzvFn-i3IlFREqORbIRoltWhDqcBJ"
"s+latY6ha4M74lE3xZG5Q-zLBYECiBlB-2-CZwH3cpBOfqluAnP47UWafdovI19jgR0oXOsZoQah9Nw8KLm0eeQUabfy1x4lTzaNiyHQA5H-T448FlGRTXw1+NgmmlBAR4SwM-JBG76pwEGb8kAsNE"
"3bbcnXFmOVjsMNMQYOCLPsySNCSQTlD16xIsOLaoz6vCfr8bU6C5MbPnBs4FjnStd8Z-0+EHTGIAiiAyasfhUsNU22dilU5sCfSHm7-ETDKg0s2Jkdl+JkzEvASRxS5nujCQ637P-jrZqdRmCaFZk8"
"Mx-x3qEHH4UOPp08wwyXM0ZWwSqciiPUV-xdVkirV61REfPzcY5+TdCvy7ARMQWza8J9KPJrWx1VacvBUky77q57r8VNmIq9ARFQvoIAb3--+AAc7onzydXlmT3RaVVnBRMl8Oh1auXilLeLFMjhSY"
"McNdIbBvlwoAuJ3HSJhu-wTclc2HHKWZUb0IE-EuCR1Sk326Uvn+k5aTUBbUEo2GtrLnkwg8-nJ66hqUUCLJhE4U6Dlt2XckyvLBNLMs9WFmhBuwzQpXTCgQzlsBA2bYqd1c+at8P--8mE-FjQ68Ia"
"rFzYreCF5VG6Kvg68V98RFCTCygFMwF1sBX-BEGvXyfEjS6-TjiUm7+TEJxyqiSrsfA5xo8ii9rvS18N1tkk+WefIbrsw7IDZCk0w+yS03jf--4ABl+KqOni+OwrBDgP1AzYk3ZkRUZuKgj5uBWvy7"
"OmUouqJNw6+M9egeZzwKyHz9vk6cBuyiRgCZjOxEQmYlyHXomHq2m9vetGB1D3ZJwJFLS2RLMRQ7el44Uckcp8Yk7CznZ5MtXHcZXIQ4SS-g4D+QB45ObFwtMqMKzQzEIMmNKqwYssr+H--DhBsOSQ"
"zhU36ubB6LPe0c9UgvltjKxizq6lwBZ0l96c7--0EApj5nIjorc-THlDR8MZl3ShR8RazidpJU3w8hsCS5zY4YcF8mHPSycks+K4fGcu0Dd-WeK2P--wbLorF3LsT4eRUmGWZ1KnFwOCSnnjx+mrMn"
"xYPlw5lMkinPfpCAZHGeJcQ+-gr5LTclYqxDQdxKhs7nRtfHzwzx8g2CDgBCxgm55ckKdpd0o3GCT0in6Kq7g7cuAYxsK3SeqffHr4IpYpmHzzJdzeMIq6eYwdGJDYkA0H3ZwJMuvgcfm2CG2ZZTxs"
"UoaA6+h42nAquVaZiFUYhJ1zWXUxfDt6SH9+Fj8BMnerRIKqc+CcrL---wACpZe74QBc3LXmf9WGyL896jhSxdtYvTp2F+HIMr8OX4Ne5xYb2PwjYvU5VnE---juu75ovzag6SjQafFBlE4vW0ujN2"
"VtvwW5EmQr7Jsg-H8OPplRhWLH69xTEL6-QTzYQ8-VpBVrwnEEdscKZ4ZTAVQTgReH-2x3m3HC1WraFC5TjZ87Ni-zw4+m6BQiHY5zJWmyuTirZIqVGtPyNpPt8oDqWOTaEsYCNs5IaxyoO2nEiRZn"
"4+ziJhD81k+LmRx75mawPbml583aoxLZBvo9HT1obf9ttW09mjed-q6uDrSdjhaqbSPnxm4rln--6+jj0o5p5de5+fmimERIKM3NprIdsQ1Wz1Ao-iywOXxsNQrJcVv0ZAND---AAMT7L+fXT80k3F"
"ylIq2KQWLHDy-813TEP8epUnrn7M02FbdJyzLSClr--2yMeId5feub9KeXPpNWMAfYmFzM6lPTnHBA2CF+3I9qeDKfs7OKDctZoNFiGturzZtgK4kaacOkKRJHo3sPFiutNiGh8Px8mwlPneWPSyT4"
"z861qS-5ZDg7hv1b8hbqGbc+Ue87M2wBZQ4C-o126Wmvw1UWeTTQoofHlrF7ez-okxf5PXvnRdXmYYahm7Alvm0--9USzajvvn2aHxeDAwl5EtZMCTOcKSNNHTcs4OD5eXCE2aXnxBMWzEHxP--zYZ"
"glefr2Nnfo7VufplWs2G4P-6bPLwMv8PAQkmu6+ymBjpkYJA73Ee6ctZ6X7OMxivzX-PlMWKQ-AVESnEeGjSHVf2HheGCpZLQDPjoQGtbwb8Nmrm7oiefUgSm49GaLOJknBYdLTTwTyBDLYnn+vZWw"
"I9ybU5Ge3ezZjnAPqp7gEM--zZ9QDmAfo19RVSPGzzm5K3V1-k4OLU3ZfD1Y5teSR4bP-88duF06jY2Un4+fu37UW0paUkLJ2BBGLR-hRd+4xKIkGh4ThYtZByzSDAK3q8UJ9DGiX48KQEzq9KQCHD"
"kJLlE0GucA5z8COHYMXZ4HNS5UhcBCL87TJmRCR-4UVarleDlhQylYuDOJ0cqtMUL4e2ki3sYGodWOncQK3XCUh0u-BBluGMFiL9bYrZsLyaWUBg-DizrtaLBNZkAyPWHLu3J8JA4NGjMSyaMmyk2G"
"DJhilECkaSVClkZMjGU4ub4PxZ4W2LR56oanEyliitp16piCFCi9HBoJgcnJybgCKdgZ8L1qkPgT3nw9ukHmWbvEoPbkVcqF-wbV1V-dZC-t+o5jT6IN0-iRHGUuD21THSKzyPuZH0cLLzUiMaXGpy"
"stoE42qhnWQmOnlLeEI5djt9EAqN1m4ksxiTjHJZRW4l08vHwPcOJ6CDvaXT3dugbeP4lEHmsgODUm+sEduc11VRW+hxmWYeO2kzzcKR0mtj+Ag9gpAOxL6jj8eDuezeTabeKacYScpCNHMpDEBRjU"
"2O81HYJTwU3wrAzsAE2jmLUdN4fg4ksQS8VEWmo7odnhDTVbOcw3WGd7mKXC36SMcPebTke6tsPgNwh7ITY-kMNwdVHZ+jurZHMFLsGR4JCOEFcBVYoq2kPta6GF5gtTNti0rNxBJvMSZxu7yFgus3"
"trMgm-c5WaI8XiY2WnlpIUUmFLm0RTpZZQhKlMUlUE964TqQxbZVT86EtSzOq+E6FMS9i1SQqVEk8LHRaUPV-alsDIEJWlp1LUlJlrK5bKeNGhC8aZ1NOiNJ3pb4EQIdChO6h2l0yau18THxJPC1LF"
"sUlcL0IYqqVaWzIRDnVOpV5kMkdv290L0ofIZZ2LbGhLzxqQ3C5KYzoQdUEClqWpqEohUtUsTP5IF6FTKc+b8iDzqdPDcic9sCTqU1K0uRKIlPgjfUpdNaWJStKkvwamRIOdMEFC5vkOxil+g+yJR0"
"rVElSY4DnhYiZLY+w7E-0KghS86nKcxakqYdSlLU2r6D1nZoZYmBCZJlQKd2padth1a5X+CON1P8UEbYoVImcpblrUyaBJ1nrmYiKM6Ysx6knxHO2Fvxfm8cEikwQjchrIqDqiREk8XUtTLEHOhMMK"
"WJcdyWJgS49EMP3vi1rnO+KX2nRUl8k1Z5lXQqUlLkOiWH--+FMz4";

// ------------------------------------------------------------------------------------------------
//  The network of strong mode (format: Big::readNetwork), written by tools/embed.py
// ------------------------------------------------------------------------------------------------
extern const char CHESSICAL_STRONG_NETWORK[] =
"";
#endif
