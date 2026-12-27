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
    X(DeltaNew, 150) X(FutSoft, 1) X(Smp, 0) X(Hindsight, 1) X(AlphaDepth, 1) X(TTCutNode, 1) X(Delta, 30) X(QSee, 0) X(Window, 14) \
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
            u32 keyPawns = 0, keyMinor = 0, keyWhite = 0, keyBlack = 0;     // see keysOf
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
    //What the histories and corrections know a position by: numbers made from its pawns, its minor pieces and kings, and all
    //pieces but pawns of one side. A 64 x 64 bit product with both halves folded together mixes two bitboards well
    struct Keys { u32 pawns, minor, white, black; };
    static inline u64 mixed(u64 a, u64 b) { const unsigned __int128 p = (unsigned __int128)a * b; return (u64)p ^ (u64)(p >> 64); }
    static inline Keys keysOf(const Board& b)
    {
        const u64 w = b.White, k = b.Black;
        const u64 whiteMinor = mixed((b.Knights & w) ^ 0x9E3779B97F4A7C15ULL, (b.Bishops & w) ^ 0xD6E8FEB86659FD93ULL) ^ std::rotl(0xA0761D6478BD642FULL, LSB(b.Kings & w));
        const u64 blackMinor = mixed((b.Knights & k) ^ 0xE7037ED1A0B428DBULL, (b.Bishops & k) ^ 0x8EBC6AF09C88C6E3ULL) ^ std::rotl(0x589965CC75374CC3ULL, LSB(b.Kings & k));
        const u64 whiteMajor = mixed((b.Rooks & w) ^ 0x1D8E4E27C47D124FULL, (b.Queens & w) ^ 0xEB44ACCAB455D165ULL), blackMajor = mixed((b.Rooks & k) ^ 0xAAAAAAAAF7A5B3C1ULL, (b.Queens & k) ^ 0x94D049BB133111EBULL);
        return { (u32)(mixed((b.Pawns & w) ^ 0xBF58476D1CE4E5B9ULL, (b.Pawns & k) ^ 0xC2B2AE3D27D4EB4FULL) >> 50), (u32)((whiteMinor ^ blackMinor) >> 50), (u32)((whiteMinor ^ whiteMajor) >> 50), (u32)((blackMinor ^ blackMajor) >> 50) };
    }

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
    //has to come before anything that is learned or looked up at that ply
    inline void setKeys(int ply) { const Keys k = keysOf(positions[ply]); Strong::Ply& p = strongState->ply[ply]; p.keyPawns = k.pawns; p.keyMinor = k.minor; p.keyWhite = k.white; p.keyBlack = k.black; }

    int strongCorrection(int ply) const
    {
        const Strong& S = *strongState;
        const Board& b = positions[ply];
        const int us = b.SideToMove == WHITE ? 0 : 1;
        const Strong::Ply& p = S.ply[ply];
        int c = S.corrPawn[us][p.keyPawns] * Tune::S_CorrPawn + (S.corrPieces[us][0][p.keyWhite] + S.corrPieces[us][1][p.keyBlack]) * Tune::S_CorrPieces + S.corrMinor[us][p.keyMinor] * Tune::S_CorrMinor;
        if (ply > 1) c += S.corrCont[S.ply[ply - 2].cont][S.ply[ply - 1].cont == Strong::NO_PIECE ? 0 : S.ply[ply - 1].cont] * Tune::S_CorrCont;
        return c / 1024;
    }
    void learnCorrection(int ply, int bonus)
    {
        Strong& S = *strongState;
        const Board& b = positions[ply];
        const int us = b.SideToMove == WHITE ? 0 : 1;
        bonus = std::clamp(bonus, -Strong::CORR_MAX / 4, Strong::CORR_MAX / 4);
        const Strong::Ply& p = S.ply[ply];
        learn(S.corrPawn[us][p.keyPawns], bonus, Strong::CORR_MAX);
        learn(S.corrPieces[us][0][p.keyWhite], bonus, Strong::CORR_MAX);
        learn(S.corrPieces[us][1][p.keyBlack], bonus, Strong::CORR_MAX);
        learn(S.corrMinor[us][p.keyMinor], bonus, Strong::CORR_MAX);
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
    //the rows of the histories that the quiet moves of a position are looked up in
    struct Rows
    {
        const int16_t (*quiet)[64 * 64], *pawns, *cont1, *cont2, *cont4; u64 threats;
        inline int score(const Move& m) const
        {
            const int pt = pieceTo(m);
            return (quiet[(int)((threats >> m.from) & 1) * 2 + (int)((threats >> m.to) & 1)][m.from * 64 + m.to] * Tune::S_HistMain + pawns[pt] * Tune::S_PawnHist +
                    cont1[pt] * Tune::S_HistCont1 + cont2[pt] * Tune::S_HistCont2 + cont4[pt] * Tune::S_HistCont4) / 64;
        }
    };
    inline Rows rowsOf(int ply) const
    {
        static const int16_t nothing[768] = {};
        const Strong& S = *strongState;
        return { S.quiet[positions[ply].SideToMove == WHITE ? 0 : 1], S.pawns[S.ply[ply].keyPawns % Strong::PAWN_SIZE], ply > 0 ? S.cont[S.ply[ply - 1].cont] : nothing,
                 ply > 1 ? S.cont[S.ply[ply - 2].cont] : nothing, ply > 3 ? S.cont[S.ply[ply - 4].cont] : nothing, S.ply[ply].threats };
    }
    void learnQuiet(int ply, const Move& m, int bonus)
    {
        Strong& S = *strongState;
        const int pt = pieceTo(m);
        learn(S.quiet[positions[ply].SideToMove == WHITE ? 0 : 1][threatIndex(ply, m)][m.from * 64 + m.to], bonus, Strong::HIST_MAX);
        learn(S.pawns[S.ply[ply].keyPawns % Strong::PAWN_SIZE][pt], bonus, Strong::HIST_MAX);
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
                setKeys(ply);
                const Rows rows = rowsOf(ply);
                for (int i = q; i < gen.next; i++) scores[i] = rows.score(moves[i]);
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
            setKeys(ply);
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

            //Captures that can't matter are left out in two steps. First those of pieces that can't lift the evaluation to alpha, even
            //with a margin. Then, once a capture is played, the position after it is judged before anything else is done: the
            //opponent can stand pat there, so a capture that leads to an evaluation <= alpha changes nothing.
            //(What the captures left out could have reached isn't counted in the score: that was 15 Elo weaker)
            const u64 enemy = current.SideToMove == WHITE ? current.Black : current.White;
            const int need = alpha - stand - Tune::S_DeltaNew;
            Board::CheckInfo ci;
            current.checkInfo(ci);
            u64 victims = enemy;
            for (int t = P::Pawn >> 2; t <= P::Queen >> 2; t++) if (MostGain[t] <= need) victims &= ~current.BB[t + 1];
            victims |= ci.discovered ? enemy : enemy & (ci.checkSquares[P::Pawn >> 2] | ci.checkSquares[P::Knight >> 2] | ci.checkSquares[P::Bishop >> 2] | ci.checkSquares[P::Rook >> 2]);
            const int first = gen.collectCaptures(current, victims, victims), end = gen.next;
            scoreCaptures(first, end);
            const u64 testMask = first < end ? current.legalityTestMask() : 0;
            for (int i = first; i < end; i++)
            {
                pickBest(i, end);
                const Move m = moves[i];
                if (m.flags >= P::KnightPromotion && (m.flags & 0xE0) != 160) continue;
                if (!seeAtLeast(current, m, Tune::S_QSee)) continue;
                if (!nxt.playSearch(current, m, Board::needsTest(m, testMask), true)) continue;
                nxt.Safe = Board::givesNoCheck(m, ci);
                if (nxt.Safe)
                {
                    const int theirs = strongRaw(ply + 1);
                    if (correction + Tune::S_Delta - theirs <= alpha) continue;
                    strongState->ply[ply + 1].judged = theirs;
                }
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
            if (tt.score >= beta && !bm.isNull() && bm.isQuiet() && Tune::S_TTHist) { findThreats(current, here); setKeys(ply); learnQuiet(ply, bm, bonusFor(d) * Tune::S_TTHist / 100); }
            return tt.score;
        }
        setKeys(ply);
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
                TT::prefetch(current.ZobristHash ^ ZobristSide ^ (current.EnPassant ? ZobristFlags[LSB(current.EnPassant)] : 0));
                if (!Big::ready) needNet(ply); else if (!current.BigReady) computeBig(ply);
                nxt = current;
                nxt.SideToMove = -current.SideToMove;
                nxt.ZobristHash ^= ZobristSide;
                if (nxt.EnPassant) { nxt.ZobristHash ^= ZobristFlags[LSB(nxt.EnPassant)]; nxt.EnPassant = 0; }
                nxt.Last = Move(); nxt.Safe = true;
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
        const Rows rows = rowsOf(ply);
        int best = -Ev::CheckmateScore, count = 0, triedQuiets = 0, triedCaptures = 0;
        Move bestMove, quietsTried[64], capturesTried[32];
        const int firstMove = gen.next;
        int next = firstMove, end = firstMove, badFirst = 0, bad = 0;
        enum { Hash, GenCaptures, GoodCaptures, GenQuiets, QuietMoves, Bad, Done } stage = bm.isNull() ? GenCaptures : Hash;
        bool skipQuiets = false, picked = false;            // picked: the best of the remaining moves is already in front
        u64 requested = bm.isNull() ? 0 : current.hashAfter(bm);     // the position whose table entry is on its way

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
                scoreStrongQuiets(rows, here, next, end, ci, counterMove);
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
            const int history = quiet ? rows.score(m) : captureHistory(m);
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
            //its table entry was only just requested: meanwhile the neurons, which are needed for most positions sooner or later
            if (Big::ready && nxt.ZobristHash != requested) computeBig(ply + 1);
            //the table's entry for the next move: requested now, it is there when that move's turn comes
            if (next < end && (stage == GoodCaptures || (stage == QuietMoves && !skipQuiets) || stage == Bad)) { if (stage != Bad) { pickBest(next, end); picked = true; } requested = current.hashAfter(moves[next]); TT::prefetch(requested); }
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

    void scoreStrongQuiets(const Rows& rows, const Strong::Ply& here, int first, int end, const Board::CheckInfo& ci, const Move& counterMove)
    {
        for (int i = first; i < end; i++)
        {
            const Move& q = moves[i];
            const int type = (q.flags & P::TypeMask) >> 2;
            int s = rows.score(q);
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
"jAEkAQBAEAQBAEAQCNG4jSbJEdxDG4QBTGkcRwGkSA9CcRxDFgWRPEgJgiDYQBIEkRg8CUKBAEAOhBEUVwsB0RA-CIKhWFkIxAEAQBAEAQBAEAjzJMM7UTGabhTH4gFISTUgpSPlCSD0iJMTCmVKqS"
"0PooRCkFJqTUlIqRigVDyKUWItRYi1Bx6oMQmh5DyGkJnyb56IAQEf6Cz6PAyzdPM8zwPs4TKPdAJ7GYch1oEQeiRISRUZo6SAkBEiJ0lpHTCltLSTUdI4RulFLSX0oJCR2jFGaQkmpKSEjRGyN0jp"
"DR+j5IiRUeJBSGj5GKMkfJIR8iFGiG0TojQ4jNEi01qrbXIuFby1lvq+V0stZ6zVoLBWIp9Viq1fK9V4rlVCi1IqYU8qBTan1Kp6UGoJPyfFDKMT0m1Qiek8J+T6pBOaWk8p9TsnhQCgkuppT8oJRa"
"jVAp-TO4wchOU3L7l1zu5VckORnHTlFya5VcwuSXKzk5yk5TcqOXXM7nRzW5MciuSXJ7lRyu5XcuOPHGrjxxq44ciORnIbjVx843ccOOnIDkpyE4ycbOPHGzjhyE4-cduKXEbiRxY4gcQOKnEBGEWO"
"AeCgQRRjQJIkC4MIkiuJghhSFoShCCAPAwBQHQzFMdSHGcQRNHsZyZNU0S1IUlwnDMoTLNEqQ5DMQAUDsnydDUHhIDQRAFH8OwxFIZJIAgCAIAgCAIAgJrUCmFISSUyqDTSi1FaET7PxBSKUSl2VRO"
"EMQxKlOWZGEQOw2jaOhBkIQJCDcOw5jcPY9k2ShHkcRREEURogCAIAgCAIAgCAgRGCU0mJBSYihAaM0mJOSullJqUEXJES4nNOScU5pZSClNOaf1HKPT8nRKiVU7qGUAoJQidUqpITSnpQyhU8ppSY"
"kVK6a03pvTQlVISNkWJYS4lxLCLUdqLUgoRSaj1CqQUOnhTamVHKMU0p1PKi1PKlU8qBUSn1EqLVCqNWqtFQqeUYolT6p1VqqVOp9RKh1QKmVWqxUanlCKEUYpJSSkFIKIUGotRicFDqITeohRLUrU"
"bUDUbUjT7UTUTTrVTU7UrUrUrU7TLUTUTUDULUDTbTrTrULVjUjUjUbUTUrTbULVTUbUTUjUTUrTzTDULUrUrUjUbTbSzSbTDTLTrTjSzSjSLQjSrTbTTTDTTSrQb4DfAr4WfFT4wfAr3w96vfb4bf"
"ID5KfJr41fDD3o+BnxK+QnyQ+Q3yA+FHvt8GPh18XvkB8hPip8MPgB7ofCj4NfEj4gfBb4Ee8XtN7fe+nvN7ze83td7Gernrd63exXsV61eqXqN6weoHqF6VepXp96VerQ7geBoAASB4DjCAAeB0FA"
"aCIJQJBYLAwCsLA1DMIwACEJglCgKglAgDYHBYGwbBkCgKhaBATB0HQTAQFYSgWBAQBAAAIhaG4ZiCG4nh+IIqnglsV0Buonztz3CIrbbjfBgB4Wep45XugQkya84S59sMecg4V35i28LcJb9D6PG8"
"8JbPry5ZT26vsnC+3V023jtNddt+owE5L1lw5MWOAb5ZkG1uGFd5ZaU4T5XscNZR4aXtDZn36tbDgQCFaZ4dXypDj0p26SwtcWZkTHbllfjjr2O3bhHpTLHTigKvC689UzHoO-XPDfjzKO3IsMOKnw"
"4uWYYXfHoOzpBdYRSWVUtxR0AbRNZWqauOGJdctbJVgFMuENY00Rgcaaqqiiy4gVvSu5wjxIXdSG2cFUT6kUFqJPc8amulO4iZnusKKWC5zH0QFqUQgJ47aHUSCccLX1VQS0lRUEk1i3xlbNXCaBUL"
"ALQ2yOQ6SCZRFVQ+5VtMdw4aExIjehwAEaBtAmWDkXW1QI3xkdZSi1MxqalGojpotfKSBDpVFkKy25bXwR0ufNMcxWyIAYyhuRHSc0lTlzBe3Pjl1ljFQhQNU2nlxdobvrLsvNdITw4baa8s35pxHh"
"yjjLTCGgcmhBuG8onfLkPUOKzwDIJrTLRd9h36a47QlyiXHtcY7zxwqq5XYtdssJTwrrw7K-HqpZctYmolHXsow69K4mPFcY41yyvzjPXpE+u+S9abdOFMpdQ48U4Uzrey6wHrMMWYOdQ6ly1LlCJc"
"+kzNa5134NrzeWWWWWUsN56MeW98uRbKdQuXAceel4sTtvoFodExtLTdwpjgRHgfAyrJ3vfRMtYvrtu8cM8adt8t+cK572l046oo65LXM7XGq6JbnlwvCvSoZRz2fddOe081kFY4ovQSgGYT04Uyw3"
"wjzTbO-E04vbloAS6BxXHfoWa9S58elefTlnXqRtnwmoajy5zymcemkKQUK2yvwwHmGnMs1XefDRNZo-Oa9OLnz0479LEo725ZnZOe3Aq533DmdsGhxzifXFd0rx7Z0rDbYuer5162HmW9+ZvvjUuy"
"3CG+0m6aS2viddONGPGBJmRcOjrhpz3cn1HnLhThlXpbjTppylppw7PnxvHm7tblv1ONNh11hSfI68Zx6Yzbp0whXANIcErTKGzbTA34YsHMw1HPthrTaC9sDVAJU6YhyKHaotpvfPPfVeMeiiuc9g"
"4bddqb1w0z5tzZu3Q7359MsNeXDDA+lIPx1kynwd8TtQnfTOQmOfPeGuD3omqDLXKRSonJJwlLlso8cIb4bBy0zXDfaSb1POfCk+VMuHPPPCG2ZW7Q5J1hbCVtl4Z9g2wnz1thHaB681jx6bdKzC1d"
"RhOkIBjzKb3LS+uwxQuKbY5BpbhzZ5adaKTdstkzlg+bC+2PADgtNuw9LvHWtcdOea6nxjlyy7PTPDll166zftxwmmulze0pinWeO2G0MHHPj0n0OPHPPCzQQjN+VF7ZW44yq3MsI6bHwwnsevUVGO"
"XbDfXSOXPXpzjy05cKw0wzUiM8tQ4cpx6b8eHPlrJnjDn0pXrXMsnw6adOMd+nLfHJMnfPLTrAedseNsgw2gER258YSPLfkEAPtFNdttMW6YX65vjmk3ee-EuXS6r1LLt0S8s3rjxrWx4LmteuESni"
"ubcA4JyfLHnW-O-FeT7HFeGOcNjgEN7Jtu2GnHG2Qzwt15v0wngnW6V45Ha09hZ+fHDHPIOHTFIa8O2B8L6HfLtkm8eWGu1OBcNElW8MNIhbHni7YcOF+Xas+W-XlXmZzHlfkc7Y2w55ZAZY8etp2o"
"FONLYa88eWclrjrHoeF99trBkusukY8X4XC+DYX57C-Qs+tqJtDATsENemA56LrCUsNDTnuMhlZ9p4c+ShO97SvxDnTWj35t049FonaG2qhi+supxpXGq0wz55iluFBbnxdOUeEMwlyiox5pbwwcUT"
"6RSBgUgheh9fS-uhuHSgjIdwgw8-HHenSiZp7HpvGzC6i1wBuYMdFgWHoWAKJChNCIaX--+AAVfQ2qFAOlBEpHeF-r4ayHlOH7rmDJvDyIB4PQIJ---wACnSj2EweYaMM5NFde-BrNUjsClCfJWAhd"
"UEeEttKjUxqxjwNeCTrQEfHmn0f-rv7g7iy2mAGcZ6LIOgKZW---TfA-+2LWNl886F-9QVoSRQEpf8iFKYDLIJTp-wuD+WRmCVG1hW5cRNch7WqJJWj8r-BgEJKSUh9wf8X0lIi0I9xV5wpJGo8O2K"
"pAYWLIjQoEmtPaR0GLhpMsNOT1MEMkihiACIC4QaFGDSKZJ60XZICo8Yp96PvhhiRWpywIWSUFg7ROKmEV8rJ--U-+rLkTZoNFAH5EUpmxIHF+PYK4UapM+KYpAYct4v6UW0BYkZIhKTA-8AKkq9ch"
"bcqCFYsDWQTwmdUDz0mCAfi0iUEKidBgjphC+UEv-9KhA4F6YGn1aYuDSKGJ87HkgJYZxwMMy-jS5LhRKRG1fhQGUFYMQ0WAZzQEYRp9GPfunB4A6--wpK8IOD6LbgpcKECSCAGZUjFatxeE3Q52QA"
"jcUVwOErUY5QfLBZFSAEtxhAQPWyI1gCoGiDjWIHC1RQVFhI2ITJELaW-lC40aWGCBBGPhxEOTNOsKVuxABGiBRDJ+Yjw5fHJkS84GNEB02nDN8IKSHP-NhpZU5Flz7GWHJXoRVRB4pytHMQ8APXJR"
"Jicpjv9mZ0gE0QsdmDjTWDhCLqJNrJoJMTn--50eAzBEK1IJJogINFcqUngKBG-ASJoVh--71OVRFEaQCYaDwSOfT37QWcVB3SAGdJDEAkEVFFSqj6+PdyFwEGElrTD+-RWRuGAlFWFLIhONJtmZo6"
"dWHqQXQK5AcMLr--7n-5m3UH0RUJbJW6w2ENfuVFmHVfbjDRVsPCM3-rapiYsSAQinogqOAGg5pQgkmCZk4QDQw-DqhoVi3NkcoONGqMykJPCv--wbnLp6lqTiRt-VG7IRMkkplSZFqjyRSe-wa8W5"
"oRJQQXFC0wIO4zo2NMJyBcogatgxoILaL4AVh1VYPqcKiYw0P+RKiUsOKBha4cLAmWZv-gUAht-XhAoMtVrH0m68t9KaBKm-TwZ9uBBJ0SJHbqihe-hY9AKaC0cgeHSKZQI2njTL0UNIxEObDw3+9-"
"-uQNkH4Hx6FijKRIdCvhJkNMoRSMqCEnzQiWKlYU41jQ1Ah-8nIsREg3rDyQXAg309--m+DV2f-96Ojb0WsTBVSSNa+HAzz5arBFYL-xYMcWYDhQ9AKSDTUvo02mPjFCteHun64lJpZsOqpyQbJHBH"
"51JVQeCcCBKUw3SCRo0KKpVBgF-r1J0-8ePIB4Q8Q5cntzUGaiQBCdbzrQhwJ+vhjxr7WAJGGYM6TvQkohV9mSGE--+pZFgYP-jVZl6NO-3Z5iCbLIUOBFhEArWBueAkgXhMOgg5BkmLNv+-xK6lDS"
"SExHIHxiPKxEYqwrVYKUky4w1Emety0uoL7QQcpJvDS8WGE-O1ycSRtAY7z66EQlz2Usg4LEF40oehiAySIYRt1JeZNzEZTiyZ1J--PhrdvIf92QDf-QstyNzcG4OM+JGQbu0bhxI9F-+xFrSBODUB"
"0CAGdBDjscpBxAwAixCd5oABFcfSHxBIgSCL4Usmi4AMinUMSqCmSqIo3Q0IH3InPBgxJaZQGBmNFY-Y5kSPqiwiJOCgn-688IRhhm1RIlQVCTMFhzGARzoRwLPHQY0l-3JZCRm52hOCmBJY+mDMSh"
"LK9GNswwsMaJjM6vDoCD0EERHDowy4NGIY4zBZjzpzQgDTg8NVzf--l40AYxAYngvq4MeCh5sULFmeP35ueEARoSIAxwY+IIw-ZkMCAwY4hUoxyYtpxHqQhZLMEcYDWs84OMW50X8KQnVQKAwyGgeD"
"W4hEBIqCI8gJizQgM-FFBxQsMHFBfGxpxFMq4oYDEiQf-zpAKdT--8GivhRRNhQ4hF3FAhYAhhM0MSii5goKPxpQVl4EAeIRJNfFNnviyb1uLLdiAVFosiICbt+H2pAt+1KHjXGqkaomIpBIsKTMgg"
"8BVlojqxicBVhWB4WgJMJvF6xYEKA92WElRgNe5NBkLYgxjBG0AA3IIQKRnK4cAhV3--pUWNkRxCjRI4fFJBAqcTsRxh6vBsDpICEM18s4BmfrQAz-iQL4ULTVh6sPGUxY5Sw1yQKCmwQUyGA74Q9B"
"jGmJBhg4dwvGQxR6u--Hgy6gCplAgzjFMgGtzpA6VTH1JSEYZooot4El1FQwJKL---gAIRtSIYNKkMoilNGKe1pLdIifAEiOGnmizBs8VD8ttScgaNFGyP4ks+biHjB8KJUqgKCzOQSgyh-2mp6Dpw"
"ciCQCgOcOQAO8CKKm0wTRHtKBjgyLH2CvjFQIhjF2KiQCoI+CkYT1GJRwXLTCcHSvFIHLfklc3iylvKwq9f---AAVJ0QDKASpDkOXK4gkoxs3RkwzEP6pxiw8JF8jAn-99xBRI5Cm2SQkgx-OOnA4V"
"iyNIl4Szkx9yJ---gAFj150l3nDfScJUU0EMMMeLI+M4cS-etbcLu639sw46QAVBkBqNq3xZUacXPMJ5bQlylwirEnFhC+AKZjUp2AuVIeiEILf6Y+pMiA0EWLi2RCujK-MpSZaVe2VjyoxI2UmFYo"
"R4lMiFBCQBt5E9r76pKJ0i8EqAgLe2zB2JWtFautTFLR5QNH-cip1nxrf+CvlCxhSsk88mB-22h94uJY-qyTP--1QkGaPBQS-7jQI1BYGt-wErUDtCoHlx-Q8mEZmSIDogLtMgsYlzAoSELVvYkMLM"
"AHvA9o37tZxSdCJMTiNFJMpvEEwOA0wVahIgQh86J3RwUpG-+PHMEyucdhyxQk7AAkYkaMDkx6hpHi7wczUlFePA-8+WeABBkDGH2UUTigKcWYEwRUr-Ef+zR0yZ8Kog5ciUPqxQSs--61QNi3iNr+"
"QBqAQN1--A-9yQ6o7yJZWGSDaEK2nRFTadvAmzoFZHLgxcCbYSYAeWLRo4gX7LqijIKdmAqSCQnoU+SwqNINjEwJyhKtXZlSEuh4hxQoSA8SGLgI0gOiA8YUYJCFFhlaSSsFehWuFhUEAGWhMknJET"
"kGgHBHyQYb--7sGPVhI0eYDgyJIrhGL9Ncm44gPlAos4CIq3w80LJ+vPKeLdcDOTJ--yGAmoIKliA8hMrSBTgi3hJRV3k7HlTYlz+mz4IAciDc0-JyUqMNj2LF4+hbEx1iE5kDKjRDv--8AArVuSbt"
"gk4McIp84JKHIa5pbderW1Ywa6EYkpAPBJki-p-u7ceFtwtVDjqg8kilQILFuR4T4YX-KkCmWtVfcBkCQVf+WfkwkmogZEaIQqPTZr47POwqEAQuRWWhnqmEArsBj4H--j-jotXA2jBaU-aQadqR9X"
"YCB6P-BW9hCW1RboTLlzwluMpFmoeX-DSCbpf--4ACVdrrLHiJDODQP-kn2nBp2a7Ie---wADBS102JChYsYUGnoMo3INwhxFUNGqAEU-UkQUAgACZ9cVGyLRUsgSYo8QM--p4mZBC70UpT5+qL4CV"
"Ng0o4zToV6QdHjv-JjQI75kImJkw4sAQEBACtERyY52SPCWRjwgpiiEsEPgEAMtAxZOZKM4dS8JgzSwkkiP0Zt-FiYVUUQEWBUGFp2A6JOLP9eWCHiPPumaZGIFuE3-y9qeHmYlnAoBwRuDoHSiJFi"
"gQIOMQhB46sTy5g8AJmAUj--jXkbs8SLbkSRQU7GZl6CQFzzjLpm0wQc---SkCy0WJG+3-wkqBkoW0DDQ70TPfjv-8XUnVKwYv9CEJnC4wr--QsdRjyRT--39aMLGf-14QqVTMBBNivHBCwmUu6xSq"
"qYGBOrjrK0i0Zce0QpSkoCR-nU507oEQ8hCt60aJRoyiRGRiBH-ezPFpYE6jWmlYFUOqwd2GRoweBjRqIWdSUqIGWIIIc+JMIYGdFJADPvTA8cXgxQMd3aM2NXoe3PIUhB1ApRJcSSfNnQgEDVG3C0"
"4DdGHZD-8innbEKujQDA1MugKvERCqpVjIZh0pUMSkxf-+PfQbcT84fDssnaGEcCU1pyaWh44afgd1GQKVkBvrYxMLRpxsCQnhxCnBUbb--i5au5ckACk6RgQ8mrmDBwd--37i+Q-fmw4ZoBADRjsI"
"hFCxJH-wpUWmBI0RgaIB-2O-p0jIyozUMARCksFghReKepHogmsEi0KKFR38IBdXIUeNBHSCginKxIT4sa0JBSC8qHgA3yYpno48V48WSDTo4kD-xZb1RY4S7VtVz0yLWIKIX--7NEXPkIAiyIIf-S"
"nPlyLMa7kxhwUkJunloPoxIwaeIRgUcBMXIV2IYpACACoDi0pZWEKHCCEmBvg57GmFBJEQDvUAoGw1B8A8HCwZvQ-8yaADRVDhy5MQYFhGKlAoakFf-KzVJGo4tgAOFRbAsnCdCeFEaJRLCSqWsKBo"
"geYXFqvwYBtoicIOWq0Ybiyv--8ABF2GAbo1iif++0uPrDCNFDDXhA--hz4qRJRjO3cej4X--+AAfXOeOQ2LIhq+Y8bWGMIaGYKl2ZDRMqAR692EQLZA13dH5u7Ar9jwTgbAF6rAQWb85Xz0Dvy4RQ"
"HpiUQDRGJLJxcE0JosE780jBNro1HFcZalf-f3sAiQRwgttskZuAsmrOYx9JbSaNtoB7jkr1nhLtT--4sLu3Vokwp3B--GPCpc4kldpV2WdGhOhGdGgOOT--FEUnIVAB6zBP-FpJpiOWejbMiEPJfh"
"tQGegKqFIc8oRRpmckf8rCgu--5IDGIsqDhB1B58IsKBUCn2oPUekCIyhBTISNY0uIQIKr---gAHnrMOjb1hRYKgsMxewh5swaHCmFVEX1xVhShAe6au8kcDXVxP4n7KrtMcffzKEK+YMHnZRZTBn5"
"UIkz9+oZAtgOAHmCkkhhCDmXmBB54NRooYqlK-6xHCKWOgrVHSQ0yw9NsFAH1lLjC+eMTfeM0CgjEDZHF12kMKpBj6k0O1iJwSUG4cShKUFrFZNdJgL+CAZNRSbhqaHV3mkAyGAcSCAodGeWhQAudk"
"S0FD+a00cygB---gAF90Z0sf2EPIgFKOGXDDOAvj+ZCOKH-aYRcxelxTFCjhgHYDi06PLHnRqDNU5jDWpR9DrrQgoEILGlwB5lr---AAPhIi6DkCOKZ4o-CYsA0lQ0oHUmUXJH7EAGyDx36QlZhVrq"
"DHXIB700Sx03pwVnSII9tSAatO1Gj-ymR7XwwBYETQoi74HeEmM3SQ7HOjvU4FvFk8pTKWarlAiVP89IPjCzMTx8sL8UKwVV6JiHoRkgNS8o9-kGypVpIMKfR-+NdntbBNCK227JaqqN5F69EO4k5S"
"u5UeDXgF95r+DOBQjJA1j6CCUx8hQeCJ8kJgDEqCJIA48f--jTxgSsxn-iYoPfhkQ8kGQBFxVEURMxwhQuhoAyOEoDJj--zuCMoyhZ0QFCP5QMYKhUmSjQghA0Tnzn-v3rAk2C64uuQmjjJ+oM---W"
"2jdM8EnVLdoDEkLP0r46KVFDowREMVj56yzsh-SghwcVNQyQrKmDq7y5NaeVLQ5BzZSixkIMICOVpBa5SzGO18YKeDAjE8YUkBRYAEKoHxGZGLFzQaxYhhtIsCEIpuMtKhaiPS0rRKDCj5JYjKMADo"
"uNNjTapCOATx5uqPA4tWHCKEQwsuG5RjmXm1HzxgBHKcCKTQ5vJpgCFGqILDmPglBVaETNKSLdPkca0d4VIodZo0eDAZ---wAE+f--8AAowuN9uJxMOXLBHBD8SLqaIXReD5EpjVsKozEYNmejYkhs"
"f--4ABZsuo5--0SDOxFtJWFBkIJlK2snl8Ug6cOaLpBFWw--Xdy5xf992afdc6fSzVXgZHQkEJ9ZJeNvrcF9BEMr6cvuOCKX2qt3OF5k9u+WdmIVogLZGC3RSvJBJ4VZzXMYl6kJTIKjKIf0RsbjKa"
"05epMylkmiZ-wOIuNhnjRqAZGDaIMK7BNj-eGNw6mr6alSXKnQ-CGtjXEMwhgmLsRBLAsqUkGXNbZOjbgXhJKoa34UwBQkhs4BWmGSkOEWwCBHghPEVLfI-1ChN+NFpBSwL63--69CnJTptOFX4YKc"
"SAYOJEO0EsWQAGZT-36G1V15YE4cngAw65DER5ARiCyNIYDqC4c0PAEAsnKGBzC3fI0BJepSuixk6DAnooEQKt4UcMWjQ6YyRIJTxD--9uWdACQYWVKQCkMTBgaIg0-1oRK4NlZgkgCjx7pkmnSogs"
"YGFCwJCOnqsoPPhiJweTJQgcUSUpTiA+HUmxMdGsSIIOIcBLIANSCGL9wdFgRRWe7j9HgmoUPDhaCD-mYlW5WAoc2XZFv-TkjAVm5EKWhhR0gPgVxNKALDiztyoMCf+K--7-qhGwW7iL--CriaziVE"
"ljzp0k4Gs1kQsJdyvBoYYsEQyaUADIATpQOIEjhn-oWMESmwIndAQYaIISg2jC4EzBz9mZWEDg-8GKLDiCYoiENf--5sQPEvzJ0eDeCQRsj--kx6j96KImTqFl-UkRMI5FiMSRPcYuZTpASCFf-Doh"
"5wgCIoP--fiz8CjpAhUkkZpVI1swMYcmOBNAAwAIflowL8KkKyI0kjswbIWzCRLhyxHhyIYZBDmats5YPh8gLbHiBlWHIDkpzbwwwbWddiR7YRBFisI2jEh5mPdQAqCCjDbB4pWWce+hSwkiW-25Ne"
"aGCzSVkPKCAfv4---P1N5JxA8BIGH1gGQtiL4MEMQRFVx5QIAO0w5C-OI0IRPQrThFUlE-+hHShMsQbF1yQCdHVYmDFY8c+HMZwIMxtopNmiGTWR6bx4KuArgiwKPEHmys8YDiSPMgTZtTFmDjNceb"
"TwEKLUpP--x8c0HCQZg7QBaEUHNOGx58GBKxS+YQJID-+BAYCcKHsLClm5rIg2IU6MeVEEdGli4I6APGD5IcnxY6QFhwABEVXkh4pCNRRBZvPnFz1+IVFARDhRiInWCMkHDDtsQNBD5I0cbsjCyY5t"
"UwLLgzB---8AAvuw4uYnjyBS--59AICNEGLUAI7zHmf-7vBsWlzlzbEwGehuVmFkrXHUEB3NLDxkIvn0BpQr+CicfqGg+mDIiPcdgovW---wAEp2VFpwT36ptSVo4ByinPbZecnOMTP-wMz---AASv"
"pYY9KQW8nMHEQgnCwccxmOROwoAjTXF-k2AQJEjcrI2QCr7gaIZjQFI7cefuoATqTnwp8jV2vrzPDpubZNimqgQZC8L--TLXOPBMx71A4OI-vzs4NkgjjFtTzomANNSGYEhYNDLEjFDJZ+k8n0pHVG"
"zuJeOOiRZTwGtSABMhdDOKUnCN9riRpJgqIVAayVHvUjYQiyxpJiYprygx013-ybF6GFoWCjB5QZxUrYlnxBKqyiyC9U6IsdYEU6cG1CSwoVcKZ-4gRUnULAid4yFg0FAbhy5hi3uSAzP--foTpF8J"
"RA1BVk2MGEedWclEyW5k4RQmBOXU6DqDVqUjPFDWjB0QiAqnYcoQAMUEu8ShiNFfuMIRvJmsJwg3Zs72Q5GYQKq0uODIcnLNgTXFHIHoiiBrjGng3o-wYzRi7ARe3CCMYY1zJxfSsCnERPOUeBbAU-"
"--wADF7LhMThC4UQJUaAN1QFfoq-kAOJDZHnB2MlNYkoS0cWTeIWQDFDgH8JGmjKaeO-RAaJEEexCuYYOlKgf--4ABmqQlh5wcRPi3qEgwBU9cWdiK92I99LjFbhAD4CVJANbjCHwowa0pLKSIhRJe"
"VMqb+cE1CK0EHx88ep-BHLQC5UMLs1vhATh4LZg37yMr5eZFvh8hjIkSXYdDJK8XpQahOdcT9VWtOwsrRnjA9w7AVxqAkz8CvGkVHMmVo2f-lJCrSh+xZ4d+3TU+WcFhcrxECOd4yWW44gQegr4S--"
"JYNO5gbkieRCMeVdKfdb2R2Y1KcKQKG2wX-tUSgc3T8Q8SauqKIRD6OAPZsPCNomsLijyE8AYilwo06t0USFJHHiIgtPtHiBl8Fq2rQGmIkTPYwd4+kAhq7oFCqmcjSAoFOIbQHMke5AKBBFWR3tAi"
"NPkwodDWgNosQxStBYyRaUNQ0EcR--dljqT58HpTCSpXEz5rJDAh8TLMVnnkEdKrhRcAyeVS4KRmaAOoOJBIsjUKheRcEAdsgmzwpCghpI9KYUpLQw2gHQn--4hQyJ5z6hMYSLAKYC5hZUSipyYUbD"
"6aEZbFKSHmBiIY+QHconzLzOpnxxY9Iz5Y8pdPDCEC9+vCtF5JWYoiA8MD-bgEApIPi4qlQNqRuDWIFTBfywshplriJNFTYeHHIlxHpqHRGyKCCGRS55K0xwaV--4MmnOJFBUGe-+ZnAZBuANrk6xQ"
"s0cCP1CQkPGJ8pUs-vWQYujSBwZI0SLh1ghoBLgnZluWUOlgcxWODg8IFNms6M68sWjBhaNkJQUkEE2BGb-PmL7FnZE5RIiBhoDUuUTyyVCEJkLZOiWjhWBaOCuYwHXnYZKcfWhSeOGjA+KdVsJC7n"
"hEQ0qDCjmmJQyzFMHPEgRbKBTxV-XC7MAclaIMVwGdAAy6+sBEHioCsMLIbtZAixYKFLBgqctEMh54HtR5oyQSVLpMGimClD--71ES+-eeed905MYHFHoDwIcuGLEPMpg9YaDNTQ126KAAhgSSUWKY"
"+AUIxoD-4seBJJQEVZRgwJORZAQgGh0vdPNaOIxiJmFIBB0MHgyqQYWSHxY4EjJw9Y2LAK7-8GuPCDRVKNNASmlDAhAJOqnUDglLYUSbRkBFpGoxgkyuPHIwQl55wCQIiPPkyZRUU4MseNzhJc4OFh"
"n-8SWJBKEcGSBlYB1LIzBe6dFhacmJaWxFn--wY2GAsgE4xKlgAGPtlI4KKV4wOMsEQIQvFKB-8mT--jQwQ1YqRQcA6Okharu---ljcA4qETfWhJgzFqX16wUYKaxYsfhD--ATlLKwOe0x+mWUDWdV"
"MIuRsU5NMooeH-bEFXDVnzcRAerB-sjWmakS9pdecbEGNzOGBfuTPswfOqUEoQ0WUtbUwMidZwAdaCDPVhic8eIsawnMQETy8J6QLigStkcrjgIf6jGRnlGtMaFKHaHhQ0P--8AAuuMnTllRg07XxP"
"--lgMzJyHx3YF0ogcM4gDIMmQQh5KCseLOTTaHswTZa5iqNzz8WjN1H8Aush4ikg8PMTKhiYvUOQ5EH98rYK9QZSv--+k5OYyc9zWYoIBJLBVY2No4oZ4gj--Vh3zFiKKJYLSTnySP--8AA+POiJjB"
"Nvu0JTK7MapAIO8ISAtozSgu+9h8tGFKtxZRy5AcYP+bCoWFs3OZwsIr7bcb-ydkPd4QET4dBZpzkk20GhwuLCkXP+lgYoz0g1JLYmnJmHOJ4756XjlWERRWs5YN1SVUxNBCCMg53sApY0RrcublEu"
"H7xnlFY2t-gkhSHHPHLGkRHEY63-3VM6V7B7o0lSB5f7dwRmYnjpShqIg90d0R4eJ2E50ZVFzgQnZCRSqWnhNJ9re+8la8QxB6T-6KzkKuFSvkFuRk2WvP-N-+XuCnUgAYxMoM8GoXpmhJwHVCgBYH"
"feRAqzQtEXFlFzsqVQRGAOIDkqmPFEIKHNFlvy4YzYDl4oS0JVUiVu0yoMo--Ps0JVkQkRKx4SRFYh4WXYYkaIJRsisPAUAkLwSBMEggIQaRGAIBeMTlwQY8UFjZ-SKHxoueOYmMoggJAwZUBVaSFQ"
"K4BEjiyQIKeVAwQzDHmQc5qokT--cOCR7NlzRkmdh36Lxw5FiDggswEiihxo4EyxYYvtqoGxRCjKEKVJkH2VXonQ4QiNMWKAsBKkpMggI4KgMkAtxxBxczYEkw6ylEjd4GBCBSz94DnfYOMIVOOsC1"
"5iOlGegBGDCjXBd7LhqDGGknTnpZfKucZQUi40VNzEkiyo5lgGWrZaUgPCMCb5pEKd8doOCF-+wGXPxNUUjsM2qcYwaJEBohmeYxTS1O0pG74ixDZxY5sYcYkZhSUaEPMkGJpC6BK3YiPOAZCcFE6q"
"WwskUZueVM4jgtNIJt9zhAwGIBDn0Z4MfWxK9mp0zIWEU+yQe09mIYTV0qD2AViY5gOELFULI3HtJB47CSQ5VdZM5BDRHUb60x1ojOKQWHEBhM-zTgmkBNRoZn8UYw6xKD-lFW0BwBdlqsI+mqSYCt"
"AIHPDeOIxwVguIzhshe54cRBwzACA+tKW5YpOGJxBQIVSFWV-ShE0AsTRM23pfXURpAN8FmKOpSD7vSgqBA2eYy3SpOFEHChbBpihk3XKArwzYHgjCiY1h9zV4iTyQoVJGq0XMpG0mNOAYPnBSDsVn"
"CDQjMBWgI7llj7S2SAmWxEM3WJwb1YLKed5KVqhVIqJ8PG0yENyGTAhyjoVHDmkMSlJYYWMQVAlJczloCzTj64vlmONpTMCi-Iz76iquZCJPUeUTBxgwc6NMFtgk+deTiMkCLFQuLgBkBfsZCDn6dK"
"YYs4Ru1Qt5cOP-a2oxjVX4Gr2GJ844Kg8ZLghbXxCJHNxEKyIcG-ismioMA+mPjUTczRZBFMDlAdj7Y8b2FSgvDkRizyvC-TbSEIIx-A5K8b7x7Q22JJzAPRT-fVPg4pEyVBXZWEQT0kw8opsPg2E5"
"OV9A7oq7LPkshZNjkqmjhZ71I3rQbv9T1VSAs7SeKDn19GpvcHKBDQBxa1Q+tmwgdokUXBMPu0pAbhBR3ieANFaAzhVySRJ54CbsMKBTmpDKAJriAd19Gm7K+LkJIDvqfx4sMoXg40zyF7cpF-4HIR"
"n5E8lMOBySDwE98XBfUlMoeWeNOcG+Pe54raQz06lhjTNo5cjcDlmSTcCFJTeCK3EEgbeNplJf-y+GVcZQ5RSPzEGqLgvPl4rgTy4oADeDuIyReSESGLyTsqKAgvHjyx9IqHHSFj90pWRhMpIJUkYa"
"x8rZ8lC7XDeMkf+l+vSLShIUwCKkUnNTBpPRU26Bs11DUQWOdXRTCFZwWgtUS4sStyfIkT+SbAnow8ZZZgAnFNvVQuaLBlFcYil24VHSRAxOTzAcReBcIgK8fSykugf0eGMbMA4v3UhOCJyQ0wSCkI"
"xrWf0MFBIitCqKzkTqw+vA4aBITkrb5VMYIJJ77yhHGkesLM7SE5FJloEmEwgnjt6EPQyaxoTG5UtxTZGYG4WqVCnxGpSuqGAaAAt7DttASOnFcJqjFsgwaF7WdgO8no2kqUaO9nIKIaoZ4LCG4vpT"
"KNFbRamEZxB6MeSxiFqfgnajKALJi4QlbDFwfC4FN+NCHjXslAr-8Cgekk4lRLANqwQGhshiSQRPNin6+OgoWOPDkYwYVUzplMD7kzD0Tw6gzBaMKX25CpUWsS4wrGKjhZhooIGzCzuO+EaNLgOIL6"
"gMK8TXKJiIpF+CYTgX+tisUkBGFAiGTAprIYumZqNlPPR4YboIbr8LgnOuFsh5YXOIh3q08lHlHqI3ilhaSo5JN9rRcAC-v8h4FQ2IRa-yM8FhE8wdYT9-AFTAJsvLO7CgxrIohpu7jjjBA3LYSI9J"
"X9RUmAYciYC0-i3zFQ2aORKB2TcEZY9IWo6OSDSDhQGCUBI4ktlMigwR6oDoFNGorDEP4dVaGZnLbbq7P-tVmQJ2o0wDOXJiUjEJBMqPAWCZyeAEZOmp25QCxAhwAZWVFhsCSh9CsOP3ZBXDajBpDp"
"OOpqSHYRb6TTf-H0R2xK6CI9YaoMz4MglVFBHQyoPH4JkNmmQUcCRf+HLSgZuyIPS0UDMtAyZZnEplQGC9Dh2B3pdwVUQyFGVBqHrAgVAEBjWcBHISdFnrKydH5Qn+ccEhTcFB16mcQEJtr8tLcRbY"
"jnYFYyjvbw8FBET81CB4E0AKUDLXMLxyLZFVBgdJ3gJWWksIoVSOCWxk5GIjPclKfGAQoo4xNQ8k2DJSs-EFBQUvootwtHlldhlk4bu7B7DIKxoyPngi4pCboH+vSaCnCVnWw4-JmR6vNHWCkEBCE0"
"RUvCf9yUgHk6gZ57QvszFARauiKKh7a+0zy8ko45CpKC8HKCaqG7Q461RSqFxIUhtUyDgA42bQGutGUBwMwBnUKIAdM0hUHGDPwY60DJiAokKr0tUA8d2XWv7qBZnAG7OjCQhQH0NEIMyWw4U05oue"
"GJJHm55MMIaAlkWZY+SYs-Pwv8zoAMIOPuYOShf-n4xIFBMcICTEwdGn5r7bHwUUSr4oqIglALytJFPkRfRZWCBAYLSB-5GIT8i6LUEcWgnKQwiCB6GyoCiTtwiE7lqtSFF7bEDi0JdIBDweNFujQg"
"6m-+3UUBL-+J1jZxvlCs0jIGl0TMUIg2ETIoc6vBhqYrSqpn8iKhnpVcLIVhc5IvujwQZJPEhFY+KYoEtCwzDYPi2ghUTg0HJa9+kAQl8506b6YSFjo67ZEQ4Y6GlqwEoHnu7bmEI+cGoIeDWnW-Mf"
"jVJLngZkKdxAMWIDqSCUCAFzlM4HADhQMsz4IUubaByVPnhEzijyyfIO5nnSRfVOjE8CT-MmNqtQtnLqCDh3hsLCkMg6lAwQPUPKibH8pKfH-wMBBKAu4DMzz9VeyJzVWqCEF8TbIPoF+xwxoCH-kc"
"PR2V+LZB-CrB7P-+SdaGYitqLf4jD7XA1nq3--DTt8kdLn7VHKx1Rjgo0MYTJOJLkrd-nHQ-raG0dxOAVUJqKc5jQ0kF6f0NrvHE4qQnHaR9gy8K2Ux+rFZoczseThj6JUKIIBirL4EyjE4z0s4nkT"
"akcSEGu3jylHvyvcXGl5U0atdmlQULoPB8lNXkSPluaXkfsCyixK0YD-i3p2pKK7GsY3B+ewAsPvfmP6ix3iQy3ddxuFxMeVbOpXLeQr-GZdXFpXinNJwqndCrs9XRJfm9iktVzRRyGeFzjAt6rFpu"
"rG-fyQhMhNw+Zgd2ohBeY+e7P08dS9fF+1+UV5RpuvIQUbeiBdsCnYO--j5fOe4wZIHsEuVhsgjuo3OfKdFiuWwUFDJf-8crwa0RgYvLCyPVGQujSbA8Xmp+eAzlDY8vq+igRtzushdvikN++Ccb2P"
"UylW2l8IBleVx99oyfxnl+d---u2zOA8hFrZQ+QpDShDKJsQ8-1fcXkpAnSSDylX7n9SJILf-I40XVXWsxeV+2+INxIqGDBEzkHgrr0Iy9I8dSpmNN-sYhxz3zPWSQH1tTfjnDYgLv46X9cuxMFBMI"
"l9coJOhKHWMQiIWDzzQ0jOsJqDUtp5QhgAj7KHOHaQFcixQ6U++Dxq72lScxyDhRbxxzeXCOzKbBhtoJcQOfG5RWgtNqEPoUGxEmnR+C2tEPS-ftvnOA6+IDIOKcQpYCVNipAwDCVWIaisSZwY24xs"
"2WWKhgkOgi0yABVK5WN10FOSmR23HoGVty7WoIEwS3TmH0bHwVMlweBudYDAUqoME6cPQVztGUMx9E5YXrO60ISggQTdfGTyIhFGjD6zPpB0lQnV+HXiEnaVyO+KS3S3UzBahnJeDm7oZVgFTL4Qsh"
"KW+hVqHw1MZSSyHoKHR6BYCbCw0mCpsVn0fNCL1PYJmSN-f30cEmHfAlaeYebu2bSYGAu65aWA88UriTYiF1HCeQ7+SdkQW9yMOVvYWY5+FUXyVWLwR6V7SKodNEfYwgy0B1--l1ctnp40Wo0lj+ll"
"wGKb8N+j43z9NhvFOYT4z6VRZeY-4Wk2fBthJ+mKI5lebP-GQyIXnK9DKwkLwiyIlum9HnnARkZk24oW5u9B8Ovwek7AJFo5K-KYI8aJ81+SkWmS0S7nP7fuIAMGgc5-lhSj9eT1PTiWfFD437f5u0"
"-L4Mtw5aTSqZ6+-honaDpfBcdIlcBfeCrP4f4gJqgpJCu4CZ+dltzvo7mwYGhl86JC-oLIsjioVVJffkiuesv-zqIdJyU35SQQbkBEPML5kTAb+IbNGJ-9NTrBm51aZnY5NDf3fbSJD+xGYSmQv5PY"
"5+klL6QJn+DvPfB-q+DusyKiIs2aO95qH0rmtN731fyomm801mchzvOHh0xqt0nt8e6uOCuOUvYuKLEf2ef-0vxOQW2mK8ji-zGPbkbowag7SWLRNdBUWBsPAj0-cZUMUVjJwTCF3osEXa5M9ozIPy"
"bup7rvsaJ7wyOEbT-f0n4H6roAl92YrPNBaL0UvwkDbZvcIpaY+N4vHofWJYH4eoB4amkl+cDiWX6LgOSbGlOTecA9BUAwPTR8bCZqT6EsQlv7Ox9j8w24LTZg-EUn+D3J34dpp7OAClLLAzovQR1s"
"o+Ox2OJhq72+HPhDP9z-d59j0vH6G2Yn68P+niP4ns6gPvctjsP-Gx0wC0aKAaUE+n9c8ifodt923bIA4EaW9XSVotZy5CzAevrIiQAZ-w3-U4bwmC0JUr3N35JNKFivkHNKC6QvNQAah73kNACw3+"
"PwmCGxmmx3+aOZ2c9Ar+FEeylCGjMyX4D+toCpTyLsGBjysB+V4XbeLGBiZYoYMvztKMaerGaPB2wqf5ooce01Hlj-z-9DdHoIwJWeXkvyjwPw95sYL2lPUR8vOWM83e-PxdXR+V1hu0M9QJ-I5C5o"
"vOWzOiVik+ARwgVz-WYDnIGEYFaXm39BtylR8LM8fL1eM9CP-1URBwp7CPefChA9pZKwuuKZAvhM-8UvdqTZDs-FqYNx-6VyymYs-wFxYIaMkQa8hL5FAhA1sbC9cWOw3JV-5q2rJedJCTU8TR3bxB"
"GV2yEH4Ti664k4m-+X9a4-K-9bQSsVYafBExazIQw6Zx9+fxEh7dRO6ByKrsfpN2JqNcS-R9GwQcNk-wCBvjiPmklU6+8+HjF39-IqutO4Q12zCyvposYqVXq0lyAJ2DUq11fZceqy-FN9fBjbTASI"
"T3FN4ZQgINbQn2mF+NKYrL0jKQhDloYDNhxfc217-LQEfJ97-yfIoHj2FafoW9WXmTqPHZ86YX9LDSDGUTS7Ch7s6FyXUeaUK8620TvC9O3FCQVkds5X16GsknD7XwtpciLf8LWKAtoJn+hFfleR+P"
"nGjepc-9HpvCnikfIf4voCP0QWuwfSkO+AjKOTZ8FEew6ySeBPH6lGFfbpF8W0qOQOw-Nfxh90ch9Ruv5WqyWX4fdjvwMqDG0iItJqYfWGWNt5ahyfFdZ9zR9txQT+2BkyfKqAeLnPdk1L51Frv-2a"
"C70n-1fXMKTwSscaThbaDJb7JmYWcenOxO1JRHELS8Xo8DATmPKkbdTpDGilxXKh4yIghQ-0MvFC6nH8BqDKDmNZDCJQzPxJnxoUjkZ7lE-nXH6wNl0Tj0XAUcqIPfJl7yhpVgf+7O6AyntFBqn8nh"
"2W5hpv82I1LONL4P-kHYNxDERbH8KHPz3qjQtcw6ZaR59d87HENVhJC1BuuxtJp0ixlEerWWrQyYMR-IjidiBtVz8EdnAPVRI8BV2WQSzW9VakV2S588Ca+gQjEg8j6rQJQLT2Xj0B8dKonS5u+6a2"
"VMjD1AYiKOVTUsMhNWtiswzyob1JyXDbJuu+wbRq8kkOOpQ2KvTjOCRKxAnq8TXqJHVTpYcCS8R4QYGCu8UdiKlQ1VDFLAFUfGRgEJCO6RftcghEGRt+bvsaofk5OkJVCck8HtD9QoUYBUCqCLA0Vu"
"8RSCMWiIKJ2PHwnjlc52J85-mKyKJMUJNBMRsrDBcmQIEAHsSKuqQ6JC4cwEMNB6OVjj0h3oXiMFKOp9FDuQgwvSSy0mEBTQFBaizXQoUb3gNdmsiKFRCKcF9fkhkOPEGZjuWeG-KXJbUGNr0nSfDr"
"PBeXKYV6acanhnhtKlL875pXpRtwy7NNKT4569pKCdqTbIkLnvLjl24WLLTAlTmnHCwddJzS2HMuT36U4wLgArHDNms8Dj23Atl7Rz6Y9R1rrw4duIcr9ucZkkr9mvLnLnjZemTNih5X6Ml9uNsAUu"
"ddsTrmZ48uTcdactOJwXhpXpDpfqlAvLiIcHsm2EY8+PXdt3HrlWpdrRcul8dD0vGsdh5bcOio-LhlkSrzAK4t12v2g3HhneXHnwLfh055yCmmObNSqS5bhCK4Wg2OJaa0FF5codMYaZXyl2WgctMu"
"zo6y6SZ2z53lmupwWWvPPIZ8ueltufUwybF+159nlYo1lpKnWr9OWb53zwNetuuMe0wPLOl9K5N051tDavbpTthlyzg3PrGmMaSqlOGWbBtYTjhhzVumWPUsEPOxaUFOMZ9AyvaMW6JCluR6X2Omiv"
"fTHfHPbJDqfHLpHs3Xp20lJY88c7dc3y66R0yvWmTYjlJExXKJLTDlEeIG3MFG3ONjxlprSPXRuw0k9U4hfDLham2L8M6LhLi3E+pbzvtzrHZpLFMU1jVtLa9I6lUZcpcOSxz5plzlhbpveoHvvDWW"
"PDBcuALK+aZdL8ylhDoGvXZuABenN6aabcclJxjtm+4RZ+HNJ8926dpZUPp1g1d7n11Ppt1mB5xIs35w5Lvk3HjLgPDo67DuGsR4vLCT7znCZce29umhwOGHHTOo12tx6a4O3VN8hW6rljq15QDbtb"
"lvzbtwS3S94WqWW8OYjfpF84bpwKKJv1vWD43lbDDIMenRO2mm2PaUeGvOO8sTwJpdb8edhLCOWQdKAfDht0JI8bdey8X6ntp0wZ5daL2MsKmzDrjRniUcsY782Pjbc220bSUNE54QDtMtM+mnaA5D"
"jLE472qrYyx0Dflvhwxpu0p8qcd8YBv1152bWXCW1X23kyaR7X3w59JFfq+NIy27VLhrpPprW0IVThprTlnt037YKmu-Xgu-GqcOXQ+HaUWC5nfpUT7arWMb7dcdo7tvHLTrrW3ad79HmlcOR8MWHK"
"+IWbfLhW+-C+Mua8mtwYr6du0erVRRz3uT12w4wrvpsvGWmHLhHmuQ8OvKmwYy5Eav2omAczy68qLKolXrfbWW0je-S3HVsU7Lljzy2q3Dnl2fCdocdbJeTtKBcmyFO1qrrKXMjgx9XzwzwPpxmXWc"
"sBfDhw0wvwc982xynVOm22fIoF16AfSHXC1MOb8uZ8EvPRDGu3TZTXlw0MMW05cIBiGo9KVntqteU+EIzsOeMWhv1zivRNZaZdaZ4j25896ZE2HSoYzkz8W0qyZ9Ms8ORb8G6y4Jprthhhui9sN9uq"
"7SDl04atSPXPnZI6z4MLHXLWkAq-XouSs20J0njhyK-Ho+OY2nybJeGnPjwHoaSHPPjj1QGtIds12sMceU7T6ceduj9YBDI9E0bCVp4abLnAY4Dvvxwz2oczXfTplCcY0Thg3NsQgj7F0XVo248eQ9"
"XLTF55ZXng3XWo64cek8se3EOHbZuWoYU4sUbaFz44bdec+3bo-Gp8K9dLJ0wzkOnPnW49ojTZtso6vRJVy7S35bUJsufJrcs+tnYH2PQi48711jv245cuvCEpy4LzFmffW2V9Vfr0640yC+mUU31T"
"n2plyhhfivJLV5ce2PNJ49rKceHGEMVtSeE+N5xcemjX5z54cxhTfYunNO2R6o+WCcp1rILnytje9XrgPSd97aZwzvivEYoO3XpFcw46z42lo+eFaRrrsI345ujdNSnzngGE5NPfHTRhXrw4hSvTme"
"scc5cF7c+um90jvwhnjzxvHFmVefHDiOlpb74N4MaAqkmEmYVjsIqCaMvZ+bkg0nm8x-by0to3zjh-CSBkLXwyOSMbiHzdHiISCKYHdqqr92O2LHYBdDG9I-uZerRnRWke1Pq5j2-HHh2hIbEK2iPG"
"72-FaqnW2smzyuLvhdNx50FZqpD+Ps+SzGXPQ2FOt7nCxsxHQfTLOdNn56mB6GkSZ8uSSg6LW-gBtmrwFpCTHgcPWrpzOfL8xjpm57W0gDh1Hb41NxWCLI8xAPVdp-2Nn5MaakF6DrJiiuvcmbxrhm"
"CWhoZzHnVxO0sOnkJC1kPUifjcgEw85q9jfZpMOo-nZCCqsykzYK7tl84GH0YibDJUiaquO+zbahM3ckIJ4GtiPl-tWoC7MVFqpkWMKmgpoVQzywx4woAcACkicOyfGDz7l3hrGkPx0SxL4AecCNLt"
"eDmDxrBxgYIYYjLQkLCAlFFYoRj5s8gjpl2lFkVkFGMQMEAKkePOP2aQwlAlTQ00TQFn6B2cWOz4NnWrYAPK7WCGJ-w7ZxOiDyXThCBD6WsgXKWPU1gLFTc+Ysf-kz6CIMN7edCKjYWuk7esEULAyJ"
"Rc4xOyG7p09PDWSGONThiyjQxo4haf+zgR0A98vDFn0IV3clxo7YAmpWoJgY8oLRmG4ubJyTDEqBDci6pzEoz2sMTbsjP-7OwD3MDSmh9atWLgbs5YLWyzwySLHJWZdoQYMsA5VFIBEpG0pJQ1Cyjo"
"SuEhKmlnnsYdkkNymsAMgfrIFKBom6OPpGoIONTUgFu-CxFREt6acC1TgehTqjM6OEP25ZQUQtaVQ1PtTr55G1K9Yk7ViYlL1BccuEUQ92dtozc-+ZmKF+Yl0UuzZSvnwQqWCRhswxkiVUHkEkScMj"
"M1g+tozU2RZkDshBOZOxpwBTftZCgmUof87l3dPAmtdFEg0XdZ+KKVyxoMRydMV8eBUaUqjnIqqcYAdE0wqPO3MgBlE0i5hx05YakaKBjA5WULnu-H0MLQqup-rVotDhjRx7Gn2C3HrQ2yZU+YnGZi"
"FeoslqkcMVW1BrABUaw00JNTplrkmj0CBcYFIqpoejA6DAxBEdmTUekuYOLsE5cRGlLYuRMJoqrkaMHIBfrVCpKYcijT6Bd4cEQBgmOxhAcrLEv-vUaNIhLsaRSdTEQ9GpAAF9nDk0q1qUFJ9D-18I"
"rWwi-yIZIK-h4CBJq3RSUMBbbYopcWCRQoj9XNiI-DrYTUE624IO0iqCFpo8muvcnJsg+0TMIckeEDrITaAvQ6GHwOhMyo4jTK7vew0uokHSSOlo8DEuw4VYGaiwYxTVjcIlqzAU2ohe9RRwBiH+LG"
"IxIGF4UxWy5M2OYihqRnjlCLiBNzLzr1AVbDsvMSl1ixFUOhiGLog3DsizClj2s7ICSi9iX1GLLGNlWGgzyuIjbpMFQQji5Wu0cIyox9iwjgap0nQrPwYFM2DFrEobOdDB2uWw5CWOEbRPSAGAxtB9"
"JVxZbIasTlZGX-SlMM7--OxRRCZ-8qYl4ddD-+XHqYg5NWYUyOvYQjENgikeGejeDoQMq4fxHwNsaGTcG5SUD4GsFkfX--dn8qjHopVAMnEwA9gRYU+DFRhuddQp0fJQTN46fShemC+biDkW-i7pGx"
"ml5EGUgLyzdc2MpVeFBHAl3YQBI+f-m+jbl2ZvnWDHSqwVDjzxjRNm2K+VDg8SvV0HHFHUY4VRmKO+JGooYGN+pldTYFhgmNyEzn6j+paj12qPPiGnfmFeCxWR2MsXPSunUVy5+hOPmPu6U26Jfg3z"
"BCKlVB0VcZwDp9CkNLG9pS+LeOP-5+rU9ujxFzFF6xEQHLlqqql5nHhIwqutLSVEvaC7sVSHjzjAo0jhAYWQa45N9SCbti6Y1cp1gKbKUcEGBxE-cgp+IaSjCvUKb+-DbdS86GeMwEz--83oST-qDc"
"Uc-WqkZCtMwSfKhD-7U2pPY+SKEi0cKPRbh-x6R45HKm2CwIEUH-7lpDrllTyewGRHUh-MzjeiR2qtFh-v5RKYpTO+CN--4E8nE4pDJw4KACtTAdBDHKS-OpJpxGY15Gmw5MdEr2EzHjchE2aPeQTA"
"dgkLpHLEiymWAFQCUdALypkBFHNbBgiWVkEx9cAYhMeQPjOx--frwP605h1D0nEIoOOYrjzjcR0KGXgElc7LdvRncCTFzv-87ZEYULzLwE5BQ-0pEbFHsdhwTmDXqEd6+65KHOf+lmnhXR25o9cRIJ"
"RW5sTNFJeI0bYcB-d--38Bs5Vk0i7IcaNSBxPZFn4mMOoQdg2pC7BBhwhohCTqgp-+YLLAZWLBnalEpeo46SxV62QD6WOcIoFjhYrAwgAL-3MovISa5yeZo1iYjiWmCYNr2kbqPbyOj4M9buFw5Nsu"
"QRee8JMzBczeLhgvkzI-NToTMcD18txu5hZfgGvCHPBQHD2kqSMdLxWGHULSmMKDfl86khMit+-LEeVabif-ykbIInQymXmOTmKPGRy4lRyEZ-q8XiTSwIAY5Ww0iZZrADTETpIQoYzkxDiL-Hf5dZ"
"bwZLiyYRZLNO6Q7oQi1fBRXC6LvwErOzw21ppvb4BPLSOCstPleYgCQ7QH2cbBwPVkvO3Z-sec-NuPL-lOdXg9tDGAhY-lUsLv+gdV+JOexC+tMf1NhCKtjVG5hOGF-7GL4yZpGkV1ECxrYz8rEZ+K"
"1kH3+RvI6Egf8GJZhQ+P7uWTX3NInpXUfBQDRwFLBICC2DpvuRBEQOCvh4AKQ17pUgCnE4TGAga9TpKOUjLypi3M4SiEcE7fQmQPjKWwRhwDVXXGwk2UNYxPEm5aPmCioSoFjk6AT+nAJ1xe5Z+Pjp"
"0LBFpIsbiBJYSWMkxk+oouVGB09jEXiTO4YxsyI9pQFS6Ivh06QR-3cUxDgZ5PMDMIFKC4fA2ZL-r6l5b5GlMM0UpN2oUWAuCx5Aqo5DHf+Jl3b0xqBaxa8qGRtKwtIFROo1kQCSj8Y7cZGFs0DpRQ"
"Ow0FCh40GIzRB6FkXBsN08YeDwSBUNMH-Hg1lEHYd6OW41OunBsKXCGVsWsyEw0QaLr7VpKqXbuKHHrV2UqiGgu5AM+JRfOBcCGAiIaB7uRjIr1cvLnGUfOP2qAAuxQoG7pl4KoJwVAhS-HmSt4bU-"
"-yckKZiAqgnMkL0cn2o8K5ZrY1qPKBrgSWXC41vRjIokSB505NBv88Ce4WMlKCHZvzrWOgYA2-NE-40MbXR0IF2rHPUsESvih4w1LViS2VYPWkgpwFx00BoSBEfqClKeykzGWHN3sGFmMsfggsZNus"
"jKtjyQwGduV5T7OzxjM-rcdVdfCVCwnAOrUpX5pQifBk8R+-QT1vEDQHhU5qEkls+Ik6yhXeN+Br7c3L1A9XF2gsJPh7HQNGGF9sCBRNLIppQIiBE3l4aBg4rtlxCLmSBuIZHSMjrjMk8SRdKooizo"
"DEL4VyICtQt8LCiv-0KeQRxMlYOoxfCmqBXGlgB2KBBTjIGpo2z5uvgyM2Tp3AkDFG1DGMLvi9giEpczjx4kXkSdlYH9fAf9azWFfh486+R-0YECFmpqfCwcMjmBNsGqiUz+JIyX-q5OFVg6ECoiBK"
"WdSOQIyZoHSpvHLvu8WdiwBYC4anAjqNckqox2ZEbBpDfiUM5GHcXZlyBqkYT9cyjzMG0LVjAO31aBFMYkD+NtRz4OL-9XOVqroF0Qc2b4z6tq8AlJ+1SuSb0LnYZp42dDgGVeZSnigo4aXmHzKvag"
"oa-QwLZJOlBzUtO5x6yPaqRAC8hE8GRXMxAqwVBcDQCSA8hHHgEKMJNDQsAwpnK5JAAEzVKOUK2RNQcMzJWvQSJ0Eg-+PMUipGgI8GOkwM+BP3CCfG3vxbSxo8CmEqaiNaPUaZP+PCzDpxAS5U3OMc"
"4Dddl8GScmtHKq1GhuQhJoNKtgNCa2qEcUCHmjOOFYPMqVBPsJIUTSAkSvFHCy9stWjSXg4sXG-g0IMUCiGxUE0HMixebqqdhFIUI3ys9GZVk9E-4GA5+AUM8KQEIJUZ-QxnQ2REuLCUIsMODZc+qP"
"NeKE455--p4GJYDBgJkCOxR5wpdDpZ0oFpotyDuzrUX2SNooUSca+1wx4HxkOoOw0sGlaAEBRyaXJDxbKOhDIqJEzCsOIaoQruBsQsjJP4a5Ja9nmzJdDCFnwOXFkG0Iq0YswQNA4cdNV83k2Epc--"
"17hmppv+1mrV2DZ-5kQQHfdyx9WrpJ+Ed0CbFFSpFks5czEz4pOu--KrzmRmW61JXLJycGJVX-06nSwKIYMVHifiQiCBiBIVDJBSJQmIYBFxzQgWTlUJmDBimfK0sPZGwjBUAZxjiEzLiiI5yMs3X-"
"6WMp4YYcDAdS2Gl7WmCpFbhIsU0pXAGGPIh6o2cqQqcMa8imkViodXIGMUoz4tBKMKkOsKKY0fL5uiOXcyH4CLPL46LCspBcZtZoKytxzxUpMhghQ90tGclGPKNrdY2vSZQXmZKn8SKPAk-QwwFpED"
"v-7PHVGQUmqaIHrCEmbXEAzodF4MYcQkzwh-LfxYeHhR63+JYS0QbogA+RWW644vgrUE1HwHlaD0-d1ooDMn5KEO2MCZSKFzwIabxFyE268sX0Rg2lpja5S6GuCyYy5BnfmYoeRz8uL4XGUQGkDLw8"
"wVEnY7Ss4I1Eg3CphgShMN5N3anoKds3UGg7t7-w-lzq5SMsFEvhjygBEknEwzp0rAB--9X5MrN1-aG0WJ695RZwqAq0mIyRodGoP9q5Lm3M9SuDUpZo53mNoyJY6YzwuteSwGEHJcIsExkvBjjzSg"
"9JhYt1ybYskgWqFQtDA39m4GBvvxP6VxarJwkihEMWFqD0xp+WbCjHBf9qB21CXy7dVG9DHa3+XG--gXmPiwiv-5k4xELsNI8asqtfdGW9UUKAUlFlrIRRXKRgyc6SIj8DJVSS2rOEcLpXd--PpNPp"
"yV98qVgqOw0zACIRS8b-nQzFM-qOGP0zWlmsNKov-wM8O-Iwjp2IidhLbimokM6qa3F+PikcVFMEkU3qdF4Q54Mt8u0s69eUtpyV-Ip5cbKqIB03xptOXEIokQZftDQqUF0DLBWeLFwDpQjaCq2Bas"
"B6HaN+pac9M377grJ8BfR6wpAZRnucAyP05UUfr2aI3CSX4etHAqcW6xJIZdyRYEfwH+x6dyeT0+LOC0EhBf+dvlcA1eeSvj1IDlEvXGALk4d6dCHyvDEmh9l+5pGIVg3dikMxETlPw+FCwZhp3cpa"
"KRMVbc+KqfU6WKJNgqc4Zl9JDBUcw5LmBWFypLWy5gtw1ibv8MWKHeYGjApEXDoNkkXGIQXiz7melP5+mJzRY81LwIQHYLjBv39tNeex7BMc0MshKso3QpiwtZd+pnA2cZrJbM1vk0Hz9BF46iYLym"
"DYSd7i42X-xTiQloPrUlLWTB-RpMUxR5MAKrrFER+UlkR-dKyEaQXa+rLI1pWNj4XADpaOR3DaqJhmIQPA1qPAuZB+bXWDhTMLsrULURfHewW4nM1IGTgEQMPQHKQ55GJDXJk+algeu6NxNY-kcJor"
"5WxXy4ZSVre1Ze3nW+4F8ob+DW3-nfF6HzScDk83BeksPcvj8RQSkcTUzLupsf-+D5dXz9ohqQFmXJEv7K3Ormqhh1Fva-1usPlDdEnRkQIVlapLU5sM76i0gB-697re7seGMzYMIgDerhZVLqJf-4"
"u8N7OL1RytOW4GD0w1OW0siLjNOolyg4KyGEBvD6-DCHmZkkSwQDaroHKCCwHBixksMlnZgKsnxH--4evLVZi+RoBsQEOroQNRAK0MmiqpWh6yazs2iIk0Qk-ZMn8uFSOKkAdAMb0zxQhOcIw3X3b3"
"uCZ0aDFC1gY4AzMfQGJefgGIeshnCM2LW7WCHDw9IdEgIAP0QLFCsAriyz4eDKvJcadGF5ZCFtUoa7jrGAgnzeIpP0OfWow8YoFEWQN9wLMHiDxwbKqTRSqGn-GnEGcOKF04NF4hBCj7GIOwQgXAz4"
"5JEYdGTOCUEuO--s7JmKgHnGjupIHYJTmmAJSVZCjcCNfKletU1LBt078KKsPAZ7PQmSnONdyO2aDzEs-WX8Pv6n0NnCEi1+GhhJvG63wSYfYgj+e8KZMCC4COpQIhaE+yrwJsCBGT6q4rsRCGE5Yp"
"Lp-p2IzN5gUDQigSAcLZeHjhdHwwKej4ctYrF--wYgknpGrcPAMf-x09Kn-42YfFq8JHtC8yx6Mj++ErXrRR+DDFQlheBz93pRw34YtyZB7TH-b9uWloYA0Rch6dvjAKOlBR3wfxdb9i9XgxPPFPjD"
"f8AhC1kxtHGycbCnQTp1rA48Dj19iFx4Rmniy-oQLk3+ziL6cXnjiYejWFTQE-NEa6hAcMW27s+HXpAYhXFHQzLiRcMWHDncE1FjgyKft7mrYBAUPEiMBd4---cqWqIsJez5+OGhxDUseKv4SWhiwx"
"iiorfhyNyMKqxcKNFH50y1FT42beJ46EI9+6lWhkcIPFLYePSU8ANgndWBqrpz-+NUHw0AhTzseDV+PEFRqqEgQzugUy0iQgkgxeVsIcFJq50IRakrBIRhwrHK0CYQqAvdEOqdLTnml0NZDyhxMeEo"
"lBZQXGw5Q7NQdFQoUSG6NRFMCqQD+BSyNEziEByBErJRNbtA6ip-wU+giKOjZkwUWB-H-2XChAUs-SMwA5Mhv18hgmyU4toqAXdkR6nSJESgZCTUc8l1hKcBQMYhibRzKiUuUrURZorgWmIClgi5qb"
"5PjAo1bJGi6DKj5wYlHSj6DY6sROAFp6IXm5MTYEVbAnHGRLhxBqESlo28CKpYpa8cPFTFM---0JClMFo+r254y-YjHRdNRgMPFhCfzoscSF0Dc-avKWmkJ7ACBiM0QpyscnkTZwV6mikH8-lheESm"
"KQ48qcJzKfRrVCHHTCqTFEEz91Jjmf8ADVt-+JkKJOHc0qmjWjB9AmvxRRuqe0j58OhI09h4ZxahqMpFshpw9K3euyBoIa4mEJ2ZMyaVS-8mFlA4g+VGNZMwTGYeOS5F6umSxUQuiKgIbSOhwV+6KK"
"R8cgFuckVtV4pHNqdsoHBWEekcDEKQNGBiKwAPav4tgAhCuHnRc9hYQQV1S5Wsy6gcs5E5LieDvp189EJj3l10i+GLO7QJSBJuUIXwrrSNLYsNZMupgrkQ3-37bhz4uF+HBDIpZDe1Jx8NBxVvEMto"
"XYlEaAU7bYFA4eIU0KftRB8lAMteGdQWC-EidHXQVBHFBQ5NQMJdoIeiiiN+TzR9cOIIXbdQNGJIAAPlGJYLKxhfPPlSYOEvKbCjjoYo4w57pZCTspEsXPf92gTyAVMKZTLMcmJT4qaWMqGOTlILl0"
"4hamLBmoB0dygOhglWTJl3lPk+vWG169QduzVRIqz3FHGByqLuD8sCgs7MDih9eGlDK10ljEWEuREc7aNBql5LDhH--bypY5z3Unh5DPlz1TGGv4+tsqkFNRMkVXUkT--4uYLhKjAxOXQCYMGKSt4r"
"-kXce9WJ+JRQ14mnnAYOkEzEFST0awFkIUrQFXNOekxxuiSTOFsh26Wur4Auctv-PmOBj1jt89OIfhEYU9YNaQIOCTYL-V+HjnLBrTs049l+TmhhZLNGySWGn-08YICcm2HyFzAKyLZofWLi7UcRKA"
"gP+LbBXLOkWHH5eMJXqGPpBDJpoZjWXpVsyjOoCpSjJNllYaOIkBiEFuFrrZmgky5VR-9+XqoWXDcQwNBaiGUMofjThlsTNlgqh8jShQKoybgRiyZ9aoEd1CBQEvNXlArUiwexaVqa-KRh78SBG3gJ"
"kcjo1AIAJjgs4rYnTpwLE5hMQd0n-qWV2xDrxQU1ASlVVjJdkzUQtnESiciqgAj6pm8qwmPekXkMXuwC67IOKfCKrRj-xZzQyraSDDFCBtuDA-CUwMi6MzaYyQsgQABFwkOzaZGcEvAL4yZhYqVLoI"
"AWETQDG9TGAr01GtFUrNlVbJWj4csbZS8EXTyoJcsUNbS8QNTLkbAggl4SqNxAkgjlrYWDvq+aFlDB3LGQcEPMg4PLYeUPIlosJklNl--3cFhKEosKo8PCFAQMkQuFo8KiYTx5Oqlp8aAZAf-ThzY1"
"cxqXZSv1BZ3z7h+QcGHyo7TqhxmKKFow2whChgk7zsUKoLJlfTIuMSSDRLUMR8mLmfraYahCzy-WIM82ujlidzRkyDF1LeOSF6ykC1JFohiDooNKLaKI2965S1k48NR8EuIRM6CqpRgtV1og9UVGBP"
"Lo-4A+PgEkBFxSS5KX5QFeS0MExhqKqK08BNHzztMckaEjMMB4eXGARJeDZBKdyNbBBJbyghnCtfPEB16zAgiYYBRqrRcil1zgUSDUIc+lxwifj6uYeyDKEZ38BPUigRwhaLRv2RsyY---CTywiM6a"
"pGi0UFVBoM9JI6IGfEzCQjliUNcr5FA-splbxW0bHLY0fRmAgwQuKXwXRkElSFDqcGycSn+1XREACrmDIjNzQWdQra1lAZ9TE2l-IptVLPDA-HhlY2NvKk+bANoCscxrsg9i4-AIE0j0EJ+By9HJco"
"gYGJV1VKOd8STHEjSwmlLMrgpnKc9hxFwVC1wW7VDgx7KvE9RTJl4gAETYEdKsjqkKHHJ5UJwiBoh9TlTD91AMxcDOypokxNT18vE1k5FRLZ0hMnjONgC52og3-Z2I6AKciZF9KDJ--e5efm4T3Ylu"
"tcqbGOIlsC+gKnZiJBWHZHlIW10oV6XNM3qAg0RH---AAMpw17ESnNj9zxSmtt6JqgZkaWovReBmw7HTBnkX9QCxx+aLk9RxLWbK4SlbNtuT-msrMRuJyyMWtZ8gj1NB3I1e3GsnRyOfP6ywXK1m9k"
"Yyv1DW2UrveseL8XLAoeIpIBIh1pPTI9JT5JzY6bG9aJPUM3uBl0Occ-SZqkcnrY3asVDLH5i2Z4p4S8+0YGxn9HE6GJkGddRSUhrnkbvZZ2BqpfYXYkkPzFsUkQRuDILADbInFkAwMJAi4VC1goLz"
"SWIIM+GyMEmej5c3VJQx0mlJA0yAcbhCUUOVlYpiTQPEDxOnZTjWCKAQIgwb0A4MDKZYKCszTuO64iNDM07FwbJHZ-kWA6R--vRqkYir7WhkFzMgOHiKJ+bgYJ8-8aUHxYKyuwL+gZpENdZJnywbEp"
"12JUY0s7knB--2vB0uMFoYAlyhxUz2gpTo0LKOGJizMUGPdN08CQfIiKOjEiajWWVUTrRuCBomydfTLJxfB4AhKOJRVBpB09aosasimSU5x3--MQLEU2bG9ymu9nP8iGIE46WNrcOgOIGkJRWBmixU"
"eFi1x4EOESRpGzTJl3-dTbVRRYvmi6VrGrnqgUmZ48tvIEh--w8VGoG4bToN6MBAY87HYYi1EBHRSdQjp5+ECgKR0yD2bZGkN0QRtClMyh1Y2CBeXA8SnCvnb5kvOUqFfUIISHq3KpcjVFF9+yfycy"
"vTS2JiukAaOcKimaJKmgp6kvQV2amP-j44BHW4XFG+HHElti4GKqZUjLhIbVGSOpSouM4AuuNXb0wVCEBgZACTsGVEmCGQ8HbwYECOkgRWSFIwQHHTMY0dQYIgBMXLAKAQPsmqcRtnhmagcbm3hIJi"
"7A4shaxpaDWJe4CsygjbW289RggYaEmwN6MiFFAIhGRBICjZL-8amSHj9LB30qTdQDFOu3hxEhSPmwgKcBCIYAgAFQgYKVlhpgBoI8BHC4BYZgCRUmA--jwhgDcSZTg0DO0dDYRcDDLSBldRuvQwld"
"Qwi6XFUWlk1MNMQ9YsMj6D-AqKeNLRfqw5OQQXEUVt4bIsiryWOMiqSueDIt3Voh7JVgBNDU6QRcNH3VQRRvRebCa3DrAwZ0QDGucMTLYYiZlh7eDLL74jXKsWjpI8oEmASVYWLmAgBkwnNA5RJrau"
"xIiEKCQnIkFCuNMhDk2o1uDFBbe6h4LOoKgAhElqCAZCaQZDSCGdCNUYKMKcbRYJQk1NPDPBRIiQpu3fuBhuPmNXk22kYmXHEB6hWvanEE9TGOFtHzWbSjqYhF+hcPivh+LFQz9wHLnobrTEBR0xC3"
"MWcFDTkfnhvTOBv6VLDgkTAGwiKSMsCZhAisEsGHM9BG+MIywIN-8jBY1eExDkuGXmrbwf-0OXXR6I-KQwI3HyRrZ2zrEYkBlCz6epIWv+LEXzaWGeTin9o9SbUCkOc87AqIQuaR7C6SB+DXyJPVvs"
"QKsR0Cq1NUchbQ2JDD354nuqmmNYKDpCBOyswLItGtpMCknZnZd2gXRRUcIfBNdASWfw5mXKzanhnzOg5GR0Ad2VQy8cKHY84BQbAHYhER4LlZ7--gQSWROES7aVYqppe5F8RbNgGMUThzKZg8ohCS"
"SDGkjzsmLHOE3-uqEAqhISCikB6fRQVhITwfwhpjlTznCQmBhESFAtTj4qlojKZhNf-6-VU5qrdoTZ05E9suWIYb+HN3bFjNhCieCkscJgDcFjaI1BymoDC4qDDvHJ+XbLYQXWIpnEwyp4sjK462Pj"
"f-TtONZwkdDwAFA24xcKlnNqEBkV5oWCvDVAilbGOihu9dGWEIcQl3tIMFxh41vVV1kM2YeAHD7z61ErpTGWcEUeLlDMIVjkRfRj1gUrBrq40wUARNlGh8mTHKgLOHx5xO+Tc-UKjw9NEOSeiAAKrN"
"kC8gSnEpBPqGkcZX0SGJbNkDkayUtKWAz3yMb+LEMq7kHZqgvHp585D6OF1TKz2qlsXZVV9URuQdKKJU0R2IYYn8iGdSkKDmMGJgR9aUktE4wFAIoq6ecQIxA5Dpyao5lK8IVgI847jjiVwzH3RU2f"
"DZEYih2BaIu7cg+1PXCRzSMW3FE-vUdJH4BlBJzWxjK0M2qkigkPxeqecUrmxUdh5CmYQzYjLMr8pw+nyhigvFgWV--zYfJY8M+YCEEjFEmsfJZptxLytjh1iNfBxUWD8yFepUuOHsauAE1QAneQUK"
"VSYucx+okgz5omVCBQ2OrCPaGyr8TLAY6GFo8iYwih8EGWosDQRQCHPn2zquZuic+iUQ1InQm5pkkBgF8qTYvlxOnFRguUqk4llgWsEuSHzcMNCIUkOTSQYocCFRVDWyT6CJ3mKeDYyGfE--6BUVGt"
"TED3cgVVubg7ED9ssaVUz42q0LiBRYsPSHlDJli7vBREbBQ8NGHIHJTDnRgRtoOhiBktDGoEUChg4EgpJSgbKeckny5lxIIa0EBn9wNBu8fxSCqLChKJA4vMeEi1yx8Yiv-7+sg4TwkVnBIR06CueP"
"niTVdSxDd+ioybJK4uitAdu4NhTzBWCzLCSd0k9LMtG9ZTEmTyAUslz8NZwxpcfSgHjNMZ96PRih4kwbAhRJCOgtRH2sEiTTDGhrphtVEBCKn2gKvcKLkMaxEonNxs9MlA00AWTANSog7+IZANuHbE"
"ARupsyAm6cVx0MerkBxqzjk8PIik7C8EjDcpuRDbFYxKmoY-CQKYU6nzdclgpRRGzPyZ5Rlg1QMXN9tFK86PC5DQQhJiiHjYOOA4iyXJHMn7mf1yOfOgYCasC0BMEHJQUbBydc3zF0CqxMEwfUssUI"
"GR02qFQcb50M0mQXo9HNPIfkgxIm7-PtAteYbKGgswPdZjZgigAKcdHwSuqgrqpjJ5wpmZFInG4yR5ClsQli2gItLGosInRBFTscFkAx-Hn0KaZUpKpo7ArH0IGgQcZCAAoQqWYoYsmVaiU2rABI0V"
"aJKI1AIwI0IhKD02DMhUQ4-Xkl2FsYSAEFJIRNu5xXCTcC2kFsCjs7m8IgLOSx98Rw1UKbR4cXWKqV9Xn1hmSkLyBuegGWB0YWtCifEKhubi2GQGjnzVNRFP-2pQAmsYdGneE1OkSSzJGBFJgsNHDh"
"t5MKWUDhBFk7mEYQGcB3pQ2eQKktKyk7OUtFyKcTmZ+AKoFRre8vQoT5N9dAl3m7TmtFr4gLZW0TJWvYUfN+DcWkAEzAEO47KsccD6dAo2zgsfKsGXQOWAR3mBzLxZuhr6Vd+SDcapEzxdaFqOY069"
"86b3EXZ3gg82NpxJsT5nsQlI-mKzGGPiufxsILBIvYxAfb0WZnrbu4ccZewZHlzzsGWgjMG5n-8WVydzz+l+tscZK1okcZ-iSVPNmdKN1wNKzy+3A8b0LAWrCo+MYZ7dXC9H9zYGixiYFWHOhl6JbO"
"zNh-SF6BLMnAzDcTkI7+BRRmZOdZ9Kt1gOP9HnTOXmYCj7XFbAZt+WvOv9jk6+5f--B71Kt5-4+zAJ92TwsZpnRA3WeBvwYsMkp3Nk0AzWMgONkFiCA6so5cYxqKNPUC1EEqGaN1w1ymJlKCeWDGQW"
"tSjhNeVA1UXJm4KSZWmLHTSKKAljscGIYJkdOC-gGbynjK2QAlXTorgRoFvBTchrWBMZ3RQ+iaVMG3fcFT3DwIJgr11i0Kq7UjjpySsAVzgYKSVFB2KfB05KzWR0eCqzwEhFSyC9wsUY4BgYuAZSNt"
"GIjWzqaeAAkVjt9mgLxmeJiMelbwOhaZQuchI2PAMDgSSJDrwKAPMds4vlRopbB1ktYsgZJc6Tkv-2oybXfsHQiOj4ZcJU19pLIU58uLQi9YFZsulP-5nGDoEODCmIIVyaQxJWCCQQPqkQNhG2VZBy"
"o2LTLTp6MR6ep3C50QxwpQMCmhVLDBnwgwWupubfG3zK3hQkcDhlkZ8EohldLHJZaNJIFFfWL7grkHiZuctDwyKxs0TTaCTDGswiu0LGpQQDvJGiqOAp00erPQ5IcyeKoDftjcY5UBz0ZJMWqQEFhh"
"Cm7NaQC+qAcXh6J1gpoldT5D-9w2YoOHeprzDRg4UR5hc7qkQZIYQrykxp8YiOHJEaIWtlNseHPCxwqcspWQxmsj3JpNfULAwGSwFfOJk6dA1cBR0W6DDXryijKdXw5Fe-SvAjE8oruOG4FqkNyMAs"
"HySZJPTWHHqJwakPU0KGGnkNLDuY1VB8xBip7ktvBHPtfBGVlNQUVTLLAG9u2mKOPVElUTUshCQWXhFa8gjZFdP2lwmR9h6U1PnjNhP4ayYP-ThUaCQSMkJScphyS9CUjtGjJOPU3leNNtqO0j37i0"
"TSS1NPah4zenJcYGWXC8HHz28zhLUIZNRysayrBFbmyWKnIxVNGnhUPOruZwrLVIWLb1fZuzovPASxocHjRuVpuCYqjiUp1WlMZlMSKrJA8ET3SjwsQNrcPGGB02gigjJpn4R1EvxMWy8UF5uCeBfC"
"7Z4ArxvDb+zDsbZAwHVnbR40GOzbBaEazYK3WEt+YiJ4M+ktQBievZ0l-P6jEyzC6FOR-VF7z--k6nHKUOM1Ssgb--9UxEHHF5p4ehiLSSfR6CQ3lQHghapg5ll7KjNKR3qYLDnoBAst74tTESBSnW"
"pbe24CpJVUKhSAbMTHbqMcPWhTARGarbkxDlo9f0pt5B50vJMT7bSQ2M6GLL1BFBEMNWAsp2sX0VTf2jgEOoCyOot+WnhVXL2GUDwhgmSrSpg2aA8BINXspNxO8fZqSJc+KwRMDQBF2yMIhOxVyfNC"
"HiXMVHLvPOnryqPIFZ4zfw8XySpobhYxOZZrmmJzsa+Sv4JV++RMCxweGwQut4CQkwqSZSB75CwjQNF+FQEndRqRACC-8OqyKZnAM5gzLiOMsowT2CRs-uDwb1v5WEP0V2N6Y1NnzEFitO3Dy3gmiS"
"ax-+9JChKl09OvZFtXxOr1IW7JsmE4HKtgw2SwwaGKM8RdIjWDt7LnX4WaECAMdBVzki2SIKVaDoKL2K61ru54p5yVkUkMCYwHiUWWNXb1Mplv8yaiaF84dZonXwK0jrpILbzQlpVIpqlhMEzPyAOW"
"2MobgSPLS3KKQIAUqfTUsYvB46D49aLwq2qkkKxf2X-vZfCXNU5JJFUrcMLGPEVlAwkEIyaETslDEfkzPCLT5dFlGTIgxeAxQH5qSCBWRiPJ4eagDX9PpZa0JD9uABloCBBI9TZRbwXhAxAlvKQGHn"
"QrwZhKYWK7UCmXMVUghl09tPZ5BBqZTswhpcHXSDPcMkxWFgA8CggpHAIsYONJqNywSsTp7vTUJMDxs6kF5u1VAeqJZ6oSEJJRXJzrJqENwc6KuPwLxPGZPnf+3zF4CeRYY2vss-OefhTow4kz2luU"
"iQVCJnjkpT7iCKYevksBMSUJEIADToaFhnhzQydZg5jhguSnVkMW0zV4cBGn0aAV3NsR2wrJQ-xZJZfYFsEiIZxMFv-l65+i7xxEkWqSWuGdjDBcKc62eiYJd+yBs2yhV3aA3cAADH6iDnhYiayAjy"
"uoXYFjJViPe3BW5Wx5oa8IJgteY2FNRFdJCphGYWEPZ-58W7XSiXMEanuTKy86yJKTk9YJN4BOSAegF09Lfv1pAOCw-5-x+-OURyokBI9pRySQY8i--+xLZJA0ubksSriNlSEzkgoiZ1wAHgXSYyGv"
"NXSq3TEquyVUpXXoOAxeIKqOlhqwpUUA7a3JptmMA1ZDssv0TINpW0Bz2CnAz1FsQ34ceCyTIIGQ5avm+I8cAjDSkdBDWiAemfaEkxuYzFZCa0AGC-25OUoxCpUwYTraedx-j9pDWi85GSrDAjKplK"
"1bs0JPIcdAsFuYVDPf-rfyhY+6YPiIs6UDgYbLTRZGKWy3tI0wNGQeVkG75vEPzUly2OAf-8OernyTYYBUD-5lDJPxAo7SsVbKslNi5JSQHGDoTFVTQT7WTsGjIFeEFbJTDr8+wVETxtAtnKOI-gVy"
"0OKHpDCTGzJUKpa006ELQDVZZk0TEsWCI5DCYVKtmt3REbzISCaFtJbKzxY1wZI85mzwvI3uWZcBET2yKxWAwx4Rs8eglCKJMtHQoPhV4MWiFt25BeV4a00RgJ5JVSJHGAAm7auhVd7nAF9bBa3m2S"
"gHcpApoS4ypb-9LJPWaFk4JwJJgqv4mKVcqwGozaK6IJGjKoRxGWDZc6dEEj5lcbspIAkxc1KezgY55hNDApf+9raXISbYFolr0lxACCa0GPAIfIeIdbFia0Y2mEfcQC-aDIyOiJljDHMAefCzlZB8"
"H-62sElWU1ADgYWEIdUBTEYLccGfZZu4qsAfTh8JbMoKpn2I4KlzxGAMNnrKxStv-+WWHkSeEwkQHr4SjPAZSuTi799PNnWcBa15nLfLRf0rLAtKDopieWkBKXLQxrjcbDfUWQMXiz+iDQkQqjvUno"
"mJbnZvXG7XlDv8e+wi6EokghczqzA-JE7SkxSsgQLDrVa6UPFWhjD0ytinTg6aUosNms-3kEwh73fQb0nbSUQ1J2Rs5ef-38m6VG5CYL-HuLpZtrFIANJBrLLb3FbrFx0vqT86yNcAVUnOYnrYCcL3"
"EN0SKUQ-ytTGR5lrhMGfSXEtOKD5eGjpgNBBuPxNrjYOclEYamedqQCxjDDtnqKgW8wEdcjTBIoV2iQUBeGa1G5C3TPYc+hJFk+AmU5M6oOBj8JjPGzCVt+Bff-m46Swi9+FiX9Iqj72GQioDYStDg"
"YGKrKSg4w0cYiEyjhZOUe1U9CGnGCSD54xOj1kSttSOeymNpDYTBRxay1bgrTPPMiReJtuR2jySE-FwjL7XDkGhQBEciBJQq2W4CKQXEzHPJRmFSNv+bTPjiOxJZ4G1BmOF4SScR05lShGgMMK60wl"
"OL1dZjIiYh8cMy-fS58PJxR9U-yyGZhNtwlsBVFHh-22sbdXODO1yPr47hjmDeUEdUF416wGBGVRI8tMRpCuPTHv+ezqmTpjrzG8tJTBx5iaJA+aQWmmOEf--9fiKOUNoTo0fqMnvLO8sc0sSbU68s"
"TDYMnnMd+f8rChsW3AOkwRVbsM8agjJTcw2EalCfQhMWhQQxiQSWsUCkpxtyNa8301jpqLqdSklwRVNUm4NWj62A5TM-0JAAuB6Ble0A8VBQItaWhjV8bzT+3XBpiljhYr-p4QSuMUKeAlJxAKwMFD"
"fWFMxUHtuUhLibSIOyk2IzhrYRRDwdvEyiqBWjGmQyA7gVMhBQyLg4QF1HdHCsqvzjuqAa4dewnbbrGMyzcoXis4Fof3cfC+75Qvvl0u5iEl4hC5OM-45oaYBVdxN7BX7UWkIfwd1bMqnpvSSp8nWc"
"krwNfJRqSZfK6Y-hBsY0e08gs+oJ+I3DR0UjITH--6SCFQgMnMJazJ+J3cU8nZTbDqKIxvXxDaogqrwIfJlSxZjw9bgicJGjfb5VJU+grjUeb2Hh48ArbznQMYrjYqQRmpfAkgUx4r33otSq-hsxhl"
"pZE6PV46Mm-p+8adpgqgrVKo2auWMZUca8LySIu-jvlrCs4mljKKUWfwZhpA4ElH0JkD+GGsZlLGszLT5yCOS5sYDQwN5FYX2X8LaFnquMtC5-tBK+dxNHw8lBimsHad5mi91-6nCOmIiUfZvm4rKp"
"qQN5aNj+fAwkZpuFrHXXRSyEwrmcMcsW4hTC6LBCAxZL47I+BPZhg6DWLm6TSE9GuvwKWUkqKUh40fr-carEPQFVEUFYeb1z80WEtdFlvLyIFtsTkBgtBnMcvd4Ac+H-lenVSRlfFpJ25ijJngGmAE"
"xyfnpo5hSMQ2hioiRD5NZaCW3BRmQOyIOmmsFNdPcHbC8VJqqurVPnosetrZKSwVNmMePXv7rgZQvDU6BzTBka-H-MW2EMkDktjhiqAXaPivp+ScgXX9oOY+QWjcUMipBoYeNEeMo5LO5rn5bTUCRZ"
"leMLBJAJ-52B1M1m4S4w8L1cDjqm4IU-6JEIlarffNhy6qbEK+sl6m+KKmiKzBwl7DIiCXBCAercqF0YGmACgBHf+l+B6u1eCMgJPgIRgWzaglLoukBwSJvM1RlDO4azFyFYsqAsZeLkxEnyrDGQoG"
"bScygg8xRTEBPrlCaitpTlTCUzAVT3Zzf30wLNDCGlnIvpnhrD0YzmjqrLfTvKwhQ6KOXUbg2zoAzzivwFFvhoR3pNxYHxAjWXAE1Tt8xvArpn8lDcnjsyIiKBM+KHJ4Y9A8NSJMFIi1c1Lwccj9PZ"
"e75lKltOYAtlpBEzWSEZpEJSUmrWjG3Q3CxZaaPIznOX36Xn8uGfP+X016+AuK+PAdMZxn-86IDgzXWY7Fa3gSmjN6Bd+ev5vWgpim6KzUQlLvg8lVNVK5u0BKKtJOURzl6PzAHqD-Yri6OCbBJWYq"
"JYE2ODaRAgsZOOPdRk8YkHhXy7AD4mW2Cw25IwW273FSdhb0n-4POcQOaa+uiMDeZl1pSUZGw2UFCrlMq3lJqqvyb7L66MLaEWW-LVzRY+ScEDS89prRwgDn0kiY6APGyBLlJT3h6IxAfE2EjuQkrb"
"MJ6EigtIuVKNmkgX0xHTSEfNwu-ioDbPp8TQaw17gcEy-4n+dBNYlt-DR7CeaG6yWNWNAMZBhDfItsc0sJDsVFEYICo7+5nv7g59qZR+EhUAHDLfwoHvL7AGMEZ2kDWeYbVfyoeoB1ZmwcP6ECyxlZ"
"kzsBvrJYmNv2JnspyKLZ9Z6tJ0F1huY5ZZUfHDLGpRoXwO8+fsLq4--08V9HQYA-IyBEsfgBoRIWPBbvWoKV8ZqatxyH4+IrYSvfXTSyiFC8oDop5Us6MxZ6NVFd3wdmklOUupJkUfSPOLC2pl4DbR"
"rCG-sScTUQMJHlv3Yha-akcFuI-tJVRwX8h4oJhAYxUqDCg2NnFtFVWENxSWfitOENyE0+opVrGwMH-TVi+UfrJKYGXkky3trvevjY6a8aDZVCZzsYSd-9gKagQxwB+HISnaXOj5HnoBwECZKgM102"
"eKa+91bAlsGNGW3iNuSw3D0SzvIrjL3z6weOGFaebswLXHRV3TqXUFgESagkBdeJZrr4FkuEhrYeq4qW7PDOIbkj-8cmhMfoLSuke7E21oQXZlipz2OezB6kB0Tm4ya8SzWMCFUW1X1uJgGUTA--4n"
"SW31weDskV7vCdLsYC2BAlyXQ4P73CYM1JCObpKLhoI9p3bzhAUw6hRv7cN6fbHIG2SPYm1lTFkW6SCBObzhCcVOF0nktSij-lyi-lozcUKYNUxGFwQIBjjU-RAY+PoucqFQEsQxDYpewGe79tnTw6"
"rnVhlggqBxd1Xs3YmECnBOW0qEdZSGK1TgE4-w+S-VoYzy51PhZ2XgJvonMkR7oUgfOPLTFRrK5xV9W78ryUSG9Q3Zr4iOlOqzp+ELPCDqGQQAIp-53pJg10A+Yv5yX+1jMVdRxJSvoFt8isPtY5YR"
"84GnHQiDmXV1Lcjz36FsFWGglfJqpFUecr4jBAf-JnxSvJSWWyz57Auj2aE2wC9lEsryAZ3yed44lUQ2C1kiUQ4R4s0sHRcguWPOdg+THxtcYtNEsIrcZzspwBePugwoJrjwqOKILAFNn3q46ZhJAg"
"nfEGkK8RBnTTsXByBZ0X-uISWKWNdCG+pazTYuPkgu9oXV2aaUBdR5PnkQNMjbCcEF-x+73Xey6wsYyE6et4CKQ+9gBjTB+GIOmP+4O8ua3nJSRSuqyjz7yskLtoHypnhCvdTcDWd+OhpYOgXWEQip"
"eU8-ESEzMU2StdE7fXozKVjX4qAhFEcoyoeipdNfbT9jMCn0PVXYqhnIbBfmd8DQ0N8i3y2XgO6cYFcHNZzoamrJdDCHK6iMBJ2qC-roDx2-3sQ6X5yY6dDm44PxUNJEo9f--HR1BBcTwqL6SqVBCs"
"N4hdO9tPC-yo0Rbo8xsrgzzKotyWetDouuC7i92jFYoroglquMJoGiTJUqqkCQtd-epiGVY4b-6+GNAelnoLaiMQsAdTwRwBWhr64cMMLC4J4Orf--EBA7sMShinMY3ZLoLHTyrmLiOwER8tm+7gMr"
"1fPtIcZI6zP1VTjFOswmzudcSI1sbaf0LqOS+qjcettcIQlOF2bL--GbREfqPBzU+HUnjpvGSgWFOYjwXFNQYI5ojdpLbwtU0YSAvDUx8fiNxLzNI-nq7suspUURdT3+3Ew+HdSVHRtGuJCurAzzRP"
"bWXDYylbcMVQh8Z51fahnrCwKO-cD+g6n9g88TTBfipYW7q95QZRgS5ENpsi03CG4jWnyu90JRBzQLnFQud33yLJ1VYTY-iQpGAd3f1GInJmV4Qt3JDAyQ9YkqA2IPSK2i-lYzaLp+Evs0bcEgkGmi"
"46K9i8FQ7T2VqSnTSPz3JcDxWZ2MPKistB+wkkm2fm80JwWAtD7ygwOJgKWgChYf60R47wGgxPs9Ph4i4tOx2Pk+rh4QeqoQHJ3QXLXgPvW0pp1dMm1-IO6RBhxZIr877OgOkToHxnT-lVNMJKdAdx"
"xGwJZDrh9qn5t59SLybpDacRgP+ZS+SrtS6YtZfupLTebLycNy+sfT33Lmz1TNiSxslwaKH6+e5cT2MYroib0h3hMjQcurso7gfoKBhSi4DN-jp2O-Z2FJASwVEpZ23dg8qV1HVXePBwtXvdEFU4Si"
"5+Lk+T3f1eEmNBhpR-WZOzy2r6MTEAkQzYrZ-+i7M++zNxtUllo4rlpjHWvX43isDQvf8RcML0WRHaYtDGiagRFwv3pjBWltveHwGcktV5e8tpmUh-MwuNvvdwgwoQj5LXchbY8sUhMf1GQpNvi6vL"
"y0I-4bGUunUT2y6bRrEggia8cF7lYcvB9Jer3MiOy0Hk-qLI0BdHmBu2QoiW2LbZhIYPcNKamr7e863ARegcKbRNYQ2RQAIlkrWiHiK5w8Hjo-WFdxYeGb289kaCsk1XRtubdINIBxdzohQfY-enam"
"eDfDSSinCV2o4SFkiyDBws7dcZqXMJrVZEhoN5EdVGjuegcwcBtzjIXsUOfZx7DiClhV+myvxdViSQjAQ0AgODgMnLT8Z9gRwSKEXWtRCR3l4VLEk3ch-IL2mMDR+baPE0Q5EOFb-n4EZdG2Pq6Smk"
"JtvwAAG+rwNtw7+FhNHfCxjrnss8MyjjYEqikfuzqnxoXehdUfr1ibfZ4fIk4CP4CggK4zHDL93KVzDMclZSGyd+GPfweCmm2Eq9OUOLoy4yzGDGZRPQJWtjk4LjFmQ-BzQ4THQ2TnyLuESxK8joOz"
"HAoCXvsHNajHEL-iKYxmNXTeZfbU+JiMb7-Is20dNJQV5SEfCTyTN2oRDjMVFf7N5pZSSwya4whKZPyuT32AZ3wMMaXYibvhTMd7J8f3fm3FNnIzwCmfNQtRayR44WAzUWkwLsf4dpRUj+c5hBCvn1"
"hn7n1Y2L9+F-VJ2KQg+aww3V3YGCGqWeGYOtJRJpphkET7g3GSKvr3IhOLtpFxDZy7yfd9oRhheB7AS8-hItVv-9Cj8KLLBcRMYk9C01RjLMY+n8pGAwSYc+9+hEYAiYwZqelXPgJwt7ODTVkbKzWe"
"Q1REJeeJa1FLUUTWnqg+ShcY5DWRvhqCpJS2+iDYB3dXUFXDHHBrBeWyEtFWJK+BXhYB4GQ0aPRUznI0Id521tLRGE4K36S6gNCCdcN4A-EQy5+fH99D6p5mMHbggGcuNZK8OKWdHBMCY4kx0RCcGW"
"sNIYIBpJ-ZNut5jHoihKWXRBFl1Lvn-ZKqYZJhOOvgKOooteO1ODd29V+qCNyx3Y8VvF1TGsYQ9iFH-MkMU+gOkiFGGVYCsoEbncHSXidr0kvRcPwGX+B8b3xt3IotBhF39V47BNuvVc+OPwHbXt-b"
"Db686WxniAjcUCm4sqpZ+7BbzcTQ-CRXo9ze9hrgjvx0gBK+lHuTld0GCC8Cn0QsRCA53wkKB9DktK2l3gLHXc7pDcNEGL1lSbO2Z2n2tx874bjIezxJJyiKxsv5dlt7vUdl7OVt0hHmJCwD8+YrZB"
"4O1uxeeu2RF9BqudqliHCGqcMxmY9qn5RSjr5D40pGnhu4gW8Jr3sJdpJffU1pGvSL7wteQhEg4lKjZeBy+DFVSqI7khits3vMlvnLhNs28s3zgxlW7veMz15X5pL8XpK4xk4DBbqk2ePxiiCnshio"
"InwH3c5P6c2Xmj-4zLukfpvE9ar8MCw3U-45FI8X70lxcf1sP74Or6HVQmk5y1cgp5PJYjQyguWwOpy2Sztj5nWTeXm9tiJHGjDGRH+UOspTUeF6ZhqKC00t5psmvwlx9JM6AbB-Iw2YOfF+NqP-8l"
"QWZ9PhE+XIjz1-vQdtIMQ0X6-kdRCaYf1ZxQcuDT2-5HWcf7KS0XwpbXb-rpyCxLuO+g-IdAl-vbyBKHN4B4zn38TFxp+l5gNxFGmJMuI3xkLlTjo33Kmn4J7zlrqZXxYyloKMO8ueJkGurz6Mc45m"
"0rqaFaleK0qGszVxFV+mpAIflIBqhvP77psbJVA--Dhc0BxZSiJ4xXiRCKIijiHbNuqozcEbiwERY-9NCrzbTFIHuq8OgmOcBwZTZ6YyOja8cTyIaFlIL813JYH0SqIs9dLBNl1oPHZAKX4aHv11Pw"
"2s+5UBz2QFUPP2TFj4aq0oMp1E3YC3qWqQZzzugerNStRtA8G+GzBIeYkmP+B1UFYc+cifGXUSSlzubMfUBdFiT4aCiAh3v29M42vmstrK8g5b2Elt1tkU9gmwaVKirhVgOMMzuttxzPmMwPDHBi++"
"2SQ8gHCwByRDS8tVbKiniSgY+5zh0VTJnGWX8m6wstbR0xOSX1vBYuFhIjCZrNvOvnhOZy-VTTSQFpLJBKil0jfNPkTBgRBGiQxawiizoOwGPKoNNlddDRU94-PxTDTFJJH8vz3JkopfVyrwjKmhql"
"s1bLkFVrNNK-n6CqzaQcrQQ-pQZWnJuUkEBAvY4odjt4CQUj1OFJuagQ4Zr1lQO6yiK2t7RGxYcF8qUt1VoljY+wOJ07r8PJFRUE+tcVzvn1XIWOff4JSa18fgQ6KCgzgwLs6V8SqMNcBpId4dp--5"
"-Xj+rpsdGFsmgKRno6+ERPVDVmSsbCMGaKYUyQbM6FhTKqThg+FF5WSKEyQNIuhgCLrZ7Pu2kR5llxeEiR0rOPYjLVwnxAiZ5E1vTeWYEUkdmBTd61k3QVUDFZ2rGPGyOXsipXvJ5v-jejDorhD+7O"
"3yMjq3Qc0Zvbnw7S45EYCPTV5EQg87U2zyMbugdMChV6x7zXJweAkOT+XSAEr3Ji+eQ1DrvtlIN0xSbJ84HFKmbtUjg9ZpxUn+sHHL87Bg24rE3ZQSwm0+WCZO29RkT+SmzZOCjdMGn1z-BtLJtnhn"
"NqntA5j2dS5pYYMeG8ESkc2PNR8ZC55muIgkn8Tw6xbTdMahkSr59M3+ruQDJMvaspLs2hA4YV7UCPHh++JfUz-fBH7e26uE331KfQkmmoydF8WOlczHkqg7SizHieHF--3flX+BT3Qw4PF-hcNMjm"
"c9mmUFy5AZ2c1EvoWmBNBq5VQMpAiampA0fmQ0GLKCmtTEl3ydDMg02sPxherF2aK2CKVsELUmJNqUPGz4JpfJ4+2mEKwmNeK0qtCHbJIEeAHRR1EvlUlsUMOJclRhK+OFwq0Qc2UC0cINj-4SAcke"
"ZRS5X6NfCUb9QG9yVQrDlJCmQ9KzrGLr50eRc+z0zsZmSs2QbGjMo4c6UitNoFriGwkNIlPO8uZrZCf6KeGgTERUsD0Md7---fwppBCYuJJXqkGATHg+cMVkUQtxdmYOOTwSLXizhfVyVxb4CWqwIp"
"u9jHgkQ2z2cDOScClAt26o4NMgpos0MUUh2CJefjTCxAwI8PMFa5cyYRKAw5mABqCPmgSEm7CQIzAx85oluAYRCOKRcYIMUckcILmKrQE6dnWFgq4uspI3ewTIraAw7rH2Z+GJ6YWZXjSG2EIE1mUC"
"VoJoR71nPR9iVBjyHxZHDrV2JgOPS0xMRjzUWPmoP-60QmhMZIQIq-Onkg4tcYcOxHPW523fv6mJphIaQodSIRZ9tBVhKGViykL0qyqYYghCO1BwkQkBZUbYKmIOoQlgNckM8iOkCBSCRNW6w+TYw1"
"2cyRYaPFTGkx5Tj0UMeuVBKtkxzkBRJv4UrWl2OScmqFDHHAgNGgxzVKkmYXLZo-eQbwWsZS0haEq8YshJJYEfDwEcHQQKmqHjJQ5jSsdxlzGDR1KclKX3uhJYQEdP9eEJBH7pxFD4CBWVwQECNgBs"
"WlMkQDDatZhOotgg-fi8Ii-Kx0ybkQpU9gywVeSaCi88vv8HGVkR--x6-4EHNoaJPCkwH-5ccAHenrI8IuSVOSDlWpsvMhM4UFi6NuZeJQmclEenvz5SQLOIgsVhdeD416IdJIpko+tlg5PABGBZIz"
"gw4E9FqQnt1J-OYeJ1bQtJD7NKABims6EpEOcbFJbg2k0JQRDgcmj42M5h5BLpLDOQ4PIp4iHsCKIFEuuMGN-+7INyYwZKpWKNdIjjYFFNKiQFsSFEpPAKMKCXBoR2dd27gNT8TZZoywCDoSAJpOoU"
"zcccIlkohQPSzcMAAMZ1VXQNUs1x98cdHAsHPGi0GkkIM+U0UqIKf--MvhoJSmZvg+uCS400dJQ8nVoBB9X6NoeWmBARPPEZfr2hZs0oqMDH5mNiDnAvJMIjWf+lVxyEDThwtM-8c4r9edOpVLhecH"
"Q+Z+FDb8+sC0yBwLiCKgbvhIEbVHkL5ojkpCsITdEBemuDNBGitEHIO5EsHil68h08JotDAKAf--VrxYuYm6GAQvjoz-gfpXsQztIddLuZrDLUZug3Df-8ffJYyMS8iLKJ+IHlDC+pshshxNMmhFEK"
"WDwO7oHg+N3UNlWRTTxBrqtOs6FPRBz3+ZzPp5aCHpZaOP7UAtAB0CXv7FnULXDE1H1AUIVeri3H0lCUtrZcc8CKwA7-m2CsczpoEyeRxc0MVCyNZAy7pYr83wGO7sHZVr4wvoUcGWhxTK+t4gKHTy"
"g-bgWxk2HeWLwz+3ZvJbkaEYZhdbLoPDq54amAyP+N---gyPHgo6ghqANnUZYB6PMA5Ap51mtdhlnMTtbfQLAbvQuRYCqziP+7s2rnRTmOOmLHbMpCWy54IFcJtM8-4OMi9lUXEVHKaIEBf53lRi1E"
"Z4EodyVETZDFP3qF5qaEAOqlxIQeymAyziNUJONSicFiGPS-gc+oC2IP-+pOE62bIcE2hB2mMH5JppBDe4gAzQCIjzsKVRFYyLqyUsAwwfzZDVDFQrBBp3tpL+ZRAIM8NF5Vkc2MdlIEdED6JbbTZA"
"rUWCD--NqVq9wiAcMUTf-4KUGnjZdbKnE1grmK7Awp2DN2wVbbCkB+CgPTqMiA2IuFkm-KnsLoRrg-LWWCkBED9P-4FFxKS4kbosuAYw0YQGAy0sDbsaqq1vNJyEovzmCyJ6fhgKd2SiDTUhg--53R"
"G3rtIa7jztY5BbCAnjTgjejrmuESn-+pSINyD65tFYnE6qTUj6LsrZkQmJASTRHMscumSAsfbggxpW779yOaShr9DDnRuJ0ULx6kCNlbMPEwSx4GFx-FPDGGfoW2EH4l7PZRy7CsIWuinP-ydVkpY1"
"shGufGwAOg7nPNKCTyr3RSHKM5ktLpET61PCetVN3BonsCU6dB0qCyGlqRPcZeUpIIidhYECFXTQLBT4C-jyAtpVHIkNA2BFREqaynh61sL2XcgcWdDtysEoZXAVZJf-Y6VDi8jhGCKStLamicICx4"
"qICKY6RlsQwkApHZVhQECqihE0cBBuTNZc-XIoMH8qUwlnIb0ROPPKmqaPxdJzk5iS-4dUP-Th+MwwqZN-ctm4eAYZZjxNAeLEUlbjp2uGEiBiDKBdAnBPFxYVxSgzEjiIdz7uKPQnraWLWVkyyT5O"
"YggUkvVN1xlIMWYFaiJjJyIyiFz--Q1guXgxQdESuSZtGlp10KJpmMknTz2MEKoRelAWsOwJDhZM0yD-9cEEbGIqg+TZAMyZlkkxg4NLMCxoQZ7V8dchXT241L5BmDd-63MJXeJKYlwrZC6o0Z1Mib"
"AQ92BRYgIfQf-9rp0+TR2A6qTCjsxv8eWqjI8fBmHzbxY+iGoRmKI-zo6gRMOGbduJuUwsIcIl3Ek8qsWqZFXTaTLaHBO3ia2FyVFcOUBA7PEKk3HE0aQkUGNGBW65QcvVFrW1EAYQ5cFaQ09GUf6j"
"hS6ZU0WpapWOozjkUY63S08FYCJgOGGzBqSg4mLbDhs7--IhMI5fohTHGTqtpXLbI5moGCijJkupFcdYaQcOJ-1JvZJxQ4qIwym7pHuldzAMlwqsAAsTOJFAIcoeeqvrscD-m6U+Lg96Hlh1lIT4Ob"
"Zmp5ZLA5GOfzROt-vT8C7I5l8T4oW705k+ri2zpTQGSjZrypecWWCZ9Kno8ZW2TuXQWxBmfnvvexhpbjScDIkisY8OYuBXmw8Gql1GMFl+ZHKLzZrv-Jzr65NmLRXJzuuCO13-9-z5AMAwTJdKioOw"
"UoDe54Zh50GcJ+nkH8lFywZ0hkiWSTSK8XIOiBkmUMrSwF-V1g9oyNWY9luDvBjxcWMdVhP-4czBFyrwEuOvk4BVCJEitJTU5hmBgkECTDh4ppNiIgM0RAQNG8pggZFK0rtcLuAcrBozmHGgEgTG-N"
"xgoR5MJzI1wpjG8WBA--zpYXAfXvJMODNROKVkucEla1DgIcNX9bEgXAAzSSyPWq4-BgB0JPAI5mKU86ZHXlt3cExRjBz8SQoIPh3MSwYST97HOYlnUasO7ChMxaG3Zm3hEE6HVMx0sgKYNZBC--z8"
"dMgDFupCaAcyiNVgMfHCYMmkfqSCc2tFS0E00dalmEJEmW9bIKGQgLFUxABEGCiAtZ5Zott-8aEcCx8GEDkbnW0moIwBhsGMQNVOFpugJAUECEgBMDEyA9XHQJykENk2MR2DwWZ+znytVHRpQghhz2"
"cajk3-cplYGXdGllTxw+FOpGA7h52tuV06V--cw8t-aTWlLR8gXl--zKwkempSLMYMgVhEzhwEGDTjaLUX+vxpU0s8e4WY-Sq344G2yCAMzpyADiwK4A+UtFs0RMAuAP0BC+QIX1YFspSMB4lwMiUU"
"G+HPYt8LBtaCBVRVofsfAw2g1sM+FZwfwIrDT78kCAOT-7Hwo8fE4RAsiwsFZIwBeW1DISiWIFnzdmSYyU2QKJBc8eMj0EUsBgCzNuLaCCLHvIYRfSefHmOWkV13LWQiICSQQZCBiIaKk15OJeRDwa"
"KvwVdL7IyLGB5cepa5cH1OxLrKK0lhmdLRBj--W0VLwFScVsqpSDfkDUYBqFdfTxFwJpSd6BMf2rqdhxZv-SnioIliIWTJyETJBdC1ohisVzW5lOR7V+kDJRaTAL+HUrTIhFmoo4bs--xITZtyBaIG"
"k6-4eQIbkkFWo7ONRitXWb5PCk7HTnw5+NIEqbhMS9Kw9VmP4NVXxuMiCFdmyQk0GYadN-42gK7i0CF0mwug+PWpZJA5lC5lfEyh5U22KqSyqIjxym-jBxY2ljkj4+Pij1fly98yy9j0tOwhywv1Ih"
"NP7Wi32YaEnhVZEz1g8o4oIgHT5WnSwYsgAZHZVJOI5o4HL03DTS57bzOkBsRgKFIB9BTniX-1I7DSYZ5nYIVnnotnURSb-8KrlZlyJCVCyT--uLTuTQAolfgoCWLIq5CYTKl7IxwMZBBTKSb1conM"
"2YYU4BbIBg9bcljJSSySgpA6H--nym3RKA70PBB5qYLDr4bFn54G7dVHO7QM4LvbwwdA--6tsb-+XKtm0YztrnEaAMcKCgWY7uABFKA5jiSiPgRqAghXf-oWA8uC2Uwk429RAyQuLEXzNHJuIwXj5P"
"HlHumXFpRQErnCiZYBGhQYB5NJ4GaFM0JUT--3oy+y5nVdMzHBaC2fwhYKamRztilwgz4VifUzz7Feth285L8wuaU7LQIFYqsE+t-i-5EFoIZ90eDyEpACP4s7fNUyDFQ4zKlUzaNNykzIyzkvuIhI"
"1Hy07EL5MiDIFAxM1jmWJf8U3FaU6AxAU2U2zCsp52lDxSoKDCEd6zDN7+y-tdA0Q-0P-+-NanCwWZPDhC+tZBENYMYhGwuNN-3ch6ANLqxx034V7-y5MtQYApGm7WCiqdIOS+MXKDGtaHyDaA7i0X"
"DYOC4gTAMusgiRmIKdtoQ421LEWekmAK8Lwk3tEpBHA+jrNCj+R4hre5bt2LyxHEcMqhiHZ8MOkTEz35Hpa+l-+6Lx7QniGyc1JBoPkl2MCKtAldCBVyugWc6Ct09zEz2A2-JJPG1slUv5czscalUi"
"4XBm24UG0ISVvZTho3v4HlD8TaBITDE1lruQmmi-QT5TPHNzi-lSdZL7F3s-t8AVLb7W-wV0kO5O5vz00PStPcDlMHxsD---AALZ-Hp+HidaFrF0gcZpBqdzxldlv7G52F+kzJv-p7P1QcyctuA+KP"
"5sGfiJGhe1rA1-g8jVO5Gp+voEC4tj2pXidj8KwFqqs5R2nXzm2TTfKOYNAIXhMg1ar9-DQBEb+L5vAQ8xDS4QmgDO-Lyc0F8HjKH+hgUVXGv2SoLWHrj4-updQ1i1KUK+UpKoJritG1jjdALgfBWg"
"NMWzgrC2FDkjxnM02K0uhIHeKnOqf+kCIIAAr-9zdueUcelB0Rt1QhsGAyYzHZUmWM67L4xUYcqSc-15VQIAxlGMk0EVhnl9JcG8oSUs-jcLEMTpFUA1W9n9XRlosNqcoQNN45t-8XxsyZwMZGQyNw"
"DmCWzH55VDAQ6cu40RpoVMaI+VjIqKDixT6Tgt3USp58WmwfKxWKwqLuTThlYsLSVZ0FUm-3qf6E8IxwvyQkNh1WOrB7g83hmlGBaAPGTiHgtXLMhSyaYxwJIPHWTIQAPTgseRnDJKWnFybZzMC4sk"
"rABgSFKY8BJiJsGDHKBcDRtoRDKNJYs5D1g8HIxQeUAUKwmcNSspaAHzB+DyNBADChSLJhCL1xMyg2Jaal9Jphm1JwwFPbyfnwNUWdJ5t9Vf9yIEFvvIKNErkjG81LIZmG-qdngk6KTMRIMOICSFgh"
"082CDuI2eDjhbYp--G8GZe4LLOCQwDKrMy-BQhUOhhSxV9ZHcsbZwVcfpzSL6KY4xfZiaU4gXGBRmCVHH1-DenjWixyC-+lQK2ActILMg2X9mi4cemgRbIQdVFohk1ACRjIqKkxFr8q4YBjsWHlnkV"
"GEKWpCDJiGjbcWfcSZV6CZh6G7psYgxN0uMqBR48QtZoKbBYcDtGLMAWdoiFiurmOgMTA28SI2AdArz1YjXBhIRLqqMiS-7c3VK3MVZmJHFFZXMiR56BV1ZlExAjZU1+2wwz9mtsFEL+NKPDzB0VCV"
"5xXMQVs63qI+GT8alj00aBPwAXx0VH5mhFhJUtWEIZiwVT-PknQWILIk6ynOTGXczYxwgaxSblchScM5kQAcqBdNhNPl582EQoocBnBhmB4VZhuDOWorK-7J+HqqWFCMBsiE-M-22dXmcs6QSJ8apM"
"nwUP4hpgo5JHvfzh5dmeUPHiq4hbBXicc0uCzEnFqy7OIZz-jGBxhey7cdxk+k8LGWBMntiNXDKkJs-E0pFG-Lx0MnA48vVQ-d0ZSAJM4ZAIMAaEQ0fcBdNCuhFRhT-zsFL6BK4UoIRXiYLAPzwK6p"
"cLi2AWBaMp8lhvXumbUgx-408ERHoSNKxZqTpjp9ZqhM+D5yQjAKtigrHfE0mKEalqDEF3Bq8YU1V-+nL9HJojOk8uymwCUHmYAckbfvCKlN--Bx0ghCRcfDx3BvxiZhYcJPy6WBsF2RcHr2UpH0Ju"
"ySI0QQbtd-3YM7SQABJebqwO4cnMtCDfxbjDQ5c+6gm0D0iPRQVqzd8qSm0whGesoKccRiqp-cwF5AVKvUaswldNdaCj4enht4VhizjJpIBu1JR6oSEGVocUVYlyRcGauQk8-fBGiHYIwyX8CfD5KD"
"wIyPnErrPYdQa-sxkdcl5zDRlfsFEKdrJA5-+jh6GdOShEpLh--3GA+XNYECEmf8nDQEAwkjKfswEm4jkNoSDH4Skq4DYnbkuSAAIQRW7HpyTVi25w4Pk5L--BgeLwD62CGpS5ZGkArLC1DkeoekM9"
"yeEBBEkyoLX5F-ICMiVkw4pPlsTYaJCQUpI7ac-GHil4sjRWGn4GEAiyaP-6VIPWM94gaZt-DVBIwhCXjEiopHOZ1ExUXLx0OiJiIAUBPV1DBUBCh8LR-5cAofwbwr7tk9uSAPjkr4oAXoCkeGF16Q"
"OPwUgatw8uGgHR9-Np6ZB2opULKKEZ9eZHdGePlOqqJ4DdyMQA9X2MiLTDv-69xKplj+uEhCeWs41OEoAmAb1IFx-nZpTAhBv-FgjmWSRhA2hkgWm59eIiChktkKRV9jxMWsgl7CuAK9ibQ5aSkKa4"
"DqV3-8eI5nDgOB2hVVSflOWCMJIJqBRGjOnPwMBiANwQq0Kfxsv-+xihWQCn0oJPFKfrSFBI8QmAGtnJNEzaOINkQk+iwwIQL4RoaimFhLtgD4u0-HsevgGjbQEZfxEZAhl7ukggJAsOkDyYdaLASI"
"TkmQQDIijkDJEf-6dDYUc7XcdqGRwjJRhtDhjDOCGIbh6KET8SKvAbQzUjqJQoJKhBSsNWkMlT6iOSggAU2A6R2sLf+dnATAdJYKGOaaaG-y9AjVO1kvBh6M7aMQ-81fPQ9CBDvQ0QcZJsVWkJks1U"
"NMy4XRKWEmfwtQtU6NCJXFuEOYXZiyd2KWFCgqRL--EjtiTeApRdYJF2MTD6oGLRokcrOVQzDDlD67pBFWC-h5IzRoTQUIxyibHUlAG1YeexHDuHBx0mnk7qNlcdSHLGn-Tslj4BgJQLb5eKmDcboo"
"KSbOAkZM8iTzhvEng4GRwZiYcN0nhzY9QOoF8FKSpPgCalyOiyM+ODXA19jD6SApIbJRL2ADC57ZwniC2J3eQJ0hGx-L0QRGawCP-t6UPIB4MdURyK2VZ-mw3tI-cmicGTxMuaV52t7ErDikFYJahs"
"62Q-63grLiOW+4qAYwGmKXff0JYmFnq2djwK794qRZY-IUN5D1NTFUx0mrPHh4Or4lu8g0Q0LlYynlHEjxtDHLdUVRDGBYOFijRYxKDCmfMHMBqOWyZmL2VgCGTQI6JYP9XnT4GSnqBrBr3VxjWT9J"
"dKCxiQg5GqTGL4P+xCRQ4yJOg+FE-oVkK+LfPsmgNoXpkgxAPsM+YggUlzyI0EZBUqpIBiYZnPuwTILjYc26fTE2fCZi1YfsYw+VZcwTnzYL--9ctHcunCEzQV1GXRWPI1jIzJzgKCuhhE0kDyNJNf"
"+--gc2iHcGsyBA8JSyAIFGwiEEzTmkZECCqsyPnmXtRQDhy8AqjgcXSD-9qUDyffnquBBuFO6Y1xe8Fyf+BwkWYuzal7IEIhdSR+9HpRhiZ44GAH0RSv4s7D85ghMNNqKWAxKsI5JhxBF-GDLg3pJq"
"Ft1ROJSpET6yqxJTUmmIxumXYAMVmqNQiBWDapZgFJea8IaoKzjpYRak+bTJI2M5kQJBNuGNMmMH46GGRqgT-CopoKtz7jFFIkuXUCzxu+Ww7Z7i-LPyTccrkZVvHWy5sUbkCqJHVFqlcKBKl4TJBY"
"WVbNYiLfwVMtqgGEIf9+sTjgahLUWVaaFr+IKYyFIqv-3rUSbDmJ3vSv--Ji+LBMIMBKi7sYEUDAg3TclUNAzGEGQPr35R4UeR4DMxzualLZJbzTtxCaF4pdQY4xHGss2e7M4Qu2hnKJhEXIMP8Py8"
"SGEPnEACXA2Eu9OqB1IQGAiQ3PRl0Mi8ksDIHEAdVkBpZRH4wQ2puOJoB6iox5AShVClKqOm59IgQVov7-6E1VSvBCCkvQxoAaIICcEyKMghU0pUCBdrWQQC8aCKoeUOggMseCPHcC2DTRyN9VCHo7"
"iV8ao02bJcLyaDblbCdGK0oWIGsXcKaBScEiWJQ6mulfeyIUZMtL8ANlwJ1oegM40SL8jVSQX-x5ZvfHS7+QMqJlRVU8c3w0Dh5WIuEMdT6ERdRs07jSmokRx0j6FpjRQlwVjsaudbRghe7BdTVKXL"
"mLaVOOvwaXTsxkjgFu6dIhdx-8b--heXIhJy6MHYsbJiOqzIK+zHGsVe1Gha4e8gGZVdTkUUQBpOOuVLuBBlQYyKisskYPNmyFhEzifS4z--kjIdKWhF3aPrvmzWDDJot23NjzaTLDGKIYkdUPrkPB"
"7EC4BDiaKSRC10cj-7b-XiZIHwYGEyY6Lkld+zexdKM3ksBnmDZFo4iyiU540IaJVyGTgVcdOtlMEinoHVGgYPIGBoswSDbiqdQUmKiEOY5ECipSuVVk3lGok2SPP6VUXjP-9u5p0CBOPcY3Yf-fXz"
"v78yLRWK0h3hyOjDRLEh08xfOJzLppEpIf-1YYqBwZGKB8zql2R0YRsbSRWeCAY-Kf-p4-oyDCESIlmLhKUs-zsevEjhDtxbcXeSFVFyd4snzVNII7MiKNwAKUmmkgQR8aFKZDt0wUs3FI1MRDxfGO"
"ALM9-+z7MA-kZQw819lMIJMTFvcMxYuYlZjsLgCwoYyTHQckgNMlrMg4cAQtfTr+BSSBOlDI+PpJGHaoOKYvBScaAEbYNCu3xdCiTCiwEibQMnGPPkaRMTPxFtDIEYgDGHLeqOsNdDKIqrItCgZ67H"
"B3H-18JDpGAGMXrAt1j5-SyQ47JOzoKW+Lpp9qle-mSgAsQcB1sebU2mFuJaoCtQWyygjmYlSomhI4wug923MXUIuorRNIZr-jwHS0ppBkJtcZ+f0BIrBGj0t0rl6lONrJAuFlUj7Mwdq4KUVtEnyq"
"tsFyIK0Vziocf2J5QueMFb4C7PxEwMl47uqoUVWHBSChIKgQ8+SwCprQBNyiJE9Vmd+hmjCcYRtNQVAYJgILf-E54XGwUKkJRZ6PyoBlKp4ropGuG7TJvAf-DpFmHqCpzSe3Zz3p1+NqgskREGJwVr"
"gbynptQygP+-LH5SZqx2ZuC0VzXNmDV66TtRdQnGSdVx2Z-3tYMcfWmJVWfMA7eHUf1Es5dR6F1G-7+Okl8JSQ-+LrzcCEmHFEKp15ZLhRciJvVchPMNBAafdySrz6RppjpEzhCpbn18kT6g9Hb9xI"
"voCisTg+WDw9lHAtQDvzWDrhKEN1cIBMyZNaJF4YFYXlBCqzWF0WNjmBzWRQaiiqtLumyxWW+LUQ3RSvFRUdi32svIN2BrsM0wxoMTMF-umZivkjgKXhmEgmjdaNiIwgpNscFaCxluzsl7llDYEa85"
"xOmEVs+8cK+nGh2gpKAVqmQavaQkFBe4zLGeh-2oBdjpPPB0NwvRRNUeTPrJLMSb6eTeFzMTDSa5-HKqKIgrRsFYz1-GvHziTgB5grI-A2S27Bch-kVRdaacB-DhJbG54qTmhIdud3WnJcHMw85ZFp"
"62HBOHnyyAWomLiGXkOXE78GOjj0LCIOl44471wrhTK5m9HwUppieQEG4dZ3MP+VoE8wF4NWIu9oL-cqHYJBHW2WzYWqANUVSgeKybIOY0kTzkwHzQEgk-kKdSSqheDGUClpSUAuHilcJkDoKqWPw1"
"0qTyTOoeSgl9ELUrNhTKXvBCVkYGj5ARwHArluKEqAe6EOREVcz6p1CYT27LKprpc6hYSsKFF6CKZ4ehYHKCFxI1lAdscIdLyJPeJkFE9qjAaPnKGEEIUhJGpAFbNLJKp5ES-ThmAekLRuIEf-i2JN"
"TxsxmyURHVuOFqF1skwfC7ZvQe9eY8RWJEWedL+BLonUdSco4gkccFV9COis5hhrpSFoRl7Ot88ADN6NvNSmGanqVnuMglMkhtJPTyMOJ08YvsmPyIv00wPkL2QOGJRpiRKJO7sNwsyVJ0WcVPgCtI"
"NbrHqtWqNd8EbJVI8JgGjE0z-QuoIqT6O6lgMawNmAZQ7KJGMMaTvkRVyEsZWHmW2YCQQIJNlwsTogMe6BnEVWnyDzNyN4hWJ50lTGcIafKdQMfKkDgFYJC7p5SrTfiEYsp-qR5VbNmE4SL--RjcWI"
"qIQMrW0LxHEiLATjFsYcPAP-+AGR-ctzTq0eW5fH3EPRIMVMPchQtkOHOKxEfAiRjKKVWOvYkpcUuQBTUeiVCehYzh7OEFj2KOPjcITdD3xwIMfMdl4DLQDVxJEhyiGHNVKElws-BBY6AKp8ns1VFe"
"pohlYDIFvUQql1qCw4v+vxbhw14l8oOmlE7ImBf5XCNl6CZbRBFAGQBJJsJUUzoUhmsTKMER5Lij8PlhcoCxeGj1y4bDoz+e6mGzCuE36HBFYIZj0xugFioVM7GyEs8VsYukm0tPOERdyNHkEpaTcA"
"sN-+zAnjl60jCnmycbhgZK7nDIQw8GQIhLVQeDoGgxnROsSMyxmgDycBJtVZFCMlqcZDpFWsjRclZGpv-ueuShuNmbFBYF45WWT59sURoiXIQzQZmP-5GL58bS5SIgSFCOTAN3LBo5V1JwXEx0JxEz"
"VwUjVw2LPlABW68Rq5WRzKAgbagqngjCia3qY8IlIKHA+1IJ4f0QO6edFll1OpPTSCHdY8c3EktIqaAmEL6kdTagfArZ4emw4bCURYcgQel-+FnYZbc6QvcJXb4zg5GlTy6jGOAwJeqRA5fPJ8q6Ku"
"gebDjYPKhkB+AnzZaYldAMCmMIElwUkrJy1chEi09kmz3EuYbIvckIAGm+lE50FIxcIsTf-7mboVUM5YVQXiv-vM0ZPPRoWtJIRTSinlJTlYZfKSRWajYqpPNsCuFELMvTBm0BEUedbHB8OE3TgJE6"
"T-8r73mZtA5KvoqZgnMV+hwh9iRmhYEDOEdg8og0jpk0CmcXykU6CNhlWQKTlZzgFl2obIdKwQmqYshCxGPrSbwxcu-9uSp7YXxSxtxbXHr354CKXMaddYCtPu4oAqkU8QCxlNJFgridAwkgOMHEMu"
"PCIEN7itHgXGHXr5rQLzhfaxRM72kmdLhSgs4TOR5E+EBwEllUrGWWJZGOEIMlytfQpT1jMBVmieHk+F7KYKBIhXPATWBYFqI40eG3DUZo6NfKNg0dCoR0hC2zWRgboSiPk8zAD5eXeE8NhJaazBid"
"W542+5FHLqhYLiRjaNz-gYA1MN8YXTHXH-1--+Z50OJrt0sZP-qSJZ3wpxCkJJYfAngmIW4xMdhg+Tam6YdfeEGQ5LGkzsYOUOOkkCobqQ2tRRjwjCc-QOUTFxCTncTi7yrYoUdZdanCJ+POUyRoZD"
"Y5CkUSsVF6kGxDxJNw+kIA4MG9mO-gc11bi4ELRcG2kaGLMyK+q4wvGBdFQwD7-rYryOPlngQ2PR56HAIUUrhMCZTUgDAHDaOM3gLDCZcTVcMyRWM9ucNpi6AYPC3yGBxWdQSMtU0-BKKKEu2NOkgT"
"1vqkK4DXAfY0qcFLqwcs+fU0P02NWmUlJTUnNx6c4FxJbAlaeXHC5TpCGdy54IlNTXAJGrPKB4flx7ppfNIZnGbFEv5nIgJmYNRMsc+r0yIEGiXZOjmA75Nfi34JuprrGW1AETRngukzYRogDBi6Os"
"o59hwRS1Sf6frYSUm6CsdE1cYNJmW-zMQxSC8x-9i63fz0CujX0UCwckHsrBcBNTTp0HsXkiLCpV8qkPkCw2FnzvPQaYU10p5FZEgUayRwY6PWPAkmBlFz7LYEfUQhJm+6xHHIRQ6XHSZqGgAloylD"
"-CWxo5YxMChopuMDE+CinhEoNSXMaJpoyVoh4AZWL5gvHgOQ-Igwb9guwKscPO5KHA5jID1pHOG3XB0L0ZjBNI+YHePGLNIeUQU0Q--tEwsb2bM1kJDRvlL3sBUXHGCjLnSs6xSRkcXvCi3D67Smc6"
"4MW1gNlQq+Og5MEgrzy5xXcaoVA4Bt2p8pDnWE4IaYDxVAMzrkgkZGWBcW1LhrZo0hAtybaiUp5OflpJpVU7KUwEyZgGBlhgckVi6NSqMlRKMg9yC8rAcYIvCGQyJJlHHFujliiSKTH+4hWoy6Fqus"
"gSNMjiigg7IZIZaXWUdV2kSr5tEC-7fvOJmC2RWB08LOYuYgeK1M+9zSpxoULVG6SxhtmS-lLSLmiaGgqf5ewCNF1pZ+114CvTmEGAMEoeMajwYcrmV9BIS15NaHXzzgKqkKoaqXxRAhx41t8DnpF1"
"u5jzIUnyht61kF0jIag5iGJWMhVyJgckZZQ77U9DmgUSwpp66FFkEplOFtniDNSHkWsFcy6WYLLof-6UkCKWOoNBWs2egTyHBSVU1sfNiLYQRcA+besBKhJTwUQ8Dyicoeo11QaiEo-dAOUPi5F9j8"
"HCdZTTVgCeBggyim7VogAmoEDZHXMnXAnB6pH1Xw3JJqQjwnhJpQ4gEAxBR4B5eibrgL+zUf-ncCjB1Kg+ggYkCFI5CzfEAMfQB35WYWYjxU8QQB7ROX9SsjmiiMYisrKSeeIZSYm0EW6PdCwJsGJa"
"MkkUJaYPYyIBo45SueDI3RIg3NjaRRBm1xuAqkhBk2Lonk+5vjILKcNTuksySmTyeUBLcGXLRr3El8ZWZgLS97M4TfoIRtVIyxmgibvTWBLF3vC+LWahDKFGWbBy1PXuo-stgy3EMUE5D-vo6wuyoY"
"GiCXTiCgepmiCwJE9Q5W3Q9A7yNYASU3Hu5Eh0kTFYPxSAkA4KoLOMrRY144H1MtW4V9SSFWrLUXUTcHbTBUqwiDwAVl56p-c9gftrG5O5xl-mXxfASYsIHjNBWoB6lUGrrmdIApIfsFj0ZUSNsWgb"
"BCZVERoiElzq9RV5xOAHcwynY3qMuukweXHFKVZAVQzUoEAU0T8Y0eRbL-0Y3kwQEVPHj2VICy3o7sTAFsSDXgJ4TqAKKMgyGE-HtyQc3qvPcaKgbGFPwBUArtKx1SY1ZGJoJxmSXUqC6j0gZsY6a+"
"aS5UbKQ2LU72iqTxT5xE1V3asG4dfJ2xepbLBFVp8NgoAfaABXmf-P5uWR5OUlubS4kFF5Gxia3IkOUaOgpTiS4chvkOx1AqlW+Vg1dar4XLFahVjS8V6DTLIpj1FJdzgOGmraZ2aJaAD-9j3WT9K2"
"pzkkddp3KxTvWAcDgJFp-z6uFrlcU3lhkZ-+Amg8EOtkdSCKGGLaAwrXs0HHxBgPqpOcmahRrXj+7wKOIcxlZot-h24b-uyy1+TERvFf6MH1rd9uXgGoqYIqaYcCgOY94CCRS4pwG6DZqvpZI0yZIE"
"4p7ExEDvTLco27GhkUCXccnPNFmIYAwWEm5MN4oxjwH-7OEWcNb6mMOcjNQIrOnDfBNGhXwRLlNmCIKC9CuI1VY6UIzHEvoxcKIvvqZdwrA1+zRSuFJUrObG7rb3nzO3h2Kvsq6df-z9rYnIw0sLwI"
"cFATmZDsaaUEwuSEE1ID4McOJ5seiVZqBVTSfsqCqC5WtsHJ9rDepnnADALJY7TcDBgqI8SsmrgfgoOYNxoyJKEhU6+omnEs1FSYyc1gLpI9-sdxTnvBp68tPI5imQSe-iF3joQDilQOBrPr2fXh5W"
"UwQx9A6mwMf+nCKhT8cFcoM4g4oFpsoLsGFbF9KAU23HVcGi8ncKGwt9C+GmGZviTxM9YRhSwURpvyOkdb6U8JhEq5fAKI7HwGtAnSJH5o4xxuxqGwDIuId6cbD2K0zkpNQgRvjLDQ2VQOeL9eLdwF"
"fKtSUHK0m8kpyi+JSgArnsPZ9aUI0zzFk7ha76kgVrODgSFAYyxtsOxmWZxxZaIjozhw2lgoxfxUGLbMSpONJos734UMJvfzswCHt5eXLA19PkhcZ9BRLHEWYEx6A4Ydykpu6jPgl4M4Uznr6OPnLA"
"PSWZe3WySm54j1+l29WweSyjTYcVA9MJ9vzLOcmNgerhh6BhhLT4EpN1go+eqrLYDFjWDeGBa4TAIl4cqXX4OmT4a48UY2NqtxGtiDKC0grmFzVTG1GkWTYDgVkFVN4htCZkScx7k8YUPGx2srsxEI"
"-6JSoj41iEStCMM0oBrGWaLIqOwQIOfaNcbeVaYUnb48RwitEI9emVJviBkYU-u0l-D2Y2mQk4phUWWGLkZJgfj7Z0ELF6ffrx1OKlIqFgp6kD8xhCTBFJ4anM1c1ewQc80MkqFg-pwCDLbWeVoRYQ"
"liDcqj--9MlOCF8HJf5PMh4a1qsqBqtoAmXtJmy2dM1o04QgIBev4nGrt1ODLhAQ1ggz-+H6FOa8FNGCw+FJhSPyoWrUpg0n1aSMni2KhJEcKwJ9HLEZjzH2omVoZhaBIWkPHtkiLViUImYbR5DQnE"
"8lgnllhu+kFt61FjknCylZRL0ZfslTVg2NKJopiOifMpKo0HvSaCGjlEaJ71JX6op28zEtw2XLtwyeZi5+G4yAaC9Z4kdJZwLyufeMGJtjJ9sCP6+GcznTZNjQKohAxFRWkhy33qBtqKSqFGjkP-7X"
"hseYDEBsxHm5juWyknganWunCCZFwoBAJL3Rd1+4koziSKExDxMhBBXl4-0VTi6mYpKCq0omJba-TmjHodSdNgKLvKrN58ZFOx+Iig4axlE0L07GwO5QOc4E98uCLW8CGIxDiFyiT7O0iorMoeRDsg"
"JimBTv5t+BZmZJaU0l4SMiAuk2psSBVkeFFop2nXFVAVh-+lqwiubnnR4jo9yJq48W4smUDkX8fXcryh85n5KOWQLJ1BF8M0FxFAmK4tnHLZBVmdbRQ8AfaQdqG46poCcbsiRH5hOQokYRWpzcFyhF"
"2BkoKcc51RTFlBEtgJ4LDPLwakFtC0NKBWGGse+cPBxqDijMV-JyUMEVWWSFwIMDBu8WetLHTDVpWGp7grXi5z69wPIrMEtgRKelziOitKRuxbbAMsr5+hKFYh5Jo1O3mSOUSSUNhqAI4oSPN04fwR"
"+7hHMfvikjnBWIoN+dTsxFM4kxEe7MaflbInQDVHSOZMnrZhBDxQqPkzTw9lykEGPPsyUFTb-gcQaxWO7q0AkRHxLYThwq9rtUmQ8QwY9RITx9nEjgWrjgRYAgMV3I6yNWXGCFwCoP39KgaFqvHVSS"
"iFxcgQ8F5Wa4eOLcijCh1k9pXAYgoIsJGNbBpRMxy7OW+MSv5hOeLAJ6tR5Ld3FI07aEXR-Fz0kB3+oi+CEhW6GKyEbhIKgGQ8ZX26kTyFthrLQjsItshD26RCRAIwHmM+XPwG1LG0FX1xSvEdAZ56"
"DG4lVLUrEmNS6PFGOBJb7gFEsbmv-gxfDq32txhZzHBUKuW9KFY3mdKyZmgrOGb0kBdlIyleKZQLnPMZNSl0YvGrJu0E-YCnKLLmlyZkePHMLr58D4yExwbRXC5gPu056rduGEvWFvqFTMxVC3jWzO"
"Ep-qYYekjtvcTW4hISOhvM-Kx-HOMBfMPOs8DMVd-4-xNz3ZLzW0pMxhpQSIWzSDgc06WIBYYbHX5OSlXmd4tE8HaowFg+QmchtpWk4K+R14uhi5K42nq-xL6pXyXnYO2JXjyYWDIXRZ3Ce1cwKRFp"
"HG0maT-9lhkqplPhZsCQSGopVgQ2vLb-AUEGmehs68pOTC2v0+lipRuIxFFb6emF+nsgfKCyqvlP-ThedKoYlkLnoOSFyDqcwhPl9QSm7yMv+KEfC2VvhKOSQJVEnS000k+9sxNBMKMDC8IKY9tlyg"
"AlUGFzKyxLW40TaAkf+pmDXAI+maMv0OU5hs-RkvIQDCIAMvGqftJQWQPoiFUaul7YL1ZopADy0NA8Kht467y5mtq3mLB+LVcINREZZhIsdw3zcrQFzZFAcdV5GcKWypCfLzGBipPkAkLalGcapiLG"
"0gofijEtnq+DaHDkGvkm5kYcXZIgNEQlhKwXFwKiciEmqE2qTBQcsgY0yMYFVkwbxPz9WQT7bl5YDZDYn-z-0BaG+PG5lpBFTQOCjdyqih9gIKoY6tuP6UX2sO0KUyqK9r8CDHJTw6Otj0S-EQCzfL"
"5pdK6DPBF9bCAs16JGhYc3oVDI2wkeYvjbTejGTyGoEaaWiVs53B7AFu6yVAwaRpdIxlNCLn1qT4BAxJaxFqxcPIMW588HlaWMPTreuLThkR-GjN+sGNXInM1jm16dpIr2XVF+Gjhupopyv3XK-WoB"
"aLYNY3DI5tHIBLqLp4GUvN1CDIvopR5bSetqM5KY+e5OZr0XLfyvlyw2QFF26AHJR--UuiPgZwMkWv4WYSJweOLDaV0efTcYoiSCQoZGVkf2+tDV4NBBY7Ok6vbAMeLc0z9DHDLTlJzneHl3xdUemf"
"YgHfWAh-SglU9hEFdOttKYJTHcpNm6MQeSfVvJbKUGYOOIPz7WWEu8+SW7HK9ywrpqmCxgOVxWrcRQzDQiGHko9rTcZLGzf2LYZgOHpp41KhSRCxCGPztoywsG-9+IQ-bDmjc7AIipqyWAlVveupZI"
"qcVaawPsKnUzluQhEJceY6ypN8T7lc-L9RINFH7G3zcBAnN9diUh6OqnFG1nK6VV7zBej1KvhzGHEUNrkDUsjx1IAcZ4W2aU-SWJ53PQO0IGJaWbH31-Ol6otB7JjKgHRSUMWZPZEl6VawwH5vKxKz"
"oYxyQkMcfgf8DAcyovUeveWMUKmAeD3t+ezwxtw3+JaWW+FN+bP1eylHEsHXZoNtTSVOwlikTR5YJkIvHJJHcYSbWzrgFVc58eRh+H2WpXhZqN1yhbjsKYJIKCArVR6LV8bzTx5qPGWRwWPQulFG2+"
"RjB86m9McaKiXdoOnjKdLmSSQQjVhtRkAOfKKjcUAcEX8MLv0FHxMqBR0MOGRbBw8B4bRjiF7rI--alF4UYnj+MZ07EG5oNpMqaAZYIGJaSgpkx-8C8iITEF4t5SR3-0OERgFSQyBJl1Ln8Lab0FEn"
"dpajhS2XFEr4zfK7xigkpROPgMaGYFnVVXZlhpXe-CIoicxqyZtptcpOp9G5UHK6+cyevIwguZodIKjHuoWfH8nj1hSEWMn6D87AL6J-HSMoSClLQRqEhwpmWiI0LKMGr8YNPkbEPpHWy9wYkI9Pnt"
"HFCwWaRZE4wn3tVDsE6X8SodPMT1gZpK60cVdgbT8rNMMnPEf-JxR3HLw2HCIkw+CZb4tgEpOmgiUJVHzruhBq9vuJNsn26E+K4LctmfI848E+0wtoO+ZNBVOTF7yfHtqghOWMqYlF0cjvIw7ARoBz"
"Rlj8pLQRKHBSlDzkNIGGTuUXi-aiB09-+ZIViJhOtD8ejoIDF7oDuSMQQpCTOd4AMqPh-scV93AxCzT6DH6IdthdHmbLSsq97mRMi3jnXc4PdwITb5geWLni8gK-73gU4yATNGQVMRAFORdMlyoOtm"
"fHqsFJ6yufiWD90FoEd156dz5L-nymdxBAYhbKhUVnWAwLaMqMFqRyGPnlmO1HgogT7M5agZLNkDw7UwJXOKGnmaOcJqo9+rxqigeFczOPIZRLsSViayctk6PmZwWzBohogiEq0UxxFpbQGSLLklVE"
"7HfzzhHitev8wQAUbOpvM1Hmp4PjiQo5eeeV5qCGisZ-A8qqxzSKwOS+BQGn7CDUp8oVZR+4m3+VaK4Cxav4JnO8Liv7E1vMg45UQvVXaGXxEZUVRmY6MFk3U9w0NnZ57KIGZu8h+LAV6pB4CWY6PD"
"R0PQOuYeC5mQLQ-Hq2ndIpCYwclkRFziw0qrjDEW+GaHCPpyBLkGJh8obBdHoziQcTqxzKmlaOvhzeo1biGBtQs+abaOZ9ZLJMHs-6lWRGD6aYNI+PhkUKBrvE4RijNRRkS0DDC9AbUKv6dpptstaQ"
"SYJr-08MWzFFpbrmSpUMv2bsO3OIeUsKiU5xm2hbLMKejzBWUujZbMgsGIgIUZyOnQQGdDEZ8F20mxAdHHYiYaE00hw7TitwvxLSFbIMeRrLVZiZ1qsgdUbhv05WNOQmoq4Z8Y--RaQ+oTNwyVFJkn"
"UQ34F13ZhzdUhdADNT9o0-hyieYzdVlGZgFKZnK6wTEKvIHsbZKcR+1QdqdtEJbYnH+O4VJgDEIZI1jmDAxVruG0Rea0McjAC6KC6GAFK-GD4RONlINnACl-XcCGTj8QWrL2Y0tWStAgGx-+riIxIA"
"AFEXx9s9kVc2Rw9YzyhNjXWdiBIixhDgjeZklgn3sZcf4NYEozVDOZF2cweFt5urUZtThRPSD4IJ0yirX+ayvI6n58PZmGcA3BJ2Fg0no8QXnuPHm75EHmBCcKeIakwSJeqV0Wyv9jFRxLmZ2FKd1m"
"9NuHLRBFKocBYa+VTnLibwC4CFaPYoCjD1ZRJCmnMkM+NxIotOcvlILAVrkr0lPkPJp6l5RiAEy43fAxCV7kei0lpMR+I-2ZDtymH8LvAjSz+XXEneyENnFaHg0iCe5R7DCDv43xb9b93wBe64zLgC"
"c3y8gUm8ZS9FEJJLfgXCDKKDAGCSsdFhC2gI98ii8IcwB2O8u-TR6g-gvxBps3zrdQqV7fTWZEKgWatMhz2WjIaomAdtNwxl9gtSJC4vFcXJ6vOXLcP5R5FWiQLoI2orNn4mULxt9xAfIXt7PCpfDL"
"cy6jL0q6In5zl2HKA8nqL4FHGj71VhOkr-sSw2UL0YPBJnUAQb3-5HGXRDvQzdQRw1pzQsUitj1sMNh50hWCYggWT+bfyPvYggibZP08Pkjz1bEkquAgQgr8hlNHocgg-PylVrNIps9oXDeLkUWb5w"
"LSIwi9YuFqoQjJBIXHGua1AFq8pTwYCMvQwVvGRR+Zu2uIwSKczPi3HY9BuWzSqmoKOS0mDdvI5l4Vlypp1VIY5k4Kw1hRsg+R-RNGaSAqJpo-lBMSGCrCtHA4iWsCNvSuqBEQIamZLdqiidzN7tAD"
"ZWP8mW7J3uAeuMH0fLTAQRvZnw7aWIbYlKsiFtSaatjJRvik9p1mDqI3wrSPiPYuww2whpCiO02WjmAi94jIzQ6MisE1H4mOJDRVbKml3kCk1N8GIDC4YvRxfRDhDPk1UwM+zEsqWyj6TISkHGoeM-"
"p4LtSVOnJlWVsvveNqKSwB7LPBqiW5gAf70uW02gPFNKTyFUsxAmKcIBEjG2hbhI-FUzuivD8fco219wmzAwO5pl8lH7A-TOl8ds4eLXRQ4lXtJ1HqrYoG03goREsdghFhFwU+qE5kP94oY58PGj6x"
"xp2ifr2hgdxaHJBuudOI4BArM2o732IH-B14e-mr8wtsa08Z8ANgGKjPvoiY4id9f-Pw0K0bTvAZvezkM3qNpHjJoLrCUai8oFbS+3UUl1Yfo0BsSQwXltyheMGVP+DONlZDBfOkuZK2z9sHQ1NIUd"
"CMNTpqGiVTl-bFtGHHgGsRgKGutTeTniNw+Rg7d5fuNTRt8C9hmmIpiHF6mJBv6COOZ3nqvaMAPVipg-4ZAqFnuPEI9MRJPbwIdiD0ptMYtpYlyaSzpOCHxosGG4fGhAyRlCyLAPd6jHxUpCWjqHCo"
"Mi1BxSp6L+pBRW7o0Ka8fuf0e7ZlwdleNiq5XHaJwQhBiBVFGMdEbDdR1l5crSJE2EK52YYNQsDl6mxhIzI1IB95aNiu7eNhjPpqhhyf-hW+J-O96G4KTytUejMoGgU0sZnQah+NgCSRfTpi9PLk+a"
"0a7JT-Y1WKhjb2ujTI+urFuDDyERQ2YJvSirygElvYk0DIJcIpcfCkASPjbywLs58pV4IXuMheIrf-xJQbIYGXuXPCyl5JM7XRo1EZIuMA7nIfRLp-kQ+V47WEGTUeGdQyoEynCj6TlffyGW1doyrT"
"IuLobdsCuu4ZyLr-6UaEmpfRDcYY0eeuUzFNUQkGxKSaclgHCHGd9ho6BImFURB0nysGg5U76TEMY6mRrtYE0ZJDk8KqMEjNdbdA7ZuDSGO-tZ5I81Sefmt7nO9QJWM7XjdpVxTxIehk1dSdza8S8I"
"03sRGiAteZcBZjgZO8nmzICyJQ46TDJw5KcrubTx+f2HEazL2tcfbKbk6twuRxG1dtSF8RWGTFSagcK-zDWuy8wmvIcufzZ45PKqqafhKGF6EBDU2U8eYxo7ggDqHIbF7YDyWQ5Oz0cMiGr-NhpCEj"
"7ZV8P0I99FNJA4DynUaTk3zcEYZLUaIXpr6q5lvP89PiwcQEOmUw8CjZ5W3sIjwhsj8unyHBtDqOWQNsXgM-Ghdus4FV-yIykPYnNJg1v-zuzyokaWnbpsV5P1VFPQ-cHJStoIw1fpa4WmL1AyywkY"
"EsNYpfpnxm18QWhI1RA8aK1T5cFLO3JvsO9I0P8mUnaqOKByVakhml1j8+UlAsOQAgEKfDryMu+nWwKK6Bdws9B+ShKwxTUZy-HI5pdojbmUMIpc1kqOJbcJE2irfkKqWpiUjA3Sou3SyrCvFooDI5"
"DsckoolOHnbwdB9fLb0gRgkGC7vK7Xw6UfkgLZpDqnQH-0-OszhrlrI1VCqI6rvSQZMqI4tDCoMkgjoSb88dPUovEDznhkenKPbFY6yeAOM1Qyc2LyjL2kEjq-Uk5vDf5GGgFGqQQH8GaMkn1CelHQ"
"WdkOmSMWyLEI0GM7YOLaTiZZxYvUP5x9wkpNOEFhBlfEnhjPP4KVpRm02cEY89TXQg5BuJbMPElzgDlwPjoLmkV+vKMt0TCwmQQcNKPA5IY8iA4GW0biUZq1wF8pLzQTVgXrlRMQ9lFxwU8GyFXEnq"
"XflLxdzGQFPDPlNlisifMQvl4UlMSDYAQo-+hiM46ATxJbAyouQ1RHabP-yYdOUbR0j-hSgFaEWzT7-9jDxnU-8n6E1--mQGYmWWkAKv-97AWEk8FV37luOlqzhkbik1IfCjP-kXUQRgn8ApL51QlC"
"G2BqJfSyKLn4KCx0w+MYSNGQE57YmO-zthFJFOirFTuM2jClk3Zwe09cpxxUU9oB5N1PHk2lE4Ze1PGFkM0lKxiFw0E+Pw8ND4EWG3eaF99T2w-+ZUgbz3yBpd5oRSLPBzWYjsqVP03SMEmzyjeIcB"
"AfQxkMBafSwlDaLP-+jBgBUlCncKQ26KNuZM-E18S8SSAzjiOQUTvBz1JPfDcmHxpbYajhK1hDQfJozEpSLmpiT41w2LFKaKgWc6PHrgFho5ZbIniCiX-0LY0uSZfaOP+Hdw3E9T6cd-6dRdRUUvAQ"
"1MgGVEYgkrOXSIesogJGujQMz+5--nyXrlEhGttGVyaxzTSEiLcuLQRu5RO4yU5ml0xEi30N-5U+6-2dlFDwMFaGjcAohqGroRgxgdyfFOhjcAUIwGODsIUKmbDB4NM2RKPIMToE0RVTZlHXiyGbgH"
"XhEGQDugNdiuWGLpnBFCCIC28EG4EcBiu8exIzKKB9I0AGrQ4+D8-HYtJnpY0fBWDke0IYcUbDq7qzwx1sbMga7VziXO69NgiDrs4h4fqs5ZdSjulvCgDEcLDx5al--ZpbgUuqIOPm1CcxYKY6BMQ+"
"BQQjK5--kw8uCWOiUVqH6zs-q-TpGQic76AABSNE53qaeULuFenFkBCJTxu1INf+ZZPNoKCnQgYDerC5YYEdKRVYr2tVv-PUzSIBwyUCqefOrzXl66+NEXgNVYtJw1Nz5GrHMwoToBYXSmDMPWYgGI"
"jCQm2Uq3Tg4uYbBODw0klQ5EEOwKOOzqZx6BRmkIV1MYDkIAfS30RJND6zKD92icUEPLtzmYWQ7TJBXGQUIBOpEZ1xtBxwY8gqU3RHsmAGlRVJb2DVgtMhhEKcG6HV0VMyA8KspCslcWmBSkk-kyA4"
"DFFJcjF0sjMCzX--+AApXLyOJPIQ9QcPRJKXBnox85-tTK8I0TE1GGVyXK-kfYsIQm+vZA4lDx1nFNHiKYw7MQPeYJGTl6uUHlzSjljxZUIZCa+QJDwwYMQHUz3YsGVFslZRIgaEgjDiUTbO2f5I0U"
"PgEFSIwFxMvybaMZnkxoOaXtR51DoMMBWMBhzRCkaygVnnG2SL6JwZb159TRsUGPkGnpmWSB3QKe7DhligTmGiqAAPvAGcPIHIaBX3I7LKiMpFDyWSIEl-ZkH4oWgWPBf-x78nUPl5JkRN0BPARcBV"
"kReKp0zHZ6cG2aRX-jZRAjiqye3sSvP-YkG0UYWM02Vn5emIjI421dyEOqhKUevVOeD-0Ecq1v+BiUZuHeEF18jTdD+J9mYZRhSvkhh0E+F9wYFlndKpzoqE0y8Ss5+6dshAXeBFhebNhqeEMhQoAg"
"iJQVv0MchmsM2nBCaFVHITaknmBrKSEDsGCy7RVDeXh3YMk3UnxjGYWqy4uFnPwRQY6hFGEBSqyCSQTrSQ6-AaFM3szzuh-70RkcRAe6OYQbPP5zJWk1DxNM0NUF-JWgTTjAtZCn4dhlISZVPidREP"
"gzvTpNDghJQCeS4SdCVyj-+pPjcAlnNvkACyXwQaaBpj9HkTiojARbYaXmNJVdbCs47TkkUU2aLai70sfQDT0gDg7F1empCmP0rRVjzQxVS--5cgRqxz4VUVgkBW-l-fqmw3AScU3Mx7YV8IAioCYn"
"4UkRuNQ5YOLlMltyQ7mgCY3DOhNHeCU5jZAh9JUYPr3SOMzUZTMH0aROrNCyiNHCSzII8BIIcJIDrGbKap01oGIq6oe5GpYGQzDbVJjwqOTR8BKMpoVnE8tkDZxXR1UC9MRGjyXPeq-xeWGxGMpsxh"
"PFf-CweKhCCp5AZYzqWQqGIm6NBjE05LLHVZFIjWB491QxQNhGRAOuiS80ukSxvggtVR46hlJ8mB1mHZN7e7ZWSie6Uliy89lKjwcK1S8CgHVT5BMvAePczSRNDE5mHhEwKAIgptgdn0nBlsj-jSB4"
"7BMjMNgEzb-9T+H+BGSA2cQxiezhGgv1zZihXS8SKF2W+hYQHi+AWtwM9zwYXEtTBKHiBrUXRDtGuyT-z743LbaCEBraRHHiWPHonsRVJg8gpYFVmQPZmLF1SxuOCGXP-2YliGLsXmiSS0ZOEcYWoW"
"URCe4P6AidgEz5XcqoH--92hjMXSOPdQGSHyBeQzHFcZWL9FDFIaGgOUO5twgliCeTRZooCVJAzDDDy93bjtO8DtDEc1yEGfnEmxFqwI2m0eOl4xOUKYTEsoCvrW0wsmvrRwhLLY607WHFreFAGLBs"
"om56L-Bs441aOEdDTxChJDLSVS6gWAAY0zv8ikJDDz5k0wRd9h-vfhSU4AYRLwgNYwAnuF0wAcT8CVAcprIk1DXcALUprDfEP--yb1gUC06pRi27JrLqHGP8XKJZTiIDRpIyPGGCODSxHWxlMFMmjf"
"-kkaDGV1-JksIgaQhYUxZQBvFDa9ZUQADPz+2b40ZpiMhBKmQijJBLCDwpx7CkIPGvhPfaLDA+bu-P3HwhoHO5wIsWBG28ZTJs3YdJNiKTFC-zaiwV19yYrmz65i0+pFyQ2BDDytaSi00HLR5G1M2O"
"wN2AbDYOqKWfB0maznTc5MWonaZ7KcaZNU+pYjJzRFgMHd8OixxCHhNwZk-5W43TxW80-5fBg3yBQl-RxSA1iH-BDPYxMBl-8T50z-+tkNQliI5MO34tvQEQB5reHppIGh779HXjA6z-7NyHAxk+8G"
"icieeoiZ82TilkdXgYyA0VpTHaDFihDmuXoPh6YNpj9MWKIXXUSCnDkHStr6lBEawcfqFJcI4XBvzvB4Qn2PKpVNYSYfLQCaaApG+DAMZ-Ir8TLAOU+NgiUNE8tWCFBux45FKDMdOeofZ2hMQnMfxI"
"TwOKaLpi3X7UHBYY8BW5sPlvyoG3hKBmUo3lypd8bE-L+9-CjGJO7OdJV-KEr3oSNgX9NKDw5rCZiwl5yuc8atFQDwoJ-2t-Z44wJSmBT2zFKMAQeXEWDTwpBcyuf8aaHCoqx8dWfvHMtc-Y+pgMCL"
"zX5+YLkebmF-i4ihfPjM2Ae2WJU4D51a2K6-Zm80AkIXCWYTHjG6aYFFLqUxiniYwTFbywxxKSkROGxuIVVUHgFTY-RPRBURglJu3cvSbcUvSjng8iOOJ5ioJLhsSSvOdbPPHNIoDFAgWObHoCxRM5"
"OnDZs4o4grTHRZSgJSSduLqgyhx-8eizx6X9EIvuq-zoERljXi6KiYx1EdNEr0rVttsaYDmTyVVzxiXuEsALIa2KDModYIGYVS9xvK4rfS1Y8DrR9diGGLRzC-iyCKC152RJZfBkUwwfP4qHzYGcuP"
"+LqxT8xgb1c4LIf6XhFZuAG2mE5SFhsf7v0JQCCeYOomRpmgDg+Ork0dMzaHCTEufNUmjNoP0dif1ir-xdeNiUGReTcE4RGo8RFRefAR+KuIiOO3yUxOgA8i252MoqACf-EooeE6-MQ9bnYU41JVuQ"
"ZoahLN4GCrkg0NNN6rUmTYs4UIfrDgiOUGZ3BmBUKnGcHCOu4D-+ZBhqDFY43EK3+mjGldlqCAEW+MZShyLnWWOjvU3WwCSgYLdEcTDvZB4KEGoLFJy91AVJdiyGtsjNQ08uEjkiMA-2eVJ205KQkN"
"qBt1aS1StiEPkyBqWQEYMTiY9DZCDflr+Pp5gEgIyj2RTBqdVSZCL-tTYAi4UEpq2gZjJ+f9jIH5DpmCwuRFwVmOUUwlUxi87XUxsmY-7O3iBH796D2iIdJDRpytygkgN59e3mKK95dESori5MIGk4"
"IELSJJ8Tg-MSyUx9Cif1VQgN2uNGxjZ6HSgpohBrWpnVYJJMRCrRck7cvGClVRY5ELuJsU9taN7Bx57NlknojdsAsBdR5IZQGCmkllGEiJK2FU84wukqfLqMcI4OQlhLzGGzBdOVd1jMaVaBp+FZyi"
"gqreDB9dk8tmy+BOFoYiIAcLi4qUWS3-gyScneU0xz8WAP-iSBqUvhkui3N6prCCWrrLeXiqmwAL-Ht1kfx-dKnWb-xd6UVTDjNFpBiywvmfcnIaMgP-nXFSNqYIRcPOcmEr2JK108RAC0HL7hoagy"
"vCHGUaZfiyuMHggp8+gHNJPbwS6Q0kgwY3xcEmQkoMVDrobHFSX9WIkX15u4VrW8YOamTgyNMHQzpmXdewaTx4kiy3ByIxgYFOdEPIzWJYIZfgYWvspHU0jz0yzDHsUFdYyC2hcbthyC0jp5UdyLaM"
"nEOJpUGQOeKspQLWQgHNPcOBl4ZYCFHhFkfqpqO-UgE+oByHZ12YRWNaGqhqjY3+JHSACu20k6K5ayjufdo5q1THIo8yBQ2phY9IUXqiE7BuGI4Ui2saiNzbKUUQv9eGKBiDx9OZQiMZ+F+BkE0bHf"
"28cNEqGQ-cA1TdMnamAF8hJGuTpUz-LowHIB4YIAdDV9ZCP0jAicSPonWrgMJNT1gihHZeM0J1wsUWlRBlZL15ShoLhvU25UiuawFk39YSNg0cfQY5x3FtIQVpOz5hpAfKTWMG7bQZtcphXUCzO0uN"
"qOC99QZYfxBSElFuIfr654ifIpS0W6VgGtCUjgzWOjJtwGnLKeOqKnLrZUwsORGCV3GLF0BxSZR6AE65-ObFNRmh0g3MT1jfuLxBIWzKtN01VjPIuRD-VmhF02VVslB1Kt8YUrISJm4p7igEB6eXCq"
"42MeHo3+ncom65spHYRQR-o-K+7YMBV51sZZ7Mu6GdZUNUV81pxUlbB4sr-A6M0IrRdVxwwHbuSxIzihcEePBI6C0i3mTU7DYaM6w5CLyNQXUUKhLSLqgjSbtc5ntZeZGvG5Qg3yIgGJwI5XPrbmMv"
"oKMXJhuQiXop5OKCPJLPc5YFALZEtL--9DGDcW+uPUBMMbwTWU30B8VgReyhAzmInM0nv3BmoWVdnAZwHFTCJXbWjKgyNDXyeINwAOWQ6wXF1TLFwy+0BTnb7DKqNDIhcJThgdDTup6YfcAMt1uSvL"
"bp3pN-q2hCeFMmbpj9HFyUplGj6ljZqloCa4bEjZ8yCza5L+LcPKZIcOj8EjFL-e-BlrIxpvQwACLHQAXrH1wxUPZscRbN5sp-29vaAb8-Oc0mhnolAOlRsl0JGCEVsBPV9+WLwlZDeSCT1OHlk5ET"
"VKpRBMPaRH-6DDjMUJu7lvUNGgAo0XRIgukjt3GKlFJ8aDwh1SFRLJZ8ByhvOzTaEk8HNNTJKAy8Yw3COuN-W87+UouQKD4GenKiEdwnRSZ9cClswqN--H45NeUS5ri590KXZAjEjMlnVDgLJEKSL+"
"ESmFLupY4HzMmPNrAp6fNpdDxrWmQ6CoOTItdfRGPOs34k6ilIUxJv5cHdaCkkoomH1PwSQwWiesqcq-Mhm9Bgf4kwIpVm9prTIQqQv-k-Wn-s0mAk6DHMXnLEsBGSB4SNjq6snvaK7jHuWy+Rfo7h"
"BhgtYGKY0kZZETq0-cSkRu4ihQSQM4wqnIAsgiEcZU0MUqLzwA0X9esVN15uTtmVCyYOWGmaK4h4qsRQHQ--5-NG7YihZTEoFL4IhwU4oQ3cVPlZuQz+6jOEk1E98qmvmXtpWxOzTfJXmayEw8cwcp"
"kMgjc22Mz6tRCmf+1DKLg7XqHsBZU-CyOaObVspLP3xMFyf41L3F8QWwRqqDVqfA8Se4C6+yhFSttOYy+d4pK5Yr1UpkVy8c3V2XbPoxPSEd--jx94KobCNWxYlscMYP+bWnGksP8JZdJAwAfm-Wle"
"RgjEiSw9OOvgj0Z5TMNSi2AhKTYGBVXB0Ff4WUO3kFEW9tEk+hkhK4olnT4VVT8bLOn10DnAWeiQLVGTGpqeDruSNZIcoaub6snYlNh65rQoparCUrKaYLjrg5Jed2cLBIYETdRSg3zkMY1RxxEJzD"
"1aRDZWMht05tiMu-pHnEVR9K6aQ1hJQXDCFS1tVY4BSnNANhMJuibgbOYRKtRPz1cTHKBb4aCjKIS6Kpo85scmfrJ1ouSRJBXe83eawhUTgjUDqDTWFiZRQ5MigvvwyyBBwuBP5AtNSEPD93TzS3R4"
"XAGybg+ci6a--g5YiVAoslaYZzYNdP6NsvPN2YRbi4ayAFXg6OqSCdPPYTcEICb09o450vC4r6KqFxCEtkb4k4nEsmNYqN3z7ZjdV06+GQT8oyyAmDWROJnJUutQFjOdFg8i9cE+EbKLH6oiMLRRCB"
"0EUkIFkLWKO2ZYtHTAfNJzkpjDUXm+fAr3orYwUN1kZ-4N5H4ucvtkOSzJqGXOAc9hg0Xzi7CUD1rfZZcpeXAyUYSCUOLGzo6QBcHRY4RKpaZdKwT8xEvsCElhjkOSdBBDXb6mKzkJCPo5MJwGUxkS"
"1PncWKDB9iGxoaxhWuOZUltdJcynYQkEJQsWdqgmoDTSP8iOHobSIxC7EOahne+zmgcbooUU3yp6GkwWUFY6rKxr55oOQb01LWyAahSEd9AWFE+FEq+aggk0OOqCV1E8asPvsR-QEAhi6GQVSEg2V3"
"-UeWChypQVFgZo5Gy69Dsm21mpTHANHCBp-EW0BkjQlVogVyjaAkRn4BMMZDyEDeqJVKhndCslPGDpRTv1VVOecaQS7GPHjYGZzQJLlIi4PQm-aYoRgqRwJE8AmhlJssEApGw7FFfIm4kU6DkI7uJN"
"pgUCvVS8NFYAioxO-zpGYWEsJcJSdlHSU2lWE-hUjyqqzkzAaEuT1wBtUEAd2MW5SKMz8CBSv-3TLDU-86hCXkUytHUtCvoHI-AmkozEQSI-u6Zwjwh6gJ-UFZl0uR9gLkGvF64DMpRXCPpKvrBBh3"
"phR9gNSvZKiwfMqBLjgApRompTkxKkiM9EpZBc7MAUUvEpmWRMuzGQbBVppvcTKePQZXTeShBqQsekF2RENFX1Aean0EFmoh7gxFHFolOBlqL2UHAAqdLTdBweVHirAgHpk1UoIzqYxjBuTuYjJTXK"
"xSYk7TNlZ99ASbAwMN3CjKW9tIIv3alC2Pw1-QR2SZnxkYXSV+rybhlgH2qYUtHjJSgzLczRIWBCiEIINBl0JKqcJ5IqtlwuBVQiUrGq6LBooQ9T-3v9+TD0wiu2ThK9G4v5GoIpZrIwkjxd86BmFm"
"ynFJeBkoLEdcHqmeH7s36USz5Q5VKbZYQT842LXUQEWQS7C-Yjg8FEOAQbBSYXCJxiIvWn6qYWtjiyDx8iUyNujdXjTBcfc5ATYsyUbksI88c6UQcMU8TBOmz4bjhfXZJRHI5s2tJrjeZ0Vl6SAslg"
"yKxy4UcBscQylrKGttJD5nBDYZpQ3azHSByopqDVMC1E5btpkK0VTGmTRztW8METy3IBIADDGaBfdyVtHqOZq8XGURqM7ZN1oLTTFth5FwrSmgmUINoWkyeBCTDQXcUD2lNMppVVkcCfkpls4FZv+x"
"ag7w0s1hJ9ASf9TlfkWhjx4dPEZ3xXHEmPNSGADQJ9-HZDbdUVwmD1r2RNmGPQMFVPTCjAWOXCXGWXl119Q92UUwV8g4whKTIuOvxR8BUrYKAOyiWWhaGWLf52nazkw0cJSydaUa2JFbmriC1B6KKV"
"RXShIRZVEICYnpgDDH5FrD--8qGUXeurPfRV4GsL2IymSpT0PskRSkBT0EVz5x-fUQuBos5ARiYMOhoRLe3Joox-6FzPFdY-upsfFMFdCRuiUR-G4RHQXNKIVVpRXg7+SiIphzEILK5iSy0jHtGbdY"
"gcAW0nn6n3YyeTAoikayYJjFCCpihLsjBASyt-yMuQPI3kE2qhoWHwfxMEoIy0W4ZxcowH896SAKLTcXDVlNxT9uvwK0LWkMZ0xppJyU4BblikSGyxME4qtH2ZUlDYZhzR41EgylySJvuLLPEydIY-"
"7SB5uYSZGppcdTNZGWJlEOZ+kS59AQXDLCp0BCoMGoxA2Etosdsw8BtM-sgI89KaWwPeQS3EJmAEFmOiZDnuaL6KUqJiqOP5tZlM8XE2WKCJG2uA-sY8dInFwnAsI3-48wvkFbeYnlxM8VsCZNLVNi"
"YiuAPFJBFM79xYep1WqZKk1JcVUevHzJBuycZx09O6c+53CLQSiUJW-qT13KPtI-r4qQinii1-iTDSQNc7gp7HKYwH-D-GuvyN8gCrgJRhZQRhpGRzwFXtngnsj+YLTYKx5Mmg4JtLBMcEa5FJexih"
"oMKDJhlauoZpRSk0UhAxZ+2IaMnc2SAWxTUBylI00xPkwfqFTZgOzMSgyJuo2tUIFSjrQCx9gGE7fColWNFEY9IO77a2hYOIYcjqjHAZGSU1kpaX3TIHLeMiNEVJNOGBTdbJYDLVwU9iBM9RcML-gY"
"ZlcrCZGdKzCeOl3zWzdaP3g8SQUCOJ4f8PFLC7gNtCEGZpehYaZLQYbLI4SOpqAnkIweUk0kcgTSaeVF4PIB8NRDfLYUyjpS4PAOz54ciSKt--ckRSow75ia6Bjmgnl-jQ6XgL6DjCZA9NJkBh8dcD"
"J9LMQ3in-HDbvRj9ypR6g0coxlGhsVk7VMGQfEtVC-exyqQ2EtljS5YUPcSagHVnii1UnPtDViW0Ky3eilrZueQNwpRnFywY2EPJIU+1FUcETFWwIYUkGCqhMHvwGRJigAyiz88w5SnjKvSNJym7DG"
"jT8MAmFkcA-l1j+EeY7AIR6LHK8fOcAC-3sGiOjb8c9Ih8MJ1NgW14iQNDsQcmrENaqhcGtdGlyMQem+NuMVDtKIDGFsRgMVSn1UGjZxVhny1ehp5O34A9dOoCEnTMdg2IXBLwmSSMEFBX-5UEGIzy"
"a0opqD1Q-M-CmCfnCg9Ngy99JT9uwdYasEQ66iS8od+Meak2DjxCnMIoR9CHQ9-iDpxZjAQnUIEu9CSt9gobHQJyUUQkYKZXTFxBLpecOBIWa9CEt40EWYNsBMKiho9CsoZ9RMQ0SNgkFxBCU8UCKC"
"KJagGMBzDWrHxECjzdQm5gj+FP4eKgKCmaM5dK0xioo+6CGOpoSAvoUWgxlFtsBsgyfeFm0LKjihSaPIEdNimIuoaBZCipD6qtuFn-yZ1EYhCaCX3vAmctZCros6J4y6nqFGoS6MQ2NJA2DVxqS9vA"
"FRUQrJqTCrckOiKE7hhrauk6f+PWhhM9IYS4iIndC6f40oevIhISiwBuGrxSh9OGh8q1oAfoFvOIc+QxoY+tyRxIuRQgVjjApYhAQAB3DV+VgAEpbJGxbtv-9EqXvyQlFO0fDGg9aDIV8VjyUSvD2w"
"hqT-CwpiwmX4eZjZC0UPlwCC6JooZVn+o8kTkiMgeLvGGFMKyoU9kcEE9YAXDrpK0yF9bNgVQ6fYyGRSA5rgs1iogClDZJM2eNkpPaE8rDyLoaqFugzisr7MIsPBMN5uCT0yW+kRpEUZfAGRDc7lti"
"MwQjQ2lf4aSy2DdqmPw73qm1gBoyu7VqbQrhJh8XwcgH5Y8HFTJJ8r5hMgsf71ggPVRqAsFC+KZz-zJEDzBadTTI9hDJZLLJJLg4GFYOuk8cv0lRzdogpQIvjig51ghw0joKQYYSGSyaEb7ugnTWUk"
"ixdO0MckADC1jWGbMF7t4LxKjLiJly7MQDV2lcE5K+w4gBMwnQRgZOegNI6LFYgMUBbwSDdQkQYt3RNfMBMK6KeutpIxPMjGexWSSP6Qaox3VktUihWjyYNDzibFXDvEJg5PQKJQrbsj8cTWPFjiqt"
"VCCG-Q20RkDL7taSiZLKZfdCXAHc41hNIH3MUMiVyBxJp1aC6FlH1E4dO5jXnSVQWTUBYTEzDenVO1U2020yaaOJP-BwAwFROMJhoJzml838urHYeWjlmVJHHCpEhBmRaO1PYZz5yTvjez68UvCP+s"
"OYYHKLioK0hBkVoCBANOXedaI3kBGITkA+HLtWEAjqnEIg5lBBBKdkyxsbEoJiCbgGEP6-MD8KcJj1lFCcUUZD6hQJYzQWcNCAGUmsE6J3LAqZVxuFslHy1BOE8xWFMdvpSEn0iNx3xp5QHp+6rLKG"
"zglNkLCKRSGMwl4dRC+DnH6jiJJ9RA5C749AwKyza0KyTnGOE7qAEx1e0h8vi6iAskXTIMuD4B9ZcKzAuzo2Qto6Qp8rys25fDkCQLJ0JVfAqDFBNlOMMn45RB-0YhgTVpJrDNq4P+Nf-Joy+kQAHG"
"j83zz4TsvLfBnrRnOnnVp4YTpAevLm3ZF71AiMNhlA0nqgsRMPDt08oEPh1kQQoI7gmiwKKlN2miYCprCx5HjJSIqyg6q--29SGgFzXhJijzpKzj1qWGeREoCYhTRB6HmAwRpjDdsTsIAlWt4X-+3j"
"kWX4Y18NJUgucLuM1hMQVQ5IYCx1jHUweNmgFVIGoAhmECqcZNYrENcd-9qMkJ10wlqi+YyCORjAICuGaYbQeFxTV9IIoLHWZYbmcXAR0tIddCVY-YTl5HpRs2xRLqhE+e+Nx-bs7YUujkT2nNFJKY"
"EVDsflBJYKMsf4GKcNgBBxaTAs7Vz-y4lBATRdxkzHQThTKJmjdgZh4ymfdlCwmBvy0ifEu+CUFTbgYYjZ44jaXxUeCvsb4V4ecVkRmmEMYAOgQgaig5JIUg1zT+qyJclFXe3B0CBp5OPCVgej9UMw"
"sc2XAv+ToZxcws0rCAXBNhbiOhfTCOpUPTaQ3nSwXwk7TCc3JSjawtCKldzmojPoYrkMLo7-JUmkHN4THdhYUmAK-zIZ2dPSVGxxmDjIbQojOB3k1JAyaGoCthuCNkwBpBtGJYNldCesukwHVOCham"
"x01K5IK3BRaqQeLokxVjZOCTX3DcvEM3QaXdHdpDw6I6BDjMr-iTKChqK9MepCOUC-v-jZr9nnIpPZSY61IBjgyWsIQbtVeAbe2umQ+TMe9SuxeWFxUaOQK9jBR8AZuC-KXxp9NxkY6xFI2D4CRIW2"
"oJCAbmiEGC6pcwl2A4W-Pwvw8A0pOHV14SP4wClpKJM-5kHMZ8LR1NNJUKxVUqpKOF0NSVgxpBxj2UV1ngXTlhPMpbaUxKR5WXwl8vdZrGdXEz2YxVAPsMVooyCsDn86IARwIGFe8tSGKy9fg-d4YD"
"BDgDscT6uhsVEPO3gp9gFsHo9KozXjMJjiF2+lMNIM+zwTUHFsNNoIa1nI0b2eAO1DCGwUuFcwYEjnIlGDIqckhzP-Aopp9KI+AmNILwwXwvxMUf65uYPKww6GFAj2My0Ybv4VthPEf5b+jgJPMTUH"
"DJKoBJC2k6B4fQSto0lEKgiqV6FdHTGAiJpDkJMtlMY+fGb2CU3AQaaOLYA1RQ82LjBbTiMmmDC5WuBGQs0eJefJuI8I3PVDggAhl7pMBmYSphn4t8ks4KE5qbgpYNHRVFcYJ9Nul1BgokxxjTHs6i"
"8zyA2kwxy4wHFELWWFUCWNNM9pJQ0Rk4Ep50ZIeiIMk84PmsHPCgoUwd2VOEL5-RyQCitNATfNI7AVk7kjzU+EcYLWnqWsqTODqqXEYZTgpcTMTaNXZXZs0lYQhu--zpxZRxxQRMcUw64HX-GoB+GA"
"s4I8iaUBUodrFyJBIm9xWeCwCJxhZhlDlD+CGNLRkmpteaDShS2JWRePj+zQwlpjooQtfVqSsrFjiWG4SMTFmCBMtjpVNXwIRmmbcDTpiGJHqZWVfLGVqQSNjsdlT0Ii9QefPSdUS8BZ6MCNFwATEo"
"pb0wz87A5MYcjuqWFpPLnr7HQ8l9qi1t-PZbBQSdBiIhhESTLXYgyKAK5RzzjgoQgYcn8yEgBQtsbbgl0HdLvg1IhfDAWR7w+vfX0BCawW2O3VhQSsoHf2p0u0sB12Wv2uLyQGovijq7VUplokxFSp"
"rC6x86mf9SeMBZp1ITVIu7ATF-EgA2UtCS7Ujpiq6eMQTG6tFL04GWeMFRiCtOA240BsBbTkHwM5d5AEUPZgNRHI6p9COQNqhkgGjsEmTZpVBniMfwzAbKqAzelcQz-Lmo4o2o9-hGnOFa+qYgZh44"
"XMS56qNwJJsxJkeWHho4q1hcKynTJ4HqYSA9QVvncuPtrTHMrSJUAsdNQIDzCC5gIKggrrJw11UZa8aECOSgTRFayR8AtkEjBZ62xsoaMCtsJWFYpbXRIJO2Q6hiQP93kVENyVFyEEHBWUMih4BfI9"
"mIklUM2jROJKk8lx05fHBlLLB4aiTR02uDUfZCoLC-3s9AP3ibkLLJUmYUy-y5AVZPQjDzZ6UVDbJXRWXj0NCiMIPFHYR1rccYIm0XEE0l1BEgj26dMi2yQR1oFndKCeFsg8ENpqlPWs0kCmGdoeYK"
"4ZUMp-gbNHA2qFE0Y5tb4jnMnkwaIVAbpo5MmWy4S5CTQ6IsaydAkroCPsbahQ1wzB5A18EmjBocXIcBKTD7drBAe8KrOCHYtJIZoY+BGMdVGZam0kFcCCgOjZZvLCigWPo6jW44os969M80AkO3wk"
"VET9VcPmxyD8bibaYqkXSZepC3SDcZ80Q1iUoOzVcWb3Vute0j9tJVgGPpp2ymBtRKmG1eiUMo3-XjzSWQRZTCWF1pjsf8qTF2ACTcc+AvlAm+-OQFRaRNOShst5pFsBOHXvWSAHyQCQURAEJX2UQi"
"hsgRoIqE4HUnJ6EfRikxgps4NWmhBO9gl00spo4Ytqww6HpTusWNmpnRe36odPlxg+MlIrjDR8aBJQYWQZRALuBFMyTEldTHRpNgQwdhIfMYC2NyzaChqK8LVYpdIeAl4j3gHA0FdQQmmfnslVKMJE"
"eUusRH7Qzi3Ur9lLEnBAE+k81BNATgvdA4gReQBPzhIFukpB71tndRWKDccfoxeIkGGhHM58ySfXyZRV+C1tWClDITIKFdTDFBLAljKs5NWZo4sp-8nl5Z24SbxllvB5z4mP+TQCsEupkWf8zhHBqw"
"PHoh5AyoGatvOD9wjwvOmJsZH8MDICzjERR1sQGRUgfILpTQ-NkoBxrpTBUlREqGoRkGA5mYLNgcAmXJUs4g-7s+fuFjYZurh-IIFpkAIvISIGwzRArYwJyShIw-kC5T08hDE6uEh-tVD7FqLz55Ba"
"FUEdAXV0qC4+0JHuSt3XJLMaUIXmIYHGGUrHEQ36i+lINJ6KBTSPLJ1wCYI13Or2SgDBH80CqOtuAo5K8TTx8w78XWvprioDwFevBZK8tLkwvRjWD62MSU6BoeFHsiYOmgpunoDhZkDwSt7aPUQaok"
"f7+EaU0k2eU2qF3jOt+NEjus1iuE8eN2jwpuBctYLIGRUaLUeUOihNKRAvRynYGkg+OcAbM5EGi1hQ2hptmerOLF2UlN9PR0qUVJFw0XNyxqIAKl0wxSYJ1lae7hnjSzFeV6J9V9YTTpJxIL1bzEWZ"
"qXbxkBoIu4mk-jFUtL5skfJrnl+YkvjmdJGJYIhCM7BUvwwqgpEUh1hTI5vGa7TD38ViPIOnUoKDrHJdcMg8iwOSyLBhLH5nlAiwkHaoItcNll6UvVm6CXaJuTyqqE8dkvRD+pYSVxlmpMceExIWAJ"
"NrEhajelnoa00lQio8bv6qGjdRZvocpFDklf-dxRizfcfTS05E7Yr-H-AvP3qjJRstg3UgWNRRDIU0c70ctlpTxyB66icRfLWcFLkly0u6G5VMrojzoB6ZcYS3paOjJiYtMLOVZZTyR7jUEfgFV2fd"
"Q0RWqhYVqbg+slGfCVZvxSCPLTa+blj0DzMfKK0DE2qkJyN1iQn0QVNN8qZOh5oPmcI48pg6wXgJwpCS2GETe7TzgRhVdRHaHl6q022CFpMZBcs+cCcRQGrQBUwOjsA5rPcHfwPj76pLEJVTIF-1Ku"
"NgiJ8wE2TU429XpQWS9xcdxIV8U4tJp3hLZUGbslhCWXnpczxcYQdYAnGZOpGQjBLqJcWafmAR7K-3fHJIeCQeaMcs-zAHxPw5Y2AgBMhoVmGJScO21zuWKTZUdOeQXQcBJmg4EkOqAQZMXHmrWuT6"
"4JbH9FTHnPDrg7rQLsMJWWZ4qSiC0Byd1iKg1slRRWuKPma0FqpJuq6M2w8sJRzwAU9mmT+HHBU7IzDJoT8oTjBgbjCRtrwbZKNCA8HMTniAkxG1wVxKYIIOp8qrfBUEpkEULdy2U3xWhYYjHKG2GC"
"MHQeGU16DIrrBRmM2hqPzOqQqiSRDRM1kLICsOtmFk10sEU83i5ic5RZ0hUceisFfSa1xZHwYyskVGTvI0djcIMuMdBI6HgWgIrwstowNJkzUbTaf-Crl1-CJs4855fqgOL96mJZSwwNlcnsREIl8l"
"gJqKGt0eU13iADOqlTRdiuWaYgULVDYtwY5XeHizLfGzaH4cdochcR1I5yU28dSTbQ6qNyzhYjXHDkuRQ0dLIwHqEjYzbj4zukAeEr2o5Uc07yCLYFrswrCEAlLgeF8giNyOzAwplkaxbBZ7CA71qG"
"WY50fwhuj+PhsEOtMhyBDFopCe4AmJLYKWGy1YTkKyivDScltSWYjrybmSnH5g97AXAzsOhjhcdLffj82qx2zRMulvTVFzSLBFqxhbXWEkYUxHUbZYoXNMyDnWW1wiB9dBiN3YGiuEe4zRixMWEvim"
"n-4f2c0vhAVNMZSR6QrQ+-ghpTtG7RCCjoj0so8zCymMrTLR15QnZIqHbDigxRlBBHQPgklld4+dQj9fOVTJf8qGipCuLNGrh4mhwJ6Iqp1n0DLTwhx4pFQErZw8bSLGvPrQkl7hdu1EWFuEByFaOJ"
"DEEJOIiHcMHqM9GZA6Te5eQgTLs1j842+ICXAb+FhoLDeAGqK3o0mQjhibRBcTZYjMUmWxarAYKqZPiU9EK4cyLSWY9tJQy9zX4XdSEEDAvK97XQuWiYSHgkMkxKMu-w6SK6aS4KAx4fBOriJfks51"
"LMkGGIpeCxoBbiiU1AXym-MG9FAZOGwZgLpeSchtv-v93GCEDzZHLobzB+j+POmqSGwLTmxlUwDcZzUZoJVidMQjXxiiGQbNcuXJDHMCEDq+Ix+Zjl1cBXDqhQ0l+5qp5haPKKJup9IPuEFqw8LJQE"
"JXTE86jRt78DGyafSNGsvJ6C88wAyscLUjd8y+HIShh+ITqIKAFLctMEu4Aqku3koVSaJ4uKM-KJMUQiB1hqsR4CAoRqSQjT81th1yuvK6Y0Y9BiqyUqIgREFnVkRdwHQhSip1Dj8BiaZxTeBj17BT"
"RZG6toTF4oNurOCCdTc0EZxCDoI0oU1RJ1dj1GhHhzURYODNJnwZOgUJskmhbeYjRtFKzGPGBE8gJfYX-MzDSnMJO2sMIl4pLV-EkGBTLK57RpIqCIcYtwwSAlZ81eOPJF8AK0PDhJBoI5wVRS0sGJ"
"50tTTA7GE9I4mMH7VVCNKSMKG4rMogs4wf0G5uCDyBWTiBezZs8HCsZiga4yN8L9FCM1B0KRrG2WURAHFykqmpGVc7lH2G2B6ABZVYjQycNmcNVfLKqZPHT2EpPeR1HJ3Y7DdMenOMJW4uuwVZes2G"
"aaTEFMXmOyjmkDwc1Q7bJPpCHj1mjxxpgTWI3w2WL4JG7-+FfEsNBlhXK3eIptkm4qahQ+YXdVq253jg5o5OLpKT3G1HxMRRKIDBQt7POj0MMx026LTZUcYl-8yWjh66K7CCwlRvvOw-vQap9aB4bz"
"ulqlTHkM9ByQZ2-DYTXeaM4wRme9GOTFnzQFstOGyebNMZZZFHcs6iovaxEE4wUVjitJMsk5eCr7LU2ytwjioycECRTD-28DA3jhrJuWefaASMYPFjEjwqKDwSFkzGUUIYDeYHntlIQjHDn1-zpdxq"
"8hefCHLpLADHzzjs87t8AqRRBWe8gYpXh6iwUwKRZCQrKAIqrqxHQRDk9nZaapnyMTAcmJlqYQJW5IhVb2eTkyKhJvMGgU9-T0lNplHgMWTLZC4oos+hki8o0mhUFcxWR04GIPAchaTduyNOKpTlJM"
"a0VzgOCnf52cjIR5BVkplhvDQsv8GDKV2udRXJjbI4j2SawKwTWbRZJt6ISEBVefCLzkjsiyEHGQgPVyJkqTdKYpZFUffoEkBmITfBJzBskwpoQnMLPQgFySVclCipgvraXG1UM2oj07n2Ad6kKLwZ"
"w1gsOiYEAduBjKLIRdYwhucPVEnmYGJQjANi0LeAgrxAZaBoiQgBOTEmZgSCtOgisTu8RbaIm5hsR0GOmJx7CYVTbvptXr7a+XoiD0YTyh1oHyi2qIvAEU2Jw7wTpoEYl7PLx0R2Wk7q8PlKauoqFW"
"DlwokRhK6akwr0Z9zENsBwzIlMwx5zcJuW0rTEgaQpF5v9ONDk9Bh7iCwETmh-8P7UR-nU08mjBqqkHHJwousCwmzoL5x2hgqHweqSaEnEVzCO6U2GAU8wXhgzQ-WJAGP3qDBQ0dRKCFVjxQrtkmNJ"
"QrqykXrqQwyUxplNPG3dkuaIHQqT3A4LRNXVLEKsF2eYkKKaYxNhYdJayRCusBDqL1aEedIxt2bJeShp6ow7amhu0GE50ENkmba61jLZ09ViM8ubymQzU0gjic0tuAihXJ42qmhopahuKtFSthJdrK"
"ivmYEpLTjVoJ1kyakulzuCtMYi4gPIwCiYyCmWaHSglZaAH3AzUukytUukuSH2+dwq+KkiWmzYOXLrigrL-1Z00Quh-cSXDQOgBeJ9u+K1ldC4haWopB9KwkZiIxfDlafGdgWmSlzzYiPdEJKOpOnS"
"DQ2HjGlMSTV+ZUMtj6GGn4KqoDiJZbqJiWgGY3U32GpALx1YPUwIRdu3neNG1X2b+J+CGQbo6cRyAp9AgjCEKbH1kQIuZZdBYhGsA4+Qiz5MlZjlXRaKqancBBU0QzhrHwpCeMo5jjmVnPpKTGR8Oq"
"xxALKWj14TlmRHoxWRstsOlBBXWJx8NABp5muD1z18iEg9sF0SJYU5O-yxiSWawQ8eNK66kzMk1VgDlI3fSaKDScvKApjLANrg4CO4mEXbTDje1u6Y6q5f+JOvCGcS57JcQ55grjfYjgtJORN8QAwE"
"tapnVRNOksGGlIjxiZZGWrhLKrl2ihKqRImgOz2ZeuYKAP05rH5-4dmMxQyAJSNJKrjyRts4q9nMkQDhUlZYm+LocXSrt9CNoiqc90hK1MEzwmkH2GSUEkUBdgJBwSZzgorkhEW34OgoVMPWX8MW9d"
"iGcAx01E+xFUJ6Px6pUkQZIuMyOrnMZjE5plioJOcjjtctkBLDxpWZaDTCAnE8TxeeUNjckriSdorkKgjBxBess3yTrbPdUwsLqissyvrC8fkQcnZhRkI4JQbiJcZN5PTWqna3SvDzfGSGExpvNubx"
"pIVv83wd1OQ1JgNVgH-gjMz628L8lxgnCExuIfd3mvSU2YcG3qm3Jd0qSMo82XwrhFzwykhlytpwO4YwDB+nVlh0r82dXJjSA05SCkyhcgMkceH1DA3IFnFDo7H9Pl6MdzjZpT0JW09sE16wgJTXxT"
"NFiSCuLaUxDFQJXKQWIfLZorjdJDr3J7J1h730FogYKQiIZvIEqP82y0yx+wvB1KijL6oNJ0GOiDFVBD8IEIyZGzLVLDQKnA2B+DxKuA+iLtDRFXLRd4Jmg8hJbAzCFuvv5CawyzhpQeozTScr36KN"
"6tOYuCyI-JZ9pTzQqilD1vQvLK8xRikzrbv6HJO4bf-w+HXVkFGchksc53yet9meBSgwBYYUdVQUvmEWOZIX7sTUhvGIM8b4-LEyxEtrCkxgXKIv5e6C2SQWMZOpfg+7QGI6Iho4OypWEdHKpk3BzF"
"8+wxxNPRPzJDztfNkVk00x6l5rPOE49QACOcQEeIjB6CFUqqqVLimokpaUlHTnMlIdqJeZmwGfKT2EW0Rmuw0UMOYWfUOm1PHCgOTr5LPSESbTZS+ey2OJqAK6vAvSFvBWiw8CjR2tx0E88bHMckEt"
"sDUYhkR3i22waRXyd3mpyOGbinGGtQqnK8Wy0w0cQlHSxvJWYpHMNIDANJmRiD0BcE8lZoJehyw2Mr-5kC6nMZNY7QYhDzSm19fHCJLLRN5lRFgsF8NFw2EXH5Va3w3lDlEZv+JNFIBByQDHQcE5J7"
"mwnGh4oTqIygx-jwyBcQmCwCOvUi4WitQWBkpiiQvo50tm+RS2tKPtGjcVGxZL1QoqQLhmtQW9EYgIBzEG1E1FNlO2YWWOHOCenTPVuJYZesefJWlkIutFVQGA1RDB7E9jPAC4zjh1rFxFRNJU6LQP"
"ElI6hoibB0BGnSQ+U4IIZwJ8bA46Coj5h7CDcEzwS4z+blJzgCbQjxd3orTYHuIPB0XFLq65Qlk49Iiki0dJ2l6TwcZRMNJHW9nWVUtTRGOwaiZvd1GOLX+dKy1FhJDqLDHTWu9DI+zRGMdGNLDA1s"
"0sA+MWSUM+X1ItNbeESzTHF-8+AODoPiHEtKnGJPfyCU02BtW0RQav2YuAgpyUbOMdGuANoqwddk5SInFcDMWQYHVov+pUxKI80Jh0bD7YYfeARKKeMEootIDm1jASEYoK6ArAGj1ElwptX71auzcp"
"hPcDLwWjHQ0tJOJy1SOIbWkZ6kM41WIxFdBJj2ewjKEqgMoaVNHcuegaCEZBalqYxcLSFBa6L0A6mz9RBBhFcirsCeCdfd32KzArpgoU5mLjwSFOHOj4ZVBIrRzWaGlXonxXYREXVmAxSeXaSZcztH"
"UCXVj+7dLMFkIrUVGmY7yTvfWriuu1jnJZku+gAncZK+TIm8WC2Wg8oNjh8nlxacVO8kckGdMICZkoIJNZCDFIJS17EAkirCW0kJFTbSGUBL2IuZqgHkwMh4xasjEeZSnWTZtVNybv2SwMqIyoWCVG"
"gLJwYAbs7LTXtAUVIsNxRVzHWupViMiruqH+SxVQE5RYekviiSrMwWQWOkUJyCyZkabLZ4Dp1150DxNgjYQYb6uQHHbvMTQppfltV-p2pmSQ1S+2RkkIbW+QSgzmiCnlG-w9NjMRjvkrSRAzUdiHqF"
"cnRoFUkynOLUACH7+6aXGcZ3N3KCNbhEHEaeQgWemcWtD-9eoGCtBf56IwFHaQf8L6+O+DrtsHRQK5goTe8Mw2MnEN+wNZzxCLin13qm8W5Ac7DT0+4yYurPrcMWygh9MX0728VEQCiyjDstSlNNoi"
"dmTlcMIBt366Uw4kSAo8O-MOGwDkvDe4VYK6KkoekiJzlxwQcE1YyQipKVYPmV8mkjfVwhlqPB5ugdeYorAHFhoWK5jUJNjh5hwh6l5z0FexcpUVzQvNX3fTw2QKRaKueGGIXZ9+smobCpve+bMi-+"
"ZftIl6Q-jyohtiQOmGdVCkE3F4Gwy0dIeKlN-EQF5gpmglDo1QenAcxk3EfBY3FQ0NvGPy+TfWM9GOMhk4ynk7ZY21f-t3S5tRMMBVcFS1i3wft4YXUZRNAatoaQF2qpdgmRWjq-lajtmVfIVK9AMF"
"NDUpdTq5SBo0aBRAIVvmVEN4fxdcpgMJKXDa4Pg81kDZ0+zxSikBwhGspdNXw2No2XmpJtl-5OPnPlER7CCyNGucNkVVSwUn2bKsrAcHDQENkkSRvsZ6JYr6zE30F22MXLRUlNR3zR4Ng18YcVBVnE"
"OLsuhiM0Wt2V19IwbXgSxcIsaBtzlfhsoGkm7q65X9W6IHb5qsVE62gA2gW8UeQPmiHjcLlJp5huuhh6xhQZKJN1j1jEKjUSo089AxXxeMB0Fcr9DRskEbGMMxjRMW5mIGA4n-Lw7oJxB+iyWWB5qD"
"4f1JAYIKM46QMWU1Cx-poKCzSd+UnrLoDMxcU94BpxzRPNVwtwHC7UpiZRksOpIo9J86eH5yYhKqFyi05hpANAyD3LWSaDBgFBWD15qhnZjwVc2gZUJD1xJrZO0TJsHbVxQHNYuzQMo50ZuBozTFDB"
"XmZqxbhclf4hZ4bUDxNCajJrNaYd6P+JLPA-97NZYlh7U5UaZCjgsJ7hdDaAm5GQx41xoilnIS+AS57-h+bIwhpLeMR6qWLUllpR95B95o2BPkbuWzC1xqmT2EwmEunJUw5x4EpKA4STLv5Dc2kxJY"
"wBh93jEWf0zygzZJbe3UhG43-7cTgC10bYVVw-6Jbj-Rnh4nPBcAYASjSJ5JJkrCEc1IIrcdYxcPn5mKgFySmZS2gQPTGv0ThDRcab9aiTTfFxT6QjHzKhppIkaskkqYmyvGQk65KqId6BYzMut2EU"
"0J-86lAfGEnuCIg3EskpADQnuB-wb6EGWiu+g4LUBYRDg8RMvUbzP0zj0U9eFQ6CMnPlJh5G-LiqyATjtNLy7BlfWUJavMB3U06lCg4UMzpjq1lvORlwMwI8Pv5uSSJ4ggWARhO2oaSDbDcgHSAt-W"
"0lFgIjpJwymxkFWUrl818WafR0xNP4K1CbGCDTVcml6l0YkLo9RauAsbfdQtNi--qaWgcUi7CSV0v1zHU+zFF-2JxJLPSVAiNeGM5ayUvZ9gZfdwD1AfD8U2iBI++KRECgRH+xy0DLGuNZnphjq+Fj"
"jBugkqRTJMWQrPFgzOXuqCWwhBdQV72v72nuSvwdc1J5Nsi8w+Y2QclqeCTQU2iMxoH5kHMKExfkmjLoikoK5MxQuRSTF4BF9BcWyC2OLL7zlM6yvlxskUq5DQG6VygzFo2WqMV6Ja+rA7QGbsxY91"
"BkDjohn1v-P4PkzX0HftkuiBSDe6ZFiF8Bzik5A+Puay0fvOOEF22YdPJsesxBUCuaPnDeuqTF22cMLBZD3+QDurhBiMDFAqvOB4Cl-zr2YdPEGWpJxHxCfU+ziBpDcA7q9NwgwzzWVjkjCJ0bjL7r"
"rlt8WvXMNMNDuCHUkAmFicrcujiQmDesL6tysJFQjKQbGq6FKXxc8EAr3yqcHqjQZfb-B8PLy6Pxc43DZWBPekPDZw6JHUSDXDp6DHlNGCiqasJ6ZraYaujgPIyVK5nR2huFXyk5WK3VdNJPwXBJ3f"
"y6S8usDKahbMk3l1fCE6zCeggmVswPEhZsnk3kHyXNS0JMnNvizyCIf3z+QUuhOUmY39bAHsYfWBORt77CbqO7jMJkGwhpCtQwzNeTYREFASs5Qga99BQ2Izk-jYAoulEmguUzm3vDlpN-5VxTK5iX"
"tq62stJ6PJ+nND+BoKSEx8zsggqNNRGQDHa8OPtuyH2RbG+LEr02FviLSdeQpXOiHqw1Cn0jaUyu7KHlGamLpZiKM0BrFi0NRzxRBEqFFdNkN7Bf+JwJW6gmwmLKiPhkytQVLzeGXSQB5OwI7SiaSE"
"hE2Ug4bEPqwLn1MT5sEYx99kvdXVsNZBk0xntdac6fbCYrez2+BztaXoKzAIk2E+4wktPHE6R5UJ59srrmFAm96Vl-Qp5CtRnFs8Luquqi0QVQU5p2qTczR2WGyj7lnwYBjMBfRo9stSwUBODqq7ls"
"uNyZ2MY7oanwJxKNgjuYzI9TN4QjRTP+VfQVxENqii0THcT+F9ecCZrojMxdoxzYd76AqIp8nwpTQXXeAqATRuo04SDag9DS5+AEYExDrwq06AYWF3yLJNFYykzh6iiUVNTHECpjiCJICjWdhMgEZ-"
"D29P9m8dnGkAOOjwbtzHJwFyDk5bTJdAIynVyZAYu1jzcvcOWkJrxmGNszI7nU2d-0Jcg1fq42HyS1Akskrl0MlLdCi0uVWvNCdcx7eUZMsAQjmAqSJFeHM9TTKTjZBNoA1BI6pWJ7SAORuAiZF6pn"
"qMlxgTsxHkgXVIdyWt36SGSj5dpDkW6gTugxC3AWkbaFgpdYgXM4zwGmswPHoQYv9je25eL+XrWOxynqJW5qNV+Qn0mB3jAGgi5fD559t+L9tDNllFUigMElpr8vaJVDTY1Gu65qcF1M1iBPTBxNGa"
"EWMjxORE4QxHJk-u0VzoAmQdMnQUfw8dWRibwYyDAhxT0bT9QgzW7qEcQBY9rEQ6DC1YisLS8ACo7W8lcMjhEioCXR1ibTYm4jLbFIJYqsVhanuVE6TJaEWGy7eaIpsMFtWCp4llA1FAcLWa9BskBX"
"zkMQFASKeKWo3Ir3RBikcA85DFPHqXwmAVYOHUomYWJd5Ofil8HtqdUs+xwNHBmJiJ2ZGiVxcGN7p6C6MubTmIDFrlvSxobNMOWWWEwo40gUCyBfbykbokyimOi1F0RKOgl4MFTcYi4aWIRQADb-Io"
"zPxdyFpn8hgkiGCJ6UrstOdGo-e-IUEhLcOlQfLxe4MyIynnA4wyRPBTSJHGCGEZC7nK8OzOplebBJ2ALC+1SUrK7Uy7qbiQM2eGg9MkKBLiJNUzSCzxQZmF+TilHIMlEnqaAxg-Dz5hM7JMBeG3-C"
"lxRSRUYyBP6Sm4DQgZSwVYonQUEtDknDxhZDTgfvbSvrZfDe5UxXtK3OGULjCZzpjkpswlgsA5Tgj6PfrKgp7Q+9lPHP1GSyD5IWmIl7Kfet3XIDcFAhV3CQFsQwsY1aL8h3rzJpplW59FU0E18nt-"
"z+MLEeK0Qqd08NjJGFtBmfywBUY4jWkuPjyWuXilnP7PMpL4mjM1fP1knlTWGbdD-5kc+F8Jtn2C5gy8-43-J-78GBLYD32ATSeAvnVod8Ozc-e+x6hNWVgN2f9f1ee+fuJjrkBJ0uhcNZmObihEFN"
"yJB8b7nmkvONLhwjPQeIjq6JhKziaygyQa-wzLRuFQi5yZQeYZPZoX9VBj9I3uax5rBIogpsFgEIMVMx1ATWThAJD+TiqudNeQ8fRwXriO0d3GM0T7uJyS83SZyUhhPFQ8fxprQYDJIruC8cPBh+mW"
"ThJQzzKgBl6rnigZSiLcIogg1yyCLEOi2o8vgKGdpcgCCrvjenzFk7H9FZRCHCBKxSVySfb4wzgrD6fVt-C-MzOMl7Dk9TqcPWPYjTSOx2cJxogwQlNb-8mVnmsdnEUFoD8F8P-S-8qCxxOYXUldD4"
"DEaDWKQTSE931d8uvOIQAGn9mdxFoaF9UkhREgEsKsHjRR3RR4gVZXlTxmziMU4UgTLdwodzvEWm3V+6XCRGoA4kNZXW5zp6UcNm7dCvJV5jHH-z+MhucDvF1YygFZCwIoSksDXZQWbW925r42m7z1"
"oPAfWLaJ3JE8oEFYNtxLLFJCEh0RQvsX2qTOkNHJdxd0dpZNq4E6etz-8DNvCTYiDPn80UtBmpnA6VbUR9BC6alSWuWcgSH1fB2WWTJdxyQB+KCQzJG3Ec-YCKRT-Z50p0Ps+Lw2NA3utx+LpGlUQb"
"-i9ask-+v-OSDzn--xIPHL4PLD5jKDYbO-8--yoWwYJFckq485QCOqInHT3P8+NxVxxww9A-Wo7aNCA9YapSg4bJHQP9vuYnKV+KCNvH6-gqJYwktMNTuSZimY0E5xbSSlh6vaBs-XQgvicm28gKba"
"nxpfCNy4OB4+o6rTX90w2VQRoXlUJmT1IXCbrlyALvcdR4FvzHiyPAfQEscvwyvILIbKEelZYpAqdeQYktiVymAQKcPccsjbx-VNNA3STq2n9Lyd8MsHwGZdbAjbCu1hhcRY5LT4aE3S2IZ4g8ADe5"
"3fKaYrX++4xYbykJWWYA2q4+QJ5SW+Ju2ng-odzcYVKUD8PhbzoSTbUet6uaf6Npjk3S--uU1kIRZIHkLIye5X-h-+tB1BiYSYpgzUU0p+UFvIaE3PM4a6wHiHl5SeLjukiRwbdLkg5kFmiMh5UWz2"
"EftAlVHYXmmCSCgNwSAFRhTcTdA6i08lHAYbQFJ9succ-yoLzU43qW5cXwDdZeT-7vXQnKWW4fbiShl99jDAJpELchw0+BW+lYUuXus568t2n4r9TqotNkKYY-Odfz5iydLMd0RoHu4ayJJhePKdMX"
"aTl1GUVAciakr+9vaYO+nr4oWsCOEBcXdFcJG6LT4IbwTmOq-KSKgH43X32qHdX6LkhaXXC8xk4FiK6e+G4B5xvEutyb2N45TG8PkcXtr4sDB-63rW2f-6WcvxXmf-1oPCB6DEEcNfAoLv-u-+dR8Y"
"e4g9mk2TSThH5YkHzi-b8TzlRqPngZ6c28JJYFBotsolJa3IQxCQ9XYu+mvcc6wB-C9EHYXVxyAkoAQz1wzyjZXLT3LCx7wlZ5quY8TiaD2iZp1iXP-0bNfLQf9-HUmsze8niiIgPrLxd6Io6PwsJN"
"p2PU11X0sl4bwoTnvxGm4KZxHZU03yWcYcywyxKSwWmr4fk02EhK64057gi5MbHjsRSEqepW38+8q4iqEUAHhiEUJ5UsGkAuezd9i99FgLHtlqAv4fA5zMRG-+k4Igr8YcmLGHemJ+qaap5heJScLX"
"3NYdnGBbhcDHVEnJzf2fn881OUCOU6P-8DRaq61FNWY7BAd58X-r--BwOiiIg5qErsdRQ32jA0kT9DyeuXXnzyfcSnO00lAXWK6RdHjgIa8pyNDhyu8q3xSqSY-hK1FjLDcgYKXOnQEzdYiBpLRWNq"
"s5WR7i8RdvS2nDVTHmqGBvETb2UrErqDEQW3oqqcTAsg9xjNZh+ajs3PR6r3sNd4EB8h19qa8ZsJifE4LHSnTFi3M5wMWDb-ZFZq3L1mQ8N83C+R9xFmaDGLC9SnCN4D9XJlA5ZwRrqrqAHJkKfaD4"
"oqknj-DhrfDLfmNkOsPs9-rd8OEfvOZBB1jDHWkMEnMaJB47AbaDhOZ1Z3KRPTYwn4XIkpE+5teE7Uc7Rj8o-4P-0dJiEdtwlppMxI9hwP-u-8G142VpHmN6IH7CcmlDh2sTdLH6rdPPeTWs0v-e8V"
"0nP6Ox8Y41Q5Uhvv-VwW7yy2wtWCd4dzc01COMRctYqh1lVX7L9Sm7GSyxVC01Q5n-nYBx1s3JQhppQ2KrzKdcwD-V00FpIn6vXvlWwhFAg4tG3xBzKIR4DnXxmNjUfl2852DmkpyhP1iDFDch4WI+"
"vmA+sxz22wNhhDnjNyMN+KnQnJLgE02EOa0x4MpIbAnHVZ0phs23WYWOieJHsjdCjphhuR8kP+4wH5fpYnvqfWfcF5Ez0zLAGIUkUwMkLlF-WY9fx+6evLWCkcBneFq8IKwNT-Y6Gy97tQyCg5f-6m"
"RySpubRPuMS6jA-4X-iZCzyPhAkUsdnc4fCDA5xdz-heq5bcT1NFfhfz5P1nI157qrBZNZrcyk+l9HMCahbjA2A3sLMdqqxFI8fRaaUvBmW2ms72EpqZkM88U4cycfasdURAxqB2HS2TdHiHebx0Zf"
"NYnLipp8LH+AKp1xoixeAjpbwYKfn4aa+zl8RxCq2Wo9FzRquhajkZiGmC3+X00Czl9dEZDynwLE18Q1hRNg2oIJFhxIj-QkYTkllorlITyyogbjb48LOzGrapdhCtJvEZUqb8jzO06QXPe4QZtzsl"
"6O6LzwijthGqJ46vG+vYVeSrUkOKv9a6PFPh1f-g9bGcjTgeMR4n+VWVi0DjDVF2xfHZ--uf+LfwQnACVUm1NxRLBFnEcsyfZ5DnFEs8kKX86juhKqM4CaAD6ZrQSMh6NU5yESLOxFYPxn1JqUVAiD"
"I-qgJgGJnPazOCzgsBoBc2V1KzR0K0ThGLYsmzUWayeQ+nuorfNTxkbCLDIiAEOTWuiz0AOHr-C10nTzVh7NXgvMHA0GCktBRE3uI509YCqLJdBryN-MZxdjkNTIegN2+G2FJFH0Q9PCeFk5aSRFw6"
"gfXIIpJYzikSHqntk2xw0fKzwqAA+h4lFvD5TnOAHJcENdBSLYVzMoHtCf9fhSHWzGty1aY67P5PN1VREExf1+pooHYiMEs2f-g6+yZkscoy2kHDtH7P-hxcpCdRDVBKlYT00cS5APA5vncnhMxRGG"
"nP-0avNcHCOs4mTLlEPLQcpSmI8dIlmklby+WIqFBYoULi3xmMI1E1-9DGtsoRI7wdhy8E12tLI6yKawZo0s8TAMJH-V56k54PFLLKEBRLJsxiwDIO0sNebHeVKU8yuy3jZ22+IFzTeqbZRAwaTWzd"
"XhxxFcdUkLWKzWUbOMHFeOpdyUyjTGDISffkPLwtYEkkx0CX2yqYA17gXHqb7Cz2D7CFTU+YPBw3z-B5jOI6fycwfP74HBOxyMF+zlilpRfq82U8bm73DS5nDrdDVyGXKAif5nh4Br-OqlCLrf-25G"
"aIOslrIjFHTnA-Z-+DK3TianYxUhgYZFyQzeYBTueXtuSrthCUk37fIbgGkC75BSBmEy8T1nfmJvISsSzlEHa7RYq2zzIhYBLCCCR9wA-cws1HC1OsA4l0cq+VsReYmGCs1ICSpSg5r6-BTGyRpj2c"
"jEb9RUC48oOlWk1Pgm-czE3m81KfJkcR9QPmIWskMM+RQz7WvK5FAZbbSrnR0W2cMg2RdfDO-BVU5FUw40CjcnzN7MJXWOHPA+YHVhb6d4bUIbroabWZKBXWu6FBH-ndjqKwnW+y5IWzzyKWm2a014"
"ueI2hT+dp0Pk3PI1129rxOVv7KOTNBf4nk4yt8+CkIDa-+-HUw8fjIbSZAjyPX-J-9WIvhVNk451rXEwO44i2JPc-0c5bZDSDBRPj05kykB4owRoC5KSEtEPJw9RM3wmaztXnIRZYU2ALNUkdONGdp"
"Tf6VxCNjKTLCZ1E+f9LNouqQM2Gkws4DWGIf-a2VJzWoaTU9LC7eOmivOAooRsq7xo0D3LqhzNhHeZY899NwGYX8RIYYbaSEXxZqubIB3GV+t0bK0xzDF5OK6StEv5+uw0gTy8yL08CUaXT1U6CdYg"
"tBOJPFjQOw9fjIXYP4Ch76IRBvf7vCbA4l+a0l6P5YRMUaMQBu7gRiHHq96418HqcBM8KMdaXQ20AYfn8HzeItfiUzqO1v-4tzhGk1lJjAawVE--ofkf-FgsEOqkOSUZ2OgJzyg5K8gNDxfIAby+CP"
"tHuUnANX1RmlVSVkAM0N0mfpC98p4BNXAvt9c6UZKw6IUGApRcYlhHTdVLSBtJvCmhGRyTj8iNz0cymVNwN9DmRz--o8NCbglOOtAUdP01AUNl5KLNVkGMZ87hr35HBeK+FPc598QqjdFkNZOHN8ko"
"yWkkK6y56Pe6uivoisS6kD0C5BaOpjjMYUl4d-kZVx-0YwsEeK309WCNSnJ74VhO1wFbsJmji-BIUijz+T5S0Irv1l4Va7QLdK4kkM4-LHLoN7ujM8Dt8TmHskHc7fK30EQuXn9f4PGYPcgUKTF--k"
"TWgfKs5+v6KuLNuf+H-6MvhFfaMcdKW8dGQXoEXELwVj1e64Ok0V0my+BljCCGqNoUoTDMHJBywEibup+EIWH825qFzSiuM4HaOYuGdA8ldUMlEUxGG5z-iM+xmh3T5dB4QI0YvTkqAIZ8AK8aieUg"
"ihnbSCYBgspDXZAHPwXKMT7-1qKrzIfLd-Wg+QftH9b5nyiXWNeS4Wwxk0iE8NUaHL6KkNc8Qq-A8dLSOUuiGLqIyNJEv93y+Akihi71cZkp70-0ReCjQZQxgakdsjMBP+UHiXH0vH-+J4hyq-MVBF"
"FSg5a6JR5s28W0B3jpmHyJZzqmuMdBel0efOQkej3HIlgTk0LSd--w8DoB5HeGorkGuAZ-53-OjfAvr4oxNL3ugbODq+aQ6-lchlJj81KEsD-xZMSbG4Lqi3-kwtFbwmXZRbAHWJY+IB423rsi2zcF"
"rVwJXMBHD7zmI-wZOmfAJHOg62XDotni4AJIMcRn27yBU9QK-FwVVdE+r--2OMUcA+gnAxGdUICWwCM7Tybd-DweY70FaZi6fNux9FfUHMCZzpZCEtMFvOkTn9Wo3GI5C3el-NHYAHnJT4MwmOQ6r7"
"mHqr5yLjeASaIt9CDR4YXMAHi2QwWSwcU76BOLJ+96Gi7RjPfPMjJTNEKSsjJJPIuB+MvdFg4viW8jaL9IoY6HdxvcnOXZx27hLuBcQBvof+fJ1RLDW22wnHE+K6X-M-783UpZo3HDrUNfDytn5qCB"
"4HkZjQR3wl5WRf-qw7g9MS3DNHwyQxdNysVo21TuqFMjnEdPqNG8CKKOASK90KhAkxUYOburQK2qSt-XgZjgV8MChGYR4wvRQaCkIf4eomM0fn6ka8iBbS8ERZGQCgBR9cc6GiiY+eYdinotAMiINm"
"TgnnUIeE7M1goplWaCvBF47SPuAV1IX2AyG0G4UVCAwfX1lCTyWUXUh5wY0jgEylbo3DD0EfIidxdxVDMPwBTwfJ5LsBkx7KeMgc4khqIqygImECWXsp-AjcmJyuixeGIi9j3a+cMOSFtgZpDbopZN"
"u--qx2OFm7hdQaAfbVP9L-yYwEAyQiiURpCsJBEc9LM8H1N2uyXglmSh--pwOITFoDZfRTdEBt5ifkoGKR01fPL0z+1jPQsEw5YEZuJicngmmvo+JnjwCxjgmZUnwu3DBKSuaSRpTcsXL2C37uyptw"
"MGF0TyUIiyzsSTHpyJ4g5Eep00XHpXHfz+U66OljQhtoKLGNpzgymERRAnqLedse62me1ACree0UgmWafYhwmp3qqPhcxKOsGeuIHcGmQml0QR7M0WNDqNAzDZGUEECPxfI4DEJR-eZSBBcArHvogA"
"am7IHKMe-rUHlUmL0EDURifF5F1SjWd+N4GMkx57LUGT--lVFMWhrikktAV2Gb9X-0ryEb4qFmCODcxzZy0FWUDe8virbAeQaaK7-8Kayw9xVXyiQbB3NFJwFWJA8ZWi4OUC2OA-FqsB+aBIGJbZSy"
"Uq4TfW-HMIVWdzwCtGLHfX5c0P4hphmVIXVuYjFfn+klOmKoJDDQD5eMZD346oi4Q8dJNfP4SZn5CG8u7wXwVXFQZKwwxLQDa7NwVsObAMxLt7e44ykmD2zbeaA0GkdOJYtghKmEWmLakNaiGJs8Uf"
"dGs7EBOyQ0VyomuAn5wCmIqAHyPAw2WomfadVHnfBVaw6nggWbrFV0H9TMhO-U4vCUM0Ie2u9hHGaGjvd6WCX68ZdXF7-8masHBvKUVRolCzZ-R-9WPx1rxRSWkNe6nhVcbnjHuM7z+Ka0ncCITI-t"
"YOiWiITCRU6qQoVxXHVu7Y6CppnVE9yuEHtswgJooU3tpgeThpjerZqZJ1OUH40JNMutlQe2kmMVo0bLV6cRB-5O0nuMl2VFhJ5WpvI5v5IU4ZyBWgctfKy1zk6DJ9SZ03xUpRI6SIxFdBisRqTFAi"
"0Etx2XlbdBfaYwiwdZ3kqOYUDTCNKTD6eCDRchRwl4geBOYByADt0yevE10fHX3KYUhP5YSYyPm93loywn-RUUuZ5p2ehVI9hOzQe2MexxpP2s7d3R0isabHD4bg5EM14XhaQJ-yJSESZ3-7li2UYb"
"UXmYwBV54H+p-6OKoISeD5Jl42EmAvUFNtGS9bz9xUXHvjsEH-AhGi9AY3CRUFREcch3GBrx0EtbApyx4nDNmEpHLBj5mxkn6eOZU5m0lDd0+JZUCKJ9zftISkYhNkQGGj4iiS--RxEtuuApqg80nd"
"3MUQWBMKtDknUKIQ+rYW-Ty0F59DsPvo66Qquc10I9lcR2qLHMsNdcJcxe9y2KbNhGbceABCccKlKZ44fuRB1a0Sttw+WDtAkmjtyWEwiG+8DeNMszEANIJOBvX5emsEJn57DQaXxzeWNOS4ylkge4"
"Nfd1sxu3+Lx1-Mk1Gby9o2TDov2fF00n-wLbAIOv--QosBTB8NMW2khGfuf4H-qzdtzNMl0i6evoYH6wh0yRjh+XzQbOfRHL4j5cecQsCemVS5hwDlBqyn79PzEvYIIbk12obMNNRbwACVrIRIBwUt"
"FHJaKBIgBi53cAP+TwanqpJrSXHk6AOIloHsbqq3QExlLxCmW1WEBQIuaXdRgKWMi+3bU-mZTPdGU1H5C4nHNZSUjrKKHHgWm4bbIJ1Wdwu-jspsMBA4mk6Sesm6CIusAeQyagYDmMjgsjTDCGmdVR"
"-KjAyUNWdXcQ3Yaczd9dGpJnx+NymyDF-z14uD+AN0waRJhcnkAlc67-Is+d1+fywwoGXZ3L6KXxZ9yA72EmXayUjO3--VjcBjwFQwjMMSScj+v-8GH1Utnj+IsJmIsMV6T0U4PRx-U8BCWn5oMrqu"
"Jkpo5GX2wOLST4u8JsFCQb3UTDnLRDoctDLtRWVCAIx6V0uD3y7VhJIMGioZnR-RyDLu+hedJONIV6un4QNJ-TM-FgKCUd0v-z5I4OYFpQlEjKA7isEiEZbzOMczuP9548CN6o5hGxWVyEh5AZYdrM"
"Sl8+edYVObXGajPctH05-uAKhRxiL-mT8HmwTf+5x5e6HddKpgHhlHoSTlcJqAFZjVoqo1bKb5IQDxnc7FpzS+o-dcQOWPgEdTA0k7JkAUlmueq4PwIKB2zHWQ0H1+dZ4v9-A4LVWZAGHnEIzo--Kp"
"d5fMu6voDbJeu6--J-60p5VFGKApoQAmAFcpcPkFXzcFNXH5zzmSa-9626qckqDrDEMeZKwtym5E8j7wyzn5oLR4DJxlFbUplM95hlKJEyHvTuK4c-N8AJy7PVOunRjuCgGsA5U7ITJ7jgvRykZnEW"
"Nt8nMbqWgKIXUhVitNhhpG+8beRcyWqvEl6TjjcNGh9BYRXGLuC4+I4PGJJjXLru5Bb45xlTFkPJAI7MWDQtZRFqAkutW13BM5B-plGYVFPMT4EW2J0HHsZLUVfCSfCFTIPpeJvu8rMB9dwkCohhNN"
"UXg5HKnAM8C-K7tHyazR5hrsDy-X5-X0ir1byozLoojjh1V3P-Rh9sLEZjeYLkgGoofv-9+Ik91yAVEekWLhkhmZ4Gfzvcw9BafGUmEK--o38g0OMOeaS6ZUvSaFta1DvnCVoRZI2OA-0cpcXG9CGT"
"2GXSBTlpTnWlUIRyLwDt1D6G5PMqLKWaOAhx9pTkOkG79xcaxL1qOKMSjF1bHSZekTPumUR-CeLqlcyWynNobTIKaBGZA4RNxw609KmnqRQa3EqGqbjCcRwUy7JemkyAjIS3TnGmFi2n+VTzDqCeOe"
"ySdYePmLGUNIIV1zcavnonIQdp2Ilv0-H13EZFH9FrjwHJC4aaWKAMSiHaxHK4cb4mS2eEd7wHncjTvkxtKy02JUNiL5Im3--5sHhikpfbiouDfaVv+T-5c6WmEhOGQNQ9AmjBdRXMMPvct0VF9Jhs"
"ga-24vKKkERwjwbJE6uqvdJowyHeIcsBoDYKktUklGHy8GR1QjPCoiY-LpabCD6aoL68R86a2bNwagGploQHgIsFWT-M2Uxup8AfRSRwkqVLT5YNQ1GCGF2ne6i3pYo-4sjQcZhaKrvTCqSwTu6346"
"soIqs4iJExcBkleOPhwfooSY019QFqAwjLjfNhIzDSmuG3C7XIHDy3GCtkfgruotsQ3mCIQGKC+B4ma3SK-9tqGZnkG6xATNTFPaCy2HyOPCa9RscpI2zRzQ09RTN0p7AcbQII1pKR+1--EpcMvxlt"
"ZZrFAvAb3+H-5k1KJ+KYETcmOsLpov22mj5Hj7C+VfXIssj--kS97gkkVloLSxw1zPU85Yl7neHsVDwzNrIRLjASRACb--57hnEAH20wRUjyJyEcAtWnlJXiQAWuWMHpYcBvJELAXvx6awzl-AykAM"
"MrKqO-LeQenmYKUAQYfp9gju1s90LeY80imDXBBKZ1IKKDcwFYayQDcbWxs8Zy3BWj8eH8dgYJlHQzyuVYmPQWqPCT0dEHsIP6iRcF6k5Kq2Nl2tta5aTNaechlCXzO7nuKxhf0mcJI+G2Jp0xSF8G"
"o4rES3jYUP7F9vbifpCqfA6WkCwwZlYcTLIHo2uYaP-+3tJ68yFBjo64I77g-F-9OVlM9FHJ5Evb3QbRQlc6b0PK4TNZ77YZiFn-3uSyUPAONA0Ow01Ny0vpF4DE4qZAocQnyuQPoK6IhJVOg4KCYJ"
"YJwIZyWfPntQE4GgxRXy7EyHrmSZ1IbySSMyUL52UZcBbxEwySAaOungZN8G4mQODRAXv5Cryd8M6+Fyn0jyqTyTasjmSvbciDySxBgtpkV9DpMdCS2pYnO4dGtZIYKswgEc3EmSOeIyl0OIGKiXki"
"nZwBKiL4b18tIZJ6oh7QEeZeb09JNWxD1V4CI81TnhpkHWQMQShi3gblT4ePS4K7rHEFd1c5jFCEZM7HBHdayXAdb-+TSU2IX5jTbDOLprb-G-8i-sA2epsow1NhFOO8J4IpO0Pe3yYt9EGngX4-M4"
"AQ8Wbx0FmBAyECzCmRDccvSGqbybnCCWDakRhC4h9ESYrTPiclVJyVE+MbNmkk93TgeejmjFcCV0UPLJK-OwllupJpjswQlxzy8JApN41wkMdTF-C6yrw47gfArJr7TGYRDxD6ImMAgyXsyWQbZRly"
"WL7fBzW421ltIdJ4CUyHi6ii22QEt8Wa-h2OSioSqVD03IGoZPWvF8o3wHe4Zp3lCOtdsuVVfH2uUxEBX-mLanM+WUiE0SCOYuQWTzbs5n-C96gyuETg0kRxOTvHeHKPqjwNMETxk806--wN1fJMLl"
"p7CZqm5j-5X+D-6djIGcgklBeLx0FAec8hMRQql6neU0p+OEJrz-4GSHC4BpyDonBQgpgIrrcwLwUOIJPLMBmgLSQwmSGoHeOZwIyUklcRMYRfdYhNi3cpEehzaTcTzEq9NQ8JJ8pMM4lZNa6hPxVk"
"7gK1Zij6ltBN8plBQyJ7HMWP-8eJVeDA2n4pNdCc42rKhAU1XDj7p82P+EXHcqmyCCqwEWq8BWDMFaX11gEiPhVH9OJXJGWEIRk4YC0ifBxIeua4zs7pBwwOqH8l1aJB4elpOaUQf4jZQa3tFdYOau"
"cxysgbmp6ts7Hm87yOqkRKIfg8fgJQTg1wfd1ED-Ry0wQ1v-vVG+HgNMnxGIUS3g-t-+JXw05YN8MGm8hRZ70A80WG43ieKnLT9MKIT3hZdgngimiTPCDQ9PL9du4UReRuEYYzJq8snSDrTWCGgioh"
"SgbNSWIaURAIk1n9li1rQZ5mXi-GEGVRY6baLw3xxmdCy1Ze-DgkeU6wUjrkkaAPfKqo4msgvC4KdwOA7DwMEq9lHw0C5AIjmiXZTi4xnfQ0ZxEL9Tsxu6jNlJ1bLhM5ZTxxYvKi1IS4-4s9kuW2GC"
"pawbfHo5NR3hXyRZdr4DE5BLXUPeLSxDe4XBZ4rbfwXUT5yAkJ6QwzwplY4vLAdlx6rPo+vYTOCkjtHhz+sBxozLZ2MJRJpgQ6X-4Og4aJgPFIIbWDPKcL9H-zrKZrHiSoMp8TXYymc7AOSyvsfE9d"
"ZfiuCMD--3tFJsiRjUCAAUSAlObwXF0EuqOwhg6lqZw1QQ08FRm2Kia1ADfVGFJYIILZYAJPq5Nh0c2UfIGhiwjg9sTQ989z8JWTDqpBZWguGkdbFw7dFrW1ERm5Lkbi5rbPoOHasPBVuAcvMhjjWM"
"lKzy4RNpGklqCGc5+wut5vB0Oa8U1zAxlMH3VBZrcxK3rLXDLz-NliPLZg0Oj8cFekqLhSM3WU7OlxUQYKeT2eo4omp+eFlYa8EWBj--uIAFjY4P1Fhs9KS9Go0c9e7Q8j1+TYBjfl9BzFXKLCWeBs"
"u---UhckzAZjZRFRD9tu-qf+HZL7BMQcehhZF8C2EXnKpsl7lNnt1+s8s8Tf-O47kKCItNcoAugciI2sFw9QPhBE9dvGeFnuxrIyE4cASW6qMxDKCntebylgSYWQbKvBa3w4SUhGzVTUDv9xElMg5E"
"0WCulCwQFLUxiOrjB2uZ3rvoBmBnuzw0jVxjDnSstvisk8q8UamuCeR3Jpo7IYBttlg7Q6fbMt0FlznpuR3WgBCwR80ejXH8S1wk4FfApY9wgFp7bT2ivBHVittX5ypxVPLXYol43Y5Swdxv1GipSm"
"0HygygOK6sMBjqM3gyHKwmTpMjioafi8Lz+OHo2+q1t8DuYRqg5X-4tBijK7VV2s1hzzWP+p-42EDUFggdQYqxkF5Zfqhk-f8yE4rcfisccJf-0cXbsA7ziILAYaJHw2DaUstNxUDxDMwcg5AK09PV"
"SjV+a4SO2wzWTH4mUvOFQxk0J0ZhAu3rlJ4Q4yKbH1-nD5TSRNOourKRcgV85LH9xIVvECVmHJYgmYV+LvpWtVquPAQ3cJrCBybyexFVllXrSclYW01xF-wu1GY7VaIHFz3nDrhNgrCaeDsDVhN2jz"
"UcyMDWSTum5wtQ3BpsbnrVWM4SVU2cMGKiPO7HccZBaT4o4oL8FXvCqga4oYR1qpL83gRPy9dZ3GFzkkcqdPaAZcnSZ7KySQ-ZRWUzf-9THTDwHnLKMxjLvuz+7-40rcFs5cOCjkJcFMoXdZaKneN2"
"jBJ+mFWxD-+FdcAehKrMLFuqOL5zG8ZZ5aRuoUohgBMzRYOC4SYJxaeI6K4yhBBJf9ydEr4U5gAO7pBqDl+nkohs00l4a-9o-gLyN3IXBaggChJBYOQ4KeSscJCc+V0yypK+d4yJxdUa7+7xnuohRA"
"199TRnNE8R2tHbUkM02GlX4VBSV14aiTHiKSmxVEwuMNUyfAgceZz1RKW1UaVz0deOLuWBSgmkpWx3gtDQVdVgx6nz+712GSE-VWEaP3jtkqAO9tswCA0M28yC4k9G4hDolBCNy8BgJwYNrNXbF59C"
"eC6P-7uUxkhVWVhIaKS8dtfvf92DgnGkkLYLTg6JXUSvUNJ-I9TIVDz85DUWM--b3WKVSE1nmELgp5LIbOWsYd-ikagQPzqOEKxG6qIQDO2m0Fcgi1mUStLgA7XTzTz6Z8Q5lmi3ks1Vlw6P0i01xS"
"nVkqa2q4SkxgwcGqKh6TLkNCxugNLW9Dylrg4V1yo2s+QkrQn2iyUsKSGrPnx2CjK6lzVrg8vCVW4w2BhYjxktbS01SVF4AQSdQEEahOmbt0w-JXk0lt4YYyO5r8LomHDfUo2WoBKEfr83rICkSfhh"
"aeB5YiLJFCFdg2UNioj5PCvu3Tx7qvEUVJob2sGwBslhs7NC4+M3Cbf--Mh7AhOZ6a4DPQ3lOT-E-9Hf4phM0FssUtYiUwnxVxBLLHxOEnYD84GPtP6+MYOUVZklSBY6PUlzFUtsJ2E7OGIxb0uMm3"
"g6WYOYYrqCmzIQpK9b1GWPNLxIhaxlD2bkhqAzKK3iqvlp3cWU-K015rMUkrrQznAuQqCQB8o-9+8Uigcz5fSZethY-q3uE-EMKoiAmLiKhCvgOb4vYGrQtsi0Tq8hpG2Iwlqo8NcSXPTXmpyaKR0m"
"ZWneg4isDShtdmspir16eWhyOGtbyGvLxo75jXojXhbfacsUV-kHESl6aXXKla3HUsMGwzKT2qDdiX+owplQaq9bkqyNeAsp3eII6esvmnJ-+-FbptcZpVkrY1gud-wf+1i5Co5Z9mJ7Y7yWqO2H2D"
"aHtfP3ktuvonSxp-1dDtIeifZZovoLYjYW5yBlhuIxeQKR3N8flKJNiKxgeFROGQTgOKfSSy2aAEOATaMKoS+D0qXnkTPsahQ+uVusdIzLiu2ACGwHchT8XbYRYRYtuddVpQcZ7OqwPKjzfThsF+cX"
"YiT4qmwFNOPH3fjbCa6o1riQrKj99sLCog2HJYBEQG7LGYREEfLMSH9kbyiYnVjtFo54RV8YjXCdd+PohecwKF7zD9RH+Pn8BQC+d-aFJ8L7g7RAloARg4hA6YT2nj+3Gs8BDzCrJavMwhzBm20R1d"
"ITi5bIC9b-8XWb6JoMQHrNNOdpkf73-kSFBwXZFslBPZ6eiuqQvmAOr7PhFmU-OTjVT-1-lrgI8C5xoAmoxZKV7qnYG+MvWAqo6GXySU5CWEiVAsaakijVcxEMsEeFCsMQQ5sCc4nLpPBLmaUrP8Px"
"lTF-iGuFosokcZn+793jPVB6fIBHxOCzLj+IeoTXj99B3oXlvAq6D8ReTj6pXTho5aF92qnNZFajRR2i6Pbb7Xbjj8ae8E6pE08O-Et0NPUbTEjVxSiyCOgeeW2ywLXyx+4kVXyr7bloPQVO8i3XId"
"Pb5RsRw39JtBd9oD90NqgJDLxgXXJ57XmvKqPbnlt0ugPO5Urvz7+o0mzvnRuK1oDe--Pw22uzHCSiSwoffeT-a-8ecI3zB9ZV8asmoTUTlHrn0v7PcaK6-KcstGf1KV9DMMFwx6HiSh8hneI6WYO2"
"gzzr0fW7O03NAKZcGIBisxcdQM-cjP-n42cQArzdFu7E8nGdSkKg2jRwN6P-8XOoOkU6sdkEUHg47m4BNIyWSTP04ujYdBXxrnzfEQOHptZztu+993OYwucZSENwE9lMrxMRoOQ4LtnjTWyGmTc9kW"
"6DzX7fSU1gbADIh5p95-xYq+yQHLY0tLa6qTJdPHF8pgch-oRdNiODFz+ujSEB8Tq2fRHH37ig-XwmuJSTNksSVJ6LlBhfu3nbxGTMRvJVVRpdXM8kOz75hwNMgr0TGC53-d57NM8RrqDHaID2Wh+z"
"-2800xriuBf5eHKyWYrqOePH9b1s6c579JSFqz-6Ex-+RBntVojhDNcvJstuB-5fNL7IV+fRCtQYhBFIGqBZ5q5psVgknIW1-GZ6-DERIjQr+3TcmvMdtBNDfi1dDyi994w7-GsLKYRdS5OxkFIX1V"
"R+EAVH-ArxVnv435HmMThR2i2p5R4YXeJUs7nFMo0M-TmYrbTC3hM+54M5msJykTQvvZf9COSQjbJDixbOtP48EqmoDQXb2Q3Q5XAYvMQHHRs1xsdztNrYKnmv4eaGcbpdpVNAn5Ddko6qJUCFQXrL"
"90f3FDc5F-4Gs1Ngnuv4UHW6WYBGZWupuDeLqfhuuoO3--TjLoXdUm2cVjf6jnfn-9+QRX8k61CUe2mqKYhM8gTU-SksdoP03HNtd-+hpn+GnMdqBMDNCR0pzMJmah7qmuZg2V7D1kywbVhMSJwvHZ"
"64NbLHaMXvmFzkZRN8mLJtfV9TLRRZkseTZ+U0a-nKM+g10AmYaIfVRWd4K+ANZhF-0bDgB7uJ+VyHT58pT+XkUvwgu2UmqGmOZIcuyfQtoaKjsserdj0FYY5YtNjPFOsdoMI0aVyYtQpObEJMpgpi"
"9gk3oqKq+AuYAzUWNdhbhVqHJiZiJEyc87md5YKA-ySNOS4TF0wpZR6J-FN8YWwitv184ruuBykI73uLh7xOMy+e3sY4caSYgtf-7EneWE-eC85kE-xHA+L-61FEYXgicdIUc06qrJXzlIsi+3smfa"
"fnrBxVf-wZ3hBEZWWzhXDIik57-Fb+AG4hjwTZJ5vBumk1nJwziSJHjkmAVeO1TbSuoGbEcko0tRjUHS-+hZ+KjmZ8SbqvjiqjxzkJGYaoTnqbKMqJhkMoxiYGa17LpqHGmermJHQ5XEd7XwH0klRF"
"YWFmoDCIsh9aMMZaIO5QAN4Oc3nMZrG5sL46imFQquUbyRmaHGb0-BNJSUSEBm0XxTC3aICEHiPzsiOrM+00915sUT7fT8VMHgn5yvYpd5GhmAIfhNeFCYCY7PIxXhTWfzmrPQinZ6e0IywwpqtrjA"
"MKgDQPc--y-1eUQU11OHrg-4jhf+l-583PauiO1QxO1oA2y5pVHAYnwtwirP2gN20--te64BY40WQip+YgFcpo8VI6RHz1GXX0W9oaCNhNZUYGjknfFBQZiMmm7bYYYkq1Uxs6YXnfN8e6EImpycYZ"
"9BlcNmIkiFrsFxszWddzdULwWeSDy2FlT3VQYI-5fgMHl4b0vMwc99Elwy0LwtFRSU9uPU-+BmG2Cb76Ds9nTbS80BWbNc1qpzQVmE67HCSWHHWYOSCqqi7nJLVNLKm3OiDzAHPfD3UR4DB4BHzHgT"
"ybwOjz3EWUL+Uz4EB0TW+Er4-O28AnSNJr0Ljl45nmvMvIKewu1yQadIV2K4OgHH77Lm9j-+1HaoHuqyW1F5Tek0-5P-gVsJ6HUHpSSe4hwiui9syHXPwtFZZr80QqnX-y9DARIma2ix3lhwh5-cqS"
"4VryV3CCQHkdHGJ5jhLirFLYV0K3aaAzCVVfYJ9QQ0h4tuLgPG9rA-LQDYDGsEfeI4TMRNS6zGUtqaazzWgH02OBhpSC6NFokygb2ecm6H-c6Xw7e6-EMM49kspmJbJa558ve4qurqXUTlPjwWEy22"
"U1ITuqTCBnvAOtcYK+xlMCQ0A6oL0eJ3OuKzDGVy1CRhc99rlILPaVfL+gpZYn1dHprBWX-JcifAdgXRAE4-eR45tZPLC7wnG5znchMskhrj9buqLKCGk11t4CzuS0BTj--lxm0FXkFHELJp7jp-kf"
"+VJyldjGKAjN2UYZ2SLntsgp-T3U5dfoHl7Af+PRkg0Ewpk2Nd6QK04W6jWZjlMPGPC0XX6ALNUk5VQofPgNu0dKbJeioogVE1w2N-w58P7OjR9BDNATKR37iXttNB1JWywhwRlrzxNg2WZ5wAmFxW"
"w11Ivq-Ixlrp59t5nT6b81DxjtJjOCbcZQcdc-9XcHnH+l3hZro4THBM9GLWXUbCi4ComOs3jGg2cYMB6beagf0tsm0XIWzqjliOkLXnX2EdguNVlPCfkZAL9Xf6zICDX8UgKRvgImwFq2Oolawy0b"
"Tlag7mZiecgx8MJq9zkqIkmVYDr5onOxS8Tnf-z8RqsRtr7C6CsnuSyPxv-Pp8N226quAfU-mpgV5ILyRJTxvjcck7T8dBKR--w660XwzLJJgSKunFG5aVL0b1mTKG1B99WDQkNguZHFq1lLaJdVSD"
"WAsGw93gClvOtoPxuFR-NFHMmM3mt+KzXpxrjYk9QJLWUYFcNCUjx2ISY2LJytYkRlgJlNmWZCE2SzhI5uwZHAW-ks9BB4gncdgaBVGKGTweNriDKUSnkzMQK6aU4R6dOEaJUPWTE+gJZQM4MpZDgF"
"vyC0Mw-HXURbAEkpMGcIdqJ8t3xlSDrMZHkFSB6l4BtB6mXgWaBglHAmLyQRpxZCrTLaipOLMnqD4MYPKy6TVXeQh4zWfBSPCtRGqv81VJ4QAGBGiJBiOzYb7H5uUE4bJF5w0kAN0CoIwWKyIXk+Dm"
"JhYOQICMJ7DNvhcobqZQBwREVkgXLLDJiTTcaS4Skp3l8RGlSBGzNLwAtgZhKHhEqRFHU2FBL2pQwWlsIOi5x11PZIM5w+pfA48WAMSNU2UQRcrFVghU-aAILyc98CgbltMoqwyWhFdZo7FSci19NN"
"NmFoU2CVoWiyzEkQqdLC6wETaUIo7iL04XqdGp6PYI7TAVLjTIoGnavjsyvKrNAs2s5UmE9wjgaWxs4EUgNcFE9vz4Hu5jRmA4LLW92CNRh654zsYtUkOACaEDAY3EgioDRleVm2rU-mwnTl5UtcBB"
"BmYDIgjZelcLlMkHy60+clkeNw9m3650IAzK87r6OfCMCnzZQGthBE5ezJFFEM8gdzLHqYc+mkfNfhsH2l2OmSfGTxoKAqyBURGOZP9IY0ZHYtzUoZdUIbclMfAWEcMesm0adJOfxBsN3IkC7DApi4"
"yvt647LjE-zqOT7wLOd43IIs5fUHdxiBRwzCuyEmRKJ3GcmAAE37PcdbmYHRdaiLew6mud7K282Fz0ttr3chZqu6booeI1eaosJrIA6g77tG2E4KULSCIz9T4v05jYdBIJ3FBacVvHzip0S3UCa78j"
"HUOMnRUvppuEC93Z89dIH36zdNyW0DUFaIaK6NKN2RnG6+Y5mCmc9i8AoiurwcPXZdaAz3R3xmvYQ114n-8eOzkWc47JZzXGfuOn-4X-jyLwry0xmhY9NDWHLZm+qlTvsy3id9+MTSuA--Qx38nJNO"
"Q1yswLNik1Oz-r5zf6jB1wUPg8CQkKC+roo-HSoQD7Ad1jjNjeKdMgtgK4N9QX-jf+rWYJ80J6VfH-USIHpokwqyxplEVHNPrhMfuCLsYf8LPapbmz-ud1A5s-edDBG-kqjbCmTEc40FoW8X711PLr"
"a641bxMZ1nEcoXi13dDhYhdiu60UdR7XRwAATw2K4WPDgO+gVDituAYRfoOveYL2a8No9pxMg47nL9BmKHT-aEi5HzDmyHxhKRtRUrrJ4f0Mb8m2xd8xzlgO3fI5RoVlFHGcjOAxmeuajwP-6WyvkX"
"U2WUwWyc+U5H8j-sYZL-0+6UZYktfwSjnvAZiWTRPd6yXhP120BLv-7XVbiOpMBmF0zQopWkLXv7mCpeo4fBBxMnNqoWWF1hfBsTfCZG2KbK0s9DRXEuehoZHV+ZNer-4uCrATZnHu1PvkNZz1fDm9"
"9LSQjKb7HTVLAZKFjzAeTEdk7dRPqcls8jSgenDJvuJ6KBTA42u2VF0lP-NqqKaQbCZV5lJssFmJOHFcpSFMU4dVXHKvEwNn+ngcdiKC6rFqWQePvtsrx0JzBG2t81pqrXyr-fBGQ7wuL7BxI136Df"
"FpHqszHDmgiOx5ofhII5wcB5Epa4zs85Jdf8batYKYrEOi9C2-AybYlBdH-29Bhh2L2GggM4K+W3P6X-o45u93zC0qA88eb7ANroSfoefRdz0X56QpiX-8-VSTZlacIaFJJAZxH8qyr4oj0DnPNpaH"
"iZaLoNFeQte4h7RAoJZacl0WKxrbscFJUfJkgXkf8+G+GumRevMovHBVHnjZwBXSmeBctyEUcG1WCLg56CoaiSI05br3mD1dW85kNJfWSUtl9AAykdgMtkvrd7gM9gi94RhdKp22w3BcSO12IipgxU"
"chFGNfv7r5WVvrCKqsvlg3CTWMMYPsoEoPvvo0WwvMaFzvfZ1MR4m73WMowP6B8FSbhrRHASCexZIDLLEXbwnq0kzbT7YQNz+vsKCghZzbcvgoN-iigbO--RstxlK60sMxjg3efF--L-6E4uJagRhK"
"uT-FxwftDuE0jSn8Ovdar9YkFmf-jbacfV2qxzKKD3h225dfORBfisvQn0PA8TihDqprM+5LyrB9flFh6LXYasl8RcDse9AOfU40DHFmunvgxnoiWQrn8WU10p2xOg8lLhXeQzxBeegy2MuFhUb8bm"
"Ohr0-5PuxQv8VCVkG27ikWYKp47xP-d2Ft4aTtqeP291iobgCR0pzFg4022osFirOem106kXdZdW-Fnl3LfqaisycYjqAtt4nMfNazDhCPJVxIx5HI89wA2G-WY9255qbqHQ+JkqegNiAgnmU+bGXe"
"WxuGMDtLytBqIw0k47x+e9K-shtB8f-8ToOG0i7APFecmvmOp-gf9SmbMLQ5wXFk+QjKbUDt5jgdH3OQd7z8lEbCA-9PL2g2WhOELYW4YV9h-Tqy9AZ6yZDEQv48lirmcorJzbtXI2UXvIzhuJkMIk"
"T8HAR2BDLojwO3xflJBq7n7FJ8NCtN1Hiz+a2Th5wVRi+W5vRUhQeLZT+OSLAh3na6Jx7DLeZKqPykdpIvPTUFoOWDxWV-p8pVfnpfNNF+RbR15nGrMn028qoSEeZjsBVRAEB4bgp6eL6toFhMLoI1"
"-7qDiDt1+Jsh3PUsQN9cleNvS4HmNBIi-yEqeN6w3PDKFOoi8Ikjo7dXpL4efweMSg6i4sd-dURRIW4rxeCVxdhTSnD--u+o4SWwE8QRVxfynm-q-+HFTnoNBisErdy09FaBpPFheH7ekoOU-LQlio"
"-256YBYrHbREW1b43bbNoV0lTzknyoCEnTmAf1hiYUCkGDOeJ4Z0nSEFFQ1BLMcsx7G0hfi8eF8BHPClsNiNIAw-Git1ViQk8ljk+g1wxwxjjUQagOyIZtk4gqSJZnhWT01iw7IRgr4cgQ6Iqz2lv3"
"DEgJ2eRzSiBpdGBEHsMUL5lYBVPh0SHhIHWgS+Zef09nIauNzi5SycHxhEN2ioaiNYORpUljmSiyjjBiQFORGYkX5mz02mF0Q8MnSokYYtqX4GQiBXIXgRQAO-Br5OzxnVhCQRhescBWun8VDG5wx+"
"bddSaBDK7QfpsOmxY+WxmktEHdWxHmfkpLBR+hRIXQTGFQoNhSPVmJqgOIp8Ui3PADQEDpcnfIgpeKVJUgw22LLIVnUNgz7Pi9CAi4NaTRMKmZkOsXBneWnBwWddI5+IUSOh8Ohh9PWxKQp7ycH66Q"
"OL9JMtj3IURbcEBZs5IHbZ-VJ1AsWAxlkZcHCyLi7lNI+nLfO6VVaXLN2kb6ia4kxRIkRIvkkmGFjqILIl4UjkaWR610IKUZ8PlcCkxQTg5UPGyu5dnYTLWaTcHRCRYqcTJ4y5sCnUEL0wzgIkcICs"
"OrpbwwMUUrAWfZFp9D+2UQiG6BEZYVJAO31F6aVoxGJOkUFafZIAyLLEfncPakeeKATQr7Xjl9UM1Md18ZXJQuwaaQC-zgP4JqPM-Mxk1qNwgDhDik4SELBsLcqwDPczPT946BSqs5fEWvmZeV9gwB"
"VVQwuShLE0g3Pmt8jYmZFYcboQqqGKVy6mjjaFIrycXgYv55KAFCUnA647UMjwWE3VHoic8Y+wtqTdjMzjQQck0ifgmzhpnFYARsJ8pogYFiw109zCzfc6BH5Sq5lhO+unDKlFiZWypC4jZG5mi9xU"
"nqzqEMhZJFRksmUAi8jCKJBk0gkgYAUIJNy519VBohOIo2gvkeEYItnhK91Y5TpWmeax6CRw0H4XimwshrrcB2diDRTkmLuY5ggAZJIAaZPIWI1gDQ8w-U87Um+dQ16iDlZ28oiUCtZ5FruBRprF16"
"EWn72QT4TFa9AjmBEmlab4L5yOhXF4WQQx4J3E2AMMwQOmouG4u4Ra4cUQ4o3cRifETOlZpLgdkvJYLDmbyETihzlD+hAJFP0ciNXpQgAGAhy+RypmOq5AicSnTcORZSnUDqRdJ6n3E6h0Cd4QyXI9"
"4FqXalUIGHpqewCZQafIxotOieypiVHRmtMIYj6jAJnD5zCLGUp3AJdYEtWAWKMri4bW-aYoNpTlEFMRwVqeIdXsUgJvNo0qz6yHDNTHYla3-FXJmxQSUQpTllWqEYnc7mwKbNbcJqTwAF7Kx4JuY0"
"KX9xoVUWj3kzMOTWkDkKLS8AiUXdgVmB0mAkFdZoPLi+UJUQmstbppU1E-omBxxCN3qYtlV+-zybC1rTypmbj7UrD3-yMYB6HSCRWIgYeUJFjCuxKhgk30ERbBxqMLBP9f4XEF4KLH5SRz4KCDLgot"
"pbcszBdUAcAFJytFx8+Hwdj4YFjsBSBSPLQnC4odnYE2KAiNRsr6X7aL50uMa+nVt+0+Bu8MlZmddVYc9ccNoiReKwkaLQSXrSriBQI-J3HM6co+61bOfhBOWU44Z1ltOTQX3PtxLZ4xrEUDp5rBWW"
"YE4OkssIANxBTtm4Tb7NehtbrxUdnDUrcc8WjP0NzhAZen0Xhbhx5bI9fq+W9rBAetueKz0FG-w2gGmuqd1CsDILtLBnH0l3tDAevipvJYHLYwtudPWF42zJcF5XFDHMZy6bt--wtDtGlJeYhKuM+M"
"8--C-+NXxTSOcQkBHma4n4YNcfiW7fwapl1n7DrCAf--kUGeZELbdEBD8Sfmt3h+zwWH8JQ4Zcc+x3uSfwxa04iXEpZ3v1ZA4BS2GCWoSGYoPez25aed92f8xKO2NruQacpmrkaoYXCk6Rp8wnQs7E"
"ShLgoNWorM7JCG0JJc3doLFQ2WUsIQOSTlGMUoiIRnMGRa1Prry9QANfkNVkbBCmapNkjBog9EhAea25kAGbzGAPiTOMsqS5d2p2qQs9XigiJsgPrpqMAhyxAwYVsh69GuAubxPi9H5ZPCJKtza8Lo"
"EBiDnCBcFLEAzHsXSmGsA9Ghj9OX8XZBgPMZ1jLwLxdypZlgP0NCcKLAJQBDsEIsspvUfST9OM59GpYAH+QzZeslPQwcKWcnOCO8cqkOEAn4PU4UmBitOhkARIsgHUtZwASS7cj0AEY8RradDVKqRo"
"KYWQ2akn6CkVZafwB2FHGmMwM4wGkwXRdBT+FQpqqBwMz8xr4LGQYE9kK7OkuG1iN4Dxl0-AxhJ9PSlKEA+pBdjp1fHdfBmPxyrSRtiDwjL6BtG+R-OnobhtzmG7Dm66403HGFrXcVBb0vUXV9WuFu"
"XB7kjOcZHEve6iF6q0LQtztAcJa4T+-ph2sq54b46XGpfS4vEcI3UfoJGZWeCWWSUguFTIMjqiSpa460ljdcF1TWIj+1nrYI6y3CeJ3GRYphgjpf-pRnPBTmEXbrbKvGdz-rf+vCrd-imkJv17TNYv"
"01biCDy-8ued9V-HE7Z1-3eQQPy2I2g4VkXiaA-sdvxN1xPeS9YJOnbGaTIsBSWmLim8lNf-GlsI2Q0FswY2G0wGvIcGe7-51bPTjq23nYJjjO+URLQ0CEMmmhjIPLAwAS6hHhEarwlEnV7OxHMcio"
"srCahiYodcYn0aXy+7Tw1ugKwX-wlwNJzI6QJ1mWsy1dbQ4GqhJpQoSawJasXHFljZWIkARbkxRjJi9DDjCmNXeBAGjUux2NR2SfoKWd3aQgbtcX++ThoOOcSZZBr8SxYXaQsCV1oTE4tJAk9vobNV"
"hZggzEkHBYgL4nGRvItloiazyIkhOI-YY5YmrRHopAXopt0r4z7OkoR1sUiWqcgyRglUIFkpsH4Xo9ANsy5U9FhbqrphCiXO1qGhOqLysDNpQDXI9njq+A51Xz8HhKFkUSldbARsQSg4wPHBNPGZyJ"
"SqBUTK4aqxu6zEd1V+ZYSblTJefFRvSIj74kNjafC6KO-5v-0Mjw5HbrACIOfXwRMoNJGZiRH41b-+rG4tqGoP+TGT5GtvyJEc2fGFHyYbG-7lk0lIozZBkALKvpBq-guTgjACDiMORKFMK13podr1"
"rL58M+a6kKvJ--E0Pu1q6ejiiWcyAk5hf7-Lf-r7Cbdua7Ch5ivh3jM8Elr1YixIGBsjtCM78Q6Tc0BNUsDhVEQfJ0+fkGKYRMl0X-+jtjvQOw0++QobOuk4XhcbqxE9PGMf--sR4mfyOwrbFd7qar"
"ApWdji1hmaVvBRUSfazIZzMJnIauoY826sWYTPfaEHzelZqB6-o4lsnnVo1UQ6tqwsqfRgzMqJBYQWlwgRyTlZvdJh7J-l1TskIIGwDF4xKCE3K3D0Ddkv-+3QsaEIy2ZdyGk36EUHUWaxM7dB--x6"
"xhHOGLGtRB3auWLtyBsQN1c+0kzbgHViNOUH8DV5zPAhQTKk3KH-+3UfFsJR9NIg6WwWCMH-08d9lPUs+pVWYymRMTw9c9CyKspgyR2sq4Uh6VIrCY4mCnzKVxHDVFaOxsKaWQcqo-4WoRhlZmfnAZ"
"srKTuniz2RMwyw2clianG8lkrEbCeGdYgCYgZwfeIWbFkShY829AOag3wodNFsxw+NKxeA+ENrOXlW70CEo3KQyZcg1QOXBs0mWqoukdl0IEQVyRQEDjCpgwmgInhS26PHhZUvJywQgGXbewdgsGe-"
"92PytC-VTpVucEwNKifmoZo6ILJ-BLCAZ4-0sAcLy6iEEo2OIYDeVXoY+hoiNOrzJcfr61Nq3Lgn6FQLCwA-04CApv-z6iDnQEYFxP-Wgv-93cV8C3-ndCCotiWRD4q9hCIJ0HyJnRCcKj8uy8qv4S"
"XFw8yxJSBRY7pa+PTb6XtzlbDGYalEeOkmghfRybLBzG3WpodagLTrvg+JluBmTu+bf-8iKbtWwDDEEdaaNU9GxLg2NMz+x0vIydqpAyZ8rz-MTJyXIGZNOdVozwhelDDXWXPNhBacOiBwdiI34c3i"
"C0QFGOtSZUqYPJlLAOOmgBRfPCQolsQmtCQ1oP3jM5Bw0JPqGhQJV9auBiQbULCNoTkKszbw0PcuWZlqMJO243TUcXcJjWDlysLiSul4Mfq3IL--Nzc0J86nNgP-iXy0QNlv9aiHydLBIcX93-sf6-"
"aV7Bf--Dy5KsHOg72Gw5GTOxwX0L+Wtdqw40h-+tgP9Lcw0WLBMpYTiDIGpysF-62lyYPIHhMw5f--p1UIOf+LCw9LAVZb-vI8MWZWqfX+q-iZ1fD--72j-+DUJpk9FWUACSgki1iSbhSc1x5cLh2O"
"dBgI9mt1dOXjvw8z6N2Xj4WDYkh48xA2U4gSN0ZhorYqlbYa5UQKsrkgEB0sz3JghXaul7IobrVU3QwRCXFC2klVBKYZ7Iz3EGegEhbWUVxDDRPTTc9iKYVBipXCC2Stpg0IbVBEFdKYJoTHqiNEQ0"
"s9USXqDG+NKogwzKcmQsBoyLrfNdYGSuMUrwQ1Hre6CdBVJrAltQk1SuSOiKB1cBQV1oVWyQ0UC1SItbWCliGCPFPOWcjVQiSFdoY5oLKlWUIXTFERdgY7goAeuZ8prrfXHVrtniO-Hthy5aUt0yDs"
"WMJ0nGHHlw41ywx5WFrFwEYU1lyLa-bV8b9O1OAcJRC+pcK1002475PfakbS6cuk1dtuFNcp5F27DTprw7bziF1fj234xwwXhEd8Fhy6gcKxxXkuGscJYZlHTXecK4jx1vjXfCIHfhzY16bvXSHOmO"
"3LrMlTlnhAIFYMdqDu7nU88ecQzHtXlTrbDgttOkdcecs8+IdNrpsfLmjVSzvoGQq6KhvtqdBDUmapMb5k2hS0zkzUV3CKqGy6EzaFSnfIFFyI6gmhgOypMU0ThzkDQqFp6iqAuBQYAXBHcptVUUjZ"
"gpgK6FCajCmNUKcsqZqn1WIqiktXJNE9kVanwVwSygDSqkSqxkoEWi4c0UUaKTlSEcSW2qaK4DWSUVXHpSuIKbJ6rYxlYGmJ1cE0M8FYLLByxtpsK+o6qKQ0Osc1ZqRzAVWhVFNRJ7nQrSAF0ZrUUt"
"FcmSs51xXSSV10WV0CmFFXbHJTKqaG1lQpo7jKehDSmFVC8jB0KouUOAUdz3tuYAU9cFB31tfaGUIJpoktBFBLO1hiMFPWSJSIJZ7HSwx0tpG2S0ULjqFMGNVtlVMFNVw0WEEkg46rZWxhlCg1sLqj"
"pe2mqZdMaJ5Y5WMQmWWmmV4bExxgckg1ODQ26s8yKKyVKPVc61EUiqwvXI2lJEmYCE8Zz3NnXHBROwcYXUhTdWEZ6YSbjkQKR-+Rv6pb-v+Lk8if--JxAGBasI9hbhS8o5fBhakd--iSNOrZoB6YEI"
"lZEOTPQGVeNvo2Rr-k057LR0XH7kqRw9WyoXokcSALJlJTq1JWHVZMgM3ogdiQmfMvjkKv--XksTLYxZroRmyjUkLiz1h--Q4KvdpZZuNnoCTdOTj4ooLgOBmitB6kRDetWW0tmBJR+GYim1mPrwGA"
"ErEz9GM--P2S--8aTBvR0Ird5ibhc63Qkw1QeHf+DVP+P53HXI4556QnBoKZKOqS9oyA4vLgbkCPfqGUuPlosG1PyYMEu-6kAij4tqJK41EjTM8DCi0xg27Ys4Wlw5GzMj8QJH2RTZy5HV5AkxISPB"
"iSsAPCqV7N49LkYKRrGIGnKf-3qHqZvbqufHuxCUWJXloBRNOoeczP8SVbZaMj5cJAC60AQHNYeOZDFuFUSrk6Ts0GRCCd-F02IC4EnUhFpu6Cf44FlHUc4k4VyccZVNBf-xdZWx8KIPkn3rzME1eS"
"EYIIBsyuOTHjYkHr4KwVQz0pAhSZp01GUODu1Z6ugT4b-+BphcvJgKWUTK2qx-K5EnyoE8+IAJ0Mzo+9tuTK0QGOUkADNkMwxu9Nqh1TJw4dUthEufAuIFC2HUI45X-2oo5PgFMunR9QrMJ3NCEVjs"
"+NZYKcmSoGBHGyCgjiggY7RCwAst8tI4dRxrIOAICXLx0nF0GpnLUJHhf+bKjz7c8ZbqVAKbwqW5VQo6WTAYJQCBsJJz1deoOuygAKpu7AaCjDocmpikcKZz6EHrZNxAt48eWTlyzVvSoahwxeCIM3"
"TWOZbnvjMRewELyacdSfTklyVwqWFD54OsF1Vva0elYMZZvpTDk4KjoYm+endvgYj-u5eBFfZxQEUjJ8+ywBNzUz6ZrEP0Cg-Ih8xLsaH8DATbEFkIz--KzAmNGm7hAztyDaR0bFyQXyxnhd+VjaNE"
"qejHux-m6V1K9ObjSen4heIU14cY-SB5xjmNiQrVbZpR+XEFcNJhBQETv5MPg6vdiPlEhlKLDxbhAfSsEEhrwOTXfDH9XQh2HHwKh00wv6k0TFCmsNAB1eyQt5mgq+FjFp2DciMAbiLoADmEkqXWoI"
"fUw8rxpXkWKv--ZycEh-48iJB3wSFMjFn--AkYlzczwPNi8n-9Dmq01L--r4UNgPg00QIjGwT05tZvP5+HgjNzuSqT36b-Iy4eVLgqqWTohoj-gUsZ-wNDm2NIoRHloQU4BgUe9hTOZzHR9WLwvU0M"
"luak3-T-6mNy9n-xZr--5NMRsURzKWTgKMFQcGZFIksYmZjZ+Fqx4uFAm9L4WJBFex4+XO87kGpOfCxpCVbSeMO+ry2zWOPXGlDOmAKOwzOibw47EINuG05ckwwfXXWGsD6BjuE5kHBYPg2MNdeVMl"
"5aYYjtfrTttU5Jnp1XWSC9Uw7b5Xjbi8jtQOnLbpksLc+3AIhLnhrz44lewx510jTjyy7Qid+JnxjDXhKIHaV23w25yzOa10Fel8KN07NyIay6PrjzEMHM0te4xIJR367cM4TDox67IC8YhwstteZU"
"n2pxx6SLrqOuxtzncRy14YQz5jhIenMMsG3BO1cWidOGfU525cL8R5Xqu+O+g341ghYFwqW3DaeTJeWPKEs145Fjw2lDDrWuPSO2snfhrnntwTlsug8Movnq+ucoUtlw104RCWDJEohJOWVOWaNxzi"
"LUpDSh1PIsdYwyLDLLWtkgHIVvplvEciy1rvtV6BwhE8uWPTi9VUcdonrwz7bxfto3HjGvaI784aca7668bievIq5wfUMDceXPl2rXXrvtQ3fTW-NLcxPXfR5Z241rmxVnTj0p1x4LqKaA-Ddy2om+"
"ZYHGWGidMn1xKXIUmFtZ76cRprANb330ftvfaXPq+Jtpv2K82rF9upYyTG-KUemHQIaQlivSq8O0z7dMToG+OFhfTYUPrhmxzaz8+OB9Ib6w2iGuxabIeGvUOKcOWNhfZOk7BLLXrpp1l0nhbTXXtT"
"jGMbcpY548+nDXivDTZda9l69sUbTI8lFI5GSjuZBRBbUa2d4zAMqJ0lNiWUstGIIYJiPqYie4aobZoqq5yphRVbCFIVoimtNHQ5sMYqYqJi2xgaeyKKsgGFqijSRlsMb6BEgfEew8dE4pgTLNJQ8F"
"lwhFoWx72TiBBHcuCtMFNlp4La0lVI6gMkrpXibIiKKO2w1CoInztHJTRdLZYctzK6BSBW2JcUMMrbEtW40F1sszLojopDWKmBTTQU22sAumC5wHoZIfW2YlDczuNnCgOeV50l+FydEg-1f-u5vgRf"
"9-IR8qXIYNVS0YmYzIIWLX2--xJEdE5Mf8SDuW-Bwj40NfVmigNWd-U-96CEx08JkaYOT-mXMB-5NeeNEqHZ28dC3YoRc5+eRUvEy2SXlMWnGBJNSIKV4WkcXGIoVxJgPysBPf-h3E2kU1ygZLVqlU"
"HCMjGGJDr0i2mMsPHBl1BBWgGeepxiNxVn8S6umwqChRaj7Gwm-+LRoQb42L0J5r5nkd-8SOUxi5Z-9Pv4XLL67yKaO8nIf7MCBxp8Befo6UvHOwqFykRhjNFEGMc-ESoLCpHI39ekTMU8DfJRXBky"
"EZ7GVCC4Xm4VmsRFxI57k1sioDFaYJ4UWL8jADR2di8mz--FuE+PNhCo4nDgZ4ywoDDU9-mSkeQ4klgMH+9AVJgI2KHDtgmwYNl-u266GpjfN6WYH+bn0mDWhkhCF+h2qCDRjh+H-v8KYT8aGuLgN7"
"sSRMVoMmbHksNAVFUhfg4xroX0l+-kIkE3WSBZtyJIGBERjykLgoMMcnJlzIyxJVWIgDJSmBEmF2GgUlqZbfg5EGg-qaQXsRysuyWBm5k3X4UayCJQrOg-L2KVoNpAYJlczHxawfxIRPQTNWjAhRkr"
"M48aXGCuBOsD4NeqiWQ9j-S0C4ihds04HVqTgDcxYE6OpybR7q1oT5G3Fyik4Psjr3C1lTHgIjydf1syLnFIsuFUzk6NCwT1NjQbs1-vZPhYn+dJHMihAjJEUXWiDxy0kS1yGLpqOsO38wwP8rMk1i"
"9CUIACJNcK4WQkcfk7EWf5MzaVbfHyOfBacnmjYUXMQ02+t1sSkTaNYu-93LVNFQ5OQKQ0i4EJJ6IGjTI5BEgzptubuKAZAXqQtLjyp6CDEiF59ifPepkRozQxg8par8CmZEsfyOfwOR5n-1al7E2Z"
"Mo-fySdvHwcF3b7-U45e7Fj6hc3BKDoVU11oEu4itn5OQg0svEwLa10-8+eFBNytcp-jfEmxz3TwoVWW06hj4yTKrzWBZye1BBaoWAmVnh+7Psu17-Sif4emdwId2hOCR5dZPKO9Ax5L3SINkd2kcb"
"OGHT+9-N6nQj5uPTFD05pIcXX3Fz1sf8advZsonRgkBAXz7YqoTRq8n4XY7mJgxxn-9C1B1I1qrMhgomPYw33YhCLw6Sp0qOL89EYOGmfDmAEB5mKMChkRV+pKDp6JpUwSz0dkq4td-JrYiDJgYqOS"
"QCKy-zq1F8XNyaG0SCzwef0JBEI1fi5HJn-T8Jwa+36FHUY9zWAf9uTm5X2cF--JiltOSH0GSu50+YAADuNRLXgaVCnf3itzL0ziF-r-MyqEH-gfKx6+x-zMGSx86tB6MmnvjTsdZ9D10QYc7Z9bju"
"+uoZSDlwyww7P1PU8FMnlTPmV9g36YawtODZiuZRx68VwvHFNClTsliFOF468sD0xtjuI4Vx16duOWtuB781xaPFtg59o7Zlvq5dOj9OuS7xZIRwrCtj1lDbhDIJWw5876dLy3ty16243tJ86Pp13X"
"pMr305pmE+eW3Fl1jiPbke6HgNukscYKXZCcuNI3rtjVe1eummV+Uly6x0U8r9ZHHfleXLbpg+7LXXbtzomQ3KlWw6cmppO2nAe3DnatNKcI48XqeGkL8r9r6XHjx0xbtj0RKtpbBbFpHOVePSc+dM"
"W1rkXFe3DmG29R7X49jlXMM58gh1xU7z0PTXrx0qeGLdOW0OufLkoBDm1+HXbOvN4ZJnt12ybPQCkfW2OfTJ4gWL7ax1yeWm0FwuuOfTrjXOm46QDk5kUdJ4nXmMuHaQpa-Mee8uWPbpm3CHDTN9j1"
"M0sSXsBa8Z448Odi5Pqm+E04TgG2wYdUxx4cNQ1Xbn2kM9C15oOEt61CAdekMd8+Rt05YFKWchRNJNgNucZRzw6y48NI79B1phS8e2O29G4leDbbYGiVoHXN0xuGfDVOnGN4vJrUw5bP2qnPqOWIQL"
"llUNc601Dn17JhLrrfXneuxhz204aMGXLHnjzrz3hyk7c4Kj0twxji1qR4xanRMQj063xuvJuuEsRlydIHvrfLYtRkpmPDK6AdzjVDnhSBVA0CJZRXEmWmJU6EtoNAuJ9ZZ6kBBQSS2yJRaKB3Ioei"
"estMz2tgpCVb4yUWjssbRDUyaCZVQ6IWAlpdPNBGqJgVIljkWxx1na+u0yICTrVMmyislxgJNXcKoAaFzjW2JSaDQHfBNCyemaIxhUDpDFQ9cCUQWVUjSxFcAaojWtcuMsV1AGBjY9AjilANy7XRvd"
"aoFyAvrijjqWRrFR1L-rxwvO0+PiHSGQLyec+FxYWFP-70za73-5sDX5mBKZWET5EFT2vp3I1Xw-LsF9kbo6hSChfswzZNT4KL1Qf9uCpP8rJsls4YHoHJHU+jhcelvCATE9H-w2ClR7UNY-k5FZM9"
"TilBuC4EvVBvhUoRApFUjzLUTRgQFv79xSfqVX1ypbcZQg0nCR4+DklsCHD8nAIJ4eHARiIrGLEkobONBrb+DjflUN8siPiamCQW1MEOlp8yPIqeLp19Hs9vrC9iMrIj83-+Z2EWKrE11L7my--lRr"
"jl8aYefyeFAitCTvJdmTIwMk8isMpJVYy7mEcp-UmlycqdzCUD-4smKxn+B8qZcS+Lm2E4iv4lwGyoW7WKCNIVwdI5xeRBQH-hVvR9b-mxW7iyInIjg8uFlJX40+OhcP-oY+GE7cTglckp+5D1jz-g"
"XgKyC9+L-d-+R0K7t6wWNzSA3C68Hmy8EHDJ6enlHfNknuj-y9ckuejiOKLDM7LhU3z4vYD5g3hn0kmNzYRszxeIlv9Oksp6rrMgRU9eeIrU1BJpoUstUXzZmkAZQTGvhtgLsRkMRbbVbscRVnTG3r"
"ViiQpBHFqyxBgTR8LwcHzPS9DXBq+jsqj0vuaCJDvJ-DC-g5T--0ptVgaENFSL8aWs1+Wi9GMQCHlICqosNjzdvPVrL9KEAFg4hgxJ--6seQiNPjR6ENn3rYt1S48wNwbXjU5xHUEpGGoOP8-F47-A"
"2O70f-6kdTtztWKUFokDLQ3hWodvgf6PFqBxQdjMamEZ1+8v8KYk2yPnSVAvlzlraZOLof-BganAx+pOgxZaj9eYXARtEvtfw+fKWu7dBNyN29jYkPtSWkAwAJ5ELyjZAROC9jbLv+Haay0l5qQGKK"
"eEZnzb7yf8apFNB7x0lNh94Rg8BS4ZKZINlTr5MYClvux8D-cy4wtgoIefpW6VMMCofIz-U5fyvLFMzWrkP9D5uWgzp10wkbWO-9yvNXhdBSIGL0ZC1usNKiyEwdA8nOUYMyhoKbf8j+nNDDWFJipk"
"5--24kDnfmcif3rSNPNV0FPHjHPbo+PnQxKsImg895H41nhP-2fT7f-sf1YmPEIZVKKgXollCcjaha+b99P-lRZQ+H2NMZ83k5z8D9ePGqUX3pXP2UqU53AbllferN0+fg4Z3AwwIjLzhyA-tR+nef"
"z+dS9SdnI-+lE0d7ejfNtOajURnvZL2JYETSnSu-eH-0ou3OS8tFEgHw8s3HJqCx-xOfLUUGHIF5PJZwrmSXb4Cpr16t8449c3yH5GBL+Xoz4rXHjB7blZWOBl73wZ-L9D4fWX+ht9CS-C+FHy4X+F"
"g1fU8aw-92bJcgcZRWiszrR7N6QZqzsKyjmgW4lRy97c2UT5fl6Ue40P-wJI7m--8u-Q+h5vAiMCX1aA+GHXj2zwyzsnTMDpyXXDhmEMIJjmVtrPoKa8X6dsKc+hPNzvv049olToea5Dcd0x10581p"
"ZHPDDSspFO-Va9bz0Q+ePPguHDfTic8r8kjw3ltx0iU4668RCRUDLOPXgWvCb8ZcBowaOF3sVMMdKbaYU4FQqZDlKXPnZHw2Fxlzz48Y9Y7ac9gxrrv1Z9uD8Ic+dNOK0u1dMtaPIgh0hmXM9MI68D"
"6R0tzZaUa47npLFNejxkeHY+HC7SZ+OdrdaTWukpRxPLnTnDILcIikVzywGEuJcOmL9M6y35WXepLx25LqdAHfMut9duWmD9TwtHPLN212z7dk66Z0HTtnhYeLSwwp0hbLrhjNChHOe3CfDpYtIdM+"
"2qNoGkOdXnXjHl24YSm4YoOdt7dO1jq9JmuQBuW-PCUL12tvxNL5ZoGuu3IeWKdeUYb0pz66c8uVcUfehLTTFG5c9YcJHIxbWVLYw7bYWHGuHKux8uUs5I7w4pziqadY79aaWjlw3Xfrva3N5r06Y2"
"6RXn2qWStxovK+D4wkes47N1LkNc8GfXiE4ZO8LvDgKBwTbl14dLOVT3vDLhlFHCx7yWlmLn24qrE9ub8iZ+Q4RfXV4a8tMOM89arnDOLbcKcl0PpjPTJe2D2WeR9I1577FbTHDeHLmdHy1hOIOvMX"
"4dE4X1tyw7R6WSnGfTXPLHlc8888oc+vPSfOUH06Q1iOPYdN6J2mEOkem-HrDVuZy2G899259pc9NJYYZro-SOldOfLj20TLsMOfEBtaB4cUp2xvTW-WXa0DPXQinV9ZbDfsFanfgXWE46aToMKtxp"
"psUyE4cwAZmaGgwSE9GPqGvRr2kwcO3PAi549q56RCfPctcarbSmL4Q6bEmGPS2ct7IHIr7V5cokJVz2lybnCe3Zs+WNMunRpx6PPtxsDkRpB5CfA6apU2LCiegR+lwbobG6iDT5qm1eh+4lcNLCMN"
"yMdBDUN2Gb7egJTPS+5i2IUiYBoMGIxT7OXPQp5+sGUQBuNp199li5g5q0FXZZSQQ20OCg4RHFRKNfEZw3ENZEoZXfaY6PRCXimpqbl3MLTl5VD5QJlDuBFD4QyAXMp2HyNccvKQmCID6yVIETyMIF"
"GAmcqD0kkFRd2HBhAUgYVMWcTHFI7Qws0VkL5DO8tf1Q4EsZW04mqDYbMueg4sf0kpiNvJ47DdDhwHaymYH3P-7KcS0iNmx2iNBLvtKDAlOzoh1A2diOI-G4I0nwEGI7dBFSVJJ4Ngk1dFl4q4cBiQ"
"6c0Inl34+BHTVUcvJ4A50UndNJWORkBGhkevoStJ0YlnNIY5Py3hJV46oxtv+FiLOOLYzFwpNIwLlYrz06JIHjvmcnl1YNG1Y6ScPvYZW3C+-ozbHpTdSxq6zB0qJtngICkJoWr2dt9fGGIqB23h6o"
"nII+sEWF+RzMyZqOMdhRXqLghqeU0qiAAzGpMOR4dowyQIpvK4kwYuII8Kga5HgM7SiY1ARiAYTEycADY0bFD83NLktxs0KGaogxMjChRrsh+ujBmXgPzWTpQdJlgOFYiHlxuOCo121fc0GSzYOf2u"
"iLWs-z3c1MaBlJ4e7+hfgsHiAjNVoMu6KQDDOdzZ5kpgfBiNDiiHKpgLjkfhHipFro6KgIIKMRu6fZQNATMVRQkgMRtRbzMJPzJoTpT-6E81QzQmOZU3Y-S0OE-8PP9L0--y5mJnIm3hzYfHgr+y+D"
"Nh7u78bbj5CSZzXG6Jv+9Y2mB--bqAI2D-u2nxv5fYhOXuPxMZYb9uwmbPDLD9MC4H5WgnBORrD97-1ZVE360N2utQSJc+o8iV7DEyBPJtD5GODqD8f08xJf9+csslkarZB61DHSZNpUf8j9fFjJq+"
"mHEtDEtNb4UNpdp9-MvCQVd1MaRMeTOyf5PGuDmueKhHFmgqfPlZ30KXD+536JHqZvPLv1-+3T+HRHafFaU+g-5XD5rPY260tSCMOr3u89e1KQMEqn2lnHYoXl5fCa1H93kZN4Ea21nFf-788mA5Gz"
"W0Iv1sO8xG46clA9e2PxkpPwZaEGAGKtV8vlLF5vpNmvv0sxI2pJYZeFGA0EOsixkWGXPJ2CLmbIIJ7VD3xx67BUTPeNiT-LTHJxNgVmcBzl+5idueZoZrYYCykCDCiaO7SrEwkUiQOD-I6mONJWqY"
"Dgoh2ONkotfwObMbQd302BBwmJScbCdLQA7zEDc2RjakoboY4wQcGJmjg-ydJEjJIKQ8zfY5IlFRH57EJyilwkCE2LgxQB93I0PkMRaRacDyeSQdFAx+kjLvbVtnj+i14Pp7bNBvjfmL-CxJ7h5dp8"
"pGurqrBgkhigUoSFJOE9xoEhrIaDEA8vDg4kuMAgrnEJbkeux0eOCn7jD52Wf0MbN0uUkI-hNJ6arny4YW35DImxvxxd2s1EmvLTph0v0VN+PXGUOXG-A0STP0pXp0huXKcbtKEBjlp2XjXnc+nZSx"
"6dB3pyYGwO5ZbBSGPGgdFioptx17WF2YE3t2Op2OsIS4yty2yBr134yKY17BmUZajLKRrbTLh1tgLtbjfgeM+vMHvGk5oNeGG1ME3Tdx6Xywv01tblPl2vlfrzaI5Z9Whr0fkBj2lPs9sK8i5X5cOU"
"+deGvDY8aNDsPDeR8uzci69OUMs+z6RFeUuK3HljxPdNuvTnHXLl0ysM0pTPDe2cA1prAdxPtG8y5hReWEUTfAcORZTnS4Xl0nrta3KTW7ceEqNfHLGsO2503u1e2NOHPPrgdKYcd789ebM3Xjju2v"
"bTam8Q68+DcNOJBfTea2k6mW8uc1StuevUG66YFyrztx68uGZ4axGrrlgFuRvWvZ01xyk+muO-Ogjy05dtOhdptSnaUz4DtyDm2aV5yUUy1WNnbCQcm3utQHfoiYmvTe3Zz68Nwp0ufQMd3x5546cN"
"ZYjLHXeNNE6hoeXN2PM9J4ZBZOzHs9426VKylKlpdOPNeUedO3S5Zc6a0Fq664adsH0x5ZziefPB+1d8a4VfKORcMptryO63ytEaZcKYj148LynybDjuec6bTDG3WSrssTp2wlryivWPBeL8JCGtgr"
"blhApZb6uHbnSRy1PFueaVzttdCqkMxIYx0CrPAcc1ZLmVikqjccxKLGKUlcaqWSoJdPINNAIqqEGrDZPZQ1EZAVw0T1UGsjktsLFXLdKmqg6YASpsgptfLSIciComoklgsOOKwCIVT0NsJSCaCBRG"
"z2LsKCqtEa5BlDMx9hkXVBnDBRSexaCPsfAVcyY3nHGMb3jiQg0NxGNnnLag5KlmVVZW+a2AVlU85SiPFYVtdgDzGiAaWO2oDT0QUT1ukS930UiMdDz3MZ32WcQ1xHJmZ0fExlhcUjSUVNvfi4BSSt"
"lCMNIT4kF9Za9dPip3gNhSLhhwg-yTQzqD8lfFSJBkQUYwNX16YOX7SdWNK9nIGTIzuM9lk5gcSROCkXwF6ViQyjc7JfC5qOM1RhfK6yYdlTocOTIFRjVIgMJIoc7zA7GYWRyEaftJElYnY0q1J8hP"
"hYMmKU+WPh5uIxGKa+Z0legQO+yN5FmiOpY+gBI9b6vF4DNKWbYOzsgRWl4iW4mcrUXgpeY7CTiqLacQS62pxgk+C-qLelKJdJH6hoKJx0Rjj-SVY7IKXIDaCvE2wsIFiY9ZJA0TQhRC1ZmrsnP2Nz"
"eSkYwLxQbn308Rgh96LER+HRFXM3pOmzM3HQlzx2epjuMnKvJ3nkqb8Hzto2sZpNJ2HO4CZNqFrJSnmoPtZBpbIERkRtc5xi+G1RGszoAPzMWckO7sBPRFeyk2C+axdKva5z14p2dkaZobXZhI2hga"
"Z5GSQYTcntExXleUjkQs5v3ESSPa3BeDK8L1wATkldGm5JekFDLx+3qDx0NCJoJE0i2BuJmZkypa9CvFbCdjBbJIOmvdwXXLCctGT5ix+UqyszCGUykZmZo0nvQ4GZBVGWA1R1sKjVlRQ0H7ibilfd"
"1ANtMBtxd4X++j9rDCJSmWXhp54bB6IA4m9Jp3HXQwS3lal4MVQIjcGcgkS+3FizSYhtI1scPPzwZVIQP3r8fERIa28SHo4W8thL9Z8Rh9VDhNr8b6GNxmDm4cLGQbQeFtkK5GuziK8LM38bdZHnJu"
"ByMG5G2ZbAhie8tmKDaINAKChcvhzrwcCYJyeok1OQ+sgbB6e9gs9asDAFDjYS4lLSrDKe5IkJ8vSEI-V2RnB-WdpFB2VhuiiY1tpEiE1eHpYYoRDSSaeUmGLYeLkeMrjRw08UHJjTLIH7mhoD3cQW"
"HYvx83Bj2UDqigyYBjFRxNzhbhrZU6HBgKydJDgJhiOD89gZwJTJAjIJLQlijpuOmeQj4qyzFqE6zH8MFn3+HpvWx4CNIl4WArl-jMiYsnk0Tj5ioGEbhtoxVRJBwXiECBooumzYNzmMZ2Wa7MR9QB"
"gmPPsM-MxUYnvKxEjalMihbxmD2PRUIjkrXxEdyENR3dsMyXwvZbPGPT4XUan460qqA+h+Gw05YQzX6thLE30nsLbS5XHqA6t87hST2eDpED3UHA-yka+EkqH5u8g+Yu1RP2rYycDG2kDLx9+FkvJ0"
"Y3NSC1hQl3UeInvFQPi-Zxb4rIzUITgO9QFkB6eRFp2FO5eYplFVlbgY1D4owqCUC9LBFZ1NwGJZT3N7DhibWdxd3yVOmIwUhb1yWoqQuh4S0r78t91XZ3sMXHQybEAGZTkfZnUWBgGuj8Di9hITec"
"yGvDOb-pcby8sQxxa+RtKh2c7g1azeCPdJPxtUp8xjXnpObAghHCwJljKizhLv8SHAq8ydDSCXV5VTYt9nJQmn6mfDQhQ83mJvw4lw2xzz7cMFew8ZYZduOc8OXE6CF8sp874omFOz4JzDs1dlvHny"
"2fhXsODlDFN968drBxGPJu2mhbOdClxXqOXK0lhQ71KHSb8NN5WiJwjjoSxhsDw5qOXOcrw7a16Y9OCo99ttqRWMA12TPPSb3k8uCcoYwjlOec9UZk5C2-WfKSl266Hlw1YueOTcoWrC0efKHauhXh"
"lvwoXGPTjTpbYduXaHZ8zrlvttn0O3HCDRnlryhbDrTqtiHmJzDFl66w6Z51hpljlpyrvSUV7Brzjxrx1LR+G3HIOytPTrzlr0nxXd8Bea46LwxTSlVyjyK-TikuHPZ+m2POWMOkeankehcKYa5jgm"
"3XIstQ2foG5y35XtDnlzw6Nu99eOy9ddVv2THtXLnvhz5c7Bqyct4devIHmmm3bnTJ1HHtybgcsJadaHtbBLdKpN2VJ4y6cI4052ud34R0O+3SnLl0Rpqbg3SxmLZFFO1zVSWyy0WzImpDHC1ckLiJ"
"rROystU6GClgpgRRXSoC6AibW2csi40WKRdG40LU0GmlhQedxWrfHHax0YRmLUSJVia33TVxAVGuKJ5KIbbFIIsUMNSLrFQkVSmICBEZbYSOJ0FCIRntqcS0h6mImhdM6Wyuo4bKWkotQCGZNBkOtm"
"MNliwROG9MzmMTWOmyoAwjBORx6KF1zirbIgCywRxFCsszqI0rTNc1Uo57jgY074kMte17bVSWFhhZApsZ12kKKSiupa2MZKyaC6uWlCF0WNkDOQNroAKhDYFT3AaFaHTltoTUJscMJXQxkYdb3Kjk"
"hIhcLYYkUEA4T6iOspthtmnYEYaRzKtVZRQpZkRuemgYYbI5YJqJq5GW3PjNU+5oaEOnLTRLERCXUMEGdTHipEWeSmR1i6q5ZpFQseoEZ00RiqsdFONEldk9NsAKJZ0xS0nLU6-iaKwwUxxvnNhjmS"
"oYC4i7Jh7xdeQyOXq5nDbbHK+KgJ4RJ8VAhHSQP1N8IrfRaypcC1qV5ifdTPoblLHAhphgVR04Ytqwg8XsIRfyq4sFC4fGTeGydwSg2mBFx6CQOzUoP7UCdXjIVGJOU+Y97XvSYUTCN0HVpPdofOSK"
"gajDh-ASESjYG8eyj7KFPKdjiHbSECXDA0kg1wUXGOUp3M0+30oterLScpIBbbTuQwp2DuO1u2zW8QRFsNTLgSwMDrEcvQ8Cz9Pvotq4QLvMdoS2wtdIG+J-0OjjungMQigyywbdYmyd9zV0OBB5lR"
"AcRCKFZSPhjK7VxkhSu2G6-psUCJZnZjCQtvNWB9rnj5qgDYeYPs2mpeXvZ+vtOmuKWv77u8WpcDOyQnW87J-aTZ646QgNt6bwejj62kaWml6EE5ateVyggmuS1Uw2jOIldzPweNTmkjbMNib1lOHC"
"VDRppbXUcsJxpaM5V8BGukvcaZ1pOcNN+NgkYhTlST2B+a0UBEbCF5fL0LM3RqE8GTy6prxXhYtEH13xeUxcFvIsrc9CKKxNptiBDh7KlXPRQ6Ld51s9J4LJuJx9Lsw1Fs9rdDLg-iLKtQQYF5rY+B"
"2tFUQDHYqpEdIUAzBSMyn13B00D4qdG0PU7dE9FgN+UAX8Ru5RGSSCQ7HQtoubHGB3I255kN-xQsKeXiMSJQ82Q3p0Po0KnhA232HczeuEnLaeOIhJhyufET3TTD4eZ22RO6ysvovS6bisPCC3oPoq"
"1goEl52m6-T6DyvrMW95YXV-421uZ0Pjt-vJ2lhe0pXtMyPsfqYOk4lgjkyi+rxwh7Xpbpby1el4oeU8Ofe8o5Fc1C1h0kuo8RRdntgO1xBOnOEiw4DCguWc37TZRZ5weO4nez7nZczC2PEE2DxQNz"
"8ez+NwGdzfK0XLVpo4+TMsei6ldjPIxNcOeMlD53Hu4AN-DZpp83HZpBY5gdL6i5ul3P2ZqEgGYwdEDjCrzvNZeuBMmSISkv5KlVUJZX-GY+uTNnAHWD6PeHDlP8zgqgtjoJDIyNMGUssWJ99cKvJV"
"ORQhMlMWpqyUFwzIDoLjTevGhXgsUzMOutPMypXHJhYaV9rHQcL+whASwJL7l77jks3rbaX0l54CL4ikyWuqEV9L7LsdNWuRrcxmvX62HtkVIT1faWkD5fZtXaEvY9N5eGP04jTWf7qqeN6biMB5KC"
"mmc4CaYyFunB5CM8BVN9gJvzcVLJ6YkjeysiM25yEpmNgWt5mReXqZBidpa9h8xKfGZyoIVSFIEeHhnfyIALAelyeGsFDBVDZTqLwCTqAIG7zQxYrn5A-ZjvpSZkte4HW4+5PkOxuSx+YjdJjq0NDQ"
"rH3+IYKPcro-CX0PDZcMBYkQEcMk6YukFrAQI2bRiDz3y2WD9P+pxP2cbDkwI6yLjHJymACm6oTno7ORqBfOYxYzcYFBSINhbLkkcg051OKMofir2ElAWsy6iwL93Tx2-g42vtTuqwE8o62103ywzv"
"ne869R2347520nu8lAuXPHdkpXbtLfCWHN8DrkGF+PO459r1wbjFNp12tlTaENt16tLoe9OVd+GDdqcNuUOXJc68rdSaYdhfhpIeW2AWlr2zA0vIZ6LyTLXPl1THpzpUbp224sfLHbmu-QA36BJbsG"
"kteLFhhGVEj1fpkrM8ZwzikHxnrrvhtmVcOhdOxhjnw6cI2wPftptmN+rHGUIHhbPaXUtuSmuEZcTWaZcab75bVj0WfGs244Tpr1ty1x59cKz069dYZcxSWu3DDV8qZ8ChpHkKcsHLOdhJQbhhQuHX"
"i99Ml4cNLthoCnKO-B3y6cb8sLbaa3mXRuENuPCuSxl2LDbhqOJZIvOJ88txHtN6j03aRW3Dg1eGUyvMuvN+mQxDe2MuR157x6nnOS4Wjrdl6dsItCRYvhI8JSjXptryXHDhldrFnwx3LRpV46uabd"
"SdTTpnyUK2LHjlkrcsumzhfhLI6rTlybfBJ1g3PtnIE5WLtsWgPSu86nbao2r0zs+XE+WD8qarXFadb8dM9HRLVphGUhvaR9M7vyyDmGOj8ybnw5LlXMJDw7ZSTA7p17V5Y9d9bRHS-DaOvG2O3HiX"
"HN5Z1lskOWdJRt1h0HgnFNtaFax5TRLZyw68W3w4zLfC8duUcyZ+lrZ6kXV98BnblS2Rb3q+ZRxdbXwzFzxZw00zHly2GOvMsitzhzTTLOtJY9Ms+palABwI+R1Ad+sSem-KnHHosM9KXDRQp0LiGL"
"B1poXN05OC79Nwd6VzGNK6Q5UG+fPfjcuS24Vg9uGKbMHC0MrhA8NsMuV+ELNtip8QmeEzbXTtTp214bvd+nXicloXKXS8+GQ9ByTSe94TN8FyAKPrQQxypx4DzzDdMMZPlluXSmd4b76jtMG1536U"
"43lKfXi8Oj6JJ4HP6i0-gvVZm0IIUd9to-eeNsxZzvt8za07yeEkgRI5mOaFAeGkAXVRPytiMcXIK6w5Zr0jw+GTsicaHK5BheGN0tngvspEacTlKtBS7wn1eB+is4HzlpYiscz6nYvMaONSJcHWp7"
"56Ch7NDw7ldPNtRdCkuuTYsL7ItjgQQI6eV+G8HK+BxN2yEmvKW4iWAVnScPUY7h4FQJr81DoThci3HhcxtD5CH278FWNePT0bGsQS-GZbzGO6U4MPVXs7PZM0TvCRFhXHOJ6aJ6G1Vy2xzEn8rwOr"
"O8D-GwqPSsjYlyl7b7qowFire89Vh8ZjMUXJyZQY9g6QDLMMcBgaeZ03aXgqw6tVlbmUORTJalE4g6DRVfiYaVKlB0fobpOI8tkKmAfDYXgMypfg6nYfNa7o-G-kI0n2dDYTea1s7SAMJkLf560h7K"
"zdzegv4uAHZTtHFbvFdfw2KWlNi6VVXE+obQPe+hqjktlCJyUaCXnlhDINAbPkY6VQyBUPw9crQwTzcHtvLYOKsl1-ddpTWTi8+ME20FU4q9MOc3C5UklsZXbyGYiDO3VR+hnFVNLM821ZENR1cciQ"
"Ti7GjS1Y8Jm45QBNwp-C8vA3SS+mqaAlCb3WVXEUstSZ23wYzki0jw2qs8inIh46Lx04VIOwwSW12814rGfzu85c3kYZ3OOylmksxWLvfzyr1PoZgTDXHzx-d29UXS5kDnyqxQQYdhdPObIRxtZGoy"
"nUYfmXU5DoZ1aWGTyrpNdcX3eyxsPm5RJ95x0aqeVt+dgDmO4vx3TyrPxx5NM7xuYri+KKtbg8nGam0ec3BL+r2uPsOZYlrz+f7PTjmI5OWZHEGzl5eTZGVyrgrmO1Eq1d9vCWSR6PmvhJeUIcevst"
"BOfpzNbSis8HxkOhdhZ8Hg4L1dm0E0sws+R8JZ85A3wRL8VadBPLKewbazqhyCboTcSzeqvkT5mpPXn-T0kT3Ny9Vr+C05YlGcxGnq+gzE9iUGZBNPkNI5nO7-VanI04DkSR4GsytvtVhOWM75OlGQ"
"kWmCGWRXGIvG-w+5xJLHwMm0lAauEyNWAs7Op+6uKMTGGAs21pcRODE2VxOHQGfBFvwWFZ2tlOpk4Iig1sQcY97OSc62grQ59LRjJX3Xc5aIQsCwubmJXO4S2n6JZ9V12Nwco+Ar9zRbistcph4oer"
"On0ERweYep1489FWCwCjVcwh5gHZWq07uJ8J18kAsR3EU9vMIfyugSe5kXmbeFyUvtHQUGF2kxB5twuGnXTbHwXkICo7LBxSW4GVbGplOFiMFRKYgVaADQdlo4NA4NkLX4qEV+BpW4p1vjiGtOSHwm"
"Nj1do43GMR9tBAJYnXQb2txDHHDjYpdzmG6nbYOVNw1xenwze4Hx+W8rbXATnQsxmRfJbNN16Br0-JnF7CdztLJnNwlsr-CXFB29teousgMgz8xVKXsIM+6CWDScRbGHYzQ9zLgdwJiSoLapCL7usO"
"4zorHZZuoEotatJdPYzeVxPfQZxcnHt9pSdikSMospQEMDoYFTWAofA26Z9E40PY4b5EHcmWCFcFEyGrlQOkzmR2UrPdZbdDBPVDRNNNdHCuSGGGuw6VijteqWuemUtQHHTEsIS10IsntHDExT6Q1o"
"ohRPBFJWCotEFAWRnjDbQplqwyqlDZEhsElRZ3EeJ8NtFiTTQrsG2oYEqPBJCMUTa6GUome2g5kVKiismNKN9FdM9c04IjQKiLNaIqnIUeGCN9J6iHhhOtLTfl015de0eY8hro3Oeeu4dgtrtWHTHh"
"wFh4XNtudeJ9Yip9Q4448Dy0z48ZabYjiqVAJVbDnC9+FhOTX1t1pvvzIbVe13pyC9eg79dOx9cFsvC0SuTDfewVvjodx4lzW-HLGO-Sy9OGs+BHn02rhnEKxlv05552nCYR7U7V6HW478NqvrwXrn"
"ph0DJLucec+PXqwZ4dQ2uGg8NQIaaBevSxZnlyTml3iOZz0yLmaltzAses+vHTjJQofVulMrdQ67gvR5bpeo6PzXkHbDtHGBpxxS+PFdBhh268uFOmp68d8Mt63g-PeA9OmUOg544aYT2hvDbkGGe-"
"TeXOemb7w05NDPoOfG28G4lWnAJ674X07duxLSPI6Bwyv04R4EeqpPpgF52SdranwlhfjHDBw1gWmsM+kpHtttLl1035dac+NGTjOuXJCvvzoESjqU+r7ljXHoEszv0hGMaznlwPtOY7W43105nQB6"
"lvywzPn1ny6Z6456Me9Z8s8OBUTpZZSyvHPTLTLbjfkm2rY48Z4StFcoP0Ke2VY8pZKuMta5zzyG9EpIj1vTUMQ5wF+CjmMp136aZJlwkdMG6PnvTXkGCIowntLDhBeHRa9sKJspAelMty17cs59B5"
"XwlgNMwfljx49jh0LSG2mm89oAfXjIMKU45wPgQYZdq69K2PnvlTbg3S6yyrrbt0bjnYyxqJ2z04cNqwcJE1d9qQS3BJa8z5rss+GdeeXanNtX3uG3GqR46W0whGVRhhtDbeEQ4dud1o+FeGsekNl5"
"78dOuvO8tAjvae-HSnEepX1jArPw0mVtbwpiW2WL6a76w04YxrThLGzWy6TbLnlHPa3Fixfmyw5Yci4624kMqwHo-DfhMVy0CueuXMrNpiUaU1ivXaejyknQug20KtdddeXHbU+JaZ20ut+XMYhxho"
"eecaboleHBDNj68B5dq74RsVMdH1pSa8s+vAaw6PnIJ6BNMcNgo171jOHB+bRvCBRrfFVjl254XtyzoNpdn5jxme-LYD46YQzxeh9rQfDg-SyZ6x7W4V5C8doQUdOud8ttL8avKnHOi2wxTqvCTccd"
"zfBto7duONaj0LoFcuRhfLNH5npxPTPE+3Pntd+M+2zR4UzbVNDbl2nR4l1yc68KBFMY49pcyj2x4cNeZuue0zuPWExwxQcbAGTZHbKFe18ug58iyDTTCmCnnhPLjhUOs7ngva0p1WZ0xlG8OnXtm2"
"ePPQNuEW3O0LQSVkfnhx6dWhryyx1zOe1NesZbZyaG6y5vCHTOE5Fju7r2rwq286Ljv1yGulObb4c2INOHHa2l3LpTrs2fLKGMBynz514WUNOa77pThljHlYONn33nlygu+eQcrcBB+O23aVMa6Dlw"
"hzGlcF5iEeeh56bFxSkOvHrrBKPXp06U55byzpw7LlXPKszqOXOKw6LVIpBsqkWkNtMcs+WU8udsFfnyVK8aW7FfgYDXrwjDhx4UwflzXpTtXjG+Jo9w6hUbpvpueW42DaGC75lyzLj0WnXAejJzxh"
"258j7cB1vsNhrhmOuXM9BBhy227cNepQj26V55Z4J14j2zyjjjjw48uUYaFVdOVZZcMcDWu+OyWiGg3SKTPHUL4860c53p0PDhwKfXnDjENyz2W6h24LkU9A7YtlffppO6zKTUvqmOOlLvmNe0MLS4"
"m-Ft+KB06alPjN9BQYRwgdcHDlWHHlrkLU7Q2tm+OWA0JMqjqc+3Dd57Ne2XLh1471Y8A6CugY6a6pmu3XMtOHTJ0rMNQ7ZwvyDtCraXw5c77Hli-Hg6ITUhvw7S4xTaq6D23rlwz49ucNUftSGFow"
"5SB+R70sWu+stw58NLJjpsaERwflq1SSjcR545diWD8jPKKDxLTGkTZup8y6HvOiZOMMzKhdeiqFbvTS29qtvm0d+vTC2AdsZw4rlrCmszDRMFee208eIOfMcqdAwoKdNAanLQA6M-LGgHjvrJ8hfj"
"fKgvrhrKjTJuXEoWXlgnHn1o8uT6X4TaLQguvI+F5Bp1uyY8+ycUE84S0XGstWgV+mW-TkHSGqdOLzDY+y8sougiHNbbFSFqIZj035XlxJ8705lflfjIKdsz4J0r24P1yemDc7YY7bvvzTnaWsumy4"
"HHg22sbc89K9N04bvCl7TGfbDfhQJFLtHS53aI58MeF+l5Ajvwzmy8OBnpIa6b8ZYWrUeIaYwQ0KE8iU45U34CG+s+dX61zvtM9izjZpDkGT1avGSQ6YCMLyDDnTOW0U5bT6X4cei36Sy4E-Tj1ftr"
"hx2UQz4rzjw54dtu3GMIXv025ZdpMd7xPleHFbYcuSdtMMrdNn57zVMLimejbx66adr87wfXPWvG9ODJbkvTotMB6jDe0MJ2DCvG1L8IY8nprHpvfj1KqYT4ZdXnxrd9M8I07c679WLp1WzLPpjzer"
"9NucctuVA7dMdhhnnyfDmSU0brplwuPGETyvnKE+KYSvpmaMFs9FxxzjttMlStuXN7gl0XhnunXDq4Rxrzwfdn31hxpxrrwySGfORmlN1riZ7UV0TBT+MezqhtVwyNCQNSd44mhpO0zKn-CwIrEBDD"
"Beqy3JImXEa4GD0lEe4pmhweeQ0bjJfcyLmQZ0kR8NH1U38O9LqYVL-nN9Ehd1FJRU9zARwfL2DNYBCD+VfylGkzOrer1bLecxSAW41Oh4JbuI0zRxs6wk2RhZaOjtJnJFkRiocuAU6bprneDUdaTA"
"VHhRxVCWtXccjqDK0kmlcj7jkstHju3crQfu1F43MTQD2zkraSd5fNVAfdTEEAgtTQPZEoV6ZNNC8ionWzOU7ZjlESMTbifLMZhQV4Ux1WCVjD4-xVY4aYfpQvEWszOGaiCYDg9a80LCVdXIExtEYQ"
"r0KbWuqCbyM-jtbljwyjgDCz0IyYRsI6AwYTPV+NILwkpn4WiHTNrlx+juooLxaBO3Q0KDxXU8qKzA-jkZf8UV14+a2T52BWBE9VICov2s6SijFNdQIIMYSPU8jYZlQVACYeOxU2EWrHjH4U-z2muM"
"WKovaxKDIif1kFTXpm0JcAZCC6QVG48aGLr0-zEWTK4dAyoT9XU-umBjiLVIl4Ne50TzRb5L+khLkLXIBHlY4OzzJqiJTEDOu3oCTD1vSyGiXPCe+ZQZltzrR2Gn6zWT-L1NAGqsHN30odwckrSECF"
"YTKM6ZvmJv4rjxoOntkTlRnD3HvJt9JB2iEAehQKSS0C7BsH1MojkwFjiCJItFNXMhp0grdyOa8uW8oVCCJRIC97ofzH-QlYs8qCBIjGd7WjsBgOD+OUHjZ25Sx5VNi1DtpgLDckzab8nm8K8YHal3"
"Pv560fhUFP-T22ThfQ5uUAlNVgUGd0T0ubIwPNFYSUpz8HaMTv2bpnTRKyWiq+R2uZzf+NRUOwHbVwBezLkRUlCHWxkimaprFwOGhZSayuciAXc8xcIKEJEA3NMYhafRaTCJ9goIckUXF8LTva6-eM"
"K6eM5D5L3sUOUNVwBCnVM2J4i5LOckPP4wCtSqXNFd4IvsubqYTTYF6AMsbSbLY3QiVswlOiKvpAFnZ2emBqb8KQzNmVqeLUmWV+uhWwI4gA4PfrkJw3yPgyTeOYwfqsIzm0WXMykDIA8oI9qLJNKI"
"fBzFTrc7zcxnaNE3EcF-B22pAFPcjVIgt7KwLyNTA0Bx4+xLHno9Yn2QhjpZb4QXwIbQXQ-GHYKWpz4RXW5W8PXgq57tAkbBsaTnc7qbycu3OfQ6pFGMS93Dgw8hgGwHVnBJ2d9ArXo5bhaLCS9mWj"
"-1E9Oouz+IMYKMIAhyHM5clQS4Mfp4ZGa7yobKRxyhqJDFGX10coQhi3vB9ppB+d0AtqiKG-R4JO7fXC6Fh098vBRpzQUHnB6YXtilxyqU07mr6c0P5qUPIhaAp9OLKToc8zJV8XnLY1isKT53JBDV"
"zX5isXJLCh6D--0IsMfsToPFOd0l3NU7oEFg3+a0DJc9IKungdynxxGrSonFNehkbH08Dv+cJWi3Jbhl6jVMSV32NIzu1v01NpuSfW7jeFasJ3nXfvi-IZuT-vIUwQf+vfXoHCHd4SnY90VGXhzUOg"
"JEN9t+ClMcLm4p8T2k8YG+NIFkXuIrEbh6mDZzixGZeHq-xWJUBHMR9PDN9DdRxqgTyh78fjQCBYjWh2H-mWBvSnMrol3EKpC5U7KUJCgKnTXNodhcnTrLBRzYk80QE5gtiSZoRTAiPwGBxSmkKqqB"
"GWLYP7m2xYW+vXzkBKq9fE4MCzEH70Di0oUpJS0IWsImjDsa2zPgZxTQmOI1TXDoEhTNxNTUE8R00+49jaLxIkcx6xrpQWiyJEuj8eCgVif6rfjIObabwFfIOG63l6SGMubbg4tl7gi6RHErIfBwat"
"8HyZRE5ABuEAGZrElkpiZ0IFnKSdGJ-rsgZo9IaH5gIchOT6gfz8ySjvrfy0lkCM0xZzd0BlL8ZTjaohDkufkbrGZZZDutL9AYOJpcEoEKs+AxSFmwNIcGHQ3nc5+N8AYVVZKxkte55fubOcxKvA+f"
"lrDlOPzadkHaWkYaPZ6Q14aV-mgYdc1v0mqIIcKb4rWNAIykeZB9YMSIm9YpoxxBkKq0b4ZuYLyxGgJ2EOgCMhmGr8tRvXRwhCPjpgeCwe1shmaFA66IcwKmvM1sQ1eERYfN0+h8hij5NiyG1stxGF"
"QynjCYMWeZFyI6Z+s1OBKAe0D3EKtXhTRRpugKwLmMoCAANOAry9Yd1QCfMw86HAEW2dDX1NI4IApuFrRhmblJg2FBluJsRCwNcy8s-WR0CMfxtO4FQHRB9GUC2SGGz+3k4lri47RVQbLHFnpx01VT"
"iygngbMrVLvsjticsi5grTKfBoLMH4GIkLVceCQQzjgQ9YFDPRZM7QPho+MrMIUPM+PAy3wsCgKjVuqHu6BIjHScTVnEiIsnWmAECxS9YwHefswRDF7BCU60GAnUXKHkSMJlEhrhyYDTtBEsQ4swhD"
"bBjjZBgEOoeFOhPWOVVI85inlRAdCAEJ1WJCFCMAEycw6KwTtKn1e2HeWnJ7SrBED8EGYwz-dQ6Klj2KwBFoMoVllZuvpRQD4IGWzdSE9W9q7zKRPWxb9LLhMLF8n2laor2OTbHhunWdW-Ww4Tlp13"
"0+A8tdBL+EvkbJd1NsMUMXH2MqOCfFGA0Yvw3Bq9XDpy8a6GDSEnUj97aVJv935cYMScLv9lTxXEoAJQTvIEQECmr4oitQWvD1ATiMdryS2B+ler-DU8VMSlF8Ym0m8NuNOXQA-Bh-ld7fA3mqjWqk"
"Pn3DbUn4kNFwzyE3GvYX8MzlB+Xgzk34I+K2ews+jWb5fairBYuiUeeX4WSAEsAOWHINj3jtLMTG9hiSpKWELxxAHdULkrPXeiNQSACQg1LIUCngqv2YDqSckx2yhnu4WXRwRWTUSny-ZslGkRSAqn"
"KF9MfiLiSiGABbFGOE4kWF5Sc1Kzb8PxnwjWE0hi4Jow6KqZ4NRiOvpDxSkVAclRy5fiIqS-gNmRGsR4yrzT+CxCgLdQd6QnUVIGVBWZdcFgVn-BYU5SiLQH0BrKi4N3Uy0iJTboXQadWMa2MbaqIJ"
"SAc4NUtP50KDoRE4YxIPuqz-wOvAAi3ww8AZORSAgCKiZ6Rk7V2-5R6rO0P5FhfmOZp1slQKW65ZvQINeiCfGwn--1PJlqYrhw4zPim6YP-hz1vC7wxNRh0BQFoINBCfdepmCiYZeqQwnOgvrEn+fJ"
"Vxox+wR6ZipxkmUBBjxkwdEhxlUIVh15oAGQ1d9Djv-txfEf9nuz+X7WdzrcnerkUeWYXn-7N0w1ZAqH-toIf-ipkMkskotH-pk9selQgaN1HZIx59Tjo6fnJe6--eqSSQXHdrrxWIMx+bdWgQwDKl"
"iVpvhlYON155DvQ-h2XQRFaHSlwdhvBqJBezhU0LsHTI7szcS64vJGv8uXARtZwlnvb-ZwXb69AXJEHtoJAqoVO7XiYjmv9iHTG-9CgebrzPlzWXE60n-TvsWM-0BJ9087-wcAXFfTTH1nIofvwGZG"
"J9f1MMd5z-gSyv8xgOwpc1YHOv7FMukRWZ--W-52e--tZTDJP+NRL0v6V5-axtJurv-9CcQZMvyWFJKDM+KXKnCIreFTy8tuOQJJZvtPuU-DD7n-xXw3kLGZ3NWVqavSGw8SVL1xCY-ixTMB9YuZPB"
"OGFxn6dEs3qjyQbe5gtqQXydeqTNxump-Pfqtl-yp4qqNKorKKJbkGL7FAd4SXBm51D-nT1MWJVytL3Nd+krIRDAk0XqANxhBTsl-X5UbgmKHCO5Z6ViwyGjgJTpaUFzTJK4Lx4RqCRAuwiII888Dh"
"gTgKgZB2UJIZBDjo+kPhTlCEI32L-T0qIxiJjUjR34r-L1vB5uCt0tQmyMs3+V0UA0FDugaLMTfEQOaERQjwBgVD+OFQwuBgMLjRBlVRckw4G04B6MIWCYZMcRNFDY+lQwXrl3H506mw6A8HIpAdQI"
"U-mj4chhS8QoJH4db59ZYqjx+b-z-hYzRyJ6MWYPPV4UCnGOag1E7B-hI5Ag9wGhIMt-LyEwYRtrBoN-NyjC76QlonutuU3AjUw8IK-9LdOXkpvgndXRhCxaA5CFHBtEsAGQeZkwJg-pDr3pGFHlGI"
"uwoisKPrNEwgu-exAKKhlJMHPGCqIFsYhDkCQAIXFRQLhgwr8fIB0lMFE7ky63Ef7mGBMlkgOeXzDDoRCDBhHTaw+VtzEtw3+gp0mzsgHEdw1k19fHRGBd0So8mg34y2oKcTD4RcUo8HP2sUDmIhzE"
"bIAgGAV5ey8InTmuCCQTAZgCt9-LpcSUL9YPdZBWaECzxIy--D2S1nsiilTLJNFfxkzDz4V3QCBCtycBkcjbUYLawJUjePJR4oKeJ9+0qCDSVmo2JOxm5jYDKWmwGZiOQcInwIWFZAZWisDB0Pj5Ur"
"yogbLLNAzFDSV7WQl4uJ0xsJCXAhY6bV7aTsnGABn048+omjtQMULmw-DTGBCn5CRCpKTO31sUICInBSP+S8v6AN3KSA5hPiqPox9KTbSGsM4eLdouJWyJT5oDF4qoWO-px4nJTYQoN9lYyl7-2Z4j"
"f9JEgXnD-3-IVTmBRE5bgan-4d9OfOR7AKD2-6Xke7sU4lvWLjQ4z5VJStyA8RKVuKTG1W6luKJ4uWgohsbFLhhJyGWh84C9PTzwwVhZhNbNkv+FYnTX-7bjo4gc--LkpIjtyH6AfKGiOkRJIrlXZs"
"5mPnfKgWoYTqkP+N0BBS8r--9T5v-8vEg2zX6pSZknGFJR4VB-l1Ex0XxvH4D-zaUCZEsmwblf-Qf-+FCDdCQeyqc-88QMfzLIsuWc6Gjgz0TaIRBzQEiII3dBgc8u8RIeUapBX-rd9IRB1O7bFv-K"
"hId4WGeihaoVjiyy6ahxhmS-4cwMhhQeR-ezeJCqsnnHWKFnWIaUwW5sH33hc6Q8kHRyEb-5tt-+Ve8bEFyTFV7rhh07VX5cpu1HAjkbiNlwbS7swPuw3-MriUTDWnKoS8ZYaT-zeuM5WhUFJ4wrBf"
"4SzQ-SF1voi3pItgbfStSG74iljYVh7G38q8-+lLf9+OCik0fLS7pcUxhnMyxA+ZjP0e-5yBGplFaTO7xhB0egMIKLCkbwEFxxW4hN2T3EEm-2OynvQZaLchPLYIiNUG0T8QXMMfSiqsRA4Tz32X--"
"U+chFNGSZ0nCBEHClWH+VZa+UvF+2Dnhs1BfCjv-AiAxX-2MJdqNHoTKhZRBs8wriYICLtyEGi0zfqAUlUUy4QmcPLQZL8sihIMSsNwhUnSQCF8r8LUCwQ2gFmh7L9SQioH1giXpeFrPQycP5Rt4VL"
"LaKELeiKmxRlADcSZb6Vh3xyCj8xwWXCuMMckvQTqj2qY4GzFCFQTi4l-49EljYtiE+0BMLe6N+WeDWku6N2fCfcShT+rBTI+GULSoQgh4SCpu34HkUgT+fPuDC+hoaHRZTUT6V6MRJp0k8yJvxFuO"
"solXH2v9kC5-BAZD+NBz1Z-1kOfJFoz-yo8OgHD8OpmxEmd8wvqI+s--j58j2NFxES42fDHJ3DwSODK0LBc0FEkQn8QeQj-zOUrgcpjOwBpoQXkRjZdIQn-jf-EIKbVTTf9LDDW2aBuqgwwSCIFSbm"
"74OWkGjdXFDBMB9lxooKfJYUz-niEEYSaKNmwRUFm4tdRMfoYqJPohqUrkkSuR0JBDtb9F9KKcGoYmt5YRv-8OnRJtOnLde8PyPLJhYVTtiX3R4--g3NKgGFSQ2AJaY0sYRJmjqYcIaORCFEKfEYFM"
"WKj+Ko+rmM+Zo0X6lqkrhBgtfZ6lxkGQyM681doothIrOER8GwOAVOqCf3OQCZzjHYth-xWGLREjXZZcjIMJjXRcCORBt0C--0I1V--wbcPtSm8OKMDmcl--v4eOkppvgoVs9hkRgn-VAKWH-9vFQR"
"KP5WEQmga3IhBJ+NHfs3Dj8WpONbCgqYuCGBR23DgI9v-93iOFE+YDfJnxYoyGCMgAAcoBhhx01KEKAUddnw3e-IvD0IR6dohghxzhRh3iVAIQHKuSXnfRhEKxiKSQq2qDRPuwBOC--7OgjppLIAP-"
"49sRAlAX14pc4NnxrkSZUEl1OZFcWo+yFuCRMyfGjgacUdhAooYOKAxAey-+dDhzar-oSL82GkZy-H+PZmyc2CKOAYpyc--59SHOjgxntkAf91gxySix4Ix-bjBwBOYCE7DOUxE5DVc+fjK+eQA0DI"
"mQfnjlBBxsSpYGGxoINB2UakdBhZsuOwL7hwXGJC5sdUip5UDGD--ryYCKJ3aphboIYIAjDP-0fQgiE6y3l-tR-0rJScFizFOaOFzzQnbfJnioe+PAFSXakzDT8N--GtoCHNk3MuQBGipTxdZGimAE"
"i0+q8KLmBo05zk3CJhRX-rxS7TOmxhhWwUpAuwhwYg+7-6dFQwDxmAAxtlLoUsWm5J9-+zOzCwmPbiyxAEeJrUiTRLEhYkZxGxIiAM5K9nMjs+RZsCWbCjyFhayqgKjOGnAYVKkCR2uNCnqBiKJpB6"
"e5xREYMjXJolamREUppmIALmKTBhI7-2Z4YIChGEFCmRRAXDFEqwnC8cmUgiD1Ya1MQfBBCq8gY9UQ0L4kKv4lqCmDJ1oyeINMkQo8EkMGRUUaJfsGyaOhoh6PSDHwhs0eg9Mf8gSKwGGaUkFKvhzy"
"4-FjwbNc7VM0KQ1r5GEgwy005LRoP1-hZCdNfUFBiYMmB3SICAjqCcPfABEgj-7NMRbhk3rzENP4mUa0YeE0wk03h7P+HNSQ9AQLDToxWdImAI1gt48owCzK6+-+ngGouEt4eACHsn0wVAMqRUR-c5"
"goctIELhkcALiUVETKFHEQ9QGaCPFgULTyZLCvh4QS-hCKaV6bmUll-xKFgnq8U1JESYw2SclXkRz6D--w8m5LHvFY-Lf9LCbUqA28QAP9scJ5ol-wJKynA7qYHqx2uFi--wbDYgKOSFR0d-18P-96"
"qqXx49UpAoYU5DgRfBHBIQ7gDCT19KVRf8CMjDSEH--k0kNGmYi2hVHYzZssMzspApcNOyYAEiKhfBgPxsT--tTCqIRwyuSqyxWAfVNxRGqIwlJHQxQw1DQxVK4LuTh62PukbGjpCzALIpSS1KHHhx"
"hOeDjDV4WODR0AolRCIV84V0JiD+rUK8NGEkgEMQ-+VYCEq03jAhW6VmLQaAQmEQOXas4QqLG--+zIEplD0yUFPjAYgMqOCIBRfIxMD-+P-p9CVOoUUGoFyBgjFCSscOI0hb-nVUST-9--6bI17pGl"
"Lkcb+J+wIw5QE00CkCO+UJldk0GAAzS5IQUIG+IEV8kFKUu7bsALf-L-9LGAV00Tu1DBvmDg88ETHGiOVEjCyM3--Tjh5sKcIQCu76suJgMKmFg2GrRerIlgz41C0wZyNkFWWHEA6qsMwIxWBEEiX-"
"+ahEIiUIkVYYskC6ot--w5Ef70k5Byph--jUP-l-zM+ESFOGE6RKfdHgIEyEU4YC9PslZQtXTeA1zg6CUf-yPSonAmCGxAoKQFHwdAZP-5e8TThxA6wIGCGzT9ewK+zPAJf-xf-+VKqASviKwNRkRo"
"clejYaMHvovKmtRTV0COj61cxHkOT-7OaJjAmpZuSbYYt4wV-6s4qKEl35YCKF4IyZ--fsFHsBAv--x4ls0Mf+l-o5GZMCkIQbJhz41MVy7VFiHggevRpipAoig--SmzqggFwcDzEkdlTW1Kmr+pZi"
"SQODGkh8GzN+tHATKZkivFksa4BZeSIkH-x+YPRcpjwJz6LAD74qF8gbYhSyKch0oLwwwnUx0k5hfOhEAn-yoDMgmiMGbDABUhKPgE6QRjolCJbGSho8OY4gwJnABoyjEDDrGFuAAiKPndojC-5dYC"
"z8925JtHYg3CMGDkpyAY4L-MD3IKcS7YQD5Q2JcivOrz5YeGAWj5dflDgnKTEAHElpM3-+-IACGtDpi5CVoT6DGGhhdFpLQYKmYoalhmDKAEWwcMmRqGkGEriCg4S9ZDggVCqBIHXU5UCBAEjxIiLM"
"vmTxOkBEV96Th41qYnHYkntG5JqKKhUgougegfiRYIkmNULpFEqJBRAbBUG4LICo2iniZZBUDv6sYW-EHQbL-m2SY6BF7mWKpipgLBySssZ-4sBoRzJEvOvkJuAM--6FntTh8owL7wIiVimAaWmJNn"
"aGIYwSOxQ1TjiwXLHS5OU+uH-8-1RRVPFGx+r8MbDlywI6CMJJfgSisGMFccYCIAv-4FCNYCpwwgKv7z-OlAbwUZ7-Axw0AMkQmYljZjXwpQqAVRolYADKEZdLjReJ-8ikXEECq8Iy50jmsSVWRMp-"
"gwp-2OOjhw2TygTmv-oRD1yTjSv-87HAe4XnS+GKfFRs2h3ZQ19uVedutQoMlMhH-eMd-8dRwW5Ap8h-zfw-qHuRQlv-9GgGt8AB0fB5QH-jKC+OnpRfKyBpeoVvCCyExK+rmyFCTxc0usRREgZou5"
"qS1t87NG-zz0c4QE6lgB+ASgVtjM1HexdqtgP07BaBUBX---AAKL7wjcyio17FwoAK0uUrCzn-UorgpL+wBgZKH--+AAf3VP-LCjhtJpchI0VikrnUNR8EglPCDmifk4nALZxdAkbLLYKfPu5PV+Cb"
"88sxVmCMBEljqkeOgRttmQN0nY0PFZLBPOQEzhRRCqZ0NIV6sM2yjMrYCxEoXFHd---wAE9Zw4UAv---AALNnRgkk0SFf-l2nRW3gETiwo-jqQGf--8AA7VZiMDpEAnRXEoc0ExlU2ukcnKJUHmw-d"
"1v-GZOsIqy1XhG3JYJMCKQ4S6JO6IUFKqOXBpg9GtpxvilNkZs0DCSADK---wAC780KKI635EAgxZcS0MaZBMvjO5Y8DheEOyvcyl1zdd40kNZKRVBN0jYcOnHMyhygP4agBhwMoAVDiwPJBsH14JV"
"ELCICKgunhvHAqNLvBxQMMOIxf1IotGorMPfgNDOpQhUYLUghqIkK-qjgkoVBtnzZkrUAxZsERCmhDhkhwYo48l4CnTDBYkKFUDvaqgpT-9eM-WTYqHECqE8uEmBhE0FhIqrCH2hA9Z-1ah2NHqUwA"
"XOF1BCbFZSe-8mdCGCdq3Fkv-EDTBe1IFxAIkIah6734gmJrV4GkECsDKpZidQAzEo5ULCQsbj0kMGbigRs8UGmYR2FGUwcvTwhYYEEj3AQojJi4a8PoBng0li9BuXZ4grBUEIlJEL0ACcGyacObNC"
"y5omTBY0ZzoPkhp0i4iBWRMhgRkYJRQCnmwrE7AEsPBDEkayZQpLhz7R6ERiDD0qMFhVCBUDZVARj-5kuNdRzQIzZBv-u00TAjyQAESPf--mzAUHME58oCYhQJI819XJVKPTHkTwcsFjA4ccMEikUE"
"NrBzf-tUJcsNnxJRGDgz50HR6QMnHRoT+3KbQe3Hk4U+PGigQ4ynNAYUEcCDUIKNGjUZBYjxZkHYhlqQOmMJsLljyRmdWJEsHGoxgguAEABYMeLJLyKcu8-Oiww4zIAYByjCrMoFGEVKUyNsSBXYoy"
"JBMUABCp8ZKxIxALagr8ulTQar--8HrXcIP3oNerUF0FCGAGI56fLbpSTqWk4gqeTDUjRPhaVJMihMAxXBl4UI6--h5FC7JPIX--sfgyYWaImOPeIhTcR--zZAMCRrgCkaoagjw5SbHAQxFOtBgUAv"
"zYxCG--7cMiDgW50sbLExIVKS+qQmBrMSDG4ckKEqKsO3RhCgysB--rQ6klLTSxSZXfhW5QupCjwIQH-q5lCJNDj6cZLkCYvp4JCGExTsCoTGUgFEn-8CaKET4P-nTYWATkhRsqtPgWDEANHhU4j-6"
"M2cHjgxgQTPqhkVJOTDpgxJn5WpoVQYeOhMLCFgQclPujJ0KbbEo9CrJQZbE7FcZBHx7-+JiTKsuDUbgYfFeKal0zOadAYVRQI8CjQQOZhAIeF04suXU2IkIFDjWh9QKF6X-yI0r+ZiFR46CAjFoEb"
"-vTCdKGxQE8Dg4S3IJLWrAn1Q8f6kCzgXiwJRPxwEmgfEW4lrBAz6xuJMBIgUhCDzBsIMClg1XbJQJY+JMUaZ+2fhpGDMpQaAPDDogerKJChUIIK--36+HTRQs1BYcXBNmgpQI-27nRBCCxTNiQpXz"
"ZUG4Lld6RDnhxMGzcnDddWjwcFLkAL3D6sOJhD0NSEwicLAj3dmSElZ6DoGxc4s7UetAICIYZhUZ12u--J43D7EybHrzYnK50SVDmBTmBLeyEGb9bJT4kTlnNFgSf-N1+GUxDHjqIwe8d--ro-i5wc"
"EM8TgqHrMYQM1emMSJbf8ouuRrRUEfgu0xGmi47KrNoL-rgFnYAx4UKaT5bWlsVCP-PnEMkSHS-gQ-h0kg+0ytDhKf--4ABnMOsgc4eBMSaTVDQP--+H-n+CZSfLI--+6ivAxMU3DWl0AnVoAIGh+w"
"0HoIL409DBMhQs2nQGRV4kc7GCZ--+HhDFWTyHhGBQMf---AAK5ONPGFluJsvYCesmlgDxrYd85VMfK2+cShgiAE5B9CWkVozf3R1zO----gAFBmLsmX5LlMpJkxLuQYN+MSyoprkb--TQuGyIUiY9"
"k8oARBs2ssmGYJ5-N---wACn0oQhQnnkBsiYViU7kgH0-6cXRsj52868V4xhebUWlJNL---4ABR45--TWVi2P0qMA1aFWPqQD08-nFiedkmoCYDHuiA24IbH--UGUtilUjT1Fw48mNIDT-ng-smDKU"
"RaDJananoqm1Tw3XLRAZkuRjVoBvWHrCqVMg+babLyN8n---AAKE2vaN--9tQ61c5LV7B-aRFPDpBiqQI+S7PAkLbmNIwKPl1wnmY0ZKFs9ouMSCGr37WMcUFJX2Ly6HlyCWaaWiiwg0M-05oVem2p"
"GIIUXcaa4BrDyFYZa-57DPnRTbZ9U8QAoX6SAIYRlMb-tRzpGJmQZIICa76keK1GZAaRfguzDEhx3--Ici-88xQKVGirEif9dA0vULL+n2ACfEpHhQVkvpIBwUcJX9wV5cUQGEDQcpjRccUiSqXVBg"
"OTQDmTbgX-Tbkzpo3ZJlUADdy9nEZRymhbWitB8amq4Me-IDkMMF---4ABQOQBXmoQMYyUWcu8gLFSlK8RF0p4njRsjVR-9mqHNPGcGSqzvgk88a83Wk4ktcgpHCQXG7aFYuNyU0SssCEFDPQxd+SX"
"dRGVI4jGHFY--7pvhlGZbOT5PFGiETUyRSSmyrhoYs5cVlApxMJUNEfP9AgQQDJMR4tIcton77RQYaKDAP-+7SDIbjTHSUAUd0k+3ovNMI5EAkBWolDdOBHQls1go+4DCHmnx73+s6SYTJfNhf--4A"
"BjZKjvFCEHISCfBAz05L1nOGfLqc9anO2WnyMuGbhQRBCv--8AAt2mBdDiulOEYdg8rC2hVjTqJU2Si5scxVFn---AAO5qImFfx5A5YiVUZ01nQRwx8Ety4erb--LgQDAQngiUOWFglMiCIhVQIagS"
"wMVEk46iwtE4EykdGNZ5IZlNCXezY3ul1zRwiIbLFxMWOhfTdTanHMO+EPa3z5gzx+bUVmpz52Gd-DBvNsIkGJf+vpOBQSvc7Y6hj01Jlkg0kOb4la2G+udJf-6YNeRFi8gevpUz0Lamwb6MOHqm7d"
"s2I40Y3+KWmOqSYVTHHAJTu+UJe-JB4NWTE1bjJjUFyk0HayWgHYqDMM45B9DFNIcDoz5gxOSQHgBg8sVHhTzWgf-8My3JTTusOHn3IMsA0ef+mAlY3QkmX07hSo3gk3wf5k1kFqgFBNCaqQn1sJkM"
"FYeEKsKKu8X-5YB2LHxePyRpYjjN3-+KqzQjHBajsbkwUUerKKBo5Q758VksIo8jAz3rsaBHulIhrgDQgP-HsOk4BjWS+aACIY2zny59108KOOfEKAfZOb3vJn2AJLB9EXHE7r3WNdI-k6s1Ef---A"
"ANdVDX8U6RTHYEgkiX2148frDidyb8kuXOfhIkWZQi3-LXBypM3XniR0wTKsN1x+VHJEkwv34CZxusXONz0f--8AA0+gUBCXfRRz1qczJO---wADQcgYE4-LE7sEFYdlvbrj6E1EX08u0j-wdBM8CC"
"XwSQQDKoh2wV-+mWunGusKDPJO-BkrQ6KaUHMTwSzzx77rI+HBwWW75KYPk2FgJ6X--+AAbzKw6+-Eek0TLZKDOefDSgYoIRZjh--ZIxzf3wU8JUIY4c4+uPRAiM-hU5P--+AAgmu6IWMqPPuTRwAs"
"XGLZUlibwy+KuUDFFPNHbZHD7OuCERDbx0MXUNQL2Bev9mfr6kugrYghn8dJ7QQ53wYLmE6OGyeai+xhut55BSf--+AAVGiXNqK0EYiJqZJMENKLkxR89OXtOGNROiYKyyd1VThC5oDtd1hc1rxXOM"
"zEfzd3-0Qf--yyGw0MNZ1TlGmiqyE4gosO5F2YoWeoKzg-o88U+7wSxZv-mwv20MZUS7oi6f-j1khqIJIcEdXhsojiyg859+EKdEjrwU2EwP-FExSUEJfn3RQP99Kd-8muI2-gNkmBFibTDpYptFme"
"7QehrArgFpB84CrrNoy0bbYUSIyVEeXAShJqol0YueTQDE5HsvzIdIZo--bm5xinxTU5D-g---4ABqLYwp8HhzyxdxUgI8NFyn---gAHaind8Ugl3XRGIJlfrrEDk4ok1Z+BL4Ve4oz8ORyVT5YpIJ"
"jLaQo5PZ+mO2oHlrsn7SQQY34tmaxwj1562bf--4V0l3-44AUp3-PjoGCz1ghwTwQ+aj1aBcVVkP45pIvbrBFwbIQLrUGwdiiIRyjv--Jkly2DA2AG12Ef+LFEVhf--4ABWNMau6bRWYXKAx2Gd-pf"
"yCTh8UY9AZ2HRFrFvwYB8FJNQzpsJwyQWar-XGP---MFO4IoMbPIYyylcw98aIAAxVCixVgdSTEiiMQHiaUsHA5kH-tsFI-5rRNGa2YUK4KXTinOCCBFghPn2G4xLSKZlEWSoAq-iJQAw6o00+0oMe"
"UBXfFBZS4s-z3abee2gD---HSEMgANRz8I0MFYChPprgNFIQghrcMsqEaiWMvBPdJ5dms+QNEwQhGQcCFflpBkj8WOndR0ojYbVYwuZWEWBFX-1wkf8meuC9-OpzH7WkCSt---gAHLgikTGoLVFcEX"
"GS45xs9uEGSpgSSCBiUag5JUHvKjH23-BMOmMqOTTynG45spM9WGDCOFgPpUILw+U7GrjHYkc0mGa-fisHFI--9WsMfIUL3p+mKBhyIx5o5k0SaqVQQe3THSH7YqxYwgdBOQ4EAaUbFFmEFEUVdw5l"
"jlm1l4p2LFQzBGo9PIZhkqAGDBLB4QXksI+W49eKcipjG+EXBVBgjkgMg+5uEqimEgHtoUDaC-HGFEBdQgkRkgyHp7IpiyL5gTvhTgv9tQVGF---gAGBktJm8GGApFjBJeEET6AwpCsZDzmg1yaS-v"
"FDvpvCkDNPAJr7Y4TIBPdJaOkqDKiTkyC69RsLmhmHBB3GMJBNYrpW3GTluZBHjSiYY8P-2QkDf--04xuNPfpaAfhBHSQKjS6jzNaO2YkHgDxrqXHnnklIShoEFSuO2rPXiERDyBAzfAJRS5YNQeVd"
"5Kpl9MqDbwyAtNsPHhwFCDIxBwGv--8ABAkC+Adkm0+TfJ72FHTNAMcHgPmMohDgLtBLFAJwmwg+QaAwQqcbm1DC4RfikFGGHhpBf-+HkAhKxpyaqAbfLGLXvknDL4CEEtuUw4SZAFRhg3gncgQ8ui"
"nFieUiIqLJXNQDHUXrhIAjQjESxp5Y8gXeLm4MyjmV2NGRPMzap2smGkZ---gAFQ5qUsIdkxZJl6mN0tIConIsiRZqbFrcNCZnoGiSP79hkpo4mAqWBUZvhWy0tJdv1f--5JQQBgQ4aKnTDnhT18cd"
"JsIU4SkiymDGBZaXBxQ1ChGMg33SzGWo7VUKC-omJqNwwAPpgD13IpLYKkYUNWkepvxaBxA09xOiarWgv11IV0Mk5pT-0fMWGdUpMyXlNCimlfMAh14-8GwWPBNWcxfzzK8yO-xgK67I7E2XKi01yI"
"u-h10zghyj-igBDiFgIhEQRDx7-kLYGKLog8OVjwD1BIJWARP6U08400TLgrFCqjZYkBQRG7QOhMhg0A5euPHnAKCKf+DDgvqmw0gkDKh8EwRlkcpSV-5YMyuCOwkKd46gYv+pLihIWictsgW0UAhC"
"fHPW3eVgErJSSvgwSz6beDfaRxWQzwzxWy-2TAmlKMUdvbnFnx9QUuHlxxTjwgNaCnjllG0xpZgB4LAP-k8gsFlJqAC0o04AjBu0YakfwA7Z5Z4Aap7ycHJG5wc3MNJFnheDNfhyxgL8dMEEwEnFCE"
"simOiLATyAZJXCAHxqHboYsI+UivikCVn1VHodPFkjyTTAAxIeKPgQwEY6P4pbaA8xkBWzB1yEUWyXxy57BDCMJdRMsM+iuLPDTixYRNM3IbLN88s43-Vcz1V2mWww5UjPPciQZaK66MGU2fcpO+mm"
"YmTl0IeY2MwiunuxwMP--bb9uSvhyj4mjEUGqrf+WLd49EUTLVE8sl4VUsUV6rJBLlTEf6feRC3Qy77scr-5bDdCm+mRxS---2VJLsVkWAI+FR2IKIIrOCK6caZEkwqoa091d+8sGUTJ2fBRMPPm75"
"mTAkBwLhAo+Ho8LLkGDIzRtc47ytT5nql-+DWkgcUFIaCuUbLIqkCyf--m0---8AA30pwMRs9we3TkPp+zTVCg78Hs8py1IjQYRzcEq0ABXy6sGGIzvgQ4XJH8Bn4SImj7IWia4dEgLoJYAv+GmsHV"
"uQHDv--6uIj91OWnDRCX-7PjllV+W+pdoxP-+iOgMjj6JD-dyFhY8hAfHzYLwDK8+cjAzDJZqVKi-Af0Biv6sWOWrIBHfGSiysHbmkSXRxOAgv---gAG-nZkw8EiLF7c09ge7QZQKNix1bGDxlQwz3"
"cIwH---AAOXFQEOgxmg274zPDb1adobJk5JG4mFGaT7quUFA41brwIqX--+AAYnggEtnYZLovLBaBfQbClwZtThxSa9XxYqYIM4j3NSAFgiSIgbTu9fyK8ebC99lkJMd87jtjmhI+Dy6kPx7fdbAqC"
"ThC6H0790-JZPgptNhn55bRpTjlPSqLSn0yDetf1pnn--95Uwh+tZakcSlV4Sn089dZ8+Tm8LOD-6ZTymiY4eGeF---5UwjP-+u12WWdxPBn7gUjBz2f-UU7dY4rlmx--ZHRmtz4R2LPE--9OjnjAm"
"GfP84pog3eEaauICfnDrYbhQZFxuei32mis04eeqbsTNkIP+v6tKNBKf--36gFx65OZsuEfXeEcOU0+6TarsjoJdgRjvCElYp+KTVyG-HKgc0hXhI+NZJTf18rI35ccJpMoHOoixc95YxGTVWj-l8o"
"vpiQwlun--RCskG2RM43lplyJeEBtqWUu6jtr9SRy+i9sdT9EqOz--wW7yYEBCpf68Ff--fWOmT-+bhHlgwTz6OukzlzO+L4F4nZHc9DfDKEOVNG2MJgPqj+kG3cgAdMv+Mx---8AA9e+gxD4CNy7Y"
"s856TAKbFRg5vbmT9UeAkmT5gxxqWLTa6Azf--8AAdWpXJXpD93b-I1XOkwoVsTbp2kErUn1WT4eMlwFQns7xSV+nPWspkCcrXL9xJ2fwxQV+38f2vs6kuXnRKSkDgDAofKem0kTiFEEjF76gvYjy4"
"4kMUkImP1FVDQVFRhYplBxRPiiBisNhJj2GnRpkgAgd5Uc0ZseAn-vnpBtfx2iGSeaSuBGpFp9ho3yIgIybyn1hAlQtACAgOrBOEPNmQvBDJ1RAqKBbJpikkowUSoBIgvxLIPRBrPBA7zV4Y5Ii9Hk"
"Uyh+VTCykhZLS7zAwH-78Ikbjn7moRIBGXEgHplIDUocUx4vCGxqpNGOWSIFEKYnwM9OKGCiSahBBKDN5lR07liXCw+eqKxFZKLDqygt0cXBklGLULnbKC9KX5Yc9E4lw7X7SZsJ56jicdrL0gNdS7"
"c+2eey8ujDTl0ww59OcdTeXOOTaDySQUJ+PLGvaF0jjDaeZ0S9VZuSdD7cc8c+x0wC-S2m0KZUVpdcB0csyPRtZaFhHjbofGXTCSVvz5wee+R9OfOM4w6Lyx7HRHbG+0suVOfBtNuFDjCo8ya2kuJz"
"PfcL756cUC09VbdXXGtdKcJa6dKVe8OVH5ylzbidUTFZbbMV6xySRBC+6w11MLkJVK6B8s0ER5YJoDVTuYxTBnpQ90sNtVj4VMsnnhhkSKWhNwFzxRNZCu5E0t1Y1lNRXLalgpY5yyWgUCZdtZUjFS"
"e2pCiwRw2UibW6KKMk4bbanRTDKSQo66gxqtqsFKwFlqrAyMmkfOuayAQCQQNNW+ENAkmA2d8dM9yFshJTJTXYyeSu2olc1VVYKCVrcKgAKLJXxTKeylFB4WAnGWAMsZ762wPbcn6TasKUj1e2p8aw"
"zvrHpLhltn17aQTGHHZQ201x480rcONADlvwvw2Vs+nHR0y6hvDCOFeIZ5gR4hB58YrS3JuXTrrrLpXPLblw46scBApY1jIN+nGPItOOXNmTbjpbPCVsCwjLk22w7m0NeHHfEX6Dng+Uh4Bx7MghHb"
"HKga86ozZhcaRyLDQbcepNwXp149j5lp0V9h1Ved6Fn0yt2r25R349RfkstORwXrmvTXrvLLlnwjp2DiXaXBcm5Rw6GxGW2ucI821HevNtWkjZjbhR+y89y49udt3vDA06cKri+mGnRcc+M9+uGvA2"
"50rBdauvHhV8Ow8UyXDlO+l3z5muWvTTjOGHbnta2d99dU5FHDZ9MOe+GmuIR4Z4OPKlA5pG-WAjxw2lz7bts23IuE04YtXTaAy4Nx61sEopvjaFMqzZscV4a1rG9JDeMYzkdJ9a8esW4xwqcei4cp"
"4DhXPSKYHlHQir1zp0314WNec+W0uNgDW+ihWJivThrttx6FgVRnbS3XnfXgdpcuJR3qmvJuVwVcKZb69uiFzoXbkJi7ZgqceGcoLrzwseeXPbpOC7wPNo1xfLfgZVoe-DhLq-LbXSnWwkmN7S7HxH"
"nxv00hPgvDbGuOus+bvlRjDDnyXpDrhx00CG+et+McIZHnFMj6c8SVQlqhb4nIutxisssR6lhhYy3zC3SeOWnJdNgprfa+XLCYUKOsdo6QrlOHWx5dYc5babk3DDThtPjfLmOW3TjLhxiuCa48ebqW"
"GU89COR4T5Rbk1jjhjz5bw4yQ25cOuVx2gKWzWtsiYe1+TbQ5V7aKO+vDlS1E49uHPLbDZM68YdLY8z2SesspvPenPRsr8FCAniba9JR15EfHfQ62ux6phaLb16x0iYlgl0x3tO1K8eWu9SHIMMDlk"
"icuQRM15ZJlLReW68uOpS5WNcqaadMelaid4Y8ZU445pM8aVbpng-XpvdNHzNN1vz11PXTpxAd5B1zLgJ4wxtyLerb15Fwr0pTHmek80EuOfSMMNG0bntSW0q5XxvrxLrLnmHI8ubdcRbDFIvTjDhr"
"lq3SfMJmyUvy07btlh16QWa8Mt4xlpWicuEsdLWENuK9uNhktZYEfDaWWddx265S4Y8ZRp0zWqDxDHpyJMNly6XLke2rZWnjuOWPF+EqdgvW5ytufBYmV8ih1ct+GsE5yzXEz4yAdllwylmlpyhwfK"
"VKwnrz0z27c5x40ZLHfiK800x4pvVG5V46a3g-Kumx8+m7aBmGq6tj1PPbPoz2llPrjy1574gR5b2w57Ap78a6P00KXanROnMMo8xR95UxXafDtx1lxXrzj24cqdD46HrzjPK7S534bcl6a8g57U5z"
"wj1c+fTZbbbHry7cX4cC5AEHHRSKwRrgrhrCBxVMpCvnU+x2GFcYdpfJXdP-40gbqoTdfbA47CBMYgE+9tTq6HXOAK9BT5rIrWQnTCNV6jxGDmMVN5rx9vLAKRBfNM-tkO3eXF3CI4yBxoWP786Ycf"
"jUhHdLnRXWWIYFyh72E7D-ZCdwnsQeJxCVh4zuJRcsYdsXcT6mLePOovBUWaIhrDk0ivQxy2ZA0aWnIvhoNwGZoOuNhfnMwtRWJRR7iDSHqUYqE+S2csO6Tm4BMTUaNwB8M6lrgVSlsJqx-gUga2Iw"
"h9rwqCxSJiBGESOFeXg4IB-vB56i+DDmSwaGT7w8mNGSEBKVZSMi8CjiAJvQ1gSPL4bJoSNAECDUm5gQ7GSTFQ4nVqmotJZUnT1IsJmBSHh2p3mmwZJjwVm8yU55PoWCOR-QZTHo4FZs7QVsgY+3zU"
"d8Pn2DkGCnLmTDGFth9Go4CQcpc23DCPDWIfW6icrUWNk3Zc4dhXdDWZb7fdVidmEoPKIwPgZQxsbdCEiMI+EoBNG24DVJ1t0Thy1I6Inmh6qWdHmZPpYvRnCAtIfsKodEDvDlSE8aOYmVIIpRTrqO"
"X3Vhhd570sTlxMHxiFEykPFLNs1Kg2vvDiLYDNcID6fjJWnM82qSOdh1YfpAah+KYZHdhrqJxGdYqqTdBvE01+t8-yhRwh4yYvF7E0B6Gw43OdTj9gxSBFQKIWXe4E2LEmiQNFcVhMBpqUVwZPfn2h"
"MsUDdhghfmimkrAOWOJvydPbfIA80SdBjsFVa4avqZKLlC0fkhKEUEpSUqGEy9RhUVNpjZzz1uDnxmyBSUNrPaqma5FjzSAxBqa1trWkQKNM3fGG6K5bwWlQqP4snQKpDL61gg9MlI0GfKyCQEOkJU"
"yCE05PcN2MaA+PJWrstcFXtkOKfbzw-mM3XSejPZeVudDQAocpjjCCB166LsfSU84OBQGJDjI8nERFAFYzMEUDBlwZkj6JUGGSg+J-icGtZ57GBS+QjZ5FFiDaX+gF-Dh6LwsPEozRnEJIQMaigKLw"
"6+F9gzPxPMJu52sDGZw2J7Adnw91dOsKtaAsj09PrbEGyft8ARsfmtjhxOWroPEPvR0auCPJJ7kscrEuLCo8jxE228Mg4urMZIfjv-C2BODqsOIoswy8Hb8eGsuL+zornocRFMuhllWN4kN-wq+mZ7"
"Q4v-NEYU77D5x70tucw2T94V-B-woH9NJg6XwwH--L-h91xkFtFvoAx5gH2U7DT3wiv5GS5ZAkb0R1-SBFer3meFrIAZzj-+76rKQkBFa0nULOnYpAaNHRzoOVdTKuDqf8R5XL-ma1DIyQ1H1nktvW"
"yITPtcUbru0y8xKen-tyUxPHDCYwFBv5zN5VaQDS07damV3Rh5CgwV3+YMf6RkgHos2kf+c0zTEU-Yfft-r2Slx+nVZ-e4P5D7FoujemeVIEPi1JCTwbsuJoublVYHUbuswfg8gidfyYH8vJ-M85je"
"2h-59c+WryI0xENpiVFpA+pB+WPDw2Wx9VqSbxV0fHlXg3xcKHGhJEoYxtaj7G-HsRtyWD3XFHpTkSWGN7VOmrWvkBLEl5g6sWOx8Mqkx4W0NgWnwGU5sS2uBmb3ZNrokXFFhsxlfPczFysXAyWAAb"
"cDOMe6iRAC0ujyqiEyuxo4Qh113pYqQjIILlKmzmyFUWG1kXeTVKjyyKASVzgyK6UwhqZQSxQRoedx-hqG6LQ0STZyzEDCZSlVNVER6HBxhSzErdm9UTY9hzVVksHBiJEbRoEhFa2OKVuCTR7Re-ly"
"JFicUKuS6ToP5Ke9xG0oaIz8gV3oVI5fLHExhdjn2SCl2l9m9Iems1RCuE5X5jhTvDgM0ClttVCkFmZtV4d59zZdjDyKTzyk+MQ43uweAqPmPE-9NIgwtTOioN3f2--B8uRq4LDwv8u67Gy23gv0wU"
"D0CGY5S-9-LWyfgXJDP3dr+T1Dq8j4bc8dl2W-nYPHUMV5M0mlwwzL0Npj-MzhmKpDgHeJv4XHUDPSV8zPHjMDj5zE41aRfyrzGVmSIQ4RLxq-q5bLqwmfnxmr53-CYx6YcdSQwucP1xjkpZYqMWFE"
"EjoVl+TB0Sinr4VcZxvEfI6e97z9Nvi+w4Gu+rzf-fXy4lR7yFE6YSiqITnKZZ0qXQ9B4WEL-6HQ+mI0AF9HVUzCGI6ZcV0N73LjBfO4zij0I-4Y-nLNtiqjW9Tyu8OMTW7lwDcbOUxrJibY3SsebB"
"JdEASc7zl605Gzk4jSLaTovU9tgbKRwTOPyPConv042mIk8LvojG9mIFj-4FwHMzy2cVkJT2IlSokyf4P3VPm4YhQ5KXp-H8+ngK-5LTozJmts44H-axrpFdOfX6T9-hMsXludvzxHtQawR5M3vMO6"
"lpjPopPDHfO6q7BTfrafi2SobjfM8Hirv3uVxSXGEBWBZ8kzwogXGfq1G7Rcxx8B1aX25+6oJvDnVEtYew7FdGqBssl8D5nvPhw9m+QF+-oHeAUq8B8g33SWuzd6OjouFM05D2v8-uZRfjtXA9eSL5"
"ikj1f+ARaIXz6H2yDtgPjrWayDsBjNihK1HqvmGuoyKhks5ktJq5JseE-81loaRPYvbzaeqrQxKE5D0sJ5LuIzPWdoxJTXD3q5vIlsjrRYuLLI9b8Z9gYJbxHccX8wN0AAGzgws0On8n9io4B9CM+w"
"6e1TdzG-iw8xlJjm+LtVypmkfPVMzJsNHO-g6yR6SqR9iQiOxVNYfrRmQhDkNzVIZRQTxkKfmZzYnPiehYS3huLLy2Hh-MRTne13Yie6-jnqcF8pPdqKzNJslOKGlC4+6ExPN04wdeiD-2sP2H+urg"
"AKnxRWf0s4KA7k9N4by3yHGZQpnpzAWTvG+Y8idPfF5aq1LSazISz2sE6fn8NY0P-lBE9TdLe8qBrl+jRT1MKWc70ldfrmNvCBY7oXXBeKyuGt0EeuvhspI0FAwZBCwS9Nw8ioDA5CxoaTWgJSUWEw"
"ElwZR81jw5K7AXCyMO3ZHk1Ua3sYrmE5b50XcLw0XGQAcSohLQzeXxZVpcEl40URIAFRpyHt2LKOlQZ-kg0pQhXjTMtbuCIg-hTUXL5Sl6gOA-CXb19q0+efI+XiYCcTtxUWagEQEkDrj6grs5BAyl"
"NnJ7UQKhWU8YAtCRK9BGgDJxERIgs2Wk47HylotD+kkODwubgxVg0bg3RhOnIOou1qkR4kSSik+ym0qfnCbjUs3MS934BBmac9NERFXLEORH6p0VshTfQjc3cR27qklDX1MDwMUq5JhVL5suygaXJ6"
"OeWwx1xNudjg-DDBFJWLEULXlZfBR4b+HCzT+a8dIUSCwtRspLtB-9AHefTnyXe41Fm3vt8Z-5EzNRPDIdBhqyTJ-StKgjj3QzA--CU-cLC-l-GxhzyETuvythJPfig-48GrlgeMUpIOchBiLyGN8O"
"BuQWvilFV5aIFTtNY+nbQKfrOwx8bGcZBYwh87wuejkXF5fvTmYsjsId1NTtRvegxH-a0RlPX9L2M7J+JjLnZY6cpNgdwHI-mXctthOk+9OZ29+t12viX5AsIp6vbi-xXuSTTwubILaXE+Zp1E1ULh"
"34TEXd96ncZ9HvJi-3meoD+c3o7-AxuEzm-+6ydWzSG5wAQzDU7kuRJcQAmltJ-3hJ9IouMa-H+YYXZQyIuv862VA4Mb3rLhL5d7nuwLH93wQ3IdV7S+fU8mX4XIuNlqTwaCqU4mjN4T-o+IXoe2Dr"
"5-XXlN2GDfBz3AG+U-aLqeNH--ZQK9FLEGf4+cCTXMMzFI8+7hOrydtRfVCx7zsnBTdzNxE+ocTn+1OUkbLddbgA+x3EVcxcp4dVhWV7R3Z5zsR27FEmc+PiPd8n0uBw5euivkWUGExzsPmG-O+leF"
"FDKGyH-c8rxoOa+kg84XkieL1zzNuRrLHifHydA3-Skl--7TmPmFHoPYf0VKFeVLo3hJyCtrZhYMhdbJ6MmYwirmeNT--Ojw1l45tR1oCD1T7AkOyofgFPb6eOzm4xdNdgwbyS4xm7a88sD+EW0uOb"
"zlceZR8XxkMS50R5tiGkt9Vbb59LC4yMOZDOI-MYnNEkAHENmppt-fzEdb-OKVWz54peuLzGPgY2WwfIVd8ekv1zmYI1hyv-D8NIjw5fJcSDcb1-Rk4HwYPCgOGheVKfyYkCHOgC0xuPmNsCNZNTEl"
"WwENTc7P+d3sSmgCQTPtWYsJS2tx+T9XAYNlCI6cEFDnbzWB1WgWP36QKAquQFuNGTr7L5IpQRk9ncfEKHNOZYVwsQt--4KT6I5wZmwkzzLya1WWgJqtGRXvgoBcF+Cv6O1hqHWfxpUh-0r7Gf8iQJ"
"m6L57wooJg6w0bwFljXwDp-r9UH-393nDLZ8Qz1UrfVGidYOieBuPZk+gAE-5DMPtf3K8tB-uWqyA5AiYkfRkrKO+h7H6vFPll0dpq6T3IWnvv-r8n5SZRSQqYizWu+S1osM-qWMyBCOf5YamNTQND"
"+J6zUZgit9bz00BFp7d03zkb+fdUXZKoNIFfhH3XjYAyDMZwRtD3Q5BgLLNP-8XM4vVbWPgScRCF0TCMjOvRLOh-y1qzpD2T4rn2tCq1zsIYP4w8uqBDq4gUIFHF3EobS-iThp326jAox7wdIaNV-+"
"4pzP0lRe6IyAJW2H6kOC-JkRWWoFExYFPvNFMvfr0NCjki-9WZaauKTjvlovIyBDNjHIwPBY3rP6-w+fxmJzxXXMyzawspwYanIjALKQ4AsGDa54W-9DBWhSowE0GgZvRBsFtYqLm12AjvXohw3I6F"
"5USuKTD15gpCSuF0KcVL9JkBnUcFs3hYZdcPeYHlpc3E6OSMxVByP4vAQi4sBtvRf0vF5Xw+XhHnkqemqMUhnwRk59eTwvJGwDQ7ZXcTzimYOT2MkEjzK5TDSILuEwvGlw8FNIokQASicjh4eCDRgM"
"49--9oFCG8mGmGPmKItMZfjrjB-7vI02eSnWV-JJpk-T15Vlrjs-Afi7X-Axuzj0CmAzHo5MSeISv-cUMxwX3kB60KZDF0gUlMdrSRP9Ty3yn-ZR4GZpBUjMCMHMtA0n5xTsXHXq8XGxmvPfxUP8sJ"
"UGOPzER-yf9LEUGedf+Jb-Uiw2z1fpsRZUl9h3Fnuq6wj4+wXBqWJJbqYCBKOKYtivj2jUIHXLcPlbZExz3GPfh-YFy9zLyUPov2h6CKMISVSirOUkvw+E52mFLYrmB1wKX1+ouvML9V6ye9zDfpU5"
"BXILiQqdLSdJ5b-9-SSASkRCgaZk3qYq5wKzbDFKUzBSyg2iFiROzaiFp2Pt1HuXZlQBtyO7Q66+vtDaJf-mz-T1lB1QRKQgajh1UEt-LhHltHCQ0LOl6PFENV9+kw0t-cLn0oFgQgJItpvBhi0VEh"
"CaVGxMCf4EUOOylfdDhZkswLplkPF+K8Lt77k6auZ4i57A0wFFBE45726oiHMEHHGum-qqqEtpuDy1Eenor-1uB1mgpGwA3RTp1q64Z0G8FIw8anpZUd2v-T3rjIEdf74pP-j+y8+dz+U3Bgg0N6H+"
"UQa6MpPMF2AzBr6n6uk0dgOViCtw642G9aU9LqpGxNFGajdnTQS9eKaOX++I3i9lnpBDxh22pAEmyd22b3uhFEz5dBJM1vyYA9Q6HCj-8ySNeZXsq2vVugB789W5Ndukub1DKC-ys2ygv2hvfAQw5-"
"io6dpYM1yC-ZROBl4Ti8WCYhlwnVmogNwWuIcDNeKGXVZEZYNhNSno-9f-z7o18bC9p0+YvtV46iwcM4tyJ7JPYzcwZjn3FBAyUX8k3pE5yyrLAXbGf+toWrL4Ve3hRRwCZMk0br-gx0RC0XVQgSP-"
"9huz-qa+Nzng2HIfW8-BfQh7EszDzP+z-ZjrngBDk+d5Ivt6UVlHiYZGdVO60fWWrRsu5GcR-Y85cqoIrwhiClrcWAK2vxWW3vfaTV5cw+SNzZxnuSm2QHpSRBoYf5iH-Z1OKm4zIx-YxeUIi6MMd8"
"G4LQIQ30JC5XRkcYbXQVfzPIf-JzvmBllS2RkSQOK2MO90ENXvCDijGbdqa6uLlUFnSW-Mm53WO-T6NZwRSGl6Oaj4rgEtj-9TiAvGzf-xPqrOr-SlqGWhZ0DedW4+zie2mOY-dR-FyKC8UfRzjCzW"
"APJyRjJTFOmjVWDBW+sZ-1dhreD6fACLla0VWoHzMFOT0F058HHylKhTYCc2ym8JGmy4-Qf-CESraR8Ta0owW-9kAvbk33QfbAU8fBeGVg91Oy+Vm+bCRG6Px7l1l-VfX30lLcImGCyWWzKTXjoHsO"
"Y1wb7BeWhObQzI9hff+9HS35hwgFcoFlaYKI4Wg60nvbNW38mDTSYubScNGRMOW6l+7oMYWm+wQDK359H5GIkH-e4+s4QjITy2Y2791MYoRyBYx4O9z4SFlxhx9Tj9j-smf-+BHl-VeugSX58KxGsj"
"n-F4AaoRZqo+kcfx2swq5DJqrezRKGRP5MlaIfJGicTH38x8aXjfQF-Vf976l3PUFw7SJ7qXjoiqCysI20UNfcf+DtG1qwJvXcpSMs7-D1xYjY8YhmP4X7orFeBoiIO2g8twui4IIcwTy34FDjaZVs"
"e0vQtbI569b4aGZGag742ckbuUceopcQuw6ZD9vyAYdPvEwaOXAEOzZJd1B-q7XsM8hfLA2ZFjRYqeSCcJIMi4dZsrQ1u6LVwI6lSyOAHRV3Pt5NKdowoDN--sGMKzVVuGHR5P-7C1zJ1Z389HeOhy"
"dVPI5RvjzEFnYpuKnGtrxcdpbkuyS20inr4-unUOBORpX4-9G7WBVTTwJv6dTkUX6P6v0jljmwUjiMK6U4AXvvHsNYlmC+RAn8-AgqULzlSPOeJhw0iExLKb3JNE7LQBfnKDQI9Ykxsm0PDxgWd4qm"
"zGS7euLRq++zjJdhdYs0ycxhcrETlHGAoYycNRPAgMvNSuBZFNJ3nsO1wvARHKwv-k8haVfiJqcUIMRLyqjjqX-1v1uIf2xNMA4xb3IfjUdhBaxOFPfAc3c8LYFoU2g3wY9BDq-WGJhniUHgEMLFZf"
"kY+eK-b5MYUl4GpYX4hKSGhxuRV-wMLT0WJskyqxHQhibrynIRih1rZQhs+3Py3JLGEUSBQ-0IfL4cSypBDfE42l-8OLqXMocA6zdVuFJqLPqcbYM7SKsejwn66TPCK82WNKP+JpA3aiMY0cHUpFXo"
"Wmvew9sYRynh-zuSMi4mq--ERxAQFyCXV85Ad4QkKzxvuG-9OqfNMKAtEeCX99zbELaCIeFvkk7PwI8EMI89-pSnKY17MKpvZUePLJdG0NxYaoZaoaLbDTEM4F-w0HufwrDggF8UhNEc+z5IkFmYb4"
"XwkoNLncOKa8kLr6oHe3t6xLO3FEKeBnSOIAWKTJQHXSDRlUIwqu6P5kOMey5OXdCCT8kIbmKtEqiF7Y8ZMcU4HoQ9Jkg-iaKYUGJZ7k1EJNTjDNSQOkbh0TGPFwBwsAbOa04AKhcRwSZR+d-67GMK"
"inaxs1viVdshH1L9oRiyM5n6wz-i6PbeDVGEkP5LJxAaLLCF55fx9rDdrbJkKfP6ajp-dsKacAFRJb-mQdsvXqW-ABnAm7fpMJBI3ouZrJWiIxwXiuj6soq0WiKguBccDKIPAti+R4t36T-9Phf+SC"
"gprQYO70Zn-2kI7HianwEDDOjkKJjUYapiftSQGKA7UVrrWMVxu3guJiROX0SAXBo1sLf-rwdcWJ-JM76cVYYwGSUI2UdUdvtST-wIcAU1YWzNK30K2G7GTqx2PBHa1vvFO72L5s2Qj3r6sdGJaTjb"
"azSOO8dRyKXstrMWqFCRiMIE6yRAzqk7HKaYIF1QaJjh3VYZtlYy6yUM6L+WpQWTOpQFoxMfGjKFOSFPN8HrRBKRTQSBGde8h--w-K4z30nbTfECCnmRfIYLza19OeCqJBl7Mg3TaxpUB0WAnHyMP8"
"nOlOM-VwMa2E7shUCPC7Ktn4DxEPLCNI8EwUSumsds1waZ6US2ZSnJcTjB8KYC5EXBMm1g9iAqG2AfelMKVHIlucuce6P4sRc2ahGClYAvC40SPskeYCSfk5HGUzf9z0i3bL6hCahI1HGVcIoeKbNP"
"hTiMzIov6nZ0W-H5hYQBKmcDNlTZYLGmrM7rAi2WkIQ4fv57Q4V0PDDiDgkr5eFcTRwcPjdblP9xIs8wSFf-hzalgaBxfmoXFcFTRn2B7dM0USStqz1IIhkQPiI9HMVMRM2dgi7OXUTJL98GLjuhIg"
"4kY74LUw00GMzFj32oK0ejxxmKybBbe+K4P7p9YDQRxpIgPB2w2c1ck-ECMVgmfYYbjEqcUgXVWz+hhHncf-C4-2xKIvCsZY66e1MJUvIuGbObSGJ2JkyEB-Iovwcl4h5Mff1d9PqZ1z3oTf2mPj+K"
"I8iPq7tirppSvZFhXV0k7-6LhkuBLpkSoFjMWAtuTMOixcULVzBymTqjavd8+2nDC53Doc7psqobWY9hg5jxyGLewFl2mJTyRJCQnioLDg+ZcpycFmIZdZ5mDRy-BEKfgZDol0+zhlnEInuKlK6cxz"
"mFOD25I3SGg4TuyPOY08oSe6092FYPR6gbK-QXsbTdmY0lvJGlVnHAV25N76d0W3+CjthmK+vZA6AGRp50iI-x7Qg-lMxNTlMFvUVOnICcRGAYWUZCgEsanZeuMb1FheKA+g5iGl6W9sqMsQSSTPMk"
"ORwRaClwKYxJZf7fPWDpEMTibLYLeuAR2RfTWXhsh0LCY2QyhHhOG1kNZAeW2CY4zp5rwlByc1-tdDgOMTpcc0Pcubowp8q-KpQf+cjY4OnD9PpoRaYkvzpoN3ulVSKgzFRr+GS2Mc2TIhUJLy49pN"
"W9G1RA32tI3tiMCaVDFXhwfXH44NkxuLNxmisKvIV-Rf-4NDm93jV2lSHcgENeTZ8gGhk16jXmyzR3AtFKEd1+dSFR9HhDI3CDrjlibB1AUzKeQbdWzmoKJYV5VEWduLCC13bZ6TF0bIILRlQOJDVX"
"lx3FSw1kekSC3G4gjW05Kar-EZgnfk4l+H+YUGO6IwVzSf4tfCIYx01+ZqiRXRtI40P4MISKJSmyfq4yWx+TIBkq80Et4WfgKNRBQcqDaVwxMmuKNW--xogB4ccAqRci6iUTcggflZUcMEPcZVwmzB"
"dgfhhp3Z+syR9s2hWpmvs6Bg4ACATyKg--y8JzNW3gAzalLjZEWfmSF1sJS0bDB4Q4LZOx8gsJ8jqSgutelUJiAMUL6Igvbg6KDwA8a71N7RHXsHRKAwPv4ZwDGQch+oOVJYzECmzSgmCUoWY4NoAY"
"oVF39kooP7NQda2RCOwW6OLxmHUg3H2ELHdfEhdUaAuHrYKHEFMnw0CB1Wi-8aBiQuOlpgiiGEpOxLvsnGwZvxKon83pIO+5xJIKliyroFAAQfab0h2zRqQ2QtzBEqaEeYobN3B27R8fyWg2L+qJuX"
"dLI7MKeZVoN+SJHLkM118zToEAarEtcM13ty-J91q4C7-604mqmAYP2vqWENhi0k6cGVKBZL2YtwIJDd6Zv6YAnd30Ci6lX6igNxX6MtNsfDdMstsv5Tl8SzNP1HGwApTrRHgV+cIU36jLmd6TYjBj"
"RVqRsR58rkl4O9LLSf5N-zmYIjkVZKKFxG11bb0eMPSYaiPf1Pyf9OAZs5rBK5RtGHsalaGGJQPnw6KEEp6tue7kJbCsTRDVGRTrJXE0dpLjIxgFLKR6KIpnDwIHhgH1uSx737cIavmZEeoyspExgx"
"DZQhPEnhQ1yZQLGZ15zShQaeT0daFaWFqC6uLirUUrBjzr2LgU65OgFUY6tMhjUTjEaLTg+EM0D7LgZPthCB4woTckKUKqgtKwhixEoDmHhw0MeEmW8LGwBGxJ4x8o-9KcckBizwYqFzJEHCWinKHI"
"sXoQm-GDQwfawerbqAfTB2rWhneQVrQeijvlv+O7kvBIbgnRYUz+nGYdkJGbAikVeEYBqBrAfINDA460H+liItaSSjGwnEM4V769bRQzlHpbBAWLrGDFcWTWATQxYXDAMsoxN1mo1dFLpv+Z7uz49M"
"8qbE+YQhof63GaawRmWQZC0VtMKUQQxp3ITwQIcVjFMt--6bSRJ2ABHIQxkA1nhAaM9RYE-RoodAioT83ZjTyz9+7JQ+d-mqU5CF2ZIUVA+pgULJwXQaWs10oojNBx9jrUMRROH+FJVK0hOwdilUUS"
"aqKytq-1WGMrgiPi1enkEC7eyz9RjPnnF9J7YY1wdzkWGZRBOXi-UaJmLHrTEW4N1IFEiNCHY9R4vZV0jLmyxkzaGMtDBaakRZQoykcz9a3-IoHQzA-z0IQjlvGgYnPnQK+umFTFPAlm93DHjvhMUs"
"RCbCFMZ8sw--2efHC0xl02maL0f1qs2KNrdsPIHCnpVLA-cgCv2dwmQgycLiMzGHtHjcI1lIOYzEPctW5MixyDIOoQ72nHDR7YPWZYBUGGjKVAVliTSpI8SpNviKA6APDS2JNYyeNkhS+KNOEBYlIh"
"HbPBHkeWrRlW1QzGWBPRNGddzYEavIw0QOpSW9l151MKiEJF9OTIZwOwo27jGi1pmIekghZguaAU6YNUyr70cduUDhWjAkmKQU-gTySXLd+nvF9gf4D4Ro0dCliWfpJzGTlxKMZNqF8NkGotZbHsi8"
"MvzzkZDF7yChz4kE0PvWHQjxwyCNtFIVaDslW7IDScNBKzHRbpDKDjwh10AWpJkBcfBwwwAL+rNdpGFnDOeNwSnN4F2N3ABZCAxxcKXCxY4F-T3MPnkpKdFTRhu4FrRCIBDy9Rq1J4YXg0KWAiPNvU"
"wAmf4F1-+DJwrsrplkdpQwMSON0L-gHz953RpJh5B5eKs6UP54eEVTKsq2mjIlbIyLbRmSxJeRTQvwwgYMVELd0tkKAYdwESNcjDDCXkAGxN+W-kgqQaOCYt8IFKzix-ux7l51cGVj4LdwQgUagTjR"
"iyYu5GfNDKuBb0sWUGdCR3mOEDBJilzs2UFxLEuaQrYyAh62qJ49mmFp1E+54uCxP+34XKinORghwGSMk45SxaAeeCYBRAC0QVn2C1B9XkCYwYIS8MfqsTF-IxkAyhRmcS8y+Kz5WpnI6uBim17sAZ"
"pl3TnBH0SwmyAN5bP4kKbzMTQlZKQiDrgrhWPQ011IE0Y8pS4WPAgmUbA8ahmIZwJgYynJtm3yAuWPPzAF48n1MGwnsrnCMDkZxjPGVFOYAnFhwNNZlTasH0i8xwOvAurstRVQsCi9jycD7WIrJAAh"
"M7VNbpiwovwEaxVcfmK5HnjPnlMxkULUfdZvMwpLaTTvi2TRdAcEx5WoMRX0pcg5TVMaDcRbqKRwpUkgRSXInwik4VWS8cZaaQNjwaFp+Z7+JL0cKVgh-JOownMgOJwVhYuH7ptk-s+Gv0M2O5qZIT"
"DsBXvI+jxxCS46d+7OQAHJwqyHaDQXwx+lG4kXIYVwXjayvuScy7t1QV-hYWnLJbbTlSUyhqywYwknI0xmw4VuYbGjO3sk5aeQNwR02ymOAMDwlC1j4WkwtipXIQ0HPtYtg7Rjs41D-+tqEKsGlV2e"
"tMEKcIfw1Ad3rFZOjcOigaKfUcu7wCq0+6wZ-sYXdCRokny51F3d7JswA24Tg+FJSkALhhUGkXWxtuRaBDME8ObqlWL8G1DpRT0SkWI-oSvxoswaLhJb1dMO92U0qyFGrCFQozrmNJ2G6kl5w5KNCh"
"GAinROVKUCeZNwtXEWvzZKvfUJWTCoCYFaCUHPwAN7GYo0JXLyzUWECzaKae76euTB7C8oDsSdF-7FLyupk2WALq68RR-9cSkqtEC5H-GQLRoLbwSSGmRyO-bei4HSvYAwiHJzqyYh4CKLuFmlPJQr"
"pBr4Mq0AHKMRKxYZLxZ-itAyo6omkZwKIwrawCg-1Ha7zqqWv-B3seNGR01YkfFu8sW45sCwv+7l1pRqgmGviPxflUgRTAIwjsNHiZGmGx0BiNpBYy9vYplLRIkZhFwOA7ccXbi5iIAJkKhUEuArWb"
"FFqOOCyTBr-LxoiTSYYxnUKX810K01ItQRSIOYg0BxdOHKPoiFTQNBYYn51sjMmwZREOOLw0WJp2DqITYQXBmQ8HOjauwNG4bsh61GoH1iJo2W0S-Mk3VyhGEI2RS6FsdCTpWpOmaOCTIDo8AWnYdN"
"BmYGNf5OcERUAkXha3DlIKMdSpZPTjVabi4tHFSzOFoR6kGfQnc9TnEE5Ckg7K1zVeQuOpDNndk5ybE5egY8W6hqDKcHHsh7wupi9DC1RlHEpjiWC8PdlUuJGtvmELMwQoAiS02JRBUBVf0LW54ADr"
"+ejgxT9mzFsTLEEJCVmZX1r9uGDH4rA4z-zsSRN4CFDUZ6gh8zHJ22CmhhO0baEGFmCCLeB781OQmxgyZYcK+bwwaO9Ggn6dIsFlE4Q52hKBpPkjK4UvGQL1li4U2ZwMlQHwoB3xgEeXjNitWrJOFY"
"JFLOBEmKSjNjEOf-wT8kEGSqIWwh1yQacKbWlWcG4oAgELMp8HeQzZRDrTp0IaUScefiiQdWxxNHdCFoApEA0wD6gwaLEj9GedGmm40tUcb6HLxYCOSAVilpyIC4KJiCGN3Y0SFg158ZEyXiSDNyDo"
"4SDgaFtiYYiWBRBZA0C0oJqE4qTRYl0IgvlYCVjTCeQgBBQISEzpCqm3bLZvxY4SW-9q1Z4FldC824TpBmwIYGPdr0WOHHW04rCiooWbWNSKpv82aLqUJJzcVpVOuk7BLQF3V1GQfgZkiBflTUOAA7"
"pChjwaYNVBjV+igCJ-Gx1aepw0S5Ts0xck7aSACLj4xCbWh0P--jqU-egECZQuwrO+uBIuJen96QcZBMZFAMXUnTGZaj4ysMAa9+-I1JEvpKk0GI1JIA6mb3Gwz6PgK6BlmatmiNnIIuDjAcBoQdcA"
"I+UUsWZkMIVxbWDEuO7r8WdVAcx7ZTm-Ripo3NLTY5dgCl72a+XapVu7ozuohwZ79H--2Rz-Hp8aGrosh--91f-Rv-8nWUFI--jyp9SfK3oP3TDy2SZNhYs7CCgCAfOM2YUQTFk0aZxv-1crPmSXpO"
"gvqGYf5beV60n19y5RCHgmvtwmH6JMEEX9Nf-8ajeBimUq8nl6XRKsg7p-XVkQrWHK0duL0Wsxd4SqbrlrikFXb-gqfAzIuM9XdCxtr3mNVCrRZcsZc1fQwp++cTwcT-tcJH0BsX4tT-40CoPjs+mF"
"vR8DKh6g7tmDN46TDVHm5URik8iBJBJvojwRkcH438-+X6EivOro4ZENpUFHW7ZkBpi7szG1mBjBP+dYpMQYMri7nPLoiRgHKtanzERPaXoKMJBxI9RbNmqbwcVoo-g0JA52pc6z+XKU4ZUkX1FAJV"
"k1nMCiQaKUJfsYK-MwVYBDbEsLI5G6PYZXScFIn5MbhV72NKhEi+WTw2L--isQJQEjr1YaOva+qgcgONPy5OncHnBdFWgYGZjFKlaSVAYNeWEGmETH8KVniy8EvkFsO6msAJsNGlEcu6-9IpUtXGqF"
"XVDiWYBPHDkUeAtUdOOMZyH2WPlsoonIKT2QUV1IkTdCFZorB+Kz9DWGEDdW2GSZRpBgtEVLnONChXdDR8AdGwTanb0dFQQ9hCZig6uHY+6lTGH+YRRUQfJEmf-9qHgQEHNT6NqAXj2qf1aXXMIIZG"
"SxU0ngKal2asqHlw7lgaiZuQMih27IPaEUgdgAUTJBBP1s9QkgwwDGIwv-gpvrRcQNJknR0DDdCrdnQgiuEwfl5OuV5Mkol9QhjAQplByUtrQaNA-JwoymGf62THC6sZwcUQROERE7swg5cUBwlLUq"
"LhsFfFTnRwZ+knB-RpkrEwYRRsmLhMgZVmQ8nWfuI4ukpy9bGJQcJIKTKuozj9ZUH10i4hQz8bCrmRBNQEgtGXuIdzfqJUKcdu8Arg5ricmzT7QxSSooCnBQ5aGRiUzRdR7da0XgFxmFSwXJnvjwQS"
"DJgr46M8WuLhk7kDapF2hVIYJRDi4mbUyWgF4lip+CWzw1CJRhJYnpHQVExlf-X1ihHDwpigY-X0zcQSQHwotKfDRLYi2ZwUIwAmJhSRiXp4aFicytIuDpoePgy0GHmMXRy9M3yJdlN8SpizRCIwYo"
"GlW3qJYPdSFSO6cq7k5AH0ssCjOdZNBMGGqatNEFwQ0Ro8WhkYqRwYlICQKwJNy6PoxJ6HDqY5CrExQtjvwKAXtxTOGTD2pGFFKXwGmWHu1BrmF05Y-3f4eFPGa2LZCisB3ciLMt0JYEY0Y4vUhZJQ"
"KKokCe5ZrLhCvWUbF2t-tpAzcDwkik8+vQzY6Jsd7cvrfpatZu1qhZWtOG9nlUciRjb5cWKROBQ2rcazyf+RjIY4UtWdb-9-mExf+2NB+2qfRFh4FXVY8O9ob-w8TaXy4QDHgasSzESpiGwszGDj2u"
"OBAkP5voBZe-d4rkYTZfJ4pWvKLNtsCoc8dDgk4nJOl-X+v0noNE2Dg4VguLyxIu+UNgb-p1aQtGDp7N158bFjKgOYOCyLxRbvfpfaHNLi1oObgp7ZWzED519P7L8SR8j-qbO3---BIlmXz8vo19z+"
"zLwL-iP+Q6iuhhtIvZslKdCh9+uuXOIRxW5GOL92W3Ld3dI9j6aMFnJ8drqy5XgtxtIP-RBvo9PI6wfuuS4VV5bJXrw4hNLCB1He7T6kTBt4qWRH-9-WvjHwoDXNLTJdpWdZCDW2pJkKqrh1bnVPyZ"
"p7Z0dcw2MDhmXsfv-q6WTdyWuL4M3TxjYl9yJh1eGI0LZlZfwvXV4qnIQjuS+hVqDFU8Edeta7xDqUPgml0Ofmx8J4A7LsxxZNGj+pxUurvR0hp2vf+KDUghpyFRcm63k55T3+vyJ5-4N+FlGiC-h-"
"-8W6ETj28oX5HN-j6s2DHLwDYv2T6M1nSRjBUu0--8uioZsIfDvziJX7M7FujOlTaZlsizyjcXHk1O6Krm5HN1LpuzY6Q3u7d+5KyKdjdrxucRfWJn1dEAJvHcy8Xa1--V4XBl5qhXDMYBeyYuDUN6"
"+x8jJokB-HqkZ7C9eld+To1bfoNbEZMydlrD19sJBOPBwa-kxBo8T2-NKx72VCSguod2S2qNA+7H8f16G0YhRw+Dq1s5ENrdXdziI2foxcDIXNCwZ8CCTZ+b76S45oAYkXzvH+P2o4vyO-Ga59eHzQ"
"fLNa4Hh-iWYqFP+l-rVeH-+LFtjb6SkkS1-oyM2zKJ6G+Tm--+bVZB7lifzntDb8nbUcqtg5P7hdJDxeiHf-JrkQbgmRDn2x8br3kZYTFxzlrUUeTe3pP03ov6ROqEAJx-RqLysC5RN4rUpYbPrrSs"
"X-4PW3YlGefCu5RvZ7vC1+crOrHG1pYQmDBhLB04YueWwc8ngG5Y0ru5c3qbMfsiX4+rpxBMCXOeM3eHjSFldi3m9m2fMQa8Hj-DgVKiymrHGp4mp-OQBvVSfBkeD17cvQpBK0qKIs8mD+9Z9+f4HR"
"gNVvlieLWhSbmCfyH+HPg7O3fOFvQFvs3awpFeX2foq0H+TixEvxv-V-us4t0GHJXNi8i3Hi9LErObHaq92KxkTbz0+FarCUiOOvxRciufwQWpc0DMq5nT0qJ1hs4rpmLW7jI4HtQi8kOKBFhcIdpj"
"5Qx--AwTHDgnR5SBhz2KR-M1QtKXKP5sEdRF86PMwh9S6PnS-UpwCdHKnDLki9ENQwgu1CACp5MPSq5afBjAEq7h5lU2-6qLISrcdMzAoCEHMTEmnShCA6ld0fRoKInNUsK-j30VFhN27PgzgV1Tt0"
"ckiVmKWTdtjKMShwKEIoCjiRdXylqkDSMBgCaQuAsRuDJXKIBED-XX7OJF1hdmMjWpENHo2IuFluhEAlIpTUJTYr-3pdiNgqAuWMygevv1+vNcu2-9BrYG7JreLJorKpMR69G2Poae45pnHA2NWBkt"
"9vQ4HzfwQlydvWM5LuX8PSizJnE8i381TCNCg8WYq--7ve1VksRpY29V4vhyApU28tcrhYttWGTgT2csXTVuqyplPEDpmEq5fD5XFxQInlz9GruITp61AqTzY24k-Dg-oc1eDUAQqRPmtG6jQ09U-r"
"4mZzlX9+CBzTrl2GXhXN96Ri59LF7i53FPG5FsCcjzY-BjcCuBiR5hjd0aKUfam0vHR889yofDV+GrHVO6uPuZc-M-Tv8OL2gJBpmqRiNO5ElwLzKQnTdXNtWt6vv53CcIGuy--8s+jCy6KWTVXZ2c"
"1ulwzCWGBL2Dm3czKgfbBqjseAfagpO+NJUkbfeP5LGBYbl6e7nV--noPjjCQZzImHE-6uP041NXCWHAoRXeHZpDx7MTBkTbSf+l1Y4T6ToqfN6k-BeY4ot2fc1nuOTD06vn5ENhXSojeSD6dw4UBD"
"p6KdYyd0VcGfyt61J+WpNNbiwMPNZxJ0N-6M2LhX68dP2RHRyocBVt-rxsOWRSJevyMM2SZBuAY2X9AAXeS0K9f5bmW+R5dti3DrfmvCHojf3LqkFxNM9Z0uLfMN6rjS65UWkwk586X9CWMKQsPswT"
"TzcKFbjZWygQ1V9mfJu2WFWM5Ht6ioD6cPDmQkoGD0cukZGTclGOjcGpjJRaDkyslJ-jarDl2rwICRng-MwdQpyNOvTVETlZSBHu0MYuelvCysIUv2AST2wBSKDYVrY0nh4OgOZOJZ1vh4p9Qhwk2V"
"pY6qZMGCVDw5FgSWIo2ijIBGujkw8GvZyUMmItXf7ME7Ux1KBGsHC4ANgS7CDBxeUNtRFNKiwWSmyur-GkpRbhg45w1XjYt4ZZUOUr-x+VVuhGMSkf-1P7VWoU5FOiZmB3hzkAJUL5KRUaeGh0Z2KO"
"nKwGSC4UY2NDLi9OJjBDDvzIqRbZfNh1zMovCpRSYFTqn4F++hPy5R3NvZDAEM2cM+gKlA5VMFhLgbRSBIIzW9LBBJ1Lh6SOxP1vUV4CvbEvo0J0vBSMATBuqBYqpXUYOW1JYCPOcaHUDIN+uLqk4U"
"mqUTZ+FkK9WWVJatbRlA0crClYGHgSE0JOHoEPw47JkCTKzpNCoARRvFCw3CzbSOtiZk0vNDyL6riyp5YxgVcOZFnc6pbYv19jdCng+Il1E6EWD2PMcXRhJeBAXKwOiDSx+X4kI1BCTEal5F7CBT8O"
"PWsYjdjv+zQo4WUO0J4i4oTstYBYwNUL-SxK28JidimXOuZ+jfOxxp+fgiYLLN2qXOjzI3rifmZtCvkWYoGJ5ETwz8NjirtM4eTXeAA1me0LdWuSJ7eSDaJ-+H6iKPFEL-g1Xz5PZqy+tHZzMC3h6D"
"s-FfmMHxReWm0-uP4PkFeeFMLsg9LT29Anp+3Rr91YmialqrY8iswlkX4fdx6MyBkOfp56PxeA0Vj7uTN1sI8lCDNnipLcuWLWVXgztcsbF2aMbVii6QBTbnBw-m-wRDAham2ll9OrPEu0j+4GD8tU"
"SNxsG3-p---4ABWOfkPfFZwBAY36sMt+GVwqLmjAf5aPEudHczK3L-BVWjoGvV49xCJ-kwsPDCfnBvYIqLosFbhhLINqyJlsmrZFzMIL8GR6P+VBFGbErydYeJCqnX93Oyr1fFyRO1k-+-6Cp6jR98"
"uDJzcW42iKMFNLelLuw10MESLKHAxafJis81SmVAgzfizM3LAhbvm3a+gN8WLCHJg69KNBnyof0PNh13JAFsbpnZO4oXXHo4+pqa0zBGd-FXn2Orxz8TIy4gddU5N2Xv3fVWxrKa8bNj+ThcLPcqX8"
"CXy90D4a02klysBr28XhoDkQf-l-8-THM18eizg8L+f2cl3CNir1J8fEko5V8eHA6z--n7q482MCqRzWAP+2SNj5+aaHDLNRq5tXH2a6vDI+8Oh4eZiw-dyOVk-bBkrvmqxCrcuZXYkWvjA75GtGvk"
"8EfUi--BzOS+3aK5eK8G7k2+Xwl-8PMuYPVQg-Dy7OZox6MerFg78P8yPeIPnFQ67fgc+OAXs8WyfSYerhRdlnPpQkiH9ET4MWfIWZjgd0Hz8iIHuxsvb1NRUtPmz3UhMLs1ZuMFJtxacGoK5He5oh"
"tZ8eNy5d30XoT7U6WkBL4KbqsnIr8TLM+eXgVjq8v-1-dnor9Gjp03an+O0PBQDdulU5knDb3PHbnQGHeiAuvBsR9HVbrRNudQqsT48iFdEy67beZXBtDePderezEq1cHYyCvqy5Z7s7NBPum8aCU5"
"1ZUu-CckBq+DOxp--ybldPg98Ndtzls6fIIwHaMDn09BqHPlqyMcyvOwfveL4AZO3ySsN0F8b5OtqkKNH6svtpRKU1QtcOjAXiAb0n+du1abTx-Hxv07HwdhQ734UHF0NjIOt776EtHp+vo08zhYtb"
"TuySePGmv6clnMyQZBmfR7IuARQ4DshfJlk+raDJK73J73yV4Rlxdvt304pHXqiX7dT9OTfmyZNCjD7ei1w8PrIJRXuQnlzWbklxmvDuKRRibco91y3Ho0ROx7N2ps3d6xx1KMsSBgTJLdLu46uCcG"
"uAtCvcGzOnFs3BVpNXSY6jIvNq7DP9XOWP3L4qAORAMSJXVgXLmtD4VXicoZYniByZ097DX513y585v82N8hNywsapDm3chwU+fyqqrCIYWqlDjsmhiTFaAWgwcgT4Hg6-XpDxMrM4OsSUCe0myHOp"
"ElIgORrQrNBCq5fQj1kIK8zm8XOvA00Jnq8ZHsjoN88jdDJ00xKPtFJuDgpyE-703hQZ+qowGhIq3NlGif-Qt0KwbCueqUkEXFj+2X3AfDM0MLLDhwnCQh3KY6Bfzssw1srLnDrW2eDxzdDADzl6nD"
"QKudViXWTTHGId2OfTUVGwPR4QSy4NSNJO1cC3jVJSEjYZt-nchK164RimL2rwoUh+LVWIyl-+XSqD6Kdm-JzTbmZMvTK0NMCmSca6JJxsnqpu0e9VLt164kpRAhoje1yJ6KVReBd4uutv-RvR5kyW"
"26AciP2BczxKFZHDTGbm+PRFoISJ4uah78bgghPHnyc-NisDAyI9gSYpMHnyrg2QQmGYd8weqVk0kZYFpGBoJESUBA2RIRi5yScS1zrPzoUKLzk7RiwK2kB7lfgjbmA49jNLYtGygVB9PJMRYU4HQD"
"aA5Zh269VAQS52q6-BePqoip7Yv-XzZjQsm2j5lTNR3w28l2E1OxhyoUsnb6EM7vnkuHDGFojgcKPvJw20JcVAksc0LUpud1wYT87Z+FBf8reXc+rpJeI11l-ieyDQ1ic0nKyVuwgWt4yah-6eXCRF"
"bum93wUNgwIl3HT9pkcTwkF4OFCy8Jo9YoyMzFihLu0M6BmhwM+z7cHHTKLsczUwMlOcowpNSjjJD8WGX0nhRzk5OQIbAgUdo6e3cnr8DWy-8X1MLm3n8jGibQAp3rDMX35HLKFhUSnA9bX2kqnxSW"
"P-4kngFn+GxmFT-9OC1oSzP28PP0FvyYcZkHCfb0gGeydDfjqN5XTsfk5GcaZkjQNWnmnAWRAhXpsmyLkLESLRu3KaBBPsuPQyizuUj+bl6i6Da8RLy0rdFA7t+ZZM2S47RMasbGUxtbCq4w7+J-5N"
"m-WNmSJiMHjPr2whsOPiERBzBI0as68bj2vMwMUdSrydvRiKUUmt4nQ4KHkyEhB8q5wrJG0iRCBjB6E0mJC1kPEcWZhTC4AbjJWYkZA6whRROtbQFERalDcOVr3m9jT64wrJBIs62hVKMfNm4myZwa"
"lNBxunDgmrFRoyDFHBjG4QCs1dgbEfhz4FVHLzv-1-rW40hhYuMJki3Jx5U+rEGI9R1LwKEC1lGONlI5fqTrOwDYLHob7ZnPSkAESSd068jrVaCBGhHUvV4zIpBYR0dpk5HHxU0G0bBWLxHERpQbBg"
"5oQCoguQNr7BQgcp40c6E-U--K6k7bwlRauyEa6-Tw0OhJzrmQG3yJajhVDo27Nu38+glWByXjCi80Ew4HTrcmzSCaHOyq9Akllpk7ShKVlBAgwoWHp3Ysk+JXL2PjRVcaUAZFDKx0sQLs3oteSWxj"
"dqRPJDNGTQhoZ69V0uBPA7hi0YFAZzByuoP0eSlakQjGhF4I2QBUmzV52BkzGYKNc3-KkVxy9Kin8Cy8eBVkYAnOtwsUbMiyNIAhLQ9CP+PKLgyJkiqj-+QAfPHyd9mbKqvWcjff35sSz6HnR8nHKe"
"82lRt-k8DUE-Lh4d59Mp-8HTevK0uUgMXD1K3pQz83a5gX-zf--z-FyRhcvh8UUORBDS4x27nEgey0XNst6RMHBVr8nNTiv4-ks6sAjfGzZHXp99t3r3a8Y-YqrG4uLpwO8kRwHwf8XNavUpWLuya2"
"ZoCcL6KauXla33L2Lk6fk0xGvRvnyira4VkCfNwYvvW9+D4GSnGqezr9eFFMP5PLbCx+iFikPxNHtE-U-pqAtS46vN5ppYtXTnU07X7s1A+g34lWh59omzH4lZpuY9p80pZtBu0-NaoHQZyuD6NPju"
"SgBq8W7ZhP4c745XPh2GM6zn8XGvT-xwtOHmJNzBl4HSUW2v6ajfgoTB2ydMHpR--kiarL5RHi48A1j-ZBm5ifR1HcPwPYDr5PGjQGbfBlsBFr0KeshJkXMOjh9bpimLI9OfhoUPTZuF8MrF5mtafx"
"i83k2Qcpp-izcNvn86NIz3+-o7Gl0XPl9ufWcg5m-bRacLoi19NZHEpyfluh+VHDOiNcn2W9A5lpuZjM7Y3T2JcgjkV535Yp1XUo4v-yfDShP92GDfwfA-TGnEgyfDt5Wf74s2n7mRq9JKUj4slteW"
"ZG38JVWwThR6GxnES4JFFBWph1YZpm94wOUqsKw42Ooa3KzlMD19vKmosPdxNnNsCxkpBahI3haaGhi0XWhqoH8ziEqmifjQUHdRZ4vFMw4YaRmS5hc3F2aqIKQIlEVjNLKjVaexAW7kRJl4GkybMq"
"iM5V7j5gvLR5pQBo6+weDCDwsMz4RigaHEpinUiowXPbNkfq5CyfEBIcGzqQzbQwoCCPRdNg+zIwzGmMqL1Kvip8iMgPhdHizAWChLJOwJz+lRi6SEKAq4BQb8vDJMcfXsWZrLlo1vXFUtByOTvxNI"
"ionIe7USNe9no+lBRkVo+LAszZFWQlKNdJHZBRQg3ZVsxoRi9yden4lCwyYA8SVdvVP6HH2k8Z2oB+BUpALRObFWkeYQf-424f1oY9NFWdWahhv2svOoxJIWLKlBBn+PKHWC-UjLAEBbMVsCVIHEMC"
"-eyidSfaTJsQdLDAg3-7G2Fw4Q1Nr41K+af-+vFk0sepz7AMRxbSBU8SxVuCgeHlZ2dhpp+gyICPnYaaBi8mDcjQ0S8vcaTVFjKK7hy9pNjj5HDuQJydpRL1CMlYiFQ3pxmQGDakLPpJF8Dll67p06"
"IA6ex--86jdoxGpcjncPPa0EAHiRV63ik5cbUj4irDhREg7wJ9hcKQ0cfYNq7IIxzV26s+OL6TKAheFSjsoqAOx7FBZAMFD1pbMONGr5viwS-gPqePh9OffygD-ToMAsIRHoBEcEI4k6Wt-ndRzY9B"
"l+6DEQNjX9WChW8rI4L+dR134u9kwAx5-s3RFKh-fRQbdZnGmkPv9EBlBUuY51DXOhoI11dEJvmqQ7lZkUw1xtmqmX2Zr4fdFMno9jkyJWexxIXFU8i8rEl7MNdTT5MqAP15UIAxbfS+dLV0rqBIDx"
"f72sQlak3Qw+5a1DCiRMWmRhFakFoLxnImMEPjOvO4hEShTfCAaXrVESz6ZjxrfYx9MIHEfJQsA3NRNwabLs9IjpJ+wOtDLtaA1oqCtP8L+NFPJsKHmIKrqBOo7nBmjzsFvoU5G10GcX6GxfwwMrle"
"Icir5FfCcfYmsLRQB3l+Rjr32IGNnaCd91pQn3uk7bl6FFG0UZzUyZLyE-pqo3HS8Sw8gl3DPmIQalCa-d2G7lYm34zSGxtLJD9vUxQhXviDX3cyrTH7EO4Vyf7+fgV9qCit7hgnKb9rqFWv1d6t4w"
"dl6AFdRHHiJwSSC1lULm93FA+Bu3kVKNtL6NPgGb3ObXnF0W9rwZuImojkz2Ener3nr+yiQfjf8HgetwNEBvJ9N401OgKCLxPmsWbBvCQ+Oj---SRvyvc2PkWDF54HPPQRQ8UiDdCwR-Yj9Du2gVdB"
"H-4Mhpn1BYaeaa3XaaPkN3vTbn+uxEd8SndhFHv4SeOQYuFZJP5-ikAp-jz4APP4M9PAUiS-9DY-nFY70V9zbn-J79I1-c-XlTmA+5k5Hr7yDjfw0JlRKUcUznEcbJgwtU99LBh1eyNJjywzPxceiU"
"VThZ-FrSWR8HEfhxsvJ--NH6BwwaoqTqf8fKxNeRsdubmjuR8hpSCfkMCwFyILa1EAn60ZRMtqHBepuGoj+4gFEGhgtzuV0X059oEy3exxasDYwtgxVbk-gquA0m47HH9HWcyf2yYHZQT8dKIYv9rG"
"9GaQFbf-D+TiSUhm4QAkCV3yOW-uy7oFPYDXWMHZ4R-v8jYd+ZdEeRwblRY1IUppj4LEJ-RRYrLFBCC9kfs3s2mEolr7EdORaZnJkEvgm1zU1+A81TXEqJwWoUKaj5TVn6VcvMHIoOyHOoyH6pGZ4E"
"yjK+z7u2D3hpoBEwUlRZPLC7HkrRBjjqiiFMWjcBjCuoMjD6PcVKK67CGpom-0RrnQOhg3i72zX1zjLEUJpSlrbkigCmajLyuPb36ezhMM8PCgE6eQcItHB9vh6UECUEzoKiw0Zp68wARmqQERCMXp"
"MbSRlgiKTbIK-tJ8B6mZ4q1jbcDqgYboU78XL2KYQ0cG1ifGjD1N7jpSrFAVjpKbS1afC5VXUfbDWPnpsPHPgsPbwHPWMHMxOKwzFcGhJbBawU+Pjfy+AXMhU5eeN6PhXnR7OJyE0QLJwkHEdP-tzM"
"5QvJPq51bqfEp4bLroSEL2RJ3GbP-l9xbzMAbRpVydULy6-lZtTrJT8FF43-8PEeKwf-wMuexFn+DMQHOeHDVEsw-D6yCaiIdkLUYIoDvabfgn-Guos43C8Fd+wsnUPO4QJVIIj-Nw+5gI2iqUEf1p"
"4iQN00yUk8rzNzq-wKtyM6cS-2n5zDkdTjFykqBrISsGTmjQyzxc8o-6t-7ujjoiLgSrha-ZEo0-SYHDEpQfrn+WWiYDI+L8dMt3JY49-yabSn1wPTgN3MQ-2eOnfDhwUkIlY--7fi6GCE4EWwK3d5"
"7n6HZr4KZnhMVx4KrNS-9fqWn5EJOkVT1uG1U0ryMDgh8SLaDJknD5BApQGHWbJqyPYa51Vp36okMipf5FB-wvEQGBs+BXLke4ENSJJt-j81VJtof-N52c6q3yj3t04T73PfJf8Wbh-i6+QrFcdU9Y"
"v8w2+1mMarkvR6PL3vAwUKRIhNy-qOHhsvjrMBGNklrgY-y-H3+mYavr3YxsVhMWPPZvnq+IpV9xT-3Ia55dioYPP6Xh0EQooDm8JxGv4m-beJjMK0KYfc+jkMzm0Mtui2O9ysiddyAJhaVQp94WnU"
"C+I1+vq5GJt32T5P448inOLz4nSuFH+BBwKBE8aMEdn30bLlzuFP1SN2T+RnA5Im1vuhru5hnkMlIaMn0mMo73uSjatRWRNyiqKaIu1cpChANO9aBTMeoJZ5dzJSHLoDSwrzguHqKI1h2eLANZPYVH"
"6kNQSfWlBD3EtMlYpKySvoH-p4vTEQv4kbEbxSgHPjs-MGyAe0Yx186eUq--zbtNvcOOTh3a+QWNYf0YLR0kHySqE9DFpF8i6Gw0vN4ZJ2Z-AKbFHZyuFL+Mvp1nBGUGb-sgA3k-BQ0PE2iZzbCYL-"
"R8mtgvJNJr+XGeV0oJZMuRLpuD7YOLg7QjKGJbGXw-HU6gB0-X9Fn-P1kMq5z60abjJQvzUl2YMP-xbLS-6HBoMBUbrO-a-s1K47-6G3hMX2o-5GCaPhy6czVotO4VRU0H4VqNRGTuk8y3k9Amw3yM"
"niquLzdGYg03W+Ev1Ai0L4OBKfi3BbIJSAcsjtB0HwPBPufZd34CxuhUNAQV9JFMEGrllNkFLTBONdwO4m0WNHfh8N95-Gp3kOVt0y0nP+Knc9Hebqv5NasmzOxg-sZr7FnnW1jYvj-KGx7EQ8cIn6"
"GLB9HsfMvDuPQg3A5g-Wg7+F61dhUQcn+nlvFy8KnkJjwM3l9JaIQ4puWNd+iQf9ySgYqG4dvUno+zFwmvB0HyfOCIQjiIN8EK8-lYaEXgsD7ejjGORQeWmdcvRx2p0ff7uqmNa2BBzwlpjqnA89-H"
"oTBSfR5NvyHd+VwMaR2MhLQdNWgjhT-+tCH9DqJhLIzcg02cKFI0ZXG2V+CgqcgJPzKhUabmcl-8R+VXG1BHWOiRLzCabmOdNfVyONNCw+90TUl3-i+d4jTDgortoUgNqvhLX6EuPjKn8TNBcQ9Iou"
"5WXIaCOJIIiXID6bot3gnpSF9qH0jcsEcaHIUfApernRX+dNkM6NRwA6ng-To7-QPCyCKewNDxq+p42WY45EpgRSLzzoZZ7j6NeuhSBq8CV3s7uAWUAwtcspfPzMBg15GSrd7riNYIjpnOuXHxqO3a"
"as+ZzPy-zHQgdYEY8DvWU2cvATmMu6mQ-4URsuLrcUcdEzf-n--lbFGFyYgGXn2XoyHOmCgDBWeOCVHQ09RiuzyNJPMQEFwbZkjPRlabxRjPVZ8vMzX-AenMFaNbJ4InRcsHnFHd73iP9LNeATUtIR"
"4+SL4vqLdUaIf7uF+cf9FmsmtqJT-jp-+5eSQG9-qwkEczH3MJ43eMzFKkxmYasJafr-2--BdUwyNnqfmPuA8v8yq03bikOw5G4sSIQqmeKg0ljx2ME+-l7AU24W5s0OquCKqBiys24EN6X-l-jMq9"
"Fw-+RhFvXC25mP+9IYBOQqHhSC-x4xh8fJeN7GbrCdDNtI9f0S4ECvy6C+Y4mb9TxyvxuFL2cB6OM5r7T7mW6Xx2XWpDvC6kpYoM4Rh-Ew+Onn31jn-7HhbnCKnp+ONq4L0Jj272sgb6fEyk8lDGa+"
"G+4h16Cvem2RKR9zAhMVVfmx8sIgcrD0knzhwTgMe5OA-VLPEDIVSG1NIUXkDH-oSSqbOgiu8wkoXt3QpQ8XK9VpcNzlci4AFlFXtH8b9qS-Ff+30EPTneAwAjrkt9N-rrTy-OQCbAZ-wvTT-bSFKf"
"RQIHfXhEBBnsxgoHGvP-P6kr-9T2vW+QhCva28jOVcKvVh+d6yvhfiau-z37HQG35ce6rvX-ucDvvg4FvSBWkR1MK4Hu0SwiuJunEDg0EcpTW-Hxl7--Sl9L4QucGbx4Jcj4HI2onGchBfhfRr-bCX"
"X7qfq20XWZLrNOYxoe6uMgnwvkNHQzRWHY8Uo4rD+f6FWK83NzynOFNpDYYr+9Q-j7iP-vw-doG6PBD3Hgx+2ZTAynMLR3vsb2nC0yppymO1URa9WeS-YjBsRIOKcDA-2fgk9n4iXJhucw8HyR8E89"
"uUolH8JRlUBD-FOfi5GGCB-wpYxoMhUsl1t6UOJy9mYxFWqf+w1547-x8JMi8KO0+Qmtcm7BJ1Tj8z8zi+OOzX-2vPu3-g5b2pF-6HGUpELNLxU7eyg7Bkg-P0CPOqdQo-48bDbx5wdLTjF2KRTWHD"
"4SGi4pp0Mh9OiCKoV+HfBWZxA1O9sjStWxH0niuuZmQ3aw-rCo7CCz3Nf8zhJ3jZ9VDxHFoRH9yez+fct7i8VW-7v0u90lZpXUVh72W9rJEgcERqsNQ-yLuXsjDBOB-O14QlweraynFWA5+my1Zfs-"
"Lmm96NCXWAoElZg4ONY-zBzJcrPZNSJhoCRSyH0fXCMbhi6K60+mj6gQKDfoxNYr46E9R06T9Be7aBTvCf4vAc9-hx-qyIqg2V68oeoAYy325Wvtb4iu4ipTTXPjGCLb5yoh-T4PBaVEJCpojtZsT-"
"W-jewfQ8XZ1KKrCHX4zt-nqt0IG0thmQr38jtUkBjvwtXL9IaqK7iKUiI7fdsuMnTPWTmnLfJ+1l7lbDGo5ME--rLnLAs0ME07bDfB6SNO+c1-ei8tBDJ6F-p-3G16Uf1fAsUZ5B-q46Bzc9ikmGg2"
"fTE8qGp6NP8CfGsfn2mOMt4G4UrzRSIosHm3WQ9MjYIQ55o0WglYUBLYCCmRnmaGqzQt38vjxda+CJ9Zi6vATaUFCBthJLeKilvVX+xrMPQguWPEctwNU5w0blCP0FWBrnnqE-26Lioxb+NkjG2hyW"
"rMnOvjpFyB09fBZbCNoh-aJTg+pJlCBIpJjBaJOYm8ZB9FGJvVu7+eBWgcklx+eC+VhUCGnF07mf49Oiq9vCswMR6S9ERPWaxfp4RsU0ilj4m1cLNQJuv9nBx1DLx1Pak4hkpDK6ajlHcI3aeL4P0m"
"2r4BNPzsdI71RsGl15PkX69Wu-9eOpwkD-udke9euSWBPIdr-1Pez8U5jSDHCwsd7vOxp821ktt5PuWCeCly1rOePVHAT7y7JMQisMeQeJ1MulYz+pQ5RVHOCS3H2KJpyE1GszIKKWQBWJ5kTI+YM7"
"-nk9w5NZSibFDkNcwUhMNEWapxfw9bsKfflFH4OE-CfzoNWTXDN4CU+h7KnIltnqOby76FhcnufCvkaEjOQMY0V7A3dYcwKAOK42vIxP+T2yKFqT4uEFwSssc6+p07Z0oMcmnJcW5ystOP+xweT6Sg"
"VA7ql-+ZUbmZKWocPeAhj2lhnKNDGY5XxKaYf-yPXKAnQJAOivap4Y44LFxpxNe2nrptRJTARvofwZigPE5bfrKCGwVpQv+c-UyJkZTh-Nxdta+f8HrYHg5Wk6sgnJjSQ28zGfqiBpnyKpuUOTVuLD"
"2yp1jxPb1ttBdydyJ4MZB4L-1mo2pQxUxmiFh5okK4oUy4xbvVSdm930LOts3S46CTjTnJD2zgp6A5-5UFNSA38PBG+CYw1J5Qx8amBCz22lnGctuGFzMpixwezCZobLoluEDKfWwF+jTf5I82bwqu"
"DXqAn0ru-togcDklaefhZ-CmZ4Megi0K-Qfz4QPU9QZtbp8bHngYCvtUyLZBZzalQUy3PH+BGxGCJZBqOVyDeFRSSf9avyFiJUStb7yfnQuUsKbtVRvDV5+odZEUQ-bwEZ8m5U3EQmlfrf-azI4Vrx"
"+Ks8XLep1GNRpHUATJQ4-yqnJ0FF5vbJAEsqqWBUCqO2vdIJow5DF3vA+t1iTaJA0-zruQc7JBpdGAu2A+AjMGZNOITj+F8Qfiqfi2EGbxWGLmKADgPyI7IFmn+5qco5AG5H8DRdt-1cmVo22y4xCJ"
"5fYQ3uheL-icczzwV-lcLyUh-jYcbeUcksHDoO+yMkRWLlLe59eznaUwnSnRUkeEuW4NW-xrDDTS4he9to-7vNxj6V-z8EtCjEwTYTsx1lmEkpMNwg2TfdHRjomJbwyAUbNXzkR7bll6atHRkinDpK"
"JA9ypzQFxPkOH9BbI3Lnya0CeQe7HzRweu4jyje-7zgZ8URnUspGsR-o4tMrCqXTd45COjuk8iVexVRmS8mead1olzJkorFS4F4VfuBkVs32mNZjdz4SO-LJbxy+BzygQJjalrHsWmz4I2i1HXe8l+"
"9WNAyv3VFgDdZyAspnkeGf8TXcv9ngOC-Pi3IyenJqx6C3rmHZSTmKPD4g1H-9A3dSHyUtcSLHTCYNqb6bz5g-zMpitWJL1ILomWywJfFtCRCDiAM2KjQBkzB5Ba1p6+GOuv-239aIi47SyqrAWZJH"
"2JqGYjRbgjsFf-ixKWXctoBpa1uizupLTMSINIpFODvUw6fg63fVQl-F43+K-00XQK+XRQ6I5rkyzo4iu0zChofcNa+sgRTefYI0nu4ujSIWrabgGIzoNUGsfBe30CM8exb5v1KEuy1qGuQYykYDLW"
"68ZAHNyCgGu+Q2brgYWx0d6w1JTNMld4f5flJ3Z+FQ1dfTdjM9VGiIt2ZMIf6az9GBmP8vJ--KlvcEfcfZsuh6zOgmSyq-OuPGkAwjmFgNLDeL6mg7VM1-6d6m-60qa-Ielpokc3wMpL8IijNuRRdn"
"JnnJRx-8mJYmCuIZizz0-c0pU35m07Z3V55d1oc32m7Cx-fQkAUTxnvQmkaS8Ab+HwWvoUMNSuYltbjIFEjUnRVoikE3F-n91l7dNf8-osia2vgCyXe8tg40ev0KoEdAWElR+5DWMBHZrP-8fxJXzR"
"p6SMStyw93KYkk7UzAwJKto3eC8rT8l-EyxPB05JvD8Czd1JW2DwrWuUJQJ6EuFH0X+nlt7Ptxn0QGke0ZwQDqTEysm--Ey0Rm+0PRCQr8dm4t5GnrEACQ-mSRz36f4qb2wLEyHofu7D4j-VrMPYQF"
"xrpeSoew4X5yc8bHTVTiKkYJ0KKY3RDNJ3O0pL1s7nTGDX0spncz3--XzLnunwz-5djdhMzg1J11gf-3kPB42BR3TVOlw+XXhc5-6nuxZjy49djmJmN18mcygdVisIln+1HL8KneEMhE-+V2+p--Fi"
"7cvIDQUl-yL+BLeEhTMHgLIfNf9Lt+kONg0A9gXrYgot-XydRrl3ETOF6KbKo4JYpCl3n0vzevbjksya4mo4U421kLr6bpvQChEf4+Ec-L0xyiITHlCpC4XzNRO7AaIK+dFQXXII9sDOLwBvbCYsLh"
"MMXV599zwAUj7AUg6hXm0qsU3AT+JkckDu2I6vHGzrpb9FJ+KHDfvrJAZl97Hn8ZSvq4SftIL6edrRoxaRcxEsCEYDM186NTYWDhhZDNBFk9CPaAbH30dbkY+cpXxUAKIn+KHNFiqQgjsvMUNXDrKM"
"Ul0NnEZTMSUUZqzZzLJfJA8iLlNwlJaEl3YwCBQUOT++jxAYqoCYBwvCk8RrrUAiC3PJh3jVxqKg5RD5LoS79nitOA0j3OHHaiDFEADi8XRfXRTXcZN2pIrkmpfsddOV4Cnb8dNqi2a-OzYOICGAfH"
"SxxCZXLBEWj1Qzk6LhVJijN5ptkMjiIgQPncUAhadJQIIzAWiaTw5IN+4YLq8wZHmt2lgcC5r1wHe+KSuH5qEw0ZDWzSFaSRfvQ10ADgLPTC1hZJ+FvvbfzJBjWz0JiHoGX7yM6Qtm6zRyuIzK3ar0"
"E9-vXIJ27fhYraK4qdjI5Ks7i1iwFn-3NsYHQbMm0LhpkWAswEu8pClrbGSa--n+TZTGS-MsrdhaJjmgswmQh0pLxRnVMgsEA-yPgzps3ELFyvY-1kLRhOOGaxwVVfB-+0UA8t-+Tdy6Z7c1V5L-pI"
"p+ca8DhW0om1YqURrs0PmH972X9bBhn4oRbDaDvfY7+9UphstZjP58DbWxV11EH3VQUJ4Eq30q5sZi7WkpixFgyqeQ1UGg-5PGYq5baD-1ksJRokG2vkK64cDzTVP0HS6+6OpTy2pZanvZHCVY84hn"
"nIzMGvBQ--1qiEv4-8DVQ+wOzgmyU-wMpWt3Pw+CGI7qWX7-AUI-KtY3yAGVHyfjChqcHVZJX54wy7NSEHmwBzlTNfaIyQCSIyuVnVcO42cLOtYRudxmOQoS2ksIvQswoXDH2VPlRZqgJQ9+TAQYJc"
"lSg5C8A6oOWWwSmIio6JS-1OChzLSxH-DZVtf6iOxGzVU6ZyoKBVI1l-i5wZbmdEqPLU--5X-52dKJrNErBzch8DngSmQH1yErFMJlopFT3gxkoAiAyFpRg4I4-pBBpSKSBpvDReKWwGGFSMnHgozv"
"DH-Xu0sCWPbAAv8WdgdQA4ccvMygK4yoCKTxFzVJKiVTY5Kb-y8bniNS4EfZwk9-1oFTK1TDfFBG3wWC2RJXWoMTUA4+bR3BL8udPhh761HumcB3aRoScPSx8qd-C85EQM+zkXhEUTJkGo+tGwQhlV"
"pdVi4ednFx7-BkJHETQ4ySQhhuLLKLkfFQT9Vb34sRvz8lYICGanF8P-yFIby0yvk8iTEuq5-t7kkZcWHikN8aslrnWu6g8VGOHiBlLRyyPg+W52tTjJs7-gTbMT6nK4GHv6XET4wSCcpLF5Cb7lHM"
"HQ8DFM9ezVEvf+cZNoExaztHZHoXPtqitHA8pttGQ9BK74yATGYq72xwH2hvcq42jxEBBlLjn8ZjCqcGV8BElT0Z5CT+bJtx5f7VAU44Uyf4e-42ZQz67ypAAL4gLRO7YOoFb0ITp4l+QjL2o71Xv7"
"IB4IEYx5tk6sUXEAW8LoEpaqlDc2PkT+HYZgetY2MrJkMY2GN+Qy0r4UiBEV0WXWyLh1441ELx7SnVwk63LwDAHyh+Yqww3BhbA1-64xnplABanX2tbr4qAxW-tm5hSWGzkybQ-8StU7Ni4vjRTufz"
"uJua0Rh0r4ZgVnr2XED0kdllJvj6rPgc1YNjXQZ6ZmMw-biY6EuKWNNQVRUgRydN7j-9R5tWBKFfCo84ks8s0+FehC61MMj6pDa8Y51cyrg2Nrtzc1A6iM2bmiJ5zD4soi-4mf-8yIoA8p9e0zPIY9"
"gsxEZURMTnZVrpfokbDmuB0rzGLp+tAJmhUdzXiShueNVqgwuhI4JH4Ani082TI1Kqv7uUsjJx+3W5NEGIaf-W8YNZ572X+RPFfKFI6GozyY6ZLhjukeFIKr5eV49mcml86EXHaXuXhR3AjTh+Kjrr"
"83qKsRLaVLjKP-VxdkfK+LbRs2gDe7kmaCBYNhH3cCYkEwO5+hvyeQCMyeehV6L2pr86fQVMkgT0oAviA4h36j-6lQtilJ9j5Q0ZegDxz+DbnRbEIYliQWiDQCFiVLdgIlK8mQfSSEwtl08PnAvHkA"
"rA7qsBH4czFvk60GvJlaTyq6Klc4zm0xX7Wc4L-5Vafri6KYaqmOkN76Mcyw7D4YPD-+Ofkj1MrI01DcQljOOYBU8SFJ7RK2f-+ZZ0vgCl78rE7FsdPIyomh9ZXk1AqJMQZNrO+bWynYeZHtZyavk+"
"WZg4aZdgWQJlWKpBjBnqnYvV0QSQ6OPsyxIoEgFxOHsS4Ad9dJg2YExVtq73OEwJkdS+VOgopgyfgodBQBY1K366FmUhxUfFMxI760giQzqGMxZzny5rCBmBsnhIBNJ4s8y0cWMRKXNVl938TxMe+x"
"yechDAwnBKYG2YgjEzAYp88XIn-BF0OyH7U+jXo99yaNpl09BOxYgfx1jkViA8z-3oHYAAnyrrP8syXaOvCLWVOsN2OZLbYVqrcAkzxoinGJn6IPWAcy-vQ-JyhfaH4rk9Ch9aTBLki-8nPOfMs5SD"
"lytK3t5yRPb129GiIjw27DFt5QgoH9qULRE-CVsMYTNx2S9LlNr8y0UScuHfK2lMRLOY0-AZdw52KXkosvE3ZWIb-+tzWQcar+XER7VCQFwECREhRdno6F8Akv-XWP9XxK2qI86uRN6mG+ffvQ6Qxf"
"cc+VriuCJWxcYoAmg1fxrVewLIqECuIf5ur3ptfm3ecI3WoAxlC3GPriAm8OYYSQBlCR9W1p3xrgfZRrSfAbYujgEz8RaQDjgWFsdQOkOoaow535-Bfcf9L92bISUFkEYMly1LyyjSwV-N2RozwCWT"
"VeZeyTRrNwzMYpNFNJDStFzMHRqXJ7YDi9+vjYiHq4skSld5Z00GUnYRTLI4Ze3dbb6VZu89QgjFRMpn25XHmT2u4SAvWeVXQbExBQlB7nxJq5rlUw96p4SCcbCJAcknmSOUXSo6cQ0zKTFdDLwIS0"
"ZBDsaKQhI2YM6vtv1aQMXPowT--iv+S9fF8y-GkyelfApdPOB4Cys+mGfghVWgbCw89OEQMssmMHEiXpzSA3ZKqDx7H0v-qBfGsXLGJ1AsTYJidQ7t8RT5k67I0Lhi3BYlbZHkbkLwTUiMnv-8O1-9"
"KZ4C+L-Urn+qIsB+8bPSw42442AETmA+Qre5olYJnhf-+ozUqPTgc7xoUVHU6NbxhmA-8GlQhMGn4-8Wng-9AKICZYSiLSI+dSoiVfOQB5Ay90Eim3CL7Q9YyzAmv0+5V1xq-NifgS1yPCzD0KOhpQ"
"e0PHsSvVnFOKK-0EA0vYI9J-J-OU5xFsnkb0eUenYE9sgVmaFZ90O86HymAMBJP+X-+5rwwGnjDBCLhPX6QiTrlbrUBrwoxrAcoY52MoowsC+HahZnkdr-8gCpjASFLM5MsUm0ERFzCduHS-bBiiWd"
"fhzkUgMqV4sNpeNFLxX06DpRz9YeSBEhaFSl8oYBxb3GAS2RYfZ4zPf9OHdr8ROdQVIYXwhSuNqYItB0n61n5dfmnnk28CVWzEG+yEfbE3SZOuvK3SjoHg7yAPtXsHQIINeLVxZGLmGgqBxUzqoPsa"
"ls2z36vNJ8a4AJax2wVSLpENNgJqNVHbHpUMOhmpyQufq-8JBja7LMZwgN-62bpkoTVcaNmTh2tdRTP3DwvAPdHnw84ShxGGOGph5SHZHquBAjhYsz-9fCn13v9WhcyU+q0ZLg2r+ia+ZR2faMirfv"
"VTTqM0xjwOEpmQomEgYLBQYdLkJKBRERl5Qnc+9aqiKoOgbqI8xxCvYnUq1nDy4qzzZOIWpzQEsfm4QUyK-+vUWJqD+tlIHaN3Rs+x3OUrM+U9aUDaRUSu6PQExhdoFChIkeJvEemsEGbgm+6ToLlD"
"BGr14cBKUOIgRRGWCggSlLWzP-4kPWqCBljdWJ0EL5aqUhQckQmj5wm5YCNQRdpW59iDhCZUrKTwuKGJo8K7oCNQS-9V7OgkxiLFz91XiQa1823IXMxiUkAMs0yczpUduFPUAsRI-Y+Jgwpa7DQiRj"
"HfAvG70wmljdG9hI2Cg5xsxQKEiK7p2gkVjVSIzlXBmDXD592NiJAJngRG3gw0Bywq3oQzk4KwB6LvejP017yapKqcuDuNM3AIX07QkDTIeOEHP4MXqEsU2E-SzXQf+XGxeHZRXWSLXvdZiOKH0Nmj"
"6HCCtnukueNKUMX6LNwZUBPwOOwayuMKqRG9RG3KwVMsVM-JFfKrSwt6F3t1fDmsGvEXOBn5gga-53g7PcTDAnPRulq9LLxU1FRDg2vx7e1kXZF9IG-Mv5J3J57EI2HXgShMSaJTjSVrRMkPpCx3Xi"
"0KUPiSJ82TUCqdPGApwriyvLTMbVgLtH+jBBT3mQ4NTcjctf09ErnBtp+JbyjJY1f6cMwAM0dMRTSC5-eCAdGgq5kV-QwuSnJ+FQ0PplDydCiBBStLQ+vKjdgR4vDEU3-Owk485kQvdk-eER1CRtux"
"nDk7okaRwv+xPdV-1M6GthElgsXZTO4MeCxiDTCJXENMe1iY0kINCMRV0mAXAFs0RSJCjx8Xn9-O3PrEx-iVsToSIR67DRfcYcI+Yk8i8LtaPhUMtffd4m9hBlMTfKSpnTjHlWyT1UiYT6VJr5WLaT"
"BFNzZK-KHMYo1lQMNRZ0Y25qXJtf--8ABT9MOhFEh8Q-eqNXyZMcsYVFPWa8ljBEcnb6w7bgFTEyecyKfzpvzNPJk1lGsEoaiACrJS1rFBwO-ItQrkxhK3uoqMc1IeVGb5UGIl8zPpFkzGTrclyJw7"
"-vSkE8e2xgFvIHZgQQWMLacXIZMo4Nxq5lmsLqQyhjO--ChWUEH+pPVOwGpjKwlXgBkHZpZeKcDt0vwuqTim8aCJI4mEJPcWM-VmIPin9g+cWqm0rYs8SQxOzlF--gFbo7fg8eTr5A20n080hRhem1"
"apL20wrEvZKJsjIvAqVRrhH073sJHlSUAxx4dkYEZQyYVkQYAZYDYE5cRoQJjYNFcn3hwDYf-3KepnbskuLHwq8BEGfGnZKYF12T+Zz8G+R2IV6jn2H3pydN6wbIcgJyZgmJAgBnVJEBo45820fiGU"
"1HlDRxHma8jAgjKQcNKLMJIxII8RRh+RhBU8wS-xq2nnTzoVy-BLf-4C-hqYqJcLpATgjzZU0ZBiiqDxjVKiE-O1X0n-q341ZAIIg+ehc4gijG1gmR2qHUP-OE0SrwZcS+m244+3UwVGuJM5oFNwuF"
"n+7vC1bEs6eACmIVEeZhcC4FBIMi-LExNyFcaDuUcvfGih0xDkSt6FGHz4eWEVK2NMVr9K0cC4HgaaZOGCgfKT4rF1d4oCyVbKzoCyhWVc6LAYsSVzfQkriUVAEYtrKQ0wzk+W-6eTFhAjG3P3WV9-"
"5O5J8uSG1oQoMTMBddJQ+ILSCG1Cs9flCVOxjjxjZj2rs9gjwpPP8m9FXn-vrvjY4I1A--3GdB5igLz2hGbIztzEaOQx2tV2W7exgAiqF4mJ3J0Zyin-5FrlI6r+VqJ-eejGD5tdag5NcYIk02wlPi"
"sb5uMUGkuFnYR2LM0nn1SuKBZkgp5QBAcXJpNGZcAeViT744GUvFoO15GXoU8CQvZAiREOMxNqBeINjIL-5tUargZ1vGVSDjgkZ-yabAqQkRVpRbCOKxx4OTMIx0iStzbfAXJMPX7HpqkguFIq-kSd"
"iHWlgCSHUpCBtJ2b2eiKLEK-9---IzKQ7rxRlVTuPel8STwjFlDisSwyIYLTAZaESGYhujYKHWKI20OxFzGkFLf9fDzh+YOCFUPKgoBYUb9uzOj0BH-co8OpEgGe-EvxyshkLfSsgIrAEJjXVJtRBv"
"FcXnkoNhB-M4Tvv-Y7FzP20FPBSU71UjwUJAhwdjPYGJ0TmQVL3KBtO0gEWKNqtDYLj9FNt68hM2UIydzLudjEvQxJwYK3EncLhw2cb--2lOZeiHmS-YgrXGk2iQe1FzEmdSPwS+iNYvM15xXAhYZ4"
"2yOjtJlbmm0Pwgs5uXseODsI+vbmZxiWkCfgiwE3p3tjVrlVovfWgAKgOrSPTfFk0ALHk-6cnhNT7vV6NTg281VihHiT0AZHmzeWUOBPGgWQiXTByVsEkkLWk3JDZFZMYtUNQE4C-tcDdiY+JgAQZY"
"qWwUS54pLsy5czGzUGLNV4tgLIi6vCN4thEf-9Ch-+DMqrCL+jjm+oVvUzEBTg24cBNGCcNWctD6OwKkBeDpygM6HKj6+jwn-9dQiVvAN5D-5VW-SUZCPHs3P5oIYEQwYTap079cDI2544oZpvBBww"
"+w3z4uHPGpCFM71TbHJYc-y51WDEw0e5HPmQIlLmHLZXXFbhZ-8YEkItIcL7X5zKjCLZ4PJY4qDlUkMEakTaYoq6uXXBFYyV5fq2YsBDlngN6++HwyUzjBT7EA66Wxcwjkp2DnHSQHF9G1GEOt8ngm"
"KhDA1JeTAKghuCYTZCZlz7j7TIf7cEdAOpZEGTlziCYj+HIFSX+XHAXb-kIJQfghm15gJcDZZbT5olx8IL+3tPV--LkN0CDFdoHU0PVW3TGB6IVD5T4WTJD6wZk2pMsxTnP6Tx422ybSmErtQblzUX"
"s1gZKzg9jGOOjei0jpXIi5BnN3UeXk5-Wnn2W8PD0rOmZMTo8a+xYIkPCShqRSXcX-5CLauZKICi93-hqU8Ejkei25P717tA5q0RVM-NLZuIRi-LUEmzJ4diPYSkrk4YKIwFAmEieYatxJkQp604FF"
"efjwbFniYqjCIRShRCyKY7zhCbKn0rRta2yXZp5KGYPWZHDirpzUoZaRtyw2FvLlfTx4xMOI3xJrQDwVQZ4uajRYV0pg29PCX0KZlx+KN28ZMcyt-61tPOHf2o6T2Cp4aRgut--8JNVIDPrBspmsIS"
"HzhMYh4saASRZaHDysPdBa8sr6p26EvU7VHDSwydv84THDog6xR0tTbz4UdsUhoLV4K4gTsn4bFQci0oCOIbib2lPQnqACe5GT1GA--q5dKnXSBqaxjqDjiqhbRY380OykOlgG--t9NkUgYOEvuTSW"
"LYICUIXsIhwuhK0MDWSUGEqf+R1p1sC8KA0ieZkPTpJMTPYSebktO+wY64f0RcZRGZ-dmW-n7J8QNp4Jq0TxYa3iJ42CHr4NC6A+IjMaMgszhEHYlMRBMZoSy2ifQkAJMZPaEdJV55wPEiYQxT4UZZ"
"L4P-AsSUcn+5RUO0VwkNOlEos3MgjNWS2DigDwNwlBkVZVcLYpVovIptaLZ5ArDDD1mJthqE7AEsjgWT2lBzz9OLxM7WySSGZhl71a28QrNDfujj-PjjA9IpdRJ8zDSoVJ-sbMO3DRCmZKsjgVAOSL"
"WBV+VjCfrCFApNiotGgufHr5wHaYUcvPtTVGOWrDLxMkyZsJdSGOk--zv-GyINfPkhDGNivEhQy3dHsNpG2JURoIiAxAawLDkLv8ywkciWQJBYEBnLlRAkgc0Cn4iwbYGHfojQ0cMUEU7Kvp4fAsxa"
"YRwPJCZCFCMgY8wjdGXUo0m0UXnlwGrtm5I40+hpPov+FHgt6hangQO32CmyRM8YbN8BMY-DCRrLty9nHS6cmUGM4woeBAmhKbFNKfF7Io1z7UeUMJo2ZDz6PLxBoLVp5wwxTtTUpbf+JEb0SMiF4J"
"vIEIkTBOxNYgLgwT0hNpQ0ZME9DayU6WXJCuMDhib+IZFLCTnbOgeTrbceWzAY+zieXzqjOMnydS3InAHHQZHmO-ElErNTgw+G5v3f1N2pIlICdIBgIsKFts4foiEGPq2LTIp4JTqXEemh04qBWaoO"
"fL0r6DB4z-4J3Zly0EGxCk0EgC9BIvMkV1sMvDgZevHkaUXHFUsomg28WTQMCv-06eKXIfnZiXykGiZbkbtUCtitStRdkCMxPHyQEG1TzsgXnzpHkX5tKwxror2TJZAn317Hkwnt5+PeN8iSYO3N7e"
"xtXDDzF+UOozYDdQIA31WeXyJmCH0wlvgVcQYxQ6X1qGBYr3UyjFwkEVGEEqESdnFqqt5ZvTOywOtG5bM+RnQiJPyrSFBkyEgMgQv-9TFCUGhnzy5WPn-1--8nKhRedHlAMrXfBjiY+JbPgsrpVkWF"
"C0hSbjESQpl2bVqFQHW4QpEGYkmjarwCwSbSEF0zOgE1AxDygZKWYHVh27qWTpbyYO3MO3k87wJ4mmDTkALWB0x+MhaG+jRcQF+ZltF-5GLCiAbBYAmpeIRPilmeWIdcOW-9glWMMW5DnI2gKoHK2M"
"zZw4RXcPDxdHLk8AawrOBq4QIHXkEVCFqyxgQLQUfAVpmngHGy7Obg2hqCDI4WRGx5BACCy5YqOsZkG5hVshAJ0cHTWaG6LN8fGjsPDhyQIjKx9viGEGgto+UWDjL3gYtvIQFYcOFkwlppHZvhtavJ"
"LTLP-+dEj2XwtPepdPIkcCX0f-TxAsm6N0OQgGCGfGtJl3zZetnpJRgUMXOlbByxCwdbBi4mBhs3kCwk7rKVJjp5m4Rps8h1Zd2fHsp0bUS4uCZpSw8DB4U1FY5P-xqlsmn-lZyN01-CJOTPOxyJMu"
"iatEWMdXY7mUFHEPEmI1GpgZL+deRJg5iSonVH4Dq3OGMTbQaAr7eyQgA8spFAZeXlyicTxcYZfuRGCJGCOoeIVv-tZZdEQYCZb2SbwxBPvSQ-hT8ZbsQLxoNEDSrMmdgIE1N-+Ge2GBQg0Nmk0owk"
"fYEpUK5DR46JG1pFXCGyPAvx0wppFf43aoYIFlTK1lOx3tzRVbUCJQil5W2QhSc9OhicNJJIc2zMHuzUed8PBQ8GCHu-fhHjFkBQso+JPgZ4B87KvQsQksYFexrC0UF5cQdcKmUVC4eYeuhiR1-70A"
"cgickPkckr--5nHR-zstwH-t6-ViyDDIJXRGoO9MyuQhaHsP6OL6ZWiQUaEkVjVl2Mo2cxVyiYjMAoGxdP5uMOVdKr4dQ5-5RGEQRNhItjg0PRR-ETICXNTlVyujlxYlcWgpdiBDDlTQ4AOj2LmJpX"
"8CAhIwp5GlkJsYVCPd0RJvQZFwSbI4HApFkagpV5BYlj8PE5NbYHIyAGDYA5MSyF3tGIkYDxrPCoZDZ-FlcA9IwaSPKhv-wMqEeuA5aONOw8yhZKQnCditnK6QXoYGlP5JBrwXAlD4PCOTWF-6bTJq"
"uQSrgxYusMGeKC8GiIjeNIQJdFXiFLdGJkaxfGoFn-Mk-ctcNSI-n3wvbGFiT9OT4OyXFlcaQNCmXlEp2QcjGeXqc2nUrDcTrQ1tAO8+t3hd17+Nhm02owYBLK-unZ4pJDXNyGQxI48P4WsPQ86o6g"
"+gF8ByEVVsoAqeIlcWDzjaUAQGdVAZ12qhzox8yCxEYUn3D-GAVj7-NSM8PKBXuT+8xZw8mRNgDo2pkw0oGfwxmCqVEza4Q0yDKP-k9fPhzWrOHHMa49nGTo2msJK2TQB7oWCnTD08RXJZVTqWPmgm"
"ES5YNBB5vDq6nAhRCMUKHGhb8ac-LHv8OnGHTRYQKR3MI6jDuv5MAAaw5qHerolIrOKtGfH3A1ti4fLC7eAN-VyRr-8eBh5SSCiYcLExyOcM05o5I7Sif5x+KZNxAKWn8iT4wiRpnCh+OUdE9Im7Xl"
"xxxqxa6l5DI4cYPFlq9o2O2ueh6aVRsURy48ing2sAuIhV8oRty0VBCJ4i-OcO5fwUObZPniHX-4aZgGjIyBsQ7+TujgmKTxaloLj4SDDfQOJ02hmVJFoaRYU-Ev7yUUNVvZQJt4DklZcwiJeZSyJt"
"MWNyKrHoZIsoH0gScRiS+BONA10BYHIJz-EhcjkyEjTGgZYviXJGPg0cEAbAwwQMQSQuLgeFGkAgHh9UzJSXuaYix8PHHUMZMZi5OaKObCWOadxiCW-BkPqOFHjiCciyZyv8jZDwYJVBQjLltJA+qR"
"k4RTEiRCU5XlAEGeza4kHNPH70zX8G6HR8fOydoaRUpUqdK6WUjCZ5EGqoWDepHQz9inZBOHTFYJCsOXpiKKIzMJ8H4sYrMGzIZtEF4azX3qw1mBT5wCGh3A0Q2lVOZ1RMCa+ah8wgCgXPB7EvaHkg"
"4Xcmoyeol7vlP-ekQwni2+5AaTT8--a86-eCwtq6YKmxEhhspBi0Stq-Hs-IoBDMmsQmFsqShYCGehF4mSEjKD-7ChpUoSNE4B6qFhjop+6wSXUiH48qmfjiT1bZKSrYIXLw6KAkpv-s3eAXEfr6YP"
"kDKgrbpX45FDhkZ8JbArFz524BjWZ+fQL8jKkVjcQZRSsqH7RkNiScomhSJuFlzqIOCbKltHRvWtepSHKNGHCnQPFKiBXnsgfBX7wuqWjpkTHMgkOAgVKw6NXXaM40SFxIUCtBIVjFZV45JJIwYArN"
"1mJQmjBARqYk6GQgHAyNZf7mWaic-Psm02Ce-u--1sOXT5cTABHsZ6UUGO4I9gARCZLQ58JRIm9MoEh7OFWHeE08vqNGwY1Ui3XdGPl4vHjP1Zh+kC9iy4rVqqLH0y8Qx-9-g4ZUkAQTv3ObWm0OEg"
"UzUkwsPo96a9Qg-+ydsf-9m-FeiyMIIv7+55dyRVScy-cQ6MGK9K-1adupqjBvbgudntVJjRuz7eryfZ8prV49vZxAWYsNvNyfjyLiUXIb+Jy+3k9KBe+bga5Jl6jUhmJ5taV7zmBMBO4dFCnny8TI"
"r8Xy9Ho2dzRy6TKnwRUUB7l-B8-tCxXNrRwo1bJp+2zjWBu4yUIRP1Naib+F+3HkpeHg8EIUr-T9HFi+iGfr4-PwWssLK7nZtZQnF+GW0uFSCEpueOLpVeHkSWOFsWuHWEw4n6oJVrDOzVjz5yRPLV"
"S19qme5BZUmtSxoc1NnYZipiAwZnTnmD5T-vV6Q0t+nkoPBHCyMyHero4uBu1o5WQVO-I4IUDgQoKfHxZUrFKSoEhgTyG6XGoVPMCH54UVkauiUypCAUm0M7L2bw6BxMMNXz4K0ALFfcXSMAVjiTpH"
"Lxat8ovAyJmvwrty4uX6NkaJiEiVGTQzTPL0f-yQSqiSROHdwm79Wlg1VdHiIdA7B-dtplI-oEorgTszOAibn-nZGHiBeTNnAUnSfBgB526ZWiWCwLLDiyc8fSnFSQloWbLTZk4pBfftEOnCrZEmBA"
"CcQnFpomnMtJAAKxa9+iYRIB3NmohYV48wrKPQEMVj1zWMcwzqfXF5wq2KrcdEp5SB+neYr-5czWjECpkDnkL4o8eakoOS8kQg--gFZOOmSokNLxYNkncxCFoHFJDsWIDydvEHL3Aw+pYB927ODZEN"
"QvDwknPQpHBm7V4g3HP1dGceMiTx7HG4dM0wgKUGiwi1rPxMuhjFTM-U0Tk6NTN4CFLw5dyMEQc7O35YxInrVfHGgqtDOiz7xFKETS1wKil8CdzkC5QDZ97LpxYL3K8yh2JEzTrSZlwRTuDJE0mFwt"
"WTaNGroSji8BWQEyzopdZQPSYVukUimPTAKFYcl6GwpVUsiZlMMi5xrnxj1GXW6FTLJw1YRcqKNQzkwMBDGf+zjVthX-TunuucrIjxYqZhEQOKchYpGM8G-1-JBgsWdFRqUqZjslNM5IXTmSu+Ntr3"
"D2UIrmK8LS9jTOwYCeZjG8XM2OSClNjQJHcCF4YY4R8cXOw-52caPIuzryU9BTwo96k7TyM3LV6Ui6bDWTY2pQr7Ry+097J3jM2FWv4DFplj4NGRaV2-kRWbH3YpbVJg+9Jrjh6sd-83zK+CCZ0aQQ"
"zMR60miN1AS0HvFKCHUhbYVfqDywxEq2jVG5B1Io+qd4lmnl+aIID6aYeF4dmpN1jCaPQpMgimYNbjd00dA9+0WmAHkmil7DK0g91AbcaIujUAfib6Lr56N+jZZb-8WPDFg7qSkUwsghulVaPMws5C"
"Q-qXpdYvCgTNS-Ll1qWWSyA12+NQfiTx-L1QKX1rHk1RvHuxBESylzzhK-nIfNYEMRSPHV+3gVD1MZqC7IcAkJJgdLChchDmUTGZBtqI4j43OT4UjFN2R4+vfkUxkhh09S0bIxnjTK6EY2ceprRdUY"
"rjafLgTbQudB77VqSwTRs8ujZUfpzssxUwp2FNQ9eslyM8sCQCq-Tyqlh6ySeQA3JOLJPTgJMngonEu4EESKSgAjqdy42snFGn0gAIppBdsBXClXKVbzdXJkGEXAPWb5zGM1bJN--XzvrTvP10X9+Y"
"x+as4Yz9Gwen1Hsy-BhAwrVbSumcBChncnpenqUoOJG251wgEYErlkpj-YpYOi1ZhyKK6n8NElAUIdOYmlnak80M5mYE2+hObQEkH+K5YWP0pySHSaifBuJAnD6r351S3I4IhHjGQ4wcg2DfBgOmAj"
"Qn9I3UE3QgAC-TUIUJIJmx6YyLkWgoHkWBcuE7Pg9DqIrEiSv+Ni5lIa-Qqlwh7DeJruDErIi8unUlBXKUMbhItFJAYuX49lLpYQVGxFkwGlVEOJIZcutzbIWXz3-5z-jXZiUaPOIFjtyiGxy+WLDs"
"-YDZcMcxoNU9K4yheyDYWdQEFVgX8yRlGlf9z-l5OWEOF9WUTOrVSSy-8DPMoSvw3c0UWQNl4vYYGZ3I3AjkkCKxt2F45QBixpZNUhTIfGwbqdHF3UPWy9OvyKOCPJpsYCJoshBCHPVbQai-+lLmjE"
"jBScrBOhSGAq48TgZuUsRYiSjokScKi6lebm0f73DsYpDVwxQriNqLDACs35noxzYGRajTRT8nhCQT0Mymmo4XB-w-9CEIk8qOoiDGm8mhSRJl9nDqRfBIUJCgByWwTKg9y-aFoopA9mLfMi8OdBq4"
"1CYb2u1XJ616rQEKIFxMRchm1siP9CWZPwmr4m1D40IFZ-27QYaNuLpB-n3Aosi-i6WiW5aOp-wMP4b+9BkvGrYfFK4n-6fHNFgoKRHyV0ekapbMHD9XOurHfeJeYgmebiljAdkZ-S73B-vXDjs7tj"
"k5BQyiSwmnH62Q0B0QJT7bBoS1oWzfGlXurRjEC6fJ8OZCOnkzgWhG+saVwWegn1oXNaf+nhYa+OD4iRjXfUpyrhJYl8iRHQ7boovmFBIktvY0-BGmnkYrhJVlGQkG1mv6MujW5urXwbFf3Ls4N1JM"
"Vjyy29l40SQElmTz-+ZLb8KzMU0OQYnEFlRRKCpzkxFsWevRGQ5WnKRNQcjRIJGgSLFYZjKZQrwYinSw59mPNyZOIhS7oMYi5lQsfM-oVdQKX-T-+pV5IKgTww1Oq9YLdYlEJXEAIjH4YgNdggj0rJ"
"xp+ZOhAYy1DHcAQE0J2IAypQcRj3dMXDA4JCnQzs-lXgICjEh0bEJkAI4ryTgSMSvgcs3Ozb9k6xTFYPH9S5pX1e9POCB1UAGFyCGAVma3-8YWpoU2IBN1WhQx5VJcOxik0tD9iuryBugSlNKLkYi+"
"BRf4372DNgMOhOBZma7kDGn9k8sCpU6+PnScoTCBkhA3Zw62cC3ash--7yVVwsnhlQTKNHwAVtnDNn7Fo9UebCwsdKj5L+YUP-R5n5KOdRxmc0vp1sGl2OTCL+RmvGZ-lcPz+VK-9dVL--+WH2YMGD"
"1IMLq8AY295pjQ3odK3zMlvI6vdkj4sWG9k39Jl6Uk5RwwaO767Mhni3-XzhPhqxQLsny8CxBC3LJ27Z8W1Mkf-w-Dixe9yEMaTHxT41QwG5Lho6+Ds7e7ZwtS3gbpOfJT8Cf4FMDThxWApn4u3u3p"
"9lqifkRlasndjuTHMC+VXSU5TGCf8DDiis+vk15Icb-X6Ii-5fBN7MiqesSuHXDnpH1819szCuIhrA3kY8zsWpm8tsELdQHFDgBnsH1eMGRMucWqBoxbFdus0lfzctDr44JWlxkibrmb+iwshHvy0V"
"KPf8K-nslH-SxrHJFkzBY7J0CJWp5u1MDmyAV6vOEUS+VIMxMe1CQZeAOFdKST0AFcxXgLChcFBsrobZzPgGB9PF4NrTwYghQojkajn94SYHdVIEQ9rOErZSe4uDmnlYUu9KlwIqBZVKEeoHMcrYG4"
"2Cb4BbEyPBmb6hHixMqH1-MpcCSlrE7Uqz4P-sU1Okr20Mj40aXJLz8v-j6mXCh9CpaRtXgPVkrE6oXUEiThwDlKZmH0EoMOFsG9Wr4CmFdAJwFZohmP-PYYh5W6CRg6MWV2i5dk-FgSuGZX3f7uVs"
"G-k5WmhVx7zPDVB2rOVhVpyvCCmJX-A4+jawf-m0+V-yU27CRWYXaR0D8CJ5IZ5PvcSn---gAGEWScq+Oyti0hix8HAg0kceBwbP77WL6esh7OPd79JdLgmh4ovRnLAw+Zrn+KmfEU9r-m6+D0jLhM"
"aCYjvwsjMgsHs3MXBW38OnQoAF-ZwtFI8Se1ku81uLVh5ejq9GkZbO9Ffatc2bD4oYGgtoX28MitmM03+tg4agPn4vJwUyv9tVJ31cmHzY1smBhhbEMmtER2eqyy91QGhMeQGQlPWl6MVvp0sg4ka7"
"AkeSRL7jeYl3vsCiJuGbJgwwgbQwKkbFF9Tg32LWUjuBtAlDC8yFjtgP9rgdXiq37sfV5ADKu-iREiFcASAykloxR-4E2M3A05Hux5KFLwM5isBCqAGhlUm2rSkzRtB5wYzJY3vbKdRC55KIK4trl4"
"0UDz8gxvdCB1wB4K8M9IM-+tjBUg-UX4MxKaGLKelW9LH1MlQxY9s2JosCKHuS9xVqNf46DyzNWTKNwN6CUnhpM9DhtGbKwZzMkzc83FQJucHDJhr--W8rGhyluRdQsjXd3R8mDLiMIEiq2usRxhkY"
"3muqkGFBiGSYbyNU9IxSRvvQ5qXjMC8BH5KQSzqEKUaXQTBYFjMBJeHT0s46qDvNwglBLC30Ho4ZMsBphX+nqQ2wAhkOXjH9DVGPt4njsfj8y0zNlQYsCRTfw+MOBqYcAkJuZ+rj3TRO7Ds5kRQ6vy"
"cSme2T4zBDj-bxC+lTCmuvczM0D4tCiDmcFexTKnUoJXnH6pm4NQD2-YjlZwgnKnFxJBOSgUsElaAVLwDleGVCEDn05laJM30O+kgsADOinKh2HkSEk3H9jDlsRTxdG962BykRdKXupcQEMoXgtxau"
"zAzkUIMDIP-KoYSJzrXv5OkS9utiy6CCUsDHp08PCtqDhqq4kc22MdhI9vc6PsNfhv6fzFOZ4ubNUlI0d+RSLaIteNnP+rxn+dgqfj8ZVgn3fmcDueeuMN9OZlOhvsTyoeG-+DblxSwMw-l8ExCsy8"
"jkstl2YN8SqMxYWNaWDb6x-m0zOqljlIE0R62yVtIo4LCWNZ6O8wVP40SD0dSihMn4WNPBYR+SS+bI--uwNFXBnxEAPpvVzs5rJAn2YHjh2WfURscjRURqUVP-WarifxC6TemdkczwhXsT9Ye5LVbw"
"6O8kyVhGopbATxaS-JC6Y-1B1tZCMaDNtCRQkqp21upXmzZrmc+NPyKcwSZwHoVmux0ha3rH34hkcvr+O6D53OSBzQGGrFlxtby5wdhD2SJE7sFffJ57wp3ImeBx6J-88lnNKxQuG0FHP-2uw-w+Yw"
"vl47RpiUDgafe1UEK3KPQX5ZTuRhT8KpMuusvDX8zWcetwxDgJ68yIuCeDqLAwEaujJUGT9evg9DLCYrz3AcJecIsx8+HxzFh7OmkEfhTum2dEyjsjk0b8Yqizwvl5b-6-8jsroAKOpBc97v-gaKMa"
"TvlR-4EZqKCuEnggqo5SMWxOKtJP2EBF2bDbLr4axqJ+gO35XAUD-54UhWXuPqYQY60n7q9tBOa-17JYbz65XYi5KIgJ81+PYY87Zz+jyL4xIqa5YvlvQ02Op-W4XSp6ORECsBJlLz5-FQ2GmjI1nj"
"p0w5uKrlHE0CPG2ehsv8vwUnoZcZy0Cu-W6EveZ+RUmyeMhIH5HNf6-VRPD76ZhnUSCn2k4FKuxHBME1X+PILOqXsU5yYKfzOoVH44RMymG-tS59M6poq6r5WT07aG6knCmGksIH8AuWc4ogHohtsT"
"97YTlj6sJfX-s20tz+lGIDlRBsCeHQ-+poeCiiEYwIhmHL6e0wbGV--Z9XNT15OVSIiIIU0VMV2b1klk-hII3SuNMGSScC+g2wT-ZnabkmPwBAIQgMW3DSklefnoS4wb-uy2xK5UP4GBPnD84ruv0Y"
"yLYG5XscDLjXIlUcVxHoayE8UXl70nX5d9C4A-MV3zvlwuMwkmdbWYIdKce0fNBFo2W3e1rv7fMeK6NlR0bcpD+mNZIaIKNgr6Wez3Zf8zWTvQ6rOBD1TPU6vdEpG-R5kskn8SBMf+fRmYoZwwX+fm"
"qSPIKz3xNl-Ww+YAso78ym0Js7g2MZnV8S-A62Ke8xnd19nBHVIfIScVB1SqD8Sbjt3fyD7D6VFILw0iyT-lx3-pbnYZItWQwEOU4Vu4QJuJuX2OeaqeiGbClJUmsdKhCYVWv0lBdpNVFTUYbksLMG"
"oQxwWAA98VEwaLHsfKyBLKfunWWYlOthv8qPUwvRmAeP1wO9nGZxCAXvfqdjcDzYeSZQR-2a6U7pxY6t1qWJ6hXPTdaTnoRZtsovYNFGnGhEZKevNtJi7tXGVeyR-uXyH-eySoxBtOYsTAZgw3jZqX"
"6T-t8gX9PnPuxgjMtOBhctijl0LojV1iedYRnAR50xoNsN-k9FjB6YN-+nuLLYmYYowRjZTgXpqpTO9mZMsAC8YVrhQ60oOxGyVNiZKbnl1D2YWEbkSldgcyQhi0JfgCeJFf-wt6Uric44NFZC-W2w"
"qWd--Vn9UjtpaUzZFKgnoaC2kqLlHrCIL4cNsjzSGeusmZBLyDCaC95KNCz7CyKN9FYL84m9FlfFxcRzpdqc--bmQfS6IEhvOnoR0boW-jQkcKjQeOXRK73+UlvXNcLwYs0KsgPFB0gn+XCgwWOwg5"
"hjZFSbfDYSwjqxD0eLOJmLYR-IkpHoZs1cYJ-Crc6CBn2DSF-F67-t6zb+BgOHSAfF2CvgVQs0DZugHwu-5ctCf9OHUxwO4W-x+CoD8cG-rV2Cg1uOEwVmrWLac9nTjffoM7-gYxwKNZIluMJWRzwl"
"WWJ+XpHFfyYrAdqkKYKhtYZgKGqWoPoRv-6V46wxTIHHZ19FuIaBXQPSltwYjJqUJSiOGrpi8ogMHRbt5FFaV5rFUNNSwnEwRyOGynrxfqEzduCbgiMNGEfzDa-Y-+FzZvNp2orgQIb6uCwEbVcu7Q"
"HcLa-W3sAPyYaaPm33wZQt5hluepTnSKSl8Ekqt9-vw2ME30FAMYLFMFTnFkZRYZY-ybk16PYUePoJFypioDKCMfRoih4FiIhP-E5L-DzmD8zC2I4kfjp38j2pJCltcNgthI8CKfWgY3LR2MNfx+Es"
"mYQbQFJZ30+2SRCaykMeRguDZptCLlfPvqY8S1BGWuz2tLjOKwsc9kGEz0MnnLFbDZre5FQgTTAkKpz6D-9PmWGeEUCA3Jx0GZgBVwV-SxfiCRqYmEa1yhppKcoh2Elm8lbq+JgtcTdZo3is7Lbz3U"
"I2wbnrYCNJsNuHCJiRj7Z9PQvM+vrv61uBUf-SuQdm8aHKLza8knUo-V3qIXfqaZKVmPc4Zx6I871Lki-ERPsFOovP9ruMQYtOhWtdvoKk8uwiqyAzhZ7kS8JG4Ip1rDQ4l+FwWmVyVK5QkkBmGq9H"
"nv+R32d8LATpbQ5-EKfMh5ypgIMWFBWsu0hP9PiVMtr6gt-N4SyEtH90CspjrMAqxw3i1FNfj9TjJbTiV-GqKdZJ7JLDOLbWoTWs7GQ1MY+l82K0Eq89VoMnMykVXSRUERw5T-7c6UeDcIlH4O08ye"
"gD8Zlf-Fp+oMWCzBDCTWGvMhCeYTQEhodwkXY91sh7ykBlsnAEZ0JWefH5YSIajuXRhliqg+oJYqD-2-s4q-Ivyf-zZkBjwlAdoMytqjfE1-n52YCYk3HQgWi9z0Vh5IPC-DqyqGIj++bedQXhXJIt"
"ABLsHIRz7Ug5zP02UYv8+r7A2C5vy3qQXgGYWGIQDKHQI0k9aLIWP4b-oXIXoaxaAyEUfo5Omuax2lOusZe24aGbExebRksH-B0GJnawNC2Ut-4cEvRnpLxnDSICEQiTU2rrSRpIqJb6azUtjodKi0"
"FOq-yOs4CB3YFfk9qMLTO9ix0ncZM8F8OE-y9dM4CoHmhpqq0uJqueRS8CN84FrjdMBgRaCsMNm53zEpa-sWXB5XZ6Q9kk2NzMfdFnXylNhin8Emd2qTMj6DIAbfo9G94P5qIkPmCVOlJ5SAPB2E-D"
"6uQgwDdh3ceCFQpOAYh6TzrJxCspH8OVw9OUBfxR1FYa19EZLNRBVhEIV63vR76QnuOQLcyEgInAdj46RgPhmp2KkmGSSyiNxRPn1KH4j-oyyvuVkiQqJ-+FbwuK+fkwlAWCdRa8agmNK3m4f1WJ+X"
"-gboQ-yTVu8xX-aoVQ9K6SQknKWGpNz-XksPyra9+N5DQYK85hExDlNxzRP5PCZRX9qHpMLbqFU2CSxp05l5gTlTH+JCD7J993PFVWW6v-f0B9ltWsF5CEpAEEGWiBV1pI4Anuo7A-hJqd5GB1TrBG"
"olityQDMLZpkv91igk3BdTldRJLKc+rGM4YFZZV4tvIVSHsARRnDv3yMFFvdzYmitedyANjYebRttW-wvws6rgZIf-nocPEQMoSkOClYJh9cLlfBhjlBCXVSFz7GMK9pE0jdh-5pSES30Jop9StnYR"
"1EXf+j1X-O3pHm+abquSBlCCHkPrfn4RxLPA+d8GOtP7xqPIAEMr-F2yqj2QrKqtN0rgesfOO8sIktbeTweF4lzn4myPf-FsusLZDNSkXKg9FcPbnHLmPLtFj-KvBkuVKLLNptYwBTxn-68tC1EY4j"
"mYF0xy98mfyP-+fA77CMhUIqbrSGG8g+aQAKMw46cjezp9AupEsKYpdQcjeBMaZB7JcnGhexN0kpZQsWwmOfv00lNqK9Vp2KVMhPEwD7CJ5inn93SxIStMMiy+i9DcGITk2f0KChwJyf-1DVNbWlRF"
"yFtpcY0lbCGnlyiqSosFFs8KjySDzWKLlkJha+dfAqIY4+ICljees-+lzX+JIheXjzZkFMvI9rvOb4msHSWYk4-yaS0sW863G4IV-D3QZv+RAEBMho5KsDMq6wUR5moy-h1GzT4-9Ok1LE73QXdf-W"
"pnBVdhoJ0hvBcDx8eiielGjp+rjECVFpZI3Gl-xscWoKZUWPiro1V3Roq5krLwlYoYpScrD0FhzgWBPQcm3eQQboYnUPlDmFqat6eLSOkeHt5CJTjbJtwZA+vePj+Z8a01mXcL1f-VyBGpmiWBjCUE"
"qFQuB2seOjZMb5uPCSvu9lMSz6n-P5SDXisb-moUnJ7asYNstwqRj0pMZzixSSaaZSHh7kNgiRdU-CqkM06wkmE0QMSPZQFZEVv-w+o-x5wJ42LsQoRaawc3bVhxqMIC93zO9XZTJVIsFWYIb-C8Ig"
"SqgF6lOaNRSOQEJzkJQ28lx4fidiNncKfpyrPlDZXHDhhWmxkFOBLIDJ6kE8Qwp4hH0d4+CMuZHhVIL-+BZxN1jI6wUJLYknqqFU2oKfzDyiXphnxKfEYDmg8gAeSwEFARfMv+CcQBDpQNv1JiQcx1"
"sgyxo5km2ryeEVLl7N0PJfy8tPN0gaE--wKAD8mEOARFVJDA9HB+jLhmcGeehY2S+doKqmATvx44ArkEn+iUrKW8cI0FJh3DSoAnScfjo5s+lIHC4UTFSVGwiABJ3Nhaxim24awINlkNBUP+byH-Ei"
"qv2-B1YbGgGgu7ktDPpAgxNn+Dzq7NUk+vZBLob+5wxtOaTFWlNTykEzgJWgiJMNGdqH-v9mS9v-16K4BgNMG5TVYqOVQW6WDyVVUT-bil3B6skol5vRKhQ+7Knm4X--G3gzIWEIuhUM0qLWyFs7iB"
"viHhXekB86GuLjBFoRFGVEyEJFMuG30ZIPh0XftSgpHLc6s0SJOwMa3RtB0ULIoJcFM1lkxEBF3+hVDfS0GQOmiVBIAMLP9KxGr68kJZrz3yb9hOILH6UAnuRkL-zguMvslVWkNDT7Jo4AWhMuGiKS"
"CmisPkwbIAfiISIND0otYURevG0RFIutqpz3PHf8LDofIzaECNm3kDHp4k6tHBs8Hyu1FYCuSu2TqaP-t8talZSFB4Q9ApaIq8ZeAcR+dhPMhra3EUf-esmicHwkLhgT1+bkscUgBtJUXc2mbWf53y"
"iqnr9MkTSmbDiQ4P-8bC+LymUkihOjhDpmgmy52oA++hiEOLEsVtBfRzzLKj2QUibUR8yA2hysrODU4GM5LnkaLiRn+5Dt3CbSwK5QILl00dPXtJJV5U+Q9mDG-H0E8oRa2eVEpe38uBJp68uKny9B"
"8rxUJJIYH86dG04yJ-5BXplRjmLKahuRNMKFxkxqTD2yQUQGFw85SJWqpUfjE7E9IAToWLeMYiwfUnO+R5L-s01T5fJw5mRswp-8L72tegwgd8jwPNtsRUXMLFexrEf7-WP0sQ1RBwAzyU0jQNegSN"
"fQjo+iYZsje-NoHS9j7YXlLlk5CLLwMkG0lxJ2c1BJYtRCUtXQMp6QxpoOZFf-k9sjXZxQFCZ+IHpaZiyNzhnzQQpRplatzKWF4B3RAnBWMA2jM+S2gdwUnY3Pz0EcOtPbibgGvLKs23liCo4UbVEL"
"8DYPo8I7ccbVlcGkhhS4qs3gvBzPQlU4CbL3kahive7Ac6Pu-hUKOhGQf-TSQ6ZVNoqsyBUoyQEqtciEuPc8XokIfKsvCBpXyv239aQZs0G4n4hdrzRN02BOq8Bov621idqlvy3Rfdi78ZWjHHewta"
"a4qlmUNcoNwuHSth-8PWU5GcFFMRcLXDpKJFZLlMjAGGQSu9IPyqE4ExT7ns1LaZaHBhN1uzP8Llqaf5Gte6seXMQtS5lGMpsyCfQz39ThK1s8wf4JMCUTvR4LyEdq2KzNILYZACudPx00NfSov0mS"
"bjoq11dnpoziL2L4kuQmqiS7LnVaMFZJc6TFgl2A5pj51NE-DUhSxEas2GVGYqChuhga9fcqGIrzr0eBdgnReNpPJygDdxl7WxwlegufUQtRMLrKYfW2jBMwUEuh7cwTmOPlgobO0hyTtEv+3vaTxz"
"kickYaenSQmogBdJfwG8-wYSX8edqzXRKbmNIoQVTlej0zBTT8+poqE6JkRxtr+-pMbCn4HMUFoNWR1O7ETeUhZTHVZgN6o1xPyJhxO+A7bXRXaYUrFksZVH-4HZQCGtILXdPBIEc7K5+7lNnBCq1R"
"4NRKPICv-TBleAk-9zivZUmFajdcxrE64SNh9xfT1ENfS2eJrLTI8W50URPerCgKvgs0uX5CdDSMy+D8HazPhEiiGw33uMZ8FVT2NI61FUnAewgG3U639WKCGpup5W1Wjq9ZgpOjhPG87EP-S4uLhk"
"N2yju6Z3k1HSj7JHuJSNB-VkDfjy18OJmkoHDmMcb7CjLwNkimQc9-ZhTzVYbgHWGrMya4r+-eSvhW+ZPBuPxEbRE5GxNw7pFhOB9a5qPEB4Ghh+Cwf8XpsKdw0HAPLqBeHj8VDTUhQ4DSb23gBivU"
"7mGOjqDquUjNcpelylgpV+jyU5M9+HZJbMUtjYmTTMXmBlAl7U9CkHSglUKEwuOk-m1nqCuZPC9pJXFeUC8mxOYpKcMDjjA3JU2X28zok0ZAiSD+NqAwyQSINO3lionUgGQC2AlFLnFw2cmo+KkYQd"
"BO2zTD6WJ+VjI6kX5Hwq3C0smsxXCkVnmZuOWTeT7HbAcqkQcsJqIbQcFksBgOLQsmHmPa+HLB7wi6Juci2iAmC1lcDsOGow8hqTEIJLgJRl0Oow7ndRcZF+FPcYYTVoNGvAr-syMXiDVOp6FhWREi"
"hALZiV-jdoSifvRg2pynfz0E-pJZdaWNVHcuMBsW2Z-1IgcOCeIwjQTEG3YHHAxCmsManoVDxz8uLIJ5cTKS7azkglrSYU1LW1xDRsKtgDejjKgpzbVbvn0A3MmGtHSUwtpIRQDnx5yAP9nZ7yEMBc"
"6MuYronB3zFCHDZOMaANnBjz2KgCMF6+9qGVI3A1dKDPD-EqiTeFkzCVfY0-raEcXvayeoTkX6X5uQgv8nA4Ho8+XQG-DSLDj+UvMIMpofkGNxLoTxJFNPHwQaPw4qmQomyWEnG+OQbguy0zOIYumm"
"udYXQ7oflJ-wouDIRGVltHDVoMLIUYAKi0OhWTQCDegH2igf43jHYFQjCSjShgilaeBAHz18w-Ek8q-T4POkDRI54hMwOwAlmIqgKwbUDrPhyEkTMkSD+RFKAaK9WD5VZlwFRGU0kPJwuOLK6aMwwZ"
"7C5yMSAbPE8jNprKAZUiMsuDgIIz4m33yYGAg0873fIJmsgHGwi7GvEWl6mQQPNYWRTke1hrwylCJ0wEr-J3jJmdGhZIPZ1fhYswJ5FBvKWjae3hpiK4GT5XNEYGwgvHH8ZoQNJZEK4MCactiGe1vG"
"SFsvXN+NwuGDg8K4EKIwilY6yZU6lrUDmEFGSl-odlBarrfErZEZ-vfJiIdD6EVVoZsw5hb+1eYZ8vg1GDXNf4GuIQKZAqt1VGgioVssOLtfAotWaI2oTkfOjHgwHwzSz-4MMFHLrgLELZ4JQ49hPY"
"Od9QVi5+yfCntGMGH23s9ROQEwCDy9PTGQ0MZeL2MDpIR5CjynN19dNBDUQACn8yofQnAwuysIRwVIXOK7RYv1WbJ1CsNEBZ+mEmKLWADn3tOSjqSfc5dMLKBfD4K0TCK0FQjmc749mAFVorBRdPGf"
"IkLB4In8jTJ4VNE+6E1Alhy2SGSGNGsBFpLi1SY6EGlpE3j2QAgbnCoygEHUFtxaL9GfmA7QjmJyfnfAUBX+z+D6mVFEPsYhKc+vYgRcq3GhHuJIWlYPPuBTBn-C44YhnseBkIgIdlksJWSh5qaO8+"
"3KTIKn4tZFiAuM-+1Of8mJrxYS2GzCuWhqmTGPHaEUvi8TSOkUpi0xRKa9XlbbAXy42hh5ajImhdArg1OoYRDWHASdXcWlW88lIFcURIaWG8HH7RkWi0qG-zH-EeIgbT8iEhzxJkUt07IZMag8cFU+"
"xYWUepRnwycP+rqlVKdqVUMBx8r4lWWEacAmPxLj4XGFnknG9zWHI8ZP+0X8sGdZTYMpDsQLDIOc1WpIYSyLrh7vN0RUGxogDaKLwJPFRo9PSoDMBTQ0xybPksJUcr62XapL3iUi8f9uFRg2rsNMzt"
"-BVERNv13-Qoo3+FyhFDNFwgyYnPHTxsc7cFMedJf8bYELMfeyJhITJ+mY4idFUqcNKHxpuSoMTIlIBvPqkbmvlIZtRZsoAPru7rP2Yy4NVa3o3EyXaKnrFbl+YIPlRQMbmbasUrNEQsZy1VNo7Or9"
"ciaIicdd5DMIAU9-yLM+gdNg16djgqbUFESZL4UZCU5uBAwiEz6vDRUcVPpqgXm9X8vFgg+ZTxRdrJe9x0YwR4XvZQhSpMX7bJiIOOZdBJbyBAsaYpgMjEQHAs8UpL6+S5DDBU7Dv58cOTIuHOfvcP"
"MwMe+Gg68RUUR47zsyFAvM9QqWYTH4Cpz09PFN73ZmwoEKG1i4ZF-A6xW9mh0soaTQBg0HDbTrsPfIiGIC6IZi7w4O01VhDtRrAu1Qms8gNfU4jJYO1zJ3mwIxtjZncgUktvTSfHx-V2AFMolRAl3A"
"Yv-j8t0B7UoT1q60TpgBMmI6WnnDGE91dS+dSSOZRbgjzCmHkyb4sHCWnBnzkUXg+fpz52VmDhzPxjjqhp61Y86cMpUD5jJZOPxkQdlMio9KbInM6L0D9Ea8qodVYJz5O3SlTi+2VxEgJmgaorbxLQ"
"lIAn+XeJlP5N0rIame4TYaoB96sqAsMONj0pjStye7jtQKq7jwA3CSfpc2TSPmfv48TLYFBI8piCZLH7+JpIqNTwdbOGf3sxIm7EF5wJJFFjlmdRgW1HXRiMmW6YRm7YE+iOy4TLOOKjd+YK214I7P"
"OUiF6Nc8uqLiczR9XYqZbLwQR6pwsILBgc7pG+BxHW-+XyhtBKhMT5WCxTA8NOhaCyYTiSg3UFIrXknqTW4TXFSgZnXA2jb6qpAY3SHU3ez9SrzP9DaCWKnHxhVRas9Whc05nXEJrG62ThofDcHG6U"
"SIARIDPMxQPzICQMsCOzyZFrAPsorklTg0Aqh7dKxEOIFZmiwUNzcBQhdrRbTUbJo1dJqWKAjUdDF2L0S4gg4m7VWSdct8qkTRmaKLI2HJ6k01HOAwKx6NPLDW8Dh2eQB-u5JabyweeelDaJSGIDu8"
"lr+yuMyHg8oHzKoo4hKbdQst2lnoyYaQEG4HJTFWLFoc6rFG7WfxouDmJdQLBYBvVIRSBKKSxchR+dwiYzT3lPZyENAki0JEzFxApICydRpurtN3uxG8DpjsyoXxYiKgpI0IvfXnxwfDxZC1LwB5U-"
"iUFELPwsXUiItfORtFL4neNBX-mKs7zcWdUw7ywcyTfz+IMCt6P0MehUrGsMpmkMhKFlADmULM3CpZ2tkogvi55GzxddGZLXThQ0gI4QkAJzINm5BjV11qrklpIKyo-K4jzB5eoFwrspreBrYiEEts"
"P4+PoL0TNo3OgD-u5Zqx86EXRIU-BKF5I08FR6ihsxi58IyOgHjGxS0PhQaGNBh8YgxxGkM1tKVNc+YJgYebRpmqwSYUoz7mSGuoohAs5Uvg8HMHmuLDIHktGFg7PmbG4pJiCmKKEgWoWUA8Wx4ho8"
"mAhx2EQuBO8BohQSzWqNbNqKWkaTEgLGFmlFdgJ-PgUIQuJlDdqqJYKkvanzr0STTxFYT-4L+i9agFtJBPv6DB2YAxqBJdSPy0ZohUm7ZWohpLW8NaQyCK49rhZ4lQNIURRDm-pWdter7daAZt4rGH"
"LcXnJqWpfWgCQeGLotOMi9i6pgB63itDwZPJRuxlRx3OCv4HGJio8kPjCSB0IUkmAuAmx1Jn3TsyAj3X--jotYwymnlxYrWm1kIEoC8gHpaMUk36bsABedjWRVwjLWY2-pwCV1JEUwijwDsnkA5iFD"
"X9deIETmzJy9VPXiYzINoMeJaJN7Q8QHPDRS6XnQDoHtNmpNupCUBTe7mRLpETZYK5uxJivCx+5oSxfxK2PLPY3WJQ+d1fh8SZCcWoohLIH7W4cNBS3r7EUNyQ3JI0w29uGhBRBAWlwhykyP-EXk46"
"iHOjzsY-CB8YWUjFeER5DKysPP0ZcIYvBlPQ8tMMO3+RWw4CpmSljZo+vNkQQ5S8pdWtsJZ2dFZmkR-t6RilEFmMiifJIhqEJpAs7SEK0W4OkBvMEARYbqsbuTpDAxAU8QsEkcQjerDQWXeBBMHQkE"
"h2jrSxlyLyN8OVSRAVVk7a-GwRMeuCZu0YPIIWAVicdRZZA0TEDkygAuMbM8FQCSgYfClpcUtffLjhEo9oBF6NJM4Y4gXHAk+odTJXE4VGfJVsJknD2dlLJJZs-6OlFgsaFsCxAT8TVQRykc4deUFG"
"NLXDVyRNoN9HSgAC1WTKXGT3jKeBrgCfKigRuUvhTQWNphC6Fd-xamTFhTkMopTuawCXl-j14AoD599Y7nkeRKDiUA2CXu3L4KjGrxTfRN-390GSrJFqBUQhqMYtGXIEm96o2NN07EFH64MUkDtZgx"
"+P1O9EJLpjVNpAdRyphRlzpxOzpxppHAY8YdL0ebM-3t1LJl+NhUsmEmCJIqD3OqjIhrIgptqqpg57QOhV41GcGWZq95JDGeCLUec2XBJTF+rP4aFfAs-IpZshLBYJ5nZ9FhL1O3YQdGE69vNRD-Y3"
"AMPt6f8zqSxbflSA8I497xRwUMc9anZCgP5GwRzU2ZkuATJaUc1nDPKTgb7mMgOaH1+jFZNXOWBYCpSwAwfejbcuZTiaSCkIOX1lAg1-19GxAjeDcRuf-auxdKEaSEpW51VlkqtecuJpD-C2RVLJGE"
"qguY8dRIzxsYOl4Nr+LNa2hBXeKBOTzXjsSyl2smJGRCGsGSR6bmwbhrFHlb2RFmAUNemiKtLwuQzAWohhsj6FtpRsQkRRJnc2DBkdtxYqP0VU+UaiGSXliZFQFWn3RgSBQnK+WQVReB2o9rMNUw7M"
"1s2pEoVTLPPOHcKMyZeoD7sOfhL6MZh4SkHZd72uPOit2jFFAjz3O4djnzfKuSLtMx0mvm4unAaxJgp0qxkUytbU2w+bRboAn3bbkLNTGkxwxijATGDGrCAJJGxDtlUnDSo8r6GbDklA5LWp69EUs8"
"xeYoDa6W7xzRXH4etlLX9zz0ShgyOQAQDMVckw8887qXbKlLkMBHX5RwupJqUNvsYV4dsHigjNnWIs2-gTOVgiwLYyPGy8JQbswxpz-G1yqQJrLQNPz07zs9nJC3Own8LSXEAlYSZY4+cqNaa+KvsX"
"hS1fwNFwlNvsul4eDiguEfxxsXOSBWzn4M+TxJlTG49RGdMmA7FHrXUWnC3QFtUi7A9g2NSG+LDmx1mlNM6Gi8mGlm5h7emwi9ADPE5QangigyEuy7FjI9dWpYtkgfHzetMaFrnL3+pv4p-DkTBxtD"
"NSIX2pZcasZzTNKZP4PiwtUeRergwQYKxb320jD1nkxNRORp-Fh6Kh-c6Q+pbh+cfqBsVCEXce612pLPi5SkHGsePeKnnXTksNzTSjSH7qwDxt4O3cq-DUsCJH9TQ63-ywlhiY4zMrsu4sGA8hvlFP"
"SWPnbaU079RP0OKrjhAi4KJrRJNOzeuGYF6Ew+jiOChK4fhycbCDRqEpHkAGHM4fQpYdfx8VQlkqSZgFB-LneDJmyI7JMmGDW8I6z7W5qenmxJC9Qmmcm28qMPr49XYvSrUTnrIyeQMESaqjKlm0za"
"h5bLpqpBU0BFXk2l+xnkAKlhMPEnTGlDCFSuw2cEwhZGOwSNAn8-Nkv-kA6EXDiq8QnKDrKICZ-Dr7jl5dfU4G4N-v4T1avhS6xGYDsqMivGtqzKyVFG38aCK0q8VmJSqsiM9RHPPlieMGBF9Iky+V"
"Cq9DboROTlcDXhnFeQExdRSvoJQHSPn0SYQ-ZxhQewbT9zkFQZOzOkW1ZWvBCSybT7MXpeBJcc0YVaPA0PQoWSctggCNCzMhcCtHcfT-oVINA7ctntarxMexExs4SLY17cECziLO7EKFmZduNhaWC8"
"vJ0BnLtbeLCyp86dEslCqMXDDE+tYvBqme1JLVRyehYnDh3rqSmDsaSkZl2wSlwUVI+LlYLXgaVVnGUtI+rDeerIwbNxKt1QzI01ih7+Lwp6mg8fDvzOAY-scsKM-m0dTh4QQceP7klnlEGot5OwOn"
"R2B3JQwyeT07fKCmTXB1CSXEqGdiTeF8Wt44Pf18-HllwOARw8bOuk0cIaOpCfU083UNIEFIEmNYeUNTMqYlp7eMnoqKG28OPreNneOjCByxRyqIGYJ8cOJTS5SEF41zO5uHnWEo4l4dEt0pXG8Gsg"
"gw4nLVcjzyi1XwsvzMOxCy4KiKG3vp7RyaoSs3HXJEISLgoIGmgKD-zZYEdYXZmDmrOwhI4oq4XCqyJNwBiwphHJLXVO1IFSjgQ+Rfk5kzkIKwC+bUFiBIaX4tXX06S8Ang01U25GMrbcmRL3SH9rq"
"olS3HDvGkQs4JamXQ9ZVkvxsqxoWYeJFCihwZOT9xOBsKsHohbgwwAUO5BsKsCJDtYncoTYIEVmxJ+PjKqGDIEX-4aLYSJdoVWHCblpOMgbWfjzKx4LFCzIaNqWM+nwszxkMQNGlMuuPohcJVjhrS0"
"IDsTfkdOmyIxlik6cIjvQ9ObJm05sEYEQOABWsDL1Pqx5MB0asCaq4r1dAqRO09fKhgtxL3RN0Mb6gcqhI8E0WWPw2z2QKOIKEOlxqBLIl7JM3QScKN6jGq48IkBl1A2WjTWygC2j9+1XgGqkTl4sR"
"XoiIiEJmLOVKYRI-hQlKsN-vboanPhg-Co0NNPTti4aBtim59C4z86OdTqYuaMbCresIKR-8sWKBAAyMg8TvYwPxoICZC7NSGE2teHPrSODbPoRk4OSAWquQSQseNMbuAmIZavGMgF1VWBiaLEpT27"
"W7K79HwEMOOJQ8+ML0QB75-AixDV0Imw0DOxjk5GNa0oYA1ofctqsCZyriQQRYpd413Fp-0s6fGalC+jY1573XMUlUt5OjGn0pxsXgA2I1maSpAZppMWDyGfJaqQSJjzXH8enj4yOh0Z1DFp85gWf1"
"4cYMDgcXPO2-BUFvc-K1siwe-x4ilp93YjDorNCRFDUntRNQpkBQ1hn9-cB1o6uCGWozfMKmEkJARPqcbiTeFsxsCkWLiCRdX30WU4eOO1wiSZQRmrwotFEkxQRzEgTDJpkWYwyit2TqybMIYw-MYE"
"c6Ljg5mTJUyTB3YixMx01RqOeHkMxfx--NEhBvcJi+Rapc3McNriuZ0MOxkncUewtaDw6oiLdXEysOxGVQ0aZioPiZtcWVq1nAwNnC-0M2dHa9vTmJuW9zDY4EaH-hUJSHGn6aDsGcDNVCxLty7cy1"
"XXWXBhswgCAzenMhLO+ZJVIRXFu8Fo0EHCtSpSG2dZEBOmomzn4OZUhi9S1jcjnYCcAh1wOI0PRhsJHNYErwT47-A3ztWYLkBBqc+MWQY5ccgsO1sbFxW0oepQrrdGF0UXpoD-+pNrAJwelRQAqLpQ"
"g6bRtCNLejig5xpXZeHY58dPCIaoZnPAxluqTS4aph3dAikJ2NRKU8xVPV3GCh+OzMHbmJtrtpI+opVmTbB3yMB5kueWNSwLEx5C3ZGUDjHIIkmeyrWjdH6YqDN4hc3LMrd7Vr-wL8iCx8rOqbF57P"
"DRxYml2qltUmZ2k48QjDRGKdWTtAyW4ZNpUDGf-l0h4GV4dVSTRc-zsbDMZczdUbQK1UMWks1hpUkikM0k7VWAD5S4X0blGFnqc1AEoyH0spgIpahsytRf-vR1mZkz8hiDa4UPThQ2C8dUxBYfeDn4"
"unVxjsBnhac9WCU4E6kPJxMlCZWRcm8GMWLeRmc2AgEWlSGbF7oXU5CKDzpjGlJvLy1Mzfrwfz8VOEkRY0niJhkH1477KYvbFxkcbXcVLZheKkY9MNjpvLWMmpMRaOjXk2tvHObONkpTRNBleD4E0V"
"By9kzC5FeAWc0dBgONCkQmXh8A9s7Lyoq4RoXfEy4UyipxIBECpzkk4D5lMyTFmr3Eh0bocVHBcqQkMY6mf-ybK6iZdy+ArgkqBer0A9VP1Gggo4l4+tCi1pXZx59PAmoeGxBWCn+1jpYqjO3JWIn-"
"4OcDwcmuDSRotBSFS3iMJKN4YGuQNYI1diDwsp2haEkroakAp39ElW1S7M1tLSnXhIXxNHe24szh7o7k1E7AFoAOVwS+JXDf290oy+nB2PG0VMNDiLheorrY4RI3R5nFtMri57hpJ5kyBOjMKl0Oe1"
"o9E6g07mdJgeHtVYcN5mMpmRSBV6kLRgNfgAjrAx+BEdUPCY-w5Feiny9VQxL73MjnkIpPRqSZl80ICSkEdMPEDipZsHj0URbmvkTT90DR5UnBGIQlQhl1bG4OymXVRLjWsiUGTkaFxCJQt9OqcPpA"
"coalbM+Kn3tgeP4GbiMdAmXtfVxiP9zKEGPAk4IwZqxDxjHA7wcflBBfdH05uzk1ioNaJodpSK78EgAjgYuSf8Oznqcy-zyfVxty0NJ5uWJXqKduKSICsDEHChuF+FnAnG1aKrxd0uNB2+HGyVgQCM"
"CzRhS2cZlbcRwUAUOwhehMkDAeKuAFWlAR6iLKhtmNkUAAkwgo6Ho3ObXOTvob4MSi4UYSkFQO72pqKhVLGeBzLryY1OLsT+FWt06RcFFxCO0cuEyCVVsdnRrDgwJ10iVSsTp3hyKAoksQUp1I1JrV"
"CSXEgj67VwU6gxklbMfGgu6NviyEbZqaEJOo6Badhbc9VJ7VDMyuIZ-vWzOF7WH0bUmNLU8mRWDRjGQ3tHCMQPDxpsdDD5qUWthRdmtN9qYIB3he3W0EOxfh0tfFzrghDh4xBZkIFFMSRpquOzYMQj"
"mgaeFOI3NgsHlYWpiaSaxRCkP0lJMrXFXjzfCOhjsu2myDNMx8QhNwoNi1KYMsX6uChiUlJEYltJ2rdr6FyIvXSlg9JogXXM6+V9aIrREyAWOFr-0cJ14NAr52axcT+7PIC8BLqUUFInJ1WpwGC38k"
"zQhOWujF8+B5NOZXvhRMnIR8bhucqu66RgLcS-LjXGJf-ZLaXucRvvtQf9GlagvCaHBv1O8Vr4ad73JP-9-zK8F4Sz-BkqEi+Df0MYj4s8LLwAOSzXLdhHYnKzWw9HrnqbotIKMJf+-gBuikpSfL8X"
"YTyziDcd+jQc5DiGFatrfLMrPg0a44+A8Quexg+llf5G3lkEKeLv4E3wbf6UQa7Ia39FbSdxs-m5YOgQdi+id4qUJbEoT4J+joweLX0YWHR4p8WnwnotG38X-1XWx-wceFG4e5-z4CIMmX+7kgK7Ne"
"Yf0rCN7MhBEz2Iy8T1WZyGwglCYNP6EiXKuyQhaToXZ-rJmYm9aOci2BS4gUtRMNL-2uDDA1V6PrdG7lVlOlgN+OofWlMkwcs05SUL-t8JCxZ4pOkRE6G0GHFBp4Jp30KfFflYcSubqhiclhI21IJL"
"uUZrwZE0oRwenKDZUmGQnZ+XfA-8lFoQkiNl2kdOLGURDv5zEnIw6eDL82QoDhsAfPt3zy2J6Yc9eculVCasFvmhZDFipUiZElZzrzodM9EFKksvypZqklIgyGNCKs7kX2HJNwr6uYE8fFcdIgQn5u"
"NAl7l3KH8PHfAshIZYL0r0DR-7lbUAbQW5hqyoXCz7WpSp9Jsy0HeASBgLoexOEaaaEBQsCvCU2TkPgciJbh3A+gcg+Eqncr7UgFCyvzJ2JperrSCMQmTtr3KlLKSLuWMRALf3+qTkzafJqoAyYsLs"
"5Ac0FFTad-QZGFIrQsE9QApClFnA2NIiYIC8YQwCdozB9GpOP4u3XxRhvfhgz0-XrsRLApw7e0IzXjHBlbRrc24iEWTcl2QWgsExfjD43pL87aiTy3cGE6J8Qu8BoNcLiu5W15yDQFs2WM7c1CnVUJ"
"AtkkxnSK+MTilo4m8Ao5N1fO5Wr-XwJMPr04UPUyHvXAcVAk-Crzj0JLkDeGiy7GweRbcYzWLY6KrD0UoeQDWO3pZVzxyR8qAu1ouErQBtWHmSiqvpIxXyGEFJfiUYAUAJi5GFyZSIauayfC5fCpri"
"GJpXtFeK-4OcToTAtq+JENpAOYSLcHgbUVKzhmnH1b18ZVmLatzkgQtzpmgEh1ypI3kwVqFPqJ3T0IuOBoa1GDv4O5qJRIoDIY3akMmaaRJTJvZ9zFLImRA2MHeYAcdgioCuys6XG06XghCURBgsPK"
"Ct0PJYVCbXqwQLW5NXfrM-DUUshOJWmXhcXHKQbueTWQIBTtNQzj1-r3Zcfj4VQ7sbr3+OBiVxTcxYDKjjhuzRQtmdvIi8ekGYx0QuxpGs-+RSGiqnh1dtBm1bkCSMwYrAY01RfsXLVIYAUUm5qL7N"
"BfUhAafoLMa9wefQGtKQnjaqFnRkVBG4fdwaK9-dqINjeps+2C1IkFl6BZqMktJtUkc8cC8CYhggyizbl8wZ4IDStCUqYllGzneDmz4Q1K4OVwKRE4yrwjZn8jJQzhICIpb8NMsWhqUx54xuYhQjLl"
"YkrgqAqMdhf4KmueHjpvM3G2DWgwOnbtEpartJGDYmJGJNwelRcDgjtiNTW6KOAa9nh2GZWuM0PusuhCmNgxRjvkSYIXn38IJsZbx65Aj0E2ZiTr2eWQoNVLq1kMwJXr1gAhI0xINwsG2CmH3aiUAi"
"Fv-694oL0bWWfy4bbiSqWah4yFB5CStjHnWhwNgIWlk963tTRkttFomPz7ywEuzd2nmqP9-URZHUqMcQCizMhFmjuqipeADLVxMgLzdS6ZmOyCzCJYlpiM2vlnZegM17uV2cCj6ZnicS5oQE5GzArB"
"go1TIRRYjAGYVZV0NZJArUc3rZJwYOKzQ2qrtSWipjTLC+JNVuzhuGTMAkXI05Uu6Y0lOvRhEp5PbzMDxoGcMwstBoDk6-O4GOVqWmaDUFzElCSoSLyPhQp8Jj18YJnWnkR0Y1rqmBkUaWKBrBUIOS"
"EHTakzsK0K7QKOHRVyhG4cwufp4ghCwCOnXPWZ+Wj78VlSrlDKD4CHIUE1ICfQgHDpRlVlDyuFxpSFQxB+cq9aEphr1HjYWgX-wMROs8uGvyxgGInKdgotHk3FMQbEuBCXN6qmFS6Aey6BETNrTZwW"
"jlnPWz5u9rzYON1tO-WLWkzfG79Q1IxEEMQETM6SNo6QI0pw2BzdwKBp7tGRvqKEJWA2mWPY0pZ3pjVOkSVeJwaUU3awVEVXrFJMUvBBehnJN2bOjtmqd3bXGg2MbQuiBihRn4bLHHOV6cEIG1amcH"
"zsB4s0IUs0d6pjWKY4gO2RTbiKAcH1sCoi0IX5pDuAB4mLr-N5Mt9MXkhRqK7OZ+6wrt5JjWlwaF07ucqU--11f9w7sX7NXbyc9N9HmSufZ9l7QHnx+Ov4lP--B61uT-1UWfVMGD5fZsTtBDx5Htg-"
"M0MGjxdOEeqd1sFSwVit4NEqMXKl+TVidGjfYm9Xw8m4GMDmH+DXwYkLEU2jcHmiEDbCZceURR5ShKmvq6PGyLuDwhtCn0cmlv8Nn8qsOy014p6a1v-lFcU2cKiLXxF-vxNhWBErceBr9lvz+nLXZw"
"D8rRySMJKjB6--dRLi1QccLLM-1cJgfWr8OUiIY+0f4UHcQvYqXzcdki1ZCbEJRHizKLmdztU8urNuTAiFhDrq7MRk+jVlZgpNMzk9UThn2aNMTbU4-F9jf8O6BM5RCvU8KOtrNSzW4DWP-3I52hhQ"
"KuPJgxQy7JkoYV+PDxp2MPtdzGzpkkhVU0-iywsIPiSw5gkbBpOLLO0KIcVf0M-KESyCEK28KtJTFASBnIDGw16igC8TTp2qiAJOnI0APvkmqfyisMrpZcxP2KniHhA2sP2oYeWa1Tsa3jnwZFdwJH"
"gW4UEYxze3FJ7FDDi25sE2ISD8uWAOlqXI+rMwhvDt6UJDvvDiosRYB8u1ZuRcKHI5iEg5p1Bqv+FoWCzSXAczCDnxCcQo9uBZv6dODaKYl2p1WJIRsyAalpaXonqegvGlH7sCILC7VDO62f36IWrc"
"caKv+zZWDJfDvWkkd-c0iF+SNZF6iFharDyBqkR5lOjIupGZNrGa6nJnMFWsCwvMyUqfLyBF4zztyadvyrBKlxb+GFCpF4ljYmLuDE8WXBGq2WAvIRGQGRe9CTTaJe0odbLTUiXmmyxVh5c4Pp1u+g"
"hBgCFxNMIlEdRhUJcNDrCkXPI822DlFxNAYIG6ELu0G1Flz1xCBYGiXOlYXF+hjQa-Luz4C9hPYrmoJI9u3sLTpmMWRwAC9OXyFBOv2udLHdtjSzgYWhl8buVMzRwQIKqLu04iq48NQ0YWHOGsLLPx"
"uKnBMP8DgyQbWX7W13tqTKMQDwoFp+RTZQoDOrzeOe-vZgY1DkXQ4EQRV3KsAkICMvzI84lvxsrIvtOJLtLeHJFjqV7igCR9AROjuw0+ZNNnsDah5B0opzoeZKwY6okCUMIb3rC5SLJ8NiYNyCgmQ6"
"VmVcjTTEeH1CIDpIc-bvURjfKD7NQ70e0nNkXuN6ZYC3rRBuzMnxMZKr4C+dswbLDjdyqHrSMwTDI1JQhbRLGx-Wya8vcwcqJnaT1LS5DxQGRfiodszHtcpJiGNs6EfGpWg1sFhMGreSRR0Gi97e2a"
"+aGghZCPgS9pg49-uwytFMAaKGR6TAXkH82bHko4rTyNP0aeIBKzhMpo+LSYSYYu35WUS-vYyRKhTTNQgppoNmUUk8ESMy1e6xXdg8KtiBMeEgMW4IKj6GHqhqcMyncr4F1G4UESla+jEywZFkRxKD"
"e1dIKUQiJyty6yrkoihO3OlBLWTa3aqXjeMxEOrujQN5fx6KZWmeMKARNSssY40bDk-Is1aRukFpSKnVwRIBAFiGBKprVnUuFpgO2YXSAOJoICZc535mPJj869gSsvQeXGARZir61+ZoVjGpn7idxc"
"XcIF0KOaZXKmGHBzn-rUBJKf3bZ0blS8qvaQ8GVprNJVWohyYdC5BynSXVIB9CPKEIqgFR8TRkohmWeECc-ZhKZRByNmLhqH9-+wg1caLCGkg8iX6dAgqqbDniKSSnHY9usgAg1xLOUC4uoIyc8WHj"
"XQHUzKmXyIbXQevlYVEeksLCBalDgUS6MUKmjncjIU7KCj0KhjOfiGhMynqS8pNAWLw1+6SRNe4o5-Cb4dQA8KzVwSsdepKs+VRN4tCPOic6+GQNi6w8wwTXqvYrJU8arodNl1YYptEsXpfqzoQBpW"
"ropPy3elEiFoluWqEgqAkCdgBEB44sWyZ1ldcuGakDdAxTBup0J50FGyf-pR5pnAgYR2mabMKxIvCsQ1BYKMhAPlyZxFcE2cTE2oM6-DTwMxU5sJQXEu7vzbrG-xPsH6GTGsBzx6NKVaJZETlaqJIx"
"ww0CiR8ESK80iYQEEPthsa0dAhE8epaOJi35RFA5efkYUI6v8oRgUM2kYLCwOmD8KwZwNICV7MxZ8bITQAyxclZ6WVjo4heFI25jJu9ktM0jmVCjmWRdpFhIs6-VIYtbBzZHh1CeHgxMvJEwEmh1q6"
"HGi8cXgMTVgmBYu3wPgScCBrUcEOi4Dw7SmQ8hRxK0+qYHEh22bqEzgY+wptZYaFT6oXWDDtW836IsSy+NrljX45uVzTMbNZXPrMTLZdbc3Iv-JEkNWMkbDz+vPnQW7gY3F9FLvHs5PVb2K--+T3T5"
"fHVf0TZYULwaTHGrfBGommYE83Vl0IgkitlmGDvEw5QtMTUL+3mq+Llsvc31+LFgBUtPoI3RsXCmZgR4b-noKi8BODi1jejjQB2evlu72NrnZyFSTwdWN4eyJ7xiFHyQs802Bk52A6vCjugEmm-olt"
"Q44+dVUg9GLy0JYF-ektc3XlTsofD+v--028qHjxwzc-E-yaAiq9vz4OvEMLAh9IFwjONM4ddWSVq34ZX--+AAWZIU52Pn-VFOAkgxT2MGGbU9cCNyYqAeNVapg+BsZVP-ij-xkqmy-V3dPBZfFmN8"
"Gf7JnU28+3yUeBP--tq25-ghSdsVMAT9+VStVNsf02RKlNPFgwMZ16JhxDwC04+ckKFGv6eunyd2e9L7-B26CTgG07nr19S9cQAIZ8VN8HSJo49YanxpQJvVyz+NkYlnoOxCOG7O83VI+VaKP4J3Ru"
"nzKP+9XNHrKtCc01X6pF0hYcimwHy4fX7L59vcfobeqreLg1-m---vujlxT+iXNB-ybEsORNw5BLIaj0PeC06V6SDw8tV1Dtb3zsZprqdfJ+bWEsmo5piFWsKlzxtjy2iTswWpXl-Gzq0--krqDNQ5"
"dPw-LtrQHaxb3P+yDyJeni1drxo--9c27PXbR764BC-1SjdIT3SzczMU2TYZkFMtTjbpZxBbc8kBIKwH0eqhZuktT8Pf36w0CleZvq15lrUXCQS8etbS2KcEgOoLuIPwxJqulnQqcg6Inu1ZG3ukfO"
"sGKtgdvNKpU1s80fEnOHV8tX6fSAqvWCWhiuezjoYY0mlJscWfQocGbn-2--9NMJH6tXbc07n+C4+Pck+XLw5hePCj6HMXe3IqlO6umK36H1bWYGkdbo-PgNm38E0+Ldmk4Ho4SnDFlgaUXGrz+NwM"
"LT-5scRRqvT0fN1xm5sONoi8v+TC7EybVvzdaH--bI5dl8+3bJPQ5X2RUpxnPKvw0cHjn4WDaQFS9zlwpKyzlu8CdClW+n-DQ2++NEuyeDk3JEvBkR59nFlMZDk5x-JpR3L0WeKpdW2Jgbefmx9bYN"
"E6USNC8WKVg5Zn3HByOmZx9IBa7a+CnFmSWC+PUm-ThQ59KzBdJE6bPdoaqjuxQuP6olDGn1-l--9HHRP+LVLLz63+rSljZTPz7tMsp7Qb6QacDqSndM1efyzPe+mJckLZjef9fNbw2BIs5eXPLyvR"
"C14J78xY-OmzfC6Dm7-z5ZYj3u4+-4P4ufQJi4BIHZ+iJ5BT82-L2I--99NGPAMupuBg7n8Gkl2lgNtdmE31V5oVai6hA46zoDbdPwCXJ1qf4fz4O3mn3uHq8m-pUktW8Boy9OgTxJCyMnxWMFatRy"
"SSr2JkVOrbzaePK4WGT0HEva34uLw4A34Uo+ftvebxONnQa3w23daW4Fx04fvqFwcaRKDJsdVvfmVxG7yuVTCewpE3V-d--699Mn376hWnkf7POSGFt-i5qZzHZqS+A3gxOYpRqkrg9ed6HxQeZeYw"
"I+T8d2nbwEceBLszT9buhTOPBsuZFfgYkH7HSwsP-nxyxmLdfN5vZyHprNKSdz-TO8R6rg6sGVV--v27dka+6JIWyrn5uE5QKl4Y9V5rjxdcO9wHxMTo9YtRI3PyjXaEzB3furePzyYXF8Pnh6FSln"
"4x+DN3daAkMdLm-0aHbWxKb+jCXFtPQZ+zZq8LuZMXGgGY3Ltia9Vz8Jxljz2OL5hkqap8WKuxNDB68uH6cp8+tAWbJgdtv1XsVNnkD8KC6ZWOu4vyf-82vHH93BPP0db-g4DpNpv368u6xHMyfoSX"
"QNS9lRW3qFcMAn6ugHUPmExZAa-m2dYmXr96mGjwQAEKNjwO3I8PZHR2Qoox+Pu3RwSR3QCMi1gG9gNwXDkywWN3hkiiGNtzOwQLM46b95VfCfVcwwhtiNFXVSPcC8ragSeg+Z+iodOgVHkwDg6wwo"
"Q1kaZm2yxJy0ovYIHSrkdhqZuCy5x93euSx6EL5w0xcAJjHC1gYo6Fw9ldmK9kItAGGjy7e4pbDN7NSSsLAHkkNLjRPYjfDpNJwJwJrO1ADjR5BRp3jUohvqt-iwOplQDy4OjzYpXJ9c+tkGJBVIsh"
"OcM8JBNiPT6FweNyCJkhyfXVY62JNcyZ4PxPKRyVLCCGNy089vICRTlE5ibqC2kHSroamd6QwMmiZRSj16NMBg+4LHpMJSJ3TVHCYZGsPSPJe1xy07scpIlnkfUnOsrj1PODuKP1G+9HDCG+PLcVoM"
"voSDJqE7aSoz03eHmnyATlGAbbLzPNQLhvpuaXuJ3Ti7XAi2Pmw2ySku5fKtFpFyaYNWQU+sqQh5fkWeSO1UKkV5PNLw1AErk24KLfawBEyWXLjHGqA1h+QlMlNyjMUzO+RmJw3kTxYh53UretThat"
"KhF0WfPOBE4UhErRaS6bBbfCinGxwpy-JYBIiBskCTH7-Xocwi09zgBQMzl6pMZGj4RVEinSyORCv1uUSxaWjJubIljYYGwLnYdtsTj5JDSrXdTcE7GZfGDWJNfg9-1Q2I4mSn3EYCpqnEjkZgw72t"
"cNFQXL3IHweYPuLU+QWJbWog+TgmzI8Wj+LSSd3xlV27Tisrcaakn8SwYfiflLZsLch3jiZoIUInzCA2LHCoidgBQBYPlOMVNqGLGDQrHYDy32+REshWtROaMbPrTNEoKIpIujsA4YCBBtgMIupo8Y"
"a9Ua3rSd3ObHxBDEgiEBTahir4a4zbdWBYQT6FmIa6i0pJETI2D2-OaczQG1ACYK8JhHIYRzIu2MIAJg7cTnEKTYIquA-OZBg8zpRZqdQUYzhLdTAUwzo9zPBWCHYKOSoteQeq7DMDiq2+wx5UnEq4"
"bf6Py1UwBYBSoRacAcw0cQsHmUfUYnKICH9R3UKIEFjpTtCiLwVU38QGZWGv6z19iGZg8oN9FcJZ4vGoURvLCAEJv8BhSotYJABJfyUr2b4LQr3UHSxxoNXrnrTJfFUEUIBYmRCRe8rna0QVvgecAZ"
"smWo-bMkQhwBU6WiuVfvddYo263WIEcODPWblIF-P+YljkEgSy-IAiWryCowTEIyAEoElRdNMmNLVuH14wkOdHJ1dikhBQrhCLAYPwOSWUohimnIamEmsjjZADW1a+o6WrNV5qEEJxdRcMZjmsHxUf"
"PtQLFbPHBNgjSYGUYqQc5yKkrYk1F+YjmlDLmcPY3Z1iAC5LmutE2IsOPnztQcNfpIsSbBDaZm-lZmmSIAcDevsDtbZIjxFQPUsNcruxcLi7IkcFFsAIaJQuurpvGsxaY7UK2xAhaAjkpd0IZhnSHD"
"UEdsBzhaF-z8tilOiaj6P0LAG7DbjjgsFDFyWL+aHdR1I25y2k-AbHE-1dF-a+Re8phYRh01z8lmaTnpJgdHrkGn4-IdHmO46NbstqR1P-Z9VjNyB4WqMMxqXAASLBeM+rznCJIrz5QbCjpGz3WsZy"
"WH1GGfgfMWyGcRfOEdDM5fgPL0EZjRQiDNW2hs4YB3qH-53Lx2U-i8pJG130b7u815DCyJw7200u7Ki+DQC4SdpOCJXvCCu1sAvB8qp9tdiRW3I+lRdNKscZsh1dtWOUzVvwcTvJrUa7XbHc+LdyXH"
"SCNH7eDZ0Iroa3QU-T1g3iwn0ezf3WbibIpCB-6mUC8MRSgxoblx0-xiXyJX8-p4DFxl8KejNB0teupFqeJMBggBiJikcxB4Y-Itthw6tTp6moIkcLB0iJQR8hMvqvMyZVpieFCMtEZEUF0gPW4WHw"
"OOdjz07M6Bh1hoNGXFVZ97tGPK4nTbsPGYrl92NZYNIos0A+VOi4MlqjMdVSKaZMR2dFHOYcFMVONGGbPmkIc-c2e1ZKQGy+NnZ9R04Vf1AMv6R6-a5tTMLvEcBiLiKFwVybGzFRcR1YDMJJXEQPL1"
"gEY7AF0+FTK8wA2uJjCMMCXTOjsLv79WIYXSKmg4oIrThSMjp8IiiJME6QYXf0k1RosXisVk56Cy+GaPFY9YUfl9831F1eHqKVFTm0oK2IdPlprJkBBBxRsVxtFkQqzwOTBigOijgUOsZMtNWntUEW"
"pgSAABmIXCxdBVNcRIHAJ3Az6mSKgeVhK4eRbVCIf7yN9jsc9akJQSoMAXx-JGqbbwwEyLGEO2shBSpolt9I76LSv3HSKlFZ5Vc+AzkYg8mgc8HUELhA28HhsZC5ix3lExVqeJUQo2a0skKLxTEu2K"
"2ZKM3e0G5Y+1KFxS18wNkhRo8CC8BAvh-PXOOOLUnFgfc4ISwaRK81Cg-oREWIt0ejBNDLPb6gK5fQB+IswTwdtjGHNbq9ESBx2rW6sAR2uDWFtp3HIRrOTzaRSBUCrgeG1LGDOZC8YH9zN2GKlFFY"
"69VWMyB3Mk2uBiStjJqXi0qLvHUJRoxsLlho0L5i3huPssrQNexRzPnIHdyuBvUtdEhhifjgUDMPbD1tAlKiNibAhCJMMCVBBSOGoYfrMvIOLp-leQ6qjCgMDrwvTjnxeWGwzAgtOUF6+vQpJKtqs-"
"piKCF-rdijjrKlXFoiwQq5qDumEBTQzYeDag4FJgUcBt4G0oTQhAtS4btAwKVBggP2ohzySyVgTciyu18AWwUrMgFaJtTaBKbg-5fxVHeJ6JDhoftsIaE59HudmQJuAsJQyPQgFc3Bl3GqUZXhnMYn"
"BDAvWVaxYOITaYoW5slevpMeTNGDVgYEaB12U3yXJF0LK9A9XbxtCoA4KneAscx0U2K2WcSKB0gLhYTwt3HoVb2G2RwSXOj1yXWacHvXiODMqkFMCohq+BJtQjC1BE98Enxqtfh7MvR2lJP2UlyMX4"
"p7qjRnoFC1twNRYseA2Qx1KkhtUkhjSfOTHqsMRcMDmtAXC8-tZlaIVKERXC3raufjetv1m4bTa38VNPH-kukSdXI7XnsAVCQBS0otP9J1XSac6Q2eEsAYHVEUq2Fa4iV4by5KpAO4OSgfwfggLR1Q"
"CHLmoDh2j29XZwwR12dB-N2rY4blj4fuY5RAEounAZ9hwkQ1MzCx-gWdF71Jg98c7JClUfIZxTcjKpuniswG8ItAhGZKEK4Jja1rBVRCI7BqbCUmzVaLXzklDAW3FcswASEiZ1IWBzByY1wtYLGAJr"
"BP13O7-Zi4OJc4YVYT6fDkTA2I7jIrhbAHF2HSMztjIDbOmhEqf3VpkdDmC1ZA2WWBkMe8ra8GzMC6WXLD3kUKAlWVYqUIqpEKssZvCE-0FgyNpKMMNjIsiA2vxVouErtgdMYdXCzG2iFmik2wkrrw"
"b6T7rgFsqNhyuV8ZLhDTXyhFa55-eILgUQpoNKNXNtXdov1+QaFKZka0IyfFjcNkkKiO8STKLP1NOwe5NgiZM4+0gYHN5cfZaqUUaa1Sa51Em5FUNlPmbLoDBT87xhwb1g8cQ5KkFRyytXC6xB4ZT0"
"WcbW8Tglfl-Q2nncwFHInVtobASlQYxXgO7yGlB0v1hjUo7ooy1cmgkQW8VkT+AhcE9KHY+VmZtqq1wnK4GzIwAiNWcDvW8X1XWngav5k+KQW7VQ7R1HIpRajtsNDZ5RGiiC-jpZSIIqCIEG5bJ+Qa"
"WzAtEs8EDyQg1NR180VQtEImqaKjD1HotDv4Lj2JqAZXnqQDc448BgDklgJhn1jkVboFLbc5m0vk019fsGOL-j+c6aULehgileFaFu05Iz6JSFYAJ+F1NlGZS-XYDeEZO79EkrAp8nBBFwbzGB6uNM"
"XhYm5PPAnsuY3sItK4hVnZ6jdRts4i+lAAh4YgeGxLUjAaNyfEE4krUMBRTVW4fg8mfILIhWeqyktZamakdT4STQzc6KtK4YKwipBR8KpUIktJg1UZHAag7Yc8z1CsV45y0oxFsqZ6BK2EnzqrM88n"
"5Hhspt0QVpOZ6ePCXbZlHpAB0nAyU9KkWbY8SBvi9yznhy4PRLHXr0ALUH8RdHYOljFPxPY6-Un9snUmcEVkEy4wCiO4ZccHEKnkYUm31cy7bzc-vQPuA5VmyYNtcyzY0cGJEx4csFKn2VM8th8I2e"
"aGfwOmTiR3PXVADE0NlfC08IkZECyaLK4gMg59DUMLrcsiAE0RQuRhQK41Yip+OuAAhLiNdYuJiyUjtBNMAFhIvRTMbrbh+FjbZBEGfATUPIL1HaJlx5h7dg2NKSU3KFJTigSf4tKEIqn06kaoUCv0"
"+R5Qchc1g6-oMYTIQdh2fIha6vgI0QVZIZMzFxZO8xzHjawbUA2BqXqZsw4WuZ7WWghgA8GTVI2W5hx8cAcDT3pT6eRmEmO1EWZo4gj65gCbY8zt1Cl0WBjwTbQTDNf--Z4Bpos8tByvsSwb-c6lxh"
"muJvmRxOA4-PbKBWXG0TR2R+zT-3PKseGlJSE5w3NdXzy3cXpRbIeS-C+1DAEH5bi+l4KB30h-2-IWkmL9C29zCs3mesYklWI+FedFxQxMxbUdWM295YfW2xS-vqy86rNANFz30BXe6+J1nHwyybCA"
"7I+pI18ccwcZ-9TjarmPA8zijyKG3nAw1tOYKGS+SiD2qtuOlTm0q-bcFCdvOWyugeRPNmffYw3swo33JjHbBLmOqiUZfP7bQeZ99sLygjwNxp9Xx9dYaxtRJ-hWFnDgWQiyY1SHBdCn9LrzUAHQSQ"
"0OQ-arKLdIQeTzxOCGPP0AOH+3lM1fZCMyFayaED4D-97QFXGSQ0qzzbmpEwgzWO2IOJimVYKeZZGgxW481jJ37POK4PE6R3JTT5-jifLVG-9eTfuK7B+d2k3guyw+L46N5xZ-2Paeo42W3NZQStMQ"
"uNLhnUpBZuXT08zlXZT-H+bEF5aA0xCCsKLNPuonGH8rgPaGcb1afMevbTT2YBVwICho4YxhSv-zK6c6L2YmAeJYrpN-qj0pCSPBfhKJjY1wCYNtoF9jKSLqNpHjCCeFwHzStVbJ0v1szxVMZcYCC2"
"gR1Zbqjh5qswF4CyHNVPd57KdQNaBfgVj3-f0nyruuJT1MO6WC-R7FKm2qXX5t4p-Oz6TYUdHXkn0GSD-DIyclMNNsDJX4dv-gN5ASmbYQ0NcDF8n8HdK51Wk8sBwL5cE0NRM6XcQVgw5rlMIpLgYT"
"Ey+E+3HINFHSiPTbv83HUiWXiOu6PljmG+A2Pf846vAf-V66sg7bB8BXRsqyhKkD-u8ZJbDT4g6MLOwruvBChS7pB+wnOIDWWCbHv67CekK3vH1+s9HLbYdBtrhgCCe3ohVSJ--GmizbMqIzABUnzm"
"Uy0tzC8bmvxUY7BbRQtsai9mslyCGW3WZiCSP-+PqvhFYjQbf+l+ztPHQ5uacg-D4RJOcB0LHPUBxXec5GWk7gITjGsgU-KxVD-c4CIVRwushKC1FfL60jEVcT34lwK-h94P0zi7uzQpwCD-IUMBn8"
"xgPQMobggTNeGQch-geAaY66UoE-p22veprrOGI0CSljVxLN7TNMpTwnLVl-nbN39Du-vctZGP5-5+Cwe4oKAg2gTFUA7XLPKJV4W34bFxxr-m+a6TmcdwugbrN1WYDraQZ3Sxx-Z1y09DDC3U+jC6"
"UAE9oVxVJ0FYU2zoL2-LeODYXBt81v93iBUGQxAV6Q5WKXlSf-5WHKcYsGGuOr0d5QYKSpuF2Mh+GMT56CRXxuwlwkp55Ss6zwLhHKyuG+0ApYwPy-y4rxREjYd2QcDlWA5L5OLhJbSSUvstQhv9Yj"
"2CXQ4T256t-2tADAUjam0Tq5Kf6vDjorGr1hqaJfscNiMdEW8uRJat9VeW1jOtosJ0SisDBnqk0IIfw9bE5yGeFoBHjKJl1lTSOrhWDHS2CUTBBVgD2qBIESJDRp+P7TjL4GZEWAzVXEnXG9nmAWsC"
"V1FnqEX2TIqliSi1qfkrZOfYV5QkJ5G0OOBYyiHS0aEHIdsyGRRSLx0UthLPx4OnU+sjbwJu0JhhCVsysMrjnuwpJR6OpXIbkmGdxN5WkkxS-qw3UZdcWI6SM9mgaZDoTUMBk3bAFpOAMReK4NU9ws"
"5FQoS6KyuQ1SxSnJjrOXmf4saYhxNLh+QkhIdkskrTAELgtT9FTW2ARaCU6rNKDK03Gh+6F9hAheDIYYmIF9WFxUFIZIzfS0fCXZ-DISljwn0F4iENXmVKhB4Sg6hhgaIwbA58sHQnCgN6pCgJy-gI"
"QTESR18PP8lZsggYB6XqYeZZobpzaDgB+hP7kpO0QMl3SaSVopJmB6OieFY+Vt+4w63CwNJwIUQMTSDk6CbPZWuvuQ-8HaDgZSudrIGEd5S2QgGlV9qUbgmHZSDUsANm24jgrdjqI7YgaYSSQpn04R"
"EJ834ulKXMV7JQQHDxUESDXCx67xg7BKtZ67EphU0uoSAUgF21mAbghbXyGHM8wTpIFpDqq4wNuDY9xGRMEbjxcl42YXYatGNixjrrJKCIfEtggExcSQ+BcVLH7EHA5z7JRBP6q1FswDGchSoAkjkK"
"A9XDtDelyWLqN32awhEGhOYBwqMdhKm5ID1HEYEsjpq9bIS20Ke26hPxAoCzvASHE37OfJgoUDYW35iT4Uss5-alSQPBeFPSw+vEUFgYagk6an3XVbge+g9u624ADs-5FCQuoG4-Op+BpqHotyw82z"
"y0lpuHwyX+wwzDqqe1eXxYkiQjPJAwNuGyZbjUqMzDU0QCd0ghZ5ZRAvDHZaBGpS+EUKOpJnvk+raDSWh90RQwNgAiYCra3D2AUyHimviwVDG+OJkcJgSbcRm2wF4izBkoRH5IIR1IKh0qeJYWnc2o"
"TeLkiXwNCy6qy555P0-fyB0AA0mzQABBqKJDA9qLlHCAcAMFnLaYxxXwQ9XEmKUwLCYgiOpkKlDVRrnQttoaTCDwJWh6VLvV2wlWm1bH7gVD5S8S4ZcyarGJoNkiICtqpFJDf92znkmiw4uZ9+Z5z-"
"tYcNoF3G-BRxIhfS8lRIRibdCoibUiS7zB9svJlNsEvDuAfSmBeVqllAb08T0WBt-E5YLeOf+b6SgjVu3j5+-hb+2XVQAZcD850RommJnrHg4+UQaoxoIvy9dQQGM6YhZYT6RHoericJr3BjB4qWlr"
"F2C0dYGsdZ-+hZuNN79BNHB2Vy39DtOojtrstX2k8Rl0aE-z-HFf+L1U5l5w8tnlmN6va-AQjg1ma38mu5BMPz3wRzu+Dun2I8Sx+U1CTkfVevyHhYnEKN8Jo-Doa53+vqpTDqrlqL5L4nL+lxsU0v"
"96h2ekZ-vdRXWkfYr8npljG20Ejx9bnuE6r-Elt5imOKhr3-0uSfOqirw035++oiFDhtNWFIoy0ht87og0QegPHYg5O+vmEyOf4bNPCmgZ1wq6tMYkYpR0hQ8rXJMB4DHseC9DuD--h+CvOjjPZ6eE"
"i3qeOZ4gCIa5no3eCkaBjBJYldvXE0tuIGPyiRh1FMHdRnxB3TwcbjqnAQ2LliUQOAvbm8USL7-OzWGynGrLRU1J6z43ZcllIyYZeofDCRDjsO0gjOI4IT1stgKs8Hi8PAfQCpbseHC-B-6HlmwWE0"
"CySm5PGb7G-l+Y0xzZI33WwIiGnuUHrSle4i-nYo6vniw0TAd3LfS87aHJ0JBt6xH-EqnNAaW5PTGMKoyGCpa6C3tBumcYSg24vFCqboc8+wk0Qfx3n7rEl+7NZRLW10YlYTwEDlG1diOU1EsxsTlY"
"h93viyw1GWMtFhpRWcT04UTndDeM6b6bX+v5ynIQ--V+EyDcpQ6z+B17Gyx0u0HYa8-AsBQ4u4lxePk0WAFAF6SOv5zBUnUTRHwlR5C-j+ZV4bCv-eCYKamkwkA9wRrMjP+vRQma+RzuGnB8564YmI"
"V1dhhv1VMi-b0SKVZ5Q7QbSS24zDcjCJA7FD9JoiWwqQvz5LsDJ+wkIdkqtITvpW4zmCmkMDNYrO2dBYcgkkg-4WIr-83542EKZagLEsvFf9zhWzoGJYPYAx+7KZDIYR-WzEvJgB9VDtt08I9hg5Q8"
"gaQroSc-A3xiCsEolD8nhrMORmttZIngwwFpm3lb6QYQ2w9pEG-n6zcfs7+sKuFFVvcVQ6bgq-MCE5ZdvcLwQGo6avo+SBaID-0OeVcDhOJjrZycLSHj6KCxAqW5OWDk7lqLPqWhpE6xjBF4uicTHi"
"K5TWY7xDWjuaHIa2qrmMWQfHk7PrcoOVvv-s3t1mvgzsRliaXfQ11OA6SDR-HDJHnURF2v4QFJR1lk0HccqaapObF-VSRHFQQP6kx-569RwXUmDU7CPM1JtgOAooLJ8dns7F02iuhqWHeFmvydQWj6"
"ycmMAExZb+RzZ2Mya-TiXBf9ueTZKLi9zFSVCQb5CDqlGkkPGTUZSFmJvY4tvZKUnLRiBtfoWlWFeldsEBUhwxGOVQdBjlUdy05sLVdjMoezdUwEGKv6UzN1WJitUcahKhtx+6K3HxWp7nUY+aBf8v"
"pgE7mFJR-JxVdvvt8MPpofW-DtpJEaky0LWkJA7Ka4JWU9MnoIKiCYyA7LJz+PO4zT5CWfDZJIseB4sI3oZr-9XnKzLfKsj9dtwXsnFoIwg-G3vqJA+kAHBg-LA2Ga3gwNzmzAKKOLvfePN7JOTn5+"
"G6KnfQHflgpygVaSdl1dtAQExlJv4kPhHnCIzSa1Hz-+vuovDxA19gm29ufO5v3Z6jc8IWLOP2uIxGA0EGhfE8WGF2GmvKBhyXyhiK1i5sBjjzz+1LVx3GXqNP8aE+MSf+Pf7j5OVyhRsBAS0B1qeM"
"Ec9MOP+Vnx02Rm-RQi11sIUrThs4+4pWVNXRbvcajqPOWuRh-udMY-8foh8ib9fCUgoHWyFMMi-V9N1NxtuPWitJLYUGLwGy1C3eOPICaR9wVpPGKD8MD7cRL6r8TQRmLkwdSlJBvH7QrmSnn5jQbz"
"3v8DbAQUx6b-k8533KUJ6VSptck5cQRS9ZN4TCZfI9FKzdMk-E+zjPXLPQO3afx6lNTy9J4yUgEgGLE4GrwByqB6b+DtPKn6YHxxflZEHHXZTIK-iY5pXLcZl5Ls5-2lENJtEskL-jZhE3eQb2Sfix"
"0FPN5IpBY7QQlr3RlsdlEWp-29k0A3v-PnZXxOU91DnILbhOUvA6wDgDs8gCgRPgs1LWePGnaAl4ifYT2wL7RSg5qjzzegdosV0bi5lNJh4dVQ00r-2sVPavi+llhNrpAuUsgFbf+i4HbTwlgrlB-N"
"qgIvccpM9NGdFSXA7wHbapQO-CJa9Ru5z-G884t6M+jgUAvS6Y5Z8h5nMQEhpbrJXhienv1+W-JIaZMwGZbOBn5WweYqJ6jNCofLMqEc04X40Z6qY13Ouxn4lxUQhpt4RQRpBbYhO8SVlmQbRfWpPU"
"43mEWYM0qSEmAsxhoXQoqshmuGzJz9Pp8tOAVuEC00P-V3g5IUBZwqm+RF5JWNgj7vITL6D1RJsECBTX-zdFlJTBEJl34Oo9lnX3KcVQwFNER0MmZwzwfOfk+43VZhTXGz6or4bDLEWQOLGfHY6Fpj"
"lS5pGHXh6OmsLPt2zTECv+xzFYfTeNFTA9jJzFkojX+Mi7jcI3pp4qnVQ2RyGIKctNeiMwEtiqqAwGQ+mH9zO8vJeHhV2DEkG2dYp9XVCIPhv3+YC3HforCMTPPOf5fNahdhxPM3WWdKiCA7b6xWK1"
"SpjpmWFAx2b-37L4ZZaV1SA9nLS0MN031TRZFDCldysDTX0O-F-Mss6mrBHMBj0qKvKU1nHOZOTZTAf+s3MT8je6LNApBclsgv8jZJIzQmVMMi2qU8kP7w-YFuKGRG8AsrrhcV--P4SERKbEvO+NBY"
"xQvnu8EzFJBPBbhjDVzKObbwoOp4OuYZuH57aWF00L3C1puCWTKxIzBN-O46TrvDX8fUNK7k-+j4DxXvZHdhzGNzULpF1Br104JS8lHiHQ9VTwjmnssxJqEW4KzCrrNdbZqo+YW5EPwr7w++ZWox5B"
"Ew07P5AHi9t-weYYbjy-GTl0WmYT9nlOQpBMN4bdUi7kSDycIaAxKcJMP9JRQJlsNyLT55xtOV1Ln4umymOA57hGw3iRzzNXM3vsRaErrNwjVmPmuoIkP-NjMBFpaCVx8BPnXGy3679PapHEAOQA-+"
"c-x38-mDkFBmZjIcRqzbjfRqiioMEc-IjkYBs5oD1p6HZVV9jhBVj5WqwAtnss8nk6DzoebgofJ5Ro8iOo2ls7Xzx7u63pJpEGYREUjyTiiyhiHbjle7mk9V570Pr8pIcAX-8DwWNGgrEFkj8QC1QM"
"kzYQjbJU7bIvCbSFH--9gudLgSwbBRiXNbQ6EhLT4ZblbdLJa855y5huaUFBIm5xF2zW-+LKsM1xbiMzQsRxFfrGlBqaZf0WeaZlPrhjmuk-j94r+NTDJEWqB4Oo+aXMCBFh8W-yRRHwXQQz+qlH3D"
"Z3E8tPQGZVSUB39OSGcAOykL0eGn-6tFEtxLhQHYZWS-X4eebZ+YijmaC-3deQjoxzH4JgDfWjCduJPK0XMRmM5S9Zjlhdpy--xy+qyTwbceTgDkRj8RvId-DHDKiYHQU4MFCuuy0JH42Wwkz6XXQD"
"ZlvLWcdyW8LwrUqWZC9jwlHRVWDwOyHQiH-od1TcyH8eZytjnGHBWtEOg0evwD4KFLGmy+YG8fGArjGx4GaVT3UUIy64byz+NP52Y7XOUF-GTiQ4kmbmCAY9N-5PBKM5xrpxkkpnFQGIjIe2shnjIQ"
"WTFsA6TMGM1ZAScFUZELNjanpfxGEAqp+A+HiNwaRzGQhIkZSJtcExOOrHxmBrFdaohHHRDTNaiXN-M8NSsTGYZVkxybD+d5eUOYMzIlZ5d-LlKyAoImVKjtmF5lzF4Rsnfc8mCVo1hIRBVeR20Zus"
"o-DqfXoJhaaKWyeXeOFwV8D4fTVZBdosxVHxLraSdPosu6iHCVdWkg4JAYPjNVC7XEE8BtofxOg2dZD-87wx9PgJUBIAy-XZrr5bK2xw-op4iZBHyszCGA8kQ-pRUg-2QvJapEVymS8FZ4fA4HLdvX"
"Q06krBMEnHczEAmZz-nT-831HagmFAjNcJRUCHJNKw-7zCEf1oKO06XQFNlRSS0r02hOI2KcF+AcSOYcGPwsVoKdXPNxCKaGquEw9HaRVc5CZ6+4uChtBojYMhmwEH-R5oAETE6Ye4xqz+l41agZty"
"LBpHf1MtZUgsRiQi1uYPGRd4AoJDtGJfuxTRqkdadnNXmSwBEqv9nD9LCFIzXQ5d0QhE+QaYV8ZESXNdw8G7HlMAhubRKHVMpmMtcBlBNcpAppxtzOkVbTIT8vmB9oX-6vXT-B4S1SjxfUaSi0NASv"
"klD-C0xFxGxplWqYhY45zzmgFfkQ0dyQctgs1441EvvF8xnZaajWsEIaIROVpClGQ--c8piuI0cfPUFGQ5DEYgo0j+vqvWShGvNL4NXhCDyw0mKH9JhVFPF1eb+qgIWOkxP1I-lgg1l+JUHxpoLnLP"
"Xj650Id8kcgZC0SYoqZRdqfc9S4h5GAqoQeay436HYw8FjW8IdlAP8foD1sWNxkKdQkJ61pO--SwEN8wHffiUrZC8VSP-JgIoa0exbn4263ys+xAQ1dNMyqAhNRVmGtmXgNVFYt+gtY435REDlMJe8"
"oVS3ETiI26AKIbYg3e0yFjU0v-FwE7-6mPI1KXpYgsxEtzKt4Y6vskE9eDEIcRDXas9R6Dgo08255hTTHxUFIOqT8MzyoH1u48r9Y86NeDxMKNM+74YzkZb9PurC+Z4SYxj8J1n6viPtNXl1FTd4TE"
"dNLhUhjFIT0lm1e8uL8aYqfMiffUXgPtXon8iZR3T2Y5g0gsBasVOwIUVDQlp-VsNBC2wzNA+7PVraTfJtJ-8bIa5lio7Jxmb28FcJol23Dg-5ERjkZ+piUBK1SJId7gMRp6qCSNYIGy6aMFvhQd5H"
"ZbVh3foTnOc2KX9T79I0MrIK+MNvh5aS+14iuuMmVJWmMA9x5ddWZRTpVstfGKRmrEA47xb6tvO60PVk72yxv-f0xedG1cels1gegTwgP6-movIZw1folDT5k+I4WS4hJqBmUApJLjuOmnW6+srdeS"
"n7DtxiLmY0SM-3R0LwO4Q6OE93PTm4i7rSXg0b5b-k8RgHVfkkJzTNs16lkPAbzc6DMIOVxBi9TPsfkxvwkFjHEyN7tdcI0ousrHh0duxfS4uUhQC-Mf04f1dZjIXLAYUrCVT+Q2k5-58RJRQLWaNF"
"3unsIQAPyEKSDfq00QEeH52sIToqoat+RHicxrBZjwgxqKIHI-1axo+kMKpjfGwktRsHPAAJyCVnkxIQ6PmM4c67hL2brXktQLeoEov-wWcU2BOwwwaaAoB0pZc3GTeK1EfHnKOwm-+n4rQcqhuWzy"
"jmG76pbH3WUc4YcFly5UjCkBFBiMVBpnXGTkhLdgkdMMZ8pd79p5UZ2dJDakEPBYlWRx+KFYG0-p9A2ykfaSGKcuJL-i9F4qXhQeKS1URLjTRovfRazFSQu8w1aSKH8nhPqJi6o5mb+nVSUcVtO+ZC"
"oc8Sqsjv7QeUcQv7dc-V3wbfLbXSt8lOqpRv7MgoxEdqMug9XsxmGj1roXkC-+Zi5xNNjZUSQyZyKBP8g2mb7TbZanJtOWQOC+LF1CjSCoOV8Se6pu2hhMafIMC48qBF2hp823VJORMnfXhCv5auko"
"bnMQFg8NKIsIFhylA66GaX1Xps-4NUTxgb-r6pdRj7cCJJ0jC0izkO5pg19zQaPDBWkzXnZALFH8wg5aKOwWmuITjM57zZ2uUp2mzH9JrVS41FxiWVpGexX-o54lvicxjtkgM7rW4zRV13UZC8qoKE"
"elIEXmB67TEc3OOnKgVazc-+Cy0MWMrfjRsoZdyHFQh8+KUY7mRuCLC4eayPE8SErj+4OkYUhNUoO2DcqUmq6EpNfRf0+lqkUybKkMBP-7ewVrA1S5luSoxRNi34JQitOIGirAm05qD9JxtUimKibb"
"xPnw5gKFhKgSkILkyZAWkRpzDR2sx2Ph4PeVl7W8BFAoDhkeGKYHYNJiIelttUaPEEbjYYmfkE2Qwf-J56a8SMjR641TXVdB3gKMXOqw4EMkWIihQMSJ6WOtcFiIZlGddg2GUzXrNPdnc7OZXPR1Sa"
"kBAdlZm2ghPPfsdtDbLw+snv-0S0FBF8plIUYdhLCeEEJvjpIjIN3N9AYEgS5VHBjMDI-fW1BAxpL7cDww4vMbRdAzc4S1k2hlCUsMx4MlCxCpTzQ1Dt8LJMyAYa2EuGz4hXwX43Lhzj9PFisYl-4t"
"RAhKcG7RjqmUjISPwUwKjLTfLpiNaWxhGK8HlhkFjjpvBedlphLQptBBuXCpgOZHKmeOKjnGSVJBhbS8LYHYSCB85FC52OsmcIriRbFrnaxdIdxV+RlI22f-8-lFsbIb0LnTLPAT0+sllBMvqDgULx"
"580DnUMQkgmRA9JNqr-8hkIsK4x3hsPo1OPMdGmpLtN0ggURscaAB26T9fUJOSjYSU4yHhOalKodFADQ3PWiNK5YOiPNE7C6AciVeciadkMHA-npp7DO03zrt9eHTHLToUuWIcoJ0e8MSB1Iof68TY"
"NNk3+pHTskl-0dQEap3iahH8OL-o9CgTToBETTC-6m6CmKJnwL4yjNS0qvroIMo6g4DwShhNgvpNbNJqq2EFIPy4VbOsZ6Uah3SUIWrDWlxA2UouQ4KmWs9htNah0mTbJIXfoLeaw1G+Rj6KQuNDwR"
"viMdeyuS62eh-+9hgvRvkyQNc4DGXUzMI1Qx1IwAME3YqktITCqlghE8xGyG23TLzjbLdsfqyMnJcPWRmBH0B1YwwObHGoUN-S6IdnFso411CCwE1hIBuifRvvpgl+ROJA8fgoG2jtwLWWnBgP9onA"
"YH7KWO1s3PfTos0qm4xMCr61k44a9AsJjPKsrdazA8dXQm6IkQWbjIcQQLUoyMyTEliVX+Z7GbbV7ezBigf8ySoE3bmcinJU5iGs6mgdSkZ1EAzTl2MoA9NxrQZNVQZfH+zaCwK0XoGrswNfNBBZnQ"
"uXlFwDO2TQu6xQKPxg4IuExZNeBjq7pjMKDZW3ZsAmu3l31eCwEY9-7XLCpfbTaQsPUf+eoM2qZjoabjoI8TJLQ1DmxwsYBbmVlwphq6QVGEWo8BjcOHYaiRylVal7oaQBHZkWTt0X-y4Mr4Lh4Izh"
"s3LVElZAIABBAPqsU1QwrrQi9BTwFIFz4e23qJ6Pi475ZphWFaY+1koAoJDSqq+MAGm2x4Ay0qnsbMDSodtKYRG5FUMMzDaCEiAUY+CD+Nw-9zh1bbMyObMlQ36NtfPpB5YileTGF7l4J0kFmPDFDJ"
"4syjnDQX9bDy0nPfqRob6M54AjGscjbw10fioR7SDxSgLqfPCZjHx6iy2Q-wzcO02Wflktkair42FAwFVy57EZzaQOxCSuIX-+P92bgVdjVTTdptRmRhpvG8c55jQTuZdCS3IghEKG21i+UY5oScdF"
"2iaX4T4DvdC+ga75+8NbP1YqrfyBH0+eW58F+7kMtwzHOVwuHs-Pf62K8FX86Hhaqupqi1rikrqEVtVYPH9pgKMC80-g3n2BHighed+NPgiK8hxRwo6AN46b-Wym5DM8drYQXFdwK2gXVnImCu1DDH"
"e-tCmkrM1RvO9xM84TodlYujn8iSeF8E-FykwACLU8G2mn9NpipTmjTTQFgS8SdONsN-Ghyfu2WMMkrf-TlJYI3LDIaJNJlRBl1nNHrPPx2IXK+apx0lEF2xWImDVQdTpoojueLS3W6wteF59xwP-X"
"4TJZclMy4SlrCtZ3uMhb3aTnDTxdyCEmLMyk1b7lIm8wFk4wkV2ASon9p7xrgRwSJ7nnC3mWcO7vxxn4-nA+1kPu6RZroOEzDJe0nP8Tns1woZFSusQePCJp8TuoXBTjJ3gMEfIPJWjgvjFSzk6kL9"
"mKioZK2yhxFCiFENR6lFoQWIUePgEDiee4A3+TvXeY1M1JRWpAlZLpmECs-yONxDSZd6ZvkmP70lpABITPiHFC0qmaew2QGiwS8jkHrU2CPWGhFTRzAIXLfyLbnFbkspAD0g4Q1OFmkEskB3DYrGM7"
"9dgo6L6RcCZZhWeJtgrq2Ny5x8R5+kY5jWVPPgyVtF-8ncHZcFn1iORiTraZOjSFMj1Rw9fgxRyzDBRaSqRlj24ijVBroJhqsl4js9S6Gt+Zmu41a8wzgzy-O6wjjaD7PeRWqY4KMJRabhv-a1mYN0"
"9gDO5R9RDyFjD6QLaSEH2MgiciIaxmar8BOJDwcb8q5jmDeG65wMLEBuWz4q+0MEZFc7GQshdC94AcqEsZ+LbSElvQ6JZcXWLIf9rc0Fg9gVTlgO-yLQOkVi2oAXcipqvW4SMQoNROONIja4gAUNuZ"
"xRbUiNrA+hNChMmBsGSREfOFECNE8LTTrrBlBA1vJbCWseMCYSKikUI1C4yFsIceyhF2vshuCtruJFmc9a-8rTCO3A25GJYyUJLVLYKDkBuWbv1JY5K16UdBqqQWabXiQa+3x+EQch5jZ35pKPyNxE"
"cSDCDRJyFhckm0Zr9-NT2wBvFWqlQM00xXVYedzAa0tpg2bJSaHMU+AhDNrIX1mSUV+Rm-sIp4Ebpfu1+EEwO2mCi9SDBZrWwqDpcpZFOHiOZO3kPvGPyOThaLLpAlBKphNFoCGVHeHwoxdcrY0JMM"
"-8isyp6Bvcec4rlc3jA8HZEkeS4CoBy51slcF4bAoFkJdAxMj7cPlJdrGRy16UBoHitgGPA7ZFzFtioml12aBRfCQBYtCFhQDWRwHbB5NCciNvbHMN1F-3JKh1kT-wNk9m5xPE5MYhLG70evduFMBH"
"vsWDBFIeFAzJCCL1mV2VEaqL5suoMp4Ti6lMZAZd0y2ZGOOhhEyNtAdmN-Q4xFtG9hAaSTGbiytLApCxR1Fkikg97BWl2RPtpil4uWkNiYZWM-NfdRAMshM-Cm4Qc3mpZ2ZILCuqz+TqPEoDkf4Wn2"
"o2kM7A-gWeDhMGwlAz8bBSBqOw8v-P2NQiv3I04cCf2IaKIKoHoQg1KkUHV+WcEH-KWADAQbBq7d1mvuKCQfFRd96tMSPTo2cStVCslhABmvHnUEBuCk1I3-jtkFy+aBElnWBJZuRzTfOFZtY5NcPt"
"qXYWVrRsKPHYX-nccy8egv3JQBdOuUlXyh4Apa50-F-7duFPMx4cFGAySeKwBS06gi4yfIeGub9ZjwXF8JBZUHKIUAj+Um2xDHyX+ZvojVYWght5Wur6qzk8RK5cBwls3mwKheWxA2kmj9OwmsSxSn"
"bef+4miACFMfXxMUSUxm4MNyxh5pJ2JJWLRMN62ibxzoVySGtn4O8tQa5YlYUktLCKlZ-x+fHmKmBgmMJA-29hUCIYHiQo1P+lHx8PjpgC145mBFFWjqyBvsyyNS2SowE39GphGK1BqiblJAEgIKAF"
"gmLSO4YbQRL-sMgSS5YoBaE6EInjlQ2aJxYBfRbmwRYbwFX1sc8rGP-O0WBetMysLCz65Znwp0+DEGlxkcLdmkbMaSXJJInFqsomqNAcAtd11Fjx+FHpMiyoNKf7anMAbXx7YTEif87NItl2dgubV4"
"viK66ZJwVEJ-X5BiPQjA5viE1MYZakdiMKMixZxr9VFSNEWTfhymEMM5akYUbAMK3GdndclfARZ+AzdZTbDSNY9ZgaSTZDCkiPlhCwDLh-+Fxo45pT4RmaDf0cgGFJx+hRIAw1xXr9JaOi2wbDEw5s"
"bgHu81NkDtJx6ZnfR8fz4aQF3g0+yEqBW4I6XFLxU100TUEJvgrAbC4iSLQiapZUKCaV7RvRlnq-u8Qo12GsZWuLVAr-rZ75ve0UaFHFT2EHYnCRsWrWTiwVDfXlSVWPDiZZnDKTOc2BGu7oYH0fNd"
"hJ3Kc6gxuUtrtKug5B5Px6wxJhP6m8caT5m8JPNuBDYjBNCjsb6voph--Ug4jAndxRRFVbR4ig6kifrWb33UVLuEfHfKnlFknyQxNHI4qmwmJmYt1gHMbNMtbLNkWwV4GEy8ZLq66Us0ArRRj-H+v7"
"Xp0LLXu6hiaBfvaYiYgFx0jHY1RiH5CErKeU7IhcRhhmGuIRvz4hBtdt-nwYD8DZ8QQqQaky7I4eakAE9UE6yXuO89sswPC4mwP5npKBYAqnNoGpow9ER4EpywXq81jMlVY3AvetJZv-1ufmszGTam"
"kK7HX1v+R3zc-NXUZMZbtcARDXPnaCSF4ZoYpIve5So8ophPB9V77N6l9bXn6WumOz-+TV6NeIMaHOI6dR-MzSjYeBSbYvVnukJ23dMSOftyuUecIObStfpoM8yl7bmDnCj5qH0857JJ46s0vb+hI-"
"-B7qJBDlkwxpcfZUPOnOD5J9nS-jvE5mcmrw-ja3tbYGhLZTwa6Ybc4L1Np-scjiojbzpuVxif+tueUOKtvWkJLdpOCID81DyNhvTM7YEWsNEML9ODqoCAum7n6kNmKWHI-+NUA0xFUveI3jYrTNOQ"
"wUQftabHTkr01I2Q8RFxQM0aX9I7kZKSzfnzSvVb7W9GdESW5-8KCOCYKDdB4UrDzX6c+focNG2SYt8uaCmsbBhM2r21XcMrRBfUGeiJrXcF3lrjQsV-+V+LZdN7NyGy9WoU3uUO1r-+bpCXHc-fYJ"
"hYlMp8XXQGw7m8eoscitFUlJndpNf8yQTzOOygKHXZW9pPSNo4heiPnXZ+kSqk8oghjEy89LkdJ71FmLjk-COXOapdgh0KovFT+EVNv0auebTA7Eh-tePEMsTB3EaEM-1Jrhi2ox-IA00CMihJfIU1"
"dPaikSYVizqkMOdHHLhFUxh0fxIqoWzIRlLhARdMeAilKWVVMOotJ5q1GbxRL8JFAFVBo2hs0Qh881nXC5dv6Kjw2AtbENK3WB-6twP3qiVELjOERKv-U2x0phgUtHBouFRlsDDhk8BVJgrGkgnUFv"
"oiCJc53Wh3pHSrexjFlnFrcejCpfL6AFly39PTRGma4plqMyppGFFhokdBM7jDJswNbS7nTO9seihcBjI0Og1-B4jwzwOop3P0OZwkOjoPFDhggmPtsabMbPKBh-8eSg6eaJ44T-y5GBhuBilEBWjQ"
"99rEGLKfb7MfZczCmho9H-BjoIFLxp8eP7kXMI0ttDEDWylnI1y2i0BI5oRURRVl4zX-Ui7qFxsSTYGywsgSPpwM6Eol3RB45je7LhDUnx0FjkElLoAs4kC3xmDZIC+7lFuMuIfr05e+b-8u+H1Iit"
"exc2oXR-FmI1LAVdcgUTIgkE0oIwXOSRMQJyBRnMUyZpGcd3XZ7t4xX6tJBaGFbQbcwXI4YvsRX9vlG26x+WbQlek7KUw1odyswQn846wCNOjH6K-vHax+qF0IFJtbsr8U4FJg8L+FFJCDvoIJKEIh"
"xmS37E578YOCf3stgTVYN4Q758nQzWdcVENx4VfXPD1v+l8ThxJyhgZtuWG-6E9IGgVCCNd1IkJixY4BdCDOGLFt4bacgBkJw5ArFUToTI-YhRjWLtKgqdQFRigeUEORo+K7ATLQeHyW6eUu4QIE1p"
"UvnR6iZ6wm5ZNj2lqkOQ00vfilmyn-+fjFfKjaVeAKxSBBkYpyihrWUXTjQ6Akx8+MbxEUOH1NRCS0RxQ1cM6TutvhYhWx5fMRGjkxBsoPuRVsL2ID9vQOs9YzjbJZ0dDXWM8BS41gbuLRdhjvPHRP"
"AeB2ETgo1NiLUGp0v9qI+ugHgFWI+3BQhGFfWQRmBGAcd08DOcOWYNx91xJKaX5BbxJ6nkI9xIMMCuFSxApTwf+11Js9wsvmVZAX-lUUiODs06lfIm4p-C6CUIG9wqChpdmGEPynKppa8tiTHOfYkZ"
"6PMwaofJmEolcEKuwS+eJckJknOR8Rvk2D4KALrjFeII0xhvkhcuqbpOVuAeow2R49MtkoH-lTEXX2zMvChYqWQfdhEYCG6OMEEm5waHMRZwYmVIoZhiKJJUUhhM+5jw3B6sCaR3YWgzK9lBlgNLxd"
"AbmxH8TxQDZWLw1AaMNsqDJSQGBMUuV0w0YvS04TFe-ULkfThFViiLWsOw8VGBKRuA+1HwEI-dEyCc0PHZzcqXXWqiyDOuJWGkBm4KzJ61grl1nEHQgs9BWibE-l--F5Vwc2cTnwIQR-3pa2FQFCvG"
"iYEUyq2OEgnoXkgiOEaspzwiuzMsQon3AvY-7nrltOjM6pO5EkzzISncQ58lJc5GNGsz9pvs+3ulCJ9vAIePlp4-UFbdohBbHUGtBjLmngkt5Y-8+eG+fjpV8MNYAtSbE2xhnxGBwClgNjxGDgTmRJ"
"QC4qZiuQMsOqdxFTtOui+L2-YreNyFBnXcFmYoHV9fGC4mI-ysBDWEa2AbTjU1VRY40c1vmUlpcEeen2BUfrLVoYggIXJUaVLKqm3y0Uinp1p+pS3xE26zgM5Cij284FSUxsUhjv6sHPzUQ24Y3Bn7"
"W2l6I9La8CqipwRL1P3+xXLNS95cBNBf9TjMsaqHuHQDmI+OetdAssh-OBANK9YdvAeQxriOuM8zYx-4kRCCD63NNWDYAVgTmrJiIYthucF4Y9A8ZhkM7fDAp72ZUutpMAB2g+pHD03X46Ww0Ruedh"
"F9FL-8jqIvDvI0Pn5+wVZKzAjZcgLvqSEfBYNlb26GSj4YcLdU2IlIi0BIQO+4bI6Xpa-A7MLTb-xPWX8IFa8HAgsGr-o5gvx1uNM03bnu+wGEhkBITGcNnCcQLfXtrRaGQGzmvCtsiqAYsjAfMJn5"
"qdnfzq6gjglZzhY22HJMhkW-VUqpio8S6tQUFNYwzBxnX0zFFQUUKGkoqVE8f0fzOh0hDuWr6TFhv6u2bBEQhIGgFRJ9lxz7lArDrIQphIB3KjFNBeW2bNrAeBZ-xVQHmnOXhjZrqfBZoKsZgVan6O"
"oMF4PmJb1-Q6kKwGiLgGcbEXHoauKIPWoyFJhhB52KNUGpUbroOgCj-8n9cRDUgSYujOaMvgUdK6PiblSnZHCKvBCAgqa4IHEJRj4EhjcD4cSY9Lg-SI1iyrEyHmW34mQZREyAqlIa8BLmvE9bAtvU"
"iGFTE9dCibr28N79fIkFTVUu64Exp1HAiCyylOkGWZRyhaiIgiLLyEaJDKclQEB6GMLE5NT4bYHGmM4LGuB6ybYeUQIXfYtLxAMS5ARiiCkRSprC9LMZBoFAJ4SsZn8zprAWW1xHCdINO6z5GiOXGc"
"II1BXLFqBnEemZMz1JuWowFtZ8AEt97o7YzXUViI-h1GcscWx+d23MnmOEPAjVT+-oIyk77DR0nUi9NOG8wicEtll0yiYeDsBEQMwFFdXUmcBNaWtHUYQh-49FEdbOTsMuZ4CS0nK3EsQiv1lcWCwK"
"xmI5ETLBnPJYyKqB0P2Ed6CEPYXkPLX+V8qv9b8jJRHT19ntRhyK87xgHkYT+BvGmK+B4TFclgZd0kiJj0v-4Mnis1WNaChOYGDw3BLmTKK2W+yJ9tyPfvvAJKrK2tn6F1no7AigSpaKAmaTz+VK+r"
"vJJv5ucStMM85ICNWdG8H6Ki4DIjPY8F2AnMkv+j2OOdf2cLXSocd-EyGGl8JY9EYUNRY4MnGJkLDWKC-JkGssMiIXYFw0unE6X-By0lUrygQtGCl8JDIZ4YnKEpTxEVHP14LbUCPjqoPAcIvhBJYd"
"W90dq4amm+FqC+I2VP5uLn4Sb-8L7Pr7stNxpGTFQM9-u5CbhTyeInJrNqCRSVXpLu7nhZmbqE81WYiYZQvGdp0-bz7Xh+RmzGv-7GG-2LwIX1+yIbOW-rdIFymfdEnkqx1UZjqSQ5+AOGMFHc4OLY"
"1Ton1MXCTjRyjQNsrqbr44NGlAqP0ps4CMtuQqkcYvV1m-iRvq0BQPkdduZIeKtD7yMl8pTghcN8GEV0HPBdXF-vdfdUHO0p1mPE-wtJRJouNpBJmTMLkaWgiIRvmiw2CWsivBYLhxf-QHKjml5v4t"
"4eoa+ZoBRQQbXFARkILUUEB4ItOQuJ57eVTnaPsUk2CU0fJRE7gCcHEGim5kiOI3lrft4qGh-+zHCuZYNVJmDqEdN+Hnh4+6rVz5ExAiQ7Ve0VRlMzJFaiCMRFYLlmvdddrdKszJnkXUJ1P-ahP-hQ"
"J2Xq7gfoTX97jLTGY3YDoa-W4qqwVlh+vmicZrg1sFI40zkgKzmRFC8bUpYJw+bZfdNEBihP-Npngxb5wAYfpQ8NYdPKhPuzRSM8nlqGGtjmoI-FmYl5g0y20xowvZYILc6H87o9+g5GNPpUQX-aiB"
"aRPW1aDntGOtoFbADhrTcKBWUVtQZARLcOEdUlliGdX93AaqFiYhqPOoAYgEFCn4UkmYdIzlIm3pN0kp+ANB2k0pVMEzQVwhmNghyrm4AFpN1Z8aDVZSL-4uBk8eGxY1AxhqgXQmZ1m4lYCwuNGUHg"
"n8qOHvmQoH081IHoSwKKAXTcRzu-TywXC1UB1Nigw4sIrPxwvDiv5FE05D8bODrrNjsZNYCuRyss4faopiiXQQ6PTZ95-BtacKljRhbS-AlvjHxEIvU-cilSh-CDQ4AkYN4TVt5Dwsobo9iqv6psPz"
"Q-tV1XMaVwgaeNNF3SYVjfsf8zrQJ7tZeFTgjH-Aog56ShTidfhTc1Vq7SMSDeKbQPloVoLEApTo1zSUiAhnDfQvwpt+3LpVKZqgFFV4iPLhJjsicgxo1+uOWukVGJS8KqokDCF9YIfywBxt8xCZDX"
"ZGzTO6SV-6+IY9a8wZQPQ3CyshWjAdLZfKNkTB8TZHId0yhJI0NA4QQWfeaiESHiO80eXFqf2PP2Vd4tKizq4lOvaI-fhv4doy3AvKKG2-DHKjEdpweNxUxksFFTgYXJr89uZI+KfnpaFIg739e5+Q"
"aPjVqO+1ho4XGw0gOdgAxOs6WVBXqQTN+nh6FFQHNc59PCSM5ZzD5d1IhpROCGB2v+tye3XdfH61mVGf2c8UOJLXRvU3MibJjC2hUMf5Y5QmE7FJqIjOHBYKirjTGb+hwmMu2JIodenGIFqRuohkbn"
"h++VWB+N5jICofPEhajCSg2BmlMBwCmDgEsrydgW4DlJ3oT0rjon-q8RJ4O+iYdEFmBjLoVFy+UG0CMQVAGV1XZmo6Xij8olvoIvKbreQQfdcZrcefoP4-hw89K6mQzLYvKzMsRiVH9jYUecklTCex"
"ZftMVnIRVqbq0b6gdHFkVC1xFKcXDvMw19jWA3Qrh-3D6JkBg771HUJ1sgcBtaA2nyHV5mQ4lseE+DChcMkA5BbHmt+208RFSHzp41bUiTCwf9ThYFhk5NYzHOv9TFVAZBFlF7wUEOc3Ly0FNFOWgo"
"GmGs1wzmI5GMgHywBRtfpzp8LFRMseGjA6YEtGiBFUStuiExT7B-suEjKfBzyRlvjoN+yRAa4KhKJIbl8gszGU1uJhoVdR-+nikHg7KlGVBTdYrJe5P2EsMW4aeHugKlIZyqrpgUophX0sNXrvHZKC"
"I67sMvl40fA3-AVFuhSN5QO75GKJr6r-wJyY0U7TNcFszjvKZaChufmT0VEVMeaZZElsItlBBcU81mhYhuNoRHyxeakMrKfXnAeDGte2DpQ4hxbczhTly4uIYLTLDAkXxQ-hQ+jwD18nwmdjiNI0AY"
"Ov-D6cWg9PCgWk4X-5G+tl2gjYcU72sbwBBDtm8xZa6lqo4W8DyNHEt7oOGT0r6TnT2bQdkQRSUkZmNdBmbj03bTcrmWg77Bwf6ng4TvKloPIUfGyBjMbgYaTFDBJOio0Jg1QDEHSisoRoaUG+XoC2"
"rFmbrxxAcRMTOznZk4i+Avz77bhpqHN1K2nNVBIsIkW4ucxRuN70fK831N672RFj1R5T0edgYVD3eDMaOPjc3Jn6RLekrufjQg0AcPIW+FE4gj04jlUT4N-GTdbr4cqBhHFhB9zHG47IITUVBDjxE3"
"iAT+Rl7RbwfN4eDkmS2vPY6tMbexvSn4rTshdcmuYcMXz0+IhhaBkkfrDyRFkaEXn0OCTyMkyfMIWPA4HFaiNgU4mRAjZEfpVW1NIwVDVM1dFbRQcjh9RAtpb3a+e2hy8PvqQeyVi2jEyHZEBQLpc5"
"H79zMMR93UhmeEGsmJiW+vqZVD4R0FZ4bymZ7Xus1M9tLFUIu0Vh2ELqgbR7LRTP+kws26mXg2VsWIT6UHouan07okANlCjOblqNrlVaCmjAd3VRREKa33UzF5Gk9fgp9C0IpVrVB1okJILBtllOr1"
"eyuSLGkgPChIeYOz0+CrfSWcyrWFr7i8-i+O4PCmXEA1d+3y09+DhyWNzNsGdxNztNqw5GabT38JIvZ0d31sNiJYLxJyLYxOYLiqI2sdXjGfy+OHMN26mowk+KMGLiWBMznCqTGKC0Tbj62SQLA+04"
"auG+Q5Xa4ibRTiLZIJStQzBJrLFVsh7BDMRWzFct9RcxImZVV24yDYTIV8mNDGiY4QCcUZj9sxcOA1DK3NFUc9PGzV8PeTWJysdPZ6cyMXZ62fSdXFSA5WhnF6ITspkmoBMjJUciOn4uCGbS0d1Xsk"
"1l4GxriY-DOsmV3Z6RjL4WvkbX0LDBHXXcRgknIdNPW7LQjay6Ur4aXxCGrxBCiSDwe55ag4GelkxTmEvhIpABDVYfP3WCmRIX+WyMrP-nsni-vKPJmrK7eShfxUKasi91WhXwo7puE3WP0fDQ8BJA"
"w4Xe5y8YOwJcb6mK1sG8PJzkDRQhHE2JsGZ7nkGfItGV4zIIbCCOom5MiauuN+hxs8N7ft-c4sKqLeEQOuYBGTeZBUKVZ4HRZftNAH17IRtKjfdziWFNTwd-c7zlAvNjT1RPq9EkccBwCyADle9TCS"
"fhbqPZG38Ziz7weZmJCjvI7LRaLwND6mRvpDEThPiyZD5cT6DBKGkBLkK4ITfFyoQ5aIlQGzNHH4VCAlthiivGU5r7picOms6E7CoTAiGyUiImmKBvUZBAcXmN5zNJX5KP8VmRRzkLM3hx3l3ycGVo"
"SlCvQ3clbluKx-TXnOQxcJEcHF9nlWRsvlZNcIwNxkmdMXCC7ArWklWIIrOwgmyrsvZZCHjytDHOUGQMALhOsgDNfYaDTVkKkJ2W0EJjrCppwfIKmFgWSJEwOvFZkP12YxCkZvi64Ur6mJLwdAiN3k"
"aZgRedxyBfOW1YMaVnKLzduOOMpUw5n5Xj5QLysP0l1Sb3sxMYWpzmVxB1JR1ndeYyKy4Wh00ShcLzHJeyp0H5WOyEcWwYlrqkzg0Qtb7gKzAYwePz7LZGd2sfSEBVSrpGAH2eZgxGXiAMfZivKkAR"
"nRJU+kiATD2xHgafkOhw6QDs55fOxl6VVYFq8CxfbZFtckp6O3mk7uipGCpaRErPwuTkWFYWOlb+PSUpPVff6eIiwuUP5mlofrZ0zmttUumqs-IQbFbOA0-gpCLBB6a6eVX1F5WDBm0gIazJRi8wt3"
"PXQSwMrotnZZOelTjKIAe0U5F6r5fkexIGjjRqstiYlpLUOk7+iigKwpBuGtb4XjwyN6QjyVuRxyLMbffw1Ei47Q8XjdN0WaPDZb67LQcW2GJuznZzK6XkupyMoXOPM6LgsZUU6x1WT6vA2O2wbgvY"
"T1CcCUPHGEpBlQPX5bVLXTpWX6OAINkaksvgVojZGgLiUOuBZ9fo730EsVw9EnspkIoMLk5bWI1OInAhh0utGZTmmqVJoExr9fjPD8N3scNFO92-I5ObrY6VTY4iRP4ybmzePQsPwTGQwZR0ElESaB"
"0Oij9DQCKClbjbhIQNhPT0oZWxEtITrBxS50MTCyU8BBkjRwLeQAr1MBBXiVAQJAV+OkxpkISwSXnomBiCahJ0BgJaZarwcMah15Q2ZNGliWeeltUWxtxGFmDhjDSaTK1wHqLCBznZUQGijxEpjBQB"
"q43mJMdLoZbeqpEI2m7Y6AQDwmCvcyc1WXnHbbnYwqI8DEuf+4g2DkqqdzvbVng6LK9rAJJgS2PFhEKhc2GBlvhHEz2FoeEqkt8zwQkAQIIaSSz4KGw70sMAAJNR0e3vqNr6gzpY2qSBP72IjURDfQ"
"3pPsFBdQMMwN+qYW9zHp6-pqXgeTdT9FJY+r3cTlUiGCAZ8LFl1uLFEGrW7kB-3klFBMylsh4GE4WNCRkCHsgEoQLhe2rRSXgdTf0DUeNhNJYyIonoBO0jHRECKwi6y0dYpYXAqKJnKotJWjglPvuS"
"q8dVxkcKcFUzyU+Gj8IRpOx-fWsskRZrJDDWt-cFZbHQEiMegrioLcnfUaI81Oo+IQq7gjyuGmN3seJ6+Mp-s8YaI3XH8CiWtq78xLgg-0mQt+JjFZJ6mOHGi4ND0+aspBtJL5mMZ28qeBusTIgTgK"
"JPygODYee7OkD9JdzkdP3jBpWxyoHSyOlQnnFVpMHQEm9zmPtLBnsSDk2synRgsAWIwYjnA7GCR4sVRYyzsrEyB3Q++ieR2Wa6bxVNeHEXwBrtBAkeCqN1QXO3gZhYZYZizCP6qUlTMp4vz2i8RF8Z"
"jrLb3pIYFQXw9+KYS4+Xqg0VXtetu1p4mqo1JCRLRbfB4TzkaHfZ2rsd53Xl4oAkxsX5NqJ1S2LNzeq8HvI-B6Xc-RUrCGFyMYZJ0tyOMnR5kjPZViwrIGWaDuTrCwG0cJxyo+WwqDgbxwfSRiOxSP"
"665lJW+5XrtDtZwzTkrNhGKuEZmliUXQ1asktvoyOLb3VtyzTK8GCrpx9NPcekvaWpOHGMXWvBzgNIOOXER4vstcxue0tiCSwFh70JLRsEJSCCTJML82kIMh7avXFEzKBPyox5rwN2ERYDzYEHp4yz"
"lcCC9KkQYUxkdcwfmK8GrQxXcUWCoBmIz7WlOzmatcYlIFUe3jYfKwFJSZWLSJ8pNNX1G+oxqgLBvLWaxe1wOPRy7dXZKbjYStHXVXd-BQAPF6Tl4fnISzhKMZpoEO8f0s5koLdQ8p9TXzpH1MRbDC"
"Ez6iiTUHL2H11deHrDQQBgQaPB9Ka7ghxbCdtYCR0fwgTihkgEg44lLEPxOFYnHpwTEDtZ7mGjapVzekwUH1tfTUSolLrHM7ah0lBSlvJWS1XMK0VUSW4uh2J8A5Cw1us7LhMeVCcvAjY1Ewm7sAap"
"UtHtZfBReqc7LbasJxDQRUiQpVKMr8jEO9mJsjgBVRVZ4yg4x+Gw1xSo4LGk2csnI1eEmzBWZlRbWygZdB6v2nCyIBeILZ0JnQT6zBmlqj4kZrjvkM3guDnZ0PhR+JCZpBDKSmxS50tKLNW10YOlzN"
"WWtoTpdEBFy9Rmq0WbH3XgjMIz0NrcXYw4apSzjI+HisjWNFa1F-jw0JpcKhuApgSLkJqg5K6oiHguRFqc+GGXFM8TX4GGUyNyQZIFGTy+O0h7xNeJCabMaYmhlA+6kDkxxI5gAkZLtB1pBhSaRueB"
"kAgUgjkslTpCvKc-nK6EENvpmuTYXKYKhSC50Ygxakl4Ey6LEVAh8bk5qVFMAMauImEBGszEcRjsxkwo9O5eTE2kM7xAgpsf9nIsEgBSAVEQ+3pmBUx2VQ3RZckWQGOdHjwyEL68xxQUr0G4HHTXK3"
"kopOfiniYHIanIGdlDmpzTFSNSHzkUdYXS5y+oQALGauogkaUBE04ymycaMEMpHw+z-jI-dUY8jX1Xo76AKENlFfk6mxAeJkLd1Evylr28ZNCkuLlTytkf1wbcEhEMVQjkN3WnZRInZECmwBlgs3My"
"hD7gWXxCWkXAT57LsRns90t1EaycrBUOg1oF8GQUaCXFzhkUxoopQ6nM25-EStw0lBEphl5gWkyNrO7tKcT4Xq-+XftF+-3nysQMCwCl54d6EsLHQ0I-2n+LU0JrLu8vAMS-gf1IX1Ul9HF-1Oxjem"
"2XLEO3KzXu5So0nbWU70Qjy6KXJQz15Pe0y1ojNYG4WTguh5XPV8rC6YiwrMMPvZ9BBa-2OK+zoOn5z-wN7WLZOehbHIPryE5Gahf4l-u0OEjzgF+hS3DNSo72JsTr6G+NLq-q8x-O4HeyDDVQY984"
"P7L4XCfPujStTd+LjRGtSAU6VBFXkHIJISZqlodmZLanoIncLQ98rhxjD3P8bIXmYl-HN4o3miu5Po4VHJSPxv3dRHiQlIkJbap5yRuKwjo7rAcNH8gmfWFj+TB7D-sbCG8I1iJR0hycCxwJ+l501W"
"-h-Zxu8-jO5AL-F26zvYOYjFeD-czXzv70oA-8XDmSyMCtsyI8JjMSG+Xhfte2i+GX-H6FZeHU18LZWGIWd8XV-FqHrqAa8MYnJLSrEHizQe3aKOx0uqI1zDZfJ4OhE8Xsf5eW-ydAb8TFUOUu1top"
"msJBXUn5U33-T6vl0XdYuEAoFLMO9e87+zMWD0NS5mfbfP2Dg79-nBbyrKPICPwFC5vywjrwEx+JpSOdIu5tADpoZr+P87HPfgxcuFgd-42YTTBZFgkUDQh-ctyHo1mTNiQjCmKf9-gh2viZyIgiy7"
"ypf3MVIQCsjygxeVV5Wuwbelsi+BgP1f4cy+ycE2y38zUZkOz+hk2GxAXpfq+H+ftwUx7MCe-0eHelzelJO0-E-yYHi-rQyDchysikKgsSoNlKbVvNe-d7Wf+Cnw0Og8biRTyFtqRkf-5dSNWo7Ea8"
"-Sr1qYFEsFkzJzljVej-7GXzGFJBV3N2OD+J9jwPwMd+DTG+kO4mAGwahnsMtMbwp5168-qZWBPdxic0pJlTQMa9sf7ccMmBd2JhZr-FoIIJ0OMYsS4sij7tR-Rvp10LTkvXlMznAqIm3CGbyoC2aB"
"fU2Vccbrb3b4Hl4QiidePt8PNx-hx3ICjtD-zMWWtJ3+zYUmzQoJawDmgDX9vKSgS1BiIn6MrPuagm4zN4C+hwZaW0vheTjKTBdeQ8mFqvypVvCYCF6+h2f5-Uj8J7WNTdb9i9j4v4PRucHB+1tuh9"
"uiV2lO1DePKiEowuyWU5PDq1aoLq-OlsCS8S7l4r8ut2iRwRlJ-Kic7SRHh9AAEoovvmdSBoqddqQyHdfh4iHnP6VXzIj7vN-jy-9jKo-6rhWfwujQycnoK6KjFfJ1Jnm+tyhbwm5ylWBCBAQ0zi--"
"Wsiskhy5YvOKHuUJ-dyUWzEo1r7qZ5rUaOPU1bRa+3o3aigP3O5H3GgOgez2KHRWwMAKS4-oTUPBHprhb+Xj178PkqooV+D3JrRUf-amKpaWcZbg+1IpAX+TbVATEg8JDjIOVKylxNz6LIcf6s-GWM"
"nrf-dymB7H1n7tDjPQr2-qSsrM8XnfV4VW+36dwI0eIYjd7Au7XV-Wr-O-b-6dT62HRigirp7eEPxxT-m77AkQe3Wu26GozVRl+t43iVXKQLgooqbvc18pDQblC7TeX9J-Or6GgoUn4--39DynW6fe"
"OOhOdGG0bn4nJ+lV-0e+8-8firNrieD30jASg3m7ml-Jtp8H2XXxyOF5MklG8f2Pxbl3ESYl4vtJ6IyhP8rQW4P4v7sMT0cx8r-63V3pVSICPr89lbdbzZURhnR-BNaVH1p0PY2yqDe9PkXYdgzuaO"
"hq-9mWLLxAH-MsQFJ4n8Cz1A2ntrhbwQ3YKuJmrhbi06DUwCvRpqIwrav0XgfNjm2ZM0KmaL5fA-cx+S4mDY-e0qfLnxTU9gMF8magt83z3G+4ge++ZhSGW+v-o4fIT40hQNBCPKZrIpx1Ci-uYdsN"
"whhHdXVjpZJnnultP0v-RgxEKci4lRk4DmrI06+hqQWKxAW6zwuXyp+z355zPNqBanM7tLRh3MAYdjx60fi6Lv8PTIoXER9mKb-Q-qyMuKwcwXatIKLgfCrCDgZpsWYE4xv-wLmBUBv-mY7ybUyHL-"
"h-8nzR4hYosGA-Qmx1-Exh1AMnfo-U7n0Kh8tPpo7cTqbOp7bjJw+GkLSrz655g4Jog5yqpRUJnl+imaMnE-chKJSsLSEhsns5Wq84gJVWT-7sZ0gfNU-1ruJomFPo-wJn5vBvabIsmzWdmGtSchmi"
"2S2vhynIynk2hfNDuYn9DiyWHwcRJfr19ezLUAmI2y3Hkv9f4tEdKyR6M-1qbCP3GJYSUAx+1-Ivv-zIaTtdHlNuuxxw54mBxFNXWRAjfIkOVlb0-iKrAJtBBxLmj-WvPhwftRWJ1aCBeBKxVIz2KH"
"ficH8iA6HwIqfk7TYgk4CUVsuJtynwaFD7aZOgLYf7XAlJjGcxM+3R1n+hlv71LY1ij+jXC+5+jaxFEvKRs8K3YY2r5MbrBJdGtITfiedNxTG4J87piwcHHfoZr6jjke6DhkrZIpyB5z-t3pQf05mK"
"goqoql8tAutkQHyzTCMqAjLGP5-sq7TD4MbXSnRixiT3oBug+v1cJ69i6t+D1XiK5TxqJgLiccqyGMU1Jzo4uMgp89BMklwz+5dtZfR4W1+LIdfcZOMuT9QknEQmmwpbm6CUfoT8buymlVeQgAQWFM"
"Y5o6XSKPgLOVXhvwfCe1kslrZFXE4u41FPOtJb6H6nPLABGmrZSqnEeHRORXK9vw6zJlot4SVYxRYfT2OdPFgpPixrX8XEVdb49pqqI4EILNfssL7dMGQZNhBRpT-KxV-SoyapBL10HwosGwn5+TCe"
"JU-o4aEVrNAOfQGKVcjTCEXj9YRtEUxC2wZT+d8CQ0-3+xNCBAFZLYTEDtZscFKL+LnN9qG+KMFlXB9gFwjxrHSCQiXnoz59s264ni+J-ybUlCxPIUlULmrV52pP4MjddLIMxV-2YI7ryeNKmEiXmY"
"dXdZwDzP7Eox4jPcQE8qqxDaEzhghQZndC-qZKXkkvXk4btAlNHAcHPRwOBLZHgBuAP7rJ03E6yr6-VhxfWguY-g5Tyuep73PMod1aslkNTAplhiQzbu5mk-2MAHEU7TVJ0VLFiIMioYfN0gzxuCgQ"
"3+7qGE5i4yMXO+g4lFet32HKGf3MvEhDyN6tIQiWIJOoMNLY8SAqv4XB53CroNNCbAyqbf3e9rqSWddcmsh7iLmIIf8eL7ZnofKjO9C0MU0YbwvsFeYHMNnQcF0hmIANvmZThoegSsnWst-Jg8REfl"
"x7AEtXqdu17U7C1X8gwBCJuDfJsvdUxuu+xXez0Mk3rCA1UaOjwR2frM5bi9nI+jzwa05fjxE9mTEQyztoF0DKlNjmoKZhF2nzAVUqqZRZLiYLJ8MOS1Og4PLD6rq0sqM6-k-I3nk4p-z7KbyC2LyE"
"aJto6yU7PVhf59jqReu0cgESFwTAkWxdms3BASMeYU59PJJXX3tQCAsyjZSbtroJFn0ylJsUOzcNhiN6EGT0gCPIyphyI6VHC6F7TkcKhPRikWbO+30Yz-4NdA0zCaNQyn-rZpI3kZYJh7MZdkeTjJ"
"AocNaiFwTcPxsddmx-CNN+oCf+ZkaQhKGEHK-PpJoR-Jr2xd0BxJE7E0o60HzBj6u-Rpyf8XLRr0h-Ik4v3sfSWDtKKTgRUiHGlGFLTwrJE4CeKvyPdz33aNWWwcZSTDLdOiMSpoxjjLrgJRtCwEKi"
"r5iHuAu7k8R69YWyHH6vJ2ff8jtYSBILZyBrYgrQmpPks9KTkX8mPgs6K7Rfz1TqgiQWcgFdL0vg4xa+BVolXcZdpTCPwt53ImnODiX62M8SCs15b8Sy-Gq-08MGKy4kWHtqwA5ILUFxbWoYONjaUr"
"ISqCEwimTOycuPkk1AY6BPGVFz9-QVgGHZWg7ThXMnk46qDTI+YcxrsiTjh16LSIPwuFZYB6Nw8QynvkUP+pZ138eBazopf6fm4jw-DtqQOUgMjgQYmS1ol7Rp-+fmur-6mHOQgc6n9apD4lqkUB8L"
"V1rFbgY-i-K8KfmDkTp+ObtBUkuYzDWpr82egPR5KHBMhWeh1giGeLv9vgY3hvA2b6C4flVZCzyvxJTu-yMjUk2De1rTj-DXEQ+A721TZcEZDdJn9ApJt1Bo812PZgg84U-4mkf1CIjXCudqutSmig"
"eE3bijePagjEuK8zwsFQyaHyNiRxTRhWRcGPhP4qlDHq05ztO9pXy75vCwty7Tu3ayZq-LI0VVa926nDiKhljvrxSVD0shUHLcFSO--ZtaUbFAlMWg7LM6ca2p6tz-+JGp-5XoL8BNf5dY3TljuD7W"
"-+Fmz77BK03I4lZkdpl1x-Djf1J3M-o2Dy6mz770ZfAhShY+V2a3jTJdVUY1ekcYillC+7+DETzhMXhodjLtxzz2sgLbrF+iA-tf9e6BvP9DBO8RxMc0BdzaQ6r87L-Lt+blhcNK356bi8zC5bPSFE"
"fzsCIcXESS3yuwY1G3EDwxFb-Jh+ZgogDSJSBIdBE-3cBlQq+NHmvBpO7tD7xeThNvGVdZlT7vKngmEKryHTk11rqMyTbWeZ49vj5lAXr7uv0Nm9Y4lgDrfKMwGW8rrZjEIYq17YbRiUBTwM9FCs-W"
"nFfwM6XHSHUXamztGfg5nk72Pm-+ZL1-63feRytV4EaxNPfmbNMgvF0Gqh21FBfwtVy93zOSD4sObqbtTIVK4igTByeE2TC9DT9GTDX2BYJjY-VVOHwbuSrRPiT8ZwtYzqQpg3DcdELotfNFn0APRU"
"AjG+Z-lf8GUvvn2kF4ifcwVD9-kKQjoJbzoNikNsMLSxcxFQstwEC6keN9-o1IT3MWpS4cotnY0qSYPkZMCaqLX-5GE+MGQ--1tdgXIetfez+jtlDaxSb07-xcOrMwpcekOaH7HBsaVhQf5OroaTr8"
"K1+1GUH7dY5p4pnOs1EDyOSLQPKOkMJihznOT+tdvfzopuPlh2CSdAbjCcHcEz8IL-4ePCtsZT-GjJfJF3OQ14dvVvIqfXNyXpakFUipAVxsym9WkNYKJN9fCYHBUGfJy3uysKs5FgKEDFiPKW1THN"
"E-Mjqamcc5CXdi8K1XP7OAbgdj-ZwRww2g1hOVbcUaRLNbnF8VHDCLiWzsObN5EJgc4wtOxg3liRrvrUYUFz+TggQKOpwoa2AjVlPNoHfWiMPFtPDkwoBGZkvc1oS7INvOPoUFCBf+HSII1FgLBO1M"
"Ymc4MCJTQAGeGwNHg4watYoDSKBGqYONFUgnRlkEKnJ7UpgJHoIMRfOvM1sEO+nUdkrdKXI6CnmNQfY29ekKr7BhAYAdsiVQhPCizdUH-h48QejpXDn19Ezq3TwZ4kpiEmTSNmkMSAuzquenTlxiUg"
"cyj5OKlMRNKHI3Ad-+1HgrGiFwFpIJaKHCRUhJ4WFRGMAEQXsXGDIpTJx1-C87dRFmGbsXoeHeckjLUtORzTqGSnIiSl3g0r8+A-+HvgvEdufJ4VDpPQkxkt7u-ujkaIodmGlECeHPIDCvj61bYqvX"
"hjY6ATXGYGjFJ6Ykf8iaIZFryL7HpunWUcGIUQ9F0YhYmmqGKG-Qv+BlEUKnKkoTWwFiFENIp3CibT+FrXNaFWQeSgpVM5WZd4qtxFY5TAHcfWHgMujAhYfAivK+tVhbIxsi1kjnoGIuWE5w0rLQlN"
"Pe31ROWGP4iY4Tlxzxx8eGbKfArRPPv8sF7XRZxikHGnm1nIsyTVURpJP+BPiW7BmCgpcOqlSM4yg5X-SvoHLXSwLkVzLUPi0cTER+sjrV4OJhLU5EbpQZYOXskeaq4odfX8A94r4Wu-yeG+ZL0Iph"
"4-m85xaJi06+FkjUHHRcSIjnBIEEPiS-X2slAsj4CDNYQi0402ZlSUk3Fiw-2NFOvqWEl3Qw0yIMstfo4tpEFXkVh4P2OeWxsIZFzCQrblbMchKyIgbl1JHNvkKBxIJDZr2OrqGCKztgikybYqpRF3"
"srwCqx5Fb3r4y6tlHBK8Bf3hPzts0mumP1Bh1HfqcE-YJS8djnuVA6wF7Me0CZZ9XNw34MqzioKYTAqkxG5KRqmgDM+DjsLpRQSKbHwxMkPgJEE8ZaWDrRhGoWzlzWjJC8ewp4ZJU9dLXJAXC3mDPL"
"s-FIHDqj2x4kzkBW6042dugCa7wEvRypLUgpFw-WFR-n62QAGcZLhFkU2Y1cSkv5nCItB7WuUqE5KaACq8OwaBlyAs+BepgFUdF3H1YoEPeL1TyESjjq44y1-p9nLuDcSiDgbIeVwKGJHTpiXFxGfy"
"9e-tEQA4+4V+RzcOyagYp8cIEgOPQUEUKe0hKvoSP6lfUvMMsIlZJrRIn3NsCGCT1CKtGSOsS4IoNPYqj4kkLIf+lXtBjL-Vu-k-t5E7OCM5Hce5Au7LnVkFY0n48hzOxgTIpGJgpUWCRiiUYps9G3"
"K5klVxnwe9TyGqg36WfYEp49MuC8KxmYhxSoTawfQzCdAnfAcJ-OnXM13pAIw5PH2pEN1vhZaHAKSq0hDHXsNZsETqkH-uacBKp5chnpnGJXx9FILU8vKn4FcGiQBANn6w8K-JxQlYhNinFAQ1KV6o"
"VVoxqj2oEYN404SD4KAH-rSDckZ6TmQg2BXzKmsNLjGAISq2rZrHhRAmtkaxM5jIaIFkWEgNqWdHaxchjDmrVjl4FOnSrse6OhAnEu5mGnQqNSIGyuVdJEH-LwjN3kj8qntPx867jAhRxrqdcHw2fZ"
"qpdD+9M5H1I4TbJ0sBqUBpS6LDs7hY2PLcLNgBdLsR05DUNCmhUx6klmNclgZdGKgP-EowR5FNwEeDxEYjvuRYyeE1pBy84GJtTnjcDUsI1+WLSOaxYGjg4lVRKhsrQ0oAQTehuaa3S94hSKh0nU6k"
"N8+9LCUydG1ATA7DzEuEOFAriOh+1xz0sH37CpJ5m2Wlci3ABsxVQP9ekiSwDgkI4lxN-Y8ijRnCMJTxbPRpWBAZDnu2wIVdXnF0sOcucJYS8b2MbMxWEAdmtDIz56FJpoLGl19djYf5FVYwivo8EY"
"x5QXErv5kMxvBaG3OAeZ417CBFcAxpXQKo96vbWNz8HgM3v3eKbX86exJU6bXtgm-2bSNNcTUlY-PTcNlpklravzK6SjA0oYH4NcEIwm9NHctEuOov2ffpAhbxK93QeRng8Tb1B9VdweBEI5ZiE4Fm"
"-rZe9wt00HHR3z59aueYktuMHgi80bTCTz1PVh1QNJEPKPFocBHAvZxmHgj8PCnWkDkY7DkAwclmAHW8dpbHy71cDyThH+lHkCmN9pZDYnGhg+PYwoQpK9DP4c-NqN7LEWfBT8q2lyA4HEUeD18jx8"
"iHVpYTDHsmTJyfKsy5ZRkL2XGovwdP6N3mUsn+TETPhesosyu-S0rABORUFSjw85coOFjrLTEoj4uJMJluDHAF4JaYHB4tZGDTLzUIgIFCfcg1TAQd9SuTR-TwefUCjt-TqCJkZYsRYeK4o6APp9sH"
"WjQCuOFbnV7zLgEse1rhSUnMYdxLCUp8DlYcIVSmlpAXINwlYMhLBt617jY914UsXA8KNKAzOQRInirFCSgw7-+TkikjBFC494BkEWzxxhJCIF0+K-fq5gCvbBh4jIg5uVPPuAQ41CtY4kN-xoPIdK"
"wUubn--+tsXA+u-zq5KXakk6jADxrhLAwormQLY6kK0w66Viz6A0BXivL7HAnSGelf6GJZxyFiND0TStgBkAeY6xehzIxfIJY9VxMUyikUTW0Ld7GzYkNUiLEKYNJj0sMM0Tw4gLN41-RWA8KUys-I"
"BwlXqzJ2Be6GAGGhMCEJBX3IV4p+txh4yRAuZgKgjVRaHVa9dDNJ8aSrXcBrRESl71ciJrksivLQg8VVGjk814Ojw8+8FDR5+7GRz1AwWDKx2WHCjDf-yct-FypwKParAAZJ4GMDKoQA0UtxuBmKtW"
"YDi02hDQuHOFpJTTjEXE0qjEs7zE4A1Cy8HYqg+9-4kzMpZtI9V3TYDAFm41gHLP0w0vMBKYadGxDUKzARNDMmSdI7qVKtRYxJiy8szM6IgoEK7Xv71VGRN8klTN0CqbuDBbnkS9mjP45Ts8jgRcbc"
"XN1qt6RWot8VcG1Yc+n39LBl6HRHVgW5gGUwBnxWBsD6ElmjWAQhai6u89DwawL8zrjeXb-88HA+P3sriz7sr-7M940XmdkWNcCBMawcSN+nj5+nC+-elkoDeYumbYrdCryoUqrU-z9L+vs05Jlu5E"
"diflr1JWZTqIV4uzvA2YSqtrdWHyUxEMXPLxuXdu3tPSP3gu-yc8LGIa-H24tsBPT+7oOayYQ52CAD2OgHE3mYmhONlcuN+OVfUskk5GHBYRY28OBeH7ZnnJjLLoZs+FHbOFWzKgWsade25SpkXd0v"
"Hs7sZN-D4f7a2llE+ZgzNbGnn-g4kbnIgd3TWY51Pjra6Wz2GOE1VwYuK1mfKVHkzPX9xDKxYGRtJCIuZz02t+DRwRX-xZulwxevjf92CNCo8jRrHsEQNQe7Fje87C58zRTqi6FvY2QIprnEZE2jPN"
"vTc7kyqaz1uUvKFMbnUspu8b6LPs9gqTkAzdSkHFrxUqt0YrZ--q7sULJsPJWs-NmsUr3NhMouxxDvu+UdmZuD9SBv+MF-4oC9DmP6ROcJhO9L-Jc1t6frCVqPW6EqVjn0vnOc8bpDfngrfsu4lPnf"
"9ePl8LNe40ho7k+cegRt+J-5cPVMFyYGFgveXgF6nRtVN3Ro5sJ16Ot-h06iHazealjmRehYw4w1H0qq07ywc1mdN+40Jv2tbGAmGwm2Y9j+Tk4Kn+J+vuyPRBht-ntjVp+5w9Z2owpmwTWtXxZ2tZ"
"xHbGWTtJeNvg5UIDamEfzxvnzp2FNMWauUbitI-Wg84y916mL7fX3xo-PrAhc6fK-beLG-DBuhzP-RzUa69I1bhSertj2GMhKciZqjI-HQL4mX6Oc874kP+KunjeIpPqiK5AUz9+B5uFJgDWbKPAwc"
"aHVI1Ph5ud+kB-8c5mqLY-Mj9p-q5suygtdPYRXCDiF-OM6m2-JyuTuYFHPQalFyoMcIKPDLOhv4UmTZJ8Vw-Iqm1NW1MXaiz1JAKpSDjVJsq48irFECs7KEwR2wPPjQN6wuTNAe8fbwZAXx+BTQLd"
"iy+PElJtWyq6gQmAxvryZc6N1bTFcTKC2laSkFSCHKjdaTkhp1oExLIomSzR88QPlBuGn5lMMnGS1sTTaMybgfSnDwTGBi+pCHSWVBhxwLE-gQAc+MNEnWXkxgMbKHxgIFPSow9g5ghJAyOKNCRLXj"
"4+losY3m4kWPKgFNOcSFlJAVVwuHiisNPnV0Fsx54uT-4EW0Sjl9iWoP08+FcEGkBEYcO4QMxySpc-50rMmbMRGR5MVXgTiELEIcff6WLe5udYDuRAJnhcEDSRJBceiCb4nUigw6G3KsadwUHKFR05"
"IGI4mhZwGrOKhPjYeXVZbTyZjIsx1Hd8QpVRbuZllx5on72fRlInBts5NnELDgyjAEHkVrf7cSSBQZ83U4hgXhYx6uArxC7FQ-DzRN0UHulit7AUIqrOlBOWSgfFuEo4MImIEvY0O3fsUSICKxNeND"
"o1QY0yb46jIxQ+ckIZjIGgcSLK6NCKksQIlW5F3syrcuWXFTZUtd0urN0KeNW1YmjTRS0f+VANgS+bi2S35HAmkmIQwE1EgaDSY2JAKaf-BiN2MRkymVaguXRnK8DHX+T0vOyZPld2ERxrV5IFYfma"
"fmQrxpPIUAOr0IsrIKRyJk0BXi07x18UiCuHOvKlLAn+lXw7DDYHKpkZEeQ5l8LESNvewkccGn+xh3sNUU5a0saRDBVqCEQIZ2Jju3CEmUG7lwshCNImhh4h8lDlqJXxIpWDDenVUx5nlL2F-zYtoA"
"xhwqdKN0VC9dGymZh5eDnWxhcFfzODbhDqCaUhdgJCRyVRJVgsOXcFMqbzLkKEwSdCnWtfYwxWDTddjy6E3laXqZWnPqfE37kWYoKtj-GnFXsaIrAP6qLIa3V2KD1eN6oGyNBssHj6fb2CSsnSvEi8"
"reeopKwtOb24GC17bmMzglYddFvZ5JPzaQfTukPan7Xht1V2npID+38bH4Pw-c6KkH-Hgo+HVIndmOsOvL8mqkA65WyZdCQGhtIgZS-ybt3ixP0W2wv4MM910IKNhAa9OIRo7cZ3i8xR4O0c69mwo1"
"K9YVXsf8ULxLeaUWmTvt9vj4uh1n9PBG-9+yjzZu5vuPUfH4+mgBo-Pihm8kJuDwGNQjV572J2WrlFzyf-+GdiWSKM9NHLJ+r37v1yeBn-mzaZeXqqLhHmkyrkBYcySpEH-VqgXVNvnC7Nt388OPdw"
"dOWHh3K8Q4PLY7UU2QHIbNig4tCTVbV-0Z50E3LDVQM23XKSKnRjRo2Z+JZi7rLckuMG-wIvXz+5G1SwfNrefsiv+COh3391ffgQEYznDjyox5WBAMiafm1dXPpfz5QAfqukRYxsStcTzmSK8Hs2Dv"
"H4QikGlLbD5KQKl7lNwxJJvMz6JBYTW2JhxsGkPP910Y+SLBs9arm15fn---4ABlfv5UHwfDLJA04FXFwomg1DmqYStj9SrGE--vj6xKUMqujol7Pj27k7iY-RNTB5s+Fa49lPUYzCVeAThYCf6thf"
"JXL50Oa2HVRZh6+z0aPN1EWhfA8dywAjoPvYaENrg7mVptq-i4pEHx6tOCaBf1AJGArs16DGJtXx7ZOv9k59ubuEt77jUfDQm4ubtjy-PtEXwb9XmiMCwMjhgMwE6HyEwcK1-Q4svhqfijCLvvvcGY"
"GpG3hoLK0-TTas7OsTNbedbrzZgMrCgAYsSzZ0LeKcu-UkpvRZcZuTlo8n+fg2lMHaHwcrt8-9XfxhteS6aJJeK1WFf--8AAsGNYGsUGQvMhxC--8lMDgIvxKpdk0mPNHU1sOeMIhsz2EFFy9idIOW"
"M623Ml58OHgKQesBHiw9cRxnbw8mT38IkpzuGwMVsWFy6EYrJi-JpQAWU8G+ML5O6FPBytHgVmKDOvHTYzokOPkqWf4sUV8XAaGgkQCbLGv-g7P+qXQ+GJY5Is-W9szPFLoYZGiKPWqEpwD-z4JGGl"
"foXxbBtKLOqw5XIRg9Jy+GHM8m+IgvhyLLE+aboPYkgIMsSC83jwgX7xpIZENx+Oyj-Nh6Ja+veYMjfX6eBDlTp7WSoNtwD-x8Qbyh61as4pQ-400yQWxADAkwB1ssiPeR4UrG4PQnZgnNdkP8tQDz"
"qWiasAvfL1i--x29GgwTzEjFYuwnND0Zf--Fy8E5oGH0IL3+fJA3PdpRJXJZyUnKAdD5dyckfyb4si0-gVtqNNx3xkKH9F0tKVB+OHy8FjEbr0DiSJZT3-k8XowDfdSSfg4+b9UCnQOsZs6CYFCLTN"
"sN+LjWNGo3U8s1oHIbuACoch3F5ETpg1sJkYAVHHaojTec8RCsYyW6a7J0U9sAwzWILgt17mmv6L-m8--+y9Jq1HRCj+nlq2KktR5VJUwvq8JftDn0ohHSQQy3K24xx6Yc3IAN4Ji+4vYQdyZcyfhW"
"6JnH-igWvEM-65qx+P4+3OA--7-PVqB-vcC7VpcUeHBQv4f-7svuxPLisPpNfbqhQJ9Q0Xr4c81h0M738sOUbw8X5uAZRtLFSFdMiANY++3inwejZqq02sw6CvfxE5pgX-8WrjqJfDKjQaaMLw-KX5"
"k0bXVFQMI-LKkmlfTnb2bIbnf8JJ60k-G4J8ClI3fAEtzFsrLyPHUG3TB4+XX1qxVhpxWHn6Pqx-45MIrqGkTsYs3Lp5qc-fktFzTnomd0ez2ao1L3WhhtwmUpBaicqq3QeLwBpGjUveINVzSZ5ke3"
"0WAiIKTFfl30siX3z0MOLkseAZ--2TVrfN1--fMC--v-DqxDmdoqqJct+zQjT+T--lq8PQyUGLMmh9dWEm9O8cvL-HxQ0Ys8D7o7S2Lu9M-DjUr0oaw7rjrC4n-L4JME6LoleP1AITmTXTudlk4-+T"
"1acjD8+edmuroev4G7U1Rt02FAaK-1QaMR34amxy5T+B8lxZJ7DQM4okhv+CCxr0ImR4NTRhPxTIaFn1eodIqNnFRdlb6sP-wzYh3YFf4VJEKVssl6Pdx6YFcFAQaHz+Hro2v+3aTB40EWciPM7UOO"
"VSDzIv-o18zQ8gjV4Mds-Jd4rT1x+LKz830VNcjRwRc+LrkiSf--o2m08-E9WEG-l+pOrqSHlFMeSJEp1IMpaf5syvQLSElTwJz52rRH0xiHDyu9St421FJq0umFNVuhkciEZQSpvBEqk0MLS3612B"
"ey7ODB5O2ONCAtqxjKl60O-du8qmYZUS0bkYfDR+qy6GHfwKMAaKgPrV8GOG4eEXRpKHJL0iFskfgwnNixk9HghZGaPNEoonEQLVAJHLenGkjS5eTiGJXF+dX9aRYFLQELppI0Gg048qfxsLAR8ObJ"
"KDYSX8LMo03vyhpflloc0OIjoYJUjq6NKAp9CWAWTpvdpzYsengVhhYPpHPm8TBia0NR4WDN0Kl1Km-uw6oaFU7AB-Jzk0Ha+1mRxIuepQhybqN3F1DRj3cON+AAo0VKsxWRNubD3i0ZJjxIME9sti"
"HridNdjTjODcb+RkjV4Ph3h14KLD8fy6RbOXO+KzFzQ53ksCLDumoxKhA9mzFalB2uNVQ1huDDxcex0UaZz7JC+Jai5G8Pplo2ysm4zT6l7AkwBICOCM9kYkXLi3v+-n6yOy0k5DgpxxYPjVn+XXji"
"5JWrTWq03cft9zwz4uf9MJbG3yM7DcN0ACeKDQ9lH3qLnl---NDXdgK5Y4teO2rb8WVmU9Geq1i0RYuPmsYKzBakDXyoBf8XZRi11+5qQZcPopCj39uTjo4VOSWXdxOQyAEtKrpTys+O2dLV0VAsGT"
"nrn8Np82d1SxeDGmCcD73BKw3+GAS-BuzosnfnC7tcjpn174I-njC4ZNVNV6+A4jnz40R+R4lVikX6GLNz5W2NJE2Rpz+IQi5gG5K4KgNmxh8nQekFxh47qKz1LI2clqoWNiJ4YgBRhQ9dNHGKXtxx"
"zZoF+jKVzbtfxWIrT8-76ION2zlnZ1reGIqwI3TDoSXsP---AALRIIbYfxSwIsvLy6fBP0LuqGLj8OiRNu2QI9bALVhRWBgK-mkkcXXB62kAwrx8KvHs4JsvN0FMNZF+BvMgucOVXJpk4bs1m3T0S0"
"JeHbppiFTxDhEBMuDac1tjDRnid2bhDLy7EM7NIQsyRvTt5-BHd6eERRHp5ejKDPaIyZqwgyGNVEjKePgw8lDXGdAJZdZzgDa3CFrrvHwSpzvydxqg-ADPbHfFoZFCODEVG4lXBhlowhm9UMWAG32X"
"dvn0SEJuALPqY-d7XNhDac2-DuarkYVArwlRY9yxlpf2MNwf--8sl-QBnoBhvx9XZjyz8jFwZqC3JVhLEXYx5HILXUgioWpPFKDgKi+FrV8WTw0Xz8nLPl9fuVt-AATpILCrcm1JMvhfLj1R5rLtEs"
"Pm1yXWZytCJEnR8l95DS9zNbgn4-+qHPgs1AUACBD7eZ0eXb7pNTt0QKsCGJmsAmoF5KJSbZ3QG1YAXz7ImqFBIwyJiY0nMWJlbDFtlQNVCYu+OtErnEF5dlp5K4FMdxh8Xcp2TSC5xhtHEKnTFR4P"
"zQP--8AA18givUQMmXerwBo0TijURLmiFCvuRvGQCgZERszhVZwPPYfdKokskCl6PoIgFSODyl8zF3y4E+FFQMMxx1Ro5a+VF4a0eU3R7TgZ-NcBFiV+P-9sjF5VjnlxY5lWiSNw5DtK+Pjgr03ZTs"
"s5m3664cypNpQkLAM+BeIpf-hySzyrfjtb4h0SbQ58dguWwl3a--8N5-ZkILjVV-DMHoya2ScsY-UTiT8RP4+YtbtN2vJQgUNZnScee8I3dJoVzIGI7k1wI2CAph4u8ECpKlzpKVcEajfljIZUZUeq"
"zIsxdt3Bgd3FVvyIrMq7ydUJSYu3PZoPpnwA7HcTdeiNFIOYeEljD145s2Ma7TGo0Exkx+KqzsxNMlqz-gw1Ii38-HVDZgzTn--q9muXD-A5TpJdHzaqhUG7--7tXZ0tPquw0bHycsE+TKTJwQsMgy"
"KQEmswtZ4Yl1GoxEYAhT8uUYNc--l3SFHtn9kqPZIUjkWSUYOWmX-8mLxYCvggDRQ69qmWMqbJ15UZQYX6b0lpbuyMbDiG1vpmSJmxg6VxeJiBfiuvGohYg4H5rBMVAzH4+3eWSrWzMN7Jk8Gzzw6B"
"28M6EGSUnNts7OPNfNdtAQMSHx47Jkz-LUAS4RokqTOtdoIkhhLzE-o5vArdQjPrty51MrBQMKPYGzdGPWiqaZ8Pk9OGPHI--9FlU--6+f-wd0L-T8mThH5OlrLRW9sJeBb0f-4sH1czTCBhvsfp48"
"AtaJlg1ZuO21AJTQFMM0bOGLuzoI9zDyCMWfKVzv-4cktnPr0zs2ejadKxYeVtohR-81nfxIvqw2oas2HbrR22Z+2uBCUM-yW20SfbzL1tarS+SgI1WfyIsF6ol22YhcFp4eN5MJXiiEFRbMgy9E06"
"IAVeJ9N-hwax24UvCDHSq39AGSTh4kVEUEsWPz-r-FFqdWUnh97bUSh0ge43zy70GW7t38Q3kB+DZIVbsgWzsMhdgHo3dFDTQ38OrN+fXMbP-4bK3-D3f2ZUf-k9PHaN08D7ZioOmLnnYev--NMxd9"
"V16WvQ+vBhASiPXGv5+LNo4hgiMzQodnZs93ZUHbSHDewc+E-wP--7-pyNcDfj0puPf5nDW92frTYIUb56+zQgejFVlovvH63m7c3H483LrKgf--VFzRSOfyNa-Stqc+M3IiY9S9s42oJ2wTHcBjI0"
"+PdaN0zDw0+fvCBzPiwX2bePdY5+fqFXq8vosDYheGGqunotmYbTgOxH6--B7aeJ-i8YcXqWTcTBKI3NPmxs59lv-3aKIWs11d8ZeO5C2ytF83wYvhv8HWxUfHi-5YXJ4ZHPl--0aitTKpM4j-B+RJ"
"KbVvACxeCeWupLvjyaJuGA4vZ1NquYpWnaZicqjPGjI2dV-Xhjw4+DuglCxOrPhWTZw3W-9Prg2XRQgnY52dZbZCfSgyKgMHNKC9tUoqer4IhhZIuPLDtYhcbpbq+Y5AlwcV2e-RKvMoh6xDNA4p8D"
"ABr39qC3KocKuWxdWMfnUOhSoqpYPj6BuKCDCkjpoxYvUzLaYsN7FJpy4DtYUvq6zcdSvKkvY2+XOv4wW4OvwSIH65FNut-xf--VYqq0m8EkS3brw5vumPWbOlHZ5MeIWbJlatCYuoUCaXhD-6PLZU"
"ry+VQNDyeHEKNl2UcFuoGTGAwbnjQTDRrF8Nl+nFkgRZ8tMx9OPFNqzj1nHQEr47hPW---wADbd8DBRxdsF92TiPt4o7z-FmdWTfzyAPJliIpQ10RkyhWbqbERKxsQwZhe7bTyWzz5ZwhbzOoxFvXC"
"oKagYcWgz4fhSLUUQU0BCjOia2rRFYT19h3XIOSdCjx2i8KI-msxRMdCrHCFFWo9mBXGTrrjsWuGVgKqKZBS8epK6sOPJmej---gAFPwp8OE-ivHVaOPRi1zO5ZlmK1d1908hFKW1lBq9IXE0C-4rg"
"ciqTwokHXuzQKA+DjgQbYUBWKvTubBpZTMjPWnr1ZpsEtuiiA87fXfbMdLYplF4Ycg3if-+vtgLs6PLYNknUA4ipVZfdzKq83JBL8mI1TZj9MukUmLdx8Os4SX63iiWAfk5uDngqqumWg6wes4RSkQ"
"J8koRBGdJ8OVerAyBV57whlTK0RMe4YJpT8UYEAMiKvBEoTIKYOG-pgrxRBuJeT6aQ7hnrrwSMTTMsLkwtw1MuZUgpz5rn1f-80MlpSWNEDbmw9uHui9zH0SwBdtlFDOFhY7loNUKrsTKi--+ccTnP"
"kdRFk7d2Q4A822W67ahYtQjDxtpI0jPzIpFNLnxzoEl8d2uJRywW0ZTrkCfaH28io1uf-+XPPBgS9OUfBwrz06PKnS6dTorr6oFPltNRSl+6nQporxZMGECLO7BzcRj5skfJGfJKKlKmN6VgaJlJb+"
"PPEQHwi+GXQGDiElwYYyVzM6Y1OoQJSOjxRBWCk6YAzGRFhh8VrHVr0y1Yk6vyVUamcbEz5ukOpWLcOrGxD2bzI8efjZuvEMfVigvCMhvqKz2vAycA+FP4pSEMcpZOZtLqAPbD4QP+LUx+k6ruKJT3"
"yU647Mv--9tPk9aFjk32cT23ywcONVhQW9MidN0Xoe2wVXy0eXdxskmhT0AqOVpGXv--RLbwx1u+sHCakKsXTwg9nUxubH4sDL7J0S-Ud915pu7zZuOgksdldPeRqDdXKGwYB8O+8JQ3sHmLgXOc90"
"S7BmIdkQ937ZViK8krFYimUrEdjdiSx9sazinkUlitsIUrDlkCbKWaKtJxH0qSfL5wmFU3cKkpSbPYHKrcJHXRLnQZHJybgB8C2qzDYVHx2M3LNpuj26IUeZfJN4vVtzJav811YJOK-MZ-uz8OtV3N"
"ziqtL+WhJXCm-9XHt62O+SjPvdPbFciQIpsmrZIIlkSR8XSCf58Gfx87BMgYcATJxYQV7---AAKVxWbse30RGc8I6rEwwjRcs3j-RF22KPp60CKCvgunlTXVccqMwJS---DFXSK9XYoY4UElt5SVcd"
"2IgMqhCyU4gEASgCv0Y3GdKSLp6tcqFgb5t1psmuBdl0DqzReCUGNTdfbfwrstNViCcALzfPsmNb+Ryw8TLFkD0qXCj8sQxaoP4d+kBzgcGi0OE69tkHMBPAbs9dDVk7YpovfuiZqn9tFY-D2f8lcv"
"+f0cMaHo7G+ogJijjqt1-8MPNnUWwSbbXg6LEiBAroPjyXCXDII0VEizg0-fs3l7Mbz6BF2u8fmf--4ABfds6DXj8OxRy6Oldd4YGhZroWf+efzZk-69Q6ea3u5LMLPbOzSAYWhK9F8w4-x8pjLGmm"
"+jAOhNH8CGG1GE8UK4IEFiEzdNAOOaYaqm1EC2vi0V3493TAfnyEKT7N0Ne0XREPgwtMC6SwCo2Z4vdhn4EfKojdDVBpX5yXQbul3lFDv-Vm0kO0F7tmYaxNc0UkWQufZ-Lo152-D4+OAjHRGzy--+"
"mav0+6d6OxH9tvfjw5tLZbCFj7ECijj--gn8fU7L9Mq-I6OKgvnGZ4cHp0zidmCTRz7ByObTHJgBANdUyVdoFAaX-z1TsPJ4vz-Cv05PWsnxWcBQtLb--glcuUv6LyDOHJwq4mnwYKPBzgqiYu-lzj"
"q-w7AGD3G4yZLoUDN4Vogm6X2Uywtt-Iiy-hsCXWQDR69o0Lof0acl0GD5sOGHYYjVSk5KM7Uh2DQ4GTFAgrCVKoPg-D-NSEypGnC6FtQCKBM9Tbr+vsS6LH-+rZsZF4urltBgin54XnprwUP-5MHg"
"xIbeXT6JPzW6der--+7ddLb3eSt67quD0uyCtL5kLx1Pca+pjZZbZD3Uf5SClJOaEdJi1JYV0GYbpUTjJSnPSlZFjcow2ujgNG6vXRmUyxJlkumrER52YiYRxLh+agayg095emFdCL1EnOqgN+n9tY"
"InXaPrq2v9DiMquYnRxvPwxPP6SJ30OqU+CFJNV8jlQFzGQybS7pTVLEUk4PpBiJEjJMcjBzloBEKKKFuCYeejgm6cjbBpdI7uVMUKvlBEpaK5rTYg712soMZ0hbdZewvsEgS7B32m47ta7B2+-Q18"
"Lr-kcNuq+O0c7YWCTYabYAcxCPcQJ4ukxpTuYPR1EiHSJMjq-PpKakR7d4ozh9xjblbY7X2pDK+1y04UZDHyUrMMHE0UmVbn4IqUswVKapTFJZFPjXCdiGLfKqv0oPCtmlWOMplOS1TVTRqVIdMLoJ"
"NKIVf2pfEyBCWpedS1LSZaxxLdb5VcSG6U0qadEpTxph8iJFOapfRRBvdUm72wzMfItML1sWxh3xwoQ5VVL0vqQqPeqlSsplMmd4evxRvSp9Rmnga2dCXnnUheNyUznQhLIolLU1T0LVGpqp5Gf-BE"
"3cqhTnzf0IPaqCmHEidOGJaVKelaYESqRT5JX2KXXhS5KVpU2PJ2MiQc64oql1f3Jc5i-xH7pFHW1kiWLngOeNyqjtn9B2L-kVBOd51QKcpbEqYdSFLU-F-oTWd3Iy5MCEzUKmVB5UvO3ElW2eH6JZ"
"4rf-FJS+iNSKolNc9qnUQJOs9dESKJUrk3HxLPqOlsb-83-d54plLgjHAh7pLDskRMs8Xkap2AxzsXLKlyYEwLYmBbi1Rx-1wzcLbUvkp+1JsiXyUVnoVghYpa4kQZnh---hjxyA";

// ------------------------------------------------------------------------------------------------
//  The network of strong mode (format: Big::readNetwork), written by tools/embed.py
// ------------------------------------------------------------------------------------------------
extern const char CHESSICAL_STRONG_NETWORK[] =
"";
#endif
