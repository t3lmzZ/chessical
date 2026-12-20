// =====================================================================================================
//  Leorik 1.0  -  single-file C++20 port, multithreaded (Lazy SMP) with a big lock-free hash table
//
//  Original engine: "Leorik" by Thomas Jahn (lithander), C#.   This is a faithful port of its search,
//  evaluation (tapered PSTs) and move generator, plus:
//    * Lazy SMP multithreading        (UCI option "Threads")
//    * shared lock-free hash table    (UCI option "Hash", MB, only limited by your RAM)
//    * one .exe for every x86-64 CPU: the engine is compiled 4 times and the fastest build the CPU can run
//      is picked at start-up (see "CPU DISPATCH" below)
//
//  Speed-ups vs. the original (search results unchanged): TT/killer moves are never searched twice per node,
//  pawn attacks are tested before any slider lookup, rook+bishop table records share a cache line,
//  the hash table uses large (2 MB) memory pages and each child's TT bucket is prefetched during make-move,
//  per-thread search state is cache-line aligned (no false sharing between threads), and on Windows the engine
//  opts out of power throttling (EcoQoS) so hybrid CPUs keep it on fast cores even when the GUI is in the background.
//
//  LARGE PAGES ON WINDOWS need a one-time permission, otherwise the engine silently uses normal pages:
//    Windows Pro/Enterprise: Win+R -> secpol.msc -> Local Policies -> User Rights Assignment ->
//      "Lock pages in memory" -> add your user, then sign out and in again.
//    Windows Home has no secpol.msc; see the "large pages" notes of Stockfish's documentation for alternatives.
//  The start-up line "info string Hash 1024 MB, large pages yes/no" shows whether it worked.
//
//  BUILD  (MSYS2 -> start the "MSYS2 UCRT64" shell, once:  pacman -S mingw-w64-ucrt-x86_64-gcc)
//
//    g++ -std=c++20 -O3 -DNDEBUG -static -pthread leorik.cpp -o leorik.exe
//
//  On Linux distributions whose g++ enables hardening by default (Ubuntu, Fedora) add
//    -fno-stack-protector -fcf-protection=none        (about 2% faster there; MinGW g++ normally enables neither)
//
//  Do NOT add -march=native any more: the baseline build has to stay runnable on every x86-64 CPU, the faster
//  builds get their instruction sets from the #pragmas below. GCC 12 or newer is required.
//  Optional: build_pgo.sh makes a profile-guided build (same results; measured gain was within noise on my test host).
//
//  If the .exe starts but crashes as soon as it creates a thread (old static-winpthread quirk), link like this:
//    g++ -std=c++20 -O3 -DNDEBUG -static leorik.cpp -o leorik.exe -Wl,-Bstatic,--whole-archive -lwinpthread -Wl,--no-whole-archive
//
//  CPU DISPATCH  (printed at start-up and in the UCI "id name", e.g. "Leorik 1.0 ... [x86-64-v3+pext]")
//    x86-64-v3+pext  AVX2/BMI2 + PEXT slider tables   Intel Haswell and newer (your 13450HX), AMD Zen 3 and newer
//    x86-64-v3       AVX2/BMI2, no PEXT               AMD Zen 1 / Zen+ / Zen 2: PEXT is microcoded and very slow there
//    x86-64-v2       SSE4.2 / POPCNT                  Nehalem .. Ivy Bridge, AMD Bulldozer family, Atom/Silvermont
//    x86-64          SSE2                             anything else
//  Override for testing:  leorik.exe --arch=x86-64-v2    or environment variable LEORIK_ARCH=x86-64-v2
//  (an override the CPU cannot run is refused and the auto-detected build is used instead)
//
//  UCI extras:  setoption name Threads value N | setoption name Hash value MB | "perft N" | "bench [depth]"
// =====================================================================================================
#ifndef LEORIK_BODY
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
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
#endif

#ifdef __FILE_NAME__
#define LEORIK_SELF __FILE_NAME__
#else
#define LEORIK_SELF __FILE__
#endif

#define LEORIK_BODY 1

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#include <cpuid.h>
#define LEORIK_MULTIARCH 1

// ---- the engine, compiled once per CPU level. Each copy lives in its own namespace and gets its
// ---- instruction set from '#pragma GCC target', so a single g++ call produces all of them.
#define LEO_PEXT 0
namespace leo_x86_64 {
#include LEORIK_SELF
}

#pragma GCC push_options
#pragma GCC target("arch=x86-64-v2")
namespace leo_x86_64_v2 {
#include LEORIK_SELF
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("arch=x86-64-v3")
namespace leo_x86_64_v3 {
#include LEORIK_SELF
}
#undef LEO_PEXT
#define LEO_PEXT 1
namespace leo_x86_64_v3_pext {
#include LEORIK_SELF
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
        { "x86-64-v3+pext", leo_x86_64_v3_pext::run, v3 },
        { "x86-64-v3",      leo_x86_64_v3::run,      v3 },
        { "x86-64-v2",      leo_x86_64_v2::run,      v2 },
        { "x86-64",         leo_x86_64::run,         true },
    };
    const Build* pick = nullptr;
    for (const Build& b : builds)
        if (b.runnable && !(slowPext && b.run == leo_x86_64_v3_pext::run)) { pick = &b; break; }

    const char* forced = std::getenv("LEORIK_ARCH");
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

#else   // not x86-64 GCC: a single portable build
#define LEO_PEXT 0
namespace leo_portable {
#include LEORIK_SELF
}
int main() { return leo_portable::run("portable"); }
#endif

#else   // ================================= LEORIK_BODY: the engine itself =================================
using u64 = uint64_t;
using u32 = uint32_t;
using u8  = uint8_t;
using i64 = int64_t;

static const char* NAME_VERSION = "Leorik 1.0 (C++ port, Lazy SMP)";
static const char* AUTHOR = "Thomas Jahn (C# original), C++ port";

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

    bool operator==(const Move& o) const { return pack() == o.pack(); }
    bool operator!=(const Move& o) const { return pack() != o.pack(); }
    bool isNull() const { return pack() == 0; }

    int movingPiece() const { return flags & P::PieceMask; }
    int capturedPiece() const { return target; }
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

inline int LSB(u64 bb) { return std::countr_zero(bb); }          // 64 for bb == 0
inline u64 ClearLSB(u64 bb) { return bb & (bb - 1); }

#if LEO_PEXT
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
#if LEO_PEXT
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
//  Evaluation (tapered PSTs), incrementally updated
// ------------------------------------------------------------------------------------------------
namespace Ev
{
    constexpr int CheckmateBase = 9000;
    constexpr int CheckmateScore = 9999;
    constexpr int Midgame = 5255, Endgame = 435;
    inline bool isCheckmate(int score) { return std::abs(score) > CheckmateBase; }
    inline int checkmate(int ply) { return ply - CheckmateScore; }
    inline int mateDistance(int score) { int plies = CheckmateScore - std::abs(score); return (plies + 1) / 2; }

    static const short PhaseValues[6] = { 0, 155, 305, 405, 1050, 0 };

    static const short MidgameTables[6 * 64] = {
       100,   100,   100,   100,   100,   100,   100,   100,
       173,   227,   144,   189,   182,   228,   124,    75,
        82,    94,   111,   115,   152,   150,   109,    68,
        65,    95,    87,   102,   104,    92,    98,    59,
        52,    80,    77,    92,    96,    86,    90,    55,
        55,    79,    77,    70,    83,    82,   114,    69,
        45,    80,    61,    56,    64,   102,   116,    59,
       100,   100,   100,   100,   100,   100,   100,   100,

       106,   248,   280,   272,   326,   196,   291,   178,
       224,   255,   369,   322,   319,   360,   307,   289,
       254,   365,   342,   368,   387,   423,   380,   344,
       296,   322,   322,   357,   343,   378,   324,   325,
       292,   313,   320,   317,   333,   326,   326,   299,
       283,   298,   317,   317,   326,   323,   329,   290,
       277,   254,   294,   303,   304,   325,   295,   290,
       214,   284,   251,   273,   289,   281,   288,   278,

       275,   319,   255,   290,   292,   289,   316,   307,
       301,   344,   312,   314,   354,   382,   347,   287,
       316,   357,   377,   366,   355,   374,   364,   334,
       330,   337,   350,   378,   370,   373,   339,   330,
       327,   349,   345,   357,   365,   344,   341,   336,
       333,   349,   345,   347,   344,   359,   347,   340,
       339,   346,   348,   331,   340,   352,   363,   335,
       304,   331,   318,   315,   321,   321,   301,   308,

       504,   520,   493,   517,   519,   493,   489,   500,
       501,   506,   538,   535,   545,   538,   491,   507,
       477,   503,   506,   506,   495,   523,   529,   488,
       452,   473,   485,   509,   501,   512,   475,   460,
       445,   456,   472,   477,   483,   472,   490,   457,
       437,   461,   465,   460,   479,   473,   475,   446,
       435,   467,   461,   468,   476,   487,   475,   409,
       460,   466,   480,   488,   489,   476,   447,   454,

       854,   910,   921,   913,   955,   939,   928,   926,
       881,   867,   910,   921,   898,   961,   936,   948,
       894,   896,   916,   921,   939,   969,   954,   960,
       879,   880,   898,   894,   907,   925,   904,   904,
       897,   881,   897,   896,   904,   904,   910,   905,
       890,   908,   898,   903,   901,   908,   917,   911,
       872,   893,   917,   906,   912,   919,   903,   908,
       903,   888,   897,   915,   891,   879,   875,   858,

        -6,    46,    33,    22,   -26,   -14,    14,    12,
        23,    11,    22,    20,    11,     5,   -10,   -25,
        23,    22,    30,     6,    10,    29,    28,    -4,
        -1,    -4,     5,   -12,   -11,   -11,    -5,   -38,
       -15,     8,   -18,   -40,   -53,   -36,   -27,   -46,
         6,     1,   -37,   -73,   -80,   -54,   -20,   -21,
        12,    11,   -10,   -74,   -52,   -20,    16,    18,
       -12,    44,    19,   -66,     6,   -29,    32,    24,
    };

    static const short EndgameTables[6 * 64] = {
       100,   100,   100,   100,   100,   100,   100,   100,
       269,   260,   245,   222,   230,   218,   253,   274,
       183,   190,   174,   158,   145,   141,   172,   173,
       124,   117,   106,    98,    92,    97,   110,   108,
       106,   102,    89,    86,    87,    85,    96,    91,
        96,   100,    85,    94,    92,    89,    92,    84,
       106,   102,    99,   101,   103,    93,    96,    86,
       100,   100,   100,   100,   100,   100,   100,   100,

       225,   237,   268,   249,   258,   250,   220,   190,
       254,   273,   265,   283,   276,   261,   261,   234,
       257,   265,   293,   292,   281,   279,   264,   246,
       265,   284,   303,   302,   302,   293,   286,   266,
       265,   274,   296,   305,   297,   297,   286,   263,
       261,   277,   281,   294,   290,   280,   265,   260,
       245,   260,   271,   276,   278,   262,   258,   239,
       246,   236,   258,   264,   261,   262,   238,   225,

       287,   278,   286,   287,   292,   287,   286,   277,
       290,   295,   304,   286,   296,   288,   294,   284,
       298,   292,   297,   298,   300,   304,   299,   297,
       295,   307,   308,   308,   309,   306,   298,   298,
       291,   298,   309,   314,   304,   307,   295,   289,
       285,   296,   305,   307,   310,   300,   294,   285,
       283,   285,   292,   298,   302,   289,   288,   271,
       275,   290,   279,   291,   289,   283,   290,   284,

       510,   506,   516,   514,   512,   507,   506,   505,
       508,   510,   507,   509,   497,   501,   506,   504,
       502,   503,   504,   504,   500,   493,   494,   495,
       501,   498,   509,   497,   499,   497,   494,   499,
       498,   501,   503,   500,   494,   491,   488,   486,
       492,   495,   491,   496,   489,   486,   488,   482,
       491,   489,   495,   498,   490,   488,   485,   493,
       491,   499,   500,   500,   497,   491,   497,   480,

       919,   932,   941,   942,   940,   933,   924,   941,
       895,   935,   936,   947,   971,   932,   932,   907,
       895,   913,   917,   958,   957,   935,   927,   909,
       920,   935,   927,   955,   971,   950,   970,   943,
       892,   945,   934,   963,   948,   944,   948,   931,
       906,   887,   924,   916,   922,   926,   923,   916,
       899,   899,   881,   898,   900,   888,   880,   878,
       885,   890,   885,   869,   910,   886,   900,   878,

       -71,   -40,   -23,   -25,   -12,    12,     2,   -14,
       -13,    13,     6,    10,    11,    29,    19,    11,
         3,    14,    16,    10,    13,    35,    37,     8,
       -13,    16,    19,    22,    19,    27,    22,     1,
       -24,    -7,    16,    21,    24,    19,     6,   -14,
       -24,    -7,    10,    20,    24,    17,     7,   -11,
       -31,   -13,     3,    11,    12,     3,    -7,   -21,
       -56,   -39,   -25,   -11,   -28,   -14,   -29,   -51,
    };

    // phase interpolation weights, precomputed with exactly the same formula as the C# original
    static double PhaseTable[Midgame - Endgame + 1];
    static void init()
    {
        for (int i = 0; i <= Midgame - Endgame; i++)
        {
            double phase = (double)((i + Endgame) - Midgame) / (Endgame - Midgame);
            PhaseTable[i] = std::clamp(phase, 0.0, 1.0);
        }
    }
    inline int pieceIndex(int piece) { return (piece >> 2) - 1; }
}

struct Evaluation
{
    short mg = 0, eg = 0, ph = 0, score = 0;

    inline void finish()
    {
        int idx = std::clamp((int)ph, Ev::Endgame, Ev::Midgame) - Ev::Endgame;
        double phase = Ev::PhaseTable[idx];
        score = (short)(int)(mg + phase * (eg - mg));
    }
    inline void addScore(int pieceIndex, int sq) { int i = (pieceIndex << 6) | sq; mg += Ev::MidgameTables[i]; eg += Ev::EndgameTables[i]; }
    inline void subScore(int pieceIndex, int sq) { int i = (pieceIndex << 6) | sq; mg -= Ev::MidgameTables[i]; eg -= Ev::EndgameTables[i]; }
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
        removePiece(m.movingPiece(), m.from);
        addPiece(m.newPiece(), m.to);
        if (m.capturedPiece() != P::None) removePiece(m.capturedPiece(), m.to);
        switch (m.flags)
        {
            case P::EnPassant | P::BlackPawn: removePiece(P::WhitePawn, m.to + 8); break;
            case P::EnPassant | P::WhitePawn: removePiece(P::BlackPawn, m.to - 8); break;
            case P::CastleShort | P::Black: removePiece(P::BlackRook, 63); addPiece(P::BlackRook, 61); break;
            case P::CastleLong | P::Black:  removePiece(P::BlackRook, 56); addPiece(P::BlackRook, 59); break;
            case P::CastleShort | P::White: removePiece(P::WhiteRook, 7);  addPiece(P::WhiteRook, 5); break;
            case P::CastleLong | P::White:  removePiece(P::WhiteRook, 0);  addPiece(P::WhiteRook, 3); break;
        }
        finish();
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

struct Board
{
    u64 White = 0, Black = 0, Pawns = 0, Knights = 0, Bishops = 0, Rooks = 0, Queens = 0, Kings = 0;
    u64 CastleFlags = 0, EnPassant = 0;
    int SideToMove = WHITE;
    Evaluation Eval;
    u64 ZobristHash = 0;

    inline int signedScore() const { return SideToMove * Eval.score; }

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
        Eval.finish();
    }

    void updateHash()
    {
        ZobristHash = (SideToMove == BLACK) ? ZobristSide : 0;
        for (u64 bits = White | Black; bits; bits = ClearLSB(bits)) { int sq = LSB(bits); ZobristHash ^= zPieceSquare(getPiece(sq), sq); }
        for (u64 bits = CastleFlags | EnPassant; bits; bits = ClearLSB(bits)) ZobristHash ^= ZobristFlags[LSB(bits)];
    }

    inline void copyBitboards(const Board& from, u64 mask)
    {
        u64 keep = mask ? ~mask : ~0ULL;
        White = from.White & keep; Black = from.Black & keep; Pawns = from.Pawns & keep; Knights = from.Knights & keep;
        Bishops = from.Bishops & keep; Rooks = from.Rooks & keep; Queens = from.Queens & keep; Kings = from.Kings & keep;
        CastleFlags = from.CastleFlags & keep;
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

    inline void playBlack(const Board& from, const Move& move)
    {
        u64 bbTo = 1ULL << move.to, bbFrom = 1ULL << move.from;
        copyBitboards(from, from.White & bbTo);
        EnPassant = 0;
        SideToMove = WHITE;
        Black ^= bbFrom | bbTo;
        switch (move.flags & ~P::ColorMask)
        {
            case P::Pawn: Pawns ^= bbFrom | bbTo; EnPassant = (bbTo << 8) & (bbFrom >> 8); break;
            case P::QueenPromotion:  Pawns &= ~bbFrom; Queens  |= bbTo; break;
            case P::RookPromotion:   Pawns &= ~bbFrom; Rooks   |= bbTo; break;
            case P::BishopPromotion: Pawns &= ~bbFrom; Bishops |= bbTo; break;
            case P::KnightPromotion: Pawns &= ~bbFrom; Knights |= bbTo; break;
            case P::EnPassant: Pawns ^= bbFrom | bbTo | (bbTo << 8); White &= ~(bbTo << 8); break;
            case P::Knight: Knights ^= bbFrom | bbTo; break;
            case P::Bishop: Bishops ^= bbFrom | bbTo; break;
            case P::Rook: Rooks ^= bbFrom | bbTo; CastleFlags &= ~bbFrom; break;
            case P::Queen: Queens ^= bbFrom | bbTo; break;
            case P::King: Kings ^= bbFrom | bbTo; CastleFlags &= ~BlackCastlingBits; break;
            case P::CastleShort: Kings ^= bbFrom | bbTo; CastleFlags &= ~BlackCastlingBits; Rooks ^= 0xA000000000000000ULL; Black ^= 0xA000000000000000ULL; break;
            case P::CastleLong:  Kings ^= bbFrom | bbTo; CastleFlags &= ~BlackCastlingBits; Rooks ^= 0x0900000000000000ULL; Black ^= 0x0900000000000000ULL; break;
        }
    }

    inline void playWhite(const Board& from, const Move& move)
    {
        u64 bbTo = 1ULL << move.to, bbFrom = 1ULL << move.from;
        copyBitboards(from, from.Black & bbTo);
        EnPassant = 0;
        SideToMove = BLACK;
        White ^= bbFrom | bbTo;
        switch (move.flags & ~P::ColorMask)
        {
            case P::Pawn: Pawns ^= bbFrom | bbTo; EnPassant = (bbTo >> 8) & (bbFrom << 8); break;
            case P::QueenPromotion:  Pawns &= ~bbFrom; Queens  |= bbTo; break;
            case P::RookPromotion:   Pawns &= ~bbFrom; Rooks   |= bbTo; break;
            case P::BishopPromotion: Pawns &= ~bbFrom; Bishops |= bbTo; break;
            case P::KnightPromotion: Pawns &= ~bbFrom; Knights |= bbTo; break;
            case P::EnPassant: Pawns ^= bbFrom | bbTo | (bbTo >> 8); Black &= ~(bbTo >> 8); break;
            case P::Knight: Knights ^= bbFrom | bbTo; break;
            case P::Bishop: Bishops ^= bbFrom | bbTo; break;
            case P::Rook: Rooks ^= bbFrom | bbTo; CastleFlags &= ~bbFrom; break;
            case P::Queen: Queens ^= bbFrom | bbTo; break;
            case P::King: Kings ^= bbFrom | bbTo; CastleFlags &= ~WhiteCastlingBits; break;
            case P::CastleShort: Kings ^= bbFrom | bbTo; CastleFlags &= ~WhiteCastlingBits; Rooks ^= 0x00000000000000A0ULL; White ^= 0x00000000000000A0ULL; break;
            case P::CastleLong:  Kings ^= bbFrom | bbTo; CastleFlags &= ~WhiteCastlingBits; Rooks ^= 0x0000000000000009ULL; White ^= 0x0000000000000009ULL; break;
        }
    }

    inline void updateHash(const Board& from, const Move& move)
    {
        ZobristHash = from.ZobristHash ^ ZobristSide;
        ZobristHash ^= zPieceSquare(move.movingPiece(), move.from);
        ZobristHash ^= zPieceSquare(move.capturedPiece(), move.to);
        ZobristHash ^= zPieceSquare(move.newPiece(), move.to);
        switch (move.flags)
        {
            case P::EnPassant | P::BlackPawn: ZobristHash ^= zPieceSquare(P::WhitePawn, move.to + 8); break;
            case P::EnPassant | P::WhitePawn: ZobristHash ^= zPieceSquare(P::BlackPawn, move.to - 8); break;
            case P::CastleShort | P::Black: ZobristHash ^= zPieceSquare(P::BlackRook, 63) ^ zPieceSquare(P::BlackRook, 61); break;
            case P::CastleLong | P::Black:  ZobristHash ^= zPieceSquare(P::BlackRook, 56) ^ zPieceSquare(P::BlackRook, 59); break;
            case P::CastleShort | P::White: ZobristHash ^= zPieceSquare(P::WhiteRook, 7) ^ zPieceSquare(P::WhiteRook, 5); break;
            case P::CastleLong | P::White:  ZobristHash ^= zPieceSquare(P::WhiteRook, 0) ^ zPieceSquare(P::WhiteRook, 3); break;
        }
        for (u64 bits = (CastleFlags ^ from.CastleFlags) | (EnPassant ^ from.EnPassant); bits; bits = ClearLSB(bits))
            ZobristHash ^= ZobristFlags[LSB(bits)];
    }

    //plays 'move' (generated for 'from') into *this. Returns false if the move leaves the own king in check.
    inline bool play(const Board& from, const Move& move, bool prefetch = false)
    {
        //with 'prefetch' the hash is computed first and its TT bucket is requested from memory right away,
        //so the load overlaps with the legality test and the eval update (Stockfish does the same)
        if (from.SideToMove == WHITE)
        {
            playWhite(from, move);
            if (prefetch) { updateHash(from, move); ttPrefetch(ZobristHash); }
            if (isAttackedByBlack(LSB(Kings & White))) return false;
        }
        else
        {
            playBlack(from, move);
            if (prefetch) { updateHash(from, move); ttPrefetch(ZobristHash); }
            if (isAttackedByWhite(LSB(Kings & Black))) return false;
        }
        Eval = from.Eval; Eval.update(move);
        if (!prefetch) updateHash(from, move);
        return true;
    }

    inline bool playWithoutHash(const Board& from, const Move& move)
    {
        if (from.SideToMove == WHITE) { playWhite(from, move); if (isAttackedByBlack(LSB(Kings & White))) return false; }
        else                          { playBlack(from, move); if (isAttackedByWhite(LSB(Kings & Black))) return false; }
        Eval = from.Eval; Eval.update(move);
        return true;
    }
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
    inline void addCapture(int flags, int from, int to, const Board& b) { moves[next++] = Move(flags, from, to, b.getPiece(to)); }
    inline void addAllCaptures(int piece, int sq, u64 targets, const Board& b) { for (; targets; targets = ClearLSB(targets)) addCapture(piece, sq, LSB(targets), b); }
    inline void pawnMove(int flags, u64 t, int offset) { int to = LSB(t); add(flags, to + offset, to); }
    inline void pawnPromotions(int flags, u64 t, int offset)
    {
        int to = LSB(t), from = to + offset;
        add(flags | P::QueenPromotion, from, to); add(flags | P::RookPromotion, from, to);
        add(flags | P::BishopPromotion, from, to); add(flags | P::KnightPromotion, from, to);
    }
    inline void pawnCapture(int flags, u64 t, int offset, const Board& b) { int to = LSB(t); addCapture(flags, to + offset, to, b); }
    inline void pawnCapturePromotions(int flags, u64 t, int offset, const Board& b)
    {
        int to = LSB(t), from = to + offset, target = b.getPiece(to);
        moves[next++] = Move(flags | P::QueenPromotion, from, to, target);
        moves[next++] = Move(flags | P::RookPromotion, from, to, target);
        moves[next++] = Move(flags | P::BishopPromotion, from, to, target);
        moves[next++] = Move(flags | P::KnightPromotion, from, to, target);
    }

    inline int collect(const Move& pv) { int old = next; if (!pv.isNull()) add(pv); return old; }
    inline int collectAll(const Board& b) { int old = next; collectCaptures(b); collectQuiets(b); return old; }
    inline int collectCaptures(const Board& b) { int old = next; if (b.SideToMove == WHITE) whiteCaptures(b); else blackCaptures(b); return old; }
    inline int collectQuiets(const Board& b) { int old = next; if (b.SideToMove == WHITE) whiteQuiets(b); else blackQuiets(b); return old; }

    void blackCaptures(const Board& b)
    {
        u64 occ = b.Black | b.White;
        int sq = LSB(b.Kings & b.Black);
        addAllCaptures(P::BlackKing, sq, KingTargets[sq] & b.White, b);
        for (u64 x = b.Knights & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackKnight, sq, KnightTargets[sq] & b.White, b); }
        for (u64 x = b.Bishops & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackBishop, sq, GetBishopTargets(occ, sq) & b.White, b); }
        for (u64 x = b.Rooks & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackRook, sq, GetRookTargets(occ, sq) & b.White, b); }
        for (u64 x = b.Queens & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::BlackQueen, sq, GetQueenTargets(occ, sq) & b.White, b); }

        u64 t, pawns = b.Pawns & b.Black;
        u64 capL = ((pawns & 0xFEFEFEFEFEFEFEFEULL) >> 9) & b.White;
        for (t = capL & 0xFFFFFFFFFFFFFF00ULL; t; t = ClearLSB(t)) pawnCapture(P::BlackPawn, t, +9, b);
        for (t = capL & 0x00000000000000FFULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::BlackPawn, t, +9, b);
        u64 capR = ((pawns & 0x7F7F7F7F7F7F7F7FULL) >> 7) & b.White;
        for (t = capR & 0xFFFFFFFFFFFFFF00ULL; t; t = ClearLSB(t)) pawnCapture(P::BlackPawn, t, +7, b);
        for (t = capR & 0x00000000000000FFULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::BlackPawn, t, +7, b);
        capL = ((pawns & 0x00000000FE000000ULL) >> 9) & b.EnPassant;
        if (capL) pawnMove(P::BlackPawn | P::EnPassant, capL, +9);
        capR = ((pawns & 0x000000007F000000ULL) >> 7) & b.EnPassant;
        if (capR) pawnMove(P::BlackPawn | P::EnPassant, capR, +7);
    }

    void blackQuiets(const Board& b)
    {
        u64 occ = b.Black | b.White;
        int sq = LSB(b.Kings & b.Black);
        addAll(P::BlackKing, sq, KingTargets[sq] & ~occ);
        for (u64 x = b.Knights & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackKnight, sq, KnightTargets[sq] & ~occ); }
        for (u64 x = b.Bishops & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackBishop, sq, GetBishopTargets(occ, sq) & ~occ); }
        for (u64 x = b.Rooks & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackRook, sq, GetRookTargets(occ, sq) & ~occ); }
        for (u64 x = b.Queens & b.Black; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::BlackQueen, sq, GetQueenTargets(occ, sq) & ~occ); }

        u64 t, pawns = b.Pawns & b.Black;
        u64 one = (pawns >> 8) & ~occ;
        for (t = one & 0xFFFFFFFFFFFFFF00ULL; t; t = ClearLSB(t)) pawnMove(P::BlackPawn, t, +8);
        for (t = one & 0x00000000000000FFULL; t; t = ClearLSB(t)) pawnPromotions(P::BlackPawn, t, +8);
        u64 two = (one >> 8) & ~occ;
        for (t = two & 0x000000FF00000000ULL; t; t = ClearLSB(t)) pawnMove(P::BlackPawn, t, +16);

        if (b.canBlackCastleLong() && !b.isAttackedByWhite(60) && !b.isAttackedByWhite(59)) add(BlackCastlingLong);
        if (b.canBlackCastleShort() && !b.isAttackedByWhite(60) && !b.isAttackedByWhite(61)) add(BlackCastlingShort);
    }

    void whiteCaptures(const Board& b)
    {
        u64 occ = b.Black | b.White;
        int sq = LSB(b.Kings & b.White);
        addAllCaptures(P::WhiteKing, sq, KingTargets[sq] & b.Black, b);
        for (u64 x = b.Knights & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteKnight, sq, KnightTargets[sq] & b.Black, b); }
        for (u64 x = b.Bishops & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteBishop, sq, GetBishopTargets(occ, sq) & b.Black, b); }
        for (u64 x = b.Rooks & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteRook, sq, GetRookTargets(occ, sq) & b.Black, b); }
        for (u64 x = b.Queens & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAllCaptures(P::WhiteQueen, sq, GetQueenTargets(occ, sq) & b.Black, b); }

        u64 t, pawns = b.Pawns & b.White;
        u64 capL = ((pawns & 0xFEFEFEFEFEFEFEFEULL) << 7) & b.Black;
        for (t = capL & 0x00FFFFFFFFFFFFFFULL; t; t = ClearLSB(t)) pawnCapture(P::WhitePawn, t, -7, b);
        for (t = capL & 0xFF00000000000000ULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::WhitePawn, t, -7, b);
        u64 capR = ((pawns & 0x7F7F7F7F7F7F7F7FULL) << 9) & b.Black;
        for (t = capR & 0x00FFFFFFFFFFFFFFULL; t; t = ClearLSB(t)) pawnCapture(P::WhitePawn, t, -9, b);
        for (t = capR & 0xFF00000000000000ULL; t; t = ClearLSB(t)) pawnCapturePromotions(P::WhitePawn, t, -9, b);
        capL = ((pawns & 0x000000FE00000000ULL) << 7) & b.EnPassant;
        if (capL) pawnMove(P::WhitePawn | P::EnPassant, capL, -7);
        capR = ((pawns & 0x0000007F00000000ULL) << 9) & b.EnPassant;
        if (capR) pawnMove(P::WhitePawn | P::EnPassant, capR, -9);
    }

    void whiteQuiets(const Board& b)
    {
        u64 occ = b.Black | b.White;
        int sq = LSB(b.Kings & b.White);
        addAll(P::WhiteKing, sq, KingTargets[sq] & ~occ);
        for (u64 x = b.Knights & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteKnight, sq, KnightTargets[sq] & ~occ); }
        for (u64 x = b.Bishops & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteBishop, sq, GetBishopTargets(occ, sq) & ~occ); }
        for (u64 x = b.Rooks & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteRook, sq, GetRookTargets(occ, sq) & ~occ); }
        for (u64 x = b.Queens & b.White; x; x = ClearLSB(x)) { sq = LSB(x); addAll(P::WhiteQueen, sq, GetQueenTargets(occ, sq) & ~occ); }

        u64 t, pawns = b.Pawns & b.White;
        u64 one = (pawns << 8) & ~occ;
        for (t = one & 0x00FFFFFFFFFFFFFFULL; t; t = ClearLSB(t)) pawnMove(P::WhitePawn, t, -8);
        for (t = one & 0xFF00000000000000ULL; t; t = ClearLSB(t)) pawnPromotions(P::WhitePawn, t, -8);
        u64 two = (one << 8) & ~occ;
        for (t = two & 0x00000000FF000000ULL; t; t = ClearLSB(t)) pawnMove(P::WhitePawn, t, -16);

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
//  Transposition table: shared by all threads, lock-free ([hash ^ data][data] pairs), native memory
//    data bits: 0..31 move | 32..47 score | 48..55 depth | 56..57 type | 58..63 generation
//************************************************************************************************
namespace TT
{
    enum ScoreType { GreaterOrEqual = 0, LessOrEqual = 1, Exact = 2 };
    constexpr int HISTORY_DEPTH = 255;
    constexpr int DEFAULT_SIZE_MB = 1024;
    constexpr size_t MAX_SIZE_MB = 1u << 20; // 1 TB, the real limit is your RAM
    constexpr int AGE_SHIFT = 58;
    constexpr u64 AGE_MASK = 0x3FULL << AGE_SHIFT;

    struct Entry { std::atomic<u64> key; std::atomic<u64> data; };
    static_assert(sizeof(Entry) == 16);

    static Entry* table = nullptr;
    static u64 bucketCount = 0;      // a bucket = 2 entries = 32 bytes
    static int generation = 0;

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

    inline Entry* bucket(u64 hash)
    {
        u64 idx = (u64)(((unsigned __int128)hash * bucketCount) >> 64);   // uniform, no division
        return table + idx * 2;
    }

    inline void prefetch(u64 hash) { __builtin_prefetch(bucket(hash)); }

    static void clear()
    {
        generation = 0;
        size_t bytes = (size_t)bucketCount * 32;
        unsigned threads = std::max(1u, std::thread::hardware_concurrency());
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
        u64 buckets = (((u64)mb << 20) / 32) & ~1ULL;      // even => size is a multiple of 64 bytes
        if (buckets == 0) buckets = 2;
        void* mem = allocate((size_t)buckets * 32);
        if (!mem) return false;
        Entry* old = table;
        table = (Entry*)mem;
        bucketCount = buckets;
        if (old) release(old);
        clear();
        return true;
    }

    inline void newSearch() { generation = (generation + 1) & 63; }

    inline u64 pack(const Move& m, int score, int depth, int type)
    {
        return (u64)m.pack() | ((u64)(uint16_t)(int16_t)score << 32) | ((u64)depth << 48) | ((u64)type << 56) | ((u64)generation << AGE_SHIFT);
    }
    inline int dScore(u64 d) { return (int16_t)(uint16_t)(d >> 32); }
    inline int dDepth(u64 d) { return (int)((d >> 48) & 0xFF); }
    inline int dType(u64 d) { return (int)((d >> 56) & 3); }
    inline int dAge(u64 d) { return (int)(d >> AGE_SHIFT); }
    inline int relAge(u64 d) { return (generation - dAge(d)) & 63; }

    inline int adjustMateDistance(int score, int ply)
    {
        //store mate scores relative to the position instead of the root
        if (Ev::isCheckmate(score)) return (int16_t)(score + (score > 0 ? 1 : -1) * ply);
        return (int16_t)score;
    }

    static inline bool probe(u64 hash, u64& data)
    {
        Entry* b = bucket(hash);
        Entry* e = nullptr;
        data = b[0].data.load(std::memory_order_relaxed);
        if ((b[0].key.load(std::memory_order_relaxed) ^ data) == hash) e = &b[0];
        else
        {
            data = b[1].data.load(std::memory_order_relaxed);
            if ((b[1].key.load(std::memory_order_relaxed) ^ data) == hash) e = &b[1];
        }
        if (!e) { data = 0; return false; }
        if (dAge(data) != generation)       // a table hit resets the age
        {
            data = (data & ~AGE_MASK) | ((u64)generation << AGE_SHIFT);
            e->data.store(data, std::memory_order_relaxed);
            e->key.store(hash ^ data, std::memory_order_relaxed);
        }
        return true;
    }

    static void store(u64 hash, int depth, int ply, int alpha, int beta, int score, Move bestMove)
    {
        Entry* b = bucket(hash);
        u64 d0 = b[0].data.load(std::memory_order_relaxed), d1 = b[1].data.load(std::memory_order_relaxed);
        Entry* e; bool same = true; u64 old = 0;
        if ((b[0].key.load(std::memory_order_relaxed) ^ d0) == hash) { e = &b[0]; old = d0; }
        else if ((b[1].key.load(std::memory_order_relaxed) ^ d1) == hash) { e = &b[1]; old = d1; }
        else
        {
            same = false;
            int v0 = dDepth(d0) - 2 * relAge(d0), v1 = dDepth(d1) - 2 * relAge(d1);
            e = v0 <= v1 ? &b[0] : &b[1];      // shallow and old goes first
        }
        //don't overwrite a bestmove with 'default' unless it's a new position
        if (same && bestMove.isNull()) bestMove = Move::unpack((u32)old);

        int type, stored;
        if (score >= beta)       { type = GreaterOrEqual; stored = adjustMateDistance(beta, ply); }
        else if (score <= alpha) { type = LessOrEqual;    stored = adjustMateDistance(alpha, ply); }
        else                     { type = Exact;          stored = adjustMateDistance(score, ply); }
        u64 data = pack(bestMove, stored, depth < 0 ? 0 : std::min(depth, 255), type);
        e->data.store(data, std::memory_order_relaxed);
        e->key.store(hash ^ data, std::memory_order_relaxed);
    }

    inline void storeHistory(const Board& pos)
    {
        store(pos.ZobristHash, HISTORY_DEPTH, 0, -Ev::CheckmateScore, +Ev::CheckmateScore, 0, Move());
    }

    inline bool getBestMove(const Board& pos, Move& best)
    {
        u64 data;
        best = probe(pos.ZobristHash, data) ? Move::unpack((u32)data) : Move();
        return !best.isNull();
    }

    inline bool getScore(u64 hash, int depth, int ply, int alpha, int beta, Move& bestMove, int& score)
    {
        bestMove = Move(); score = 0;
        u64 data;
        if (!probe(hash, data)) return false;
        bestMove = Move::unpack((u32)data);
        if (dDepth(data) < depth) return false;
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
    static constexpr int MAX_MOVES = MAX_PLY * 256;
    static constexpr int QUERY_INTERVAL = 256;

    int depth = 0;
    int score = 0;
    i64 nodes = 0;
    std::atomic<i64> publishedNodes{ 0 };   // nodes as seen by other threads (updated every QUERY_INTERVAL nodes)

    Searcher(const Board& board, i64 maxNodesLimit = INT64_MAX) : maxNodes(maxNodesLimit)
    {
        moves.resize(MAX_MOVES);
        pvBuffer.assign(((MAX_PLY + 1) * (MAX_PLY + 1) + (MAX_PLY + 1)) / 2, Move());
        positions.resize(MAX_PLY);
        positions[0] = board;
    }

    Move bestMove() const { return pvBuffer[0]; }
    bool aborted() { return nodes >= maxNodes || killGet(); }

    //principal variation of the last completed iteration
    std::vector<Move> principalVariation() const
    {
        int end = 0;
        while (end < depth && !pvBuffer[end].isNull()) end++;
        return std::vector<Move>(pvBuffer.begin(), pvBuffer.begin() + end);
    }

    //killFn is polled every QUERY_INTERVAL nodes. depthIncrement > 1 skips depths (used by helper threads).
    void searchDeeper(std::function<bool()> killFn = nullptr, int depthIncrement = 1)
    {
        storePVinTT();
        if (depthIncrement > 1) skipDepth(depthIncrement - 1);
        depth++;
        killers.expand(depth);
        killFunc = std::move(killFn);
        killAborted = killFunc && killFunc();
        killQuery = 0;
        Move best = pvBuffer[0];
        MoveGen gen{ moves.data(), 0 };
        int s = evaluate(0, depth, MIN_ALPHA, MAX_BETA, gen, best);
        score = positions[0].SideToMove * s;
        publishedNodes.store(nodes, std::memory_order_relaxed);
    }

private:
    std::vector<Board> positions;
    std::vector<Move> moves;
    std::vector<Move> pvBuffer;
    KillerMoves killers;
    i64 maxNodes;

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

    inline bool forcedCut(int ply) { return ply >= MAX_PLY - 1 || nodes >= maxNodes || killGet(); }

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

    void skipDepth(int skipped)
    {
        std::vector<Move> pv = principalVariation();
        std::fill(pvBuffer.begin(), pvBuffer.end(), Move());
        depth += skipped;
        std::copy(pv.begin(), pv.end(), pvBuffer.begin());
    }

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

    inline void pickBestMove(int first, int end)
    {
        int best = first, bestScore = moves[first].mvvLva();
        for (int i = first + 1; i < end; i++)
        {
            int s = moves[i].mvvLva();
            if (s >= bestScore) { best = i; bestScore = s; }
        }
        if (best != first) std::swap(moves[best], moves[first]);
    }

    inline bool failLow(int ply, int remaining, int alpha, MoveGen gen)
    {
        return -evaluateTT(ply + 1, remaining - 1, -alpha - 1, -alpha, gen) <= alpha;
    }

    int evaluateTT(int ply, int remaining, int alpha, int beta, MoveGen gen)
    {
        if (remaining == 0) return evaluateQuiet(ply, alpha, beta, gen);
        if (forcedCut(ply)) return positions[ply].signedScore();

        truncatePV(ply);
        u64 hash = positions[ply].ZobristHash;
        Move bm; int ttScore;
        if (TT::getScore(hash, remaining, ply, alpha, beta, bm, ttScore)) return ttScore;

        int s = evaluate(ply, remaining, alpha, beta, gen, bm);

        //an aborted search returns garbage scores while unwinding - never put those in the shared table
        if (!killAborted && nodes < maxNodes) TT::store(hash, remaining, ply, alpha, beta, s, bm);
        return s;
    }

    enum Stage { New, Captures, Killers, Quiets };
    // bm / k0 / k1: packed moves that were already offered earlier in this node (0 = none) -> never search them twice
    struct PlayState { Stage stage; int next; int played; u32 bm; u32 k0; u32 k1; };

    inline bool play(int ply, PlayState& st, MoveGen& gen, bool prefetch)
    {
        const Board& current = positions[ply];
        Board& nxt = positions[ply + 1];
        while (true)
        {
            if (st.next == gen.next)
            {
                switch (st.stage)
                {
                    case New:      st.next = gen.collectCaptures(current); st.stage = Captures; continue;
                    case Captures:
                        st.next = gen.collectPlayableKillers(current, killers.span(ply), KillerMoves::width);
                        st.k0 = gen.next - st.next > 0 ? moves[st.next].pack() : 0;
                        st.k1 = gen.next - st.next > 1 ? moves[st.next + 1].pack() : 0;
                        st.stage = Killers; continue;
                    case Killers:  st.next = gen.collectQuiets(current); st.stage = Quiets; continue;
                    case Quiets:   return false;
                }
            }
            if (st.stage == Captures) pickBestMove(st.next, gen.next);
            const u32 pk = moves[st.next].pack();
            //the TT move was already searched first; the killers were already searched in the Killers stage
            if (st.stage != New && (pk == st.bm || (st.stage == Quiets && (pk == st.k0 || pk == st.k1)))) { st.next++; continue; }
            if (nxt.play(current, moves[st.next++], prefetch)) { st.played++; return true; }
        }
    }

    int evaluate(int ply, int remaining, int alpha, int beta, MoveGen gen, Move& bm)
    {
        nodes++;
        const u32 ttPack = bm.pack();
        PlayState st{ New, gen.collect(bm), 0, ttPack, 0, 0 };
        const bool prefetch = remaining >= 2;   // a child with remaining == 1 goes straight into quiescence: no TT probe
        while (play(ply, st, gen, prefetch))
        {
            //moves after the PV move are unlikely to raise alpha! searching with a null-sized window around alpha first...
            if (st.played > 1 && remaining >= 2 && failLow(ply, remaining, alpha, gen)) continue;

            //...but if it does not we have to research it!
            int s = -evaluateTT(ply + 1, remaining - 1, -beta, -alpha, gen);
            if (s > alpha)
            {
                bm = moves[st.next - 1];
                extendPV(ply, bm);
                if (st.stage >= Killers) killers.add(ply, bm);
                alpha = s;
            }
            if (s >= beta) return beta;
        }
        //checkmate or draw?
        if (st.played == 0) return positions[ply].isChecked(positions[ply].SideToMove) ? Ev::checkmate(ply) : 0;
        return alpha;
    }

    int evaluateQuiet(int ply, int alpha, int beta, MoveGen gen)
    {
        nodes++;
        const Board& current = positions[ply];
        bool inCheck = current.isChecked(current.SideToMove);
        //if inCheck we can't use standPat, need to escape check!
        if (!inCheck)
        {
            int standPat = current.signedScore();
            if (standPat >= beta) return beta;
            if (standPat > alpha) alpha = standPat;
        }
        if (forcedCut(ply)) return current.signedScore();

        Board& nxt = positions[ply + 1];
        bool movesPlayed = false;
        for (int i = gen.collectCaptures(current); i < gen.next; i++)
        {
            pickBestMove(i, gen.next);
            if (nxt.playWithoutHash(current, moves[i]))
            {
                movesPlayed = true;
                int s = -evaluateQuiet(ply + 1, -beta, -alpha, gen);
                if (s >= beta) return beta;
                if (s > alpha) alpha = s;
            }
        }
        if (inCheck)
        {
            for (int i = gen.collectQuiets(current); i < gen.next; i++)
            {
                if (nxt.playWithoutHash(current, moves[i]))
                {
                    movesPlayed = true;
                    int s = -evaluateQuiet(ply + 1, -beta, -alpha, gen);
                    if (s >= beta) return beta;
                    if (s > alpha) alpha = s;
                }
            }
            if (!movesPlayed) return Ev::checkmate(ply);
        }
        return alpha;
    }
};

// ------------------------------------------------------------------------------------------------
//  Time control
// ------------------------------------------------------------------------------------------------
class TimeControl
{
    static constexpr int BASE_MARGIN = 5;
    static constexpr int BRANCHING_FACTOR_ESTIMATE = 5;
    static constexpr int MAX_TIME_REMAINING = INT32_MAX / 3;
    using Clock = std::chrono::steady_clock;

    int movesToGo = 1, increment = 0, margin = BASE_MARGIN, maxDepth = 0;
    std::atomic<int> remaining{ MAX_TIME_REMAINING };
    Clock::time_point t0 = Clock::now(), tN = Clock::now();

    static int ms(Clock::duration d) { return (int)(1000.0 * std::chrono::duration<double>(d).count()); }

    void reset()
    {
        movesToGo = 1; increment = 0; remaining = MAX_TIME_REMAINING;
        t0 = tN = Clock::now(); margin = BASE_MARGIN;
    }

public:
    int elapsed() const { return ms(Clock::now() - t0); }
    int elapsedInterval() const { return ms(Clock::now() - tN); }
    int timePerMove() const { return (remaining.load() + (movesToGo - 1) * increment) / movesToGo; }
    void startInterval() { tN = Clock::now(); }
    void stop() { remaining = 0; }   // makes canSearchDeeper() and checkTimeBudget() evaluate to 'false'/'true'

    void go(int maxDepthLimit, int timePerMoveMs)
    {
        reset();
        maxDepth = maxDepthLimit;
        remaining = std::min(timePerMoveMs, MAX_TIME_REMAINING);
    }
    void go(int maxDepthLimit, int time, int inc, int toGo)
    {
        reset();
        maxDepth = maxDepthLimit;
        remaining = std::min(time, MAX_TIME_REMAINING);
        increment = inc;
        movesToGo = std::max(1, toGo);
    }

    bool canSearchDeeper(int depth)
    {
        if (depth >= maxDepth) return false;
        //estimate the branching factor, if only one move to go we yolo with a low estimate
        int el = elapsed();
        int multi = (movesToGo == 1) ? 1 : BRANCHING_FACTOR_ESTIMATE;
        int estimate = multi * elapsedInterval();
        int total = el + estimate;
        int budget = timePerMove();
        int rem = remaining.load();

        //we use a dynamic margin based on the depth at least 10% of the time per move
        margin = std::max(BASE_MARGIN * depth, budget / 10);

        if (increment == 0 && total + margin > budget) return false;   // stay within the per-move budget
        if (el + margin > budget) return false;                        // already exceeded the budget
        if (total + margin > 2 * budget) return false;                 // shouldn't spend more than 2x the average
        if (total + margin > rem) return false;                        // can't afford the estimate
        return true;
    }

    inline bool checkTimeBudget() const { return elapsed() > (remaining.load(std::memory_order_relaxed) - margin); }
};

// ------------------------------------------------------------------------------------------------
//  Engine: owns the position, runs the main search thread + Lazy SMP helper threads
// ------------------------------------------------------------------------------------------------
class Engine
{
public:
    static constexpr int MAX_THREADS = 256;
    static int defaultThreads() { return std::clamp((int)std::thread::hardware_concurrency() - 2, 1, MAX_THREADS); }

    int threads = defaultThreads();
    bool running = false;

    int sideToMove() const { return board.SideToMove; }

    void init()
    {
        running = true;
        //warmup (fills caches, touches code paths)
        g_silent = true;
        setupPosition(STARTING_POS_FEN);
        go(Searcher::MAX_PLY, 200, INT64_MAX);
        waitForSearch();
        reset();
        g_silent = false;
    }

    void quit() { stop(); running = false; }

    void reset() { stop(); TT::clear(); }
    bool setHash(int mb) { stop(); return TT::resize((size_t)std::max(1, mb)); }
    void setThreads(int n) { stop(); threads = std::clamp(n, 1, MAX_THREADS); }

    bool setupPosition(const std::string& fen)
    {
        stop();
        Board b;
        if (!boardFromFen(fen, b)) return false;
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

    void go(int maxDepth, int maxTime, i64 maxNodes)
    {
        stop();
        time.go(maxDepth, maxTime);
        startSearch(maxNodes);
    }
    void go(int maxTime, int increment, int movesToGo, int maxDepth, i64 maxNodes)
    {
        stop();
        time.go(maxDepth, maxTime, increment, movesToGo);
        startSearch(maxNodes);
    }

    void stop()
    {
        if (searching.joinable())
        {
            time.stop();          // causes the search thread to terminate
            searching.join();
        }
    }

    void waitForSearch() { if (searching.joinable()) searching.join(); }

    i64 totalNodes() const
    {
        i64 n = mainSearch ? mainSearch->nodes : lastMainNodes;
        for (auto& h : helpers) n += h->publishedNodes.load(std::memory_order_relaxed);
        return n;
    }
    int elapsedMs() const { return time.elapsed(); }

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
    TimeControl time;
    Move best;

    std::unique_ptr<Searcher> mainSearch;
    std::vector<std::unique_ptr<Searcher>> helpers;
    std::vector<std::thread> helperThreads;
    std::thread searching;
    std::atomic<bool> stopHelpers{ false };
    i64 lastMainNodes = 0;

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
        helpers.clear();
        helperThreads.clear();
        lastMainNodes = 0;
        TT::newSearch();
        //add all history positions with a score of 0 (draw by repetition) and a depth that is never going to be overwritten
        for (auto& p : history) TT::storeHistory(p);

        mainSearch = std::make_unique<Searcher>(board, maxNodes);
        time.startInterval();
        mainSearch->searchDeeper();
        collect();

        //Lazy SMP helpers: own search state, shared transposition table
        stopHelpers = false;
        for (int id = 1; id < threads; id++)
            helpers.push_back(std::make_unique<Searcher>(board));
        for (int id = 1; id < threads; id++)
            helperThreads.emplace_back([this, id] { helperSearch(*helpers[id - 1], id); });

        searching = std::thread([this] { searchThread(); });
    }

    //Helpers don't report anything: they fill the shared table. Some skip depths so that not all threads
    //search the very same tree at the very same time.
    void helperSearch(Searcher& s, int id)
    {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        int iteration = 0;
        auto kill = [this] { return stopHelpers.load(std::memory_order_relaxed); };
        while (!stopHelpers.load(std::memory_order_relaxed))
        {
            int inc = ((iteration++ + id) % 3 == 0) ? 2 : 1;
            if (s.depth + inc > Searcher::MAX_PLY) inc = 1;
            if (s.depth + inc > Searcher::MAX_PLY) break;
            s.searchDeeper(kill, inc);
        }
    }

    void stopAllHelpers()
    {
        stopHelpers = true;
        for (auto& t : helperThreads) t.join();
        helperThreads.clear();
    }

    void searchThread()
    {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
        auto kill = [this] { return time.checkTimeBudget(); };
        while (mainSearch && time.canSearchDeeper(mainSearch->depth))
        {
            time.startInterval();
            mainSearch->searchDeeper(kill);
            if (mainSearch->aborted()) break;
            collect();
        }
        //Done searching! Stop the helpers before reporting the result.
        stopAllHelpers();
        lastMainNodes = mainSearch->nodes;
        uciWrite("bestmove " + moveName(best));
    }

    void collect()
    {
        if (!mainSearch) return;
        std::vector<Move> pv = mainSearch->principalVariation();
        if (!pv.empty()) best = pv[0];

        //extend the PV with moves from the transposition table
        Board position = board;
        std::vector<Move> full = pv;
        for (const Move& m : pv) { Board nx; if (!nx.play(position, m)) break; position = nx; }
        Move m;
        while ((int)full.size() < mainSearch->depth && TT::getBestMove(position, m))
        {
            Board nx;
            if (!nx.play(position, m)) break;
            position = nx; full.push_back(m);
        }

        int t = time.elapsed();
        i64 nodes = totalNodes();
        int score = sideToMove() * mainSearch->score;
        std::string s = "info depth " + std::to_string(mainSearch->depth) + " score ";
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

static void uciGo(const std::vector<std::string>& tokens)
{
    int maxDepth = Searcher::MAX_PLY, maxTime = INT32_MAX, movesToGo = 40;
    i64 maxNodes = INT64_MAX;
    tokenValue(tokens, "depth", maxDepth);
    tokenValue(tokens, "movetime", maxTime);
    tokenValue(tokens, "nodes", maxNodes);
    tokenValue(tokens, "movestogo", movesToGo);
    maxDepth = std::clamp(maxDepth, 1, Searcher::MAX_PLY);

    int time = 0, inc = 0;
    if (g_engine->sideToMove() == WHITE && tokenValue(tokens, "wtime", time))
    {
        tokenValue(tokens, "winc", inc);
        g_engine->go(time, inc, movesToGo, maxDepth, maxNodes);
    }
    else if (g_engine->sideToMove() == BLACK && tokenValue(tokens, "btime", time))
    {
        tokenValue(tokens, "binc", inc);
        g_engine->go(time, inc, movesToGo, maxDepth, maxNodes);
    }
    else //searching infinite within optional constraints
        g_engine->go(maxDepth, maxTime, maxNodes);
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
        if (!g_engine->setHash(mb)) uciWrite("info string not enough memory for a " + std::to_string(mb) + " MB hash table, keeping the old one");
        else uciWrite("info string Hash " + std::to_string((TT::bucketCount * 32) >> 20) + " MB, large pages " + (TT::largePages ? "yes" : "no"));
    }
    else if (name == "threads") g_engine->setThreads(std::atoi(value.c_str()));
    else if (name == "clear hash") g_engine->reset();
}

static void bench(int depth)
{
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/3pP3/3P1NPP/PPP1NPB1/R1BQ1RK1 b - - 0 9",
    };
    bool silent = g_silent;
    i64 nodes = 0; int ms = 0;
    for (const char* fen : fens)
    {
        g_engine->reset();
        g_engine->setupPosition(fen);
        g_engine->go(depth, INT32_MAX, INT64_MAX);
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
    Ev::init();

#ifdef _WIN32
    //Windows 11 may treat a background child process as 'efficiency mode' and park it on the E-cores. Prevent that.
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    //...and opt out of power throttling (EcoQoS): otherwise Windows may still run the engine on E-cores at low clocks
    //whenever the chess GUI is not the foreground window. Looked up at run time: the call does not exist before Windows 8.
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
    if (!TT::resize(TT::DEFAULT_SIZE_MB)) TT::resize(64);   // low on memory: fall back to something small instead of crashing

    std::printf("%s [%s]\n", NAME_VERSION, g_arch);
    std::printf("info string Hash %d MB, large pages %s\n", (int)((TT::bucketCount * 32) >> 20), TT::largePages ? "yes" : "no");
    std::fflush(stdout);
    g_engine->init();

    std::string line;
    while (g_engine->running && std::getline(std::cin, line))
    {
        std::vector<std::string> tokens = split(line);
        if (tokens.empty()) continue;
        const std::string& cmd = tokens[0];
        if (cmd == "uci")
        {
            uciWrite(std::string("id name ") + NAME_VERSION + " [" + g_arch + "]");
            uciWrite(std::string("id author ") + AUTHOR);
            uciWrite("option name Hash type spin default " + std::to_string(TT::DEFAULT_SIZE_MB) + " min 1 max " + std::to_string(TT::MAX_SIZE_MB));
            uciWrite("option name Threads type spin default " + std::to_string(Engine::defaultThreads()) + " min 1 max " + std::to_string(Engine::MAX_THREADS));
            uciWrite("option name Clear Hash type button");
            uciWrite("uciok");
        }
        else if (cmd == "isready") uciWrite("readyok");
        else if (cmd == "position") uciPosition(tokens);
        else if (cmd == "go") uciGo(tokens);
        else if (cmd == "ucinewgame") g_engine->reset();
        else if (cmd == "stop") g_engine->stop();
        else if (cmd == "quit") g_engine->quit();
        else if (cmd == "setoption") uciSetOption(tokens);
        else if (cmd == "perft") { int d = 5; if (tokens.size() > 1) d = std::max(1, std::atoi(tokens[1].c_str())); g_engine->perft(d); }
        else if (cmd == "bench") { int d = 11; if (tokens.size() > 1) d = std::max(1, std::atoi(tokens[1].c_str())); bench(d); }
        else uciWrite("UNKNOWN INPUT " + line);
    }
    g_engine->quit();
    return 0;
}

#endif   // LEORIK_BODY
