// game files -> training records (seen by the side to move, its first rank at the bottom)
#pragma once
#include "engine_inc.h"
#include <sys/stat.h>
struct Header { uint64_t occ; uint8_t pieces[16]; uint8_t stm, castle, ep, result; uint16_t plies, startPly; };
struct Rec { uint64_t occ; uint8_t pieces[16]; uint16_t target; int16_t score; uint8_t result, src; uint16_t game; };   // target: 0 .. 65535; src: 0 game, 1 side branch
static_assert(sizeof(Rec) == 32 && sizeof(Header) == 32);

namespace data {
using namespace eng;
static bool unpackBoard(const Header& h, Board& b)
{
    b = Board();
    int i = 0;
    for (u64 x = h.occ; x; x = ClearLSB(x), i++)
    {
        const int code = (h.pieces[i >> 1] >> (4 * (i & 1))) & 15;
        b.setBit(LSB(x), (((code & 7) + 1) << 2) | (code & 8 ? P::Black : P::White));
    }
    b.SideToMove = (h.stm & 1) ? BLACK : WHITE;
    b.CastleFlags = (h.castle & 1 ? WhiteKingsideRookBit : 0) | (h.castle & 2 ? WhiteQueensideRookBit : 0) | (h.castle & 4 ? BlackKingsideRookBit : 0) | (h.castle & 8 ? BlackQueensideRookBit : 0);
    b.EnPassant = h.ep < 64 ? 1ULL << h.ep : 0;
    return std::popcount(b.Kings & b.White) == 1 && std::popcount(b.Kings & b.Black) == 1;
}
static Move toMove(const Board& b, uint16_t v)
{
    const int from = v & 63, to = (v >> 6) & 63, promo = v >> 12, piece = b.getPiece(from), target = b.getPiece(to), type = piece & P::TypeMask;
    int flags = piece;
    if (promo) flags |= (promo + 1) << 5;                                                   // knight 64 .. queen 160
    if (type == P::Pawn && !target && ((from ^ to) & 7)) flags |= 32;                      // en passant
    if (type == P::King && std::abs(from - to) == 2) flags |= to > from ? 192 : 224;
    return Move(flags, from, to, target);
}
static void pack(const Board& b, Rec& r)
{
    const bool black = b.SideToMove == BLACK;
    const u64 occ = b.White | b.Black;
    r.occ = black ? __builtin_bswap64(occ) : occ;
    std::memset(r.pieces, 0, 16);
    int i = 0;
    for (u64 x = r.occ; x; x = ClearLSB(x), i++)
    {
        const int sq = LSB(x) ^ (black ? 56 : 0), p = b.getPiece(sq);
        const bool own = ((p & P::ColorMask) == P::Black) == black;
        r.pieces[i >> 1] |= (u8)((((p >> 2) - 1) | (own ? 0 : 8)) << (4 * (i & 1)));
    }
}
struct Options { double lambda = 0.85, k = 0; double branchMix = 0; int maxScore = 2500; int bounds = 0; double gpart = 1, bpart = 1; int epoch = 0; };     // bounds: at most this many refuted moves per position (src 3)
static inline double sig(double x) { return 1 / (1 + std::exp(-x)); }

struct GameView { Header h; const uint16_t* ply; const uint8_t* counts = nullptr; const uint16_t* wrong = nullptr; };
static std::vector<GameView> index(const std::vector<char>& buf)
{
    std::vector<GameView> g;
    size_t p = 0;
    while (p + 32 <= buf.size())
    {
        GameView v; std::memcpy(&v.h, buf.data() + p, 32); p += 32;
        if (p + v.h.plies * 4u > buf.size()) break;
        v.ply = (const uint16_t*)(buf.data() + p); p += v.h.plies * 4u;
        if (v.h.startPly == 0xB000)
        {
            const size_t c = (v.h.plies + 1u) & ~1u;
            if (p + c > buf.size()) break;
            v.counts = (const uint8_t*)buf.data() + p; p += c;
            size_t n = 0; for (int i = 0; i < v.h.plies; i++) n += v.counts[i];
            if (p + n * 2 > buf.size()) break;
            v.wrong = (const uint16_t*)(buf.data() + p); p += n * 2;
        }
        g.push_back(v);
    }
    return g;
}
static std::vector<char> readFile(const std::string& path)
{
    std::vector<char> b; FILE* f = std::fopen(path.c_str(), "rb"); if (!f) return b;
    struct stat st; fstat(fileno(f), &st); b.resize(st.st_size);
    if (std::fread(b.data(), 1, b.size(), f) != b.size()) b.clear();
    std::fclose(f); return b;
}
// k: sigmoid(score / k) fits the results best (least squares), over the games of a file
static double fitK(const std::vector<GameView>& games)
{
    std::vector<std::pair<float, float>> v;
    for (auto& g : games) if (g.h.result < 3) for (int i = 0; i < g.h.plies; i += 3)
    {
        const int s = (int16_t)g.ply[2 * i + 1], ws = ((g.h.stm + i) & 1) ? -s : s;
        if (std::abs(s) < 1500) v.push_back({ (float)ws, g.h.result * 0.5f });
    }
    if (v.size() < 1000) return 200;
    auto err = [&](double k) { double e = 0; for (auto& p : v) { const double d = sig(p.first / k) - p.second; e += d * d; } return e; };
    double lo = 50, hi = 800;
    for (int i = 0; i < 24; i++) { const double a = lo + (hi - lo) * 0.382, b = lo + (hi - lo) * 0.618; if (err(a) < err(b)) hi = b; else lo = a; }
    return (lo + hi) / 2;
}
// appends the training positions of a file. valid: 1% of the games instead of the other 99%
static double load(const std::string& path, const Options& o, std::vector<Rec>& train, std::vector<Rec>& valid, int validPercent = 1)
{
    const std::vector<char> buf = readFile(path);
    if (path.size() > 4 && path.substr(path.size() - 4) == ".rec")      // finished records (see distill)
    {
        const Rec* r = (const Rec*)buf.data(); const size_t n = buf.size() / 32, v = std::min<size_t>(n / 100, 20000);
        train.insert(train.end(), r, r + (n - v)); valid.insert(valid.end(), r + (n - v), r + n);
        return 0;
    }
    const std::vector<GameView> games = index(buf);
    const double k = o.k > 0 ? o.k : fitK(games);
    Board b, n; std::vector<float> e;
    u64 h = 0x1234567;
    for (char c : path) h = h * 131 + (u8)c;
    u64 drop = h ^ 0x5555 ^ (u64)o.epoch * 0x9E3779B97F4A7C15ULL * 977;          // (its own sequence: leaving out data must not change which games are used for the check)
    bool toValid = false;
    // the positions after moves that were refuted: at least this good for the side to move there
    auto refuted = [&](const Board& b, int score, const uint16_t* w, int c, std::vector<Rec>& out)
    {
        for (int i = 0; i < std::min(c, o.bounds); i++)
        {
            Board a; if (!a.play(b, toMove(b, w[i]))) continue;
            Rec r; pack(a, r); r.result = 3; r.game = 0; r.src = 3; r.score = (int16_t)-score; r.target = (uint16_t)std::lround(65535 * sig(-score / k));
            out.push_back(r);
        }
    };
    for (const GameView& g : games)
    {
        if (!unpackBoard(g.h, b)) continue;
        if (g.h.result < 3) toValid = splitmix64(h) % 100 < (u64)validPercent;      // (the side branches of a game come before it in the file: they follow the game before)
        std::vector<Rec>& out = toValid ? valid : train;
        if (!toValid && (g.h.result == 3 ? o.bpart : o.gpart) < 1 && (splitmix64(drop) >> 11) * (1.0 / 9007199254740992.0) >= (g.h.result == 3 ? o.bpart : o.gpart)) continue;
        Rec r; r.result = g.h.result; r.game = 0;
        if (g.h.result == 3)
        {
            const int s = (int16_t)g.ply[1];
            pack(b, r); r.score = (int16_t)s; r.src = (g.h.stm & 2) ? 2 : 1; r.target = (uint16_t)std::lround(65535 * sig(s / k));
            out.push_back(r);
            if (g.counts && o.bounds) refuted(b, s, g.wrong, g.counts[0], out);
            continue;
        }
        const int plies = g.h.plies;
        e.resize(plies);
        double x = g.h.result * 0.5;
        for (int i = plies - 1; i >= 0; i--)
        {
            const int s = (int16_t)g.ply[2 * i + 1], ws = ((g.h.stm + i) & 1) ? -s : s;
            x = o.lambda * x + (1 - o.lambda) * sig(ws / k);
            e[i] = (float)x;
        }
        const uint16_t* w = g.wrong;
        for (int i = 0; i < plies; i++)
        {
            if (g.counts) { if (o.bounds) refuted(b, (int16_t)g.ply[2 * i + 1], w, g.counts[i], out); w += g.counts[i]; }
            const Move m = toMove(b, g.ply[2 * i]);
            const int s = (int16_t)g.ply[2 * i + 1];
            if (m.isQuiet() && m.flags < 32 && std::abs(s) < o.maxScore && !b.isChecked(b.SideToMove))
            {
                pack(b, r); r.score = (int16_t)s; r.src = 0;
                r.target = (uint16_t)std::lround(65535 * (b.SideToMove == WHITE ? e[i] : 1 - e[i]));
                out.push_back(r);
            }
            if (!n.play(b, m)) { std::printf("illegal move in %s\n", path.c_str()); break; }
            b = n;
        }
    }
    return k;
}
}
