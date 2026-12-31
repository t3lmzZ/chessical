// gap <a.gam> <bytes>: the network's error on games it has learned from and on those held back (1 of 64), with the same kind of scores
#define main chessical_main
#define CHESSICAL_LEVEL 1
#include "/home/user/chessical/chessical.cpp"
#undef main
using namespace arch_x86_64_v3_pext;
int main(int argc, char** argv)
{
    initBitboards(); initZobrist(); if (!Ev::readNetwork(CHESSICAL_NETWORK)) return 1; Ev::init(); if (!Big::load(std::getenv("CHESSICAL_STRONG_NET"))) return 1;
    static Board::BigCache cache; Board::clearCache(cache);
    FILE* f = std::fopen(argv[1], "rb"); std::vector<u8> bytes((size_t)std::atof(argv[2])); bytes.resize(std::fread(bytes.data(), 1, bytes.size(), f)); std::fclose(f);
    auto u16 = [&](size_t i) { return (int)bytes[i] | (int)bytes[i + 1] << 8; };
    double sum[2][3] = {}; long n[2][3] = {}; auto sig = [](double x) { return 1 / (1 + std::exp(-x / 163)); };
    for (size_t at = 0; at + 8 <= bytes.size();)
    {
        const int count = u16(at), random = bytes[at + 3], branches = u16(at + 4); const size_t p = at; at += 8 + 4 * (size_t)count + 6 * (size_t)branches; if (at > bytes.size()) break;
        u64 name = 0; for (int i = 0; i < std::min(count, 12); i++) name = (name ^ (u64)u16(p + 8 + 4 * (size_t)i)) * 0x9E3779B97F4A7C15ULL + 1;
        const int held = name >> 58 == 0; if (!held && (name >> 52) % 16) continue;          // (a part of the others is enough)
        auto put = [&](Board& b, int score, int kind) { if (b.isChecked(b.SideToMove) || std::abs(score) >= 5000) return; b.refreshBig(cache); const double d = sig(b.bigScore()) - sig(score); sum[held][kind] += d * d; n[held][kind]++; };
        Board b; boardFromFen(STARTING_POS_FEN, b); int branch = 0;
        for (int i = 0; i < count; i++)
        {
            const Move m = TT::fromMove16(b, (u32)u16(p + 8 + 4 * (size_t)i)); if (m.isNull()) break; const int score = (int16_t)u16(p + 10 + 4 * (size_t)i);
            if (i >= random && m.isQuiet() && !(m.flags >= P::KnightPromotion && m.flags < P::CastleShort)) put(b, score, 0);
            const Board* from = &b; Board x, y; bool known = false;
            for (; branch < branches; branch++)
            {
                const size_t q = p + 8 + 4 * (size_t)count + 6 * (size_t)branch; const bool on = u16(q) == 0xFFFF; if (!on && u16(q) != i) break; if (on && !known) continue;
                const int code = u16(q + 2), v = (int16_t)u16(q + 4); const Board src = on ? x : b; const Move o = TT::fromMove16(src, (u32)(code & 0x7FFF)); known = !o.isNull(); if (!known) continue;
                x.play(src, o); if (!(code & 0x8000)) { y = x; put(y, v, on ? 2 : 1); }
            }
            (void)from; Board z; z.play(b, m); b = z;
        }
    }
    const char* kinds[3] = { "games", "alternatives", "after a capture" };
    for (int k = 0; k < 3; k++) std::printf("%-16s learned from %.3f (%ld)   held back %.3f (%ld)   %+.1f%%\n", kinds[k], 1000 * sum[0][k] / n[0][k], n[0][k], 1000 * sum[1][k] / n[1][k], n[1][k], 100 * (sum[1][k] / n[1][k] / (sum[0][k] / n[0][k]) - 1));
}
