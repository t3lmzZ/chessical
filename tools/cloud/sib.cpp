// sib <out.f32> <a.gam> ...: groups of positions after different moves of one position: group, deep score, the network's evaluation (both seen by the side that moved), is it the usual next one?
#define main chessical_main
#define CHESSICAL_LEVEL 1
#define CHESSICAL_TUNE_PER_THREAD
#include "/home/user/chessical/chessical.cpp"
#undef main
using namespace arch_x86_64_v3_pext;
int main(int argc, char** v)
{
    initBitboards(); initZobrist(); if (!Ev::readNetwork(CHESSICAL_NETWORK)) return 1; Ev::init(); if (!Big::load(std::getenv("CHESSICAL_STRONG_NET"))) return 1;
    static Board::BigCache cache; Board::clearCache(cache); FILE* out = std::fopen(v[1], "wb"); long n = 0, groups = 0;
    for (int a = 2; a < argc; a++)
    {
        FILE* f = std::fopen(v[a], "rb"); std::vector<u8> b; std::fseek(f, 0, SEEK_END); b.resize((size_t)std::ftell(f)); std::fseek(f, 0, SEEK_SET); if (std::fread(b.data(), 1, b.size(), f) != b.size()) return 1; std::fclose(f);
        auto u16 = [&](size_t i) { return (int)b[i] | (int)b[i + 1] << 8; };
        for (size_t p = 0; p + 8 <= b.size(); p += 8 + 4 * (size_t)u16(p) + 6 * (size_t)u16(p + 4))
        {
            const int count = u16(p), branches = u16(p + 4); int at = 0; Board x; boardFromFen(STARTING_POS_FEN, x);
            for (int i = 0; i < count; i++)
            {
                const Move m = TT::fromMove16(x, (u32)u16(p + 8 + 4 * (size_t)i)); if (m.isNull()) break;
                bool any = false;
                for (; at < branches; at++)
                {
                    const size_t q = p + 8 + 4 * (size_t)count + 6 * (size_t)at; const bool on = u16(q) == 0xFFFF; if (!on && u16(q) != i) break; if (on) continue;
                    const int code = u16(q + 2), w = (int16_t)u16(q + 4); const Move o = TT::fromMove16(x, (u32)(code & 0x7FFF)); if (o.isNull()) continue;
                    Board y; y.play(x, o); if (std::abs(w) >= 5000 || (code & 0x8000) || y.isChecked(y.SideToMove)) continue;
                    y.refreshBig(cache); const float line[4] = { (float)groups, (float)-w, (float)-y.bigScore(), (float)std::popcount(y.White | y.Black) }; std::fwrite(line, 4, 4, out); n++; any = true;
                }
                groups += any; Board y; y.play(x, m); x = y;
            }
        }
    }
    std::fclose(out); std::printf("%ld positions in %ld groups\n", n, groups); return 0;
}
