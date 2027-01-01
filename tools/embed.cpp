// embed <network.cbn> <chessical.cpp>: writes a trained network of the playing search into the source as text (the same as embed.py, which needs Python).
//   g++ -std=c++20 -O2 embed.cpp -o embed        (Windows: add -static)
#include <bit>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
static std::string g_text; static unsigned g_bits = 0; static int g_have = 0;
static void put(uint32_t v, int n) { for (int i = n; i--;) { g_bits = g_bits << 1 | (v >> i & 1); if (++g_have == 6) { g_text += "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-"[g_bits & 63]; g_bits = 0; g_have = 0; } } }
static void row(const std::vector<int>& x)
{
    std::vector<uint32_t> z; for (int v : x) z.push_back(v >= 0 ? (uint32_t)v << 1 : (uint32_t)(-(v + 1)) << 1 | 1);
    int best = 0; long long least = 1LL << 60; for (int k = 0; k < 16; k++) { long long c = 0; for (uint32_t v : z) c += (v >> k) < 20 ? (v >> k) + 1 + k : 44; if (c < least) least = c, best = k; }
    put(best, 4); for (uint32_t v : z) if ((v >> best) < 20) { for (uint32_t i = v >> best; i--;) put(1, 1); put(0, 1); put(v, best); } else { put(0xFFFFF, 20); put(v, 24); }
}
int main(int argc, char** argv)
{
    FILE* f = argc > 2 ? fopen(argv[1], "rb") : nullptr; int32_t h[8]; uint8_t king[64]; if (!f || fread(h, 4, 8, f) != 8 || h[0] != 0x324E4243 || fread(king, 1, 64, f) != 64) { printf("embed <network.cbn> <chessical.cpp>\n"); return 1; }
    const int H = h[1], A = h[2], O = h[3]; auto numbers = [&] { std::vector<int16_t> a(H); if (fread(a.data(), 2, H, f) != (size_t)H) exit(2); return std::vector<int>(a.begin(), a.end()); };
    row({ H, A, O, h[4], h[5] }); row(std::vector<int>(king, king + 64));
    std::vector<std::vector<int>> first; for (int i = 0; i < A * 768; i++) { auto r = numbers(); if (i < 768) first.push_back(r); else for (int j = 0; j < H; j++) r[j] -= first[i % 768][j]; row(r); }
    row(numbers()); first.clear(); for (int i = 0; i < O * 2; i++) { auto r = numbers(); if (i < 16) first.push_back(r); else if (i < 256) for (int j = 0; j < H; j++) r[j] -= first[i & 15][j]; row(r); }
    std::vector<int> halves; for (int i = 0; i < O; i++) { int32_t b; if (fread(&b, 4, 1, f) != 1) return 2; halves.push_back(b >> 16); halves.push_back((b & 0xFFFF) - 32768); } row(halves); if (fgetc(f) != EOF) return 3; fclose(f); while (g_have) put(0, 1);
    std::string c; f = fopen(argv[2], "rb"); if (!f) return 4; for (int x; (x = fgetc(f)) != EOF;) c += (char)x; fclose(f);
    const std::string mark = "extern const char CHESSICAL_STRONG_NETWORK[] =", end = c.find("\r\n") != std::string::npos ? "\r\n" : "\n"; const size_t a = c.find(mark), b = a == std::string::npos ? a : c.find("\";", a); if (b == std::string::npos || c.find(mark, a + 1) != std::string::npos) return 5;
    std::string t = mark; for (size_t i = 0; i < g_text.size(); i += 150) t += end + "\"" + g_text.substr(i, 150) + "\""; c = c.substr(0, a) + t + c.substr(b + 1); f = fopen(argv[2], "wb"); fwrite(c.data(), 1, c.size(), f); fclose(f); printf("%d neurons, %d areas, %d rows: %.2f million characters\n", H, A, O, g_text.size() / 1e6);
}
