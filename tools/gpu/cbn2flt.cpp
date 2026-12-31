// cbn2flt <a.cbn> <a.flt>: a network of the engine (CBN2) becomes a start for train.cpp. The part all king areas share is their average
#include <cstdio>
#include <vector>
#include <cstdint>
int main(int c, char** v)
{
    FILE* f = c > 2 ? fopen(v[1], "rb") : nullptr; if (!f) return 1; int32_t h[8]; uint8_t areas[64]; if (fread(h, 4, 8, f) != 8 || h[0] != 0x324E4243 || fread(areas, 1, 64, f) != 64) return 2;
    const size_t H = h[1], A = h[2], O = h[3], R = 768 * H; std::vector<int16_t> w(A * R), b(H), o(O * 2 * H); std::vector<int32_t> ob(O);
    if (fread(w.data(), 2, w.size(), f) != w.size() || fread(b.data(), 2, H, f) != H || fread(o.data(), 2, o.size(), f) != o.size() || fread(ob.data(), 4, O, f) != O) return 3; fclose(f);
    std::vector<float> shared(R), own(A * R), x; for (size_t i = 0; i < R; i++) { double s = 0; for (size_t a = 0; a < A; a++) s += w[a * R + i]; shared[i] = (float)(s / A / 255); for (size_t a = 0; a < A; a++) own[a * R + i] = (float)(w[a * R + i] / 255.0 - shared[i]); }
    f = fopen(v[2], "wb"); const int32_t t[4] = { 0x31544C46, h[1], h[2], h[3] }; fwrite(t, 4, 4, f); fwrite(shared.data(), 4, R, f); fwrite(own.data(), 4, A * R, f);
    for (int16_t i : b) x.push_back(i / 255.f); for (int16_t i : o) x.push_back(i / 512.f); for (int32_t i : ob) x.push_back((float)(i / (255.0 * 255.0 * 64.0))); fwrite(x.data(), 4, x.size(), f); fclose(f); printf("%d neurons, %d areas, %d rows\n", h[1], h[2], h[3]);
}
