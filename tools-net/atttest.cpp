// the engine's attack terms against att.h (another way of computing them), and the time they need
#include "data.h"
#include "att.h"
#ifndef REPS
#define REPS 30
#endif
const char CHESSICAL_NETWORK[] = "";
int main(int argc, char** argv)
{
    using namespace eng;
    initBitboards(); initZobrist(); if (!Ev::loadNetwork(argv[1])) { std::printf("no network\n"); return 1; } Ev::init();
    data::Options o; o.k = 163; o.lambda = 0; std::vector<Rec> none, v; for (int i = 2; i < argc; i++) data::load(argv[i], o, none, v, 100);
    std::printf("%zu positions\n", v.size());
    long bad = 0, n = 0, limited = 0, rowsum = 0; int most = 0; std::vector<Board> boards;
    for (auto& r : v)
    {
        Board b[2]; u64 by[2][6] = {}; int k = 0;
        for (u64 x = r.occ; x; x &= x - 1, k++)
        {
            const int code = (r.pieces[k >> 1] >> (4 * (k & 1))) & 15, sq = LSB(x), pc = ((code & 7) + 1) << 2; by[code >> 3][code & 7] |= x & -x;
            b[0].setBit(sq, pc | (code & 8 ? P::Black : P::White)); b[1].setBit(sq ^ 56, pc | (code & 8 ? P::White : P::Black));
        }
        b[0].SideToMove = WHITE; b[1].SideToMove = BLACK;
        uint16_t f[att::Most]; u8 c[att::Most]; const int cnt = att::features(by, f, c), set = b[0].pieceSet(); int16_t row[32]; most = std::max(most, cnt); rowsum += cnt;
        for (int j = 0; j < 32; j++) { int x = Ev::AttackBias[j]; for (int i = 0; i < cnt; i++) x += Ev::Attack[f[i] / att::PerSide][f[i] % att::PerSide][j] * c[i]; row[j] = (int16_t)x; }
        long s = row[set] * 1024L; for (int j = 8; j < 32; j++) { const long k = std::clamp<int>(row[j], 0, 255); s += k * k * Ev::AttackOutput[set][j]; }
        const int want = (int)std::clamp(s >> 14, -(long)Ev::AttackLeast, (long)Ev::AttackMost); limited += want == Ev::AttackMost || want == -Ev::AttackLeast;
        for (int z = 0; z < 2; z++) { n++; if (b[z].attackPart() != want) { if (bad++ < 5) std::printf("different: %d %d (side %d)\n", b[z].attackPart(), want, z); } }
        if (boards.size() < 20000) boards.push_back(b[0]);
    }
    std::printf("%ld comparisons, %ld different, %.2f%% at the limit\n", n, bad, 200.0 * limited / n);
    std::printf("%.1f features on average, %d at most\n", (double)rowsum / v.size(), most);
    // time: unrelated positions one after the other (compact, so that reading them costs nothing)
    struct Small { u64 bb[8]; int white, set; }; std::vector<Small> sm; for (auto& b : boards) { Small q; std::memcpy(q.bb, b.BB, 64); q.white = splitmix64(*(u64*)&n) & 1; q.set = b.pieceSet(); sm.push_back(q); }
    double best = 1e9; long sum = 0;
    for (int rep = 0; rep < REPS; rep++) { const auto t = std::chrono::steady_clock::now(); for (auto& q : sm) sum += Ev::attacks(q.bb, q.white, q.set); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() * 1e9 / sm.size()); }
    std::printf("%.1f ns per call (%ld)\n", best, sum);
}
