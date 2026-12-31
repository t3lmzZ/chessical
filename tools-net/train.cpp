// The trainer: tables + clamp(small network), plain CPU.
//   train out=<name> init=<name.flt> files=<list of game files> [epochs=4] [lr=0.0012] [threads=4] [pool=260000000: positions in memory, 32 bytes each]
//   train eval="<name> <name>" groups="<files>" check="<files>"     the errors of finished networks (groups: positions one move apart)
//   train check=1 init=.. files=..      the gradients against differences of the loss (exact with limit=5000 attmost=1600 attleast=1600)
// Shape: -DH=<neurons> -DKB=<king areas> -DOB=<output sets> -DATT=0 without attack terms. Writes <name>.flt, <name>.flt.att, <name>.net
#include "data.h"
#include <omp.h>
#include <fstream>
#include <map>
#include <cstddef>
const char CHESSICAL_NETWORK[] = "";
#ifndef H
#define H 512
#endif
#ifndef KB
#define KB 4
#endif
#ifndef OB
#define OB 8
#endif
#ifndef ACT          // 0 clip(x), 1 clip(x)^2, 2 products of the two halves
#define ACT 1
#endif
#ifndef G1           // neurons of the first part (0: only one part). Each part has a limit of its own
#define G1 0
#endif
#ifndef ATT          // 1: linear terms for knowledge about attacks (att.h)
#define ATT 1
#endif
#if ATT
#include "att.h"
// a small network of its own: every feature has a row of 32 numbers. The first 8 are added up directly, one for each output set;
// the other 24 are neurons, squared like the big ones
constexpr int AR = 32, AL = 8;
static_assert(OB <= AL);
struct alignas(64) AttParams { float R[att::Count][AR]; float b[AR]; float v[OB][AR]; };
constexpr size_t AN = sizeof(AttParams) / 4;
static AttParams *A_, *AM_, *AV_; static std::vector<AttParams*> AG_;
static float LA = 0.5f, LAL = -0.5f;       // the attack network's part is kept between LAL and LA
// the sum of the rows, and what comes out before the limit
static inline float attForward(const uint16_t* f, const u_int8_t* c, int n, int ob, V16f& lo, V16f& hi)
{
    const AttParams& p = *A_; lo = v16_load_ps(p.b); hi = v16_load_ps(p.b + 16);
    for (int i = 0; i < n; i++) { const V16f k = v16_set1_ps(c[i]); lo = v16_fmadd_ps(k, v16_load_ps(p.R[f[i]]), lo); hi = v16_fmadd_ps(k, v16_load_ps(p.R[f[i]] + 16), hi); }
    const V16f one = v16_set1_ps(1), zero = v16_setzero_ps(), a = v16_min_ps(v16_max_ps(lo, zero), one), b = v16_min_ps(v16_max_ps(hi, zero), one);
    const float s = v16_mask_reduce_add_ps(0xFF00, v16_mul_ps(v16_mul_ps(a, a), v16_load_ps(p.v[ob]))) + v16_reduce_add_ps(v16_mul_ps(v16_mul_ps(b, b), v16_load_ps(p.v[ob] + 16)));
    return s + v16_mask_reduce_add_ps((M16)(1 << ob), lo);
}
static inline void attBackward(AttParams& g, const uint16_t* f, const u_int8_t* c, int n, int ob, V16f lo, V16f hi, float dl)
{
    const AttParams& p = *A_; const V16f one = v16_set1_ps(1), zero = v16_setzero_ps(), d = v16_set1_ps(dl);
    V16f da[2]; const V16f x[2] = { lo, hi };
    for (int h = 0; h < 2; h++)
    {
        const M16 use = h ? 0xFFFF : 0xFF00, inside = use & v16_cmp_ps_mask(x[h], zero, _CMP_GT_OQ) & v16_cmp_ps_mask(x[h], one, _CMP_LT_OQ);
        const V16f a = v16_min_ps(v16_max_ps(x[h], zero), one);
        v16_store_ps(g.v[ob] + 16 * h, v16_add_ps(v16_load_ps(g.v[ob] + 16 * h), v16_maskz_mul_ps(use, d, v16_mul_ps(a, a))));
        da[h] = v16_maskz_mul_ps(inside, v16_mul_ps(d, v16_load_ps(p.v[ob] + 16 * h)), v16_add_ps(x[h], x[h]));
        v16_store_ps(g.b + 16 * h, v16_add_ps(v16_load_ps(g.b + 16 * h), da[h]));
    }
    da[0] = v16_mask_mov_ps(da[0], (M16)(1 << ob), d);
    for (int i = 0; i < n; i++) { const V16f k = v16_set1_ps(c[i]); float* r = g.R[f[i]]; v16_store_ps(r, v16_fmadd_ps(k, da[0], v16_load_ps(r))); v16_store_ps(r + 16, v16_fmadd_ps(k, da[1], v16_load_ps(r + 16))); }
}
static inline int attFeatures(const Rec& r, uint16_t* f, u_int8_t* c)
{
    eng::u64 by[2][6] = {}; int k = 0;
    for (uint64_t x = r.occ; x; x &= x - 1, k++) { const int code = (r.pieces[k >> 1] >> (4 * (k & 1))) & 15; by[code >> 3][code & 7] |= x & -x; }
    return att::features(by, f, c);
}
#endif
constexpr int OUTS = ACT == 2 ? H / 2 : H;
static_assert(G1 == 0 || (ACT == 1 && G1 % 16 == 0 && G1 < H));
constexpr float SCALE = 200;
using Clock = std::chrono::steady_clock;
static std::string Nets = "work/nets/";          // the folder of the networks (nets=)

struct alignas(64) Params            // everything trained, as one flat array of floats
{
    float S[768][H];                 // features shared by all king areas
    float B[KB > 1 ? KB : 0][768][H];     // what an area adds
    float bias[H];
    float V[OB][2][OUTS];
    float mg[384], eg[384];
    float ob[OB];
    float ob2[OB];
    float pad[32];
};
constexpr size_t N = sizeof(Params) / 4;
constexpr int HP = H + 16;          // rows with a gap: rows exactly 1024 or 2048 bytes apart would compete for the same places in the caches
struct alignas(64) Effective { float W[KB][768][HP]; };
struct alignas(64) Grad { float W[KB][768][HP]; float bias[H]; float V[OB][2][OUTS]; float mg[384], eg[384]; float ob[OB]; float ob2[OB]; float pad[32]; double loss; double weight; };

static Params *P_, *M_, *G2_; static Effective* E_; static std::vector<Grad*> grads;
static float LIMIT = 150 / SCALE, LIMIT2 = 0;
static float branchWeight = 1, powerLoss = 2, boundWeight = 0.3f, leafWeight = 1;
static u_int8_t kingArea[64];

static inline int area(int ksq) { return kingArea[ksq]; }     // of the mirrored king square (files a-d)

struct Decoded { int n; int us[32], them[32]; int bu, bt; int tab[32]; float sign[32]; float phase; int ob; };
static inline void decode(const Rec& r, Decoded& d)
{
    static const int PV[8] = { 0, 42, 42, 86, 172, 0, 0, 0 };
    int k = 0, own = 0, enemy = 0;
    int sq[32], code[32];
    for (uint64_t x = r.occ; x; x &= x - 1, k++)
    {
        sq[k] = __builtin_ctzll(x); code[k] = (r.pieces[k >> 1] >> (4 * (k & 1))) & 15;
        if (code[k] == 5) own = sq[k]; else if (code[k] == 13) enemy = sq[k];
    }
    const int mu = (own & 4) ? 7 : 0, mt = ((enemy & 4) ? 7 : 0) ^ 56;
    d.n = k; d.bu = area(own ^ mu); d.bt = area(enemy ^ mt);
    int ph = 0;
    for (int i = 0; i < k; i++)
    {
        const int t = code[i] & 7, e = code[i] >> 3;
        d.us[i] = (e ? 384 : 0) + t * 64 + (sq[i] ^ mu);
        d.them[i] = (e ? 0 : 384) + t * 64 + (sq[i] ^ mt);
        d.tab[i] = t * 64 + (e ? sq[i] : sq[i] ^ 56); d.sign[i] = e ? -1.f : 1.f;
        ph += PV[t];
    }
    d.phase = std::min(ph, 1024) / 1024.f;
    d.ob = OB > 1 ? std::min((k - 2) * OB / 31, OB - 1) : 0;
}
using V16 = V16f;
static inline void accumulate(const float (*W)[HP], const int* idx, int n, const float* bias, float* out)
{
    constexpr int BLOCK = 8;                    // 8 registers = 128 neurons at a time
    for (int h = 0; h < H; h += 16 * BLOCK)
    {
        const int regs = std::min(BLOCK, (H - h) / 16);
        V16f a[BLOCK];
        for (int j = 0; j < regs; j++) a[j] = v16_load_ps(bias + h + 16 * j);
        for (int i = 0; i < n; i++) { const float* w = W[idx[i]] + h; for (int j = 0; j < regs; j++) a[j] = v16_add_ps(a[j], v16_load_ps(w + 16 * j)); }
        for (int j = 0; j < regs; j++) v16_store_ps(out + h + 16 * j, a[j]);
    }
}
static inline float forward(const Params& p, const Effective& e, const Decoded& d, float (&acc)[2][H], float (&act)[2][OUTS], float& raw, float& raw2, const Rec* rec = nullptr)
{
    accumulate(e.W[d.bu], d.us, d.n, p.bias, acc[0]);
    accumulate(e.W[d.bt], d.them, d.n, p.bias, acc[1]);
    float s = 0, s2 = 0;
    for (int v = 0; v < 2; v++)
    {
        const float* w = p.V[d.ob][v];
        if constexpr (ACT == 2) { for (int i = 0; i < OUTS; i++) { act[v][i] = std::min(std::max(acc[v][i], 0.f), 1.f) * std::min(std::max(acc[v][i + OUTS], 0.f), 1.f); s += act[v][i] * w[i]; } }
        else
        {
            for (int i = 0; i < (G1 ? G1 : OUTS); i++) { const float c = std::min(std::max(acc[v][i], 0.f), 1.f); act[v][i] = ACT == 1 ? c * c : c; s += act[v][i] * w[i]; }
            if constexpr (G1 > 0) for (int i = G1; i < OUTS; i++) { const float c = std::min(std::max(acc[v][i], 0.f), 1.f); act[v][i] = c * c; s2 += act[v][i] * w[i]; }
        }
    }
    raw = s + p.ob[d.ob]; raw2 = G1 ? s2 + p.ob2[d.ob] : 0;
#if ATT
    { uint16_t f[att::Most]; u_int8_t c[att::Most]; const int n = attFeatures(*rec, f, c); V16f lo, hi; raw += std::clamp(attForward(f, c, n, d.ob, lo, hi), LAL, LA); }
#endif
    float mg = 0, eg = 0;
    for (int i = 0; i < d.n; i++) { mg += d.sign[i] * p.mg[d.tab[i]]; eg += d.sign[i] * p.eg[d.tab[i]]; }
    return d.phase * mg + (1 - d.phase) * eg + std::clamp(raw, -LIMIT, LIMIT) + (G1 ? std::clamp(raw2, -LIMIT2, LIMIT2) : 0.f);
}
template <class T> static T* zeroedWork() { T* p = (T*)std::aligned_alloc(1 << 21, (sizeof(T) + (1 << 21) - 1) & ~size_t((1 << 21) - 1)); madvise(p, sizeof(T), MADV_HUGEPAGE); std::memset((void*)p, 0, sizeof(T)); return p; }
static inline float lossOf(float pr, float t) { return powerLoss == 2 ? (pr - t) * (pr - t) : std::pow(std::abs(pr - t), powerLoss); }

// The same for 64 positions at a time and 128 neurons at a time: the rows a block of positions needs then stay in the L2 cache
static void processBlocks(const Params& p, const Effective& e, Grad& g, const Rec* recs, int n)
{
    constexpr int M = 64, B = 128;
    struct alignas(64) Work { float acc[M][2][H], da[M][2][H]; Decoded d[M]; bool on[M]; };
    static thread_local Work* w = zeroedWork<Work>();
    for (int k0 = 0; k0 < n; k0 += M)
    {
        const int m = std::min(M, n - k0);
        for (int k = 0; k < m; k++) decode(recs[k0 + k], w->d[k]);
        for (int h = 0; h < H; h += B)
        {
            const int regs = std::min(B, H - h) / 16;
            for (int k = 0; k < m; k++) for (int v = 0; v < 2; v++)
            {
                const Decoded& d = w->d[k]; const float (*W)[HP] = e.W[v ? d.bt : d.bu]; const int* idx = v ? d.them : d.us;
                V16f a[8]; for (int j = 0; j < regs; j++) a[j] = v16_load_ps(p.bias + h + 16 * j);
                for (int i = 0; i < d.n; i++) { const float* r = W[idx[i]] + h; for (int j = 0; j < regs; j++) a[j] = v16_add_ps(a[j], v16_load_ps(r + 16 * j)); }
                for (int j = 0; j < regs; j++) v16_store_ps(w->acc[k][v] + h + 16 * j, a[j]);
            }
        }
        const V16f one = v16_set1_ps(1), zero = v16_setzero_ps();
        for (int k = 0; k < m; k++)
        {
            const Rec& r = recs[k0 + k]; const Decoded& d = w->d[k];
            float raw = p.ob[d.ob], raw2 = G1 ? p.ob2[d.ob] : 0;
            for (int v = 0; v < 2; v++)
            {
                const float* q = p.V[d.ob][v]; V16f s = zero, s2 = zero;
                for (int i = 0; i < H; i += 16) { const V16f c = v16_min_ps(v16_max_ps(v16_load_ps(w->acc[k][v] + i), zero), one); V16f& t = G1 && i >= G1 ? s2 : s; t = v16_fmadd_ps(v16_mul_ps(c, c), v16_load_ps(q + i), t); }
                raw += v16_reduce_add_ps(s); if (G1) raw2 += v16_reduce_add_ps(s2);
            }
#if ATT
            uint16_t af[att::Most]; u_int8_t ac[att::Most]; const int an = attFeatures(r, af, ac); V16f alo, ahi; const float ax = attForward(af, ac, an, d.ob, alo, ahi);
            raw += std::clamp(ax, LAL, LA);
#endif
            float mg = 0, eg = 0;
            for (int i = 0; i < d.n; i++) { mg += d.sign[i] * p.mg[d.tab[i]]; eg += d.sign[i] * p.eg[d.tab[i]]; }
            const float out = d.phase * mg + (1 - d.phase) * eg + std::clamp(raw, -LIMIT, LIMIT) + (G1 ? std::clamp(raw2, -LIMIT2, LIMIT2) : 0.f);
            const float pr = 1 / (1 + std::exp(-out)), t = r.target * (1 / 65535.f), wt = r.src == 3 ? boundWeight : r.src == 1 ? branchWeight : r.src == 2 ? leafWeight : 1.f;
            w->on[k] = false; g.weight += wt;
            if (r.src == 3 && pr >= t) continue;
            g.loss += wt * lossOf(pr, t);
            const float dl = wt * (powerLoss == 2 ? 2 * (pr - t) : powerLoss * std::pow(std::abs(pr - t), powerLoss - 1) * (pr > t ? 1 : -1)) * pr * (1 - pr);
            for (int i = 0; i < d.n; i++) { g.mg[d.tab[i]] += dl * d.sign[i] * d.phase; g.eg[d.tab[i]] += dl * d.sign[i] * (1 - d.phase); }
            const float dl1 = (raw >= LIMIT && dl < 0) || (raw <= -LIMIT && dl > 0) ? 0.f : dl, dl2 = G1 == 0 ? dl1 : (raw2 >= LIMIT2 && dl < 0) || (raw2 <= -LIMIT2 && dl > 0) ? 0.f : dl;
            if (dl1 == 0 && dl2 == 0) continue;
            w->on[k] = true; g.ob[d.ob] += dl1; if (G1) g.ob2[d.ob] += dl2;
#if ATT
            if (!((ax >= LA && dl1 < 0) || (ax <= LAL && dl1 > 0))) attBackward(*AG_[omp_get_thread_num()], af, ac, an, d.ob, alo, ahi, dl1);
#endif
            for (int v = 0; v < 2; v++)
            {
                const float* q = p.V[d.ob][v]; float* gv = g.V[d.ob][v];
                for (int i = 0; i < H; i += 16)
                {
                    const V16f a = v16_load_ps(w->acc[k][v] + i), c = v16_min_ps(v16_max_ps(a, zero), one), l = v16_set1_ps(G1 && i >= G1 ? dl2 : dl1);
                    v16_store_ps(gv + i, v16_fmadd_ps(l, v16_mul_ps(c, c), v16_load_ps(gv + i)));
                    const M16 inside = v16_cmp_ps_mask(a, zero, _CMP_GT_OQ) & v16_cmp_ps_mask(a, one, _CMP_LT_OQ);
                    const V16f x = v16_maskz_mul_ps(inside, v16_mul_ps(l, v16_load_ps(q + i)), v16_add_ps(a, a));
                    v16_store_ps(w->da[k][v] + i, x); v16_store_ps(g.bias + i, v16_add_ps(v16_load_ps(g.bias + i), x));
                }
            }
        }
        for (int h = 0; h < H; h += B)
        {
            const int regs = std::min(B, H - h) / 16;
            for (int k = 0; k < m; k++) if (w->on[k]) for (int v = 0; v < 2; v++)
            {
                const Decoded& d = w->d[k]; float (*G)[HP] = g.W[v ? d.bt : d.bu]; const int* idx = v ? d.them : d.us;
                V16f a[8]; for (int j = 0; j < regs; j++) a[j] = v16_load_ps(w->da[k][v] + h + 16 * j);
                for (int i = 0; i < d.n; i++) { float* o = G[idx[i]] + h; for (int j = 0; j < regs; j++) v16_store_ps(o + 16 * j, v16_add_ps(v16_load_ps(o + 16 * j), a[j])); }
            }
        }
    }
}
static void process(const Params& p, const Effective& e, Grad& g, const Rec* recs, const uint32_t* order, int n)
{
    if constexpr (ACT == 1) if (!order) { processBlocks(p, e, g, recs, n); return; }
    alignas(64) float acc[2][H], act[2][OUTS], da[H];
    Decoded d;
    for (int k = 0; k < n; k++)
    {
        const Rec& r = recs[order ? order[k] : k];
        if (order && k + 4 < n) _mm_prefetch((const char*)&recs[order[k + 4]], _MM_HINT_T0);
        decode(r, d);
        float raw, raw2;
        const float out = forward(p, e, d, acc, act, raw, raw2, &r);
        const float pr = 1 / (1 + std::exp(-out)), t = r.target * (1 / 65535.f), w = r.src == 3 ? boundWeight : r.src == 1 ? branchWeight : r.src == 2 ? leafWeight : 1.f;
        if (r.src == 3 && pr >= t) { g.weight += w; continue; }                  // a refuted move: the other side has at least t
        g.loss += w * lossOf(pr, t); g.weight += w;
        float dl = w * (powerLoss == 2 ? 2 * (pr - t) : powerLoss * std::pow(std::abs(pr - t), powerLoss - 1) * (pr > t ? 1 : -1)) * pr * (1 - pr);
        for (int i = 0; i < d.n; i++) { g.mg[d.tab[i]] += dl * d.sign[i] * d.phase; g.eg[d.tab[i]] += dl * d.sign[i] * (1 - d.phase); }
        // at the limit only what leads back inside counts, for each part by itself
        const float dl1 = (raw >= LIMIT && dl < 0) || (raw <= -LIMIT && dl > 0) ? 0.f : dl, dl2 = G1 == 0 ? dl1 : (raw2 >= LIMIT2 && dl < 0) || (raw2 <= -LIMIT2 && dl > 0) ? 0.f : dl;
        if (dl1 == 0 && dl2 == 0) continue;
        g.ob[d.ob] += dl1; if (G1) g.ob2[d.ob] += dl2;
        for (int v = 0; v < 2; v++)
        {
            const float* w2 = p.V[d.ob][v]; float* gv = g.V[d.ob][v];
            if constexpr (ACT == 2)
                for (int i = 0; i < OUTS; i++)
                {
                    const float a = acc[v][i], b = acc[v][i + OUTS], ca = std::min(std::max(a, 0.f), 1.f), cb = std::min(std::max(b, 0.f), 1.f);
                    gv[i] += dl * act[v][i];
                    da[i] = (a > 0 && a < 1) ? dl * w2[i] * cb : 0.f; da[i + OUTS] = (b > 0 && b < 1) ? dl * w2[i] * ca : 0.f;
                }
            else
            {
                auto part = [&](int from, int to, float dl) __attribute__((always_inline))
                {
                    for (int i = from; i < to; i++)
                    {
                        const float a = acc[v][i];
                        gv[i] += dl * act[v][i];
                        da[i] = (a > 0 && a < 1) ? dl * w2[i] * (ACT == 1 ? 2 * a : 1.f) : 0.f;
                    }
                };
                part(0, G1 ? G1 : OUTS, dl1);
                if constexpr (G1 > 0) part(G1, OUTS, dl2);
            }
            for (int i = 0; i < H; i++) g.bias[i] += da[i];
            const int* idx = v ? d.them : d.us;
            float (*gw)[HP] = g.W[v ? d.bt : d.bu];
            for (int i = 0; i < d.n; i++) { float* o = gw[idx[i]]; for (int j = 0; j < H; j += 16) v16_store_ps(o + j, v16_add_ps(v16_load_ps(o + j), v16_load_ps(da + j))); }
        }
    }
}
static void effective()
{
#pragma omp parallel for schedule(static)
    for (int f = 0; f < 768; f++) for (int b = 0; b < KB; b++) for (int j = 0; j < H; j++) E_->W[b][f][j] = P_->S[f][j] + (KB > 1 ? P_->B[b][f][j] : 0.f);
}
static double validate(const std::vector<Rec>& v, double* parts = nullptr)
{
    double sum = 0, w = 0, s0 = 0, n0 = 0, s1 = 0, n1 = 0, s3 = 0, n3 = 0, s2 = 0, n2 = 0;
#pragma omp parallel for schedule(static) reduction(+ : sum, w, s0, n0, s1, n1, s3, n3, s2, n2)
    for (size_t i = 0; i < v.size(); i++)
    {
        alignas(64) float acc[2][H], act[2][OUTS]; Decoded d; float raw, raw2;
        decode(v[i], d);
        const float out = forward(*P_, *E_, d, acc, act, raw, raw2, &v[i]), pr = 1 / (1 + std::exp(-out)), t = v[i].target * (1 / 65535.f), l = (pr - t) * (pr - t);
        if (v[i].src == 3) { s3 += pr < t ? l : 0; n3++; continue; }
        sum += l; w += 1;
        if (v[i].src == 2) { s2 += l; n2++; } else if (v[i].src) { s1 += l; n1++; } else { s0 += l; n0++; }
    }
    if (parts) { parts[0] = s0 / std::max(1.0, n0); parts[1] = s1 / std::max(1.0, n1); parts[2] = s3 / std::max(1.0, n3); parts[3] = s2 / std::max(1.0, n2); }
    return sum / std::max(1.0, w);
}
template <class T> static T* zeroed(size_t n = 1) { T* p = (T*)std::aligned_alloc(1 << 21, (n * sizeof(T) + (1 << 21) - 1) & ~size_t((1 << 21) - 1)); madvise(p, n * sizeof(T), MADV_HUGEPAGE); std::memset((void*)p, 0, n * sizeof(T)); return p; }
static std::string arg(int argc, char** argv, const char* name, const char* def)
{
    const size_t n = std::strlen(name);
    for (int i = argc - 1; i > 0; i--) if (!std::strncmp(argv[i], name, n) && argv[i][n] == '=') return argv[i] + n + 1;      // the last one counts
    return def;
}
static double num(int c, char** v, const char* n, const char* d) { return std::atof(arg(c, v, n, d).c_str()); }

// whole numbers. File: "CNT2", neurons, limit, shift, act, king areas, output sets, king area map; tables, features, bias, output weights (16 bit), output bias (32 bit)
constexpr int QA = 255;
static void save(const std::string& path, int shift)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    int head[8] = { 0x32544E43, H, (int)std::lround(LIMIT * SCALE), shift, ACT, KB, OB, G1 };
    std::fwrite(head, 4, 8, f); std::fwrite(kingArea, 1, 64, f);
    if (G1) { const int l2 = (int)std::lround(LIMIT2 * SCALE); std::fwrite(&l2, 4, 1, f); }
    auto q = [](double x) { return (int16_t)std::clamp<long>(std::lround(x), -32767, 32767); };
    std::vector<int16_t> t;
    for (float x : P_->mg) t.push_back(q(x * SCALE));
    for (float x : P_->eg) t.push_back(q(x * SCALE));
    for (int b = 0; b < KB; b++) for (int i = 0; i < 768; i++) for (int j = 0; j < H; j++) t.push_back(q(E_->W[b][i][j] * QA));
    for (int j = 0; j < H; j++) t.push_back(q(P_->bias[j] * QA));
    const double ws = SCALE * (1 << shift) / (ACT ? QA * QA : QA);
    double sumMax = 0; int big = 0;
    for (int b = 0; b < OB; b++) { double s = 0; for (int v = 0; v < 2; v++) for (int j = 0; j < OUTS; j++) { const int16_t w = q(P_->V[b][v][j] * ws); t.push_back(w); s += std::abs((int)w) * (double)(ACT ? QA * QA : QA); big = std::max(big, std::abs((int)w)); } sumMax = std::max(sumMax, s); }
    std::fwrite(t.data(), 2, t.size(), f);
    for (int b = 0; b < OB; b++) { const int o = (int)std::lround(P_->ob[b] * SCALE * (1 << shift)); std::fwrite(&o, 4, 1, f); }
    if (G1) for (int b = 0; b < OB; b++) { const int o = (int)std::lround(P_->ob2[b] * SCALE * (1 << shift)); std::fwrite(&o, 4, 1, f); }
#if ATT
    {
        // "ATT2", features, limit, units per centipawn of the 8 direct numbers, numbers per row; rows, bias, output weights (all 16 bit)
        int h2[6] = { 0x32545441, att::Count, (int)std::lround(-LAL * SCALE), (int)std::lround(LA * SCALE), 16, AR }; std::fwrite(h2, 4, 6, f); std::vector<int16_t> a; double most = 0;
        for (auto& r : A_->R) for (int j = 0; j < AR; j++) { a.push_back(q(r[j] * (j < AL ? SCALE * 16 : QA))); if (j >= AL) most = std::max(most, (double)std::abs(r[j])); }
        for (int j = 0; j < AR; j++) a.push_back(j < AL ? 0 : q(A_->b[j] * QA));
        for (int b = 0; b < OB; b++) for (int j = 0; j < AR; j++) a.push_back(j < AL ? 0 : (int16_t)std::clamp<long>(std::lround(A_->v[b][j] * ws), -128, 128));
        std::fwrite(a.data(), 2, a.size(), f); std::printf("attack network: largest feature %.2f\n", most);
    }
#endif
    std::fclose(f);
    std::printf("saved %s: shift %d, largest output weight %d, largest possible sum %.0f (%.2f of 2^31)\n", path.c_str(), shift, big, sumMax, sumMax / 2147483648.0);
}
static void saveFloat(const std::string& path) { FILE* f = std::fopen(path.c_str(), "wb"); int head[4] = { H, KB, OB, ACT | 256 | G1 << 16 }; std::fwrite(head, 4, 4, f); std::fwrite(P_, sizeof(Params), 1, f); std::fclose(f);
#if ATT
    f = std::fopen((path + ".att").c_str(), "wb"); std::fwrite(A_, sizeof(AttParams), 1, f); std::fclose(f);
#endif
}
// also starts from a network with one king area and one set of output weights: every area and set begins with the same values
static bool loadFloat(const std::string& path)
{
    // 'ob2' came later: files without it (bit 8 not set) have one part
    FILE* f = std::fopen(path.c_str(), "rb"); if (!f) return false; int head[4];
    bool ok = std::fread(head, 4, 4, f) == 4 && head[0] == H && (head[3] & 255) == ACT;
    const bool two = head[3] & 256; const int kb = head[1], ob = head[2];
    if (ok && kb == KB && ob == OB)
    {
        std::memset((void*)P_, 0, sizeof(Params));
        ok = std::fread(P_, 1, offsetof(Params, ob2), f) == offsetof(Params, ob2) && (!two || std::fread(P_->ob2, 4, OB, f) == OB);
    }
    else if (ok && kb == 1 && ob == 1)
    {
        struct Simple { float S[768][H]; float bias[H]; float V[2][OUTS]; float mg[384], eg[384]; float ob[1], ob2[1]; };
        static Simple q; q.ob2[0] = 0; ok = std::fread(&q, 1, offsetof(Simple, ob2), f) == offsetof(Simple, ob2) && (!two || std::fread(q.ob2, 4, 1, f) == 1);
        std::memset((void*)P_, 0, sizeof(Params));
        std::memcpy(P_->S, q.S, sizeof q.S); std::memcpy(P_->bias, q.bias, sizeof q.bias); std::memcpy(P_->mg, q.mg, sizeof q.mg); std::memcpy(P_->eg, q.eg, sizeof q.eg);
        for (int b = 0; b < OB; b++) { std::memcpy(P_->V[b], q.V, sizeof q.V); P_->ob[b] = q.ob[0]; P_->ob2[b] = q.ob2[0]; }
    }
    else if (ok && kb == 4 && KB == 8 && ob == OB)
    {
        struct Four { float S[768][H]; float B[4][768][H]; float bias[H]; float V[OB][2][OUTS]; float mg[384], eg[384]; float ob[OB], ob2[OB]; };
        static Four q; ok = std::fread(&q, 1, offsetof(Four, ob2), f) == offsetof(Four, ob2);
        std::memset((void*)P_, 0, sizeof(Params));
        std::memcpy(P_->S, q.S, sizeof q.S); std::memcpy(P_->bias, q.bias, sizeof q.bias); std::memcpy(P_->V, q.V, sizeof q.V); std::memcpy(P_->mg, q.mg, sizeof q.mg); std::memcpy(P_->eg, q.eg, sizeof q.eg); std::memcpy(P_->ob, q.ob, sizeof q.ob);
        if constexpr (KB == 8) for (int sq = 0; sq < 64; sq++) if ((sq & 7) < 4) { const int old = sq >= 16 ? 3 : sq >= 8 ? 2 : (sq & 3) >= 2 ? 1 : 0; std::memcpy(P_->B[kingArea[sq]], q.B[old], sizeof q.B[old]); }
    }
    else ok = false;
    std::fclose(f);
#if ATT
    f = std::fopen((path + ".att").c_str(), "rb"); if (f) { if (std::fread(A_, sizeof(AttParams), 1, f) != 1) { std::printf("(%s: attack network of another shape)\n", path.c_str()); ok = false; } std::fclose(f); } else std::printf("(%s: no attack network, it starts at 0)\n", path.c_str());
#endif
    return ok;
}

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    eng::initBitboards(); eng::initZobrist();
    const int threads = (int)num(argc, argv, "threads", "4");
    omp_set_num_threads(threads); Nets = arg(argc, argv, "nets", "work/nets/");
    LIMIT = (float)(num(argc, argv, "limit", "300") / SCALE); LIMIT2 = (float)(num(argc, argv, "limit2", "100") / SCALE); branchWeight = (float)num(argc, argv, "bw", "1"); powerLoss = (float)num(argc, argv, "pow", "2"); boundWeight = (float)num(argc, argv, "boundw", "0.3"); leafWeight = (float)num(argc, argv, "lw", "1");
    for (int s = 0; s < 64; s++)      // king areas (squares on files a-d): 1: all, 2: first rank or not, 4: a1-c1/b.. etc.
    {
        const int r = s >> 3, f = s & 7;
        if (KB == 8 && num(argc, argv, "map", "1") == 2) { kingArea[s] = (uint8_t)(r == 0 ? f : r == 1 ? 4 + (f >= 2) : r <= 3 ? 6 : 7); continue; }
        kingArea[s] = (uint8_t)(KB == 1 ? 0 : KB == 2 ? (r > 1) : KB == 3 ? (r > 1 ? 2 : f >= 2 ? 1 : 0) : KB == 4 ? (r > 1 ? 3 : r == 1 ? 2 : f >= 2 ? 1 : 0) : std::min(KB - 1, (r > 2 ? 6 : r * 2) + (f >= 2)));
    }
    P_ = zeroed<Params>(); M_ = zeroed<Params>(); G2_ = zeroed<Params>(); E_ = zeroed<Effective>();
    for (int t = 0; t < threads; t++) grads.push_back(zeroed<Grad>());
#if ATT
    LA = (float)(num(argc, argv, "attmost", "300") / SCALE); LAL = -(float)(num(argc, argv, "attleast", "60") / SCALE);
    A_ = zeroed<AttParams>(); AM_ = zeroed<AttParams>(); AV_ = zeroed<AttParams>(); for (int t = 0; t < threads; t++) AG_.push_back(zeroed<AttParams>());
    { eng::u64 q = 4711; auto u = [&](float a) { return (float)(((eng::splitmix64(q) >> 11) * (1.0 / 9007199254740992.0) * 2 - 1) * a); }; for (auto& r : A_->R) for (int j = AL; j < AR; j++) r[j] = u(0.05f); for (int j = AL; j < AR; j++) A_->b[j] = 0.2f + u(0.1f); for (auto& r : A_->v) for (int j = AL; j < AR; j++) r[j] = u(0.05f); }
#endif

    // ---- eval="name name ...": the errors of finished networks on a separate check set (check=<files>)
    if (const std::string names = arg(argc, argv, "eval", ""); !names.empty())
    {
        data::Options o; o.k = num(argc, argv, "k", "163"); o.lambda = num(argc, argv, "lambda", "0"); std::vector<Rec> none, v; std::istringstream fs(arg(argc, argv, "check", "")); std::string f;
        while (fs >> f) data::load(f, o, none, v, 100);
        // ens=1: the average of all these networks as if it were one
        if (num(argc, argv, "ens", "0") > 0)
        {
            std::vector<float> sum(v.size(), 0); std::istringstream es(names); std::string m; int count = 0;
            while (es >> m)
            {
                if (!loadFloat(Nets + m + ".flt")) continue;
                effective(); count++;
#pragma omp parallel for schedule(static)
                for (size_t i = 0; i < v.size(); i++) { alignas(64) float acc[2][H], act[2][OUTS]; Decoded d; float raw, raw2; decode(v[i], d); sum[i] += forward(*P_, *E_, d, acc, act, raw, raw2, &v[i]); }
            }
            double l[4] = {}, c[4] = {};
            for (size_t i = 0; i < v.size(); i++) { const double pr = 1 / (1 + std::exp(-sum[i] / count)), t = v[i].target / 65535.0; l[v[i].src] += (pr - t) * (pr - t); c[v[i].src]++; }
            std::printf("average of %d: games %.6f  branches %.6f  leaves %.6f\n", count, l[0] / c[0], l[1] / c[1], l[2] / c[2]);
        }
        std::istringstream ns(names); std::string n;
        while (ns >> n)
        {
            if (!loadFloat(Nets + n + ".flt")) { std::printf("%s: other shape\n", n.c_str()); continue; }
            effective(); const std::string n0 = n;
            // round=...: 1 output weights, 2 rows of the pieces, 4 attack network, 8 tables, as in the file for the engine
            const int rd = (int)num(argc, argv, "round", "0"); auto q = [](float& x, double unit) { x = (float)(std::lround(x * unit) / unit); };
            if (rd & 1) for (auto& a : P_->V) for (auto& b : a) for (float& x : b) q(x, SCALE * 16384.0 / 65025);
            if (rd & 2) { for (int b = 0; b < KB; b++) for (int f = 0; f < 768; f++) for (int j = 0; j < H; j++) q(E_->W[b][f][j], 255); for (float& x : P_->bias) q(x, 255); }
#if ATT
            if (rd & 4) { for (auto& r : A_->R) for (int j = 0; j < AR; j++) q(r[j], j < AL ? SCALE * 16 : 255); for (float& x : A_->b) q(x, 255); for (auto& r : A_->v) for (float& x : r) q(x, SCALE * 16384.0 / 65025); }
#endif
            if (rd & 8) { for (float& x : P_->mg) q(x, SCALE); for (float& x : P_->eg) q(x, SCALE); }
            // groups=<files>: positions one move apart. Only the differences within a group count
            if (const std::string gf = arg(argc, argv, "groups", ""); !gf.empty())
            {
                std::istringstream gs(gf); std::string f; double sum = 0, own = 0, plain = 0; size_t nn = 0, count = 0;
                while (gs >> f)
                {
                    const std::vector<char> buf = data::readFile(f); const Rec* r = (const Rec*)buf.data(); const size_t m = buf.size() / 32; std::vector<double> e(m);
#pragma omp parallel for schedule(static)
                    for (size_t i = 0; i < m; i++) { alignas(64) float acc[2][H], act[2][OUTS]; Decoded d; float raw, raw2; decode(r[i], d); e[i] = 1 / (1 + std::exp(-forward(*P_, *E_, d, acc, act, raw, raw2, &r[i]))) - r[i].target / 65535.0; }
                    for (size_t a = 0, b; a < m; a = b)
                    {
                        double me = 0, mt = 0; for (b = a; b < m && r[b].game == r[a].game; b++) { me += e[b]; mt += r[b].target / 65535.0; }
                        me /= b - a; mt /= b - a; count += b - a - 1; nn += b - a;
                        for (size_t i = a; i < b; i++) { sum += (e[i] - me) * (e[i] - me); own += (r[i].target / 65535.0 - mt) * (r[i].target / 65535.0 - mt); plain += e[i] * e[i]; }
                    }
                }
                std::printf("%-10s neighbours %.6f  (no opinion %.6f)  each by itself %.6f  (%zu positions)\n", n0.c_str(), sum / count, own / count, plain / nn, nn); if (v.empty()) continue;
            }
            double p[4]; validate(v, p); std::printf("%-10s games %.6f  branches %.6f  leaves %.6f  (%zu positions)\n", n.c_str(), p[0], p[1], p[3], v.size());
        }
        return 0;
    }
    // ---- positions: every line of the list is a file and, if wanted, the part of its games that is used (a different one in every epoch).
    // What doesn't fit into memory ("pool" positions) is worked through in portions of whole files, in a new order in every epoch
    struct Source { std::string path; double part = 1; size_t count = 0; };
    std::vector<Source> src;
    if (FILE* f = std::fopen(arg(argc, argv, "files", "").c_str(), "r")) { char line[1000]; while (std::fgets(line, sizeof line, f)) { std::istringstream ls(line); Source x; if (ls >> x.path) { double q; if (ls >> q) x.part = q; src.push_back(x); } } std::fclose(f); }
    data::Options o; o.lambda = num(argc, argv, "lambda", "0.85"); o.k = num(argc, argv, "k", "0"); o.bounds = (int)num(argc, argv, "bounds", "0"); o.gpart = num(argc, argv, "gpart", "1"); o.bpart = num(argc, argv, "bpart", "1");
    const auto t0 = Clock::now();
    auto since = [&](auto t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    std::vector<Rec> train, valid;
    eng::u64 seed = (eng::u64)num(argc, argv, "seed", "1") * 7919;
    const size_t want = (size_t)num(argc, argv, "max", "0"), pool = (size_t)num(argc, argv, "pool", "260000000");
    double loadSeconds = 0;
    // loads the files with these numbers into 'train' and shuffles; 'keep': their check positions are kept, too
    auto loadPool = [&](const std::vector<int>& which, int epoch, bool keep)
    {
        const auto t = Clock::now();
        std::vector<std::vector<Rec>> part(which.size()), va(which.size());
        std::vector<Rec>().swap(train);
        size_t reserve = 0; for (int w : which) reserve += (size_t)(src[w].count * 1.02) + 1000;
        train.reserve(reserve);
        std::mutex m;
#pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < which.size(); i++)
        {
            data::Options q = o; q.gpart *= src[which[i]].part; q.bpart *= src[which[i]].part; q.epoch = epoch;
            std::vector<Rec> tr, v;
            data::load(src[which[i]].path, q, tr, v);
            src[which[i]].count = std::max(src[which[i]].count, tr.size());
            std::lock_guard<std::mutex> lock(m);
            train.insert(train.end(), tr.begin(), tr.end());
            if (keep) valid.insert(valid.end(), v.begin(), v.end());
        }
        const int parts = 4 * threads; std::vector<eng::u64> seeds(parts); for (auto& x : seeds) x = eng::splitmix64(seed) ^ 0xABCDEF;
#pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < parts; p++)         // each part by itself: the batches are put together from chunks of all of them
        {
            Rec* const a = train.data() + train.size() * p / parts; const size_t n = train.size() * (p + 1) / parts - train.size() * p / parts;
            for (size_t i = n; i > 1; i--) std::swap(a[i - 1], a[(size_t)(((unsigned __int128)eng::splitmix64(seeds[p]) * i) >> 64)]);
        }
        loadSeconds += since(t);
    };
    size_t total = 0;
    {
        // a first count from the file sizes (about 9 bytes per position of the older files, 14 with refuted moves and tree positions)
        std::vector<int> all(src.size()); for (size_t i = 0; i < src.size(); i++) { struct stat st; all[i] = (int)i; src[i].count = stat(src[i].path.c_str(), &st) ? 0 : (size_t)(st.st_size / (src[i].path.find(".rec") != std::string::npos ? 32 : 10) * src[i].part); }
        size_t guess = 0; for (auto& x : src) guess += x.count;
        for (auto& x : src) x.count = 0;
        if (guess <= pool * 13 / 10) { loadPool(all, 0, true); total = train.size(); }
        else
        {
            std::atomic<size_t> sum{ 0 };       // too much for the memory: count exactly, file by file
#pragma omp parallel for schedule(dynamic)
            for (size_t i = 0; i < src.size(); i++) { data::Options q = o; q.gpart *= src[i].part; q.bpart *= src[i].part; std::vector<Rec> tr, v; data::load(src[i].path, q, tr, v); src[i].count = tr.size(); sum += tr.size(); }
            total = sum;
        }
        std::printf("%zu files, %zu training and %zu check positions%s, %.1f s\n", src.size(), total, valid.size(), train.empty() ? " (in portions)" : "", since(t0));
    }
    const bool portions = train.empty();
    if (want && want < train.size()) { train.resize(want); total = want; }

    // ---- start values
    auto uni = [&](float a) { return (float)(((eng::splitmix64(seed) >> 11) * (1.0 / 9007199254740992.0) * 2 - 1) * a); };
    for (auto& row : P_->S) for (float& x : row) x = uni(0.06f);
    for (float& x : P_->bias) x = 0.125f + uni(0.075f);
    for (auto& s : P_->V) for (auto& v : s) for (float& x : v) x = uni(0.05f);
    { static const float mat[6] = { 80, 300, 320, 480, 950, 0 }; for (int i = 0; i < 384; i++) P_->mg[i] = P_->eg[i] = mat[i / 64] / SCALE * 0.8f; }
    const std::string init = arg(argc, argv, "init", "");
    if (!init.empty()) std::printf("start from %s: %s\n", init.c_str(), loadFloat(init) ? "ok" : "FAILED");
    effective();

    if (portions) { std::vector<int> one; size_t n = 0; for (size_t i = src.size(); i-- > 0 && n < 5000000; ) { one.push_back((int)i); n += src[i].count; } loadPool(one, 0, true); }     // (check positions from the newest files)
    if (num(argc, argv, "check", "0") > 0)       // the gradient against differences of the loss
    {
        const int n = 256; double worst = 0;
        std::vector<Rec> sample(train.begin(), train.begin() + n);
        process(*P_, *E_, *grads[0], sample.data(), nullptr, n);
        Grad& g = *grads[0];
        auto total = [&] { effective(); double l = 0; for (auto& r : sample) { alignas(64) float acc[2][H], act[2][OUTS]; Decoded d; float raw, raw2; decode(r, d); const double out = forward(*P_, *E_, d, acc, act, raw, raw2, &r), pr = 1 / (1 + std::exp(-out)), t = r.target / 65535.0; l += r.src == 3 && pr >= t ? 0 : (r.src == 3 ? boundWeight : r.src ? branchWeight : 1.0) * std::pow(std::abs(pr - t), (double)powerLoss); } return l; };
        struct Item { const char* name; float* p; double grad; };
        std::vector<Item> items;
        auto gS = [&](int f, int j) { double s = 0; for (int b = 0; b < KB; b++) s += g.W[b][f][j]; return s; };
        for (int t = 0; t < 400; t++)
        {
            const int f = (int)(eng::splitmix64(seed) % 768), j = (int)(eng::splitmix64(seed) % H), i = (int)(eng::splitmix64(seed) % 384), o = (int)(eng::splitmix64(seed) % OUTS), v = t & 1, b = (int)(eng::splitmix64(seed) % OB);
            items.push_back({ "feature", &P_->S[f][j], gS(f, j) });
            if (KB > 1) { const int kb = (int)(eng::splitmix64(seed) % KB); items.push_back({ "area", &P_->B[kb][f][j], g.W[kb][f][j] }); }
            if (t < 100) { items.push_back({ "bias", &P_->bias[j], g.bias[j] }); items.push_back({ "output", &P_->V[b][v][o], g.V[b][v][o] }); items.push_back({ "mg", &P_->mg[i], g.mg[i] }); items.push_back({ "eg", &P_->eg[i], g.eg[i] }); }
        }
        items.push_back({ "outbias", &P_->ob[0], g.ob[0] });
#if ATT
        for (int t = 0; t < 20000; t++) { const size_t i = eng::splitmix64(seed) % AN; if (((float*)AG_[0])[i] != 0) items.push_back({ i >= offsetof(AttParams, v) / 4 ? "att out" : i >= offsetof(AttParams, b) / 4 ? "att bias" : (i % AR) < AL ? "att line" : "att row", (float*)A_ + i, ((float*)AG_[0])[i] }); }
#endif
        std::map<std::string, std::array<double, 4>> stat;
        for (auto& it : items)
        {
            const float old = *it.p; const double eps = num(argc, argv, "eps", "4e-3");
            *it.p = (float)(old + eps); const double hi = total(), hx = *it.p; *it.p = (float)(old - eps); const double lo = total(), lx = *it.p; *it.p = old;
            const double diff = (hi - lo) / (hx - lx); auto& s = stat[it.name];
            s[0]++; s[1] += diff * diff; s[2] += (diff - it.grad) * (diff - it.grad); s[3] += diff * it.grad;
        }
        effective();
        for (auto& [name, s] : stat) std::printf("gradient check %-8s %4.0f values: size %.3e, difference %.3e (relative %.2e)\n", name.c_str(), s[0], std::sqrt(s[1] / s[0]), std::sqrt(s[2] / s[0]), std::sqrt(s[2] / std::max(1e-30, s[1])));
        (void)worst;
        return 0;
    }

    if (num(argc, argv, "export", "0") > 0) { const float most = (float)num(argc, argv, "vmax", "2.51"); if (ACT) for (auto& q : P_->V) for (auto& v : q) for (float& x : v) x = std::clamp(x, -most, most); save(Nets + arg(argc, argv, "out", "net") + ".net", (int)num(argc, argv, "shift", ACT ? "14" : "9")); return 0; }
    // ---- training
    const std::string out = arg(argc, argv, "out", "net");
    const double lr0 = num(argc, argv, "lr", "0.0012"), lrEnd = num(argc, argv, "lrend", "0.02"), wd = num(argc, argv, "wd", "0"), vmax = num(argc, argv, "vmax", ACT ? "2.51" : "0");      // (an output weight has to fit into 8 bits at shift 14)
    const int batch = (int)num(argc, argv, "batch", "16384"), shift = (int)num(argc, argv, "shift", ACT ? "14" : "9");
    const double epochs = num(argc, argv, "epochs", "4");
    const size_t perEpoch = std::max<size_t>(1, total / batch), steps = (size_t)std::max(1.0, epochs * perEpoch);
    const double maxSeconds = num(argc, argv, "seconds", "0");
    const float areaRate = (float)num(argc, argv, "arearate", "0.15"); [[maybe_unused]] const double attRate = num(argc, argv, "attrate", "3");
    constexpr int CHUNK = 256;
    std::vector<uint32_t> order;          // the chunks of the positions in memory, shuffled
    size_t next = 0;
    std::vector<std::vector<int>> plan; int epochNo = 0;      // the portions left of this epoch
    double b1t = 1, b2t = 1, lossSum = 0, lossW = 0;
    const auto t1 = Clock::now();
    for (size_t step = 0; step < steps; step++)
    {
        const double f = (double)step / steps, lr = lr0 * (lrEnd + (1 - lrEnd) * 0.5 * (1 + std::cos(M_PI * f)));
        const int perBatch = batch / CHUNK;
        if (next + perBatch > order.size())
        {
            if (portions)
            {
                if (plan.empty())
                {
                    std::vector<int> files(src.size()); for (size_t i = 0; i < files.size(); i++) files[i] = (int)i;
                    for (size_t i = files.size(); i > 1; i--) std::swap(files[i - 1], files[eng::splitmix64(seed) % i]);
                    const int portionCount = (int)((total + pool - 1) / pool); size_t n = 0; plan.assign(1, {});
                    for (int k : files) { if (n >= (total + portionCount - 1) / portionCount) { plan.push_back({}); n = 0; } plan.back().push_back(k); n += src[k].count; }
                    epochNo++;
                }
                loadPool(plan.back(), epochNo, false); plan.pop_back();
            }
            order.resize(train.size() / CHUNK); for (size_t i = 0; i < order.size(); i++) order[i] = (uint32_t)i;
            for (size_t i = order.size(); i > 1; i--) std::swap(order[i - 1], order[(size_t)(((unsigned __int128)eng::splitmix64(seed) * i) >> 64)]);
            next = 0;
        }
        const uint32_t* mine = &order[next]; next += perBatch;
        b1t *= 0.9; b2t *= 0.999;
        const float a = (float)(lr * std::sqrt(1 - b2t) / (1 - b1t)), scale = 1.f / batch, decay = (float)(1 - lr * wd);
#pragma omp parallel
        {
            const int t = omp_get_thread_num();
            Grad& g = *grads[t];
#pragma omp for schedule(static)
            for (int c = 0; c < perBatch; c++) process(*P_, *E_, g, train.data() + (size_t)mine[c] * CHUNK, nullptr, CHUNK);
            // the sum of all threads' gradients, then Adam, feature by feature
            const V16f va = v16_set1_ps(a), c1 = v16_set1_ps(0.9f), d1 = v16_set1_ps(0.1f * scale), c2 = v16_set1_ps(0.999f), d2 = v16_set1_ps(0.001f), ep = v16_set1_ps(1e-8f), vs = v16_set1_ps(scale), vd = v16_set1_ps(decay);
            auto adam = [&](float* p, V16f grad, float rate = 1) __attribute__((always_inline))
            {
                const size_t i = p - (float*)P_;
                float* m = (float*)M_ + i; float* v = (float*)G2_ + i;
                const V16f gs = v16_mul_ps(grad, vs);
                const V16f mm = v16_fmadd_ps(c1, v16_loadu_ps(m), v16_mul_ps(d1, grad)), vv = v16_fmadd_ps(c2, v16_loadu_ps(v), v16_mul_ps(d2, v16_mul_ps(gs, gs)));
                v16_storeu_ps(m, mm); v16_storeu_ps(v, vv);
                v16_storeu_ps(p, v16_fnmadd_ps(v16_mul_ps(va, v16_set1_ps(rate)), v16_div_ps(mm, v16_add_ps(v16_sqrt_ps(vv), ep)), v16_mul_ps(vd, v16_loadu_ps(p))));
            };
#pragma omp for schedule(static)
            for (int i = 0; i < 768; i++)
                for (int j = 0; j < H; j += 16)
                {
                    V16f all = v16_setzero_ps();
                    for (int b = 0; b < KB; b++)
                    {
                        V16f s = v16_setzero_ps();
                        for (Grad* q : grads) { s = v16_add_ps(s, v16_load_ps(&q->W[b][i][j])); v16_store_ps(&q->W[b][i][j], v16_setzero_ps()); }
                        if (KB > 1) adam(&P_->B[b][i][j], s, areaRate);
                        all = v16_add_ps(all, s);
                    }
                    adam(&P_->S[i][j], all);
                    for (int b = 0; b < KB; b++) v16_store_ps(&E_->W[b][i][j], KB > 1 ? v16_add_ps(v16_load_ps(&P_->S[i][j]), v16_loadu_ps(&P_->B[b][i][j])) : v16_load_ps(&P_->S[i][j]));
                }
#pragma omp single
            {
                const size_t first = (float*)P_->bias - (float*)P_, count = ((float*)P_->ob - (float*)P_->bias + 2 * OB + 15) / 16 * 16;     // (ends inside 'pad')
                static std::vector<float> rest; rest.assign(count + 16, 0);
                for (Grad* q : grads)
                {
                    const float* src = q->bias;
                    for (size_t i = 0; i < count; i++) rest[i] += src[i];
                    std::memset((void*)q->bias, 0, count * 4);
                    lossSum += q->loss; lossW += q->weight; q->loss = q->weight = 0;
                }
                for (size_t i = 0; i < count; i += 16) adam((float*)P_ + first + i, v16_loadu_ps(&rest[i]));
#if ATT
                const float al = a * (float)attRate, d9 = 0.1f * scale;
                float *pa = (float*)A_, *pm = (float*)AM_, *pv = (float*)AV_; const size_t firstV = offsetof(AttParams, v) / 4;
                for (size_t i = 0; i < AN; i++)
                {
                    float z = 0; for (auto* q : AG_) { z += ((float*)q)[i]; ((float*)q)[i] = 0; }
                    if (z == 0 && pm[i] == 0) continue;
                    const float zs = z * scale; pm[i] = 0.9f * pm[i] + d9 * z; pv[i] = 0.999f * pv[i] + 0.001f * zs * zs; pa[i] -= al * (pm[i] / (std::sqrt(pv[i]) + 1e-8f));
                    pa[i] = i >= firstV ? std::clamp(pa[i], -2.5f, 2.5f) : (i % AR) >= AL ? std::clamp(pa[i], -2.f, 2.f) : pa[i];
                }
#endif
                if (vmax > 0) for (auto& s : P_->V) for (auto& v : s) for (float& x : v) x = std::clamp(x, (float)-vmax, (float)vmax);
            }
        }
        const bool last = step + 1 == steps || (maxSeconds > 0 && std::chrono::duration<double>(Clock::now() - t1).count() > maxSeconds);
        const size_t every = std::max<size_t>(1, std::min(perEpoch, steps / 6 + 1));
        if ((step + 1) % every == 0 || last)
        {
            double parts[4]; const double v = validate(valid, parts), sec = std::chrono::duration<double>(Clock::now() - t1).count();
            std::printf("step %zu/%zu epoch %.1f  training %.6f  check %.6f (games %.6f, branches %.6f, refuted %.6f, leaves %.6f)  lr %.5f  %.2f M/s  %.0f s\n", step + 1, steps, (double)(step + 1) / std::max<size_t>(1, perEpoch), lossSum / std::max(1.0, lossW), v, parts[0], parts[1], parts[2], parts[3], lr, (step + 1.0) * batch / sec / 1e6, sec);
            lossSum = lossW = 0;
        }
        if (last) break;
    }
    saveFloat(Nets + out + ".flt");
    save(Nets + out + ".net", shift);
    double vm = 0, vsum = 0; for (auto& s : P_->V) for (auto& v : s) for (float x : v) { vm = std::max(vm, (double)std::abs(x)); vsum += std::abs(x); }
    float hi = -1e9, lo = 1e9; for (auto& b : E_->W) for (auto& r : b) for (float x : r) { hi = std::max(hi, x); lo = std::min(lo, x); }
    std::printf("output weights: largest %.3f, sum %.1f; features %.2f .. %.2f; output bias %.3f\n", vm, vsum, lo, hi, P_->ob[0]);
    return 0;
}
