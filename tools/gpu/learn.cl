// learn.cl: one training step of strong mode's network, the same sums as tools/train.cpp. Build options: H neurons, KB king areas, O rows of output weights in
// three groups from 0, G1 and G2 on, B positions per batch, CH chunks (each with sums of its own), WG times 32 work-items per group
// A "row" is a position seen by one side: 2p = side to move, 2p + 1 = the other one. Neurons lie in blocks of 32: A[block][row][32]
#define R (2 * B)
#define RC (R / CH)
#define S (768 * H)
#define FIX 1048576.0f        // sums are whole numbers of this fineness, because local memory has atomic additions only for them

inline uint low(uint x) { return popcount((x & (0u - x)) - 1u); }

// feat[row][32]: the features of a row, sorted into four groups (own pawns to bishops, own rooks to king, the same of the other side); seg: where each group ends
__kernel void decode(__global const uint* rec, ulong start, ulong stride, ulong count, __global ushort* feat, __global uint* seg, __global uchar* area, __global ushort4* set, __global float* y, __global float* weight,
                     __global const uchar* areaOf, __global const float* byPieces, float ik, float lambda)
{
    const uint p = get_global_id(0);
    __global const uint* r = rec + ((start + (ulong)p * stride) % count) * 8;
    uint o[2]; o[0] = r[0]; o[1] = r[1];
    const uint own = r[6] >> 24, other = r[7] & 255, n = popcount(o[0]) + popcount(o[1]);
    const uint xo = (own & 4) ? 7 : 0, xt = 56 ^ ((other & 4) ? 7 : 0);
    uint cnt[4] = { 0, 0, 0, 0 }, k = 0;
    for (; k < n; k++) { const uint pc = (r[2 + (k >> 3)] >> ((k & 7) * 4)) & 15; cnt[(pc >> 3) * 2 + ((pc & 7) >= 3 ? 1 : 0)]++; }
    uint at[2][4];
    at[0][0] = 0; at[0][1] = cnt[0]; at[0][2] = cnt[0] + cnt[1]; at[0][3] = cnt[0] + cnt[1] + cnt[2];
    at[1][0] = 0; at[1][1] = cnt[2]; at[1][2] = cnt[2] + cnt[3]; at[1][3] = cnt[2] + cnt[3] + cnt[0];
    seg[2 * p] = at[0][1] | (at[0][2] << 8) | (at[0][3] << 16) | (n << 24);
    seg[2 * p + 1] = at[1][1] | (at[1][2] << 8) | (at[1][3] << 16) | (n << 24);
    area[2 * p] = areaOf[own ^ xo]; area[2 * p + 1] = areaOf[other ^ xt];
    k = 0;
    for (uint h = 0; h < 2; h++) for (uint x = o[h]; x; x &= x - 1, k++)
    {
        const uint pc = (r[2 + (k >> 3)] >> ((k & 7) * 4)) & 15, t = pc & 7, theirs = pc >> 3, sq = h * 32 + low(x), g = t >= 3 ? 1 : 0;
        const uint a = at[0][theirs * 2 + g]++, b = at[1][(theirs ^ 1) * 2 + g]++;
        feat[p * 64 + a] = (ushort)(theirs * 384 + t * 64 + (sq ^ xo));
        feat[p * 64 + 32 + b] = (ushort)((theirs ^ 1) * 384 + t * 64 + (sq ^ xt));
    }
    set[p] = (ushort4)((ushort)((r[7] >> 8) & 255), (ushort)(G1 + ((r[7] >> 16) & 255)), (ushort)(G2 + (r[7] >> 24)), 0);
    const int score = (int)(r[6] << 16) >> 16; const uint result = (r[6] >> 16) & 3;
    const float s = 1.0f / (1.0f + exp(-(float)score * ik));
    y[p] = result == 3 ? s : lambda * s + (1 - lambda) * (float)result * 0.5f;
    weight[p] = byPieces[n];
}

// the neurons: bias + the rows of all features. A group works on 32 neurons, so their part of W stays in the cache
__kernel __attribute__((reqd_work_group_size(32, 8, 1))) void forward(__global const ushort* feat, __global const uint* seg, __global const uchar* area, __global const float* W, __global const float* Bi, __global float* A)
{
    const uint j = get_local_id(0), row = get_global_id(1), blk = get_global_id(2), n = seg[row] >> 24;
    __global const float* w = W + blk * 32 + j + (uint)area[row] * S;
    __global const ushort* f = feat + row * 32;
    float s = Bi[blk * 32 + j];
    uint k = 0;
    for (; k + 4 <= n; k += 4)
    {
        const ushort4 q = vload4(0, f + k);
        s += (w[(uint)q.x * H] + w[(uint)q.y * H]) + (w[(uint)q.z * H] + w[(uint)q.w * H]);
    }
    for (; k < n; k++) s += w[(uint)f[k] * H];
    A[(blk * R + row) * 32 + j] = s;
}

// the evaluation, its error, the gradient at the output and that of the output biases. 32 work-items share a position: each adds up every 32nd neuron
__kernel __attribute__((reqd_work_group_size(32, 8, 1))) void output(__global const float* A, __global const float* V, __global const float* C, __global const ushort4* set, __global const float* y, __global const float* weight,
                     __global float* dO, __global float* loss, __global float* lossSum, __global int* GC, int learn)
{
    const uint j = get_local_id(0), l = get_local_id(1), p = get_global_id(1); const uint4 o = convert_uint4(set[p]);
    __local float part[8 * 32]; float t = 0;
    for (uint s = 0; s < 2; s++)
    {
        __global const float* v0 = V + (o.x * 2 + s) * H + j; __global const float* v1 = V + (o.y * 2 + s) * H + j; __global const float* v2 = V + (o.z * 2 + s) * H + j; __global const float* a = A + (2 * p + s) * 32 + j;
        for (uint blk = 0; blk < H / 32; blk++) { const float x = clamp(a[blk * R * 32], 0.0f, 1.0f); t += x * x * (v0[blk * 32] + v1[blk * 32] + v2[blk * 32]); }
    }
    part[l * 32 + j] = t;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j) return;
    float net = C[o.x] + C[o.y] + C[o.z]; for (uint i = 0; i < 32; i++) net += part[l * 32 + i];
    const float q = 1.0f / (1.0f + exp(-net)), er = q - y[p], d = 2 * er * q * (1 - q) * weight[p];
    loss[p] = er * er; dO[p] = d;
    if (learn) { lossSum[p] += er * er; const int g = convert_int_rte(d * FIX); atomic_add(GC + o.x, g); atomic_add(GC + o.y, g); atomic_add(GC + o.z, g); }
}

// the rows of every king area of every chunk, in any order (the sums are whole numbers): list[chunk][area][RC] = row, its seg; filled: how many. filled has to be 0 before
__kernel void listRows(__global const uchar* area, __global const uint* seg, __global uint2* list, __global uint* filled)
{
    const uint r = get_global_id(0), at = r / RC * KB + area[r];
    list[at * RC + atomic_inc(filled + at)] = (uint2)(r, seg[r]);
}

// the gradient at every neuron, as whole numbers: E as A
__kernel __attribute__((reqd_work_group_size(32, 8, 1))) void slope(__global const float* A, __global const float* V, __global const ushort4* set, __global const float* dO, __global int* E)
{
    const uint j = get_local_id(0), row = get_global_id(1), blk = get_global_id(2), at = (blk * R + row) * 32 + j; const uint4 o = convert_uint4(set[row >> 1]);
    __global const float* v = V + (row & 1) * H + blk * 32 + j;
    const float a = A[at];
    E[at] = a > 0 && a < 1 ? convert_int_rte(dO[row >> 1] * (v[o.x * 2 * H] + v[o.y * 2 * H] + v[o.z * 2 * H]) * (a + a) * FIX) : 0;
}

// gradients of the feature weights and the neurons' bias: one group = 32 neurons, a quarter of the features of one king area, one chunk of rows
__kernel __attribute__((reqd_work_group_size(32, WG, 1))) void backward(__global const ushort* feat, __global const uint2* list, __global const uint* filled, __global const int* E, __global float* G, __global float* GB)
{
    const uint j = get_local_id(0), t = get_local_id(1), q = get_group_id(1), sub = q & 3, ar = q >> 2, c = get_group_id(2), blk = c % (H / 32), chunk = c / (H / 32), first = sub * 192;
    __local int acc[193 * 32];
    for (uint i = t; i < 193; i += WG) acc[i * 32 + j] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const int* e0 = E + blk * R * 32 + j;
    int all = 0;
    __global const uint2* mine = list + (chunk * KB + ar) * RC; const uint many = filled[chunk * KB + ar];
    for (uint i = t; i < many; i += WG)
    {
        const uint2 m = mine[i];
        const uint r = m.x, sg = m.y, from = sub ? (sg >> (8 * (sub - 1))) & 255 : 0, to = sub == 3 ? sg >> 24 : (sg >> (8 * sub)) & 255;
        if (from == to && sub) continue;
        const int g = e0[r * 32]; all += g;
        __global const ushort* f = feat + r * 32;
        for (uint k = from; k < to; k += 4)
        {
            const uint4 x = (convert_uint4(vload4(0, f + k)) - first) * 32 + j;
            atomic_add(&acc[x.x], g); if (k + 1 < to) atomic_add(&acc[x.y], g); if (k + 2 < to) atomic_add(&acc[x.z], g); if (k + 3 < to) atomic_add(&acc[x.w], g);
        }
    }
    atomic_add(&acc[192 * 32 + j], all);
    barrier(CLK_LOCAL_MEM_FENCE);
    __global float* out = G + (chunk * KB + ar) * S + first * H + blk * 32 + j;
    for (uint i = t; i < 192; i += WG) out[i * H] = (float)acc[i * 32 + j] * (1 / FIX);
    if (sub == 0 && t == 0) GB[(chunk * KB + ar) * H + blk * 32 + j] = (float)acc[192 * 32 + j] * (1 / FIX);
}

// gradients of the output weights: q = 0: the first group of rows, both sides; 1, 2: the second, own and other side; 3, 4: the third
__kernel __attribute__((reqd_work_group_size(32, WG, 1))) void backOut(__global const ushort4* set, __global const float* A, __global const float* dO, __global float* GV)
{
    const uint j = get_local_id(0), t = get_local_id(1), q = get_group_id(1), c = get_group_id(2), blk = c % (H / 32), chunk = c / (H / 32), side = q ? (q - 1) & 1 : 0;
    __local int acc[256 * 32];
    for (uint i = t; i < 256; i += WG) acc[i * 32 + j] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const float* a0 = A + blk * R * 32 + j;
    for (uint r = q ? chunk * RC + 2 * t + side : chunk * RC + t; r < (chunk + 1) * RC; r += q ? 2 * WG : WG)
    {
        const float x = clamp(a0[r * 32], 0.0f, 1.0f); if (x == 0) continue;
        const ushort4 o = set[r >> 1]; const uint row = q == 0 ? (uint)o.x * 2 + (r & 1) : q < 3 ? (uint)o.y - G1 : (uint)o.z - G2;
        atomic_add(&acc[row * 32 + j], convert_int_rte(dO[r >> 1] * x * x * FIX));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global float* out = GV + chunk * O * 2 * H + blk * 32 + j;
    for (uint i = t; i < 256; i += WG) { const uint row = q == 0 ? i : ((q < 3 ? G1 : G2) + i) * 2 + side; out[row * H] = (float)acc[i * 32 + j] * (1 / FIX); }
}

// Adam as in train.cpp: rate = with the corrections of the first steps, keep = 1 - rate * decay
inline float adam(float w, float g, __global float* m, __global float* v, float rate, float keep)
{
    const float a = 0.9f * *m + 0.1f * g, b = 0.999f * *v + 0.001f * g * g;
    *m = a; *v = b;
    return w * keep - rate * a / sqrt(b + 1e-16f);
}
#define LIMIT 1.98f
__kernel void updateRows(__global float* shared, __global float* sm, __global float* sv, __global float* own, __global float* om, __global float* ov, __global float* W, __global const float* G, float rate, float ownRate, float keep)
{
    const uint i = get_global_id(0);
    float g[KB], sum = 0;
    for (uint a = 0; a < KB; a++) { float x = 0; for (uint c = 0; c < CH; c++) x += G[(c * KB + a) * S + i]; g[a] = x * (1.0f / B); sum += g[a]; }
    const float w = clamp(adam(shared[i], sum, sm + i, sv + i, rate, keep), -LIMIT, LIMIT);
    shared[i] = w;
    for (uint a = 0; a < KB; a++)
    {
        const uint k = a * S + i;
        const float x = clamp(w + (ownRate > 0 ? adam(own[k], g[a], om + k, ov + k, ownRate, keep) : own[k]), -LIMIT, LIMIT);
        own[k] = x - w; W[k] = x;
    }
}
__kernel void update(__global float* w, __global float* m, __global float* v, __global const float* g, uint stride, uint parts, float limit, float rate, float keep)
{
    const uint i = get_global_id(0);
    float s = 0; for (uint k = 0; k < parts; k++) s += g[k * stride + i];
    const float x = adam(w[i], s * (1.0f / B), m + i, v + i, rate, keep);
    w[i] = limit > 0 ? clamp(x, -limit, limit) : x;
}
__kernel void updateBias(__global float* w, __global float* m, __global float* v, __global int* g, float rate)      // of the output
{
    const uint i = get_global_id(0); const float s = (float)g[i] * (1 / FIX) * (1.0f / B), a = 0.9f * m[i] + 0.1f * s, b = 0.999f * v[i] + 0.001f * s * s;
    g[i] = 0; m[i] = a; v[i] = b; w[i] -= rate * a / (sqrt(b) + 1e-8f);
}
