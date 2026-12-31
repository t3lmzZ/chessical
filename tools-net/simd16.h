// 16 numbers at a time: AVX-512 where the CPU has it, otherwise two AVX2 halves. Only what the tools need
#pragma once
#include <immintrin.h>
#include <climits>
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
using V16f = __m512; using V16i = __m512i; using M16 = __mmask16;
#define v16_load_ps _mm512_load_ps
#define v16_loadu_ps _mm512_loadu_ps
#define v16_store_ps _mm512_store_ps
#define v16_storeu_ps _mm512_storeu_ps
#define v16_set1_ps _mm512_set1_ps
#define v16_setzero_ps _mm512_setzero_ps
#define v16_add_ps _mm512_add_ps
#define v16_mul_ps _mm512_mul_ps
#define v16_div_ps _mm512_div_ps
#define v16_sqrt_ps _mm512_sqrt_ps
#define v16_min_ps _mm512_min_ps
#define v16_max_ps _mm512_max_ps
#define v16_fmadd_ps _mm512_fmadd_ps
#define v16_fnmadd_ps _mm512_fnmadd_ps
#define v16_reduce_add_ps _mm512_reduce_add_ps
#define v16_mask_reduce_add_ps _mm512_mask_reduce_add_ps
#define v16_maskz_mul_ps _mm512_maskz_mul_ps
#define v16_mask_mov_ps _mm512_mask_mov_ps
#define v16_cmp_ps_mask _mm512_cmp_ps_mask
#define v16_set1_epi32 _mm512_set1_epi32
#define v16_loadu_si512 _mm512_loadu_si512
#define v16_mask_max_epi32 _mm512_mask_max_epi32
#define v16_reduce_max_epi32 _mm512_reduce_max_epi32
#define v16_cmpeq_epi32_mask _mm512_cmpeq_epi32_mask
#else
#define V16_INLINE __attribute__((always_inline)) static inline
struct V16f { __m256 a, b; };
struct V16i { __m256i a, b; };
using M16 = unsigned short;
V16_INLINE V16f v16_load_ps(const float* p) { return { _mm256_load_ps(p), _mm256_load_ps(p + 8) }; }
V16_INLINE V16f v16_loadu_ps(const float* p) { return { _mm256_loadu_ps(p), _mm256_loadu_ps(p + 8) }; }
V16_INLINE void v16_store_ps(float* p, V16f x) { _mm256_store_ps(p, x.a); _mm256_store_ps(p + 8, x.b); }
V16_INLINE void v16_storeu_ps(float* p, V16f x) { _mm256_storeu_ps(p, x.a); _mm256_storeu_ps(p + 8, x.b); }
V16_INLINE V16f v16_set1_ps(float v) { const __m256 x = _mm256_set1_ps(v); return { x, x }; }
V16_INLINE V16f v16_setzero_ps() { return { _mm256_setzero_ps(), _mm256_setzero_ps() }; }
V16_INLINE V16f v16_add_ps(V16f x, V16f y) { return { _mm256_add_ps(x.a, y.a), _mm256_add_ps(x.b, y.b) }; }
V16_INLINE V16f v16_mul_ps(V16f x, V16f y) { return { _mm256_mul_ps(x.a, y.a), _mm256_mul_ps(x.b, y.b) }; }
V16_INLINE V16f v16_div_ps(V16f x, V16f y) { return { _mm256_div_ps(x.a, y.a), _mm256_div_ps(x.b, y.b) }; }
V16_INLINE V16f v16_sqrt_ps(V16f x) { return { _mm256_sqrt_ps(x.a), _mm256_sqrt_ps(x.b) }; }
V16_INLINE V16f v16_min_ps(V16f x, V16f y) { return { _mm256_min_ps(x.a, y.a), _mm256_min_ps(x.b, y.b) }; }
V16_INLINE V16f v16_max_ps(V16f x, V16f y) { return { _mm256_max_ps(x.a, y.a), _mm256_max_ps(x.b, y.b) }; }
V16_INLINE V16f v16_fmadd_ps(V16f x, V16f y, V16f z) { return { _mm256_fmadd_ps(x.a, y.a, z.a), _mm256_fmadd_ps(x.b, y.b, z.b) }; }
V16_INLINE V16f v16_fnmadd_ps(V16f x, V16f y, V16f z) { return { _mm256_fnmadd_ps(x.a, y.a, z.a), _mm256_fnmadd_ps(x.b, y.b, z.b) }; }
V16_INLINE float v16_reduce_add_ps(V16f x)
{
    const __m256 s = _mm256_add_ps(x.a, x.b); __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q)); return _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
}
V16_INLINE __m256i v16_half(int bits)      // the 8 lanes whose bit is set
{
    const __m256i one = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(bits), one), one);
}
V16_INLINE V16f v16_keep(M16 k, V16f x) { return { _mm256_and_ps(x.a, _mm256_castsi256_ps(v16_half(k & 255))), _mm256_and_ps(x.b, _mm256_castsi256_ps(v16_half(k >> 8))) }; }
V16_INLINE float v16_mask_reduce_add_ps(M16 k, V16f x) { return v16_reduce_add_ps(v16_keep(k, x)); }
V16_INLINE V16f v16_maskz_mul_ps(M16 k, V16f x, V16f y) { return v16_keep(k, v16_mul_ps(x, y)); }
V16_INLINE V16f v16_mask_mov_ps(V16f x, M16 k, V16f y) { return { _mm256_blendv_ps(x.a, y.a, _mm256_castsi256_ps(v16_half(k & 255))), _mm256_blendv_ps(x.b, y.b, _mm256_castsi256_ps(v16_half(k >> 8))) }; }
template <int Op> V16_INLINE M16 v16_cmp(V16f x, V16f y) { return (M16)(_mm256_movemask_ps(_mm256_cmp_ps(x.a, y.a, Op)) | _mm256_movemask_ps(_mm256_cmp_ps(x.b, y.b, Op)) << 8); }
#define v16_cmp_ps_mask(x, y, op) v16_cmp<op>(x, y)
V16_INLINE V16i v16_set1_epi32(int v) { const __m256i x = _mm256_set1_epi32(v); return { x, x }; }
V16_INLINE V16i v16_loadu_si512(const void* p) { return { _mm256_loadu_si256((const __m256i*)p), _mm256_loadu_si256((const __m256i*)p + 1) }; }
V16_INLINE V16i v16_mask_max_epi32(V16i x, M16 k, V16i y, V16i z)
{
    return { _mm256_blendv_epi8(x.a, _mm256_max_epi32(y.a, z.a), v16_half(k & 255)), _mm256_blendv_epi8(x.b, _mm256_max_epi32(y.b, z.b), v16_half(k >> 8)) };
}
V16_INLINE int v16_reduce_max_epi32(V16i x)
{
    const __m256i m = _mm256_max_epi32(x.a, x.b); __m128i q = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    q = _mm_max_epi32(q, _mm_shuffle_epi32(q, 0x4E)); return _mm_cvtsi128_si32(_mm_max_epi32(q, _mm_shuffle_epi32(q, 0xB1)));
}
V16_INLINE M16 v16_cmpeq_epi32_mask(V16i x, V16i y) { return (M16)(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x.a, y.a))) | _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x.b, y.b))) << 8); }
#endif
