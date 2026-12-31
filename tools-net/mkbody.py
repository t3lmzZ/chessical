# the current engine source as a library for the tools: mkbody.py <source> <target> (adds AVX-512 vectors with the same results)
import sys
s=open(sys.argv[1],encoding='utf-8').read()
old='''#if CHESSICAL_AVX2
    constexpr int Lanes = 16;'''
new='''#if defined(__AVX512BW__) && defined(TOOL_AVX512)
    constexpr int Lanes = 32;
    using Vec = __m512i;
    CHESSICAL_VECTOR Vec load(const int16_t* p) { return _mm512_loadu_si512((const void*)p); }
    CHESSICAL_VECTOR void store(int16_t* p, Vec v) { _mm512_storeu_si512((void*)p, v); }
    CHESSICAL_VECTOR Vec add(Vec a, Vec b) { return _mm512_add_epi16(a, b); }
    CHESSICAL_VECTOR Vec sub(Vec a, Vec b) { return _mm512_sub_epi16(a, b); }
    CHESSICAL_VECTOR Vec clip(Vec a) { return _mm512_min_epi16(_mm512_max_epi16(a, _mm512_setzero_si512()), _mm512_set1_epi16(NetMax)); }
    CHESSICAL_VECTOR Vec weigh(Vec a, Vec w) { return _mm512_madd_epi16(_mm512_mullo_epi16(a, w), a); }
    CHESSICAL_VECTOR Vec add32(Vec a, Vec b) { return _mm512_add_epi32(a, b); }
    CHESSICAL_VECTOR Vec zero() { return _mm512_setzero_si512(); }
    CHESSICAL_VECTOR int sum32(Vec v) { return _mm512_reduce_add_epi32(v); }
#elif CHESSICAL_AVX2
    constexpr int Lanes = 16;'''
assert s.count(old)==1
def rep(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
rep('''class Searcher;
struct Board
{''','''class Searcher;
struct Board;
struct LeafSampler { bool on = false; u64 seen = 0, rng = 1; int want = 0; void offer(const Board& b, const Move& m); inline void take(const Board& b, const Move& m) { if (on) offer(b, m); } };
static LeafSampler leafSampler;
struct Board
{''')
rep('''    inline int evaluationAt(int ply) { needNet(ply); return positions[ply].signedScore(); }''','''    inline int evaluationAt(int ply) { leafSampler.take(positions[ply], Move()); needNet(ply); return positions[ply].signedScore(); }''')
rep('''    const int n = b.netAfter(m, self.netCache);''','''    leafSampler.take(b, m);
    const int n = b.netAfter(m, self.netCache);''')
rep('''    const int n = b.netAfterQuiet(m, piece, self.netCache);''','''    leafSampler.take(b, m);
    const int n = b.netAfterQuiet(m, piece, self.netCache);''')
rep('''inline int Board::LeafView::netAfter(const Move& m)
{''','''static Board sampledBoard[64]; static Move sampledMove[64];
void LeafSampler::offer(const Board& b, const Move& m)          // every position is kept with the same probability
{
    seen++;
    int slot = (int)seen - 1;
    if (slot >= want) { const u64 r = (u64)(((unsigned __int128)splitmix64(rng) * seen) >> 64); if (r >= (u64)want) return; slot = (int)r; }
    std::memcpy((void*)&sampledBoard[slot], (const void*)&b, offsetof(Board, Net)); sampledMove[slot] = m;
}
inline int Board::LeafView::netAfter(const Move& m)
{''')
open(sys.argv[2],'w',encoding='utf-8').write(s.replace(old,new))
