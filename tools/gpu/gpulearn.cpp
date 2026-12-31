// gpulearn: tools/train.cpp on the graphics card (OpenCL, straight from the driver: nothing to install). Same loss, same steps, same files
//   g++ -std=c++20 -O2 -static -pthread gpulearn.cpp -o gpulearn        (learn.cl has to lie next to the program)
//
//   gpulearn cache=<a.bin[,b.bin,...]> out=<name> init=<x.flt> k=163 lambda=0.85 lr=0.0007 lrend=0.02 epochs=3 batch=16384 even=0 areas=1 decay=0 seed=1
//
//   cache     what train.cpp writes with its option of this name. Several files are mixed
//   out       <name>.flt after every twelfth of the training, <name>.best.flt: the state with the smallest check error. For the engine:
//             train convert=<name>.flt out=<name> k=163
//   h=512     neurons; more than in init: the others start with random numbers, as in train.cpp
//   card=0    so many million positions may lie on the card at once; 0: two thirds of its memory (130 million with 6 GB). If there are more, parts take turns
//   rest=0    0.3: the card idles 30% of the time (less heat and power)
//   ch=2      the sums of a step are added up in so many parts, more: safer against overflow, a little slower
//   digits=6  of the errors shown
//   steps=0   stop after so many steps (to try something out; the schedule is that of the whole training)
//   gradcheck=1   compares the gradients with differences of the loss, and ends.   profile=1   time of every kernel
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "clmini.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8; typedef int64_t i64;
struct Position { u64 occupied; u8 pieces[16]; int16_t score; u8 result, own, other, rows[3]; }; static_assert(sizeof(Position) == 32);
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::map<std::string, std::string> opts;
static double opt(const char* k, double d) { auto i = opts.find(k); return i == opts.end() ? d : std::atof(i->second.c_str()); }
static std::string text(const char* k) { auto i = opts.find(k); return i == opts.end() ? "" : i->second; }
[[noreturn]] static void stop(const std::string& s) { std::printf("%s\n", s.c_str()); std::fflush(stdout); std::_Exit(2); }

constexpr int O = 640, G1 = 128, G2 = 384;
static int areaOf(int areas, int sq)           // as in train.cpp
{
    int f = sq & 7, r = sq >> 3; if (f > 3) f = 7 - f;
    return areas == 1 ? 0 : areas == 4 ? (r == 0 ? (f < 2 ? 0 : 1) : r == 1 ? 2 : 3)
         : areas == 6 ? (r == 0 ? std::max(0, f - 1) : std::min(r + 2, 5))
         : areas == 8 ? (r == 0 ? std::max(0, f - 1) : r == 1 ? (f < 2 ? 3 : 4) : std::min(r + 3, 7))
         : (r < 2 ? 4 * r + f : 8 + 2 * (r < 4 ? r - 2 : r < 6 ? 2 : 3) + (f > 1));
}

// ---- the card
static cl_device_id dev; static cl_context ctx; static cl_command_queue que, loadQue; static cl_program prog; static bool profile = false; static size_t used = 0;
static void check(cl_int e, const char* what) { if (e) stop("OpenCL error " + std::to_string(e) + ": " + what); }
static cl_mem tryBuffer(size_t bytes) { cl_int e; cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e); if (e) return nullptr; used += bytes; return m; }
static cl_mem buffer(size_t bytes, const void* init = nullptr)
{
    cl_mem m = tryBuffer(bytes); if (!m) stop("not enough memory on the card"); const u32 z = 0;
    if (init) check(clEnqueueWriteBuffer(que, m, 1, 0, bytes, init, 0, nullptr, nullptr), "write"); else check(clEnqueueFillBuffer(que, m, &z, 4, 0, bytes, 0, nullptr, nullptr), "fill");
    return m;
}
static void get(cl_mem m, void* to, size_t bytes) { check(clEnqueueReadBuffer(que, m, 1, 0, bytes, to, 0, nullptr, nullptr), "read"); }
struct Kernel
{
    cl_kernel k; std::string name; double ms = 0; std::vector<cl_event> ev;
    explicit Kernel(const char* n) : name(n) { cl_int e; k = clCreateKernel(prog, n, &e); check(e, n); }
    template <class T> void arg(cl_uint i, const T& v) { check(clSetKernelArg(k, i, sizeof(T), &v), name.c_str()); }
    template <class... A> void args(const A&... a) { cl_uint i = 0; (arg(i++, a), ...); }
    void run(std::initializer_list<size_t> global, std::initializer_list<size_t> local = {})
    {
        cl_event e; check(clEnqueueNDRangeKernel(que, k, (cl_uint)global.size(), nullptr, global.begin(), local.size() ? local.begin() : nullptr, 0, nullptr, profile ? &e : nullptr), name.c_str());
        if (profile) ev.push_back(e);
    }
    void collect() { for (cl_event e : ev) { cl_ulong a = 0, b = 0; clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, 8, &a, nullptr); clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, 8, &b, nullptr); ms += (double)(b - a) * 1e-6; clReleaseEvent(e); } ev.clear(); }
};

// ---- the files. Positions are dealt out in runs of 4096 (some ten games), drawn from everywhere: every part is a sample of all files
constexpr i64 RUN = 4096;
struct File { std::string name; u64 n[2]; };
struct Run { int file; i64 first; int n; };
static std::vector<File> files;
static i64 load(std::vector<Run> runs, cl_mem to, i64 room, cl_command_queue q, u64* pieces)      // onto the card; returns the number of positions
{
    std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.file != b.file ? a.file < b.file : a.first < b.first; });
    std::vector<Position> some; constexpr size_t MANY = 1 << 18; some.reserve(MANY + RUN); i64 done = 0; FILE* f = nullptr; int open = -1; i64 at = 0;
    const auto put = [&] { if (some.empty()) return; if (done + (i64)some.size() > room) stop("a part is too large"); check(clEnqueueWriteBuffer(q, to, 1, (size_t)done * 32, some.size() * 32, some.data(), 0, nullptr, nullptr), "upload"); done += (i64)some.size(); some.clear(); };
    for (const Run& r : runs)
    {
        if (r.file != open) { if (f) std::fclose(f); f = std::fopen(files[r.file].name.c_str(), "rb"); if (!f) stop("can't read " + files[r.file].name); open = r.file; at = -1; }
        if (at != r.first) _fseeki64(f, 16 + r.first * 32, SEEK_SET);
        const size_t s = some.size(); some.resize(s + r.n); if (std::fread(some.data() + s, 32, r.n, f) != (size_t)r.n) stop(files[r.file].name + " is damaged"); at = r.first + r.n;
        if (pieces) for (size_t i = s; i < some.size(); i++) pieces[std::popcount(some[i].occupied)]++;
        if (some.size() >= MANY) put();
    }
    put(); if (f) std::fclose(f);
    check(clFinish(q), "upload"); return done;
}

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; i++) { const std::string a = argv[i]; const size_t e = a.find('='); if (e == std::string::npos) stop("what is " + a + "?"); opts[a.substr(0, e)] = a.substr(e + 1); }
    const std::string out = text("out"), init = text("init"); if (text("cache").empty() || out.empty()) stop("gpulearn cache=<a.bin,...> out=<name> init=<x.flt> ...  (see the top of gpulearn.cpp)");
    const int B = std::max(1, (int)opt("batch", 16384) / 2048) * 2048, digits = (int)opt("digits", 6), WG = (int)opt("wg", 16), CH = (int)opt("ch", 2);
    const double k = opt("k", 163), epochs = opt("epochs", 3), lr = opt("lr", 0.0007), lrend = opt("lrend", 0.02), decay = opt("decay", 0), even = opt("even", 0), rest = std::clamp(opt("rest", 0), 0.0, 0.95), ownAreas = opt("areas", 1);
    const float lambda = (float)opt("lambda", 0.85); const i64 most = (i64)opt("steps", 0); profile = opt("profile", 0) > 0;
    if (CH != 1 && CH != 2 && CH != 4 && CH != 8) stop("ch: 1, 2, 4 or 8");

    // the network to start from: as loadFloat of train.cpp, for files with these 640 rows of output weights
    int H = 512, KB = 8; FILE* f = nullptr; int head[4] = { 0, 0, 8, O };
    if (!init.empty()) { f = std::fopen(init.c_str(), "rb"); if (!f || std::fread(head, 4, 4, f) != 4 || head[0] != 0x31544C46 || head[3] != O) stop("can't start from " + init); H = head[1]; KB = head[2]; }
    H = (int)opt("h", H); if (H % 32 || head[1] > H || (KB != 1 && KB != 4 && KB != 6 && KB != 8 && KB != 16)) stop("h: a multiple of 32, not less than in init");
    const size_t S = (size_t)768 * H, N[5] = { S, S * KB, (size_t)H, (size_t)O * 2 * H, O }; std::vector<float> w[5], rows(S * KB); for (int i = 0; i < 5; i++) w[i].assign(N[i], 0);
    std::mt19937_64 rng((u64)opt("seed", 1)); { std::normal_distribution<float> normal(0, 1); for (float& x : w[0]) x = 0.05f * normal(rng); for (float& x : w[3]) x = 0.05f * normal(rng); for (float& x : w[2]) x = 0.1f; }
    if (f)
    {
        for (size_t i = 0; i < w[3].size(); i++) if ((int)(i % H) >= head[1]) w[3][i] *= 0.1f;
        for (int i = 0; i < 4; i++) for (size_t r = 0; r < N[i] / H; r++) if (std::fread(&w[i][r * H], 4, head[1], f) != (size_t)head[1]) stop("can't start from " + init);
        if (std::fread(w[4].data(), 4, O, f) != O) stop("can't start from " + init);
        std::fclose(f); std::printf("starting from %s\n", init.c_str());
    }
    for (size_t i = 0; i < rows.size(); i++) rows[i] = w[0][i % S] + w[1][i];

    // the card
    if (!clLoad()) stop("no OpenCL"); cl_platform_id pl; cl_uint n = 0; clGetPlatformIDs(1, &pl, &n); cl_int e; check(clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, &n), "clGetDeviceIDs");
    ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); check(e, "clCreateContext"); que = clCreateCommandQueue(ctx, dev, profile ? CL_QUEUE_PROFILING_ENABLE : 0, &e); check(e, "clCreateCommandQueue"); loadQue = clCreateCommandQueue(ctx, dev, 0, &e); check(e, "clCreateCommandQueue");
    cl_ulong memory = 0, largest = 0; check(clGetDeviceInfo(dev, 0x101F, 8, &memory, nullptr), "memory"); check(clGetDeviceInfo(dev, 0x1010, 8, &largest, nullptr), "memory");       // CL_DEVICE_GLOBAL_MEM_SIZE, CL_DEVICE_MAX_MEM_ALLOC_SIZE
    {
        char path[MAX_PATH]; GetModuleFileNameA(nullptr, path, MAX_PATH); std::string s(path); s = s.substr(0, s.find_last_of("\\/")) + "/learn.cl"; FILE* c = std::fopen(s.c_str(), "rb"); if (!c) stop("learn.cl is missing");
        std::string src; char b[65536]; size_t r; while ((r = std::fread(b, 1, sizeof b, c)) > 0) src.append(b, r); std::fclose(c); const char* p = src.c_str(); prog = clCreateProgramWithSource(ctx, 1, &p, nullptr, &e); check(e, "program");
        char o[512]; std::snprintf(o, sizeof o, "-cl-mad-enable -cl-denorms-are-zero -cl-no-signed-zeros -DH=%d -DKB=%d -DO=%d -DG1=%d -DG2=%d -DB=%d -DCH=%d -DWG=%d", H, KB, O, G1, G2, B, CH, WG);
        if ((e = clBuildProgram(prog, 1, &dev, o, nullptr, nullptr))) { std::vector<char> log(1 << 20); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log.size(), log.data(), nullptr); stop("build error " + std::to_string(e) + "\n" + log.data()); }
    }

    // the files
    std::vector<Run> runs; i64 total = 0; u64 checkAll = 0;
    { std::stringstream list(text("cache")); std::string name; while (std::getline(list, name, ',')) { File x{ name, { 0, 0 } }; FILE* c = std::fopen(name.c_str(), "rb"); if (!c || std::fread(x.n, 8, 2, c) != 2) stop("can't read " + name); _fseeki64(c, 0, SEEK_END); if ((u64)_ftelli64(c) != 16 + 32 * (x.n[0] + x.n[1])) stop(name + " is damaged"); std::fclose(c); for (i64 i = 0; i < (i64)x.n[0]; i += RUN) runs.push_back({ (int)files.size(), i, (int)std::min<i64>(RUN, (i64)x.n[0] - i) }); total += (i64)x.n[0]; checkAll += x.n[1]; files.push_back(x); } }
    std::vector<Position> held;        // to check: the first million, of several files a part of each
    for (auto& x : files) { const u64 m = checkAll <= 1 << 20 ? x.n[1] : (u64)((double)(1 << 20) * (double)x.n[1] / (double)checkAll); const size_t s = held.size(); held.resize(s + m); FILE* c = std::fopen(x.name.c_str(), "rb"); _fseeki64(c, 16 + (i64)x.n[0] * 32, SEEK_SET); if (std::fread(held.data() + s, 32, m, c) != m) stop(x.name + " is damaged"); std::fclose(c); }
    held.resize(held.size() / 2048 * 2048); if (held.empty() || total < 100000) stop("too few positions");
    std::printf("%.2f M positions to train on, %.2f M to check, %zu file%s\n", total / 1e6, checkAll / 1e6, files.size(), files.size() > 1 ? "s" : ""); std::fflush(stdout);

    // what a step needs
    const size_t R = 2 * (size_t)B; u8 areas[64]; for (int sq = 0; sq < 64; sq++) areas[sq] = (u8)areaOf(KB, sq); std::vector<float> byPieces(33, 1.0f);
    cl_mem w0 = buffer(N[0] * 4, w[0].data()), w1 = buffer(N[1] * 4, w[1].data()), Bi = buffer(N[2] * 4, w[2].data()), V = buffer(N[3] * 4, w[3].data()), C = buffer(N[4] * 4, w[4].data()), Rows = buffer(N[1] * 4, rows.data()); cl_mem W[5] = { w0, w1, Bi, V, C }, M1[5], M2[5];
    for (int i = 0; i < 5; i++) M1[i] = buffer(N[i] * 4), M2[i] = buffer(N[i] * 4);
    cl_mem GR = buffer(N[1] * CH * 4), GB = buffer(N[2] * KB * CH * 4), GV = buffer(N[3] * CH * 4), GC = buffer(O * 4);
    cl_mem feat = buffer(R * 64 + 8), seg = buffer(R * 4), area = buffer(R), list = buffer(R * KB * 8), filled = buffer((size_t)CH * KB * 4), set = buffer(B * 8), y = buffer(B * 4), weight = buffer(B * 4), A = buffer(R * H * 4), E = buffer(R * H * 4), dO = buffer(B * 4), loss = buffer(B * 4), lossSum = buffer(B * 4), areaMem = buffer(64, areas), pieceMem = buffer(33 * 4, byPieces.data()), checkMem = buffer(held.size() * 32, held.data());
    Kernel kd("decode"), kf("forward"), kl("listRows"), ko("output"), ks("slope"), kb("backward"), kv("backOut"), kr("updateRows"), ku("update"), kc("updateBias"); Kernel* const kernels[] = { &kd, &kf, &ko, &kl, &ks, &kb, &kv, &kr, &ku, &kc };
    const float ik = (float)(1 / k); const int yes = 1, no = 0;
    kd.args(checkMem, (cl_ulong)0, (cl_ulong)1, (cl_ulong)1, feat, seg, area, set, y, weight, areaMem, pieceMem, ik, lambda); kf.args(feat, seg, area, Rows, Bi, A); ko.args(A, V, C, set, y, weight, dO, loss, lossSum, GC, no); ks.args(A, V, set, dO, E); kl.args(area, seg, list, filled); kb.args(feat, list, filled, E, GR, GB); kv.args(set, A, dO, GV);
    const size_t blocks = (size_t)H / 32;
    const auto forward = [&](cl_mem rec, u64 start, u64 stride, u64 count, bool learn)
    {
        kd.arg(0, rec); kd.arg(1, (cl_ulong)start); kd.arg(2, (cl_ulong)stride); kd.arg(3, (cl_ulong)count); ko.arg(10, learn ? yes : no);
        kd.run({ (size_t)B }); kf.run({ 32, R, blocks }, { 32, 8, 1 }); ko.run({ 32, (size_t)B }, { 32, 8 });
    };
    const auto backward = [&] { const u32 z = 0; check(clEnqueueFillBuffer(que, filled, &z, 4, 0, (size_t)CH * KB * 4, 0, nullptr, nullptr), "fill"); kl.run({ R }); ks.run({ 32, R, blocks }, { 32, 8, 1 }); kb.run({ 32, (size_t)WG * 4 * KB, blocks * CH }, { 32, (size_t)WG, 1 }); kv.run({ 32, (size_t)WG * 5, blocks * CH }, { 32, (size_t)WG, 1 }); };
    std::vector<float> l(B); double errorBy[33], countBy[33];
    const auto checkNow = [&]
    {
        double sum = 0; std::fill(errorBy, errorBy + 33, 0.0); std::fill(countBy, countBy + 33, 0.0);
        for (size_t i = 0; i < held.size(); i += B) { forward(checkMem, i, 1, held.size(), false); get(loss, l.data(), (size_t)B * 4); for (size_t j = 0; j < std::min<size_t>(B, held.size() - i); j++) { const int p = std::popcount(held[i + j].occupied); sum += l[j]; errorBy[p] += l[j]; countBy[p]++; } }
        return sum / (double)held.size();
    };

    // the parts: all on the card, or two places that take turns
    const i64 room = opt("card", 0) > 0 ? (i64)(opt("card", 0) * 1e6) : (i64)((double)memory * 0.66 / 32); const bool resident = total <= room;
    i64 size = resident ? std::min<i64>((i64)(largest / 32), (i64)48 << 20) - 2 * RUN : room / 2; std::vector<cl_mem> place; int parts = 0; i64 each = 0; const double loading = now();
    for (;; size = size * 3 / 4)
    {
        size = std::max<i64>(size, B * 2); parts = (int)((total + size - 1) / size); each = total / parts + 2 * RUN; bool ok = true;
        for (int i = 0; i < (resident ? parts : 2) && ok; i++) { cl_mem m = tryBuffer((size_t)each * 32); if (m) place.push_back(m); else ok = false; }
        if (ok) break; for (cl_mem m : place) clReleaseMemObject(m), used -= (size_t)each * 32; place.clear(); if (resident || size <= B * 2) stop("not enough memory on the card for the positions, try card=100");
    }
    if (total / parts < B) stop("too few positions for this batch");
    const auto deal = [&] { std::shuffle(runs.begin(), runs.end(), rng); std::vector<std::vector<Run>> r(parts); i64 sum = 0; for (const Run& x : runs) { r[std::min<i64>(parts - 1, sum * parts / total)].push_back(x); sum += x.n; } return r; };
    struct Part { cl_mem mem; i64 n; }; std::vector<Part> here, order; u64 pieces[33] = {};
    std::vector<std::vector<Run>> todo; std::thread loader; Part coming{}; int turn = 0; bool first = true; double waited = 0;
    const auto start = [&] { if (todo.empty()) todo = deal(); std::vector<Run> r = std::move(todo.back()); todo.pop_back(); const cl_mem to = place[turn ^= 1]; u64* h = first ? pieces : nullptr; first = false; loader = std::thread([&, r = std::move(r), to, h]() mutable { coming = { to, load(std::move(r), to, each, loadQue, h) }; }); };
    if (resident) { auto r = deal(); for (int i = 0; i < parts; i++) here.push_back({ place[i], load(r[i], place[i], each, loadQue, pieces) }); } else { start(); loader.join(); }
    const auto next = [&](bool more)          // the part to go on with
    {
        if (resident) { if (order.empty()) { order = here; std::shuffle(order.begin(), order.end(), rng); } const Part p = order.back(); order.pop_back(); return p; }
        const double t = now(); if (loader.joinable()) loader.join(); waited += now() - t; const Part p = coming; check(clFinish(que), "finish"); if (more) start(); return p;
    };
    std::printf("%d part%s of %.1f M positions (%s), %.0f MB in use on the card, loaded in %.1f s\n", parts, parts > 1 ? "s" : "", (double)total / parts / 1e6, resident ? "all on the card" : "taking turns", used / 1048576.0, now() - loading); std::fflush(stdout);

    const auto weigh = [&]                      // as in train.cpp: positions with the more errors count the less, on average 1
    {
        double sum = 0, all = 0;
        for (int p = 0; p <= 32; p++) { double e = 0, m = 0; for (int x = std::max(0, p - 1); x <= std::min(32, p + 1); x++) e += errorBy[x], m += countBy[x]; byPieces[p] = even > 0 && m >= 100 ? (float)std::pow(0.01 / (e / m), even) : 1; sum += byPieces[p] * (double)pieces[p]; all += (double)pieces[p]; }
        for (float& x : byPieces) x = (float)(x * all / sum);
        if (even > 0) { std::printf("weights by the number of pieces:"); for (int p = 2; p <= 32; p += 3) std::printf(" %d: %.2f", p, byPieces[p]); std::printf("\n"); }
        check(clEnqueueWriteBuffer(que, pieceMem, 1, 0, 33 * 4, byPieces.data(), 0, nullptr, nullptr), "write");
    };

    if (opt("gradcheck", 0) > 0)
    {
        for (int i = 0; i < 33; i++) byPieces[i] = 0.5f + 0.05f * i; check(clEnqueueWriteBuffer(que, pieceMem, 1, 0, 33 * 4, byPieces.data(), 0, nullptr, nullptr), "write"); std::vector<float> wt(B);
        const Part p = here.empty() ? coming : here[0]; if (loader.joinable()) loader.join(); const u64 stride = (u64)(p.n / B);
        const auto sum = [&](bool learn) { forward(p.mem, 0, stride, (u64)p.n, learn); get(loss, l.data(), (size_t)B * 4); get(weight, wt.data(), (size_t)B * 4); double s = 0; for (int i = 0; i < B; i++) s += (double)l[i] * wt[i]; return s; };
        sum(true); backward();
        const auto total_ = [&](cl_mem m, size_t count, int times) { std::vector<float> g(count * times); get(m, g.data(), g.size() * 4); std::vector<double> s(count, 0); for (size_t i = 0; i < g.size(); i++) s[i % count] += g[i]; return s; };
        const auto gR = total_(GR, N[1], CH), gS = total_(GR, S, CH * KB), gB = total_(GB, N[2], CH * KB), gV = total_(GV, N[3], CH); std::vector<int> c(O); get(GC, c.data(), O * 4); std::vector<double> gC(c.begin(), c.end()); for (double& x : gC) x /= 1048576.0;
        const auto test = [&](const char* name, const std::vector<double>& g, size_t from, size_t to, float eps, cl_mem m, const std::vector<float>& old, size_t apart)       // (apart: the shared rows lie in every area)
        {
            std::vector<size_t> at; for (size_t i = from; i < to; i++) at.push_back(i); std::sort(at.begin(), at.end(), [&](size_t a, size_t b) { return std::fabs(g[a]) > std::fabs(g[b]); });
            double a2 = 0, d2 = 0, worst = 0; int n = 0; const size_t reach = std::max<size_t>(1, std::min(at.size(), at.size() / 20 + 16)); std::mt19937_64 r(99);
            for (; n < 24; n++)
            {
                const size_t i = at[r() % reach];
                const auto with = [&](float d) { for (size_t j = i; j < (apart ? old.size() : i + 1); j += apart) { const float x = old[j] + d; check(clEnqueueWriteBuffer(que, m, 1, j * 4, 4, &x, 0, nullptr, nullptr), "write"); if (!apart) break; } return sum(false); };
                const double num = (with(eps) - with(-eps)) / (2 * eps); with(0); a2 += num * num; d2 += (num - g[i]) * (num - g[i]); worst = std::max(worst, std::fabs(num - g[i]));
            }
            std::printf("  %-28s %2d numbers of size %8.4f: relative difference %.5f, largest %.5f\n", name, n, std::sqrt(a2 / n), std::sqrt(d2 / std::max(a2, 1e-30)), worst); std::fflush(stdout);
        };
        for (int a = 0; a < KB; a++) test(("rows of area " + std::to_string(a)).c_str(), gR, a * S, (a + 1) * S, 0.004f, Rows, rows, 0);
        test("shared rows", gS, 0, S, 0.004f, Rows, rows, S); test("bias of the neurons", gB, 0, H, 0.002f, Bi, w[2], 0); const int from[4] = { 0, G1, G2, O };
        for (int q = 0; q < 3; q++) test(("output weights, group " + std::to_string(q + 1)).c_str(), gV, (size_t)from[q] * 2 * H, (size_t)from[q + 1] * 2 * H, 0.02f, V, w[3], 0);
        for (int q = 0; q < 3; q++) test(("output biases, group " + std::to_string(q + 1)).c_str(), gC, from[q], from[q + 1], 0.01f, C, w[4], 0);
        return 0;
    }

    const auto save = [&](const std::string& name)          // as saveFloat of train.cpp; a sudden end leaves the old file
    {
        for (int i = 0; i < 5; i++) get(W[i], w[i].data(), N[i] * 4);
        const std::string part = name + ".part"; FILE* g = std::fopen(part.c_str(), "wb"); const int h[4] = { 0x31544C46, H, KB, O }; bool ok = g && std::fwrite(h, 4, 4, g) == 4; for (int i = 0; i < 5; i++) ok = ok && std::fwrite(w[i].data(), 4, N[i], g) == N[i];
        if (g && std::fclose(g)) ok = false; if (!ok || !MoveFileExA(part.c_str(), name.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { std::printf("can't write %s\n", name.c_str()); std::fflush(stdout); }
    };
    const i64 batches = std::max<i64>(1, (i64)(epochs * (double)total / B)), show = std::max<i64>(1, batches / 12), last = most > 0 ? std::min(most, batches) : batches;
    std::printf("%d neurons, %d king areas, %lld batches of %d, k %.0f, lambda %.2f\n", H, KB, (long long)batches, B, k, lambda); std::printf("  0.0 epochs  check %.*f\n", digits, checkNow()); weigh(); std::fflush(stdout);
    const double t0 = now(); double least = 1e9, busy = now(); i64 since = 0;
    for (i64 b = 0; b < last;)
    {
        const i64 left = last - b; const Part p = next(left > total / parts / B - 1); const u64 n = (u64)p.n, m = std::min<u64>(B, n / 4); u64 a = 1; std::vector<u64> at(m);
        for (int tries = 0; tries < 100; tries++)               // the order: i * a + c. The positions of a batch have to lie evenly apart
        {
            a = (u64)((double)n * (0.3 + 0.4 * (double)(rng() % 1000003) / 1000003.0)) | 1; while (std::gcd(a, n) != 1) a += 2; a %= n;
            for (u64 i = 0; i < m; i++) at[i] = (u64)((unsigned __int128)i * a % n); std::sort(at.begin(), at.end()); u64 gap = at[0] + n - at[m - 1]; for (u64 i = 1; i < m; i++) gap = std::max(gap, at[i] - at[i - 1]);
            if (gap <= 4 * n / m) break;
        }
        const u64 c = rng() % n;
        for (i64 i = 0; i < (i64)(n / B) && b < last; i++)
        {
            forward(p.mem, (u64)(((unsigned __int128)((u64)i * B) * a + c) % n), a, n, true); backward(); b++; since++;
            const double part = (double)b / (double)batches, warm = std::min(1.0, b / 200.0), rate = lr * warm * (lrend + (1 - lrend) * 0.5 * (1 + std::cos(3.14159265 * part)));
            const float r = (float)(rate * std::sqrt(1 - std::pow(0.999, (double)b)) / (1 - std::pow(0.9, (double)b))), keep = (float)(1 - rate * decay);
            kr.args(w0, M1[0], M2[0], w1, M1[1], M2[1], Rows, GR, r, (float)(r * ownAreas), keep); kr.run({ S });
            ku.args(Bi, M1[2], M2[2], GB, (u32)N[2], (u32)(CH * KB), 0.0f, r, keep); ku.run({ N[2] }); ku.args(V, M1[3], M2[3], GV, (u32)N[3], (u32)CH, 1.98f, r, keep); ku.run({ N[3] }); kc.args(C, M1[4], M2[4], GC, r); kc.run({ O });
            if (b % 16 == 0) { check(clFinish(que), "step"); if (profile) for (Kernel* x : kernels) x->collect(); if (rest > 0) Sleep((DWORD)((now() - busy) * 1000 * rest / (1 - rest))); busy = now(); } else if (b % 4 == 0) clFlush(que);
            if (b % show == 0 || b == last)
            {
                get(lossSum, l.data(), (size_t)B * 4); double shown = 0; for (float x : l) shown += x; shown /= (double)since * B; since = 0; const u32 z = 0; check(clEnqueueFillBuffer(que, lossSum, &z, 4, 0, (size_t)B * 4, 0, nullptr, nullptr), "fill");
                const double checked = checkNow(), sec = now() - t0;
                std::printf("%5.1f epochs  training %.*f  check %.*f  rate %.6f  %.2f M/s  %.0f s\n", (double)b * B / (double)total, digits, shown, digits, checked, rate, (double)(b * B) / sec / 1e6, sec); std::fflush(stdout);
                if (!std::isfinite(checked)) stop("the numbers are out of bounds");
                save(out + ".flt"); if (checked < least) { least = checked; save(out + ".best.flt"); } busy = now();
            }
        }
    }
    if (loader.joinable()) loader.join();
    if (!resident) std::printf("waited %.1f s for parts\n", waited);
    if (profile) { double all = 0; for (Kernel* x : kernels) x->collect(), all += x->ms; for (Kernel* x : kernels) std::printf("  %-11s %7.3f ms per step  %4.1f%%\n", x->name.c_str(), x->ms / (double)last, 100 * x->ms / all); }
    std::printf("wrote %s.flt\n", out.c_str());
    return 0;
}
