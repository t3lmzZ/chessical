// arena: games between two UCI engines, and tuning of the selective search's numbers. Windows and Linux.
// The rules come from chessical.cpp itself, so it needs no chess library.
//
//   g++ -std=c++20 -O2 -DNDEBUG -DCHESSICAL_DEV -pthread arena.cpp -o arena          (Windows: add -static)
//
//   arena match -A <engine> [-o Name=Value ...] -B <engine> [-o Name=Value ...] [-tc ms] [-inc ms] [-mt ms per move] [-nodes n]
//               [-n pairs] [-c games at once] [-seed n] [-sec limit] [-games file]
//       every opening (8 or 9 random moves, about equal) is played twice with colors reversed; the error margin comes from
//       the pairs. With -games the games and their scores are appended to a file as training data (format: selfplay.cpp)
//   arena spsa <engine> <file> <iterations> <seconds> <seed> <tc ms> <inc ms> <games at once> [rate, normally 0.002] [games file]
//       the file holds "iter <n>" and lines "<option> <value> <min> <max> <step>"; it is updated as the tuning goes on, so a run
//       can be stopped and continued. The engine has to be built with -DCHESSICAL_TUNE. tc 0: the increment is the number of
//       nodes per move, counted as in selfplay.cpp (the iteration that reaches them is finished)
#define main chessical_main
#define CHESSICAL_LEVEL 1
#include "../chessical.cpp"
#undef main
#include <random>
#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
using namespace arch_x86_64_v3_pext;

static std::mutex g_startMutex;     // (a child process inherits every handle that is open for it: start them one at a time)

struct Process
{
    std::string buffer;
#ifdef _WIN32
    HANDLE in = nullptr, out = nullptr;
    PROCESS_INFORMATION info{};
    bool start(const std::string& cmd)
    {
        std::lock_guard<std::mutex> lock(g_startMutex);
        SECURITY_ATTRIBUTES sa{ sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE };
        HANDLE childIn = nullptr, childOut = nullptr;
        if (!CreatePipe(&childIn, &in, &sa, 1 << 16) || !CreatePipe(&out, &childOut, &sa, 1 << 16)) return false;
        SetHandleInformation(in, HANDLE_FLAG_INHERIT, 0); SetHandleInformation(out, HANDLE_FLAG_INHERIT, 0);
        STARTUPINFOA si{}; si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = childIn; si.hStdOutput = childOut; si.hStdError = childOut;
        std::vector<char> line(cmd.begin(), cmd.end()); line.push_back(0);
        const bool ok = CreateProcessA(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &info);
        CloseHandle(childIn); CloseHandle(childOut);
        if (!ok) std::fprintf(stderr, "can't start %s (error %lu)\n", cmd.c_str(), GetLastError());
        return ok;
    }
    void send(std::string s) { s += "\n"; DWORD n; WriteFile(in, s.data(), (DWORD)s.size(), &n, nullptr); }
    bool fill(int) { char c[4096]; DWORD n = 0; if (!ReadFile(out, c, sizeof c, &n, nullptr) || n == 0) return false; buffer.append(c, n); return true; }   // (waits as long as it takes)
    void finish() { send("quit"); WaitForSingleObject(info.hProcess, 3000); TerminateProcess(info.hProcess, 0); CloseHandle(info.hProcess); CloseHandle(info.hThread); CloseHandle(in); CloseHandle(out); }
#else
    int in = -1, out = -1;
    pid_t pid = 0;
    bool start(const std::string& cmd)
    {
        std::lock_guard<std::mutex> lock(g_startMutex);
        int a[2], b[2];
        if (pipe2(a, O_CLOEXEC) || pipe2(b, O_CLOEXEC)) return false;
        pid = fork();
        if (!pid) { dup2(a[0], 0); dup2(b[1], 1); execl("/bin/sh", "sh", "-c", ("exec " + cmd).c_str(), nullptr); _exit(1); }
        close(a[0]); close(b[1]); in = a[1]; out = b[0];
        return pid > 0;
    }
    void send(std::string s) { s += "\n"; if (write(in, s.data(), s.size()) < 0) {} }
    bool fill(int ms) { pollfd f{ out, POLLIN, 0 }; if (::poll(&f, 1, ms) <= 0) return false; char c[4096]; const ssize_t n = read(out, c, sizeof c); if (n <= 0) return false; buffer.append(c, n); return true; }
    void finish() { send("quit"); waitpid(pid, nullptr, 0); close(in); close(out); }
#endif
    bool line(std::string& l, int ms = 30000)
    {
        while (true)
        {
            const size_t p = buffer.find('\n');
            if (p != std::string::npos) { l = buffer.substr(0, p); buffer.erase(0, p + 1); if (!l.empty() && l.back() == '\r') l.pop_back(); return true; }
            if (!fill(ms)) return false;
        }
    }
    bool wait(const char* word) { std::string l; while (line(l)) if (l.rfind(word, 0) == 0) return true; return false; }
};

static int tcMs = 2000, incMs = 20, moveMs = 0;
static i64 moveNodes = 0;
static std::atomic<int> failures[2];

static std::vector<Move> legalMoves(const Board& b)
{
    Move list[256]; MoveGen gen{ list, 0 }; gen.collectAll(b);
    std::vector<Move> r; Board next;
    for (int i = 0; i < gen.next; i++) if (next.play(b, list[i])) r.push_back(list[i]);
    return r;
}
static int staticEval(Board& b) { static thread_local Board::NetCache c; if (!c.valid) Board::clearCache(c); b.refreshNet(c); return b.signedScore(); }
static std::string randomOpening(u64 seed)
{
    std::mt19937_64 rng(seed);
    while (true)
    {
        Board b; boardFromFen(STARTING_POS_FEN, b);
        std::string s; bool ok = true;
        for (int i = 0, n = 8 + (int)(rng() % 2); i < n && ok; i++)
        {
            const auto list = legalMoves(b);
            if (list.empty()) { ok = false; break; }
            const Move m = list[rng() % list.size()];
            s += " " + moveName(m);
            Board x; x.play(b, m); b = x;
        }
        if (ok && !b.isChecked(b.SideToMove) && !legalMoves(b).empty() && std::abs(staticEval(b)) < 70) return s;
    }
}

struct Stats { double depth[2] = {}; i64 moves[2] = {}; };
struct Written { uint16_t move; int16_t score; };
static FILE* gamesFile = nullptr;
// 2: white wins, 1: draw, 0: black wins; + 4: the game ended by a failure
static int playMoves(Process& white, Process& black, const std::string& opening, bool whiteIsA, Stats& stats, std::vector<Written>& record)
{
    Board b; boardFromFen(STARTING_POS_FEN, b);
    std::vector<u64> seen{ b.ZobristHash };
    std::string moves; int half = 0;
    auto play = [&](const Move& m) { Board x; x.play(b, m); b = x; half = m.isQuiet() && (m.flags & P::TypeMask) != P::Pawn ? half + 1 : 0; seen.push_back(b.ZobristHash); moves += " " + moveName(m); };
    { std::istringstream ss(opening); std::string t; while (ss >> t) { const Move m = parseUciMove(b, t); record.push_back({ (uint16_t)TT::move16(m), 32767 }); play(m); } }
    double clock[2] = { (double)tcMs, (double)tcMs };
    for (Process* p : { &white, &black }) { p->send("ucinewgame"); p->send("isready"); p->wait("readyok"); }
    int won = 0, level = 0;
    std::string l;
    for (int ply = 0; ply < 600; ply++)
    {
        const auto list = legalMoves(b);
        const bool w = b.SideToMove == WHITE;
        if (list.empty()) return b.isChecked(b.SideToMove) ? (w ? 0 : 2) : 1;
        if (half >= 100 || std::count(seen.begin(), seen.end(), b.ZobristHash) >= 3) return 1;
        if (!(b.Pawns | b.Rooks | b.Queens) && std::popcount(b.Knights | b.Bishops) <= 1) return 1;
        Process& p = w ? white : black;
        const int side = w == whiteIsA ? 0 : 1;
        p.send("position startpos moves" + moves);
        char go[200];
        if (moveNodes) std::snprintf(go, sizeof go, "go nodes %lld", (long long)moveNodes);
        else if (moveMs) std::snprintf(go, sizeof go, "go movetime %d", moveMs);
        else std::snprintf(go, sizeof go, "go wtime %d btime %d winc %d binc %d", (int)clock[0], (int)clock[1], incMs, incMs);
        const auto t = std::chrono::steady_clock::now();
        p.send(go);
        int score = 0, depth = 0; Move m;
        while (p.line(l))
        {
            if (l.rfind("info", 0) == 0)
            {
                const size_t q = l.find(" score "), z = l.find(" depth ");
                if (q == std::string::npos || l.find("bound") != std::string::npos) continue;
                const auto v = split(l.substr(q));
                if (v.size() > 2) score = v[1] == "mate" ? (std::atoi(v[2].c_str()) > 0 ? 9000 : -9000) : std::atoi(v[2].c_str());
                if (z != std::string::npos) depth = std::atoi(l.c_str() + z + 7);
            }
            else if (l.rfind("bestmove", 0) == 0) { const auto v = split(l); if (v.size() > 1) m = parseUciMove(b, v[1]); break; }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        if (m.isNull() || std::find(list.begin(), list.end(), m) == list.end())
        {
            failures[side]++; std::fprintf(stderr, "no legal move from %c: '%s' after%s\n", 'A' + side, l.c_str(), moves.c_str());
            return w ? 4 : 6;
        }
        if (!moveMs && !moveNodes)
        {
            double& c = clock[w ? 0 : 1]; c -= ms;
            if (c < -50) { failures[side]++; std::fprintf(stderr, "%c lost on time (%.0f ms)\n", 'A' + side, c); return w ? 4 : 6; }
            c = std::max(c, 1.0) + incMs;
        }
        stats.depth[side] += depth; stats.moves[side]++;
        const int s = w ? score : -score;
        won = s >= 700 ? std::max(1, won + 1) : s <= -700 ? std::min(-1, won - 1) : 0;
        if (won >= 6) return 2;
        if (won <= -6) return 0;
        level = ply > 70 && std::abs(score) <= 8 ? level + 1 : 0;
        if (level >= 12) return 1;
        record.push_back({ (uint16_t)TT::move16(m), (int16_t)std::clamp(score, -9000, 9000) });
        play(m);
    }
    return 1;
}
static int playGame(Process& white, Process& black, const std::string& opening, bool whiteIsA, Stats& stats)
{
    std::vector<Written> record;
    const int random = (int)split(opening).size(), r = playMoves(white, black, opening, whiteIsA, stats, record);
    if (gamesFile && r < 4 && (int)record.size() > random + 4)
    {
        const u8 head[8] = { (u8)(record.size() & 255), (u8)(record.size() >> 8), (u8)r, (u8)random, 0, 0, 0, 0 };
        std::vector<u8> out(head, head + 8);
        out.insert(out.end(), (const u8*)record.data(), (const u8*)(record.data() + record.size()));
        std::fwrite(out.data(), 1, out.size(), gamesFile);       // (one call: whole games, whichever thread writes)
    }
    return r & 3;
}
static bool openGames(const std::string& name) { gamesFile = std::fopen(name.c_str(), "ab"); if (!gamesFile) std::fprintf(stderr, "can't write %s\n", name.c_str()); return gamesFile != nullptr; }

static double secondsSince(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
static double eloOf(double score) { score = std::clamp(score, 1e-4, 1 - 1e-4); return -400 * std::log10(1 / score - 1); }

static int match(const std::vector<std::string>& a)
{
    struct { std::string cmd; std::vector<std::string> options; } engine[2];
    int pairs = 100, atOnce = 4, k = 0; u64 seed = 1; double limit = 1e9;
    for (size_t i = 0; i + 1 < a.size(); i += 2)
    {
        const std::string& n = a[i], & v = a[i + 1];
        if (n == "-A" || n == "-B") { k = n == "-B"; engine[k].cmd = v; }
        else if (n == "-o") engine[k].options.push_back(v);
        else if (n == "-tc") tcMs = std::stoi(v); else if (n == "-inc") incMs = std::stoi(v); else if (n == "-mt") moveMs = std::stoi(v);
        else if (n == "-nodes") moveNodes = std::stoll(v); else if (n == "-n") pairs = std::stoi(v); else if (n == "-c") atOnce = std::stoi(v);
        else if (n == "-seed") seed = std::stoull(v); else if (n == "-sec") limit = std::stod(v);
        else if (n == "-games") { if (!openGames(v)) return 1; }
        else { std::fprintf(stderr, "unknown option %s\n", n.c_str()); return 1; }
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> next{ 0 }; std::mutex mu; int results[5] = {}, wins = 0, draws = 0, losses = 0; Stats total;
    std::vector<std::thread> threads;
    for (int t = 0; t < atOnce; t++) threads.emplace_back([&]
    {
        Process p[2];
        for (int e = 0; e < 2; e++)
        {
            if (!p[e].start(engine[e].cmd)) return;
            p[e].send("uci"); p[e].wait("uciok");
            p[e].send("setoption name Threads value 1"); p[e].send("setoption name Hash value 16"); p[e].send("setoption name Move Overhead value 1");
            for (const auto& o : engine[e].options) { const size_t q = o.find('='); p[e].send("setoption name " + o.substr(0, q) + " value " + o.substr(q + 1)); }
            p[e].send("isready"); p[e].wait("readyok");
        }
        while (true)
        {
            const int n = next++;
            if (n >= pairs || secondsSince(t0) > limit) break;
            const std::string opening = randomOpening(seed * 1000003 + n);
            Stats s;
            const int r1 = playGame(p[0], p[1], opening, true, s), r2 = 2 - playGame(p[1], p[0], opening, false, s);
            std::lock_guard<std::mutex> lock(mu);
            results[r1 + r2]++;
            for (int r : { r1, r2 }) { wins += r == 2; draws += r == 1; losses += r == 0; }
            for (int e = 0; e < 2; e++) { total.depth[e] += s.depth[e]; total.moves[e] += s.moves[e]; }
        }
        for (auto& q : p) q.finish();
    });
    for (auto& t : threads) t.join();
    int n = 0; double mean = 0, var = 0;
    for (int i = 0; i < 5; i++) { n += results[i]; mean += results[i] * i / 4.0; }
    if (!n) return 1;
    mean /= n;
    for (int i = 0; i < 5; i++) var += results[i] * (i / 4.0 - mean) * (i / 4.0 - mean);
    const double se = std::sqrt(var / n / n);
    std::printf("%d games +%d =%d -%d  %.1f%%  Elo %+.1f [%+.1f, %+.1f]  pairs %d %d %d %d %d  depth %.1f/%.1f  failures %d/%d  %.0f s\n", 2 * n, wins, draws, losses, 100 * mean,
                eloOf(mean), eloOf(mean - 1.96 * se), eloOf(mean + 1.96 * se), results[0], results[1], results[2], results[3], results[4],
                total.depth[0] / std::max<i64>(1, total.moves[0]), total.depth[1] / std::max<i64>(1, total.moves[1]), (int)failures[0], (int)failures[1], secondsSince(t0));
    return 0;
}

static int spsa(const std::vector<std::string>& a)
{
    struct Number { std::string name; double value, low, high, step; };
    if (a.size() < 8) return 1;
    const std::string cmd = a[0], file = a[1];
    const int iterations = std::stoi(a[2]), atOnce = std::stoi(a[7]); const double limit = std::stod(a[3]);
    tcMs = std::stoi(a[5]); incMs = std::stoi(a[6]); const double speed = a.size() > 8 ? std::stod(a[8]) : 0.002;
    if (tcMs == 0) moveNodes = incMs;
    if (a.size() > 9 && !openGames(a[9])) return 1;
    std::vector<Number> numbers; int k = 0;
    { FILE* f = std::fopen(file.c_str(), "r"); if (!f) return 1; char n[64]; double v, l, h, c; if (std::fscanf(f, "iter %d\n", &k) != 1) k = 0;
      while (std::fscanf(f, "%63s %lf %lf %lf %lf", n, &v, &l, &h, &c) == 5) numbers.push_back({ n, v, l, h, c }); std::fclose(f); }
    const auto t0 = std::chrono::steady_clock::now();
    std::mutex mu; std::mt19937_64 rng(std::stoull(a[4]) * 77 + (u64)k); i64 games = 0;
    auto save = [&] { FILE* f = std::fopen(file.c_str(), "w"); if (!f) return; std::fprintf(f, "iter %d\n", k); for (auto& n : numbers) std::fprintf(f, "%s %.4f %g %g %g\n", n.name.c_str(), n.value, n.low, n.high, n.step); std::fclose(f); };
    std::vector<std::thread> threads;
    for (int t = 0; t < atOnce; t++) threads.emplace_back([&]
    {
        Process p[2];
        for (auto& q : p) { if (!q.start(cmd)) return; q.send("setoption name Threads value 1"); q.send("setoption name Hash value 16"); q.send("setoption name Move Overhead value 1"); q.send("setoption name Search value Strong"); if (moveNodes) q.send("setoption name s_SoftNodes value 1"); q.send("isready"); q.wait("readyok"); }
        while (true)
        {
            std::vector<double> way(numbers.size()); double c, rate; std::string opening;
            {
                std::lock_guard<std::mutex> lock(mu);
                if (k >= iterations || secondsSince(t0) > limit) break;
                const double my = ++k;
                c = std::pow(iterations / my, 0.101); rate = speed * std::pow(iterations * 1.1 / (iterations * 0.1 + my), 0.602) / std::pow(iterations / my, 0.202);
                for (auto& w : way) w = rng() & 1 ? 1 : -1;
                for (int e = 0; e < 2; e++)
                    for (size_t i = 0; i < numbers.size(); i++)
                    {
                        const Number& n = numbers[i];
                        const double v = std::clamp(n.value + (e ? -1 : 1) * way[i] * c * n.step, n.low, n.high);
                        p[e].send("setoption name " + n.name + " value " + std::to_string((int)std::floor(v + std::uniform_real_distribution<double>(0, 1)(rng))));
                    }
                opening = randomOpening(rng());
            }
            Stats s;
            const int r = playGame(p[0], p[1], opening, true, s) - playGame(p[1], p[0], opening, false, s);      // -2 .. 2
            std::lock_guard<std::mutex> lock(mu);
            games += 2;
            for (size_t i = 0; i < numbers.size(); i++) numbers[i].value = std::clamp(numbers[i].value + rate * c * numbers[i].step * r * way[i], numbers[i].low, numbers[i].high);
            if (games % 200 == 0) save();
        }
        for (auto& q : p) q.finish();
    });
    for (auto& t : threads) t.join();
    save();
    std::printf("%lld games, iteration %d, failures %d, %.0f s\n", (long long)games, k, (int)failures[0] + (int)failures[1], secondsSince(t0));
    return 0;
}

int main(int argc, char** argv)
{
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif
    initBitboards(); initZobrist();
    if (!Ev::readNetwork(CHESSICAL_NETWORK)) return 1;
    Ev::init();
    const std::vector<std::string> args(argv + std::min(argc, 2), argv + argc);
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "match" || mode == "spsa")
    {
        const int r = mode == "match" ? match(args) : spsa(args);
        if (gamesFile) std::fclose(gamesFile);
        return r;
    }
    std::printf("arena match -A <engine> -B <engine> ... | arena spsa <engine> <file> <iterations> <seconds> <seed> <tc> <inc> <games at once>\n");
    return 1;
}
