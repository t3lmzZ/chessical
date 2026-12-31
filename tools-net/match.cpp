// Matches between two UCI engines: pairs of games from the same opening with both colors.
//   match a=<exe> b=<exe> [neta=<file>] [netb=<file>] [opta="Name=Value;.."] [optb=..] go="depth 5" | tc=<seconds>+<increment> pairs=500 conc=4 book=<fens> first=0 hash=16
#include "engine_inc.h"
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <poll.h>
using namespace eng;
const char CHESSICAL_NETWORK[] = "";
using Clock = std::chrono::steady_clock;
static double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
static std::string arg(int argc, char** argv, const char* name, const char* def)
{
    const size_t n = std::strlen(name);
    for (int i = argc - 1; i > 0; i--) if (!std::strncmp(argv[i], name, n) && argv[i][n] == '=') return argv[i] + n + 1;      // the last one counts
    return def;
}
static std::mutex forkMutex;
struct Uci
{
    int in = -1, out = -1; pid_t pid = 0; std::string buf; bool dead = false;
    void start(const std::string& exe, const std::string& net)
    {
        std::lock_guard<std::mutex> lock(forkMutex);
        int a[2], b[2];
        if (pipe2(a, O_CLOEXEC) || pipe2(b, O_CLOEXEC)) { perror("pipe"); exit(1); }
        pid = fork();
        if (pid == 0)
        {
            dup2(a[0], 0); dup2(b[1], 1);
            if (!net.empty()) setenv("CHESSICAL_NET", net.c_str(), 1);
            execl(exe.c_str(), exe.c_str(), (char*)nullptr); _exit(127);
        }
        close(a[0]); close(b[1]); in = a[1]; out = b[0];
    }
    void send(const std::string& s) { std::string t = s + "\n"; if (write(in, t.data(), t.size()) != (ssize_t)t.size()) dead = true; }
    bool line(std::string& l, double timeout = 600)
    {
        while (true)
        {
            const size_t p = buf.find('\n');
            if (p != std::string::npos) { l = buf.substr(0, p); buf.erase(0, p + 1); return true; }
            pollfd f{ out, POLLIN, 0 };
            if (poll(&f, 1, (int)(timeout * 1000)) <= 0) return false;
            char t[8192]; const ssize_t n = read(out, t, sizeof t);
            if (n <= 0) { dead = true; return false; }
            buf.append(t, n);
        }
    }
    bool until(const char* word) { std::string l; while (line(l)) if (l.rfind(word, 0) == 0) return true; return false; }
    void quit() { if (pid) { send("quit"); int st; for (int i = 0; i < 100; i++) { if (waitpid(pid, &st, WNOHANG) == pid) return; usleep(10000); } kill(pid, SIGKILL); waitpid(pid, &st, 0); } }
};
struct Side { std::string exe, net, opt; };
static bool tooLittle(const Board& b) { return !(b.Pawns | b.Rooks | b.Queens) && std::popcount(b.Knights | b.Bishops) <= 1; }

int main(int argc, char** argv)
{
    initBitboards(); initZobrist();
    signal(SIGPIPE, SIG_IGN);
    Side side[2] = { { arg(argc, argv, "a", ""), arg(argc, argv, "neta", ""), arg(argc, argv, "opta", "") }, { arg(argc, argv, "b", ""), arg(argc, argv, "netb", ""), arg(argc, argv, "optb", "") } };
    const std::string goSide[2] = { arg(argc, argv, "goa", arg(argc, argv, "go", "").c_str()), arg(argc, argv, "gob", arg(argc, argv, "go", "").c_str()) }, tc = arg(argc, argv, "tc", ""), hash = arg(argc, argv, "hash", "16"), name = arg(argc, argv, "name", "match"), log = arg(argc, argv, "log", "");
    const int pairs = std::atoi(arg(argc, argv, "pairs", "100").c_str()), conc = std::atoi(arg(argc, argv, "conc", "4").c_str()), first = std::atoi(arg(argc, argv, "first", "0").c_str());
    double base = 0, inc = 0; if (!tc.empty()) { base = std::atof(tc.c_str()); const size_t p = tc.find('+'); if (p != std::string::npos) inc = std::atof(tc.c_str() + p + 1); }
    std::vector<std::string> book;
    if (FILE* f = std::fopen(arg(argc, argv, "book", "work/book.fen").c_str(), "r")) { char l[300]; while (std::fgets(l, sizeof l, f)) { l[std::strcspn(l, "\r\n")] = 0; if (*l) book.push_back(l); } std::fclose(f); }
    if (book.empty()) { std::printf("no openings\n"); return 1; }
    FILE* logFile = log.empty() ? nullptr : std::fopen(log.c_str(), "a");
    std::atomic<int> next{ 0 };
    std::mutex m; std::vector<std::array<int, 2>> done(pairs, { -9, -9 });      // result of side a: 1, 0, -1
    int forfeits[2] = {}, bad[2] = {}; double leftSum[2] = {}, usedMax[2] = {}; i64 plySum = 0, games = 0; double depthSum[2] = {}, timeSum[2] = {}; i64 depthN[2] = {}, timeN[2] = {};
    const double t0 = now();
    auto stats = [&](bool final)
    {
        int w = 0, d = 0, l = 0, n = 0; double sum = 0, sq = 0; int penta[5] = {};
        for (auto& p : done)
        {
            for (int r : p) if (r > -9) (r > 0 ? w : r < 0 ? l : d)++;
            if (p[0] > -9 && p[1] > -9) { const double x = (p[0] + p[1] + 2) / 4.0; sum += x; sq += x * x; n++; penta[p[0] + p[1] + 2]++; }
        }
        if (n < 2) return;
        const double mean = sum / n, sd = std::sqrt(std::max(1e-9, sq / n - mean * mean) / n);
        auto elo = [](double p) { p = std::clamp(p, 0.001, 0.999); return -400 * std::log10(1 / p - 1); };
        const int g = w + d + l;
        std::printf("%s%s: %d games +%d =%d -%d  %.1f%%  Elo %+.1f (%+.1f .. %+.1f)  pairs %d %d %d %d %d  plies %.0f  %.0f s", final ? "RESULT " : "", name.c_str(), g, w, d, l, 100 * mean, elo(mean), elo(mean - 1.96 * sd), elo(mean + 1.96 * sd),
                    penta[0], penta[1], penta[2], penta[3], penta[4], (double)plySum / std::max<i64>(1, games), now() - t0);
        if (base > 0) std::printf("  time losses %d %d  clock left at the end %.1f %.1f s  longest move %.2f %.2f s  mean depth %.2f %.2f", forfeits[0], forfeits[1], leftSum[0] / games, leftSum[1] / games, usedMax[0], usedMax[1], depthSum[0] / std::max<i64>(1, depthN[0]), depthSum[1] / std::max<i64>(1, depthN[1]));
        else std::printf("  ms/move %.3f %.3f", 1000 * timeSum[0] / std::max<i64>(1, timeN[0]), 1000 * timeSum[1] / std::max<i64>(1, timeN[1]));
        if (bad[0] || bad[1]) std::printf("  ILLEGAL MOVES OR CRASHES %d %d", bad[0], bad[1]);
        std::printf("\n"); std::fflush(stdout);
    };
    auto worker = [&]
    {
        Uci e[2];
        auto boot = [&](int s)
        {
            e[s] = Uci(); e[s].start(side[s].exe, side[s].net);
            e[s].send("uci"); if (!e[s].until("uciok")) { std::printf("%s does not answer\n", side[s].exe.c_str()); exit(1); }
            e[s].send("setoption name Hash value " + hash); e[s].send("setoption name Threads value 1");
            std::istringstream o(side[s].opt); std::string x;
            while (std::getline(o, x, ';')) { const size_t p = x.find('='); if (p != std::string::npos) e[s].send("setoption name " + x.substr(0, p) + " value " + x.substr(p + 1)); }
            e[s].send("isready"); e[s].until("readyok");
        };
        boot(0); boot(1);
        for (int g; (g = next.fetch_add(1)) < pairs * 2; )
        {
            const int pair = g / 2, whiteSide = g & 1;            // side a has white in the first game of a pair
            const std::string& fen = book[(first + pair) % book.size()];
            Board b, n; if (!boardFromFen(fen, b)) { std::printf("bad fen %s\n", fen.c_str()); exit(1); }
            std::vector<u64> keys{ b.ZobristHash }; int fifty = 0, res = 9; std::string moves;   // res: for white
            double clock[2] = { base, base }; int win = 0, lose = 0, even = 0, ply = 0; bool lost[2] = {}, wrong[2] = {};
            double used[2] = {}, dSum[2] = {}, tSum[2] = {}; int dN[2] = {}, tN[2] = {};
            for (int s = 0; s < 2; s++) { e[s].send("ucinewgame"); e[s].send("isready"); e[s].until("readyok"); }
            for (; res == 9; ply++)
            {
                Move list[256], buf[256]; MoveGen gen{ buf, 0 }; gen.collectAll(b); int c = 0;
                for (int i = 0; i < gen.next; i++) if (n.play(b, buf[i])) list[c++] = buf[i];
                const bool white = b.SideToMove == WHITE;
                if (!c) { res = b.isChecked(b.SideToMove) ? (white ? -1 : 1) : 0; break; }
                if (fifty >= 100 || std::count(keys.begin(), keys.end(), b.ZobristHash) >= 3 || tooLittle(b) || ply >= 400) { res = 0; break; }
                const int s = white ? whiteSide : whiteSide ^ 1;
                e[s].send("position fen " + fen + (moves.empty() ? "" : " moves" + moves));
                char cmd[200];
                if (base > 0)
                {
                    const double wt = white ? clock[s] : clock[s ^ 1], bt = white ? clock[s ^ 1] : clock[s];
                    std::snprintf(cmd, sizeof cmd, "go wtime %d btime %d winc %d binc %d", std::max(1, (int)(wt * 1000)), std::max(1, (int)(bt * 1000)), (int)(inc * 1000), (int)(inc * 1000));
                }
                else std::snprintf(cmd, sizeof cmd, "go %s", goSide[s].c_str());
                const double t = now();
                e[s].send(cmd);
                std::string l, best; int score = 0, depth = 0; bool have = false;
                while (e[s].line(l))
                {
                    if (l.rfind("bestmove ", 0) == 0) { best = l.substr(9, l.find(' ', 9) - 9); break; }
                    if (l.rfind("info depth ", 0) == 0)
                    {
                        const size_t p = l.find(" score ");
                        if (p != std::string::npos)
                        {
                            if (l.find(" lowerbound") == std::string::npos) depth = std::atoi(l.c_str() + 11);
                            if (l.compare(p + 7, 3, "cp ") == 0) score = std::atoi(l.c_str() + p + 10);
                            else score = std::atoi(l.c_str() + p + 12) > 0 ? 9000 : -9000;
                            have = true;
                        }
                    }
                }
                const double dt = now() - t; used[s] = std::max(used[s], dt); tSum[s] += dt; tN[s]++;
                if (base > 0)
                {
                    clock[s] -= dt;
                    if (clock[s] < 0) { lost[s] = true; res = white ? -1 : 1; break; }
                    clock[s] += inc; dSum[s] += depth; dN[s]++;
                }
                int k = -1; for (int i = 0; i < c; i++) if (moveName(list[i]) == best) k = i;
                if (k < 0) { wrong[s] = true; res = white ? -1 : 1; if (e[s].dead) boot(s); break; }
                (void)have;
                const int ws = white ? score : -score;
                win = ws >= 700 ? win + 1 : 0; lose = ws <= -700 ? lose + 1 : 0; even = std::abs(ws) <= 10 && ply >= 70 ? even + 1 : 0;
                n.play(b, list[k]); fifty = list[k].isQuiet() && (list[k].flags & P::TypeMask) != P::Pawn ? fifty + 1 : 0; b = n; if (!fifty) keys.clear(); keys.push_back(b.ZobristHash);
                moves += " " + best;
                if (win >= 6) res = 1; else if (lose >= 6) res = -1; else if (even >= 14) res = 0;
            }
            std::lock_guard<std::mutex> lock(m);
            done[pair][g & 1] = whiteSide == 0 ? res : -res;
            games++; plySum += ply;
            for (int s = 0; s < 2; s++) { forfeits[s] += lost[s]; bad[s] += wrong[s]; leftSum[s] += clock[s]; usedMax[s] = std::max(usedMax[s], used[s]); depthSum[s] += dSum[s]; depthN[s] += dN[s]; timeSum[s] += tSum[s]; timeN[s] += tN[s]; }
            if (logFile) { std::fprintf(logFile, "%d %d %d %s%s\n", first + pair, g & 1, whiteSide == 0 ? res : -res, fen.c_str(), moves.c_str()); std::fflush(logFile); }
            const int every = std::max(20, pairs / 4 * 2 / 2 * 2);
            if (games % every == 0 && games < pairs * 2) stats(false);
        }
        e[0].quit(); e[1].quit();
    };
    std::vector<std::thread> pool; for (int i = 0; i < conc; i++) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    stats(true);
    return 0;
}
