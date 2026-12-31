# odd situations for the safety net: does the engine always answer, in time, with a legal move?
import subprocess, sys, time, random
eng=sys.argv[1]; threads=sys.argv[2]; bad=0
p=subprocess.Popen([eng]+sys.argv[3:],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
def send(*c):
    for x in c: p.stdin.write(x+'\n')
def answer(limit):
    t=time.time(); last=''
    for l in p.stdout:
        if ' score ' in l: last=l.strip()
        if l.startswith('bestmove'): return l.split()[1],time.time()-t,last
    print('ENGINE GONE'); sys.exit(1)
send('setoption name Threads value '+threads,'setoption name Search value Strong','setoption name Hash value 16','isready')
odd={'mated':'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3','stalemate':'7k/5Q2/6K1/8/8/8/8/8 b - - 0 1','one move':'7k/8/8/8/8/8/6q1/7K w - - 0 1','fifty moves':'8/8/8/3k4/8/3K4/3R4/8 w - - 97 90','fifty over':'8/8/8/3k4/8/3K4/3R4/8 w - - 100 90','mate at move 100':'7k/8/5K2/8/8/8/8/6R1 w - - 98 90','bare kings':'8/8/3k4/8/8/3K4/8/8 w - - 0 1','promotion':'8/P7/8/8/8/k7/8/K7 w - - 0 1','en passant':'8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1'}
for n,f in odd.items():
    for g in ('depth 9','movetime 100','wtime 300 btime 300','mate 3'):
        send('position fen '+f,'go '+g); m,t,l=answer(5); lim=5 if g[0] in 'dm' and 'time' not in g else .35
        print('%-17s %-20s %-6s %.2f s  %s'%(n,g,m,t,' '.join(l.split()[1:7]))) if t>lim or g=='depth 9' else None; bad+=t>lim
send('position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8','go depth 8'); print('repetition',answer(9)[::2])
for k in range(6):
    send('position startpos moves e2e4 e7e5','go infinite'); time.sleep(random.random()*.7); t=time.time(); send('stop'); m,_,l=answer(1); bad+=time.time()-t>.2; print('stop after %.3f s: %s %s'%(time.time()-t,m,' '.join(l.split()[1:6])))
for clock in (20,50,200):
    send('position startpos moves e2e4 c7c5 g1f3 d7d6','go wtime %d btime %d'%(clock,clock)); m,t,_=answer(1); print('clock %d ms: %s in %.0f ms'%(clock,m,1000*t)); bad+=1000*t>clock
send('position startpos','go infinite'); time.sleep(.3); send('quit'); p.wait(5); print('exit',p.returncode,' problems:',bad)
