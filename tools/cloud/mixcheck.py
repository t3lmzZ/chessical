# which share of positions with alternatives teaches most in the same time? Two parts of each kind, a network from each (start n24), the index of it alone and averaged with the start
import subprocess, re, os
T='/tmp/claude-0/s/501271270088/scratchpad/'; games={'80':[],'45':[],'100':[]}
for l in open(T+'m/gen.log').read().split('\n')[-14:]:
    m=re.match(r'(\d\d:\d\d) (\d+) games, (\d+) positions \+ (\d+) branches',l)
    if m and m.group(1)>'12:40': r=int(m.group(4))/int(m.group(3)); games['45' if r<2.4 else '80' if r<3.5 else '100'].append(int(m.group(2)))
res={}
for k,g in games.items():
    f=T+'d/data/mix%s.gam'%k
    if len(g)<2 or not os.path.exists(f): continue
    b=open(f,'rb').read(); at=0
    for _ in range(sum(g[:2])):
        if at+8>len(b): break
        at+=8+4*(b[at]|b[at+1]<<8)+6*(b[at+4]|b[at+5]<<8)
    open(T+'t/dump/mixcut%s.gam'%k,'wb').write(b[:at])
    out=subprocess.run('T=./tr33_8_512 ./two8.sh n26_%s n24 dump/mixcut%s.gam apart=2 resolve=1 even=1 lr=0.0005 epochs=2.5 seed=9 | tail -2'%(k,k),shell=True,cwd=T+'t',capture_output=True,text=True).stdout
    x=[float(v) for v in re.findall(r'index ([+-][\d.]+)',out)]; res[k]=(sum(x),x,sum(g[:2]))
best=max(res,key=lambda k:res[k][0]) if res else '80'
s=open(T+'m/gen.conf').read(); s=re.sub(r'BRANCHES=.*','BRANCHES='+best,s); s=re.sub(r'NAME=.*','NAME=sib4',s); s=re.sub(r'NET=.*','NET=../nets/n24.cbn',s); open(T+'m/gen.conf','w').write(s)
print('; '.join('%s%%: alone %+.1f, averaged %+.1f (%d games)'%(k,v[1][0],v[1][1],v[2]) for k,v in res.items()),'-> goes on with',best)
