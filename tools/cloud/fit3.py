# which measures explain the matches? The rows of finished matches are kept in fit_rows.txt (names may be used again). fit3.py [a,b,Elo,half width ...] adds matches
import numpy as np, itertools, sys, os
sys.path.insert(0,'.'); import sibr
T='/tmp/claude-0/s/501271270088/scratchpad/t/'; K=163.0; sig=lambda x:1/(1+np.exp(-x/K))
def yard(n,y,games):
    a=np.fromfile(T+'dump/%s.%s'%(n,y),'<i2').reshape(-1,4); s=sig(a[:,1].astype(float)); t=np.where(a[:,2]>2,s,.85*s+.15*a[:,2]*.5); d=(sig(a[:,3].astype(float))-t)**2; return 1000*(d[a[:,0]==0].mean() if games else d.mean())
def all_(n):
    q,r=sibr.both(n); return np.array([q[0],r[0],q[2],r[2],yard(n,'y',True),yard(n,'y2',True),yard(n,'y3a',False)])
N=['siblings quiet','siblings all','common quiet','common all','old games','new games','search']
for x in sys.argv[1:]:
    a,b,e,h=x.split(','); d=all_(b)-all_(a); open('fit_rows.txt','a').write('%s %s %s %s %s\n'%(a,b,e,h,' '.join('%.3f'%v for v in d)))
R=[l.split() for l in open('fit_rows.txt') if l.strip()]; X=np.array([[float(v) for v in r[4:]] for r in R]); E=np.array([float(r[2]) for r in R]); W=1.96/np.array([float(r[3]) for r in R])
for r,x in zip(R,X): print('%-5s %-5s %+6.1f +-%.1f  '%(r[0],r[1],float(r[2]),float(r[3])),' '.join('%+.3f'%v for v in x))
for k in (1,2,3):
    res=[]
    for c in itertools.combinations(range(len(N)),k):
        A=X[:,c]*W[:,None]; w=np.linalg.lstsq(A,E*W,rcond=None)[0]; res.append((((A@w-E*W)**2).sum(),c,w))
    res.sort(key=lambda r:r[0])
    for chi,c,w in res[:7 if k==1 else 5]: print('misfit %.1f (of %d) '%(chi,len(R)),', '.join('%s %.0f'%(N[i],v) for i,v in zip(c,w)))
