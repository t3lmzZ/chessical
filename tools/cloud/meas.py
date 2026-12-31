# meas.py <name> ...: what predicts matches: error among siblings (positions after different moves of one position), what choosing by the network loses, error on the old and new games and on
# positions of the search. Index: 34 * siblings + 24 * old games + 31 * new games (fitted to 11 matches, 29 December) (one unit is about one Elo; difference to the first one)
import numpy as np, sys, subprocess, os
K=163.0; sig=lambda x:1/(1+np.exp(-x/K)); T='/tmp/claude-0/s/501271270088/scratchpad/t/'; F='/tmp/claude-0/s/501271270088/scratchpad/feat/'
def sib(n):
    f=F+'sib_%s.f32'%n; c=T+n+'.cbn'
    if not os.path.exists(f) or os.path.getmtime(f)<os.path.getmtime(c): subprocess.run([F+os.environ.get('SIB','sib'),f,F+'../d/data/sib.gam'],env=dict(os.environ,CHESSICAL_STRONG_NET=c),stdout=subprocess.DEVNULL)
    A=np.fromfile(f,'<f4').reshape(-1,4); g=A[:,0].astype(int); y=sig(A[:,1]); e=sig(A[:,2]); c=np.bincount(g); ok=c[g]>=3; g,y,e=g[ok],y[ok],e[ok]; g=np.unique(g,return_inverse=True)[1]; c=np.bincount(g)
    my=np.bincount(g,y)/c; me=np.bincount(g,e)/c; rel=((e-me[g])-(y-my[g]))**2; o=np.lexsort((-e,g)); first=np.r_[True,g[o][1:]!=g[o][:-1]]; pick=y[o][first]; top=np.full(len(c),-1.0); np.maximum.at(top,g,y)
    return 1000*rel.sum()/(len(g)-len(c)), 1000*(top-pick).mean()
def yard(n,y,games):
    a=np.fromfile(T+'dump/%s.%s'%(n,y),'<i2').reshape(-1,4); s=sig(a[:,1].astype(float)); t=np.where(a[:,2]>2,s,.85*s+.15*a[:,2]*.5); d=(sig(a[:,3].astype(float))-t)**2; return 1000*(d[a[:,0]==0].mean() if games else d.mean())
base=None
for n in sys.argv[1:]:
    s,ch=sib(n); o,w,t=yard(n,'y',True),yard(n,'y2',True),yard(n,'y3a',False); i=34*s+24*o+31*w
    if base is None: base=i
    print('%-10s siblings %.3f choice %.2f old %.3f new %.3f search %.3f index %+.1f'%(n,s,ch,o,w,t,-(i-base)))
