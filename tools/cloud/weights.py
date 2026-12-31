# the best weights of several teachers, by the index 34 * neighbours + 24 * old games + 31 * new games
import numpy as np, sys
K=163.0; sig=lambda x:1/(1+np.exp(-x/K)); T='../t/dump/'
names=sys.argv[1:]
A=np.fromfile('sib_%s.f32'%names[0],'<f4').reshape(-1,4); g=np.unique(A[:,0],return_inverse=True)[1]; c=np.bincount(g); ok=c[g]>=3; g=np.unique(g[ok],return_inverse=True)[1]; c=np.bincount(g); ys=sig(A[ok,1]); ms=(np.bincount(g,ys)/c)[g]
S=np.array([np.fromfile('sib_%s.f32'%n,'<f4').reshape(-1,4)[ok,2] for n in names],float)
D={}
for y in ('y','y2'):
    a=np.fromfile(T+'%s.%s'%(names[0],y),'<i2').reshape(-1,4); m=a[:,0]==0; s=sig(a[m,1].astype(float)); t=np.where(a[m,2]>2,s,.85*s+.15*a[m,2]*.5); D[y]=(t,np.array([np.fromfile(T+'%s.%s'%(n,y),'<i2').reshape(-1,4)[m,3] for n in names],float))
def parts(w):
    e=sig(w@S); sib=1000*(((e-(np.bincount(g,e)/c)[g])-(ys-ms))**2).sum()/(len(g)-len(c)); return [sib]+[1000*((sig(w@D[y][1])-D[y][0])**2).mean() for y in ('y','y2')]
def index(w): p=parts(w); return 34*p[0]+24*p[1]+31*p[2]
def show(t,w): p=parts(w); print('%-26s neighbours %.3f old %.3f new %.3f  index %.1f   '%(t,p[0],p[1],p[2],index(w)),' '.join('%s %.2f'%(n,x) for n,x in zip(names,w) if abs(x)>.004))
n=len(names); w=np.full(n,1/n); show('equal',w)
for i,nm in enumerate(names): show(nm,np.eye(n)[i])
step=.08; best=index(w)
while step>.004:
    moved=False
    for i in range(n):
        for d in (step,-step):
            v=w.copy(); v[i]=max(0,v[i]+d); x=index(v)
            if x<best-1e-3: w,best,moved=v,x,True
    if not moved: step/=2
show('best weights',w); print('sum of the weights %.3f'%w.sum())
