# network file of the trainer (.net) -> the text at the end of chessical.cpp (format: Ev::readNetwork)
import sys, struct, numpy as np
A="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-"
def read(path):
    b=open(path,'rb').read()
    head=struct.unpack('<8i',b[:32]); assert head[0]==0x32544E43 and head[7]==0
    H,limit,shift,act,kb,ob=head[1:7]
    p=32+64
    def take(n):
        nonlocal p
        a=np.frombuffer(b,dtype='<i2',count=n,offset=p); p+=2*n; return a
    mg=take(384); eg=take(384); W=take(kb*768*H).reshape(kb,768,H).astype(int); bias=take(H); out=take(ob*2*H).reshape(ob,2,H)
    o=struct.unpack('<%di'%ob,b[p:p+4*ob]); p+=4*ob
    att=None
    if p<len(b):        # "ATT2", features, least, most, units, numbers per row
        h=struct.unpack('<6i',b[p:p+24]); p+=24; assert h[0]==0x32545441 and h[5]==32,h
        rows=take(h[1]*32).reshape(h[1],32); ab=take(32); ao=take(ob*32).reshape(ob,32); att=(h,rows,ab,ao)
    assert p==len(b),(p,len(b))
    if kb==4: assert all(b[32+s]==(3 if s>=16 else 2 if s>=8 else 1 if s%4>=2 else 0) for s in range(64) if s%8<4)
    return H,limit,shift,mg,eg,W,bias,out,o,att
def row(bits,vals):
    z=[2*int(v) if v>=0 else -2*int(v)-1 for v in vals]
    best=None
    for k in range(16):
        n=0
        for x in z:
            q=x>>k; n+= q+1+k if q<20 else 44
        if best is None or n<best[0]: best=(n,k)
    k=best[1]; bits.append(format(k,'04b'))
    for x in z:
        q=x>>k
        if q<20: bits.append('1'*q+'0'+(format(x&((1<<k)-1),'0%db'%k) if k else ''))
        else: bits.append('1'*20+format(x,'024b'))
def text(path):
    H,limit,shift,mg,eg,W,bias,out,o,att=read(path)
    bits=[]
    row(bits,[H]); row(bits,mg); row(bits,eg)
    for a in range(len(W)):
        for r in (W[a] if a==0 else W[a]-W[a-1]): row(bits,r)
    row(bits,bias)
    for s in out: row(bits,s[0]); row(bits,s[1])
    for x in o: row(bits,[x])
    if att:
        for r in att[1]: row(bits,r)
        row(bits,att[2])
        for r in att[3]: row(bits,r)
    s=''.join(bits); s+='0'*(-len(s)%6)
    return ''.join(A[int(s[i:i+6],2)] for i in range(0,len(s),6)),(H,limit,shift,len(W),len(o))+((att[0][2:4]) if att else ())
if __name__=='__main__':
    t,info=text(sys.argv[1]); open(sys.argv[2],'w').write(t); print(sys.argv[1],info,len(t),'characters')
