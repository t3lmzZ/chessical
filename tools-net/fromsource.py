# the network in chessical.cpp -> files for the tools: fromsource.py <source> <name>  (writes work/nets/<name>.net, .flt, .flt.att)
# Training can go on from the .flt: rounding to whole numbers costs nothing measurable
import sys, struct, re, numpy as np
src=open(sys.argv[1],encoding='utf-8').read(); name=sys.argv[2]
i=src.index('extern const char CHESSICAL_NETWORK[] =\n'); t=''.join(re.findall(r'"([^"]*)"',src[i:]))
num=lambda what: int(re.search(r'#define CHESSICAL_%s (\d+)'%what,src)[1])
H,LIMIT,KB,OB,LEAST,MOST=[num(x) for x in ('HIDDEN','LIMIT','AREAS','SETS','LEAST','MOST')]
A="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-"
val={c:format(k,'06b') for k,c in enumerate(A)}
bits=''.join([val[c] for c in t]); p=0
def row(n):
    global p
    k=int(bits[p:p+4],2); p+=4; out=[]
    for _ in range(n):
        q=0
        while q<20 and bits[p]=='1': q+=1; p+=1
        if q<20: p+=1; z=(q<<k)|(int(bits[p:p+k],2) if k else 0); p+=k
        else: z=int(bits[p:p+24],2); p+=24
        out.append(-(z>>1)-1 if z&1 else z>>1)
    return out
assert row(1)[0]==H
mg=row(384); eg=row(384); W=np.zeros((KB,768,H),int)
for a in range(KB):
    for f in range(768): W[a,f]=row(H)
    if a: W[a]+=W[a-1]
bias=row(H); V=[[row(H),row(H)] for _ in range(OB)]; ob=[row(1)[0] for _ in range(OB)]
COUNT=2270; R=[row(32) for _ in range(COUNT)]; ab=row(32); av=[row(32) for _ in range(OB)]
assert len(bits)-p<6 and '1' not in bits[p:], 'the text has another shape'
area=bytes((3 if s>=16 else 2 if s>=8 else 1 if s%8>=2 else 0) if KB>1 else 0 for s in range(64))
i16=lambda x: np.asarray(x,dtype='<i2').tobytes(); f32=lambda x: np.asarray(x,dtype='<f4').tobytes()
base='work/nets/'+name
with open(base+'.net','wb') as f:
    f.write(struct.pack('<8i',0x32544E43,H,LIMIT,14,1,KB,OB,0)+area+i16(mg)+i16(eg)+i16(W)+i16(bias)+i16(V)+struct.pack('<%di'%OB,*ob))
    f.write(struct.pack('<6i',0x32545441,COUNT,LEAST,MOST,16,32)+i16(R)+i16(ab)+i16(av))
w=W/255.0; S=w.mean(0); out=200*2**14/255.0**2
with open(base+'.flt','wb') as f:       # features shared by all king areas + what each area adds
    f.write(struct.pack('<4i',H,KB,OB,1|256)+f32(S)+(f32(w-S) if KB>1 else b'')+f32(np.array(bias)/255.0)+f32(np.array(V)/out)+f32(np.array(mg)/200.0)+f32(np.array(eg)/200.0)+f32(np.array(ob)/(200.0*2**14))+f32([0]*OB))
unit=np.array([200*16.0]*8+[255.0]*24); out2=np.array([1.0]*8+[out]*24)
with open(base+'.flt.att','wb') as f: f.write(f32(np.array(R)/unit)+f32(np.array(ab)/unit)+f32(np.array(av)/out2))
print(name,'neurons',H,'limits',LIMIT,LEAST,MOST)
