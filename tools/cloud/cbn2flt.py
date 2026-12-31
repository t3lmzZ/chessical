# cbn2flt.py <net.cbn or net.cbn.xz> <out.flt>: a network of the engine becomes a start for tools/train.cpp (init=). The part shared by all king areas is
# their average; written back with "train convert=out.flt out=x" it gives the same .cbn again
import sys, lzma, struct, numpy as np
raw=(lzma.open if sys.argv[1].endswith('.xz') else open)(sys.argv[1],'rb').read(); magic,H,A,O=struct.unpack('<4i',raw[:16]); assert magic==0x324E4243,'not a CBN2 file'
at=32+64; n=A*768*H; rows=np.frombuffer(raw,'<i2',n,at).reshape(A,768,H).astype(np.float64)/255; at+=2*n
bias=np.frombuffer(raw,'<i2',H,at)/255; at+=2*H; out=np.frombuffer(raw,'<i2',O*2*H,at)/512; at+=4*O*H; ob=np.frombuffer(raw,'<i4',O,at)/(255.0*255.0*64.0)
shared=rows.mean(0).astype('<f4'); own=(rows-shared).astype('<f4')
with open(sys.argv[2],'wb') as f: f.write(struct.pack('<4i',0x31544C46,H,A,O)); [f.write(np.asarray(x).astype('<f4').tobytes()) for x in (shared,own,bias,out,ob)]
print('%d neurons, %d areas, %d rows of output weights'%(H,A,O))
