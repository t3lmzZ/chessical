# puts a network into a source file: setnet.py <net file> <source> [<target>]
import sys
sys.path.insert(0,sys.path[0])
from nettext import text
t,info=text(sys.argv[1]); src=sys.argv[2]; dst=sys.argv[3] if len(sys.argv)>3 else src
s=open(src,encoding='utf-8').read()
i=s.index('extern const char CHESSICAL_NETWORK[] =\n')+len('extern const char CHESSICAL_NETWORK[] =\n')
j=s.rindex('#endif')
W=150
body='\n'.join('"'+t[k:k+W]+'"' for k in range(0,len(t),W))
open(dst,'w',encoding='utf-8').write(s[:i]+body+';\n'+s[j:])
print(info,len(t),'characters ->',dst)
