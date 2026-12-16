from common import *
import hashlib
OUT='/work/heretic-v3-bf16-44.gguf'
gt=load_gt(); g=gt.parse(GG); G={t['name']:t for t in g['ts']}; gdata=g['data']
exp=json.load(open(SEL)); n=0
with open(OUT,'r+b') as f:
    for sh in SHARDS:
        mv,mmv,bv=st_open(f'{SRC}/{sh}')
        for k in sorted(mv):
            gn=gguf_name(k)
            if gn is None or k not in exp: continue
            a,va=st_get(mv,mmv,bv,k); t=G[gn]
            arr=to_gguf_layout(a,va['shape'],k); assert arr.nbytes==t['size'],(k,arr.nbytes,t['size'])
            f.seek(gdata+t['off']); f.write(arr.tobytes()); n+=1
print('wrote',n,'tensors')
