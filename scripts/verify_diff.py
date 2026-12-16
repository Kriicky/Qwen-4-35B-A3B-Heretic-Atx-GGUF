from common import *
gt=load_gt(); g=gt.parse(GG); G={t['name']:t for t in g['ts']}; gm=g['m']; gdata=g['data']
alld=[]; sel=[]; nsame=0; ntot=0; extra=[]
for sh in SHARDS:
    mv,mmv,bv=st_open(f'{SRC}/{sh}'); mr,mmr,br=st_open(f'{REF}/{sh}')
    assert set(mv)==set(mr), ('tensor set differs',sh)
    for k in sorted(mv):
        a,va=st_get(mv,mmv,bv,k); b,vb=st_get(mr,mmr,br,k)
        assert va['shape']==vb['shape'] and va['dtype']==vb['dtype'],(k,va,vb)
        ntot+=1
        if np.array_equal(a,b): nsame+=1
        else: alld.append((sh,k))
print(f'HF v3 vs HF stock c93e56b8: {ntot} tensors in 5 shards, {nsame} bit-identical, {len(alld)} differ')
exp=json.load(open(SEL))
dset={k for _,k in alld}
print('differing set == expected 44 set:', dset==set(exp), '| unexpected:', sorted(dset-set(exp)), '| expected-but-same:', sorted(set(exp)-dset))
# GGUF layout check
res=[]; ok_ref=0
for sh,k in sorted(alld,key=lambda x:(int(re.search(r'layers\.(\d+)',x[1]).group(1)),x[1])):
    gn=gguf_name(k); t=G[gn]
    mv,mmv,bv=st_open(f'{SRC}/{sh}'); mr,mmr,br=st_open(f'{REF}/{sh}')
    a,va=st_get(mv,mmv,bv,k); b,vb=st_get(mr,mmr,br,k)
    shape=va['shape']; assert va['dtype']=='BF16'
    gb=np.frombuffer(gm[gdata+t['off']:gdata+t['off']+t['size']],dtype=np.uint16).reshape(shape)
    sref=to_gguf_layout(b,shape,k); snew=to_gguf_layout(a,shape,k)
    eq=np.array_equal(sref,gb); ok_ref+=eq
    if not eq and 'out_proj' in k:  # control: untransformed
        eq2=np.array_equal(np.frombuffer(b.tobytes(),dtype=np.uint16).reshape(shape),gb)
    else: eq2=None
    f=lambda x:(x.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    d=f(snew)-f(sref); rel=np.linalg.norm(d)/np.linalg.norm(f(sref))
    res.append((k,gn,shape,eq,eq2,float(rel),float((snew!=sref).mean())))
print(f'stock HF -> transformed == stock GGUF BF16 bytes: {ok_ref}/{len(res)}')
for r in res: print('%-62s %-28s %s ref_eq=%s ctrl=%s relchg=%.4f frac_changed=%.3f'%r)
