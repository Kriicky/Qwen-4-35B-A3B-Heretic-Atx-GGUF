import json, struct, re, os, importlib.util, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
# working directory layout (edit to taste): v3-src = the 5 v3 shards, stock-ref = the same 5 shards of Qwen/Qwen4-35B-A3B@c93e56b8,
# qwen4-bf16.gguf = a BF16 GGUF conversion of the stock model
SRC='/work/v3-src'; REF='/work/stock-ref'
GG='/work/qwen4-bf16.gguf'
SEL=os.path.join(HERE,'..','specs','sel44.json')
SHARDS=['model-%05d-of-00033.safetensors'%n for n in (20,28,31,32,33)]
def load_gt():
    spec=importlib.util.spec_from_file_location('gguf_tab',os.path.join(HERE,'gguf_tab.py')); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def st_open(path):
    f=open(path,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); base=8+n; f.close()
    mm=np.memmap(path,dtype=np.uint8,mode='r')
    meta={k:v for k,v in h.items() if k!='__metadata__'}
    return meta,mm,base
def st_get(meta,mm,base,k):
    v=meta[k]; a,b=v['data_offsets']; return mm[base+a:base+b], v
HFRE=re.compile(r'^model\.language_model\.layers\.(\d+)\.(self_attn\.o_proj|linear_attn\.out_proj|mlp\.shared_expert\.down_proj)\.weight$')
GN={'self_attn.o_proj':'attn_output','linear_attn.out_proj':'ssm_out','mlp.shared_expert.down_proj':'ffn_down_shexp'}
def gguf_name(k):
    m=HFRE.match(k); return 'blk.%s.%s.weight'%(m.group(1),GN[m.group(2)]) if m else None
def to_gguf_layout(raw_u8, shape, k):
    """raw bf16 bytes (HF layout) -> bf16 bytes in GGUF layout (uint16 2D array)."""
    a=np.frombuffer(np.ascontiguousarray(raw_u8).tobytes(),dtype=np.uint16).reshape(shape)
    if 'linear_attn.out_proj' in k:  # converter _reorder_v_heads on dim 1: cols (k_heads=16, v_per_k=2, hd=128) -> (v_per_k, k_heads, hd)
        a=a.reshape(shape[0],16,2,128).transpose(0,2,1,3).reshape(shape)
    return np.ascontiguousarray(a)
