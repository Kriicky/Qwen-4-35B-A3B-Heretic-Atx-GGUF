from common import *
gt=load_gt(); A=gt.parse(GG); B=gt.parse('/work/heretic-v3-bf16-44.gguf')
assert A['data']==B['data'] and len(A['m'])==len(B['m'])
diff=[]
for ta,tb in zip(A['ts'],B['ts']):
    assert ta['name']==tb['name'] and ta['off']==tb['off']
    a=A['m'][A['data']+ta['off']:A['data']+ta['off']+ta['size']]; b=B['m'][B['data']+tb['off']:B['data']+tb['off']+tb['size']]
    if a!=b: diff.append(ta['name'])
print('tensors differing from stock BF16 GGUF:',len(diff))
exp={gguf_name(k) for k in json.load(open(SEL))}
print('== expected 44:',set(diff)==exp, 'header+table identical:', A['m'][:A['data']]==B['m'][:B['data']])
