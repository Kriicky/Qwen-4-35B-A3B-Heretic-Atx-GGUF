from common import *
T='/work/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf'; N='/work/out/model.gguf'
gt=load_gt(); A=gt.parse(T); B=gt.parse(N)
print('size equal',len(A['m'])==len(B['m']),'header+KV+table identical',A['m'][:A['data']]==B['m'][:B['data']], 'n tensors',len(A['ts']))
exp={gguf_name(k) for k in json.load(open(SEL))}
same=0; diff=[]
for ta,tb in zip(A['ts'],B['ts']):
    assert ta['name']==tb['name'] and ta['off']==tb['off'] and ta['type']==tb['type']
    a=A['m'][A['data']+ta['off']:A['data']+ta['off']+ta['size']]; b=B['m'][B['data']+tb['off']:B['data']+tb['off']+tb['size']]
    if a==b: same+=1
    else: diff.append(ta['name'])
print('byte-identical to template:',same,'| re-encoded (differ):',len(diff),'| differing == expected 44:',set(diff)==exp)
print('types of re-encoded:',{t['type'] for t in B['ts'] if t['name'] in set(diff)})
