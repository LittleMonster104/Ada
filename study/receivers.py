"""Change edge similarity only; use the same seed paragraphs and decision rule.
No internet: takes a local all-MiniLM-L6-v2 snapshot with tokenizer.json and onnx/model.onnx.
"""
import sys, json, time
from pathlib import Path
from statistics import mean
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel as d, experiment as e
from panel import require, digest, sha
FILES={'onnx/model.onnx':'6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452',
       'tokenizer.json':'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037'}


def strings(ix):
    for j in ix.rest:
        title,body=ix.item.docs[j]
        yield (title,body,e.sentences(body)[0],title+' '+body)


def encode(queries,model):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    for k,v in FILES.items():require(sha(model/k)==v,'weights or tokenizer drift')
    cfg=ort.SessionOptions();cfg.intra_op_num_threads=4;cfg.inter_op_num_threads=1
    session=ort.InferenceSession(str(model/'onnx/model.onnx'),cfg,providers=['CPUExecutionProvider'])
    tok=Tokenizer.from_file(str(model/'tokenizer.json'));tok.enable_truncation(max_length=256);tok.enable_padding()
    ordered=sorted(queries,key=lambda s:(len(s),s));vectors={};tokens=0;truncated=0
    for i in range(0,len(ordered),48):
        texts=ordered[i:i+48];batch=tok.encode_batch(texts)
        inp={k:np.array([getattr(z,v) for z in batch],np.int64) for k,v in
            [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
        mask=inp['attention_mask'][:,:,None];tokens+=int(mask.sum());truncated+=sum(bool(t.overflowing) for t in batch)
        h=session.run(['last_hidden_state'],inp)[0];vec=(h*mask).sum(1)/mask.sum(1)
        vec/=np.linalg.norm(vec,axis=1,keepdims=True);require(np.isfinite(vec).all() and vec.shape[1]==384,'embedding')
        vectors.update(zip(texts,vec))
    return vectors,dict(unique=len(ordered),tokens=tokens,truncated=truncated)


def get_edges(ix,vec=None):
    if vec is None:
        return np.array([[[ix.sim(e.words(s)-ix.q,field[j]) for j in ix.rest] for s in ix.local] for field in ix.fields])
    msgs=np.stack([vec[s] for s in ix.local]);fields=np.array([[vec[x] for x in row] for row in strings(ix)])
    return np.einsum('sd,jrd->rsj',msgs,fields)


def rank(ix,edges):
    base=np.array([ix.direct[j] for j in ix.rest]);slates={};features=[];scores=[]
    def choose(name,z):
        order=sorted(range(len(z)),key=lambda j:-z[j]);slates[name]=sorted(ix.first+[ix.rest[j] for j in order[:2]])
    choose('direct',base);choose('self',base+edges[range(4),range(4)].mean(0))
    choose('broadcast',base+edges.reshape(16,-1).mean(0))
    for i,pair in enumerate(e.PAIRS):
        h=edges[range(4),pair];z=base+h.mean(0);choose(f'p{i}',z);scores.append(z)
        strength=h.max(axis=1);peaks={int(v.argmax()) for v in h if v.max()>0}
        cover=mean(ix.mass((ix.q-e.words(ix.local[r])) & e.words(ix.local[s]))/max(ix.mass(ix.q),1e-12) for r,s in enumerate(pair))
        features.append([float(strength.mean()),float(strength.max()),len(peaks)/4,cover,float((strength>0).mean()),float(h.mean(0).max())])
    return dict(slates=slates,x=features),np.array(scores)


def margin(z,f,a):
    best=np.sort(z[f]);gap=float(best[-2]-best[-3]);delta=float(np.abs(z[a]-z[f]).max())
    return dict(gap=gap,delta=delta,certificate=bool(2*delta<gap))


def study(paths,model):
    start=time.monotonic();plan,views=d.allocate(paths);require(digest(plan)==e.PLAN,'wrong data')
    ix={k:e.Search(x) for k,x in views.items()};texts=set()
    for q in ix.values():
        texts.update(q.local)
        for row in strings(q):texts.update(row)
    vec,cost=encode(texts,model);cost['through_embedding_s']=time.monotonic()-start
    train=d.references(paths,plan['fit']);records={};policies={};decisions={};scores={}
    main=json.loads((HERE/'results.json').read_bytes());base={x['uid']:x for x in main['rows']}
    for mode,v in [('lexical',None),('dense',vec)]:
        rec={};z={};policies[mode]={};decisions[mode]={}
        for k,q in ix.items():
            rec[k],z[k]=rank(q,get_edges(q,v))
            if v is None:
                original=q.variants('sentence');require(all(original[j]==rec[k][j] for j in ('x',)) and all(original['slates'][j]==s for j,s in rec[k]['slates'].items()),'lexical drift')
        for n,ks in plan['fit'].items():
            policy=policies[mode][n]=e.fit({k:rec[k] for k in ks},train)
            if v is None:require(policy==main['policies'][n]['sentence'],'fit mismatch')
            for k in plan['eval'][n]:
                decisions[mode][k]=dict(fixed=policy['fixed'],adaptive=e.decide(rec[k]['x'],policy))
        records[mode]=rec;scores[mode]=z
    seal=digest([records,decisions,policies]);gold=d.references(paths,plan['eval']);rows=[]
    for phase,groups in plan.items():
        for name,ks in groups.items():
            for k in ks:
                q=ix[k];g=(gold if phase=='eval' else train)[k];msgs=[e.words(s)-q.q for s in q.local]
                row=dict(uid=digest(k),phase=phase,dataset=name,support=len(g.support),redundant=msgs[0]==msgs[1] and msgs[2]==msgs[3])
                for mode in records:
                    rec=records[mode][k];s=rec['slates'];u={j:e.hit(sl,g) for j,sl in s.items()};out=row[mode]=dict(recall=u,x=rec['x'])
                    if phase=='eval':
                        c=decisions[mode][k];f=c['fixed'];a=c['adaptive'];out.update(choices=c,changed=s[f'p{a}']!=s[f'p{f}'],**margin(scores[mode][k],f,a))
                        require(not out['certificate'] or not out['changed'],'invalid certificate')
                        if mode=='lexical':
                            old=base[row['uid']]['modes']['sentence'];require(all(old['recall'][j]==v for j,v in u.items()) and all(old['choices'][j]==v for j,v in c.items()),'eval drift')
                if phase=='fit':
                    row['compressed']={mode:[e.hit(q.variants(mode)['slates'][f'p{j}'],g) for j in range(3)] for mode in ['word','name']}
                rows.append(row)
    cost['wall_s']=time.monotonic()-start
    return dict(code=sha(__file__),files=FILES,plan=e.PLAN,policy=policies,seal=seal,rows=rows,cost=cost)

if __name__=='__main__':
    rep=study(dict(hot=sys.argv[1],mus=sys.argv[2]),Path(sys.argv[3]));e.save(Path(sys.argv[4]),rep);print(rep['cost'],rep['seal'])
