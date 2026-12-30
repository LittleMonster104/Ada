"""Check the shortlists and compare verified coalitions on the frozen Tree panels."""
from itertools import combinations
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import span_eval as span
from span_eval import d,e,read

ARMS=('set','tree','rank','count','rerank','old_size','single','reverse','verify')
TREE={'plan':'52a849d022ded7d7fe88145a735c2249dbeab1ef1e09d5d3970d757ec9f6ae69',
      'routes':'0cfb54f2aa8a787faba9b887e904865aa3831066ad2f57f1aee54ba52a65cd62',
      'support':'c9c4656adb8528499b9afa85ae8b68afff9fa2ed65d55a6e29bc8c28462674ff',
      'answers':'55d7bd49667e50bf25a7156481601a8e30b5f442202759586a85cd99fa6592f5',
      'sample':'c05a56692589b7d3a6ce07ca3afbf6d75f7dcf5d2f7fd2eabd20424d7ee0438b'}
SETS=[list(c) for k in range(2,5) for c in combinations(range(20),k)]


def align(plan,routes):
    d.require(routes['plan']==d.digest(plan) and plan['tree']==TREE['plan'],'decision rule')
    base=read(HERE/'span_routes.json')
    d.require(d.digest(base)==TREE['routes'],'Tree baseline')
    for meta,stage in [(plan['calibration'],'pilot'),(routes['meta'],'full')]:
        d.require(meta['pool']['stage']==meta['train']['stage']==stage,'model split')
        d.require(meta['pool']['code']==d.sha(HERE/'verify_search.py') and meta['train']['code']==d.sha(HERE/'coalition_verify.py'),'verifier sources')
    slates={}
    for row,b in zip(routes['rows'],base['rows'],strict=True):
        uid=row['uid']
        d.require(uid==b['uid'] and row['n']==b['n'] and uid not in slates,'question alignment')
        pool=row['shortlist']
        d.require(len(pool)==3 and all(len(set(ids))==len(ids)==4 for ids in pool),'shortlist width')
        for k,ids in enumerate(pool,2):
            d.require(all(0<=j<len(SETS) and len(SETS[j])==k and SETS[j][-1]<b['n'] for j in ids),'shortlist bounds')
        p=row['sets']
        d.require(set(p)==set(ARMS) and all(p[k]==b['sets'][k] for k in ('set','tree','rank')),'baseline drift')
        for arm,seq in p.items():
            if arm=='set':
                continue
            d.require(2<=len(seq)<=4 and seq in [SETS[j] for j in pool[len(seq)-2]],'not shortlisted')
            if arm in ('tree','rank','count'):
                d.require(seq==SETS[pool[len(seq)-2][0]],'original ranking')
        winners={}
        for arm,k in [('rerank','tree'),('old_size','rank'),('verify','count')]:
            size=len(p[k])
            d.require(len(p[arm])==size and winners.setdefault(size,p[arm])==p[arm],'matched count')
        slates[uid]=p
    d.require(len(slates)==2417,'coverage')
    return slates


def panel(slates,tag,frozen):
    prior=read(HERE/f'span_{tag}.json')
    d.require(d.digest(prior)==TREE[tag],'reader panel')
    ids=[x['uid'] for x in prior['rows']]
    arms=ARMS if tag=='answers' else ('set','tree','verify')
    inputs={uid:{a:slates[uid][a] for a in arms} for uid in ids}
    policy=dict(panel=tag,predictions=frozen,prior=TREE[tag],readers=list(arms),questions=d.digest(ids),inputs=d.digest(inputs),
                models=e.MODELS,options=e.OPTIONS,endpoint='Mean paired answer F1, Verify minus Tree')
    return inputs,policy,prior['trace']


if __name__=='__main__':
    span.main(align,panel,ARMS)
