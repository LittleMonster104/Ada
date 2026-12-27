"""Secondary retrieval-only controls. No reader calls; not implementations of ReSo or AgentPrune."""
import sys,re
from itertools import combinations
from pathlib import Path
from statistics import mean
from math import log

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from experiment import Search,PLAN,PAIRS,hit,words,save
from panel import allocate,digest,require,references,sha


def controls(ix):
    # A lexical Okapi control, over this question's candidates only.
    from collections import Counter
    docs=[Counter(w for w in re.findall(r'\w+',(' '.join(d)).casefold()) if words(w)) for d in ix.item.docs]
    lengths=[sum(d.values()) for d in docs]
    avg=mean(lengths) or 1
    n=len(docs)
    df=Counter(w for d in docs for w in d.keys())
    def score(j):
        d=docs[j]
        return sum(log(1+(n-df[w]+.5)/(df[w]+.5))*d[w]*2.2/(d[w]+1.2*(.25+.75*lengths[j]/avg)) for w in sorted(ix.q))
    slates={'bm25':sorted(sorted(range(n),key=lambda j:-score(j))[:4])}
    msgs=[words(s)-ix.q for s in ix.local]
    base=ix.direct
    # Objective for one edge is the highest similarity to a remaining document.
    edge={(r,s):{j:ix.sim(msgs[s],ix.fields[r][j]) for j in ix.rest} for r in range(4) for s in range(4)}
    def slate(edges):
        def rank(j):
            return -(base[j]+mean(edge[e][j] for e in edges))
        return sorted(ix.first+sorted(ix.rest,key=rank)[:2])
    choose=lambda r:max((s for s in range(4) if s!=r),key=lambda s:max(edge[r,s].values()))
    slates['greedy']=slate([(r,choose(r)) for r in range(4)])
    for width in range(1,5):
        for ss in combinations(range(4),width):
            name='sub'+''.join(map(str,ss))
            slates[name]=slate([(r,s) for r in range(4) for s in ss])
    # Sum-of-edges upper-envelope heuristic, no query labels or training.
    p=max(PAIRS,key=lambda pair:sum(max(edge[r,s].values()) for r,s in enumerate(pair)))
    slates['greedy_pair']=slate(list(enumerate(p)))
    return slates


def main(hot,mus):
    paths=dict(hot=hot,mus=mus)
    plan,views=allocate(paths);require(digest(plan)==PLAN,'panel mismatch')
    train=references(paths,plan['fit']);frozen={};pred={}
    for name in ('hot','mus'):
        slates={k:controls(Search(views[k])) for k in plan['fit'][name]}
        actions=[a for a in next(iter(slates.values())) if a.startswith('sub')]
        values={a:mean(hit(s[a],train[k]) for k,s in slates.items()) for a in actions}
        frozen[name]=max(actions,key=values.get)
        for k in plan['eval'][name]:
            table=controls(Search(views[k]))
            pred[k]={a:table[a] for a in ('bm25','greedy','greedy_pair','sub0123')}
            pred[k]['subset']=table[frozen[name]]
    seal=digest([pred,frozen]);gold=references(paths,plan['eval'])
    out=[]
    for name,ks in plan['eval'].items():
        for k in ks:
            out.append(dict(uid=digest(k),scores={a:hit(s,gold[k]) for a,s in pred[k].items()}))
    return dict(plan=PLAN,frozen=frozen,seal=seal,code=sha(__file__),rows=out)


if __name__=='__main__':
    result=main(*sys.argv[1:3]);save(Path(sys.argv[3]),result);print(result['frozen'])
