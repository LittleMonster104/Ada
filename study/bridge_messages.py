"""Cross-encode evidence conditioned on messages from the two strongest candidates."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import bridge_panel as bp
from bridge_panel import d, e, read

PLAN = '933f16f20c282e9b24b9e3f6e18691925ff53ef41b3bb980efdff3c00bfd5f06'


def links(ix, logits):
    rank = np.argsort(-np.asarray(logits),kind='stable').tolist()
    pairs = []
    for i in rank[:2]:
        residual = ix.bodies[i] - ix.q
        def link(j):
            title = ix.titles[j]-ix.q
            return (ix.sim(residual,title) + ix.sim(ix.titles[i]-ix.q,ix.bodies[j]-ix.q)
                    + ix.sim(residual,ix.bodies[j]-ix.q) + .25*ix.direct[j])
        others = [j for j in rank if i!=j]
        allowed = others[:5] + sorted(others[5:],key=link,reverse=True)[:4]
        pairs.extend((i,j) for j in allowed)
    return pairs


def messages(item, logits):
    ix = e.Search(item)
    texts = []
    for i,j in links(ix,logits):
        title,body = item.docs[i]
        s = max(e.sentences(body),key=lambda s: ix.sim(ix.q,e.words(s)))
        texts.append((item.question+' '+title+' '+s[:320], ' '.join(item.docs[j])))
    return texts


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('hot','mus','hd','md','checkpoint','scores','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--device',choices=['mps','cpu'],default='mps')
    a=cli.parse_args()
    plan,items,_=bp.allocate(dict(hot=a.hot,mus=a.mus),a.hd,a.md)
    d.require(d.digest(plan)==PLAN,'plan drift')
    a.output.mkdir(exist_ok=False)
    for stage,groups in [('train',('fit','tune','calibration')),('eval',('eval',))]:
        raw=read(a.scores/(stage+'.json'))
        d.require(raw['plan']==PLAN and raw['bge']==bp.BGE,'checkpoint drift')
        keys=[k for group in groups for ks in plan[group].values() for k in ks]
        pairs={k:messages(items[k],raw['scores'][d.digest(k)]) for k in keys}
        values=bp.encode(items,keys,a.checkpoint,a.checkpoint/'model.safetensors',True,a.device,pairs)
        e.save(a.output/(stage+'.json'),dict(plan=PLAN,source=d.digest(raw),device=a.device,scores=values))
        print(stage,d.digest(values),flush=True)
