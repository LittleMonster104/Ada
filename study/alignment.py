"""Post-hoc decomposition: action frequencies versus question alignment."""
import json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from panel import SEED,require
from experiment import save


def compare(u,actions,fixed):
    u=np.array(u,float); actions=np.array(actions,int); n=len(u)
    require(u.shape==(n,3) and len(actions)==n,'shape')
    picked=u[np.arange(n),actions]
    def parts(rows):
        mixture=sum((actions[rows]==i).mean(axis=1)*u[rows,i].mean(axis=1) for i in range(3))
        return mixture,mixture-u[rows,fixed].mean(axis=1),picked[rows].mean(axis=1)-mixture
    m,f,v=parts(np.arange(n)[None,:]); rng=np.random.default_rng(SEED)
    draws=rng.choice(n,(10000,n),replace=True)
    interval=np.quantile(parts(draws)[2],[.025,.975])
    require(np.isclose((f+v)[0],(picked-u[:,fixed]).mean()),'accounting')
    return dict(mixture=float(m[0]),frequency=float(f[0]),alignment=float(v[0]),ci=interval.tolist())


def build(main,sender):
    results={}; lines=[]
    for label,data in [('Rule',main),('LLM',sender)]:
        for n,short in [('hot','H'),('mus','M')]:
            rows=[x for x in data['rows'] if x['dataset']==n]
            if label=='Rule':
                arr=[x['modes']['sentence'] for x in rows]
                scores=[x['recall'] for x in arr];choices=[x['choices'] for x in arr]
            else:scores=[x['scores'] for x in rows];choices=rows
            fixed,={x['fixed'] for x in choices}
            info=compare([[r['p'+str(i)] for i in range(3)] for r in scores],[c['adaptive'] for c in choices],fixed)
            key=short+' / '+label;results[key]=info
            vals=[key]+[f'{info[x]*100:.2f}' for x in ('mixture','frequency','alignment')]+['['+', '.join(f'{v*100:.2f}' for v in info['ci'])+']']
            lines.append(' & '.join(vals)+r' \\')
    return results,'\n'.join(lines)+'\n'


if __name__=='__main__':
    results,body=build(*(json.loads((HERE/name).read_bytes()) for name in ('results.json','sender_results.json')))
    print(body)
    if len(sys.argv)>1:
        root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
        with (root/'alignment.tex').open('x') as f:f.write(body)
        save(root/'alignment.json',results)
