"""Post hoc fixed-count stability tests for uniform graph messages, without gold labels."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_search as s
from set_eval import align,read,d,e,ROUTES


def margins(scores,shifts,chosen,space,k):
    members=space.nodes[chosen].bool()
    ids=space.ranges[k-2]
    distance=k-members.float()@space.nodes[ids].T
    best=scores.gather(1,chosen[:,None])
    gaps=best-torch.stack([scores[:,ids].masked_fill(distance!=t,-torch.inf).amax(1) for t in range(1,k+1)],1)
    gains=shifts.masked_fill(members,-torch.inf).topk(k).values
    costs=shifts.masked_fill(~members,torch.inf).topk(k,largest=False).values
    bounds=(gains-costs).cumsum(1)
    return gaps,bounds


@torch.inference_mode()
def audit(args):
    plan=read(HERE/'set_plan.json')
    routes=read(HERE/'set_routes.json')
    slates=align(plan,routes)
    keys,data=s.sm.tensors(args.features,args.tokens,False)
    samples=list(s.sm.sf.items(args.dev,False))
    d.require([uid for uid,_ in samples]==keys==list(slates),'input order')
    d.require(routes['fit']==read(args.full/'fit.json') and routes['features']==read(args.tokens/'dev.json')['sha'],'fit')
    d.require(d.sha(args.chain)=='740ff1fcf39fa282d33374e24b5e9d2e21f8b8451f1a6685ef726f0054dfdc02','chain weights')
    space=s.Space()
    ext=s.cs.dev_advice(samples,args.cache)
    # Lock the archived count, so the text prior here cannot affect a ranking.
    v=s.compute(space,args.full,args.chain,data,ext,np.zeros((len(keys),3)))
    weights=plan['choice']['weights']
    scores=s.energy(v,weights).double()
    alt=s.energy(v,weights,'uniform').double()
    n=data[2]
    shifts=torch.zeros_like(data[0][...,0],dtype=torch.double)
    for seed in s.sm.SEEDS:
        net=s.sm.Joint().eval()
        net.load_state_dict(s.sm.load_file(args.full/f'{seed}.safetensors'))
        for start in range(0,len(keys),64):
            sl=slice(start,start+64)
            batch=[u[sl] for u in data]
            shifts[sl]+=(net(*batch,True)[0].double()-net(*batch)[0].double())/len(s.sm.SEEDS)
    shifts[torch.arange(20)>=n[:,None]]=-torch.inf
    a,b=[torch.tensor([space.lookup[tuple(row[arm])] for row in slates.values()]) for arm in ('set','uniform')]
    count=space.length[a]
    d.require(torch.equal(s.choose(s.top(scores,space),count),a) and torch.equal(s.choose(s.top(alt,space),count),b),'replay')
    rows=[None]*len(a)
    for k in (2,3,4):
        group=torch.where(count==k-2)[0]
        gaps,bounds=margins(scores[group],shifts[group],a[group],space,k)
        # Compare relative scores to remove the count bias; allow for float32 arithmetic.
        ids=space.ranges[k-2]
        residual=(alt[group][:,ids]-scores[group][:,ids])-shifts[group].masked_fill(~shifts[group].isfinite(),0)@space.nodes[ids].double().T
        residual[~scores[group][:,ids].isfinite()]=torch.nan
        for i,j in enumerate(group.tolist()):
            valid=residual[i].isfinite()
            spread=float(residual[i,valid].max()-residual[i,valid].min())
            rows[j]=dict(uid=keys[j],gap=gaps[i].tolist(),bound=bounds[i].tolist(),spread=spread)
            if (gaps[i]>bounds[i]+spread).all():
                d.require(a[j]==b[j],'false certificate')
    return dict(frozen=ROUTES,source=d.sha(__file__),rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('features','tokens','dev','full','chain','cache','out'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    result=audit(args)
    e.save(args.out,result)
    print('stability',d.digest(result))
