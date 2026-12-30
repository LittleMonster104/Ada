"""Compare frozen four-paragraph sender policies independently of the predicted-length benchmark."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chain_groups import intervals
from sender_depth import ARMS, N, d, e, f, read
import bridge_timing as bt

DEV = '6b2f3431d480949219fbea5f3f524889697db3ac033c47c8676ead50143043f2'
PLAN = '9bf4755a5508bf9ffc330798629053b0ec3ecc703a6973855727f9915cd15480'
GROUPS = 'ce70d5b2154c9ed0f3358bb94d91ee2d49690dc00622d87703e34f914276115d'


def records():
    dev = read(HERE / 'depth_dev.json')
    grouped = read(HERE / 'chain_groups.json')
    original = read(HERE / 'bridge_routes.json')
    trial = read(HERE / 'depth_trial.json')
    d.require(d.digest(dev) == DEV and d.digest(grouped) == GROUPS and d.digest(original) == f.FROZEN, 'development data')
    d.require(d.digest(trial) == '7d6c55fc27d79013fc332b6831a6e220a803f01cc1903991da57cf806003bce9', 'trial drift')
    main = {r['uid']:r for r in original['rows'] if r['dataset']=='mus'}
    development = []
    for row, g in zip(dev['rows'], grouped, strict=True):
        uid = row['uid']
        d.require(uid == g['uid'], 'development order')
        if uid in main:
            old = main[uid]
            d.require(all(row['slates'][a] == old['slates'][a if a!='mean' else 'broadcast']
                          for a in ('bge','independent','first','mean','bridge')), 'Table 1 mismatch')
        else:
            development.append((row, set(dev['gold'][uid]), g['root_group']))
    plan, locked = trial['plan'], trial['predictions']
    d.require(d.digest(plan) == locked['plan'] == PLAN and plan['policy'] == dev['policy'] == f.FROZEN, 'trial plan')
    d.require(plan['order'] == [r['uid'] for r in locked['rows']] and len(set(plan['order'])) == 3*N, 'panel order')
    d.require(not set(plan['order']).intersection(dev['gold']), 'panel overlap')
    balanced = []
    for row in locked['rows']:
        uid = row['uid']
        size, roots = plan['strata'][uid]
        target = set(trial['gold'][uid])
        d.require(len(target) == len(roots) == size, 'target count')
        balanced.append((row,target,roots[0]))
    d.require(len(development) == 2161 and len(balanced) == 300, 'panel count')
    return {'Dev. remainder':development, 'Balanced':balanced}


def compare(panel):
    sizes = np.array([len(gold) for _,gold,_ in panel])
    groups = np.array([root for _,_,root in panel])
    hits = np.array([[len(gold.intersection(r['slates'][a])) for a in ARMS] for r,gold,_ in panel])
    coverage = (hits == sizes[:,None]).astype(float)
    recall = hits / sizes[:,None]
    out = {}
    for label, mask in [('2',sizes==2), ('3',sizes==3), ('4',sizes==4), ('3+4',sizes>=3), ('All',sizes>=2)]:
        group = np.unique(groups[mask],return_inverse=True)[1]
        n = int(mask.sum())
        result = out[label] = dict(n=n, groups=int(group.max()+1))
        for name, values in [('C',coverage[mask]), ('R',recall[mask])]:
            diff = values[:,[-1]] - values
            ci = intervals(diff,group)['ci']
            result[name] = {a:dict(mean=float(values[:,i].mean()), delta=float(diff[:,i].mean()),
                                   wins=int(sum(diff[:,i]>0)), losses=int(sum(diff[:,i]<0)), ci=ci[i])
                            for i,a in enumerate(ARMS)}
        result['neither'] = int(sum(mask & (coverage[:,-1]==1) & (coverage[:,2:4].sum(1)==0)))
    return out


def interaction(panel):
    roots = np.unique([g for _,_,g in panel], return_inverse=True)[1]
    totals = np.zeros((roots.max()+1,4))
    for (row,gold,_), group in zip(panel,roots,strict=True):
        s = row['slates']
        i = 0 if len(gold)>=3 else 2
        totals[group,i] += int(gold.issubset(s['bridge'])) - int(gold.issubset(s['first']))
        totals[group,i+1] += 1
    def difference(sums):
        return sums[...,0]/sums[...,1] - sums[...,2]/sums[...,3]
    rng = np.random.default_rng(d.SEED)
    samples = []
    for _ in range(100):
        draw = rng.integers(len(totals),size=(100,len(totals)))
        samples.extend(difference(totals[draw].sum(1)))
    return dict(delta=float(difference(totals.sum(0))),ci=np.quantile(samples,[.025,.975]).tolist())


def timing():
    run = read(HERE / 'bridge_timing.json')
    d.require(d.digest(run) == '5e97dd4a6d339f7f3eaba65edb7dd8534aef052b01be23732c362d928cd89bf1', 'benchmark drift')
    d.require(run['policy'] == f.FROZEN and len(run['rows']) == bt.N and run['arms'] == list(bt.ARMS), 'benchmark plan')
    old = [r for r in read(HERE / 'bridge_routes.json')['rows'] if r['dataset']=='mus']
    for row, ref in zip(run['rows'],old[:bt.N],strict=True):
        calls = row['calls']
        d.require(row['uid'] == ref['uid'] and all(row['ns'][a]>0 for a in bt.ARMS), 'timing rows')
        d.require(calls['bge']==0 and calls['bridge']==2*calls['first']==18 and calls['lazy'] in range(2,19,2), 'calls')
    results = {}
    for a in bt.ARMS:
        times = np.array([row['ns'][a] for row in run['rows']])/1e6
        results[a] = dict(median=float(np.median(times)), mean=float(np.mean(times)), p90=float(np.quantile(times,.9)),
                          calls=sum(r['calls'][a] for r in run['rows']),
                          drift=sum(r['slates'][a]!=o['slates']['bridge' if a=='lazy' else a] for r,o in zip(run['rows'],old)))
    results['changed'] = sum(r['slates']['lazy']!=r['slates']['bridge'] for r in run['rows'])
    return results


def render(report):
    lines = []
    for name in ('Dev. remainder','Balanced'):
        if lines:
            lines.append(r'\midrule')
        for key in ('2','3','4','3+4','All'):
            row = report[name][key]
            c = row['C']
            base = c['first']
            lo,hi = base['ci']
            sample = 'Dev.' if name=='Dev. remainder' else name
            cells = [sample if key=='2' else '',key,f"{row['n']:,}",*[f"{100*c[a]['mean']:.2f}" for a in ARMS],
                     f"{base['wins']}/{base['losses']}",f"${100*base['delta']:+.2f}\\;[{lo*100:.2f},{hi*100:.2f}]$"]
            lines.append(' & '.join(cells) + r' \\')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--summary', type=Path)
    args = cli.parse_args()
    panels = records()
    report = {k:compare(v) for k,v in panels.items()}
    report['interaction'] = {k:interaction(v) for k,v in panels.items()}
    report['timing'] = timing()
    if args.summary:
        e.save(args.summary,report)
    print(render(report),end='')
