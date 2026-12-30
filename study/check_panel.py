"""Reconstruct all retrieval decisions and diagnose bottlenecks. No LLM or cache required."""
import json, sys
from pathlib import Path
from collections import Counter
from statistics import mean
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as e
import panel as d
import controls


def verify(paths):
    main = json.loads((HERE/'results.json').read_bytes())
    plan, items = d.allocate(paths)
    d.require(d.digest(plan) == e.PLAN and len(items)==448, 'sample')
    used = set((HERE/'exclude.txt').read_text().splitlines())
    for name, path in paths.items():
        for uid, (item, roots) in d.rows(name, path):
            key = name+':'+uid
            if key in items:
                keys = d.identifiers(item, roots)
                d.require(not used.intersection(keys) and items[key]==item, 'overlap')
                used.update(keys)
    fit = d.references(paths, plan['fit'])
    out = {}; calls = {}; requests = {}
    for name, keys in plan['eval'].items():
        training = {k:e.Search(items[k]) for k in plan['fit'][name]}
        for mode in e.MODES:
            policy = e.fit({k:ix.variants(mode) for k,ix in training.items()}, fit)
            d.require(policy==main['policies'][name][mode], 'fit')
        indices = [e.Search(items[k]) for k in keys]
        variants = [{m:ix.variants(m) for m in e.MODES} for ix in indices]
        rows = [r for r in main['rows'] if r['dataset']==name]
        gold = d.references(paths, {name:keys})
        counts = Counter(); capacity=[]; sizes=Counter(); seeds=Counter()
        for i, (k, ix, rec, row) in enumerate(zip(keys,indices,variants,rows,strict=True)):
            g=gold[k]; sizes[len(g.support)]+=1
            d.require(row['uid']==d.digest(k) and row['i']==i, 'order')
            for mode,r in rec.items():
                model=main['policies'][name][mode]
                other=main['policies']['hot' if name=='mus' else 'mus'][mode]
                actions=dict(fixed=model['fixed'],adaptive=e.decide(r['x'],model),
                             shuffled=e.decide(variants[i-1][mode]['x'],model),transfer=e.decide(r['x'],other))
                scores={a:e.hit(s,g) for a,s in r['slates'].items()}
                sets=len({tuple(r['slates'][f'p{j}']) for j in range(3)})
                d.require(row['modes'][mode]==dict(choices=actions,recall=scores,sets=sets,bytes=r['bytes'],empty=r['empty']), 'retrieval')
            slates=rec['sentence']['slates']; c=row['modes']['sentence']['choices']
            for model,ans in row['answers'].items():
                for a,record in ans.items():
                    key=(model,k,tuple(slates[a])); num=record['call']
                    d.require(calls.setdefault(num,key)==key and requests.setdefault(key,num)==num,'reader cache')
            a,b=(set(slates['p'+str(c[t])]) for t in ('adaptive','fixed'))
            counts['switch']+=c['adaptive']!=c['fixed']
            counts['slate']+=a!=b
            counts['support_set']+=(a & g.support)!=(b & g.support)
            counts['recall']+=e.hit(a,g)!=e.hit(b,g)
            msgs=[e.words(s)-ix.q for s in ix.local]
            dup=msgs[0]==msgs[1] and msgs[2]==msgs[3]
            counts['both_duplicate']+=dup
            if dup:
                d.require(slates['p1']==slates['p2'], 'interchangeable messages')
            n=len(g.support.intersection(ix.first)); seeds[n]+=1
            capacity.append(min(1,(n+2)/len(g.support)))
        out[name]=dict(counts=dict(counts),support_size=dict(sizes),seed_hits=dict(seeds),
                       free_expansion=mean(capacity),full_possible=capacity.count(1))
    d.require(len(calls)==len(requests)==304,'distinct calls')
    d.require(controls.main(paths['hot'],paths['mus'])==json.loads((HERE/'controls.json').read_bytes()),'controls')
    return out


if __name__=='__main__':
    result=verify(dict(hot=sys.argv[1],mus=sys.argv[2]))
    if len(sys.argv)==4:e.save(Path(sys.argv[3]),result)
    print(d.encode(result))
