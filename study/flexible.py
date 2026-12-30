"""Select evidence with a support floor and a reader utility model fitted on prior panels."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_routes import read, readers
import experiment as e
import panel as d
import reader_panel as rp

PLAN = '773ba008c716d577501bcc7af7749bb0e566c38a2cf8d709145a32792c9e2a3f'
ARMS = ('original', 'hybrid', 'direct', 'no_pairs', 'flex')
FLOOR = 0.15


def slate_features(row, utility, slate):
    ix = row['weighted'][0]
    s = list(slate)
    x = row['x'][s]
    union = set().union(*(ix.docs[j] for j in s))
    overlap = [ix.sim(ix.docs[i] - ix.q, ix.docs[j] - ix.q) for i, j in combinations(s, 2)]
    links = sum(bool(ix.titles[i] - ix.q) and ix.titles[i] <= ix.docs[j] for i in s for j in s if i != j)
    return np.array([utility[s].sum(), np.min(utility[s]), ix.mass(ix.q & union) / max(ix.mass(ix.q), 1e-8),
                     max(overlap), np.mean(overlap), links, *x.mean(0)])


def calibrate(keys, data, predict, archived):
    design, targets, weights = [], [], []
    for k in keys:
        previous, result = archived[d.digest(k)]
        row = data[k]
        utility = predict(row['x'])
        d.require(np.allclose(utility, previous['utility'], atol=1e-8, rtol=0), 'support model drift')
        scores = {}
        for arm, slate in previous['slates'].items():
            f1 = np.mean([result['scores'][arm][m]['f1'] for m in e.MODELS])
            d.require(scores.setdefault(tuple(slate), f1) == f1, 'shared response mismatch')
        x = np.stack([slate_features(row, utility, s) for s in scores])
        y = np.array(list(scores.values()))
        design.append(x - x.mean(0))
        targets.append(y - y.mean())
        weights.extend([1 / len(scores)] * len(scores))
    x, y = np.vstack(design), np.concatenate(targets)
    w = np.asarray(weights)
    scale = np.maximum(np.sqrt(np.average(x*x, weights=w, axis=0)), .01)
    x = x / scale
    return np.linalg.solve((x.T*w) @ x + 32*np.eye(x.shape[1]), (x.T*w) @ y) / scale


def select(row, utility, beta, slates):
    unique = list(dict.fromkeys(tuple(s) for s in slates))
    best = max(sum(utility[list(s)]) for s in unique)
    feasible = [s for s in unique if sum(utility[list(s)]) >= best - FLOOR]
    def score(s):
        value = sum(utility[list(s)])
        return float(slate_features(row, utility, s) @ beta + .1*value), float(value)
    return list(max(feasible, key=score))


def freeze(paths, hotdev, dev):
    import hybrid as h
    plan, items, overlap = rp.allocate(paths, hotdev, dev)
    dense = read(HERE/'reader_dense.json')
    d.require(d.digest(plan) == PLAN == dense['plan'] and overlap == dense['overlap'], 'panel drift')
    prior = read(HERE/'hybrid_routes.json')
    responses = read(HERE/'hybrid_results.json')
    d.require(d.digest(prior) == responses['frozen'], 'wrong calibration records')
    archived = {p['uid']: (p, r) for p, r in zip(prior['rows'], responses['rows'], strict=True) if p['uid'] == r['uid']}
    scores = read(HERE/'hybrid_dense.json')['scores'] | dense['scores']
    gold = d.references(paths, plan['fit'])
    rows, params = [], {}
    for name, keys in plan['eval'].items():
        train, cal = plan['fit'][name], plan['calibration'][name]
        data = {k: h.features(items[k], scores[d.digest(k)]) for k in train + cal + keys}
        original = e.fit({k: e.Search(items[k]).variants('sentence') for k in train}, gold)
        linear = e.fit({k: h.linear_record(data[k]) for k in train}, gold)
        predict = h.support_model([data[k] for k in train], [gold[k] for k in train])
        beta = calibrate(cal, data, predict, archived)
        params[name] = beta.tolist()
        for i, k in enumerate(keys):
            row = data[k]
            utility = predict(row['x'])
            rec = e.Search(items[k]).variants('sentence')
            legacy = rec['slates']['p' + str(e.decide(rec['x'], original))]
            paired = h.graph.retrieve(row['weighted'], h.PAIR_LINKS)
            j = max(range(3), key=lambda a: (sum(utility[paired[a]]), a == linear['fixed'], -a))
            direct = h.top(utility)
            pool = [direct, row['hybrid'], row['dense'], row['bm25']]
            # Keep each pairing's two expansions but allow both seeds to be replaced.
            expansions = [sorted(set(s) - set(row['weighted'][0].first)) for s in paired]
            top6 = np.argsort(-utility, kind='stable')[:6].tolist()
            proposals = [legacy, *paired]
            for pair in expansions:
                proposals.extend(sorted(pair + list(two)) for two in combinations([a for a in top6 if a not in pair], 2))
            slates = dict(original=legacy, hybrid=paired[j], direct=direct,
                          no_pairs=select(row, utility, beta, pool), flex=select(row, utility, beta, pool+proposals))
            rows.append(dict(uid=d.digest(k), dataset=name, i=i, slates=slates, seeds=row['weighted'][0].first,
                             paired=paired, utility=utility.tolist(), candidates=len(items[k].docs)))
    return dict(plan=PLAN, floor=FLOOR, params=params, rows=rows, files={f: d.sha(HERE/f) for f in
                ('reader_panel.py','reader_dense.json','hybrid.py','hybrid_dense.json','hybrid_routes.json','hybrid_results.json')})


def evaluate(paths, hotdev, dev, cache, live):
    plan, items, overlaps = rp.allocate(paths, hotdev, dev)
    frozen = read(HERE/'flex_routes.json')
    d.require(d.digest(plan) == PLAN == frozen['plan'], 'selection drift')
    keys = sum(plan['eval'].values(), [])
    slates = {}
    for k, p in zip(keys, frozen['rows'], strict=True):
        d.require(p['uid'] == d.digest(k) and k == plan['eval'][p['dataset']][p['i']], 'row drift')
        d.require(all(len(s) == 4 and sorted(set(s)) == s and 0 <= s[0] <= s[-1] < len(items[k].docs)
                      for s in p['slates'].values()), 'paragraph budget')
        slates[p['uid']] = p['slates']
    replies, trace = readers(plan, items, slates, cache, live, None, ARMS)
    hot = dict(rp.hot_rows(hotdev, True))
    mus = rp.h.validation.dev_labels(dev, [k.split(':',1)[1] for k in plan['eval']['mus']])
    rows = []
    for k, p in zip(keys, frozen['rows'], strict=True):
        uid, name = p['uid'], p['dataset']
        gold = (hot if name == 'hot' else mus)[k.split(':',1)[1]]
        repeated = {j for j, (_, body) in enumerate(items[k].docs) if d.digest(['b',d.norm(body)]) in overlaps[uid]}
        scores = {}
        for arm in ARMS:
            s = scores[arm] = dict(recall=e.hit(slates[uid][arm], gold))
            if p['i'] < d.N_READ:
                for m in e.MODELS:
                    answer, meta = replies[uid,m,arm]
                    em, f1 = e.grade(name, answer, gold.refs)
                    s[m] = dict(meta, em=em, f1=f1)
        rows.append(dict(uid=uid, dataset=name, i=p['i'], scores=scores, repeated_support=bool(gold.support & repeated)))
    return dict(frozen=d.digest(frozen), rows=rows, trace=trace, models=e.MODELS, options=e.OPTIONS)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['freeze','evaluate'])
    for name in ('hot','mus','hotdev','dev','out'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--live', action='store_true')
    a = cli.parse_args()
    paths = dict(hot=a.hot, mus=a.mus)
    if a.stage == 'freeze':
        result = freeze(paths,a.hotdev,a.dev)
    else:
        d.require(a.cache is not None, 'missing --cache')
        result = evaluate(paths,a.hotdev,a.dev,a.cache,a.live)
    e.save(a.out,result)
    print(a.stage, d.digest(result))
