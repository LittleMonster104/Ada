"""Freeze all hybrid and matched control rankings before opening holdout references."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as e
import graph_controls as graph
import hybrid_panel
import panel as d
from controls import controls

PLAN = '8cf4ba526f536cefed1c36632ff089cb3085a0feca44d19bfb38548982a8a7d7'
PAIR_LINKS = [[graph.EDGES.index(edge) for edge in enumerate(p)] for p in e.PAIRS]
ARMS = ('original', 'bm25', 'dense', 'hybrid', *graph.ARMS, 'fixed', 'linear', 'equal', 'enhanced', 'unrestricted')


def lexical(ix):
    docs = [Counter(w for w in re.findall(r'\w+', (' '.join(doc)).casefold()) if e.words(w))
            for doc in ix.item.docs]
    n = len(docs)
    lengths = [sum(doc.values()) for doc in docs]
    avg = np.mean(lengths) or 1
    df = Counter(w for doc in docs for w in doc)
    return np.array([sum(e.log(1 + (n - df[w] + .5) / (df[w] + .5)) * doc[w] * 2.2 /
                         (doc[w] + 1.2 * (.25 + .75 * size / avg)) for w in sorted(ix.q))
                     for doc, size in zip(docs, lengths)])


def standard(x):
    return (x - x.mean()) / max(x.std(), 1e-8)


def top(scores):
    return sorted(np.argsort(-np.asarray(scores), kind='stable')[:4].tolist())


def features(item, dense):
    ix = e.Search(item)
    bm = lexical(ix)
    dense = np.asarray(dense)
    d.require(dense.shape == bm.shape and np.isfinite(dense).all(), 'dense score drift')
    d.require(top(bm) == controls(ix)['bm25'], 'BM25 drift')
    zd, zb = standard(dense), standard(bm)
    base = .8 * zd + .2 * zb
    ix.order = np.argsort(-base, kind='stable').tolist()
    ix.first, ix.rest = ix.order[:2], ix.order[2:]
    ix.local = []
    for j in ix.first:
        ss = e.sentences(item.docs[j][1])
        ix.local.extend([ss[0], max(ss, key=lambda s: ix.sim(ix.q, e.words(s)))])
    msg = [e.words(s) - ix.q for s in ix.local]
    edge = np.array([[ix.sim(msg[s], ix.fields[r][j]) for j in ix.rest] for r, s in graph.EDGES])
    peaks = edge.max(1)
    margin = peaks - np.sort(edge, axis=1)[:, -2]
    novelty = np.array([ix.mass(msg[s] - msg[r]) / max(ix.mass(msg[s]), 1e-12) for r, s in graph.EDGES])
    gate = np.exp(2 * margin + novelty)
    gate /= gate.mean()
    weighted = edge * gate[:, None]
    scores = .25 * base[ix.rest]
    nodes = np.zeros((5, 12))
    nodes[:, :5] = np.eye(5)
    for i in range(4):
        nodes[i, 5:9] = [ix.sim(ix.q, e.words(ix.local[i])), len(msg[i]) / 100,
                         peaks[graph.SRC.numpy() == i].mean(), peaks[graph.DST.numpy() == i].mean()]
    nodes[4, 9:] = [len(ix.q) / 20, scores[0], scores[1] - scores[2]]
    candidate = []
    for j in ix.order:
        other = [k for k in ix.order[:3] if k != j][:2]
        title = ix.titles[j]
        links = [ix.sim(title - ix.q, ix.bodies[k] - ix.q) for k in other]
        reverse = [ix.sim(ix.titles[k] - ix.q, ix.bodies[j] - ix.q) for k in other]
        candidate.append([zd[j], zb[j], ix.direct[j], ix.sim(ix.q, title), ix.sim(ix.q, ix.bodies[j]),
                          max(links), max(reverse), float(bool(title) and title <= ix.q),
                          float(any(bool(title - ix.q) and title <= ix.docs[k] for k in other)),
                          float(any(bool(ix.titles[k] - ix.q) and ix.titles[k] <= ix.docs[j] for k in other)),
                          max(ix.sim(ix.docs[j] - ix.q, ix.docs[k] - ix.q) for k in other),
                          len(ix.bodies[j]) / 100])
    return dict(weighted=(ix, weighted, scores, nodes), equal=(ix, edge, scores, nodes),
                x=np.array(candidate)[np.argsort(ix.order)], dense=top(dense), bm25=top(bm), hybrid=top(base))


def support_model(train, gold):
    x = np.concatenate([r['x'] for r in train])
    y = np.array([int(j in g.support) for r, g in zip(train, gold, strict=True) for j in range(len(r['x']))])
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    left, right = np.triu_indices(x.shape[1])
    def expand(rows):
        z = np.clip((rows - center) / scale, -3, 3)
        return np.column_stack([z, z[:, left] * z[:, right]])
    design = expand(x)
    mu = design.mean(0)
    design -= mu
    weights = np.linalg.solve(design.T @ design + 100 * np.eye(len(mu)), design.T @ (y - y.mean()))
    return lambda rows: (expand(rows) - mu) @ weights + y.mean()


def linear_record(row):
    ix, edge, base, _ = row['weighted']
    values = []
    for route in PAIR_LINKS:
        g = edge[route]
        peak = g.max(1)
        choices = {int(np.argmax(a)) for a in g if a.max() > 0}
        cover = [ix.mass((ix.q - e.words(ix.local[r])) & e.words(ix.local[s])) / max(ix.mass(ix.q), 1e-12)
                 for r, s in (graph.EDGES[i] for i in route)]
        values.append([peak.mean(), peak.max(), len(choices)/4, np.mean(cover), (peak > 0).mean(), g.mean(0).max()])
    return dict(x=values, slates={f'p{i}': s for i, s in enumerate(graph.retrieve(row['weighted'], PAIR_LINKS))})


def control_routes(train, gold, test):
    rewards = torch.tensor([[e.hit(s, g) for s in graph.retrieve(t, graph.GRAPHS)]
                            for t, g in zip(train, gold, strict=True)])
    def nodes(data):
        return torch.tensor(np.stack([t[3] for t in data]), dtype=torch.float32)
    routes = {arm: graph.graph_fit(arm, nodes(train), rewards, nodes(test)) for arm in graph.ARMS[:3]}
    tree = graph.tree_search(dict(zip(graph.GRAPHS, rewards.double().mean(0).tolist(), strict=True)))
    routes['tree'] = [tree] * len(test)
    routes['ucb'] = graph.ucb_routes(train, gold, test)
    return routes


def freeze(paths, dev):
    torch.set_num_threads(1)
    plan, items, overlap = hybrid_panel.allocate(paths, dev)
    dense = json.loads((HERE / 'hybrid_dense.json').read_bytes())
    d.require(d.digest(plan) == dense['plan'] == PLAN and overlap == dense['overlap'], 'holdout changed')
    train_labels = d.references(paths, plan['fit'])
    rows = []
    for name, keys in plan['eval'].items():
        fit = plan['fit'][name]
        data = {k: features(items[k], dense['scores'][d.digest(k)]) for k in fit + keys}
        train = [data[k] for k in fit]
        gold = [train_labels[k] for k in fit]
        original = e.fit({k: e.Search(items[k]).variants('sentence') for k in fit}, train_labels)
        linear = e.fit({k: linear_record(data[k]) for k in fit}, train_labels)
        predict = support_model(train, gold)
        routes = control_routes([r['weighted'] for r in train], gold, [data[k]['weighted'] for k in keys])
        for i, k in enumerate(keys):
            row = data[k]
            rec = e.Search(items[k]).variants('sentence')
            slates = {arm: row[arm] for arm in ('dense', 'bm25', 'hybrid')}
            slates['original'] = rec['slates'][f"p{e.decide(rec['x'], original)}"]
            links = {arm: routes[arm][i] for arm in graph.ARMS}
            for arm, route in links.items():
                slates[arm] = graph.retrieve(row['weighted'], [route])[0]
            paired = graph.retrieve(row['weighted'], PAIR_LINKS)
            equal = graph.retrieve(row['equal'], PAIR_LINKS)
            scores = predict(row['x'])
            def select(choices):
                return max(range(3), key=lambda a: (sum(scores[choices[a]]), a == linear['fixed'], -a))
            picks = dict(fixed=linear['fixed'], linear=e.decide(linear_record(row)['x'], linear),
                         enhanced=select(paired), equal=select(equal))
            for arm, action in picks.items():
                slates[arm] = (equal if arm == 'equal' else paired)[action]
            slates['unrestricted'] = top(scores)
            d.require(set(slates) == set(ARMS) and all(len(s) == 4 and sorted(set(s)) == s for s in slates.values()), 'budget')
            rows.append(dict(dataset=name, i=i, uid=d.digest(k), slates=slates, routes=links, picks=picks,
                             paired=paired, equal=equal, utility=scores.tolist()))
    return dict(plan=PLAN, rows=rows, files={n: d.sha(HERE / n) for n in
                ['hybrid.py', 'hybrid_panel.py', 'hybrid_dense.json', 'graph_controls.py', 'experiment.py', 'panel.py']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('hot', 'mus', 'dev', 'output'):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    result = freeze(dict(hot=a.hot, mus=a.mus), a.dev)
    e.save(a.output, result)
    print('frozen predictions', len(result['rows']), d.digest(result))
