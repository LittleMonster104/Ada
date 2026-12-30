"""Evaluate frozen rankings with the original two readers; only --live calls local Ollama."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as e
from analyze import contrast
from controls import controls
from panel import allocate, digest, references, require, sha, N_READ, N_EVAL

NAMES = {'direct': 'Direct', 'bm25': 'BM25', 'dense': 'Contriever-MS MARCO',
         'swarm': 'Edge fit (GPTSwarm)', 'prune': 'Pruning (AgentPrune)',
         'designer': 'Task graph (G-Designer)', 'tree': 'Tree search (AFlow)',
         'ucb': 'Sender UCB (ReSo)', 'adaptive': 'AdaCoalition'}
METHODS = tuple(NAMES)


def read(path):
    return json.loads(path.read_bytes())


def prepare(plan, items):
    import graph_controls as graph
    dense = read(HERE / 'dense_scores.json')
    graphs = read(HERE / 'graph_routes.json')
    require(graphs['code'] == sha(HERE / 'graph_controls.py'), 'routing source drift')
    require(digest(plan) == e.PLAN == dense['plan'] == graphs['plan'], 'panel drift')
    baseline = read(HERE / 'results.json')
    require(baseline['settings']['models'] == e.MODELS and baseline['settings']['options'] == e.OPTIONS, 'reader settings')
    rankings = {}
    for name, keys in plan['eval'].items():
        policy = baseline['policies'][name]['sentence']
        for k in keys:
            uid = digest(k)
            data = graph.inputs(items[k])
            ix = data[0]
            rec = ix.variants('sentence')
            action = 'p' + str(e.decide(rec['x'], policy))
            scores = dense['scores'][uid]
            require(len(scores) == len(ix.item.docs) and np.isfinite(scores).all(), 'dense scores')
            slates = dict(direct=rec['slates']['direct'], bm25=controls(ix)['bm25'],
                          dense=sorted(sorted(range(len(scores)), key=lambda j: -scores[j])[:4]),
                          adaptive=rec['slates'][action])
            links = graphs['routes'][uid]
            for arm in graph.ARMS:
                route = links[arm]
                require(len(set(route)) == len(route) == 4 and 0 <= min(route) <= max(route) < 12, 'invalid graph')
                slates[arm] = graph.retrieve(data, [route])[0]
            for i, partners in enumerate(e.PAIRS):
                edges = [graph.EDGES.index((r, s)) for r, s in enumerate(partners)]
                require(graph.retrieve(data, [edges])[0] == rec['slates'][f'p{i}'], 'ranker mismatch')
            require(all(len(s) == len(set(s)) == 4 and s == sorted(s) for s in slates.values()), 'paragraph budget')
            rankings[uid] = slates
    require(rankings.keys() == graphs['routes'].keys() == dense['scores'].keys(), 'question IDs')
    return rankings


def readers(plan, items, rankings, cache, live, prior, methods=METHODS, limit=N_READ, prior_trace=None, resume=False):
    require(not resume or live, 'resumption requires live inference')
    shared = {}
    if prior:
        records = [read(f) for f in sorted(prior.glob('[0-9][0-9][0-9][0-9].json'))]
        expected = prior_trace if prior_trace is not None else read(HERE / 'results.json')['raw']
        require(digest([digest(r) for r in records]) == expected, 'prior cache drift')
        shared = {r['sig']: r for r in records}
    if live:
        e.versions()
        if not resume:
            cache.mkdir(mode=0o700, exist_ok=False)
    prefix = 0
    if resume:
        require(not (cache/'responses.json').exists(), 'cache already complete')
        files = sorted(cache.glob('[0-9]*.json'))
        prefix = len(files)
        require(files == [cache/f'{i:04}.json' for i in range(prefix)], 'noncontiguous cache')
    e.seal(cache, 'frozen', dict(routes=digest(rankings), models=e.MODELS, options=e.OPTIONS), live and not resume)
    calls = {}
    trace = []
    index = {}
    start = time.monotonic()
    for model in e.MODELS:
        for keys in plan['eval'].values():
            for k in keys[:limit]:
                uid = digest(k)
                for arm in methods:
                    body = e.prompt(model, items[k], rankings[uid][arm])
                    sig = digest(body)
                    if sig not in calls:
                        f = cache / f'{len(calls):04}.json'
                        if live and len(calls) >= prefix:
                            require(len(calls) < len(e.MODELS) * len(methods) * 2 * limit and time.monotonic() - start < 2700, 'budget')
                            if sig in shared:
                                obs = dict(shared[sig], reused=True)
                            else:
                                t = time.monotonic()
                                obs = dict(sig=sig, reply=e.local(body), seconds=time.monotonic()-t, reused=False)
                            e.save(f, obs)
                        else:
                            obs = read(f)
                        require(obs['sig'] == sig, 'request mismatch')
                        if resume and len(calls) < prefix:
                            require(obs['reused'] == (sig in shared), 'prior mapping drift')
                            if sig in shared:
                                require(obs == dict(shared[sig], reused=True), 'prior response drift')
                        reply = obs['reply']
                        answer = e.parse(model, reply)
                        calls[sig] = (answer, dict(call=len(calls), prompt=reply['prompt_eval_count'],
                                                   generated=reply['eval_count'], invalid=int(answer is None),
                                                   reused=obs['reused']))
                        trace.append(digest(obs))
                    index[uid, model, arm] = calls[sig]
        print(model, len(calls), 'cumulative distinct inputs', flush=True)
    if live:
        e.versions()
    require(len(list(cache.glob('[0-9]*.json'))) == len(trace), 'extra responses')
    e.seal(cache, 'responses', digest(trace), live)
    return index, digest(trace)


def run(args):
    paths = dict(hot=args.hot, mus=args.mus)
    plan, items = allocate(paths)
    rankings = prepare(plan, items)
    replies, trace = readers(plan, items, rankings, args.cache, args.live, args.prior)
    labels = references(paths, plan['eval'])
    rows = []
    for name, keys in plan['eval'].items():
        for i, k in enumerate(keys):
            uid = digest(k)
            scores = {}
            for arm, slate in rankings[uid].items():
                recall = e.hit(slate, labels[k])
                row = scores[arm] = dict(recall=recall, complete=int(recall == 1), paragraphs=slate)
                if i < N_READ:
                    for model in e.MODELS:
                        answer, meta = replies[uid, model, arm]
                        em, f1 = e.grade(name, answer, labels[k].refs)
                        row[model] = dict(meta, em=em, f1=f1)
            rows.append(dict(uid=uid, dataset=name, i=i, scores=scores))
    return dict(plan=e.PLAN, trace=trace, frozen=digest(rankings), models=e.MODELS, rows=rows,
                files={n: sha(HERE / n) for n in ('graph_routes.json', 'dense_scores.json', 'experiment.py',
                                                  'panel.py', 'graph_controls.py', 'dense_control.py')})


def summarize(report):
    originals = read(HERE / 'results.json')['rows']
    controls_by_id = {r['uid']: r['scores'] for r in read(HERE / 'controls.json')['rows']}
    require(report['plan'] == e.PLAN and report['models'] == e.MODELS, 'metadata')
    require(digest({r['uid']: {a: s['paragraphs'] for a, s in r['scores'].items()} for r in report['rows']}) == report['frozen'], 'selection drift')
    for n, h in report['files'].items():
        require(sha(HERE / n) == h, n)
    physical = {}
    for r, old in zip(report['rows'], originals, strict=True):
        require(all(r[k] == old[k] for k in ('dataset', 'uid', 'i')), 'order')
        rec = old['modes']['sentence']
        action = 'p' + str(rec['choices']['adaptive'])
        scores = r['scores']
        require(scores['bm25']['recall'] == controls_by_id[r['uid']]['bm25'], 'BM25 drift')
        for a, key in [('adaptive', action), ('direct', 'direct')]:
            require(scores[a]['recall'] == rec['recall'][key], 'retrieval drift')
        for arm in METHODS:
            s = scores[arm]
            require(0 <= s['recall'] <= 1 and s['complete'] == int(s['recall'] == 1), 'support score')
            for model in e.MODELS:
                require((model in s) == (r['i'] < N_READ), 'reader coverage')
                if model not in s:
                    continue
                a = s[model]
                require(a['em'] in (0, 1) and 0 <= a['f1'] <= 1 and (not a['invalid'] or a['em'] == a['f1'] == 0), 'answer score')
                key = (r['uid'], model, tuple(s['paragraphs']))
                require(physical.setdefault(key, a) == a, 'inconsistent shared decode')
                if arm in ('adaptive', 'direct') and a['reused']:
                    ref = old['answers'][model][action if arm == 'adaptive' else 'direct']
                    require(all(a[f] == ref[f] for f in ('em', 'f1', 'invalid')), 'replay mismatch')
    require(len(physical) == len({x['call'] for x in physical.values()}), 'call collision')
    print('distinct/reused/invalid', len(physical), sum(a['reused'] for a in physical.values()), sum(a['invalid'] for a in physical.values()))
    summary = {}
    for name in ('hot', 'mus'):
        rows = [r['scores'] for r in report['rows'] if r['dataset'] == name]
        require(len(rows) == N_EVAL, 'panel size')
        values = {}
        for arm in METHODS:
            cols = {m: [r[arm][m] for r in rows] for m in ('recall', 'complete')}
            for model in e.MODELS:
                for m in ('em', 'f1'):
                    cols[model + '/' + m] = [r[arm][model][m] for r in rows[:N_READ]]
            values[arm] = cols
        summary[name] = {arm: {m: dict(mean=float(np.mean(v)), delta_vs_control=contrast(values['adaptive'][m], v))
                               for m, v in cols.items()} for arm, cols in values.items()}
    return summary


def render(summary):
    for arm, label in NAMES.items():
        if arm in ('swarm', 'adaptive'):
            print(r'\midrule')
        cells = [label] + [f"{100 * v['mean']:.2f}" for name in ('hot', 'mus') for v in summary[name][arm].values()]
        if arm == 'adaptive':
            cells = [r'\textbf{' + c + '}' for c in cells]
        print(' & '.join(cells) + r' \\')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    evaluator = sub.add_parser('evaluate')
    for key in ('hot', 'mus', 'cache', 'output'):
        evaluator.add_argument(key, type=Path)
    evaluator.add_argument('--live', action='store_true')
    evaluator.add_argument('--prior', type=Path)
    reader = sub.add_parser('report')
    reader.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.mode == 'evaluate':
        e.save(args.output, run(args))
    render(summarize(read(args.output)))
