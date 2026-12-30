"""Score frozen follow-up rankings. Only evaluate --live contacts the local readers."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as e
import panel as d
from analyze import contrast
from compare_routes import readers, read

LABELS = {'original': 'Original AdaCoalition', 'bm25': 'BM25', 'dense': 'Contriever', 'hybrid': 'Hybrid only',
          'swarm': 'Edge fit', 'prune': 'Edge pruning', 'designer': 'Task graph', 'tree': 'Tree search',
          'ucb': 'Sender UCB', 'fixed': 'Fixed pairing', 'linear': 'Linear selector', 'equal': 'Equal weights',
          'enhanced': 'AdaCoalition-H', 'unrestricted': 'Unrestricted ranker'}


def evaluate(args):
    import hybrid as h
    paths = dict(hot=args.hot, mus=args.mus)
    plan, items, _ = h.hybrid_panel.allocate(paths, args.dev)
    frozen = read(HERE / 'hybrid_routes.json')
    d.require(frozen['plan'] == d.digest(plan) == h.PLAN and tuple(LABELS) == h.ARMS, 'panel or arm drift')
    for n, sig in frozen['files'].items():
        d.require(d.sha(HERE / n) == sig, n)
    keys = [k for group in plan['eval'].values() for k in group]
    rankings = {}
    for k, r in zip(keys, frozen['rows'], strict=True):
        d.require(d.digest(k) == r['uid'] and plan['eval'][r['dataset']][r['i']] == k, 'question order')
        d.require(set(r['slates']) == set(LABELS), 'missing route')
        for s in r['slates'].values():
            d.require(s == sorted(set(s)) and len(s) == 4 and 0 <= s[0] <= s[-1] < len(items[k].docs), 'budget')
        rankings[r['uid']] = r['slates']
    index, trace = readers(plan, items, rankings, args.cache, args.live, None, methods=h.ARMS)
    gold = d.references(paths, plan['eval'])
    rows = []
    for k, r in zip(keys, frozen['rows'], strict=True):
        uid, name = r['uid'], r['dataset']
        scores = {}
        for arm, slate in rankings[uid].items():
            scores[arm] = dict(recall=e.hit(slate, gold[k]))
            if r['i'] < d.N_READ:
                for model in e.MODELS:
                    ans, meta = index[uid, model, arm]
                    em, f1 = e.grade(name, ans, gold[k].refs)
                    scores[arm][model] = dict(meta, em=em, f1=f1)
        rows.append(dict(uid=uid, dataset=name, i=r['i'], scores=scores,
                         pair_recall=[e.hit(s, gold[k]) for s in r['paired']]))
    return dict(frozen=d.digest(frozen), trace=trace, models=e.MODELS, options=e.OPTIONS, rows=rows)


def summary(report, frozen):
    d.require(report['frozen'] == d.digest(frozen) and report['models'] == e.MODELS and report['options'] == e.OPTIONS, 'report mismatch')
    calls = {}
    seen = set()
    for r, pred in zip(report['rows'], frozen['rows'], strict=True):
        d.require(all(r[k] == pred[k] for k in ('dataset', 'i', 'uid')) and r['uid'] not in seen, 'order')
        seen.add(r['uid'])
        d.require(set(r['scores']) == set(LABELS), 'missing arm')
        for arm, s in r['scores'].items():
            slate = pred['slates'][arm]
            d.require(len(slate) == 4 and sorted(set(slate)) == slate and 0 <= s['recall'] <= 1, 'invalid ranking')
            if arm in ('fixed', 'linear', 'enhanced'):
                j = pred['picks'][arm]
                d.require(slate == pred['paired'][j] and s['recall'] == r['pair_recall'][j], 'wrong pairing')
            for m in e.MODELS:
                d.require((m in s) == (r['i'] < d.N_READ), 'answer subset')
                if m not in s:
                    continue
                v = s[m]
                d.require(0 <= v['f1'] <= 1 and v['em'] in (0, 1) and (not v['invalid'] or v['em'] == v['f1'] == 0), 'answer')
                d.require(calls.setdefault((m, r['uid'], tuple(slate)), v) == v, 'inconsistent shared response')
    d.require({v['call'] for v in calls.values()} == set(range(len(calls))), 'call accounting')
    result = {}
    for m in e.MODELS:
        ms = [v for k, v in calls.items() if k[0] == m]
        result[m] = dict(calls=len(ms), **{field: sum(v[field] for v in ms) for field in ('invalid', 'prompt', 'generated')})
    pooled = {}
    for name in ('hot', 'mus'):
        rows = [r for r in report['rows'] if r['dataset'] == name]
        d.require([r['i'] for r in rows] == list(range(256)), 'incomplete panel')
        values = {}
        for a in LABELS:
            recall = np.array([r['scores'][a]['recall'] for r in rows])
            cols = dict(recall=recall, complete=(recall == 1).astype(float))
            for m in e.MODELS:
                for metric in ('em', 'f1'):
                    cols[m + '/' + metric] = np.array([r['scores'][a][m][metric] for r in rows[:d.N_READ]])
            values[a] = cols
            pooled.setdefault(a, []).extend(recall)
        result[name] = {a: {metric: dict(mean=float(x.mean()), diff=contrast(values['enhanced'][metric], x))
                            for metric, x in cols.items()} for a, cols in values.items()}
        pairs = np.array([r['pair_recall'] for r in rows])
        result[name]['oracle'] = float(pairs.max(1).mean())
        advantage = values['enhanced']['recall'][:, None] - pairs
        rng = np.random.default_rng(d.SEED)
        # Reselect the best constant on each bootstrap sample, not just the observed panel.
        draws = np.concatenate([advantage[rng.integers(len(rows), size=(100, len(rows)))].mean(1).min(1)
                                for _ in range(100)])
        result[name]['hindsight'] = dict(delta=float(advantage.mean(0).min()),
                                         ci=np.quantile(draws, [.025, .975]).tolist())
    result['pooled'] = {a: contrast(pooled['enhanced'], x) for a, x in pooled.items()}
    return result


def render(stats):
    for a, label in LABELS.items():
        if a in ('swarm', 'fixed', 'unrestricted'):
            print(r'\midrule')
        cells = [label] + [f"{100 * v['mean']:.2f}" for name in ('hot', 'mus') for v in stats[name][a].values()]
        if a == 'enhanced':
            cells = [r'\textbf{' + c + '}' for c in cells]
        print(' & '.join(cells) + r' \\')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    run = sub.add_parser('evaluate')
    for key in ('hot', 'mus', 'dev', 'cache', 'result'):
        run.add_argument(key, type=Path)
    run.add_argument('--live', action='store_true')
    report = sub.add_parser('report')
    report.add_argument('result', type=Path)
    report.add_argument('--summary', type=Path)
    args = cli.parse_args()
    if args.mode == 'evaluate':
        e.save(args.result, evaluate(args))
    else:
        stats = summary(read(args.result), read(HERE / 'hybrid_routes.json'))
        if args.summary:
            e.save(args.summary, stats)
        render(stats)
