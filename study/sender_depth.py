"""Freeze a support-stratified MuSiQue follow-up for the original four-slot Bridge policy."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bridge_full as f
from bridge_full import b, bp, d, e, read

N = 100
ARMS = ('bge', 'independent', 'first', 'second', 'mean', 'single', 'bridge')
SCORES = '55b8142f6069a07275cdbedb79e2956d7c05171b7d78bd7894f8a273174a8c5a'
HYBRID = '9829474c175bfcd2b12311cc9aa471275669399e4557e6ef87187ca533312266'


def inputs():
    frozen = read(HERE / 'bridge_routes.json')
    archive = read(HERE / 'bridge_scores.json')
    hybrid = read(HERE / 'hybrid_routes.json')
    d.require(d.digest(frozen) == f.FROZEN and d.digest(archive) == SCORES and d.digest(hybrid) == HYBRID, 'source drift')
    return frozen, archive['train'], hybrid


def panel(train):
    frozen, scores, hybrid = inputs()
    d.require(d.sha(HERE / 'exclude.txt') == d.EXCLUDE, 'exclusion drift')
    used = set((HERE / 'exclude.txt').read_text().splitlines())
    blocked = set()
    prior = {r['uid'] for r in hybrid['rows'] if r['dataset'] == 'mus'}
    pool = {'mus:' + k: v for k, v in d.rows('mus', train)}
    for key, (item, roots) in pool.items():
        uid = d.digest(key)
        if uid in scores['raw']['scores']:
            blocked.update(d.norm(body) for _, body in item.docs)
            prior.add(uid)
        if uid in prior:
            used.update(d.identifiers(item, roots))
    d.require(len(prior) == 480 and len(blocked) == 5120, 'Bridge training groups')
    items, strata, groups = {}, {}, {}
    counts = Counter()
    for key in sorted(pool, key=lambda k: d.digest(['sender-depth-1', k[4:]])):
        x, roots = pool[key]
        size = len(roots)
        if counts[size] == N or len(x.docs) != 20 or not d.eligible(x, False):
            continue
        q = d.digest(['q', d.norm(x.question)])
        if q in used or any(d.digest(['id', r]) in used for r in roots):
            continue
        if any(d.norm(body) in blocked for _, body in x.docs):
            continue
        items[key] = x
        strata[d.digest(key)] = [size, [groups.setdefault(r, len(groups)) for r in roots]]
        used.add(q)
        counts[size] += 1
        if len(items) == 3 * N:
            break
    d.require(counts == {k: N for k in (2, 3, 4)}, 'stratum size')
    d.require(not set(strata).intersection(prior), 'old question')
    plan = dict(source=d.SOURCES['mus'], policy=f.FROZEN, train=SCORES, hybrid=HYBRID,
                order=[d.digest(k) for k in items], strata=strata, arms=list(ARMS), budget=4,
                primary='Bridge minus first: complete coverage on pooled three- and four-support questions.',
                secondary='Coverage and recall by support count, change vs two supports, equal-work mean and best single sender.',
                inference='10000 paired first-subquestion cluster bootstrap draws, percentile 95%, seed 20261226.',
                models=bp.BGE, config={k: frozen['params']['mus'][k] for k in ('penalty','weight','offset')})
    return items, plan


def encode(args):
    items, plan = panel(args.mus)
    args.work.mkdir(mode=0o700, exist_ok=False)
    e.save(args.work / 'plan.json', plan)
    print('panel locked', d.digest(plan), len(items), flush=True)
    keys = list(items)
    raw = bp.encode(items, keys, args.bge, args.bge / 'model.safetensors', True, 'mps')
    e.save(args.work / 'raw.json', raw)
    proposals = {k: b.bm.messages(items[k], raw[d.digest(k)]) for k in keys}
    cond = bp.encode(items, keys, args.bge, args.bge / 'model.safetensors', True, 'mps', proposals)
    e.save(args.work / 'conditional.json', cond)
    dense = bp.encode(items, keys, args.config, args.weights, False, 'cpu')
    e.save(args.work / 'dense.json', dense)
    print('scores locked', d.digest([raw, cond, dense]), flush=True)


def decide(record, model, params):
    scores = b.channels(record, model, np.array(params['reader_beta']))
    offset, weight = params['offset'], params['weight']
    local, edges, reader, roots = scores
    solo = np.maximum(local, edges + offset) + weight * reader
    first, second = (b.h.top(s) for s in solo)
    # A single sender for the whole question maximizes the same additive top-four objective.
    pick = int(solo[1, second].sum() > solo[0, first].sum())
    bridge, routes = b.choose(scores, offset, weight)
    selections = dict(bge=b.h.top(record[0][:, 7]), independent=b.h.top(local + weight * reader),
                      first=first, second=second, mean=b.choose(scores, offset, weight, 'broadcast')[0],
                      single=(first, second)[pick], bridge=bridge)
    return dict(slates=selections, roots=roots, routes=routes, pick=pick)


def development(args):
    import json
    from chain_encode import items
    frozen, archive, _ = inputs()
    config = frozen['params']['mus']
    model, _ = f.fit(dict(hot=args.hot, mus=args.mus), 'mus', frozen, archive)
    original = read(HERE / 'length_results.json')
    d.require(d.digest(original) == 'd80f9a0470a23f62bed5511423f70aefdbd926943fef676614eda04d8c0d7dd4', 'rankings drift')
    rows = []
    inputs_dev = list(items(args.dev, False))
    for pos in range(0, len(inputs_dev), 512):
        batches = []
        for tag in ('raw', 'conditional', 'dense'):
            batch = read(args.cache / f'mus-{pos:04d}-{tag}.json')
            d.require(batch['sha'] == d.digest(batch['data']), 'corrupt cached scores')
            batches.append(batch['data'])
        for uid, item in inputs_dev[pos:pos+512]:
            raw, cond, dense = [v[uid] for v in batches]
            record = b.features(f.document_features(item, dense), raw, cond)
            result = decide(record, model, config)
            base = original[len(rows)]
            d.require(uid == base['uid'] and all(result['slates'][a] == sorted(s) for a,s in base['ranked'].items()), 'top four drift')
            rows.append(dict(uid=uid, **result))
    d.require(len(rows) == 2417, 'development size')
    print('development predictions', d.digest(rows), flush=True)
    gold = {}
    with args.dev.open() as handle:
        for r, row in zip(map(json.loads, handle), rows, strict=True):
            uid = d.digest('musdev:' + r['id'])
            d.require(row['uid'] == uid, 'reference order')
            gold[uid] = [i for i, doc in enumerate(r['paragraphs']) if doc['is_supporting']]
    result = dict(rows=rows, gold=gold, policy=f.FROZEN)
    e.save(args.output, result)
    print('development evaluation', d.digest(result))


def evaluate(args):
    items, plan = panel(args.mus)
    e.seal(args.work, 'plan', plan, False)
    frozen, archive, _ = inputs()
    model, _ = f.fit(dict(hot=args.hot, mus=args.mus), 'mus', frozen, archive)
    batches = [read(args.work / (name + '.json')) for name in ('raw','conditional','dense')]
    d.require(all(set(v) == set(plan['order']) for v in batches), 'incomplete scores')
    rows = []
    for key, item in items.items():
        uid = d.digest(key)
        raw, cond, dense = [v[uid] for v in batches]
        d.require([len(raw),len(cond),len(dense)] == [20,18,20] and np.isfinite(raw+cond+dense).all(), 'bad scores')
        record = b.features(f.document_features(item, dense), raw, cond)
        result = decide(record, model, frozen['params']['mus'])
        rows.append(dict(uid=uid, **result))
    lock = dict(plan=d.digest(plan), scores=d.digest(batches), rows=rows)
    e.seal(args.work, 'predictions', lock, not (args.work / 'predictions.json').exists())
    print('predictions locked', d.digest(lock), flush=True)
    labels = d.references({'mus':args.mus}, {'mus':list(items)})
    gold = {}
    for key, row in zip(items, rows, strict=True):
        target = labels[key].support
        d.require(len(target) == plan['strata'][row['uid']][0], 'decomposition/support mismatch')
        gold[row['uid']] = sorted(target)
    result = dict(plan=plan, predictions=lock, gold=gold)
    e.save(args.output, result)
    print('evaluated', d.digest(result))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for name, fn, files in [('encode',encode,('mus','bge','config','weights','work')),
                            ('evaluate',evaluate,('hot','mus','work','output')),
                            ('development',development,('hot','mus','dev','cache','output'))]:
        mode = modes.add_parser(name)
        for arg in files:
            mode.add_argument(arg, type=Path)
        mode.set_defaults(run=fn)
    args = cli.parse_args()
    args.run(args)
