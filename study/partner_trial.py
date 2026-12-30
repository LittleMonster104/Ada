"""Frozen answer contrasts for hybrid questions 33--256. Only --live invokes local models."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as e
import hybrid_panel as hp
import flexible as flex
from compare_routes import read, readers
from panel import N_READ, digest, references, require

PAIRS = ('p0','p1','p2')
ARMS = (*PAIRS,'silent')
ROUTES = '9829474c175bfcd2b12311cc9aa471275669399e4557e6ef87187ca533312266'
CALIBRATION = 'c64e64ee6e6367498299c52820778384b32bcaef0838875ca6c03a810a549900'
ENDPOINT = 'Within corpus, average reader token F1 per question: frozen hybrid minus fitting-recall fixed, all 224. Other contrasts exploratory.'


def archived():
    routes = read(HERE/'hybrid_routes.json')
    prior = read(HERE/'hybrid_results.json')
    cal = read(HERE/'flex_routes.json')
    require(digest(routes) == prior['frozen'] == ROUTES and digest(cal) == CALIBRATION, 'frozen policies')
    records = {}
    for row, score in zip(routes['rows'], prior['rows'], strict=True):
        if row['i'] < N_READ:
            continue
        require(row['uid'] == score['uid'] and all(set(s) == {'recall'} for s in score['scores'].values()), 'prior reading')
        records[row['uid']] = row
    require(len(records) == 448, 'missing rows')
    return routes['plan'], records, cal['params']


def candidates(row):
    return dict(zip(ARMS, [*row['paired'],row['slates']['hybrid']], strict=True))


def run(args):
    import hybrid as h
    paths = dict(hot=args.hot, mus=args.mus)
    plan, items, _ = hp.allocate(paths, args.dev)
    expected, frozen, params = archived()
    require(digest(plan) == expected, 'sample changed')
    dense = read(HERE/'hybrid_dense.json')['scores']
    active, rankings, rows = {}, {}, []
    for name, group in plan['eval'].items():
        active[name] = []
        for i,k in enumerate(group[N_READ:], N_READ):
            uid = digest(k)
            row = frozen[uid]
            require((row['dataset'],row['i']) == (name,i), 'order')
            data = h.features(items[k], dense[uid])
            slates = candidates(row)
            require(data['hybrid'] == slates['silent'] and h.graph.retrieve(data['weighted'], h.PAIR_LINKS) == row['paired'], 'retrieval drift')
            choice = flex.select(data, np.array(row['utility']), np.array(params[name]), row['paired'])
            rows.append(dict(uid=uid, dataset=name, i=i, calibrated=row['paired'].index(choice), answers={}))
            if len(set(map(tuple, slates.values()))) > 1:
                active[name].append(k)
                rankings[uid] = slates
    require([len(active[n]) for n in ('hot','mus')] == [89,73], 'distinct input count')
    if args.live:
        args.cache.mkdir(mode=0o700, exist_ok=False)
    e.seal(args.cache, 'choices', dict(endpoint=ENDPOINT, choices=digest(rows), rankings=digest(rankings)), args.live)
    index, trace = readers({'eval':active}, items, rankings, args.cache/'calls', args.live, None, ARMS, limit=89)
    gold = {digest(k):g for k,g in references(paths,active).items()}
    for row in rows:
        uid = row['uid']
        if uid not in rankings:
            continue
        for model in e.MODELS:
            scores = row['answers'][model] = {}
            for arm in ARMS:
                answer, meta = index[uid,model,arm]
                em,f1 = e.grade(row['dataset'],answer,gold[uid].refs)
                scores[arm] = dict(meta,em=em,f1=f1)
    return dict(endpoint=ENDPOINT, plan=expected, routes=ROUTES, calibration=CALIBRATION,
                models=e.MODELS, options=e.OPTIONS, trace=trace, rows=rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('hot','mus','dev','cache','output'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--live',action='store_true')
    args = cli.parse_args()
    report = run(args)
    e.save(args.output, report)
    print(digest(report))
