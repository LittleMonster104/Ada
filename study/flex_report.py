"""Rebuild development-panel estimates from numerical records; no raw responses required."""
from pathlib import Path
import argparse
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flexible as f
from analyze import contrast
from compare_routes import read
from panel import digest, require, sha, N_READ
from experiment import MODELS, OPTIONS, save

LABELS = ('Original AdaCoalition', 'AdaCoalition-H', 'Unrestricted ranker', 'No pairing proposals', 'AdaCoalition-Flex')


def summarize(pred, results):
    require(pred['plan'] == f.PLAN and pred['floor'] == f.FLOOR, 'protocol')
    require(results['frozen'] == digest(pred) and results['models'] == MODELS and results['options'] == OPTIONS, 'run changed')
    seen = set()
    calls = {}
    for row, r in zip(pred['rows'], results['rows'], strict=True):
        uid = r['uid']
        require(uid not in seen and all(r[k] == row[k] for k in ('dataset', 'uid', 'i')), 'alignment')
        seen.add(uid)
        require(set(row['slates']) == set(r['scores']) == set(f.ARMS), 'arm mismatch')
        u = np.asarray(row['utility'])
        require(np.isfinite(u).all() and len(u) == row['candidates'], 'invalid support score')
        optimum = np.sort(u)[-4:].sum()
        for a, s in row['slates'].items():
            require(len(s) == 4 and sorted(set(s)) == s and 0 <= s[0] <= s[-1] < len(u), 'slate budget')
            if a == 'direct':
                require(np.isclose(u[s].sum(), optimum), 'direct optimum')
            if a in ('flex', 'no_pairs'):
                require(u[s].sum() >= optimum - f.FLOOR - 1e-10, 'support floor')
            v = r['scores'][a]
            require(0 <= v['recall'] <= 1, 'invalid recall')
            for m in MODELS:
                require((m in v) == (r['i'] < N_READ), 'reader subset')
                if m not in v:
                    continue
                obs = v[m]
                require(obs['em'] in (0,1) and 0 <= obs['f1'] <= 1 and (not obs['invalid'] or obs['em'] == obs['f1'] == 0), 'answer score')
                require(calls.setdefault((uid, m, tuple(s)), obs) == obs, 'shared request')
    require(len(seen) == 128 and {v['call'] for v in calls.values()} == set(range(len(calls))), 'request count')
    out = {}
    for m in MODELS:
        group = [v for k, v in calls.items() if k[1] == m]
        out[m] = dict(calls=len(group), **{k:sum(v[k] for v in group) for k in ('prompt','generated','invalid')})
    for n in ('hot', 'mus'):
        rows = [r for r in results['rows'] if r['dataset'] == n]
        require([r['i'] for r in rows] == list(range(64)), 'sample size')
        out[n] = {'repeated_support': sum(r['repeated_support'] for r in rows)}
        if n == 'mus':
            subset = [r for r in rows if not r['repeated_support']]
            out['novel_support'] = {a: float(np.mean([r['scores'][a]['recall'] for r in subset])) for a in f.ARMS}
        arms = {}
        for a in f.ARMS:
            r = [row['scores'][a] for row in rows]
            vals = dict(recall=[s['recall'] for s in r], complete=[int(s['recall']==1) for s in r])
            for m in MODELS:
                for metric in ('em','f1'):
                    vals[m+'/'+metric] = [s[m][metric] for s in r[:N_READ]]
            vals['avg'] = np.mean([vals[m+'/f1'] for m in MODELS], axis=0)
            arms[a] = vals
        for a in f.ARMS:
            out[n][a] = {k: dict(mean=float(np.mean(y)), diff=contrast(arms['flex'][k], y)) for k,y in arms[a].items()}
    return out


def render(stats):
    lines = []
    for a, label in zip(f.ARMS, LABELS, strict=True):
        cells = [label] + [f"{100 * col['mean']:.2f}" for n in ('hot','mus') for k,col in stats[n][a].items() if k != 'avg']
        if a == 'flex':
            lines.append(r'\midrule')
            cells = [r'\textbf{' + c + '}' for c in cells]
        lines.append(' & '.join(cells) + r' \\')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--summary', type=Path)
    args = cli.parse_args()
    pred = read(HERE/'flex_routes.json')
    for name, expected in pred['files'].items():
        require(sha(HERE/name) == expected, name)
    stats = summarize(pred, read(HERE/'flex_results.json'))
    if args.summary:
        save(args.summary, stats)
    print(render(stats), end='')
