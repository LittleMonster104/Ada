"""Paired differences only: identical inputs cancel without requiring their absolute scores."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import partner_trial as t
from panel import SEED, require
from analyze import contrast
from compare_routes import read
from experiment import MODELS, OPTIONS, save


def effects(u, choices, fixed):
    n = len(u)
    ij = np.arange(n)
    selected = u[ij, choices]
    delta = selected - u[:, fixed]
    result = dict(fixed=contrast(selected,u[:,fixed]), silent=contrast(selected,u[:,3]),
                  fixed_vs_silent=contrast(u[:,fixed],u[:,3]),
                  oracle=float(np.mean(u[:,:3].max(1) - selected)),
                  variable=int(np.sum(np.ptp(u[:,:3], axis=1)>1e-10)))
    # Work relative to the same within-question anchor, including in each bootstrap draw.
    advantage = selected[:,None] - u[:,:3]
    def parts(idx):
        gaps = advantage[idx].mean(1)
        freq = np.stack([(choices[idx]==a).mean(1) for a in range(3)],axis=1)
        align = (gaps * freq).sum(1)
        return np.stack([align,gaps.min(1),gaps[:,fixed]-align],axis=1)
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([parts(rng.integers(n,size=(100,n))) for _ in range(100)])
    for j, key in enumerate(('alignment','hindsight','frequency')):
        result[key] = dict(delta=float(parts(ij[None,:])[0,j]), ci=np.quantile(draws[:,j],[.025,.975]).tolist())
    require(np.isclose(result['frequency']['delta'] + result['alignment']['delta'], delta.mean()), 'decomposition')
    return result


def validate(result, frozen):
    require(result['endpoint']==t.ENDPOINT and result['routes']==t.ROUTES and result['calibration']==t.CALIBRATION, 'trial identity')
    require(result['models']==MODELS and result['options']==OPTIONS, 'reader drift')
    physical = {}
    for (uid, record), r in zip(frozen.items(),result['rows'],strict=True):
        require((r['uid'],r['dataset'],r['i'])==(uid,record['dataset'],record['i']), 'order')
        slates = t.candidates(record)
        require(r['calibrated'] in range(3), 'unknown pairing')
        active = len(set(map(tuple,slates.values())))>1
        require(set(r['answers'])==(set(MODELS) if active else set()), 'missing contrasts')
        for m, obs in r['answers'].items():
            require(set(obs)==set(t.ARMS), 'missing arm')
            for a,s in obs.items():
                require(s['em'] in (0,1) and 0<=s['f1']<=1 and (not s['invalid'] or s['em']==s['f1']==0), 'invalid scores')
                key = uid,m,tuple(slates[a])
                require(physical.setdefault(key,s)==s, 'inconsistent reuse')
    require(len(physical)==708 and {s['call'] for s in physical.values()}==set(range(708)), 'call accounting')
    costs = {}
    for m in MODELS:
        obs = [s for (_,model,_),s in physical.items() if m==model]
        costs[m] = dict(calls=len(obs), **{k:sum(s[k] for s in obs) for k in ('prompt','generated','invalid')})
    return costs


def summarize(result):
    plan,frozen,_ = t.archived()
    require(result['plan']==plan, 'wrong panel')
    summary = {'costs':validate(result,frozen)}
    recall = {r['uid']:r for r in read(HERE/'hybrid_results.json')['rows']}
    for name in ('hot','mus'):
        rows = [r for r in result['rows'] if r['dataset']==name]
        require([r['i'] for r in rows]==list(range(32,256)), 'incomplete sample')
        data = [frozen[r['uid']] for r in rows]
        fixed, = {r['picks']['fixed'] for r in data}
        choices = np.array([r['picks']['enhanced'] for r in data])
        calibrated = np.array([r['calibrated'] for r in rows])
        # Row offsets are arbitrary; on skipped rows all four contrasts are exactly zero.
        def differences(r, model, metric):
            if not r['answers']:
                return np.zeros(4)
            obs = r['answers'][model]
            return np.array([obs[a][metric]-obs[t.PAIRS[fixed]][metric] for a in t.ARMS])
        def matrix(metric):
            return np.array([[differences(r,m,metric) for r in rows] for m in MODELS])
        u = matrix('f1')
        avg = u.mean(0)
        rr = [recall[r['uid']] for r in rows]
        retrieval = np.array([r['pair_recall']+[r['scores']['hybrid']['recall']] for r in rr])
        keep = np.array([not any(s['invalid'] for m in r['answers'].values() for s in m.values()) for r in rows])
        # A sensitivity analysis on observed requests only, not a complete-case panel estimate.
        cmp = avg[np.arange(len(rows)),choices] - avg[:,fixed]
        changed = np.array([r['paired'][a]!=r['paired'][fixed] for r,a in zip(data,choices)])
        require(np.all(cmp[~changed]==0), 'invariance violated')
        gain = retrieval[np.arange(len(rows)),choices] - retrieval[:,fixed]
        transitions = {}
        for label, mask in [('gain',gain>0), ('loss',gain<0), ('tie',gain==0)]:
            d = cmp[changed & mask]
            transitions[label] = dict(wins=int(sum(d>1e-10)), losses=int(sum(d< -1e-10)), ties=int(sum(abs(d)<=1e-10)))
        # Under within-question exchangeability, zero contrasts cancel in every sign assignment.
        sums = np.zeros(1)
        for d in cmp[abs(cmp)>1e-10]:
            sums = np.concatenate((sums+d,sums-d))
        sign_flip = dict(total=len(sums), extreme=int(sum(abs(sums)>=abs(cmp.sum())-1e-10)))
        summary[name] = dict(fixed=fixed, switches=int(sum(choices!=fixed)), changed=int(changed.sum()),
            transitions=transitions, sign_flip=sign_flip,
            unique=int(sum(len(set(map(tuple,r['paired'])))>1 for r in data)),
            readers={m:effects(a,choices,fixed) for m,a in zip(MODELS,u)},
            mean=effects(avg,choices,fixed), em=effects(matrix('em').mean(0),choices,fixed),
            recall=effects(retrieval,choices,fixed), calibrated=effects(avg,calibrated,fixed),
            invalid_rows=int((~keep).sum()), valid_sensitivity=contrast(cmp[keep],np.zeros(keep.sum())))
    return summary


def interval(x):
    return f"{100*x['delta']:+.2f} [{100*x['ci'][0]:.2f}, {100*x['ci'][1]:.2f}]"


def render(summary):
    rows=[]
    for n, short in [('hot','H'),('mus','M')]:
        x=summary[n]
        for label, stats in [('3B',x['readers'][list(MODELS)[0]]),('9B',x['readers'][list(MODELS)[1]]),('Mean',x['mean'])]:
            v=stats['fixed']
            cells=[short+' / '+label,f"{v['wins']}/{v['losses']}/{v['ties']}",interval(v),interval(stats['alignment']),interval(stats['silent'])]
            rows.append(' & '.join(cells)+r' \\')
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--summary',type=Path)
    args=cli.parse_args()
    stats=summarize(read(HERE/'partner_results.json'))
    if args.summary:
        save(args.summary,stats)
    print(render(stats),end='')
