"""Supplementary tables and complete-case sensitivity from numerical scores alone."""
from pathlib import Path
import sys,json
from statistics import mean
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from panel import sha,require
from experiment import MODELS,PLAN,save
from analyze import evaluate,contrast


def summarize(main,sender):
    cfg=sender['config']
    require(cfg['plan']==main['settings']['plan']==PLAN and cfg['weights']==MODELS[cfg['model']], 'settings')
    for f,k in [('senders.py','source'),('experiment.py','code'),('panel.py','panel')]:
        require(cfg[k]==sha(HERE/f),'code mismatch')
    ids=lambda result:[(r['dataset'],r['uid']) for r in result['rows']]
    require(ids(main)==ids(sender) and len(set(ids(main)))==256,'sample mismatch')
    report={};table=[];case=[]
    for name,short in [('hot','H'),('mus','M')]:
        sr=[r for r in sender['rows'] if r['dataset']==name]
        mr=[r for r in main['rows'] if r['dataset']==name]
        require(len(sr)==128 and all(r['fixed']==sender['policy'][name]['fixed'] for r in sr),'policy')
        actions=[{a:r[a] for a in ('adaptive','fixed')} for r in sr]
        info,values=evaluate([r['scores'] for r in sr],actions)
        info['slate_variation']=sum(r['sets']>1 for r in sr)
        main_auto=[r['modes']['sentence']['recall']['p'+str(r['modes']['sentence']['choices']['adaptive'])] for r in mr]
        info['vs_lexical']=contrast(values['adaptive'],main_auto)
        info['complete_cases']={}
        for model,label in zip(MODELS,('3B','9B')):
            diffs=[]
            for r in mr:
                if not r['answers']:continue
                obs=r['answers'][model]
                if any(x['invalid'] for x in obs.values()):continue
                ch=r['modes']['sentence']['choices']
                a,f=[obs['p'+str(ch[k])]['f1'] for k in ('adaptive','fixed')]
                diffs.append((a-f,a-obs['self']['f1']))
            df,ds=map(mean,zip(*diffs))
            info['complete_cases'][model]=dict(n=len(diffs),vs_fixed=df,vs_self=ds)
            case.append(f'{short} / {label} & {len(diffs)} & {df*100:.2f} & {ds*100:.2f} '+r'\\')
        report[name]=info
        comp=info['deltas']['fixed'];lo,hi=comp['ci']
        vals=[short,str(info['switches']),*[f"{100*info['means'][k]:.2f}" for k in ('self','broadcast','fixed','adaptive')],
              f"{100*comp['delta']:.2f}",f'[{100*lo:.2f}, {100*hi:.2f}]',f"{comp['wins']}/{comp['losses']}/{comp['ties']}"]
        table.append(' & '.join(vals)+r' \\')
    report['total']={k:sum(v[k] for v in sender['cost'].values()) for k in sender['cost']['fit_hot']}
    return report,{'senders':'\n'.join(table)+'\n','valid':'\n'.join(case)+'\n'}


if __name__=='__main__':
    report,tables=summarize(*(json.loads((HERE/f).read_bytes()) for f in ('results.json','sender_results.json')))
    if len(sys.argv)>1:
        directory=Path(sys.argv[1]);directory.mkdir(exist_ok=True)
        for n,t in tables.items():
            with (directory/(n+'.tex')).open('x') as h:h.write(t)
        save(directory/'supplement.json',report)
    print(report['total'])
    for n in ['hot','mus']:
        x=report[n];print(n,x['slate_variation'],x['sensitivity'],x['gap'],x['vs_lexical'])
    print(*tables.values())
