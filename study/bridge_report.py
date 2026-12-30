"""Offline estimates and paired within-panel comparisons for the Bridge follow-up."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bridge_eval import N, PLAN, d, e, read
from analyze import contrast

LABELS={'dense':'Contriever','unrestricted':'Unrestricted ranker','hybrid_h':'AdaCoalition-H',
        'flex':'AdaCoalition-Flex','bge':'BGE-reranker-large','independent':'Independent',
        'first':'First sender only','broadcast':'Mean of senders','support':'Recall-tuned',
        'bridge':'AdaCoalition-Bridge'}
FROZEN='ff0f17cebc7fe3ba5fff0b10c261cbc71cb3f17e713e721d2bd2ce6bd35b3cb2'


def summarize(pred,results):
    d.require(pred['plan']==PLAN and d.digest(pred)==results['frozen']==FROZEN,'wrong rankings')
    d.require(results['models']==e.MODELS and results['options']==e.OPTIONS,'reader drift')
    seen=set()
    calls={}
    for row,out in zip(pred['rows'],results['rows'],strict=True):
        uid=row['uid']
        d.require(uid not in seen and all(row[k]==out[k] for k in ('i','uid','dataset')),'misaligned results')
        seen.add(uid)
        d.require(set(row['slates'])==set(out['scores'])==set(LABELS),'missing method')
        shared={}
        for arm,s in row['slates'].items():
            d.require(len(s)==4 and sorted(set(s))==s and 0<=s[0]<=s[-1]<row['candidates'],'slate budget')
            v=out['scores'][arm]
            d.require(shared.setdefault(tuple(s),v)==v and 0<=v['recall']<=1,'inconsistent slate')
            for m in e.MODELS:
                d.require((m in v)==(row['i']<N),'reader subset')
                if m in v:
                    r=v[m]
                    d.require(r['em'] in (0,1) and 0<=r['f1']<=1 and (not r['invalid'] or r['em']==r['f1']==0),'invalid score')
                    d.require(calls.setdefault((uid,tuple(s),m),r)==r,'response sharing')
    d.require(len(seen)==512 and len(calls)==1074 and {v['call'] for v in calls.values()}==set(range(1074)),'call count')
    stats={}
    for m in e.MODELS:
        group=[v for k,v in calls.items() if k[2]==m]
        stats[m]=dict(calls=len(group),**{k:sum(v[k] for v in group) for k in ('invalid','prompt','generated')})
    counts=read(HERE/'bridge_counts.json')
    d.require(set(counts)==seen and d.digest(counts)=='631c125f27209b34c2cc04ee4b7f7ab30fab2494f129bde7b4daf509eb6067aa','support strata')
    for n in ('hot','mus'):
        rows=[r for r in results['rows'] if r['dataset']==n]
        records=[r for r in pred['rows'] if r['dataset']==n]
        d.require([r['i'] for r in rows]==list(range(256)),'order')
        vals={}
        for a in LABELS:
            scores=[r['scores'][a] for r in rows]
            recall=np.array([v['recall'] for v in scores])
            measurements=dict(recall=recall,complete=(recall==1).astype(float))
            for metric in ('em','f1'):
                per_model=np.array([[v[m][metric] for v in scores[:N]] for m in e.MODELS])
                for m,values in zip(e.MODELS,per_model,strict=True):
                    measurements[m+'/'+metric]=values
                measurements[metric]=per_model.mean(0)
            vals[a]=measurements
        unique=np.array([not r['repeated_support'] for r in rows])
        first_seen=np.array([not r['overlap']['within'] for r in records])
        summary=stats[n]=dict(new_support=int(unique.sum()),no_earlier_body=int(first_seen.sum()),
            previous=sum(bool(r['overlap']['historical']) for r in records),
            conditional=sum(r['calls'] for r in records),direct=sum(r['candidates'] for r in records),
            used=sum(len(r['routes']) for r in records),two_senders=sum(len({i for i,j in r['routes']})==2 for r in records))
        for a,values in vals.items():
            summary[a]={key:dict(mean=float(np.mean(y)),diff=contrast(vals['bridge'][key],y)) for key,y in values.items()}
            two=np.array([counts[r['uid']]==2 for r in rows])
            for label,mask in [('novel_support',unique),('first_seen',first_seen),('two',two),('longer',~two)]:
                if not mask.any():
                    continue
                v=values['recall'][mask]
                summary[a][label]=dict(n=len(v),mean=float(v.mean()),diff=contrast(vals['bridge']['recall'][mask],v))
            valid=np.array([not any(row['scores'][arm][m]['invalid'] for arm in ('bridge',a) for m in e.MODELS)
                            for row in rows[:N]])
            summary[a]['valid_f1']=dict(n=int(valid.sum()),diff=contrast(vals['bridge']['f1'][valid],values['f1'][valid]))
            summary[a]['changed']=sum(r['slates'][a]!=r['slates']['bridge'] for r in records)
            summary[a]['reader_changed']=sum(r['slates'][a]!=r['slates']['bridge'] for r in records[:N])
    return stats


def render(stats):
    rows=[]
    for arm,label in LABELS.items():
        cells=[label]+[f"{100*stats[n][arm][k]['mean']:.2f}" for n in ('hot','mus')
                       for k in ('recall','complete','em',*(m+'/f1' for m in e.MODELS),'f1')]
        if arm=='bridge':
            rows.append(r'\midrule')
            cells=[r'\textbf{'+c+'}' for c in cells]
        rows.append(' & '.join(cells)+r' \\')
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path)
    args=parser.parse_args()
    stats=summarize(read(HERE/'bridge_routes.json'),read(HERE/'bridge_results.json'))
    if args.summary:
        e.save(args.summary,stats)
    print(render(stats),end='')
