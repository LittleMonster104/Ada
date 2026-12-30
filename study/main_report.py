"""Reconstruct the same-question main comparison and audit overlapping reader requests."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import bridge_report as bridge
import chain_report as chain
from main_panel import EXTRA, BASE, FROZEN, N, PLAN, d, e, read
from compare_routes import NAMES
from analyze import contrast

ROUTES='0a02a4647daeb5b212cf4185db67626c1403f25de685f41387fdd1d11ab16855'
METHODS=('direct','bm25','dense','bge','unrestricted','swarm','prune','designer','tree','ucb',
         'independent','first','adaptive','hybrid_h','flex','bridge')
LABELS=bridge.LABELS | NAMES | {'adaptive':'AdaCoalition (original)'}
METRICS=('recall','complete','em',*(m+'/f1' for m in e.MODELS),'f1')


def column(group,arm,k):
    if k=='recall':
        return [r[arm]['recall'] for r in group]
    if k=='complete':
        return [int(r[arm]['recall']==1) for r in group]
    if k in ('em','f1'):
        return [np.mean([r[arm][m][k] for m in e.MODELS]) for r in group[:N]]
    m,metric=k.split('/')
    return [r[arm][m][metric] for r in group[:N]]


def summarize(routes,results,pred,prior,lazy):
    d.require(routes['plan']==PLAN and routes['bridge']==FROZEN==d.digest(pred),'panel')
    d.require(d.digest(routes)==results['frozen']==ROUTES and results['base']==d.digest(prior)==BASE,'frozen inputs')
    d.require(results['models']==e.MODELS and results['options']==e.OPTIONS,'reader settings')
    d.require(lazy['frozen']==FROZEN and lazy['limit']==10,'lazy settings')
    stats=bridge.summarize(pred,prior)
    calls={}
    per_table=set()
    rows={n:[] for n in d.SOURCES}
    counts={n:[] for n in rows}
    for route,out,base,old,skip in zip(routes['rows'],results['rows'],pred['rows'],prior['rows'],lazy['rows'],strict=True):
        n,uid=base['dataset'],base['uid']
        d.require(all(r[k]==base[k] for r in (route,out) for k in ('dataset','uid','i')),'row order')
        d.require(set(route['slates'])==set(out['scores'])==set(EXTRA),'methods')
        d.require((skip['dataset'],skip['uid'],skip['slate'])==(n,uid,base['slates']['bridge']),'early exit drift')
        ids=[i for pair in skip['batches'] for i in pair]
        d.require(len(ids)==len(set(ids)) and set(ids)<=set(range(base['calls'])),'conditional cost')
        counts[n].append(len(ids))
        values=old['scores']|out['scores']
        shared={}
        previous=set(map(tuple,base['slates'].values()))
        for arm,slate in (base['slates']|route['slates']).items():
            d.require(slate==sorted(set(slate)) and len(slate)==4 and 0<=slate[0]<=slate[-1]<base['candidates'],'budget')
            key=tuple(slate)
            v=values[arm]
            obs=[v['recall']]
            d.require(0<=v['recall']<=1,'recall')
            for m in e.MODELS:
                d.require((m in v)==(base['i']<N),'coverage')
                if m not in v:
                    continue
                s=v[m]
                d.require(s['em'] in (0,1) and 0<=s['f1']<=1 and (not s['invalid'] or s['f1']==s['em']==0),'grading')
                obs.extend(s[k] for k in ('em','f1','prompt','generated','invalid'))
                if arm in EXTRA:
                    d.require(bool(s['reused'])==(key in previous),'reused input')
                    d.require(calls.setdefault((m,uid,key),s)==s,'shared request')
                if arm in METHODS:
                    per_table.add((m,uid,key))
            d.require(shared.setdefault(key,obs)==obs,'scores disagree for identical input')
        rows[n].append(values)
    d.require(len(calls)==808 and {s['call'] for s in calls.values()}==set(range(len(calls))),'physical inputs')
    stats['extension']={}
    for m in e.MODELS:
        fresh=[v for k,v in calls.items() if k[0]==m and not v['reused']]
        stats['extension'][m]=dict(new=len(fresh),table_inputs=sum(k[0]==m for k in per_table),
                                    **{k:sum(v[k] for v in fresh) for k in ('prompt','generated','invalid')})
    for n,group in rows.items():
        records=[r for r in pred['rows'] if r['dataset']==n]
        stats[n]['direct_scores']=stats[n].pop('direct')
        stats[n]['conditional_used']=sum(counts[n])
        stats[n]['early']=sum(k<r['calls'] for k,r in zip(counts[n],records,strict=True))
        stats[n]['replacements']=replacement_counts([r['slates'] for r in records],group)
        for a in EXTRA:
            stats[n][a]={}
            for k in METRICS:
                y=column(group,a,k)
                stats[n][a][k]=dict(mean=float(np.mean(y)),diff=contrast(column(group,'bridge',k),y))
    stats['full']=support_set_stats()
    import chain_hot_report
    stats['hot_pairs']=chain_hot_report.summary()
    stats['chain']=chain.summary()
    import set_report
    stats['sets']=set_report.summary()
    import span_report
    stats['trees']=span_report.tree_summary()
    stats['verify']=span_report.verify_summary()
    for a in ('set','tree','rank'):
        ref=stats['sets'] if a=='set' else stats['trees']
        d.require(stats['verify']['means'][a]==ref['means'][a],'matched passage scores')
        d.require(stats['verify']['answers']['means'][a]==ref['answers']['means'][a],'matched reader scores')
    d.require(stats['sets']['means']['chain'][0]==stats['chain']['means']['chain'][0],'Chain support baseline')
    d.require(stats['sets']['answers']['means']['chain']['average']==stats['chain']['answers']['means']['chain']['average'],'Chain reader baseline')
    for a in FULL:
        d.require(stats['full']['predicted'][a]==stats['chain']['means'][a][0],'full MuSiQue baseline')
    return stats


FULL=('bge','independent','first','bridge')


def support_set_stats():
    original=read(HERE/'main_mus.json')
    learned=read(HERE/'length_results.json')
    d.require(d.digest(original)=='ec710ef623c3ff244bc3097d359d0c292bc5e3c0f72e0611f63ff1e085671f8e','threshold rankings')
    d.require(d.digest(learned)=='d80f9a0470a23f62bed5511423f70aefdbd926943fef676614eda04d8c0d7dd4','learned rankings')
    d.require(len({r['uid'] for r in original})==len(learned)==2417,'full split')
    for a,b in zip(original,learned,strict=True):
        d.require(a['uid']==b['uid'] and a['predictions']==b['predictions'] and b['k'] in (2,3,4),'aligned predictions')
        for arm in FULL:
            order=b['ranked'][arm]
            pred=a['predictions'][arm]
            d.require(len(set(order))==len(order)==4 and sorted(order[:len(pred)])==pred,'different ranker')
    stats={}
    for label,rows in [('threshold',original),('predicted',learned)]:
        stats[label]={arm:np.mean([r['scores'][arm] for r in rows],axis=0).tolist() for arm in FULL}
    for key,rows,arm in [('vs_first',learned,'first'),('vs_threshold',original,'bridge')]:
        stats[key]=[contrast([r['scores']['bridge'][i] for r in learned],[r['scores'][arm][i] for r in rows]) for i in range(2)]
    return stats


def score(value,best):
    text=f'{value*100:.2f}'
    return r'\underline{'+text+'}' if abs(value-best)<1e-12 else text


def wide_row(label,values):
    cells=[r'\multicolumn{2}{c}{'+v+'}' for v in values]
    return ' & '.join([label,*cells])+r' \\'


def metric_row(label,pairs):
    best=np.max([p for p in pairs if p is not None],axis=0)
    return wide_row(label,['--' if p is None else ' / '.join(score(v,b) for v,b in zip(p,best,strict=True)) for p in pairs])


def render(stats):
    lines=[]
    for a in METHODS:
        if a in ('swarm','independent','adaptive'):
            lines.append(r'\midrule')
        label=LABELS[a]
        if a in ('adaptive','hybrid_h','flex','bridge'):
            label=r'\textbf{'+label+'}'
        cells=[label]
        for n in ('hot','mus'):
            for metric in METRICS:
                v=stats[n][a][metric]['mean']
                best=max(stats[n][other][metric]['mean'] for other in METHODS)
                cells.append(score(v,best))
        lines.append(' & '.join(cells)+r' \\')
    return '\n'.join(lines)+'\n'


def replacement_counts(slates,group):
    counts=[dict(n=0,r_up=0,r_down=0,c_up=0,c_down=0) for _ in range(2)]
    for sets,scores in zip(slates,group,strict=True):
        swaps=len(set(sets['bridge'])-set(sets['independent']))
        if not swaps:
            continue
        row=counts[min(swaps,2)-1]
        before,after=(scores[a]['recall'] for a in ('independent','bridge'))
        row['n']+=1
        row['r_up']+=after>before
        row['r_down']+=after<before
        row['c_up']+=before<1 and after==1
        row['c_down']+=before==1 and after<1
    return counts


def render_replacements(stats):
    lines=[]
    for n,name in [('hot','HotpotQA'),('mus','MuSiQue')]:
        if lines:
            lines.append(r'\midrule')
        for swaps,r in zip(('1',r'$\geq 2$'),stats[n]['replacements'],strict=True):
            cells=[name,swaps,str(r['n']),f"{r['r_up']}/{r['r_down']}",f"{r['c_up']}/{r['c_down']}",
                   f"${r['c_up']-r['c_down']:+d}$"]
            lines.append(' & '.join(cells)+r' \\')
    return '\n'.join(lines)+'\n'


COMPARATORS=(('bge','BGE'),('unrestricted','Unrestricted'),('independent','Independent'),('first','First sender'))


def render_contrasts(stats):
    lines=[]
    for n,corpus in [('hot','H'),('mus','M')]:
        if lines:
            lines.append(r'\midrule')
        for arm,name in COMPARATORS:
            record=stats[n][arm]
            coverage=record['complete']['diff']
            cells=[corpus+' / '+name,str(record['changed']),f"{coverage['wins']}/{coverage['losses']}/{coverage['ties']}"]
            for metric in ('recall','complete','f1'):
                result=record[metric]['diff']
                lo,hi=result['ci']
                cells.append(f"{100*result['delta']:.2f} [{100*lo:.2f}, {100*hi:.2f}]")
            lines.append(' & '.join(cells)+r' \\')
    return '\n'.join(lines)+'\n'


def render_scoring(stats):
    lines=[]
    for name,datasets in [('HotpotQA',('hot',)),('MuSiQue',('mus',)),('Total',('hot','mus'))]:
        direct,full,used,early=[sum(stats[n][key] for n in datasets)
                                for key in ('direct_scores','conditional','conditional_used','early')]
        if name=='Total':
            lines.append(r'\midrule')
        cells=[name,f'{direct:,}',f'{full:,}',f'{used:,}',f'{100*(full-used)/full:.2f}',str(early)]
        lines.append(' & '.join(cells)+r' \\')
    return '\n'.join(lines)+'\n'


def coverage_figure(stats,path):
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.5,'text.color':'#191919'}):
        fig=Figure(figsize=(218/72,153/72))
        ax=fig.add_axes([.30,.113,.53,.88],xlim=(-4,31),ylim=(-.5,9.5))
        ax.set_xticks([0,10,20,30])
        ax.set_yticks([])
        ax.tick_params(length=0,pad=4,labelcolor='#505050')
        ax.spines[:].set_visible(False)
        for x in (10,20,30):
            ax.axvline(x,color='#e5e5e5',linewidth=.7)
        ax.axvline(0,color='#666666',linewidth=1.1,dashes=(4,3))
        for n,name,y in [('hot','HotpotQA',9),('mus','MuSiQue',4)]:
            ax.text(-.55,y,name,transform=ax.get_yaxis_transform(),va='center',weight='bold')
            ax.text(1.29,y,'Gain (pp)',transform=ax.get_yaxis_transform(),ha='right',va='center',weight='bold')
            for i,(arm,label) in enumerate(COMPARATORS,1):
                diff=stats[n][arm]['complete']['diff']
                delta=100*diff['delta']
                low,high=np.array(diff['ci'])*100
                ax.text(-.55,y-i,label,transform=ax.get_yaxis_transform(),va='center')
                ax.plot([low,high],[y-i,y-i],color='#257de0',linewidth=1.6,solid_capstyle='round')
                ax.plot(delta,y-i,'o',color='#257de0',markersize=7.5,markeredgecolor='white',markeredgewidth=1.5)
                ax.text(1.29,y-i,f'{delta:.2f}',transform=ax.get_yaxis_transform(),ha='right',va='center')
        with path.open('xb') as out:
            fig.savefig(out,format='pdf',metadata={'CreationDate':None})


def render_full(stats):
    mus=('bge','bridge','chain','set','tree','verify')
    lines=[wide_row('Full MuSiQue dev',['BGE + count',*(r'\textbf{'+a.title()+'}' for a in mus[1:])])]
    panels=[stats['verify'] if a in ('set','tree','verify') else stats['chain'] for a in mus]
    lines.append(metric_row('Passage EM / F1 (2,417)',[p['means'][a][0] for a,p in zip(mus,panels,strict=True)]))
    answers=[None if a=='bge' else p['answers']['means'][a]['average'] for a,p in zip(mus,panels,strict=True)]
    lines.append(metric_row('Answer EM / F1 (64)',answers))
    lines.append(r'\midrule')
    hot={'bge':'BGE','bridge':r'\textbf{Bridge}','local':'Local head','greedy':'Greedy',
         'beam':'Ordered (4)','chain':r'\textbf{Chain}'}
    lines.append(wide_row('Full HotpotQA dev',hot.values()))
    lines.append(metric_row('Passage EM / F1 (7,405)',[stats['hot_pairs']['means'][a] for a in hot]))
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--summary',type=Path)
    cli.add_argument('--full-table',type=Path,help='Write the full-split appendix table to a new file')
    cli.add_argument('--paired-table',type=Path,help='Write the paired fixed-budget contrasts to a new file')
    cli.add_argument('--replacement-table',type=Path,help='Write coverage changes by replacement count')
    cli.add_argument('--scoring-table',type=Path,help='Write the conditional score replay counts')
    cli.add_argument('--coverage-figure',type=Path,help='Plot the paired coverage contrasts as a new PDF')
    args=cli.parse_args()
    stats=summarize(*(read(HERE/(f+'.json')) for f in ('main_routes','main_results','bridge_routes','bridge_results','lazy_routes')))
    if args.summary:
        e.save(args.summary,stats)
    if args.coverage_figure:
        coverage_figure(stats,args.coverage_figure)
    for path,formatter in [(args.full_table,render_full),(args.paired_table,render_contrasts),
                           (args.replacement_table,render_replacements),(args.scoring_table,render_scoring)]:
        if path:
            with path.open('x',encoding='utf8') as output:
                output.write(formatter(stats))
    print(render(stats),end='')
