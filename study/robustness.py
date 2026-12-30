"""Score-only analysis. No model calls, no tuning on held-out questions."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from panel import require,sha,digest,SEED
from experiment import PLAN,MODES,MODELS,save,decide
from analyze import contrast
from alignment import compare


def read(key):return json.loads((HERE/(key+'.json')).read_bytes())
def pp(v):return f'{v*100:.2f}'
def ci(v):return '['+', '.join(pp(x) for x in v)+']'
def line(name,*values):return ' & '.join(map(str,(name,*values)))+r' \\'
def wlt(c):return '/'.join(str(c[k]) for k in ('wins','losses','ties'))
def matrix(records):return np.array([[r['recall'][f'p{j}'] for j in range(3)] for r in records])
def pick(u,c):return u[np.arange(len(u)),c]
def act(rows,arm):return np.array([r['choices'][arm] for r in rows])


def headroom(u,a):
    oracle=u.max(1);chosen=pick(u,a)
    indices=np.random.default_rng(SEED).integers(0,len(a),size=(10000,len(a)))
    # Select the best fixed action anew in every paired resample.
    bh=oracle[indices].mean(1)-u[indices].mean(1).max(1)
    bl=(oracle-chosen)[indices].mean(1)
    return dict(H=float(oracle.mean()-u.mean(0).max()),L=float((oracle-chosen).mean()),
                Hci=np.quantile(np.maximum(0,bh),[.025,.975]).tolist(),Lci=np.quantile(bl,[.025,.975]).tolist())


def learn(x,u,test,penalty=1,kind='linear'):
    # Replicate the original fixed action and intercepts. For the kernel fit,
    # remove per-question and per-action means in feature space before ridge.
    uc=u-u.mean(1,keepdims=True);b=uc.mean(0);fixed=int(b.argmax()); y=(uc-b).ravel()
    if kind=='rbf':
        n=len(x);x=x.reshape(-1,6);z=test.reshape(-1,6)
        scale=x.std(0);scale[scale<1e-8]=1
        def kernel(z):
            return np.exp(-np.square((z[:,None,:]-x[None,:,:])/scale).mean(axis=2))
        def center(k):
            a=k.reshape(n,3,-1);a=a-a.mean(1,keepdims=True);return (a-a.mean(0)).reshape(n*3,-1)
        k=kernel(x);kc=center(center(k).T).T
        dual=np.linalg.solve(kc+np.eye(len(y))*penalty,y)
        raw=(kernel(z)@dual).reshape(-1,3)
        scores=b+raw-(k@dual).reshape(n,3).mean(axis=0)
        a=[max(range(3),key=lambda j:(s[j],j==fixed,-j)) for s in scores]
    else:
        if kind=='quadratic':
            i,j=np.triu_indices(6)
            augment=lambda v:np.concatenate([v,v[:,:,i]*v[:,:,j]],axis=2)
            x=augment(x);test=augment(test)
        xc=x-x.mean(1,keepdims=True);mx=xc.mean(0);X=(xc-mx).reshape(-1,x.shape[2]);w=np.linalg.solve(X.T@X+penalty*np.eye(X.shape[1]),X.T@y)
        model=dict(w=w.tolist(),b=(b-mx@w).tolist(),fixed=fixed)
        a=[decide(r,model) for r in test]
    return np.array(a),fixed


def compare_fits(tr,ev):
    x=np.array([r['x'] for r in tr]);u=matrix(tr);test=np.array([r['x'] for r in ev]);v=matrix(ev)
    out={}
    for key,n,lam,kind in [('24',24,1,'linear'),('48',48,1,'linear'),('96',96,1,'linear'),('0.1',96,.1,'linear'),('10',96,10,'linear'),('Quad',96,1,'quadratic'),('RBF',96,1,'rbf')]:
        a,f=learn(x[:n],u[:n],test,lam,kind)
        if key=='96':require(np.array_equal(a,act(ev,'adaptive')) and np.all(act(ev,'fixed')==f),'ridge drift')
        out[key]=dict(n=n,informative=int((np.ptp(u[:n],axis=1)>0).sum()),fixed=f,adaptive=float(pick(v,a).mean()),
                      switches=int((a!=f).sum()),**contrast(pick(v,a),v[:,f]))
    # Refit on 1,000 resampled training sets; evaluate on the same held-out questions.
    eq=[];diff=[];fix=[];original=act(ev,'adaptive')
    for idx in np.random.default_rng(SEED).integers(0,len(x),(1000,len(x))):
        a,f=learn(x[idx],u[idx],test);eq.append(np.mean(a==original));fix.append(f);diff.append(np.mean(pick(v,a)-v[:,f]))
    return out,dict(agreement=float(np.mean(eq)),fixed_counts=np.bincount(fix,minlength=3).tolist(),
                    delta_range=np.quantile(diff,[.025,.975]).tolist())


def stats(rec):
    u=matrix(rec);a=act(rec,'adaptive');f=act(rec,'fixed');r=pick(u,a);base=pick(u,f)
    switch=a!=f;changed=np.array([row['changed'] for row in rec]);cert=np.array([row['certificate'] for row in rec]);require(not (cert&changed).any(),'margin')
    return dict(n=len(u),switch=int(switch.sum()),changed=int(changed.sum()),certified=int((switch&cert).sum()),sensitive=int((np.ptp(u,axis=1)>0).sum()),
                fixed=float(base.mean()),adaptive=float(r.mean()),self=float(np.mean([x['recall']['self'] for x in rec])),
                broadcast=float(np.mean([x['recall']['broadcast'] for x in rec])),**contrast(r,base),**headroom(u,a))


def offline():
    rep=read('receivers');main=read('results');require(rep['code']==sha(HERE/'receivers.py') and rep['plan']==PLAN,'receivers')
    require(len(rep['rows'])==len(set(r['uid'] for r in rep['rows']))==448,'panel')
    report={};tables={k:[] for k in ('receiver','policy','margin','strata','reader_self')}
    for name,tag in [('hot','H'),('mus','M')]:
        tr,ev=([r for r in rep['rows'] if r['dataset']==name and r['phase']==phase] for phase in ('fit','eval'))
        require(len(tr)==96 and len(ev)==128,'sizes')
        ref=[r for r in main['rows'] if r['dataset']==name];require([r['uid'] for r in ref]==[r['uid'] for r in ev],'ids')
        study=report[name]={'strata':{},'self':{}}
        for field,text in [('lexical','Lexical'),('dense','MiniLM')]:
            train=[x[field] for x in tr];test=[x[field] for x in ev]
            data=study[field]=stats(test);data['informative']=int((np.ptp(matrix(train),axis=1)>0).sum())
            tables['receiver'].append(line(tag+' / '+text,data['informative'],data['switch'],pp(data['self']),pp(data['broadcast']),pp(data['fixed']),pp(data['adaptive']),pp(data['delta']),ci(data['ci']),wlt(data)))
            tables['margin'].append(line(tag+' / '+text,data['sensitive'],data['switch'],data['switch']-data['changed'],data['certified'],pp(data['H']),ci(data['Hci']),pp(data['L']),ci(data['Lci'])))
        train=[x['lexical'] for x in tr];test=[x['lexical'] for x in ev]
        study['signal']={m:sum(len(set(x['compressed'][m]))>1 for x in tr) for m in MODES[:2]}
        study['policy'],study['bootstrap']=compare_fits(train,test)
        gaps=np.array([x['gap'] for x in test]);split=float(np.median(gaps));study['median_gap']=split
        red=np.array([x['redundant'] for x in ev]);sz=np.array([x['support'] for x in ev])
        masks={'Duplicate':red,'Other':~red,'Low margin':gaps<=split,'High margin':gaps>split}
        if name=='mus':masks.update({'2 supports':sz==2,'3--4 supports':sz>=3})
        for label,mask in masks.items():
            z=study['strata'][label]=stats([v for v,ok in zip(test,mask) if ok]);tables['strata'].append(line(tag+' / '+label,z['n'],z['sensitive'],z['switch'],z['changed'],wlt(z)))
        for model,size in zip(MODELS,('3B','9B')):
            rows=[r for r in ref if r['answers']];obs=[r['answers'][model] for r in rows];auto=act([r['modes']['sentence'] for r in rows],'adaptive')
            dx=study['self'][model]=contrast([a[f'p{j}']['f1'] for a,j in zip(obs,auto)],[a['self']['f1'] for a in obs])
            tables['reader_self'].append(line(tag+' / '+size,pp(dx['delta']),ci(dx['ci']),wlt(dx)))
    for key,label in zip(report['hot']['policy'],['Linear, 24','Linear, 48','Linear, 96','Penalty 0.1','Penalty 10','Quadratic','RBF']):
        columns=[]
        for n in ('hot','mus'):
            x=report[n]['policy'][key];columns.extend([x['informative'],pp(x['adaptive']),pp(x['delta']),ci(x['ci'])])
        tables['policy'].append(line(label,*columns))
    return report,tables


def results(rows):
    out={};fixed=act(rows,'fixed');auto=act(rows,'adaptive')
    require(len(set(fixed))==1,'nonconstant comparator');out['n']=len(rows);out['switch']=int(sum(auto!=fixed))
    for metric in ('recall','em','f1'):
        cols={k:np.array([r['scores'][k][metric] for r in rows]) for k in rows[0]['scores']}
        mat=np.stack([cols[f'p{i}'] for i in range(3)],1)
        cols.update(adaptive=pick(mat,auto),fixed=pick(mat,fixed))
        dx={k:contrast(cols['adaptive'],v) for k,v in cols.items() if k!='adaptive'}
        out[metric]=dict(means={k:float(v.mean()) for k,v in cols.items()},vs=dx,alignment=compare(mat,auto,int(fixed[0])))
    complete=[r for r in rows if not any(a['invalid'] for a in r['scores'].values())]
    out['valid_n']=len(complete)
    if complete:
        u=np.array([[r['scores'][f'p{i}']['f1'] for i in range(3)] for r in complete]);out['valid_delta']=float(np.mean(pick(u,act(complete,'adaptive'))-pick(u,act(complete,'fixed'))))
    return out


def llm():
    report={};tables={'pipeline':[],'replicate':[]};old=read('sender_results')
    for stage in ('extension','replication'):
        t=read(stage);rows=t['rows'];require(t['config']['stage']==stage and t['config']['prior']==digest(old),'configuration')
        for file,h in t['config']['source'].items():require(sha(HERE/file)==h,'source changed')
        bill={}
        for r in rows:
            for x in r['scores'].values():
                require(bill.setdefault(x['call'],(r['uid'],x))==(r['uid'],x),'cache conflict')
                if x['invalid']:require(x['em']==x['f1']==0,'invalid treatment')
        require(len(bill)==t['cost']['reader']['calls'],'charge')
        for k in ('prompt','output','invalid'):require(sum(x[k] for _,x in bill.values())==t['cost']['reader'][k],'reader bill')
        if stage=='extension':
            require([x['uid'] for x in rows]==[x['uid'] for x in old['rows']],'original question alignment')
            groups=[('H',[r for r in rows if r['dataset']=='hot']),('M',[r for r in rows if r['dataset']=='mus'])]
        else:
            require(len(rows)==128 and sum(x['strict'] for x in rows)==24 and t['cost']['sender']['calls']==512,'replication')
            groups=[('M-dev',rows),('Strict',[x for x in rows if x['strict']]),('Added',[x for x in rows if not x['strict']])]
        for label,subset in groups:
            z=report[label]=results(subset);z['prior_title']=sum(x['prior_title'] for x in subset)
            if label not in ('Strict','Added'):
                vals=z['f1']['means'];diff=z['f1']['vs']['fixed']
                tables['pipeline'].append(line(label,*[pp(vals[k]) for k in ('bm25','self','broadcast','fixed','adaptive')],pp(diff['delta']),ci(diff['ci']),wlt(diff),pp(z['em']['means']['adaptive'])))
            if stage=='replication':
                vals=z['recall']['means'];diff=z['recall']['vs']['fixed'];ma=z['recall']['alignment']
                tables['replicate'].append(line(label,z['n'],z['switch'],pp(vals['self']),pp(vals['fixed']),pp(vals['adaptive']),pp(diff['delta']),ci(diff['ci']),wlt(diff),pp(ma['alignment'])))
    return report,tables


def allresults():
    off,tab=offline();models,added=llm();return dict(offline=off,models=models),{k:'\n'.join(v)+'\n' for k,v in {**tab,**added}.items()}

if __name__=='__main__':
    if '--offline' in sys.argv:
        info,tbl=offline()
        for k,v in tbl.items():print(k,*v,sep='\n')
        for k,v in info.items():print(k,v['signal'],v['bootstrap'],v['median_gap'])
    else:
        info,tbl=allresults()
        for k,v in tbl.items():print(k,v)
        if len(sys.argv)>1:
            path=Path(sys.argv[1]);path.mkdir(exist_ok=True)
            for key,text in tbl.items():
                with (path/(key+'.tex')).open('x') as f:f.write(text)
            save(path/'validation.json',info)
