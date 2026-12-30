"""Check complete development sets and quantify the HotpotQA comparisons offline."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from panel import digest,sha,require,SOURCES,SEED
from compare_routes import read


ORDER=('bge','independent','first','bridge','local','standalone','greedy','beam','chain')


def difference(delta):
    rng=np.random.default_rng(SEED)
    samples=np.concatenate([rng.choice(delta,(100,len(delta))).mean(1) for _ in range(100)])
    return dict(delta=float(delta.mean()),ci=np.quantile(samples,[.025,.975]).tolist(),
                wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()))


def summary():
    ref,paths,results=[read(HERE/(name+'.json')) for name in ('bridge_full_results','chain_hot_routes','chain_hot_scores')]
    require(digest(ref)==results['baseline']=='0345ef56b6a5b89eb5cd67b40e5c0fd10400ffc73dc1da3bbeb942c7e6c7db2a','baseline')
    require(digest(paths)==results['frozen']=='8507898d330d7fcff08d1c6e7b598b463817b2cca8caaccb48f712b58988a1e2','frozen HotpotQA')
    require(digest(results)=='307eb9b3e0fc1637b324839107c0c87cae38ea41b247a94d92fce9f25741ed47','HotpotQA outcomes')
    require(len(paths['rows'])==7405 and sum(x['n'] for x in paths['rows'])==73700,'HotpotQA coverage')
    require(paths['code']==sha(HERE/'chain_hot_eval.py') and paths['fit']['code']==sha(HERE/'chain_hot.py'),'retriever source')
    require(paths['fit']['source']==SOURCES['hot'] and paths['fit']['n']==45224,'HotpotQA training shard')
    require(paths['weights']==read(HERE/'chain_plan.json')['choice']['weights'],'weight transfer')
    require(digest(ref['plan'])=='03006c6a7facd8deb78626fdfb9a6ff38ec1c6552086390fd2391c3058d17679','frozen benchmark')
    require(set(ref['plan']['modules'])=={'bridge.py','bridge_panel.py','bridge_messages.py'},'module list')
    for f,h in ref['plan']['modules'].items():
        require(sha(HERE/f)==h,'module drift')
    require(sha(HERE/'bridge_full.py')==ref['plan']['code'],'benchmark code')
    mus=read(HERE/'main_mus.json')
    require(digest(mus)=='ec710ef623c3ff244bc3097d359d0c292bc5e3c0f72e0611f63ff1e085671f8e','MuSiQue provenance')
    for x,y in zip(ref['rows'][:2417],mus,strict=True):
        require(dict(x,size=y['size'])==y,'MuSiQue scores')
    require(len({x['uid'] for x in ref['rows']})==len(ref['rows'])==9822,'complete ID coverage')
    summary=ref['summary']
    require(set(summary)=={'mus','hot'} and all(set(v)==set(ORDER[:4]) for v in summary.values()),'baseline arms')
    for name in ('mus','hot'):
        for arm,avg in summary[name].items():
            values=[r['scores'][arm] for r in ref['rows'] if r['dataset']==name]
            require(np.array_equal(np.mean(values,0),avg),'wrong means')
    all_rows=[]
    for old,new,y in zip(ref['rows'][2417:],paths['rows'],results['rows'],strict=True):
        require(old['dataset']=='hot' and old['uid']==new['uid']==y['uid'],'question order')
        n=new['n']
        v=old['predictions']|new['predictions']
        require(set(v)==set(y['scores'])==set(ORDER),'HotpotQA methods')
        same={}
        for a,ids in v.items():
            require(len(ids)==2 and 0<=ids[0]<ids[1]<n<=10,'pair budget')
            scores=y['scores'][a]
            em,f1=scores
            require(f1 in (0,.5,1) and em==int(f1==1) and (n>2 or em==1),'pair grade')
            require(same.setdefault(tuple(ids),scores)==scores,'identical pairs')
            if a in old['scores']:
                require(scores==old['scores'][a],'baseline drift')
        all_rows.append([y['scores'][a] for a in ORDER])
    arrays=dict(zip(ORDER,np.array(all_rows).transpose(1,0,2),strict=True))
    diffs={}
    for a,b in [('chain','bridge'),('chain','beam'),('beam','greedy'),('chain','standalone'),('chain','local')]:
        diffs[a+'-'+b]=[difference(x) for x in (arrays[a]-arrays[b]).T]
    return dict(means={a:v.mean(0).tolist() for a,v in arrays.items()},diffs=diffs)


if __name__=='__main__':
    print(summary())
