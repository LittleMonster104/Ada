"""Score-only and synthetic tests; no service or external corpora needed."""
from pathlib import Path
import sys,json,unittest,tempfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import analyze as a
import experiment as e
import panel as d
import senders, sender_stats, controls, alignment
from itertools import permutations


def load(name):
    return json.loads((HERE/(name+'.json')).read_bytes())


class Method(unittest.TestCase):
    def setUp(self):
        self.item=d.Item('Where is Ada from?', tuple((f'Page {j}', f'Ada met link{j}. link{(j+1)%6} left.') for j in range(6)))
        self.ix=e.Search(self.item)

    def test_exclusion(self):
        self.assertEqual(d.sha(HERE/'exclude.txt'),d.EXCLUDE)
        one=d.identifiers(self.item,['42'])
        other=d.Item('Other',(('other','  ADA MET Link0. LINK1 left. '),))
        self.assertEqual(len(one & d.identifiers(other,[])),1)
        self.assertEqual(len(one & d.identifiers(other,['42'])),2)
        self.assertFalse(hasattr(self.item,'support'))

    def test_eligibility(self):
        item=d.Item('q',(('duplicate','test'),)*6)
        self.assertTrue(d.eligible(item,False));self.assertFalse(d.eligible(item,True))
        self.assertFalse(d.eligible(d.Item('q',(('a','x'*2000),)*6),False))

    def test_routes(self):
        self.assertEqual(len(set(e.PAIRS)),3)
        for p in e.PAIRS:
            self.assertTrue(all(r!=s and p[s]==r for r,s in enumerate(p)))
        r=self.ix.variants('sentence')
        self.assertEqual(r['slates']['broadcast'],controls.controls(self.ix)['sub0123'])
        self.assertTrue(all(len(set(v))==4 and v==sorted(v) for v in r['slates'].values()))
        self.ix.local=['','','',''];v=self.ix.variants('sentence')
        self.assertEqual(v['empty'],4);self.assertEqual(v['sets'] if 'sets' in v else len(set(map(tuple,v['slates'].values()))),1)

    def test_roles(self):
        for i in range(4):
            req,options=senders.prompt(self.ix,i)
            self.assertEqual(req['format']['enum'],list(range(len(options)+1)))
            self.assertIn(senders.ROLES[i%2],req['messages'][0]['content'])
            self.assertEqual(json.loads(req['messages'][1]['content'])['title'],self.item.docs[self.ix.first[i//2]][0])
            self.assertEqual(req['options']['num_predict'],12)

    def test_ridge_and_ties(self):
        x=[[0.]*6 for _ in range(3)]
        model=e.fit({'k':{'x':x,'slates':{'p0':[0],'p1':[1],'p2':[1]}}},{'k':d.Gold(frozenset([1]),('ok',))})
        self.assertEqual(model['fixed'],1);self.assertEqual(e.decide(x,model),1)
        self.assertEqual(e.decide(x,dict(model,b=[0]*3,fixed=2)),2)

    def test_parse_and_scores(self):
        m=next(iter(e.MODELS));r=dict(done=True,model=m,prompt_eval_count=50,eval_count=5,done_reason='stop')
        for s in ('null','{}','"  "','unquoted','1'):
            self.assertIsNone(e.parse(m,dict(r,message={'content':s})))
        self.assertIsNone(e.parse(m,dict(r,done_reason='length',message={'content':'"ok"'})))
        self.assertEqual(e.grade('mus',None,['yes']),(0,0))
        self.assertEqual(e.grade('mus','The Bay!',['sea','bay']),(1,1))
        self.assertEqual(e.grade('hot','yes now',['yes']),(0,0))
        self.assertAlmostEqual(e.grade('hot','dog dog',['dog'])[1],2/3)

    def test_seal(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);e.seal(p,'unit',42,True);e.seal(p,'unit',42,False)
            with self.assertRaises(ValueError):e.seal(p,'unit',43,False)
            with self.assertRaises(FileExistsError):e.seal(p,'unit',43,True)

    def test_headroom(self):
        y=[dict(p0=0,p1=1,p2=1),dict(p0=1,p1=1,p2=0)]
        c=[dict(adaptive=1,fixed=0)]*2
        self.assertEqual(a.evaluate(y,c)[0]['gap'],0)
        y[1]['p1']=0
        self.assertEqual(a.evaluate(y,c)[0]['gap'],.5)


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main=load('results');cls.control=load('controls');cls.sender=load('sender_results')
        cls.summary=a.analyze(cls.main,cls.control)
        cls.info,cls.tables=sender_stats.summarize(cls.main,cls.sender)

    def test_pins(self):
        for n,h in self.main['settings']['code'].items():self.assertEqual(d.sha(HERE/n),h)
        self.assertEqual(d.sha(HERE/'controls.py'),self.control['code'])
        self.assertEqual(d.digest(self.main),'6fa51e009b8abb4b8092cfb9315432c862d35a98a3599c05befdb3fd6a35e2b8')
        self.assertEqual(self.main['settings']['sources'],d.SOURCES)

    def test_count(self):
        physical=self.summary['physical']
        self.assertEqual(sum(x['calls'] for x in physical.values()),304)
        self.assertEqual(sum(x['invalid'] for x in physical.values()),3)
        for r in self.main['rows']:
            for obs in r['answers'].values():
                for x in obs.values():
                    if x['invalid']:self.assertEqual((x['em'],x['f1']),(0,0))

    def test_decomposition(self):
        diag=load('diagnostics');totals=[]
        for n in ('hot','mus'):
            for m in e.MODES:
                x=self.summary[n]['retrieval'][m];u=x['means'];best=max(u[f'p{i}'] for i in range(3))
                self.assertAlmostEqual(x['gap']-x['lost']+best-u['fixed'],x['deltas']['fixed']['delta'])
            counts=diag[n]['counts'];dc=x['deltas']['fixed']
            self.assertEqual(x['switches'],counts['switch']);self.assertEqual(dc['wins']+dc['losses'],counts['recall'])
            totals.append([counts[k] for k in ('switch','slate','support_set','recall')]+[dc['wins'],dc['losses']])
        self.assertEqual(list(map(sum,zip(*totals))),[99,45,15,14,6,8])

    def test_tables(self):
        root=HERE/'tables'
        if not root.exists():root=HERE.parent/'source'/'tables'
        for n,t in {**a.render(self.summary),**self.tables}.items():
            self.assertEqual((root/(n+'.tex')).read_text(),t)
        self.assertEqual(json.loads((root/'summary.json').read_bytes()),self.summary)
        self.assertEqual(json.loads((root/'supplement.json').read_bytes()),self.info)

    def test_frequency_vs_alignment(self):
        u=[[0,.2,.5],[1,0,1],[0,.7,.8],[.5,0,.9]];actions=[0,1,1,2]
        exact=sum(sum(u[i][a] for i,a in enumerate(p))/4 for p in permutations(actions))/24
        self.assertAlmostEqual(alignment.compare(u,actions,1)['mixture'],exact)
        info,body=alignment.build(self.main,self.sender)
        root=HERE/'tables'
        if not root.exists():root=HERE.parent/'source'/'tables'
        self.assertEqual((root/'alignment.tex').read_text(),body)
        self.assertEqual(json.loads((root/'alignment.json').read_bytes()),info)
        self.assertEqual(d.digest(self.sender),'05e82bb57d5b5e647c544b9feafea9a6581895c80626b72690da591ba58dad83')

    def test_sender(self):
        for n in ('hot','mus'):
            for phase,size in [('fit',96),('eval',128)]:
                bill=self.sender['cost'][phase+'_'+n]
                self.assertLessEqual(bill['invalid']+bill['abstain'],4*size)
                self.assertTrue(4*size<=bill['generated']<=48*size)
            self.assertEqual(self.info[n]['n'],128)


if __name__=='__main__':unittest.main()
