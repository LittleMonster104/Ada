"""Tests for the extensions. No raw data, Ollama or embedding model needed."""
import json,sys,unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import robustness as r,validation as v,experiment as e,panel as d,receivers as m

class DiagnosticTests(unittest.TestCase):
    def test_sender_failures(self):
        for content,reason,want in [('1','stop','selected'),('0','stop','abstain'),('2','stop','invalid'),('1','length','invalid'),('true','stop','invalid'),('bad','stop','invalid')]:
            ans=dict(model=v.s.MODEL,done=True,message={'content':content},prompt_eval_count=10,eval_count=2,done_reason=reason)
            text,flag=v.decode(ans,['first'])
            self.assertEqual(flag,want);self.assertEqual(text,'first' if want=='selected' else '')

    def test_headroom(self):
        # The two identical-row resamples must reselect the best fixed action.
        u=np.array([[1.,0.,0.],[0.,1.,0.]])
        h=r.headroom(u,np.array([0,1]));self.assertEqual(h['H'],.5);self.assertEqual(h['Hci'],[0,.5]);self.assertEqual(h['Lci'],[0,0])
        self.assertEqual(r.headroom(np.array([[1.,1.,0.],[0.,1.,1.]]),np.array([0,1]))['H'],0)

    def test_models(self):
        x=np.ones((3,3,6));u=np.array([[0.,1.,0.]]*3)
        for kind in ('linear','quadratic','rbf'):
            a,f=r.learn(x,u,x,kind=kind);self.assertEqual(f,1);self.assertTrue((a==1).all())

    def test_sufficient_margin(self):
        z=np.array([[3.,2.,1.,0.],[3.,1.5,1.5,0.],[3.,2.4,1.4,0.]])
        self.assertFalse(m.margin(z,0,1)['certificate']);self.assertTrue(m.margin(z,0,2)['certificate'])
        rng=np.random.default_rng(4)
        for _ in range(1000):
            z=rng.random((2,9));z[1]=z[0]+.04*z[1]
            if m.margin(z,0,1)['certificate']:self.assertEqual(set(z[0].argsort()[-2:]),set(z[1].argsort()[-2:]))

    def test_lexical_and_dense(self):
        ix=e.Search(d.Item('Which person?',tuple((f'Page {i}',f'Person {i}. Link to {i+1}.') for i in range(8))))
        lex,z=m.rank(ix,m.get_edges(ix));orig=ix.variants('sentence')
        for k,a in lex['slates'].items():self.assertEqual(orig['slates'][k],a)
        self.assertEqual(lex['x'],orig['x'])
        allvec={s:np.array([0.,1.]) for row in [ix.local,*m.strings(ix)] for s in row}
        _,z=m.rank(ix,m.get_edges(ix,allvec));self.assertTrue((z[0]==z[1]).all() and (z[1]==z[2]).all())

class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary,cls.tables=r.allresults()

    def test_archived_reports(self):
        for key,expected in [('extension','d2bfad57880742a9064d0c51c7d0148e96b4fc9eb1334b4f2c5aaa1b2eb72704'),
                             ('receivers','2b6e1fd405c8730f1b41c1e09862549d9388a26507a0e1cc782f89b134faadcc')]:
            self.assertEqual(d.digest(r.read(key)),expected)

    def test_switch_to_answer(self):
        original=r.read('extension')['rows'];dev=r.read('replication')['rows']
        panels=[[x for x in original if x['dataset']==name] for name in ('hot','mus')]+[dev]
        self.assertEqual(len({x['uid'] for x in original+dev}),384)
        for rows,expected in zip(panels,[(47,12,1,76,75),(39,20,3,15,16),(30,17,7,16,17)],strict=True):
            pairs=[tuple(x['scores']['p'+str(x['choices'][k])] for k in ('fixed','adaptive')) for x in rows]
            self.assertEqual((sum(x['choices']['fixed']!=x['choices']['adaptive'] for x in rows),
                              sum(f['call']!=a['call'] for f,a in pairs),sum(f['f1']!=a['f1'] for f,a in pairs),
                              sum(f['em'] for f,a in pairs),sum(a['em'] for f,a in pairs)),expected)
            if rows is dev:
                # Rows: recall decreases, ties, increases. Columns: same ordering for F1.
                change=np.zeros((3,3),int)
                for f,a in pairs:
                    cell=tuple(1+int(np.sign(a[k]-f[k])) for k in ('recall','f1'))
                    change[cell]+=1
                self.assertEqual(change.tolist(),[[2,1,0],[2,116,0],[1,4,2]])
                means=[np.mean([x['scores'][k]['recall'] for x in rows]) for k in ('p0','p1','p2')]
                self.assertEqual(int(np.argmax(means)),0)
                self.assertAlmostEqual(100*(np.mean([a['recall'] for f,a in pairs])-max(means)),0.26041666666667)

    def test_prior_alignment(self):
        old=r.read('sender_results')['rows'];new=r.read('extension')['rows']
        for x,y in zip(old,new,strict=True):
            self.assertEqual(x['uid'],y['uid']);self.assertEqual(x['dataset'],y['dataset'])
            for k in ('adaptive','fixed'):self.assertEqual(x[k],y['choices'][k])
            for k in v.ARMS[:-1]:self.assertEqual(x['scores'][k],y['scores'][k]['recall'])

    def test_replication(self):
        rep=r.read('replication');self.assertEqual(rep['config']['order'],v.ORDER)
        self.assertEqual(d.digest(rep),'3858938a0dbd45aa5cd6050a6ee9af4342d8bacccb7cff4586df226965767ced')
        self.assertEqual(len({x['uid'] for x in rep['rows']}),128)
        self.assertTrue(all(x['strict']==(x['i']<24) and x['strict']!=x['prior_title'] for x in rep['rows']))
        self.assertTrue(all(x['choices']['fixed']==2 for x in rep['rows']))
        self.assertEqual(sum(x['scores']['p2']['recall']!=x['scores']['p'+str(x['choices']['adaptive'])]['recall'] for x in rep['rows']),10)

    def test_original(self):
        for n,signal in [('hot',18),('mus',13)]:
            z=self.summary['offline'][n];self.assertEqual(z['lexical']['informative'],signal)
            diag=r.read('diagnostics')[n]['counts'];self.assertEqual(z['lexical']['changed'],diag['slate'])
            self.assertEqual(z['strata']['Duplicate']['n'],diag['both_duplicate'])
            self.assertEqual(z['lexical']['switch'],diag['switch'])
            self.assertEqual(sum(z['bootstrap']['fixed_counts']),1000)
            for mode in ('lexical','dense'):
                a=z[mode];self.assertLessEqual(a['certified'],a['switch']-a['changed'])
                self.assertAlmostEqual(a['adaptive']-a['fixed'],a['delta'])

    def test_tables(self):
        root=HERE/'tables'
        if not root.exists():root=HERE.parent/'source'/'tables'
        for k,val in self.tables.items():self.assertEqual((root/(k+'.tex')).read_text(),val)
        self.assertEqual(json.loads((root/'validation.json').read_bytes()),self.summary)

if __name__=='__main__':unittest.main()
