"""Offline reproducibility and matched comparison checks for the two MuSiQue extensions."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import span_report as r
from span_report import span,ve,d,e


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree=r.archive('span',r.TREE)
        cls.verifier=r.archive('verify',r.VERIFY)
        cls.t=r.tree_summary()
        cls.v=r.verify_summary()

    def test_grouped_calibration(self):
        p=self.tree['plan']
        self.assertEqual(p['groups']['components'],42)
        self.assertEqual(np.sum(p['groups']['counts'],0).tolist(),[128]*3)
        self.assertEqual(p['groups']['digest'],'36f7dedd862d8aa613ce9f42bdd9063b96432c6047b5991c641d9c32cede7c84')
        self.assertEqual(p['oof_correct'],dict(old=329,cross=329,question=333,both=338))
        self.assertEqual(p['selected'],'both')
        self.assertEqual(p['choice']['weights'],[0.,.5,.5])
        self.assertEqual(len(self.verifier['plan']['trials']),324)

    def test_tree_interventions(self):
        self.assertEqual(self.t['hits']['tree'],[981,419,166])
        self.assertEqual(self.t['hits']['rank'],[985,413,186])
        self.assertEqual(self.t['counts']['tree'],[[1193,58,1],[111,519,130],[0,134,271]])
        self.assertEqual(self.t['changes']['set'],393)
        for a,w,l in [('set',117,87),('title',48,26),('no_span',51,21),('uniform',69,44),('size',64,25)]:
            diff=self.t['diffs'][a][0]
            self.assertEqual((diff['wins'],diff['losses']),(w,l))
        self.assertLess(self.t['groups']['set']['ci'][0][0],0)
        self.assertGreater(self.t['diffs']['set'][0]['ci'][0],0)

    def test_tree_readers(self):
        for tag,n,total,new,changed in [('answers',64,122,48,6),('sample',128,148,148,20)]:
            g=self.t[tag]
            self.assertEqual(g['n'],n)
            self.assertEqual(g['diffs']['set']['changed'],changed)
            for m in e.MODELS:
                self.assertEqual((g['calls'][m]['total'],g['calls'][m]['new']),(total,new))
            lo,hi=g['diffs']['set']['f1']['ci']
            self.assertTrue(lo<0<hi)

    def test_sampling(self):
        excluded={x['uid'] for name in ('set_answers','set_changed') for x in r.read(HERE/(name+'.json'))['rows']}
        all_ids={x['uid'] for x in self.tree['routes']['rows']}
        sample=sorted(all_ids-excluded,key=lambda k:d.digest(['tree-sample',k]))[:128]
        self.assertEqual(len(all_ids-excluded),2225)
        self.assertEqual(d.digest(sample),'5831222d7473c334d426ec50c0a459d000611d78619cc3329b0b2d6f7809670c')
        for data in (self.tree,self.verifier):
            self.assertEqual(sample,[x['uid'] for x in data['sample']['rows']])
            counts=[x['size'] for x in data['support']['rows'] if x['uid'] in sample]
            self.assertEqual(np.bincount(counts)[2:].tolist(),[63,37,28])

    def test_retrieval_aggregation(self):
        for stats,method in [(self.t,'tree'),(self.v,'verify')]:
            for a,means in stats['means'].items():
                self.assertAlmostEqual(means[0][0],sum(stats['hits'][a])/2417)
                np.testing.assert_allclose(means[0],np.average(means[1:4],axis=0,weights=[1252,760,405]))
                self.assertEqual(np.sum(stats['counts'][a],axis=1).tolist(),[1252,760,405])
                if a!=method:
                    for j,diff in enumerate(stats['diffs'][a]):
                        self.assertAlmostEqual(diff['delta'],stats['means'][method][0][j]-means[0][j])
                        self.assertEqual(sum(diff[k] for k in ('wins','losses','ties')),2417)

    def test_inputs(self):
        for x,y in zip(self.tree['routes']['rows'],self.verifier['routes']['rows'],strict=True):
            self.assertEqual(set(x),{'uid','n','sets'})
            self.assertEqual(set(y),{'uid','n','sets','shortlist'})
            self.assertEqual(x['uid'],y['uid'])
            self.assertEqual(x['sets']['size'],x['sets']['no_tree'])
            self.assertEqual(len({i for group in y['shortlist'] for i in group}),12)
            for a in ('set','tree','rank'):
                self.assertEqual(x['sets'][a],y['sets'][a])
            for arm,seq in y['sets'].items():
                if arm!='set':
                    self.assertIn(seq,[ve.SETS[j] for j in y['shortlist'][len(seq)-2]])

    def test_reader_identity(self):
        for tag in ('answers','sample'):
            for arm in ('tree','set'):
                self.assertEqual(self.v[tag]['means'][arm],self.t[tag]['means'][arm])
                diff=self.v[tag]['diffs'][arm]
                self.assertAlmostEqual(diff['f1']['delta'],self.v[tag]['means']['verify']['average'][1]-self.v[tag]['means'][arm]['average'][1])
                self.assertGreaterEqual(diff['f1']['ties'],self.v[tag]['n']-diff['changed'])
            self.assertEqual(self.t[tag]['n'],self.v[tag]['n'])

    def test_full_reader_difference(self):
        result=self.v['paired']
        self.assertEqual(result['n'],170)
        self.assertEqual(result['n_valid'],2412)
        self.assertEqual([result['f1'][k] for k in ('wins','losses','ties')],[50,27,2340])
        self.assertAlmostEqual(result['f1']['delta'],.00532251992264738)
        self.assertGreater(result['f1']['ci'][0],0.)
        self.assertEqual(result['em']['ci'][0],0.)
        self.assertEqual([result['calls'][m]['new'] for m in e.MODELS],[269,269])
        obs={x['uid']:x['scores'] for data in [self.verifier['answers'],self.verifier['sample'],r.read(HERE/'verify_paired.json')] for x in data['rows']}
        for metric in ('em','f1'):
            total=0.
            for row in self.verifier['routes']['rows']:
                if row['sets']['tree']!=row['sets']['verify']:
                    p=obs[row['uid']]
                    total+=sum(p['verify'][m][metric]-p['tree'][m][metric] for m in e.MODELS)/2
            self.assertAlmostEqual(total/2417,result[metric]['delta'])

    def test_corrupt_archive(self):
        routes=deepcopy(self.verifier['routes'])
        routes['rows'][0]['shortlist'][0][0]=-1
        with self.assertRaisesRegex(ValueError,'shortlist'):
            ve.align(self.verifier['plan'],routes)
        trial=deepcopy(self.tree['support']['rows'][0])
        trial['scores']['tree']=[0,.123]
        with self.assertRaisesRegex(ValueError,'passage F1'):
            r.check_score(self.tree['routes']['rows'][0]['sets'],trial)

    def test_tables(self):
        folder=HERE/'tables'
        for name,stats,labels in [('trees',self.t,r.TREE_NAMES),('verify',self.v,r.VERIFY_NAMES)]:
            text=r.render(stats,labels)
            self.assertEqual(text.encode(),(folder/(name+'.tex')).read_bytes())
            self.assertEqual(text.count(' & '),72)
            self.assertIn(r'\textbf{',text.splitlines()[-1])


if __name__=='__main__':
    unittest.main()
