"""Offline checks of set rankings, matched outcomes and inference-only interventions."""
from pathlib import Path
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_report as sr
from set_eval import d,e,align,panel,ARMS


class SetStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=sr.archive()
        cls.slates=align(cls.data['plan'],cls.data['routes'])
        cls.stats=sr.summary()

    def test_selection(self):
        p=self.data['plan']
        self.assertEqual(p['split']['fit'],[14045,3777,793])
        self.assertEqual(p['split']['validation'],[128]*3)
        self.assertEqual(p['split']['blocked'],441)
        self.assertEqual(p['choice']['weights'],[.2,0.,.5])
        self.assertEqual(np.shape(p['params']['w']),(11,3))
        self.assertEqual(self.stats['candidates'],14897856)
        self.assertEqual(set(ARMS),set(sr.NAMES))
        for row in self.data['routes']['rows']:
            self.assertEqual(set(row),{'uid','n','sets'})

    def test_counts(self):
        s=self.stats
        self.assertEqual(s['counts']['set'],[[1192,57,3],[107,503,150],[1,102,302]])
        self.assertEqual(s['correct']['set'],[972,400,164])
        self.assertEqual(s['correct']['chain'],[896,333,71])
        self.assertEqual(sum(len(x['set'])!=len(x['chain']) for x in self.slates.values()),437)
        for a in ARMS:
            self.assertEqual(sum(s['correct'][a]),round(s['means'][a][0][0]*2417))
            np.testing.assert_allclose(np.average(s['means'][a][1:4],axis=0,weights=[1252,760,405]),s['means'][a][0])

    def test_factorial_comparison(self):
        diffs=self.stats['diffs']
        for i in (0,1):
            get=lambda a:diffs[a][i]['delta']
            self.assertAlmostEqual(get('count')+get('ranking'),get('set-chain'))
            self.assertAlmostEqual(get('ranking'),(get('rank-chain')+get('set-size'))/2)
            self.assertAlmostEqual(get('interaction'),get('set-rank')-get('size-chain'))
        self.assertEqual(self.stats['root']['n'],1749)
        self.assertGreater(self.stats['root']['ci'][0][0],0)

    def test_controls(self):
        for name,w,l in [('chain',358,122),('uniform',93,46),('no_pair',202,33),('no_path',41,57)]:
            v=self.stats['diffs']['set-'+name][0]
            self.assertEqual((v['wins'],v['losses'],v['ties']),(w,l,2417-w-l))
        for v in self.stats['diffs']['set-no_path']:
            self.assertLess(v['ci'][0],0)
            self.assertGreater(v['ci'][1],0)
        self.assertEqual(self.stats['changed_sets']['uniform'],299)

    def test_stability(self):
        s=self.stats['stability']
        self.assertEqual(s['total'],[2417,2118,593,1146])
        self.assertEqual([r[-1] for r in s['by_size']],[738,288,120])
        self.assertLess(s['spread'],.00005)
        self.assertEqual(sum(len(v['set'])==2 and v['set']!=v['uniform'] for v in self.slates.values()),125)

    def test_corruption(self):
        row=self.data['support']['rows'][0]
        for wrong,error in [([0,.123],'passage F1'),([1,0.],'passage EM')]:
            bad=dict(row,scores=dict(row['scores'],set=wrong))
            with self.assertRaisesRegex(ValueError,error):
                sr.check_grade(self.slates[row['uid']],bad)
        with self.assertRaisesRegex(ValueError,'rankings drift'):
            align(self.data['plan'],dict(self.data['routes'],rows=[]))

    def test_sample(self):
        inputs=panel(self.slates,'answers')[0]
        extra=panel(self.slates,'changed')[0]
        self.assertTrue(inputs.keys().isdisjoint(extra))
        self.assertEqual(d.digest(list(extra)),'1d9ca04b1798253098863d65426f88bbad497f54b6d2340195209117401e5c87')
        for subset,expected in [(inputs,[53,7,4]),(extra,[23,57,48])]:
            sizes=[r['size'] for r in self.data['support']['rows'] if r['uid'] in subset]
            self.assertEqual(np.bincount(sizes)[2:].tolist(),expected)
        self.assertEqual(self.stats['answers']['changed'],15)
        self.assertEqual(self.stats['changed']['changed'],128)

    def test_reader_pairs(self):
        for tag,w,l,total,new in [('answers',8,2,100,30),('changed',43,21,256,223)]:
            s=self.stats[tag]
            for m in e.MODELS:
                self.assertEqual((s['calls'][m]['total'],s['calls'][m]['new']),(total,new))
            f=s['diffs']['chain']['f1']
            self.assertEqual([f[k] for k in ('wins','losses','ties')],[w,l,s['n']-w-l])
            self.assertAlmostEqual(f['delta'],s['means']['set']['average'][1]-s['means']['chain']['average'][1])
        self.assertEqual(self.stats['answers']['flips'],[104,1024])
        self.assertEqual(self.stats['changed']['diffs']['chain']['n_valid'],126)

    def test_table(self):
        folder=HERE/'tables'
        body=sr.render(self.stats)
        self.assertEqual(body.encode(),(folder/'sets.tex').read_bytes())
        self.assertEqual(body.count(' & '),80)
        self.assertIn(r'\textbf{Set} & 63.55 / 87.29',body)
        self.assertIn('Set w/o path & 64.21 / 87.20',body)


if __name__=='__main__':
    unittest.main()
