"""Check the frozen comparison without research files or model calls."""
import sys
import unittest
from itertools import product
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import routing_report as report
import matched_routing as routing
from routing_curve import MODES,SIZES
from routing_readers import components
from sender_depth import read,d,e


class Routing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.comparisons=read(HERE/'routing_comparisons.json')
        cls.fresh=read(HERE/'routing_holdout.json')
        cls.answers=read(HERE/'routing_answers.json')
        cls.curves=read(HERE/'routing_curve.json')
        cls.groups=report.panels(cls.comparisons,cls.fresh,cls.answers)
        cls.tables,cls.stats=report.report()

    def test_lock(self):
        plan=self.fresh['plan']
        self.assertEqual(d.digest(plan),'192ee6190cc0e757566a5652478567bd63c6b0fae8120af54c0afc421c088c5c')
        self.assertEqual(d.digest(self.fresh['predictions']),'f16d53e1b4a12335d5c21151347063fe6b19f188b6102f7c43b444f40471627b')
        for name,expected in plan['code'].items():
            self.assertEqual(d.sha(HERE/name),expected)
        self.assertEqual(plan['arms'],list(routing.ARMS))
        self.assertEqual(plan['source'],routing.TRAIN)
        self.assertEqual(self.answers['plan']['slates'],d.digest({r['uid']:r['slates'] for r in self.answers['rows']}))
        self.assertEqual(self.answers['plan']['models'],e.MODELS)
        self.assertEqual(self.answers['plan']['options'],e.OPTIONS)

    def test_arms(self):
        for rows,gold,_ in self.groups.values():
            for r,g in zip(rows,gold,strict=True):
                s=r['slates']
                self.assertEqual(set(s),set(report.ARMS))
                self.assertEqual(s['bridge'],sorted(np.argsort(-np.asarray(r['upper']),kind='stable')[:4].tolist()))
                self.assertEqual(s['independent'],sorted(np.argsort(-np.asarray(r['local']),kind='stable')[:4].tolist()))
                for seq in [g,*s.values()]:
                    self.assertEqual(seq,sorted(set(seq)))
                    self.assertTrue(0<=seq[0]<=seq[-1]<len(r['local']))
                self.assertTrue(all(len(v)==4 for v in s.values()))
                ceiling=set(report.oracle(r,g))
                self.assertTrue(all(len(ceiling.intersection(g))>=len(set(s[a]).intersection(g)) for a in ('bridge','independent','first','single')))

    def test_no_sender_features_in_pool(self):
        x=np.zeros((4,13));x[:,7]=[1.,2.,3.,4.]
        edges=np.ones((3,33));edges[:,26]=[3.,-1.,4.]
        rec=(x,edges,[(0,2),(1,2),(1,3)])
        features=routing.pooled(rec)
        np.testing.assert_allclose(features[2,-4:],[2.,1.,-2.,5.])
        np.testing.assert_allclose(features[:2,-4:],0.)
        np.testing.assert_allclose(features,routing.pooled((x,edges,[(1,2),(0,2),(0,3)])))

    def test_tuning(self):
        for settings in self.comparisons['controls'].values():
            best=max(zip(settings['mix'],routing.GRID,strict=True))[1]
            self.assertEqual(settings['weight'],best)
            self.assertEqual(settings['penalty'],routing.PENALTIES[settings['pool'].index(max(settings['pool']))])

    def test_oracle(self):
        for row,g in zip(*self.groups['holdout'][:2],strict=True):
            local,upper=map(np.asarray,(row['local'],row['upper']))
            changed=np.flatnonzero(local!=upper)
            choices=np.tile(local,(1<<len(changed),1))
            choices[:,changed]=np.where(np.array(list(product((0,1),repeat=len(changed)))),upper[changed],local[changed])
            sets=np.argsort(-choices,axis=1,kind='stable')[:,:4]
            self.assertEqual(max(len(set(x).intersection(g)) for x in sets),len(set(report.oracle(row,g)).intersection(g)))

    def test_discordances(self):
        h=self.stats['coverage']['holdout']
        self.assertEqual((h['single']['wins'],h['single']['losses'],h['single']['p']),(0,0,1.))
        self.assertEqual(round(h['oracle']['c']*650),644)
        self.assertEqual(round(h['bridge']['c']*650),641)
        self.assertEqual(sum(r['slates']['bridge']!=r['slates']['single'] for r in self.groups['holdout'][0]),35)
        self.assertEqual(report.exact(0,2),.5)
        self.assertEqual(report.exact(4,1),.375)

    def test_components(self):
        docs=[('one','two'),('other','third'),('Third','ONE'),('lone','none')]
        items={i:d.Item('',tuple(('',b) for b in row)) for i,row in enumerate(docs)}
        self.assertEqual(components(items,list(items)),[0,0,0,1])
        for n,groups,largest in [('hot',252,2),('mus',53,192)]:
            stats=self.stats['coverage'][n]
            self.assertEqual((stats['clusters'],stats['largest']),(groups,largest))

    def test_readers(self):
        signatures={}
        data=self.comparisons
        prior=read(HERE/'bridge_results.json')['rows']
        for r,old in zip(self.answers['rows'],prior,strict=True):
            u=r['uid']
            self.assertEqual((u,r['dataset'],r['i']),(old['uid'],old['dataset'],old['i']))
            for a in report.READERS:
                self.assertEqual(r['slates'][a],data['rows'][u]['slates'][a])
                g=set(data['gold'][u])
                self.assertEqual(r['scores'][a]['recall'],len(g.intersection(r['slates'][a]))/len(g))
                for m in e.MODELS:
                    v=r['scores'][a][m]
                    self.assertIn(v['em'],(0,1))
                    self.assertTrue(0<=v['f1']<=1)
                    if v['invalid']:
                        self.assertEqual(v['em']+v['f1'],0)
                    if r['i']<64 and a!='single':
                        for key in ('em','f1','invalid'):
                            self.assertEqual(v[key],old['scores']['broadcast' if a=='mean' else a][m][key])
                    signature=(m,u,tuple(r['slates'][a]))
                    self.assertEqual(signatures.setdefault(signature,v),v)
        self.assertEqual({v['call'] for v in signatures.values()},set(range(1446)))
        self.assertEqual(len(signatures),1446)
        self.assertEqual(sum(v['reused'] for v in signatures.values()),350)
        self.assertEqual(sum(v['invalid'] for v in signatures.values()),10)

    def test_curves(self):
        primary=read(HERE/'results.json')
        for n,curves in self.curves.items():
            original=[r for r in primary['rows'] if r['dataset']==n]
            self.assertEqual(curves['uid'],[r['uid'] for r in original])
            self.assertEqual(curves['payoffs'],[[r['modes']['sentence']['recall']['p'+str(i)] for i in range(3)] for r in original])
            self.assertEqual(curves['fits'][0]['all'],[r['modes']['sentence']['choices']['adaptive'] for r in original])
            for size,fit in zip(SIZES,curves['fits'],strict=True):
                self.assertEqual(size,fit['size'])
                self.assertTrue(0<fit['informative']<size)
                for mode in MODES:
                    self.assertEqual(len(fit[mode]),128)
                    self.assertLessEqual(set(fit[mode]),{0,1,2})

    def test_tables(self):
        root=HERE/'tables'
        for n,s in self.tables.items():
            self.assertEqual((root/(n+'.tex')).read_bytes(),s.encode())


if __name__=='__main__':
    unittest.main()
