"""No raw caches, external files or local models are needed for these tests."""
from pathlib import Path
import unittest,sys,json,itertools
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import crossing,pools,matched,reader9
from panel import digest,Item
import experiment as e


class BoundaryTests(unittest.TestCase):
    def test_direction(self):
        z=[4,3,2,0];same=crossing.movement(z,[104,103,102,100])
        self.assertFalse(same['old']);self.assertTrue(same['tight'])
        # The furthest outsider can move most yet still remain far from selection.
        low=crossing.movement(z,[4,3,2,2]);self.assertFalse(low['tight']);self.assertTrue(low['stable'])

    def test_priority(self):
        for z,y,stable in [([4,3,2,0],[4,2,2,0],True),([4,2,3,0],[4,2,2,0],False)]:
            r=crossing.movement(z,y);self.assertTrue(r['tie']);self.assertEqual(r['stable'],stable)

    def test_all_small_scores(self):
        scores=list(itertools.product(range(3),repeat=4))
        def top(s):return set(np.argsort(-np.array(s),kind='stable')[:2])
        for x in scores:
            for y in scores:
                r=crossing.movement(x,y);self.assertEqual(r['stable'],top(x)==top(y))
                self.assertLessEqual(r['old'],r['tight']);self.assertLessEqual(r['tight'],r['stable'])


class PoolTests(unittest.TestCase):
    def test_matchings(self):
        for n,count in zip(pools.SIZES,[3,15,105,945]):
            ps=pools.matchings(n);self.assertEqual(len(ps),count);self.assertEqual(len(set(ps)),count)
            self.assertTrue(all(p[k]!=k and p[p[k]]==k for p in ps for k in range(n)))
            self.assertEqual(tuple(ps[i][:4] for i in pools.restricted(n)),e.PAIRS)

    def test_four_role_recovery(self):
        q=e.Search(Item('Which city has a landmark?',tuple((f'City {i}',f'City {i} is famous. A landmark in City {i+1}.') for i in range(7))))
        edges=pools.role_edges(q);orig=q.variants('sentence');x,s=pools.enumerate_actions(q,edges,np.array(e.PAIRS))
        self.assertEqual(s.tolist(),[orig['slates'][f'p{j}'] for j in range(3)]);np.testing.assert_allclose(x,orig['x'])
        for n in pools.SIZES:
            x,s=pools.enumerate_actions(q,edges,np.array(pools.matchings(n)))
            self.assertTrue(np.isfinite(x).all());self.assertTrue(all(len(set(ids))==4 for ids in s))

    def test_per_action_intercepts(self):
        for n in (3,15,105,945):
            x=np.ones((5,n,6));y=np.zeros((5,n),int);y[:,n-1]=12
            state=pools.learn(x,y,x);self.assertEqual(state['fixed'],n-1);self.assertEqual(state['adaptive'],[n-1]*5)
            self.assertEqual(pools.learn(x,y*0,x)['adaptive'],[0]*5)

    def test_uniform_movement(self):
        # Direct order must resolve ties identically for all matchings.
        q=e.Search(Item('Unseen?',tuple((str(i),'') for i in range(6))))
        edges=pools.role_edges(q)
        for n in pools.SIZES:
            _,slates=pools.enumerate_actions(q,edges,np.array(pools.matchings(n)))
            self.assertTrue((slates==np.arange(4)).all())

    def test_archived_pools(self):
        r,_=matched.larger();self.assertEqual(len(r),8)
        self.assertEqual(digest(matched.read('pools')),'136b479528fef4ab2ba915bb241fcab1e2822857cc32e22e411319cd412e66cc')
        for tag in ('H','M'):
            self.assertEqual(r[tag+'4']['locked'],r[tag+'4']['full'])
            for size in ['6','8','10']:
                z=r[tag+size];self.assertGreaterEqual(z['full']['oracle'],z['locked']['oracle'])


class MatchedReports(unittest.TestCase):
    def test_request_identity(self):
        r=matched.read('reader9')
        self.assertEqual(digest(r),'b8e97e24e8a9265a7edc50adff846e9656c556f9c3e7f09f0e99a6b116d1446c')
        self.assertEqual(matched.physical_costs(),dict(calls=4320,prompt=1473325,output=19945,invalid=28))
        self.assertEqual(r['config']['requests'],'5ce5e2a5f5f3d3d3b8a40d22f5be52f1db6a8255a28a8898d8acf8111b0db6a6')
        self.assertEqual(r['config']['reader'],e.MODELS[reader9.MODEL]);self.assertEqual(len({x['uid'] for x in r['rows']}),384)

    def test_shared_paths(self):
        scores={a:dict(f1=0.,em=0,recall=0.,invalid=0,call=1) for a in matched.v.ARMS}
        example=dict(scores=scores,choices=dict(fixed=0,adaptive=1))
        synthetic=matched.paired([(example,example)])
        self.assertEqual(synthetic['interaction']['delta'],0.)
        self.assertIsNone(synthetic['small']['changed_f1'])
        self.assertEqual(synthetic['big']['inputs'],0)

    def test_reader_effects(self):
        r,_,_=matched.readers()
        for key,k,m in [('H',12,2),('M',20,8),('M-dev',17,7)]:
            z=r[key];self.assertEqual(z['small']['inputs'],k);self.assertEqual(z['big']['inputs'],k)
            self.assertEqual(z['small']['gains'],m);self.assertEqual(z['big']['gains'],m)
            for j in ('big','small'):
                w=z[j]['vs']['fixed'];self.assertEqual(sum(z[j]['gain_f1']),m);self.assertLessEqual(w['wins']+w['losses'],k)
            self.assertAlmostEqual(z['interaction']['delta'],z['big']['vs']['fixed']['delta']-z['small']['vs']['fixed']['delta'])

    def test_rankings(self):
        self.assertEqual(digest(matched.read('crossing')),'ee02c4dd2064abc18c8695b905074fb4d3c6640a8a5d5b1735242076e7484a58')
        r,_=matched.ranking()
        for name,n,unchanged in [('Lexical',99,54),('MiniLM',92,62),('LLM',116,67)]:
            rows=[x for k,x in r.items() if k.startswith(name+' /')]
            self.assertEqual(sum(x['n'] for x in rows),n);self.assertEqual(sum(x['stable'] for x in rows),unchanged)

    def test_tables(self):
        s,t=matched.allresults();root=HERE/'tables'
        if not root.exists():root=HERE.parent/'source'/'tables'
        self.assertEqual(json.loads((root/'matched.json').read_bytes()),s)
        for k,val in t.items():self.assertEqual((root/(k+'.tex')).read_text(),val)

if __name__=='__main__':unittest.main()
