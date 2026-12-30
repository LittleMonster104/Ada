"""Offline checks for outcome alignment, sender interventions, and count selection."""
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import chain_report as cr
import chain_trial as trial
from chain_controls import mix
from chain_features import graph
from chain_encode import d,e


class Chain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs=cr.files()
        cls.s=cr.summary()
        cls.rows=cls.inputs['routes']['rows']
        cls.values=cls.inputs['support']['rows']

    def test_inputs_and_selection(self):
        p=self.inputs['plan']
        self.assertEqual([p['train'][k] for k in ('fit','valid','all')],[18022,128,19938])
        trials={(tuple(z['weights']),z['stop']) for z in p['tuning']}
        self.assertEqual(len(trials),128)
        self.assertEqual((p['choice']['weights'],p['choice']['stop']),([.5,.5,0.],.5))
        self.assertEqual(len({r['uid'] for r in self.rows}),2417)
        self.assertEqual(sum(r['n'] for r in self.rows),48315)
        self.assertTrue(all(set(r)=={'paths','k','uid','n'} for r in self.rows))

    def test_node_edge_permutation(self):
        item=d.Item('What river passes the city of Vera?',(('Vera','A city near Lake Blue.'),('Blue','The lake feeds River A.'),('A','A river.'),('X','Other city.')))
        v=np.random.default_rng(7).normal(size=(9,384))
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        x,a=graph(item,v)
        perm=np.array([2,1,3,0])
        alt=d.Item(item.question,tuple(item.docs[i] for i in perm))
        xx,aa=graph(alt,v[np.r_[0,1+perm,5+perm]])
        np.testing.assert_allclose(xx,x[perm],atol=2e-6)
        np.testing.assert_allclose(aa,a[perm][:,perm],atol=2e-6)
        self.assertEqual(x.shape,(4,57))
        self.assertEqual(a.shape,(4,4,34))
        self.assertFalse(a[np.arange(4),np.arange(4)].any())

    def test_sender_control(self):
        z=np.random.default_rng(3).normal(size=(2,3,20,33))
        for mode in ('uniform','recent','beam'):
            changed=mix(z.copy(),mode)
            np.testing.assert_array_equal(z[...,1:],changed[...,1:])
            if mode=='uniform':
                self.assertTrue((changed[...,0]==0).all())
            if mode=='recent':
                self.assertTrue(np.isneginf(changed[:,:-1,:,0]).all())
                np.testing.assert_array_equal(changed[:,-1],z[:,-1])
        changes=trial.contrasts(self.inputs['routes'],self.inputs['controls'])
        self.assertEqual(len(changes),290)
        self.assertEqual(sum(len(y['beam'])==3 for y in changes.values()),182)
        self.assertEqual(sum(r['k']>=3 for r in self.rows),1039)

    def test_count_changes(self):
        self.assertEqual(self.s['correct']['chain'],1868)
        self.assertEqual(self.s['correct']['beam'],1829)
        self.assertEqual(self.s['changed']['chain'],197)
        self.assertEqual(self.s['novel'],932)
        self.assertEqual(np.bincount([len(r['paths']['chain']) for r in self.rows]).tolist(),[0,0,1419,781,217])
        for k,n,hits in [(2,1202,896),(3,502,333),(4,164,71)]:
            rows=[(x,r) for x,r in zip(self.rows,self.values) if r['size']==k]
            self.assertEqual(sum(len(x['paths']['chain'])==k for x,r in rows),n)
            self.assertEqual(sum(r['scores']['chain'][0] for x,r in rows),hits)

    def test_gain_counts(self):
        for key,wins,losses in [('chain-bridge',485,86),('beam-fixed',149,36),('beam-uniform',45,24),
                                ('beam-recent',36,9),('beam-greedy',20,8),('chain-beam',73,38)]:
            c=self.s['diffs'][key][0]
            self.assertEqual((c['wins'],c['losses'],c['ties']),(wins,losses,2417-wins-losses))
            self.assertAlmostEqual(c['delta'],(wins-losses)/2417)
            self.assertGreater(c['ci'][0],0)
        for a in cr.NAMES:
            full,two,three,four,novel=self.s['means'][a]
            np.testing.assert_allclose(full,np.average([two,three,four],axis=0,weights=[1252,760,405]),atol=1e-12)

    def test_cluster_sensitivity(self):
        grouped=self.s['grouped']
        self.assertEqual((grouped['question_group']['n'],grouped['question_group']['largest']),(2411,2))
        self.assertEqual((grouped['root_group']['n'],grouped['root_group']['largest']),(1749,24))
        for result in grouped.values():
            diffs=self.s['diffs']['beam-uniform']+self.s['diffs']['chain-bridge']
            for (lo,hi),v in zip(result['ci'],diffs,strict=True):
                self.assertTrue(0<lo<v['delta']<hi)

    def test_reader_alignment(self):
        stats=self.s['answers']
        for m in e.MODELS:
            self.assertEqual((stats['calls'][m]['total'],stats['calls'][m]['new']),(101,99))
        c=stats['diffs']['chain-bridge']
        self.assertEqual([c['f1'][k] for k in ('wins','losses','ties')],[14,2,48])
        self.assertEqual(c['n_valid'],62)
        self.assertEqual(stats['sign_flip'],{'extreme':124,'total':65536})
        self.assertEqual(stats['diffs']['beam-greedy']['f1']['ties'],64)
        for key in ('em','f1'):
            ref=[]
            for row in self.inputs['answers']['rows']:
                ref.append(sum(row['scores']['chain'][m][key]-row['scores']['bridge'][m][key] for m in e.MODELS)/2)
            self.assertAlmostEqual(c[key]['delta'],sum(ref)/64)

    def test_corrupt_records(self):
        paths={'beam':[1,2,3],'chain':[1,2,3]}
        with self.assertRaisesRegex(ValueError,'identical evidence'):
            cr.check_scores(paths,{'beam':[1,1],'chain':[0,2/3]},10,3,3)
        with self.assertRaisesRegex(ValueError,'invalid path'):
            cr.check_scores({'chain':[2,2]}, {},10,3,3)
        with self.assertRaisesRegex(ValueError,'passage EM'):
            cr.check_scores({'beam':[0,1]}, {'beam':[0,1]},10,2,2)

    def test_resume(self):
        key='synthetic'
        item=d.Item('Where?',(('A','one'),('B','two'),('C','three')))
        ranks={d.digest(key):{'beam':[0,1],'uniform':[1,2]}}
        opts={'eval':{'mus':[key]}}
        def reply(body):
            return dict(model=body['model'],done=True,done_reason='stop',message={'content':'"example"'},prompt_eval_count=32,eval_count=4)
        with TemporaryDirectory() as folder,patch.object(e,'versions'),patch.object(e,'local',side_effect=reply) as service:
            cache=Path(folder)
            e.save(cache/'frozen.json',dict(routes=d.digest(ranks),models=e.MODELS,options=e.OPTIONS))
            body=e.prompt(next(iter(e.MODELS)),item,[0,1])
            e.save(cache/'0000.json',dict(sig=d.digest(body),reply=reply(body),seconds=1.,reused=False))
            original=(cache/'0000.json').read_bytes()
            args=(opts,{key:item},ranks,cache,True,None,trial.MODES,1)
            result=trial.readers(*args,resume=True)
            self.assertEqual(service.call_count,3)
            self.assertEqual(original,(cache/'0000.json').read_bytes())
            self.assertEqual(result,trial.readers(opts,{key:item},ranks,cache,False,None,trial.MODES,1))
            with self.assertRaisesRegex(ValueError,'already complete'):
                trial.readers(*args,resume=True)
        with TemporaryDirectory() as folder,patch.object(e,'versions'),patch.object(e,'local') as service:
            cache=Path(folder)
            e.save(cache/'frozen.json',dict(routes=d.digest(ranks),models=e.MODELS,options=e.OPTIONS))
            e.save(cache/'0000.json',dict(sig='wrong'))
            with self.assertRaisesRegex(ValueError,'request mismatch'):
                trial.readers(opts,{key:item},ranks,cache,True,None,trial.MODES,1,resume=True)
            service.assert_not_called()

    def test_sender_trial(self):
        effect=self.s['sender']
        rows=cr.read(HERE/'chain_effect.json')['rows']
        self.assertEqual(len(rows),290)
        self.assertEqual(effect['panel']['changed_vs_beam'],3)
        self.assertEqual(effect['n_valid'],2415)
        self.assertEqual([effect['f1'][k] for k in ('wins','losses','ties')],[74,71,2272])
        for m in e.MODELS:
            self.assertEqual(effect['calls'][m]['new'],575)
            delta=sum(r['scores']['beam'][m]['f1']-r['scores']['uniform'][m]['f1'] for r in rows)
            self.assertAlmostEqual(delta/2417,effect[m]['delta'])
        self.assertAlmostEqual(effect['f1']['delta'],sum(effect[m]['delta'] for m in e.MODELS)/2)
        self.assertEqual(cr.pair(effect['panel']['average']),'32.81 / 46.71')

    def test_hotpot(self):
        import chain_hot_report as hot
        stats=hot.summary()
        rows=cr.read(HERE/'chain_hot_routes.json')['rows']
        self.assertEqual(sum(r['n']==2 for r in rows),21)
        self.assertEqual(sum(r['n']*(r['n']-1) for r in rows),662126)
        for term,comparisons in stats['diffs'].items():
            left,right=term.split('-')
            for i,v in enumerate(comparisons):
                self.assertAlmostEqual(v['delta'],stats['means'][left][i]-stats['means'][right][i])
                self.assertEqual(sum(v[k] for k in ('wins','losses','ties')),7405)
        for em,f1 in stats['means'].values():
            self.assertLessEqual(em,f1)
            self.assertLessEqual(f1,.5+.5*em+1e-10)

    def test_table(self):
        folder=HERE/'tables'
        body=cr.render(self.s)
        self.assertEqual((folder/'chain.tex').read_bytes(),body.encode())
        self.assertEqual(sum(r.count('&')==8 for r in body.splitlines()),12)
        self.assertIn(r'\textbf{Chain} & 53.79 / 82.19',body)


if __name__=='__main__':
    unittest.main()
