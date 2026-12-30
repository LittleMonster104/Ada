"""Verify the frozen Bridge panel without source text, neural models or a live reader."""
from pathlib import Path
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import bridge_report as r
from bridge_panel import BGE, read, d


class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs=read(HERE/'bridge_scores.json')
        cls.frozen=read(HERE/'bridge_routes.json')
        cls.results=read(HERE/'bridge_results.json')
        cls.stats=r.summarize(cls.frozen,cls.results)

    def test_frozen_panel(self):
        self.assertEqual(d.digest(self.inputs),'55b8142f6069a07275cdbedb79e2956d7c05171b7d78bd7894f8a273174a8c5a')
        self.assertEqual(d.digest(self.frozen),r.FROZEN)
        evaluation={row['uid'] for row in self.frozen['rows']}
        self.assertEqual(evaluation,set(self.inputs['dense']['scores']))
        self.assertFalse(evaluation & self.inputs['train']['raw']['scores'].keys())
        for stage in ('train','eval'):
            raw=self.inputs[stage]['raw']
            cond=self.inputs[stage]['conditional']
            self.assertEqual(raw['plan'],r.PLAN)
            self.assertEqual(raw['bge'],BGE)
            self.assertEqual(d.digest(raw),cond['source'])
            self.assertEqual(raw['scores'].keys(),cond['scores'].keys())
            self.assertEqual(len(raw['scores']),512)

    def test_budget_and_routing(self):
        for row in self.frozen['rows']:
            uid=row['uid']
            logits=self.inputs['eval']['raw']['scores'][uid]
            cond=self.inputs['eval']['conditional']['scores'][uid]
            order=np.argsort(-np.array(logits),kind='stable').tolist()
            self.assertEqual(len(cond),row['calls'])
            self.assertEqual(row['calls'],2*min(row['candidates']-1,9))
            self.assertEqual(row['roots'],order[:2])
            self.assertEqual(row['slates']['bge'],sorted(order[:4]))
            self.assertEqual(len({j for i,j in row['routes']}),len(row['routes']))
            for i,j in row['routes']:
                self.assertIn(i,row['roots'])
                self.assertNotEqual(i,j)
                self.assertIn(j,row['slates']['bridge'])
            self.assertEqual(row['overlap'],self.inputs['dense']['overlap'][uid])

    def test_selection(self):
        for n,config in self.frozen['params'].items():
            self.assertEqual(len(config['trials']),36)
            trial=max(config['trials'],key=lambda t:(t[3]+.25*t[5],t[3],t[4],-t[2],-t[1]))
            self.assertEqual(trial[:3],[config['penalty'],config['offset'],config['weight']])
            if n=='mus':
                self.assertEqual(self.stats[n]['support']['changed'],0)

    def test_paired_readers(self):
        for m in r.e.MODELS:
            self.assertEqual(self.stats[m]['calls'],537)
        for n in ('hot','mus'):
            for key in r.LABELS:
                s=self.stats[n][key]
                for metric in ('em','f1'):
                    self.assertAlmostEqual(s[metric]['mean'],np.mean([s[m+'/'+metric]['mean'] for m in r.e.MODELS]))
                    diff=s[metric]['diff']
                    self.assertEqual(sum(diff[k] for k in ('wins','losses','ties')),r.N)
                    self.assertLessEqual(diff['wins']+diff['losses'],s['reader_changed'])
                self.assertLessEqual(s['complete']['mean'],s['recall']['mean'])
                self.assertAlmostEqual(s['recall']['diff']['delta'],self.stats[n]['bridge']['recall']['mean']-s['recall']['mean'])

    def test_support_strata(self):
        s=self.stats['mus']
        self.assertEqual((s['new_support'],s['no_earlier_body']),(215,87))
        for name in r.LABELS:
            arm=s[name]
            self.assertEqual((arm['two']['n'],arm['longer']['n']),(229,27))
            self.assertAlmostEqual(arm['recall']['mean'],sum(arm[k]['n']*arm[k]['mean'] for k in ('two','longer'))/256)

    def test_table(self):
        tables=HERE/'tables'
        self.assertEqual(r.render(self.stats).encode(),(tables/'bridge.tex').read_bytes())


if __name__=='__main__':
    unittest.main()
