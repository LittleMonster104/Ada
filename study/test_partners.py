"""Offline checks for the paired answer follow-up."""
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import alignment
import partner_report as report
import partner_trial as trial


class PartnerTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = report.read(HERE/'partner_results.json')
        cls.stats = report.summarize(cls.result)
        cls.frozen = trial.archived()[1]

    def test_panel(self):
        self.assertEqual(len(self.frozen), 448)
        for name, active, variable, switched in [('hot',89,61,28), ('mus',73,51,27)]:
            rows = [r for r in self.result['rows'] if r['dataset'] == name]
            self.assertEqual([r['i'] for r in rows], list(range(32,256)))
            self.assertEqual(sum(bool(r['answers']) for r in rows), active)
            s = self.stats[name]
            self.assertEqual((s['unique'],s['switches'],s['changed']), (variable,switched,switched))
            transitions = s['transitions']
            self.assertEqual(sum(sum(r.values()) for r in transitions.values()),switched)
            for key in ('wins','losses'):
                self.assertEqual(sum(r[key] for r in transitions.values()),s['mean']['fixed'][key])

    def test_predecode_choices(self):
        choices = [dict(r,answers={}) for r in self.result['rows']]
        rankings = {r['uid']:trial.candidates(self.frozen[r['uid']]) for r in self.result['rows'] if r['answers']}
        self.assertEqual(trial.digest(choices), '40ae580d8c1a1cf7214223a9de0ee6b6a1a6521bf9824aaa93a63f2ee4ae259a')
        self.assertEqual(trial.digest(rankings), '7c9034dd661d949f2b17c39fd592ad0ea88525434888f59cc7f670af1a5744d8')

    def test_shared_requests(self):
        for m in report.MODELS:
            calls = set()
            for r in self.result['rows']:
                slates = trial.candidates(self.frozen[r['uid']])
                count = len(set(map(tuple,slates.values())))
                if count == 1:
                    self.assertEqual(r['answers'], {})
                    continue
                ids = {s['call'] for s in r['answers'][m].values()}
                self.assertEqual(len(ids), count)
                self.assertTrue(calls.isdisjoint(ids))
                calls.update(ids)
            self.assertEqual(len(calls), 354)

    def test_full_denominator_and_alignment(self):
        for name in ('hot','mus'):
            rows = [r for r in self.result['rows'] if r['dataset']==name]
            picks = [self.frozen[r['uid']]['picks']['enhanced'] for r in rows]
            fixed = self.stats[name]['fixed']
            u = np.array([[np.mean([obs[p]['f1'] for obs in r['answers'].values()])
                           for p in trial.PAIRS] if r['answers'] else [.5]*3 for r in rows])
            delta = u[np.arange(224),picks] - u[:,fixed]
            ref = alignment.compare(u,picks,fixed)
            s = self.stats[name]['mean']
            self.assertAlmostEqual(s['fixed']['delta'], delta.sum()/224)
            self.assertEqual(s['fixed']['ties'], int(np.isclose(delta,0).sum()))
            self.assertAlmostEqual(s['alignment']['delta'], ref['alignment'])
            np.testing.assert_allclose(s['alignment']['ci'], ref['ci'], atol=1e-12)
            self.assertAlmostEqual(s['frequency']['delta'], ref['frequency'])
            self.assertAlmostEqual(s['hindsight']['delta'], u[np.arange(224),picks].mean()-u.mean(0).max())

    def test_two_sided_sign_flip(self):
        self.assertEqual(self.stats['hot']['sign_flip'], dict(extreme=4732,total=8192))
        self.assertEqual(self.stats['mus']['sign_flip'], dict(extreme=6,total=64))

    def test_row_offsets_cancel(self):
        rng = np.random.default_rng(12)
        u = rng.random((18,4))
        u[:6] = 0
        picks = rng.integers(3,size=len(u))
        a = report.effects(u,picks,1)
        b = report.effects(u+rng.random((len(u),1)),picks,1)
        for key in ('fixed','silent','fixed_vs_silent','alignment','hindsight','frequency'):
            self.assertAlmostEqual(a[key]['delta'], b[key]['delta'])
            np.testing.assert_allclose(a[key]['ci'],b[key]['ci'],atol=1e-12)
        self.assertAlmostEqual(a['oracle'], b['oracle'])

    def test_table(self):
        tables = HERE/'tables'
        self.assertEqual((tables/'partners.tex').read_bytes(), report.render(self.stats).encode())


if __name__ == '__main__':
    unittest.main()
