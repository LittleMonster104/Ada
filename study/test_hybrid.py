"""Offline checks for the held-out comparison and the paired ablations."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hybrid_eval as ev
from compare_routes import read
import panel as d


class Hybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dense = read(HERE / 'hybrid_dense.json')
        cls.frozen = read(HERE / 'hybrid_routes.json')
        cls.report = read(HERE / 'hybrid_results.json')
        cls.stats = ev.summary(cls.report, cls.frozen)

    def test_split(self):
        self.assertEqual(self.dense['plan'], '8cf4ba526f536cefed1c36632ff089cb3085a0feca44d19bfb38548982a8a7d7')
        self.assertEqual(d.digest(self.frozen), '9829474c175bfcd2b12311cc9aa471275669399e4557e6ef87187ca533312266')
        self.assertEqual(self.dense['plan'], self.frozen['plan'])
        old = {r['uid'] for r in read(HERE / 'results.json')['rows']}
        new = {r['uid'] for r in self.frozen['rows']}
        self.assertEqual(len(new), 512)
        self.assertFalse(old & new)
        self.assertEqual(new, set(self.dense['overlap']))
        self.assertEqual(len(self.dense['scores']), 704)
        self.assertEqual(len(set(self.dense['scores']) - new), 192)

    def test_integrity(self):
        for name, expected in self.frozen['files'].items():
            self.assertEqual(d.sha(HERE / name), expected)
        for row in self.frozen['rows']:
            slates = row['slates']
            dense = self.dense['scores'][row['uid']]
            self.assertEqual(slates['dense'], sorted(np.argsort(-np.array(dense), kind='stable')[:4]))
            for arm, links in row['routes'].items():
                self.assertEqual(len(set(links)), 4)
                self.assertTrue(set(links) <= set(range(12)))
                if arm in ('tree', 'ucb'):
                    self.assertEqual({x // 3 for x in links}, set(range(4)))
            for s in slates.values():
                self.assertTrue(set(s) <= set(range(len(dense))))
            routed = ('fixed', 'linear', 'enhanced', 'equal', 'hybrid', *row['routes'])
            common = set.intersection(*(set(slates[a]) for a in routed))
            self.assertGreaterEqual(len(common), 2)

    def test_selector(self):
        for row in self.frozen['rows']:
            utility = row['utility']
            for arm, field in [('enhanced', 'paired'), ('equal', 'equal')]:
                scores = [sum(utility[j] for j in s) for s in row[field]]
                best = max(range(3), key=lambda j: (scores[j], j == row['picks']['fixed'], -j))
                self.assertEqual(row['picks'][arm], best)
                self.assertEqual(row['slates'][arm], row[field][best])
            self.assertEqual(row['slates']['unrestricted'], sorted(np.argsort(-np.array(utility), kind='stable')[:4]))

    def test_contrasts(self):
        for name in ('hot', 'mus'):
            stats = self.stats[name]
            pairs = np.array([r['pair_recall'] for r in self.report['rows'] if r['dataset'] == name])
            self.assertAlmostEqual(stats['hindsight']['delta'], stats['enhanced']['recall']['mean'] - pairs.mean(0).max())
            for arm in ('enhanced', 'linear', 'fixed'):
                self.assertLessEqual(stats[arm]['recall']['mean'], stats['oracle'] + 1e-12)
            for arm in ev.LABELS:
                for metric, value in stats[arm].items():
                    self.assertAlmostEqual(value['diff']['delta'], stats['enhanced'][metric]['mean'] - value['mean'])
                    self.assertEqual(sum(value['diff'][k] for k in ('wins', 'losses', 'ties')), 32 if '/' in metric else 256)

    def test_table(self):
        text = StringIO()
        with redirect_stdout(text):
            ev.render(self.stats)
        root = HERE / 'tables'
        self.assertEqual(text.getvalue(), (root / 'hybrid.tex').read_text())


if __name__ == '__main__':
    unittest.main()
