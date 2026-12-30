"""Development-panel checks on frozen records only."""
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flex_report import read, summarize, render, digest, MODELS


class Flexible(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred = read(HERE/'flex_routes.json')
        cls.report = read(HERE/'flex_results.json')
        cls.stats = summarize(cls.pred, cls.report)

    def test_panel(self):
        self.assertEqual(digest(self.pred), 'c64e64ee6e6367498299c52820778384b32bcaef0838875ca6c03a810a549900')
        panel = read(HERE/'reader_dense.json')
        self.assertEqual(panel['plan'], self.pred['plan'])
        ids = {r['uid'] for r in self.pred['rows']}
        self.assertEqual(ids, set(panel['scores']))
        self.assertEqual(ids, set(panel['overlap']))
        self.assertEqual(sum(map(len, panel['overlap'].values())), 59)
        self.assertTrue(all(len(a) <= 1 for a in panel['overlap'].values()))

    def test_flexible_proposals(self):
        for r in self.pred['rows']:
            s = r['slates']
            self.assertIn(s['hybrid'], r['paired'])
            self.assertTrue(set(r['seeds']) <= set(s['hybrid']))
            if s['flex'] not in (s['no_pairs'], s['original']):
                self.assertTrue(any(set(p)-set(r['seeds']) <= set(s['flex']) for p in r['paired']))

    def test_reader_pairing(self):
        for name in ('hot', 'mus'):
            stats = self.stats[name]
            for arm in ('direct','hybrid','original','no_pairs'):
                diffs = [stats[arm][m+'/f1']['diff']['delta'] for m in MODELS]
                self.assertAlmostEqual(stats[arm]['avg']['diff']['delta'], np.mean(diffs))
                self.assertEqual(sum(stats[arm]['avg']['diff'][k] for k in ('wins','losses','ties')),32)

    def test_table(self):
        tables = HERE/'tables'
        self.assertEqual((tables/'flex.tex').read_text(),render(self.stats))


if __name__ == '__main__':
    unittest.main()
