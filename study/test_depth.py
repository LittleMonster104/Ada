"""Offline tests for matched sender controls, stratified coverage and timing."""
from collections import Counter
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import depth_report as report
import sender_depth as trial
from sender_depth import read


class SenderDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = report.records()
        cls.stats = {name:report.compare(rows) for name,rows in cls.panels.items()}

    def test_panels(self):
        main = {r['uid'] for r in read(HERE/'bridge_routes.json')['rows']}
        blocked = set(read(HERE/'bridge_scores.json')['train']['raw']['scores'])
        blocked.update(r['uid'] for r in read(HERE/'hybrid_routes.json')['rows'])
        for records, counts in zip(self.panels.values(), [(1023,740,398),(100,100,100)],strict=True):
            ids = {r['uid'] for r,_,_ in records}
            self.assertEqual(len(ids),len(records))
            self.assertFalse(ids & (main|blocked))
            self.assertEqual(Counter(len(g) for _,g,_ in records),dict(zip((2,3,4),counts)))

    def test_four_slots(self):
        for panel in self.panels.values():
            for row,gold,_ in panel:
                slates = row['slates']
                self.assertEqual(set(slates),set(trial.ARMS))
                for s in slates.values():
                    self.assertEqual(s,sorted(set(s)))
                    self.assertTrue(len(s)==4 and 0<=s[0]<=s[3]<20)
                self.assertTrue(gold <= set(range(20)))
                self.assertEqual(slates['single'],slates[('first','second')[row['pick']]])
                self.assertTrue(set(row['roots']).issubset(slates['bge']))
                self.assertTrue(all(i in row['roots'] and j in slates['bridge'] and i!=j for i,j in row['routes']))
                if slates['bridge']!=slates['single']:
                    self.assertEqual(len({i for i,j in row['routes']}),2)

    def test_archived_rankings(self):
        dev = read(HERE/'depth_dev.json')
        ranks = read(HERE/'length_results.json')
        self.assertEqual(len(ranks),2417)
        for r,z in zip(dev['rows'],ranks,strict=True):
            self.assertEqual(r['uid'],z['uid'])
            gold = dev['gold'][r['uid']]
            for a,ranked in z['ranked'].items():
                self.assertEqual(r['slates'][a],sorted(ranked))
                prefix = set(ranked[:z['k']])
                self.assertEqual(z['scores'][a],[int(prefix==set(gold)),2*len(prefix.intersection(gold))/(len(gold)+len(prefix))])

    def test_single_and_bridge(self):
        x = np.zeros((6,13))
        x[:,0] = [9,8,2,1,0,0]
        edges = np.array([[7.],[6.],[7.],[6.]])
        pairs = [(0,4),(0,2),(1,5),(1,3)]
        model = (lambda z:z[:,0], lambda z:z[:,0])
        params = dict(offset=0,weight=0,reader_beta=[0.]*13)
        result = trial.decide((x,edges,pairs),model,params)
        self.assertEqual(result['pick'],0)
        self.assertEqual(result['slates']['single'],[0,1,2,4])
        self.assertEqual(result['slates']['bridge'],[0,1,4,5])
        edges[2,0]=10.
        result = trial.decide((x,edges,pairs),model,params)
        self.assertEqual(result['pick'],1)
        self.assertEqual(result['slates']['single'],[0,1,3,5])

    def test_paired_counts(self):
        for name,group in self.stats.items():
            for key,stats in group.items():
                for metric in ('R','C'):
                    for arm,v in stats[metric].items():
                        self.assertAlmostEqual(stats[metric]['bridge']['mean']-v['mean'],v['delta'])
                        if metric=='C':
                            self.assertAlmostEqual(v['delta']*stats['n'],v['wins']-v['losses'])
            for key,keys in [('All','234'),('3+4','34')]:
                for a in trial.ARMS:
                    self.assertAlmostEqual(sum(group[k]['C'][a]['mean']*group[k]['n'] for k in keys),group[key]['C'][a]['mean']*group[key]['n'])
        for stats,wl in [(self.stats['Balanced']['3+4'],(5,1)),(self.stats['Dev. remainder']['4'],(23,0))]:
            v=stats['C']['first']
            self.assertEqual((v['wins'],v['losses']),wl)
        self.assertLess(self.stats['Balanced']['3+4']['C']['first']['ci'][0],0)

    def test_joint_resampling(self):
        for name,v in self.panels.items():
            result=report.interaction(v)
            stats=self.stats[name]
            self.assertAlmostEqual(result['delta'],stats['3+4']['C']['first']['delta']-stats['2']['C']['first']['delta'])
            self.assertLessEqual(result['ci'][0],0)
            self.assertGreater(result['ci'][1],0)

    def test_timing(self):
        stats=report.timing()
        self.assertEqual(stats['changed'],0)
        self.assertEqual([stats[a]['calls'] for a in report.bt.ARMS],[0,432,864,752])
        self.assertEqual([round(stats[a]['median']/1000,2) for a in report.bt.ARMS],[.54,1.67,1.79,1.76])
        self.assertFalse(any(stats[a]['drift'] for a in report.bt.ARMS))

    def test_table(self):
        tables=HERE/'tables'
        self.assertEqual(report.render(self.stats).encode(),(tables/'depth.tex').read_bytes())


if __name__ == '__main__':
    unittest.main()
