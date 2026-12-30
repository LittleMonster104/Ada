"""Offline checks of matched policies, lazy link evaluation and the main table."""
from pathlib import Path
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import lazy_bridge as lazy
import main_report as r
from main_panel import read,d,e


class TableOne(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=HERE/'tables'
        cls.extra,cls.results,cls.base,cls.prior,cls.lazy=[read(HERE/(s+'.json')) for s in
            ('main_routes','main_results','bridge_routes','bridge_results','lazy_routes')]
        cls.stats=r.summarize(cls.extra,cls.results,cls.base,cls.prior,cls.lazy)

    def test_matched_panels(self):
        self.assertEqual(len(r.METHODS),16)
        self.assertEqual(len(set(r.METHODS)),16)
        primary={x['uid'] for x in read(HERE/'route_results.json')['rows']}
        for n in d.SOURCES:
            rows=[x for x in self.extra['rows'] if x['dataset']==n]
            self.assertEqual([x['i'] for x in rows],list(range(256)))
            for x in rows:
                self.assertNotIn(x['uid'],primary)
                self.assertEqual(len(x['links']),5)
                for route in x['links'].values():
                    self.assertEqual(len(route),4)
                    self.assertEqual(len(set(route)&set(range(12))),4)

    def test_calls(self):
        for m in e.MODELS:
            self.assertEqual(self.stats['extension'][m]['new'],327)
            self.assertEqual(self.stats['extension'][m]['table_inputs'],843)
        for n in d.SOURCES:
            for arm in r.METHODS:
                s=self.stats[n][arm]
                self.assertLessEqual(s['complete']['mean'],s['recall']['mean'])
                self.assertAlmostEqual(s['f1']['mean'],np.mean([s[m+'/f1']['mean'] for m in e.MODELS]))
                for key,size in [('recall',256),('f1',64)]:
                    self.assertEqual(sum(s[key]['diff'][k] for k in ('wins','losses','ties')),size)
                    self.assertAlmostEqual(s[key]['diff']['delta'],self.stats[n]['bridge'][key]['mean']-s[key]['mean'])

    def test_complete_coverage_and_recall_changes(self):
        for n,bge,independent,bridge,won,lost in [('hot',238,240,249,9,0),('mus',144,164,202,52,14)]:
            rows=[v['scores'] for v in self.prior['rows'] if v['dataset']==n]
            for arm,k in [('bge',bge),('independent',independent),('bridge',bridge),('first',bridge)]:
                self.assertEqual(sum(y[arm]['recall']==1 for y in rows),k)
            signed=self.stats[n]['independent']['recall']['diff']
            self.assertEqual((signed['wins'],signed['losses']),(won,lost))
            self.assertAlmostEqual(self.stats[n]['first']['recall']['diff']['delta'],0.)

    def test_paired_table_and_link_accounting(self):
        body=r.render_contrasts(self.stats)
        self.assertEqual(body.encode(),(self.path/'paired.tex').read_bytes())
        for n,label,links,entrants in [('hot','H',772,108),('mus','M',655,236)]:
            routes=[x for x in self.base['rows'] if x['dataset']==n]
            scores=[x['scores'] for x in self.prior['rows'] if x['dataset']==n]
            self.assertEqual(sum(len(x['routes']) for x in routes),links)
            incoming=[set(x['slates']['bridge'])-set(x['slates']['independent']) for x in routes]
            self.assertEqual(sum(map(len,incoming)),entrants)
            for new,x in zip(incoming,routes,strict=True):
                self.assertLessEqual(new,{j for i,j in x['routes']})
            lines=[l.split(' & ') for l in body.splitlines() if l.startswith(label+' / ')]
            for row,arm in zip(lines,('bge','unrestricted','independent','first'),strict=True):
                self.assertEqual(int(row[1]),sum(x['slates']['bridge']!=x['slates'][arm] for x in routes))
                diff=[int(y['bridge']['recall']==1)-int(y[arm]['recall']==1) for y in scores]
                self.assertEqual(row[2],'/'.join(str(diff.count(d)) for d in (1,-1,0)))
                self.assertEqual(row[4].split()[0],f'{100*np.mean(diff):.2f}')

    def test_replacements(self):
        text=r.render_replacements(self.stats)
        self.assertEqual(text.encode(),(self.path/'replacements.tex').read_bytes())
        for n,expected in [('hot',[(94,8,0,8,0),(7,1,0,1,0)]),('mus',[(141,32,9,29,8),(46,20,5,20,3)])]:
            rows=self.stats[n]['replacements']
            self.assertEqual([tuple(row[k] for k in ('n','r_up','r_down','c_up','c_down')) for row in rows],expected)
            ref=self.stats[n]['independent']
            self.assertEqual(sum(row['n'] for row in rows),ref['changed'])
            for prefix,key in [('r','recall'),('c','complete')]:
                for suffix,metric in [('up','wins'),('down','losses')]:
                    self.assertEqual(sum(row[prefix+'_'+suffix] for row in rows),ref[key]['diff'][metric])

    def test_partial_evidence(self):
        rows=[r['scores'] for r in self.prior['rows'] if r['dataset']=='mus']
        partial=[r for r in rows if 0<r['bge']['recall']<1]
        self.assertEqual(len(partial),107)
        self.assertEqual(sum(r['bridge']['recall']==1 for r in partial),69)
        self.assertEqual(sum(0<r['bridge']['recall']<1 for r in rows),48)
        self.assertEqual([sum(r[arm]['recall']>0 for r in rows) for arm in ('bge','bridge')],[251,250])

    def test_joint_coverage(self):
        for n,expected in [('hot',(15,8,237,0)),('mus',(86,44,138,10))]:
            outcomes=[tuple(r['scores'][a]['recall']==1 for a in ('bge','independent','bridge'))
                      for r in self.prior['rows'] if r['dataset']==n]
            self.assertEqual((sum(not x and not y for x,y,z in outcomes),outcomes.count((False,False,True)),
                              sum(x and y for x,y,z in outcomes),outcomes.count((True,True,False))),expected)

    def test_scoring_table(self):
        body=r.render_scoring(self.stats)
        self.assertEqual(body.encode(),(self.path/'scoring.tex').read_bytes())
        for name,key in [('HotpotQA','hot'),('MuSiQue','mus'),('Total',None)]:
            base=[x for x in self.base['rows'] if key is None or x['dataset']==key]
            lazy=[x for x in self.lazy['rows'] if key is None or x['dataset']==key]
            used=[sum(map(len,x['batches'])) for x in lazy]
            full=sum(x['calls'] for x in base)
            early=sum(u<x['calls'] for x,u in zip(base,used,strict=True))
            direct=sum(x['candidates'] for x in base)
            self.assertIn(f'{name} & {direct:,} & {full:,} & {sum(used):,} & {100*(1-sum(used)/full):.2f} & {early}',body)
            self.assertEqual([x['slate'] for x in lazy],[x['slates']['bridge'] for x in base])

    def test_lazy_cost(self):
        self.assertEqual(d.digest(self.lazy),'ab5d7546c9c14add170ce10fb9ad925e17ebb110b3654dd6944e34c6d7cd3341')
        self.assertEqual([self.stats[n]['conditional_used'] for n in ('hot','mus')],[3470,3962])
        for row in self.lazy['rows']:
            self.assertTrue(all(len(batch)==2 for batch in row['batches']))

    def test_interval_bounds(self):
        rng=np.random.default_rng(8)
        pairs=[(i,j) for i in range(2) for j in range(5) if i!=j]
        a=rng.normal(size=(len(pairs),33))
        a[:,16]=rng.random(len(a))
        for _ in range(40):
            w=rng.normal(size=33)
            def model(z):
                return np.clip(z,-4,4)@w
            scores=rng.integers(-10,11,len(a))
            known=np.where(rng.random(len(a))<.5,scores,np.nan)
            lower,upper=lazy.bounds(a,pairs,known,model,lazy.directions(model))
            exact=a.copy()
            peak=np.repeat(scores.reshape(2,4).max(1),4)
            exact[:,26:31]=np.column_stack([scores,scores-a[:,7],scores-peak,scores==peak,scores*a[:,16]])
            self.assertTrue(np.all(lower<=model(exact)+1e-10))
            self.assertTrue(np.all(upper>=model(exact)-1e-10))

    def test_stop_and_ties(self):
        pairs=[(0,1),(0,4),(1,0),(1,4)]
        def model(x):
            return x[:,26]
        def run(scores):
            return lazy.select((np.zeros((5,1)),np.zeros((4,33)),pairs),
                               (lambda _:np.array(scores,dtype=float),model),dict(weight=0,offset=0,reader_beta=[0]),
                               lazy.directions(model),lambda ids:np.zeros(len(ids)))
        self.assertEqual(run([20]*4+[0]),([0,1,2,3],[]))
        selected,calls=run([0]*5)
        self.assertEqual(selected,[0,1,2,3])
        self.assertEqual(len(calls),2)

    def test_full_support(self):
        original=read(HERE/'main_mus.json')
        learned=read(HERE/'length_results.json')
        self.assertEqual(len(learned),2417)
        self.assertEqual(sum(r['size']==s['k'] for r,s in zip(original,learned,strict=True)),1829)
        self.assertEqual({r['uid'] for r in self.base['rows'] if r['dataset']=='mus'}-{r['uid'] for r in learned},set())
        for r,s in zip(original,learned,strict=True):
            for arm in r['predictions']:
                for count,(em,f1) in [(len(r['predictions'][arm]),r['scores'][arm]),(s['k'],s['scores'][arm])]:
                    hits=f1*(count+r['size'])/2
                    self.assertAlmostEqual(hits,round(hits))
                    self.assertLessEqual(round(hits),min(count,r['size']))
                    self.assertEqual(em,int(round(hits)==count==r['size']))

    def test_full_panels(self):
        full=r.render_full(self.stats)
        self.assertEqual(full.encode(),(self.path/'fullcompare.tex').read_bytes())
        self.assertEqual(full.count(r'\multicolumn{2}{c}'),30)
        heading_b,passage_b,answer_b,heading_c,passage_c=[
            line.removesuffix(r' \\').split(' & ')[1:] for line in full.splitlines() if line.count('&')==6]
        self.assertEqual(heading_b[0],r'\multicolumn{2}{c}{BGE + count}')
        self.assertEqual(heading_c[0],r'\multicolumn{2}{c}{BGE}')
        for i,label in enumerate(('Bridge','Chain','Set','Tree','Verify'),1):
            self.assertIn(r'\textbf{'+label+'}',heading_b[i])
        self.assertIn(r'\textbf{Chain}',heading_c[-1])
        self.assertEqual(answer_b[0],r'\multicolumn{2}{c}{--}')
        mus=['bge','bridge','chain','set','tree','verify']
        hot=['bge','bridge','local','greedy','beam','chain']
        means=self.stats['chain']['means']|self.stats['verify']['means']
        answers=self.stats['chain']['answers']['means']|self.stats['verify']['answers']['means']
        for row,pairs in [(passage_b,[means[a][0] for a in mus]),
                          (answer_b[1:],[answers[a]['average'] for a in mus[1:]]),
                          (passage_c,[self.stats['hot_pairs']['means'][a] for a in hot])]:
            for cell,pair in zip(row,pairs,strict=True):
                parts=cell.removeprefix(r'\multicolumn{2}{c}{').removesuffix('}').split(' / ')
                for i,(part,number) in enumerate(zip(parts,pair,strict=True)):
                    formatted=f'{number*100:.2f}'
                    if number==max(p[i] for p in pairs):
                        formatted=r'\underline{'+formatted+'}'
                    self.assertEqual(part,formatted)

    def test_table(self):
        body=r.render(self.stats)
        self.assertEqual(body.encode(),(self.path/'maincompare.tex').read_bytes())
        rows=[row.split(' & ') for row in body.splitlines() if row!=r'\midrule']
        self.assertTrue(all(len(row)==13 for row in rows))
        self.assertNotIn('Full MuSiQue dev',body)
        self.assertNotIn('Full HotpotQA dev',body)
        self.assertIn('Set w/o path & 64.21 / 87.20',(self.path/'sets.tex').read_text())
        self.assertIn('Tree, Set count & 65.54 / 88.16',(self.path/'trees.tex').read_text())
        self.assertEqual([row[0].startswith(r'\textbf{') for row in rows],[False]*12+[True]*4)
        self.assertEqual(len(rows),16)
        for i,(n,metric) in enumerate((n,k) for n in ('hot','mus') for k in r.METRICS):
            values=[self.stats[n][a][metric]['mean'] for a in r.METHODS]
            self.assertEqual([r'\underline' in row[i+1] for row in rows],[abs(y-max(values))<1e-12 for y in values])


if __name__=='__main__':
    unittest.main()
