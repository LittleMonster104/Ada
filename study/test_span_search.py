"""Reference checks for the cross-encoder, span transfers and directed trees."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import span_search as ss
from span_links import transfers,si,enc


class TreeSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(11)
        torch.set_num_threads(1)

    def test_directed_reference(self):
        space=ss.Space(6)
        p=torch.randn(3,6,6)
        root=torch.randn(3,6)
        score=ss.tree_score(space,p,root)
        for col,group in enumerate(space.sets):
            vals=[]
            for j in group:
                senders=sorted(set(group)-{j})
                for dest in product(group,repeat=len(senders)):
                    if max(Counter(dest).values())>2:
                        continue
                    to=dict(zip(senders,dest))
                    reached={j}
                    for _ in senders:
                        reached.update([a for a,b in to.items() if b in reached])
                    if reached==set(group):
                        vals.append(root[:,j]+sum(p[:,a,b] for a,b in to.items()))
            self.assertEqual(len(vals),{2:2,3:9,4:60}[len(group)])
            torch.testing.assert_close(score[:,col],torch.stack(vals).exp().mean(0).log(),atol=2e-6,rtol=1e-6)

    def test_normalization(self):
        space=ss.Space(6)
        p=torch.zeros(1,6,6)
        p.diagonal(dim1=1,dim2=2).fill_(123.)
        scores=ss.tree_score(space,p,torch.zeros(1,6))
        torch.testing.assert_close(scores,torch.zeros_like(scores))
        shifted=ss.tree_score(space,p+2,torch.ones(1,6))
        torch.testing.assert_close(shifted[0],2*space.length.float()+3)

    def test_multiword_transfer(self):
        seq=[[11,12],[21,102,31,32],[31,32,102,51],[44,102,31,32],[31,102,32,41],[11,102,12]]
        ids,sep=si.pack([[0,1,2,3,4,5]],seq)
        ids,sep=ids[:,:5],sep[:,:5]
        b=np.full((5,si.MAX,2),-40.,'f')
        b[:,0]=0
        b[0,sep[0,0,1],0]=5
        b[0,sep[0,0,1]+1,1]=3
        t=transfers(ids[0],sep[0],b,set())
        np.testing.assert_array_equal(t[0],[[0,0],[9,9],[9,0],[0,0],[0,0]])
        self.assertFalse(transfers(ids[0],sep[0],b,{31,32}).any())
        order=np.array([1,4,0,3,2])
        np.testing.assert_array_equal(transfers(ids[0,order],sep[0,order],b[order],set()),t[order][:,order])

    def test_loss_and_truncation(self):
        z=torch.randn(5,6,requires_grad=True)
        b=torch.randn(5,20,2,requires_grad=True)
        y=torch.tensor([[1,1,3,5],[0,0,0,0],[2,2,6,9],[1,0,0,0],[2,1,0,0]])
        val=enc.objective(z,b,y)
        val.backward()
        self.assertTrue(z.grad.isfinite().all() and b.grad.isfinite().all())
        self.assertEqual(b.grad[3:].abs().sum(),0)
        self.assertGreater(b.grad[1].abs().sum(),0)
        self.assertGreater(z.grad[3:].abs().sum(),0)

    def test_sampler(self):
        y=np.zeros((7,20,4),'i')
        for i in range(7):
            y[i,1:3+i%3,0]=1
        x=np.random.default_rng(8).normal(size=(7,20,71))
        rows,cols=enc.sample({'labels':y},x,np.arange(14,21),np.arange(1,7),np.random.default_rng(52))
        for i in range(1,7):
            picked=set(cols[rows==i])
            self.assertEqual(len(picked),5)
            self.assertTrue(set(range(1,3+i%3))<=picked)
            self.assertLess(max(picked),14+i)
        self.assertNotIn(0,rows)

    def test_grouped_folds(self):
        roots=[(str(i),str(i+1)) for i in (0,1,2,8,9,14,19,24,29,34,39,44,49,54,59,64,69)]
        sizes=torch.tensor([0]*7+[1]*5+[2]*5)
        folds,stats=ss.grouped_folds(roots,sizes)
        self.assertEqual(stats['components'],14)
        self.assertEqual(len(set(folds[:3])),1)
        self.assertEqual(len(set(folds[3:5])),1)
        self.assertEqual(len(set(folds)),4)

    def test_whole_set_pack(self):
        import coalition_verify as cv
        seq=[[11,12],[21,102]+[22]*140,[31,102,32,33],[41,102,42],[51,102,52]]
        ids,sep=si.pack([[0,1,2,3,4]],seq)
        x,ix=cv.pack(ids,sep,[0,0],[[0,1,2,3],[3,2,1,0]])
        self.assertEqual(x.shape,(2,224))
        for i,titles in enumerate([[21,31,41,51],[51,41,31,21]]):
            self.assertEqual(x[i,ix[i]].tolist(),titles)
            self.assertTrue((x[i,ix[i]-1]==102).all())
            self.assertEqual(x[i,np.count_nonzero(x[i])-1],102)
        self.assertEqual(x[0,:4].tolist(),[101,11,12,102])

    def test_contrastive_loss(self):
        import coalition_verify as cv
        score=torch.tensor([2.,0.,-1.],requires_grad=True)
        doc=torch.zeros(3,4,requires_grad=True)
        starts=torch.tensor([[2,8,0,0],[2,8,0,0],[2,8,13,0]])
        labels=torch.tensor([[1.,1.,0.,0.],[1.,0.,0.,0.],[1.,1.,0.,0.]])
        loss=cv.objective(score,doc,starts,labels)
        loss.backward()
        self.assertLess(score.grad[0],0)
        self.assertTrue((score.grad[1:]>0).all())
        self.assertFalse(doc.grad[starts==0].any())
        self.assertLess(doc.grad[0,0],0)
        self.assertGreater(doc.grad[1,1],0)

    def test_shortlist(self):
        import verify_search as vs
        space=ss.Space(8)
        x=torch.randn(5,8)
        n=torch.arange(4,9).clamp_min(5)
        score=space.scores(x,torch.randn(5,8,8),n)
        ids,v=vs.shortlist(space,score)
        self.assertTrue((space.max_id[ids]<n[:,None,None]).all())
        self.assertTrue((v[:,:,0]==0).all())
        a,b=torch.randn(2,5,3)
        z=torch.randn_like(v)
        selected,_,_=vs.choose(ids,v,a,b,z,(0.,1.,0.,0.))
        self.assertTrue(torch.equal(selected,ss.s.choose(ids[:,:,0],b.argmax(1))))
        weights=(.5,.5,1.,.25)
        out,best,count=vs.choose(ids,v,a,b,z,weights)
        for i in range(5):
            k=max(range(3),key=lambda k:float(.5*(a[i,k]+b[i,k])-v[i,k].logsumexp(0)+.25*max(z[i,k])))
            j=max(range(4),key=lambda j:float(v[i,k,j]+.5*z[i,k,j]))
            self.assertEqual(out[i],ids[i,k,j])
            self.assertEqual(count[i],k)

    def test_padding_and_interventions(self):
        space=ss.Space()
        b=5
        n=torch.arange(16,21)
        data=(torch.randn(b,20,71),torch.randn(b,20,20,61),n)
        ext=(torch.randn(b,20),torch.randn(b,20,20))
        s=ss.s
        base=s.signals(space,[s.sm.Joint().eval()],s.cm.Network().eval(),data,ext,np.zeros((b,3)))
        m=torch.zeros(b,20,20,2)
        z=torch.randn(b,20,6)
        parent=torch.randn(b,20,20)
        extra=ss.signals(space,base,z,m,parent,n)
        z[torch.arange(20)>=n[:,None]]=500
        altered=ss.signals(space,base,z,m,parent,n)
        torch.testing.assert_close(extra['features'],altered['features'])
        params=dict(mean=[0]*18,scale=[1]*18,w=np.zeros((19,3)))
        out=ss.select(space,base,extra,params,[.5,.5,0.],ss.read(HERE/'set_plan.json'),n)
        self.assertEqual(tuple(out),ss.ARMS)
        for v in out.values():
            self.assertTrue((space.max_id[v]<n).all())
        for name in ('title','no_span'):
            self.assertTrue(torch.equal(out['tree'],out[name]))


if __name__=='__main__':
    unittest.main()
