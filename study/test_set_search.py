"""Synthetic checks of the set network and exhaustive search, without external weights."""
from itertools import combinations
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_search as s
from set_eval import ARMS
from set_margin import margins


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(81)
        torch.set_num_threads(1)
        cls.space=s.Space()
        cls.net=s.sm.Joint().eval()
        cls.data=(torch.randn(5,20,71),torch.randn(5,20,20,61),torch.arange(16,21))

    def test_enumeration(self):
        space=s.Space(7)
        u=torch.randn(4,7)
        p=torch.randn(4,7,7)
        scores=space.scores(u,p,torch.arange(4,8))
        for row,n in enumerate(range(4,8)):
            for j,subset in enumerate(space.sets):
                if max(subset)>=n:
                    self.assertTrue(scores[row,j].isneginf())
                else:
                    val=sum(u[row,i] for i in subset)+sum(p[row,i,k] for i,k in combinations(subset,2))
                    torch.testing.assert_close(val,scores[row,j])
        torch.testing.assert_close(s.pooled(scores,space).logsumexp(1),scores.logsumexp(1))
        self.assertEqual([len(z) for z in self.space.ranges],[190,1140,4845])

    def test_mass(self):
        paths=torch.tensor([[[2,1],[1,2],[0,3]]])
        mass=torch.tensor([[.2,.4,.4]])
        space=s.Space(4)
        values=s.mixture(paths,mass.log(),space)[0]
        self.assertAlmostEqual(values[space.lookup[1,2]].item(),0.)
        self.assertAlmostEqual(values[space.lookup[0,3]].exp().item(),2/3,places=6)
        self.assertAlmostEqual(values[space.lookup[1,3]].item(),-6.)

    def test_token_alignment(self):
        seq=[[101,5,6,102],[101,6,102],[101,5,8,102]]
        h=np.array([[1,0],[0,1],[0,1],[1,0],[-1,0]],dtype=np.float16)
        match=s.sm.sf.align(h,np.array([0,2,3,5]),seq,[0,1,2])
        np.testing.assert_equal(match,np.array([[[0,0],[1,1]],[[1,1],[0,0]]]))
        item=s.d.Item('Where is Cedar?',(('Cedar','Blue Ridge'),('Blue Ridge','Cedar'),('Other','South Shore')))
        links=s.sm.sf.phrases(item)
        self.assertGreater(links[0,1,7],0)
        self.assertFalse(links[1,0].any())
        self.assertFalse(links[range(3),range(3)].any())

    def test_permutation_and_padding(self):
        x,a,n=self.data
        u,p,c,*_=self.net(x,a,n)
        torch.testing.assert_close(p,p.transpose(1,2))
        idx=torch.stack([torch.cat([torch.randperm(k),torch.arange(k,20)]) for k in n])
        r=torch.arange(len(n))
        xx=x[r[:,None],idx]
        aa=a[r[:,None,None],idx[:,:,None],idx[:,None,:]]
        for i,k in enumerate(n):
            xx[i,k:]=1000
            aa[i,k:]=1000
            aa[i,:,k:]=1000
        u2,p2,c2,*_=self.net(xx,aa,n)
        for i,k in enumerate(n):
            order=idx[i,:k]
            torch.testing.assert_close(u[i,order],u2[i,:k])
            torch.testing.assert_close(p[i,order][:,order],p2[i,:k,:k])
        torch.testing.assert_close(c,c2)

    def test_uniform(self):
        learned=self.net(*self.data)
        uniform=self.net(*self.data,uniform=True)
        for idx in (1,4,5):
            torch.testing.assert_close(learned[idx],uniform[idx])
        self.assertFalse(torch.equal(learned[0],uniform[0]))

    def test_gradients(self):
        net=s.sm.Joint().train()
        y=torch.tensor([self.space.lookup[tuple(range(k))] for k in (2,3,4,2,3)])
        parent=torch.zeros(5,20,20)
        parent[:,0,1]=1
        val=s.sm.loss(net,self.data,self.space,y,self.space.length[y]+1,parent)
        val.backward()
        self.assertTrue(val.isfinite())
        for v in net.parameters():
            self.assertTrue(v.grad.isfinite().all())
        self.assertTrue((net.message.weight.grad[:3].norm(dim=1)>0).all())
        self.assertGreater(net.size[-1].weight.grad.norm().item(),0.)

    def test_controls(self):
        v=s.signals(self.space,[self.net],s.cm.Network().eval(),self.data,
                    (torch.randn(5,20),torch.randn(5,20,20)),np.zeros((5,3)))
        self.assertTrue(v['size_features'].isfinite().all())
        params={'mean':[0.]*10,'scale':[1.]*10,'w':np.zeros((11,3))}
        out=s.select(v,self.space,(0.,0.,0.),params)
        self.assertEqual(tuple(out),ARMS)
        self.assertTrue(torch.equal(out['joint'],out['rank']))
        self.assertTrue(torch.equal(out['set'],out['pure_rank']))
        self.assertTrue(torch.equal(out['set'],out['no_path']))
        for pred in out.values():
            self.assertTrue((self.space.max_id[pred]<self.data[-1]).all())
        for group in self.space.ranges:
            self.assertTrue((v['path'][:,group].amax(1)==0).all())

    def test_replacement_bound(self):
        space=s.Space(9)
        n=torch.tensor([8,9]*25)
        delta=torch.randn(len(n),9,dtype=torch.double)
        scores=torch.randn(len(n),len(space.sets),dtype=torch.double)*4
        scores[space.max_id[None]>=n[:,None]]=-torch.inf
        alt=scores+delta@space.nodes.T.double()
        delta[torch.arange(9)>=n[:,None]]=-torch.inf
        for k,group in enumerate(space.ranges,2):
            choice=group[scores[:,group].argmax(1)]
            gaps,bounds=margins(scores,delta,choice,space,k)
            certified=(gaps>bounds).all(1)
            self.assertTrue(certified.any())
            self.assertTrue((group[alt[:,group].argmax(1)][certified]==choice[certified]).all())
            for i,j in enumerate(choice):
                chosen=set(space.sets[j])
                for t in range(1,k+1):
                    gains=[sum(float(delta[i,q]) for q in set(space.sets[z])-chosen)-sum(float(delta[i,q]) for q in chosen-set(space.sets[z]))
                           for z in group if len(chosen-set(space.sets[z]))==t and space.max_id[z]<n[i]]
                    self.assertAlmostEqual(float(bounds[i,t-1]),max(gains))


if __name__=='__main__':
    unittest.main()
