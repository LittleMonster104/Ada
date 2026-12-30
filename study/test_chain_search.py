"""Optional model-level checks on synthetic inputs, without checkpoints or source data."""
from pathlib import Path
import sys
import unittest
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import chain_search as cs
import chain_hot_eval as hot


class ChainSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(21)
        cls.net=cs.model.Network().eval()
        cls.data=(torch.randn(9,10,57),torch.randn(9,10,10,34),torch.arange(2,11))
        cls.ext=torch.randn(9,10),torch.randn(9,10,10)
        cls.w=(.5,.5,0.)

    def test_two_step_reference(self):
        h,_=self.net.start(self.data[0])
        raw,links=self.ext
        results=hot.pairs(self.net,self.data,self.ext,self.w)
        for i,n in enumerate(self.data[2].tolist()):
            x,a=h[i:i+1],self.data[1][i:i+1]
            scores=self.net.step(x,a,torch.empty((1,0),dtype=torch.long))[0][0,:n]
            p=(scores+.5*raw[i,:n]).softmax(0)
            pairs,paths={},{}
            for j in range(n):
                q=self.net.step(x,a,torch.tensor([[j]]))[0][0,:n]+.5*(raw[i,:n]+links[i,j,:n])
                q[j]=-torch.inf
                q=q.softmax(0)
                for k in range(n):
                    if k!=j:
                        key=tuple(sorted((j,k)))
                        paths[j,k]=(p[j]*q[k]).item()
                        pairs[key]=pairs.get(key,0.)+paths[j,k]
            self.assertAlmostEqual(sum(pairs.values()),1.,places=6)
            self.assertEqual(results['chain'][i].tolist(),list(max(pairs,key=pairs.get)))
            for mode,width in [('greedy',1),('beam',4)]:
                roots=p.argsort(descending=True)[:width].tolist()
                eligible={k:v for k,v in paths.items() if k[0] in roots}
                self.assertEqual(results[mode][i].tolist(),sorted(max(eligible,key=eligible.get)))

    def test_pair_order(self):
        target=torch.tensor([[0,1]]*9)
        a=hot.hot.loss(self.net,self.data,target)
        b=hot.hot.loss(self.net,self.data,target.flip(1))
        torch.testing.assert_close(a,b)
        self.assertTrue(a.isfinite())

    def test_padding_and_stopping(self):
        data=tuple(z[2:] for z in self.data)
        external=tuple(z[2:] for z in self.ext)
        paths,stop=cs.search(self.net,data,external,self.w)
        torch.testing.assert_close(stop.exp().sum(1),torch.ones(len(stop)))
        for result,length in zip(paths,[2,3,4]):
            for ids,n in zip(result.tolist(),data[2]):
                self.assertEqual(len(set(ids)),length)
                self.assertTrue(0<=min(ids)<=max(ids)<n)
        x,a,n=map(torch.clone,data)
        for i,num in enumerate(n):
            x[i,num:]=1e4
            a[i,num:]=1e4
            a[i,:,num:]=1e4
        altered,p=cs.search(self.net,(x,a,n),external,self.w)
        torch.testing.assert_close(p,stop)
        for original,updated in zip(paths,altered):
            self.assertTrue(torch.equal(original,updated))

    def test_sender_change_needs_two_predecessors(self):
        data=tuple(z[2:] for z in self.data)
        external=tuple(z[2:] for z in self.ext)
        paths,_=cs.search(self.net,data,external,self.w)
        fixed,_=cs.search(self.net,data,external,self.w,mode='fixed')
        self.assertTrue(torch.equal(paths[0],fixed[0]))

    def test_search_stable_order(self):
        scores=torch.zeros(1,2)
        paths=torch.tensor([[[2],[0]]])
        logp=torch.tensor([[[0.,0.,-torch.inf],[-torch.inf,0.,0.]]])
        _,selected,_,_=cs.extend(scores,paths,logp,4)
        self.assertEqual(selected.tolist(),[[[2,0],[2,1],[0,1],[0,2]]])

    def test_gradient(self):
        net=cs.model.Network().train()
        data=tuple(z[2:] for z in self.data)
        paths=torch.tensor([[0,1,2,3],[2,0,1,-1],[0,1,-1,-1],[3,2,0,1],[0,2,3,1],[0,1,2,-1],[0,2,3,4]])
        parent=torch.zeros(7,4,3)
        parent[:,2,1]=1
        parent[:,3,:2]=1
        loss=cs.model.loss(net,data,paths,parent)
        loss.backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(net.link[-1].weight.grad[0].norm().item(),0.)
        self.assertGreater(net.next[-1].weight.grad[1].norm().item(),0.)
        self.assertGreater(net.local.weight.grad[1].norm().item(),0.)


if __name__=='__main__':
    unittest.main()
