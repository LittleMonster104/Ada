"""Encode the questions, titles and passages for Chain, without using annotations."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel as d
import experiment as e
from validation import DEV

MINILM={'config.json':'953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41',
        'tokenizer.json':'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
        'model.safetensors':'53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'}


def items(path,training):
    d.require(d.sha(path)==(d.SOURCES['mus'] if training else DEV),'wrong MuSiQue data')
    with path.open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            yield d.digest(('mus:' if training else 'musdev:')+r['id']),d.Item(r['question'],tuple(
                (p['title'],p['paragraph_text']) for p in r['paragraphs']))


def texts(item):
    return [item.question]+[t for t,_ in item.docs]+[t+' '+b for t,b in item.docs]


def vocabulary(source,training):
    index={}
    for uid,item in items(source,training):
        for s in texts(item):
            index.setdefault(s,len(index))
    return index


def encode(index,model,tokenizer,device):
    import torch
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=256)
    seq=[]
    words=list(index)
    for start in range(0,len(index),2048):
        seq.extend(x.ids for x in tokenizer.encode_batch(words[start:start+2048]))
    order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
    out=np.empty((len(seq),384),np.float32)
    with torch.inference_mode():
        for pos in range(0,len(order),96):
            ix=order[pos:pos+96]
            width=(len(seq[ix[-1]])+15)//16*16
            ids=torch.tensor([seq[i]+[0]*(width-len(seq[i])) for i in ix],device=device)
            mask=(ids!=0).long()
            h=model(input_ids=ids,attention_mask=mask).last_hidden_state.float()
            pooled=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
            out[ix]=torch.nn.functional.normalize(pooled).cpu().numpy()
            if pos%19200==0:
                print(pos,len(order),flush=True)
    d.require(np.allclose(np.linalg.norm(out,axis=1),1,atol=1e-5),'invalid embeddings')
    return out


def load(source,training,cache):
    tag='train' if training else 'dev'
    index=vocabulary(source,training)
    path=cache/(tag+'.npy')
    meta=json.loads((cache/(tag+'.json')).read_bytes())
    d.require(meta['texts']==d.digest(list(index)) and meta['model']==MINILM and meta['vectors']==d.sha(path),'feature drift')
    return index,np.load(path,allow_pickle=False,mmap_mode='r')


def run(args):
    from dense_control import BertConfig,BertModel,load_file,torch
    from tokenizers import Tokenizer
    for name,h in MINILM.items():
        d.require(d.sha(args.model/name)==h,name)
    torch.set_num_threads(4)
    tokenizer=Tokenizer.from_file(str(args.model/'tokenizer.json'))
    model=BertModel(BertConfig.from_json_file(args.model/'config.json'))
    state=load_file(args.model/'model.safetensors')
    state.pop('embeddings.position_ids')
    model.load_state_dict(state)
    model.eval().to(device=args.device,dtype=torch.float16 if args.device=='mps' else torch.float32)
    args.cache.mkdir(mode=0o700,exist_ok=False)
    for tag,source in [('train',args.train),('dev',args.dev)]:
        ix=vocabulary(source,tag=='train')
        v=encode(ix,model,tokenizer,args.device)
        path=args.cache/(tag+'.npy')
        with path.open('xb') as f:
            np.save(f,v,allow_pickle=False)
        print(tag,len(ix),d.sha(path),flush=True)
        e.save(args.cache/(tag+'.json'),dict(texts=d.digest(list(ix)),model=MINILM,vectors=d.sha(path),device=args.device))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('train','dev','model','cache'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='mps')
    run(cli.parse_args())
