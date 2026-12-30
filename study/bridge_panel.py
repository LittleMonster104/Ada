"""Question-disjoint follow-up and frozen cross-encoder scores, without answer labels."""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel as d
import reader_panel as rp
import experiment as e
from compare_routes import read

BGE = {'config.json':'25dda0319f57e9de243c32eb7ecefa0768271afac6b5d8a94ba7f779198ab102',
       'tokenizer.json':'9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e',
       'model.safetensors':'c5ae4e262c60ed2fb507ec587358285377ec36ee0a2e6da029f0534272b06d36'}


def bodies(item):
    return {d.digest(['b',d.norm(b)]) for _,b in item.docs}


def allocate(paths,hd,md):
    primary, base = d.allocate(paths)
    prior,items,_ = rp.allocate(paths,hd,md)
    old = rp.h.validation.dev_panel(paths,base,md)[0]
    history = set((HERE/'exclude.txt').read_text().splitlines())
    for x in [*items.values(), *old.values()]:
        history.update(d.identifiers(x,()))
    for uid,(_,rs) in d.rows('mus',paths['mus']):
        if 'mus:'+uid in items:
            history.update(d.digest(['id',s]) for s in rs)
    source = {}
    with md.open() as handle:
        for line in handle:
            r = json.loads(line)
            roots = tuple(str(s['id']) for s in r['question_decomposition'])
            if r['id'] in old or 'musdev:'+r['id'] in items:
                history.update(d.digest(['id',s]) for s in roots)
            item = d.Item(r['question'],tuple((p['title'],p['paragraph_text']) for p in r['paragraphs']))
            source[r['id']] = (item,roots)
    plan = dict(fit=primary['fit'], tune=primary['eval'], calibration=prior['calibration'], eval={})
    blocked = set().union(*(bodies(items[k]) for group in plan.values() for ks in group.values() for k in ks))
    seen_bodies = set()
    overlap = {}
    for n,pool in [('mus',source), ('hot',dict(rp.hot_rows(hd)))]:
        chosen = plan['eval'][n] = []
        for uid in sorted(pool, key=lambda u:d.digest(['bridge-1',u])):
            item,roots = pool[uid]
            if not d.eligible(item,n=='hot'):
                continue
            b = bodies(item)
            ids = {d.digest(['q',d.norm(item.question)])} | {d.digest(['id',s]) for s in roots}
            if history & ids or blocked & b:
                continue
            key = n+'dev:'+uid
            d.require(key not in items,'repeated question')
            chosen.append(key)
            overlap[d.digest(key)] = dict(historical=sorted(history & b), within=sorted(seen_bodies & b))
            items[key] = item
            history.update(ids)
            seen_bodies.update(b)
            if len(chosen)==256:
                break
        d.require(len(chosen)==256,'too few questions: '+n+' '+str(len(chosen)))
    return plan,items,overlap


def encode(items, keys, config, weights, bge, device, proposals=None):
    import torch
    from tokenizers import Tokenizer
    from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification
    from dense_control import FILES, BertModel, BertConfig, load_file
    torch.set_num_threads(4)
    files = BGE if bge else FILES
    for name,expected in files.items():
        d.require(d.sha(weights if name=='model.safetensors' else config/name)==expected,name)
    tokenizer = Tokenizer.from_file(str(config/'tokenizer.json'))
    tokenizer.enable_truncation(max_length=512)
    cls, cfg = (XLMRobertaForSequenceClassification,XLMRobertaConfig) if bge else (BertModel,BertConfig)
    model = cls(cfg.from_json_file(str(config/'config.json')))
    state = load_file(weights)
    state.pop(('roberta.' if bge else '')+'embeddings.position_ids',None)
    model.load_state_dict(state)
    model = model.eval().to(device=device,dtype=torch.float16 if device=='mps' else torch.float32)
    scores = {}
    inputs = []
    for key in keys:
        x = items[key]
        docs = [t+' '+b for t,b in x.docs]
        if proposals is not None:
            texts = proposals[key]
        elif bge:
            texts = [(x.question,text) for text in docs]
        else:
            texts = [x.question]+docs
        inputs.extend((key,i,v.ids) for i,v in enumerate(tokenizer.encode_batch(texts)))
        scores[key] = [None]*len(texts)
    inputs.sort(key=lambda r:len(r[2]))
    start = time.monotonic()
    pad = 1 if bge else 0
    with torch.inference_mode():
        for step in range(0,len(inputs),32):
            batch = inputs[step:step+32]
            width = (len(batch[-1][2])+31)//32*32
            ids = torch.tensor([v+[pad]*(width-len(v)) for _,_,v in batch],device=device)
            mask = (ids!=pad).long()
            out = model(input_ids=ids,attention_mask=mask)
            if bge:
                values = out.logits.float().flatten().cpu().tolist()
            else:
                values = ((out.last_hidden_state.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)).cpu()
            for (key,j,_),v in zip(batch,values,strict=True):
                scores[key][j] = v
            if step%2048==0:
                print(step,len(inputs),round(time.monotonic()-start,2),flush=True)
    if not bge:
        scores = {k:(torch.stack(v[1:]) @ v[0]).tolist() for k,v in scores.items()}
    return {d.digest(k):v for k,v in scores.items()}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('hot','mus','hd','md','bge','config','weights','output'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--device',choices=['mps','cpu'],default='mps')
    a=cli.parse_args()
    plan, items, overlap = allocate(dict(hot=a.hot,mus=a.mus),a.hd,a.md)
    print('plan',d.digest(plan),flush=True)
    for n,keys in plan['eval'].items():
        print(n,{name:sum(bool(overlap[d.digest(k)][name]) for k in keys) for name in ('historical','within')},flush=True)
    keys=[k for group in plan.values() for ks in group.values() for k in ks]
    a.output.mkdir(exist_ok=False)
    for stage,subset in [('train',keys[:-512]),('eval',keys[-512:])]:
        logits=encode(items,subset,a.bge,a.bge/'model.safetensors',True,a.device)
        e.save(a.output/(stage+'.json'),dict(plan=d.digest(plan),device=a.device,bge=BGE,scores=logits))
        print(stage,d.digest(logits),flush=True)
    dense=encode(items,keys[-512:],a.config,a.weights,False,'cpu')
    e.save(a.output/'dense.json',dict(plan=d.digest(plan),scores=dense,overlap=overlap))
    print('dense',d.digest(dense))
