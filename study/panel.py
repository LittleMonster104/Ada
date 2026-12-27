"""Pinned public training subsets only. Selector and retriever see only Item.
Usage: python -I panel.py HOT_PARQUET MUS_JSONL (Python >=3.11).
"""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
SOURCES = {'hot':'76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68',
           'mus':'83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a'}
EXCLUDE = '4d02346abe96620c507eba90da2e30bd26b544b301c7efea1ce038f774c34387'
N_FIT, N_EVAL, N_READ = 96, 128, 32
SEED = 20261226


def require(ok, error):
    if not ok:
        raise ValueError(error)


def encode(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@dataclass(frozen=True)
class Item:
    question: str
    docs: tuple


@dataclass(frozen=True)
class Gold:
    support: frozenset
    refs: tuple


def rows(name,path,with_gold=False):
    require(sha(path)==SOURCES[name],'source drift: '+name)
    if name=='hot':
        import pyarrow.parquet as pq
        cols=['id','question','context']+(['answer','supporting_facts'] if with_gold else [])
        for batch in pq.ParquetFile(path).iter_batches(512,columns=cols):
            for row in batch.to_pylist():
                ctx=row['context']
                if with_gold:
                    yield row['id'],Gold(frozenset(ctx['title'].index(t) for t in row['supporting_facts']['title']), (row['answer'],))
                else:
                    docs=tuple((t,''.join(ss)) for t,ss in zip(ctx['title'],ctx['sentences'],strict=True))
                    yield row['id'],(Item(row['question'],docs),())
    else:
        with Path(path).open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                ps=row['paragraphs']
                if with_gold:
                    yield row['id'],Gold(frozenset(i for i,p in enumerate(ps) if p['is_supporting']),
                                         (row['answer'],*row['answer_aliases']))
                else:
                    docs=tuple((p['title'],p['paragraph_text']) for p in ps)
                    roots=tuple(str(sub['id']) for sub in row['question_decomposition'])
                    yield row['id'],(Item(row['question'],docs),roots)


def norm(s):
    return ' '.join(s.casefold().split())


def identifiers(item,roots):
    return ({digest(['q',norm(item.question)])} | {digest(['t',norm(t)]) for t,b in item.docs}
            | {digest(['b',norm(b)]) for t,b in item.docs} | {digest(['id',i]) for i in roots})


def eligible(x, title_keyed):
    sizes=sorted((len(encode(d).encode()) for d in x.docs),reverse=True)
    return (6<=len(sizes)<=20 and (not title_keyed or len({norm(t) for t,_ in x.docs})==len(sizes))
            and all(t.strip() and b.strip() for t,b in x.docs) and x.question.strip()
            and sum(sizes[:4])+len(encode(x.question).encode())<=6500)


def allocate(paths):
    require(sha(HERE/'exclude.txt')==EXCLUDE,'exclusions changed')
    used=set((HERE/'exclude.txt').read_text().splitlines())
    panels={'fit':{},'eval':{}}
    visible={}
    # Smaller corpus first to avoid exhausting the pool of disjoint candidates.
    for name in ('mus','hot'):
        pool=dict(rows(name,paths[name]))
        require(len(pool)=={'mus':19938,'hot':45224}[name],'wrong source count')
        chosen=[]
        for uid in sorted(pool,key=lambda u:digest(['acl-r2',u])):
            item,roots=pool[uid]
            if not eligible(item, name=='hot'):
                continue
            ids=identifiers(item,roots)
            if used & ids:
                continue
            used.update(ids)
            key=name+':'+uid
            chosen.append(key)
            visible[key]=item
            if len(chosen)==N_FIT+N_EVAL:
                break
        require(len(chosen)==N_FIT+N_EVAL,'too few disjoint items')
        panels['fit'][name]=chosen[:N_FIT]
        panels['eval'][name]=chosen[N_FIT:]
        del pool
    return panels,visible


def references(paths,group):
    labels={}
    for name,keys in group.items():
        wanted=set(keys)
        for uid,g in rows(name,paths[name],True):
            key=name+':'+uid
            if key in wanted:
                require(g.support and g.refs[0].strip(),'missing reference')
                labels[key]=g
        require(wanted<=labels.keys(),'incomplete references')
    return labels


if __name__=='__main__':
    import sys
    panel,items=allocate(dict(zip(SOURCES,sys.argv[1:],strict=True)))
    print(digest(panel),len(items),Counter(len(x.docs) for x in items.values()))
