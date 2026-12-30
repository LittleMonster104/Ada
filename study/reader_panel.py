"""New development questions, excluding every previous fitting and reader-training passage."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hybrid_panel as h
import panel as d
import experiment as e

HOT_DEV = 'c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6'
SIZE = 64


def hot_rows(path, gold=False):
    import pyarrow.parquet as pq
    d.require(d.sha(path) == HOT_DEV, 'HotpotQA dev drift')
    columns = ['id', 'context', 'answer', 'supporting_facts'] if gold else ['id', 'context', 'question']
    for row in pq.ParquetFile(path).read(columns=columns).to_pylist():
        c = row['context']
        if gold:
            yield row['id'], d.Gold(frozenset(c['title'].index(t) for t in row['supporting_facts']['title']), (row['answer'],))
        else:
            docs = tuple((t, ''.join(s)) for t, s in zip(c['title'], c['sentences'], strict=True))
            yield row['id'], (d.Item(row['question'], docs), ())


def allocate(paths, hotdev, dev):
    old, items, _ = h.allocate(paths, dev)
    recent = set(sum(old['eval'].values(), []))
    fit = set(sum(old['fit'].values(), []) + sum([ks[:d.N_READ] for ks in old['eval'].values()], []))
    prior, _ = h.validation.dev_panel(paths, {k: x for k, x in items.items() if k not in recent}, dev)
    used = set((HERE / 'exclude.txt').read_text().splitlines())
    training = set()
    for k, x in items.items():
        used.update(d.identifiers(x, ()))
        if k in fit:
            training.update(d.identifiers(x, ()))
    for uid, (_, roots) in d.rows('mus', paths['mus']):
        if 'mus:' + uid in items:
            used.update(d.digest(['id', i]) for i in roots)
    pool = {}
    with dev.open(encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            x = d.Item(r['question'], tuple((p['title'], p['paragraph_text']) for p in r['paragraphs']))
            roots = tuple(str(q['id']) for q in r['question_decomposition'])
            if r['id'] in prior:
                used.update(d.identifiers(x, roots))
            else:
                pool[r['id']] = (x, roots)
    plan = {'fit': old['fit'], 'calibration': {n: ks[:d.N_READ] for n, ks in old['eval'].items()}, 'eval': {}}
    overlap = {}
    for name, source in [('mus', pool), ('hot', dict(hot_rows(hotdev)))]:
        selected = plan['eval'][name] = []
        for uid in sorted(source, key=lambda u: d.digest(['adaptive-read-1', u])):
            x, roots = source[uid]
            if not d.eligible(x, name == 'hot'):
                continue
            titles = {d.digest(['t', d.norm(t)]) for t, _ in x.docs}
            bodies = {d.digest(['b', d.norm(b)]) for _, b in x.docs}
            ids = d.identifiers(x, roots)
            if used & (ids - titles - bodies) or training & bodies or len(used & bodies) > int(name == 'mus'):
                continue
            if name == 'hot' and used & titles:
                continue
            k = name + 'dev:' + uid
            overlap[d.digest(k)] = sorted(used & bodies)
            used.update(ids)
            training.update(bodies)
            selected.append(k)
            items[k] = x
            if len(selected) == SIZE:
                break
        d.require(len(selected) == SIZE, 'insufficient dev questions')
    return plan, items, overlap


def encode(plan, items, config, weights):
    import torch
    from dense_control import BertConfig, BertModel, BertTokenizerFast, FILES, load_file
    for name, expected in FILES.items():
        d.require(d.sha(weights if name == 'model.safetensors' else config / name) == expected, name)
    torch.set_num_threads(4)
    tok = BertTokenizerFast(tokenizer_file=str(config / 'tokenizer.json'))
    model = BertModel(BertConfig.from_json_file(config / 'config.json')).eval()
    state = load_file(weights)
    state.pop('embeddings.position_ids', None)
    model.load_state_dict(state)
    scores = {}
    with torch.inference_mode():
        for keys in plan['eval'].values():
            for key in keys:
                x = items[key]
                texts = [x.question] + [f'{t} {b}' for t, b in x.docs]
                batch = tok(texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
                mask = batch['attention_mask'].unsqueeze(-1)
                vec = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
                scores[d.digest(key)] = (vec[1:] @ vec[0]).tolist()
    return scores


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('hot', 'mus', 'hotdev', 'dev', 'config', 'weights', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    plan, items, overlap = allocate(dict(hot=args.hot, mus=args.mus), args.hotdev, args.dev)
    print(d.digest(plan), sum(map(len, overlap.values())), flush=True)
    e.save(args.output, dict(plan=d.digest(plan), overlap=overlap, scores=encode(plan, items, args.config, args.weights)))
