"""Outcome-blind hybrid extension: original fitting panels, fresh disjoint evaluation panels."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as e
import panel as d
import validation

SIZE = 256


def allocate(paths, dev):
    plan, items = d.allocate(paths)
    d.require(d.digest(plan) == e.PLAN, 'primary panel drift')
    old_dev, _ = validation.dev_panel(paths, items, dev)
    used = set((HERE / 'exclude.txt').read_text().splitlines())
    for x in [*items.values(), *old_dev.values()]:
        used.update(d.identifiers(x, ()))
    with dev.open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in old_dev:
                used.update(d.digest(['id', str(q['id'])]) for q in row['question_decomposition'])
    fresh = {}
    overlaps = {}
    for name in ('mus', 'hot'):
        pool = dict(d.rows(name, paths[name]))
        if name == 'mus':
            for k in items:
                if k.startswith('mus:'):
                    used.update(d.identifiers(*pool[k[4:]]))
        chosen = fresh[name] = []
        for uid in sorted(pool, key=lambda u: d.digest(['hybrid-1', u])):
            item, roots = pool[uid]
            if not d.eligible(item, name == 'hot'):
                continue
            ids = d.identifiers(item, roots)
            titles = {d.digest(['t', d.norm(t)]) for t, _ in item.docs}
            if used & (ids - titles if name == 'mus' else ids):
                continue
            k = name + ':' + uid
            d.require(k not in items, 'repeated question')
            overlaps[d.digest(k)] = bool(used & titles)
            chosen.append(k)
            items[k] = item
            used.update(ids)
            if len(chosen) == SIZE:
                break
        d.require(len(chosen) == SIZE, 'insufficient disjoint questions')
        del pool
    return dict(fit=plan['fit'], eval=fresh), items, overlaps


def encode(paths, dev, config, weights):
    import torch
    from dense_control import BertConfig, BertModel, BertTokenizerFast, FILES, load_file
    plan, items, overlap = allocate(paths, dev)
    print('frozen plan', d.digest(plan), 'repeated titles', sum(overlap.values()), flush=True)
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
        for groups in plan.values():
            for keys in groups.values():
                for key in keys:
                    item = items[key]
                    texts = [item.question] + [f'{t} {b}' for t, b in item.docs]
                    batch = tok(texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
                    mask = batch['attention_mask'].unsqueeze(-1)
                    vec = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
                    dot = vec[1:] @ vec[0]
                    d.require(torch.isfinite(dot).all(), 'non-finite score')
                    scores[d.digest(key)] = dot.tolist()
    return dict(plan=d.digest(plan), overlap=overlap, files=FILES, scores=scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('hot', 'mus', 'dev', 'config', 'weights', 'out'):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    e.save(a.out, encode(dict(hot=a.hot, mus=a.mus), a.dev, a.config, a.weights))
