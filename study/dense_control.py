"""Rank the pinned panels with facebook/contriever-msmarco, without reader or label access."""
import argparse
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import PLAN, save
from panel import allocate, digest, require, sha

FILES = {
    'config.json': '56dc991b1bc2b4c52208e2c4c88e46b9e4a31a4bbaa335f2319e3dcdb8ed33be',
    'tokenizer.json': '5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b',
    'model.safetensors': '185c2c743bbb9ec15727575a931dd95fdf035e1fc377dd846a9a4f9fa89dd54b',
}


@torch.inference_mode()
def rank(paths, config_dir, weights):
    torch.set_num_threads(4)
    for name, expected in FILES.items():
        require(sha(weights if name == 'model.safetensors' else config_dir / name) == expected, name)
    plan, items = allocate(paths)
    require(digest(plan) == PLAN, 'panel drift')
    tokenizer = BertTokenizerFast(tokenizer_file=str(config_dir / 'tokenizer.json'))
    model = BertModel(BertConfig.from_json_file(config_dir / 'config.json')).eval()
    state = load_file(weights)
    state.pop('embeddings.position_ids', None)
    model.load_state_dict(state)
    rankings = {}
    for keys in plan['eval'].values():
        for k in keys:
            item = items[k]
            texts = [item.question] + [f'{title} {body}' for title, body in item.docs]
            batch = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
            mask = batch['attention_mask'].unsqueeze(-1)
            h = model(**batch).last_hidden_state
            vectors = (h * mask).sum(1) / mask.sum(1)
            scores = vectors[1:] @ vectors[0]
            require(torch.isfinite(scores).all(), 'invalid retrieval score')
            rankings[digest(k)] = scores.tolist()
    return dict(plan=PLAN, files=FILES, scores=rankings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('hot', 'mus', 'config_dir', 'weights', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    save(args.output, rank(dict(hot=args.hot, mus=args.mus), args.config_dir, args.weights))
