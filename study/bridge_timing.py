"""Warm single-question wall time from question and candidates to four paragraphs, without a reader."""
import argparse
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lazy_bridge as lazy
from sender_depth import b, d, e, f, bp, inputs
from chain_encode import items

ARMS = ('bge','first','bridge','lazy')
N = 48


def encoder(config, weights, bge):
    import torch
    from tokenizers import Tokenizer
    from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification
    from dense_control import FILES, BertModel, BertConfig, load_file
    for name, expected in (bp.BGE if bge else FILES).items():
        d.require(d.sha(weights if name == 'model.safetensors' else config/name) == expected, name)
    tokenizer = Tokenizer.from_file(str(config/'tokenizer.json'))
    tokenizer.enable_truncation(max_length=512)
    cls, cfg = (XLMRobertaForSequenceClassification,XLMRobertaConfig) if bge else (BertModel,BertConfig)
    model = cls(cfg.from_json_file(str(config/'config.json')))
    state = load_file(weights)
    state.pop(('roberta.' if bge else '')+'embeddings.position_ids',None)
    model.load_state_dict(state)
    device, dtype, pad = ('mps', torch.float16, 1) if bge else ('cpu', torch.float32, 0)
    model = model.eval().to(device=device, dtype=dtype)

    def encode(texts):
        batch = [v.ids for v in tokenizer.encode_batch(texts)]
        width = (max(map(len, batch)) + 31)//32*32
        ids = torch.tensor([v+[pad]*(width-len(v)) for v in batch], device=device)
        mask = (ids != pad).long()
        output = model(input_ids=ids, attention_mask=mask)
        if bge:
            return output.logits.float().flatten().cpu().tolist()
        hidden = (output.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return (hidden[1:] @ hidden[0]).tolist()
    return encode


def retrieve(arm, item, cross, dense, model, config, increasing):
    docs = [' '.join(doc) for doc in item.docs]
    raw = cross([(item.question, doc) for doc in docs])
    if arm == 'bge':
        return b.h.top(raw), 0
    row = f.document_features(item, dense([item.question] + docs))
    proposals = b.bm.messages(item, raw)
    if arm == 'lazy':
        record = b.features(row, raw, [0.] * len(proposals))
        def request(ids):
            return cross([proposals[j] for j in ids])
        selected, batches = lazy.select(record, model, config, increasing, request)
        return selected, sum(map(len, batches))
    n = len(proposals)//2 if arm == 'first' else len(proposals)
    values = cross(proposals[:n])
    # The second sender is masked in First; its placeholders never enter the first sender's peak.
    record = b.features(row, raw, values + [0.] * (len(proposals)-n))
    scores = b.channels(record, model, np.asarray(config['reader_beta']))
    return b.choose(scores, config['offset'], config['weight'], arm)[0], n


def benchmark(args):
    import torch
    torch.set_num_threads(4)
    frozen, train, _ = inputs()
    config = frozen['params']['mus']
    model, _ = f.fit(dict(hot=args.hot, mus=args.mus), 'mus', frozen, train)
    increasing = lazy.directions(model[1])
    data = dict(items(args.dev, False))
    old = [row for row in frozen['rows'] if row['dataset']=='mus']
    cross = encoder(args.bge, args.bge/'model.safetensors', True)
    dense = encoder(args.config, args.weights, False)
    rows = []
    with torch.inference_mode():
        for i, row in enumerate(old[N:N+4] + old[:N]):
            item = data[row['uid']]
            times, calls, sets = {}, {}, {}
            shift = i % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                torch.mps.synchronize()
                t = perf_counter_ns()
                sets[arm], calls[arm] = retrieve(arm, item, cross, dense, model, config, increasing)
                torch.mps.synchronize()
                times[arm] = perf_counter_ns() - t
            if i >= 4:
                rows.append(dict(uid=row['uid'], ns=times, calls=calls, slates=sets))
            if (i+1)%4 == 0:
                print('timed', len(rows), flush=True)
    return dict(policy=f.FROZEN, warmup=4, arms=list(ARMS), torch=str(torch.__version__), threads=4, rows=rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('hot','mus','dev','bge','config','weights','output'):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    result = benchmark(args)
    e.save(args.output, result)
    print(d.digest(result))
