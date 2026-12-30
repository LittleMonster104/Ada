"""Fit one-round routing controls inspired by published mechanisms, not native agent systems."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as e
from panel import SEED, allocate, digest, references, require, sha

EDGES = [(r, s) for r in range(4) for s in range(4) if r != s]
GRAPHS = list(combinations(range(12), 4))
MASK = torch.eye(12)[torch.tensor(GRAPHS)].sum(1)
DST, SRC = torch.tensor(EDGES).T
ARMS = ('swarm', 'prune', 'designer', 'tree', 'ucb')


def inputs(item):
    ix = e.Search(item)
    messages = [e.words(s) - ix.q for s in ix.local]
    edges = np.array([[ix.sim(messages[s], ix.fields[r][j]) for j in ix.rest] for r, s in EDGES])
    peaks = edges.max(axis=1)
    base = np.array(ix.direct)[ix.rest]
    nodes = np.zeros((5, 12))
    nodes[:, :5] = np.eye(5)
    for i in range(4):
        nodes[i, 5:9] = [ix.sim(ix.q, e.words(ix.local[i])), len(messages[i]) / 100,
                         peaks[SRC.numpy() == i].mean(), peaks[DST.numpy() == i].mean()]
    nodes[4, 9:] = [len(ix.q) / 20, base[0], base[1] - base[2]]
    return ix, edges, base, nodes


def retrieve(data, links):
    ix, edges, base, _ = data
    scores = base + edges[np.asarray(links)].mean(axis=-2)
    return [sorted(ix.first + [ix.rest[i] for i in pair])
            for pair in np.argsort(-scores, kind='stable')[:, :2]]


class TaskGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 16))
        self.decoder = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        neighbors = (x.sum(1, keepdim=True) - x) / 4
        mu, log_sd = self.encoder(torch.cat([x, neighbors], -1)).chunk(2, -1)
        log_sd = log_sd.clamp(-5, 2)
        z = mu + torch.randn_like(mu) * log_sd.exp() if self.training else mu
        task = z[:, 4:5].expand(-1, 12, -1)
        logits = self.decoder(torch.cat([z[:, SRC], z[:, DST], task], -1)).squeeze(-1)
        kl = (mu.square() + (2 * log_sd).exp() - 1 - 2 * log_sd).mean() / 2
        return logits, kl


def graph_fit(arm, x, rewards, test):
    torch.manual_seed(SEED)
    net = TaskGraph() if arm == 'designer' else None
    logits = nn.Parameter(torch.zeros(1, 12))
    opt = torch.optim.Adam(net.parameters() if net else [logits], lr=0.01 if net else 0.1)
    for _ in range(100):
        opt.zero_grad()
        if net:
            logits, kl = net(x)
        # Conditional Bernoulli law given four edges; exact expectation replaces Monte Carlo.
        probs = (logits @ MASK.T).softmax(-1)
        loss = -(probs * rewards).sum(1).mean()
        if arm in ('prune', 'designer'):
            matrix = torch.zeros(len(logits), 4, 4)
            matrix[:, DST, SRC] = logits.sigmoid()
            loss = loss + 0.001 * torch.linalg.matrix_norm(matrix, ord='nuc').mean()
        if net:
            loss = loss + 0.001 * (kl + (1 - matrix[:, DST, SRC]).square().mean())
        loss.backward()
        opt.step()
    with torch.no_grad():
        if net:
            logits = net.eval()(test)[0]
        scores = logits.expand(len(test), -1)
        require(torch.isfinite(scores).all(), 'training failed')
        return [sorted(row[:4]) for row in scores.argsort(descending=True, stable=True).tolist()]


def tree_search(reward):
    rng = np.random.default_rng(SEED)
    stats = {(): [0, 0.]}
    for _ in range(256):
        path = ()
        while len(path) < 4:
            start = 3 * len(path)
            children = [path + (i,) for i in range(start, start + 3)]
            unseen = [c for c in children if c not in stats]
            if unseen:
                path = unseen[int(rng.integers(len(unseen)))]
                stats[path] = [0, 0.]
                break
            def uct(child):
                n, total = stats[child]
                return total / n + np.sqrt(2 * np.log(stats[path][0]) / n)
            path = max(children, key=uct)
        rollout = path + tuple(3 * j + int(rng.integers(3)) for j in range(len(path), 4))
        score = reward[rollout]
        for depth in range(len(path) + 1):
            node = stats[path[:depth]]
            node[0] += 1
            node[1] += score
    return list(max((g for g in stats if len(g) == 4), key=reward.get))


def ucb_routes(train, gold, test):
    visits = np.zeros(12)
    total = np.zeros(12)
    rng = np.random.default_rng(SEED)
    def choose(row):
        similarity = 0.6 * (2 * row[1].max(1) - 1)
        rep = (total + 1) / (visits + 1)
        bonus = 0.3 * np.sqrt(np.log(visits.sum() + 1.01) / (visits + 1e-8))
        scores = (rep + similarity / 2 + bonus) / (1 + np.exp(-10 * (similarity - 0.4)))
        scores += rng.uniform(-1e-5, 1e-5, 12)
        return (scores.reshape(4, 3).argmax(1) + np.arange(4) * 3).tolist()
    for row, label in zip(train, gold, strict=True):
        route = choose(row)
        total[route] += e.hit(retrieve(row, [route])[0], label)
        visits[route] += 1
    return [choose(row) for row in test]


def run(paths):
    torch.set_num_threads(1)
    plan, items = allocate(paths)
    require(digest(plan) == e.PLAN, 'panel drift')
    labels = references(paths, plan['fit'])
    rows = {}
    for name, keys in plan['eval'].items():
        train_keys = plan['fit'][name]
        train = [inputs(items[k]) for k in train_keys]
        test = [inputs(items[k]) for k in keys]
        gold = [labels[k] for k in train_keys]
        rewards = torch.tensor([[e.hit(s, g) for s in retrieve(t, GRAPHS)]
                                for t, g in zip(train, gold, strict=True)])
        def nodes(data):
            return torch.tensor(np.stack([d[3] for d in data]), dtype=torch.float32)
        routes = {arm: graph_fit(arm, nodes(train), rewards, nodes(test)) for arm in ARMS[:3]}
        best = tree_search(dict(zip(GRAPHS, rewards.double().mean(0).tolist(), strict=True)))
        routes['tree'] = [best] * len(test)
        routes['ucb'] = ucb_routes(train, gold, test)
        for i, k in enumerate(keys):
            rows[digest(k)] = {a: routes[a][i] for a in ARMS}
        print(name, {a: len(set(map(tuple, routes[a]))) for a in ARMS})
    return dict(plan=e.PLAN, seed=SEED, torch=str(torch.__version__), code=sha(__file__), routes=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('hot', 'mus', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    e.save(args.output, run(dict(hot=args.hot, mus=args.mus)))
