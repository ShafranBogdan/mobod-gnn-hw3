from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from solution import TARGETS, node_split
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "v2"


def block(n, h):
    return nn.Sequential(nn.Linear(n, h), nn.LayerNorm(h), nn.SiLU())


class EgoGNN(nn.Module):
    def __init__(self, n, e, drop, hidden=48):
        super().__init__()
        self.node = block(n, hidden)
        self.second = block(n, 24)
        self.edge = block(e, 16)
        self.message = block(hidden + 24 + 16, hidden)
        self.attn = nn.Linear(hidden, 1)
        self.center = block(n, hidden)
        self.dropout = nn.Dropout(drop)
        self.combine = nn.Sequential(
            nn.Linear(hidden * 4 + 1, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(64, 5),
        )

    def forward(self, bundle, idx):
        nodes, second, edges, grid, eg, root = bundle
        nb = grid[idx]
        mask = (nb != 0).unsqueeze(-1)
        x = nodes[nb]
        edge = edges[eg[idx]]
        msg = self.message(
            torch.cat((self.node(x), self.second(second[nb]), self.edge(edge)), dim=-1)
        )
        count = mask.sum(1).clamp(min=1)
        mean = (msg * mask).sum(1) / count
        maximum = msg.masked_fill(~mask, -10000.0).amax(1)
        maximum = torch.where(mask.any(1), maximum, 0.0)
        weight = (
            torch.softmax(self.attn(msg).masked_fill(~mask, -10000.0), dim=1) * mask
        )
        weighted = (msg * weight).sum(1)
        center = self.center(nodes[root[idx]])
        logits = self.combine(
            self.dropout(
                torch.cat(
                    (center, mean, maximum, weighted, count.float().log1p()), dim=1
                )
            )
        )
        return logits[:, :1] + logits[:, 1:]


def run(seed, split, epochs, tag, drop=0.35):
    torch.manual_seed(seed)
    torch.set_num_threads(5)
    archive = np.load(OUT / "ego.npz")
    ids = archive["ids"]
    ix = pd.Index(ids)
    bundle = [
        torch.from_numpy(archive[k])
        for k in ["nodes", "second", "edges", "grid", "edge_grid", "root"]
    ]
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    trn = ix.get_indexer(tr["index"])
    tt = ix.get_indexer(te["index"])
    tasks = pd.Index(TARGETS)
    lab = tasks.get_indexer(tr.label_type)
    tlab = tasks.get_indexer(te.label_type)
    if split:
        m, v = node_split(tr, seed=split)
    else:
        m = np.ones(len(tr), bool)
        v = np.zeros(len(tr), bool)
    target = torch.full((len(ids), 4), -1.0)
    target[trn[m], lab[m]] = torch.tensor(tr.y.to_numpy()[m], dtype=torch.float32)
    train_ids = torch.as_tensor(np.unique(trn[m]))
    pred_ids = torch.arange(len(ids))
    model = EgoGNN(bundle[0].shape[1], bundle[2].shape[1], drop)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.025)
    ps = []
    metrics = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in train_ids[torch.randperm(len(train_ids))].split(256):
            y = target[idx]
            known = y >= 0
            opt.zero_grad(set_to_none=True)
            l = nn.functional.binary_cross_entropy_with_logits(
                model(bundle, idx)[known], y[known]
            )
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
        if epoch in [3, 5, 8, 12, 16, 20, 24, 32] or epoch == epochs:
            model.eval()
            with torch.no_grad():
                p = torch.cat(
                    [model(bundle, idx).sigmoid() for idx in pred_ids.split(384)]
                ).numpy()
            ps.append((epoch, p))
            if split:
                auc = roc_auc_score(tr.y[v], p[trn[v], lab[v]])
                print(tag, epoch, round(auc, 5), flush=True)
                metrics.append((epoch, auc))
    np.savez_compressed(
        OUT / f"{tag}.npz",
        epochs=np.array([i for i, _ in ps]),
        train=np.array([p[trn, lab] for _, p in ps]),
        test=np.array([p[tt, tlab] for _, p in ps]),
    )
    if not split:
        torch.save(model.state_dict(), OUT / f"{tag}.pt")
    return metrics
