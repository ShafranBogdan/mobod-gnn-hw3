from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from solution import TARGETS, node_split
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "v2"


def make_blocks():
    z = np.load(OUT / "ego.npz")
    x = z["nodes"]
    h = z["second"]
    e = z["edges"]
    g = z["grid"]
    eg = z["edge_grid"]
    raw = x[z["root"]]
    blocks = {}
    ntype = x[:, 0].astype(int)
    indexes = np.unique(g[g > 0])
    mapped = []
    for t in (0, 1):
        rows = indexes[ntype[indexes] == t]
        sub = x[rows]
        keep = sub.std(0) > 0.02
        pca = PCA(n_components=32, svd_solver="randomized", random_state=17).fit(
            sub[::3, keep]
        )
        f = np.zeros((len(x), 32), np.float32)
        f[rows] = (
            pca.transform(sub[:, keep])
            / np.maximum(pca.explained_variance_, 0.1) ** 0.5
        )
        mapped.append(f)
    for key, feat in [
        ("neighbor", np.column_stack(mapped)),
        ("edge", e),
        ("second", h),
    ]:
        parts = []
        for start in range(0, len(g), 256):
            gg = g[start : start + 256]
            ee = eg[start : start + 256]
            observed = gg > 0
            attrs = e[ee]
            nf = feat[ee if key == "edge" else gg]
            b = []
            masks = [
                observed,
                observed & (attrs[:, :, 0] > 0.5),
                observed & (attrs[:, :, 1] > 0.5),
                observed & (ntype[gg] == 0),
                observed & (ntype[gg] == 1),
            ]
            if key == "second":
                masks = masks[:1]
            for m in masks:
                count = m.sum(1, keepdims=True)
                b.append(np.log1p(count))
                b.append((nf * m[:, :, None]).sum(1) / np.maximum(count, 1))
                if key != "second":
                    maximum = np.where(m[:, :, None], nf, -np.inf).max(1)
                    b.append(np.where(count > 0, maximum, 0.0))
            parts.append(np.column_stack(b).astype("f"))
        blocks[key] = np.vstack(parts)
    np.savez(OUT / "typed.npz", raw=raw, ids=z["ids"], **blocks)


def representation(data, fit):
    parts = []
    raw = data["raw"]
    typ = raw[:, 0].astype(int)
    for key in ["raw", "neighbor", "edge", "second"]:
        val = data[key]
        z = np.zeros_like(val)
        for t in (0, 1):
            ids = fit[typ[fit] == t]
            use = typ == t
            sc = StandardScaler().fit(val[ids])
            z[use] = np.clip(sc.transform(val[use]), -4, 4)
        if key == "raw":
            parts.extend(
                [
                    z,
                    np.maximum(z - 0.5, 0),
                    np.maximum(-z - 0.5, 0),
                    (val == 0).astype("f"),
                ]
            )
            continue
        pca = PCA(
            n_components=min(32, z.shape[1]), svd_solver="randomized", random_state=1
        ).fit(z[fit])
        v = pca.transform(z) / np.maximum(pca.explained_variance_, 0.2) ** 0.5
        parts.append(np.clip(v, -5, 5))
    return torch.from_numpy(np.column_stack([*parts, typ]).astype("f"))


class SmallNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.model = nn.Sequential(
            nn.Dropout(0.18),
            nn.Linear(width, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Dropout(0.5),
            nn.Linear(80, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(48, 5),
        )

    def forward(self, x):
        p = self.model(x)
        return p[:, :1] + p[:, 1:]


def run(split, epochs, seeds):
    data = np.load(OUT / "typed.npz")
    ix = pd.Index(data["ids"])
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    rn = ix.get_indexer(tr["index"])
    tn = ix.get_indexer(te["index"])
    tt = pd.Index(TARGETS)
    lt = tt.get_indexer(tr.label_type)
    le = tt.get_indexer(te.label_type)
    m, v = (
        node_split(tr, seed=split)
        if split
        else (np.ones(len(tr), bool), np.zeros(len(tr), bool))
    )
    fit = np.unique(rn[m])
    x = representation(data, fit)
    target = torch.full((len(ix), 4), -1.0)
    target[rn[m], lt[m]] = torch.tensor(tr.y.to_numpy()[m], dtype=torch.float32)
    for seed in seeds:
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        model = SmallNet(x.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.00075, weight_decay=0.03)
        ps = []
        ep = []
        for epoch in range(1, epochs + 1):
            model.train()
            for idx in torch.tensor(fit)[torch.randperm(len(fit))].split(256):
                y = target[idx]
                known = y >= 0
                opt.zero_grad(set_to_none=True)
                l = nn.functional.binary_cross_entropy_with_logits(
                    model(x[idx])[known], y[known]
                )
                l.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2)
                opt.step()
            if epoch in [4, 8, 12, 16, 24, 32] or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    p = model(x).sigmoid().numpy()
                ps.append(p)
                ep.append(epoch)
        arr = np.array(ps)
        np.savez_compressed(
            OUT / f"typed_{split}_{seed}.npz",
            epochs=ep,
            train=arr[:, rn, lt],
            test=arr[:, tn, le],
        )
        if split:
            print(
                split,
                seed,
                list(
                    zip(
                        ep,
                        [round(roc_auc_score(tr.y[v], p[rn[v], lt[v]]), 5) for p in ps],
                    )
                ),
                flush=True,
            )
