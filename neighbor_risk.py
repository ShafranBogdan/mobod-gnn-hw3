from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from solution import TARGETS, node_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "v2"


def pool_predictions(raw, risk, g, eg, edges):
    nscore = risk[g]
    e = edges[eg]
    types = raw[g, 0]
    valid = g > 0
    parts = []
    for mask in [
        valid,
        valid & (types == 0),
        valid & (types == 1),
        valid & (e[:, :, 0] == 1),
        valid & (e[:, :, 1] == 1),
    ]:
        n = mask.sum(1)
        cnt = n.clip(min=1)
        mean = (nscore * mask).sum(1) / cnt
        second = (nscore**2 * mask).sum(1) / cnt
        mx = np.where(mask, nscore, -100).max(1)
        mn = np.where(mask, nscore, 100).min(1)
        parts.extend(
            [
                np.log1p(n),
                mean,
                np.sqrt(np.maximum(0, second - mean**2)),
                np.where(n, mx, 0),
                np.where(n, mn, 0),
            ]
        )
    return np.column_stack(parts)


def run(split):
    data = np.load(OUT / "ego.npz")
    x = data["nodes"]
    rt = data["root"]
    g = data["grid"]
    eg = data["edge_grid"]
    edges = data["edges"]
    ix = pd.Index(data["ids"])
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    df = pd.concat([tr, te], ignore_index=True)
    ids = ix.get_indexer(df["index"])
    tasks = pd.Index(TARGETS).get_indexer(df.label_type)
    y = tr.y.to_numpy()
    n = len(tr)
    t = np.eye(4, dtype="f")[tasks]
    values = np.column_stack([x[rt[ids]], t])
    m, v = (
        node_split(tr, seed=split) if split else (np.ones(n, bool), np.zeros(n, bool))
    )
    frows = np.flatnonzero(m)
    want = np.r_[np.flatnonzero(v), np.arange(n, len(df))]
    by_node = tr[m].groupby("index").y.max()
    oof = None
    external = []
    for fold, (a, b) in enumerate(
        StratifiedKFold(4, shuffle=True, random_state=317).split(by_node, by_node)
    ):
        fit = frows[np.isin(df["index"].to_numpy()[frows], by_node.index[a])]
        val = frows[np.isin(df["index"].to_numpy()[frows], by_node.index[b])]
        model = CatBoostClassifier(
            iterations=450,
            depth=5,
            learning_rate=0.045,
            l2_leaf_reg=8,
            random_seed=59 + fold,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(values[fit], y[fit])
        own = model.predict(values, prediction_type="RawFormulaVal", thread_count=4)
        one = np.zeros((len(x), 4), "f")
        one[:, 2] = 1
        risk = model.predict(
            np.column_stack([x, one]), prediction_type="RawFormulaVal", thread_count=4
        )
        graph = pool_predictions(x, risk, g, eg, edges)
        features = np.column_stack([own, risk[rt[ids]], graph[ids], x[rt[ids], 0], t])
        if oof is None:
            oof = np.zeros_like(features)
        oof[val] = features[val]
        external.append(features[want])
    sc = StandardScaler().fit(oof[frows])

    def design(z, k):
        z = np.clip(sc.transform(z), -6, 6)
        return np.column_stack([z, *[0.5 * z * t[k, i : i + 1] for i in range(4)]])

    model = LogisticRegression(C=0.018, max_iter=400)
    model.fit(design(oof[frows], frows), y[frows])
    p = np.mean([model.predict_proba(design(z, want))[:, 1] for z in external], axis=0)
    result = np.full(len(df), np.nan)
    result[want] = p
    np.savez(OUT / f"risk_{split}.npz", train=result[:n], test=result[n:])
    if split:
        print(
            split, "cross-fitted risk", roc_auc_score(y[v], result[:n][v]), flush=True
        )
