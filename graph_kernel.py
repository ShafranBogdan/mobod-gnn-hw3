import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from solution import TARGETS, node_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "v2"


def encode(x, groups, fit_nodes, ntype):
    parts = []
    nonlin = []
    for key in [
        "raw",
        "in_mean",
        "in_max",
        "hop2_mean",
        "out_mean",
        "edge_in_mean",
        "edge_out_mean",
        "structure",
    ]:
        val = x[:, groups[key]]
        z = np.nan_to_num(val).copy()
        for t in (0, 1):
            mask = ntype == t
            ref = fit_nodes[ntype[fit_nodes] == t]
            scale = StandardScaler().fit(z[ref])
            z[mask] = np.clip(scale.transform(z[mask]), -5, 5)
        ncomp = min(40 if key == "raw" else 16, z.shape[1])
        pc = PCA(n_components=ncomp, svd_solver="randomized", random_state=10).fit(
            z[fit_nodes]
        )
        f = pc.transform(z) / np.sqrt(np.maximum(pc.explained_variance_, 0.1))
        f = np.clip(f, -5, 5)
        parts.append(f * (1.0 if key == "raw" else 0.5))
        if key in ["raw", "in_mean", "hop2_mean", "edge_in_mean"]:
            rbf = RBFSampler(
                gamma=0.35 / ncomp,
                n_components=320 if key == "raw" else 128,
                random_state=10,
            ).fit(f[fit_nodes])
            nonlin.append(rbf.transform(f) * 3)
    parts.extend([ntype[:, None] * 3, np.nan_to_num(x[:, groups["raw"]]) * 0.65])
    linear = np.column_stack(parts).astype("f")
    return (linear, np.column_stack([linear, *nonlin]).astype("f"))


def design(f, inds, tasks, type_node):
    z = f[inds]
    tp = type_node[inds, None]
    one = np.eye(4, dtype="f")[tasks]
    return np.column_stack(
        [
            one * 4,
            one * tp * 3,
            z,
            z * tp * 0.8,
            *[z * one[:, i : i + 1] * 0.65 for i in range(4)],
        ]
    )


def run(split, keys=None):
    arch = np.load(ROOT / "artifacts/features.npz")
    x = arch["x"]
    ix = pd.Index(arch["ids"])
    groups = json.loads((ROOT / "artifacts/feature_metadata.json").read_text())[
        "groups"
    ]
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    rn = ix.get_indexer(tr["index"])
    tn = ix.get_indexer(te["index"])
    lab = pd.Index(TARGETS).get_indexer(tr.label_type)
    tl = pd.Index(TARGETS).get_indexer(te.label_type)
    y = tr.y.to_numpy()
    ntype = x[:, groups["raw"][0]]
    m, v = (
        node_split(tr, seed=split)
        if split
        else (np.ones(len(tr), bool), np.zeros(len(tr), bool))
    )
    feats = encode(x, groups, np.unique(rn[m]), ntype)
    for name, f in zip(["linear", "rbf"], feats):
        cs = (
            [0.00075, 0.004, 0.025, 0.15]
            if keys is None
            else [float(k.split("_")[1]) for k in keys if k.split("_")[0] == name]
        )
        if not cs:
            continue
        design_tr = design(f, rn, lab, ntype)
        design_test = design(f, tn, tl, ntype)
        for c in cs:
            model = LogisticRegression(C=c, solver="lbfgs", max_iter=240, tol=0.0002)
            model.fit(design_tr[m], y[m])
            p = model.predict_proba(design_tr)[:, 1]
            pt = model.predict_proba(design_test)[:, 1]
            key = f"{name}_{c:g}"
            np.savez(OUT / f"{key}_{split}.npz", train=p, test=pt)
            if split:
                print(split, key, round(roc_auc_score(y[v], p[v]), 6), flush=True)
