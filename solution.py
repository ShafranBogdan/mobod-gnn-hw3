from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split

TARGETS = ["label_3", "label_4", "label_5", "label_6"]


def node_positions(ids, query):
    ids, query = (np.asarray(ids), np.asarray(query))
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Node IDs must be unique")
    positions = pd.Index(ids).get_indexer(query)
    if (positions < 0).any():
        raise ValueError("Unknown node ID")
    return positions


def make_adjacency(ids, source, destination):
    src, dst = (node_positions(ids, source), node_positions(ids, destination))
    a = sparse.csr_matrix(
        (np.ones(len(src), dtype=np.float32), (dst, src)), shape=(len(ids), len(ids))
    )
    a.sum_duplicates()
    a.data[:] = 1
    return a


def aggregate(a, x):
    finite = np.isfinite(x)
    clean = np.where(finite, x, 0).astype(np.float32)
    count = a @ finite.astype(np.float32)
    denom = np.maximum(count, 1)
    mean = a @ clean / denom
    variance = np.maximum(a @ (clean * clean) / denom - mean * mean, 0)
    std = np.sqrt(variance)
    mean[count == 0] = np.nan
    std[count == 0] = np.nan
    return (mean, std, count)


def node_split(train, seed=402, valid_size=0.2):
    labels = train.groupby("index", sort=True).y.max()
    tr, va = train_test_split(
        labels.index.to_numpy(),
        test_size=valid_size,
        stratify=labels.to_numpy(),
        random_state=seed,
    )
    return (train["index"].isin(tr).to_numpy(), train["index"].isin(va).to_numpy())


def neighbor_max(a, x):
    result = np.full((a.shape[0], x.shape[1]), np.nan, dtype=np.float32)
    nonempty = np.diff(a.indptr) > 0
    if nonempty.any():
        result[nonempty] = np.fmax.reduceat(
            x[a.indices], a.indptr[:-1][nonempty], axis=0
        )
    return result


def make_submission(test, sample, predictions):
    p = np.asarray(predictions)
    if p.shape != (len(test),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected one finite probability in [0,1] per test row")
    if test.task_id.duplicated().any() or sample.task_id.duplicated().any():
        raise ValueError("Duplicate task_id")
    if set(test.task_id) != set(sample.task_id):
        raise ValueError("Test/template task IDs differ")
    result = sample[["task_id"]].merge(
        pd.DataFrame({"task_id": test.task_id.to_numpy(), "score": p}),
        on="task_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if not result.task_id.equals(sample.task_id.reset_index(drop=True)):
        raise ValueError("Template order was not preserved")
    return result


def prepare(data_dir, output_dir, block_size=12):
    import pyarrow.parquet as pq

    data_dir, output_dir = (Path(data_dir), Path(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    train, test = (pd.read_csv(data_dir / f"{name}.csv") for name in ["train", "test"])
    if train[["index", "label_type"]].duplicated().any():
        raise ValueError("Duplicate training targets")
    if not set(train.label_type).issubset(TARGETS) or not set(test.label_type).issubset(
        TARGETS
    ):
        raise ValueError("Unexpected label_type")
    table_path = data_dir / "df_nodes.parquet"
    ids = pd.read_parquet(table_path, columns=["index"])["index"].to_numpy()
    target_ids = np.sort(np.union1d(train["index"], test["index"]))
    target_pos = node_positions(ids, target_ids)
    edges = pd.read_parquet(data_dir / "df_edges.parquet", columns=["index1", "index2"])
    a = make_adjacency(ids, edges.index1.to_numpy(), edges.index2.to_numpy())
    at = a[target_pos]
    ar = a.T.tocsr()[target_pos]
    del edges
    gc.collect()
    columns = [
        c
        for c in pq.ParquetFile(table_path).schema.names
        if c.startswith("node_feature_")
    ]
    blocks, names, groups = ([], [], {})

    def add(name, values, feature_names):
        start = sum(b.shape[1] for b in blocks)
        blocks.append(np.asarray(values, dtype=np.float32))
        names.extend([f"{name}__{c}" for c in feature_names])
        groups.setdefault(name, []).extend(range(start, start + values.shape[1]))

    add(
        "structure",
        np.column_stack(
            [
                np.log1p(np.asarray(at.sum(1)).ravel()),
                np.log1p(np.asarray(ar.sum(1)).ravel()),
            ]
        ),
        ["in_degree", "out_degree"],
    )
    for start in range(0, len(columns), block_size):
        cs = columns[start : start + block_size]
        x = pd.read_parquet(table_path, columns=cs).to_numpy(dtype=np.float32)
        add("raw", x[target_pos], cs)
        mean, std, count = aggregate(a, x)
        add("in_mean", mean[target_pos], cs)
        add("in_std", std[target_pos], cs)
        add("in_max", neighbor_max(at, x), cs)
        add("in_count", np.log1p(count[target_pos]), cs)
        mean2, std2, _ = aggregate(at, mean)
        add("hop2_mean", mean2, cs)
        add("hop2_std", std2, cs)
        add("hop2_max", neighbor_max(at, mean), cs)
        if ar.nnz:
            reverse_mean, _, _ = aggregate(ar, x)
            add("out_mean", reverse_mean, cs)
        del x, mean, std, count, mean2, std2
        gc.collect()
        print(
            f"Node features {min(start + block_size, len(columns))}/{len(columns)}",
            flush=True,
        )
    edge_path = data_dir / "df_edges.parquet"
    edge_columns = [
        c
        for c in pq.ParquetFile(edge_path).schema.names
        if c.startswith("edge_feature_")
    ]
    endpoints = pd.read_parquet(edge_path, columns=["index1", "index2"])
    for direction, endpoint in [("edge_in", "index2"), ("edge_out", "index1")]:
        positions = pd.Index(target_ids).get_indexer(endpoints[endpoint])
        valid = positions >= 0
        edge_to_target = sparse.csr_matrix(
            (
                np.ones(valid.sum(), dtype=np.float32),
                (positions[valid], np.flatnonzero(valid)),
            ),
            shape=(len(target_ids), len(endpoints)),
        )
        if edge_to_target.nnz:
            for start in range(0, len(edge_columns), block_size):
                cs = edge_columns[start : start + block_size]
                x = pd.read_parquet(edge_path, columns=cs).to_numpy(dtype=np.float32)
                mean, std, _ = aggregate(edge_to_target, x)
                add(direction + "_mean", mean, cs)
                add(direction + "_std", std, cs)
                add(direction + "_max", neighbor_max(edge_to_target, x), cs)
    features = np.concatenate(blocks, axis=1)
    np.savez_compressed(output_dir / "features.npz", x=features, ids=target_ids)
    metadata = {
        "names": names,
        "groups": groups,
        "n_nodes": len(ids),
        "n_edges": a.nnz,
        "target_nodes": len(target_ids),
        "shape": list(features.shape),
    }
    (output_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(
        json.dumps({k: v for k, v in metadata.items() if k not in ["names", "groups"]}),
        flush=True,
    )
    return (features, target_ids, metadata)
