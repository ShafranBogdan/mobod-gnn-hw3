import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix


def prepare(data, out):
    graph = pd.read_parquet(data / "df_edges.parquet", columns=["index1", "index2"])
    nodes = data / "df_nodes.parquet"
    index = pd.Index(pd.read_parquet(nodes, columns=["index"])["index"])
    src = index.get_indexer(graph.index1).astype("int32")
    dst = index.get_indexer(graph.index2).astype("int32")
    assert src.min() >= 0 and dst.min() >= 0
    roots = np.union1d(
        pd.read_csv(data / "train.csv")["index"],
        pd.read_csv(data / "test.csv")["index"],
    )
    root_positions = index.get_indexer(roots)
    root_no = np.full(len(index), -1, np.int32)
    root_no[root_positions] = np.arange(len(roots))
    edge_rows = np.flatnonzero(root_no[dst] >= 0)
    order = np.argsort(root_no[dst[edge_rows]], kind="stable")
    edge_rows = edge_rows[order]
    counts = np.bincount(root_no[dst[edge_rows]], minlength=len(roots))
    slot = np.arange(len(edge_rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    neighbors = np.unique(np.r_[src[edge_rows], root_positions])
    local = np.searchsorted(neighbors, src[edge_rows]) + 1
    grid = np.zeros((len(roots), counts.max()), np.int32)
    eg = np.zeros_like(grid)
    grid[root_no[dst[edge_rows]], slot] = local
    eg[root_no[dst[edge_rows]], slot] = np.arange(len(edge_rows)) + 1
    cols = [
        c for c in pq.ParquetFile(nodes).schema.names if c.startswith("node_feature_")
    ]
    center = np.zeros((len(neighbors) + 1, len(cols)), np.float32)
    second = np.zeros_like(center)
    a = csr_matrix(
        (np.ones(len(src), np.float32), (dst, src)), shape=(len(index), len(index))
    )[neighbors]
    for i in range(0, len(cols), 12):
        x = pd.read_parquet(nodes, columns=cols[i : i + 12]).to_numpy(np.float32)
        z = np.nan_to_num(x)
        sl = slice(i, i + x.shape[1])
        center[1:, sl] = z[neighbors]
        second[1:, sl] = a @ z / np.maximum(a @ np.isfinite(x).astype("f"), 1)
    ec = [
        c
        for c in pq.ParquetFile(data / "df_edges.parquet").schema.names
        if c.startswith("edge_feature_")
    ]
    edge = np.zeros((len(edge_rows) + 1, len(ec)), np.float32)
    for i in range(0, len(ec), 12):
        x = pd.read_parquet(data / "df_edges.parquet", columns=ec[i : i + 12]).to_numpy(
            np.float32
        )
        edge[1:, i : i + x.shape[1]] = np.nan_to_num(x[edge_rows])
    np.savez(
        out / "ego.npz",
        nodes=center,
        second=second,
        edges=edge,
        grid=grid,
        edge_grid=eg,
        root=np.searchsorted(neighbors, root_positions) + 1,
        ids=roots,
    )
    print("prepared", center.shape, grid.shape, edge.shape, flush=True)
