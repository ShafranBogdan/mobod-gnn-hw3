from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from solution import TARGETS, node_positions
from torch import nn


def masked_loss(logits, labels):
    known = labels >= 0
    if not known.any():
        return logits.sum() * 0
    return nn.functional.binary_cross_entropy_with_logits(logits[known], labels[known])


def normalize_channels(x, groups, fit_nodes):
    result, stats = ([], [])
    for name, columns in groups.items():
        values = x[:, columns].copy()
        fit = values[fit_nodes]
        finite = np.isfinite(fit)
        count = np.maximum(finite.sum(axis=0), 1)
        clean = np.where(finite, fit, 0).astype(np.float64)
        mean = (clean.sum(0) / count).astype(np.float32)
        variance = np.where(finite, (clean - mean) ** 2, 0).sum(0) / count
        scale = np.sqrt(np.maximum(variance, 1e-08)).astype(np.float32)
        missing = ~np.isfinite(values)
        values = np.clip(
            np.nan_to_num((values - mean) / scale, nan=0, posinf=0, neginf=0), -10, 10
        )
        values = np.concatenate([values, missing.astype(np.float32)], axis=1)
        result.append(values.astype(np.float32))
        stats.append({"name": name, "columns": columns, "mean": mean, "scale": scale})
    return (result, stats)


class SIGN(nn.Module):
    def __init__(self, sizes, hidden=64, dropout=0.25):
        super().__init__()
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(size, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for size in sizes
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * len(sizes), 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 4),
        )

    def forward(self, blocks):
        return self.head(
            torch.cat([encoder(x) for encoder, x in zip(self.encoders, blocks)], dim=1)
        )


def fit_sign(
    x,
    ids,
    groups,
    train,
    fit_mask,
    valid_mask,
    seed=42,
    max_epochs=180,
    fixed_epochs=None,
    output_dir=None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit_nodes = np.unique(node_positions(ids, train.loc[fit_mask, "index"]))
    blocks, stats = normalize_channels(x, groups, fit_nodes)
    tensors = [torch.from_numpy(b).to(device) for b in blocks]
    labels = np.full((len(ids), 4), -1, dtype=np.float32)
    row_nodes = node_positions(ids, train["index"])
    row_tasks = pd.Index(TARGETS).get_indexer(train.label_type)
    labels[row_nodes[fit_mask], row_tasks[fit_mask]] = train.loc[fit_mask, "y"]
    y = torch.from_numpy(labels).to(device)
    model = SIGN([b.shape[1] for b in blocks]).to(device)
    with torch.no_grad():
        priors = np.array(
            [train.loc[fit_mask & (train.label_type == t), "y"].mean() for t in TARGETS]
        )
        priors = np.clip(np.nan_to_num(priors, nan=0.15), 0.001, 0.999)
        model.head[-1].bias.copy_(
            torch.tensor(
                np.log(priors / (1 - priors)), dtype=torch.float32, device=device
            )
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=0.0001
    )
    best_auc, best_epoch, best_state = (-1.0, 0, None)
    history = []
    epochs = fixed_epochs or max_epochs

    def predict():
        model.eval()
        with torch.no_grad():
            return np.concatenate(
                [
                    model([b[i : i + 2048] for b in tensors]).sigmoid().cpu().numpy()
                    for i in range(0, len(ids), 2048)
                ]
            )

    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(fit_nodes)
        losses = []
        for start in range(0, len(order), 512):
            batch = torch.tensor(order[start : start + 512], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model([b[batch] for b in tensors]), y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        record = {"epoch": epoch, "loss": float(np.mean(losses))}
        if fixed_epochs is None:
            prediction = predict()
            va_prediction = prediction[row_nodes[valid_mask], row_tasks[valid_mask]]
            auc = roc_auc_score(train.loc[valid_mask, "y"], va_prediction)
            record["auc"] = float(auc)
            if auc > best_auc:
                best_auc, best_epoch = (float(auc), epoch)
                best_state = copy.deepcopy(model.state_dict())
            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"SIGN seed={seed} epoch={epoch} auc={auc:.6f} best={best_auc:.6f}",
                    flush=True,
                )
            if epoch - best_epoch >= 30:
                history.append(record)
                break
        elif epoch % 20 == 0 or epoch == epochs:
            print(f"SIGN refit seed={seed} epoch={epoch}/{epochs}", flush=True)
        history.append(record)
    if best_state is not None:
        model.load_state_dict(best_state)
    result = predict()
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = "full" if fixed_epochs else "valid"
        torch.save(
            {
                "state_dict": model.cpu().state_dict(),
                "normalization": stats,
                "sizes": [b.shape[1] for b in blocks],
                "seed": seed,
                "epoch": fixed_epochs or best_epoch,
                "target_names": TARGETS,
            },
            output_dir / f"sign_{seed}_{suffix}.pt",
        )
        (output_dir / f"sign_{seed}_{suffix}_history.json").write_text(
            json.dumps(history, indent=2)
        )
    return (
        result,
        {"seed": seed, "best_epoch": fixed_epochs or best_epoch, "best_auc": best_auc},
    )


def cat_features(x, ids, rows, columns):
    positions = node_positions(ids, rows["index"])
    task = pd.Index(TARGETS).get_indexer(rows.label_type)
    return np.column_stack(
        [x[positions][:, columns], np.eye(4, dtype=np.float32)[task]]
    )


def fit_cat(
    x,
    ids,
    train,
    test,
    columns,
    fit_mask,
    valid_mask,
    seed=42,
    depth=6,
    iterations=1600,
    fixed_iterations=None,
    output_path=None,
):
    from catboost import CatBoostClassifier

    features = cat_features(x, ids, train, columns)
    model = CatBoostClassifier(
        iterations=fixed_iterations or iterations,
        depth=depth,
        learning_rate=0.035,
        loss_function="Logloss",
        eval_metric="AUC",
        l2_leaf_reg=8,
        random_seed=seed,
        thread_count=6,
        allow_writing_files=False,
        verbose=False,
    )
    fit_args = (
        {}
        if fixed_iterations
        else {
            "eval_set": (features[valid_mask], train.loc[valid_mask, "y"]),
            "early_stopping_rounds": 150,
            "use_best_model": True,
        }
    )
    model.fit(features[fit_mask], train.loc[fit_mask, "y"], **fit_args)
    prediction = model.predict_proba(features)[:, 1]
    test_prediction = model.predict_proba(cat_features(x, ids, test, columns))[:, 1]
    if output_path:
        model.save_model(str(output_path))
    return (
        prediction,
        test_prediction,
        {"seed": seed, "depth": depth, "iterations": model.tree_count_},
    )


def load_inputs(data_dir, output_dir):
    data_dir, output_dir = (Path(data_dir), Path(output_dir))
    archive = np.load(output_dir / "features.npz")
    meta = json.loads((output_dir / "feature_metadata.json").read_text())
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    return (archive["x"], archive["ids"], meta, train, test)
