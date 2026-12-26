import argparse
from pathlib import Path

import ego_model
import graph_kernel
import neighbor_risk
import numpy as np
import pandas as pd
import prepare_ego
import solution
import train
import typed_model
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
OUT = ART / "v2"


def baseline_predictions(split):
    x, ids, metadata, training, test = train.load_inputs(DATA, ART)
    rows = training if split else test
    if split:
        fit, valid = solution.node_split(training, seed=split)
    else:
        fit = np.ones(len(training), bool)
        valid = np.zeros(len(training), bool)
    p_tr, p_te, _ = train.fit_cat(
        x,
        ids,
        training,
        test,
        metadata["groups"]["raw"],
        fit,
        valid,
        fixed_iterations=359,
    )
    boost = p_tr if split else p_te
    positions = pd.Index(ids).get_indexer(rows["index"])
    tasks = pd.Index(solution.TARGETS).get_indexer(rows.label_type)
    neural = []
    for seed in [42, 2026, 3407]:
        p, _ = train.fit_sign(
            x, ids, metadata["groups"], training, fit, valid, seed=seed, fixed_epochs=2
        )
        neural.append(p[positions, tasks])
    return 0.5 * boost + 0.5 * np.mean(neural, axis=0)


def average_epochs(path, key, epochs):
    with np.load(path) as output:
        return output[key][np.isin(output["epochs"], epochs)].mean(0)


def run(split):
    key = "train" if split else "test"
    kernel_variants = ["rbf_0.00075", "rbf_0.004"]
    graph_kernel.run(split, kernel_variants)
    kernel = np.mean(
        [np.load(OUT / f"{variant}_{split}.npz")[key] for variant in kernel_variants],
        axis=0,
    )
    typed_seeds = [29, 127, 871]
    typed_model.run(split, 12, typed_seeds)
    typed = np.mean(
        [
            average_epochs(OUT / f"typed_{split}_{seed}.npz", key, [4, 8, 12])
            for seed in typed_seeds
        ],
        axis=0,
    )
    ego_predictions = []
    for seed in [84] if split else [84, 192, 721]:
        tag = f"ego_{split}_{seed}"
        ego_model.run(seed, split, 12, tag)
        ego_predictions.append(average_epochs(OUT / f"{tag}.npz", key, [3, 5, 8, 12]))
    ego = np.mean(ego_predictions, axis=0)
    neighbor_risk.run(split)
    risk = np.load(OUT / f"risk_{split}.npz")[key]
    previous = baseline_predictions(split)
    score = (
        0.85 * (0.25 * previous + 0.25 * typed + 0.25 * kernel + 0.25 * ego)
        + 0.15 * risk
    )
    if split:
        training = pd.read_csv(DATA / "train.csv")
        _, valid = solution.node_split(training, seed=split)
        print(
            f"Split {split}: previous {roc_auc_score(training.y[valid], previous[valid]):.6f}, ensemble {roc_auc_score(training.y[valid], score[valid]):.6f}"
        )
    else:
        submission = solution.make_submission(
            pd.read_csv(DATA / "test.csv"),
            pd.read_csv(DATA / "sample_submission.csv"),
            score,
        )
        submission.to_csv(ROOT / "submission.csv", index=False)
        print(f"Saved {len(submission)} rows to submission.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if (
        not (ART / "features.npz").exists()
        or not (ART / "feature_metadata.json").exists()
    ):
        solution.prepare(DATA, ART)
    if not (OUT / "ego.npz").exists():
        prepare_ego.prepare(DATA, OUT)
    with threadpool_limits(limits=3):
        if not (OUT / "typed.npz").exists():
            typed_model.make_blocks()
        for split in [402, 817] if args.validate else [0]:
            run(split)


if __name__ == "__main__":
    main()
