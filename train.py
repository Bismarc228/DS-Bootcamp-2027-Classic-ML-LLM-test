"""Train the ranking ensemble and save test predictions."""

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "5")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch
from solution.baseline import predict_catboost, predict_reference
from solution.data import build, read_split
from solution.metrics import ndcg
from solution.packer import test_fingerprint
from solution.semantic import embedding_features
from solution.slate import predict_slate
from solution.submission import blend

ROOT = Path(__file__).resolve().parent
ENCODERS = (
    ("cointegrated/rubert-tiny2", "ru", "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"),
    (
        "intfloat/multilingual-e5-small",
        "e5",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    ),
)


def fit_and_predict(
    train,
    train_features,
    evaluation,
    evaluation_features,
    text_columns,
    device,
    legacy_library=None,
):
    train_groups = pd.factorize(train.group_id)[0]
    evaluation_groups = pd.factorize(evaluation.group_id)[0]
    labels = train.target.to_numpy()
    columns = train_features.columns[train_features.notna().any()]
    train_features = train_features.loc[:, columns]
    evaluation_features = evaluation_features.loc[:, columns]
    text_columns = [column for column in text_columns if column in columns]

    print("Training the reference ensemble", flush=True)
    torch.set_float32_matmul_precision("highest")
    reference = predict_reference(
        train_features,
        evaluation_features,
        train_groups,
        evaluation_groups,
        labels,
        text_columns,
        legacy_library,
    )

    print(f"Computing text features on {device}", flush=True)
    torch.set_float32_matmul_precision("high")
    texts = pd.concat(
        [
            train[["query", "title"]].assign(group_id=train_groups),
            evaluation[["query", "title"]].assign(
                group_id=evaluation_groups + train_groups[-1] + 1
            ),
        ],
        ignore_index=True,
    )
    embeddings = pd.concat(
        [
            embedding_features(texts, name, tag, revision, device)
            for name, tag, revision in ENCODERS
        ],
        axis=1,
    )
    train_count = len(train)
    train_features = pd.concat(
        [train_features.reset_index(drop=True), embeddings.iloc[:train_count]], axis=1
    )
    evaluation_features = pd.concat(
        [
            evaluation_features.reset_index(drop=True),
            embeddings.iloc[train_count:].reset_index(drop=True),
        ],
        axis=1,
    )
    del texts, embeddings
    if device == "cuda":
        torch.cuda.empty_cache()

    labels = labels.astype("float32")
    print("Training Slate and CatBoost", flush=True)
    scores = {
        "ref": reference,
        "slate": predict_slate(
            train_features,
            evaluation_features,
            train_groups,
            evaluation_groups,
            labels,
            device,
        ),
        "cat": predict_catboost(
            train_features, evaluation_features, train_groups, labels
        ),
    }
    for model, predictions in scores.items():
        if (
            predictions.shape != (len(evaluation),)
            or not np.isfinite(predictions).all()
        ):
            raise ValueError(f"Invalid predictions from {model}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/test_scores.npz"
    )
    parser.add_argument("--validate-day", type=int, choices=(2, 3, 4))
    parser.add_argument(
        "--legacy-lightgbm",
        type=Path,
        help="Path to the original native LightGBM library",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA environment")
    if args.output.exists() and args.validate_day is None:
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(3)

    print("Reading training data", flush=True)
    raw_train = read_split(args.data_dir, "train")
    train, train_features, text_columns = build(raw_train, raw_train, is_train=True)
    day = args.validate_day
    if day is None:
        print("Reading test data", flush=True)
        raw_test = read_split(args.data_dir, "test")
        evaluation, evaluation_features, _ = build(raw_test, raw_train, is_train=False)
        del raw_test
    else:
        evaluation = train[train.day == day]
        evaluation_features = train_features.loc[evaluation.index]
        train = train[train.day < day]
        train_features = train_features.loc[train.index]
    del raw_train
    gc.collect()

    scores = fit_and_predict(
        train,
        train_features,
        evaluation,
        evaluation_features,
        text_columns,
        args.device,
        args.legacy_lightgbm,
    )
    if day is not None:
        config = json.loads((ROOT / "configs/final.json").read_text(encoding="utf-8"))
        group = pd.factorize(evaluation.group_id)[0]
        labels = evaluation.target.to_numpy()
        for model, predictions in {**scores, "ensemble": blend(config, scores)}.items():
            print(f"Day {day}, {model}: NDCG@10 {ndcg(group, labels, predictions):.8f}")
        return

    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle, **scores, test_fingerprint=test_fingerprint(evaluation)
        )
    temporary.replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
