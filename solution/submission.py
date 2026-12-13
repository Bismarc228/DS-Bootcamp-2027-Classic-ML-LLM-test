"""Combine frozen model scores and create the file accepted by Stepik."""

import json
from pathlib import Path

import numpy as np

from .packer import CANDIDATE_KEY, align_predictions, pack_submission, test_fingerprint


def blend(config, parts):
    weights = config["weights"]
    if not np.isclose(sum(weights.values()), 1) or any(w < 0 for w in weights.values()):
        raise ValueError("Ensemble weights must be nonnegative and sum to one")
    scores = []
    for name, weight in weights.items():
        if weight == 0:
            continue
        vector = np.asarray(parts[name], dtype=np.float64)
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError(f"Invalid scores for {name}")
        scores.append(vector * weight * config["scale"][name])
    if not scores or len({len(vector) for vector in scores}) != 1:
        raise ValueError("Ensemble components must score the same candidates")
    return sum(scores)


def write_submission(keys, archive, config: Path, output: Path, csv_path=None):
    if str(archive["test_fingerprint"].item()) != test_fingerprint(keys):
        raise ValueError("Prediction archive belongs to a different candidate set")
    score = blend(json.loads(config.read_text(encoding="utf-8")), archive)
    if len(score) != len(keys):
        raise ValueError("Expected a score for every test candidate")
    predictions = keys[CANDIDATE_KEY].assign(score=score)
    aligned = align_predictions(keys, predictions)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="ascii") as handle:
        handle.write(pack_submission(aligned))
    if csv_path is not None:
        csv_path.parent.mkdir(exist_ok=True, parents=True)
        predictions.to_csv(csv_path, index=False, mode="x", encoding="utf-8")
    return len(predictions)
