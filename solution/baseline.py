"""Train the five nonzero components of the version 3 reference blend."""

from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier

from .ranking import softmax_booster
from .setnet import predict_setnet

REFERENCE_WEIGHTS = {
    "v2": 0.40828282828282836,
    "list": 0.03484848484848485,
    "wide": 0.17914141414141416,
    "lambdarank": 0.10207070707070709,
    "setnet": 0.2756565656565656,
}


def lightgbm_rank(x, z, group, y, rounds, legacy_library=None):
    if legacy_library is not None:
        from .legacy_lightgbm import predict

        return predict(Path(legacy_library), x, z, group, y, rounds)
    from lightgbm import LGBMRanker

    model = LGBMRanker(
        objective="lambdarank",
        n_estimators=rounds,
        num_leaves=15,
        min_child_samples=180,
        learning_rate=0.055,
        reg_lambda=5,
        feature_fraction=0.85,
        max_bin=127,
        label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=10,
        random_state=42,
        n_jobs=4,
        metric="None",
        verbosity=-1,
    )
    model.fit(x, y, group=np.bincount(group), categorical_feature=["category"])
    return model.predict(z)


def predict_reference(x, z, group, valid_group, y, text_columns, legacy_library=None):
    classifier = HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=15,
        min_samples_leaf=150,
        categorical_features=["category"],
        learning_rate=0.09,
        l2_regularization=2,
        early_stopping=False,
        random_state=42,
    )
    probability = classifier.fit(x, y > 0).predict_proba(z)[:, 1]
    softmax = softmax_booster(group, y)
    score = softmax.fit(x[text_columns], y).predict(z[text_columns])
    scores = {"v2": 0.5 * (logit(np.clip(probability, 1e-8, 1 - 1e-8)) + score)}
    for name, params in [
        ("list", {}),
        (
            "wide",
            dict(
                max_leaf_nodes=31,
                min_samples_leaf=200,
                l2_regularization=9,
                max_features=0.68,
                learning_rate=0.065,
                random_state=64,
            ),
        ),
    ]:
        model = softmax_booster(group, y, max_iter=140, **params)
        scores[name] = model.fit(x, y).predict(z)
    scores["lambdarank"] = lightgbm_rank(x, z, group, y, 130, legacy_library)
    scores["setnet"] = predict_setnet(x, z, group, valid_group, y)
    return sum(REFERENCE_WEIGHTS[name] * score for name, score in scores.items())


def predict_catboost(train, evaluation, groups, labels):
    from catboost import CatBoostRanker

    model = CatBoostRanker(
        loss_function="YetiRank",
        iterations=150,
        depth=6,
        learning_rate=0.08,
        l2_leaf_reg=6,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(train, labels, group_id=groups)
    return model.predict(evaluation)
