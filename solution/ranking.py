"""Listwise Softmax loss with linear gains and per-search IDCG weights."""

import numpy as np
import pandas as pd
from sklearn._loss.loss import HalfSquaredError
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import dcg


class SoftmaxRankingLoss(HalfSquaredError):
    """Provide listwise gradients to sklearn's histogram tree builder."""

    def __init__(self, groups, labels):
        super().__init__()
        self.constant_hessian = False
        self.groups = pd.factorize(groups)[0]
        sizes = np.bincount(self.groups)
        self.group_starts = np.r_[0, sizes.cumsum()[:-1]]
        ideal = dcg(self.groups, labels, labels)
        if np.any(ideal <= 0) or np.any(np.diff(self.groups) < 0):
            raise ValueError("Expected contiguous searches with positive ideal DCG")
        self.labels = labels.astype(float)
        self.inverse_idcg = 1 / ideal[self.groups]
        self.group_gain = np.bincount(self.groups, weights=labels)[self.groups]

    def gradient_hessian(
        self,
        y_true,
        raw_prediction,
        sample_weight=None,
        gradient_out=None,
        hessian_out=None,
        n_threads=1,
    ):
        if sample_weight is not None:
            raise ValueError("Weights are already determined by each search")
        scores = raw_prediction.ravel()
        group_max = np.maximum.reduceat(scores, self.group_starts)
        exp_scores = np.exp(scores - group_max[self.groups])
        group_total = np.add.reduceat(exp_scores, self.group_starts)
        probability = exp_scores / group_total[self.groups]
        expected_gain = self.group_gain * probability
        gradient_out.flat[:] = (expected_gain - self.labels) * self.inverse_idcg
        hessian_out.flat[:] = expected_gain * (1 - probability) * self.inverse_idcg
        return gradient_out, hessian_out


def softmax_booster(group, y, **overrides):
    params = dict(
        max_iter=80,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=150,
        l2_regularization=3,
        categorical_features=["category"],
        early_stopping=False,
        random_state=42,
    )
    params.update(overrides)
    return HistGradientBoostingRegressor(loss=SoftmaxRankingLoss(group, y), **params)
