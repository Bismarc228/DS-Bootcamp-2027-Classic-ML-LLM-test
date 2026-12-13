"""SetNet uses the mean candidate embedding as search context."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .batches import group_batches
from .metrics import dcg

LOG_COLUMNS = {
    "price",
    "item_age_days",
    "user_logcat_median_view_price_7d",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "item_id_views",
    "title_views",
    "title_hits",
    "price_count",
    "title_count",
}


def prepare_setnet_inputs(train, evaluation):
    train_columns = []
    evaluation_columns = []
    for column in train.columns.drop("category"):
        values = train[column].to_numpy(dtype="float32")
        eval_values = evaluation[column].to_numpy(dtype="float32")
        missing = np.isnan(values)
        if missing.any():
            train_columns.append(missing)
            evaluation_columns.append(np.isnan(eval_values))
        if column in LOG_COLUMNS:
            values = np.log1p(values)
            eval_values = np.log1p(eval_values)
        mean = np.nanmean(values)
        std = max(1e-5, np.nanstd(values))
        train_columns.append(np.nan_to_num((values - mean) / std).clip(-5, 5))
        evaluation_columns.append(np.nan_to_num((eval_values - mean) / std).clip(-5, 5))
    return [
        torch.from_numpy(np.stack(columns, axis=1).astype("float32"))
        for columns in (train_columns, evaluation_columns)
    ]


class SetNet(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.category_embedding = nn.Embedding(128, 8)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(feature_count + 8, 64),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        self.score = nn.Sequential(
            nn.Linear(64, 32), nn.SiLU(), nn.Dropout(0.12), nn.Linear(32, 1)
        )

    def forward(self, candidate_features, category_ids, mask):
        category_features = self.category_embedding(category_ids)
        candidates = self.candidate_encoder(
            torch.cat([candidate_features, category_features], -1)
        )
        average = (candidates * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        context = average[:, None, :].expand_as(candidates)
        scores = self.score(torch.cat([candidates, context], -1)).squeeze(-1)
        return scores.masked_fill(~mask, -1e5)


def predict_setnet(train, evaluation, train_groups, evaluation_groups, labels):
    train_inputs, evaluation_inputs = prepare_setnet_inputs(train, evaluation)
    train_category, evaluation_category = [
        torch.tensor(frame.category.to_numpy(), dtype=torch.long)
        for frame in (train, evaluation)
    ]
    training_batches = group_batches(train_groups, "cpu")
    evaluation_batches = group_batches(evaluation_groups, "cpu")
    target = torch.tensor(labels, dtype=torch.float32)
    search_weights = torch.tensor(
        1 / dcg(train_groups, labels, labels), dtype=torch.float32
    )

    torch.manual_seed(93)
    model = SetNet(train_inputs.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    for _ in range(4):
        model.train()
        for index in torch.randperm(len(training_batches)):
            rows, mask, search_ids = training_batches[index]
            scores = model(train_inputs[rows], train_category[rows], mask)
            loss = -(F.log_softmax(scores, dim=1) * target[rows] * mask).sum(1)
            optimizer.zero_grad(set_to_none=True)
            (loss * search_weights[search_ids]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    predictions = torch.empty(len(evaluation))
    with torch.inference_mode():
        for rows, mask, _ in evaluation_batches:
            predictions[rows[mask]] = model(
                evaluation_inputs[rows], evaluation_category[rows], mask
            )[mask]
    return predictions.numpy()
