"""Transformer over the candidates of a single search."""

import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .batches import group_batches


def prepare_inputs(train, evaluation, device):
    train_columns = []
    evaluation_columns = []
    for column in train.columns.drop("category"):
        values = train[column].to_numpy(dtype=np.float32)
        eval_values = evaluation[column].to_numpy(dtype=np.float32)
        missing = np.isnan(values)
        if missing.all():
            continue
        if missing.any():
            train_columns.append(missing)
            evaluation_columns.append(np.isnan(eval_values))
        if np.nanmin(values) >= 0 and np.nanmax(values) > 25:
            values = np.log1p(values)
            eval_values = np.log1p(np.maximum(0, eval_values))
        mean = np.nanmean(values)
        std = max(np.nanstd(values), 1e-5)
        train_columns.append(np.nan_to_num((values - mean) / std).clip(-5, 5))
        evaluation_columns.append(np.nan_to_num((eval_values - mean) / std).clip(-5, 5))
    return [
        torch.as_tensor(np.stack(columns, axis=1), device=device, dtype=torch.float32)
        for columns in (train_columns, evaluation_columns)
    ]


class SlateTransformer(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.category_embedding = nn.Embedding(128, 8)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(feature_count + 8, 96),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(96, 64),
        )
        self.attention = nn.TransformerEncoderLayer(
            64,
            4,
            128,
            dropout=0.12,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.score = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, candidate_features, category_ids, mask):
        category_features = self.category_embedding(category_ids)
        candidates = self.candidate_encoder(
            torch.cat([candidate_features, category_features], dim=-1)
        )
        attended = self.attention(candidates, src_key_padding_mask=~mask)
        return self.score(attended).squeeze(-1).masked_fill(~mask, -1e4)


def predict_slate(train, evaluation, train_groups, evaluation_groups, labels, device):
    train_inputs, evaluation_inputs = prepare_inputs(train, evaluation, device)
    train_category, evaluation_category = [
        torch.as_tensor(
            frame.category.to_numpy().copy(), dtype=torch.long, device=device
        )
        for frame in (train, evaluation)
    ]
    training_batches = group_batches(train_groups, device)
    evaluation_batches = group_batches(evaluation_groups, device)

    ideal_order = np.lexsort((-labels, train_groups))
    sizes = np.bincount(train_groups)
    positions = np.arange(len(labels)) - np.repeat(sizes.cumsum() - sizes, sizes)
    ideal_dcg = np.bincount(
        train_groups,
        weights=labels[ideal_order] * (positions < 10) / np.log2(2 + positions),
    )
    target = torch.tensor(
        labels / ideal_dcg[train_groups], dtype=torch.float32, device=device
    )

    checkpoints = []
    for seed in (13, 43, 73):
        torch.manual_seed(seed)
        random.seed(seed)
        model = SlateTransformer(train_inputs.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0014, weight_decay=0.025)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=6 * len(training_batches), eta_min=0.00012
        )
        for epoch in range(1, 7):
            model.train()
            random.shuffle(training_batches)
            for rows, mask, _ in training_batches:
                optimizer.zero_grad(set_to_none=True)
                scores = model(train_inputs[rows], train_category[rows], mask)
                loss = (
                    -(F.log_softmax(scores, dim=1) * target[rows] * mask).sum(1).mean()
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            if epoch in {3, 5, 6}:
                model.eval()
                predictions = torch.empty(len(evaluation), device=device)
                with torch.no_grad():
                    for rows, mask, _ in evaluation_batches:
                        predictions[rows[mask]] = model(
                            evaluation_inputs[rows], evaluation_category[rows], mask
                        )[mask]
                checkpoints.append(predictions.cpu().numpy())
        print(f"Slate: seed {seed} finished", flush=True)
    return np.mean(checkpoints, axis=0)
