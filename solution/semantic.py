"""RuBERT and E5 features computed once per distinct text."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


@torch.inference_mode()
def embedding_features(candidates, checkpoint, tag, revision, device):
    from transformers import AutoModel, AutoTokenizer

    model = (
        AutoModel.from_pretrained(
            checkpoint, revision=revision, trust_remote_code=False
        )
        .eval()
        .to(device)
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, revision=revision, trust_remote_code=False
    )
    if device == "cuda":
        model.half()

    def encode(column, prefix):
        inverse, texts = pd.factorize(candidates[column].fillna(""))
        # Short batches first to limit padding.
        order = np.argsort(np.fromiter(map(len, texts), np.int32), kind="stable")
        vectors = torch.empty(
            (len(texts), model.config.hidden_size), dtype=torch.float16, device=device
        )
        for offset in range(0, len(order), 512):
            indices = order[offset : offset + 512]
            batch = tokenizer(
                [prefix + text for text in texts.take(indices)],
                padding=True,
                truncation=True,
                max_length=40,
                return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state.float()
            if tag == "e5":
                # L2 normalization cancels the division by the token count.
                pooled = (hidden * batch.attention_mask.unsqueeze(-1)).sum(1)
            else:
                pooled = hidden[:, 0]
            vectors[torch.as_tensor(indices, device=device)] = F.normalize(
                pooled
            ).half()
            if offset % 204800 == 0:
                print(f"{tag} {column}: {offset}/{len(texts)}", flush=True)
        if not torch.isfinite(vectors).all():
            raise ValueError(f"{tag} produced invalid embeddings for {column}")
        return vectors, inverse

    query_vectors, query_index = encode("query", "query: " if tag == "e5" else "")
    title_vectors, title_index = encode("title", "passage: " if tag == "e5" else "")
    groups = candidates.group_id.to_numpy()
    boundaries = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)]
    chunks = []
    for offset in range(0, len(boundaries) - 1, 512):
        start = boundaries[offset]
        stop = boundaries[min(offset + 512, len(boundaries) - 1)]
        queries = query_vectors[
            torch.as_tensor(query_index[start:stop], device=device)
        ].float()
        titles = title_vectors[
            torch.as_tensor(title_index[start:stop], device=device)
        ].float()
        search_index = torch.as_tensor(
            groups[start:stop] - groups[start], device=device, dtype=torch.long
        )
        title_sum = torch.zeros(
            (int(search_index[-1]) + 1, titles.shape[1]), device=device
        )
        title_sum.index_add_(0, search_index, titles)
        other_titles = F.normalize(title_sum[search_index] - titles)
        chunks.append(
            torch.stack(
                [
                    (queries * titles).sum(1),
                    (other_titles * titles).sum(1),
                    (queries * other_titles).sum(1),
                ],
                dim=1,
            )
            .cpu()
            .numpy()
        )

    features = pd.DataFrame(
        np.vstack(chunks),
        columns=[f"{tag}_match", f"{tag}_typical", f"{tag}_context"],
    )
    for column in (f"{tag}_match", f"{tag}_typical"):
        similarity = features[column]
        by_search = similarity.groupby(groups, sort=False)
        features[column + "_rank"] = by_search.rank(pct=True)
        features[column + "_gap"] = by_search.transform("max") - similarity
        features[column + "_z"] = (similarity - by_search.transform("mean")) / (
            by_search.transform("std").fillna(0) + 1e-4
        )
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(f"{tag} produced invalid text features")
    return features.astype("float32")
