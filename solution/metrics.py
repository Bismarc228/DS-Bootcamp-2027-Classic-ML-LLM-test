"""NDCG@10 with linear relevance gains."""

import numpy as np

DISCOUNT = 1 / np.log2(np.arange(2, 12))


def dcg(groups, labels, scores):
    # Input sorted by search_id, then item_id. Original index breaks ties.
    rows = np.arange(len(labels))
    ranked_rows = np.lexsort((rows, -np.asarray(scores, float), groups))
    sizes = np.bincount(groups)
    positions = rows - np.repeat(sizes.cumsum() - sizes, sizes)
    top = positions < len(DISCOUNT)
    selected_rows = ranked_rows[top]
    return np.bincount(
        groups[selected_rows], weights=labels[selected_rows] * DISCOUNT[positions[top]]
    )


def ndcg(groups, labels, scores):
    ideal = dcg(groups, labels, labels)
    if np.any(ideal <= 0):
        raise ValueError("Validation must contain only searches with an action")
    return (dcg(groups, labels, scores) / ideal).mean()
