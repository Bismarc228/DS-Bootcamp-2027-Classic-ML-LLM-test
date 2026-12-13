import numpy as np
import torch


def group_batches(groups, device):
    sizes = np.bincount(groups)
    starts = sizes.cumsum() - sizes
    order = np.argsort(sizes, kind="stable")
    batches = []
    for offset in range(0, len(sizes), 128):
        search_ids = order[offset : offset + 128]
        positions = np.arange(sizes[search_ids].max())[None, :]
        mask = positions < sizes[search_ids, None]
        rows = np.where(mask, starts[search_ids, None] + positions, 0)
        batches.append(
            (
                torch.as_tensor(rows, device=device),
                torch.as_tensor(mask, device=device),
                search_ids,
            )
        )
    return batches
