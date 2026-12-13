"""Read the competition CSVs and build aligned feature tables."""

from pathlib import Path

import pandas as pd

from .features import (
    basic_features,
    history_features,
    lexical_features,
    search_features,
)
from .packer import CANDIDATE_KEY

META_COLUMNS = [*CANDIDATE_KEY, "day", "query", "title", "group_id"]


def read_split(directory: Path, split: str, **kwargs):
    return pd.read_csv(
        directory / f"{split}.csv.gz",
        engine="pyarrow",
        dtype_backend="pyarrow",
        keep_default_na=False,
        na_values=[""],
        **kwargs,
    )


def sorted_candidates(directory: Path):
    keys = read_split(directory, "test", usecols=CANDIDATE_KEY, dtype="string")
    if keys.isna().any().any() or keys.eq("").any().any() or keys.duplicated().any():
        raise ValueError("test.csv.gz must have nonempty, unique candidate pairs")
    return keys.sort_values(CANDIDATE_KEY, ignore_index=True)


def build(raw, history, is_train):
    if is_train:
        active = raw.groupby("search_id").target.transform("max") > 0
        raw = raw.loc[active]
    rows = raw.sort_values(CANDIDATE_KEY, ignore_index=True)
    group = pd.factorize(rows.search_id)[0]
    meta = rows.assign(group_id=group.astype("int32"))[
        META_COLUMNS + (["target"] if is_train else [])
    ]
    base = basic_features(rows, group)
    lexical = lexical_features(rows, group)
    numeric = pd.concat(
        [
            base,
            search_features(rows, base, group),
            lexical,
            history_features(rows, history),
        ],
        axis=1,
    )
    if numeric.shape[1] != 88 or numeric.columns.duplicated().any():
        raise ValueError("Expected the 88 original features")
    return meta, numeric, [*base.columns, *lexical.columns]
