"""Candidate, query, and lagged history features."""

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

TOKEN_PATTERN = re.compile(r"[а-я]+|[a-z]+|\d+")


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower().replace("ё", "е"))


def token_match_rows(queries, titles):
    previous_query = None
    for query, title in zip(queries, titles):
        if previous_query != query:
            previous_query = query
            query_words = set(tokenize(query))
            query_numbers = {word for word in query_words if word.isdigit()}
            query_prefixes = {word[:4] for word in query_words}
        title_tokens = tokenize(title)
        title_words = set(title_tokens)
        common_words = len(query_words & title_words)
        yield (
            len(title),
            len(title_tokens),
            len(query_words),
            common_words / max(1, len(query_words)),
            common_words / max(1, len(title_words)),
            len(query_prefixes & {word[:4] for word in title_tokens})
            / max(1, len(query_prefixes)),
            len(query_numbers & title_words) / len(query_numbers)
            if query_numbers
            else np.nan,
            int("[скрыто]" in title),
            int(bool(query) and query.lower() in title.lower()),
        )


def basic_features(candidates, search_groups):
    features = candidates[["pctr", "price", "item_age_days", "category"]].astype(
        "float32"
    )
    for column in ["price", "pctr", "item_age_days"]:
        by_search = features[column].groupby(search_groups, sort=False)
        features[column + "_rank"] = by_search.rank(pct=True).astype("float32")
        if column == "pctr":
            features["pctr_gap"] = by_search.transform("max") - features[column]
            features["pctr_z"] = (features[column] - by_search.transform("mean")) / (
                by_search.transform("std") + 1e-6
            )
        if column == "price":
            features["rel_price"] = np.log1p(features.price) - np.log1p(
                by_search.transform("median")
            )
            features["abs_rel"] = features.rel_price.abs()
    for column in candidates:
        if column.startswith(("user_", "price_vs")):
            features[column] = candidates[column].astype("float32")
    features["abs_user_price"] = features.price_vs_user_logcat_median_7d.abs()
    match_columns = [
        "length",
        "words",
        "q_words",
        "coverage",
        "precision",
        "prefix4",
        "numbers",
        "hidden",
        "phrase",
    ]
    rows = token_match_rows(
        candidates["query"].fillna("").tolist(), candidates.title.fillna("").tolist()
    )
    matches_array = np.fromiter(
        rows, dtype=(np.float32, len(match_columns)), count=len(candidates)
    )
    features[match_columns] = matches_array
    return features


ALIASES = dict(
    айфон="iphone",
    самсунг="samsung",
    сони="sony",
    иксбокс="xbox",
    сяоми="xiaomi",
    редми="redmi",
    асус="asus",
    эппл="apple",
    гб="gb",
    про="pro",
    макс="max",
    плюс="plus",
    тб="tb",
    бмв="bmw",
    хендай="hyundai",
    киа="kia",
    тойота="toyota",
    лада="lada",
    форд="ford",
    хонда="honda",
    логан="logan",
    ваз="vaz",
    рено="renault",
    нива="niva",
    плейстейшн="playstation",
    пс="ps",
    пс5="ps5",
)


def normalize_tokens(text):
    words = [ALIASES.get(word, word) for word in tokenize(text)]
    return ["ps" if word == "playstation" else word for word in words]


def character_trigrams(words):
    text = " " + " ".join(words) + " "
    return {text[offset : offset + 3] for offset in range(len(text) - 2)}


def search_text_rows(raw_query, titles):
    """Estimate IDF from the titles in the current search."""
    query = normalize_tokens(raw_query)
    query_words = set(query)
    query_numbers = {word for word in query_words if word.isdigit()}
    query_bigrams = set(zip(query, query[1:]))
    query_trigrams = character_trigrams(query)
    tokenized_titles = [normalize_tokens(title) for title in titles]
    candidate_count = len(tokenized_titles)
    mean_title_length = max(1, sum(map(len, tokenized_titles)) / candidate_count)
    word_document_counts = Counter(
        word for title_tokens in tokenized_titles for word in set(title_tokens)
    )
    idf = {
        word: math.log((candidate_count + 1) / (word_document_counts[word] + 0.5))
        for word in query_words
    }
    title_trigrams = [
        character_trigrams(title_tokens) for title_tokens in tokenized_titles
    ]
    trigram_document_counts = Counter(
        trigram for trigrams in title_trigrams for trigram in trigrams
    )
    # Binary term frequency. Store the square of the smoothed IDF for cosine.
    squared_idf = {
        trigram: (1 + math.log((candidate_count + 1) / (document_count + 1))) ** 2
        for trigram, document_count in trigram_document_counts.items()
    }
    query_norm_squared = sum(
        squared_idf.get(word, (1 + math.log(candidate_count + 1)) ** 2)
        for word in query_trigrams
    )
    for title, title_tokens, title_grams in zip(
        titles, tokenized_titles, title_trigrams
    ):
        word_counts = Counter(title_tokens)
        common_words = query_words.intersection(word_counts)
        bm25 = sum(
            idf[word]
            * word_counts[word]
            * 2.2
            / (
                word_counts[word]
                + 1.2 * (0.25 + 0.75 * len(title_tokens) / mean_title_length)
            )
            for word in common_words
        )
        title_norm_squared = sum(map(squared_idf.get, title_grams))
        common_trigrams = title_grams & query_trigrams
        weighted_overlap = sum(map(squared_idf.get, common_trigrams))
        cosine = weighted_overlap / math.sqrt(
            max(1, title_norm_squared * query_norm_squared)
        )
        consensus = sum(
            trigram_document_counts[word] - 1 for word in title_grams
        ) / max(1, (candidate_count - 1) * len(title_grams))
        title_numbers = {word for word in word_counts if word.isdigit()}
        first_match = next(
            (
                position
                for position, word in enumerate(title_tokens)
                if word in query_words
            ),
            -1,
        )
        yield (
            cosine,
            weighted_overlap / max(1, query_norm_squared),
            len(common_trigrams) / max(1, len(query_trigrams | title_grams)),
            bm25,
            len(common_words) / max(1, len(query_words)),
            len(query_bigrams.intersection(zip(title_tokens, title_tokens[1:])))
            / max(1, len(query_bigrams)),
            len(query_numbers - title_numbers),
            len(title_numbers - query_numbers),
            first_match,
            int(bool(query) and title_tokens[: len(query)] == query),
            consensus,
            sum(char.isupper() for char in title) / max(1, len(title)),
            sum(char.isdigit() for char in title),
            len(title) - sum(map(len, tokenize(title))),
        )


def lexical_features(candidates, search_groups):
    queries = candidates["query"].fillna("").tolist()
    titles = candidates.title.fillna("").tolist()
    boundaries = np.r_[0, np.bincount(search_groups).cumsum()]

    def rows():
        for start, stop in zip(boundaries, boundaries[1:]):
            yield from search_text_rows(queries[start], titles[start:stop])

    columns = [
        "cosine",
        "recall3",
        "jaccard3",
        "bm25",
        "alias_hit",
        "bigram",
        "missing_num",
        "extra_num",
        "first_pos",
        "starts",
        "consensus",
        "caps",
        "digits",
        "separators",
    ]
    features = pd.DataFrame(
        np.fromiter(rows(), dtype=(np.float32, len(columns)), count=len(titles)),
        columns=columns,
    )
    for column in ["cosine", "bm25", "consensus", "recall3"]:
        by_search = features[column].groupby(search_groups, sort=False)
        features[column + "_rank"] = by_search.rank(pct=True)
        features[column + "_gap"] = by_search.transform("max") - features[column]
    return features.astype("float32")


def search_features(candidates, base_features, search_groups):
    features = pd.DataFrame(index=base_features.index)
    features["size"] = np.bincount(search_groups)[search_groups]
    features["price_count"] = base_features.groupby(
        [search_groups, "price"], sort=False
    ).price.transform("size")
    features["title_count"] = candidates.groupby(
        [search_groups, "title"], sort=False, dropna=False
    ).price.transform("size")
    features["price_round"] = np.where(
        base_features.price == 0,
        0,
        np.select(
            [base_features.price % divisor == 0 for divisor in [10000, 1000, 100, 10]],
            [5, 4, 3, 2],
            default=1,
        ),
    )
    for column in ["price", "item_age_days", "pctr"]:
        values = (
            base_features[column]
            if column == "pctr"
            else np.log1p(base_features[column])
        )
        by_search = values.groupby(search_groups, sort=False)
        mean = by_search.transform("mean")
        std = by_search.transform("std")
        features[column + "_avg"] = mean
        features[column + "_std"] = std
        if column != "pctr":
            features[column + "_z"] = (values - mean) / (std + 1e-6)
        features[column + "_from_min"] = values - by_search.transform("min")
    features["top_gap_ratio"] = base_features.pctr_gap / (
        base_features.pctr + base_features.pctr_gap + 1e-6
    )
    features["price_closeness"] = base_features.abs_rel.groupby(search_groups).rank(
        pct=True
    )
    features["pctr_position"] = base_features.pctr.groupby(search_groups).rank(
        ascending=False
    )
    features["user_price_rank"] = base_features.abs_user_price.groupby(
        search_groups
    ).rank(pct=True)
    features["user_price_gap"] = (
        base_features.abs_user_price
        - base_features.abs_user_price.groupby(search_groups).transform("min")
    )
    features["has_seen"] = (
        base_features.user_item_views_7d.gt(0).groupby(search_groups).transform("max")
    )
    features["logcat_rank"] = base_features.user_logcat_views_7d.groupby(
        search_groups
    ).rank(pct=True)
    features["seen_share"] = base_features.user_item_views_7d / (
        1 + base_features.user_logcat_views_7d
    )
    features["seen_decay"] = base_features.user_item_views_7d / (
        12 + base_features.user_item_hours_since_view
    )
    features["len_rank"] = base_features.length.groupby(search_groups).rank(pct=True)
    return features.astype("float32")


def history_features(candidates, train):
    """Leave a day for outcomes to arrive before using them as history."""
    features = pd.DataFrame(index=candidates.index)
    history = train[["day", "item_id", "title", "target", "price"]].copy()
    history["acted"] = history.target.gt(0).astype("int32")
    for day, day_rows in candidates.groupby(candidates.day.clip(upper=8)):
        if day < 2:
            continue
        available_history = history[history.day <= day - 2]
        for column in ["item_id", "title"]:
            stats = available_history.groupby(column, sort=False).agg(
                views=("acted", "size"),
                hits=("acted", "sum"),
                gain=("target", "sum"),
                med=("price", "median"),
            )
            matched_stats = stats.reindex(day_rows[column].to_numpy())
            views = matched_stats.views.fillna(0).to_numpy()
            hits = matched_stats.hits.fillna(0).to_numpy()
            gain = matched_stats.gain.fillna(0).to_numpy()
            features.loc[day_rows.index, column + "_views"] = views
            features.loc[day_rows.index, column + "_hits"] = hits
            features.loc[day_rows.index, column + "_ctr"] = (hits + 0.2) / (views + 10)
            features.loc[day_rows.index, column + "_gain"] = (gain + 0.2) / (views + 10)
            features.loc[day_rows.index, column + "_price_delta"] = np.log1p(
                day_rows.price.to_numpy()
            ) - np.log1p(matched_stats.med.to_numpy())
    return features.astype("float32")
