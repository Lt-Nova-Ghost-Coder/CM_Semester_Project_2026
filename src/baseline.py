"""TF-IDF and logistic-regression utilities for the MedNLI baseline."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.mednli_loader import LABEL_MAP

CLASS_NAMES = tuple(LABEL_MAP.keys())
CLASS_IDS = tuple(LABEL_MAP.values())


def combine_pairs(data: pd.DataFrame) -> list[str]:
    """Combine premise and hypothesis using the required separator."""
    return [
        f"{sentence1} [SEP] {sentence2}"
        for sentence1, sentence2 in zip(data["sentence1"], data["sentence2"])
    ]


def usable_rows(data: pd.DataFrame) -> pd.Series:
    """Mark rows with two nonempty sentences and a mapped gold label."""
    nonempty_sentences = data["sentence1"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ) & data["sentence2"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )
    return nonempty_sentences & data["label_id"].notna()


def build_pipeline(c: float) -> Pipeline:
    """Create the specified TF-IDF and class-balanced logistic pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
