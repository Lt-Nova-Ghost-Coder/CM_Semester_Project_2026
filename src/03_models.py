#!/usr/bin/env python3
"""Fit cutoff-safe ED diagnosis models and write aggregate-only reports."""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import duckdb
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_sample_weight


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CLASS_ORDER = (
    "NEURO",
    "CARDIAC_CIRC",
    "RESPIRATORY",
    "GI_ABDOMINAL",
    "INFECTION_FEVER",
    "GU_RENAL",
    "MSK",
    "INJURY",
    "PSYCH_SUBSTANCE",
    "METABOLIC_ENDO_HEME",
    "OTHER",
)
VITALS = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp")
TRIAGE_VALUES = VITALS + ("pain", "acuity")
TRIAGE_CATEGORICAL = ("gender", "arrival_transport")
S0_COLUMNS = (
    list(TRIAGE_VALUES)
    + [f"{name}_missing" for name in TRIAGE_VALUES]
    + ["age_at_intime", *TRIAGE_CATEGORICAL]
)
WINDOW_STATS = [
    f"{vital}_{stat}"
    for vital in VITALS
    for stat in ("last", "min", "max", "mean", "last_minus_first")
]
WINDOW_COLUMNS = (
    WINDOW_STATS
    + [f"{name}_missing" for name in WINDOW_STATS]
    + ["n_vitals_rows", "has_any_repeat_vitals"]
)
HISTORY_COLUMNS = [
    "n_prior_admissions",
    "n_prior_ed_stays",
    *[f"prior_dx_{category.lower()}" for category in CLASS_ORDER],
]
HOME_MED_COLUMNS = [
    "n_home_meds",
    *[f"home_med_class_{index:02d}" for index in range(1, 31)],
]
FEATURE_SETS: dict[str, list[str]] = {
    "S0": S0_COLUMNS,
    "S1": S0_COLUMNS + WINDOW_COLUMNS,
    "S2": S0_COLUMNS + WINDOW_COLUMNS + ["chiefcomplaint_clean"],
    "S3": S0_COLUMNS + WINDOW_COLUMNS + ["chiefcomplaint_clean"]
    + HISTORY_COLUMNS
    + HOME_MED_COLUMNS,
}
# S4 hook: upstream lab features prefixed with lab_ are appended when they exist.
FORBIDDEN_FEATURES = {
    "stay_id",
    "subject_id",
    "hadm_id",
    "diagnosis",
    "category",
    "true_category",
    "icd_code",
    "icd_version",
    "icd_title",
    "disposition",
    "outtime",
    "intime",
    "cutoff_time",
    "split",
}
GROUP_NAMES = ("triage", "vitals-window", "chief complaint text", "history", "home meds")
PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9")


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def feature_sets_for_columns(columns: list[str]) -> dict[str, list[str]]:
    available = set(columns)
    feature_sets: dict[str, list[str]] = {}
    for name, requested in FEATURE_SETS.items():
        missing = [column for column in requested if column not in available]
        if missing:
            raise ValueError(f"{name} is missing {len(missing)} required feature columns.")
        if set(requested) & FORBIDDEN_FEATURES:
            raise ValueError(f"{name} contains a forbidden leakage column.")
        feature_sets[name] = requested.copy()
    lab_columns = sorted(
        column for column in available if column.startswith("lab_")
    )
    if lab_columns:
        feature_sets["S4"] = feature_sets["S3"] + lab_columns
    return feature_sets


def assert_subject_split_integrity(frame: pd.DataFrame) -> None:
    split_count = frame.groupby("subject_id", sort=False)["split"].nunique()
    if bool((split_count > 1).any()):
        raise ValueError("A subject_id appears in more than one split.")


def assert_stay_split_integrity(frame: pd.DataFrame) -> None:
    split_count = frame.groupby("stay_id", sort=False)["split"].nunique()
    if bool((split_count > 1).any()):
        raise ValueError("A stay_id appears in more than one split.")


def fit_text_vectorizer(
    training_text: pd.Series | list[str],
    *,
    min_df: int = 20,
) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=3000,
        dtype=np.float32,
    )
    vectorizer.fit(pd.Series(training_text).fillna("").astype(str))
    return vectorizer


def _read_model_frame(processed_dir: Path, splits: tuple[str, ...]) -> pd.DataFrame:
    if not splits or any(split not in {"train", "val", "test"} for split in splits):
        raise ValueError("Requested split names must be train, val, or test.")
    if "test" in splits and not getattr(_read_model_frame, "allow_test", False):
        raise RuntimeError("TEST rows are available only in --final mode.")
    required = ("cohort", "labels", "features", "diagnosis")
    missing = [name for name in required if not (processed_dir / f"{name}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing processed inputs: " + ", ".join(f"{name}.parquet" for name in missing)
        )
    connection = duckdb.connect(database=":memory:")
    try:
        feature_path = sql_string(str(processed_dir / "features.parquet"))
        schema = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet({feature_path})"
        ).fetchall()
        feature_columns = [row[0] for row in schema if row[0] != "stay_id"]
        split_values = ", ".join(sql_string(split) for split in splits)
        cohort_path = sql_string(str(processed_dir / "cohort.parquet"))
        s4_path = processed_dir / "features_s4.parquet"
        s4_feature_columns: list[str] = []
        if s4_path.is_file():
            s4_schema = connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet({sql_string(str(s4_path))})"
            ).fetchall()
            s4_columns = [row[0] for row in s4_schema]
            if "stay_id" not in s4_columns:
                raise ValueError("features_s4.parquet is missing stay_id.")
            s4_feature_columns = [
                column for column in s4_columns if column.startswith("lab_")
            ]
            if (
                not s4_feature_columns
                or set(s4_columns)
                != set(feature_columns) | set(s4_feature_columns) | {"stay_id"}
            ):
                raise ValueError(
                    "features_s4.parquet must contain the S3 columns and lab_ features."
                )
            missing_s4_stays = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM read_parquet({cohort_path}) c
                LEFT JOIN read_parquet({sql_string(str(s4_path))}) s4 USING (stay_id)
                WHERE c.split IN ({', '.join(sql_string(split) for split in splits)})
                  AND s4.stay_id IS NULL
                """
            ).fetchone()[0]
            if missing_s4_stays:
                raise ValueError(
                    "features_s4.parquet does not contain every requested cohort stay."
                )
        feature_sets_for_columns(feature_columns + s4_feature_columns)
        feature_select = ", ".join(
            f"f.{sql_identifier(name)}" for name in feature_columns
        )
        if s4_feature_columns:
            feature_select += ", " + ", ".join(
                f"s4.{sql_identifier(name)}" for name in s4_feature_columns
            )
        labels_path = sql_string(str(processed_dir / "labels.parquet"))
        diagnosis_path = sql_string(str(processed_dir / "diagnosis.parquet"))
        s4_join = (
            f"JOIN read_parquet({sql_string(str(s4_path))}) s4 USING (stay_id)"
            if s4_feature_columns
            else ""
        )
        statement = f"""
            WITH primary_codes AS (
                SELECT d.stay_id,
                    regexp_replace(upper(trim(cast(d.icd_code AS VARCHAR))),
                        '[^A-Z0-9]', '', 'g') AS code,
                    try_cast(d.icd_version AS INTEGER) AS icd_version
                FROM read_parquet({diagnosis_path}) d
                JOIN read_parquet({cohort_path}) cohort_for_codes
                  ON cohort_for_codes.stay_id = d.stay_id
                WHERE d.seq_num = 1
                  AND cohort_for_codes.split IN ({split_values})
            ), symptom_flags AS (
                SELECT p.stay_id,
                    max(CASE
                        WHEN p.icd_version = 10 AND p.code LIKE 'R%' THEN 1
                        WHEN p.icd_version = 9 AND
                            try_cast(left(regexp_extract(p.code, '^([0-9]+)', 1), 3)
                                AS INTEGER) BETWEEN 780 AND 799 THEN 1
                        ELSE 0
                    END) AS is_symptom_code
                FROM primary_codes p
                GROUP BY p.stay_id
            )
            SELECT c.stay_id, c.subject_id, c.split,
                l.category AS true_category,
                coalesce(s.is_symptom_code, 0) AS is_symptom_code,
                {feature_select}
            FROM read_parquet({cohort_path}) c
            JOIN read_parquet({labels_path}) l USING (stay_id)
            JOIN read_parquet({feature_path}) f USING (stay_id)
            {s4_join}
            LEFT JOIN symptom_flags s USING (stay_id)
            WHERE c.split IN ({split_values})
            ORDER BY c.stay_id
        """
        frame = connection.execute(statement).fetchdf()
    finally:
        connection.close()
    if frame.empty:
        raise ValueError(f"No records found for requested split(s): {', '.join(splits)}.")
    if not set(frame["true_category"].unique()).issubset(CLASS_ORDER):
        raise ValueError("Labels include a category outside the frozen 11-class order.")
    assert_stay_split_integrity(frame)
    assert_subject_split_integrity(frame)
    return frame


def stratified_group_subsample(frame: pd.DataFrame, maximum_rows: int) -> pd.DataFrame:
    if maximum_rows <= 0:
        raise ValueError("--subsample must be a positive integer.")
    if len(frame) <= maximum_rows:
        return frame.copy()
    random = np.random.default_rng(SEED)
    group_rows = (
        frame.groupby(["split", "subject_id", "true_category"], sort=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    group_labels = (
        group_rows.sort_values(["split", "subject_id", "rows", "true_category"])
        .drop_duplicates(["split", "subject_id"], keep="last")
    )
    group_sizes = (
        frame.groupby(["split", "subject_id"], sort=False)
        .size()
        .rename("group_rows")
        .reset_index()
    )
    group_labels = group_labels.drop(columns="rows").merge(
        group_sizes, on=["split", "subject_id"], how="left"
    )
    split_sizes = frame["split"].value_counts().to_dict()
    total_rows = len(frame)
    chosen: set[tuple[str, Any]] = set()
    for split in ("train", "val"):
        split_target = maximum_rows * split_sizes.get(split, 0) / total_rows
        stratum = group_labels[group_labels["split"] == split]
        if stratum.empty:
            continue
        stratum_row_counts = stratum.groupby("true_category")["group_rows"].sum().to_dict()
        candidates: dict[str, list[tuple[Any, int]]] = {}
        targets: dict[str, float] = {}
        selected_by_class = {category: 0 for category in CLASS_ORDER}
        for category in CLASS_ORDER:
            class_groups = stratum[stratum["true_category"] == category]
            if class_groups.empty:
                continue
            targets[category] = split_target * stratum_row_counts.get(category, 0) / max(
                split_sizes.get(split, 0), 1
            )
            group_values = list(
                zip(class_groups["subject_id"], class_groups["group_rows"].astype(int))
            )
            random.shuffle(group_values)
            candidates[category] = group_values
        positions = {category: 0 for category in candidates}
        allocated = 0
        while True:
            eligible = [
                category
                for category, groups in candidates.items()
                if positions[category] < len(groups)
                and selected_by_class[category] < targets[category]
            ]
            if not eligible:
                break
            category = max(
                eligible,
                key=lambda value: (
                    (targets[value] - selected_by_class[value])
                    / max(targets[value], 1.0)
                ),
            )
            subject_id, group_size = candidates[category][positions[category]]
            positions[category] += 1
            if allocated and abs(split_target - allocated) <= abs(
                split_target - (allocated + group_size)
            ):
                continue
            chosen.add((split, subject_id))
            allocated += group_size
            selected_by_class[category] += group_size
        if allocated == 0:
            smallest_group = stratum.sort_values("group_rows").iloc[0]
            chosen.add((split, smallest_group["subject_id"]))
    mask = [
        (split, subject_id) in chosen
        for split, subject_id in zip(frame["split"], frame["subject_id"])
    ]
    sampled = frame.loc[mask].copy()
    assert_subject_split_integrity(sampled)
    return sampled


def permute_labels_within_splits(
    frame: pd.DataFrame,
    *,
    seed: int = SEED,
) -> pd.DataFrame:
    if "split" not in frame or "true_category" not in frame:
        raise ValueError("Label permutation requires split and true_category columns.")
    shuffled = frame.copy()
    rng = np.random.default_rng(seed)
    for split in ("train", "val"):
        mask = shuffled["split"] == split
        labels = shuffled.loc[mask, "true_category"].to_numpy(copy=True)
        shuffled.loc[mask, "true_category"] = rng.permutation(labels)
    return shuffled


def _as_numeric(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if not columns:
        return np.empty((len(frame), 0), dtype=np.float32)
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=np.float64,
        copy=True,
    )
    values[~np.isfinite(values)] = np.nan
    return values.astype(np.float32, copy=False)


class FeaturePreprocessor:
    def __init__(
        self,
        feature_set: str,
        feature_columns: list[str],
        *,
        logistic: bool,
        backend: str,
        seed: int = SEED,
    ) -> None:
        self.feature_set = feature_set
        self.feature_columns = feature_columns
        self.logistic = logistic
        self.backend = backend
        self.seed = seed
        self.numeric_columns = [
            column
            for column in feature_columns
            if column not in TRIAGE_CATEGORICAL and column != "chiefcomplaint_clean"
        ]
        self.categorical_columns = [
            column for column in feature_columns if column in TRIAGE_CATEGORICAL
        ]
        self.has_text = "chiefcomplaint_clean" in feature_columns
        self.numeric_imputer: SimpleImputer | None = None
        self.scaler: StandardScaler | None = None
        self.category_imputer: SimpleImputer | None = None
        self.encoder: OneHotEncoder | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: Any = None
        self.feature_names: list[str] = []
        self.feature_groups: dict[str, list[int]] = {name: [] for name in GROUP_NAMES}

    def fit_transform(self, frame: pd.DataFrame) -> sparse.csr_matrix | np.ndarray:
        parts: list[sparse.spmatrix] = []
        names: list[str] = []
        group_indices: dict[str, list[int]] = {name: [] for name in GROUP_NAMES}
        numeric = _as_numeric(frame, self.numeric_columns)
        if self.logistic:
            self.numeric_imputer = SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True,
            )
            numeric = self.numeric_imputer.fit_transform(numeric)
            self.scaler = StandardScaler(with_mean=False)
            numeric = self.scaler.fit_transform(numeric).astype(np.float32, copy=False)
            numeric_names = list(self.numeric_columns)
            indicator_features = getattr(self.numeric_imputer, "indicator_", None)
            if indicator_features is not None:
                numeric_names.extend(
                    f"{self.numeric_columns[index]}__imputed_missing"
                    for index in indicator_features.features_
                )
        else:
            numeric_names = list(self.numeric_columns)
        if numeric.shape[1]:
            start = len(names)
            parts.append(sparse.csr_matrix(numeric, dtype=np.float32))
            names.extend(f"numeric__{name}" for name in numeric_names)
            for index in range(start, len(names)):
                column_name = numeric_names[index - start]
                group = self._group_for_column(column_name.replace("__imputed_missing", ""))
                group_indices[group].append(index)

        if self.categorical_columns:
            self.category_imputer = SimpleImputer(
                strategy="constant", fill_value="__MISSING__"
            )
            categories = self.category_imputer.fit_transform(
                frame[self.categorical_columns].astype(object)
            )
            self.encoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=True, dtype=np.float32
            )
            encoded = self.encoder.fit_transform(categories).tocsr()
            category_names = self.encoder.get_feature_names_out(
                self.categorical_columns
            ).tolist()
            start = len(names)
            parts.append(encoded)
            names.extend(f"category__{name}" for name in category_names)
            group_indices["triage"].extend(range(start, len(names)))

        if self.has_text:
            self.vectorizer = fit_text_vectorizer(
                frame["chiefcomplaint_clean"], min_df=20
            )
            text = self.vectorizer.transform(
                frame["chiefcomplaint_clean"].fillna("").astype(str)
            ).tocsr()
            if self.backend == "sklearn-hist":
                max_components = min(
                    100, max(1, text.shape[0] - 1), max(1, text.shape[1] - 1)
                )
                from sklearn.decomposition import TruncatedSVD

                self.svd = TruncatedSVD(
                    n_components=max_components, random_state=self.seed
                )
                text_values = self.svd.fit_transform(text).astype(np.float32, copy=False)
                text_names = [
                    f"text_svd_{index + 1:03d}" for index in range(text_values.shape[1])
                ]
                text_part: sparse.spmatrix = sparse.csr_matrix(text_values)
            else:
                text_names = [
                    f"text__{token}"
                    for token in self.vectorizer.get_feature_names_out().tolist()
                ]
                text_part = text
            start = len(names)
            parts.append(text_part)
            names.extend(text_names)
            group_indices["chief complaint text"].extend(range(start, len(names)))

        self.feature_names = names
        self.feature_groups = group_indices
        matrix = sparse.hstack(parts, format="csr", dtype=np.float32)
        if self.backend == "sklearn-hist":
            return matrix.toarray().astype(np.float32, copy=False)
        return matrix

    def transform(self, frame: pd.DataFrame) -> sparse.csr_matrix | np.ndarray:
        parts: list[sparse.spmatrix] = []
        numeric = _as_numeric(frame, self.numeric_columns)
        if self.logistic:
            if self.numeric_imputer is None or self.scaler is None:
                raise RuntimeError("Logistic numeric preprocessing was not fitted.")
            numeric = self.numeric_imputer.transform(numeric)
            numeric = self.scaler.transform(numeric).astype(np.float32, copy=False)
        if numeric.shape[1]:
            parts.append(sparse.csr_matrix(numeric, dtype=np.float32))
        if self.categorical_columns:
            if self.category_imputer is None or self.encoder is None:
                raise RuntimeError("Categorical preprocessing was not fitted.")
            categories = self.category_imputer.transform(
                frame[self.categorical_columns].astype(object)
            )
            parts.append(self.encoder.transform(categories).tocsr())
        if self.has_text:
            if self.vectorizer is None:
                raise RuntimeError("TF-IDF was not fitted on training data.")
            text = self.vectorizer.transform(
                frame["chiefcomplaint_clean"].fillna("").astype(str)
            ).tocsr()
            if self.svd is not None:
                text = sparse.csr_matrix(self.svd.transform(text), dtype=np.float32)
            parts.append(text)
        matrix = sparse.hstack(parts, format="csr", dtype=np.float32)
        if self.backend == "sklearn-hist":
            return matrix.toarray().astype(np.float32, copy=False)
        return matrix

    @staticmethod
    def _group_for_column(column: str) -> str:
        if column in HISTORY_COLUMNS:
            return "history"
        if column in HOME_MED_COLUMNS:
            return "home meds"
        if column in WINDOW_COLUMNS:
            return "vitals-window"
        return "triage"


def _fit_lightgbm(
    x_train: sparse.csr_matrix,
    y_train: np.ndarray,
    x_val: sparse.csr_matrix,
    y_val: np.ndarray,
    sample_weight: np.ndarray,
) -> tuple[Any, int]:
    import lightgbm as lgb

    train_set = lgb.Dataset(
        x_train,
        label=y_train,
        weight=sample_weight,
        free_raw_data=False,
    )
    valid_set = lgb.Dataset(x_val, label=y_val, reference=train_set, free_raw_data=False)
    model = lgb.train(
        {
            "objective": "multiclass",
            "num_class": len(CLASS_ORDER),
            "metric": "multi_logloss",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbosity": -1,
            "seed": SEED,
            "feature_fraction_seed": SEED,
            "bagging_seed": SEED,
            "data_random_seed": SEED,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 4,
        },
        train_set,
        num_boost_round=1000,
        valid_sets=[valid_set],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    return model, int(model.best_iteration or 1000)


def _fit_xgboost(
    x_train: Any,
    y_train: np.ndarray,
    x_val: Any,
    y_val: np.ndarray,
    sample_weight: np.ndarray,
) -> tuple[Any, int]:
    from xgboost import XGBClassifier

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASS_ORDER),
        eval_metric="mlogloss",
        tree_method="hist",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        early_stopping_rounds=50,
        random_state=SEED,
        n_jobs=4,
    )
    model.fit(
        x_train,
        y_train,
        sample_weight=sample_weight,
        eval_set=[(x_val, y_val)],
        verbose=False,
    )
    return model, int(model.best_iteration + 1)


def _fit_hist_gradient_boosting(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    sample_weight: np.ndarray,
) -> tuple[Any, int]:
    from copy import deepcopy
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_iter=1,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        warm_start=True,
        random_state=SEED,
    )
    best_model = None
    best_loss = math.inf
    best_iteration = 0
    last_improvement = 0
    for iteration in range(1, 201):
        model.set_params(max_iter=iteration)
        model.fit(x_train, y_train, sample_weight=sample_weight)
        if iteration % 5 == 0:
            probabilities = model.predict_proba(x_val)
            loss = log_loss(y_val, probabilities, labels=np.arange(len(CLASS_ORDER)))
            if loss < best_loss:
                best_loss = loss
                best_model = deepcopy(model)
                best_iteration = iteration
                last_improvement = iteration
            if iteration - last_improvement >= 30:
                break
    if best_model is None:
        raise RuntimeError("HistGradientBoosting did not produce a validation checkpoint.")
    return best_model, best_iteration


def fit_classifier(
    model_name: str,
    backend: str,
    x_train: Any,
    y_train: np.ndarray,
    x_val: Any,
    y_val: np.ndarray,
) -> tuple[Any, int, float]:
    sample_weight = compute_sample_weight("balanced", y_train).astype(np.float32)
    started = time.perf_counter()
    if model_name == "logistic":
        model = LogisticRegression(
            solver="lbfgs",
            class_weight="balanced",
            max_iter=1500,
            tol=1e-2,
            random_state=SEED,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            model.fit(x_train, y_train)
        best_iteration = int(model.n_iter_.max())
    elif backend == "lightgbm":
        model, best_iteration = _fit_lightgbm(
            x_train, y_train, x_val, y_val, sample_weight
        )
    elif backend == "xgboost":
        model, best_iteration = _fit_xgboost(
            x_train, y_train, x_val, y_val, sample_weight
        )
    else:
        model, best_iteration = _fit_hist_gradient_boosting(
            x_train, y_train, x_val, y_val, sample_weight
        )
    elapsed = time.perf_counter() - started
    return model, best_iteration, elapsed


def predict_probabilities(model: Any, model_name: str, backend: str, matrix: Any) -> np.ndarray:
    if model_name == "gbt" and backend == "lightgbm":
        probabilities = np.asarray(model.predict(matrix, num_iteration=model.best_iteration))
    else:
        probabilities = np.asarray(model.predict_proba(matrix))
    if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASS_ORDER):
        raise ValueError("A model did not return probabilities for all 11 classes.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("A model returned non-finite class probabilities.")
    return probabilities


def compute_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    predicted = np.argmax(probabilities, axis=1)
    one_hot = np.eye(len(CLASS_ORDER), dtype=np.float64)[y_true]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predicted,
        labels=np.arange(len(CLASS_ORDER)),
        zero_division=0,
    )
    class_auc: list[float] = []
    class_ap: list[float] = []
    for index in range(len(CLASS_ORDER)):
        binary = (y_true == index).astype(np.uint8)
        if binary.min() == binary.max():
            class_auc.append(float("nan"))
            class_ap.append(float("nan"))
        else:
            class_auc.append(float(roc_auc_score(binary, probabilities[:, index])))
            class_ap.append(float(average_precision_score(binary, probabilities[:, index])))
    top_order = np.argsort(probabilities, axis=1)[:, ::-1]
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "top1_accuracy": float(np.mean(top_order[:, :1] == y_true[:, None])),
        "top3_accuracy": float(np.mean(np.any(top_order[:, :3] == y_true[:, None], axis=1))),
        "top5_accuracy": float(np.mean(np.any(top_order[:, :5] == y_true[:, None], axis=1))),
        "macro_auroc": float(np.nanmean(class_auc)),
        "macro_auprc": float(np.nanmean(class_ap)),
        "log_loss": float(log_loss(y_true, probabilities, labels=np.arange(len(CLASS_ORDER)))),
        "brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "precision": precision.astype(float),
        "recall": recall.astype(float),
        "f1": f1.astype(float),
        "auroc": np.asarray(class_auc, dtype=float),
        "auprc": np.asarray(class_ap, dtype=float),
        "confusion": confusion_matrix(
            y_true, predicted, labels=np.arange(len(CLASS_ORDER)), normalize="true"
        ),
    }


def clustered_bootstrap(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    subject_ids: np.ndarray,
    *,
    resamples: int = 200,
    rng: np.random.Generator | None = None,
) -> dict[str, tuple[float, float]]:
    rng = rng or np.random.default_rng(SEED)
    group_indices: dict[Any, np.ndarray] = {}
    for subject_id in pd.unique(subject_ids):
        group_indices[subject_id] = np.flatnonzero(subject_ids == subject_id)
    subjects = np.asarray(list(group_indices), dtype=object)
    macro_scores: list[float] = []
    top3_scores: list[float] = []
    for _ in range(resamples):
        sampled_subjects = rng.choice(subjects, size=len(subjects), replace=True)
        indices = np.concatenate([group_indices[subject] for subject in sampled_subjects])
        sampled_y = y_true[indices]
        sampled_probabilities = probabilities[indices]
        predicted = np.argmax(sampled_probabilities, axis=1)
        macro_scores.append(
            float(
                f1_score(
                    sampled_y,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            )
        )
        top_order = np.argsort(sampled_probabilities, axis=1)[:, -3:]
        top3_scores.append(
            float(np.mean(np.any(top_order == sampled_y[:, None], axis=1)))
        )
    return {
        "macro_f1": tuple(np.percentile(macro_scores, [2.5, 97.5]).tolist()),
        "top3_accuracy": tuple(np.percentile(top3_scores, [2.5, 97.5]).tolist()),
    }


def paired_cluster_bootstrap_difference(
    y_true: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    subject_ids: np.ndarray,
    *,
    resamples: int = 200,
) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    group_indices = {
        subject: np.flatnonzero(subject_ids == subject)
        for subject in pd.unique(subject_ids)
    }
    subjects = np.asarray(list(group_indices), dtype=object)
    differences: list[float] = []
    for _ in range(resamples):
        sampled = rng.choice(subjects, size=len(subjects), replace=True)
        indices = np.concatenate([group_indices[subject] for subject in sampled])
        score_a = f1_score(
            y_true[indices],
            np.argmax(probabilities_a[indices], axis=1),
            average="macro",
            zero_division=0,
        )
        score_b = f1_score(
            y_true[indices],
            np.argmax(probabilities_b[indices], axis=1),
            average="macro",
            zero_division=0,
        )
        differences.append(float(score_b - score_a))
    return tuple(np.percentile(differences, [2.5, 97.5]).tolist())


def fit_isotonic_calibrators(
    y_true: np.ndarray, probabilities: np.ndarray
) -> list[IsotonicRegression]:
    calibrators: list[IsotonicRegression] = []
    for index in range(len(CLASS_ORDER)):
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(probabilities[:, index], (y_true == index).astype(np.uint8))
        calibrators.append(calibrator)
    return calibrators


def apply_isotonic_calibrators(
    calibrators: list[IsotonicRegression], probabilities: np.ndarray
) -> np.ndarray:
    calibrated = np.column_stack(
        [model.predict(probabilities[:, index]) for index, model in enumerate(calibrators)]
    )
    sums = calibrated.sum(axis=1)
    if np.any(~np.isfinite(sums)) or np.any(sums <= 0):
        raise ValueError("Isotonic calibration produced rows that cannot be normalized.")
    return calibrated / sums[:, None]


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    class_errors: list[float] = []
    for class_index in range(len(CLASS_ORDER)):
        confidence = probabilities[:, class_index]
        observed = (y_true == class_index).astype(float)
        error = 0.0
        for index in range(bins):
            selected = (confidence >= edges[index]) & (
                confidence <= edges[index + 1]
                if index == bins - 1
                else confidence < edges[index + 1]
            )
            if selected.any():
                error += selected.mean() * abs(
                    float(observed[selected].mean() - confidence[selected].mean())
                )
        class_errors.append(error)
    return float(np.mean(class_errors))


def _markdown_table(headers: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "—"
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _save_predictions(
    records: list[dict[str, Any]],
    frame: pd.DataFrame,
    output_path: Path,
) -> None:
    common = pd.DataFrame(
        {
            "stay_id": frame["stay_id"].to_numpy(),
            "subject_id": frame["subject_id"].to_numpy(),
            "split": frame["split"].to_numpy(),
            "true_category": frame["true_category"].to_numpy(),
            "is_symptom_code": frame["is_symptom_code"].astype(np.int8).to_numpy(),
        }
    )
    rows: list[pd.DataFrame] = []
    for record in records:
        probabilities = record["probabilities"]
        output = common.copy()
        output["feature_set"] = record["feature_set"]
        output["model"] = record["model"]
        for index, category in enumerate(CLASS_ORDER):
            output[f"prob_{category}"] = probabilities[:, index].astype(np.float32)
        rows.append(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(output_path, index=False)


def _records_from_prediction_file(path: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    predictions = pd.read_parquet(path)
    required = {
        "stay_id",
        "subject_id",
        "split",
        "true_category",
        "is_symptom_code",
        "feature_set",
        "model",
        *[f"prob_{category}" for category in CLASS_ORDER],
    }
    if not required.issubset(predictions.columns):
        raise ValueError("Saved prediction file is missing required evaluation columns.")
    metadata = predictions[
        ["stay_id", "subject_id", "split", "true_category", "is_symptom_code"]
    ].drop_duplicates("stay_id")
    records: list[dict[str, Any]] = []
    for (feature_set, model), group in predictions.groupby(
        ["feature_set", "model"], sort=False
    ):
        ordered = group.sort_values("stay_id")
        records.append(
            {
                "feature_set": feature_set,
                "model": model,
                "probabilities": ordered[
                    [f"prob_{category}" for category in CLASS_ORDER]
                ].to_numpy(dtype=np.float64),
                "stay_ids": ordered["stay_id"].to_numpy(),
                "subject_ids": ordered["subject_id"].to_numpy(),
                "true_categories": ordered["true_category"].to_numpy(),
                "is_symptom_code": ordered["is_symptom_code"].to_numpy(dtype=np.int8),
            }
        )
    return metadata, records


def _metric_records(
    records: list[dict[str, Any]],
    *,
    bootstrap: bool,
) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    headline: list[dict[str, Any]] = []
    per_class: list[tuple[Any, ...]] = []
    confusion_rows: list[tuple[Any, ...]] = []
    rng = np.random.default_rng(SEED)
    for record in records:
        y_full = np.asarray([CLASS_ORDER.index(x) for x in record["true_categories"]])
        probs = record["probabilities"]
        subject_ids = record["subject_ids"]
        is_symptom = record["is_symptom_code"].astype(bool)
        for population, mask in (
            ("all", np.ones(len(y_full), dtype=bool)),
            ("non-symptom", ~is_symptom),
        ):
            if not mask.any():
                continue
            y = y_full[mask]
            selected_probabilities = probs[mask]
            metrics = compute_metrics(y, selected_probabilities)
            intervals = (
                clustered_bootstrap(
                    y,
                    selected_probabilities,
                    subject_ids[mask],
                    resamples=200,
                    rng=rng,
                )
                if bootstrap and population == "all"
                else {}
            )
            headline.append(
                {
                    "feature_set": record["feature_set"],
                    "model": record["model"],
                    "population": population,
                    "metrics": metrics,
                    "intervals": intervals,
                }
            )
            for index, category in enumerate(CLASS_ORDER):
                per_class.append(
                    (
                        record["feature_set"],
                        record["model"],
                        population,
                        category,
                        int(np.sum(y == index)),
                        metrics["precision"][index],
                        metrics["recall"][index],
                        metrics["f1"][index],
                        metrics["auroc"][index],
                        metrics["auprc"][index],
                    )
                )
                confusion_rows.append(
                    (
                        record["feature_set"],
                        record["model"],
                        population,
                        category,
                        *metrics["confusion"][index].tolist(),
                    )
                )
    return headline, per_class, confusion_rows


def _make_report(
    mode: str,
    data_dir: str,
    sample_count: int,
    headline: list[dict[str, Any]],
    per_class: list[tuple[Any, ...]],
    confusion_rows: list[tuple[Any, ...]],
    fit_rows: list[tuple[Any, ...]],
    paired_interval: tuple[float, float] | None,
    best_feature_set: str,
    best_model: str,
    backend: str,
    calibration_rows: list[tuple[Any, ...]] | None = None,
    importance_group_rows: list[tuple[Any, ...]] | None = None,
    importance_feature_rows: list[tuple[Any, ...]] | None = None,
) -> str:
    headline_rows: list[tuple[Any, ...]] = []
    for item in headline:
        metric = item["metrics"]
        interval = item["intervals"]
        macro_ci = interval.get("macro_f1", (None, None))
        top3_ci = interval.get("top3_accuracy", (None, None))
        headline_rows.append(
            (
                item["feature_set"],
                item["model"],
                item["population"],
                metric["n"],
                metric["macro_f1"],
                macro_ci[0],
                macro_ci[1],
                metric["accuracy"],
                metric["top1_accuracy"],
                metric["top3_accuracy"],
                top3_ci[0],
                top3_ci[1],
                metric["top5_accuracy"],
                metric["macro_auroc"],
                metric["macro_auprc"],
                metric["log_loss"],
                metric["brier"],
            )
        )
    paired_rows = []
    if paired_interval is not None:
        paired_rows.append(
            (
                "S3 minus S0, selected model",
                best_model,
                paired_interval[0],
                paired_interval[1],
                "200 subject-clustered VAL resamples",
            )
        )
    backend_rows = [
        (data_dir, mode, SEED, sample_count, backend, best_feature_set, best_model)
    ]
    report = [
        "# ED Diagnosis Model Evaluation",
        "",
        "## Run configuration",
        _markdown_table(
            (
                "Data",
                "Mode",
                "Seed",
                "Analyzed stays",
                "Boosting backend",
                "Selected feature set",
                "Selected model",
            ),
            backend_rows,
        ),
        "",
        "## Aggregate metrics",
        _markdown_table(
            (
                "Feature set",
                "Model",
                "Population",
                "Stays",
                "Macro-F1",
                "Macro-F1 CI low",
                "Macro-F1 CI high",
                "Accuracy",
                "Top-1",
                "Top-3",
                "Top-3 CI low",
                "Top-3 CI high",
                "Top-5",
                "Macro AUROC",
                "Macro AUPRC",
                "Log-loss",
                "Brier",
            ),
            headline_rows,
        ),
        "",
        "## Per-class metrics",
        _markdown_table(
            (
                "Feature set",
                "Model",
                "Population",
                "Class",
                "Stays",
                "Precision",
                "Recall",
                "F1",
                "AUROC",
                "AUPRC",
            ),
            per_class,
        ),
        "",
        "## Row-normalized confusion matrices",
        _markdown_table(
            (
                "Feature set",
                "Model",
                "Population",
                "Actual class",
                *CLASS_ORDER,
            ),
            confusion_rows,
        ),
        "",
        "## Fit wall-clock times",
        _markdown_table(("Feature set", "Model", "Fit seconds", "Best iteration"), fit_rows),
        "",
        "## Paired S0 versus S3 macro-F1 interval",
        _markdown_table(
            ("Comparison", "Model", "95% CI low", "95% CI high", "Resampling"),
            paired_rows,
        ),
    ]
    if calibration_rows is not None:
        report.extend(
            [
                "",
                "## TEST calibration metrics",
                _markdown_table(
                    ("Population", "Output", "Brier", "ECE (15 bins)"),
                    calibration_rows,
                ),
            ]
        )
    else:
        report.extend(
            [
                "",
                "## TEST calibration metrics",
                _markdown_table(
                    ("Status", "Details"),
                    [("Deferred", "TEST was not read; calibration is evaluated only with --final.")],
                ),
            ]
        )
    if importance_group_rows is not None:
        report.extend(
            [
                "",
                "## TEST explanation importance by feature group",
                _markdown_table(("Feature group", "Mean absolute importance"), importance_group_rows),
                "",
                "## TEST top individual feature importance",
                _markdown_table(("Feature", "Mean absolute importance"), importance_feature_rows or []),
            ]
        )
    else:
        report.extend(
            [
                "",
                "## TEST explanation importance",
                _markdown_table(
                    ("Status", "Details"),
                    [("Deferred", "TEST was not read; importance is evaluated only with --final.")],
                ),
            ]
        )
    return "\n".join(report) + "\n"


def _set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _figure_class_distribution(frame: pd.DataFrame, output: Path) -> None:
    counts = (
        frame.groupby(["true_category", "split"])["stay_id"]
        .count()
        .unstack(fill_value=0)
        .reindex(CLASS_ORDER, fill_value=0)
    )
    fig, axis = plt.subplots(figsize=(11, 5))
    splits = [split for split in ("train", "val", "test") if split in counts.columns]
    counts[splits].plot(
        kind="bar",
        ax=axis,
        color=[PALETTE[index] for index in range(len(splits))],
    )
    axis.set_title("Diagnosis category counts by accessible split")
    axis.set_xlabel("Primary diagnosis category")
    axis.set_ylabel("Stays")
    axis.legend(title="Split")
    axis.tick_params(axis="x", rotation=35)
    _save_figure(fig, output)


def _figure_ablation(
    headline: list[dict[str, Any]],
    metric_name: str,
    output: Path,
    title: str,
    *,
    use_ci: bool,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    for model_index, model in enumerate(("logistic", "gbt")):
        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for feature_set in ("S0", "S1", "S2", "S3"):
            item = next(
                value
                for value in headline
                if value["feature_set"] == feature_set
                and value["model"] == model
                and value["population"] == "all"
            )
            means.append(float(item["metrics"][metric_name]))
            ci = item["intervals"].get(metric_name)
            if use_ci and ci:
                lows.append(means[-1] - ci[0])
                highs.append(ci[1] - means[-1])
            else:
                lows.append(0.0)
                highs.append(0.0)
        axis.errorbar(
            ("S0", "S1", "S2", "S3"),
            means,
            yerr=np.asarray([lows, highs]) if use_ci else None,
            marker="o",
            capsize=3,
            color=PALETTE[model_index],
            label=model,
        )
    axis.set_title(title)
    axis.set_xlabel("Cumulative feature set")
    axis.set_ylabel("Macro-F1" if metric_name == "macro_f1" else "Top-3 accuracy")
    axis.legend(title="Model")
    _save_figure(fig, output)


def _figure_confusion(
    record: dict[str, Any], output: Path, title: str
) -> None:
    y = np.asarray([CLASS_ORDER.index(x) for x in record["true_categories"]])
    matrix = confusion_matrix(
        y,
        np.argmax(record["probabilities"], axis=1),
        labels=np.arange(len(CLASS_ORDER)),
        normalize="true",
    )
    fig, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, cmap="cividis", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(np.arange(len(CLASS_ORDER)), labels=CLASS_ORDER, rotation=60, ha="right")
    axis.set_yticks(np.arange(len(CLASS_ORDER)), labels=CLASS_ORDER)
    axis.set_xlabel("Predicted category")
    axis.set_ylabel("True category")
    axis.set_title(title)
    fig.colorbar(image, ax=axis, label="Row-normalized proportion")
    _save_figure(fig, output)


def _figure_class_f1(
    records: list[dict[str, Any]], selected_model: str, output: Path
) -> None:
    values: dict[str, np.ndarray] = {}
    for feature_set in ("S0", "S3"):
        record = next(
            item
            for item in records
            if item["feature_set"] == feature_set and item["model"] == selected_model
        )
        y = np.asarray([CLASS_ORDER.index(x) for x in record["true_categories"]])
        values[feature_set] = compute_metrics(y, record["probabilities"])["f1"]
    x = np.arange(len(CLASS_ORDER))
    width = 0.38
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.bar(x - width / 2, values["S0"], width, label="S0", color=PALETTE[0])
    axis.bar(x + width / 2, values["S3"], width, label="S3", color=PALETTE[1])
    axis.set_title(f"Per-class validation F1: S0 versus S3 ({selected_model})")
    axis.set_xlabel("Primary diagnosis category")
    axis.set_ylabel("F1")
    axis.set_xticks(x, labels=CLASS_ORDER, rotation=35, ha="right")
    axis.legend()
    _save_figure(fig, output)


def _figure_subset(
    headline: list[dict[str, Any]],
    feature_set: str,
    model: str,
    output: Path,
) -> None:
    items = {
        item["population"]: item
        for item in headline
        if item["feature_set"] == feature_set and item["model"] == model
    }
    labels = ["all", "non-symptom"]
    values = [items[key]["metrics"]["macro_f1"] for key in labels]
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.bar(labels, values, color=[PALETTE[0], PALETTE[2]])
    axis.set_title(f"Validation macro-F1: all versus non-symptom ({feature_set}, {model})")
    axis.set_xlabel("Population")
    axis.set_ylabel("Macro-F1")
    _save_figure(fig, output)


def _figure_cohort_flow(frame: pd.DataFrame, output: Path) -> None:
    counts = frame["split"].value_counts().reindex(["train", "val", "test"]).dropna()
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.bar(counts.index, counts.values, color=[PALETTE[0], PALETTE[1], PALETTE[2]][: len(counts)])
    axis.set_title("Accessible cohort rows by split")
    axis.set_xlabel("Split")
    axis.set_ylabel("Stays")
    _save_figure(fig, output)


def _figure_deferred(output: Path, title: str, message: str) -> None:
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.axis("off")
    axis.set_title(title)
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    _save_figure(fig, output)


def _plot_validation_figures(
    frame: pd.DataFrame,
    headline: list[dict[str, Any]],
    records: list[dict[str, Any]],
    best_feature_set: str,
    best_model: str,
    output_dir: Path,
) -> None:
    _set_plot_style()
    _figure_class_distribution(frame, output_dir / "fig1_class_distribution.png")
    _figure_ablation(
        headline,
        "macro_f1",
        output_dir / "fig2_ablation_macro_f1.png",
        "Validation macro-F1 by feature set",
        use_ci=True,
    )
    _figure_ablation(
        headline,
        "top3_accuracy",
        output_dir / "fig3_ablation_top3.png",
        "Validation top-3 accuracy by feature set",
        use_ci=False,
    )
    best_record = next(
        item
        for item in records
        if item["feature_set"] == best_feature_set and item["model"] == best_model
    )
    _figure_confusion(
        best_record,
        output_dir / "fig4_confusion_matrix_best.png",
        f"Validation confusion matrix ({best_feature_set}, {best_model})",
    )
    _figure_class_f1(records, best_model, output_dir / "fig5_per_class_f1_s0_vs_s3.png")
    _figure_deferred(
        output_dir / "fig6_reliability_before_after.png",
        "TEST reliability before/after calibration",
        "Deferred: TEST is not read without --final.",
    )
    _figure_deferred(
        output_dir / "fig7_importance_by_group.png",
        "TEST feature importance by group",
        "Deferred: TEST is not read without --final.",
    )
    _figure_subset(
        headline,
        best_feature_set,
        best_model,
        output_dir / "fig8_nonsymptom_subset_vs_all.png",
    )
    _figure_cohort_flow(frame, output_dir / "fig9_cohort_flow.png")


def _figure_reliability(
    y_true: np.ndarray,
    uncalibrated: np.ndarray,
    calibrated: np.ndarray,
    largest_classes: list[int],
    output: Path,
) -> None:
    bins = 15
    edges = np.linspace(0.0, 1.0, bins + 1)

    def reliability(probabilities: np.ndarray, class_index: int) -> tuple[np.ndarray, np.ndarray]:
        confidence = probabilities[:, class_index]
        observed = (y_true == class_index).astype(float)
        mean_predicted: list[float] = []
        fraction_positive: list[float] = []
        for index in range(bins):
            mask = (confidence >= edges[index]) & (
                confidence <= edges[index + 1] if index == bins - 1 else confidence < edges[index + 1]
            )
            if mask.any():
                mean_predicted.append(float(confidence[mask].mean()))
                fraction_positive.append(float(observed[mask].mean()))
            else:
                mean_predicted.append(float("nan"))
                fraction_positive.append(float("nan"))
        return np.asarray(mean_predicted), np.asarray(fraction_positive)

    fig, axis = plt.subplots(figsize=(7, 6))
    for calibrated_flag, probabilities, color in (
        (False, uncalibrated, PALETTE[0]),
        (True, calibrated, PALETTE[1]),
    ):
        class_curves = [
            reliability(probabilities, index) for index in range(len(CLASS_ORDER))
        ]
        macro_x = np.nanmean(np.stack([row[0] for row in class_curves]), axis=0)
        macro_y = np.nanmean(np.stack([row[1] for row in class_curves]), axis=0)
        axis.plot(
            macro_x,
            macro_y,
            marker="o",
            color=color,
            label="Macro calibrated" if calibrated_flag else "Macro uncalibrated",
        )
        for class_index in largest_classes:
            x_values, y_values = reliability(probabilities, class_index)
            axis.plot(
                x_values,
                y_values,
                marker=".",
                linestyle="--",
                color=color,
                alpha=0.8,
                label=f"{CLASS_ORDER[class_index]} {'cal' if calibrated_flag else 'uncal'}",
            )
    axis.plot((0, 1), (0, 1), color="#666666", linestyle=":", label="Perfect calibration")
    axis.set_title("TEST one-vs-rest reliability")
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed event frequency")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.legend(fontsize=8, ncol=2)
    _save_figure(fig, output)


def _importance_by_shap(
    model: Any,
    preprocessor: FeaturePreprocessor,
    matrix: Any,
    sample_size: int = 5000,
) -> tuple[dict[str, float], list[tuple[str, float]]]:
    import shap

    if isinstance(model, LogisticRegression):
        explanation = shap.LinearExplainer(model, matrix[: min(100, sample_size)])
    else:
        explanation = shap.TreeExplainer(model)
    shap_values = explanation.shap_values(matrix[:sample_size])
    if isinstance(shap_values, list):
        importance = np.mean(
            np.stack([np.mean(np.abs(values), axis=0) for values in shap_values]), axis=0
        )
    else:
        values = np.asarray(shap_values)
        if values.ndim == 3:
            importance = np.mean(np.abs(values), axis=(0, 2))
        elif values.ndim == 2:
            importance = np.mean(np.abs(values), axis=0)
        else:
            raise ValueError("SHAP returned an unsupported multiclass shape.")
    group_scores = {
        name: float(np.sum(importance[indices]))
        for name, indices in preprocessor.feature_groups.items()
    }
    top_indices = np.argsort(importance)[::-1][:20]
    top_features = [
        (preprocessor.feature_names[index], float(importance[index]))
        for index in top_indices
    ]
    return group_scores, top_features


def _permutation_importance(
    model: Any,
    model_name: str,
    backend: str,
    preprocessor: FeaturePreprocessor,
    matrix: Any,
    y_true: np.ndarray,
    *,
    sample_size: int = 5000,
) -> tuple[dict[str, float], list[tuple[str, float]]]:
    size = min(sample_size, matrix.shape[0])
    indices = np.random.default_rng(SEED).choice(matrix.shape[0], size=size, replace=False)
    x_sample = matrix[indices]
    y_sample = y_true[indices]
    base_score = f1_score(
        y_sample,
        np.argmax(predict_probabilities(model, model_name, backend, x_sample), axis=1),
        average="macro",
        zero_division=0,
    )
    group_scores: dict[str, float] = {}
    random = np.random.default_rng(SEED)
    sparse_input = sparse.issparse(x_sample)
    dense_sample = (
        x_sample.toarray().astype(np.float32, copy=False)
        if sparse_input
        else np.asarray(x_sample)
    )
    for group, columns in preprocessor.feature_groups.items():
        if not columns:
            group_scores[group] = 0.0
            continue
        permutation = random.permutation(size)
        permuted = dense_sample.copy()
        permuted[:, columns] = dense_sample[permutation][:, columns]
        if sparse_input:
            permuted = sparse.csr_matrix(permuted, dtype=np.float32)
        score = f1_score(
            y_sample,
            np.argmax(predict_probabilities(model, model_name, backend, permuted), axis=1),
            average="macro",
            zero_division=0,
        )
        group_scores[group] = float(base_score - score)

    candidate_indices = np.arange(len(preprocessor.feature_names))
    if hasattr(model, "feature_importance"):
        importance_rank = model.feature_importance(importance_type="gain")
    elif hasattr(model, "feature_importances_"):
        importance_rank = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance_rank = np.mean(np.abs(model.coef_), axis=0)
    else:
        importance_rank = np.ones(len(candidate_indices), dtype=float)
    candidates = np.argsort(importance_rank)[::-1][: min(100, len(candidate_indices))]
    individual_scores: list[tuple[str, float]] = []
    for feature_index in candidates:
        permuted = dense_sample.copy()
        permuted[:, feature_index] = dense_sample[random.permutation(size), feature_index]
        score = f1_score(
            y_sample,
            np.argmax(predict_probabilities(model, model_name, backend, permuted), axis=1),
            average="macro",
            zero_division=0,
        )
        individual_scores.append(
            (preprocessor.feature_names[feature_index], float(base_score - score))
        )
    individual_scores.sort(key=lambda item: item[1], reverse=True)
    return group_scores, individual_scores[:20]


def _write_importance_figure(group_rows: list[tuple[Any, ...]], output: Path) -> None:
    ordered = sorted(group_rows, key=lambda row: row[1])
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.barh(
        [row[0] for row in ordered],
        [row[1] for row in ordered],
        color=PALETTE[0],
    )
    axis.set_title("TEST mean absolute importance by feature group")
    axis.set_xlabel("Importance score")
    axis.set_ylabel("Feature group")
    _save_figure(fig, output)


def _write_confusion_and_calibration_figures(
    records: list[dict[str, Any]],
    best_feature_set: str,
    best_model: str,
    calibrators: list[IsotonicRegression],
    test_frame: pd.DataFrame,
    output_dir: Path,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    best_record = next(
        item
        for item in records
        if item["feature_set"] == best_feature_set and item["model"] == best_model
    )
    probabilities = best_record["probabilities"]
    y_true = np.asarray([CLASS_ORDER.index(x) for x in best_record["true_categories"]])
    calibrated = apply_isotonic_calibrators(calibrators, probabilities)
    raw_metrics = compute_metrics(y_true, probabilities)
    calibrated_metrics = compute_metrics(y_true, calibrated)
    calibration_rows = [
        ("all", "uncalibrated", raw_metrics["brier"], expected_calibration_error(y_true, probabilities)),
        ("all", "isotonic", calibrated_metrics["brier"], expected_calibration_error(y_true, calibrated)),
    ]
    counts = np.bincount(y_true, minlength=len(CLASS_ORDER))
    largest = np.argsort(counts)[::-1][:3].tolist()
    _figure_reliability(
        y_true,
        probabilities,
        calibrated,
        largest,
        output_dir / "fig6_reliability_before_after.png",
    )
    return calibration_rows, [
        (CLASS_ORDER[index], int(counts[index])) for index in largest
    ]


def _evaluate_predictions(
    frame: pd.DataFrame,
    records: list[dict[str, Any]],
    *,
    bootstrap: bool,
) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    return _metric_records(records, bootstrap=bootstrap)


def _train_and_validate(
    frame: pd.DataFrame,
    data_dir: str,
    model_dir: Path,
    output_dir: Path,
    backend: str,
    subsample: int | None,
    feature_sets: tuple[str, ...] | None = None,
    feature_provenance: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[Any, ...]], pd.DataFrame]:
    if subsample is not None:
        frame = stratified_group_subsample(frame, subsample)
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "val"].reset_index(drop=True)
    if train.empty or validation.empty:
        raise ValueError("Both train and validation splits must contain sampled stays.")
    if set(train["subject_id"]) & set(validation["subject_id"]):
        raise ValueError("Subject overlap between train and validation splits.")
    y_train = np.asarray([CLASS_ORDER.index(value) for value in train["true_category"]])
    y_val = np.asarray([CLASS_ORDER.index(value) for value in validation["true_category"]])
    if set(np.unique(y_train)) != set(range(len(CLASS_ORDER))):
        raise ValueError("The training sample must contain all 11 classes.")

    available_feature_columns = feature_sets_for_columns(frame.columns.tolist())
    if feature_sets is None:
        feature_columns_by_set = available_feature_columns
    else:
        unknown_sets = set(feature_sets) - set(available_feature_columns)
        if unknown_sets:
            raise ValueError(f"Unknown requested feature sets: {sorted(unknown_sets)}")
        feature_columns_by_set = {
            name: columns
            for name, columns in available_feature_columns.items()
            if name in feature_sets
        }
        if not feature_columns_by_set:
            raise ValueError("At least one feature set must be selected for training.")
    records: list[dict[str, Any]] = []
    fit_rows: list[tuple[Any, ...]] = []
    bundles: dict[str, Any] = {}
    vocabulary: dict[str, int] | None = None
    model_dir.mkdir(parents=True, exist_ok=True)
    for feature_set, columns in feature_columns_by_set.items():
        for model_name in ("logistic", "gbt"):
            selected_backend = "linear" if model_name == "logistic" else backend
            preprocessor = FeaturePreprocessor(
                feature_set,
                columns,
                logistic=(model_name == "logistic"),
                backend=selected_backend,
            )
            x_train = preprocessor.fit_transform(train)
            x_val = preprocessor.transform(validation)
            model, iteration, elapsed = fit_classifier(
                model_name,
                selected_backend,
                x_train,
                y_train,
                x_val,
                y_val,
            )
            probabilities = predict_probabilities(
                model, model_name, selected_backend, x_val
            )
            record = {
                "feature_set": feature_set,
                "model": model_name,
                "probabilities": probabilities,
                "stay_ids": validation["stay_id"].to_numpy(),
                "subject_ids": validation["subject_id"].to_numpy(),
                "true_categories": validation["true_category"].to_numpy(),
                "is_symptom_code": validation["is_symptom_code"].to_numpy(dtype=np.int8),
            }
            records.append(record)
            fit_rows.append((feature_set, model_name, elapsed, iteration))
            print(
                f"FIT feature_set={feature_set} model={model_name} "
                f"fit_seconds={elapsed:.2f} best_iteration={iteration}"
            )
            key = f"{feature_set}_{model_name}"
            bundle = {
                "feature_set": feature_set,
                "model_name": model_name,
                "backend": selected_backend,
                "preprocessor": preprocessor,
                "model": model,
                "best_iteration": iteration,
                "mapping_provenance": feature_provenance,
            }
            artifact_path = model_dir / f"{key}.joblib"
            joblib.dump(bundle, artifact_path, compress=3)
            bundles[key] = str(artifact_path.name)
            if vocabulary is None and preprocessor.vectorizer is not None:
                vocabulary = preprocessor.vectorizer.vocabulary_
    if vocabulary is None:
        raise RuntimeError("TF-IDF vocabulary was not fitted on training data.")

    y_val_all = np.asarray([CLASS_ORDER.index(value) for value in validation["true_category"]])
    s3_records = [record for record in records if record["feature_set"] == "S3"]
    scored = [
        (
            compute_metrics(
                y_val_all,
                record["probabilities"],
            )["macro_f1"],
            record["model"],
        )
        for record in s3_records
    ]
    _, best_model = max(scored, key=lambda row: (row[0], row[1] == "gbt"))
    best_feature_set = "S3"
    best_record = next(
        item
        for item in records
        if item["feature_set"] == best_feature_set and item["model"] == best_model
    )
    calibrators = fit_isotonic_calibrators(y_val_all, best_record["probabilities"])
    calibrator_path = model_dir / "best_isotonic_calibrators.joblib"
    joblib.dump(calibrators, calibrator_path, compress=3)
    config = {
        "format_version": 1,
        "seed": SEED,
        "data_dir": data_dir,
        "backend": backend,
        "sample_size_requested": subsample,
        "sample_size_observed": len(frame),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "class_order": list(CLASS_ORDER),
        "feature_sets": {name: columns for name, columns in feature_columns_by_set.items()},
        "models": bundles,
        "fit_seconds": {
            f"{feature_set}_{model_name}": float(seconds)
            for feature_set, model_name, seconds, _ in fit_rows
        },
        "best_iterations": {
            f"{feature_set}_{model_name}": int(iteration)
            for feature_set, model_name, _, iteration in fit_rows
        },
        "best_feature_set": best_feature_set,
        "best_model": best_model,
        "calibrator": calibrator_path.name,
        "mapping_provenance": feature_provenance,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "frozen_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )
    (model_dir / "tfidf_vocabulary.json").write_text(
        json.dumps(
            {token: int(index) for token, index in vocabulary.items()},
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return config, records, fit_rows, frame


def _load_frozen_bundles(model_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    from agents.prediction import _register_joblib_classes

    _register_joblib_classes()
    bundles: dict[str, Any] = {}
    for key, file_name in config["models"].items():
        artifact = model_dir / file_name
        if not artifact.is_file():
            raise FileNotFoundError(f"Frozen model artifact not found: {artifact.name}")
        bundles[key] = joblib.load(artifact)
    return bundles


def _prediction_records(
    frame: pd.DataFrame, bundles: dict[str, Any]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for key, bundle in bundles.items():
        probabilities = predict_probabilities(
            bundle["model"],
            bundle["model_name"],
            bundle["backend"],
            bundle["preprocessor"].transform(frame),
        )
        feature_set = bundle["feature_set"]
        model_name = bundle["model_name"]
        records.append(
            {
                "feature_set": feature_set,
                "model": model_name,
                "probabilities": probabilities,
                "stay_ids": frame["stay_id"].to_numpy(),
                "subject_ids": frame["subject_id"].to_numpy(),
                "true_categories": frame["true_category"].to_numpy(),
                "is_symptom_code": frame["is_symptom_code"].to_numpy(dtype=np.int8),
            }
        )
    return records


def _test_explanations(
    config: dict[str, Any],
    model_dir: Path,
    test_frame: pd.DataFrame,
    best_record: dict[str, Any],
    output_dir: Path,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], str]:
    key = f"{config['best_feature_set']}_{config['best_model']}"
    bundle = joblib.load(model_dir / config["models"][key])
    preprocessor = bundle["preprocessor"]
    matrix = preprocessor.transform(test_frame)
    labels = np.asarray([CLASS_ORDER.index(value) for value in test_frame["true_category"]])
    if len(test_frame) > 5000:
        chosen = np.random.default_rng(SEED).choice(len(test_frame), 5000, replace=False)
        matrix = matrix[chosen]
        labels = labels[chosen]
    try:
        group_scores, top_features = _importance_by_shap(
            bundle["model"], preprocessor, matrix, sample_size=5000
        )
        method = "SHAP"
    except Exception as error:
        fallback_type = type(error).__name__
        group_scores, top_features = _permutation_importance(
            bundle["model"],
            bundle["model_name"],
            bundle["backend"],
            preprocessor,
            matrix,
            labels,
            sample_size=5000,
        )
        method = f"permutation importance (SHAP unavailable: {fallback_type})"
    print(f"EXPLAIN method={method}")
    group_rows = [(name, group_scores.get(name, 0.0)) for name in GROUP_NAMES]
    feature_rows = [(name, score) for name, score in top_features]
    _write_importance_figure(group_rows, output_dir / "fig7_importance_by_group.png")
    return group_rows, feature_rows, method


def _write_test_report_and_figures(
    frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    fit_rows: list[tuple[Any, ...]],
    config: dict[str, Any],
    model_dir: Path,
    output_dir: Path,
    data_dir: str,
) -> tuple[str, list[dict[str, Any]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    val_headline, val_per_class, val_confusion = _evaluate_predictions(
        frame, validation_records, bootstrap=True
    )
    test_headline, test_per_class, test_confusion = _evaluate_predictions(
        test_frame, test_records, bootstrap=True
    )
    headline = val_headline + test_headline
    per_class = val_per_class + test_per_class
    confusion_rows = val_confusion + test_confusion
    validation_best = next(
        item
        for item in validation_records
        if item["feature_set"] == config["best_feature_set"]
        and item["model"] == config["best_model"]
    )
    validation_s0 = next(
        item
        for item in validation_records
        if item["feature_set"] == "S0" and item["model"] == config["best_model"]
    )
    paired_interval = paired_cluster_bootstrap_difference(
        np.asarray([CLASS_ORDER.index(x) for x in validation_best["true_categories"]]),
        validation_s0["probabilities"],
        validation_best["probabilities"],
        validation_best["subject_ids"],
    )
    calibrator_path = model_dir / config["calibrator"]
    calibrators = joblib.load(calibrator_path)
    best_test = next(
        item
        for item in test_records
        if item["feature_set"] == config["best_feature_set"]
        and item["model"] == config["best_model"]
    )
    y_test = np.asarray([CLASS_ORDER.index(x) for x in best_test["true_categories"]])
    calibrated = apply_isotonic_calibrators(calibrators, best_test["probabilities"])
    raw_metric = compute_metrics(y_test, best_test["probabilities"])
    calibrated_metric = compute_metrics(y_test, calibrated)
    calibration_rows = [
        ("all", "uncalibrated", raw_metric["brier"], expected_calibration_error(y_test, best_test["probabilities"])),
        ("all", "isotonic", calibrated_metric["brier"], expected_calibration_error(y_test, calibrated)),
    ]
    val_y = np.asarray(
        [CLASS_ORDER.index(value) for value in validation_best["true_categories"]]
    )
    counts = np.bincount(val_y, minlength=len(CLASS_ORDER))
    largest_classes = np.argsort(counts)[::-1][:3].tolist()
    _figure_reliability(
        y_test,
        best_test["probabilities"],
        calibrated,
        largest_classes,
        output_dir / "fig6_reliability_before_after.png",
    )
    group_rows, feature_rows, method = _test_explanations(
        config, model_dir, test_frame, best_test, output_dir
    )
    report = _make_report(
        "VAL + TEST final evaluation",
        data_dir,
        len(validation_records[0]["stay_ids"]) + len(test_frame),
        headline,
        per_class,
        confusion_rows,
        fit_rows,
        paired_interval,
        config["best_feature_set"],
        config["best_model"],
        config["backend"],
        calibration_rows,
        group_rows,
        feature_rows,
    )
    report += "\n## Explainability method\n\n" + _markdown_table(
        ("Method",), [(method,)]
    ) + "\n"
    _plot_validation_figures(
        frame,
        val_headline,
        validation_records,
        config["best_feature_set"],
        config["best_model"],
        output_dir,
    )
    combined = pd.concat([frame, test_frame], ignore_index=True)
    _figure_class_distribution(combined, output_dir / "fig1_class_distribution.png")
    _figure_cohort_flow(combined, output_dir / "fig9_cohort_flow.png")
    _figure_confusion(
        best_test,
        output_dir / "fig4_confusion_matrix_best.png",
        f"TEST confusion matrix ({config['best_feature_set']}, {config['best_model']})",
    )
    _figure_class_f1(
        test_records,
        config["best_model"],
        output_dir / "fig5_per_class_f1_s0_vs_s3.png",
    )
    _figure_subset(
        test_headline,
        config["best_feature_set"],
        config["best_model"],
        output_dir / "fig8_nonsymptom_subset_vs_all.png",
    )
    _write_importance_figure(group_rows, output_dir / "fig7_importance_by_group.png")
    # Restore TEST-only reliability after validation figures create a deferred panel.
    _figure_reliability(
        y_test,
        best_test["probabilities"],
        calibrated,
        largest_classes,
        output_dir / "fig6_reliability_before_after.png",
    )
    return report, headline, per_class, confusion_rows


def _choose_backend() -> str:
    try:
        import lightgbm  # noqa: F401

        return "lightgbm"
    except (ImportError, OSError):
        try:
            import xgboost  # noqa: F401

            return "xgboost"
        except (ImportError, OSError):
            from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401

            return "sklearn-hist"


def run_label_shuffle(
    processed_dir: Path,
    data_dir: str,
    subsample: int,
) -> Path:
    frame = _read_model_frame(processed_dir, ("train", "val"))
    frame = stratified_group_subsample(frame, subsample)
    assert_subject_split_integrity(frame)
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "val"].reset_index(drop=True)
    if train.empty or validation.empty:
        raise ValueError("Both train and validation splits must contain sampled stays.")
    if set(train["subject_id"]) & set(validation["subject_id"]):
        raise ValueError("Subject overlap between train and validation splits.")

    shuffled = permute_labels_within_splits(frame, seed=SEED)
    shuffled_train = shuffled[shuffled["split"] == "train"].reset_index(drop=True)
    shuffled_validation = shuffled[shuffled["split"] == "val"].reset_index(drop=True)
    y_train = np.asarray(
        [CLASS_ORDER.index(value) for value in shuffled_train["true_category"]]
    )
    y_validation = np.asarray(
        [CLASS_ORDER.index(value) for value in shuffled_validation["true_category"]]
    )
    if set(np.unique(y_train)) != set(range(len(CLASS_ORDER))):
        raise ValueError("The shuffled training sample must contain all 11 classes.")

    backend = _choose_backend()
    feature_columns_by_set = feature_sets_for_columns(frame.columns.tolist())
    metric_rows: list[tuple[Any, ...]] = []
    fit_seconds: dict[str, float] = {}
    for feature_set in ("S0", "S3"):
        columns = feature_columns_by_set[feature_set]
        for model_name in ("logistic", "gbt"):
            selected_backend = "linear" if model_name == "logistic" else backend
            preprocessor = FeaturePreprocessor(
                feature_set,
                columns,
                logistic=(model_name == "logistic"),
                backend=selected_backend,
            )
            x_train = preprocessor.fit_transform(train)
            x_validation = preprocessor.transform(validation)
            model, iteration, elapsed = fit_classifier(
                model_name,
                selected_backend,
                x_train,
                y_train,
                x_validation,
                y_validation,
            )
            probabilities = predict_probabilities(
                model,
                model_name,
                selected_backend,
                x_validation,
            )
            metrics = compute_metrics(y_validation, probabilities)
            metric_rows.append(
                (
                    feature_set,
                    model_name,
                    metrics["macro_f1"],
                    metrics["top1_accuracy"],
                    metrics["top3_accuracy"],
                )
            )
            fit_seconds[f"{feature_set}_{model_name}"] = elapsed
            print(
                f"LABEL_SHUFFLE_FIT feature_set={feature_set} model={model_name} "
                f"fit_seconds={elapsed:.2f} best_iteration={iteration}"
            )

    report_lines = [
        "# Label-shuffle sanity check",
        "",
        "Synthetic-label sanity check only; labels were independently permuted with seed 42 within TRAIN and VAL after subject-group subsampling. TEST was not read. No real bundles, predictions, or model report were written or replaced.",
        "",
        f"Dataset: `{data_dir}`. Requested subject-group subsample: {subsample}; observed stays: {len(frame)} (TRAIN {len(train)}, VAL {len(validation)}).",
        "",
        f"Gradient-boosting backend: `{backend}`.",
        "",
        "| Feature set | Model | Validation macro-F1 | Validation top-1 accuracy | Validation top-3 accuracy |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    report_lines.extend(
        "| "
        + " | ".join(
            (
                str(feature_set),
                str(model_name),
                f"{macro_f1:.4f}",
                f"{top1:.4f}",
                f"{top3:.4f}",
            )
        )
        + " |"
        for feature_set, model_name, macro_f1, top1, top3 in metric_rows
    )
    report_lines.extend(
        [
            "",
            "Fit wall-clock seconds:",
            "",
            _markdown_table(
                ("Fit", "Seconds"),
                [(name, seconds) for name, seconds in fit_seconds.items()],
            ),
            "",
        ]
    )
    output_path = ROOT / "outputs" / "label_shuffle_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"ANALYZED_STAYS={len(frame)}")
    print(f"WROTE_LABEL_SHUFFLE_REPORT={output_path.relative_to(ROOT)}")
    return output_path


def run_validation(
    processed_dir: Path,
    data_dir: str,
    subsample: int | None,
) -> Path:
    frame = _read_model_frame(processed_dir, ("train", "val"))
    model_dir = ROOT / "models" / data_dir
    output_dir = ROOT / "outputs" / "figures"
    backend = _choose_backend()
    print(f"BOOSTING_BACKEND={backend}")
    config, records, fit_rows, sampled_frame = _train_and_validate(
        frame,
        data_dir,
        model_dir,
        output_dir,
        backend,
        subsample,
    )
    _save_predictions(
        records,
        sampled_frame[sampled_frame["split"] == "val"].reset_index(drop=True),
        processed_dir / "predictions_val.parquet",
    )
    validation = sampled_frame[sampled_frame["split"] == "val"].reset_index(drop=True)
    headline, per_class, confusion_rows = _evaluate_predictions(
        validation, records, bootstrap=True
    )
    selected_record = next(
        item
        for item in records
        if item["feature_set"] == config["best_feature_set"]
        and item["model"] == config["best_model"]
    )
    matching_s0 = next(
        item
        for item in records
        if item["feature_set"] == "S0" and item["model"] == config["best_model"]
    )
    paired_ci = paired_cluster_bootstrap_difference(
        np.asarray([CLASS_ORDER.index(value) for value in selected_record["true_categories"]]),
        matching_s0["probabilities"],
        selected_record["probabilities"],
        selected_record["subject_ids"],
    )
    report = _make_report(
        "VAL only",
        data_dir,
        len(sampled_frame),
        headline,
        per_class,
        confusion_rows,
        fit_rows,
        paired_ci,
        config["best_feature_set"],
        config["best_model"],
        backend,
    )
    _plot_validation_figures(
        sampled_frame,
        headline,
        records,
        config["best_feature_set"],
        config["best_model"],
        output_dir,
    )
    output_path = ROOT / "outputs" / "model_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"ANALYZED_STAYS={len(sampled_frame)}")
    print(f"WROTE_REPORT={output_path.relative_to(ROOT)}")
    return output_path


def run_final(processed_dir: Path, data_dir: str, force: bool) -> Path:
    model_dir = ROOT / "models" / data_dir
    config_path = model_dir / "frozen_config.json"
    if not config_path.is_file():
        raise FileNotFoundError("Run VAL training first to create the frozen config.")
    marker = model_dir / "test_evaluation_complete.json"
    if marker.exists() and not force:
        raise RuntimeError("TEST evaluation already ran; use --force to run it again.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("data_dir") != data_dir or config.get("class_order") != list(CLASS_ORDER):
        raise ValueError("Frozen configuration does not match the requested dataset/classes.")
    if config.get("seed") != SEED:
        raise ValueError("Frozen configuration seed is not 42.")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"status": "in_progress", "seed": SEED}, indent=2), encoding="utf-8"
    )
    try:
        bundles = _load_frozen_bundles(model_dir, config)
        frame = _read_model_frame(processed_dir, ("train", "val"))
        validation_predictions_path = processed_dir / "predictions_val.parquet"
        if not validation_predictions_path.is_file():
            raise FileNotFoundError("Saved VAL predictions are required for --final.")
        _, validation_records = _records_from_prediction_file(validation_predictions_path)
        test_frame = _read_model_frame(processed_dir, ("test",))
        test_records = _prediction_records(test_frame, bundles)
        _save_predictions(
            test_records,
            test_frame.reset_index(drop=True),
            processed_dir / "predictions_test.parquet",
        )
        fit_rows = [
            (
                key.rsplit("_", 1)[0],
                key.rsplit("_", 1)[1],
                seconds,
                config["best_iterations"].get(key, 0),
            )
            for key, seconds in config["fit_seconds"].items()
        ]
        report, _, _, _ = _write_test_report_and_figures(
            frame,
            test_frame,
            validation_records,
            test_records,
            fit_rows,
            config,
            model_dir,
            ROOT / "outputs" / "figures",
            data_dir,
        )
        output_path = ROOT / "outputs" / "model_report.md"
        output_path.write_text(report, encoding="utf-8")
        marker.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "seed": SEED,
                    "test_rows": len(test_frame),
                    "prediction_file": "predictions_test.parquet",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        marker.write_text(
            json.dumps({"status": "failed_or_incomplete", "seed": SEED}, indent=2),
            encoding="utf-8",
        )
        raise
    print(f"TEST_EVALUATION_COMPLETE={marker.name}")
    print(f"WROTE_REPORT={output_path.relative_to(ROOT)}")
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        choices=("demo", "full"),
        default="demo",
        help="Processed data subdirectory (default: demo)",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=None,
        help="Stratified subject-group subsample size; default uses all train/val rows",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Load frozen VAL artifacts and evaluate TEST exactly once",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow TEST evaluation when a completion marker already exists",
    )
    parser.add_argument(
        "--shuffle-labels",
        action="store_true",
        help="Run the isolated TRAIN/VAL label-shuffle sanity check for S0 and S3",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.subsample is not None and args.subsample <= 0:
        raise ValueError("--subsample must be a positive integer.")
    processed_dir = ROOT / "data" / "processed" / args.data_dir
    if args.shuffle_labels:
        if args.final:
            raise ValueError("--shuffle-labels cannot be combined with --final.")
        if args.force:
            raise ValueError("--force is not valid with --shuffle-labels.")
        if args.subsample is None:
            raise ValueError("--shuffle-labels requires --subsample.")
        _read_model_frame.allow_test = False
        run_label_shuffle(processed_dir, args.data_dir, args.subsample)
        return
    if args.final:
        if args.subsample is not None:
            raise ValueError("--final uses the frozen configuration; do not pass --subsample.")
        _read_model_frame.allow_test = True
        run_final(processed_dir, args.data_dir, args.force)
    else:
        if args.force:
            raise ValueError("--force is meaningful only with --final.")
        _read_model_frame.allow_test = False
        run_validation(processed_dir, args.data_dir, args.subsample)


if __name__ == "__main__":
    main()
