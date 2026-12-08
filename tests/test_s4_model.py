"""Focused tests for S4 model manifests, preprocessing, and bundle compatibility."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from agents import prediction as agent_prediction  # noqa: E402

SPEC = importlib.util.spec_from_file_location("s4_model_training", SRC / "09_s4_model.py")
assert SPEC is not None and SPEC.loader is not None
s4_model = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s4_model)
models = s4_model.models


class InvalidProbabilityModel:
    def predict_proba(self, matrix: object) -> np.ndarray:
        return np.ones((1, 10), dtype=np.float64) / 10


def small_preprocessor_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "lab_troponin_i_first": [np.nan] * 22,
            "gender": ["F", "M"] * 11,
            "chiefcomplaint_clean": ["synthetic common token"] * 22,
        }
    )
    validation = pd.DataFrame(
        {
            "lab_troponin_i_first": [np.nan, 0.4],
            "gender": ["X", "F"],
            "chiefcomplaint_clean": [
                "validation-only vocabulary",
                "synthetic common token",
            ],
        }
    )
    return train, validation


def test_frozen_s3_manifest_and_s4_feature_selection() -> None:
    s3 = models.FEATURE_SETS["S3"]
    lab_columns = [
        f"lab_{test}_{suffix}"
        for test in (
            "hemoglobin",
            "hematocrit",
            "wbc",
            "platelets",
            "sodium",
            "potassium",
            "chloride",
            "bicarbonate",
            "bun",
            "creatinine",
            "glucose",
            "lactate",
            "troponin_i",
            "troponin_t",
        )
        for suffix in ("first", "present")
    ] + ["lab_any_present", "lab_tests_available"]
    columns = s3 + ["age_at_intime_missing", "pain_non_numeric"] + lab_columns
    selected = s4_model.feature_selections(columns, s3)
    assert len(selected["S3"]) == 126
    assert len(selected["S4-Availability"]) == 142
    assert len(selected["S4"]) == 156
    assert selected["S3"] == s3
    assert "age_at_intime_missing" not in selected["S4"]
    assert "pain_non_numeric" not in selected["S4"]
    assert all(not column.endswith("_first") for column in selected["S4-Availability"] if column.startswith("lab_"))


def test_train_only_preprocessing_keeps_all_missing_numeric_column() -> None:
    train, validation = small_preprocessor_data()
    preprocessor = models.FeaturePreprocessor(
        "S4",
        ["lab_troponin_i_first", "gender", "chiefcomplaint_clean"],
        logistic=True,
        backend="linear",
    )
    train_matrix = preprocessor.fit_transform(train)
    train_vocabulary = dict(preprocessor.vectorizer.vocabulary_)
    validation_matrix = preprocessor.transform(validation)
    assert "validation-only" not in preprocessor.vectorizer.vocabulary_
    assert preprocessor.vectorizer.vocabulary_ == train_vocabulary
    assert preprocessor.numeric_imputer.indicator_.features_.tolist() == [0]
    assert "numeric__lab_troponin_i_first" in preprocessor.feature_names
    assert "numeric__lab_troponin_i_first__imputed_missing" in preprocessor.feature_names
    assert train_matrix.shape[1] == len(preprocessor.feature_names)
    assert validation_matrix.shape[1] == len(preprocessor.feature_names)
    s4_model.validate_matrix_alignment(preprocessor, train_matrix)
    s4_model.validate_matrix_alignment(preprocessor, validation_matrix)


def test_subgroup_macro_f1_uses_fixed_eleven_class_order() -> None:
    y = np.asarray([0, 0, 1], dtype=np.int64)
    probabilities = np.zeros((3, len(models.CLASS_ORDER)), dtype=np.float64)
    probabilities[:, 0] = 0.8
    probabilities[:, 1] = 0.2
    result = s4_model.fixed_class_metrics(y, probabilities)
    assert len(result["f1"]) == len(models.CLASS_ORDER) == 11
    assert result["macro_f1"] == pytest.approx(float(np.mean(result["f1"])))
    assert result["macro_f1"] < 1 / 2
    assert result["weighted_f1"] == pytest.approx(
        float(np.average(result["f1"], weights=result["support"]))
    )


def test_metric_calculation_normalizes_probability_rows() -> None:
    y = np.asarray([0, 1], dtype=np.int64)
    probabilities = np.zeros((2, len(models.CLASS_ORDER)), dtype=np.float64)
    probabilities[0, :2] = [0.72, 0.18]
    probabilities[1, :2] = [0.18, 0.72]
    result = s4_model.fixed_class_metrics(y, probabilities)
    normalized = probabilities / probabilities.sum(axis=1, keepdims=True)
    expected_log_loss = models.log_loss(
        y, normalized, labels=np.arange(len(models.CLASS_ORDER))
    )
    assert result["log_loss"] == pytest.approx(expected_log_loss)


def test_prediction_dimension_must_match_frozen_class_order() -> None:
    with pytest.raises(ValueError, match="all 11 classes"):
        models.predict_probabilities(
            InvalidProbabilityModel(), "logistic", "linear", np.zeros((1, 2))
        )


def test_legacy_main_class_and_stable_bundle_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent_prediction._register_joblib_classes()
    feature_preprocessor = agent_prediction.FeaturePreprocessor
    train, validation = small_preprocessor_data()
    preprocessor = feature_preprocessor(
        "S4",
        ["lab_troponin_i_first", "gender", "chiefcomplaint_clean"],
        logistic=True,
        backend="linear",
    )
    x_train = preprocessor.fit_transform(train)
    x_validation = preprocessor.transform(validation)
    target = np.tile(np.arange(len(models.CLASS_ORDER)), 2)
    classifier = DummyClassifier(strategy="prior")
    classifier.fit(x_train, target)
    prediction_before = models.predict_probabilities(
        classifier, "logistic", "linear", x_validation
    )
    original_module = feature_preprocessor.__module__
    main_module = sys.modules["__main__"]
    previous_main_class = getattr(main_module, "FeaturePreprocessor", None)
    legacy_path = tmp_path / "legacy.joblib"
    stable_path = tmp_path / "stable.joblib"
    try:
        setattr(main_module, "FeaturePreprocessor", feature_preprocessor)
        feature_preprocessor.__module__ = "__main__"
        joblib.dump({"preprocessor": preprocessor, "model": classifier}, legacy_path)
    finally:
        feature_preprocessor.__module__ = original_module
        if previous_main_class is None:
            delattr(main_module, "FeaturePreprocessor")
        else:
            setattr(main_module, "FeaturePreprocessor", previous_main_class)

    agent_prediction._register_joblib_classes()
    legacy = joblib.load(legacy_path)
    assert isinstance(legacy["preprocessor"], feature_preprocessor)
    assert legacy["preprocessor"].feature_columns == preprocessor.feature_columns
    assert np.array_equal(
        legacy["preprocessor"].numeric_imputer.statistics_,
        preprocessor.numeric_imputer.statistics_,
        equal_nan=True,
    )
    legacy_prediction = models.predict_probabilities(
        legacy["model"],
        "logistic",
        "linear",
        legacy["preprocessor"].transform(validation),
    )
    np.testing.assert_allclose(legacy_prediction, prediction_before, atol=1e-12, rtol=0)

    assert feature_preprocessor.__module__ == "agents.prediction"
    joblib.dump({"preprocessor": preprocessor, "model": classifier}, stable_path)
    agent_prediction._register_joblib_classes()
    stable = joblib.load(stable_path)
    stable_prediction = models.predict_probabilities(
        stable["model"],
        "logistic",
        "linear",
        stable["preprocessor"].transform(validation),
    )
    np.testing.assert_allclose(stable_prediction, prediction_before, atol=1e-12, rtol=0)


def test_existing_test_split_safeguard_remains_active() -> None:
    models._read_model_frame.allow_test = False
    with pytest.raises(RuntimeError, match="TEST rows are available only"):
        models._read_model_frame(ROOT / "missing-processed-dir", ("test",))
