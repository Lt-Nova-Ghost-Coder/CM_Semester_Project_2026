#!/usr/bin/env python3
"""Train and validate S4 and its availability-only ablation on FULL TRAIN/VAL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agents import prediction as agent_prediction
from agents.artifacts import mapping_provenance, model_dir_for, processed_dir_for
from agents.icd_classification import RULE_VERSION, rule_checksum

agent_prediction._register_joblib_classes()
models = sys.modules.get("model_training_artifacts")
if models is None:
    raise ImportError("Unable to register the original model training module.")


MODEL_OUTPUT_DIR = model_dir_for("full") / "s4"
REPORT_PATH = ROOT / "outputs" / "feature_leakage_correction_v2" / "s4_model_report.md"
AVAILABILITY_ONLY_COLUMNS = {"lab_any_present", "lab_tests_available"}
SUMMARY_METRICS = (
    "accuracy",
    "top1_accuracy",
    "top3_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
    "macro_auroc",
    "macro_auprc",
    "log_loss",
    "brier",
    "ece",
)


def feature_selections(
    columns: list[str], frozen_s3_columns: list[str]
) -> dict[str, list[str]]:
    available = set(columns)
    if len(frozen_s3_columns) != 126 or len(set(frozen_s3_columns)) != 126:
        raise ValueError("Frozen S3 manifest must contain 126 unique input columns.")
    if not set(frozen_s3_columns).issubset(available):
        raise ValueError("The frozen S3 feature manifest is not available in the frame.")
    lab_columns = sorted(column for column in available if column.startswith("lab_"))
    if len(lab_columns) != 30:
        raise ValueError(f"Expected 30 S4 lab features, found {len(lab_columns)}.")
    if {"age_at_intime_missing", "pain_non_numeric"} & set(frozen_s3_columns):
        raise ValueError("The two excluded S3 artifact columns must remain excluded.")
    s4_columns = frozen_s3_columns + lab_columns
    availability_columns = [
        column
        for column in lab_columns
        if column.endswith("_present") or column in AVAILABILITY_ONLY_COLUMNS
    ]
    if len(availability_columns) != 16:
        raise ValueError(
            f"Expected 16 lab availability features, found {len(availability_columns)}."
        )
    selections = {
        "S3": frozen_s3_columns.copy(),
        "S4-Availability": frozen_s3_columns + availability_columns,
        "S4": s4_columns,
    }
    if {key: len(value) for key, value in selections.items()} != {
        "S3": 126,
        "S4-Availability": 142,
        "S4": 156,
    }:
        raise ValueError("S3/S4 model input counts do not match the frozen definitions.")
    forbidden = set(models.FORBIDDEN_FEATURES)
    for feature_set, selected in selections.items():
        if forbidden.intersection(selected):
            raise ValueError(f"{feature_set} contains forbidden model inputs.")
    return selections


def fixed_class_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    class_count = len(models.CLASS_ORDER)
    if probabilities.shape != (len(y_true), class_count):
        raise ValueError("Prediction probabilities do not align with the fixed class order.")
    if not len(y_true):
        raise ValueError("Cannot evaluate an empty validation subgroup.")
    if np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("Prediction probabilities must be finite and non-negative.")
    row_sums = probabilities.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("Prediction probability rows must have positive sums.")
    probabilities = probabilities / row_sums
    labels = np.arange(class_count)
    predicted = np.argmax(probabilities, axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        predicted,
        labels=labels,
        zero_division=0,
    )
    top_order = np.argsort(probabilities, axis=1)[:, ::-1]
    auroc = []
    auprc = []
    for index in labels:
        binary = (y_true == index).astype(np.uint8)
        if binary.min() == binary.max():
            auroc.append(float("nan"))
            auprc.append(float("nan"))
        else:
            auroc.append(
                float(models.roc_auc_score(binary, probabilities[:, index]))
            )
            auprc.append(
                float(models.average_precision_score(binary, probabilities[:, index]))
            )
    finite_auroc = [value for value in auroc if np.isfinite(value)]
    finite_auprc = [value for value in auprc if np.isfinite(value)]
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(predicted == y_true)),
        "top1_accuracy": float(np.mean(predicted == y_true)),
        "top3_accuracy": float(
            np.mean(np.any(top_order[:, :3] == y_true[:, None], axis=1))
        ),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_auroc": float(np.mean(finite_auroc)) if finite_auroc else float("nan"),
        "macro_auprc": float(np.mean(finite_auprc)) if finite_auprc else float("nan"),
        "log_loss": float(models.log_loss(y_true, probabilities, labels=labels)),
        "brier": float(
            np.mean(
                np.sum(
                    (
                        probabilities
                        - np.eye(class_count, dtype=np.float64)[y_true]
                    )
                    ** 2,
                    axis=1,
                )
            )
        ),
        "ece": float(models.expected_calibration_error(y_true, probabilities)),
        "precision": precision.astype(float),
        "recall": recall.astype(float),
        "f1": f1.astype(float),
        "support": support.astype(int),
        "auroc": np.asarray(auroc, dtype=float),
        "auprc": np.asarray(auprc, dtype=float),
        "confusion": confusion_matrix(
            y_true, predicted, labels=labels, normalize="true"
        ),
        "confusion_counts": confusion_matrix(
            y_true, predicted, labels=labels
        ).astype(int),
    }


def validate_matrix_alignment(
    preprocessor: Any,
    matrix: Any,
    model: Any | None = None,
) -> None:
    if len(preprocessor.feature_names) != matrix.shape[1]:
        raise ValueError("Transformed feature manifest does not align with matrix columns.")
    if len(set(preprocessor.feature_names)) != len(preprocessor.feature_names):
        raise ValueError("Transformed feature manifest contains duplicate names.")
    if model is not None and int(model.num_feature()) != len(preprocessor.feature_names):
        raise ValueError("LightGBM feature count does not align with transformed manifest.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _numeric_summary(preprocessor: Any, train: pd.DataFrame) -> dict[str, list[str]]:
    numeric = models._as_numeric(train, preprocessor.numeric_columns)
    all_missing = [
        column
        for column, values in zip(preprocessor.numeric_columns, numeric.T)
        if np.isnan(values).all()
    ]
    constant = [
        column
        for column, values in zip(preprocessor.numeric_columns, numeric.T)
        if np.isfinite(values).any()
        and np.unique(values[np.isfinite(values)]).size == 1
    ]
    return {"all_missing_train_numeric": all_missing, "constant_train_numeric": constant}


def _load_saved_s3(
    processed_dir: Path,
    model_dir: Path,
    expected_train: int,
    expected_val: int,
    validate_reference_report: bool = True,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    str,
    float,
]:
    agent_prediction._load_artifacts.cache_clear()
    artifacts = agent_prediction._load_artifacts("full")
    config = artifacts["config"]
    bundle = artifacts["bundle"]
    if config.get("data_dir") != "full" or config.get("seed") != models.SEED:
        raise ValueError("Saved S3 configuration does not match FULL seed-42 training.")
    if config.get("class_order") != list(models.CLASS_ORDER):
        raise ValueError("Saved S3 class order differs from the frozen class order.")
    if config.get("backend") != "lightgbm":
        raise ValueError("Saved S3 backend is not LightGBM.")
    if bundle.get("feature_set") != "S3" or bundle.get("model_name") != "gbt":
        raise ValueError("Saved comparison artifact is not the S3 GBT model.")
    if bundle.get("backend") != "lightgbm":
        raise ValueError("Saved S3 GBT bundle does not use LightGBM.")
    s3_columns = config.get("feature_sets", {}).get("S3", [])
    if s3_columns != models.FEATURE_SETS["S3"] or len(s3_columns) != 126:
        raise ValueError("Saved S3 manifest differs from the original ordered 126 columns.")
    preprocessor = bundle["preprocessor"]
    if preprocessor.feature_columns != s3_columns:
        raise ValueError("Saved fitted S3 preprocessor does not match its frozen manifest.")
    if preprocessor.vectorizer is None or preprocessor.numeric_columns is None:
        raise ValueError("Saved S3 fitted preprocessor is incomplete.")

    frozen_path = model_dir / config["models"]["S3_gbt"]
    original_hash = _sha256(frozen_path)
    models._read_model_frame.allow_test = False
    frame = models._read_model_frame(processed_dir, ("train", "val"))
    train = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    validation = frame.loc[frame["split"] == "val"].reset_index(drop=True)
    if len(train) != expected_train or len(validation) != expected_val:
        raise ValueError("FULL TRAIN/VAL row counts differ from the approved cohort sizes.")
    if set(train["subject_id"]) & set(validation["subject_id"]):
        raise ValueError("Patient-level split overlap was found between TRAIN and VAL.")
    if set(train["true_category"].unique()) != set(models.CLASS_ORDER):
        raise ValueError("TRAIN does not contain the complete frozen diagnosis class set.")
    if set(validation["true_category"].unique()) != set(models.CLASS_ORDER):
        raise ValueError("VAL does not contain the complete frozen diagnosis class set.")

    val_y = np.asarray(
        [models.CLASS_ORDER.index(value) for value in validation["true_category"]],
        dtype=np.int64,
    )
    val_matrix = preprocessor.transform(validation)
    validate_matrix_alignment(preprocessor, val_matrix, bundle["model"])
    s3_probabilities = models.predict_probabilities(
        bundle["model"], bundle["model_name"], bundle["backend"], val_matrix
    )

    prediction_path = processed_dir / "predictions_val.parquet"
    if not prediction_path.is_file():
        raise FileNotFoundError("Existing VAL predictions are required for S3 reproduction.")
    saved_predictions = pd.read_parquet(prediction_path)
    saved_s3 = saved_predictions.loc[
        (saved_predictions["feature_set"] == "S3")
        & (saved_predictions["model"] == "gbt")
    ].sort_values("stay_id")
    validation = validation.sort_values("stay_id").reset_index(drop=True)
    if len(saved_s3) != len(validation) or not np.array_equal(
        saved_s3["stay_id"].to_numpy(), validation["stay_id"].to_numpy()
    ):
        raise ValueError("Saved S3 VAL predictions do not match the complete VAL cohort.")
    probability_columns = [f"prob_{name}" for name in models.CLASS_ORDER]
    saved_probabilities = saved_s3[probability_columns].to_numpy(dtype=np.float64)
    max_prediction_delta = float(
        np.max(np.abs(saved_probabilities - s3_probabilities))
    )
    if max_prediction_delta > 1e-6:
        raise RuntimeError(
            "Recovered S3 model predictions differ from saved VAL predictions; "
            "stop before fitting S4."
        )

    s3_metrics = fixed_class_metrics(val_y, s3_probabilities)
    if validate_reference_report:
        report_path = ROOT / "outputs" / "model_report.md"
        report_lines = report_path.read_text(encoding="utf-8").splitlines()
        report_row = next(
            (line for line in report_lines if line.startswith("| S3 | gbt | all |")),
            None,
        )
        if report_row is None:
            raise ValueError("Existing model_report.md has no S3 GBT VAL aggregate row.")
        fields = [field.strip() for field in report_row.strip("|").split("|")]
        report_metrics = {
            "macro_f1": float(fields[4]),
            "accuracy": float(fields[7]),
            "top1_accuracy": float(fields[8]),
            "top3_accuracy": float(fields[9]),
        }
        if any(
            abs(report_metrics[name] - float(s3_metrics[name])) > 0.000051
            for name in report_metrics
        ):
            raise RuntimeError(
                "Recovered S3 model does not reproduce the frozen report metrics; "
                "stop before fitting S4."
            )
    if _sha256(frozen_path) != original_hash:
        raise RuntimeError("The original S3 model artifact changed during validation.")
    return (
        config,
        bundle,
        train,
        validation,
        s3_probabilities,
        original_hash,
        max_prediction_delta,
    )


def _fit_new_bundle(
    feature_set: str,
    feature_columns: list[str],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    preprocessor = models.FeaturePreprocessor(
        feature_set,
        feature_columns,
        logistic=False,
        backend="lightgbm",
        seed=models.SEED,
    )
    preprocess_started = time.perf_counter()
    x_train = preprocessor.fit_transform(train)
    x_val = preprocessor.transform(validation)
    preprocess_seconds = time.perf_counter() - preprocess_started
    validate_matrix_alignment(preprocessor, x_train)
    validate_matrix_alignment(preprocessor, x_val)
    if preprocessor.vectorizer is None:
        raise RuntimeError("Expected the TRAIN-fitted complaint vectorizer.")
    model, iteration, fit_seconds = models.fit_classifier(
        "gbt",
        "lightgbm",
        x_train,
        y_train,
        x_val,
        y_val,
    )
    validate_matrix_alignment(preprocessor, x_train, model)
    probabilities = models.predict_probabilities(model, "gbt", "lightgbm", x_val)
    metrics = fixed_class_metrics(y_val, probabilities)
    return {
        "feature_set": feature_set,
        "model_name": "gbt",
        "backend": "lightgbm",
        "preprocessor": preprocessor,
        "model": model,
        "best_iteration": int(iteration),
        "transformed_count": len(preprocessor.feature_names),
        "probabilities": probabilities,
        "metrics": metrics,
        "fit_seconds": float(fit_seconds),
        "preprocess_seconds": float(preprocess_seconds),
        "total_seconds": float(time.perf_counter() - started),
        "matrix_train": x_train,
        "matrix_val": x_val,
        "train_numeric_summary": _numeric_summary(preprocessor, train),
    }


def _atomic_joblib_dump(bundle: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        joblib.dump(bundle, temporary, compress=3)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _save_and_reload(record: dict[str, Any], path: Path, columns: list[str]) -> None:
    if record["preprocessor"].__class__.__module__ != "agents.prediction":
        raise RuntimeError(
            "FeaturePreprocessor is not registered under its stable module path."
        )
    bundle = {
        "feature_set": record["feature_set"],
        "model_name": record["model_name"],
        "backend": record["backend"],
        "preprocessor": record["preprocessor"],
        "model": record["model"],
        "best_iteration": record["best_iteration"],
        "class_order": list(models.CLASS_ORDER),
        "input_feature_columns": columns,
        "seed": models.SEED,
        "mapping_provenance": record["mapping_provenance"],
    }
    _atomic_joblib_dump(bundle, path)
    agent_prediction._register_joblib_classes()
    loaded = joblib.load(path)
    if loaded["preprocessor"].feature_columns != columns:
        raise ValueError("Reloaded preprocessor feature manifest is misaligned.")
    validate_matrix_alignment(
        loaded["preprocessor"], record["matrix_val"], loaded["model"]
    )
    loaded_probabilities = models.predict_probabilities(
        loaded["model"],
        loaded["model_name"],
        loaded["backend"],
        loaded["preprocessor"].transform(
            # The fitted input frame is retained only in this process.
            record["validation_frame"]
        ),
    )
    if not np.allclose(
        loaded_probabilities, record["probabilities"], atol=1e-12, rtol=0
    ):
        raise RuntimeError("Reloaded bundle changed validation predictions.")
    record["serialization_prediction_delta"] = float(
        np.max(np.abs(loaded_probabilities - record["probabilities"]))
    )


def _plain_metric_dict(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: float(metrics[key])
        for key in SUMMARY_METRICS
        if key in metrics and np.isfinite(metrics[key])
    }


def _evaluation_rows(
    y_val: np.ndarray,
    probability_by_model: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary = []
    per_class = []
    for model_name, probabilities in probability_by_model.items():
        metrics = fixed_class_metrics(y_val, probabilities)
        summary.append(
            {
                "model": model_name,
                "n": int(metrics["n"]),
                **_plain_metric_dict(metrics),
            }
        )
        for index, category in enumerate(models.CLASS_ORDER):
            per_class.append(
                {
                    "model": model_name,
                    "class": category,
                    "support": int(metrics["support"][index]),
                    "precision": float(metrics["precision"][index]),
                    "recall": float(metrics["recall"][index]),
                    "f1": float(metrics["f1"][index]),
                }
            )
    return summary, per_class


def _subgroup_rows(
    y_val: np.ndarray,
    lab_any_present: np.ndarray,
    probabilities: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    differences = []
    for subgroup, mask in (
        ("at least one usable lab", lab_any_present == 1),
        ("no usable labs", lab_any_present == 0),
    ):
        if not mask.any():
            raise ValueError(f"VAL subgroup is empty: {subgroup}")
        subgroup_metrics: dict[str, dict[str, Any]] = {}
        for model_name in ("S3", "S4-Availability", "S4"):
            metrics = fixed_class_metrics(y_val[mask], probabilities[model_name][mask])
            subgroup_metrics[model_name] = metrics
            rows.append(
                {
                    "subgroup": subgroup,
                    "model": model_name,
                    "n": int(mask.sum()),
                    "top1_accuracy": float(metrics["top1_accuracy"]),
                    "top3_accuracy": float(metrics["top3_accuracy"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "weighted_f1": float(metrics["weighted_f1"]),
                }
            )
        for metric in ("top1_accuracy", "top3_accuracy", "macro_f1", "weighted_f1"):
            differences.append(
                {
                    "subgroup": subgroup,
                    "metric": metric,
                    "s4_minus_s3": float(
                        subgroup_metrics["S4"][metric]
                        - subgroup_metrics["S3"][metric]
                    ),
                    "availability_minus_s3": float(
                        subgroup_metrics["S4-Availability"][metric]
                        - subgroup_metrics["S3"][metric]
                    ),
                }
            )
    return rows, differences


def _importance_results(record: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    names = record["preprocessor"].feature_names
    gain = np.asarray(
        record["model"].feature_importance(importance_type="gain"), dtype=np.float64
    )
    if gain.shape != (len(names),) or not np.all(np.isfinite(gain)):
        raise ValueError("LightGBM gain importance does not align with transformed features.")
    total_gain = float(gain.sum())
    ordered = np.argsort(gain)[::-1]
    all_rows = [
        {
            "rank": rank,
            "feature": names[index],
            "gain": float(gain[index]),
            "gain_share": float(gain[index] / total_gain) if total_gain else 0.0,
        }
        for rank, index in enumerate(ordered, start=1)
    ]
    lab_rows = [row for row in all_rows if row["feature"].startswith("numeric__lab_")]
    numerical = [
        row for row in lab_rows
        if row["feature"].endswith("_first")
    ]
    availability = [
        row for row in lab_rows
        if row["feature"].endswith("_present")
        or row["feature"].endswith("lab_any_present")
        or row["feature"].endswith("lab_tests_available")
    ]
    categories = {
        "total_gain": total_gain,
        "laboratory_numerical_gain": float(sum(row["gain"] for row in numerical)),
        "laboratory_numerical_gain_share": (
            float(sum(row["gain"] for row in numerical) / total_gain)
            if total_gain
            else 0.0
        ),
        "laboratory_availability_gain": float(
            sum(row["gain"] for row in availability)
        ),
        "laboratory_availability_gain_share": (
            float(sum(row["gain"] for row in availability) / total_gain)
            if total_gain
            else 0.0
        ),
    }
    return all_rows[:20], lab_rows, categories


def _confusion_rows(
    probability_by_model: dict[str, np.ndarray], y_val: np.ndarray
) -> list[dict[str, Any]]:
    rows = []
    labels = np.arange(len(models.CLASS_ORDER))
    for model_name in ("S3", "S4-Availability", "S4"):
        counts = confusion_matrix(
            y_val,
            np.argmax(probability_by_model[model_name], axis=1),
            labels=labels,
        )
        for actual_index, actual in enumerate(models.CLASS_ORDER):
            for predicted_index, predicted in enumerate(models.CLASS_ORDER):
                rows.append(
                    {
                        "model": model_name,
                        "actual_class": actual,
                        "predicted_class": predicted,
                        "count": int(counts[actual_index, predicted_index]),
                    }
                )
    return rows


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty aggregate output: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _md_table(headers: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "—"
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def build_report(
    *,
    existing_metrics: list[dict[str, Any]],
    comparison_metrics: list[dict[str, Any]],
    per_class: list[dict[str, Any]],
    subgroup: list[dict[str, Any]],
    subgroup_differences: list[dict[str, Any]],
    importance_top: list[dict[str, Any]],
    importance_labs: list[dict[str, Any]],
    importance_groups: dict[str, float],
    confusion: list[dict[str, Any]],
    added_lab_columns: list[str],
    model_records: dict[str, dict[str, Any]],
    train_count: int,
    validation_count: int,
    s3_artifact_path: Path,
    s4_model_dir: Path,
    original_s3_hash_unchanged: bool,
    s3_reproduction_delta: float,
    total_runtime: float,
    s3_raw_count: int,
    availability_raw_count: int,
    s4_raw_count: int,
    s3_transformed_count: int,
) -> str:
    comparison_by_name = {
        item["model"]: item for item in existing_metrics + comparison_metrics
    }
    comparison_rows = []
    for name in (
        "S0",
        "S1",
        "S2",
        "S3",
        "S4-Availability",
        "S4",
    ):
        metrics = comparison_by_name[name]
        comparison_rows.append(
            (
                name,
                metrics["n"],
                metrics["accuracy"],
                metrics["top1_accuracy"],
                metrics["top3_accuracy"],
                metrics["macro_f1"],
                metrics["weighted_f1"],
                metrics["macro_precision"],
                metrics["macro_recall"],
                metrics["macro_auroc"],
                metrics["macro_auprc"],
                metrics["log_loss"],
                metrics["brier"],
                metrics["ece"],
            )
        )

    subgroup_rows = [
        (
            item["subgroup"],
            item["model"],
            item["n"],
            item["top1_accuracy"],
            item["top3_accuracy"],
            item["macro_f1"],
            item["weighted_f1"],
        )
        for item in subgroup
    ]
    difference_rows = [
        (
            item["subgroup"],
            item["metric"],
            item["s4_minus_s3"],
            item["availability_minus_s3"],
        )
        for item in subgroup_differences
    ]
    class_rows = [
        (
            item["model"],
            item["class"],
            item["support"],
            item["precision"],
            item["recall"],
            item["f1"],
        )
        for item in per_class
    ]
    top_importance_rows = [
        (row["rank"], row["feature"], row["gain"], row["gain_share"])
        for row in importance_top
    ]
    lab_importance_rows = [
        (row["feature"], row["gain"], row["gain_share"])
        for row in importance_labs
    ]
    s4_confusion = {
        (row["actual_class"], row["predicted_class"]): row["count"]
        for row in confusion
        if row["model"] == "S4"
    }
    confusion_table = []
    for actual in models.CLASS_ORDER:
        confusion_table.append(
            (actual,)
            + tuple(
                s4_confusion[(actual, predicted)] for predicted in models.CLASS_ORDER
            )
        )

    lines = [
        "# S4 Model Training and Validation",
        "",
        "All training rows were TRAIN; all metrics and model-selection early stopping used VAL. "
        "No TEST rows, labels, predictions, or metrics were read.",
        "",
        "## Model and cohort configuration",
        "",
        _md_table(
            ("Setting", "Value"),
            [
                ("Dataset", "FULL"),
                ("Model family", "LightGBM GBT multiclass"),
                ("Random seed", models.SEED),
                ("Class order", ", ".join(models.CLASS_ORDER)),
                ("TRAIN stays", train_count),
                ("VAL stays", validation_count),
                ("Frozen S3 artifact", str(s3_artifact_path)),
                ("S3 model used", "Loaded from the frozen bundle; not refit during S4 evaluation."),
                ("S3 reproduction max probability delta", f"{s3_reproduction_delta:.3e}"),
                (
                    "Frozen S3 artifact unchanged during S4 fit",
                    "Yes" if original_s3_hash_unchanged else "No",
                ),
            ],
        ),
        "",
        "S3 GBT uses the frozen LightGBM configuration: 1,000 maximum boosting rounds, "
        "learning rate 0.05, 31 leaves, feature fraction 0.9, bagging fraction 0.8, "
        "bagging frequency 1, balanced TRAIN sample weights, and early stopping after "
        "50 rounds without VAL log-loss improvement. The seed and deterministic LightGBM "
        "flags are inherited from the existing training function. The same setup was used "
        "for S4 and S4-Availability; no tuning was performed.",
        "",
        "## Feature manifests and preprocessing",
        "",
        _md_table(
            ("Model", "Raw input count", "Transformed input count"),
            [
                ("S3", s3_raw_count, s3_transformed_count),
                ("S4-Availability", availability_raw_count, model_records["S4-Availability"]["transformed_count"]),
                ("S4", s4_raw_count, model_records["S4"]["transformed_count"]),
            ],
        ),
        "",
        "The existing FULL S4 feature Parquet contains 158 feature columns (128 S3 artifact "
        "columns plus 30 laboratory columns). For a controlled comparison, the frozen ordered "
        "126-column S3 model manifest is the base for all models; `age_at_intime_missing` and "
        "`pain_non_numeric` remain excluded. Thus S4-Availability has 126 + 16 = 142 raw "
        "model inputs and S4 has 126 + 30 = 156. The saved manifests list the exact raw and "
        "transformed feature names and order.",
        "",
        "Newly added S4 input features (30):",
        "",
        ", ".join(f"`{column}`" for column in added_lab_columns),
        "",
        "The LightGBM GBT preprocessing path fits categorical encoders and the complaint "
        "TF-IDF vocabulary on TRAIN only. It does not impute numeric values; NaNs are passed "
        "to LightGBM's native missing-value handling. All-missing TRAIN numeric columns were "
        "retained in the manifest and remain NaN. In particular, `lab_troponin_i_first` is "
        "all-missing in TRAIN, while `lab_troponin_i_present` is a constant-zero availability "
        "input. The saved S4 manifest records these columns.",
        "",
        "## S0-S4 complete-VAL comparison (GBT)",
        "",
        _md_table(
            (
                "Model",
                "VAL stays",
                "Accuracy",
                "Top-1",
                "Top-3",
                "Macro-F1",
                "Weighted-F1",
                "Macro precision",
                "Macro recall",
                "Macro AUROC",
                "Macro AUPRC",
                "Log-loss",
                "Brier",
                "ECE (15 bins)",
            ),
            comparison_rows,
        ),
        "",
        "S0-S2 rows use the existing saved VAL predictions. S3 predictions were regenerated "
        "from the frozen S3 bundle and matched the saved S3 VAL prediction artifact. S4 rows use the same "
        "60,588 VAL stays. Accuracy equals top-1 by definition.",
        "",
        "Probability rows are normalized to unit sum for consistent multiclass log-loss "
        "and calibration calculations; model predictions themselves are not modified.",
        "",
        "## Laboratory availability subgroups",
        "",
        _md_table(
            ("VAL subgroup", "Model", "Stays", "Top-1", "Top-3", "Macro-F1", "Weighted-F1"),
            subgroup_rows,
        ),
        "",
        _md_table(
            ("VAL subgroup", "Metric", "S4 minus S3", "S4-Availability minus S3"),
            difference_rows,
        ),
        "",
        "Subgroups are defined only by VAL `lab_any_present`; every model is scored on the "
        "same stays within each subgroup. Macro precision, recall, and F1 use the fixed "
        "11-class order; an absent class contributes zero. Weighted-F1 weights each class by "
        "its true support.",
        "",
        "## S4-Availability ablation",
        "",
        "S4-Availability uses the frozen 126 S3 inputs plus all 14 `lab_<test>_present` "
        "features, `lab_any_present`, and `lab_tests_available`. It excludes all numerical "
        "`lab_<test>_first` values. Its complete-VAL row is included in the comparison above.",
        "",
        "## Per-class performance",
        "",
        _md_table(
            ("Model", "Diagnosis class", "VAL support", "Precision", "Recall", "F1"),
            class_rows,
        ),
        "",
        "## S4 confusion matrix (counts)",
        "",
        _md_table(("Actual class", *models.CLASS_ORDER), confusion_table),
        "",
        "## S4 feature importance",
        "",
        "Importance is LightGBM split gain aligned positionally to the saved transformed "
        "feature manifest. It is an aggregate model diagnostic, not evidence of clinical "
        "causality.",
        "",
        _md_table(
            ("Rank", "Transformed feature", "Gain", "Share of total gain"),
            top_importance_rows,
        ),
        "",
        _md_table(
            ("Laboratory transformed feature", "Gain", "Share of total gain"),
            lab_importance_rows,
        ),
        "",
        _md_table(
            ("Laboratory group", "Gain", "Share of total gain"),
            [
                (
                    "Numerical first-value features",
                    importance_groups["laboratory_numerical_gain"],
                    importance_groups["laboratory_numerical_gain_share"],
                ),
                (
                    "Availability indicators/counts",
                    importance_groups["laboratory_availability_gain"],
                    importance_groups["laboratory_availability_gain_share"],
                ),
            ],
        ),
        "",
        "## Per-model runtime",
        "",
        _md_table(
            ("Model", "Preprocessing seconds", "Fit seconds", "Total seconds", "Best iteration"),
            [
                (
                    name,
                    record["preprocess_seconds"],
                    record["fit_seconds"],
                    record["total_seconds"],
                    record["best_iteration"],
                )
                for name, record in model_records.items()
            ],
        ),
        "",
        f"Total S4 and ablation workflow runtime (including S3 validation and artifact writes): {total_runtime:.2f} seconds.",
        "",
        "## Saved artifacts",
        "",
        _md_table(
            ("Artifact", "Path"),
            [
                ("S4 GBT model + fitted preprocessor", str(s4_model_dir / "S4_gbt.joblib")),
                ("S4-Availability GBT model + fitted preprocessor", str(s4_model_dir / "S4-Availability_gbt.joblib")),
                ("S4 feature manifest", str(s4_model_dir / "s4_feature_manifest.json")),
                ("S4-Availability feature manifest", str(s4_model_dir / "s4_availability_feature_manifest.json")),
                ("Aggregate VAL metrics", str(s4_model_dir / "validation_metrics.json")),
                ("Aggregate confusion matrices", str(s4_model_dir / "validation_confusion_matrices.csv")),
                ("Aggregate feature importance", str(s4_model_dir / "s4_feature_importance.csv")),
                ("Report", str(REPORT_PATH)),
            ],
        ),
        "",
        "## Limitations and observations",
        "",
        "- S4 validation is not assumed to be superior; assess the reported paired-cohort metrics and subgroups.",
        "- TRAIN-only unit checks excluded Troponin I numerical values because no eligible compatible TRAIN units were observed.",
        "- The availability-only model may learn testing patterns; this ablation distinguishes that signal from measured values but does not establish causality.",
        "- VAL early stopping is part of the frozen existing LightGBM training protocol; no VAL labels are used to fit preprocessing or model parameters directly.",
        "- The S3 isotonic calibrator was refit on VAL under the existing development protocol. "
        "S4 and S4-Availability have no fitted calibration artifact; comparison metrics report "
        "uncalibrated model probabilities.",
        "- No TEST evaluation or predictions were run, and the one-time TEST safeguard was not changed.",
    ]
    return "\n".join(lines).rstrip() + "\n"


def run_s4_model(
    processed_dir: Path,
    model_dir: Path,
    report_path: Path,
    reference_report_path: Path | None = None,
    validate_reference_report: bool = True,
) -> Path:
    started = time.perf_counter()
    full_model_dir = model_dir.parent
    frozen_config_path = full_model_dir / "frozen_config.json"
    frozen_config = json.loads(frozen_config_path.read_text(encoding="utf-8"))
    if frozen_config.get("backend") != "lightgbm":
        raise ValueError("Existing FULL S3 training backend is not LightGBM.")
    s3_path = full_model_dir / frozen_config["models"]["S3_gbt"]
    original_s3_hash = _sha256(s3_path)
    (
        config,
        s3_bundle,
        train,
        validation,
        s3_probabilities,
        validated_hash,
        s3_prediction_delta,
    ) = _load_saved_s3(
        processed_dir,
        full_model_dir,
        expected_train=288869,
        expected_val=60588,
        validate_reference_report=validate_reference_report,
    )
    if original_s3_hash != validated_hash:
        raise RuntimeError("S3 model artifact changed during compatibility validation.")
    frozen_s3_columns = config["feature_sets"]["S3"]
    selections = feature_selections(validation.columns.tolist(), frozen_s3_columns)
    if selections["S3"] != s3_bundle["preprocessor"].feature_columns:
        raise ValueError("S3 comparison columns differ from the saved model preprocessor.")

    y_train = np.asarray(
        [models.CLASS_ORDER.index(value) for value in train["true_category"]],
        dtype=np.int64,
    )
    y_val = np.asarray(
        [models.CLASS_ORDER.index(value) for value in validation["true_category"]],
        dtype=np.int64,
    )
    feature_mapping_provenance = mapping_provenance(processed_dir)
    if frozen_config.get("mapping_provenance") != feature_mapping_provenance:
        raise ValueError("S3 model and corrected feature mappings are incompatible.")
    lab_any = pd.to_numeric(validation["lab_any_present"], errors="coerce").to_numpy()
    if np.any(~np.isfinite(lab_any)) or not set(np.unique(lab_any)).issubset({0, 1}):
        raise ValueError("lab_any_present must be a non-null binary validation indicator.")

    # S3 predictions above are regenerated from the original saved bundle.
    # S0-S2 are read only from the existing complete-VAL prediction artifact.
    prediction_path = processed_dir / "predictions_val.parquet"
    saved_predictions = pd.read_parquet(prediction_path)
    probability_columns = [f"prob_{name}" for name in models.CLASS_ORDER]
    probability_by_model: dict[str, np.ndarray] = {"S3": s3_probabilities}
    for feature_set in ("S0", "S1", "S2"):
        record = saved_predictions.loc[
            (saved_predictions["feature_set"] == feature_set)
            & (saved_predictions["model"] == "gbt")
        ].sort_values("stay_id")
        if len(record) != len(validation) or not np.array_equal(
            record["stay_id"].to_numpy(), validation.sort_values("stay_id")["stay_id"].to_numpy()
        ):
            raise ValueError(f"Saved {feature_set} GBT predictions do not match VAL.")
        probability_by_model[feature_set] = record[probability_columns].to_numpy(
            dtype=np.float64
        )

    records: dict[str, dict[str, Any]] = {}
    for feature_set in ("S4-Availability", "S4"):
        record = _fit_new_bundle(
            feature_set,
            selections[feature_set],
            train,
            validation,
            y_train,
            y_val,
        )
        record["validation_frame"] = validation
        record["mapping_provenance"] = feature_mapping_provenance
        output_name = (
            "S4-Availability_gbt.joblib" if feature_set == "S4-Availability"
            else "S4_gbt.joblib"
        )
        _save_and_reload(
            record,
            model_dir / output_name,
            selections[feature_set],
        )
        records[feature_set] = record
        probability_by_model[feature_set] = record["probabilities"]
        del record["matrix_train"]
        del record["matrix_val"]
        del record["validation_frame"]

    # Both original and newly trained predictions now reference identical VAL rows.
    comparison_names = ("S0", "S1", "S2", "S3", "S4-Availability", "S4")
    comparison_probabilities = {
        name: probability_by_model[name] for name in comparison_names
    }
    summary, per_class = _evaluation_rows(y_val, comparison_probabilities)
    existing_metrics = [item for item in summary if item["model"] in ("S0", "S1", "S2", "S3")]
    new_metrics = [
        {**item, "model": item["model"]}
        for item in summary
        if item["model"] in ("S4-Availability", "S4")
    ]
    subgroup_rows, subgroup_differences = _subgroup_rows(
        y_val,
        lab_any,
        {
            "S3": probability_by_model["S3"],
            "S4-Availability": probability_by_model["S4-Availability"],
            "S4": probability_by_model["S4"],
        },
    )
    confusion_rows = _confusion_rows(
        {
            "S3": probability_by_model["S3"],
            "S4-Availability": probability_by_model["S4-Availability"],
            "S4": probability_by_model["S4"],
        },
        y_val,
    )
    importance_top, importance_labs, importance_groups = _importance_results(records["S4"])
    s3_metrics = fixed_class_metrics(y_val, probability_by_model["S3"])
    if reference_report_path is not None:
        report_lines = reference_report_path.read_text(encoding="utf-8").splitlines()
        s3_line = next(
            line for line in report_lines if line.startswith("| S3 | gbt | all |")
        )
        s3_fields = [field.strip() for field in s3_line.strip("|").split("|")]
        old_s3_metric = {
            "macro_f1": float(s3_fields[4]),
            "accuracy": float(s3_fields[7]),
            "top1_accuracy": float(s3_fields[8]),
            "top3_accuracy": float(s3_fields[9]),
        }
        reproduction_delta = max(
            abs(float(s3_metrics[key]) - value) for key, value in old_s3_metric.items()
        )
        if reproduction_delta > 0.000051:
            raise RuntimeError("S3 aggregate VAL metrics no longer reproduce the frozen report.")
    s3_hash_unchanged = _sha256(s3_path) == original_s3_hash
    if not s3_hash_unchanged:
        raise RuntimeError("Original S3 artifact hash changed.")

    manifest_common = {
        "artifact_version": feature_mapping_provenance["artifact_version"],
        "dataset": "full",
        "seed": models.SEED,
        "backend": "lightgbm",
        "class_order": list(models.CLASS_ORDER),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "preprocessing_fit_split": "train",
        "validation_split": "val",
        "test_accessed": False,
        "mapping_provenance": feature_mapping_provenance,
        "diagnosis_rule_version": RULE_VERSION,
        "diagnosis_rule_sha256": rule_checksum(),
    }
    for feature_set, record in records.items():
        is_availability = feature_set == "S4-Availability"
        manifest_path = model_dir / (
            "s4_availability_feature_manifest.json"
            if is_availability
            else "s4_feature_manifest.json"
        )
        lab_columns = [
            column for column in selections[feature_set] if column.startswith("lab_")
        ]
        manifest = {
            **manifest_common,
            "feature_set": feature_set,
            "frozen_s3_input_columns": frozen_s3_columns,
            "added_laboratory_input_columns": lab_columns,
            "input_feature_count": len(selections[feature_set]),
            "transformed_feature_names": record["preprocessor"].feature_names,
            "transformed_feature_count": len(record["preprocessor"].feature_names),
            "mapping_provenance": feature_mapping_provenance,
            "diagnosis_rule_version": RULE_VERSION,
            "diagnosis_rule_sha256": rule_checksum(),
            **record["train_numeric_summary"],
        }
        _atomic_json_dump(manifest, manifest_path)

    summary_path = model_dir / "validation_metrics.json"
    metrics_payload = {
        **manifest_common,
        "metrics": {
            item["model"]: {
                key: value
                for key, value in item.items()
                if key not in {"model", "n"}
            }
            | {"n": item["n"]}
            for item in summary
        },
        "per_class": per_class,
        "subgroups": subgroup_rows,
        "subgroup_differences": subgroup_differences,
    }
    _atomic_json_dump(metrics_payload, summary_path)
    _write_csv(confusion_rows, model_dir / "validation_confusion_matrices.csv")
    importance_rows_all, importance_labs_all, _ = _importance_results(records["S4"])
    # Save the complete transformed-feature ranking and a separate lab-only table.
    _write_csv(
        importance_rows_all,
        model_dir / "s4_feature_importance.csv",
    )
    _write_csv(
        importance_labs_all,
        model_dir / "s4_laboratory_feature_importance.csv",
    )

    report = build_report(
        existing_metrics=existing_metrics,
        comparison_metrics=new_metrics,
        per_class=per_class,
        subgroup=subgroup_rows,
        subgroup_differences=subgroup_differences,
        importance_top=importance_top,
        importance_labs=importance_labs,
        importance_groups=importance_groups,
        confusion=confusion_rows,
        added_lab_columns=[
            column for column in selections["S4"] if column.startswith("lab_")
        ],
        model_records=records,
        train_count=len(train),
        validation_count=len(validation),
        s3_artifact_path=s3_path,
        s4_model_dir=model_dir,
        original_s3_hash_unchanged=s3_hash_unchanged,
        s3_reproduction_delta=s3_prediction_delta,
        total_runtime=float(time.perf_counter() - started),
        s3_raw_count=len(selections["S3"]),
        availability_raw_count=len(selections["S4-Availability"]),
        s4_raw_count=len(selections["S4"]),
        s3_transformed_count=len(s3_bundle["preprocessor"].feature_names),
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", choices=("full",), default="full")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    processed_dir = processed_dir_for(args.data_dir)
    report = run_s4_model(processed_dir, MODEL_OUTPUT_DIR, REPORT_PATH)
    print(f"WROTE_REPORT={report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
