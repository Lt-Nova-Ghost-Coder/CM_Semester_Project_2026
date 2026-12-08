#!/usr/bin/env python3
"""Aggregate-only FULL VAL comparison for S3, S4, and availability routing."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agents import prediction  # noqa: E402
from agents.artifacts import model_dir_for, processed_dir_for  # noqa: E402


def _load_s4_training_helpers() -> Any:
    prediction._register_joblib_classes()
    path = SRC / "09_s4_model.py"
    spec = importlib.util.spec_from_file_location("s4_model_training", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load the existing S4 evaluation helpers.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _metric_record(metrics: dict[str, Any]) -> dict[str, Any]:
    scalar_names = (
        "n",
        "accuracy",
        "top1_accuracy",
        "top3_accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "log_loss",
        "brier",
        "ece",
    )
    return {
        name: int(metrics[name]) if name == "n" else float(metrics[name])
        for name in scalar_names
    }


def _class_records(
    metrics_by_model: dict[str, dict[str, Any]],
    class_order: list[str],
) -> list[dict[str, Any]]:
    records = []
    for model_name, metrics in metrics_by_model.items():
        for index, label in enumerate(class_order):
            records.append(
                {
                    "model": model_name,
                    "diagnosis_category": label,
                    "support": int(metrics["support"][index]),
                    "precision": float(metrics["precision"][index]),
                    "recall": float(metrics["recall"][index]),
                    "f1": float(metrics["f1"][index]),
                }
            )
    return records


def _write_report(
    path: Path,
    class_order: list[str],
    metrics: dict[str, dict[str, Any]],
    routing_counts: dict[str, int],
    elapsed_seconds: float,
) -> None:
    lines = [
        "# S4 availability-aware routing comparison",
        "",
        "Aggregate-only evaluation on the complete fixed FULL VAL cohort. "
        "No TEST features or labels were read.",
        "",
        "Adaptive routing uses only the validated `lab_any_present` feature: S4 "
        "when it is 1, otherwise S3. Metrics are computed from the combined "
        "per-stay probability matrix, not averaged subgroup metrics.",
        "",
        "| Model | VAL stays | Top-1 | Top-3 | Macro-F1 | Weighted-F1 | Macro precision | Macro recall | Log-loss | Brier | ECE (15 bins) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("S3-only", "S4-only", "Availability-aware routing"):
        row = metrics[name]
        lines.append(
            f"| {name} | {row['n']} | {row['top1_accuracy']:.4f} | "
            f"{row['top3_accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['weighted_f1']:.4f} | {row['macro_precision']:.4f} | "
            f"{row['macro_recall']:.4f} | {row['log_loss']:.4f} | "
            f"{row['brier']:.4f} | {row['ece']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Routing counts",
            "",
            "| Selected model | Stays | Percent |",
            "| --- | ---: | ---: |",
            f"| S3 | {routing_counts['S3']} | {routing_counts['S3'] / sum(routing_counts.values()):.2%} |",
            f"| S4 | {routing_counts['S4']} | {routing_counts['S4'] / sum(routing_counts.values()):.2%} |",
            "",
            "## Per-class metrics",
            "",
            "| Model | Category | Support | Precision | Recall | F1 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name in ("S3-only", "S4-only", "Availability-aware routing"):
        item = metrics[model_name]
        for index, label in enumerate(class_order):
            lines.append(
                f"| {model_name} | {label} | {int(item['support'][index])} | "
                f"{item['precision'][index]:.4f} | {item['recall'][index]:.4f} | "
                f"{item['f1'][index]:.4f} |"
            )
    for model_name in ("S3-only", "S4-only", "Availability-aware routing"):
        lines.extend(
            [
                "",
                f"## {model_name} confusion matrix (counts)",
                "",
                "| Actual \\ Predicted | "
                + " | ".join(class_order)
                + " |",
                "| --- | "
                + " | ".join("---:" for _ in class_order)
                + " |",
            ]
        )
        matrix = metrics[model_name]["confusion_counts"]
        for index, label in enumerate(class_order):
            lines.append(
                "| "
                + label
                + " | "
                + " | ".join(str(int(value)) for value in matrix[index])
                + " |"
            )
    lines.extend(
        [
            "",
            "## Method and limitations",
            "",
            f"- S3 and S4 predictions were generated from their existing frozen bundles; runtime for loading, transforming and evaluating VAL was {elapsed_seconds:.2f} seconds.",
            "- Corrected S3 and S4 bundles were reloaded and checked against the corrected VAL artifacts; pre-correction bundles remain archived unchanged.",
            "- The adaptive policy is a VAL-selected candidate, not independent validation; no significance testing was performed.",
            "- This project predicts broad diagnosis categories and is not clinically validated.",
            "- No TEST prediction or evaluation was run.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(output_dir: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    helpers = _load_s4_training_helpers()
    models = helpers.models
    processed_dir = processed_dir_for("full")
    model_dir = model_dir_for("full")
    output_dir = output_dir or ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    s4_model_dir = model_dir / "s4"
    original_s3_path = model_dir / "S3_gbt.joblib"
    s3_hash_before = helpers._sha256(original_s3_path)
    models._read_model_frame.allow_test = False
    (
        _config,
        s3_bundle,
        train_frame,
        validation,
        s3_probabilities,
        _hash,
        max_s3_delta,
    ) = helpers._load_saved_s3(
        processed_dir,
        model_dir,
        expected_train=288_869,
        expected_val=60_588,
        validate_reference_report=False,
    )
    class_order = list(models.CLASS_ORDER)
    if len(train_frame) != 288_869 or len(validation) != 60_588:
        raise ValueError("Approved FULL TRAIN/VAL cohort sizes do not match.")

    s4_artifacts = prediction._load_s4_artifacts()
    s4_bundle = s4_artifacts["bundle"]
    if s4_bundle.get("class_order") != class_order:
        raise ValueError("S4 diagnosis class order differs from frozen S3.")
    s4_preprocessor = s4_bundle["preprocessor"]
    s4_columns = list(s4_preprocessor.feature_columns)
    if len(s4_columns) != 156 or not set(s4_columns).issubset(validation.columns):
        raise ValueError("S4 frozen input manifest is incomplete or misaligned.")
    s4_matrix = s4_preprocessor.transform(validation.loc[:, s4_columns])
    helpers.validate_matrix_alignment(
        s4_preprocessor, s4_matrix, s4_bundle["model"]
    )
    s4_probabilities = models.predict_probabilities(
        s4_bundle["model"], "gbt", "lightgbm", s4_matrix
    )
    y_true = np.asarray(
        [class_order.index(value) for value in validation["true_category"]],
        dtype=np.int64,
    )
    if s3_probabilities.shape != (len(validation), len(class_order)):
        raise ValueError("S3 probability dimensions do not match FULL VAL.")
    if s4_probabilities.shape != s3_probabilities.shape:
        raise ValueError("S4 probability dimensions do not match S3.")
    lab_available = np.asarray(
        validation["lab_any_present"].to_numpy(), dtype=np.float64
    )
    if (
        np.any(~np.isfinite(lab_available))
        or not np.isin(lab_available, [0.0, 1.0]).all()
    ):
        raise ValueError("VAL lab_any_present values must be finite binary inputs.")
    lab_available = lab_available.astype(bool)
    routed_probabilities = np.where(
        lab_available[:, None], s4_probabilities, s3_probabilities
    )
    raw_metrics = {
        "S3-only": helpers.fixed_class_metrics(y_true, s3_probabilities),
        "S4-only": helpers.fixed_class_metrics(y_true, s4_probabilities),
        "Availability-aware routing": helpers.fixed_class_metrics(
            y_true, routed_probabilities
        ),
    }
    cached_path = s4_model_dir / "validation_metrics.json"
    cached = json.loads(cached_path.read_text(encoding="utf-8"))
    cached_s3 = cached["metrics"]["S3"]
    cached_s4 = cached["metrics"]["S4"]
    for current, expected, model_name in (
        (raw_metrics["S3-only"], cached_s3, "S3"),
        (raw_metrics["S4-only"], cached_s4, "S4"),
    ):
        for key in ("top1_accuracy", "top3_accuracy", "macro_f1", "log_loss", "ece"):
            if abs(float(current[key]) - float(expected[key])) > 1e-6:
                raise RuntimeError(f"{model_name} metrics differ from frozen VAL results.")
    if max_s3_delta > 1e-6:
        raise RuntimeError("Reloaded S3 probabilities do not reproduce frozen VAL.")
    if helpers._sha256(original_s3_path) != s3_hash_before:
        raise RuntimeError("Original S3 artifact changed during read-only evaluation.")

    routing_counts = {
        "S3": int((~lab_available).sum()),
        "S4": int(lab_available.sum()),
    }
    json_metrics = {
        name: {
            **_metric_record(item),
            "precision": [float(value) for value in item["precision"]],
            "recall": [float(value) for value in item["recall"]],
            "f1": [float(value) for value in item["f1"]],
            "support": [int(value) for value in item["support"]],
            "confusion_counts": item["confusion_counts"].astype(int).tolist(),
            "confusion_normalized": item["confusion"].astype(float).tolist(),
        }
        for name, item in raw_metrics.items()
    }
    result = {
        "dataset": "full",
        "validation_split": "val",
        "train_rows": len(train_frame),
        "validation_rows": len(validation),
        "class_order": class_order,
        "model_metrics": json_metrics,
        "routing_counts": routing_counts,
        "routing_percent": {
            name: count / len(validation) for name, count in routing_counts.items()
        },
        "s3_max_probability_delta_from_frozen": max_s3_delta,
        "s3_artifact_sha256": s3_hash_before,
        "s4_artifact_version": s4_artifacts["model_version"],
        "test_accessed": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    (output_dir / "s4_routing_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_report(
        output_dir / "s4_routing_comparison.md",
        class_order,
        raw_metrics,
        routing_counts,
        result["runtime_seconds"],
    )
    return result


if __name__ == "__main__":
    summary = run()
    print(
        "S4 routing validation complete: "
        f"VAL={summary['validation_rows']}; "
        f"S3 routes={summary['routing_counts']['S3']}; "
        f"S4 routes={summary['routing_counts']['S4']}; "
        f"TEST accessed={summary['test_accessed']}"
    )
