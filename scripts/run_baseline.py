"""Train, tune, evaluate, and save aggregate-only MedNLI baseline artifacts."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.metrics import ConfusionMatrixDisplay

from src.baseline import CLASS_IDS, CLASS_NAMES, build_pipeline, combine_pairs, usable_rows
from src.mednli_loader import load_mednli_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "mednli"
LABEL_MAP_PATH = PROJECT_ROOT / "models" / "label_map.json"
MODEL_PATH = PROJECT_ROOT / "models" / "baseline" / "baseline.joblib"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "baseline_metrics.json"
CONFUSION_MATRIX_PATHS = {
    "dev": OUTPUT_DIR / "confusion_matrix_dev.png",
    "test": OUTPUT_DIR / "confusion_matrix_test.png",
}
C_VALUES = (0.1, 1, 10)


def _usable_split(data: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, list[str], list[int]]:
    selected = data.loc[usable_rows(data)].copy()
    if selected.empty:
        raise ValueError(f"{split_name} split has no usable labeled examples")
    return (
        selected,
        combine_pairs(selected),
        selected["label_id"].astype(int).tolist(),
    )


def _metrics(
    true_labels: list[int], predictions: list[int]
) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predictions,
        labels=CLASS_IDS,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, predictions, labels=CLASS_IDS)
    return {
        "evaluated_rows": len(true_labels),
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "macro_f1": float(
            f1_score(
                true_labels,
                predictions,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        ),
        "per_class": {
            class_name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index, class_name in enumerate(CLASS_NAMES)
        },
        "contradiction_precision": float(precision[CLASS_IDS.index(1)]),
        "contradiction_recall": float(recall[CLASS_IDS.index(1)]),
        "confusion_matrix": matrix.tolist(),
    }


def _save_confusion_matrix(
    metrics: dict[str, Any], path: Path
) -> None:
    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(metrics["confusion_matrix"]),
        display_labels=CLASS_NAMES,
    )
    display.plot(values_format="d", cmap="Blues")
    path.parent.mkdir(parents=True, exist_ok=True)
    display.figure_.savefig(path, bbox_inches="tight")
    plt.close(display.figure_)


def run_baseline() -> dict[str, Any]:
    datasets, split_reports = load_mednli_data(DATA_DIR, LABEL_MAP_PATH)
    train_frame, train_texts, train_labels = _usable_split(
        datasets["train"], "train"
    )
    dev_frame, dev_texts, dev_labels = _usable_split(datasets["dev"], "dev")

    tuning_scores: dict[str, float] = {}
    best_c: float | None = None
    best_score = float("-inf")
    for c in C_VALUES:
        candidate = build_pipeline(c)
        candidate.fit(train_texts, train_labels)
        predictions = candidate.predict(dev_texts).tolist()
        score = _metrics(dev_labels, predictions)["macro_f1"]
        tuning_scores[str(c)] = score
        if score > best_score:
            best_score = score
            best_c = c

    if best_c is None:
        raise RuntimeError("No C value was evaluated")

    model = build_pipeline(best_c)
    model.fit(train_texts, train_labels)
    dev_metrics = _metrics(dev_labels, model.predict(dev_texts).tolist())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _save_confusion_matrix(dev_metrics, CONFUSION_MATRIX_PATHS["dev"])

    test_metrics: dict[str, Any] | None = None
    test_report = split_reports["test"]
    if test_report["has_valid_gold_labels"]:
        test_frame = datasets["test"].loc[usable_rows(datasets["test"])].copy()
        if not test_frame.empty:
            test_texts = combine_pairs(test_frame)
            test_labels = test_frame["label_id"].astype(int).tolist()
            test_metrics = _metrics(
                test_labels, model.predict(test_texts).tolist()
            )
            _save_confusion_matrix(
                test_metrics, CONFUSION_MATRIX_PATHS["test"]
            )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    usable_row_counts = {
        split: int(usable_rows(frame).sum())
        for split, frame in datasets.items()
    }
    result: dict[str, Any] = {
        "splits": split_reports,
        "usable_row_counts": usable_row_counts,
        "selected_C": best_c,
        "dev_tuning_macro_f1": tuning_scores,
        "evaluation": {"dev": dev_metrics},
        "artifacts": {
            "model": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
            "label_map": str(LABEL_MAP_PATH.relative_to(PROJECT_ROOT)),
            "dev_confusion_matrix_png": str(
                CONFUSION_MATRIX_PATHS["dev"].relative_to(PROJECT_ROOT)
            ),
        },
    }
    if test_metrics is not None:
        result["evaluation"]["test"] = test_metrics
        result["artifacts"]["test_confusion_matrix_png"] = str(
            CONFUSION_MATRIX_PATHS["test"].relative_to(PROJECT_ROOT)
        )
    else:
        result["evaluation"]["test"] = {
            "skipped": True,
            "reason": (
                "invalid_gold_labels"
                if not test_report["has_valid_gold_labels"]
                else "no_usable_examples"
            ),
        }

    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(result, metrics_file, indent=2, allow_nan=False)
        metrics_file.write("\n")
    return result


def main() -> None:
    result = run_baseline()
    print(
        json.dumps(
            {
                "row_counts": {
                    split: report["row_count"]
                    for split, report in result["splits"].items()
                },
                "usable_row_counts": result["usable_row_counts"],
                "selected_C": result["selected_C"],
                "evaluation": result["evaluation"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
