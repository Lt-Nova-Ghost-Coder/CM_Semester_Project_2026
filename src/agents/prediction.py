"""Inference from the frozen S3 LightGBM bundle."""

from __future__ import annotations

from dataclasses import dataclass
import __main__
import importlib.util
import hashlib
import json
import math
import pickle
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .intake import EncounterContext
from .artifacts import (
    ARTIFACT_VERSION,
    model_dir_for,
    processed_dir_for,
    validate_mapping_provenance,
)
from . import labs
from .schemas import Candidate


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CLASSES = (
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


def _register_joblib_classes() -> None:
    active_main = sys.modules.get("__main__")
    if active_main is None:
        raise ImportError("The active Python main module is unavailable.")
    feature_preprocessor = getattr(active_main, "FeaturePreprocessor", None)
    if feature_preprocessor is None:
        module = sys.modules.get("model_training_artifacts")
        if module is None:
            script = ROOT / "src" / "03_models.py"
            spec = importlib.util.spec_from_file_location(
                "model_training_artifacts", script
            )
            if spec is None or spec.loader is None:
                raise ImportError("Unable to load model preprocessing definitions.")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(spec.name, None)
                raise
        feature_preprocessor = module.FeaturePreprocessor
        setattr(active_main, "FeaturePreprocessor", feature_preprocessor)
    if __main__ is not active_main:
        setattr(__main__, "FeaturePreprocessor", feature_preprocessor)
    feature_preprocessor.__module__ = __name__
    setattr(sys.modules[__name__], "FeaturePreprocessor", feature_preprocessor)


@lru_cache(maxsize=2)
def _load_artifacts(data_dir: str) -> dict[str, Any]:
    if data_dir not in {"demo", "full"}:
        raise ValueError("data_dir must be demo or full.")
    model_dir = model_dir_for(data_dir)
    config_path = model_dir / "frozen_config.json"
    if not config_path.is_file():
        raise FileNotFoundError("Frozen S3 model config is not available.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "mapping_provenance" in config:
        validate_mapping_provenance(
            config.get("mapping_provenance"), processed_dir_for(data_dir)
        )
    elif config.get("artifact_version") == ARTIFACT_VERSION:
        raise ValueError("Corrected model config is missing mapping provenance.")
    if config.get("best_feature_set") != "S3" or config.get("best_model") != "gbt":
        raise ValueError("The frozen config does not select the required S3 GBT model.")
    if tuple(config.get("class_order", ())) != EXPECTED_CLASSES:
        raise ValueError("Frozen model class order differs from workflow classes.")
    model_name = config["models"].get("S3_gbt")
    if not model_name:
        raise ValueError("Frozen config does not include S3 GBT.")
    _register_joblib_classes()
    bundle = joblib.load(model_dir / model_name)
    if bundle.get("feature_set") != "S3" or bundle.get("model_name") != "gbt":
        raise ValueError("Loaded artifact is not the frozen S3 GBT model.")
    if (
        "mapping_provenance" in config
        and bundle.get("mapping_provenance") != config["mapping_provenance"]
    ):
        raise ValueError("S3 model bundle mapping provenance differs from its config.")
    preprocessor = bundle.get("preprocessor")
    s3_manifest = config.get("feature_sets", {}).get("S3", [])
    if (
        len(s3_manifest) != 126
        or preprocessor.feature_columns != s3_manifest
        or bundle["model"].num_feature() != len(preprocessor.feature_names)
    ):
        raise ValueError("Frozen S3 feature manifest is not aligned with its model.")
    vocab_path = model_dir / "tfidf_vocabulary.json"
    if not vocab_path.is_file():
        raise FileNotFoundError("Frozen TF-IDF vocabulary is missing.")
    vocabulary = json.loads(vocab_path.read_text(encoding="utf-8"))
    vectorizer = bundle["preprocessor"].vectorizer
    if vectorizer is None or len(vocabulary) != len(vectorizer.vocabulary_):
        raise ValueError("Stored TF-IDF vocabulary does not match the model bundle.")
    calibrators = None
    calibrator_name = config.get("calibrator")
    if calibrator_name and (model_dir / calibrator_name).is_file():
        calibrators = joblib.load(model_dir / calibrator_name)
    model_version = (
        f"{config.get('artifact_version', 'baseline')}-"
        f"{bundle['backend']}-S3-gbt-seed{config['seed']}-"
        f"fit{config['sample_size_observed']}"
    )
    return {
        "config": config,
        "bundle": bundle,
        "calibrators": calibrators,
        "model_version": model_version,
        "manifest_alignment": "verified",
    }


def _calibrate(
    calibrators: list[Any] | None,
    probabilities: np.ndarray,
) -> np.ndarray | None:
    if calibrators is None:
        return None
    calibrated = np.asarray(
        [
            calibrator.predict(probabilities[:, index])
            for index, calibrator in enumerate(calibrators)
        ],
        dtype=np.float64,
    ).T
    row_sums = calibrated.sum(axis=1)
    if np.any(~np.isfinite(row_sums)) or np.any(row_sums <= 0):
        return None
    return calibrated / row_sums[:, None]


@dataclass(frozen=True)
class PredictionResult:
    candidates: list[Candidate]
    feature_groups: dict[str, float]
    model_version: str
    contribution_note: str | None
    selected_model: str
    selection_reason: str
    available_lab_tests: int
    laboratory_incorporated: bool
    workflow_status: str
    fallback_reason: str | None = None
    feature_manifest_alignment: str = "verified"
    probabilities_valid: bool = True

    def __iter__(self):
        yield self.candidates
        yield self.feature_groups
        yield self.model_version
        yield self.contribution_note


@lru_cache(maxsize=1)
def _load_s4_artifacts() -> dict[str, Any]:
    model_dir = model_dir_for("full") / "s4"
    bundle_path = model_dir / "S4_gbt.joblib"
    manifest_path = model_dir / "s4_feature_manifest.json"
    if not bundle_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("The frozen S4 model or feature manifest is unavailable.")
    _register_joblib_classes()
    bundle = joblib.load(bundle_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "mapping_provenance" in manifest:
        validate_mapping_provenance(
            manifest.get("mapping_provenance"), processed_dir_for("full")
        )
        if bundle.get("mapping_provenance") != manifest["mapping_provenance"]:
            raise ValueError("S4 model bundle mapping provenance differs from its manifest.")
    elif manifest.get("artifact_version") == ARTIFACT_VERSION:
        raise ValueError("Corrected S4 manifest is missing mapping provenance.")
    if (
        bundle.get("feature_set") != "S4"
        or bundle.get("model_name") != "gbt"
        or bundle.get("backend") != "lightgbm"
    ):
        raise ValueError("Loaded artifact is not the frozen S4 LightGBM GBT.")
    if bundle.get("class_order") != list(EXPECTED_CLASSES):
        raise ValueError("S4 model class ordering differs from the workflow.")
    input_columns = manifest.get("frozen_s3_input_columns", []) + manifest.get(
        "added_laboratory_input_columns", []
    )
    preprocessor = bundle.get("preprocessor")
    model = bundle.get("model")
    if (
        len(input_columns) != 156
        or bundle.get("input_feature_columns") != input_columns
        or preprocessor.feature_columns != input_columns
        or manifest.get("input_feature_count") != len(input_columns)
    ):
        raise ValueError("S4 input feature manifest is not aligned with its bundle.")
    transformed_names = manifest.get("transformed_feature_names")
    if (
        transformed_names != preprocessor.feature_names
        or manifest.get("transformed_feature_count") != len(transformed_names)
        or int(model.num_feature()) != len(transformed_names)
    ):
        raise ValueError("S4 transformed feature manifest is not aligned with its model.")
    if any(column in input_columns for column in ("stay_id", "subject_id", "hadm_id")):
        raise ValueError("S4 manifest contains a forbidden identifier feature.")
    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()[:16]
    return {
        "bundle": bundle,
        "manifest": manifest,
        "model_version": (
            f"{manifest.get('artifact_version', 'baseline')}-"
            f"lightgbm-S4-gbt-seed42-{digest}"
        ),
        "artifact_path": bundle_path,
        "manifest_alignment": "verified",
    }


def _predict_probabilities(
    contexts: list[EncounterContext],
    artifacts: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, float]], list[str | None]]:
    bundle = artifacts["bundle"]
    preprocessor = bundle["preprocessor"]
    columns = preprocessor.feature_columns
    frames = pd.DataFrame([context.features for context in contexts])
    missing = set(columns) - set(frames.columns)
    if missing:
        raise ValueError("Encounter features do not satisfy the selected frozen manifest.")
    matrix = preprocessor.transform(frames.loc[:, columns])
    if matrix.shape[1] != len(preprocessor.feature_names):
        raise ValueError("Transformed matrix does not align with the selected manifest.")
    model = bundle["model"]
    probabilities = np.asarray(
        model.predict(matrix, num_iteration=model.best_iteration),
        dtype=np.float64,
    )
    if probabilities.shape != (len(contexts), len(EXPECTED_CLASSES)):
        raise ValueError("Selected model did not return scores for all 11 classes.")
    if np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("Selected model returned invalid class probabilities.")
    sums = probabilities.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("Selected model returned a probability row with no mass.")
    probabilities /= sums
    groups, note = _top_contributing_groups(
        model, preprocessor, matrix, len(EXPECTED_CLASSES)
    )
    if len(groups) != len(contexts):
        groups = [{} for _ in contexts]
        note = note or "LightGBM contributions unavailable"
    return probabilities, groups, [note] * len(contexts)


def _top_contributing_groups(
    model: Any,
    preprocessor: Any,
    matrix: Any,
    class_count: int,
) -> tuple[list[dict[str, float]], str | None]:
    try:
        feature_count = len(preprocessor.feature_names)
        row_count = matrix.shape[0]
        raw_contributions = model.predict(matrix, pred_contrib=True)
        if isinstance(raw_contributions, (list, tuple)):
            if len(raw_contributions) != class_count:
                return [{} for _ in range(row_count)], "contribution output shape unavailable"
            absolute_sum = np.zeros((row_count, feature_count), dtype=np.float64)
            for value in raw_contributions:
                class_values = (
                    value.toarray() if hasattr(value, "toarray") else np.asarray(value)
                )
                if class_values.shape != (row_count, feature_count + 1):
                    return [{} for _ in range(row_count)], "contribution output shape unavailable"
                absolute_sum += np.abs(class_values[:, :-1])
            absolute = absolute_sum / class_count
        else:
            contributions = np.asarray(raw_contributions)
            expected_width = (feature_count + 1) * class_count
            if (
                contributions.ndim != 2
                or contributions.shape != (row_count, expected_width)
            ):
                return [{} for _ in range(row_count)], "contribution output shape unavailable"
            contributions = contributions.reshape(
                row_count, class_count, feature_count + 1
            )
            absolute = np.mean(np.abs(contributions[:, :, :-1]), axis=1)
        lab_groups: dict[str, list[int]] = {}
        lab_feature_indices: set[int] = set()
        lab_labels = {
            "bun": "BUN",
            "wbc": "WBC",
            "troponin_i": "Troponin I",
            "troponin_t": "Troponin T",
        }
        for index, name in enumerate(preprocessor.feature_names):
            if not name.startswith("numeric__lab_"):
                continue
            column = name[len("numeric__lab_"):]
            if column.endswith("_first"):
                test = column[:-6]
                group = f"laboratory value: {lab_labels.get(test, test.replace('_', ' ').title())}"
            elif column.endswith("_present"):
                test = column[:-8]
                group = (
                    "laboratory availability: any test"
                    if test == "any"
                    else f"laboratory availability: {lab_labels.get(test, test.replace('_', ' ').title())}"
                )
            elif column == "tests_available":
                group = "laboratory availability: test count"
            else:
                continue
            lab_groups.setdefault(group, []).append(index)
            lab_feature_indices.add(index)

        results: list[dict[str, float]] = []
        for row_index in range(row_count):
            scores = {
                group: float(
                    np.sum(
                        absolute[
                            row_index,
                            [index for index in indices if index not in lab_feature_indices],
                        ]
                    )
                )
                for group, indices in preprocessor.feature_groups.items()
                if any(index not in lab_feature_indices for index in indices)
            }
            scores.update(
                {
                    group: float(np.sum(absolute[row_index, indices]))
                    for group, indices in lab_groups.items()
                }
            )
            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:10]
            results.append(dict(ranked))
        return results, None
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        return [], "LightGBM contributions unavailable"


def predict_many(
    contexts: list[EncounterContext],
    data_dir: str = "demo",
    *,
    lab_outputs: list[Any] | None = None,
    allow_synthetic: bool = False,
) -> list[PredictionResult]:
    if not contexts:
        return []
    if lab_outputs is None:
        lab_outputs = labs.run_many(contexts, data_dir)
    if len(lab_outputs) != len(contexts):
        raise ValueError("Laboratory outputs must match the encounter contexts.")

    selected: dict[str, list[int]] = {"S3": [], "S4": []}
    reasons: dict[int, str] = {}
    statuses: dict[int, str] = {}
    test_counts: dict[int, int] = {}
    fallback_reasons: dict[int, str | None] = {}
    for index, (context, lab_output) in enumerate(zip(contexts, lab_outputs)):
        status = str(lab_output.status)
        test_count = next(
            (
                int(note.rsplit(":", 1)[1])
                for note in lab_output.notes
                if note.startswith("available laboratory tests:")
                and note.rsplit(":", 1)[1].strip().isdigit()
            ),
            0,
        )
        raw_availability = context.features.get("lab_any_present", 0)
        try:
            numeric_availability = float(raw_availability)
        except (TypeError, ValueError) as exc:
            raise ValueError("lab_any_present is not a valid binary model input.") from exc
        if (
            not math.isfinite(numeric_availability)
            or numeric_availability not in {0.0, 1.0}
        ):
            raise ValueError("lab_any_present is not a valid binary model input.")
        feature_available = int(numeric_availability)
        synthetic = status == "SYNTHETIC_AVAILABLE"
        use_s4 = (
            status == "AVAILABLE" and feature_available == 1
        ) or (
            synthetic and allow_synthetic and feature_available == 1
        )
        if use_s4:
            selected["S4"].append(index)
            reasons[index] = (
                "synthetic fixture enabled S4 demonstration"
                if synthetic
                else "validated lab_any_present == 1"
            )
        else:
            selected["S3"].append(index)
            if status in {"ERROR", "SOURCE_UNAVAILABLE"}:
                reasons[index] = "S3 fallback because laboratory processing is degraded"
                fallback_reasons[index] = status
            elif synthetic:
                reasons[index] = "S3 selected; synthetic S4 demonstration was not enabled"
                fallback_reasons[index] = None
            else:
                reasons[index] = "validated lab_any_present == 0"
                fallback_reasons[index] = None
        statuses[index] = status
        test_counts[index] = test_count

    predictions: dict[int, tuple[np.ndarray, dict[str, float], str | None, str]] = {}
    if selected["S3"]:
        s3 = _load_artifacts(data_dir)
        selected_contexts = [contexts[index] for index in selected["S3"]]
        probabilities, groups, notes = _predict_probabilities(selected_contexts, s3)
        for offset, index in enumerate(selected["S3"]):
            predictions[index] = (
                probabilities[offset],
                groups[offset],
                notes[offset],
                s3["model_version"],
            )
    if selected["S4"]:
        try:
            s4 = _load_s4_artifacts()
            selected_contexts = [contexts[index] for index in selected["S4"]]
            probabilities, groups, notes = _predict_probabilities(selected_contexts, s4)
            for offset, index in enumerate(selected["S4"]):
                predictions[index] = (
                    probabilities[offset],
                    groups[offset],
                    notes[offset],
                    s4["model_version"],
                )
        except (
            AttributeError,
            EOFError,
            ImportError,
            KeyError,
            OSError,
            pickle.UnpicklingError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            for index in selected["S4"]:
                selected["S3"].append(index)
                reasons[index] = "S3 fallback because S4 loading or inference failed"
                fallback_reasons[index] = type(exc).__name__
            selected["S4"] = []
            s3 = _load_artifacts(data_dir)
            fallback_contexts = [contexts[index] for index in selected["S3"] if index not in predictions]
            fallback_indices = [index for index in selected["S3"] if index not in predictions]
            probabilities, groups, notes = _predict_probabilities(fallback_contexts, s3)
            for offset, index in enumerate(fallback_indices):
                predictions[index] = (
                    probabilities[offset],
                    groups[offset],
                    notes[offset],
                    s3["model_version"],
                )

    results: list[PredictionResult] = []
    for index in range(len(contexts)):
        probabilities, groups, contribution_note, version = predictions[index]
        order = np.argsort(probabilities)[::-1][:5]
        candidates = [
            Candidate(label=EXPECTED_CLASSES[class_index], model_score=float(probabilities[class_index]))
            for class_index in order
        ]
        model_name = "S4" if index in selected["S4"] else "S3"
        degraded = statuses[index] in {"ERROR", "SOURCE_UNAVAILABLE"} or fallback_reasons.get(index) is not None
        results.append(
            PredictionResult(
                candidates=candidates,
                feature_groups=groups,
                model_version=version,
                contribution_note=contribution_note,
                selected_model=model_name,
                selection_reason=reasons[index],
                available_lab_tests=test_counts[index],
                laboratory_incorporated=model_name == "S4",
                workflow_status="DEGRADED" if degraded else "OK",
                fallback_reason=fallback_reasons.get(index),
                feature_manifest_alignment="verified",
                probabilities_valid=True,
            )
        )
    return results


def predict(
    context: EncounterContext,
    data_dir: str = "demo",
    *,
    lab_output: Any | None = None,
    allow_synthetic: bool = False,
) -> PredictionResult:
    outputs = [lab_output] if lab_output is not None else None
    return predict_many(
        [context],
        data_dir,
        lab_outputs=outputs,
        allow_synthetic=allow_synthetic,
    )[0]
