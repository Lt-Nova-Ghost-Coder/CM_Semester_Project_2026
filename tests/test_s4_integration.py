"""Integration tests for laboratory evidence, S4 routing, and verification."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents import labs, prediction, verifier  # noqa: E402
from agents.coordinator import coordinate  # noqa: E402
from agents.evidence import make_evidence  # noqa: E402
from agents.intake import EncounterContext  # noqa: E402
from agents.schemas import Candidate, NodeOutput  # noqa: E402


def _context(
    stay_id: int,
    subject_id: int,
    hadm_id: int | None,
    intime: datetime,
    *,
    lab_available: bool = False,
    sodium: float = float("nan"),
) -> EncounterContext:
    features = {}
    for test in labs.TEST_ITEMIDS:
        features[f"lab_{test}_first"] = float("nan")
        features[f"lab_{test}_present"] = 0
    if lab_available:
        features["lab_sodium_first"] = sodium
        features["lab_sodium_present"] = 1
    features["lab_any_present"] = int(lab_available)
    features["lab_tests_available"] = int(lab_available)
    return EncounterContext(
        stay_id=stay_id,
        subject_id=subject_id,
        split="val",
        intime=intime,
        cutoff_time=intime + timedelta(hours=2),
        features=features,
        triage_rows=[],
        vitals_rows=[],
        prior_admissions=[],
        prior_ed_stays=[],
        prior_diagnoses=[],
        prior_meds=[],
        source_rows={},
        outtime=intime + timedelta(hours=2),
    )


def _write_parquet(connection, name: str, frame: pd.DataFrame, path: Path) -> None:
    connection.register(name, frame)
    connection.execute(f"COPY {name} TO '{path}' (FORMAT PARQUET)")
    connection.unregister(name)


def _lab_fixture_root(tmp_path: Path) -> tuple[Path, list[EncounterContext]]:
    processed = tmp_path / "data" / "processed" / "full"
    model_dir = tmp_path / "models" / "full" / "s4"
    processed.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    lab_rules = labs._feature_rules()
    base = datetime(2020, 1, 1, 12, 0)
    encounters = [
        _context(10, 100, 500, base, lab_available=True, sodium=140.0),
        _context(20, 200, None, base, lab_available=True, sodium=142.0),
        _context(30, 300, None, base),
        _context(31, 300, None, base + timedelta(minutes=15)),
    ]
    stays = pd.DataFrame(
        [
            {
                "stay_id": context.stay_id,
                "subject_id": context.subject_id,
                "hadm_id": context.features.get("hadm_id"),
                "intime": context.intime,
                "outtime": context.outtime,
            }
            for context in encounters
        ]
    )
    stays.loc[stays["stay_id"] == 10, "hadm_id"] = 500
    cohort = stays[["stay_id", "subject_id", "hadm_id", "intime", "outtime"]].copy()
    cohort["cutoff_time"] = cohort["intime"] + pd.Timedelta(hours=2)
    cohort["split"] = "val"
    labels = [
        {
            "itemid": itemid,
            "label": lab_rules.EXPECTED_LABELS[test],
            "fluid": "Blood",
        }
        for test, itemid in labs.TEST_ITEMIDS.items()
    ]
    lab_events = [
        (1, 100, 500, 50983, base, base + timedelta(hours=2), 140.0, "mEq/L", 135.0, 145.0),
        (2, 100, 500, 50983, base - timedelta(seconds=1), base, 130.0, "mEq/L", 135.0, 145.0),
        (3, 100, 500, 50983, base + timedelta(hours=2, minutes=1), base + timedelta(hours=2), 141.0, "mEq/L", 135.0, 145.0),
        (4, 100, 500, 50983, base + timedelta(hours=1), base + timedelta(hours=2, minutes=1), 141.0, "mEq/L", 135.0, 145.0),
        (5, 100, 500, 50983, base + timedelta(hours=1), base + timedelta(minutes=30), 141.0, "mEq/L", 135.0, 145.0),
        (6, 100, None, 50983, base + timedelta(minutes=20), base + timedelta(minutes=30), 139.0, "mEq/L", 135.0, 145.0),
        (7, 100, 999, 50983, base + timedelta(minutes=20), base + timedelta(minutes=30), 139.0, "mEq/L", 135.0, 145.0),
        (8, 200, None, 50983, base + timedelta(hours=2), base + timedelta(hours=2), 142.0, "mmol/L", 135.0, 145.0),
        (9, 300, None, 50983, base + timedelta(minutes=30), base + timedelta(minutes=60), 142.0, "mEq/L", 135.0, 145.0),
    ]
    events = pd.DataFrame(
        lab_events,
        columns=(
            "labevent_id", "subject_id", "hadm_id", "itemid", "charttime",
            "storetime", "valuenum", "valueuom", "ref_range_lower",
            "ref_range_upper",
        ),
    )
    db = duckdb.connect()
    try:
        _write_parquet(db, "edstays_frame", stays, processed / "edstays.parquet")
        _write_parquet(db, "cohort_frame", cohort, processed / "cohort.parquet")
        _write_parquet(
            db, "dictionary_frame", pd.DataFrame(labels), processed / "d_labitems.parquet"
        )
        _write_parquet(db, "events_frame", events, processed / "labevents.parquet")
    finally:
        db.close()
    (processed / "features_s4.parquet").touch()
    accepted = {
        test: (
            []
            if test == "troponin_i"
            else ["electrolyte_molar"]
            if test in {"sodium", "potassium", "chloride", "bicarbonate"}
            else ["count_per_l"]
            if test in {"wbc", "platelets"}
            else ["percent"]
            if test == "hematocrit"
            else ["g/dl"]
            if test == "hemoglobin"
            else ["mg/dl"]
            if test in {"bun", "creatinine", "glucose"}
            else ["mmol/l"]
            if test == "lactate"
            else ["ng/ml"]
        )
        for test in labs.TEST_ITEMIDS
    }
    manifest_path = model_dir / "lab_unit_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "training_split": "train",
                "accepted_canonical_units": accepted,
            }
        ),
        encoding="utf-8",
    )
    return tmp_path, encounters


def test_extraction_enforces_boundaries_linkage_and_feature_consistency(
    tmp_path: Path, monkeypatch
) -> None:
    root, contexts = _lab_fixture_root(tmp_path)
    monkeypatch.setattr(labs, "ROOT", root)
    monkeypatch.setattr(
        labs, "UNIT_MANIFEST", root / "models" / "full" / "s4" / "lab_unit_manifest.json"
    )
    labs._accepted_units.cache_clear()
    try:
        outputs = labs.run_many(contexts, "full")
    finally:
        labs._accepted_units.cache_clear()
    assert [output.status for output in outputs] == [
        "AVAILABLE",
        "AVAILABLE",
        "NO_USABLE_EVIDENCE",
        "NO_USABLE_EVIDENCE",
    ]
    assert [(item.value, item.unit, item.item_id) for item in outputs[0].findings] == [
        (140.0, "mEq/L", 50983)
    ]
    assert outputs[0].findings[0].time == contexts[0].intime.isoformat()
    assert outputs[0].findings[0].available_time == contexts[0].cutoff_time.isoformat()
    assert outputs[1].findings[0].time == contexts[1].cutoff_time.isoformat()
    assert outputs[1].findings[0].unit == "mmol/L"
    assert outputs[2].findings == outputs[3].findings == []


def test_source_unavailable_is_distinct_from_no_usable_results(
    tmp_path: Path, monkeypatch
) -> None:
    context = _context(1, 2, None, datetime(2020, 1, 1))
    monkeypatch.setattr(labs, "ROOT", tmp_path)
    output = labs.run(context, "demo")
    assert output.status == "SOURCE_UNAVAILABLE"
    assert not output.findings


def test_processing_failure_is_explicit_not_missingness(
    tmp_path: Path, monkeypatch
) -> None:
    root, contexts = _lab_fixture_root(tmp_path)
    monkeypatch.setattr(labs, "ROOT", root)
    bad_manifest = root / "bad-units.json"
    bad_manifest.write_text('{"training_split":"validation","accepted_canonical_units":{}}')
    monkeypatch.setattr(labs, "UNIT_MANIFEST", bad_manifest)
    labs._accepted_units.cache_clear()
    try:
        output = labs.run(contexts[0], "full")
    finally:
        labs._accepted_units.cache_clear()
    assert output.status == "ERROR"
    assert "laboratory processing failed" in output.notes[0]


def test_synthetic_fixture_is_explicit_and_evidence_linked() -> None:
    context = _context(1, 2, None, datetime(2020, 1, 1))
    output = labs.synthetic_fixture(context)
    assert output.status == "SYNTHETIC_AVAILABLE"
    assert output.findings[0].provenance == "synthetic_fixture"
    assert output.findings[0].item == "Sodium"
    assert context.features["lab_any_present"] == 1
    assert verifier._lab_evidence_errors(context, output, output.findings) == []


def test_selection_routes_from_validated_lab_status_only() -> None:
    start = datetime(2020, 1, 1)
    contexts = [
        _context(1, 1, None, start, lab_available=True, sodium=140.0),
        _context(2, 2, None, start),
        _context(3, 3, None, start, lab_available=True, sodium=140.0),
    ]
    lab_outputs = [
        NodeOutput("labs", "AVAILABLE", [], ["available laboratory tests: 1"]),
        NodeOutput("labs", "NO_USABLE_EVIDENCE", [], ["available laboratory tests: 0"]),
        NodeOutput("labs", "SOURCE_UNAVAILABLE", [], ["laboratory source is unavailable"]),
    ]
    s3 = {"model_version": "lightgbm-S3-gbt-seed42-test"}
    s4 = {"model_version": "lightgbm-S4-gbt-seed42-test"}

    def fake_predict(selected_contexts, artifacts):
        probs = np.tile(np.arange(11, 0, -1, dtype=float), (len(selected_contexts), 1))
        probs /= probs.sum(axis=1, keepdims=True)
        return probs, [{} for _ in selected_contexts], [None] * len(selected_contexts)

    with (
        patch.object(prediction, "_load_artifacts", return_value=s3),
        patch.object(prediction, "_load_s4_artifacts", return_value=s4),
        patch.object(prediction, "_predict_probabilities", side_effect=fake_predict),
    ):
        results = prediction.predict_many(contexts, "full", lab_outputs=lab_outputs)
    assert [result.selected_model for result in results] == ["S4", "S3", "S3"]
    assert results[0].selection_reason == "validated lab_any_present == 1"
    assert results[0].laboratory_incorporated
    assert results[2].workflow_status == "DEGRADED"
    assert results[2].fallback_reason == "SOURCE_UNAVAILABLE"


def test_invalid_nan_availability_is_not_silently_routed_as_missing() -> None:
    context = _context(1, 1, None, datetime(2020, 1, 1))
    context.features["lab_any_present"] = float("nan")
    output = NodeOutput("labs", "NO_USABLE_EVIDENCE", [], [])
    try:
        prediction.predict_many([context], "full", lab_outputs=[output])
    except ValueError as exc:
        assert "lab_any_present" in str(exc)
    else:
        raise AssertionError("Invalid lab availability was treated as ordinary missingness.")


def test_s4_load_failure_uses_explicit_degraded_s3_fallback() -> None:
    context = _context(1, 1, None, datetime(2020, 1, 1), lab_available=True, sodium=140.0)
    output = NodeOutput("labs", "AVAILABLE", [], ["available laboratory tests: 1"])
    s3 = {"model_version": "lightgbm-S3-gbt-seed42-test"}
    with (
        patch.object(prediction, "_load_artifacts", return_value=s3),
        patch.object(prediction, "_load_s4_artifacts", side_effect=OSError("test")),
        patch.object(
            prediction,
            "_predict_probabilities",
            return_value=(
                np.ones((1, 11), dtype=float) / 11,
                [{}],
                [None],
            ),
        ),
    ):
        result = prediction.predict(context, "full", lab_output=output)
    assert result.selected_model == "S3"
    assert result.workflow_status == "DEGRADED"
    assert result.fallback_reason == "OSError"
    assert not result.laboratory_incorporated


def test_s4_lab_attribution_links_to_the_validated_measurement() -> None:
    context = _context(1, 1, None, datetime(2020, 1, 1))
    lab_output = labs.synthetic_fixture(context)
    prediction_output = NodeOutput(
        "prediction",
        "OK",
        [],
        ["selected_model=S4", "workflow_status=OK"],
    )
    _, s4_claims = coordinate(
        context,
        [lab_output, prediction_output],
        [Candidate("NEURO", 0.8)],
        {
            "laboratory value: Sodium": 0.4,
            "laboratory availability: Sodium": 0.2,
        },
    )
    linked_claims = [
        claim for claim in s4_claims if claim.claim_id.startswith("lab-model-")
    ]
    assert len(linked_claims) == 2
    assert all(
        claim.evidence_ids == [lab_output.findings[0].evidence_id]
        for claim in linked_claims
    )
    assert all("causal claim" in claim.text for claim in linked_claims)


def test_s4_contribution_groups_name_lab_values_and_availability() -> None:
    class FakeModel:
        def predict(self, matrix, pred_contrib=False):
            assert pred_contrib
            row = np.array([[1.0, 2.0, 3.0, 4.0, 0.0]])
            return [row.copy() for _ in range(11)]

    class FakePreprocessor:
        feature_names = [
            "numeric__age_at_intime",
            "numeric__lab_sodium_first",
            "numeric__lab_sodium_present",
            "numeric__lab_any_present",
        ]
        feature_groups = {
            "triage": [0, 1, 2, 3],
            "vitals-window": [],
        }

    groups, note = prediction._top_contributing_groups(
        FakeModel(), FakePreprocessor(), np.zeros((1, 4)), 11
    )
    assert note is None
    assert groups[0] == {
        "laboratory availability: any test": 4.0,
        "laboratory availability: Sodium": 3.0,
        "laboratory value: Sodium": 2.0,
        "triage": 1.0,
    }


def test_verifier_detects_lab_input_evidence_mismatch() -> None:
    context = _context(1, 1, None, datetime(2020, 1, 1))
    lab_output = labs.synthetic_fixture(context)
    context.features["lab_sodium_first"] = 139.0
    errors = verifier._lab_evidence_errors(context, lab_output, lab_output.findings)
    assert "laboratory evidence is inconsistent with model numeric input" in errors


def test_real_s3_and_s4_bundles_load_with_frozen_manifests() -> None:
    prediction._load_artifacts.cache_clear()
    s3 = prediction._load_artifacts("full")
    s4 = prediction._load_s4_artifacts()
    assert len(s3["bundle"]["preprocessor"].feature_columns) == 126
    assert len(s4["bundle"]["preprocessor"].feature_columns) == 156
    assert s4["manifest_alignment"] == "verified"


def test_test_split_guard_remains_off() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "model_training_guard", ROOT / "src" / "03_models.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._read_model_frame.allow_test = False
    try:
        module._read_model_frame(ROOT / "data" / "processed" / "full", ("test",))
    except RuntimeError as exc:
        assert "TEST rows are available only" in str(exc)
    else:
        raise AssertionError("TEST feature access was not guarded.")
