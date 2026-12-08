"""Result-time-safe laboratory evidence using the S4 feature eligibility rules."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .evidence import make_evidence
from .intake import EncounterContext
from .schemas import NodeOutput


ROOT = Path(__file__).resolve().parents[2]
UNIT_MANIFEST = ROOT / "models" / "full" / "s4" / "lab_unit_manifest.json"
TEST_ITEMIDS = {
    "hemoglobin": 51222,
    "hematocrit": 51221,
    "wbc": 51301,
    "platelets": 51265,
    "sodium": 50983,
    "potassium": 50971,
    "chloride": 50902,
    "bicarbonate": 50882,
    "bun": 51006,
    "creatinine": 50912,
    "glucose": 50931,
    "lactate": 50813,
    "troponin_i": 51002,
    "troponin_t": 51003,
}


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@lru_cache(maxsize=1)
def _feature_rules() -> Any:
    path = ROOT / "src" / "08_s4_features.py"
    spec = importlib.util.spec_from_file_location("s4_feature_rules", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load the existing S4 laboratory eligibility rules.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _accepted_units() -> dict[str, set[str]]:
    if not UNIT_MANIFEST.is_file():
        raise FileNotFoundError("Validated TRAIN laboratory unit manifest is missing.")
    payload = json.loads(UNIT_MANIFEST.read_text(encoding="utf-8"))
    if payload.get("training_split") != "train":
        raise ValueError("Laboratory unit manifest was not derived from TRAIN.")
    raw = payload.get("accepted_canonical_units")
    if not isinstance(raw, dict) or set(raw) != set(TEST_ITEMIDS):
        raise ValueError("Laboratory unit manifest does not match the item whitelist.")
    units = {
        test: {str(value) for value in raw[test]}
        for test in TEST_ITEMIDS
    }
    if units["troponin_i"]:
        raise ValueError("Troponin I must remain unsupported without TRAIN observations.")
    return units


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _datetime(value: Any) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value)


def _reference_flag(value: float, lower: Any, upper: Any) -> str | None:
    low, high = _finite(lower), _finite(upper)
    if low is None or high is None or low > high:
        return None
    if value < low:
        return "BELOW_REFERENCE_RANGE"
    if value > high:
        return "ABOVE_REFERENCE_RANGE"
    return "WITHIN_REFERENCE_RANGE"


def _source_unavailable(contexts: list[EncounterContext]) -> list[NodeOutput]:
    return [
        NodeOutput(
            "labs",
            "SOURCE_UNAVAILABLE",
            [],
            ["laboratory source is unavailable; prediction will use S3"],
        )
        for _ in contexts
    ]


def _error_outputs(
    contexts: list[EncounterContext],
    exc: Exception,
) -> list[NodeOutput]:
    message = (
        "laboratory processing failed; prediction will use S3 "
        f"({type(exc).__name__})"
    )
    return [NodeOutput("labs", "ERROR", [], [message]) for _ in contexts]


def run_many(
    contexts: list[EncounterContext],
    data_dir: str = "demo",
) -> list[NodeOutput]:
    if not contexts:
        return []
    if data_dir not in {"demo", "full"}:
        raise ValueError("data_dir must be demo or full.")
    processed = ROOT / "data" / "processed" / data_dir
    lab_path = processed / "labevents.parquet"
    dictionary_path = processed / "d_labitems.parquet"
    if not lab_path.is_file() or not dictionary_path.is_file():
        return _source_unavailable(contexts)
    if not (processed / "features_s4.parquet").is_file():
        return _error_outputs(
            contexts, FileNotFoundError("S4 feature table required for lab checks")
        )

    connection = duckdb.connect(database=":memory:")
    try:
        rules = _feature_rules()
        lab_sql = _sql_string(str(lab_path))
        dictionary_sql = _sql_string(str(dictionary_path))
        edstays_sql = _sql_string(str(processed / "edstays.parquet"))
        cohort_sql = _sql_string(str(processed / "cohort.parquet"))
        requested = sorted({int(context.subject_id) for context in contexts})
        connection.register(
            "requested_subjects",
            pd.DataFrame({"subject_id": requested}),
        )
        connection.execute(
            f"""
            CREATE TEMP VIEW edstays AS
            SELECT e.*
            FROM read_parquet({edstays_sql}) e
            JOIN requested_subjects r USING (subject_id)
            """
        )
        connection.execute(
            f"CREATE TEMP VIEW cohort AS SELECT * FROM read_parquet({cohort_sql})"
        )
        connection.execute(
            f"CREATE TEMP VIEW labevents AS SELECT * FROM read_parquet({lab_sql})"
        )
        connection.execute(
            f"CREATE TEMP VIEW d_labitems AS SELECT * FROM read_parquet({dictionary_sql})"
        )
        rules.validate_whitelist(connection)
        rules.create_candidate_views(connection)
        rules.create_measurement_views(connection, _accepted_units())
        requested_stays = [int(context.stay_id) for context in contexts]
        stay_list = ", ".join(str(value) for value in requested_stays)
        rows = connection.execute(
            f"""
            SELECT r.stay_id, r.labevent_id, r.itemid, r.lab_test,
                r.charttime, r.storetime, r.valuenum, r.valueuom,
                r.ref_range_lower, r.ref_range_upper, r.canonical_unit
            FROM s4_result_available r
            WHERE r.stay_id IN ({stay_list})
            ORDER BY r.stay_id, r.itemid, r.charttime, r.storetime, r.labevent_id
            """
        ).fetchdf()
    except (
        duckdb.Error,
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        return _error_outputs(contexts, exc)
    finally:
        connection.close()

    rows_by_stay: dict[int, list[dict[str, Any]]] = {}
    for row in rows.to_dict("records"):
        rows_by_stay.setdefault(int(row["stay_id"]), []).append(row)
    outputs = []
    for context in contexts:
        try:
            outputs.append(_build_output(context, rows_by_stay.get(context.stay_id, [])))
        except (KeyError, TypeError, ValueError) as exc:
            outputs.append(_error_outputs([context], exc)[0])
    return outputs


def _build_output(
    context: EncounterContext,
    rows: list[dict[str, Any]],
) -> NodeOutput:
    rules = _feature_rules()
    findings = []
    source_rows = context.source_rows
    first_by_test: dict[str, dict[str, Any]] = {}
    event_counts: dict[str, int] = {}
    itemids = {test: itemid for test, itemid in TEST_ITEMIDS.items()}
    for row in rows:
        test = str(row["lab_test"])
        value = _finite(row["valuenum"])
        charttime = _datetime(row["charttime"])
        storetime = _datetime(row["storetime"])
        if (
            test not in itemids
            or value is None
            or charttime is None
            or storetime is None
            or charttime < pd.Timestamp(context.intime)
            or charttime > pd.Timestamp(context.intime) + pd.Timedelta(hours=2)
            or charttime > pd.Timestamp(context.cutoff_time)
            or storetime < charttime
            or storetime > pd.Timestamp(context.intime) + pd.Timedelta(hours=2)
        ):
            raise ValueError("S4 event eligibility failed at evidence construction.")
        if not rules.unit_is_compatible(test, row["valueuom"], _accepted_units()[test]):
            raise ValueError("S4 unit compatibility failed at evidence construction.")
        itemid = itemids[test]
        if int(row["itemid"]) != itemid:
            raise ValueError("Laboratory event item ID does not match its feature.")
        event_id = str(int(row["labevent_id"]))
        source_id = f"labevents:{event_id}"
        chart_iso = charttime.to_pydatetime().isoformat()
        store_iso = storetime.to_pydatetime().isoformat()
        source_values = {
            "itemid": itemid,
            "lab_test": test,
            "charttime": charttime,
            "storetime": storetime,
            "valuenum": value,
            "valueuom": str(row["valueuom"]),
            "ref_range_lower": _finite(row["ref_range_lower"]),
            "ref_range_upper": _finite(row["ref_range_upper"]),
        }
        source_rows[("labevents", source_id)] = {
            "source_table": "labevents",
            "source_id": source_id,
            "time": chart_iso,
            "values": source_values,
        }
        lower = source_values["ref_range_lower"]
        upper = source_values["ref_range_upper"]
        finding = make_evidence(
            "labevents",
            source_id,
            chart_iso,
            rules.EXPECTED_LABELS[test],
            value,
            str(row["valueuom"]),
            _reference_flag(value, lower, upper),
            available_time=store_iso,
            item_id=itemid,
            reference_range_lower=lower,
            reference_range_upper=upper,
            provenance="processed_labevents",
        )
        findings.append(finding)
        event_counts[test] = event_counts.get(test, 0) + 1
        first_by_test.setdefault(test, source_values)

    available_tests = set(event_counts)
    expected_count = 0
    for test, itemid in TEST_ITEMIDS.items():
        first_feature = context.features.get(f"lab_{test}_first")
        present_feature = context.features.get(f"lab_{test}_present")
        first_event = first_by_test.get(test)
        actual_value = _finite(first_event["valuenum"]) if first_event else None
        feature_value = _finite(first_feature)
        if (actual_value is None) != (feature_value is None):
            raise ValueError("Laboratory evidence disagrees with the frozen S4 first value.")
        if actual_value is not None and not math.isclose(
            actual_value, feature_value, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError("Laboratory first value differs from the frozen S4 input.")
        if int(_finite(present_feature) or 0) != int(test in available_tests):
            raise ValueError("Laboratory evidence disagrees with the frozen S4 presence flag.")
        if test in available_tests:
            expected_count += 1
        if test == "troponin_i" and test in available_tests:
            raise ValueError("Troponin I cannot be supported by the TRAIN unit manifest.")

    lab_any = int(_finite(context.features.get("lab_any_present")) or 0)
    feature_test_count = int(_finite(context.features.get("lab_tests_available")) or 0)
    if lab_any != int(bool(available_tests)) or feature_test_count != expected_count:
        raise ValueError("Laboratory evidence disagrees with S4 availability features.")
    if len(available_tests) != expected_count:
        raise ValueError("Distinct laboratory test count is inconsistent.")
    context.lab_evidence_rows = findings
    notes = [
        "validated laboratory results satisfy the S4 measurement, result-time, linkage, and unit rules",
        f"available laboratory tests: {expected_count}",
        "reference-range labels describe only the recorded range; no clinical thresholds are applied",
    ]
    if not _accepted_units()["troponin_i"]:
        notes.append("Troponin I is unsupported model evidence: no compatible TRAIN observations.")
    return NodeOutput(
        "labs",
        "AVAILABLE" if findings else "NO_USABLE_EVIDENCE",
        findings,
        notes,
    )


def run(context: EncounterContext, data_dir: str) -> NodeOutput:
    return run_many([context], data_dir)[0]


def synthetic_fixture(context: EncounterContext) -> NodeOutput:
    """Create an explicitly synthetic sodium result for dashboard-path testing only."""
    for test in TEST_ITEMIDS:
        context.features[f"lab_{test}_first"] = float("nan")
        context.features[f"lab_{test}_present"] = 0
    context.features["lab_sodium_first"] = 140.0
    context.features["lab_sodium_present"] = 1
    context.features["lab_any_present"] = 1
    context.features["lab_tests_available"] = 1
    charttime = context.intime + pd.Timedelta(minutes=60)
    storetime = context.intime + pd.Timedelta(minutes=90)
    source_id = "synthetic-fixture:sodium"
    row = {
        "source_table": "synthetic_labevents",
        "source_id": source_id,
        "time": charttime.isoformat(),
        "values": {
            "itemid": TEST_ITEMIDS["sodium"],
            "lab_test": "sodium",
            "charttime": charttime,
            "storetime": storetime,
            "valuenum": 140.0,
            "valueuom": "mmol/L",
            "ref_range_lower": 135.0,
            "ref_range_upper": 145.0,
        },
    }
    context.source_rows[("synthetic_labevents", source_id)] = row
    finding = make_evidence(
        "synthetic_labevents",
        source_id,
        charttime.isoformat(),
        "Sodium",
        140.0,
        "mmol/L",
        "WITHIN_REFERENCE_RANGE",
        available_time=storetime.isoformat(),
        item_id=TEST_ITEMIDS["sodium"],
        reference_range_lower=135.0,
        reference_range_upper=145.0,
        provenance="synthetic_fixture",
    )
    context.lab_evidence_rows = [finding]
    return NodeOutput(
        "labs",
        "SYNTHETIC_AVAILABLE",
        [finding],
        [
            "synthetic laboratory fixture; not a MIMIC patient or model evaluation",
            "available laboratory tests: 1",
        ],
    )
