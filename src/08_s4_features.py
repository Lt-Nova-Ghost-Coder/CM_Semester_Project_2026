#!/usr/bin/env python3
"""Append strict, result-time-safe laboratory features to existing S3 Parquet."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import duckdb

import lab_audit


ROOT = Path(__file__).resolve().parents[1]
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
EXPECTED_LABELS = {
    "hemoglobin": "Hemoglobin",
    "hematocrit": "Hematocrit",
    "wbc": "White Blood Cells",
    "platelets": "Platelet Count",
    "sodium": "Sodium",
    "potassium": "Potassium",
    "chloride": "Chloride",
    "bicarbonate": "Bicarbonate",
    "bun": "Urea Nitrogen",
    "creatinine": "Creatinine",
    "glucose": "Glucose",
    "lactate": "Lactate",
    "troponin_i": "Troponin I",
    "troponin_t": "Troponin T",
}
EXPECTED_UNITS = {
    "hemoglobin": "g/dL",
    "hematocrit": "%",
    "wbc": "10^9/L (reported as K/uL)",
    "platelets": "10^9/L (reported as K/uL)",
    "sodium": "mEq/L or equivalent mmol/L",
    "potassium": "mEq/L or equivalent mmol/L",
    "chloride": "mEq/L or equivalent mmol/L",
    "bicarbonate": "mEq/L or equivalent mmol/L",
    "bun": "mg/dL",
    "creatinine": "mg/dL",
    "glucose": "mg/dL",
    "lactate": "mmol/L",
    "troponin_i": "ng/mL",
    "troponin_t": "ng/mL",
}
UNIT_ALIASES = {
    "hemoglobin": {"g/dl": "g/dl"},
    "hematocrit": {"%": "percent", "percent": "percent"},
    "wbc": {
        "k/ul": "count_per_l",
        "10^3/ul": "count_per_l",
        "10*3/ul": "count_per_l",
        "10^9/l": "count_per_l",
    },
    "platelets": {
        "k/ul": "count_per_l",
        "10^3/ul": "count_per_l",
        "10*3/ul": "count_per_l",
        "10^9/l": "count_per_l",
    },
    "sodium": {"meq/l": "electrolyte_molar", "mmol/l": "electrolyte_molar"},
    "potassium": {"meq/l": "electrolyte_molar", "mmol/l": "electrolyte_molar"},
    "chloride": {"meq/l": "electrolyte_molar", "mmol/l": "electrolyte_molar"},
    "bicarbonate": {"meq/l": "electrolyte_molar", "mmol/l": "electrolyte_molar"},
    "bun": {"mg/dl": "mg/dl"},
    "creatinine": {"mg/dl": "mg/dl"},
    "glucose": {"mg/dl": "mg/dl"},
    "lactate": {"mmol/l": "mmol/l"},
    "troponin_i": {"ng/ml": "ng/ml"},
    "troponin_t": {"ng/ml": "ng/ml"},
}
FEATURE_COLUMNS = tuple(
    column
    for test in TEST_ITEMIDS
    for column in (f"lab_{test}_first", f"lab_{test}_present")
) + ("lab_any_present", "lab_tests_available")
EVENT_COLUMNS = (
    "labevent_id",
    "subject_id",
    "hadm_id",
    "itemid",
    "charttime",
    "storetime",
    "valuenum",
    "valueuom",
    "ref_range_lower",
    "ref_range_upper",
)


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def markdown_table(
    headers: tuple[str, ...], rows: list[tuple[Any, ...]]
) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "—"
        return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def format_percent(numerator: int | float, denominator: int | float) -> str:
    if not denominator:
        return "—"
    return f"{100 * numerator / denominator:.2f}%"


def normalize_unit(value: str | None) -> str | None:
    if value is None:
        return None
    return "".join(value.casefold().replace("µ", "u").split())


def canonical_unit(test: str, value: str | None) -> str | None:
    normalized = normalize_unit(value)
    if normalized is None:
        return None
    return UNIT_ALIASES.get(test, {}).get(normalized)


def unit_is_compatible(
    test: str,
    value: str | None,
    accepted_canonical_units: set[str] | None = None,
) -> bool:
    canonical = canonical_unit(test, value)
    if canonical is None:
        return False
    if accepted_canonical_units is None:
        return True
    return canonical in accepted_canonical_units


def expected_columns_for_lab_parquet() -> set[str]:
    return set(EVENT_COLUMNS)


def validate_whitelist(connection: duckdb.DuckDBPyConnection) -> list[tuple[Any, ...]]:
    ids = ", ".join(str(itemid) for itemid in TEST_ITEMIDS.values())
    rows = connection.execute(
        f"""
        SELECT itemid, label, fluid
        FROM d_labitems
        WHERE itemid IN ({ids})
        ORDER BY itemid
        """
    ).fetchall()
    by_id = {int(itemid): (str(label), str(fluid)) for itemid, label, fluid in rows}
    expected_count = len(TEST_ITEMIDS)
    if len(by_id) != expected_count:
        raise ValueError(
            f"Only {len(by_id)} of {expected_count} whitelisted item IDs exist in d_labitems."
        )
    validated = []
    for test, itemid in TEST_ITEMIDS.items():
        label, fluid = by_id[itemid]
        if label.casefold().strip() != EXPECTED_LABELS[test].casefold():
            raise ValueError(
                f"Whitelisted item {itemid} dictionary label does not match {test}."
            )
        if fluid.casefold().strip() != "blood":
            raise ValueError(
                f"Whitelisted item {itemid} is not marked as Blood in d_labitems."
            )
        validated.append((test, itemid, label, fluid))
    return validated


def load_inputs(
    connection: duckdb.DuckDBPyConnection,
    processed_dir: Path,
    data_mode: str,
) -> str:
    required = ("cohort", "features", "edstays", "d_labitems")
    missing = [
        f"{table}.parquet"
        for table in required
        if not (processed_dir / f"{table}.parquet").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required existing S3 inputs are missing: " + ", ".join(missing)
        )
    for table in required:
        path = processed_dir / f"{table}.parquet"
        connection.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_identifier(table)} AS "
            f"SELECT * FROM read_parquet({sql_string(str(path))})"
        )

    labevents_path = processed_dir / "labevents.parquet"
    conversion_status = "not applicable"
    if data_mode == "full":
        raw_root = ROOT / "data" / "raw"
        converted_path, conversion_status = lab_audit.convert_labevents(
            connection,
            raw_root,
            processed_dir,
        )
        if converted_path is None:
            raise FileNotFoundError("FULL labevents.csv.gz was not found.")
        labevents_path = converted_path
    elif labevents_path.is_file():
        if not lab_audit.parquet_is_valid(connection, labevents_path):
            raise ValueError(
                "DEMO labevents.parquet is missing required event/storetime columns."
            )
    else:
        connection.execute(
            """
            CREATE OR REPLACE TEMP VIEW labevents AS
            SELECT
                CAST(NULL AS BIGINT) AS labevent_id,
                CAST(NULL AS BIGINT) AS subject_id,
                CAST(NULL AS BIGINT) AS hadm_id,
                CAST(NULL AS BIGINT) AS itemid,
                CAST(NULL AS TIMESTAMP) AS charttime,
                CAST(NULL AS TIMESTAMP) AS storetime,
                CAST(NULL AS DOUBLE) AS valuenum,
                CAST(NULL AS VARCHAR) AS valueuom,
                CAST(NULL AS DOUBLE) AS ref_range_lower,
                CAST(NULL AS DOUBLE) AS ref_range_upper
            WHERE FALSE
            """
        )
        return "DEMO laboratory events unavailable; empty typed source used"

    if not connection.execute(
        "SELECT COUNT(*) FROM information_schema.views WHERE table_name='labevents'"
    ).fetchone()[0]:
        connection.execute(
            "CREATE OR REPLACE TEMP VIEW labevents AS "
            f"SELECT * FROM read_parquet({sql_string(str(labevents_path))})"
        )
    schema = {
        str(row[0])
        for row in connection.execute(
            "DESCRIBE SELECT * FROM labevents"
        ).fetchall()
    }
    absent = expected_columns_for_lab_parquet() - schema
    if absent:
        raise ValueError(
            "labevents parquet is missing required columns: "
            + ", ".join(sorted(absent))
        )
    return conversion_status


def create_candidate_views(connection: duckdb.DuckDBPyConnection) -> None:
    itemids = ", ".join(str(itemid) for itemid in TEST_ITEMIDS.values())
    connection.execute(
        f"""
        CREATE TEMP TABLE s4_candidates AS
        SELECT
            l.labevent_id,
            l.subject_id,
            l.hadm_id AS lab_hadm_id,
            l.itemid,
            l.charttime,
            l.storetime,
            l.valuenum,
            l.valueuom,
            l.ref_range_lower,
            l.ref_range_upper,
            s.stay_id,
            s.hadm_id AS stay_hadm_id,
            s.intime,
            s.outtime,
            c.split
        FROM labevents l
        JOIN edstays s
          ON s.subject_id = l.subject_id
         AND l.charttime >= s.intime
         AND l.charttime <= s.intime + INTERVAL '2 hours'
         AND l.charttime <= s.outtime
        LEFT JOIN cohort c ON c.stay_id = s.stay_id
        WHERE l.itemid IN ({itemids})
          AND l.labevent_id IS NOT NULL
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE s4_resolutions AS
        SELECT
            labevent_id,
            COUNT(*) AS temporal_match_count,
            COUNT(*) FILTER (
                WHERE lab_hadm_id IS NOT NULL AND stay_hadm_id = lab_hadm_id
            ) AS exact_match_count,
            MIN(stay_id) FILTER (
                WHERE lab_hadm_id IS NOT NULL AND stay_hadm_id = lab_hadm_id
            ) AS exact_stay_id,
            MIN(stay_id) AS sole_stay_id,
            MIN(stay_hadm_id) AS sole_stay_hadm_id,
            MAX(CASE WHEN split = 'train' THEN 1 ELSE 0 END) AS has_train_candidate
        FROM s4_candidates
        GROUP BY labevent_id
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE s4_resolved_events AS
        SELECT candidate.*
        FROM s4_candidates candidate
        JOIN s4_resolutions resolution USING (labevent_id)
        WHERE
            (
                resolution.exact_match_count = 1
                AND candidate.stay_id = resolution.exact_stay_id
            )
            OR
            (
                resolution.exact_match_count = 0
                AND candidate.lab_hadm_id IS NULL
                AND resolution.temporal_match_count = 1
                AND resolution.sole_stay_hadm_id IS NULL
                AND candidate.stay_id = resolution.sole_stay_id
            )
        """
    )


def observed_train_units(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, list[tuple[str | None, int]]]:
    rows = connection.execute(
        """
        SELECT itemid, valueuom, COUNT(*) AS event_count
        FROM s4_resolved_events l
        WHERE split = 'train'
        GROUP BY itemid, valueuom
        ORDER BY itemid, valueuom
        """
    ).fetchall()
    item_to_test = {itemid: test for test, itemid in TEST_ITEMIDS.items()}
    profiles: dict[str, list[tuple[str | None, int]]] = {
        test: [] for test in TEST_ITEMIDS
    }
    for itemid, unit, count in rows:
        profiles[item_to_test[int(itemid)]].append(
            (None if unit is None else str(unit), int(count))
        )
    return profiles


def accepted_train_units(
    profiles: dict[str, list[tuple[str | None, int]]],
) -> dict[str, set[str]]:
    accepted: dict[str, set[str]] = {}
    for test, rows in profiles.items():
        normalized = {
            unit_value
            for unit, _ in rows
            if (unit_value := canonical_unit(test, unit)) is not None
        }
        accepted[test] = normalized
    return accepted


def canonical_unit_sql(test: str, column: str) -> str:
    normalized = (
        "lower(replace(replace(trim(coalesce("
        + column
        + ", '')), ' ', ''), 'µ', 'u'))"
    )
    mappings = UNIT_ALIASES[test]
    branches = [
        f"WHEN {normalized} = {sql_string(alias)} THEN {sql_string(canonical)}"
        for alias, canonical in mappings.items()
    ]
    return "CASE " + " ".join(branches) + " ELSE NULL END"


def unit_acceptance_sql(accepted: dict[str, set[str]]) -> str:
    branches = []
    for test, itemid in TEST_ITEMIDS.items():
        allowed = accepted[test]
        if not allowed:
            continue
        unit_sql = canonical_unit_sql(test, "l.valueuom")
        allowed_sql = ", ".join(sql_string(value) for value in sorted(allowed))
        branches.append(
            f"(l.itemid = {itemid} AND {unit_sql} IN ({allowed_sql}))"
        )
    return " OR ".join(branches) if branches else "FALSE"


def create_measurement_views(
    connection: duckdb.DuckDBPyConnection,
    accepted: dict[str, set[str]],
) -> None:
    test_case = "CASE l.itemid " + " ".join(
        f"WHEN {itemid} THEN {sql_string(test)}"
        for test, itemid in TEST_ITEMIDS.items()
    ) + " END"
    canonical_case = "CASE l.itemid " + " ".join(
        f"WHEN {itemid} THEN {canonical_unit_sql(test, 'l.valueuom')}"
        for test, itemid in TEST_ITEMIDS.items()
    ) + " END"
    accepted_predicate = unit_acceptance_sql(accepted)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW s4_valid_measurements AS
        SELECT l.*, {test_case} AS lab_test,
               {canonical_case} AS canonical_unit
        FROM s4_resolved_events l
        WHERE l.valuenum IS NOT NULL
          AND isfinite(l.valuenum)
          AND ({accepted_predicate})
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP VIEW s4_result_available AS
        SELECT *
        FROM s4_valid_measurements
        WHERE storetime IS NOT NULL
          AND storetime >= charttime
          AND storetime <= intime + INTERVAL '2 hours'
        """
    )


def create_s4_features(
    connection: duckdb.DuckDBPyConnection,
    processed_dir: Path,
    s3_columns: list[str],
) -> tuple[int, int, int]:
    selected = "f.stay_id, " + ", ".join(
        f"f.{sql_identifier(column)}" for column in s3_columns
    )
    first_columns = ", ".join(
        f"MAX(CASE WHEN lab_test = {sql_string(test)} AND measurement_rank = 1 "
        f"THEN valuenum END) AS {sql_identifier('lab_' + test + '_first')}"
        for test in TEST_ITEMIDS
    )
    presence_columns = ", ".join(
        f"MAX(CASE WHEN lab_test = {sql_string(test)} THEN 1 ELSE 0 END) "
        f"AS {sql_identifier('lab_' + test + '_present')}"
        for test in TEST_ITEMIDS
    )
    ranked = """
        SELECT *,
            ROW_NUMBER() OVER (
                PARTITION BY stay_id, itemid
                ORDER BY charttime, storetime, labevent_id
            ) AS measurement_rank
        FROM s4_result_available
    """
    per_stay = (
        f"SELECT stay_id, {first_columns}, {presence_columns} "
        f"FROM ({ranked}) GROUP BY stay_id"
    )
    aggregate_sum = " + ".join(
        f"coalesce(l.{sql_identifier('lab_' + test + '_present')}, 0)"
        for test in TEST_ITEMIDS
    )
    lab_select: list[str] = []
    for test in TEST_ITEMIDS:
        first = "lab_" + test + "_first"
        present = "lab_" + test + "_present"
        lab_select.append(
            f"coalesce(l.{sql_identifier(first)}, CAST('NaN' AS DOUBLE)) "
            f"AS {sql_identifier(first)}"
        )
        lab_select.append(
            f"coalesce(l.{sql_identifier(present)}, 0) "
            f"AS {sql_identifier(present)}"
        )
    lab_select.extend(
        (
            f"CASE WHEN ({aggregate_sum}) > 0 THEN 1 ELSE 0 END AS lab_any_present",
            f"({aggregate_sum}) AS lab_tests_available",
        )
    )
    output = processed_dir / "features_s4.parquet"
    temporary = output.with_suffix(".parquet.tmp")
    try:
        if temporary.exists():
            temporary.unlink()
        connection.execute(
            f"""
            COPY (
                WITH lab_by_stay AS ({per_stay})
                SELECT {selected}, {', '.join(lab_select)}
                FROM features f
                LEFT JOIN lab_by_stay l USING (stay_id)
            ) TO {sql_string(str(temporary))} (FORMAT PARQUET)
            """
        )
        row_count, unique_count = connection.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT stay_id)
            FROM read_parquet({sql_string(str(temporary))})
            """
        ).fetchone()
        cohort_count = connection.execute("SELECT COUNT(*) FROM cohort").fetchone()[0]
        if row_count != cohort_count or unique_count != cohort_count:
            raise RuntimeError(
                "S4 row count/unique stay check failed against the existing cohort."
            )
        schema = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet({sql_string(str(temporary))})"
        ).fetchall()
        output_features = [str(row[0]) for row in schema if row[0] != "stay_id"]
        if len(output_features) != len(s3_columns) + len(FEATURE_COLUMNS):
            raise RuntimeError("S4 output does not contain exactly 30 added features.")
        expected = set(s3_columns) | set(FEATURE_COLUMNS) | {"stay_id"}
        if set(str(row[0]) for row in schema) != expected:
            raise RuntimeError("S4 output columns differ from S3 plus the 30 lab features.")

        base_mismatch_terms = ", ".join(
            f"COUNT(*) FILTER (WHERE f.{sql_identifier(column)} "
            f"IS DISTINCT FROM s4.{sql_identifier(column)})"
            for column in s3_columns
        )
        mismatch_rows = connection.execute(
            f"""
            SELECT {base_mismatch_terms}
            FROM features f
            JOIN read_parquet({sql_string(str(temporary))}) s4 USING (stay_id)
            """
        ).fetchone()
        mismatch_count = sum(int(value or 0) for value in mismatch_rows)
        if mismatch_count:
            raise RuntimeError("S4 changed values in existing S3 feature columns.")
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return int(row_count), int(unique_count), int(cohort_count)


def train_quality_metrics(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, Any]:
    train_stays = int(
        connection.execute(
            "SELECT COUNT(*) FROM cohort WHERE split = 'train'"
        ).fetchone()[0]
    )
    before_after = connection.execute(
        """
        WITH before_result AS (
            SELECT COUNT(*) AS events, COUNT(DISTINCT stay_id) AS stays
            FROM s4_valid_measurements
            WHERE split = 'train'
        ), after_result AS (
            SELECT COUNT(*) AS events, COUNT(DISTINCT stay_id) AS stays
            FROM s4_result_available
            WHERE split = 'train'
        )
        SELECT before_result.events, before_result.stays,
               after_result.events, after_result.stays
        FROM before_result CROSS JOIN after_result
        """
    ).fetchone()
    by_test = connection.execute(
        """
        SELECT lab_test,
               COUNT(*) AS events_before,
               COUNT(DISTINCT stay_id) AS stays_before
        FROM s4_valid_measurements
        WHERE split = 'train'
        GROUP BY lab_test
        """
    ).fetchall()
    after_rows = connection.execute(
        """
        SELECT lab_test, COUNT(*) AS events_after,
               COUNT(DISTINCT stay_id) AS stays_after
        FROM s4_result_available
        WHERE split = 'train'
        GROUP BY lab_test
        """
    ).fetchall()
    before_map = {
        str(test): (int(events), int(stays))
        for test, events, stays in by_test
    }

    profiles = connection.execute(
        """
        SELECT
            COUNT(*) AS resolved_events,
            COUNT(*) FILTER (WHERE valuenum IS NULL) AS missing_valuenum,
            COUNT(*) FILTER (
                WHERE valuenum IS NOT NULL AND NOT isfinite(valuenum)
            ) AS nonfinite_valuenum,
            COUNT(*) FILTER (WHERE valueuom IS NULL OR trim(valueuom) = '')
                AS missing_unit,
            COUNT(*) FILTER (
                WHERE valuenum IS NOT NULL AND isfinite(valuenum)
                  AND (valueuom IS NULL OR trim(valueuom) = '')
            ) AS numeric_missing_unit,
            COUNT(*) FILTER (
                WHERE storetime IS NULL
            ) AS missing_storetime,
            COUNT(*) FILTER (
                WHERE storetime IS NOT NULL AND storetime < charttime
            ) AS storetime_before_charttime,
            COUNT(*) FILTER (
                WHERE storetime IS NOT NULL
                  AND storetime > intime + INTERVAL '2 hours'
            ) AS storetime_after_cutoff
        FROM s4_resolved_events l
        WHERE split = 'train'
        """
    ).fetchone()
    accepted_metrics = connection.execute(
        """
        SELECT
            COUNT(*) AS valid_unit_numeric_events,
            COUNT(*) FILTER (WHERE storetime IS NULL) AS missing_storetime,
            COUNT(*) FILTER (WHERE storetime < charttime) AS bad_chronology,
            COUNT(*) FILTER (
                WHERE storetime > intime + INTERVAL '2 hours'
            ) AS late_result,
            COUNT(*) FILTER (
                WHERE storetime IS NOT NULL
                  AND storetime >= charttime
                  AND storetime <= intime + INTERVAL '2 hours'
            ) AS result_available_events
        FROM s4_valid_measurements
        WHERE split = 'train'
        """
    ).fetchone()

    link_metrics = connection.execute(
        """
        SELECT
            COUNT(DISTINCT candidate.labevent_id) FILTER (
                WHERE candidate.lab_hadm_id IS NULL
                  AND candidate.stay_hadm_id IS NOT NULL
            ) AS missing_lab_hadm_events,
            COUNT(DISTINCT resolution.labevent_id) FILTER (
                WHERE resolution.exact_match_count > 1
                   OR (
                       resolution.exact_match_count = 0
                       AND resolution.temporal_match_count > 1
                   )
            ) AS ambiguous_events,
            COUNT(DISTINCT resolution.labevent_id) FILTER (
                WHERE candidate.lab_hadm_id IS NOT NULL
                  AND resolution.exact_match_count = 0
            ) AS conflicting_hadm_events
        FROM s4_resolutions resolution
        JOIN s4_candidates candidate USING (labevent_id)
        WHERE candidate.split = 'train'
        """
    ).fetchone()

    return {
        "train_stays": train_stays,
        "before_events": int(before_after[0]),
        "before_stays": int(before_after[1]),
        "after_events": int(before_after[2]),
        "after_stays": int(before_after[3]),
        "by_test_before": before_map,
        "by_test_after": {
            str(test): (int(events), int(stays))
            for test, events, stays in after_rows
        },
        "resolved_events": int(profiles[0]),
        "missing_valuenum": int(profiles[1]),
        "nonfinite_valuenum": int(profiles[2]),
        "missing_unit": int(profiles[3]),
        "numeric_missing_unit": int(profiles[4]),
        "missing_storetime": int(profiles[5]),
        "storetime_before_charttime": int(profiles[6]),
        "storetime_after_cutoff": int(profiles[7]),
        "valid_unit_numeric_events": int(accepted_metrics[0]),
        "valid_missing_storetime": int(accepted_metrics[1]),
        "valid_bad_chronology": int(accepted_metrics[2]),
        "valid_late_result": int(accepted_metrics[3]),
        "result_available_events": int(accepted_metrics[4]),
        "missing_lab_hadm_events": int(link_metrics[0] or 0),
        "ambiguous_events": int(link_metrics[1] or 0),
        "conflicting_hadm_events": int(link_metrics[2] or 0),
    }


def invalid_measurement_metrics(
    connection: duckdb.DuckDBPyConnection,
    accepted: dict[str, set[str]],
) -> dict[str, int]:
    accepted_predicate = unit_acceptance_sql(accepted)
    row = connection.execute(
        f"""
        SELECT
            COUNT(*) FILTER (
                WHERE valuenum IS NULL
            ) AS missing_valuenum,
            COUNT(*) FILTER (
                WHERE valuenum IS NOT NULL AND NOT isfinite(valuenum)
            ) AS nonfinite_valuenum,
            COUNT(*) FILTER (
                WHERE valuenum IS NOT NULL AND isfinite(valuenum)
                  AND (valueuom IS NULL OR trim(valueuom) = '')
            ) AS missing_unit_for_numeric,
            COUNT(*) FILTER (
                WHERE valuenum IS NOT NULL AND isfinite(valuenum)
                  AND valueuom IS NOT NULL AND trim(valueuom) <> ''
                  AND NOT ({accepted_predicate})
            ) AS incompatible_or_unobserved_unit,
            COUNT(*) FILTER (WHERE storetime IS NULL) AS missing_storetime,
            COUNT(*) FILTER (
                WHERE storetime IS NOT NULL AND storetime < charttime
            ) AS storetime_before_charttime,
            COUNT(*) FILTER (
                WHERE storetime IS NOT NULL
                  AND storetime > intime + INTERVAL '2 hours'
            ) AS storetime_after_cutoff
        FROM s4_resolved_events l
        WHERE split = 'train'
        """
    ).fetchone()
    names = (
        "missing_valuenum",
        "nonfinite_valuenum",
        "missing_unit_for_numeric",
        "incompatible_or_unobserved_unit",
        "missing_storetime",
        "storetime_before_charttime",
        "storetime_after_cutoff",
    )
    return {name: int(row[index]) for index, name in enumerate(names)}


def count_link_exclusions(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    ambiguous, missing_admission, conflicting = connection.execute(
        """
        SELECT
            COUNT(DISTINCT r.labevent_id) FILTER (
                WHERE r.exact_match_count > 1
                   OR (r.exact_match_count = 0 AND r.temporal_match_count > 1)
            ),
            COUNT(DISTINCT c.labevent_id) FILTER (
                WHERE c.lab_hadm_id IS NULL AND c.stay_hadm_id IS NOT NULL
            ),
            COUNT(DISTINCT r.labevent_id) FILTER (
                WHERE c.lab_hadm_id IS NOT NULL AND r.exact_match_count = 0
            )
        FROM s4_resolutions r
        JOIN s4_candidates c USING (labevent_id)
        WHERE c.split = 'train'
        """
    ).fetchone()
    duplicate_assignments = int(
        connection.execute(
            """
            SELECT COUNT(*) - COUNT(DISTINCT labevent_id)
            FROM s4_resolved_events
            WHERE split = 'train'
            """
        ).fetchone()[0]
    )
    return {
        "ambiguous_events": int(ambiguous or 0),
        "missing_lab_hadm_events": int(missing_admission or 0),
        "conflicting_hadm_events": int(conflicting or 0),
        "duplicate_assignments": duplicate_assignments,
    }


def temporal_exclusion_metrics(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, int]:
    itemids = ", ".join(str(itemid) for itemid in TEST_ITEMIDS.values())
    row = connection.execute(
        f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE l.charttime < s.intime
                ) AS before_arrival,
                COUNT(*) FILTER (
                    WHERE l.charttime > s.intime + INTERVAL '2 hours'
                      AND l.charttime <= s.outtime
                ) AS after_cutoff,
                COUNT(*) FILTER (
                    WHERE l.charttime >= s.intime
                      AND l.charttime <= s.intime + INTERVAL '2 hours'
                      AND l.charttime > s.outtime
                ) AS after_departure
            FROM labevents l
            JOIN edstays s
              ON s.subject_id = l.subject_id
            JOIN cohort c ON c.stay_id = s.stay_id AND c.split = 'train'
            WHERE l.itemid IN ({itemids})
        """
    ).fetchone()
    return {
        "before_arrival": int(row[0] or 0),
        "after_cutoff": int(row[1] or 0),
        "after_departure": int(row[2] or 0),
    }


def report_unit_rows(
    profiles: dict[str, list[tuple[str | None, int]]],
    accepted: dict[str, set[str]],
) -> list[tuple[Any, ...]]:
    rows = []
    for test in TEST_ITEMIDS:
        units = "; ".join(
            f"{unit if unit is not None else '<MISSING>'} ({count})"
            for unit, count in profiles[test]
        ) or "No linked TRAIN observations"
        rule = (
            ", ".join(sorted(accepted[test]))
            if accepted[test]
            else "not admitted: no compatible TRAIN unit observed"
        )
        rows.append((test, EXPECTED_UNITS[test], units, rule))
    return rows


def build_report(
    *,
    data_mode: str,
    processed_dir: Path,
    conversion_status: str,
    cohort_count: int,
    s3_feature_count: int,
    s4_feature_count: int,
    row_count: int,
    unique_count: int,
    train_metrics: dict[str, Any] | None,
    train_units: dict[str, list[tuple[str | None, int]]] | None,
    accepted_units: dict[str, set[str]] | None,
    link_exclusions: dict[str, int] | None,
    quality_metrics: dict[str, int] | None,
    temporal_exclusions: dict[str, int] | None,
    demo_summary: tuple[int, int] | None,
) -> str:
    test_rows = []
    for test in TEST_ITEMIDS:
        before_events, before_stays = (0, 0)
        after_events, after_stays = (0, 0)
        if train_metrics is not None:
            before_events, before_stays = train_metrics["by_test_before"].get(test, (0, 0))
            after_events, after_stays = train_metrics["by_test_after"].get(test, (0, 0))
        test_rows.append(
            (
                test,
                TEST_ITEMIDS[test],
                EXPECTED_LABELS[test],
                before_stays,
                format_percent(before_stays, train_metrics["train_stays"])
                if train_metrics is not None
                else "—",
                after_stays,
                format_percent(after_stays, train_metrics["train_stays"])
                if train_metrics is not None
                else "—",
                before_events,
                after_events,
            )
        )

    lines = [
        "# S4 Laboratory Feature Engineering",
        "",
        "This is an append-only extension of existing S3 features. No labels, "
        "cohort rows, split assignments, or S0–S3 artifacts are written or rebuilt.",
        "",
        "## Inputs and outputs",
        "",
        markdown_table(
            ("Dataset", "Inputs", "Output", "Conversion status"),
            [
                (
                    data_mode.upper(),
                    f"{processed_dir / 'cohort.parquet'}; "
                    f"{processed_dir / 'features.parquet'}; "
                    f"{processed_dir / 'labevents.parquet'}; "
                    f"{processed_dir / 'd_labitems.parquet'}",
                    str(processed_dir / "features_s4.parquet"),
                    conversion_status,
                )
            ],
        ),
        "",
        "FULL raw source: `data/raw/hosp/labevents.csv.gz`. Raw compressed source was not modified.",
        "",
        "## Cohort and feature dimensions",
        "",
        markdown_table(
            ("Dataset", "Cohort stays", "S3 feature columns", "S4 feature columns", "S4 rows", "Unique stays"),
            [
                (
                    data_mode.upper(),
                    cohort_count,
                    s3_feature_count,
                    s4_feature_count,
                    row_count,
                    unique_count,
                )
            ],
        ),
        "",
        "**New S4 features (30)**",
        "",
        markdown_table(
            ("Feature name",),
            [(column,) for column in FEATURE_COLUMNS],
        ),
        "",
        "## Item whitelist validation",
        "",
        markdown_table(
            ("Feature", "Item ID", "d_labitems label", "Fluid"),
            [
                (test, itemid, EXPECTED_LABELS[test], "Blood")
                for test, itemid in TEST_ITEMIDS.items()
            ],
        ),
        "",
        "## Result-time availability in TRAIN",
        "",
        (
            markdown_table(
                ("Measure", "TRAIN value"),
                [
                    ("TRAIN cohort denominator", train_metrics["train_stays"]),
                    (
                        "Stays with >=1 valid, unit-compatible measurement by charttime",
                        train_metrics["before_stays"],
                    ),
                    (
                        "Stays with >=1 valid result by storetime",
                        train_metrics["after_stays"],
                    ),
                    (
                        "Measurement-time availability",
                        format_percent(train_metrics["before_stays"], train_metrics["train_stays"]),
                    ),
                    (
                        "Result-time availability",
                        format_percent(train_metrics["after_stays"], train_metrics["train_stays"]),
                    ),
                    (
                        "Net fewer stays available after storetime checks",
                        train_metrics["before_stays"] - train_metrics["after_stays"],
                    ),
                    ("Compatible numeric/unit events before storetime filtering", train_metrics["before_events"]),
                    ("Compatible numeric/unit events after storetime filtering", train_metrics["after_events"]),
                ],
            )
            if train_metrics is not None
            else "TRAIN measurements are unavailable in this DEMO-only run; FULL result-time availability is pending."
        ),
        "",
        "## TRAIN availability for each selected test",
        "",
        markdown_table(
            (
                "Test",
                "Item ID",
                "Dictionary label",
                "Stays before storetime",
                "TRAIN coverage before",
                "Stays after storetime",
                "TRAIN coverage after",
                "Events before",
                "Events after",
            ),
            test_rows,
        ),
        "",
        "## TRAIN unit profile and normalization",
        "",
        (
            markdown_table(
                ("Test", "Expected unit", "Observed TRAIN units (event counts)", "Accepted normalized unit"),
                report_unit_rows(train_units, accepted_units),
            )
            if train_units is not None and accepted_units is not None
            else "No DEMO laboratory events were available for unit profiling."
        ),
        "",
        "Normalization rules: case-insensitive unit strings and whitespace are normalized; "
        "K/uL, 10^3/uL, and 10^9/L are numerically equivalent; mEq/L and mmol/L are treated "
        "as equivalent only for the listed monovalent electrolytes/bicarbonate. No numeric "
        "unit conversion is applied. A unit is admitted only when that canonical unit is "
        "observed in linked TRAIN data. If a test has no compatible TRAIN unit observation, "
        "its values are excluded.",
        "",
        "Plausibility: no clinical range truncation is applied. All finite numeric values with "
        "a compatible unit are retained, including extreme but finite values. NULL and "
        "non-finite numeric values are excluded.",
        "",
        "## Invalid and excluded TRAIN measurements",
        "",
        (
            markdown_table(
                ("Reason", "Measurement/event count"),
                [
                    ("Missing valuenum", quality_metrics["missing_valuenum"]),
                    ("Non-finite valuenum", quality_metrics["nonfinite_valuenum"]),
                    ("Numeric value with missing unit", quality_metrics["missing_unit_for_numeric"]),
                    ("Incompatible, unrecognized, or unobserved unit", quality_metrics["incompatible_or_unobserved_unit"]),
                    ("Missing storetime", quality_metrics["missing_storetime"]),
                    ("storetime earlier than charttime", quality_metrics["storetime_before_charttime"]),
                    ("storetime after intime + 2h cutoff", quality_metrics["storetime_after_cutoff"]),
                ],
            )
            if quality_metrics is not None
            else "TRAIN-specific invalid-measurement counts are pending the FULL run."
        ),
        "",
        "Temporal exclusions in TRAIN",
        "",
        (
            markdown_table(
                ("Excluded timing", "TRAIN event-encounter pair count"),
                [
                    ("charttime before ED intime", temporal_exclusions["before_arrival"]),
                    ("charttime after intime + 2h but by outtime", temporal_exclusions["after_cutoff"]),
                    ("charttime after ED outtime within first 2h", temporal_exclusions["after_departure"]),
                ],
            )
            if temporal_exclusions is not None
            else "TRAIN-specific temporal exclusion counts are pending the FULL run."
        ),
        "",
        "## Link exclusions in TRAIN",
        "",
        (
            markdown_table(
                ("Link check", "Distinct event count"),
                [
                    (
                        "Otherwise time-matched event with missing lab hadm_id for a stay with hadm_id",
                        link_exclusions["missing_lab_hadm_events"],
                    ),
                    (
                        "Ambiguous event matching multiple ED encounters, excluded",
                        link_exclusions["ambiguous_events"],
                    ),
                    (
                        "Non-null lab hadm_id with no exact ED hadm_id match, excluded",
                        link_exclusions["conflicting_hadm_events"],
                    ),
                    (
                        "Resolved TRAIN events assigned to multiple ED stays",
                        link_exclusions["duplicate_assignments"],
                    ),
                ],
            )
            if link_exclusions is not None
            else "TRAIN-specific link exclusion counts are pending the FULL run."
        ),
        "",
        "Exact subject_id + hadm_id linkage takes precedence. Missing laboratory hadm_id "
        "never falls back to subject-only matching for ED stays with hadm_id. Subject-only "
        "linkage is allowed for stays without hadm_id only when the laboratory hadm_id is "
        "also NULL and exactly one ED stay matches the two-hour/outtime window. Any event "
        "linked to more than one encounter is excluded. No laboratory event is duplicated "
        "across stays.",
        "",
        "Feature eligibility requires charttime in the inclusive first-two-hour window, "
        "charttime no later than outtime, non-null storetime, storetime >= charttime, and "
        "storetime no later than intime + 2 hours.",
        "",
        "## Missing-value handling",
        "",
        "Absent numerical `lab_<test>_first` values are IEEE NaN; they are not zero-filled. "
        "`lab_<test>_present`, `lab_any_present`, and `lab_tests_available` are binary/count "
        "indicators. The existing model preprocessor fits numeric imputation parameters only "
        "during TRAIN fitting; no imputation is performed in this feature artifact.",
        "",
        "## Preservation checks and limitations",
        "",
        markdown_table(
            ("Check", "Result"),
            [
                ("S4 cohort rows and unique stay IDs", f"{row_count} rows / {unique_count} unique; expected cohort size {cohort_count}."),
                ("S3 feature equality", "Existing S3 columns are copied directly and checked for value differences; none permitted."),
                ("Cohort, labels, splits", "Existing cohort.parquet and labels.parquet are read-only and unchanged; the S4 output is keyed by existing stay_id and adds no split/label fields."),
                ("Split integrity", "The existing cohort split assignment is consumed unchanged; no split is recomputed."),
                ("TEST", "No TEST distributions, labels, metrics, or model evaluation were read/run."),
                ("Overlapping same-subject windows", "Events matching multiple encounters are excluded; their count is reported above."),
                ("Result-time data", "Missing or chronologically invalid storetime is not treated as available."),
            ],
        ),
        "",
        "## Known limitations",
        "",
        "- DEMO contains no laboratory event source; its S4 laboratory values therefore remain unavailable.",
        "- Troponin I (item 51002) has no eligible compatible TRAIN unit observation and is excluded from numeric selection; Troponin T remains a separate feature.",
        "- Units not observed compatibly in TRAIN are not admitted, even if they occur in another split. No speculative unit conversion or clinical plausibility cutoff is applied.",
        "- The conservative encounter resolver excludes ambiguous overlaps and non-null lab admission IDs without an exact ED admission match; some potentially usable measurements may consequently remain unavailable.",
    ]
    if data_mode == "demo":
        lines.extend(
            [
                "",
                "## DEMO status",
                "",
                (
                    f"DEMO cohort: {cohort_count} stays; {row_count} S4 feature rows. "
                    "The open DEMO archive has no labevents source, so laboratory values "
                    "are unavailable and lab numerical features remain NaN."
                ),
                "",
                "FULL construction remains pending.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## DEMO status",
                "",
                (
                    f"DEMO cohort previously constructed: {demo_summary[0]} stays / "
                    f"{demo_summary[1]} unique S4 rows; no raw DEMO labevents were available."
                    if demo_summary is not None
                    else "DEMO S4 summary unavailable."
                ),
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def build_s4(
    processed_dir: Path,
    data_mode: str,
    report_path: Path | None = None,
) -> Path:
    if data_mode not in {"demo", "full"}:
        raise ValueError("data_mode must be demo or full.")
    report_path = report_path or ROOT / "outputs" / "s4_feature_report.md"
    connection = duckdb.connect(database=":memory:")
    try:
        conversion_status = load_inputs(connection, processed_dir, data_mode)
        validate_whitelist(connection)
        schema = connection.execute("DESCRIBE SELECT * FROM features").fetchall()
        s3_columns = [str(row[0]) for row in schema if row[0] != "stay_id"]
        if any(column.startswith("lab_") for column in s3_columns):
            raise ValueError("Existing features.parquet is not an S3-only input.")
        if "stay_id" not in {str(row[0]) for row in schema}:
            raise ValueError("Existing S3 features lack the stay_id key.")
        cohort_count = int(
            connection.execute("SELECT COUNT(*) FROM cohort").fetchone()[0]
        )
        create_candidate_views(connection)
        if data_mode == "full":
            unit_profiles = observed_train_units(connection)
            accepted = accepted_train_units(unit_profiles)
            create_measurement_views(connection, accepted)
            train_metrics = train_quality_metrics(connection)
            quality_metrics = invalid_measurement_metrics(connection, accepted)
            link_exclusions = count_link_exclusions(connection)
            temporal_exclusions = temporal_exclusion_metrics(connection)
            demo_path = ROOT / "data" / "processed" / "demo" / "features_s4.parquet"
            demo_summary = None
            if demo_path.is_file():
                demo_count = int(
                    connection.execute(
                        f"SELECT COUNT(*) FROM read_parquet({sql_string(str(demo_path))})"
                    ).fetchone()[0]
                )
                demo_unique = int(
                    connection.execute(
                        f"SELECT COUNT(DISTINCT stay_id) FROM read_parquet({sql_string(str(demo_path))})"
                    ).fetchone()[0]
                )
                demo_summary = (demo_count, demo_unique)
        else:
            unit_profiles = None
            accepted = None
            train_metrics = None
            quality_metrics = None
            link_exclusions = None
            temporal_exclusions = None
            demo_summary = None
            create_measurement_views(connection, {test: set() for test in TEST_ITEMIDS})

        feature_rows, unique_count, verified_cohort_count = create_s4_features(
            connection,
            processed_dir,
            s3_columns,
        )
        if verified_cohort_count != cohort_count:
            raise RuntimeError("Cohort row count changed during S4 creation.")

        report = build_report(
            data_mode=data_mode,
            processed_dir=processed_dir,
            conversion_status=conversion_status,
            cohort_count=cohort_count,
            s3_feature_count=len(s3_columns),
            s4_feature_count=len(s3_columns) + len(FEATURE_COLUMNS),
            row_count=feature_rows,
            unique_count=unique_count,
            train_metrics=train_metrics,
            train_units=unit_profiles,
            accepted_units=accepted,
            link_exclusions=link_exclusions,
            quality_metrics=quality_metrics,
            temporal_exclusions=temporal_exclusions,
            demo_summary=demo_summary,
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
    finally:
        connection.close()
    return report_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        choices=("demo", "full"),
        default="demo",
        help="Existing processed dataset to extend (DEMO first, then FULL).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    processed_dir = ROOT / "data" / "processed" / args.data_dir
    report = build_s4(processed_dir, args.data_dir)
    print(f"Wrote {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
