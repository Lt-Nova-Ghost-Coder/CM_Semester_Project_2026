#!/usr/bin/env python3
"""Build a cutoff-safe ED cohort and aggregate-only cohort audit report."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import duckdb

from agents.icd_classification import (
    CATEGORIES,
    RULE_VERSION,
    category_case,
    rule_checksum,
)


ROOT = Path(__file__).resolve().parents[1]

SPLIT_SEED = 2025
VITALS = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp")
REQUIRED_TABLES = (
    "edstays",
    "diagnosis",
    "triage",
    "vitalsign",
    "patients",
    "admissions",
    "diagnoses_icd",
    "medrecon",
)


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def markdown_cell(value: Any) -> str:
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def markdown_table(headers: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    lines = [
        "| " + " | ".join(markdown_cell(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(markdown_cell(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def format_percent(numerator: int | float, denominator: int | float) -> str:
    if denominator == 0:
        return "—"
    return f"{100 * numerator / denominator:.2f}%"


def format_percent_precise(numerator: int | float, denominator: int | float) -> str:
    if denominator == 0:
        return "—"
    return f"{100 * numerator / denominator:.4f}%"


def format_number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def query(
    connection: duckdb.DuckDBPyConnection, statement: str
) -> list[tuple[Any, ...]]:
    return connection.execute(statement).fetchall()


def clean_vital(column: str, table_alias: str) -> str:
    raw = f"try_cast({table_alias}.{sql_identifier(column)} AS DOUBLE)"
    if column == "temperature":
        fahrenheit = f"CASE WHEN {raw} < 45 THEN ({raw} * 9.0 / 5.0 + 32.0) ELSE {raw} END"
        raw = fahrenheit
    limits = {
        "temperature": (80, 110),
        "heartrate": (20, 250),
        "resprate": (4, 70),
        "o2sat": (50, 100),
        "sbp": (40, 300),
        "dbp": (20, 200),
    }
    low, high = limits[column]
    return (
        f"CASE WHEN {raw} BETWEEN {low} AND {high} THEN {raw} "
        "ELSE CAST('NaN' AS DOUBLE) END"
    )


def assert_required_inputs(processed_dir: Path) -> None:
    missing = [
        f"{table}.parquet"
        for table in REQUIRED_TABLES
        if not (processed_dir / f"{table}.parquet").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required processed Parquet input(s) missing: " + ", ".join(missing)
        )


def register_parquet_views(
    connection: duckdb.DuckDBPyConnection, processed_dir: Path
) -> None:
    for table in REQUIRED_TABLES:
        path = processed_dir / f"{table}.parquet"
        connection.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_identifier(table)} AS "
            f"SELECT * FROM read_parquet({sql_string(str(path))})"
        )


def write_cohort(
    connection: duckdb.DuckDBPyConnection, processed_dir: Path, cutoff_hours: float
) -> tuple[int, int, int]:
    flow = query(
        connection,
        """
        SELECT
            COUNT(*) AS all_stays,
            COUNT(*) FILTER (
                WHERE EXISTS (
                    SELECT 1 FROM diagnosis d WHERE d.stay_id = s.stay_id
                )
            ) AS with_diagnosis,
            COUNT(*) FILTER (
                WHERE EXISTS (
                    SELECT 1 FROM diagnosis d WHERE d.stay_id = s.stay_id
                ) AND upper(trim(coalesce(disposition, ''))) NOT IN (
                    'LEFT WITHOUT BEING SEEN', 'ELOPED'
                )
            ) AS included
        FROM edstays s
        """,
    )[0]
    interval = f"({cutoff_hours!r} * INTERVAL '1 hour')"
    output = processed_dir / "cohort.parquet"
    connection.execute(
        f"""
        COPY (
            SELECT s.stay_id, s.subject_id, s.hadm_id, s.intime, s.outtime,
                s.intime + {interval} AS cutoff_time,
                CASE
                    WHEN hash({SPLIT_SEED}, s.subject_id) % 100 < 70 THEN 'train'
                    WHEN hash({SPLIT_SEED}, s.subject_id) % 100 < 85 THEN 'val'
                    ELSE 'test'
                END AS split
            FROM edstays s
            WHERE EXISTS (
                SELECT 1 FROM diagnosis d WHERE d.stay_id = s.stay_id
            )
              AND upper(trim(coalesce(s.disposition, ''))) NOT IN (
                  'LEFT WITHOUT BEING SEEN', 'ELOPED'
              )
        ) TO {sql_string(str(output))} (FORMAT PARQUET)
        """
    )
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW cohort AS "
        f"SELECT * FROM read_parquet({sql_string(str(output))})"
    )
    split_violations = query(
        connection,
        """
        SELECT COUNT(*) FROM (
            SELECT subject_id
            FROM cohort
            GROUP BY subject_id
            HAVING COUNT(DISTINCT split) > 1
        )
        """,
    )[0][0]
    if split_violations:
        raise RuntimeError("Subject split integrity check failed.")
    return flow


def write_diagnosis_rules(processed_dir: Path) -> None:
    metadata = {
        "rule_version": RULE_VERSION,
        "rule_sha256": rule_checksum(),
        "categories": list(CATEGORIES),
        "fitting_split": "none",
        "data_dependent": False,
        "unknown_or_unsupported_code": "OTHER",
    }
    (processed_dir / "diagnosis_rules.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_labels(
    connection: duckdb.DuckDBPyConnection, processed_dir: Path
) -> None:
    category = category_case("icd_code", "icd_version")
    primary = f"""
        SELECT stay_id, icd_code, icd_version, icd_title,
               {category} AS category,
               row_number() OVER (
                   PARTITION BY stay_id ORDER BY icd_code, icd_version, icd_title
               ) AS primary_rank
        FROM diagnosis
        WHERE seq_num = 1
    """
    connection.execute(
        f"""
        COPY (
            SELECT c.stay_id, coalesce(p.category, 'OTHER') AS category
            FROM cohort c
            LEFT JOIN ({primary}) p
              ON p.stay_id = c.stay_id AND p.primary_rank = 1
        ) TO {sql_string(str(processed_dir / 'labels.parquet'))} (FORMAT PARQUET)
        """
    )
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW labels AS "
        f"SELECT * FROM read_parquet({sql_string(str(processed_dir / 'labels.parquet'))})"
    )


def discover_med_classes(
    connection: duckdb.DuckDBPyConnection,
) -> list[str]:
    rows = query(
        connection,
        f"""
        SELECT m.etcdescription
        FROM medrecon m
        JOIN cohort c ON c.stay_id = m.stay_id
        WHERE c.split = 'train'
          AND m.charttime <= c.cutoff_time
          AND m.etcdescription IS NOT NULL
        GROUP BY m.etcdescription
        ORDER BY COUNT(*) DESC, m.etcdescription
        LIMIT 30
        """,
    )
    return [row[0] for row in rows]


def write_med_class_mapping(
    connection: duckdb.DuckDBPyConnection,
    processed_dir: Path,
    med_classes: list[str],
) -> None:
    output = processed_dir / "home_med_class_mapping.csv"
    selected_values = ", ".join(
        f"({rank}, {sql_string(description)})"
        for rank, description in enumerate(med_classes, start=1)
    )
    if not selected_values:
        selected_values = "(CAST(NULL AS INTEGER), CAST(NULL AS VARCHAR))"
    mapping_query = f"""
        WITH selected(class_rank, etcdescription) AS (
            VALUES {selected_values}
        ), class_counts AS (
            SELECT m.etcdescription, COUNT(*) AS med_count
            FROM medrecon m
            JOIN cohort c ON c.stay_id = m.stay_id
            WHERE c.split = 'train'
              AND m.charttime <= c.cutoff_time
              AND m.etcdescription IS NOT NULL
            GROUP BY m.etcdescription
        )
        SELECT
            'home_med_class_' || lpad(CAST(s.class_rank AS VARCHAR), 2, '0')
                AS feature_column,
            s.etcdescription,
            coalesce(c.med_count, 0) AS med_count
        FROM selected s
        LEFT JOIN class_counts c USING (etcdescription)
        WHERE s.class_rank IS NOT NULL
        ORDER BY s.class_rank
    """
    connection.execute(
        f"COPY ({mapping_query}) TO {sql_string(str(output))} "
        "(FORMAT CSV, HEADER TRUE)"
    )
    connection.execute(
        "CREATE OR REPLACE TEMP VIEW home_med_class_mapping AS "
        f"SELECT * FROM read_csv_auto({sql_string(str(output))}, header = true)"
    )
    mapping_rows = [
        {"feature_column": f"home_med_class_{rank:02d}", "etcdescription": description}
        for rank, description in enumerate(med_classes, start=1)
    ]
    mapping_bytes = json.dumps(
        mapping_rows, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    metadata = {
        "fitting_split": "train",
        "eligibility": "medrecon.charttime <= cohort.cutoff_time and non-null etcdescription",
        "counting_method": "eligible medrecon rows per etcdescription",
        "ranking": ["eligible row count descending", "etcdescription ascending"],
        "top_k": 30,
        "selected_category_count": len(med_classes),
        "mapping_sha256": hashlib.sha256(mapping_bytes).hexdigest(),
        "mapping_file_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (processed_dir / "home_med_class_mapping.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_feature_query(med_classes: list[str]) -> str:
    triage_clean = [
        f"{clean_vital(column, 't')} AS {sql_identifier(column)}"
        for column in VITALS
    ]
    triage_clean.extend(
        (
            "CASE WHEN try_cast(t.pain AS DOUBLE) IS NOT NULL "
            "AND NOT isnan(try_cast(t.pain AS DOUBLE)) "
            "THEN try_cast(t.pain AS DOUBLE) ELSE CAST('NaN' AS DOUBLE) END AS pain",
            "try_cast(t.acuity AS DOUBLE) AS acuity",
            "CASE WHEN t.pain IS NOT NULL AND (try_cast(t.pain AS DOUBLE) IS NULL "
            "OR isnan(try_cast(t.pain AS DOUBLE))) "
            "THEN 1 ELSE 0 END AS pain_non_numeric",
            "lower(nullif(trim(regexp_replace(t.chiefcomplaint, "
            "'\\\\s+', ' ', 'g')), '')) AS chiefcomplaint_clean",
        )
    )
    triage_values = VITALS + ("pain", "acuity")
    triage_aggregates = [
        f"any_value({sql_identifier(column)}) AS {sql_identifier(column)}"
        for column in triage_values
    ]
    triage_aggregates.extend(
        f"CASE WHEN count(*) FILTER (WHERE NOT isnan({sql_identifier(column)})) = 0 "
        f"THEN 1 ELSE 0 END AS {sql_identifier(column + '_missing')}"
        for column in triage_values
    )
    triage_aggregates.extend(
        (
            "max(pain_non_numeric) AS pain_non_numeric",
            "any_value(chiefcomplaint_clean) AS chiefcomplaint_clean",
        )
    )

    vital_aggregates: list[str] = ["count(*) AS n_vitals_rows"]
    for column in VITALS:
        value = sql_identifier(column)
        valid = f"NOT isnan({value})"
        vital_aggregates.extend(
            (
                f"arg_max({value}, charttime) FILTER (WHERE {valid}) "
                f"AS {sql_identifier(column + '_last')}",
                f"min({value}) FILTER (WHERE {valid}) "
                f"AS {sql_identifier(column + '_min')}",
                f"max({value}) FILTER (WHERE {valid}) "
                f"AS {sql_identifier(column + '_max')}",
                f"avg({value}) FILTER (WHERE {valid}) "
                f"AS {sql_identifier(column + '_mean')}",
                f"arg_max({value}, charttime) FILTER (WHERE {valid}) - "
                f"arg_min({value}, charttime) FILTER (WHERE {valid}) "
                f"AS {sql_identifier(column + '_last_minus_first')}",
            )
        )
    vital_stat_columns = tuple(
        f"{column}_{stat}"
        for column in VITALS
        for stat in ("last", "min", "max", "mean", "last_minus_first")
    )
    for column in VITALS:
        valid = f"NOT isnan({sql_identifier(column)})"
        vital_aggregates.extend(
            f"CASE WHEN count(*) FILTER (WHERE {valid}) = 0 THEN 1 ELSE 0 END "
            f"AS {sql_identifier(column + '_' + stat + '_missing')}"
            for stat in ("last", "min", "max", "mean", "last_minus_first")
        )
    med_flags = ", ".join(
        f"max(CASE WHEN m.etcdescription = {sql_string(description)} "
        f"AND m.charttime <= c.cutoff_time THEN 1 ELSE 0 END) "
        f"AS {sql_identifier('home_med_class_' + str(index).zfill(2))}"
        for index, description in enumerate(med_classes, 1)
    )
    med_count = "count(m.stay_id) AS n_home_meds"
    med_aggregate = med_count + (", " + med_flags if med_flags else "")
    history_flags = ", ".join(
        f"max(CASE WHEN category = {sql_string(category)} THEN 1 ELSE 0 END) "
        f"AS {sql_identifier('prior_dx_' + category.lower())}"
        for category in CATEGORIES
    )
    history_flag_select = ", " + history_flags if history_flags else ""
    triage_feature_select = []
    for column in triage_values:
        triage_feature_select.extend(
            (
                f"coalesce(t.{sql_identifier(column)}, CAST('NaN' AS DOUBLE)) "
                f"AS {sql_identifier(column)}",
                f"coalesce(t.{sql_identifier(column + '_missing')}, 1) "
                f"AS {sql_identifier(column + '_missing')}",
            )
        )
    triage_feature_select.extend(
        (
            "coalesce(t.pain_non_numeric, 0) AS pain_non_numeric",
            "t.chiefcomplaint_clean",
        )
    )
    vital_feature_select = []
    for name in vital_stat_columns:
        vital_feature_select.extend(
            (
                f"coalesce(v.{sql_identifier(name)}, CAST('NaN' AS DOUBLE)) "
                f"AS {sql_identifier(name)}",
                f"CASE WHEN v.{sql_identifier(name)} IS NULL OR "
                f"isnan(v.{sql_identifier(name)}) THEN 1 ELSE 0 END "
                f"AS {sql_identifier(name + '_missing')}",
            )
        )
    return f"""
        COPY (
            WITH triage_clean AS (
                SELECT t.stay_id, {', '.join(triage_clean)}
                FROM triage t
                JOIN cohort c ON c.stay_id = t.stay_id
            ), triage_by_stay AS (
                SELECT stay_id, {', '.join(triage_aggregates)}
                FROM triage_clean
                GROUP BY stay_id
            ), vital_clean AS (
                SELECT c.stay_id, v.charttime,
                    {', '.join(f'{clean_vital(column, "v")} AS {sql_identifier(column)}' for column in VITALS)}
                FROM cohort c
                JOIN vitalsign v ON v.stay_id = c.stay_id
                WHERE v.charttime >= c.intime AND v.charttime <= c.cutoff_time
            ), vital_by_stay AS (
                SELECT stay_id, {', '.join(vital_aggregates)}
                FROM vital_clean
                GROUP BY stay_id
            ), prior_admission_counts AS (
                SELECT c.stay_id, count(DISTINCT a.hadm_id) AS n_prior_admissions
                FROM cohort c
                LEFT JOIN admissions a
                  ON a.subject_id = c.subject_id AND a.dischtime < c.intime
                GROUP BY c.stay_id
            ), prior_ed_counts AS (
                SELECT c.stay_id, count(p.stay_id) AS n_prior_ed_stays
                FROM cohort c
                LEFT JOIN edstays p
                  ON p.subject_id = c.subject_id AND p.stay_id <> c.stay_id
                 AND p.outtime < c.intime
                GROUP BY c.stay_id
            ), prior_diagnosis_categories AS (
                SELECT DISTINCT c.stay_id, {category_case('d.icd_code', 'd.icd_version')}
                    AS category
                FROM cohort c
                JOIN admissions a
                  ON a.subject_id = c.subject_id AND a.dischtime < c.intime
                JOIN diagnoses_icd d ON d.hadm_id = a.hadm_id
            ), prior_flags AS (
                SELECT stay_id {history_flag_select}
                FROM prior_diagnosis_categories
                GROUP BY stay_id
            ), meds_by_stay AS (
                SELECT c.stay_id, {med_aggregate}
                FROM cohort c
                LEFT JOIN medrecon m
                  ON m.stay_id = c.stay_id AND m.charttime <= c.cutoff_time
                GROUP BY c.stay_id
            )
            SELECT c.stay_id,
                {', '.join(triage_feature_select)},
                CASE WHEN p.anchor_age IS NULL OR p.anchor_year IS NULL THEN
                    CAST('NaN' AS DOUBLE)
                    ELSE try_cast(p.anchor_age + year(c.intime) - p.anchor_year AS DOUBLE)
                END AS age_at_intime,
                CASE WHEN p.anchor_age IS NULL OR p.anchor_year IS NULL THEN 1 ELSE 0 END
                    AS age_at_intime_missing,
                s.gender, s.arrival_transport,
                coalesce(v.n_vitals_rows, 0) AS n_vitals_rows,
                coalesce(v.n_vitals_rows > 1, false) AS has_any_repeat_vitals,
                {', '.join(vital_feature_select)},
                coalesce(pa.n_prior_admissions, 0) AS n_prior_admissions,
                coalesce(pe.n_prior_ed_stays, 0) AS n_prior_ed_stays,
                {', '.join(f'coalesce(h.{sql_identifier("prior_dx_" + category.lower())}, 0) AS {sql_identifier("prior_dx_" + category.lower())}' for category in CATEGORIES)},
                coalesce(m.n_home_meds, 0) AS n_home_meds
                {', ' + ', '.join(f'coalesce(m.{sql_identifier("home_med_class_" + str(index).zfill(2))}, 0) AS {sql_identifier("home_med_class_" + str(index).zfill(2))}' for index in range(1, len(med_classes) + 1)) if med_classes else ''}
            FROM cohort c
            LEFT JOIN edstays s ON s.stay_id = c.stay_id
            LEFT JOIN triage_by_stay t ON t.stay_id = c.stay_id
            LEFT JOIN patients p ON p.subject_id = c.subject_id
            LEFT JOIN vital_by_stay v ON v.stay_id = c.stay_id
            LEFT JOIN prior_admission_counts pa ON pa.stay_id = c.stay_id
            LEFT JOIN prior_ed_counts pe ON pe.stay_id = c.stay_id
            LEFT JOIN prior_flags h ON h.stay_id = c.stay_id
            LEFT JOIN meds_by_stay m ON m.stay_id = c.stay_id
        ) TO {{features_path}} (FORMAT PARQUET)
    """


def write_features(
    connection: duckdb.DuckDBPyConnection,
    processed_dir: Path,
) -> None:
    med_classes = discover_med_classes(connection)
    write_med_class_mapping(connection, processed_dir, med_classes)
    statement = build_feature_query(med_classes)
    features_path = processed_dir / "features.parquet"
    connection.execute(statement.format(features_path=sql_string(str(features_path))))
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW features AS "
        f"SELECT * FROM read_parquet({sql_string(str(features_path))})"
    )
    row_counts = query(
        connection,
        """
        SELECT COUNT(*), COUNT(DISTINCT stay_id)
        FROM features
        """,
    )[0]
    cohort_count = query(connection, "SELECT COUNT(*) FROM cohort")[0][0]
    if row_counts[0] != cohort_count or row_counts[1] != cohort_count:
        raise RuntimeError("Feature row uniqueness/count check failed.")


def vitals_window_counts(
    connection: duckdb.DuckDBPyConnection,
    stays_table: str,
    cutoff_expression: str,
) -> tuple[int, int, int, int, int, int, int, int]:
    rows = query(
        connection,
        f"""
        WITH per_stay AS (
            SELECT s.stay_id,
                COUNT(v.stay_id) FILTER (
                    WHERE v.charttime > s.intime AND v.charttime <= {cutoff_expression}
                ) AS variant_a,
                COUNT(v.stay_id) FILTER (
                    WHERE v.charttime >= s.intime AND v.charttime <= {cutoff_expression}
                ) AS variant_b,
                COUNT(v.stay_id) FILTER (
                    WHERE v.charttime <= {cutoff_expression}
                ) AS variant_c,
                COUNT(v.stay_id) FILTER (WHERE v.charttime < s.intime) AS pre_intime,
                COUNT(v.stay_id) FILTER (WHERE v.charttime = s.intime) AS at_intime
            FROM {stays_table} s
            LEFT JOIN vitalsign v ON v.stay_id = s.stay_id
            GROUP BY s.stay_id
        )
        SELECT COUNT(*),
            COUNT(*) FILTER (WHERE variant_a > 0),
            COUNT(*) FILTER (WHERE variant_b > 0),
            COUNT(*) FILTER (WHERE variant_c > 0),
            COUNT(*) FILTER (WHERE pre_intime > 0),
            COUNT(*) FILTER (WHERE at_intime > 0),
            COUNT(*) FILTER (WHERE variant_b > 0 AND variant_a = 0),
            COUNT(*) FILTER (WHERE variant_c > 0 AND variant_b = 0)
        FROM per_stay
        """,
    )[0]
    return tuple(int(value) for value in rows)


def build_vitals_window_report(
    connection: duckdb.DuckDBPyConnection,
    cutoff_hours: float,
) -> str:
    cohort_counts = vitals_window_counts(connection, "cohort", "s.cutoff_time")
    all_stay_cutoff = f"s.intime + ({2} * INTERVAL '1 hour')"
    all_stay_counts = vitals_window_counts(
        connection, "edstays", all_stay_cutoff
    )
    cohort_total = cohort_counts[0]
    all_total = all_stay_counts[0]
    configured_cutoff = markdown_table(
        ("Window variant", "Stays with >=1 row", "Cohort stays", "Percent"),
        [
            (
                "(a) intime < charttime <= cutoff",
                cohort_counts[1],
                cohort_total,
                format_percent(cohort_counts[1], cohort_total),
            ),
            (
                "(b) intime <= charttime <= cutoff",
                cohort_counts[2],
                cohort_total,
                format_percent(cohort_counts[2], cohort_total),
            ),
            (
                "(c) charttime <= cutoff (no lower bound)",
                cohort_counts[3],
                cohort_total,
                format_percent(cohort_counts[3], cohort_total),
            ),
        ],
    )
    relative_times = markdown_table(
        ("Relative charttime", "Stays with >=1 row", "Cohort stays", "Percent"),
        [
            (
                "Any charttime < intime",
                cohort_counts[4],
                cohort_total,
                format_percent(cohort_counts[4], cohort_total),
            ),
            (
                "Any charttime = intime",
                cohort_counts[5],
                cohort_total,
                format_percent(cohort_counts[5], cohort_total),
            ),
        ],
    )
    all_stays = markdown_table(
        ("2h window variant", "Stays with >=1 row", "All ED stays", "Percent"),
        [
            (
                variant,
                all_stay_counts[index],
                all_total,
                format_percent(all_stay_counts[index], all_total),
            )
            for variant, index in (
                ("(a)", 1),
                ("(b)", 2),
                ("(c)", 3),
            )
        ],
    )
    lower_bound_gap = all_stay_counts[6]
    no_lower_bound_gap = all_stay_counts[7]
    percentage_gap = (
        100 * lower_bound_gap / all_total if all_total else 0
    )
    no_lower_percentage_gap = (
        100 * no_lower_bound_gap / all_total if all_total else 0
    )
    current_all_stay_variant_b = format_percent(all_stay_counts[2], all_total)
    return "\n\n".join(
        (
            f"For the configured {cutoff_hours:g}h cutoff, the feature window uses "
            "variant (b), inclusive of observations at intime and excluding all later data.",
            configured_cutoff,
            relative_times,
            "For comparison, 01_audit's 2h window uses `charttime >= intime`, so it "
            "matches variant (b). The all-ED-stay comparison is:\n\n" + all_stays,
            (
                f"Variant (b) exceeds (a) by {lower_bound_gap} stays "
                f"({percentage_gap:.2f} percentage points); these additional stays "
                "have an intime-time observation and no row strictly after intime "
                "through the 2h cutoff. Variant (c) exceeds (b) by "
                f"{no_lower_bound_gap} stays ({no_lower_percentage_gap:.2f} "
                "percentage points), which have an earlier-than-intime observation "
                "but none at or after intime within the cutoff. Thus the reported "
                f"71.51% full-data figure matches variant (b). Variant (b) is "
                f"{current_all_stay_variant_b} for this report's input; demo/full "
                "percentages can differ because the dataset and denominator differ. "
                "The cohort percentages also reflect its diagnosis/disposition "
                "exclusions."
            ),
        )
    )


def build_vital_sanity_report(
    connection: duckdb.DuckDBPyConnection,
) -> str:
    rows: list[tuple[Any, ...]] = []
    for source in ("triage", "vitalsign"):
        alias = "t" if source == "triage" else "v"
        from_clause = (
            "triage t JOIN cohort c ON c.stay_id = t.stay_id"
            if source == "triage"
            else "vitalsign v JOIN cohort c ON c.stay_id = v.stay_id "
            "AND v.charttime >= c.intime AND v.charttime <= c.cutoff_time"
        )
        cleaned_expressions = ", ".join(
            f"{clean_vital(column, alias)} AS {sql_identifier(column)}"
            for column in VITALS
        )
        cleaned_expressions += (
            f", CASE WHEN try_cast({alias}.temperature AS DOUBLE) < 45 "
            "THEN 1 ELSE 0 END AS celsius_converted"
        )
        stats_expressions: list[str] = []
        for column in VITALS:
            name = sql_identifier(column)
            stats_expressions.extend(
                (
                    f"min({name}) FILTER (WHERE NOT isnan({name}))",
                    f"quantile_cont({name}, 0.01) FILTER (WHERE NOT isnan({name}))",
                    f"quantile_cont({name}, 0.5) FILTER (WHERE NOT isnan({name}))",
                    f"quantile_cont({name}, 0.99) FILTER (WHERE NOT isnan({name}))",
                    f"max({name}) FILTER (WHERE NOT isnan({name}))",
                )
            )
        stats_expressions.append("coalesce(sum(celsius_converted), 0)")
        values = query(
            connection,
            f"""
            WITH cleaned AS (
                SELECT {cleaned_expressions}
                FROM {from_clause}
            )
            SELECT {', '.join(stats_expressions)}
            FROM cleaned
            """,
        )[0]
        for index, column in enumerate(VITALS):
            offset = index * 5
            conversions = values[-1] if column == "temperature" else 0
            rows.append(
                (
                    source,
                    column,
                    *(format_number(value) for value in values[offset : offset + 5]),
                    conversions,
                )
            )
    return markdown_table(
        (
            "Source",
            "Vital",
            "Min",
            "P1",
            "P50",
            "P99",
            "Max",
            "Celsius->Fahrenheit conversions",
        ),
        rows,
    )


def build_history_med_sanity_report(
    connection: duckdb.DuckDBPyConnection,
    features_schema: list[tuple[Any, ...]],
    cohort_count: int,
) -> tuple[str, str]:
    history_values = query(
        connection,
        """
        SELECT
            avg(n_prior_admissions), median(n_prior_admissions),
            quantile_cont(n_prior_admissions, 0.99),
            count(*) FILTER (WHERE n_prior_admissions > 0),
            avg(n_prior_ed_stays), median(n_prior_ed_stays),
            quantile_cont(n_prior_ed_stays, 0.99),
            count(*) FILTER (WHERE n_prior_ed_stays > 0),
            avg(n_home_meds), median(n_home_meds),
            count(*) FILTER (WHERE n_home_meds > 0)
        FROM features
        """,
    )[0]
    history_table = markdown_table(
        ("Feature", "Mean", "Median", "P99", "Stays >0", "Percent >0"),
        [
            (
                "n_prior_admissions",
                format_number(history_values[0]),
                format_number(history_values[1]),
                format_number(history_values[2]),
                history_values[3],
                format_percent(history_values[3], cohort_count),
            ),
            (
                "n_prior_ed_stays",
                format_number(history_values[4]),
                format_number(history_values[5]),
                format_number(history_values[6]),
                history_values[7],
                format_percent(history_values[7], cohort_count),
            ),
        ],
    )
    meds_table = markdown_table(
        ("Feature", "Mean", "Median", "Stays >0", "Percent >0"),
        [
            (
                "n_home_meds",
                format_number(history_values[8]),
                format_number(history_values[9]),
                history_values[10],
                format_percent(history_values[10], cohort_count),
            )
        ],
    )

    flag_columns = [
        row[0]
        for row in features_schema
        if row[0].startswith("prior_dx_") or row[0].startswith("home_med_class_")
    ]
    expressions = ", ".join(
        f"count(*) FILTER (WHERE {sql_identifier(name)} = 1)"
        for name in flag_columns
    )
    flag_counts = query(
        connection, f"SELECT {expressions} FROM features"
    )[0] if flag_columns else ()
    class_labels = {
        feature_column: label
        for feature_column, label in query(
            connection,
            """
            SELECT feature_column, etcdescription
            FROM home_med_class_mapping
            ORDER BY feature_column
            """,
        )
    }
    prevalence_rows = []
    for index, name in enumerate(flag_columns):
        label = class_labels.get(name, "Prior diagnosis category")
        prevalence_rows.append(
            (
                name,
                label,
                flag_counts[index],
                format_percent(flag_counts[index], cohort_count),
            )
        )
    flags_table = markdown_table(
        ("Flag", "Label", "Stays with value 1", "Percent of stays"),
        prevalence_rows,
    )
    return history_table, meds_table + "\n\n" + flags_table


def build_vitals_rows_distribution(
    connection: duckdb.DuckDBPyConnection,
    cohort_count: int,
) -> str:
    counts = query(
        connection,
        """
        SELECT
            count(*) FILTER (WHERE n_vitals_rows = 0),
            count(*) FILTER (WHERE n_vitals_rows = 1),
            count(*) FILTER (WHERE n_vitals_rows = 2),
            count(*) FILTER (WHERE n_vitals_rows = 3),
            count(*) FILTER (WHERE n_vitals_rows >= 4)
        FROM features
        """,
    )[0]
    return markdown_table(
        ("Vitalsign rows", "Stays", "Percent"),
        [
            (bucket, counts[index], format_percent(counts[index], cohort_count))
            for index, bucket in enumerate(("0", "1", "2", "3", "4+"))
        ],
    )


def build_report(
    connection: duckdb.DuckDBPyConnection,
    flow: tuple[int, int, int],
    cutoff_hours: float,
) -> str:
    cohort_count = query(connection, "SELECT COUNT(*) FROM cohort")[0][0]
    labels_count = query(connection, "SELECT COUNT(*) FROM labels")[0][0]
    features_count = query(connection, "SELECT COUNT(*) FROM features")[0][0]
    cohort_schema = connection.execute("DESCRIBE SELECT * FROM cohort").fetchall()
    labels_schema = connection.execute("DESCRIBE SELECT * FROM labels").fetchall()
    features_schema = connection.execute("DESCRIBE SELECT * FROM features").fetchall()

    flow_table = markdown_table(
        ("Cohort step", "Stays"),
        [
            ("All ED stays", flow[0]),
            ("With at least one diagnosis row", flow[1]),
            ("After excluding specified dispositions", flow[2]),
        ],
    )
    outtime_rows = query(
        connection,
        """
        SELECT
            COUNT(*) FILTER (WHERE outtime < intime + INTERVAL '1 hour'),
            COUNT(*) FILTER (WHERE outtime < intime + INTERVAL '2 hours'),
            COUNT(*) FILTER (WHERE outtime < intime + INTERVAL '3 hours')
        FROM cohort
        """,
    )[0]
    outtime_table = markdown_table(
        ("Cutoff", "Outtime before cutoff", "Percent of cohort"),
        [
            (
                f"{hours}h",
                outtime_rows[index],
                format_percent(outtime_rows[index], cohort_count),
            )
            for index, hours in enumerate((1, 2, 3))
        ],
    )
    class_rows = query(
        connection,
        """
        WITH counts AS (
            SELECT split, category, COUNT(*) AS class_count
            FROM cohort c JOIN labels l USING (stay_id)
            GROUP BY split, category
        ), totals AS (
            SELECT split, COUNT(*) AS split_total FROM cohort GROUP BY split
            UNION ALL
            SELECT 'overall', COUNT(*) FROM cohort
        ), all_counts AS (
            SELECT split, category, class_count FROM counts
            UNION ALL
            SELECT 'overall', category, COUNT(*)
            FROM labels GROUP BY category
        )
        SELECT a.split, a.category, a.class_count, t.split_total
        FROM all_counts a JOIN totals t USING (split)
        ORDER BY CASE a.split WHEN 'overall' THEN 0 WHEN 'train' THEN 1
                              WHEN 'val' THEN 2 ELSE 3 END, a.category
        """,
    )
    class_table = markdown_table(
        ("Split", "Category", "Count", "Percent"),
        [
            (split, category, count, format_percent(count, total))
            for split, category, count, total in class_rows
        ],
    )
    other_count = query(
        connection, "SELECT COUNT(*) FROM labels WHERE category = 'OTHER'"
    )[0][0]
    other_table = markdown_table(
        ("OTHER stays", "Cohort stays", "Percent OTHER"),
        [(other_count, cohort_count, format_percent(other_count, cohort_count))],
    )

    missing_columns = [
        (name, dtype)
        for name, dtype, *_ in features_schema
        if name != "stay_id" and not name.endswith("_missing")
    ]
    missing_expressions = []
    for name, dtype in missing_columns:
        column = sql_identifier(name)
        missing_condition = f"{column} IS NULL"
        if dtype.upper() in ("FLOAT", "DOUBLE", "REAL"):
            missing_condition += f" OR isnan({column})"
        missing_expressions.append(
            f"COUNT(*) FILTER (WHERE {missing_condition}) AS {column}"
        )
    missing_counts = (
        query(connection, f"SELECT {', '.join(missing_expressions)} FROM features")[0]
        if missing_expressions
        else ()
    )
    missing_table = markdown_table(
        ("Feature column", "Missing count", "Missing percent"),
        [
            (
                name,
                missing_counts[index],
                format_percent_precise(missing_counts[index], features_count),
            )
            for index, (name, _) in enumerate(missing_columns)
            if missing_counts[index] > 0
        ],
    )
    if not any(missing_counts[index] > 0 for index in range(len(missing_columns))):
        missing_table = "No non-indicator feature columns have missing values."
    no_vitals = query(
        connection,
        "SELECT COUNT(*) FILTER (WHERE n_vitals_rows = 0) FROM features",
    )[0][0]
    no_vitals_table = markdown_table(
        ("No vitalsign rows in window", "Cohort stays", "Percent"),
        [(no_vitals, cohort_count, format_percent(no_vitals, cohort_count))],
    )
    window_reconciliation = build_vitals_window_report(connection, cutoff_hours)
    vital_sanity = build_vital_sanity_report(connection)
    history_sanity, medication_sanity = build_history_med_sanity_report(
        connection, features_schema, cohort_count
    )
    vitals_distribution = build_vitals_rows_distribution(connection, cohort_count)
    counts_table = markdown_table(
        ("Dataset", "Rows", "Columns"),
        [
            ("cohort", cohort_count, len(cohort_schema)),
            ("labels", labels_count, len(labels_schema)),
            ("features", features_count, len(features_schema)),
        ],
    )

    common_codes_sections = []
    for category in CATEGORIES:
        codes = query(
            connection,
            f"""
            WITH primary_codes AS (
                SELECT stay_id, icd_code, icd_title,
                    row_number() OVER (
                        PARTITION BY stay_id ORDER BY icd_code, icd_version, icd_title
                    ) AS primary_rank
                FROM diagnosis
                WHERE seq_num = 1
            )
            SELECT d.icd_code, d.icd_title, COUNT(*) AS code_count
            FROM primary_codes d
            JOIN cohort c ON c.stay_id = d.stay_id
            JOIN labels l ON l.stay_id = c.stay_id
            WHERE d.primary_rank = 1 AND l.category = {sql_string(category)}
            GROUP BY d.icd_code, d.icd_title
            ORDER BY code_count DESC, d.icd_code
            LIMIT 10
            """,
        )
        common_codes_sections.append(
            f"**{category}**\n\n"
            + markdown_table(("Code", "Title", "Count"), codes)
        )

    columns_note = (
        f"Cohort columns: {len(cohort_schema)}; labels columns: {len(labels_schema)}; "
        f"features columns: {len(features_schema)}. `stay_id` is the feature-table key "
        "and is excluded from feature missingness."
    )
    return "\n\n".join(
        (
            "# ED Cohort and Feature Audit",
            f"Run from `clinical-agent`: `python src/02_cohort_features.py` "
            f"(default demo, {cutoff_hours:g}h cutoff), or select `--data-dir full` "
            "and set `--cutoff-hours N`.",
            "Requirements: Python 3.10+ and DuckDB (`python -m pip install -r requirements.txt`).",
            "Aggregate counts and missingness only; no row-level values, patient free text, "
            "or chief complaints are reported. Code and class labels appear only with "
            "aggregated counts.",
            "## Cohort flow",
            flow_table,
            "## Stay duration relative to cutoff",
            outtime_table,
            "## Label counts and percentages",
            class_table,
            "## OTHER label share",
            other_table,
            "## Feature missingness",
            missing_table,
            "## Vitalsign coverage and window reconciliation",
            no_vitals_table,
            window_reconciliation,
            "## Cleaned vital distributions",
            vital_sanity,
            "## History count sanity checks",
            history_sanity,
            "## Home medication sanity checks and flag prevalence",
            medication_sanity,
            "## Vitalsign row-count distribution",
            vitals_distribution,
            "## Dataset dimensions",
            counts_table,
            "Diagnosis labels and prior-history categories use the deterministic "
            f"`{RULE_VERSION}` classifier (`{rule_checksum()[:16]}`); no observed-code "
            "inventory is fitted from any split.",
            columns_note,
            "## Ten most common primary diagnosis codes by category",
            "\n\n".join(common_codes_sections),
        )
    ) + "\n"


def build_pipeline(
    processed_dir: Path,
    cutoff_hours: float,
    report_path: Path | None = None,
) -> Path:
    if not math.isfinite(cutoff_hours) or cutoff_hours <= 0:
        raise ValueError("--cutoff-hours must be a positive finite number.")
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed data directory not found: {processed_dir}")
    assert_required_inputs(processed_dir)
    connection = duckdb.connect(database=":memory:")
    try:
        register_parquet_views(connection, processed_dir)
        flow = write_cohort(connection, processed_dir, cutoff_hours)
        write_diagnosis_rules(processed_dir)
        write_labels(connection, processed_dir)
        write_features(connection, processed_dir)
        report = build_report(connection, flow, cutoff_hours)
        report_path = report_path or ROOT / "outputs" / "cohort_report.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
    finally:
        connection.close()
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        choices=("demo", "full"),
        default="demo",
        help="Processed data subdirectory to read and write (default: demo)",
    )
    parser.add_argument(
        "--cutoff-hours",
        type=float,
        default=2,
        help="Feature cutoff in hours after intime (default: 2)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_dir = ROOT / "data" / "processed" / args.data_dir
    report_path = build_pipeline(processed_dir, args.cutoff_hours)
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
