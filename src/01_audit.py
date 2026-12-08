#!/usr/bin/env python3
"""Create a DuckDB-only aggregate audit report for MIMIC-IV-ED data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import duckdb


ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "edstays": "ed",
    "triage": "ed",
    "vitalsign": "ed",
    "diagnosis": "ed",
    "medrecon": "ed",
    "admissions": "hosp",
    "patients": "hosp",
    "diagnoses_icd": "hosp",
    "d_labitems": "hosp",
    "labevents": "hosp",
}
LABEVENT_COLUMNS = (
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
VITAL_COLUMNS = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp")
TRIAGE_COLUMNS = VITAL_COLUMNS + ("pain", "acuity", "chiefcomplaint")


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


def format_percent(numerator: int | float | None, denominator: int | float | None) -> str:
    if numerator is None or denominator is None or denominator == 0:
        return "—"
    return f"{100 * numerator / denominator:.2f}%"


def format_number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def run_query(connection: duckdb.DuckDBPyConnection, query: str) -> list[tuple[Any, ...]]:
    return connection.execute(query).fetchall()


def source_expression(path: Path) -> str:
    return (
        f"read_csv_auto({sql_string(str(path))}, header = true, "
        "sample_size = 20480)"
    )


def convert_tables(
    connection: duckdb.DuckDBPyConnection,
    data_dir: Path,
    processed_dir: Path,
) -> tuple[dict[str, Path], dict[str, str]]:
    parquet_paths: dict[str, Path] = {}
    statuses: dict[str, str] = {}

    for table, area in TABLES.items():
        csv_path = data_dir / area / f"{table}.csv.gz"
        if not csv_path.is_file():
            stale_parquet = processed_dir / f"{table}.parquet"
            if stale_parquet.exists():
                stale_parquet.unlink()
            statuses[table] = "SKIPPED (file not found)"
            continue

        parquet_path = processed_dir / f"{table}.parquet"
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        source_mtime = csv_path.stat().st_mtime
        parquet_is_current = (
            parquet_path.exists()
            and parquet_path.stat().st_mtime >= source_mtime
        )
        parquet_is_valid = False
        if parquet_is_current:
            try:
                schema = table_schema(connection, parquet_path)
                available = {str(row[0]) for row in schema}
                parquet_is_valid = (
                    table != "labevents"
                    or LABEVENT_COLUMNS
                    and all(column in available for column in LABEVENT_COLUMNS)
                )
            except Exception:
                parquet_is_valid = False
        if parquet_is_valid:
            connection.execute(
                f"CREATE OR REPLACE TEMP VIEW {sql_identifier(table)} "
                f"AS SELECT * FROM read_parquet({sql_string(str(parquet_path))})"
            )
            parquet_paths[table] = parquet_path
            statuses[table] = "UNCHANGED (Parquet already current)"
            continue

        if parquet_path.exists():
            parquet_path.unlink()

        source = source_expression(csv_path)
        if table == "labevents":
            projection = ", ".join(sql_identifier(column) for column in LABEVENT_COLUMNS)
            query = f"SELECT {projection} FROM {source}"
        else:
            query = f"SELECT * FROM {source}"
        connection.execute(
            f"COPY ({query}) TO {sql_string(str(parquet_path))} (FORMAT PARQUET)"
        )
        connection.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_identifier(table)} "
            f"AS SELECT * FROM read_parquet({sql_string(str(parquet_path))})"
        )
        parquet_paths[table] = parquet_path
        statuses[table] = "CONVERTED"

    return parquet_paths, statuses


def table_schema(
    connection: duckdb.DuckDBPyConnection, parquet_path: Path
) -> list[tuple[Any, ...]]:
    return run_query(
        connection,
        "DESCRIBE SELECT * FROM "
        f"read_parquet({sql_string(str(parquet_path))})",
    )


def skipped_section(missing_tables: tuple[str, ...]) -> str:
    filenames = ", ".join(f"{table}.csv.gz" for table in missing_tables)
    if filenames:
        return f"SKIPPED (file not found: {filenames})"
    return "SKIPPED (file not found)"


def has_tables(paths: dict[str, Path], required: tuple[str, ...]) -> bool:
    return all(table in paths for table in required)


def section_heading(title: str, content: str) -> str:
    return f"## {title}\n\n{content}"


def audit_edstays(connection: duckdb.DuckDBPyConnection) -> str:
    summary = run_query(
        connection,
        """
        SELECT
            COUNT(*) AS stay_count,
            COUNT(DISTINCT subject_id) AS patient_count,
            COUNT(*) FILTER (WHERE hadm_id IS NOT NULL) AS hadm_count,
            COUNT(*) FILTER (WHERE upper(trim(disposition)) = 'ADMITTED')
                AS admitted_count,
            COUNT(*) FILTER (WHERE upper(trim(disposition)) <> 'ADMITTED'
                              OR disposition IS NULL) AS other_count,
            MIN(EXTRACT(YEAR FROM intime)) AS first_year,
            MAX(EXTRACT(YEAR FROM intime)) AS last_year
        FROM edstays
        """,
    )[0]
    stay_count, patients, hadm_count, admitted, other, first_year, last_year = summary
    rows = [
        ("ED stays", stay_count),
        ("Unique patients", patients),
        ("% with non-null hadm_id", format_percent(hadm_count, stay_count)),
        ("% disposition ADMITTED", format_percent(admitted, stay_count)),
        ("% disposition other (including null)", format_percent(other, stay_count)),
        ("intime year range", f"{first_year}–{last_year}" if first_year else "—"),
    ]
    return markdown_table(("Measure", "Value"), rows)


def audit_triage(connection: duckdb.DuckDBPyConnection) -> str:
    non_null_expressions = ", ".join(
        f"COUNT(*) FILTER (WHERE {sql_identifier(column)} IS NOT NULL) "
        f"AS {sql_identifier(column + '_nonnull')}"
        for column in TRIAGE_COLUMNS
    )
    vital_expressions = ", ".join(
        expression
        for column in VITAL_COLUMNS
        for expression in (
            f"MIN(try_cast({sql_identifier(column)} AS DOUBLE)) "
            f"AS {sql_identifier(column + '_min')}",
            f"MEDIAN(try_cast({sql_identifier(column)} AS DOUBLE)) "
            f"AS {sql_identifier(column + '_median')}",
            f"MAX(try_cast({sql_identifier(column)} AS DOUBLE)) "
            f"AS {sql_identifier(column + '_max')}",
        )
    )
    aggregate = run_query(
        connection,
        f"SELECT COUNT(*) AS row_count, {non_null_expressions}, {vital_expressions} "
        "FROM triage",
    )[0]
    row_count = aggregate[0]
    rows = []
    for index, column in enumerate(TRIAGE_COLUMNS):
        if column in VITAL_COLUMNS:
            vital_index = VITAL_COLUMNS.index(column)
            min_index = 1 + len(TRIAGE_COLUMNS) + 3 * vital_index
            rows.append(
                (
                    column,
                    format_percent(aggregate[index + 1], row_count),
                    format_number(aggregate[min_index]),
                    format_number(aggregate[min_index + 1]),
                    format_number(aggregate[min_index + 2]),
                )
            )
        else:
            rows.append(
                (column, format_percent(aggregate[index + 1], row_count), "—", "—", "—")
            )
    return (
        f"Rows: {row_count}\n\n"
        + markdown_table(
            ("Column", "Non-null", "Min", "Median", "Max"),
            rows,
        )
    )


def audit_plausibility(connection: duckdb.DuckDBPyConnection, table: str) -> str:
    checks = (
        ("heartrate", "20", "250"),
        ("resprate", "4", "70"),
        ("o2sat", "50", "100"),
        ("sbp", "40", "300"),
        ("dbp", "20", "200"),
    )
    expressions = [
        "COUNT(try_cast(temperature AS DOUBLE)) AS temperature_count",
        "COUNT(*) FILTER (WHERE try_cast(temperature AS DOUBLE) < 45) "
        "AS temperature_below_45",
        "COUNT(*) FILTER (WHERE try_cast(temperature AS DOUBLE) >= 45) "
        "AS temperature_atleast_45",
        "COUNT(*) FILTER (WHERE try_cast(temperature AS DOUBLE) >= 45 "
        "AND try_cast(temperature AS DOUBLE) < 80) AS temperature_f_below_80",
        "COUNT(*) FILTER (WHERE try_cast(temperature AS DOUBLE) >= 45 "
        "AND try_cast(temperature AS DOUBLE) > 110) AS temperature_f_above_110",
        "COUNT(*) FILTER (WHERE try_cast(temperature AS DOUBLE) >= 45) "
        "AS temperature_f_denominator",
    ]
    for column, low, high in checks:
        numeric = f"try_cast({sql_identifier(column)} AS DOUBLE)"
        expressions.extend(
            (
                f"COUNT({numeric}) AS {column}_count",
                f"COUNT(*) FILTER (WHERE {numeric} < {low}) AS {column}_below",
                f"COUNT(*) FILTER (WHERE {numeric} > {high}) AS {column}_above",
            )
        )
    values = run_query(
        connection, f"SELECT {', '.join(expressions)} FROM {sql_identifier(table)}"
    )[0]
    rows = [
        (
            "Temperature <45 (likely Celsius)",
            values[1],
            format_percent(values[1], values[0]),
            values[0],
        ),
        (
            "Temperature >=45 (likely Fahrenheit)",
            values[2],
            format_percent(values[2], values[0]),
            values[0],
        ),
        (
            "Temperature Fahrenheit <80 or >110 (among >=45)",
            values[3] + values[4],
            format_percent(values[3] + values[4], values[5]),
            values[5],
        ),
    ]
    offset = 6
    for column, low, high in checks:
        count, below, above = values[offset : offset + 3]
        rows.append(
            (
                f"{column} outside [{low}, {high}]",
                below + above,
                format_percent(below + above, count),
                count,
            )
        )
        offset += 3
    return markdown_table(
        ("Check", "Count", "Percent of denominator", "Non-null denominator"),
        rows,
    )


def audit_vitalsigns(connection: duckdb.DuckDBPyConnection) -> str:
    windows = (1, 2, 3)
    count_expressions = ", ".join(
        f"COUNT(v.charttime) FILTER (WHERE v.charttime >= s.intime "
        f"AND v.charttime <= s.intime + INTERVAL '{hours} hours') "
        f"AS rows_{hours}h"
        for hours in windows
    )
    result = run_query(
        connection,
        f"""
        WITH per_stay AS (
            SELECT s.stay_id, {count_expressions}
            FROM edstays s
            LEFT JOIN vitalsign v ON v.stay_id = s.stay_id
            GROUP BY s.stay_id
        )
        SELECT
            COUNT(*) AS stay_count,
            MEDIAN(rows_1h), QUANTILE_CONT(rows_1h, 0.25),
            QUANTILE_CONT(rows_1h, 0.75),
            COUNT(*) FILTER (WHERE rows_1h >= 1),
            MEDIAN(rows_2h), QUANTILE_CONT(rows_2h, 0.25),
            QUANTILE_CONT(rows_2h, 0.75),
            COUNT(*) FILTER (WHERE rows_2h >= 1),
            MEDIAN(rows_3h), QUANTILE_CONT(rows_3h, 0.25),
            QUANTILE_CONT(rows_3h, 0.75),
            COUNT(*) FILTER (WHERE rows_3h >= 1)
        FROM per_stay
        """,
    )[0]
    stay_count = result[0]
    rows = []
    for index, hours in enumerate(windows):
        offset = 1 + index * 4
        rows.append(
            (
                f"{hours}h",
                format_number(result[offset]),
                format_number(result[offset + 1]),
                format_number(result[offset + 2]),
                format_number(result[offset + 2] - result[offset + 1])
                if result[offset + 1] is not None and result[offset + 2] is not None
                else "—",
                format_percent(result[offset + 3], stay_count),
            )
        )
    return markdown_table(
        ("Window after intime", "Median rows/stay", "Q1", "Q3", "IQR", "Stays with >=1"),
        rows,
    )


def audit_diagnoses(connection: duckdb.DuckDBPyConnection) -> str:
    primary = run_query(
        connection,
        """
        WITH counts AS (
            SELECT
                try_cast(icd_version AS INTEGER) AS icd_version,
                icd_code,
                icd_title,
                COUNT(*) AS diagnosis_count
            FROM diagnosis
            WHERE seq_num = 1
              AND try_cast(icd_version AS INTEGER) IN (9, 10)
            GROUP BY 1, 2, 3
        ), ranked AS (
            SELECT *,
                SUM(diagnosis_count) OVER (PARTITION BY icd_version) AS version_total,
                ROW_NUMBER() OVER (
                    PARTITION BY icd_version ORDER BY diagnosis_count DESC, icd_code
                ) AS rank
            FROM counts
        )
        SELECT icd_version, icd_code, icd_title, diagnosis_count, version_total
        FROM ranked
        WHERE rank <= 40
        ORDER BY icd_version, rank
        """,
    )
    primary_rows = [
        (
            version,
            code,
            title,
            count,
            format_percent(count, total),
        )
        for version, code, title, count, total in primary
    ]
    coverage = run_query(
        connection,
        """
        SELECT
            COUNT(*) AS stay_count,
            COUNT(*) FILTER (
                WHERE NOT EXISTS (
                    SELECT 1 FROM diagnosis d WHERE d.stay_id = s.stay_id
                )
            ) AS no_diagnosis_count
        FROM edstays s
        """,
    )[0]
    years = run_query(
        connection,
        """
        WITH counts AS (
            SELECT
                try_cast(d.icd_version AS INTEGER) AS icd_version,
                EXTRACT(YEAR FROM s.intime) AS intake_year,
                COUNT(DISTINCT s.stay_id) AS stay_count
            FROM edstays s
            JOIN diagnosis d ON d.stay_id = s.stay_id
            WHERE try_cast(d.icd_version AS INTEGER) IN (9, 10)
            GROUP BY 1, 2
        )
        SELECT icd_version, intake_year, stay_count,
            SUM(stay_count) OVER (PARTITION BY icd_version) AS version_total
        FROM counts
        ORDER BY icd_version, intake_year
        """,
    )
    year_rows = [
        (version, year, count, format_percent(count, total))
        for version, year, count, total in years
    ]
    return "\n\n".join(
        (
            "**Top primary diagnoses (`seq_num = 1`), percent within ICD version**\n\n"
            + markdown_table(
                ("ICD version", "ICD code", "ICD title", "Count", "Percent"),
                primary_rows,
            ),
            "**Stays without diagnosis rows**\n\n"
            + markdown_table(
                ("Stays", "No-diagnosis stays", "Percent"),
                [
                    (
                        coverage[0],
                        coverage[1],
                        format_percent(coverage[1], coverage[0]),
                    )
                ],
            ),
            "**Diagnosis-linked stays by intime year and ICD version**\n\n"
            + markdown_table(
                ("ICD version", "Intime year", "Stays", "Percent within version"),
                year_rows,
            ),
        )
    )


def audit_diagnosis_chapters(connection: duckdb.DuckDBPyConnection) -> str:
    chapters = run_query(
        connection,
        """
        WITH primary_diagnoses AS (
            SELECT stay_id, upper(trim(icd_code)) AS code,
                   try_cast(icd_version AS INTEGER) AS version,
                   try_cast(left(regexp_extract(
                       upper(trim(icd_code)), '^([0-9]+)', 1
                   ), 3) AS INTEGER) AS numeric_code
            FROM diagnosis
            WHERE seq_num = 1
              AND try_cast(icd_version AS INTEGER) IN (9, 10)
        ), classified AS (
            SELECT version,
                CASE
                    WHEN version = 10 THEN
                        'ICD-10 ' || coalesce(nullif(left(code, 1), ''), 'Other')
                    WHEN left(code, 1) = 'V' THEN 'ICD-9 V codes'
                    WHEN left(code, 1) = 'E' THEN 'ICD-9 E codes'
                    WHEN numeric_code BETWEEN 1 AND 139
                        THEN 'ICD-9 001-139 infectious'
                    WHEN numeric_code BETWEEN 140 AND 239
                        THEN 'ICD-9 140-239 neoplasms'
                    WHEN numeric_code BETWEEN 240 AND 279
                        THEN 'ICD-9 240-279 endocrine/metabolic'
                    WHEN numeric_code BETWEEN 280 AND 289
                        THEN 'ICD-9 280-289 blood'
                    WHEN numeric_code BETWEEN 290 AND 319
                        THEN 'ICD-9 290-319 mental'
                    WHEN numeric_code BETWEEN 320 AND 389
                        THEN 'ICD-9 320-389 nervous/sensory'
                    WHEN numeric_code BETWEEN 390 AND 459
                        THEN 'ICD-9 390-459 circulatory'
                    WHEN numeric_code BETWEEN 460 AND 519
                        THEN 'ICD-9 460-519 respiratory'
                    WHEN numeric_code BETWEEN 520 AND 579
                        THEN 'ICD-9 520-579 digestive'
                    WHEN numeric_code BETWEEN 580 AND 629
                        THEN 'ICD-9 580-629 genitourinary'
                    WHEN numeric_code BETWEEN 630 AND 679
                        THEN 'ICD-9 630-679 pregnancy'
                    WHEN numeric_code BETWEEN 680 AND 709
                        THEN 'ICD-9 680-709 skin'
                    WHEN numeric_code BETWEEN 710 AND 739
                        THEN 'ICD-9 710-739 musculoskeletal'
                    WHEN numeric_code BETWEEN 780 AND 799
                        THEN 'ICD-9 780-799 symptoms/signs'
                    WHEN numeric_code BETWEEN 800 AND 999
                        THEN 'ICD-9 800-999 injury/poisoning'
                    ELSE 'ICD-9 other/unclassified'
                END AS chapter
            FROM primary_diagnoses
        ), counts AS (
            SELECT version, chapter, COUNT(*) AS diagnosis_count
            FROM classified
            GROUP BY version, chapter
        )
        SELECT version, chapter, diagnosis_count,
            SUM(diagnosis_count) OVER (PARTITION BY version) AS version_total
        FROM counts
        ORDER BY version, chapter
        """,
    )
    symptom_stays = run_query(
        connection,
        """
        SELECT
            COUNT(DISTINCT s.stay_id) AS total_stays,
            COUNT(DISTINCT d.stay_id) FILTER (
                WHERE (try_cast(d.icd_version AS INTEGER) = 10
                       AND upper(trim(d.icd_code)) LIKE 'R%')
                   OR (try_cast(d.icd_version AS INTEGER) = 9
                       AND try_cast(left(regexp_extract(
                           upper(trim(d.icd_code)), '^([0-9]+)', 1
                       ), 3) AS INTEGER) BETWEEN 780 AND 799)
            ) AS symptom_primary_stays
        FROM edstays s
        LEFT JOIN diagnosis d
            ON d.stay_id = s.stay_id AND d.seq_num = 1
        """,
    )[0]
    rows = [
        (version, chapter, count, format_percent(count, total))
        for version, chapter, count, total in chapters
    ]
    return "\n\n".join(
        (
            "Percentages are within each ICD version's primary-diagnosis rows. "
            "ICD-10 groups are by first code letter; ICD-9 uses requested numeric "
            "ranges with V and E codes separate.\n\n"
            + markdown_table(
                ("ICD version", "Chapter / block", "Primary diagnoses", "Percent"),
                rows,
            ),
            "**Stays with a primary symptoms/signs diagnosis (ICD-10 R, ICD-9 780-799)**\n\n"
            + markdown_table(
                ("All ED stays", "Symptoms/signs primary stays", "Percent of stays"),
                [
                    (
                        symptom_stays[0],
                        symptom_stays[1],
                        format_percent(symptom_stays[1], symptom_stays[0]),
                    )
                ],
            ),
        )
    )


def audit_history(connection: duckdb.DuckDBPyConnection) -> str:
    counts = run_query(
        connection,
        """
        SELECT
            COUNT(*) AS stay_count,
            COUNT(*) FILTER (
                WHERE EXISTS (
                    SELECT 1
                    FROM admissions a
                    WHERE a.subject_id = s.subject_id
                      AND a.dischtime < s.intime
                )
            ) AS prior_admission_stays
        FROM edstays s
        """,
    )[0]
    return markdown_table(
        ("ED stays", "With prior admission", "Percent"),
        [(counts[0], counts[1], format_percent(counts[1], counts[0]))],
    )


def audit_disposition_hadm(connection: duckdb.DuckDBPyConnection) -> str:
    rows = run_query(
        connection,
        """
        SELECT coalesce(disposition, '(null)') AS disposition,
            COUNT(*) FILTER (WHERE hadm_id IS NULL) AS hadm_null,
            COUNT(*) FILTER (WHERE hadm_id IS NOT NULL) AS hadm_nonnull,
            COUNT(*) AS total
        FROM edstays
        GROUP BY disposition
        ORDER BY total DESC, disposition
        """,
    )
    return markdown_table(
        ("Disposition", "hadm_id null", "hadm_id non-null", "Total"),
        rows,
    )


def audit_stays_per_patient(connection: duckdb.DuckDBPyConnection) -> str:
    values = run_query(
        connection,
        """
        WITH stays_per_patient AS (
            SELECT subject_id, COUNT(*) AS stay_count
            FROM edstays
            GROUP BY subject_id
        )
        SELECT COUNT(*), AVG(stay_count), MEDIAN(stay_count), MAX(stay_count)
        FROM stays_per_patient
        """,
    )[0]
    return markdown_table(
        ("Patients", "Mean stays/patient", "Median stays/patient", "Max stays/patient"),
        [
            (
                values[0],
                format_number(values[1]),
                format_number(values[2]),
                values[3],
            )
        ],
    )


def audit_labs(connection: duckdb.DuckDBPyConnection) -> str:
    hadm_rows = run_query(
        connection,
        """
        WITH per_stay AS (
            SELECT
                s.stay_id,
                COUNT(l.itemid) FILTER (
                    WHERE l.charttime <= s.intime + INTERVAL '1 hour'
                ) AS labs_1h,
                COUNT(l.itemid) FILTER (
                    WHERE l.charttime <= s.intime + INTERVAL '2 hours'
                ) AS labs_2h,
                COUNT(l.itemid) FILTER (
                    WHERE l.charttime <= s.intime + INTERVAL '3 hours'
                ) AS labs_3h
            FROM edstays s
            LEFT JOIN labevents l
                ON l.subject_id = s.subject_id
               AND l.hadm_id = s.hadm_id
               AND l.charttime >= s.intime
               AND l.charttime <= s.intime + INTERVAL '3 hours'
            WHERE s.hadm_id IS NOT NULL
            GROUP BY s.stay_id
        )
        SELECT
            COUNT(*) AS stay_count,
            COUNT(*) FILTER (WHERE labs_1h >= 1),
            COUNT(*) FILTER (WHERE labs_2h >= 1),
            COUNT(*) FILTER (WHERE labs_3h >= 1)
        FROM per_stay
        """,
    )[0]
    no_hadm_rows = run_query(
        connection,
        """
        WITH per_stay AS (
            SELECT s.stay_id, COUNT(l.itemid) AS lab_count
            FROM edstays s
            LEFT JOIN labevents l
                ON l.subject_id = s.subject_id
               AND l.charttime >= s.intime
               AND l.charttime <= s.outtime
            WHERE s.hadm_id IS NULL
            GROUP BY s.stay_id
        )
        SELECT COUNT(*), COUNT(*) FILTER (WHERE lab_count >= 1)
        FROM per_stay
        """,
    )[0]
    itemids = run_query(
        connection,
        """
        SELECT l.itemid, d.label, COUNT(*) AS lab_count
        FROM edstays s
        JOIN labevents l
            ON l.subject_id = s.subject_id
           AND l.charttime >= s.intime
           AND l.charttime <= s.intime + INTERVAL '2 hours'
           AND (s.hadm_id IS NULL OR l.hadm_id = s.hadm_id)
        LEFT JOIN d_labitems d ON d.itemid = l.itemid
        GROUP BY l.itemid, d.label
        ORDER BY lab_count DESC, l.itemid
        LIMIT 20
        """,
    )
    hadm_table = markdown_table(
        ("Window", "Stays with >=1 lab", "Eligible stays", "Percent"),
        [
            (
                f"{hours}h",
                hadm_rows[index + 1],
                hadm_rows[0],
                format_percent(hadm_rows[index + 1], hadm_rows[0]),
            )
            for index, hours in zip((0, 1, 2), (1, 2, 3))
        ],
    )
    return "\n\n".join(
        (
            "**Stays with hadm_id: linked labs from intime through each cutoff**\n\n"
            + hadm_table,
            "**Stays without hadm_id: subject-linked labs from intime through outtime**\n\n"
            + markdown_table(
                ("Stays without hadm_id", "With >=1 lab", "Percent"),
                [
                    (
                        no_hadm_rows[0],
                        no_hadm_rows[1],
                        format_percent(no_hadm_rows[1], no_hadm_rows[0]),
                    )
                ],
            ),
            "**Most frequent lab itemids in the first 2h**\n\n"
            + markdown_table(("Itemid", "Label", "Lab rows"), itemids),
        )
    )


def build_report(
    connection: duckdb.DuckDBPyConnection,
    data_dir: Path,
    parquet_paths: dict[str, Path],
    statuses: dict[str, str],
) -> str:
    lines = [
        "# MIMIC-IV-ED Data Audit",
        "",
        "Run from the `clinical-agent` directory: `python src/01_audit.py` "
        "(demo input by default). For full data, use "
        "`python src/01_audit.py --data-dir data/raw`.",
        "",
        "Requirements: Python 3.10+ and `duckdb` (install with "
        "`python -m pip install -r requirements.txt`).",
        "",
        f"Input directory: `{data_dir.name}`. Aggregate statistics and schemas only; "
        "no row-level values or chief complaints are included.",
        "",
        "## Table conversion and schemas",
        "",
    ]

    schema_rows: list[tuple[Any, ...]] = []
    for table in TABLES:
        if table not in parquet_paths:
            schema_rows.append((table, statuses[table], "—", "—"))
            continue
        schema = table_schema(connection, parquet_paths[table])
        columns = ", ".join(str(row[0]) for row in schema)
        types = ", ".join(str(row[1]) for row in schema)
        schema_rows.append((table, statuses[table], columns, types))
    lines.append(
        markdown_table(("Table", "Status", "Exact columns", "DuckDB dtypes"), schema_rows)
    )

    sections = (
        ("ED stays", ("edstays",), audit_edstays),
        ("Triage", ("triage",), audit_triage),
        ("Vitalsign timing", ("edstays", "vitalsign"), audit_vitalsigns),
        ("Diagnosis", ("edstays", "diagnosis"), audit_diagnoses),
        ("Prior admission history", ("edstays", "admissions"), audit_history),
    )
    for title, required, audit in sections:
        lines.extend(("", section_heading(title, audit(connection) if has_tables(parquet_paths, required)
                                           else skipped_section(tuple(
                                               table for table in required
                                               if table not in parquet_paths
                                           )))))

    plausibility_sections = (
        ("Triage", "triage"),
        ("Vitalsign", "vitalsign"),
    )
    for label, table in plausibility_sections:
        content = (
            audit_plausibility(connection, table)
            if table in parquet_paths
            else skipped_section((table,))
        )
        lines.extend(("", section_heading(f"Unit and plausibility checks: {label}", content)))

    chapter_tables = ("edstays", "diagnosis")
    chapter_content = (
        audit_diagnosis_chapters(connection)
        if has_tables(parquet_paths, chapter_tables)
        else skipped_section(
            tuple(table for table in chapter_tables if table not in parquet_paths)
        )
    )
    lines.extend(("", section_heading("Primary diagnosis chapters", chapter_content)))

    for title, audit in (
        ("Disposition by hadm_id", audit_disposition_hadm),
        ("ED stays per patient", audit_stays_per_patient),
    ):
        content = (
            audit(connection)
            if "edstays" in parquet_paths
            else skipped_section(("edstays",))
        )
        lines.extend(("", section_heading(title, content)))

    if "labevents" in parquet_paths:
        required_lab_tables = ("edstays", "labevents", "d_labitems")
        if has_tables(parquet_paths, required_lab_tables):
            lab_content = audit_labs(connection)
        else:
            lab_content = skipped_section(
                tuple(table for table in required_lab_tables if table not in parquet_paths)
            )
        lines.extend(("", section_heading("H. Laboratory linkage and availability", lab_content)))

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default="data/raw/demo",
        help="Directory containing ed/ and hosp/ CSV files (default: data/raw/demo)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested_data_dir = Path(args.data_dir)
    data_dir = (
        requested_data_dir.resolve()
        if requested_data_dir.is_absolute()
        else (ROOT / requested_data_dir).resolve()
    )
    dataset_name = "demo" if data_dir.name.lower() == "demo" else "full"
    processed_dir = ROOT / "data" / "processed" / dataset_name
    processed_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs").mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(database=":memory:")
    try:
        parquet_paths, statuses = convert_tables(connection, data_dir, processed_dir)
        report = build_report(connection, data_dir, parquet_paths, statuses)
        report_path = ROOT / "outputs" / "audit_report.md"
        report_path.write_text(report, encoding="utf-8")
    finally:
        connection.close()

    print("Wrote outputs/audit_report.md")


if __name__ == "__main__":
    main()
