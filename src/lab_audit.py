#!/usr/bin/env python3
"""Aggregate-only audit and Parquet conversion for MIMIC-IV labevents."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import duckdb


ROOT = Path(__file__).resolve().parents[1]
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


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def markdown_cell(value: object) -> str:
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def markdown_table(headers: tuple[str, ...], rows: Iterable[tuple[object, ...]]) -> str:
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


def format_number(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def find_labevents_source(data_dir: Path) -> Path | None:
    candidates = (
        data_dir / "hosp" / "labevents.csv.gz",
        data_dir / "hosp" / "labevents.csv",
        data_dir / "hosp" / "labevents.zip",
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def find_d_labitems_source(data_dir: Path) -> Path | None:
    for candidate in (
        data_dir / "hosp" / "d_labitems.csv.gz",
        data_dir / "hosp" / "d_labitems.csv",
    ):
        if candidate.is_file():
            return candidate
    return None


def read_csv_expression(path: Path) -> str:
    if path.suffix.lower() == ".zip":
        raise ValueError("ZIP laboratory sources require CSV member selection; no member was extracted.")
    return (
        f"read_csv_auto({sql_string(str(path))}, header=true, "
        "sample_size=20480)"
    )


def parquet_is_valid(connection: duckdb.DuckDBPyConnection, path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        columns = {
            str(row[0])
            for row in connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet({sql_string(str(path))})"
            ).fetchall()
        }
        return all(column in columns for column in LABEVENT_COLUMNS)
    except Exception:
        return False


def convert_labevents(
    connection: duckdb.DuckDBPyConnection,
    data_dir: Path,
    processed_dir: Path,
) -> tuple[Path | None, str]:
    source = find_labevents_source(data_dir)
    if source is None:
        return None, "SKIPPED (file not found)"

    parquet_path = processed_dir / "labevents.parquet"
    processed_dir.mkdir(parents=True, exist_ok=True)
    if parquet_is_valid(connection, parquet_path):
        if parquet_path.stat().st_mtime >= source.stat().st_mtime:
            connection.execute(
                "CREATE OR REPLACE TEMP VIEW labevents AS "
                f"SELECT * FROM read_parquet({sql_string(str(parquet_path))})"
            )
            return parquet_path, "UNCHANGED (Parquet already current)"

    source_description = connection.execute(
        f"DESCRIBE SELECT * FROM {read_csv_expression(source)}"
    ).fetchall()
    available = {str(row[0]) for row in source_description}
    missing = [column for column in LABEVENT_COLUMNS if column not in available]
    if missing:
        raise ValueError(
            "labevents source is missing retained columns: " + ", ".join(missing)
        )
    projection = ", ".join(sql_identifier(column) for column in LABEVENT_COLUMNS)
    temporary_path = parquet_path.with_suffix(".parquet.tmp")
    try:
        if temporary_path.exists():
            temporary_path.unlink()
        connection.execute(
            f"COPY (SELECT {projection} FROM {read_csv_expression(source)}) "
            f"TO {sql_string(str(temporary_path))} (FORMAT PARQUET)"
        )
        if not parquet_is_valid(connection, temporary_path):
            raise RuntimeError("Converted labevents Parquet failed schema validation.")
        temporary_path.replace(parquet_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    connection.execute(
        "CREATE OR REPLACE TEMP VIEW labevents AS "
        f"SELECT * FROM read_parquet({sql_string(str(parquet_path))})"
    )
    return parquet_path, "CONVERTED"


def load_processed_or_source(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    data_dir: Path,
    processed_dir: Path,
) -> bool:
    parquet_path = processed_dir / f"{table}.parquet"
    if parquet_path.is_file():
        connection.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_identifier(table)} AS "
            f"SELECT * FROM read_parquet({sql_string(str(parquet_path))})"
        )
        return True

    area = "hosp" if table in ("edstays", "admissions", "d_labitems") else "ed"
    if table in ("edstays", "admissions", "d_labitems"):
        area = "hosp" if table != "edstays" else "ed"
    source = data_dir / area / f"{table}.csv.gz"
    if not source.is_file():
        return False
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW {sql_identifier(table)} AS "
        f"SELECT * FROM {read_csv_expression(source)}"
    )
    return True


def schema_table(connection: duckdb.DuckDBPyConnection, table: str) -> str:
    rows = connection.execute(
        f"DESCRIBE SELECT * FROM {sql_identifier(table)}"
    ).fetchall()
    return markdown_table(
        ("Column", "DuckDB dtype"),
        [(str(row[0]), str(row[1])) for row in rows],
    )


def audit_overview(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[str, dict[str, str]]:
    overview = connection.execute(
        """
        SELECT
            COUNT(*) AS event_count,
            COUNT(DISTINCT subject_id) AS subject_count,
            COUNT(DISTINCT hadm_id) AS admission_count,
            COUNT(*) FILTER (WHERE subject_id IS NULL) AS missing_subject,
            COUNT(*) FILTER (WHERE hadm_id IS NULL) AS missing_hadm,
            COUNT(*) FILTER (WHERE itemid IS NULL) AS missing_itemid,
            COUNT(*) FILTER (WHERE charttime IS NULL) AS missing_charttime,
            COUNT(*) FILTER (WHERE valuenum IS NULL) AS missing_valuenum,
            COUNT(*) FILTER (WHERE valueuom IS NULL) AS missing_valueuom,
            COUNT(*) FILTER (WHERE ref_range_lower IS NULL) AS missing_ref_lower,
            COUNT(*) FILTER (WHERE ref_range_upper IS NULL) AS missing_ref_upper,
            COUNT(*) FILTER (WHERE valuenum IS NOT NULL) AS numeric_count,
            COUNT(*) FILTER (WHERE valuenum IS NULL) AS nonnumeric_count
        FROM labevents
        """
    ).fetchone()
    (
        event_count,
        subject_count,
        admission_count,
        missing_subject,
        missing_hadm,
        missing_itemid,
        missing_charttime,
        missing_valuenum,
        missing_valueuom,
        missing_ref_lower,
        missing_ref_upper,
        numeric_count,
        nonnumeric_count,
    ) = overview
    rows = [
        ("Total laboratory events", event_count),
        ("Unique subjects", subject_count),
        ("Unique admissions", admission_count),
        ("Numeric measurements (valuenum present)", numeric_count),
        ("Non-numeric measurements (valuenum missing)", nonnumeric_count),
        ("Missing subject_id", format_percent(missing_subject, event_count)),
        ("Missing hadm_id", format_percent(missing_hadm, event_count)),
        ("Missing itemid", format_percent(missing_itemid, event_count)),
        ("Missing charttime", format_percent(missing_charttime, event_count)),
        ("Missing valuenum", format_percent(missing_valuenum, event_count)),
        ("Missing valueuom", format_percent(missing_valueuom, event_count)),
        ("Missing ref_range_lower", format_percent(missing_ref_lower, event_count)),
        ("Missing ref_range_upper", format_percent(missing_ref_upper, event_count)),
    ]
    data_types = {str(row[0]): str(row[1]) for row in connection.execute(
        "DESCRIBE SELECT * FROM labevents"
    ).fetchall()}
    return (
        markdown_table(("Measure", "Value"), rows),
        data_types,
    )


def audit_top_items(connection: duckdb.DuckDBPyConnection) -> str:
    total = connection.execute("SELECT COUNT(*) FROM labevents").fetchone()[0]
    rows = connection.execute(
        """
        SELECT l.itemid, d.label, COUNT(*) AS event_count
        FROM labevents l
        LEFT JOIN d_labitems d ON d.itemid = l.itemid
        GROUP BY l.itemid, d.label
        ORDER BY event_count DESC, l.itemid
        LIMIT 20
        """
    ).fetchall()
    return markdown_table(
        ("Itemid", "Label", "Events", "Percent"),
        [
            (itemid, label, count, format_percent(count, total))
            for itemid, label, count in rows
        ],
    )


def audit_linkage(connection: duckdb.DuckDBPyConnection) -> str:
    hadm = connection.execute(
        """
        WITH per_stay AS (
            SELECT
                s.stay_id,
                COUNT(l.itemid) FILTER (
                    WHERE l.charttime >= s.intime
                      AND l.charttime <= s.intime + INTERVAL '1 hour'
                ) AS labs_1h,
                COUNT(l.itemid) FILTER (
                    WHERE l.charttime >= s.intime
                      AND l.charttime <= s.intime + INTERVAL '2 hours'
                ) AS labs_2h,
                COUNT(l.itemid) FILTER (
                    WHERE l.charttime >= s.intime
                      AND l.charttime <= s.intime + INTERVAL '3 hours'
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
            COUNT(*) FILTER (WHERE labs_1h >= 1) AS with_1h,
            COUNT(*) FILTER (WHERE labs_2h >= 1) AS with_2h,
            COUNT(*) FILTER (WHERE labs_3h >= 1) AS with_3h
        FROM per_stay
        """
    ).fetchone()

    no_hadm = connection.execute(
        """
        WITH per_stay AS (
            SELECT s.stay_id, COUNT(l.itemid) AS lab_count
            FROM edstays s
            LEFT JOIN labevents l
              ON l.subject_id = s.subject_id
             AND l.charttime >= s.intime
             AND l.charttime <= s.intime + INTERVAL '2 hours'
            WHERE s.hadm_id IS NULL
            GROUP BY s.stay_id
        )
        SELECT
            COUNT(*) AS stay_count,
            COUNT(*) FILTER (WHERE lab_count >= 1) AS with_lab
        FROM per_stay
        """
    ).fetchone()

    return "\n\n".join(
        (
            "**Stays with hadm_id**\n\n"
            + markdown_table(
                ("Window", "Stays with >=1 lab", "Eligible stays", "Percent"),
                [
                    ("1 hour", hadm[1], hadm[0], format_percent(hadm[1], hadm[0])),
                    ("2 hours", hadm[2], hadm[0], format_percent(hadm[2], hadm[0])),
                    ("3 hours", hadm[3], hadm[0], format_percent(hadm[3], hadm[0])),
                ],
            ),
            "**Stays without hadm_id**\n\n"
            + markdown_table(
                ("Window", "Eligible stays", "Stays with >=1 lab", "Percent"),
                [
                    (
                        "First 2 hours",
                        no_hadm[0],
                        no_hadm[1],
                        format_percent(no_hadm[1], no_hadm[0]),
                    )
                ],
            ),
        )
    )


def compute_two_hour_statistics(
    connection: duckdb.DuckDBPyConnection,
) -> dict[str, tuple[int, int, float | None, float | None, float | None]]:
    rows = connection.execute(
        """
        WITH per_stay AS (
            SELECT
                s.stay_id,
                CASE WHEN s.hadm_id IS NULL THEN 'without_hadm_id'
                     ELSE 'with_hadm_id' END AS subgroup,
                COUNT(l.itemid) AS lab_count
            FROM edstays s
            LEFT JOIN labevents l
              ON l.subject_id = s.subject_id
             AND (s.hadm_id IS NULL OR l.hadm_id = s.hadm_id)
             AND l.charttime >= s.intime
             AND l.charttime <= s.intime + INTERVAL '2 hours'
            GROUP BY s.stay_id, subgroup
        ),
        grouped AS (
            SELECT
                CASE WHEN GROUPING(subgroup) = 1 THEN 'overall'
                     ELSE subgroup END AS subgroup,
                COUNT(*) AS eligible_stays,
                COUNT(*) FILTER (WHERE lab_count >= 1) AS stays_with_lab,
                MEDIAN(lab_count) AS median_events,
                QUANTILE_CONT(lab_count, 0.25) AS q1,
                QUANTILE_CONT(lab_count, 0.75) AS q3
            FROM per_stay
            GROUP BY GROUPING SETS ((subgroup), ())
        )
        SELECT subgroup, eligible_stays, stays_with_lab,
               median_events, q1, q3
        FROM grouped
        """
    ).fetchall()
    return {
        str(subgroup): (eligible, with_lab, median, q1, q3)
        for subgroup, eligible, with_lab, median, q1, q3 in rows
    }


def audit_two_hour(
    connection: duckdb.DuckDBPyConnection,
) -> str:
    statistics = compute_two_hour_statistics(connection)
    with_hadm = statistics["with_hadm_id"]
    without_hadm = statistics["without_hadm_id"]
    overall = statistics["overall"]
    if (
        with_hadm[0] + without_hadm[0] != overall[0]
        or with_hadm[1] + without_hadm[1] != overall[1]
    ):
        raise AssertionError("Two-hour subgroup totals do not reconcile to overall stays.")

    distribution_rows = connection.execute(
        """
        WITH per_stay AS (
            SELECT s.stay_id, COUNT(l.itemid) AS lab_count
            FROM edstays s
            LEFT JOIN labevents l
              ON l.subject_id = s.subject_id
             AND (s.hadm_id IS NULL OR l.hadm_id = s.hadm_id)
             AND l.charttime >= s.intime
             AND l.charttime <= s.intime + INTERVAL '2 hours'
            GROUP BY s.stay_id
        )
        SELECT
            CASE
                WHEN lab_count = 0 THEN '0'
                WHEN lab_count = 1 THEN '1'
                WHEN lab_count BETWEEN 2 AND 3 THEN '2-3'
                WHEN lab_count BETWEEN 4 AND 10 THEN '4-10'
                ELSE '>10'
            END AS event_bucket,
            COUNT(*) AS stays
        FROM per_stay
        GROUP BY event_bucket
        ORDER BY CASE event_bucket
            WHEN '0' THEN 0 WHEN '1' THEN 1 WHEN '2-3' THEN 2
            WHEN '4-10' THEN 3 ELSE 4 END
        """
    ).fetchall()

    common = connection.execute(
        """
        SELECT l.itemid, d.label, COUNT(*) AS event_count
        FROM edstays s
        JOIN labevents l
          ON l.subject_id = s.subject_id
         AND l.charttime >= s.intime
         AND l.charttime <= s.intime + INTERVAL '2 hours'
         AND (
             (s.hadm_id IS NOT NULL AND l.hadm_id = s.hadm_id)
             OR s.hadm_id IS NULL
         )
        LEFT JOIN d_labitems d ON d.itemid = l.itemid
        GROUP BY l.itemid, d.label
        ORDER BY event_count DESC, l.itemid
        LIMIT 20
        """
    ).fetchall()

    total_stays = overall[0]
    subgroup_rows = [
        ("With hadm_id", with_hadm[0], with_hadm[1], format_percent(with_hadm[1], with_hadm[0])),
        ("Without hadm_id", without_hadm[0], without_hadm[1], format_percent(without_hadm[1], without_hadm[0])),
        ("Overall", overall[0], overall[1], format_percent(overall[1], overall[0])),
    ]
    distribution = [
        (bucket, count, format_percent(count, total_stays))
        for bucket, count in distribution_rows
    ]
    return "\n\n".join(
        (
            "**Availability by linkage subgroup (first 2 hours)**\n\n"
            + markdown_table(
                ("Subgroup", "Eligible stays", "Stays with >=1 lab", "Percent"),
                subgroup_rows,
            ),
            markdown_table(
                ("Measure", "Value"),
                [
                    ("% ED stays with >=1 lab", format_percent(overall[1], overall[0])),
                    ("Median lab events per ED stay", format_number(overall[2])),
                    ("Lab event count Q1", format_number(overall[3])),
                    ("Lab event count Q3", format_number(overall[4])),
                ],
            ),
            "**Distribution of lab event counts in the first 2h**\n\n"
            + markdown_table(("Events per stay", "Stays", "Percent"), distribution),
            "**Most commonly available lab tests in the first 2h**\n\n"
            + markdown_table(
                ("Itemid", "Label", "Events"),
                [(itemid, label, count) for itemid, label, count in common],
            ),
        )
    )


def audit_important_tests(connection: duckdb.DuckDBPyConnection) -> str:
    patterns = (
        ("Hemoglobin", "lower(label) IN ('hemoglobin', 'hemoglobin, calculated')"),
        ("Hematocrit", "lower(label) LIKE '%hematocrit%'"),
        (
            "White blood cell count",
            "lower(label) IN ('wbc count', 'white blood cells', 'wbc')",
        ),
        ("Platelets", "lower(label) IN ('platelet count', 'platelets')"),
        ("Sodium", "lower(label) LIKE '%sodium%'"),
        ("Potassium", "lower(label) LIKE '%potassium%'"),
        ("Chloride", "lower(label) LIKE '%chloride%'"),
        ("Bicarbonate", "(lower(label) LIKE '%bicarbonate%' OR lower(label) LIKE '%carbon dioxide%')"),
        ("BUN", "(lower(label) LIKE '%urea nitrogen%' OR lower(label) = 'bun')"),
        (
            "Creatinine",
            "(lower(label) LIKE 'creatinine%' OR lower(label) IN "
            "('urine creatinine', 'urine  creatinine')) "
            "AND lower(label) NOT LIKE '%clearance%' "
            "AND lower(label) NOT LIKE '%ratio%' "
            "AND lower(label) NOT LIKE '24 hr%'",
        ),
        ("Glucose", "lower(label) LIKE '%glucose%'"),
        (
            "Lactate",
            "(lower(label) = 'lactate' OR lower(label) LIKE 'lactate, %') "
            "AND lower(label) NOT LIKE '%dehydrogenase%'",
        ),
        ("Troponin", "lower(label) LIKE '%troponin%'"),
    )
    dictionary_rows: dict[str, list[tuple[int, str, str]]] = {}
    all_itemids: set[int] = set()
    for test_name, predicate in patterns:
        matches = connection.execute(
            f"SELECT itemid, label, fluid FROM d_labitems WHERE {predicate} "
            "ORDER BY itemid"
        ).fetchall()
        converted = [
            (int(itemid), str(label), str(fluid or ""))
            for itemid, label, fluid in matches
        ]
        dictionary_rows[test_name] = converted
        all_itemids.update(itemid for itemid, _, _ in converted)

    if not all_itemids:
        return markdown_table(
            ("Test", "Specimen group", "Dictionary itemids / labels", "Events"),
            [],
        )
    itemid_sql = ", ".join(str(itemid) for itemid in sorted(all_itemids))
    event_counts = dict(
        connection.execute(
            f"""
            SELECT itemid, COUNT(*) AS event_count
            FROM labevents
            WHERE itemid IN ({itemid_sql})
            GROUP BY itemid
            """
        ).fetchall()
    )
    result_rows: list[tuple[object, ...]] = []
    for test_name, matches in dictionary_rows.items():
        grouped: dict[str, list[tuple[int, str, int]]] = {}
        for itemid, label, fluid in matches:
            label_lower = label.lower()
            fluid_lower = fluid.lower()
            if "urine" in label_lower:
                specimen = "Urine"
            elif "csf" in label_lower or "cerebrospinal" in label_lower:
                specimen = "CSF"
            elif any(
                marker in label_lower
                for marker in ("ascites", "body fluid", "pleural", "joint fluid", "stool")
            ):
                specimen = "Other body fluid / stool"
            elif any(
                marker in label_lower
                for marker in ("whole blood", "blood", "serum", "plasma")
            ):
                specimen = "Blood / serum / plasma"
            elif fluid_lower == "urine":
                specimen = "Urine"
            elif fluid_lower == "cerebrospinal fluid":
                specimen = "CSF"
            elif fluid_lower in {
                "ascites", "other body fluid", "pleural", "joint fluid", "stool"
            }:
                specimen = "Other body fluid / stool"
            elif fluid_lower == "blood":
                specimen = "Blood / serum / plasma"
            elif fluid_lower in {"bone marrow", "fluid"}:
                specimen = "Other specimen"
            else:
                specimen = f"Other / unspecified ({fluid or 'no fluid label'})"
            grouped.setdefault(specimen, []).append(
                (itemid, label, int(event_counts.get(itemid, 0)))
            )
        if not grouped:
            result_rows.append((test_name, "No dictionary label match", "—", 0))
        for specimen, entries in grouped.items():
            mapping = "; ".join(
                f"{itemid}: {label}" for itemid, label, _ in entries
            )
            total_events = sum(count for _, _, count in entries)
            result_rows.append(
                (test_name, specimen, mapping, total_events)
            )
    return markdown_table(
        ("Test", "Specimen group", "Dictionary itemids / labels", "Events"),
        result_rows,
    )


def update_audit_report(
    section: str,
    connection: duckdb.DuckDBPyConnection,
) -> None:
    report_path = ROOT / "outputs" / "audit_report.md"
    existing = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
    schema = connection.execute(
        "DESCRIBE SELECT * FROM labevents"
    ).fetchall()
    columns = ", ".join(str(row[0]) for row in schema)
    types = ", ".join(str(row[1]) for row in schema)
    lines = existing.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| labevents |"):
            lines[index] = (
                f"| labevents | READY (Parquet current) | {columns} | {types} |"
            )
            break
    existing = "\n".join(lines)
    heading = "## H. Laboratory linkage and availability"
    start = existing.find(heading)
    if start >= 0:
        patient_heading = existing.find("## ED stays per patient")
        stale_lab_block = (
            existing.find("\n## Dataset overview", patient_heading)
            if patient_heading >= 0
            else -1
        )
        if stale_lab_block >= 0 and stale_lab_block < start:
            existing = existing[:stale_lab_block] + existing[start:]
            start = existing.find(heading)
        existing = existing[:start].rstrip()
    if existing:
        existing = existing.rstrip() + "\n\n"
    report_path.write_text(
        existing + heading + "\n\n" + section.rstrip() + "\n",
        encoding="utf-8",
    )


def build_lab_report(connection: duckdb.DuckDBPyConnection) -> str:
    overview, data_types = audit_overview(connection)
    stats = compute_two_hour_statistics(connection)
    hadm_stats = stats["with_hadm_id"]
    no_hadm_stats = stats["without_hadm_id"]
    overall_stats = stats["overall"]
    overlapping_window_pairs = connection.execute(
        """
        SELECT COUNT(*)
        FROM edstays a
        JOIN edstays b
          ON a.subject_id = b.subject_id
         AND a.stay_id < b.stay_id
         AND b.intime <= a.intime + INTERVAL '2 hours'
         AND a.intime <= b.intime + INTERVAL '2 hours'
        """
    ).fetchone()[0]
    lines = [
        "# Laboratory Linkage and Availability",
        "",
        "## Dataset overview",
        "",
        overview,
        "",
        "**Available columns and data types**",
        "",
        markdown_table(
            ("Column", "DuckDB dtype"),
            [(column, data_types[column]) for column in LABEVENT_COLUMNS],
        ),
        "",
        "## Laboratory test distribution",
        "",
        "**20 most frequent itemids**",
        "",
        audit_top_items(connection),
        "",
        "## Laboratory linkage",
        "",
        audit_linkage(connection),
        "",
        "## Two-hour availability",
        "",
        audit_two_hour(connection),
        "",
        "## Important laboratory tests",
        "",
        "Dictionary matches are grouped by explicit specimen terms in the label; "
        "otherwise `d_labitems.fluid` is used. Item IDs and labels are retained "
        "separately by specimen group. These are audit mappings only, not S4 features.",
        "",
        audit_important_tests(connection),
        "",
        "## Time and linkage validation",
        "",
        markdown_table(
            ("Check", "Result"),
            [
                ("Measurement time", "charttime is used."),
                ("Two-hour window", "Inclusive bounds: charttime >= intime and charttime <= intime + 2 hours."),
                ("ED stay linkage", "Rows are grouped by unique stay_id; no duplicate stays are emitted."),
                ("Missing hadm_id", "Linked by subject_id within the same inclusive first-two-hour window; no outtime substitution."),
                (
                    "Subgroup reconciliation",
                    f"{hadm_stats[0]} + {no_hadm_stats[0]} = {overall_stats[0]} "
                    "eligible stays; "
                    f"{hadm_stats[1]} + {no_hadm_stats[1]} = {overall_stats[1]} "
                    f"stays with labs ({format_percent(overall_stats[1], overall_stats[0])} overall).",
                ),
                (
                    "Same-subject overlapping first-two-hour windows",
                    f"{overlapping_window_pairs} stay pairs have overlapping windows; "
                    "for such overlaps, subject_id-only links cannot identify which encounter generated a lab. "
                    "No patient identifiers are reported.",
                ),
            ],
        ),
    ]
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="Root raw data directory containing ed/ and hosp/",
    )
    return parser


def main() -> None:
    args = parse_args().parse_args()
    data_dir = (ROOT / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir).resolve()
    full_processed = ROOT / "data" / "processed" / "full"
    full_processed.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(database=":memory:")
    try:
        parquet_path, status = convert_labevents(connection, data_dir, full_processed)
        if parquet_path is None:
            lab_section = "SKIPPED (file not found)"
            lab_report = (
                "# Laboratory Linkage and Availability\n\n"
                "SKIPPED (file not found)\n"
            )
        else:
            if not load_processed_or_source(connection, "edstays", data_dir, full_processed):
                raise FileNotFoundError("ED stays parquet or data/raw/ed/edstays.csv.gz is required.")
            if not load_processed_or_source(connection, "d_labitems", data_dir, full_processed):
                raise FileNotFoundError("d_labitems parquet or data/raw/hosp/d_labitems.csv.gz is required.")
            lab_report = build_lab_report(connection)
            lab_section = "\n".join(lab_report.splitlines()[2:])

        (ROOT / "outputs").mkdir(parents=True, exist_ok=True)
        (ROOT / "outputs" / "lab_audit_report.md").write_text(
            lab_report + f"\nParquet conversion: {status}\n",
            encoding="utf-8",
        )
        if parquet_path is not None:
            update_audit_report(lab_section, connection)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
