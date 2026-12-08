"""Laboratory audit and linkage tests using synthetic aggregate fixtures."""

from __future__ import annotations

import csv
import gzip
import sys
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lab_audit  # noqa: E402


def synthetic_connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(database=":memory:")
    connection.execute(
        """
        CREATE TABLE edstays (
            subject_id BIGINT,
            stay_id BIGINT,
            hadm_id BIGINT,
            intime TIMESTAMP,
            outtime TIMESTAMP
        );
        CREATE TABLE labevents (
            subject_id BIGINT,
            hadm_id BIGINT,
            itemid BIGINT,
            charttime TIMESTAMP,
            valuenum DOUBLE,
            valueuom VARCHAR,
            ref_range_lower DOUBLE,
            ref_range_upper DOUBLE
        );
        CREATE TABLE d_labitems (itemid BIGINT, label VARCHAR, fluid VARCHAR, category VARCHAR);

        INSERT INTO edstays VALUES
            (1, 101, 1001, TIMESTAMP '2020-01-01 10:00:00', TIMESTAMP '2020-01-01 14:00:00'),
            (2, 102, NULL, TIMESTAMP '2020-01-01 11:00:00', TIMESTAMP '2020-01-01 12:30:00'),
            (3, 103, 1003, TIMESTAMP '2020-01-01 12:00:00', TIMESTAMP '2020-01-01 15:00:00');

        INSERT INTO labevents VALUES
            (1, 1001, 500, TIMESTAMP '2020-01-01 09:59:59', 9.0, 'g/dL', 10.0, 16.0),
            (1, 1001, 500, TIMESTAMP '2020-01-01 10:00:00', 12.0, 'g/dL', 10.0, 16.0),
            (1, 1001, 501, TIMESTAMP '2020-01-01 12:00:00', 13.0, 'g/dL', 10.0, 16.0),
            (1, 1001, 501, TIMESTAMP '2020-01-01 12:00:01', 14.0, 'g/dL', 10.0, 16.0),
            (2, NULL, 500, TIMESTAMP '2020-01-01 11:00:00', 11.0, 'g/dL', 10.0, 16.0),
            (2, NULL, 500, TIMESTAMP '2020-01-01 13:00:00', NULL, 'g/dL', 10.0, 16.0),
            (2, NULL, 500, TIMESTAMP '2020-01-01 13:00:01', NULL, 'g/dL', 10.0, 16.0),
            (3, 9999, 500, TIMESTAMP '2020-01-01 12:30:00', 12.0, 'g/dL', 10.0, 16.0);

        INSERT INTO d_labitems VALUES
            (500, 'Hemoglobin', 'Blood', 'Hematology'),
            (501, 'Sodium', 'Blood', 'Chemistry'),
            (502, 'Creatinine, Serum', 'Urine', 'Chemistry'),
            (503, 'Creatinine, Urine', 'Blood', 'Chemistry'),
            (504, 'Hematocrit, CSF', 'Blood', 'Hematology');
        """
    )
    return connection


def test_two_hour_window_excludes_measurements_after_cutoff() -> None:
    connection = synthetic_connection()
    try:
        per_stay = connection.execute(
            """
            SELECT s.stay_id, COUNT(l.itemid) AS lab_count
            FROM edstays s
            LEFT JOIN labevents l
              ON l.subject_id = s.subject_id
             AND (s.hadm_id IS NULL OR l.hadm_id = s.hadm_id)
             AND l.charttime >= s.intime
             AND l.charttime <= s.intime + INTERVAL '2 hours'
            WHERE s.stay_id IN (101, 102, 103)
            GROUP BY s.stay_id
            ORDER BY s.stay_id
            """
        ).fetchall()
        assert per_stay == [(101, 2), (102, 2), (103, 0)]
        statistics = lab_audit.compute_two_hour_statistics(connection)
        assert statistics["overall"] == (3, 2, 2.0, 1.0, 2.0)
        report = lab_audit.audit_two_hour(connection)
        assert "| 0 | 1 | 33.33% |" in report
        assert "| 2-3 | 2 | 66.67% |" in report
    finally:
        connection.close()


def test_encounter_linkage_and_missing_hadm() -> None:
    connection = synthetic_connection()
    try:
        report = lab_audit.audit_linkage(connection)
        assert "Stays with hadm_id" in report
        assert "Stays without hadm_id" in report
        assert "50.00%" in report
        assert "100.00%" in report
        assert "First 2 hours" in report
    finally:
        connection.close()


def test_subgroup_counts_reconcile_with_overall() -> None:
    connection = synthetic_connection()
    try:
        statistics = lab_audit.compute_two_hour_statistics(connection)
        with_hadm = statistics["with_hadm_id"]
        without_hadm = statistics["without_hadm_id"]
        overall = statistics["overall"]
        assert with_hadm[0] + without_hadm[0] == overall[0]
        assert with_hadm[1] + without_hadm[1] == overall[1]
        assert overall[:2] == (3, 2)
    finally:
        connection.close()


def test_linkage_does_not_duplicate_stays() -> None:
    connection = synthetic_connection()
    try:
        result = connection.execute(
            """
            WITH linked AS (
                SELECT s.stay_id, COUNT(l.itemid) AS lab_count
                FROM edstays s
                LEFT JOIN labevents l
                  ON l.subject_id = s.subject_id
                 AND (s.hadm_id IS NULL OR l.hadm_id = s.hadm_id)
                 AND l.charttime >= s.intime
                 AND l.charttime <= s.intime + INTERVAL '2 hours'
                GROUP BY s.stay_id
            )
            SELECT COUNT(*) AS stay_count,
                   COUNT(*) = (SELECT COUNT(*) FROM edstays) AS no_duplicate
            FROM linked
            """
        ).fetchone()
        assert result == (3, True)
    finally:
        connection.close()


def test_nonoverlapping_repeated_patient_stays_link_to_own_time_window() -> None:
    connection = synthetic_connection()
    try:
        connection.execute(
            """
            INSERT INTO edstays VALUES
                (2, 104, NULL, TIMESTAMP '2020-01-01 15:00:00',
                 TIMESTAMP '2020-01-01 17:00:00')
            """
        )
        linked = connection.execute(
            """
            SELECT s.stay_id, COUNT(l.itemid) AS lab_count
            FROM edstays s
            LEFT JOIN labevents l
              ON l.subject_id = s.subject_id
             AND (s.hadm_id IS NULL OR l.hadm_id = s.hadm_id)
             AND l.charttime >= s.intime
             AND l.charttime <= s.intime + INTERVAL '2 hours'
            WHERE s.subject_id = 2
            GROUP BY s.stay_id
            ORDER BY s.stay_id
            """
        ).fetchall()
        assert linked == [(102, 2), (104, 0)]
    finally:
        connection.close()


def test_missing_laboratory_values_are_reported() -> None:
    connection = synthetic_connection()
    try:
        overview, _ = lab_audit.audit_overview(connection)
        assert "Missing valuenum" in overview
        assert "25.00%" in overview
        assert "Non-numeric measurements" in overview
    finally:
        connection.close()


def test_missing_laboratory_file() -> None:
    assert lab_audit.find_labevents_source(Path("/definitely/missing")) is None
    assert lab_audit.find_d_labitems_source(Path("/definitely/missing")) is None


def test_report_refresh_preserves_other_sections_and_replaces_lab_section(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    report_path = output_dir / "audit_report.md"
    report_path.write_text(
        "# Existing report\n\n## Unrelated section\nkeep me\n\n"
        "| labevents | SKIPPED (file not found) | — | — |\n\n"
        "## ED stays per patient\nkeep this too\n\n"
        "## Dataset overview\nstale laboratory block\n\n"
        "## H. Laboratory linkage and availability\nold H\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(lab_audit, "ROOT", tmp_path)
    connection = duckdb.connect(database=":memory:")
    connection.execute(
        """
        CREATE TABLE labevents (
            subject_id BIGINT, hadm_id BIGINT, itemid BIGINT, charttime TIMESTAMP,
            valuenum DOUBLE, valueuom VARCHAR, ref_range_lower DOUBLE,
            ref_range_upper DOUBLE
        )
        """
    )
    try:
        lab_audit.update_audit_report("## Dataset overview\nnew laboratory block", connection)
    finally:
        connection.close()

    refreshed = report_path.read_text(encoding="utf-8")
    assert "## Unrelated section\nkeep me" in refreshed
    assert "## ED stays per patient\nkeep this too" in refreshed
    assert "stale laboratory block" not in refreshed
    assert "new laboratory block" in refreshed
    assert refreshed.count("## H. Laboratory linkage and availability") == 1
    assert "| labevents | READY (Parquet current) |" in refreshed


def test_item_dictionary_linkage(tmp_path: Path) -> None:
    connection = synthetic_connection()
    try:
        top = lab_audit.audit_top_items(connection)
        assert "Hemoglobin" in top
        assert "Sodium" in top

        important = lab_audit.audit_important_tests(connection)
        assert "500: Hemoglobin" in important
        assert "501: Sodium" in important
        assert (
            "| Creatinine | Blood / serum / plasma | 502: Creatinine, Serum |"
            in important
        )
        assert "| Creatinine | Urine | 503: Creatinine, Urine |" in important
        assert "| Hematocrit | CSF | 504: Hematocrit, CSF |" in important
    finally:
        connection.close()


def test_labevents_conversion_retains_only_requested_columns(tmp_path: Path) -> None:
    raw_hosp = tmp_path / "hosp"
    raw_hosp.mkdir()
    source = raw_hosp / "labevents.csv.gz"
    with gzip.open(source, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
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
                "unneeded_column",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "labevent_id": "1",
                "subject_id": "1",
                "hadm_id": "100",
                "itemid": "500",
                "charttime": "2020-01-01 10:00:00",
                "storetime": "2020-01-01 10:15:00",
                "valuenum": "12.0",
                "valueuom": "g/dL",
                "ref_range_lower": "10",
                "ref_range_upper": "16",
                "unneeded_column": "excluded",
            }
        )

    connection = duckdb.connect(database=":memory:")
    try:
        processed = tmp_path / "processed"
        parquet_path, status = lab_audit.convert_labevents(
            connection,
            tmp_path,
            processed,
        )
        assert status == "CONVERTED"
        assert parquet_path is not None
        columns = {
            row[0]
            for row in connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
            ).fetchall()
        }
        assert columns == set(lab_audit.LABEVENT_COLUMNS)

        repeated_path, repeated_status = lab_audit.convert_labevents(
            connection,
            tmp_path,
            processed,
        )
        assert repeated_path == parquet_path
        assert repeated_status == "UNCHANGED (Parquet already current)"
    finally:
        connection.close()
