"""Synthetic tests for the S4 laboratory feature extension."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import math
import sys
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location(
    "s4_features", ROOT / "src" / "08_s4_features.py"
)
assert SPEC is not None and SPEC.loader is not None
s4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s4)


def create_tables(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE TABLE cohort (
            stay_id BIGINT, subject_id BIGINT, split VARCHAR
        );
        CREATE TABLE edstays (
            subject_id BIGINT, stay_id BIGINT, hadm_id BIGINT,
            intime TIMESTAMP, outtime TIMESTAMP
        );
        CREATE TABLE labevents (
            labevent_id BIGINT, subject_id BIGINT, hadm_id BIGINT,
            itemid BIGINT, charttime TIMESTAMP, storetime TIMESTAMP,
            valuenum DOUBLE, valueuom VARCHAR,
            ref_range_lower DOUBLE, ref_range_upper DOUBLE
        );
        """
    )


def add_stay(
    connection: duckdb.DuckDBPyConnection,
    stay_id: int,
    subject_id: int,
    hadm_id: int | None,
    intime: str,
    outtime: str,
    split: str = "train",
) -> None:
    connection.execute(
        "INSERT INTO edstays VALUES (?, ?, ?, ?, ?)",
        [subject_id, stay_id, hadm_id, intime, outtime],
    )
    connection.execute(
        "INSERT INTO cohort VALUES (?, ?, ?)",
        [stay_id, subject_id, split],
    )


def add_event(
    connection: duckdb.DuckDBPyConnection,
    event_id: int,
    subject_id: int,
    hadm_id: int | None,
    itemid: int,
    charttime: str,
    storetime: str | None,
    value: float | None,
    unit: str | None = "g/dL",
) -> None:
    connection.execute(
        """
        INSERT INTO labevents VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
        """,
        [
            event_id,
            subject_id,
            hadm_id,
            itemid,
            charttime,
            storetime,
            value,
            unit,
        ],
    )


def prepare_measurement_views(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    s4.create_candidate_views(connection)
    observed = s4.observed_train_units(connection)
    s4.create_measurement_views(connection, s4.accepted_train_units(observed))


def test_inclusive_window_and_result_time_cutoff() -> None:
    connection = duckdb.connect(database=":memory:")
    try:
        create_tables(connection)
        add_stay(
            connection,
            101,
            1,
            1001,
            "2020-01-01 10:00:00",
            "2020-01-01 14:00:00",
        )
        add_event(connection, 1, 1, 1001, 51222, "2020-01-01 09:59:59", "2020-01-01 10:00:00", 9.0)
        add_event(connection, 2, 1, 1001, 51222, "2020-01-01 10:00:00", "2020-01-01 10:00:00", 10.0)
        add_event(connection, 3, 1, 1001, 51222, "2020-01-01 12:00:00", "2020-01-01 12:00:00", 12.0)
        add_event(connection, 4, 1, 1001, 51222, "2020-01-01 12:00:01", "2020-01-01 12:00:01", 13.0)
        add_event(connection, 5, 1, 1001, 51222, "2020-01-01 11:00:00", "2020-01-01 12:00:01", 14.0)
        add_event(connection, 6, 1, 1001, 51222, "2020-01-01 11:00:00", None, 15.0)
        add_event(connection, 7, 1, 1001, 51222, "2020-01-01 11:00:00", "2020-01-01 10:59:59", 16.0)
        prepare_measurement_views(connection)
        assert connection.execute(
            "SELECT COUNT(*) FROM s4_valid_measurements"
        ).fetchone()[0] == 5
        assert connection.execute(
            "SELECT COUNT(*) FROM s4_result_available"
        ).fetchone()[0] == 2
        assert connection.execute(
            "SELECT COUNT(*) FROM s4_result_available WHERE charttime = intime + INTERVAL '2 hours'"
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_admission_linkage_and_no_subject_only_fallback() -> None:
    connection = duckdb.connect(database=":memory:")
    try:
        create_tables(connection)
        add_stay(connection, 101, 1, 1001, "2020-01-01 10:00:00", "2020-01-01 14:00:00")
        add_stay(connection, 102, 2, None, "2020-01-01 11:00:00", "2020-01-01 14:00:00")
        add_event(connection, 1, 1, 1001, 51222, "2020-01-01 10:10:00", "2020-01-01 10:15:00", 11.0)
        add_event(connection, 2, 1, None, 51222, "2020-01-01 10:20:00", "2020-01-01 10:25:00", 12.0)
        add_event(connection, 3, 1, 9999, 51222, "2020-01-01 10:30:00", "2020-01-01 10:35:00", 13.0)
        add_event(connection, 4, 2, None, 51222, "2020-01-01 11:10:00", "2020-01-01 11:15:00", 14.0)
        add_event(connection, 5, 2, 9999, 51222, "2020-01-01 11:20:00", "2020-01-01 11:25:00", 15.0)
        prepare_measurement_views(connection)
        resolved = connection.execute(
            "SELECT labevent_id, stay_id FROM s4_resolved_events ORDER BY labevent_id"
        ).fetchall()
        assert resolved == [(1, 101), (4, 102)]
        assert connection.execute(
            "SELECT COUNT(*) = COUNT(DISTINCT labevent_id) FROM s4_resolved_events"
        ).fetchone()[0]
    finally:
        connection.close()


def test_overlapping_encounters_are_excluded_but_exact_admission_wins() -> None:
    connection = duckdb.connect(database=":memory:")
    try:
        create_tables(connection)
        add_stay(connection, 201, 2, None, "2020-01-01 10:00:00", "2020-01-01 13:00:00")
        add_stay(connection, 202, 2, None, "2020-01-01 10:30:00", "2020-01-01 13:30:00")
        add_stay(connection, 203, 3, 3003, "2020-01-01 10:00:00", "2020-01-01 13:00:00")
        add_stay(connection, 204, 3, 3004, "2020-01-01 10:30:00", "2020-01-01 13:30:00")
        add_event(connection, 1, 2, None, 51222, "2020-01-01 11:00:00", "2020-01-01 11:10:00", 10.0)
        add_event(connection, 2, 3, 3004, 51222, "2020-01-01 11:00:00", "2020-01-01 11:10:00", 11.0)
        prepare_measurement_views(connection)
        assert connection.execute(
            "SELECT labevent_id, stay_id FROM s4_resolved_events ORDER BY labevent_id"
        ).fetchall() == [(2, 204)]
        assert connection.execute(
            "SELECT COUNT(*) FROM s4_resolutions WHERE temporal_match_count > 1"
        ).fetchone()[0] == 2
    finally:
        connection.close()


def test_invalid_or_missing_measurements_and_unit_compatibility() -> None:
    assert s4.unit_is_compatible("sodium", " mmol/L ")
    assert s4.unit_is_compatible("wbc", "K/uL")
    assert not s4.unit_is_compatible("hemoglobin", "mmol/L")
    assert not s4.unit_is_compatible("troponin_i", "ng/L")

    connection = duckdb.connect(database=":memory:")
    try:
        create_tables(connection)
        add_stay(connection, 101, 1, 1001, "2020-01-01 10:00:00", "2020-01-01 14:00:00")
        add_event(connection, 1, 1, 1001, 51222, "2020-01-01 10:10:00", "2020-01-01 10:15:00", None)
        add_event(connection, 2, 1, 1001, 51222, "2020-01-01 10:20:00", "2020-01-01 10:25:00", 12.0, "mmol/L")
        add_event(connection, 3, 1, 1001, 51222, "2020-01-01 10:30:00", "2020-01-01 10:35:00", float("inf"))
        prepare_measurement_views(connection)
        assert connection.execute(
            "SELECT COUNT(*) FROM s4_result_available"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_dictionary_validation_rejects_mismapped_item() -> None:
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            "CREATE TABLE d_labitems(itemid BIGINT, label VARCHAR, fluid VARCHAR)"
        )
        connection.executemany(
            "INSERT INTO d_labitems VALUES (?, ?, 'Blood')",
            [
                (itemid, label)
                for test, itemid in s4.TEST_ITEMIDS.items()
                for label in [s4.EXPECTED_LABELS[test]]
            ],
        )
        assert len(s4.validate_whitelist(connection)) == 14
        connection.execute("UPDATE d_labitems SET fluid='Urine' WHERE itemid=51222")
        try:
            s4.validate_whitelist(connection)
        except ValueError as error:
            assert "not marked as Blood" in str(error)
        else:
            raise AssertionError("Urine specimen mapping was accepted.")
        connection.execute(
            "UPDATE d_labitems SET fluid='Blood', label='wrong' WHERE itemid=51222"
        )
        try:
            s4.validate_whitelist(connection)
        except ValueError as error:
            assert "dictionary label" in str(error)
        else:
            raise AssertionError("Mismapped whitelist item was accepted.")
    finally:
        connection.close()


def test_non_whitelisted_item_id_is_not_linked() -> None:
    connection = duckdb.connect(database=":memory:")
    try:
        create_tables(connection)
        add_stay(connection, 101, 1, 1001, "2020-01-01 10:00:00", "2020-01-01 14:00:00")
        add_event(connection, 1, 1, 1001, 51222, "2020-01-01 10:10:00", "2020-01-01 10:15:00", 12.0)
        add_event(connection, 2, 1, 1001, 51223, "2020-01-01 10:20:00", "2020-01-01 10:25:00", 13.0)
        prepare_measurement_views(connection)
        assert connection.execute(
            "SELECT DISTINCT itemid FROM s4_resolved_events"
        ).fetchall() == [(51222,)]
    finally:
        connection.close()


def test_full_builder_preserves_s3_and_writes_thirty_lab_features(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(s4, "ROOT", tmp_path)
    processed = tmp_path / "data" / "processed" / "full"
    raw_hosp = tmp_path / "data" / "raw" / "hosp"
    processed.mkdir(parents=True)
    raw_hosp.mkdir(parents=True)

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            """
            CREATE TABLE cohort(stay_id BIGINT, subject_id BIGINT, split VARCHAR);
            INSERT INTO cohort VALUES
                (101, 1, 'train'), (102, 2, 'val'),
                (103, 3, 'train'), (104, 3, 'train');
            CREATE TABLE edstays(
                subject_id BIGINT, stay_id BIGINT, hadm_id BIGINT,
                intime TIMESTAMP, outtime TIMESTAMP
            );
            INSERT INTO edstays VALUES
                (1, 101, 1001, '2020-01-01 10:00:00', '2020-01-01 14:00:00'),
                (2, 102, NULL, '2020-01-01 11:00:00', '2020-01-01 14:00:00'),
                (3, 103, NULL, '2020-01-01 12:00:00', '2020-01-01 15:00:00'),
                (3, 104, NULL, '2020-01-01 13:00:00', '2020-01-01 16:00:00');
            CREATE TABLE features(stay_id BIGINT, existing_s3 DOUBLE);
            INSERT INTO features VALUES
                (101, 1.25), (102, 2.5), (103, 3.75), (104, 5.0);
            """
        )
        connection.execute(
            "CREATE TABLE d_labitems(itemid BIGINT, label VARCHAR, fluid VARCHAR, category VARCHAR)"
        )
        connection.executemany(
            "INSERT INTO d_labitems VALUES (?, ?, 'Blood', 'Chemistry')",
            [
                (itemid, s4.EXPECTED_LABELS[test])
                for test, itemid in s4.TEST_ITEMIDS.items()
            ],
        )
        for table in ("cohort", "edstays", "features", "d_labitems"):
            connection.execute(
                f"COPY {table} TO '{processed / (table + '.parquet')}' (FORMAT PARQUET)"
            )
    finally:
        connection.close()

    columns = [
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
    ]
    events = [
        (1, 1, 1001, 51222, "2020-01-01 10:30:00", "2020-01-01 10:40:00", 13.0, "g/dL", "", ""),
        (2, 1, 1001, 51222, "2020-01-01 10:30:00", "2020-01-01 10:40:00", 12.0, "g/dL", "", ""),
        (3, 1, 1001, 51002, "2020-01-01 11:00:00", "2020-01-01 11:30:00", 0.08, "ng/mL", "", ""),
        (4, 1, 1001, 51003, "2020-01-01 11:00:00", "2020-01-01 11:30:00", 0.09, "ng/mL", "", ""),
        (5, 1, None, 51222, "2020-01-01 10:10:00", "2020-01-01 10:15:00", 15.0, "g/dL", "", ""),
        (6, 2, None, 51222, "2020-01-01 11:10:00", "2020-01-01 11:15:00", 14.0, "g/dL", "", ""),
        (7, 3, None, 51222, "2020-01-01 13:15:00", "2020-01-01 13:20:00", 11.0, "g/dL", "", ""),
    ]
    with gzip.open(raw_hosp / "labevents.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(events)

    report_path = tmp_path / "outputs" / "s4_feature_report.md"
    s4.build_s4(processed, "full", report_path)
    connection = duckdb.connect(database=":memory:")
    try:
        assert connection.execute(
            f"""
            SELECT split, COUNT(*)
            FROM read_parquet('{processed / 'cohort.parquet'}')
            GROUP BY split ORDER BY split
            """
        ).fetchall() == [("train", 3), ("val", 1)]
        path = processed / "features_s4.parquet"
        schema = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')"
        ).fetchall()
        names = {row[0] for row in schema}
        assert len(names - {"stay_id", "existing_s3"}) == 30
        assert connection.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT stay_id) FROM read_parquet('{path.as_posix()}')"
        ).fetchone() == (4, 4)
        values = connection.execute(
            f"""
            SELECT stay_id, existing_s3, lab_hemoglobin_first,
                   lab_troponin_i_first, lab_troponin_t_first,
                   lab_hemoglobin_present, lab_any_present, lab_tests_available
            FROM read_parquet('{path.as_posix()}')
            ORDER BY stay_id
            """
        ).fetchall()
        assert values[0] == (101, 1.25, 13.0, 0.08, 0.09, 1, 1, 3)
        assert values[1][:2] == (102, 2.5)
        assert values[1][2] == 14.0 and values[1][5:] == (1, 1, 1)
        assert math.isnan(values[1][3]) and math.isnan(values[1][4])
        assert values[2][:2] == (103, 3.75)
        assert all(math.isnan(value) for value in values[2][2:5])
        assert values[2][5:] == (0, 0, 0)
        assert values[3][:2] == (104, 5.0)
        assert all(math.isnan(value) for value in values[3][2:5])
        assert values[3][5:] == (0, 0, 0)
    finally:
        connection.close()
    report = report_path.read_text(encoding="utf-8")
    assert "TRAIN unit profile" in report
    assert "Troponin I" in report and "Troponin T" in report
