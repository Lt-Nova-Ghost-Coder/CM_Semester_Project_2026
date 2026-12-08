import csv
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
SCRIPT_PATH = PROJECT_ROOT / "src" / "02_cohort_features.py"
SPEC = importlib.util.spec_from_file_location("cohort_features", SCRIPT_PATH)
cohort_features = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(cohort_features)


class CohortFeatureLeakageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.processed_dir = self.root / "processed" / "demo"
        self.processed_dir.mkdir(parents=True)
        self._write_synthetic_inputs()
        cohort_features.build_pipeline(
            self.processed_dir,
            cutoff_hours=2,
            report_path=self.root / "cohort_report.md",
        )
        self.connection = duckdb.connect(database=":memory:")
        for table in ("cohort", "features", "labels", "medrecon"):
            self.connection.execute(
                f'CREATE VIEW "{table}" AS SELECT * FROM '
                f"read_parquet('{self.processed_dir / (table + '.parquet')}')"
            )

    def tearDown(self) -> None:
        self.connection.close()
        self.temp_dir.cleanup()

    def _write_synthetic_inputs(self) -> None:
        connection = duckdb.connect(database=":memory:")
        try:
            connection.execute(
                """
                CREATE TABLE edstays (
                    subject_id BIGINT, hadm_id BIGINT, stay_id BIGINT,
                    intime TIMESTAMP, outtime TIMESTAMP, disposition VARCHAR,
                    gender VARCHAR, arrival_transport VARCHAR
                )
                """
            )
            connection.execute(
                """
                INSERT INTO edstays VALUES
                (10, 100, 1, '2020-01-03 10:00:00', '2020-01-03 13:00:00',
                 'HOME', 'F', 'WALK IN'),
                (10, 200, 2, '2020-01-05 10:00:00', '2020-01-05 12:00:00',
                 'HOME', 'F', 'WALK IN'),
                (10, 150, 5, '2020-01-04 08:00:00', '2020-01-05 10:00:00',
                 'HOME', 'F', 'WALK IN'),
                (20, 300, 3, '2020-01-05 10:00:00', '2020-01-05 11:00:00',
                 'ELOPED', 'M', 'EMS'),
                (30, 400, 4, '2020-01-05 10:00:00', '2020-01-05 11:00:00',
                 'HOME', 'F', 'EMS')
                """
            )
            connection.execute(
                """
                CREATE TABLE diagnosis (
                    subject_id BIGINT, stay_id BIGINT, seq_num BIGINT,
                    icd_code VARCHAR, icd_version BIGINT, icd_title VARCHAR
                )
                """
            )
            connection.execute(
                """
                INSERT INTO diagnosis VALUES
                (10, 1, 1, 'R51', 10, 'synthetic neuro'),
                (10, 1, 2, '99680', 9, 'synthetic complication'),
                (10, 1, 3, 'T802', 10, 'synthetic complication'),
                (10, 1, 4, '6820', 9, 'synthetic skin infection'),
                (10, 1, 5, 'L031', 10, 'synthetic skin infection'),
                (10, 2, 1, 'R10', 10, 'synthetic abdomen'),
                (10, 5, 1, 'R51', 10, 'synthetic neuro'),
                (20, 3, 1, 'J189', 10, 'synthetic respiratory')
                """
            )
            connection.execute(
                """
                CREATE TABLE triage (
                    stay_id BIGINT, subject_id BIGINT,
                    temperature DOUBLE, heartrate DOUBLE,
                    resprate DOUBLE, o2sat DOUBLE, sbp DOUBLE, dbp DOUBLE,
                    pain VARCHAR, acuity BIGINT, chiefcomplaint VARCHAR
                )
                """
            )
            connection.execute(
                """
                INSERT INTO triage VALUES
                (1, 10, 98.6, 80, 16, 99, 120, 80, '2', 3, 'Prior visit'),
                (2, 10, 36.5, 90, 18, 98, 125, 82, 'severe', 2, 'Abdominal PAIN')
                """
            )
            connection.execute(
                """
                CREATE TABLE vitalsign (
                    subject_id BIGINT, stay_id BIGINT, charttime TIMESTAMP,
                    temperature DOUBLE, heartrate DOUBLE, resprate DOUBLE,
                    o2sat DOUBLE, sbp DOUBLE, dbp DOUBLE,
                    rhythm VARCHAR, pain VARCHAR
                )
                """
            )
            connection.execute(
                """
                INSERT INTO vitalsign VALUES
                (10, 2, '2020-01-05 10:00:00', 98, 200, 18, 98, 120, 80, NULL, NULL),
                (10, 2, '2020-01-05 10:30:00', 36.5, 100, 18, 98, 120, 80, NULL, NULL),
                (10, 2, '2020-01-05 12:00:00', 98.6, 120, 20, 99, 130, 85, NULL, NULL),
                (10, 2, '2020-01-05 12:00:01', 98.6, 250, 20, 99, 130, 85, NULL, NULL)
                """
            )
            connection.execute(
                """
                CREATE TABLE patients (
                    subject_id BIGINT, anchor_age BIGINT, anchor_year BIGINT
                )
                """
            )
            connection.execute("INSERT INTO patients VALUES (10, 40, 2020), (20, 50, 2020)")
            connection.execute(
                """
                CREATE TABLE admissions (
                    subject_id BIGINT, hadm_id BIGINT, dischtime TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                INSERT INTO admissions VALUES
                (10, 100, '2020-01-04 10:00:00'),
                (10, 102, '2020-01-05 10:00:00'),
                (10, 200, '2020-01-06 10:00:00')
                """
            )
            connection.execute(
                """
                CREATE TABLE diagnoses_icd (
                    subject_id BIGINT, hadm_id BIGINT, seq_num BIGINT,
                    icd_code VARCHAR, icd_version BIGINT
                )
                """
            )
            connection.execute(
                """
                INSERT INTO diagnoses_icd VALUES
                (10, 100, 1, 'R51', 10),
                (10, 102, 1, 'J189', 10),
                (10, 200, 1, 'J189', 10)
                """
            )
            connection.execute(
                """
                CREATE TABLE medrecon (
                    stay_id BIGINT, charttime TIMESTAMP,
                    etc_rn BIGINT, etcdescription VARCHAR
                )
                """
            )
            connection.execute(
                """
                INSERT INTO medrecon VALUES
                (2, '2020-01-05 11:00:00', 1, 'synthetic class'),
                (2, '2020-01-05 12:00:00', 2, 'synthetic class'),
                (2, '2020-01-05 12:00:01', 3, 'future synthetic class')
                """
            )
            for table in cohort_features.REQUIRED_TABLES:
                path = self.processed_dir / f"{table}.parquet"
                connection.execute(
                    f"COPY {table} TO '{path}' (FORMAT PARQUET)"
                )
        finally:
            connection.close()

    def test_features_use_only_rows_through_cutoff(self) -> None:
        row = self.connection.execute(
            """
            SELECT n_vitals_rows, heartrate_mean, heartrate_last,
                   n_home_meds, temperature
            FROM features WHERE stay_id = 2
            """
        ).fetchone()
        self.assertEqual(row[0], 3)
        self.assertEqual(row[1], 140)
        self.assertEqual(row[2], 120)
        self.assertEqual(row[3], 2)
        self.assertAlmostEqual(row[4], 97.7, places=5)
        triage = self.connection.execute(
            """
            SELECT pain, pain_missing, pain_non_numeric, chiefcomplaint_clean
            FROM features WHERE stay_id = 2
            """
        ).fetchone()
        self.assertTrue(math.isnan(triage[0]))
        self.assertEqual(triage[1:3], (1, 1))
        self.assertEqual(triage[3], "abdominal pain")

    def test_serialized_medication_mapping_matches_feature_and_runtime_columns(self) -> None:
        mapping_path = self.processed_dir / "home_med_class_mapping.csv"
        with mapping_path.open("r", encoding="utf-8", newline="") as stream:
            mapping = list(csv.DictReader(stream))
        feature_row = self.connection.execute(
            "SELECT * FROM features WHERE stay_id = 2"
        ).fetchdf().iloc[0]
        expected_runtime_columns = []
        for item in mapping:
            column = item["feature_column"]
            description = item["etcdescription"]
            expected = self.connection.execute(
                f"""
                SELECT max(CASE WHEN m.etcdescription = '{description.replace("'", "''")}'
                    AND m.charttime <= c.cutoff_time THEN 1 ELSE 0 END)
                FROM medrecon m JOIN cohort c USING (stay_id)
                WHERE c.stay_id = 2
                """
            ).fetchone()[0]
            self.assertEqual(int(feature_row[column]), int(expected or 0))
            if expected:
                expected_runtime_columns.append(column)
        runtime_columns = self.connection.execute(
            f"""
            SELECT DISTINCT map.feature_column
            FROM medrecon m
            JOIN cohort c USING (stay_id)
            JOIN read_csv_auto('{mapping_path}', header = true) map
              ON map.etcdescription = m.etcdescription
            WHERE c.stay_id = 2 AND m.charttime <= c.cutoff_time
            ORDER BY map.feature_column
            """
        ).fetchall()
        self.assertEqual(
            [row[0] for row in runtime_columns],
            sorted(expected_runtime_columns),
        )

    def test_complication_and_skin_infection_mapping_overrides(self) -> None:
        category = cohort_features.category_case("icd_code", "icd_version")
        rows = self.connection.execute(
            f"""
            SELECT icd_code, {category} AS category
            FROM (VALUES
                ('99680', 9), ('T802', 10), ('6820', 9), ('L031', 10)
            ) AS codes(icd_code, icd_version)
            """
        ).fetchall()
        self.assertEqual(
            {code: category for code, category in rows},
            {
                "99680": "OTHER",
                "T802": "OTHER",
                "6820": "INFECTION_FEVER",
                "L031": "INFECTION_FEVER",
            },
        )

    def test_classifier_handles_unseen_normalized_and_unsupported_codes(self) -> None:
        category = cohort_features.category_case("icd_code", "icd_version")
        rows = self.connection.execute(
            f"""
            SELECT {category} AS category
            FROM (VALUES
                (' j18.9 ', 10), ('4019', 9), ('Z999', 10), ('R51', 77)
            ) AS codes(icd_code, icd_version)
            """
        ).fetchall()
        self.assertEqual(
            [row[0] for row in rows],
            ["RESPIRATORY", "CARDIAC_CIRC", "OTHER", "OTHER"],
        )

    def test_history_uses_strictly_earlier_records(self) -> None:
        row = self.connection.execute(
            """
            SELECT n_prior_admissions, n_prior_ed_stays,
                   prior_dx_neuro, prior_dx_respiratory
            FROM features WHERE stay_id = 2
            """
        ).fetchone()
        self.assertEqual(row, (1, 1, 1, 0))

    def test_runtime_history_uses_shared_rules_without_code_inventory(self) -> None:
        from agents import intake

        with patch.object(
            intake, "processed_dir_for", return_value=self.processed_dir
        ):
            reader = intake.EncounterReader("demo")
            try:
                context = reader.load_many([2])[0]
            finally:
                reader.close()
        self.assertEqual(
            [row["values"]["category"] for row in context.prior_diagnoses],
            ["NEURO"],
        )

    def test_subjects_do_not_span_splits(self) -> None:
        violations = self.connection.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT subject_id FROM cohort GROUP BY subject_id
                HAVING COUNT(DISTINCT split) > 1
            )
            """
        ).fetchone()[0]
        self.assertEqual(violations, 0)

    def test_features_exclude_identifiers_labels_and_leakage_columns(self) -> None:
        columns = {
            row[0] for row in self.connection.execute(
                "DESCRIBE SELECT * FROM features"
            ).fetchall()
        }
        self.assertEqual(
            columns
            & {
                "subject_id",
                "hadm_id",
                "diagnosis",
                "category",
                "icd_code",
                "icd_title",
                "disposition",
                "outtime",
                "intime",
                "cutoff_time",
            },
            set(),
        )
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM features").fetchone()[0],
            self.connection.execute(
                "SELECT COUNT(DISTINCT stay_id) FROM features"
            ).fetchone()[0],
        )

    def test_medication_discovery_uses_train_and_deterministic_ties(self) -> None:
        connection = duckdb.connect(database=":memory:")
        try:
            connection.execute(
                """
                CREATE TABLE cohort (
                    stay_id BIGINT, split VARCHAR, cutoff_time TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                INSERT INTO cohort VALUES
                    (1, 'train', '2020-01-01 02:00:00'),
                    (2, 'train', '2020-01-01 02:00:00'),
                    (3, 'val', '2020-01-01 02:00:00'),
                    (4, 'test', '2020-01-01 02:00:00')
                """
            )
            connection.execute(
                """
                CREATE TABLE medrecon (
                    stay_id BIGINT, charttime TIMESTAMP, etcdescription VARCHAR
                )
                """
            )
            train_rows = [
                (1, "2020-01-01 01:00:00", "TRAIN-00"),
                (1, "2020-01-01 01:05:00", "TRAIN-00"),
                (1, "2020-01-01 01:10:00", "TRAIN-00"),
            ]
            for index in range(31):
                train_rows.extend(
                    (
                        (2, "2020-01-01 01:20:00", f"TRAIN-{index:02d}"),
                        (2, "2020-01-01 01:30:00", f"TRAIN-{index:02d}"),
                    )
                )
            train_rows.extend(
                [
                    (3, "2020-01-01 01:00:00", "VAL-ONLY"),
                    (4, "2020-01-01 01:00:00", "TEST-ONLY"),
                    (4, "2020-01-01 01:10:00", "TEST-ONLY"),
                    (1, "2020-01-01 03:00:00", "AFTER-CUTOFF"),
                ]
            )
            connection.executemany("INSERT INTO medrecon VALUES (?, ?, ?)", train_rows)
            selected = cohort_features.discover_med_classes(connection)
            expected_categories = [
                "TRAIN-00",
                *[f"TRAIN-{index:02d}" for index in range(1, 30)],
            ]
            self.assertEqual(selected, expected_categories)
            self.assertEqual(len(selected), 30)
            cohort_features.write_med_class_mapping(
                connection, self.root, selected
            )
            mapping = self.root / "home_med_class_mapping.csv"
            with mapping.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(
                [(row["feature_column"], row["etcdescription"]) for row in rows],
                list(zip(
                    [f"home_med_class_{index:02d}" for index in range(1, 31)],
                    expected_categories,
                )),
            )
            from agents.artifacts import mapping_provenance, validate_mapping_provenance

            cohort_features.write_diagnosis_rules(self.root)
            provenance = mapping_provenance(self.root)
            validate_mapping_provenance(provenance, self.root)
            invalid = dict(provenance)
            invalid["medication_mapping_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                validate_mapping_provenance(invalid, self.root)
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
