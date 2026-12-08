import importlib.util
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "src" / "03_models.py"
SPEC = importlib.util.spec_from_file_location("ed_models", SCRIPT_PATH)
ed_models = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(ed_models)


class ModelPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.processed_dir = Path(self.temp_dir.name)
        ed_models._read_model_frame.allow_test = False
        self._write_synthetic_inputs()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_synthetic_inputs(self) -> None:
        connection = duckdb.connect(database=":memory:")
        try:
            connection.execute(
                """
                CREATE TABLE cohort (
                    stay_id BIGINT, subject_id BIGINT, split VARCHAR
                )
                """
            )
            connection.execute(
                """
                INSERT INTO cohort VALUES
                    (1, 101, 'train'), (2, 202, 'val'), (3, 303, 'test')
                """
            )
            connection.execute(
                """
                CREATE TABLE labels (stay_id BIGINT, category VARCHAR)
                """
            )
            connection.execute(
                """
                INSERT INTO labels VALUES
                    (1, 'NEURO'), (2, 'CARDIAC_CIRC'), (3, 'OTHER')
                """
            )
            feature_columns = sorted(
                set(
                    column
                    for columns in ed_models.FEATURE_SETS.values()
                    for column in columns
                )
            )
            feature_data = {"stay_id": [1, 2, 3]}
            for column in feature_columns:
                if column == "chiefcomplaint_clean":
                    feature_data[column] = [
                        "synthetic train complaint",
                        "synthetic validation complaint",
                        "synthetic test complaint",
                    ]
                elif column == "gender":
                    feature_data[column] = ["F", "M", "F"]
                elif column == "arrival_transport":
                    feature_data[column] = ["WALK IN", "EMS", "WALK IN"]
                elif column == "has_any_repeat_vitals":
                    feature_data[column] = [False, True, False]
                else:
                    feature_data[column] = [0.0, 1.0, 2.0]
            connection.register("feature_input", pd.DataFrame(feature_data))
            connection.execute("CREATE TABLE features AS SELECT * FROM feature_input")
            connection.execute(
                """
                CREATE TABLE diagnosis (
                    stay_id BIGINT, seq_num BIGINT,
                    icd_code VARCHAR, icd_version BIGINT
                )
                """
            )
            connection.execute(
                """
                INSERT INTO diagnosis VALUES
                    (1, 1, 'R51', 10), (2, 1, 'I21', 10), (3, 1, 'Z00', 10)
                """
            )
            for table in ("cohort", "labels", "features", "diagnosis"):
                connection.execute(
                    f"COPY {table} TO '{self.processed_dir / (table + '.parquet')}' "
                    "(FORMAT PARQUET)"
                )
        finally:
            connection.close()

    def test_tfidf_vocabulary_uses_training_text_only(self) -> None:
        vectorizer = ed_models.fit_text_vectorizer(
            ["trainingtoken commonphrase", "trainingtoken anotherphrase"],
            min_df=1,
        )
        self.assertIn("trainingtoken", vectorizer.vocabulary_)
        self.assertNotIn("validationonlytoken", vectorizer.vocabulary_)
        transformed = vectorizer.transform(["validationonlytoken"])
        self.assertEqual(transformed.nnz, 0)

    def test_nonfinal_loader_does_not_return_test_split(self) -> None:
        frame = ed_models._read_model_frame(self.processed_dir, ("train", "val"))
        self.assertEqual(set(frame["split"]), {"train", "val"})
        self.assertEqual(len(frame), 2)

    def test_s4_sidecar_is_joined_without_changing_s3_values(self) -> None:
        connection = duckdb.connect(database=":memory:")
        try:
            lab_columns = []
            lab_select = []
            for test in (
                "hemoglobin",
                "hematocrit",
                "wbc",
                "platelets",
                "sodium",
                "potassium",
                "chloride",
                "bicarbonate",
                "bun",
                "creatinine",
                "glucose",
                "lactate",
                "troponin_i",
                "troponin_t",
            ):
                first = f"lab_{test}_first"
                present = f"lab_{test}_present"
                lab_columns.extend((first, present))
                lab_select.extend(
                    (
                        f"CAST(NULL AS DOUBLE) AS {ed_models.sql_identifier(first)}",
                        f"CAST(0 AS INTEGER) AS {ed_models.sql_identifier(present)}",
                    )
                )
            lab_columns.extend(("lab_any_present", "lab_tests_available"))
            lab_select.extend(
                ("CAST(0 AS INTEGER) AS lab_any_present", "CAST(0 AS INTEGER) AS lab_tests_available")
            )
            connection.execute(
                f"""
                COPY (
                    SELECT features.*, {', '.join(lab_select)}
                    FROM read_parquet('{self.processed_dir / 'features.parquet'}') features
                )
                TO '{self.processed_dir / 'features_s4.parquet'}' (FORMAT PARQUET)
                """
            )
        finally:
            connection.close()

        frame = ed_models._read_model_frame(
            self.processed_dir, ("train", "val")
        )
        self.assertEqual(set(frame["split"]), {"train", "val"})
        self.assertEqual(len(frame), 2)
        self.assertEqual(
            set(column for column in frame.columns if column.startswith("lab_")),
            set(lab_columns),
        )
        self.assertEqual(frame["lab_any_present"].tolist(), [0, 0])
        self.assertEqual(frame["chiefcomplaint_clean"].tolist(), [
            "synthetic train complaint",
            "synthetic validation complaint",
        ])

    def test_subjects_cannot_span_splits(self) -> None:
        valid = pd.DataFrame(
            {"subject_id": [10, 10, 20], "split": ["train", "train", "val"]}
        )
        ed_models.assert_subject_split_integrity(valid)
        invalid = pd.DataFrame(
            {"subject_id": [10, 10], "split": ["train", "val"]}
        )
        with self.assertRaises(ValueError):
            ed_models.assert_subject_split_integrity(invalid)

    def test_stay_ids_cannot_span_splits(self) -> None:
        valid = pd.DataFrame(
            {"stay_id": [1, 2], "split": ["train", "val"]}
        )
        ed_models.assert_stay_split_integrity(valid)
        invalid = pd.DataFrame(
            {"stay_id": [1, 1], "split": ["train", "val"]}
        )
        with self.assertRaises(ValueError):
            ed_models.assert_stay_split_integrity(invalid)

    def test_feature_sets_exclude_diagnosis_and_disposition_columns(self) -> None:
        columns = sorted(
            set(
                column
                for values in ed_models.FEATURE_SETS.values()
                for column in values
            )
            | {
                "diagnosis",
                "disposition",
                "icd_code",
                "icd_title",
                "stay_id",
            }
        )
        feature_sets = ed_models.feature_sets_for_columns(columns)
        for selected in feature_sets.values():
            self.assertFalse(
                set(selected)
                & {"diagnosis", "disposition", "icd_code", "icd_title", "stay_id"}
            )

    def test_sampled_stays_keep_subject_groups_intact(self) -> None:
        frame = pd.DataFrame(
            {
                "stay_id": [1, 2, 3, 4, 5, 6],
                "subject_id": [10, 10, 20, 20, 30, 30],
                "split": ["train"] * 4 + ["val"] * 2,
                "true_category": [
                    "NEURO",
                    "NEURO",
                    "CARDIAC_CIRC",
                    "CARDIAC_CIRC",
                    "OTHER",
                    "OTHER",
                ],
            }
        )
        sampled = ed_models.stratified_group_subsample(frame, 3)
        ed_models.assert_subject_split_integrity(sampled)
        self.assertGreaterEqual(len(sampled), 3)
        self.assertLessEqual(len(sampled), 4)
        for _, group in sampled.groupby("subject_id"):
            self.assertEqual(len(group), 2)

    def test_shuffle_labels_is_seeded_and_stays_within_splits(self) -> None:
        frame = pd.DataFrame(
            {
                "split": ["train"] * 8 + ["val"] * 8 + ["test"] * 2,
                "true_category": (
                    ["NEURO"] * 4
                    + ["OTHER"] * 4
                    + ["CARDIAC_CIRC"] * 4
                    + ["MSK"] * 4
                    + ["INJURY", "OTHER"]
                ),
            }
        )
        shuffled = ed_models.permute_labels_within_splits(frame, seed=42)
        repeated = ed_models.permute_labels_within_splits(frame, seed=42)
        pd.testing.assert_series_equal(shuffled["true_category"], repeated["true_category"])
        for split in ("train", "val"):
            before = frame.loc[frame["split"] == split, "true_category"]
            after = shuffled.loc[shuffled["split"] == split, "true_category"]
            self.assertEqual(before.value_counts().to_dict(), after.value_counts().to_dict())
        self.assertEqual(
            shuffled.loc[shuffled["split"] == "test", "true_category"].tolist(),
            ["INJURY", "OTHER"],
        )

    def test_shuffle_cli_requires_explicit_subsample_and_rejects_final(self) -> None:
        parsed = ed_models.parse_args(["--shuffle-labels", "--subsample", "30000"])
        self.assertTrue(parsed.shuffle_labels)
        self.assertEqual(parsed.subsample, 30000)
        with self.assertRaisesRegex(ValueError, "requires --subsample"):
            ed_models.main(["--shuffle-labels"])
        with self.assertRaisesRegex(ValueError, "cannot be combined with --final"):
            ed_models.main(
                ["--shuffle-labels", "--final", "--subsample", "30000"]
            )


if __name__ == "__main__":
    unittest.main()
