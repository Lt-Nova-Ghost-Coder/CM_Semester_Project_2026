#!/usr/bin/env python3
"""Build versioned TRAIN-only medication features and retrain affected FULL models."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agents.artifacts import (  # noqa: E402
    ARTIFACT_VERSION,
    mapping_provenance,
)
from agents.icd_classification import (  # noqa: E402
    CATEGORIES,
    RULE_VERSION,
    category_case,
    rule_checksum,
)


FULL_SOURCE = ROOT / "data" / "processed" / "full"
DEMO_SOURCE = ROOT / "data" / "processed" / "demo"
FULL_VERSIONED = FULL_SOURCE / "corrections" / ARTIFACT_VERSION
DEMO_VERSIONED = DEMO_SOURCE / "corrections" / ARTIFACT_VERSION
MODEL_VERSIONED = ROOT / "models" / "full" / "corrections" / ARTIFACT_VERSION
REPORT_DIR = ROOT / "outputs" / "feature_leakage_correction_v2"
REPORT_PATH = ROOT / "outputs" / "feature_leakage_correction_report.md"
SHARED_TABLES = (
    "cohort",
    "triage",
    "vitalsign",
    "admissions",
    "diagnoses_icd",
    "edstays",
    "medrecon",
)


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_baseline_archive() -> dict[str, Any]:
    manifest_path = ROOT / "outputs" / "pre_correction_v1" / "baseline_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = 0
    for original_name, item in manifest["files"].items():
        original = ROOT / Path(original_name)
        archived = ROOT / Path(item["archive_path"])
        expected_hash = item["sha256"]
        if (
            not original.is_file()
            or not archived.is_file()
            or original.stat().st_size != item["bytes"]
            or archived.stat().st_size != item["bytes"]
            or _sha256(original) != expected_hash
            or _sha256(archived) != expected_hash
        ):
            raise RuntimeError(
                f"Pre-correction baseline artifact verification failed: {original_name}"
            )
        verified += 1
    return {
        "manifest_path": str(manifest_path.relative_to(ROOT)),
        "manifest_sha256": _sha256(manifest_path),
        "verified_artifact_count": verified,
        "archive_bytes": int(
            sum(item["bytes"] for item in manifest["files"].values())
        ),
    }


def _load_script(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load project module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _link_unmodified_inputs(source: Path, target: Path) -> None:
    for name in SHARED_TABLES:
        source_path = source / f"{name}.parquet"
        target_path = target / f"{name}.parquet"
        if not source_path.is_file():
            raise FileNotFoundError(f"Required source table is missing: {source_path.name}")
        if target_path.exists():
            if target_path.stat().st_size != source_path.stat().st_size:
                raise ValueError(f"Existing versioned input differs: {target_path.name}")
        else:
            os.link(source_path, target_path)


def _write_train_val_labels_and_diagnosis(
    connection: duckdb.DuckDBPyConnection,
    source: Path,
    target: Path,
) -> None:
    cohort_path = _sql_string(str(source / "cohort.parquet"))
    labels_path = _sql_string(str(source / "labels.parquet"))
    diagnosis_path = _sql_string(str(source / "diagnosis.parquet"))
    connection.execute(
        f"""
        COPY (
            SELECT l.stay_id, l.category
            FROM read_parquet({labels_path}) l
            JOIN read_parquet({cohort_path}) c USING (stay_id)
            WHERE c.split IN ('train', 'val')
        ) TO {_sql_string(str(target / 'labels.parquet'))} (FORMAT PARQUET)
        """
    )
    connection.execute(
        f"""
        COPY (
            SELECT d.*
            FROM read_parquet({diagnosis_path}) d
            JOIN read_parquet({cohort_path}) c USING (stay_id)
            WHERE c.split IN ('train', 'val')
        ) TO {_sql_string(str(target / 'diagnosis.parquet'))} (FORMAT PARQUET)
        """
    )


def _train_only_mapping(
    feature_builder: Any,
    source: Path,
    target: Path,
) -> list[str]:
    connection = duckdb.connect(database=":memory:")
    try:
        for table in ("cohort", "medrecon"):
            connection.execute(
                f"CREATE VIEW {table} AS SELECT * FROM "
                f"read_parquet({_sql_string(str(source / (table + '.parquet')))})"
            )
        selected = feature_builder.discover_med_classes(connection)
        if len(selected) != 30:
            raise ValueError(
                f"TRAIN-only discovery returned {len(selected)} categories; expected 30."
            )
        feature_builder.write_med_class_mapping(connection, target, selected)
        return selected
    finally:
        connection.close()


def _mapping_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return [
            {
                "feature_column": row["feature_column"],
                "etcdescription": row["etcdescription"],
            }
            for row in csv.DictReader(stream)
        ]


def _copy_mapping(source: Path, target: Path) -> None:
    for name in ("home_med_class_mapping.csv", "home_med_class_mapping.json"):
        shutil.copyfile(source / name, target / name)


def _build_corrected_features(
    source: Path,
    target: Path,
    mapping: list[dict[str, str]],
) -> dict[str, int]:
    connection = duckdb.connect(database=":memory:")
    try:
        base_features = source / "features.parquet"
        base_s4 = source / "features_s4.parquet"
        cohort = source / "cohort.parquet"
        medrecon = source / "medrecon.parquet"
        schema = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet({_sql_string(str(base_features))})"
        ).fetchall()
        original_columns = [row[0] for row in schema]
        original_med_columns = [
            name for name in original_columns if name.startswith("home_med_class_")
        ]
        if len(original_med_columns) != 30:
            raise ValueError("Existing feature table does not have 30 medication columns.")
        expected_columns = [f"home_med_class_{index:02d}" for index in range(1, 31)]
        if [row["feature_column"] for row in mapping] != expected_columns:
            raise ValueError("Frozen mapping does not preserve the 30 feature names.")

        flag_columns = ", ".join(
            "CAST(max(CASE WHEN m.etcdescription = "
            f"{_sql_string(row['etcdescription'])} "
            "AND m.charttime <= c.cutoff_time THEN 1 ELSE 0 END) AS INTEGER) "
            f"AS {_sql_identifier(row['feature_column'])}"
            for row in mapping
        )
        selected_feature_columns = [
            f"f.{_sql_identifier(name)}"
            for name in original_columns
            if name not in original_med_columns
        ]
        flag_feature_columns = [
            "coalesce(n."
            + _sql_identifier(row["feature_column"])
            + ", 0) AS "
            + _sql_identifier(row["feature_column"])
            for row in mapping
        ]
        features_path = target / "features.parquet"
        connection.execute(
            f"""
            COPY (
                WITH med_flags AS (
                    SELECT c.stay_id, {flag_columns}
                    FROM read_parquet({_sql_string(str(cohort))}) c
                    LEFT JOIN read_parquet({_sql_string(str(medrecon))}) m
                      ON m.stay_id = c.stay_id
                    GROUP BY c.stay_id
                )
                SELECT {', '.join(selected_feature_columns + flag_feature_columns)}
                FROM read_parquet({_sql_string(str(base_features))}) f
                JOIN med_flags n USING (stay_id)
            ) TO {_sql_string(str(features_path))} (FORMAT PARQUET)
            """
        )
        if base_s4.is_file():
            s4_schema = connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet({_sql_string(str(base_s4))})"
            ).fetchall()
            s4_columns = [row[0] for row in s4_schema]
            lab_columns = [name for name in s4_columns if name.startswith("lab_")]
            if (
                not lab_columns
                or set(s4_columns)
                != set(original_columns) | set(lab_columns)
            ):
                raise ValueError("Existing S4 table does not align with the S3 schema.")
            corrected_s3_columns = [
                f"f.{_sql_identifier(name)}" for name in original_columns
            ]
            corrected_lab_columns = [
                f"s4.{_sql_identifier(name)}" for name in lab_columns
            ]
            connection.execute(
                f"""
                COPY (
                    SELECT {', '.join(corrected_s3_columns + corrected_lab_columns)}
                    FROM read_parquet({_sql_string(str(features_path))}) f
                    JOIN read_parquet({_sql_string(str(base_s4))}) s4 USING (stay_id)
                ) TO {_sql_string(str(target / 'features_s4.parquet'))} (FORMAT PARQUET)
                """
            )
            for column in lab_columns:
                mismatches = connection.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM read_parquet({_sql_string(str(cohort))}) c
                    JOIN read_parquet({_sql_string(str(base_s4))}) old USING (stay_id)
                    JOIN read_parquet({_sql_string(str(target / 'features_s4.parquet'))}) new
                      USING (stay_id)
                    WHERE c.split IN ('train', 'val')
                      AND old.{_sql_identifier(column)}
                          IS DISTINCT FROM new.{_sql_identifier(column)}
                    """
                ).fetchone()[0]
                if mismatches:
                    raise ValueError(
                        f"TRAIN/VAL laboratory feature changed during S3 regeneration: {column}"
                    )

        row_counts: dict[str, int] = {}
        for filename in ("features.parquet", "features_s4.parquet"):
            path = target / filename
            if not path.is_file():
                continue
            row_counts[filename] = int(
                connection.execute(
                    f"""
                    SELECT COUNT(*), COUNT(DISTINCT stay_id)
                    FROM read_parquet({_sql_string(str(path))})
                    """
                ).fetchone()[0]
            )
            unique_count = connection.execute(
                f"SELECT COUNT(DISTINCT stay_id) "
                f"FROM read_parquet({_sql_string(str(path))})"
            ).fetchone()[0]
            cohort_count = connection.execute(
                f"SELECT COUNT(*) FROM read_parquet({_sql_string(str(cohort))})"
            ).fetchone()[0]
            if row_counts[filename] != cohort_count or unique_count != cohort_count:
                raise ValueError(f"Corrected row integrity failed for {filename}.")
        return _medication_feature_impact(connection, source, target, mapping)
    finally:
        connection.close()


def _medication_feature_impact(
    connection: duckdb.DuckDBPyConnection,
    source: Path,
    target: Path,
    mapping: list[dict[str, str]],
) -> dict[str, dict[str, int]]:
    old_rows = _mapping_rows(source / "home_med_class_mapping.csv")
    old_by_feature = {
        row["feature_column"]: row["etcdescription"] for row in old_rows
    }
    changed = [
        row["feature_column"]
        for row in mapping
        if old_by_feature.get(row["feature_column"]) != row["etcdescription"]
    ]
    mismatch_terms = [
        f"CASE WHEN old.{_sql_identifier(column)} IS DISTINCT FROM "
        f"new.{_sql_identifier(column)} THEN 1 ELSE 0 END"
        for column in changed
    ]
    any_mismatch = " OR ".join(
        f"old.{_sql_identifier(column)} IS DISTINCT FROM new.{_sql_identifier(column)}"
        for column in changed
    )
    pair_sum = " + ".join(mismatch_terms) if mismatch_terms else "0"
    result: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        row = connection.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE {any_mismatch}) AS affected_stays,
                COALESCE(SUM({pair_sum}), 0) AS differing_pairs
            FROM read_parquet({_sql_string(str(source / 'cohort.parquet'))}) c
            JOIN read_parquet({_sql_string(str(source / 'features.parquet'))}) old
              USING (stay_id)
            JOIN read_parquet({_sql_string(str(target / 'features.parquet'))}) new
              USING (stay_id)
            WHERE c.split = {_sql_string(split)}
            """
        ).fetchone()
        result[split] = {
            "affected_stays": int(row[0]),
            "differing_stay_feature_pairs": int(row[1]),
        }
    return result


def _diagnosis_impact() -> dict[str, Any]:
    connection = duckdb.connect(database=":memory:")
    try:
        category = category_case("d.icd_code", "d.icd_version")
        cohort = _sql_string(str(FULL_SOURCE / "cohort.parquet"))
        admissions = _sql_string(str(FULL_SOURCE / "admissions.parquet"))
        diag_icd = _sql_string(str(FULL_SOURCE / "diagnoses_icd.parquet"))
        old_features = _sql_string(str(FULL_SOURCE / "features.parquet"))
        old_mapping = _sql_string(str(FULL_SOURCE / "diagnosis_mapping.parquet"))
        flags = ", ".join(
            f"max(CASE WHEN category = {_sql_string(name)} THEN 1 ELSE 0 END) "
            f"AS {_sql_identifier('prior_dx_' + name.lower())}"
            for name in CATEGORIES
        )
        connection.execute(
            f"""
            CREATE TEMP VIEW prior_categories AS
            SELECT DISTINCT c.stay_id, c.split, {category} AS category
            FROM read_parquet({cohort}) c
            JOIN read_parquet({admissions}) a
              ON a.subject_id = c.subject_id AND a.dischtime < c.intime
            JOIN read_parquet({diag_icd}) d ON d.hadm_id = a.hadm_id
            WHERE c.split IN ('train', 'val')
            """
        )
        connection.execute(
            f"CREATE TEMP VIEW prior_flags AS SELECT stay_id, {flags} "
            "FROM prior_categories GROUP BY stay_id"
        )
        feature_impacts: dict[str, dict[str, int]] = {}
        for split in ("train", "val"):
            terms = [
                f"CASE WHEN old.{_sql_identifier('prior_dx_' + name.lower())} "
                f"IS DISTINCT FROM coalesce(new.{_sql_identifier('prior_dx_' + name.lower())}, 0) "
                "THEN 1 ELSE 0 END"
                for name in CATEGORIES
            ]
            any_term = " OR ".join(
                f"old.{_sql_identifier('prior_dx_' + name.lower())} "
                f"IS DISTINCT FROM coalesce(new.{_sql_identifier('prior_dx_' + name.lower())}, 0)"
                for name in CATEGORIES
            )
            row = connection.execute(
                f"""
                SELECT COUNT(*) FILTER (WHERE {any_term}),
                       COALESCE(SUM({' + '.join(terms)}), 0)
                FROM read_parquet({cohort}) c
                JOIN read_parquet({old_features}) old USING (stay_id)
                LEFT JOIN prior_flags new USING (stay_id)
                WHERE c.split = {_sql_string(split)}
                """
            ).fetchone()
            feature_impacts[split] = {
                "affected_stays": int(row[0]),
                "differing_stay_feature_pairs": int(row[1]),
            }

        normalized_code = (
            "upper(regexp_replace(trim(cast(d.icd_code AS VARCHAR)), "
            "'[^A-Z0-9]', '', 'g'))"
        )
        normalized_map_code = (
            "upper(regexp_replace(trim(cast(m.icd_code AS VARCHAR)), "
            "'[^A-Z0-9]', '', 'g'))"
        )
        additional_rows: dict[str, dict[str, int]] = {}
        for split in ("train", "val"):
            result = connection.execute(
                f"""
                WITH prior AS (
                    SELECT c.stay_id, c.split, a.hadm_id, d.seq_num,
                           d.icd_code, d.icd_version
                    FROM read_parquet({cohort}) c
                    JOIN read_parquet({admissions}) a
                      ON a.subject_id = c.subject_id AND a.dischtime < c.intime
                    JOIN read_parquet({diag_icd}) d ON d.hadm_id = a.hadm_id
                    WHERE c.split = {_sql_string(split)}
                )
                SELECT COUNT(*), COUNT(DISTINCT p.stay_id)
                FROM prior p
                WHERE NOT EXISTS (
                    SELECT 1 FROM read_parquet({old_mapping}) m
                    WHERE {normalized_code.replace('d.', 'p.')} = {normalized_map_code}
                      AND try_cast(p.icd_version AS INTEGER)
                          = try_cast(m.icd_version AS INTEGER)
                )
                """
            ).fetchone()
            additional_rows[split] = {
                "additional_classified_history_records": int(result[0]),
                "stays_with_additional_history_records": int(result[1]),
            }
        return {
            "offline_feature_impacts": feature_impacts,
            "runtime_evidence_additions": additional_rows,
        }
    finally:
        connection.close()


def _assert_split_preservation(source: Path, target: Path) -> dict[str, int]:
    connection = duckdb.connect(database=":memory:")
    try:
        original = _sql_string(str(source / "cohort.parquet"))
        corrected = _sql_string(str(target / "cohort.parquet"))
        row = connection.execute(
            f"""
            SELECT
                (SELECT COUNT(*) FROM read_parquet({original})),
                (SELECT COUNT(DISTINCT stay_id) FROM read_parquet({original})),
                (SELECT COUNT(*) FROM read_parquet({corrected})),
                (SELECT COUNT(DISTINCT stay_id) FROM read_parquet({corrected})),
                (SELECT COUNT(*) FROM read_parquet({original}) old
                    FULL OUTER JOIN read_parquet({corrected}) new USING (stay_id)
                    WHERE old.stay_id IS NULL OR new.stay_id IS NULL
                       OR old.subject_id IS DISTINCT FROM new.subject_id
                       OR old.split IS DISTINCT FROM new.split)
            """
        ).fetchone()
        if row[0] != row[2] or row[1] != row[3] or row[4] != 0:
            raise ValueError("Corrected cohort IDs, row count, or splits changed.")
        return {"cohort_rows": int(row[0]), "unique_stays": int(row[1])}
    finally:
        connection.close()


def _verify_unaffected_and_shared_features(
    source: Path,
    target: Path,
) -> dict[str, dict[str, int]]:
    connection = duckdb.connect(database=":memory:")
    try:
        original_schema = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet("
            f"{_sql_string(str(source / 'features.parquet'))})"
        ).fetchall()
        unaffected = [
            row[0]
            for row in original_schema
            if row[0] != "stay_id" and not row[0].startswith("home_med_class_")
        ]
        mismatch_expression = " + ".join(
            "CASE WHEN old."
            + _sql_identifier(column)
            + " IS DISTINCT FROM new."
            + _sql_identifier(column)
            + " THEN 1 ELSE 0 END"
            for column in unaffected
        )
        shared_expression = " + ".join(
            "CASE WHEN f."
            + _sql_identifier(column)
            + " IS DISTINCT FROM s4."
            + _sql_identifier(column)
            + " THEN 1 ELSE 0 END"
            for column in [row[0] for row in original_schema]
        )
        result: dict[str, dict[str, int]] = {}
        for split in ("train", "val"):
            unchanged = connection.execute(
                f"""
                SELECT coalesce(SUM({mismatch_expression}), 0)
                FROM read_parquet({_sql_string(str(source / 'cohort.parquet'))}) c
                JOIN read_parquet({_sql_string(str(source / 'features.parquet'))}) old
                  USING (stay_id)
                JOIN read_parquet({_sql_string(str(target / 'features.parquet'))}) new
                  USING (stay_id)
                WHERE c.split = {_sql_string(split)}
                """
            ).fetchone()[0]
            shared = 0
            s4_path = target / "features_s4.parquet"
            if s4_path.is_file():
                shared = connection.execute(
                    f"""
                    SELECT coalesce(SUM({shared_expression}), 0)
                    FROM read_parquet({_sql_string(str(target / 'features.parquet'))}) f
                    JOIN read_parquet({_sql_string(str(s4_path))}) s4 USING (stay_id)
                    JOIN read_parquet({_sql_string(str(target / 'cohort.parquet'))}) c
                      USING (stay_id)
                    WHERE c.split = {_sql_string(split)}
                    """
                ).fetchone()[0]
            result[split] = {
                "unaffected_feature_value_mismatches": int(unchanged),
                "s3_s4_shared_feature_mismatches": int(shared),
            }
        if any(
            values["unaffected_feature_value_mismatches"]
            or values["s3_s4_shared_feature_mismatches"]
            for values in result.values()
        ):
            raise ValueError("Unchanged or shared feature values failed parity checks.")
        return result
    finally:
        connection.close()


def prepare_corrected_data() -> dict[str, Any]:
    existing_targets = [
        target.exists() for target in (FULL_VERSIONED, DEMO_VERSIONED)
    ]
    if any(existing_targets):
        if not all(
            (target / "correction_manifest.json").is_file()
            for target in (FULL_VERSIONED, DEMO_VERSIONED)
        ):
            raise FileExistsError(
                "A partial correction directory exists; refusing to overwrite it."
            )
        return verify_corrected_data()
    feature_builder = _load_script(
        "cohort_feature_builder", SRC / "02_cohort_features.py"
    )
    for target in (FULL_VERSIONED, DEMO_VERSIONED):
        target.mkdir(parents=True, exist_ok=True)
    _link_unmodified_inputs(FULL_SOURCE, FULL_VERSIONED)
    _link_unmodified_inputs(DEMO_SOURCE, DEMO_VERSIONED)
    connection = duckdb.connect(database=":memory:")
    try:
        _write_train_val_labels_and_diagnosis(connection, FULL_SOURCE, FULL_VERSIONED)
        _write_train_val_labels_and_diagnosis(connection, DEMO_SOURCE, DEMO_VERSIONED)
    finally:
        connection.close()
    feature_builder.write_diagnosis_rules(FULL_VERSIONED)
    feature_builder.write_diagnosis_rules(DEMO_VERSIONED)
    selected = _train_only_mapping(feature_builder, FULL_SOURCE, FULL_VERSIONED)
    _copy_mapping(FULL_VERSIONED, DEMO_VERSIONED)
    mapping = _mapping_rows(FULL_VERSIONED / "home_med_class_mapping.csv")
    if len(mapping) != 30:
        raise ValueError("The frozen TRAIN-only medication mapping is not exactly 30 rows.")

    _build_corrected_features(FULL_SOURCE, FULL_VERSIONED, mapping)
    _build_corrected_features(DEMO_SOURCE, DEMO_VERSIONED, mapping)
    if len(selected) != 30:
        raise RuntimeError("TRAIN-only medication discovery did not select 30 categories.")
    return verify_corrected_data()


def verify_corrected_data() -> dict[str, Any]:
    cohort_integrity = {
        "full": _assert_split_preservation(FULL_SOURCE, FULL_VERSIONED),
        "demo": _assert_split_preservation(DEMO_SOURCE, DEMO_VERSIONED),
    }
    feature_integrity = {
        "full": _verify_unaffected_and_shared_features(
            FULL_SOURCE, FULL_VERSIONED
        ),
        "demo": _verify_unaffected_and_shared_features(
            DEMO_SOURCE, DEMO_VERSIONED
        ),
    }
    mapping_impact: dict[str, dict[str, dict[str, int]]] = {}
    for key, source, target in (
        ("full", FULL_SOURCE, FULL_VERSIONED),
        ("demo", DEMO_SOURCE, DEMO_VERSIONED),
    ):
        connection = duckdb.connect(database=":memory:")
        try:
            mapping_impact[key] = _medication_feature_impact(
                connection,
                source,
                target,
                _mapping_rows(target / "home_med_class_mapping.csv"),
            )
        finally:
            connection.close()
    diagnosis_impact = _diagnosis_impact()
    full_provenance = mapping_provenance(FULL_VERSIONED)
    demo_provenance = mapping_provenance(DEMO_VERSIONED)
    if full_provenance != demo_provenance:
        raise ValueError("DEMO runtime mapping differs from the corrected model mapping.")
    if any(
        item["affected_stays"] or item["differing_stay_feature_pairs"]
        for item in diagnosis_impact["offline_feature_impacts"].values()
    ):
        raise RuntimeError("Historical diagnosis feature parity failed.")
    baseline = verify_baseline_archive()
    mapping_comparison = compare_medication_mappings()
    data_manifest: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "cohort_preserved": cohort_integrity,
        "unaffected_feature_integrity": feature_integrity,
        "medication_mapping_provenance": full_provenance,
        "medication_mapping_comparison": mapping_comparison,
        "medication_feature_impact": mapping_impact["full"],
        "diagnosis_impact": diagnosis_impact,
        "baseline_archive": baseline,
        "lab_parquet_regenerated": False,
        "lab_feature_values_changed_on_train_val": False,
        "test_labels_or_predictions_accessed": False,
        "test_feature_statistics_inspected": False,
        "held_out_feature_transform_applied_for_artifact_construction": True,
    }
    for target, key in ((FULL_VERSIONED, "full"), (DEMO_VERSIONED, "demo")):
        files = (
            "features.parquet",
            "features_s4.parquet",
            "labels.parquet",
            "diagnosis.parquet",
            "home_med_class_mapping.csv",
            "home_med_class_mapping.json",
            "diagnosis_rules.json",
        )
        file_hashes = {
            name: _sha256(target / name)
            for name in files
            if (target / name).is_file()
        }
        manifest = {
            **data_manifest,
            "medication_feature_impact": mapping_impact[key],
            "file_sha256": file_hashes,
        }
        (target / "correction_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return {
        **data_manifest,
        "demo_medication_feature_impact": mapping_impact["demo"],
    }


def compare_medication_mappings() -> dict[str, Any]:
    old_rows = _mapping_rows(FULL_SOURCE / "home_med_class_mapping.csv")
    new_rows = _mapping_rows(FULL_VERSIONED / "home_med_class_mapping.csv")
    old_by_feature = {row["feature_column"]: row["etcdescription"] for row in old_rows}
    new_by_feature = {row["feature_column"]: row["etcdescription"] for row in new_rows}
    old_categories = set(old_by_feature.values())
    new_categories = set(new_by_feature.values())
    changed = [
        {
            "category": old_by_feature[column],
            "old_feature_column": column,
            "new_feature_column": next(
                (
                    feature
                    for feature, category in new_by_feature.items()
                    if category == old_by_feature[column]
                ),
                None,
            ),
        }
        for column in old_by_feature
        if new_by_feature.get(column) != old_by_feature[column]
    ]
    return {
        "matching_categories": len(old_categories & new_categories),
        "removed_categories": sorted(old_categories - new_categories),
        "added_categories": sorted(new_categories - old_categories),
        "changed_category_to_column_assignments": changed,
        "changed_assignment_count": len(changed),
        "category_order_identical": [
            row["etcdescription"] for row in old_rows
        ] == [row["etcdescription"] for row in new_rows],
        "feature_names_identical": list(old_by_feature) == list(new_by_feature),
        "feature_columns": list(new_by_feature),
    }


def train_corrected_models() -> dict[str, Any]:
    if (MODEL_VERSIONED / "frozen_config.json").exists():
        raise FileExistsError(
            "Corrected model directory already exists; refusing to overwrite artifacts."
        )
    MODEL_VERSIONED.mkdir(parents=True, exist_ok=True)
    model_training = _load_script("model_training_artifacts", SRC / "03_models.py")
    model_training._read_model_frame.allow_test = False
    frame = model_training._read_model_frame(FULL_VERSIONED, ("train", "val"))
    provenance = mapping_provenance(FULL_VERSIONED)
    original_config = json.loads(
        (ROOT / "models" / "full" / "frozen_config.json").read_text(
            encoding="utf-8"
        )
    )
    backend = original_config["backend"]
    if backend != "lightgbm":
        raise ValueError("The original FULL model backend is not LightGBM.")
    started = time.perf_counter()
    config, records, fit_rows, sampled_frame = model_training._train_and_validate(
        frame,
        "full",
        MODEL_VERSIONED,
        REPORT_DIR / "figures",
        backend,
        None,
        feature_sets=("S3",),
        feature_provenance=provenance,
    )
    config["artifact_version"] = ARTIFACT_VERSION
    config["training_split"] = "train"
    config["validation_protocol"] = "existing VAL early stopping and S3 model selection"
    (MODEL_VERSIONED / "frozen_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validation = sampled_frame.loc[sampled_frame["split"] == "val"].reset_index(
        drop=True
    )
    s3_prediction_path = FULL_VERSIONED / "predictions_s3_val.parquet"
    model_training._save_predictions(records, validation, s3_prediction_path)
    old_predictions = pd.read_parquet(FULL_SOURCE / "predictions_val.parquet")
    unchanged = old_predictions.loc[
        old_predictions["feature_set"].isin(("S0", "S1", "S2"))
    ].copy()
    new_s3 = pd.read_parquet(s3_prediction_path)
    combined = pd.concat((unchanged, new_s3), ignore_index=True)
    combined = combined.sort_values(
        ["feature_set", "model", "stay_id"]
    ).reset_index(drop=True)
    combined.to_parquet(FULL_VERSIONED / "predictions_val.parquet", index=False)
    if set(combined["split"].unique()) != {"val"}:
        raise ValueError("Corrected validation predictions contain a non-VAL split.")
    return {
        "config": config,
        "records": records,
        "fit_rows": fit_rows,
        "train_rows": int(config["train_rows"]),
        "validation_rows": int(config["validation_rows"]),
        "runtime_seconds": float(time.perf_counter() - started),
        "prediction_rows": int(len(combined)),
    }


def load_existing_training() -> dict[str, Any]:
    config_path = MODEL_VERSIONED / "frozen_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("mapping_provenance") != mapping_provenance(FULL_VERSIONED):
        raise ValueError("Saved S3 models do not match the corrected feature mappings.")
    for model_name in ("S3_gbt", "S3_logistic"):
        model_path = MODEL_VERSIONED / config["models"][model_name]
        if not model_path.is_file():
            raise FileNotFoundError(f"Saved corrected model is missing: {model_path}")
    prediction_path = FULL_VERSIONED / "predictions_val.parquet"
    predictions = pd.read_parquet(
        prediction_path, columns=["split", "feature_set", "model", "stay_id"]
    )
    if set(predictions["split"].unique()) != {"val"}:
        raise ValueError("Saved corrected prediction artifact contains non-VAL rows.")
    return {
        "config": config,
        "records": {},
        "fit_rows": {},
        "train_rows": int(config["train_rows"]),
        "validation_rows": int(config["validation_rows"]),
        "runtime_seconds": float(sum(config["fit_seconds"].values())),
        "prediction_rows": int(len(predictions)),
    }


def run_corrected_evaluations() -> dict[str, Any]:
    if not (MODEL_VERSIONED / "frozen_config.json").is_file():
        raise FileNotFoundError("Corrected S3 model config is not available.")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    s4_module = _load_script("s4_model_training", SRC / "09_s4_model.py")
    s4_started = time.perf_counter()
    s4_report_path = REPORT_DIR / "s4_model_report.md"
    s4_module.run_s4_model(
        FULL_VERSIONED,
        MODEL_VERSIONED / "s4",
        s4_report_path,
        reference_report_path=None,
        validate_reference_report=False,
    )
    s4_runtime = time.perf_counter() - s4_started

    integration = _load_script("s4_corrected_integration", SRC / "10_s4_integration.py")
    routing = integration.run(output_dir=REPORT_DIR)
    workflow = _load_script("workflow_correction_evaluation", SRC / "04_workflow_eval.py")
    workflow_report = workflow.run_evaluation(output_dir=REPORT_DIR)
    return {
        "s4_runtime_seconds": float(s4_runtime),
        "s4_report": str(s4_report_path.relative_to(ROOT)),
        "routing": routing,
        "workflow_report": str(workflow_report.relative_to(ROOT)),
    }


def main() -> None:
    started = time.perf_counter()
    print("Preparing versioned corrected features; discovery is restricted to TRAIN.")
    data_summary = prepare_corrected_data()
    mapping_comparison = compare_medication_mappings()
    if (MODEL_VERSIONED / "frozen_config.json").is_file():
        training = load_existing_training()
        print("Reusing verified corrected S3 models and VAL predictions.")
    else:
        training = train_corrected_models()
    evaluations = run_corrected_evaluations()
    summary = {
        "data": data_summary,
        "mapping_comparison": mapping_comparison,
        "training": {
            "train_rows": training["train_rows"],
            "validation_rows": training["validation_rows"],
            "fit_seconds": training["config"]["fit_seconds"],
            "training_runtime_seconds": training["runtime_seconds"],
        },
        "evaluations": evaluations,
        "total_runtime_seconds": time.perf_counter() - started,
    }
    (REPORT_DIR / "correction_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        "Correction complete: "
        f"TRAIN={training['train_rows']}; VAL={training['validation_rows']}; "
        f"TEST evaluation=False; report data={REPORT_DIR.name}"
    )


if __name__ == "__main__":
    main()
