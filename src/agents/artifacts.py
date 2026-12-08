"""Versioned feature/model paths and mapping-provenance validation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from .icd_classification import rule_checksum


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_VERSION = "feature_leakage_v2"


def processed_dir_for(data_dir: str) -> Path:
    if data_dir not in {"demo", "full"}:
        raise ValueError("data_dir must be demo or full.")
    base = ROOT / "data" / "processed" / data_dir
    versioned = base / "corrections" / ARTIFACT_VERSION
    model_config = (
        ROOT
        / "models"
        / "full"
        / "corrections"
        / ARTIFACT_VERSION
        / "frozen_config.json"
    )
    if model_config.is_file():
        if versioned.is_dir():
            return versioned
        raise FileNotFoundError(
            f"Missing matching {data_dir} feature artifacts for {ARTIFACT_VERSION}."
        )
    return base


def model_dir_for(data_dir: str) -> Path:
    if data_dir not in {"demo", "full"}:
        raise ValueError("data_dir must be demo or full.")
    if data_dir == "demo":
        demo_model = ROOT / "models" / "demo"
        if (demo_model / "frozen_config.json").is_file():
            return demo_model
    versioned = ROOT / "models" / "full" / "corrections" / ARTIFACT_VERSION
    if (versioned / "frozen_config.json").is_file():
        return versioned
    return ROOT / "models" / "full"


def mapping_provenance(processed_dir: Path) -> dict[str, str]:
    mapping_path = processed_dir / "home_med_class_mapping.csv"
    mapping_metadata_path = processed_dir / "home_med_class_mapping.json"
    rules_path = processed_dir / "diagnosis_rules.json"
    for path in (mapping_path, mapping_metadata_path, rules_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required feature provenance is missing: {path.name}")

    metadata = json.loads(mapping_metadata_path.read_text(encoding="utf-8"))
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    with mapping_path.open("r", encoding="utf-8", newline="") as stream:
        rows = [
            {
                "feature_column": row["feature_column"],
                "etcdescription": row["etcdescription"],
            }
            for row in csv.DictReader(stream)
        ]
    mapping_bytes = json.dumps(
        rows, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    mapping_digest = hashlib.sha256(mapping_bytes).hexdigest()
    mapping_file_digest = hashlib.sha256(mapping_path.read_bytes()).hexdigest()
    rules_digest = rule_checksum()
    if (
        metadata.get("fitting_split") != "train"
        or metadata.get("mapping_sha256") != mapping_digest
        or metadata.get("mapping_file_sha256") != mapping_file_digest
        or rules.get("rule_sha256") != rules_digest
        or rules.get("fitting_split") != "none"
        or rules.get("data_dependent") is not False
    ):
        raise ValueError("Feature mapping metadata or checksum validation failed.")
    return {
        "artifact_version": ARTIFACT_VERSION,
        "medication_mapping_sha256": mapping_digest,
        "medication_mapping_file_sha256": mapping_file_digest,
        "diagnosis_rule_sha256": rules_digest,
    }


def validate_mapping_provenance(
    expected: dict[str, Any] | None, processed_dir: Path
) -> None:
    if expected is None:
        raise ValueError("Model config is missing frozen feature mapping provenance.")
    actual = mapping_provenance(processed_dir)
    if expected != actual:
        raise ValueError("Model and feature mapping provenance do not match.")
