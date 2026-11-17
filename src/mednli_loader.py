"""Load and summarize local MedNLI JSONL splits without exposing sentence text."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_KEYS = ("sentence1", "sentence2", "gold_label")
LABEL_MAP = {
    "entailment": 0,
    "contradiction": 1,
    "neutral": 2,
}
SPLIT_FILES = {
    "train": "mli_train_v1.jsonl",
    "dev": "mli_dev_v1.jsonl",
    "test": "mli_test_v1.jsonl",
}


def _is_empty(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def _normalize_label(value: Any) -> str | None:
    if _is_empty(value):
        return None
    return value.strip().lower()


def _label_bucket(normalized: str | None) -> str:
    if normalized is None:
        return "(missing)"
    if "redacted" in normalized:
        return "(redacted)"
    if normalized == "-":
        return "(dash)"
    if normalized not in LABEL_MAP:
        return "(invalid)"
    return normalized


def _read_split(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    first_keys: set[str] | None = None

    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path.name}: invalid JSON on line {line_number}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"{path.name}: expected a JSON object on line {line_number}"
                )

            keys = set(record)
            if first_keys is None:
                first_keys = keys
                missing_keys = set(REQUIRED_KEYS) - first_keys
                if missing_keys:
                    raise ValueError(
                        f"{path.name}: first line is missing required keys: "
                        f"{', '.join(sorted(missing_keys))}"
                    )
            elif keys != first_keys:
                missing_keys = sorted(first_keys - keys)
                extra_keys = sorted(keys - first_keys)
                differences = []
                if missing_keys:
                    differences.append(f"missing keys: {', '.join(missing_keys)}")
                if extra_keys:
                    differences.append(f"unexpected keys: {', '.join(extra_keys)}")
                raise ValueError(
                    f"{path.name}: key mismatch on line {line_number} "
                    f"({'; '.join(differences)})"
                )
            rows.append({key: record.get(key) for key in REQUIRED_KEYS})

    if first_keys is None:
        raise ValueError(f"{path.name}: JSONL file has no records")

    frame = pd.DataFrame(rows, columns=REQUIRED_KEYS)
    normalized_labels = [
        _normalize_label(value) for value in frame["gold_label"]
    ]
    frame["label_id"] = pd.Series(
        [
            LABEL_MAP.get(label) if label is not None else pd.NA
            for label in normalized_labels
        ],
        dtype="Int64",
    )

    label_counts: dict[str, int] = {}
    for label in normalized_labels:
        bucket = _label_bucket(label)
        label_counts[bucket] = label_counts.get(bucket, 0) + 1

    missing_or_empty = {
        key: int(frame[key].map(_is_empty).sum()) for key in REQUIRED_KEYS
    }
    invalid_label_counts = {
        category: count
        for category, count in label_counts.items()
        if category not in LABEL_MAP
    }
    report: dict[str, Any] = {
        "row_count": len(frame),
        "detected_keys": sorted(first_keys),
        "label_distribution": dict(sorted(label_counts.items())),
        "missing_or_empty_fields": missing_or_empty,
        "invalid_gold_label_counts": dict(sorted(invalid_label_counts.items())),
    }
    return frame, report


def load_mednli_data(
    data_dir: str | Path = "data/raw/mednli",
    label_map_path: str | Path = "models/label_map.json",
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load all MedNLI splits and persist the normalized label-to-ID mapping."""
    root = Path(data_dir)
    datasets: dict[str, pd.DataFrame] = {}
    reports: dict[str, Any] = {}
    for split, filename in SPLIT_FILES.items():
        frame, report = _read_split(root / filename)
        datasets[split] = frame
        reports[split] = report

    test_report = reports["test"]
    test_valid = (
        test_report["row_count"] > 0
        and not test_report["invalid_gold_label_counts"]
    )
    reports["test"]["has_valid_gold_labels"] = test_valid
    reports["test"]["invalid_gold_labels_present"] = not test_valid

    mapping_path = Path(label_map_path)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    with mapping_path.open("w", encoding="utf-8") as mapping_file:
        json.dump(LABEL_MAP, mapping_file, indent=2)
        mapping_file.write("\n")

    return datasets, reports
