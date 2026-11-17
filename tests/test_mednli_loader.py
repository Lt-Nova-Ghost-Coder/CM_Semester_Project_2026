import json

import pytest

from src.mednli_loader import LABEL_MAP, load_mednli_data


def _write_split(directory, split, rows):
    path = directory / f"mli_{split}_v1.jsonl"
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row) + "\n")
    return path


def _valid_row(label, extra="metadata"):
    return {
        "pairID": extra,
        "sentence1": "synthetic premise",
        "sentence2": "synthetic hypothesis",
        "gold_label": label,
    }


def test_loads_lowercase_labels_detects_keys_and_reports_empty_fields(tmp_path):
    rows_by_split = {
        "train": [_valid_row("Entailment"), _valid_row("CONTRADICTION")],
        "dev": [_valid_row("Neutral")],
        "test": [
            _valid_row("entailment"),
            {**_valid_row(None), "sentence1": ""},
            _valid_row("[REDACTED]"),
            _valid_row("-"),
        ],
    }
    for split, rows in rows_by_split.items():
        _write_split(tmp_path, split, rows)

    label_map_path = tmp_path / "models" / "label_map.json"
    datasets, reports = load_mednli_data(tmp_path, label_map_path)

    assert datasets["train"]["label_id"].astype(int).tolist() == [0, 1]
    assert reports["train"]["detected_keys"] == [
        "gold_label",
        "pairID",
        "sentence1",
        "sentence2",
    ]
    assert reports["test"]["row_count"] == 4
    assert reports["test"]["label_distribution"] == {
        "(dash)": 1,
        "(missing)": 1,
        "(redacted)": 1,
        "entailment": 1,
    }
    assert reports["test"]["missing_or_empty_fields"]["sentence1"] == 1
    assert reports["test"]["has_valid_gold_labels"] is False
    assert json.loads(label_map_path.read_text(encoding="utf-8")) == LABEL_MAP


def test_raises_clear_error_when_keys_differ_from_first_line(tmp_path):
    _write_split(
        tmp_path,
        "train",
        [
            _valid_row("entailment"),
            {
                "sentence1": "synthetic premise",
                "sentence2": "synthetic hypothesis",
                "gold_label": "neutral",
            },
        ],
    )
    with pytest.raises(ValueError, match="key mismatch on line 2"):
        load_mednli_data(tmp_path, tmp_path / "label_map.json")


def test_raises_clear_error_when_first_line_lacks_required_key(tmp_path):
    _write_split(
        tmp_path,
        "train",
        [{"sentence1": "synthetic premise", "gold_label": "entailment"}],
    )
    with pytest.raises(ValueError, match="first line is missing required keys"):
        load_mednli_data(tmp_path, tmp_path / "label_map.json")
