import json

import pandas as pd
import pytest

from src.baseline import build_pipeline, combine_pairs


def _write_split(directory, split, labels):
    path = directory / f"mli_{split}_v1.jsonl"
    with path.open("w", encoding="utf-8") as output_file:
        for index, label in enumerate(labels):
            output_file.write(
                json.dumps(
                    {
                        "pairID": f"{split}-{index}",
                        "sentence1": "synthetic common premise",
                        "sentence2": "synthetic common hypothesis",
                        "gold_label": label,
                    }
                )
                + "\n"
            )


def test_tfidf_logistic_pipeline_trains_and_predicts():
    data = pd.DataFrame(
        {
            "sentence1": [
                "cats share space",
                "cats share space",
                "dogs share space",
                "dogs share space",
                "birds share space",
                "birds share space",
            ],
            "sentence2": [
                "cats share space",
                "cats share room",
                "dogs share space",
                "dogs share room",
                "birds share space",
                "birds share room",
            ],
        }
    )
    labels = [0, 0, 1, 1, 2, 2]
    model = build_pipeline(c=1)
    model.fit(combine_pairs(data), labels)

    predictions = model.predict(combine_pairs(data))

    assert len(predictions) == len(data)
    assert set(predictions).issubset({0, 1, 2})


@pytest.mark.parametrize(
    ("test_labels", "expect_test_metrics"),
    [
        (["entailment", "contradiction", "neutral"], True),
        (["entailment", "-", "neutral"], False),
    ],
)
def test_runner_saves_model_metrics_and_gates_test_evaluation(
    tmp_path, monkeypatch, test_labels, expect_test_metrics
):
    from scripts import run_baseline

    data_dir = tmp_path / "mednli"
    data_dir.mkdir()
    _write_split(
        data_dir,
        "train",
        ["entailment", "entailment", "contradiction", "contradiction", "neutral", "neutral"],
    )
    _write_split(data_dir, "dev", ["entailment", "contradiction", "neutral"])
    _write_split(data_dir, "test", test_labels)

    output_dir = tmp_path / "outputs"
    model_path = tmp_path / "models" / "baseline" / "baseline.joblib"
    label_map_path = tmp_path / "models" / "label_map.json"
    monkeypatch.setattr(run_baseline, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_baseline, "DATA_DIR", data_dir)
    monkeypatch.setattr(run_baseline, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(run_baseline, "METRICS_PATH", output_dir / "baseline_metrics.json")
    monkeypatch.setattr(run_baseline, "MODEL_PATH", model_path)
    monkeypatch.setattr(run_baseline, "LABEL_MAP_PATH", label_map_path)
    monkeypatch.setattr(
        run_baseline,
        "CONFUSION_MATRIX_PATHS",
        {
            "dev": output_dir / "confusion_matrix_dev.png",
            "test": output_dir / "confusion_matrix_test.png",
        },
    )

    result = run_baseline.run_baseline()

    assert model_path.is_file()
    assert label_map_path.is_file()
    assert (output_dir / "baseline_metrics.json").is_file()
    assert (output_dir / "confusion_matrix_dev.png").is_file()
    has_test_metrics = not result["evaluation"]["test"].get("skipped", False)
    assert has_test_metrics is expect_test_metrics
    assert ("test_confusion_matrix_png" in result["artifacts"]) is expect_test_metrics
