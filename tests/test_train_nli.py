import json
from argparse import Namespace
from pathlib import Path

import pytest
from transformers import AutoModelForSequenceClassification, BertConfig, BertTokenizerFast

from scripts import train_nli
from src.nli_model import configure_label_mapping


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


def _tiny_local_model(directory):
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "synthetic",
        "common",
        "premise",
        "hypothesis",
    ]
    vocab_path = directory / "vocab.txt"
    vocab_path.write_text("\n".join(vocabulary), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
    config = BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    configure_label_mapping(config)
    model = AutoModelForSequenceClassification.from_config(config)
    tokenizer.save_pretrained(directory)
    model.save_pretrained(directory)


@pytest.mark.parametrize("eval_test", [False, True])
def test_training_uses_tiny_local_model_and_gates_test_step(
    tmp_path, monkeypatch, eval_test
):
    data_dir = tmp_path / "mednli"
    data_dir.mkdir()
    _write_split(
        data_dir,
        "train",
        [
            "entailment",
            "entailment",
            "contradiction",
            "contradiction",
            "neutral",
            "neutral",
        ],
    )
    _write_split(data_dir, "dev", ["entailment", "contradiction", "neutral"])
    _write_split(data_dir, "test", ["entailment", "contradiction", "neutral"])

    model_source = tmp_path / "tiny_model"
    model_source.mkdir()
    _tiny_local_model(model_source)

    model_dir = tmp_path / "models" / "clinical_nli"
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(train_nli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train_nli, "DATA_DIR", data_dir)
    monkeypatch.setattr(train_nli, "LABEL_MAP_PATH", tmp_path / "models" / "label_map.json")
    monkeypatch.setattr(train_nli, "MODEL_DIR", model_dir)
    monkeypatch.setattr(train_nli, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(train_nli, "METRICS_PATH", output_dir / "clinical_nli_metrics.json")
    monkeypatch.setattr(
        train_nli, "HISTORY_PATH", output_dir / "clinical_nli_training_history.json"
    )
    monkeypatch.setattr(
        train_nli,
        "CONFUSION_MATRIX_PATHS",
        {
            "dev": output_dir / "clinical_nli_confusion_matrix_dev.png",
            "test": output_dir / "clinical_nli_confusion_matrix_test.png",
        },
    )
    monkeypatch.setattr(train_nli, "MAX_EPOCHS", 1)

    result = train_nli.train(
        Namespace(
            max_train_samples=6,
            model_name=str(model_source),
            batch_size=3,
            eval_test=eval_test,
        )
    )

    assert (model_dir / "config.json").is_file()
    assert (model_dir / "tokenizer_config.json").is_file()
    assert (model_dir / "label_map.json").is_file()
    assert (output_dir / "clinical_nli_metrics.json").is_file()
    assert (output_dir / "clinical_nli_training_history.json").is_file()
    assert Path(result["training_history_path"]).name == "clinical_nli_training_history.json"
    assert ("test" in result["evaluation"]) is eval_test
    assert result["training"]["epochs_completed"] == 1
