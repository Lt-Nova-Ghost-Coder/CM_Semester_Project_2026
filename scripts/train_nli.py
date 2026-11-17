"""Fine-tune a clinical encoder on local MedNLI data, reporting aggregates only."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from scripts.run_baseline import _metrics, _save_confusion_matrix
from src.baseline import usable_rows
from src.mednli_loader import LABEL_MAP, load_mednli_data
from src.nli_model import (
    DEFAULT_MODEL_NAME,
    MAX_LENGTH,
    load_sequence_classifier,
    tokenize_pairs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "mednli"
LABEL_MAP_PATH = PROJECT_ROOT / "models" / "label_map.json"
MODEL_DIR = PROJECT_ROOT / "models" / "clinical_nli"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "clinical_nli_metrics.json"
HISTORY_PATH = OUTPUT_DIR / "clinical_nli_training_history.json"
CONFUSION_MATRIX_PATHS = {
    "dev": OUTPUT_DIR / "clinical_nli_confusion_matrix_dev.png",
    "test": OUTPUT_DIR / "clinical_nli_confusion_matrix_test.png",
}
SEED = 42
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_EPOCHS = 4


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max_train_samples",
        "--max-train-samples",
        type=_positive_int,
        default=None,
    )
    parser.add_argument(
        "--model_name",
        "--model-name",
        default=DEFAULT_MODEL_NAME,
    )
    parser.add_argument(
        "--batch_size",
        "--batch-size",
        type=_positive_int,
        default=16,
    )
    parser.add_argument("--eval_test", "--eval-test", action="store_true")
    return parser.parse_args(argv)


def _usable_frame(frame):
    return frame.loc[usable_rows(frame)].copy()


def _to_tokenized_dataset(frame, tokenizer) -> Dataset:
    pairs = list(zip(frame["sentence1"].tolist(), frame["sentence2"].tolist()))
    tokenized = tokenize_pairs(tokenizer, pairs, max_length=MAX_LENGTH)
    tokenized["labels"] = frame["label_id"].astype(int).tolist()
    return Dataset.from_dict(tokenized)


def _compute_metrics(eval_prediction) -> dict[str, float]:
    logits = eval_prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted = np.argmax(logits, axis=-1)
    labels = eval_prediction.label_ids
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(
            f1_score(
                labels,
                predicted,
                labels=sorted(LABEL_MAP.values()),
                average="macro",
                zero_division=0,
            )
        ),
    }


def _training_history(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    epochs: defaultdict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "train_loss": None,
            "validation_loss": None,
            "validation_macro_f1": None,
        }
    )
    for record in log_history:
        if "epoch" not in record:
            continue
        epoch = int(round(float(record["epoch"])))
        if "loss" in record:
            epochs[epoch]["train_loss"] = float(record["loss"])
        if "eval_loss" in record:
            epochs[epoch]["validation_loss"] = float(record["eval_loss"])
        if "eval_macro_f1" in record:
            epochs[epoch]["validation_macro_f1"] = float(
                record["eval_macro_f1"]
            )
    return [
        {"epoch": epoch, **epochs[epoch]}
        for epoch in sorted(epochs)
    ]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(data, output_file, indent=2, allow_nan=False)
        output_file.write("\n")


def train(args: argparse.Namespace) -> dict[str, Any]:
    datasets, split_reports = load_mednli_data(DATA_DIR, LABEL_MAP_PATH)
    train_frame = _usable_frame(datasets["train"])
    if args.max_train_samples is not None:
        train_frame = train_frame.head(args.max_train_samples)
    dev_frame = _usable_frame(datasets["dev"])
    if train_frame.empty:
        raise ValueError("Training split has no usable labeled examples")
    if dev_frame.empty:
        raise ValueError("Dev split has no usable labeled examples")

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = load_sequence_classifier(args.model_name)
    configure_output = MODEL_DIR / "checkpoints"
    train_dataset = _to_tokenized_dataset(train_frame, tokenizer)
    dev_dataset = _to_tokenized_dataset(dev_frame, tokenizer)
    use_fp16 = torch.cuda.is_available()
    steps_per_epoch = math.ceil(len(train_dataset) / args.batch_size)
    warmup_steps = math.ceil(steps_per_epoch * MAX_EPOCHS * WARMUP_RATIO)

    training_args = TrainingArguments(
        output_dir=str(configure_output),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        num_train_epochs=MAX_EPOCHS,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        optim="adamw_torch",
        fp16=use_fp16,
        dataloader_pin_memory=use_fp16,
        seed=SEED,
        data_seed=SEED,
        disable_tqdm=True,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    history = _training_history(trainer.state.log_history)

    dev_output = trainer.predict(dev_dataset, metric_key_prefix="dev")
    dev_predictions = np.argmax(dev_output.predictions, axis=-1).tolist()
    dev_labels = dev_output.label_ids.tolist()
    dev_metrics = _metrics(dev_labels, dev_predictions)
    _save_confusion_matrix(
        dev_metrics, CONFUSION_MATRIX_PATHS["dev"]
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(MODEL_DIR)
    _write_json(MODEL_DIR / "label_map.json", LABEL_MAP)
    _write_json(HISTORY_PATH, history)

    result: dict[str, Any] = {
        "model_name": args.model_name,
        "row_counts": {
            split: report["row_count"] for split, report in split_reports.items()
        },
        "usable_row_counts": {
            "train": len(train_frame),
            "dev": len(dev_frame),
        },
        "training": {
            "max_length": MAX_LENGTH,
            "batch_size": args.batch_size,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "warmup_steps": warmup_steps,
            "seed": SEED,
            "fp16": use_fp16,
            "epochs_completed": len(history),
        },
        "training_history_path": str(HISTORY_PATH.relative_to(PROJECT_ROOT)),
        "evaluation": {"dev": dev_metrics},
        "artifacts": {
            "model": str(MODEL_DIR.relative_to(PROJECT_ROOT)),
            "label_map": str(
                (MODEL_DIR / "label_map.json").relative_to(PROJECT_ROOT)
            ),
            "dev_confusion_matrix_png": str(
                CONFUSION_MATRIX_PATHS["dev"].relative_to(PROJECT_ROOT)
            ),
        },
    }

    if args.eval_test:
        test_report = split_reports["test"]
        test_frame = _usable_frame(datasets["test"])
        result["usable_row_counts"]["test"] = len(test_frame)
        if not test_report["has_valid_gold_labels"]:
            result["evaluation"]["test"] = {
                "skipped": True,
                "reason": "invalid_gold_labels",
            }
        elif test_frame.empty:
            result["evaluation"]["test"] = {
                "skipped": True,
                "reason": "no_usable_examples",
            }
        else:
            test_dataset = _to_tokenized_dataset(test_frame, tokenizer)
            test_output = trainer.predict(test_dataset, metric_key_prefix="test")
            test_predictions = np.argmax(test_output.predictions, axis=-1).tolist()
            test_labels = test_output.label_ids.tolist()
            test_metrics = _metrics(test_labels, test_predictions)
            _save_confusion_matrix(
                test_metrics, CONFUSION_MATRIX_PATHS["test"]
            )
            result["evaluation"]["test"] = test_metrics
            result["artifacts"]["test_confusion_matrix_png"] = str(
                CONFUSION_MATRIX_PATHS["test"].relative_to(PROJECT_ROOT)
            )

    _write_json(METRICS_PATH, result)
    return result


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = train(args)
    print(
        json.dumps(
            {
                "row_counts": result["row_counts"],
                "usable_row_counts": result["usable_row_counts"],
                "epochs_completed": result["training"]["epochs_completed"],
                "evaluation": result["evaluation"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
