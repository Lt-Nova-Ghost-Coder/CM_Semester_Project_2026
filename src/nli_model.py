"""Clinical sequence-classification model and privacy-conscious pair inference."""

from pathlib import Path
from typing import Any, Sequence

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from src.mednli_loader import LABEL_MAP

MAX_LENGTH = 128
ID_TO_LABEL = {label_id: label for label, label_id in LABEL_MAP.items()}
DEFAULT_MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
DEFAULT_MODEL_DIR = Path("models/clinical_nli")


def configure_label_mapping(config: Any) -> Any:
    """Apply the shared MedNLI label IDs to a model config."""
    config.num_labels = len(LABEL_MAP)
    config.label2id = dict(LABEL_MAP)
    config.id2label = dict(ID_TO_LABEL)
    return config


def load_sequence_classifier(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load a pretrained encoder with a newly initialized three-class head."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_MAP),
        label2id=dict(LABEL_MAP),
        id2label=dict(ID_TO_LABEL),
    )


def tokenize_pairs(
    tokenizer: PreTrainedTokenizerBase,
    pairs: Sequence[tuple[str, str]],
    max_length: int = MAX_LENGTH,
    padding: bool | str = False,
    return_tensors: str | None = None,
) -> dict[str, Any]:
    """Tokenize premise/hypothesis pairs without exposing their text."""
    if not pairs:
        return {"input_ids": []}
    for pair in pairs:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or not all(isinstance(sentence, str) for sentence in pair)
        ):
            raise ValueError("Each input must be a pair of strings")
    premises, hypotheses = zip(*pairs)
    encoded = tokenizer(
        list(premises),
        list(hypotheses),
        truncation=True,
        max_length=max_length,
        padding=padding,
        return_tensors=return_tensors,
    )
    return dict(encoded)


def predict_pairs(
    pairs: list[tuple[str, str]],
    model: Any | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    batch_size: int = 16,
    device: str | torch.device | None = None,
) -> list[dict[str, Any]]:
    """Return each predicted label and its three named class probabilities."""
    if not pairs:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if (model is None) != (tokenizer is None):
        raise ValueError("Provide both model and tokenizer, or neither")
    if model is None:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(target_device)
    model.eval()
    predictions: list[dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            encoded = tokenize_pairs(
                tokenizer,
                batch,
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            )
            device_inputs = {
                name: tensor.to(target_device) for name, tensor in encoded.items()
            }
            probabilities = torch.softmax(
                model(**device_inputs).logits, dim=-1
            ).cpu().tolist()
            for class_probabilities in probabilities:
                predicted_id = max(
                    range(len(class_probabilities)),
                    key=class_probabilities.__getitem__,
                )
                predictions.append(
                    {
                        "label": ID_TO_LABEL[predicted_id],
                        "probabilities": {
                            ID_TO_LABEL[index]: float(probability)
                            for index, probability in enumerate(class_probabilities)
                        },
                    }
                )
    return predictions
