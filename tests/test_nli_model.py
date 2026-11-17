from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    AutoModelForSequenceClassification,
    BertConfig,
    PreTrainedTokenizerFast,
)

from src.mednli_loader import LABEL_MAP
from src.nli_model import (
    configure_label_mapping,
    predict_pairs,
    tokenize_pairs,
)


def _tiny_components():
    vocabulary = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "premise": 4,
        "hypothesis": 5,
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocabulary["[CLS]"]), ("[SEP]", vocabulary["[SEP]"])],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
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
    return tokenizer, model, config


def test_tokenizes_pairs_and_applies_mednli_label_mapping():
    tokenizer, _, config = _tiny_components()

    encoded = tokenize_pairs(
        tokenizer,
        [("premise", "hypothesis")],
        max_length=8,
    )

    assert len(encoded["input_ids"]) == 1
    assert len(encoded["input_ids"][0]) <= 8
    assert config.label2id == LABEL_MAP
    assert config.num_labels == 3


def test_predict_pairs_returns_label_and_three_probabilities():
    tokenizer, model, _ = _tiny_components()

    predictions = predict_pairs(
        [("premise", "hypothesis"), ("hypothesis", "premise")],
        model=model,
        tokenizer=tokenizer,
        device="cpu",
    )

    assert len(predictions) == 2
    for prediction in predictions:
        assert prediction["label"] in LABEL_MAP
        assert set(prediction["probabilities"]) == set(LABEL_MAP)
        assert len(prediction["probabilities"]) == 3
        assert abs(sum(prediction["probabilities"].values()) - 1.0) < 1e-6
