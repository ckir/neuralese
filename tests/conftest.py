"""Shared fixtures: tiny randomly initialised models, built offline from local configs."""

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from neuralese.thoughts.model import CHECK_PROMPTS, LoadedModel

UNKNOWN = "[UNK]"
END_OF_TEXT = "<|endoftext|>"
# Words the tests use in their prompts, besides the ones in CHECK_PROMPTS.
EXTRA_WORDS = ("cat", "sat", "on", "the", "mat", "and", "then", "slept", "a")


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    words = [UNKNOWN, END_OF_TEXT]
    for text in (*CHECK_PROMPTS, " ".join(EXTRA_WORDS)):
        for word in text.split():
            if word not in words:
                words.append(word)
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token=UNKNOWN))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token=UNKNOWN,
        eos_token=END_OF_TEXT,
        pad_token=END_OF_TEXT,
        padding_side="left",
    )


def _tiny_model(architecture: str, vocab_size: int):
    torch.manual_seed(0)
    if architecture == "qwen2":
        return Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=vocab_size,
                hidden_size=32,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=2,
                intermediate_size=64,
            )
        )
    return GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            intermediate_size=64,
        )
    )


@pytest.fixture(params=["qwen2", "gpt_neox"])
def tiny_lm(request) -> LoadedModel:
    tokenizer = tiny_tokenizer()
    model = _tiny_model(request.param, len(tokenizer)).eval()
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        model_id="tiny",
        revision="none",
        number_format="float32",
    )


@pytest.fixture
def sample_csv() -> Path:
    """A small hand-written file with the real question columns; uids 4 and 7 fall in the test split."""
    return Path(__file__).parent / "data" / "twohop_sample.csv"
