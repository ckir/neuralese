"""Shared fixtures: tiny randomly initialised models, built offline from local configs."""

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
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


# Text the byte-level tokenizer below is trained on, all in memory.
SPACED_TRAINING_TEXT = (
    *CHECK_PROMPTS,
    " ".join(EXTRA_WORDS),
    "George Orwell wrote Animal Farm and Nineteen Eighty-Four.",
    "The author of Animal Farm was born in India. The capital of France is called Paris.",
    "Orwell was born in Motihari. The author of Dune was born in Brooklyn.",
)


def spaced_tokenizer() -> PreTrainedTokenizerFast:
    """A byte-level BPE tokenizer (vocabulary size 300) trained in memory: ' Orwell' and 'Orwell' start differently."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        SPACED_TRAINING_TEXT,
        trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=[END_OF_TEXT],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token=END_OF_TEXT,
        pad_token=END_OF_TEXT,
        padding_side="left",
    )


@pytest.fixture
def spaced_tokenizer_lm() -> LoadedModel:
    tokenizer = spaced_tokenizer()
    return LoadedModel(
        model=_tiny_model("qwen2", len(tokenizer)).eval(),
        tokenizer=tokenizer,
        model_id="tiny-spaced",
        revision="none",
        number_format="float32",
    )


@pytest.fixture
def sample_csv() -> Path:
    """A small hand-written file with the real question columns; uids 4 and 7 fall in the test split."""
    return Path(__file__).parent / "data" / "twohop_sample.csv"


@pytest.fixture(scope="session", autouse=True)
def single_threaded_torch():
    """On the tiny test models torch's default thread pool costs far more than it saves."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
