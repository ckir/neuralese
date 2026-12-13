"""Shared fixtures: tiny randomly initialised models, built offline from local configs."""

import dataclasses
import types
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

from neuralese import stage0
from neuralese.messages.agents import train_agents
from neuralese.messages.corpus import load_corpus, split_rounds
from neuralese.messages.listener import train_listener
from neuralese.messages.translate import calibrate
from neuralese.thoughts import filters
from neuralese.thoughts.model import CHECK_PROMPTS, LoadedModel
from neuralese.thoughts.questions import load_questions, sample
from tests.messages_corpus import tiny_settings, write_corpus

SETTINGS = tiny_settings()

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


# --- shared by more than one test module ---------------------------------------------------------


# Single words the tiny tokenizer knows, one per question, so no two facts (and no two answers) share a
# first token: the sample file's own names are all the unknown token there, and the pair filters
# (same_fact_token, same_answer_token) would drop every pair.
FACTS = {0: "France", 1: "Dune", 2: "slept", 3: "mat"}
ANSWERS = {0: "cat", 1: "sat", 2: "then", 3: "and"}


def novel_questions():
    """The four questions of one category in the sample file, in one split so they can pair, with names the model can tell apart."""
    questions = [
        q for q in load_questions(Path(__file__).parent / "data" / "twohop_sample.csv") if q.uid in (0, 1, 2, 3)
    ]
    assert len(questions) == 4 and len({q.category for q in questions}) == 1
    return [
        dataclasses.replace(
            q, split="train", fact=FACTS[q.uid], answer=ANSWERS[q.uid], answer_aliases=(ANSWERS[q.uid],)
        )
        for q in questions
    ]


def install_known(monkeypatch, lm, questions, known_uids):
    """The model answers every prompt of a known question correctly and every other prompt with a token that is no name."""

    def token(word):
        return lm.tokenizer(word, add_special_tokens=False).input_ids[0]

    wrong = token("a")
    table = {}
    for q in questions:
        if q.uid in known_uids:
            table[q.prompt] = table[q.step2_prompt] = token(q.answer)
            table[q.step1_prompt] = token(q.fact)
    monkeypatch.setattr(filters, "top_next_tokens", lambda model, prompts, **_: [table.get(p, wrong) for p in prompts])


@pytest.fixture
def offline(monkeypatch, tiny_lm, sample_csv, tmp_path):
    """Everything that touches the network replaced; the real filters and model code run on the tiny model."""
    seen = types.SimpleNamespace(fetch=[], download=[], load=[], load_questions=[], prompts=[], captured=[])
    monkeypatch.setattr(stage0, "fetch_pinned", lambda *args, **kw: seen.fetch.append(args) or sample_csv)
    monkeypatch.setattr(stage0, "_download_model", lambda key: seen.download.append(key))
    monkeypatch.setattr(stage0, "load_model", lambda key, fmt, device="auto": seen.load.append((key, fmt)) or tiny_lm)

    real_load = stage0.load_questions
    monkeypatch.setattr(
        stage0, "load_questions", lambda path, **kw: seen.load_questions.append(kw) or real_load(path, **kw)
    )

    real_top = stage0.top_next_tokens

    def top(lm, prompts, **kw):
        seen.prompts.extend(prompts)
        return real_top(lm, prompts, **kw)

    monkeypatch.setattr(stage0, "top_next_tokens", top)
    monkeypatch.setattr(filters, "top_next_tokens", top)
    real_capture = stage0.capture
    monkeypatch.setattr(stage0, "capture", lambda lm, p: seen.captured.append(p) or real_capture(lm, p))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path / "cache"))
    return seen


@pytest.fixture
def novel(offline, monkeypatch, tiny_lm):
    """The offline commands on the four questions of `novel_questions`, all known to the model."""
    questions = novel_questions()
    monkeypatch.setattr(
        stage0, "load_questions", lambda path, **kw: offline.load_questions.append(kw) or list(questions)
    )
    install_known(monkeypatch, tiny_lm, questions, {0, 1, 2, 3})
    offline.questions = questions
    offline.order = [q.uid for q in sample(questions, 4)]  # the order a shard is cut from
    return offline


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Listeners (translator's: half A seed 10; scoring: half B seed 20), three agent seeds and a calibration, made once."""
    path = write_corpus(tmp_path_factory.mktemp("score") / "corpus.csv", games_per_part=4)
    corpus = load_corpus(path)
    training = split_rounds(corpus, "train")
    half_a = split_rounds(corpus, "train", half="A")
    half_b = split_rounds(corpus, "train", half="B")
    development = split_rounds(corpus, "development")
    translators, translator_vocabulary = train_listener(half_a, seed=10, settings=SETTINGS)
    scoring, scoring_vocabulary = train_listener(half_b, seed=20, settings=SETTINGS)
    agents = {seed: train_agents(training, seed=seed, settings=SETTINGS) for seed in (0, 1, 2)}
    translator = calibrate(development, agents, translators, translator_vocabulary, half_a, training, settings=SETTINGS)
    return {
        "path": path,
        "corpus": corpus,
        "training": training,
        "development": development,
        "test": split_rounds(corpus, "test"),
        "agents": agents,
        "translator_listener": translators,
        "translator_vocabulary": translator_vocabulary,
        "scoring_listener": scoring,
        "scoring_vocabulary": scoring_vocabulary,
        "translator": translator,
    }
