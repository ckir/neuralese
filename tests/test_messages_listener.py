import dataclasses
from pathlib import Path

import pytest
import torch

from neuralese import records
from neuralese.messages.corpus import load_corpus, split_rounds
from neuralese.messages.listener import (
    HumanListener,
    Vocabulary,
    beliefs,
    load_listener,
    save_listener,
    train_listener,
)
from tests.messages_corpus import tiny_settings, write_corpus


def make_record(half: str = "A", seed: int = 10) -> records.StoredRecord:
    return records.StoredRecord(
        part_type="listener",
        role="translator's listener",
        split="train",
        seed=seed,
        number_format="float32",
        code_version="test",
        inputs={"train_half": half},
    )


def colours_of(rounds) -> torch.Tensor:
    return torch.tensor([round_.colours for round_ in rounds])


def accuracy(listener, rounds, *, reverse: bool = False) -> float:
    colours = colours_of(rounds)
    targets = torch.tensor([round_.target for round_ in rounds])
    if reverse:
        colours, targets = colours.flip(1), 2 - targets
    with torch.inference_mode():
        logits = listener([round_.description for round_ in rounds], colours)
    return (logits.argmax(dim=1) == targets).float().mean().item()


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    path = write_corpus(tmp_path_factory.mktemp("corpus") / "corpus.csv")
    corpus = load_corpus(path)
    return {
        "train": split_rounds(corpus, "train", half="A"),
        "development": split_rounds(corpus, "development"),
    }


@pytest.fixture(scope="module")
def trained(synthetic):
    return train_listener(synthetic["train"], seed=10, settings=tiny_settings())


def untrained(seed: int = 3) -> HumanListener:
    torch.manual_seed(seed)
    return HumanListener(Vocabulary(("red", "blue", "green")), tiny_settings())


def test_vocabulary_unknown_and_truncation():
    v = Vocabulary.build(["red red", "blue"], min_count=2)
    assert v.words == ("red",)
    assert v.encode("zzz qqq", 20) == [1] and v.encode("", 20) == [1]
    assert v.encode(" ".join(["red"] * 30), 20) == [2] * 20


def test_vocabulary_builds_its_word_index_once_and_stays_equal_and_hashable():
    v = Vocabulary(("red", "blue"))
    assert v.encode("blue red zzz", 20) == [3, 2, 1]
    index = v._index
    assert v.encode("red", 20) == [2] and v._index is index
    assert v == Vocabulary(("red", "blue")) and hash(v) == hash(Vocabulary(("red", "blue")))


def test_vocabulary_orders_by_count_then_word():
    v = Vocabulary.build(["pink blue blue", "red red", "green"], min_count=1)
    assert v.words == ("blue", "red", "green", "pink")
    assert v.encode("pink zzz blue", 20) == [5, 1, 2]


def test_listener_is_permutation_equivariant():
    listener = untrained()
    generator = torch.Generator().manual_seed(0)
    colours = torch.randint(0, 100, (6, 3, 3), generator=generator)
    descriptions = ["red", "blue green", "zzz", "", "green red blue", "red red"]
    permutation = torch.tensor([2, 0, 1])
    with torch.inference_mode():
        original = listener(descriptions, colours)
        permuted = listener(descriptions, colours[:, permutation])
    assert torch.allclose(original[:, permutation], permuted, atol=1e-6)


def test_text_encoding_ignores_padding():
    # A description is encoded at its own length: the zero padding batched in behind a shorter description must not
    # reach the GRU, so a description encodes the same alone as beside a much longer one. (The assertions below pin
    # the definition, "same input -> same vector"; no figure here is read off the code.)
    listener = untrained()
    listener.eval()
    short, long = "red", "red blue green red blue green"
    with torch.inference_mode():
        short_alone = listener.encode_text([short])[0]
        long_alone = listener.encode_text([long])[0]
        batched = listener.encode_text([short, long])
    assert torch.allclose(batched[0], short_alone, atol=1e-6)
    assert torch.allclose(batched[1], long_alone, atol=1e-6)
    # The two descriptions really do encode differently, so the equalities above are not trivially met.
    assert not torch.allclose(short_alone, long_alone, atol=1e-3)


def test_listener_ignores_corpus_slot_order(trained, synthetic):
    listener, _ = trained
    rounds = synthetic["development"]
    assert accuracy(listener, rounds, reverse=True) == accuracy(listener, rounds)


def test_listener_learns_the_synthetic_corpus(trained, synthetic):
    listener, vocabulary = trained
    assert set(vocabulary.words) >= {"red", "blue"}
    assert accuracy(listener, synthetic["development"]) >= 0.9


def test_training_is_deterministic_for_a_seed(synthetic):
    settings = dataclasses.replace(tiny_settings(), listener_epochs=2)
    first, _ = train_listener(synthetic["train"], seed=5, settings=settings)
    second, _ = train_listener(synthetic["train"], seed=5, settings=settings)
    other, _ = train_listener(synthetic["train"], seed=6, settings=settings)
    a, b, c = first.state_dict(), second.state_dict(), other.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[name], b[name]) for name in a)
    assert any(not torch.equal(a[name], c[name]) for name in a)



def test_listener_training_runs_at_the_pinned_thread_count(synthetic, monkeypatch):
    seen = []
    real = torch.nn.functional.cross_entropy

    def spy(*args, **kwargs):
        seen.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", spy)
    before = torch.get_num_threads()
    train_listener(synthetic["train"], seed=0, settings=dataclasses.replace(tiny_settings(), compute_threads=3))
    assert seen and set(seen) == {3}
    assert torch.get_num_threads() == before


def test_listener_training_restores_the_thread_count_on_an_error(synthetic, monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", failing)
    before = torch.get_num_threads()
    with pytest.raises(RuntimeError, match="boom"):
        train_listener(synthetic["train"], seed=0, settings=dataclasses.replace(tiny_settings(), compute_threads=3))
    assert torch.get_num_threads() == before


def test_beliefs_build_no_graph():
    listener = untrained()
    listener.train()
    colours = torch.randint(0, 100, (2, 3, 3, 3))
    texts = listener.encode_text(["red", "blue"])
    result = beliefs(listener, texts, colours, floor=1e-6)
    assert result.requires_grad is False


def test_beliefs_are_floored_distributions():
    listener = untrained()
    floor = 1e-3
    colours = torch.randint(0, 100, (4, 5, 3, 3))
    with torch.inference_mode():
        texts = listener.encode_text(["red", "blue", "green red", "zzz", "red red red"])
    result = beliefs(listener, texts, colours, floor=floor)
    assert result.shape == (4, 5, 5, 3)
    assert torch.allclose(result.sum(dim=-1), torch.ones(4, 5, 5), atol=1e-6)
    assert result.min().item() >= floor / (1 + 3 * floor)


def test_beliefs_floor_applies_to_a_confident_listener():
    listener = untrained()
    with torch.no_grad():
        for parameter in listener.parameters():
            parameter.mul_(20)
    colours = torch.randint(0, 100, (3, 2, 3, 3))
    texts = listener.encode_text(["red", "blue"])
    result = beliefs(listener, texts, colours, floor=1e-2)
    assert result.min().item() >= 1e-2 / (1 + 3 * 1e-2)
    assert torch.allclose(result.sum(dim=-1), torch.ones(3, 2, 2), atol=1e-6)


def test_save_and_load_round_trip(tmp_path, trained, synthetic):
    listener, vocabulary = trained
    path = tmp_path / "listener.pt"
    save_listener(path, listener, vocabulary, make_record())
    loaded, loaded_vocabulary = load_listener(path, make_record(), settings=tiny_settings(), remedy="run it")
    assert loaded_vocabulary == vocabulary
    rounds = synthetic["development"]
    descriptions = [round_.description for round_ in rounds]
    with torch.inference_mode():
        before = listener(descriptions, colours_of(rounds))
        after = loaded(descriptions, colours_of(rounds))
    assert torch.equal(before, after)


def test_a_killed_save_leaves_no_stale_record(tmp_path, monkeypatch, trained):
    listener, vocabulary = trained
    path = tmp_path / "listener.pt"
    save_listener(path, listener, vocabulary, dataclasses.replace(make_record(), code_version="OLD"))

    def killed(artifact, record):
        raise RuntimeError("killed")

    monkeypatch.setattr(records, "write_record", killed)
    with pytest.raises(RuntimeError, match="killed"):
        save_listener(path, listener, vocabulary, make_record())
    assert not (tmp_path / "listener.pt.record.json").exists()
    with pytest.raises(records.RecordError, match="has no stored record"):
        load_listener(path, make_record(), settings=tiny_settings(), remedy="run it")


def test_save_is_atomic(tmp_path, monkeypatch, trained):
    listener, vocabulary = trained
    path = tmp_path / "listener.pt"
    save_listener(path, listener, vocabulary, make_record(seed=10))
    part_before = path.read_bytes()
    record_before = (tmp_path / "listener.pt.record.json").read_bytes()
    files_before = sorted(entry.name for entry in tmp_path.iterdir())

    def broken_save(obj, target, *args, **kwargs):
        Path(target).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        save_listener(path, listener, vocabulary, make_record(half="B", seed=20))
    assert path.read_bytes() == part_before
    assert (tmp_path / "listener.pt.record.json").read_bytes() == record_before
    assert sorted(entry.name for entry in tmp_path.iterdir()) == files_before


def test_load_with_other_half_names_the_field(tmp_path, trained):
    listener, vocabulary = trained
    path = tmp_path / "listener.pt"
    save_listener(path, listener, vocabulary, make_record(half="A"))
    with pytest.raises(records.RecordError, match=r"inputs\.train_half"):
        load_listener(path, make_record(half="B"), settings=tiny_settings(), remedy="neuralese messages train")
