import dataclasses
import pathlib

import pytest
import torch

from neuralese import records
from neuralese.messages import agents
from neuralese.messages.agents import (
    AgentListener,
    Speaker,
    agent_beliefs,
    agent_success,
    load_agents,
    save_agents,
    train_agents,
)
from neuralese.messages.contexts import Context, shuffled
from neuralese.messages.corpus import load_corpus, split_rounds
from tests.messages_corpus import tiny_settings, write_corpus

SETTINGS = tiny_settings()


def make_record(seed: int = 0) -> records.StoredRecord:
    return records.StoredRecord(
        part_type="agents",
        role="agents",
        split="train",
        seed=seed,
        number_format="float32",
        code_version="test",
        inputs={"corpus_sha256": "abc"},
    )


def random_colours(n: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    hue = torch.randint(0, 360, (n, 3), generator=generator)
    saturation = torch.randint(0, 100, (n, 3), generator=generator)
    return torch.stack([hue, saturation, torch.full((n, 3), 50)], dim=-1)


def untrained(seed: int = 3) -> tuple[Speaker, AgentListener]:
    torch.manual_seed(seed)
    return Speaker(SETTINGS), AgentListener(SETTINGS)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    path = write_corpus(tmp_path_factory.mktemp("corpus") / "corpus.csv")
    corpus = load_corpus(path)
    return {"train": split_rounds(corpus, "train"), "development": split_rounds(corpus, "development")}


@pytest.fixture(scope="module")
def trained(synthetic):
    return {seed: train_agents(synthetic["train"], seed=seed, settings=SETTINGS) for seed in (0, 1, 2)}


def test_message_has_the_fixed_length():
    speaker, _ = untrained()
    colours = random_colours(50)
    target = torch.randint(0, 3, (50,))
    with torch.inference_mode():
        message = speaker(colours, target)
    assert message.shape == (50, SETTINGS.message_width)
    assert torch.allclose(message.norm(dim=-1), torch.full((50,), SETTINGS.message_norm), atol=1e-5)


def test_speaker_message_does_not_depend_on_slot_order():
    speaker, _ = untrained()
    colours = random_colours(20, seed=1)
    target = torch.randint(0, 3, (20,))
    order = torch.tensor([2, 0, 1])
    moved = colours[:, order]
    moved_target = (order[None, :] == target[:, None]).int().argmax(dim=1)  # where each target colour went
    assert (moved[torch.arange(20), moved_target] == colours[torch.arange(20), target]).all()
    with torch.inference_mode():
        first, second = speaker(colours, target), speaker(moved, moved_target)
    assert (first - second).abs().max() < 1e-5


def test_agent_beliefs_build_no_graph():
    _, listener = untrained()
    listener.train()
    messages = torch.randn(5, SETTINGS.message_width)
    colours = random_colours(5 * 4).reshape(5, 4, 3, 3)
    out = agent_beliefs(listener, messages, colours, floor=1e-6)
    assert out.shape == (5, 4, 3)
    assert out.requires_grad is False
    assert torch.allclose(out.sum(dim=-1), torch.ones(5, 4), atol=1e-6)
    assert out.min() >= 1e-6 / 1.01


def test_agent_beliefs_floor_and_rescale():
    _, listener = untrained()
    with torch.no_grad():
        for parameter in listener.parameters():
            parameter.mul_(30)  # saturated softmax: the floor must bite
    messages = torch.randn(4, SETTINGS.message_width)
    colours = random_colours(4 * 2).reshape(4, 2, 3, 3)
    out = agent_beliefs(listener, messages, colours, floor=0.01)
    assert torch.allclose(out.sum(dim=-1), torch.ones(4, 2), atol=1e-6)
    assert out.min() == pytest.approx(0.01 / 1.02, rel=1e-3)  # two floored entries, then rescaled by 1.02


def test_noise_only_in_training():
    speaker, listener = untrained()
    messages = torch.randn(6, SETTINGS.message_width)
    colours = random_colours(6 * 2).reshape(6, 2, 3, 3)
    first = agent_beliefs(listener, messages, colours, floor=1e-6)
    second = agent_beliefs(listener, messages, colours, floor=1e-6)
    assert torch.equal(first, second)
    flat, target = random_colours(6), torch.zeros(6, dtype=torch.long)
    with torch.inference_mode():
        assert torch.equal(speaker(flat, target), speaker(flat, target))


def test_agents_learn_the_synthetic_game(synthetic, trained):
    for seed, (speaker, listener) in trained.items():
        success = agent_success(speaker, listener, synthetic["development"])
        assert len(success) == len(synthetic["development"])
        assert set(success) <= {0.0, 1.0}
        assert sum(success) / len(success) >= 0.9, seed


def test_listener_pick_follows_the_colour_when_slots_are_reshuffled(synthetic, trained):
    rounds = synthetic["development"]
    colours = torch.tensor([round_.colours for round_ in rounds])
    targets = torch.tensor([round_.target for round_ in rounds])
    order = torch.tensor([1, 2, 0])
    moved = colours[:, order]
    for speaker, listener in trained.values():
        with torch.inference_mode():
            message = speaker(colours, targets)
            first = listener(message, colours).argmax(dim=1)
            second = listener(message, moved).argmax(dim=1)
        index = torch.arange(len(rounds))
        picked_first, picked_second = colours[index, first], moved[index, second]
        same_colour = (picked_first == picked_second).all(dim=-1)
        on_target = (picked_second == colours[index, targets]).all(dim=-1)
        assert (same_colour & on_target).float().mean() >= 0.95


def test_agent_training_is_deterministic_for_a_seed(synthetic):
    first = train_agents(synthetic["train"], seed=4, settings=SETTINGS)
    second = train_agents(synthetic["train"], seed=4, settings=SETTINGS)
    other = train_agents(synthetic["train"], seed=5, settings=SETTINGS)
    for one, two in zip(first, second, strict=True):
        for name, value in one.state_dict().items():
            assert torch.equal(value, two.state_dict()[name])
    assert not torch.equal(
        first[0].state_dict()["colour_encoder.0.weight"], other[0].state_dict()["colour_encoder.0.weight"]
    )


def test_trained_agents_are_in_eval_mode(trained):
    for speaker, listener in trained.values():
        assert not speaker.training and not listener.training


def test_agent_success_shuffles_with_the_documented_keys(synthetic, trained, monkeypatch):
    keys = []
    real = agents.shuffled

    def spy(context, key):
        keys.append(key)
        return real(context, key)

    monkeypatch.setattr(agents, "shuffled", spy)
    speaker, listener = trained[0]
    rounds = synthetic["development"]
    agent_success(speaker, listener, rounds)
    expected = [f"{who}:{r.game}:{r.number}" for r in rounds for who in ("speaker", "listener")]
    assert sorted(keys) == sorted(expected)


def test_save_and_load_agents_round_trip(tmp_path, synthetic):
    speaker, listener = train_agents(synthetic["train"][:40], seed=0, settings=SETTINGS)
    path = tmp_path / "agents-seed0.pt"
    save_agents(path, speaker, listener, make_record())
    assert path.is_file() and (tmp_path / "agents-seed0.pt.record.json").is_file()
    assert not list(tmp_path.glob(".*.tmp"))
    loaded_speaker, loaded_listener = load_agents(path, make_record(), settings=SETTINGS, remedy="x")
    colours = random_colours(8)
    target = torch.zeros(8, dtype=torch.long)
    with torch.inference_mode():
        assert torch.equal(speaker(colours, target), loaded_speaker(colours, target))
        message = speaker(colours, target)
        assert torch.equal(listener(message, colours), loaded_listener(message, colours))
    assert not loaded_speaker.training and not loaded_listener.training


def test_a_killed_save_leaves_no_stale_record(tmp_path, monkeypatch):
    speaker, listener = untrained()
    path = tmp_path / "agents-seed0.pt"
    save_agents(path, speaker, listener, dataclasses.replace(make_record(), code_version="OLD"))

    def killed(artifact, record):
        raise RuntimeError("killed")

    monkeypatch.setattr(records, "write_record", killed)
    with pytest.raises(RuntimeError, match="killed"):
        save_agents(path, speaker, listener, make_record())
    assert not (tmp_path / "agents-seed0.pt.record.json").exists()
    with pytest.raises(records.RecordError, match="has no stored record"):
        load_agents(path, make_record(), settings=SETTINGS, remedy="x")


def test_load_agents_with_wrong_seed_names_the_field(tmp_path):
    speaker, listener = untrained()
    path = tmp_path / "agents-seed0.pt"
    save_agents(path, speaker, listener, make_record(seed=0))
    with pytest.raises(records.RecordError, match="seed"):
        load_agents(path, make_record(seed=1), settings=SETTINGS, remedy="neuralese messages train --step agents")


def test_load_agents_missing_part_names_the_remedy(tmp_path):
    with pytest.raises(records.RecordError, match="Run: do this"):
        load_agents(tmp_path / "agents-seed0.pt", make_record(), settings=SETTINGS, remedy="do this")


def test_training_sends_the_message_through_the_noisy_channel(synthetic, monkeypatch):
    """The listener hears message + noise * channel_noise in training, never the bare message."""
    sent, heard = [], []
    speak, listen = Speaker.forward, AgentListener.forward

    def speaker_spy(self, colours, target):
        message = speak(self, colours, target)
        sent.append(message.detach().clone())
        return message

    def listener_spy(self, messages, colours):
        heard.append(messages.detach().clone())
        return listen(self, messages, colours)

    monkeypatch.setattr(Speaker, "forward", speaker_spy)
    monkeypatch.setattr(AgentListener, "forward", listener_spy)
    monkeypatch.setattr(agents.torch, "randn_like", lambda tensor: torch.ones_like(tensor))  # the noise is exactly +1
    train_agents(synthetic["train"], seed=0, settings=SETTINGS)
    assert sent and len(sent) == len(heard)
    for message, received in zip(sent, heard, strict=True):
        assert torch.allclose(received, message + SETTINGS.channel_noise)


def test_agent_training_runs_at_the_pinned_thread_count(synthetic, monkeypatch):
    seen = []
    real = torch.nn.functional.cross_entropy

    def spy(*args, **kwargs):
        seen.append(torch.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", spy)
    before = torch.get_num_threads()
    train_agents(synthetic["train"], seed=0, settings=dataclasses.replace(SETTINGS, compute_threads=3))
    assert seen and set(seen) == {3}
    assert torch.get_num_threads() == before


def test_agent_training_restores_the_thread_count_on_an_error(synthetic, monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", failing)
    before = torch.get_num_threads()
    with pytest.raises(RuntimeError, match="boom"):
        train_agents(synthetic["train"], seed=0, settings=dataclasses.replace(SETTINGS, compute_threads=3))
    assert torch.get_num_threads() == before


def test_agent_success_is_the_same_when_rounds_span_several_batches(synthetic, monkeypatch):
    rounds = synthetic["development"]
    speaker, listener = untrained()  # untrained: the picks are a mix of right and wrong, so order matters

    def by_definition(round_):
        """The round's own success from the definition: each agent sees its own keyed order, no noise."""
        heard = shuffled(Context(round_.colours, round_.target), f"speaker:{round_.game}:{round_.number}")
        read = shuffled(Context(round_.colours, round_.target), f"listener:{round_.game}:{round_.number}")
        with torch.inference_mode():
            message = speaker(torch.tensor([heard.colours]), torch.tensor([heard.target]))
            pick = listener(message, torch.tensor([read.colours])).argmax(dim=-1).item()
        return float(pick == read.target)

    expected = [by_definition(round_) for round_ in rounds]
    assert set(expected) == {0.0, 1.0}  # a mix, so a dropped or reordered chunk shows
    default_batch = agent_success(speaker, listener, rounds)
    assert len(rounds) > 7 and default_batch == expected
    monkeypatch.setattr(agents, "_BATCH", 7)  # 81 rounds in 12 chunks, the last one of 4
    several = agent_success(speaker, listener, rounds)
    assert len(several) == len(rounds)
    assert several == expected


def test_failed_agent_save_leaves_no_partial_file_and_keeps_the_old_one(tmp_path, monkeypatch):
    speaker, listener = untrained()
    path = tmp_path / "agents-seed0.pt"
    save_agents(path, speaker, listener, make_record())
    before = path.read_bytes()
    folder_before = sorted(entry.name for entry in tmp_path.iterdir())
    assert folder_before == ["agents-seed0.pt", "agents-seed0.pt.record.json"]

    def writes_a_partial_file_then_dies(payload, target):
        pathlib.Path(target).write_bytes(b"half a checkpoint")
        raise RuntimeError("disk full")

    monkeypatch.setattr(agents.torch, "save", writes_a_partial_file_then_dies)
    other_speaker, other_listener = untrained(seed=9)
    with pytest.raises(RuntimeError, match="disk full"):
        save_agents(path, other_speaker, other_listener, make_record(seed=1))
    assert path.read_bytes() == before
    assert sorted(entry.name for entry in tmp_path.iterdir()) == folder_before  # no partial/temporary file left
