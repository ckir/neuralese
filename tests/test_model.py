import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from neuralese import fetch, pins
from neuralese.thoughts import model as model_module
from neuralese.thoughts.model import (
    LoadedModel,
    ModelUnavailable,
    capture,
    load_model,
    n_layers,
    read_out,
    run_replaced,
    self_check,
    top_next_tokens,
)

P = "The author of Dune was born in"
PA = "The author of Dune was born in"
PB = "The capital of France is called"
P_SHORT = "The cat sat"
P_MEDIUM = "The author of Dune was"
P_LONG = "The cat sat on the mat and then slept"


def test_capture_shapes(tiny_lm):
    c = capture(tiny_lm, "The author of Dune was born in")
    assert c.vectors.shape == (4, len(c.input_ids), 32) and n_layers(tiny_lm) == 4
    assert len(c.offsets) == len(c.input_ids)


def test_capture_offsets_are_character_spans_of_the_prompt(tiny_lm):
    c = capture(tiny_lm, P)
    assert [P[a:b] for a, b in c.offsets] == P.split()


def test_read_out_of_last_vector_is_the_models_own_prediction(tiny_lm):
    c = capture(tiny_lm, P)
    assert torch.allclose(read_out(tiny_lm, c.vectors[-1, -1]), c.logits_last, atol=1e-5)


def test_replacing_a_vector_with_itself_changes_nothing(tiny_lm):
    c = capture(tiny_lm, P)
    for layer in range(n_layers(tiny_lm)):
        out = run_replaced(tiny_lm, P, layer, 2, c.vectors[layer, 2])
        assert torch.allclose(out, c.logits_last, atol=1e-5), layer


def test_replacing_the_last_layer_at_the_end_gives_the_other_prompts_prediction(tiny_lm):
    a, b = capture(tiny_lm, PA), capture(tiny_lm, PB)
    out = run_replaced(tiny_lm, PA, n_layers(tiny_lm) - 1, len(a.input_ids) - 1, b.vectors[-1, -1])
    assert torch.allclose(out, b.logits_last, atol=1e-5)


def test_replacing_the_last_layer_before_the_end_changes_nothing(tiny_lm):
    # the spec's reason the last layer is not a Swapped baseline
    a = capture(tiny_lm, PA)
    out = run_replaced(tiny_lm, PA, n_layers(tiny_lm) - 1, 1, torch.randn(32))
    assert torch.allclose(out, a.logits_last, atol=1e-5)


def test_replacing_a_middle_layer_changes_the_prediction(tiny_lm):
    a = capture(tiny_lm, PA)
    torch.manual_seed(1)
    out = run_replaced(tiny_lm, PA, 1, len(a.input_ids) - 1, torch.randn(32))
    assert not torch.allclose(out, a.logits_last, atol=1e-5)


def test_replaced_vectors_must_fit(tiny_lm):
    with pytest.raises(ValueError):
        run_replaced(tiny_lm, P, n_layers(tiny_lm), 0, torch.zeros(32))
    with pytest.raises(ValueError):
        run_replaced(tiny_lm, P, 1, 99, torch.zeros(32))
    with pytest.raises(ValueError):
        run_replaced(tiny_lm, P, 1, 0, torch.zeros(31))


def test_batched_next_tokens_match_single(tiny_lm):
    prompts = [P_SHORT, P_LONG, P_MEDIUM]
    assert top_next_tokens(tiny_lm, prompts, batch_size=3) == [
        int(capture(tiny_lm, p).logits_last.argmax()) for p in prompts
    ]


def test_batched_next_tokens_across_several_batches(tiny_lm):
    prompts = [P_SHORT, P_LONG, P_MEDIUM, PB, P_SHORT]
    assert top_next_tokens(tiny_lm, prompts, batch_size=2) == [
        int(capture(tiny_lm, p).logits_last.argmax()) for p in prompts
    ]


def test_batched_logits_match_single_not_just_the_top_token(tiny_lm):
    # the top token of a tiny random model is nearly always the last input token, so compare every logit
    prompts = [P_SHORT, P_LONG, P_MEDIUM]
    batched = model_module._last_logits_batched(tiny_lm, prompts)
    for row, prompt in zip(batched, prompts):
        assert torch.allclose(row, capture(tiny_lm, prompt).logits_last, atol=1e-5), prompt


def test_unknown_architecture_is_named():
    lm = LoadedModel(
        model=GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=8, vocab_size=10)),
        tokenizer=None,
        model_id="tiny",
        revision="none",
        number_format="float32",
    )
    with pytest.raises(NotImplementedError, match="GPT2LMHeadModel"):
        n_layers(lm)


def test_load_failure_is_explained(monkeypatch, tmp_path):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path))

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", offline)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", offline)
    model_id, revision = pins.MODELS["pythia"]
    with pytest.raises(ModelUnavailable) as err:
        load_model("pythia", "float32")
    message = str(err.value)
    assert model_id in message and revision in message
    assert "offline" in message
    assert "accept it on its Hugging Face page" in message


def test_load_rejects_unknown_key_and_format():
    with pytest.raises(ValueError):
        load_model("nonesuch", "float32")
    with pytest.raises(ValueError):
        load_model("pythia", "float16")


def test_load_uses_the_project_cache(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path))
    calls = {}

    def fake_model(*args, **kwargs):
        calls["model"] = (args, kwargs)
        return tiny_lm.model

    def fake_tokenizer(*args, **kwargs):
        calls["tokenizer"] = (args, kwargs)
        return tiny_lm.tokenizer

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", fake_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", fake_tokenizer)
    model_id, revision = pins.MODELS["pythia"]
    lm = load_model("pythia", "bfloat16")
    for name in ("model", "tokenizer"):
        args, kwargs = calls[name]
        assert args == (model_id,)
        assert kwargs["cache_dir"] == fetch.cache_dir() / "models"
        assert kwargs["revision"] == revision
    assert calls["model"][1]["dtype"] == torch.bfloat16
    assert (lm.model_id, lm.revision, lm.number_format) == (model_id, revision, "bfloat16")
    assert lm.tokenizer.padding_side == "left"


def test_load_gives_a_tokenizer_without_padding_the_end_of_text_token(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path))
    tokenizer = tiny_lm.tokenizer
    tokenizer.pad_token = None
    assert tokenizer.pad_token is None
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **k: tiny_lm.model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    lm = load_model("pythia", "float32")
    assert lm.tokenizer.pad_token == lm.tokenizer.eos_token


def test_self_check_passes_on_tiny_models(tiny_lm):
    assert len(self_check(tiny_lm)) == 3 and all(l.startswith("ok:") for l in self_check(tiny_lm))


def test_self_check_names_a_broken_step(tiny_lm, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(
            model_module,
            "read_out",
            lambda lm, vector: torch.zeros(lm.model.config.vocab_size),
        )
        with pytest.raises(AssertionError, match="read out"):
            self_check(tiny_lm)
    with monkeypatch.context() as m:
        m.setattr(
            model_module,
            "run_replaced",
            lambda lm, prompt, layer, position, vector: capture(lm, prompt).logits_last,
        )
        with pytest.raises(AssertionError, match="replace"):
            self_check(tiny_lm)
