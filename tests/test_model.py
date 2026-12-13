import copy
import dataclasses

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from neuralese import fetch, pins
from neuralese.thoughts import model as model_module
from neuralese.thoughts.model import (
    LoadedModel,
    ModelUnavailable,
    capture,
    gpu_report,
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
    for row, prompt in zip(batched, prompts, strict=True):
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
    assert len(self_check(tiny_lm)) == 4 and all(line.startswith("ok:") for line in self_check(tiny_lm))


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


# --- the device ------------------------------------------------------------------------------


class RecordingModel:
    """Stands in for a loaded model: records what `.to(...)` is asked and what `.eval()` returns."""

    def __init__(self):
        self.moves = []

    def eval(self):
        return self

    def to(self, device):
        self.moves.append(device)
        return self


def install_fake_loaders(monkeypatch, tmp_path, tiny_lm, model):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path))
    calls = []
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **k: calls.append("model") or model)
    monkeypatch.setattr(
        AutoTokenizer, "from_pretrained", lambda *a, **k: calls.append("tokenizer") or tiny_lm.tokenizer
    )
    return calls


def test_auto_without_gpu_stays_on_cpu(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    install_fake_loaders(monkeypatch, tmp_path, tiny_lm, tiny_lm.model)
    lm = load_model("pythia", "float32")
    assert lm.device == "cpu" and lm.model.device.type == "cpu"
    assert load_model("pythia", "float32", device="auto").device == "cpu"
    assert load_model("pythia", "float32", device="cpu").device == "cpu"


def test_auto_with_gpu_moves_the_model_to_cuda(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = RecordingModel()
    install_fake_loaders(monkeypatch, tmp_path, tiny_lm, model)
    lm = load_model("pythia", "float32")
    assert model.moves == ["cuda"] and lm.model is model and lm.device == "cuda"
    explicit = RecordingModel()
    install_fake_loaders(monkeypatch, tmp_path, tiny_lm, explicit)
    assert load_model("pythia", "float32", device="cuda").device == "cuda" and explicit.moves == ["cuda"]


def test_explicit_cuda_without_gpu_is_model_unavailable(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = install_fake_loaders(monkeypatch, tmp_path, tiny_lm, tiny_lm.model)
    with pytest.raises(ModelUnavailable) as err:
        load_model("pythia", "float32", device="cuda")
    assert str(err.value) == "a GPU was requested but torch sees none (torch.cuda.is_available() is False)"
    assert calls == []


def test_unknown_device_is_a_value_error(monkeypatch, tmp_path, tiny_lm):
    calls = install_fake_loaders(monkeypatch, tmp_path, tiny_lm, tiny_lm.model)
    with pytest.raises(ValueError) as err:
        load_model("pythia", "float32", device="tpu")
    assert str(err.value) == "unknown device 'tpu'; choose one of ['auto', 'cpu', 'cuda']"
    assert calls == []


def test_gpu_report_on_cpu_has_no_gpu_values(tiny_lm):
    assert gpu_report(tiny_lm) == {"device": "cpu", "gpu": None, "gpu_peak_mb": None}


def test_gpu_report_on_cuda_reads_name_and_peak(monkeypatch, tiny_lm):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"Fake GPU {index}")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3 * 2**20)
    on_gpu = dataclasses.replace(tiny_lm, device="cuda")
    assert gpu_report(on_gpu) == {"device": "cuda", "gpu": "Fake GPU 0", "gpu_peak_mb": 3.0}


def test_self_check_reports_batched_agreement(tiny_lm):
    assert self_check(tiny_lm)[-1] == "ok: batched predictions match single-prompt predictions"


def test_self_check_fails_when_batching_disagrees(tiny_lm, monkeypatch):
    monkeypatch.setattr(model_module, "top_next_tokens", lambda lm, prompts, **kw: [-1] * len(prompts))
    with pytest.raises(AssertionError, match="batched prediction differs from single-prompt prediction"):
        self_check(tiny_lm)


def test_capture_rejects_an_empty_prompt(tiny_lm):
    # the tiny tokenizer adds no start token, so an empty prompt has no tokens
    with pytest.raises(ValueError, match="the prompt has no tokens"):
        capture(tiny_lm, "")


def test_top_next_tokens_rejects_an_empty_prompt(tiny_lm):
    with pytest.raises(ValueError, match="the prompt has no tokens"):
        top_next_tokens(tiny_lm, [P, ""])


def test_self_check_fails_when_batched_logits_drift(tiny_lm, monkeypatch):
    real = model_module._last_logits_batched

    def drifting(lm, prompts):
        logits = real(lm, prompts)
        top = logits.argmax(-1, keepdim=True)
        return (logits - 0.5).scatter(
            -1, top, logits.gather(-1, top)
        )  # every logit but the top one drops; the top token stays

    monkeypatch.setattr(model_module, "_last_logits_batched", drifting)
    with pytest.raises(AssertionError, match="batched prediction differs from single-prompt prediction"):
        self_check(tiny_lm)


def test_self_check_captures_each_prompt_once(tiny_lm, monkeypatch):
    calls = []
    real = model_module.capture
    monkeypatch.setattr(model_module, "capture", lambda lm, prompt: calls.append(prompt) or real(lm, prompt))
    self_check(tiny_lm)
    assert len(calls) == 3 and len(set(calls)) == 3


def test_replacing_at_layer_zero_changes_the_logits(tiny_lm):
    c = capture(tiny_lm, P)
    position = 2
    replacement = c.vectors[0, position] * -3
    assert not torch.allclose(replacement, c.vectors[0, position])
    out = run_replaced(tiny_lm, P, 0, position, replacement)
    assert out.shape == c.logits_last.shape
    assert not torch.allclose(out, c.logits_last, atol=1e-3)


def test_run_replaced_accepts_position_zero_and_refuses_the_length(tiny_lm):
    c = capture(tiny_lm, P)
    out = run_replaced(tiny_lm, P, 1, 0, c.vectors[1, 0])
    assert out.shape == c.logits_last.shape and torch.allclose(out, c.logits_last, atol=1e-5)
    with pytest.raises(ValueError, match="outside"):
        run_replaced(tiny_lm, P, 1, len(c.input_ids), torch.zeros(32))


def _hook_counts(lm):
    blocks = model_module._blocks(lm.model)
    return [(len(block._forward_hooks), len(block._forward_pre_hooks)) for block in blocks]


def test_hooks_are_removed_when_the_forward_pass_fails(tiny_lm):
    before = capture(tiny_lm, P)
    blocks = model_module._blocks(tiny_lm.model)
    assert _hook_counts(tiny_lm) == [(0, 0)] * len(blocks)

    def boom(module, args, output):
        raise RuntimeError("boom in the forward pass")

    # layer 0 also puts a pre-hook on the first block, so both kinds of hook are in play
    for run in (lambda: capture(tiny_lm, P), lambda: run_replaced(tiny_lm, P, 0, 1, torch.zeros(32))):
        handle = blocks[1].register_forward_hook(boom)
        try:
            with pytest.raises(RuntimeError, match="boom in the forward pass"):
                run()
        finally:
            handle.remove()
        assert _hook_counts(tiny_lm) == [(0, 0)] * len(blocks)
    after = capture(tiny_lm, P)
    assert torch.equal(after.vectors, before.vectors) and torch.equal(after.logits_last, before.logits_last)


def _bfloat16(lm):
    return dataclasses.replace(lm, model=copy.deepcopy(lm.model).to(torch.bfloat16), number_format="bfloat16")


def test_a_bfloat16_model_reads_out_a_float32_vector(tiny_lm):
    lm = _bfloat16(tiny_lm)
    assert next(lm.model.parameters()).dtype == torch.bfloat16
    vector = torch.randn(32, dtype=torch.float32, generator=torch.Generator().manual_seed(0))
    out = read_out(lm, vector)
    assert out.dtype == torch.bfloat16 and out.shape == (lm.model.config.vocab_size,)


def test_self_check_passes_on_a_bfloat16_model(tiny_lm):
    lines = self_check(_bfloat16(tiny_lm))
    assert len(lines) == 4 and all(line.startswith("ok:") for line in lines)


# --- stage 0/1 test debt: the surviving mutants of model.py ------------------------------------


def _meta(lm):
    """The same tiny model with every weight on the `meta` device: a device that is not the CPU, without a GPU."""
    return dataclasses.replace(lm, model=copy.deepcopy(lm.model).to("meta"))


def test_an_explicit_cpu_stays_on_the_cpu_even_when_a_gpu_is_present(monkeypatch, tmp_path, tiny_lm):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = RecordingModel()
    install_fake_loaders(monkeypatch, tmp_path, tiny_lm, model)
    lm = load_model("pythia", "float32", device="cpu")
    assert model.moves == ["cpu"] and lm.device == "cpu"


def test_gpu_report_rounds_the_peak_to_one_decimal_megabyte(monkeypatch, tiny_lm):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Fake GPU")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3_276_800)  # 3.125 MB exactly (3.125 * 2**20)
    peak = gpu_report(dataclasses.replace(tiny_lm, device="cuda"))["gpu_peak_mb"]
    assert peak == 3.1 and isinstance(peak, float)


def test_block_input_takes_the_first_positional_argument_or_the_hidden_states_keyword():
    first, other = torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
    assert model_module._block_input((first,), {}) is first
    assert model_module._block_input((first,), {"hidden_states": other}) is first
    assert model_module._block_input((), {"hidden_states": other}) is other


def test_encode_puts_the_token_ids_on_the_model_device(tiny_lm):
    ids, offsets = model_module._encode(_meta(tiny_lm), P)
    assert ids.device.type == "meta" and ids.shape == (1, len(P.split())) and len(offsets) == len(P.split())
    assert model_module._encode(tiny_lm, P)[0].device.type == "cpu"


def test_read_out_moves_the_vector_to_the_model_device(tiny_lm):
    out = read_out(_meta(tiny_lm), torch.randn(32))
    assert out.device.type == "meta" and out.shape == (tiny_lm.model.config.vocab_size,)


def _past_key_values_seen(lm, run):
    seen = []
    handle = lm.model.register_forward_hook(lambda module, args, output: seen.append(output.past_key_values))
    try:
        run()
    finally:
        handle.remove()
    return seen


def test_capture_and_run_replaced_do_not_build_a_key_value_cache(tiny_lm):
    # a cache is the model's default (use_cache None or omitted means True); both entry points must switch it off
    assert _past_key_values_seen(tiny_lm, lambda: capture(tiny_lm, P)) == [None]
    assert _past_key_values_seen(tiny_lm, lambda: run_replaced(tiny_lm, P, 1, 2, torch.zeros(32))) == [None]
    assert _past_key_values_seen(tiny_lm, lambda: run_replaced(tiny_lm, P, 0, 2, torch.zeros(32))) == [None]
    assert (
        _past_key_values_seen(tiny_lm, lambda: tiny_lm.model(input_ids=capture(tiny_lm, P).input_ids[None]))[-1]
        is not None
    )


def test_top_next_tokens_default_batch_is_sixteen_prompts(tiny_lm, monkeypatch):
    sizes = []
    real = model_module._last_logits_batched
    monkeypatch.setattr(
        model_module, "_last_logits_batched", lambda lm, prompts: sizes.append(len(prompts)) or real(lm, prompts)
    )
    tops = top_next_tokens(tiny_lm, [P_SHORT] * 17)
    assert sizes == [16, 1] and len(tops) == 17


def test_agree_float32_tolerance_is_rtol_1e_4_and_atol_1e_5(tiny_lm):
    # allclose: |got - want| <= atol + rtol * |want|
    def agree(got, want):
        return model_module._agree(tiny_lm, torch.tensor([got]), torch.tensor([want]))

    assert agree(5e-6, 0.0)  # 5e-6 <= 1e-5 + 0
    assert not agree(5e-5, 0.0)  # 5e-5 > 1e-5
    assert agree(1000.05, 1000.0)  # 0.05 <= 1e-5 + 1e-4 * 1000 = 0.10001
    assert not agree(1000.2, 1000.0)  # 0.2 > 0.10001
    assert not agree(1.001, 1.0)  # 1e-3 > 1e-5 + 1e-4 = 1.1e-4


def test_agree_bfloat16_tolerance_is_rtol_5e_2_and_atol_0_25(tiny_lm):
    lm = dataclasses.replace(tiny_lm, number_format="bfloat16")

    def agree(got, want):
        return model_module._agree(lm, torch.tensor([got]), torch.tensor([want]))

    assert agree(1.1, 1.0)  # 0.1 <= 0.25 + 0.05
    assert not agree(2.0, 1.0)  # 1.0 > 0.25 + 0.05 = 0.30
    assert agree(10.5, 10.0)  # 0.5 <= 0.25 + 0.5
    assert not agree(14.0, 10.0)  # 4.0 > 0.25 + 0.5 = 0.75


def test_self_check_names_the_middle_layer(tiny_lm):
    # four vector layers (three blocks plus the input), so the middle one is layer 2
    assert n_layers(tiny_lm) == 4
    assert (
        self_check(tiny_lm)[0]
        == "ok: replacing the layer-2 vector at the last position with itself leaves the prediction unchanged"
    )
