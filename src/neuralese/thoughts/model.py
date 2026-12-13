"""Model access: load a pinned open model, capture its internal vectors, replace one, read one out.

Vector indexing is a contract used by everything built on this module. For a model with
`n` blocks there are `n + 1` layers: layer 0 is the input to the first block (the token
embeddings), layer k is the output of block k (counting blocks from 1), and the last layer is
the output of the last block before the final norm.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from neuralese import fetch, pins

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}

_DEVICES = ("auto", "cpu", "cuda")

CHECK_PROMPTS = ("The author of Dune was born in", "The capital of France is called")


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerFast
    model_id: str
    revision: str
    number_format: str  # "float32" | "bfloat16"
    device: str = "cpu"  # "cpu" | "cuda": where the model was put


@dataclass
class Capture:
    input_ids: torch.Tensor  # [seq]
    offsets: list[tuple[int, int]]  # character span of each token in the prompt
    vectors: torch.Tensor  # [n_blocks + 1, seq, d]; index 0 = input to the first block,
    # index k = output of block k-1 (before the final norm)
    logits_last: torch.Tensor  # [vocab], the model's own prediction after the prompt


class ModelUnavailable(RuntimeError):
    """The pinned model could not be loaded (no network, missing files, licence not accepted)."""


def load_model(key: str, number_format: str, *, device: str = "auto") -> LoadedModel:
    """Load a pinned model and put it on `device`: "cpu", "cuda", or "auto" (cuda when torch sees a GPU)."""
    if key not in pins.MODELS:
        raise ValueError(f"unknown model {key!r}; choose one of {sorted(pins.MODELS)}")
    if number_format not in _DTYPES:
        raise ValueError(f"unknown number format {number_format!r}; choose one of {sorted(_DTYPES)}")
    if device not in _DEVICES:
        raise ValueError(f"unknown device {device!r}; choose one of {list(_DEVICES)}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ModelUnavailable("a GPU was requested but torch sees none (torch.cuda.is_available() is False)")
    resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model_id, revision = pins.MODELS[key]
    cache = fetch.cache_dir() / "models"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=_DTYPES[number_format], cache_dir=cache
        )
        tokenizer = cast(
            PreTrainedTokenizerFast, AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=cache)
        )
    except OSError as reason:
        raise ModelUnavailable(
            f"{model_id} at {revision} could not be loaded: {reason}. Check the network; "
            "if the model needs a licence, accept it on its Hugging Face page."
        ) from reason
    model.eval()
    model = model.to(resolved)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return LoadedModel(model, tokenizer, model_id, revision, number_format, resolved)


def gpu_report(lm: LoadedModel) -> dict:
    """Where the model ran and, on a GPU, which one and its peak allocated memory in MB (None on the CPU)."""
    if lm.device == "cpu":
        return {"device": lm.device, "gpu": None, "gpu_peak_mb": None}
    return {
        "device": lm.device,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }


def _blocks(model: nn.Module) -> nn.ModuleList:
    name = type(model).__name__
    if name == "Qwen2ForCausalLM":
        return cast(Any, model).model.layers
    if name == "GPTNeoXForCausalLM":
        return cast(Any, model).gpt_neox.layers
    raise NotImplementedError(f"model class {name} is not supported (need Qwen2ForCausalLM or GPTNeoXForCausalLM)")


def _final_norm(model: nn.Module) -> nn.Module:
    name = type(model).__name__
    if name == "Qwen2ForCausalLM":
        return cast(Any, model).model.norm
    if name == "GPTNeoXForCausalLM":
        return cast(Any, model).gpt_neox.final_layer_norm
    raise NotImplementedError(f"model class {name} is not supported (need Qwen2ForCausalLM or GPTNeoXForCausalLM)")


def n_layers(lm: LoadedModel) -> int:
    """Number of vector layers: one per block plus the input to the first block."""
    return len(_blocks(lm.model)) + 1


def _block_output(output) -> torch.Tensor:
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"a block returned {type(output).__name__}, expected a tensor")
    return output


def _block_input(args: tuple, kwargs: dict) -> torch.Tensor:
    hidden = args[0] if args else kwargs["hidden_states"]
    return hidden


@contextmanager
def _hooks(
    lm: LoadedModel, on_input: Callable | None, on_output: Callable[[int, torch.Tensor], torch.Tensor | None]
) -> Generator[None]:
    """Run the body with `on_input` on the first block's input and `on_output(k, out)` on block k's output.

    A callback may return a replacement tensor; returning None leaves the value alone.
    """
    blocks = _blocks(lm.model)
    handles = []
    input_hook = cast(Callable, on_input)  # pre_hook is registered only when on_input is not None

    def pre_hook(module, args, kwargs):
        replacement = input_hook(_block_input(args, kwargs))
        if replacement is None:
            return None
        if args:
            return (replacement, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": replacement}

    def post_hook(index: int):
        def hook(module, args, output):
            return on_output(index, _block_output(output))

        return hook

    try:
        if on_input is not None:
            handles.append(blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True))
        for index, block in enumerate(blocks):
            handles.append(block.register_forward_hook(post_hook(index)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _encode(lm: LoadedModel, prompt: str):
    enc = lm.tokenizer(prompt, return_offsets_mapping=True, return_tensors="pt")
    device = lm.model.device
    offsets = [(int(start), int(end)) for start, end in enc["offset_mapping"][0].tolist()]
    return enc["input_ids"].to(device), offsets


def capture(lm: LoadedModel, prompt: str) -> Capture:
    n_blocks = len(_blocks(lm.model))
    seen: list[torch.Tensor | None] = [None] * (n_blocks + 1)

    def on_input(hidden: torch.Tensor):
        seen[0] = hidden[0].detach().clone()

    def on_output(index: int, output: torch.Tensor):
        seen[index + 1] = output[0].detach().clone()

    input_ids, offsets = _encode(lm, prompt)
    if input_ids.shape[1] == 0:
        raise ValueError("the prompt has no tokens")
    lm.model.eval()
    with torch.no_grad(), _hooks(lm, on_input, on_output):
        logits = lm.model(input_ids=input_ids, use_cache=False).logits
    return Capture(
        input_ids=input_ids[0],
        offsets=offsets,
        vectors=torch.stack(cast(list[torch.Tensor], seen)),
        logits_last=logits[0, -1],
    )


def run_replaced(lm: LoadedModel, prompt: str, layer: int, position: int, vector: torch.Tensor) -> torch.Tensor:
    """The model's prediction after `prompt` when the vector at (`layer`, `position`) is replaced."""
    n = n_layers(lm)
    if not 0 <= layer < n:
        raise ValueError(f"layer {layer} is outside 0..{n - 1}")
    input_ids, _ = _encode(lm, prompt)
    seq = input_ids.shape[1]
    if not 0 <= position < seq:
        raise ValueError(f"position {position} is outside 0..{seq - 1}")
    width = lm.model.config.hidden_size
    if tuple(vector.shape) != (width,):
        raise ValueError(f"vector has shape {tuple(vector.shape)}, expected ({width},)")

    def replace(hidden: torch.Tensor) -> torch.Tensor:
        changed = hidden.clone()
        changed[0, position] = vector.to(device=hidden.device, dtype=hidden.dtype)
        return changed

    lm.model.eval()
    with (
        torch.no_grad(),
        _hooks(
            lm,
            replace if layer == 0 else None,
            lambda index, output: replace(output) if index + 1 == layer else None,
        ),
    ):
        logits = lm.model(input_ids=input_ids, use_cache=False).logits
    return logits[0, -1]


def read_out(lm: LoadedModel, vector: torch.Tensor) -> torch.Tensor:
    """Final norm then output head applied to one vector: next-token logits, [vocab]."""
    _blocks(lm.model)  # names an unsupported architecture before anything else
    with torch.no_grad():
        vector = vector.to(device=lm.model.device, dtype=next(lm.model.parameters()).dtype)
        return lm.model.lm_head(_final_norm(lm.model)(vector))


def _last_logits_batched(lm: LoadedModel, prompts: list[str]) -> torch.Tensor:
    """Next-token logits after each prompt, [len(prompts), vocab], from one left-padded batch."""
    lm.model.eval()
    enc = lm.tokenizer(prompts, padding=True, padding_side="left", return_tensors="pt")
    mask = enc["attention_mask"].to(lm.model.device)
    if (mask.sum(-1) == 0).any():
        raise ValueError("the prompt has no tokens")
    # padding shifts where each prompt starts; positions must still count from the prompt's first token
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        logits = lm.model(
            input_ids=enc["input_ids"].to(lm.model.device),
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
        ).logits
    return logits[:, -1]


def top_next_tokens(lm: LoadedModel, prompts: list[str], *, batch_size: int = 16) -> list[int]:
    """The model's most likely next token id after each prompt, batched with left padding."""
    result: list[int] = []
    for start in range(0, len(prompts), batch_size):
        logits = _last_logits_batched(lm, prompts[start : start + batch_size])
        result.extend(int(i) for i in logits.argmax(-1))
    return result


def _agree(lm: LoadedModel, got: torch.Tensor, want: torch.Tensor) -> bool:
    rtol, atol = (1e-4, 1e-5) if lm.number_format == "float32" else (5e-2, 0.25)
    return bool(torch.allclose(got.float(), want.float(), rtol=rtol, atol=atol))


def self_check(lm: LoadedModel, prompts: tuple[str, str] = CHECK_PROMPTS) -> list[str]:
    """End-to-end check of capture, replacement, read-out and batched prediction; raises AssertionError naming the failed check."""
    first, second = prompts
    a, b = capture(lm, first), capture(lm, second)
    last = len(a.input_ids) - 1
    middle = n_layers(lm) // 2
    lines = []

    out = run_replaced(lm, first, middle, last, a.vectors[middle, last])
    if not _agree(lm, out, a.logits_last):
        raise AssertionError(
            f"replace a middle-layer vector with itself: the prediction changed (layer {middle}, position {last})"
        )
    lines.append(
        f"ok: replacing the layer-{middle} vector at the last position with itself leaves the prediction unchanged"
    )

    out = run_replaced(lm, first, n_layers(lm) - 1, last, b.vectors[-1, -1])
    if not _agree(lm, out, b.logits_last):
        raise AssertionError(
            "replace the last vector at the last position with the second prompt's: "
            "the prediction is not the second prompt's"
        )
    lines.append(
        "ok: replacing the last vector at the last position with the second prompt's gives the second prompt's prediction"
    )

    if not _agree(lm, read_out(lm, a.vectors[-1, -1]), a.logits_last):
        raise AssertionError("read out the last vector: it does not match the model's own prediction")
    lines.append("ok: reading out the last vector matches the model's own prediction")

    longer = first + " " + second
    singles = [a, b, capture(lm, longer)]
    batched = _last_logits_batched(lm, [first, second, longer])
    tops = top_next_tokens(lm, [first, second, longer], batch_size=3)
    if not all(_agree(lm, batched[i], single.logits_last) for i, single in enumerate(singles)) or tops != [
        int(single.logits_last.argmax()) for single in singles
    ]:
        raise AssertionError("batched prediction differs from single-prompt prediction")
    lines.append("ok: batched predictions match single-prompt predictions")
    return lines
