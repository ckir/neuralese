"""The `neuralese stage0` commands: the end-to-end check, the memory and speed measurement, the question count.

Every command logs its phases to a JSON-lines file, flushed to disk as each line is written, so a
process that dies mid-run still leaves the phases before it and shows which one was running.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from transformers.utils.hub import snapshot_download

from neuralese import fetch, pins
from neuralese.fetch import fetch_pinned
from neuralese.provenance import sha256_file
from neuralese.thoughts.filters import filter_pairs, filter_questions
from neuralese.thoughts.model import (
    LoadedModel,
    ModelUnavailable,
    capture,
    load_model,
    n_layers,
    run_replaced,
    self_check,
    top_next_tokens,
)
from neuralese.thoughts.questions import Question, load_questions, make_pairs, sample

__all__ = ["ModelUnavailable", "PhaseLog", "count", "measure", "run_check", "run_count", "run_measure"]

RUN_BATCH_SIZE = 16
CAPTURE_PROMPTS = 8  # prompts timed by the capture and replace phases
CHECK_LOG = Path("artifacts") / "stage0-check.phases.jsonl"
# Weights in a format `from_pretrained` does not use when safetensors exist.
_UNUSED_WEIGHTS = ["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite"]


def _status_mb(field: str) -> float:
    """A memory field of /proc/self/status (`VmRSS`: resident now, `VmHWM`: its high-water mark), in MB."""
    with open("/proc/self/status", encoding="ascii") as handle:
        for line in handle:
            if line.startswith(field + ":"):
                return round(int(line.split()[1]) / 1024, 1)  # the file reports kB
    raise RuntimeError(f"/proc/self/status has no {field} line")


class PhaseLog:
    """Appends one JSON object per line to `path`, flushing and fsyncing each line as it is written."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.finished: dict[str, dict] = {}  # phase name -> its "end" record
        self.failed_phase: str | None = None  # the first phase left by an exception

    def _write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """On entry writes the "start" line, on exit (even by an exception) the "end" line."""
        self._write({"phase": name, "event": "start", "rss_mb": _status_mb("VmRSS")})
        began = time.perf_counter()
        try:
            yield
        except BaseException:
            if self.failed_phase is None:
                self.failed_phase = name
            raise
        finally:
            record = {
                "phase": name,
                "event": "end",
                "peak_rss_mb": _status_mb("VmHWM"),
                "seconds": round(time.perf_counter() - began, 3),
            }
            self.finished[name] = record
            self._write(record)

    def peaks(self) -> dict[str, float]:
        """The process's high-water mark at the end of each finished phase."""
        return {name: record["peak_rss_mb"] for name, record in self.finished.items()}

    def seconds(self, name: str) -> float:
        return self.finished[name]["seconds"]


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _download_model(key: str) -> None:
    """Fetch the pinned model's files into the cache `load_model` reads from."""
    model_id, revision = pins.MODELS[key]
    snapshot_download(
        model_id,
        revision=revision,
        cache_dir=fetch.cache_dir() / "models",
        ignore_patterns=_UNUSED_WEIGHTS,
    )


def measure(key: str, number_format: str, prompts: list[str], log: PhaseLog) -> dict:
    """Time the phases load, run, capture and replace for one model and format; a failure is recorded, not raised.

    `run` is `top_next_tokens` over all `prompts`; `capture` and `replace` use the first 8 of them,
    replacing the middle layer's vector at the last position with the prompt's own.
    """
    if not prompts:
        raise ValueError("measure needs at least one prompt")
    model_id, revision = pins.MODELS[key]
    result: dict = {
        "model": model_id,
        "revision": revision,
        "number_format": number_format,
        "load_seconds": None,
        "seconds_per_prompt": None,
        "capture_seconds_per_prompt": None,
        "replace_seconds_per_prompt": None,
        "peak_rss_mb": {},
        "top_tokens": None,
        "ok": False,
    }
    few = prompts[:CAPTURE_PROMPTS]
    try:
        with log.phase("load"):
            lm = load_model(key, number_format)
        result["model"], result["revision"] = lm.model_id, lm.revision
        result["load_seconds"] = log.seconds("load")
        with log.phase("run"):
            result["top_tokens"] = top_next_tokens(lm, prompts, batch_size=RUN_BATCH_SIZE)
        result["seconds_per_prompt"] = log.seconds("run") / len(prompts)
        with log.phase("capture"):
            captures = [capture(lm, prompt) for prompt in few]
        result["capture_seconds_per_prompt"] = log.seconds("capture") / len(few)
        with log.phase("replace"):
            layer = n_layers(lm) // 2
            for prompt, taken in zip(few, captures, strict=True):
                last = len(taken.input_ids) - 1
                run_replaced(lm, prompt, layer, last, taken.vectors[layer, last])
        result["replace_seconds_per_prompt"] = log.seconds("replace") / len(few)
        result["ok"] = True
    except Exception as error:
        result["error"] = _error_text(error)
        result["failed_phase"] = log.failed_phase
    result["peak_rss_mb"] = log.peaks()
    return result


def _survivors_by_split(pairs: list[tuple[Question, Question]]) -> dict[str, int]:
    counts = Counter(q.split for pair in pairs for q in pair)
    return {split: counts[split] for split in sorted(counts)}


def count(lm: LoadedModel, questions: list[Question], log: PhaseLog, *, seed: int = 0) -> dict:
    """How many of `questions` survive both filters: filter the questions, pair the survivors, filter the pairs.

    A survivor is a question in a surviving pair, so the count is twice the number of pairs.
    Phases "filter" (the question filters) and "pair" (pairing and the pair filters).
    """
    with log.phase("filter"):
        kept, question_funnel = filter_questions(lm, questions)
    with log.phase("pair"):
        pairs, pair_funnel = filter_pairs(lm, make_pairs(kept, seed=seed))
    survivors = 2 * len(pairs)
    return {
        "model": lm.model_id,
        "revision": lm.revision,
        "number_format": lm.number_format,
        "seed": seed,
        "sample_size": len(questions),
        "survivors": survivors,
        "survival_rate": survivors / len(questions) if questions else 0.0,
        "survivors_by_split": _survivors_by_split(pairs),
        "question_funnel_text": question_funnel.render(),
        "pair_funnel_text": pair_funnel.render(),
        "question_funnel": question_funnel.steps,
        "pair_funnel": pair_funnel.steps,
        "seconds": round(log.seconds("filter") + log.seconds("pair"), 3),
    }


# --- commands ---------------------------------------------------------------------------------


def _phase_log_path(out: Path) -> Path:
    return Path(str(out) + ".phases.jsonl")


def _emit(result: dict, out: Path, *, exclusive: bool = False) -> None:
    """Write the result to `out` (never over an existing file when `exclusive`) and print it."""
    text = json.dumps(result, indent=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x" if exclusive else "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)


def run_check(args: argparse.Namespace) -> int:
    log = PhaseLog(CHECK_LOG)
    try:
        with log.phase("load"):
            lm = load_model(args.model, args.format)
        with log.phase("check"):
            lines = self_check(lm)
    except AssertionError as error:
        print(f"failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"stage0 check failed in phase {log.failed_phase}: {_error_text(error)}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


def run_measure(args: argparse.Namespace) -> int:
    out = Path(args.out)
    log = PhaseLog(_phase_log_path(out))
    try:
        with log.phase("download"):
            path = fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
            _download_model(args.model)
            prompts = [q.prompt for q in sample(load_questions(path), args.prompts)]
            if not prompts:
                raise ValueError("the question file gave no train or development question to measure with")
    except Exception as error:
        model_id, revision = pins.MODELS[args.model]
        result = {
            "model": model_id,
            "revision": revision,
            "number_format": args.format,
            "load_seconds": None,
            "seconds_per_prompt": None,
            "capture_seconds_per_prompt": None,
            "replace_seconds_per_prompt": None,
            "peak_rss_mb": log.peaks(),
            "top_tokens": None,
            "ok": False,
            "error": _error_text(error),
            "failed_phase": log.failed_phase,
        }
    else:
        result = measure(args.model, args.format, prompts, log)
    _emit(result, out)
    return 0 if result["ok"] else 1


def run_count(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if args.final_test and out.exists():
        print(f"refusing to run the final test again: {out} already exists", file=sys.stderr)
        return 1
    if args.sample is None and not args.final_test:
        print("stage0 count: --sample is required unless --final-test is given", file=sys.stderr)
        return 2
    log = PhaseLog(_phase_log_path(out))
    try:
        with log.phase("download"):
            path = fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
            _download_model(args.model)
            # only the final test may read the test questions
            questions = load_questions(path, allow_test=True) if args.final_test else load_questions(path)
            chosen = sample(questions, len(questions) if args.sample is None else args.sample)
        with log.phase("load"):
            lm = load_model(args.model, args.format)
        result = count(lm, chosen, log)
        result["questions_sha256"] = sha256_file(path)
    except Exception as error:
        print(f"stage0 count failed in phase {log.failed_phase}: {_error_text(error)}", file=sys.stderr)
        return 1
    if args.final_test:
        del result["survivors_by_split"]
    _emit(result, out, exclusive=args.final_test)
    return 0
