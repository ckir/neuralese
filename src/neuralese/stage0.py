"""The `neuralese stage0` commands: the end-to-end check, the memory and speed measurement, the question count.

Every command logs its phases to a JSON-lines file, flushed to disk as each line is written, so a
process that dies mid-run still leaves the phases before it and shows which one was running.
"""

import argparse
import errno
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path

from transformers.utils.hub import snapshot_download

from neuralese import fetch, pins
from neuralese.fetch import fetch_pinned
from neuralese.provenance import code_version, library_versions, sha256_file
from neuralese.thoughts.examples import build_prefixes, category_examples
from neuralese.thoughts.filters import filter_pairs, filter_questions
from neuralese.thoughts.model import (
    LoadedModel,
    ModelUnavailable,
    capture,
    gpu_report,
    load_model,
    n_layers,
    run_replaced,
    self_check,
    top_next_tokens,
)
from neuralese.thoughts.questions import Question, load_questions, make_pairs, sample

__all__ = ["ModelUnavailable", "PhaseLog", "count", "measure", "run_check", "run_count", "run_measure", "run_pair"]

RUN_BATCH_SIZE = 16
_NO_GPU_REPORT = {"device": None, "gpu": None, "gpu_peak_mb": None}  # no model was loaded, so none ran anywhere
CAPTURE_PROMPTS = 8  # prompts timed by the capture and replace phases
CHECK_LOG = Path("artifacts") / "stage0-check.phases.jsonl"
# Weights in a format `from_pretrained` does not use when safetensors exist.
_UNUSED_WEIGHTS = ["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite"]


if sys.platform == "darwin":
    import ctypes
    import resource

    class _MachTaskBasicInfo(ctypes.Structure):
        """`mach_task_basic_info` from <mach/task_info.h>, which is declared under `#pragma pack(4)`."""

        _pack_ = 4
        _layout_ = "ms"  # what Python 3.14 asks _pack_ to name; with no bit fields it is the same layout
        _fields_ = (
            ("virtual_size", ctypes.c_uint64),
            ("resident_size", ctypes.c_uint64),
            ("resident_size_max", ctypes.c_uint64),
            ("user_time", ctypes.c_int32 * 2),
            ("system_time", ctypes.c_int32 * 2),
            ("policy", ctypes.c_int32),
            ("suspend_count", ctypes.c_int32),
        )

    def _os_memory_bytes(field: str) -> int:
        """`VmRSS` (resident now) from Mach `task_info`, `VmHWM` (its high-water mark) from `getrusage`."""
        if field == "VmHWM":
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS (kB on Linux)
        if field != "VmRSS":
            raise RuntimeError(f"no {field} memory figure on macOS")
        libc = ctypes.CDLL(None)
        libc.task_info.argtypes = (  # task_name_t, task_flavor_t, task_info_t, mach_msg_type_number_t *
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_MachTaskBasicInfo),
            ctypes.POINTER(ctypes.c_uint32),
        )
        libc.task_info.restype = ctypes.c_int32  # kern_return_t
        info = _MachTaskBasicInfo()
        count = ctypes.c_uint32(ctypes.sizeof(info) // 4)  # MACH_TASK_BASIC_INFO_COUNT, in natural_t
        task = ctypes.c_uint32.in_dll(libc, "mach_task_self_")
        result = libc.task_info(task, 20, ctypes.byref(info), ctypes.byref(count))  # 20: MACH_TASK_BASIC_INFO
        if result != 0:
            raise RuntimeError(f"task_info failed with kern_return_t {result}")
        return info.resident_size

elif sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        """`PROCESS_MEMORY_COUNTERS` from <psapi.h>."""

        _fields_ = (
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        )

    def _os_memory_bytes(field: str) -> int:
        """`VmRSS` as the working set now, `VmHWM` as its peak, from `GetProcessMemoryInfo`."""
        if field not in ("VmRSS", "VmHWM"):
            raise RuntimeError(f"no {field} memory figure on Windows")
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        )
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.WorkingSetSize if field == "VmRSS" else counters.PeakWorkingSetSize


def _status_mb(field: str) -> float:
    """A memory field of /proc/self/status (`VmRSS`: resident now, `VmHWM`: its high-water mark), in MB.

    macOS and Windows have no /proc; there the operating system is asked for the nearest figures (see
    `_os_memory_bytes`). They are not measured the same way as Linux's, so only Linux figures are compared.
    """
    if sys.platform == "darwin" or sys.platform == "win32":
        return round(_os_memory_bytes(field) / 1024 / 1024, 1)
    # The `Name:` line is the process name as raw bytes (any bytes, e.g. a non-ASCII path the interpreter
    # was started through); the memory lines are ASCII, so undecodable bytes are replaced, never raised.
    with open("/proc/self/status", encoding="ascii", errors="replace") as handle:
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
    def phase(self, name: str) -> Generator[None]:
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


def measure(key: str, number_format: str, prompts: list[str], log: PhaseLog, *, device: str = "auto") -> dict:
    """Time the phases load, run, capture and replace for one model and format; a failure is recorded, not raised.

    `run` is `top_next_tokens` over all `prompts`; `capture` and `replace` use the first 8 of them,
    replacing the middle layer's vector at the last position with the prompt's own.
    The result also says where the model ran (`gpu_report`); all three values are null when the model did not load.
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
        **_NO_GPU_REPORT,
    }
    few = prompts[:CAPTURE_PROMPTS]
    lm = None
    try:
        with log.phase("load"):
            lm = load_model(key, number_format, device=device)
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
    if lm is not None:
        result |= gpu_report(lm)
    return result


def _survivors_by_split(pairs: list[tuple[Question, Question]]) -> dict[str, int]:
    counts = Counter(q.split for pair in pairs for q in pair)
    return {split: counts[split] for split in sorted(counts)}


def _breakdown(questions: list[Question], key) -> dict[str, int]:
    """How many of `questions` have each value of `key(question)`, sorted by value."""
    counts = Counter(key(q) for q in questions)
    return {value: counts[value] for value in sorted(counts)}


def count(
    lm: LoadedModel,
    questions: list[Question],
    log: PhaseLog,
    *,
    seed: int = 0,
    examples: int = 0,
    pool: list[Question] | None = None,
    shard: tuple[int, int] | None = None,
    filter_only: bool = False,
    sample: int | None = None,
) -> dict:
    """How many of `questions` survive both filters: filter the questions, pair the survivors, filter the pairs.

    A survivor is a question in a surviving pair, so the count is twice the number of pairs.
    Phases "filter" (the question filters) and "pair" (pairing and the pair filters).

    With `examples` > 0 each category gets one fixed set of that many solved examples from `pool` (default:
    `questions`), put before the prompts of every question of the category that shares nothing with them,
    and the clean-name rule (`clean_names_of`) is applied to the answers and facts in both filters.
    With `shard` = (i, k) only the questions at positions p of `questions` with p % k == i are filtered;
    their examples do not depend on k. With `filter_only` there is no pairing: `pairs`, `survivors`,
    `survivors_by_split`, `survival_rate` and the pair funnel are null and there is no "pair" phase.
    `sample` is only recorded in the result, as the number of questions that was asked for (None: all).

    The result records enough to re-check it without running it again: `predictions` (uid as a string ->
    field "two_step", "step1" or "step2" -> [token id, token text], for every prompt that ran),
    `kept_by_category` (the questions after the question filters), and, unless `filter_only` (then null),
    `pair_uids` (the surviving pairs, in pair order) and `survivors_by_category`, `survivors_by_relation`
    and `survivors_detector_holdout_by_relation` (over the questions in surviving pairs, the last one only
    those with `detector_holdout`), each a mapping sorted by name.
    """
    if shard is not None and not 0 <= shard[0] < shard[1]:
        raise ValueError(f"shard must be (i, k) with 0 <= i < k, got {shard}")
    examples_pool = questions if pool is None else pool
    with log.phase("filter"):
        prefixes = None
        if examples:
            prefixes = build_prefixes(questions, examples_pool, shots=examples)
        if shard is not None:
            index, parts = shard
            questions = [q for position, q in enumerate(questions) if position % parts == index]
        predictions: dict = {}
        kept, question_funnel = filter_questions(
            lm, questions, prefixes=prefixes, clean_names=bool(examples), predictions=predictions
        )
    result: dict = {
        "model": lm.model_id,
        "revision": lm.revision,
        "number_format": lm.number_format,
        "seed": seed,
        "sample_size": len(questions),
    }
    if filter_only:
        result |= {
            "pairs": None,
            "survivors": None,
            "survival_rate": None,
            "survivors_by_split": None,
            "pair_funnel_text": None,
            "pair_funnel": None,
            "pair_uids": None,
            "survivors_by_category": None,
            "survivors_by_relation": None,
            "survivors_detector_holdout_by_relation": None,
        }
        seconds = log.seconds("filter")
    else:
        with log.phase("pair"):
            pairs, pair_funnel = filter_pairs(lm, make_pairs(kept, seed=seed), clean_names=bool(examples))
        survivors = 2 * len(pairs)
        in_pairs = [q for pair in pairs for q in pair]
        result |= {
            "pairs": len(pairs),
            "survivors": survivors,
            "survival_rate": survivors / len(questions) if questions else 0.0,
            "survivors_by_split": _survivors_by_split(pairs),
            "pair_funnel_text": pair_funnel.render(),
            "pair_funnel": pair_funnel.steps,
            "pair_uids": [[a.uid, b.uid] for a, b in pairs],
            "survivors_by_category": _breakdown(in_pairs, lambda q: q.category),
            "survivors_by_relation": _breakdown(in_pairs, lambda q: q.relation),
            "survivors_detector_holdout_by_relation": _breakdown(
                [q for q in in_pairs if q.detector_holdout], lambda q: q.relation
            ),
        }
        seconds = log.seconds("filter") + log.seconds("pair")
    result |= {
        "question_funnel_text": question_funnel.render(),
        "question_funnel": question_funnel.steps,
        "seconds": round(seconds, 3),
        "examples": examples,
        "sample": sample,
        "clean_names": bool(examples),
        "example_uids": {
            category: [e.uid for e in chosen]
            for category, chosen in category_examples(examples_pool, shots=examples).items()
        }
        if examples
        else {},
        "shard": None if shard is None else f"{shard[0]}/{shard[1]}",
        "kept_uids": sorted(q.uid for q in kept),
        "kept_by_category": _breakdown(kept, lambda q: q.category),
        "predictions": {str(uid): predictions[uid] for uid in sorted(predictions)},
        "code_version": code_version(),
        "library_versions": library_versions(),
    }
    result |= gpu_report(lm)
    return result


# --- commands ---------------------------------------------------------------------------------


def _phase_log_path(out: Path) -> Path:
    return Path(str(out) + ".phases.jsonl")


class ResultKeptError(OSError):
    """An exclusive result could not be linked to its path; `filename` names the temporary file that holds it."""


def _emit(result: dict, out: Path, *, exclusive: bool = False, echo: bool = True) -> None:
    """Write the result to `out` whole (never over an existing file when `exclusive`) and print it (unless not `echo`).

    The text goes to a temporary file in the folder of `out` first, so a killed run leaves no truncated `out`.
    When `exclusive` and the written temporary file cannot be linked to `out`, the temporary file is kept, since it
    holds the only copy, and the error names it as its `filename`: FileExistsError when `out` exists, ResultKeptError
    for any other OSError (a filesystem without hard links, for one). Once `out` holds the result, failing to remove
    the temporary file is not an error.
    """
    text = json.dumps(result, indent=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=out.parent, prefix=out.name + ".", suffix=".part")
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
            if exclusive:
                handle.flush()
                os.fsync(handle.fileno())
        if not exclusive:
            os.replace(temp, out)
    except BaseException:
        with suppress(FileNotFoundError):
            temp.unlink()
        raise
    if exclusive:
        try:
            os.link(temp, out)
        except FileExistsError as error:
            raise FileExistsError(errno.EEXIST, f"{out} already exists", str(temp)) from error
        except OSError as error:
            raise ResultKeptError(error.errno, f"{out} could not be written: {error}", str(temp)) from error
        with suppress(OSError):
            temp.unlink()
    if echo:
        print(text)


def run_check(args: argparse.Namespace) -> int:
    log = PhaseLog(CHECK_LOG)
    try:
        with log.phase("load"):
            lm = load_model(args.model, args.format, device=args.device)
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
    print(f"device: {lm.device}")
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
            **_NO_GPU_REPORT,
            "error": _error_text(error),
            "failed_phase": log.failed_phase,
        }
    else:
        result = measure(args.model, args.format, prompts, log, device=args.device)
    _emit(result, out)
    return 0 if result["ok"] else 1


def _rejected_count_options(args: argparse.Namespace) -> str | None:
    """Why the options of `stage0 count` cannot go together, or None when they can."""
    if args.final_test:
        clashing = [name for name, given in (("--shard", args.shard), ("--filter-only", args.filter_only)) if given]
        if clashing:
            return f"--final-test cannot be combined with {', '.join(clashing)}"
    if args.shard is not None and not args.filter_only:
        return "--shard needs --filter-only: pairs cannot be made inside a shard (merge the shards with `stage0 pair`)"
    return None


def run_count(args: argparse.Namespace) -> int:
    out = Path(args.out)
    rejected = _rejected_count_options(args)
    if rejected is not None:
        print(f"stage0 count: {rejected}", file=sys.stderr)
        return 2
    if args.final_test and out.exists():
        print(f"refusing to run the final test again: {out} already exists", file=sys.stderr)
        return 1
    if args.sample is None and not args.final_test:
        print("stage0 count: --sample is required unless --final-test is given", file=sys.stderr)
        return 2
    # once per model and machine: refused up front, before a log or a download; written only once the model has loaded
    marker = fetch.cache_dir() / f"final-test-{args.model}.started"
    refusal = (
        f"refusing to run the final test again: {marker} records an earlier final test of this model on this machine"
    )
    if args.final_test and marker.exists():
        print(refusal, file=sys.stderr)
        return 1
    log = PhaseLog(_phase_log_path(out))
    refused = False  # the marker appeared after the check above
    try:
        with log.phase("download"):
            path = fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
            _download_model(args.model)
        with log.phase("load"):
            lm = load_model(args.model, args.format, device=args.device)
            if args.final_test:
                try:
                    with open(marker, "x", encoding="utf-8") as handle:
                        json.dump({"out": str(out), "code_version": code_version()}, handle)
                except FileExistsError:
                    refused = True
                    raise
            # only the final test may read the test questions; the examples never come from them
            questions = load_questions(path, allow_test=True) if args.final_test else load_questions(path)
            pool = load_questions(path) if args.final_test and args.examples else questions
            chosen = sample(questions, len(questions) if args.sample is None else args.sample)
        result = count(
            lm,
            chosen,
            log,
            examples=args.examples or 0,
            pool=pool,
            shard=args.shard,
            filter_only=args.filter_only,
            sample=args.sample,
        )
        result["questions_sha256"] = sha256_file(path)
    except Exception as error:
        if refused:
            print(refusal, file=sys.stderr)
            return 1
        print(f"stage0 count failed in phase {log.failed_phase}: {_error_text(error)}", file=sys.stderr)
        return 1
    if args.final_test:
        del result["survivors_by_split"]
    try:
        _emit(result, out, exclusive=args.final_test, echo=False)
    except FileExistsError as error:
        print(
            f"stage0 count: {out} appeared while the final test ran; the result is in {error.filename}", file=sys.stderr
        )
        return 1
    except OSError as error:
        if not args.final_test:
            raise
        # the marker is spent, so the final test cannot run again: the result must not be lost. The notice goes
        # first, so a broken stdout cannot hide where the kept copy is, and a broken stderr cannot stop the print.
        kept = f" and kept in {error.filename}" if isinstance(error, ResultKeptError) else ""
        with suppress(OSError):
            print(
                f"stage0 count: the final result could not be written to {out} ({error}); it is printed below{kept}",
                file=sys.stderr,
            )
        print(json.dumps(result, indent=2))
        return 1
    # printed only once `out` holds the result, outside the handler above: a failing stdout is not a failed write
    print(json.dumps(result, indent=2))
    return 0


# --- pair: merge the shards of a filter-only count -----------------------------------------------

# What the shards' results must agree on for their questions to be pairable as one sample.
_AGREED_FIELDS = (
    "model",
    "revision",
    "number_format",
    "seed",
    "examples",
    "sample",
    "example_uids",
    "questions_sha256",
)


class PairInputError(Exception):
    """The result files given to `stage0 pair` cannot be merged."""


def _read_shard_results(paths: list[str]) -> list[dict]:
    """The result of each file, checked to agree on `_AGREED_FIELDS` and to be exactly the shards 0..K-1 of one K."""
    results = []
    for path in paths:
        try:
            result = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PairInputError(f"cannot read {path}: {_error_text(error)}") from error
        if not isinstance(result, dict):
            raise PairInputError(f"{path} is not a result object")
        for key in (*_AGREED_FIELDS, "shard", "sample_size", "kept_uids", "question_funnel"):
            if key not in result:
                raise PairInputError(f"{path} has no {key!r}")
        results.append(result)
    for field in _AGREED_FIELDS:
        values = [result[field] for result in results]
        if any(value != values[0] for value in values):
            shown = ", ".join(f"{path}: {value!r}" for path, value in zip(paths, values, strict=True))
            raise PairInputError(f"the inputs differ in {field} ({shown})")
    _check_shard_set([result["shard"] for result in results])
    return results


def _check_shard_set(shards: list) -> None:
    """The shard values `I/K` of the inputs must be each of 0/K..K-1/K once; an input without a shard stands alone."""
    if None in shards:
        if len(shards) > 1:
            raise PairInputError("an input made without --shard cannot be merged with other inputs; give it alone")
        return
    parsed = []
    for shard in shards:
        match = re.fullmatch(r"(\d+)/(\d+)", shard) if isinstance(shard, str) else None
        if match is None or not int(match[1]) < int(match[2]):
            raise PairInputError(f"the shard {shard!r} is not of the form I/K with I below K")
        parsed.append((int(match[1]), int(match[2])))
    for shard in shards:
        if shards.count(shard) > 1:
            raise PairInputError(f"the shard {shard!r} appears more than once among the inputs")
    counts = sorted({parts for _, parts in parsed})
    if len(counts) > 1:
        raise PairInputError(
            f"the inputs have different shard counts ({', '.join(shards)}): all must be shards of one K"
        )
    parts = counts[0]
    missing = [f"{index}/{parts}" for index in range(parts) if (index, parts) not in parsed]
    if missing:
        raise PairInputError(f"the inputs are not all {parts} shards: missing {', '.join(missing)}")


def _merged_question_funnel(results: list[dict]) -> list[list]:
    """Each step's removal count summed over the results, in step order; the example prompts are dropped."""
    names = [[step[0] for step in result["question_funnel"]] for result in results]
    if any(listed != names[0] for listed in names):
        raise PairInputError("the inputs ran different question filter steps")
    return [
        [name, sum(result["question_funnel"][position][1] for result in results)]
        for position, name in enumerate(names[0])
    ]


def run_pair(args: argparse.Namespace) -> int:
    out = Path(args.out)
    try:
        results = _read_shard_results(args.inputs)
        question_funnel = _merged_question_funnel(results)
    except PairInputError as error:
        print(f"stage0 pair: {error}", file=sys.stderr)
        return 1
    agreed = {field: results[0][field] for field in _AGREED_FIELDS}
    clean_names = agreed["examples"] > 0
    uids = sorted(uid for result in results for uid in result["kept_uids"])
    log = PhaseLog(_phase_log_path(out))
    try:
        with log.phase("download"):
            path = fetch_pinned(pins.TWOHOP_URL, pins.TWOHOP_SHA256, "TwoHopFact.csv")
            _download_model(args.model)
            # only train and development questions are loaded, so a test uid in an input is not found
            by_uid = {q.uid: q for q in load_questions(path)}
            lost = [uid for uid in uids if uid not in by_uid]
            if lost:
                raise ValueError(f"kept uids that are not train or development questions: {lost}")
        with log.phase("load"):
            lm = load_model(args.model, args.format, device=args.device)
            # the result carries the inputs' model, revision and format: the pair filters must run on that model
            loaded = {"model": lm.model_id, "revision": lm.revision, "number_format": lm.number_format}
            differing = [field for field in loaded if loaded[field] != agreed[field]]
            if differing:
                raise ValueError(
                    "--model and --format load "
                    + ", ".join(f"{field} {loaded[field]}" for field in differing)
                    + ", but the inputs were counted with "
                    + ", ".join(f"{field} {agreed[field]}" for field in differing)
                )
        with log.phase("pair"):
            pairs, pair_funnel = filter_pairs(
                lm, make_pairs([by_uid[uid] for uid in uids], seed=agreed["seed"]), clean_names=clean_names
            )
    except Exception as error:
        print(f"stage0 pair failed in phase {log.failed_phase}: {_error_text(error)}", file=sys.stderr)
        return 1
    survivors = 2 * len(pairs)
    sample_size = sum(result["sample_size"] for result in results)
    result = {
        **agreed,
        "clean_names": clean_names,
        "sample_size": sample_size,
        "kept": len(uids),
        "question_funnel": question_funnel,
        "pair_funnel": pair_funnel.steps,
        "pair_funnel_text": pair_funnel.render(),
        "survivors": survivors,
        "survival_rate": survivors / sample_size if sample_size else 0.0,
        "survivors_by_split": _survivors_by_split(pairs),
        "pair_uids": [[a.uid, b.uid] for a, b in pairs],
        "inputs": list(args.inputs),
        "code_version": code_version(),
        "library_versions": library_versions(),
        **gpu_report(lm),
    }
    _emit(result, out)
    return 0
