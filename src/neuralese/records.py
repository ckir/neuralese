"""Stored records: what each saved part was made from, checked before it is loaded."""

import json
import os
import uuid
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class StoredRecord:
    part_type: str  # e.g. "listener", "lens", "detector", "belief-table"
    role: str  # e.g. "scoring listener", "translator's listener"
    split: str  # "train" | "development" | "test" | "none"
    seed: int | None
    number_format: str  # "float32" | "bfloat16"
    code_version: str
    # Only the keys that apply, from: base_model, base_revision, corpus_sha256,
    # questions_sha256, fitting_text_sha256, layer, train_half.
    inputs: dict[str, str]


class RecordError(RuntimeError):
    """A saved part is missing, has no record, or was made from different inputs."""


class RecordWarning(UserWarning):
    """A saved part was made by a different version of the code."""


def _record_path(artifact: Path) -> Path:
    return artifact.with_name(artifact.name + ".record.json")


def write_record(artifact: Path, record: StoredRecord) -> Path:
    path = _record_path(artifact)
    text = json.dumps(asdict(record), sort_keys=True, indent=2) + "\n"
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(partial, "x") as handle:
            handle.write(text)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def _read_record(path: Path) -> StoredRecord:
    """The stored record in `path`; ValueError says why it cannot be read."""
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(str(error)) from error
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    names = {field.name for field in fields(StoredRecord)}
    if data.keys() - names:
        raise ValueError(f"unknown keys {sorted(data.keys() - names)}")
    if names - data.keys():
        raise ValueError(f"missing keys {sorted(names - data.keys())}")
    if not isinstance(data["inputs"], dict):
        raise ValueError("inputs is not a JSON object")
    return StoredRecord(**data)


def _differences(expected: StoredRecord, found: StoredRecord):
    """Yield (field name, expected, found) for every differing field except code_version."""
    for field in fields(StoredRecord):
        if field.name == "code_version":
            continue
        if field.name == "inputs":
            for key in sorted(expected.inputs.keys() | found.inputs.keys()):
                want, have = expected.inputs.get(key), found.inputs.get(key)
                if want != have:
                    yield f"inputs.{key}", want, have
            continue
        want, have = getattr(expected, field.name), getattr(found, field.name)
        if want != have:
            yield field.name, want, have


def check_record(artifact: Path, expected: StoredRecord, *, remedy: str) -> StoredRecord:
    if not artifact.exists():
        raise RecordError(f"{artifact} is missing. Run: {remedy}")
    path = _record_path(artifact)
    if not path.exists():
        raise RecordError(f"{artifact} has no stored record. Run: {remedy}")
    try:
        found = _read_record(path)
    except ValueError as error:
        raise RecordError(
            f"{artifact}: stored record is unreadable ({error}). Run: {remedy}"
        ) from error
    for name, want, have in _differences(expected, found):
        raise RecordError(
            f"{artifact}: stored record field '{name}' expected {want!r}, found {have!r}."
            f" Run: {remedy}"
        )
    if found.code_version != expected.code_version:
        warnings.warn(
            f"{artifact}: made by code version {found.code_version}, "
            f"now running {expected.code_version}",
            RecordWarning,
            stacklevel=2,
        )
    return found
