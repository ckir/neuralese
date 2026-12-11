"""Facts recorded alongside every result: file checksums, code and library versions."""

import hashlib
import platform
import subprocess
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(cwd: Path | None, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout


def code_version(cwd: Path | None = None) -> str:
    """Short commit of the code, with `-dirty` appended if the code has uncommitted changes.

    `cwd` defaults to the package's own location, so the answer describes this project's
    repository whatever the caller's working directory. Only `src/`, `pyproject.toml` and
    `uv.lock` count towards `-dirty`; unrelated untracked files do not. Returns "unknown"
    when the location is not in a git repository or git fails.
    """
    where = cwd if cwd is not None else Path(__file__).resolve().parent
    commit = _git(where, "rev-parse", "--short", "HEAD")
    top = _git(where, "rev-parse", "--show-toplevel")
    if commit is None or top is None:
        return "unknown"
    status = _git(
        Path(top.strip()), "status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock"
    )
    if status is None:
        return "unknown"
    commit = commit.strip()
    return f"{commit}-dirty" if status.strip() else commit


def library_versions() -> dict[str, str]:
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
