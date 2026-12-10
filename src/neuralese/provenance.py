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
    """Short commit of the code, with `-dirty` appended if the tree has uncommitted changes.

    Returns "unknown" when `cwd` is not in a git repository or git fails.
    """
    commit = _git(cwd, "rev-parse", "--short", "HEAD")
    status = _git(cwd, "status", "--porcelain")
    if commit is None or status is None:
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
