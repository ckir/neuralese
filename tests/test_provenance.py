import re
import subprocess
from pathlib import Path

from neuralese import provenance


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_sha256_file(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert provenance.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_code_version_marks_dirty(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    tracked = repo / "a.txt"
    tracked.write_text("one")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")

    clean = provenance.code_version(repo)
    assert re.fullmatch(r"[0-9a-f]{7,}", clean)

    tracked.write_text("two")
    dirty = provenance.code_version(repo)
    assert dirty.endswith("-dirty")
    assert dirty == clean + "-dirty"

    non_repo = tmp_path / "plain"
    non_repo.mkdir()
    assert provenance.code_version(non_repo) == "unknown"


def test_library_versions_keys():
    assert set(provenance.library_versions()) == {"python", "torch", "transformers"}
