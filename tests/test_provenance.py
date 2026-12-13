import hashlib
import os
import platform
import re
import subprocess
import types
from pathlib import Path

import torch
import transformers

from neuralese import provenance


def _git(cwd: Path, *args: str) -> str:
    environment = {key: value for key, value in os.environ.items() if key not in ("GIT_DIR", "GIT_WORK_TREE")}
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    ).stdout


def _throwaway_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "src" / "a.txt").write_text("one")
    _git(repo, "add", "src/a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_sha256_file(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert provenance.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_code_version_marks_dirty(tmp_path):
    repo = _throwaway_repo(tmp_path)
    tracked = repo / "src" / "a.txt"

    clean = provenance.code_version(repo)
    assert re.fullmatch(r"[0-9a-f]{7,}", clean)

    tracked.write_text("two")
    dirty = provenance.code_version(repo)
    assert dirty.endswith("-dirty")
    assert dirty == clean + "-dirty"

    non_repo = tmp_path / "plain"
    non_repo.mkdir()
    assert provenance.code_version(non_repo) == "unknown"


def test_code_version_defaults_to_the_packages_own_repository(tmp_path, monkeypatch):
    here = Path(__file__).resolve().parent
    expected = _git(here, "rev-parse", "--short", "HEAD").strip()
    monkeypatch.chdir(tmp_path)
    version = provenance.code_version()
    assert version != "unknown"
    assert version.removesuffix("-dirty") == expected


def test_code_version_ignores_untracked_files_outside_src(tmp_path):
    repo = _throwaway_repo(tmp_path)
    clean = provenance.code_version(repo)
    (repo / "run.stderr.txt").write_text("log")
    assert provenance.code_version(repo) == clean


def test_code_version_marks_a_new_file_under_src_dirty(tmp_path):
    repo = _throwaway_repo(tmp_path)
    clean = provenance.code_version(repo)
    (repo / "src" / "new.py").write_text("x = 1")
    assert provenance.code_version(repo) == clean + "-dirty"


def test_code_version_from_a_subdirectory_checks_the_whole_repository(tmp_path):
    repo = _throwaway_repo(tmp_path)
    clean = provenance.code_version(repo)
    (repo / "src" / "new.py").write_text("x = 1")
    assert provenance.code_version(repo / "src") == clean + "-dirty"


def test_library_versions_keys():
    assert set(provenance.library_versions()) == {"python", "torch", "transformers"}


def test_a_changed_pyproject_or_lock_file_marks_the_code_dirty(tmp_path):
    repo = _throwaway_repo(tmp_path)
    (repo / "src" / "x.py").write_text("x = 1")
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (repo / "uv.lock").write_text("version = 1\n")
    _git(repo, "add", "src/x.py", "pyproject.toml", "uv.lock")
    _git(repo, "commit", "-q", "-m", "add the project files")
    clean = provenance.code_version(repo)
    assert re.fullmatch(r"[0-9a-f]{7,}", clean)

    (repo / "pyproject.toml").write_text("[project]\nname = 'changed'\n")
    assert provenance.code_version(repo) == clean + "-dirty"
    _git(repo, "checkout", "--", "pyproject.toml")
    assert provenance.code_version(repo) == clean

    (repo / "uv.lock").write_text("version = 2\n")
    assert provenance.code_version(repo) == clean + "-dirty"


def test_sha256_file_reads_past_the_first_mebibyte(tmp_path):
    data = b"a" * (1 << 20) + b"tail-of-the-file!"
    assert len(data) == (1 << 20) + 17 and data[-17:] != data[:17]
    path = tmp_path / "big"
    path.write_bytes(data)
    assert provenance.sha256_file(path) == hashlib.sha256(data).hexdigest()
    assert provenance.sha256_file(path) != hashlib.sha256(data[: 1 << 20]).hexdigest()


def _fake_subprocess(monkeypatch, run):
    """`neuralese.provenance` sees a subprocess module whose `run` is `run`."""
    monkeypatch.setattr(
        provenance, "subprocess", types.SimpleNamespace(run=run, CalledProcessError=subprocess.CalledProcessError)
    )


def test_code_version_is_unknown_when_git_is_missing(monkeypatch, tmp_path):
    def run(command, **kwargs):
        raise FileNotFoundError("git")

    _fake_subprocess(monkeypatch, run)
    assert provenance.code_version(tmp_path) == "unknown"


def test_code_version_is_unknown_when_git_status_fails(monkeypatch, tmp_path):
    commands = []

    def run(command, **kwargs):
        commands.append(command[1:])
        if command[1] == "rev-parse":
            return types.SimpleNamespace(stdout="abc1234\n" if "--short" in command else f"{tmp_path}\n")
        raise subprocess.CalledProcessError(128, command)

    _fake_subprocess(monkeypatch, run)
    assert provenance.code_version(tmp_path) == "unknown"
    assert [command[0] for command in commands] == [
        "rev-parse",
        "rev-parse",
        "status",
    ]  # the two lookups succeeded, status failed


def test_library_versions_report_the_running_versions():
    versions = provenance.library_versions()
    assert versions == {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    assert all(isinstance(value, str) and value for value in versions.values())


def test_code_version_is_unknown_in_a_repository_with_no_commits(tmp_path):
    repo = tmp_path / "empty"
    repo.mkdir()
    _git(repo, "init", "-q")
    assert provenance.code_version(repo) == "unknown"


def test_sha256_file_reads_in_bounded_chunks(tmp_path, monkeypatch):
    data = b"0123456789abcdef" * (5 << 16)  # 5 MiB, so a bounded reader needs at least five reads
    path = tmp_path / "big"
    path.write_bytes(data)
    sizes = []

    class Spy:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def read(self, size=-1):
            sizes.append(size)
            return self.handle.read(size)

    monkeypatch.setattr(provenance, "open", lambda name, mode: Spy(open(name, mode)), raising=False)
    assert provenance.sha256_file(path) == hashlib.sha256(data).hexdigest()
    assert len(sizes) >= 6  # five data reads and the empty one that ends the loop
    assert all(isinstance(size, int) and 0 < size <= 1 << 20 for size in sizes), sizes
