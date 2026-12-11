import os
import re
import subprocess
from pathlib import Path

from neuralese import provenance


def _git(cwd: Path, *args: str) -> str:
    environment = {
        key: value for key, value in os.environ.items() if key not in ("GIT_DIR", "GIT_WORK_TREE")
    }
    return subprocess.run(
        [
            "git",
            "-c", "user.name=t",
            "-c", "user.email=t@example.com",
            "-c", "commit.gpgsign=false",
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
