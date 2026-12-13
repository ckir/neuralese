import functools
import hashlib
import http.client
import inspect
import io
import urllib.request
from pathlib import Path

import pytest

from neuralese import fetch

URL = "https://example.invalid/model.bin"
PAYLOAD = b"neuralese pinned payload" * 1000
GOOD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_CACHE", str(tmp_path))
    return tmp_path


def good_opener(url):
    return io.BytesIO(PAYLOAD)


def forbidden_opener(url):
    raise AssertionError("network must not be touched")


class BrokenStream(io.BytesIO):
    def read(self, size=-1):
        if self.tell() > 0:
            raise OSError("connection reset")
        return super().read(16)


class StalledStream(io.BytesIO):
    def read(self, size=-1):
        if self.tell() > 0:
            raise TimeoutError("timed out")
        return super().read(16)


def test_cache_dir_uses_env_and_creates_it(tmp_path, monkeypatch):
    target = tmp_path / "nested" / "cache"
    monkeypatch.setenv("NEURALESE_CACHE", str(target))
    assert fetch.cache_dir() == target
    assert target.is_dir()


def test_returns_cached_file_without_network(tmp_path):
    (tmp_path / "model.bin").write_bytes(PAYLOAD)
    path = fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=forbidden_opener)
    assert path == tmp_path / "model.bin"


def test_downloads_and_verifies(tmp_path):
    path = fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=good_opener)
    assert path == tmp_path / "model.bin"
    assert path.read_bytes() == PAYLOAD
    assert not list(tmp_path.glob("model.bin.*.part"))


def test_mismatch_raises_and_leaves_nothing(tmp_path):
    wrong = "0" * 64
    with pytest.raises(fetch.FetchError) as e:
        fetch.fetch_pinned(URL, wrong, "model.bin", opener=good_opener)
    message = str(e.value)
    assert URL in message
    assert f"expected {wrong}" in message
    assert f"found {GOOD_SHA}" in message
    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_leaves_nothing_and_retries(tmp_path):
    with pytest.raises(fetch.FetchError) as e:
        fetch.fetch_pinned(
            URL, GOOD_SHA, "model.bin", opener=lambda url: BrokenStream(PAYLOAD)
        )
    assert URL in str(e.value)
    assert list(tmp_path.iterdir()) == []
    path = fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=good_opener)
    assert path.read_bytes() == PAYLOAD


class TruncatedStream(io.BytesIO):
    def read(self, size=-1):
        if self.tell() > 0:
            raise http.client.IncompleteRead(b"")
        return super().read(16)


def test_http_protocol_error_raises_fetch_error_and_leaves_nothing(tmp_path):
    with pytest.raises(fetch.FetchError) as e:
        fetch.fetch_pinned(
            URL, GOOD_SHA, "model.bin", opener=lambda url: TruncatedStream(PAYLOAD)
        )
    assert URL in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_open_failure_raises_fetch_error_with_url(tmp_path):
    def failing_opener(url):
        raise OSError("name resolution failed")

    with pytest.raises(fetch.FetchError) as e:
        fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=failing_opener)
    assert URL in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_corrupt_cached_file_is_replaced(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"corrupt")
    path = fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=good_opener)
    assert path.read_bytes() == PAYLOAD


def test_stalled_download_raises_fetch_error_and_leaves_nothing(tmp_path):
    with pytest.raises(fetch.FetchError) as e:
        fetch.fetch_pinned(
            URL, GOOD_SHA, "model.bin", opener=lambda url: StalledStream(PAYLOAD)
        )
    assert URL in str(e.value)
    assert "timed out" in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_timeout_while_opening_raises_fetch_error_with_url(tmp_path):
    def stalled_opener(url):
        raise TimeoutError("timed out")

    with pytest.raises(fetch.FetchError) as e:
        fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=stalled_opener)
    assert URL in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_default_opener_times_out_after_sixty_seconds():
    default = inspect.signature(fetch.fetch_pinned).parameters["opener"].default
    assert isinstance(default, functools.partial)
    assert default.func is urllib.request.urlopen
    assert default.args == ()
    assert default.keywords == {"timeout": 60}


def test_download_part_file_is_unique(tmp_path):
    seen = []

    class Recording(io.BytesIO):
        def read(self, size=-1):
            seen.extend(p.name for p in tmp_path.glob("*.part"))
            return super().read(size)

    fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=lambda url: Recording(PAYLOAD))
    assert seen
    for name in seen:
        assert name.startswith("model.bin.") and name.endswith(".part") and name != "model.bin.part"


def test_two_downloads_use_different_part_files(tmp_path):
    def parts():
        return {p.name for p in tmp_path.glob("*.part")}

    first_names, second_names = [], []

    class Second(io.BytesIO):
        def read(self, size=-1):
            second_names.append(parts())
            return super().read(size)

    class First(io.BytesIO):
        started = False

        def read(self, size=-1):
            if not First.started:
                First.started = True
                first_names.append(parts())
                # a second download of the same name, while the first one is still in progress
                assert not (tmp_path / "model.bin").exists()
                fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=lambda url: Second(PAYLOAD))
            return super().read(size)

    path = fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=lambda url: First(PAYLOAD))
    assert path.read_bytes() == PAYLOAD
    (during_first,) = first_names  # the first download had one part file
    assert len(during_first) == 1
    during_second = second_names[0]
    assert during_first < during_second and len(during_second) == 2  # the second one had a file of its own
    assert not list(tmp_path.glob("*.part"))


def test_cache_dir_defaults_to_the_home_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("NEURALESE_CACHE", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    expected = home / ".cache" / "neuralese"
    assert not expected.exists()
    assert fetch.cache_dir() == expected
    assert expected.is_dir()


def test_the_pinned_url_is_what_the_opener_is_given():
    seen = []

    def recording_opener(url):
        seen.append(url)
        return io.BytesIO(PAYLOAD)

    fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=recording_opener)
    assert seen == [URL]


def test_the_response_is_read_in_bounded_chunks():
    sizes = []

    class Sizing(io.BytesIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    fetch.fetch_pinned(URL, GOOD_SHA, "model.bin", opener=lambda url: Sizing(PAYLOAD))
    assert len(sizes) >= 2  # at least the data and the empty read that ends the loop
    assert all(isinstance(size, int) and 0 < size <= 1 << 20 for size in sizes), sizes
