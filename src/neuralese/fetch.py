"""Checksum-pinned downloads into a local cache."""

import functools
import http.client
import os
import tempfile
import urllib.request
from pathlib import Path

from neuralese.provenance import sha256_file

_CHUNK = 1 << 20
_TIMEOUT_SECONDS = 60  # for connecting and for each read, so a stalled download fails
_DEFAULT_OPENER = functools.partial(urllib.request.urlopen, timeout=_TIMEOUT_SECONDS)


class FetchError(RuntimeError):
    """A download failed or did not match its pinned checksum."""


def cache_dir() -> Path:
    """`$NEURALESE_CACHE` or `~/.cache/neuralese`, created if missing."""
    override = os.environ.get("NEURALESE_CACHE")
    path = Path(override) if override else Path.home() / ".cache" / "neuralese"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fetch_pinned(url: str, sha256: str, name: str, *, opener=_DEFAULT_OPENER) -> Path:
    """Return the cached file `name`, downloading `url` first if it is absent or corrupt.

    The download streams to a new `name + ".*.part"` file in the cache folder (so parallel processes do not
    share one) and is renamed into place only when its
    SHA-256 equals `sha256`. On a network error, a timeout or a mismatch the partial file
    is removed and `FetchError` is raised.
    """
    target = cache_dir() / name
    if target.is_file() and sha256_file(target) == sha256:
        return target

    descriptor, part_name = tempfile.mkstemp(dir=target.parent, prefix=name + ".", suffix=".part")
    part = Path(part_name)
    try:
        try:
            with os.fdopen(descriptor, "wb") as handle, opener(url) as response:
                for chunk in iter(lambda: response.read(_CHUNK), b""):
                    handle.write(chunk)
        except (OSError, http.client.HTTPException) as error:
            raise FetchError(f"download of {url} failed: {error}") from error
        found = sha256_file(part)
        if found != sha256:
            raise FetchError(
                f"checksum mismatch for {url}: expected {sha256}, found {found}"
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target
