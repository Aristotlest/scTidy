"""Streaming, resumable, verified single-file downloader built on urllib.

Only ``https://`` and ``file://`` are accepted by default; ``http://`` is
allowed only for loopback hosts or when ``SCTIDY_ALLOW_HTTP=1``, and the rule is
re-checked after redirects. Downloads stream to a ``<dest>.part`` temporary file
while computing SHA-256 incrementally, support HTTP ``Range`` resumption guarded
by a ``.part.json`` state file (ETag/Last-Modified), retry transient failures
with bounded exponential backoff, and only ``os.replace`` into place after the
checksum/size checks pass. A ``fcntl.flock`` exclusive lock on ``<dest>.lock``
serialises concurrent downloaders of the same file. ``SCTIDY_OFFLINE`` turns any
network attempt into an :class:`OfflineError`.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from http.client import IncompleteRead
from pathlib import Path
from urllib.parse import urlsplit

from sctidy.resources._errors import OfflineError, ResourceChecksumError, ResourceError

CONNECT_TIMEOUT = 30
READ_TIMEOUT = 300
MAX_RETRIES = 4
BACKOFF_BASE = 1.0
BACKOFF_CAP = 30.0
LOCK_TIMEOUT = 600
_CHUNK = 1 << 20
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_OFFLINE_TRUE = frozenset({"1", "true", "yes"})
_RETRY_STATUS = frozenset({500, 502, 503, 504})


def offline_enabled() -> bool:
    """True when ``SCTIDY_OFFLINE`` is set to a truthy value."""
    return os.environ.get("SCTIDY_OFFLINE", "").strip().lower() in _OFFLINE_TRUE


def _allow_http() -> bool:
    return os.environ.get("SCTIDY_ALLOW_HTTP", "").strip().lower() in _OFFLINE_TRUE


def check_url_scheme(url: str) -> str:
    """Validate ``url`` and return its scheme; raise :class:`ResourceError` if disallowed."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme == "https" or scheme == "file":
        return scheme
    if scheme == "http":
        host = (parts.hostname or "").lower()
        if host in _LOOPBACK_HOSTS or _allow_http():
            return scheme
        raise ResourceError(
            f"refusing insecure http:// URL {url!r}; only https:// and file:// are allowed "
            "(http:// is permitted for loopback hosts or with SCTIDY_ALLOW_HTTP=1)")
    raise ResourceError(f"unsupported URL scheme {scheme!r} in {url!r}; use https:// or file://")


class _Progress:
    """Normalise the progress reporting: an explicit callback, tqdm, or quiet logging."""

    def __init__(self, progress, total, *, desc):
        self.callback = progress if callable(progress) else None
        self.total = total
        self.done = 0
        self._bar = None
        self._announced = False
        if self.callback is None and progress is None:
            self._bar = _make_tqdm(total, desc)

    def update(self, downloaded_total):
        self.done = downloaded_total
        if self.callback is not None:
            self.callback(self.done, self.total)
        elif self._bar is not None:
            self._bar.update(max(0, self.done - self._bar.n))
        elif not self._announced:
            self._announced = True
            if sys.stderr is not None:
                size = f"{self.total} bytes" if self.total else "unknown size"
                print(f"sctidy.resources: downloading ({size})", file=sys.stderr)

    def close(self):
        if self._bar is not None:
            self._bar.close()


def _make_tqdm(total, desc):
    if not (sys.stdout is not None and getattr(sys.stdout, "isatty", lambda: False)()):
        # Non-interactive: tqdm.auto still renders in notebooks, else stay quiet.
        try:
            get_ipython  # type: ignore # noqa: F821
        except NameError:
            interactive = False
        else:                                       # pragma: no cover - notebook only
            interactive = True
        if not interactive:
            return None
    try:                                            # pragma: no cover - tqdm optional
        from tqdm.auto import tqdm
    except ImportError:
        return None
    return tqdm(total=total, unit="B", unit_scale=True, desc=desc)      # pragma: no cover


def _open(url, headers, timeout):
    request = urllib.request.Request(url, headers={"User-Agent": "sctidy", **headers})
    response = urllib.request.urlopen(request, timeout=timeout)
    # Re-validate the final URL after any redirect the opener followed.
    final = response.geturl()
    if final != url:
        check_url_scheme(final)
    return response


def _state_path(part: Path) -> Path:
    return part.with_name(part.name + ".json")


def _read_state(part: Path):
    try:
        data = json.loads(_state_path(part).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_state(part: Path, state: dict) -> None:
    path = _state_path(part)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _clear_part(part: Path) -> None:
    for path in (part, _state_path(part)):
        try:
            path.unlink()
        except OSError:
            pass


def _validators(response) -> dict:
    return {"etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified")}


def _check_space(directory: Path, needed) -> None:
    if not needed:
        return
    try:
        free = shutil.disk_usage(directory).free
    except OSError:
        return
    if free < needed:
        raise ResourceError(
            f"insufficient disk space in {directory}: need about {needed} bytes, {free} free")


def _hash_existing(part: Path) -> hashlib._Hash:
    digest = hashlib.sha256()
    with open(part, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest


def _acquire_lock(lock_path: Path, timeout):
    handle = open(lock_path, "w")
    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except OSError:
            if time.monotonic() >= deadline:
                handle.close()
                raise ResourceError(
                    f"timed out after {timeout}s waiting for the download lock {lock_path} "
                    "(another process is downloading this resource)")
            time.sleep(0.2)


def _stream_file_url(url, dest, part, progress_obj):
    """Copy a ``file://`` source (no Range/retry); verify happens in the caller."""
    parts = urlsplit(url)
    source = Path(urllib.request.url2pathname(parts.path))
    if not source.is_file():
        raise ResourceError(f"file:// source does not exist: {source}")
    total = source.stat().st_size
    digest = hashlib.sha256()
    written = 0
    with open(source, "rb") as src, open(part, "wb") as out:
        for block in iter(lambda: src.read(_CHUNK), b""):
            out.write(block)
            digest.update(block)
            written += len(block)
            progress_obj.total = total
            progress_obj.update(written)
    return digest.hexdigest(), written


def _attempt_http(url, dest, part, *, timeout, expected_size, progress_obj):
    """One download attempt with resume; return (sha256_hex, bytes) or raise."""
    state = _read_state(part)
    have = part.stat().st_size if part.exists() else 0
    headers = {}
    if have and state:
        headers["Range"] = f"bytes={have}-"
    response = _open(url, headers, timeout)
    try:
        status = getattr(response, "status", None) or response.getcode()
        validators = _validators(response)
        resumed = False
        if have and state and status == 206:
            # Server honoured the Range only if the validators still match.
            if (state.get("etag") == validators["etag"]
                    and state.get("last_modified") == validators["last_modified"]):
                resumed = True
        if not resumed:
            # Either no resume was attempted, the server ignored the Range (200),
            # or the validators changed. In every case the part is unusable: drop
            # it and read a full response from the start. A stale 206 body begins
            # at an offset, so re-open without the Range header first.
            _clear_part(part)
            have = 0
            if status == 206:
                response.close()
                response = _open(url, {}, timeout)
                status = getattr(response, "status", None) or response.getcode()
                validators = _validators(response)
        # Content-Range/Content-Length let us know the full size for progress + space.
        length = response.headers.get("Content-Length")
        content_range = response.headers.get("Content-Range")
        total = None
        if content_range and "/" in content_range:
            tail = content_range.rsplit("/", 1)[1].strip()
            total = int(tail) if tail.isdigit() else None
        elif length is not None and length.isdigit():
            total = have + int(length) if resumed else int(length)
        progress_obj.total = total if total is not None else expected_size
        _check_space(part.parent, (total or expected_size or 0) - have)
        if resumed and have:
            digest = _hash_existing(part)
        else:
            digest = hashlib.sha256()
        _write_state(part, {"url": url, "total": total, **validators})
        written = have
        mode = "ab" if resumed and have else "wb"
        with open(part, mode) as out:
            while True:
                try:
                    block = response.read(_CHUNK)
                except IncompleteRead as exc:
                    block = exc.partial
                    if block:
                        out.write(block)
                        digest.update(block)
                        written += len(block)
                    raise
                if not block:
                    break
                out.write(block)
                digest.update(block)
                written += len(block)
                progress_obj.update(written)
        return digest.hexdigest(), written
    finally:
        response.close()


def download_url(url, dest, *, sha256=None, md5=None, size=None, progress=None,
                 timeout=None, retries=MAX_RETRIES, verify=True, force=False,
                 cache_dir=None):
    """Download ``url`` to ``dest`` atomically, verified and resumable.

    Parameters
    ----------
    url : required
        Source URL (``https://`` or ``file://``; ``http://`` only for loopback
        or ``SCTIDY_ALLOW_HTTP=1``).
    dest : required
        Final local path; the parent directory is created if missing.
    sha256, md5, size : default None
        Expected checksums/size used to verify the completed download.
    progress : default None
        Optional ``(downloaded, total_or_None)`` callback; ``None`` uses tqdm in
        interactive sessions, else a single quiet log line.
    timeout : default None
        Read timeout (seconds); ``None`` uses the module default.
    retries : default 4
        Maximum attempts for transient failures (connection/read timeouts, 5xx,
        incomplete reads) with bounded exponential backoff; 4xx do not retry.
    verify : default True
        Bool; when no ``sha256``/``md5`` is known this only affects the caller's
        later stat-cache behaviour. The completed file is always checked against
        whatever expectations are provided.
    force : default False
        Bool; ignore and discard any existing ``.part`` and restart from zero.
    cache_dir : default None
        Unused here; accepted for signature symmetry.

    Returns
    -------
    ``str``, the SHA-256 hex digest of the downloaded file.
    """
    if offline_enabled():
        raise OfflineError(
            f"SCTIDY_OFFLINE is set; refusing to download {url!r}. Provide the file locally "
            f"(expected destination: {dest}).")
    scheme = check_url_scheme(url)
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    lock_path = dest.with_name(dest.name + ".lock")
    timeout = READ_TIMEOUT if timeout is None else timeout
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ResourceError(f"cannot create destination directory {dest.parent}: {exc}") from exc
    if not os.access(dest.parent, os.W_OK):
        raise ResourceError(f"destination directory is not writable: {dest.parent}")

    lock = _acquire_lock(lock_path, LOCK_TIMEOUT)
    try:
        if force:
            _clear_part(part)
        progress_obj = _Progress(progress, size, desc=dest.name)
        try:
            if scheme == "file":
                digest, _written = _stream_file_url(url, dest, part, progress_obj)
            else:
                digest = _download_with_retries(
                    url, dest, part, timeout=timeout, retries=retries,
                    expected_size=size, progress_obj=progress_obj)
        finally:
            progress_obj.close()
        # Verify the completed .part before moving it into place.
        if sha256 is not None and digest != sha256:
            _clear_part(part)
            raise ResourceChecksumError(
                f"SHA-256 mismatch for {url}: expected {sha256}, got {digest}")
        if size is not None and part.stat().st_size != size:
            actual = part.stat().st_size
            _clear_part(part)
            raise ResourceChecksumError(
                f"size mismatch for {url}: expected {size}, got {actual}")
        if md5 is not None:
            from sctidy.resources._verify import md5_file
            actual_md5 = md5_file(part)
            if actual_md5 != md5:
                _clear_part(part)
                raise ResourceChecksumError(
                    f"MD5 mismatch for {url}: expected {md5}, got {actual_md5}")
        os.replace(part, dest)
        _clear_part(part)
        return digest
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        try:
            lock_path.unlink()
        except OSError:
            pass


def _download_with_retries(url, dest, part, *, timeout, retries, expected_size, progress_obj):
    attempt = 0
    while True:
        attempt += 1
        try:
            digest, _written = _attempt_http(
                url, dest, part, timeout=timeout, expected_size=expected_size,
                progress_obj=progress_obj)
            return digest
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRY_STATUS and attempt <= retries:
                _sleep_backoff(attempt)
                continue
            _clear_part(part)
            raise ResourceError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, IncompleteRead,
                ConnectionError) as exc:
            if attempt <= retries:
                _sleep_backoff(attempt)
                continue
            raise ResourceError(f"failed to download {url} after {attempt} attempt(s): {exc}") from exc
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                _clear_part(part)
                raise ResourceError(f"no space left while downloading {url}") from exc
            raise


def _sleep_backoff(attempt):
    time.sleep(min(BACKOFF_CAP, BACKOFF_BASE * (2 ** (attempt - 1))))
