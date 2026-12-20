"""Tests for the unified resource layer (sctidy.resources).

All network access stays on 127.0.0.1 via a threaded http.server or file://.
"""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from sctidy import resources
from sctidy.resources import _api, _cache, _download, _manifest, _verify
from sctidy.resources._errors import (
    OfflineError, ResourceChecksumError, ResourceLicenseError, ResourceNotFoundError,
)
from tests.resources._server import DownloadServer

PAYLOAD = b"scTidy resource payload \x00\x01\x02" * 4096      # ~112 KiB, multi-chunk
SHA = hashlib.sha256(PAYLOAD).hexdigest()
MD5 = hashlib.md5(PAYLOAD).hexdigest()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("SCTIDY_OFFLINE", "SCTIDY_ALLOW_HTTP", "SCTIDY_CACHE_DIR",
                 "XDG_CACHE_HOME", "SCTIDY_NICHENET_SOURCE_DIR"):
        monkeypatch.delenv(name, raising=False)
    _manifest._bundled_manifest.cache_clear()
    yield
    _manifest._bundled_manifest.cache_clear()


def _test_manifest(url, *, auto_fetch=True, license_status="verified", sha256=SHA,
                   md5=None, size=len(PAYLOAD), files=None):
    entry = {
        "id": "demo", "title": "Demo resource", "species": None, "version": "1",
        "kind": "download" if auto_fetch else "license_gated",
        "license": "CC-BY-4.0", "license_status": license_status, "auto_fetch": auto_fetch,
        "source_url": "https://example.org", "notes": "", "requires": [], "env": "SCTIDY_DEMO_DIR",
        "files": files if files is not None else [{
            "filename": "demo.bin", "url": url, "sha256": sha256, "md5": md5,
            "size": size, "bundled_path": None, "species": None,
        }],
    }
    return {"schema_version": 1, "resources": {"demo": entry}}


@pytest.fixture
def inject_manifest(monkeypatch):
    def _inject(manifest):
        monkeypatch.setattr(_manifest, "load_manifest", lambda: manifest)
        monkeypatch.setattr(_api, "_manifest", _manifest)
    return _inject


# --------------------------------------------------------------------------- manifest validation


def test_bundled_manifest_loads_and_validates():
    manifest = _manifest.load_manifest()
    assert manifest["schema_version"] == 1
    assert "nichenet_prior" in manifest["resources"]
    assert manifest["resources"]["nichenet_prior"]["auto_fetch"] is True
    assert manifest["resources"]["cellchatdb"]["license_status"] == "unverified"


def test_manifest_rejects_duplicate_ids():
    text = json.dumps({"schema_version": 1, "resources": [
        {"id": "a", "title": "A", "species": None, "version": "1", "kind": "bundled",
         "license": None, "license_status": "verified", "auto_fetch": False, "files": []},
        {"id": "a", "title": "A2", "species": None, "version": "1", "kind": "bundled",
         "license": None, "license_status": "verified", "auto_fetch": False, "files": []},
    ]})
    with pytest.raises(_manifest.ResourceManifestError, match="duplicate resource id"):
        _manifest.load_manifest_text(text)


def test_manifest_rejects_unknown_field():
    text = json.dumps({"schema_version": 1, "resources": [
        {"id": "a", "title": "A", "species": None, "version": "1", "kind": "bundled",
         "license": None, "license_status": "verified", "auto_fetch": False, "files": [],
         "bogus": 1},
    ]})
    with pytest.raises(_manifest.ResourceManifestError, match="unknown field"):
        _manifest.load_manifest_text(text)


def test_manifest_rejects_unverified_autofetch():
    text = json.dumps({"schema_version": 1, "resources": [
        {"id": "a", "title": "A", "species": None, "version": "1", "kind": "download",
         "license": None, "license_status": "unverified", "auto_fetch": True,
         "files": [{"filename": "a.bin", "url": "https://x/a"}]},
    ]})
    with pytest.raises(_manifest.ResourceManifestError, match="license_status='verified'"):
        _manifest.load_manifest_text(text)


# --------------------------------------------------------------------------- download


def test_download_writes_file_sidecar_and_progress(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        seen = []
        path = _api.fetch_resource("demo", cache_dir=tmp_path,
                                   progress=lambda d, t: seen.append((d, t)))
        assert path.read_bytes() == PAYLOAD
        assert not list(tmp_path.rglob("*.part"))
        sidecar = _cache.read_sidecar(path)
        assert sidecar["complete"] is True and sidecar["sha256"] == SHA
        assert seen and seen[-1][0] == len(PAYLOAD)
        assert all(a <= b for (a, _), (b, _) in zip(seen, seen[1:]))   # monotonic


def test_checksum_mismatch_raises_and_cleans_up(tmp_path, inject_manifest):
    wrong = "0" * 64
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url, sha256=wrong))
        with pytest.raises(ResourceChecksumError):
            _api.fetch_resource("demo", cache_dir=tmp_path)
        assert not list(tmp_path.rglob("demo.bin"))
        assert not list(tmp_path.rglob("*.part"))


def test_md5_only_resource_stores_measured_sha(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url, sha256=None, md5=MD5))
        path = _api.fetch_resource("demo", cache_dir=tmp_path)
        assert _cache.read_sidecar(path)["sha256"] == SHA


def test_resume_uses_range_header(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        target = _cache.file_path("demo", "1", "demo.bin", tmp_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(PAYLOAD[:1000])
        state_path = part.with_name(part.name + ".json")
        state_path.write_text(json.dumps({"url": server.url, "etag": "v1",
                                           "last_modified": server.last_modified}))
        path = _api.fetch_resource("demo", cache_dir=tmp_path)
        assert path.read_bytes() == PAYLOAD
        assert any(h and h.startswith("bytes=1000-") for h in server.range_headers)


def test_validator_change_discards_part(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD, etag="v2") as server:
        inject_manifest(_test_manifest(server.url))
        target = _cache.file_path("demo", "1", "demo.bin", tmp_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(b"STALE" * 100)
        part.with_name(part.name + ".json").write_text(
            json.dumps({"url": server.url, "etag": "v1", "last_modified": server.last_modified}))
        path = _api.fetch_resource("demo", cache_dir=tmp_path)
        assert path.read_bytes() == PAYLOAD


def test_server_ignores_range_returns_200(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD, ignore_range=True) as server:
        inject_manifest(_test_manifest(server.url))
        target = _cache.file_path("demo", "1", "demo.bin", tmp_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(PAYLOAD[:500])
        part.with_name(part.name + ".json").write_text(
            json.dumps({"url": server.url, "etag": "v1", "last_modified": server.last_modified}))
        path = _api.fetch_resource("demo", cache_dir=tmp_path)
        assert path.read_bytes() == PAYLOAD


def test_retry_then_success(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD, fail_sequence=[503, 503]) as server:
        inject_manifest(_test_manifest(server.url))
        _download.BACKOFF_BASE  # touch to ensure import
        path = _api.fetch_resource("demo", cache_dir=tmp_path)
        assert path.read_bytes() == PAYLOAD
        assert server.request_count == 3


def test_client_error_not_retried(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD, fail_sequence=[404]) as server:
        inject_manifest(_test_manifest(server.url))
        with pytest.raises(resources.ResourceError, match="HTTP 404"):
            _api.fetch_resource("demo", cache_dir=tmp_path)
        assert server.request_count == 1


# --------------------------------------------------------------------------- offline / license


def test_offline_blocks_fetch(tmp_path, inject_manifest, monkeypatch):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        monkeypatch.setenv("SCTIDY_OFFLINE", "1")
        with pytest.raises(OfflineError):
            _api.fetch_resource("demo", cache_dir=tmp_path)
        assert server.request_count == 0


def test_offline_allows_cache_hit(tmp_path, inject_manifest, monkeypatch):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        _api.fetch_resource("demo", cache_dir=tmp_path)
        count_after_fetch = server.request_count
        monkeypatch.setenv("SCTIDY_OFFLINE", "1")
        path = _api.resolve_resource("demo", cache_dir=tmp_path)
        assert path.read_bytes() == PAYLOAD
        assert server.request_count == count_after_fetch


def test_license_gated_refuses_network(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url, auto_fetch=False, license_status="unverified"))
        with pytest.raises(ResourceLicenseError):
            _api.fetch_resource("demo", cache_dir=tmp_path)
        assert server.request_count == 0


# --------------------------------------------------------------------------- resolve


def test_resolve_prefers_explicit_path(tmp_path, inject_manifest):
    inject_manifest(_test_manifest("https://example.org/demo.bin"))
    explicit = tmp_path / "mine.bin"
    explicit.write_bytes(PAYLOAD)
    path = _api.resolve_resource("demo", cache_dir=tmp_path, path=explicit)
    assert path == explicit


def test_resolve_missing_gives_fetch_call(tmp_path, inject_manifest):
    inject_manifest(_test_manifest("https://example.org/demo.bin"))
    with pytest.raises(ResourceNotFoundError, match=r"fetch_resource\('demo'\)"):
        _api.resolve_resource("demo", cache_dir=tmp_path)


def test_resolve_allow_download(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        path = _api.resolve_resource("demo", cache_dir=tmp_path, allow_download=True)
        assert path.read_bytes() == PAYLOAD


def test_resolve_env_override(tmp_path, inject_manifest, monkeypatch):
    inject_manifest(_test_manifest("https://example.org/demo.bin"))
    provided = tmp_path / "override" / "demo.bin"
    provided.parent.mkdir()
    provided.write_bytes(PAYLOAD)
    monkeypatch.setenv("SCTIDY_DEMO_DIR", str(provided.parent))
    path = _api.resolve_resource("demo", cache_dir=tmp_path)
    assert path == provided


# --------------------------------------------------------------------------- stat verification cache


def test_stat_cache_skips_rehash(tmp_path, inject_manifest, monkeypatch):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        _api.fetch_resource("demo", cache_dir=tmp_path)
        calls = []
        real = _verify.sha256_file
        monkeypatch.setattr(_verify, "sha256_file", lambda *a, **k: calls.append(1) or real(*a, **k))
        _api.resolve_resource("demo", cache_dir=tmp_path)      # first: hashed+cached by fetch already
        n_first = len(calls)
        _api.resolve_resource("demo", cache_dir=tmp_path)      # second: must use stat cache
        assert len(calls) == n_first


def test_modified_file_triggers_rehash_and_mismatch(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        path = _api.fetch_resource("demo", cache_dir=tmp_path)
        path.write_bytes(b"corrupted content")
        report = _api.verify_resource("demo", cache_dir=tmp_path)
        assert report[0]["ok"] is False and "mismatch" in report[0]["error"]


# --------------------------------------------------------------------------- versioned layout / prune


def test_versions_coexist(tmp_path):
    for version in ("1", "2"):
        d = _cache.resource_dir("demo", version, tmp_path)
        d.mkdir(parents=True)
        (d / "demo.bin").write_bytes(b"x")
    assert (tmp_path / "demo" / "1" / "demo.bin").exists()
    assert (tmp_path / "demo" / "2" / "demo.bin").exists()


def test_prune_dry_run_and_keep(tmp_path, inject_manifest):
    inject_manifest(_test_manifest("https://example.org/demo.bin"))
    import time
    for i, version in enumerate(("1", "2", "3")):
        d = _cache.resource_dir("demo", version, tmp_path)
        d.mkdir(parents=True)
        f = d / "demo.bin"
        f.write_bytes(b"x")
        os.utime(f, (1000 + i, 1000 + i))
    planned = _api.prune_cache("demo", keep=2, cache_dir=tmp_path, dry_run=True)
    assert [p["version"] for p in planned] == ["1"]
    assert all(p["removed"] is False for p in planned)
    assert (tmp_path / "demo" / "1").exists()
    _api.prune_cache("demo", keep=2, cache_dir=tmp_path, dry_run=False)
    assert not (tmp_path / "demo" / "1").exists()
    assert (tmp_path / "demo" / "2").exists() and (tmp_path / "demo" / "3").exists()


# --------------------------------------------------------------------------- disk space / permissions


def test_disk_space_check(tmp_path, inject_manifest, monkeypatch):
    import shutil as _shutil
    from collections import namedtuple
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(_download.shutil, "disk_usage", lambda p: Usage(1, 1, 10))
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        with pytest.raises(resources.ResourceError, match="disk space"):
            _api.fetch_resource("demo", cache_dir=tmp_path)


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
def test_readonly_cache_dir(tmp_path, inject_manifest):
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        ro = tmp_path / "ro"
        (ro / "demo" / "1").mkdir(parents=True)
        os.chmod(ro / "demo" / "1", 0o500)
        try:
            with pytest.raises(resources.ResourceError):
                _api.fetch_resource("demo", cache_dir=ro)
        finally:
            os.chmod(ro / "demo" / "1", 0o700)


# --------------------------------------------------------------------------- scheme policy / file://


def test_http_nonloopback_refused(inject_manifest):
    with pytest.raises(resources.ResourceError, match="insecure http"):
        _download.check_url_scheme("http://example.org/x")


def test_file_url_download(tmp_path, inject_manifest):
    source = tmp_path / "source.bin"
    source.write_bytes(PAYLOAD)
    inject_manifest(_test_manifest(source.as_uri()))
    path = _api.fetch_resource("demo", cache_dir=tmp_path)
    assert path.read_bytes() == PAYLOAD


# --------------------------------------------------------------------------- concurrency / lock


def test_concurrent_fetch_single_download(tmp_path, inject_manifest):
    import concurrent.futures as cf
    with DownloadServer(PAYLOAD, delay=0.4) as server:
        manifest = _test_manifest(server.url)

        def worker():
            # Each thread re-injects its own manifest view (module-level monkeypatch is shared).
            import sctidy.resources._api as api
            import sctidy.resources._manifest as man
            man.load_manifest = lambda: manifest
            api._manifest = man
            return api.fetch_resource("demo", cache_dir=tmp_path)

        inject_manifest(manifest)
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            results = [f.result() for f in [pool.submit(worker), pool.submit(worker)]]
        assert all(p.read_bytes() == PAYLOAD for p in results)
        assert not list(tmp_path.rglob("*.part"))


def test_lock_timeout_error(tmp_path):
    import fcntl
    lock_path = tmp_path / "x.lock"
    held = open(lock_path, "w")
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        with pytest.raises(resources.ResourceError, match="waiting for the download lock"):
            _download._acquire_lock(lock_path, 0.3)
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        held.close()


# --------------------------------------------------------------------------- CLI


def test_cli_list_status_verify_fetch_prune(tmp_path, inject_manifest, capsys):
    from sctidy.resources import _cli
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        monkeypatch_cli = _cli
        assert monkeypatch_cli.main(["list"]) == 0
        assert "demo" in capsys.readouterr().out
        assert monkeypatch_cli.main(["fetch", "demo", "--cache-dir", str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "demo.bin" in out
        assert monkeypatch_cli.main(["status", "demo", "--cache-dir", str(tmp_path)]) == 0
        assert "cached" in capsys.readouterr().out
        assert monkeypatch_cli.main(["verify", "demo", "--cache-dir", str(tmp_path)]) == 0
        assert "ok" in capsys.readouterr().out
        assert monkeypatch_cli.main(["prune", "--resource", "demo",
                                     "--cache-dir", str(tmp_path)]) == 0


def test_cli_verify_failure_exit_code(tmp_path, inject_manifest, capsys):
    from sctidy.resources import _cli
    with DownloadServer(PAYLOAD) as server:
        inject_manifest(_test_manifest(server.url))
        path = _api.fetch_resource("demo", cache_dir=tmp_path)
        path.write_bytes(b"broken")
        assert _cli.main(["verify", "demo", "--cache-dir", str(tmp_path)]) == 1


def test_cli_verify_missing_cache_exit_nonzero(tmp_path, inject_manifest, capsys):
    """A resource with no cached and no bundled file verifies as a failure."""
    from sctidy.resources import _cli
    inject_manifest(_test_manifest("https://example.org/demo.bin"))
    assert _cli.main(["verify", "demo", "--cache-dir", str(tmp_path)]) == 1
    assert "missing" in capsys.readouterr().out


def test_verify_resource_falls_back_to_bundled(tmp_path, inject_manifest, monkeypatch):
    """With no cache file, verify_resource checks the bundled file against the manifest."""
    pkg = tmp_path / "pkg"
    (pkg / "resources" / "data").mkdir(parents=True)
    bundled = pkg / "resources" / "data" / "demo.bin"
    bundled.write_bytes(PAYLOAD)
    monkeypatch.setattr(_api, "_package_dir", lambda: pkg)

    files = [{"filename": "demo.bin", "url": None, "sha256": SHA, "md5": None,
              "size": len(PAYLOAD), "bundled_path": "resources/data/demo.bin", "species": None}]
    inject_manifest(_test_manifest(None, files=files))

    report = _api.verify_resource("demo", cache_dir=tmp_path, full=True)
    assert len(report) == 1
    row = report[0]
    assert row["ok"] is True
    assert Path(row["path"]) == bundled
    assert row["sha256"] == SHA


def test_verify_resource_bundled_tampered_fails(tmp_path, inject_manifest, monkeypatch):
    """A tampered bundled file (no cache) is reported as a verification failure."""
    pkg = tmp_path / "pkg"
    (pkg / "resources" / "data").mkdir(parents=True)
    bundled = pkg / "resources" / "data" / "demo.bin"
    bundled.write_bytes(b"corrupted bundled content")
    monkeypatch.setattr(_api, "_package_dir", lambda: pkg)

    files = [{"filename": "demo.bin", "url": None, "sha256": SHA, "md5": None,
              "size": len(PAYLOAD), "bundled_path": "resources/data/demo.bin", "species": None}]
    inject_manifest(_test_manifest(None, files=files))

    report = _api.verify_resource("demo", cache_dir=tmp_path, full=True)
    assert report[0]["ok"] is False
    assert "mismatch" in report[0]["error"]


def test_verify_resource_prefers_cache_over_bundled(tmp_path, inject_manifest, monkeypatch):
    """A complete cache file is verified even when a bundled file also exists."""
    pkg = tmp_path / "pkg"
    (pkg / "resources" / "data").mkdir(parents=True)
    (pkg / "resources" / "data" / "demo.bin").write_bytes(b"stale bundled")
    monkeypatch.setattr(_api, "_package_dir", lambda: pkg)

    files = [{"filename": "demo.bin", "url": None, "sha256": SHA, "md5": None,
              "size": len(PAYLOAD), "bundled_path": "resources/data/demo.bin", "species": None}]
    with DownloadServer(PAYLOAD) as server:
        files[0]["url"] = server.url
        inject_manifest(_test_manifest(server.url, files=files))
        cached = _api.fetch_resource("demo", cache_dir=tmp_path)
        report = _api.verify_resource("demo", cache_dir=tmp_path, full=True)
    assert report[0]["ok"] is True
    assert Path(report[0]["path"]) == cached


def test_cli_fetch_license_gated_exit_code(tmp_path, inject_manifest):
    from sctidy.resources import _cli
    inject_manifest(_test_manifest("https://example.org/x", auto_fetch=False,
                                   license_status="unverified"))
    assert _cli.main(["fetch", "demo", "--cache-dir", str(tmp_path)]) == 2


# --------------------------------------------------------------------------- import has no network


def test_import_has_no_network(tmp_path):
    script = textwrap.dedent("""
        import socket
        def _block(self, *a, **k):
            raise AssertionError("network access during import/resolve")
        socket.socket.connect = _block
        socket.socket.connect_ex = _block
        import sctidy
        from sctidy import resources
        p = resources.resolve_resource("gene_aliases_human", species="human")
        assert p.name == "gene_aliases_human.tsv.gz" and p.is_file(), p
        print("OK")
    """)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                            text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_bundled_resolve_matches_package_file():
    path = _api.resolve_resource("gene_aliases_mouse", species="mouse")
    assert path.name == "gene_aliases_mouse.tsv.gz" and path.is_file()
