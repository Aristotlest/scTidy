"""Test bundled GO annotation files and search path."""
import os
from pathlib import Path
import pytest


def test_bundled_go_files_exist():
    """GO annotation files are bundled in sctidy/resources/data/."""
    from sctidy._utils.paths import PACKAGE_DIR
    data_dir = Path(PACKAGE_DIR) / 'resources' / 'data'
    go_sqlite = data_dir / 'go_3.24.sqlite'
    go_keys_sqlite = data_dir / 'go_3.24_keys.sqlite'
    assert go_sqlite.is_file(), f"Bundled GO file not found: {go_sqlite}"
    assert go_keys_sqlite.is_file(), f"Bundled GO keys file not found: {go_keys_sqlite}"


def test_bundled_go_matches_manifest():
    """Bundled GO files match manifest sha256."""
    import hashlib
    import json
    from sctidy._utils.paths import PACKAGE_DIR
    manifest_path = Path(PACKAGE_DIR) / 'resources' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    go_entry = next((r for r in manifest['resources'] if r['id'] == 'go_annotation'), None)
    assert go_entry is not None, "go_annotation not in manifest"

    data_dir = Path(PACKAGE_DIR) / 'resources' / 'data'
    for file_record in go_entry['files']:
        filename = file_record['filename']
        path = data_dir / filename
        assert path.is_file(), f"Manifest declares {filename} but file not found"
        expected_sha256 = file_record['sha256']
        observed_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        assert observed_sha256 == expected_sha256, \
            f"{filename} sha256 mismatch: expected {expected_sha256}, got {observed_sha256}"


def test_annotation_search_includes_bundled_data(monkeypatch):
    """_annotation_search_dirs includes sctidy/resources/data."""
    from sctidy.core.gene_annotation_db import _annotation_search_dirs
    from sctidy._utils.paths import PACKAGE_DIR

    # Clear env to get predictable search path
    monkeypatch.delenv('SCTIDY_ANNOTATION_DIR', raising=False)
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)

    dirs = _annotation_search_dirs()
    bundled_data_dir = Path(PACKAGE_DIR) / 'resources' / 'data'
    assert bundled_data_dir in dirs, \
        f"Bundled data dir {bundled_data_dir} not in search path: {dirs}"


def test_annotation_file_finds_bundled_go(monkeypatch, tmp_path):
    """_annotation_file resolves bundled GO when no env override exists."""
    from sctidy.core.gene_annotation_db import _annotation_file
    from sctidy._utils.paths import PACKAGE_DIR

    # Clear env and set a fake cache that doesn't have GO
    monkeypatch.delenv('SCTIDY_ANNOTATION_DIR', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))

    # _annotation_file should find the bundled file
    go_path = _annotation_file('go_3.24.sqlite', 'go')
    bundled_data_dir = Path(PACKAGE_DIR) / 'resources' / 'data'
    expected_path = bundled_data_dir / 'go_3.24.sqlite'
    assert go_path == expected_path, f"Expected {expected_path}, got {go_path}"
    assert go_path.is_file()


def test_sctidy_annotation_dir_overrides_bundled(monkeypatch, tmp_path):
    """$SCTIDY_ANNOTATION_DIR takes precedence over bundled files."""
    from sctidy.core.gene_annotation_db import _annotation_search_dirs

    override_dir = tmp_path / 'custom_annotations'
    override_dir.mkdir()
    monkeypatch.setenv('SCTIDY_ANNOTATION_DIR', str(override_dir))

    dirs = _annotation_search_dirs()
    assert dirs[0] == override_dir, f"Expected {override_dir} first, got {dirs}"


def test_go_error_message_mentions_bundled(monkeypatch, tmp_path):
    """Missing GO error message mentions bundled files and search order."""
    from sctidy.core.gene_annotation_db import _annotation_file, _BUILD_HINTS

    # Point to empty directories
    monkeypatch.setenv('SCTIDY_ANNOTATION_DIR', str(tmp_path / 'empty1'))
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'empty2'))
    # Monkeypatch PACKAGE_DIR in the gene_annotation_db module itself
    import sctidy.core.gene_annotation_db as gad_module
    monkeypatch.setattr(gad_module, 'PACKAGE_DIR', str(tmp_path / 'fake_package'))

    with pytest.raises(FileNotFoundError) as exc_info:
        _annotation_file('go_3.24.sqlite', 'go')

    error_msg = str(exc_info.value)
    assert 'go_3.24.sqlite' in error_msg
    # Error should mention that it's now bundled
    assert 'bundled' in _BUILD_HINTS['go'].lower() or 'shipped' in _BUILD_HINTS['go'].lower()


def test_verify_resource_checks_bundled_go(tmp_path):
    """verify_resource('go_annotation') verifies the bundled files, not an absent cache."""
    import json
    from sctidy.resources import _api
    from sctidy._utils.paths import PACKAGE_DIR

    data_dir = Path(PACKAGE_DIR) / 'resources' / 'data'
    manifest = json.loads((Path(PACKAGE_DIR) / 'resources' / 'manifest.json').read_text())
    go_entry = next(r for r in manifest['resources'] if r['id'] == 'go_annotation')
    expected = {f['filename']: f['sha256'] for f in go_entry['files']}

    # Empty cache_dir forces the fallback to the bundled files.
    report = _api.verify_resource('go_annotation', cache_dir=tmp_path, full=True)
    assert report, "expected a per-file report"
    for row in report:
        assert row['ok'] is True, row
        assert Path(row['path']) == data_dir / row['filename']
        assert row['sha256'] == expected[row['filename']]


def test_cli_verify_bundled_go_exit_zero(tmp_path, capsys):
    """CLI verify of the bundled go_annotation returns 0 and prints ok."""
    from sctidy.resources import _cli

    code = _cli.main(['verify', 'go_annotation', '--cache-dir', str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert 'ok' in out
    assert 'missing' not in out

