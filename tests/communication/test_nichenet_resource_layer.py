"""NicheNet prior resource-layer integration tests."""
import pytest
from pathlib import Path
from tests._nichenet_data import FIXTURE, synthetic_prior
from sctidy.communication import nichenet_prior as store


SYNTHETIC_FILES = {'ligand_target_matrix': 'synthetic_ligand_target_matrix.rds',
                   'lr_network': 'synthetic_lr_network.rds',
                   'weighted_networks': 'synthetic_weighted_networks.rds'}


@pytest.fixture(scope='module')
def prior():
    return synthetic_prior()


def test_download_calls_fetch_resource(tmp_path, monkeypatch, prior):
    """download_nichenet_prior with source_dir=None calls fetch_resource."""
    fetch_called = []

    def fake_fetch(resource_id, *, species=None, cache_dir=None, verify=True, force=False):
        fetch_called.append({'resource_id': resource_id, 'species': species, 'cache_dir': cache_dir})
        # Return fixture directory as if it were the resource cache
        return FIXTURE

    # Patch sctidy.resources.fetch_resource and import within nichenet_prior
    from sctidy import resources as res_module
    monkeypatch.setattr(res_module, 'fetch_resource', fake_fetch)
    # Patch also at nichenet_prior module level (the import happens inside download_nichenet_prior)
    monkeypatch.setattr('sctidy.communication.nichenet_prior.fetch_resource', fake_fetch, raising=False)

    # Patch synthetic file MD5s
    import hashlib
    files = {role: (name, hashlib.md5((FIXTURE / name).read_bytes()).hexdigest())
             for role, name in SYNTHETIC_FILES.items()}
    monkeypatch.setitem(store.SOURCE_FILES, 'human', files)

    cache_dir = tmp_path / 'conv-cache'
    manifest = store.download_nichenet_prior(species='human', cache_dir=cache_dir)

    assert len(fetch_called) == 1
    assert fetch_called[0]['resource_id'] == 'nichenet_prior'
    assert fetch_called[0]['species'] == 'human'
    # Explicit cache_dir should be passed to fetch_resource as resource cache root
    assert fetch_called[0]['cache_dir'] == cache_dir
    assert manifest['source'] == 'resource_layer'
    assert manifest['resource_id'] == 'nichenet_prior'
    assert manifest['resource_version'] == '7074291'
    assert 'source_paths' in manifest
    assert all(role in manifest['source_paths'] for role in SYNTHETIC_FILES)


def test_download_respects_offline_error(tmp_path, monkeypatch):
    """OfflineError from fetch_resource is transparently raised."""
    from sctidy.resources import OfflineError

    def fake_fetch(*args, **kwargs):
        raise OfflineError("SCTIDY_OFFLINE is set; cannot fetch")

    from sctidy import resources as res_module
    monkeypatch.setattr(res_module, 'fetch_resource', fake_fetch)
    monkeypatch.setattr('sctidy.communication.nichenet_prior.fetch_resource', fake_fetch, raising=False)

    with pytest.raises(OfflineError, match="SCTIDY_OFFLINE"):
        store.download_nichenet_prior(species='human', cache_dir=tmp_path)


def test_download_respects_resource_license_error(tmp_path, monkeypatch):
    """ResourceLicenseError from fetch_resource is transparently raised."""
    from sctidy.resources import ResourceLicenseError

    def fake_fetch(*args, **kwargs):
        raise ResourceLicenseError("resource 'nichenet_prior' is not auto-fetchable")

    from sctidy import resources as res_module
    monkeypatch.setattr(res_module, 'fetch_resource', fake_fetch)
    monkeypatch.setattr('sctidy.communication.nichenet_prior.fetch_resource', fake_fetch, raising=False)

    with pytest.raises(ResourceLicenseError, match="not auto-fetchable"):
        store.download_nichenet_prior(species='human', cache_dir=tmp_path)


def test_load_missing_suggests_resource_layer(tmp_path):
    """Missing prior error message includes fetch_resource call."""
    with pytest.raises(FileNotFoundError, match=r"fetch_resource\('nichenet_prior', species='mouse'\)"):
        store.load_nichenet_prior(species='mouse', cache_dir=tmp_path)
