# scTidy Resource Layer

The resource layer provides unified management of bundled files, downloadable datasets, and license-gated databases.

## Design

- **Manifest**: `sctidy/resources/manifest.json` declares every resource with metadata (ID, version, license status, files, checksums).
- **Explicit fetch**: `fetch_resource(resource_id, ...)` downloads and verifies files, enforcing license gates.
- **Offline-first resolve**: `resolve_resource(resource_id, ...)` searches local caches and bundled files without network access unless `allow_download=True`.
- **Cache layout**: `<cache_root>/<resource_id>/<version>/<filename>` with provenance sidecars (`.sidecar.json`).
- **License gates**: Resources whose license cannot be automatically verified (`license_status != 'verified'` or `auto_fetch=False`) are never downloaded by scTidy; users must supply them.
- **Stat-based verification**: Checksums are cached by file stat (size, mtime, inode) to avoid re-hashing on every access.
- **CLI**: `python -m sctidy.resources list|status|verify|fetch|prune` for interactive queries.

## Environment Variables

- `SCTIDY_CACHE_DIR`: resource cache root (default: `$XDG_CACHE_HOME/sctidy` or `~/.cache/sctidy`)
- `SCTIDY_OFFLINE`: when set to `1`, forbids all network access (raises `OfflineError`)
- `SCTIDY_ALLOW_HTTP`: when set to `1`, allows plain HTTP downloads (default: HTTPS only)
- `SCTIDY_NICHENET_DIR`: NicheNet conversion output and resource cache directory (overrides default)
- `SCTIDY_ANNOTATION_DIR`: annotation database search directory (highest priority)

## Bundled Resources

Shipped in the wheel and found via `resolve_resource` without download:

### Gene Aliases

- **IDs**: `gene_aliases_human`, `gene_aliases_mouse`
- **Source**: org.Hs.eg.db / org.Mm.eg.db 3.24.6
- **License**: Artistic-2.0 (verified)
- **Location**: `sctidy/core/gene_aliases_{human,mouse}.tsv.gz`
- **Used by**: `sctidy.core.gene_symbol_update`

### GO Annotation Snapshot

- **ID**: `go_annotation`
- **Version**: 3.24 (OrgDb 3.24.6 / GO.db 3.24.0)
- **License**: Artistic-2.0 (verified)
- **Files**: `go_3.24.sqlite`, `go_3.24_keys.sqlite`
- **Location**: `sctidy/resources/data/`
- **Used by**: `sctidy.enrichment.over_representation_analysis` and related GO-based ORA functions
- **Search path**: User can override with `$SCTIDY_ANNOTATION_DIR` > `~/.cache/sctidy/annotations` > bundled package data > repository `annotations/`

## Downloadable Resources

Auto-fetchable with `fetch_resource`:

### NicheNet v2 Prior

- **ID**: `nichenet_prior`
- **Version**: 7074291 (Zenodo record ID)
- **Species**: `human`, `mouse` (specify via `species=` parameter)
- **License**: CC-BY-4.0 (verified)
- **Source**: Browaeys R et al., Zenodo DOI [10.5281/zenodo.7074291](https://zenodo.org/records/7074291)
- **Files**: 3 `.rds` files per species (ligand-target matrix, LR network, weighted networks)
- **Checksums**: MD5 from published `MD5SUMS` verified on download
- **Used by**: `sctidy.communication.nichenet_prior.download_nichenet_prior` / `load_nichenet_prior`
- **Cache**: `<cache_root>/nichenet_prior/7074291/`
- **Example**:

  ```python
  from sctidy.resources import fetch_resource
  # Download human NicheNet prior
  path = fetch_resource('nichenet_prior', species='human')
  # Or via the domain API:
  from sctidy.communication.nichenet_prior import download_nichenet_prior
  manifest = download_nichenet_prior(species='human')
  ```

## License-Gated / User-Supplied Resources

Listed for discoverability only; scTidy never downloads them. `license_status='unverified'` or `auto_fetch=False`.

### CellChatDB

- **ID**: `cellchatdb`
- **Source**: <https://github.com/jinworks/CellChat> (R package)
- **Notes**: Redistribution license not verified; provide via `sctidy.communication.cellchat.import_cellchat_db`

### CellPhoneDB v5

- **ID**: `cellphonedb`
- **Source**: <https://github.com/ventolab/cellphonedb-data>
- **Notes**: Download the `.zip` archive yourself and pass to `run_cellphonedb_statistical(database_zip=...)`
- **Environment override**: `$SCTIDY_CELLPHONEDB_ZIP`

### cisTarget Databases

- **ID**: `cistarget`
- **Source**: <https://resources.aertslab.org/cistarget/> (motif ranking `.feather` and annotation `.tbl`)
- **Notes**: Register local files with `sctidy.regulon.resources.register_resources`

### CellTypist Models

- **ID**: `celltypist_models`
- **Source**: <https://www.celltypist.org/models>
- **Notes**: CellTypist manages its own cache under `~/.celltypist`; scTidy does not fetch them

## Example Usage

```python
from sctidy.resources import fetch_resource, resolve_resource, list_resources

# List all available resources
resources_df = list_resources()

# Download NicheNet prior for human (network-enabled)
path = fetch_resource('nichenet_prior', species='human', cache_dir='my_cache')

# Resolve GO annotation locally (offline-first; uses bundled files)
go_path = resolve_resource('go_annotation')

# Explicit download when nothing is cached
go_path = resolve_resource('go_annotation', allow_download=False)
# Raises ResourceNotFoundError with a ready-to-paste fetch_resource(...) call
```

## Annotation Database Search

For `convert_gene_ids`, `map_gene_ids`, and ORA functions, database files are searched in order:

1. `$SCTIDY_ANNOTATION_DIR` (highest priority; user override)
2. `$XDG_CACHE_HOME/sctidy/annotations` (default `~/.cache/sctidy/annotations`)
3. Package bundled data (`sctidy/resources/data/`) — **GO 3.24 snapshot is here**
4. Repository development directory (`<repo>/annotations`) — for source builds only

OrgDb snapshots (`hsa.sqlite`, `mmu.sqlite`) and MGI homology (`mgi_homology.sqlite`) are not bundled and must be built or placed in one of the above directories. See `docs/GENE_ANNOTATION_DB.md` for build instructions.
