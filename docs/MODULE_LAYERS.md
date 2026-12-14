# Module layers

scTidy modules live in subpackages of `sctidy`. Each subpackage has a level; a module may import from its own subpackage or from a subpackage of a lower level, so the subpackages form an acyclic graph. `tests/test_module_layers.py` checks this on the source (AST, no imports executed), including imports inside function bodies; imports under `if TYPE_CHECKING:` are not counted. Imports are absolute (`from sctidy.pp.dimensionality import run_pca`).

| Level | Subpackage | Contents |
| --- | --- | --- |
| 0 | `_utils` | dependency-free helpers: argument checks, editor type variables, tidy-table helpers, facet order, package paths, the 0.5.3 module path table |
| 1 | `_r` | Python ports of R numerical routines (`stats`, RNG, `hclust`, `kmeans`, `nlminb`, `smooth.spline`, qvalue, glmnet, kernel PLS, GAM) |
| 2 | `core` | `sctidy_object` / `sctidy_dict`, tidy verbs, history and methods text, metadata accessors (`single_cell`), step records, plot data, parameter tables, h5ad conversion, workflow profiles, gene annotation |
| 2 | `_kernels` | shared numerical kernels: glmGamPoi, SCTransform, Seurat Louvain |
| 3 | `pp` | normalisation, highly variable features, scaling, PCA, neighbours, SNN graph, UMAP, diffusion map, SCTransform, gene-set scores |
| 3 | `plotting` | general figures: embeddings, dot plots, expression violins, expression and composition summaries |
| 3 | `integration` | Harmony, fastMNN, Seurat anchor integration |
| 4 | `qc` | QC metrics, flags and filtering, doublets, ambient RNA, droplet calling, QC plots |
| 4 | `stats` | bulk and pseudobulk DE, GSEA, ORA, GSVA, Milo, sample-level analysis, time courses |
| 4 | `clustering` | graph clustering (Leiden/Louvain, Seurat FindClusters), sub-clustering, cluster plots |
| 4 | `annotation` | markers, label transfer, SingleR, reference mapping, CNV, manual labels |
| 4 | `trajectory` | Monocle 2/3, PAGA, Slingshot, RNA velocity, CellRank, pseudotime analyses |
| 4 | `spatial` | spatial neighbourhoods, niches, BANKSY, deconvolution, spatial SCT and plots |
| 5 | `io` | object import and export, R object bridge, spatial readers, sessions; may compute QC at load time |
| 5 | `regulon` | pySCENIC GRN, cisTarget and AUCell, regulon specificity and plots |
| 6 | `fastq` | FASTQ workflows (Cell Ranger, STARsolo, spatial) and resource limits |
| 6 | `communication` | CellChat, CellPhoneDB, NicheNet |
| 6 | `workflows` | multi-sample workflows and the ambient RNA workflow |

`_vendor` holds vendored third-party code and is outside the levels; it may import only `_utils`, `_r`, `_kernels` and other `_vendor` packages (checked by the same test file). The level table lives in the test file; a new subpackage must be listed there.

A module or subpackage whose name starts with an underscore is private (implementation detail, not public API).

## The one exception

`core.tidy_object` and `core.tidy_dict` define the methods of `sctidy_object` and `sctidy_dict`, which forward to the analysis functions in every subpackage. These two modules may import any subpackage, but only inside a method body (lazily); at module level they import nothing above `core`.

`core.function_params` (`params`) and `core.public_functions` (`load_all_functions`) serve every public function, so at call time they look submodules up by name with `importlib`; they contain no `import` of a subpackage above `core`.

Any other upward import means code sits in the wrong subpackage: move it down to the lowest level that all its users can import.

Import a name from the module that defines it. When a helper moves, its callers are updated; the old module does not re-export it. The only re-exports are the documented public entry points listed in `PUBLIC_REEXPORTS` of the test file (`communication.cellchat`, `io.object_io`).

## Tests

Tests mirror the package: the tests of a module in `sctidy/<subpackage>/` live in `tests/<subpackage>/` (for example `tests/qc/test_sc_doublets.py`). Tests that check a contract across the whole package (import levels, naming, public exports, packaging, notebooks) and cross-module regression tests stay in `tests/`. `tests` is a package, so shared helpers and fixtures import absolutely: `from tests import _paths`, `from tests.qc.test_ambient_rna_auto import synthetic`.
