"""scTidy: tidy scientific analysis facades for native AnnData workflows.

The package itself is lightweight. Mainline functions are lazy exports, so
``import sctidy as st`` gives one entry point (``st.normalize_log1p(...)``),
while ``from sctidy import <submodule>`` still imports submodules explicitly;
heavy scientific dependencies load only when a name is first used. The
``TYPE_CHECKING`` imports below list the same names for IDEs and type checkers.
"""

from typing import TYPE_CHECKING

__version__ = '0.11.0'

# Single entry point for the documented mainline; every name resolves lazily.
_LAZY_EXPORTS = {
    'sctidy_object': 'sctidy.core.tidy_object',
    'sctidy_dict': 'sctidy.core.tidy_dict',
    # Object input/output
    'run_omics_workflow': 'sctidy.fastq.omics_workflow',
    'run_omics_workflow_batch': 'sctidy.fastq.omics_workflow',
    'find_fastq_paths': 'sctidy.fastq.omics_workflow',
    'fastq_to_object': 'sctidy.fastq.omics_workflow',
    'find_sample_paths': 'sctidy.io.object_io',
    'find_loom_paths': 'sctidy.trajectory.velocity_loom',
    'load_samples': 'sctidy.io.object_io',
    'read_sc_object': 'sctidy.io.object_io',
    'read_h5ad_dict': 'sctidy.io.object_io',
    'save_session': 'sctidy.io.session_io',
    'load_session': 'sctidy.io.session_io',
    'read_sc_objects': 'sctidy.io.object_io',
    'read_reference': 'sctidy.io.reference_io',
    'write_reference': 'sctidy.io.reference_io',
    'read_starsolo_velocity': 'sctidy.fastq.starsolo_workflow',
    # FASTQ and spatial entry points (plan_* returns the commands; run_* executes them)
    'plan_cellranger_workflow': 'sctidy.fastq.omics_workflow',
    'run_cellranger_workflow': 'sctidy.fastq.omics_workflow',
    'plan_starsolo_workflow': 'sctidy.fastq.starsolo_workflow',
    'read_visium': 'sctidy.io.spatial_io',
    'read_visium_hd': 'sctidy.io.spatial_io',
    'read_stereoseq': 'sctidy.io.spatial_io',
    'plan_visium_workflow': 'sctidy.fastq.spatial_fastq',
    'run_visium_workflow': 'sctidy.fastq.spatial_fastq',
    'import_visium_result': 'sctidy.fastq.spatial_fastq',
    'plan_visium_hd_workflow': 'sctidy.fastq.spatial_fastq',
    'run_visium_hd_workflow': 'sctidy.fastq.spatial_fastq',
    'import_visium_hd_result': 'sctidy.fastq.spatial_fastq',
    'plan_stereoseq_workflow': 'sctidy.fastq.spatial_fastq',
    'run_stereoseq_workflow': 'sctidy.fastq.spatial_fastq',
    'import_stereoseq_result': 'sctidy.fastq.spatial_fastq',
    # Gene identifiers
    'convert_gene_ids': 'sctidy.core.gene_annotation_db',
    'convert_gene_ids_to_symbol': 'sctidy.core.gene_annotation_db',
    'update_gene_symbols': 'sctidy.core.gene_symbol_update',
    # Doublets and QC
    'run_scdblfinder': 'sctidy.qc.doublets',
    'run_scrublet': 'sctidy.qc.doublets',
    'remove_doublets': 'sctidy.qc.doublets',
    'remove_doublets_scdblfinder': 'sctidy.qc.doublets',
    'remove_ambient_rna': 'sctidy.workflows.ambient_workflow',
    'run_qc_report': 'sctidy.qc.filtering',
    # Normalisation, features, embedding and integration
    'normalize_log1p': 'sctidy.pp.scanpy_workflow',
    'run_sctransform': 'sctidy.pp.sctransform',
    'select_highly_variable': 'sctidy.pp.scanpy_workflow',
    'add_gene_positions': 'sctidy.core.gene_positions',
    'genes_on_chromosomes': 'sctidy.core.gene_positions',
    'sex_genes': 'sctidy.core.gene_positions',
    'scale_data': 'sctidy.pp.scanpy_workflow',
    'run_pca': 'sctidy.pp.dimensionality',
    'run_harmony': 'sctidy.integration.harmony',
    'run_seurat_integration': 'sctidy.integration.seurat_integration',
    'run_fastmnn': 'sctidy.integration.fastmnn',
    # Graph, clustering and markers
    'build_neighbors': 'sctidy.pp.dimensionality',
    'find_clusters': 'sctidy.clustering.graph_clusters',
    'run_seurat_umap': 'sctidy.pp.snn_graph',
    'find_all_markers': 'sctidy.annotation.markers',
    # Pseudobulk and bulk differential expression
    'aggregate_pseudobulk': 'sctidy.stats.sample_analysis',
    'run_pseudobulk_de': 'sctidy.stats.differential_expression',
    'build_pseudobulk_design': 'sctidy.stats.pseudobulk_design',
    'run_pseudobulk_design_de': 'sctidy.stats.pseudobulk_design',
    'run_bulk_deseq2': 'sctidy.stats.bulk_deseq2',
    'run_bulk_limma': 'sctidy.stats.bulk_limma',
    'run_bulk_limma_design': 'sctidy.stats.bulk_limma',
    'run_bulk_limma_expression': 'sctidy.stats.bulk_limma',
    'estimate_maturity': 'sctidy.stats.maturity',
    'sample_clock_sensitivity': 'sctidy.stats.maturity',
    'build_maturity_reference': 'sctidy.stats.maturity_reference',
    'plot_maturity': 'sctidy.stats.maturity_plotting',
    'plot_maturity_heatmap': 'sctidy.stats.maturity_plotting',
    'plot_maturity_by_condition': 'sctidy.stats.maturity_plotting',
    'plot_reference_workflow_flowchart': 'sctidy.plotting.flowchart',
    'annotate_by_similarity': 'sctidy.annotation.reference_similarity',
    'similarity_gene_set_sensitivity': 'sctidy.annotation.reference_similarity',
    'estimate_reference_similarity': 'sctidy.annotation.reference_similarity',
    'plot_reference_similarity': 'sctidy.annotation.reference_similarity',
    'annotate_subclusters_by_similarity': 'sctidy.workflows.subcluster_annotation',
    'annotate_celltype_subclusters': 'sctidy.workflows.subcluster_annotation',
    'plot_subcluster_similarity': 'sctidy.workflows.subcluster_annotation',
    'build_state_reference': 'sctidy.annotation.state_reference',
    'harmonize_author_labels': 'sctidy.annotation.label_harmonization',
    # One-call wrappers (each composes the steps above)
    'set_workflow': 'sctidy.workflows.samples_workflow',
    'get_workflow': 'sctidy.workflows.samples_workflow',
    'run_samples_integration': 'sctidy.workflows.samples_workflow',
    'run_samples_clustering': 'sctidy.workflows.samples_workflow',
    'rerun_umap': 'sctidy.workflows.samples_workflow',
    # Provenance
    'methods_text': 'sctidy.core.history',
    'tidy_records': 'sctidy.core.records',
    'summarize_cell_retention': 'sctidy.qc.flags',
    'session_history': 'sctidy.core.history',
    'clear_session_history': 'sctidy.core.history',
    'set_history_recording': 'sctidy.core.history',
    # Colour palettes
    'set_default_palette': 'sctidy.plotting.palettes',
    'get_default_palette': 'sctidy.plotting.palettes',
    'reset_default_palette': 'sctidy.plotting.palettes',
    'palette_context': 'sctidy.plotting.palettes',
    # Help
    'params': 'sctidy.core.function_params',
    'load_all_functions': 'sctidy.core.public_functions',
}

__all__ = ['__version__', *_LAZY_EXPORTS]

if TYPE_CHECKING:
    # The same names for IDEs and type checkers, which do not run __getattr__.
    from sctidy.core.tidy_object import sctidy_object as sctidy_object
    from sctidy.core.tidy_dict import sctidy_dict as sctidy_dict
    from sctidy.fastq.omics_workflow import run_omics_workflow as run_omics_workflow
    from sctidy.fastq.omics_workflow import run_omics_workflow_batch as run_omics_workflow_batch
    from sctidy.fastq.omics_workflow import find_fastq_paths as find_fastq_paths
    from sctidy.fastq.omics_workflow import fastq_to_object as fastq_to_object
    from sctidy.io.object_io import find_sample_paths as find_sample_paths
    from sctidy.trajectory.velocity_loom import find_loom_paths as find_loom_paths
    from sctidy.io.object_io import load_samples as load_samples
    from sctidy.io.object_io import read_sc_object as read_sc_object
    from sctidy.io.object_io import read_h5ad_dict as read_h5ad_dict
    from sctidy.io.session_io import save_session as save_session
    from sctidy.io.session_io import load_session as load_session
    from sctidy.io.object_io import read_sc_objects as read_sc_objects
    from sctidy.io.reference_io import read_reference as read_reference
    from sctidy.io.reference_io import write_reference as write_reference
    from sctidy.fastq.starsolo_workflow import read_starsolo_velocity as read_starsolo_velocity
    from sctidy.fastq.omics_workflow import plan_cellranger_workflow as plan_cellranger_workflow
    from sctidy.fastq.omics_workflow import run_cellranger_workflow as run_cellranger_workflow
    from sctidy.fastq.starsolo_workflow import plan_starsolo_workflow as plan_starsolo_workflow
    from sctidy.io.spatial_io import read_visium as read_visium
    from sctidy.io.spatial_io import read_visium_hd as read_visium_hd
    from sctidy.io.spatial_io import read_stereoseq as read_stereoseq
    from sctidy.fastq.spatial_fastq import plan_visium_workflow as plan_visium_workflow
    from sctidy.fastq.spatial_fastq import run_visium_workflow as run_visium_workflow
    from sctidy.fastq.spatial_fastq import import_visium_result as import_visium_result
    from sctidy.fastq.spatial_fastq import plan_visium_hd_workflow as plan_visium_hd_workflow
    from sctidy.fastq.spatial_fastq import run_visium_hd_workflow as run_visium_hd_workflow
    from sctidy.fastq.spatial_fastq import import_visium_hd_result as import_visium_hd_result
    from sctidy.fastq.spatial_fastq import plan_stereoseq_workflow as plan_stereoseq_workflow
    from sctidy.fastq.spatial_fastq import run_stereoseq_workflow as run_stereoseq_workflow
    from sctidy.fastq.spatial_fastq import import_stereoseq_result as import_stereoseq_result
    from sctidy.core.gene_annotation_db import convert_gene_ids as convert_gene_ids
    from sctidy.core.gene_annotation_db import convert_gene_ids_to_symbol as convert_gene_ids_to_symbol
    from sctidy.core.gene_symbol_update import update_gene_symbols as update_gene_symbols
    from sctidy.qc.doublets import run_scdblfinder as run_scdblfinder
    from sctidy.qc.doublets import run_scrublet as run_scrublet
    from sctidy.qc.doublets import remove_doublets as remove_doublets
    from sctidy.qc.doublets import remove_doublets_scdblfinder as remove_doublets_scdblfinder
    from sctidy.workflows.ambient_workflow import remove_ambient_rna as remove_ambient_rna
    from sctidy.qc.filtering import run_qc_report as run_qc_report
    from sctidy.pp.scanpy_workflow import normalize_log1p as normalize_log1p
    from sctidy.pp.sctransform import run_sctransform as run_sctransform
    from sctidy.pp.scanpy_workflow import select_highly_variable as select_highly_variable
    from sctidy.core.gene_positions import add_gene_positions as add_gene_positions
    from sctidy.core.gene_positions import genes_on_chromosomes as genes_on_chromosomes
    from sctidy.core.gene_positions import sex_genes as sex_genes
    from sctidy.pp.scanpy_workflow import scale_data as scale_data
    from sctidy.pp.dimensionality import run_pca as run_pca
    from sctidy.integration.harmony import run_harmony as run_harmony
    from sctidy.integration.seurat_integration import run_seurat_integration as run_seurat_integration
    from sctidy.integration.fastmnn import run_fastmnn as run_fastmnn
    from sctidy.pp.dimensionality import build_neighbors as build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters as find_clusters
    from sctidy.pp.snn_graph import run_seurat_umap as run_seurat_umap
    from sctidy.annotation.markers import find_all_markers as find_all_markers
    from sctidy.stats.sample_analysis import aggregate_pseudobulk as aggregate_pseudobulk
    from sctidy.stats.differential_expression import run_pseudobulk_de as run_pseudobulk_de
    from sctidy.stats.pseudobulk_design import build_pseudobulk_design as build_pseudobulk_design
    from sctidy.stats.pseudobulk_design import run_pseudobulk_design_de as run_pseudobulk_design_de
    from sctidy.stats.bulk_deseq2 import run_bulk_deseq2 as run_bulk_deseq2
    from sctidy.stats.bulk_limma import run_bulk_limma as run_bulk_limma
    from sctidy.stats.bulk_limma import run_bulk_limma_design as run_bulk_limma_design
    from sctidy.stats.bulk_limma import run_bulk_limma_expression as run_bulk_limma_expression
    from sctidy.stats.maturity import estimate_maturity as estimate_maturity
    from sctidy.stats.maturity import sample_clock_sensitivity as sample_clock_sensitivity
    from sctidy.stats.maturity_reference import build_maturity_reference as build_maturity_reference
    from sctidy.stats.maturity_plotting import plot_maturity as plot_maturity
    from sctidy.stats.maturity_plotting import plot_maturity_heatmap as plot_maturity_heatmap
    from sctidy.stats.maturity_plotting import plot_maturity_by_condition as plot_maturity_by_condition
    from sctidy.plotting.flowchart import plot_reference_workflow_flowchart as plot_reference_workflow_flowchart
    from sctidy.annotation.reference_similarity import annotate_by_similarity as annotate_by_similarity
    from sctidy.annotation.reference_similarity import similarity_gene_set_sensitivity as similarity_gene_set_sensitivity
    from sctidy.annotation.reference_similarity import estimate_reference_similarity as estimate_reference_similarity
    from sctidy.annotation.reference_similarity import plot_reference_similarity as plot_reference_similarity
    from sctidy.workflows.subcluster_annotation import annotate_subclusters_by_similarity as annotate_subclusters_by_similarity
    from sctidy.workflows.subcluster_annotation import annotate_celltype_subclusters as annotate_celltype_subclusters
    from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity as plot_subcluster_similarity
    from sctidy.annotation.state_reference import build_state_reference as build_state_reference
    from sctidy.annotation.label_harmonization import harmonize_author_labels as harmonize_author_labels
    from sctidy.workflows.samples_workflow import set_workflow as set_workflow
    from sctidy.workflows.samples_workflow import get_workflow as get_workflow
    from sctidy.workflows.samples_workflow import run_samples_integration as run_samples_integration
    from sctidy.workflows.samples_workflow import run_samples_clustering as run_samples_clustering
    from sctidy.workflows.samples_workflow import rerun_umap as rerun_umap
    from sctidy.core.history import methods_text as methods_text
    from sctidy.core.records import tidy_records as tidy_records
    from sctidy.qc.flags import summarize_cell_retention as summarize_cell_retention
    from sctidy.core.history import session_history as session_history
    from sctidy.core.history import clear_session_history as clear_session_history
    from sctidy.core.history import set_history_recording as set_history_recording
    from sctidy.plotting.palettes import set_default_palette as set_default_palette
    from sctidy.plotting.palettes import get_default_palette as get_default_palette
    from sctidy.plotting.palettes import reset_default_palette as reset_default_palette
    from sctidy.plotting.palettes import palette_context as palette_context
    from sctidy.core.function_params import params as params
    from sctidy.core.public_functions import load_all_functions as load_all_functions


def __getattr__(name):
    # PEP 562 lazy export; unknown names must raise AttributeError so that
    # ``from sctidy import <submodule>`` falls back to importing the submodule.
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    from importlib import import_module
    value = getattr(import_module(target), name)
    globals()[name] = value
    _register_pandas_methods()
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


class _FormerModuleFinder:
    """Imports the flat module paths of scTidy <= 0.5.3 (``sctidy.verbs``, ``sctidy.sc_qc``, ...).

    The former name becomes a small alias module whose attributes resolve in the subpackage
    module that now holds them (``sctidy._utils.former_paths``), with a FutureWarning naming the
    new path. It is the last finder on ``sys.meta_path``, so it only sees names nothing else
    can import.
    """

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if not fullname.startswith('sctidy.') or fullname.count('.') != 1:
            return None
        from sctidy._utils.former_paths import MODULES
        if fullname not in MODULES:
            return None
        from importlib.machinery import ModuleSpec
        return ModuleSpec(fullname, cls)

    @staticmethod
    def create_module(spec):
        return None

    @staticmethod
    def exec_module(module):
        import warnings
        from importlib import import_module
        from sctidy._utils.former_paths import MODULES, NAMES
        name = module.__name__
        target = import_module(MODULES[name])
        warnings.warn(f'{name} is the scTidy 0.5.3 module path; import {target.__name__} '
                      'instead (the former path will be removed in a later version)',
                      FutureWarning, stacklevel=2)

        def __getattr__(attribute):
            if attribute.startswith('__') and attribute.endswith('__'):
                raise AttributeError(f'module {name!r} has no attribute {attribute!r}')
            moved = NAMES.get(f'{name}:{attribute}')
            owner = import_module(moved) if moved else target
            try:
                return getattr(owner, attribute)
            except AttributeError:
                raise AttributeError(f'module {name!r} has no attribute {attribute!r}') from None

        module.__getattr__ = __getattr__
        module.__dir__ = lambda: sorted(set(dir(target)))
        module.__doc__ = f'Former path of {target.__name__} (scTidy <= 0.5.3).'
        if hasattr(target, '__all__'):
            module.__all__ = list(target.__all__)


def _install_former_module_finder():
    import sys
    if not any(isinstance(finder, type) and finder.__name__ == '_FormerModuleFinder'
               for finder in sys.meta_path):
        sys.meta_path.append(_FormerModuleFinder)


def _register_pandas_methods():
    # df.peek(): attached only once pandas is loaded, so the root import stays light.
    from sctidy.core._pandas_methods import register as register
    register()


# ``function.params()`` on every public function and method of the sctidy submodules.
from sctidy.core.function_params import _install as _install_params
_install_params()
del _install_params

_register_pandas_methods()
_install_former_module_finder()
