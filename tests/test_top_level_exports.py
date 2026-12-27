"""The package root exposes the documented mainline as lazy exports."""
import importlib
import subprocess
import sys
import unittest
from pathlib import Path

import sctidy


MAINLINE = {
    'annotate_by_similarity': 'sctidy.annotation.reference_similarity',
    'annotate_subclusters_by_similarity': 'sctidy.workflows.subcluster_annotation',
    'annotate_celltype_subclusters': 'sctidy.workflows.subcluster_annotation',
    'build_state_reference': 'sctidy.annotation.state_reference',
    'harmonize_author_labels': 'sctidy.annotation.label_harmonization',
    'similarity_gene_set_sensitivity': 'sctidy.annotation.reference_similarity',
    'estimate_reference_similarity': 'sctidy.annotation.reference_similarity',
    'sctidy_object': 'sctidy.core.tidy_object',
    'sctidy_dict': 'sctidy.core.tidy_dict',
    'run_omics_workflow': 'sctidy.fastq.omics_workflow',
    'run_omics_workflow_batch': 'sctidy.fastq.omics_workflow',
    'find_fastq_paths': 'sctidy.fastq.omics_workflow',
    'fastq_to_object': 'sctidy.fastq.omics_workflow',
    'find_sample_paths': 'sctidy.io.object_io',
    'load_samples': 'sctidy.io.object_io',
    'read_sc_object': 'sctidy.io.object_io',
    'run_scdblfinder': 'sctidy.qc.doublets',
    'run_scrublet': 'sctidy.qc.doublets',
    'remove_doublets': 'sctidy.qc.doublets',
    'remove_doublets_scdblfinder': 'sctidy.qc.doublets',
    'run_qc_report': 'sctidy.qc.filtering',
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
    'build_neighbors': 'sctidy.pp.dimensionality',
    'find_clusters': 'sctidy.clustering.graph_clusters',
    'run_seurat_umap': 'sctidy.pp.snn_graph',
    'find_all_markers': 'sctidy.annotation.markers',
    'run_samples_integration': 'sctidy.workflows.samples_workflow',
    'run_samples_clustering': 'sctidy.workflows.samples_workflow',
    'methods_text': 'sctidy.core.history',
    'tidy_records': 'sctidy.core.records',
    'summarize_cell_retention': 'sctidy.qc.flags',
    'read_h5ad_dict': 'sctidy.io.object_io',
    'remove_ambient_rna': 'sctidy.workflows.ambient_workflow',
    'save_session': 'sctidy.io.session_io',
    'load_session': 'sctidy.io.session_io',
    'read_sc_objects': 'sctidy.io.object_io',
    'read_reference': 'sctidy.io.reference_io',
    'write_reference': 'sctidy.io.reference_io',
    'read_starsolo_velocity': 'sctidy.fastq.starsolo_workflow',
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
    'convert_gene_ids': 'sctidy.core.gene_annotation_db',
    'convert_gene_ids_to_symbol': 'sctidy.core.gene_annotation_db',
    'update_gene_symbols': 'sctidy.core.gene_symbol_update',
    'aggregate_pseudobulk': 'sctidy.stats.sample_analysis',
    'run_pseudobulk_de': 'sctidy.stats.differential_expression',
    'build_pseudobulk_design': 'sctidy.stats.pseudobulk_design',
    'estimate_maturity': 'sctidy.stats.maturity',
    'sample_clock_sensitivity': 'sctidy.stats.maturity',
    'build_maturity_reference': 'sctidy.stats.maturity_reference',
    'plot_maturity': 'sctidy.stats.maturity_plotting',
    'plot_maturity_heatmap': 'sctidy.stats.maturity_plotting',
    'plot_maturity_by_condition': 'sctidy.stats.maturity_plotting',
    'plot_reference_workflow_flowchart': 'sctidy.plotting.flowchart',
    'plot_reference_similarity': 'sctidy.annotation.reference_similarity',
    'plot_subcluster_similarity': 'sctidy.workflows.subcluster_annotation',
    'run_pseudobulk_design_de': 'sctidy.stats.pseudobulk_design',
    'run_bulk_deseq2': 'sctidy.stats.bulk_deseq2',
    'run_bulk_limma': 'sctidy.stats.bulk_limma',
    'run_bulk_limma_design': 'sctidy.stats.bulk_limma',
    'run_bulk_limma_expression': 'sctidy.stats.bulk_limma',
    'session_history': 'sctidy.core.history',
    'clear_session_history': 'sctidy.core.history',
    'set_history_recording': 'sctidy.core.history',
}


class TopLevelExportTests(unittest.TestCase):
    def test_mainline_names_are_exported(self):
        for name in MAINLINE:
            self.assertIn(name, sctidy.__all__)
            self.assertTrue(callable(getattr(sctidy, name)), name)

    def test_export_is_the_module_attribute(self):
        for name, module_name in MAINLINE.items():
            module = importlib.import_module(module_name)
            self.assertIs(getattr(sctidy, name), getattr(module, name), name)

    def test_unknown_attribute_raises(self):
        with self.assertRaises(AttributeError):
            sctidy.not_a_function

    def test_submodule_import_still_works(self):
        module = importlib.import_module('sctidy.qc.filtering')
        self.assertIs(module.run_qc_report, sctidy.run_qc_report)

    def test_root_import_loads_no_scientific_stack(self):
        code = ("import sys, sctidy\n"
                "assert 'scanpy' not in sys.modules, 'scanpy loaded eagerly'\n"
                "assert 'anndata' not in sys.modules, 'anndata loaded eagerly'\n"
                "print(sctidy.__version__)")
        root = Path(__file__).resolve().parents[1]
        done = subprocess.run([sys.executable, '-B', '-c', code], cwd=root,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == '__main__':
    unittest.main()
