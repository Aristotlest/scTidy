"""AST inventory of the sctidy package modules; no scientific imports.

No arguments retains the historical module-keyed JSON stdout contract. Markdown
and the JSON manifest are generated from the same AST scan, never from imports.
"""
import argparse
import ast
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'sctidy'
PACKAGE_PREFIX = 'sctidy.'
R_ROOT_ENV = 'SCTIDY_R_SCRIPTS_DIR'

# Documentation mappings, NOT claims of numerical or full R parameter parity.
# Plot entries map each R plotting script to its native plotting module; remaining entries identify
# the related native module, with scientific differences called out below.
R_MODULES = {
    'add_enrichment_gene_symbols': ('stats.overrepresentation',),
    'add_ucell_score': ('pp.ucell_scoring',),
    'aggregate_seurat_pseudobulk': ('stats.sample_analysis',),
    'analyze_pyscenic_conditions': ('regulon.conditions',),
    'analyze_pyscenic_modules': ('regulon.specificity',),
    'analyze_pyscenic_pseudotime': ('regulon.pseudotime',),
    'annotate_pyscenic_regulons': ('regulon.annotation',),
    'annotate_clusters': ('annotation.manual_labels',),
    'as_expression_matrix': ('stats.bulk_limma',),
    'build_trajectory_input_from_seurat': ('trajectory.inputs',),
    'calculate_seurat_gene_score_correlation': ('stats.gene_score_correlation',),
    'compare_monocle2_groups': ('trajectory.monocle2_differential', 'trajectory.monocle2_beam', 'trajectory.monocle2_volcano_plotting'),
    'convert_gene_ids_to_symbol': ('core.gene_annotation_db',),
    'export_seurat_for_cellphonedb': ('communication.cellphonedb',),
    'find_10x_sample_paths': ('io.object_io',),
    'load_10x_samples': ('io.object_io',),
    'subtract_cells_from_sample_list': ('qc.sample_split',),
    'find_all_cluster_markers': ('annotation.markers',),
    'integrate_pyscenic_evidence': ('regulon.evidence',),
    'load_rdata': ('io.r_object_bridge', 'io.object_io'),
    'load_visium_spatial': ('io.object_io', 'io.spatial_io'),
    'load_scripts_to_env': (),
    'map_seurat_subcluster_annotations': ('annotation.label_transfer',),
    'plot_expression_violin': ('plotting.expression_violin',),
    'plot_monocle2_gene_trends': ('trajectory.monocle2_plotting',),
    'plot_preranked_gsea_gene': ('stats.gsea_plotting',),
    'plot_pyscenic_auc_ggplot': ('regulon.auc_plotting',),
    'plot_pyscenic_modules_ggplot': ('regulon.module_plotting',),
    'plot_pyscenic_sample_diagnostics': ('regulon.plotting',),
    'plot_cell_type_percentage': ('stats.composition_plotting',),
    'plot_cellchat_communication_dotplot': ('communication.cellchat_plotting',),
    'plot_clustree_overlay': ('clustering.clustree_plotting',),
    'plot_dotplot': ('plotting.dotplot',),
    'plot_spatial': ('spatial.spatial_plots',),
    'plot_umap': ('plotting.embedding_plotting',),
    'read_pyscenic_regulon_activity': ('regulon.regulon_io', 'annotation.aucell_thresholds', 'regulon.group_plotting'),
    'remove_ambient_rna_soupx': ('qc.ambient_rna', 'workflows.ambient_workflow'),
    'rerun_seurat_umap': ('workflows.samples_workflow', 'pp.snn_graph', 'pp.dimensionality'),
    'run_bulk_deseq2': ('stats.bulk_deseq2',),
    'run_bulk_limma': ('stats.bulk_limma',),
    'run_cellchat': ('communication.cellchat',),
    'run_gsva': ('stats.gsva_analysis',),
    'run_monocle_trajectory': ('trajectory.monocle2_trajectory', 'trajectory.monocle3_trajectory', 'trajectory.monocle_trajectory_plotting'),
    'run_overrepresentation_analysis': ('stats.overrepresentation',),
    'run_preranked_gsea': ('stats.preranked_gsea', 'stats.fgsea_gsea'),
    'run_rctd': ('spatial.deconvolution',),
    'run_seurat_clustering': ('workflows.samples_workflow', 'clustering.scanpy_clustering', 'pp.snn_graph'),
    'run_seurat_integration': ('workflows.samples_workflow', 'integration.harmony', 'pp.cell_cycle'),
    'run_seurat_label_transfer': ('annotation.anchor_transfer', 'annotation.label_prediction'),
    'run_qc_report': ('qc.metrics', 'qc.flags', 'qc.filtering', 'qc.plotting'),
    'run_seurat_subcluster_workflow': ('workflows.samples_workflow', 'clustering.subcluster'),
    'run_singler_annotation': ('annotation.singler',),
    'select_monocle2_composition_bins': ('trajectory.pseudotime_composition',),
    'run_spatial_sctransform': ('pp.sctransform',),
    'select_pyscenic_elastic_net': ('regulon.elastic_net',),
    'set_seurat_group_order': ('core.verbs',),
    'split_seurat_by_ident': ('qc.sample_split',),
    'write_pyscenic_loom': (),
}
# R files with nothing to port (see R_NOTES): R infrastructure, a Seurat->h5ad
# export bridge, the dropped loom writer and the dropped loom AUC reader. Listed
# modules stay linked for context.
NOT_APPLICABLE = {'load_scripts_to_env', 'export_seurat_for_cellphonedb', 'write_pyscenic_loom',
                  'read_pyscenic_regulon_activity'}
R_NOTES = {
    'run_singler_annotation': "sc_singler.run_singler reproduces SingleR 2.16.0 SingleR(test, ref, labels, de.method='classic', de.n, quantile, fine.tune, tune.thresh, prune, clusters) on dense log-expression; under the R oracle (tests/annotation/test_singler_r_oracle.py, 13 cases of fixed-seed synthetic data: default, de_n, no_fine_tune, character/factor clusters, ties, multi-round fine-tune, quantile 0/1, missing labels and gene order, de_n=0, single label, dgCMatrix sparse input), the marker count per label pair and the labels/pruned_labels/cluster names match exactly, dense scores and delta_next match bit for bit, and sparse input has absolute error ≤1e-13. Not ported: de.method 'wilcox'/'t', aggr.ref and restrict (features) raise an explicit NotImplementedError; no Seurat object or file is written; the plotting/saving steps of the R script are not combined into the function.",
    'load_visium_spatial': "object_io.load_samples(platform='visium') maps to R load_visium_spatial: each directory is read separately with read_visium (each keeps its own coordinates and images); the sample ID comes from the mapping name or the directory basename and must be unique, non-empty and free of colons; tissue_only maps to filter.matrix; add_qc_metrics calls sc_qc.add_qc_metrics to add pct_mt/pct_hb/pct_rb; sample_column stores the sample ID; it returns a {sample_id: AnnData} named list, with no merging and no normalization; matrix_file/load_images/image_resolution are explicit parameters instead of R's filename/assay. tests/io/test_spatial_io.py covers naming, QC, tissue_only and error branches; not compared value by value against real Space Ranger output, and not claimed to be equivalent to a Seurat object.",
    'compare_monocle2_groups': 'compare_monocle2_groups/compare_monocle2_states (new)/identify_monocle2_branch_genes/prepare_monocle2_branch_volcano/add_monocle2_custom_group compared against R (original script sourced unmodified, monocle 2.34.0/VGAM 1.1.14, with only an in-session igraph nei→.nei adaptation): 3 groups cases, 2 states cases and 2 branch cases with diff_test_helper epsilon=1e-12 meet p/q abs 2e-7+rel 1e-7 (observed ≤3.6e-12) and mean/FC rel 1e-12; strings/order/NA/logicals and FAIL→p=q=1 match; with the source default epsilon=0.1 the gap is only recorded (q ≤0.046, not value-equivalent); volcano layer data (3 cases), custom group (2 cases) and 31 error branches match; not reproduced: the cds_subset S4 object (replaced by subset_cell_ids), gene_short_name, verbose/multicore and ggrepel pixels.',
    'select_pyscenic_elastic_net': "sc_regulon_elastic_net.select_pyscenic_elastic_net(backend='glmnet') reproduces R cv.glmnet one-vs-rest (_glmnet_binomial path driver + clean-room _glmnet_irls IRLS-WLS solver; current reference glmnet 5.2 / R 4.6.2, used only as a black-box oracle; fixture values are byte-identical to the earlier glmnet 4.1.10 version; the ported R set.seed stream makes sample fold IDs match exactly; lambda relative error ≤1.6e-15; selection/direction/frequency match); the default backend='sklearn' is a saga approximation and is not equivalent.",
    'run_seurat_subcluster_workflow': "sc_workflow.rerun_subclustering takes the selected cells as a new object and reuses run_samples_integration/run_samples_clustering (routes follow the workflow profile; Harmony across batch_column when the selection has more than one batch) instead of the fixed R choices (no regression, dims 1:20, resolutions 0.1-0.5); on the Seurat route its HVG statistics on a one-sample subset were compared against Seurat 5.4.0 FindVariableFeatures(vst) (statistics relative error ≤5e-14, same top-200 set, near-ties may swap order); sc_subcluster.find_subclusters(route='seurat') equals find_clusters(route='seurat') on the induced SNN subgraph (FindSubCluster semantics); the other steps are mapped by documentation only.",
    'run_overrepresentation_analysis': 'overrepresentation.run_overrepresentation_analysis reproduces clusterProfiler 4.22 enrichGO/enrichKEGG (enrichit 0.2.7 ora_gson + get_enriched: the Count>0 family, row-wise q filtering, oddsRatio/SetSize/DESize/UniverseSize); compared on 10 synthetic fixtures (R 4.6.2, OrgDb 3.24.6, GO.db 3.24.0, GOSemSim 2.40; p/p.adjust/qvalue rtol 1e-10, strings and order match); KEGG uses a frozen download and category uses a frozen 4.14.6 table; no claim of agreement with live databases.',
    'annotate_pyscenic_regulons': "sc_regulon_annotation.annotate_pyscenic_regulons_go_kegg reproduces R enrichGO(keyType SYMBOL/ENSEMBL/ENTREZID, readable)/bitr+enrichKEGG, top_n and the summary pivot (clusterProfiler 4.22/enrichit 0.2.7: non-ENTREZID keys are first mapped to Entrez; when all keys map, it uses Entrez recursion + setReadable; when some keys are unmapped, it uses the hybrid key space); GO uses OrgDb 3.24.6/GO.db 3.24.0 snapshots and key tables of the same versions; in 6 R oracle sets (including the frozen KEGG download and the ENSEMBL hybrid), strings, warnings and the whole full_results table match, numeric rtol 1e-10; @result is not filtered by cutoff (the default reproduces R; apply_cutoffs=True filters as get_enriched does); KEGG is live REST, and a download failure raises an error instead of R's silent NULL; annotate_pyscenic_regulons keeps local ORA with explicit gene_sets/background.",
    'add_enrichment_gene_symbols': 'Standalone offline post-processing of ENTREZID results; supports tuple/list and slash-separated strings; unmapped IDs keep the original ID with a warning; statistical inference is not changed; with the same-version OrgDb 3.24.6 snapshot, the SYMBOL column matches the hsa/mmu R oracle exactly (including empty strings, whitespace, NA and unmapped IDs).',
    'as_expression_matrix': 'bulk_limma.as_expression_matrix reproduces the R input checks and log2(x+1) and returns a genes x samples float DataFrame; gene_column is 0-based (1-based in R); float/logical gene IDs are rejected instead of relying on as.character; against the R oracle (original script sourced) the relative error is ≤4e-16.',
    'convert_gene_ids_to_symbol': 'gene_annotation_db.convert_gene_ids_to_symbol is a single entry point: a DataFrame (bulk) returns {bulk_data, mapping}; for AnnData/sctidy_object it renames the feature axis and returns the same type (raw kept separately, explicit uns reference policy); boundaries are in GENE_ID_RENAMING.md; the DataFrame path, with the same-version OrgDb 3.24.6 snapshot, is compared against R convert_gene_ids_to_symbol in 7 cases (auto/SYMBOL/ENTREZID/ENSEMBL, hsa/mmu, including ambiguous/unmapped/unrecognized, version suffixes, and matching duplicate_symbol and collision errors); renaming a Seurat object is not covered by the oracle.',
    'write_pyscenic_loom': 'Not applicable: scTidy storage is unified on h5ad and loom has been dropped entirely; the former sc_regulon_loom.write_pyscenic_loom was removed and has no replacement writer. pySCENIC GRN/AUCell use DataFrames directly in process (sc_regulon_inference.run_pyscenic_grn/run_pyscenic_aucell).',
    'export_seurat_for_cellphonedb': 'Not applicable (not a gap): the R script is a Seurat→h5ad R→Python bridge exporter; scTidy runs CellPhoneDB directly in process from AnnData (sc_cellphonedb.run_cellphonedb_statistical), so no export step is needed.',
    'analyze_pyscenic_pseudotime': 'The R counterpart is sc_regulon_pseudotime.analyze_pyscenic_pseudotime_r: compared against the original R script with 4 parameter sets (tests/regulon/test_regulon_pseudotime_r_oracle.py: cell-level Spearman rho/p, global BH FDR, dynamic, support, exclusion reasons, adaptive-bin summaries/per-sample profiles, trajectory HC module/row order; rho/FDR/profile rtol 1e-10, p rtol 1e-8). In the same module, analyze_pyscenic_pseudotime/summarize_pyscenic_pseudotime are a Python-only sample-coverage design, not an R port; the native interface uses an exact barcode strategy.',
    'select_monocle2_composition_bins': 'sc_pseudotime_composition.select_pseudotime_composition_bins compared against R (sys.source run_monocle_trajectory.R) in 3 cases (merged grid, unmerged, default grid; tied pseudotime, excluding NA/empty types/NaN): the selected state, k/m, number of segments, score (relative 1e-10), candidate table, and bin/composition/cell_groups/sample_support match; proportion relative error ≤1e-15.',
    'annotate_clusters': 'sc_annotation.annotate_clusters compared against the original R script: character/factor clusters × 4 mapping kinds (original/fixed unmatched/unassigned keys) and integer/float cluster labels match exactly (including NA and empty strings).',
    'map_seurat_subcluster_annotations': 'sc_annotation_transfer.transfer_cell_labels(output_column, fallback_column, source_only="ignore") maps to the R mapping: overlap, ignoring cells found only in the subset, fallback when there is no overlap, and the error for NA subset labels match R; empty-string subset labels (missing_labels="error") raise an error as in R, and whitespace strings are kept (compared with the R oracle).',
    'add_ucell_score': 'ucell_scoring.add_ucell_score is based on vendored pyUCell 0.8.0, patched to follow R UCell 2.18.0 (reference environment; the ranking/scoring code is the same as 2.15.0) (zero-value tie blocks are counted when their frankv rank is ≤max_rank; float64 scores); compared against R add_ucell_score.R in 3 cases (max_rank 50/120/300, impute/skip, w_neg 1/0.5, including +/- and missing genes) with relative error ≤1e-12; assay/BiocParallel/force_gc are not implemented.',
    'run_gsva': 'gsva_analysis.run_gsva (GSEApy 1.3.2 Rust) together with bulk_limma.as_expression_matrix is compared against R run_gsva.R (GSVA 3.0.0 gsvaParam) for Gaussian (log_transform TRUE/FALSE) and Poisson: absolute error ≤1e-12, and the same sets after size filtering; constant rows (including all-zero rows) are dropped with a warning, as in R; compare_gsva_groups reproduces compare_gsva_scores (~0+group, makeContrasts, eBayes, topTable sort.by=B including tie order; pooled variance across groups, single-sample groups, weighted contrasts), with logFC/AveExpr/t/P/adj.P/B rtol 1e-10 against R and matching row order/Direction/Significant; duplicate_genes="first" reproduces R by keeping the first row with a warning (default "error"); reversing the input row order makes GSEApy tied ranks equal to R colRanks(ties.method="last"), for exact ties produced by Gaussian kernel saturation (≤1e-12). Boundaries: near-ties from the Poisson kernel (last-digit differences) cannot match bit for bit; Python excludes sets that cover all background genes (GSEApy); group names must be ASCII identifiers.',
    'calculate_seurat_gene_score_correlation': 'gene_score_correlation.calculate_gene_score_correlation compared against the original R script (UCell 2.18.0) for spearman/pearson: cell scores, cell-level and sample-level correlation/r²/p, and sample_scores row order and means match; sample means use the R mean() algorithm to keep exact ties.',
    'build_trajectory_input_from_seurat': "sc_trajectory_input.prepare_trajectory_input(rng='r') ports the R set.seed/sample.int stream, factor level order, the per-sample seed seed+i and the single-sample fallback; compared against the original R script in 5 cases (global, fraction + numeric labels, balanced per sample, single-sample fallback, unused factor levels), the selected cells and kept genes match exactly; the default rng='numpy' is not equivalent; strings are sorted by code point (same as the R C locale).",
    'split_seurat_by_ident': 'sc_sample_split.split_by_ident reproduces the run_qc=FALSE/TRUE combinations (split→rename_cells_to_barcode→add_qc_metrics→[filter_qc per-sample MAD filtering]→sample→trim metadata); rename_cells_to_barcode/remove_cell_prefix map to the R helper functions; against the R oracle, sample order, cell names, columns and QC percentages match (rtol 1e-14), and under three run_qc=TRUE parameter sets the cells kept per sample match exactly; the preview printing/plotting/saving in the R report are not combined into the function; the pct denominator uses the actual counts total (Seurat uses the stored nCount); in R, the explicit prefix mode goes out of bounds with multiple cells, and Python implements the documented intent.',
    'run_qc_report': "sc_qc_filter.preview_qc_mad/filter_qc_mad/run_qc_report (new) reproduce R preview/filter/report; the MAD engine is filter_qc (scuttle isOutlier: median ± nmads×(1.4826×median(abs(x−median))), strictly outside the bounds, log10(x+1) uses C log10, multiplication order as in R, missing values removed, all-missing batches removed instead of raising an error); against the R oracle (tests/qc/test_seurat_qc_report_r_oracle.py, original script sourced, scuttle 1.16.0/Seurat 5.4.0/ggplot2 4.0.1), 4 filter sets, 3 preview sets (printed %.3g text + full-precision thresholds) and 4 report sets match exactly in qc_table/outlier_cells/kept cells/metric and batch summaries (factor level order, character C order)/params, floating-point rtol 1e-10; values exactly on a threshold are kept and values 1 ulp beyond it are removed; scatter/violin/density plot data and the facet layout (PANEL/ROW/COL) match (pivot row order is metric-major, not R's cell-major; the drawing is the same); pixels/KDE/jitter are not compared; 18 R error branches raise errors as well. R defect: removed_fraction in summary_table is always 1/total (inside the tibble, length(outlier_cells) refers to the column just created); Python outputs outlier/total; not implemented: verbose printing, output_directory/prefix/save_* file output, Inf in non-log columns (rejected), duplicate log_columns (rejected); the R script does not compute mt/ribo percentages (add_qc_metrics does this, see split_seurat_by_ident).",
    'run_bulk_limma': 'The TPM path run_bulk_limma_expression (via run_bulk_limma_design) and the counts path run_bulk_limma (single raw-counts entry point; two groups give a single contrast) compared against the original R script (3 multi-contrast sets including weighted averages; TPM statistics, B, FoldChange, DEGs and counts filterByExpr→TMM→voom statistics rtol 1e-10); the voom span default has been fixed (R span=0.5, adaptive.span=FALSE); the counts table keeps all genes (filtered genes are NA); B/FoldChange/DEGs have been added (log2_fc_cutoff/p_value_cutoff/p_value_column; for filtered genes these three columns are NA and are not marked nonsig; the R oracle compares both multi-contrast and two-group use of the counts entry point); the volcano plot reproduces R (p floor double.xmin; for a simple ±1 contrast the title is "A vs B" and the legend "A-high", otherwise the contrast text/Positive/Negative contrast; legend counts, subtitle and the gene sets labeled by label_log2_fc_up/down match R; label positions are not compared because adjustText≠ggrepel); group names must be Python identifiers.',
    'analyze_pyscenic_conditions': "sc_regulon_conditions.analyze_pyscenic_conditions compared against the original R script (after source analyze_pyscenic_modules.R, unmodified) in 3 sets (default; min_cells=3 + module table + factor grouping; samples missing from the design + reversed levels + threshold 2; including NA AUC, all-zero regulons, rare groups, shuffled cells/design rows): sample_df/response_df/module_summary row order, strings, integers, logicals and NA positions match, floating-point rtol 1e-10, diagnostics/settings keys and coverage tables match, and 11 stop() branches raise errors as well; the native interface uses an exact barcode strategy; R's barcode intersection and removal of cells with missing annotation are not reproduced and scTidy does not offer them (it raises an error); the hc_eligible column is named hc_tree_eligible.",
    'integrate_pyscenic_evidence': 'sc_regulon_evidence.integrate_pyscenic_evidence compared against the original R script (after source analyze_pyscenic_modules.R and analyze_pyscenic_pseudotime.R, unmodified): the same synthetic data runs through R and through the native modules→select_pyscenic_candidates→analyze_pyscenic_pseudotime_r→integrate chain in 6 sets (default; no pseudotime; hc_min_gap=0.004 + three require=FALSE + unique_highest/min_rss candidates + a group with no valid pseudotime; legacy celltype column + negative gap threshold; cell mode without a sample column; State as the sample column, with single-sample groups removed by min_consistency/min_comparable_samples=2); in addition, perturbed R tables (cell mode; NA eligible/module/gap/candidate/dynamic, Inf rho) are fed to both sides, and 15 R error branches raise errors as well: integrated_df row order/keys/logicals including NA positions/integers/strings/appended column names and order, tier subset row order and settings match exactly, floating-point rtol 1e-10. The native input is a single select_pyscenic_candidates table (the hc_eligible column is named hc_tree_eligible; hc_candidate=hc_difference_candidate corresponds to candidate_exploratory); hc_selection_rank is added following the R definition; column-name clashes, non-string keys, non-boolean flags and similar cases raise errors instead of being coerced.',
    'analyze_pyscenic_modules': "sc_regulon_specificity.analyze_pyscenic_modules returns R's 8 list elements (df, group_mean_matrix, group_z_matrix, modules, module_summary, diagnostics, settings, sample_summary; matrices, modules with dominant groups and ties, module_summary, sample_summary, settings and diagnostic counts compared against the R script in 3 cell/sample cases); its df (leaf_order='input') compared against the original R script (cell/sample mode, k=2/3/4, 11 dist×hclust method sets including ties from all-zero distances): mean/rest/delta/RSS/nearest gap/eligible-row z rtol 1e-10; rss_rank/module/row_order/eligibility/consistency match exactly; the default leaf_order='lexical' is invariant to column permutation (its leaf order differs from R); z for ineligible regulons is NaN (in R it is the centered value with sd:=1); dist/hclust/cutree are ports of R stats (_r_hclust, matching the R oracle for 48 method sets); select_pyscenic_candidates is compared against the original R function (tests/regulon/test_regulon_select_r_oracle.py: cell/sample mode pipelines, min_consistency NULL/given, min_comparable_samples 1/2/3, each threshold and group_specificity, equal values tied in regulon C order; hand-built tables cover threshold boundaries and NA; errors for min_consistency without sample information and for parameter validation): candidate_exploratory=hc_candidate, candidate_rank=hc_selection_rank (including NA), candidate row order and settings (attrs['candidate_selection']) match exactly, gap rtol 1e-10; sample support is required only when min_consistency is given; hc_main_eligible and candidate_main are Python extensions.",
    'plot_cellchat_communication_dotplot': 'sc_cellchat_plotting.plot_cellchat_communication_dotplot maps to the long-table dot plot of the original R script (sourced unmodified): it checks column names, drops rows with missing prob/pval with a warning, sorts by source/target to build an ordered "source → target" factor, floors -log10(p) at .Machine$double.xmin and caps it at max_neg_log10_p, uses the median of the plotted probabilities when color_midpoint is NULL, and aligns with scale_size_area(max_size=6), scale_fill_gradient2 and theme_bw; tests/communication/test_cellchat_dotplot.py checks row order, values, the color-scale midpoint and error branches; not compared layer by layer against the R plot object, and no claim of pixel equivalence (shape=21 is approximated by shape="o" + black edge).',
    'load_rdata': 'A restricted bridge for importing R objects; it does not load an arbitrary R workspace.',
    'load_scripts_to_env': 'Not applicable: batch-loading scripts into an environment with R sys.source is R session infrastructure; Python uses package imports (import modules after pip install -e .); not ported, to avoid running code from arbitrary directories.',
    'run_seurat_label_transfer': 'sc_anchor_transfer provides exact-mode LogNormalize pcaproject/rpca/cca anchors and metadata writing; under the R oracle (RANN, exact SVD), anchors and predictions match; jpca, and cca with the default weight, raise errors as in Seurat 5.4.0, and cca needs weight_reduction=cca; the R defaults irlba/Annoy are used only for diagnostics; SCT/lsiproject are not implemented; sc_label_prediction is a separate PCA/kNN baseline.',
    'run_cellchat': 'sc_cellchat is a native implementation ported from CellChat 2.2.0 (623f48f) and validated with CellChat 2.2.0.9001 (75253cd) in an R 4.6.2 environment: database subsetting and over-expressed gene/interaction selection are compared against frozen R CellChat exports (tests/communication/test_sc_cellchat_db_selection.py); triMean/truncatedMean group means, communication probabilities, filterCommunication, pathway summaries and aggregateNet are compared against a live R oracle (tests/communication/test_sc_cellchat_r_oracle.py, rtol 1e-12, count exact); permutation p-values match R exactly when the R permutation matrix is injected; the production path uses NumPy RNG and does not reproduce the R RNG bit for bit; differences from R are within pre-declared binomial bounds, and significance calls agree; the spatial branch is not ported; no claim of full CellChat equivalence.',
    'run_rctd': 'spatial_deconvolution native RCTD: full/doublet/multi modes compared against frozen spacexr 2.2.1 output (weights atol 0.0006–0.0008, likelihood atol 3e-12, doublet/multi classification matches); these are synthetic fixtures; no claim of full spacexr/RCTD equivalence. `run_rctd_list` maps to R `run_rctd_list`: each slice is fitted separately, with a shared reference and the intersection of genes common to all slices (when `genes` is given, the intersection follows its order); per-slice results match exactly a single `run_rctd` call with the same gene set and the same seed (tests/spatial/test_spatial_rctd_list.py compares each weight/fit, including slice naming, shared genes and error branches).',
    'run_preranked_gsea': 'preranked_gsea is the GSEApy permutation method (not equivalent to fgsea); fgsea_gsea.fgsea_multilevel reproduces fgsea 1.40 fgseaMultilevel (prepareStats integer scaling, R/C++ RNG, convex-hull cumulative ES, EsRuler multilevel sampling with exact score_t comparison and hash-based ties); on 4 R 4.6.2 fixture sets, full calls and the C++ kernel agree on ES/NES/leading edge, with p/log2err relative error <1e-10; run_fgsea_gsea reproduces clusterProfiler 4.22 GSEA() (enrichit 0.2.7 gsea_gson multilevel method: std::mt19937 + libstdc++ distributions, movesScale 2, libstdc++ std::sort level ordering; qvalue 2.46 reproduced by _qvalue); on R 4.6.2 fixtures, 6 C++ kernel sets and 7 full GSEA() table sets agree in string columns and warnings, with numeric relative error <1e-10. Fetching KEGG/GO gene sets and bitr mapping are not part of this function.',
    'read_pyscenic_regulon_activity': 'Not applicable: loom input has been dropped entirely; the former sc_regulon_io.read_pyscenic_regulon_activity (reading pySCENIC aucell.loom with h5py) was removed and has no replacement reader. Use sc_regulon_inference.run_pyscenic_aucell to compute AUC natively, or pass a cells x regulons AUC DataFrame directly (for example an external pySCENIC CSV read with pandas). The same R file still has parts with counterparts: AUCell_exploreThresholds with method="binary" is reproduced by sc_aucell_thresholds.explore_aucell_thresholds (AUCell 1.28 + mixtools 2.0: ks.test, hist, density, normalmixEM k=2/3 and the R RNG stream; after set.seed, 3 fixture sets match in the selected method/threshold/candidate table, and the final RNG position matches; the threshold is NA for all-zero regulons), and sc_regulon_io.binarize_pyscenic_activity binarizes with strict >; plot_pyscenic_auc_by_group maps to sc_regulon_group_plotting.prepare_pyscenic_auc_by_group/plot_pyscenic_auc_by_group.',
    'find_all_cluster_markers': 'sc_markers.find_all_cluster_markers runs the whole script in one call and returns its 11 list elements (R legacy aliases topNum_markers/top_markers4plot/dot_/hm_ and plot sizes omitted; dot_plot is prepare_dotplot data, heatmap is the DoHeatmap genes x cells input, not rendered figures); compared against the unchanged R function on a Seurat 6.0.1 object in 3 cases (score markers + sample consistency + robust markers; downsampling, QC/Ensembl names kept, one sample; facet_column with an existing scale.data) in tests/annotation/test_find_all_cluster_markers_r_oracle.py: all marker tables, scoreMarkers tables, consistency and statuses match in rows and order (rtol 1e-12), DotPlot data and the clipped DoHeatmap matrix match (rtol 1e-10). Its parts: sc_markers.find_all_markers reproduces Seurat 6.0.1 FindAllMarkers (test="wilcox" uses presto 1.1.0; test="t"/"LR" reproduce DiffTTest/LRDETest, compared against a live Seurat 6.0.1 oracle in 5 cases: genes/clusters/order match, p relative error ≤2.6e-12): R round(,3) pct, all-group avg_log2_fc, min.pct/min.diff.pct/logfc prefiltering, set.seed+sample downsampling, presto Wilcoxon, Bonferroni (over all features) and return.thresh; in 4 fixture cases the row set and order match; the script\'s post-filtering and marker_score are reproduced by sc_markers.filter_all_markers (excluding ENSG and MT-/RPL/RPS/HSP/MALAT1, strict inequality thresholds, marker_score=avg_log2_fc*(pct.1-pct.2)*pct.1, sorted by score in descending order within each cluster, top_n maps to slice_max; the R post-filtering block was compared only on synthetic tables, with matching row set and order; no Seurat object or real data was used); find_all_markers(route="scanpy") is the scanpy route (Scanpy Wilcoxon, not a Seurat reproduction); scran::scoreMarkers in compute_score_markers is reproduced by sc_markers.score_markers (scran 1.34 default parameters: Cohen d/AUC/logFC.detected pairwise effects, symmetric flipping, mean/min/median/max/rank and self/other statistics; in 2 cases, 7 rank sets match exactly, relative error <1e-13; no block/pairings/lfc); FindConservedMarkers is reproduced by sc_markers.find_conserved_markers (reimplementation of the metap 1.14 minimump formula; 6 oracle cases match, relative error ≤1.5e-12).',
    'run_seurat_clustering': "sc_workflow.run_samples_clustering(route='seurat') combines build_neighbors(route='seurat')/find_clusters(route='seurat')/run_seurat_umap with fixed parameters to map the whole R function (no end-to-end R comparison); dimensionality.build_neighbors/find_clusters with method='seurat' (implemented in sc_snn_clustering) reproduce FindNeighbors SNN (exact kNN, matching nn.method='rann'; the default annoy is approximate) and FindClusters algorithm 1-3 (exact ModularityOptimizer port + GroupSingletons; labels match Seurat 5.4.0 fixtures); run_samples_clustering(route='scanpy') is the scanpy/Leiden workflow (private sc_clustering._run_clustering); sc_snn_clustering.run_seurat_umap uses Seurat RunUMAP parameters and defaults (computed with umap-learn; coordinates are not bit-identical to uwot; neighborhood preservation is comparable to Seurat's variation across seeds).",
    'plot_umap': "sc_embedding_plotting.prepare_umap/plot_umap compared against the original R script (sourced unmodified, Seurat 5.4.0/ggplot2 4.0.1, LC_ALL=C) in 13 cases (tests/plotting/test_seurat_umap_dotplot_r_oracle.py: default categorical; Chinese categorical labels + named palette; filter_unassigned + partial named palette; split + unnamed palette; split_levels + axis_labels=FALSE; facet_column; facet_column panels with non-overlapping Dim_2 ranges; reduction='spatial'; continuous gene/metadata values + split/facet; expression_range + expression_colors + order=FALSE; multi-feature patchwork with facet): in ggplot_build, the plotted cells and their order, x/y, colors (hex exact), size/alpha, median-label and count-label layers, PANEL layout, legend levels/limits, and axis/legend titles match, floating-point rtol 1e-10; 6 error branches raise errors as well. Intentional deviation from R (2026-11-22; test_documented_umap_deviations asserts the R value, the Python value and the reason for each item): with multiple features + facet_column, R recursively drops facet_column and orders panels by first appearance, while Python keeps facet_column and orders panels by the facet column levels (non-categorical columns follow the same first-appearance rule as a single feature). The count label draws one multi-line text block in each facet panel (one line per category, in category level order), at x = whole-plot max(Dim_1)-count_position, y = whole-plot max(Dim_2), consistent with the current R script. stringr::str_sort(numeric=TRUE) is reproduced exactly and compared with R for printable ASCII and CJK Unified Ideographs (basic block + Extension A, using the radical-stroke order table _icu_han_order.py generated from R); other characters (full-width, accented Latin, Greek, etc.) fall back to code-point order with a single warning, and their order may differ from R; cells with non-finite coordinates or values are not drawn, with a warning that gives the number removed; final ggrepel positions, theme font sizes and pixels are not compared; with multiple features and source=None each panel resolves its own source (a feature on the resolved expression feature axis is a gene, otherwise a numeric non-boolean real obs column), while an explicit source applies to all panels; assay/layer selection and the colors alias are not implemented.",
    'plot_dotplot': "sc_dotplot.prepare_dotplot/plot_dotplot compared against the original R script + Seurat 5.4.0 DotPlot (ggplot2 4.0.1, LC_ALL=C) in 8 cases (tests/plotting/test_seurat_umap_dotplot_r_oracle.py: flat + additional + missing genes + constant genes + sort; scale_min=-1 (R col.min) + group_order filtering + no sorting; named panels + '' panel; facet_column flat/panels/group_order; single group without scaling): avg.exp/pct.exp/avg.exp.scaled/feature.groups, point x/y/size/color (hex exact), panel layout and per-panel axis labels, size/colour limits and legend titles match, floating-point rtol 1e-10; 4 error branches raise errors as well. R mean/scale arithmetic (long double) is reproduced; dot.min/scale.min/scale.max are not exposed by the R wrapper; assay switching is not supported (explicit source).",
    'run_seurat_integration': "sc_workflow.run_samples_integration combines (doublet removal is the separate remove_doublets_scdblfinder) existing steps with fixed parameters to map the whole R function (no end-to-end R comparison); for the related native integration modules, Seurat numeric equivalence cannot be inferred from their names; CellCycleScoring/AddModuleScore are reproduced by sc_cell_cycle (R RNG port, values match Seurat 5.4.0 fixtures), and ScaleData by scanpy_workflow.scale_data(route='seurat', vars_to_regress=...); this script uses only HarmonyIntegration; the same-named sc_seurat_integration.run_seurat_integration is an exact-mode port of Seurat 6.0.1 IntegrateLayers CCA/RPCA and does not correspond to this script.",
    'plot_cell_type_percentage': 'sc_composition_plotting.prepare_cell_type_percentage/plot_cell_type_percentage compared against the original R script (sourced unmodified, Seurat 5.4.0/ggplot2 4.0.1, LC_ALL=C) in 10 cases (tests/stats/test_cell_type_percentage_r_oracle.py: default; group/cell_type order + bar_width + legend position + title; partial named palette; unnamed palette + no values shown; no border lines; whitespace-string labels; single group; factor/character facet; facet with a single group): p$data and ggplot_build bars (x/xmin/xmax/ymin/ymax/fill/colour), border segments, value labels, PANEL layout, fill legend (breaks/title/colors/reversal), y ticks/labels/range, per-panel x labels, title and legend position match, floating-point rtol 1e-10; 14 error branches raise errors as well. The default palette is scales::hue_pal; a named palette overrides only part of it and warns about unmatched names; unobserved order names are ignored (as in R). R defect: long-double cumsum can make the top of a 100% stack 100.00000000000001, and limits=c(0,100) then deletes that segment; Python squishes it to 100 and keeps it; pixels are not compared.',
    'plot_clustree_overlay': 'sc_clustree_plotting.prepare_clustree_overlay/plot_clustree_overlay compared against the original R script (sourced unmodified, clustree 0.5.1/Seurat 5.4.0/ggplot2 4.0.1, LC_ALL=C) in 6 cases (tests/clustering/test_clustree_overlay_r_oracle.py: default; all display parameters + dims; numeric columns + exponent suffix; mixed integer/character columns padded by format(); prop_filter exactly tied; no kept edges): ggplot_build layer x/y/xend/yend/colour/fill/size/alpha/shape/stroke/linewidth/label, geoms and arrows, scale limits, labels, coord/ratio, panel ranges and reset theme elements match, floating-point rtol 1e-10; clusters are sorted as in R sort(unique(as.matrix())) (numerically if all values are numeric, otherwise by code point); node names r<res>C<cluster> reproduce R as.character number formatting; edges follow expand.grid order and use strict > prop_filter; 18 error branches raise errors as well. An R defect (clustree relabels the from-resolution levels of edges by position, so when a lower resolution has no kept edges the edge colors are shifted) is not reproduced; Python colors edges by their true source resolution. ggrepel label positions and pixels are not compared; components start at 0 (R dims start at 1).',
    'plot_spatial': "sc_spatial_plotting.prepare_spatial/plot_spatial compared against the original R script (sourced unmodified, Seurat 5.4.0/ggplot2 4.0.1, LC_ALL=C) in 28 cases (tests/spatial/test_seurat_spatial_r_oracle.py: 13 cases on the metadata-coordinate branch without images (missing/blank categories, factors, named/unnamed palettes, gene/score, order, expression_range + custom gradient, multi-feature ncol, facet/split with NA); 15 cases on the native Seurat image branch (synthetic VisiumV2 lowres/hires, pt.size.factor, constant features, split, multiple features)): for each patchwork subplot, ggplot_build x/y/colour/fill/alpha/PANEL, scale limits and mapped colors, titles/legend titles, facet layout and labels, coord ratio, y reversal, panel ranges, legend position, blank theme elements, and on the native branch the spot npc size, crop, image size and viewport match; strings/order/NA/colors are exact, floating-point rtol 1e-10; R set.seed/sample subsampling, SpatialColors, viridis, hue and wrap_dims are compared directly; 14 error branches raise errors as well. The native branch is entered through the new parameter visium= (a single AnnData Visium library); options that R silently ignores or draws incorrectly (point_size/point_alpha/expression_range/expression_colors/order, facet_column causing crop=FALSE, the title landing on an undrawn patchwork filler when split_by is used, ''/NA character categories drawn as levels) raise errors instead of being reproduced. Not covered: scattermore rendering (Python takes the geom_point branch), non-Visium images, multiple images, pixels.",
    'plot_expression_violin': 'expression_violin.plot_expression_violin (and prepare_*/test_seurat_violin_comparisons/plot_*) compared against the original R script (sourced unmodified, Seurat 5.4.0/ggplot2 4.0.1, LC_ALL=C) in 13 cases (tests/plotting/test_expression_violin_r_oracle.py: 5 Seurat cases including Chinese/blank groups, single-cell groups, tied and constant genes, metadata features, named/unnamed palettes, multi-feature patchwork; 3 faceted Seurat cases; 3 bulk cases including log, alias, missing/constant/too-few-sample genes, matrix input; 2 faceted bulk cases): in ggplot_build, violins (density/scaled/violinwidth and the ggplot2 4.0 quantile rows, native port of StatYdensity nrd0+FFT), box five-number summaries/notch/outliers, median points, comparison brackets and p-value text, PANEL layout and facet strip labels, per-panel x labels and y ranges, fill mapping, title/axis titles/caption, legend position and the stats table match column by column (p/BH rtol 1e-10, labels exact: bulk format.pval, Seurat/faceted signif(.,3)), floating-point rtol 1e-10 (FFT densities also have an absolute floor of 1e-12×the group maximum); 18 error branches raise errors as well; the jitter layer is not compared (R RNG). The bulk log_transform default TRUE matches R (since 2026-11-22; input should be on a linear scale such as TPM, and already-logged data needs an explicit False; cells ignore this parameter, as in R); the default comparison cases do not pass this parameter. Kept differences: Seurat multi-feature returns a combination of per-feature plots (not a single faceted ggplot); Python needs an explicit source (R FetchData uses the default assay). Not covered: missing-package errors, the y-range fallback when all Seurat features are constant, the error for no valid observations; pixels are not compared.',
    'plot_pyscenic_auc_ggplot': 'sc_regulon_auc_plotting.prepare_pyscenic_auc/plot_pyscenic_auc_ggplot compared against the original R script (sourced unmodified, Seurat 5.4.0/ggplot2 4.0.1, LC_ALL=C) in 26 cases (tests/regulon/test_pyscenic_plots_r_oracle.py: df, geom_raster layer data, facets, per-panel labels, fill limits/breaks/labels/colors, warning/error text): _r_hclust for all dist×hclust methods, R rowMeans/sd in long double (SD=0 for constant rows), hcl.pals palettes and col2rgb color parsing, Lab gradient values=c(0,.5,1); wrong parameter names in R error messages (seurat_obj/scale_row/pyscenic_res, L119/148/194/202) are not copied; Python extensions: auc_raw column, facet_value column name, NA allowed when there is no clustering; pixels are not compared.',
    'plot_pyscenic_modules_ggplot': 'sc_regulon_module_plotting.prepare_pyscenic_modules_heatmap + plot_pyscenic_modules_ggplot compared against the original R script (sourced unmodified, ggplot2 4.0.1, LC_ALL=C) in 16 cases (tests/regulon/test_pyscenic_plots_r_oracle.py: drawn df=prepare(...).loc[selected], tile layer data, row/column levels, column clustering with _r_hclust for all methods (undrawn groups placed last), HCL/vector palettes and Lab gradient, warning/error text); native column names mean_auc/mean_auc_z/... correspond to R hc_*; the two-step API is kept; pixels and rotated-label alignment are not compared.',
    'plot_pyscenic_sample_diagnostics': 'sc_regulon_plotting.plot_pyscenic_sample_diagnostics (input: summarize_pyscenic_auc(level=\'sample\', min_cells_per_sample_group=1)) compared against the original R script (sourced unmodified, Seurat 5.4.0/ggplot2 4.0.1, LC_ALL=C) in 4 cases (tests/regulon/test_pyscenic_plots_r_oracle.py: p$data row order/means, hline/point layer data, facet layout, sample axis and legend sorted in C locale order, hue_pal colors and pch 16/17/15/3/7/8 shapes, title/subtitle); group combinations with no valid cells are not drawn; R still writes the "dashed line" subtitle when show_mean_line=FALSE (L304; an R defect, not copied); the pch 7 glyph and text placement are rendering boundaries.',
    'plot_preranked_gsea_gene': "gsea_plotting.prepare_preranked_gsea_curve + plot_preranked_gsea_gene compared against the original R script (sourced unmodified, enrichplot 1.26.6/clusterProfiler 4.14.6/DOSE 4.0.1/org.Hs/Mm.eg.db 3.20.0/ggplot2 4.0.1/patchwork 1.3.2, LC_ALL=C) in 12 cases (tests/test_gsea_gene_trends_r_oracle.py: real clusterProfiler::GSEA gseaResult (ENTREZID) + format edge cases from edited results; members/non-members, rank 1/N, one SYMBOL mapping to two ranked ENTREZIDs (HBD), symbols outside OrgDb, unranked symbols, exponent 0.5, mmu): each of the three gseaplot2 panels checked with ggplot_build (running ES line x/y (last point resolved to 0, with an absolute floor of 1e-12×max(abs(ES))), color #2a78d6, NES/FDR/p label text and style, hits linerange, enrichplot findInterval rank color band (Brewer Blues/Reds), ranked metric segments, red dashed marker and text, title/axis titles, panel ranges (including the c(.05,.25) y expansion)), the gene_marker table (gene_symbol/entrez_id/rank/statistic/in_pathway) and three R warnings match exactly, floating-point rtol 1e-10; 5 error branches raise errors as well. SYMBOL→ENTREZID uses a caller-supplied symbol_map (the oracle passes R mapIds results) or a built-in offline snapshot (newer than 3.20.0; test symbols agree; other OrgDb versions may differ), with no R runtime dependency. Returns a three-panel plotnine Stack (since 2026-11-22); boundaries: patchwork heights c(1.5,.5,1), clip='off', margins and fractional hjust/vjust (alignment uses left/center/right/top) are not reproduced; no R defect found; pixels are not compared.",
    'plot_monocle2_gene_trends': 'monocle2_plotting.plot_monocle2_gene_trends compared against the original R script (sourced unmodified, monocle 2.34.0/ggplot2 4.0.1/ggnewscale 0.5.2/mgcv 1.9-4, LC_ALL=C, newCellDataSet synthetic data) in 9 cases (tests/test_gsea_gene_trends_r_oracle.py: overall/by_state × loess/gam, named/unnamed custom palettes, free_y_scale=FALSE, no outline, duplicated gene_ids, single-State warning, missing-gene warning, non-finite pseudotime/expression, facet_column): in ggplot_build, points (row order within panel, x/y/size/alpha, colors hex exact: default hue_pal(c=100,l=60) alpha .9), the white outline layer (linewidth+.8), curve colors (hue_pal(c=150,l=45)/user colors/overall_curve_color), PANEL layout (genes sorted in C order, facet levels), color-scale names/limits/values, free y, panel ranges, axis titles, legend position and bold facet strips match; loess (scikit-misc cloess, same algorithm) rtol 1e-10 (observed maximum relative difference ~7e-13); gam (native _gam_cs REML vs mgcv) grid x rtol 1e-10, fitted values ≤1e-5×the group curve range (the preset acceptance limit in ALGORITHMIC_REPLACEMENT_GAM.md; observed 2.5e-8); 10 error branches raise errors as well. Returns the plotnine ggplot itself (since 2026-11-22; previously a dict plot/df/missing_gene_ids); in by_state, the second ggnewscale legend "<color_column> (curves)" is not drawn (curve colors match; a test asserts this deviation); Python raises an error when there are fewer than 8 (loess) or k (gam) distinct pseudotime values, instead of silently omitting the curve; gam_weight_column is a Python extension; no R defect found; pixels are not compared.',
    'run_monocle_trajectory': 'monocle2_trajectory.fit_monocle2_trajectory/order_monocle2_cells, monocle_trajectory_plotting.plot_monocle2_trajectory/plot_monocle3_trajectory/plot_monocle_trajectory, monocle3_trajectory.map_umap_to_monocle3, pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints and sc_pseudotime_composition.compare_pseudotime_composition_bin_sensitivity compared against the original R script (sourced unmodified, monocle 2.34.0/monocle3 1.4.26/ggplot2 4.0.1, LC_ALL=C) (tests/trajectory/test_monocle_trajectory_r_oracle.py, 11 cases): monocle2 HVG/DE order/q (diff_test_helper epsilon 0.1→1e-12)/ordering genes/summary; after ordering with R Z/Y/MST input, Pseudotime (rtol 1e-10)/State/root cells/branch points match; DDRTree matches end to end at the R iteration count (max_iter=3) (except per-axis signs of Z/Y), and the different default stopping rule is a recorded boundary; monocle2/monocle3 plots match in ggplot_build layer data, facets, ranges, color scales and axis labels; the three breakpoint-plot tables and layers, the sensitivity R named results, and the UMAP mapping error order and subsets match. Recorded R deviations (not reproduced): the stacked celltype panel uses only the first color in each panel (L573–600); the pseudotime missing check in plot_monocle3_trajectory is unreachable (L1753–1754; monocle3::pseudotime raises an error first). Boundaries: seurat_object label source, ggrepel/check_overlap text positions, patchwork heights, monocle3 end to end (UMAP/Leiden RNG).',
}


def _functions(tree):
    """Only module-body definitions; never ast.walk for public discovery."""
    return [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _signature(node):
    result = f'{node.name}({ast.unparse(node.args)})'
    if node.returns is not None:
        result += ' -> ' + ast.unparse(node.returns)
    return ('async ' if isinstance(node, ast.AsyncFunctionDef) else '') + result


def inventory(root=PACKAGE):
    # Modules are keyed by their dotted path below ``sctidy`` (e.g. ``pp.dimensionality``);
    # package ``__init__`` files and the vendored ``_vendor`` sources are not listed.
    modules = {'.'.join(p.relative_to(root).with_suffix('').parts): p for p in sorted(Path(root).rglob('*.py'))
               if p.is_file() and p.name != '__init__.py' and '_vendor' not in p.relative_to(root).parts
               and '__pycache__' not in p.parts}
    result = {}
    for name, path in sorted(modules.items()):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        public, private, imports, aliases = {}, [], {}, {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith('_'):
                    private.append(node.name)
                else:
                    public[node.name] = ast.unparse(node.args)
            elif isinstance(node, ast.Assign):
                if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                        and isinstance(node.value, ast.Name)
                        and not node.targets[0].id.startswith('_')):
                    aliases[node.targets[0].id] = node.value.id
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith('_'):
                    private.append(node.name)
                else:
                    fields = {field.target.id: ast.unparse(field.annotation)
                              for field in node.body if isinstance(field, ast.AnnAssign)
                              and isinstance(field.target, ast.Name)}
                    is_namedtuple = any(isinstance(base, ast.Name) and base.id == 'NamedTuple'
                                        or isinstance(base, ast.Attribute) and base.attr == 'NamedTuple'
                                        for base in node.bases)
                    if is_namedtuple:
                        public[node.name] = {'kind': 'NamedTuple', 'fields': fields}
                    else:
                        props = {item.name for item in _functions(node)
                                 if any(isinstance(d, ast.Name) and d.id == 'property'
                                        for d in item.decorator_list)}
                        constructor = next((item for item in _functions(node)
                                            if item.name == '__init__'), None)
                        public[node.name] = {
                            'kind': 'class',
                            'constructor': ast.unparse(constructor.args) if constructor else None,
                            'methods': {method.name: ast.unparse(method.args)
                                        for method in _functions(node)
                                        if not method.name.startswith('_') and method.name not in props},
                            'props': sorted(props),
                        }
        # Record only resolvable aliases to local public definitions, not constants.
        unresolved = dict(aliases)
        while unresolved:
            resolved = {alias: target for alias, target in unresolved.items() if target in public}
            if not resolved:
                break
            for alias, target in resolved.items():
                public[alias] = {'alias': target}
                del unresolved[alias]
        for node in ast.walk(tree):
            # Walk is used solely for dependency information, not API discovery.
            # Intra-package imports are keyed by dotted module path (``sctidy.pp.x`` -> ``pp.x``).
            module = (node.module or '').removeprefix(PACKAGE_PREFIX) if isinstance(node, ast.ImportFrom) else None
            if module in modules and not node.level:
                imports.setdefault(module, []).extend(alias.name for alias in node.names)
        result[name] = dict(
            public=public, private=private,
            internal_from_imports={k: sorted(set(v)) for k, v in sorted(imports.items())},
            top_level_functions={node.name: _signature(node) for node in _functions(tree)
                                 if not node.name.startswith('_')},
        )
    return result


def r_inventory(r_root, modules):
    """Root-only R filenames; never descend into haven’t_revised or other dirs."""
    r_root = Path(r_root)
    if not r_root.is_dir():
        raise FileNotFoundError(f'R root does not exist: {r_root}')
    result = []
    for path in sorted(r_root.glob('*.R')):
        if not path.is_file() or any(word in path.stem.casefold()
                                     for word in ('haven’t_revised', "haven't_revised", 'havent_revised')):
            continue
        candidates = R_MODULES.get(path.stem) or tuple(name for name in modules
                                                       if name.rsplit('.', 1)[-1] == path.stem)
        existing = [name for name in candidates if name in modules]
        result.append(dict(file=path.name, modules=existing,
                           status='not applicable' if path.stem in NOT_APPLICABLE else
                           ('mapped (with limits)' if existing else 'gap'),
                           note=R_NOTES.get(path.stem, 'Documentation mapping; no claim of full-parameter, numerical or plot-pixel equivalence.'),
                           mtime_ns=path.stat().st_mtime_ns))
    return result


def _path(name):
    return name.replace('.', '/') + '.py'


def _private(name):
    """A module is private if its name or its package name starts with an underscore."""
    return any(part.startswith('_') for part in name.split('.'))


def markdown(modules, r_files, r_root):
    count = sum(len(entry['top_level_functions']) for entry in modules.values())
    lines = [
        '# Python / R API inventory', '',
        '> Generated by `scripts/source_inventory.py`; edit the generator, not the signatures by hand.', '',
        '## Scope and how to regenerate', '',
        f'- Python: `*.py` files in the `sctidy/` package and its subpackages (excluding `__init__.py` and `_vendor`): **{len(modules)}** modules and **{count}** top-level function definitions without a leading underscore.',
        '- build, benchmarks, tests, examples, docs and scripts are not scanned; no scientific module is imported.',
        '- Public definitions are taken from the AST `module.body`; nested helpers, class methods and imported names are not counted as top-level functions.',
        '- Private modules are listed for completeness; their names without an underscore are not a stable, supported public API.',
        '- Signatures come straight from the AST (including return annotations), not from runtime introspection of decorators or dynamic exports.',
        '- Classes, methods and resolvable local aliases are listed separately; the manifest keeps the historical public/private/internal_from_imports keys and adds top_level_functions.',
        f'- R: `*.R` files directly in `--r-root` (or `${R_ROOT_ENV}`), excluding haven’t_revised files: **{len(r_files)}** files; subdirectories are not read.',
        '- R names are a file-level documentation mapping only; “mapped” does not mean the algorithm is fully ported or scientifically equivalent between R and Python.', '',
        '```bash',
        'python -B scripts/source_inventory.py \\',
        '  --r-root "$SCTIDY_R_SCRIPTS_DIR" --output docs/PYTHON_R_API_INVENTORY.md \\',
        '  --manifest docs/api_manifest.json',
        '```', '',
        'Without arguments, the module dictionary is printed to stdout as JSON; `--output *.json` writes the manifest alone.', '',
        '## R files → Python modules (by file name)', '',
        '| R file | Python module | Status | Limits |',
        '| --- | --- | --- | --- |',
    ]
    for item in r_files:
        links = ', '.join(f'[{_path(name)}](../sctidy/{_path(name)})' for name in item['modules']) or '—'
        lines.append(f"| `{item['file']}` | {links} | {item['status']} | {item['note']} |")
    lines += ['', '## Five most recent R files', '',
              '“Most recent” uses the file-system mtime at scan time (not the Git commit time); equal mtimes are sorted by file name.', '',
              '| R file | mtime (UTC) | Mapped module / gap |', '| --- | --- | --- |']
    for item in sorted(r_files, key=lambda item: (-item['mtime_ns'], item['file']))[:5]:
        timestamp = datetime.fromtimestamp(item['mtime_ns'] / 1e9, timezone.utc).isoformat()
        names = ', '.join(f"`{_path(name)}`" for name in item['modules']) or item['status']
        lines.append(f"| `{item['file']}` | {timestamp} | {names} |")
    lines += ['', '## All Python modules, top-level functions and signatures', '']
    for name, entry in modules.items():
        lines += [f'### `{_path(name)}`', '', f'Source: [{_path(name)}](../sctidy/{_path(name)}); '
                  + ('private module (internal implementation).' if _private(name) else 'package module.'), '']
        if entry['top_level_functions']:
            lines += ['```python', *entry['top_level_functions'].values(), '```', '']
        else:
            lines += ['No public top-level function definitions.', '']
        aliases = {key: val['alias'] for key, val in entry['public'].items()
                   if isinstance(val, dict) and 'alias' in val}
        if aliases:
            lines += ['Local compatibility aliases (not new top-level definitions; they keep the original interface and should not be used to add new R-facing exports):', '']
            lines += [f'- `{alias}` → `{target}`' for alias, target in aliases.items()]
            lines.append('')
        classes = {key: val for key, val in entry['public'].items()
                   if isinstance(val, dict) and val.get('kind') in ('class', 'NamedTuple')}
        for cls, info in classes.items():
            lines += [f'Class (not a top-level function): `{cls}`', '', '```text',
                      json.dumps(info, ensure_ascii=False, indent=2), '```', '']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Markdown (.md) or module JSON output')
    parser.add_argument('--r-root', type=Path, default=None,
                        help=f'R script root; defaults to ${R_ROOT_ENV}')
    parser.add_argument('--manifest', type=Path, help='also write module JSON manifest')
    args = parser.parse_args(argv)
    modules = inventory()
    if args.r_root is None and os.environ.get(R_ROOT_ENV):
        args.r_root = Path(os.environ[R_ROOT_ENV])
    if args.output and args.output.suffix.lower() == '.md' and args.r_root is None:
        parser.error(f'Markdown output needs --r-root or ${R_ROOT_ENV}')
    serialized = json.dumps(modules, indent=2, ensure_ascii=False) + '\n'
    # Resolve and render before any writes so R discovery failures do not leave
    # a newly written manifest paired with an old Markdown inventory.
    content = (markdown(modules, r_inventory(args.r_root, modules), args.r_root)
               if args.output and args.output.suffix.lower() == '.md' else serialized)
    if args.output:
        args.output.write_text(content, encoding='utf-8')
    else:
        print(serialized, end='')
    if args.manifest:
        args.manifest.write_text(serialized, encoding='utf-8')


if __name__ == '__main__':
    main()
