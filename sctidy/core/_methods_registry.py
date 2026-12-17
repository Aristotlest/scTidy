"""Methods-text templates and in-repository references for :func:`sctidy.core.history.methods_text`.

Every reference below is copied from a file of this repository; the file is
recorded next to the reference. Tools without an in-repository reference are
named without a citation. No reference may be added here unless its text
(authors, title/venue, DOI or URL) already appears in the repository.
"""

# id -> (reference text, in-repository source file)
REFERENCES = {
    'seurat_stuart2019': ('Stuart T, Butler A, Hoffman P, et al. Comprehensive integration of '
                          'single-cell data. Cell 177:1888-1902.e21 (2019). '
                          'doi:10.1016/j.cell.2019.05.031', 'licenses/seurat6/NOTICE.md'),
    'seurat_hao2024': ('Hao Y, Stuart T, Kowalski MH, et al. Dictionary learning for integrative, '
                       'multimodal and scalable single-cell analysis. Nat Biotechnol 42, 293-304 '
                       '(2024). doi:10.1038/s41587-023-01767-y', 'docs/MARKERS.md'),
    'metap_dewey': ('Dewey M (2026). metap: Meta-Analysis of Significance Values. R package '
                    'version 1.14. https://CRAN.R-project.org/package=metap', 'docs/MARKERS.md'),
    'kmeans_hartigan1979': ('Hartigan JA, Wong MA. Algorithm AS 136: A K-Means Clustering '
                            'Algorithm. Applied Statistics 28(1), 100 (1979). doi:10.2307/2346830',
                            'docs/SPATIAL_NICHE.md'),
    'soupx': ('Young MD, Behjati S. SoupX removes ambient RNA contamination from droplet-based '
              'single-cell RNA sequencing data. GigaScience 2020; 9(12):giaa151. '
              'doi:10.1093/gigascience/giaa151', 'sctidy/qc/ambient_rna.py'),
    'decontx_yang2020': ('Yang S, Corbett SE, Koga Y, et al. Decontamination of ambient RNA in '
                         'single-cell RNA-seq with DecontX. Genome Biol 21, 57 (2020). '
                         'doi:10.1186/s13059-020-1950-6', 'sctidy/_vendor/decontx/NOTICE'),
    'nichenet': ('Browaeys R, Saelens W, Saeys Y. NicheNet: modeling intercellular communication by '
                 'linking ligands to target genes. Nat Methods 17:159-162 (2020). '
                 'doi:10.1038/s41592-019-0667-5', 'docs/NICHENET.md'),
    'harmony_korsunsky2019': ('Korsunsky I, Millard N, Fan J, et al. Fast, sensitive and accurate '
                              'integration of single-cell data with Harmony. Nat Methods '
                              '16:1289-1296 (2019). doi:10.1038/s41592-019-0619-0',
                              'licenses/harmony-r/NOTICE.md'),
    'mnn': ('Haghverdi L, Lun ATL, Morgan MD, et al. Batch effects in single-cell RNA-sequencing '
            'data are corrected by matching mutual nearest neighbors. Nat Biotechnol 36:421-427 '
            '(2018). doi:10.1038/nbt.4091', 'licenses/batchelor/NOTICE.md'),
    'scdblfinder': ('Germain P-L, Lun A, Garcia Meixide C, et al. Doublet identification in '
                    'single-cell sequencing data using scDblFinder. F1000Research 10:979 (2022). '
                    'doi:10.12688/f1000research.73600.2', 'licenses/scdblfinder/NOTICE.md'),
    'sct_hafemeister2019': ('Hafemeister C, Satija R. Normalization and variance stabilization of '
                            'single-cell RNA-seq data using regularized negative binomial '
                            'regression. Genome Biol 20, 296 (2019). doi:10.1186/s13059-019-1874-1',
                            'docs/SPATIAL_SCT.md'),
    'sct_choudhary2022': ('Choudhary S, Satija R. Comparison and evaluation of statistical error '
                          'models for scRNA-seq. Genome Biol 23, 27 (2022). '
                          'doi:10.1186/s13059-021-02584-9', 'docs/SPATIAL_SCT.md'),
    'deseq2_love2014': ('Love MI, Huber W, Anders S. Moderated estimation of fold change and dispersion '
                        'for RNA-seq data with DESeq2. Genome Biology 15:550 (2014). '
                        'doi:10.1186/s13059-014-0550-8', 'sctidy/_vendor/deseq2/NOTICE'),
    'tmm': ('Robinson MD, Oshlack A. A scaling normalization method for differential expression '
            'analysis of RNA-seq data. Genome Biol 11:R25 (2010). doi:10.1186/gb-2010-11-3-r25',
            'sctidy/_vendor/tmm.NOTICE'),
    'ddrtree': ('Mao Q, Wang L, Goodison S, et al. Dimensionality reduction via graph structure '
                'learning. Proceedings of the 21st ACM SIGKDD International Conference on Knowledge '
                'Discovery and Data Mining, 765-774 (2015). doi:10.1145/2783258.2783309',
                'docs/DDRTREE.md'),
    'destiny': ('Angerer P, Haghverdi L, Büttner M, et al. destiny: diffusion maps for large-scale '
                'single-cell data in R. Bioinformatics 32:1241-1243 (2016). '
                'doi:10.1093/bioinformatics/btv715', 'licenses/destiny/NOTICE.md'),
    'banksy_singhal2024': ('Singhal V, Chou N, Lee J, et al. BANKSY unifies cell typing and tissue '
                           'domain segmentation for scalable spatial omics data analysis. Nat Genet '
                           '56, 431-441 (2024). doi:10.1038/s41588-024-01664-3', 'docs/BANKSY.md'),
    'milo_dann2022': ('Dann E, Henderson NC, Teichmann SA, Morgan MD, Marioni JC. Differential '
                      'abundance testing on single-cell data using k-nearest neighbor graphs. Nat '
                      'Biotechnol 40, 245-253 (2022). doi:10.1038/s41587-021-01033-z',
                      'docs/MILO.md'),
    'slingshot_street2018': ('Street K, Risso D, Fletcher RB, Das D, Ngai J, Yosef N, Purdom E, '
                             'Dudoit S. Slingshot: cell lineage and pseudotime inference for '
                             'single-cell transcriptomics. BMC Genomics 19, 477 (2018). '
                             'doi:10.1186/s12864-018-4772-0', 'docs/SLINGSHOT.md'),
    'edger_chen2025': ('Chen Y, Chen L, Lun ATL, Baldoni PL, Smyth GK. edgeR v4: powerful '
                       'differential analysis of sequencing data with expanded functionality and '
                       'improved support for small counts and larger datasets. Nucleic Acids '
                       'Research 53(2):gkaf018 (2025). doi:10.1093/nar/gkaf018', 'docs/EDGER_QL.md'),
    'edger_lund2012': ('Lund SP, Nettleton D, McCarthy DJ, Smyth GK. Detecting differential '
                       'expression in RNA-sequence data using quasi-likelihood with shrunken '
                       'dispersion estimates. Statistical Applications in Genetics and Molecular '
                       'Biology 11(5) (2012). doi:10.1515/1544-6115.1826', 'docs/EDGER_QL.md'),
    'edger_robinson2010': ('Robinson MD, McCarthy DJ, Smyth GK. edgeR: a Bioconductor package for '
                           'differential expression analysis of digital gene expression data. '
                           'Bioinformatics 26(1):139-140 (2010). doi:10.1093/bioinformatics/btp616',
                           'docs/EDGER_QL.md'),
    'singler_aran2019': ('Aran D, Looney AP, Liu L, et al. Reference-based analysis of lung '
                         'single-cell sequencing reveals a transitional profibrotic macrophage. Nat '
                         'Immunol 20, 163-172 (2019). doi:10.1038/s41590-018-0276-y',
                         'docs/SINGLER.md'),
    'scanpy_wolf2018': ('Wolf FA, Angerer P, Theis FJ. SCANPY: large-scale single-cell gene '
                        'expression data analysis. Genome Biology 19, 15 (2018). '
                        'doi:10.1186/s13059-017-1382-0', 'docs/MARKERS.md'),
}
# One Seurat edition: the release the ports replicate (Seurat 6.0.1) and the
# edition cited in the manuscript. Foundational papers for individual
# algorithms stay out of the generated text to keep one reference per step.
SEURAT = ('seurat_hao2024',)

# Display names of recorded distributions.
PACKAGE_NAMES = {
    'anndata': 'AnnData', 'scanpy': 'Scanpy', 'umap-learn': 'umap-learn', 'igraph': 'igraph',
    'scvelo': 'scVelo', 'cellrank': 'CellRank', 'gseapy': 'GSEApy', 'pydeseq2': 'PyDESeq2',
    'scikit-learn': 'scikit-learn', 'statsmodels': 'statsmodels', 'xgboost': 'XGBoost',
    'scikit-misc': 'scikit-misc', 'leidenalg': 'leidenalg', 'louvain': 'louvain',
}

# category -> (sentence opening, backend distributions to name with versions, references)
# Vendored/ported upstream versions named in the text are taken from the
# module docstrings and licence notices of this repository.
TEMPLATES = {
    'import': ('Expression data were imported into an AnnData object', (), ()),
    'sample_import': ('The count matrix of each sample was read as Seurat Read10X does and '
                      'filtered as CreateSeuratObject does (cells with fewer than min_features '
                      'detected genes, then genes detected in fewer than min_cells cells, were '
                      'removed)', (), ()),
    'features': ('Features were annotated with gene identifiers and quality-control feature sets', (), ()),
    'cell_calling': ('Cell-containing barcodes were distinguished from empty droplets with an '
                     'emptyDrops-style multinomial test derived from DropletUtils and edgeR', (), ()),
    'ambient': ('Ambient RNA contamination was estimated and corrected with an independent '
                'implementation of the SoupX method', (), ('soupx',)),
    'ambient_removal': ('Ambient RNA was removed per sample with an independent implementation of '
                        'the SoupX method: the ambient profile was estimated from the empty '
                        'droplets of the raw matrix, the contamination fraction was estimated '
                        'from cluster marker genes, and the expected ambient counts were '
                        'subtracted from every cell', (), ('soupx',)),
    'qc_metrics': ('Per-cell quality-control metrics were computed', (), ()),
    'qc_flag': ('Cells were flagged on quality-control metrics without removing them', (), ()),
    'qc_filter': ('Cells were filtered on quality-control metrics', (), ()),
    'scrublet': ('Doublets were scored per capture library with Scrublet (vendored Scrublet 0.2.3 '
                 'scoring code)', (), ()),
    'scdblfinder': ('Doublets were scored per capture library with a native Python implementation '
                    'of scDblFinder', ('xgboost',), ('scdblfinder',)),
    'doublet_removal': ('Predicted doublets were removed', (), ()),
    'normalisation': ('Counts were normalised to a fixed total per cell and log1p-transformed',
                      ('scanpy',), ()),
    'sctransform': ('Counts were normalised by regularised negative-binomial regression compatible '
                    'with sctransform 0.4.3', (), ('sct_hafemeister2019', 'sct_choudhary2022')),
    'sctransform_seurat': ('Counts were normalised with a native port of Seurat 6.0.1 SCTransform '
                           '(vst.flavor = "v2": sctransform 0.4.3 regularised negative-binomial '
                           'regression with glmGamPoi 1.26.0-compatible dispersion estimation, '
                           'Pearson residuals, corrected counts and residual-variance variable '
                           'features) on R\'s random-number stream', (),
                           ('sct_hafemeister2019', 'sct_choudhary2022')),
    'hvg': ('Highly variable genes were selected', ('scanpy',), ('scanpy_wolf2018',)),
    'scaling': ('Expression values were scaled per gene', ('scanpy',), ()),
    'pca': ('Principal component analysis was performed', ('scanpy',), ('scanpy_wolf2018',)),
    'monocle3_preprocess': ('Data were preprocessed with a native port of Monocle3 preprocess_cds',
                            (), ()),
    'mnn': ('Batch effects in the reduced space were corrected by mutual nearest neighbours '
            '(native port of Monocle3 align_cds)', (), ('mnn',)),
    'neighbours': ('A k-nearest-neighbour graph was constructed', ('scanpy',), ()),
    'snn': ('A shared-nearest-neighbour graph was constructed following Seurat FindNeighbors',
            (), SEURAT),
    'leiden': ('Cells were clustered with the Leiden algorithm', ('scanpy', 'igraph'), ()),
    'louvain': ('Cells were clustered with multilevel Louvain community detection', ('igraph',), ()),
    'snn_clusters': ('Cells were clustered on the shared-nearest-neighbour graph with a port of '
                     'Seurat FindClusters modularity optimisation', (), SEURAT),
    'monocle3_clusters': ('Cells were clustered with a native port of Monocle3 cluster_cells', (), ()),
    'subcluster': ('Selected clusters were subclustered', ('scanpy',), ()),
    'subcluster_rerun': ('Cells of the selected groups were taken as a new object and processed again '
                         'as the samples were (scTidy run_samples_integration and '
                         'run_samples_clustering)', (), ()),
    'umap': ('A UMAP embedding was computed', ('scanpy', 'umap-learn'), ()),
    'umap_rerun': ('The UMAP embedding was recomputed from its recorded input and parameters, '
                   'changing only the values listed', ('scanpy', 'umap-learn'), ()),
    'diffmap': ('A diffusion map was computed with a native port of Seurat RunDiffusionMap '
                '(destiny DiffusionMap)', (), ('destiny',)),
    'harmony': ('The embedding was integrated across batches with Harmony (vendored harmonypy '
                '0.0.10)', (), ('harmony_korsunsky2019',)),
    'seurat_integration': ('The embedding was integrated across batches with a native port of '
                           'Seurat 6.0.1 IntegrateLayers anchor integration (CCAIntegration or '
                           'RPCAIntegration on LogNormalize data) in exact mode, with exact singular '
                           'value decompositions and exact Euclidean nearest neighbours in place of '
                           'irlba and Annoy', (), ('seurat_stuart2019', 'seurat_hao2024')),
    'sample_integration': ('Samples were merged and processed following the Seurat 6.0.1 split-layer '
                           'workflow with scTidy ports (Seurat 6.0.1 '
                           'LogNormalize; Seurat vst highly variable genes combined across samples by '
                           'the Seurat split-layer consensus; optional CellCycleScoring; ScaleData with '
                           'regression; principal component analysis) and integrated across samples '
                           'with a native port of R harmony 2.1.0 RunHarmony with Seurat '
                           'HarmonyIntegration settings', ('scanpy', 'scikit-misc'),
                           ('seurat_stuart2019',) + SEURAT + ('harmony_korsunsky2019',)),
    'samples_clustering': ('Cells were clustered with ports of Seurat FindNeighbors (shared-nearest-'
                          'neighbour graph) and FindClusters (Louvain modularity optimisation over a '
                          'grid of resolutions), and a UMAP embedding was computed following Seurat '
                          'RunUMAP', ('umap-learn',), SEURAT),
    'fastmnn': ('Batch effects were corrected by mutual nearest neighbours with a native port of '
                'batchelor 1.30.0 fastMNN (cosine normalization, multi-batch principal component '
                'analysis and progressive MNN correction; reducedMNN when an existing embedding was '
                'corrected) in exact mode, with an exact singular value decomposition in place of '
                'irlba and exact Euclidean nearest neighbours (BiocNeighbors 2.8.0 KMKNN search, '
                'the R default, or exhaustive search, as stated by nn_method)', (), ('mnn',)),
    'cell_cycle': ('Cell-cycle phase scores were computed following Seurat CellCycleScoring '
                   '(Seurat cc.genes.updated.2019 gene lists; Tirosh et al. 2016)', (), SEURAT),
    'module_score': ('Gene-module scores were computed following Seurat AddModuleScore', (), SEURAT),
    'ucell': ('Gene-signature scores were computed with UCell (vendored pyUCell 0.8.0)', (), ()),
    'cnv': ('Copy-number variation was inferred from expression smoothed along genomic position '
            'with infercnvpy (vendored infercnvpy 0.6.1)', (), ()),
    'cnv_score': ('Per-group CNV scores (mean absolute CNV value) were computed with infercnvpy '
                  'cnv_score (vendored infercnvpy 0.6.1)', (), ()),
    'ithcna': ('CNV-based intratumoral heterogeneity (ITHCNA, interquartile range of cell-cell '
               'Pearson correlations of CNV profiles) was computed with infercnvpy (vendored '
               'infercnvpy 0.6.1)', (), ()),
    'ithgex': ('Expression-based intratumoral heterogeneity (ITHGEX, interquartile range of '
               'cell-cell Pearson correlations of expression) was computed with infercnvpy '
               '(vendored infercnvpy 0.6.1)', (), ()),
    'annotation': ('Cell-type labels were assigned from a user-supplied cluster-to-label mapping',
                   (), ()),
    'label_copy': ('Labels were transferred between objects by exact shared cell barcodes', (), ()),
    'anchor_transfer': ('Reference labels were transferred with a native port of Seurat 5.4.0 '
                        'anchor-based label transfer', (), SEURAT),
    'ingest_transfer': ('Reference labels were transferred with Scanpy ingest (query projected onto '
                        'the reference principal components, k-nearest-neighbour label voting)',
                        ('scanpy',), ('scanpy_wolf2018',)),
    'singler': ('Cell types were annotated against a labelled reference with a native port of '
                'SingleR 2.16.0 (single reference, classic markers, Spearman correlation of '
                'scaled ranks with per-label quantile scores, fine-tuning and pruning)', (),
                ('singler_aran2019',)),
    'label_prediction': ('Query cell labels were predicted by k-nearest-neighbour voting in a '
                         'reference principal-component space', ('scikit-learn',), ()),
    'paga': ('Cluster connectivity was estimated with PAGA', ('scanpy',), ()),
    'dpt': ('Diffusion pseudotime was computed', ('scanpy',), ()),
    'monocle2': ('A DDRTree trajectory was learned and cells were ordered with a native '
                 'reimplementation of Monocle2 orderCells', (), ('ddrtree',)),
    'monocle3': ('A principal graph was learned and cells were ordered with a native port of '
                 'Monocle3 learn_graph/order_cells (SimplePPT)', (), ()),
    'trajectory_de': ('Genes associated with pseudotime were tested', (), ()),
    'velocity_input': ('Spliced and unspliced counts were aligned to the cells', (), ()),
    'velocity_loom': ('Spliced and unspliced counts from velocyto loom files were matched to '
                      'the cells by barcode', ('h5py',), ()),
    'velocity': ('RNA velocity was estimated', ('scvelo',), ()),
    'cellrank': ('Cell-state transitions and fate probabilities were computed', ('cellrank',), ()),
    'grn': ('Transcription-factor co-expression networks were inferred with a native port of the '
            'arboreto 0.1.6 GRNBoost2/GENIE3 regressions', ('scikit-learn',), ()),
    'cistarget': ('Regulons were pruned by cis-regulatory motif enrichment with native ports of '
                  'pySCENIC 0.12.1 and ctxcore 0.2.0', ('pyarrow',), ()),
    'aucell': ('Regulon activity was scored with a native port of pySCENIC AUCell', (), ()),
    'nichenet': ('Ligand activities and ligand-target links were predicted with a native port of '
                 'nichenetr 2.2.1.1 (NicheNet)', (), ('nichenet',)),
    'cellchat': ('Cell-cell communication probabilities were inferred with a native port of the '
                 'CellChat communication model', (), ()),
    'cellphonedb': ('Ligand-receptor interactions were tested with a port of the CellPhoneDB 5.0.1 '
                    'statistical analysis', (), ()),
    'gsea': ('Preranked gene-set enrichment analysis was performed with the GSEApy permutation kernel',
             ('gseapy',), ()),
    'fgsea': ('Preranked gene-set enrichment analysis was performed with ports of '
              'fgsea fgseaMultilevel (fgsea 1.40) and clusterProfiler GSEA (clusterProfiler 4.22, '
              'enrichit 0.2.7 multilevel engine, qvalue 2.46)', (), ()),
    'gsva': ('Gene-set variation analysis scores were computed with the GSEApy GSVA implementation',
             ('gseapy',), ()),
    'ora': ('Gene-set over-representation was tested with a one-sided hypergeometric test', (), ()),
    'composition': ('Cell proportions were summarised by sample and group', (), ()),
    'pseudobulk': ('Counts were summed by sample and group into pseudobulk profiles', (), ()),
    'pseudobulk_design': ('A sample-level design matrix was constructed for pseudobulk analysis',
                          (), ()),
    'sample_da': ('Sample-level differential abundance was assessed by ordinary least squares '
                  'on arcsine square-root transformed proportions with HC3 standard errors',
                  ('statsmodels',), ()),
    'pseudobulk_de': ('Pseudobulk differential expression between conditions was tested with a '
                      'native port of DESeq2 1.54.0 (poscounts size factors, parametric dispersion '
                      'trend with DESeq2\'s automatic locfit 1.5-9.12 local-trend substitution '
                      'when the parametric fit fails, Wald test, Cook\'s outlier replacement and '
                      'filtering, independent filtering)', (), ('deseq2_love2014',)),
    'limma': ('Differential expression was tested with limma (TMM normalisation and voom)',
              (), ('tmm',)),
    'limma_expression': ('Differential expression was tested with limma on log-scale expression',
                         (), ()),
    'rctd': ('Spot cell-type composition was deconvolved with a native implementation of the '
             'spacexr 2.2.1 RCTD full-mode model', (), ()),
    'banksy': ('Spatial neighbourhood-augmented features (z-scored own expression and '
               'distance-weighted neighbourhood matrices up to azimuthal Gabor filter order max_m, '
               'mixed by lambda) were constructed with BANKSY (vendored pybanksy 1.3.5)', (),
               ('banksy_singhal2024',)),
    'conserved_markers': ('Conserved marker genes were identified with a port of Seurat 6.0.1 '
                          'FindConservedMarkers (FindMarkers tests run separately within each level '
                          'of the grouping variable, p values combined with the metap minimum-p '
                          'method)', (), SEURAT + ('metap_dewey',)),
    'niches': ('Spatial niches were defined with a port of Seurat 6.0.1 BuildNicheAssay '
               '(neighbourhood label counts over the nearest cells in physical space, scaled per '
               'label and clustered with R stats::kmeans, Hartigan-Wong)', (),
               ('seurat_hao2024', 'kmeans_hartigan1979')),
    'milo_nhoods': ('Milo neighbourhoods were defined on the kNN graph by random sampling of '
                    'index cells refined to the cell closest to the median of their neighbours '
                    'in the reduced space with Milo (vendored pertpy 1.4.0)', (),
                    ('milo_dann2022',)),
    'milo_da': ('Differential abundance of cells across samples was tested per Milo '
                'neighbourhood with Milo (vendored pertpy 1.4.0; negative binomial '
                'likelihood-ratio test on TMM-normalised counts with PyDESeq2 dispersions, or a '
                'negative binomial mixed model for designs with random intercepts) and '
                'controlled with the spatial FDR (Benjamini-Hochberg weighted by the inverse '
                'kth-neighbour distance)', ('pydeseq2',), ('milo_dann2022',)),
    'milo_annotation': ('Milo neighbourhoods were annotated with the majority cell label or the '
                        'mean cell value with Milo (vendored pertpy 1.4.0)', (),
                        ('milo_dann2022',)),
    'slingshot': ('Lineages were inferred from a minimum spanning tree on cluster centres and '
                  'per-lineage pseudotime and cell weights were computed from simultaneous '
                  'principal curves with shrinkage with Slingshot (vendored pyslingshot 0.2.0 '
                  'with pcurvepy2 0.2.1 principal curves)', (), ('slingshot_street2018',)),
}

# category -> recorded function names (module functions and sctidy_object facades)
_MEMBERS = {
    'import': ('read_sc_object', 'read_sc_objects', 'create_sc_object', 'read_visium',
               'read_visium_hd', 'read_stereoseq', 'fastq_to_h5ad', 'fastq_to_object'),
    'features': ('annotate_sc_features', 'sctidy_object.annotate_sc_features'),
    'cell_calling': ('call_droplet_cells', 'select_droplet_cells', 'sctidy_object.call_droplet_cells'),
    'ambient': ('estimate_ambient_profile', 'estimate_ambient_contamination',
                'auto_estimate_ambient_contamination', 'correct_ambient_counts'),
    'ambient_removal': ('remove_ambient_rna',),
    'sample_import': ('load_samples',),
    'qc_metrics': ('calculate_qc', 'calculate_gene_qc', 'calculate_qc_metrics',
                   'add_qc_metrics', 'sctidy_object.calculate_qc',
                   'sctidy_object.calculate_gene_qc', 'sctidy_object.calculate_qc_metrics'),
    'qc_flag': ('flag_sc_qc', 'sctidy_object.flag_sc_qc'),
    'qc_filter': ('filter_qc', 'filter_qc_mad', 'run_qc_report', 'filter_flagged_cells',
                  'sctidy_object.filter_qc', 'sctidy_object.filter_flagged_cells'),
    'scrublet': ('run_scrublet', 'sctidy_object.run_scrublet'),
    'scdblfinder': ('run_scdblfinder', 'sctidy_object.run_scdblfinder'),
    'doublet_removal': ('remove_doublets', 'sctidy_object.remove_doublets'),
    'normalisation': ('normalize_log1p', 'sctidy_object.normalize_log1p'),
    'sctransform': ('sctransform_glmgampoi', 'sctransform_v2', 'sctransform_glmgampoi_offset',
                    'sctransform_nb_offset', 'sctransform_nb', 'sctransform_nb_theta_given'),
    'sctransform_seurat': ('run_sctransform', 'sctidy_object.run_sctransform'),
    'hvg': ('select_highly_variable', 'sctidy_object.select_highly_variable'),
    'scaling': ('scale_data', 'sctidy_object.scale_data'),
    'pca': ('run_pca', 'sctidy_object.run_pca'),
    'monocle3_preprocess': ('preprocess_monocle3_cds', 'sctidy_object.preprocess_monocle3_cds'),
    'mnn': ('align_monocle3_cds', 'reduced_mnn', 'sctidy_object.align_monocle3_cds'),
    # build_neighbors/find_clusters serve both routes; ROUTED picks the category by route.
    'neighbours': ('build_neighbors', 'sctidy_object.build_neighbors'),
    'snn': ('build_neighbors', 'sctidy_object.build_neighbors'),
    'leiden': ('find_clusters', 'sctidy_object.find_clusters'),
    'snn_clusters': ('find_clusters', 'sctidy_object.find_clusters'),
    'monocle3_clusters': ('cluster_monocle3_cells', 'sctidy_object.cluster_monocle3_cells'),
    'subcluster': ('find_subclusters', 'sctidy_object.find_subclusters'),
    'subcluster_rerun': ('rerun_subclustering', 'sctidy_object.rerun_subclustering'),
    'umap': ('run_scanpy_umap', 'run_seurat_umap', 'reduce_monocle3_dimension', 'sctidy_object.run_scanpy_umap',
             'sctidy_object.run_seurat_umap', 'sctidy_object.reduce_monocle3_dimension'),
    'umap_rerun': ('rerun_umap', 'sctidy_object.rerun_umap'),
    'diffmap': ('run_diffusion_map',),
    'harmony': ('run_harmony', 'sctidy_object.run_harmony'),
    'seurat_integration': ('run_seurat_integration', 'sctidy_object.run_seurat_integration'),
    'fastmnn': ('run_fastmnn',),
    'sample_integration': ('run_samples_integration',),
    'samples_clustering': ('run_samples_clustering',),
    'cell_cycle': ('score_cell_cycle', 'sctidy_object.score_cell_cycle'),
    'module_score': ('add_module_score', 'sctidy_object.add_module_score'),
    'ucell': ('add_ucell_score', 'score_ucell_bulk'),
    'cnv': ('run_infercnv',),
    'cnv_score': ('score_cnv',),
    'ithcna': ('score_ithcna',),
    'ithgex': ('score_ithgex',),
    'annotation': ('annotate_cells_manual', 'annotate_clusters',
                   'sctidy_object.annotate_cells_manual'),
    'label_copy': ('transfer_cell_labels', 'map_annotations', 'transfer_annotations',
                   'sctidy_object.transfer_cell_labels'),
    'anchor_transfer': ('find_transfer_anchors', 'run_seurat_label_transfer', 'transfer_anchor_labels',
                        'sctidy_object.find_transfer_anchors'),
    'ingest_transfer': ('run_scanpy_label_transfer',),
    'singler': ('run_singler',),
    'label_prediction': ('predict_cell_labels', 'fit_reference_mapping', 'map_query_labels',
                         'apply_cell_label_prediction', 'sctidy_object.predict_cell_labels',
                         'sctidy_object.apply_cell_label_prediction'),
    'paga': ('run_paga', 'sctidy_object.run_paga'),
    'dpt': ('run_dpt', 'sctidy_object.run_dpt'),
    'monocle2': ('run_monocle2_trajectory', 'fit_monocle2_trajectory', 'order_monocle2_cells', 'ddrtree'),
    'monocle3': ('run_monocle3_trajectory', 'learn_monocle3_graph', 'order_monocle3_cells',
                 'fit_monocle3_simpleppt', 'sctidy_object.learn_monocle3_graph',
                 'sctidy_object.order_monocle3_cells'),
    'trajectory_de': ('run_trajectory_de',),
    'velocity_input': ('prepare_velocity_input', 'sctidy_object.prepare_velocity_input'),
    'velocity_loom': ('add_velocity_layers_from_loom', 'sctidy_object.add_velocity_layers_from_loom'),
    'velocity': ('run_velocity', 'run_velocity_batch', 'sctidy_object.run_velocity'),
    'cellrank': ('run_cellrank_transition', 'run_cellrank_fate', 'sctidy_object.run_cellrank_transition',
                 'sctidy_object.run_cellrank_fate'),
    'grn': ('run_pyscenic_grn',),
    'cistarget': ('run_pyscenic_cistarget', 'finalize_pyscenic_regulons'),
    'aucell': ('run_pyscenic_aucell',),
    'nichenet': ('run_nichenet', 'predict_ligand_activities', 'sctidy_object.run_nichenet'),
    'cellchat': ('infer_cellchat_communication', 'infer_cellchat_native'),
    'cellphonedb': ('run_cellphonedb_statistical',),
    'gsea': ('run_preranked_gsea',),
    'fgsea': ('fgsea_multilevel', 'run_fgsea_gsea'),
    'gsva': ('run_gsva',),
    'ora': ('run_overrepresentation_analysis', 'enrich_gene_sets'),
    'composition': ('summarize_composition',),
    'pseudobulk': ('aggregate_pseudobulk',),
    'pseudobulk_design': ('build_pseudobulk_design',),
    'sample_da': ('run_sample_differential_abundance',),
    'pseudobulk_de': ('run_pseudobulk_de', 'run_pseudobulk_design_de'),
    'limma': ('run_bulk_limma',),
    'limma_expression': ('run_bulk_limma_expression', 'run_bulk_limma_design'),
    'rctd': ('run_rctd',),
    'banksy': ('build_banksy_matrix',),
    'conserved_markers': ('find_conserved_markers',),
    'niches': ('build_niche_assay',),
    'milo_nhoods': ('build_milo_nhoods',),
    'milo_da': ('run_milo_da',),
    'milo_annotation': ('annotate_milo_nhoods', 'annotate_milo_nhoods_continuous'),
    'slingshot': ('run_slingshot',),
}
CATEGORY = {name: category for category, names in _MEMBERS.items() for name in names}
# Functions shared by the Scanpy and Seurat routes: route -> category.
ROUTED = {'build_neighbors': {'scanpy': 'neighbours', 'seurat': 'snn'},
          'find_clusters': {'scanpy': 'leiden', 'seurat': 'snn_clusters'}}
# Route-dependent defaults: build_neighbors/find_clusters record None for these and resolve
# them by route (dimensionality._NEIGHBOR_DEFAULTS/_CLUSTER_DEFAULTS); the Methods text states
# the value that ran.
ROUTE_DEFAULTS = {'neighbours': {'n_neighbors': 15, 'random_seed': 0},
                  'snn': {'n_neighbors': 20, 'prune_snn': 1 / 15, 'nn_method': 'annoy'},
                  'leiden': {'cluster_method': 'leiden', 'resolutions': 1.0},
                  'snn_clusters': {'cluster_method': 'louvain', 'resolutions': 0.8}}

# category -> key methodological parameters, always stated with their effective
# value (explicit, else the recorded default) when the step's function has them.
KEY_PARAMETERS = {
    'features': ('species', 'from_type'),
    'sample_import': ('platform', 'matrix', 'min_cells', 'min_features', 'species'),
    'cell_calling': ('lower', 'n_iter', 'fdr_cutoff'),
    'ambient': ('max_markers', 'maximum_contamination', 'round_to_int'),
    'ambient_removal': ('method', 'contamination', 'cluster_column', 'cluster_resolution',
                        'cluster_dims', 'n_variable_features', 'soup_range', 'round_to_int',
                        'random_seed'),
    'qc_flag': ('method', 'thresholds', 'n_mads', 'min_diff', 'batch_column'),
    'qc_filter': ('method', 'thresholds', 'n_mads', 'min_diff', 'batch_column'),
    'scrublet': ('expected_doublet_rate', 'n_prin_comps', 'sim_doublet_ratio', 'threshold',
                 'random_seed'),
    'scdblfinder': ('expected_doublet_rate', 'n_features', 'n_components', 'n_iter',
                    'random_seed'),
    'doublet_removal': ('method',),
    'normalisation': ('target_sum',),
    'sctransform': ('n_genes', 'n_cells', 'min_cells', 'residual_type', 'random_seed'),
    'sctransform_seurat': ('n_cells', 'n_genes', 'min_cells', 'variable_features_n',
                           'variable_features_rv_th', 'clip_range', 'do_correct_umi',
                           'return_only_var_genes', 'random_seed'),
    'hvg': ('route', 'n_top_genes', 'batch_column'),
    'scaling': ('zero_center', 'max_value', 'vars_to_regress'),
    'pca': ('route', 'n_comps', 'random_seed'),
    'monocle3_preprocess': ('method', 'n_dims', 'normalization_method', 'random_seed'),
    'mnn': ('alignment_group', 'alignment_k', 'k'),
    'neighbours': ('reduction', 'dims', 'n_neighbors', 'random_seed'),
    'snn': ('reduction', 'dims', 'n_neighbors', 'prune_snn', 'nn_method'),
    'leiden': ('cluster_method', 'resolutions', 'random_seed'),
    'snn_clusters': ('cluster_method', 'resolutions', 'random_seed'),
    'monocle3_clusters': ('k', 'cluster_method', 'resolution', 'random_seed'),
    'subcluster': ('groups', 'route', 'cluster_method', 'resolutions', 'random_seed'),
    'subcluster_rerun': ('groupby', 'groups', 'route', 'batch_column', 'variable_feature_count',
                         'regress_variables', 'dims', 'resolutions', 'cluster_method',
                         'leiden_method', 'random_seed'),
    'umap': ('n_neighbors', 'min_dist', 'spread', 'n_components', 'metric', 'random_seed'),
    'umap_rerun': ('random_seed', 'min_dist', 'spread'),
    'diffmap': ('n_comps', 'metric', 'random_seed'),
    'harmony': ('batch_column', 'reduction', 'theta', 'sigma', 'n_clusters', 'random_seed'),
    'seurat_integration': ('method', 'batch_column', 'reduction', 'dims', 'k_anchor', 'k_score',
                           'k_filter', 'k_weight', 'sd_weight', 'dims_to_integrate', 'reference',
                           'sample_tree', 'preserve_order'),
    'sample_integration': ('batch_column', 'variable_feature_count', 'exclude_genes', 'run_cell_cycle',
                           'regress_variables', 'harmony_lambda', 'random_seed'),
    'samples_clustering': ('route', 'reduction', 'dims', 'resolutions', 'resolution_start',
                           'resolution_end', 'resolution_step', 'random_seed', 'umap_min_dist',
                           'n_neighbors', 'spread', 'cluster_method'),
    'fastmnn': ('batch_column', 'reduction', 'features', 'k', 'prop_k', 'cos_norm', 'n_dist', 'n_comps',
                'weights', 'merge_order', 'auto_merge', 'min_batch_skip', 'nn_method'),
    'cell_cycle': ('species', 'n_bins', 'random_seed'),
    'module_score': ('n_bins', 'n_ctrl', 'random_seed'),
    'ucell': ('max_rank', 'w_neg'),
    'cnv': ('reference_column', 'reference_categories', 'window_size', 'step', 'lfc_clip',
            'dynamic_threshold', 'exclude_chromosomes'),
    'singler': ('label_column', 'groupby', 'de_method', 'de_n', 'quantile', 'fine_tune',
                'tune_threshold', 'prune'),
    'cnv_score': ('groupby', 'reduction'),
    'ithcna': ('groupby', 'reduction'),
    'ithgex': ('groupby',),
    'annotation': ('groupby', 'cluster_column'),
    'label_copy': ('columns',),
    'anchor_transfer': ('normalization_method', 'n_pcs', 'k_anchor', 'k_score', 'k_filter',
                        'k_weight'),
    'ingest_transfer': ('embedding_method', 'n_neighbors'),
    'label_prediction': ('n_components', 'n_neighbors', 'k', 'min_support', 'random_seed'),
    'paga': ('groupby',),
    'dpt': ('root_cell', 'n_dcs'),
    'monocle2': ('dimensions', 'max_iter', 'sigma', 'gamma', 'random_seed'),
    'monocle3': ('max_iter', 'gamma', 'sigma', 'nn_k', 'random_seed'),
    'trajectory_de': ('log2_fc_cutoff', 'min_pct', 'min_count'),
    'velocity_input': ('cell_policy', 'gene_policy'),
    'velocity_loom': ('gene_attribute',),
    'velocity': ('method', 'dynamical', 'min_shared_counts', 'n_top_genes', 'n_pcs', 'n_neighbors',
                 'random_seed'),
    'cellrank': ('backward', 'terminal_states', 'random_seed'),
    'grn': ('method', 'random_seed'),
    'cistarget': ('rank_threshold', 'auc_threshold', 'nes_threshold'),
    'aucell': ('auc_threshold',),
    'nichenet': ('expression_pct', 'log2_fc_cutoff', 'top_n_ligands'),
    'cellchat': ('aggregator', 'n_boot', 'threshold', 'random_seed'),
    'cellphonedb': ('n_permutations', 'threshold', 'p_value_cutoff', 'random_seed'),
    'gsea': ('min_gene_set_size', 'max_gene_set_size', 'n_permutations', 'weight', 'random_seed'),
    'fgsea': ('min_gene_set_size', 'max_gene_set_size', 'sample_size', 'eps',
              'random_seed', 'enrichit_seed'),
    'gsva': ('kcdf', 'min_gene_set_size', 'max_gene_set_size'),
    'ora': ('pathway_database', 'log2_fc_cutoff', 'adjusted_p_value_cutoff', 'min_gene_set_size', 'max_gene_set_size'),
    'composition': ('sample_column', 'groupby', 'denominator', 'missing'),
    'pseudobulk': ('sample_column', 'groupby', 'min_cells', 'missing'),
    'pseudobulk_design': ('condition', 'biological_unit', 'design_mode'),
    'sample_da': ('sample_column', 'groupby', 'condition', 'biological_unit', 'reference',
                  'contrast', 'pair_column', 'denominator', 'missing', 'alpha', 'leave_one_out'),
    'pseudobulk_de': ('method', 'design_mode', 'min_count', 'min_samples', 'alpha', 'leave_one_out'),
    'limma': ('filter_method', 'tmm_method', 'log2_fc_cutoff', 'p_value_cutoff'),
    'limma_expression': ('log_transform', 'log2_fc_cutoff', 'p_value_cutoff'),
    'rctd': ('mode', 'gene_cutoff', 'fc_cutoff'),
    'banksy': ('lambda_value', 'n_neighbors', 'nbr_weight_decay', 'max_m'),
    'milo_nhoods': ('prop', 'random_seed'),
    'milo_da': ('design', 'model_contrasts', 'solver', 'reml', 'max_iter', 'tol'),
    'milo_annotation': ('groupby', 'value_column'),
    'slingshot': ('groupby', 'reduction', 'start_cluster', 'end_clusters', 'n_epochs',
                  'approx_points'),
    'markers': ('route', 'test', 'logfc_threshold', 'min_pct', 'only_pos',
                'max_cells_per_ident', 'min_cells_group', 'random_seed'),
    'conserved_markers': ('group', 'reference', 'grouping_column', 'test', 'logfc_threshold',
                          'min_pct', 'only_pos', 'max_cells_per_ident', 'min_cells_group',
                          'random_seed'),
    'niches': ('groupby', 'library_column', 'n_neighbors', 'n_niches', 'n_start', 'max_iter',
               'random_seed'),
}
MARKER_FUNCTIONS = ('find_all_markers', 'sctidy_object.find_all_markers')
# Backend-dependent opening of pseudobulk_de (the default method uses TEMPLATES).
PSEUDOBULK_DE_EDGER = ('Pseudobulk differential expression between conditions was tested with a '
                       'native port of the edgeR 5.0.0 quasi-likelihood pipeline (filterByExpr, '
                       'TMM normalisation, glmQLFit with an abundance-trended prior, glmQLFTest)',
                       (), ('edger_chen2025', 'edger_lund2012', 'edger_robinson2010', 'tmm'))
# edger_qlf does not use min_samples/alpha; robust is its only extra option.
PSEUDOBULK_DE_EDGER_KEYS = ('method', 'design_mode', 'min_count', 'robust', 'leave_one_out')
# Solver-dependent opening of milo_da: solver='edger' without random intercepts
# (a mixed model ignores the solver and keeps the TEMPLATES sentence).
MILO_DA_EDGER = ('Differential abundance of cells across samples was tested per Milo '
                 'neighbourhood with Milo (vendored pertpy 1.4.0) using a native port of the '
                 'edgeR 5.0.0 quasi-likelihood pipeline as run by miloR 2.10.0 testNhoods (TMM '
                 'normalisation, estimateDisp, glmQLFit with legacy=TRUE and robust=TRUE, '
                 'glmQLFTest) and controlled with the spatial FDR (Benjamini-Hochberg weighted by '
                 'the inverse kth-neighbour distance)', (),
                 ('milo_dann2022', 'edger_chen2025', 'edger_lund2012', 'edger_robinson2010', 'tmm'))
# reml/max_iter/tol only apply to the mixed model.
MILO_DA_EDGER_KEYS = ('design', 'model_contrasts', 'solver')

# Flavour-dependent openings, chosen from the recorded (explicit or default)
# route/backend/cluster_method of the step. The default flavour keeps the
# TEMPLATES sentence. A flavour that runs a native port names that port and
# its references, not the backend of the default flavour (normalize_log1p and
# scale_data import Scanpy, so its version is recorded for both flavours).
NORMALISATION_SEURAT = ('Counts were normalised to a fixed total per cell and log1p-transformed '
                        'with a native port of Seurat 6.0.1 LogNormalize', (), SEURAT)
SCALING_SEURAT = ('Expression values were scaled per gene with a native port of Seurat 6.0.1 '
                  'ScaleData', (), SEURAT)
# Both HVG flavours run scanpy.pp.highly_variable_genes; seurat_v3 needs
# scikit-misc (LOESS), whose version is recorded for both flavours.
# Scanpy's seurat_v3 flavour implements the vst method of Seurat v3, so the text
# names the method and cites both its publication (Stuart et al. 2019) and Scanpy,
# whose implementation runs.
HVG_SEURAT_V3 = ('Highly variable genes were selected with the Seurat vst method',
                 ('scanpy', 'scikit-misc'), ('seurat_stuart2019', 'scanpy_wolf2018'))
# batch_combine='seurat': per-batch Scanpy seurat_v3 (vst) rankings merged by a
# native port of Seurat's split-layer consensus, so the vst method, Scanpy and
# the Seurat edition of the consensus are cited.
HVG_SEURAT_CONSENSUS = ('Highly variable genes were selected per batch with the Seurat vst method '
                        'and combined with a native port of the Seurat 6.0.1 FindVariableFeatures '
                        'split-layer consensus',
                        ('scanpy', 'scikit-misc'),
                        ('seurat_stuart2019', 'scanpy_wolf2018') + SEURAT)
AMBIENT_REMOVAL_FIXED = ('Ambient RNA was removed per sample with an independent implementation of '
                         'the SoupX method: the ambient profile was estimated from the empty '
                         'droplets of the raw matrix and the expected ambient counts for the given '
                         'contamination fraction were subtracted from every cell', (), ('soupx',))
# method='decontx': SoupX-only settings (soup_range, contamination) are not stated.
AMBIENT_DECONTX_KEYS = ('method', 'cluster_column', 'cluster_resolution', 'cluster_dims',
                        'n_variable_features', 'decontx_arguments', 'round_to_int', 'random_seed')
AMBIENT_REMOVAL_DECONTX = ('Ambient RNA was removed per sample with DecontX (vendored '
                           'decontX-python 0.3.0, a Python port of the R DecontX): a Bayesian '
                           'mixture model on the cell clusters estimated the contamination of every '
                           'cell, and every count was replaced by its expected native part', (),
                           ('decontx_yang2020',))
SAMPLE_IMPORT_SPATIAL = ('Each sample was read with the scTidy reader of its platform, keeping its '
                         'spatial coordinates and images', (), ())
# run_samples_integration(route='scanpy'): Scanpy preprocessing, same PCA and harmony port.
SAMPLE_INTEGRATION_SCANPY = ('Samples were merged and processed with Scanpy defaults (normalize_total '
                             'and log1p; dispersion-based highly variable genes selected per sample '
                             'and combined by Scanpy; scaling without regression; principal component '
                             'analysis) and integrated across samples with a native port of R harmony '
                             '2.1.0 RunHarmony with Seurat HarmonyIntegration settings', ('scanpy',),
                             ('scanpy_wolf2018', 'harmony_korsunsky2019'))
HARMONY_R = ('The embedding was integrated across batches with a native port of R harmony 2.1.0 '
             'RunHarmony', (), ('harmony_korsunsky2019',))


# Scanpy-route flavours, selected by cluster_method.
LEIDEN_LEIDENALG = ('Cells were clustered with the Scanpy default Leiden flavour, leidenalg '
                    'RBConfigurationVertexPartition',
                    ('scanpy', 'leidenalg'), ())
LOUVAIN_VTRAAG = ('Cells were clustered with the Scanpy default Louvain flavour, '
                  'RBConfigurationVertexPartition of the louvain package',
                  ('scanpy', 'louvain'), ())
SNN_CLUSTERS_LEIDEN = ('Cells were clustered on the shared-nearest-neighbour graph with a port of '
                       'Seurat FindClusters Leiden, run with leidenalg on the unweighted graph',
                       ('leidenalg',), SEURAT)
SNN_CLUSTERS_LEIDEN_IGRAPH = ('Cells were clustered on the weighted shared-nearest-neighbour graph '
                              'with a port of Seurat FindClusters Leiden (leiden_method igraph), '
                              'igraph Leiden optimising modularity', ('igraph',), SEURAT)
# find_subclusters(route='seurat'): Seurat FindSubCluster on the induced SNN graph.
SUBCLUSTER_SEURAT = ('Selected clusters were subclustered on their induced shared-nearest-neighbour '
                     'graph with a port of Seurat FindSubCluster', (), SEURAT)
# run_samples_clustering(route='scanpy'): sc_clustering._run_clustering route.
_SCANPY_ROUTE = {'leiden': ('the Leiden algorithm', ('scanpy', 'igraph', 'umap-learn')),
                 'leiden_leidenalg': ('the Leiden algorithm (leidenalg, the Scanpy default flavour)',
                                      ('scanpy', 'leidenalg', 'umap-learn')),
                 'louvain': ('igraph multilevel Louvain community detection',
                             ('scanpy', 'igraph', 'umap-learn')),
                 'louvain_vtraag': ('the Louvain algorithm of the louvain package (the Scanpy '
                                    'default vtraag flavour)', ('scanpy', 'louvain', 'umap-learn'))}
_SEURAT_ROUTE = {'louvain_mlr': 'Louvain with multilevel refinement', 'slm': 'SLM',
                 'leiden': 'Leiden, with leidenalg on the unweighted graph',
                 'leiden_igraph': 'Leiden, with igraph on the weighted graph'}


def _samples_clustering(params):
    method = params.get('cluster_method')
    if params.get('route') == 'scanpy':
        what, packages = _SCANPY_ROUTE.get(method, _SCANPY_ROUTE['leiden'])
        return (f'Cells were clustered on a Scanpy k-nearest-neighbour graph with {what} over a '
                'grid of resolutions, and a UMAP embedding was computed with Scanpy', packages, ())
    if method == 'leiden' and params.get('leiden_method') in (None, 'igraph'):
        method = 'leiden_igraph'
    if method in _SEURAT_ROUTE:
        return ('Cells were clustered with ports of Seurat FindNeighbors (shared-nearest-neighbour '
                f'graph) and FindClusters ({_SEURAT_ROUTE[method]}, over a grid of resolutions), and '
                'a UMAP embedding was computed following Seurat RunUMAP',
                ('umap-learn', 'leidenalg') if method == 'leiden'
                else ('umap-learn', 'igraph') if method == 'leiden_igraph' else ('umap-learn',), SEURAT)
    return None


def _subcluster_rerun(params):
    """rerun_subclustering: the integration and clustering sentences of its route, in one."""
    if params.get('route') == 'scanpy':
        integration, integration_packages, integration_refs = SAMPLE_INTEGRATION_SCANPY
        integration = integration.replace('Samples were merged and processed with',
                                          'Cells of the selected groups were taken as a new object '
                                          'and processed again with')
    else:
        integration, integration_packages, integration_refs = TEMPLATES['sample_integration']
        integration = integration.replace('Samples were merged and processed following',
                                          'Cells of the selected groups were taken as a new object '
                                          'and processed again following')
    clustering = _samples_clustering(params) or TEMPLATES['samples_clustering']
    text = integration + '; ' + clustering[0].replace('Cells were clustered', 'they were then clustered', 1)
    packages = tuple(dict.fromkeys(integration_packages + clustering[1]))
    refs = tuple(dict.fromkeys(integration_refs + clustering[2]))
    return text, packages, refs


def _flavour_template(category, params):
    """Opening for a non-default flavour of ``category``, else None."""
    if category == 'normalisation' and params.get('route') == 'seurat':
        return NORMALISATION_SEURAT
    if category == 'scaling' and params.get('route') == 'seurat':
        return SCALING_SEURAT
    # HVG route 'seurat' is vst (Scanpy seurat_v3). The consensus needs a batch column.
    if (category == 'hvg' and params.get('batch_combine') == 'seurat'
            and params.get('batch_column') is not None):
        return HVG_SEURAT_CONSENSUS
    if category == 'hvg' and params.get('route') == 'seurat':
        return HVG_SEURAT_V3
    if category == 'harmony' and params.get('backend') == 'harmony_r':
        return HARMONY_R
    if category == 'leiden' and params.get('cluster_method') == 'louvain':
        return TEMPLATES['louvain']  # igraph multilevel Louvain, not Scanpy Leiden
    if category == 'leiden' and params.get('cluster_method') == 'louvain_vtraag':
        return LOUVAIN_VTRAAG
    if category == 'leiden' and params.get('cluster_method') == 'leiden_leidenalg':
        return LEIDEN_LEIDENALG
    if category == 'snn_clusters' and params.get('cluster_method') == 'leiden':
        if params.get('leiden_method') in (None, 'igraph'):
            return SNN_CLUSTERS_LEIDEN_IGRAPH
        return SNN_CLUSTERS_LEIDEN
    if category == 'subcluster' and params.get('route') == 'seurat':
        return SUBCLUSTER_SEURAT
    if category == 'sample_integration' and params.get('route') == 'scanpy':
        return SAMPLE_INTEGRATION_SCANPY
    if category == 'samples_clustering':
        return _samples_clustering(params)
    if category == 'subcluster_rerun':
        return _subcluster_rerun(params)
    if category == 'ambient_removal' and params.get('method') == 'decontx':
        return AMBIENT_REMOVAL_DECONTX
    if category == 'ambient_removal' and params.get('contamination') is not None:
        return AMBIENT_REMOVAL_FIXED
    if category == 'sample_import' and params.get('platform') != '10x_chromium':
        return SAMPLE_IMPORT_SPATIAL
    return None

# category -> execution parameters (otherwise plumbing) that change the numerical
# result of that method; stated with their effective value like key parameters.
RESULT_AFFECTING = {
    'cnv': ('chunk_size',),  # infercnvpy applies dynamic_threshold per chunk of cells
    # scale_source: CCA anchors use that (e.g. regressed) scale.data instead of a recomputation.
    'seurat_integration': ('scale_source',),
    # sctransform_seurat: chunk_size/max_dense_bytes are bitwise result-invariant (tested).
}

# Storage, input/output and execution switches: kept in the history but never
# stated in the Methods text. Matched by exact name or by suffix.
PLUMBING_NAMES = frozenset({
    'source', 'layer', 'key_added', 'overwrite', 'inplace', 'copy', 'set_x',
    'verbose', 'show', 'progress', 'save', 'ax', 'return_type', 'return_table',
    'path', 'paths', 'filename', 'output', 'output_h5ad', 'output_key', 'result_key',
    'neighbors_key', 'graph_key', 'nhoods_key', 'transition_key', 'coordinate_key', 'umap_key',
    'reduction_name', 'cluster_prefix', 'output_prefix', 'metadata_prefix', 'prefix', 'suffix',
    'counts_layer', 'data_layer', 'scale_layer', 'partition_column',
    'size_factor_column', 'output_column', 'identity_column',
    'n_jobs', 'batch_size', 'chunk_size', 'timeout',
    'rscript', 'cellranger', 'samtools', 'star', 'run', 'store_ranks',
    'memory_gb', 'total_memory_gb', 'bam_sort_memory_gb', 'memory_budget_mb',
    'max_memory_bytes', 'max_dense_bytes',
    'allow_dense', 'max_values', 'raw',
})
PLUMBING_SUFFIXES = ('_dir', '_path', '_paths', '_file', '_source', '_layer')


def is_plumbing(name):
    """True for storage/IO/execution parameters that the Methods text omits."""
    return name in PLUMBING_NAMES or name.endswith(PLUMBING_SUFFIXES)

_MAX_SHOWN = 12
_MAX_VALUE = 80


def _value(value):
    """Python-literal text of a decoded parameter value.

    True/False/None, quoted strings, lists and dicts (sorted keys) as Python
    literals; floats with at most 6 significant digits (10000.0 -> 10000,
    0.06666666666666667 -> 0.0666667); integers unchanged.
    """
    if value is None or isinstance(value, (bool, str)):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, '.6g')
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(_value(v) for v in value) + ']'
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: str(item[0]))
        return '{' + ', '.join(f'{_value(str(k))}: {_value(v)}' for k, v in items) + '}'
    return repr(value)


def _is_data_summary(value):
    """True for a recorded data summary ('<AnnData 2x2>') or a dict/list of them (sample dicts)."""
    if isinstance(value, str):
        return value.startswith('<')
    items = list(value.values()) if isinstance(value, dict) else value if isinstance(value, list) else None
    return bool(items) and all(isinstance(v, str) and v.startswith('<') for v in items)


def _parameters(params, defaults, key_names):
    """Key parameters (effective values) first, then other explicit method parameters.

    Plumbing names are omitted unless listed in ``key_names`` (result-affecting
    execution parameters from ``RESULT_AFFECTING``).
    """
    names = [n for n in key_names if n in params or (n in defaults and defaults[n] is not None)]
    names += sorted(n for n in params if n not in names)
    shown = []
    for name in names:
        if is_plumbing(name) and name not in key_names:
            continue
        value = params[name] if name in params else defaults[name]
        if _is_data_summary(value):
            continue  # data/object summaries carry no method parameter
        text = _value(value)
        if len(text) > _MAX_VALUE:
            text = f'({len(value)} values)' if isinstance(value, (list, dict)) else text[:_MAX_VALUE] + '...'
            shown.append(f'{name} {text}' if text.startswith('(') else f'{name}={text}')
        else:
            shown.append(f'{name}={text}')
    if len(shown) > _MAX_SHOWN:
        shown = shown[:_MAX_SHOWN] + [f'{len(shown) - _MAX_SHOWN} further parameters']
    return shown


def _join(items):
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _package(name, versions):
    return f'{PACKAGE_NAMES.get(name, name)} {versions[name]}'


# Seurat FindAllMarkers test.use -> wording; None is the default ('wilcox').
_SEURAT_MARKER_TESTS = {'wilcox': 'Wilcoxon', 't': 'Welch t-test',
                        'LR': 'logistic-regression likelihood-ratio test'}


def _marker_opening(params):
    if params.get('route') == 'scanpy':
        return ('Cluster marker genes were identified with Scanpy rank_genes_groups (Wilcoxon, '
                'one-vs-rest, cell-level)', ('scanpy',), ())
    test = params.get('test')
    test = 'wilcox' if test is None else str(test)
    return (f'Cluster marker genes were identified with a port of Seurat FindAllMarkers '
            f'({_SEURAT_MARKER_TESTS.get(test, test)}, one-vs-rest, cell-level)', (), SEURAT)


def _category(function, params):
    if function in MARKER_FUNCTIONS:
        return 'markers'
    routes = ROUTED.get(function.removeprefix('sctidy_object.'))
    if routes is not None and params.get('route') in routes:
        return routes[params['route']]
    return CATEGORY.get(function)


def _template(function, params):
    if function in MARKER_FUNCTIONS:
        return _marker_opening(params)
    category = _category(function, params)
    if category == 'pseudobulk_de' and params.get('method') == 'edger_qlf':
        return PSEUDOBULK_DE_EDGER
    if category == 'milo_da' and _milo_edger(params):
        return MILO_DA_EDGER
    flavour = _flavour_template(category, params)
    if flavour is not None:
        return flavour
    return TEMPLATES[category] if category is not None else None


def _milo_edger(params):
    """run_milo_da with solver='edger' and no random intercept in the design."""
    return params.get('solver') == 'edger' and '|' not in str(params.get('design', ''))


# Workflow profile (sctidy.core._workflow.WORKFLOWS) -> what it chose for steps left on defaults.
WORKFLOW_DESCRIPTIONS = {
    'sctidy': 'the Seurat route, with Leiden clustering of the weighted shared-nearest-neighbour graph',
    'seurat_default': "the Seurat route with Seurat's default Louvain clustering",
    'scanpy_default': 'the Scanpy route',
}


# Bookkeeping calls stated by the opening sentence instead of a step sentence.
NOT_A_STEP = frozenset({'set_workflow', 'sctidy_object.set_workflow'})


def _workflow_sentence(entries):
    used = []
    for entry in entries:
        defaults = entry.get('defaults') if isinstance(entry.get('defaults'), dict) else {}
        name = defaults.get('workflow')
        if isinstance(name, str) and name in WORKFLOW_DESCRIPTIONS and name not in used:
            used.append(name)
    if not used:
        return None
    if len(used) == 1:
        return (f"Steps whose route was not set explicitly followed the scTidy workflow "
                f"'{used[0]}' ({WORKFLOW_DESCRIPTIONS[used[0]]}).")
    listed = _join([f"'{name}' ({WORKFLOW_DESCRIPTIONS[name]})" for name in used])
    return f'Steps whose route was not set explicitly followed the scTidy workflows {listed}.'


def compose(entries, species=None):
    """Return the Methods text for history entries (dicts with parsed params/defaults/versions).

    ``species`` (the object's recorded species, or None) is stated after the opening sentence.

    ``call`` (optional) is the name to describe, e.g. the module function a
    facade delegates to; ``function`` is the recorded name.
    """
    cited, paragraphs = {}, []
    seen = set()

    def citation_suffix(references):
        marks = [str(cited.setdefault(ref, len(cited) + 1)) for ref in references]
        return f' [{", ".join(marks)}]' if marks else ''
    sctidy_versions = sorted({str(e['versions'].get('sctidy')) for e in entries
                              if isinstance(e.get('versions'), dict) and e['versions'].get('sctidy')})
    anndata_versions = sorted({str(e['versions'].get('anndata')) for e in entries
                               if isinstance(e.get('versions'), dict) and e['versions'].get('anndata')})
    if not entries:
        paragraphs.append('No analysis steps are recorded.')
    else:
        opening = 'Analyses were performed in Python with scTidy'
        if sctidy_versions:
            opening += ' ' + _join(sctidy_versions)
        if anndata_versions:
            opening += f' on AnnData {_join(anndata_versions)} objects'
        workflow = _workflow_sentence(entries)
        if species is not None:
            opening += (f'. Species-dependent gene patterns, gene lists and annotation resources were '
                        f'those of {species}')
        paragraphs.append(opening + '.' + (' ' + workflow if workflow else ''))
    for entry in entries:
        called = str(entry.get('function', ''))
        # Facade calls are described by the public module function they delegate to.
        function = str(entry.get('call') or called)
        if called in NOT_A_STEP or function in NOT_A_STEP:
            continue
        if called == 'untracked_modification' or entry.get('native'):
            # native AnnData edits and sctidy_object.native() calls (sctidy.core._native)
            from sctidy.core import _native
            if called == 'untracked_modification':
                sentences, references = _native.untracked_sentences(entry)
            else:
                sentence, references = _native.native_sentence(entry)
                sentences = [sentence + '.']
            suffix = citation_suffix(references)
            if suffix:
                sentences[-1] = sentences[-1][:-1] + suffix + '.'
            # Keep every native edit, even when two edits have identical prose.
            paragraph = ' '.join(sentences)
            paragraphs.append(paragraph)
            seen.add(paragraph)
            continue
        params = entry.get('params') if isinstance(entry.get('params'), dict) else {}
        defaults = entry.get('defaults') if isinstance(entry.get('defaults'), dict) else {}
        versions = entry.get('versions') if isinstance(entry.get('versions'), dict) else {}
        effective = {**defaults, **params}
        template = _template(function, effective)
        if template is None and function != called:
            template = _template(called, effective)
        category = _category(function, effective) or _category(called, effective)
        if template is None:
            sentence = f'The scTidy function {function} was applied'
            packages, references = (), ()
        else:
            sentence, packages, references = template
        # Only backends whose version was recorded for this step are named.
        tools = [_package(p, versions) for p in packages if versions.get(p)]
        call = f'scTidy {function}' + (f'; {", ".join(tools)}' if tools else '')
        sentence += f' ({call})' if template is not None else (f' ({", ".join(tools)})' if tools else '')
        keys = KEY_PARAMETERS.get(category, ())
        if category == 'pseudobulk_de' and effective.get('method') == 'edger_qlf':
            keys = PSEUDOBULK_DE_EDGER_KEYS
            defaults = {k: v for k, v in defaults.items() if k not in ('min_samples', 'alpha')}
        elif category == 'ambient_removal' and effective.get('method') == 'decontx':
            keys = AMBIENT_DECONTX_KEYS
            defaults = {k: v for k, v in defaults.items()
                        if k not in ('soup_range', 'contamination', 'estimate_arguments')}
        elif category == 'milo_da' and _milo_edger(effective):
            keys = MILO_DA_EDGER_KEYS
            defaults = {k: v for k, v in defaults.items() if k not in ('reml', 'max_iter', 'tol')}
        for name, value in ROUTE_DEFAULTS.get(category, {}).items():
            if name in params and params[name] is None:
                params = {**params, name: value}
            elif name not in params and defaults.get(name) is None:
                defaults = {**defaults, name: value}
        if category == 'sample_import' and effective.get('platform') == '10x_chromium':
            # min_cells/min_features None: 3/200 for the filtered matrix, 0 for the raw one
            raw = effective.get('matrix') == 'raw'
            for name, value in (('min_cells', 3), ('min_features', 200)):
                if name in params and params[name] is None:
                    params = {**params, name: 0 if raw else value}
                elif name not in params and defaults.get(name, 0) is None:
                    defaults = {**defaults, name: 0 if raw else value}
        shown = _parameters(params, defaults, keys + RESULT_AFFECTING.get(category, ()))
        explicit = [n for n, v in params.items() if not _is_data_summary(v)]
        if shown:
            sentence += ' with ' + _join(shown)
        elif not explicit:
            sentence += ' with default parameters'
        # otherwise only storage/IO parameters were passed: no parameter clause
        paragraph = sentence + citation_suffix(references) + '.'
        if paragraph not in seen:
            seen.add(paragraph)
            paragraphs.append(paragraph)
    lines = ['\n\n'.join(paragraphs), '', 'References', '']
    if cited:
        lines.extend(f'[{i}] {REFERENCES[r][0]}.' for i, r in enumerate(cited, 1))
    else:
        lines.append('No literature references are registered for the recorded steps.')
    return '\n'.join(lines) + '\n'
