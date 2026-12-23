# scTidy documentation

Index of the pages in `docs/`. Every public function, its parameters and its return value are in
[FUNCTIONS.md](FUNCTIONS.md); public signatures are defined by the AST-generated
[api_manifest.json](api_manifest.json).

## Start here

- [Design and data contracts](DESIGN.md)
- [What scTidy adds for everyday analysis](EASE_OF_USE.md)
- [Basic mainline, step by step](BASIC_MAINLINE.md)
- [sctidy_object and import](OBJECT_IMPORT.md)
- [Analysis routes (`set_workflow`, `route=`)](ROUTES.md)
- [Function reference](FUNCTIONS.md)
- [Tidy verbs on sctidy_object](TIDY_VERBS.md)
- [Analysis history and Methods text](ANALYSIS_HISTORY.md)
- [Sample workflow capabilities, checks and benchmarks](CAPABILITY_EVIDENCE.md)
- [Dependencies and tested environment](DEPENDENCIES.md)
- [Validation against reference implementations](VALIDATION.md)
- [Benchmarks: agreement with R, speed and memory](BENCHMARKS.md)
- [Reference agreement checks (stored R outputs)](REFERENCE_RESULTS.md)
- [Resource layer: bundled, downloadable and license-gated files](RESOURCES.md)

## API conventions

- [API semantics notes](API_REFERENCE.md)
- [Semantics of common functions](COMMON_API_SEMANTICS.md)
- [Python API conventions and R documentation mapping](API_CONVENTIONS.md)
- [Python API parameter decisions](API_PARAMETER_DECISIONS.md)
- [Python / R API inventory](PYTHON_R_API_INVENTORY.md)

## Input, FASTQ and gene identifiers

- [FASTQ to counts and velocity input (Cell Ranger / STARsolo)](FASTQ_WORKFLOW.md)
- [FASTQ resource budgets](FASTQ_RESOURCES.md)
- [Basic input check](SC_INPUT_CHECK.md)
- [Raw-droplet cell calling](DROPLET_CELL_CALLING.md)
- [Split by sample](SPLIT_BY_SAMPLE.md)
- [Feature annotation](SC_FEATURE_ANNOTATION.md)
- [Offline gene annotation database](GENE_ANNOTATION_DB.md)
- [Human–mouse gene conversion (MGI)](GENE_HOMOLOGY.md)
- [Bulk gene-ID renaming](GENE_ID_RENAMING.md)

## Quality control

- [Per-cell counts QC (`calculate_qc`)](CALCULATE_QC.md)
- [Cell filtering (`filter_qc`)](FILTER_QC.md)
- [Composed cell and feature QC](QC_COMPOSITION.md)
- [Ambient RNA estimation and correction](AMBIENT_RNA.md)
- [scDblFinder-style doublet scoring](SCDBLFINDER.md)
- [Scrublet](SCRUBLET.md)

## Integration, clustering and markers

- [Sample integration and clustering workflow](SAMPLE_INTEGRATION_WORKFLOW.md)
- [Scanpy clustering route](CLUSTERING_WORKFLOW.md)
- [Harmony integration](HARMONY_INTEGRATION.md)
- [Seurat CCA/RPCA integration](SEURAT_INTEGRATION.md)
- [fastMNN / reducedMNN](FASTMNN.md)
- [Subclustering](SUBCLUSTER_WORKFLOW.md)
- [Clustering resolution overlay](CLUSTREE_OVERLAY.md)
- [Clustree overlay and cell-level AUC heatmap](CLUSTREE_AUC_PLOTTING.md)
- [Cluster markers](MARKERS.md)
- [Marker similarity](MARKER_SIMILARITY.md)
- [Feature CV statistics](FEATURE_STATISTICS.md)

## Annotation and label transfer

- [Marker inspection to manual annotation](MARKER_ANNOTATION_WORKFLOW.md)
- [SingleR](SINGLER.md)
- [MetaNeighbor label replicability](METANEIGHBOR.md)
- [CellTypist cell annotation](CELLTYPIST.md)
- [Hierarchical consensus of label predictions](CONSENSUS_LABELS.md)
- [Exact cell-label transfer](ANNOTATION_TRANSFER.md)
- [Anchor label transfer (Seurat)](ANCHOR_TRANSFER.md)
- [Predictive label transfer](LABEL_PREDICTION.md)
- [Reference mapping and label prediction](REFERENCE_MAPPING.md)
- [Reference mapping validation](REFERENCE_MAPPING_VALIDATION.md)

## Scores and expression

- [UCell scoring](UCELL_SCORING.md)
- [EMT scoring](EMT_SCORING.md)
- [Maturity index and developmental age](MATURITY.md)
- [GSVA](GSVA.md)
- [Gene-set score correlation](GENE_SCORE_CORRELATION.md)
- [Descriptive expression comparison](EXPRESSION_COMPARISON.md)
- [Combined expression violin](EXPRESSION_VIOLIN.md)
- [CNV inference](CNV_INFERENCE.md)

## Sample-level inference and differential expression

- [From annotation to sample-level inference](SAMPLE_INFERENCE.md)
- [Complex-design pseudobulk DE](PSEUDOBULK_DESIGN.md)
- [Bulk limma](BULK_LIMMA.md)
- [edgeR quasi-likelihood](EDGER_QL.md)
- [Seurat 6 sample-level ports](SEURAT6_SAMPLE_LEVEL.md)
- [Sample-level differential abundance](SAMPLE_DIFFERENTIAL_ABUNDANCE.md)
- [Milo neighbourhood differential abundance](MILO.md)

## Enrichment

- [KEGG/GO over-representation and local gene sets](OVERREPRESENTATION.md)
- [Preranked GSEA](PRERANKED_GSEA.md)

## Trajectory, velocity and time course

- [Graph trajectory functions](TRAJECTORY.md)
- [Trajectory input](TRAJECTORY_INPUT.md)
- [Patient-aware trajectory statistics](TRAJECTORY_SAMPLE_STATISTICS.md)
- [Slingshot](SLINGSHOT.md)
- [Monocle 2: preprocessing, DDRTree and ordering](MONOCLE2_PYTHON_CORE.md)
- [Monocle 2 extensions](MONOCLE2_EXTENSIONS.md)
- [DDRTree](DDRTREE.md)
- [Monocle 3 preprocessing, reduction and clustering](monocle3_preprocessing.md)
- [Monocle 3 alignment](monocle3_alignment.md)
- [Monocle 3 statistics](MONOCLE3_STATISTICS.md)
- [Pseudotime composition](PSEUDOTIME_COMPOSITION.md)
- [RNA velocity](VELOCITY_ANALYSIS.md)
- [CellRank](CELLRANK.md)
- [Fuzzy c-means time course](TIMECOURSE.md)

## Regulons

- [AUCell inference](REGULON_INFERENCE.md)
- [pySCENIC regulon activity tables](REGULON_ANALYSIS.md)
- [Regulon target edges and ORA](REGULON_ANNOTATION.md)
- [Regulon reference resources](REGULON_RESOURCES.md)
- [Regulon condition response and elastic net](REGULON_RESPONSE_AND_ENET.md)
- [Regulon pseudotime and evidence](REGULON_PSEUDOTIME.md)

## Cell–cell communication

- [CellChat](CELLCHAT.md)
- [CellPhoneDB](CELLPHONEDB.md)
- [NicheNet](NICHENET.md)

## Spatial

- [Spatial platform IO](SPATIAL_WORKFLOW.md)
- [Spatial SCT](SPATIAL_SCT.md)
- [Spatially variable features (markvariogram)](SPATIAL_VARIABLE_FEATURES.md)
- [Spatial neighbourhood statistics](SPATIAL_NEIGHBORHOOD_STATISTICS.md)
- [Spatial niches](SPATIAL_NICHE.md)
- [BANKSY](BANKSY.md)
- [RCTD deconvolution](SPATIAL_RCTD.md)
- [Spatial plotting](SPATIAL_PLOTTING.md)

## Plotting

- [R plotting migration notes](R_PLOT_MIGRATION.md)

## Implementation records

- [Compatibility backlog from real public data](COMPATIBILITY_BACKLOG.md)
- [Module layers](MODULE_LAYERS.md)
- [Internal dependencies and stability boundaries](INTERNAL_DEPENDENCIES.md)
- [Built-in FCM backend](INTERNAL_FCM.md)
- [Built-in Harmony source closure](INTERNAL_HARMONY.md)
- [Gaussian cubic-shrinkage GAM replacement](ALGORITHMIC_REPLACEMENT_GAM.md)
- Clean-room specifications: [glmnet](cleanroom/glmnet/SPEC.md), [kernel PLS](cleanroom/kernelpls/SPEC.md),
  [SoupX](cleanroom/soupx/SPEC.md)
