# SingleR 2.16.0-derived single-reference annotation port

Modules: `sctidy/sc_singler.py` (`run_singler`) and `sctidy/_singler_core.py`.
They are a native Python port of the single-reference path of the Bioconductor
package SingleR 2.16.0 (`SingleR`, `trainSingleR`, `classifySingleR`,
`getClassicMarkers`, `.get_genes_by_de`, `pruneScores`, `getDeltaFromMedian`) and of the C++ header
libraries that SingleR calls through assorthead 1.8.0. No R runtime is used; R
is only the test oracle (`tests/annotation/test_singler_r_oracle.py`). See docs/SINGLER.md.

## Upstream sources and licences

| Upstream | Version | Licence | Files here | Ported parts |
| --- | --- | --- | --- | --- |
| SingleR (Bioconductor; Dvir Aran, Aaron Lun, Daniel Bunis, Jared Andrews, Friederike Duendar) | 2.16.0 | GPL-3 | `SINGLER-DESCRIPTION`, `GPL-3.txt` | R code of `SingleR`, `trainSingleR` (`.identify_genes`, `.build_index`, label/NA handling, `.to_clean_matrix` missing-value rows), `classifySingleR` (`.classify_internals`), `pruneScores`, `getDeltaFromMedian` |
| singlepp (in assorthead) | v3.2.0 | MIT | `LICENSE-singlepp` | `scaled_ranks.hpp`, `l2.hpp`, `correlations_to_score.hpp`, `find_best_and_delta.hpp`, `fill_labels_in_use.hpp`, `annotate_cells_single.hpp` (`FineTuneSingle`), `subset_to_markers.hpp`, `SubsetRemapper.hpp`, `train_single.hpp`, `build_reference.hpp` (order statistics of the exact neighbour search) |
| singler_classic_markers (in assorthead) | v0.2.0 | MIT | `LICENSE-singler_classic_markers` | `number.hpp` (`default_number`), `choose.hpp`, `scan.hpp`, `queue.hpp` |
| scran_markers (in assorthead) | v0.4.0 | MIT | `LICENSE-scran_markers` | `auc.hpp` (`compute_pairwise_auc` without threshold), `scan_matrix.hpp` (zero counting, `process_auc_for_rows_block_mean`), `score_markers_best.hpp` (single-block AUC queues, `threshold_auc = 0.5`), as called by scrapper 1.8.0 (MIT) `scoreMarkers(all.pairwise = de.n)` for `de.method = "wilcox"` |
| scran_blocks (in assorthead) | v0.1.4 | MIT | `LICENSE-scran_blocks` | `block_weights.hpp` (`compute_variable_weight`, bounds 0 and 1000) |
| topicks (in assorthead) | v0.2.2 | MIT | `LICENSE-topicks` | `TopQueue.hpp` (bound, tie and NaN rules of the marker queues) |
| quickstats (in assorthead) | v0.2.1 | MIT | `LICENSE-quickstats` | `median.hpp`, `utils.hpp` (`interpolate`) |
| tatami_stats (in assorthead) | v3.1.0 | MIT | `LICENSE-tatami_stats` | `median.hpp` (row medians used by `getDeltaFromMedian`) |
| scran_aggregate (in assorthead) | v0.4.1 | MIT | `LICENSE-scran_aggregate` | `aggregate_across_cells.hpp` (cluster sums used by `SingleR(clusters=)` through scrapper 1.8.0 `aggregateAcrossCells`) |
| assorthead (Bioconductor) | 1.8.0 | MIT + file LICENSE | `ASSORTHEAD-DESCRIPTION`, `ASSORTHEAD-LICENSE` | container of the headers above (component versions from its `manifest.csv`) |

The MIT notices of the header libraries must be retained with the port. The
port as a whole is distributed under GPL-3 (SingleR's licence, also scTidy's);
`GPL-3.txt` is identical to the top-level `LICENSE`.

Sources were read from the installed packages of the R 4.6.2 oracle
environment (R 4.6.2, Bioconductor 3.24):
SingleR 2.16.0, scrapper 1.8.0 and assorthead 1.8.0.

Citation: Aran D, Looney AP, Liu L, et al. Reference-based analysis of lung
single-cell sequencing reveals a transitional profibrotic macrophage. Nat
Immunol 20, 163-172 (2019). doi:10.1038/s41590-018-0276-y

This notice is not a legal opinion.
