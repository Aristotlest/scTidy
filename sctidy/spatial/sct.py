"""Explicit sctransform 0.4.3 nb_offset-compatible spatial preprocessing."""
import copy
import numpy as np
from scipy import sparse
from sctidy.core._adata_utils import _counts
from sctidy.core.single_cell import _validate
from sctidy._kernels.sct_kernels import _fit_library
from sctidy._kernels.sct_glmgampoi_design import (
    _batch_design,
    _predictor_matrix,
)
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['sctransform_nb_offset', 'sctransform_nb',
           'sctransform_glmgampoi_offset', 'sctransform_v2',
           'sctransform_glmgampoi', 'sctransform_nb_theta_given']


@sctidy_io
@single_threaded
def sctransform_glmgampoi(adata, *, source=None, library_column, predictors, covariates,
                          random_seed, min_cells=5, n_cells=None, n_genes=2000,
                          theta_regularization="od_factor", bw_adjust=3,
                          min_variance="umi_median", res_clip_range=None, scale_factor=None,
                          nonreg_predictors=(), do_regularize=True, exclude_poisson=True,
                          residual_type='pearson', return_corrected_umi=True,
                          as_is=False, do_round=True, do_pos=True,
                          gmean_eps=1, use_geometric_mean=True,
                          use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False,
                          batch_column=None, max_dense_bytes=4294967296):
    """Copy-only SCT with free log10-depth slope and explicit NB predictors.

    batch_column names an explicit categorical obs column for source batch-specific
    intercepts/slopes; libraries remain isolated. See the bounded batch contract
    in docs/SPATIAL_SCT.md; fixed-control batch raw combinations are rejected.

    predictors are regularized upstream latent_var terms in the NB design;
    covariates enter only OLS after clipping. nonreg_predictors names distinct
    numeric latent_var_nonreg terms: full-cell fixed-theta NB with fitted
    regularized logMu offset, separate intercept and coefficients. Correction
    target means use regularized terms only. Defaults use all cells and up to 2000 fitting genes;
    None explicitly selects all. do_regularize=False forces all candidate genes
    without SCT smoothing/outlier replacement; glm_gp mean-trend refits remain.
    exclude_poisson=False includes Poisson candidates with source theta cap.
    Defaults: exclude_poisson=True, od_factor smoothing,
    umi_median floor by default; no runtime R or scientific fallback.
    theta_regularization, bw_adjust, min_variance, res_clip_range and scale_factor
    follow the bounded option contract in docs/SPATIAL_SCT.md.
    Corrected UMI references each NB predictor and log10 depth at its median.
    residual_type selects pearson/deviance/none. Deviance/none require explicit
    return_corrected_umi=False; none creates no residual/correction layers.
    Correction as_is retains per-cell regularized targets; scale_factor then
    overrides depth. do_round/do_pos independently control derived values.
    gmean_eps/use_geometric_mean select full-library gene abundance for actual
    density sampling and SCT regularization, not depth. Epsilon must be positive
    finite real. fix_intercept/fix_slope select source fixed-Mu CR raw fitting
    (no extra predictors), then requested replacements after SCT smoothing.
    Geometric fixed offsets use eps=1 independently of gmean_eps.
    Counts, X, raw, axes and spatial metadata are preserved in an AnnData copy.

    Parameters
    ----------
    adata : required
        Input AnnData; not modified (a copy is returned).
    source : default None
        Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when present.
        Its feature axis must equal ``var_names``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    library_column : required
        ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
        library is fitted independently.
    predictors : required
        Explicit list of unique obs columns used as regularized NB design (latent_var) terms.
        Numeric or explicit categorical (treatment contrasts); categorical predictors require
        ``as_is=True`` or ``return_corrected_umi=False``.
    covariates : required
        Explicit list of unique finite numeric obs columns used only in the post-clipping OLS (not
        NB predictors); ``[]`` disables the OLS.
    random_seed : required
        Unsigned 32-bit integer seed for sampling.
    min_cells : default 5
        Positive integer; genes must be detected in at least this many cells to be fitted.
    n_cells : default None
        Positive integer number of cells sampled for fitting, or ``None`` for all.
    n_genes : default 2000
        Positive integer number of fitting genes, or ``None`` for all.
    theta_regularization : default 'od_factor'
        ``'od_factor'`` or ``'log_theta'``.
    bw_adjust : default 3
        Bandwidth multiplier for SCT smoothing; finite and > 0.
    min_variance : default 'umi_median'
        Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
        number (finite or ``-Inf``).
    res_clip_range : default None
        ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
    scale_factor : default None
        ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target; requires
        ``return_corrected_umi=True``.
    nonreg_predictors : default ()
        List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
        treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu offset;
        must not overlap predictors, covariates or reserved names.
    do_regularize : default True
        Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate genes.
    exclude_poisson : default True
        Bool; ``False`` keeps Poisson candidates and caps their theta at the fitted mean / 1e-4
        (without ``batch_column``, the cap is skipped when ``fix_intercept`` or ``fix_slope`` is
        set).
    residual_type : default 'pearson'
        ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
        ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and rejects
        covariates or explicit clipping.
    return_corrected_umi : default True
        Bool; write ``layers['sct_corrected']``.
    as_is : default False
        Keep per-cell regularized targets when inverting to corrected UMI; requires
        ``return_corrected_umi=True``.
    do_round : default True
        Round derived corrected values; requires ``return_corrected_umi=True``.
    do_pos : default True
        Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
    gmean_eps : default 1
        Positive finite real used with the geometric mean of full-library gene abundance.
    use_geometric_mean : default True
        Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
        regularization.
    use_geometric_mean_offset : default False
        Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
    fix_intercept : default False
        Bool; replace intercepts after SCT smoothing.
    fix_slope : default False
        Bool; replace slopes after SCT smoothing.
    batch_column : default None
        ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no NA)
        for batch-specific intercepts and slopes; incompatible with fix flags and geometric offset;
        cannot overlap predictors, nonreg_predictors or covariates.
    max_dense_bytes : default 4294967296
        Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting; never
        changes results.

    Returns
    -------
    One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
    ``layers['sct_corrected']`` (CSR, when requested) plus metadata under ``uns['sct_<method>']``;
    X, counts, axes and spatial metadata are preserved. Raises if the output layers or any
    ``sct_*`` metadata key already exist.

    Examples
    --------
    >>> from sctidy.spatial.sct import sctransform_glmgampoi
    >>> adata = sctransform_glmgampoi(adata, source='layer:counts', library_column='sample', predictors=[], covariates=['pct_mt'], random_seed=1448145)
    """
    return _sctransform(adata, source=source, library_key=library_column,
                        predictors=predictors, covariates=covariates, seed=random_seed,
                        min_cells=min_cells, method='glmgampoi', n_cells=n_cells, n_genes=n_genes,
                        theta_regularization=theta_regularization, bw_adjust=bw_adjust,
                        min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor,
                        nonreg_predictors=nonreg_predictors,
                        do_regularize=do_regularize, exclude_poisson=exclude_poisson,
                        residual_type=residual_type, return_corrected_umi=return_corrected_umi,
                        as_is=as_is, do_round=do_round, do_pos=do_pos,
                        gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean,
                        use_geometric_mean_offset=use_geometric_mean_offset,
                        fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column,
                        max_dense_bytes=max_dense_bytes)


@sctidy_io
@single_threaded
def sctransform_v2(adata, *, source=None, library_column, covariates, random_seed,
                   min_cells=5, sctransform_version='0.4.3',
                   n_cells=2000, n_genes=2000, theta_regularization="od_factor",
                   bw_adjust=3, min_variance="umi_median", res_clip_range=None, scale_factor=None,
                          nonreg_predictors=(), do_regularize=True, exclude_poisson=True,
                          residual_type='pearson', return_corrected_umi=True,
                          as_is=False, do_round=True, do_pos=True,
                          gmean_eps=1, use_geometric_mean=True,
                          use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False,
                          batch_column=None, max_dense_bytes=4294967296):
    """Native sctransform::vst v2 0.4.3 with actual fitting subsampling.

    Ported from the sctransform 0.4.2 source and validated against 0.4.3
    (v2 outputs are identical between the two releases).

    Explicit batch_column uses source batch-specific FREE depth slopes, not the
    nonbatch fixed offset. Batch schemas must remain identifiable in each library.

    Defaults select up to 2000 cells and 2000 overdispersed fitting genes.
    Python None explicitly means ALL, unlike upstream v2's NULL -> 2000.
    Uniform cells and inverse-density weighted genes use local PCG64 streams;
    equal seeds do not imply R-identical subsets. See sampling diagnostics.
    Fixed-offset CR NB fitting is mandatory. Poisson exclusion is forced TRUE,
    overriding a requested FALSE (requested/effective metadata remain separate).
    do_regularize=False disables SCT smoothing and forces all candidate genes.
    Default od_factor regularization and umi_median floor are configurable;
    explicit -Inf floor becomes umi_median as in upstream v2.
    No R or ordinary-NB fallback exists. nonreg_predictors optionally adds a
    separate full-cell fixed-theta NB mean stage with regularized logMu offset;
    correction target means use regularized coefficients only.
    Clipping sqrt(n_library/30) and post-clipping OLS are facade conventions.
    residual_type selects pearson/deviance/none; non-Pearson requires explicit
    return_corrected_umi=False. none skips layers and rejects OLS/clipping.
    as_is/do_round/do_pos control Pearson-only target inversion; see contract.
    Abundance controls gmean_eps/use_geometric_mean affect actual sampling and
    smoothing, without v2 overrides or changes to full-source depth. Geometric
    offset TRUE requires an explicit fix flag; fixed-intercept replacement
    applies only after active SCT smoothing. v2 does not override fix flags.
    Return one copied AnnData, preserving X, counts, axes and spatial metadata.

    Parameters
    ----------
    adata : required
        Input AnnData; not modified (a copy is returned).
    source : default None
        Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when present.
        Its feature axis must equal ``var_names``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    library_column : required
        ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
        library is fitted independently.
    covariates : required
        Explicit list of unique finite numeric obs columns used only in the post-clipping OLS (not
        NB predictors); ``[]`` disables the OLS.
    random_seed : required
        Unsigned 32-bit integer seed for sampling.
    min_cells : default 5
        Positive integer; genes must be detected in at least this many cells to be fitted.
    sctransform_version : default '0.4.3'
        Only ``'0.4.3'`` is accepted.
    n_cells : default 2000
        Positive integer number of cells sampled for fitting, or ``None`` for all.
    n_genes : default 2000
        Positive integer number of fitting genes, or ``None`` for all.
    theta_regularization : default 'od_factor'
        ``'od_factor'`` or ``'log_theta'``.
    bw_adjust : default 3
        Bandwidth multiplier for SCT smoothing; finite and > 0.
    min_variance : default 'umi_median'
        Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
        number (finite or ``-Inf``).
    res_clip_range : default None
        ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
    scale_factor : default None
        ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target; requires
        ``return_corrected_umi=True``.
    nonreg_predictors : default ()
        List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
        treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu offset;
        must not overlap predictors, covariates or reserved names.
    do_regularize : default True
        Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate genes.
    exclude_poisson : default True
        Bool; ignored for this method: Poisson exclusion is always forced on (the requested value
        is recorded separately in the metadata).
    residual_type : default 'pearson'
        ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
        ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and rejects
        covariates or explicit clipping.
    return_corrected_umi : default True
        Bool; write ``layers['sct_corrected']``.
    as_is : default False
        Keep per-cell regularized targets when inverting to corrected UMI; requires
        ``return_corrected_umi=True``.
    do_round : default True
        Round derived corrected values; requires ``return_corrected_umi=True``.
    do_pos : default True
        Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
    gmean_eps : default 1
        Positive finite real used with the geometric mean of full-library gene abundance.
    use_geometric_mean : default True
        Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
        regularization.
    use_geometric_mean_offset : default False
        Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
    fix_intercept : default False
        Bool; replace intercepts after SCT smoothing.
    fix_slope : default False
        Bool; replace slopes after SCT smoothing.
    batch_column : default None
        ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no NA)
        for batch-specific intercepts and slopes; incompatible with fix flags and geometric offset;
        cannot overlap predictors, nonreg_predictors or covariates.
    max_dense_bytes : default 4294967296
        Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting; never
        changes results.

    Returns
    -------
    One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
    ``layers['sct_corrected']`` (CSR, when requested) plus metadata under ``uns['sct_<method>']``;
    X, counts, axes and spatial metadata are preserved. Raises if the output layers or any
    ``sct_*`` metadata key already exist.

    Examples
    --------
    >>> from sctidy.spatial.sct import sctransform_v2
    >>> adata = sctransform_v2(adata, source='layer:counts', library_column='sample', covariates=[], random_seed=1448145)
    """
    if sctransform_version != '0.4.3':
        raise ValueError("only sctransform_version='0.4.3' is supported (the validated R "
                         "reference; earlier scTidy builds labelled the same estimator '0.4.2')")
    return _sctransform(adata, source=source, library_key=library_column,
                        covariates=covariates, seed=random_seed, min_cells=min_cells,
                        method='v2', n_cells=n_cells, n_genes=n_genes,
                        theta_regularization=theta_regularization, bw_adjust=bw_adjust,
                        min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor,
                        nonreg_predictors=nonreg_predictors,
                        do_regularize=do_regularize, exclude_poisson=exclude_poisson,
                        residual_type=residual_type, return_corrected_umi=return_corrected_umi,
                        as_is=as_is, do_round=do_round, do_pos=do_pos,
                        gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean,
                        use_geometric_mean_offset=use_geometric_mean_offset,
                        fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column,
                        max_dense_bytes=max_dense_bytes)


@sctidy_io
@single_threaded
def sctransform_glmgampoi_offset(adata, *, source=None, library_column, covariates, random_seed,
                                min_cells=5, n_cells=None, n_genes=2000,
                                theta_regularization="od_factor", bw_adjust=3,
                                min_variance="umi_median", res_clip_range=None, scale_factor=None,
                          nonreg_predictors=(), do_regularize=True, exclude_poisson=True,
                          residual_type='pearson', return_corrected_umi=True,
                          as_is=False, do_round=True, do_pos=True,
                          gmean_eps=1, use_geometric_mean=True,
                          use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False,
                          batch_column=None, max_dense_bytes=4294967296):
    """Copy-only bounded SCT; fixed offset only when batch_column is None.

    Explicit categorical batch_column uses the source zero-offset batch branch with
    FREE batch-specific depth slopes. No global intercept or fixed slope exists.

    log(mu)=intercept+log(selected-source depth); slope is fixed at ln(10)
    on log10 depth. Numeric covariates enter only post-clipping OLS; distinct
    nonreg_predictors enter full-cell fixed-theta NB with regularized logMu
    offset, with separate coefficients and a regularized-only correction target. All
    libraries are fitted independently, defaulting to all cells and up to
    2000 fitting genes. None explicitly selects all; sampling uses the named
    random_seed with local library streams. Raw CR NB alpha
    supplies SCT theta; local NB-alpha trend supplies the beta refit. QL
    posterior is not theta and is not consumed. Numerical failures raise
    without NB fallback. Ineligible genes have NaN residuals/zero derived UMI.

    Raw CR alpha uses the exact glmGamPoi 1.26.0 / R 4.6.2 nlminb port (no throughput guarantee).
    max_dense_bytes (default 4 GiB) bounds the dense residual/corrected layers
    (48 bytes per spot-gene entry) before fitting; it never changes numbers.
    do_regularize=False skips SCT smoothing/outlier replacement and forces
    n_genes=None; cell sampling remains. exclude_poisson=False retains Poisson
    candidates with theta capped at fitted mean/1e-4. glm_gp mean trend remains.
    residual_type selects pearson/deviance/none; non-Pearson requires explicit
    return_corrected_umi=False. none skips output layers. as_is/do_round/do_pos
    control Pearson-only target inversion as described in docs/SPATIAL_SCT.md.
    gmean_eps/use_geometric_mean control full-library abundance for actual
    sampling/smoothing, not depth or raw fits. fix_intercept/fix_slope request
    replacement after active SCT smoothing. Geometric offset requires a fix
    flag and affects that fixed intercept (eps=1), never raw offset fitting.

    Parameters
    ----------
    adata : required
        Input AnnData; not modified (a copy is returned).
    source : default None
        Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when present.
        Its feature axis must equal ``var_names``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    library_column : required
        ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
        library is fitted independently.
    covariates : required
        Explicit list of unique finite numeric obs columns used only in the post-clipping OLS (not
        NB predictors); ``[]`` disables the OLS.
    random_seed : required
        Unsigned 32-bit integer seed for sampling.
    min_cells : default 5
        Positive integer; genes must be detected in at least this many cells to be fitted.
    n_cells : default None
        Positive integer number of cells sampled for fitting, or ``None`` for all.
    n_genes : default 2000
        Positive integer number of fitting genes, or ``None`` for all.
    theta_regularization : default 'od_factor'
        ``'od_factor'`` or ``'log_theta'``.
    bw_adjust : default 3
        Bandwidth multiplier for SCT smoothing; finite and > 0.
    min_variance : default 'umi_median'
        Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
        number (finite or ``-Inf``).
    res_clip_range : default None
        ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
    scale_factor : default None
        ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target; requires
        ``return_corrected_umi=True``.
    nonreg_predictors : default ()
        List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
        treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu offset;
        must not overlap predictors, covariates or reserved names.
    do_regularize : default True
        Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate genes.
    exclude_poisson : default True
        Bool; ``False`` keeps Poisson candidates and caps their theta at the fitted mean / 1e-4.
    residual_type : default 'pearson'
        ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
        ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and rejects
        covariates or explicit clipping.
    return_corrected_umi : default True
        Bool; write ``layers['sct_corrected']``.
    as_is : default False
        Keep per-cell regularized targets when inverting to corrected UMI; requires
        ``return_corrected_umi=True``.
    do_round : default True
        Round derived corrected values; requires ``return_corrected_umi=True``.
    do_pos : default True
        Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
    gmean_eps : default 1
        Positive finite real used with the geometric mean of full-library gene abundance.
    use_geometric_mean : default True
        Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
        regularization.
    use_geometric_mean_offset : default False
        Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
    fix_intercept : default False
        Bool; replace intercepts after SCT smoothing.
    fix_slope : default False
        Bool; replace slopes after SCT smoothing.
    batch_column : default None
        ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no NA)
        for batch-specific intercepts and slopes; incompatible with fix flags and geometric offset;
        cannot overlap predictors, nonreg_predictors or covariates.
    max_dense_bytes : default 4294967296
        Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting; never
        changes results.

    Returns
    -------
    One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
    ``layers['sct_corrected']`` (CSR, when requested) plus metadata under ``uns['sct_<method>']``;
    X, counts, axes and spatial metadata are preserved. Raises if the output layers or any
    ``sct_*`` metadata key already exist.

    Examples
    --------
    >>> from sctidy.spatial.sct import sctransform_glmgampoi_offset
    >>> adata = sctransform_glmgampoi_offset(adata, source='layer:counts', library_column='sample', covariates=[], random_seed=1448145)
    """
    return _sctransform(adata, source=source, library_key=library_column,
                        covariates=covariates, seed=random_seed, min_cells=min_cells,
                        method='glmgampoi_offset', n_cells=n_cells, n_genes=n_genes,
                        theta_regularization=theta_regularization, bw_adjust=bw_adjust,
                        min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor,
                        nonreg_predictors=nonreg_predictors,
                        do_regularize=do_regularize, exclude_poisson=exclude_poisson,
                        residual_type=residual_type, return_corrected_umi=return_corrected_umi,
                        as_is=as_is, do_round=do_round, do_pos=do_pos,
                        gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean,
                        use_geometric_mean_offset=use_geometric_mean_offset,
                        fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column,
                        max_dense_bytes=max_dense_bytes)


@sctidy_io
@single_threaded
def sctransform_nb_offset(adata, *, source=None, library_column, covariates, random_seed,
                          min_cells=5):
    """Return a copied AnnData with SCT layers; never overwrite X or counts.

    library_column=None explicitly selects one pooled library. Otherwise fit each
    observed library independently. covariates=[] explicitly disables the
    second-stage OLS. Numeric covariates (e.g. pct_mt) are not NB predictors.
    All eligible genes and cells are fitted, without random subsampling.
    Rejected/undetected genes retain NaN residuals and zero corrected counts.

    Parameters
    ----------
    adata : required
        Input AnnData; not modified (a copy is returned).
    source : default None
        Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when present.
        Its feature axis must equal ``var_names``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    library_column : required
        ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
        library is fitted independently.
    covariates : required
        Explicit list of unique finite numeric obs columns used only in the post-clipping OLS (not
        NB predictors); ``[]`` disables the OLS.
    random_seed : required
        Unsigned 32-bit integer seed; validated and recorded only, since this method does no
        subsampling.
    min_cells : default 5
        Positive integer; genes must be detected in at least this many cells to be fitted.

    Returns
    -------
    One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
    ``layers['sct_corrected']`` (CSR, when requested) plus metadata under ``uns['sct_<method>']``;
    X, counts, axes and spatial metadata are preserved. Raises if the output layers or any
    ``sct_*`` metadata key already exist.

    Examples
    --------
    >>> from sctidy.spatial.sct import sctransform_nb_offset
    >>> adata = sctransform_nb_offset(adata, source='layer:counts', library_column='sample', covariates=[], random_seed=1448145)
    """
    return _sctransform(adata, source=source, library_key=library_column,
                        covariates=covariates, seed=random_seed, min_cells=min_cells,
                        method='nb_offset')


@sctidy_io
@single_threaded
def sctransform_nb(adata, *, source=None, library_column, covariates, random_seed, min_cells=5):
    """Copy-only SCT 0.4.3 nb: MASS free log10-depth slope and theta.

    Regularize intercept, slope and od_factor; exclude Poisson genes from
    smoothing and replace their parameters by the upstream offset rule.
    No glmGamPoi, v2, subsampling or runtime R. Failed numerical fits raise;
    iteration-limit fits warn and retain gene-aligned raw parameters, stage
    counts/limit flags and regularized validity/support in diagnostics. Numerical
    convergence is not goodness of fit. The residual floor, corrected UMI,
    clipping and second-stage OLS match nb_offset.

    Parameters
    ----------
    adata : required
        Input AnnData; not modified (a copy is returned).
    source : default None
        Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when present.
        Its feature axis must equal ``var_names``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    library_column : required
        ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
        library is fitted independently.
    covariates : required
        Explicit list of unique finite numeric obs columns used only in the post-clipping OLS (not
        NB predictors); ``[]`` disables the OLS.
    random_seed : required
        Unsigned 32-bit integer seed; validated and recorded only, since this method does no
        subsampling.
    min_cells : default 5
        Positive integer; genes must be detected in at least this many cells to be fitted.

    Returns
    -------
    One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
    ``layers['sct_corrected']`` (CSR, when requested) plus metadata under ``uns['sct_<method>']``;
    X, counts, axes and spatial metadata are preserved. Raises if the output layers or any
    ``sct_*`` metadata key already exist.

    Examples
    --------
    >>> from sctidy.spatial.sct import sctransform_nb
    >>> adata = sctransform_nb(adata, source='layer:counts', library_column='sample', covariates=['pct_mt'], random_seed=1448145)
    """
    return _sctransform(adata, source=source, library_key=library_column,
                        covariates=covariates, seed=random_seed, min_cells=min_cells,
                        method='nb')


@sctidy_io
@single_threaded
def sctransform_nb_theta_given(adata, *, source=None, library_column, predictors, covariates,
                              random_seed, theta_given, min_cells=5, n_cells=None, n_genes=2000,
                              theta_regularization='od_factor', bw_adjust=3,
                              min_variance='umi_median', res_clip_range=None, scale_factor=None,
                              nonreg_predictors=(), do_regularize=True, exclude_poisson=True,
                              residual_type='pearson', return_corrected_umi=True,
                              as_is=False, do_round=True, do_pos=True,
                              gmean_eps=1, use_geometric_mean=True,
                              use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False,
                          batch_column=None, max_dense_bytes=4294967296):
    """Native source nb_theta_given NB means; one copied AnnData, no fallback.

    batch_column optionally names explicit categories for batch-specific intercepts
    and latent slopes. Exact source IDs and global declared levels are retained.

    theta_given is a numeric Series or mapping keyed by the complete source gene
    axis (positive finite or +Inf). Raw NB mean fitting keeps theta fixed, with
    no dispersion trend or QL conversion. Subsequent SCT regularization DOES
    smooth theta unless do_regularize=False. Extra numeric predictors are
    allowed except with fix flags (source fixed-control dimensions require
    intercept/log_umi only). Fixed flags replace coefficients after smoothing,
    not in the raw fixed-theta fit. No runtime MASS/R or Poisson fallback.

    Parameters
    ----------
    adata : required
        Input AnnData; not modified (a copy is returned).
    source : default None
        Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when present.
        Its feature axis must equal ``var_names``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    library_column : required
        ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
        library is fitted independently.
    predictors : required
        Explicit list of unique obs columns used as regularized NB design (latent_var) terms.
        Numeric or explicit categorical (treatment contrasts); categorical predictors require
        ``as_is=True`` or ``return_corrected_umi=False``.
    covariates : required
        Explicit list of unique finite numeric obs columns used only in the post-clipping OLS (not
        NB predictors); ``[]`` disables the OLS.
    random_seed : required
        Unsigned 32-bit integer seed for sampling.
    theta_given : required
        Numeric Series or mapping keyed by the complete source gene axis; values positive finite or
        ``+Inf`` (not bool). Theta is fixed in the raw fit and still smoothed unless
        ``do_regularize=False``.
    min_cells : default 5
        Positive integer; genes must be detected in at least this many cells to be fitted.
    n_cells : default None
        Positive integer number of cells sampled for fitting, or ``None`` for all.
    n_genes : default 2000
        Positive integer number of fitting genes, or ``None`` for all.
    theta_regularization : default 'od_factor'
        ``'od_factor'`` or ``'log_theta'``.
    bw_adjust : default 3
        Bandwidth multiplier for SCT smoothing; finite and > 0.
    min_variance : default 'umi_median'
        Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
        number (finite or ``-Inf``).
    res_clip_range : default None
        ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
    scale_factor : default None
        ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target; requires
        ``return_corrected_umi=True``.
    nonreg_predictors : default ()
        List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
        treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu offset;
        must not overlap predictors, covariates or reserved names.
    do_regularize : default True
        Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate genes.
    exclude_poisson : default True
        Bool; ``False`` keeps Poisson candidates. The user-supplied ``theta_given`` values are not
        capped.
    residual_type : default 'pearson'
        ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
        ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and rejects
        covariates or explicit clipping.
    return_corrected_umi : default True
        Bool; write ``layers['sct_corrected']``.
    as_is : default False
        Keep per-cell regularized targets when inverting to corrected UMI; requires
        ``return_corrected_umi=True``.
    do_round : default True
        Round derived corrected values; requires ``return_corrected_umi=True``.
    do_pos : default True
        Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
    gmean_eps : default 1
        Positive finite real used with the geometric mean of full-library gene abundance.
    use_geometric_mean : default True
        Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
        regularization.
    use_geometric_mean_offset : default False
        Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
    fix_intercept : default False
        Bool; replace intercepts after SCT smoothing.
    fix_slope : default False
        Bool; replace slopes after SCT smoothing.
    batch_column : default None
        ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no NA)
        for batch-specific intercepts and slopes; incompatible with fix flags and geometric offset;
        cannot overlap predictors, nonreg_predictors or covariates.
    max_dense_bytes : default 4294967296
        Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting; never
        changes results.

    Returns
    -------
    One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
    ``layers['sct_corrected']`` (CSR, when requested) plus metadata under ``uns['sct_<method>']``;
    X, counts, axes and spatial metadata are preserved. Raises if the output layers or any
    ``sct_*`` metadata key already exist.

    Examples
    --------
    >>> from sctidy.spatial.sct import sctransform_nb_theta_given
    >>> adata = sctransform_nb_theta_given(adata, source='layer:counts', library_column='sample', predictors=[], covariates=[], random_seed=1448145, theta_given=gene_theta)
    """
    return _sctransform(adata, source=source, library_key=library_column,
        predictors=predictors, covariates=covariates, seed=random_seed, min_cells=min_cells,
        method='nb_theta_given', theta_given=theta_given, n_cells=n_cells, n_genes=n_genes,
        theta_regularization=theta_regularization, bw_adjust=bw_adjust,
        min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor,
        nonreg_predictors=nonreg_predictors, do_regularize=do_regularize,
        exclude_poisson=exclude_poisson, residual_type=residual_type,
        return_corrected_umi=return_corrected_umi, as_is=as_is, do_round=do_round, do_pos=do_pos,
        gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean,
        use_geometric_mean_offset=use_geometric_mean_offset,
        fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column,
                        max_dense_bytes=max_dense_bytes)


def _sctransform(adata, *, source, library_key, covariates, seed, min_cells, method,
                 theta_given=None,
                 predictors=(), n_cells=None, n_genes=None, theta_regularization="od_factor",
                 bw_adjust=3, min_variance="umi_median", res_clip_range=None, scale_factor=None,
                          nonreg_predictors=(), do_regularize=True, exclude_poisson=True,
                          residual_type='pearson', return_corrected_umi=True,
                          as_is=False, do_round=True, do_pos=True,
                          gmean_eps=1, use_geometric_mean=True,
                          use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False,
                          batch_column=None, max_dense_bytes=4294967296):
    from sctidy._kernels.sct_sampling import _budget, _library_rng, _select, _abundance_options
    _abundance_options(gmean_eps, use_geometric_mean)
    for name, value in [('fix_intercept', fix_intercept), ('fix_slope', fix_slope),
                        ('use_geometric_mean_offset', use_geometric_mean_offset)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    if use_geometric_mean_offset and not (fix_intercept or fix_slope):
        raise ValueError('use_geometric_mean_offset requires fix_intercept or fix_slope')
    if batch_column is not None:
        if method not in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given'):
            raise ValueError('unsupported source batch method')
        if fix_intercept or fix_slope or use_geometric_mean_offset:
            raise ValueError('source batch fixed-control raw dimensions are incompatible; fix_intercept/fix_slope/geometric offset unsupported')
        if batch_column in set(predictors) | set(nonreg_predictors) | set(covariates):
            raise ValueError('batch_column cannot overlap predictors, nonreg or OLS covariates')
    if method in ('glmgampoi', 'nb_theta_given') and (fix_intercept or fix_slope) and predictors:
        raise ValueError('source fixed-Mu branch requires no additional predictors')
    _budget(n_cells, 'n_cells'); _budget(n_genes, 'n_genes')
    if residual_type not in ('pearson', 'deviance', 'none'):
        raise ValueError('residual_type must be pearson, deviance or none')
    for name, value in [('return_corrected_umi', return_corrected_umi),
                         ('as_is', as_is), ('do_round', do_round), ('do_pos', do_pos)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    if residual_type != 'pearson' and return_corrected_umi:
        raise ValueError('corrected UMI requires Pearson residuals; set return_corrected_umi=False')
    if not return_corrected_umi and (as_is or not do_round or not do_pos or scale_factor is not None):
        raise ValueError('correction switches require return_corrected_umi=True')
    if residual_type == 'none' and (covariates or res_clip_range is not None):
        raise ValueError('none skips residuals: covariates/OLS and explicit clipping are incompatible')
    custom_output = (residual_type != 'pearson' or not return_corrected_umi
                     or as_is or not do_round or not do_pos)
    for name, value in [('do_regularize', do_regularize), ('exclude_poisson', exclude_poisson)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    requested_exclude_poisson = bool(exclude_poisson)
    if method == 'v2':
        exclude_poisson = True
    if theta_regularization not in ('od_factor', 'log_theta'):
        raise ValueError('theta_regularization must be od_factor or log_theta')
    if isinstance(bw_adjust, (bool, np.bool_)) or not isinstance(bw_adjust, (int, float, np.number)) or not np.isfinite(bw_adjust) or bw_adjust <= 0:
        raise ValueError('bw_adjust must be finite and positive')
    if isinstance(min_variance, str):
        if min_variance not in ('umi_median', 'model_mean', 'model_median'):
            raise ValueError('unknown min_variance mode')
    elif isinstance(min_variance, (bool, np.bool_)) or not isinstance(min_variance, (int, float, np.number)) or np.isnan(min_variance) or np.isposinf(min_variance):
        raise ValueError('min_variance must be numeric (finite or -Inf) or a supported mode')
    if method == 'v2' and min_variance == -np.inf:
        min_variance = 'umi_median'
    if res_clip_range is not None:
        if not isinstance(res_clip_range, (list, tuple, np.ndarray)) or np.shape(res_clip_range) != (2,) or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.number)) for x in res_clip_range) or np.isnan(res_clip_range).any() or res_clip_range[0] > res_clip_range[1]:
            raise ValueError('res_clip_range must be two ordered numeric bounds')
    if scale_factor is not None and (isinstance(scale_factor, (bool, np.bool_)) or not isinstance(scale_factor, (int, float, np.number)) or not np.isfinite(scale_factor) or scale_factor <= 0):
        raise ValueError('scale_factor must be finite and positive or None')
    _validate(adata)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int,np.integer)) or not 0 <= seed < 2**32:
        raise ValueError('random_seed must be an unsigned 32-bit integer')
    if isinstance(min_cells, (bool,np.bool_)) or not isinstance(min_cells,(int,np.integer)) or min_cells < 1:
        raise ValueError('min_cells must be a positive integer')
    if not isinstance(covariates,(list,tuple)) or any(not isinstance(k,str) for k in covariates) or len(set(covariates)) != len(covariates):
        raise ValueError('covariates must be an explicit list of unique numeric obs columns')
    for key in covariates:
        if key not in adata.obs or adata.obs[key].dtype.kind not in 'iuf' or not np.isfinite(adata.obs[key].to_numpy(dtype=float)).all():
            raise ValueError(f'covariate {key!r} must be finite numeric')
    if method in ('glmgampoi', 'nb_theta_given'):
        if not isinstance(predictors, (list, tuple)) or any(not isinstance(k, str) for k in predictors) or len(set(predictors)) != len(predictors):
            raise ValueError('predictors must be an explicit list of unique obs column names (numeric or explicit categorical)')
        if set(predictors) & {'intercept', 'log10_depth', 'theta', 'poisson', 'outlier'}:
            raise ValueError('predictor name collides with reserved coefficient schema')
    predictor_values, predictor_columns, predictor_factors = _predictor_matrix(adata.obs, predictors, binary=True)
    if predictor_factors and return_corrected_umi and not as_is:
        raise ValueError('categorical regularized predictors require as_is=True or return_corrected_umi=False; source correct rejects categorical medians')
    if not isinstance(nonreg_predictors, (list, tuple)) or any(not isinstance(k, str) for k in nonreg_predictors) or len(set(nonreg_predictors)) != len(nonreg_predictors):
        raise ValueError('nonreg_predictors must be a list of unique obs column names (numeric or explicit categorical)')
    if set(nonreg_predictors) & (set(predictors) | set(covariates) | {'intercept', 'log10_depth', 'log_umi', 'theta', 'poisson', 'outlier'}):
        raise ValueError('nonreg predictor names overlap regularized, OLS or reserved names')
    nonreg_values, nonreg_columns, nonreg_factors = _predictor_matrix(adata.obs, nonreg_predictors)
    if set(predictor_columns) & set(nonreg_columns):
        raise ValueError('expanded regularized and nonreg coefficient names overlap')
    if nonreg_predictors and method not in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given'):
        raise ValueError('nonreg predictors require a native glmGamPoi SCT entry')
    if method in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given') and min(adata.shape) == 0:
        raise ValueError('glmGamPoi_offset requires nonempty cell and gene axes')
    if (isinstance(max_dense_bytes, (bool, np.bool_)) or not isinstance(max_dense_bytes, (int, np.integer))
            or max_dense_bytes < 1):
        raise ValueError('max_dense_bytes must be a positive integer')
    # Dense residual/corrected layers and their float64 work arrays: at most six
    # cells x genes arrays alive at once. Execution guard only; never changes numbers.
    dense_bytes = 48*int(adata.n_obs)*int(adata.n_vars)
    if method in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given') and dense_bytes > max_dense_bytes:
        raise ValueError(f'max_dense_bytes exceeded: dense SCT residual/corrected layers need {dense_bytes} bytes '
                         f'(> {int(max_dense_bytes)})')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(adata, source, COUNTS)
    counts, var = _counts(adata, source)
    counts.sum_duplicates()
    counts.eliminate_zeros()
    if method == 'nb_theta_given':
        from collections.abc import Mapping
        import pandas as pd
        if isinstance(theta_given, Mapping):
            if any(isinstance(v, (bool, np.bool_)) for v in theta_given.values()):
                raise ValueError('theta_given values must be numeric, not boolean')
            theta_given = pd.Series(dict(theta_given))
        if isinstance(theta_given, pd.Series) and any(isinstance(v, (bool, np.bool_)) for v in theta_given):
            raise ValueError('theta_given values must be numeric, not boolean')
        if (not isinstance(theta_given, pd.Series) or not theta_given.index.is_unique
                or len(theta_given) != len(var.index)
                or not var.index.isin(theta_given.index).all()
                or theta_given.dtype.kind not in 'iuf'):
            raise ValueError('theta_given requires unique exact source gene keys and numeric values')
        theta_given = theta_given.reindex(var.index).to_numpy(dtype=float, copy=True)
        if np.any(np.isnan(theta_given)) or np.any(theta_given <= 0):
            raise ValueError('theta_given must be positive finite or +Inf')
        with np.errstate(over='ignore'):
            if not np.isfinite(1/theta_given).all():
                raise ValueError('theta_given inverse must be representable as finite NB alpha')
    if not var.index.equals(adata.var_names):
        raise ValueError('source feature axis must exactly match main var_names')
    if library_key is None:
        labels = np.repeat('pooled', adata.n_obs)
    else:
        if not isinstance(library_key,str) or library_key not in adata.obs:
            raise ValueError('library_column must name an obs column or explicitly be None')
        s = adata.obs[library_key]
        if s.isna().any() or any(not isinstance(x,str) or not x.strip() for x in s):
            raise ValueError('library labels must be nonempty strings without NA')
        labels = s.to_numpy()
    if np.any(np.asarray(counts.sum(axis=1)).ravel() <= 0):
        raise ValueError('zero-total spots cannot define a log-depth offset; filter explicitly')
    for key in ('sct_residuals','sct_corrected'):
        if key in adata.layers:
            raise ValueError(f'output layer already exists: {key}')
    metadata_key = 'sct_' + method
    collision_keys = ('sct_nb_offset', 'sct_nb', 'sct_glmgampoi_offset', 'sct_v2', 'sct_glmgampoi', 'sct_nb_theta_given')
    if any(k in adata.uns or k in adata.varm for k in collision_keys):
        raise ValueError('SCT output metadata already exists')
    if method in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given'):
        # Preflight every library before any expensive scientific fit.
        for label in dict.fromkeys(labels):
            rows = np.flatnonzero(labels == label)
            if len(rows) < max(3, min_cells):
                raise ValueError(f'library {label!r} has too few spots')
            design = np.column_stack([np.ones(len(rows)), adata.obs.iloc[rows][list(covariates)].to_numpy(dtype=float)])
            if np.linalg.matrix_rank(design) < design.shape[1]:
                raise ValueError(f'library {label!r} has a rank-deficient covariate design')
    batch_attrs, batch_designs = {}, {}
    if batch_column is not None:
        import re
        # Restrict both regex engines to literal ASCII identifiers. Overlapping
        # literal labels retain source grepl behavior; metacharacters are rejected.
        if (not isinstance(batch_column, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', batch_column)
                or batch_column not in adata.obs):
            raise ValueError('batch_column must name a safe ASCII categorical column')
        import pandas as pd
        s = adata.obs[batch_column]
        if (not isinstance(s.dtype, pd.CategoricalDtype) or any(
                not isinstance(x, str) or not re.fullmatch(r'[A-Za-z0-9_]+', x)
                for x in s.cat.categories)):
            raise ValueError('batch labels require explicit categorical safe ASCII literals; Python/R regex equivalence unproven')
        if not adata.obs_names.is_unique or not adata.var_names.is_unique:
            raise ValueError('batch axes require unique exact IDs')
        for label in dict.fromkeys(labels):
            rows = np.flatnonzero(labels == label)
            attrs = adata.obs.iloc[rows].copy(deep=True)
            attrs['log_umi'] = np.log10(np.asarray(counts[rows].sum(axis=1)).ravel())
            bd = _batch_design(attrs, ['log_umi'] + list(predictors), batch_column)
            if return_corrected_umi and not as_is and any(attrs[k].dtype.kind != 'f' for k in predictors):
                raise ValueError('source batch correction median requires float numeric latent metadata')
            if nonreg_predictors:
                _batch_design(attrs, list(nonreg_predictors), batch_column)
            batch_attrs[label], batch_designs[label] = attrs, bd
    nonreg_designs = {}
    if nonreg_predictors and batch_column is None:
        from sctidy._kernels.sct_glmgampoi_design import _design
        for label in dict.fromkeys(labels):
            rows = np.flatnonzero(labels == label)
            design = np.column_stack([np.ones(len(rows)), nonreg_values[rows]])
            try:
                _design(design, len(rows))
            except ValueError as exc:
                raise ValueError(f'library {label!r} nonreg design: {exc}') from exc
            nonreg_designs[label] = design
    nb_designs = {}
    if batch_column is None and method in ('glmgampoi', 'nb_theta_given'):
        from sctidy._kernels.sct_glmgampoi_design import _design
        for label in dict.fromkeys(labels):
            rows = np.flatnonzero(labels == label)
            depth = np.asarray(counts[rows].sum(axis=1)).ravel()
            design = np.column_stack([np.ones(len(rows)), np.log10(depth),
                                      predictor_values[rows]])
            _design(design, len(rows))  # Full rank, conditioning and positive df before any fit.
            nb_designs[label] = design
    selections = {}
    if method in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given'):
        from sctidy._kernels.sct_glmgampoi_design import _design
        for label in dict.fromkeys(labels):
            rows = np.flatnonzero(labels == label)
            sel = _select(counts[rows], min_cells, n_cells, n_genes, _library_rng(seed, label),
                          do_regularize=do_regularize, exclude_poisson=exclude_poisson,
                          gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean)
            if batch_column is not None:
                _batch_design(batch_attrs[label].iloc[sel['cells']], ['log_umi'] + list(predictors), batch_column)
            if batch_column is None and method in ('glmgampoi', 'nb_theta_given'):
                try:
                    _design(nb_designs[label][sel['cells']], len(sel['cells']))
                except ValueError as exc:
                    raise ValueError(f'library {label!r} sampled design ({len(sel["cells"])} cells): {exc}; increase explicit n_cells, no predictor dropped') from exc
            selections[label] = sel
    residuals = np.full(adata.shape,np.nan) if residual_type != 'none' else None
    corrected = np.zeros(adata.shape) if return_corrected_umi else None
    models, diagnostics = {}, {}
    for label in dict.fromkeys(labels):
        rows = np.flatnonzero(labels == label)
        if len(rows) < max(3,min_cells):
            raise ValueError(f'library {label!r} has too few spots')
        sel = selections.get(label)
        active = sel is not None and (len(sel['cells']) < len(rows) or len(sel['genes']) < len(sel['candidates']))
        selection = sel if active else None
        if batch_column is not None:
            from sctidy._kernels.sct_glmgampoi_pipeline import _fit_library_batch
            r, c, pars, diag = _fit_library_batch(
                counts[rows], batch_attrs[label], batch_designs[label],
                gene_ids=adata.var_names, selection=sel, min_cells=min_cells,
                method={'glmgampoi': 'glmGamPoi', 'nb_theta_given': 'nb_theta_given'}.get(method, 'glmGamPoi_offset'),
                theta_given=theta_given, nonreg_var=list(nonreg_predictors),
                latent_var=['log_umi'] + list(predictors), do_regularize=do_regularize,
                exclude_poisson=exclude_poisson, theta_regularization=theta_regularization,
                bw_adjust=bw_adjust, gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean,
                min_variance=min_variance, scale_factor=scale_factor,
                residual_type=residual_type, return_corrected_umi=return_corrected_umi,
                as_is=as_is, do_round=do_round, do_pos=do_pos)
        elif method in ('glmgampoi', 'nb_theta_given'):
            from sctidy._kernels.sct_glmgampoi_pipeline import _fit_library_design
            r, c, pars, diag = _fit_library_design(counts[rows], min_cells, nb_designs[label], selection=selection,
                theta_regularization=theta_regularization, bw_adjust=bw_adjust,
                do_regularize=do_regularize, exclude_poisson=exclude_poisson,
                compute_outputs=not custom_output,
                gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean,
                fix_intercept=fix_intercept, fix_slope=fix_slope,
                use_geometric_mean_offset=use_geometric_mean_offset, theta_given=theta_given)
        elif method in ('glmgampoi_offset', 'v2'):
            from sctidy._kernels.sct_glmgampoi_pipeline import _fit_library as fit_native, _fit_library_v2
            fit = _fit_library_v2 if method == 'v2' else fit_native
            r, c, pars, diag = fit(counts[rows], min_cells, selection=selection,
                theta_regularization=theta_regularization, bw_adjust=bw_adjust,
                do_regularize=do_regularize, exclude_poisson=exclude_poisson,
                compute_outputs=not custom_output,
                gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean,
                fix_intercept=fix_intercept, fix_slope=fix_slope,
                use_geometric_mean_offset=use_geometric_mean_offset)
        else:
            r, c, pars, diag = _fit_library(counts[rows],min_cells,method=method)
        nonreg_coefficients = None
        if nonreg_predictors and batch_column is None:
            from sctidy._kernels.sct_glmgampoi_pipeline import _fit_nonreg
            nonreg_coefficients, nonreg_diag = _fit_nonreg(counts[rows], pars,
                nb_designs.get(label), nonreg_designs[label])
            diag['nonreg'] = nonreg_diag
        if batch_column is None and method in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given') and (custom_output or nonreg_predictors or min_variance != 'umi_median' or scale_factor is not None):
            from sctidy._kernels.sct_glmgampoi_pipeline import _derive_options
            r, c, derived = _derive_options(counts[rows], pars,
                nb_designs.get(label), min_variance, scale_factor,
                nonreg_designs.get(label), nonreg_coefficients,
                residual_type=residual_type, return_corrected_umi=return_corrected_umi,
                as_is=as_is, do_round=do_round, do_pos=do_pos)
            diag.update(derived)
        eligible = np.isfinite(pars[:,0]) | np.isinf(pars[:,0])
        if r is not None:
            r[:,~eligible] = np.nan
            clip = (-np.sqrt(len(rows)/30), np.sqrt(len(rows)/30)) if res_clip_range is None else res_clip_range
            r = np.clip(r, *clip)
            design = np.column_stack([np.ones(len(rows)),adata.obs.iloc[rows][list(covariates)].to_numpy(dtype=float)])
            if np.linalg.matrix_rank(design) < design.shape[1]:
                raise ValueError(f'library {label!r} has a rank-deficient covariate design')
            r[:,eligible] -= design @ np.linalg.lstsq(design,r[:,eligible],rcond=None)[0]
            residuals[rows] = r
        if corrected is not None:
            corrected[rows] = c
        models[label] = pars
        if sel is not None:
            diag['sampling'] = {k: v for k, v in sel.items() if k not in ('cells', 'genes', 'candidates', 'candidate_probabilities', 'sampled_detection')}
            diag['sampling'].update(selected_cell_ids=adata.obs_names[rows[sel['cells']]].to_numpy(dtype=str),
                                    selected_gene_ids=adata.var_names[sel['genes']].to_numpy(dtype=str), active=active,
                                    candidate_mask=np.isin(np.arange(adata.n_vars), sel['candidates']),
                                    selected_gene_mask=np.isin(np.arange(adata.n_vars), sel['genes']),
                                    sampled_detection=sel['sampled_detection'],
                                    density_candidate_ids=adata.var_names[sel['candidates']].to_numpy(dtype=str),
                                    density_probabilities=sel['candidate_probabilities'])
        diagnostics[label] = diag
    result = adata.copy()
    result.uns = copy.deepcopy(adata.uns)
    if residuals is not None:
        result.layers['sct_residuals'] = residuals
    if corrected is not None:
        result.layers['sct_corrected'] = sparse.csr_matrix(corrected)
    result.uns[metadata_key] = dict(target='sctransform 0.4.3 explicit ' + method,
        source=source, library_column=library_key or '', covariates=list(covariates), seed=int(seed),
        min_cells=int(min_cells), subsampling=False, exclude_poisson=True,
        min_variance='umi_median', fixed_slope=float(np.log(10)),
        parameter_columns=['theta','intercept',
                           'log_umi' if method == 'nb_offset' else 'slope',
                           'poisson','outlier'],
        models=models, diagnostics=diagnostics,
        unmodeled='NaN residuals; zero corrected UMI; original counts unchanged',
        estimator_difference=('MASS nb_offset, not glmGamPoi; native R SJ/zeroin and normal ksmooth ports'
                              if method == 'nb_offset' else
                              'MASS glm.nb alternating IRLS/theta.ml; native NumPy/SciPy IRLS and R SJ/zeroin/ksmooth ports; not bit-identical'))
    if method == 'nb':
        meta = result.uns[metadata_key]
        del meta['fixed_slope']
        meta.update(gene_names=adata.var_names.to_numpy(dtype=str),
                    raw_parameter_columns=['theta', 'intercept', 'slope'],
                    diagnostic_status_scope='raw numerical fitting before regularization; not statistical goodness of fit',
                    diagnostic_not_attempted=-1,
                    method='nb', model='log(mu) = intercept + slope * log10(depth)',
                    slope_estimation='free MASS glm.nb alternating IRLS/theta.ml',
                    theta_regularization='od_factor', bw_adjust=3,
                    estimator_difference='NumPy least-squares IRLS port; numerical errors raise instead of SCT Poisson fallback; no glmGamPoi/v2',
                    corrected_umi='unclipped variance-floored residual; median log-depth; round then nonnegative',
                    clipping='sqrt(n_library/30), then second-stage OLS including intercept')
    if method in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given'):
        result.uns[metadata_key].update(
            target='sctransform 0.4.3 explicit glmGamPoi_offset / glmGamPoi 1.26.0 scientific compatibility',
            method='glmGamPoi_offset', model='log(mu) = intercept + log(depth)',
            fixed_slope=float(np.log(10)), gene_names=adata.var_names.to_numpy(dtype=str),
            parameter_columns=['theta', 'intercept', 'fixed_log10_depth_slope', 'poisson', 'outlier'],
            raw_parameter_columns=['raw_theta', 'trend_refitted_intercept'],
            theta_regularization='od_factor; raw CR alpha inverse, not QL posterior',
            native_components=['fixed-offset model', 'glmGamPoi 1.26.0 exact glm_gp/overdispersion_mle port (R 4.6.2 nlminb)',
                               'per-bin loc_median_fit NB-alpha trend', 'Newton intercept refit at the trend',
                               'SCT SJ/ksmooth regularization'],
            excluded_components=['QL posterior/prior', 'general design', 'free slope', 'SCTransform v2'],
            estimator_difference='none in the raw fit: bitwise glmGamPoi 1.26.0 on the validation platform (C libm/BLAS rounding)',
            corrected_umi='unclipped variance-floored Pearson residual; median log-depth; ties-to-even round then nonnegative',
            clipping='sqrt(n_library/30), then OLS including intercept; no reclip',
            resource_limits=dict(max_dense_bytes=int(max_dense_bytes), dense_bytes_charged=int(dense_bytes)),
            failure_policy='raise with stage/gene status; no scientific fallback or partial result')
    if method in ('glmgampoi', 'nb_theta_given'):
        meta = result.uns[metadata_key]
        meta.pop('fixed_slope', None)
        coefficients = ['intercept', 'log10_depth'] + predictor_columns
        meta.update(target='sctransform 0.4.3 glmGamPoi regularized numeric latent_var',
                    method='glmGamPoi', predictors=list(predictors),
                    predictor_semantics='numeric regularized NB latent_var; not latent_var_nonreg',
                    covariate_semantics='post-clipping OLS including intercept',
                    model='log(mu) = intercept + free_slope * log10(depth) + predictors @ beta',
                    coefficient_names=coefficients,
                    design_map={name: ('constant 1' if name == 'intercept' else
                                      'log10(selected-source original depth)' if name == 'log10_depth' else
                                      'obs:' + name) for name in coefficients},
                    parameter_columns=['theta'] + coefficients + ['poisson', 'outlier'],
                    raw_parameter_columns=['raw_theta'] + ['trend_refitted_' + k for k in coefficients],
                    theta_regularization='od_factor; inverse raw CR alpha, not QL posterior',
                    slope_estimation='free full-rank numeric design, no depth offset',
                    regularization='all NB latent_var coefficients; SJ bandwidth * 3',
                    corrected_umi='unclipped floored Pearson residual; every NB latent_var at its median; target variance unfloored; round then nonnegative',
                    seed_semantics='validated and recorded; all cells/all eligible genes; no random selection',
                    excluded_components=['latent_var_nonreg', 'subsampling', 'formula expansion', 'runtime R'],
                    native_components=['accepted general fit_glmgampoi', 'full-design CR',
                                       'NB-alpha trend beta refit', 'SCT coefficient regularization'],
                    estimator_difference='converged scientific equivalence; not default-R stopping parity; exact CR score and exchangeable abundance ties')
    if method == 'v2':
        result.uns[metadata_key].update(
            target='sctransform::vst 0.4.3 vst.flavor=v2; native all-cell/all-gene subset',
            sctransform_version='0.4.3', glmgampoi_reference_version='1.26.0',
            vst_flavor='v2', method='glmGamPoi_offset',
            n_cells='all', n_genes='all eligible',
            upstream_defaults='v2 NULL n_cells -> 2000; n_genes=2000; native defaults intentionally all',
            seed_semantics='validated and recorded; deterministic path, no RNG or subsampling',
            v2_overrides=dict(method='glmGamPoi_offset', exclude_poisson=True,
                              min_variance='umi_median', upstream_null_n_cells=2000),
            regularization='od_factor; bw_adjust=3; geometric mean epsilon=1',
            fixed_intercept=False,
            scope='sctransform::vst v2, not Seurat SCTransform wrapper',
            offset_equivalence='same pinned scientific core when all-cell/all-gene options match',
            excluded_components=['QL posterior/prior', 'general design', 'free slope',
                                 'subsampling', 'Seurat wrapper', 'ordinary NB fallback'])
    if selections:
        meta = result.uns[metadata_key]
        meta.update(subsampling=any(d['sampling']['active'] for d in diagnostics.values()),
                    n_cells='all' if n_cells is None else int(n_cells),
                    n_genes='all' if n_genes is None else int(n_genes),
                    seed_semantics='local PCG64; SHA256 library-label child stream; not R-bitwise',
                    upstream_defaults='v2 n_cells=2000; other methods n_cells=NULL/all; n_genes=2000',
                    selection_reference='sctransform 0.4.3 vst; uniform cells, inverse-density genes; see diagnostics')
        meta['excluded_components'] = [v for v in meta.get('excluded_components', []) if v != 'subsampling']
        if method == 'v2':
            meta['target'] = 'sctransform::vst 0.4.3 vst.flavor=v2; native sampling streams'
    if selections:
        meta.update(theta_regularization=theta_regularization, bw_adjust=float(bw_adjust),
                    min_variance=min_variance,
                    res_clip_range='sqrt(n_library/30)' if res_clip_range is None else np.asarray(res_clip_range, dtype=float),
                    scale_factor='median log depth' if scale_factor is None else float(scale_factor),
                    regularization=f'{theta_regularization}; SJ bandwidth * {float(bw_adjust)}',
                    corrected_umi='unclipped selected-floor Pearson residual; selected reference depth and median numeric predictors; unfloored target variance; round then nonnegative',
                    clipping='res_clip_range (default sqrt(n_library/30)), then OLS including intercept; no reclip')
    if selections:
        meta.update(do_regularize=bool(do_regularize), exclude_poisson=bool(exclude_poisson),
            requested_controls=dict(do_regularize=bool(do_regularize),
                exclude_poisson=requested_exclude_poisson,
                n_genes='all' if n_genes is None else int(n_genes)),
            effective_controls=dict(do_regularize=bool(do_regularize),
                exclude_poisson=bool(exclude_poisson),
                n_genes='all' if not do_regularize or n_genes is None else int(n_genes),
                smoothing_active=bool(do_regularize)),
            theta_policy='inverse raw alpha; cap at fitted mean / 1e-4 if exclusion disabled; SCT floor 1e-7')
        if not do_regularize:
            meta.update(n_genes='all', regularization='disabled; no SCT smoothing or outlier replacement')
    if nonreg_predictors:
        meta.update(nonreg_predictors=list(nonreg_predictors),
                    nonreg_coefficient_names=['intercept'] + nonreg_columns,
                    nonreg_semantics='full-cell fixed-theta NB with regularized logMu offset; separate coefficients',
                    corrected_umi='combined-mean unclipped floored residual; regularized-only reference mean; round then nonnegative')
        meta['excluded_components'] = [v for v in meta.get('excluded_components', []) if v != 'latent_var_nonreg']
    if method in ('glmgampoi', 'glmgampoi_offset', 'v2', 'nb_theta_given'):
        abundance = dict(gmean_eps=float(gmean_eps), use_geometric_mean=bool(use_geometric_mean),
                         use_geometric_mean_offset=False)
        meta.update(abundance)
        meta['requested_controls'].update(abundance)
        meta['effective_controls'].update(abundance, gmean_eps_active=bool(use_geometric_mean))
        meta['abundance_policy'] = 'full-library gene abundance for density and SCT regularization; not cell depth; Poisson replacement remains arithmetic'
        controls = dict(residual_type=residual_type, return_corrected_umi=bool(return_corrected_umi),
                        as_is=bool(as_is), do_round=bool(do_round), do_pos=bool(do_pos))
        meta['requested_controls'].update(controls)
        meta['effective_controls'].update(controls)
        meta.update(controls)
        meta.update(residual_layer='sct_residuals' if residuals is not None else 'not_created',
                    corrected_layer='sct_corrected' if corrected is not None else 'not_created',
                    deviance_policy='signed NB deviance; explicit continuous Poisson limit at theta=Inf; pinned R is nonfinite there',
                    variance_floor_effective=residual_type == 'pearson',
                    corrected_values='derived float64, not original counts; fractional allowed iff do_round=False; negative allowed iff do_pos=False')
        if custom_output:
            meta['corrected_umi'] = ('unclipped Pearson inversion; regularized-only target; '
                + ('per-cell design' if as_is else 'median numeric latent_var')
                + '; scale_factor overrides depth; optional round then optional nonnegative'
                if return_corrected_umi else 'not calculated')
            if residual_type == 'none':
                meta['clipping'] = 'not applied; residuals skipped; no OLS'
                meta['unmodeled'] = 'no residual or correction layers; fitted parameter masks retained; counts unchanged'
    if fix_intercept or fix_slope:
        controls = dict(fix_intercept=bool(fix_intercept), fix_slope=bool(fix_slope),
                        use_geometric_mean_offset=bool(use_geometric_mean_offset))
        meta['requested_controls'].update(controls)
        meta['effective_controls'].update(controls,
            fixed_mu_raw=method == 'glmgampoi',
            fixed_replacement_active=bool(do_regularize),
            geometric_offset_raw_active=bool(use_geometric_mean_offset and method == 'glmgampoi'),
            geometric_offset_final_active=bool(use_geometric_mean_offset and fix_intercept and do_regularize))
        meta.update(controls)
        meta['fixed_control_sequence'] = 'raw fixed-Mu only for glmGamPoi; requested replacements after SCT smoothing and Poisson replacement'
        if method == 'glmgampoi':
            meta.update(raw_parameter_columns=['raw_theta', 'fixed_intercept', 'fixed_log10_depth_slope'],
                native_components=['fixed-Mu intercept-design CR dispersion', 'SCT coefficient regularization'],
                theta_policy='inverse fixed-Mu raw CR alpha; no fitted-mean cap; source ratio/floor then SCT smoothing',
                model='raw log(mu) = fixed_intercept + ln(10) * log10(depth); final requested replacements after smoothing',
                slope_estimation='raw fixed ln(10); final fixed only with fix_slope, otherwise SCT smoothed',
                estimator_difference='exact CR objective; independent R objective reference; not unstable default optimizer parity')
    if method == 'nb_theta_given':
        meta.update(method='nb_theta_given', target='sctransform 0.4.3 nb_theta_given',
            theta_given=theta_given.copy(), raw_parameter_columns=['supplied_theta', 'intercept', 'log10_depth'] + predictor_columns,
            native_components=['fixed-alpha NB numeric-design mean', 'SCT regularization'],
            theta_policy='supplied fixed raw theta; no mean trend/QL; subsequent source ratio/floor and optional SCT smoothing',
            estimator_difference='converged fixed-theta NB score; no source MASS failure fallback',
            excluded_components=['MASS fallback', 'runtime R', 'formula expansion'])
        meta['requested_controls']['theta_given'] = 'keyed full source axis'
        meta['effective_controls']['raw_theta_fixed'] = True
    if predictor_factors or nonreg_factors:
        meta.update(categorical_design=dict(
            regularized=predictor_factors, nonregularized=nonreg_factors,
            regularized_columns=['intercept', 'log10_depth'] + predictor_columns,
            nonregularized_columns=['intercept'] + nonreg_columns,
            schema_scope='global declared levels; full and sampled library designs must be identifiable',
            contrast='explicit treatment even for ordered categorical; first declared level reference'),
            predictor_semantics='numeric and explicit categorical treatment NB latent_var',
            slope_estimation='free full-rank treatment design' if method in ('glmgampoi', 'nb_theta_given') else 'fixed offset',
            categorical_correction='regularized factors require as_is=True or no correction; nonreg factors excluded from target')
        if predictor_factors:
            for term, schema in predictor_factors.items():
                for column, level in zip(schema['columns'], schema['levels'][1:]):
                    meta['design_map'][column] = f'1(obs:{term} == {level!r}); reference {schema["reference"]!r}'
            meta['target'] = 'sctransform 0.4.3 explicit treatment latent_var'
            meta['corrected_umi'] = ('per-cell regularized target; optional depth override; no categorical median'
                                     if return_corrected_umi else 'not calculated')
    if batch_column is not None:
        names = next(iter(batch_designs.values()))['coefficient_names']
        meta.pop('fixed_slope', None)
        meta.update(batch_column=batch_column, batch_levels=np.asarray(list(adata.obs[batch_column].cat.categories), dtype=str),
                    method={'glmgampoi': 'glmGamPoi', 'nb_theta_given': 'nb_theta_given'}.get(method, 'glmGamPoi_offset'),
                    target='bounded sctransform 0.4.3 batch integration; not entire upstream compatibility',
                    model=next(iter(batch_designs.values()))['formula'],
                    coefficient_names=names, parameter_columns=['theta'] + names + ['poisson', 'outlier'],
                    design_map={name: 'source batch model.matrix column' for name in names},
                    predictor_semantics='regularized batch-interacting numeric/explicit treatment latent terms',
                    regularization='batch-specific abundance coefficients; global abundance dispersion and SJ bandwidth' if do_regularize else 'disabled',
                    corrected_umi='combined-mean unclipped Pearson inversion; regularized-only batch-retaining target; optional round then positivity' if return_corrected_umi else 'not calculated',
                    raw_parameter_columns=['theta'] + names,
                    slope_estimation='free batch-specific log10 depth slopes; zero offset',
                    native_components=['accepted batch raw', 'batch SJ regularization', 'batch nonreg', 'batch residual/correction'],
                    excluded_components=['runtime R', 'source fixed-control batch raw', 'general formula parsing'],
                    estimator_difference='native converged score; default R stopping parity not claimed')
        meta['requested_controls'].update(batch_column=batch_column, fix_intercept=False, fix_slope=False)
        meta['effective_controls'].update(batch_column=batch_column, sampling_exclude_poisson=bool(exclude_poisson),
            raw_exclude_poisson=bool(exclude_poisson), regularization_exclude_poisson=False,
            regularization_fix_slope=False, fixed_mu_raw=False)
        if nonreg_predictors:
            meta['nonreg_coefficient_names'] = next(iter(diagnostics.values()))['nonreg_coefficient_names']
        if predictor_factors or nonreg_factors:
            meta['categorical_design']['regularized_columns'] = names
            meta['categorical_design']['nonregularized_columns'] = meta.get('nonreg_coefficient_names', [])
    return result
