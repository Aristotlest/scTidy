import numpy as np
from anndata import AnnData
from scipy import sparse
from scipy.stats import rankdata

from sctidy._utils._matrix import _dense_values

# CPU-only derived implementation; GPU helpers are intentionally omitted.


def get_rankings(
    data: AnnData | np.ndarray | sparse.spmatrix,
    layer: str = None,
    max_rank: int = 1500,
    ties_method: str = "average",
    device: str | None = "cpu",
) -> sparse.csr_matrix:
    """
    Compute per-cell ranks of genes for an AnnData object.

    Parameters
    ----------
    data : AnnData | np.ndarray | sparse matrix
        Either an AnnData object (cells x genes) or directly a 2D matrix.
    layer : str, optional
        Only used if input is AnnData. Which layer to use (None = adata.X).
    max_rank : int, optional
        Cap ranks at this value (ranks > max_rank are dropped for sparsity).
    ties_method : str, optional
        Passed to scipy.stats.rankdata on the retained CPU path.
    device : str | None, optional
        Only ``"cpu"``, ``"CPU"`` or ``None`` are accepted in this CPU-only copy.

    Returns
    -------
    ranks : csr_matrix of shape (genes, cells)
        Sparse matrix of ranks. On the CPU path ranks are stored as float32,
        since ``ties_method="average"`` yields fractional ranks for tied genes.
    """
    # Load matrix
    if isinstance(data, AnnData):
        X = data.layers[layer] if layer else data.X
    else:
        X = data

    if device is not None and device not in ("cpu", "CPU"):
        raise ValueError("The vendored pyUCell backend is CPU-only")
    return _rankings_cpu(X, max_rank=max_rank, ties_method=ties_method)


def _rankings_cpu(X, max_rank: int, ties_method: str):
    """Compute the (n_genes, n_cells) rank matrix"""
    n_cells, n_genes = X.shape

    # Store COO components per cell in lists of arrays
    data_parts = []
    row_parts = []
    col_parts = []

    for j in range(n_cells):
        col = X[j, :]
        if sparse.issparse(col):
            col = _dense_values(col).ravel()
        else:
            col = np.array(col, dtype=float)    # own copy: nan_to_num below writes in place

        # missing values
        np.nan_to_num(col, copy=False)

        # Only rank non-zero elements
        nz_idx = np.nonzero(col)[0]
        nz_vals = col[nz_idx]
        if (nz_vals < 0).any():
            # scTidy patch: zeros do not rank last with negative values; rank densely.
            nz_idx = np.arange(n_genes)
            ranks = rankdata(-col, method=ties_method).astype(np.float32)
        else:
            # Keep ranks as floats: with ties_method="average", tied groups get fractional ranks
            ranks = rankdata(-nz_vals, method=ties_method).astype(np.float32)
            zero_idx, zero_ranks = _zero_block_ranks(col, nz_vals, ties_method)
            if len(zero_idx) and zero_ranks.min() <= max_rank:
                nz_idx = np.concatenate([nz_idx, zero_idx])
                ranks = np.concatenate([ranks, zero_ranks])
        if len(nz_idx) == 0:
            continue

        # A tied group straddling max_rank is kept or dropped as a whole
        keep_mask = ranks <= max_rank
        kept_idx = nz_idx[keep_mask]
        kept_ranks = ranks[keep_mask]

        n = len(kept_idx)
        if n == 0:
            continue

        # Convert to small NumPy arrays per cell
        data_parts.append(kept_ranks)
        row_parts.append(kept_idx)
        col_parts.append(np.full(n, j, dtype=np.int32))

    # All zeros
    if not data_parts:
        return sparse.csr_matrix((n_genes, n_cells), dtype=np.float32)

    # Concatenate arrays only once at the end
    data_arr = np.concatenate(data_parts)
    rows_arr = np.concatenate(row_parts).astype(np.int32)
    cols_arr = np.concatenate(col_parts).astype(np.int32)

    ranks_mat = sparse.csr_matrix((data_arr, (rows_arr, cols_arr)), shape=(n_genes, n_cells))
    return ranks_mat


def _zero_block_ranks(col, nz_vals, ties_method: str):
    """scTidy patch (R UCell parity): ranks of the zero tie block for a column
    without negative values, as R UCell's dense data.table::frankv(order=-1)
    assigns them. Upstream pyUCell drops zeros unconditionally, which differs from
    R whenever the zero block ranks <= max_rank (small panels, bulk data, or
    cells with few detected genes). Zeros rank after all nonzero values here.
    """
    zero_idx = np.flatnonzero(col == 0)
    nnz, n_zero = len(nz_vals), len(zero_idx)
    if ties_method == "average":
        ranks = np.full(n_zero, nnz + (n_zero + 1) / 2)
    elif ties_method == "min":
        ranks = np.full(n_zero, nnz + 1.0)
    elif ties_method == "max":
        ranks = np.full(n_zero, float(nnz + n_zero))
    elif ties_method == "dense":
        ranks = np.full(n_zero, len(np.unique(nz_vals)) + 1.0)
    elif ties_method == "ordinal":
        ranks = nnz + 1.0 + np.arange(n_zero)
    else:
        raise ValueError(f"unsupported ties_method {ties_method!r}")
    return zero_idx, ranks.astype(np.float32)
