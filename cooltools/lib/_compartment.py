"""Memory-aware cis compartment preparation and symmetric eigensolvers.

The sparse path represents centered O/E as S - 11.T. It preserves implicit
zero contacts, logarithmic distance bins, diagonal replacement and percentile
clipping used by the dense algorithm; it never forms the dense rank-one term.
"""
import numbers
import numpy as np
from numba import njit
from scipy import linalg, signal, sparse
from scipy.sparse.linalg import LinearOperator, eigsh, ArpackNoConvergence

from . import numutils


_SYMMETRY_RTOL = 1e-7
_SYMMETRY_ATOL = 1e-12


def validate_options(n_eigs, ignore_diags, clip_percentile, min_bin_contacts,
                     solver_tol, solver_maxiter):
    for name, value, minimum in [("n_eigs", n_eigs, 1),
                                  ("ignore_diags", ignore_diags, 0),
                                  ("min_bin_contacts", min_bin_contacts, 0)]:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not np.isfinite(clip_percentile) or not 0 <= clip_percentile <= 100:
        raise ValueError("clip_percentile must be between 0 and 100")
    if not np.isfinite(solver_tol) or solver_tol < 0:
        raise ValueError("solver_tol must be finite and nonnegative")
    if solver_maxiter is not None and (
        isinstance(solver_maxiter, bool)
        or not isinstance(solver_maxiter, numbers.Integral)
        or solver_maxiter < 1
    ):
        raise ValueError("solver_maxiter must be a positive integer or None")


@njit(cache=True)
def _dense_oe_inplace(data, good, edges):
    """Same summation order as numutils.observed_over_expected, without copies."""
    n = len(data)
    for b in range(len(edges) - 1):
        total, count = 0.0, 0
        for d in range(edges[b], edges[b + 1]):
            for j in range(n - d):
                if good[j] and good[j + d]:
                    total += data[j + d, j]
                    count += 1
        if count == 0 or total == 0:
            continue
        mean = total / count
        for d in range(edges[b], edges[b + 1]):
            for j in range(n - d):
                if good[j] and good[j + d]:
                    data[j + d, j] /= mean
                    if d:
                        data[j, j + d] /= mean


@njit(cache=True)
def _dense_support(data, ignore_diags):
    support = np.zeros(len(data), dtype=np.int64)
    for i in range(len(data)):
        for j in range(len(data)):
            if abs(i - j) >= ignore_diags and data[i, j] != 0:
                support[i] += 1
    return support


def _distance_edges(n):
    return np.r_[0, numutils._logbins_numba(1, n, 1.03)]


def prepare_dense(matrix, ignore_diags, clip_percentile, min_bin_contacts):
    data = np.array(matrix, dtype=np.float64, copy=True)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        raise ValueError("Contact matrix must be square")
    data[~np.isfinite(data)] = 0
    if np.any(data < 0):
        raise ValueError("Contact matrix must contain nonnegative contacts")
    # Check by rows to avoid full-matrix temporary arrays from allclose.
    if any(not np.allclose(data[i], data[:, i], rtol=_SYMMETRY_RTOL, atol=_SYMMETRY_ATOL)
           for i in range(len(data))):
        raise ValueError("Contact matrix must be symmetric")
    good = data.sum(axis=0) > 0
    support = _dense_support(data, ignore_diags)
    good &= support >= min_bin_contacts
    initial_good = good.copy()
    if len(data) <= ignore_diags + 3 or good.sum() <= ignore_diags + 3:
        return None, np.flatnonzero(good), support, initial_good
    for d in range(-ignore_diags + 1, ignore_diags):
        numutils.set_diag(data, 1.0, d)
    _dense_oe_inplace(data, good, _distance_edges(len(data)))
    if 0 < clip_percentile < 100:
        valid = data if good.all() else data[np.ix_(good, good)]
        upper = np.percentile(valid, clip_percentile)
        del valid
        np.clip(data, 0, upper, out=data)
    data -= 1.0
    data[~good, :] = 0
    data[:, ~good] = 0
    good &= np.any(data, axis=1)
    indices = np.flatnonzero(good)
    if not good.all():
        data = data[np.ix_(good, good)]
    return data, indices, support, initial_good


def _implicit_zero_percentile(positive, total_size, percentile):
    """Exact NumPy linear percentile, including unstored zero entries."""
    positive = positive[positive > 0]
    zeros = int(total_size) - len(positive)
    rank = (int(total_size) - 1) * (percentile / 100.0)
    lo, hi = int(np.floor(rank)), int(np.ceil(rank))
    ranks = [i - zeros for i in (lo, hi) if i >= zeros]
    if not ranks:
        return 0.0
    values = np.partition(positive, ranks)
    left = 0.0 if lo < zeros else values[lo - zeros]
    right = 0.0 if hi < zeros else values[hi - zeros]
    return left + (right - left) * (rank - lo)


def prepare_sparse(matrix, ignore_diags, clip_percentile, min_bin_contacts):
    data = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    if data.shape[0] != data.shape[1]:
        raise ValueError("Contact matrix must be square")
    data.sum_duplicates()
    data.data[~np.isfinite(data.data)] = 0
    data.eliminate_zeros()
    if np.any(data.data < 0):
        raise ValueError("Contact matrix must contain nonnegative contacts")
    delta = (data - data.T).tocoo(copy=False)
    if delta.nnz:
        # Both directions of each unequal pair occur in delta, as in the dense check.
        counterparts = np.asarray(data[delta.col, delta.row]).ravel()
        if np.any(np.abs(delta.data) > _SYMMETRY_ATOL + _SYMMETRY_RTOL * counterparts):
            raise ValueError("Contact matrix must be symmetric")
        del counterparts
    del delta
    n = data.shape[0]
    good = np.asarray(data.sum(axis=0)).ravel() > 0
    coo = data.tocoo(copy=False)
    distance = np.abs(coo.row - coo.col)
    support = np.bincount(coo.row[distance >= ignore_diags], minlength=n)
    good &= support >= min_bin_contacts
    initial_good = good.copy()
    if n <= ignore_diags + 3 or good.sum() <= ignore_diags + 3:
        return None, np.flatnonzero(good), support, initial_good

    # Number of valid lower-triangle pairs at each genomic distance.
    if good.all():
        pair_counts = n - np.arange(n, dtype=np.int64)
    else:
        valid = good.astype(float)
        pair_counts = np.rint(signal.fftconvolve(valid, valid[::-1])[n - 1:]).astype(np.int64)
        pair_counts = np.maximum(pair_counts, 0)
    keep = good[coo.row] & good[coo.col] & (distance >= ignore_diags)
    row, col, values = coo.row[keep], coo.col[keep], coo.data[keep]
    lower = row >= col
    sums = np.bincount((row - col)[lower], weights=values[lower], minlength=n)
    sums[:ignore_diags] = pair_counts[:ignore_diags]
    edges = _distance_edges(n)
    count_prefix = np.r_[0, np.cumsum(pair_counts)]
    totals = np.array([sums[lo:hi].sum() for lo, hi in zip(edges[:-1], edges[1:])])
    counts = count_prefix[edges[1:]] - count_prefix[edges[:-1]]
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    means = np.repeat(means, np.diff(edges))
    means[means == 0] = 1.0
    values = values / means[np.abs(row - col)]

    # Recreate the replaced diagonals before centering, including masked gaps.
    rows, cols, vals = [row], [col], [values]
    for d in range(min(ignore_diags, n)):
        start = np.flatnonzero(good[:n - d] & good[d:])
        rows.append(start + d)
        cols.append(start)
        vals.append(np.full(len(start), 1.0 / means[d]))
        if d:
            rows.append(start)
            cols.append(start + d)
            vals.append(np.full(len(start), 1.0 / means[d]))
    row, col, values = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    if 0 < clip_percentile < 100:
        upper = _implicit_zero_percentile(values, int(good.sum()) ** 2, clip_percentile)
        np.clip(values, 0, upper, out=values)
    indices = np.flatnonzero(good)
    mapping = np.full(n, -1, dtype=np.int64)
    mapping[indices] = np.arange(len(indices))
    oe = sparse.csr_matrix((values, (mapping[row], mapping[col])),
                           shape=(len(indices), len(indices)))
    oe.eliminate_zeros()
    # A full row of ones is zero after centering and must remain masked.
    active = np.ones(len(indices), dtype=bool)
    for i in np.flatnonzero(np.diff(oe.indptr) == len(indices)):
        if np.all(oe.data[oe.indptr[i]:oe.indptr[i + 1]] == 1):
            active[i] = False
    if not active.all():
        oe = oe[active][:, active]
        indices = indices[active]
    return oe, indices, support, initial_good


def solve_symmetric(matrix, n_eigs, solver_tol, solver_maxiter, random_state,
                    centered_sparse=False):
    """Return unit eigenvectors and measured residuals with reproducible starts."""
    n = matrix.shape[0]
    values = np.full(n_eigs, np.nan)
    vectors = np.full((n_eigs, n), np.nan)
    residuals = np.full(n_eigs, np.nan)
    if n == 0:
        return values, vectors, residuals
    if centered_sparse:
        operator = LinearOperator(
            (n, n), dtype=np.float64,
            matvec=lambda x: matrix @ x - np.sum(x),
            matmat=lambda x: matrix @ x - np.sum(x, axis=0, keepdims=True),
        )
    else:
        operator = matrix
    if n <= 64 or n_eigs >= n:
        if centered_sparse and n > 512:
            raise ValueError("Request fewer eigenvectors for a large sparse matrix")
        dense = matrix.toarray() - 1 if centered_sparse else matrix
        vals, vecs = linalg.eigh(dense, check_finite=False)
    else:
        start = np.random.default_rng(random_state).standard_normal(n)
        try:
            vals, vecs = eigsh(operator, k=n_eigs, which="LM", v0=start,
                               tol=solver_tol, maxiter=solver_maxiter)
        except ArpackNoConvergence as error:
            raise RuntimeError(
                "Compartment eigensolver did not converge; increase solver_maxiter "
                "or inspect coverage and the analysis view. No partial result was accepted."
            ) from error
    order = np.argsort(-np.abs(vals), kind="stable")[:min(n_eigs, n)]
    vals, vecs = vals[order], vecs[:, order]
    residual = np.linalg.norm(operator @ vecs - vecs * vals, axis=0) / np.maximum(1.0, np.abs(vals))
    if not np.isfinite(residual).all() or np.any(residual > max(1e-8, 10 * solver_tol)):
        raise RuntimeError("Compartment eigenpairs failed the numerical residual check")
    count = len(vals)
    values[:count], vectors[:count], residuals[:count] = vals, vecs.T, residual
    return values, vectors, residuals


def canonical_orientation(vectors):
    for vector in vectors:
        finite = np.flatnonzero(np.isfinite(vector))
        if len(finite):
            pivot = finite[np.argmax(np.abs(vector[finite]))]
            if vector[pivot] < 0:
                vector *= -1
    return vectors
