import numpy as np
import scipy
import scipy.stats
import warnings

import pandas as pd
from ..lib import numutils
from ..lib import _compartment
from ..lib.checks import is_compatible_viewframe, is_cooler_balanced
from ..lib.common import (
    make_cooler_view, align_track_with_cooler, _read_cooler_attrs,
)

import bioframe


def _phase_eigs(eigvals, eigvecs, phasing_track, sort_metric=None):
    """
    Flip `eigvecs` to achieve a positive correlation with `phasing_track`.

    Parameters
    ----------
    sort_metric : str
        If provided, re-sort `eigenvecs` and `eigvals` in the order of
        decreasing correlation between phasing_track and eigenvector, using the
        specified measure of correlation. Possible values:
        'pearsonr' - sort by decreasing Pearson correlation.
        'var_explained' - sort by decreasing absolute amount of variation in
        `eigvecs` explained by `phasing_track` (i.e. R^2 * var(eigvec)).
        'MAD_explained' - sort by decreasing absolute amount of Median Absolute
        Deviation from the median of `eigvecs` explained by `phasing_track`
        (i.e. COMED(eigvec, phasing_track) * MAD(eigvec)).
        'spearmanr' - sort by decreasing Spearman correlation.
    """

    if sort_metric is False:  # historical trans_eig default
        sort_metric = None
    if sort_metric not in (None, "spearmanr", "pearsonr", "var_explained", "MAD_explained"):
        raise ValueError("Unknown sorting metric: {}".format(sort_metric))
    phasing_track = np.asarray(phasing_track, dtype=float)
    if phasing_track.shape != (eigvecs.shape[1],):
        raise ValueError("phasing_track must have one value per matrix bin")
    corrs = []
    for eigvec in eigvecs:
        mask = np.isfinite(eigvec) & np.isfinite(phasing_track)
        if (mask.sum() < 3 or np.ptp(phasing_track[mask]) == 0
                or np.ptp(eigvec[mask]) == 0):
            corr = np.nan
        elif sort_metric is None or sort_metric == "spearmanr":
            corr = scipy.stats.spearmanr(phasing_track[mask], eigvec[mask])[0]
        elif sort_metric == "pearsonr":
            corr = scipy.stats.pearsonr(phasing_track[mask], eigvec[mask])[0]
        elif sort_metric == "var_explained":
            corr = scipy.stats.pearsonr(phasing_track[mask], eigvec[mask])[0]
            # multiply by the sign to keep the phasing information
            corr = np.sign(corr) * corr * corr * np.var(eigvec[mask])
        elif sort_metric == "MAD_explained":
            corr = numutils.COMED(phasing_track[mask], eigvec[mask]) * numutils.MAD(
                eigvec[mask]
            )
        else:
            raise ValueError("Unknown sorting metric: {}".format(sort_metric))

        corrs.append(corr)

    # Undefined/zero correlations must not erase a valid eigenvector.
    unresolved = False
    for i in range(len(eigvecs)):
        if np.isfinite(corrs[i]) and corrs[i] != 0:
            eigvecs[i] *= np.sign(corrs[i])
        elif np.isfinite(eigvecs[i]).any():
            _compartment.canonical_orientation(eigvecs[i:i + 1])
            unresolved = True
    if unresolved:
        warnings.warn("Phasing track is uninformative for one or more eigenvectors; "
                      "retaining a deterministic orientation without assigning A/B meaning.",
                      UserWarning, stacklevel=2)

    if sort_metric is not None:
        idx = np.argsort(-np.nan_to_num(np.abs(corrs), nan=-np.inf), kind="stable")
        eigvals, eigvecs = eigvals[idx], eigvecs[idx]

    return eigvals, eigvecs


def cis_eig(
    A, n_eigs=3, phasing_track=None, ignore_diags=2, clip_percentile=0, sort_metric=None,
    *, backend="auto", min_bin_contacts=0, solver_tol=0.0,
    solver_maxiter=None, random_state=0, return_diagnostics=False,
):
    """
    Compute compartment eigenvectors on a dense or sparse cis matrix.

    Note that the amplitude of compartment eigenvectors is weighted by their
    corresponding eigenvalue

    Parameters
    ----------
    A : 2D array or scipy sparse matrix
        Balanced symmetric nonnegative contact matrix.
    n_eigs : int
        number of eigenvectors to compute
    phasing_track : 1D array, optional
        if provided, eigenvectors are flipped to achieve a positive correlation
        with `phasing_track`.
    ignore_diags : int
        the number of diagonals to ignore
    clip_percentile : float
        if >0 and <100, clip pixels with diagonal-normalized values
        higher than the specified percentile of matrix-wide values.
    sort_metric : str
        If provided, re-sort `eigenvecs` and `eigvals` in the order of
        decreasing correlation between phasing_track and eigenvector, using the
        specified measure of correlation. Possible values:
        'pearsonr' - sort by decreasing Pearson correlation.
        'var_explained' - sort by decreasing absolute amount of variation in
        `eigvecs` explained by `phasing_track` (i.e. R^2 * var(eigvec))
        'MAD_explained' - sort by decreasing absolute amount of Median Absolute
        Deviation from the median of `eigvecs` explained by `phasing_track`
        (i.e. COMED(eigvec, phasing_track) * MAD(eigvec)).
        'spearmanr' - sort by decreasing Spearman correlation.
        This option is designed to report the most "biologically" informative
        eigenvectors first, and prevent eigenvector swapping caused by
        translocations. In reality, however, sometimes it shows poor
        performance and may lead to reporting of non-informative eigenvectors.
        Off by default.

    backend : {"auto", "dense", "sparse"}
        Auto follows the input storage type. Sparse computation preserves
        implicit zeros through an O/E-minus-rank-one linear operator.
    min_bin_contacts : int
        Optional minimum number of observed nonzero partners outside the
        ignored diagonals. Zero preserves the upstream coverage mask.
    solver_tol, solver_maxiter : float, int or None
        ARPACK tolerance and iteration limit. Zero tolerance requests machine
        precision. Nonconvergence is reported instead of accepting partial pairs.
    random_state : int
        Seed for the deterministic eigensolver starting vector.
    return_diagnostics : bool
        Append a dictionary with coverage, residual and phasing diagnostics.


    Returns
    -------
    eigenvalues, eigenvectors

    .. note:: ALWAYS check your EVs by eye. The first one occasionally does
              not reflect the compartment structure, but instead describes
              chromosomal arms or translocation blowouts.

    """
    _compartment.validate_options(n_eigs, ignore_diags, clip_percentile,
                                  min_bin_contacts, solver_tol, solver_maxiter)
    if backend not in ("auto", "dense", "sparse"):
        raise ValueError("backend must be 'auto', 'dense' or 'sparse'")
    if backend == "auto":
        backend = "sparse" if scipy.sparse.issparse(A) else "dense"
    if backend == "dense" and scipy.sparse.issparse(A):
        A = A.toarray()
    prepare = (_compartment.prepare_sparse if backend == "sparse"
               else _compartment.prepare_dense)
    matrix, indices, support, initial_good = prepare(
        A, ignore_diags, clip_percentile, min_bin_contacts)
    n_bins = len(support)
    eigvecs = np.full((n_eigs, n_bins), np.nan)
    eigvals, residuals = np.full(n_eigs, np.nan), np.full(n_eigs, np.nan)
    if matrix is not None:
        eigvals, vectors, residuals = _compartment.solve_symmetric(
            matrix, n_eigs, solver_tol, solver_maxiter, random_state,
            centered_sparse=backend == "sparse")
        eigvecs[:, indices] = vectors * np.sqrt(np.abs(eigvals))[:, None]
    if phasing_track is not None:
        eigvals, eigvecs = _phase_eigs(eigvals, eigvecs, phasing_track, sort_metric)
    else:
        _compartment.canonical_orientation(eigvecs)
        if sort_metric is not None:
            raise ValueError("sort_metric requires a phasing_track")
    if not return_diagnostics:
        return eigvals, eigvecs
    finite_residuals = residuals[np.isfinite(residuals)]
    magnitude = np.sort(np.abs(eigvals[np.isfinite(eigvals)]))[::-1]
    diagnostics = {
        "backend": backend, "n_bins": n_bins,
        "n_valid_bins": len(indices) if matrix is not None else 0,
        "n_supported_bins": int(np.sum(initial_good & (support > 0))),
        "median_nonzero_partners": float(np.median(support[initial_good])) if initial_good.any() else 0.0,
        "min_bin_contacts": min_bin_contacts,
        "solver_residual_max": float(finite_residuals.max()) if len(finite_residuals) else np.nan,
        "leading_abs_gap": float((magnitude[0] - magnitude[1]) / magnitude[0])
        if len(magnitude) > 1 and magnitude[0] > 0 else np.nan,
    }
    for i, vector in enumerate(eigvecs, 1):
        track = np.asarray(phasing_track, dtype=float) if phasing_track is not None else np.full(n_bins, np.nan)
        valid = np.isfinite(track) & np.isfinite(vector)
        informative = valid.sum() >= 3 and np.ptp(track[valid]) > 0 and np.ptp(vector[valid]) > 0
        diagnostics[f"E{i}_phasing_n"] = int(valid.sum())
        diagnostics[f"E{i}_phasing_spearman"] = float(scipy.stats.spearmanr(track[valid], vector[valid])[0]) if informative else np.nan
    return eigvals, eigvecs, diagnostics


def _trans_partition(partition, n_bins, *, allow_subset=False):
    """Validate absolute cooler offsets or the full extent of a dense matrix."""
    bounds = np.asarray(partition)
    if (bounds.ndim != 1 or bounds.size < 3 or bounds.dtype.kind not in "iu"
            or bounds[0] < 0 or bounds[-1] > n_bins
            or np.any(bounds[1:] <= bounds[:-1])
            or (not allow_subset and (bounds[0] != 0 or bounds[-1] != n_bins))):
        raise ValueError(
            "Invalid partition: expected at least two regions with strictly "
            f"increasing integer bin offsets between 0 and {n_bins}"
        )
    return bounds.astype(np.intp, copy=False)


def _filter_heatmap(A, transmask, perc_top, perc_bottom):
    tdata = A[transmask]
    if not tdata.size:
        raise ValueError("No valid trans contacts between partitions")
    if not np.isfinite(tdata).all():
        raise ValueError("Nonfinite trans contacts between valid bins")
    lim = np.percentile(tdata, perc_top)
    np.minimum(tdata, lim, out=tdata)
    A[transmask] = tdata

    marg = np.sum(A, axis=0)
    marg_nz = marg[marg > 0]
    if not marg_nz.size:
        raise ValueError("No positive trans contacts after clipping")
    min_cutoff = np.percentile(marg_nz, perc_bottom)
    dropmask = (marg > 0) & (marg < min_cutoff)
    A[dropmask, :] = 0
    A[:, dropmask] = 0
    return A


def _fake_cis_seeded(A, partition, valid_bins, rng):
    """Fill valid cis pixels in place using a local random generator."""
    block_bounds = np.searchsorted(valid_bins, partition)

    for start, stop in zip(block_bounds[:-1], block_bounds[1:]):
        cis_bins = valid_bins[start:stop]
        if not len(cis_bins):
            continue
        trans_bins = np.concatenate((valid_bins[:start], valid_bins[stop:]))
        n_sources = len(trans_bins)

        for offset, i in enumerate(cis_bins):
            targets = cis_bins[offset:]
            # Both endpoints share the same trans bins. Sample uniformly
            # across the two endpoint/source sets without rejection.
            draws = rng.integers(2 * n_sources, size=len(targets))
            source_rows = np.where(draws < n_sources, i, targets)
            values = A[source_rows, trans_bins[draws % n_sources]]
            A[i, targets] = A[targets, i] = values


def trans_eig(
    A,
    partition,
    n_eigs=3,
    perc_top=99.95,
    perc_bottom=1,
    phasing_track=None,
    sort_metric=False,
    random_state=None,
):
    """
    Compute compartmentalization eigenvectors on trans contact data

    Parameters
    ----------
    A : 2D array
        Balanced, symmetric, nonnegative contact matrix. Empty bins and
        bins masked with NaN are excluded. Computation uses float64.
    partition : sequence of int
        bin offset of each contiguous region to treat separately (e.g.,
        chromosomes or chromosome arms). Supply at least two regions,
        starting at 0 and ending at the number of bins.
    n_eigs : int
        number of eigenvectors to compute; default = 3
    perc_top : float (percentile)
        filter - clip trans blowout contacts above this cutoff; default = 99.95
    perc_bottom : float (percentile)
        filter - remove bins with trans coverage below this cutoff; default=1
    phasing_track : 1D array, optional
        If provided, eigenvectors are flipped to achieve a positive correlation
        with `phasing_track`. Without a track, the first finite entry of greatest
        absolute magnitude in each eigenvector is made nonnegative. Use an
        informative phasing track to assign A/B compartment labels.
    sort_metric : str
        If provided, re-sort `eigenvecs` and `eigvals` in the order of
        decreasing correlation between phasing_track and eigenvector, using the
        specified measure of correlation. Possible values:
        'pearsonr' - sort by decreasing Pearson correlation.
        'var_explained' - sort by decreasing absolute amount of variation in
        `eigvecs` explained by `phasing_track` (i.e. R^2 * var(eigvec))
        'MAD_explained' - sort by decreasing absolute amount of Median Absolute
        Deviation from the median of `eigvecs` explained by `phasing_track`
        (i.e. COMED(eigvec, phasing_track) * MAD(eigvec)).
        'spearmanr' - sort by decreasing Spearman correlation.
        This option is designed to report the most "biologically" informative
        eigenvectors first, and prevent eigenvector swapping caused by
        translocations. In reality, however, sometimes it shows poor
        performance and may lead to reporting of non-informative eigenvectors.
        Off by default.
    random_state : nonnegative int, optional
        Seed for sampling replacement cis contacts and initializing the
        eigensolver. None uses the default unseeded workflow.


    Returns
    -------
    eigenvalues, eigenvectors

    .. note:: ALWAYS check your EVs by eye. The first one occasionally does
          not reflect the compartment structure, but instead describes
          chromosomal arms or translocation blowouts.


    """
    sample_rng = solver_rng = None
    if random_state is not None:
        if (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, (int, np.integer))
            or random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None")
        sample_seed, solver_seed = np.random.SeedSequence(int(random_state)).spawn(2)
        sample_rng = np.random.default_rng(sample_seed)
        solver_rng = np.random.default_rng(solver_seed)

    if (isinstance(n_eigs, (bool, np.bool_))
            or not isinstance(n_eigs, (int, np.integer)) or n_eigs < 1):
        raise ValueError("n_eigs must be a positive integer")
    if phasing_track is None and sort_metric is not None and sort_metric is not False:
        raise ValueError("sort_metric requires a phasing_track")

    # Both clipping and balancing write fractional values into this copy.
    A = np.array(A, dtype=np.float64, copy=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("The trans contact matrix must be square")
    partition = _trans_partition(partition, len(A))
    for lo, hi in zip(partition[:-1], partition[1:]):
        A[lo:hi, lo:hi] = 0
    if np.any(A < 0) or np.isinf(A).any():
        raise ValueError("Expected nonnegative trans contacts without infinities")
    # Check symmetry before a coverage filter can hide one-sided contacts.
    for lo in range(0, len(A), 128):
        if not np.allclose(A[lo:lo + 128], A.T[lo:lo + 128], rtol=1e-7,
                           atol=0, equal_nan=True):
            raise ValueError("The trans contact matrix must be symmetric")

    part_ids = np.repeat(np.arange(len(partition) - 1), np.diff(partition))
    is_trans = part_ids[:, None] != part_ids[None, :]
    good = np.nansum(A, axis=0) > 0
    A[~good, :] = 0
    A[:, ~good] = 0
    _filter_heatmap(A, is_trans & np.logical_and.outer(good, good), perc_top, perc_bottom)

    # A fixed absolute coverage threshold would make the result depend on the
    # scale of the weights. Both samplers must use the same post-filter bins.
    good = A.sum(axis=0) > 0
    valid_bins = np.flatnonzero(good)
    if not valid_bins.size or part_ids[valid_bins[0]] == part_ids[valid_bins[-1]]:
        raise ValueError("No trans contacts between partitions after filtering")
    if sample_rng is None:
        cismask = (~is_trans).astype(np.uint8)
        cismask[~good, :] = 2
        cismask[:, ~good] = 2
    for _ in range(2):
        if sample_rng is None:
            numutils.fake_cis(A, cismask)
        else:
            _fake_cis_seeded(A, partition, valid_bins, sample_rng)
        A = numutils.iterative_correction_symmetric(A)[0]

    # Test the range before centering: the mean of a constant array may
    # differ from its entries by one rounding unit.
    contacts = A[np.logical_and.outer(good, good)]
    if np.ptp(contacts) == 0:
        raise ValueError("No variation in balanced trans contacts")
    mean = contacts.mean()
    del contacts
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("Invalid mean trans contact after balancing")
    A -= mean
    A /= mean
    A[~good, :] = 0
    A[:, ~good] = 0
    eigvecs, eigvals = numutils.get_eig(A, n_eigs, mask_zero_rows=True, rng=solver_rng)

    eigvecs /= np.sqrt(np.nansum(eigvecs ** 2, axis=1))[:, None]
    eigvecs *= np.sqrt(np.abs(eigvals))[:, None]
    if phasing_track is not None:
        eigvals, eigvecs = _phase_eigs(eigvals, eigvecs, phasing_track, sort_metric)
    else:
        _compartment.canonical_orientation(eigvecs)

    return eigvals, eigvecs


def eigs_cis(
    clr,
    phasing_track=None,
    view_df=None,
    n_eigs=3,
    clr_weight_name="weight",
    ignore_diags=None,
    clip_percentile=99.9,
    sort_metric=None,
    map=map,
    *, backend="auto", dense_threshold=4000, min_bin_contacts=0,
    solver_tol=0.0, solver_maxiter=None, random_state=0,
    return_diagnostics=False,
):
    """
    Compute compartment eigenvector for a given cooler `clr` in a number of
    symmetric intra chromosomal regions defined in view_df (cis-regions), or for each
    chromosome.

    Note that the amplitude of compartment eigenvectors is weighted by their
    corresponding eigenvalue. Eigenvectors can be oriented by passing a binned
    `phasing_track` with the same resolution as the cooler.


    Parameters
    ----------
    clr : cooler
        cooler object to fetch data from
    phasing_track : DataFrame
        binned track with the same resolution as cooler bins, the fourth column is
        used to phase the eigenvectors, flipping them to achieve a positive correlation.
    view_df : iterable or DataFrame, optional
        if provided, eigenvectors are calculated for the regions of the view only,
        otherwise chromosome-wide eigenvectors are computed, for chromosomes
        specified in phasing_track.
    n_eigs : int
        number of eigenvectors to compute
    clr_weight_name : str
        name of the column with balancing weights to be used.
    ignore_diags : int, optional
        the number of diagonals to ignore. Derived from cooler metadata
        if not specified.
    clip_percentile : float
        if >0 and <100, clip pixels with diagonal-normalized values
        higher than the specified percentile of matrix-wide values.
    sort_metric : str
        If provided, re-sort `eigenvecs` and `eigvals` in the order of
        decreasing correlation between phasing_track and eigenvector, using the
        specified measure of correlation. Possible values:
        'pearsonr' - sort by decreasing Pearson correlation.
        'var_explained' - sort by decreasing absolute amount of variation in
        `eigvecs` explained by `phasing_track` (i.e. R^2 * var(eigvec))
        'MAD_explained' - sort by decreasing absolute amount of Median Absolute
        Deviation from the median of `eigvecs` explained by `phasing_track`
        (i.e. COMED(eigvec, phasing_track) * MAD(eigvec)).
        'spearmanr' - sort by decreasing Spearman correlation.
        This option is designed to report the most "biologically" informative
        eigenvectors first, and prevent eigenvector swapping caused by
        translocations. In reality, however, sometimes it shows poor
        performance and may lead to reporting of non-informative eigenvectors.
        Off by default.
    map : callable, optional
        Map functor implementation.
    backend : {"auto", "dense", "sparse"}
        Auto uses sparse contact loading for regions with at least
        ``dense_threshold`` bins, avoiding a dense chromosome matrix.
    dense_threshold : int
        Region size at which automatic sparse computation starts (4000 bins).
        This is a storage choice, not a change to genomic resolution.
    min_bin_contacts, solver_tol, solver_maxiter, random_state
        See :func:`cis_eig` for coverage filtering and solver controls.
    return_diagnostics : bool
        Append a per-region DataFrame of coverage, residual and phasing metrics.
    Returns
    -------
    eigvals, eigvec_table -> DataFrames with eigenvalues for each region and
    a table of eigenvectors filled in the `bins` table.
    .. note:: ALWAYS check your EVs by eye. The first one occasionally does
              not reflect the compartment structure, but instead describes
              chromosomal arms or translocation blowouts. Possible mitigations:
              employ `view_df` (e.g. arms) to avoid issues with chromosomal arms,
              consider blacklisting regions with translocations during balancing.
    """

    if backend not in ("auto", "dense", "sparse"):
        raise ValueError("backend must be 'auto', 'dense' or 'sparse'")
    if not isinstance(dense_threshold, (int, np.integer)) or dense_threshold < 1:
        raise ValueError("dense_threshold must be a positive integer")
    if view_df is None:
        view_df = make_cooler_view(clr)
    else:
        try:
            _ = is_compatible_viewframe(
                view_df,
                clr,
                check_sorting=True,
                raise_errors=True,
            )
        except Exception as e:
            raise ValueError("view_df is not a valid viewframe or incompatible") from e

    try:
        _ = is_cooler_balanced(clr, clr_weight_name, raise_errors=True)
    except Exception as e:
        raise ValueError(
            f"provided cooler is not balanced or {clr_weight_name} is missing"
        ) from e

    ignore_diags = (
        _read_cooler_attrs(clr, f"bins/{clr_weight_name}").get("ignore_diags", 2)
        if ignore_diags is None
        else ignore_diags
    )

    bins = clr.bins()[:]

    # Adjacent views must not share a partially overlapping bin: otherwise one
    # region's eigenvector can silently overwrite the other's at an arm boundary.
    for chrom, start, end in view_df[['chrom', 'start', 'end']].itertuples(index=False, name=None):
        lo, hi = clr.extent((chrom, start, end))
        if hi <= lo or bins.iloc[lo]['start'] != start or bins.iloc[hi - 1]['end'] != end:
            raise ValueError('Compartment view boundaries must align with cooler bin edges')

    if phasing_track is not None:
        phasing_track = align_track_with_cooler(
            phasing_track,
            clr,
            view_df=view_df,
            clr_weight_name=clr_weight_name,
            mask_clr_bad_bins=True,
            # Missing phasing values must not remove the contact eigenvectors.
            # Per-region diagnostics report whether orientation is informative.
            drop_track_na=False,
            check_bin_ends=True,
        )

    eigvec_table = bioframe.assign_view(bins, view_df).dropna(subset=["view_region"], axis=0)
    eigvec_table = eigvec_table.loc[:, bins.columns]
    eigvec_columns = [f"E{i + 1}" for i in range(n_eigs)]
    for ev_col in eigvec_columns:
        eigvec_table[ev_col] = np.nan

    eigvals_table = view_df.copy()
    eigval_columns = [f"eigval{i + 1}" for i in range(n_eigs)]
    for eval_col in eigval_columns:
        eigvals_table[eval_col] = np.nan

    def _each(region):
        """
        perform eigen decomposition for a given region
        assuming safety checks are done outside of this
        function.
        Parameters
        ----------
        region: tuple-like
            tuple of the form (chroms,start,end,*)
        Returns
        -------
        _region, eigvals, eigvecs -> ndarrays
            array of eigenvalues and an array eigenvectors
        """
        _region = region[:3]
        lo, hi = clr.extent(_region)
        chosen = ("sparse" if hi - lo >= dense_threshold else "dense") if backend == "auto" else backend
        A = clr.matrix(balance=clr_weight_name, sparse=chosen == "sparse").fetch(_region)

        if phasing_track is not None:
            phasing_track_region = bioframe.select(phasing_track, _region)
            phasing_track_region_values = phasing_track_region["value"].values
        else:
            phasing_track_region_values = None

        eigvals, eigvecs, diagnostics = cis_eig(
            A,
            n_eigs=n_eigs,
            ignore_diags=ignore_diags,
            phasing_track=phasing_track_region_values,
            clip_percentile=clip_percentile,
            sort_metric=sort_metric,
            backend=chosen,
            min_bin_contacts=min_bin_contacts,
            solver_tol=solver_tol,
            solver_maxiter=solver_maxiter,
            random_state=random_state,
            return_diagnostics=True,
        )
        diagnostics.update(chrom=_region[0], start=_region[1], end=_region[2], name=region[3])
        return _region, eigvals, eigvecs, diagnostics

    # The mapper must preserve view order.
    results = map(_each, view_df[["chrom", "start", "end", "name"]].values)

    diagnostics_rows = []
    for _region, _eigvals, _eigvecs, diagnostics in results:
        idx = bioframe.select(eigvec_table, _region).index
        eigvec_table.loc[idx, eigvec_columns] = _eigvecs.T
        idx = bioframe.select(eigvals_table, _region).index
        eigvals_table.loc[idx, eigval_columns] = _eigvals
        diagnostics_rows.append(diagnostics)

    if return_diagnostics:
        return eigvals_table, eigvec_table, pd.DataFrame(diagnostics_rows)
    return eigvals_table, eigvec_table


def eigs_trans(
    clr,
    phasing_track=None,
    n_eigs=3,
    partition=None,
    clr_weight_name="weight",
    sort_metric=None,
    *,
    random_state=None,
    **kwargs,
):
    """Compute trans eigenvectors from a balanced cooler.

    Pass a nonnegative integer as ``random_state`` to seed replacement cis
    contacts and the eigensolver. A custom ``partition`` contains absolute
    cooler bin offsets and may select a contiguous subset of the genome.
    See ``trans_eig`` for the other options.
    """

    try:
        _ = is_cooler_balanced(clr, clr_weight_name, raise_errors=True)
    except Exception as e:
        raise ValueError(
            f"provided cooler is not balanced or {clr_weight_name} is missing"
        ) from e

    n_bins = len(clr.bins())
    if partition is None:
        partition = [clr.offset(chrom) for chrom in clr.chromnames] + [n_bins]
    partition = _trans_partition(partition, n_bins, allow_subset=True)
    lo, hi = partition[0], partition[-1]
    bins = clr.bins()[lo:hi]
    if phasing_track is not None:
        view_df = None
        if lo != 0 or hi != n_bins:
            view_df = (
                bins.groupby("chrom", observed=True, sort=False)
                .agg(start=("start", "min"), end=("end", "max"))
                .reset_index()
            )
        phasing_track = align_track_with_cooler(
            phasing_track,
            clr,
            view_df=view_df,
            clr_weight_name=clr_weight_name,
            mask_clr_bad_bins=True,
            drop_track_na=True,
            check_bin_ends=True,
        )
        phasing_track_values = phasing_track["value"].values[lo:hi]
    else:
        phasing_track_values = None

    A = clr.matrix(balance=clr_weight_name)[lo:hi, lo:hi]
    eigvals, eigvecs = trans_eig(
        A,
        partition - lo,
        n_eigs=n_eigs,
        phasing_track=phasing_track_values,
        sort_metric=sort_metric,
        random_state=random_state,
        **kwargs,
    )

    eigvec_table = bins.copy()
    for i, eigvec in enumerate(eigvecs):
        eigvec_table[f"E{i + 1}"] = eigvec

    eigvals = pd.DataFrame(
        data=np.atleast_2d(eigvals),
        columns=[f"eigval{i + 1}" for i in range(n_eigs)],
    )
    return eigvals, eigvec_table
