from collections import deque
from functools import partial, wraps
from inspect import signature
from itertools import islice
import logging
import os
import sys
import warnings

import bioframe
import multiprocess
import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def _read_cooler_attrs(clr, path):
    """Read a detached attribute dictionary through the public Cooler API.

    Parameters
    ----------
    clr : cooler.Cooler
        Cooler whose root group contains the dataset or group.
    path : str
        HDF5 path relative to the Cooler root, e.g. ``"bins/weight"``.
        Relative paths also select the correct resolution in an mcool file.

    Returns
    -------
    attrs : dict
        Attributes copied before the read-only file handle is closed.
        Missing objects raise KeyError, as with the former private method.
    """
    open_kws = dict(clr.open_kws)
    open_kws["mode"] = "r"
    with clr.open(**open_kws) as group:
        return dict(group[path].attrs)


def assign_view_paired(
    features,
    view_df,
    cols_paired=["chrom1", "start1", "end1", "chrom2", "start2", "end2"],
    cols_view=["chrom", "start", "end"],
    features_view_cols=["region1", "region2"],
    view_name_col="name",
    drop_unassigned=False,
):
    """Assign region names from the view to each feature

    Assigns a regular 1D view independently to each side of a bedpe-style dataframe.
    Will add two columns with region names (`features_view_cols`)

    Parameters
    ----------
    features : pd.DataFrame
        bedpe-style dataframe
    view_df : pandas.DataFrame
        ViewFrame specifying region start and ends for assignment. Attempts to
        convert dictionary and pd.Series formats to viewFrames.
    cols_paired : list of str
        The names of columns containing the chromosome, start and end of the
        genomic intervals. The default values are `"chrom1", "start1", "end1", "chrom2",
        "start2", "end2"`.
    cols_view : list of str
        The names of columns containing the chromosome, start and end of the
        genomic intervals in the view. The default values are `"chrom", "start", "end"`.
    features_view_cols : list of str
        Names of the columns where to save the assigned region names
    view_name_col : str
        Column of ``view_df`` with region names. Default "name".
    drop_unassigned : bool
        If True, drop intervals in df that do not overlap a region in the view.
        Default False.
    """
    features = features.copy()
    features.reset_index(inplace=True, drop=True)

    cols_left = cols_paired[:3]
    cols_right = cols_paired[3:]

    bioframe.core.checks.is_bedframe(features, raise_errors=True, cols=cols_left)
    bioframe.core.checks.is_bedframe(features, raise_errors=True, cols=cols_right)
    view_df = bioframe.core.construction.make_viewframe(
        view_df, view_name_col=view_name_col, cols=cols_view
    )
    features = bioframe.assign_view(
        features,
        view_df,
        drop_unassigned=drop_unassigned,
        df_view_col=features_view_cols[0],
        view_name_col=view_name_col,
        cols=cols_left,
        cols_view=cols_view,
    )
    features[cols_right[1:]] = features[cols_right[1:]].astype(
        int
    )
    features = bioframe.assign_view(
        features,
        view_df,
        drop_unassigned=drop_unassigned,
        df_view_col=features_view_cols[1],
        view_name_col=view_name_col,
        cols=cols_right,
        cols_view=cols_view,
    )
    return features


def assign_view_auto(
    features,
    view_df,
    cols_unpaired=["chrom", "start", "end"],
    cols_paired=["chrom1", "start1", "end1", "chrom2", "start2", "end2"],
    cols_view=["chrom", "start", "end"],
    features_view_col_unpaired="region",
    features_view_cols_paired=["region1", "region2"],
    view_name_col="name",
    drop_unassigned=False,
    combined_assignments_column="region",
    force=True,
):
    """Assign region names from the view to each feature

    Determines whether the `features` are unpaired (1D, bed-like) or paired (2D,
    bedpe-like) based on presence of column names (`cols_unpaired` vs `cols_paired`)
    Assigns a regular 1D view, independently to each side in case of paired features.
    Will add one or two columns with region names (`features_view_col_unpaired` or
    `features_view_cols_paired`) respectively, in case of unpaired and paired features.

    Parameters
    ----------
    features : pd.DataFrame
        bedpe-style dataframe
    view_df : pandas.DataFrame
        ViewFrame specifying region start and ends for assignment. Attempts to
        convert dictionary and pd.Series formats to viewFrames.
    cols_unpaired : list of str
        The names of columns containing the chromosome, start and end of the
        genomic intervals for unpaired features.
        The default values are `"chrom", "start", "end"`.
    cols_paired : list of str
        The names of columns containing the chromosome, start and end of the
        genomic intervals for paired features.
        The default values are `"chrom1", "start1", "end1", "chrom2", "start2", "end2"`.
    cols_view : list of str
        The names of columns containing the chromosome, start and end of the
        genomic intervals in the view. The default values are `"chrom", "start", "end"`.
    features_view_col_unpaired : str
        Name of the column where to save the assigned region name for unpaired features
    features_view_cols_paired : list of str
        Names of the columns where to save the assigned region names for paired features
    view_name_col : str
        Column of ``view_df`` with region names. Default "name".
    drop_unassigned : bool
        If True, drop intervals in `features` that do not overlap a region in the view.
        Default False.
    combined_assignments_column : str or None
        If set to a string value, will combine assignments from two sides of paired
        features when they match into column with this name: region name when regions
        assigned to both sides match, np.nan if not.
        Default "region"
    force : bool, True or False
        Recompute existing region assignments on a new frame. With False,
        retain existing assignments when all required columns are present.
    """
    if set(cols_unpaired).issubset(features.columns.astype(str)):
        if features_view_col_unpaired in features.columns:
            if not force:
                return features
            features = features.drop(columns=[features_view_col_unpaired])

        features = bioframe.assign_view(
            features,
            view_df,
            df_view_col=features_view_col_unpaired,
            view_name_col=view_name_col,
            cols=cols_unpaired,
            cols_view=cols_view,
            drop_unassigned=drop_unassigned,
        )

    elif set(cols_paired).issubset(features.columns.astype(str)):
        existing = [col for col in features_view_cols_paired if col in features.columns]
        if existing:
            if not force and len(existing) == len(features_view_cols_paired):
                return features
            features = features.drop(columns=existing)

        features = assign_view_paired(
            features=features,
            view_df=view_df,
            cols_paired=cols_paired,
            cols_view=cols_view,
            features_view_cols=features_view_cols_paired,
            view_name_col=view_name_col,
            drop_unassigned=drop_unassigned,
        )
        if combined_assignments_column:
            features[combined_assignments_column] = np.where(
                features[features_view_cols_paired[0]]
                == features[features_view_cols_paired[1]],
                features[features_view_cols_paired[0]],
                np.nan,
            )
    else:
        raise ValueError(
            "Could not determine whether features are paired using provided column names"
        )
    return features


def assign_regions(features, supports):
    """
    DEPRECATED. Will be removed in the future versions and replaced with bioframe.overlap()
    For each feature in features dataframe assign the genomic region (support)
    that overlaps with it. In case if feature overlaps multiple supports, the
    region with largest overlap will be reported.
    """

    index_name = features.index.name
    features = (
        features.copy()
        .reset_index()
        .rename({"index" if index_name is None else index_name: "native_order"}, axis=1)
    )  # Store the original features' order as a column with original index

    if "chrom" in features.columns:
        overlap = bioframe.overlap(
            features,
            supports,
            how="left",
            cols1=["chrom", "start", "end"],
            cols2=["chrom", "start", "end"],
            keep_order=True,
            return_overlap=True,
            suffixes=("_1", "_2"),
        )
        overlap_columns = overlap.columns  # To filter out duplicates later
        overlap["overlap_length"] = overlap["overlap_end"] - overlap["overlap_start"]
        # Filter out overlaps with multiple regions:
        overlap = (
            overlap.sort_values("overlap_length", ascending=False)
            .drop_duplicates(overlap_columns, keep="first")
            .sort_index()
        )
        features["region"] = overlap["name_2"]

    if "chrom1" in features.columns:
        for idx in ("1", "2"):
            overlap = bioframe.overlap(
                features,
                supports,
                how="left",
                cols1=[f"chrom{idx}", f"start{idx}", f"end{idx}"],
                cols2=[f"chrom", f"start", f"end"],
                keep_order=True,
                return_overlap=True,
                suffixes=("_1", "_2"),
            )
            overlap_columns = overlap.columns  # To filter out duplicates later
            overlap[f"overlap_length{idx}"] = (
                overlap[f"overlap_end{idx}"] - overlap[f"overlap_start{idx}"]
            )
            # Filter out overlaps with multiple regions:
            overlap = (
                overlap.sort_values(f"overlap_length{idx}", ascending=False)
                .drop_duplicates(overlap_columns, keep="first")
                .sort_index()
            )
            features[f"region{idx}"] = overlap["name_2"]

        # Form a single column with region names where region1 == region2, and np.nan in other cases:
        features["region"] = np.where(
            features["region1"] == features["region2"], features["region1"], np.nan
        )
        features = features.drop(
            ["region1", "region2"], axis=1
        )

    features = features.set_index("native_order")
    features.index.name = index_name
    return features


def assign_supports(features, supports, labels=False, suffix=""):
    """
    Assign support regions to a table of genomic intervals.
    Obsolete, replaced by assign_regions now.

    Parameters
    ----------
    features : DataFrame
        Dataframe with columns `chrom`, `start`, `end`
        or `chrom1`, `start1`, `end1`, `chrom2`, `start2`, `end2`
    supports : array-like
        Support areas

    """
    features = features.copy()
    supp_col = pd.Series(index=features.index, data=np.nan)

    c = "chrom" + suffix
    s = "start" + suffix
    e = "end" + suffix
    for col in (c, s, e):
        if col not in features.columns:
            raise ValueError(
                'Column "{}" not found in features data frame.'.format(col)
            )

    for i, region in enumerate(supports):
        # single-region support
        if len(region) in [3, 4]:
            sel = (features[c] == region[0]) & (features[e] > region[1])
            if region[2] is not None:
                sel &= features[s] < region[2]
        # paired-region support
        elif len(region) == 2:
            region1, region2 = region
            sel1 = (features[c] == region1[0]) & (features[e] > region1[1])
            if region1[2] is not None:
                sel1 &= features[s] < region1[2]
            sel2 = (features[c] == region2[0]) & (features[e] > region2[1])
            if region2[2] is not None:
                sel2 &= features[s] < region2[2]
            sel = sel1 | sel2
        supp_col.loc[sel] = i

    if labels:
        supp_col = supp_col.map(lambda i: supports[int(i)], na_action="ignore")

    return supp_col


def assign_regions_to_bins(bin_ids, regions_span):
    regions_binsorted = (
        regions_span[(regions_span["bin_start"] >= 0) & (regions_span["bin_end"] >= 0)]
        .sort_values(["bin_start", "bin_end"])
        .reset_index()
    )

    bin_reg_idx_lo = regions_span["bin_start"].searchsorted(bin_ids, "right") - 1
    bin_reg_idx_hi = regions_span["bin_end"].searchsorted(bin_ids, "right")
    mask_assigned = (bin_reg_idx_lo == bin_reg_idx_hi) & (bin_reg_idx_lo >= 0)

    region_ids = pd.array([pd.NA] * len(bin_ids))
    region_ids[mask_assigned] = regions_span["name"][bin_reg_idx_lo[mask_assigned]]

    return region_ids


def make_cooler_view(clr, ucsc_names=False):
    """
    Generate a full chromosome viewframe
    using cooler's chromsizes

    Parameters
    ----------
    clr :  cooler
        cooler-object to extract chromsizes
    ucsc_names : bool
        Use full UCSC formatted names instead
        of short chromosome names.

    Returns
    -------
    cooler_view : viewframe
        full chromosome viewframe
    """
    cooler_view = bioframe.make_viewframe(clr.chromsizes)
    if ucsc_names:
        # UCSC formatted names
        return cooler_view
    else:
        # rename back to short chromnames
        cooler_view["name"] = cooler_view["chrom"]
        return cooler_view


def view_from_track(track_df):
    bioframe.core.checks._verify_columns(track_df, ["chrom", "start", "end"])
    return bioframe.make_viewframe(
        [
            (chrom, df.start.min(), df.end.max())
            for chrom, df in track_df.groupby("chrom")
        ]
    )


def mask_cooler_bad_bins(track, bintable):
    """
    Mask (set to NaN) values in track where bin is masked in bintable.

    Currently used in `cli.get_saddle()`.
    TODO: determine if this should be used elsewhere.

    Parameters
    ----------
    track : tuple of (DataFrame, str)
        bedGraph-like dataframe along with the name of the value column.
    bintable : tuple of (DataFrame, str)
        bedGraph-like dataframe along with the name of the weight column.

    Returns
    -------
    track : DataFrame
        New bedGraph-like dataframe with bad bins masked in the value column
    """
    # TODO: update to new track format

    track, name = track

    bintable, clr_weight_name = bintable

    track = pd.merge(
        track[["chrom", "start", "end", name]], bintable, on=["chrom", "start", "end"]
    )
    track.loc[~np.isfinite(track[clr_weight_name]), name] = np.nan
    track = track[["chrom", "start", "end", name]]

    return track


def align_track_with_cooler(
    track,
    clr,
    view_df=None,
    clr_weight_name="weight",
    mask_clr_bad_bins=True,
    drop_track_na=True,
    *, check_bin_ends=False,
):
    """
    Sync a track dataframe with a cooler bintable.

    Checks that bin sizes match between a track and a cooler,
    merges the cooler bintable with the track, and
    propagates masked regions from a cooler bintable to a track.

    Parameters
    ----------
    track : pd.DataFrame
        bedGraph-like track DataFrame to check
    clr : cooler
        cooler object to check against
    view_df : bioframe.viewframe or None
        Optional viewframe of regions to check for their number of bins with assigned track values.
        If None, constructs a view_df from cooler chromsizes.
    clr_weight_name : str
        Name of the column in the bin table with weight
    mask_clr_bad_bins : bool
        Whether to propagate null bins from cooler bintable column clr_weight_name
        to the 'value' column of the output clr_track. Default True.
    drop_track_na : bool
        Whether to ignore missing values in the track (as if they are absent).
        Important for raising errors for unassigned regions and warnings for partial assignment.
        Default True, so NaN values are treated as not assigned.
        False means that NaN values are treated as assigned.
    check_bin_ends : bool
        Require each submitted interval overlapping the view to match a cooler
        bin's start and end exactly. By default, alignment uses bin starts and
        infers the track resolution from the median interval width.

    Returns
    -------
    clr_track
        track dataframe that has been aligned with the cooler bintable
        and has columns ['chrom','start','end','value']


    """
    from .checks import is_track, is_cooler_balanced

    try:
        is_track(track, raise_errors=True)
    except Exception as e:
        raise ValueError("invalid input track") from e

    coordinates = ["chrom", "start", "end"]
    track = track.iloc[:, :4].set_axis([*coordinates, "value"], axis="columns")
    if track.duplicated(["chrom", "start"]).any():
        raise ValueError("phasing track contains duplicate chromosome/start bins")

    join_columns = coordinates
    if not check_bin_ends:
        # The median allows a shorter or longer last bin on each chromosome.
        track_bin_width = int((track["end"] - track["start"]).median())
        if track_bin_width != clr.binsize:
            raise ValueError(
                "mismatch between track and cooler bin size, check track resolution"
            )
        join_columns = coordinates[:2]

    bins = clr.bins()
    clr_track = bins[coordinates][:]
    if clr_weight_name:
        try:
            is_cooler_balanced(clr, clr_weight_name=clr_weight_name, raise_errors=True)
        except Exception as e:
            raise ValueError(
                f"no column {clr_weight_name} detected in input cooler bintable"
            ) from e
        valid_bins = bins[clr_weight_name][:].notna()
    else:
        valid_bins = pd.Series(True, index=clr_track.index)

    track_bins = track.merge(
        clr_track[join_columns].assign(_bin_id=clr_track.index.astype("Int64")),
        how="left",
        on=join_columns,
        validate="one_to_one",
    )
    view_df = make_cooler_view(clr) if view_df is None else view_df
    matched = track_bins["_bin_id"].notna()
    if check_bin_ends and not matched.all():
        unmatched_intervals = track_bins.loc[~matched, coordinates]
        if not bioframe.overlap(
            unmatched_intervals,
            view_df[coordinates],
            how="inner",
            return_input=False,
            return_index=True,
        ).empty:
            raise ValueError(
                "track bin starts or bin ends do not match the cooler bin coordinates"
            )

    track_values = track_bins.loc[matched].set_index("_bin_id")["value"]
    clr_track["value"] = track_values.reindex(clr_track.index)

    # Count each valid bin in the requested view once. Full coverage of a
    # short view should not trigger a sparse whole-genome track warning.
    in_view = np.zeros(len(clr_track), dtype=bool)
    empty_region = None
    for region in view_df[coordinates].itertuples(index=False, name=None):
        track_region = bioframe.select(clr_track, region)
        in_view[track_region.index] = True
        if empty_region is None and (
            track_region.empty or (drop_track_na and not track_region["value"].notna().any())
        ):
            empty_region = region

    selected = valid_bins & in_view
    if drop_track_na:
        num_assigned_bins = (clr_track["value"].notna() & selected).sum()
    else:
        num_assigned_bins = selected.loc[track_values.index].sum()
    if num_assigned_bins == 0:
        raise ValueError("no track values assigned to cooler bintable in requested view")
    if num_assigned_bins < 0.5 * selected.sum():
        warnings.warn("less than 50% of valid bins have been assigned a value")
    if empty_region is not None:
        raise ValueError(
            f"no track values assigned to region {bioframe.to_ucsc_string(empty_region)}"
        )

    if mask_clr_bad_bins:
        clr_track.loc[~valid_bins, "value"] = np.nan

    return clr_track[["chrom", "start", "end", "value"]]


def _has_native_threads():
    # Python's threading module cannot see threads started by native libraries.
    try:
        with os.scandir("/proc/self/task") as tasks:
            next(tasks, None)
            return next(tasks, None) is not None
    except OSError:
        # If procfs is unavailable, there is no way to check that fork is safe.
        return True


def _map_chunk(func, items):
    return list(map(func, items))


def _executor_imap(executor, nproc, func, iterable, chunksize=1):
    """Map in input order while keeping a bounded number of chunks in flight."""
    if chunksize < 1:
        raise ValueError("chunksize must be >= 1.")
    items = iter(iterable)
    pending = deque()
    while chunk := tuple(islice(items, chunksize)):
        pending.append(executor.submit(_map_chunk, func, chunk))
        if len(pending) == 2 * nproc:
            yield from pending.popleft().result()
    while pending:
        yield from pending.popleft().result()


def pool_decorator(func):
    """Supply an ordered map to a function with a ``map_functor`` argument.

    For ``nproc > 1``, use workers from multiprocess, or start fresh interpreters
    when a Linux fork would copy a process with multiple threads.
    For a single worker, use the built-in map. A caller-supplied map takes
    precedence.

    Parameters
    ----------
    func : callable
        The function to be decorated.

    Returns
    -------
    A wrapper function that enables multiprocessing for the given function.
    """
    parameters = signature(func)

    @wraps(func)
    def wrapper(*args, **kwargs):
        supplied = parameters.bind(*args, **kwargs).arguments
        if "map_functor" in supplied:
            return func(*args, **kwargs)

        nproc = supplied.get("nproc", 1)
        if nproc <= 1:
            logger.info("fallback to serial implementation.")
            return func(*args, **kwargs, map_functor=map)

        configured_method = multiprocess.get_start_method(allow_none=True)
        start_method = configured_method or multiprocess.get_all_start_methods()[0]
        # Querying the default start method can already have selected fork.
        if start_method == "fork" and sys.platform == "linux" and _has_native_threads():
            from joblib.externals.loky import ProcessPoolExecutor
            from joblib.externals.loky.backend.context import get_context

            logger.info(f"starting {nproc} workers in fresh interpreters")
            executor = ProcessPoolExecutor(nproc, context=get_context("loky"))
            try:
                return func(
                    *args, **kwargs, map_functor=partial(_executor_imap, executor, nproc)
                )
            finally:
                executor.shutdown(kill_workers=True)

        logger.info(f"creating a Pool of {nproc} workers")
        with multiprocess.get_context(start_method).Pool(nproc) as pool:
            return func(*args, **kwargs, map_functor=pool.imap)

    return wrapper
