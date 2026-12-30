import gzip

import pandas as pd
import numpy as np
import cooler

from .. import api

from ..lib.common import make_cooler_view
from ..lib.io import read_viewframe_from_file, read_expected_from_file

import click
from functools import partial
from . import cli
from .util import validate_csv
import h5py


BED_COLUMNS = ["chrom", "start", "end"]
BEDPE_COLUMNS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]


def _read_features(path, format):
    opener = gzip.open if path.endswith((".gz", ".bgz")) else open
    with opener(path, "rt") as stream:
        for line in stream:
            if line.strip() and not line.startswith("#"):
                fields = line.rstrip("\r\n").split("\t")
                break
        else:
            raise click.BadParameter(
                "Pileup requires at least one feature", param_hint="FEATURES_PATH"
            )

        header = set(BED_COLUMNS).issubset(fields) or set(BEDPE_COLUMNS).issubset(fields)
        if format == "auto":
            if header:
                format = "bedpe" if set(BEDPE_COLUMNS).issubset(fields) else "bed"
            elif len(fields) >= 6:
                try:
                    int(fields[4])
                    int(fields[5])
                    format = "bedpe"
                except ValueError:
                    format = "bed"
            else:
                format = "bed"

        columns = BEDPE_COLUMNS if format == "bedpe" else BED_COLUMNS
        chrom_columns = [name for name in columns if name.startswith("chrom")]
        # Parse only empty chromosome fields as missing. Keep numeric NA parsing.
        converters = {name: lambda text: text or np.nan for name in chrom_columns}
        dtypes = {name: np.int64 for name in columns if name not in chrom_columns}
        stream.seek(0)
        if header:
            features = pd.read_table(
                stream,
                comment="#",
                usecols=columns,
                dtype=dtypes,
                converters=converters,
            )
        else:
            features = pd.read_table(
                stream,
                comment="#",
                header=None,
                usecols=range(len(columns)),
                names=columns,
                dtype=dtypes,
                converters=converters,
            )

    if features.empty:
        raise click.BadParameter(
            "Pileup requires at least one feature", param_hint="FEATURES_PATH"
        )
    return features


@cli.command()
@click.argument("cool_path", metavar="COOL_PATH", type=str)
@click.argument("features", metavar="FEATURES_PATH", type=str)
@click.option(
    "--view",
    "--regions",
    help="Path to a BED file which defines which regions of the chromosomes to use. "
    " Required if EXPECTED_PATH is provided"
    " Note that '--regions' is the deprecated name of the option. Use '--view' instead. ",
    default=None,
    type=str,
)
@click.option(
    "--expected",
    help="Path to the expected table. If provided, outputs OOE pileup. "
    " if not provided, outputs regular pileup. ",
    type=str,
    default=None,
    callback=partial(validate_csv, default_column="balanced.avg"),
)
@click.option(
    "--flank",
    help="Size of flanks.",
    type=int,
    default=100000,
    show_default=True,
)
@click.option(
    "--features-format",
    help="Input format for plain or gzip-compressed BED or BEDPE files.",
    default="auto",
    type=click.Choice(["auto", "BED", "BEDPE"], case_sensitive=False),
)
@click.option(
    "--clr-weight-name",
    help="Use balancing weights with this name. Pass an empty string to use raw counts.",
    type=str,
    default="weight",
    show_default=True,
)
@click.option(
    "-o",
    "--out",
    help="Save output pileup as NPZ/HDF5 file.",
    required=True,
)
@click.option(
    "--out-format",
    help="Type of output.",
    default="NPZ",
    type=click.Choice(["NPZ", "HDF5"], case_sensitive=False),
    show_default=True,
)
@click.option(
    "--store-snips",
    help="Flag indicating whether snips should be stored. ",
    is_flag=True,
    default=False,
)
@click.option(
    "-p",
    "--nproc",
    help="Number of processes to split the work between."
    " [default: 1, i.e. no process pool]",
    default=1,
    type=int,
)
@click.option(
    "--ignore-diags",
    help="The number of diagonals to ignore. By default, equals"
    " the number of diagonals ignored during IC balancing.",
    type=int,
    default=None,
    show_default=True,
)
@click.option(
    "--aggregate",
    help="Function for calculating aggregate signal. ",
    default="none",
    type=click.Choice(
        ["none", "mean", "median", "std", "min", "max"], case_sensitive=False
    ),
    show_default=True,
)
@click.option(
    "-v", "--verbose", help="Enable verbose output", is_flag=True, default=False
)
def pileup(
    cool_path,
    features,
    view,
    expected,
    flank,
    features_format,
    clr_weight_name,
    out,
    out_format,
    store_snips,
    nproc,
    ignore_diags,
    aggregate,
    verbose,
):
    """
    Perform retrieval of the snippets from .cool file.

    COOL_PATH : The path to a .cool file with a Hi-C map. Use the
    '::' syntax to specify a group path in a multicooler file.

    FEATURES_PATH : the path to a BED or BEDPE-like file that contains features for snipping windows.
    If BED, then the features are on-diagonal. If BEDPE, then the features
    can be off-diagonal (but not in trans or between different regions in the view).

    """

    clr = cooler.Cooler(cool_path)
    cooler_view_df = make_cooler_view(clr)

    features_df = _read_features(features, features_format.lower())

    if view is None:
        view_df = cooler_view_df
    else:
        view_df = read_viewframe_from_file(view, clr, check_sorting=True)

    # Out-of-view features produce missing snippets (bioframe issue #126).

    if expected is None:
        expected_value_col = None
    else:
        expected_path, expected_value_col = expected
        expected_value_cols = [
            expected_value_col,
        ]
        expected = read_expected_from_file(
            expected_path,
            contact_type="cis",
            expected_value_cols=expected_value_cols,
            verify_view=view_df,
            verify_cooler=clr,
        )

    stack = api.snipping.pileup(
        clr,
        features_df,
        view_df=view_df,
        expected_df=expected,
        expected_value_col=expected_value_col,
        flank=flank,
        min_diag="auto" if ignore_diags is None else ignore_diags,
        clr_weight_name=clr_weight_name or None,
        nproc=nproc,
    )

    aggregate = aggregate.lower()
    if aggregate in ("mean", "none"):
        agg_func = np.nanmean
    elif aggregate == "median":
        agg_func = np.nanmedian
    elif aggregate == "min":
        agg_func = np.nanmin
    elif aggregate == "max":
        agg_func = np.nanmax
    elif aggregate == "std":
        agg_func = np.nanstd
    else:
        raise ValueError(
            f"Aggregation mode {aggregate} not supported. Please use mean/median/min/max/std."
        )

    # Masked diagonals and out-of-view windows may have no observations.
    pileup = np.full(stack.shape[1:], np.nan)
    for row, values in enumerate(stack.transpose(1, 0, 2)):
        present = (~np.isnan(values)).any(axis=0)
        if present.any():
            pileup[row, present] = agg_func(values[:, present], axis=0)

    if out_format.lower() == "npz":
        if store_snips:
            np.savez(out, pileup=pileup, stack=stack)
        else:
            np.savez(out, pileup=pileup)
    elif out_format.lower() == "hdf5":
        with h5py.File(out, "w") as h5:
            h5.create_dataset("pileup", data=pileup)
            if store_snips:
                h5.create_dataset("stack", data=stack)
