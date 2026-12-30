import bz2
import gzip
import lzma
import zlib
from pathlib import Path

import click
import cooler
import pandas as pd

from .. import api
from . import cli


_VIEW_OPENERS = {
    ".gz": gzip.open,
    ".bgz": gzip.open,
    ".bz2": bz2.open,
    ".xz": lzma.open,
}


def _read_view(path, new_chrom_col=None, orientation_col=None):
    default_names = ["chrom", "start", "end", "name", "new_chrom", "strand"]
    text_columns = {"chrom", "name", "new_chrom", "strand", new_chrom_col, orientation_col}
    text_columns.difference_update({None, "start", "end"})
    opener = _VIEW_OPENERS.get(Path(path).suffix.lower(), open)
    try:
        with opener(path, "rb") as source:
            # The C parser truncates fields at NUL bytes. Reading through EOF also
            # checks for truncated compressed data before the output is opened.
            for block in iter(lambda: source.read(1024 * 1024), b""):
                if b"\0" in block:
                    raise click.ClickException("The view file contains a NUL byte.")
            source.seek(0)
            first_row = pd.read_table(
                source, header=None, nrows=1, dtype=str, keep_default_na=False
            ).iloc[0]
            # A header names the required viewframe columns, even for one region.
            has_header = set(default_names[:4]).issubset(first_row)
            if has_header and first_row.duplicated().any():
                raise click.ClickException("The view header has duplicate column names.")
            source.seek(0)
            view_df = pd.read_table(
                source,
                names=None if has_header else default_names,
                dtype=dict.fromkeys(text_columns, str),
                keep_default_na=False,
                na_values=[""],
            )
    except pd.errors.EmptyDataError as err:
        raise click.ClickException("The view file contains no regions.") from err
    except (OSError, EOFError, UnicodeError, lzma.LZMAError, zlib.error, pd.errors.ParserError) as err:
        raise click.ClickException(f"Could not read the view file. {err}") from err

    if view_df.empty:
        raise click.ClickException("The view file contains no regions.")
    # Pandas may interpret excess fields as an index and shift every column.
    if not isinstance(view_df.index, pd.RangeIndex):
        raise click.ClickException("A view row has more fields than the view columns.")
    return view_df


@cli.command()
@click.argument("in_path", metavar="IN_PATH", type=str, nargs=1)
@click.argument("out_path", metavar="OUT_PATH", type=str, nargs=1)
@click.option(
    "--view",
    help="Path to a BED-like file which defines which regions of the chromosomes to use"
    " and in what order. Supports gzip, BGZF (.bgz), bzip2, and xz files."
    " Using --new-chrom-col and --orientation-col you can specify the"
    " new chromosome names and whether to invert each region (optional)",
    default=None,
    required=True,
    type=str,
)
@click.option(
    "--new-chrom-col",
    help="Column name in the view with new chromosome names."
    " If not provided and there is no column named 'new_chrom' in the view file, uses"
    " original chromosome names",
    default=None,
    type=str,
)
@click.option(
    "--orientation-col",
    help="Column name in the view with orientations of each region (+ or -)."
    " If not provided and there is no column named 'strand' in the view file, assumes"
    " all are forward oriented",
    default=None,
    type=str,
)
@click.option(
    "--assembly",
    help="The name of the assembly for the new cooler. If None, uses the same as in the"
    " original cooler.",
    default=None,
    type=str,
)
@click.option(
    "--chunksize",
    help="The number of pixels loaded and processed per step of computation.",
    type=click.IntRange(min=1),
    default=int(1e7),
    show_default=True,
)
@click.option(
    "--mode",
    help="(w)rite or (a)ppend to the output file (default: w)",
    default="w",
    type=click.Choice(["w", "a"], case_sensitive=False),
)
def rearrange(
    in_path, out_path, view, new_chrom_col, orientation_col, assembly, chunksize, mode
):
    """Rearrange data from a cooler according to a new genomic view

    Parameters
    ----------
    IN_PATH : str
        .cool file (or URI) with data to rearrange.
    OUT_PATH : str
        .cool file (or URI) to save the rearrange data.
    view : str
        Path to a BED-like file which defines which regions of the chromosomes to use
        and in what order. Has to be a valid viewframe (columns corresponding to region
        coordinates followed by the region name), with potential additional columns.
        Using --new-chrom-col and --orientation-col you can specify the new chromosome
        names and whether to invert each region (optional).
        For a file without a header, columns five and six are `new_chrom` and
        `strand`, respectively, if present.
    new_chrom_col : str
        Column name in the view with new chromosome names.
        If not provided and there is no column named 'new_chrom' in the view file, uses
        original chromosome names.
    orientation_col : str
        Column name in the view with orientations of each region (+ or -). - means the
        region will be inverted.
        If not provided and there is no column named 'strand' in the view file, assumes
        all are forward oriented.
    assembly : str
        The name of the assembly for the new cooler. If None, uses the same as in the
        original cooler.
    chunksize : int
        The number of pixels loaded and processed per step of computation.
    mode : str
        (w)rite or (a)ppend to the output file (default: w)
    """
    clr = cooler.Cooler(in_path)
    view_df = _read_view(view, new_chrom_col, orientation_col)
    if new_chrom_col is None:
        new_chrom_col = "new_chrom"
    elif new_chrom_col not in view_df.columns:
        raise ValueError(f"New chrom col {new_chrom_col} not found in view columns")
    if orientation_col is None:
        orientation_col = "strand"
    elif orientation_col not in view_df.columns:
        raise ValueError(f"Orientation col {orientation_col} not found in view columns")

    # The API supplies defaults for absent columns. Fill blank cells in columns
    # that the file includes.
    if new_chrom_col in view_df.columns:
        view_df[new_chrom_col] = view_df[new_chrom_col].fillna(view_df["chrom"])
    if orientation_col in view_df.columns:
        view_df[orientation_col] = view_df[orientation_col].fillna("+")
    api.rearrange.rearrange_cooler(
        clr,
        view_df,
        out_path,
        new_chrom_col=new_chrom_col,
        orientation_col=orientation_col,
        assembly=assembly,
        chunksize=chunksize,
        mode=mode,
    )
