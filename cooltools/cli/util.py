import csv
import io
import os
import os.path as op
import shutil
import subprocess
import tempfile

import bioframe
import click
import numpy as np
import pandas as pd


def write_bigwig(df, chromsizes, outpath, value_field):
    """Write a genomic track with pyBigWig or the UCSC converter."""
    try:
        import pyBigWig
    except ImportError:
        pyBigWig = None
        converter = shutil.which("bedGraphToBigWig")
        if converter is None:
            raise click.ClickException(
                "BigWig output requires pyBigWig or bedGraphToBigWig."
            ) from None

    try:
        values = df[value_field].to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(values)
        track = df.loc[finite, ["chrom", "start", "end", value_field]].copy()
        track[value_field] = values[finite]
        track["chrom"] = track["chrom"].astype(str)
        header = {str(chrom): int(size) for chrom, size in chromsizes.items()}
        ends = track["chrom"].map(header)
        valid = (
            track["start"].ge(0)
            & track["end"].gt(track["start"])
            & track["end"].le(ends)
        )
        if not valid.fillna(False).all():
            raise ValueError("Track intervals must lie within the chromosome sizes.")

        with tempfile.TemporaryDirectory(dir=op.dirname(op.abspath(outpath))) as tempdir:
            temp_path = op.join(tempdir, "track.bw")
            if pyBigWig is None:
                result = bioframe.to_bigwig(
                    track, chromsizes, temp_path, value_field=value_field,
                    path_to_binary=converter,
                )
                result.check_returncode()
            else:
                track["chrom"] = pd.Categorical(
                    track["chrom"], categories=list(header), ordered=True
                )
                track = track.sort_values(["chrom", "start"])
                with pyBigWig.open(temp_path, "w") as writer:
                    writer.addHeader(list(header.items()))
                    if not track.empty:
                        writer.addEntries(
                            track["chrom"].tolist(),
                            track["start"].tolist(),
                            ends=track["end"].tolist(),
                            values=track[value_field].tolist(),
                        )
            os.replace(temp_path, outpath)
    except subprocess.CalledProcessError as err:
        details = err.stderr.decode(errors="replace").strip() if err.stderr else str(err)
        raise click.ClickException(f"Could not write BigWig {outpath}. {details}") from err
    except (OSError, RuntimeError, ValueError) as err:
        raise click.ClickException(f"Could not write BigWig {outpath}. {err}") from err


class TabularFilePath(click.Path):
    def __init__(
        self, default_column_index, exists=False, resolve_path=False, allow_dash=False
    ):
        """
        Parameters
        ----------
        default_column : str or int
            Name of desired column or 0-based column index.
        exists : bool
        resolve_path : bool

        Returns
        -------
        path to file, column name or index

        """
        self.default_column_index = default_column_index
        super().__init__(
            exists=exists, resolve_path=resolve_path, allow_dash=allow_dash
        )

    def convert(self, value, param, ctx):
        if value is None:
            return
        file_path, _, field = value.partition("::")
        file_path = super().convert(file_path, param, ctx)
        if not field:
            col = self.default_column_index
        elif field.isdigit():
            col = int(field) - 1  # assume one-based from command line
            if col < 0:
                self.fail('Expected one-based column number, received "0".', param, ctx)
        else:
            col = field
        return file_path, col


def sniff_for_header(file_path, sep="\t", comment="#"):
    """
    Warning: reads the entire file into a StringIO buffer!

    """
    with open(file_path, "r") as f:
        buf = io.StringIO(f.read())

    sample_lines = []
    for line in buf:
        if not line.startswith(comment):
            sample_lines.append(line)
            break
    for _ in range(10):
        sample_lines.append(buf.readline())
    buf.seek(0)

    has_header = csv.Sniffer().has_header("\n".join(sample_lines))
    if has_header:
        names = sample_lines[0].strip().split(sep)
    else:
        names = None

    return buf, names


def validate_csv(ctx, param, value, default_column):
    if value is None:
        return
    file_path, _, field_name = value.partition("::")
    if not op.exists(file_path):
        raise click.BadParameter(
            'Path not found: "{}"'.format(file_path), ctx=ctx, param=param
        )
    if not field_name:
        field_name = default_column
    elif field_name.isdigit():
        field_name = int(field_name)
    return file_path, field_name
