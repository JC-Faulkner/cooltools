import bz2
import gzip
import lzma
import shutil

import cooler
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from cooltools.api.rearrange import rearrange_cooler
from cooltools.cli import cli


HEADER = "chrom\tstart\tend\tname\tnew_chrom\tstrand\n"
ROW = "01\t0\t40\tNA\t1\t-\n"


@pytest.fixture
def rearrange_paths(tmp_path):
    source = tmp_path / "source.cool"
    output = tmp_path / "output.cool"
    bins = pd.DataFrame(
        {
            "chrom": "01",
            "start": [0, 10, 20, 30],
            "end": [10, 20, 30, 40],
            "weight": [0.5, 1.0, 2.0, 4.0],
        }
    )
    bin1, bin2 = np.triu_indices(len(bins))
    pixels = pd.DataFrame(
        {"bin1_id": bin1, "bin2_id": bin2, "count": np.arange(1, len(bin1) + 1)}
    )
    cooler.create_cooler(str(source), bins, pixels)
    shutil.copyfile(source, output)
    return source, output


def _run_cli(view, source, output, *options):
    return CliRunner().invoke(
        cli, ["rearrange", str(source), str(output), "--view", str(view), *options]
    )


@pytest.mark.parametrize("chunksize", ["-1", "0", "0.5"])
def test_cli_rejects_invalid_chunksize(tmp_path, rearrange_paths, chunksize):
    source, output = rearrange_paths
    view = tmp_path / "view.bed"
    view.write_text(ROW)
    before = output.read_bytes()

    result = _run_cli(view, source, output, "--chunksize", chunksize)

    assert result.exit_code == 2
    assert "--chunksize" in result.output
    assert output.read_bytes() == before


@pytest.mark.parametrize("chunksize", [-1, 0, 0.5, True, "2"])
def test_api_rejects_invalid_chunksize(rearrange_paths, chunksize):
    source, output = rearrange_paths
    view = pd.DataFrame({"chrom": ["01"], "start": [0], "end": [40], "name": ["NA"]})
    before = output.read_bytes()

    with pytest.raises(ValueError, match="chunksize must be a positive integer"):
        rearrange_cooler(cooler.Cooler(str(source)), view, str(output), chunksize=chunksize)

    assert output.read_bytes() == before


@pytest.mark.parametrize(
    "data,options,error",
    [
        pytest.param(HEADER.rstrip() + "\tstrand\n" + ROW.rstrip() + "\t+\n", (),
                     "duplicate column names", id="duplicate-strand-header"),
        pytest.param(HEADER.rstrip() + "\tnew_chrom\n" + ROW.rstrip() + "\t02\n", (),
                     "duplicate column names", id="duplicate-destination-header"),
        pytest.param(ROW.replace("\t1\t", "\t1\0truncated\t"), (), "NUL byte", id="nul"),
        pytest.param(ROW.replace("\t40\t", "\t0\t"), (), "positive length", id="zero-length"),
        pytest.param(ROW.replace("\tNA\t", "\t \t"), (), "Region names", id="blank-name"),
        pytest.param(ROW.replace("\t1\t", "\t \t"), (), "New chromosome names", id="blank-target"),
        pytest.param(HEADER.replace("strand", "direction") + ROW.replace("-", "reverse"),
                     ("--orientation-col", "direction"), "Invalid orientation", id="custom-strand"),
    ],
)
def test_invalid_view_preserves_existing_cooler(tmp_path, rearrange_paths, data, options, error):
    source, output = rearrange_paths
    view = tmp_path / "view.bed"
    view.write_text(data)
    before = output.read_bytes()

    result = _run_cli(view, source, output, *options)

    assert result.exit_code == 1
    assert error in (result.output or str(result.exception))
    assert output.read_bytes() == before


@pytest.mark.parametrize("strand", ["reverse", " - ", "-1", ".", "NA", "?", "−", " "])
def test_invalid_strand_preserves_existing_cooler(tmp_path, rearrange_paths, strand):
    source, output = rearrange_paths
    view = tmp_path / "view.bed"
    view.write_text(ROW.replace("-", strand))
    before = output.read_bytes()

    result = _run_cli(view, source, output)

    assert result.exit_code == 1
    assert "Invalid orientation" in str(result.exception)
    assert output.read_bytes() == before


def _bgzip(data):
    compressed = gzip.compress(data)
    block_size = len(compressed) + 8 - 1
    extra = b"\x06\x00BC\x02\x00" + block_size.to_bytes(2, "little")
    return compressed[:3] + b"\x04" + compressed[4:10] + extra + compressed[10:]


@pytest.mark.parametrize(
    "extension,compress",
    [("gz", gzip.compress), ("bgz", _bgzip), ("bz2", bz2.compress), ("xz", lzma.compress)],
    ids=["gzip", "bgzip", "bzip2", "xz"],
)
@pytest.mark.parametrize("header", [False, True])
def test_compressed_view_preserves_matrix(tmp_path, rearrange_paths, extension, compress, header):
    source, output = rearrange_paths
    view = tmp_path / f"view.bed.{extension}"
    data = (HEADER if header else "") + "01\t20\t40\tNA\tNULL\t-\n01\t0\t20\t001\n"
    view.write_bytes(compress(data.encode()))

    result = _run_cli(view, source, output, "--chunksize", "2")

    assert result.exit_code == 0, result.exception
    original = cooler.Cooler(str(source))
    rearranged = cooler.Cooler(str(output))
    assert rearranged.chromnames == ["NULL", "01"]
    order = np.array([3, 2, 0, 1])
    np.testing.assert_array_equal(
        rearranged.matrix(balance=False)[:], original.matrix(balance=False)[:][np.ix_(order, order)]
    )
    np.testing.assert_array_equal(rearranged.bins()[:]["weight"], original.bins()[:]["weight"].iloc[order])


def test_truncated_gzip_preserves_existing_cooler(tmp_path, rearrange_paths):
    source, output = rearrange_paths
    view = tmp_path / "view.bed.gz"
    view.write_bytes(gzip.compress((HEADER + ROW).encode())[:-4])
    before = output.read_bytes()

    result = _run_cli(view, source, output)

    assert result.exit_code == 1
    assert "Could not read the view file" in result.output
    assert output.read_bytes() == before
