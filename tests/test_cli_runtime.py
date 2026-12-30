"""Check CLI behavior in a process shared with other analysis libraries."""
import gzip
import subprocess
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import click
import cooler
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from cooltools.cli import cli
from cooltools.cli.util import write_bigwig


def test_import_respects_host_logging_and_warning_filters():
    check = """
import logging, warnings
import pandas as pd
import click
marker = object()
click.core._verify_python3_env = marker
root = logging.getLogger()
before = (list(root.handlers), root.level)
warnings.simplefilter("error", pd.errors.PerformanceWarning)
import cooltools
from cooltools.cli import cli
assert (root.handlers, root.level) == before
assert click.core._verify_python3_env is marker
try:
    warnings.warn("test", pd.errors.PerformanceWarning)
except pd.errors.PerformanceWarning:
    pass
else:
    raise AssertionError("pandas warnings were disabled")
"""
    subprocess.run([sys.executable, "-c", check], check=True)


@pytest.mark.parametrize("aggregate", ["mean", "median", "std", "min", "max"])
def test_compressed_features_and_missing_diagonals(tmp_path, aggregate):
    path = Path(__file__).parent / "data" / "sin_eigs_mat.cool"
    features = tmp_path / "peaks.bed.gz"
    output = tmp_path / "pileup.npz"
    with gzip.open(features, "wt") as f:
        f.write("# example\nchr1\t100\t110\nchr1\t200\t210\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = CliRunner().invoke(cli, [
            "pileup", str(path), str(features), "--flank", "30", "--ignore-diags", "2",
            "--aggregate", aggregate, "--store-snips", "-o", str(output)
        ], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    with np.load(output) as data:
        stack = data["stack"]
        assert stack.shape == (2, 7, 7)
        assert np.isnan(data["pileup"].diagonal()).all()
        np.testing.assert_allclose(data["pileup"][0, 4], getattr(np, aggregate)(stack[:, 0, 4]))


def test_coverage_bigwig_requires_output():
    result = CliRunner().invoke(
        cli, ["coverage", "missing.cool", "--bigwig"], catch_exceptions=False
    )
    assert result.exit_code == 2
    assert "--bigwig requires --output" in result.output


@pytest.mark.parametrize(
    "command, extra_args, tsv_suffix, tracks",
    [
        (
            "coverage",
            ["--ignore-diags", "0"],
            ".tsv",
            {".tsv.cis.bw": "cov_cis_raw", ".tsv.tot.bw": "cov_tot_raw"},
        ),
        ("eigs-cis", [], ".cis.vecs.tsv", {".cis.bw": "E1"}),
        ("eigs-trans", [], ".trans.vecs.tsv", {".trans.bw": "E1"}),
        ("virtual4c", ["chr1:100-130"], ".tsv", {".bw": "balanced"}),
    ],
)
def test_bigwig_tracks_match_tsv(tmp_path, command, extra_args, tsv_suffix, tracks):
    pybigwig = pytest.importorskip("pyBigWig")
    path = Path(__file__).parent / "data" / "sin_eigs_mat.cool"
    prefix = str(tmp_path / "track")
    tsv = prefix + tsv_suffix
    output = tsv if command == "coverage" else prefix
    result = CliRunner().invoke(
        cli, [command, str(path), *extra_args, "-o", output, "--bigwig"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    table = pd.read_table(tsv)
    chromsizes = cooler.Cooler(str(path)).chromsizes.to_dict()
    for suffix, column in tracks.items():
        assert table[column].notna().any()
        with pybigwig.open(prefix + suffix) as bw:
            assert bw.chroms() == chromsizes
            for chrom in chromsizes:
                rows = table.loc[table.chrom == chrom, ["start", "end", column]]
                expected = rows.dropna().astype({column: np.float32})
                assert list(bw.intervals(chrom) or ()) == list(
                    expected.itertuples(index=False, name=None)
                )


@pytest.mark.parametrize("numpy_enabled", [0, 1])
def test_bigwig_writer_array_and_list_inputs(tmp_path, monkeypatch, numpy_enabled):
    max_coordinate = np.iinfo(np.uint32).max
    chromsizes = {"chr2": max_coordinate, "chr1": 20}
    track = pd.DataFrame({
        "chrom": ["chr1", "chr2", "chr2", "chr2"],
        "start": [0.0, max_coordinate - 1.0, 0.0, 1.0],
        "end": [1.0, float(max_coordinate), 1.0, 2.0],
        "score": [0.25, 0.5, 0.75, np.inf],
    })

    def add_header(header):
        assert header == list(chromsizes.items())

    def add_entries(chroms, starts, ends, values):
        assert isinstance(chroms, list)
        assert chroms == ["chr2", "chr2", "chr1"]
        for array, dtype in [(starts, np.uint32), (ends, np.uint32), (values, np.float32)]:
            if numpy_enabled:
                assert isinstance(array, np.ndarray)
                assert array.dtype == dtype
                assert array.flags.c_contiguous
            else:
                assert isinstance(array, list)
        assert list(starts) == [0, max_coordinate - 1, 0]
        assert list(ends) == [1, max_coordinate, 1]
        assert list(values) == [0.75, 0.5, 0.25]

    @contextmanager
    def open_bigwig(path, mode):
        assert mode == "w"
        yield SimpleNamespace(addHeader=add_header, addEntries=add_entries)
        Path(path).write_bytes(b"bigwig")

    monkeypatch.setitem(
        sys.modules, "pyBigWig", SimpleNamespace(numpy=numpy_enabled, open=open_bigwig)
    )
    output = tmp_path / "track.bw"
    write_bigwig(track, chromsizes, output, "score")
    assert output.read_bytes() == b"bigwig"


@pytest.mark.parametrize(
    "start, end, size, score, message",
    [
        (-1, 1, 10, 1, "must lie within"),
        (2, 1, 10, 1, "must lie within"),
        (0, 11, 10, 1, "must lie within"),
        (0, 2**32, 2**32 - 1, 1, "must lie within"),
        (0.5, 1, 10, 1, "must be integers"),
        (0, 1.5, 10, 1, "must be integers"),
        (0, 1, 0, 1, "Invalid BigWig chromosome size"),
        (0, 1, 2.5, 1, "Invalid BigWig chromosome size"),
        (0, 1, 2**32, 1, "Invalid BigWig chromosome size"),
        (0, 1, 10, 1e100, "must fit in a BigWig float32"),
    ],
)
def test_bigwig_writer_rejects_invalid_input_atomically(
    tmp_path, monkeypatch, start, end, size, score, message
):
    def unexpected_open(*args):
        pytest.fail("The writer opened before input validation finished")

    monkeypatch.setitem(
        sys.modules, "pyBigWig", SimpleNamespace(numpy=1, open=unexpected_open)
    )
    output = tmp_path / "track.bw"
    output.write_bytes(b"existing output")
    track = pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [end], "score": [score]})
    with pytest.raises(click.ClickException, match=message):
        write_bigwig(track, {"chr1": size}, output, "score")
    assert output.read_bytes() == b"existing output"
