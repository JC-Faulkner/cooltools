"""Check CLI behavior in a process shared with other analysis libraries."""
import gzip
import subprocess
import sys
import warnings
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from cooltools.cli import cli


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
