import os.path as op
import subprocess
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from skimage.filters import threshold_li, threshold_otsu

from cooltools.cli import cli, util

from cooltools.api.insulation import (
    calculate_insulation_score,
    find_boundaries,
    insul_diamond,
    insulation,
    _find_insulating_boundaries_dense,
)


def test_insulation_cli(request, tmpdir):

    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    window = 10_000_000
    out_prefix = op.join(tmpdir, "CN.insulation.tsv")
    runner = CliRunner()
    result = runner.invoke(cli, ["insulation", "-o", out_prefix, in_cool, str(window)])
    assert result.exit_code == 0, result.exception
    table = pd.read_csv(out_prefix, sep="\t")
    assert table[f"log2_insulation_score_{window}"].notna().any()


def test_insulation_cli_bigwig(request, tmp_path):
    pyBigWig = pytest.importorskip("pyBigWig")
    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    out_path = tmp_path / "CN.insulation.tsv"
    windows = (10_000_000, 1_000_000)
    result = CliRunner().invoke(
        cli, ["insulation", "--bigwig", "-o", str(out_path), in_cool, *map(str, windows)]
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out_path, sep="\t")
    chromsizes = cooler.Cooler(in_cool).chromsizes.to_dict()
    for window in windows:
        score = f"log2_insulation_score_{window}"
        finite = table[np.isfinite(table[score])]
        assert finite.empty == (window == 1_000_000)
        with pyBigWig.open(f"{out_path}.{window}.bw") as track:
            assert list(track.chroms().items()) == list(chromsizes.items())
            for chrom in chromsizes:
                expected = finite.loc[finite["chrom"] == chrom, ["start", "end", score]]
                intervals = track.intervals(chrom) or ()
                assert [(start, end) for start, end, _ in intervals] == list(
                    expected[["start", "end"]].itertuples(index=False, name=None)
                )
                np.testing.assert_allclose(
                    [value for _, _, value in intervals], expected[score]
                )


def test_insulation_cli_failed_bigwig_converter(request, tmp_path, monkeypatch):
    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    out_path = tmp_path / "CN.insulation.tsv"
    window = 10_000_000
    bigwig_path = tmp_path / f"{out_path.name}.{window}.bw"
    bigwig_path.write_bytes(b"existing track")

    def fail_conversion(df, chromsizes, outpath, value_field, path_to_binary):
        Path(outpath).write_bytes(b"partial track")
        return subprocess.CompletedProcess([], 1, stderr=b"conversion failed")

    monkeypatch.setitem(sys.modules, "pyBigWig", None)
    monkeypatch.setattr(util.shutil, "which", lambda cmd: cmd)
    monkeypatch.setattr(util.bioframe, "to_bigwig", fail_conversion)

    result = CliRunner().invoke(
        cli, ["insulation", "--bigwig", "-o", str(out_path), in_cool, str(window)]
    )
    assert result.exit_code == 1
    assert "conversion failed" in result.output
    assert bigwig_path.read_bytes() == b"existing track"


def test_insulation_cli_nobalance(request, tmpdir):

    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    window = 10_000_000
    out_prefix = op.join(tmpdir, "CN.insulation.tsv")
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "insulation",
            "-o",
            out_prefix,
            "--clr-weight-name",
            "",
            "--ignore-diags",
            "1",
            in_cool,
            str(window),
        ],
    )
    assert result.exit_code == 0, result.exception
    table = pd.read_csv(out_prefix, sep="\t")
    assert table[f"log2_insulation_score_{window}"].notna().any()
    assert not table["is_bad_bin"].any()


@pytest.mark.parametrize(
    "options, message",
    [([], "Missing argument 'WINDOW'"), (["--bigwig", "10000000"], "--output")],
)
def test_insulation_cli_rejects_incomplete_arguments(options, message):
    result = CliRunner().invoke(cli, ["insulation", "unused.cool", *options])
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize(
    "windows, threshold, threshold_func",
    [(10_000_000, "Li", threshold_li), (["10_000_000", 1_000_000], "Otsu", threshold_otsu)],
)
def test_insulation_thresholds_with_sparse_boundary_scores(
    request, windows, threshold, threshold_func
):
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    table = insulation(clr, windows, threshold=threshold)
    strengths = table["boundary_strength_10000000"]
    assert strengths.isna().any() and strengths.notna().any()
    cutoff = threshold_func(strengths.dropna().to_numpy())
    np.testing.assert_array_equal(table["is_boundary_10000000"], strengths >= cutoff)
    if isinstance(windows, list):
        assert table["boundary_strength_1000000"].isna().all()
        assert not table["is_boundary_1000000"].any()


def test_find_boundaries_preserves_rows_and_uses_genomic_order():
    table = pd.DataFrame(
        {
            "region": ["r"] * 7,
            "start": np.arange(7),
            "is_bad_bin": [True, False, False, False, False, False, False],
            "log2_insulation_score_10": [0.0, 2.0, 0.0, 2.0, -2.0, 2.0, 0.0],
            "n_valid_pixels_10": np.ones(7),
        }
    ).iloc[[4, 1, 5, 0, 3, 2, 6]]
    table.index = pd.Index([7, 7, 3, 2, 2, 5, 5], name="bin_id")
    original = table.copy()

    result = find_boundaries(table, min_dist_bad_bin=2)

    pd.testing.assert_frame_equal(table, original)
    pd.testing.assert_frame_equal(result[original.columns], original)
    np.testing.assert_array_equal(result["dist_bad_bin"], [3, 1, 2, 0, 3, 2, 1])
    np.testing.assert_allclose(result["boundary_strength_10"], [4, *[np.nan] * 6])


def test_find_boundaries_does_not_modify_input():
    table = pd.DataFrame(
        {
            "region": ["r"],
            "start": [0],
            "log2_insulation_score_10": [0.0],
            "n_valid_pixels_10": [1],
        }
    )
    original = table.copy()

    find_boundaries(table)

    pd.testing.assert_frame_equal(table, original)


def test_calculate_insulation_score(request):
    clr_path = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    clr = cooler.Cooler(clr_path)
    windows = [10_000_000, 20_000_000]

    # I. Regular insulation, check presence of columns for each window:
    insulation = calculate_insulation_score(clr, windows)
    assert {f"log2_insulation_score_{window}" for window in windows}.issubset(
        insulation.columns
    )
    assert {f"n_valid_pixels_{window}" for window in windows}.issubset(
        insulation.columns
    )
    # check multiprocessed result
    insulation_pooled = calculate_insulation_score(clr, windows, nproc=3)
    assert insulation.equals(insulation_pooled)

    # II. Insulation with masking bad bins
    insulation = calculate_insulation_score(clr, 10_000_000, min_dist_bad_bin=1)
    # All bins closer than 1 to bad bins are filled with np.nans:
    assert np.all(
        np.isnan(insulation.query("dist_bad_bin==0")["log2_insulation_score_10000000"])
    )
    # Some of the bins at the distance 1 (above threshold) are not np.nans:
    assert np.any(
        ~np.isnan(insulation.query("dist_bad_bin==1")["log2_insulation_score_10000000"])
    )
    # check multiprocessed result
    insulation_pooled = calculate_insulation_score(clr, 10_000_000, min_dist_bad_bin=1, nproc=3)
    assert insulation.equals(insulation_pooled)

    # III. Insulation for separate view:
    region = pd.DataFrame(
        {"chrom": ["chr1"], "start": [0], "end": [10_000_000], "name": ["fragment01"]}
    )
    insulation = calculate_insulation_score(
        clr, 10_000_000, min_dist_bad_bin=0, view_df=region
    )
    assert len(insulation) == 10
    # check multiprocessed result
    insulation_pooled = calculate_insulation_score(
        clr, 10_000_000, min_dist_bad_bin=0, view_df=region, nproc=3
    )
    assert insulation.equals(insulation_pooled)

    # IV. Insulation with string or float inputs for window sizes should work.
    calculate_insulation_score(clr, '10_000_000')
    calculate_insulation_score(clr, '10_000_000', nproc=3)


def test_find_boundaries(request):
    clr_path = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    clr = cooler.Cooler(clr_path)
    windows = [10_000_000, 20_000_000]

    # I. Regular boundaries, check presence of columns for each window:
    insulation = calculate_insulation_score(clr, windows)
    boundaries = find_boundaries(insulation)
    assert {f"boundary_strength_{window}" for window in windows}.issubset(
        boundaries.columns
    )


def test_insul_diamond(request):
    clr_path = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    clr = cooler.Cooler(clr_path)

    # Pixel query
    from cooltools.lib._query import CSRSelector

    nbins = len(clr.bins())
    chunksize = 10_000
    selector = CSRSelector(
        clr.open("r"), shape=(nbins, nbins), field="count", chunksize=chunksize
    )
    c0 = 0
    c1 = 10
    pixel_query = selector[c0:c1, c0:c1]

    # Define bins with different weights:
    bins = pd.DataFrame(
        [
            ["chr1", 0, 1000000, 1, 0.1, 0.01],
            ["chr1", 1000000, 2000000, 1, 0.1, 0.01],
            ["chr1", 2000000, 3000000, 1, 0.1, 0.01],
            ["chr1", 3000000, 4000000, 1, 0.1, 0.01],
            ["chr1", 4000000, 5000000, 1, 0.1, 0.01],
            ["chr1", 5000000, 6000000, 1, 0.1, 0.01],
            ["chr1", 6000000, 7000000, 1, 0.1, 0.01],
            ["chr1", 7000000, 8000000, 1, 0.1, 0.01],
            ["chr1", 8000000, 9000000, 1, 0.1, 0.01],
            ["chr1", 9000000, 10000000, 1, 0.1, 0.01],
        ],
        columns=["chrom", "start", "end", "weight", "weight_cis", "weight_trans"],
    )

    # Run insul_diamond:
    score, n_pixels, sum_balanced, sum_counts = insul_diamond(
        pixel_query,
        bins,
        window=3,
        ignore_diags=2,
        norm_by_median=False,
        clr_weight_name="weight",
    )

    assert np.allclose(sum_balanced, sum_counts)

    score, n_pixels, sum_balanced, sum_counts = insul_diamond(
        pixel_query,
        bins,
        window=3,
        ignore_diags=2,
        norm_by_median=False,
        clr_weight_name="weight_cis",
    )

    assert np.allclose(sum_balanced, 0.01 * sum_counts)


def test_insulation_sparse_vs_dense(request):
    clr_path = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    clr = cooler.Cooler(clr_path)
    insul_dense = _find_insulating_boundaries_dense(
        clr,
        10_000_000,
        clr_weight_name="weight",
        min_dist_bad_bin=0,
        ignore_diags=2,
    )

    insulation_sparse = calculate_insulation_score(
        clr, 10_000_000, clr_weight_name="weight", min_dist_bad_bin=0, ignore_diags=2
    )
    boundaries_sparse = find_boundaries(insulation_sparse)

    assert np.allclose(
        insul_dense["log2_insulation_score_10000000"],
        boundaries_sparse["log2_insulation_score_10000000"],
        equal_nan=True,
    )
