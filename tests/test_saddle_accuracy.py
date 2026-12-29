"""Numerical checks for the saddle API and its CLI outputs."""
import warnings

import cooler
from click.testing import CliRunner
import numpy as np
import pandas as pd
import pytest

from cooltools import digitize, saddle
from cooltools.api import saddle as saddle_api
from cooltools.cli import cli
from cooltools.lib.checks import is_valid_expected


@pytest.fixture
def data(tmp_path):
    uri = str(tmp_path / "test.mcool") + "::/resolutions/100"
    bins = cooler.binnify(pd.Series({"chr1": 700, "chr2": 500}), 100)
    bins["weight"] = 1.0
    bins.loc[3, "weight"] = np.nan
    i, j = np.triu_indices(len(bins))
    counts = (i + 3 * j) % 7
    pixels = pd.DataFrame({"bin1_id": i, "bin2_id": j, "count": counts})
    cooler.create_cooler(uri, bins, pixels, ordered=True)
    track = bins.iloc[:, :3].copy()
    track["E1"] = [-2., -1., -.6, .1, 0., 1., 1.1, -.2, .6, np.nan, .3, -.5]
    exp = pd.DataFrame({
        "region1": bins.chrom, "region2": bins.chrom, "dist": bins.start // 100,
        "n_valid": [7, 6, 5, 4, 3, 2, 1, 5, 4, 3, 2, 1],
        "balanced.avg": [np.nan, 0., 3., 1., 2., 3., 2., np.nan, 1., 2., 3., 4.],
    })
    return cooler.Cooler(uri), track, exp


@pytest.mark.parametrize("mode", ["quantile", "linear"])
def test_closed_upper_edge(mode):
    track = pd.DataFrame({"chrom": "x", "start": range(5), "end": range(1, 6),
                          "x": [-1., -.2, .4, 1., 1.]})
    kwargs = {"qrange": (0, 1)} if mode == "quantile" else {"vrange": (-1, 1)}
    result, _ = digitize(track, 2, **kwargs)
    assert list(result["x.d"])[-2:] == [2, 2]
    assert track.x.iloc[-1] == 1.


@pytest.mark.parametrize("kind", ["cis", "trans"])
@pytest.mark.parametrize("predigitized", [False, True])
def test_pixel_oracle(data, kind, predigitized, monkeypatch):
    clr, track, expected = data
    labels = [0, 1, 1, -1, 2, 2, 3, 1, 2, -1, 2, 1]
    dense = clr.matrix()[:]
    sums, counts = np.zeros((2, 4, 4))
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if min(a, b) < 0 or not np.isfinite(dense[i, j]):
                continue
            if kind == "trans":
                if not i < 7 <= j:
                    continue
                den = 5.
            else:
                d = abs(i - j)
                if (i < 7) != (j < 7) or not 1 <= d <= 4:
                    continue
                den = expected["balanced.avg"].iloc[d + (0 if i < 7 else 7)]
                if den == 0:
                    continue
            sums[a, b] += dense[i, j] / den
            counts[a, b] += 1
    if kind == "trans":
        expected = pd.DataFrame({"region1": ["chr1"], "region2": ["chr2"],
                                 "n_valid": [30], "balanced.avg": [5.]})
    if predigitized:
        track, _ = digitize(track, 2, vrange=(-1., 1.))
    monkeypatch.setattr(saddle_api, "_BLOCK_CELLS", 14, raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = saddle(clr, expected.iloc[::-1], track, kind,
                     None if predigitized else 2, vrange=(-1., 1.),
                     min_diag=1, max_diag=4)
    np.testing.assert_allclose(got[0], sums + sums.T)
    np.testing.assert_array_equal(got[1], counts + counts.T)


def test_invalid_distances_and_trans_pairs(data):
    clr, track, exp = data
    exp.loc[4, "dist"] = 9
    assert not is_valid_expected(exp, "cis", verify_cooler=clr,
                                 expected_value_cols=["balanced.avg"])
    bad = pd.DataFrame({"region1": ["chr1"], "region2": ["chr1"],
                        "n_valid": [1], "balanced.avg": [1.]})
    assert not is_valid_expected(bad, "trans", expected_value_cols=["balanced.avg"])


def test_saddle_cli_empty_cells_and_strength(data, tmp_path):
    clr, track, exp = data
    out = str(tmp_path / "saddle")
    track.to_csv(out + ".tsv", sep="\t", index=False)
    exp.to_csv(out + ".exp", sep="\t", index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = CliRunner().invoke(cli, [
            "saddle", "--out-prefix", out, "--strength", "--vrange", "-1", "1",
            "--n-bins", "4", clr.uri, out + ".tsv", out + ".exp",
        ], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    with np.load(out + ".saddledump.npz") as saved:
        missing = saved["saddlecounts"] == 0
        assert missing.any()
        assert np.isnan(saved["saddledata"][missing]).all()
        assert saved["saddle_strength"].shape == (4,)


def test_prebinned_trans_matches_reordered_chromosomes(data):
    clr, track, _ = data
    track["chrom"] = pd.Categorical(track["chrom"], categories=["chr2", "chr1"])
    encoded, _ = digitize(track, 2, vrange=(-1., 1.))
    expected = pd.DataFrame({"region1": ["chr1"], "region2": ["chr2"],
                             "n_valid": [30], "balanced.avg": [5.]})
    sums, counts = saddle(clr, expected, encoded, "trans", None)
    assert counts.sum() == 2 * 6 * 4
    assert sums.sum() > 0
    expected["balanced.avg"] = pd.array([pd.NA], dtype="Float64")
    _, missing = saddle(clr, expected, encoded, "trans", None)
    assert not missing.any()


def test_saddle_strength_excludes_outliers(data, tmp_path):
    clr, track, exp = data
    out = str(tmp_path / "corners")
    track.to_csv(out + ".tsv", sep="\t", index=False)
    exp.to_csv(out + ".exp", sep="\t", index=False)
    result = CliRunner().invoke(cli, [
        "saddle", "--out-prefix", out, "--strength", "--vrange", "-1", "1",
        "--n-bins", "2", "--min-dist", "0", clr.uri, out + ".tsv", out + ".exp",
    ], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    with np.load(out + ".saddledump.npz") as saved:
        counts = saved["saddlecounts"][1:-1, 1:-1]
        values = saved["saddledata"][1:-1, 1:-1]
        within = np.nansum(counts.diagonal() * values.diagonal()) / counts.trace()
        np.testing.assert_allclose(saved["saddle_strength"][1], within / values[0, 1])


def test_saddle_cli_default_uses_the_entire_track(data, tmp_path):
    clr, track, exp = data
    out = str(tmp_path / "default")
    track.to_csv(out + ".tsv", sep="\t", index=False)
    exp.to_csv(out + ".exp", sep="\t", index=False)
    result = CliRunner().invoke(cli, [
        "saddle", "-o", out, "--n-bins", "3", clr.uri, out + ".tsv", out + ".exp",
    ], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    with np.load(out + ".saddledump.npz") as saved:
        np.testing.assert_allclose(saved["binedges"][[0, -1]], [-2., 1.1])
        assert saved["saddlecounts"][[0, -1], :].sum() == 0


@pytest.mark.parametrize("mode", ["allequal", "nonfinite", "bad_limits"])
def test_quantile_inputs(data, mode):
    _, track, _ = data
    if mode == "allequal":
        track["E1"] = 1.
        result, _ = digitize(track, 3, qrange=(0, 1))
        assert (result["E1.d"] == 3).all()
    elif mode == "nonfinite":
        track["E1"] = np.nan
        with pytest.raises(ValueError, match="finite"):
            digitize(track, 3, qrange=(0, 1))
    else:
        with pytest.raises(ValueError, match="qrange"):
            digitize(track, 3, qrange=(.1, .1))
