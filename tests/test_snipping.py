import cooler
import bioframe
import os.path as op

import cooltools.api
import numpy as np
import pandas as pd
import pytest

from click.testing import CliRunner
from cooltools.cli import cli

UNASSIGNED_VIEW_WARNING = "^Some features do not have view regions assigned!"



def test_pileup_cli_npz(request, tmpdir):
    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    in_features = op.join(request.fspath.dirname, "data/CN.mm9.toy_features.bed")
    in_regions = op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed")
    in_expected = op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv")
    out_file = op.join(tmpdir, "tmp.npz")
    runner = CliRunner()
    # Output npz file:
    result = runner.invoke(
        cli,
        [
            "pileup",
            in_cool,
            in_features,
            "--view",
            in_regions,
            "--expected",
            in_expected,
            "--flank",
            300000,
            "--ignore-diags",
            2,
            "--clr-weight-name",
            "weight",
            "--features-format",
            "bed",
            "--nproc",
            1,
            "--store-snips",
            "--out",
            out_file,
        ],
    )
    assert result.exit_code == 0


def test_pileup_cli_hdf5(request, tmpdir):
    in_cool = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    in_features = op.join(request.fspath.dirname, "data/CN.mm9.toy_features.bed")
    in_regions = op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed")
    in_expected = op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv")
    out_file = op.join(tmpdir, "tmp.hdf5")
    runner = CliRunner()

    # Output hdf5 file:
    result = runner.invoke(
        cli,
        [
            "pileup",
            in_cool,
            in_features,
            "--view",
            in_regions,
            "--expected",
            in_expected,
            "--flank",
            300000,
            "--ignore-diags",
            2,
            "--clr-weight-name",
            "weight",
            "--features-format",
            "bed",
            "--nproc",
            1,
            "--store-snips",
            "--out",
            out_file,
            "--out-format",
            "HDF5",
        ],
    )
    assert result.exit_code == 0


def test_pileup(request):
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )

    # I.
    # Example on-diagonal features, two regions from annotated genomic regions:
    windows = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [83000000, 108_000_000],
            "end": [88_000_000, 113_000_000],
        }
    )

    stack = cooltools.api.snipping.pileup(clr, windows, view_df=None, flank=None)
    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)
    # Check that NaNs were propagated
    assert np.all(np.isnan(stack[0, 2, :]))
    assert not np.all(np.isnan(stack))
    # check multiprocessed result
    stack_pooled = cooltools.api.snipping.pileup(clr, windows, view_df=None, flank=None, nproc=3)
    assert np.array_equal(stack, stack_pooled, equal_nan=True)

    with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
        stack = cooltools.api.snipping.pileup(
            clr, windows, view_df=view_df, expected_df=exp, flank=None
        )
    # Check that the size of snips is OK and there are two of them.
    # Now with view and expected:
    assert stack.shape == (2, 5, 5)
    

    # II.
    # Example off-diagonal features, two features from annotated genomic regions:
    windows = pd.DataFrame(
        {
            "chrom1": ["chr1", "chr1"],
            "start1": [102_000_000, 107_000_000],
            "end1": [107_000_000, 112_000_000],
            "chrom2": ["chr1", "chr1"],
            "start2": [107_000_000, 113_000_000],
            "end2": [112_000_000, 118_000_000],
        }
    )
    stack = cooltools.api.snipping.pileup(
        clr, windows, view_df=view_df, expected_df=exp, flank=None
    )
    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)
    # check multiprocessed result
    stack_pooled = cooltools.api.snipping.pileup(
        clr, windows, view_df=view_df, expected_df=exp, flank=None, nproc=3
    )
    assert np.array_equal(stack, stack_pooled, equal_nan=True)

    # III.
    # Example off-diagonal features, one region outside the view:
    windows = pd.DataFrame(
        {
            "chrom1": ["chr1", "chr1"],
            "start1": [90_000_000, 105_000_000],
            "end1": [95_000_000, 110_000_000],
            "chrom2": ["chr1", "chr1"],
            "start2": [105_000_000, 110_000_000],
            "end2": [110_000_000, 115_000_000],
        }
    )
    with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
        stack = cooltools.api.snipping.pileup(
            clr, windows, view_df=view_df, expected_df=exp, flank=None
        )
    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)

    assert np.all(np.isnan(stack[0]))

    # IV.
    # Example on-diagonal features, not valid bedframes (start>end):
    windows = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [107_000_000, 108_000_000],
            "end": [102_000_000, 113_000_000],
        }
    )
    with pytest.raises(ValueError):
        stack = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=None)
    with pytest.raises(ValueError):
        stack_pooled = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=None, nproc=3)

    # DRAFT # Should work with force=True:
    # stack = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=None, force=True)
    # # Check that the size of snips is OK and there are two of them:
    # assert stack.shape == (2, 5, 5,)

    # IV.
    # Example of-diagonal features not valid bedframes (start>end):
    windows = pd.DataFrame(
        {
            "chrom1": ["chr1", "chr1"],
            "start1": [107_000_000, 107_000_000],
            "end1": [102_000_000, 112_000_000],
            "chrom2": ["chr1", "chr1"],
            "start2": [107_000_000, 113_000_000],
            "end2": [112_000_000, 118_000_000],
        }
    )
    with pytest.raises(ValueError):
        stack = cooltools.api.snipping.pileup(
            clr, windows, view_df=view_df, expected_df=exp, flank=None
        )

    # DRAFT # Should work with force=True:
    # stack = cooltools.api.snipping.pileup(clr, windows, view_df, exp, flank=0, force=True)
    # # Check that the size of snips is OK and there are two of them:
    # assert stack.shape == (2, 5, 5,)


def test_ondiag__pileup_with_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    for snipper_class in (
        cooltools.api.snipping.ObsExpSnipper,
        cooltools.api.snipping.ExpectedSnipper,
    ):
        snipper = snipper_class(clr, exp, view_df=view_df)

        # I.
        # Example region with windows, two regions from annotated genomic regions:
        windows = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 105_000_000], flank_bp=2_000_000
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )
        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

        # Check that the size of snips is OK and there are two of them:
        assert stack.shape == (2, 5, 5)

        # II.
        # Example region with windows, second window comes from unannotated genomic region:
        windows = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [120_000_000, 160_000_000], flank_bp=2_000_000
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
            stack = cooltools.api.snipping._pileup(
                windows, snipper.select, snipper.snip, map=map
            )

        assert stack.shape == (2, 5, 5)
        assert np.all(np.isnan(stack[1]))


def test_ondiag__pileup_without_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )

    # I.
    # Example region with windows, two regions from annotated genomic regions:
    windows = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 105_000_000], flank_bp=2_000_000
    )

    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )
    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df, min_diag=None)
    stack = cooltools.api.snipping._pileup(
        windows, snipper.select, snipper.snip, map=map
    )

    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)

    # II.
    # Example region with windows, second window comes from unannotated genomic region:
    windows = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [120_000_000, 160_000_000], flank_bp=2_000_000
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

    assert stack.shape == (2, 5, 5)
    assert np.all(np.isfinite(stack[0]))
    assert np.all(np.isnan(stack[1]))


def test_offdiag__pileup_with_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    for snipper_class in (
        cooltools.api.snipping.ObsExpSnipper,
        cooltools.api.snipping.ExpectedSnipper,
    ):
        snipper = snipper_class(clr, exp, view_df=view_df)

        # I.
        # Example region with windows, two off-diagonal features from annotated genomic regions:
        windows1 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 105_000_000], flank_bp=2_000_000
        )
        windows2 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
        )
        windows = pd.merge(
            windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

        # Check that the size of snips is OK and there are two of them:
        assert stack.shape == (2, 5, 5)

        # II.
        # Example region with windows, second window is between two different regions:
        windows1 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
        )
        windows2 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
        )
        windows = pd.merge(
            windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
            stack = cooltools.api.snipping._pileup(
                windows, snipper.select, snipper.snip, map=map
            )

        assert stack.shape == (2, 5, 5)
        assert np.all(np.isnan(stack[1]))

        # III.
        # Example region with windows on diagonal, treated as off-diagonal. Check bottom
        # triangle is all NaN
        windows1 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
        )
        windows2 = cooltools.api.snipping.make_bin_aligned_windows(
            1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
        )
        windows = pd.merge(
            windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
        )
        windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
            drop=True
        )

        with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
            stack = cooltools.api.snipping._pileup(
                windows, snipper.select, snipper.snip, map=map
            )

        assert stack.shape == (2, 5, 5)
        assert np.all(
            [np.all(np.isnan(snip[np.tril_indices_from(snip, 1)])) for snip in stack]
        )


def test_offdiag__pileup_without_expected(request):
    """
    Test the snipping on matrix:
    """
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )

    # I.
    # Example region with windows, two regions from annotated genomic regions:
    windows1 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 105_000_000], flank_bp=2_000_000
    )
    windows2 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
    )
    windows = pd.merge(
        windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df, min_diag=None)
    stack = cooltools.api.snipping._pileup(
        windows, snipper.select, snipper.snip, map=map
    )

    # Check that the size of snips is OK and there are two of them:
    assert stack.shape == (2, 5, 5)

    # II.
    # Example region with windows, second window comes from unannotated genomic region:
    windows1 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
    )
    windows2 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [105_000_000, 109_000_000], flank_bp=2_000_000
    )
    windows = pd.merge(
        windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

    assert stack.shape == (2, 5, 5)
    assert np.all(np.isfinite(stack[0]))
    assert np.all(np.isnan(stack[1]))

    # III.
    # Example region with windows on diagonal, treated as off-diagonal. Check bottom
    # triangle is all NaN
    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df, min_diag=2)
    windows1 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
    )
    windows2 = cooltools.api.snipping.make_bin_aligned_windows(
        1_000_000, ["chr1", "chr1"], [102_000_000, 10_000_000], flank_bp=2_000_000
    )
    windows = pd.merge(
        windows1, windows2, left_index=True, right_index=True, suffixes=("1", "2")
    )
    windows = cooltools.lib.common.assign_view_auto(windows, view_df).reset_index(
        drop=True
    )

    with pytest.warns(UserWarning, match=UNASSIGNED_VIEW_WARNING):
        stack = cooltools.api.snipping._pileup(
            windows, snipper.select, snipper.snip, map=map
        )

    assert stack.shape == (2, 5, 5)
    assert np.all(
        [np.all(np.isnan(snip[np.tril_indices_from(snip, 1)])) for snip in stack]
    )


def test_snipper_with_view_and_expected(request):
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    exp = pd.read_table(op.join(request.fspath.dirname, "data/CN.mm9.toy_expected.tsv"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    for snipper_class in (
        cooltools.api.snipping.ObsExpSnipper,
        cooltools.api.snipping.ExpectedSnipper,
    ):
        snipper = snipper_class(clr, exp, view_df=view_df)
        matrix = snipper.select("foo", "foo")
        snippet = snipper.snip(
            matrix, "foo", "foo", (110_000_000, 120_000_000, 110_000_000, 120_000_000)
        )
        assert snippet.shape is not None


def test_cooler_snipper_with_view(request):
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    view_df = bioframe.read_table(
        op.join(request.fspath.dirname, "data/CN.mm9.toy_regions.bed"), schema="bed4"
    )
    snipper = cooltools.api.snipping.CoolerSnipper(clr, view_df=view_df)
    matrix = snipper.select("foo", "foo")
    snippet = snipper.snip(
        matrix, "foo", "foo", (110_000_000, 120_000_000, 110_000_000, 120_000_000)
    )
    assert snippet.shape is not None


@pytest.fixture
def raw_pileup_cooler(tmp_path):
    path = str(tmp_path / "raw.cool")
    bins = cooler.binnify(pd.Series({"chr1": 25, "chr2": 20}), 10)
    rows, cols = np.triu_indices(len(bins))
    pixels = pd.DataFrame(
        {"bin1_id": rows, "bin2_id": cols, "count": np.arange(1, len(rows) + 1)}
    )
    cooler.create_cooler(path, bins, pixels)
    return cooler.Cooler(path)


@pytest.mark.parametrize("weight", [None, False])
@pytest.mark.parametrize("min_diag, value", [(None, 6.0), (0, 6.0), ("auto", np.nan)])
def test_raw_pileup_respects_min_diag(raw_pileup_cooler, weight, min_diag, value):
    features = pd.DataFrame({"chrom": ["chr1"], "start": [10], "end": [20]})
    stack = cooltools.api.snipping.pileup(
        raw_pileup_cooler, features, flank=0, min_diag=min_diag, clr_weight_name=weight
    )
    np.testing.assert_array_equal(stack, [[[value]]])


def test_pileup_uses_partial_last_bin(raw_pileup_cooler):
    features = pd.DataFrame({"chrom": ["chr1"], "start": [20], "end": [25]})
    stack = cooltools.api.snipping.pileup(
        raw_pileup_cooler, features, flank=None, min_diag=0, clr_weight_name=False
    )
    np.testing.assert_array_equal(stack, [[[10.0]]])


def test_pileup_at_right_boundary(raw_pileup_cooler):
    features = pd.DataFrame({"chrom": ["chr1"], "start": [20], "end": [25]})
    stack = cooltools.api.snipping.pileup(
        raw_pileup_cooler, features, flank=10, min_diag=0, clr_weight_name=False
    )
    assert stack.shape == (1, 3, 3)
    assert np.isnan(stack).all()


def test_pileup_keeps_unassigned_rows_with_categorical_view(raw_pileup_cooler):
    view = pd.DataFrame(
        {"chrom": ["chr1"], "start": [0], "end": [25], "name": pd.Categorical(["a"])}
    )
    features = pd.DataFrame(
        {"chrom": ["chr1", "chr2", "chr1"], "start": [10, 10, 20], "end": [20, 20, 25]},
        index=[5, 5, 5],
    )
    with pytest.warns(UserWarning, match="do not have view regions assigned"):
        stack = cooltools.api.snipping.pileup(
            raw_pileup_cooler,
            features,
            view_df=view,
            flank=None,
            min_diag=0,
            clr_weight_name=False,
        )
    np.testing.assert_array_equal(stack, [[[6.0]], [[np.nan]], [[10.0]]])


@pytest.mark.parametrize(
    "contents, pixel",
    [
        ("chr1\t10\t20\n", 6.0),
        ("chrom\tstart\tend\nchr1\t10\t20\n", 6.0),
        ("chr1\t10\t20\tpeak\t12\t+\n", 6.0),
        ("chr1\t0\t10\tchr1\t10\t20\n", 2.0),
        (
            "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\n"
            "chr1\t0\t10\tchr1\t10\t20\n",
            2.0,
        ),
    ],
)
def test_pileup_cli_auto_format_and_raw(raw_pileup_cooler, tmp_path, contents, pixel):
    features = tmp_path / "features.tsv"
    features.write_text(contents)
    output = tmp_path / "pileup.npz"
    result = CliRunner().invoke(
        cli,
        [
            "pileup",
            raw_pileup_cooler.filename,
            str(features),
            "--flank",
            "0",
            "--ignore-diags",
            "0",
            "--clr-weight-name",
            "",
            "--out",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.exception
    with np.load(output) as data:
        np.testing.assert_array_equal(data["pileup"], [[pixel]])


def test_pileup_cli_uses_balancing_diagonals(raw_pileup_cooler, tmp_path):
    with raw_pileup_cooler.open("r+") as group:
        weights = group["bins"].create_dataset("weight", data=np.ones(5))
        weights.attrs["ignore_diags"] = 1

    features = tmp_path / "features.bedpe"
    features.write_text("chr1\t0\t10\tchr1\t10\t20\n")
    output = tmp_path / "pileup.npz"
    args = [
        "pileup",
        raw_pileup_cooler.filename,
        str(features),
        "--flank",
        "0",
        "--out",
        str(output),
    ]
    runner = CliRunner()
    assert runner.invoke(cli, args).exit_code == 0
    with np.load(output) as data:
        np.testing.assert_array_equal(data["pileup"], [[2.0]])

    with raw_pileup_cooler.open("r+") as group:
        group["bins/weight"].attrs["ignore_diags"] = 2

    assert runner.invoke(cli, args).exit_code == 0
    with np.load(output) as data:
        assert np.isnan(data["pileup"]).all()

    assert runner.invoke(cli, [*args, "--ignore-diags", "0"]).exit_code == 0
    with np.load(output) as data:
        np.testing.assert_array_equal(data["pileup"], [[2.0]])


@pytest.mark.parametrize("expected_at_dist2, value", [(5.0, 0.6), (0.0, np.nan)])
def test_pileup_uses_expected_distance(raw_pileup_cooler, expected_at_dist2, value):
    view = pd.DataFrame(
        {"chrom": ["chr1"], "start": [0], "end": [25], "name": ["chr1"]}
    )
    expected = pd.DataFrame(
        {
            "region1": ["chr1"] * 3,
            "region2": ["chr1"] * 3,
            "dist": [2, 0, 1],
            "n_valid": [1, 3, 2],
            "count.avg": [expected_at_dist2, 1.0, 2.0],
        }
    )
    features = pd.DataFrame(
        {
            "chrom1": ["chr1"],
            "start1": [0],
            "end1": [10],
            "chrom2": ["chr1"],
            "start2": [20],
            "end2": [25],
        }
    )
    with np.errstate(divide="raise", invalid="raise"):
        stack = cooltools.api.snipping.pileup(
            raw_pileup_cooler,
            features,
            view_df=view,
            expected_df=expected,
            expected_value_col="count.avg",
            flank=0,
            min_diag=0,
            clr_weight_name=False,
        )
    np.testing.assert_allclose(stack, [[[value]]])
