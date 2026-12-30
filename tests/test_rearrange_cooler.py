import cooler
import bioframe
import os.path as op

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from cooltools.api.rearrange import rearrange_cooler
from cooltools.cli import cli
from pandas.testing import assert_frame_equal


def test_rearrange_cooler(request):
    # Read cool file and create view_df out of it:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.10000kb.cool"))
    orig_view = bioframe.make_viewframe(clr.chromsizes)

    # I.
    # Check that with the same view, nothing changes
    rearrange_cooler(clr, orig_view, "test_not_reordered.cool")
    new_clr = cooler.Cooler("test_not_reordered.cool")
    assert_frame_equal(new_clr.pixels()[:], clr.pixels()[:])
    assert_frame_equal(new_clr.bins()[:], clr.bins()[:])
    assert_frame_equal(new_clr.bins()[:], clr.bins()[:])

    # II.
    # Check that when just getting one chrom, all is as expected
    new_view = orig_view.iloc[:1, :]
    rearrange_cooler(clr, new_view, "test_chrom1_reordered.cool")
    new_clr = cooler.Cooler("test_chrom1_reordered.cool")
    old_bins = clr.bins()[:].query('chrom=="chr1"')
    old_bins["chrom"] = old_bins["chrom"].astype(str)
    new_bins = new_clr.bins()[:]
    new_bins["chrom"] = new_bins["chrom"].astype(str)
    assert_frame_equal(old_bins, new_bins)

    old_pixels = clr.matrix(as_pixels=True).fetch("chr1").drop(columns=["balanced"])
    new_pixels = new_clr.pixels()[:]
    assert_frame_equal(old_pixels, new_pixels)
    assert_frame_equal(clr.chroms()[:1], new_clr.chroms()[:])

    # III.
    # Check that when just getting one chrom and inverting it, all is as expected
    inverted_view = new_view.copy()
    inverted_view["strand"] = "-"
    rearrange_cooler(clr, inverted_view, "test_chrom1_reordered_inverted.cool")
    inverted_clr = cooler.Cooler("test_chrom1_reordered_inverted.cool")
    inverted_bins = inverted_clr.bins()[:]
    inverted_bins[["end", "start"]] = (
        inverted_bins.iloc[-1]["end"] - inverted_bins[["start", "end"]]
    )
    inverted_bins = inverted_bins.iloc[::-1].reset_index(drop=True)
    inverted_bins["chrom"] = inverted_bins["chrom"].astype(str)
    assert_frame_equal(new_bins, inverted_bins)
    inverted_pixels = inverted_clr.pixels()[:]
    inverted_pixels[["bin1_id", "bin2_id"]] = np.sort(
        inverted_bins.index[-1] - inverted_pixels[["bin1_id", "bin2_id"]]
    )
    inverted_pixels = inverted_pixels.sort_values(["bin1_id", "bin2_id"]).reset_index(
        drop=True
    )
    assert_frame_equal(new_clr.pixels()[:], inverted_pixels)
    assert_frame_equal(new_clr.chroms()[:1], inverted_clr.chroms()[:])

    # III.
    # Check that when taking two chromosomes in a different order and inverting one,
    # all is ax espected

    reorder_invert_view = (
        orig_view.iloc[1::-1].assign(strand=["+", "-"]).reset_index(drop=True)
    )
    rearrange_cooler(clr, reorder_invert_view, "test_chr2chr1_reordered_inverted.cool")
    reordered_inverted_clr = cooler.Cooler("test_chr2chr1_reordered_inverted.cool")

    # compare chr2 bins
    old_bins_chr2 = clr.bins().fetch("chr2").reset_index(drop=True)
    old_bins_chr2["chrom"] = old_bins_chr2["chrom"].astype(str)
    reordered_inverted_bins_chr2 = reordered_inverted_clr.bins().fetch("chr2")
    reordered_inverted_bins_chr2["chrom"] = reordered_inverted_bins_chr2[
        "chrom"
    ].astype(str)
    assert_frame_equal(old_bins_chr2, reordered_inverted_bins_chr2)
    # compare chr2 pixels
    old_pixels_chr2 = (
        clr.pixels()
        .fetch("chr2")
        .query(f'bin2_id<={clr.bins().fetch("chr2").index[-1]}')
        .reset_index(drop=True)
    )
    reordered_inverted_pixels_chr2 = (
        reordered_inverted_clr.pixels()
        .fetch("chr2")
        .query(f'bin2_id<={reordered_inverted_clr.bins().fetch("chr2").index[-1]}')
        .reset_index(drop=True)
    )
    reordered_inverted_pixels_chr2[["bin1_id", "bin2_id"]] += (
        clr.bins().fetch("chr1").index[-1] + 1
    )
    assert_frame_equal(old_pixels_chr2, reordered_inverted_pixels_chr2)
    # Compare chr1 bins
    old_bins_chr1 = clr.bins().fetch("chr1")
    old_bins_chr1["chrom"] = old_bins_chr1["chrom"].astype(str)

    reordered_inverted_bins_chr1 = reordered_inverted_clr.bins().fetch("chr1")
    reordered_inverted_bins_chr1[["end", "start"]] = (
        reordered_inverted_bins_chr1.iloc[-1]["end"]
        - reordered_inverted_bins_chr1[["start", "end"]]
    )
    reordered_inverted_bins_chr1.index = (
        reordered_inverted_bins_chr1.index[::-1] - old_bins_chr1.index[-1]
    )
    reordered_inverted_bins_chr1 = reordered_inverted_bins_chr1.iloc[::-1]
    reordered_inverted_bins_chr1["chrom"] = reordered_inverted_bins_chr1[
        "chrom"
    ].astype(str)

    assert_frame_equal(old_bins_chr1, reordered_inverted_bins_chr1)
    # Compare chr1 pixels
    old_pixels_chr1 = (
        clr.pixels()
        .fetch("chr1")
        .query(f'bin2_id<={clr.bins().fetch("chr1").index[-1]}')
        .reset_index(drop=True)
    )
    reordered_inverted_pixels_chr1 = reordered_inverted_clr.pixels().fetch("chr1")

    reordered_inverted_pixels_chr1[["bin1_id", "bin2_id"]] = np.sort(
        reordered_inverted_bins_chr1.index[-1]
        - reordered_inverted_pixels_chr1[["bin1_id", "bin2_id"]]
        + reordered_inverted_bins_chr2.index[-1]
        + 1
    )
    reordered_inverted_pixels_chr1 = inverted_pixels.sort_values(["bin1_id", "bin2_id"])
    assert_frame_equal(old_pixels_chr1, reordered_inverted_pixels_chr1)
    # Compare trans matrix (easier than pixels)
    old_trans_m = clr.matrix().fetch("chr1", "chr2")
    reordered_inverted_trans_m = reordered_inverted_clr.matrix().fetch("chr1", "chr2")[
        ::-1, :
    ]
    assert np.array_equal(old_trans_m, reordered_inverted_trans_m, equal_nan=True)


@pytest.fixture
def rearrange_cli_cooler(tmp_path, request):
    path = str(tmp_path / "input.cool")
    chrom = getattr(request, "param", "chr1")
    bins = pd.DataFrame(
        {"chrom": chrom, "start": np.arange(0, 40, 10), "end": np.arange(10, 50, 10)}
    )
    bin1, bin2 = np.triu_indices(len(bins))
    pixels = pd.DataFrame(
        {"bin1_id": bin1, "bin2_id": bin2, "count": np.arange(1, len(bin1) + 1)}
    )
    cooler.create_cooler(path, bins, pixels)
    return cooler.Cooler(path)


@pytest.mark.parametrize("ncols", [4, 5, 6])
@pytest.mark.parametrize("header", [False, True])
@pytest.mark.parametrize("nregions", [1, 2])
def test_rearrange_cli_view_formats(tmp_path, rearrange_cli_cooler, ncols, header, nregions):
    columns = ["chrom", "start", "end", "name", "new_chrom", "strand"]
    rows = [columns[:ncols]] if header else []
    region_size = 40 // nregions
    for i in range(nregions):
        row = ["chr1", str(i * region_size), str((i + 1) * region_size),
               f"region{i}", f"new{i}", "-"]
        rows.append(row[:ncols])
    view = tmp_path / "view.bed"
    view.write_text("".join("\t".join(row) + "\n" for row in rows))
    output = str(tmp_path / "output.cool")

    result = CliRunner().invoke(
        cli, ["rearrange", rearrange_cli_cooler.uri, output, "--view", str(view)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    rearranged = cooler.Cooler(output)
    expected_chroms = ["chr1"] if ncols == 4 else [f"new{i}" for i in range(nregions)]
    assert rearranged.chromnames == expected_chroms
    order = np.arange(4)
    if ncols == 6:
        order = order.reshape(nregions, -1)[:, ::-1].ravel()
    original = rearrange_cli_cooler.matrix(balance=False)[:]
    np.testing.assert_array_equal(
        rearranged.matrix(balance=False)[:], original[np.ix_(order, order)]
    )


@pytest.mark.parametrize("rearrange_cli_cooler", ["1", "01", "NA"], indirect=True)
@pytest.mark.parametrize("header", [False, True])
def test_rearrange_cli_preserves_input_chrom_and_region_names(
    tmp_path, rearrange_cli_cooler, header
):
    chrom = rearrange_cli_cooler.chromnames[0]
    view = tmp_path / "view.tsv"
    view_header = "chrom\tstart\tend\tname\n" if header else ""
    view.write_text(view_header + f"{chrom}\t20\t40\t01\n{chrom}\t0\t20\t1\n")
    output = str(tmp_path / "output.cool")
    result = CliRunner().invoke(
        cli, ["rearrange", rearrange_cli_cooler.uri, output, "--view", str(view)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    rearranged = cooler.Cooler(output)
    assert rearranged.chromnames == [chrom]
    order = [2, 3, 0, 1]
    original = rearrange_cli_cooler.matrix(balance=False)[:]
    np.testing.assert_array_equal(
        rearranged.matrix(balance=False)[:], original[np.ix_(order, order)]
    )


@pytest.mark.parametrize("new_chroms", [("01", "1"), ("NA", "NULL"), ("01", "")])
@pytest.mark.parametrize("header", [False, True])
def test_rearrange_cli_preserves_output_chrom_names(
    tmp_path, rearrange_cli_cooler, header, new_chroms
):
    left_chrom, right_chrom = new_chroms
    view = tmp_path / "view.tsv"
    view_header = "chrom\tstart\tend\tname\tnew_chrom\tstrand\n" if header else ""
    view.write_text(
        view_header
        + f"chr1\t0\t20\tleft\t{left_chrom}\t-\n"
        + f"chr1\t20\t40\tright\t{right_chrom}\t\n"
    )
    output = str(tmp_path / "output.cool")
    result = CliRunner().invoke(
        cli, ["rearrange", rearrange_cli_cooler.uri, output, "--view", str(view)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    rearranged = cooler.Cooler(output)
    assert rearranged.chromnames == [left_chrom, right_chrom or "chr1"]
    order = [1, 0, 2, 3]
    original = rearrange_cli_cooler.matrix(balance=False)[:]
    np.testing.assert_array_equal(
        rearranged.matrix(balance=False)[:], original[np.ix_(order, order)]
    )


@pytest.mark.parametrize("new_chrom", ["01", "NULL"])
def test_rearrange_cli_custom_columns(tmp_path, rearrange_cli_cooler, new_chrom):
    view = tmp_path / "view.tsv"
    view.write_text(
        "name\tend\tdirection\tchrom\tstart\tcontig\tnote\n"
        f"left\t20\t-\tchr1\t0\t{new_chrom}\tfirst\n"
        "right\t40\t\tchr1\t20\t\tsecond\n"
    )
    output = str(tmp_path / "output.cool")
    result = CliRunner().invoke(
        cli,
        ["rearrange", rearrange_cli_cooler.uri, output, "--view", str(view),
         "--new-chrom-col", "contig", "--orientation-col", "direction"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    rearranged = cooler.Cooler(output)
    assert rearranged.chromnames == [new_chrom, "chr1"]
    order = [1, 0, 2, 3]
    original = rearrange_cli_cooler.matrix(balance=False)[:]
    np.testing.assert_array_equal(
        rearranged.matrix(balance=False)[:], original[np.ix_(order, order)]
    )


@pytest.mark.parametrize(
    "view_data",
    ["chrom\tstart\tend\tname\nchr1\t0\t40\tregion\textra\n",
     "chr1\t0\t40\tregion\tchr1\t+\textra\n"],
)
def test_rearrange_cli_rejects_excess_fields(tmp_path, rearrange_cli_cooler, view_data):
    view = tmp_path / "view.tsv"
    view.write_text(view_data)
    output = tmp_path / "output.cool"
    result = CliRunner().invoke(
        cli,
        ["rearrange", rearrange_cli_cooler.uri, str(output), "--view", str(view)],
        catch_exceptions=False,
    )
    assert result.exit_code == 1, result.output
    assert "more fields than the view columns" in result.output
    assert not output.exists()


def test_rearrange_cli_rejects_fractional_coordinates(tmp_path, rearrange_cli_cooler):
    view = tmp_path / "view.tsv"
    view.write_text("chr1\t0.5\t40\t01\n")
    output = tmp_path / "output.cool"
    result = CliRunner().invoke(
        cli, ["rearrange", rearrange_cli_cooler.uri, str(output), "--view", str(view)]
    )
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, ValueError)
    assert "view_df is not a valid viewframe" in str(result.exception)
    assert not output.exists()
