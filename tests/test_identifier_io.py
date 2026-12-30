import cooler
import pandas as pd
import pytest

from cooltools.lib.io import read_expected_from_file, read_viewframe_from_file


@pytest.mark.filterwarnings("error::pandas.errors.ParserWarning")
@pytest.mark.parametrize("bed_format", ["bed3", "bed4", "blank names"])
@pytest.mark.parametrize("chroms", [["01", "1"], ["01", "1", "NA", "NULL"]])
def test_read_view_preserves_identifiers(tmp_path, chroms, bed_format):
    cooler_path = str(tmp_path / "test.cool")
    bins = pd.DataFrame({"chrom": chroms, "start": 0, "end": 10})
    bin_ids = range(len(bins))
    pixels = pd.DataFrame({"bin1_id": bin_ids, "bin2_id": bin_ids, "count": 1})
    cooler.create_cooler(cooler_path, bins, pixels)

    bed_path = tmp_path / "view.bed"
    bed = bins.copy()
    if bed_format == "bed4":
        bed["name"] = chroms
    elif bed_format == "blank names":
        bed["name"] = ""
    bed.to_csv(bed_path, sep="\t", header=False, index=False)

    view = read_viewframe_from_file(bed_path, cooler.Cooler(cooler_path), True)

    assert view["chrom"].tolist() == chroms
    expected_names = (
        chroms if bed_format == "bed4" else [f"{chrom}:0-10" for chrom in chroms]
    )
    assert view["name"].tolist() == expected_names


@pytest.mark.parametrize(
    "table",
    [
        "01\t0\t10\tlabel\textra\n",
        "01\t0\t10\tlabel\n1\t0\t10\tother\textra\n",
        "01\t0\t10\tlabel\n1\t0\t10\t\n",
        "\t0\t10\tlabel\n",
    ],
)
def test_read_view_rejects_invalid_fields(tmp_path, table):
    bed_path = tmp_path / "view.bed"
    bed_path.write_text(table)

    with pytest.raises(ValueError):
        read_viewframe_from_file(bed_path)


@pytest.mark.parametrize("contact_type", ["cis", "trans"])
def test_read_expected_preserves_view_names_and_numeric_na(tmp_path, contact_type):
    names = ["01", "1", "NA", "NULL"]
    bed_path = tmp_path / "view.bed"
    bed_path.write_text("".join(f"{name}\t0\t10\t{name}\n" for name in names))
    view = read_viewframe_from_file(bed_path)

    region2 = names if contact_type == "cis" else names[1:] + names[:1]
    table = pd.DataFrame(
        {
            "region1": view["name"],
            "region2": region2,
            "n_valid": [1, "NA", "NULL", ""],
            "count.avg": [0.5, "NaN", "NA", ""],
        }
    )
    if contact_type == "cis":
        table["dist"] = 0
    expected_path = tmp_path / "expected.tsv"
    table.to_csv(expected_path, sep="\t", index=False)

    result = read_expected_from_file(
        expected_path,
        contact_type=contact_type,
        expected_value_cols=["count.avg"],
        verify_view=view,
    )

    assert result["region1"].tolist() == names
    assert result["region2"].tolist() == region2
    assert result.loc[0, "n_valid"] == 1
    assert result.loc[0, "count.avg"] == 0.5
    assert result.loc[1:, ["n_valid", "count.avg"]].isna().all().all()


def test_read_expected_rejects_blank_region(tmp_path):
    expected_path = tmp_path / "expected.tsv"
    expected_path.write_text(
        "region1\tregion2\tdist\tn_valid\tcount.avg\n\tNA\t0\t1\t1\n"
    )

    with pytest.raises(ValueError, match="Input expected file does not match"):
        read_expected_from_file(expected_path, expected_value_cols=["count.avg"])
