import csv
from unittest.mock import patch

import pandas as pd
import pytest
from bioframe.io.resources import UCSCClient
from click.testing import CliRunner

from cooltools.cli import cli


BINS = (
    "chrom\tstart\tend\tname\tscore\n",
    "01\t1\t5\t001\t0.5\n",
    "1\t1\t5\t\t\n",
    "NA\t1\t5\tNULL\t2.25\n",
    "NULL\t1\t5\tNA\t3.5\n",
)


@pytest.mark.parametrize("from_stdin", [False, True], ids=["file", "stdin"])
@pytest.mark.parametrize("n_bins", [2, 4], ids=["numeric", "with-na-tokens"])
def test_gc_preserves_identifiers(tmp_path, from_stdin, n_bins):
    bins = "".join(BINS[: n_bins + 1])
    bins_path = tmp_path / "bins.tsv"
    if not from_stdin:
        bins_path.write_text(bins)

    # The intervals omit the first and last base of each sequence.
    sequences = {"01": "AGCGCA", "1": "GATATG", "NA": "TACGAT", "NULL": "TGCCAT"}
    with patch("bioframe.load_fasta", return_value=sequences):
        result = CliRunner().invoke(
            cli,
            ["genome", "gc", "-" if from_stdin else str(bins_path), "test.fa"],
            input=bins if from_stdin else None,
            catch_exceptions=False,
        )

    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(result.stdout.splitlines(), delimiter="\t"))
    columns = ("chrom", "start", "end", "name", "score")
    assert [tuple(row[column] for column in columns) for row in rows] == [
        tuple(row.rstrip("\n").split("\t")) for row in BINS[1 : n_bins + 1]
    ]
    assert [float(row["GC"]) for row in rows] == [1.0, 0.0, 0.5, 0.75][:n_bins]


def test_genecov_preserves_identifiers(tmp_path):
    bins_path = tmp_path / "bins.tsv"
    bins_path.write_text("".join(BINS))
    mrna = pd.DataFrame(
        {
            "tName": ["01", "01", "1", "NA"],
            "tStart": [1, 2, 0, 2],
            "tEnd": [3, 4, 3, 3],
        }
    )
    with patch.object(UCSCClient, "fetch_mrna", return_value=mrna) as fetch:
        result = CliRunner().invoke(
            cli, ["genome", "genecov", str(bins_path), "hg38"], catch_exceptions=False
        )

    fetch.assert_called_once_with()
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(result.stdout.splitlines(), delimiter="\t"))
    assert [(row["chrom"], row["name"]) for row in rows] == [
        ("01", "001"),
        ("1", ""),
        ("NA", "NULL"),
        ("NULL", "NA"),
    ]
    assert [int(row["coverage"]) for row in rows] == [3, 2, 1, 0]
    assert [int(row["count"]) for row in rows] == [2, 1, 1, 0]
