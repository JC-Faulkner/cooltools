from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from cooltools.cli import cli
from cooltools.cli.pileup import _read_features


CHROMS = ["01", "1", "NA", "NULL"]
COOL_PATH = str(Path(__file__).parent / "data" / "sin_eigs_mat.cool")


class TrackRead(Exception):
    pass


def assert_track(track, value_column):
    assert track["chrom"].iloc[:4].tolist() == CHROMS
    assert pd.isna(track["chrom"].iloc[4])
    assert track["start"].dtype == np.int64
    assert track["end"].dtype == np.int64
    assert track[value_column].dtype == np.float64
    np.testing.assert_array_equal(
        track[value_column], [0.25, np.nan, np.nan, np.nan, np.nan]
    )


def write_track(tmp_path, header):
    path = tmp_path / "track.tsv"
    rows = ["chrom\tstart\tend\tE1\n"] if header else []
    for chrom, value in zip(CHROMS + [""], ["0.25", "NaN", "NA", "NULL", ""]):
        rows.append(f"{chrom}\t0\t5\t{value}\n")
    path.write_text("".join(rows))
    return str(path)


@pytest.mark.parametrize("header", [False, True])
@pytest.mark.parametrize("paired", [False, True])
def test_pileup_preserves_chromosomes(tmp_path, header, paired):
    path = tmp_path / "features.tsv"
    columns = (
        ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
        if paired
        else ["chrom", "start", "end"]
    )
    rows = ["\t".join(columns) + "\n"] if header else []
    chroms = CHROMS + [""]
    for first, second in zip(chroms, reversed(chroms)):
        fields = [first, "0", "5"]
        if paired:
            fields.extend([second, "10", "15"])
        rows.append("\t".join(fields) + "\n")
    path.write_text("".join(rows))

    features = _read_features(str(path), "auto")

    assert features.columns.tolist() == columns
    first_chrom = features[columns[0]]
    assert first_chrom.iloc[:4].tolist() == CHROMS
    assert pd.isna(first_chrom.iloc[4])
    if paired:
        assert features["chrom2"].iloc[1:].tolist() == CHROMS[::-1]
        assert pd.isna(features["chrom2"].iloc[0])
    for column in columns:
        if not column.startswith("chrom"):
            assert features[column].dtype == np.int64


@pytest.mark.parametrize("command", ["eigs-cis", "eigs-trans"])
@pytest.mark.parametrize("header", [False, True])
def test_eigs_preserves_chromosomes(tmp_path, monkeypatch, command, header):
    track_path = write_track(tmp_path, header)
    eigs = Mock(side_effect=TrackRead)
    monkeypatch.setattr(f"cooltools.api.eigdecomp.{command.replace('-', '_')}", eigs)

    with pytest.raises(TrackRead):
        CliRunner().invoke(
            cli,
            [
                command,
                COOL_PATH,
                "--phasing-track",
                track_path,
                "-o",
                str(tmp_path / "out"),
            ],
            catch_exceptions=False,
        )

    assert_track(eigs.call_args.kwargs["phasing_track"], "E1" if header else "ref")


def test_saddle_preserves_chromosomes(tmp_path, monkeypatch):
    track_path = write_track(tmp_path, header=True)
    expected_path = tmp_path / "expected.tsv"
    expected_path.touch()
    align = Mock(side_effect=TrackRead)
    monkeypatch.setattr("cooltools.cli.saddle.align_track_with_cooler", align)
    monkeypatch.setattr("cooltools.cli.saddle.read_expected_from_file", Mock())

    with pytest.raises(TrackRead):
        CliRunner().invoke(
            cli,
            [
                "saddle",
                COOL_PATH,
                track_path,
                str(expected_path),
                "--clr-weight-name",
                "",
                "-o",
                str(tmp_path / "out"),
            ],
            catch_exceptions=False,
        )

    assert_track(align.call_args.args[0], "E1")
