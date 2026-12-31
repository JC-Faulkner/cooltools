from pathlib import Path

import cooler
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy.sparse import linalg

from cooltools.api.eigdecomp import eigs_trans, trans_eig
from cooltools.cli import cli


@pytest.fixture
def trans_contacts():
    rng = np.random.default_rng(286)
    contacts = rng.uniform(1, 10, size=(18, 18))
    contacts += contacts.T
    contacts[1, :] = contacts[:, 1] = 0
    contacts[9, :] = contacts[:, 9] = np.nan
    return contacts, [0, 6, 12, 18]


def test_trans_eig_seed_repeats_and_preserves_mask_and_numpy_state(trans_contacts):
    before = np.random.get_state()
    first = trans_eig(*trans_contacts, perc_bottom=0, random_state=0)
    other = trans_eig(*trans_contacts, perc_bottom=0, random_state=1)
    repeated = trans_eig(*trans_contacts, perc_bottom=0, random_state=np.int64(0))

    np.testing.assert_equal(np.random.get_state(), before)
    np.testing.assert_array_equal(first[0], repeated[0])
    np.testing.assert_array_equal(first[1], repeated[1])
    assert not np.allclose(first[0], other[0])
    np.testing.assert_array_equal(
        np.flatnonzero(np.isnan(first[1]).any(axis=0)), [1, 9]
    )
    assert np.isnan(first[1][:, [1, 9]]).all()
    assert np.isfinite(first[0]).all()


def test_trans_eig_none_uses_legacy_solver(trans_contacts, monkeypatch):
    original_eigsh = linalg.eigsh

    def legacy_eigsh(matrix, n_eigs):
        return original_eigsh(matrix, n_eigs)

    monkeypatch.setattr(linalg, "eigsh", legacy_eigsh)
    values, vectors = trans_eig(*trans_contacts, perc_bottom=0, random_state=None)
    assert np.isfinite(values).all()
    assert np.isnan(vectors[:, [1, 9]]).all()


@pytest.mark.parametrize("seed", [-1, True, 1.5, "1"])
def test_trans_eig_rejects_invalid_seed(trans_contacts, seed):
    with pytest.raises(ValueError, match="random_state.*nonnegative integer"):
        trans_eig(*trans_contacts, random_state=seed)


def test_eigs_trans_seed_cli_matches_api(tmp_path):
    data_dir = Path(__file__).parent / "data"
    cool_path = str(data_dir / "sin_eigs_mat.cool")
    track_path = data_dir / "sin_eigs_track.tsv"
    phasing_track = pd.read_table(track_path)
    expected = eigs_trans(
        cooler.Cooler(cool_path), phasing_track=phasing_track, random_state=42
    )

    runner = CliRunner()
    prefixes = [tmp_path / "random-state", tmp_path / "seed"]
    for option, prefix in zip(["--random-state", "--seed"], prefixes):
        result = runner.invoke(
            cli,
            [
                "eigs-trans", cool_path, "-o", str(prefix), option, "42",
                "--phasing-track", f"{track_path}::value",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    for suffix, expected_table in zip([".trans.lam.txt", ".trans.vecs.tsv"], expected):
        first, second = (Path(f"{prefix}{suffix}") for prefix in prefixes)
        assert first.read_bytes() == second.read_bytes()
        actual = pd.read_table(first, float_precision="round_trip")
        pd.testing.assert_frame_equal(
            actual, expected_table, check_dtype=False, check_categorical=False,
            check_exact=True,
        )


def test_eigs_trans_cli_rejects_negative_seed(tmp_path):
    result = CliRunner().invoke(
        cli, ["eigs-trans", "unused.cool", "-o", str(tmp_path / "out"), "--seed", "-1"]
    )
    assert result.exit_code == 2
    assert "--seed" in result.output
