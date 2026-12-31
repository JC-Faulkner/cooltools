import warnings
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


def test_eigs_trans_weight_dtype_and_scale(tmp_path):
    from scipy.linalg import circulant

    block = circulant([1, 10, 11, 14])
    cis = block + block.T
    contacts = np.block([[cis, block, block.T],
                         [block.T, cis, block],
                         [block, block.T, cis]])
    starts = np.tile(np.arange(4) * 10, 3)
    bins = pd.DataFrame(dict(chrom=np.repeat(["01", "1", "NA"], 4),
                             start=starts, end=starts + 10))
    i, j = np.triu_indices(len(bins))
    pixels = pd.DataFrame(dict(bin1_id=i, bin2_id=j, count=contacts[i, j]))
    path = str(tmp_path / "weights.cool")
    cooler.create_cooler(path, bins, pixels)
    clr = cooler.Cooler(path)
    with clr.open("r+") as group:
        for name, value in [("weight", 1.), ("integer", 1), ("tiny", 1e-7)]:
            group["bins"].create_dataset(name, data=np.full(len(bins), value))

    values, vectors = eigs_trans(clr, random_state=42)
    for weight in ["integer", "tiny"]:
        actual, track = eigs_trans(clr, clr_weight_name=weight, random_state=42)
        np.testing.assert_allclose(actual, values, atol=1e-12)
        np.testing.assert_allclose(track[["E1", "E2", "E3"]],
                                   vectors[["E1", "E2", "E3"]], atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.uint64])
@pytest.mark.parametrize("seed", [None, 42])
def test_trans_eig_numeric_dtypes(dtype, seed):
    data = np.random.default_rng(62).integers(1, 20, size=(12, 12))
    data = (data + data.T).astype(dtype)
    original = data.copy()
    result = trans_eig(data, [0, 4, 8, 12], random_state=seed)
    np.testing.assert_array_equal(data, original)
    assert np.isfinite(result[0]).all()
    if seed is not None:
        reference = trans_eig(data.astype(float), [0, 4, 8, 12], random_state=seed)
        for actual, expected in zip(result, reference):
            np.testing.assert_array_equal(actual, expected)


def test_trans_eig_small_coverage_keeps_both_partitions(monkeypatch):
    from cooltools.lib import numutils

    block = np.array([[40, 40, 41, 40], [40, 40, 40, 41]], dtype=float)
    contacts = np.block([[np.zeros((2, 2)), block], [block.T, np.zeros((4, 4))]])
    original = numutils.fake_cis

    def checked_fill(matrix, mask):
        # Catch a missing source before the legacy rejection sampler can hang.
        assert (mask == 0).any(axis=1).all()
        return original(matrix, mask)

    monkeypatch.setattr(numutils, "fake_cis", checked_fill)
    values, _ = trans_eig(contacts * 1e-12, [0, 2, 6])
    assert np.isfinite(values).all()
    for result, expected in zip(
        trans_eig(contacts * 1e-12, [0, 2, 6], random_state=42),
        trans_eig(contacts, [0, 2, 6], random_state=42),
    ):
        np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("partition", [
    [], [0, 18], [0, 6.5, 18], [0, 6, 6, 18], np.array([0, 12, 6, 18], dtype="uint64"),
])
def test_trans_eig_invalid_partitions(trans_contacts, partition):
    with pytest.raises(ValueError, match="partition"):
        trans_eig(trans_contacts[0], partition, random_state=0)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, 1, .1])
def test_trans_eig_degenerate_contacts(value):
    with pytest.raises(ValueError, match="trans"):
        trans_eig(np.full((12, 12), value, dtype=float), [0, 4, 8, 12], random_state=42)


@pytest.mark.parametrize("n", [0, -1, 1.1, True])
def test_trans_eig_invalid_count(trans_contacts, n):
    with pytest.raises(ValueError, match="n_eigs"):
        trans_eig(*trans_contacts, n_eigs=n)


def test_eigs_trans_partition_offsets():
    clr = cooler.Cooler(str(Path(__file__).parent / "data" / "CN.mm9.10000kb.cool"))
    values, vectors = eigs_trans(clr, partition=[5, 55, 105, 200], random_state=42)
    reference = trans_eig(clr.matrix()[5:200, 5:200], [0, 50, 100, 195], random_state=42)
    np.testing.assert_allclose(values.iloc[0], reference[0])
    np.testing.assert_allclose(vectors[["E1", "E2", "E3"]], reference[1].T)
    pd.testing.assert_frame_equal(vectors[clr.bins()[:].columns], clr.bins()[5:200])
    for partition in [[], [-1, 20, 200], [0, 100, len(clr.bins()) + 1]]:
        with pytest.raises(ValueError, match="partition"):
            eigs_trans(clr, partition=partition, random_state=42)


def test_fake_cis_rejects_invalid_sources_and_shapes():
    from cooltools.lib.numutils import fake_cis

    data = np.eye(3)
    with pytest.raises(ValueError, match="matching shapes"):
        fake_cis(data, np.ones((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="source pixel"):
        fake_cis(data, np.ones((3, 3), dtype=np.uint8))


def test_subset_phasing_coverage_is_relative_to_requested_bins():
    clr = cooler.Cooler(str(Path(__file__).parent / "data" / "CN.mm9.10000kb.cool"))
    track = clr.bins()[12:61][["chrom", "start", "end"]].copy()
    track["gc"] = np.random.default_rng(44).random(len(track))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values, result = eigs_trans(
            clr, partition=[12, 25, 61], phasing_track=track, random_state=42
        )
    ref_vals, ref_vecs = trans_eig(
        clr.matrix()[12:61, 12:61], [0, 13, 49], phasing_track=track.gc, random_state=42
    )
    np.testing.assert_allclose(values.iloc[0], ref_vals)
    np.testing.assert_allclose(result[["E1", "E2", "E3"]], ref_vecs.T)


@pytest.mark.parametrize("option, value", [("--n-eigs", "0"), ("--view", "unused.bed")])
def test_eigs_trans_cli_rejects_invalid_options(tmp_path, option, value):
    result = CliRunner().invoke(
        cli, ["eigs-trans", "unused.cool", "-o", str(tmp_path / "out"), option, value]
    )
    assert result.exit_code == 2
    assert option in result.output
    assert not list(tmp_path.iterdir())
