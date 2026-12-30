"""Exercise public metadata access for both .cool and nested .mcool groups."""
import numpy as np
import pandas as pd
import pytest
import cooler

from cooltools.lib.common import _read_cooler_attrs
from cooltools.api.eigdecomp import eigs_cis
from cooltools.api.insulation import calculate_insulation_score, _find_insulating_boundaries_dense
from cooltools.api.coverage import coverage
from cooltools.api.directionality import directionality
from cooltools.api.snipping import pileup
from cooltools.api.sample import sample


@pytest.fixture(params=[False, True], ids=["cool", "mcool"])
def clr(tmp_path, request, monkeypatch):
    n = 40
    path = str(tmp_path / "test.mcool")
    uri = path + "::/resolutions/1000" if request.param else path
    bins = pd.DataFrame({"chrom": ["chr1"] * n, "start": np.arange(n) * 1000,
                         "end": (np.arange(n) + 1) * 1000})
    i, j = np.triu_indices(n)
    counts = np.random.default_rng(1).poisson(8, len(i))
    cooler.create_cooler(uri, bins, pd.DataFrame({"bin1_id": i, "bin2_id": j, "count": counts}))
    obj = cooler.Cooler(uri, rdcc_nbytes=1024 * 1024)
    with obj.open("r+") as group:
        for name, ignored in [("weight", 3), ("custom", 1)]:
            dataset = group["bins"].create_dataset(name, data=np.ones(n))
            dataset.attrs["ignore_diags"] = ignored
            dataset.attrs["scale"] = 4.0
        if request.param:
            # Detect accidental absolute paths that skip the resolution root.
            dataset = group.file.create_dataset("bins/weight", data=np.ones(n))
            dataset.attrs["ignore_diags"] = 99

    def forbidden(*args, **kwargs):
        raise AssertionError("Private Cooler._load_attrs must not be used")

    monkeypatch.setattr(cooler.Cooler, "_load_attrs", forbidden, raising=False)
    return obj


def test_detached_attrs_and_missing_dataset(clr):
    attrs = _read_cooler_attrs(clr, "bins/weight")
    assert attrs["ignore_diags"] == 3
    attrs["ignore_diags"] = 42
    assert _read_cooler_attrs(clr, "bins/weight")["ignore_diags"] == 3
    with pytest.raises(KeyError):
        _read_cooler_attrs(clr, "bins/missing")


def test_metadata_handle_closed_and_open_options_preserved(clr, monkeypatch):
    original = clr.open
    handles = []

    def tracked(**kwargs):
        assert kwargs == {"mode": "r", "rdcc_nbytes": 1024 * 1024}
        handle = original(**kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(clr, "open", tracked)
    _read_cooler_attrs(clr, "bins/weight")
    with pytest.raises(KeyError):
        _read_cooler_attrs(clr, "bins/missing")
    assert all(not handle.id.valid for handle in handles)


@pytest.mark.parametrize("weight,ignored", [("weight", 3), ("custom", 1)])
def test_insulation_default_metadata_and_explicit_override(clr, weight, ignored):
    args = dict(window_bp=[5000, 10000], clr_weight_name=weight, append_raw_scores=True,
                chunksize=73)
    implicit = calculate_insulation_score(clr, **args)
    explicit = calculate_insulation_score(clr, ignore_diags=ignored, **args)
    pd.testing.assert_frame_equal(implicit, explicit)
    dense = _find_insulating_boundaries_dense(clr, 10000, clr_weight_name=weight,
                                              min_dist_bad_bin=0)
    dense_explicit = _find_insulating_boundaries_dense(
        clr, 10000, clr_weight_name=weight, min_dist_bad_bin=0, ignore_diags=ignored)
    pd.testing.assert_frame_equal(dense, dense_explicit)


def test_eigs_default_and_missing_ignore_diags_fallback(clr):
    def compare(expected):
        implicit = eigs_cis(clr, n_eigs=2)
        explicit = eigs_cis(clr, n_eigs=2, ignore_diags=expected)
        np.testing.assert_allclose(implicit[0][["eigval1", "eigval2"]],
                                   explicit[0][["eigval1", "eigval2"]], rtol=1e-10)
        for name in ["E1", "E2"]:
            a, b = implicit[1][name], explicit[1][name]
            np.testing.assert_allclose(a * np.sign(np.nansum(a * b)), b,
                                       rtol=1e-8, atol=1e-10)
    compare(3)
    with clr.open("r+") as group:
        del group["bins/weight"].attrs["ignore_diags"]
    compare(2)
    with pytest.raises(ValueError, match="ignore_diags"):
        calculate_insulation_score(clr, 5000)
    calculate_insulation_score(clr, 5000, ignore_diags=0)


def test_other_metadata_consumers(clr):
    for got, want in zip(coverage(clr), coverage(clr, ignore_diags=3)):
        np.testing.assert_allclose(got, want)
    pd.testing.assert_frame_equal(directionality(clr, 5000),
                                  directionality(clr, 5000, ignore_diags=3))
    features = pd.DataFrame({"chrom": ["chr1"] * 2, "start": [10000, 20000],
                             "end": [11000, 21000]})
    np.testing.assert_array_equal(pileup(clr, features, flank=3000),
                                  pileup(clr, features, flank=3000, min_diag=3))


def test_sampling_sorted_chunks_preserves_counts(clr, tmp_path):
    output = str(tmp_path / "sample.cool")
    sample(clr, output, frac=1.0, chunksize=73, nproc=2)
    expected = clr.pixels()[:].query("count > 0").reset_index(drop=True)
    pd.testing.assert_frame_equal(cooler.Cooler(output).pixels()[:], expected)


def test_custom_map_functor_overrides_nproc(clr, monkeypatch):
    import cooltools.lib.common as common

    def forbidden_pool(*args, **kwargs):
        raise AssertionError("Explicit map_functor must take precedence over nproc")

    calls = []

    def tracked_map(job, regions):
        calls.append(job)
        return map(job, regions)

    monkeypatch.setattr(common.multiprocess, "get_context", forbidden_pool)
    monkeypatch.setattr("joblib.externals.loky.ProcessPoolExecutor", forbidden_pool)
    expected = calculate_insulation_score(clr, 5000)
    actual = calculate_insulation_score(clr, 5000, map_functor=tracked_map, nproc=7)
    assert calls
    pd.testing.assert_frame_equal(actual, expected)
