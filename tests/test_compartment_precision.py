import numpy as np
import pandas as pd
import pytest
from scipy import linalg, sparse
from scipy.sparse.linalg import ArpackNoConvergence

import cooler
from cooltools.api.eigdecomp import cis_eig, eigs_cis, _phase_eigs
from cooltools.lib import numutils, _compartment
from cooltools.lib.common import align_track_with_cooler


def reference(matrix, ignored, percentile, n_eigs):
    data = matrix.copy()
    data[~np.isfinite(data)] = 0
    good = data.sum(axis=0) > 0
    if len(data) <= ignored + 3 or good.sum() <= ignored + 3:
        return np.full(n_eigs, np.nan), np.full((n_eigs, len(data)), np.nan)
    for d in range(-ignored + 1, ignored):
        numutils.set_diag(data, 1.0, d)
    oe, _, _, _ = numutils.observed_over_expected(data, good)
    if 0 < percentile < 100:
        oe = np.clip(oe, 0, np.percentile(oe[good, :][:, good], percentile))
    oe -= 1
    oe[~good, :] = oe[:, ~good] = 0
    good &= np.any(oe, axis=1)
    values, vectors = linalg.eigh(oe[np.ix_(good, good)])
    order = np.argsort(-np.abs(values))[:n_eigs]
    result = np.full((n_eigs, len(data)), np.nan)
    result[:, good] = vectors[:, order].T * np.sqrt(np.abs(values[order]))[:, None]
    return values[order], result


@pytest.mark.parametrize("n", [16, 90])
@pytest.mark.parametrize("ignored", [0, 2, 5])
@pytest.mark.parametrize("percentile", [0, 60, 99.9])
@pytest.mark.parametrize("masked", [False, True])
def test_sparse_dense_against_independent_reference(n, ignored, percentile, masked):
    rng = np.random.default_rng(481)
    matrix = rng.poisson(0.35, (n, n)).astype(float)
    matrix += matrix.T
    if masked:
        matrix[[3, 9], :] = matrix[:, [3, 9]] = np.nan
    before = matrix.copy()
    ref_values, ref_vectors = reference(matrix, ignored, percentile, 3)
    for mode in ["dense", "sparse"]:
        actual = sparse.csr_matrix(matrix) if mode == "sparse" else matrix
        values, vectors, qc = cis_eig(actual, ignore_diags=ignored,
                                      clip_percentile=percentile, backend=mode,
                                      return_diagnostics=True)
        np.testing.assert_allclose(values, ref_values, atol=1e-10, rtol=1e-10)
        for val, vector, ref_vector in zip(values, vectors, ref_vectors):
            if abs(val) > 1e-8:
                sign = np.sign(np.nansum(vector * ref_vector))
                np.testing.assert_allclose(vector * sign, ref_vector, atol=1e-8, rtol=1e-7)
        assert qc["solver_residual_max"] < 1e-8
        np.testing.assert_array_equal(actual.toarray() if mode == "sparse" else actual, before)


@pytest.mark.parametrize("percentile", [0, 25, 50, 75, 99.9, 100])
def test_percentile_includes_implicit_zeros(percentile):
    values = np.array([0.2, 0.7, 1.3, 5.0])
    dense = np.r_[np.zeros(17), values]
    assert _compartment._implicit_zero_percentile(values, len(dense), percentile) == pytest.approx(np.percentile(dense, percentile))


@pytest.mark.parametrize("track", [np.ones(6), np.full(6, np.nan), np.arange(6) % 2])
def test_uninformative_phasing_never_erases_vectors(track):
    vectors = np.array([[-1, 0, 1, 1, 0, -1]], dtype=float)
    with pytest.warns(UserWarning, match="uninformative"):
        _, actual = _phase_eigs(np.ones(1), vectors.copy(), track)
    np.testing.assert_allclose(np.abs(actual), np.abs(vectors))


def test_zero_matrix_small_matrix_and_support_mask():
    for mode in ["dense", "sparse"]:
        zero = np.zeros((20, 20))
        values, vectors = cis_eig(sparse.csr_matrix(zero) if mode == "sparse" else zero)
        assert np.isnan(values).all() and np.isnan(vectors).all()
        matrix = np.random.default_rng(8).uniform(1, 4, (9, 9))
        matrix += matrix.T
        matrix[0, :] = matrix[:, 0] = 0
        matrix[0, 0] = 1
        matrix[2, 7] = matrix[7, 2] = 10
        values, vectors = cis_eig(matrix, n_eigs=12, backend=mode, min_bin_contacts=2)
        assert np.isnan(vectors[:, 0]).all()
        assert np.isfinite(values).sum() == 8
        assert np.isnan(values[8:]).all()


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_symmetry_uses_each_contact_pair(backend):
    matrix = np.ones((10, 10))
    matrix[0, 0] = 1e9
    matrix[2, 6] = 1.1
    if backend == "sparse":
        matrix = sparse.csr_matrix(matrix)
    with pytest.raises(ValueError, match="must be symmetric"):
        cis_eig(matrix, backend=backend)


def test_reproducible_solver_and_failed_convergence(monkeypatch):
    rng = np.random.default_rng(19)
    matrix = rng.poisson(3, (90, 90)).astype(float)
    matrix += matrix.T
    first = cis_eig(sparse.csr_matrix(matrix))
    second = cis_eig(sparse.csr_matrix(matrix))
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)

    def failure(*args, **kwargs):
        raise ArpackNoConvergence("test", np.array([]), np.empty((90, 0)))

    monkeypatch.setattr(_compartment, "eigsh", failure)
    with pytest.raises(RuntimeError, match="did not converge"):
        cis_eig(matrix)


@pytest.fixture
def small_cooler(tmp_path):
    n, resolution = 100, 25000
    bins = pd.DataFrame({"chrom": ["chr1"] * n, "start": np.arange(n) * resolution,
                         "end": (np.arange(n) + 1) * resolution})
    i, j = np.triu_indices(n)
    matrix = np.random.default_rng(71).poisson(3, (n, n))
    path = str(tmp_path / "test.cool")
    cooler.create_cooler(path, bins, pd.DataFrame({"bin1_id": i, "bin2_id": j, "count": matrix[i, j]}))
    clr = cooler.Cooler(path)
    with clr.open("r+") as group:
        weight = group["bins"].create_dataset("weight", data=np.ones(n))
        weight.attrs["ignore_diags"] = 2
    return clr, bins


def test_auto_sparse_fetch_and_track_validation(small_cooler, monkeypatch):
    clr, bins = small_cooler
    original = clr.matrix
    sparse_calls = []

    def matrix(*args, **kwargs):
        sparse_calls.append(kwargs.get("sparse"))
        return original(*args, **kwargs)

    monkeypatch.setattr(clr, "matrix", matrix)
    values, vectors, qc = eigs_cis(clr, dense_threshold=50, return_diagnostics=True)
    assert sparse_calls == [True] and qc.loc[0, "backend"] == "sparse"
    assert np.isfinite(vectors["E1"]).all()
    track = bins.copy()
    track["GC"] = np.linspace(0.3, 0.7, len(bins))
    with pytest.raises(ValueError, match="duplicate|invalid input track"):
        eigs_cis(clr, pd.concat([track, track.iloc[:1]]))
    bad_end = track.copy()
    bad_end.loc[0, "end"] -= 1
    with pytest.raises(ValueError, match="bin ends"):
        eigs_cis(clr, bad_end)
    track["GC"] = np.nan
    with pytest.warns(UserWarning, match="uninformative"):
        _, vectors, qc = eigs_cis(clr, track, return_diagnostics=True)
    assert np.isfinite(vectors["E1"]).all()
    assert np.isnan(qc.loc[0, "E1_phasing_spearman"])


@pytest.mark.parametrize("weight_name", ["weight", "value"])
def test_phasing_track_uses_signal_when_cooler_contains_value(small_cooler, weight_name):
    clr, bins = small_cooler
    with clr.open("r+") as group:
        group["bins"].create_dataset("value", data=np.ones(len(bins)))
        group["bins"][weight_name][8] = np.nan
    track = bins.set_axis(["chr", "from", "to"], axis="columns")
    track["GC"] = np.linspace(0.3, 0.7, len(bins))

    aligned = align_track_with_cooler(track, clr, clr_weight_name=weight_name)

    expected = track["GC"].copy()
    expected.iloc[8] = np.nan
    pd.testing.assert_series_equal(aligned["value"], expected.rename("value"))
    track = track.assign(value=-1, end_=0, _merge="extra")
    pd.testing.assert_frame_equal(
        align_track_with_cooler(track, clr, clr_weight_name=weight_name), aligned
    )


def test_phasing_track_checks_shifted_starts_in_selected_view(small_cooler):
    clr, bins = small_cooler
    track = bins.drop(index=[21, 51]).assign(GC=lambda df: np.linspace(0.3, 0.7, len(df)))
    view = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1250000],
                         "name": ["left"]})
    track.loc[50, ["start", "end"]] += 1  # Outside the selected view.
    track.loc[52, "end"] -= 1
    _, vectors = eigs_cis(clr, track, view_df=view, n_eigs=1)
    assert np.isfinite(vectors["E1"]).all()

    track.loc[20, ["start", "end"]] += 1
    with pytest.raises(ValueError, match="bin starts"):
        eigs_cis(clr, track, view_df=view, n_eigs=1)


def test_view_edges_and_column_order(small_cooler):
    clr,bins=small_cooler
    view=pd.DataFrame({'name':['left','right'],'chrom':['chr1','chr1'],
                       'start':[0,1250000],'end':[1250000,2500000]})
    track=bins.assign(gc=np.linspace(.2,.6,len(bins)))
    _,vectors,qc=eigs_cis(clr,track,view_df=view,return_diagnostics=True)
    assert list(qc.name)==['left','right'] and len(vectors)==100
    view.loc[0,'end']-=1
    with pytest.raises(ValueError,match='bin edges'):
        eigs_cis(clr,view_df=view)


def test_cli_sparse_diagnostics(small_cooler,tmp_path):
    from click.testing import CliRunner
    from cooltools.cli import cli
    clr,_=small_cooler
    prefix=str(tmp_path/'cli')
    result=CliRunner().invoke(cli,['eigs-cis',clr.uri,'--backend','sparse',
                                  '--diagnostics','--out-prefix',prefix])
    assert result.exit_code==0, result.output
    qc=pd.read_csv(prefix+'.cis.qc.tsv',sep='\t')
    assert qc.backend.iloc[0]=='sparse' and qc.solver_residual_max.iloc[0]<1e-8


def test_historical_false_phasing_metric():
    values,vectors=_phase_eigs(np.ones(1),np.arange(6,dtype=float)[None,:],np.arange(6),False)
    np.testing.assert_array_equal(vectors[0],np.arange(6))
