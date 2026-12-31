"""Boundary cases for matrix kernels used by cfizz and Cooler 0.12."""
import os
import subprocess
import sys

import cooler
import numpy as np
import pandas as pd
import pytest

from cooltools.lib import _numutils, numutils


@pytest.fixture(params=["cython", "symmetric", "asymmetric"])
def correction(request):
    if request.param == "cython":
        return lambda a, n, tol: _numutils.iterative_correction_symmetric(
            a, max_iter=n, tolerance=tol
        )
    function = getattr(numutils, f"iterative_correction_{request.param}")
    return lambda a, n, tol: function(a, max_iter=n, tol=tol)


def test_correction_reports_completed_iterations(correction):
    a = np.ones((3, 3))
    assert correction(a, 1, 1e-5)[-1] == (True, 1)
    assert correction(a, 3, 0)[-1] == (False, 3)
    assert correction(a, 1, 0)[-1] == (False, 1)


def test_correction_no_iterations(correction):
    a = np.arange(9).reshape(3, 3)
    a = a + a.T
    corrected, *biases, report = correction(a, 0, 1e-5)
    np.testing.assert_array_equal(corrected, a)
    assert corrected.dtype == np.float64
    assert not np.shares_memory(a, corrected)
    for bias in biases:
        np.testing.assert_array_equal(bias, np.ones(3))
    assert report == (False, 0)
    for invalid in (-1, 0.5):
        with pytest.raises(ValueError, match="max_iter"):
            correction(a, invalid, 1e-5)


def test_correction_no_contacts(correction):
    for a in (np.ones(3), np.empty((0, 0)), np.zeros((3, 3)), np.full((3, 3), np.nan)):
        with pytest.raises(ValueError):
            correction(a, 2, 1e-5)


@pytest.mark.parametrize("module", [numutils, _numutils])
def test_square_matrix_and_matching_mask_required(module):
    with pytest.raises(ValueError, match="square"):
        module.iterative_correction_symmetric(np.ones((2, 3)))
    with pytest.raises(ValueError, match="square"):
        module.observed_over_expected(np.ones((2, 3)))
    with pytest.raises(ValueError, match="mask"):
        module.observed_over_expected(np.ones((3, 3)), np.ones((1, 9), dtype=bool))
    with pytest.raises(ValueError):
        module.iterative_correction_symmetric(np.eye(3), ignore_diags=1)


def test_observed_expected_mask_and_small_regions():
    a = np.arange(16, dtype=float).reshape(4, 4)
    a = a + a.T
    good = np.array([True, False, False, True, True, False, True, False])[::2]
    ref = numutils.observed_over_expected(a, good.copy())
    pixel_mask = np.logical_and.outer(good, good)
    for mask in (good, pixel_mask.T):
        actual = numutils.observed_over_expected(a, mask)
        for observed, expected in zip(actual, ref):
            np.testing.assert_array_equal(observed, expected)
    with pytest.raises(ValueError, match="mask"):
        numutils.observed_over_expected(a, good[:-1])
    with pytest.raises(ValueError, match="ratio"):
        numutils.observed_over_expected(a, dist_bin_edge_ratio=1)
    for module in (numutils, _numutils):
        normalized = module.observed_over_expected(np.array([[3.0]]))
        if module is numutils:
            normalized, edges, sums, counts = normalized
            np.testing.assert_array_equal(edges, [0, 1])
            np.testing.assert_array_equal(sums, [3.0])
            np.testing.assert_array_equal(counts, [1])
        np.testing.assert_array_equal(normalized, [[1.0]])


@pytest.mark.parametrize("symmetric_upper", [True, False])
def test_matvec_matches_cooler_storage(tmp_path, symmetric_upper):
    path = str(tmp_path / "test.cool")
    bins = pd.DataFrame({"chrom": "chr1", "start": [0, 1, 2], "end": [1, 2, 3]})
    a = np.array([[1, 2, 3], [2, 4, 5], [3, 5, 6]])
    if not symmetric_upper:
        a[2, 0] = 7
    i, j = np.nonzero(np.triu(a) if symmetric_upper else a)
    pixels = pd.DataFrame({"bin1_id": i, "bin2_id": j, "count": a[i, j]})
    cooler.create_cooler(path, bins, pixels, symmetric_upper=symmetric_upper,
                         triucheck=symmetric_upper)
    clr = cooler.Cooler(path)
    mask = np.array([True, False, True])
    x = np.array([2, 5])
    with pytest.raises(ValueError, match="chunksize"):
        numutils.MatVec(clr, -1, map)
    for chunksize in (2, 100):
        matvec = numutils.MatVec(clr, chunksize, map)
        np.testing.assert_array_equal(matvec(x, mask), a[mask][:, mask] @ x)
        with pytest.raises(ValueError, match="mask"):
            matvec(x, mask[:-1])
        with pytest.raises(ValueError, match="vector"):
            matvec(x[:1], mask)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_sparse_matvec_indices(dtype):
    y = np.zeros(3)
    x = np.array([2.0, 3.0, 4.0])
    i = np.array([0, 1], dtype=dtype)
    j = np.array([1, 1], dtype=dtype)
    v = np.array([5.0, 7.0])
    multiply = _numutils._matvec_sparse_symmetric
    multiply(y, i, j, v, x)
    np.testing.assert_array_equal(y, [15.0, 31.0, 0.0])
    with pytest.raises(ValueError, match="length"):
        multiply(y, i, j[:1], v, x)
    j[0] = 3 if dtype is np.int32 else 2**32
    with pytest.raises(ValueError, match="index"):
        multiply(y, i, j, v, x)


@pytest.mark.parametrize("ignored", [1, 2])
def test_cython_ignores_unsupported_rows_after_excluding_diagonals(ignored):
    # Only the outer bins have a usable contact. Summing the large diagonal
    # and subtracting it afterwards would also erase this small contact.
    a = np.eye(4) * 1e25
    if ignored == 2:
        a += np.eye(4, k=1) + np.eye(4, k=-1)
    a[0, 3] = a[3, 0] = 1
    out, bias, report = _numutils.iterative_correction_symmetric(a, ignore_diags=ignored)
    np.testing.assert_array_equal(bias, np.ones(4))
    np.testing.assert_array_equal(out, a)
    assert report == (True, 1)


def test_cython_diagonal_only_bin_has_no_effect_on_balance():
    a = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=float)
    out, bias, report = _numutils.iterative_correction_symmetric(a, ignore_diags=1)
    np.testing.assert_array_equal(out, a)
    np.testing.assert_array_equal(bias, np.ones(3))
    assert report == (True, 1)


def test_read_only_numba_cache(tmp_path):
    # A file in place of the sole cache directory also works when CI runs as root.
    blocked = tmp_path / "cache"
    blocked.write_text("keep")
    env = dict(os.environ, NUMBA_CACHE_DIR=str(blocked),
               NUMBA_CACHE_LOCATOR_CLASSES="UserProvidedCacheLocator")
    script = """
import numpy as np
from cooltools.api.insulation import _accumulate_insulation
from cooltools.lib._compartment import _dense_oe_inplace, _dense_support
a = np.full((3, 3), 4.)
np.testing.assert_array_equal(_dense_support(a, 1), [2, 2, 2])
_dense_oe_inplace(a, np.ones(3, dtype=bool), np.arange(4))
np.testing.assert_array_equal(a, np.ones((3, 3)))
counts, values = np.zeros(3), np.zeros(3)
_accumulate_insulation(np.array([0]), np.array([2]), np.array([4]),
                       np.array([0.5]), 2, 1, counts, values, True)
np.testing.assert_array_equal(counts, [0, 4, 0])
np.testing.assert_array_equal(values, [0, 0.5, 0])
"""
    subprocess.run([sys.executable, "-Werror", "-c", script], env=env, check=True)
    assert blocked.read_text() == "keep"


def test_numba_cache_preserves_other_errors(monkeypatch):
    def fail(**options):
        if options.get("cache"):
            raise RuntimeError("invalid cache locator configuration")
        return lambda f: f

    monkeypatch.setattr(numutils.numba, "njit", fail)
    with pytest.raises(RuntimeError, match="invalid cache locator configuration"):
        numutils._cached_njit(lambda x: x)
