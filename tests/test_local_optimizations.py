"""Numerical and ordering contracts for the local cfizz optimizations."""
import numpy as np
import pandas as pd
import pytest

from cooltools.api.insulation import get_n_pixels, insul_diamond
from cooltools.api.snipping import _pileup
from cooltools.api.eigdecomp import cis_eig
from cooltools.lib import numutils


class PixelQuery:
    def __init__(self, pixels, chunksize):
        self.pixels = pixels
        self.chunksize = chunksize

    def read_chunked(self):
        for start in range(0, len(self.pixels), self.chunksize):
            yield {k: v.to_numpy() for k, v in
                   self.pixels.iloc[start:start + self.chunksize].items()}


def dense_oracle(matrix, weights, window, ignore_diags, normalize):
    """Enumerate diamonds independently of the sparse accumulation algorithm."""
    n = len(matrix)
    n_valid, raw, balanced = np.zeros((3, n))
    for k in range(n):
        for i in range(max(0, k - window + 1), k + 1):
            for j in range(k, min(n, k + window)):
                if j - i < ignore_diags:
                    continue
                value = matrix[i, j]
                raw[k] += value
                if weights is None:
                    n_valid[k] += 1
                else:
                    n_valid[k] += not (np.isnan(weights[i]) or np.isnan(weights[j]))
                    value = value * weights[i] * weights[j]
                    if not np.isnan(value):
                        balanced[k] += value
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (raw if weights is None else balanced) / n_valid
        if normalize and not np.isnan(score).all():
            score /= np.nanmedian(score)
    return score, n_valid, balanced, raw


@pytest.mark.parametrize("window,ignored", [(1, 0), (1, 2), (3, 0), (3, 2),
                                           (3, 5), (8, 7), (30, 2), (30, 40)])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("chunksize", [7, 10000])
def test_insulation_against_dense_oracle(window, ignored, weighted, chunksize):
    rng = np.random.default_rng(20261116)
    n, offset = 19, 37
    matrix = np.triu(rng.poisson(3, (n, n))).astype(float)
    matrix[0:5, :] = 0
    weights = rng.uniform(0.01, 1, n)
    weights[[1, 7]] = np.nan
    i, j = np.triu_indices(n)
    pixels = pd.DataFrame({"bin1_id": i + offset, "bin2_id": j + offset,
                           "count": matrix[i, j]})
    pixels = pixels[pixels["count"] != 0]
    bins = pd.DataFrame({"custom": weights}, index=np.arange(offset, offset + n))
    for normalize in [False, True]:
        actual = insul_diamond(PixelQuery(pixels, chunksize), bins, window,
                               ignored, normalize, "custom" if weighted else None)
        expected = dense_oracle(matrix, weights if weighted else None,
                                window, ignored, normalize)
        for got, want in zip(actual, expected):
            np.testing.assert_allclose(got, want, rtol=2e-13, atol=1e-13)


def test_insulation_nonfinite_and_dynamic_range():
    n = 12
    matrix = np.triu(np.ones((n, n)))
    matrix[1, 3], matrix[6, 8] = np.nan, np.inf
    weights = np.array([1e-12, 1e12, np.nan, 0, 1, 1, np.inf, 1, 1, 1, 1, 1])
    i, j = np.triu_indices(n)
    pixels = pd.DataFrame({"bin1_id": i, "bin2_id": j, "count": matrix[i, j]})
    bins = pd.DataFrame({"weight": weights})
    with np.errstate(invalid="ignore"):
        for weighted in [False, True]:
            got = insul_diamond(PixelQuery(pixels, 9), bins, 3, 1, False,
                                "weight" if weighted else None)
            want = dense_oracle(matrix, weights if weighted else None, 3, 1, False)
            for actual, expected in zip(got, want):
                np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=0)


def test_pixel_counts_empty_and_all_bad():
    assert get_n_pixels([], 10).shape == (0,)
    np.testing.assert_array_equal(get_n_pixels(np.ones(8, dtype=bool), 3), 0)
    np.testing.assert_array_equal(get_n_pixels(np.zeros(8, dtype=bool), 0), 0)


def test_insulation_float32_pixel_products():
    rng = np.random.default_rng(42)
    matrix = np.triu(rng.uniform(0, 10, (13, 13))).astype(np.float32)
    weights = rng.uniform(0, 1, 13).astype(np.float32)
    i, j = np.triu_indices(13)
    pixels = pd.DataFrame({"bin1_id": i, "bin2_id": j, "count": matrix[i, j]})
    got = insul_diamond(PixelQuery(pixels, 17), pd.DataFrame({"weight": weights}),
                        4, 2, False)
    want = dense_oracle(matrix, weights, 4, 2, False)
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("reverse_map", [False, True])
def test_pileup_feature_order_unassigned_and_dtype(paired, reverse_map):
    features = pd.DataFrame({"region": ["bb", None, "a", "bb", "a"],
                             "start": [2, 3, 4, 5, 6], "end": [4, 5, 6, 7, 8],
                             "lo": [2, 3, 4, 5, 6], "hi": [4, 5, 6, 7, 8]})
    if paired:
        features = features.rename(columns={c: c + "1" for c in ["start", "end", "lo", "hi"]})
        for c in ["start", "end", "lo", "hi"]:
            features[c + "2"] = features[c + "1"]
    seen = []

    def select(a, b):
        assert a == b
        seen.append(a)
        return a

    def snip(data, a, b, coordinates):
        start = coordinates[0]
        return np.full((2, 2), start + (0.25 if start == 6 else 0),
                       dtype=float if start == 6 else np.int32)

    mapper = (lambda f, args: reversed([f(arg) for arg in args])) if reverse_map else map
    with pytest.warns(UserWarning, match="view regions"):
        stack = _pileup(features, select, snip, map=mapper)
    expected = np.broadcast_to(np.array([2, np.nan, 4, 5, 6.25])[:, None, None], (5, 2, 2))
    np.testing.assert_array_equal(stack, expected)
    assert sorted(seen) == ["a", "bb"]


@pytest.mark.parametrize("masked", [False, True])
def test_cis_eig_clipping_matches_reference_without_mutating_input(masked):
    rng = np.random.default_rng(72)
    A = rng.uniform(0.1, 10, (48, 48))
    A = A + A.T
    if masked:
        A[3, :] = A[:, 3] = np.nan
    original = A.copy()
    reference = A.copy()
    reference[~np.isfinite(reference)] = 0
    mask = reference.sum(axis=0) > 0
    for d in [-1, 0, 1]:
        numutils.set_diag(reference, 1.0, d)
    oe, _, _, _ = numutils.observed_over_expected(reference, mask)
    oe = np.clip(oe, 0, np.percentile(oe[mask, :][:, mask], 99)) - 1
    oe[~mask, :] = oe[:, ~mask] = 0
    vecs, vals = numutils.get_eig(oe, 3, mask_zero_rows=True)
    vecs /= np.sqrt(np.nansum(vecs ** 2, axis=1))[:, None]
    vecs *= np.sqrt(np.abs(vals))[:, None]
    actual_vals, actual_vecs = cis_eig(A, clip_percentile=99)
    np.testing.assert_array_equal(A, original)
    np.testing.assert_allclose(actual_vals, vals, rtol=1e-10, atol=1e-12)
    for actual, expected in zip(actual_vecs, vecs):
        sign = np.sign(np.nansum(actual * expected))
        np.testing.assert_allclose(actual * sign, expected, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("symmetric", [True, False])
def test_iterative_correction_preserves_fractional_updates(symmetric):
    matrix = np.array([[1, 7, 4], [7, 3, 4], [4, 4, 4]])
    if symmetric:
        correct = numutils.iterative_correction_symmetric
    else:
        matrix = matrix[:2]
        correct = numutils.iterative_correction_asymmetric
    expected = correct(matrix.astype(np.float64), max_iter=5)
    for dtype in (np.int64, np.float32):
        data = matrix.astype(dtype)
        result = correct(data, max_iter=5)
        np.testing.assert_array_equal(data, matrix)
        for actual, reference in zip(result, expected):
            np.testing.assert_array_equal(actual, reference)
