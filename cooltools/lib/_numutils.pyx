from operator import add
from cooler.parallel import split
import cython
import numpy as np

cimport numpy as np
from cpython cimport bool


ctypedef unsigned long ulong
ctypedef unsigned int uint
ctypedef unsigned short ushort
ctypedef unsigned char uchar

ctypedef fused bin_id_t:
    np.int32_t
    np.int64_t

cdef extern from "stdlib.h":
    long c_libc_random "random"()
    double c_libc_drandom "drand48"()


def logbins(lo, hi, ratio=0, N=0, version=2):
    """Make bins with edges evenly spaced in log-space.

    Parameters
    ----------
    lo, hi : int
        The span of the bins.
    ratio : float
        The target ratio between the upper and the lower edge of each bin.
        Either ratio or N must be specified.
    N : int
        The target number of bins. The resulting number of bins is not guaranteed.
        Either ratio or N must be specified.

    version : int
        version=1 is a legacy mirnylib version

        version=2 fixes ordering of bin gaps for some values, making sure
        that bin gaps are always increasing (2/2/2020)

    """
    lo = int(lo)
    hi = int(hi)
    if ratio != 0:
        if N != 0:
            raise ValueError("Please specify N or ratio")
        N = int(np.log(hi / lo) / np.log(ratio))
    elif N == 0:
        raise ValueError("Please specify N or ratio")
    data10 = np.logspace(np.log10(lo), np.log10(hi), N)
    data10 = np.array(np.rint(data10), dtype=int)
    data10 = np.sort(np.unique(data10))

    if version > 1:
        data10 = np.cumsum(np.r_[data10[0], np.sort(np.diff(data10))])

    assert data10[0] == lo
    assert data10[-1] == hi

    return data10


@cython.boundscheck(False)
@cython.nonecheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def observed_over_expected(matrix, mask=None):
    "Calculates observedOverExpected of any contact map, over regions where mask==1"

    if np.ndim(matrix) != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]:
        raise ValueError("Expected a nonempty square contact matrix")
    cdef Py_ssize_t N = matrix.shape[0]

    cdef np.ndarray[np.double_t, ndim = 2] data = np.array(
        matrix, dtype = np.double, order = "C")
    cdef np.ndarray[np.double_t, ndim = 2] datamask
    cdef bool has_mask = mask is not None
    if has_mask:
        if np.shape(mask) != (N, N):
            raise ValueError("Pixel mask must match the contact matrix")
        datamask = np.array(np.asarray(mask) == 1, dtype=np.double, order="C")

    cdef i, j, offset, lo, hi, n_pixels
    cdef double sum_pixels, mean_pixel
    n_pixels = 0
    sum_pixels = 0

    bins = [0, 1] if N == 1 else [0] + list(logbins(1, N, 1.03))
    cdef int n_bins = len(bins)
    for lo, hi in zip(bins[:n_bins-1], bins[1:]):
        sum_pixels = 0
        n_pixels = 0
        for offset in range(lo, hi):
            for j in range(0, N-offset):
                if not has_mask or datamask[offset+j, j]==1:
                    sum_pixels += data[offset+j, j]
                    n_pixels += 1
        if not n_pixels:
            continue
        mean_pixel = sum_pixels / n_pixels
        if mean_pixel != 0:
            for offset in range(lo, hi):
                for j in range(0, N-offset):
                    if not has_mask or datamask[offset+j, j]==1:
                        data[offset + j, j] /= mean_pixel
                        if offset > 0:
                            data[j, offset+j] /= mean_pixel

    return data


@cython.boundscheck(False)
@cython.nonecheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def iterative_correction_symmetric(
    x, max_iter=1000, ignore_diags = 0, tolerance=1e-5):
    """The main method for correcting DS and SS read data.
    By default does iterative correction, but can perform an M-time correction

    Parameters
    ----------

    x : np.ndarray
        A symmetric matrix to correct.
    max_iter : int
        Maximum iteration count. Zero returns an unchanged copy and unit biases.
    ignore_diags : int
        Exclude this many diagonals from the sums used for balancing.
        These entries remain in the returned matrix.
    tolerance : float
        If less or equal to zero, will perform max_iter iterations.

    Returns
    -------
    _x : np.ndarray
        Corrected matrix
    totalBias : np.ndarray
        Vector with corrections biases
    report : (bool, int)
        A tuple that reports convergence
        status and used number of iterations
    """
    x = np.array(x, dtype=np.double, order="C", copy=True)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or not x.shape[0]:
        raise ValueError("Expected a nonempty square contact matrix")
    cdef Py_ssize_t N = x.shape[0]
    if max_iter < 0 or not np.isfinite(max_iter) or int(max_iter) != max_iter:
        raise ValueError("max_iter must be a nonnegative integer")
    if ignore_diags < 0 or ignore_diags >= N or int(ignore_diags) != ignore_diags:
        raise ValueError("ignore_diags must be an integer between 0 and N-1")
    cdef np.ndarray[np.double_t, ndim = 2] _x = x
    cdef np.ndarray[np.double_t, ndim = 1] s
    cdef Py_ssize_t excluded = int(ignore_diags)
    cdef double row_sum
    cdef np.ndarray[np.double_t, ndim = 1] totalBias = np.ones(N, np.double)

    cdef Py_ssize_t i, j, iternum = 0
    cdef Py_ssize_t steps = int(max_iter)
    cdef bool converged = False
    if steps == 0:
        return x, totalBias, (False, 0)

    for iternum in range(steps):
        if excluded == 0:
            s = np.sum(_x, axis=1)
        else:
            # Summing then subtracting a dominant diagonal loses small contacts.
            s = np.empty(N, dtype=np.double)
            for i in range(N):
                row_sum = 0.0
                for j in range(i - excluded + 1):
                    row_sum += _x[i, j]
                for j in range(i + excluded, N):
                    row_sum += _x[i, j]
                s[i] = row_sum

        valid = s != 0
        if not valid.any():
            raise ValueError("No nonzero contacts for correction")
        scale = np.mean(s[valid])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Correction requires a positive finite mean contact sum")
        s = s / scale
        s[~valid] = 1
        s -= 1
        s *= 0.8
        s += 1
        totalBias *= s

        for i in range(N):
            for j in range(N):
                _x[i, j] = _x[i, j] / (s[i] * s[j])

        if (tolerance > 0) and (np.abs(s - 1).max() < tolerance):
            converged=True
            break

    corr = totalBias[valid].mean()
    x  = x * corr * corr #renormalizing everything
    totalBias /= corr
    report = (converged, iternum + 1)

    return x, totalBias, report


@cython.boundscheck(False)
@cython.nonecheck(False)
@cython.wraparound(False)
def fake_cis(
        np.ndarray[np.double_t, ndim=2] data,
        np.ndarray[np.uint8_t, ndim=2] mask
):
    """
    Replace target pixels (e.g. cis areas) of a contact matrix with decoy data
    sampled from source pixels (e.g. trans areas) in the same row or column.

    Operation is done in-place.

    Parameters
    ----------
    data : array of double (n, n)
        Contact matrix.
    mask : array of uint8 (n, n)
        Ternary mask. 0 = source pixels to sample from, 1 = target pixels to
        fill, 2 = invalid pixels to ignore.

    """
    if data is None or mask is None:
        raise ValueError("data and mask are required")
    cdef Py_ssize_t N = data.shape[0]
    cdef Py_ssize_t i, j, row_or_col, src_i, src_j
    if data.shape[1] != N or mask.shape[0] != N or mask.shape[1] != N:
        raise ValueError("data and mask must be square and have matching shapes")
    if N == 0:
        return
    # A target with no source in either row would never leave the sampler.
    cdef np.ndarray[np.uint8_t, ndim=1] row_min = mask.min(axis=1)
    for i in range(N):
        for j in range(i, N):
            if mask[i, j] == 1:
                if row_min[i] and row_min[j]:
                    raise ValueError("No source pixel for cis target")
                while True:
                    row_or_col = c_libc_random() % 2
                    if row_or_col == 0:
                        src_i = i
                    else:
                        src_i = j
                    src_j = c_libc_random() % N

                    if mask[src_i, src_j] == 0:  # valid source pixel?
                        data[i, j] = data[j, i] = data[src_i, src_j]
                        break


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
def _matvec_sparse_symmetric(
        np.ndarray[np.double_t, ndim=1] y not None,
        np.ndarray[bin_id_t, ndim=1] bin1 not None,
        np.ndarray[bin_id_t, ndim=1] bin2 not None,
        np.ndarray[np.double_t, ndim=1] values not None,
        np.ndarray[np.double_t, ndim=1] x not None,
        bint symmetric_upper=True):
    """
    Multiply a chunk of upper-triangle or square Cooler pixels by x.

    bin1, bin2 : 1D array
        sparse representation of A
    x : 1D array
        input vector
    y : 1D array
        output vector (values are added to this)

    """
    cdef Py_ssize_t n = bin1.shape[0], size = x.shape[0]
    cdef Py_ssize_t ptr, i, j
    cdef double Aij
    if bin2.shape[0] != n or values.shape[0] != n or y.shape[0] != size:
        raise ValueError("Inconsistent pixel or vector lengths")
    for ptr in range(n):
        i, j, Aij = bin1[ptr], bin2[ptr], values[ptr]
        if i < 0 or i >= size or j < 0 or j >= size:
            raise ValueError("Pixel bin index outside the matrix")
        y[i] += Aij * x[j]
        if symmetric_upper and j > i:
            y[j] += Aij * x[i]


def _matvec_product(x, symmetric_upper, chunk):
    pixels = chunk['pixels']
    i = pixels['bin1_id']
    j = pixels['bin2_id']
    v = pixels['count'].astype(float)
    y = np.zeros(len(chunk['bins']['chrom']))
    _matvec_sparse_symmetric(y, i, j, v, x, symmetric_upper)
    return y


class MatVec(object):
    """Multiply a vector on the selected bins by the unbalanced Cooler matrix."""

    def __init__(self, clr, chunksize, map):
        if not isinstance(chunksize, (int, np.integer)) or chunksize < 1:
            raise ValueError("chunksize must be a positive integer")
        self.clr = clr
        self.chunksize = chunksize
        self.map = map

    def __call__(self, x, mask):
        n = len(self.clr.bins())
        mask = np.asarray(mask)
        if mask.shape != (n,) or mask.dtype.kind != "b":
            raise ValueError("Expected a boolean mask covering all cooler bins")
        if np.shape(x) != (np.count_nonzero(mask),):
            raise ValueError("Expected one vector entry per selected bin")

        x_full = np.zeros(n)
        x_full[mask] = x

        y_full = (
            split(self.clr, map=self.map, chunksize=self.chunksize)
            .pipe(_matvec_product, x_full, self.clr.storage_mode == "symmetric-upper")
            .reduce(add, np.zeros(n))
        )
        y = y_full[mask]

        return y
