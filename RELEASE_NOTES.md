# cooltools 0.8.0 — JC-Faulkner/cfizz derivative

This release is based on Open2C cooltools **v0.7.1**, commit
`315ef72d8b199fc12a0716a89981440947e74e5b`. It retains the MIT license and upstream
authorship. Version **0.8.0** identifies this independently maintained derivative,
not an official Open2C release. Install from this repository; the upstream PyPI
project is a separate distribution channel.

## Maintenance update (2026-12-31)

- Trans decomposition accepts a seed and uses floating-point correction for
  all numeric weights. Both samplers use the same coverage mask. Invalid
  partitions and empty or constant trans matrices raise an error.
- Custom trans partitions use absolute Cooler bin offsets. Track coverage
  checks use the selected regions.
- Pileup keeps existing region columns in the caller's input table.
- MatVec handles 32- and 64-bit bin IDs and respects both Cooler storage modes.
  Matrix kernels validate dimensions and masks before indexing.
- Iterative correction reports completed iterations. Zero steps return an
  unchanged copy with unit biases. Empty or unsupported inputs raise an error.
  Cython balancing skips rows left without contacts after diagonal exclusion.
- Insulation and dense compartment kernels still run when Numba cannot
  find a writable cache directory.
- Build requirements are declared in pyproject.toml.

## Maintenance update (2026-12-29)

- Compartment phasing now reads the supplied signal even when the Cooler has a
  bin annotation called `value`. Strict alignment rejects shifted intervals in
  the selected view. Dense and sparse symmetry checks use the same tolerance.
- Insulation accepts scalar windows. Missing boundary scores are excluded from
  threshold estimation. Duplicate bin IDs retain their input order.
- Pileup reads plain and gzip-compressed BED and BEDPE files. For raw counts,
  pass `--clr-weight-name ""`. To retain the main diagonal use `--ignore-diags 0`.
  Omitting the option uses the balancing metadata or a fallback of two diagonals.
  With `flank=None`, partial terminal bins are included.
- Cis O/E curves are indexed by the `dist` column. Undefined expectations
  yield missing signal. Saddle calculations now read the Cooler in row blocks.
  The upper edge belongs to the final signal bin. The CLI defaults to the full
  quantile range and excludes outliers before calculating corner strengths.
  In the strength profile, index k corresponds to corners of width k. Index
  zero is reserved. Results from previous builds can differ for these cases.
- Importing the library leaves host logging and pandas warning settings intact.
- The five CLI commands with `--bigwig` can write directly through pyBigWig.
  The UCSC fallback now reports conversion failures. Use `--output` with
  `coverage --bigwig` and `insulation --bigwig` to name the tracks.

## Changes

- Compatibility with cooler 0.12.1: public metadata access, regional dotfinder
  indexing, and preservation of stricter Cooler input checks.
- pandas 3 compatibility and fixes for custom mappers, pileup feature ordering,
  and CLI table handling.
- Numba insulation accumulation and prefix-based valid-pixel counts; preallocated
  pileup assembly reduces copies and peak memory.
- Sparse compartment computation for regions with at least 4000 bins, with an
  explicit dense override and the existing default two-result API.
- Reproducible eigensolver initialization, residual/convergence checks, optional
  diagnostics, robust phasing, and strict compartment coordinate alignment.

See [LOCAL_CHANGES.md](LOCAL_CHANGES.md) for compatibility details and historical
benchmarks, and [COMPARTMENT_UPGRADE.md](COMPARTMENT_UPGRADE.md) for the compartment
API, current benchmarks and interpretation limits. Companion cfizz changes live
in the cfizz project; installing this package does not update cfizz itself.

## Validation and performance

The current CPython 3.12 Linux wheel was tested with NumPy 1.26.4 and 2.5.5
and cooler 0.12.1. Tests read back BigWig
coordinates and signal values and compare them with the corresponding TSVs.
An earlier comparison on NumPy 1.26.4 and 2.5.2 reproduced
the reference compartment labels for all 200 bins at 100 kb and all 800 bins
at 25 kb in a human HFF chr1 0–20 Mb subset. These comparisons check numerical
consistency. They do not measure biological accuracy or genome-wide performance.

With NumPy 1.26.4 on that subset, the cfizz cis saddle calculation with 98
signal bins and one worker took 0.14 s at 100 kb and 0.20 s at 25 kb. The
previous local installation took 0.92 s and 1.04 s respectively. Timings are
medians of three warm runs. Counts matched exactly and the largest difference
in accumulated O/E was below 3e-12. See the earlier benchmark notes for the
separate compartment measurements below.

On the recorded 8000-bin synthetic compartment input, the new automatic sparse
path took 1.604 s versus 12.540 s for the previous local build, with process peak
RSS of 835.9 versus 3401.6 MiB. Small real subsets showed modest additional QC
overhead. These workload-specific measurements are not whole-workflow speedups
or evidence of improved biological classification accuracy.

## Installation and limitations

Follow [README.md](README.md) to build and install. `constraints-cfizz.txt` records
the NumPy 1.26.4 runtime for Python 3.12. Rebuild older wheels using NumPy 2
headers and Cython 3 to use the same wheel with NumPy 1.26.4 and 2.5.5.
Python 3.13+, future cooler versions and other platforms need separate validation. A/B interpretation
requires a meaningful phasing track; deterministic numerical signs alone do not
identify A and B compartments.
