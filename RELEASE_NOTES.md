# cooltools 0.8.0 — JC-Faulkner/cfizz derivative

This release is based on Open2C cooltools **v0.7.1**, commit
`315ef72d8b199fc12a0716a89981440947e74e5b`. It retains the MIT license and upstream
authorship. Version **0.8.0** identifies this independently maintained derivative,
not an official Open2C release. Install from this repository; the upstream PyPI
project is a separate distribution channel.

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

The computational source was validated locally with CPython 3.12.15, NumPy 1.26.4
and cooler 0.12.1. The installed-build validation included 173 cooltools tests,
12 companion cfizz quality tests, 23 existing cfizz integration tests, and
real-data 25/100 kb smoke checks. A separate compatibility run passed 77 related
tests with cooler 0.10.4. These are local results, not a claim about unrun GitHub CI
or every version in the declared dependency ranges.

On the recorded 8000-bin synthetic compartment input, the new automatic sparse
path took 1.604 s versus 12.540 s for the previous local build, with process peak
RSS of 835.9 versus 3401.6 MiB. Small real subsets showed modest additional QC
overhead. These workload-specific measurements are not whole-workflow speedups
or evidence of improved biological classification accuracy.

## Installation and limitations

Follow [README.md](README.md) to build and install. `constraints-cfizz.txt` records
the NumPy 1.26.4 runtime for Python 3.12. Rebuild older wheels using NumPy 2
headers and Cython 3 to use the same wheel with NumPy 1.26.4 and 2.5.2.
Python 3.13+, future cooler versions and other platforms need separate validation. A/B interpretation
requires a meaningful phasing track; deterministic numerical signs alone do not
identify A and B compartments.

The NumPy update changes packaging requirements and preserves the computational code. Upstream PyPI publishing workflows
are restricted to the upstream repository and do not publish this derivative.
