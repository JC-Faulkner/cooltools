# Local 0.8.0 compartment revision — 2026-11-16

This is a local derivative of Open2C cooltools 0.7.1, retaining the requested
version **0.8.0**. It is not an official Open2C release. This revision supersedes
the first local 0.8.0 build's compartment implementation. Previous builds and
installation receipts are retained in the maintainer's local archive. Portable
benchmark records are included in this repository.

## Algorithm and API

`cis_eig` accepts dense arrays and SciPy sparse matrices. The sparse path stores
normalized contacts S and represents the centered matrix as `S - 11ᵀ` through a
SciPy LinearOperator. It retains implicit zero contacts in distance expectations
and exact linear percentile clipping. It uses the upstream logarithmic distance
bins, ignored-diagonal replacement, valid-bin mask, and eigenvalue amplitude
weighting. Input matrices are not mutated. Dense preparation uses in-place O/E
normalization to reduce matrix copies.

`eigs_cis` selects sparse loading for regions containing at least 4000 bins;
smaller regions use dense computation. Override `backend="dense"` or `"sparse"`
and `dense_threshold` when appropriate. High-density maps can make sparse storage
less efficient: the threshold is a size heuristic, not a guarantee of a speedup.
The full returned saddle/OE matrices in cfizz still require quadratic storage.

Both APIs retain their default two-result return contract. Opt into a third
diagnostics object with `return_diagnostics=True`. New keyword-only controls:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `backend` | `auto` | Storage/solver path, not genomic resolution |
| `min_bin_contacts` | `0` | Minimum observed nonzero partners outside ignored diagonals; measured before filtering |
| `solver_tol` | `0.0` | ARPACK machine-precision target by default |
| `solver_maxiter` | `None` | Optional iteration limit |
| `random_state` | `0` | Reproducible starting vector |
| `return_diagnostics` | `False` | Coverage, eigenpair residuals, spectral gap and phasing metrics |

Nonconverged or numerically inconsistent eigenpairs raise an error. Constant,
all-missing or zero-correlation phasing tracks leave numerical eigenvectors
intact with a deterministic sign and a warning. A deterministic sign alone has
no A/B meaning. Default eigenvalue ordering is retained; E2/E3 are not silently
promoted to E1. Sorting remains an explicit `sort_metric` choice.

Compartment phasing intervals must exactly match cooler bin coordinates.
Analysis view boundaries must align to bin edges, including short chromosome
terminal bins; adjacent views cannot share part of a bin. The generic
`align_track_with_cooler` helper retains partial-terminal-track compatibility
unless `check_bin_ends=True` is requested.

The CLI supports `--backend`, `--dense-threshold`, `--min-bin-contacts`,
`--solver-tol`, `--solver-maxiter`, `--random-state` and `--diagnostics`.
The latter writes `PREFIX.cis.qc.tsv`; existing vector/value filenames remain.

## Measured validation

Baseline: the **previous local 0.8.0** with cooler 0.12.1. Candidate uses the
same dependencies. Linux x86_64, CPython 3.12, one BLAS/OpenMP thread; fresh
processes, JIT warmup excluded from elapsed time. Synthetic rows are medians of
two process runs. Peak RSS includes imports, input loading and computation.

| Synthetic input | Previous time | New automatic path | New time | Previous RSS | New RSS |
| --- | ---: | --- | ---: | ---: | ---: |
| 100 kb, 2000 bins | 0.596 s | dense | 0.510 s | 589.9 MiB | 505.1 MiB |
| 25 kb, 8000 bins | 12.540 s | sparse | 1.604 s | 3401.6 MiB | 835.9 MiB |

The fine-grid case is approximately **7.82× faster**, with **75.4% less peak
process memory**. Explicit dense computation at 8000 bins took 8.973 s and
1928.8 MiB. These are workload-specific results, not whole-cfizz speedups.

For the real HFF chr1:0–20 Mb subset (800 bins at 25 kb, 200 at 100 kb), added
validation/QC overhead makes short runs slightly slower: 25 kb dense 0.136→0.154 s,
100 kb dense 0.081→0.091 s. Single-run short timings are descriptive, not stable
performance estimates. Automatic selection uses dense for both small regions.

Across both resolutions, both datasets and both new backends, sign-aligned
E1–E3 differ from the previous implementation by at most **1.71e-14**;
eigenvalue differences are at most **4.55e-12**. NaN masks agree exactly.
Independent dense reference tests also exercise masked bins, sparse zeros,
diagonal policies, clipping, small/all-zero inputs and convergence failures.

The real-data comparison uses 1,365,923 contact counts from a locally labeled
hg38 HFF input, exactly
aggregated from **1 kb** into 25/100 kb and balanced separately. Reference GC is
computed from the matching hg38 FASTA. There are 727/800 and 184/200 valid bins,
respectively. Among 177 complete shared 100 kb bins, mean 25 kb E1 versus 100 kb
E1 has Spearman **0.98219** and sign agreement **99.435%**. These describe local
consistency, not biological accuracy against independent truth. The local source
map's coordinate provenance was not independently established; this comparison
is an engineering consistency check and is not a validated biological dataset.

A planted synthetic signal with 75 kb islands gives fine-bin state agreement
of 100% at 25 kb and 96.25% after expanding 100 kb calls. This illustrates grid
resolution loss in that simulation. The new and previous algorithms agree at
the same resolution; it is not evidence of a new biological classifier.

## Reproduction and limits

`benchmarks/compartment_precision.py` contains data preparation and independent
worker entry points. `benchmarks/compartment-results-20261116.json` contains all
timings, numerical errors, real-data QC and comparison statistics. The local
artifact directory contains `run_benchmarks.py`, `validate_results.py`, raw
results, input hashes, logs, and the PDF/PNG validation figure.

The tested real interval is a regional subset, not a whole-genome reanalysis.
No independent epigenomic truth or biological replicate study was performed.
Phasing correlation and residual checks are QC measures, not calibrated
classification confidence. Near-degenerate components may still rotate within
their eigenspace. Resolution does not create contact information: low-depth
25 kb data may be less reliable despite a finer coordinate grid.

For the upstream interpretation of eigenvectors and phasing, see the
[Open2C compartment tutorial](https://cooltools.readthedocs.io/en/latest/notebooks/compartments_and_saddles.html).
