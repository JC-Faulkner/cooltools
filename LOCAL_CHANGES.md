# Local cfizz build of cooltools

Version: `0.8.0` (requested local release name). This is a local derivative, not an official
Open2C release. Upstream is <https://github.com/open2c/cooltools>, tag `v0.7.1`,
commit `315ef72d8b199fc12a0716a89981440947e74e5b`. Local branch:
`local/cooler-0.12.1`; publication branch: `main` in
<https://github.com/JC-Faulkner/cooltools>.

The current compartment revision is documented in
[COMPARTMENT_UPGRADE.md](COMPARTMENT_UPGRADE.md), including the new sparse
path, API/QC changes and real/synthetic 25/100 kb comparisons.

## Compatibility changes

- Replace the six removed `Cooler._load_attrs` calls with a shared helper using
  `Cooler.open`. Paths are relative to the Cooler root, including `.mcool`
  resolution groups. Copy attributes before closing the read-only handle and
  preserve constructor HDF5 options. Pileup uses the same helper.
- Translate dotfinder's genome-wide tile coordinates before indexing a regional
  expected matrix. This preserves distances when cooler 0.12 bounds slices.
- Support pandas 3 in CLI table reads, snipper coordinate access, categorical
  saddle validation, rearrangement grouping, and all-NA dot thresholds.
- Honor explicit `map_functor` without passing the argument twice. Keep the
  existing process count and custom mapper API.
- Keep cooler's stricter writer checks enabled. The upstream sampling test uses
  a canonical sorted copy of its historical fixture, which contains 8,489
  descending pixel keys; coverage test chromosomes now start at zero.

## Computation and memory

**Insulation:** replace repeated scans for every pair of window offsets with a
Numba kernel that adds each pixel only to the diamond centers containing it.
For P nearby pixels and window width W, accumulation changes from O(P W²)
array scans to O(P W) native additions. Prefix counts compute valid-pixel
denominators without W² masks. Pixels remain chunked, and balancing products
retain their input dtype. The accumulators are float64. No `fastmath` or
subtractive range sums are used; NaNs and infinities affect only their own
windows. Addition order can introduce floating-point rounding differences.
Region HDF5 handles are closed explicitly.

**Pileup:** allocate regional and final stacks directly, and place snippets by
their original feature ranks. Avoid retaining lists of all snippets, concatenating
all region stacks, and copying the full stack again to reorder it. Preserve dtype
promotion, BED/BEDPE ordering, missing-region NaNs, and custom mapper ordering.
Two-character region names are treated as names. BEDPE format detection checks
`end2`. The complete returned stack still requires O(features × window area)
memory; this is not a streaming-mean API. Parallel workers and eager custom maps
can still buffer regional results.

**Compartment, first 0.8.0 build (historical):** compute the clipping percentile with at most one masked matrix
copy, then clip the O/E matrix in place. Do not modify the caller's input or change
eigendecomposition, phasing, normalization, or clipping definitions. The dense
eigensolver and its O(N²) storage remain.

## Build and reproduce

The compiled extension now builds with NumPy 2 headers and Cython 3.
The runtime accepts NumPy `>=1.26,<3` and cooler `>=0.10.4,<0.13`.
The cfizz integration checks use the same Linux x86-64 CPython 3.12 wheel
with NumPy 1.26.4 and 2.5.2, cooler 0.12.1, pandas 3.0.6 and SciPy 1.17.1.
An older wheel compiled against NumPy 1.x must be rebuilt for NumPy 2.

Use the default isolated build and a C compiler. The constraints select the
NumPy 1.26.4 runtime and Bioframe `0.8.0+cfizz.1` after the build.

```bash
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install -c constraints-cfizz.txt dist/cooltools-0.8.0-*.whl
```

Test the installed wheel from outside this source directory to avoid importing
an unbuilt source tree:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg \
python -m pytest -q -o addopts= --import-mode=importlib /path/to/cooltools-local/tests
```

`-o addopts=` disables upstream's optional coverage/flake8 add-ons, not test
selection. The functional suite includes upstream tests plus independent dense
insulation oracles, float32 products, nonfinite data, nested Cooler metadata,
custom weights, eigenvector sign alignment, snippet order/dtype, multiprocessing
sampling and custom mapper regressions.

`benchmarks/benchmark_cfizz.py` runs each benchmark in a fresh process, excludes
input generation and JIT warmup from timing, and records three timing samples
and process-wide peak RSS. Use identical thread limits for both environments:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python benchmarks/benchmark_cfizz.py insulation --output /tmp/insulation
```

Cases are `insulation`, `pileup`, `compartment`, and `insulation_pipeline`.
The last case includes HDF5 reads and TAD boundary calls on the bundled mouse
fixture. The pileup case measures extraction/assembly using synthetic snippets,
not chromosome reads or observed/expected calculation. Synthetic kernel gains
must not be interpreted as whole-workflow speedups. First-use JIT compilation
adds latency and is excluded from the reported warm timings.

## Local records and limitations

Builds, baseline snapshots, full test logs and installation receipts are retained
in the maintainer's local archive. Portable benchmark summaries are included in
`benchmarks/`; machine-specific environment snapshots are not distributed.
The official 0.7.1 baseline with cooler 0.10.4 had 47 passing and 18 failing
upstream tests in this modern dependency environment before these patches.

This derivative is distributed through its GitHub repository. Future cooler
versions require separate validation. Internal Cooler indexing
helpers still exist in this upstream code and need rechecking on future upgrades.
Production-scale biological datasets have not been reprocessed by this change.

## First-build validation and measured results (2026-11-16, historical)

Installed-wheel functional tests: **122 passed** with cooler 0.10.4 and **122 passed** with cooler 0.12.1. Existing cfizz integration tests: **23 passed**.

Linux x86_64, Python 3.12.15; one BLAS/OpenMP thread. Three warm runs per fresh process, median below. Baseline is official cooltools 0.7.1 + cooler 0.10.4; local is this wheel + cooler 0.12.1.

| Workload | Baseline time | Local time | Speed ratio | Baseline peak RSS | Local peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| insulation | 1.9437 s | 0.0115 s | 169.45× | 333.8 MiB | 380.5 MiB |
| pileup | 0.1802 s | 0.0882 s | 2.04× | 691.6 MiB | 476.7 MiB |
| compartment | 1.8918 s | 1.8492 s | 1.02× | 637.4 MiB | 636.9 MiB |
| insulation_pipeline | 1.8888 s | 0.7006 s | 2.70× | 306.7 MiB | 345.4 MiB |

The bundled mouse insulation pipeline improves about 2.7×; the much larger kernel speedup does not include I/O. Pileup stack assembly improves about 2× and reduces peak RSS about 31%. Compartment runtime and process peak RSS are effectively unchanged at this scale: fewer clipping copies do not eliminate the dense eigensolver bottleneck.

Insulation process peak RSS increases by roughly 39–47 MiB in these cases, including the added Numba runtime/JIT footprint. The optimization trades that fixed overhead for faster window accumulation; short cold runs may benefit less.

All saved benchmark arrays pass `rtol=1e-9, atol=1e-10`, including NaN placement. Pileup values are identical; insulation raw counts and valid-pixel counts are identical; the full insulation pipeline (including boundary strengths/flags) differs by at most 6.91e-15. Compartment eigenvalues/vectors differ by less than 8.5e-14. Independent small dense-oracle tests use tighter tolerances. Results and individual timings are in `benchmarks/results-20261116.json`.

The recorded benchmarks were collected with the compatibility prototype named
`0.7.1+chen.cfizz.1`. Version 0.8.0 retains those tested computational changes and
updates package metadata and environment records; historical benchmark version
labels remain unchanged. Python package metadata supports 3.9–3.12, with this
release validated on 3.12.15. `constraints-cfizz.txt` pins the tested core runtime.
The comparison environments contain copies of the cached official distributions,
so upgrading the primary cfizz environment cannot change the baseline.

## Installing local 0.8.0 in the current environment

The cfizz environment uses Conda-managed cooler 0.12.1 and pip-managed
cooltools. The baseline constraints retain NumPy 1.26.4. Local pairtools 1.2.0
and pyBigWig 0.4.0 use NumPy 2 headers for both the baseline and NumPy 2.5.5.
Keep pysam 0.23.3 with the local pairtools wheel, and observe the NumPy
upper bound of the installed Numba version.

On Linux, multithreaded parents using fork start isolated Loky workers through
joblib. Other start methods and caller-supplied maps remain available. Both passes of dots share one pool. BigWig
export checks 32-bit ranges and uses contiguous arrays when supported.
Build a wheel using the command above. In a prepared CPython 3.12 Linux x86_64
environment with Bioframe `0.8.0+cfizz.1` and the other runtime dependencies
installed, install the resulting wheel. See [README.md](README.md#installation)
to prepare a wheelhouse for a fresh offline installation.

```bash
python -m pip install --force-reinstall --no-index --no-deps dist/cooltools-0.8.0-cp312-cp312-linux_x86_64.whl
python -m pip check
cooltools --version
```

Core dependency versions are in `constraints-cfizz.txt`. Full Conda explicit and
pip freeze snapshots and rollback scripts remain in the maintainer's local
archive; they describe that machine and are not portable installation inputs.
Restart an existing Python/notebook process after upgrading
so it imports the new package instead of retaining previously imported modules.
