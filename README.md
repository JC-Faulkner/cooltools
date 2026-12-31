# cooltools: enabling high-resolution Hi-C analysis in Python

This repository contains **cooltools 0.8.0, the JC-Faulkner/cfizz derivative** of
[Open2C cooltools 0.7.1](https://github.com/open2c/cooltools/tree/v0.7.1).
It adds cooler 0.12.1 and pandas 3 compatibility, faster insulation and pileup
implementations, and sparse compartment computation with numerical diagnostics.
The version number identifies this derivative; it is **not an official Open2C
release** and is not published to PyPI.

See [release notes](RELEASE_NOTES.md), [compatibility and benchmarks](LOCAL_CHANGES.md),
and [compartment API and validation](COMPARTMENT_UPGRADE.md).

## Licensing

Open2C's code and documentation retain their original [MIT license](LICENSE)
and attribution. Junfan Chen's original additions and modifications in this
derivative are covered by [MITNC-1.0](LICENSE-MITNC). Copies previously
released under MIT remain available under those terms.


<img src="https://github.com/open2c/cooltools/blob/master/docs/figs/cooltools-logo-futura.png" width=15%> 

[![Pytest](https://github.com/JC-Faulkner/cooltools/actions/workflows/pytest.yml/badge.svg)](https://github.com/JC-Faulkner/cooltools/actions/workflows/pytest.yml)
[![Documentation Status](https://readthedocs.org/projects/cooltools/badge/?version=latest)](https://cooltools.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://zenodo.org/badge/82413481.svg)](https://zenodo.org/badge/latestdoi/82413481)

> tools for your .cools

Chromosome conformation capture technologies reveal the incredible complexity of genome folding. A growing number of labs and multiple consortia, including the 4D Nucleome, the International Nucleome Consortium, and ENCODE, are generating higher-resolution datasets to probe genome architecture across cell states, types, and organisms. Larger datasets increase the challenges at each step of computational analysis, from storage, to memory, to researchers’ time. The recently-introduced [***cooler***](https://github.com/open2c/cooler/tree/master/cooler) format readily handles storage of high-resolution datasets via a sparse data model.

***cooltools*** leverages this format to enable flexible and reproducible analysis of high-resolution data. ***cooltools*** provides a suite of computational tools with a paired python API and command line access, which facilitates workflows either on high-performance computing clusters or via custom analysis notebooks. As part of the [***Open2C*** ecosystem](https://open2c.github.io/), ***cooltools*** also provides detailed introductions to key concepts in Hi-C-data analysis with interactive notebook documentation. For more information, see the [preprint](https://doi.org/10.1101/2022.10.31.514564): https://doi.org/10.1101/2022.10.31.514564.

## Requirements

The following are required before installing cooltools:

* Python 3.9–3.12 (validated on CPython 3.12.15, Linux x86_64)
* NumPy `>=1.26,<3` at runtime. Source builds use NumPy 2 headers, Cython 3 or later and a C compiler.
* cooler `>=0.10.4,<0.13`. Use 0.12.1 with NumPy 2.5.5. In cooler 0.10.4,
  file creation triggers a NumPy deprecation warning that fails strict warning checks.

## Installation

Use a dedicated environment and install from this repository:

```bash
git clone https://github.com/JC-Faulkner/cooltools.git
cd cooltools
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c constraints-cfizz.txt .
python -m pip check
cooltools --version
```

The constraints file selects NumPy 1.26.4 and pins the Bioframe
`0.8.0+cfizz.1` source archive by commit and SHA-256. This Bioframe version
fixes pandas 3 single-column grouping warnings in `merge` and `cluster`.
For NumPy 2.5.5 on Python 3.12, replace the NumPy pin in a copy of the
constraints and install in a fresh environment.

```bash
numpy_constraints=$(mktemp)
sed 's/^numpy==.*/numpy==2.5.5/' constraints-cfizz.txt > "$numpy_constraints"
python -m pip install -c "$numpy_constraints" .
rm "$numpy_constraints"
```

Build isolation selects NumPy 2 headers in both cases. Rebuild any older 0.8.0
wheel compiled against NumPy 1.x before switching to NumPy 2. Other supported
Python versions require separate validation with the versions permitted by
[requirements.txt](requirements.txt). For reproducible use, check out the
desired cooltools commit before building.

For offline installation, build the wheelhouse on a connected machine with
the same Python version and platform as the target.

```bash
python -m pip wheel -c constraints-cfizz.txt --wheel-dir wheelhouse .
```

Copy `wheelhouse` to the target and install from it in a fresh environment.

```bash
python -m pip install --no-index --find-links wheelhouse 'cooltools==0.8.0'
python -m pip check
```

When replacing an older 0.8.0 build in an environment with the required
dependencies, reinstall the specific new wheel. pip may skip a wheel with the
same version. Confirm that the CLI lists `--seed`.

```bash
python -m pip install --force-reinstall --no-deps wheelhouse/cooltools-0.8.0-*.whl
python -m pip check
cooltools eigs-trans --help
```

For `--bigwig` output from `eigs-cis`, `eigs-trans`, `insulation`, `coverage`
or `virtual4c`, install the optional writer with
`python -m pip install "pyBigWig>=0.3.24"`. Without it these commands use
UCSC's `bedGraphToBigWig` executable on your PATH. Missing signal is left
uncovered in the output track.

To reproduce trans compartment estimates in the same environment, set a seed.

```bash
cooltools eigs-trans sample.cool --seed 42 -o sample
```

The CLI also accepts `--random-state 42`. In Python, use
`cooltools.eigs_trans(clr, random_state=42)`. The seed controls both rounds
of cis contact imputation and the iterative solver. Omitting it preserves the
previous behavior. Use a phasing track to orient eigenvectors for A/B labels.

To test an installed build, run from outside the checkout (replace `/path/to`
with the clone's absolute parent directory):

```bash
python -m pip install pytest
cd /tmp
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg \
python -m pytest -q -o addopts= --import-mode=importlib /path/to/cooltools/tests
```


## Documentation and Tutorials

The following links describe upstream cooltools. Derivative-specific changes
are documented in the local release notes linked above.
Upstream documentation: https://cooltools.readthedocs.io/en/latest/.

Cooltools offers a number of tutorials using the [Open2c code ecosystem](https://github.com/open2c/). For users who are new to Hi-C analysis, we recommend going through example notebooks in the following order:

- [Visualization](https://cooltools.readthedocs.io/en/latest/notebooks/viz.html): how to load and visualize Hi-C data stored in coolers.
- [Contacts vs Distance](https://cooltools.readthedocs.io/en/latest/notebooks/contacts_vs_distance.html):  how to calculate contact frequency as a function of genomic distance, the most prominent feature in Hi-C maps.
- [Compartments and Saddles](https://cooltools.readthedocs.io/en/latest/notebooks/compartments_and_saddles.html):  how to extract eigenvectors and create saddleplots reflecting A/B compartments.
- [Insulation and Boundaries](https://cooltools.readthedocs.io/en/latest/notebooks/insulation_and_boundaries.html):  how to extract insulation profiles and call boundaries using insulation profile minima.
- [Pileups and Average Patterns](https://cooltools.readthedocs.io/en/latest/notebooks/pileup_CTCF.html): how to create avearge maps around genomic features like CTCF.

For users interested in running analyses from the commmand line:
- [Command line interface](https://cooltools.readthedocs.io/en/latest/notebooks/command_line_interface.html): how to use the cooltools CLI.

Note that these notebooks currently focus on mammalian interphase Hi-C analysis, but are readily extendible to other organisms and cellular contexts. To clone notebooks for interactive analysis, visit https://github.com/open2c/open2c_examples. Docs for cooltools are built directly from these notebooks.

## Contributing
Cooltools welcomes contributions. The guiding principles for tools are that they are (i) as simple as possible, (ii) as interpretable as possible, (iii) should not involve visualization. The following applies for contributing new functionality to cooltools.

New functionality should:
- clearly define the problem 
- discuss alternative solutions
- provide a separate example (provided as a gist/notebook/etc) explaining its use cases on multiple datasets.
- be compatible with the latest versions of cooler and cooltools (e.g. should be able to be run on any cooler generated by the latest version of cooler)

New functionality should either:
- generalize or extend existing tool without impairing user experience, and be submitted as PR to the relevant tool
- or extract a distinct feature of genome organization, and be submitted as pull request to the sandbox

Vignettes, using existing tools in new ways, should be submitted as pull requests to open2c_vignettes as a distinct jupyter notebook, rather than to cooltools sandbox. The bar for contributions to this repository is minimal. We recommend each vignette to include package version information, and raise an error for other versions. If it makes sense, the example data available for download using cooltools can be used to allow an easy way to try out the analysis. Otherwise, the source of data can be specified for others to obtain it.

Practical aspects for contributing can be found in the guide [here](https://github.com/open2c/cooltools/blob/master/CONTRIBUTING.md).

## Citing `cooltools`

Open2C*, Nezar Abdennur*, Sameer Abraham, Geoffrey Fudenberg*, Ilya M. Flyamer*, Aleksandra A. Galitsyna*, Anton Goloborodko*, Maxim Imakaev, Betul A. Oksuz, and Sergey V. Venev*. “Cooltools: Enabling High-Resolution Hi-C Analysis in Python.” bioRxiv, November 1, 2022. https://doi.org/10.1101/2022.10.31.514564.
