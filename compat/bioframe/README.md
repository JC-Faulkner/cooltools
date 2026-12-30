# Optional Bioframe wheel for cooltools

Bioframe 0.8.0 passes a list with one column name to pandas `groupby` in `merge` and `cluster`. Pandas 3 warns that the `.groups` keys for this call will change from scalars to tuples in pandas 4. This patch passes the chromosome column as a scalar when it is the only grouping column and wraps each returned scalar key into a one-element tuple inside Bioframe.

Run these commands in an environment with cooltools and its dependencies installed. Change to `compat/bioframe` and use Python 3.9 or later.

```sh
python -m pip download --only-binary=:all: --no-deps bioframe==0.8.0
python patch_bioframe_wheel.py bioframe-0.8.0-py3-none-any.whl
python -m pip install --no-deps ./bioframe-0.8.0+cfizz.1-py3-none-any.whl
python -W error check_grouping.py
```

The helper verifies the upstream wheel’s SHA-256 digest and writes the patched wheel to the current directory. To opt out, skip these steps. To restore the upstream wheel after installing the patch, run `python -m pip install --no-deps --force-reinstall ./bioframe-0.8.0-py3-none-any.whl`.

Bioframe is copyright © 2016 Open2C Developers and distributed under the MIT License. The helper retains the original license in the wheel. [Bioframe source](https://github.com/open2c/bioframe) · [Bioframe 0.8.0 on PyPI](https://pypi.org/project/bioframe/0.8.0/)
