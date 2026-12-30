"""Check the local bioframe grouping fix with pandas warnings treated as errors."""

import argparse
from pathlib import Path
import warnings

import bioframe
import pandas as pd
from pandas.testing import assert_frame_equal


def test_single_key(chroms):
    intervals = pd.DataFrame({"chrom": chroms, "start": [0, 3, 1], "end": [4, 5, 2]})
    merged = pd.DataFrame({
        "chrom": chroms.iloc[[0, 2]].reset_index(drop=True),
        "start": [0, 1],
        "end": [5, 2],
        "n_intervals": [2, 1],
    })
    clustered = intervals.assign(
        cluster=[0, 0, 1], cluster_start=[0, 0, 1], cluster_end=[5, 5, 2]
    )
    for columns in (None, []):
        assert_frame_equal(bioframe.merge(intervals, on=columns), merged)
        assert_frame_equal(bioframe.cluster(intervals, on=columns), clustered)


def test_multiple_keys():
    intervals = pd.DataFrame({
        "seq": ["chr1", "chr1", "chr1"],
        "left": [0, 3, 1],
        "right": [4, 5, 2],
        "strand": ["+", "+", "-"],
    })
    args = {"cols": ("seq", "left", "right"), "on": ["strand"]}
    merged = pd.DataFrame({
        "seq": ["chr1", "chr1"], "left": [0, 1], "right": [5, 2],
        "strand": ["+", "-"], "n_intervals": [2, 1],
    })
    clustered = intervals.assign(
        cluster=[0, 0, 1], cluster_start=[0, 0, 1], cluster_end=[5, 5, 2]
    )
    assert_frame_equal(bioframe.merge(intervals, **args), merged)
    assert_frame_equal(bioframe.cluster(intervals, **args), clustered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, help="Require bioframe imports to come from this prefix")
    args = parser.parse_args()
    module = Path(bioframe.__file__).resolve()
    if args.prefix and not module.is_relative_to(args.prefix.resolve()):
        raise AssertionError(f"Imported {module}, expected a path in {args.prefix}")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        test_single_key(pd.Series(["chr1", "chr1", "chr2"], dtype="string"))
        test_single_key(pd.Series([1, 1, 2], dtype="object"))
        test_single_key(pd.Series(pd.Categorical([1, 1, 2], categories=[1, 2, 3])))
        test_multiple_keys()

    assert bioframe.__version__ == "0.8.0+cfizz.1", bioframe.__version__
    print(f"Grouping checks passed with pandas {pd.__version__}, bioframe {bioframe.__version__} ({module})")


if __name__ == "__main__":
    main()
