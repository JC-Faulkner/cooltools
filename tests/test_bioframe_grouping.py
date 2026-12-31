import bioframe
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal


pytestmark = pytest.mark.filterwarnings("error")


def test_bioframe_version():
    assert bioframe.__version__ == "0.8.0+cfizz.1"


@pytest.mark.parametrize("on", [None, []], ids=["default", "empty"])
@pytest.mark.parametrize(
    "chroms",
    [
        pd.Series(["chr1", "chr1", "chr2"], dtype="string"),
        pd.Series([1, 1, 2], dtype="object"),
        pd.Series(pd.Categorical([1, 1, 2], categories=[1, 2, 3])),
    ],
    ids=["string", "integer_object", "categorical"],
)
def test_single_grouping_column(chroms, on):
    intervals = pd.DataFrame({"chrom": chroms, "start": [0, 3, 1], "end": [4, 5, 2]})
    merged = pd.DataFrame(
        {
            "chrom": chroms.iloc[[0, 2]].reset_index(drop=True),
            "start": [0, 1],
            "end": [5, 2],
            "n_intervals": [2, 1],
        }
    )
    clustered = intervals.assign(
        cluster=[0, 0, 1], cluster_start=[0, 0, 1], cluster_end=[5, 5, 2]
    )

    assert_frame_equal(bioframe.merge(intervals, on=on), merged)
    assert_frame_equal(bioframe.cluster(intervals, on=on), clustered)


def test_multiple_grouping_columns():
    intervals = pd.DataFrame(
        {
            "seq": ["chr1", "chr1", "chr1"],
            "left": [0, 3, 1],
            "right": [4, 5, 2],
            "strand": ["+", "+", "-"],
        }
    )
    merged = pd.DataFrame(
        {
            "seq": ["chr1", "chr1"],
            "left": [0, 1],
            "right": [5, 2],
            "strand": ["+", "-"],
            "n_intervals": [2, 1],
        }
    )
    clustered = intervals.assign(
        cluster=[0, 0, 1], cluster_start=[0, 0, 1], cluster_end=[5, 5, 2]
    )
    kwargs = {"cols": ("seq", "left", "right"), "on": ["strand"]}

    assert_frame_equal(bioframe.merge(intervals, **kwargs), merged)
    assert_frame_equal(bioframe.cluster(intervals, **kwargs), clustered)
