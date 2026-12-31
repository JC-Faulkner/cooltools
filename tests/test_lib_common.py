import os.path as op
import subprocess
import sys
from textwrap import dedent

import pandas as pd
import cooler
import cooltools
import pytest

# TODO: tests for
# assign_supports, or assign_regions, or deprecate & remove both
# assign_regions_to_bins
# make_cooler_view
# view_from_track


def test_align_track_with_cooler(request, tmpdir):

    clr_file = op.join(request.fspath.dirname, "data/sin_eigs_mat.cool")
    clr = cooler.Cooler(clr_file)
    sparse_track_warning = "less than 50% of valid bins have been assigned a value"

    # valid track with three entries that can all be aligned
    track = pd.DataFrame(
        [
            ["chr1", 990, 995, 22],
            ["chr2", 20, 30, -1],
            ["chr3", 0, 10, 0.1],
        ],
        columns=["chrom", "start", "end", "value"],
    )
    with pytest.warns(UserWarning, match=sparse_track_warning):
        aligned = cooltools.lib.align_track_with_cooler(track, clr)
    assert aligned["value"].notna().sum() == 3

    # not a track, is not sorted
    track = pd.DataFrame(
        [["chr3", 0, 10, 0.1], ["chr2", 20, 30, -1], ["chr2", 0, 10, 21]],
        columns=["chrom", "start", "end", "value"],
    )
    with pytest.raises(ValueError):
        cooltools.lib.align_track_with_cooler(track, clr)

    # not a track, is overlapping
    track = pd.DataFrame(
        [
            ["chr1", 990, 1000, 22],
            ["chr2", 5, 15, 0.1],
            ["chr2", 10, 20, -1],
        ],
        columns=["chrom", "start", "end", "value"],
    )
    with pytest.raises(ValueError, match="invalid input track"):
        cooltools.lib.align_track_with_cooler(track, clr)

    # bin size mismatch
    track = pd.DataFrame(
        [["chr1", 990, 995, 22], ["chr2", 20, 25, -1], ["chr3", 0, 5, 0.1]],
        columns=["chrom", "start", "end", "value"],
    )
    with pytest.raises(ValueError):
        cooltools.lib.align_track_with_cooler(track, clr)

    # clr_weight_name mismatch
    track = pd.DataFrame(
        [
            ["chr1", 990, 995, 22],
            ["chr2", 20, 30, -1],
            ["chr3", 0, 10, 0.1],
        ],
        columns=["chrom", "start", "end", "value"],
    )
    with pytest.raises(ValueError):
        cooltools.lib.align_track_with_cooler(
            track, clr, clr_weight_name="invalid_weight_name"
        )

    # regions with no assigned values
    track = pd.DataFrame(
        [["chr1", 0, 10, 0.1], ["chr1", 20, 30, -1], ["chr1", 990, 995, 22]],
        columns=["chrom", "start", "end", "value"],
    )
    with pytest.warns(UserWarning, match=sparse_track_warning), pytest.raises(ValueError):
        cooltools.lib.align_track_with_cooler(track, clr)

    # using a restricted view only considers chr1, avoids valueError from no assigned values
    view_df = cooltools.lib.make_cooler_view(clr)
    with pytest.warns(UserWarning, match=sparse_track_warning):
        aligned = cooltools.lib.align_track_with_cooler(track, clr, view_df=view_df[:1])
    assert aligned["value"].notna().sum() == 3

    # testing mask_bad_bins option
    clr_file = op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool")
    clr = cooler.Cooler(clr_file)
    view_df = cooltools.lib.make_cooler_view(clr)[:1]

    track = pd.DataFrame(
        [["chr1", 0, 1000000, 1], ["chr1", 3000000, 4000000, 10]],
        columns=["chrom", "start", "end", "value"],
    )
    # without masking, both get assigned
    with pytest.warns(UserWarning, match=sparse_track_warning):
        aligned = cooltools.lib.align_track_with_cooler(
            track, clr, view_df=view_df, mask_clr_bad_bins=False
        )
    assert aligned["value"].sum() == 11

    # with masking, only the second value from the track gets assigned
    with pytest.warns(UserWarning, match=sparse_track_warning):
        aligned = cooltools.lib.align_track_with_cooler(
            track, clr, view_df=view_df, mask_clr_bad_bins=True
        )
    assert aligned["value"].sum() == 10


def test_align_track_with_cooler_exact_partial_terminal_bin(tmp_path):
    bins = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 10], "end": [10, 13]})
    pixels = pd.DataFrame({"bin1_id": [0], "bin2_id": [1], "count": [1]})
    path = str(tmp_path / "partial.cool")
    cooler.create_cooler(path, bins, pixels)
    clr = cooler.Cooler(path)
    track = bins.iloc[[-1]].assign(GC=0.43)

    aligned = cooltools.lib.align_track_with_cooler(
        track, clr, clr_weight_name=None, check_bin_ends=True
    )
    pd.testing.assert_series_equal(aligned["value"], pd.Series([float("nan"), 0.43], name="value"))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux fork fallback")
def test_pool_after_fork_method_lookup(monkeypatch):
    import multiprocess
    from threading import Event, Thread
    from cooltools.lib.common import pool_decorator

    @pool_decorator
    def run(nproc=1, map_functor=map):
        return list(map_functor(abs, [-2, -1]))

    # A library querying the default method can set the process-wide context.
    monkeypatch.setattr(multiprocess, "get_start_method", lambda allow_none: "fork")
    stop = Event()
    thread = Thread(target=stop.wait)
    thread.start()
    try:
        with monkeypatch.context() as guard:
            def reject_fork(method):
                pytest.fail(f"unsafe multiprocessing context: {method}")

            guard.setattr(multiprocess, "get_context", reject_fork)
            assert run(2) == [2, 1]
    finally:
        stop.set()
        thread.join()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux fork fallback")
def test_pool_decorator_with_thread_and_no_main_file():
    script = dedent("""
        import os
        from threading import Event, Thread
        import multiprocess

        from cooltools.lib.common import pool_decorator

        @pool_decorator
        def run(nproc=1, map_functor=map):
            def worker(value):
                return value + 1, os.getpid()

            if nproc > 1:
                return list(map_functor(worker, range(5), chunksize=2))
            return list(map_functor(worker, range(5)))

        stop = Event()
        thread = Thread(target=stop.wait)
        thread.start()
        try:
            initial = multiprocess.get_start_method(allow_none=True)
            result = run(2)
            assert [value for value, _ in result] == list(range(1, 6))
            assert all(pid != os.getpid() for _, pid in result)
            assert all(not os.path.exists(f"/proc/{pid}") for _, pid in result)
            assert multiprocess.get_start_method(allow_none=True) == initial
            assert run(nproc=1) == [(value, os.getpid()) for value in range(1, 6)]
            assert run(2, lambda *args, **kwargs: ()) == []
        finally:
            stop.set()
            thread.join()
    """)
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("columns", [("region",), ("region1", "region2"), ("region1",)])
def test_assign_view_auto_preserves_input(columns):
    features = pd.DataFrame({"chrom": ["chr1"], "start": [1], "end": [3]})
    if "region1" in columns:
        features = pd.concat([features.add_suffix(s) for s in ("1", "2")], axis=1)
    for name in columns:
        features[name] = "original"
    original = features.copy()
    assigned = cooltools.lib.common.assign_view_auto(features, {"chr1": 10})
    pd.testing.assert_frame_equal(features, original)
    assert assigned.columns.is_unique
    assert assigned["region"].tolist() == ["chr1"]
