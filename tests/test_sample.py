import os.path as op
import cooler

import cooltools
import cooltools.api
from numpy import testing


def test_sample(request, tmp_path):
    # perform test:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))
    # This historical fixture has 8,489 descending pixel keys within rows.
    # cooler 0.12 validates ordering on write; canonicalize the test input
    # instead of disabling validation or changing the sampling algorithm.
    canonical = str(tmp_path / "canonical.cool")
    cooler.create_cooler(canonical, clr.bins()[:],
                         clr.pixels()[:].sort_values(["bin1_id", "bin2_id"]),
                         ordered=True)
    clr = cooler.Cooler(canonical)

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool"),
        frac=0.2,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool")
    )
    # Test that deviation from expected total is very small
    testing.assert_allclose(clr_result.info["sum"], clr.info["sum"] / 5, rtol=1e-3)

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool"),
        count=20000000,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool")
    )
    # Test that deviation from expected total is very small
    testing.assert_allclose(clr_result.info["sum"], 20000000, rtol=1e-2)


def test_sample_exact(request):
    # Exact sampling is very slow! So commented out
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.10000kb.cool"))

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool"),
        frac=0.2,
        exact=True,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool")
    )
    # Test that result matches expectation exactly
    testing.assert_equal(clr_result.info["sum"], round(clr.info["sum"] * 0.2))

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool"),
        count=2000000,
        exact=True,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool")
    )
    # Test that result matches expectation exactly
    testing.assert_equal(clr_result.info["sum"], 2000000)
