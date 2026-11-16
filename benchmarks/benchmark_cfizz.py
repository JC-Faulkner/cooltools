"""Reproducible synthetic benchmarks; run each case in a fresh process.

Compare the installed official 0.7.1 with the local wheel using the same Python,
dependencies and thread limits. Timings exclude data generation and JIT warmup.
Peak RSS is process-wide (including imports and warmup), in MiB on Linux.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import cooltools
import cooler
from cooltools.api.insulation import insul_diamond
from cooltools.api.snipping import _pileup
from cooltools.api.eigdecomp import cis_eig


class PixelQuery:
    def __init__(self, pixels, chunksize=25000):
        self.pixels, self.chunksize = pixels, chunksize

    def read_chunked(self):
        for start in range(0, len(self.pixels), self.chunksize):
            yield {k: v.to_numpy() for k, v in
                   self.pixels.iloc[start:start + self.chunksize].items()}


def insulation_job(n=2000, window=50):
    rng = np.random.default_rng(20261116)
    i, j = np.triu_indices(n)
    keep = (j - i < 2 * window) & (rng.random(len(i)) < 0.4)
    i, j = i[keep], j[keep]
    pixels = pd.DataFrame({"bin1_id": i, "bin2_id": j,
                           "count": rng.poisson(8, len(i))})
    weights = rng.uniform(0.02, 0.2, n)
    weights[::101] = np.nan
    bins = pd.DataFrame({"weight": weights})
    query = PixelQuery(pixels)
    return lambda: insul_diamond(query, bins, window), {
        "bins": n, "window_bins": window, "pixels": len(pixels), "chunksize": query.chunksize}


def pileup_job(n=6000, width=61):
    features = pd.DataFrame({"region": [f"region{i % 8}" for i in range(n)],
                             "start": np.arange(n), "end": np.arange(n) + width,
                             "lo": np.arange(n), "hi": np.arange(n) + width})

    def select(a, b):
        return np.arange(width * width, dtype=float).reshape(width, width)

    def snip(data, a, b, coords):
        return data + coords[0]

    return lambda: _pileup(features, select, snip), {
        "features": n, "snippet_width": width, "regions": 8,
        "scope": "stack extraction and assembly, excludes cooler I/O"}


def eigs_job(n=2400):
    rng = np.random.default_rng(20261116)
    A = rng.uniform(0.1, 1, (n, n))
    A += A.T
    phase = np.sin(np.arange(n) / 30)
    A += np.outer(phase, phase) * 0.08
    return lambda: cis_eig(A, clip_percentile=99.9, phasing_track=phase), {
        "bins": n, "eigenvectors": 3, "clip_percentile": 99.9}


def insulation_pipeline_job():
    path = Path(__file__).resolve().parents[1] / "tests/data/CN.mm9.1000kb.cool"
    clr = cooler.Cooler(str(path))

    def run():
        table = cooltools.insulation(clr, [10_000_000, 20_000_000],
                                     append_raw_scores=True, nproc=1)
        return table.select_dtypes(include=["number", "bool"]).to_numpy(dtype=float)

    return run, {"input": str(path), "bins": int(clr.info["nbins"]),
                 "windows_bp": [10_000_000, 20_000_000], "nproc": 1,
                 "scope": "HDF5 reads, insulation scores and boundary calls"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["insulation", "pileup", "compartment", "insulation_pipeline"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    factory, warmup_args = {
        "insulation": (insulation_job, (30, 3)),
        "pileup": (pileup_job, (24, 5)),
        "compartment": (eigs_job, (40,)),
        "insulation_pipeline": (insulation_pipeline_job, ()),
    }[args.case]
    warmup, _ = factory(*warmup_args)
    warmup()
    job, parameters = factory()
    elapsed = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        result = job()
        elapsed.append(time.perf_counter() - start)
        del result
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result = job()
    arrays = result if isinstance(result, tuple) else (result,)
    np.savez(args.output.with_suffix(".npz"), *arrays)
    report = {"case": args.case, "cooltools": cooltools.__version__,
              "cooler": cooler.__version__, "numpy": np.__version__,
              "pandas": pd.__version__, "parameters": parameters,
              "seconds": elapsed, "median_seconds": float(np.median(elapsed)),
              "peak_rss_mib": peak, "warmup_excluded": True}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
