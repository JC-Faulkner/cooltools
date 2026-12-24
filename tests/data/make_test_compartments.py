"""Rebuild the synthetic compartment Cooler in the current directory."""

import cooler
import numpy as np
import pandas as pd


def main():
    bins = cooler.binnify(pd.Series({"chr1": 1000, "chr2": 2000, "chr3": 3000}), 10)
    bins["weight"] = 1.0
    starts = bins["start"].to_numpy()
    chroms = bins["chrom"].to_numpy()
    signal = np.sqrt(0.5) * np.sin(starts * 2 * np.pi / 500)

    i, j = np.triu_indices(len(bins))
    distance = np.abs(starts[i] - starts[j])
    baseline = np.where(chroms[i] == chroms[j], 1e8 * (distance + 10.0) ** -2, 1e5)
    # The original bedGraph fixture truncated counts before loading them as floats.
    counts = (baseline * (1 + signal[i] * signal[j])).astype(np.int64)
    pixels = pd.DataFrame({"bin1_id": i, "bin2_id": j, "count": counts})

    path = "sin_eigs_mat.cool"
    cooler.create_cooler(path, bins, pixels, ordered=True, dtypes={"count": np.float64})
    with cooler.Cooler(path).open("r+") as f:
        f["bins/weight"].attrs["ignore_diags"] = 2


if __name__ == "__main__":
    main()
