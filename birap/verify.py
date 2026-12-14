"""Verify seed scores from local evaluation files against the published aggregate rows."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .run import scores


def verify(folder, task, split):
    with Path(__file__).with_name("reference.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == task and r["split"] == split]
    if len(rows) != 3:
        raise ValueError("Expected a historical or later feeding evaluation, or a MOSEI test run")
    values = []
    common = None
    for row in rows:
        with np.load(folder / ("seed_" + row["seed"] + ".npz"), allow_pickle=False) as d:
            n = int(row["samples"])
            keys = [d[k] for k in ("ids", "groups", "y")]
            if any(len(k) != n for k in keys) or len(np.unique(keys[0])) != n:
                raise ValueError("Missing or duplicate samples")
            if common is not None:
                for expected, actual in zip(common, keys):
                    np.testing.assert_array_equal(expected, actual)
            common = keys
            pred = (d["self"] + d["cross"]) * 0.5
            np.testing.assert_array_equal(pred, d["prediction"])
            value = scores(task, d["y"], pred)[row["metric"]]
            np.testing.assert_allclose(value, float(row["value"]), rtol=0, atol=1e-6)
            values.append(value)
    print(task, split, row["metric"], "mean", np.mean(values), "sample SD", np.std(values, ddof=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("feeding", "mosei"))
    p.add_argument("split", choices=("test", "later"))
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    verify(args.folder, args.task, args.split)
