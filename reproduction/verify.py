"""Check both feeding protocols from recording-level confusion counts. No model or media required."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = ("none", "weak", "medium", "strong")
SEEDS = (25, 42, 3407)
METHODS = ("BiRAP-Net", "ACAF-Net", "U-FFIA", "Pointwise", "Self", "Cross", "QK", "VR", "NoV")


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(name, cols):
    rows = read(name)
    data = {tuple(row[key] for key in cols.split()): row for row in rows}
    require(len(data) == len(rows), f"Duplicate entries in {name}")
    return data


def cohorts():
    counts = defaultdict(Counter)
    seen = set()
    for row in read("../feeding/split.csv") + read("later.csv"):
        group, label = row["group"], int(row["label"])
        key = group, row["phase"], int(row["clip_number"])
        require(0 <= label < 4 and row["phase"] == LABELS[label] and key not in seen, key)
        counts[row.get("split", "later")][group, label] += 1
        seen.add(key)
    groups = {s: sorted({g for g, _ in c}) for s, c in counts.items()}
    expected = {"train": (4301, 24), "val": (1445, 8), "test": (1358, 8), "later": (4175, 28)}
    require(set(counts) == set(expected), "Unexpected split")
    for s in expected:
        require((sum(counts[s].values()), len(groups[s])) == expected[s], s)
    require(len(set().union(*groups.values())) == 68, "Recording overlap")
    return counts, groups


def weights(groups, later):
    # Restart the generator for each split. All seeds and methods use the same draws.
    rng = np.random.default_rng(20261201)
    dates = np.array([g.split("/")[0] if later else "all" for g in groups])
    w = np.ones((5001, len(groups)), dtype=np.int64)
    for date in np.unique(dates):
        mask = dates == date
        n = mask.sum()
        w[1:, mask] = rng.multinomial(n, np.full(n, 1 / n), 5000)
    return w, dates


def metrics(c):
    n = c.sum(-1)
    p = c.sum(-2)
    correct = c.diagonal(axis1=-2, axis2=-1)
    f1 = 200 * correct / np.maximum(n + p, 1)
    return np.stack([100 * correct.sum(-1) / n.sum(-1), f1.mean(-1),
                     100 * correct[..., 0] / np.maximum(p[..., 0], 1),
                     100 * correct[..., 0] / np.maximum(n[..., 0], 1), f1[..., 0]], axis=-1)


def main():
    counts, groups = cohorts()
    counts_by_run = index("counts.csv", "encoder split method group seed")
    scores = index("scores.csv", "encoder split method seed")
    paired = index("paired.csv", "encoder split reference")
    ranks = index("ranking.csv", "encoder method seed date")
    cols = ("accuracy_pct", "macro_f1_pct", "inactive_precision_pct", "inactive_recall_pct", "inactive_f1_pct")
    for split in ("test", "later"):
        w, dates = weights(groups[split], split == "later")
        truth = [[counts[split][g, i] for i in range(4)] for g in groups[split]]
        for encoder in ("original", "disjoint"):
            print(encoder, split, "Macro-F1 (%), sample SD, full minus row [95% CI], pp")
            results, daily = {}, {}
            for method in METHODS:
                matrices = []
                expected = []
                for seed in map(str, SEEDS):
                    rows = [counts_by_run.pop((encoder, split, method, g, seed)) for g in groups[split]]
                    c = np.array([[int(row[f"n{i}{j}"]) for i in range(4) for j in range(4)]
                                  for row in rows]).reshape(-1, 4, 4)
                    require(np.all(c >= 0) and np.array_equal(c.sum(-1), truth), (encoder, split, method, seed))
                    matrices.append(c)
                    source = scores.pop((encoder, split, method, seed))
                    expected.append([float(source[k]) for k in cols])
                c = np.stack(matrices)
                data = metrics((w @ c.reshape(3, len(dates), 16)).reshape(3, -1, 4, 4))
                np.testing.assert_allclose(data[:, 0], expected, atol=1e-9, rtol=0)
                macro = results[method] = data[:, :, 1]
                daily[method] = np.stack([metrics(c[:, dates == d].sum(1)) for d in np.unique(dates)])
                delta = (results["BiRAP-Net"] - macro).mean(0)
                ci = np.quantile(delta[1:], [.025, .975])
                stat = ""
                if method != "BiRAP-Net":
                    row = paired.pop((encoder, split, method))
                    np.testing.assert_allclose([delta[0], *ci], [float(row[k]) for k in
                                               ("gap_pp", "low_pp", "high_pp")], atol=1e-9, rtol=0)
                    stat = f"{delta[0]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
                print(f"{method:11} {macro[:, 0].mean():.2f} +/- {macro[:, 0].std(ddof=1):.2f}  {stat}")
            if split == "later":
                for control in ("Pointwise", "QK", "VR", "NoV"):
                    gap = daily["BiRAP-Net"] - daily[control]
                    print(control, "positive / 9 (macro, inactive recall, inactive F1):",
                          (gap > 0).sum((0, 1))[[1, 3, 4]].tolist())
                pooled, dates_only = {}, {}
                for method in ("BiRAP-Net", "Pointwise", "NoV"):
                    values = []
                    for date in ["pooled", *np.unique(dates)]:
                        mask = dates != "" if date == "pooled" else dates == date
                        count = np.asarray(truth)[mask].sum(0)
                        rowset = []
                        for seed in map(str, SEEDS):
                            r = ranks.pop((encoder, method, seed, date))
                            require((int(r["clips"]), int(r["inactive"])) == (count.sum(), count[0]), r)
                            rowset.append([float(r[k]) for k in ("auroc", "ap")])
                        values.append(rowset)
                    v = np.asarray(values)
                    require(np.all((0 <= v) & (v <= 1)), "Invalid ranking metric")
                    pooled[method], dates_only[method] = v[0].mean(0), v[1:]
                    print(method, "pooled AUROC/AP", pooled[method].round(4).tolist(),
                          "positive / 9", (dates_only["BiRAP-Net"] > v[1:]).sum((0, 1)).tolist()
                          if method != "BiRAP-Net" else "reference")
    require(not any([counts_by_run, scores, paired, ranks]), "Unexpected result rows")
    history = read("encoder_validation.csv")
    best = max(history, key=lambda r: float(r["accuracy"]))
    require(len(history) == 30 and int(best["epoch"]) == 14, "Encoder selection mismatch")
    print("Verified split membership, pooled counts, seed scores and paired Macro-F1 intervals.")


if __name__ == "__main__":
    main()
