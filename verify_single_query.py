"""Replay Tables I, V and VI from anonymous recording/video statistics on CPU."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from verify_results import group_draws, macro

E = Path(__file__).resolve().parent / "evidence"
S = E / "global_guided_pool_v1"
SELF = E / "fullres_self_control_v1"
SEEDS = (25, 42, 3407)
METHODS = ("dense", "guided_pool", "fixed4", "self_read")
NAMES = ("BiRAP-Net", "Single query", "Bins", "Self")
CONTRASTS = ((0, 2), (3, 2), (0, 3), (1, 2), (0, 1))


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(actual, archived, atol=1e-8):
    np.testing.assert_allclose(actual, np.asarray(archived, dtype=float), atol=atol, rtol=0)


def audit():
    report = json.loads((S / "audit.json").read_text())
    for name, expected in report["evidence_hashes"].items():
        if hashlib.sha256((S / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    records = report["checkpoints"]
    assert len(records) == len({r["sha256"] for r in records}) == 18
    for task in ("feeding", "mosei"):
        data = [r for r in records if r["task"] == task]
        assert {(r["seed"], r["method"]) for r in data} == {
            (seed, m) for seed in SEEDS for m in METHODS[:3]}
        assert len({r["schema_sha256"] for r in data}) == 1
        single = [r["epoch"] for r in data if r["method"] == "guided_pool"]
        print(task, "single-query selected epochs", single)
    return report


def show_scores(values, digits):
    for method, row in zip(NAMES, values):
        scores = "  ".join(f"{v:.{digits}f}" for v in row)
        print(f"  {method:13s} {scores}    mean {row.mean():.{digits}f}  SD {row.std(ddof=1):.{digits}f}")


def contrast(i, j, diffs, boot, row, digits, display=True):
    ci = np.percentile(boot, [2.5, 97.5])
    compare([diffs.mean(), *ci], [row[k] for k in ("delta", "lo", "hi")])
    if display:
        seeds = " ".join(f"{v:+.{digits}f}" for v in diffs)
        print(f"  {NAMES[i]} - {NAMES[j]}    {seeds}    "
              f"{diffs.mean():+.{digits}f} [{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]")


def feeding(report):
    by_seed = {(r["cohort"], r["method"], int(r["seed"])): r
               for path in (SELF, S) for r in rows(path / "by_seed.csv")}
    summary = {(r["cohort"], r["method"]): r
               for path in (SELF, S) for r in rows(path / "summary.csv")}
    paired = {(r["cohort"], r["lhs"], r["rhs"]): r
              for path in (SELF, S) for r in rows(path / "paired.csv")
              if r["metric"] == "macro_f1"}
    flips = {(r["cohort"], r["lhs"], r["rhs"], int(r["seed"])): r
             for r in rows(S / "flips.csv")}
    with np.load(S / "feeding_groups.npz", allow_pickle=False) as z:
        dates = z["dates"]
        np.testing.assert_array_equal(np.unique(dates, return_counts=True)[1], [9, 10, 9])
        datasets = {side: z[side] for side in ("val", "test", "later")}
    for side, groups in datasets.items():
        assert groups.shape == (28 if side == "later" else 8, 3, 3, 4, 4)
        assert (groups >= 0).all() and groups[:, 0, 0].sum() == report["matched_rows"][side]
        if side != "val":
            with np.load(E / f"feeding_{side}_groups.npz", allow_pickle=False) as old:
                np.testing.assert_array_equal(groups[:, [0, 2]], old["cm"][:, [0, 2]])
                if side == "later":
                    np.testing.assert_array_equal(dates, [x.split("__")[0] for x in old["groups"]])
                groups = np.concatenate([groups, old["cm"][:, 1:2]], axis=1)
        # Confusion row totals must agree for every method and seed.
        totals = groups.sum(-1)
        assert np.all(totals == totals[:, :1, :1])
        scopes = [side] + (list(np.unique(dates)) if side == "later" else [])
        for cohort in scopes:
            cm = groups if cohort == side else groups[dates == cohort]
            full = cm.sum(0)
            n = full[0, 0].sum()
            values = macro(full)
            print(f"\nFeeding {cohort}   {n} clips / {len(cm)} recordings   Macro-F1 (%)")
            show_scores(values, 2)
            for method, scores in zip(METHODS, values):
                record = summary[cohort, method]
                compare([n, len(cm), scores.mean(), scores.std(ddof=1)],
                        [record[k] for k in ("clips", "groups", "macro_f1", "macro_f1_sd")])
                compare(scores, [by_seed[cohort, method, s]["macro_f1"] for s in SEEDS])
            # Same RNG, sorted stratum order and multinomial draws as analysis.py.
            draws = group_draws(dates if cohort == "later" else np.zeros(len(cm)))
            boot = macro(np.einsum("bg,gmsij->bmsij", draws, cm, optimize=True)).mean(-1)
            correct = np.trace(full, axis1=-2, axis2=-1)
            for i, j in CONTRASTS:
                if max(i, j) >= len(values):
                    continue
                key = cohort, METHODS[i], METHODS[j]
                diff = values[i] - values[j]
                contrast(i, j, diff, boot[:, i] - boot[:, j], paired[key], 2)
                if 3 not in (i, j):
                    seed_rows = [flips[key + (s,)] for s in SEEDS]
                    compare(diff, [r["macro_f1_delta"] for r in seed_rows])
                    for q, r in enumerate(seed_rows):
                        assert correct[i, q] - correct[j, q] == int(r["rescued"]) - int(r["harmed"])
                    for k in ("rescued", "harmed"):
                        assert sum(int(r[k]) for r in seed_rows) == int(paired[key][k])
            if cohort == "val":
                for r in report["checkpoints"]:
                    if r["task"] == "feeding":
                        compare(values[METHODS.index(r["method"]), SEEDS.index(r["seed"])],
                                100 * r["validation"])


def sentiment(report):
    by_seed = {(r["method"], int(r["seed"])): r
               for path in (SELF, S) for r in rows(path / "mosei/per_seed.csv")}
    summary = {r["method"]: r for path in (SELF, S) for r in rows(path / "mosei/summary.csv")}
    paired = {(r["lhs"], r["rhs"], r["metric"]): r
              for path in (SELF, S) for r in rows(path / "mosei/paired.csv")}
    with np.load(S / "mosei_groups.npz", allow_pickle=False) as z:
        count, nonzero = z["count"], z["nonzero_count"]
        errors, hits = z["absolute_error"], z["polarity_correct"]
    assert errors.shape == hits.shape == (4, 3, 675)
    assert np.isfinite(errors).all() and (errors >= 0).all()
    assert (count > 0).all() and count.sum() == report["matched_rows"]["mosei"]
    assert (hits >= 0).all() and (hits <= nonzero).all() and (nonzero <= count).all()
    with np.load(E / "mosei_group_index.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(count, np.bincount(old["group_index"]))
    draws = group_draws(np.zeros(len(count)))
    print(f"\nMOSEI test   {count.sum()} utterances / {len(count)} source videos   MAE")
    for metric, sums, sizes, scale in (("mae", errors, count, 1), ("acc2_nonzero", hits, nonzero, 100)):
        values = sums.sum(-1) / sizes.sum()
        if metric == "mae":
            show_scores(values, 4)
        for method, scores in zip(METHODS, values):
            # Archived single-model MAE used float32, paired losses used float64.
            compare(scores, [by_seed[method, s][metric] for s in SEEDS], atol=2e-7)
            compare([scores.mean(), scores.std(ddof=1)],
                    [summary[method][metric], summary[method][metric + "_sd"]], atol=2e-7)
        denominators = draws @ sizes
        for i, j in CONTRASTS:
            row = paired[METHODS[i], METHODS[j], metric]
            totals = scale * (sums[i] - sums[j]).mean(0)
            diffs = scale * (values[i] - values[j])
            compare(diffs, [row[f"seed_{s}"] for s in SEEDS])
            contrast(i, j, diffs, (draws @ totals) / denominators, row, 4, metric == "mae")


def costs():
    print("\nCost from archived traces and timing blocks")
    for task in ("feeding", "mosei"):
        data = json.loads((S / f"{task}_cost.json").read_text())
        assert data["batch"] == 128 and data["precision"] == "fp32"
        if task == "feeding":
            a, b, d = 16, 20, 128
            common = (a*256 + b*768)*d + 256*128 + 128*4
            params = 299396
        else:
            a, b, d = 50, 50, 64
            common = (a*300 + b*74)*d + 128*64 + 64 + 2*64
            params = 66543
        expected = (common + 4*(a+b)*d*d + 4*a*b*d,
                    common + (2*(a+b)+4)*d*d + 2*(a+b)*d)
        for i, macs in enumerate(expected):
            entry = data[METHODS[i]]
            assert entry["parameter_count"] == params
            assert macs == entry["actual_macs_per_sample"]
            assert sum(entry["trace_batch_macs"].values()) == macs * data["batch"]
            assert len(entry["ms_per_batch"]) == 12
            ms = median(entry["ms_per_batch"])
            compare(ms, entry["median_ms"])
            print(f"  {task} {NAMES[i]}   {params} parameters   {macs} MACs   {ms:.3f} ms/batch")


def run():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    print("\nSeeds 25, 42, 3407 in order. Each contrast is first minus second with a pointwise 95% CI.")
    report = audit()
    feeding(report)
    sentiment(report)
    costs()
    print("All single-query checks passed.")


if __name__ == "__main__":
    run()
