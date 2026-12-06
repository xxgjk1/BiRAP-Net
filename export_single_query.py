"""Optional archive-side audit. Read locked files, never execute a neural model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

SEEDS = (25, 42, 3407)
METHODS = ("dense", "guided_pool", "fixed4")
RUN = "global_guided_pool_v1"
EVIDENCE = Path(__file__).resolve().parent / "evidence"
DEST = EVIDENCE / RUN
BASE = "feeding_implicit_temporal_full_v1"
LOCKED = "feeding_implicit_temporal_locked_eval_v1"
SENT = "mosei_implicit_transfer_v1"
REFERENCE = "fullres_self_control_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def read_checkpoint(path, expected, task, seed, method, records):
    assert sha(path) == expected
    state = torch.load(path, map_location="cpu", weights_only=True)
    with (path.parent / "history.csv").open() as f:
        hist = list(csv.DictReader(f))
    if task == "feeding":
        best = max(hist, key=lambda r: float(r["macro_f1"]))
        assert len(hist) == 40
        value = float(best["macro_f1"])
        params = state["head"]
    else:
        best = min(hist, key=lambda r: float(r["val_mae"]))
        value = float(best["val_mae"])
        np.testing.assert_allclose(value, state["validation"]["mae"], atol=1e-9, rtol=0)
        params = state["model"]
    assert state["epoch"] == int(best["epoch"])
    shapes = sorted((key, list(v.shape), str(v.dtype)) for key, v in params.items())
    records.append(dict(task=task, method=method, seed=seed, sha256=expected,
                        epoch=int(best["epoch"]), validation=value,
                        last_epoch=int(hist[-1]["epoch"]),
                        schema_sha256=hashlib.sha256(json.dumps(shapes).encode()).hexdigest()))
    return state


def verify_locks(root, records):
    run = root / RUN
    old = root / LOCKED
    guided = read(run / "selection_lock.json")
    previous = read(old / "selection_lock.json")
    protocol = read(run / "training_protocol.json")
    assert sha(run / "training_protocol.json") == guided["training"]
    assert sha(old / "selection_lock.json") == protocol["prior_lock"]
    assert sha(run / "control.py") == protocol["model"]
    assert sha(run / "fit.py") == protocol["fit"]
    assert sha(root / BASE / "compare.py") == protocol["training_loop"]
    assert protocol["cache"] == read(root / REFERENCE / "training_protocol.json")["cache"]
    for file in (BASE + "/model.py", SENT + "/source/model.py"):
        assert sha(root / file) == sha(EVIDENCE / file)
    slock = read(run / "mosei/selection_lock.json")
    assert sha(run / "mosei_control.py") == slock["driver"]
    assert sha(root / SENT / "source/training.py") == slock["training_loop"]
    assert sha(root / SENT / "source/model.py") == slock["model_source"]
    assert sha(run / "PROTOCOL.md") == protocol["protocol"] == slock["protocol"]
    prior = read(root / SENT / "selection_lock.json")
    validation = []
    for method in METHODS:
        predictions = []
        for seed in SEEDS:
            single = method == "guided_pool"
            items = guided["weights"] if single else previous["weights"]
            entry, = [r for r in items if r["seed"] == seed and r.get("method", method) == method]
            path = root / (RUN if single else BASE) / f"seed_{seed}" / method / "best.pt"
            ck = read_checkpoint(path, entry["sha256"], "feeding", seed, method, records)
            assert ck["epoch"] == entry["epoch"]
            assert records[-1]["validation"] == entry["val_macro_f1"]
            logits = ck["logits"].numpy()
            assert logits.shape == (1445, 4) and np.isfinite(logits).all()
            predictions.append(logits.argmax(-1))

            folder = {"dense": "public_benchmarks/MOSEI/temporal_null/runs/main_20261126",
                      "fixed4": SENT + "/fixed4", "guided_pool": RUN + "/mosei"}[method]
            kind = "guided_pool" if single else "temporal_plain"
            rel = f"{folder}/seed_{seed}/{kind}/best.pt"
            lock = slock["weights"] if single else prior
            expected, = [v for k, v in lock.items() if k.endswith("/" + rel)]
            if method == "dense":
                assert [v for k, v in slock["weights"].items() if k.endswith("/" + rel)] == [expected]
            read_checkpoint(root / rel, expected, "mosei", seed, method, records)
        validation.append(predictions)
    for task in ("feeding", "mosei"):
        assert len({r["schema_sha256"] for r in records if r["task"] == task}) == 1
    return previous, np.asarray(validation)


def feeding(root, lock, val_predictions):
    manifest = root / "quick_av_screen_20260922/split_manifest.json"
    later = root / "feeding_crossdate_20261130_v1/cohort.json"
    assert sha(manifest) == lock["original_manifest_sha256"]
    assert sha(later) == lock["crossdate_manifest_sha256"]
    rows = read(manifest)["rows"]
    assert len(set(r["video"] for r in rows)) == len(rows)
    valid = [r for r in rows if r["split"] == "val"]
    test = [dict(r, id=r["video"]) for r in rows if r["split"] == "test"]
    decisions = arrays(EVIDENCE / BASE / "decisions.npz")
    for key, field in (("indices", "index"), ("group", "group"), ("y", "label")):
        np.testing.assert_array_equal(decisions[key], [r[field] for r in valid])
    for s, seed in enumerate(SEEDS):
        for i in (0, 2):
            np.testing.assert_array_equal(val_predictions[i, s], decisions[f"{seed}_{METHODS[i]}"])
    cache_ids = []
    for file in sorted((root / BASE / "cache").glob("val_*.pt")):
        assert sha(file) == read(root / RUN / "training_protocol.json")["cache"][file.name]
        cache_ids.extend(torch.load(file, map_location="cpu", weights_only=True)["indices"])
    np.testing.assert_array_equal(cache_ids, decisions["indices"])
    later_rows = read(later)
    assert set(r["group"] for r in later_rows).isdisjoint(r["group"] for r in rows)
    exported = {}
    for side, data in (("val", valid), ("test", test), ("later", later_rows)):
        groups = np.array([r["group"] for r in data])
        names = np.unique(groups)
        if side != "val":
            assert len({r["id"] for r in data}) == len(data)
            old_grouped = arrays(EVIDENCE / f"feeding_{side}_groups.npz")
            np.testing.assert_array_equal(old_grouped["groups"], [g.replace("/", "__") for g in names])
        grouped = []
        for gi, name in enumerate(names):
            ix = np.flatnonzero(groups == name)
            y = np.array([data[i]["label"] for i in ix])
            if side == "val":
                preds = val_predictions[:, :, ix]
            else:
                file = name.replace("/", "__") + ".npz"
                new = arrays(root / RUN / side / file)
                old = arrays(root / LOCKED / side / file)
                ids = [data[i]["id"] for i in ix]
                for source, folder in ((new, RUN), (old, LOCKED)):
                    assert source["lock"].item() == sha(root / folder / "selection_lock.json")
                    np.testing.assert_array_equal(source["ids"], ids)
                    np.testing.assert_array_equal(source["y"], y)
                for seed in SEEDS:
                    key = f"dense_{seed}"
                    np.testing.assert_array_equal(new[key].argmax(1), old[key].argmax(1))
                logits = np.array([[source[f"{m}_{s}"] for s in SEEDS]
                                   for m, source in zip(METHODS, (new, new, old))])
                assert logits.shape == (3, 3, len(y), 4) and np.isfinite(logits).all()
                preds = logits.argmax(-1)
            cm = np.array([[np.bincount(4*y + p, minlength=16).reshape(4, 4)
                            for p in seed_rows] for seed_rows in preds])
            if side != "val":
                np.testing.assert_array_equal(cm[[0, 2]], old_grouped["cm"][gi, [0, 2]])
            grouped.append(cm)
        exported[side] = np.array(grouped)
        if side == "later":
            exported["dates"] = np.array([g.split("/")[0] for g in names])
    return exported


def sentiment(root):
    errors, correct = [], []
    for seed in SEEDS:
        file = f"predictions_{seed}.npz"
        new = arrays(root / RUN / "mosei" / file)
        old = arrays(root / SENT / file)
        matched = arrays(root / REFERENCE / "mosei" / file)
        if seed == SEEDS[0]:
            first = new
            y = first["labels"]
            example = read(EVIDENCE / "figure3_sample.json")
            row = example["test_index_zero_based"]
            assert example["seed"] == seed
            np.testing.assert_allclose(
                [y[row], new["dense"][row], new["fixed4"][row]],
                [example["target"], example["predictions"]["Position Cross"],
                 example["predictions"]["Fixed-4 Cross"]], rtol=0, atol=2e-6)
            assert len(np.unique(first["ids"])) == len(y) == 4643
            names, group = np.unique(first["groups"], return_inverse=True)
            assert len(names) == 675
            np.testing.assert_array_equal(group, arrays(EVIDENCE / "mosei_group_index.npz")["group_index"])
        for source in (first, old, matched):
            for field in ("labels", "ids", "groups"):
                np.testing.assert_array_equal(new[field], source[field])
        np.testing.assert_array_equal(new["fixed4"], old["fixed4"])
        np.testing.assert_array_equal(new["fixed4"], matched["fixed4"])
        for ref in (old["dense_local"], matched["dense"]):
            np.testing.assert_allclose(new["dense"], ref, atol=2e-6, rtol=1e-5)
        preds = np.stack([new[k] for k in METHODS] + [matched["self_read"]])
        assert np.isfinite(preds).all()
        errors.append(np.abs(preds.astype(float) - y))
        correct.append((preds > 0) == (y > 0))
    errors = np.asarray(errors).transpose(1, 0, 2)
    correct = np.asarray(correct).transpose(1, 0, 2)
    prior = arrays(EVIDENCE / "mosei_paired_errors.npz")
    for i, name in ((2, "Bins"), (3, "Self")):
        np.testing.assert_allclose((errors[0]-errors[i]).mean(0), prior[name], atol=2e-6, rtol=0)

    def totals(values, mask):
        return np.array([[np.bincount(group[mask], weights=row[mask], minlength=len(names))
                          for row in methods] for methods in values])
    return dict(count=np.bincount(group), absolute_error=totals(errors, np.ones(len(y), bool)),
                nonzero_count=np.bincount(group[y != 0], minlength=len(names)),
                polarity_correct=totals(correct, y != 0).astype(np.int64))


def main(root):
    records = []
    lock, val = verify_locks(root, records)
    feed = feeding(root, lock, val)
    speech = sentiment(root)
    DEST.mkdir(exist_ok=True)
    (DEST / "mosei").mkdir(exist_ok=True)
    files = ("PROTOCOL.md", "by_seed.csv", "summary.csv", "paired.csv", "flips.csv",
             "feeding_cost.json", "mosei_cost.json", "mosei/per_seed.csv",
             "mosei/summary.csv", "mosei/paired.csv")
    for name in files:
        shutil.copyfile(root / RUN / name, DEST / name)
    np.savez_compressed(DEST / "feeding_groups.npz", **feed)
    np.savez_compressed(DEST / "mosei_groups.npz", **speech)
    report = dict(checkpoints=records,
                  matched_rows={"val":1445, "test":1358, "later":4175, "mosei":4643},
                  source_hashes={f:sha(root / RUN / f) for f in
                                 ("analysis.py","mosei_stats.py","benchmark.py","fit.py","control.py","mosei_control.py")},
                  evidence_hashes={f:sha(DEST / f) for f in files+("feeding_groups.npz","mosei_groups.npz")})
    (DEST / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Verified 18 selected checkpoints and aligned private archives. Group statistics exported.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    main(parser.parse_args().archive_root)
