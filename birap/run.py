"""Train each reader on frozen features, or score a locked pair of readers."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import torch

from feeding.train import save, set_seed
from .data import feeding, mosei, recordings
from .model import Reader, BiRAPNet


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subset(data, index):
    return {k: t[index] for k, t in data.items()}


def scores(task, y, pred):
    if len(y) == 0 or len(y) != len(pred) or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    if task == "feeding":
        cls = pred.argmax(-1)
        return {"macro_f1": float(f1_score(y, cls, labels=range(4), average="macro",
                                            zero_division=0)),
                "accuracy": float((cls == y).mean())}
    nonzero = y != 0
    result = {"mae": float(np.abs(pred - y).mean())}
    if nonzero.any():
        result["acc2"] = float(((pred[nonzero] > 0) == (y[nonzero] > 0)).mean())
    return result


@torch.inference_mode()
def predict(model, data, batch_size, pair=False):
    model.eval()
    parts = []
    for start in range(0, len(data["y"]), batch_size):
        batch = subset(data, slice(start, start + batch_size))
        outputs = model(batch, return_branches=True) if pair else (model(batch),)
        parts.append([x.cpu() for x in outputs])
    if not parts:
        raise ValueError("Empty split")
    return [torch.cat(col).numpy() for col in zip(*parts)]


def fit(args, seed, branch, train, val):
    # Both branches start at the same seed and have separate optimizers and selection.
    set_seed(seed)
    net = Reader(args.task, branch, args.mode).to(args.device)
    path = run_path(args, seed) / branch
    path.mkdir(parents=True, exist_ok=False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed + 100)
    is_feed = args.task == "feeding"
    best = -np.inf if is_feed else np.inf
    stale = 0
    target = val["y"].cpu().numpy()
    with (path / "history.csv").open("w", newline="") as stream:
        for epoch in range(1 if is_feed else 0, args.epochs + 1):
            net.train()
            total = torch.zeros((), device=args.device)
            if epoch:
                gen = torch.Generator().manual_seed(seed * 100 + epoch) if is_feed else generator
                order = torch.randperm(len(train["y"]), generator=gen).to(args.device)
                for ix in order.split(args.batch):
                    opt.zero_grad(set_to_none=True)
                    loss = net.loss(subset(train, ix))
                    loss.backward()
                    if not is_feed:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
                    opt.step()
                    total += loss.detach() * len(ix)
            metrics = scores(args.task, target, predict(net, val, args.batch)[0])
            row = dict(epoch=epoch, loss=float(total) / len(train["y"]), **metrics)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            if epoch == int(is_feed):
                log = csv.DictWriter(stream, list(row))
                log.writeheader()
            log.writerow(row)
            stream.flush()
            value = metrics["macro_f1" if is_feed else "mae"]
            improved = value > best if is_feed else value < best - 1e-10
            if improved:
                best, selected, stale = value, epoch, 0
                save(path / "best.pt", dict(model=net.state_dict(), task=args.task,
                                           seed=seed, branch=branch, mode=args.mode, epoch=epoch))
            else:
                stale += 1
            print(seed, branch, row, flush=True)
            if not is_feed and stale >= 5:
                break
    return {"epoch": selected, "value": best, "sha256": sha(path / "best.pt")}


def run_path(args, seed):
    return args.runs / args.task / f"seed_{seed}" / args.mode / "full"


def train_all(args):
    if any(run_path(args, s).exists() for s in args.seeds):
        raise FileExistsError("Use a new runs directory for each experiment")
    if args.task == "feeding":
        parts = feeding(args.cache, ["train", "val"])
    else:
        parts = mosei(args.cache, ["train", "valid"])
    train, val = [{k: v.to(args.device) for k, v in d.items()} for d, _, _ in parts.values()]
    for s in args.seeds:
        details = {}
        for branch in ("self", "cross"):
            details[branch] = fit(args, s, branch, train, val)
        manifest = dict(task=args.task, seed=s, mode=args.mode, batch=args.batch,
                        epochs=args.epochs, lr=args.lr, readers=details)
        (run_path(args, s) / "selection.json").write_text(json.dumps(manifest, indent=2))


def test_all(args):
    if args.task == "mosei":
        if args.split == "later" or args.groups:
            raise ValueError("MOSEI expects --cache and --split test or valid")
        split = mosei(args.cache, [args.split])[args.split]
    elif args.groups:
        if args.split == "valid":
            raise ValueError("Use the indexed cache for validation")
        split = recordings(args.groups, args.split)
    else:
        if args.split == "later":
            raise ValueError("Provide --groups for later dates")
        split = feeding(args.cache, ["val" if args.split == "valid" else "test"])
        split = next(iter(split.values()))
    data, ids, groups = split
    target = data["y"].numpy()
    data = {k: v.to(args.device) for k, v in data.items()}
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in args.seeds:
        folder = run_path(args, seed)
        digests = {k: sha(folder / k / "best.pt") for k in ("self", "cross")}
        manifest = folder / "selection.json"
        if manifest.exists():
            selection = json.loads(manifest.read_text())["readers"]
            if any(digests[k] != selection[k]["sha256"] for k in digests):
                raise ValueError("Checkpoint digest mismatch")
        model = BiRAPNet.from_run(args.runs, args.task, seed, args.mode).to(args.device)
        mean, own, other = predict(model, data, args.batch, pair=True)
        np.savez_compressed(dest / f"seed_{seed}.npz", ids=np.asarray(ids, dtype=str),
                            groups=np.asarray(groups, dtype=str), y=target,
                            prediction=mean, self=own, cross=other)
        for name, pred in (("self", own), ("cross", other), ("equal", mean)):
            metric = scores(args.task, target, pred)
            rows.append(dict(seed=seed, reader=name, n=len(target), **metric))
            if args.task == "feeding":
                matrix = confusion_matrix(target, pred.argmax(1), labels=range(4))
                np.savetxt(dest / f"{name}_{seed}_confusion.csv", matrix, fmt="%d", delimiter=",")
        (dest / f"seed_{seed}.json").write_text(json.dumps(digests, indent=2))
    with (dest / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(task=args.task, split=args.split, mode=args.mode, seeds=args.seeds)
    for key in metric:
        values = [r[key] for r in rows if r["reader"] == "equal"]
        summary[key] = dict(mean=statistics.mean(values),
                            sample_sd=statistics.stdev(values) if len(values) > 1 else None)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (dest / "summary.json").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("task", choices=("feeding", "mosei"))
        p.add_argument("--runs", type=Path, required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--mode", choices=("delta", "point"), default="delta")
        p.add_argument("--batch", type=int, default=128)
        p.add_argument("--seeds", type=int, nargs="+", default=[25, 42, 3407])
        if name == "train":
            p.add_argument("--cache", type=Path, required=True)
            p.add_argument("--epochs", type=int)
            p.add_argument("--lr", type=float)
        else:
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--groups", type=Path)
            source.add_argument("--cache", type=Path)
            p.add_argument("--split", choices=("test", "later", "valid"), default="test")
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.batch <= 0:
        parser.error("Seeds must be distinct and batch size positive")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if args.command == "train":
        if args.epochs is None:
            args.epochs = 40 if args.task == "feeding" else 20
        if args.lr is None:
            args.lr = 0.002 if args.task == "feeding" else 0.001
        if args.epochs < 1 or args.lr <= 0:
            parser.error("Expected positive epochs and learning rate")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        train_all(args)
    else:
        test_all(args)


if __name__ == "__main__":
    main()
