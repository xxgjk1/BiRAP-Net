"""Read frozen features and keep identifiers aligned to each batch."""
import csv
from pathlib import Path

import torch

from feeding.train import load_cache

SPLIT = Path(__file__).resolve().parents[1] / "feeding" / "split.csv"


def distinct(parts, label):
    seen = set()
    for part in parts:
        keys = set(part)
        if not keys or keys.intersection(seen):
            raise ValueError(f"Missing or overlapping {label}")
        seen.update(keys)


def validate(data, ids, groups, task):
    n = len(ids)
    if (n == 0 or len(set(ids)) != n or len(groups) != n
            or not all(ids) or not all(groups)):
        raise ValueError("Empty, repeated, or unmatched sample identifiers")
    for k, x in data.items():
        if len(x) != n or not torch.isfinite(x).all():
            raise ValueError(f"Invalid or misaligned values in {k}")
    if data["y"].shape != (n,):
        raise ValueError("Expected a vector of labels")
    if task == "feeding":
        if (data["y"].dtype != torch.long or data["y"].min() < 0 or data["y"].max() > 3):
            raise ValueError("Expected four-class integer labels")
        for k, dims in {"a": (16, 256), "v": (20, 768), "at": (16,), "vt": (20,)}.items():
            if data[k].shape[1:] != dims:
                raise ValueError(f"Unexpected {k} dimensions")
    else:
        for k, width in (("t", 300), ("a", 74)):
            mask = data[k + "m"]
            if (mask.dtype != torch.bool or mask.ndim != 2 or not mask.any(1).all()
                    or data[k].shape != (*mask.shape, width)):
                raise ValueError(f"Invalid aligned stream {k}")
        if not torch.equal(data["am"], data["tm"]):
            raise ValueError("MOSEI uses a shared valid-word mask")
    return data, ids, groups


def feeding(cache, sides):
    with SPLIT.open() as f:
        rows = list(csv.DictReader(f))
    by_side = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    distinct(([r["group"] for r in rs] for rs in by_side.values()), "recording groups")
    distinct(([r["index"] for r in rs] for rs in by_side.values()), "clip indices")
    result = {}
    for side in sides:
        records = by_side[side]
        data = dict(zip(("a", "v", "at", "vt", "y"), load_cache(cache, side, "cpu"), strict=True))
        result[side] = validate(data, [r["index"] for r in records],
                                [r["group"] for r in records], "feeding")
    return result


def recordings(folder, side):
    """One tensor dictionary per evaluation recording, sorted by file name."""
    chunks, ids, groups = [], [], []
    keys = ("a", "v", "at", "vt", "y")
    seen = set()
    for path in sorted(folder.glob("*.pt")):
        block = torch.load(path, map_location="cpu", weights_only=True)
        group = block["group"].replace("__", "/")
        if not group or group in seen:
            raise ValueError(f"Missing or repeated group in {path}")
        seen.add(group)
        block["group"] = group
        labels = block["y"]
        if len(labels) != len(block["ids"]) or any(len(block[k]) != len(labels) for k in keys):
            raise ValueError(f"Misaligned shard {path}")
        ids.extend(block["ids"])
        groups.extend([group] * len(labels))
        chunks.append(block)
    if not chunks:
        raise ValueError(f"No group shards in {folder}")
    with SPLIT.open() as f:
        rows = list(csv.DictReader(f))
    if side == "test":
        # The historical archive identifies clips by recording, class and file stem.
        expected = {(r["group"], r["phase"], int(r["clip_number"]), int(r["label"]))
                    for r in rows if r["split"] == "test"}
        actual = {(b["group"], Path(i).parent.name, int(Path(i).stem.split("_")[-1]), int(y))
                  for b in chunks for i, y in zip(b["ids"], b["y"], strict=True)}
        if actual != expected or len(ids) != len(expected):
            raise ValueError("Historical evaluation clips differ from split.csv")
    elif seen.intersection(r["group"] for r in rows):
        raise ValueError("Later recordings overlap the original recording groups")
    if side == "later" and (len(ids), len(seen)) != (4175, 28):
        raise ValueError("Expected all 4,175 later clips across 28 recording groups")
    data = {k: torch.cat([b[k] for b in chunks]) for k in keys}
    return validate(data, ids, groups, "feeding")


def mosei(cache, sides):
    blob = torch.load(cache, map_location="cpu", weights_only=True)
    splits = ("train", "valid", "test")
    for k in ("groups", "ids"):
        distinct((blob[k][s] for s in splits), k)
    return {s: validate(blob["data"][s], blob["ids"][s], blob["groups"][s], "mosei")
            for s in sides}
