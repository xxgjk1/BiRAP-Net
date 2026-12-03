"""Fit the feeding fusion head on cached train and validation recordings."""
import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from .model import ImplicitFusion
from .controls import SelfRead, inputs

BATCH = 128

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)

def load_cache(cache, side, device):
    with Path(__file__).with_name("split.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == side]
    parts = [torch.load(p, map_location="cpu", weights_only=True)
             for p in sorted(cache.glob(f"{side}_*.pt"))]
    indices = [i for chunk in parts for i in chunk["indices"]]
    if indices != [int(r["index"]) for r in rows]:
        raise ValueError(f"{side} shard indices do not match split.csv")
    tensors = [torch.cat(col).to(device) for col in zip(*(c["tensors"] for c in parts))]
    if tensors[-1].tolist() != [int(r["label"]) for r in rows]:
        raise ValueError(f"{side} labels do not match split.csv")
    return tensors

@torch.no_grad()
def predict(head, data):
    return torch.cat([head(*(x[i:i+BATCH] for x in data[:-1]))
                      for i in range(0, len(data[-1]), BATCH)])


def train(root, method, seed, train_data, val_data, epochs=40, batch=128):
    out = root / f"seed_{seed}" / method
    out.mkdir(exist_ok=True, parents=True)
    set_seed(seed)
    device = train_data[0].device
    head = (SelfRead() if method == "self" else ImplicitFusion()).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.0001)
    history = []
    if (out / "latest.pt").exists():
        state = torch.load(out / "latest.pt", map_location=device, weights_only=True)
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
    best = max((row["macro_f1"] for row in history), default=-1.)
    target = val_data[-1].cpu().numpy()
    for epoch in range(len(history) + 1, epochs + 1):
        head.train()
        generator = torch.Generator().manual_seed(seed * 100 + epoch)
        order = torch.randperm(len(train_data[-1]), generator=generator).to(device)
        total = torch.zeros((), device=device)
        for ix in order.split(batch):
            *tokens, labels = [t[ix] for t in train_data]
            loss = torch.nn.functional.cross_entropy(head(*tokens), labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ix)
        head.eval()
        logits = predict(head, val_data).cpu()
        pred = logits.argmax(-1).numpy()
        score = float(f1_score(target, pred, labels=range(4), average="macro", zero_division=0))
        row = dict(epoch=epoch, loss=total.item()/len(order), accuracy=float((pred == target).mean()), macro_f1=score)
        history.append(row)
        if score > best:
            best = score
            save(out / "best.pt", dict(epoch=epoch, head=head.state_dict(), logits=logits))
        save(out / "latest.pt", dict(head=head.state_dict(), optimizer=optimizer.state_dict(), history=history))
        if epoch == 1 or epoch % 5 == 0:
            print(f"{seed} {method} epoch {epoch}/{epochs} val F1={score:.4f} best={best:.4f}", flush=True)
    with (out / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    state = torch.load(out / "best.pt", map_location=device, weights_only=True)
    head.load_state_dict(state["head"])
    head.eval()
    torch.testing.assert_close(predict(head, val_data), state["logits"])
    print(f"{seed} {method}: verified epoch {state['epoch']}", flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    train_data, valid_data = [load_cache(args.cache, s, args.device) for s in ("train","val")]
    for kind in ("dense","fixed4","self"):
        for seed in (25,42,3407):
            train(args.out,kind,seed,inputs(train_data,kind),inputs(valid_data,kind))
