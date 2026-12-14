"""The two readers are fitted independently and combined only at prediction time."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from feeding.controls import SelfRead
from feeding.model import ImplicitFusion
from sentiment.controls import SelfFusion
from sentiment.model import Fusion


class LocalResidual(nn.Module):
    """Low-rank signed one-step residual, or its parameter-matched control."""

    def __init__(self, width, mode="delta"):
        super().__init__()
        if mode not in {"delta", "point"}:
            raise ValueError("mode must be delta or point")
        self.mode = mode
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.compress = nn.Linear(width, 32, bias=False)
        self.combine = nn.Linear(64, 32, bias=False)
        self.expand = nn.Linear(32, width, bias=False)
        nn.init.zeros_(self.expand.weight)

    @staticmethod
    def increments(h, mask):
        valid = (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1)
        diff = (h[:, 1:] - h[:, :-1]) * valid
        return F.pad(diff, (0, 0, 1, 0)), F.pad(diff, (0, 0, 0, 1))

    def forward(self, x, mask):
        x = torch.where(mask.unsqueeze(-1), x, 0.0)
        h = F.gelu(self.compress(self.norm(x)))
        pair = self.increments(h, mask) if self.mode == "delta" else (h, h)
        change = self.expand(F.gelu(self.combine(torch.cat(pair, -1))))
        return (x + change) * mask.unsqueeze(-1)


class Reader(nn.Module):
    def __init__(self, task, branch, mode="delta"):
        super().__init__()
        if task not in {"feeding", "mosei"} or branch not in {"self", "cross"}:
            raise ValueError("Expected feeding/mosei and self/cross")
        self.task, self.branch, self.mode = task, branch, mode
        # Preserve the original parameter names for strict loading of paper checkpoints.
        self.parent = nn.Module()
        if task == "feeding":
            widths = {"a": 256, "v": 768}
            self.parent.base = SelfRead() if branch == "self" else ImplicitFusion()
        else:
            widths = {"t": 300, "a": 74}
            cls = SelfFusion if branch == "self" else Fusion
            self.parent.base = cls("temporal_plain")
        self.extract = nn.ModuleDict({k: LocalResidual(w, mode) for k, w in widths.items()})

    def inputs(self, batch):
        data = dict(batch)
        for key, layer in self.extract.items():
            x = data[key]
            mask = (data[key + "m"] if self.task == "mosei" else
                    torch.ones(x.shape[:2], device=x.device, dtype=torch.bool))
            data[key] = layer(x, mask)
        return data

    def forward(self, batch):
        data = self.inputs(batch)
        if self.task == "feeding":
            return self.parent.base(data["a"], data["v"], data["at"], data["vt"])
        return self.parent.base(data)

    def loss(self, batch):
        if self.task == "feeding":
            return F.cross_entropy(self(batch), batch["y"])
        return self.parent.base.loss(self.inputs(batch), batch["y"])


def load_reader(reader, path, seed):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for k, expected in (("task", reader.task), ("branch", reader.branch),
                        ("mode", reader.mode), ("seed", seed)):
        if k in state and state[k] != expected:
            raise ValueError(f"{path}: expected {k}={expected}")
    reader.load_state_dict(state["model"], strict=True)
    return state["epoch"]


class BiRAPNet(nn.Module):
    def __init__(self, task, mode="delta"):
        super().__init__()
        self.self_reader = Reader(task, "self", mode)
        self.cross_reader = Reader(task, "cross", mode)

    def forward(self, batch, *, return_branches=False):
        own = self.self_reader(batch)
        other = self.cross_reader(batch)
        prediction = (own + other) * 0.5
        return (prediction, own, other) if return_branches else prediction

    @classmethod
    def from_run(cls, root, task, seed, mode="delta"):
        model = cls(task, mode)
        folder = Path(root) / task / f"seed_{seed}" / mode / "full"
        for reader in (model.self_reader, model.cross_reader):
            load_reader(reader, folder / reader.branch / "best.pt", seed)
        return model.eval()
