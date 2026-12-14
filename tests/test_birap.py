"""Self-contained checks on CPU. No downloads or experiment data required."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from birap import BiRAPNet, LocalResidual
from birap.data import distinct, validate
from birap.run import fit, scores


def sample(task):
    if task == "feeding":
        return dict(a=torch.randn(4, 16, 256), v=torch.randn(4, 20, 768),
                    at=torch.arange(16).expand(4, -1) / 8,
                    vt=torch.arange(20).expand(4, -1) / 10, y=torch.arange(4))
    mask = torch.arange(8)[None, :] < torch.tensor([8, 6, 2, 1])[:, None]
    return dict(t=torch.randn(4, 8, 300), a=torch.randn(4, 8, 74), tm=mask,
                am=mask, y=torch.tensor([0., -1., 2., -.5]))


class TestBiRAPNet(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(25)
        torch.set_num_threads(1)

    def test_signed_neighbors(self):
        x = torch.tensor([3., 1., 4., 9., 7.]).view(1, 5, 1)
        m = torch.tensor([[True, True, True, False, True]])
        left, right = LocalResidual.increments(x, m)
        self.assertEqual(left.flatten().tolist(), [0, -2, 3, 0, 0])
        self.assertEqual(right.flatten().tolist(), [-2, 3, 0, 0, 0])
        torch.testing.assert_close(LocalResidual(1)(x, m), x * m[..., None])

    def test_shapes_loss_and_equal_average(self):
        for task, count, shape in [("feeding", 738056, (4, 4)), ("mosei", 189150, (4,))]:
            batch = sample(task)
            model = BiRAPNet(task)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            control = BiRAPNet(task, "point")
            self.assertEqual(sum(p.numel() for p in control.parameters()), count)
            for reader in [model.self_reader, model.cross_reader]:
                reader.loss(batch).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in reader.parameters()))
            pred, s, c = model(batch, return_branches=True)
            self.assertEqual(pred.shape, shape)
            torch.testing.assert_close(pred, 0.5 * (s + c))

    def test_padding_with_active_residual(self):
        data = sample("mosei")
        net = BiRAPNet("mosei").eval()
        for m in net.modules():
            if isinstance(m, LocalResidual):
                torch.nn.init.normal_(m.expand.weight, std=0.1)
        dirty = dict(data)
        for k in ("t", "a"):
            dirty[k] = data[k].masked_fill(~data[k + "m"][..., None], 1e5)
        torch.testing.assert_close(net(dirty), net(data))

    def test_inputs_and_metrics(self):
        with self.assertRaises(ValueError):
            distinct([["group1"], ["group1"]], "group")
        with self.assertRaises(ValueError):
            validate(sample("feeding"), ["a"] * 4, ["g"] * 4, "feeding")
        with self.assertRaises(ValueError):
            scores("mosei", np.array([]), np.array([]))
        result = scores("mosei", np.array([0., -1., 1.]), np.array([-1., -1., 1.]))
        self.assertEqual(result["acc2"], 1.)
        self.assertAlmostEqual(result["mae"], 1/3)

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            for task in ("mosei", "feeding"):
                args = SimpleNamespace(task=task, device="cpu", mode="delta", batch=2,
                                       lr=0.001, epochs=1, runs=Path(folder))
                train, val = sample(task), sample(task)
                for branch in ("self", "cross"):
                    fit(args, 25, branch, train, val)
                    with self.assertRaises(FileExistsError):
                        fit(args, 25, branch, train, val)
                model = BiRAPNet.from_run(folder, task, 25)
                self.assertFalse(model.training)
                self.assertTrue(torch.isfinite(model(val)).all())


if __name__ == "__main__":
    unittest.main()
