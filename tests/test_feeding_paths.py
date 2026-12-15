import unittest
import torch
from birap.model import Reader
from reproduction.paths import FeedingReader


class FeedingPathsTest(unittest.TestCase):
    def test_all_paths_and_gradients(self):
        torch.manual_seed(25)
        data = dict(a=torch.randn(3, 16, 256), v=torch.randn(3, 20, 768),
                    at=torch.rand(3, 16), vt=torch.rand(3, 20), y=torch.tensor([1, 2, 3]))
        for branch in ("self", "cross"):
            base = Reader("feeding", branch)
            with torch.no_grad():
                for layer in base.extract.values():
                    layer.expand.weight.normal_(std=0.02)
            net = FeedingReader(branch)
            net.load_state_dict(base.state_dict())
            with torch.no_grad():
                torch.testing.assert_close(net(data), base(data))
                self.assertFalse(torch.allclose(net(data), net(data, paths="qkr")))
                with self.assertRaises(ValueError):
                    net(data, paths="z")
            for paths in ("qk", "vr"):
                net.zero_grad(set_to_none=True)
                net.paths = paths
                net.loss(data).backward()
                for layer in net.extract.values():
                    g = layer.expand.weight.grad
                    self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)
