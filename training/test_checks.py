"""Small CPU checks for the public training and measurement paths."""

import unittest

import numpy as np
import torch
from controls import NAMES, model
from data import EOS, batch, bucket, sample
from digit_cases import suite
from network import Nano
from refine import mixed
from text.train_text import CHARS, SHAPE, metrics
from torch.nn import functional as F

from train import SEEDS


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7451)

    def test_splits(self):
        rng = np.random.default_rng(SEEDS[0])
        for dev in (True, False):
            for hard in (True, False):
                ids = sample(rng, 256, dev=dev, hard=hard)
                groups = bucket(ids)
                np.testing.assert_array_equal(
                    groups, bucket((ids % 10000) * 10000 + ids // 10000)
                )
                self.assertTrue(
                    np.all((groups >= 90) & (groups < 95))
                    if dev
                    else np.all(groups < 90)
                )
        groups, x, y = suite(confirm=True)
        self.assertEqual(sum(groups.values()), 114597)
        self.assertEqual(len(x), len(y))
        self.assertTrue(((y == EOS).sum(1) == 1).all())

    def test_digit_gradient(self):
        rng = np.random.default_rng(394)
        net = Nano()
        for x, y in (
            tuple(torch.tensor(v) for v in batch(rng, 32)),
            mixed(rng, False, "cpu"),
        ):
            net.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x)[:, 9:].flatten(0, 1), y.flatten())
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in net.parameters()
                )
            )

    def test_text_models(self):
        x = torch.randint(0, 96, (2, 10))
        changed = x.clone()
        changed[:, 6:] = (changed[:, 6:] + 1) % 96
        for name in ("LoomNano-1M", *NAMES):
            net = Nano(SHAPE, len(CHARS)) if name == "LoomNano-1M" else model(name)
            size = sum(p.numel() for p in net.parameters())
            if name == "LoomNano-1M":
                self.assertEqual(size, 1057120)
            else:
                self.assertLess(abs(size / 10034304 - 1), 0.01)
            with torch.no_grad():
                torch.testing.assert_close(net(x)[:, :6], net(changed)[:, :6])
                self.assertEqual(
                    metrics(net, torch.randint(0, 96, (132,)))["total"], 131
                )
            opt = torch.optim.AdamW(net.parameters(), lr=0.0006)
            loss = F.cross_entropy(net(x[:, :-1]).flatten(0, 1), x[:, 1:].reshape(-1))
            loss.backward()
            opt.step()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))


if __name__ == "__main__":
    unittest.main()
