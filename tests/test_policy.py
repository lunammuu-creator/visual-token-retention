"""Deterministic CPU tests for the objective, temporal quotas and cache accounting."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from vtr import coverage_frontier, coverage_select, uniform_indices, visual_scores, widths
from vtr.cache import ByteLRU, PrefixKV


class SelectionTests(unittest.TestCase):
    def test_matches_enumerated_optimum(self):
        cells = ({0, 1}, {2, 3}, {4, 5}, {6, 7})
        feasible = [
            list(s)
            for s in itertools.combinations(range(8), 5)
            if all(cell.intersection(s) for cell in cells)
        ]
        x = torch.randn(11, 8, generator=torch.Generator().manual_seed(42))
        chosen = coverage_select(x, 2, 4, budget=5, regions=(2, 2))
        for j, row in enumerate(x):
            offsets = chosen.wide.view(11, 5)[j] - 8 * j
            self.assertIn(offsets.tolist(), feasible)
            torch.testing.assert_close(row[offsets].sum(), row[torch.tensor(feasible)].sum(1).max())

    def test_frontier_matches_every_coverage_level(self):
        regions = ({0, 1, 2}, {3, 4, 5}, {6, 7, 8})
        values = torch.tensor([9.0, 8.0, 7.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0])
        c0, mass = coverage_frontier(values, 3, 3, budget=3, regions=(3, 1))
        self.assertEqual(c0, 1)
        for r, opt in enumerate(mass):
            feasible = [
                list(s)
                for s in itertools.combinations(range(9), 3)
                if sum(bool(cell.intersection(s)) for cell in regions) >= c0 + r
            ]
            self.assertEqual(opt.item(), values[torch.tensor(feasible)].sum(1).max().item())
        self.assertTrue((mass.diff().diff() <= 0).all())

    def test_ties_and_no_score_mutation(self):
        x = torch.zeros(2, 8)
        chosen = coverage_select(x, 2, 4, budget=5, regions=(2, 2))
        self.assertEqual(chosen.anchors.tolist(), [0, 2, 4, 6, 8, 10, 12, 14])
        self.assertEqual(chosen.wide.tolist(), [0, 1, 2, 4, 6, 8, 9, 10, 12, 14])
        self.assertEqual(x.count_nonzero().item(), 0)

    def test_full_schedule_and_narrow_fallback(self):
        for h, w in [(20, 36), (36, 20), (8, 49)]:
            x = torch.randn(16, h * w)
            selected = coverage_select(x, h, w)
            for ids, n in ((selected.wide, 196), (selected.anchors, 98)):
                self.assertEqual((ids // (h * w)).bincount().tolist(), [n] * 16)
                self.assertTrue((ids[1:] > ids[:-1]).all())
            self.assertTrue(torch.isin(selected.anchors, selected.wide).all())
        self.assertEqual(widths("D", 6272), [6272] * 3 + [3136] * 21 + [0] * 12)
        self.assertEqual(sum(widths("B", 6272)) - sum(widths("D", 6272)), 18816)

    def test_ablations(self):
        uniform = uniform_indices(16, 20, 36)
        self.assertEqual(uniform.wide.unique().numel(), 3136)
        self.assertIsNone(uniform.anchors)
        features = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        self.assertEqual(visual_scores(features).argmax().item(), 2)

    def test_invalid_grid_or_budget(self):
        with self.assertRaises(ValueError):
            coverage_select(torch.randn(1, 96), 8, 12)
        with self.assertRaises(ValueError):
            coverage_select(torch.full((1, 392), float("nan")), 14, 28)
        with self.assertRaises(ValueError):
            uniform_indices(16, 13, 30)


class CacheTests(unittest.TestCase):
    def test_prefix_reset_and_bounds(self):
        c = PrefixKV([4, 4, 2], 2, 1, 8, device="cpu", dtype=torch.float32)
        self.assertEqual(c.slab_bytes, (4 + 4 + 2 + 3 * 2) * 2 * 8 * 4)
        with self.assertRaises(RuntimeError):
            c.reset()
        for i, n in enumerate(c.bounds):
            x = torch.ones(1, 1, n, 8)
            c.update(x, x, i)
        c.seal()
        x = torch.zeros(1, 1, 2, 8)
        c.update(x, x, 0)
        with self.assertRaises(ValueError):
            c.update(x, x, 0)
        c.reset()
        self.assertEqual(c.counts, [4, 4, 2])
        k, v = c.update(x + 2, x + 3, 0)
        self.assertTrue((k[:, :, :4] == 1).all() and (v[:, :, 4:] == 3).all())

    def test_byte_lru(self):
        c = ByteLRU(10)

        def admit(k, n):
            return c.admit(k, n, lambda: SimpleNamespace(slab_bytes=n))

        admit("a", 4)
        admit("b", 3)
        self.assertIsNotNone(c.get("a"))
        self.assertEqual(admit("c", 6), ["b"])
        self.assertEqual(c.used, 10)
        self.assertIsNone(c.get("b"))
        with self.assertRaises(ValueError):
            admit("x", 11)
        self.assertEqual(c.used, 10)


if __name__ == "__main__":
    unittest.main()
