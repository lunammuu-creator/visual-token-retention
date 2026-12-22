"""CPU checks for the hardware-specific path. No weight or video download."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from gb10.inputs import ASSETS, SMOKE, extract, load, protocol
from gb10.report import verify_timing
from gb10.statistics import recover
from vtr import coverage_select


class FrozenPanel(unittest.TestCase):
    def test_manifest(self):
        _, design, frames = protocol()
        samples = design["samples"]
        self.assertEqual(set(load(ASSETS / "checksums.json")), {s["qid"] for s in samples})
        self.assertEqual(len({tuple(samples[i]["grid"]) for i in SMOKE}), 5)
        self.assertEqual(len({s["video_id"] for s in samples}), 180)
        self.assertEqual(sum(s["order"] == ["D", "B"] for s in samples), 270)
        for entry in frames.values():
            self.assertEqual(
                entry["frame_ids"], np.linspace(0, entry["frame_count"] - 1, 32, dtype=int).tolist()
            )
        with np.load(ASSETS / "probe3.npz", allow_pickle=False) as data:
            self.assertEqual(set(data.files), {"loc", "scale", "coef"})
            for values in data.values():
                self.assertEqual(values.shape, (8217,))
                self.assertTrue(np.isfinite(values).all())

    def test_score_and_stage_boundaries(self):
        self.assertEqual(extract("The correct answer is C."), "C")
        self.assertEqual(extract("Answer: D"), "D")
        self.assertIsNone(extract("unknown"))
        r = dict(
            prefix_ms=3,
            allocation_compact_ms=1,
            deep_ms=7,
            prefill_ms=11,
            preprocess_ms=2,
            vit_ms=15,
            pack_ms=1,
            first_logits_ms=29,
            decode_ms=4,
            ttft_ms=29.1,
            complete_ms=33,
        )
        verify_timing(r)
        with self.assertRaises(ValueError):
            verify_timing(dict(r, ttft_ms=34))
        with self.assertRaises(ValueError):
            verify_timing(dict(r, prefill_ms=10))

    def test_historical_reconstruction(self):
        _, design, _ = protocol()
        for _, h, w in {tuple(s["grid"]) for s in design["samples"]}:
            scores = np.random.default_rng(18).random((16, h * w // 4), dtype=np.float32)
            a, b = recover(scores, h // 2, w // 2)
            mask = coverage_select(torch.from_numpy(scores), h // 2, w // 2)
            np.testing.assert_array_equal(a, mask.anchors.numpy())
            np.testing.assert_array_equal(b, mask.wide.numpy())


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install the qwen extra")
class GB10Runtime(unittest.TestCase):
    def test_deep_arena_only_returns_valid_slots(self):
        from gb10.execution import KVSession

        base = SimpleNamespace(get_seq_length=lambda i: 17, update=lambda k, v, i, kw: (k, v))
        buf = torch.full((33, 2, 1, 1, 8, 2), float("nan"))
        first = KVSession(base, buf)
        x = torch.ones((1, 1, 5, 2))
        self.assertEqual(first.get_seq_length(2), 17)
        self.assertIs(first.update(x, x, 2)[0], x)
        for layer, n in ((3, 5), (23, 5), (24, 2), (35, 2)):
            k, v = first.update(x[:, :, :n], x[:, :, :n] + 1, layer)
            self.assertEqual(k.shape[2], n)
            self.assertTrue((v == 2).all())
            k, v = first.update(x[:, :, :1] * 4, x[:, :, :1] * 5, layer)
            self.assertEqual(first.get_seq_length(layer), n + 1)
            self.assertTrue((v[:, :, n] == 5).all())
        other = KVSession(base, buf)
        self.assertEqual(other.get_seq_length(3), 0)
        k, v = other.update(x[:, :, :1] * 9, x[:, :, :1] * 10, 3)
        self.assertEqual(k.shape[2], 1)
        self.assertTrue((k == 9).all() and (v == 10).all())
        with self.assertRaises(AssertionError):
            other.update(x, x, 3)
            other.update(x, x, 3)

    def test_gather_does_not_reset_hidden_or_rotary(self):
        from gb10.request import deep, widths

        for arm in "BD":
            positions = torch.arange(3136)
            anchors = positions[::2]
            text = torch.tensor([0, 1400, 3138])
            full = torch.arange(3139)
            slots = full[~torch.isin(full, text)]
            prompt = SimpleNamespace(text_slots=text, video_slots=slots)
            x = full[None, :, None]

            def run(h, rot, physical, cache, layers):
                self.assertTrue(torch.equal(h, rot[0] + layers.start))
                self.assertTrue(torch.equal(rot[1], rot[0] + 7))
                self.assertTrue(torch.equal(physical, torch.arange(h.shape[1])))
                for i in layers:
                    self.assertEqual(h.shape[1], len(text) + widths(arm)[i - 3])
                return h + len(layers)

            eng = SimpleNamespace(run_layers=run, logits=lambda h: h)
            out = deep(eng, prompt, anchors, positions, x + 3, (x, x + 7), full, None, arm)
            target = torch.cat((text, slots[anchors])).sort().values if arm == "B" else text
            self.assertTrue(torch.equal(target + 36, out.flatten()))


if __name__ == "__main__":
    unittest.main()
