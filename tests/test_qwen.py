"""Synthetic, tiny Qwen3-VL. No checkpoints, downloads or benchmark videos."""

import importlib.util
import unittest

import torch

from vtr import SCHEDULES, widths


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install the qwen extra")
class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        from vtr.qwen import RetentionRunner

        torch.manual_seed(27)
        cfg = Qwen3VLConfig(
            text_config=dict(
                hidden_size=32,
                intermediate_size=48,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                num_hidden_layers=36,
                vocab_size=96,
                rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]},
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            ),
            vision_config=dict(
                depth=3,
                hidden_size=16,
                out_hidden_size=32,
                intermediate_size=32,
                num_heads=2,
                patch_size=2,
                temporal_patch_size=2,
                spatial_merge_size=2,
                deepstack_visual_indexes=[0, 1, 2],
                num_position_embeddings=64,
            ),
            vision_start_token_id=90,
            vision_end_token_id=91,
            image_token_id=92,
            video_token_id=93,
            attn_implementation="sdpa",
        )
        cls.model = Qwen3VLForConditionalGeneration(cfg).eval()
        cls.runner = RetentionRunner(cls.model, budget=8, regions=(2, 2))
        cls.pixels = torch.randn(128, 24)
        cls.grid = torch.tensor([[2, 8, 8]])
        cls.video = cls.runner.encode(cls.pixels, cls.grid)
        cls.prefix = [1, 15] + [90] + [93] * 16 + [91, 16, 90] + [93] * 16 + [91]
        cls.ids = torch.tensor([cls.prefix + [25, 27, 28, 32, 37]])

    @torch.inference_mode()
    def test_dense_matches_transformers(self):
        inputs = dict(
            input_ids=self.ids,
            video_grid_thw=self.grid,
            pixel_values_videos=self.pixels,
            attention_mask=torch.ones_like(self.ids),
        )
        original = self.model(**inputs, use_cache=False)
        state = self.runner.prefill(self.video, self.ids, arm="native")
        torch.testing.assert_close(state.logits, original.logits[:, -1:], atol=2e-6, rtol=2e-5)
        wanted = self.model.generate(**inputs, do_sample=False, max_new_tokens=4)
        self.assertEqual(self.runner.generate(state, 4), wanted[0, self.ids.shape[1] :].tolist())

    def test_every_schedule_and_decode(self):
        masks = []
        for arm in SCHEDULES:
            with self.subTest(arm=arm):
                state = self.runner.prefill(self.video, self.ids, arm=arm)
                if arm != "native":
                    masks.append(state.selection.wide)
                expected = [n + self.ids.shape[1] - 32 for n in widths(arm, 32, 16, 8)]
                self.assertEqual([state.cache.get_seq_length(i) for i in range(36)], expected)
                tokens = self.runner.generate(state, 4)
                self.assertEqual(
                    [state.cache.get_seq_length(i) for i in range(36)],
                    [n + len(tokens) - 1 for n in expected],
                )
        self.assertTrue(all(torch.equal(masks[0], m) for m in masks[1:]))

    def test_reuse_matches_independent_fixed_mask(self):
        for arm in ("native", "B", "D"):
            with self.subTest(arm=arm):
                shared = self.runner.build_prefix(self.video, self.ids, arm, tail=20)
                self.assertEqual(shared.ids.tolist(), [self.prefix])
                for question in [[40, 45, 22, 21, 20], [17, 23], [40, 45, 22, 21, 20]]:
                    full = self.runner.prefill(
                        self.video, torch.tensor([self.prefix + question]), arm, shared.selection
                    )
                    resumed = self.runner.resume(shared, torch.tensor([question]))
                    torch.testing.assert_close(resumed.logits, full.logits, atol=2e-6, rtol=2e-5)
                    self.assertEqual(
                        self.runner.generate(resumed, 3), self.runner.generate(full, 3)
                    )

    def test_tail_limits(self):
        shared = self.runner.build_prefix(self.video, self.ids, "D", tail=4)
        with self.assertRaises(ValueError):
            self.runner.resume(shared, torch.ones(1, 5, dtype=torch.long))
        state = self.runner.resume(shared, torch.ones(1, 3, dtype=torch.long))
        with self.assertRaises(ValueError):
            self.runner.generate(state, 3)


if __name__ == "__main__":
    unittest.main()
