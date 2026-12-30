"""Offline checks using generated tensors and a tiny, randomly initialized Janus."""
import math
from types import SimpleNamespace
import unittest

import torch
from transformers import JanusConfig, JanusForConditionalGeneration

from janus_lora.dpo import batches, dpo_loss
from janus_lora.model import image_logits, image_nll, make_adapter, normalized_ids, training_mode
from janus_lora.train import drop_caption, lr_factor


class CoreTests(unittest.TestCase):
    def test_lookup_normalizes_both_sides_and_keeps_raster_order(self):
        # Unequal magnitudes make raw distance and raw dot product disagree.
        z = torch.eye(4).T.reshape(1, 4, 2, 2)
        codes = torch.cat((100 * torch.ones(1, 4), 10 * torch.eye(4)))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = normalized_ids(z, codes)
        self.assertTrue(torch.equal(result, torch.arange(1, 5).view(1, 4)))
        z = torch.tensor([1.0, 0.001]).view(1, 2, 1, 1)
        close = torch.tensor([[1.0, 0.0], [1.0, 0.001]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(normalized_ids(z, close).item(), 1)

    def test_caption_boundaries(self):
        config = SimpleNamespace(bos_token_id=1, pad_token_id=0,
                                 generation_kwargs={"boi_token_id": 7})
        ids = torch.arange(1, 8).view(1, -1)
        self.assertEqual(drop_caption(ids, config).tolist(), [[1, 0, 0, 0, 0, 0, 7]])

    def test_schedule(self):
        factors = [lr_factor(step, 416) for step in range(416)]
        self.assertEqual(factors.index(max(factors)), 19)
        self.assertAlmostEqual(factors[0], 0.05)
        self.assertAlmostEqual(factors[-1], 0.1, places=4)

    def test_dpo_sign_and_weights(self):
        scores = torch.zeros(2, requires_grad=True)
        loss = dpo_loss(scores, scores.detach(), 0.1)
        self.assertAlmostEqual(loss.item(), math.log(2))
        loss.backward()
        self.assertLess(scores.grad[0], 0)
        self.assertGreater(scores.grad[1], 0)
        prompts = [i for i in range(9) for _ in range(i + 1)]
        weights = torch.zeros(9)
        seen = []
        for block in batches(prompts, size=3, seed=1):
            for i, w in block:
                weights[prompts[i]] += w
                seen.append(i)
        self.assertEqual(sorted(seen), list(range(len(prompts))))
        torch.testing.assert_close(weights, torch.full_like(weights, 1 / 3))

    def test_janus_shift_and_adapter_gradients(self):
        config = JanusConfig(
            text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4),
            vision_config=dict(hidden_size=32, num_attention_heads=4, num_hidden_layers=1,
                               projection_dim=32, image_size=32, num_image_tokens=4),
            vq_config=dict(base_channels=32, latent_channels=32, channel_multiplier=[1, 1],
                           num_res_blocks=1, num_embeddings=16, projection_dim=32,
                           image_token_embed_dim=32, num_patches=2),
        )
        torch.manual_seed(0)
        model = JanusForConditionalGeneration(config)
        adapter = make_adapter(model, rank=2)
        params = training_mode(adapter)
        self.assertEqual(len(params), 14)  # two matrices per projection
        prompt = torch.arange(3).view(1, -1)
        target = torch.arange(4).view(1, -1)
        adapter.eval()
        with torch.no_grad():
            logits = image_logits(model, prompt, target)
            self.assertEqual(logits.shape, (1, 4, 16))
            first = model.model.language_model(input_ids=prompt).last_hidden_state[:, -1]
            torch.testing.assert_close(logits[:, 0], model.model.generation_head(first))
            other = image_logits(model, prompt, target.flip(1))
            torch.testing.assert_close(logits[:, 0], other[:, 0])
            self.assertFalse(torch.allclose(logits[:, 1], other[:, 1]))
        adapter.train()
        image_nll(model, prompt, target).mean().backward()
        self.assertTrue(all(p.grad is not None for p in params))
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in params))
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))


if __name__ == "__main__":
    unittest.main()
