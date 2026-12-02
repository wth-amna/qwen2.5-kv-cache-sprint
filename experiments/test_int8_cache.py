"""Focused CPU tests; no pretrained weights or benchmark data are used."""
import asyncio
import unittest

import torch
import qualia
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache
from int8_cache import Int8Cache, _pack, _unpack


class Int8CacheTests(unittest.TestCase):
    def test_pack_roundtrip_zero_and_metadata(self):
        torch.manual_seed(13)
        x = torch.randn(1, 2, 3, 16, dtype=torch.float16)
        x[0, 0, 0] = 0
        q, scale = _pack(x)
        restored = _unpack(q, scale, x.dtype)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertTrue(torch.isfinite(restored).all())
        self.assertTrue(torch.equal(restored[0, 0, 0], x[0, 0, 0]))
        self.assertLessEqual((restored.float() - x.float()).abs().max().item(),
                             (scale.max() / 2).item() + 0.001)
        cache = Int8Cache()
        cache.update(x, x, 0)
        cache.update(x[:, :, :1], x[:, :, :1], 0)
        self.assertEqual(cache.get_seq_length(), 4)
        self.assertEqual(cache.get_seq_length(1), 0)
        self.assertTrue(all(t.dtype in (torch.int8, torch.float32) for t in cache.layers[0]))
        expected = 2 * (1 * 2 * 4 * 16 + 1 * 2 * 4 * 4)
        self.assertEqual(cache.storage_bytes(), expected)
        with self.assertRaises(NotImplementedError):
            cache.to_legacy_cache()

    def test_cached_model_and_causal_mask(self):
        torch.manual_seed(17)
        config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=64)
        config._attn_implementation = 'sdpa'
        model = Qwen2ForCausalLM(config).eval()
        tokens = torch.tensor([[4, 7, 12, 3, 10, 8, 13]])
        def run_chunks(cache, ids, sizes):
            outputs, start = [], 0
            for size in sizes:
                positions = torch.arange(start, start + size)
                out = model(input_ids=ids[:, start:start + size], past_key_values=cache,
                            position_ids=positions.unsqueeze(0), cache_position=positions,
                            use_cache=True)
                self.assertIs(out.past_key_values, cache)
                self.assertEqual(cache.get_seq_length(), start + size)
                outputs.append(out.logits)
                start += size
            return torch.cat(outputs, dim=1)
        with torch.inference_mode():
            full = model(input_ids=tokens, use_cache=False).logits
            dynamic = run_chunks(DynamicCache(), tokens, [3, 3, 1])
            compressed = run_chunks(Int8Cache(), tokens, [3, 3, 1])
            changed = tokens.clone()
            changed[:, 5:] = torch.tensor([27, 31])
            changed_logits = run_chunks(Int8Cache(), changed, [3, 3, 1])
        torch.testing.assert_close(dynamic, full, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(compressed, full, rtol=0, atol=0.003)
        torch.testing.assert_close(compressed[:, :5], changed_logits[:, :5], rtol=0, atol=1e-6)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Int8CacheTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    cpu_cache_tests_passed = result.wasSuccessful()
    receipt = asyncio.run(qualia.add_evidence(
        'cpu_cache_tests_passed', description='Whether all focused INT8 cache CPU unit tests passed'))
    print('Evidence receipt:', receipt, flush=True)
    if not cpu_cache_tests_passed:
        raise SystemExit(1)
