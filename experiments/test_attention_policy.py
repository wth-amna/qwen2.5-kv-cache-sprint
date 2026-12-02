"""CPU correctness checks for attention-based eviction; no pretrained weights."""
import asyncio
import unittest
from unittest.mock import patch

import qualia
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from attention_policy import AttentionPolicy, attention_mass
from benchmark import forward_chunk


def tiny_model(backend='sdpa'):
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=128)
    config._attn_implementation = backend
    return Qwen2ForCausalLM(config).eval()


class AttentionPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = tiny_model()
        self.tokens = torch.randint(0, 64, (1, 20))

    def test_attention_mass_matches_reference_and_masks_future(self):
        q = torch.randn(1, 4, 4, 8)
        k = torch.randn(1, 4, 10, 8)
        actual = attention_mass(q, k, 8 ** -0.5, 6, query_block=2)
        expected = torch.zeros(10)
        for head in range(4):
            for row in range(4):
                p = torch.softmax(q[0, head, row] @ k[0, head, :7 + row].T / (8 ** 0.5), -1)
                expected[:7 + row] += p / 4
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(actual.sum(), torch.tensor(4.0), atol=1e-6, rtol=0)

    def test_no_eviction_matches_baseline_and_eager_scores(self):
        reference = tiny_model('eager')
        reference.load_state_dict(self.model.state_dict())
        policy = AttentionPolicy(self.model, budget=32, sink=1, recent=3, query_block=2)
        cache = None
        eager_cache = None
        expected_scores = torch.zeros(0)
        sdpa_calls = 0
        original = torch.nn.functional.scaled_dot_product_attention
        def counted(*args, **kwargs):
            nonlocal sdpa_calls
            sdpa_calls += 1
            return original(*args, **kwargs)
        with torch.inference_mode(), patch('torch.nn.functional.scaled_dot_product_attention', counted):
            for start in range(0, 12, 4):
                ids = self.tokens[:, start:start + 4]
                out = policy.step(ids, cache, start)
                cache = out.past_key_values
                eager = reference(input_ids=ids, past_key_values=eager_cache, use_cache=True,
                                  output_attentions=True, position_ids=torch.arange(start, start + 4)[None],
                                  cache_position=torch.arange(start, start + 4))
                eager_cache = eager.past_key_values
                expected_scores = torch.cat((expected_scores, torch.zeros(4)))
                for probabilities in eager.attentions:
                    expected_scores += probabilities.sum(dim=(0, 2)).mean(dim=0)
                torch.testing.assert_close(out.logits, eager.logits, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(policy.scores, expected_scores, rtol=1e-5, atol=1e-5)
        policy.close()
        self.assertEqual(sdpa_calls, 6)
        torch.testing.assert_close(policy.positions, torch.arange(12))

    def test_eviction_is_sorted_synchronized_and_score_driven(self):
        policy = AttentionPolicy(self.model, budget=8, sink=1, recent=3)
        policy.scores = torch.tensor([0., 1., 10., 3., 9., 2., 8., 4., 0., 0., 0., 0.])
        policy.positions = torch.arange(12)
        cache = DynamicCache()
        for layer in range(2):
            x = (torch.arange(12) + 100 * layer).float().view(1, 1, 12, 1)
            cache.update(x, x + 1000, layer)
        policy._compact(cache)
        expected = torch.tensor([0, 2, 4, 6, 7, 9, 10, 11])
        torch.testing.assert_close(policy.positions, expected)
        for layer in range(2):
            torch.testing.assert_close(cache.key_cache[layer].flatten(), expected.float() + 100 * layer)
            torch.testing.assert_close(cache.value_cache[layer].flatten(), expected.float() + 100 * layer + 1000)
            for t in (cache.key_cache[layer], cache.value_cache[layer]):
                self.assertEqual(t.untyped_storage().nbytes(), t.numel() * t.element_size())
        policy.close()

    def test_default_budget_with_256_token_chunks(self):
        policy = AttentionPolicy(self.model)
        cache = DynamicCache()
        expected = []
        for start in list(range(0, 4096, 256)) + [4096, 4097]:
            size = 256 if start < 4096 else 1
            new_positions = torch.arange(start, start + size)
            for layer in range(2):
                data = (new_positions + layer * 10000).float().view(1, 1, size, 1)
                cache.update(data, data, layer)
            policy.positions = new_positions if policy.positions is None else torch.cat((policy.positions, new_positions))
            new_scores = ((new_positions * 109) % 65537).float()
            policy.scores = new_scores if policy.scores is None else torch.cat((policy.scores, new_scores))
            expected.extend(range(start, start + size))
            if len(expected) > 2048:
                middle = expected[4:-512]
                selected = sorted(middle, key=lambda p: (p * 109) % 65537, reverse=True)[:1532]
                expected = sorted(expected[:4] + selected + expected[-512:])
            policy._compact(cache)
            self.assertEqual(policy.positions.tolist(), expected)
            for layer in range(2):
                self.assertEqual(cache.key_cache[layer].flatten().tolist(), [float(x + layer * 10000) for x in expected])
        self.assertEqual(len(expected), 2048)
        self.assertEqual(expected[:4], [0, 1, 2, 3])
        self.assertEqual(expected[-512:], list(range(3586, 4098)))
        policy.close()

    def test_scores_match_eager_after_eviction(self):
        reference = tiny_model('eager')
        reference.load_state_dict(self.model.state_dict())
        policy = AttentionPolicy(self.model, budget=8, sink=1, recent=3, query_block=2)
        cache = None
        with torch.inference_mode():
            for start in (0, 4, 8):
                cache = policy.step(self.tokens[:, start:start + 4], cache, start).past_key_values
            previous_scores = policy.scores.clone()
            reference_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
            eager = reference(input_ids=self.tokens[:, 12:16], past_key_values=reference_cache,
                              use_cache=True, output_attentions=True,
                              position_ids=torch.arange(12, 16)[None], cache_position=torch.arange(8, 12))
            expected = torch.cat((previous_scores, torch.zeros(4)))
            for probabilities in eager.attentions:
                expected += probabilities.sum(dim=(0, 2)).mean(dim=0)
            # Disable compaction only after reference calculation, so the complete score
            # vector can be checked before the next eviction.
            policy.budget = 12
            out = policy.step(self.tokens[:, 12:16], cache, 12)
            torch.testing.assert_close(out.logits, eager.logits, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(policy.scores, expected, rtol=1e-5, atol=1e-5)
        policy.close()

    def test_evicted_chunk_causality_and_positions(self):
        policy = AttentionPolicy(self.model, budget=8, sink=1, recent=3)
        cache = None
        with torch.inference_mode():
            for start in (0, 4, 8):
                cache = policy.step(self.tokens[:, start:start + 4], cache, start).past_key_values
            original_positions = policy.positions.clone()
            self.assertEqual(cache.get_seq_length(), 8)
            self.assertEqual(original_positions[0], 0)
            torch.testing.assert_close(original_positions[-3:], torch.tensor([9, 10, 11]))
            batch_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
            seq_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
            # Disable eviction and score hooks for the two forwards: compare the
            # same retained prefix with no eviction inside the test chunk.
            policy.close()
            chunk = forward_chunk(self.model, self.tokens[:, 12:16], batch_cache, 12).logits
            steps = []
            for pos in range(12, 16):
                out = forward_chunk(self.model, self.tokens[:, pos:pos + 1], seq_cache, pos)
                seq_cache = out.past_key_values
                steps.append(out.logits)
            torch.testing.assert_close(chunk, torch.cat(steps, 1), atol=1e-5, rtol=1e-4)
            changed = self.tokens.clone()
            changed[:, 14:16] = (changed[:, 14:16] + 1) % 64
            other_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
            changed_logits = forward_chunk(self.model, changed[:, 12:16], other_cache, 12).logits
            torch.testing.assert_close(chunk[:, :2], changed_logits[:, :2], atol=1e-6, rtol=0)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AttentionPolicyTests))
    attention_policy_cpu_tests_passed = result.wasSuccessful()
    print('Evidence receipt:', asyncio.run(qualia.add_evidence(
        'attention_policy_cpu_tests_passed', description='All focused attention eviction CPU tests passed')), flush=True)
    if not attention_policy_cpu_tests_passed:
        raise SystemExit(1)
