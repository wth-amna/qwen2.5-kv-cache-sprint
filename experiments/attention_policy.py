"""Cumulative attention-mass KV eviction for Qwen2/Transformers 4.48.3.

Use AttentionPolicy.step for *every* model call in a sequence; construct a new
policy for each sequence and close it afterward. The benchmark uses batch size
one, unpadded sequences, an eval-mode SDPA model, and absolute RoPE positions.
Eviction is after each entire call, never during its 256-token chunk.
"""
import sys
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import forward_chunk


def attention_mass(query, key, scale, past_length, query_block=32):
    """Sum causal softmax probabilities over query positions; average heads.

    Inputs are already RoPE-rotated and key heads already expanded for GQA.
    The float32 explicit score calculation is separate from SDPA's forward.
    """
    n_query, n_key = query.shape[-2], key.shape[-2]
    if n_key != past_length + n_query:
        raise ValueError('Key length does not match retained prefix plus chunk')
    result = torch.zeros(n_key, device=query.device, dtype=torch.float32)
    key_float = key.float()
    key_indices = torch.arange(n_key, device=query.device)
    for offset in range(0, n_query, query_block):
        stop = min(offset + query_block, n_query)
        logits = torch.matmul(query[..., offset:stop, :].float(), key_float.transpose(-1, -2)) * scale
        valid = key_indices[None, :] <= (past_length + torch.arange(offset, stop, device=query.device))[:, None]
        probs = torch.softmax(logits.masked_fill(~valid, float('-inf')), dim=-1)
        result += probs.sum(dim=(0, 2)).mean(dim=0)
    return result


class AttentionPolicy:
    """Maintain a shared cross-layer score and synchronized cache slots.

    Score for each slot is historical attention mass summed over layers and
    queries and averaged over heads. Sinks and recent positions are mandatory;
    the rest are the highest-scored surviving slots. Evicted keys cannot return.
    """
    def __init__(self, model, budget=2048, sink=4, recent=512, query_block=32):
        if model.config._attn_implementation != 'sdpa' or model.training:
            raise ValueError('Requires an eval-mode model configured for SDPA')
        if not (0 <= sink and 0 <= recent and sink + recent <= budget):
            raise ValueError('Invalid budget, sink, or recent')
        if getattr(model.config, 'use_sliding_window', False):
            raise ValueError('Sliding-window attention is not supported')
        self.model = model
        self.budget, self.sink, self.recent = budget, sink, recent
        self.query_block = query_block
        self.scores = None
        self.positions = None
        self.past_length = 0
        self.current_size = 0
        self.layer_calls = 0
        self.handles = [layer.self_attn.register_forward_hook(self._on_attention, with_kwargs=True)
                        for layer in model.model.layers]

    def _on_attention(self, module, args, kwargs, output):
        if args or kwargs.get('output_attentions', False):
            raise ValueError('Expected keyword-only SDPA attention without output_attentions')
        hidden = kwargs['hidden_states']
        if hidden.shape[0] != 1 or hidden.shape[1] != self.current_size:
            raise ValueError('Policy supports one unpadded sequence per call')
        cache = kwargs['past_key_value']
        if not isinstance(cache, DynamicCache):
            raise TypeError('Policy requires DynamicCache')
        keys = cache.key_cache[module.layer_idx]
        query = module.q_proj(hidden).view(*hidden.shape[:-1], -1, module.head_dim).transpose(1, 2)
        cos, sin = kwargs['position_embeddings']
        query, _ = apply_rotary_pos_emb(query, query, cos, sin)
        expanded_keys = repeat_kv(keys, module.num_key_value_groups)
        self.scores += attention_mass(query, expanded_keys, module.scaling, self.past_length, self.query_block)
        self.layer_calls += 1

    def step(self, ids, cache, start):
        """Forward one full chunk and compact afterwards; all work is synchronous at call level."""
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
            raise ValueError('Expected nonempty batch-one token IDs')
        if self.positions is not None and start != self.next_position:
            raise ValueError('Expected contiguous absolute input positions')
        self.past_length = 0 if cache is None else cache.get_seq_length()
        if self.past_length != (0 if self.scores is None else self.scores.numel()):
            raise ValueError('Cache and score lengths diverged')
        self.current_size = ids.shape[1]
        new_scores = torch.zeros(self.current_size, dtype=torch.float32, device=ids.device)
        new_positions = torch.arange(start, start + self.current_size, device=ids.device)
        self.scores = new_scores if self.scores is None else torch.cat((self.scores, new_scores))
        self.positions = new_positions if self.positions is None else torch.cat((self.positions, new_positions))
        self.layer_calls = 0
        out = forward_chunk(self.model, ids, cache, start)
        if self.layer_calls != len(self.handles):
            raise RuntimeError('Missing attention-layer score updates')
        cache = out.past_key_values
        self.next_position = start + self.current_size
        self._compact(cache)
        return out

    def _compact(self, cache):
        n = self.scores.numel()
        if n <= self.budget:
            return
        sink_end = min(self.sink, n)
        recent_start = max(sink_end, n - self.recent)
        middle_budget = self.budget - sink_end - (n - recent_start)
        middle_scores = self.scores[sink_end:recent_start]
        middle = torch.topk(middle_scores, middle_budget, sorted=False).indices + sink_end
        indices = torch.cat((torch.arange(sink_end, device=self.scores.device), middle,
                             torch.arange(recent_start, n, device=self.scores.device))).sort().values
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i].index_select(-2, indices)
            cache.value_cache[i] = cache.value_cache[i].index_select(-2, indices)
        self.scores = self.scores.index_select(0, indices)
        self.positions = self.positions.index_select(0, indices)

    def metadata_bytes(self):
        return sum(x.untyped_storage().nbytes() for x in (self.scores, self.positions) if x is not None)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
