"""Append-only per-token INT8 cache for Transformers 4.48.3 Qwen2.

Usage with the sprint benchmark: initialize Int8Cache() instead of None for
*each* validation sequence and prefill, and call cache.storage_bytes() instead
of benchmark.cache_bytes(cache). Keep forward_chunk unchanged so absolute
position_ids and contiguous cache_position are still supplied. Time the whole
forward call, including this adapter's packing and unpacking.

This inference-only adapter handles contiguous append-only, full attention.
It does not support eviction, beam reordering, crop, device migration, or legacy
cache conversion. Inference transiently materializes full floating-point K/V
for each attention layer alongside its compressed tensors; there are also
float32 quantization temporaries and compressed concatenation copies. Actual
peak allocated/reserved memory and end-to-end speed must be measured.
"""

import torch
from transformers.cache_utils import Cache


def _pack(tensor):
    """Symmetric INT8 per batch, KV head and token, with FP32 scales."""
    x = tensor.detach().float()
    scale = x.abs().amax(dim=-1, keepdim=True) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    values = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    return values.contiguous(), scale.contiguous()


def _unpack(values, scale, dtype):
    return (values.float() * scale).to(dtype)


class Int8Cache(Cache):
    """Cache storing compressed K/V only; `update` returns full-precision K/V."""

    def __init__(self):
        super().__init__()
        self.layers = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx < 0 or layer_idx > len(self.layers):
            raise ValueError("Layers must be visited in order, without gaps")
        if key_states.shape != value_states.shape or key_states.ndim != 4:
            raise ValueError("Expected matching [batch, heads, sequence, dim] K/V")
        if key_states.shape[-2] == 0:
            raise ValueError("Empty cache updates are unsupported")
        kq, ks = _pack(key_states)
        vq, vs = _pack(value_states)
        if layer_idx == len(self.layers):
            self.layers.append((kq, ks, vq, vs))
        else:
            old_kq, old_ks, old_vq, old_vs = self.layers[layer_idx]
            if old_kq.shape[:2] != kq.shape[:2] or old_kq.shape[-1] != kq.shape[-1]:
                raise ValueError("Batch, head, and head dimension must remain fixed")
            self.layers[layer_idx] = (
                torch.cat((old_kq, kq), dim=-2),
                torch.cat((old_ks, ks), dim=-2),
                torch.cat((old_vq, vq), dim=-2),
                torch.cat((old_vs, vs), dim=-2),
            )
        kq, ks, vq, vs = self.layers[layer_idx]
        return _unpack(kq, ks, key_states.dtype), _unpack(vq, vs, value_states.dtype)

    def get_seq_length(self, layer_idx=0):
        return self.layers[layer_idx][0].shape[-2] if layer_idx < len(self.layers) else 0

    def get_max_cache_shape(self):
        return None

    def storage_bytes(self):
        """Count distinct live compressed tensor backing storages, including scales."""
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for layer in self.layers for t in layer}
        return sum(storages.values())

    def to_legacy_cache(self):
        raise NotImplementedError("Legacy conversion would materialize float K/V; use storage_bytes()")

    def reorder_cache(self, beam_idx):
        raise NotImplementedError("Beam search and cache reordering are unsupported")
