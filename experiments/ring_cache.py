"""Dynamic sink-window prefill/PPL plus bounded single-query ring decode."""
import argparse
import asyncio
import csv
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import qualia
import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

ROOT = Path('kv_cache_sprint')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))
from benchmark import forward_chunk, sync
import sink_window as reference

TASK = 'T-e24f88f6571a'
SINK, RECENT, STEPS = 4, 2044, 128


class DecodeRing(DynamicCache):
    """One spare slot allows the query to attend before post-call eviction.

    After a call cursor points to the stale oldest slot; on the next call that
    slot is overwritten by the incoming key/value. All 2049 slots are visible
    during attention, matching the dynamic reference's pre-eviction semantics.
    This cache is valid only for a full ring and a single unpadded query.
    """
    def __init__(self, retained, recent=RECENT, rotation=0):
        super().__init__()
        self.recent = recent
        self.ring_size = recent + 1
        self.cursor = (recent + rotation) % self.ring_size
        assert retained.get_seq_length() == SINK + recent
        for keys, vals in retained.to_legacy_cache():
            shape = list(keys.shape)
            shape[-2] += 1
            k = keys.new_zeros(shape)
            v = vals.new_zeros(shape)
            k[..., :SINK, :].copy_(keys[..., :SINK, :])
            v[..., :SINK, :].copy_(vals[..., :SINK, :])
            for dest, src in ((k, keys), (v, vals)):
                dest[..., SINK:SINK + recent, :].copy_(src[..., SINK:, :])
            if rotation:
                k[..., SINK:, :] = torch.roll(k[..., SINK:, :], rotation, dims=-2)
                v[..., SINK:, :] = torch.roll(v[..., SINK:, :], rotation, dims=-2)
            self.key_cache.append(k)
            self.value_cache.append(v)

    def get_seq_length(self, layer_idx=0):
        return SINK + self.recent

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        assert key_states.shape[-2] == 1 and value_states.shape[-2] == 1
        slot = SINK + self.cursor
        self.key_cache[layer_idx][..., slot:slot + 1, :].copy_(key_states)
        self.value_cache[layer_idx][..., slot:slot + 1, :].copy_(value_states)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def finish_step(self):
        self.cursor = (self.cursor + 1) % self.ring_size

    def chronological(self, tensor):
        idx = [*range(SINK), *(SINK + (self.cursor + 1 + j) % self.ring_size for j in range(self.recent))]
        return tensor.index_select(-2, torch.tensor(idx, device=tensor.device))

    def storage_bytes(self):
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in self.key_cache + self.value_cache}
        metadata = sum(sys.getsizeof(x) for x in (self.cursor, self.recent, self.ring_size))
        return sum(storages.values()) + metadata


def reference_evict(cache, recent):
    if recent == RECENT:
        return reference.evict(cache)
    for layer in range(len(cache.key_cache)):
        cache.key_cache[layer] = torch.cat((cache.key_cache[layer][..., :SINK, :], cache.key_cache[layer][..., -recent:, :]), dim=-2)
        cache.value_cache[layer] = torch.cat((cache.value_cache[layer][..., :SINK, :], cache.value_cache[layer][..., -recent:, :]), dim=-2)
    return cache


def forward_ring(model, token, cache, position):
    assert token.shape == (1, 1)
    out = forward_chunk(model, token, cache, position)
    cache.finish_step()
    return out


def unit_test():
    for recent in (8, RECENT):
        base = DynamicCache()
        init = torch.arange(SINK + recent, dtype=torch.float32).view(1, 1, -1, 1)
        base.update(init, init + 10000, 0)
        ring = DecodeRing(base, recent=recent, rotation=recent - 2)
        expected = list(range(SINK + recent))
        for position in range(SINK + recent, SINK + recent + 2 * (recent + 1) + 3):
            x = torch.tensor([[[[float(position)]]]])
            before = ring.chronological(ring.key_cache[0]).flatten().tolist()
            assert before == expected
            k, v = ring.update(x, x + 10000, 0)
            assert sorted(k.flatten().tolist()) == sorted(expected + [position])
            assert sorted(v.flatten().tolist()) == sorted([x + 10000 for x in expected + [position]])
            ring.finish_step()
            expected = expected[:SINK] + (expected[SINK:] + [position])[-recent:]
            assert ring.chronological(ring.key_cache[0]).flatten().tolist() == expected
            assert ring.key_cache[0].untyped_storage().nbytes() == (SINK + recent + 1) * 4
    print('Synthetic index, key/value multiset, fixed sink and multiwrap storage checks passed.', flush=True)


def compare_cache(ring, ref):
    key_max, val_max = 0.0, 0.0
    for rk, rv, dk, dv in zip(ring.key_cache, ring.value_cache, ref.key_cache, ref.value_cache):
        key_max = max(key_max, (ring.chronological(rk) - dk).abs().max().item())
        val_max = max(val_max, (ring.chronological(rv) - dv).abs().max().item())
    return key_max, val_max


def model_check(model, sample, recent, steps):
    # Build a reference retained cache via the real chunked prefill, then crop
    # only for a small-window multi-wrap verification.
    _, base = reference.prefill(model, sample[:4096])
    if recent != RECENT:
        reference_evict(base, recent)
    ring = DecodeRing(base, recent, rotation=recent - 2)
    dynamic = DynamicCache.from_legacy_cache(base.to_legacy_cache())
    assert model.config._attn_implementation == 'sdpa'
    cache_pos = torch.tensor([SINK + recent], device=sample.device)
    inp = torch.empty((1, 1, model.config.hidden_size), dtype=torch.float16, device=sample.device)
    mask = model.model._update_causal_mask(None, inp, cache_pos, ring, False)
    assert mask is None or torch.all(mask[..., :SINK + recent + 1] == 0), 'Ring query must see every retained key'
    max_mean, max_logit, max_key, max_val = 0., 0., 0., 0.
    for step in tqdm(range(steps), desc=f'Forced-token parity ({recent} recent)'):
        token = sample[None, step:step + 1]
        pos = 4096 + step
        r_out = forward_ring(model, token, ring, pos)
        d_out = forward_chunk(model, token, dynamic, pos)
        dynamic = reference_evict(d_out.past_key_values, recent)
        delta = (r_out.logits.float() - d_out.logits.float()).abs()
        max_mean = max(max_mean, delta.mean().item())
        max_logit = max(max_logit, delta.max().item())
        if step in (0, 2, 3, steps - 1) or recent != RECENT and step % (recent + 1) == 0:
            dk, dv = compare_cache(ring, dynamic)
            max_key, max_val = max(max_key, dk), max(max_val, dv)
    assert max_mean < 0.01 and max_logit < 0.15, (max_mean, max_logit)
    assert max_key < 0.15 and max_val < 0.15, (max_key, max_val)
    return {'recent': recent, 'forced_steps': steps, 'wraps': (recent - 2 + steps) // (recent + 1),
            'mean_logit_diff_max': max_mean, 'logit_diff_max': max_logit,
            'key_diff_max': max_key, 'value_diff_max': max_val,
            'attention_mask_is_none': mask is None}


def decode(model, prompt):
    token, dynamic = reference.prefill(model, prompt)
    ring = DecodeRing(dynamic)
    del dynamic
    sync()
    begin = time.perf_counter()
    for i in range(STEPS):
        out = forward_ring(model, token, ring, prompt.numel() + i)
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    sync()
    return STEPS / (time.perf_counter() - begin), ring.storage_bytes() / 1e6


async def record(result, diagnostics):
    ring_parity_diagnostics = [diagnostics['production']['mean_logit_diff_max'], diagnostics['production']['logit_diff_max'], diagnostics['production']['key_diff_max'], diagnostics['production']['value_diff_max'], diagnostics['multiwrap']['mean_logit_diff_max'], diagnostics['multiwrap']['logit_diff_max'], diagnostics['multiwrap']['key_diff_max'], diagnostics['multiwrap']['value_diff_max']]
    print('Parity evidence:', await qualia.add_evidence('ring_parity_diagnostics', description='Maximum forced-token ring-versus-dynamic mean and maximum logit differences and key/value differences, first production-sized and then reduced-window multiwrap checks'), flush=True)
    table = qualia.table('kv-cache-sprint-20261201')
    print('Table receipt:', await table.write([result], row_ids=[TASK]), flush=True)
    for field in ('ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct'):
        print('Output binding:', field, await table.bind_output(TASK, field, row_ids=[TASK], columns=[field]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(8)
    unit_test()
    snapshot = asyncio.run(qualia.table('kv-cache-sprint-20261201').read())
    baseline = snapshot['rows'][snapshot['row_ids'].index('T-e27ddb9f006c')]
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    assert tuple(samples.shape) == (15, 4096)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    with torch.inference_mode():
        diagnostics = {'production': model_check(model, samples[0], RECENT, 6), 'multiwrap': model_check(model, samples[0], 8, 32)}
        print('Model parity:', diagnostics, flush=True)
        if args.smoke:
            return
        decode(model, samples[0])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        ppl, count = reference.evaluate_ppl(model, samples)
        timings = [decode(model, samples[0]) for _ in range(3)]
        elapsed = time.perf_counter() - start
        assert count == 61425 and elapsed <= 180, (count, elapsed)
        throughput = statistics.median(x[0] for x in timings)
        kv_mb = max(x[1] for x in timings)
        result = {'ppl': float(ppl), 'tokens_per_sec': float(throughput), 'peak_vram_gb': float(torch.cuda.max_memory_allocated() / 1e9), 'peak_reserved_vram_gb': float(torch.cuda.max_memory_reserved() / 1e9), 'kv_cache_mb': float(kv_mb), 'ppl_degradation_pct': float(100 * (ppl / baseline['ppl'] - 1)), 'compression_ratio': float(baseline['kv_cache_mb'] / kv_mb), 'speedup': float(throughput / baseline['tokens_per_sec']), 'layer': 2, 'approach': 'Dynamic sink-window prefill + bounded ring decode'}
    diagnostics.update(scored_tokens=count, evaluation_decode_seconds=elapsed, decode_tokens_per_sec=[x[0] for x in timings], model_precision='float16', torch_version=torch.__version__, transformers_version=transformers.__version__, torch_cpu_threads=torch.get_num_threads(), cache_capacity=2049, post_eviction_retained=2048, chunk_size=256, metadata_accounting='Python sizes of cursor, ring_size, and recent')
    print('Result:', result, '\nDiagnostics:', diagnostics, flush=True)
    with (ROOT / 'experiments' / f'{TASK}_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    (ROOT / 'experiments' / f'{TASK}_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    asyncio.run(record(result, diagnostics))


if __name__ == '__main__':
    main()
