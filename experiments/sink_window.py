"""Sink plus recent-token DynamicCache benchmark on fixed WikiText tokens."""
import argparse
import asyncio
import csv
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path

import qualia
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

ROOT = Path('kv_cache_sprint')
sys.path.insert(0, str(ROOT))
from benchmark import cache_bytes, forward_chunk, sync

TASK = 'T-765dda07d764'
SINK, RECENT, BUDGET, CHUNK, STEPS = 4, 2044, 2048, 256, 128


def evict(cache):
    """Compact each layer into independent owning storage after each model call."""
    n = cache.get_seq_length()
    if n > BUDGET:
        for layer in range(len(cache.key_cache)):
            cache.key_cache[layer] = torch.cat((cache.key_cache[layer][..., :SINK, :], cache.key_cache[layer][..., -RECENT:, :]), dim=-2)
            cache.value_cache[layer] = torch.cat((cache.value_cache[layer][..., :SINK, :], cache.value_cache[layer][..., -RECENT:, :]), dim=-2)
    return cache


def check_indices():
    cache = DynamicCache()
    expected = []
    for start, n in [(i, 256) for i in range(0, 4096, 256)] + [(i, 1) for i in range(4096, 4128)]:
        new = torch.arange(start, start + n, dtype=torch.float32).view(1, 1, n, 1)
        cache.update(new, new + 10000, 0)
        expected.extend(range(start, start + n))
        cache = evict(cache)
        if len(expected) > BUDGET:
            expected = expected[:SINK] + expected[-RECENT:]
        actual = cache.key_cache[0].flatten().tolist()
        assert actual == expected
        assert cache.get_seq_length() <= BUDGET
        for tensor in (cache.key_cache[0], cache.value_cache[0]):
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    assert expected == list(range(4)) + list(range(2084, 4128))
    print('Index test: retained initial 4 and latest 2044; backing storage compact.', flush=True)


def prefill(model, prompt, policy=True):
    cache = None
    for start in range(0, prompt.numel(), CHUNK):
        out = forward_chunk(model, prompt[None, start:start + CHUNK], cache, start)
        cache = evict(out.past_key_values) if policy else out.past_key_values
    return out.logits[:, -1].argmax(dim=-1, keepdim=True), cache


def check_model(model, sample):
    # Direct vs cached without eviction tests the position/mask pathway.
    ids = sample[:512]
    direct = model(input_ids=ids[None, :], use_cache=False).logits.float()
    cache = None
    pieces = []
    for start in range(0, ids.numel(), CHUNK):
        out = forward_chunk(model, ids[None, start:start + CHUNK], cache, start)
        cache = out.past_key_values
        pieces.append(out.logits.float())
    chunked = torch.cat(pieces, dim=1)
    labels = sample[1:513]
    direct_nll = F.cross_entropy(direct[0], labels)
    cached_nll = F.cross_entropy(chunked[0], labels)
    assert abs(direct_nll.item() - cached_nll.item()) < 1e-3
    max_parity_diff = (direct - chunked).abs().max().item()
    del direct, chunked, pieces, cache, out
    # Following eviction, a new chunk must match stepwise causal processing
    # with the same retained keys and absolute rotary positions, no mid-chunk eviction.
    _, cache = prefill(model, sample[:2304])
    assert cache.get_seq_length() == BUDGET
    seq_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
    batch_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
    chunk = forward_chunk(model, sample[None, 2304:2312], batch_cache, 2304).logits.float()
    seq = []
    for pos in range(2304, 2312):
        out = forward_chunk(model, sample[None, pos:pos + 1], seq_cache, pos)
        seq_cache = out.past_key_values
        seq.append(out.logits.float())
    stepwise = torch.cat(seq, dim=1)
    max_chunk_diff = (chunk - stepwise).abs().max().item()
    mean_chunk_diff = (chunk - stepwise).abs().mean().item()
    assert mean_chunk_diff < 0.01 and max_chunk_diff < 0.15, (mean_chunk_diff, max_chunk_diff)
    for tensor in list(cache.key_cache) + list(cache.value_cache):
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    print(f'Parity direct_nll={direct_nll.item():.8f} cached_nll={cached_nll.item():.8f} max_diff={max_parity_diff:.6f}; post-eviction chunk-vs-step mean={mean_chunk_diff:.6f} max={max_chunk_diff:.6f}', flush=True)
    return dict(direct_nll=direct_nll.item(), cached_nll=cached_nll.item(), no_eviction_max_logit_diff=max_parity_diff, post_eviction_chunk_step_mean_diff=mean_chunk_diff, post_eviction_chunk_step_max_diff=max_chunk_diff)


def evaluate_ppl(model, samples):
    nll, count = 0.0, 0
    for sample in tqdm(samples, desc='Validation sequences'):
        cache = None
        for start in range(0, sample.numel() - 1, CHUNK):
            end = min(start + CHUNK, sample.numel() - 1)
            out = forward_chunk(model, sample[None, start:end], cache, start)
            target = sample[start + 1:end + 1]
            nll += F.cross_entropy(out.logits[0].float(), target, reduction='sum').item()
            count += target.numel()
            cache = evict(out.past_key_values)
        assert cache.get_seq_length() <= BUDGET
    assert count == 61425
    return math.exp(nll / count), count


def decode(model, prompt):
    token, cache = prefill(model, prompt)
    sync()
    begin = time.perf_counter()
    for i in range(STEPS):
        out = forward_chunk(model, token, cache, prompt.numel() + i)
        cache = evict(out.past_key_values)
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    sync()
    elapsed = time.perf_counter() - begin
    assert cache.get_seq_length() == BUDGET
    total_bytes = cache_bytes(cache)
    logical_bytes = sum(t.numel() * t.element_size() for pair in cache.to_legacy_cache() for t in pair)
    assert total_bytes == logical_bytes
    return STEPS / elapsed, total_bytes / 1e6


async def get_baseline():
    table = qualia.table('kv-cache-sprint-20261201')
    snapshot = await table.read()
    baseline = snapshot['rows'][snapshot['row_ids'].index('T-e27ddb9f006c')]
    return baseline


async def record(result, diagnostics):
    parity_diagnostics = [diagnostics['direct_nll'], diagnostics['cached_nll'], diagnostics['no_eviction_max_logit_diff'], diagnostics['post_eviction_chunk_step_mean_diff'], diagnostics['post_eviction_chunk_step_max_diff']]
    print('Parity evidence:', await qualia.add_evidence('parity_diagnostics', description='Direct and no-eviction cached NLL, max logit difference, then mean and max post-eviction chunk versus tokenwise logit differences'), flush=True)
    table = qualia.table('kv-cache-sprint-20261201')
    receipt = await table.write([result], row_ids=[TASK])
    print('Table receipt:', receipt, flush=True)
    for field in ['ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct']:
        print('Output binding:', field, await table.bind_output(TASK, field, row_ids=[TASK], columns=[field]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    check_indices()
    baseline = asyncio.run(get_baseline())
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    assert samples.shape == (15, 4096)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    with torch.inference_mode():
        diagnostics = check_model(model, samples[0])
        if args.smoke:
            return
        decode(model, samples[0])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        ppl, count = evaluate_ppl(model, samples)
        timings = [decode(model, samples[0]) for _ in range(3)]
        duration = time.perf_counter() - start
        if duration > 180:
            raise RuntimeError(f'Evaluation exceeded 180s budget: {duration:.1f}s')
        throughput = statistics.median(x[0] for x in timings)
        kv_mb = max(x[1] for x in timings)
        result = {'ppl': float(ppl), 'tokens_per_sec': float(throughput), 'peak_vram_gb': float(torch.cuda.max_memory_allocated() / 1e9), 'peak_reserved_vram_gb': float(torch.cuda.max_memory_reserved() / 1e9), 'kv_cache_mb': float(kv_mb), 'ppl_degradation_pct': float(100 * (ppl / baseline['ppl'] - 1)), 'compression_ratio': float(baseline['kv_cache_mb'] / kv_mb), 'speedup': float(throughput / baseline['tokens_per_sec']), 'layer': 1, 'approach': '4 sink + 2044 recent'}
    diagnostics.update(n_scored_tokens=count, elapsed_seconds=duration, decode_tokens_per_sec=[x[0] for x in timings], retained_slots=BUDGET, chunk_size=CHUNK)
    print('Result:', result, '\nDiagnostics:', diagnostics, flush=True)
    output = ROOT / 'experiments' / f'{TASK}_results.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    (ROOT / 'experiments' / f'{TASK}_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    asyncio.run(record(result, diagnostics))


if __name__ == '__main__':
    main()
