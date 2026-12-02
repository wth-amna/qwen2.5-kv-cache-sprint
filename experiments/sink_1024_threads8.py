"""Repeat the 1,024-slot sink-window benchmark with eight CPU threads."""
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
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

ROOT = Path('kv_cache_sprint')
sys.path.insert(0, str(ROOT))
from benchmark import cache_bytes, forward_chunk, sync

TASK = 'T-7e6697253de2'
SINK, RECENT, BUDGET, CHUNK, STEPS = 4, 1020, 1024, 256, 128


def evict(cache):
    if cache.get_seq_length() > BUDGET:
        for layer in range(len(cache.key_cache)):
            cache.key_cache[layer] = torch.cat((cache.key_cache[layer][..., :SINK, :], cache.key_cache[layer][..., -RECENT:, :]), dim=-2)
            cache.value_cache[layer] = torch.cat((cache.value_cache[layer][..., :SINK, :], cache.value_cache[layer][..., -RECENT:, :]), dim=-2)
    return cache


def check_indices():
    cache = DynamicCache()
    expected = []
    for start, n in [(i, CHUNK) for i in range(0, 4096, CHUNK)] + [(i, 1) for i in range(4096, 4128)]:
        new = torch.arange(start, start + n, dtype=torch.float32).view(1, 1, n, 1)
        cache.update(new, new + 10000, 0)
        expected.extend(range(start, start + n))
        cache = evict(cache)
        if len(expected) > BUDGET:
            expected = expected[:SINK] + expected[-RECENT:]
        assert cache.key_cache[0].flatten().tolist() == expected
        assert cache.value_cache[0].flatten().tolist() == [x + 10000 for x in expected]
        assert cache.get_seq_length() <= BUDGET
        for tensor in (cache.key_cache[0], cache.value_cache[0]):
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    assert expected == list(range(SINK)) + list(range(4128 - RECENT, 4128))
    print('Index test passed; retained four sink tokens and 1020 recent tokens.', flush=True)


def prefill(model, prompt):
    cache = None
    for start in range(0, prompt.numel(), CHUNK):
        out = forward_chunk(model, prompt[None, start:start + CHUNK], cache, start)
        cache = evict(out.past_key_values)
    return out.logits[:, -1].argmax(dim=-1, keepdim=True), cache


def check_model(model, sample):
    ids = sample[:512]
    direct = model(input_ids=ids[None, :], use_cache=False).logits.float()
    cache, pieces = None, []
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
    start = 1280
    _, cache = prefill(model, sample[:start])
    assert cache.get_seq_length() == BUDGET
    seq_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
    batch_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
    altered_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
    chunk_ids = sample[None, start:start + 8]
    chunk = forward_chunk(model, chunk_ids, batch_cache, start).logits.float()
    altered_ids = chunk_ids.clone()
    altered_ids[0, 4:] = (altered_ids[0, 4:] + 1) % model.config.vocab_size
    altered = forward_chunk(model, altered_ids, altered_cache, start).logits.float()
    causal_diff = (chunk[:, :4] - altered[:, :4]).abs().max().item()
    assert causal_diff < 1e-3, causal_diff
    seq = []
    for pos in range(start, start + 8):
        out = forward_chunk(model, sample[None, pos:pos + 1], seq_cache, pos)
        seq_cache = out.past_key_values
        seq.append(out.logits.float())
    stepwise = torch.cat(seq, dim=1)
    max_chunk_diff = (chunk - stepwise).abs().max().item()
    mean_chunk_diff = (chunk - stepwise).abs().mean().item()
    assert mean_chunk_diff < 0.01 and max_chunk_diff < 0.15, (mean_chunk_diff, max_chunk_diff)
    for tensor in list(cache.key_cache) + list(cache.value_cache):
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    diagnostics = dict(direct_nll=direct_nll.item(), cached_nll=cached_nll.item(), no_eviction_max_logit_diff=max_parity_diff, post_eviction_chunk_step_mean_diff=mean_chunk_diff, post_eviction_chunk_step_max_diff=max_chunk_diff, post_eviction_causal_max_diff=causal_diff)
    print('Parity diagnostics:', diagnostics, flush=True)
    return diagnostics


def evaluate_ppl(model, samples, start_time):
    nll, count = 0.0, 0
    for sample in tqdm(samples, desc='Validation sequences'):
        cache = None
        for start in range(0, sample.numel() - 1, CHUNK):
            if time.perf_counter() - start_time > 180:
                raise TimeoutError('Evaluation exceeded 180 seconds')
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
    for task_id in ('T-a9d49402de93', 'T-5af597c23d73'):
        print('Upstream outputs:', task_id, await qualia.get_outputs(task_id), flush=True)
    snapshot = await qualia.table('kv-cache-sprint-20261201').read()
    return snapshot['rows'][snapshot['row_ids'].index('T-e27ddb9f006c')]


async def record(result, diagnostics):
    parity_diagnostics = [diagnostics['direct_nll'], diagnostics['cached_nll'], diagnostics['no_eviction_max_logit_diff'], diagnostics['post_eviction_chunk_step_mean_diff'], diagnostics['post_eviction_chunk_step_max_diff'], diagnostics['post_eviction_causal_max_diff']]
    print('Parity evidence:', await qualia.add_evidence('parity_diagnostics', description='Direct and no-eviction cached NLL, maximum logit difference, post-eviction chunk-versus-tokenwise mean and maximum differences, and causal-prefix maximum difference'), flush=True)
    table = qualia.table('kv-cache-sprint-20261201')
    print('Table receipt:', await table.write([result], row_ids=[TASK]), flush=True)
    for field in ['ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct']:
        print('Output binding:', field, await table.bind_output(TASK, field, row_ids=[TASK], columns=[field]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    print('PyTorch CPU threads:', torch.get_num_threads(), flush=True)
    assert torch.get_num_threads() == 8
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
        ppl, count = evaluate_ppl(model, samples, start)
        timings = [decode(model, samples[0]) for _ in range(3)]
        duration = time.perf_counter() - start
        if duration > 180:
            raise TimeoutError(f'Evaluation exceeded 180s budget: {duration:.1f}s')
        throughput = statistics.median(x[0] for x in timings)
        kv_mb = max(x[1] for x in timings)
        result = {'ppl': float(ppl), 'tokens_per_sec': float(throughput), 'peak_vram_gb': float(torch.cuda.max_memory_allocated() / 1e9), 'peak_reserved_vram_gb': float(torch.cuda.max_memory_reserved() / 1e9), 'kv_cache_mb': float(kv_mb), 'ppl_degradation_pct': float(100 * (ppl / baseline['ppl'] - 1)), 'compression_ratio': float(baseline['kv_cache_mb'] / kv_mb), 'speedup': float(throughput / baseline['tokens_per_sec']), 'layer': 3, 'approach': '4 sink + 1020 recent (8 CPU threads)'}
    diagnostics.update(n_scored_tokens=count, elapsed_seconds=duration, decode_tokens_per_sec=[x[0] for x in timings], retained_slots=BUDGET, chunk_size=CHUNK, torch_version=torch.__version__, transformers_version=transformers.__version__, torch_cpu_threads=torch.get_num_threads())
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
