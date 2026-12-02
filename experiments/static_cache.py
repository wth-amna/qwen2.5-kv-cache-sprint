"""Compare full preallocated and dynamic KV caches under the campaign protocol."""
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
from transformers.cache_utils import StaticCache

ROOT = Path('kv_cache_sprint')
sys.path.insert(0, str(ROOT))
from benchmark import forward_chunk, sync

TASK = 'T-23cdb8094265'
CHUNK, STEPS, CAPACITY = 256, 128, 4224


class LogicalStaticCache(StaticCache):
    """Static storage with the caller's explicit, contiguous logical length."""
    def __init__(self, config):
        super().__init__(config=config, batch_size=1, max_cache_len=CAPACITY,
                         device='cuda', dtype=torch.float16)
        self.logical_length = 0

    def get_seq_length(self, layer_idx=0):
        return self.logical_length


def forward_static(model, ids, cache, start):
    assert cache.logical_length == start
    pos = torch.arange(start, start + ids.shape[1], device=ids.device)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                cache_position=pos, position_ids=pos.unsqueeze(0))
    cache.logical_length = start + ids.shape[1]
    return out


def storage_bytes(cache):
    tensors = list(cache.key_cache) + list(cache.value_cache)
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(storages.values())


def prefill(model, prompt):
    cache = LogicalStaticCache(model.config)
    for start in range(0, prompt.numel(), CHUNK):
        out = forward_static(model, prompt[None, start:start + CHUNK], cache, start)
    return out.logits[:, -1].argmax(dim=-1, keepdim=True), cache


def decode(model, prompt):
    token, cache = prefill(model, prompt)
    sync()
    begin = time.perf_counter()
    for i in range(STEPS):
        out = forward_static(model, token, cache, prompt.numel() + i)
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    sync()
    seconds = time.perf_counter() - begin
    assert cache.logical_length == prompt.numel() + STEPS
    size = storage_bytes(cache)
    return STEPS / seconds, size / 1e6


def check_model(model, sample, length):
    cache = LogicalStaticCache(model.config)
    dynamic = None
    sums = [0.0, 0.0]
    count = 0
    comparisons = []
    direct = model(input_ids=sample[None, :512], use_cache=False).logits.float()
    direct_nll = F.cross_entropy(direct[0], sample[1:513]).item()
    direct_static_nll_sum = 0.0
    for start in range(0, length, CHUNK):
        end = min(start + CHUNK, length)
        ids = sample[None, start:end]
        static_out = forward_static(model, ids, cache, start)
        dynamic_out = forward_chunk(model, ids, dynamic, start)
        dynamic = dynamic_out.past_key_values
        labels = sample[start + 1:end + 1]
        static_logits, dynamic_logits = static_out.logits[0].float(), dynamic_out.logits[0].float()
        sums[0] += F.cross_entropy(static_logits, labels, reduction='sum').item()
        sums[1] += F.cross_entropy(dynamic_logits, labels, reduction='sum').item()
        if end <= 512:
            direct_static_nll_sum += F.cross_entropy(static_logits, labels, reduction='sum').item()
        count += end - start
        if start == 0 or end in (512, 1024, 2048, length):
            differences = (static_logits - dynamic_logits).abs()
            comparisons.append({'end': end, 'mean_logit_diff': differences.mean().item(),
                                'max_logit_diff': differences.max().item()})
            assert differences.mean().item() < 0.01 and differences.max().item() < 0.25
    static_nll, dynamic_nll = [x / count for x in sums]
    assert abs(static_nll - dynamic_nll) < 0.001
    assert abs(direct_nll - direct_static_nll_sum / 512) < 0.001
    assert cache.logical_length == length
    return {'direct_nll_512': direct_nll, 'static_nll_512': direct_static_nll_sum / 512,
            'static_nll': static_nll, 'dynamic_nll': dynamic_nll,
            'parity_positions': comparisons}


def check_causality(model, sample):
    first = LogicalStaticCache(model.config)
    second = LogicalStaticCache(model.config)
    for start in range(0, 512, CHUNK):
        forward_static(model, sample[None, start:start + CHUNK], first, start)
        forward_static(model, sample[None, start:start + CHUNK], second, start)
    ids = sample[None, 512:520]
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % model.config.vocab_size
    a = forward_static(model, ids, first, 512).logits[:, :4].float()
    b = forward_static(model, changed, second, 512).logits[:, :4].float()
    difference = (a - b).abs().max().item()
    assert difference < 0.001
    return difference


def evaluate_ppl(model, samples, deadline):
    total_nll, count = 0.0, 0
    for sample in tqdm(samples, desc='Validation sequences'):
        if time.perf_counter() >= deadline:
            raise TimeoutError('Evaluation exceeded 180-second budget')
        cache = LogicalStaticCache(model.config)
        for start in range(0, sample.numel() - 1, CHUNK):
            end = min(start + CHUNK, sample.numel() - 1)
            out = forward_static(model, sample[None, start:end], cache, start)
            total_nll += F.cross_entropy(out.logits[0].float(), sample[start + 1:end + 1], reduction='sum').item()
            count += end - start
        del cache, out
    return math.exp(total_nll / count), count


async def record(result, diagnostics):
    static_cache_cpu_threads = diagnostics['torch_cpu_threads']
    print('Thread evidence:', await qualia.add_evidence('static_cache_cpu_threads', description='PyTorch CPU thread count in static-cache benchmark'), flush=True)
    static_parity_nll = [diagnostics['direct_nll_512'], diagnostics['static_nll_512'], diagnostics['static_nll'], diagnostics['dynamic_nll'], diagnostics['causal_max_diff']]
    print('Parity evidence:', await qualia.add_evidence('static_parity_nll', description='Direct 512-token NLL, static 512-token NLL, static and dynamic NLL over 4095 positions, and causal-prefix maximum difference'), flush=True)
    table = qualia.table('kv-cache-sprint-20261201')
    print('Table receipt:', await table.write([result], row_ids=[TASK]), flush=True)
    for field in ['ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct']:
        print('Output binding:', field, await table.bind_output(TASK, field, row_ids=[TASK], columns=[field]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    snapshot = asyncio.run(qualia.table('kv-cache-sprint-20261201').read())
    baseline = snapshot['rows'][snapshot['row_ids'].index('T-e27ddb9f006c')]
    print('Upstream:', asyncio.run(qualia.get_outputs('T-547d118f0baf')), flush=True)
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    assert samples.shape == (15, 4096)
    print('CPU threads:', torch.get_num_threads(), flush=True)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    with torch.inference_mode():
        diagnostics = check_model(model, samples[0], 512 if args.smoke else 4095)
        diagnostics['causal_max_diff'] = check_causality(model, samples[0])
        print('Parity checks:', diagnostics, flush=True)
        if args.smoke:
            print('Smoke decode:', decode(model, samples[0, :512]), flush=True)
            return
        decode(model, samples[0])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        ppl, count = evaluate_ppl(model, samples, start + 180)
        assert count == 61425
        timings = [decode(model, samples[0]) for _ in range(3)]
        duration = time.perf_counter() - start
        if duration > 180:
            raise TimeoutError(f'Evaluation and decode exceeded 180 seconds: {duration:.1f}')
        throughput = statistics.median(x[0] for x in timings)
        kv_mb = max(x[1] for x in timings)
        result = {'ppl': float(ppl), 'tokens_per_sec': float(throughput),
                  'peak_vram_gb': float(torch.cuda.max_memory_allocated() / 1e9),
                  'peak_reserved_vram_gb': float(torch.cuda.max_memory_reserved() / 1e9),
                  'kv_cache_mb': float(kv_mb),
                  'ppl_degradation_pct': float(100 * (ppl / baseline['ppl'] - 1)),
                  'compression_ratio': float(baseline['kv_cache_mb'] / kv_mb),
                  'speedup': float(throughput / baseline['tokens_per_sec']),
                  'layer': 1, 'approach': 'Full preallocated static KV cache'}
    diagnostics.update(n_scored_tokens=count, elapsed_seconds=duration,
                       decode_tokens_per_sec=[x[0] for x in timings], capacity=CAPACITY,
                       chunk_size=CHUNK, torch_version=torch.__version__,
                       transformers_version=transformers.__version__, torch_cpu_threads=torch.get_num_threads())
    print('Result:', result, '\nDiagnostics:', diagnostics, flush=True)
    with (ROOT / 'experiments' / f'{TASK}_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    (ROOT / 'experiments' / f'{TASK}_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    asyncio.run(record(result, diagnostics))


if __name__ == '__main__':
    main()
