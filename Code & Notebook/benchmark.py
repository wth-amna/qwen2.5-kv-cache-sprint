"""Reproducible baseline and cache-policy benchmark on fixed validation tokens."""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

ROOT = Path('kv_cache_sprint')
CHUNK = 256
DECODE_STEPS = 128

def sync():
    torch.cuda.synchronize()

def cache_bytes(cache):
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                for pair in cache.to_legacy_cache() for t in pair}
    return sum(storages.values())

def forward_chunk(model, ids, cache, start):
    n = ids.shape[1]
    past_length = 0 if cache is None else cache.get_seq_length()
    position_ids = torch.arange(start, start + n, device=ids.device).unsqueeze(0)
    cache_position = torch.arange(past_length, past_length + n, device=ids.device)
    return model(input_ids=ids, past_key_values=cache, use_cache=True,
                 position_ids=position_ids, cache_position=cache_position)

def evaluate_ppl(model, samples):
    total_nll, count = 0.0, 0
    for sample in tqdm(samples, desc='Validation sequences'):
        cache = None
        for start in range(0, sample.numel() - 1, CHUNK):
            end = min(start + CHUNK, sample.numel() - 1)
            out = forward_chunk(model, sample[None, start:end], cache, start)
            target = sample[start + 1:end + 1]
            total_nll += F.cross_entropy(out.logits[0].float(), target, reduction='sum').item()
            count += target.numel()
            cache = out.past_key_values
        del cache, out
    return math.exp(total_nll / count), count

def prefill(model, prompt):
    cache = None
    for start in range(0, prompt.numel(), CHUNK):
        out = forward_chunk(model, prompt[None, start:start + CHUNK], cache, start)
        cache = out.past_key_values
    return out.logits[:, -1].argmax(dim=-1, keepdim=True), cache

def decode(model, prompt):
    next_token, cache = prefill(model, prompt)
    sync()
    begin = time.perf_counter()
    for i in range(DECODE_STEPS):
        out = forward_chunk(model, next_token, cache, prompt.numel() + i)
        cache = out.past_key_values
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    sync()
    elapsed = time.perf_counter() - begin
    return DECODE_STEPS / elapsed, cache_bytes(cache) / 1e6

def check_cache(model, sample):
    inputs = sample[:-1]
    direct = model(input_ids=inputs[None, :], use_cache=False).logits
    cache, direct_nll, cached_nll, max_logit_error = None, 0.0, 0.0, 0.0
    for start in range(0, inputs.numel(), CHUNK):
        end = min(start + CHUNK, inputs.numel())
        out = forward_chunk(model, inputs[None, start:end], cache, start)
        cache = out.past_key_values
        expected = direct[0, start:end].float()
        actual = out.logits[0].float()
        labels = sample[start + 1:end + 1]
        direct_nll += F.cross_entropy(expected, labels, reduction='sum').item()
        cached_nll += F.cross_entropy(actual, labels, reduction='sum').item()
        max_logit_error = max(max_logit_error, (expected - actual).abs().max().item())
    direct_loss = direct_nll / inputs.numel()
    cached_loss = cached_nll / inputs.numel()
    print(f'Cache validation ({inputs.numel()} positions): direct_nll={direct_loss:.8f}, cached_nll={cached_loss:.8f}, max_logit_diff={max_logit_error:.6f}', flush=True)
    if abs(direct_loss - cached_loss) > 1e-3:
        raise ValueError('Cached and direct NLL differ by more than 1e-3')
    return direct_loss, cached_loss, max_logit_error

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    print('Loading pinned model', flush=True)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    start_time = time.perf_counter()
    with torch.inference_mode():
        direct_loss, cached_loss, max_diff = check_cache(model, samples[0, :512] if args.smoke else samples[0])
        torch.cuda.empty_cache()
        warm_prompt = samples[0, :512] if args.smoke else samples[0]
        decode(model, warm_prompt)
        torch.cuda.reset_peak_memory_stats()
        if args.smoke:
            ppl, n_tokens = evaluate_ppl(model, samples[:1, :512])
            throughput, kv_mb = decode(model, warm_prompt)
        else:
            ppl, n_tokens = evaluate_ppl(model, samples)
            timings = [decode(model, samples[0]) for _ in range(3)]
            throughput = statistics.median(t[0] for t in timings)
            kv_mb = max(t[1] for t in timings)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
    result = {'ppl': ppl, 'tokens_per_sec': throughput, 'peak_vram_gb': peak_gb,
              'peak_reserved_vram_gb': peak_reserved_gb, 'kv_cache_mb': kv_mb, 'ppl_degradation_pct': 0.0, 'compression_ratio': 1.0,
              'speedup': 1.0, 'layer': 0, 'approach': 'Full KV cache'}
    diagnostics = {'n_scored_tokens': n_tokens, 'direct_nll': direct_loss, 'cached_nll': cached_loss,
                   'max_logit_diff': max_diff, 'elapsed_seconds': time.perf_counter() - start_time}
    print('Result:', result, '\nDiagnostics:', diagnostics, flush=True)
    if args.smoke:
        return
    with (ROOT / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    (ROOT / 'baseline_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    import asyncio
    import qualia
    async def record():
        table = qualia.table('kv-cache-sprint-20261201', title='KV cache benchmark results')
        task = 'T-e27ddb9f006c'
        receipt = await table.write([result], row_ids=[task])
        print('Table receipt:', receipt, flush=True)
        for field in ['ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct']:
            print('Output binding:', field, await table.bind_output(task, field, row_ids=[task], columns=[field]), flush=True)
    asyncio.run(record())

if __name__ == '__main__':
    main()
