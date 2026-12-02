"""Full-attention INT8 KV benchmark on the campaign's fixed inputs."""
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

ROOT = Path('kv_cache_sprint')
sys.path.insert(0, str(ROOT))
from benchmark import forward_chunk, sync
from int8_cache import Int8Cache

TASK = 'T-ec8cda77b9f1'
CHUNK, STEPS, TIME_LIMIT = 256, 128, 180


def prefill(model, prompt):
    cache = Int8Cache()
    for start in range(0, prompt.numel(), CHUNK):
        out = forward_chunk(model, prompt[None, start:start + CHUNK], cache, start)
        assert out.past_key_values is cache
        assert cache.get_seq_length() == min(start + CHUNK, prompt.numel())
    return out.logits[:, -1].argmax(dim=-1, keepdim=True), cache


def validate_model(model, sample):
    ids = sample[:512]
    direct = model(input_ids=ids[None, :], use_cache=False).logits.float()
    cache = Int8Cache()
    pieces = []
    for start in range(0, ids.numel(), CHUNK):
        out = forward_chunk(model, ids[None, start:start + CHUNK], cache, start)
        assert out.past_key_values is cache and cache.get_seq_length() == start + CHUNK
        pieces.append(out.logits.float())
    quant = torch.cat(pieces, dim=1)
    labels = sample[1:513]
    direct_nll = F.cross_entropy(direct[0], labels).item()
    int8_nll = F.cross_entropy(quant[0], labels).item()
    assert abs(int8_nll - direct_nll) < 0.02, (direct_nll, int8_nll)
    assert all(layer[0].shape[-2] == 512 for layer in cache.layers)
    expected_bytes = sum(t.numel() * t.element_size() for layer in cache.layers for t in layer)
    assert cache.storage_bytes() == expected_bytes
    changed = ids.clone()
    changed[400:] = (changed[400:] + 1) % model.config.vocab_size
    changed_cache = Int8Cache()
    changed_pieces = []
    for start in range(0, 512, CHUNK):
        changed_out = forward_chunk(model, changed[None, start:start + CHUNK], changed_cache, start)
        changed_pieces.append(changed_out.logits.float())
    changed_logits = torch.cat(changed_pieces, dim=1)
    causal_error = (changed_logits[:, :400] - quant[:, :400]).abs().max().item()
    assert causal_error < 1e-4, causal_error
    # Compare multi-token append with tokenwise append at nonzero absolute positions.
    _, batch_cache = prefill(model, sample[:256])
    _, step_cache = prefill(model, sample[:256])
    batch_logits = forward_chunk(model, sample[None, 256:264], batch_cache, 256).logits.float()
    step_logits = []
    for pos in range(256, 264):
        step_out = forward_chunk(model, sample[None, pos:pos+1], step_cache, pos)
        step_logits.append(step_out.logits.float())
    step_logits = torch.cat(step_logits, dim=1)
    step_mean_error = (batch_logits - step_logits).abs().mean().item()
    step_max_error = (batch_logits - step_logits).abs().max().item()
    assert batch_cache.get_seq_length() == step_cache.get_seq_length() == 264
    assert step_mean_error < 0.02 and step_max_error < 0.5, (step_mean_error, step_max_error)
    diagnostics = {'direct_nll': direct_nll, 'int8_nll': int8_nll,
                   'max_logit_diff': (direct - quant).abs().max().item(),
                   'causality_max_diff': causal_error, 'chunk_step_mean_diff': step_mean_error,
                   'chunk_step_max_diff': step_max_error}
    print('Real-model checks:', diagnostics, flush=True)
    return diagnostics


def evaluate_ppl(model, samples, deadline):
    nll, count = 0.0, 0
    for sample in tqdm(samples, desc='Validation sequences'):
        cache = Int8Cache()
        for start in range(0, sample.numel() - 1, CHUNK):
            if time.perf_counter() > deadline:
                raise TimeoutError('Full evaluation exceeded 180 seconds')
            end = min(start + CHUNK, sample.numel() - 1)
            out = forward_chunk(model, sample[None, start:end], cache, start)
            target = sample[start + 1:end + 1]
            nll += F.cross_entropy(out.logits[0].float(), target, reduction='sum').item()
            count += target.numel()
            assert out.past_key_values is cache and cache.get_seq_length() == end
    return math.exp(nll / count), count


def decode(model, prompt, deadline, steps=STEPS):
    token, cache = prefill(model, prompt)
    sync()
    begin = time.perf_counter()
    for i in range(steps):
        if time.perf_counter() > deadline:
            raise TimeoutError('Full evaluation exceeded 180 seconds')
        out = forward_chunk(model, token, cache, prompt.numel() + i)
        assert out.past_key_values is cache
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    sync()
    elapsed = time.perf_counter() - begin
    assert cache.get_seq_length() == prompt.numel() + steps
    logical_bytes = sum(t.numel() * t.element_size() for layer in cache.layers for t in layer)
    assert cache.storage_bytes() == logical_bytes
    return steps / elapsed, cache.storage_bytes() / 1e6


async def read_inputs():
    table = qualia.table('kv-cache-sprint-20261201')
    snapshot = await table.read()
    predecessor = await qualia.get_outputs('T-a9d49402de93')
    print('Predecessor outputs:', predecessor, flush=True)
    return snapshot['rows'][snapshot['row_ids'].index('T-e27ddb9f006c')]


async def record(result, diagnostics):
    int8_model_checks = [diagnostics[k] for k in ('direct_nll', 'int8_nll', 'max_logit_diff', 'causality_max_diff', 'chunk_step_mean_diff', 'chunk_step_max_diff')]
    print('Check evidence:', await qualia.add_evidence('int8_model_checks', description='INT8 real-model direct and cached NLL, maximum logit difference, causality difference, and chunk-versus-step mean and maximum differences'), flush=True)
    table = qualia.table('kv-cache-sprint-20261201')
    print('Table receipt:', await table.write([result], row_ids=[TASK]), flush=True)
    for field in ['ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct']:
        print('Output binding:', field, await table.bind_output(TASK, field, row_ids=[TASK], columns=[field]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    baseline = asyncio.run(read_inputs())
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    assert samples.shape == (15, 4096)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    with torch.inference_mode():
        diagnostics = validate_model(model, samples[0])
        warm_prompt = samples[0, :512] if args.smoke else samples[0]
        decode(model, warm_prompt, float('inf'), 8 if args.smoke else STEPS)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sync()
        start = time.perf_counter()
        deadline = start + TIME_LIMIT
        eval_samples = samples[:1, :512] if args.smoke else samples
        ppl, count = evaluate_ppl(model, eval_samples, deadline)
        timings = [decode(model, warm_prompt, deadline, 8 if args.smoke else STEPS) for _ in range(1 if args.smoke else 3)]
        sync()
        duration = time.perf_counter() - start
        if duration > TIME_LIMIT:
            raise TimeoutError(f'Full evaluation exceeded 180 seconds: {duration:.1f}')
        assert count == (511 if args.smoke else 61425)
        throughput = statistics.median(x[0] for x in timings)
        kv_mb = max(x[1] for x in timings)
        result = {'ppl': float(ppl), 'tokens_per_sec': float(throughput), 'peak_vram_gb': float(torch.cuda.max_memory_allocated() / 1e9), 'peak_reserved_vram_gb': float(torch.cuda.max_memory_reserved() / 1e9), 'kv_cache_mb': float(kv_mb), 'ppl_degradation_pct': float(100 * (ppl / baseline['ppl'] - 1)), 'compression_ratio': float(baseline['kv_cache_mb'] / kv_mb), 'speedup': float(throughput / baseline['tokens_per_sec']), 'layer': 1, 'approach': 'Full attention INT8 KV'}
    diagnostics.update(n_scored_tokens=count, elapsed_seconds=duration, decode_tokens_per_sec=[x[0] for x in timings], chunk_size=CHUNK, torch_version=str(torch.__version__))
    print('Result:', result, '\nDiagnostics:', diagnostics, flush=True)
    if args.smoke:
        output = ROOT / 'experiments' / 'int8_smoke_results.csv'
    else:
        output = ROOT / 'experiments' / f'{TASK}_results.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    with output.open(newline='') as handle:
        saved_rows = list(csv.DictReader(handle))
    assert len(saved_rows) == 1 and float(saved_rows[0]['ppl']) == ppl
    if args.smoke:
        output.unlink()
        return
    (ROOT / 'experiments' / f'{TASK}_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    asyncio.run(record(result, diagnostics))


if __name__ == '__main__':
    main()
