"""H2O-inspired attention-mass eviction on the campaign's fixed inputs."""
import argparse
import asyncio
import csv
import gc
import json
import math
import os
import signal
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
from benchmark import forward_chunk, sync
from attention_policy import AttentionPolicy

TASK = 'T-24b029a887ed'
CHUNK, STEPS, BUDGET = 256, 128, 2048


def storage_bytes(cache, policy):
    tensors = [t for pair in cache.to_legacy_cache() for t in pair] + [policy.scores, policy.positions]
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors if t is not None}
    return sum(storages.values())


def prefill(model, prompt, policy):
    cache = None
    for start in range(0, prompt.numel(), CHUNK):
        out = policy.step(prompt[None, start:start + CHUNK], cache, start)
        cache = out.past_key_values
    return out.logits[:, -1].argmax(dim=-1, keepdim=True), cache


def check_model(model, sample):
    ids = sample[:512]
    direct = model(input_ids=ids[None], use_cache=False).logits.float()
    baseline_cache, policy_cache = None, None
    plain_logits = []
    for start in range(0, 512, CHUNK):
        plain = forward_chunk(model, ids[None, start:start + CHUNK], baseline_cache, start)
        baseline_cache = plain.past_key_values
        plain_logits.append(plain.logits.float())
    policy = AttentionPolicy(model)
    max_policy_diff, max_score_diff = 0.0, 0.0
    nll_sum = 0.0
    try:
        for start in range(0, 512, CHUNK):
            batch = ids[None, start:start + CHUNK]
            actual = policy.step(batch, policy_cache, start)
            policy_cache = actual.past_key_values
            max_policy_diff = max(max_policy_diff, (plain_logits[start // CHUNK] - actual.logits.float()).abs().max().item())
            nll_sum += F.cross_entropy(actual.logits[0].float(), sample[start + 1:start + CHUNK + 1], reduction='sum').item()
        cached_nll = nll_sum / 512
        direct_nll = F.cross_entropy(direct[0], sample[1:513]).item()
        assert abs(direct_nll - cached_nll) < 1e-3
        assert max_policy_diff == 0.0
        first_scores = policy.scores.clone()
    finally:
        policy.close()
    del direct, baseline_cache, policy_cache, plain, actual
    repeat = AttentionPolicy(model)
    try:
        cache = None
        for start in range(0, 512, CHUNK):
            out = repeat.step(ids[None, start:start + CHUNK], cache, start)
            cache = out.past_key_values
        max_score_diff = (first_scores - repeat.scores).abs().max().item()
        assert max_score_diff == 0.0
    finally:
        repeat.close()
    del cache, out, first_scores
    policy = AttentionPolicy(model)
    try:
        _, cache = prefill(model, sample[:2304], policy)
        assert cache.get_seq_length() == BUDGET
        assert policy.positions[:4].tolist() == [0, 1, 2, 3]
        assert policy.positions[-512:].tolist() == list(range(1792, 2304))
        assert torch.all(policy.positions[1:] > policy.positions[:-1]).item()
        policy.close()
        batch_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
        seq_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
        chunk = forward_chunk(model, sample[None, 2304:2312], batch_cache, 2304).logits.float()
        outputs = []
        for pos in range(2304, 2312):
            out = forward_chunk(model, sample[None, pos:pos + 1], seq_cache, pos)
            seq_cache = out.past_key_values
            outputs.append(out.logits.float())
        diff = (chunk - torch.cat(outputs, dim=1)).abs()
        mean_diff, max_diff = diff.mean().item(), diff.max().item()
        assert mean_diff < 0.01 and max_diff < 0.15, (mean_diff, max_diff)
        altered = sample[None, 2304:2312].clone()
        altered[:, 4:] = (altered[:, 4:] + 1) % model.config.vocab_size
        other_cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
        causal = forward_chunk(model, altered, other_cache, 2304).logits.float()
        causal_diff = (causal[:, :4] - chunk[:, :4]).abs().max().item()
        assert causal_diff == 0.0
    finally:
        policy.close()
    return {'direct_nll': direct_nll, 'policy_nll': cached_nll,
            'hook_invariance_max_logit_diff': max_policy_diff,
            'score_repeat_max_diff': max_score_diff,
            'post_eviction_chunk_step_mean_diff': mean_diff,
            'post_eviction_chunk_step_max_diff': max_diff,
            'causal_prefix_max_diff': causal_diff}


def evaluate(model, samples):
    nll, count = 0.0, 0
    for sample in tqdm(samples, desc='Validation sequences'):
        policy = AttentionPolicy(model)
        try:
            cache = None
            for start in range(0, sample.numel() - 1, CHUNK):
                end = min(start + CHUNK, sample.numel() - 1)
                out = policy.step(sample[None, start:end], cache, start)
                cache = out.past_key_values
                target = sample[start + 1:end + 1]
                nll += F.cross_entropy(out.logits[0].float(), target, reduction='sum').item()
                count += target.numel()
            assert cache.get_seq_length() <= BUDGET
        finally:
            policy.close()
    return math.exp(nll / count), count


def decode(model, prompt):
    policy = AttentionPolicy(model)
    try:
        token, cache = prefill(model, prompt, policy)
        sync()
        begin = time.perf_counter()
        for i in range(STEPS):
            out = policy.step(token, cache, prompt.numel() + i)
            cache = out.past_key_values
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        sync()
        elapsed = time.perf_counter() - begin
        assert cache.get_seq_length() == BUDGET
        assert policy.positions.numel() == BUDGET
        return STEPS / elapsed, storage_bytes(cache, policy) / 1e6
    finally:
        policy.close()


async def get_baseline():
    snapshot = await qualia.table('kv-cache-sprint-20261201').read()
    return snapshot['rows'][snapshot['row_ids'].index('T-e27ddb9f006c')]


async def record(result):
    table = qualia.table('kv-cache-sprint-20261201')
    print('Table receipt:', await table.write([result], row_ids=[TASK]), flush=True)
    for field in ('ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct'):
        print('Output binding:', field, await table.bind_output(TASK, field, row_ids=[TASK], columns=[field]), flush=True)


def timeout_handler(signum, frame):
    raise TimeoutError('Full evaluation exceeded the enforceable 180-second wall-clock budget')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    assert os.environ.get('OMP_NUM_THREADS') is None and os.environ.get('MKL_NUM_THREADS') is None
    assert torch.get_num_threads() == 8, torch.get_num_threads()
    baseline = asyncio.run(get_baseline())
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    assert samples.shape == (15, 4096)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    with torch.inference_mode():
        diagnostics = check_model(model, samples[0])
        print('Model checks:', diagnostics, flush=True)
        if args.smoke:
            start = time.perf_counter()
            pilot_ppl, pilot_count = evaluate(model, samples[:1])
            sync()
            pilot_s = time.perf_counter() - start
            print(f'Pilot: 1 sequence, {pilot_count} tokens, ppl={pilot_ppl:.6f}, elapsed={pilot_s:.3f}s; 15-sequence estimate={15 * pilot_s:.1f}s (excludes decode)', flush=True)
            (ROOT / 'experiments' / f'{TASK}_smoke.json').write_text(json.dumps(dict(diagnostics, pilot_seconds=pilot_s, pilot_tokens=pilot_count), indent=2) + '\n')
            return
        decode(model, samples[0])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, 180)
        start = time.perf_counter()
        try:
            ppl, count = evaluate(model, samples)
            assert count == 61425
            timings = [decode(model, samples[0]) for _ in range(3)]
            sync()
            elapsed = time.perf_counter() - start
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        assert elapsed <= 180
        throughput = statistics.median(t[0] for t in timings)
        kv_mb = max(t[1] for t in timings)
        result = {'ppl': float(ppl), 'tokens_per_sec': float(throughput),
                  'peak_vram_gb': float(torch.cuda.max_memory_allocated() / 1e9),
                  'peak_reserved_vram_gb': float(torch.cuda.max_memory_reserved() / 1e9),
                  'kv_cache_mb': float(kv_mb), 'ppl_degradation_pct': float(100 * (ppl / baseline['ppl'] - 1)),
                  'compression_ratio': float(baseline['kv_cache_mb'] / kv_mb),
                  'speedup': float(throughput / baseline['tokens_per_sec']), 'layer': 1,
                  'approach': 'Attention mass: 4 sink + 1532 scored + 512 recent'}
    diagnostics.update(n_scored_tokens=count, elapsed_seconds=elapsed,
                       decode_tokens_per_sec=[t[0] for t in timings], retained_slots=BUDGET,
                       chunk_size=CHUNK, torch_version=torch.__version__,
                       transformers_version=transformers.__version__, torch_cpu_threads=torch.get_num_threads())
    print('Result:', result, '\nDiagnostics:', diagnostics, flush=True)
    with (ROOT / 'experiments' / f'{TASK}_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    (ROOT / 'experiments' / f'{TASK}_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    asyncio.run(record(result))


if __name__ == '__main__':
    main()
