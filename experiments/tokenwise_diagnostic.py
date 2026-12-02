"""Compare cache eviction frequencies on one fixed validation block."""
import argparse
import asyncio
import csv
import json
import math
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
from experiments.sink_1792 import BUDGET, check_indices, check_model, evict

TASK = 'T-a12beb1ce3b5'
CSV = ROOT / 'experiments/tokenwise_diagnostic.csv'
PARTIAL = ROOT / 'experiments/tokenwise_diagnostic_partial.json'
FIELDS = ['method', 'ppl', 'degradation_pct', 'n_scored_tokens', 'elapsed_seconds']


def evaluate(model, sample, chunk_size, do_evict, max_seconds=None):
    total_nll, count, cache = 0.0, 0, None
    sync()
    started = time.perf_counter()
    with tqdm(total=sample.numel() - 1, desc=f'{"evict" if do_evict else "full"} chunk {chunk_size}', unit='token') as bar:
        for start in range(0, sample.numel() - 1, chunk_size):
            if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                break
            end = min(start + chunk_size, sample.numel() - 1)
            out = forward_chunk(model, sample[None, start:end], cache, start)
            labels = sample[start + 1:end + 1]
            total_nll += F.cross_entropy(out.logits[0].float(), labels, reduction='sum').item()
            count += labels.numel()
            cache = evict(out.past_key_values) if do_evict else out.past_key_values
            if do_evict:
                assert cache.get_seq_length() <= BUDGET
            bar.update(labels.numel())
    sync()
    elapsed = time.perf_counter() - started
    return {'nll': total_nll, 'n_scored_tokens': count, 'elapsed_seconds': elapsed}


def save_csv(records):
    with CSV.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


async def main(smoke):
    for upstream in ('T-46fc967c1b63', 'T-e24f88f6571a'):
        print('Upstream outputs:', upstream, await qualia.get_outputs(upstream), flush=True)
    assert torch.get_num_threads() == 8, torch.get_num_threads()
    check_indices()
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    assert samples.shape == (15, 4096)
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    with torch.inference_mode():
        if smoke:
            small = samples[0, :17]
            full = evaluate(model, small, 16, False)
            step = evaluate(model, small, 1, True)
            assert full['n_scored_tokens'] == step['n_scored_tokens'] == 16
            assert abs(full['nll'] - step['nll']) / 16 < 0.001, (full, step)
            print('Smoke test passed: exact targets and no-eviction loss parity.', flush=True)
            return
        check_model(model, samples[0])
        sample = samples[0]
        table = qualia.table('kv-cache-tokenwise-diagnostic', title='Tokenwise eviction diagnostic')
        records = []
        baseline_ppl = None
        for method, chunk, evict_enabled, limit in [('baseline', 256, False, None), ('chunk_256', 256, True, None), ('tokenwise', 1, True, 180.0)]:
            result = evaluate(model, sample, chunk, evict_enabled, limit)
            print('Raw evaluation:', method, result, flush=True)
            if result['n_scored_tokens'] != sample.numel() - 1:
                PARTIAL.write_text(json.dumps({'method': method, 'nll': result['nll'], 'n_scored_tokens': result['n_scored_tokens'], 'elapsed_seconds': result['elapsed_seconds'], 'expected_tokens': sample.numel() - 1, 'status': 'incomplete'}, indent=2) + '\n')
                print('Evaluation incomplete; partial PPL deliberately not computed.', flush=True)
                break
            ppl = math.exp(result['nll'] / result['n_scored_tokens'])
            if baseline_ppl is None:
                baseline_ppl = ppl
            row = {'method': method, 'ppl': float(ppl), 'degradation_pct': float(100 * (ppl / baseline_ppl - 1)), 'n_scored_tokens': int(result['n_scored_tokens']), 'elapsed_seconds': float(result['elapsed_seconds'])}
            records.append(row)
            save_csv(records)
            receipt = await table.write([row], row_ids=[f'{TASK}:{method}'])
            print('Table receipt:', receipt, flush=True)
            if method == 'tokenwise':
                print('Output binding:', await table.bind_output(TASK, 'tokenwise_ppl', row_ids=[f'{TASK}:{method}'], columns=['ppl']), flush=True)
        print('Completed rows:', records, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    asyncio.run(main(parser.parse_args().smoke))
