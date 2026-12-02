"""Paired, alternating decode timings for the existing dynamic and static caches."""
import argparse
import asyncio
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import qualia
import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM

ROOT = Path('kv_cache_sprint')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))
import benchmark
import static_cache

TASK = 'T-5a49c9655f28'
COLUMNS = ['pair', 'dynamic_tokens_per_sec', 'static_tokens_per_sec', 'speedup', 'record_type']


def gpu_processes():
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True)
    return [line.strip() for line in output.splitlines() if line.strip()]


def write_csv(path, records):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    with path.open(newline='') as handle:
        assert len(list(csv.DictReader(handle))) == len(records)


async def record(records, diagnostics):
    table = qualia.table('kv-cache-sprint-paired-timing', title='Paired static and dynamic decode throughput')
    row_ids = [f'{TASK}:pair-{r["pair"]}' for r in records[:-1]] + [f'{TASK}:summary']
    print('Table receipt:', await table.write(records, row_ids=row_ids), flush=True)
    print('Output binding:', await table.bind_output(TASK, 'median_paired_speedup', row_ids=[row_ids[-1]], columns=['speedup']), flush=True)
    timing_order = diagnostics['timing_order']
    print('Order evidence:', await qualia.add_evidence('timing_order', description='Timing order for each paired decode repetition'), flush=True)
    cpu_threads = diagnostics['torch_cpu_threads']
    print('Thread evidence:', await qualia.add_evidence('cpu_threads', description='PyTorch CPU thread count for paired timing'), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    print('Upstream static:', asyncio.run(qualia.get_outputs('T-23cdb8094265')), flush=True)
    print('Upstream matched sink:', asyncio.run(qualia.get_outputs('T-7e6697253de2')), flush=True)
    processes_before = gpu_processes()
    print('GPU processes before loading:', processes_before, flush=True)
    if processes_before:
        raise RuntimeError('GPU is not exclusive before model load')
    assert 'OMP_NUM_THREADS' not in os.environ and 'MKL_NUM_THREADS' not in os.environ
    assert torch.get_num_threads() == 8
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    samples = torch.load(ROOT / 'validation_tokens.pt', weights_only=True).cuda()
    assert samples.shape == (15, 4096)
    prompt = samples[0, :512] if args.smoke else samples[0]
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    loaded_processes = gpu_processes()
    print('GPU processes after loading:', loaded_processes, flush=True)
    assert len(loaded_processes) == 1
    benchmark_pid = loaded_processes[0].split(',')[0].strip()
    started = time.perf_counter()
    with torch.inference_mode():
        checks = static_cache.check_model(model, samples[0], 512)
        checks['causal_max_diff'] = static_cache.check_causality(model, samples[0])
        print('Parity and causality:', checks, flush=True)
        print('Warmup dynamic:', benchmark.decode(model, prompt), flush=True)
        print('Warmup static:', static_cache.decode(model, prompt), flush=True)
        records, orders = [], []
        for pair in tqdm(range(1, 3 if args.smoke else 7), desc='Paired decodes'):
            if time.perf_counter() - started > 180:
                raise TimeoutError('Paired evaluation exceeded 180 seconds')
            active = gpu_processes()
            if len(active) != 1 or active[0].split(',')[0].strip() != benchmark_pid:
                raise RuntimeError(f'Unexpected GPU process during timing: {active}')
            order = ['dynamic', 'static'] if pair % 2 else ['static', 'dynamic']
            speeds = {}
            for policy in order:
                decode = benchmark.decode if policy == 'dynamic' else static_cache.decode
                speed, kv_mb = decode(model, prompt)
                assert speed > 0 and kv_mb > 0
                speeds[policy] = speed
            orders.append(' then '.join(order))
            row = {'pair': pair, 'dynamic_tokens_per_sec': float(speeds['dynamic']),
                   'static_tokens_per_sec': float(speeds['static']),
                   'speedup': float(speeds['static'] / speeds['dynamic']), 'record_type': 'pair'}
            records.append(row)
            print('Pair:', row, 'order:', orders[-1], flush=True)
    elapsed = time.perf_counter() - started
    if elapsed > 180:
        raise TimeoutError('Paired evaluation exceeded 180 seconds')
    summary = {'pair': 0, 'dynamic_tokens_per_sec': float(statistics.median(r['dynamic_tokens_per_sec'] for r in records)),
               'static_tokens_per_sec': float(statistics.median(r['static_tokens_per_sec'] for r in records)),
               'speedup': float(statistics.median(r['speedup'] for r in records)), 'record_type': 'summary'}
    records.append(summary)
    output_path = ROOT / 'experiments' / ('paired_timing_smoke.csv' if args.smoke else 'paired_timing.csv')
    write_csv(output_path, records)
    diagnostics = {'timing_order': orders, 'torch_cpu_threads': torch.get_num_threads(),
                   'gpu_processes_before': processes_before, 'gpu_processes_after': gpu_processes(),
                   'elapsed_seconds': elapsed, 'prompt_tokens': prompt.numel(), 'steps': benchmark.DECODE_STEPS,
                   'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
                   'parity': checks, 'date_utc': datetime.now(timezone.utc).isoformat()}
    print('Summary:', summary, '\nDiagnostics:', diagnostics, flush=True)
    if args.smoke:
        output_path.unlink()
        return
    (ROOT / 'experiments' / f'{TASK}_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    asyncio.run(record(records, diagnostics))


if __name__ == '__main__':
    main()
