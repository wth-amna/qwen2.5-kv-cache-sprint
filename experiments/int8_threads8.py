"""Repeat the existing INT8 benchmark with baseline-matched CPU threads."""
import argparse
import asyncio
import csv
import gc
import json
import os
import statistics
import time
from pathlib import Path

import qualia
import torch
import transformers
from transformers import AutoModelForCausalLM
from int8_benchmark import CHUNK, STEPS, TIME_LIMIT, decode, evaluate_ppl, sync, validate_model

ROOT = Path('kv_cache_sprint')
TASK = 'T-5af597c23d73'


async def read_comparison():
    table = qualia.table('kv-cache-sprint-20261201')
    snapshot = await table.read()
    for task_id in ('T-46fc967c1b63', 'T-ec8cda77b9f1'):
        print('Upstream outputs:', task_id, await qualia.get_outputs(task_id), flush=True)
    return snapshot['rows'][snapshot['row_ids'].index('T-e27ddb9f006c')]


async def record(result, diagnostics):
    int8_threads8_checks = [diagnostics[k] for k in ('direct_nll', 'int8_nll', 'max_logit_diff', 'causality_max_diff', 'chunk_step_mean_diff', 'chunk_step_max_diff')]
    print('Model checks evidence:', await qualia.add_evidence('int8_threads8_checks', description='Thread-matched INT8 direct and cached NLL, maximum logit difference, causality difference, and chunk-versus-step mean and maximum differences'), flush=True)
    int8_cpu_threads = diagnostics['cpu_threads']
    print('CPU threads evidence:', await qualia.add_evidence('int8_cpu_threads', description='PyTorch CPU thread count in the matched-thread INT8 benchmark'), flush=True)
    table = qualia.table('kv-cache-sprint-20261201')
    print('Table receipt:', await table.write([result], row_ids=[TASK]), flush=True)
    for field in ('ppl', 'tokens_per_sec', 'peak_vram_gb', 'kv_cache_mb', 'ppl_degradation_pct'):
        print('Output binding:', field, await table.bind_output(TASK, field, row_ids=[TASK], columns=[field]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    assert 'OMP_NUM_THREADS' not in os.environ and 'MKL_NUM_THREADS' not in os.environ
    cpu_threads = torch.get_num_threads()
    assert cpu_threads == 8, f'Expected eight baseline CPU threads, got {cpu_threads}'
    print('PyTorch CPU threads:', cpu_threads, flush=True)
    baseline = asyncio.run(read_comparison())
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
        result = {'ppl': float(ppl), 'tokens_per_sec': float(throughput), 'peak_vram_gb': float(torch.cuda.max_memory_allocated() / 1e9), 'peak_reserved_vram_gb': float(torch.cuda.max_memory_reserved() / 1e9), 'kv_cache_mb': float(kv_mb), 'ppl_degradation_pct': float(100 * (ppl / baseline['ppl'] - 1)), 'compression_ratio': float(baseline['kv_cache_mb'] / kv_mb), 'speedup': float(throughput / baseline['tokens_per_sec']), 'layer': 2, 'approach': 'Full attention INT8 KV (8 CPU threads)'}
    diagnostics.update(n_scored_tokens=count, elapsed_seconds=duration, decode_tokens_per_sec=[x[0] for x in timings], chunk_size=CHUNK, torch_version=str(torch.__version__), transformers_version=transformers.__version__, cpu_threads=cpu_threads)
    print('Result:', result, '\nDiagnostics:', diagnostics, flush=True)
    if args.smoke:
        return
    output = ROOT / 'experiments' / f'{TASK}_results.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    with output.open(newline='') as handle:
        saved_rows = list(csv.DictReader(handle))
    assert len(saved_rows) == 1 and float(saved_rows[0]['ppl']) == ppl
    (ROOT / 'experiments' / f'{TASK}_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    asyncio.run(record(result, diagnostics))


if __name__ == '__main__':
    main()
