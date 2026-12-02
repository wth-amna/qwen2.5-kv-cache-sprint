"""Verify attention-policy artifact and capture its saved diagnostic values."""
import asyncio
import csv
import json
from pathlib import Path

import qualia

ROOT = Path('kv_cache_sprint/experiments')
TASK = 'T-24b029a887ed'


async def main():
    table = qualia.table('kv-cache-sprint-20261201')
    snapshot = await table.read()
    for task in ('T-e27ddb9f006c', 'T-765dda07d764', TASK):
        print(task, snapshot['rows'][snapshot['row_ids'].index(task)], flush=True)
    result = snapshot['rows'][snapshot['row_ids'].index(TASK)]
    with (ROOT / f'{TASK}_results.csv').open(newline='') as handle:
        artifact = next(csv.DictReader(handle))
    for key, value in result.items():
        assert str(value) == artifact[key], (key, value, artifact[key])
    diagnostics = json.loads((ROOT / f'{TASK}_diagnostics.json').read_text())
    assert diagnostics['n_scored_tokens'] == 61425
    assert diagnostics['retained_slots'] == 2048 and diagnostics['torch_cpu_threads'] == 8
    parity_diagnostics = [diagnostics[k] for k in ('direct_nll', 'policy_nll', 'hook_invariance_max_logit_diff', 'score_repeat_max_diff', 'post_eviction_chunk_step_mean_diff', 'post_eviction_chunk_step_max_diff', 'causal_prefix_max_diff')]
    print('Diagnostics captured from saved benchmark artifact:', await qualia.add_evidence('parity_diagnostics', description='Saved attention benchmark checks: direct and cached NLL, hook logit invariance, repeat score difference, post-eviction chunk-versus-step mean and maximum logit differences, and causal-prefix difference'), flush=True)
    print('Output values:', await qualia.get_outputs(TASK), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
