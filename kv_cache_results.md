---
qualia: writeup
---

# KV-cache compression and eviction sprint

For Qwen2.5-1.5B on one NVIDIA L4, the 2,048-slot sink-and-window policy is the more conservative measured option below the requested 1% validation-perplexity limit: it reduced end-of-decode KV storage by 2.06× with a 0.6693% PPL increase. [[claim:C-c9725a68e666]] A 1,792-slot window achieved greater compression and measured a 0.9978% increase, leaving only 0.0022 percentage points of margin on this selection set. [[claim:C-736b47f37b6a]]

## Baseline and five candidate configurations

The five candidates below represent different parts of the measured speed, memory, and quality trade-off; there is no unique ordering of all three objectives. Compression is the full-cache end-of-decode KV backing-storage size divided by the candidate's, and PPL change is relative to the full-cache baseline. Positive PPL change is a deterioration.

| Method | Compression | Tokens/s | Speedup | Peak VRAM (GB) | PPL | PPL change (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full KV cache | 1.000× | 32.07 | 1.000× | 3.606 | 8.0661 | +0.0000% |
| Full preallocated static KV cache | 1.000× | 33.62 | 1.049× | 3.608 | 8.0660 | -0.0006% |
| 4 sink + 2044 recent | 2.062× | 31.94 | 0.996× | 3.590 | 8.1201 | +0.6693% |
| 4 sink + 1788 recent | 2.357× | 30.29 | 0.945× | 3.546 | 8.1466 | +0.9978% |
| 4 sink + 1020 recent | 4.125× | 31.24 | 0.974× | 3.524 | 8.2866 | +2.7336% |
| Full attention INT8 KV | 1.939× | 22.48 | 0.701× | 3.547 | 8.1342 | +0.8451% |

Table: Single full-evaluation runs with the baseline's eight CPU threads. The 1,024-slot window is outside the strict 1% constraint but inside the 3% trade-off range. [[claim:C-151311a132f0]]

The 1.049× static-cache speedup in the table was not reproduced in six alternating pairs: the median paired static-to-dynamic ratio was 1.0022× on the same prompt and GPU. [[claim:C-a27a3ab332f7]] The full-evaluation scatter therefore shows the measured single-run frontier, not a confirmed speed improvement. [[claim:C-a27a3ab332f7]]

[[figure:C-b81d5c6f8aed]]

Figure: Throughput and PPL for eight-thread configurations at or below 3% PPL degradation, with peak allocated VRAM shown by color. The orange marker identifies the two-dimensional single-run frontier, which ignores memory as an optimization dimension; the vertical range is a detail view. The square is the ring-decoding variant. The full-resolution PNG is [[file:pareto_frontier.png]]. [[claim:C-151311a132f0]]

## Surprising result and failed hypothesis

For the 1,792-slot window on the first validation block, tokenwise eviction produced a 0.2861% PPL increase versus 0.3839% for eviction after 256-token chunks, contrary to the hypothesis that chunking would underestimate the degradation on that block. [[claim:C-d081037f4b4a]] The comparison also changes the model's numerical execution shape, and it does not establish tokenwise behavior across the full validation set. [[claim:C-d081037f4b4a]]

The hypothesis that attention-score eviction would improve quality at the same nominal 2,048-slot budget did not hold in this implementation: its validation PPL was slightly higher and its timed decode throughput lower than the sink-window policy. [[claim:C-e4855da13888]] The score calculation was included in timing, and this is an H2O-inspired implementation rather than a reproduction of H2O. [[claim:C-e4855da13888]]

## Evaluation scope and reproducibility

The fixed set contains the first 15 non-overlapping 4,096-token blocks from the WikiText-103 raw validation split, selected after joining nonempty rows; the model and dataset revisions and tokenization procedure are recorded in [[file:kv_cache_sprint/input_manifest.json]]. PPL scores 4,095 next-token predictions per block, while throughput is the median of three greedy 128-token decodes after a 4,096-token prompt. [[claim:C-10911444a317]] Peak VRAM is peak PyTorch-allocated GPU memory across scoring and decoding; cache storage counts distinct backing storage at the end of decode, not peak VRAM. [[claim:C-8f31361c53d6]] The first block's full-sequence and cached baseline scoring agreed within 0.000079 nats per token. [[claim:C-455fadf7956f]]

Windowed PPL applies eviction after each 256-token chunk, whereas generation evicts after each token. The 1,792-slot result should not be taken as a verified full-set tokenwise guarantee, and this validation subset was also used for selecting candidates. [[claim:C-c9725a68e666]] The benchmark protocol, version information, and input checksum are in [[file:kv_cache_sprint/benchmark_protocol.md]] and [[file:kv_cache_sprint/environment.json]].

All full-evaluation records, including the runs made with a different CPU thread count, are in [[file:kv_cache_sprint/all_runs.csv]]. The paired speed check and one-block eviction-frequency check are in [[file:kv_cache_sprint/experiments/paired_timing.csv]] and [[file:kv_cache_sprint/experiments/tokenwise_diagnostic.csv]], respectively. The analysis notebook is [[file:kv_cache_sprint/baseline.ipynb]], the baseline code is [[file:kv_cache_sprint/benchmark.py]], and the fixed tokens are [[file:kv_cache_sprint/validation_tokens.pt]]. The model snapshot path in the manifest is local to the runtime; running [[file:kv_cache_sprint/prepare_inputs.py]] restores the pinned revisions and checks existing token IDs. The benchmark scripts use the campaign's existing task IDs for recording, so a new campaign should use new table and row IDs rather than append over these observations.
