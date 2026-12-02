# KV-cache benchmark protocol

## Inputs

- Qwen/Qwen2.5-1.5B, model revision and dataset revision recorded in `input_manifest.json`.
- WikiText-103 raw validation, first 15 non-overlapping blocks of 4,096 tokens, saved in `validation_tokens.pt`; joining and tokenization are specified in the manifest.
- Model precision is float16, attention uses PyTorch SDPA, and measurements use one NVIDIA L4. Library versions must be recorded for each implementation.

## Validation

Perplexity is `exp(sum(token cross-entropy) / token count)` across 61,425 next-token predictions. The first token of each block is unscored. Inputs are processed in chunks of 256; a policy applied after each chunk may transiently retain and expose up to 255 more recent tokens than its nominal budget. Such a policy is a chunked approximation, not exact token-by-token eviction.

The baseline verifies the first block against a full-sequence forward pass: mean cross-entropy must agree within 0.001 nats/token. This check does not establish universal correctness or validate a different eviction policy. Each policy must test its cache indices, causal masks, rotary positions, and no-eviction equivalence separately. A smaller NLL discrepancy can remain from float16 arithmetic.

## Decoding and memory

Starting from sample 0 as a 4,096-token prompt, greedily generate 128 tokens. Time only decoding after warmup and prefilling, including Python, argmax, cache-policy operations, and synchronization; report the median of three independent repetitions. Each run processes positions 4,096–4,223 and grows beyond a 4,096-token prompt. Greedy tokens can differ between policies, so workloads are not identical token-for-token.

`kv_cache_mb` is the sum of distinct KV backing-storage allocations at the end of decoding, in decimal MB; include compression metadata. Peak allocated and reserved CUDA GB use decimal GB and span validation and decoding after the check and warmup. They include model weights, transient activations, and other live or reserved allocations, not only KV cache. Neither equals total VRAM capacity or external GPU process usage.

Compression ratio is baseline KV MB divided by method KV MB, speedup is method tokens/s divided by baseline tokens/s, and PPL degradation is 100 × (method PPL / baseline PPL − 1). Negative degradation is an improvement. The quality constraint is strictly less than 1%, with 3% used as an additional trade-off boundary.

Every point is measured on this validation subset, which is used for method selection; it is not an independent test-set result. For the user's two-dimensional scatter, throughput is maximized and perplexity minimized; the full three-dimensional frontier additionally minimizes peak VRAM and is not necessarily the same curve.
