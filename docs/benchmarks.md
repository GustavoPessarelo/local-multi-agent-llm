# Benchmarks

The saved experiments use one RTX 5070 (12 GB), Ryzen 9 7950X and 64 GB DDR5-5200.
Custom PyTorch runs used Windows; native engines used Ubuntu 24.04 WSL2.
[measurements.json](figures/measurements.json) contains numerical samples and
SHA-256 hashes of the original local artifacts. Checkpoints and raw profiles stay
local. [runtime-checks.json](figures/runtime-checks.json) retains the later bounded
preload, model-switch and failure-recovery observations.

## Weights and decode

The quantization comparison uses the same pinned Qwen2.5 checkpoints, BF16
activations/KV, a 5 GiB 7B placement budget and an 8 GiB shared GPU budget.
Each of two warm mixed-model replays contains 12 requests producing 8 tokens each.
TPOT is averaged within each model/run and then across the two runs.

| Qwen 7B format | Weight GiB | Streamed CPU layers | TPOT ms |
|---|---:|---:|---:|
| BF16 | 14.185 | 24 | 783.6 |
| INT8 | 7.603 | 19 | 397.7 |
| INT4 | 4.905 | 4 | 58.9 |
| Mixed | 4.919 | 4 | 61.6 |
| NF4 | 4.514 | 0 | 34.6 |

NF4 reduced weight payload by 68.2%. Removing per-token CPU weight transfers
explains the 22.6× decode improvement. The full replay improved 20.52 → 9.05 s
(2.27×). On 3B, where BF16 already fit, NF4 was slower: 50.4 vs 41.1 ms/token.
Weight payload counts tensor storage and format metadata, not total device memory.

The 32-item quality subset scored BF16 18/32 (3B) and 16/32 (7B), NF4 16/32 for
both, and mixed precision 16/32 and 18/32. The samples are too small to settle
quality differences. Older handoff-workflow fixtures completed with NF4 but only
4/12 answered correctly; BF16 had 32/33 infrastructure failures and is excluded
from that workflow latency comparison. Current recursive execution uses a different
protocol. See the [quality figure](figures/07_quality_performance.png).

## Placement, transfers and caching

An 11-call 3B placement experiment reduced peak CUDA allocation 5.81 → 4.74 GiB
with CPU weight offload, while generation time grew 3.54 → 12.73 s.

On the separate 12-request, 96-token residency trace, on-demand placement took
26.08 s, LRU 23.05 s, LFU 23.03 s and cost placement 23.36 s. LRU increased GPU
hits 2 → 5 and reduced activation H2D 34.21 → 26.62 GiB. These were one warm
trace per policy, with prepared host weights and no additional checkpoint loads.

The transfer ablation compared the same LRU replay one time per stage.
Synchronous → packed reduced exposed layer-copy wait 13.47 → 11.42 s (15.3%)
and replay 22.62 → 20.06 s. Effective H2D bandwidth rose 13.29 → 14.48 GB/s.
Double buffering had slightly less exposed wait (11.24 s) than packed, illustrating
that improvements in individual metrics do not always rank implementations alike.

![CUDA transfers](figures/04_cuda_transfers.png)

The graph traces cover chains, branches, repeated calls and wrong routes, with two
runs per policy. On the chain, cost placement averaged 22.70 s and graph-prefetch
21.68 s; switch H2D including speculation fell 28.46 → 25.70 GiB. Prefetch did
not consistently beat LRU. The offline oracle minimizes switch bytes for its
known trace; its observed runtime is not a latency bound.

![Residency and graph scheduling](figures/06_residency_graph.png)

Prefix-cache capacity tests used 3B BF16, cuDNN SDPA, cudaMallocAsync and a 2 GiB
host-KV sublimit within the 32 GiB host budget. Each context has one paired sample
with almost the whole prompt reused. TTFT was 1,054 → 525 ms at 8K,
2,447 → 904 ms at 16K and 6,223 → 2,591 ms at 32K. At 2K it increased
234 → 390 ms. The 8K request reused 8,183 of 8,184 prompt tokens.

![KV reuse](figures/05_kv_reuse.png)

## Serving backends

The 3B BF16 comparison uses context 2048, greedy generation, seed 42, one excluded
warmup, two serial 32-token requests and one batch of three concurrent requests.

| Configuration | TTFT ms | TPOT ms | Serial tokens/s | Concurrent aggregate tokens/s | Peak device GiB |
|---|---:|---:|---:|---:|---:|
| Custom PyTorch / Windows | 102.09 | 43.25 | 20.24 | 22.45 | 9.26 |
| vLLM / WSL2, eager | 58.09 | 30.19 | 32.39 | 76.45 | 10.77 |
| TensorRT-LLM / WSL2, PyTorch executor | 17.39 | 11.70 | 84.12 | 230.55 | 11.10 |

The custom runtime used PyTorch 2.10.0+cu128; vLLM 0.35.0 used PyTorch
2.14.0+cu130; TensorRT-LLM 1.3.0 used CUDA Toolkit 13.4. OS, batching, kernels and
cache settings differ. These numbers compare the recorded configurations rather
than isolating each engine's contribution. With 7B BF16 CPU offload, vLLM was slower
serially (0.90 vs 1.20 tokens/s), but faster concurrently (2.55 vs 1.23 tokens/s).

HTTP text streaming can buffer tokens, so TTFT/TPOT are not exact device token
timestamps. Device memory was sampled every 20 ms and includes display usage;
process-tree RSS can count shared pages more than once. The small warm samples
do not describe cold startup or production tail latency. TensorRT-LLM results use
its PyTorch executor, not compiled TensorRT engines.

## Reproduce

Use the environments and model revisions in the [setup instructions](../README.md#run-locally).
The baseline registry is `inference/models.example.json`; the live NF4 registry
has different placement behavior. Inspect `--help` in the relevant runner:

- `experiments/offload.py` and `experiments/pytorch_baseline.py`
- `experiments/residency.py` and `experiments/cuda_transfers.py`
- `experiments/graph_scheduling.py` and `experiments/kv_caching.py`
- `experiments/quantization.py` and `experiments/engines.py`

Match prompts, generation settings, token counts and memory budgets for paired
comparisons. Use a separate output directory for fresh runs. Numerical checks,
fixed replays and task correctness answer different questions; loading, GPU
transfer, exposed waiting and request time should be recorded separately.

All figures have PNG and SVG versions. With Matplotlib and NumPy installed,
`python experiments/plot_inference.py --snapshot docs/figures/measurements.json`
renders them without inference. The speedups above belong to separate experiments
and should not be multiplied.
