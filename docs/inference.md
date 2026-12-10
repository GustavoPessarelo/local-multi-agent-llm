# Inference runtime

## Model placement and memory

`inference/registry.py` keeps prepared CPU masters separately from active GPU
backends. Evicting GPU weights leaves host weights available for another request.
Host eviction, when the RAM budget is exceeded, can require a later disk reload.
Lifecycle events distinguish checkpoint reads, RAM residency, GPU transfer and GPU
residency. Cache-hit counters and switch times are available in inference metrics.

`inference/offload.py` places layer weights and execution explicitly. CPU weight
offloading streams a layer's weights to CUDA when needed; CPU layer execution is
a separate choice. Admission reserves room for active weights, KV growth, temporary
allocations and transfer buffers. Inactive GPU state can be reclaimed before a
model switch without discarding prepared host models.

The managed launcher enables packed transfers, graph-aware scheduling and prefix
KV caching. Its defaults are in `inference/managed_process.py`; model settings are
in the local registry and `inference/context-limits.json`. Lowering budgets can
change placement and latency. A context limit still has to pass memory admission.

## Transfers and scheduling

`inference/transfers.py` provides bounded pinned memory, CUDA streams/events,
double buffering and packed staging. Layer lookahead prepares later weights while
the current layer runs. Buffer reuse waits for the relevant events; cancellation
must not free storage still referenced by an in-flight transfer.

The registry supports on-demand, LRU, LFU, cost and graph policies.
`inference/scheduling.py` uses successor hints and transfer/reuse costs to choose
what to retain or prefetch. Speculation uses spare capacity and can be cancelled
when routing changes. Wrong predictions consume bandwidth, so prefetch is useful
only when saved waiting time outweighs that cost.

The application submits requests serially on one GPU. It closes the parent's
inference request before invoking a child agent. A suspended parent can resume
with its messages and compatible cached state after the child's result returns.

## Prefix KV reuse

`inference/kv_cache.py` matches token prefixes for compatible model revisions,
precision variants and cache representations. Cached blocks can live on CPU or
GPU, with eviction and restoration managed alongside weight admission. Similar
text alone does not make caches interchangeable across models.

Reuse avoids prefix computation but adds lookup, storage and restoration costs.
The saved 2K experiment is slower with restoration, while longer reused prefixes
benefit. Use rendered token counts when admitting structured messages: tools and
chat templates consume context too.

## Precision

`inference/quantization.py` implements packed INT8/INT4, NF4 and per-module mixed
precision. A quantized registry entry declares its format explicitly, including
kernel metadata and overrides. BF16 activations and KV state are retained in the
saved comparisons. Incompatible precision variants cannot reuse each other's KV.

The historical BF16 baseline registry is `inference/models.example.json`.
`inference/models.live.example.json` uses NF4 for 7B. Prepared variants can be
cached on disk and retained in RAM. Adaptive selection happens at request
boundaries; its end-to-end benefit still needs evaluation.

## Structured responses

`inference/structured.py` handles model tool templates and an explicit JSON
adapter for models without a suitable template. `inference/constrained.py` uses
LM Format Enforcer to restrict structured decisions before sampling. Valid tool
responses stop generation early; malformed or truncated calls are rejected with
raw output and token-limit diagnostics.

The gateway forwards native structured-output options when supported. The Django
tool registry exposes only assigned tools, validates arguments and returns actual
results. It owns execution and approvals; the inference engine only generates and
parses model output. Tools-disabled recovery uses ordinary text generation.

## Native backends

The Windows launcher uses Ubuntu-24.04 WSL2 for native engines. From the mounted
repository, create separate Linux environments and install the recorded pins:

```bash
python3 -m venv ~/venvs/vllm
~/venvs/vllm/bin/python -m pip install -r inference/requirements-vllm.txt
python3 -m venv ~/venvs/trtllm
~/venvs/trtllm/bin/python -m pip install -r inference/requirements-trtllm.txt
```

Use a Python version supported by each pinned engine. TensorRT-LLM's launcher
expects CUDA Toolkit 13.4 in `/usr/local/cuda-13.4`; driver compatibility also
matters. Place the pinned checkpoints at `data/checkpoints/qwen2.5-3b-aa8e725`
and, when needed, `data/checkpoints/qwen2.5-7b-a09a354`, matching
`inference/engines.example.json` and the revisions in the model examples.

`inference/native.py` starts vLLM or TensorRT-LLM's PyTorch executor.
`inference/gateway.py` normalizes requests and model names, while
`inference/lifecycle.py` and `inference/managed_process.py` manage readiness and
process shutdown. Only the globally selected engine runs. Native backends keep
their own caches and may restart when changing models; they do not implement the
custom PyTorch CPU-master registry. Unsupported model/precision combinations
return errors rather than substituting a different model.
