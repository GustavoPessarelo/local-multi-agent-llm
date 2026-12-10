# Local Agent Studio

A local LLM inference runtime with CPU weight offloading, persistent model and KV
caches, asynchronous CUDA transfers and multiple serving backends. An Angular/Django
application runs recursive agent workflows against it, creating model switches,
repeated prefixes and tool calls that exercise the runtime.

The custom PyTorch engine targets a single consumer GPU with more model weights
than available VRAM. It keeps prepared weights in host RAM, moves active layers to
the GPU and reuses models and cached prefixes across requests. vLLM and TensorRT-LLM
are available through the same local OpenAI-compatible gateway.

## How it works

```mermaid
flowchart TD
    UI[Angular: chat, playbooks and execution tree] --> API[Django and persistent agent worker]
    API --> DB[(SQLite: runs, memory and tool results)]
    API --> Tools[Calculator and approved Python sandbox]
    API --> Gateway[Local OpenAI-compatible gateway]
    Gateway --> PyTorch[Custom PyTorch runtime]
    Gateway --> Native[vLLM or TensorRT-LLM]
    PyTorch --> Registry[Host RAM: prepared models and precision variants]
    Registry --> Scheduler[Placement, eviction and graph-aware prefetch]
    Scheduler --> Transfers[Pinned memory, packed async transfers and double buffering]
    Transfers --> GPU[GPU: active weights, KV cache and workspace]
    PyTorch --> KV[Persistent prefix KV cache]
    KV --> GPU
```

One backend is selected at launch. The PyTorch registry retains CPU weights across
model switches and chat runs, while GPU eviction reclaims inactive weights and KV
state. Memory admission accounts for weights, cache growth, transfer buffers and
workspace. Packed transfers and CUDA streams overlap layer preparation with useful
work; graph hints help choose models to retain or prefetch.

Weight formats include BF16, INT8, INT4, NF4 and per-module mixed precision.
Token-level constrained decoding produces structured tool calls with permitted
tool names and agent IDs. The application executes authorized calls and returns
their real results to the model. Graph edges define delegation permissions, and
each caller resumes after its child returns.

See [runtime internals](docs/inference.md) for placement, transfers, caching and
backend details, and [benchmarks](docs/benchmarks.md) for the saved comparisons.

## Results

Experiments used an RTX 5070 with 12 GB VRAM, a Ryzen 9 7950X and 64 GB DDR5 RAM.
The custom runtime ran on Windows; vLLM and TensorRT-LLM ran on Ubuntu 24.04 WSL2.

Qwen2.5-7B BF16 weights occupied 14.19 GiB. NF4 reduced that to 4.51 GiB, allowing
all weights to fit within the tested 5 GiB placement budget instead of streaming
24 layers from CPU memory. Mean decode latency fell from 783.6 to 34.6 ms/token:
a **22.6× improvement**. The complete mixed-model replay improved from 20.52 to
9.05 seconds, or **2.27×**, across two warm 12-request runs with 8 output tokens
per request. The large decode gain came from eliminating repeated weight transfers.

![Weight formats and decode latency](docs/figures/02_quantization_decode.png)

Other useful results:

- Packed CUDA transfers reduced exposed copy wait from 13.47 to 11.42 seconds;
  the same replay fell from 22.62 to 20.06 seconds.
- LRU model residency reduced a 12-request replay from 26.08 to 23.05 seconds.
- Prefix reuse reduced 8K-context TTFT from 1,054 to 525 ms. At 2K, restoration
  overhead made reuse slower: 234 to 390 ms.
- Saved model-switch checks reused prepared host weights throughout
  3B → 7B → 0.5B → 7B → 3B, without additional checkpoint loads.

The optimizations have different break-even points. NF4 slowed the already-fitting
3B model, and graph prefetch did not consistently beat LRU. These are separate,
small experiments; quantization also changes numerical precision. The benchmark
notes include task-quality results and the settings needed to interpret each run.

## Run locally

The Windows launcher needs Git, Python 3.11 for inference, Python 3.11+ for Django,
Node.js 22 or 24, and an NVIDIA driver compatible with the pinned PyTorch CUDA build.
Use separate environments for the application and inference dependencies.

```powershell
git clone https://github.com/GustavoPessarelo/local-multi-agent-llm.git
cd local-multi-agent-llm
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
py -3.11 -m venv .venv-inference
.\.venv-inference\Scripts\python.exe -m pip install -r inference/requirements.txt
.\.venv-inference\Scripts\python.exe -m pip install -r inference/requirements-quantization.txt
Push-Location frontend
npm ci
Pop-Location
Copy-Item .env.example .env
New-Item -ItemType Directory -Force data/inference | Out-Null
Copy-Item inference/models.live.example.json data/inference/multi-models-live.json
.\scripts\dev.ps1 -Backend pytorch
```

Open [localhost:4200](http://127.0.0.1:4200). On first launch, read the generated
admin password in `data/auth/users.csv`. The launcher starts the gateway, inference
service, Django, worker and Angular. It accepts `.venv314` instead of `.venv` for
Django if that environment exists.

Copy configuration examples only during initial setup. The live registry pins
0.5B/3B BF16 and 7B NF4 model revisions. It downloads missing checkpoints to the
local Hugging Face cache; set an entry's `source` to use an existing checkpoint
directory. The managed PyTorch defaults are an 8 GiB GPU budget and 32 GiB host
budget. Per-model context limits are in `inference/context-limits.json`.

```powershell
.\scripts\stop.ps1
# Also release WSL memory by shutting down all WSL distributions:
.\scripts\stop.ps1 -ShutdownWsl
```

To change backends, stop the application and launch with `-Backend vllm` or
`-Backend trtllm`. Omitting the argument opens an interactive selector. Native
engines require their own WSL environments; see [backend setup](docs/inference.md#native-backends).

## Agent workflows and tools

Create or import a playbook, select its root and models, connect permitted
delegations, assign tools and save a version. Select that playbook in chat. The
execution tree shows child invocations, tool arguments/results, errors and returns
to callers. Runs support streaming, cancellation and conversation history.

The calculator handles arithmetic, percentages, powers and common math functions
through a bounded expression parser. Python execution requires approval by default.
It returns stdout, stderr, errors and the value assigned to `result`.

Python tools require Linux/WSL x86_64, system Python, Bubblewrap 0.9+ and
`libseccomp2` (`sudo apt install bubblewrap libseccomp2 python3`). The sandbox has
private temporary storage, no host project mounts, denied network and process
creation, a 256 MiB address-space limit, bounded output and a 1–30 second timeout.
Execution is refused if isolation is unavailable.

This is a local development application using CSV credentials and Django's
development server. Keep `.env`, `data/`, `.logs/`, checkpoints and environments
out of Git. Model weights are obtained separately under their own licenses.

## Development

```powershell
.\.venv\Scripts\python.exe backend/manage.py test core.test_compute_tools core.test_agent_loop core.test_playbook_selection
.\.venv-inference\Scripts\python.exe -m unittest inference.test_structured inference.test_constrained inference.test_catalog
Push-Location frontend
npm run build
Pop-Location
```

The runtime lives in `inference/`, the application in `backend/` and `frontend/`,
and experiment runners in `experiments/`. Figures can be regenerated without
loading models using Matplotlib and NumPy:

```powershell
python experiments/plot_inference.py --snapshot docs/figures/measurements.json
```

Current work includes adaptive precision evaluation, longer native-backend
contexts and broader task-quality testing. Native engines own their scheduling
and caches; they do not share the custom registry's host-weight residency.
Multi-GPU execution and compiled TensorRT engines are not implemented.
