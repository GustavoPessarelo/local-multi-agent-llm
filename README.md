# Local Agent Studio

Plataforma local em Angular e Django para conversar com LLMs, executar tools e
montar sistemas multiagentes em um canvas low-code. A aplicação usa somente um
servidor de inferência OpenAI-compatible em loopback e rejeita endpoints de
modelos externos.

## Inference optimizations

Local Agent Studio combines the existing Angular/Django agent application with
a graph-aware heterogeneous inference engine. The engineering target is one
RTX 5070 (12 GB), a Ryzen 9 7950X and 64 GB host RAM: run models larger than
VRAM, reduce weight transfers, and retain useful model and KV state under
explicit memory budgets. Qwen2.5 0.5B, 3B and 7B checkpoints are reused locally.
The application retains its OpenAI-compatible API and per-agent model selection.

| Stage | Implemented capability | Execution status |
|---|---|---|
| 1 | Direct PyTorch BF16 autoregressive inference, streaming and timing | Windows GPU baseline |
| 2 | Explicit layer placement, CPU execution and on-demand CPU-weight offload | 3B and larger-than-VRAM 7B BF16 executed |
| 3 | Shared GPU/RAM registry; cached CPU masters; on-demand, LRU, LFU and cost policies | Matched model-access replays |
| 4 | Pinned pools, nonblocking CUDA streams/events, double buffering, packed staging and layer lookahead | CUDA-event/profiler measurements |
| 5 | Reachable-successor model prediction, cost-aware residency, early DELEGATE prefetch and cancellation | Deterministic, branching, repeated and wrong-route traces; offline oracle reference |
| 6 | Persistent token-prefix KV reuse, pooling, CPU/GPU placement, cost-aware eviction and joint admission | Matched 2K workloads plus separate 2K–32K capacity experiments |
| 7 | Packed INT8/INT4/NF4, per-module mixed precision and calibrated request-boundary adaptive selection | Static variants measured; adaptive end-to-end validation remains unfinished |
| 8 | OpenAI gateway, backend-qualified model IDs, isolated native-engine launchers | Windows PyTorch, WSL2 vLLM 3B/7B BF16 and TensorRT-LLM 1.3.0 PyTorch-executor 3B BF16 executed and benchmarked; compiled TensorRT engines and TRT-LLM 7B unvalidated |

### Main measured results

These are **separate experiments**, not successive multipliers on one benchmark.
Steps 1–7 ran on Windows; vLLM ran on Ubuntu WSL2. Most results are small warm
replays, not production-scale estimates. Exact values, sample counts and source
SHA-256 hashes are retained in [the plotting data](docs/figures/measurements.json).

| Experiment | Saved result | Interpretation |
|---|---|---|
| 3B BF16 placement, same 11 agent calls and 8 GiB GPU budget | Peak CUDA allocation **5.81 → 4.74 GiB**; generation time **3.54 → 12.73 s** with weight offload | A memory–latency trade-off, not a speed improvement; warmup/load excluded |
| Step 3 residency, same 12-request trace | On-demand **26.08 s**, LRU **23.05 s** | **1.13×** replay speedup; one warm trace per policy |
| Step 4 CUDA, LRU validated ablation | Sync → packed: exposed layer-transfer wait **13.47 → 11.42 s**; replay **22.62 → 20.06 s** | **15.3%** less exposed wait and **1.13×** replay speedup; one run/stage |
| Step 5 deterministic chain, two runs/policy | Cost **22.70 s**, graph prefetch **21.68 s**; switch H2D including speculation **28.46 → 25.70 GiB** | Modest **1.05×** latency gain; graph prefetch does not consistently beat LRU on every trace |
| Step 6 3B BF16, warm 8K capacity request | DynamicCache TTFT **1,054 → 525 ms** with joint prefix caching; **8,183/8,184** prompt tokens reused | **2.01×** TTFT speedup, one paired sample; at 2K, restore overhead instead increased TTFT **234 → 390 ms** |
| Step 7 7B weights | BF16 **14.185 GiB** → NF4 **4.514 GiB** | **3.14×** weight compression; NF4 weights fit the existing 5 GiB placement budget without CPU weight layers |
| Step 7 matched model replay, two runs | BF16 **20.52 s** → NF4 **9.05 s**; 7B mean TPOT **783.6 → 34.6 ms** | **2.27×** replay speedup; precision and quality change, so token equivalence is not claimed |

![Packed weight footprints](docs/figures/01_quantization_memory.png)

The small Step 8 comparison uses Qwen2.5-3B-Instruct BF16, context 2048, greedy
generation (temperature 0, seed 42), two warm serial 32-token requests and one
batch of three concurrent requests. These are **Windows PyTorch versus WSL2
vLLM and TensorRT-LLM configurations**, not a controlled engine-only comparison. The Windows
environment used PyTorch 2.10.0+cu128; the successful vLLM environment used
vLLM 0.35.0 and PyTorch 2.14.0+cu130 with eager execution. TensorRT-LLM 1.3.0
used its optimized **PyTorch executor**, Ubuntu 24.04 WSL2 and CUDA Toolkit 13.4.
This is distinct from our custom PyTorch engine and from a compiled TensorRT
engine built with `trtllm-build`; the compiled-engine workflow was not tested.

| Configuration | TTFT (ms) | TPOT (ms) | Serial tokens/s | Request latency (s) | Peak device VRAM / process-tree RAM (GiB) | Concurrency-3 tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch / Windows | 102.09 | 43.25 | 20.24 | 1.583 | 9.26 / 6.35 | 22.45 |
| vLLM / Ubuntu WSL2 | 58.09 | 30.19 | 32.39 | 0.994 | 10.77 / 4.15 | 76.45 |
| TensorRT-LLM PyTorch executor / Ubuntu WSL2 | 17.39 | 11.70 | 84.12 | 0.380 | 11.10 / 6.46 | 230.55 |

The recorded vLLM configuration delivered **1.60×** serial and **3.41×**
concurrent throughput, while using more device VRAM. TTFT/TPOT are observed
from HTTP text streaming and actual output token counts; text buffering means
they are not exact device token timestamps. Memory is sampled every 20 ms
during the warm workload: device usage includes display allocations and RSS
sums process trees, potentially double-counting shared pages. OS memory
accounting and runtime versions differ. No cold-load peak is inferred. Raw
sources are `data/inference/step8/` files `pytorch-3b.json`,
`vllm-3b-bf16.json` and `trtllm-3b-bf16.json`. The TensorRT-LLM configuration
delivered 84.12 serial and 230.55 concurrent tokens/s in this saved small run.
Batching, KV cache handling, kernels, graph behavior, OS and runtime settings
were not individually ablated: **individual optimization contributions have
not been isolated**. These results compare complete recorded configurations.

### Additional bounded vLLM runs

The remaining runs reused `~/venvs/vllm` and the original local checkpoints,
without dependency installation, with only one GPU engine running at a time.
Each uses the existing runner: one excluded warmup, two serial 32-token
requests and one batch of three concurrent requests, context 2048, seed 42,
temperature 0. These are small descriptive comparisons.

| Configuration | TTFT (ms) | TPOT (ms) | Serial tokens/s | Request latency (s) | Peak device VRAM / process-tree RAM (GiB) | Concurrency-3 tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch 7B / Windows | 914.78 | 802.14 | 1.20 | 26.561 | 10.82 / 20.54 | 1.23 |
| vLLM 7B / WSL2, native CPU offload | 2227.96 | 1080.51 | 0.90 | 35.724 | 10.60 / 13.95 | 2.55 |

The 7B vLLM run uses BF16, eager execution, `--cpu-offload-gb 10`, native
UVA offloading, `--gpu-memory-utilization 0.67` and `--max-num-seqs 3`.
Its saved file is `data/inference/step8/vllm-7b-bf16-offload.json`.
Serial throughput is lower than the Windows PyTorch reference, while native
batching improves concurrent throughput. OS, memory placement and offload
mechanisms differ; this is not an isolated kernel/offload implementation test.
Warmup/model-load times are excluded. Memory uses the same sampled scopes
described above, with shared-page double-counting possible in process-tree RSS.

The single 3B CUDA Graphs attempt did not produce a completed benchmark within
the brief attempt limit. Its limitation and startup log are retained under
`data/inference/step8/`; no CUDA Graphs performance number is inferred.

The bounded application check reported a limitation; see
`data/inference/step8/vllm-application-check.json`.

TensorRT-LLM 3B BF16 execution and benchmarking are now complete; its compiled
TensorRT engine workflow and all 7B configurations remain unvalidated. No
additional benchmark configurations or eager reruns were used for documentation.
Regenerate only the affected figures with:

```powershell
python experiments/plot_inference.py --figures 8 10
```

![PyTorch, vLLM and TensorRT-LLM PyTorch-executor comparison](docs/figures/08_pytorch_vllm.png)

### Quality and experimental boundaries

The expanded quantization quality pilot has **32 held-out direct tasks per
model/variant**, separate from calibration, spanning routing, reasoning, coding
and final-answer formatting. BF16 scored **18/32 (3B)** and **16/32 (7B)**;
NF4 scored **16/32** for both. Selective mixed precision scored **16/32 (3B)**
and **18/32 (7B)**. These small descriptive results do not establish a
2-percentage-point non-inferiority margin or broad reasoning/coding quality.
The quality figure includes Wilson intervals, not confidence intervals on
paired differences.

Application DELEGATE/FINAL protocol quality is a separate, weaker result:
on the same first 12 workflow fixtures, INT8 completed **5/12** correctly,
INT4 **2/12**, mixed **2/12**, and NF4 **4/12**. All these attempts reached
completion; completion is not functional success. The BF16 application run
had **32/33 infrastructure failures** and is excluded from the workflow
latency comparison. A faster incorrect workflow is not a quality improvement.
No adaptive-policy benchmark or successful multi-model quantized co-residency
experiment is claimed. TensorRT-LLM validation covers only the existing 3B BF16
checkpoint, context 2048 and the small serial/concurrency-three workload with
its PyTorch executor. Compiled TensorRT engines, TRT-LLM 7B, other precisions,
longer contexts and higher concurrency remain unvalidated. Multi-GPU execution
is outside the implemented scope.

![KV reuse and context capacity](docs/figures/05_kv_reuse.png)

### Figures and reproduction

All figures use English labels, explicit units, colorblind-accessible colors,
300-DPI PNG exports and editable SVG text. Sources are only saved artifacts;
the plotting script does not import inference code, load models or use CUDA.
Resumed replay files use the last record per request index. Graph cases and
long-context KV configurations are kept separate; speedup ratios are never
multiplied across stages. No missing measurement is filled with a zero.

| Figure | PNG | SVG |
|---|---|---|
| Quantization vs. packed weight footprint | [01](docs/figures/01_quantization_memory.png) | [SVG](docs/figures/01_quantization_memory.svg) |
| Quantization vs. decode latency | [02](docs/figures/02_quantization_decode.png) | [SVG](docs/figures/02_quantization_decode.svg) |
| Quantization vs. workflow latency | [03](docs/figures/03_quantization_workflow.png) | [SVG](docs/figures/03_quantization_workflow.svg) |
| CUDA transfer optimization | [04](docs/figures/04_cuda_transfers.png) | [SVG](docs/figures/04_cuda_transfers.svg) |
| KV reuse, context capacity and TTFT | [05](docs/figures/05_kv_reuse.png) | [SVG](docs/figures/05_kv_reuse.svg) |
| Residency and graph scheduling | [06](docs/figures/06_residency_graph.png) | [SVG](docs/figures/06_residency_graph.svg) |
| Preliminary quality–performance trade-off | [07](docs/figures/07_quality_performance.png) | [SVG](docs/figures/07_quality_performance.svg) |
| PyTorch / vLLM / TensorRT-LLM PyTorch-executor comparison | [08](docs/figures/08_pytorch_vllm.png) | [SVG](docs/figures/08_pytorch_vllm.svg) |
| Independently normalized speedups | [09](docs/figures/09_normalized_speedups.png) | [SVG](docs/figures/09_normalized_speedups.svg) |
| Concurrent throughput | [10](docs/figures/10_concurrent_throughput.png) | [SVG](docs/figures/10_concurrent_throughput.svg) |

With an existing Python environment containing Matplotlib and NumPy:

```powershell
# Re-extract the existing local artifacts and render all ten figures:
python experiments/plot_inference.py
# Render from committed derived values when private raw artifacts are absent:
python experiments/plot_inference.py --snapshot docs/figures/measurements.json
```

The selected source families are `offload-final`, `multi-step3-final`,
`cuda-step4/validated`, `graph-step5-matched`, `kv-step6-capacity-async`,
`quant-step7` and `step8`. The 2K–32K KV capacity plots specifically use cuDNN
SDPA, `cudaMallocAsync` and a 2 GiB host KV sublimit within the 32 GiB host
budget; they are not merged with the default-attention 2K replay results.

## O que já funciona

- chat single-agent e multiagente com streaming;
- flows versionados com agente root e arestas de delegação dirigidas;
- acompanhamento em tempo real e cancelamento da execução;
- painel de rastreabilidade por resposta, com agentes, delegações, memória,
  tools, resultados intermediários e duração;
- memória episódica, longa e de projeto;
- resources locais e tools com aprovação explícita;
- autenticação interna por CSV;
- profiling opcional por conversa;
- frontend acessível pela rede privada, mantendo Django e a LLM em localhost.

## Arquitetura

```text
Navegador :4200
    │
    ▼
Angular ──proxy /api──► Django :8000 ──► SQLite
                            │
                            ├──► worker persistente de agentes
                            ├──► memória/resources/tools locais
                            └──► API OpenAI-compatible
                                      └──► Local gateway :1235
                                             ├──► Windows PyTorch :1237
                                             │      ├──► model registry / precision variants
                                             │      ├──► graph-aware residency / prefetch
                                             │      └──► shared weight, KV and staging budgets
                                             ├──► WSL2 vLLM :1238
                                             │      └──► native batching, kernels and KV cache
                                             └──► WSL2 TensorRT-LLM :1239
                                                    └──► optimized PyTorch executor (3B BF16 validated)
```

O frontend nunca chama a LLM diretamente. O backend aceita apenas
`127.0.0.1`, `localhost` ou `::1` em `LOCAL_LLM_BASE_URL`.
Standalone PyTorch serving can still use port 1235; LM Studio on port 1234
remains optional. Backend-qualified model IDs select the configured gateway
route. Native engines own their batching and KV internals; the application
worker/orchestration architecture is unchanged. GPU engines were benchmarked
separately; the diagram does not imply simultaneous residency of all engines.

## Requisitos

No Windows, instale:

- Git;
- Python 3.11 ou superior;
- Node.js 22 LTS ou 24, com npm;
- Um servidor de inferência local. Use PyTorch com uma GPU NVIDIA com BF16
  nativo, ou use LM Studio/Bionic com um modelo de chat local.

Confira a instalação:

```powershell
git --version
py --version
node --version
npm --version
```

## 1. Clonar o repositório

```powershell
git clone https://github.com/GustavoPessarelo/local-multi-agent-llm.git
cd local-multi-agent-llm
```

## 2. Criar o ambiente Python

Python 3.11 é a opção conservadora. Se ele estiver instalado:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

Também é possível usar uma versão mais nova:

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

O launcher procura primeiro `.venv314` e depois `.venv`. Se o PowerShell
bloquear a ativação, libere scripts apenas para a sessão atual:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 3. Instalar o frontend

O `package-lock.json` já fixa as versões usadas pelo projeto:

```powershell
cd frontend
npm ci
cd ..
```

Use `npm install` somente quando estiver alterando dependências. Avisos de
`funding` não impedem o projeto de funcionar. Antes de aplicar correções
automáticas de auditoria com `--force`, confira se elas trocam versões major.

## 4. Iniciar a inferência local

### PyTorch GPU baseline

Use Python 3.11 em um ambiente separado do Django. O serviço carrega
Qwen2.5-3B-Instruct em BF16 na primeira GPU CUDA, com atenção SDPA e cache KV
por requisição. A primeira execução baixa cerca de 6,2 GB do checkpoint fixado.

```powershell
py -3.11 -m venv .venv-inference
.\.venv-inference\Scripts\python.exe -m pip install -r inference\requirements.txt
.\.venv-inference\Scripts\python.exe -m inference.server
```

Use `--checkpoint-dir` se já tiver os arquivos da revisão fixada. O servidor
escuta em `127.0.0.1:1235`. Em `.env`, configure o Django e reinicie o worker
e o servidor Django para aplicá-la.

```dotenv
LOCAL_LLM_BASE_URL=http://127.0.0.1:1235/v1
LOCAL_LLM_DEFAULT_MODEL=Qwen/Qwen2.5-3B-Instruct
```

`--gpu-budget-mib` configura o limite do alocador CUDA. O padrão usa até 10 GiB
e deixa pelo menos 512 MiB da memória livre inicial fora desse limite.
`--context-limit` limita a soma de entrada e saída a 4.096 tokens por padrão.
Solicitações de JSON usam instruções no prompt. A busca usa correspondência
lexical quando o endpoint de embeddings não estiver disponível.

O serviço salva contagens reais de tokens, tempos de prefill, decode, TTFT e
TPOT e picos de memória em `data/inference/metrics.jsonl`. Ative o profiling
da conversa para incluir as métricas de cada agente no perfil do workflow.
Use `--metrics` para selecionar outro arquivo JSONL.

```powershell
# Com o serviço ativo, usando o ambiente do Django
.\.venv\Scripts\python.exe -m experiments.workflows

# Em execução separada, com o serviço parado para liberar a GPU
.\.venv-inference\Scripts\python.exe -m experiments.pytorch_baseline --metrics data/inference/replay.jsonl
```

### CPU and RAM offloading

Run one server on port 1235. Select the checkpoint and memory budgets at startup.

```powershell
.\.venv-inference\Scripts\python.exe -m inference.server --model-size 7b --gpu-budget-mib 8192 --host-budget-mib 16384 --offload-ratio 0.6
```

Select `Qwen/Qwen2.5-7B-Instruct` in Studio, or set it as
`LOCAL_LLM_DEFAULT_MODEL` in Django. The API and browser addresses are the
same as for the 3B model. Use `--checkpoint-dir` to supply the corresponding
local BF16 safetensors checkpoint.

`--offload-ratio` sets the minimum fraction of decoder layers whose weights
reside in RAM. Placement includes any selected CPU layers first, then takes
layers from the end of the decoder until the ratio and GPU budget fit.
Use `--offload-ratio 0` for budget-driven placement on the 3B checkpoint.
For example, `--model-size 3b --offload-ratio 0.25 --cpu-layers 32 33 34 35`
executes four layers on the CPU and streams the remaining RAM-resident layers
through one GPU staging block. Each layer keeps its request-local KV on its
execution device. Embeddings, final norm and output head reside on the GPU.

Admission accounts for unique weight payloads, staging space, the KV cache at
the context limit and workspace headroom. The GPU allocator also enforces
the configured cap. The host budget covers model-managed memory. Process
RSS and total system RAM usage are sampled independently. Inspect `/health`
for the layer map and request JSONL for blocking weight and activation copy
times and bytes.

For a matched comparison, stop the inference server and run the following
from the repository root. Use a fresh output directory for each experiment.

```powershell
.\.venv-inference\Scripts\python.exe -m experiments.offload --small data/checkpoints/qwen2.5-3b-aa8e725 --large data/checkpoints/qwen2.5-7b-a09a354 --django-python .venv314/Scripts/python.exe --output data/inference/offload-run
```

The runner compares 3B placement with the GPU baseline and 7B placement with
Accelerate, then submits the same seeded tasks through the Django worker.
`--workflow-tasks 33` selects the full Step 1 workflow suite.

### Multi-model execution

Start the registry service with one shared GPU/RAM budget.

```powershell
.\.venv-inference\Scripts\python.exe -m inference.server --registry inference/models.example.json --gpu-budget-mib 8192 --host-budget-mib 32768 --residency-policy lru
```

The example registers BF16 Qwen2.5 0.5B, 3B and 7B checkpoints with pinned
revisions. Add a local `source` directory to each entry to use downloaded
weights. Registry entries accept an ID, checkpoint, revision, precision,
context limit, generation limit, minimum offload ratio, CPU layer indices
and an optional per-model GPU budget in bytes. Qwen2 and Llama decoders use
the same synchronous placement mechanism. Precision is BF16 in this stage.

Select each agent's **Modelo** in the flow inspector and save a version.
**Modelo da conversa** uses the run's selected model. Existing flow versions
use that default. The service advertises every registered ID through
`/v1/models` and accepts it in the existing chat API.

CPU master weights are cached by checkpoint/revision/precision. Aliases
with identical configurations share them. GPU replicas reuse those weights
and the Step 2 staging mechanism. A generation holds a residency lease
until its kernels finish. The shared admission budget includes retained
weights, each GPU placement's staging/KV/workspace reserve, CPU request
workspace and loading headroom. Process RSS includes additional runtime
memory and is sampled separately.

`on-demand` retains the current model on the GPU and releases other GPU
replicas on a switch. `lru` evicts the least recently used idle model.
`lfu` evicts the least frequently used model, breaking ties by recency.
`cost` retains models according to request count times bytes required to
restore their weights. Host cache eviction follows the selected policy
with recency for `on-demand`. CPU weights stay cached while RAM permits.

Registry request metrics include switch latency, GPU/host hits and misses,
disk loads, evictions, measured placement H2D bytes and blocking copy time,
plus per-token offload transfers and memory samples. Per-agent metrics are
also included in the existing Django profiling output.

```powershell
.\.venv-inference\Scripts\python.exe -m experiments.residency --registry data/inference/multi-models.json --output data/inference/residency-run
```

Supply the same local registry for every policy. The runner warms each
model, starts the measured access sequence with an empty GPU cache and
warm CPU weights, and runs each policy in its own process. It verifies
identical outputs and token counts across policies. It then compares
the frozen 3B single-model backend with static 3B routing and 7B
specialists through isolated Django submission and worker execution.
A third workflow configuration uses the 0.5B router, 3B code/writing agents
and 7B math/data agents.
Use `--workflow-tasks 33` for all available workflow fixtures.

### CUDA transfer optimization

The optimized path uses the same BF16 checkpoints, CPU execution placements,
model IDs and residency policies. Enable it in the inference process:

```powershell
.\.venv-inference\Scripts\python.exe -m inference.server --registry data/inference/multi-models.json --gpu-budget-mib 8192 --host-budget-mib 32768 --residency-policy lru --transfer-mode packed --pinned-budget-mib 12288 --prefetch-depth 1
```

The browser remains at `http://localhost:4200`; Django uses the existing
`http://127.0.0.1:1235/v1` endpoint. No frontend configuration change is needed.

| Setting | Behavior |
|---|---|
| `--transfer-mode sync` | Original pageable, blocking offload. This remains the default. |
| `pinned` | Reusable pinned weights with blocking layer copies. Model activation batches copies and waits for readiness. |
| `async` | Nonblocking copies on a dedicated transfer stream, with one staging slot. |
| `double` | Event dependencies and alternating slots for layer lookahead. |
| `packed` | Double buffering plus contiguous layer packing and reusable GPU staging allocations across evictions. |
| `adaptive` | Packed transfers with lookahead bounded by measured copy/compute latency and request memory capacity. |
| `--pinned-budget-mib` | Fixed host pool size, including two reusable transfer chunks. Default: 12288. |
| `--transfer-chunk-mib` | Each fallback host staging chunk. Default: 64. |
| `--prefetch-depth` | Maximum number of layers ahead. Default: 1; zero uses one slot. |
| `--pin-scope offload` | Prefer pinning CPU weights executed on the GPU. Default. |
| `--pin-scope model` | Pin a whole CPU master model when the pool can hold it, otherwise use offload scope. This also accelerates model switching. |
| `--measure-transfers` | Include per-step event timings. Also instruments the synchronous control. |

The pool uses power-of-two backing blocks so PyTorch's host allocator does not
round a 12 GiB allocation up to 16 GiB. It is allocated at service startup.
Checkpoint loading fills its weight
views directly. Requests do not allocate or pin host storage. Pageable
fallbacks use the two fixed host chunks. Packed staging retains tensor shapes,
strides, storage offsets and tied parameter identities. CPU weights remain
immutable until their model lease ends. Copy-ready and compute-done events
protect staging slots; model readiness and exceptional cleanup wait only for
the relevant events/streams. Optimized layer execution uses no device-wide
synchronization. Token selection retains its existing required completion wait.

Placement keeps the original weight map. Buffer admission includes resident
weights, the request's KV/workspace estimate and all staging slots, within the
per-model and shared GPU caps. Longer requests reduce lookahead before
execution. The 7B Step 3 placement permits two slots for short replays under its
5 GiB cap; requesting deeper lookahead does not override that cap. This is
layer-local prefetching. Agent graph scheduling is configured separately below.

Run cumulative ablations with the exact Step 3 local registry and a fresh
output directory while the interactive inference server is stopped:

```powershell
.\.venv-inference\Scripts\python.exe -m experiments.cuda_transfers --registry data/inference/multi-models.json --output data/inference/cuda-step4 --workflows --profile
```

The runner executes all four policies on the same 12-access sequence, compares
logits and greedy tokens against synchronous offload, runs the same Django
workflow tasks and exports PyTorch Profiler CUDA timelines. Stages are sync,
pinned, async, double, packed, adaptive and fixed deeper lookahead. Use
`--repeats 3` for repeated warm measurements, or select `--stage` and `--policy`.
`--resume` keeps completed experiments in the selected output directory.
`--logit-reference` reuses an existing reference directory. Whole-model pinning
can be compared with `--pin-scope model --pinned-budget-mib 24576` while keeping
the shared host budget at 32768 MiB.

JSONL distinguishes model-switch bytes/time from per-layer copies. CUDA Events
measure copy spans, compute-stream waits and layer compute spans after the
existing token completion, without extra measurement synchronization. A compute
span includes host launch gaps; actual copy/kernel overlap and H2D intervals
without kernels come from the separate profiler timeline. Metrics also include
prefill, TTFT, TPOT, throughput, allocated/reserved VRAM, sampled RAM, pool
usage, allocation overhead and workflow task success. Timed replays exclude
profiling, cold disk loading and reference capture. Check PCIe link generation
and width when interpreting bandwidth on the local hardware.

Check the negotiated PCIe link during sustained pageable and pinned H2D
traffic without changing device settings:

```powershell
.\.venv-inference\Scripts\python.exe -m experiments.pcie --seconds 15 --output data/inference/pcie-load.jsonl
```

### Graph-aware inference scheduling

Enable graph residency and speculative preparation with the existing registry:

```powershell
.\.venv-inference\Scripts\python.exe -m inference.server --registry data/inference/multi-models.json --gpu-budget-mib 8192 --host-budget-mib 32768 --transfer-mode packed --pinned-budget-mib 12288 --prefetch-depth 1 --residency-policy graph-prefetch
```

`graph` uses predicted next use for GPU and host eviction. `graph-prefetch`
also prepares local checkpoint weights in a CPU loader thread and transfers
parts of successor models into spare GPU memory. The existing on-demand,
LRU, LFU and cost policies remain selectable.
`capacity` is a control policy: LRU with mandatory eviction of models that
cannot coexist with the requested placement. Graph policies apply that same
feasibility rule before ranking optional victims by predicted reuse cost.

Django sends bounded reachable successors, their assigned models, parent
agents, distances and the flow version through the existing local metadata
headers. The inference scheduler aggregates probabilities by canonical
checkpoint/revision/precision, including aliases. Transition counts are learned
from completed routing decisions and actual successor requests, independently
for each graph version. Explicit probability hints are revisable priors.
Cycles and repeated model use are bounded during prediction.

A complete, valid first-line `DELEGATE` target selects the successor early,
before the current agent finishes its task text. Partial IDs and unreachable
targets cannot trigger early routing. Stop-filtered output is checked again at
completion. Internal observation also works for nonstreamed chat requests.

Prefetch uses measured transfer bandwidth, estimated remaining execution time,
CPU staging cost, successor probability and explicit memory reservations.
Copies share the bounded pinned host pool, use a separate CUDA stream and carry
readiness events into model activation. An incompletely copied tensor is filled
from its submitted offset on demand. Aliased weights transfer once. All weight
copies disable autograd, including copies through reused host buffers.

Speculation never evicts the active model. It uses spare capacity and releases
idle staging allocations when needed. GPU speculation is suppressed during
per-layer offloading and after observed token slowdown. CPU preparation avoids
network downloads and speculative host-cache eviction. Wrong routes, final
responses, cancellation, allocation failure and expiry release speculative GPU
ownership only after the corresponding DMA completes. CPU loading reservations
remain charged until loading or cancellation finishes.

| Setting | Default |
|---|---:|
| `--graph-prefetch-budget-mib` | 1024; zero permits CPU preparation only |
| `--graph-prefetch-chunk-mib` | 64 |
| `--graph-min-probability` | 0.6 |
| `--graph-max-copy-ms` | 12 |
| `--graph-prefetch-ttl` | 30 seconds |

The existing request/profile metrics include predictions, early-route token,
demand versus speculative H2D bytes, prefetch credits, useful/wasted bytes,
event-measured exposed prefetch wait, CPU staging time, cleanup wait and skipped
opportunities. `/health` includes current speculative reservations and cumulative
scheduler counters. The memory manager also accounts for persistent KV blocks,
request buffers and precision variants in joint admission.

```powershell
.\.venv-inference\Scripts\python.exe -m experiments.graph_scheduling --registry data/inference/multi-models.json --output data/inference/graph-run --reference data/inference/cuda-step4/validated/logit-reference --repeats 2 --workflows
```

This compares deterministic chains, branching, repeated models and incorrect
predictions under the same BF16 configuration, 8 GiB GPU and 32 GiB host budget.
Branch development labels are separate from evaluation requests. CPU caches
are warmed and GPU residency starts empty for controlled replays. Workflows
use the same Django tasks and model assignments for every online policy.
`--resume` preserves completed measurements. The offline oracle solves the
small controlled trace's variable-size residency problem exactly. Its minimum
required H2D volume is a reference lower bound on transfer cost, rather than a
prediction of achievable latency. It is available only in the experiment runner.

### Selective weight quantization

Install the optional kernels into the inference environment without replacing
PyTorch or CUDA:

```powershell
.\.venv-inference\Scripts\python.exe -m pip install -r inference/requirements-quantization.txt
```

Registry models accept `precision` (`bfloat16`, `int8`, `int4`, `nf4`, or
`mixed`) and an explicit `quantization` object. For example, add this to a model
row while retaining its original checkpoint, revision and source:

```json
{
  "precision": "mixed",
  "quantization": {
    "method": "torchao",
    "bits": "int4",
    "group_size": 128,
    "overrides": [
      ["model.layers.0.*", "bf16"],
      ["model.layers.*.self_attn.q_proj", "int8"]
    ]
  }
}
```

Patterns target decoder linear modules or `lm_head`; later patterns win.
Embeddings and normalization stay BF16. A tied output head retains its shared
BF16 embedding weights. CPU-executed layers retain BF16. Activations and KV
caches remain BF16 for all variants. TorchAO INT4 uses PyTorch's packed
tinygemm CUDA kernel. INT8 uses TorchAO symmetric per-row weights and its eager
W8A16 algorithm: temporary BF16 matrix expansion and GEMM. It saves resident
weight bytes but is not a fused INT8 GEMM. `method: bitsandbytes`, `bits: nf4`
uses packed NF4 and bitsandbytes execution. NF4 selective rules may retain BF16
or use the TorchAO W8A16 representation for particular modules. bitsandbytes
LLM.int8 is excluded because it quantizes activations. Group sizes are 32/64/128/256;
INT8 is per-row irrespective of this INT4/NF4 group setting.

The placement budget bounds the selected weight/staging plan. Larger SDPA math
prefill workspaces lease additional shared GPU capacity and can evict idle models
or KV blocks; their bytes are exposed in request residency metrics. This does
not increase the shared GPU budget. Large batched NF4 output heads use bounded
fused GEMV calls instead of expanding a full BF16 vocabulary matrix.

For a single model, use `--weight-precision int4 --quantization-method torchao
--quantization-group-size 128`. `--precision-overrides file.json` accepts an
ordered JSON pattern/precision object. Explicit registry settings take
precedence over these single-model flags.

Variants are constructed once in bounded CUDA row tiles from the original
checkpoint or an available BF16 CPU master. Derived safe tensor shards are
cached under `data/quantized`; subsequent switches reuse packed CPU/GPU
weights. Construction is excluded from warm replay timing and measured
separately. Packed weights, scales, padding and eager dequantization workspace
are charged to placement. Existing byte-copy streams, pools and speculative
prefetch support mixed dtypes. Model and KV identities include the complete
precision configuration, method, group size, format and kernel package version.

An optional top-level registry `adaptive` object adds aliases selectable in the
existing per-agent model field:

```json
{
  "adaptive": {
    "specialist-auto": {
      "fallback": "specialist-bf16",
      "quality_floor": 0.95,
      "variants": [
        {"model": "specialist-int4", "calibrated": true,
         "quality": 0.97, "roles": {"triage": 1.0},
         "latency_ms": 300, "prefill_ms": 40,
         "decode_ms": 260, "prompt_tokens": 128}
      ]
    }
  }
}
```

These numbers illustrate the schema; supply measured calibration values.
Set the optional agent role in the existing graph inspector to match a calibrated
role key; otherwise selection uses the agent ID. Selection happens at request boundaries using calibrated role quality,
execution latency, current residency, transfer bandwidth and joint weight/KV
pressure. Uncalibrated or below-floor candidates are excluded. The fallback
must share the checkpoint, revision and context semantics with every variant.
Graph successor predictions use the selected precision variant. The policy
does not quantize weights inside the generation loop.

Reproduce module calibration, paired numerical/functional evaluation, the
existing access replay, prefix reuse and Django workflows with:

```powershell
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase calibrate --models 1
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase calibrate --models 2
# Separate processes retain the same budgets and release allocator host caches.
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase benchmark --modes bf16 --workflows
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase benchmark --modes int8 --workflows
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase benchmark --modes int4 --workflows
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase benchmark --modes mixed --workflows
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase adaptive --workflows
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase coexist --modes mixed
.\.venv-inference\Scripts\python.exe -m experiments.quantization --phase kernels
```

Calibration and held-out tasks are disjoint. Module activation errors guide a
configurable memory/error constrained greedy selection; the summed error is a
proxy, not a functional quality guarantee. Whole-model logit KL, perplexity,
strict routing/final-answer validators and restricted Python function tests
measure the resulting variants. Small evaluation sets cannot establish a
2-percentage-point non-inferiority claim. Raw traces and measurements stay in
`data/inference/quant-step7`.

### Persistent KV cache

Enable prefix caching in the registry service with `--kv-cache`. The public
OpenAI-compatible request body is unchanged. Token prefixes can be reused across
sessions only when checkpoint, revision, BF16 precision, attention configuration,
execution devices and zero-based positional semantics agree. Full causal Qwen2
and Llama attention are supported; sliding-window and dynamic RoPE variants
fall back to the existing request-local cache.

```powershell
.\.venv-inference\Scripts\python.exe -m inference.server --registry data/inference/multi-models-live.json --gpu-budget-mib 8192 --host-budget-mib 32768 --transfer-mode packed --pinned-budget-mib 12288 --prefetch-depth 1 --residency-policy graph-prefetch --kv-cache --kv-residency auto --kv-policy cost
```

Retained blocks are immutable and share compatible full token-prefix blocks.
Every generation uses a private writable cache. Partial matches restore exactly
the matching tokens; an exact prompt match re-evaluates its final token to obtain
fresh next-token logits. Successfully completed requests retain only tokens
actually consumed by the model, excluding the last generated token. Cancelled
and failed requests do not publish their partial states.

The pooled backend uses contiguous per-layer request buffers rounded to token
blocks, eliminating the growing `torch.cat` allocation on each decode step.
Retained blocks are gathered into these buffers for SDPA. This does not require
a paged attention kernel. Ragged retained tail blocks have exact payload sizes;
active buffer padding and free pool storage are measured separately.

CPU snapshots borrow leases from the existing bounded pinned pool. KV copies
use a dedicated CUDA stream with producer/readiness events. Pending buffers
remain owned until DMA completes; restoration waits only on the required copy
events. No device-wide synchronization is added for metrics. Retained GPU KV
and idle pooled buffers reduce the memory available to weights and graph
prefetch. Joint admission accounts for active KV, execution workspace and weight
staging, and compares idle weight restoration cost with KV demotion/recomputation.
Idle models release their request workspace reservation. Reusable KV buffers
are credited against the next active KV reservation, avoiding a second charge
for the same storage. Demoted GPU buffers stay charged until DMA completes.
CPU cache capacity is included in the shared host budget through pinned leases.
Synchronous weight configurations can use a dedicated bounded KV pinned pool.

| Setting | Default |
|---|---:|
| `--kv-gpu-budget-mib` | 512 |
| `--kv-host-budget-mib` | 1024 |
| `--kv-residency` | `auto`; alternatives `gpu`, `cpu` |
| `--kv-policy` | `cost`; alternative `lru` |
| `--kv-block-tokens` | 128 |
| `--kv-min-prefix-tokens` | 64; smaller matches are recomputed |
| `--kv-pack-restores` | gather CPU-heavy prefixes through reusable pinned chunks |
| `--kv-max-entries` | 128 |
| `--kv-pool-budget-mib` | 256 |
| `--kv-no-pooling` | use DynamicCache for writable request state |
| `--kv-no-joint` | prioritize KV demotion over optional weight eviction |
| `--attention-kernel` | `auto`; `cudnn` prefers PyTorch's cuDNN SDPA backend |

KV budgets are sublimits of the existing shared memory budgets. Cache admission
may be declined when retaining a snapshot would exceed them. The cost policy
compares observed prefill milliseconds per token with event-measured H2D
bandwidth and restore submission cost. Avoided computation is counted in tokens;
avoided prefill time is explicitly an estimate. Request/profile metrics and
`/health` expose KV hits, reused tokens, H2D/D2H volume, event timing, cache
residency, evictions, buffer allocation/reuse and memory padding.

Prefix reuse changes the shape of BF16 GEMM/attention operations. Numerical
validation compares fresh-prefill logits and KL divergence with an independent
native DynamicCache prefix replay; fresh-prefill logits need not be bit-identical.
Generated tokens and functional task results are checked separately.

```powershell
.\.venv-inference\Scripts\python.exe -m experiments.kv_caching --registry data/inference/multi-models.json --output data/inference/kv-run --repeats 2 --workflows
.\.venv-inference\Scripts\python.exe -m experiments.kv_caching --registry data/inference/multi-models.json --output data/inference/kv-run --pressure
$env:PYTORCH_ALLOC_CONF = "backend:cudaMallocAsync"
.\.venv-inference\Scripts\python.exe -m experiments.kv_caching --registry data/inference/multi-models.json --output data/inference/kv-run --mode baseline --capacity
.\.venv-inference\Scripts\python.exe -m experiments.kv_caching --registry data/inference/multi-models.json --output data/inference/kv-run --mode joint --capacity
```

The runner retains numerical references, matched 2K registry replays, shared
prefixes, branching, multi-turn and alternating-model workloads. Separate
capacity runs probe 2K/8K/16K/32K contexts with explicit admission failures;
these runs allow a 2 GiB host KV sublimit within the same 32 GiB shared host cap.
Long-context placement can differ from the original 2K placement. Completed
mode markers preserve measurements on subsequent invocations. Ablations reuse
CPU master weights across modes while resetting GPU residency and scheduler
history, avoiding repeated checkpoint reads between experiments.
The separate pressure trace uses early-distinct session prefixes, four retained
entries, a 128 MiB GPU / 256 MiB CPU KV sublimit and alternating 3B/7B requests.
Capacity probes prefer cuDNN SDPA and record that setting separately: this
Windows build has no Flash Attention, and its default full-prompt GQA dispatch
uses quadratic-memory attention. The original matched runs retain `auto`.
Kernel preference participates in cache identity. The cuDNN preference uses
standard PyTorch kernels with efficient/math fallbacks, without custom kernels.
Long-context runs also use PyTorch's supported `cudaMallocAsync` allocator to
avoid the measured large-allocation fragmentation of the native allocator.
The per-process CUDA allocation limit remains enforced. Expandable native
segments are unavailable in this Windows build. Allocator choice is recorded
with each request. Use the same allocator for paired capacity comparisons.
Django also supplies conversation IDs for cache ownership metrics. `/health`
lists per-prefix model, session and logical byte counts; shared physical blocks
are counted once in the global residency totals.
For a separate packing ablation, run joint capacity probes with
`--kv-pack-restores` in a fresh output directory. CPU-heavy layers gather into
the existing pinned staging chunks before one H2D copy; GPU-resident portions
are overlaid with D2D copies. Extra wire bytes from padding/overlays are recorded.
Layers larger than a staging chunk and primarily GPU-resident layers retain the
block restore path. Stage readiness events protect shared weight/KV transfers.

### LM Studio ou Bionic

Baixe o instalador na [página oficial do LM Studio](https://lmstudio.ai/download).
Bionic é um aplicativo separado, feito para fluxos agentic, mas utiliza o mesmo
runtime local. Para este projeto, o que importa é habilitar sua API local
OpenAI-compatible.

#### LM Studio

1. Abra o LM Studio.
2. Vá em **Discover** e baixe um modelo que caiba na RAM/VRAM disponível. Uma
   quantização de 4 bits costuma ser um bom ponto de partida.
3. Carregue o modelo em **Chat** ou **Developer**.
4. Abra **Developer** e ative **Start server**.
5. Confira a porta exibida. O padrão é `1234`.

O servidor também pode ser iniciado pela CLI:

```powershell
lms server start --port 1234
```

Consulte a documentação oficial de
[servidor local](https://lmstudio.ai/docs/developer/core/server) e dos
[endpoints OpenAI-compatible](https://lmstudio.ai/docs/developer/openai-compat).

#### LM Studio Bionic

1. Abra **Settings → Local Models → Explore**.
2. Baixe um modelo local e confirme que ele aparece em **Library**.
3. Abra **Settings → Local Model API**.
4. Ative o servidor de API local.
5. Copie o endereço e a porta mostrados, normalmente
   `http://127.0.0.1:1234`.

Veja o guia oficial para
[baixar modelos no Bionic](https://lmstudio.ai/docs/bionic/models/download-local-models).
Não selecione um modelo cloud se o objetivo for manter toda a inferência local.

#### Testar a API local

Com o servidor ativo, execute:

```powershell
Invoke-RestMethod http://127.0.0.1:1234/v1/models
```

A resposta precisa conter `data` e pelo menos um identificador de modelo. Para
testar uma geração, substitua o valor de `model` por um ID retornado acima:

```powershell
$body = @{
  model = "google/gemma-3-4b"
  messages = @(@{ role = "user"; content = "Responda apenas: API local OK" })
  stream = $false
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Uri http://127.0.0.1:1234/v1/chat/completions `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

## 5. Configurar o `.env`

Crie a configuração local:

```powershell
Copy-Item .env.example .env
```

Exemplo:

```dotenv
LOCAL_LLM_BASE_URL=http://127.0.0.1:1234/v1
LOCAL_LLM_DEFAULT_MODEL=google/gemma-3-4b
LOCAL_EMBEDDING_BASE_URL=
LOCAL_EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
LAN_ACCESS=false
DJANGO_SECRET_KEY=troque-esta-chave
DJANGO_DEBUG=true
```

- `LOCAL_LLM_BASE_URL`: use a porta exibida no LM Studio/Bionic e mantenha
  `/v1` no final;
- `LOCAL_LLM_DEFAULT_MODEL`: ID exato retornado por `/v1/models`;
- `LOCAL_EMBEDDING_BASE_URL`: endpoint local de embeddings com `/v1`. Use
  `http://127.0.0.1:1234/v1` para manter embeddings no LM Studio quando o chat
  usar PyTorch. Vazio usa `LOCAL_LLM_BASE_URL`;
- `LOCAL_EMBEDDING_MODEL`: modelo local de embeddings; se não estiver
  carregado, a busca usa fallback lexical;
- `LAN_ACCESS=true`: expõe somente o Angular na rede privada pela porta 4200;
- `.env`, banco, modelos, uploads, logs e credenciais não entram no Git.

## 6. Preparar o banco e os exemplos

O launcher aplica migrações automaticamente, mas a preparação manual é útil
para validar a instalação:

```powershell
python backend\manage.py migrate
python backend\manage.py seed_demo_flow
```

O comando cria o projeto **Exemplo multiagente** com quatro flows, incluindo
**Triagem inteligente — Roteamento não linear**. Nele, o agente **Triagem**
decide entre as rotas **Código**, **Dados** e **Comunicação**; somente o
especialista escolhido é executado e, em seguida, a resposta passa pelo
**Revisor final**. A decisão e a rota escolhida aparecem em
**Rastreabilidade**.

1. **Planejar, redigir e revisar** — Planejador → Redator → Revisor;
2. **Laboratório de código** — Arquiteto → Desenvolvedor → QA;
3. **Conselho crítico** — Analista → Crítico → Sintetizador.

Ele pode ser executado novamente sem duplicar flows. Quando um exemplo muda,
uma nova versão do flow é criada.

## 7. Iniciar a aplicação

Na raiz do repositório (não é necessário carregar um modelo primeiro):

```powershell
.\scripts\dev.ps1
```

O script aplica as migrações, cria/atualiza os flows de demonstração e inicia:

- Angular: `http://127.0.0.1:4200`;
- Django: `http://127.0.0.1:8000`;
- worker persistente de agentes.
- gateway de inferência: `http://127.0.0.1:1235/health/live` (pronto mesmo sem engine carregada).

Each service reports readiness or its exit/log details before startup continues.
Angular runs directly through the installed Node executable. Engine selection
starts the existing isolated environment automatically; PyTorch backend readiness
is followed by separate model-loading and generation events in the execution log.
The local `data/inference/multi-models-live.json` is read as configured, including
the Qwen 7B NF4 variant; startup never rewrites it.

```powershell
.\scripts\stop.ps1                 # project services, GPU engines and child processes
.\scripts\stop.ps1 -ShutdownWsl    # also shut down all WSL distributions to release VM RAM
.\scripts\stop.ps1 -TerminateWsl   # alternatively terminate Ubuntu-24.04 only
```

Stopping processes releases their allocations; Windows/display VRAM and other
applications' memory remain in use. Default shutdown leaves WSL running and
does not boot it just to inspect stopped engines.

Abra somente:

```text
http://localhost:4200
```

Credencial criada automaticamente na primeira execução:

```text
Usuário: admin
Senha: localagent2026
```

As credenciais ficam em `data/auth/users.csv`, nas colunas `usuario,senha`.
Essa autenticação é adequada apenas para uso interno/local e não armazena
senhas com hash.

Para encerrar processos iniciados no terminal, pressione `Ctrl+C`. Como o
launcher abre alguns processos em segundo plano no Windows, se uma porta ficar
ocupada confira o PID:

```powershell
netstat -ano | findstr :4200
netstat -ano | findstr :8000
```

Encerre somente o PID identificado para este projeto:

```powershell
Stop-Process -Id 12345
```

## Como testar os exemplos

1. Entre no sistema.
2. Selecione **Exemplo multiagente**.
3. Abra uma das conversas de teste.
4. No seletor superior, troque **Agente único** pelo flow correspondente.
5. Envie uma tarefa.
6. Acompanhe os agentes na timeline.
7. Depois da resposta, clique em **Rastreabilidade** para inspecionar entradas,
   memória, decisões, delegações, resultados e duração.

Sugestões:

```text
Laboratório de código:
Crie uma função Python que agrupe vendas por categoria e valide entradas vazias.

Conselho crítico:
Compare SQLite e PostgreSQL para um produto local-first com sincronização futura.
```

## Como criar flows funcionais

### Modelo mental

- cada caixa é um agente com nome e `system prompt`;
- exatamente um agente precisa ser o **root**;
- uma aresta `A → B` significa que A pode invocar B;
- a execução começa no root e termina quando um agente produz `FINAL`;
- o grafo não pode possuir ciclos;
- o runtime limita a execução a oito delegações e duas visitas por agente.

### Passo a passo no canvas

1. Abra **Flows** e clique em **Em branco**.
2. Adicione os agentes.
3. Selecione cada agente e escreva apenas seu system prompt.
4. Selecione o primeiro agente e clique em **Definir como root**.
5. Para criar uma aresta, clique no botão `+` do agente de origem e depois no
   card do agente de destino.
6. Confira a seta e a lista de delegações no inspetor.
7. Clique em **Salvar versão**.
8. Volte ao Chat e selecione o flow no topo antes de enviar a mensagem.

### Prompts que delegam com confiabilidade

Modelos pequenos obedecem melhor a instruções explícitas. Para um agente que
deve sempre chamar `reviewer`, use:

```text
Analise e produza um rascunho. Não entregue a resposta final.
Delegue obrigatoriamente ao Revisor.
Na primeira linha escreva exatamente: DELEGATE reviewer
Na segunda linha comece com TASK: e inclua todo o material para revisão.
```

Para o último agente:

```text
Revise o material recebido e entregue a resposta ao usuário.
Na primeira linha escreva exatamente: FINAL
Nas linhas seguintes escreva somente a resposta final.
```

O ID usado depois de `DELEGATE` é o ID interno do nó, não apenas seu nome
visual. O runtime acrescenta automaticamente ao prompt os IDs permitidos pelas
arestas. Evite pedir ao mesmo agente para “responder” e “delegar” ao mesmo tempo.

### Checklist de diagnóstico

Se apenas o primeiro agente executar:

- confirme que a aresta foi criada e que o flow foi salvo;
- confira se o agente root está correto;
- deixe explícito no prompt que a delegação é obrigatória;
- abra **Rastreabilidade → Protocolo de roteamento**;
- verifique se a resposta começou com `DELEGATE <id>`;
- tente um modelo instruct mais obediente ou uma quantização menos agressiva.

## Tools, resources e memória

Em **Configuração**:

- envie arquivos em **Resources**;
- habilite as tools que o chat pode solicitar;
- aprove cada execução antes que a tool acesse o resource;
- cadastre memória de projeto, longa ou episódica;
- use a busca local para verificar o conteúdo recuperável.

O profiling é ativado pela caixa **Profiling ativo** no compositor. Os arquivos
JSON são gravados em `data/profiling/`.

## Acesso pela rede local

Defina `LAN_ACCESS=true` no `.env`, reinicie o launcher e permita TCP/4200 no
perfil **Privado** do Firewall do Windows. Descubra o IP com `ipconfig` e acesse:

```text
http://IP-DO-PC:4200
```

Django e a API da LLM permanecem em loopback. Não encaminhe portas no roteador
e não exponha esta configuração à internet.

## Testes

```powershell
python backend\manage.py test core

cd frontend
npm run build
cd ..
```

## Estrutura

### Alternative inference engines (Step 8)

The local gateway (`python -m inference.gateway`) keeps `/v1/models` and
`/v1/chat/completions`, including streaming, cancellation and usage. Configure
loopback engine endpoints and public-to-native model IDs in
`inference/engines.example.json`. Run `scripts/dev.ps1 -Backend pytorch`,
`-Backend vllm` or `-Backend trtllm`; omitting the argument prompts for a backend.
One backend serves every agent until shutdown. Inactive project-owned engines
are stopped. Changing the backend requires `scripts/stop.ps1` first.
The application shows the active backend and a unified checkpoint/precision
catalog. Legacy qualified model IDs remain accepted when their precision matches;
legacy per-agent backend fields are ignored. Unsupported model/precision choices
are explicit errors, never substitutes. Requests hold lifecycle leases through
response completion. `/v1/backends/ensure` streams startup progress into the application's
execution trace before tokenization. `/health` includes lifecycle status.
The manager reuses the Windows optimized registry/KV launch configuration and
the existing `~/venvs/vllm` and `~/venvs/trtllm` environments in Ubuntu-24.04.
Logs are in `.logs/managed-ENGINE.log`. Startup waits up to 600 seconds; failed
startup reports its error and cleans up workers. TensorRT-LLM 7B still requires
a validated launch configuration. Set `managed: false` for externally managed
services. Backend and precision are never silently substituted.

Managed PyTorch startup reads the existing `data/inference/multi-models-live.json`
unchanged and preloads CPU masters within the 32 GiB shared host budget. GPU
activation remains on demand, using packed transfers, graph-prefetch scheduling
and pooled KV caching. GPU eviction preserves prepared CPU weights. Idle transfer
and KV buffers and allocator segments are reclaimed before large slab activation;
failed/cancelled invocation ownership and precision pins are explicitly released.
Reusable immutable KV prefixes remain bounded by the existing cache budgets.
Per-model context limits are configured in `inference/context-limits.json` (4096
for the three local Qwen models); they are clamped to model architecture limits
and activation still admits KV/workspace against memory budgets. Context compaction
archives whole redundant failure exchanges, retains valid tool pairs and protects
the original objective and delegated task. Full originals remain in saved artifacts.

Startup prints actual preload states. The chat's model/memory details show current
snapshots, and execution details include per-request host/GPU hits, disk loads,
switch time and measured memory. `.logs/model-lifecycle.json` records transitions
between unloaded, disk loading, RAM resident, GPU transfer and GPU resident.

Native limitations: vLLM and TensorRT-LLM retain engine-owned model/KV management,
not PyTorch CPU residency. These launchers serve one checkpoint per process;
supported checkpoint changes require a restart of that selected engine. The
current unified catalog's 7B NF4 packed representation is not a native BF16
checkpoint and is rejected on native backends. Native 0.5B is not configured,
TensorRT-LLM 7B remains unsupported here, and native context stays at its configured
2048-token limit. Native RAM preloading/residency is not implemented or claimed.

Keep the Windows `.venv-inference` unchanged. The successful manual vLLM
installation uses **Ubuntu 24.04 on WSL2, Python 3.12**, a **user-owned virtual
environment at `~/venvs/vllm`**, **vLLM 0.35.0** and **PyTorch 2.14.0+cu130**.
The `python3.12-dev` package is required: it resolves the Triton compilation
failure caused by a missing `Python.h`. Run package installation and vLLM as
the regular Linux user; only the system package command needs `sudo`.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv python3.12-dev libnuma1
mkdir -p ~/venvs
python3.12 -m venv ~/venvs/vllm
source ~/venvs/vllm/bin/activate
python -m pip install torch==2.14.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install vllm==0.35.0
vllm download-kernels

# Run from the mounted repository, using the existing local checkpoints.
cd /mnt/d/Gustavo/Projetos/multiagentes/local-multi-agent-llm
~/venvs/vllm/bin/python -m inference.native vllm --size 3b
```

**Qwen2.5-3B-Instruct BF16 inference succeeded on the RTX 5070** in this
environment. The saved result is
`data/inference/step8/vllm-3b-bf16.json`; the original checkpoint was reused.
The benchmark records eager execution and context 2048. The launcher defaults
documented below are configuration options, not proof that every option was
used in the manual benchmark.

**TensorRT-LLM 1.3.0 installation, 3B BF16 execution and benchmarking completed
successfully** on this RTX 5070. The working setup is **Ubuntu 24.04 WSL2,
Python 3.12, `~/venvs/trtllm`, CUDA Toolkit 13.4**, with the optimized PyTorch
executor. The original 3B BF16 checkpoint is reused; no compiled TensorRT
engine is required for this executor path. `/v1/models` and
`/v1/chat/completions` were tested on port **1239**. The actual native model ID
is **`qwen2.5-3b-aa8e725`**, and the gateway maps
`trtllm/Qwen2.5-3B-Instruct` to that ID.

The following documents the manually established setup; these installation
commands were not rerun during integration finalization. Provision CUDA Toolkit
13.4 and the Python 3.12/OpenMPI/NUMA development prerequisites in Ubuntu first,
then install the pinned engine into its own user-owned environment:

```bash
python3.12 -m venv ~/venvs/trtllm
source ~/venvs/trtllm/bin/activate
export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install --extra-index-url https://pypi.nvidia.com tensorrt_llm==1.3.0

# Stop the other GPU engine; run from the existing mounted repository:
cd /mnt/d/Gustavo/Projetos/multiagentes/local-multi-agent-llm
~/venvs/trtllm/bin/python -m inference.native trtllm --size 3b
```

The launcher requests `--backend pytorch`, port 1239, context 2048, maximum
three sequences and one GPU. These are launcher settings, not a claim that
every launch flag was captured in the manual benchmark metadata. The saved
result is `data/inference/step8/trtllm-3b-bf16.json`; its configuration records
BF16, WSL2, TensorRT-LLM 1.3.0, the PyTorch executor and context 2048. Preserve
the working environment rather than reinstalling it. TRT-LLM 7B, quantized
checkpoints, compiled TensorRT engine conversion/build/loading, and any new
CUDA Graphs experiments remain unvalidated and were not attempted here.

The corrected gateway mapping was checked against the already-running native
server. One actual request to `/v1/chat/completions` using public ID
`trtllm/Qwen2.5-3B-Instruct` returned **`42`**, that same public response model
ID, and usage of **35 prompt / 3 completion tokens**. This verifies generation
through the gateway, not just model discovery.

The separate application smoke reached the existing Angular API proxy and
Django, advertised the TensorRT-LLM model and accepted the chat, but **ChatRun
15 remained `queued` for 60 seconds**: the existing worker did not consume it
within the smoke-test window. The request was cancelled and the temporary
project removed. Application generation with TensorRT-LLM therefore remains
unverified; no worker debugging, retry or orchestration change was performed.
Both outcomes are recorded in
`data/inference/step8/trtllm-application-check.json` and copied into the committed
plotting snapshot. Native 3B execution/benchmarking and direct gateway
generation are completed; this application blocker is explicitly separate.

`inference.native` uses native BF16 execution, context 2048, maximum three
concurrent sequences and one visible GPU. vLLM uses eager execution and a 0.67
GPU memory fraction; the 7B BF16 configuration requests 10 GB native CPU weight
offload. The TensorRT-LLM launcher targets its optimized PyTorch executor,
with native inflight batching/KV management. Its 7B BF16 weights exceed this
GPU's memory; successful deployment requires a supported native quantized
checkpoint/engine or offload configuration. No equivalence to our packed
Step 7 artifacts is assumed. Pass supported engine-specific flags after `--`
for native quantization, cache or kernel settings, or use `--checkpoint` for a
compatible prequantized checkpoint. TensorRT engine directories also require
the native `--tokenizer` option. Adjust the gateway's native model ID to match
the engine's `/v1/models` response.

Start our existing server on port 1237 (append `--port 1237` to its usual
command), then start the gateway on 1235. Django and Angular keep their existing
addresses. External engine dependencies and caches are isolated in WSL; no
Windows PyTorch package upgrade is needed.

The small direct comparison is `python -m experiments.engines --backend NAME
--model MODEL --pid SERVER_PID --configuration DESCRIPTION --output FILE`.
Run it in the server's OS/environment, using `--url` for the selected endpoint.
It excludes one warmup, measures two serial 32-token requests and three
concurrent requests, and samples RSS and device VRAM every 20 ms. TTFT and TPOT
are HTTP text-stream timings with actual completion token counts; buffered
text prevents exact device token timing. RSS sums the server process tree
(shared pages may be counted repeatedly); VRAM includes display allocations.
Warm workload peaks exclude checkpoint loading. Do not compare these values
with differently scoped device-event or cold-start measurements.

The initial automated installation filled C: and remounted the new WSL virtual
disk read-only. Relocation to `data/wsl/Ubuntu-24.04` recovered disk space; the
successful manual vLLM installation above supersedes that earlier incomplete
attempt. The later manual TensorRT-LLM 3B setup and benchmark also succeeded.
Gateway choices return an explicit
unavailable error when their native service is stopped; no engine is silently
substituted. Windows PyTorch serving remains available.

```text
backend/             Django, API, worker, memória, tools e persistência
frontend/            Angular e editor visual de flows
inference/           serviço local de inferência PyTorch
experiments/         runners de replay numérico e workflows
docs/figures/        measured optimization figures, SVG/PNG and derived plotting data
scripts/dev.ps1      launcher local
data/                banco auxiliar, uploads, usuários e profiling (ignorado)
.logs/               locks e logs locais (ignorado)
.env.example         configuração de referência
```

## Limitações atuais

- autenticação CSV sem hash, indicada apenas para ambiente interno;
- um mesmo modelo normalmente atende todos os agentes para economizar VRAM;
- a qualidade do roteamento depende da capacidade do modelo seguir o protocolo;
- a trilha mostra decisões operacionais e resultados intermediários, não o
  raciocínio interno privado do modelo;
- não há sandbox de sistema operacional para execução arbitrária de código.


## Structured inference interface (architecture Step 1)

`/v1/chat/completions` accepts JSON Schema function definitions in `tools`,
`tool_choice` (`auto`, `none`, `required`, or a named function), nullable
assistant content with multiple `tool_calls`, and matched `tool` results.
Missing/duplicate call IDs and unresolved results are rejected before generation.
The inference service formats and parses responses; only callers execute tools.

Tools-enabled custom PyTorch requests use an explicit schema-constrained
`tool_calls`/`final` decision, rendered through the model's chat template.
[LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer) 0.11.3 masks
logits before temperature/top-p sampling. Function names, argument types and
delegation ID enums come from the caller's actual definitions. Tokenizer trie
data is cached; parser state is private to each request. No model, CUDA, transfer,
residency or KV implementation is replaced. Complete valid tool and final
decisions stop generation immediately. Token limits still apply: a valid prefix
that exhausts the budget remains an error, never an executable partial call.
Direct-answer recovery (`tool_choice: none`) uses unmasked ordinary text and
rejects embedded tool-call syntax, as does the Django client before publishing.
An individual specialist failure does not disable other authorized specialists.
Admission
counts the complete rendered token sequence, including schemas and history,
reserving the requested completion budget. `/v1/models` exposes the custom
service's effective context limit and tool format. Structured streaming buffers
calls until fully parsed, with SSE heartbeats and disconnect cancellation;
ordinary text still streams incrementally. Malformed, incomplete,
and disallowed calls return `invalid_tool_output` (HTTP 502 or an SSE error),
without executable calls. A complete, schema-valid fallback tool-call envelope
ends the logical response: subsequent premature answers are discarded, including
when only that trailing answer hits the length limit. Truncated calls and final
answers are rejected. The configured native adapter uses buffered completions,
so it discards the tail after generation rather than interrupting the engine.
There is no automatic corrective generation. With `tool_choice: none`, complete
ordinary final text is accepted, but embedded tool protocol is rejected.
Malformed structured decisions are rejected. Function arguments are checked using JSON Schema (`jsonschema` in
the inference environment); the demonstration caller revalidates before execution.
Callers remain responsible for execution permissions. Configured native profiles
forward the same decision schema using vLLM's `response_format.json_schema` or
TensorRT-LLM's `response_format: {type: json, schema: ...}`. The TensorRT launcher
enables XGrammar via `inference/trtllm-guided.yaml`. Unsupported native schemas
produce errors; there is no retry without constraints. Native profile forwarding
is protocol-tested; live constrained verification uses the selected PyTorch engine.
See the [vLLM API](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
and [TensorRT-LLM guided decoding](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/guided-decoding.html).

The gateway keeps native engines and their precision/model selections intact.
Configure each native engine's `tool_calling` as `native` only when its server
has the matching parser/template enabled. Otherwise, `json_envelope` uses a
configured local tokenizer per public model and the engine's `context_limit`;
these must match the deployed server. The example configuration uses that adapter
for the existing native launches, which do not enable tool parsers. Unconfigured
tool support fails explicitly. Native mode delegates rendered-token admission to
the native server. Native metrics remain limited to what that backend supplies;
private scheduler controls are not forwarded. The gateway does not substitute
another model or engine.

Django callers can use `complete(..., tools=..., tool_choice=...)` for a complete
choice dictionary, or `stream_structured_chat(...)` for one reconstructed,
validated choice after streaming ends. Calls without `tools` retain the existing
text return contract. Tools are never executed in these client methods.

Run one bounded real exchange with an already-running local model:

```powershell
.\.venv-inference\Scripts\python.exe -m inference.demo_structured --model trtllm/Qwen2.5-3B-Instruct
```

The caller implements integer multiplication and returns the actual product as a
matched tool message before requesting a final answer. Its transcript is saved to
`data/inference/structured-demo.json`, including failures.

The Step 1 real exchange completed on the existing TensorRT-LLM Qwen2.5-3B
endpoint. The model requested `multiply(17, 23)`; the caller validated the schema,
executed multiplication, and returned `{"product": 391}` with the matching call
ID. The model then explained that 17 boxes at 23 dollars each cost 391 dollars
and that multiplication represents repeated addition. The actual two responses,
matched tool result, and execution record are saved in
`inference/structured-demo-result.json`. Earlier premature final output is handled
by accepting only the first complete validated call envelope. The previously
queued application worker smoke test remains a separate integration issue.
No inference benchmarks were repeated. Recursive execution is described below.


## Recursive agent execution (architecture Step 2)

ChatRun and FlowRun now share `core.agent_loop.run_agent`. Outgoing edges authorize
`call_agent(agent_id, task)`; they do not define execution order. Each invocation
has private structured messages and a unique ID. Children return actual answers
and status to their caller, which can delegate again, revisit an agent, or answer.
Only the root publishes the user turn. The existing saved graphs remain usable;
node tools, memory selection, descriptions, temperature and maxTokens survive
version validation. Existing cyclic-graph rejection remains in place.

The function registry exposes enabled resource tools using their existing handlers
and permissions. JSON Schema validation runs before execution, including after
approval. A pending approval saves the complete recursive continuation in the
run's `agent_state`; approval, decline or tool failure resumes it without replaying
completed child/tool work. Cancellation propagates through the whole call tree.
Actual messages, tool arguments/results, child IDs, usage and findings are retained
in the existing run JSON state/events, using migration `0007_recursive_agent_state`.

Limits default to 12 iterations per invocation, child depth 3 (root depth 0), and
32 total LLM calls, including one optional corrective protocol attempt. Configure
`AGENT_MAX_ITERATIONS`, `AGENT_MAX_DEPTH`, `AGENT_MAX_LLM_CALLS` and
`AGENT_MAX_TOKENS` in the existing environment. Exhaustion produces an explicitly
unfinished partial result containing actual contributions; it is not successful
completion. Ordinary tools and agent invocations execute serially. Inference HTTP
streams close before any tool executes, and the gateway serializes structured
agent requests while preserving ordinary native-client batching.

`/v1/chat/tokenize` supplies actual rendered prompt counts for context admission.
The client reserves generation space, shortens bulky optional context/tool content
only when needed, preserves complete assistant/tool pairs and the original task,
and stores full originals behind disclosed references in `agent_state.artifacts`.
Counts are recomputed after compaction; unavailable token counting fails explicitly.
Native deployments must configure a matching local tokenizer/context limit.
Invocation-specific session prefixes remain stable on parent resume. Invocation
and parent headers reach the custom backend, return-to-parent model hints augment
permitted child hints, and adaptive precision stays pinned within an invocation.
The legacy early DELEGATE detector is disabled for these structured requests.

Run one bounded real collaboration using an existing local model:

```powershell
.\.venv314\Scripts\python.exe backend/manage.py migrate
.\.venv314\Scripts\python.exe backend/manage.py demo_recursive_agents --model trtllm/Qwen2.5-3B-Instruct
```

The recorded run in `experiments/recursive-demo-result.json` used the existing
TensorRT-LLM Qwen 3B backend. Root received pricing's actual answer, resumed,
then delegated to shipping twice and produced its own final answer. Seven LLM
calls included one corrective protocol attempt. This demonstrates serial returns,
subsequent delegation and repeated invocation without a hardcoded execution order.
The demonstration invokes the persisted executor directly, not the previously
blocked general worker queue.

The model's task answer was incorrect: it invented free shipping despite the
configured 19-dollar freight policy, reporting 391 instead of the expected 410.
The trace records that quality failure separately from successful orchestration;
no answers or tool results were fabricated by the executor. Deterministic tests
also verify nested recursion, repeat calls, approvals, permissions, cancellation,
budgets and root-only publication. No inference benchmarks were rerun. Application integration is described below.


## Application integration (architecture Step 3)

Start the existing app with `./scripts/dev.ps1` and open
[Local Agent Studio](http://127.0.0.1:4200). Django remains on port 8000 and the
inference gateway on 1235; native model services keep their existing configuration.
The startup script now captures worker logs and verifies its live process lease
through `/api/health` instead of claiming success after merely launching a process.

The worker-queue blocker was an unhandled SQLite `database is locked` error during
read-then-write claiming. Queue claims now use one atomic `UPDATE ... RETURNING`,
the worker retries temporary contention, and its stable OS-held lock prevents
duplicate consumers. A restarted lease owner recovers interrupted running
continuations. PID files cannot strand the queue. SQLite's busy timeout is 30
seconds. Errors and unavailable inference services still produce explicit failed
runs rather than successful placeholder answers.

The existing playbook editor now exposes name, description, system prompt,
backend-independent model ID, temperature, generation token limit, precision role and
available tools per agent. Root selection, node dragging, directed permission
edges, version restore/save and JSON import/export are available. A model's exact
precision must be supported by the global backend. Legacy settings are preserved, and the seed
command creates missing demo versions without replacing user-edited versions.
The editable **Collaborative agents** template contains root, analyst, implementer
and reviewer. Edges grant permissions; no call sequence or reviewer stage is forced.
Narrow layouts expose navigation and agent/playbook selectors as well.

Chat displays a collapsible tree keyed by invocation ID, including delegated
tasks, actual model/backend/precision, function arguments, real results, nested
specialist answers, repeated invocations, returns, timings and errors. The root's
answer appears separately. Existing flat traces remain viewable. SSE reconnects
from the last sequence, deduplicates replayed events, and resumes an active or
approval-paused run after page reload. Cancellation and approval failures continue
following the actual persisted run state. Markdown, tables and fenced code render
through `marked` and Angular HTML sanitization; no HTML trust bypass is used.
A conservative presentation adapter handles an extra JSON-string layer around
fenced Markdown while preserving ambiguous code string literals and stored output.

The browser-submitted demonstration is saved in the **Step 3 — Application
demonstration** project, playbook **Collaborative agents**, run **18**. The worker
consumed the UI request, root obtained actual analyst and implementer answers,
both specialists used the reviewer dynamically, and root returned the correct
410-dollar total and `order_total` implementation (zero quantity returns zero).
The browser was reloaded during execution and restored the nested trace. The
actual events and outputs are committed in `experiments/application-demo-result.json`.
Three model protocol-format errors were corrected within the existing budgets;
they are recorded separately from application failures. The first attempt exposed
context references that were too verbose for the native 2K limit; shorter
references and a nonduplicated root objective fixed admission, verified with
rendered token counts before the successful retry. Full originals remain persisted.
No inference benchmarks or model search were run.

Focused checks:

```powershell
.\.venv314\Scripts\python.exe backend/manage.py test core.test_application core.tests core.test_agent_loop core.test_local_llm_structured
cd frontend
npm run test:ui
npm run build
```

### Calculator and isolated Python tools

Assign `calculator` and `python_execute` individually in the playbook's agent
configuration, then save the version. Assignments survive export/import. Only
assigned tools enter that agent's JSON Schemas; delegation still follows edges.
The calculator runs without approval and interprets a bounded arithmetic AST:
`15% of 240`, `2^8`, `sqrt(81)`, `log10(100)` and `round(pi, 2)` are examples.

Python requires approval by default. Set `result` for a returned value; stdout,
stderr, errors and duration are persisted and shown in the execution tree.
It uses Linux (Windows: WSL `Ubuntu-24.04`), system Python, Bubblewrap 0.9+ and
`libseccomp2` on x86_64. Install these in that environment, for example
`sudo apt install bubblewrap libseccomp2 python3`. A locally extracted Bubblewrap
package at `data/tool-sandbox/runtime/usr/bin/bwrap` is also recognized.
Missing isolation dependencies or unavailable user namespaces refuse execution;
there is no host-interpreter fallback.

Each call gets isolated user/PID/mount/network namespaces, dropped capabilities,
a read-only runtime, private 32 MiB work and 16 MiB temporary filesystems, and
seccomp restrictions denying sockets, child processes and namespace changes.
Host project files and credentials are not mounted. Limits include 256 MiB
address space, bounded output/files/descriptors, CPU time and a 1–30 second wall
timeout (default 5 seconds, excluding WSL supervisor startup). Cancellation kills
the isolated process group. Only system Python's standard library is provided;
project files, installed application packages, network and subprocesses are
unavailable. These tools do not change inference processes or model residency.
