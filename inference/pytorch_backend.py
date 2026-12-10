from dataclasses import asdict
from pathlib import Path
from threading import Event
from time import perf_counter

import pynvml
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from torch.nn.attention import sdpa_kernel, SDPBackend

from .backend import (
    CapacityError, DeviceBudget, GenerationOptions, GenerationResult, ModelKey, ModelPlacement, RequestTrace,
)
from .telemetry import MemorySampler, elapsed_ms, record_metrics
from .offload import CopyStats, OffloadOptions, load_offloaded, request_workspace_bytes


class ChatTextStreamer:
    """Stream complete characters from Qwen's byte-level decoder."""

    def __init__(self, tokenizer, stop, emit):
        self.tokenizer = tokenizer
        self.pending_tokens = []
        self.stop = stop
        self.emit = emit
        self.pending = ""
        self.chunks = []
        self.stopped = False

    def _decode(self):
        return self.tokenizer.decode(self.pending_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def put(self, token: int):
        self.pending_tokens.append(token)
        text = self._decode()
        if text.endswith("\ufffd"):
            return
        self.pending_tokens.clear()
        self._publish(text)

    def end(self):
        self._publish(self._decode(), stream_end=True)
        self.pending_tokens.clear()

    def _publish(self, text, stream_end=False):
        if self.stopped:
            return
        text = self.pending + text
        cut = min((text.find(stop) for stop in self.stop if stop in text), default=len(text))
        self.stopped = cut < len(text)
        visible = text[:cut]
        keep = 0
        if not self.stopped and not stream_end:
            keep = max(
                (size for stop in self.stop for size in range(1, min(len(stop), len(visible) + 1))
                 if visible.endswith(stop[:size])),
                default=0,
            )
        self.pending = visible[-keep:] if keep else ""
        visible = visible[:-keep] if keep else visible
        if visible:
            self.chunks.append(visible)
            if self.emit is not None:
                self.emit(visible)


class PyTorchBackend:
    attention = "sdpa"
    attention_kernel = "auto"
    device = torch.device("cuda:0")

    def __init__(
        self, model: ModelKey, source: str, context_limit: int, default_max_tokens: int,
        budget_bytes: int | None = None, metrics_path: Path | None = None, offload: OffloadOptions | None = None,
    ):
        self.key = model
        self.model_id = model.checkpoint
        self.source = source
        self.context_limit = context_limit
        self.default_max_tokens = default_max_tokens
        self.requested_budget = budget_bytes
        self.metrics_path = metrics_path
        self.offload_options = offload
        self.offload_state = None
        self.model = self.tokenizer = self.placement = self.nvml_device = None
        self.nvml_initialized = False
        self.kv_manager = self.kv_request = None

    def load(self):
        if self.model is not None:
            return
        self.initialize_device()
        started = perf_counter()
        try:
            with MemorySampler(self._device_used) as memory:
                kwargs = {"revision": self.key.revision, "trust_remote_code": False}
                self.tokenizer = AutoTokenizer.from_pretrained(self.source, **kwargs)
                if self.offload_options is None:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.source, **kwargs, dtype=torch.bfloat16, device_map={"": str(self.device)},
                        attn_implementation=self.attention, use_safetensors=True,
                    ).eval()
                    if not all(p.device == self.device and p.dtype == torch.bfloat16 for p in self.model.parameters()):
                        raise RuntimeError("Expected all model parameters on cuda:0 in BF16.")
                else:
                    self.model, self.offload_state = load_offloaded(
                        self.source, self.key.revision, self.placement.devices[0], self.context_limit, self.offload_options,
                    )
                    self.placement = ModelPlacement(self.key, (*self.placement.devices, self.offload_state.host))
                self.context_limit = min(self.context_limit, self.model.config.max_position_embeddings)
                eos = self.model.generation_config.eos_token_id
                self.eos_ids = set(eos if isinstance(eos, list) else [eos])
                torch.cuda.synchronize(self.device)
            record_metrics("model_load", {
                **self.capabilities(), **memory.peaks_dict(), **self._allocator_stats(),
                "load_ms": elapsed_ms(started),
            }, self.metrics_path)
        except BaseException:
            self.unload()
            raise

    def initialize_device(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("A CUDA GPU with native BF16 support is required.")
        props = torch.cuda.get_device_properties(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        reserve = 512 * 1024**2
        available = free - reserve
        budget = self.requested_budget if self.requested_budget is not None else min(10 * 1024**3, available)
        if not 0 < budget <= available:
            raise CapacityError(f"GPU budget must be between 1 and {available} bytes on {self.device}.")
        self.placement = ModelPlacement(self.key, (DeviceBudget(str(self.device), total, budget),))
        self.gpu_name = props.name
        self.compute_capability = [props.major, props.minor]
        try:
            pynvml.nvmlInit()
            self.nvml_initialized = True
            self.nvml_device = pynvml.nvmlDeviceGetHandleByUUID(str(props.uuid))
        except (AttributeError, pynvml.NVMLError):
            self.nvml_device = None
        torch.cuda.set_per_process_memory_fraction(budget / total, self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def unload(self):
        if self.offload_state and self.offload_state.pipeline:
            self.offload_state.pipeline.close()
        self.model = self.tokenizer = self.offload_state = None
        torch.cuda.empty_cache()
        if self.nvml_initialized:
            pynvml.nvmlShutdown()
            self.nvml_initialized = False
            self.nvml_device = None

    def capabilities(self):
        return {
            **({"offload": self.offload_state.describe()} if self.offload_state else {}),
            "backend": "pytorch", "model": asdict(self.key), "devices": [asdict(item) for item in self.placement.devices],
            "gpu": self.gpu_name, "compute_capability": self.compute_capability, "attention": self.attention,
            "attention_kernel": self.attention_kernel,
            "cuda_allocator": torch.cuda.memory.get_allocator_backend(),
            "context_limit": self.context_limit, "default_max_tokens": self.default_max_tokens,
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "device_memory_source": "nvml" if self.nvml_device is not None else "cuda",
        }

    def _device_used(self):
        if self.nvml_device is not None:
            try:
                return pynvml.nvmlDeviceGetMemoryInfo(self.nvml_device).used
            except pynvml.NVMLError:
                pass
        free, total = torch.cuda.mem_get_info(self.device)
        return total - free

    def _allocator_stats(self):
        stats = torch.cuda.memory_stats(self.device)
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            "cuda_allocation_count": stats.get("allocation.all.allocated", 0),
            "cuda_segment_allocation_count": stats.get("segment.all.allocated", 0),
            "cuda_allocation_retries": stats.get("num_alloc_retries", 0),
        }

    def memory_stats(self):
        return {
            "allocated_bytes": torch.cuda.memory_allocated(self.device),
            "reserved_bytes": torch.cuda.memory_reserved(self.device),
            "device_used_bytes": self._device_used(),
            **self._allocator_stats(),
        }

    def encode(self, messages: list[dict]) -> list[int]:
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

    @staticmethod
    def _select_token(logits, options, generator):
        if options.temperature < torch.finfo(torch.float32).tiny:
            return logits.argmax(dim=-1, keepdim=True)
        scores = logits.float()
        scores = (scores - scores.amax(dim=-1, keepdim=True)) / options.temperature
        if options.top_p < 1:
            sorted_scores, indices = scores.sort(descending=True)
            probs = sorted_scores.softmax(dim=-1)
            probs.masked_fill_(probs.cumsum(dim=-1) - probs >= options.top_p, 0)
            return indices.gather(-1, torch.multinomial(probs, 1, generator=generator))
        return torch.multinomial(scores.softmax(dim=-1), 1, generator=generator)

    def forward_cached(self, inputs, cache):
        if self.attention_kernel == "cudnn":
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True):
                return self.model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return self.model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def request_workspace_bytes(self, prompt_tokens):
        # Windows SDPA can select the dense GQA math fallback even with packed weights.
        return request_workspace_bytes(self.model.config, prompt_tokens, self.offload_state.dequant_workspace_bytes,
            self.attention_kernel, any(p.execution_device != "cpu" for p in self.offload_state.layers))

    def tokens(self, prompt, options, cancelled):
        """Yield a token ID and its raw logits after each synchronized step."""
        generator = None
        if options.seed is not None and options.temperature:
            generator = torch.Generator(device=self.device).manual_seed(options.seed)
        transaction = self.kv_request
        cache = transaction.cache if transaction else DynamicCache(config=self.model.config)
        pipeline = self.offload_state.pipeline if self.offload_state else None
        if pipeline is not None:
            pipeline.reset()
        reused = transaction.reused if transaction else 0
        inputs = torch.tensor([prompt[reused:]], dtype=torch.long, device=self.device)
        consumed = prompt[reused:]
        generated = []
        for _ in range(options.max_tokens):
            if cancelled.is_set():
                return
            started = perf_counter()
            output = self.forward_cached(inputs, cache)
            cache = output.past_key_values
            if transaction:
                transaction.tokens.extend(consumed)
            logits = output.logits[:, -1, :]
            if options.allowed_tokens is not None:
                allowed = options.allowed_tokens(generated)
                allowed = [token for token in allowed if 0 <= token < logits.shape[-1]]
                if not allowed:
                    raise ValueError('Structured decoding vocabulary has no valid token.')
                mask = torch.full_like(logits, float('-inf'))
                mask[:, allowed] = 0
                logits = logits + mask
            inputs = self._select_token(logits, options, generator)
            token = inputs.item()
            generated.append(token)
            consumed = [token]
            if pipeline is not None:
                pipeline.collect()
            ended = perf_counter()
            yield token, logits, started, ended

    @torch.inference_mode()
    def generate(self, prompt: list[int], options: GenerationOptions, trace: RequestTrace,
                 cancelled: Event, emit=None, on_token=None) -> GenerationResult:
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats(self.device)
        if self.offload_state:
            self.offload_state.copies = CopyStats()
        token_ids = []
        first = last = None
        prefill_ms = decode_ms = 0.0
        reason = "length"
        status = "completed"
        streamer = ChatTextStreamer(self.tokenizer, options.stop, emit) if emit is not None or options.stop else None
        memory = MemorySampler(self._device_used)
        kv_metrics = None
        try:
            with memory:
                if self.kv_manager is not None and not cancelled.is_set():
                    self.kv_request = self.kv_manager.begin(self, prompt, options, trace)
                for token, _, step_started, last in self.tokens(prompt, options, cancelled):
                    if first is None:
                        first = last
                        prefill_ms = elapsed_ms(step_started, last)
                    else:
                        decode_ms += elapsed_ms(step_started, last)
                    token_ids.append(token)
                    if token in self.eos_ids:
                        if on_token is not None:
                            on_token(token_ids, elapsed_ms(step_started, last), True)
                        reason = "stop"
                        break
                    if streamer is not None:
                        streamer.put(token)
                    structured_done = bool(options.stop_on_output and options.stop_on_output(
                        self.tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)))
                    if on_token is not None:
                        on_token(token_ids, elapsed_ms(step_started, last),
                                 len(token_ids) == options.max_tokens or cancelled.is_set()
                                 or structured_done or (streamer is not None and streamer.stopped))
                    if structured_done or (streamer is not None and streamer.stopped):
                        reason = "stop"
                        break
                if streamer is not None:
                    if not cancelled.is_set():
                        streamer.end()
                    if streamer.stopped:
                        reason = "stop"
                    text = "".join(streamer.chunks)
                else:
                    text = self.tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        except torch.OutOfMemoryError as exc:
            status = "oom"
            raise CapacityError("CUDA memory budget exhausted for this request.") from exc
        except BaseException:
            status = "failed"
            raise
        finally:
            if self.kv_request is not None:
                transaction, self.kv_request = self.kv_request, None
                kv_metrics = transaction.close(status == "completed" and not cancelled.is_set(), prefill_ms)
            if cancelled.is_set() and status != "oom":
                status = "cancelled"
                reason = "cancelled"
            duration = elapsed_ms(started, last) if last is not None else 0
            metrics = {
                **(asdict(self.offload_state.copies) if self.offload_state and not self.offload_state.reference else {}),
                **({"placement": self.offload_state.describe()} if self.offload_state else {}),
                **({"transfers": self.offload_state.pipeline.metrics()}
                   if self.offload_state and self.offload_state.pipeline else {}),
                "request_id": trace.request_id, "run_id": trace.run_id, "agent_id": trace.agent_id,
                "session_id": trace.session_id,
                "agent_role": trace.agent_role,
                "invocation_id": trace.invocation_id, "parent_invocation_id": trace.parent_invocation_id,
                "attention_kernel": self.attention_kernel,
                "cuda_allocator": torch.cuda.memory.get_allocator_backend(),
                "successors": trace.successors, "model": asdict(self.key), "status": status, "finish_reason": reason,
                "temperature": options.temperature, "top_p": options.top_p, "seed": options.seed,
                "prompt_tokens": len(prompt), "generated_tokens": len(token_ids),
                "eos_token_ids": sorted(self.eos_ids),
                "constrained_decoding": options.allowed_tokens is not None,
                "queue_and_prepare_ms": elapsed_ms(trace.received_at, started),
                "prefill_ms": prefill_ms, "decode_ms": decode_ms,
                "ttft_ms": elapsed_ms(trace.received_at, first) if first is not None else None,
                "tpot_ms": elapsed_ms(first, last) / (len(token_ids) - 1) if len(token_ids) > 1 else None,
                "generation_ms": duration,
                "output_tokens_per_second": len(token_ids) * 1000 / duration if duration else None,
                **({"kv_cache": kv_metrics} if kv_metrics is not None else {}),
                **memory.peaks_dict(), **self._allocator_stats(),
            }
            record_metrics("request", metrics, self.metrics_path)
        return GenerationResult(text, reason, metrics, token_ids)
