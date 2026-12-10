from dataclasses import dataclass, field
from threading import Event
from typing import Callable, Protocol


BASELINE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASELINE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
LARGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LARGE_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


@dataclass(frozen=True)
class ModelKey:
    checkpoint: str
    revision: str
    precision: str
    quantization: str = ""


@dataclass(frozen=True)
class DeviceBudget:
    device_id: str
    total_bytes: int
    budget_bytes: int


@dataclass(frozen=True)
class ModelPlacement:
    model: ModelKey
    devices: tuple[DeviceBudget, ...]


@dataclass(frozen=True)
class GenerationOptions:
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] = ()
    stop_on_output: Callable[[str], bool] | None = field(default=None, repr=False, compare=False)
    allowed_tokens: Callable[[list[int]], list[int]] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class RequestTrace:
    request_id: str
    received_at: float
    run_id: str | None = None
    agent_id: str | None = None
    successors: tuple[dict, ...] = ()
    graph_id: str | None = None
    route_protocol: bool = False
    session_id: str | None = None
    agent_role: str | None = None
    invocation_id: str | None = None
    parent_invocation_id: str | None = None


@dataclass
class GenerationResult:
    text: str
    finish_reason: str
    metrics: dict
    token_ids: list[int] = field(repr=False)


class CapacityError(ValueError):
    pass


class InferenceBackend(Protocol):
    model_id: str
    context_limit: int
    default_max_tokens: int

    def load(self) -> None: ...
    def unload(self) -> None: ...
    def capabilities(self) -> dict: ...
    def memory_stats(self) -> dict: ...
    def encode(self, messages: list[dict]) -> list[int]: ...
    def generate(
        self, prompt: list[int], options: GenerationOptions, trace: RequestTrace,
        cancelled: Event, emit: Callable[[str], None] | None = None,
    ) -> GenerationResult: ...
