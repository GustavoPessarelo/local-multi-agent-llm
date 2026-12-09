import json
import logging
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil


logger = logging.getLogger("local_inference")


class MemorySampler:
    def __init__(self, device_memory, interval=0.05):
        self.device_memory = device_memory
        self.interval = interval
        self.process = psutil.Process()
        self.stop = Event()
        self.peaks = {}
        self.samples = 0
        self.thread = Thread(target=self._poll, name="inference-memory", daemon=True)

    def _sample(self):
        values = {
            "process_rss_bytes": self.process.memory_info().rss,
            "host_used_bytes": psutil.virtual_memory().used,
            "device_used_bytes": self.device_memory(),
        }
        for name, value in values.items():
            if value is not None:
                self.peaks[name] = max(value, self.peaks.get(name, 0))
        self.samples += 1

    def _poll(self):
        while not self.stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self._sample()

    def peaks_dict(self):
        return {**{f"peak_{key}": value for key, value in self.peaks.items()},
                "memory_samples": self.samples, "memory_sample_interval_ms": self.interval * 1000}


def elapsed_ms(start, end=None):
    return ((perf_counter() if end is None else end) - start) * 1000


def record_metrics(kind: str, values: dict, destination: Path | None):
    row = json.dumps({"kind": kind, **values}, ensure_ascii=False, allow_nan=False)
    logger.info("%s", row)
    if destination is not None:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(row + "\n")
        except OSError:
            logger.exception("Could not append inference metrics to %s", destination)
