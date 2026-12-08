"""Measure sustained pageable/pinned H2D bandwidth and negotiated PCIe link."""
import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import pynvml
import torch


def probe(seconds, size_mib, output):
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    pynvml.nvmlInit()
    stop = Event()
    thread = None
    rows = []
    try:
        device = pynvml.nvmlDeviceGetHandleByUUID(str(props.uuid))
        pci = pynvml.nvmlDeviceGetPciInfo(device)
        pci_bus = pci.busId.decode() if isinstance(pci.busId, bytes) else pci.busId
        stream = torch.cuda.Stream(device=0)
        destination = torch.empty(size_mib * 1024**2, dtype=torch.uint8, device="cuda:0")
        state = {"mode": "warmup"}

        def sample():
            while not stop.wait(.5):
                row = {"kind": "link_sample", "mode": state["mode"], "time": perf_counter(),
                       "generation": pynvml.nvmlDeviceGetCurrPcieLinkGeneration(device),
                       "width": pynvml.nvmlDeviceGetCurrPcieLinkWidth(device),
                       "rx_kib_s": pynvml.nvmlDeviceGetPcieThroughput(device, pynvml.NVML_PCIE_UTIL_RX_BYTES)}
                rows.append(row)

        thread = Thread(target=sample)
        thread.start()
        for pinned in (False, True):
            source = torch.ones(destination.shape, dtype=torch.uint8, pin_memory=pinned)
            mode = "pinned" if pinned else "pageable"
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    destination.copy_(source, non_blocking=pinned)
                end.record()
            end.synchronize()
            state["mode"] = mode
            started = perf_counter()
            copied = 0
            device_ms = 0.0
            while perf_counter() - started < seconds:
                with torch.cuda.stream(stream):
                    start.record()
                    for _ in range(16):
                        destination.copy_(source, non_blocking=pinned)
                    end.record()
                end.synchronize()
                device_ms += start.elapsed_time(end)
                copied += 16 * source.nbytes
            elapsed = perf_counter() - started
            samples = [r for r in rows if r["mode"] == mode]
            summary = {"kind": "transfer_probe", "mode": mode, "gpu": props.name, "pci_bus": pci_bus,
                       "max_generation": pynvml.nvmlDeviceGetMaxPcieLinkGeneration(device),
                       "max_width": pynvml.nvmlDeviceGetMaxPcieLinkWidth(device),
                       "observed_links": sorted({(r["generation"], r["width"]) for r in samples}),
                       "bytes": copied, "device_copy_ms": device_ms, "elapsed_seconds": elapsed,
                       "device_gb_s": copied / device_ms / 1e6, "wall_gb_s": copied / elapsed / 1e9,
                       "peak_rx_kib_s": max((r["rx_kib_s"] for r in samples), default=None),
                       "buffer_bytes": source.nbytes}
            rows.append(summary)
            print(json.dumps(summary), flush=True)
        if not torch.equal(destination.cpu(), source):
            raise RuntimeError("H2D probe changed buffer contents.")
    finally:
        stop.set()
        if thread:
            thread.join()
        pynvml.nvmlShutdown()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15, help="Duration per source type")
    parser.add_argument("--size-mib", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds < 1 or args.size_mib < 1:
        parser.error("Duration and buffer size must be positive.")
    probe(args.seconds, args.size_mib, args.output)
