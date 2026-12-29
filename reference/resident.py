# SPDX-License-Identifier: MPL-2.0
"""Stdio adapter for localhost/teamy-trellis:1. Run only inside Mesh's offline worker."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time

# Keep third-party progress, warnings and native printf away from binary framing.
wire = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)


def event(phase, **kwargs):
    wire.write(json.dumps(dict(phase=phase, **kwargs), allow_nan=False).encode() + b"\n")
    wire.flush()


def initialize(variant, memory, export_only=False):
    event("importing reference")
    import engine
    import torch

    # The host charges the setup envelope until this gate. After init,
    # actual driver memory is included in the next free-memory reading.
    event("initializing CUDA", gate_reserved_mib=0)
    if sys.stdin.buffer.readline(32) != b"proceed\n":
        raise RuntimeError("Host withdrew GPU admission")
    if export_only:
        # Enforce the cold replay limit before importing the GPU exporter.
        torch.cuda.init()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(3072 * 2**20 / total, device=0)
    engine.configure(cpu=False)
    torch.cuda.init()
    stage = engine.stage
    active = []

    def peaks():
        # Nested export operations reset this process's peak counters. Fold
        # each interval into all enclosing scopes before any reset.
        reserved = torch.cuda.max_memory_reserved()
        allocated = torch.cuda.max_memory_allocated()
        for row in active:
            row["peak_reserved_bytes"] = max(row["peak_reserved_bytes"], reserved)
            row["peak_allocated_bytes"] = max(row["peak_allocated_bytes"], allocated)

    @contextlib.contextmanager
    def observed(times, key):
        # Only this process's current allocator reservation counts as resident.
        # Round down to avoid crediting unavailable memory. The host rechecks
        # board headroom and game activity while holding the common GPU lease.
        event(key, gate_reserved_mib=torch.cuda.memory_reserved() // 2**20)
        if sys.stdin.buffer.readline(32) != b"proceed\n":
            raise RuntimeError("Host withdrew GPU admission")
        if active:
            peaks()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_reserved()
        allocated = torch.cuda.memory_allocated()
        row = dict(stage=key, reserved_before_bytes=before, peak_reserved_bytes=before,
                   allocated_before_bytes=allocated, peak_allocated_bytes=allocated)
        if export_only:
            row["allocator_ceiling_mib"] = 3072
        memory.append(row)
        active.append(row)
        try:
            with stage(times, key):
                yield
        finally:
            peaks()
            active.pop()
            row["incremental_reserved_bytes"] = row["peak_reserved_bytes"] - before

    engine.stage = observed
    if export_only:
        return None
    original_check = engine.check

    def verified(path, spec):
        event("checking " + path.stem)
        original_check(path, spec)

    engine.check = verified
    engine.verify(variant, with_dino=True)
    with torch.inference_mode(), engine.stage({}, "loading models"):
        return engine.load_models(variant)


def run():
    from types import SimpleNamespace
    source = Path("/tmp/mesh-input.png")
    output = Path("/tmp/mesh-result.bin")
    export_only = "replay_contour" in globals()
    models = None
    variant = None
    memory = []
    for line in sys.stdin.buffer:
        job = json.loads(line)
        args = SimpleNamespace(**job["settings"])
        if args.variant not in ("turbo", "stock") or args.resolution != 1024:
            raise ValueError("Unsupported workflow")
        if args.exporter not in ("native", "hybrid", "voyager"):
            raise ValueError("Unsupported exporter")
        if args.texture not in (512, 1024, 2048, 4096) or args.remesh not in (64, 128, 256, 512):
            raise ValueError("Unsupported texture or remesh resolution")
        if not 0 <= args.seed < 2**31 or not 1 <= args.triangles < 2**31:
            raise ValueError("Invalid seed or triangle count")
        length = job["length"]
        if not 0 < length <= 256 * 2**20:
            raise ValueError("Input exceeds the image transfer budget")
        data = sys.stdin.buffer.read(length)
        if len(data) != length:
            raise EOFError("Truncated input")
        mode = job.get("capture")
        if mode not in (None, "terminal", "structure", "sparse", "steps", "decoders", "decoder-layers", "contour"):
            raise ValueError("Unrecognized diagnostic mode")
        operators = mode == "structure"
        sparse_operators = mode in ("sparse", "steps")
        step_inputs = mode == "steps"
        if export_only and (mode != "contour" or variant is not None):
            raise ValueError("Use a fresh export-only contour session")
        tracing = mode is not None
        if tracing:
            if models is not None:
                raise ValueError("Only a cold caddy capture is supported")
            validate_trace(data, args)
        start = time.perf_counter()
        if not export_only:
            source.write_bytes(data)
            del data
        try:
            memory.clear()
            warm = models is not None
            if not warm:
                variant = args.variant
                models = initialize(variant, memory, export_only)
            if args.variant != variant:
                raise ValueError("Variant mismatch on the resident worker")
            import torch
            import engine
            capture = caddy_capture(operators, sparse_operators, step_inputs, mode == "decoders", mode == "decoder-layers", mode == "contour") if tracing and not export_only else contextlib.nullcontext()
            with torch.inference_mode(), capture:
                timings = {}
                if export_only:
                    stats = replay_contour(data, output, args, timings)
                    del data
                else:
                    stats = engine.generate(models, source, output, args, timings)
                torch.cuda.synchronize()
            elapsed = round((time.perf_counter() - start) * 1000)
            event("result", length=output.stat().st_size, worker_ms=elapsed,
                  warm=warm, stages=timings, stats=stats, gpu_stages=memory)
            with output.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    wire.write(block)
                wire.flush()
        finally:
            if not export_only:
                source.unlink(missing_ok=True)
            output.unlink(missing_ok=True)


try:
    run()
except Exception as exc:
    event("error", error=f"{type(exc).__name__}: {exc}")
    raise
