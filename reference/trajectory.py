# SPDX-License-Identifier: MPL-2.0
"""Stream independently resumable Euler steps from an isolated synthetic CPU pass."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(tensor):
    return tensor.contiguous().numpy().astype("<f4", copy=False).tobytes()


def measure(wire, predict, noise, sigmas, guidance, metadata):
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected the unprivileged CPU probe")
    if os.environ.get("MESH_CADDY") != "1" or os.environ.get("MESH_TRAJECTORY") != "1":
        raise RuntimeError("Expected the synthetic schedule probe")
    import torch
    from comfy.k_diffusion.sampling import sample_euler

    start = int(os.environ["MESH_AFTER"])
    until = int(os.environ["MESH_THROUGH"])
    total = len(sigmas) - 1
    if not 0 <= start < until <= total or total not in (4, 12):
        raise ValueError("Invalid step range")
    if noise.dtype != torch.float32 or noise.device.type != "cpu" or noise.numel() > 32 * 32768:
        raise ValueError("Expected bounded FP32 noise")

    fields = dict(metadata, device="cpu", dtype=str(noise.dtype), total=total, version=torch.__version__,
                  noise=digest(encoded(noise)), version_format=1)
    previous = fields["noise"]
    x = noise
    if start:
        # Only accept the final completed record of the matching reference chain.
        # A native step is never substituted for an earlier reference prediction.
        packet = Path("/opt/previous.bin").read_bytes()
        if digest(packet) != os.environ["MESH_PREVIOUS"]:
            raise ValueError("Previous reference packet changed")
        size, = struct.unpack("<I", packet[:4])
        if not 2 <= size <= 65536 or len(packet) != 4 + size + noise.numel() * 4:
            raise ValueError("Invalid previous reference dimensions")
        receipt = json.loads(packet[4:4 + size])
        raw = bytearray(packet[4 + size:])
        previous = digest(raw)
        if (any(receipt.get(k) != v for k, v in fields.items()) or receipt["completed"] != start
                or receipt["latent"] != previous or receipt["sigmas"] != sigmas[start-1:start+1].tolist()
                or receipt["guidance"] != guidance(sigmas[start-1])):
            raise ValueError("Different reference stage, schedule or inputs")
        x = torch.frombuffer(raw, dtype=torch.float32).reshape_as(noise)
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite restored sample")

    # Pinned sample_euler with s_churn=0 uses only x and this pair of
    # adjacent sigmas. Retain the current prediction at full precision.
    for i in range(start, until):
        print(f"{fields['stage']} reference step {i+1}/{total}", file=sys.stderr, flush=True)
        started = time.monotonic()
        interval = sigmas[i:i+2]
        x = sample_euler(predict, x, interval, disable=True, s_churn=0.0)
        if not torch.isfinite(x).all() or x.shape != noise.shape or x.dtype != noise.dtype:
            raise ValueError("Invalid Euler result")
        output = encoded(x)
        header = dict(fields, completed=i + 1, sigmas=interval.tolist(), guidance=guidance(interval[0]),
                      previous=previous, latent=digest(output), seconds=time.monotonic() - started)
        data = json.dumps(header, allow_nan=False).encode()
        wire.write(struct.pack("<I", len(data)) + data + output)
        wire.flush()
        previous = header["latent"]
