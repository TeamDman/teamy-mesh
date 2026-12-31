# SPDX-License-Identifier: MPL-2.0
"""Shared, synthetic-only measurements inside an isolated CUDA container."""
import hashlib
import json
import os
from pathlib import Path
import time

import torch

ROOT = Path("/out")
STARTED = time.monotonic()
MIB = 1024 * 1024
LIMIT_MIB = int(os.environ["MESH_LIMIT_MIB"])
FLOOR_MIB = int(os.environ["MESH_FLOOR_MIB"])
assert FLOOR_MIB >= 2048 and 0 < LIMIT_MIB <= 16384
assert not any(os.getenv(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
assert hashlib.sha256(Path("/input.png").read_bytes()).hexdigest() == "5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9"
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
torch.cuda.set_per_process_memory_fraction((LIMIT_MIB * MIB) / torch.cuda.get_device_properties(0).total_memory)
torch.set_num_threads(1)


def check(stage, **extra):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    if free < FLOOR_MIB * MIB + max(0, LIMIT_MIB * MIB - reserved):
        raise RuntimeError(f"{stage} deferred, {free // MIB} MiB free and {reserved // MIB} MiB reserved")
    usage = Path("/sys/fs/cgroup/memory.current")
    used_mib = int(usage.read_text()) // MIB if usage.is_file() else None
    row = dict(stage=stage, elapsed=time.monotonic()-STARTED, free_mib=free//MIB, container_mib=used_mib,
               reserved_mib=reserved//MIB, peak_reserved=torch.cuda.max_memory_reserved(),
               peak_allocated=torch.cuda.max_memory_allocated(), **extra)
    print(json.dumps(row, separators=(",", ":")), flush=True)
    with (ROOT / "progress.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, separators=(",", ":")) + "\n")


def save(name, tensor):
    data = tensor.detach().cpu().contiguous()
    assert data.dtype in (torch.float32, torch.int32, torch.int64, torch.float16, torch.bfloat16)
    raw = data.view(torch.uint8).numpy().tobytes()
    dest = ROOT / (name + ".bin")
    with dest.open("xb") as output:
        output.write(raw)
    meta = dict(shape=list(data.shape), dtype=str(data.dtype), sha256=hashlib.sha256(raw).hexdigest())
    (ROOT / (name + ".json")).write_text(json.dumps(meta), encoding="utf-8")
    return meta


check("startup", torch_version=torch.__version__, cuda=torch.version.cuda)
