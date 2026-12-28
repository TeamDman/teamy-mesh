# SPDX-License-Identifier: MPL-2.0
"""Synthetic CPU-only dense VAE comparison for the qualified offline container."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

wire = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected unprivileged CPU-only container")
    import engine
    import torch
    from safetensors import safe_open
    from weights import check, FILES, path_for

    torch.set_num_threads(1)
    engine.configure(cpu=True)
    from comfy.ldm.trellis2.vae import SparseStructureDecoder

    path = path_for("shape")
    check(path, FILES["shape"])
    decoder = SparseStructureDecoder(out_channels=1, latent_channels=8, num_res_blocks=2,
                                     channels=[512, 128, 32], num_res_blocks_middle=2)
    with safe_open(str(path), framework="pt", device="cpu") as bundle:
        state = {k.removeprefix("struct_dec."): bundle.get_tensor(k)
                 for k in bundle.keys() if k.startswith("struct_dec.")}
        if len(state) != 74:
            raise ValueError("Unexpected structure decoder")
        decoder.load_state_dict(state, strict=True)
    del state
    decoder = decoder.to(dtype=torch.float32, device="cpu").eval()
    if os.environ.get("MESH_CADDY") == "1":
        manifest = json.loads(Path("/opt/caddy.json").read_text(encoding="utf-8"))
        data = bytearray(Path("/opt/structure.f32").read_bytes())
        if len(data) != 524288 or hashlib.sha256(data).hexdigest() != manifest["structure"]:
            raise ValueError("Unexpected synthetic structure latent")
        latent = torch.frombuffer(data, dtype=torch.float32)
        if not torch.isfinite(latent).all():
            raise ValueError("Nonfinite synthetic structure latent")
        x = latent[:32768]
    else:
        i = torch.arange(32768, dtype=torch.int64)
        x = (((i * 17 + 101) ^ ((i >> 4) * 727)) % 2048 - 1024).float() / 1024.0
    with torch.inference_mode():
        logits = decoder(x.reshape(1, 8, 16, 16, 16))
        if list(logits.shape) != [1, 1, 64, 64, 64] or not torch.isfinite(logits).all():
            raise ValueError("Invalid decoded grid")
        mask = torch.nn.functional.max_pool3d((logits > 0).float(), 2, 2).byte()
        raw = logits.contiguous().numpy().astype("<f4", copy=False).tobytes()
        cells = mask.contiguous().numpy().tobytes()
        header = json.dumps(dict(
            version=torch.__version__, dtype=str(logits.dtype), device=str(logits.device),
            weights=FILES["shape"]["sha256"], count=int(mask.sum()),
            latent=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
            logits=hashlib.sha256(raw).hexdigest(), occupancy=hashlib.sha256(cells).hexdigest()
        ), allow_nan=False).encode()
        wire.write(struct.pack("<I", len(header)) + header + raw + cells)
        wire.flush()


run()
