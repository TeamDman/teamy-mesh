# SPDX-License-Identifier: MPL-2.0
"""Synthetic-only CPU parity probe. Only for offline localhost/teamy-trellis:1."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

wire = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)


def trace(model, item, encode):
    """Probe activated features only, never serialize parameters."""
    import torch

    recorded = {}
    def capture(name, tensor):
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        raw = tensor.detach().float().contiguous().reshape(-1)
        indices = torch.arange(0, raw.numel(), 257, dtype=torch.long)
        recorded[name] = dict(
            dims=list(tensor.shape), dtype=str(tensor.dtype),
            sha256=hashlib.sha256(raw.numpy().astype("<f4", copy=False).tobytes()).hexdigest(),
            values=raw[indices].tolist(),
        )

    core = model.model
    core.register_forward_pre_hook(lambda module, inputs: capture("normalized", inputs[0]))
    names = {"embeddings", "layer.0.norm1", "layer.0.attention.q_proj",
             "layer.0.attention.k_proj", "layer.0.attention.v_proj", "layer.0.attention.o_proj",
             "layer.0.norm2", "layer.0.mlp.down_proj"}
    names.update(f"layer.{i}" for i in (0, 1, 5, 11, 17, 23))
    for name, unit in core.named_modules():
        if name in names:
            unit.register_forward_hook(
                lambda module, inputs, output, key=name: capture(key, output))
    capture("output", encode(model, item, 512))
    wire.write(json.dumps(dict(
        mean=model.image_mean, std=model.image_std, probe=recorded,
        dtype=str(next(core.parameters()).dtype)
    ), allow_nan=False).encode())
    wire.flush()


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected unprivileged CPU-only container")
    import engine
    import torch
    from weights import check, FILES, path_for

    torch.set_num_threads(1)
    engine.configure(cpu=True)
    import comfy.model_management as mm
    import comfy.utils
    from comfy_extras.nodes_trellis2 import _dinov3_encode

    if mm.get_torch_device().type != "cpu":
        raise RuntimeError("Expected CPU model management")
    check(path_for("dino"), FILES["dino"])
    source = Path("/opt/input.png")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9":
        raise ValueError("Expected the archived synthetic tea caddy")
    with torch.inference_mode():
        model = engine.encoder()
        mm.load_model_gpu(model.patcher)  # The configured target is CPU.
        item = engine.crop(source)[..., :3].movedim(-1, 1).contiguous()
        if os.environ.get("MESH_TRACE") == "1":
            trace(model, item, _dinov3_encode)
            return
        for side in (512, 1024):
            pixels = comfy.utils.common_upscale(item, side, side, "lanczos", "disabled")
            rgb = pixels.movedim(1, -1).mul(255).round().byte().contiguous().numpy().tobytes()
            tokens = _dinov3_encode(model, item, side)
            if list(tokens.shape) != [1, (side // 16)**2 + 5, 1024]:
                raise RuntimeError("Unexpected sequence dimensions")
            if not torch.isfinite(tokens).all():
                raise RuntimeError("Non-finite reference features")
            raw = tokens.float().contiguous().numpy().astype("<f4", copy=False).tobytes()
            metadata = json.dumps(dict(
                side=side, shape=list(tokens.shape), source_sha256=digest,
                pixel_sha256=hashlib.sha256(rgb).hexdigest(),
                sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                device=str(tokens.device), dtype=str(tokens.dtype), torch=torch.__version__,
                dino=FILES["dino"]["sha256"],
            ), allow_nan=False).encode()
            wire.write(struct.pack("<I", len(metadata)))
            wire.write(metadata)
            wire.write(raw)
            wire.flush()


run()
