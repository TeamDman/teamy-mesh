# SPDX-License-Identifier: MPL-2.0
"""Sparse decoder parity. Synthetic coordinates, inside the offline CPU container only."""
import gc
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
    from comfy.ldm.trellis2.vae import FlexiDualGridVaeDecoder, SparseTensor, SparseUnetVaeDecoder
    from comfy.latent_formats import Trellis2ShapeSLAT, Trellis2TexSLAT

    def load(role):
        print("Verifying", role, file=sys.stderr, flush=True)
        path = path_for(role)
        check(path, FILES[role])
        kwargs = dict(model_channels=[1024, 512, 256, 128, 64], latent_channels=32,
                      num_blocks=[4, 16, 8, 4, 0], block_type=["SparseConvNeXtBlock3d"] * 5,
                      up_block_type=["SparseResBlockC2S3d"] * 4, block_args=[{}] * 5)
        if role == "shape":
            net = FlexiDualGridVaeDecoder(resolution=1024, **kwargs)
            prefix = "shape_dec."
        else:
            net = SparseUnetVaeDecoder(out_channels=6, pred_subdiv=False, **kwargs)
            prefix = "txt_dec."
        with safe_open(str(path), framework="pt", device="cpu") as bundle:
            state = {key[len(prefix):]: bundle.get_tensor(key)
                     for key in bundle.keys() if key.startswith(prefix)}
            net.load_state_dict(state, strict=True)
        return net.eval().float()

    group = os.environ.get("MESH_DECODERS", "fixture")
    caddy = os.environ.get("MESH_CADDY") == "1"
    if group not in ("fixture", "cascade", "detail") or caddy != (group != "fixture"):
        raise ValueError("Unrecognized synthetic decoder test")
    manifest = json.loads(Path("/opt/caddy.json").read_text(encoding="utf-8")) if caddy else {}
    metadata = dict(version=torch.__version__, device="cpu", group=group, files={}, inputs={})
    payload = []

    def record(name, value, dtype, is_input=False):
        raw = value.detach().cpu().contiguous().numpy().astype(dtype, copy=False).tobytes()
        info = dict(sha256=hashlib.sha256(raw).hexdigest(), size=len(raw), shape=list(value.shape))
        if is_input:
            metadata["inputs"][name] = info
        else:
            metadata["files"][name] = info
            payload.append(raw)

    def read_pinned(name, size, digest, dtype):
        data = bytearray((Path("/opt") / name).read_bytes())
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Invalid pinned synthetic " + name)
        return torch.frombuffer(data, dtype=dtype)

    def fixture(side, role):
        if caddy:
            grid = manifest["grid" + str(side)]
            count = grid["count"]
            if not 0 < count <= 32768:
                raise ValueError("Invalid synthetic grid")
            mask_name = f"mask-{side}.u8"
            mask = read_pinned(mask_name, side**3, grid["sha256"], torch.uint8).view(side, side, side)
            coords = torch.argwhere(mask[None]).int()
            if coords.shape != (count, 4) or mask.max().item() > 1:
                raise ValueError("Unexpected caddy cell count")
            code = "coarse" if side == 32 else role
            features = code + ".f32"
            samples = read_pinned(features, count * 128, manifest[code], torch.float32).view(32, count)
            if not torch.isfinite(samples).all():
                raise ValueError("Nonfinite caddy latent")
            record(mask_name, mask, "u1", True)
            record(features, samples, "<f4", True)
            fmt = Trellis2ShapeSLAT() if role == "shape" else Trellis2TexSLAT()
            return SparseTensor(feats=fmt.process_out(samples.T).contiguous(), coords=coords)

        mask = torch.zeros(side, side, side, dtype=torch.uint8)
        base = side // 2 - 2
        mask[base:base+4, base:base+4, base:base+3] = 1
        mask[base+1, base+1, base+1] = 0
        mask[base+3, base+2:base+4, base:base+3] = 0
        for axis in (2, 7, 9):
            mask[axis, axis, axis] = 1
        coords = torch.argwhere(mask[None]).int()
        if coords.shape != (44, 4):
            raise RuntimeError("Unexpected fixture count")
        phase = 37 if role == "shape" else 79
        code = torch.arange(44 * 32, dtype=torch.int64)
        samples = (((code * phase + 23) % 1024 - 512).float() / 512).view(32, 44)
        record("mask-" + str(side) + ".u8", mask, "u1", True)
        record(role + ".f32", samples, "<f4", True)
        fmt = Trellis2ShapeSLAT() if role == "shape" else Trellis2TexSLAT()
        return SparseTensor(feats=fmt.process_out(samples.T).contiguous(), coords=coords)

    with torch.inference_mode():
        net = load("shape")
        if group != "detail":
            print("Cascade", file=sys.stderr, flush=True)
            coords = net.upsample(fixture(32, "shape"), upsample_times=4)
            hr = ((coords[:, 1:].float() + 0.5) * (64 / 512)).long().unique(dim=0)
            grid = torch.zeros(64, 64, 64, dtype=torch.uint8)
            grid[hr[:, 0], hr[:, 1], hr[:, 2]] = 1
            record("occupancy-64.u8", grid, "u1")
            del coords, hr, grid
        if group != "cascade":
            print("Surface", file=sys.stderr, flush=True)
            mesh, subs = net(fixture(64, "shape"), return_subs=True)
            vertices, faces = mesh[0]
            record("vertices.f32", torch.stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]], -1), "<f4")
            record("triangles.u32", faces, "<u4")
            for i, sub in enumerate(subs):
                flags = ((sub.feats > 0).long() * (1 << torch.arange(8))).sum(dim=-1)
                record(f"flags-{i}.u8", flags, "u1")
            del net, mesh, vertices, faces
            gc.collect()
            net = load("texture")
            print("Materials", file=sys.stderr, flush=True)
            tex = net(fixture(64, "texture"), guide_subs=subs)
            record("materials.f32", tex.feats * 0.5 + 0.5, "<f4")
        roles = ("shape",) if group == "cascade" else ("shape", "texture")
        metadata["weights"] = {k: FILES[k]["sha256"] for k in roles}
    header = json.dumps(metadata, allow_nan=False).encode()
    wire.write(struct.pack("<I", len(header)) + header)
    for raw in payload:
        wire.write(raw)
    wire.flush()


run()
