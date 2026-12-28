# SPDX-License-Identifier: MPL-2.0
"""Turbo Euler steps on the small asymmetric grid or a pinned caddy mask."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

wire = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected an unprivileged CPU-only container")
    import engine
    import torch
    from safetensors import safe_open
    from weights import check, FILES, path_for

    torch.set_num_threads(1)
    engine.configure(cpu=True)
    import comfy.model_sampling as ms
    import comfy.ops
    import comfy.sample
    import comfy.samplers
    from comfy.k_diffusion.sampling import sample_euler
    from comfy.ldm.trellis2.model import SLatFlowModel, Trellis2

    class Schedule(ms.ModelSamplingDiscreteFlow, ms.CONST):
        pass

    stage = os.environ["MESH_FLOW"]
    name, mode, side, tokens, steps, seed = {
        "shape512": ("img2shape_512", "shape_generation_512", 32, 1029, 4, 42),
        "shape1024": ("img2shape", "shape_generation", 64, 4101, 4, 42),
        "texture": ("shape2txt", "texture_generation", 64, 4101, 12, 43),
    }[stage]
    mask = Path("/opt/mask.u8").read_bytes()
    caddy = None
    if os.environ.get("MESH_CADDY") == "1":
        caddy = json.loads(Path("/opt/caddy.json").read_text(encoding="utf-8"))
    test_grid = caddy["grid" + str(side)] if caddy is not None else None
    expected_count = test_grid["count"] if test_grid is not None else 44
    if not (1 <= expected_count <= 32768) or len(mask) != side ** 3 or max(mask) > 1:
        raise ValueError("Unexpected mask dimensions or values")
    expected_sha = test_grid["sha256"] if test_grid is not None else {
        32: "3b948a5734e4e985405d8ea6e772541f22734500ecc6069a3dd85e353cc3f9a3",
        64: "cf6451ea71357f7c97f975029cedd163f057f4e9370c61d74c0b0072a5eb1267",
    }[side]
    if sha(mask) != expected_sha:
        raise ValueError("Unexpected occupancy fixture")
    grid = torch.frombuffer(bytearray(mask), dtype=torch.uint8).reshape(1, side, side, side)
    coords = torch.argwhere(grid.bool()).int()
    if coords.shape != (expected_count, 4):
        raise ValueError("Unexpected active cells")
    raw = Path("/opt/conditioning.f32").read_bytes()
    if caddy is not None and sha(raw) != caddy["conditioning" + str(side * 16)]:
        raise ValueError("Unexpected caddy conditioning")
    if len(raw) != tokens * 1024 * 4:
        raise ValueError("Unexpected conditioning size")
    image = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(1, tokens, 1024)
    if not torch.isfinite(image).all():
        raise ValueError("Non-finite conditioning")
    shape = None
    if stage == "texture":
        shape = Path("/opt/shape.f32").read_bytes()
        wanted = caddy["shape"] if caddy is not None else "d4f77a136a4e79942efb188b64b56e4f6cad119655c852c95c9426f6f1c412e4"
        if len(shape) != 32 * expected_count * 4 or sha(shape) != wanted:
            raise ValueError("Unexpected shape fixture")
    schedule = Schedule()
    schedule.set_parameters(shift=3.0)
    scheduler = comfy.samplers.simple_scheduler if stage == "shape1024" else comfy.samplers.normal_scheduler
    sigmas = scheduler(schedule, steps)
    if sigmas.numel() != steps + 1 or sigmas[0].item() != 1.0:
        raise ValueError("Unexpected schedule")
    path = path_for("turbo")
    check(path, FILES["turbo"])
    core = SLatFlowModel(
        resolution=side, in_channels=64 if shape else 32, out_channels=32,
        model_channels=1536, cond_channels=1024, num_blocks=30, num_heads=12,
        mlp_ratio=5.3334, share_mod=True, qk_rms_norm=True, qk_rms_norm_cross=True,
        operations=comfy.ops.disable_weight_init, dtype=torch.float32, device="cpu",
    )
    prefix = "model." + name + "."
    with safe_open(str(path), framework="pt", device="cpu") as bundle:
        state = {key[len(prefix):]: bundle.get_tensor(key)
                 for key in bundle.keys() if key.startswith(prefix)}
        if len(state) != 640:
            raise ValueError("Unexpected flow parameter count")
        core.load_state_dict(state, strict=True)
    del state

    # Bind the real Comfy forward dispatcher to the selected subnetwork. This
    # avoids allocating the three unused weight sets in the reference container.
    class OneStage(torch.nn.Module):
        forward = Trellis2.forward
        image_attn_mode_shape = image_attn_mode_texture = "global"

    model = OneStage()
    setattr(model, name, core)
    model.eval()
    extra = dict(
        embeds=image,
        trellis2_generation_mode=mode,
        trellis2_coords=coords,
        trellis2_coord_counts=torch.tensor([expected_count], dtype=torch.int64),
    )
    if shape:
        extra["trellis2_shape_slat"] = torch.frombuffer(
            bytearray(shape), dtype=torch.float32).reshape(32, expected_count).T.contiguous()

    def predict(x, sigma):
        velocity = model(x, schedule.timestep(sigma), image, **extra)
        return schedule.calculate_denoised(sigma, velocity, x)

    with torch.inference_mode():
        noise = comfy.sample.prepare_noise(torch.zeros(1, 32, expected_count, 1), seed)
        if os.environ.get("MESH_TRAJECTORY") == "1":
            sys.path.insert(0, "/opt")
            from mesh_trajectory import measure
            measure(wire, predict, noise, sigmas, lambda sigma: 1.0, dict(
                stage=stage, seed=seed, weights=FILES["turbo"]["sha256"],
                conditioning=sha(raw), occupancy=sha(mask), shape=sha(shape) if shape else None))
            return
        result = sample_euler(predict, noise, sigmas[:2], disable=True)
    if not torch.isfinite(result).all() or result.shape != noise.shape:
        raise ValueError("Unexpected sparse Euler result")
    output = result.contiguous().numpy().astype("<f4", copy=False).tobytes()
    header = json.dumps(dict(
        version=torch.__version__, dtype=str(result.dtype), device=str(result.device),
        stage=stage, seed=seed, weights=FILES["turbo"]["sha256"], sigmas=sigmas[:2].tolist(),
        noise=sha(noise.numpy().tobytes()), conditioning=sha(raw), occupancy=sha(mask),
        shape=sha(shape) if shape else None, latent=sha(output),
    ), allow_nan=False).encode()
    wire.write(struct.pack("<I", len(header)) + header + output)
    wire.flush()


run()
