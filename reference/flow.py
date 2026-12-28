# SPDX-License-Identifier: MPL-2.0
"""Guided CPU steps. Only for synthetic conditioning and the offline image."""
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
    import comfy.model_sampling as ms
    import comfy.ops
    import comfy.sample
    import comfy.samplers
    from comfy.k_diffusion.sampling import sample_euler
    from comfy.ldm.trellis2.model import SparseStructureFlowModel
    from comfy_extras.nodes_model_advanced import RescaleCFG

    class Sampling(ms.ModelSamplingDiscreteFlow, ms.CONST):
        pass

    class Cfg:
        def __init__(self):
            self.schedule = Sampling()
            self.schedule.set_parameters(shift=5.0)
            self.options = {}

        def clone(self):
            return Cfg()

        def get_model_object(self, key):
            if key != "model_sampling":
                raise KeyError(key)
            return self.schedule

        def set_model_sampler_cfg_function(self, function):
            self.options["sampler_cfg_function"] = function

    adapter, = RescaleCFG().patch(Cfg(), 0.7)
    sigmas = comfy.samplers.normal_scheduler(adapter.schedule, 12)
    if sigmas.numel() != 13 or sigmas[0].item() != 1.0:
        raise ValueError("Unexpected schedule")
    raw = Path("/opt/conditioning.f32").read_bytes()
    trajectory = os.environ.get("MESH_TRAJECTORY") == "1"
    if trajectory:
        manifest = json.loads(Path("/opt/caddy.json").read_text(encoding="utf-8"))
        if hashlib.sha256(raw).hexdigest() != manifest["conditioning512"]:
            raise ValueError("Unexpected caddy conditioning")
    if len(raw) != 1029 * 1024 * 4:
        raise ValueError("Invalid caddy conditioning")
    image = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(1, 1029, 1024)
    if not torch.isfinite(image).all():
        raise ValueError("Non-finite caddy features")
    path = path_for("turbo")
    print("Verifying diffusion file", file=sys.stderr, flush=True)
    check(path, FILES["turbo"])
    core = SparseStructureFlowModel(
        resolution=16, in_channels=8, out_channels=8, model_channels=1536, cond_channels=1024,
        num_blocks=30, num_heads=12, mlp_ratio=5.3334, share_mod=True, qk_rms_norm=True,
        qk_rms_norm_cross=True, operations=comfy.ops.disable_weight_init,
        dtype=torch.float32, device="cpu"
    )
    with safe_open(str(path), framework="pt", device="cpu") as bundle:
        prefix = "model.structure_model."
        state = {key[len(prefix):]: bundle.get_tensor(key)
                 for key in bundle.keys() if key.startswith(prefix)}
        if len(state) != 640:
            raise ValueError("Unexpected parameter count")
        core.load_state_dict(state, strict=True)
    del state
    core.eval()

    # The workflow installs the override while the original shift is
    # still 3. The structure scheduler above then uses the patched shift 5.
    original = Sampling()
    original.set_parameters(shift=3.0)
    cutoff = original.percent_to_sigma(0.667)

    def guidance(sigma):
        return 7.5 if float(sigma.item()) > cutoff else 1.0

    def predict(x, sigma):
        def branch(context):
            velocity = core(x[:, :8].contiguous(), adapter.schedule.timestep(sigma), context)
            full = torch.nn.functional.pad(velocity, (0, 0, 0, 0, 0, 0, 0, 24))
            return adapter.schedule.calculate_denoised(sigma, full, x)
        print("Image branch", file=sys.stderr, flush=True)
        positive = branch(image)
        scale = guidance(sigma)
        negative = torch.zeros_like(positive)
        if scale > 1.0:
            print("Negative branch", file=sys.stderr, flush=True)
            negative = branch(torch.zeros_like(image))
        return comfy.samplers.cfg_function(None, positive, negative, scale, x, sigma, adapter.options)

    with torch.inference_mode():
        noise = comfy.sample.prepare_noise(torch.zeros(1, 32, 16, 16, 16), 42)
        if trajectory:
            sys.path.insert(0, "/opt")
            from mesh_trajectory import measure
            measure(wire, predict, noise, sigmas, guidance, dict(
                stage="structure", seed=42, weights=FILES["turbo"]["sha256"],
                conditioning=hashlib.sha256(raw).hexdigest(), occupancy=None, shape=None))
            return
        result = sample_euler(predict, noise, sigmas[:2], disable=True)
    if not torch.isfinite(result).all() or result.shape != noise.shape:
        raise ValueError("Unexpected Euler result")
    output = result.contiguous().numpy().astype("<f4", copy=False).tobytes()
    header = json.dumps(dict(
        version=torch.__version__, dtype=str(result.dtype), device=str(result.device),
        weights=FILES["turbo"]["sha256"], sigmas=sigmas[:2].tolist(), seed=42,
        noise=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
        conditioning=hashlib.sha256(raw).hexdigest(), latent=hashlib.sha256(output).hexdigest()
    ), allow_nan=False).encode()
    wire.write(struct.pack("<I", len(header)) + header + output)
    wire.flush()


run()
