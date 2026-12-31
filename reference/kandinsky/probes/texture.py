# SPDX-License-Identifier: MPL-2.0
"""Isolated checkpoints for a synthetic Kandinsky3D texture pipeline."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
from unittest.mock import patch

from common import ROOT, check, save
import numpy as np
from PIL import Image
import torch
import trimesh

from kandinsky3d.pipelines.kandinsky3d_texture import Kandinsky3DTexturePipeline as Texture
from kandinsky3d.rendering.blender import render_six_view
from kandinsky3d.uv_utils import prepare_mesh_uv

PART = os.environ["MESH_TEXTURE_PART"]
MESH = Path("/geometry.glb")
assert hashlib.sha256(MESH.read_bytes()).hexdigest() == "5abc4576ea28253783261815dd03ac048cb2ca8cdcf56afd73f06ebeb1305f80"
check("texture", part=PART, seed=42, resolution=512, uv_resolution=2048)


def array(stage, name, dtype, shape):
    prefix = Path("/prior") / stage / name
    meta = json.loads(prefix.with_suffix(".json").read_bytes())
    assert meta["dtype"] == "torch." + np.dtype(dtype).name
    assert len(meta["shape"]) == len(shape)
    assert all(a == b if b else 0 < a <= 2_000_000 for a, b in zip(meta["shape"], shape))
    data = prefix.with_suffix(".bin").read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta["sha256"]
    return np.frombuffer(data, dtype).reshape(meta["shape"]).copy()


def unwrap():
    scene = trimesh.load(str(MESH), force="scene", process=False)
    mesh = scene if isinstance(scene, trimesh.Trimesh) else scene.to_geometry()
    assert len(mesh.faces) == 600_000 and len(mesh.vertices) == 300_002
    check("xatlas", vertices=len(mesh.vertices), faces=len(mesh.faces), timeout_seconds=3000)
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        result, report = prepare_mesh_uv(mesh, 2048, work_dir=work, xatlas_timeout_seconds=3000.0)
    assert report["validation"]["valid"] and len(result.faces) == 600_000
    for name, values, dtype in (("points", result.vertices, np.float32),
                                 ("faces", result.faces, np.int32),
                                 ("uv", result.visual.uv, np.float32)):
        data = np.ascontiguousarray(values, dtype=dtype)
        assert np.array_equal(data, values) and np.isfinite(data).all()
        save(name, torch.from_numpy(data))
    (ROOT / "validation.json").write_text(json.dumps(report, default=str, indent=2))
    check("atlas_ready", vertices=len(result.vertices), faces=len(result.faces))


def prepared():
    points = array("unwrap", "points", np.float32, (None, 3))
    faces = array("unwrap", "faces", np.int32, (600000, 3))
    uv = array("unwrap", "uv", np.float32, (len(points), 2))
    assert np.min(faces) >= 0 and np.max(faces) < len(points)
    assert np.isfinite(points).all() and np.isfinite(uv).all()
    return trimesh.Trimesh(vertices=points, faces=faces, process=False,
                           visual=trimesh.visual.texture.TextureVisuals(uv=uv))


def render():
    mesh = prepared()
    check("blender", vertices=len(mesh.vertices), faces=len(mesh.faces))
    # Blender reports a zero exit code for Python exceptions by default.
    # Surface diagnostics without persisting the renderer's temporary files.
    runner = subprocess.run

    def blender(command, **options):
        assert command[0] == "/opt/blender/blender" and command[1] == "--background"
        # Blender embeds Python 3.11. Inheriting the geometry probe's
        # Python 3.12 NumPy leads to an incompatible binary extension.
        options["env"] = {
            "HOME": "/tmp", "TMPDIR": "/tmp", "PATH": "/usr/bin:/bin",
            "LD_LIBRARY_PATH": "/usr/lib/wsl/lib:/opt/renderer-libs",
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1",
        }
        result = runner(command[:2] + ["--threads", "2", "--python-exit-code", "1"] + command[2:], **options)
        if result.returncode:
            raise RuntimeError((result.stdout + "\n" + result.stderr)[-2800:])
        return result

    with tempfile.TemporaryDirectory(dir="/tmp") as work, patch("subprocess.run", blender):
        rendered, normals, positions = render_six_view(
            mesh, work, blender_path="/opt/blender/blender", resolution=512, timeout_seconds=600.)
    for name, values in (("normal", normals), ("position", positions),
                         *((k, [item[k] for item in rendered])
                           for k in ("cosine", "depth", "world_to_camera"))):
        data = np.stack(values)
        assert len(data) == 6 and np.isfinite(data).all()
        save(name, torch.from_numpy(data.astype(np.float32)))
    source = Texture._prepare_source_image(Image.open("/input.png"), remove_background=False)
    aligned = Texture._align_image_to_depth(source, [item["depth"] for item in rendered], size=512)
    aligned.save(ROOT / "aligned.png")
    check("six_views", visible=[int(np.sum(item["depth"] > 0.0)) for item in rendered])

def maps():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from contextlib import nullcontext
    attention = os.environ.get("MESH_FLOW_ATTENTION", "auto")
    assert attention in ("auto", "efficient")
    start = int(os.environ.get("MESH_FROM_STEP", "0"))
    assert 0 <= start < 20
    source = Path("/prior/render/aligned.png")
    image = Image.open(source).convert("RGBA")
    assert image.size == (512, 512)
    normals = list(array("render", "normal", np.float32, (6, 512, 512, 3)))
    positions = list(array("render", "position", np.float32, (6, 512, 512, 3)))
    identity = hashlib.sha256(source.read_bytes())
    for key in ("normal", "position"):
        identity.update(Path("/prior/render", key + ".json").read_bytes())
    stamp = identity.hexdigest()
    if start:
        assert stamp == os.environ["MESH_CONDITIONS"]
    check("texture_load", weights="CogView4", offload="sequential", policy=attention,
          start=start, conditions=stamp)
    pipe = Texture.from_pretrained("/weights/texture", torch_dtype=torch.bfloat16,
                                   local_files_only=True, use_safetensors=True)
    pipe.enable_sequential_cpu_offload(gpu_id=0)
    assert pipe.transformer.dtype == pipe.vae.dtype == torch.bfloat16
    assert pipe.vae_scale_factor == 8 and pipe.config.num_inference_steps == 20
    assert pipe.config.guidance_scale == 2.5 and pipe.config.material_guidance_scale == 1.5
    assert pipe.config.pbr_start and len(pipe.transformer.transformer_blocks) == 28
    check("texture_loaded", device=str(pipe._execution_device))
    keys = iter(("discard", "source", "mask", "position", "normal", "pbr"))
    encode = pipe._encode

    def observed_encode(canvas):
        name = next(keys)
        check("encode_begin", condition=name)
        if name != "discard":
            save("canvas_" + name, canvas.float())
        result = encode(canvas)
        assert torch.isfinite(result).all()
        save("encoded_" + name, result.float())
        check("encode", condition=name, shape=list(result.shape))
        return result

    pipe._encode = observed_encode
    completed = start
    calls = 0
    resume = None
    if start:
        resume = torch.from_numpy(array("restart", "maps_step" + str(start),
                                         np.float32, (1, 32, 192, 128)))
        assert torch.isfinite(resume).all()
        resume = resume.to("cuda", dtype=torch.bfloat16)

    def progress(timesteps):
        assert len(timesteps) == 20
        save("timesteps", timesteps.float())
        save("sigmas", pipe.scheduler.sigmas.float())
        return timesteps[start:]

    def inputs(module, args):
        model_input, prompt, condition, time, original, target, crop = args
        if completed == start and resume is not None:
            model_input[:, :32].copy_(resume)
        if calls == 0:
            save("model_input", model_input.float())
            save("image_condition", condition.float())
            assert prompt.count_nonzero() == 0 and crop.count_nonzero() == 0
            check("transformer", image=list(model_input.shape), condition=list(condition.shape),
                  dtype=str(model_input.dtype), size=original.float().tolist(), time=float(time[0]))

    def output(module, args, result):
        nonlocal calls
        if calls < 2:
            save(("positive", "negative")[calls], result[0].float())
        calls += 1

    def block(index):
        def capture(module, args, result):
            if calls or completed != start:
                return
            def sample(name, value):
                rows = value.reshape(-1, value.shape[-1])
                save(name, rows[[0, len(rows) // 2, -1]].float())
            if index == 0:
                sample("tokens", args[0])
                sample("text", args[1])
                save("time_embed", args[2].float())
                save("rotary_cos", args[3][0].float())
                save("rotary_sin", args[3][1].float())
            sample(f"block{index}", result[0])
            sample(f"block{index}_text", result[1])
        return capture

    pipe.progress_bar = progress
    pipe.transformer.register_forward_pre_hook(inputs)
    pipe.transformer.register_forward_hook(output)
    for index in (0, 13, 27):
        pipe.transformer.transformer_blocks[index].register_forward_hook(block(index))
    step = pipe.scheduler.step

    def observed_step(prediction, time, latents, **kw):
        nonlocal completed
        if completed == start:
            save("guided", prediction.float())
            if resume is not None:
                latents = resume
        result = step(prediction, time, latents, **kw)
        completed += 1
        assert torch.isfinite(result.prev_sample).all()
        save("maps_step" + str(completed), result.prev_sample.float())
        check("texture_step", step=completed, total=20, t=float(time))
        return result

    pipe.scheduler.step = observed_step
    torch.manual_seed(42)
    generator = torch.Generator(device="cuda").manual_seed(42)
    policy = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if attention == "efficient" else nullcontext()
    with policy:
        result = pipe.generate_texture_maps(image, positions, normals, generator=generator)
    assert completed == 20 and calls == (20 - start) * 2
    for name in ("albedo", "material"):
        value = getattr(result, name)
        assert value.shape == (1, 3, 1536, 1024) and torch.isfinite(value).all()
        save(name, value.float())
        Image.fromarray(value[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()).save(
            ROOT / (name + ".png"))
    check("texture_decode", steps=completed, policy=attention)


def bake():
    from kandinsky3d.texture_projection import run_def
    mesh = prepared()
    values = {key: array("render", key, np.float32, shape)
              for key, shape in (("position", (6, 512, 512, 3)), ("cosine", (6, 512, 512)),
                                 ("depth", (6, 512, 512)), ("world_to_camera", (6, 3, 4)))}
    rendered = [{key: data[i] for key, data in values.items()} for i in range(6)]
    sheets = [array("maps", key, np.float32, (1, 3, 1536, 1024))[0]
              for key in ("albedo", "material")]
    assert all(np.isfinite(sheet).all() and sheet.min() >= 0 and sheet.max() <= 1 for sheet in sheets)
    albedo, material = (sheet.transpose(1, 2, 0) for sheet in sheets)
    joined = np.concatenate([albedo, material[..., 1:2], material[..., :1]], axis=-1)
    views = [joined[y:y + 512, x:x + 512] for y in (0, 512, 1024) for x in (0, 512)]
    check("bake_begin", channels=5)
    import kandinsky3d.texture_projection as projection
    ownership = projection.conflict_ownership

    def observed_ownership(*args, **kwargs):
        owned = ownership(*args, **kwargs)
        save("uv_merged", owned["merged"].float())
        check("ownership", rejected=owned["rejection"], calibrations=owned["calibrations"],
              skipped=owned["skipped_views"])
        return owned

    with patch.object(projection, "conflict_ownership", observed_ownership):
        baked, observed, diagnostics = run_def(mesh, views, rendered, 2048, torch.device("cuda"), [1.] * 6)
    save("uv_observed", torch.from_numpy(observed.astype(np.int32)))
    save("uv_face_id", torch.from_numpy(diagnostics["surface"]["face_id"].astype(np.int32)))
    save("uv_position", torch.from_numpy(diagnostics["surface"]["position"].astype(np.float32)))
    (ROOT / "fills.json").write_text(json.dumps(
        [diagnostics["f2"], *diagnostics["scalar_f2"]], default=str, indent=2))
    assert baked.dtype == np.uint8 and baked.shape == (2048, 2048, 5)
    check("baked", measured=int(observed.sum()), covered=int(diagnostics["uv_raster"]["covered_texels"]))
    base = Image.fromarray(baked[..., :3], mode="RGB")
    mr = np.zeros((2048, 2048, 3), np.uint8)
    mr[..., 1:] = baked[..., 3:]
    params = Image.fromarray(mr, mode="RGB")
    base.save(ROOT / "base.png")
    params.save(ROOT / "parameters.png")
    pbr = trimesh.visual.texture.PBRMaterial(
        baseColorTexture=base, metallicRoughnessTexture=params, metallicFactor=1., roughnessFactor=1.)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(mesh.visual.uv), image=base, material=pbr)
    mesh.export(str(ROOT / "textured.glb"), file_type="glb")

with torch.no_grad():
    if PART == "unwrap":
        unwrap()
    elif PART == "render":
        render()
    elif PART == "maps":
        maps()
    elif PART == "bake":
        bake()
    else:
        raise ValueError(PART)
check("complete", part=PART, policy=os.environ.get("MESH_FLOW_ATTENTION", "auto"))
