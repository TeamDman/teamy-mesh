# SPDX-License-Identifier: MPL-2.0
"""One pinned, independently restartable step of the synthetic geometry oracle.

The same upstream components and defaults run in separate processes. No
model, RNG or working allocation from one stage survives the next launch.
"""
from common import ROOT, check, save
from pathlib import Path
import hashlib
import json
import os

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from kandinsky3d import AutoencoderHybrid, HybridFlowTransformerModel
from kandinsky3d.mesh_processor import coarse_mesh_to_anchors, finalize_detail_mesh
from kandinsky3d.pipelines.sampling import sample_flow_latents
from kandinsky3d.runtime.flash_attn_backend import flash_backend

STAGE = os.environ["MESH_GEOMETRY_PART"]
WEIGHTS = Path("/weights/geometry")
DEVICE = torch.device("cuda", 0)
assert STAGE in ("coarse", "anchors", "detail", "decode", "repair", "reduction", "caps")


def load(group, key, dtype=torch.float32, shape=None, maximum=256 * 1024 * 1024):
    path = Path("/prior") / group
    info = json.loads((path / (key + ".json")).read_text())
    data = path / (key + ".bin")
    assert info["dtype"] == str(dtype) and data.stat().st_size <= maximum
    if shape is not None:
        assert shape == info["shape"]
    raw = bytearray(data.read_bytes())
    assert info["sha256"] == hashlib.sha256(raw).hexdigest()
    return torch.frombuffer(raw, dtype=dtype).reshape(info["shape"]).to(DEVICE)


def sample_row(name, value):
    # Small windows permit layer-by-layer checks without huge hidden state dumps.
    data = value.reshape(-1, value.shape[-1])
    ids = torch.tensor([0, data.shape[0] // 2, data.shape[0] - 1], device=data.device)
    save(STAGE + "_" + name, data.index_select(0, ids).float())


def checkpoint(name, data):
    assert torch.isfinite(data).all()
    save(name, data.float())


def network(cls, folder):
    check("before_load", component=folder)
    net = cls.from_pretrained(str(WEIGHTS / folder), torch_dtype=torch.float16, local_files_only=True)
    net.eval().requires_grad_(False)
    assert net.dtype == torch.float16
    check("before_transfer", component=folder)
    net = net.to(DEVICE)
    check("loaded", component=folder, dtype=str(net.dtype))
    return net


@torch.no_grad()
def flow():
    coarse = STAGE == "coarse"
    tokens = 2309 if coarse else 2280
    size = [1, 7471, 32] if coarse else [1, 32768, 128]
    features = load("encoder", STAGE + "_features", shape=[tokens, 1280])
    positions = load("encoder", STAGE + "_positions", shape=[tokens, 2])
    cls = load("encoder", STAGE + "_cls", shape=[1, 1280])
    anchors = None if coarse else load("anchors", "anchors", shape=[1, 32768, 3])
    folder = "coarse_" if coarse else ""
    net = network(HybridFlowTransformerModel, folder + "transformer")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(WEIGHTS / (folder + "scheduler")), local_files_only=True)
    defaults = net.sampling_defaults()
    steps = 50 if coarse else 30
    assert defaults["num_inference_steps"] == steps and defaults["guidance_scale"] == 3.0
    assert defaults["shift"] == 3.0 and list(defaults["guidance_interval"]) == [0.5, 1.0]
    handles = []
    policy = os.environ.get("MESH_FLOW_ATTENTION", "auto")
    assert policy in ("auto", "efficient")
    # Observe the dispatch for one isolated control. Preserve the stock policy
    # for canonical samples, which alone may feed the following decoder.
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    attention_calls = [0]

    def observe_attention(query, key, value, *args, **kwargs):
        from contextlib import nullcontext
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if policy == "efficient" else nullcontext():
            result = original_sdpa(query, key, value, *args, **kwargs)
            if attention_calls[0] < 4:
                backend = torch._fused_sdp_choice(query, key, value, *args, **kwargs)
                check("attention", index=attention_calls[0], backend=int(backend), policy=policy)
            attention_calls[0] += 1
            return result

    restart = int(os.environ.get("MESH_FROM_STEP", "0"))
    assert 0 <= restart < steps
    count = [2 if restart else 0]

    def start_flow(_, args):
        if count[0] == 0:
            checkpoint(STAGE + "_noise", args[0])
            checkpoint(STAGE + "_coordinates", args[1])
            sample_row("image", args[4][0])

    def end_flow(_, args, result):
        idx = count[0]
        if idx < 2:
            checkpoint(STAGE + ("_positive" if idx == 0 else "_negative"), result)
        count[0] += 1
        if idx == 1:
            for handle in handles:
                handle.remove()

    def tap(name):
        def hook(_, args, result):
            if not count[0]:
                if isinstance(result, tuple):
                    sample_row(name + "_object", result[0])
                    sample_row(name + "_condition", result[1])
                else:
                    sample_row(name, result)
        return hook

    handles.append(net.flow.register_forward_pre_hook(start_flow))
    handles.append(net.flow.register_forward_hook(end_flow))
    for name in ("patchify", "time_embed0", "time_embed1"):
        handles.append(getattr(net.flow, name).register_forward_hook(tap(name)))
    for i in (0, 1, 23, 24, 47):
        handles.append(net.flow.blocks[i].register_forward_hook(tap("block" + str(i))))
    for name in ("obj_mod", "cond_mod", "obj_in", "cond_in", "out", "cond_out"):
        handles.append(getattr(net.flow.blocks[0], name).register_forward_hook(tap("first_" + name)))

    def progress(index, timestep, state):
        if index < 2 or (index + 1) % 5 == 0 or index + 1 == steps:
            checkpoint(STAGE + f"_step{index + 1}", state)
        if not index % 5 or index + 1 == steps:
            check("sampling", step=index + 1, steps=steps)

    generator = torch.Generator(device=DEVICE).manual_seed(42)
    try:
        torch.nn.functional.scaled_dot_product_attention = observe_attention
        if not restart:
            result = sample_flow_latents(net, image_embeds=[features], image_positions=[positions],
                                         image_token=cls, key_pcd=anchors, generator=generator,
                                         scheduler=scheduler, callback=progress)
        else:
            # Diagnostic continuation only. Preserve upstream modules, the
            # full shifted schedule, CFG interval and native solver arithmetic.
            from kandinsky3d.schedulers import copy_flow_scheduler
            assert policy == "efficient"
            state = load("restart", STAGE + "_step" + str(restart), shape=size)
            assert torch.isfinite(state).all()
            emb = net.embed_image([features], cls, batch_size=1)
            pos = net.latent_positions(1, anchors, device=DEVICE)
            solver = copy_flow_scheduler(scheduler)
            solver.set_timesteps(steps, device=DEVICE)
            solver.set_begin_index(restart)
            check("resumed", completed=restart, policy=policy)
            for i in range(restart, steps):
                sigma = solver.sigmas[i:i+1].to(DEVICE)
                with net._autocast(DEVICE):
                    pred = net.flow(state, pos, sigma, emb.pooled, emb.context, [positions])
                low, high = defaults["guidance_interval"]
                if low <= sigma.item() <= high:
                    with net._autocast(DEVICE):
                        other = net.flow(state, pos, sigma, emb.pooled, emb.context_uncond,
                                         [positions[:5]])
                    pred = pred.float() + defaults["guidance_scale"] * (pred.float() - other.float())
                state = solver.step(pred, solver.timesteps[i], state).prev_sample
                assert solver.step_index == i + 1
                progress(i, solver.timesteps[i], state)
            result = net.denormalize_latents(state)
    finally:
        torch.nn.functional.scaled_dot_product_attention = original_sdpa
    assert list(result.shape) == size and result.dtype == torch.float32
    checkpoint(STAGE + "_latents", result)
    check("sampled", shape=size, defaults=defaults)


@torch.no_grad()
def decode():
    coarse = STAGE == "anchors"
    mode = "coarse" if coarse else "detail"
    latents = load(mode, mode + "_latents", shape=[1, 7471, 32] if coarse else [1, 32768, 128])
    coords = None if coarse else load("anchors", "anchors", shape=[1, 32768, 3])
    net = network(AutoencoderHybrid, "coarse_vae" if coarse else "vae")
    # Store only small hidden-state windows, raw occupancy and coordinates.
    # Do not retain any GPU outputs after an observation.
    occupancy = []

    def occ(_, args, output):
        occupancy.append(output.detach().cpu())

    def large(_, args, output):
        sample_row("decoder_features", output["feats"])
        check("decoded_features", shape=list(output["feats"].shape))

    def mask(_, args):
        active = args[2]
        save(mode + "_occupancy", torch.cat(occupancy).float())
        save(mode + "_active", active.int())
        check("occupancy", active=len(active))

    def sparse(_, args, output):
        if output is not None:
            sample_row("sparse_features", output["sparse_feats"])
            sample_row("sparse_coords", output["sparse_coords"])
            check("sparse", active=len(output["sparse_coords"]))

    net.decoder.register_forward_hook(large)
    net.occ_decoder.register_forward_hook(occ)
    net.upsampler.register_forward_pre_hook(mask)
    net.upsampler.register_forward_hook(sparse)
    # A small, labelled dispatch control isolates Windows/Linux SDPA drift.
    # Its outputs never feed a canonical reference or production export.
    def observe(name):
        def capture(_, args, output):
            value = output.feats if hasattr(output, "feats") else output
            sample_row(name, value)
        return capture

    # Observe only differential checkpoints and accelerator receipts.
    net.upsampler.sparse_pos.register_forward_hook(observe("sparse_pos"))
    net.upsampler.sparse_decoders[0].register_forward_hook(observe("sparse_cross"))
    net.upsampler.sparse_blocks[0].attn.register_forward_hook(observe("sparse_attn"))
    for index in (0, 7, 15):
        net.decoder.blocks[index].register_forward_hook(observe(f"dense_{index}"))
    for index, layer in enumerate(net.upsampler.sparse_blocks):
        layer.register_forward_hook(observe(f"sparse_{index}"))
    for index, layer in enumerate(net.upsampler.ups):
        layer.register_forward_hook(observe(f"up_{index}"))
    for index, layer in enumerate(net.upsampler.prunes):
        if index == 0:
            layer.register_forward_hook(observe(f"prune_{index}"))
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from contextlib import nullcontext
    policy = os.environ.get("MESH_FLOW_ATTENTION", "auto")
    assert policy in ("auto", "efficient")
    original = torch.nn.functional.scaled_dot_product_attention
    from kandinsky3d.nn.vae import mesh_extract
    sample_field = mesh_extract.SparseFieldMeshExtractor._sample_field
    original_repair = mesh_extract.prepare_fmc_or_skip

    # Record each support size and the same first rows, without changing
    # query order, support, weights or RNG state in the paired control.
    if policy == "efficient":
        observed = set()

        def field_hook(name):
            def capture(_, args, output):
                if name in observed:
                    return
                observed.add(name)
                save(STAGE + "_field_" + name + "_in", args[0][:512].half().float())
                save(STAGE + "_field_" + name + "_out", output[:512].float())
            return capture

        def support(_, args):
            pos, _, xyz = args[:3]
            check("support", keys=len(pos), queries=len(xyz),
                  first=xyz[0].tolist(), last=xyz[-1].tolist())

        net.field.register_forward_pre_hook(support)
        for part in ("qpos", "to_out", "ffn", "out_norm", "out_map"):
            getattr(net.field, part).register_forward_hook(field_hook(part))

    def field_trace(obj, *args, **kwargs):
        result = sample_field(obj, *args, **kwargs)
        positions, sdf = result[:2]
        assert len(positions) == len(sdf)
        count = min(4096, len(sdf))
        ids = torch.arange(count, device=sdf.device) * len(sdf) // count
        save(STAGE + "_queries", positions[ids].float())
        save(STAGE + "_field_samples", sdf.reshape(-1)[ids].float())
        digest = hashlib.sha256()
        for chunk in sdf.reshape(-1).split(1 << 20):
            digest.update(chunk.detach().cpu().contiguous().numpy().tobytes())
        check("field", samples=len(sdf), sha256=digest.hexdigest())
        return result

    def repair_trace(macro, keys, positions, values, indices, *args, **kwargs):
        result = original_repair(macro, keys, positions, values, indices, *args, **kwargs)
        if policy == "efficient" and len(result[2]) > len(indices):
            save("repair_positions", result[0][len(values):].float())
            save("repair_values", result[1][len(values):].float())
            save("repair_indices", result[2][len(indices):].int())
            check("field_cut", broad=result[3].get("broad_cells"), narrow=result[3].get("narrow_cells"),
                  fixed=result[3].get("scalar_unary_pins"), graph=result[3].get("largest_cpu_graph"))
        check("cell_repair", status=str(result[3].get("status", "unknown")),
              before=len(indices), after=len(result[2]), new_corners=len(result[1]) - len(values))
        return result

    mesh_extract.SparseFieldMeshExtractor._sample_field = field_trace
    mesh_extract.prepare_fmc_or_skip = repair_trace

    def dispatch(query, key, value, *args, **kwargs):
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if policy == "efficient" else nullcontext():
            return original(query, key, value, *args, **kwargs)

    try:
        if policy == "efficient":
            torch.nn.functional.scaled_dot_product_attention = dispatch
        result = net.decode(latents) if coarse else net.decode(latents, coords)
    finally:
        torch.nn.functional.scaled_dot_product_attention = original
        mesh_extract.SparseFieldMeshExtractor._sample_field = sample_field
        mesh_extract.prepare_fmc_or_skip = original_repair
    vertices, faces = result.vertices[0].float(), result.faces[0].int()
    check("decoded", vertices=len(vertices), faces=len(faces))
    assert len(vertices) > 4 and len(faces) > 4
    assert 0 <= faces.min() and faces.max() < len(vertices)
    checkpoint(mode + "_vertices", vertices)
    save(mode + "_faces", faces)
    if coarse:
        cfg = json.loads((WEIGHTS / "transformer/config.json").read_text())["dit_config"]
        generator = torch.Generator(device=DEVICE).manual_seed(42)
        anchors = coarse_mesh_to_anchors(vertices, faces, vox_res=cfg["res"],
                                         n_queries=cfg["latent_res"], voxel_generator=generator)
        assert list(anchors.key_pcd.shape) == [1, 32768, 3]
        checkpoint("anchors", anchors.key_pcd)
        checkpoint("shift", anchors.shift.reshape(-1))
        checkpoint("scale", anchors.scale.reshape(-1))
        check("anchors", count=32768)


@torch.no_grad()
def reduction():
    """Read-only snapshots of upstream, before cleanup, for numerical qualification."""
    from kandinsky3d.ops.mesh import simplify
    from kandinsky3d.ops.repair_ops import fill_holes_cuda
    from kandinsky3d.utils.torch_utils import cuda_workspace
    vertices = load("decode", "detail_vertices")
    faces = load("decode", "detail_faces", torch.int32, maximum=320 * 1024 * 1024)
    assert list(vertices.shape) == [12027032, 3] and list(faces.shape) == [24054060, 3]
    assert torch.isfinite(vertices).all() and faces.min() >= 0 and faces.max() < len(vertices)
    assert (torch.bincount(faces.flatten(), minlength=len(vertices)) > 0).all()
    def digest(value):
        h = hashlib.sha256()
        for block in value.split(262144, dim=0):
            h.update(block.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    def measure(index, points, triangles):
        check("reduction", round=index, vertices=len(points), faces=len(triangles),
              vertices_sha256=digest(points), faces_sha256=digest(triangles))

    vertices, faces = fill_holes_cuda(vertices, faces)
    measure(0, vertices, faces)
    assert cuda_workspace(vertices.device) >= len(faces) * (512 + 18)
    capture = int(os.environ.get("MESH_REDUCTION_CAPTURE", "0"))
    assert 0 <= capture <= 512
    rounds = (capture,) if capture else (1, 2, 4, 8, 16, 32, 64, 512)
    for index in rounds:
        points, triangles = simplify(vertices, faces, n_faces=600000, max_iters=index, multiwave_qem=True)
        measure(index, points, triangles)
        if capture:
            save(f"round_{capture}_vertices", points)
            save(f"round_{capture}_faces", triangles)
            check("captured", max_rounds=capture)
        del points, triangles
        torch.cuda.empty_cache()


@torch.no_grad()
def caps():
    """Tiny open pyramids exercise hole repair without sampling another input."""
    from kandinsky3d.ops.repair_ops import boundary_edges_cuda, fill_holes_cuda

    policy = json.loads((WEIGHTS / "postprocessing_config.json").read_text())
    square = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    notch = [(-0.6, -0.5), (0.6, -0.5), (0.6, 0.5), (0.0, 0.12), (-0.6, 0.5)]
    for name, ring in (("square", square), ("triangle", square), ("reversed", square), ("concave", notch)):
        check("before_cap", case=name)
        (ROOT / name).mkdir()
        n = len(ring)
        points = [(x, y, 0.0) for x, y in ring] + [(0.0, 0.0, 0.75)]
        sides = [[i, (i + 1) % n, n] for i in range(n)]
        if name == "triangle":
            sides.append([0, 2, 1])
        if name == "reversed":
            sides = [[a, c, b] for a, b, c in sides]
        vertices = torch.tensor(points, dtype=torch.float32, device=DEVICE)
        faces = torch.tensor(sides, dtype=torch.int32, device=DEVICE)
        checkpoint(name + "/detail_vertices", vertices)
        save(name + "/detail_faces", faces)
        before = len(boundary_edges_cuda(faces))
        _, closed = fill_holes_cuda(vertices, faces)
        assert before == (3 if name == "triangle" else n)
        assert len(closed) == n * 2 - 2 and len(boundary_edges_cuda(closed)) == 0
        mesh = finalize_detail_mesh(vertices, faces, postprocess=policy)
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
        checkpoint(name + "/vertices", torch.tensor(mesh.vertices.copy(), dtype=torch.float32))
        save(name + "/faces", torch.tensor(mesh.faces.copy(), dtype=torch.int32))
        check("capped", case=name, before=before, faces=len(mesh.faces), volume=float(mesh.volume))


def repair():
    vertices = load("decode", "detail_vertices")
    # The reference grid produced 24,054,060 triangles on this fixture.
    faces = load("decode", "detail_faces", torch.int32, maximum=320 * 1024 * 1024)
    assert vertices.ndim == faces.ndim == 2 and vertices.shape[1] == faces.shape[1] == 3
    assert torch.isfinite(vertices).all() and 0 <= faces.min() and faces.max() < len(vertices)
    policy = json.loads((WEIGHTS / "postprocessing_config.json").read_text())
    check("before_repair", vertices=len(vertices), faces=len(faces))
    mesh = finalize_detail_mesh(vertices, faces, postprocess=policy)
    checkpoint("vertices", torch.tensor(mesh.vertices.copy(), dtype=torch.float32))
    save("faces", torch.tensor(mesh.faces.copy(), dtype=torch.int32))
    with (ROOT / "geometry.glb").open("xb") as output:
        output.write(mesh.export(file_type="glb"))
    check("repaired", vertices=len(mesh.vertices), faces=len(mesh.faces))


check("geometry", part=STAGE, seed=42, dit=flash_backend("dit"), vae=flash_backend("vae"))
if STAGE in ("coarse", "detail"):
    flow()
elif STAGE in ("anchors", "decode"):
    decode()
elif STAGE == "caps":
    caps()
elif STAGE == "reduction":
    reduction()
else:
    repair()
check("complete", part=STAGE, policy=os.environ.get("MESH_FLOW_ATTENTION", "auto"))
