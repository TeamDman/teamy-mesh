# SPDX-License-Identifier: MPL-2.0
"""Tiny tensor-only fixture for the reference observation protocol."""
import hashlib
import json
import os

wire = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected an unprivileged CPU-only container")
    import engine
    import torch
    torch.set_num_threads(1)
    engine.configure(cpu=True)
    import comfy.ops
    from types import SimpleNamespace
    coords = torch.arange(8, dtype=torch.int32)
    cells = torch.stack([coords % 2, coords // 4, 1023 - (coords // 2) % 2], -1)
    voxel = SimpleNamespace(resolution=1024, data=cells, voxel_colors=torch.zeros(8, 6, dtype=torch.bfloat16))
    guide = [SimpleNamespace(feats=torch.tensor([[1.] + [-1.] * 7])) for _ in range(3)]
    guide.append(SimpleNamespace(feats=torch.ones(1, 8)))
    vertices = torch.zeros(8, 3)
    faces = torch.stack([coords, (coords+1)%8, (coords+2)%8], -1)
    pages = []
    surface = capture_surface(vertices, faces, guide)
    emit_decoders(surface, voxel, lambda *part: pages.append(part))
    if (len(pages) != 25 or pages[3][1].item() != 255 or pages[4][0] != "cells"
            or pages[4][1].tolist() != [0,1048576,1024,1049600,1,1048577,1025,1049601]
            or not torch.equal(torch.cat([p[1] for p in pages[9:17]]), faces)
            or pages[24][2] != "torch.bfloat16"):
        raise ValueError("Decoder page mismatch")
    voxel.data[0, 1] = 1024
    try:
        emit_decoders(surface, voxel, lambda *_: None)
        raise RuntimeError("Invalid voxel accepted")
    except ValueError:
        pass
    from comfy.ldm.trellis2.model import SparseStructureFlowModel
    labels = """condition tokens input frequency clock modulation norm-1 self-input self-qkv self-q self-k self-heads self-output self-residual norm-2 cross-q-proj cross-kv cross-q cross-k cross-heads cross-output cross-residual norm-3 mlp-input mlp-output""".split()
    labels += [f"block-{i:02d}" for i in range(1, 31)] + ["final-norm", "velocity"]
    labels += ["tokens", "frequency", "velocity"] * 11
    tags = [int.from_bytes(hashlib.sha256(s.encode("ascii")).digest()[:2], "little")
            for s in labels]
    old_forward = SparseStructureFlowModel.forward
    old_sdpa = torch.nn.functional.scaled_dot_product_attention
    packets = []

    def receive(name, data, dtype):
        if name != "structure-operators" or dtype != "torch.float32":
            raise ValueError("Unexpected packet type")
        if list(data.shape) != [90, 1160] or not torch.isfinite(data).all():
            raise ValueError("Unexpected observation layout")
        if data[:, 2].tolist() != tags or data[:, 1].tolist() != list(range(90)):
            raise ValueError("Observation order changed")
        for i, row in enumerate(data):
            batch, slot = (2, 1) if i < 57 else (1, 0)
            if row[4:7].tolist() != [1, batch, slot]:
                raise ValueError("Wrong branch selection")
        if not (data[:, 0] == 2).all():
            raise ValueError("Unexpected diagnostic revision")
        for position in range(90):
            tag = data[position, 1063].item()
            if position in (11, 19) and tag:
                if tag not in (1, 2, 3, 4) or not data[position, 1064:].any():
                    raise ValueError("Invalid attention metadata")
            elif data[position, 1063:].any():
                raise ValueError("Unexpected attention data")
        packets.append(data)

    with torch.inference_mode():
        # Exercise the actual pinned graph on eight spatial tokens with no
        # parameter file, no image and an invented 5-token conditioning.
        core = SparseStructureFlowModel(
            resolution=2, in_channels=8, out_channels=8, model_channels=48,
            cond_channels=16, num_blocks=30, num_heads=1, mlp_ratio=1,
            share_mod=True, qk_rms_norm=True, qk_rms_norm_cross=True,
            operations=comfy.ops.disable_weight_init, dtype=torch.float32, device="cpu")
        for p in core.parameters():
            p.copy_(torch.arange(p.numel(), dtype=torch.float32).sin().reshape_as(p) * 0.07)
        core.eval()
        tokens = torch.arange(128, dtype=torch.float32).cos().reshape(2, 8, 2, 2, 2)
        clock = torch.full((2,), 1000.0)
        context = torch.zeros(2, 5, 16)
        context[1].fill_(1.0)

        def call():
            return core(tokens, clock, context, transformer_options={"cond_or_uncond": [1, 0]})

        baseline = call()
        with structure_operators(True, receive):
            if not torch.equal(call(), baseline):
                raise ValueError("Hooks changed the reference evaluation")
            for _ in range(11):
                core(tokens[1:], clock[1:], context[1:], transformer_options={})
        if len(packets) != 1 or not torch.equal(call(), baseline):
            raise ValueError("Observation scope cleanup failed")
        expected = list(hashlib.sha256(context[1].numpy().tobytes()).digest())
        if packets[0][0, 1031:1063].tolist() != expected:
            raise ValueError("Condition digest mismatch")
        if not torch.all(packets[0][0, 7:1031] == 1.0):
            raise ValueError("Negative branch selected")
        # An incomplete collection must reject publication and restore all hooks.
        try:
            with structure_operators(True, receive):
                call()
        except ValueError as exc:
            if str(exc) != "Missing structure operator rows":
                raise
        else:
            raise ValueError("Published an incomplete diagnostic")
        if (SparseStructureFlowModel.forward is not old_forward or len(packets) != 1
                or torch.nn.functional.scaled_dot_product_attention is not old_sdpa
                or any(layer._forward_hooks or layer._forward_pre_hooks for layer in core.modules())):
            raise ValueError("Observer leaked")
        # The normal CPU path may use a non-SDPA implementation. Exercise
        # the actual SDPA hook separately, strictly on this model-free fixture.
        from comfy.ldm.trellis2 import model as trellis
        from comfy.ldm.modules.attention import attention_pytorch
        saved_attention = trellis.optimized_attention
        try:
            trellis.optimized_attention = attention_pytorch
            import comfy.k_diffusion.sampling as sampling
            original_to_d = sampling.to_d
            captured = []
            sparse_rows = {}
            for stage, channels, count in (("shape1024", 32, 4), ("texture", 64, 12)):
                sample = trellis.SLatFlowModel(
                    resolution=2, in_channels=channels, out_channels=32, model_channels=48,
                    cond_channels=16, num_blocks=30, num_heads=1, mlp_ratio=1,
                    share_mod=True, qk_rms_norm=True, qk_rms_norm_cross=True,
                    operations=comfy.ops.disable_weight_init, dtype=torch.float32, device="cpu")
                for p in sample.parameters():
                    p.copy_(torch.arange(p.numel(), dtype=torch.float32).sin().reshape_as(p) * 0.07)
                sample.eval()
                coords = torch.tensor([[0, i//4, i//2 % 2, i % 2] for i in range(8)], dtype=torch.int32)
                feats = torch.arange(8 * channels, dtype=torch.float32).cos().reshape(8, channels)
                point = trellis.SparseTensor(feats=feats, coords=coords, shape=torch.Size([1, channels]))
                original = trellis.SLatFlowModel.forward

                def call_sparse():
                    return sample(point, clock[1:], context[1:], transformer_options={}).feats

                def receive_sparse(name, data, dtype):
                    rows = 57 + (count - 1) * 3
                    if (name != stage + "-operators" or dtype != "torch.float32"
                            or list(data.shape) != [rows, 1160] or not torch.isfinite(data).all()
                            or data[:, 2].tolist() != tags[:rows] or not (data[:, 5] == 1).all()
                            or not (data[:, 6] == 0).all() or not (data[[11, 19], 1063] > 0).all()
                            or data[1, 3] != 8 * channels or data[56, 3] != 8 * 32):
                        raise ValueError("Invalid sparse observation")
                    sparse_rows[stage] = rows

                plain = call_sparse()
                state = feats[:, :32].T.contiguous().view(1, 32, 8, 1)
                def receive_steps(name, data, dtype):
                    if (dtype != "torch.float32" or list(data.shape) != [4, 2, 32, 8]
                            or (name.startswith(stage + "-state-")
                                and (not torch.equal(data[3, 1], plain.T)
                                     or not torch.equal(data[0, 0], state.view(32, 8))))):
                        raise ValueError("Invalid sparse steps")
                    captured.append(name)
                with euler_packets(True, stage, receive_steps, 8) as velocities:
                    with structure_operators(True, receive_sparse, stage, velocities):
                        for _ in range(count):
                            if not torch.equal(plain, call_sparse()):
                                raise ValueError("Sparse hook changed the result")
                            delta = sampling.to_d(state, torch.tensor(1.), state * 0.25)
                            if not torch.equal(delta, state - state * 0.25):
                                raise ValueError("Euler hook changed the result")
                if sampling.to_d is not original_to_d:
                    raise ValueError("Euler observer leaked")
                if (trellis.SLatFlowModel.forward is not original
                        or torch.nn.functional.scaled_dot_product_attention is not old_sdpa
                        or any(layer._forward_hooks or layer._forward_pre_hooks for layer in sample.modules())):
                    raise ValueError("Sparse observer leaked")
            try:
                with euler_packets(True, "shape1024", receive_steps, 8):
                    raise InterruptedError("forced cancellation")
            except InterruptedError:
                if sampling.to_d is not original_to_d:
                    raise ValueError("Euler observer leaked on cancellation")
            if len(captured) != 8:
                raise ValueError("Unexpected number of Euler frames")
            sdpa = call()
            with structure_operators(True, receive):
                if not torch.equal(sdpa, call()):
                    raise ValueError("SDPA hook changed the fixture")
                for _ in range(11):
                    core(tokens[1:], clock[1:], context[1:], transformer_options={})
        finally:
            trellis.optimized_attention = saved_attention
        if (len(packets) != 2 or torch.nn.functional.scaled_dot_product_attention is not old_sdpa
                or not (packets[1][[11, 19], 1063] > 0).all()):
            raise ValueError("SDPA operand observation failed")
        wire.write(json.dumps(dict(rows=len(tags), samples=1024, blocks=len(core.blocks),
                                   digest=True, sparse=sparse_rows, euler_frames=len(captured), decoder_frames=len(pages), choices=packets[1][[11, 19], 1063].tolist(),
                                   cpu=True, equal=True, restored=True,
                                   version=torch.__version__)).encode("utf-8"))
        wire.flush()


run()
