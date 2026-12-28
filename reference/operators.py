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
                                   digest=True, choices=packets[1][[11, 19], 1063].tolist(),
                                   cpu=True, equal=True, restored=True,
                                   version=torch.__version__)).encode("utf-8"))
        wire.flush()


run()
