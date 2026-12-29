# SPDX-License-Identifier: MPL-2.0
# Diagnostic only. Called from caddy_capture after verifying the original
# synthetic PNG, seed, settings, image and reference weight manifest.
def structure_operators(enabled, emit, stage="structure", steps_out=None):
    import contextlib

    if not enabled:
        return contextlib.nullcontext()

    import hashlib
    import torch
    from comfy.ldm.trellis2.model import SparseStructureFlowModel, SLatFlowModel

    if stage not in ("structure", "shape1024", "texture"):
        raise ValueError("Unsupported observation stage")
    sparse = stage != "structure"
    owner = SLatFlowModel if sparse else SparseStructureFlowModel
    steps = 4 if stage == "shape1024" else 12
    expected = 57 + 3 * (steps - 1)
    maximum = 3 * (13469 if sparse else 4096) * 1536

    rows = []
    step = 0
    previous = owner.forward
    kinds = {torch.float32: 1, torch.bfloat16: 2, torch.float16: 3}

    def forward(module, x, t, cond, *args, **kwargs):
        nonlocal step
        batch = x.shape[0]
        if (batch not in (1, 2) or (sparse and batch != 1)
                or not isinstance(cond, torch.Tensor)):
            raise ValueError("Unexpected structure batch")
        roles = (kwargs.get("transformer_options") or {}).get("cond_or_uncond")
        if roles is None:
            # The pinned workflow supplies one positive and (when guided)
            # one all-zero negative context. Find that image without a CUDA op.
            roles = [0 if torch.count_nonzero(row.detach().cpu()).item() else 1 for row in cond]
        if len(roles) != batch or list(roles).count(0) > 1:
            raise ValueError("Unexpected conditioning layout")
        if 0 not in roles:
            return previous(module, x, t, cond, *args, **kwargs)
        slot = list(roles).index(0)
        step += 1
        if step > steps:
            raise ValueError("Unexpected structure step")
        handles = []
        original_sdpa = torch.nn.functional.scaled_dot_product_attention
        attention = {}

        def digest(tensor):
            raw = tensor.contiguous().view(torch.uint8).numpy()
            return list(hashlib.sha256(memoryview(raw)).digest())

        def observe_attention(q, k, v, *other, **options):
            # The call is inside Comfy's local backend-selection context. Only
            # the first two attention modules of the first block are observed.
            index = len(rows)
            if index in (11, 19):
                if index in attention:
                    raise ValueError("Multiple attention calls at one observation")
                if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape
                        or q.shape[0] != batch or k.shape[0] != batch
                        or q.dtype != k.dtype or k.dtype != v.dtype):
                    raise ValueError("Unexpected attention inputs")
                selected = torch._fused_sdp_choice(q, k, v, *other, **options)
                if selected not in (0, 1, 2, 3):
                    raise ValueError("Unexpected attention backend")
                extra = [1 + selected]
                for operand in (q, k, v):
                    extra.extend(digest(operand.detach()[slot].cpu()))
                attention[index] = extra
            return original_sdpa(q, k, v, *other, **options)

        def record(label, value):
            if sparse:
                # SLat alternates between packed [N, C] features and
                # batched [1, N, C] context. The pinned pass has one image.
                value = getattr(value, "feats", value)
                if value.shape[0] != 1:
                    value = value.unsqueeze(0)
            if value.shape[0] != batch or value.dtype not in kinds or len(rows) >= expected:
                raise ValueError("Unexpected structure operator")
            # Take a CPU copy before widening or indexing. No full hidden
            # activation survives the callback or leaves the container.
            flat = value.detach()[slot].cpu().reshape(-1)
            if steps_out is not None and label == "velocity":
                if not sparse or value.ndim != 3 or value.shape[2] != 32:
                    raise ValueError("Expected one sparse velocity")
                steps_out.append(flat.view(-1, 32).T.contiguous().float())
            count = flat.numel()
            if not 0 < count <= maximum:
                raise ValueError("Unexpected structure activation size")
            indices = torch.arange(1024, dtype=torch.int64, device="cpu") * (count - 1) // 1023
            tag = int.from_bytes(hashlib.sha256(label.encode("ascii")).digest()[:2], "little")
            header = torch.tensor([2, len(rows), tag, count, kinds[value.dtype], batch, slot],
                                  dtype=torch.float32, device="cpu")
            # A zero attention tag means this path did not call PyTorch SDPA.
            metadata = digest(flat) + attention.pop(len(rows), [0] * 97)
            rows.append(torch.cat((header, flat.index_select(0, indices).float(),
                                   torch.tensor(metadata, dtype=torch.float32, device="cpu"))))

        def hook(layer, label, before=False):
            if before:
                handle = layer.register_forward_pre_hook(
                    lambda _m, values: record(label, values[0]))
            else:
                handle = layer.register_forward_hook(
                    lambda _m, _a, result: record(label, result))
            handles.append(handle)

        try:
            hook(module.input_layer, "tokens", True)
            hook(module.t_embedder.mlp[0], "frequency", True)
            hook(module.out_layer, "velocity")
            if step == 1:
                torch.nn.functional.scaled_dot_product_attention = observe_attention
                record("condition", cond)
                hook(module.input_layer, "input")
                hook(module.t_embedder, "clock")
                hook(module.adaLN_modulation, "modulation")
                block = module.blocks[0]
                hook(block.norm1, "norm-1")
                hook(block.self_attn, "self-input", True)
                hook(block.self_attn.to_qkv, "self-qkv")
                hook(block.norm2, "self-residual", True)
                hook(block.norm2, "norm-2")
                hook(block.cross_attn.to_q, "cross-q-proj")
                hook(block.cross_attn.to_kv, "cross-kv")
                hook(block.norm3, "cross-residual", True)
                hook(block.norm3, "norm-3")
                hook(block.mlp, "mlp-input", True)
                hook(block.mlp, "mlp-output")
                for name, layer in (("self", block.self_attn), ("cross", block.cross_attn)):
                    hook(layer.q_rms_norm, name + "-q")
                    hook(layer.k_rms_norm, name + "-k")
                    hook(layer.to_out, name + "-heads", True)
                    hook(layer.to_out, name + "-output")
                for index, layer in enumerate(module.blocks):
                    hook(layer, f"block-{index + 1:02d}")
                hook(module.out_layer, "final-norm", True)
            return previous(module, x, t, cond, *args, **kwargs)
        finally:
            if step == 1:
                torch.nn.functional.scaled_dot_product_attention = original_sdpa
            for handle in handles:
                handle.remove()

    @contextlib.contextmanager
    def observe():
        owner.forward = forward
        try:
            yield
            if step != steps or len(rows) != expected:
                raise ValueError("Missing " + stage + " operator rows")
            emit(stage + "-operators", torch.stack(rows), "torch.float32")
        finally:
            owner.forward = previous

    return observe()


def euler_packets(enabled, stage, receive, positions=13469):
    """Observe sampler inputs, network velocity and the two Euler intermediates."""
    import contextlib
    if not enabled:
        return contextlib.nullcontext()
    import torch
    import comfy.k_diffusion.sampling as sampler
    if stage not in ("shape1024", "texture") or positions not in (8, 13469):
        raise ValueError("Unexpected sparse Euler observation")
    steps = 4 if stage == "shape1024" else 12
    velocity = []
    calls = []
    original = sampler.to_d

    def observed(x, sigma, denoised):
        result = original(x, sigma, denoised)
        if len(calls) >= steps or len(velocity) != len(calls) + 1:
            raise ValueError("Unexpected number of Euler steps")
        state = []
        for value in (x, denoised, result):
            if value.dtype != torch.float32 or list(value.shape) != [1, 32, positions, 1]:
                raise ValueError("Unexpected sampler tensor")
            state.append(value.detach().cpu().contiguous().view(32, positions).clone())
        calls.append(state)
        return result

    @contextlib.contextmanager
    def capture():
        sampler.to_d = observed
        try:
            yield velocity
            if len(calls) != steps or len(velocity) != steps:
                raise ValueError("Incomplete sparse Euler observations")
            for first in range(0, steps, 4):
                chunk = calls[first:first+4]
                for name, values in (("state", ([v[0] for v in chunk], velocity[first:first+4])),
                                     ("euler", ([v[1] for v in chunk], [v[2] for v in chunk]))):
                    data = torch.stack([torch.stack(pair) for pair in zip(*values)])
                    if (list(data.shape) != [4, 2, 32, positions] or data.device.type != "cpu"
                            or data.dtype != torch.float32 or not torch.isfinite(data).all()):
                        raise ValueError("Invalid sparse Euler data")
                    receive(f"{stage}-{name}-{first+1:02d}", data, "torch.float32")
        finally:
            sampler.to_d = original

    return capture()
