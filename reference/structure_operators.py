# SPDX-License-Identifier: MPL-2.0
# Diagnostic only. Called from caddy_capture after verifying the original
# synthetic PNG, seed, settings, image and reference weight manifest.
def structure_operators(enabled, emit):
    import contextlib

    if not enabled:
        return contextlib.nullcontext()

    import hashlib
    import torch
    from comfy.ldm.trellis2.model import SparseStructureFlowModel

    rows = []
    step = 0
    previous = SparseStructureFlowModel.forward
    kinds = {torch.float32: 1, torch.bfloat16: 2, torch.float16: 3}

    def forward(module, x, t, cond, *args, **kwargs):
        nonlocal step
        batch = x.shape[0]
        if batch not in (1, 2) or not isinstance(cond, torch.Tensor):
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
        if step > 12:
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
            if value.shape[0] != batch or value.dtype not in kinds or len(rows) >= 90:
                raise ValueError("Unexpected structure operator")
            # Take a CPU copy before widening or indexing. No full hidden
            # activation survives the callback or leaves the container.
            flat = value.detach()[slot].cpu().reshape(-1)
            count = flat.numel()
            if not 0 < count <= 3 * 4096 * 1536:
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
        SparseStructureFlowModel.forward = forward
        try:
            yield
            if step != 12 or len(rows) != 90:
                raise ValueError("Missing structure operator rows")
            emit("structure-operators", torch.stack(rows), "torch.float32")
        finally:
            SparseStructureFlowModel.forward = previous

    return observe()
