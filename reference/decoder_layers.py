# SPDX-License-Identifier: MPL-2.0
# Installed only for the isolated --capture decoder-layers diagnostic.
def decoder_layers(model, texture, send):
    import contextlib
    import hashlib
    import torch

    rows = []
    hooks = []

    def record(code, value):
        tensor = value[0] if isinstance(value, tuple) else value
        x = getattr(tensor, "feats", tensor).detach()
        if (x.dtype != torch.bfloat16 or x.ndim != 2 or not 1 <= x.shape[0] <= 4194304
                or not 1 <= x.shape[1] <= 4096 or len(rows) >= 204):
            raise ValueError("Unexpected sparse decoder activation")
        digest = hashlib.sha256()
        # Preserve BF16 words without widening. No extra device buffers.
        for part in x.split(max(1, 2097152 // x.shape[1]), 0):
            raw = part.cpu().contiguous().view(torch.uint8)
            digest.update(raw.numpy())
        rows.append([len(rows), code, x.shape[0], x.shape[1], *digest.digest()])

    def watch(module, code, before=False):
        if before:
            handle = module.register_forward_pre_hook(lambda m, args: record(code, args[0]))
        else:
            handle = module.register_forward_hook(lambda m, args, result: record(code, result))
        hooks.append(handle)

    @contextlib.contextmanager
    def observe():
        try:
            watch(model.from_latent, 0, True)
            watch(model.from_latent, 1)
            for level, count in enumerate([4, 16, 8, 4]):
                stage = model.blocks[level]
                if len(stage) != count + 1:
                    raise ValueError("Unexpected sparse decoder blocks")
                for block in list(stage)[:count]:
                    for code, layer in enumerate((block.conv, block.norm, *block.mlp, block), 2):
                        watch(layer, code)
                watch(stage[-1].conv2, 8, True)
                watch(stage[-1], 9)
            watch(model.output_layer, 10, True)
            watch(model.output_layer, 11)
            yield
            if len(rows) != 204:
                raise ValueError("Incomplete sparse decoder observations")
            label = "texture-layers" if texture else "surface-layers"
            send(label, torch.tensor(rows, dtype=torch.float32, device="cpu"), "torch.float32")
        finally:
            for hook in hooks:
                hook.remove()

    return observe()
