# SPDX-License-Identifier: MPL-2.0
# CPU-only transfers from a single already decoded synthetic sample.
def capture_surface(vertices, faces, subdivisions):
    import torch
    if len(subdivisions) != 4:
        raise ValueError("Expected the four sparse subdivisions")
    v = vertices.detach().cpu().float()
    f = faces.detach().cpu()
    if (v.ndim != 2 or f.ndim != 2 or v.shape[1] != 3 or f.shape[1] != 3
            or not 8 <= len(v) <= 4194304 or not 8 <= len(f) <= 8000000
            or len(f) % 2 != 0 or f.dtype not in (torch.int32, torch.int64)
            or f.min().item() < 0 or f.max().item() >= len(v) or not torch.isfinite(v).all()):
        raise ValueError("Invalid surface capture")
    masks = []
    for sub in subdivisions:
        a = sub.feats.detach().cpu()
        if a.ndim != 2 or a.shape[1] != 8 or not torch.isfinite(a).all():
            raise ValueError("Invalid subdivision logits")
        masks.append(((a > 0).byte() * (1 << torch.arange(8, device="cpu"))).sum(-1).byte())
    return masks, v, f.int()


def emit_decoders(surface, voxel, send):
    import torch
    masks, v, f = surface
    xyz = voxel.data.detach().cpu()
    channels = voxel.voxel_colors.detach().cpu()
    if xyz.ndim == 2 and xyz.shape[1] == 4 and torch.count_nonzero(xyz[:, 0]).item() == 0:
        xyz = xyz[:, 1:]
    if (int(voxel.resolution) != 1024 or xyz.dtype not in (torch.int32, torch.int64)
            or xyz.shape != (len(v), 3) or channels.shape != (len(v), 6)
            or xyz.min().item() < 0 or xyz.max().item() >= 1024 or not torch.isfinite(channels).all()):
        raise ValueError("Invalid material capture")
    for i, bits in enumerate(masks):
        send(f"guide-{i}", bits, str(bits.dtype))
    # Mesh coordinates are y-up. Recover original x,y,z voxel row order.
    x, y, z = xyz.int().unbind(-1)
    packed = (x << 20) | ((1023-z) << 10) | y
    send("cells", packed, str(packed.dtype))
    for label, data, count in (("vertex", v, 4), ("triangle", f, 8), ("material", channels, 8)):
        for index, page in enumerate(data.tensor_split(count)):
            send(f"{label}-{index}", page.float() if page.is_floating_point() else page, str(data.dtype))
