# SPDX-License-Identifier: MPL-2.0
"""Small deterministic CPU fixture for the two enabled remesh postprocessing stages."""
import hashlib
import json
import os

wire = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected the unprivileged CPU probe")
    import engine
    import torch
    torch.set_num_threads(1)
    engine.configure(cpu=True)
    from comfy_extras.mesh3d.postprocess.remesh import _filter_components, _taubin_smooth

    # A sloped patch with 512 triangles. A disconnected tetrahedron is
    # below floor(512 / 100). Its vertices follow the patch in the buffer.
    points = [[(x - 8) / 16, (y - 8) / 16, ((x + 3*y + x*y) % 11 - 5) / 64]
              for y in range(17) for x in range(17)]
    faces = []
    for y in range(16):
        for x in range(16):
            a = y * 17 + x
            faces.extend([[a, a+1, a+17], [a+1, a+18, a+17]])
    points.extend([[1., 0., 0.], [1.5, 0., 0.], [1., 0.5, 0.], [1., 0., 0.5]])
    faces.extend([[289,291,290], [289,290,292], [290,291,292], [291,289,292]])
    x = torch.tensor(points, dtype=torch.float32, device="cpu")
    f = torch.tensor(faces, dtype=torch.long, device="cpu")
    kept = _filter_components(x, f, min_fraction=0.01, drop_inverted=False, drop_enclosed=False)
    if tuple(kept.shape) != (512, 3) or not torch.equal(f[:512], kept):
        raise ValueError("Unexpected retained face set")
    completed = []
    smoothed = _taubin_smooth(x, kept, iters=20, lam=0.5, mu=-0.53,
                              progress_callback=lambda: completed.append(True))
    if len(completed) != 20 or not torch.isfinite(smoothed).all():
        raise ValueError("Invalid smoothing result")

    def digest(value):
        return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()

    # Analytic, signed, non-zero corner samples. The large lobe includes
    # different edge fractions. Two isolated contacts exercise the split.
    from comfy_extras.mesh3d.postprocess.remesh import _dual_contour
    from comfy_extras.mesh3d.postprocess.qem_decimate import _split_touching_sheets
    n = 16
    cells = torch.tensor([(i*17+j)*17+k for i in range(n) for j in range(n)
                          for k in range(n)], dtype=torch.long, device="cpu")
    keys = torch.arange(17**3, dtype=torch.long, device="cpu")
    i, j, k = keys//289, (keys//17)%17, keys%17
    solid = (i-6)**2 + (j-7)**2 + (k-8)**2 <= 24
    for at in [(12,12,6), (13,13,6), (14,14,7)]:
        solid |= (i == at[0]) & (j == at[1]) & (k == at[2])
    field = torch.where(solid, -1., 1.) * torch.where((i + 2*j + k) % 3 == 0, 3., 1.)
    center = torch.zeros(3, device="cpu", dtype=torch.float32)
    dual_v, dual_f = _dual_contour(cells, field, keys, n, 1.0, center)
    split_f, ids = _split_touching_sheets(dual_v, dual_f)
    split_v = dual_v[ids]
    if len(split_f) != len(dual_f) or len(split_v) <= len(dual_v):
        raise ValueError("Expected a vertex or edge contact")
    dual_smoothed = _taubin_smooth(split_v, split_f, 20, 0.5, -0.53)
    dual = dict(cells=len(cells), points=len(dual_v), split_points=len(split_v), faces=len(dual_f),
                field_sha256=digest(field), points_sha256=digest(dual_v),
                triangles_sha256=digest(dual_f.int()), split_points_sha256=digest(split_v),
                split_triangles_sha256=digest(split_f.int()), smooth_sha256=digest(dual_smoothed))

    # Exercise the live observer without weights. Translate only these
    # local corner keys into a small patch of the 128-grid frame.
    import importlib
    from comfy_extras import nodes_mesh_postprocess as ops
    from voyager import native
    module = importlib.import_module("comfy_extras.mesh3d.postprocess.remesh")
    moved = ((i+56)*129+j+56)*129+k+56
    args = moved[cells], field, moved, 128, 131/128, center
    kwargs = dict(tri_face_normals=None, qef_query=None, corner_valid=None)
    baseline, ids0 = module._dual_contour(*args, **kwargs)
    observations = {}
    with contour_observer(lambda name, value, _: observations.update({name: value})) as after:
        local, ids1 = module._dual_contour(*args, **kwargs)
        remapped, owners = module._split_touching_sheets(local, ids1)
        synthetic = native.single_mesh(local[owners], remapped)
        after(ops.RemeshMesh, [synthetic])
        after(ops.DecimateMesh, [synthetic])
    if (len(observations) != 12 or not torch.equal(local, baseline) or not torch.equal(ids0, ids1)
            or not torch.equal(observations["contour-voxels"], moved[cells].int())
            or not torch.equal(observations["contour-corners"], moved.int())
            or not torch.equal(observations["contour-distance"], field)
            or not torch.equal(observations["split-points"], local[owners])
            or not torch.equal(observations["remesh-indices"], remapped.int())
            or module._dual_contour is not _dual_contour
            or module._split_touching_sheets is not _split_touching_sheets):
        raise ValueError("Contour observer changed the fixture or leaked a hook")
    json.dump(dict(observations=len(observations), dual=dual, torch=str(torch.__version__), device=str(smoothed.device), pairs=len(completed),
                   input_faces=len(faces), retained_faces=kept.size(0), retained_points=289,
                   input_sha256=digest(x[:289]), faces_sha256=digest(kept.int()),
                   output_sha256=digest(smoothed[:289])),
              wire, allow_nan=False)
    wire.flush()


run()
