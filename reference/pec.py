# SPDX-License-Identifier: MPL-2.0
"""Model-free test of the PEC and PCA projection on an irregular closed torus."""
import hashlib
import json
import os

wire = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected the unprivileged CPU probe")
    import numpy as np
    import engine
    import torch
    torch.set_num_threads(1)
    engine.configure(cpu=True)
    from comfy_extras.mesh3d.uv_unwrap import mesh, segment, parameterize

    points, faces = irregular_torus()
    xyz = torch.tensor(points, dtype=torch.float32, device="cpu")
    triangles = torch.tensor(faces, dtype=torch.long, device="cpu")
    surface = mesh.build_mesh(xyz, triangles)
    chart_bounds = []

    def digest(a):
        return hashlib.sha256(a.astype("<i4").tobytes()).hexdigest()

    def progress(done, total):
        chart_bounds.append(total - done)

    coarse = segment.cluster_charts_pec(surface, max_cost=1.0, min_faces=1, progress_callback=progress)
    labels = segment.cluster_charts_pec(surface, max_cost=1.0).numpy()
    count = int(labels.max()) + 1
    keys = labels[:, None] * len(points) + triangles.numpy()
    vertices, local = np.unique(keys.ravel(), return_inverse=True)
    v = xyz.numpy().astype(np.float64)[vertices % len(points)]
    projected = parameterize.ortho_project_concat(v, vertices // len(points), count)
    rms, peak, flips, zero = parameterize.stretch_metrics_concat(
        v, projected, local.reshape(-1, 3), labels, count)
    sizes = np.bincount(labels)
    mixed = np.minimum(flips, sizes - flips)
    chart_offsets = np.concatenate(([0], np.cumsum(np.bincount(vertices // len(points)))))
    row_slot = np.empty(len(labels), dtype=np.int64)
    for index in range(count):
        row_slot[labels == index] = np.arange(sizes[index])
    rejected = np.flatnonzero((rms > 1.5) | (peak > 2) | (mixed > 0) | (zero > 0))
    solutions = parameterize.lscm_charts_batch(
        v, projected, local.reshape(-1, 3), row_slot, labels, vertices // len(points),
        chart_offsets, rejected, count, device=torch.device("cpu"))
    solved = []
    for index in rejected:
        start, stop = chart_offsets[index:index + 2]
        uv = solutions[int(index)]
        points3 = v[start:stop]
        first = int(np.sum((points3 - points3[0])**2, axis=1).argmax())
        second = int(np.sum((points3 - points3[first])**2, axis=1).argmax())
        solved.append(dict(chart=int(index), pins=[first, second], uv=uv.tolist()))
    result = dict(torch=str(torch.__version__), device=str(xyz.device),
                  input_faces_sha256=digest(triangles.numpy()), chart_bounds=chart_bounds,
                  coarse_sha256=digest(coarse.numpy()), labels_sha256=digest(labels),
                  charts=count, sizes=sizes.tolist(), rms=rms.tolist(), peak=peak.tolist(),
                  reversed_faces=mixed.tolist(), zero_area=zero.tolist(), solved=solved)
    json.dump(result, wire, allow_nan=False)
    wire.flush()


run()
