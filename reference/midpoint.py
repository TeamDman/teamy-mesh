# SPDX-License-Identifier: MPL-2.0
"""Model-free test of the midpoint path on an irregular closed torus."""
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
    from comfy_extras.mesh3d.postprocess import qem_decimate as qem

    points, faces = irregular_torus()
    x = torch.tensor(points, dtype=torch.float32, device="cpu")
    f = torch.tensor(faces, dtype=torch.long, device="cpu")
    original = qem._greedy_matching
    rounds = []

    def digest(t):
        return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()

    def matching(edges, err, alive, limit):
        chosen = original(edges, err, alive, limit)
        if len(rounds) >= 128:
            raise ValueError("Unexpected round count")
        rounds.append(dict(candidates=len(edges), selected=len(chosen),
                           pairs_sha256=digest(edges[chosen].int())))
        return chosen

    try:
        qem._greedy_matching = matching
        vertices, triangles, _ = qem.qem_simplify(x, f, 192, config=qem.QEMConfig())
    finally:
        qem._greedy_matching = original
    result = dict(torch=str(torch.__version__), device=str(x.device),
                  input_points_sha256=digest(x), input_faces_sha256=digest(f.int()),
                  output_points_sha256=digest(vertices), output_faces_sha256=digest(triangles.int()),
                  points=len(vertices), faces=len(triangles), rounds=rounds)
    json.dump(result, wire, allow_nan=False)
    wire.flush()


run()
