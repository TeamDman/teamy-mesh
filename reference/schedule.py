# SPDX-License-Identifier: MPL-2.0
"""Check schedules and Euler restarts. No weights, images or model evaluation."""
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
    import comfy.model_sampling as ms
    import comfy.samplers
    from comfy.ldm.modules.attention import optimized_attention
    from comfy.k_diffusion.sampling import sample_euler

    class Sampling(ms.ModelSamplingDiscreteFlow, ms.CONST):
        pass

    original = Sampling()
    original.set_parameters(shift=3.0)

    def plan(stage, variant):
        structure = stage == "structure"
        shape = stage in ("shape512", "shape1024")
        count = 4 if variant == "turbo" and shape else 12
        schedule = Sampling()
        schedule.set_parameters(shift=5.0 if structure else 3.0)
        scheduler = comfy.samplers.simple_scheduler if stage == "shape1024" else comfy.samplers.normal_scheduler
        sigmas = scheduler(schedule, count)
        guided = structure or (variant == "stock" and shape)
        cutoff = original.percent_to_sigma(0.667 if structure else 0.769)
        levels = [7.5 if guided and s.item() > cutoff else 1.0 for s in sigmas[:-1]]

        # Closed-form synthetic velocity, independent of the actual networks.
        def predict(x, sigma):
            return x.sin() * sigma

        x = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32).view(1, 32)
        whole = sample_euler(predict, x, sigmas, disable=True, s_churn=0.0)
        for index in range(count):
            x = sample_euler(predict, x, sigmas[index:index+2], disable=True, s_churn=0.0)
        if not torch.equal(x, whole) or not torch.isfinite(whole).all():
            raise ValueError("Segmenting the Euler schedule changed the synthetic output")
        return dict(variant=variant, stage=stage, seed=43 if stage == "texture" else 42,
                    guidance=levels, sigmas=sigmas.tolist())

    plans = [plan(stage, variant) for variant in ("turbo", "stock")
             for stage in ("structure", "shape512", "shape1024", "texture")]
    json.dump(dict(torch=torch.__version__, backend=optimized_attention.__name__, plans=plans),
              wire, allow_nan=False)
    wire.flush()


run()
