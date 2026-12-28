# Native generation and the isolated reference

## Ownership

The standard program owns the studio and lightweight SDK. The optional `teamy-mesh-native` binary links the Rust `tch` bindings to the locally supplied LibTorch 2.11.0 ABI. The latter uses the same CLI, profile and queue implementation. `worker start --backend native-cpu` launches that sibling with CUDA hidden, single-thread numerical libraries and Windows idle priority. Do not load a second model in the studio or client.

A worker holds `worker.lock` throughout its lifetime. A second lease protects model access, including direct numerical commands. Exactly one resident pipeline can use a profile, and its stages load lazily. The shape decoder serves the coarse cascade and the final surface. The four independent flow prefixes share a pinned checkpoint identity. A variant change drops the preceding pipeline. Normal job scratch is private and short-lived. The application does not cache arbitrary input folders or search for unclaimed model outputs.

The most recent complete native surface and materials stay available while the model is resident. The cache key includes selected source bytes, variant and seed. Generation resolution is fixed at 1024. A different triangle target, remesh grid or atlas size can reuse the same decode. Mesh verifies the receipt identities and payload digests before assembling a revision. If a new prediction fails, the previous pair remains available only if its receipts and files still validate. If an export finds a damaged pair, the worker discards that pair, retains healthy model weights and requests an explicit retry. It never silently restarts prediction on a damaged cache. `warm` indicates a resident matching model. `reused_decode` means the prediction itself was skipped. Compare timings within the same category.

The worker checks Steam, foreground and visible game windows before admission and during CPU generation. Cold CPU generation requires 21 GiB available RAM on Windows. A fully loaded pipeline or an export-only revision needs 8 GiB. A partially loaded worker can reuse a matching decoded result. New predictions on a partial pipeline go through cold admission because completed retries may have skipped entire networks. These are admission checks. Later memory pressure can still affect an accepted request. Stop and cancellation propagate through `teamy-cancellation`. Work checks cancellation at loading chunks, transformer blocks, attention tiles, sparse operations, grid passes, simplification and baking. A LibTorch call already in progress must return before the next checkpoint. Idle release, cancellation and stop reclaim resident CPU data. An abrupt process kill can strand private temporary folders. No unattended cleanup of unidentified files is attempted.

## Inputs and provenance

[The file manifest](../reference/weights.json) records all five repositories, revisions, byte lengths and SHA-256 digests. [The header manifest](../reference/weight-headers.json) records the expected layouts. Use existing, individually authorized files. DINOv3 is licensed separately. Storage paths are local. No command in the generation workflow fetches weights, installs drivers or starts Podman.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
& $mesh config show
& $mesh config validate --variant turbo
& $mesh model inspect --role dino --verify
& $mesh model inspect --role turbo --verify
& $mesh model schedule --variant turbo --seed 42
```

`config validate` is a lightweight file check. `model inspect --verify` streams the entire selected file. Native loading checks the selected tensor metadata and the complete file digest. Supply local roles `dino`, `shape`, `texture` and the selected `turbo` or `stock` variant. Neither an all-zero checkpoint nor a substitute encoder is used if a file is missing.

The numerical baseline is the existing [Teamy Docs procedure](../../teamy-docs/src/trellis-2.md) and its local example. Upstream code references are pinned to the versions used for the comparison.

- [ComfyUI TRELLIS.2 model](https://github.com/Comfy-Org/ComfyUI/blob/03d670becbc2b198c19a150d436eeea2b853e2a0/comfy/ldm/trellis2/model.py) and [sparse VAE](https://github.com/Comfy-Org/ComfyUI/blob/03d670becbc2b198c19a150d436eeea2b853e2a0/comfy/ldm/trellis2/vae.py)
- [ComfyUI model sampling](https://github.com/Comfy-Org/ComfyUI/blob/03d670becbc2b198c19a150d436eeea2b853e2a0/comfy/model_sampling.py) and [schedulers](https://github.com/Comfy-Org/ComfyUI/blob/03d670becbc2b198c19a150d436eeea2b853e2a0/comfy/samplers.py)
- [Voyager TRELLIS integration](https://github.com/voyager-so/comfyui-voyager-trellis/tree/777b5b0ce3d7ca2027578e5c3d67761721c46159)

## Stage graph

The Rust path uses float32 operator arithmetic. DINO parameters pass through float16 to match reference storage. Diffusion and decoder files store bfloat16 parameters. The optional bfloat16 test mode is slow on this CPU and can flip occupancy thresholds. The resident worker uses float32.

| Stage | Inputs and operation | Output |
| --- | --- | --- |
| Prepare | Transparent object, alpha crop, square framing and resize at 512 and 1024 | RGB pixels and digests |
| DINOv3 | ViT-L/16 with 24 transformer blocks and positional rotation | 1,029 and 4,101 tokens of width 1,024 |
| Structure | 16³ cells, 8 active channels, 24 padded channels, 12 normal Euler steps, shift 5 | Float32 latent |
| Structure decoder | Dense 3D decoder, positive-logit occupancy and pooling | 32³ byte mask |
| Coarse shape | Lexicographic mask coordinates, 512 conditioning, normal schedule | 32 channels per occupied cell |
| Cascade | Sparse shape decoding and 64³ coordinate quantization | 64³ byte mask |
| Fine shape | 1024 conditioning and simple schedule | 32 shape channels per occupied cell |
| Surface | Sparse decoder subdivisions and dual-grid extraction | Positions, indices, subdivision guide |
| Texture | Original seed plus one, fine shape context, 12 normal Euler steps | 32 texture channels per occupied cell |
| Materials | Decoder reuses the surface subdivision guide | Aligned material values |
| Rust GLB | Reconstruct, reduce, project, pack charts, bake base color and packed physical properties | Embedded binary glTF and native audit |

Each flow has 30 transformer blocks and 640 named parameters. Turbo uses four unguided steps per shape stage. Stock uses 12 steps per shape stage with scheduled classifier-free guidance. `model schedule` reports the effective sigma, timestep, guidance and seed for each step. Native sparse input limits are 16,000 occupied cells at 32³ and 32,768 at 64³. Subdivision and output budgets also bound memory. A failed bound produces an error.

## Inspectable execution

Use the resident worker for a normal request. The following standalone commands are for local diagnosis and repeatable stage comparisons in a dedicated shell. Start with a fresh destination. Standalone commands reload the selected files. Stop any worker holding the same profile's model lease first. This sequence uses the synthetic caddy and Turbo settings.

```powershell
. .\scripts\Use-MeshTorch.ps1
$native = .\scripts\Get-MeshDebugBinary.ps1 -Name teamy-mesh-native
$inputFile = '..\teamy-docs\.scratch\trellis\caddy-input\input.png'
$run = (New-Item -ItemType Directory -Path ".scratch\stages-$([guid]::NewGuid().ToString('N'))").FullName
$env:TEAMY_MESH_HOME = Join-Path $run 'profile'
$PSNativeCommandUseErrorActionPreference = $true
$ErrorActionPreference = 'Stop'
& $native model encode --image $inputFile --output "$run\features"
$f512 = "$run\features\conditioning-512.f32"
$f1024 = "$run\features\conditioning-1024.f32"
$base = @('--variant','turbo','--seed','42','--precision','f32')
& $native model sample @base --stage structure --conditioning $f512 --output "$run\structure"
& $native model structure --latent "$run\structure\step-12.f32" --output "$run\grid"
$mask32 = "$run\grid\occupancy-32.u8"
& $native model sample @base --stage shape512 --conditioning $f512 --occupancy $mask32 --output "$run\coarse"
& $native model decode --target cascade --occupancy $mask32 --latent "$run\coarse\step-04.f32" --output "$run\cascade"
$mask64 = "$run\cascade\occupancy-64.u8"
& $native model sample @base --stage shape1024 --conditioning $f1024 --occupancy $mask64 --output "$run\fine"
$shape = "$run\fine\step-04.f32"
& $native model decode --target surface --occupancy $mask64 --latent $shape --output "$run\surface"
& $native model sample @base --stage texture --conditioning $f1024 --occupancy $mask64 --shape $shape --output "$run\texture"
& $native model decode --target texture --occupancy $mask64 --latent "$run\texture\step-12.f32" --guide "$run\surface\subdivisions.bin" --output "$run\appearance"
& $native model assemble --surface "$run\surface" --appearance "$run\appearance" --output "$run\model.glb" --triangles 20000 --texture 1024 --remesh 128
& $native inspect --glb "$run\model.glb"
```

For an alternative texture bake, add `--occupancy $mask64` to `model assemble` with the same decoder pair and choose a new output file. The matching 64³ grid and subdivision guide let the baker sample the sparse 1024³ material grid at the projected surface position. The SDK equivalent is `AssemblyInput::Volume`. The receipt sets `volume_sampling` to true for this mode. With no mask, the standard baker interpolates triangle vertex colors.

Each sample step produces `step-NN.f32` in little-endian contiguous channel-major order and a matching JSON descriptor. Use `--until 1` to stop after the first complete step. Rerun the same sampling command with `--resume <folder>\step-01.json` to continue. Resume validates the stage, variant, precision, effective seed, weights and input digests. Files are created without overwrite. A descriptor is the completion marker. A payload without its descriptor is incomplete.

## Native CUDA sampling

Select `worker start --backend native-cuda` in the standard executable or **Start CUDA worker** in Setup. This option uses the same Windows native binary and the cached LibTorch 2.11.0+cu128 distribution. It requires the single qualified RTX 4090. Choose Turbo and the Rust exporter. For CPU-only work explicitly select `native-cpu`. No worker falls back to another device, model or precision on a guard failure.

The native supervisor keeps CUDA hidden. In `native-cuda` mode it owns the model lease and retains the CPU encoder, dense structure decoder and most recent decoded pair. Four sampling stages and three sparse decoder passes each run in a fresh hidden child of that supervisor. A child must match the current worker generation, active job, settings, private stage request and model lock. It verifies the checkpoint and loads just the selected parameter prefix. The CPU stages hold no copy of those accelerator weights. Each child exits before the next stage, releasing its device context. A warm worker can reuse host modules. Each new prediction pays the per-stage loading cost on CUDA. A warm rebake of a matching pair starts no CUDA process.

Each native pass has a measured private allocator peak and a hard cap derived from the largest recorded value for that pass. Mesh allows 25% variation, adds 256 MiB and rounds up to a 256 MiB boundary. A cold check charges the full cap, 1,662 MiB for setup, 32 MiB of additional device overhead, 2,048 MiB safety and any pending reservations. The setup and overhead allowances come from the conservative historical Turbo Hybrid measurements. They include the original desktop baseline. The allocator measurement excludes that baseline. The complete pipeline takes the largest bound because the child processes run one at a time.

| `model admission --native-stage` | Measured peak MiB | Allocator cap MiB | Cold free MiB before additional reservations |
| --- | ---: | ---: | ---: |
| `dino` | 1,618 | 2,304 | 6,046 |
| `structure` | 2,956 | 4,096 | 7,838 |
| `decode-structure` | 580 | 1,024 | 4,766 |
| `shape512` | 2,906 | 4,096 | 7,838 |
| `decode-cascade` | 1,578 | 2,304 | 6,046 |
| `shape1024` | 3,704 | 5,120 | 8,862 |
| `decode-surface` | 3,138 | 4,352 | 8,094 |
| `texture` | 3,700 | 5,120 | 8,862 |
| `decode-texture` | 3,134 | 4,352 | 8,094 |
| `pipeline` | 3,704 | 5,120 | 8,862 |

The [measurements](qualification.md#measured-cuda-passes) include standalone and complete worker passes. The structure peak includes the paired bfloat16 diagnostic, which stayed within the same enforced 4,096 MiB ceiling. Use `model admission --native-stage pipeline` to inspect the cold estimate for a native job. This command does not reserve a device. Each pass uses its own budget at execution. The isolated Turbo Hybrid reference still requires 20,294 MiB before pending reservations. With 10,645 MiB free and none pending, an otherwise idle RTX 4090 can admit the native pipeline and lacks 9,649 MiB for the reference. An active game or a held inference lock defers either path. Resident apps count against free memory independently of game detection.

The standalone `model sample --cuda` and `model structure --cuda` commands also expose `--precision bf16` for controlled comparisons. The default is `f32`. In these experiments the neural operators use the selected arithmetic, and dense logits, sampler state, Euler updates and saved tensors use float32. The device cap, admission checks, token limits, threshold, model and seed are unchanged. A sampling checkpoint includes its precision. Worker-owned commands reject an explicit precision change even if the stage request is modified. See [controlled sampler comparisons](qualification.md#precision-and-controlled-sampler-inputs).

The child enforces the cap for its exact stage before transferring parameters. It checks the shared mutex, pending reservations, Steam and game activity before touching CUDA. It repeats checks before moving parameters, before inference, at each Euler step and before each level of sparse decoding. It synchronizes after every transformer block so the host measures completed work and can stop before queuing more blocks. A second thread checks the private control files for parent loss or cancellation while a kernel, file read or neighborhood calculation runs. The parent waits for the exact process handle. If the child remains alive after 20 seconds the parent terminates that child and reports the failed acknowledgement.

Transformer evaluations and sparse convolutions run on CUDA. Each sparse tile gathers the same neighbors in the same kernel order as the CPU decoder. The grid and neighborhood indices are built on the CPU. A fence every 16 tiles bounds queued work. Weights keep their checkpoint storage format with float32 projections. `NVIDIA_TF32_OVERRIDE=0` disables TF32. Noise, timestep features and Euler updates use the CPU so that their seeds and arithmetic stay aligned. The child starts with a LibTorch allocation limit of half the board for CUDA initialization. Before transferring weights, the bridge checks the live allocator, applies the smaller per-stage cap and reads the limit back. During work Mesh checks capacity for the remaining portion of that cap as well as safety and pending reservations. A stricter existing limit stays in effect. This requires local CUDA headers at build time. At completion the child synchronizes, releases cuBLAS workspaces, empties its own cache and requires zero current allocated and reserved bytes before reporting peak values. The driver context remains separate and ends with the child. The pass also reports board-level samples taken before initialization, during execution and before and after cache release. Minimum free and minimum uncommitted capacity can occur at different times. Each observation deducts the pending reservation at that instant. Only the allocator statistics measure the child's own memory. The initial limit is 13,422 tokens per flow or fine decoder and 3,269 coarse cells for cascade decoding, based on the full caddy workload. A larger mask fails explicitly. Device-specific checkpoint formats prevent accidental CPU and CUDA mixing.

To run one step outside a worker, use a dedicated shell and a fresh output location. This example expects the 512-pixel tokens saved by the CPU encoder in the previous section. Use `--cuda` explicitly on each `model sample` or `model decode` call in this shell. The native decoder receipt includes a `gpu_stage` field when run on the device.

```powershell
. .\scripts\Use-MeshTorch.ps1 -Cuda
$native = .\scripts\Get-MeshDebugBinary.ps1 -Name teamy-mesh-native
$out = Join-Path $run 'cuda-structure'
& $native model sample --cuda --stage structure --variant turbo --precision f32 --seed 42 --conditioning $f512 --until 1 --output $out
& $native model sample --cuda --stage structure --variant turbo --precision f32 --seed 42 --conditioning $f512 --resume "$out\step-01.json" --output $out
```

Select **Start full CUDA** or `worker start --backend native-cuda-full` to also run DINOv3 and the dense decoder as guarded children of that supervisor. DINOv3 reads only the existing job copy of the PNG, verifies the digest and prepares both sizes. The parent checks the pinned weight identities, shapes, paths and output digests. It rechecks the strict sign test and pooling from all 262,144 dense logits before admitting the coarse-shape pass. The new mode keeps no neural module resident between passes. In worker status, `loaded` records the active pipeline variant and its private lease. A warm result requires actual reuse of the decoded geometry and materials. Every fresh prediction starts with a cold device.

The same native binary also supports standalone `model encode --cuda` and `model structure --cuda` for numerical qualification. These passes use the same admission checks. The encoder accepts the reference’s f16 parameter rounding, float32 SDPA and no activation tracing. It processes both resolutions with one weight load. The dense decoder defaults to float32, tiles its 3D convolutions and thresholds the resulting logits on CPU. Both standalone commands can run without a worker. Output reports include the measured `gpu_stage`. See [the comparison procedure](qualification.md#native-cuda-comparisons).

## Intermediate grids

After structure and cascade decoding the native worker retains the exact 32³ and 64³ occupancy masks used by the next stage. They total 288 KiB in the current job directory, separate from the retry chain. Treat these as private image-derived files. The worker publishes each digest only after an atomic no-overwrite save. A missing optional grid does not prevent generation. An export-only cache hit has no new decoder outputs.

The [Volume page](studio.md#inspect-a-work-in-progress) validates the recorded digest, counts binary flags, skips shared cell faces and rotates the preview from model Z-up to glTF Y-up. It uses the same rasterizer and camera as the final viewport. Navigation away from the grid returns to ordinary job status or the inspected GLB. The preview never replaces the job result.

## Resuming an interrupted worker job

Use `job retry --id <id>` after the original job reaches a terminal state and the cause of the interruption clears. Restart the same native backend if necessary. Changing the worker backend requires a fresh submission, including switching between the two CUDA modes. A retry gets its own ID and result. A fresh submission starts an independent checkpoint chain. For a cold benchmark, use a new submission on an unloaded worker.

The Jobs page and `job progress` expose the last acknowledged native checkpoint. `last_checkpoint.restored` is true after a retry verifies a stored step. It changes to false when that job saves a new step. Model loading, measurement and later cancellation preserve the last receipt. A crash between writing the packet and publishing its receipt can leave the display one step behind. Retry validates actual files before reuse.

The first native job in each retry chain owns up to four private `flow-<stage>.resume` files beside its retained input. A single packet contains a JSON header, newline and the latest complete little-endian float tensor. The worker stages and flushes the packet before replacing the previous one. The current cell limits bound total payload per chain to under 11 MiB. Keep these image-derived records private. They persist across worker exits and idle release with the other job data.

A retry recomputes image conditioning and dependent decoder inputs. It validates the stage, device, model digest, precision, effective seed, conditioning, masks, shape dependency, size, finiteness and latent digest before using any stored step. A complete pass skips the corresponding network. An incomplete pass reports the remaining block count and continues with the next step. A corrupt packet fails the retry with a diagnostic. Use a fresh submission to regenerate from scratch. An interrupted block or decoder restarts from its preceding committed boundary.

## Production tensor diagnostics

[Compare complete or individual stages](qualification.md#isolating-differences-from-the-production-reference) from the pinned synthetic caddy. A dedicated `model trace` session uses the normal host lease, admission gates, guarded reference and cancellation. The SDK identifies all eight tensors by an ordered manifest. `model compare-trace` validates the stored payloads and the checkpoint lineage without starting the model. A missing or nonfinite value is an error. The comparison reports measurements and grid overlap without declaring a tolerance from one prediction.

Use `model compare-trace --reference <capture> --conditioning <features.f32>` to [measure DINOv3 differences](qualification.md#conditioning-before-and-after-rounding) before and after bfloat16 conversion. This read-only calculation can use saved encoder output from either native device.

For a [layer comparison](qualification.md#structure-operator-observations), opt into `model trace --operators` or `Client::trace_caddy_diagnostic` with observations enabled. The additional packet records a sample of the image branch on each structure step. The eighth packet still ends a standard capture. In a dedicated CUDA shell pass the complete capture directory to `model sample --operators` and use the matching conditioning. The stand-alone pass requires an uninterrupted seed 42 Turbo structure schedule. A regular worker never enables this diagnostic. Only the comparison metrics belong in shared reports. Keep captured activations, the input and licensed weights local.

The [structure evaluation controls](qualification.md#structure-evaluation-controls) use the captured Turbo conditioning and require `model sample --cuda --operators <capture> --precision bf16`. The optional `--evaluation cuda-clock` computes the time features on the accelerator. The `paired` setting also batches the two guided evaluations, negative first. The `full-attention` setting adds one fused attention call over all queries per layer. It refuses a quadratic math fallback. All controls keep the original CPU noise and Euler arithmetic. Format 3 descriptors record these choices and cannot resume regular jobs.

New operator traces also compare the complete image-branch activations and the three operands at PyTorch attention calls using SHA-256 of contiguous CPU bytes in their original dtype. The receipt reports equality separately from the sampled errors. Earlier observation files have no complete-activation verdict.

## Isolated Python reference

The reference path is explicitly selected with `worker start --backend reference`. Windows, an already running rootless WSL Podman connection and immutable local image `f9bcc7bf7b9bf2e6bfadb650b39e89d2e4fb3845ae041bd203dadfc598452c0f` are required. Mesh uses `--pull=never`, no network, a read-only root, an unprivileged user, dropped capabilities, disabled privilege escalation and a bounded process count. Only the selected files and required driver components are mounted read-only. The GPU worker passes `/dev/dxg`. CPU probes omit GPU devices. Python is executed only inside that image. Job data travels over the container streams.

### GPU admission

`model admission --variant turbo --exporter hybrid` reports a one-sample cold-start estimate. The SDK equivalent is `Client::gpu_admission`. Neither starts a container or touches a model. The estimate expires immediately. Before starting the reference, Mesh acquires `Local\TeamyInferenceBenchmarkGpu0` exclusively and takes three new readings. The lease remains held during idle and shutdown. Other participating model owners cannot acquire it concurrently.

The [matched synthetic measurements](../../teamy-docs/src/trellis-2.md) recorded the maximum per-process PyTorch reserve and a device-wide high-water mark, without separate per-stage allocator peaks. Mesh budgets the remaining portion of the measured PyTorch peak at every boundary. The smallest rounded-up gap between the observed device and allocator peaks was 1,662 MiB, including the original desktop baseline. Mesh uses that value as a one-time conservative setup allowance before initialization. Subsequent free-memory readings already include the initialized CUDA context. The extra exporter allowance is the remainder of each historical gap. These allowances are estimates, since the original run did not separately record driver allocations. Texture, geometry and other input changes can increase working memory.

| Variant and exporter | Measured PyTorch peak MiB | Exporter allowance MiB | Cold free MiB including setup and 2 GiB safety |
| --- | ---: | ---: | ---: |
| Turbo Hybrid | 16,552 | 32 | 20,294 |
| Stock Hybrid | 17,088 | 32 | 20,830 |
| Turbo Native | 16,552 | 0 | 20,262 |
| Stock Native | 17,088 | 0 | 20,798 |
| Turbo Voyager | 16,626 | 935 | 21,271 |
| Stock Voyager | 16,650 | 903 | 21,263 |

The driver reading already reflects resident apps. Use `model reserve --mib 512 --seconds 60` only if coordinating additional pending allocations outside the common lock. This writes one aggregate to the selected Mesh profile. The worker reloads the aggregate on each check, even after detaching. Replace it as allocations appear in telemetry, or use `model reserve --mib 0` to clear it. Entries expire after the requested lifetime, up to one hour. This accounting cannot allocate GPU memory or claim or release the common lease. Mesh credits only its own live PyTorch allocation, rounded down and capped at the measured peak and current board use. The reference reports it over stdio and blocks for the host’s approval before CUDA initialization, immediately before loading and before each timed inference or export stage. Mesh checks the remaining budget against current free memory, and polls the safety reserve during work. Utilization is reported separately. VRAM occupancy alone never identifies a game.

New reference results record the isolated PyTorch allocator at the beginning and peak of each timed stage. The incremental reserve is the peak minus the starting reservation. The outer export measurement includes nested operations. Account for this overlap when inspecting measurements. These figures exclude other software and allocations outside PyTorch. In particular, an incremental zero can mean that existing cached blocks were sufficient. The current guard retains the historical envelope until new measurements are independently qualified.

A running Steam app or a recognized game window defers work. The guard checks the foreground immediately and scans visible top-level windows at most once a second per checking thread. A detached process can have no readable foreground window. In that case Mesh also checks executable origins from a read-only process snapshot. Individual inaccessible system processes can remain unidentified. Its local heuristic uses executable origins and window classes, reads no titles, sends no input and changes no focus. Transcriber and common launchers are excluded. Neither GPU utilization nor total occupied memory alone implies gaming. Pressure or game activity releases Mesh’s own reference session. Stop targets only its uniquely named container. Unconfirmed cleanup retires the worker and surfaces the error. Keep other GPU users running. For long CPU work, retry after gaming ends.

The reference export choices invoke the pinned Python pipeline. Its `native` exporter is the upstream option. The Rust exporter is named `rust`. Reconstruction and material baking use independent algorithms. Similar silhouettes or low per-stage numerical errors cannot establish lossless equivalence of generated meshes.
