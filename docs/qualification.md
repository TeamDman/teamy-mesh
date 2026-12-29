# Mesh qualification

Run these checks from the repository root in a dedicated PowerShell 7.4 process. Each comparison uses the synthetic tea caddy or explicitly constructed numeric fixtures. The source PNG has SHA-256 `5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9`. Local receipts, input data, model files and generated outputs are excluded from Git.

## Studio, queue and assets

```powershell
.\check-all.ps1 -Headless -Archive -AllFeatures -Jobs 1
.\scripts\Test-FlowChain.ps1
.\scripts\Test-Windows.ps1 -Admission
```

The Windows run passed 61 default unit tests, 18 integration tests and 78 tests with the native feature set. Some tests run in both configurations. The default suite covers asynchronous worker control, CLI discovery, malformed GLBs, input preparation, reconstruction, worker admission, output conflicts and cancellation. The native set also checks attention, positions, resume validation, spatial neighborhoods and streaming across convolution tiles.

The full studio run with `-Admission` and `-VolumeRun` produced 24 captures across five window sizes. This included four comparison views, a check of the GPU estimate before any generation worker started, and three grid views. The 32³ view showed 3,269 occupied cells, and the 64³ view showed 13,422. Back and forward restored the correct GLB or verified grid, and a grid-only export was rejected. The standalone launcher also opened a private headless 20,000-triangle demo, saved a 1320 × 840 screenshot, closed and exited successfully. The sizes in points were 1320 × 840, 1280 × 800, 960 × 640, 720 × 560 and 480 × 360. The smaller windows used 125%, 150% and 200% scale, respectively. Inspected the textured viewport, topology, tabs, settings, source and in-progress states for clipped content. The screenshots use the application's egui paint commands and a software rasterizer. A separate no-paint test sends Show, Resize, Hide and Close through the window command channel and asserts the commands returned by eframe’s hidden logic pass. It creates no OS window. Foreground native dialogs, display migration and physical input remain manual checks.

The live comparison and standalone PNG preview gave identical statistics for the archived Turbo Hybrid run 04 and native CPU reconstruction. The diffuse front view at yaw 0 and pitch 14 had 246,963 shared pixels out of a union of 248,327 at 768 × 768. Silhouette IoU was 0.9945072 and mean absolute RGB difference was 22.34661 out of 255. Moving the divider preserved the statistics. Changing camera and shading recomputed both projections. The headless tests covered file, tab and job selectors, same-file equality, rejection of invalid targets, history and clearing the comparison. After an initial crop at 200% scale the compact picker kept the active tab and its close action visible.

`Test-Reference.ps1` compared all 36 previous GLBs to the archived mesh reports. Twenty passed all checks and 16 had known review flags. No reports disagreed. The largest absolute signed volume difference was 1.11 × 10⁻⁹. Re-rendering 18 corresponding views yielded silhouette intersection over union (IoU) of 1.0000000 and worst mean absolute RGB error of 0.000952 on a 0–255 scale. Each view uses the same camera and background as the archived image.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
$qualify = .\scripts\Get-MeshDebugBinary.ps1 -Name qualify_views
$cache = '..\teamy-docs\.scratch\trellis'
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
foreach ($group in 'turbo-hybrid-02','turbo-native-03','stock-native-01','stock-hybrid-01','turbo-32-01','stock-32-01') {
    & $qualify $mesh "$cache\$group\run-04"
}
```

## Native model stages

Use an already running, rootless WSL Podman connection with the local pinned image and verified licensed files described in [the reference procedure](native.md). The suite uses one CPU thread, no GPU device and no container networking. It writes four new directories under `.scratch` sharing one run ID. Do not run several model tests concurrently.

```powershell
$connection = Read-Host 'Name of the running rootless connection'
.\scripts\Test-Schedule.ps1 -ReferenceMachine $connection
.\scripts\Test-Numerics.ps1 -ReferenceMachine $connection
```

The schedule test needs no model files. Against the isolated PyTorch 2.11.0 CPU scheduler, all 32 Turbo and 48 stock float32 sigma pairs, effective seeds and guidance values matched. Segmenting the pinned Euler integrator into separate steps gave the same output bytes as a continuous pass on a nonuniform synthetic tensor. These results cover the schedule. Model predictions are checked separately.

The numerical suite calls `Test-Conditioning.ps1`, `Test-Structure.ps1`, `Test-SparseFlows.ps1`, the native `model sample` and `model decode` commands, and the isolated `Invoke-MeshCpuProbe.ps1`. Independent comparisons enforce thresholds in `Compare-Flow.ps1` and `Compare-Sparse.ps1`. Decoder checks require matching discrete outputs. The following measurements came from Windows x64 CPU runs of these stages with float32 arithmetic. RMSE is root mean squared error. Peak is maximum absolute error.

| Compared output | Values | RMSE | Peak |
| --- | ---: | ---: | ---: |
| DINOv3, 512 | 1,053,696 | 3.268e-7 | 1.097e-5 |
| DINOv3, 1024 | 4,199,424 | 4.753e-7 | 1.857e-5 |
| Structure Euler step 1, including padding | 131,072 | 3.468e-8 | 4.768e-7 |
| Dense structure decoder logits | 262,144 | 8.908e-5 | 5.875e-4 |
| Coarse shape Euler step 1 | 1,408 | 6.059e-7 | 4.619e-6 |
| Fine shape Euler step 1 | 1,408 | 3.618e-7 | 1.669e-6 |
| Texture Euler step 1 | 1,408 | 4.518e-8 | 2.384e-7 |
| Sparse surface positions | 5,757 | 2.003e-9 | 5.960e-8 |
| Sparse material channels | 11,514 | 8.440e-8 | 4.172e-7 |

The 512 and 1024 prepared RGB buffers matched the isolated Pillow outputs exactly. Each DINO token comparison had cosine similarity above 0.999999999999. DINO took 9.458 and 66.383 seconds in that run. Only eight structure channels carry signal. Their first-step RMSE was 6.626e-8. The dense decoder's independent fixture matched all 32,768 occupancy decisions. Using bfloat16 arithmetic in a separate experiment changed one decision.

The sparse probes use an asymmetric 44-cell fixture with disconnected regions, real model parameters and caddy conditioning. Surface cell counts were 44 → 294 → 613 → 754 → 1,919. The 64³ mask, four subdivision levels and indices of all 1,758 triangles matched byte for byte. The final streaming change reproduced both floating-point buffers from the preceding native implementation exactly.

For a longer standalone check, [run the stage graph](native.md#inspectable-execution). Resuming the 12-step structure pass from the first completed step yielded final latent SHA-256 `4ac7b88b75bc2814f4160acd4d89d826dbd0e0e229117ae70e88fcf144a6ea7f`. The native caddy mask contained 3,269 cells. The archived Turbo Hybrid GPU result contained 3,280. Different arithmetic, backend and export algorithms preclude a claim of bitwise or lossless end-to-end equivalence.

## Native mesh exporter

Rebaking an existing 20,000-triangle GLB tests reconstruction, reduction, material projection and export in isolation. This test starts with an already generated mesh.

```powershell
$source = "$cache\turbo-hybrid-02\run-04"
$copy = ".scratch\rebake-$([guid]::NewGuid().ToString('N')).glb"
& $mesh model assemble --glb "$source\model.glb" --output $copy --triangles 20000 --texture 1024 --remesh 128
& $mesh inspect --glb $copy
& $qualify $mesh $source $copy
```

The Rust exporter extracted 342,676 triangles and reduced them to 20,000 in 123 charts. The complete rebake took 4.853 seconds in the measured debug run. It produced 10,002 welded vertices, one component, Euler characteristic 2, two embedded maps and no audit flags.

| View | Silhouette IoU | Mean absolute RGB error, 0–255 |
| --- | ---: | ---: |
| Front | 0.9990772 | 1.258534 |
| Side | 0.9992228 | 1.045514 |
| Rear | 0.9992067 | 0.952073 |

## Whole jobs

```powershell
.\scripts\Test-NativeWorker.ps1 -Mode Cancel
.\scripts\Test-NativeWorker.ps1 -Mode Resume
$case = [guid]::NewGuid().ToString('N')
.\scripts\Test-NativeWorker.ps1 -Mode Complete -Run $case -KeepProbeOutputs
.\scripts\Test-Windows.ps1 -Admission -VolumeRun $case
```

The first command starts a private worker, opens a headless studio and cancels during the first DINO transformer. The worker reached `cancelled` with no result, no output directory and no live numerical scratch. The Resume test cancels during structure step two, stops the private CPU worker and starts a new one. It checks that an explicit retry begins with 570 remaining blocks and keeps the digest of the first committed step. On the cold restart test, the first job saved step one and stopped at block 61 of 630. The replacement worker restored that step and reached block 1 of 570 in 67.3 seconds. Cancelling the retry left the saved packet hash unchanged. A Jobs capture exposed a stale remaining-time estimate on a cancelled stage. Reopening those records with the corrected SDK kept the measured block counts and rates and cleared the whole-job and stage estimates. The Complete command allows up to 16 hours. It checks a cold Turbo seed 42 run, digest and GLB read-back, a second export with the resident decoded result, screenshots, idle release and shutdown. The optional `-KeepProbeOutputs` retains the 32 committed Euler steps, image conditioning, occupancy masks and sparse decoder outputs for comparisons. Omit it for a routine smoke test.

### Measured native generation

A cold Windows CPU pass on one idle-priority thread took 21,645.469 seconds end to end (6 h 00 min 45 s). This was the real worker path from the transparent caddy through both DINO encodings, the Turbo network, the decoders and the native exporter. It ran in a debug build. The job began before later UI and recovery additions, so that pass alone cannot validate those additions. The completed texture tensor has SHA-256 `233bd8519affd928526631023d492a7626e268db1dd424daff3c916753f353cc`.

| Stage | Worker seconds |
| --- | ---: |
| Image encoding | 70.430 |
| Structure sampling and decoding | 3,721.599 |
| Coarse shape and cascade | 790.911 |
| Fine shape sampling | 4,287.358 |
| Surface decoding | 523.339 |
| Texture sampling | 11,756.842 |
| Material decoding | 466.267 |
| GLB export | 28.589 |

There were 3,269 occupied coarse cells, then 13,422 fine cells. The next subdivision counts were 53,442, 215,663, 864,161 and 3,458,720. The surface had 6,929,634 raw triangles. The exporter extracted 352,048 triangles from a 128 grid, reduced them to 20,000 and packed 133 UV charts. The 2,676,388-byte model contains two 1024 × 1024 maps. A second 8,000-triangle revision on a 64 grid with 512 px maps took 25.903 seconds. It reused the resident decoded geometry and materials. Treat that time as a rebake only.

Both GLBs have one connected component, Euler characteristic 2 and no reported topology flags. They have 10,002 and 4,002 welded vertices, respectively. The audit does not establish freedom from self-intersections or overlapping UVs.

Replaying the exporter with the committed program from `e605425` produced the identical SHA-256 `e29b801c486aef226eeaa5ed31b5bf37e27b15bbbdcc70efef88b0200111d6a7` in 31.056 seconds. The following commands compare it to the archived GPU views. Use a fresh output name on repetition.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
$views = .\scripts\Get-MeshDebugBinary.ps1 -Name qualify_views
$dir = ".scratch/native-worker-$case"
$glb = "$dir/replay-$([guid]::NewGuid().ToString('N')).glb"
& $mesh model assemble --surface "$dir/probes/decode-Surface" --appearance "$dir/probes/decode-Texture" --remesh 128 --triangles 20000 --texture 1024 --output $glb
& $views $mesh '..\teamy-docs\.scratch\trellis\turbo-hybrid-02\run-04' $glb
```

| Native CPU vs archived Turbo Hybrid | Silhouette IoU | Mean absolute RGB error on shared pixels (0–255) |
| --- | ---: | ---: |
| Front | 0.9944805 | 22.387834 |
| Side | 0.9939828 | 13.875281 |
| Rear | 0.9955731 | 16.686163 |

The native result preserved the broad proportions of the caddy but changed the lid, colors and leaf emblem. Part of the front label appears smeared. High silhouette overlap does not establish texture parity. Use the isolated GPU reference when that particular output appearance is important.

To compare the two material sampling methods on the same decoded output, add `--occupancy "$dir/probes/decode-Cascade/occupancy-64.u8"` to the replay command and choose a new GLB path. The hash of that grid must match both decoder receipts. The alternative bake projects each texel onto the original triangles and interpolates occupied material voxels around the projected point. The original bake interpolates the three vertex values. The sparse lookup stores prefix counts and child masks for four subdivision levels. Empty neighborhoods use the nearest occupied cell in a radius-two box, then zero if none exists.

On this caddy, the sparse bake produced SHA-256 `a08c5814e292e1803bf0b84d5379668c512e38bd36a7f62736283b8a7a5f9af9` with 20,000 triangles, two embedded maps and no audit flags. The three silhouette scores stayed unchanged and the three color errors became 22.380358, 13.866653 and 16.666602. Both views showed the smeared emblem. This small change leaves the default generation path unchanged.

The isolated CPU interpolation probe loads the pinned sampler with 13 synthetic cells and no model. The checked-in table holds only 26 queries and 130 synthetic material values. The Rust tests compare the five channels per query within 0.000002, including missing neighbors and the fallback search. To verify the table again, use the running rootless connection.

```powershell
.\scripts\Test-Interpolation.ps1 -ReferenceMachine $connection
```

To check the first Turbo step for each sparse stage and the full-resolution decoder outputs, use the same case ID and the rootless connection selected earlier. Only inputs matching [the synthetic caddy manifest](../reference/caddy.json) can be mounted. A different backend or a changed occupancy decision can legitimately produce another digest. Investigate such differences before accepting new baseline values.

```powershell
.\scripts\Test-CaddyFlows.ps1 -WorkerRun $case -ReferenceMachine $connection
.\scripts\Test-Structure.ps1 -Run $case -CaddyRun $case -ReferenceMachine $connection
$decoders = [guid]::NewGuid().ToString('N')
.\scripts\Test-CaddyDecoders.ps1 -WorkerRun $case -Run $decoders -ReferenceMachine $connection
```

With the final native caddy latent as input, the independent CPU structure decoder agreed on all 32,768 occupancy decisions. Comparing all 262,144 logits gave RMSE 8.446e-5 and peak absolute error 5.341e-4. The isolated cascade reproduced the complete 262,144-byte fine grid, including all 13,422 occupied cells, in 212.2 seconds.

The full decoder check runs the coarse cascade and the detailed shape and material pair separately. Use `-Groups cascade` or `-Groups detail` to rerun just one group. The reference receives individual read-only input files, with hashes checked on the host and in the container. It loads no GPU device. The report records all file-level differences before applying the same thresholds as the small fixture.

### Detailed decoder discrepancy

The strict full-resolution comparison **failed** on identical caddy inputs. The isolated CPU pass took 1,438.8 seconds. The first three subdivision masks matched. At the fourth level, parent row 733,511 had mask 247 in the reference and 119 in Rust. That changes only child 7. Keeping the original zero threshold, the reference generated 3,458,721 vertices and 6,929,640 triangles. Rust generated 3,458,720 vertices and 6,929,634 triangles.

The diagnostic below verifies the inputs, condition, weights and output digests. It follows each child’s path from a common root cell to match rows even after an insertion. It counts a pair of triangles as equal only when its mapped indices, winding and diagonal match. An otherwise valid command returns a diagnostic even when `passed` is false. The script enforces a failing exit code for a failed strict comparison.

```powershell
$pair = ".scratch/native-worker-$case/probes"
$packet = ".scratch/caddy-decoders-$decoders/detail/reference.bin"
& $mesh --output-format json model compare --surface "$pair/decode-Surface" --appearance "$pair/decode-Texture" --reference $packet
.\scripts\Test-CaddyDecoders.ps1 -WorkerRun $case -Run $decoders -CheckOnly
```

The measurement covered all 3,458,720 shared cells and found 3,464,790 matching oriented triangle pairs. The small 44-cell fixture continued to pass with all 879 pairs and every subdivision bit identical.

| Shared quantities | Values | RMSE | Peak | Above limit |
| --- | ---: | ---: | ---: | ---: |
| Position components | 10,376,160 | 4.724e-8 | 0.00012395 | 6 above 0.00002 |
| Material channels | 20,752,320 | 1.092e-7 | 0.00012317 | 0 above 0.003 |

## Comparing complete sampling schedules

Run the following sequence to check error accumulation beyond the first Euler step. It uses the native worker outputs saved with `-KeepProbeOutputs`. The first command requests one structure step. The second rechecks that packet, reloads its exact float32 result, completes the structure schedule and then checks all three sparse schedules. Use one running rootless connection and allow several hours.

```powershell
$schedule = [guid]::NewGuid().ToString('N')
$check = @{WorkerRun=$case;Run=$schedule;ReferenceMachine=$connection}
.\scripts\Test-CaddySchedule.ps1 @check -Stages structure -Through 1
.\scripts\Test-CaddySchedule.ps1 @check -Resume
```

After an interruption, repeat the last command with the same IDs. The reference keeps one network in the container for each stage. It starts each stage from freshly seeded noise and uses its own previous prediction within that stage. It receives the same caddy conditioning, masks and shape context as the corresponding native network. This isolates numerical drift within each network. It does not measure an independent end-to-end Python generation.

The [pinned Euler implementation](https://github.com/Comfy-Org/ComfyUI/blob/03d670becbc2b198c19a150d436eeea2b853e2a0/comfy/k_diffusion/sampling.py#L169-L190) has no per-step history beyond the sample and sigma pair when churn is zero. The probe saves an output after each interval. A packet links to its predecessor by SHA-256 and records its conditioning, mask, shape, seed, weights, actual sigmas, guidance and PyTorch version. The host rejects a damaged or noncontiguous chain. The container verifies its restart input again. The format test uses synthetic byte arrays to exercise truncation, corruption, out-of-order records and restart.

A per-step report under `.scratch/caddy-schedule-<run>/<stage>` records the sample digest and errors against its matched native result. The check requires identical float32 sigma pairs and guidance. Both full and active-channel RMSE must be at most 0.00002 and the maximum absolute error at most 0.0005. Failed numerical comparisons remain in the report and fail the command. Each reference packet stays local.

### CPU trajectory measurements

The 12-step Turbo structure check used the same seed 42 and DINOv3 features as the native caddy job. The isolated PyTorch 2.11 CPU run restarted after the first saved step. All 12 comparisons passed, including all nine guided steps. Across 1,572,864 float32 values, the largest per-step RMSE was 1.203e-6, active-channel RMSE was 2.4045e-6 and maximum absolute error was 0.00011799. The independent sampler took 75.86 minutes summed over these steps on the restricted CPU thread. These measurements exclude loading parameters and comparing the results.

All four 512 shape comparisons passed on the same job. Across 418,432 values the largest per-step RMSE was 8.455e-7 and maximum absolute error was 0.00001663. The four reference steps took 9.96 minutes combined.

### Locating trajectory differences

The offline Rust command `model compare-flow` and `sdk::FlowComparison::measure` read an entire controlled stage or a requested prefix. Pass the directory with the original numbered `.bin` packets and the native directory with paired `.json` and `.f32` files. The command verifies the pinned Turbo recipe, dtype, conditioning, weights, stage, device, masks, digests, every sigma and guidance value, and the predecessor chain of the reference. Sparse stages require the original occupancy file to map a row back to XYZ. The dense stage uses an implicit 16³ grid. For the second example, set `$flows` to the saved standalone CUDA flow ID from the next section. No model or container is needed to inspect a completed trajectory.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
$probes = ".scratch/native-worker-$case/probes"
$ref = ".scratch/caddy-schedule-$schedule/shape1024"
$mask = "$probes/decode-Cascade/occupancy-64.u8"
& $mesh --output-format json model compare-flow --reference $ref --native "$probes/flow-Shape1024" --occupancy $mask
& $mesh --output-format json model compare-flow --reference $ref --native ".scratch/cuda-flow-$flows/shape1024" --occupancy $mask --through 3
```

The exit code reports whether the comparison could be made. Require both `complete` and `passed` for acceptance. `--through 3` inspects the first three steps and returns `complete: false` for a four-step network. Each row includes the reference duration, error statistics, count of components and distinct cells over 0.0005, first and last such cells in mask order and both values at the absolute peak. Coordinates, channels and tokens are zero based.

### Fine shape results

All four 1024-shape reference packets were retained across restarts. They total 100.90 minutes of isolated CPU sampling, 429,504 float32 values per step. Each native device passed the first three steps. Both **failed** the fourth step's original 0.0005 absolute limit. The schedule matched and both fourth-step RMS differences remained below 0.00002.

| Comparison at step 4 | RMS difference | Maximum difference | Components over 0.0005 |
| --- | ---: | ---: | ---: |
| Native CPU vs isolated CPU | 6.707e-6 | 0.001014650 | 11 |
| Native CUDA vs isolated CPU | 9.937e-6 | 0.001592338 | 34 |
| Native CUDA vs native CPU | 4.970e-6 | 0.000577688 | 2 |

The Rust and PowerShell readers agreed on every digest, numerical verdict and measured peak across these 40 step comparisons, including both failures. The CPU outliers involved two cells, (13, 42, 27) and (13, 42, 28). CUDA outliers spanned five consecutive cells from (13, 42, 26) to (13, 42, 30). The peak in all three comparisons was channel 8, token 1513 at (13, 42, 28). The isolated CPU value was −0.98001838, native CPU −0.98103303 and native CUDA −0.98161072. No tolerance was changed.

### Texture trajectory results

The last twelve float32 packets completed on 2026-12-29 UTC. The isolated CPU sampler took 320.06 minutes summed across the twelve steps, excluding restarts, loading and comparison. This stage uses the same native shape context on both sides. The job seed is 42 and the texture schedule seed is 43. Each device comparison covers 5,154,048 values.

| Native vs isolated CPU | Passing steps | Largest active RMSE | Largest absolute difference | Identical values |
| --- | ---: | ---: | ---: | ---: |
| CPU | 12/12 | 4.27468e-6 | 0.000404179 | 713,577 |
| CUDA | 12/12 | 5.13690e-6 | 0.000399709 | 440,642 |

Both peaks occurred on step 12, channel 6 at token 5699 in cell (28, 10, 33). Across all four float32 schedules the result is **31 of 32 passing steps per device**. The fourth fine shape step still fails on both. The later BF16 comparison against the isolated GPU pipeline uses a different precision, conditioning and reference.

```powershell
$ref = ".scratch/caddy-schedule-$schedule/texture"
& $mesh --output-format json model compare-flow --reference $ref --native "$probes/flow-Texture" --occupancy $mask
& $mesh --output-format json model compare-flow --reference $ref --native ".scratch/cuda-flow-$flows/texture" --occupancy $mask
.\scripts\Test-CudaFlow.ps1 -CheckOnly -WorkerRun $case -Run $flows -Stages texture -Through 0 -ReferenceRun $schedule
```

## Native CUDA comparisons

Use the native worker build with the cu128 LibTorch distribution and local CUDA headers. Use a dedicated shell. The tests use the synthetic tea caddy and the isolated CPU packets from the preceding procedures. They verify the source, weights, settings and reference identities. Set `$case` to the retained native CPU worker run, `$tokens` to a conditioning comparison, `$grid` to the matching caddy structure comparison, `$detail` to the caddy decoder comparison and `$schedule` to the caddy schedule run. The commands never start a VM.

```powershell
$dense = [guid]::NewGuid().ToString('N')
$flows = [guid]::NewGuid().ToString('N')
$decode = [guid]::NewGuid().ToString('N')
$control = [guid]::NewGuid().ToString('N')
$inputs = @{WorkerRun=$case;ConditioningRun=$tokens;StructureRun=$grid}
.\scripts\Test-CudaDense.ps1 @inputs -Run $control -Cpu
.\scripts\Test-CudaDense.ps1 @inputs -Run $dense
.\scripts\Test-CudaFlow.ps1 -WorkerRun $case -Run $flows -Stages structure -Through 1 -ReferenceRun $schedule
.\scripts\Test-CudaFlow.ps1 -WorkerRun $case -Run $flows -Resume -Stages structure,shape512,shape1024,texture -Through 0
$packet = Join-Path $PWD ".scratch/caddy-decoders-$detail/detail/reference.bin"
.\scripts\Test-CudaDecoders.ps1 -WorkerRun $case -Reference $packet -Run $decode
```

The conditioning test compares 512 and 1024 features at the original thresholds. Structure decoding compares all 262,144 logits from the same caddy sample and requires the exact pooled grid. Flow comparison checks every requested float32 checkpoint against the native CPU trajectory. Add `-ReferenceRun $schedule` to compare all selected steps with completed independent CPU packets. For sparse decoders the exact grid, subdivision decisions, triangle order and numerical limits still apply. Each script accepts `-CheckOnly` to inspect saved results without loading a model. A numerical discrepancy fails the script and leaves the comparison available.

For the worker test use `Test-NativeWorker.ps1 -Backend native-cuda -Mode Resume` to cancel and restart, or `-Mode Complete -KeepProbeOutputs` for a full prediction and export-only revision. Give each run a fresh `-Run` value. The GUI test uses a private headless window. No test unloads another application to make room.

### Measured CUDA passes

These measurements used the debug native worker at `0289f8c`, LibTorch 2.11.0+cu128, a single RTX 4090 and the synthetic Turbo caddy at seed 42. The first hardware checks used the full Turbo Hybrid admission budget of 20,294 MiB. A pass started with a clean PyTorch allocator and checked for zero allocated and reserved bytes after clearing its own cache. The cold DINOv3 and dense structure commands were independent of the worker. The four flow commands each ran one step, then restarted from the saved checkpoint. Their two process durations include parameter verification. The decoder commands used the original CPU flow latents. A complete worker has different upstream inputs, cache behavior and timing.

| Command | Process seconds | Peak reserved MiB | Minimum sampled uncommitted MiB |
| --- | ---: | ---: | ---: |
| DINOv3 at 512 and 1024 | 8.57 | 1,610 | 19,774 |
| Structure flow | 24.56 + 37.62 | 2,890 | 17,782 |
| Dense structure decode | 5.46 | 580 | 20,812 |
| 512 shape flow | 12.57 + 15.60 | 2,900 | 17,749 |
| Cascade | 9.50 | 1,572 | 19,812 |
| 1024 shape flow | 25.75 + 54.32 | 3,690 | 16,965 |
| Surface decode | 44.11 | 3,124 | 18,260 |
| Texture flow | 26.00 + 139.57 | 3,700 | 16,447 |
| Material decode | 39.81 | 3,126 | 18,258 |

The memory columns report different quantities. The allocator peak is private to the CUDA process. Uncommitted memory is a board-wide sampled minimum after deducting pending reservations at each reading. The process durations come from the enclosing test script. Standalone passes include fresh CUDA initialization and do not measure warm generation.

DINOv3 matched the isolated CPU comparisons on both grids. The 512 features had RMSE 2.001e-6 and maximum difference 0.00005674. The 1024 features had RMSE 2.490e-6 and maximum difference 0.00019169. The structure decoder matched every mask byte with logit RMSE 0.00008063 and maximum difference 0.00042725.

| CUDA vs native CPU | Passed steps | Largest active-channel RMSE | Largest absolute difference |
| --- | ---: | ---: | ---: |
| Structure | 12/12 | 1.962e-6 | 0.00008798 |
| 512 shape | 4/4 | 2.312e-6 | 0.00006408 |
| 1024 shape | 3/4 | 4.971e-6 | 0.00057769 |
| Texture | 12/12 | 2.261e-6 | 0.00020850 |

The full comparison **failed** at 1024 shape step four. Two of 429,504 values exceeded 0.0005. The maximum occurred at channel 8, token 1513, both zero-based. The scripts retain that failure. All 16 structure and coarse shape comparisons also passed directly against the isolated CPU PyTorch packets, with maximum differences 0.00019631 and 0.00006539.

The 44-cell fixture matched all 1,919 output cells and 1,758 triangles in index order. The full caddy cascade matched every byte in the 64³ grid. The detailed CUDA pair reproduced the CPU guide exactly, including the mismatch at level 3, row 733511, child 7 against the isolated CPU packet. Of the 3,458,720 shared vertices, six position components exceeded 0.00002. The largest material difference was 0.00012327. All 20,752,320 matched material values stayed in tolerance. The geometry check **failed** and 3,464,782 oriented triangle pairs matched.

### Native CUDA worker

The headless Resume check cancelled after the first saved structure step. A second worker verified its digest and entered step two at block 1 of the 570 remaining blocks. Cancelling again left the checkpoint intact and produced no result. The two jobs made progress in separate worker generations.

A complete cold native CUDA job finished in 436.744 seconds including queue overhead (436.638 worker seconds). This run included CPU image encoding, CPU structure decoding and a CPU GLB export. Each CUDA pass had its own process. All 32 Turbo checkpoints were retained with their inputs. The 64³ mask matched the native CPU mask exactly. The 2,676,416-byte result had 20,000 triangles, 10,002 welded vertices, one component, Euler characteristic 2, two 1024 × 1024 maps and no topology flags.

| Stage | Worker seconds | Private peak reserved MiB | Minimum sampled uncommitted MiB |
| --- | ---: | ---: | ---: |
| CPU image encoding | 60.560 | — | — |
| Structure flow | 37.507 | 2,880 | 18,506 |
| CPU structure decode | 13.436 | — | — |
| 512 shape flow | 16.331 | 2,900 | 18,486 |
| Cascade | 7.496 | 1,578 | 19,808 |
| 1024 shape flow | 54.303 | 3,704 | 17,682 |
| Surface decode | 45.997 | 3,138 | 18,206 |
| Texture flow | 138.056 | 3,684 | 17,702 |
| Material decode | 31.681 | 3,132 | 18,254 |
| CPU GLB export | 31.153 | — | — |

Across 504 external board readings through worker shutdown, the lowest free reading was 17,682 MiB and the highest used reading was 6,461 MiB. The studio reopened the result and displayed its topology and intermediate grids. The second job reused the decoded geometry and materials, reported no GPU stages and finished the 8,000-triangle revision in 28.356 seconds. The worker released its cache on idle and acknowledged shutdown.

The complete CUDA job produced SHA-256 `e467aef2538d3fa61cb52ece069a28d287b5f80ef137c72a43d2b13221a09ea0`. An independent replay from the saved decoder directories regenerated the identical GLB in 30.550 seconds. Against the archived Turbo Hybrid views, front, side and rear silhouettes had IoU 0.9944805, 0.9939828 and 0.9955731, respectively. Mean absolute RGB errors were 22.387834, 13.875292 and 16.686141 on a 0–255 scale. As on CPU, the right side of the leaf emblem appears smeared.

### Native repeat with enforced allocator ceilings

A second full native CUDA run used the [per-stage caps](native.md) in `9bdee16`. Three cold readings each showed 21,798 MiB free before admission. The cap for the largest pass was 5,120 MiB, giving the complete job an 8,862 MiB cold estimate before any pending work. This run did not emulate contention or a 10 GiB desktop load. The two runs used the same input, seed, float32 graph, CPU conditioning and dense decoding. The second job took 417.975 seconds (417.893 worker seconds). All 472 external board readings through shutdown left at least 17,688 MiB free. Maximum sampled board use was 6,455 MiB.

| GPU stage | Actual reserved MiB | Enforced cap MiB |
| --- | ---: | ---: |
| Structure flow | 2,888 | 4,096 |
| 512 shape flow | 2,828 | 4,096 |
| Cascade | 1,572 | 2,304 |
| 1024 shape flow | 3,692 | 5,120 |
| Surface decode | 3,138 | 4,352 |
| Texture flow | 3,698 | 5,120 |
| Material decode | 3,126 | 4,352 |

All 32 terminal step files, both conditioning tensors, both grids, subdivision flags, triangle indices, vertices, materials and the 20,000-triangle GLB matched the first native CUDA job byte for byte. `model compare` matched 3,458,722 cells and all 3,464,822 oriented triangle pairs. It measured zero position and material error. Reusing the decoded result for 8,000 triangles took 29.055 worker seconds and passed read-back and topology checks. The private owner released its cached result and retired.

Standalone capped checks also passed for DINOv3 (1,614 MiB under 2,304 MiB), dense decode (580 MiB under 1,024 MiB) and all three sparse fixture decoders. The later nine-stage test recorded a slightly larger DINOv3 value without changing the rounded cap. These checks establish repeatability for this configuration and fixture. New sources may exceed a cap and stop with a capacity error.

### Nine-stage native CUDA worker

The headless studio used `native-cuda-full` from `ff40df8` with the original synthetic caddy, Turbo seed 42 and the Iterate preset. Use separate IDs in a dedicated shell. The first run deliberately cancels and restarts the worker. The second generates a GLB and requests a smaller export from the same worker.

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-full -Mode Resume -Run nineResume
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-full -Mode Complete -Run nineFull -KeepProbeOutputs
```

The cancellation test retained the first complete CUDA structure step. The second worker had a different generation ID. It resumed at step 2 of 12 with 570 blocks remaining, acknowledged another cancellation and produced no GLB. The full test used separate private state. Before startup, three board checks reported 21,541, 21,537 and 21,537 MiB free. No pending allocations were reported. Each stage individually rechecked the common guard.

| GPU stage | Measured seconds | Reserved MiB | Allocator cap MiB | Lowest sampled uncommitted MiB |
| --- | ---: | ---: | ---: | ---: |
| DINOv3 | 7.387 | 1,618 | 2,304 | 19,517 |
| Structure flow | 38.540 | 2,872 | 4,096 | 18,254 |
| Dense decode | 5.162 | 580 | 1,024 | 20,576 |
| 512 shape flow | 16.890 | 2,906 | 4,096 | 18,233 |
| Cascade | 7.936 | 1,572 | 2,304 | 19,578 |
| 1024 shape flow | 55.348 | 3,686 | 5,120 | 17,375 |
| Surface decode | 36.437 | 3,138 | 4,352 | 17,992 |
| Texture flow | 140.594 | 3,680 | 5,120 | 17,356 |
| Material decode | 35.392 | 3,134 | 4,352 | 18,012 |

The nine device passes recorded 172 board samples. Peak observations for DINOv3, 512 shape and material decoding increased slightly, leaving their rounded caps unchanged. CPU export took 41.662 seconds. The complete job took 385.626 seconds, including 385.537 seconds of worker time. These single development runs include file verification and process overhead and do not establish a stable speedup. The 8,000-triangle revision with 512-pixel maps took 30.157 seconds and reused the decoded pair without another GPU pass. Idle release and worker retirement both passed.

The generated 2,669,436-byte GLB has SHA-256 `28a6af501ee9dc6368228f7630ccb04b2cd70bf27916259d060eedf318f1a08e`. It contained 20,000 triangles, 10,002 welded vertices, one connected component, Euler characteristic 2, no topology flags and two 1024-pixel maps. An independent Rust export from the retained pair took 35.869 seconds and produced exactly the same bytes. Against the archived Turbo Hybrid prediction, front, side and rear silhouette IoU were 0.9944805, 0.9939828 and 0.9955731. The corresponding RGB errors were 22.404365, 13.910921 and 16.682533 on the 0–255 scale. The front emblem still smears along its right edge.

Relative to the seven-pass worker, both occupancy grids matched exactly. Later decoder output differed. The final subdivision level had eight different bits. Among 3,458,715 common leaves, 62 of 10,376,145 position components exceeded 0.00002. All 20,752,290 material components met 0.003. The two meshes shared 3,464,764 oriented triangle pairs. The strict comparison failed.

### Teamy AI inspection handoff

The [private CLI test](contract.md#connecting-the-development-build-to-teamy-ai) used the nine-stage caddy output, a separate inspection worker and the local Teamy AI client. It resolved Mesh from its assigned Cargo target. Teamy AI reported one complete item and 2,669,436 of 2,669,436 bytes, 60,000 vertices, 20,000 triangles and an empty review list. The exported bytes reproduced the source GLB digest. The initial test took 881 ms of reported job time and the scripted verification took 848 ms. Both inspection owners shut down. This covers Mesh inspection and export. The aggregator did not submit a generation job in this test.

### CPU and CUDA worker outputs

Compare the complete caddy runs by passing both sets of decoder folders. Here `$case` is a retained CPU run and `$cuda` a retained native CUDA run. The command also works for two separate native predictions on the same backend if their root masks match.

```powershell
$a = ".scratch/native-worker-$cuda/probes"
$b = ".scratch/native-worker-$case/probes"
& $mesh --output-format json model compare --surface "$a/decode-Surface" --appearance "$a/decode-Texture" --peer-surface "$b/decode-Surface" --peer-appearance "$b/decode-Texture"
```

The two original runs had identical DINOv3 files and both occupancy grids matched. All 20 saved structure and shape tensors in the CUDA job were byte-identical to their standalone CUDA counterparts. The complete texture pass took its shape input from the CUDA trajectory. The standalone CUDA texture test used the CPU shape input. None of the 12 complete CUDA texture steps matched that standalone trajectory byte for byte.

The CPU and CUDA workers' terminal shape and texture inputs differed. At the final subdivision, ten child decisions differed, starting at CPU parent 136,768, child 7. CPU and CUDA had 3,458,720 and 3,458,722 vertices, respectively, of which 3,458,716 matched by cell. The aligned surfaces shared 3,464,746 oriented triangle pairs. Position RMSE was 1.9895e-7 with a peak of 0.00021285 and 68 components above 0.00002. Material RMSE was 5.1327e-6 with a peak of 0.00904986 and 13 components above 0.003. The comparison **failed**. This measurement includes upstream differences, so it does not isolate the decoder kernels.

The result names the second run as the reference. `matching_latents` is `both`, `shape-only`, `texture-only` or `neither` for the two terminal input digests. `outputs_match` applies the unchanged output checks. `passed` requires both matching inputs and matching outputs. Each error object's optional `peak_index` gives the reference row, native row and component at its first maximum, all zero-based. A comparison between native files has no recorded `torch_version`. With `--reference` the original packet version is reported and identical inputs remain mandatory.

### Guard and progress checks

The no-load admission matrix reported the expected allocator ceilings for the nine native stages and the complete pipeline. At 21,798 MiB free, all ten queries were eligible. A temporary reservation of 24,564 MiB in a dedicated test profile then made all ten refuse. The Setup capture reported 33,426 MiB required and 11,628 MiB short. DINOv3, dense structure and all three sparse decoder commands refused device startup under that reservation. Unsupported precision modes and stock weights were also refused. The test removed its own pending reservation and the private worker acknowledged shutdown with no model load.

A repeat of the saved CUDA result showed 56 progress samples while the Rust exporter indexed all 6,929,644 source faces. The final count and the output GLB digest matched the original receipts. The GUI now keeps the counter visible and omits the secondary speed text when it cannot fit on a narrow row. Weight verification uses measured byte throughput, decoder phases with uneven operations suppress their ETA and streamed final cells advance only after the corresponding computation finishes.

## Isolated GPU worker

The reference test is opt-in. Run it separately from CPU inference on a quiet host with the already running rootless connection and sufficient memory. It first checks the shared reservation and current free memory. The worker takes a fresh lease and makes its own checks before creating a GPU session. This test never stops another owner. With `-Runs 4` the same worker must produce one cold and three warm Turbo Hybrid runs with the pinned seed 42, remesh 128, 20,000 triangles and 1024 px maps.

```powershell
$gpu = [guid]::NewGuid().ToString('N')
.\scripts\Test-ReferenceWorker.ps1 -ReferenceMachine $connection -Run $gpu -Runs 4
.\scripts\Test-ReferenceWorker.ps1 -CheckOnly -Run $gpu -Runs 4
```

Look under `.scratch/reference-worker-<run>` for the admission snapshot, job reports and verified GLBs. The test checks owner reuse, timestamps, digests, embedded maps, allocator measurements and final shutdown. A topology warning is reported for review. The generator wall clock and the enclosing job clock have different boundaries. Inspect both before comparing timings. The allocator records are per-process and do not describe total device usage.

### Observed reference runs

The pinned offline container generated four Turbo Hybrid caddies in a single Mesh session with one model load. All four outputs had 20,000 triangles, one connected component, both embedded maps and zero topology flags. Rechecking the 12 rendered views against the archived Turbo Hybrid run gave silhouette IoU of 0.9993526 to 0.9997733 and RGB mean absolute error of 0.785812 to 1.095450 on the same scale. File hashes varied between runs.

| Run | Worker seconds | Whole job seconds | Sum of timed generation stages in seconds | Peak PyTorch reserve in MiB |
| --- | ---: | ---: | ---: | ---: |
| Cold | 180.619 | 184.597 | 31.24545 | 16,140 |
| Warm 1 | 26.073 | 26.549 | 25.13214 | 16,552 |
| Warm 2 | 26.339 | 26.851 | 25.40519 | 16,552 |
| Warm 3 | 25.442 | 25.976 | 24.53869 | 16,552 |
| Warm median | 26.073 | 26.549 | 25.13214 | 16,552 |

The cold worker clock includes reference imports, file verification and model loading. Stage times omit setup and gaps between operations. The host admitted the test after three stable readings of 20,309 MiB free against 20,294 MiB required, including the 2,048 MiB reserve. Over 196 board samples from partway through setup until release, the highest total usage was 20,893 MiB and the lowest free reading was 3,250 MiB. Polling can miss short transients. These board readings include other processes. No application was stopped to make room.

The first harness treated the idle status text as a shutdown error after writing all four results. The generation's final record confirmed retirement. A separate check found zero running containers and 20,308 MiB free. Replaying the saved jobs with `-CheckOnly` verified the owner, settings, hashes, GLBs and allocator receipts without loading a model. The SDK now checks a matching retirement record and released owner lock on an active stop request.

The [historical GPU comparison](../../teamy-docs/src/trellis-2.md) recorded 24.96 seconds for warm Turbo Hybrid and 37.22 seconds for stock, with a board peak of 18,245 MiB. This reference session exercised Turbo Hybrid only. It used the isolated Python GPU implementation. The native runs use a different precision policy, export path and residency strategy.

## Isolating differences from the production reference

`model trace` runs the existing pinned rootless image once under the ordinary Turbo Hybrid lease, pulls the two DINOv3 outputs, four terminal latents and two occupancy grids out through stdio, and audits the resulting GLB. Only the exact transparent tea caddy PNG and the original preset are accepted. The trace helper is inactive on a normal worker. It transfers completed tensors to CPU before widening them to float32 for storage, leaves the inference graph's precision choices intact and uses no writable host mounts. The transfer changes timing. Exclude this run from performance comparisons.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
.\scripts\Test-CaddyTrace.ps1 -Run capture01 -ReferenceMachine $machine
.\scripts\Test-CaddyTrace.ps1 -Run capture01 -CheckOnly
$ref = '.scratch/caddy-trace-capture01/capture'
$probes = ".scratch/native-worker-$case/probes"
& $mesh --output-format json model compare-trace --reference $ref --probes $probes
& $mesh --output-format json model compare-trace --reference $ref --occupancy "$probes/occupancy-32.u8"
```

A capture is complete only after the final `trace.json` manifest appears. It records the image ID, weights manifest digest, recipe, measured GPU stages, GLB digest and the original shape, transfer size, dtype, runtime version and digest of each tensor. The SDK offers `Client::trace_caddy`, `TraceComparison::measure`, `TraceStepComparison::measure` and `TraceStepComparison::grid`. The compare commands operate on saved local files. A full comparison verifies each terminal checkpoint against its own conditioning, grid and shape inputs. Use `--checkpoint step-NN.json` in place of `--probes` to require the exact captured inputs for a single stage. A production trace is an observation. It does not replace the controlled numerical tolerances above.

The first instrumented prediction used the original Turbo Hybrid preset at seed 42. The result had 20,000 triangles, two embedded 1024 × 1024 maps, one connected component and no topology flags. Its private peak reserve was 16,140 MiB. Relative to the archived reference, front, side and rear IoU were 0.9994336, 0.9995791 and 0.9996114. Mean absolute RGB errors were 1.081498, 0.818738 and 0.809995 on the 0–255 scale.

The seven-pass native CUDA worker used the CPU image encoder and dense structure decoder. The following table compares that worker with the production capture.

| Terminal output | Compared values | RMS difference vs native CUDA | Peak difference | Cosine similarity |
| --- | ---: | ---: | ---: | ---: |
| DINOv3 512 | 1,053,696 | 0.000001986 | 0.00005245 | > 0.99999999 |
| DINOv3 1024 | 4,199,424 | 0.000002454 | 0.00019789 | > 0.99999999 |
| Structure, first 8 channels | 32,768 | 0.035217 | 1.46696 | 0.997250 |
| Structure, 24 padding channels | 98,304 | 0.00002538 | 0.00011730 | > 0.99999999 |
| 512 shape | 104,608 | 0.381610 | 3.10670 | 0.913205 |
| 1024 shape | 423,712 | 0.469837 | 4.89319 | 0.852108 |
| Texture | 423,712 | 0.544488 | 6.75119 | 0.839104 |

The first substantial difference appeared during structure sampling. At 32³ the isolated reference had 3,280 occupied cells, including all 3,269 native cells. The first different XYZ coordinate was (6, 12, 25). At 64³ they shared 13,241 cells out of a union of 13,650. The reference contained 13,469 and the native job contained 13,422. The first different coordinate was (10, 27, 7). Native CPU gave the same mask counts. The sparse comparisons align corresponding occupied cells in XYZ order independently for each channel. Different masks change noise assignment and conditioning downstream. These later comparisons cannot identify a specific kernel as the source of a discrepancy.

### Conditioning before and after rounding

Compare the DINOv3 outputs separately from sampling. Use the retained worker output and the CUDA encoder result from the earlier pass. No model is loaded. Each file must contain an entire 512 or 1024 input at float32 precision.

```powershell
foreach ($folder in $probes, ".scratch/cuda-dense-$dense/encode") {
    foreach ($side in 512,1024) {
        & $mesh --output-format json model compare-trace --reference $ref --conditioning "$folder/conditioning-$side.f32"
    }
}
```

The SDK method `TraceConditionComparison::measure` reports the raw comparison and a second comparison with each input rounded to bfloat16, ties to even, then widened. A different patch or prefix token has at least one changed component out of 1,024. The five prefix tokens comprise the class token and four register tokens. Float files and worker settings stay unchanged.

The rounding routine matched the CPU LibTorch 2.11 conversion for 326,400 inputs, including signed subnormals, midpoint ties and cases that overflow bfloat16. The comparison rejects nonfinite values and overflow. An identity control reported zero differences and a structure latent was rejected as a conditioning input.

| Native DINOv3 | Raw RMS difference | Raw peak | Different components after rounding | Changed prefix tokens | Changed patches | RMS after rounding | Peak after rounding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU 512 | 1.986e-6 | 5.245e-5 | 4,058 of 1,053,696 | 5 of 5 | 989 of 1,024 | 8.175e-5 | 0.0625 |
| CUDA 512 | 3.909e-7 | 9.060e-6 | 1,064 of 1,053,696 | 3 of 5 | 666 of 1,024 | 2.413e-5 | 0.0078125 |
| CPU 1024 | 2.454e-6 | 1.979e-4 | 17,824 of 4,199,424 | 4 of 5 | 3,991 of 4,096 | 6.353e-5 | 0.015625 |
| CUDA 1024 | 5.338e-7 | 2.003e-5 | 5,001 of 4,199,424 | 2 of 5 | 2,854 of 4,096 | 2.769e-5 | 0.015625 |

The native CUDA encoder was closer to the isolated reference at both sizes on this input. Most components round to the same value, yet at least one component still differs in many patches. Controlled sampler tests use the exact captured conditioning to isolate the sampler from those differences.

### Native decoding of the reference latents

The captured masks exceed both CUDA decoder input bounds. The guarded CUDA cascade refused 3,280 input cells before loading weights. Run the one-thread float32 CPU decoder explicitly to preserve the full input. The cascade measurement is separate. Both fine decoders use the original reference 64³ mask, so even a cascade mismatch cannot shift the rows.

```powershell
.\scripts\Test-CudaDecoders.ps1 -Cpu -TraceRun capture01 -Run controlled01
.\scripts\Test-CudaDecoders.ps1 -Cpu -TraceRun capture01 -Run controlled01 -CheckOnly
$decoded = '.scratch/cpu-decoders-controlled01'
& $mesh --output-format json model compare-trace --reference $ref --occupancy "$decoded/cascade/occupancy-64.u8"
& $mesh --output-format json model assemble --surface "$decoded/surface" --appearance "$decoded/texture" --triangles 20000 --texture 1024 --remesh 128 --output "$decoded/native.glb"
```

The native cascade on the reference coarse mask and shape latent matched all 262,144 mask bytes at 64³. All 13,469 occupied cells matched. The native surface pass produced 3,481,523 vertices and 6,974,226 triangles. The appearance pass produced one row per vertex using the same subdivision guide. The three one-thread CPU processes took 108.706, 487.243 and 449.05 seconds respectively.

Using these arrays, the Rust exporter reduced 355,708 extracted triangles to 20,000 in 143 charts. Its output had one component, Euler characteristic two, two embedded 1024² maps and no review flags. SHA-256 was `eba0535968572cb145118be63e4f0b6cb935f9f7b995c68e6219964266077136`. Front, side and rear silhouettes compared with the archived Turbo Hybrid prediction had IoU 0.9969079, 0.9968263 and 0.9966161. Mean absolute RGB differences were 3.163993, 3.039532 and 2.666558 on a 0–255 scale. The leaf and circular badge remained distinct in the native preview. This experiment starts with the isolated model's latents. It isolates the downstream path and cannot establish end-to-end parity.

### Precision and controlled sampler inputs

To repeat the comparison, start with the same capture. Run the sampling commands in a private shell with the native executable available. Each step writes a float32 payload and a checked header. Add `-Resume` to an interrupted sampler or `-CheckOnly` to a completed sampler or grid run. The read-back path uses saved measurements and the standard executable. The high-resolution trace has 13,469 tokens and remains outside the 13,422-token GPU flow envelope.

```powershell
foreach ($p in 'f32','bf16') {
    .\scripts\Test-TraceFlow.ps1 -TraceRun capture01 -Run "control-$p" -Precision $p
}
foreach ($p in 'f32','bf16') {
    .\scripts\Test-TraceGrid.ps1 -TraceRun capture01 -Run "ref-$p" -Precision $p -Cuda
    foreach ($s in 'f32','bf16') {
        .\scripts\Test-TraceGrid.ps1 -TraceRun capture01 -Run "$s-$p" -FlowRun "control-$s" -Precision $p -Cuda
    }
}
```

The two structure samplers used the identical captured 512 conditioning. The two coarse-shape samplers also received the identical 3,280 occupied coordinates, so each received exactly the same noise layout. All four used Turbo, seed 42 and the original step count. The comparison covers the 32,768 active structure values and all 104,960 coarse-shape values. The GPU allocation limit remained 4,096 MiB, with TF32 disabled. Times include checkpoint verification, weight loading, process startup and output.

| Sampling stage | Precision | Seconds | Peak reserved MiB | RMS difference | Maximum difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Structure | f32 | 36.142 | 2,886 | 0.0352154 | 1.466940 |
| Structure | bf16 | 18.277 | 2,750 | 0.0056556 | 0.167560 |
| Coarse shape | f32 | 14.760 | 2,816 | 0.0140997 | 0.383328 |
| Coarse shape | bf16 | 12.177 | 2,710 | 0.0075208 | 0.109974 |

The six CUDA structure decoder controls used the same 1,024 MiB cap and original zero threshold. Peak reserved memory ranged from 290 to 580 MiB. All differences were missing reference cells. There were no extra occupied cells in these runs.

| Structure latent | Different cells, f32 decoder | Different cells, bf16 decoder |
| --- | ---: | ---: |
| Isolated reference | 0 | 0 |
| Native f32 | 11 | 12 |
| Native bf16 | 4 | 4 |

The larger change here came from the sampler precision and resulting sparse layout. Neither sampler matched the production reference exactly. Switching arithmetic remains an explicit, separate experiment. The worker still uses the qualified float32 path.

### Structure operator observations

Use a fresh capture ID and a dedicated PowerShell session. `$machine` must select the running, previously qualified rootless Podman connection. Run each command only after the appropriate activity, free space and admission checks. The fixture needs no model files or accelerator. The subsequent production trace uses the normal full reference budget. Each native comparison uses the original structure allocation limit.

```powershell
.\scripts\Test-OperatorFixture.ps1 -ReferenceMachine $machine -Run wire01
.\scripts\Test-CaddyTrace.ps1 -ReferenceMachine $machine -Run ops01 -Operators
.\scripts\Test-CaddyTrace.ps1 -Run ops01 -Operators -CheckOnly
foreach ($p in 'bf16','f32') {
    $params = @{TraceRun='ops01';Run="ops-$p-01";Precision=$p;Stages='structure';Operators=$true}
    .\scripts\Test-TraceFlow.ps1 @params
    .\scripts\Test-TraceFlow.ps1 @params -CheckOnly
    $file = ".scratch/trace-flow-ops-$p-01/structure.json"
    $rows = (Get-Content $file -Raw | ConvertFrom-Json -Depth 64).Receipt.operators.observations
    $rows | Where-Object step -eq 1 | ForEach-Object comparison |
        Format-Table name, equal_values, rmse, peak_absolute_error
}
```

The first observation format sends one extra 371,160-byte packet after the normal eight tensors. Each of the 90 rows contains the protocol version, ordinal, operator name tag, element count, original dtype, batch size, image slot and 1,024 spaced float32 values. The sample at index `i` comes from logical offset `floor(i × (elements − 1) / 1023)`. The endpoints are included. Short vectors repeat entries. The first step includes the inputs, clock, first block projections and attention, all 30 block outputs, final normalization and output velocity. Steps 2 through 12 include the input tokens, frequency features and velocity. Only the conditioned branch is recorded. Rust checks the complete recipe, array layout, finite values, row order, batch positions and conditioning before using CUDA, then checks the conditioning again before moving weights.

The isolated CPU fixture used 30 small, randomly initialized blocks with eight spatial tokens each. It recorded all 90 rows, selected the image in slot 1 of a two-item batch and slot 0 in a single-item batch, preserved every tested output exactly, and restored the original function after a deliberately incomplete capture. An earlier eight-part production trace continued to pass all four sampler and six grid checks. Requiring operator observations on that trace failed as expected.

These probes synchronize host and device work. Exclude their timings from performance comparisons. Equality of observed components alone cannot establish equality of a hidden tensor or a generated asset.

The full production capture subsequently recorded all 90 rows and the exact same eight terminal tensors as the first capture without operator hooks. The GLB digest differed. The operator packet contained bfloat16 observations widened on CPU, with the image in slot 1 of a two-branch batch on steps 1 through 9 and slot 0 of a single branch on steps 10 through 12. The maximum measured allocator reserve was 16,140 MiB. Each standalone native control reproduced the terminal RMS and peak differences in the earlier precision table.

On the first step, native bfloat16 matched the 1,024 sampled components of the conditioning, input tokens and first projection. The first observed mismatch involved four samples of one component in the 256-value timestep frequency vector. Their peak difference was 0.0000076294. The sampled clock and modulation matched, followed by one different component at the first attention input, 146 at the joint QKV projection and 586 at the output velocity. Unsampled values can differ earlier. The float32 control differed already at the rounded model inputs.

### Structure evaluation controls

These diagnostic passes hold the synthetic input, conditioning, Turbo checkpoint, seed 42, grid dimensions, model precision and sampler schedule fixed. Each row adds one change to the previous row. Use a new ID per run in a dedicated PowerShell process. Check the activity and device budget before starting each pass. The commands below assume the operator capture from the previous section.

```powershell
foreach ($control in 'cuda-clock','paired','full-attention') {
    $name = "ops-bf16-${control}01"
    $params = @{
        TraceRun = 'ops01'
        Run = $name
        Precision = 'bf16'
        Stages = 'structure'
        Operators = $true
        Evaluation = $control
    }
    .\scripts\Test-TraceFlow.ps1 @params
    .\scripts\Test-TraceFlow.ps1 @params -CheckOnly
    foreach ($decoder in 'bf16','f32') {
        $grid = "ops-$control-$decoder-grid01"
        .\scripts\Test-TraceGrid.ps1 -TraceRun ops01 -FlowRun $name -Run $grid -Precision $decoder -Cuda
    }
}
```

| Bfloat16 structure pass | Peak reserved MiB | First QKV samples different | First attention output samples different | Final RMS | Maximum difference | Different grid cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate branches and CPU timestep | 2,768 | 146 | 312 | 0.005656 | 0.167560 | 4 |
| CUDA timestep | 2,762 | 146 | 312 | 0.006037 | 0.170793 | 4 |
| Paired branches | 2,956 | 0 | 243 | 0.006067 | 0.185359 | 6 |
| All queries together | 2,920 | 0 | 243 | 0.006067 | 0.185359 | 6 |

Each sampled comparison used 1,024 components. The RMS and maximum cover all 32,768 active terminal components. The CUDA time features agreed with the reference at every sample on all 12 steps. Pairing reduced the first observed projection error. Both changes increased the final RMS on this input. With paired branches, 3,276 cells matched the reference, four were absent and two additional cells appeared. Float32 and bfloat16 decoding gave the same counts. The full-query pass selected LibTorch's efficient attention backend on Windows for both measured calls. Every saved step was byte-identical to the paired pass with 128-query chunks. Its grid entry follows from this identity. No worker setting changed.

The controls use format 3. Each descriptor records its evaluation mode. A worker rejects a diagnostic trajectory. The CLI refuses experimental settings without an explicit CUDA operator comparison, a matching reference, bfloat16 precision and the complete pinned synthetic schedule. The highest allocator observation across these controls increased the recorded structure peak from 2,890 to 2,956 MiB. Its enforced limit remained 4,096 MiB and cold admission remained 7,838 MiB before pending reservations.

### Complete activation and attention checks

The second observation format adds 129 exact byte values stored as float32 words per row. They represent a SHA-256 digest of the full image-branch activation in its original dtype, a backend tag and three SHA-256 digests of the image-branch query, key and value at the PyTorch attention call. The tag is zero and the operand fields are zero when the call was not observed. Recording happens inside the reference backend context. The transfer contains 417,600 bytes for 90 rows of 1,160 columns. Mesh also accepts the original 90 by 1,031 format. Its comparisons omit whole-tensor results. Both formats validate the exact width, branch positions, numeric fields, operation order and digests of the packet and captured input.

The CPU-only fixture exercised both the default small attention implementation and a second run through PyTorch SDPA. The diagnostic reproduced the original outputs in each case. It verified the positive conditioning digest, checked for both attention input records and restored the original function and hooks after success and incomplete collection.

In a fresh reference capture the ninth packet grew to the expected 417,600 bytes. The eight terminal tensors and all 90 sets of 1,024 original sample values, labels, branch positions and types matched the earlier instrumented reference exactly. The reference generated a 20,000-triangle GLB with two embedded maps and no review flags. Peak allocator reserve was 16,140 MiB. Exclude the diagnostic's 190.484 seconds from performance comparisons.

```powershell
.\scripts\Test-CaddyTrace.ps1 -ReferenceMachine $machine -Run hash01 -Operators
$params = @{
    TraceRun = 'hash01'
    Run = 'ops-bf16-full-attention-hash01'
    Precision = 'bf16'
    Stages = 'structure'
    Operators = $true
    Evaluation = 'full-attention'
}
.\scripts\Test-TraceFlow.ps1 @params
.\scripts\Test-TraceFlow.ps1 @params -CheckOnly
$receipt = Get-Content ".scratch/trace-flow-$($params.Run)/structure.json" -Raw | ConvertFrom-Json -Depth 52
$ops = $receipt.Receipt.operators
$ops.observations | Where-Object reference_attention_backend |
    Select-Object reference_attention_backend, attention_backend, attention_inputs_equal, activation_equal
```

For the first guided step the paired full-query native control reproduced the first 11 observed image activations byte for byte, from the condition through the normalized keys. The three inputs to self-attention also matched byte for byte in head-major logical order, including the rotated queries and keys. Linux PyTorch used Flash Attention and Windows LibTorch selected efficient attention. The first observed divergence was the self-attention output. Its digest differed and 243 of 1,024 samples differed. At cross-attention, the key and value digests matched while the query digest already differed. This isolates a difference in the self-attention operation on identical inputs. It does not determine the cause of every later divergence or the entire material error.

An independent repeat queried the installed LibTorch 2.11.0+cu128 binary during the guarded run. Its `flash_available` value was false and `flash_enabled` was true. All 12 checkpoints matched the prior full-query controls byte for byte. All 90 measured rows matched the earlier full-digest run. This availability result describes this particular Windows build.

### Online attention on the verified self-attention inputs

The optional `--attention-study` flag requires a bfloat16 full-query diagnostic with a complete Flash Attention capture. It first verifies exact query, key and value digests. On that image branch, Rust traverses all keys in blocks of 32, 64 or 128 rows in either direction. It rescales the previous numerator and denominator at each maximum update, computes scores and sums in float32 and uses bfloat16 for the value product inputs. The normal attention output continues through the model. No candidate replaces a prediction.

```powershell
$params = @{
    TraceRun = 'hash01'
    Run = 'ops-bf16-trial01'
    Stages = 'structure'
    Precision = 'bf16'
    Evaluation = 'full-attention'
    Operators = $true
    AttentionStudy = $true
}
.\scripts\Test-TraceFlow.ps1 @params
.\scripts\Test-TraceFlow.ps1 @params -CheckOnly
$r = Get-Content ".scratch/trace-flow-$($params.Run)/structure.json" -Raw | ConvertFrom-Json -Depth 52
$r.Receipt.operators.observations[11].attention_trials | Format-List
```

| Key rows per block | Equal samples in ascending order | Equal samples in descending order |
| ---: | ---: | ---: |
| 32 | 783 | 1,024 |
| 64 | 780 | 965 |
| 128 | 782 | 945 |

The original efficient attention output matched 781 samples. Descending blocks of 32 reproduced all 1,024 observations, but none of the six complete activation digests matched across 6,291,456 components. All 12 sampler checkpoints were byte-identical to the run with the study disabled. Peak reserve was 2,938 MiB. No query, key or value arrays were exported.

### Native CUDA attention on RTX 4090

The optional local build uses the installed MSVC and CUDA toolkit, the selected LibTorch 2.11.0+cu128 and a compiler-generated device image for `sm_89`. Build it in a dedicated PowerShell session. The image is embedded in the native executable. The program opens the system driver only inside the admitted diagnostic. All operands and the guarded output belong to the LibTorch allocator. Each launch completes on the current CUDA stream before those tensors can be released.

```powershell
$env:TEAMY_MESH_BUILD_WARP = '1'
. .\scripts\Use-MeshTorch.ps1
cargo build --locked --offline --jobs 1 --no-default-features --features native-encoder --bin teamy-mesh-native
cargo build --locked --offline --jobs 1 --bin teamy-mesh
$params = @{
    TraceRun = 'hash01'
    Run = 'ops-bf16-warp02'
    Stages = 'structure'
    Precision = 'bf16'
    Evaluation = 'full-attention'
    Operators = $true
    WarpStudy = $true
}
.\scripts\Test-TraceFlow.ps1 @params
.\scripts\Test-TraceFlow.ps1 @params -CheckOnly
$r = Get-Content ".scratch/trace-flow-$($params.Run)/structure.json" -Raw | ConvertFrom-Json -Depth 52
$r.Receipt.operators.observations[11].warp_trials | Where-Object activation_equal
```

One warp owns sixteen queries of one 128-channel head. The kernel visits 32-key blocks in descending order, masks the tail, keeps float32 scores, sums and output accumulators, and rounds the probabilities to bfloat16 before the value product. A fixed pair of heads with known answers checks a boundary at 33 keys and normalization across 1,029 keys. Prefix and suffix guards check the output allocation after every launch. The tests also reject unsupported shapes and modes.

The study changes only the test calculation on the first self-attention operands. The bits of each mode control the following arithmetic choices.

| Bit value | Clear | Set |
| ---: | --- | --- |
| 1 | Fused score scale and shift | Round the product before the shift |
| 2 | Add scalar probabilities in order | Add pairs |
| 4 | Fast reciprocal | Round the reciprocal to nearest |
| 8 | Reduce lanes by XOR 2, then 1 | Reduce lanes by XOR 1, then 2 |
| 16 | Round the rescaled previous sum first | Fuse its rescaling and the first addition |
| 32 | Accumulate directly into the running sum | Sum each tile first |

All 64 modes matched the 1,024 samples. Only mode 21 matched the reference SHA-256 of all 6,291,456 first image-branch output components. Peak reserved memory was 2,918 MiB. All twelve saved structure checkpoints matched the original full-attention trajectory byte for byte. This observation uses the original Turbo caddy and the measured device and toolchain. It does not establish equality for other shapes or hardware.

The separate `warp` evaluation uses mode 21 throughout self-attention and cross-attention. It requires the operator capture, fresh structure settings, a CUDA-enabled build with the optional kernel, and bfloat16. It retains the normal 4,096 MiB structure allocation cap and the full GPU reservation. These runs include diagnostic work and are excluded from benchmarks.

```powershell
$params.Remove('WarpStudy')
$params.Evaluation = 'warp'
$params.Run = 'ops-bf16-warp-run01'
.\scripts\Test-TraceFlow.ps1 @params
.\scripts\Test-TraceFlow.ps1 @params -CheckOnly
.\scripts\Test-TraceGrid.ps1 -TraceRun hash01 -FlowRun $params.Run -Run ops-warp-run-bf16-grid01 -Precision bf16 -Cuda
```

In the first complete warp pass with 512-position feed-forward chunks, all 24 image-branch observations through the first feed-forward input matched byte for byte. These include both attention outputs and all six operands. The next measurement, the feed-forward output, differed at 263 of the 1,024 sampled positions. The final active latent RMSE was 0.004955 and its peak absolute error was 0.132291. The bfloat16 decoder produced 3,279 occupied cells with 3,278 shared, two missing and one extra. Peak reserve in the structure sampler was 2,932 MiB.

To compare a single 4,096-position feed-forward batch against these 512-position chunks, keep the other options unchanged.

```powershell
$params.Evaluation = 'warp-mlp'
$params.Run = 'ops-bf16-warp-mlp01'
.\scripts\Test-TraceFlow.ps1 @params
.\scripts\Test-TraceFlow.ps1 @params -CheckOnly
.\scripts\Test-TraceGrid.ps1 -TraceRun hash01 -FlowRun $params.Run -Run ops-warp-mlp-bf16-grid01 -Precision bf16 -Cuda
```

The full feed-forward batch matched 87 of the 90 complete observations. All 57 first-step observations matched, including the 30 block outputs and velocity. The inputs to steps 10 and 12 and the output velocity at step 12 differed. The final active latent RMSE was 0.0008455 with a 0.0047684 peak. All 32,768 occupancy flags matched, with 3,280 occupied cells. Reserved memory peaked at 3,176 MiB. This raised the cold structure admission requirement to 8,094 MiB. The allocator limit stayed at 4,096 MiB.

### Native conditioning and the first two grids

Use a dedicated PowerShell process, the optional attention build above, the instrumented synthetic capture and fresh run IDs. Run one pass at a time. Append `-CheckOnly` to each test to check the resulting receipts later without an inference pass. The comparison data remain local. Each observation refers to Turbo, seed 42, the pinned caddy image and the same reference capture.

```powershell
foreach ($mode in 'standard','phase','frequency','pixels','inputs','channels-last') {
    .\scripts\Test-TraceCondition.ps1 -TraceRun hash01 -Run ($mode+'01') -Evaluation $mode
}
```

| DINOv3 calculation | Differences after bfloat16 rounding at 512 | Differences at 1024 | Peak reserved MiB |
| --- | ---: | ---: | ---: |
| Standard | 1,064 | 5,001 | 1,614 |
| Rotary phase on CUDA | 0 | 0 | 1,610 |
| Rotary phase and frequencies on CUDA | 1,023 | 4,948 | 1,626 |
| Pixel normalization on CUDA | 1,064 | 5,001 | 1,610 |
| Pixel normalization and phase on CUDA | 0 | 0 | 1,610 |
| Same with channels-last layout | 2,591 | 12,781 | 1,618 |

Both exact modes reproduced all 5,253,120 float32 features before rounding. The `phase` mode kept inverse frequencies and normalization on the CPU. The SHA-256 values of the 512 and 1024 feature files were `767957348216b5379e5670bd18d07e609a3a8cd334964f19a4860eb3be8bdea3` and `148fdc52b0fe4a8b710203f00f2913c1a71f0ace6c322f6087c0483036e81a73`. The largest measured DINOv3 reservation is now 1,626 MiB. The 2,304 MiB allocator cap and 6,046 MiB admission requirement still apply.

```powershell
$chain = @{ TraceRun='hash01'; ConditioningRun='phase01'; Precision='bf16'; Evaluation='warp-euler' }
.\scripts\Test-TraceFlow.ps1 @chain -Run ops-bf16-chain01 -Stages structure -Operators
.\scripts\Test-TraceGrid.ps1 -TraceRun hash01 -FlowRun ops-bf16-chain01 -Run ops-chain-bf16-grid01 -Precision bf16 -Cuda
.\scripts\Test-TraceFlow.ps1 @chain -Run ops-bf16-chain-coarse01 -Stages shape512 -GridRun ops-chain-bf16-grid01
.\scripts\Test-TraceCascade.ps1 -TraceRun hash01 -ConditioningRun phase01 -GridRun ops-chain-bf16-grid01 -FlowRun ops-bf16-chain-coarse01 -Run chain01
```

`warp-euler` retains the original CPU noise, uses paired guided branches and evaluates the full feed-forward layer. It computes guidance, standard deviations and Euler updates on CUDA. The first pass used the captured 512 feature file. The second used the native `phase` output. All 90 complete structure observations matched byte for byte in both runs, including the final velocity. Of the 32,768 active final latent values, 32,510 matched exactly. The RMSE was 9.64 × 10⁻⁹ and the maximum difference was 4.77 × 10⁻⁷. The final latent includes an update after the last observed velocity. All 32,768 occupancy flags matched, including 3,280 occupied cells. The maximum structure reservation was 3,190 MiB.

The next pass took the native features and native 32³ grid directly. It verified their hashes against the capture before loading the model. Coarse shape error over 104,960 values fell from 0.007521 RMSE in the separate bfloat16 pass to 0.006203, with a peak absolute error of 0.111637. The new pass reserved 2,786 MiB. The CPU float32 cascade used the new step-4 latent and this native grid. At 105.92 seconds it shared 13,468 occupied cells with the 13,469-cell reference, missing (12, 34, 52) and adding none. This still changes the ordering of subsequent inputs. The existing CUDA cascade limit is 3,269 input cells, so this test runs the decoder with CUDA hidden.

### Sparse rotary calculation

```powershell
$coarse = @{ TraceRun='hash01'; ConditioningRun='phase01'; GridRun='ops-chain-bf16-grid01'; Precision='bf16'; Stages='shape512' }
foreach ($mode in 'warp-spatial','warp-frequency') {
    .\scripts\Test-TraceFlow.ps1 @coarse -Evaluation $mode -Run ('ops-bf16-'+$mode+'01')
}
$cascade = @{ TraceRun='hash01'; ConditioningRun='phase01'; GridRun='ops-chain-bf16-grid01'; Evaluation='warp-spatial' }
.\scripts\Test-TraceCascade.ps1 @cascade -FlowRun ops-bf16-warp-spatial01 -Run warp-spatial01
```

`warp-spatial` computes the coordinate phases on CUDA with CPU inverse frequencies. `warp-frequency` moves both calculations to CUDA. Both produced the same coarse latent bytes, SHA-256 `23992c541790596e170a17f378a72a39c84ddbad037438d6f5b2e5f2e9a71a83`. The first read-back of the spatial mode found an outdated mode check in the comparison command. After correcting it, both the CLI and an independent float32 comparison found 104,180 exact components out of 104,960, RMSE 1.0464 × 10⁻⁸, peak 4.7684 × 10⁻⁷. The two passes used 2,788 and 2,806 MiB and took 13.42 and 13.64 seconds respectively. These include reading and validating all parameters.

The one-thread CPU cascade using the `warp-spatial` output took 105.24 seconds. All 262,144 flags matched and both grids had 13,469 occupied cells. The 64³ mask digest was `7b27485a124c3fa39ce4e25ffdf43c99e9350e1b76523907b55c6412f9fec201`. This test starts with the native encoder outputs, uses the native 32³ mask and coarse parameters, and compares against the saved isolated grid. No saved isolated latent replaces the native prediction. Exact row ordering allows the next stage to use the same random draws per cell.

Five rejection cases used CUDA hidden. The executable rejected changed 512 features, a different grid, seed 43, an interrupted coarse schedule and a structure-only setting before opening a device.

### Fine shape and texture observations

Run these controls in a dedicated PowerShell with the optional embedded CUDA kernel built and the [reference isolation prerequisites](native.md#isolated-python-reference) met. `$m` names the already-running rootless reference machine. Each fresh run uses a distinct label. Use `-CheckOnly` to verify an existing result without loading weights. Never time an instrumented pass as normal inference.

```powershell
.\scripts\Test-OperatorFixture.ps1 -Run sparse01 -ReferenceMachine $m
.\scripts\Test-CaddyTrace.ps1 -Run sparse01 -ReferenceMachine $m -SparseOperators
$high = @{ TraceRun='sparse01'; ConditioningRun='phase01'; CascadeRun='warp-spatial01'; Operators=$true }
.\scripts\Test-TraceStream.ps1 @high -Stage shape1024 -Run trialFine01
.\scripts\Test-TraceStream.ps1 @high -Stage texture -Run inspectTex01
.\scripts\Test-TraceStream.ps1 @high -Stage shape1024 -Evaluation warp-padded -Run paddedFine01
```

A tiny offline CPU network checked the hook installation, restoration and packet layout first. The instrumented caddy run took 186.83 seconds and reserved 16,140 MiB on the GPU. All eight original tensor digests matched the earlier capture. Its 20,000-triangle GLB had two maps and no audit flags. The additional packets contain 66 rows for fine shape and 90 for texture, each with 1,024 selected values and complete activation hashes. Both reference attention calls used Flash Attention. The measurement is specific to this synthetic, offline Turbo 1024 cascade at seed 42.

The high-resolution pass uses the byte-identical DINOv3 and cascade results from Rust. The texture control here uses the *isolated fine-shape* latent to separate errors. For an end-to-end test use the distinct shape-parent option below. All 4 fine-shape and 12 texture checkpoint payloads were identical with and without observation. The fine-shape test also restarted from step 1.

| Stage and arithmetic | Full observations matched | Terminal f32 equal out of 431,008 | RMSE | Maximum absolute error | Peak reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fine shape, variable final page | 27 / 66 | 9,401 | 0.010890 | 1.121484 | 3,144 |
| Texture, variable final page | 35 / 90 | 6 | 0.004243 | 0.065441 | 3,136 |
| Fine shape, fixed feed-forward page | 59 / 66 | 17,580 | 0.007967 | 0.227246 | 3,142 |
| Fine shape, both projections fixed | 64 / 66 | 114,047 | 0.004157 | 0.043945 | 3,130 |
| Texture, both fixed with the native shape | 17 / 90 | 8 | 0.005032 | 0.343807 | 3,148 |

For both stages, the first mismatch on a variable final page was the first feed-forward output. Both attention results and the three input tensors for each had matching full digests. In a separate fine-shape experiment, 18 page sizes used the same verified input. Only 8,191 and 8,192 rows reproduced the full 20,688,384-element feed-forward result. Each trial discarded its output. The actual trajectory stayed byte-identical at every step.

`warp-padded` keeps the original 8,192-row bound. It pads only the final independent feed-forward projection, never the attention keys. It discards padding before the residual addition. On that control all 30 blocks and final normalization matched at the first step. The final velocity projection still differed in 148 of 1,024 observed values. Fixed padding alone does not establish numerical equivalence.


Eight of eighteen row counts, including 8,192, reproduced the complete first velocity projection on identical operands. The `warp-fixed` run used 8,192 rows for the final partial velocity page too. Its full observations first differed at the input and velocity of fine-shape step 4. None of the 1,024 sampled input values detected that difference. With this native shape, 169,176 of 431,008 values agreed after narrowing both shape inputs to bfloat16. The next texture pass measures accumulated error, including this difference in conditioning.

```powershell
.\scripts\Test-TraceStream.ps1 @high -Stage shape1024 -Evaluation warp-fixed -Run fixedFine01
.\scripts\Test-TraceStream.ps1 @high -Stage texture -Evaluation warp-fixed -ShapeRun fixedFine01 -Run fixedParent01
.\scripts\Test-CudaDecoders.ps1 -TraceRun gpu01 -Run pagedControl01 -Stream
```

### Paged sparse decoders

The 44-cell fixture passed with 1,919 decoded cells and 1,758 triangles. For the caddy control, the Rust decoders used exactly the captured masks and latents. Cascade, surface and material passes took 28.14, 152.34 and 144.50 seconds with maximum reservations of 1,552, 1,538 and 1,552 MiB respectively. Each projection handled at most 2,048 rows at once. The cascade matched all 262,144 flags. All 3,481,523 surface cells matched the single-thread native CPU control. Maximum component differences measured 5.96 × 10⁻⁸ for positions and 2.27 × 10⁻⁶ for materials, within the established limits over all 10,444,569 and 20,889,138 components respectively. Of 3,487,113 oriented triangle pairs, 31 used the same four cells and winding with a different diagonal. The strict comparison failed. `model compare` reports `changed_diagonal_pairs` separately.

### Integrated CUDA BF16 worker

The first run below used the historical format 4. New runs use [format 5](#native-cuda-bf16-with-fused-normal-draws). Reuse `-CheckOnly` to inspect an existing capture and choose new run IDs when generating.

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-bf16 -Mode Complete -Run bf16-full01 -KeepProbeOutputs
$run = '.scratch/native-worker-bf16-full01'
& $mesh --output-format json model compare-trace --reference .scratch/caddy-trace-sparse01/capture --probes "$run/probes"
```

The hidden studio started a cold, nine-pass Turbo BF16 generation from the original transparent PNG, seed 42. The Rust worker read only native inputs. The request completed in 511.533 seconds including 511.451 seconds of worker time. The 2,799,100-byte GLB had SHA-256 `ca93afc59422c43cb460ed007ec3d69708278d415ea8f2600e0f3efded140a72`. The independent read-back found 20,000 triangles, 10,002 welded positions, one connected component, Euler characteristic 2, two 1,024-pixel embedded maps and no audit flags. The front leaf mark appeared clearly in the studio. The 8,000-triangle, 512-pixel revision reused the decoded geometry and materials in 26.291 seconds with no GPU pass.

| CUDA pass | Seconds including host work | Peak private reserve MiB |
| --- | ---: | ---: |
| DINOv3 | 7.14 | 1,618 |
| Structure | 16.47 | 3,196 |
| Dense grid | 4.89 | 580 |
| Coarse shape | 13.49 | 2,788 |
| Cascade | 32.53 | 1,558 |
| Fine shape | 38.20 | 3,142 |
| Surface | 133.82 | 1,554 |
| Texture | 93.18 | 3,124 |
| Materials | 143.11 | 1,540 |

The CPU GLB export took 28.45 seconds. Across 210 board observations the minimum uncommitted memory was 17,939 MiB. No external reservations were pending. This single run demonstrates the enforced limits under the observed load. It does not measure throughput under simultaneous transcription or another inference workload.

All 5,253,120 native DINOv3 values and every 32³ and 64³ occupancy flag matched the archived instrumented run exactly. The native worker's terminal fine-shape and texture results reproduced the two fixed-page diagnostic trajectories above. Compared to the CPU decoder with isolated reference latents, the complete chain retained 3,477,171 shared final cells and differed at 7, 49, 916 and 7,804 subdivision bits. The comparison found 88,528 position components above 0.00002 and 105,477 material components above 0.003. The end-to-end strict comparison failed. The compact studio view, generated model and topology page were visually checked.

An independent Rust assembly from these two decoded folders reproduced the complete GLB digest in 42.389 seconds. The three views had silhouette IoU 0.9966484, 0.9970853 and 0.9965186. RGB mean absolute errors were 3.182728, 3.090966 and 2.794303 on a 0–255 scale. They use the same archived Turbo Hybrid caddy as the other view comparisons.

The `bf16-resume03` run cancelled the job during structure sampling. The original cancellation request raced a completed second step. The descriptor and payload digest both survived a fresh worker generation. The first observed block after resume began step 3 of 12, and a second cancellation retained the third step without a published GLB. The test accepts a completed in-flight step only after checking its digest and the resumed step number.

### Native CUDA BF16 with fused normal draws

Use an idle GPU, pinned caddy and the existing isolated reference machine. Prepare the encoder and grid controls above. Run these checks individually and retain each receipt. The diagnostic observations are excluded from generation timings.

```powershell
.\scripts\Test-CaddyTrace.ps1 -ReferenceMachine $machine -Run steps01 -SparseOperators -StepInputs
.\scripts\Test-NativeNoise.ps1 -TraceRun steps01 -Run normal01
.\scripts\Test-TraceFlow.ps1 -TraceRun hash01 -Run ops-bf16-fma-euler01 -Precision bf16 -Operators -Stages structure -ConditioningRun phase01 -Evaluation warp-euler-fma
.\scripts\Test-TraceFlow.ps1 -TraceRun hash01 -Run ops-bf16-fma-spatial01 -Precision bf16 -Stages shape512 -ConditioningRun phase01 -GridRun ops-chain-bf16-grid01 -Evaluation warp-spatial-fma
$fused = @{ TraceRun='steps01'; ConditioningRun='phase01'; CascadeRun='warp-spatial01'; Operators=$true; Evaluation='warp-fixed-fma' }
.\scripts\Test-TraceStream.ps1 @fused -Stage shape1024 -Run normalFine01
.\scripts\Test-TraceStream.ps1 @fused -Stage texture -ShapeRun normalFine01 -Run normalTex01
```

The instrumented reference took 173.310 seconds with a 16,140 MiB peak reservation. All ten prior tensors and operator matrices kept their exact digests. Eight new packets recorded the operands of every high-resolution Euler update. Recomputing the denoised estimate, derivative and next state separately matched every stored value. Reciprocal multiplication and fused Euler expressions each introduced differences. The format 4 chain already differed on 3,980 components after the first fine-shape update, with a maximum absolute error of 4.77 × 10⁻⁷. The isolated texture comparison with reference shape conditioning also diverged.

Windows LibTorch generated 426,748 of 431,008 fine-shape noise values and 426,819 of 431,008 texture noise values exactly, with maximum error 2.38 × 10⁻⁷. The [Rust normal transform](native.md#native-normal-draws) matched all 862,016 starting values from independent seeded uniform draws. The four resulting native terminal files were byte-identical to the four isolated CUDA tensors.

| Controlled native pass | Seconds | Peak reserve MiB | Complete activation digests matched |
| --- | ---: | ---: | ---: |
| Structure | 16.417 | 3,170 | 90 of 90 |
| Coarse shape | 11.880 | 2,800 | No operator trace |
| Fine shape | 36.402 | 3,134 | 66 of 66 |
| Texture using native shape | 81.867 | 3,142 | 90 of 90 |

All 6,896,128 components across four fine-shape and twelve texture updates matched the recorded CUDA states exactly. The structure and coarse tests use terminal comparisons. Their intermediate states were not recorded by this reference capture.

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-bf16 -Mode Complete -Run bf16-full02 -KeepProbeOutputs
$run = '.scratch/native-worker-bf16-full02'
$reference = '.scratch/caddy-trace-steps01/capture'
& $mesh --output-format json model compare-trace --reference $reference --probes "$run/probes"
foreach ($stage in 'shape1024','texture') {
    .\scripts\Test-StepReplay.ps1 -TraceRun steps01 -WorkerRun bf16-full02 -Stage $stage -Run bf16v5
}
```

The separate hidden studio job started with the original PNG and Turbo seed 42. The native worker read no captured files. The complete request took 448.917 seconds including 448.840 seconds of worker time. All 32 native checkpoints were byte-identical to those in the four controlled native runs. Direct comparison with the isolated reference confirmed both DINOv3 embeddings, both occupancy grids, all four sampler outputs and all 16 recorded high-resolution updates exactly.

| Worker stage | Seconds including host work | Peak reserve MiB |
| --- | ---: | ---: |
| DINOv3 | 6.65 | 1,626 |
| Structure | 16.35 | 3,172 |
| Dense grid | 5.05 | 574 |
| Coarse shape | 12.82 | 2,800 |
| Cascade | 27.18 | 1,546 |
| Fine shape | 35.66 | 3,138 |
| Surface | 116.01 | 1,558 |
| Texture | 82.21 | 3,128 |
| Materials | 117.74 | 1,546 |
| CPU GLB export | 29.02 | — |

Across 202 board observations, the minimum uncommitted memory was 17,896 MiB and no additional reservations were pending. The worker produced identical positions, indices and six-channel materials to the separate paged Rust decoder control. Compared with the native CPU control, it retained the same 31 diagonal differences documented above. The direct comparison with the isolated GPU decoders is separate.

The 2,834,916-byte GLB had SHA-256 `a74af8971f18f8293737a3df4e062c8367b076d5469eb73e2544bd5b6030ade6`. The audit found one connected component, 20,000 triangles, 10,002 welded positions, Euler characteristic 2, two 1,024-pixel maps and no flags. The leaf emblem was visible. A cached 8,000-triangle revision took 26.162 seconds without another neural pass. Independent Rust reassembly took 31.863 seconds and reproduced the exact GLB digest. Its 143 charts came from a reduction of 355,708 extracted triangles.

| View against archived Turbo Hybrid run 04 | Silhouette IoU | Mean absolute RGB difference out of 255 |
| --- | ---: | ---: |
| Front | 0.9969079 | 3.163987 |
| Side | 0.9968263 | 3.039521 |
| Rear | 0.9966161 | 2.666548 |

These measurements cover one synthetic image, recipe, seed, machine and software stack. The Rust reconstruction and material bake still produce different pixels from the original exporter.

### Isolated GPU decoder measurements

The [synthetic capture](native.md#comparing-decoder-output-before-export) records geometry, child masks and material rows before any remeshing, simplification, atlas generation or baking. It runs only on the original synthetic PNG and pinned isolated reference. All observations remain local.

```powershell
.\scripts\Test-OperatorFixture.ps1 -ReferenceMachine $machine -Run decoder01
.\scripts\Test-CaddyTrace.ps1 -ReferenceMachine $machine -Run decoder01 -Decoders
$trace = '.scratch/caddy-trace-decoder01/capture'
$run = '.scratch/native-worker-bf16-full02/probes'
& $mesh --output-format json model compare --capture $trace --surface "$run/decode-Surface" --appearance "$run/decode-Texture"
```

The CPU fixture checked 25 new pages, 8 Euler packets and restoration of observer hooks. The separate reference capture took 164.084 seconds and peaked at 16,140 MiB reserved. It reproduced the original eight tensors byte for byte. The 33 frames totalled 249,807,017 bytes, with no increase to the 16,797,696-byte frame ceiling. All 3,481,569 material coordinates were reconstructed from the 64³ occupancy and four child masks. The 6,974,194 triangle index triples referred to valid vertices. The isolated exporter returned a 20,000-triangle GLB with two maps, no audit flags and SHA-256 `17af1f2ae49a3a23c5b6546c5ca27628364b69fb04a1bd3e4264ba2fe3acca64`.

Both native float32 decoder controls received the same occupancy and latents as the original GPU decoders. They produced 3,481,523 cells and 6,974,226 triangles, sharing 3,478,692 cells with the reference. The first subdivision disagreement was child 7 of parent 8,377 at zero-based level 1. The four levels had 0, 14, 568 and 5,130 differences at shared parents.

| Compared with the isolated CUDA decoders | Paged CUDA float32 | CPU float32 |
| --- | ---: | ---: |
| Matching oriented triangle pairs | 3,018,165 | 3,018,174 |
| Changed diagonals at identical rings | 460,567 | 460,558 |
| Position components exceeding 0.00002 | 50,267 | 50,269 |
| Material components exceeding 0.003 | 3,164,066 | 3,164,056 |
| Maximum position error | 0.0004951954 | 0.0004951954 |
| Maximum material error | 0.08139488 | 0.08139497 |

Both strict comparisons failed. Under identical input and weight digests, the reference emitted bfloat16 material data. The independent CUDA decoder control below uses that precision explicitly.

### Paged bfloat16 decoder controls

```powershell
.\scripts\Test-CudaDecoders.ps1 -TraceRun decoder01 -Run bf16Raw01 -Precision bf16 -Stream
.\scripts\Test-CudaDecoders.ps1 -TraceRun decoder01 -Run cache01 -Precision bf16 -Stream -CacheNeighbors -TemporaryOutput
```

The second command stores the large outputs in the verified checkout's `mesh-temp` directory. Set both `TEMP` and `TMP` to that existing directory under the checkout's assigned Cargo target. Omit `-TemporaryOutput` to use private repository scratch. Existing files are preserved.

The CUDA control used the reference’s bfloat16 material dtype for sparse computation. It rounded the two diagonal products independently before their comparison. The cascade matched all 262,144 flags. The raw surface had 3,481,483 cells, 6,973,640 triangles and 3,479,140 cells shared with the isolated reference. The native and reference grids agreed in size through 217,154 cells. Fourteen child decisions at the second level differed, with first disagreement at parent 5,542, child 5. The four levels differed at 0, 14, 466 and 4,288 decisions. Across shared cells, 41,922 position components exceeded 0.00002 and 4,832,097 material components exceeded 0.003. There were 544,368 changed diagonals. The strict comparison failed. Lower precision alone did not restore agreement.

The optional source cache stages a compact, read-only grid for the current convolution. It leaves row order, matrix shapes, projection pages and arithmetic unchanged. The three passes ran serially under their existing guards. Each measurement below includes private process setup. The comparison found all five files byte-identical between these two native runs, including the exact subdivision guide and mesh indices.

| Control stage | Seconds without cache | Seconds with cache | Source bytes cached | Peak reserved MiB without / with |
| --- | ---: | ---: | ---: | ---: |
| Cascade | 23.838 | 7.785 | 56,152,320 | 972 / 1,066 |
| Surface | 103.692 | 18.537 | 445,629,824 | 1,210 / 1,806 |
| Materials | 114.863 | 17.841 | 445,629,824 | 1,216 / 1,814 |

The three-stage total changed from 242.394 to 44.162 seconds in these two measurements. This is a single controlled comparison of decoder passes. Neither total includes sampling, an image encoder or the GLB exporter.

### Caching float32 source grids

```powershell
.\scripts\Test-CudaDecoders.ps1 -TraceRun decoder01 -Run cacheF32-01 -Precision f32 -Stream -CacheNeighbors -TemporaryOutput
```

The native float32 replay retained the same mask, latent and guide digests as the earlier paged control. It also matched all five independently hashed outputs, including every vertex, triangle and material component. The final grid exceeded the 448 MiB limit and used ordinary host paging. Each test ran the three processes sequentially with the original stage ceilings.

| Stage | Seconds without cache | Seconds with cache | Largest source copy in bytes | Peak reserved MiB with cache |
| --- | ---: | ---: | ---: | ---: |
| Cascade | 28.138 | 14.249 | 55,118,848 | 1,560 |
| Surface | 152.335 | 33.416 | 445,328,384 | 1,598 |
| Materials | 144.501 | 30.986 | 445,328,384 | 1,606 |

This comparison reduced total decoder time from 324.974 to 78.651 seconds for the caddy. The [isolated decoder comparison](#isolated-gpu-decoder-measurements) still failed its strict thresholds.

### Decoder activation digests

```powershell
.\scripts\Test-OperatorFixture.ps1 -ReferenceMachine $machine -Run layers03 -DecoderLayers
.\scripts\Test-CaddyTrace.ps1 -ReferenceMachine $machine -Run layers03 -DecoderLayers
$control = @{
    TraceRun = 'decoder01'
    LayerRun = 'layers03'
    Precision = 'bf16'
    Stream = $true
    CacheNeighbors = $true
    TemporaryOutput = $true
}
.\scripts\Test-CudaDecoders.ps1 @control -Run layer01
```

The isolated CPU fixture checked the actual order in which the two decoder calls occur and the restoration of all hooks. The reference GPU capture took 210.995 seconds and peaked at 16,140 MiB reserved. Its original eight tensors matched the earlier capture exactly. The observer added two 29,376-byte tables of 204 rows each. The reference exporter produced a GLB with no audit flags. Exclude this measurement from speed comparisons.

The native control hashed all 408 complete BF16 activations in sparse row order. All five output files and the strict comparison JSON were byte-identical to the unobserved BF16 control. In each decoder, only the input and projection agreed with the reference. The first differing digest was `blocks.0.0.conv`, a 13,469 × 1,024 matrix. The reference subdivision counts were 13,469 → 53,976 → 217,154 → 869,746 → 3,481,569.

### Isolating the decoder matrix shapes

Use the same `$control` values and reference recordings as in the [digest comparison](#decoder-activation-digests). Keep each run in its own folder.

```powershell
.\scripts\Test-CudaDecoders.ps1 @control -Run gather01 -Batch gather
.\scripts\Test-CudaDecoders.ps1 @control -Run wide01 -Batch wide
.\scripts\Test-CudaDecoders.ps1 @control -Run fixed01 -Batch fixed
.\scripts\Test-CudaDecoders.ps1 @control -Run matrix01 -Batch matrix
```

The isolated reference chooses its convolution batch using one fifth of available device memory, clamped to 256–512 MiB. Free capacity on these runs put it at 512 MiB. With a 3³ kernel, the BF16 row capacities at widths 1,024, 512, 256, 128 and 64 are 9,709, 19,418, 38,836, 77,672 and 155,344. These experiments changed the number of matrix rows while keeping dtype, weights, input order and live allocator ceilings fixed.

| Control | Matching digests per decoder | First difference in both | Changed child flags at shared parents | Changed diagonals | Surface / texture peak MiB |
| --- | ---: | --- | --- | ---: | ---: |
| Standard BF16 | 2 of 204 | `blocks.0.0.conv` | 0, 14, 466, 4,288 | 544,368 | 1,806 / 1,820 |
| Reference gather | 4 of 204 | `blocks.0.0.expand` | 0, 7, 426, 3,974 | 494,002 | 2,270 / 2,262 |
| Gather and 16,384-row MLP pages | 130 of 204 | `blocks.2.0.contract` | 0, 0, 7, 623 | 252,215 | 2,268 / 2,260 |
| Keep the final residual page at 16,384 rows | 180 of 204 | `blocks.3.0.contract` | 0, 0, 0, 510 | 237,144 | 2,274 / 2,258 |
| Whole residual matrices | 200 of 204 | `blocks.3.4.selected` | 0, 0, 0, 1 | 5 | 3,118 / 3,118 |

The wide run had 3,481,584 cells and 6,974,254 triangles. At matching coordinates, 4,662 position components and 145,879 material components exceeded their established absolute limits. The strict comparison still failed.

The fixed-size control gained another 50 matching layer digests per decoder. The separate whole-matrix control used at most 256 MiB of BF16 residual input and applied SiLU in place. It agreed at every observed residual operation. One decision among the final 869,746 parents added a single cell to the native surface. Its 3,481,570 cells and 6,974,200 triangles left six position components and 13 material components above tolerance. These comparisons still failed. Device reservations stayed under their existing limits.

### Cached native worker replay

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-bf16 -Mode Complete -Run bf16-full03 -KeepProbeOutputs
.\scripts\Test-NativeReplay.ps1 -WorkerRun bf16-full03 -BaselineRun bf16-full02
```

The worker kept its original float32 decoding arithmetic and 2,048-row projection pages. Its three decoder children used the [bounded read-only cache](#caching-float32-source-grids). The whole job took 295.992 seconds, including 295.909 seconds in the worker. The earlier worker took 448.917 seconds. This is a pair of debug build observations, with an idle, one-job CPU build active during part of the second pass. The separate warm reference measurements use a different execution path.

| Cached native worker | Seconds | Peak reserved MiB |
| --- | ---: | ---: |
| Image encoding | 7.257 | 1,622 |
| Structure sampling | 16.693 | 3,162 |
| Structure decode | 4.893 | 580 |
| Coarse shape | 13.511 | 2,794 |
| Cascade | 15.131 | 1,564 |
| Fine shape | 40.938 | 3,156 |
| Surface | 42.591 | 1,606 |
| Texture sampling | 93.197 | 3,154 |
| Materials | 32.165 | 1,606 |
| CPU GLB export | 29.339 | — |

The nine GPU passes logged 160 board readings. The minimum free memory after reservations was 17,885 MiB. Both jobs produced identical digests for 74 files. That includes two image feature arrays, two masks, 32 latent arrays, 32 checkpoint descriptors, a subdivision guide, positions, triangle indices, materials and both GLBs. Each run also validated its own file receipts, input chain and weight digests. The test rejected the different sampler from `bf16-full01` and accepted the two earlier matching seven-stage runs. All 32 samples matched the independent native trajectories and all four network endpoints matched the isolated observations.

The 20,000-triangle GLB retained SHA-256 `a74af8971f18f8293737a3df4e062c8367b076d5469eb73e2544bd5b6030ade6`. The 8,000-triangle revision took 27.019 seconds, with no neural passes. Its SHA-256 was `0c5fd38bad1b4ffa43fa9b901cea81f2eecd23784ee99bcfbc2309ad8f34c1a3`. Both had two embedded material maps, one component and no audit flags. The worker released the decoded mesh on idle and acknowledged shutdown.

To keep a large synthetic run outside the source drive, set `TEMP` and `TMP` to the existing `mesh-temp` under the verified checkout's Cargo target. Add `-TemporaryOutput` to `Test-NativeWorker` and `Test-NativeReplay` for that run. If the baseline also uses that directory, add `-BaselineTemporaryOutput` to the replay. The scripts check the target assignment, detect path redirection and preserve existing files. These temporary artifacts are disposable build data. Use the normal explicit export destination for models you want to keep.

### Native BF16 VAE worker

The standalone `grid01` control extended the [matrix comparison](#isolating-the-decoder-matrix-shapes) to the subdivision and final projection matrices. It matched 204 of 204 captured activation digests in each decoder. Both decoders used the same latent inputs and the same 3,481,569 cells as the isolated GPU reference. All four guide comparisons had zero changed bits. All 6,974,194 triangles had identical ordered indices. Across 10,444,707 position and 20,889,414 material components the largest absolute error was zero. The instrumented surface and texture decoder calls took 42.782 and 40.302 seconds. Each peaked at 3,124 MiB of allocator reserve.

Use separate fresh run names for new measurements. The following commands use the previously verified caddy captures and the assigned Cargo target’s `mesh-temp`. Set `TEMP` and `TMP` as described above before running them. The last command checks existing receipts without running inference.

```powershell
.\scripts\Test-CudaDecoders.ps1 -Run grid01 -Stream -TraceRun decoder01 -Precision bf16 -TemporaryOutput -CacheNeighbors -LayerRun layers03 -Batch grid
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-bf16-vae -Mode Complete -Run vae-full01 -KeepProbeOutputs -TemporaryOutput
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-bf16-vae -Mode Resume -Run vae-resume01 -TemporaryOutput
$proof = @{ WorkerRun='vae-full01'; TemporaryOutput=$true; DecoderRun='decoder01'; StepRun='steps01'; Run='vae01' }
.\scripts\Test-NativeParity.ps1 @proof
.\scripts\Test-NativeParity.ps1 @proof -CheckOnly
```

The integrated `vae-full01` worker started with the transparent PNG, the licensed weight cache, Turbo at seed 42 and an empty private profile. The isolated reference ran separately. The worker finished in 245.518 seconds and the complete job took 245.646 seconds. The independent 8,000-triangle, 512-pixel revision reused the decoded pair in 33.611 seconds with zero GPU stages. A cold resume test retained structure step two, restarted only the private Mesh worker, restored the checkpoint and retained step three at the next cancellation. Neither cancellation published a GLB.

| Phase | Seconds | Peak reserved MiB |
| --- | ---: | ---: |
| Image encoding | 7.016 | 1,618 |
| Structure | 17.138 | 3,172 |
| Structure decode | 4.799 | 580 |
| Coarse shape | 13.488 | 2,802 |
| Cascade | 7.778 | 1,070 |
| Fine shape | 37.907 | 3,140 |
| Surface | 16.598 | 3,124 |
| Texture sampling | 87.682 | 3,142 |
| Materials | 15.423 | 3,116 |
| CPU GLB export | 37.494 | — |

The nine sequential passes logged 150 board readings. The minimum free memory after reservations was 17,917 MiB. An idle build ran during part of this measurement. These are observations from the development profile. The isolated reference warm median covers a different workload and execution mode.

The [parity check](../scripts/Test-NativeParity.ps1) verifies the native job chain, both independent reference capture manifests and all eight common payload hashes. It compares both feature arrays, both grids and the four network endpoints, replays the 16 captured fine and texture updates, then compares every decoded cell, position, triangle and material. All eight digests matched, all 16 update checks returned zero differences and the pre-remesh comparison exactly reproduced the standalone grid result. The 32 native float32 state files also matched the independently run native samplers byte for byte. This establishes agreement for the measured synthetic caddy on the tested RTX 4090. It does not establish agreement on other seeds, inputs, sampler variants or final GLBs.

The native exporter remeshed 6,974,194 triangles to 355,748, reduced to 20,000 and packed 136 charts. Its 3,247,448-byte GLB has two embedded 1,024-pixel maps, one connected component, Euler characteristic two and no review flags. Its SHA-256 was `7169297e0f90cfe8f912d359f4034945cf2ef919b03dd58c7ab33b57d27c8ed2`. CLI reassembly from both decoded arrays took 31.362 seconds and reproduced the digest. Trilinear sampling via `model assemble --occupancy` took 32.819 seconds and produced `9fc86f06af9ab040b6b4a6e5965dce11552f4b14795e9024bd1726f52beb6131`.

| View against archived Turbo Hybrid run 04 | Silhouette IoU | RGB MAE out of 255 | Trilinear RGB MAE |
| --- | ---: | ---: | ---: |
| Front | 0.9970051 | 3.182466 | 3.164951 |
| Side | 0.9969395 | 3.113201 | 3.115849 |
| Rear | 0.9964864 | 2.779439 | 2.769836 |

The trilinear control kept the same silhouettes. The default remains vertex sampling. The CPU remesh, simplification, charts, texture bake and GLB layout differ from Hybrid. These visual checks measure the result after export.

### Caching fine attention pages

The `warp-cached-fma` diagnostic retains two independent BF16 pages on the RTX 4090 for a single high-resolution self-attention block. The `deviceFine01` and `deviceTex01` probes reproduced all 66 shape and 90 texture activation digests and every byte of the 16 fine and texture step arrays from the earlier `warp-fixed-fma` controls. They took 33.076 and 66.116 seconds including observation. The peak private reserves were 3,182 MiB and 3,178 MiB. The allocator ceiling remained 5,120 MiB. A direct test selected a single key beyond the 8,192-row split for all 8,193 queries. Short or inconsistent input arrays were rejected.

```powershell
$probe=@{TraceRun='steps01'; Operators=$true; Evaluation='warp-cached-fma'; ConditioningRun='phase01'; CascadeRun='warp-spatial01'}
.\scripts\Test-TraceStream.ps1 @probe -Stage shape1024 -Run deviceFine01
.\scripts\Test-TraceStream.ps1 @probe -Stage texture -Run deviceTex01 -ShapeRun deviceFine01
.\scripts\Test-NativeWorker.ps1 -Mode Complete -Backend native-cuda-bf16-vae -Run vae-full02 -TemporaryOutput -KeepProbeOutputs
.\scripts\Test-NativeParity.ps1 -WorkerRun vae-full02 -TemporaryOutput -DecoderRun decoder01 -StepRun steps01 -Run vae02
.\scripts\Test-NativeReplay.ps1 -WorkerRun vae-full02 -TemporaryOutput -BaselineRun vae-full01 -BaselineTemporaryOutput
```

The worker test measured a single cold job and an export-only revision. Both tests used the same seed, weight files, precision and checkpoints. The earlier run overlapped one idle compiler job for part of the export, so the two elapsed times alone cannot establish a general speedup.

| Caddy observation | Before cache | With cache |
| --- | ---: | ---: |
| Fine shape sampling | 37.907 s | 30.923 s |
| Texture sampling | 87.682 s | 65.556 s |
| GLB export | 37.494 s | 28.821 s |
| Job elapsed | 245.646 s | 208.982 s |
| 8,000-triangle revision | 33.611 s | 27.166 s |
| Highest private reserve | 3,172 MiB | 3,188 MiB |

The worker measured 124,130,304 bytes of cached query, key and value data in each high-resolution stage. Across 150 GPU observations, at least 17,872 MiB remained free after reservations. The new job passed both independent reference comparisons and the two 74-file native manifests were identical, including every checkpoint descriptor, every latent array, all exported geometry, both embedded atlases and both GLBs.

The [local Teamy AI adapter](contract.md) submitted the 68,807-byte PNG with `generate mesh` to a fresh BF16 VAE owner before cache integration. The client recorded Mesh's provider ID and the running phase, and its completed job reported 1 of 1 items and 68,807 of 68,807 bytes. The owner ran nine cold GPU passes in sequence and recorded 274.459 seconds elapsed. The client reported 275.403 seconds including handoff and output. The 3,247,448-byte exported model reproduced the standalone SHA-256. A separate inspection-only test completed in 818 ms. Each script checked the matching worker generation and clean shutdown.

### A second seed and the ordinary sparse limits

```powershell
.\scripts\Test-NativeWorker.ps1 -Mode Complete -Backend native-cuda-bf16-vae -Seed 43 -Run vae-seed43-01 -KeepProbeOutputs -TemporaryOutput
.\scripts\Test-NativeReplay.ps1 -WorkerRun vae-seed43-01 -Seed 43 -TemporaryOutput
```

The same synthetic PNG at seed 43 occupied 3,220 coarse cells and 13,136 fine cells. Both fit the general 3,269 and 13,422 limits. The larger digest-specific seed 42 allowances were unnecessary. The nine-pass job took 201.976 s. Its highest private reserve was 3,196 MiB, with at least 17,943 MiB free after reservations over 138 device readings. The 74-file receipt check passed. This second seed exercises the regular native path. It has no independent operator trace.

The 20,000-triangle model had SHA-256 `3b995364dd339f20c7e65e9d576c88f0551cf62ac4d8032693fa80b9b865090d`. Its two closed components contain 19,996 and 4 faces. The second has a signed volume of −3.7362 × 10⁻⁹ in model units cubed. The historical negative-volume flag uses a cutoff of −10⁻⁸. The empty review list therefore coexists with a tiny inward component. The 8,000-triangle revision took 25.388 s with a single component and no new GPU pass.

### Fixed-layout material transfer

```powershell
.\scripts\Test-AtlasBake.ps1 -WorkerRun vae-full02 -DecoderRun decoder01 -Run atlas02 -TemporaryOutput
.\scripts\Test-AtlasBake.ps1 -WorkerRun vae-full02 -DecoderRun decoder01 -Run atlas02 -TemporaryOutput -CheckOnly
```

This test uses the 6,974,194 ordered native triangles, 3,481,569 decoded vertices and matching material grid already verified against the isolated capture. It borrows the capture's final 12,090 vertices, 20,000 triangles, normals, UVs and double-sided flag. It checks those attributes again after encoding and on disk. Both maps are 1,024 × 1,024. The target's material contributes no samples to the output. All scalar PBR factors agreed.

| Sampler | Covered texels exact out of 634,442 | Filled texels exact out of 414,134 | All five channels exact | Largest channel errors in RGB, metallic, roughness order |
| --- | ---: | ---: | ---: | --- |
| Vertex interpolation | 343,392 | 333,230 | 64.527702% | 54, 67, 19, 15, 6 |
| Trilinear sparse volume | 633,930 | 413,897 | 99.928570% | 3, 2, 1, 1, 1 |

The trilinear output was `3e6f23dff461170ba0811cbefe75316f048ba03faa6e941e8452362adbd0eeea`. The maximum error in the filled region was one byte step per channel. A separate `model compare-bake` pass decoded both GLBs and reproduced all counts, peaks and means. This isolates rasterization, closest-point projection, interpolation, gap filling and map encoding on a fixed layout. It cannot validate the independent Rust remesher, simplifier or UV chart packing.

Preparing per-face bounds and split keys once reduced observed standalone assembly time on seed 42 from 31.362 s to 19.384 s. A seed 43 replay took 18.699 s. Both reconstructed GLBs matched their earlier full-job digests. The fixed-layout bakes went from 34.118 s to 20.210 s for the volume and from 32.542 s to 18.876 s for vertex interpolation. Both outputs remained byte-identical between `atlas01` and `atlas02`. These are single observations under varying background load.

### Optional component trimming and smoothing

The 128-grid seed 43 surface contained 347,572 triangles. With default settings the reduced 20,000-face result contained one 19,996-face shell and one four-face island. The latter had a signed volume of about −3.736 × 10⁻⁹, above the existing −10⁻⁸ review cutoff. The audit returned no review flags. The additional component was still visible in the component list.

```powershell
$base = Join-Path $env:CARGO_TARGET_DIR 'mesh-temp'
$probes = Join-Path $base 'native-worker-vae-seed43-01\probes'
& $mesh --output-format json model assemble --surface "$probes\decode-Surface" --appearance "$probes\decode-Texture" --postprocess trim --triangles 20000 --texture 1024 --remesh 128 --output .\seed43-trim.glb
```

Both cleanup modes removed one 24-face component before reduction. Both final GLBs had 20,000 triangles, one connected component, Euler characteristic 2 and zero review flags. `trim` took 19.614 s and produced `28172ced046f050d0955769182131df42851196fed1e772f3c11862beab7f55e`. `trim-smooth` took 19.651 s and produced `f5cda4a77af08b3a85a21bc0e4f3a9919cdbc3cccdd1eec8e289312c950c6982`.

For `vae-full02` at seed 42, `trim-smooth` retained all 355,748 extracted triangles, ran 20 pairs and reduced to 20,000 faces with 98 charts in 19.890 s. Against the archived Hybrid run 04 the three silhouette overlaps were 0.9969891, 0.9975555 and 0.9965519. RGB mean absolute errors on a 0–255 scale were 3.198894, 3.271623 and 2.730929. Results vary by view. Cleanup remains opt-in.

### Local solid-background preparation

```powershell
.\scripts\Test-Cutout.ps1 -TemporaryOutput -Run png01
```

The script draws a second synthetic 480 × 480 caddy on a solid cream background. The normal input validator rejected the original opaque PNG. A bottom-right sample with tolerance 8 and feather 28 removed 140,380 pixels and softened 98. The enclosed cream label stayed opaque. Studio and standalone CLI reports agreed. The new PNG passed normal input validation and had SHA-256 `0877fc898b2efd9325079c74fb9425fe0039314be13a4c5343623ec78ff9e9ad`. The original digest stayed the same. No worker was started.

The private headless session saved six frames, including previews at 1320 × 840, 960 × 640 at 125%, 720 × 560 at 150% and 480 × 360 at 200%. Visual review found the two images, controls, action row and footer clear at all four sizes. The saved input opened in its own tab. Separate tests rejected an empty subject, overwrite, cancellation, stale session revision and a file changed after preview.

### Surface operators and midpoint reduction

The pinned CPU reference ran the fixture generators in a rootless, offline container without model weights or GPU access. Host tests replay the measurements in [postprocess.json](../reference/postprocess.json) and [midpoint.json](../reference/midpoint.json) using Rust. The two local capture IDs are both `fixture01`. Use fresh IDs for a new recording.

```powershell
.\scripts\Test-Postprocess.ps1 -ReferenceMachine $machine -Run fixture01 -CheckOnly
.\scripts\Test-Midpoint.ps1 -ReferenceMachine $machine -Run fixture01 -CheckOnly
```

* A tilted 17 × 17 vertex patch and a tetrahedron went from 516 faces to 512. The trimmed mesh and all 20 smoothing pairs gave the recorded final point and face digests.
* The signed-field example uses a 16³ grid with touching surfaces. The dual surface had 437 points. Splitting yielded 440 points and 864 triangles. Rust reproduced the observed positions and indices, including the cleaned result.
* An irregular torus went from 512 faces to 192 faces and 96 vertices. All 160 midpoint collapses across six rounds gave the same ordered edge-pair digests. The final point and triangle digests matched.

### Synthetic caddy contour comparison

Each row starts with the same 6,974,194 input faces from the seed 42 BF16 VAE recording `vae-full02`. All measurements used a 128 grid, trimming, 20 smoothing pairs, a 20,000-triangle target and two 1024² maps. The view baseline was the archived Turbo Hybrid run 04. The three values in each cell are front, side and rear in that order. RGB error is mean absolute error in units of 1/255. Elapsed time covers a single CPU assembly with a fresh projection index under varying host load.

| Field | Reduction | Material | Extracted faces | Seconds | Silhouette IoU | RGB error |
|---|---|---|---:|---:|---|---|
| Dual | Quadric | Vertex | 106,920 | 21.955 | .996893 / .996972 / .997135 | 3.086 / 3.031 / 2.733 |
| Closing | Quadric | Vertex | 102,156 | 30.877 | .999385 / .999611 / .999207 | 1.650 / 1.357 / 1.372 |
| Closing | Quadric | Volume | 102,156 | 32.336 | .999385 / .999611 / .999207 | 1.623 / 1.332 / 1.350 |
| Closing | Midpoint | Vertex | 102,156 | 30.602 | .999612 / .999644 / .999401 | 1.541 / 1.334 / 1.352 |
| Closing | Midpoint | Volume | 102,156 | 33.317 | .999612 / .999644 / .999401 | 1.519 / 1.311 / 1.329 |

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
$base = Join-Path $env:CARGO_TARGET_DIR 'mesh-temp'
$probes = Join-Path $base 'native-worker-vae-full02/probes'
& $mesh --output-format json model assemble --surface "$probes/decode-Surface" --appearance "$probes/decode-Texture" --occupancy "$probes/decode-Cascade/occupancy-64.u8" --contour closing --postprocess trim-smooth --reduction midpoint --triangles 20000 --texture 1024 --remesh 128 --output "$base/fresh-caddy.glb"
& $mesh export --glb "$base/fresh-caddy.glb" --part indexed --output "$base/fresh-caddy-indexed.glb"
```

The midpoint runs used 11 rounds and 22 charts. The volume result had SHA-256 `f90d83b4fb49bbbd8db4d9a67088471f10f83e066ec79b5edb492bd7cf5c12a4`. Closing on seed 43 started from 6,846,170 raw faces and produced 101,664 extracted faces. Midpoint reached the target in 11 rounds, with 32 charts and a 32.062 s assembly. All seven exports, including both seed 43 reductions, had one welded component, Euler characteristic 2, 20,000 faces, two maps and zero flags in the standard audit. Seed 43 used a different drawing of the latent noise. It has no corresponding same-seed Hybrid baseline here. The view results are specific to seed 42 and this caddy. They do not establish identical extraction, general shape accuracy or matching atlas layouts.

### Indexed GLB and desktop controls

`Test-Windows.ps1 -Admission -TemporaryOutput -VolumeRun vae-full02 -Run indexed-03` captured 28 headless frames. Visual review included the full sidebar on a 1320 × 840 window and the indexed export action at 1080 × 700 logical pixels with 125% scaling. The comparison checks include nearest and bilinear filtering. Small windows at 150% and 200% scaling use scrolling and compact controls.

The standard native VAE model went from 60,000 separate corners and 3,247,448 bytes to 11,352 indexed vertices and 1,690,708 bytes. That saved 47.94% with all 20,000 triangles and both maps intact. The active comparison reported zero changed pixels and a silhouette IoU of 1. The indexed GLB had SHA-256 `979a1bbc27cd6ab59a141eeb7b125d839a3fcb83d208a45cc06d2935fa49541c`. File-level checks included changed sampler metadata, an existing destination, already indexed geometry, a third-party file and cancellation. A separate corner test covered UV discontinuities, hard normals and signed zeros.


### Intersection audit on eight synthetic exports

The extended check ran separately on eight 20,000-face files. All sixteen searches completed. Every UV check found zero positive-area overlaps. None of the geometric crossings were coplanar.

| Caddy export | Surface pairs tested | Crossing pairs | Affected faces |
| --- | ---: | ---: | ---: |
| Standard BF16 VAE, seed 42 | 130,896 | 13 | 17 |
| Dual with trimming and smoothing | 129,125 | 3 | 4 |
| Closing with quadric reduction | 132,030 | 0 | 0 |
| Closing, midpoint and volume bake | 126,601 | 0 | 0 |
| Indexed copy of the preceding GLB | 126,601 | 0 | 0 |
| Closing and midpoint, seed 43 | 126,686 | 0 | 0 |
| Archived Hybrid run 04 | 126,589 | 0 | 0 |
| Isolated reference decoder trace | 126,773 | 0 | 0 |

The 13 and 3 crossing pairs are additional findings on files with zero standard topology flags. The historical byte hashes and measurements still describe those files. New generation jobs attach the extended counts and mark any intersections for review.

The seed 42 closing, midpoint and volume export compressed to 11,090 vertices and 1,710,884 bytes with SHA-256 `46200623641b54462488f3885c555a0c26d08ca70ca4243e6cfb400dfd0d9969`. Original and indexed copies had identical extended counts. At 900 × 900, studio shading, bilinear filtering and 14° pitch, the paired renders had 340,005, 340,006 and 340,178 common pixels for 0°, 90° and 180° yaw. Every view had an IoU of 1 and zero changed pixels.

`Test-Windows.ps1 -Admission -TemporaryOutput -VolumeRun vae-full02 -Run audit-03` captured 30 headless frames. The direct CLI and studio snapshot reported identical intersections. The test covered switching between basic and extended audits, selecting the closing preset, restoring standard options and overriding individual controls.

### Checked quadric on the synthetic decoded model

The same native VAE samples at seed 42 were reconstructed at 128 cells with 20,000 requested triangles, two 1024-pixel maps and vertex color sampling. Only the reducer changed relative to the standard versions of each recipe. These are single CPU assembly times, including the extra inspection. They exclude inference.

| Surface | Seconds | Rejected collapse trials | Rejected projections | Geometry pairs before → after | UV pairs after | Charts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tetrahedra, no cleanup | 39.467 | 2 | 16 | 13 → 0 | 0 | 140 |
| Dual, trim and smooth | 26.190 | 0 | 1 | 3 → 0 | 0 | 45 |

Both checked GLBs reached 20,000 triangles. The SHA-256 values were `6129857a70addc912688b17c9a31ab1cfe19cb09e1257b4e1a354ca7e74d329f` and `7d032882190be88c6b90465e118043ed4b075b1e7c4bb09585e3058c5ebd3b21`, respectively. Against archived Turbo Hybrid run 04, the three views had silhouette IoU 0.996973, 0.996972 and 0.996503 with RGB errors 3.185925, 3.117431 and 2.779924 on the 0–255 scale for tetrahedra. For dual the corresponding numbers were 0.996893, 0.996972 and 0.997135 with errors 3.085859, 3.031217 and 2.733403.

The separate `qualify_contacts` example sweeps the X intervals of all triangles and uses checked integer arithmetic on dyadic coordinates to look for an edge crossing the strict interior of the opposite face. On ten synthetic files the independent candidate counts agreed with the tree. The witness counts agreed with all 13 and 3 crossings and were zero on the remaining eight files. These witnesses are a lower bound. They cannot disprove all contact types or establish that a mesh is printable.

```powershell
cargo run --offline --locked --example qualify_contacts -- .\model.glb
& $mesh --output-format json inspect --glb .\model.glb --overlaps
```

`Test-Windows.ps1 -Admission -TemporaryOutput -VolumeRun vae-full02 -Run contact-03` captured 31 headless frames. Visual inspection covered the 1320 × 840 generation form, Checked quadric at 960 × 640 with 125% scaling, intersection examples at 1080 × 700 with 125% scaling, and the earlier compact 480 × 360 view at 200% with scrolling.

### Native solid graph cut

The Rust exporter rebuilt both synthetic models from their saved native VAE outputs. It used no recorded shell points, cells or labels. The raw input came from `native-worker-vae-full02` at seed 42 and `native-worker-vae-seed43-01` at seed 43. The new `Test-SurfaceReplay.ps1` checks the input digests, uses a 128-cell grid, trims and smooths, requests 20,000 triangles with midpoint reduction, bakes the 1024-pixel maps from the material volume, then indexes and reinspects the GLB. The times below are single CPU assemblies under other host work. They exclude generation, indexing and preview verification.

```powershell
.\scripts\Test-SurfaceReplay.ps1 -WorkerRun vae-full02 -TemporaryOutput -Run solid01 -Contour solid -Seed 42
.\scripts\Test-SurfaceReplay.ps1 -WorkerRun vae-full02 -TemporaryOutput -Run solid01 -Contour solid -Seed 42 -CheckOnly
.\scripts\Test-SurfaceReplay.ps1 -WorkerRun vae-seed43-01 -TemporaryOutput -Run solid43-01 -Contour solid -Seed 43
```

| Quantity | Seed 42 | Seed 43 |
| --- | ---: | ---: |
| Shell samples | 102,570 | 100,444 |
| Delaunay sites | 7,521 | 7,496 |
| Tetrahedra | 48,165 | 47,680 |
| Shell, forced exterior and free cells | 26,057 / 631 / 21,477 | 25,750 / 819 / 21,111 |
| Cells labeled solid | 39,167 | 38,728 |
| Cut boundary triangles | 7,792 | 7,930 |
| Extracted triangles | 101,360 | 101,604 |
| Reduction rounds | 11 | 11 |
| Charts | 25 | 21 |
| Assembly seconds | 48.102 | 51.761 |
| Indexed vertices | 10,840 | 10,846 |
| Indexed GLB bytes | 1,677,500 | 1,659,832 |

Both final models had 20,000 triangles, one connected component, Euler characteristic 2 and two embedded maps. Both the original and indexed files had complete overlap checks with zero geometry or UV pairs. Indexing left every rendered pixel unchanged at yaw 0°, 90° and 180°, pitch 14°, 900 × 900 with bilinear filtering. The separately exported seed 42 file had 340,014, 340,052 and 340,128 common pixels at those angles. The separate X sweep reported 126,693 candidates and zero strict piercing witnesses on this file.

| Seed | Expanded SHA-256 | Indexed SHA-256 |
| --- | --- | --- |
| 42 | `1692d53bd3463b220e39055c582044a020326c0df69656c8dcae91c639822b6f` | `f67abc10c3db1195c2d9de94dec46638b699172c6d3bbe505fcebd8b3f60ba84` |
| 43 | `fc1186274d7b4fd46af04ef8a85d8a38dc59c4bc63986762f2ca3c426ad12c99` | `f3c5bd4d8233c3e6078129112b2e819c92eaf6366da6b2c68df67c6545f15444` |

Against the same archived Turbo Hybrid run 04 as above, the seed 42 indexed file produced these results.

| View | Silhouette IoU | Mean absolute RGB difference out of 255 | Different pixels |
| --- | ---: | ---: | ---: |
| Front | 0.9996277 | 1.191718 | 51,330 |
| Side | 0.9995791 | 0.989948 | 51,795 |
| Rear | 0.9994659 | 0.951948 | 51,332 |

Across the three fixed views, the unweighted mean RGB error decreased from 1.386380 for Closing to 1.044538 for Solid. Silhouette IoU increased slightly on the front and rear and decreased slightly on the side. This comparison uses one synthetic subject and one matched seed. Seed 43 checks a second native result without a matching reference. Neither result establishes parity for general input images or for the final atlas.

The first implementation passed 139 library, 3 cutout and 18 reconstruction tests, including a cancelled graph construction followed by deterministic reconstruction. The tests check 256 six-node graphs against all 64 assignments, cell orientations, empty circumspheres, adjacency, co-spherical ties, probes along shared edges and invalid records. The controls were exercised in the private `solid-menu-01` window run. The 960 × 640 view at 125% showed the complete Solid selection. The 480 × 360 view at 200% kept the action button visible below a scrollable input pane.

### Independent solid partition fixture and preview sampling

The pinned rootless CPU image (PyTorch 2.11.0+cu128, CPU device) ran a synthetic cube through the partition observer with ten observations. The observed run and the run without the observer agreed. Rust used the 108 jittered site positions as input and rebuilt the cell complex, adjacency, costs and cut labels. The canonical cell digest and the labelled digest matched the fixture exactly. The 548 tetrahedra included 172 shell cells and 312 cells marked free. The cut kept 172 cells with 192 boundary triangles. This test excludes GPU site generation. The following commands replay the CPU control on a running rootless machine and run the independent Rust comparison.

```powershell
.\scripts\Test-Partition.ps1 -ReferenceMachine podman-machine-arch-review
cargo test --offline --locked --lib partition_fixture
```

The `aa-02` desktop run passed 143 library, 3 cutout, 18 reconstruction and 3 comparison tests. It captured 33 hidden frames, including a four-sample comparison at 1280 × 800, setup and comparison at 480 × 360 with 200% scaling, and a 1200 × 800 tablet frame. The visible controls and metrics fit these layouts, with scrollable settings at the smallest size. The separate `launch-antialias01` check opened the indexed Solid caddy through `mesh.ps1`, applied bilinear sampling and four samples through `studio view`, and captured 1320 × 840 with the window hidden. The receipt reported 10,840 vertices, 20,000 triangles and exit code 0. The explicit view request took 1,511 ms including CLI startup. This was a single debug run. A separate test verified that transient motion uses a smaller preview and returns to full sampling while preserving the camera.

### Isolated export replay on decoder packets

`contour01` and `contour02` used the previously recorded seed 42 Turbo Hybrid decoder packets from `decoder01`. The CPU host verified all 33 digests, including the eight terminal neural tensors. The rootless, read-only, offline reference received a 222,953,088-byte payload for the synthetic model and no model weights. It verified the payload again. The extra ten partition observations were enabled for the second run. Both exports produced 20,000-triangle GLBs.

| Capture | Packets | Instrumented worker | Peak allocator reservation | Lowest sampled free VRAM |
| --- | ---: | ---: | ---: | ---: |
| contour01 | 20 | 32.415 s | 1,226 MiB | 18,759 MiB |
| contour02 | 30 | 29.460 s | 1,224 MiB | 18,765 MiB |

These times include instrumentation and exclude neural inference. Both runs enforced the 3,072 MiB allocator ceiling and checked at least 7,717 MiB free before launch, including the 2,048 MiB safety reserve. GPU exporters can run only after the game, device, reservation and lease checks pass. Use fresh run names for each capture.

```powershell
.\scripts\Test-CaddyTrace.ps1 -ReferenceMachine podman-machine-arch-review -Contour -DecoderRun decoder01 -TemporaryOutput -Run contour01
.\scripts\Test-CaddyTrace.ps1 -ReferenceMachine podman-machine-arch-review -Contour -Partition -DecoderRun decoder01 -TemporaryOutput -Run contour02
.\scripts\Test-ContourReplay.ps1 -TraceRun contour01 -DecoderRun decoder01 -TemporaryOutput -Run contour01
.\scripts\Test-ContourReplay.ps1 -TraceRun contour02 -DecoderRun decoder01 -TemporaryOutput -Run contour02
```

With the 102,570 captured shell and closest points, the Rust grouping and seed-zero perturbation produced the same 7,521 sites in recorded order. The pinned partition used host Delaunay. From those sites Rust reconstructed all 48,160 tetrahedra and 1,688 hull faces. All neighbor assignments, 128,850 capacity words and 21,475 free-cell decisions agreed. Recomputing the centroid distances from the raw mesh gave a peak deviation of 3.95e-8, zero changed shell or solid labels and 7,792 boundary triangles.

Starting independently with the raw mesh gave 48,165 tetrahedra. All 229,080 observed grid signs agreed. On 115,888 samples within 1.5 pitches of the surface, distance RMSE was 3.01e-8 and peak error 3.00e-6. The independent Closing implementation differed at 347 signs. For Solid, 2,555 of the 101,360 ordered smoothed triangles differed and the one-way vertex and centroid RMS distance to the second reference was 1.085e-6 in the original world frame.

The initial isolated replay of the recorded final field differed at 5,581 coordinate components (peak 5.96e-8) and 100 ordered triangles. The isolated touching-sheet split on recorded geometry was byte-exact. The 20 smoothing pairs on the second recorded split retained all face IDs with peak component error 4.77e-7. Isolated midpoint reduction of the second recorded smoothed surface took 11 rounds to reach 20,000 triangles. RMS distances were 1.295e-4 in each direction. The independent quadric reduction gave 2.159e-4 toward this reference. These distances query vertices and triangle centroids against the opposite surface. They are sampled geometric checks, with no claim of global Hausdorff bounds or identical topology.

### One CUDA session for a complete synthetic job

The optional `native-cuda-session` worker was tested in separate, private profiles. Calling `model cuda-session` directly on the desktop or native executable without a live supervisor returned an error and did not create a worker. In `session-resume01`, the job was cancelled 27.7 seconds after submission during structure step 2. It retained step 1. A new worker verified the original checkpoint and resumed at step 2, then cancellation left step 1 intact. No GLB was published in this test.

In `session-full01`, all nine device receipts carried the same supervised PID. That process exited before the CPU exporter ran. The job took 261.277 s (261.067 s in the worker). Peak allocator reservation was 3,184 MiB. The 155 board samples recorded a minimum of 16,851 MiB free. Fine shape and texture took 47.788 and 100.148 s. The earlier per-stage `vae-full02` job on the same input took 208.982 s. These separate debug runs support the lifetime and equality checks. They do not establish a speed advantage for the supervised worker.

`Test-NativeReplay` verified all 74 files against `vae-full02`, including the initial GLB and the 8,000-triangle revision. `Test-NativeParity` reproduced the eight terminal tensors and all 16 high-resolution updates from the independent reference captures. It also compared 10,444,707 position components, 20,889,414 material values and 6,974,194 ordered triangles exactly before remeshing. The extended intersection check now assigns the initial tetrahedral result the name `review.glb` because 13 pairs cross. Its bytes are unchanged.

| Revision | Time | Reused decoded data | Reused surface index | GPU passes |
| --- | ---: | --- | --- | ---: |
| 8,000 triangles, 512 px | 5.112 s | Yes | Yes | 0 |
| Closing, volume bake | 31.194 s | Yes | No, changed coordinate frame | 0 |
| Closing, vertex bake | 16.892 s | Yes | Yes | 0 |
| Solid, volume bake | 31.787 s | Yes | Yes | 0 |

All three 20,000-triangle revisions reproduced the independent CPU assembly digests. The Solid result had no geometric or UV intersections and the indexed GLB retained SHA-256 `f67abc10c3db1195c2d9de94dec46638b699172c6d3bbe505fcebd8b3f60ba84`. The worker released its decoded cache on idle and acknowledged clean shutdown. The 1240 × 800 Solid revision and 480 × 360 timing panel at 200% were inspected from the hidden window.

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Resume -Run session-resume01 -TemporaryOutput
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Complete -Run session-full01 -KeepProbeOutputs -VolumeRevision -TemporaryOutput
.\scripts\Test-NativeReplay.ps1 -WorkerRun session-full01 -BaselineRun vae-full02 -TemporaryOutput -BaselineTemporaryOutput
.\scripts\Test-NativeParity.ps1 -WorkerRun session-full01 -TemporaryOutput -DecoderRun decoder01 -StepRun steps01 -Run session01
```

### High-resolution attention storage, 2026-12-29 UTC

Three rounds on the same RTX 4090 compared the same seed-42 Turbo caddy over four fine shape and twelve texture steps. Each sample starts two fresh native processes. The second consumes the first’s output. Each round rotated which layout ran first, with no simultaneous model job, activation hooks or resumed steps. The outer elapsed times sum both process invocations including loading and checkpoints. The sampler column is the median of the two internal elapsed counters added within each run. Independent CPU verification ran outside each timed call.

| Layout | Pair times in run order, s | Median, s | Median sampler, s | Highest Torch reserve, MiB | Lowest free, MiB | Board readings |
| --- | --- | --- | --- | --- | --- | --- |
| Cached QKV | 104.681, 99.847, 107.403 | 104.681 | 77.976 | 3,208 | 16,868 | 162 |
| Cached QKV and residual pages | 78.021, 78.152, 76.956 | 78.021 | 52.512 | 3,212 | 16,889 | 114 |
| Packed KV and residual pages | 70.463, 70.695, 73.804 | 70.695 | 45.249 | 3,204 | 16,863 | 114 |

On these two stages the packed median decreased by 32.47% from cached QKV. The other seven neural passes and GLB processing are excluded. Allocator ceilings and admission reserves stay unchanged. Three samples per layout on this single input do not predict other jobs.

The nine runs matched all 144 next-state checks. Each terminal contained 431,008 values. All nine fine shape digests were `a5d927efa94516f949ce4f46f1e809612ab6bec0a00a4c224ac0686066f62fa5` and all nine texture digests were `ea553956174476eb96b711bf61d3a10984d91a0b0134e0b4c20a8564678e9530`. Separate instrumented runs checked attention activations before timing. At the time of this comparison the session backend selected packed storage for these two stages. The individual BF16 VAE backend retains its original QKV layout. A changed page layout does not change the logical v6 checkpoint inputs.

With the original synthetic packets and the same private temporary directory, verify the saved packets without a model load using the last command alone. To collect a fresh series, use new run names and keep the admission checks enabled.

```powershell
$source = @{ TraceRun='steps01'; ConditioningRun='phase01'; CascadeRun='warp-spatial01'; TemporaryOutput=$true }
$names = 'series01','series02','series03'
$layouts = 'cached','residual','packed'
for ($round = 0; $round -lt 3; $round++) {
    for ($i=0; $i -lt 3; $i++) {
        .\scripts\Test-StreamTrial.ps1 @source -Run $names[$round] -Layout $layouts[(($i+$round)%3)]
    }
}
.\scripts\Measure-StreamTrials.ps1 -TraceRun steps01 -ConditioningRun phase01 -CascadeRun warp-spatial01 -Runs series01,series02,series03 -TemporaryOutput
```

### Device reduction order and reference repeat variation, 2026-12-29 UTC

The synthetic Hybrid export was replayed twice from the same pinned decoder buffers. The new CPU replay in `model compare-contour` retains the original sequential `dual` control. The `device_dual` path groups parallel crossings by the four edge slots, accumulates x, y and z crossings per slot, then adds the four vectors in order. It preserves zero contributions on missing edges. For the diagonal norm it adds squared x and z before y. Both reductions matter at single precision. This comparison reads the captured signed field. The standalone Solid preset still uses its original independent field and serial reductions.

| Recorded stage | Reference against repeat | Rust device-order replay against first capture |
| --- | --- | --- |
| Dual vertices and triangles | Exact | All 152,046 float components and 101,360 ordered triangles exact |
| Split sheets | Exact | All 50,682 vertices and 101,360 ordered triangles exact |
| After 20 smoothing pairs | Same faces, 105,248 coordinates changed | Same faces, 108,468 coordinates changed |
| Component RMS after smoothing | 4.29810e-8 | 4.47765e-8 |
| Peak absolute component difference | 4.76837e-7 | 4.17233e-7 |

Both captures passed the device-order checks for dual and split. Against the second capture the Rust replay after smoothing had RMS 4.50476e-8 with peak 4.76837e-7. This agrees with running the smoother directly on each captured split mesh. The original serial control differed at 5,581 coordinates and 100 triangles before smoothing.

In the two reference results, 19,998 of the 20,000 ordered reduced triangles differed. Matching IDs after this point would be misleading. Distances from vertices and face centroids to the opposite triangle surface had directed RMS 0.000131021 and 0.000129469, with peaks 0.000875428 and 0.000864164. For the Rust midpoint reducer on the first recorded smoothed surface, corresponding RMS values were 0.000128652 and 0.000130358. These comparisons describe this input and sampling method only. They do not prove that independent reconstructions or exports are equivalent.

```powershell
.\scripts\Test-ContourRepeat.ps1 -TraceRun contour01 -PeerRun contour02 -Run pair01 -TemporaryOutput
.\scripts\Test-ContourReplay.ps1 -TraceRun contour01 -Run contour01-device01 -TemporaryOutput
.\scripts\Test-ContourReplay.ps1 -TraceRun contour02 -Run contour02-device01 -TemporaryOutput
```

### Adaptive PEC atlas on two native decodes, 2026-12-29 UTC

A small irregular torus uses the same synthetic source in the isolated CPU midpoint and atlas controls. PyTorch 2.11.0+cu128 reported CPU execution in the already-running rootless offline image. The midpoint control retained its original decisions after sharing the fixture. Rust reproduced 22 PEC regions, both full face-label digests, all 16 recorded progress counts for chart merging, region sizes, reversed and zero-area counts and the two rejected planar projections. The per-region peak and RMS distortion checks use a relative tolerance of 1e-8. Charts 0 and 8 use the conformal solver with normalized coordinates checked to 2e-6. Tests cover cancellation and the public CLI and SDK on a separate synthetic GLB.

For the full caddy, both exports used independent Rust Solid reconstruction, midpoint reduction and trilinear material sampling from the verified raw VAE output. Both had 20,000 triangles, one component, two embedded 1,024-pixel maps, zero geometry and UV overlap pairs and no review flags. Both kept identical pixels at all three 900 × 900 viewpoints before and after indexing. Each assembly time includes the extended audit. These CPU checks reuse files and exclude neural inference.

| Seed | Initial regions | Projected | Conformal | Extra splits | Covered texels | Filled texels | Indexed vertices | Indexed bytes | Assembly |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 52 | 38 | 14 | 0 | 457,679 | 590,897 | 11,991 | 1,952,008 | 39.814 s |
| 43 | 49 | 39 | 14 | 4 | 492,791 | 555,785 | 11,958 | 1,969,048 | 43.581 s |

The seed-42 indexed digest is `3ff573ae42d1fddd93d2d8a70115def114c4dd523ee9de32b271a93e1103129e`. Seed 43 produced `c2e92b0bf8dcf03e49c99fe0ab9b6176564222dbb301d8809c24833dd3a0c871`. Only seed 42 has the matching archived Hybrid target. Its front, side and rear silhouette IoUs remained 0.9996277, 0.9995791 and 0.9994659. Mean absolute RGB errors were 1.138738, 0.861849 and 0.834893 on the 0–255 scale. The three-view mean decreased from 1.044538 for the planar Solid control to 0.945160 for PEC. The larger PEC file contains more duplicated vertices at texture seams. Narrow color bands and the lid edge still differ. This experiment does not establish cross-image quality or equivalence to the Hybrid atlas.

```powershell
.\scripts\Test-Pec.ps1 -ReferenceMachine podman-machine-arch-review -Run fixture02 -CheckOnly
.\scripts\Test-Midpoint.ps1 -ReferenceMachine podman-machine-arch-review -Run fixture03 -CheckOnly
.\scripts\Test-SurfaceReplay.ps1 -WorkerRun vae-full02 -Seed 42 -Contour solid -UvMode pec -Run pec01 -TemporaryOutput
.\scripts\Test-SurfaceReplay.ps1 -WorkerRun vae-seed43-01 -Seed 43 -Contour solid -UvMode pec -Run pec43-01 -TemporaryOutput
```

The 34-frame hidden-window run `uv-integrated04` included a selected PEC control, a 960 × 640 tablet at 125% and a 480 × 360 input and setup panel at 200%. The compact layout kept its primary action in view and scrolled its settings separately. On this checkout the standard launcher opened the indexed seed-42 model, reported 11,991 vertices and 20,000 triangles, accepted 4× sampling with bilinear filtering, captured a 1320 × 840 PNG without becoming visible and closed with no remaining window registration. The local result is ignored by Git.

```powershell
.\mesh.ps1 gui --glb .\.scratch\tea-caddy-native-pec.glb
```

### Packed CUDA session with live revisions, 2026-12-29 UTC

The production `native-cuda-session` path ran the synthetic caddy at two seeds. All nine GPU stages of each generation reported the same supervised process within that job, zero pending reservations and the original allocator caps. The four fine shape and twelve texture steps used packed storage. The child exited before CPU export. The supervisor retained one decoded source through each set of revisions, released it on idle and acknowledged shutdown. All windows stayed hidden.

| Seed | Job time | Worker time | Fine shape | Texture | CPU GLB export | Torch peak | Lowest uncommitted GPU memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 173.065 s | 172.845 s | 23.773 s | 47.570 s | 17.719 s | 3,212 MiB | 16,805 MiB |
| 43 | 167.172 s | 166.956 s | 23.054 s | 44.486 s | 16.983 s | 3,208 MiB | 16,814 MiB |

Each run captured 134 board readings. The two different seeds are separate examples. They are unsuitable for calculating a repeated-run median. These were cold model jobs using the desktop debug build. The warm Hybrid median elsewhere in this document measures a different runtime and workload.

For each seed, all 74 saved outputs matched the corresponding prior per-pass native BF16 VAE run byte for byte. The complete seed-42 comparison against the isolated decoder and step packets passed 8 inputs and endpoints, 16 fine and texture updates, 3,481,569 cells, 6,974,194 ordered triangles, 10,444,707 position values and 20,889,414 material values. This comparison ends before GLB export. Seed 43 has no independent matching Python observation.

**Review status matters.** The initial standard meshes reproduced their earlier digests, with 13 crossing pairs at seed 42 and 10 at seed 43. Both were published locally as `review.glb`. For seed 42, changing the CPU exporter after the initial job produced the following independent revisions. All five reused the decoded pair and had zero GPU stages.

| Revision | Job time | Index reused | Review |
| --- | --- | --- | --- |
| 8,000-triangle preview | 4.345 s | Yes | Overlap |
| Closing, volume sampling | 27.585 s | No, coordinate frame changed | Clean |
| Closing, vertex sampling | 16.582 s | Yes | Clean |
| Solid, planar atlas | 27.138 s | Yes | Clean |
| Solid, PEC atlas | 23.865 s | Yes | Clean |

The four 20,000-triangle revisions matched the corresponding deterministic CPU export hashes. PEC also matched the independent 1,952,008-byte indexed export. The 1240 × 800 timing view and textured PEC result were inspected from actual job tabs.

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Complete -Run session-full02 -KeepProbeOutputs -VolumeRevision -PecRevision -TemporaryOutput
.\scripts\Test-NativeParity.ps1 -WorkerRun session-full02 -TemporaryOutput -DecoderRun decoder01 -StepRun steps01 -Run session02
.\scripts\Test-NativeReplay.ps1 -WorkerRun session-full02 -BaselineRun vae-full02 -TemporaryOutput -BaselineTemporaryOutput
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Complete -Run session-full43-01 -Seed 43 -KeepProbeOutputs -TemporaryOutput
.\scripts\Test-NativeReplay.ps1 -WorkerRun session-full43-01 -BaselineRun vae-seed43-01 -Seed 43 -TemporaryOutput -BaselineTemporaryOutput
```

### Independent narrow-band reconstruction, 2026-12-29 UTC

The Rust `band` result uses the raw seed-42 decoder surface to fit an entire signed field. The separate closest-point check feeds in the recorded shell positions. No recorded points, labels or field samples are inputs to the independent fit. The 30-frame contour capture provides the expected outputs. Replaying the public CLI after the preset was added gave the same numerical comparison as the initial diagnostic.

| Stage | Compared quantities | Differences |
| --- | --- | ---: |
| Closest points at recorded shell positions | 307,710 float32 components | 0 |
| Reconstructed shell | 102,570 positions | 0 |
| Perturbed Delaunay input | 7,521 sites | 0 |
| Inside and outside | 229,080 recorded corners | 0 |
| Signed distance within 1.5 grid pitches | 115,888 values | 0 |
| Dual contour, before and after sheet separation | 152,046 position components and 101,360 ordered triangles at each stage | 0 |
| After trim and 20 smoothing pairs | 101,360 ordered triangles | 0 |
| After trim and 20 smoothing pairs | 152,046 position components | 108,746 |

The fitted graph has 48,160 tetrahedra, 26,054 shell cells, 631 fixed exterior cells and 21,475 free cells. The cut leaves 39,162 solid cells and 7,792 boundary triangles. On this capture, the earlier Solid path had 2,555 changed ordered triangles after cleanup. Smoothing with Narrow band has coordinate RMS error 4.505e-8 and peak error 4.769e-7 in model units. Two independent reference captures differ by 4.298e-8 RMS at that stage. Even those paired captures disagree on 19,998 of 20,000 ordered triangles after reduction. These measurements support agreement through initial contour extraction on this input. They do not establish equivalence of the final GLBs or of other shapes.

Both CLI assemblies below use Narrow band, trim and smooth, midpoint reduction, trilinear volume sampling and PEC. They read the saved raw native VAE output for each seed. All four expanded and indexed files have 20,000 triangles, one component, two embedded 1024 px maps, zero geometry intersections and zero UV overlaps on complete checks. Indexing preserved the rendered pixels in three views of each model.

| Seed | Assembly | Extracted faces | Charts | Indexed vertices | Indexed bytes | Indexed SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 35.213 s | 101,360 | 53 | 12,017 | 1,945,356 | `387e696fda08ce18b6352336d7766a7a82059a46f93e4e065e9bb4438b744068` |
| 43 | 33.767 s | 101,604 | 49 | 11,958 | 1,936,324 | `f12b546a95933d8c01fd34fca77ae36d5aced347a9d5190a29672b37cac82c4f` |

These were idle-priority CPU runs during an isolated CPU trajectory check. Compare quality separately from time. The archived Hybrid seed-42 front, side and rear views gave silhouette IoU 0.9997572, 0.9995952 and 0.9995305 respectively. Mean RGB errors were 1.129000, 0.892265 and 0.858289 per 255, averaging 0.959851. Solid with PEC averaged 0.945160 in its own three-view check. The seed-43 result has no matching archived Hybrid view comparison.

```powershell
.\scripts\Test-ContourReplay.ps1 -TemporaryOutput -TraceRun contour02 -DecoderRun decoder01 -Run band_api01 -CheckOnly
.\scripts\Test-SurfaceReplay.ps1 -TemporaryOutput -WorkerRun vae-full02 -Run band01 -Seed 42 -Contour band -UvMode pec -CheckOnly
.\scripts\Test-SurfaceReplay.ps1 -TemporaryOutput -WorkerRun vae-seed43-01 -Run band43-01 -Seed 43 -Contour band -UvMode pec -CheckOnly
```

The commands use retained local synthetic receipts. Omit `-CheckOnly` and select a new `-Run` to repeat the assemblies with those source captures.

The `band-api03` check passed lint, 153 library tests and 27 focused integration tests. The hidden window exercise checked 37 requested captures and generated four additional previews and a base-color export. It covered Basic and Advanced in the same tab, UI changes without settings loss, 1280 × 840 at 100%, 960 × 640 at 125%, 720 × 560 at 150% and 480 × 360 at 200%. The expanded desktop form now fits the texture selector and the smaller windows retain scrolling.

### Native export timing and inspection, 2026-12-29 UTC

The cold CPU replay `phase-solid01` used the saved seed-42 VAE tensors, Solid, midpoint reduction, volume sampling and PEC. Each interval is a difference between measured boundaries on the same wall clock. The 25 intervals sum to 44,202,702 microseconds. This debug build ran at idle priority alongside a CPU reference job and a headless window check. The numbers describe where that run spent its time.

| Work | Seconds |
| --- | ---: |
| Validate source | 2.199 |
| Index 6,974,194 source triangles | 13.688 |
| Distances, graph cut, contour, cleanup and reduction | 20.722 |
| Pack texture charts | 0.892 |
| Bake materials | 6.185 |
| Encode, inspect, hash and write | 0.516 |

The separate indexing export reproduced the 1,952,008-byte Solid + PEC result. A fresh `inspect --overlaps` checked all 20,000 triangles with 126,693 geometry candidates and 50,742 UV candidates. Both checks completed without a reported intersection or skipped degenerate triangle. The GLB has 11,991 vertices, one welded component and two 1024 px maps.

The desktop check `phase-panel01` passed strict lint, 157 library tests and 28 focused integration tests. Inspection of all 36 archived synthetic GLBs matched the earlier audit, including 16 review results. The largest absolute signed volume difference was 1.11e-9. Six cutout captures included a 720 × 560 layout at 150% and 480 × 360 at 200%. The separate `pair-05` exercise saved 40 hidden window frames, four previews and one texture. Its older BF16 fixture deliberately has 15 crossing pairs. The test read 12 examples, checked the GLB corners and navigation history, and rejected invalid IDs without changing the selection. These tests predate the reduced-surface cache and the combined reservation check.

```powershell
.\scripts\Test-SurfaceReplay.ps1 -TemporaryOutput -WorkerRun vae-full02 -Run phase-solid01 -Seed 42 -Contour solid -UvMode pec -CheckOnly
.\mesh.ps1 --output-format json inspect --glb .\.scratch\tea-caddy-native-pec.glb --overlaps
.\scripts\Test-Reference.ps1
.\scripts\Test-Cutout.ps1
.\scripts\Test-Windows.ps1 -Admission -VolumeRun bf16-full03
```

Set the working directory to the checkout and select its existing Cargo target. The first two commands and the volume test use retained local synthetic assets. For a fresh surface timing choose a new `-Run` and omit `-CheckOnly`.

### Batched attention on the synthetic caddy, 2026-12-29 UTC

The RTX 4090 ran both layouts in each of three rounds, in the order packed then batched, batched then packed, packed then batched. Each timed pair started separate shape and texture processes with the same Turbo seed, weights, fine grid and checkpoint arithmetic. The timer includes both process launches and weight reads. The internal sampler total excludes those costs. Standalone activation capture and CPU verification are excluded from the timings.

| Layout | Pair times, s | Median, s | Median sampler, s | Highest Torch reserve, MiB | Lowest free, MiB | Board readings |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| packed | 71.609, 66.979, 66.517 | 66.979 | 42.379 | 3,218 | 17,369 | 115 |
| batched | 44.651, 42.691, 41.428 | 42.691 | 18.056 | 3,204 | 17,453 | 114 |

The batched median decreased by 36.26% for these two stages. All 96 saved updates matched on replay, as did all 431,008 values at each of the twelve endpoints. The separate instrumented run matched all 66 fine shape and 90 texture activation digests. The supervised session now batches independent query pages. This decision leaves the allocator ceiling, 2,048 MiB reserve and numerical recipe unchanged. Seven other device passes and mesh assembly are outside this comparison.

Use the original private synthetic captures and a new run name to collect fresh timings. The last command rechecks the retained receipts without loading the GPU.

```powershell
$source = @{ TraceRun='steps01'; ConditioningRun='phase01'; CascadeRun='warp-spatial01' }
.\scripts\Test-StreamTrial.ps1 @source -Run batch01 -Layout batched -Operators
$runs = 'batch-series01','batch-series02','batch-series03'
$layouts = 'packed','batched'
for ($i = 0; $i -lt $runs.Count; $i++) {
    foreach ($j in 0,1) {
        .\scripts\Test-StreamTrial.ps1 @source -Run $runs[$i] -Layout $layouts[(($i+$j)%2)]
    }
}
.\scripts\Measure-StreamTrials.ps1 @source -Runs $runs -Layouts $layouts
```

### CUDA sessions with verified host reuse, 2026-12-29 UTC

Two cold native CUDA sessions used the same synthetic caddy PNG, Turbo and the standard 20,000-triangle export. Each ran all nine GPU passes in a single child process and released its context before CPU export. Each row describes a single development build job.

| Seed | Job, s | Worker, s | Fine shape, s | Texture, s | Export, s | Peak Torch reserve, MiB | Lowest free, MiB | Board readings |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 131.032 | 130.790 | 9.560 | 19.677 | 20.385 | 3,206 | 17,487 | 132 |
| 43 | 114.577 | 114.345 | 8.898 | 17.830 | 15.387 | 3,194 | 17,499 | 132 |

Each job read the full 10,338,297,744-byte Turbo file once. The four flow stages each uploaded 640 tensors, totaling 10,337,980,624 bytes. The retained host payload dropped from 7,753,620,672 bytes after structure to 5,169,113,216 bytes after the first shape, 2,584,605,760 bytes after the second shape and zero after texture. Image and decoder weights are separate. No additional reservations were pending. The RTX 4090 guard required 8,862 MiB free before either session, including 2,048 MiB of safety headroom.

Each seed reproduced all 74 outputs of its earlier per-pass BF16 VAE run. Seed 42 also matched the isolated reference for eight inputs and endpoints, 16 fine and texture updates, 3,481,569 cells, 6,974,194 ordered triangles, 10,444,707 position components and 20,889,414 material components. The comparison stops before remeshing. The native and Python GLB hashes differ. Only the native replay is available at seed 43.

The default GLBs required review for 13 and 10 crossing pairs respectively. The seed-42 revisions below reused one decoded source without further GPU work. The vertex and PEC revisions also kept the previous reduced surface. Changing the contour or triangle budget invalidated that surface. All five 20,000-triangle revisions matched their earlier expected digests and passed complete geometry and UV overlap checks.

| Revision | Job, s | Reused index | Reused reduced surface | Crossing pairs |
| --- | ---: | --- | --- | ---: |
| Preview, 8,000 triangles | 4.648 | Yes | No | 10 |
| Closing, volume | 30.328 | No | No | 0 |
| Closing, vertex | 11.853 | Yes | Yes | 0 |
| Solid, planar | 25.686 | Yes | No | 0 |
| Solid, PEC | 7.175 | Yes | Yes | 0 |
| Narrow band, PEC | 18.275 | Yes | No | 0 |

The Solid + PEC revision took 7.009 s inside the exporter. Its indexed copy was 1,952,008 bytes, with 11,991 vertices, two embedded 1,024 px maps and the same SHA-256 as the independent [PEC reconstruction](#adaptive-pec-atlas-on-two-native-decodes-2026-12-29-utc). The test checked each export interval, hidden job tabs, idle release and worker shutdown.

Recheck the retained runs with the final three commands. To generate new data, choose fresh run names and drop `-CheckOnly` from the parity check. A fresh run with `-RequireSharedWeights` needs at least 24 GiB of RAM and Windows commit headroom when the structure stage starts.

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Complete -Run session-fullhost01 -Seed 42 -KeepProbeOutputs -RequireSharedWeights -VolumeRevision -PecRevision -BandRevision
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Complete -Run session-fullhost43-01 -Seed 43 -KeepProbeOutputs -RequireSharedWeights
.\scripts\Test-NativeParity.ps1 -WorkerRun session-fullhost01 -DecoderRun decoder01 -StepRun steps01 -Run host01 -CheckOnly
.\scripts\Test-NativeReplay.ps1 -WorkerRun session-fullhost01 -BaselineRun vae-full02 -BaselineTemporaryOutput
.\scripts\Test-NativeReplay.ps1 -WorkerRun session-fullhost43-01 -BaselineRun vae-seed43-01 -Seed 43 -BaselineTemporaryOutput
```

### Checkpoint recovery and provider clients, 2026-12-29 UTC

Both interruptions used the same seed-42 synthetic caddy in the supervised session. Each retry ran in a fresh worker. The profile retained only committed steps. Elapsed times below come from the provider jobs and exclude time between attempts.

| Interruption | First job, s | Saved step | First resumed step | Remaining blocks | Remaining bytes | Retry, s | Retry outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Structure | 22.909 | 2 | 3 | 510 | 5,242,880 | 22.181 | Cancelled after step 3 |
| Texture | 72.151 | 1 | 2 | 330 | 18,964,352 | 94.048 | Finished with the original review flag |

The early test cancelled both jobs without publishing a GLB. The texture test interrupted the fourth sampler after seven GPU passes. The original test expected the image seed in the texture checkpoint. The public sampling schedule uses seed 43 for texture on this job. After fixing the test to read the stage seed, `-ContinueCancelled` verified the existing cancelled record and resumed it. No replacement initial generation was needed.

The texture retry reran image encoding and the three preceding decoders. It skipped completed structure and shape sampling. The same child ran all six GPU passes including the resumed texture sampler and its decoder. The step-12 texture SHA-256 was `ea553956174476eb96b711bf61d3a10984d91a0b0134e0b4c20a8564678e9530`. The standard GLB matched the uninterrupted run at `7169297e0f90cfe8f912d359f4034945cf2ef919b03dd58c7ab33b57d27c8ed2`, including the 13 crossing pairs.

Teamy AI submitted the same image through its local Mesh provider and exported the same 3,247,448-byte GLB. The AI job took 119.740 s and Mesh recorded 119.182 s. The Rust `local_job` example submitted the indexed Solid + PEC GLB to an inspection worker. Its CLI record showed one item and 1,952,008 bytes in 90 ms. Both tests used private application profiles. Neither client loaded model weights.

Use a fresh run name for each command. Only pass `-ContinueCancelled` with the original run name if the test stopped after cancellation and before creating a retry. Set `$ai` to the trusted local Teamy AI executable. The last command needs the previously completed synthetic session.

```powershell
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Resume -Seed 42 -Run retryStructure01
.\scripts\Test-NativeWorker.ps1 -Backend native-cuda-session -Mode Resume -Seed 42 -ResumeTexture -Run retryTexture01
.\scripts\Test-AiClient.ps1 -TeamyAi $ai -WorkerRun session-fullhost01 -Run sessionHandoff01 -Generate
```

### Synthetic cutout to textured GLB, 2026-12-29 UTC

The PowerShell test draws its own 480 × 480 opaque bottle on a plain cream background. Studio and the standalone CLI agreed on the cutout using the bottom right corner, tolerance 8 and feather 28. There were 186,157 removed pixels and 86 softened pixels. The original remained unchanged. The selected transparent PNG had SHA-256 `eb10770e7e18bb3eabfce65a4da5e69c8137cb2771d968d88b76f43af404b988`.

Only the saved PNG went into the first cold, seed-42 Turbo session. The test used Iterate, Solid, volume material sampling and PEC. One child completed all nine GPU passes. It read the Turbo file once and used retained host weights for the other three samplers. The highest Torch reserve was 3,186 MiB. Of 130 board readings, the lowest free memory was 17,507 MiB. No pending reservations were observed. The job took 115.102 s, including 22.574 s for GLB export. This excludes fixture creation, cutout and subsequent inspection.

The first GLB was 3,316,588 bytes. The indexed copy was 1,766,120 bytes with 11,548 vertices, 20,000 triangles, one welded component and two embedded 1,024 px maps. Reopening that copy and checking all faces found zero crossings in 126,985 tested geometry pairs and zero overlaps in 51,043 UV pairs. The indexed SHA-256 was `28c3f9fdecfa71a3dc60ba2e344d48b8d96d985bd623bdb29d66c50a37b6fa34`.

A second cold run in another private profile took 109.893 s, including 22.146 s for export. It matched both occupancy masks, the generated GLB and the indexed GLB byte for byte. It used a single read of the Turbo file, with a 3,188 MiB peak Torch reserve and 17,505 MiB minimum free across 130 board readings. The test checks these four file digests for this source and seed.

Six diffuse views at 60° intervals showed the cap and drop emblem, along with extra cyan and gold markings on the sides. The emblem faces roughly 300° in this model. A clean topology check says nothing about reconstruction of the unseen surface. No isolated tensor comparison was made for the bottle.

```powershell
.\scripts\Test-Cutout.ps1 -Bottle -Generate -Seed 42 -Run bottle01
.\mesh.ps1 gui --image ".\.scratch\cutout-bottle01\bottle transparent.png" --glb .\.scratch\cutout-bottle01\indexed.glb
.\mesh.ps1 preview --glb .\.scratch\cutout-bottle01\indexed.glb --yaw 300 --pitch 5 --texture-filter bilinear --samples four --shading diffuse --output .\bottle-front.png
```

Use a new run name and output path for each reproduction. Omit `-Generate` to stop after the hidden cutout and selection checks without starting a worker.

### Sparse grid limits on new drawings, 2026-12-29 UTC

The caddy here is a flat illustration drawn by the test. It is independent of the stored three-dimensional reference fixture. The table records input cells for the two shape samplers. No precision, threshold, budget or mask exception changed between drawings.

| Drawing | Seed | Coarse cells | Fine cells | Outcome |
| --- | ---: | ---: | ---: | --- |
| Shaded bottle | 42 | 1,644 | 7,656 | Textured GLB |
| Wide illustration | 42 | 5,286 | — | Above coarse limit of 3,269 |
| Tall illustration | 42 | 2,716 | 13,854 | Above fine limit of 13,422 |
| Tall illustration | 43 | 3,268 | 15,573 | Above fine limit of 13,422 |

The two seed-42 controls use explicit `-CheckGridLimit`. They verify the digest of the last saved grid and every completed GPU pass. The coarse case stopped after the structure decoder at 31.771 s. The fine case stopped after the cascade decoder at 42.818 s. Its retained volume showed a broad flat panel behind the caddy. Both return the [typed error](contract.md#submit-and-observe), leave the output folder uncreated and preserve the original revision when selecting an input. The failure report is checked at 1,280 × 800 at 100% scale and 480 × 360 logical points at 200% scale. Seed 43 was an earlier trial of the tall drawing.

```powershell
.\scripts\Test-Cutout.ps1 -CheckGridLimit -Run wide-limit01
.\scripts\Test-Cutout.ps1 -Tall -CheckGridLimit -Run tall-limit01
```

The first bottle test also exposed a stale worker label in a screenshot taken immediately after an external start. Capture now refreshes job and worker state before drawing the selected frame. The hidden window test includes both start and stop, with the receipt checked against the selected worker. It captured 32 frames, independently of the cutout runs, and completed with no visible windows.
