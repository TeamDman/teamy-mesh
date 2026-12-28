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
