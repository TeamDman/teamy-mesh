# Kandinsky3D in Teamy Mesh

Kandinsky3D is a second, explicitly selected image-to-3D family. Existing sessions default to TRELLIS.2. A selection changes the model, conditioning, generation settings and compatible worker together. TRELLIS presets, triangle count, maps and exporter settings survive a round trip through the other profile. There is no automatic fallback to another model or Python.

## Use the studio

If your installed `teamy-mesh` predates Kandinsky3D, launch this checkout with `./mesh.ps1 -Preview` in PowerShell 7.4 or later. That keeps new jobs and worker records in a separate persistent profile the older executable will never try to read. For the CLI examples below, run `$launcher = (Resolve-Path ./mesh.ps1).Path` and `$mesh = { & $launcher -Preview @args }` in the repo root to stay in the preview profile. [Launcher and path setup](../README.md) covers the one-time configuration.

In Studio choose a transparent PNG and select **Kandinsky3D** under Model. **Prepare input** shows the white 1,024-pixel conditioning canvas while keeping the original transparent image in the sidebar. If the source changes after preparation, generate stops before adding a job. Review the file and prepare it again. Select **Geometry only** for a bare indexed GLB, or **Textured** for the same shape pipeline followed by six-view albedo and metallic-roughness generation. The default target is 600,000 triangles. Cleanup can remove a few more. Each new job owns its source snapshot and revision directory.

In **Setup**, choose the cache folder, check files, check GPU and start the worker. Return to Studio and generate. Stop the selected worker before switching families. Studio, the CLI and a local Rust client share the same queue and model owner. Jobs displays counters, checkpoint state and cancellation. A review flag keeps the result inspectable under `review.glb`. The preview supplies neutral shading when a file has no material. Export preserves the original GLB bytes.

For a quicker decision on the shape, choose **Geometry only** first. On a successful geometry revision in **Jobs**, **Add textures** uses its exact saved triangles with the original image and seed. It runs just the texture pipeline, including charting, views, the three neural stages and baking. The new revision keeps separate checkpoints and outputs. **Run again** starts a full generation from the shape job. On the textured revision, **Redo textures** creates fresh maps for the same shape.

### Local build

Use a dedicated PowerShell 7.4+ process with an assigned Cargo target, a writable temporary directory, the Windows MSVC toolchain, CUDA 12.8 and LibTorch 2.11.0 CUDA. See [native prerequisites](native.md). This command only changes that shell and builds local binaries. Keep the native executable beside the desktop binary. Direct native commands also require the LibTorch environment.

```powershell
. .\scripts\Use-MeshTorch.ps1 -Cuda
$env:TEAMY_MESH_BUILD_WARP = '1'
cargo build --offline --locked -j2 --bin teamy-mesh
cargo build --offline --locked -j2 --bin teamy-mesh-native --no-default-features --features native-encoder
$desktop = Join-Path $env:CARGO_TARGET_DIR 'debug\teamy-mesh.exe'
$launcher = (Resolve-Path ./mesh.ps1).Path
$mesh = { & $launcher -Preview @args }
$native = Join-Path $env:CARGO_TARGET_DIR 'debug\teamy-mesh-native.exe'
```

The ordinary desktop binary performs image preparation, rendering, unwrapping, baking, GLB inspection, preview, export and client operations without LibTorch. Neural passes, surface extraction and reduction run in the Rust worker with CUDA kernels enabled.

### Model cache

Supply a single local directory containing `encoder/`, `geometry/` and optionally `texture/`. The [28-file manifest](../reference/kandinsky/artifacts.json) gives exact repository IDs, revisions, names, byte counts and SHA-256 hashes. Keep the internal paths relative to each component. The combined size is 45,136,006,001 bytes. Mesh reads the existing files in place. The model commands never fetch files or collect credentials.

| Component | Pinned checkpoint | Revision |
| --- | --- | --- |
| Encoder | [DINOv3 ViT-H+/16](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) | `c807c9eeea853df70aec4069e6f56b28ddc82acc` |
| Geometry | [Kandinsky3D-geo](https://huggingface.co/ai-forever/Kandinsky3D-geo) | `a01e741b3367179a23bef6a338518fc059aca212` |
| Texture | [Kandinsky3D-tex](https://huggingface.co/ai-forever/Kandinsky3D-tex) | `2dfe28d9346aa33184d0e73b3971548b7834427e` |

The gated ViT-H+ license is separate. TRELLIS's ViT-L encoder is incompatible. Keep authorized model snapshots, the source image and generated results local. Never give the reference container access to a credential directory. See [third-party notices](../reference/kandinsky/NOTICES.md).

## Job contract

In the following examples, set `$cache`, `$image` and `$out` to local paths. `model profiles` describes supported models independently of live worker readiness. Size checks are inexpensive. `--verify` streams all selected bytes and validates their hashes. Each native weight load verifies the exact header, tensor extents and file digest again.

```powershell
& $mesh model profiles
& $mesh config set --kandinsky-root $cache
& $mesh model kandinsky-check --verify
& $mesh model kandinsky-capacity --native --component geometry
& $mesh model kandinsky-capacity --native --component texture
$preview = & $mesh --output-format json model kandinsky-prepare --image $image | ConvertFrom-Json
& $mesh worker start --backend native-kandinsky --capacity 2
$job = & $mesh --output-format json job submit --model kandinsky3d --image $image --expect-sha256 $preview.source_sha256 --seed 42 --triangles 600000 --kandinsky-output textured --output $out | ConvertFrom-Json
& $mesh --output-format json job status --id $job.id
& $mesh --output-format json job result --id $job.id
```

`--expect-sha256` is optional. Rust clients can call `Client::submit_verified(request, &report.source_sha256, &scope)` to bind a submission to a previous preview. Mesh checks the exact input bytes that will be staged.

Use `job cancel --id <id>` while active. `job retry --id <id>` creates a new job with the saved specification and checks the original recovery chain. If a checkpoint is damaged, validation stops the retry. Use **Start over** (**Restart textures** for a texture revision) on a failed or cancelled job or `job retry --fresh --id <id>` to generate from its retained input and settings with no prior intermediates. This leaves the old files intact. SDK clients use `Client::retry_with_mode` with `RetryMode::Fresh`. `worker stop` releases the selected worker. The SDK uses the same selections.

On a successful geometry-only job, run `job texture --id <id>` with the native Kandinsky3D worker running. In Rust use `job.can_add_textures()` and `client.add_textures(&job.id, &scope)`. Check the new job's `geometry_source.id` and `geometry_source.sha256` to find the original. The worker validates the internal bare GLB and compares ordered triangle coordinates and winding before publication. UV seams may duplicate vertices. The external export can be moved without changing the internal mesh. Retrying a failed texture revision reuses its shape and valid checkpoints. A fresh retry keeps the original shape and image but starts a new texture checkpoint chain. For an entirely new shape, submit the image again. A second concurrent resume of the same chain is rejected while the first is queued or running.

```rust
use teamy_mesh::sdk::{Client, KandinskyOutput, KandinskySettings, ModelProfile, Request, Settings};
use teamy_cancellation::CancellationToken;

fn enqueue(image: &std::path::Path, out: &std::path::Path) -> eyre::Result<()> {
    let client = Client::local()?;
    let settings = Settings {
        profile: ModelProfile::Kandinsky3d,
        kandinsky: KandinskySettings {
            output: KandinskyOutput::Textured,
            triangles: 600_000,
        },
        seed: 42,
        ..Settings::default()
    };
    CancellationToken::new().with_scope(|scope| -> eyre::Result<()> {
        let request = Request::generate(image, settings).with_output(out);
        let job = client.submit(request, &scope)?;
        let _snapshot = client.status(&job.id)?;
        Ok(())
    })
}
```

The provider model ID is `kandinsky3d`. The request carries `settings.profile` and `settings.kandinsky.{triangles,output}`. The finish value is `geometry` or `textured`. Explicit TRELLIS parameters, mismatched workers, unrecognized profiles and missing required weights are errors. The range is 1,000 to 1,500,000 triangles and a nonnegative signed 32-bit seed. The standard output fields include `id`, `state`, `stage`, `elapsed_ms`, `progress` and `stage_progress`. Stages with known totals report raw byte counts and item counts separately. Rate and ETA use measured work. A resumed stage records the earlier step separately from new work.

Automated UI operation uses the same actions as the live window. To inspect the selection without changing focus, use a private `TEAMY_MESH_HOME` in a separate shell.

```powershell
$window = & $mesh --output-format json window open --headless --image $image --width 1260 --height 810 | ConvertFrom-Json
& $mesh studio settings --window $window.id --profile kandinsky3d --kandinsky-output textured --seed 42
& $mesh studio prepare --window $window.id
& $mesh studio navigate --window $window.id --page viewport
& $mesh window capture --id $window.id --output (Join-Path $out 'conditioning.png')
& $mesh window close --id $window.id
```

## Stages and recovery

The model is offloaded one stage at a time. The worker releases each CUDA lease after the stage. The native desktop path requires the qualified 24,564 MiB device class, game and compute activity checks, the shared GPU lease, pending reservation accounting, a cold setup allowance of 1,662 MiB, a 1,024 MiB driver allowance and a 2,048 MiB safety floor. The native allocator ceilings are 6,144 MiB for DINO and 12,240 MiB for geometry and texture. A cold full-size stage therefore requires 16,974 MiB free plus other reservations. Mesh never assumes a background application can be unloaded. Free RAM and Windows commit must both preserve 6 GiB of headroom. A job stops before an unsafe load or on a failed live guard.

The original job keeps private stage outputs under `kandinsky-v1`. Each completed stage records a new attempt ID, the parent receipt digest and the ordered output identities. CPU and CUDA readers validate the bounded little-endian arrays and digests. A checkpoint ties a sampler to its input and seed. Geometry updates save every five steps. Texture saves step 5, 10 and 15 before the separate final sheet decode. Interrupted attempts keep their latest complete checkpoint. A retry cannot silently substitute changed input, settings or a different family. Setup shows the active job directory under **Local job history**. Setting an output folder writes a second GLB and preserves the private copy in the profile. The measured textured caddy kept 815,502,306 bytes (778 MiB) of stage files under `kandinsky-v1`, including 448,021,588 bytes for its detail surface. Larger shapes and interrupted attempts can occupy multiple GiB. No automatic pruning is performed.

For single-stage verification, choose a fresh folder per output. Use `model <command> --help` for the complete flags. The individual texture commands accept independent reference arrays. Such inputs carry `seed_bound: false` in the report. The worker requires the native seed chain.

| Program | Command after `model` | Operation |
| --- | --- | --- |
| Desktop | `kandinsky-prepare` | Alpha crop, white canvas, foreground tokens |
| Native | `kandinsky-encode --cuda` | DINOv3 ViT-H+ coarse and detail conditions |
| Native | `kandinsky-sample --stage coarse` | 50 FP16 transformer updates |
| Native | `kandinsky-decode --stage coarse --field --surface` | 512³ implicit surface |
| Native | `kandinsky-anchors` | 32,768 sampled anchors and normalization |
| Native | `kandinsky-sample --stage detail` | 30 sparse detail updates |
| Native | `kandinsky-decode --stage detail --field --surface` | Sparse 1,024³ features and 2,048³ field queries |
| Native | `kandinsky-finish` | Boundary detection and loop repair, GPU quadric reduction, orientation, cleanup and bare GLB |
| Desktop | `kandinsky-unwrap` | Bounded normal-cone atlas with indexed seams |
| Desktop | `kandinsky-render` | Six 512² orthographic views and aligned cutout |
| Native | `kandinsky-texture --phase encode` | BF16 VAE posteriors and seeded diffusion input |
| Native | `kandinsky-texture --phase sample` | 28 transformer blocks and 20 Euler steps with separate material guidance |
| Native | `kandinsky-texture --phase decode` | Two 1,536 × 1,024 sheets |
| Desktop | `kandinsky-bake` | Inverse projection, conflict ownership, seam-aware fill and two embedded 2,048² PBR maps |

The texture sampler shares the same BF16 parameters between both guidance branches. It packs the first 18 blocks and shared tensors on the GPU, converting the original FP32 parameters to BF16 one tensor at a time. It reads each of the remaining 10 blocks through digest-verified file handles that deny writes and deletion on Windows. Both paths use the same conversion. No forward pass starts until the checksums match. The decoder only starts after sampling releases its weights and allocator cache.

In **Setup → Texture memory**, choose **Auto** (default) or **Stream** while the worker is stopped. The corresponding CLI is `config set --texture-cache auto` or `config set --texture-cache stream`. Auto can keep the remaining 10 BF16 blocks in 4,531,568,640 bytes of spare system memory. Admission requires at least 12 GiB of available physical RAM and commit after the reservation. A reading below 10 GiB releases the cache for the rest of that sampling stage. The normal 6 GiB guard still applies. Stream converts those same blocks from the pinned files at each step. Neither policy changes the GPU layout, precision or number of updates.

Cold loads still require three consecutive admissible samples under the shared GPU lease. `utilization_percent` is telemetry. There is no utilization cutoff or extra wait for a prior reading to expire. `room_for_cold_start` requires enough free VRAM after all charges and a null `blocker`. The possible blockers are `game`, `unverified`, `compute` and `wsl`. If Mesh cannot read the GPU inventory, the check fails. TRELLIS.2 uses the same [GPU admission rules](native.md#gpu-admission).

At 20,073 MiB free, 34% utilization and zero pending reservations, an otherwise eligible native geometry stage has room for its 16,974 MiB budget. With only 16,973 MiB free it defers even at zero utilization. A capacity reading never grants the lease or overrides the host RAM and commit checks.

## Synthetic replay

The [isolated reference guide](../reference/kandinsky/README.md) describes the exact source, environment and reference stage inputs. To exercise the native public entry point with the pinned synthetic caddy, set `$caddy` to that PNG and set `$desktop` to the path of the built `teamy-mesh.exe`. The test requires the executable path, even if normal CLI calls use the preview launcher. It runs in a separate test profile.

```powershell
.\scripts\Test-KandinskyNative.ps1 -Executable $desktop -Cache $cache -Caddy $caddy -Finish textured
```

Use `-ThroughStudio` for an invisible Studio window that selects the model on its own tab, prepares the image and submits through `studio generate`. It saves application-only captures during sampling and checks the final Studio export against the job receipt. The alias `-Caddy` selects the same input as `-Fixture`. The only accepted images are the checksum-pinned caddy and the transparent bottle produced by [Test-Cutout](../scripts/Test-Cutout.ps1).

```powershell
.\scripts\Test-KandinskyNative.ps1 -Executable $desktop -Cache $cache -Fixture $bottle -Seed 137 -Triangles 20000 -Finish textured -ThroughStudio
```

Use `-CancelAfter coarse`, `-CancelAfter detail` or `-CancelAfter texture` to exercise automatic retry after a durable checkpoint. The test selects a fresh profile, records progress and a hash-checked result, and stops only the worker it started. On a guard failure it prints the exact `-RetryRoot` and `-RetryId`. Review the current capacity before retrying.

To test a geometry revision, start with `-Finish geometry -ThroughStudio`. Pass that successful job's root and ID as `-RetryRoot` and `-RetryId` with `-Finish textured -AddTextures -ThroughStudio -CancelAfter texture`. The script checks that the original is unchanged, that the revision refers to its digest and that no shape pass ran. Omit `-ThroughStudio` to test `job texture` directly. Use `-TextureCache stream` to force streaming.

Specify the same `-Finish` and `-Triangles` arguments on retry. If the run stopped before the chosen cancellation stage, pass `-CancelAfter` again to wait for a new checkpoint in that stage. Add `-Fresh` to repeat a terminal job from its original inputs without loading a checkpoint. A cold replay checks for seven geometry passes, ten passes for a complete textured generation or three for a texture revision from a retained shape. The JSONL logs include worker private bytes, free physical memory and free Windows commit, all in MiB, along with the public job snapshot counters.

## Qualification on a synthetic caddy

The replay input is the pinned transparent caddy PNG at seed 42. Its SHA-256 is `5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9`. The tests used an RTX 4090, CUDA 12.8 and LibTorch 2.11.0 on Windows. The Python oracle ran inside a separate offline rootless Podman container. All model, input, output and tensor files remain local.

### End-to-end native replay

A fresh 600,000-triangle textured submission through the desktop CLI and a private native worker ran all ten GPU stages without restoring intermediates. It took 740.603 s from the job timer through publication, including 734.066 s in the generator. The geometry stages took 563.9 s and the texture stages 170.1 s. Sparse detail sampling took 461.1 s and texture diffusion 117.6 s. Auto retained up to 3,625,254,912 bytes in host RAM, with 137 block hits. Sampling read 57,097,764,864 deferred FP32 bytes and uploaded 90,631,372,800 BF16 bytes. Timings include loading and device transfers.

| Native measurement | Result |
| --- | --- |
| Texture-free GLB SHA-256 | `d8d0c5c3d9fcb2f737a525ba2c69e99b58f6c43665e37e04a6fd4f2b3379003b` |
| Textured GLB SHA-256 | `5881a71a722811e167dd51e397195e0e0578e9561db2620e47a87d9b08a4a36e` |
| Textured GLB | 20,630,348 bytes, 599,996 triangles, 349,382 vertices including UV seams |
| Topology | One component, 299,998 welded vertices, zero open or nonmanifold edges, winding conflicts or degenerate triangles |
| Materials | Two embedded 2,048 × 2,048 maps, base color and metallic-roughness |
| Overlap audit | 3,859,463 geometry pairs and 1,735,594 UV pairs tested, zero intersections and no review flags |
| Peak CUDA reservations | Detail sampling 11,250 MiB, detail decoding 10,382 MiB, texture sampling 9,940 MiB, texture decoding 10,130 MiB |
| Lowest recorded board headroom | 9,831 MiB free, with no other reservations at that sample |
| Windows samples | 227 records, up to 19,966 MiB worker private memory, at least 32,670 MiB free physical RAM and 11,507 MiB available commit |

The job uses a staging directory for each private attempt. The ordinary public job and GLB paths remain independent of the reference traces. These timings describe one run on a 24 GiB RTX 4090. They are not speed or memory guarantees for other shapes.

### Generating the shape first

With a separate profile, a fresh Studio submission in **Geometry only** mode took 570.656 s, including 566.134 s in the generator. The resulting 599,996 triangles had no review flags. All seven GPU passes ran and the GLB was byte-identical to the texture-free intermediate from the full run. The largest CUDA reservation was 11,250 MiB and the lowest observed board headroom was 9,802 MiB.

In Studio, **Add textures** kept that GLB and started a separate revision. The test requested cancellation after the fifth texture step had been saved. It stopped at 75.976 s with six steps computed and five durable. **Retry** verified the shape, UV layout, six views and view encoding, resumed from step 5, and finished in 109.766 s. Only texture sampling and decoding used the GPU on retry. The textured GLB matched the uninterrupted run byte for byte, including both 2,048 px maps.

**Redo textures** started a new revision from the same geometry digest without restoring any texture stage. All three texture GPU passes ran. The 149.019 s Auto run took 90.169 s for sampling, read 9,063,137,280 bytes of deferred FP32 blocks, used at most 4,531,568,640 bytes for cached BF16 blocks, and logged 190 cache hits. It uploaded 90,631,372,800 bytes and produced the same GLB. These byte counters describe transfers across the run, independent of the 10,128 MiB peak CUDA reservation.

The CLI repeated the same operation with `job texture` and `config set --texture-cache stream`. The new revision ran all three texture passes in 239.879 s overall, including 183.819 s of sampling. Stream read 181,262,745,600 deferred FP32 bytes, retained no block cache and uploaded the same BF16 byte count as Auto. Its final GLB also matched. At the first saved texture checkpoint (step 5), Windows reported 19,080 MiB of private worker memory for Auto and 12,765 MiB for Stream. These are single observations on one host. The number of bytes read through file handles does not measure physical disk traffic.

### Second synthetic input

The transparent bottle from the cutout fixture (`eb10770e7e18bb3eabfce65a4da5e69c8137cb2771d968d88b76f43af404b988`) used seed 137 and a 20,000-triangle target through a headless Studio window. After 546.342 s, a guard stopped the job before texture sampling. Windows reported 22,002 MiB of available commit against a 22,528 MiB requirement. A later retry verified ten saved stages and ran only texture diffusion, decoding and baking. That attempt took 196.093 s, including 174.855 s of sampling.

The 3,099,592-byte GLB (`adebaebd92bea4413f8f58cc26ecb0fd1e5234e3bdf88ef9e133efc4f802181d`) had 19,944 triangles in one component, 9,974 welded vertices and two 2,048 px maps. The audit tested 137,218 geometry pairs and 51,489 UV pairs. It found no intersections, collapsed UV triangles or other review flags. A thin rim across the droplet motif remained visible under lighting and in the normal view. The albedo alone lacked this line. Passing topology checks cannot guarantee that predicted relief aligns with the painted detail.

A later Studio run started with a new profile, the same transparent bottle, seed and triangle target. It ran all ten GPU stages without restoring any prior work. It took 698.400 s overall, including 698.135 s in the generator. The peak CUDA reservation was 11,246 MiB. The lowest sampled board headroom was 9,597 MiB. The GLB matched the recovered result byte for byte.

### Interpreting the comparisons

Linux chooses Flash attention by default. Windows uses efficient scaled dot-product attention. Changing the kernel can alter downstream values. The default Linux run supplies the conditioning and geometry handed to each diagnostic stage. For numerical comparisons the isolated oracle can select efficient attention for that stage alone. The table distinguishes the two runs. An exact result refers to the named outputs at the named boundary with the same input, seed, precision and kernel. It does not imply that two independent end-to-end generations have identical meshes or textures.

| Boundary | Measured comparison |
| --- | --- |
| DINOv3 ViT-H+ | 22 of 22 controlled tensors matched exactly. Against Linux Flash, the first difference was attention. Cosine similarity was 0.999993 for detail and 0.999996 for coarse features. |
| Coarse transformer | All 239,072 final latent values matched in the controlled replay, including a checkpoint restart. |
| Coarse implicit field | All 3,016,436 values matched. The paired surface had 752,644 vertices and 1,505,284 faces. Shift, scale and all 32,768 sampled anchors matched. |
| Detail transformer | The controlled replay matched at step 1, 2, 15, 30 and on all 4,194,304 final latent values. |
| Detail decoder | The controlled field matched across 84,135,435 queries. The indexed 12,027,040 vertices and 24,054,076 faces also matched after sparse boundary repair. |
| Reduction | Starting from the same 24,054,060-face reference surface, vertex and face payloads matched at every measured round (0, 1, 2, 4, 8, 16, 32, 64 and termination at 65). After cleanup and export-axis conversion all 300,002 positions and 600,000 indexed triangles matched byte for byte. |
| Six-view conditioning | With the same reference mesh the aligned source matched. Two silhouette pixels differed from Blender across 1,572,864 pixels. Cosine similarity exceeded 0.99989 for position, depth, normal and viewing cosine. |
| Texture encoder | With the canonical views the 13 traced tensors matched, including both diffusion inputs. |
| Texture sampler | All 20 step hashes matched efficient attention across a restart after step 1. Against the default Flash run, 67,599 of the first 786,432 values differed and cosine similarity was 0.999999707. |
| Texture decoder | Each of the two 1,536 × 1,024 RGB sheets matched all 4,718,592 values for the same final sampled state. |
| Inverse projection | On the same reference atlas, views and maps the face IDs, observation mask and all 12,582,912 position values matched. Mean absolute error was 2.21 × 10⁻⁹ across 20,971,520 merged channels. Of the 12,619,550 directly observed byte channels, 18 differed by one. |
| Seams and fill | Both paths filled 12,501 local texels and 54 using the mesh graph. Across all five output channels, 192 of 20,971,520 bytes differed. The sum of absolute byte differences was 225. |

### Reproducing the reduction comparison

[The reduction test](../scripts/Test-KandinskyReduction.ps1) compares both hashes at each snapshot, then re-reads both final arrays on each side. Use the original default detail decode, reduction and repair probes as described in the [reference instructions](../reference/kandinsky/README.md#boundary-and-reduction-checks). The reference tests an iteration limit of 512 for the terminal snapshot. The native pipeline reached the target after 65 accepted rounds.

The initial implementation allowed the compiler to choose which terms to fuse in the quadric cost calculation. In the first round only 48 of 11,280,590 positions differed when compared as an unordered multiset, but the changes affected later collapses. Explicit FP64 multiply and fused multiply-add ordering now preserves the reference rounding at both optimized and fallback positions. The comparison above uses this ordering, with no change to geometric tolerances, precision or the requested face budget.

### Capturing an intermediate mesh

With the same synthetic detail tensors, use `-Stage geometry -Part reduction -DecodeTrace $decode -CaptureRound 1` on the isolated reference and `model kandinsky-finish --surface $detail --triangles 600000 --output $newDirectory --capture-round 1` on the native executable. Both write `round_1_vertices` and `round_1_faces` as raw triplets with JSON checksums in model coordinates before cleanup. The reference uses the requested iteration limit. Native capture counts accepted rounds and reports an error if the reducer stops earlier. A first-round snapshot can exceed 380 MiB on each side. Use `--trace` for hashes alone. Studio never requests these extra files.

### Mesh processing differences

The Rust implementation constructs its own projected and conformal charts with a skyline packer. The above inverse projection comparison uses the reference atlas to isolate baking. Atlas coordinates, texture bytes and the final GLB can differ when generated independently. On the 599,996-face native caddy, the native atlas covered 1,945,592 texels without collapsed UV triangles. The orientation pass sampled 4,194,304 ray pairs on the separate reference surface and kept the single connected patch. On a separate set of four open solids, all vertex and face arrays matched the pinned CUDA reference byte for byte. The square, triangular, reversed and concave openings had 4, 3, 4 and 5 singleton edges. Mesh closed each one and reversed all six faces of the inward-facing pyramid. Each export was a single outward-facing solid with zero remaining boundary edges or overlaps. Replaying the native caddy through the boundary pass found zero singleton edges and retained its geometry GLB hash.

The native boundary pass transfers only singleton edges and relevant neighborhoods. It splits closed cycles at repeated vertices and leaves unmatched branches unresolved. Projected caps use principal axes and ear clipping. Each cap must have nonzero triangle areas, matching oppositely directed edges and an available vertex budget. The native implementation refuses existing interior chords and limits every incident fan to 256 faces for the GPU reducer. A balanced cap or a checked, quantized center fan can handle some failed projections. At most 1,048,576 boundary edges and 8,388,608 incident entries are examined. These bounds and the triangulator can differ from upstream on complex openings. The `holes` field of `model kandinsky-finish` reports the attempted cycles, cap types, added triangles and unresolved edges.

### Controlled output identities

The hash input for a tensor is its contiguous little-endian payload. These fingerprints diagnose the first diverging stage. They do not identify exported GLB bytes.

| Payload | SHA-256 |
| --- | --- |
| Coarse latents | `8d4ccd4c6d00a1a3e8d351ce9a8bb1c2032b46d0ecbe45c47e73e6b13c9b385a` |
| Coarse field | `dba68a9a6a2a20a613da4b12b9a5ea123c8e3afa797435fad6a6de30b6f00002` |
| Coarse anchor array | `daadc56a267fcaefa58cc8901595a32b99f58516a02f3f26185f4a4ec7769420` |
| Detail latents | `4f5a05e5d155e1233743e3d77490e4299f7f636995b33684e278b37e2e084324` |
| Detail field | `dea595f6e5e727bd08a5774fe706065ce0f998634542b7373d2f4dc1abd26e5c` |
| Detail vertices | `dbbf45565e2eeff498349d1bd96f1cf76438d66e1aa4d61dda5a2cd7e90d88be` |
| Detail faces | `378312a72345e1646c84cb608d70e6af7d1296031f5fc395148c24f00b77b81d` |
| Reduced vertices before axis conversion | `af68952d1a21729a41e91b098f7bc85ec47c5bcc12d4fb66aac0281e324f64bd` |
| Cleaned export vertices | `8f05805723743b8468f0b18dc1b106d9a0f448e13c20759ffd7686540281942f` |
| Cleaned export indices | `74d88f6416b85b9d489fdb3d4d46c580cd118c5f419f19c671316df16e9d9451` |
| Texture step 20 | `c1e9223b3a079bfcbc7d2c45578c6230a8646181df3535bf13ee381887afac71` |
| Albedo sheet | `957c1fa3aa18fe0b0c550c3093d1688afb2a11ff7663a3c9d12f9be11bf1a826` |
| Material sheet | `a459a92235a1c92f10f2ceffc34c69ec383426abc78220ff494f827ac66381c1` |

### Separate performance measurements

The default Linux geometry phases took approximately 29 s for the encoder, 65 s for coarse sampling, 29 s for coarse decoding and anchors, 314 s for detail sampling, 43 s for detail decoding and 13 s for repair. Its sampled peak reservation reached 15,176 MiB during detail decode. With streamed weights the native detail decoder took 23.8 s, reserved 10,382 MiB on the controlled input and left at least 10,710 MiB free at the recorded board samples. The controlled field, vertices and faces retained their exact hashes.

The reference texture stages took approximately 530 s for xatlas, 14 s for the Blender views, 377 s for both texture sheets including model loading and 118 s for projection and baking. The reference texture model reserved up to 11,574 MiB. The native sampler with a resident prefix took 66.7 s to load weights and replay steps 16–20, peaked at 9,940 MiB reserved and matched all 786,432 final latent values. Decoding reserved 10,128 MiB. These measurements are separate stage runs. Loading, warm caches, atlas construction and checkpoint reuse affect elapsed time.

### Comparing texture memory policies

The paired test below used the same earlier native caddy conditioning and saved step 15 on Windows. Both modes loaded and ran steps 16–20 under identical GPU limits. Each reported 22,657,843,200 bytes uploaded for deferred blocks and a 9,940 MiB CUDA peak. Minimum sampled uncommitted board capacity was 11,151 MiB for both. All 786,432 final latent values matched between runs and with the original native finish (`07ade244cb0ca99345005714923d1bf132bea97db72ce21c462f7755f2c32ad5`). This input is independent of the controlled Linux comparison.

| Policy | Elapsed including load | FP32 bytes read for deferred blocks | Peak BF16 cache bytes | Block hits |
| --- | --- | --- | --- | --- |
| Stream | 64.496 s | 45,315,686,400 | 0 | 0 |
| Auto | 45.603 s | 9,063,137,280 | 4,531,568,640 | 40 |

To reproduce with an existing native texture encoding and checkpoint, set `$encoded` to the encoding directory, `$sample` to its matching sampling directory, and `$new` to a fresh directory for each run. Use a stopped worker in a private profile. Change only the policy and destination between measurements.

```powershell
& $mesh config set --texture-cache auto
& $mesh --output-format json model kandinsky-texture --phase sample --input $encoded --output $new --seed 42 --resume (Join-Path $sample 'step-15')
Get-FileHash -LiteralPath (Join-Path $new 'maps_step20.bin')
```
