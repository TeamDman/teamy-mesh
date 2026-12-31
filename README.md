# Teamy Mesh

Open a transparent PNG, choose TRELLIS.2 or [Kandinsky3D](docs/kandinsky3d.md), inspect the generated mesh and export a GLB or embedded material map. The Windows studio, command line and Rust SDK share the same jobs and resources. Asset inspection and rendering run locally without weights, a worker, Python or a network connection.

## Open the studio

On Windows, double-click `teamy-mesh.exe` in Explorer or run `teamy-mesh` with no arguments. Both open the saved studio, just like `teamy-mesh gui`. Only the no-argument launch detaches a private console. A shared terminal stays attached and `teamy-mesh --help` prints the command list. If a detached launch fails, check the Mesh profile for `studio-startup-*.log` or run `teamy-mesh gui` to see the error.

From PowerShell 7.4 or later, use the checkout and Cargo target where the application was built. This opens the local synthetic caddy and its archived Turbo Hybrid result.

```powershell
.\mesh.ps1 gui --demo
```

Use `./mesh.ps1` for the saved studio or `./mesh.ps1 gui --isolated` for an empty session. This launcher forwards any arguments to the built executable. It reads the active Cargo target, or a private `.scratch/cargo-target` path when the target is unset. The private path must identify a checkout-specific Cargo cache with a matching `.workspace-manifest` owner. `gui --image .\vessel.png --output .\exports` starts with a selected source and destination. `gui --glb .\model.glb` opens a textured GLB directly. Demo files come from the adjacent Teamy Docs development cache. They are excluded from this repository.

If the installed executable predates Kandinsky3D, use `./mesh.ps1 -Preview` for the two-model checkout. Older executables cannot decode a `native-kandinsky` worker record or job. The switch selects a separate persistent `studio-preview` directory under the local application data folder for TeamDman/teamy-mesh. Supply the switch before every command for that profile, for example `./mesh.ps1 -Preview model profiles`. Configure its paths once with `./mesh.ps1 -Preview config set --weights $weights --dino $dino --kandinsky-root $cache`. No weights need to be copied. The launcher restores the caller's environment on return. Close an earlier generation worker before changing profiles.

To inspect the shape before spending time on texture generation, select **Kandinsky3D** and **Geometry only**. In **Setup**, check the files and GPU, then start the Kandinsky3D worker. Generate the shape in Studio. In **Jobs**, choose **Add textures** on the finished shape to generate a separate textured revision. The original GLB stays available.

For the local native example in this checkout, run `./mesh.ps1 gui --glb .\.scratch\tea-caddy-native-pec.glb`. It opens a 20,000-triangle Rust export with two 1024 px maps. This untracked synthetic result is separate from the archived Hybrid demo.

To generate with the qualified local GPU build, choose **Setup → Start session**, open **Input**, choose a transparent PNG and a new output folder. Select **Turbo**, **Iterate**, **Surface → Solid** and **UV charts → PEC**. Set the seed and choose **Generate · Session**. Use **Advanced** to tune individual surface settings. The worker checks available memory and game activity before loading the model.

For an opaque PNG on a solid background, open **Source → Cutout**. Choose the image, compare the original with the checkerboard preview and select **Save as input**. Choose a new file. The original stays untouched. [The same cutout controls](docs/studio.md#prepare-a-solid-background) work from the CLI.

The [bottle walkthrough](docs/qualification.md#synthetic-cutout-to-textured-glb-2026-12-29-utc) includes a fresh drawing, saved cutout, a native session and indexed export. The 20,000-triangle bottle passed the geometry and UV checks. Its sides contain some extra color patches. For this checkout, open the saved result with `./mesh.ps1 gui --glb .\.scratch\cutout-bottle01\indexed.glb` and orbit to about 300° to see the emblem.

Drag to orbit, right-drag to pan, scroll to zoom, and double-click to fit. Use the view menu to inspect lighting, base color, normals and wireframe. Topology shows welded components and review flags. Use **Check intersections** to find crossing surfaces and overlapping UVs. Select a reported [face pair](docs/studio.md#inspect-a-face-pair) to see its 3D crossing and UV positions. Textures exposes the two embedded maps. Smaller windows place the generation controls on the Input page. The Jobs page retains earlier revisions. Tabs have independent navigation histories and cameras.

While a native worker samples a shape, open **Volume** to orbit its actual 32³ or 64³ occupied cells. **Progress** returns to the live counters. The final GLB and maps arrive separately when the worker completes. You can also open a standalone grid with `gui --volume .\occupancy-64.u8` or drop its `.u8` file on the studio.

## Build locally

The default build uses the pinned Cargo lock, Rust 2024 and the Windows MSVC toolchain. Offline commands require the cached dependencies. Neither command installs an application or starts a worker.

```powershell
cargo build --locked --offline --bin teamy-mesh
$mesh = .\scripts\Get-MeshDebugBinary.ps1 -CargoOnly
& $mesh --help
```

If Cargo uses a custom target, run `& $mesh gui --demo` in the same shell. `Get-MeshDebugBinary.ps1` reads Cargo’s resolved target directory without compiling anything. The helper and launcher honor the same private hint unless you specify `-CargoOnly` on the helper. The build checks use `-CargoOnly` to verify the binary just built. Build both binaries in the same target and profile.

The optional Rust worker uses the existing LibTorch 2.11.0 distribution. Run these commands in a dedicated shell. Set `LIBTORCH` to its root if it is outside the known local cache. The environment script checks the ABI, hides CUDA devices and sets numerical libraries to one thread.

```powershell
. .\scripts\Use-MeshTorch.ps1
cargo build --locked --offline --no-default-features --features native-encoder --bin teamy-mesh-native
```

For the optional BF16 worker, set `$env:TEAMY_MESH_BUILD_WARP = '1'` before that native build. It uses the existing CUDA toolkit and MSVC to compile the RTX 4090 attention kernel. The studio locates this sibling executable when starting any native worker. Its Rust inference path uses LibTorch operators. A cold native generation requires 21 GiB of free RAM and Windows commit capacity. Allow several hours for CPU execution. The single-thread caddy test took about six hours. The isolated Turbo Hybrid GPU worker took 180.6 seconds cold and a median 26.1 seconds warm. The [measured results](docs/qualification.md#measured-native-generation) show differences in texture and label detail. See the [native pipeline](docs/native.md) for numerical tests and intermediate formats.

## Select a worker

`model profiles` lists the two model families. Choose the family before starting its worker. A mismatched worker rejects submissions. Use `worker stop` before changing workers or cache paths.

### Kandinsky3D

The [native Kandinsky3D worker](docs/kandinsky3d.md) requires its own ViT-H+ encoder and CUDA build. Set `$kandinsky` to the local cache directory. With the checkout's preview profile, run these commands from the repo root in PowerShell 7.4 or later.

```powershell
.\mesh.ps1 -Preview config set --kandinsky-root $kandinsky
.\mesh.ps1 -Preview model kandinsky-check --verify
.\mesh.ps1 -Preview model kandinsky-capacity --native --component geometry
.\mesh.ps1 -Preview worker start --backend native-kandinsky --capacity 2
.\mesh.ps1 -Preview
```

Choose **Kandinsky3D** on the source tab. The qualified device is an RTX 4090. The native pipeline checks for at least 16,974 MiB of free GPU memory plus any pending reservations before a cold full-size pass. That budget includes a 2 GiB reserve. See the [job and SDK examples](docs/kandinsky3d.md#job-contract) for image submission, cancellation and texture revisions.

### TRELLIS.2

For an installed Windows build, place the separately built `teamy-mesh-native.exe` next to `teamy-mesh.exe` for native generation. The desktop executable can inspect GLBs on its own. Explorer can start Mesh in a different directory from your shell. Save the existing cache paths once in your profile so both launches find the same files. Substitute your local cache root below.

```powershell
$cache = 'D:\Models\trellis'
teamy-mesh config set --weights "$cache\weights" --dino "$cache\licensed-dino\model.safetensors"
teamy-mesh config validate --variant turbo
teamy-mesh config show
```

Validation checks file sizes. The worker verifies digests before loading. Use **Setup → Start session** for the BF16 CUDA worker. Starting the session leaves the model unloaded until a generation job arrives.

Set up a worker explicitly in Setup or choose **one** backend in the CLI. The optional native worker runs at idle priority on CPU. The isolated reference uses an already running rootless Podman machine, the pinned local image and a dedicated GPU reservation. The inspection worker is useful for testing the queue with GLBs. A worker can inspect assets even when generation is deferred.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
& $mesh config show
& $mesh config validate --variant turbo
& $mesh worker start --backend native-cpu --capacity 2 --idle-seconds 90
& $mesh worker status
```

The development cache is discovered in `teamy-docs\.scratch\trellis`. To select another authorized local cache, set `TEAMY_MESH_CACHE` to its parent of `weights` and `licensed-dino`, or run `config set --weights <folder> --dino <file>` before starting the worker. Choose a running rootless machine with `config set --machine <name>` if needed. Use `worker start --backend reference` for the isolated Python GPU path or `worker start --backend inspect` for inspection only. Mesh never starts a Podman machine or downloads weights.

For experimental native acceleration on the RTX 4090, select **Start CUDA worker** or `worker start --backend native-cuda`. This uses the [Rust CUDA path](docs/native.md#native-cuda-sampling) for four Turbo sampling stages and three sparse decoder passes. Image encoding, dense structure decoding and GLB export stay on the CPU. Select **Start full CUDA** or `worker start --backend native-cuda-full` to use the same guard for all nine neural passes. It still prepares pixels, performs Euler updates, builds sparse indices and exports GLB on CPU. Each device pass releases its context before the next one starts. Build the optional worker above with the cached LibTorch 2.11.0+cu128 distribution and an existing `CUDA_PATH` pointing to the local toolkit headers to enable the allocator limit. The CPU worker can build without those headers.

Select **Start CUDA BF16** or `worker start --backend native-cuda-bf16` for the [experimental BF16 worker](docs/native.md#native-cuda-bf16-worker). It runs the nine neural passes with a different sampler and paged float32 decoders. It uses the same local weights, with no Python dependency. This choice requires a separate retry chain.

To release the CUDA context between passes, choose **Start BF16 VAE** or `worker start --backend native-cuda-bf16-vae`. The [native BF16 VAE worker](docs/qualification.md#native-bf16-vae-worker) also runs the sparse decoders in bfloat16. It reproduced the reference’s positions, ordered triangles and materials before remeshing. The Rust exporter produced a different GLB. With the [attention cache](docs/qualification.md#caching-fine-attention-pages), a cold job took 208.982 seconds and a smaller revision reused its decoded model in 27.166 seconds. These measurements apply to the pinned synthetic input at seed 42.

**Start session** (`worker start --backend native-cuda-session`) runs the [same neural recipe in a single CUDA context](docs/native.md#single-job-cuda-session) with [batched query pages](docs/qualification.md#batched-attention-on-the-synthetic-caddy-2026-12-29-utc). On the synthetic caddy, [two cold jobs](docs/qualification.md#cuda-sessions-with-verified-host-reuse-2026-12-29-utc) took 131.032 seconds at seed 42 and 114.577 seconds at seed 43. Each read the Turbo file once and matched all 74 retained files from its per-pass BF16 VAE comparison. At seed 42 the native tensors matched the isolated reference through decoding. The exporters produced different GLBs. Both standard meshes needed review. Switching the seed-42 Solid surface from a planar atlas to PEC took 7.175 seconds on CPU and preserved a clean overlap audit.

Check the intended GPU option before submitting. Each command samples the board and checks the shared reservation without starting Podman or loading weights.

```powershell
& $mesh --output-format json model admission --native-stage pipeline
& $mesh --output-format json model admission --variant turbo --exporter hybrid
```

All five TRELLIS.2 native CUDA choices need 8,862 MiB free before additional reservations. The isolated Turbo Hybrid path needs 20,294 MiB. Both [budgets](docs/native.md#gpu-admission) include a 2 GiB reserve and account for live applications such as Transcriber. A detached worker checks game process origins when the foreground is unavailable. A [seven-stage repeat](docs/qualification.md#native-repeat-with-enforced-allocator-ceilings) took 418 seconds. A [nine-stage run](docs/qualification.md#nine-stage-native-cuda-worker) took 386 seconds and produced a clean 20,000-triangle GLB. Both of these float32 results showed a smeared front emblem on the test caddy. The [BF16 worker](docs/qualification.md#native-cuda-bf16-with-fused-normal-draws) preserved the emblem in 449 seconds. Both DINO embeddings, both occupancy masks and all four sampler outputs matched the isolated reference exactly on that fixture. The decoders and the Rust exporter have separate comparisons. All experimental CUDA modes stop on inputs exceeding the tested cell bounds.

For new inputs the BF16 workers accept up to 3,269 occupied cells in the coarse grid and 13,422 in the fine grid. The two larger caddy masks are qualified by exact digest. Other inputs can stop after decoding a grid, even with ample free VRAM. Studio shows the counts and offers **View grid** and **Change image**. The CLI and SDK return a [structured `grid_limit` error](docs/contract.md#submit-and-observe). Check the cutout or try a different seed. Lowering the export triangle budget has no effect on these grids. A CPU run is a separate, explicitly selected recipe and can yield different results.

Models are loaded on demand. Idle release drops the resident weights and CPU decode cache. A different variant releases the previous model before loading another. Run `worker stop` to stop your selected worker. Use a separate `TEAMY_MESH_HOME` for isolated tests. That directory contains local configuration, job records, selected input copies, native retry checkpoints, logs and retained results. Keep it private.

## Generate and export

Use a single transparent PNG, 2 to 4096 pixels per side. Pick an image and an optional output folder, then select Generate. A new revision appears once submitted. The CLI uses the same operation.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
$job = & $mesh --output-format json job submit --image .\vessel.png --output .\exports --preset iterate --variant turbo --seed 42 | ConvertFrom-Json
if ($LASTEXITCODE) { throw 'Submission failed' }
& $mesh job progress --id $job.id
& $mesh job list
```

After completion, `job result --id $job.id` reports the output path, measured stages, review flags and hash. Use `job cancel --id $job.id` to cancel pending or active work. Use `job retry --id $job.id` to request a new revision. Exports refuse to replace an existing file.

| Setting | Choices |
| --- | --- |
| Model | `turbo` or `stock` |
| Size preset | `iterate`, `detail`, `preview` |
| Rust surface preset | `standard`, `closing`, `solid`, `band` |
| Rust material sampling | `vertex`, `volume` |
| Seed | 0 through 2,147,483,647 |
| Shape cascade | 512 to 1024, fixed for the qualified graph |
| Remesh grid | 64, 128, 256 or 512 |
| Texture edge | 512, 1024, 2048 or 4096 |
| Exporter | `rust` for all native workers. `hybrid`, `native` or `voyager` in the Python reference |
| Rust UV charts | `planar` by default, or [adaptive PEC](docs/native.md#adaptive-uv-charts) with `--uv-mode pec` |
| Rust triangle target | 4 through the smaller of 400,000 or (texture edge ÷ 2)² |

Iterate defaults to 20,000 triangles, a 128 grid and 1024 px maps. CPU Preview requests 8,000 triangles, a 64 grid and 512 px maps. Changing only export settings can reuse the last decoded surface, materials and projection index while the same native worker is resident. Texture and UV revisions can also reuse the last reduced surface. Check the **Timing** page to see which work ran. The optional **Cleanup** setting removes small components before reduction. Choose **Trim + smooth** to apply 20 pairs of smoothing passes as well. [Inspect the tradeoffs](docs/native.md#optional-surface-cleanup) before enabling it for small details. The Rust exporter reconstructs a surface and bakes its own UV charts. Check the reported triangle count and topology after export.

To reproduce a [verified caddy reconstruction](docs/qualification.md#adaptive-pec-atlas-on-two-native-decodes-2026-12-29-utc), select **Start session**, **Surface → Solid** and **UV charts → PEC**. This experimental preset uses a graph cut, trimming, smoothing, midpoint reduction and a trilinear material bake. **Narrow band** uses a graph cut and eight nearby triangle centers for each distance query. **Closing** uses a flood fill. All three may seal openings and remove small parts. **Standard** remains the default. Select a native worker before running this example.

```powershell
& $mesh --output-format json job submit --image .\vessel.png --preset iterate --surface-preset solid --uv-mode pec --seed 42 --output .\exports
```

Generated jobs also check [surface intersections and UV overlaps](docs/native.md#check-intersections). A flagged result is saved as `review.glb`. Always read the returned path. A successful job can still need review.

## Inspect, render and rebake

These commands use the standard executable and operate directly on local files. The reader targets the static, indexed, textured TRELLIS.2 GLB profile with embedded PNG base color and metallic-roughness. It rejects unsupported layouts and external resources.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
& $mesh inspect --glb .\model.glb
& $mesh --output-format json inspect --glb .\model.glb --overlaps
& $mesh preview --glb .\model.glb --yaw 90 --pitch 18 --width 800 --height 800 --output .\side.png
& $mesh --output-format json preview --glb .\model.glb --compare .\other.glb --split 50 --output .\comparison.png
& $mesh model assemble --glb .\model.glb --triangles 20000 --texture 1024 --remesh 128 --output .\rebaked.glb
& $mesh export --glb .\rebaked.glb --part indexed --output .\compact.glb
& $mesh model bake --glb .\model.glb --onto .\aligned.glb --output .\transfer.glb
& $mesh --output-format json model compare-bake --reference .\aligned.glb --native .\transfer.glb
```

In the Rust exporter, [choose a contour](docs/native.md#choose-a-contour) to test a different surface on the same decoded model. **Closing**, **Solid** and **Narrow band** can bridge small gaps. Check narrow openings in Compare before saving the result. Try [midpoint reduction](docs/native.md#choose-a-reducer) on closed surfaces. To retain the original contour and check edge moves during simplification, select **Checked quadric** or use `--reduction checked`.

For a GLB created by the Rust exporter, choose **Topology → Export indexed GLB** for a smaller copy. Corners share a vertex only when their position, normal and texture coordinates match exactly. The regular **Export GLB** button still copies the original bytes.

Use `model bake` for [material transfer](docs/native.md#transfer-materials-to-an-existing-layout) when the two files already align in world space. The target supplies the geometry, UV layout and map size. `model compare-bake` checks the saved file and reports five raw channels separately for UV-covered texels and filled gaps.

Choose [Compare](docs/studio.md#compare-two-models) to inspect two revisions with one camera, a draggable divider, silhouette overlap and RGB error. The standalone preview returns the same measurements at the same size and camera.

Earlier standard audit results cover connectivity, winding, normals and UV degeneracy. The optional intersection test excludes edge and point contacts. Neither check certifies printability. Use `model assemble --preserve` to inspect raw surface connectivity without remeshing.

## Control a window without focus

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
$w = & $mesh --output-format json window open --headless --demo | ConvertFrom-Json
if ($LASTEXITCODE) { throw 'Window failed to open' }
try {
    & $mesh window list
    & $mesh studio navigate --window $w.id --page viewport
    & $mesh studio view --window $w.id --yaw 90 --zoom 1.1 --shading clay
    & $mesh window resize --id $w.id --width 960 --height 640 --scale 1.25
    & $mesh window capture --id $w.id --output .\studio.png
} finally {
    & $mesh window close --id $w.id
}
```

See [window control](docs/studio.md) for all semantic actions and [provider v1](docs/contract.md) for Teamy AI, progress fields, the typed SDK and partial results.

## Verification and provenance

`check-all.ps1` runs offline formatting, strict linting, builds and tests. `-NativeCpu` adds the optional CPU build and unit tests. `-AllFeatures` also checks the inherited template feature combinations. `-Headless` and `-Archive` require the synthetic Teamy Docs cache. Set `TEAMY_MESH_TEST_RESERVE_GIB` to an integer such as `10` to check free space on build and temporary drives between verification steps. The setting only affects verification scripts. Long inference tests and isolated Podman comparisons are separate and opt-in.

- [Qualification and reproducible commands](docs/qualification.md)
- [Architecture, local dependencies and licenses](docs/design.md)
- [CLI template foundations](docs/terminal-foundation.md)

The project does not include model weights, licensed DINOv3 files, user images or the Podman image. Model and reference software licenses apply separately.
