# Teamy Mesh

Open a transparent PNG, generate a textured TRELLIS.2 model, inspect its topology, then export the GLB or either material map. The Windows studio, command line and Rust SDK share the same jobs and resources. Asset inspection and rendering run locally without weights, a worker, Python or a network connection.

## Open the studio

From PowerShell 7.4 or later, use the checkout and Cargo target where the application was built. This opens the local synthetic caddy and its archived Turbo Hybrid result.

```powershell
.\mesh.ps1 gui --demo
```

Use `./mesh.ps1` for an empty session. This launcher forwards any arguments to the built executable. It reads the active Cargo target, or a private `.scratch/cargo-target` path when the target is unset. The private path must identify a checkout-specific Cargo cache with a matching `.workspace-manifest` owner. Use `gui` for an empty session when calling the executable directly. `gui --image .\vessel.png --output .\exports` starts with a selected source and destination. `gui --glb .\model.glb` opens a textured GLB directly. Demo files come from the adjacent Teamy Docs development cache. They are excluded from this repository.

Drag to orbit, right-drag to pan, scroll to zoom, and double-click to fit. Use the view menu to inspect lighting, base color, normals and wireframe. Topology shows welded components and review flags. Textures exposes the two embedded maps. Smaller windows place the generation controls on the Input page. The Jobs page retains earlier revisions. Tabs have independent navigation histories and cameras.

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

The studio locates this sibling executable when starting any native worker. Its Rust inference path uses LibTorch operators. Keep at least 21 GiB of host RAM free for a cold native generation. Allow several hours for CPU execution. The single-thread caddy test took about six hours. The isolated Turbo Hybrid GPU worker took 180.6 seconds cold and a median 26.1 seconds warm. The [measured results](docs/qualification.md#measured-native-generation) show differences in texture and label detail. See the [native pipeline](docs/native.md) for numerical tests and intermediate formats.

## Select a worker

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

Check the intended GPU option before submitting. Each command samples the board and checks the shared reservation without starting Podman or loading weights.

```powershell
& $mesh --output-format json model admission --native-stage pipeline
& $mesh --output-format json model admission --variant turbo --exporter hybrid
```

Both native CUDA choices need 8,862 MiB free before additional reservations. The isolated Turbo Hybrid path needs 20,294 MiB. Both [budgets](docs/native.md#gpu-admission) include a 2 GiB reserve and account for live applications such as Transcriber. A detached worker checks game process origins when the foreground is unavailable. A [seven-stage repeat](docs/qualification.md#native-repeat-with-enforced-allocator-ceilings) took 418 seconds. A [nine-stage run](docs/qualification.md#nine-stage-native-cuda-worker) took 386 seconds and produced a clean 20,000-triangle GLB. Both native results showed a smeared front emblem on the test caddy. Both experimental CUDA modes stop on inputs exceeding the tested cell bounds. A different seed or source can trigger that limit. Select CPU execution explicitly.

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
| Preset | `iterate`, `detail`, `preview` |
| Seed | 0 through 2,147,483,647 |
| Shape cascade | 512 to 1024, fixed for the qualified graph |
| Remesh grid | 64, 128, 256 or 512 |
| Texture edge | 512, 1024, 2048 or 4096 |
| Exporter | `rust` for both native workers. `hybrid`, `native` or `voyager` in the Python reference |
| Rust triangle target | 4 through the smaller of 400,000 or (texture edge ÷ 2)² |

Iterate defaults to 20,000 triangles, a 128 grid and 1024 px maps. CPU Preview requests 8,000 triangles, a 64 grid and 512 px maps. Changing only export settings can reuse the last decoded surface and materials while that CPU model is resident. The Rust exporter reconstructs a surface and bakes its own UV charts. Check the reported triangle count and topology after export.

## Inspect, render and rebake

These commands use the standard executable and operate directly on local files. The reader targets the static, indexed, textured TRELLIS.2 GLB profile with embedded PNG base color and metallic-roughness. It rejects unsupported layouts and external resources.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
& $mesh inspect --glb .\model.glb
& $mesh preview --glb .\model.glb --yaw 90 --pitch 18 --width 800 --height 800 --output .\side.png
& $mesh --output-format json preview --glb .\model.glb --compare .\other.glb --split 50 --output .\comparison.png
& $mesh model assemble --glb .\model.glb --triangles 20000 --texture 1024 --remesh 128 --output .\rebaked.glb
```

Choose [Compare](docs/studio.md#compare-two-models) to inspect two revisions with one camera, a draggable divider, silhouette overlap and RGB error. The standalone preview returns the same measurements at the same size and camera.

A zero-flag audit covers the implemented mesh checks. It cannot guarantee that arbitrary geometry is printable or free of self-intersections. Use `model assemble --preserve` to inspect raw surface connectivity without remeshing.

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

This source is local and unpublished. The project does not include model weights, licensed DINOv3 files, user images or the Podman image. Model and reference software licenses apply separately.
