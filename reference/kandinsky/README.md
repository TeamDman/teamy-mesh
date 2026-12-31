# Isolated Kandinsky3D reference

This is a developer qualification fixture. The desktop never starts Python, Blender or a container for a Kandinsky3D job. The pinned reference is [ai-forever/Kandinsky3D at 9e93523](https://github.com/ai-forever/Kandinsky3D/tree/9e93523d15308afc4dfe6a247b8640a82958b531). Read [notices](NOTICES.md) and the [asset requirements](../../docs/kandinsky3d.md) before use.

Use a separate, unmodified checkout of the pinned source, a running rootless Podman Linux connection on WSL, CUDA 12.8 and the qualified RTX 4090. No external package code needs to run in the host environment. The PowerShell helpers never create a checkout, start a machine or request credentials. Keep the checkout, cache and generated files outside the tracked source tree. Keep all local identity and token directories out of the mounts. The input is the fixed synthetic RGBA caddy with SHA-256 `5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9`.

## Reuse or rebuild

In a dedicated PowerShell 7.4+ shell, set `$machine` to the running connection name, `$source` to the pinned checkout, `$mesh` to the verified desktop executable and `$cache` and `$caddy` to the authorized local snapshots. Run from the Mesh checkout. Inspect existing images first.

```powershell
$build = '.\scripts\Build-KandinskyReference.ps1'
& $build -Machine $machine -Target images -InspectOnly
& $build -Machine $machine -Target ops -Source $source -InspectOnly
& $build -Machine $machine -Target flex -InspectOnly
```

The locally qualified compiler image ID was `ad6bc3046be138ea309565cbca032c6741e665684d289d225fafb3a7434cdef9`. The renderer ID was `87147ab487afe455b9988307a8bd7b1178da465fd52ab1281f6a38b3a125c75d`. Image identifiers may differ after rebuilding. Verify the local provenance of any existing tags before relying on them.

For an independent rebuild, first make the base digest from `Containerfile` available to the rootless machine. Only the download stages use network access. They retrieve hash-pinned wheels, Ubuntu toolchain archives, the FlexGEMM source archive, and the renderer and dependencies. Installation, unpacking, extension builds and inference use a disabled network. The toolchain targets compute capability 8.9. The build helper never mounts model weights. The separate output directories can be reused across deployments of the same CUDA and Python ABI.

```powershell
& $build -Machine $machine -Target images -FetchPublicPackages
& $build -Machine $machine -Target ops -Source $source
& $build -Machine $machine -Target flex
```

The ops build produces four CPython 3.12 extension libraries in `lib`. The FlexGEMM build produces `package/flex_gemm` from the pinned [MIT implementation](https://github.com/JeffreyXiang/FlexGEMM/tree/b1965ad0ae4bc8488d13b5280afb54439ce27359). Set `$ops` and `$flex` to the respective `lib` and `package` directories. Existing validated outputs do not require rebuilding. The original isolated extension compiles took about 777 and 221 seconds respectively. The convenience builder was separately checked in inspection mode against the existing seven images and pinned inputs.

## Replay one stage at a time

The [reference runner](../../scripts/Invoke-KandinskyReference.ps1) requires a clean pinned package, explicit image ID and verified selected assets. It passes a single WSL GPU device and driver mounts, drops all capabilities, disables privilege gains and networking, uses an unprivileged UID, read-only root and limited tmpfs, and writes to a unique directory under `.scratch`. CPU, process, memory, timeout, shared GPU ownership, game, free-memory and storage checks apply independently. The host limits and kernel choices used here are qualification conditions.

Set `$imageId` to the full verified renderer image ID without a `sha256:` prefix. This image extends the compiler runtime. Each command prints an output directory. Assign its **leaf name only** to the corresponding variable for later stages, such as `$encoder` for the first command or `$coarse` for the second. Each stage uses the original pinned checkpoints from its preceding default run.

```powershell
$run = '.\scripts\Invoke-KandinskyReference.ps1'
$common = @{Executable=$mesh; Machine=$machine; Source=$source; Cache=$cache; Caddy=$caddy; ImageId=$imageId}
& $run @common -Stage encoder
& $run @common -Stage geometry -Part coarse -Ops $ops -EncoderTrace $encoder
& $run @common -Stage geometry -Part anchors -Ops $ops -Flex $flex -CoarseTrace $coarse
& $run @common -Stage geometry -Part detail -Ops $ops -EncoderTrace $encoder -AnchorTrace $anchors
& $run @common -Stage geometry -Part decode -Ops $ops -Flex $flex -AnchorTrace $anchors -DetailTrace $detail
& $run @common -Stage geometry -Part repair -Ops $ops -DecodeTrace $decode
& $run @common -Stage texture -Part unwrap -RepairTrace $repair
& $run @common -Stage texture -Part render -RepairTrace $repair -UvTrace $unwrap
& $run @common -Stage texture -Part maps -RepairTrace $repair -RenderTrace $render
& $run @common -Stage texture -Part bake -RepairTrace $repair -UvTrace $unwrap -RenderTrace $render -MapTrace $maps
```

The texture stages insist on the original synthetic `geometry.glb` digest `5abc4576ea28253783261815dd03ac048cb2ca8cdcf56afd73f06ebeb1305f80`. Timing, peak allocation and the last completed step are in `progress.jsonl`. Never turn a partial directory into a completed checkpoint by hand. The resumable flow and texture commands accept `-ResumeTrace` and `-ResumeStep`, subject to stage, policy and input identity checks.

Linux selects Flash attention on this card, while the Windows native implementation uses efficient scaled dot-product attention. For a controlled same-kernel diagnostic, repeat an individual stage with `-EncoderAttention efficient` for the encoder or `-FlowAttention efficient` for a flow, VAE or texture sampler. Keep the default parent traces fixed. A diagnostic may be used with the corresponding Rust `--compare` argument. The script rejects a diagnostic in place of a default input. A stage comparison establishes agreement only for that stage and those inputs.

### Boundary and reduction checks

Two independent postprocessing checks avoid regenerating the image or resampling the detail geometry. The first uses four synthetic open pyramids. Set `$caps` to the leaf name printed by the first command. In a native PowerShell environment with CUDA LibTorch activated, run the second command to check the repair, winding, topology, overlap, volume and vertex positions. The four fixed fixtures require identical vertex and face bytes. A separate oriented comparison distinguishes diagonal changes from cyclic permutations. The third command records the upstream surface counts and hashes at individual simplification rounds on the original decoded caddy.

```powershell
& $run @common -Stage geometry -Part caps -Ops $ops
. .\scripts\Use-MeshTorch.ps1 -Cuda
.\scripts\Test-KandinskyCaps.ps1 -Executable $mesh -Trace $caps
& $run @common -Stage geometry -Part reduction -Ops $ops -DecodeTrace $decode
```

Set `$reduction` and `$repair` to the leaf names printed by the completed reduction and repair probes with the default policies. With `$decode` still pointing to the original default detail decode, check all nine measured simplification snapshots and both cleaned arrays.

```powershell
. .\scripts\Use-MeshTorch.ps1 -Cuda
.\scripts\Test-KandinskyReduction.ps1 -Executable $mesh -DecodeTrace $decode -ReductionTrace $reduction -RepairTrace $repair
```

The test rechecks the original caddy tensor identities and launches the native CLI in a fresh private profile. It stops at the first differing vertex or face digest. The last reference value uses an iteration limit of 512. The native trace records the number of accepted rounds at termination. Final array checks include axis conversion, cleanup and orientation. GLB containers can differ because the two exporters use different layouts.

See [native commands and results](../../docs/kandinsky3d.md). No external asset, authorized weight, raw tensor, generated mesh or third-party executable belongs in this directory.
