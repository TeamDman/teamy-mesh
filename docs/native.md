# Native generation and the isolated reference

For the independent geometry and six-view texture worker, see [Kandinsky3D](kandinsky3d.md). The resident pipeline and TRELLIS-specific stages below apply to TRELLIS.2.

## Ownership

The standard program owns the studio and lightweight SDK. The optional `teamy-mesh-native` binary links the Rust `tch` bindings to the locally supplied LibTorch 2.11.0 ABI. The latter uses the same CLI, profile and queue implementation. `worker start --backend native-cpu` launches that sibling with CUDA hidden, single-thread numerical libraries and Windows idle priority. Do not load a second model in the studio or client.

A worker holds `worker.lock` throughout its lifetime. A second lease protects model access, including direct numerical commands. Exactly one resident pipeline can use a profile, and its stages load lazily. The shape decoder serves the coarse cascade and the final surface. The four independent flow prefixes share a pinned checkpoint identity. A variant change drops the preceding pipeline. Normal job scratch is private and short-lived. The application does not cache arbitrary input folders or search for unclaimed model outputs.

The most recent complete native surface and materials stay available while the model is resident. The cache key includes selected source bytes, variant and seed. Generation resolution is fixed at 1024. A different triangle target, remesh grid or atlas size can reuse the same decode. Mesh verifies the receipt identities and payload digests before assembling a revision. If a new prediction fails, the previous pair remains available only if its receipts and files still validate. If an export finds a damaged pair, the worker discards that pair, retains healthy model weights and requests an explicit retry. It never silently restarts prediction on a damaged cache. `warm` indicates a resident matching model. `reused_decode` means the prediction itself was skipped. Compare timings within the same category.

The resident pair owns one CPU projection index. Each export rereads and checks the arrays. Vertex and triangle digests and the coordinate space must match. A standalone GLB uses the whole-file digest. A geometry change or switching between world and centered coordinates evicts the old tree before building a new one. Normalization is independent of the remesh size. Each grid still runs its own precision check. The projection index excludes pixels, projected output, model parameters and device buffers. A cancellation during construction cannot publish a partial tree. `reused_index` reports an actual hit.

The session can also retain one reduced surface of up to 16 MiB from a successful export. A change to the source, coordinate space, grid size, contour method, cleanup, reduction method or requested triangle count invalidates it. A hit reuses the vertices and faces before texture packing and world-space restoration. The current materials are still sampled, the atlas is rebuilt, and the new GLB is inspected and hashed independently. The result includes `reused_surface` and the timing trace shows **Reusing reduced surface**. Preserving original faces skips this cache.

The builder prepares a 40-byte record per input face and partitions the records by the sum of each triangle's coordinates along the longest axis. Equal keys use source face IDs. It drops this scratch array after construction. The index retains only the bounding tree and final face order. Early partitions include the cost of preparing bounds for the whole mesh, so the linear ETA starts once a quarter of the faces are in finished leaves.

The worker checks Steam, foreground and visible game windows before admission and during CPU generation. Cold native generation requires 21 GiB of free RAM and Windows commit capacity. Each host memory check uses the smaller of available physical memory and the amount this process can still commit. A fully loaded pipeline or an export-only revision needs 8 GiB. A partially loaded worker can reuse a matching decoded result. New predictions on a partial pipeline go through cold admission because completed retries may have skipped entire networks. These are admission checks. Later memory pressure can still affect an accepted request. Stop and cancellation propagate through `teamy-cancellation`. Work checks cancellation at loading chunks, transformer blocks, attention tiles, sparse operations, grid passes, simplification and baking. A LibTorch call already in progress must return before the next checkpoint. Idle release, cancellation and stop reclaim resident CPU data. An abrupt process kill can strand private temporary folders. No unattended cleanup of unidentified files is attempted.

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

## Choose a contour

The Rust exporter accepts `--contour` with `model assemble`, `job submit` and `studio settings`. The GUI has the same choices in its Rust export controls. Leave this at the default when using `--preserve`.

| Choice | Construction | What to inspect |
|---|---|---|
| `tetrahedra` (default) | Three ray directions vote on the interior. A separable tent filter smooths the field, then tetrahedra supply the crossings. | Use this for comparison with earlier native runs. |
| `dual` | Start with the same votes. Average the crossings in each sign-changing cell, split quads along a short diagonal and separate touching sheets. | Inspect sharp corners and the edges of small details. |
| `closing` | Measure the distance to the raw surface, fill a one-cell shell from the outside and move the shell inward by half a cell. Extract the resulting field with dual contouring. | Inspect openings, handles and narrow crevices. This option can seal them. |
| `solid` | Use clustered shell sites, a 3D Delaunay triangulation and a minimum cut to label the interior, then erode by half a cell. | Experimental. Check closed gaps, trimmed pieces and memory use on large grids. |
| `band` | Fit the same graph cut with eight-centroid distance estimates and the measured CUDA reduction order. | Compare openings, thin walls and nearby components with Solid. |

Closing, Solid and Narrow band retain the fixed decoder coordinate frame for a full-size source within the unit cube. Imported GLBs are centered and scaled to the grid. The final half-cell offset remains in place. The distance passes are CPU operations and publish separate counts of visited grid corners. The nearest-triangle search is capped at two cell widths. An 8-by-8-by-8 block can skip the individual distance queries if its center lies far enough from the mesh. For Closing, a six-neighbor flood from the grid boundary labels the exterior.

Solid groups samples by four-cell blocks and the dominant signed direction to the nearest surface. Each group keeps its first sample. A seed-zero Philox perturbation prevents regular patches from producing large clusters of co-spherical sites. This local perturbation is independent of the model seed. The CPU implementation reproduces the logical lane order of the qualified 4090 random draw. The test suite checks integer words and stride positions. Use the partition replay below to measure actual agreement with recorded sites.

Rust builds an incremental Delaunay triangulation. Near-zero orientation and sphere decisions use extended sums of floating-point residuals. Shell cells within 0.95 grid pitches of the source are solid. The remaining hull cells are exterior. The minimum cut assigns free cells using face areas with a factor of 21 between cells of the same shell class. Between one and two pitches from the source, a displaced probe queries the closed boundary. Beyond that distance the cut surface supplies both sign and magnitude. The sign test counts intersections along a vertical ray with a half-open edge rule. An independent nearest-distance pass retracts the resulting surface.

Narrow band uses the original bounding tree to exclude distant blocks. Individual distance queries on the retained blocks evaluate the faces whose eight triangle centers are nearest to each corner. Ties use the input face index. Long input and cut triangles are bisected until all their edges are at most four grid pitches long. This temporary subdivision is limited to eight million faces and points and 32 iterations. The original geometry and material index remain available for texture baking. A cancelled fit releases its temporary search data. The nearest-eight estimate may miss a closer face on a complex shape.

The shell, its retraction and the final contour use the recorded four-lane reduction order on CPU. Use `--contour band` for the contour alone or `--surface-preset band` for trimming, smoothing, midpoint reduction and volume sampling as well.

The native solver rejects repeated or unsafe sites, omitted boundary links, excessive overlaps and exhausted work budgets. It supports up to 120,000 sites and one million live tetrahedra. Reduce the remesh grid if a complex shape exceeds either limit. Reconstructing with `--contour solid` alone preserves the other export settings. On a job, `--surface-preset solid` also selects trimming, smoothing, midpoint reduction and a volume bake. See the [two synthetic runs](qualification.md#native-solid-graph-cut).

```powershell
& $mesh model assemble --glb .\model.glb --contour dual --output .\dual.glb
& $mesh model assemble --glb .\model.glb --contour closing --postprocess trim-smooth --output .\closed.glb
& $mesh model assemble --glb .\model.glb --contour solid --postprocess trim-smooth --reduction midpoint --output .\solid.glb
& $mesh model assemble --glb .\model.glb --contour band --postprocess trim-smooth --reduction midpoint --uv-mode pec --output .\band.glb
& $mesh preview --glb .\dual.glb --compare .\closed.glb --split 50 --output .\comparison.png
```

### Choose a reducer

The Rust exporter accepts `--reduction quadric` (default), `--reduction checked` or `--reduction midpoint`. Quadric uses accumulated double-precision plane costs. Midpoint reconstructs single-precision face planes each round. It tests neighboring links, candidate costs, sliver quality and face orientation. Mutually preferred pairs collapse together. Use a closed surface with up to one million points and one million faces at the start of reduction. The midpoint path rejects oversized neighborhoods and stops after at most 160 rounds. Check the actual triangle count in the receipt.

```powershell
& $mesh model assemble --glb .\model.glb --contour closing --postprocess trim-smooth --reduction midpoint --output .\midpoint.glb
```

The default contour, cleanup and reduction remain unchanged. Each setting is independent. Closing, Solid and Narrow band can seal openings. Trimming can remove isolated parts. These choices only apply to Rust exports.

**Checked quadric** tests each surviving face in a proposed edge collapse against its new neighbors and the remaining surface. A spatial index refits every moved face before the next trial. The same check runs on the final projection moves for tetrahedra and dual contouring. The report counts rejected edge trials and projection moves independently. The reducer accepts at most one million extracted faces and enforces a search budget per pass. It does not repair every preexisting crossing. Inspect the final GLB after coordinate restoration. This mode also runs an extended audit for standalone `model assemble`.

```powershell
& $mesh model assemble --glb .\model.glb --reduction checked --output .\checked.glb
```

### Check intersections

```powershell
$info = & $mesh --output-format json inspect --glb .\model.glb --overlaps | ConvertFrom-Json -Depth 24
$info.overlaps.geometry
$info.overlaps.uv
```

The extended audit checks open triangle interiors. A noncoplanar pair must share a segment of positive length inside both faces. Coplanar and UV pairs need positive overlapping area. Shared edges, vertex contacts and point tangencies are excluded. Degenerate faces are skipped and counted separately. UV stacking can be intentional.

Each search builds a balanced bounds hierarchy. It counts only pairs surviving box rejection as tested. Arithmetic uses float64 with local roundoff bounds on the decoded float32 coordinates. Very shallow or nearly coplanar contacts can be ambiguous. The first twelve reported pairs use zero-based source triangle IDs. Each search allows 1,500,000 candidate pairs and 24,000,000 node visits per 150,000 nondegenerate triangles, rounding up to a whole block with a maximum of ten blocks. The first exhausted budget ends the scan. A partial search raises `overlap_limit_reached` and never establishes an absence of intersections.

### Index an expanded native GLB

```powershell
& $mesh export --glb .\midpoint.glb --part indexed --output .\compact.glb
& $mesh preview --glb .\midpoint.glb --compare .\compact.glb --split 50 --output .\round-trip.png
```

The standard native writer retains a separate corner for every triangle index. Indexing reuses the first occurrence of each identical position, normal and UV tuple. It keeps all eight float bit patterns, including signed zeros. A UV seam or a hard normal still has distinct vertices. Only a file with sequential indices that the native encoder reproduces byte for byte qualifies. Indexing rejects a third-party file, a changed sampler, an already compacted file or a result that would save no bytes. Before saving, the reader checks every corner, each map and all inspection fields apart from byte and vertex counts. Use `--part model` for the original bytes.

### Replay the synthetic export stages

The dedicated caddy trace mode `--capture contour` records the final signed corner field and four ordered meshes. Each observation runs inside the pinned rootless reference container. A separate `--capture decoders` recording can provide the raw surface. Check all eight model outputs before combining those recordings. The offline comparison does this automatically.

```powershell
& $mesh --output-format json model compare-contour --reference .\contour
& $mesh --output-format json model compare-contour --reference .\contour --decoders .\decoders
```

To run only the isolated Hybrid exporter, use the recorded synthetic decoder output. The following commands still require the running rootless machine and the qualified GPU. The worker mounts no weights. It receives 222,953,088 verified bytes of packed coordinates, positions, indices and material channels over the private pipe. Both processes verify the payload. It restores the original bfloat16 materials only after verifying that the float32 archive round-trips exactly.

```powershell
$caddy = '..\teamy-docs\.scratch\trellis\caddy-input\input.png'
& $mesh --output-format json model admission --reference-export
& $mesh model trace --image $caddy --capture contour --decoders .\decoders --output .\export-only
& $mesh model compare-contour --reference .\export-only --decoders .\decoders
```

Four Hybrid jobs and seven instrumented caddy traces each measured an increase of 1,075 MiB in peak active allocator bytes during export, rounded up. Their preexisting CUDA pools covered the allocations. The replay starts a separate process with a 3,072 MiB enforced allocator limit. Its cold admission adds 1,662 MiB for setup, 935 MiB of additional device allowance, a 2,048 MiB safety reserve and outstanding reservations. That requires at least 7,717 MiB free before pending reservations. The ordinary Turbo Hybrid prediction still requires 20,294 MiB. The replay receipt identifies imported inference observations. Check the export stage's device samples separately from allocator measurements.

The first comparison replays centroid extraction, sheet splitting and cleanup independently, then chains them from the signed field. It also runs two simplifiers on the same pre-reduction positions and indices. The midpoint diagnostic rebuilds float32 face planes, checks the link condition and face flips, adds a skinny-triangle penalty, and only collapses mutually cheapest endpoint matches. It keeps the link check even if a requested target cannot be reached. Its decisions and input limits are deliberately reported separately from the ordinary f64 quadric reducer. The directed distances sample every vertex and face centroid against the opposing triangle surface. They do not bound the continuous distance between the two surfaces.

Adding `--decoders` to the comparison builds fresh Closing and Solid fields. Only observed corners contribute to the sign counts. The intersection over union covers negative samples. An empty union has no score. The RMS and peak error use the recorded corners within 1.5 grid pitches of zero. Positions, distances and errors remain in the shared model frame.

For the weight-free diagnostic only, add `--partition` to the contour replay command that supplies `--decoders`. It captures the intermediate shell points, nearest points, tetrahedral sites, adjacency, masks, capacities and terminal labels. This takes 30 frames including the original 20. `model compare-contour` then compares four stages separately.

1. Group the recorded samples and compare the perturbed float32 coordinates in recorded order.
2. Rebuild Delaunay from the observed sites. Compare sorted interior tetrahedron sets. The report says whether the four device bounding sites were retained.
3. Solve the observed graph, rebuild costs on the same tetrahedra and shell classifications and solve again. Each result includes both objective values and the changed label count.
4. When raw decoders are supplied, `partition_field` uses the recorded sites and adjacency. It recomputes the centroid distances, labels and final field. The separate `solid` result starts with the raw decoder geometry alone.
5. The `band` comparison fits the eight-centroid variant from the raw decoder geometry. It measures closest-point, shell and perturbed site agreement, sign and distance errors, the initial dual surface, split sheets and the smoothed output. Captured shell coordinates are query inputs for the standalone closest-point check only. The fitted surface never reads them.

An observation run can take extra time. Keep these results separate from generation latency.

Use `model compare-contour --reference FIRST --peer SECOND` for two verified export-only recordings of the same decoder packets. This comparison loads no model. It counts changed grid entries, checks ordered geometry after each operation and measures distances in both directions after smoothing and reduction. The `native_*` count fields in this mode describe the second recording. Mesh reports component errors only when corresponding vertices can be identified. See the [weight-free comparison](qualification.md#isolated-export-replay-on-decoder-packets).

## Optional surface cleanup

Use `--postprocess trim` to remove components with fewer than `max(1, floor(largest_face_count / 100))` faces. Faces sharing any vertex are connected. A component exactly at the cutoff survives. Winding and enclosure do not select components. Trimming retains the source order of surviving vertices and faces.

`--postprocess trim-smooth` runs the same trim followed by 20 Taubin smoothing pairs with weights 0.5 then −0.53. Each pass averages the unique adjacent vertices from the previous pass. It sums higher vertex IDs in increasing order, then lower IDs in increasing order. The numerical recipe follows the enabled postprocessing operations of the pinned solid remesher. The preceding surface extraction and following simplification and atlas construction have their own implementations.

```powershell
& $mesh model assemble --glb .\model.glb --postprocess trim --output .\trimmed.glb
& $mesh model assemble --glb .\model.glb --postprocess trim-smooth --output .\smoothed.glb
```

Cleanup runs before triangle reduction. The `postprocess` report gives `mode`, `input_triangles`, `removed_components`, `removed_triangles` and `smoothing_pairs`. The input and removed counts refer to the extracted surface. The final GLB audit describes the reduced model. Smoothing changes silhouettes and small features. Trimming can remove intentional islands. The default is `none`. Preserving the original faces and requesting cleanup together is rejected.

## Adaptive UV charts

Use `--uv-mode pec` with the Rust exporter to try parallel edge collapse (PEC) for UV segmentation. This operation groups adjacent **faces** into texture regions. It preserves the reduced mesh positions and triangle order. `--uv-mode planar` selects the original atlas and remains the default. The UV choice is independent of the surface preset.

```powershell
& $mesh --output-format json model assemble --glb .\source.glb --preserve --uv-mode pec --texture 1024 --output .\repacked.glb
& $mesh --output-format json inspect --glb .\repacked.glb --overlaps
```

PEC starts with manifold edge pairs. Each parallel round merges mutually cheapest normal cones at up to one radian. The cost tie break uses a millionth of a radian and sorted edge IDs. Regions below eight faces may join a neighbor up to two radians. Principal component analysis projects each region onto a plane. The exporter tests winding, distortion and overlap. It tries least squares conformal mapping on unsuitable projections using two pinned vertices and angle-based coefficients. A bounded conjugate-gradient solver works directly on each triangle’s two real equations. Failed or folded layouts are split at the median face centroid along the longest extent.

Accepted charts are rotated in 16 increments, scaled by their surface area, packed in shelves and checked again at float32 precision. The texture rasterizer projects covered texel centers onto the raw geometry and fills holes using the same multiscale reconstruction as [material transfer](#transfer-materials-to-an-existing-layout). `postprocess.uv` reports the initial region count, accepted projected and conformal patches, subdivisions and texel coverage. The chart count is both `regions + splits` and `projected + conformal`. Covered and filled texels sum to the requested texture area.

The PEC path has a 4,096-chart limit and explicit work budgets for grouping, parameterization and overlap testing. Very narrow triangles or a texture that cannot accommodate the charts can produce a diagnostic. The shelf packing, split strategy and iterative solver are independent native implementations. Final UV coordinates and texture bytes may differ from the isolated Hybrid exporter.

## Transfer materials to an existing layout

`model bake` transfers local materials onto an aligned static textured GLB. No weights, device context or Python runtime are needed. The target must be in the same Y-up world frame as the source. It determines the triangle order, normals, UVs, double-sided setting and map dimensions. The target's colors are used only to measure error. They never fill the output.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
& $mesh model bake --surface "$run\surface" --appearance "$run\appearance" --occupancy $mask64 --onto .\layout.glb --output .\rebake.glb
& $mesh --output-format json model compare-bake --reference .\layout.glb --native .\rebake.glb
& $mesh preview --glb .\layout.glb --compare .\rebake.glb --split 50 --output .\split.png
```

Use `--glb <source.glb>` in place of all three decoder arguments to transfer an existing material. For decoder pairs, omitting `--occupancy` interpolates vertex samples. With a verified 64³ mask, Mesh projects to the same high-resolution surface and samples the sparse material volume trilinearly. Avoid overlapping target UVs. At each texel center, the first face covering it wins. The baker fills empty texels from a weighted image pyramid with bilinear interpolation. It truncates clamped material values to bytes and embeds both PNG maps.

The target supports up to 400,000 triangles and 1,200,000 vertices. Its two maps must have matching dimensions up to 4,096 on each side. Bakes reject a layout with no covered texel centers. Reopening the emitted bytes verifies every face, position, normal and UV. `model compare-bake` can repeat the verification without decoder files, rasterizing the target UV mask and measuring the five saved channels in the painted region and the gaps separately. The [saved caddy comparison](qualification.md#fixed-layout-material-transfer) uses a reference geometry and layout, so it measures material transfer alone.

## Native CUDA sampling

Select `worker start --backend native-cuda` in the standard executable or **Start CUDA worker** in Setup. This option uses the same Windows native binary and the cached LibTorch 2.11.0+cu128 distribution. It requires the single qualified RTX 4090. Choose Turbo and the Rust exporter. For CPU-only work explicitly select `native-cpu`. No worker falls back to another device, model or precision on a guard failure.

The native supervisor keeps CUDA hidden. In `native-cuda` mode it owns the model lease and retains the CPU encoder, dense structure decoder and most recent decoded pair. Four sampling stages and three sparse decoder passes each run in a fresh hidden child of that supervisor. A child must match the current worker generation, active job, settings, private stage request and model lock. It verifies the checkpoint and loads just the selected parameter prefix. The CPU stages hold no copy of those accelerator weights. Each child exits before the next stage, releasing its device context. A warm worker can reuse host modules. Each new prediction pays the per-stage loading cost on CUDA. A warm rebake of a matching pair starts no CUDA process.

Each native pass has a measured private allocator peak and a hard cap derived from the largest recorded value for that pass. Mesh allows 25% variation, adds 256 MiB and rounds up to a 256 MiB boundary. The admission budget follows this calculation even when the existing allocator cap is tighter. A cold check charges the full budget, 1,662 MiB for setup, 32 MiB of additional device overhead, 2,048 MiB safety and any pending reservations. The setup and overhead allowances come from the conservative historical Turbo Hybrid measurements. They include the original desktop baseline. The allocator measurement excludes that baseline. The complete pipeline takes the largest bound because the child processes run one at a time.

| `model admission --native-stage` | Measured peak MiB | Allocator cap MiB | Cold free MiB before additional reservations |
| --- | ---: | ---: | ---: |
| `dino` | 1,626 | 2,304 | 6,046 |
| `structure` | 3,196 | 4,096 | 8,094 |
| `decode-structure` | 580 | 1,024 | 4,766 |
| `shape512` | 2,906 | 4,096 | 7,838 |
| `decode-cascade` | 1,578 | 2,304 | 6,046 |
| `shape1024` | 3,704 | 5,120 | 8,862 |
| `decode-surface` | 3,138 | 4,352 | 8,094 |
| `texture` | 3,700 | 5,120 | 8,862 |
| `decode-texture` | 3,134 | 4,352 | 8,094 |
| `pipeline` | 3,704 | 5,120 | 8,862 |

The [measurements](qualification.md#measured-cuda-passes) include standalone and complete worker passes. The BF16 worker raised the measured structure peak to 3,196 MiB. Its admission budget is 4,352 MiB and the enforced cap remains 4,096 MiB. Use `model admission --native-stage pipeline` to inspect the cold estimate for a native job. This command does not reserve a device. Each pass uses its own budget at execution. The isolated Turbo Hybrid reference still requires 20,294 MiB before pending reservations. With 10,645 MiB free and none pending, an otherwise idle RTX 4090 can admit the native pipeline and lacks 9,649 MiB for the reference. An active game or a held inference lock defers either path. Resident apps count against free memory independently of game detection.

The standalone `model sample --cuda` and `model structure --cuda` commands also expose `--precision bf16` for controlled comparisons. The default is `f32`. In these experiments the neural operators use the selected arithmetic, and dense logits, sampler state, Euler updates and saved tensors use float32. The device cap, admission checks, token limits, threshold, model and seed are unchanged. A sampling checkpoint includes its precision. Worker-owned commands reject an explicit precision change even if the stage request is modified. See [controlled sampler comparisons](qualification.md#precision-and-controlled-sampler-inputs).

The child enforces the cap for its exact stage before transferring parameters. It checks the shared mutex, pending reservations, Steam and game activity before touching CUDA. It repeats checks before moving parameters, before inference, at each Euler step and before each level of sparse decoding. It synchronizes after every transformer block so the host measures completed work and can stop before queuing more blocks. A second thread checks the private control files for parent loss or cancellation while a kernel, file read or neighborhood calculation runs. The parent waits for the exact process handle. If the child remains alive after 20 seconds the parent terminates that child and reports the failed acknowledgement.

Transformer evaluations and sparse convolutions run on CUDA. Each sparse tile gathers the same neighbors in the same kernel order as the CPU decoder. The grid and neighborhood indices are built on the CPU. A fence every 16 tiles bounds queued work. Weights keep their checkpoint storage format with float32 projections. `NVIDIA_TF32_OVERRIDE=0` disables TF32. Noise, timestep features and Euler updates use the CPU so that their seeds and arithmetic stay aligned. The child starts with a LibTorch allocation limit of half the board for CUDA initialization. Before transferring weights, the bridge checks the live allocator, applies the smaller per-stage cap and reads the limit back. During work Mesh checks capacity for the remaining portion of that cap as well as safety and pending reservations. A stricter existing limit stays in effect. This requires local CUDA headers at build time. At completion the child synchronizes, releases cuBLAS workspaces, empties its own cache and requires zero current allocated and reserved bytes before reporting peak values. The driver context remains separate and ends with the child. The pass also reports board-level samples taken before initialization, during execution and before and after cache release. Minimum free and minimum uncommitted capacity can occur at different times. Each observation deducts the pending reservation at that instant. Only the allocator statistics measure the child's own memory. The standard CUDA path accepts up to 13,422 tokens per flow or fine decoder and 3,269 coarse cells for cascade decoding, based on the full caddy workload. A larger mask fails explicitly. The separate [CPU-staged comparison](#production-tensor-diagnostics) uses smaller device pages and the same hard allocator limits. Device-specific checkpoint formats prevent accidental CPU and CUDA mixing.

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

### Native CUDA BF16 worker

Select **Start CUDA BF16** or `worker start --backend native-cuda-bf16` for a separate, experimental Turbo worker. The Rust sampler runs bfloat16 transformer operations with an embedded CUDA attention kernel for the RTX 4090. The encoder uses float16 parameter rounding, float32 computation and CUDA rotary phases. It generates both image conditions directly from the input PNG. The four flows use float32 state, CPU Gaussian noise and CUDA Euler updates. The structure flow batches the two guidance branches, the coarse flow builds its sparse phases on CUDA, and both fine flows stream their hidden states through bounded pages. The dense and three sparse decoders use float32, with 2,048 rows per sparse projection page. The sparse passes now stage a bounded read-only source grid for each convolution when it fits. The child and supervisor verify the cache limit and reject diagnostic flags on a worker request. The [cached worker replay](qualification.md#cached-native-worker-replay) checked both GLBs and all native sample steps. Rust builds the final indexed mesh and material atlas on the CPU.

Select **Start BF16 VAE** or `worker start --backend native-cuda-bf16-vae` to use the same encoder and flows with bfloat16 sparse decoders. The dense decoder stays in float32. The cascade uses cached neighbours. The final two decoders use the measured `grid` matrix shapes below. The [pinned caddy replay](qualification.md#native-bf16-vae-worker) verifies both measured latent endpoints and every pre-remesh position, triangle index and material value. The output runs through the regular Rust remesher, simplifier, UV packing and CPU material bake.

Build the native sibling with `TEAMY_MESH_BUILD_WARP=1` and the local CUDA toolkit. Format 6 is specific to the two BF16 VAE workers. A saved format 5 job needs its original BF16 worker with float32 sparse decoders. Worker-owned format 5 checkpoints bind each step to this backend, precision, stage arithmetic and input digests. Format 4 used the Windows normal draw. Those earlier observations remain available for comparison, but resuming them with the new transform would mix trajectories. Standalone format 3 observations remain separate. No trace files are read during generation. Ordinary inputs retain the previously measured limits of 3,269 coarse and 13,422 fine cells. The two measured synthetic masks have exact digest exceptions for 3,280 and 13,469 cells. Larger or unrelated masks above those limits stop the GPU job. Choose the CPU backend explicitly for a new job if needed. See the [independent worker comparison](qualification.md#native-cuda-bf16-with-fused-normal-draws) for the measured scope.

### Single-job CUDA session

Choose **Start session** or `worker start --backend native-cuda-session` to reuse the CUDA context across the nine passes of one BF16 VAE generation. The parent verifies the active job before starting one private child. The child accepts a finite sequence of typed commands. Each request binds its digest to the current scratch directory and stage. Only a flow restored from a completed checkpoint may be skipped. The worker-specific `model cuda-session` entry point rejects standalone launches.

Fine shape and texture keep the residual state on the device. Key and value tiles use the tensor-core lane order validated in the paired-layout experiment. The neural precision, key coverage, reduction order, checkpoint arithmetic and grid bounds are unchanged. See `attention_layout` in the stage receipt. The session uses `batched` for fine shape and texture. The per-pass BF16 VAE worker uses `qkv`. Both expose `attention_cache_bytes`. The session also reports `residual_page_bytes`. Both sizes are part of the measured allocator peak.

The child keeps the shared GPU mutex for the full sequence. Before every pass it repeats admission on the owning thread and takes three readings before loading. Each pass keeps its own enforced allocator limit and must report zero live and reserved bytes after release. The driver context can remain allocated between stages. Current free memory already includes this cost, and the budget gives the process no context credit. The child exits before CPU surface assembly. A later revision with matching image, seed and variant can reuse the retained CPU decode without launching a child.

The `session_pid` field on each stage comes from the parent's owned child handle after a matching response. Use it as historical evidence only. The worker never controls an unrelated process by number. A lost parent, cancellation, active game or idle timeout shuts down the channel. Retry with the same selected backend and immutable job inputs.

### Sharing verified Turbo weights

With at least 24 GiB of physical and commit headroom at the start of the structure sampler, the session can read the 10,338,297,744-byte Turbo checkpoint once. It verifies the complete pinned digest, BF16 types, tensor names and payload sizes before making any group available. Four groups contain 640 tensors each. Each pass uploads its own group to the GPU and releases it at the pass boundary. Pending groups stay in RAM, without a new parameter file. A retry can skip completed groups.

If host memory is below the initial threshold, each pass reads the complete file for verification and keeps only its own prefix. When either kind of headroom falls below 12 GiB, a pressure check releases pending groups. A memory failure during the initial full read aborts the load. Changing the model source mid-session is an error. Pending groups are also released on cancellation and at session exit. Neither path changes the stage precision or the allocator cap.

### Batched queries

For a synthetic `model sample` check, `--evaluation warp-batched-fma` uses the same paired key and value layout as `warp-packed-fma`. The grid can submit up to eight independent 1,024-query pages over three heads together. Only a short final page may contain padding. Key lengths, arithmetic, global softmax and checkpoint inputs are unchanged. Every output page has two independently checked guard regions. The startup check uses channel and page markers, two unequal page groups and a 157-row tail. The standalone diagnostic requires the qualified 13,469-row synthetic fine and texture inputs. The supervised session uses the same page grouping within the existing worker limits. It keeps the v6 numerical recipe in the checkpoint. Older receipts with `packed` are still readable.

## Intermediate grids

After structure and cascade decoding the native worker retains the exact 32³ and 64³ occupancy masks used by the next stage. They total 288 KiB in the current job directory, separate from the retry chain. Treat these as private image-derived files. The worker publishes each digest only after an atomic no-overwrite save. A missing optional grid does not prevent generation. An export-only cache hit has no new decoder outputs.

The [Volume page](studio.md#inspect-a-work-in-progress) validates the recorded digest, counts binary flags, skips shared cell faces and rotates the preview from model Z-up to glTF Y-up. It uses the same rasterizer and camera as the final viewport. Navigation away from the grid returns to ordinary job status or the inspected GLB. The preview never replaces the job result.

## Resuming an interrupted worker job

Use `job retry --id <id>` after the original job reaches a terminal state and the cause of the interruption clears. Restart the same native backend if necessary. Changing the worker backend requires a fresh submission, including switching between CUDA modes. A retry gets its own ID and result. A fresh submission starts an independent checkpoint chain. For a cold benchmark, use a new submission on an unloaded worker.

The Jobs page and `job progress` expose the last acknowledged native checkpoint. `last_checkpoint.restored` is true after a retry verifies a stored step. It changes to false when that job saves a new step. Model loading, measurement and later cancellation preserve the last receipt. A crash between writing the packet and publishing its receipt can leave the display one step behind. Retry validates actual files before reuse.

The first native job in each retry chain owns up to four private `flow-<stage>.resume` files beside its retained input. A single packet contains a JSON header, newline and the latest complete little-endian float tensor. The worker stages and flushes the packet before replacing the previous one. The current cell limits bound total payload per chain to under 11 MiB. Keep these image-derived records private. They persist across worker exits and idle release with the other job data.

A retry recomputes image conditioning and dependent decoder inputs. It validates the stage, device, model digest, precision, effective seed, conditioning, masks, shape dependency, size, finiteness and latent digest before using any stored step. A complete pass skips the corresponding network. An incomplete pass reports the remaining block count and continues with the next step. A corrupt packet fails the retry with a diagnostic. Use a fresh submission to regenerate from scratch. An interrupted block or decoder restarts from its preceding committed boundary.

## Production tensor diagnostics

[Compare complete or individual stages](qualification.md#isolating-differences-from-the-production-reference) from the pinned synthetic caddy. A dedicated `model trace` session uses the normal host lease, admission gates, guarded reference and cancellation. The SDK identifies all eight tensors by an ordered manifest. `model compare-trace` validates the stored payloads and the checkpoint lineage without starting the model. A missing or nonfinite value is an error. The comparison reports measurements and grid overlap without declaring a tolerance from one prediction.

Use `model compare-trace --reference <capture> --conditioning <features.f32>` to [measure DINOv3 differences](qualification.md#conditioning-before-and-after-rounding) before and after bfloat16 conversion. This read-only calculation can use saved encoder output from either native device.

For a [layer comparison](qualification.md#structure-operator-observations), opt into `model trace --operators` or `Client::trace_caddy_diagnostic` with observations enabled. The additional packet records a sample of the image branch on each structure step. The eighth packet still ends a standard capture. In a dedicated CUDA shell pass the complete capture directory to `model sample --operators` and use the matching conditioning. The stand-alone pass requires an uninterrupted seed 42 Turbo structure schedule. A regular worker never enables this diagnostic. Only the comparison metrics belong in shared reports. Keep captured activations, the input and licensed weights local.

The [structure evaluation controls](qualification.md#structure-evaluation-controls) use the captured Turbo conditioning and require `model sample --cuda --operators <capture> --precision bf16`. The optional `--evaluation cuda-clock` computes the time features on the accelerator. The `paired` setting also batches the two guided evaluations, negative first. The `full-attention` setting adds one fused attention call over all queries per layer. It refuses a quadratic math fallback. These three controls keep the original CPU noise and Euler arithmetic. Format 3 descriptors record these choices and cannot resume regular jobs.

New operator traces also compare the complete image-branch activations and the three operands at PyTorch attention calls using SHA-256 of contiguous CPU bytes in their original dtype. The receipt reports equality separately from the sampled errors. Earlier observation files have no complete-activation verdict.

The [optional RTX 4090 attention study](qualification.md#native-cuda-attention-on-rtx-4090) needs `TEAMY_MESH_BUILD_WARP=1` at build time. `--warp-study` tests 64 arithmetic choices against one complete first-layer activation without changing the trajectory. `--evaluation warp` uses mode 21 for both attention modules throughout the structure sampler. `warp-mlp` also evaluates all 4,096 feed-forward positions together. The `warp-euler` option also evaluates guidance and Euler updates on CUDA. All use the normal structure allocator limit. Worker defaults are unchanged.

[Native conditioning and the first two grids](qualification.md#native-conditioning-and-the-first-two-grids) compares six encoder configurations. Use `model encode --cuda --evaluation phase --storage f16 --attention sdpa --image <caddy.png> --compare <capture> --output <new-folder>` for CUDA rotary phase with CPU frequencies on the pinned caddy. The coarse `model sample --cuda --stage shape512 --precision bf16 --evaluation warp-euler` pass requires the exact caddy features and 32³ occupancy grid. Supply those files with `--conditioning` and `--occupancy`. The options `warp-spatial` and `warp-frequency` move the sparse rotary phase and then the inverse frequencies to CUDA. These standalone checks reject a partial trajectory, a mismatched input, a changed schedule or a worker parent.

The standalone `warp-stream` setting is for the pinned 13,469-cell caddy after [the sparse rotary comparison](qualification.md#sparse-rotary-calculation). The full hidden state stays on the host. Two CUDA pages of 8,192 and 5,277 rows feed each block. Each attention launch covers up to 1,024 queries and three heads. The kernel accumulates across both key segments in reverse 32-key tiles before applying one normalization. The host checks attention on both sides of the page boundary and at the final valid row. Unknown masks, mismatched weights, changed features or a different precision cannot reuse this mode. Step files commit their descriptor only after the payload and require matching mode, input digests and precision on resume.

### Sparse operator controls

`model trace --sparse-operators` and `Client::trace_caddy_sparse` add two optional measurements to a synthetic reference capture. Use a fresh, dedicated, rootless offline capture. This is exclusive with the structure-only operator option. No general image or interactive job can enable these hooks. See [measured results](qualification.md#fine-shape-and-texture-observations).

The standalone `model sample --cuda --precision bf16 --evaluation warp-stream` mode accepts the fixed Turbo caddy, seed 42, for `shape1024` or `texture`. The hidden state stays on the host between layers. The native kernel evaluates three heads at once, with up to 1,024 query rows and key pages of at most 8,192 rows. It performs one continuous softmax over all keys. `warp-padded` keeps the final feed-forward projection at a fixed page size. `warp-fixed` applies the same rule to the final velocity projection. The setting is part of the checkpoint identity. Supply `--operators <capture>` only on a fresh complete trajectory. Instrumented projection experiments use identical inputs and never replace a predicted result.

Texture accepts either the original isolated shape or the terminal `.f32` from a matching native fine-shape run with its adjacent descriptor. The latter requires the same image features, occupancy digest, precision, evaluation, weights, variant and seed. Compare the result with `model compare-trace --reference <capture> --checkpoint <texture-step-12.json> --shape-checkpoint <shape-step-04.json>` or `TraceStepComparison::measure_chain`. The report includes differences in shape conditioning before and after bfloat16 rounding. Omit the parent only for an exact-input comparison.

`model decode --cuda --stream` keeps sparse feature grids on the host and processes at most 2,048 source rows per projection. The default uses float32. The standalone `--precision bf16` option uses bfloat16 linear and convolution layers, activation math and learned diagonal products. Each receipt records the selected precision. The GPU reservation and allocator ceilings remain unchanged. The receipt includes `host_page_rows`. The ordinary in-core decoder retains its original input limits. The larger standalone comparison requires the exact pinned synthetic occupancy digest.

Add `--cache-neighbors` for a bounded source copy with either float32 or bfloat16. This can stage a read-only input grid before gathering projection pages on CUDA. Each convolution releases its own copy. The limit is 64 MiB during the cascade and 448 MiB during surface and material decoding. Larger source grids keep the ordinary paged path. The `cached_source_bytes` receipt gives the largest actual copy. See [decoder measurements](qualification.md#paged-bfloat16-decoder-controls).

### Sparse Euler arithmetic

The additional `--step-inputs` option on `model trace --sparse-operators` selects `Client::trace_caddy_steps`. It records the current state, network velocity, denoised estimate and derivative for each of four fine-shape and twelve texture updates. Eight additional float32 packets use 110,338,048 bytes in total. The observer copies values to the CPU and restores the original function even on cancellation. Keep all capture files local.

`model compare-trace --reference <capture> --updates shape1024` or `--updates texture` uses `StepReplay::measure`. Each operation starts from the recorded operands of that operation. The comparison separates individual rounding errors from accumulated error. The extra multiply-by-reciprocal and fused multiply-add trials do not affect generation. Pass `--native-steps <directory>` to verify every matching native state after each update. If the texture trajectory used its own shape, also pass `--shape-checkpoint <shape-step-04.json>`. No weights or device are required to inspect the retained data.

### Native normal draws

The BF16 worker samples uniform float32 values from the seeded CPU generator in LibTorch. Its [Box–Muller transform](../src/model/native/gaussian.rs) groups 16 floats and uses explicit fused operations in the logarithm and trigonometric approximations. This altered Rust implementation uses Cephes approximations from `ATen/native/cpu/avx_mathfun.h` by Giovanni Garberoglio, based on Julien Pommier’s work. The original notice and license remain in the source. The CPU and float32 GPU backends retain their prior normal generator.

Compare either local stream with an observed first input using `model compare-trace --reference <capture> --noise shape1024` or `--noise texture`. Add `--fused` for the Rust transform. The standalone modes `warp-euler-fma`, `warp-spatial-fma` and `warp-fixed-fma` reproduce the worker's structure, coarse and fine arithmetic. They change only the draw relative to their unsuffixed controls.

The BF16 VAE worker now retains projected self-attention pages on CUDA for the duration of one block in the two fine samplers. `warp-cached-fma` is the explicit standalone control. The [measured replay](qualification.md#caching-fine-attention-pages) covers all checkpoint arrays and both exports. Page placement does not change the mathematical recipe or the worker's format 6 descriptors. The hidden state returns to the host between blocks. Each projection page has at most 8,192 positions. The optional second page has at most 5,277. Each kernel launch handles at most three heads and 1,024 queries with one normalization over all keys. The original game, lease, allocator, memory and cancellation checks remain in effect. In a stage memory receipt, `attention_cache_bytes` counts the three BF16 arrays at the observed token count, excluding temporary transposes and the attention output. This is part of the allocator peak.

### Comparing decoder output before export

The dedicated `model trace --capture decoders` mode adds four subdivision masks, packed voxel coordinates, vertex positions, triangle indices and six material components per cell. The raw arrays stay local. Only the pinned transparent caddy can enable this capture. Twenty-five pages use the same per-frame size limit as the original eight tensors. Rust verifies hashes, per-page dimensions, every index, finite components and the reconstruction of voxel coordinates from the four child masks.

Use `model compare --surface <folder> --appearance <folder> --capture <directory>` to align both decodes by cell. This is an offline file comparison. It requires the same decoder weights and input occupancy. The report distinguishes input identity, changed winding or diagonals, subdivision differences and per-component errors. A valid comparison can return `passed=false`. The GLB exporter is downstream of this measurement.

### Decoder layer observations

Use `model trace --capture decoder-layers` to record the SHA-256 digest, dimensions and operator code of every selected BF16 decoder activation. There are 204 observations per decoder. The isolated observer buffers both small tables until the original eight packets are complete. It never writes full activation arrays. Use a new dedicated diagnostic folder for each capture.

Pass that folder as `--layer-reference <folder>` to `model decode --cuda --stream --cache-neighbors --precision bf16` for surface or texture. The native observer requires matching pinned latents and occupancy. The `layers` array compares the two complete byte sequences by digest after reassembling projection pages in original row order. Recorded mismatches never alter an activation or a child decision.

The optional `--batch gather` changes only the convolution batching to the 512 MiB gather limit reached by the isolated reference. It computes the largest whole row count for each width. The alternative `--batch wide` additionally uses 16,384-row residual projections. For grids longer than one such page, `--batch fixed` adds zeros to a short final page and discards the extra rows after the two MLP projections. The `--batch matrix` control instead requires an entire residual input to fit in 256 MiB of BF16 features. Its expansion uses in-place SiLU like the isolated model. The `--batch grid` control also computes the child scores and output projection as whole matrices with a 448 MiB input ceiling. The standalone batch controls require the synthetic observation. The BF16 VAE worker selects its own fixed recipe and rejects diagnostic requests. All paths keep the existing hard CUDA allocator ceilings. The `batch` field and maximum `host_page_rows` distinguish them in receipts. See [decoder observations](qualification.md#decoder-activation-digests).

## Isolated Python reference

The reference path is explicitly selected with `worker start --backend reference`. Windows, an already running rootless WSL Podman connection and immutable local image `f9bcc7bf7b9bf2e6bfadb650b39e89d2e4fb3845ae041bd203dadfc598452c0f` are required. Mesh uses `--pull=never`, no network, a read-only root, an unprivileged user, dropped capabilities, disabled privilege escalation and a bounded process count. Only the selected files and required driver components are mounted read-only. The GPU worker passes `/dev/dxg`. CPU probes omit GPU devices. Python is executed only inside that image. Job data travels over the container streams.

### GPU admission

`model admission --variant turbo --exporter hybrid` reports a one-sample cold-start estimate. The SDK equivalent is `Client::gpu_admission`. Neither starts a container or touches a model. The estimate expires immediately. Before starting the reference, Mesh acquires `Local\TeamyInferenceBenchmarkGpu0` exclusively and takes three new readings. The lease remains held during idle and shutdown. Other participating model owners cannot acquire it concurrently.

Mesh reads GPU 0's memory, utilization and process types together. A dedicated compute context (`C`) in a different process blocks startup. Windows reports many ordinary applications as mixed graphics and compute (`C+G`). Mesh checks these for known inference and WSL workers. A mixed context alone cannot identify an unrelated application as a compute job. It excludes the current process and the exact `teamy-transcriber.exe` name from compute conflicts. Both still count against free memory. An unreadable process inventory blocks startup. Only the conflict decision is retained. Utilization alone cannot veto a load. After cold admission the isolated reference may see its own WSL context. Windows cannot distinguish individual jobs within that context. Other compute, games and unavailable process data still block work. The lease, live memory limits and pending reservations remain in force.

The [matched synthetic measurements](../../teamy-docs/src/trellis-2.md) recorded the maximum per-process PyTorch reserve and a device-wide high-water mark, without separate per-stage allocator peaks. Mesh budgets the remaining portion of the measured PyTorch peak at every boundary. The smallest rounded-up gap between the observed device and allocator peaks was 1,662 MiB, including the original desktop baseline. Mesh uses that value as a one-time conservative setup allowance before initialization. Subsequent free-memory readings already include the initialized CUDA context. The extra exporter allowance is the remainder of each historical gap. These allowances are estimates, since the original run did not separately record driver allocations. Texture, geometry and other input changes can increase working memory.

| Variant and exporter | Measured PyTorch peak MiB | Exporter allowance MiB | Cold free MiB including setup and 2 GiB safety |
| --- | ---: | ---: | ---: |
| Turbo Hybrid | 16,552 | 32 | 20,294 |
| Stock Hybrid | 17,088 | 32 | 20,830 |
| Turbo Native | 16,552 | 0 | 20,262 |
| Stock Native | 17,088 | 0 | 20,798 |
| Turbo Voyager | 16,626 | 935 | 21,271 |
| Stock Voyager | 16,650 | 903 | 21,263 |

The driver reading already reflects resident apps. Use `model reserve --mib 512 --seconds 60` only if coordinating additional pending allocations outside the common lock. This writes one aggregate to the selected Mesh profile. The worker reloads reservations on each check, even after detaching. A custom `TEAMY_MESH_HOME` also includes reservations from the standard user profile. An optional `TEAMY_MESH_GPU_COORDINATOR_DIR` adds a third local directory using the same `gpu-pending.json` format. Choose an existing absolute directory before starting the worker. Distinct directories are summed once each. Malformed records, a missing configured coordinator or overflow block admission. Replace it as allocations appear in telemetry, or use `model reserve --mib 0` to clear it. Entries expire after the requested lifetime, up to one hour. This accounting cannot allocate GPU memory or claim or release the common lease. Mesh credits only its own live PyTorch allocation, rounded down and capped at the measured peak and current board use. The reference reports it over stdio and blocks for the host’s approval before CUDA initialization, immediately before loading and before each timed inference or export stage. Mesh checks the remaining budget against current free memory, and polls the safety reserve during work. Utilization is reported separately. VRAM occupancy alone never identifies a game.

Run `.\scripts\Test-MeshReservations.ps1` on the qualified machine to check addition, duplicate paths, an oversubscribed board, cleared entries and a missing coordinator using the CLI. The script creates two private synthetic directories. It samples the board without loading a worker or allocating device tensors. It never writes to the user profile.

New reference results record the isolated PyTorch allocator at the beginning and peak of each timed stage. The incremental reserve is the peak minus the starting reservation. The outer export measurement includes nested operations. Account for this overlap when inspecting measurements. These figures exclude other software and allocations outside PyTorch. In particular, an incremental zero can mean that existing cached blocks were sufficient. The current guard retains the historical envelope until new measurements are independently qualified.

A running Steam app or a recognized game window defers work. The guard checks the foreground immediately and scans visible top-level windows at most once a second per checking thread. A detached process can have no readable foreground window. In that case Mesh also checks executable origins from a read-only process snapshot. Individual inaccessible system processes can remain unidentified. Its local heuristic uses executable origins and window classes, reads no titles, sends no input and changes no focus. Transcriber and common launchers are excluded. Neither GPU utilization nor total occupied memory alone implies gaming. Pressure or game activity releases Mesh’s own reference session. Stop targets only its uniquely named container. Unconfirmed cleanup retires the worker and surfaces the error. Keep other GPU users running. For long CPU work, retry after gaming ends.

The reference export choices invoke the pinned Python pipeline. Its `native` exporter is the upstream option. The Rust exporter is named `rust`. Reconstruction and material baking use independent algorithms. Similar silhouettes or low per-stage numerical errors cannot establish lossless equivalence of generated meshes.
