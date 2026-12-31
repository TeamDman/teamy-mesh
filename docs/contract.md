# Local provider v1

Teamy Mesh owns its queue, profiles, models and published revisions. The caller can be Teamy AI, a local shell, another Rust application or the studio. All use one local worker per profile. The durable queue uses file locks, generation IDs and atomic records under `TEAMY_MESH_HOME`. The SDK and command line are the integration boundary. The file layout is private. No global broker or network service is needed.

## Discovery

Use separate process arguments, independent stderr and stdout, and check the exit code before parsing stdout as a single JSON document. These probes do not start a worker, submit a job or load weights.

```powershell
$mesh = .\scripts\Get-MeshDebugBinary.ps1
& $mesh --output-format json capabilities
& $mesh --output-format json worker status
& $mesh job submit --help
```

### Connecting the development build to Teamy AI

From a sibling Teamy AI checkout, resolve the executable using the private Mesh target assignment. This works with a per-checkout Cargo cache even when the calling shell has its own target. It fails if the assignment is absent, the manifest owner disagrees or the executable path contains a link inside the assigned cache. Resolving the path does not modify the calling shell’s target settings. The following optional configuration commands select the executable for subsequent Teamy AI dispatches. Set `$ai` to the path of your trusted Teamy AI executable first.

```powershell
$mesh = & ..\teamy-mesh\scripts\Get-MeshDebugBinary.ps1 -CheckoutOnly
& $mesh --output-format json capabilities
& $ai config set --provider teamy-mesh --client $mesh
& $ai config validate --provider teamy-mesh
```

Choose `teamy-mesh.exe` for provider requests. The selected Mesh worker launches its own native helper as needed. Only configure software you trust. The helper's ownership checks identify a build directory and cannot authenticate the contents of a binary.

To exercise the handoff from the Mesh checkout, use a trusted local Teamy AI executable and a completed synthetic [nine-stage run](qualification.md#nine-stage-native-cuda-worker). By default the test creates fresh application profiles below Mesh's private scratch directory. It starts one hidden inspection worker through `worker start`, checks configuration and passes the retained GLB through `inspect mesh`. It verifies the two progress counters, geometry counts, provider ID, SHA-256 of the exported GLB and the test owner's clean exit. This loads no model.

```powershell
.\scripts\Test-AiClient.ps1 -TeamyAi $ai -WorkerRun nine-full01 -Run handoff01
```

Use `-Generate` to exercise a cold guarded run. The script reads the backend and expected result from a completed [synthetic BF16 VAE fixture](qualification.md#native-bf16-vae-worker) or [CUDA session](qualification.md#cuda-sessions-with-verified-host-reuse-2026-12-29-utc). It submits only the retained PNG and uses the same approved model cache as Mesh. Use the [verified temporary directory](qualification.md#cached-native-worker-replay) for `-TemporaryOutput` if the source run was stored there. The client and Mesh monitor the same provider job. The test stops only the matching private worker.

```powershell
.\scripts\Test-AiClient.ps1 -TeamyAi $ai -WorkerRun vae-full01 -Run vaeGenerate03 -TemporaryOutput -Generate
```

### Capability response

An example with an inspection worker running follows.

```json
{
  "version": 1,
  "provider": "teamy-mesh",
  "capabilities": [
    {"capability":"generate-mesh","ready":false,"model":"trellis-2-turbo","reason":"Choose reference, native-cpu, native-cuda, native-cuda-full, native-cuda-bf16, native-cuda-bf16-vae, native-cuda-session or native-kandinsky with worker start"},
    {"capability":"inspect-mesh","ready":true,"model":"native-glb","reason":null}
  ]
}
```

Readiness means the selected worker accepts the operation subject to admission. Memory, game, lock and weight checks can still fail before inference. A capacity of four includes the active job. A busy queue rejects new submissions. Keep the caller on the same profile for the whole job. An aggregator should leave worker selection and lifecycle to the user.

When stopping an active owner, `Client::stop` and `worker stop` require a matching final record and released lock. If the owner vanishes without that record, check the worker log before another submission. A status query on a normally inactive profile can report `reason` as `Worker stopped` with no active generation.

## Select the image-to-3D model

Use `model profiles` to discover model families. The default is `trellis-2`. [Kandinsky3D](kandinsky3d.md#job-contract) requires the `native-kandinsky` worker, `job submit --model kandinsky3d` and a choice of `--kandinsky-output geometry` or `textured`. Use `model kandinsky-prepare` and pass its `source_sha256` to `job submit --expect-sha256` to bind the job to the reviewed image. A worker mismatch rejects the job.

For a finished geometry-only revision, check `JobSnapshot::can_add_textures` and call `Client::add_textures(&id, &scope)`, or use `job texture --id JOB`. The returned job has its own ID. The optional `geometry_source` on the snapshot and result contains `id` and `sha256` of the retained internal GLB. Texture retries reuse the validated shape. A fresh retry retains the shape and starts an independent texture checkpoint chain. Re-submit the image to generate a new shape. A concurrent resume of the same recovery chain is rejected until its current job finishes. Check `result.reused_surface` and `result.stage_seconds["retained-geometry"]` on the new job. The original receipt stays unchanged.

A stage using bytes to estimate time remaining waits for at least 1% of a known total. The observed rate can be available sooner. This keeps a small weight header from producing a multi-hour estimate. Item estimates need at least two completed items. Unknown totals have no ETA.

Kandinsky3D texture sampling reports cumulative host-to-device bytes independently of completed updates in `stage_progress`. Its optional `gpu_stages[].texture_transfer` reports `policy` (`auto` or `stream`), FP32 block bytes read after verification (`file_read_bytes`), BF16 bytes sent (`uploaded_bytes`), maximum retained block bytes in host RAM (`peak_host_bytes`), `block_hits` and whether pressure released the cache early (`released`). Cumulative bytes can exceed the installed memory. Use `peak_reserved_bytes` for peak CUDA reservation.

## Submit and observe

```powershell
$accepted = & $mesh --output-format json job submit --capability generate-mesh --model trellis-2-turbo --file .\vessel.png --output .\exports --preset iterate --seed 42 | ConvertFrom-Json
if ($LASTEXITCODE) { throw 'Mesh rejected the request' }
$id = $accepted.id
& $mesh --output-format json job status --id $id
& $mesh --output-format json job progress --id $id
& $mesh --output-format json job list
```

Choose one input. The operation-specific forms `--image` and `--glb` also select the task. A generic `--file` defaults to generation. Use `--capability inspect-mesh --model native-glb --file .\model.glb` to audit a local textured GLB. Generation accepts `trellis-2-turbo` or `trellis-2-stock`. The opt-in `native-cuda`, `native-cuda-full`, `native-cuda-bf16`, `native-cuda-bf16-vae` and `native-cuda-session` workers support Turbo only. Use `Backend::NativeCuda` for seven neural passes on GPU or `Backend::NativeCudaFull` for all nine, both with `Exporter::Rust`. Use `Backend::NativeCudaBf16` for the [nine-pass BF16 variant](native.md#native-cuda-bf16-worker) with the same exporter and its own checkpoint identity. Use `Backend::NativeCudaBf16Vae` to also select bfloat16 sparse decoding. This uses a separate format 6 checkpoint. `Backend::NativeCudaSession` uses those operators with one device process for the entire job. Generation receipts preserve the exact backend. Resume on the same backend, including the choice of image encoder. Omit `--exporter` to use the selected worker's default. Pass `--output` as a parent folder. Mesh writes a unique child per job and retains its own verified copy.

The following excerpt illustrates a queued job. IDs are opaque. Accept additional fields and unknown optional quantities.

```json
{
  "version": 1, "provider": "teamy-mesh",
  "id": "f496d2c100b340388f270a51821bc811",
  "capability": "generate-mesh", "model": "trellis-2-turbo",
  "state": "queued", "stage": "queued",
  "elapsed_ms": 0, "bytes_processed": 0, "bytes_total": 14336,
  "items_processed": 0, "items_total": 1,
  "bytes_per_second": null, "items_per_second": null, "eta_ms": null,
  "progress": {
    "phase": "queued", "elapsed_ms": 0,
    "bytes_done": 0, "bytes_total": 14336,
    "items_done": 0, "items_total": 1,
    "bytes_per_second": null, "items_per_second": null, "eta_seconds": null
  },
  "stage_progress": null, "last_checkpoint": null, "gpu_stages": [], "volume": null, "result": null, "error": null
}
```

- Submission acknowledges queue admission. Poll by returned ID. Avoid replaying an ambiguous submission. Check `job list` first.
- Live states are `queued`, `running` and `cancelling`. Terminal states are `succeeded`, `partial`, `failed` and `cancelled`.
- Top-level bytes measure selected input, and items count completed jobs. A full input byte counter can precede inference. `stage_progress` holds a separate current operation such as transformer blocks. Never add these scopes together. Elapsed time and rates continue to update during long CPU calls without advancing counts. Slow rates display time per item while the underlying rate remains items per second. The optional `eta_basis` reports `items`, `bytes` or `unavailable`. A file check uses byte throughput. A sequence of unequal decoder operations has no countdown. Final streamed decoder cells, indexed source faces and baked output triangles have distinct counts that restart when the phase changes. The nested progress ETA uses seconds. The provider ETA uses milliseconds. Completed, failed, partial and cancelled jobs have no remaining-time estimates. A missing rate or estimate is unknown.
- `last_checkpoint` records the latest native step that this job durably committed or verified on retry. An example is `{"stage":"shape1024","completed":2,"total":4,"restored":false}`. The field can be null or absent. A transformer block by itself has no recovery guarantee. On retry the worker checks the packet again independently of this status field.
- Optional `volume` contains `side` (32 or 64), `occupied` and `sha256` for the latest retained native grid. It represents intermediate support cells. It has no result handle. Read with `Client::volume` or render a still using `preview --job $id --output cells.png`. Both validate the saved file against its receipt. The headless window snapshot has its own top-level `volume` when displaying the grid, in place of `inspection`.
- `job cancel --id $id` requests cancellation. Continue polling until terminal. Cancellation cannot revoke an already committed result. A worker exit marks outstanding jobs interrupted. An explicit `job retry --id $id` creates a new revision from the retained input, with a new ID. Native retries on the same backend reuse [validated completed flow steps](native.md#resuming-an-interrupted-worker-job) within the same chain.
- `error` includes `code`, `message` and `retryable`. A `partial` job can retain a verified model when the requested destination fails. Inspect both error and result before retrying.
- A BF16 worker can return `error.code = "grid_limit"` before starting the next sampler. In this case `retryable` is false and the optional `error.grid_limit` object is present. For example, `{"stage":"shape512","occupied":5286,"limit":3269}` describes a coarse grid. The fine shape uses `shape1024` and texture uses `texture`. Rust clients can match `JobError::grid_limit` as `Option<GridLimit>`. Existing records without this field remain readable. Offer grid inspection or a new input or seed. Automatic retry with the same settings would reproduce the same unsupported grid.
- `job result --id $id` returns the result directly when available. It includes the identity fields, local `path`, `handle`, `sha256`, `media_type`, `inspection` and `review`. Show topology warnings even on successful generation. Measured `worker_ms`, `stage_seconds`, `warm`, `reused_decode`, `reused_index` and `reused_surface` distinguish generation and export work. Older workers may omit either of the last two fields. An index hit covers face order and bounds. A surface hit skips extraction and simplification. Mesh still validates all source files before each export. Unknown values may be null.
- `job progress` and `job status` include `gpu_stages` for completed native CUDA passes, even if a later stage is cancelled or fails. Reference measurements arrive with its final result. SDK callers can use `JobSnapshot::measured_gpu_stages` to handle old records that stored these values only in the result. Stages can share the same allocation. Use the highest reserve to report a job peak.
- `job result` also returns `gpu_stages` on the isolated reference and on native CUDA passes. A fresh native CUDA job runs `Structure`, `Shape512`, `DecodeCascade`, `Shape1024`, `DecodeSurface`, `Texture` and `DecodeTexture` sequentially. Completed flow checkpoints can skip stages and a cached export skips all seven. Each measured stage has `stage`, `reserved_before_bytes`, `peak_reserved_bytes`, `incremental_reserved_bytes`, `allocated_before_bytes` and `peak_allocated_bytes`. Empty or absent means unobserved. Export substages can overlap enclosing stages. Never sum their peaks.
- Native CUDA receipts also include `gpu_stage.board` on standalone passes and the same `board` on each corresponding job entry. `samples`, `total_mib`, `first_free_mib`, `minimum_free_mib`, `last_free_mib`, `maximum_pending_mib` and `minimum_uncommitted_mib` summarize admission, periodic and boundary readings, including a sample just before and just after returning the allocator cache. The last reading still includes the driver context. The minimum uncommitted value subtracts pending reservations at each reading. These board-wide samples include other applications, can miss short spikes, and confer no resident credit. Older results and isolated reference runs may omit this object.
- `model admission --variant turbo --exporter hybrid` returns a cold GPU estimate with `eligible`, `reason`, `free_mib`, `required_free_mib`, `pending_mib`, `torch_peak_reserved_mib`, `resident_credit_mib`, `setup_allowance_mib`, `non_torch_allowance_mib` and `safety_mib`. An eligible snapshot does not hold a reservation. Submit only to an explicitly chosen worker.
- Use `model admission --native-stage pipeline` or `Client::native_admission(NativeStage::Pipeline, cancel)` for the cold native CUDA job, or query one [named stage](native.md#native-cuda-sampling). Choose the native stage alone. The native receipt has `variant=turbo`, `exporter=rust`, `native_stage`, the observed `torch_peak_reserved_mib`, the enforced `allocator_ceiling_mib` and the `allocator_budget_mib` charged at admission. Add setup, extra allowances, safety and pending reservations to the budget for the cold requirement. Older native receipts use the ceiling as their budget. A native stage result includes this upper bound and the actual private peak in bytes. A complete fresh `native-cuda-full`, `native-cuda-bf16`, `native-cuda-bf16-vae` or `native-cuda-session` job measures `Dino`, `Structure`, `DecodeStructure`, `Shape512`, `DecodeCascade`, `Shape1024`, `DecodeSurface`, `Texture` and `DecodeTexture` sequentially. A cached rebake starts no GPU pass. A `native-cuda-session` job adds the same optional positive `session_pid` to each stage. This records a past child process and confers no control over it. When resident attention pages are used, the optional `attention_cache_bytes` field counts the query, key and value arrays once at the largest active block. The measured peak includes this payload. Prior versions and the isolated reference may omit the ceiling. An advisory estimate never starts a CUDA process.
- In a supervised Turbo CUDA session, a completed sampler can include `flow_transfer`. Its raw counters are `file_read_bytes`, `uploaded_bytes`, `uploaded_tensors` and `retained_host_bytes`. A zero read means verified host tensors supplied this pass. Host retention is a snapshot at upload completion. Summing those snapshots would overstate memory use. The optional `attention_layout` is `qkv`, `residual`, `packed` or `batched`. The session selects `batched` for high-resolution sampling.
- New native results can include `export_timing`. Its `elapsed_us` equals the sum of `phases[].elapsed_us` in order. Each phase has a `name`. This is a breakdown inside `stage_seconds["native GLB export"]`. A standalone `model assemble` receipt exposes it directly. Historical, reference and inspection-only results may lack this measurement.
- A coordinator can set the current profile’s additional pending GPU aggregate with `model reserve --mib 512 --seconds 60` or `Client::reserve_gpu`. This advisory value expires automatically. Replace it with the remaining pending amount as allocations land and clear it with `--mib 0` when done. The exclusive launch lock is independent. `Client::pending_gpu_mib()` reads this profile. `Client::effective_pending_gpu_mib()` reads the aggregate used by Mesh. Admission sums unexpired records in this profile, the standard Mesh user profile and, if configured, `TEAMY_MESH_GPU_COORDINATOR_DIR`. Set that optional variable to an existing absolute directory before starting a worker. Each distinct directory is counted once. Publish each pending allocation to only one of those directories.
- `job export --id $id --part model --output .\copy.glb` verifies the retained copy before publishing. Parts `base-color` and `metallic-roughness` write PNGs. Use `--part indexed` or `ExportPart::Indexed` to [compact a native asset](native.md#index-an-expanded-native-glb). Exports refuse to overwrite existing files.

## Check for intersections

Use `inspect --glb <path> --overlaps` or `Asset::inspect_overlaps(observe, cancel)` to add two searches to the basic audit. New `generate-mesh` jobs run both searches before publication. Plain `inspect`, inspection jobs, earlier job records and historical qualification runs retain their basic audit. Read the returned path instead of constructing a filename. Generated results with warnings use `review.glb`. Their job state can still be `succeeded`.

When present, `inspection.overlaps` has `geometry` and `uv`. Each contains `complete`, `examined_triangles`, `skipped_degenerate`, `tested_pairs`, `overlapping_pairs`, `coplanar_pairs`, `affected_triangles` and `examples`. Example pairs use zero-based triangle IDs. Coplanar pairs are a subset of the geometry count. A false `complete` means the counts are lower bounds. The corresponding review codes are `geometry_overlap`, `uv_overlap` and `overlap_limit_reached`. See [limitations](native.md#check-intersections).

To inspect a reported pair in Rust, use `Asset::overlap_pair([first, second])`. It returns the original triangle IDs in caller order, world coordinates, UV coordinates, coplanar and UV flags, and the two endpoints of a strict crossing when present. The same data appears in `window snapshot` after [selecting the pair](studio.md#inspect-a-face-pair). A non-overlapping pair, a repeated ID or a missing face fails before the tab revision changes.

## Prepare an image before submission

The local `cutout --image <png> [--corner top-left] [--tolerance 12] [--feather 16]` command inspects a uniform background without running a worker. Add `--output <new.png>` to save. The flattened `CutoutReport` contains `source_sha256`, `dimensions`, `settings`, the sampled RGB `background`, `removed_pixels`, `softened_pixels`, `usable` and nullable `output`, `output_sha256`, `output_bytes`. Preview counts include only pixels whose alpha changed. The output is independently decoded by the normal input validator before publication. Overwriting is rejected.

Rust callers can use `teamy_mesh::asset::Cutout::open(path, ColorKey::default(), cancel)`, inspect `report()`, `original()`, `image()` and consume the result with `save(new_path, cancel)`. The session API uses `Action::Cutout(CutoutChange)`. An active `CutoutDraft` records a source path and report. Saving without a fresh `image` rechecks the source digest. For automation, also send the expected session revision to guard against another edit. See [the CLI walkthrough](studio.md#prepare-a-solid-background).

## Replaying native decoders

The SDK accepts `AssemblyInput::Decoded` with the surface and material output directories. To project texels from the sparse volume, use `AssemblyInput::Volume` and supply the decoder’s 64³ occupancy mask as well. The CLI accepts `model assemble --surface <dir> --appearance <dir> --occupancy <occupancy-64.u8> --output <new.glb>`. Mesh checks the mask, subdivision counts and material agreement against both receipts. Omitting the occupancy argument keeps the usual per-vertex interpolation. A GLB input and decoder directories are mutually exclusive.

Use `Settings.contour` and `AssemblyRequest.contour` to choose `tetrahedra` (default), `dual`, `closing`, `solid` or `band`. A preserved source reports no contour. See [surface extraction](native.md#choose-a-contour) for the geometry and limitations of each option.

`studio controls --mode basic|advanced` applies `Action::Controls(ControlMode)` to the selected tab. Read `Tab.controls` for its current mode. Older saved tabs default to `basic`. Both modes preserve all settings and navigation state.

The CLI accepts `--surface-preset standard|closing|solid|band` on `job submit` and `studio settings`. Each selects the Rust exporter. `SurfacePreset::apply` preserves the seed, model and export sizes. `Preset::apply` can independently select a size. Individual overrides are applied last. The persisted settings store the concrete operations. `Settings.material_sampling` and `--material-sampling` select `vertex` (default) or `volume`. The latter rechecks the retained 64³ occupancy mask and samples the decoder lattice directly. The result reports `postprocess.material_sampling`.

Set `Settings.uv_mode` or `AssemblyRequest.uv_mode` to `UvMode::Planar` (default) or `UvMode::Pec` with the Rust exporter. The corresponding argument is `--uv-mode planar|pec`. PEC adds an optional `PostprocessReport.uv` with chart and texel counts. Changing this option alone keeps a matching CPU decode, projection index and reduced surface eligible for reuse.

`GpuStageMemory.attention_layout` is optional in retained receipts. A new cached high-resolution pass reports `qkv`, `residual`, `packed` or `batched`. All except `qkv` include a logical residual page size. Neither page-size field should be added to `peak_reserved_bytes`. Use `session_pid` to correlate stage receipts within one supervised generation. [Single-job CUDA sessions](native.md#single-job-cuda-session) use one child, released before export.

For `Contour::Solid` and `Contour::Band`, `PostprocessReport.solid` contains the shell and graph counts. `shell_cells + exterior_cells + free_cells == tetrahedra`. The `solid_cells` total includes all shell cells and any additional free cells selected by the cut. `boundary_triangles` counts the intermediate triangles before offset erosion. This optional object is absent on the previous recipes. No model key changes for any of these surface settings.

`Settings.reduction` and `AssemblyRequest.reduction` select `quadric` (the original default), `checked` or `midpoint`. Use `--reduction` on `job submit`, `studio settings` or `model assemble`. Read the actual triangle count from inspection. The postprocess report gives `reduction` and, for midpoint runs, `midpoint_rounds`. Checked runs report `rejected_contacts` for edge trials and `rejected_projections` when projection runs.

The optional `Settings.postprocess` and `AssemblyRequest.postprocess` select `none` (default), `trim` or `trim-smooth`. Both `job submit` and `model assemble` accept `--postprocess`. This option belongs to the Rust exporter. The [cleanup report](native.md#optional-surface-cleanup) identifies the applied mode and counts removed before reduction.

### Material transfer and revision reuse

`BakeRequest { input, onto, output }.bake(observe, cancel)` reads a material source using the same `AssemblyInput`. It writes to a new path. `BakeComparison::compare(reference, native, cancel)` rereads two local GLBs, rejects any change in indexed layout and measures differences from decoded PNG bytes. Both operations are in `teamy_mesh::reconstruction`. The CLI equivalents are `model bake` and `model compare-bake`.

Each `MapError` reports `texels`, `identical`, and five-element arrays for `differing_channels`, `peak` and `mean_absolute`. Array order is red, green, blue, metallic, roughness. Units are absolute 8-bit steps. The comparison reports roughness and metallic factors separately in that order. Source factors affect the material during projection. Applying either file’s factors again during a raw map comparison would change the metric.

For local SDK revisions, keep one `AssemblySession::default()` and use `request.assemble_with(&mut session, observe, cancel)`. The report exposes `reused_index` and `reused_surface` separately. A surface hit requires an index hit and identical `triangles`, `remesh`, `contour`, `postprocess` and `reduction`. Different texture sizes, chart layouts and sampling methods still reread the current materials and rebake. The session only retains a reduced surface from an export that reached the output file. Preserving input faces bypasses this cache. A single `request.assemble(observe, cancel)` uses a fresh session. The owner releases the retained index with its most recent decoded pair. Neither the GUI nor the aggregator needs a private projection cache.

## Rust SDK

Use `teamy-mesh = { path = "../teamy-mesh", default-features = false }` and `teamy-cancellation = "=0.8.5"` in a local consumer. The SDK needs neither the desktop feature nor LibTorch. The application lock currently resolves UUID 1.23.4. Its dependency range also admits 1.29.3 used by sibling providers.

[The complete example](../examples/local_job.rs) uses `Client::local`, `Request::generate` or `Request::inspect`, `submit`, `status`, `cancel` and `result`. A Rust host can instead select an explicit profile with `Client::at`. The caller chooses which backend is already running. It never creates a second inference pipeline.

```powershell
cargo run --locked --offline --no-default-features --example local_job -- inspect .\model.glb
```

## Synthetic diagnostics

A coordinator can call `Client::trace_caddy_with` on an idle private test profile, or use `model trace --image <pinned-png> --output <new-folder> --capture <mode>`. The typed `CaddyCapture` options are `terminal`, `structure`, `sparse`, `steps`, `decoders`, `decoder-layers` and `contour`. They add diagnostic arrays only for the synthetic caddy and require the guarded isolated GPU environment. Do not send them with user jobs. For normal inference, use the job API above.

For a weight-free replay, call `Client::reference_export_admission` and then `Client::replay_caddy_export` on a private, idle test profile. The equivalent commands are `model admission --reference-export` and `model trace --capture contour --decoders <archive> --image <pinned-png> --output <fresh>`. This is an isolated GPU reference export of a specific synthetic decoder capture. The returned `CaddyTrace.replayed_decoders_sha256` identifies the 33 input packets. Its first eight observation files came from the original recording. Timings cover this replay only. No user inputs or general-purpose export recipes are accepted.

Offline comparisons need no model. Use `StepReplay` for the 16 fine-shape and texture updates. Use `teamy_mesh::model::DecodeComparison::captured` or `model compare --surface <surface> --appearance <texture> --capture <folder>` to compare the two native decoder outputs against a decoders capture. The JSON result has `reference_device` (when known), `matching_latents`, `shared_cells`, `bit_differences`, `matching_pairs`, `changed_diagonal_pairs`, `identical_indices`, `positions`, `materials`, `outputs_match` and `passed`. Consumers must check `passed` to distinguish strict agreement from a completed measurement.

The `CaddyCapture::DecoderLayers` mode adds two ordered digest tables. Use `SparseDecoder::run_cuda_observed` with the native feature or [the corresponding CLI](native.md#decoder-layer-observations). The optional `DecodeReport.layers` entries provide `label`, `reference_rows`, `native_rows`, `columns`, `reference_sha256`, `native_sha256` and `matches`. A mismatch is a measurement. Check each entry before claiming agreement.

`teamy_mesh::reconstruction::ContourComparison::measure` reads the twenty-frame contour trace. `ContourComparison::with_decoders` adds independent Closing and Solid reconstructions from a matching decoder trace. `Client::replay_caddy_partition` or the additional `--partition` switch on the decoder replay records ten more frames for the synthetic partition. That enables `ContourComparison.partition` and, with matching decoders, `partition_field` and `band`. The latter reports the independent eight-centroid fit, including shell, nearest-point and site coordinate differences, distances near the surface and ordered meshes before and after smoothing. These diagnostics compare site selection, cell membership, capacities and labels independently. See the [replay commands and distance definitions](native.md#replay-the-synthetic-export-stages).
