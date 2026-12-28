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

To exercise the handoff from the Mesh checkout, use a trusted local Teamy AI executable and a completed synthetic [nine-stage run](qualification.md#nine-stage-native-cuda-worker). The test creates fresh application profiles below Mesh's private scratch directory. It starts one hidden inspection-only worker with a 45-second lifetime, checks configuration and passes the retained GLB through `inspect mesh`. It verifies the two progress counters, geometry counts, SHA-256 of the exported GLB and the test owner's clean exit. No model is loaded.

```powershell
.\scripts\Test-AiClient.ps1 -TeamyAi $ai -WorkerRun nine-full01 -Run handoff01
```

### Capability response

An example with an inspection worker running follows.

```json
{
  "version": 1,
  "provider": "teamy-mesh",
  "capabilities": [
    {"capability":"generate-mesh","ready":false,"model":"trellis-2-turbo","reason":"Choose reference, native-cpu, native-cuda or native-cuda-full with worker start"},
    {"capability":"inspect-mesh","ready":true,"model":"native-glb","reason":null}
  ]
}
```

Readiness means the selected worker accepts the operation subject to admission. Memory, game, lock and weight checks can still fail before inference. A capacity of four includes the active job. A busy queue rejects new submissions. Keep the caller on the same profile for the whole job. An aggregator should leave worker selection and lifecycle to the user.

When stopping an active owner, `Client::stop` and `worker stop` require a matching final record and released lock. If the owner vanishes without that record, check the worker log before another submission. A status query on a normally inactive profile can report `reason` as `Worker stopped` with no active generation.

## Submit and observe

```powershell
$accepted = & $mesh --output-format json job submit --capability generate-mesh --model trellis-2-turbo --file .\vessel.png --output .\exports --preset iterate --seed 42 | ConvertFrom-Json
if ($LASTEXITCODE) { throw 'Mesh rejected the request' }
$id = $accepted.id
& $mesh --output-format json job status --id $id
& $mesh --output-format json job progress --id $id
& $mesh --output-format json job list
```

Choose one input. The operation-specific forms `--image` and `--glb` also select the task. A generic `--file` defaults to generation. Use `--capability inspect-mesh --model native-glb --file .\model.glb` to audit a local textured GLB. Generation accepts `trellis-2-turbo` or `trellis-2-stock`. The opt-in `native-cuda` and `native-cuda-full` workers support Turbo only. Use `Backend::NativeCuda` for seven neural passes on GPU or `Backend::NativeCudaFull` for all nine, both with `Exporter::Rust`. Generation receipts preserve the exact backend. Resume on the same backend, including the choice of image encoder. Omit `--exporter` to use the selected worker's default. Pass `--output` as a parent folder. Mesh writes a unique child per job and retains its own verified copy.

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
- `job result --id $id` returns the result directly when available. It includes the identity fields, local `path`, `handle`, `sha256`, `media_type`, `inspection` and `review`. Show topology warnings even on successful generation. Measured `worker_ms`, `stage_seconds`, `warm` and `reused_decode` distinguish generation and export work. Unknown values may be null.
- `job progress` and `job status` include `gpu_stages` for completed native CUDA passes, even if a later stage is cancelled or fails. Reference measurements arrive with its final result. SDK callers can use `JobSnapshot::measured_gpu_stages` to handle old records that stored these values only in the result. Stages can share the same allocation. Use the highest reserve to report a job peak.
- `job result` also returns `gpu_stages` on the isolated reference and on native CUDA passes. A fresh native CUDA job runs `Structure`, `Shape512`, `DecodeCascade`, `Shape1024`, `DecodeSurface`, `Texture` and `DecodeTexture` sequentially. Completed flow checkpoints can skip stages and a cached export skips all seven. Each measured stage has `stage`, `reserved_before_bytes`, `peak_reserved_bytes`, `incremental_reserved_bytes`, `allocated_before_bytes` and `peak_allocated_bytes`. Empty or absent means unobserved. Export substages can overlap enclosing stages. Never sum their peaks.
- Native CUDA receipts also include `gpu_stage.board` on standalone passes and the same `board` on each corresponding job entry. `samples`, `total_mib`, `first_free_mib`, `minimum_free_mib`, `last_free_mib`, `maximum_pending_mib` and `minimum_uncommitted_mib` summarize admission, periodic and boundary readings, including a sample just before and just after returning the allocator cache. The last reading still includes the driver context. The minimum uncommitted value subtracts pending reservations at each reading. These board-wide samples include other applications, can miss short spikes, and confer no resident credit. Older results and isolated reference runs may omit this object.
- `model admission --variant turbo --exporter hybrid` returns a cold GPU estimate with `eligible`, `reason`, `free_mib`, `required_free_mib`, `pending_mib`, `torch_peak_reserved_mib`, `resident_credit_mib`, `setup_allowance_mib`, `non_torch_allowance_mib` and `safety_mib`. An eligible snapshot does not hold a reservation. Submit only to an explicitly chosen worker.
- Use `model admission --native-stage pipeline` or `Client::native_admission(NativeStage::Pipeline, cancel)` for the cold native CUDA job, or query one [named stage](native.md#native-cuda-sampling). Choose the native stage alone. The native receipt has `variant=turbo`, `exporter=rust`, `native_stage`, the observed `torch_peak_reserved_mib` and the larger `allocator_ceiling_mib`. Add setup, extra allowances, safety and pending reservations to this ceiling for the cold requirement. A native stage result includes this upper bound and the actual private peak in bytes. A complete fresh `native-cuda-full` job measures `Dino`, `Structure`, `DecodeStructure`, `Shape512`, `DecodeCascade`, `Shape1024`, `DecodeSurface`, `Texture` and `DecodeTexture` sequentially. A cached rebake starts no GPU pass. Prior versions and the isolated reference may omit the ceiling. An advisory estimate never starts a CUDA process.
- A coordinator can set the current profile’s additional pending GPU aggregate with `model reserve --mib 512 --seconds 60` or `Client::reserve_gpu`. This advisory value expires automatically. Replace it with the remaining pending amount as allocations land and clear it with `--mib 0` when done. The exclusive launch lock is independent.
- `job export --id $id --part model --output .\copy.glb` verifies the retained copy before publishing. Parts `base-color` and `metallic-roughness` write PNGs. Exports refuse to overwrite existing files.

## Replaying native decoders

The SDK accepts `AssemblyInput::Decoded` with the surface and material output directories. To project texels from the sparse volume, use `AssemblyInput::Volume` and supply the decoder’s 64³ occupancy mask as well. The CLI accepts `model assemble --surface <dir> --appearance <dir> --occupancy <occupancy-64.u8> --output <new.glb>`. Mesh checks the mask, subdivision counts and material agreement against both receipts. Omitting the occupancy argument keeps the usual per-vertex interpolation. A GLB input and decoder directories are mutually exclusive.

## Rust SDK

Use `teamy-mesh = { path = "../teamy-mesh", default-features = false }` and `teamy-cancellation = "=0.8.5"` in a local consumer. The SDK needs neither the desktop feature nor LibTorch. The application lock currently resolves UUID 1.23.4. Its dependency range also admits 1.29.3 used by sibling providers.

[The complete example](../examples/local_job.rs) uses `Client::local`, `Request::generate` or `Request::inspect`, `submit`, `status`, `cancel` and `result`. A Rust host can instead select an explicit profile with `Client::at`. The caller chooses which backend is already running. It never creates a second inference pipeline.

```powershell
cargo run --locked --offline --no-default-features --example local_job -- inspect .\model.glb
```
