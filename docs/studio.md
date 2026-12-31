# Studio control

Run `teamy-mesh studio --help` or `teamy-mesh window --help` to discover the commands. Put `--output-format json` before the command for typed output. The GUI emits the same domain actions. Automation targets a resource or a job directly and does not depend on screen coordinates.

## Select an owner

`gui` runs a foreground session. `window open` returns a new independent window ID. Add `--headless` to use an invisible software surface. Either launch accepts `--image`, `--glb`, `--volume`, `--output`, `--width` and `--height`. A PNG and an existing GLB can be associated in the same tab. Use `--demo` for the synthetic archived pair. Window dimensions are logical points. Scale overrides are for headless sessions and native windows follow display DPI.

| Operation | Command and operands |
| --- | --- |
| Discover owners | `window list` |
| Read one owner | `window snapshot --id ID` |
| Show, hide or close | `window show --id ID`, `window hide --id ID`, `window close --id ID` |
| Resize | `window resize --id ID --width 720 --height 560 --scale 1.5` |
| Save the app surface | `window capture --id ID --output frame.png` |

Use the ID from `window open` as `--window ID` on studio commands. Omitting it targets the saved session. To detect stale actions, supply `--revision N` from the latest `state.studio.revision` in the window snapshot. A studio command returns the updated snapshot directly. Refresh the snapshot after a conflict before deciding whether to repeat a change.

A capture refreshes worker and job state first, then settles the current camera and renders that selection. For example, a script can start a worker through the CLI and immediately capture the studio without waiting for the next background update. The capture response includes the observed state with the worker generation. A later job update can arrive while the PNG is being saved.

## Select a resource

Append `--window ID` to the following live commands. Each tab has its own resource, navigation stack, generation settings and camera. Reopening the same resource selects its tab. Use `--duplicate` for an independent view.

| Intent | Command |
| --- | --- |
| New tab | `studio new` |
| Open the local caddy example | `studio open --demo` |
| Choose a file pair | `studio open --image source.png --glb result.glb` |
| Inspect a binary grid | `studio open --volume occupancy-32.u8` |
| See a native job’s latest grid | `studio job --id JOB`, then `studio navigate --page volume` |
| Duplicate a view | `studio open --glb result.glb --duplicate` |
| Select or close by tab ID | `studio select --tab TAB`, `studio close-tab --tab TAB` |
| Visit a page | `studio navigate --page viewport` |
| Navigate history | `studio back`, `studio forward` |
| Replace the selected source | `studio image --image other.png` |
| Choose an output parent | `studio folder --output exports` |
| Return to internal storage | `studio folder` |
| Open a retained revision | `studio job --id JOB` |
| Review measured stage times | `studio job --id JOB`, then `studio navigate --page timing` |
| Update state | `studio refresh` |
| Check GPU capacity on Setup | `studio admission` |

Pages are `input`, `cutout`, `viewport`, `volume`, `topology`, `overlaps`, `textures`, `compare`, `timing`, `export-timing`, `jobs` and `setup`. The tab ID lives in `studio.tabs[studio.active].id`. The OS dialogs are file selectors. Passing their paths directly invokes the same operations.

## Select a model

Use **Model** in Studio or select a family on **Setup**. Each tab retains its choice. Open a source tab first. The Studio commands below take `--window ID` when targeting an existing window.

| Action | CLI |
| --- | --- |
| List supported profiles | `model profiles` |
| Select the original family | `studio settings --profile trellis-2` |
| Select the second family | `studio settings --profile kandinsky3d --kandinsky-output textured --triangles 600000` |
| Omit the texture stages | `studio settings --profile kandinsky3d --kandinsky-output geometry` |
| Point Setup at the local Kandinsky3D cache | `studio config --kandinsky-root CACHE` |
| Check the selected input and preview its conditioning | `studio prepare` |
| Check device capacity | `studio admission` |
| Start the native Kandinsky3D worker | `worker start --backend native-kandinsky` |
| Set the texture memory policy with the worker stopped | `studio config --texture-cache auto` or `studio config --texture-cache stream` |
| Submit a revision | `studio generate` |
| Open a job or its worker settings | `studio job --id JOB --action open` or `studio job --id JOB --action setup` |
| Add materials to an existing Kandinsky3D shape | `studio job --id JOB --action add-textures` or `job texture --id JOB` |
| Cancel, resume or run from scratch through Studio | `studio job --id JOB --action cancel`, `retry` or `fresh` |
| Resume a failed or cancelled job | `job retry --id JOB` |
| Start over without checkpoints, keeping the selected shape on texture revisions | `job retry --fresh --id JOB` |

Stop any active worker before changing model paths or starting the other family. A mismatched worker cannot accept the submission. [Kandinsky3D](kandinsky3d.md) has its own encoder, triangle target, checkpoint format and optional six-view texture path. Legacy tabs select TRELLIS.2.

## Prepare a solid background

Open **Cutout** in the source panel. Choose or drop a static PNG with a plain background. For an already transparent input use the regular image picker. Select a corner that contains only background. Compare the two panes and tune **Tolerance** and **Feather**. The checkerboard shows transparency. The status bar counts removed and partially softened pixels. Drag a value or click to type it.

**Save as input** creates a new PNG and opens it in a separate tab with the same output folder and generation settings. The previous tab keeps its source and draft. **Clear** discards the draft only. A preview never submits a job. Returning to the viewport leaves the generation input unchanged.

```powershell
$w = & $mesh --output-format json window open --headless | ConvertFrom-Json
try {
    & $mesh studio cutout --window $w.id --image .\subject.png
    & $mesh studio cutout --window $w.id --corner bottom-right --tolerance 8 --feather 28
    & $mesh window capture --id $w.id --output .\check-cutout.png
    & $mesh studio cutout --window $w.id --output .\ready.png
} finally {
    & $mesh window close --id $w.id
}
```

Use `studio navigate --page cutout` to revisit the draft. `studio cutout --clear` drops it. If the source file changed on disk, choose it again before saving. Standalone `cutout --image subject.png` returns a report with no disk output. Add `--output ready.png` to write a new file without opening a tab.

The sampled corner defaults to top left. Tolerance removes colors within 12 levels of that RGB sample by default. Feather softens the following 16 levels. Distance is the largest of the three absolute channel differences. Both values are nonnegative integers with a sum of at most 255. Only pixels connected to an image border by horizontal or vertical steps can be removed. This preserves enclosed details such as the white center of a label. Matching foreground colors connected to an edge may be lost. This tool is intended for uniform backdrops. It cannot infer a subject from a busy photograph.

## Inspect a work in progress

As soon as a native job has a grid, the studio offers **Volume** next to **Progress**. The latter is the regular `viewport` page. Volume draws the exposed faces of real occupied cells in a uniform tint. Camera, pan, fit and shading work as in the final viewport. The footer gives grid dimensions and occupied cells. These counts describe model input to the next stage, so they do not predict a final triangle count. The grid updates after cascade decoding. You can also revisit it after completion, cancellation or failure.

If a BF16 sampler would exceed its supported size, **Jobs → View limits** opens a report with actual and allowed cell counts. Use **View grid** to inspect the retained shape or **Change image** to open a different input. The equivalent commands are `studio job --window $window --id $id`, `studio navigate --window $window --page volume` and `studio image --window $window --image .\new.png`. You can also use **Next** or `studio settings --window $window --next-seed` and submit a new revision. The new seed may still exceed the limit. Changing the triangle count only affects the exporter.

For an offline comparison, open `studio open --image source.png --glb result.glb --volume occupancy-64.u8`, then switch between `viewport` and `volume`. A grid file contains one byte per cell, 0 or 1, with Z changing fastest. Opening a grid by itself takes you straight to Volume. Drop a `.u8` file to do the same. While Volume is selected the model and map export controls are disabled. For a still PNG use `preview --job JOB --output cells.png` or `preview --volume occupancy-64.u8 --output cells.png`.

## Check stage timing

Open a revision in **Jobs**, then select **Timing**. The chart reads the retained job receipt. It can be viewed after the worker exits. Bars use the longest recorded stage for scale. Individual GPU peaks show that stage’s private allocator reserve. They can overlap. A separate line shows the lowest board-wide free capacity after reservations when measurements are available.

For the original measurements, run `teamy-mesh --output-format json job status --id JOB`. The raw stage durations are in `result.stage_seconds`. While a job runs, inspect `stage_progress`, `last_checkpoint` and `gpu_stages`. A revision that reused geometry and materials has only the export time. When the result says **Reused reduced surface and source index**, changing the texture size, UV mode or material sampler skipped contour extraction and reduction. The app still rebuilt and checked the maps.

For a new native export, select **Export timing** or run `studio navigate --window $id --page export-timing` to see the consecutive operations inside GLB export. Use **Back to stage timing** or `studio back --window $id` to return. Read `result.export_timing.phases` for the measured names and microseconds. Chart packing, baking, audit and file writing can have very different costs. These intervals are already part of the job duration. A single-job CUDA session also reports how much Turbo data it read and uploaded and which passes used already verified host tensors.

## Change the camera and materials

`studio view --fit` resets the orbit, zoom and pan while keeping the current material view. `--yaw` and `--pitch` are degrees. Front, side and rear use yaw 0, 90 and 180 with pitch 14. Set `--zoom` and use `--pan-x` or `--pan-y` as fractions of the shorter viewport edge. `--shading` accepts `studio`, `diffuse`, `albedo`, `clay`, `normals` and `wireframe`. The direct `preview` command accepts the same view controls.

For a textured GLB, use **Bilinear** on the viewport toolbar. On narrower windows, open the shading dropdown and choose a texture filter. The original `nearest` mode selects one texel and remains the default. `bilinear` blends four texels, using linear light for base color and linear values for metallic and roughness. This changes the displayed color and comparison scores. It leaves triangle coverage, exported files and occupancy grids untouched. **Fit** preserves the filter and sample count.

Use **4× AA** to smooth edges, or choose **Four** in the shading menu at narrow widths. `--samples four` shades four quarter-offset points per pixel and combines covered colors in linear light. The PNG keeps fractional alpha on silhouettes. Four-sample previews support up to 4096 pixels per side, with the same overdraw limit as single-sample previews. `--samples one` remains the default for historical comparisons. Compare results at the same sample count because coverage uses nonzero alpha.

During local orbit, zoom or pan the studio draws a temporary 320 px view with one sample. It returns to 768 px and the selected sample count once motion settles. Headless commands, comparison metrics and screenshots request the full view.

```powershell
& $mesh studio view --window $id --texture-filter bilinear --samples four --shading studio
& $mesh preview --glb .\model.glb --texture-filter bilinear --samples four --width 1280 --height 960 --output .\smooth.png
```

`studio export --part model --output mesh.glb` exports the active asset. Choose `base-color` or `metallic-roughness` and a PNG path to export a map. Select a fresh destination for each export.

In **Topology**, select **Check intersections**. A generated job that already includes the extended checks offers **View intersections**. The surface and UV searches have separate counts and completion states. A crossing or coplanar overlap counts once per pair. Intentional UV stacking also appears here. Each example gives two zero-based face numbers.

```powershell
& $mesh studio navigate --window $id --page overlaps
$state = & $mesh --output-format json window snapshot --id $id | ConvertFrom-Json -Depth 64
$state.inspection.overlaps
& $mesh studio navigate --window $id --page topology
```

In **Topology**, **Export indexed GLB** can compact an expanded native file. Use `studio export --window $id --part indexed --output compact.glb` from a terminal. The operation verifies the input against the current native encoder and checks the result before writing. If this check fails, the standard GLB export can still save the original bytes.

## Inspect a face pair

Open **Topology → Check intersections** and select a pair. The two colors follow the same faces in both diagrams. Drag the 3D diagram to orbit with the tab camera. A pink segment marks a crossing. A coplanar overlap has area, so it has no unique crossing segment. Small projected segments are magnified around their midpoint. The scale appears above the diagram. On larger panels, an inset shows the full triangles. A nearly end-on segment can still look like a point.

The UV diagram shows the same corners in texture space. Separated patches are marked on the embedded base color map where normalized UVs are available. Overlapping UVs get a close-up. The counts come from the full mesh audit. **Prev** and **Next** step through the retained examples. **All pairs** restores the summary. Each search retains at most twelve examples, even when more pairs intersect.

```powershell
& $mesh studio navigate --window $id --page overlaps
$audit = & $mesh --output-format json window snapshot --id $id | ConvertFrom-Json -Depth 64
$pairs = $audit.inspection.overlaps.geometry.examples
if (!$pairs.Count) { $pairs = $audit.inspection.overlaps.uv.examples }
if ($pairs.Count) {
    $faces = $pairs[0]
    & $mesh studio pair --window $id --first $faces[0] --second $faces[1]
    & $mesh studio view --window $id --yaw 45 --pitch 20
    $detail = & $mesh --output-format json window snapshot --id $id | ConvertFrom-Json -Depth 64
    $detail.pair
    & $mesh window capture --id $id --output .\face-pair.png
    & $mesh studio pair --window $id --clear
}
```

Use a new screenshot path. You can also supply two distinct zero-based IDs that are outside the examples. Mesh checks those faces against the current asset before accepting the selection. The saved tab records the IDs. The live window includes corner coordinates only while showing the selected pair.

## Compare two models

Open a textured GLB or finished job, then choose **Compare**. **Choose B** selects a local GLB. **Tabs and jobs** lists other open models and retained revisions. The primary asset stays on the left. Both views share the tab’s camera and shading. Drag the divider to reveal more of either model, or double-click the handle to center it. **Clear** removes the second model. Export always uses the primary asset.

| Action | Command |
| --- | --- |
| Choose a file, tab or job | `studio compare --glb other.glb`, `studio compare --tab TAB` or `studio compare --job JOB` |
| Set the visible percentage of the primary model | `studio compare --split 35` |
| Return to a saved comparison | `studio navigate --page compare` |
| Remove the second asset | `studio compare --clear` |
| Inspect the full rendered statistics | `window snapshot --id ID` |
| Save a split PNG with statistics | `preview --glb first.glb --compare other.glb --split 35 --output split.png` |

Add `--window ID` to live studio edits. A new comparison starts at 50%. A split of 0 or 100 shows one model. Each model is fitted independently before applying the shared view, so the image comparison describes appearance and projected shape. It does not measure absolute physical scale. The studio compares both complete 768 × 768 projections regardless of divider position or display scale. The CLI accepts explicit render sizes. Use the same camera, shading and size to reproduce a window's figures.

In JSON, `comparison.silhouette_iou` divides shared foreground pixels by the union. Foreground uses nonzero alpha. `comparison.mean_rgb_error` is the average absolute per-channel difference on shared pixels on a 0–255 scale. Empty denominators return null. Closing the other tab leaves the selection intact. A new load rejects changes to the selected file’s digest. Reselect the updated asset to compare it.

## Generate a TRELLIS.2 revision

The **UV charts** selector is independent of the surface and seed. **Planar** keeps the original layout method. **PEC · conformal** uses [adaptive charts](native.md#adaptive-uv-charts) and multiscale filling. Select the Rust exporter first. The Jobs view reports the number of charts, conformal projections and splits. Hover over the counts for texel coverage.

The **Advanced** toggle in the Rust generation form reveals Contour, Cleanup, Reduce and Bake. The basic form keeps Surface and UV charts visible. Switching modes only changes what you see. Each tab remembers its own choice, including after the saved session reopens.

```powershell
& $mesh studio controls --window $id --mode advanced
& $mesh studio controls --window $id --mode basic
```

The Rust **Surface** menu changes four options together. **Standard** restores tetrahedra, no cleanup, quadric reduction and vertex baking. **Closing** uses a flood fill. **Solid** uses an experimental graph cut. **Narrow band** fits the graph cut with a distance estimate from eight nearby triangle centers. These three presets use trimming with smoothing, midpoint reduction and trilinear volume baking. Every preset preserves your seed, model, triangle count and resolutions. The label changes to **Custom** when your individual settings no longer match a preset. Inspect openings and small details in Compare before choosing a revision.

```powershell
& $mesh studio settings --window $id --surface-preset closing --preset iterate
& $mesh studio settings --window $id --surface-preset solid --preset iterate
& $mesh studio settings --window $id --surface-preset band --uv-mode pec
& $mesh studio settings --window $id --uv-mode pec
& $mesh studio settings --window $id --material-sampling vertex --uv-mode planar
& $mesh studio settings --window $id --surface-preset standard --reduction checked
```

Use `studio config` with one of `--weights`, `--dino`, `--machine`, `--default-machine`, `--validate` or `--reset`. Configuration belongs to the profile. Stop the worker before editing model paths. Use **Check GPU** or `studio admission --window <id>` to see a cold-start estimate for this tab. When no worker is running, the same notice estimates both the selected reference settings and the full native Turbo pipeline. For a Rust export tab, this estimates Hybrid on the same variant without changing the tab’s backend. A running native CUDA worker shows the maximum cold requirement of its sequential native passes. The notice includes the exact startup requirement, reserve, pending allocations and any shortfall in MiB. `model admission` exposes the individual memory values. Setup lists **Start session** first, with hardware and model requirements beside each choice. No selection is automatic. The Setup actions use `worker start --backend native-cpu`, `worker start --backend native-cuda`, `worker start --backend native-cuda-full`, `worker start --backend native-cuda-bf16`, `worker start --backend native-cuda-bf16-vae`, `worker start --backend native-cuda-session`, `worker start --backend reference`, `worker start --backend inspect` and `worker stop`. Setup waits for the worker on a separate thread, so the window owner can still respond to navigation, screenshots and close requests. The [CUDA worker](native.md#native-cuda-sampling) uses the CPU encoder, dense decoder and exporter with guarded Rust sampling and sparse decoding on the accelerator. **Start full CUDA** adds the image encoder and the dense structure decoder to the GPU passes. **Start CUDA BF16** selects the separate [BF16 worker](native.md#native-cuda-bf16-worker) with bounded CUDA pages and the optional attention kernel. **Start BF16 VAE** adds the [measured sparse decoder recipe](qualification.md#native-bf16-vae-worker) to the BF16 sampler. **Start session** uses the [same neural recipe in one context](native.md#single-job-cuda-session) for a single generation. It releases the context before GLB export. The other four CUDA options release it after each pass. All five require Turbo and can keep the last decoded pair for export-only revisions. Starting the reference path requires an already running rootless Podman machine and its independent GPU checks.

`studio settings --preset iterate --variant turbo --seed 42` changes the active tab. Use `--next-seed`, `--triangles`, `--remesh`, `--texture`, `--resolution` or `--exporter` for individual changes. Choose [Tetrahedra, Dual, Closing, Solid or Narrow band](native.md#choose-a-contour) with `--contour` in a Rust revision. Closing, Solid and Narrow band can bridge narrow gaps. For the Rust exporter, `--postprocess trim` or `--postprocess trim-smooth` selects [optional cleanup](native.md#optional-surface-cleanup). Under **Reduce**, choose Quadric, Checked quadric or Midpoint with `--reduction quadric`, `--reduction checked` or `--reduction midpoint`. Midpoint requires a closed surface with at most a million points and faces before simplification. Explicit values override the preset. Use `studio generate` to submit. The new revision holds `resource.job`. Observe with `job progress --id JOB`. Use `job cancel --id JOB` or `job retry --id JOB` for lifecycle changes. Retry returns a new job ID. Open it with `studio job --id JOB`. Jobs shows the last saved or restored step of a native prediction. A cancelled or failed job offers **Retry**. Completed jobs offer **New revision**. Both use `job retry` and preserve the previous job record. If the matching worker is unavailable, **Set up worker** goes to Setup without starting a model. Jobs also reports the highest allocator reservation across completed GPU stages, including finished native stages of an interrupted job. This excludes other applications and driver memory.

[The headless test](../scripts/Test-Windows.ps1) exercises independent owners, navigation, model switching, texture memory settings, conditioning, parameter changes, capture, inspection, export and teardown without placing a visible window over other applications.
