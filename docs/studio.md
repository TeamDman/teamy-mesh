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
| Update state | `studio refresh` |
| Check GPU capacity on Setup | `studio admission` |

Pages are `input`, `viewport`, `volume`, `topology`, `textures`, `compare`, `jobs` and `setup`. The tab ID lives in `studio.tabs[studio.active].id`. The OS dialogs are file selectors. Passing their paths directly invokes the same operations.

## Inspect a work in progress

As soon as a native job has a grid, the studio offers **Volume** next to **Progress**. The latter is the regular `viewport` page. Volume draws the exposed faces of real occupied cells in a uniform tint. Camera, pan, fit and shading work as in the final viewport. The footer gives grid dimensions and occupied cells. These counts describe model input to the next stage, so they do not predict a final triangle count. The grid updates after cascade decoding. You can also revisit it after completion or cancellation.

For an offline comparison, open `studio open --image source.png --glb result.glb --volume occupancy-64.u8`, then switch between `viewport` and `volume`. A grid file contains one byte per cell, 0 or 1, with Z changing fastest. Opening a grid by itself takes you straight to Volume. Drop a `.u8` file to do the same. While Volume is selected the model and map export controls are disabled. For a still PNG use `preview --job JOB --output cells.png` or `preview --volume occupancy-64.u8 --output cells.png`.

## Change the camera and materials

`studio view --fit` resets the orbit, zoom and pan while keeping the current material view. `--yaw` and `--pitch` are degrees. Front, side and rear use yaw 0, 90 and 180 with pitch 14. Set `--zoom` and use `--pan-x` or `--pan-y` as fractions of the shorter viewport edge. `--shading` accepts `studio`, `diffuse`, `albedo`, `clay`, `normals` and `wireframe`. The direct `preview` command accepts the same view controls.

`studio export --part model --output mesh.glb` exports the active asset. Choose `base-color` or `metallic-roughness` and a PNG path to export a map. Select a fresh destination for each export.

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

## Generate a revision

Use `studio config` with one of `--weights`, `--dino`, `--machine`, `--default-machine`, `--validate` or `--reset`. Configuration belongs to the profile. Stop the worker before editing model paths. Use **Check GPU** or `studio admission --window <id>` to see a cold-start estimate for this tab. For a Rust export tab, this estimates Hybrid on the same variant without changing the tab’s backend. A running native CUDA worker shows the maximum cold requirement of its sequential native passes. The notice includes the exact startup requirement, reserve, pending allocations and any shortfall in MiB. `model admission` exposes the individual memory values. The Setup actions use `worker start --backend native-cpu`, `worker start --backend native-cuda`, `worker start --backend native-cuda-full`, `worker start --backend reference`, `worker start --backend inspect` and `worker stop`. Setup waits for the worker on a separate thread, so the window owner can still respond to navigation, screenshots and close requests. The [CUDA worker](native.md#native-cuda-sampling) uses the CPU encoder, dense decoder and exporter with guarded Rust sampling and sparse decoding on the accelerator. **Start full CUDA** adds the image encoder and the dense structure decoder to the GPU passes. The two modes require Turbo. Both release their own device context after each pass and can keep the last decoded pair for export-only revisions. Starting the reference path requires an already running rootless Podman machine and its independent GPU checks.

`studio settings --preset iterate --variant turbo --seed 42` changes the active tab. Use `--next-seed`, `--triangles`, `--remesh`, `--texture`, `--resolution` or `--exporter` for individual changes. Explicit values override the preset. Use `studio generate` to submit. The new revision holds `resource.job`. Observe with `job progress --id JOB`. Use `job cancel --id JOB` or `job retry --id JOB` for lifecycle changes. Retry returns a new job ID. Open it with `studio job --id JOB`. Jobs shows the last saved or restored step of a native prediction. A cancelled or failed job offers **Retry**. Completed jobs offer **New revision**. Both use `job retry` and preserve the previous job record. If the matching worker is unavailable, **Set up worker** goes to Setup without starting a model. Jobs also reports the highest allocator reservation across completed GPU stages, including finished native stages of an interrupted job. This excludes other applications and driver memory.

[The headless test](../scripts/Test-Windows.ps1) exercises independent owners, navigation, parameter changes, capture, inspection, export and teardown without placing a visible window over other applications.
