# Implementation notes

The starting point was the local Teamy Rust CLI initializer, working tree over b8dd9d6014c2e7bfb803d113bd8cebfcef95a75c, including its unpublished changes to logging and Facet. Mesh uses the template's Figue command tree, output, tracing, cancellation, paths, resource and version setup. The scaffolding command is specific to the template. This package is local and unpublished. No server or global protocol is needed to inspect an asset.

## Dependency review

The local Teamy Downloader lock already uses the six packages below. The graph is resolved offline and recorded in Cargo.lock. Public registry counts are approximate popularity signals from a December 2026 review. Counts from different windows are not directly comparable. Registry metadata and upstream issue listings were sampled, not independently audited. No sign of takeover or abandonment was found in that sample.

- [eframe](https://crates.io/crates/eframe) 0.36.2, MIT or Apache 2.0. Established egui project led by Emil Ernerfeldt, active release line, about 11 million recent downloads. Match the existing 0.36 shell API. Use Glow and default fonts, no persistence or web view. The desktop feature pulls in winit and platform graphics glue. Drivers and mixed DPI still need native validation.
- [image](https://crates.io/crates/image) 0.25.10, MIT or Apache 2.0. Long-running image-rs project, over 100 million recent downloads. Only the PNG codec is requested. Bound decoded dimensions before allocating. Keep parser and decompression dependencies patched.
- [rfd](https://crates.io/crates/rfd) 0.15.4, MIT. PolyMeilex's established native picker with over a million weekly downloads in public estimates. Stay on the local tested release. Native dialogs block their calling thread and require a person, so keep them away from render and automation.
- [teamy-facet-value](https://crates.io/crates/teamy-facet-value) 0.50.0-rc.12, MIT or Apache 2.0. Recent TeamDman fork, narrower adoption than the others. Reliable counts unavailable. The existing local Downloader uses this version with the template's Core and Reflect. Use dynamic values for third-party JSON with variable keys, then validate and convert to domain types.
- [uuid](https://crates.io/crates/uuid) 1.23.4, MIT or Apache 2.0. Long-running uuid-rs project, over ten million weekly downloads in public estimates. Already in the CLI lock. Use OS-random v4 for job and process generation identity. The lockfile pins this project’s version. The compatible 1.x range lets an SDK client unify its UUID dependency with Mesh.
- [sha2](https://crates.io/crates/sha2) 0.10.9, MIT or Apache 2.0. Established RustCrypto project, over a billion lifetime downloads. Use the cached version to check the exact input and qualified local artifacts. A digest identifies bytes only.

The headless rasterizer adapts the MPL-2.0 Teamy Git software painter at 5aca4fd9b77b2b5408a4fe699c3a5087cbf7bc51. The reference worker interface uses the local Teamy Docs TRELLIS example. Neither project is a linked workspace dependency. Model weights and user images are never part of this source tree.

## Private temporary files

[tempfile](https://crates.io/crates/tempfile/versions) 3.27.0, MIT or Apache 2.0, is already pinned transitively. The established [Stebalien project](https://github.com/Stebalien/tempfile/issues) has broad Rust adoption, with precise download counts unavailable in the review. Test-owned temporary directories isolate process and overwrite tests, including failed runs. Tests release owners before removing their own temporary fixtures. The optional native worker also uses owned temporary directories under its profile for per-job arrays and for the cached surface and material pair. Dropping their owners removes these files after cancellation, idle release or shutdown. The latest completed flow step in each stage is stored separately with the private job for explicit retries. Its compact packet is flushed and atomically replaced with `NamedTempFile` under the profile’s model lease.

## Optional native runtime

The [tch crate](https://crates.io/crates/tch/versions) has been published by Laurent Mazare and collaborators since 2019 under MIT or Apache 2.0. Version 0.24.0 matches the 2.11.0 LibTorch ABI already used in Teamy TTS. The project continues to publish newer releases. Download counts were unavailable in the registry sample. [Upstream issues](https://github.com/LaurentMazare/tch-rs/issues) and the cached build script show the cost of PyTorch API and native link compatibility. Mesh uses the fallible tensor methods, pins this ABI, disables downloads and Python extensions, and keeps native tensor bindings out of the default executable. The supplied script selects a CPU-only process with one numerical thread.
