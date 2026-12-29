use eyre::Result;
use eyre::eyre;
use std::fs;
use std::path::Path;
use std::process::Command;
use teamy_cancellation::CancellationToken;
use teamy_mesh::asset::Asset;
use teamy_mesh::reconstruction::AssemblyInput;
use teamy_mesh::reconstruction::AssemblyReport;
use teamy_mesh::reconstruction::AssemblyRequest;
use teamy_mesh::reconstruction::AssemblySession;
use teamy_mesh::reconstruction::BakeComparison;
use teamy_mesh::reconstruction::BakeReport;
use teamy_mesh::reconstruction::BakeRequest;
use teamy_mesh::sdk::Contour;
use teamy_mesh::sdk::Postprocess;
use teamy_mesh::sdk::Reduction;
use teamy_mesh::sdk::UvMode;
use tempfile::tempdir;

#[path = "support/tetrahedron.rs"]
mod tetrahedron;

fn setup(dir: &Path) -> Result<AssemblyRequest> {
    let path = dir.join("source.glb");
    fs::write(&path, tetrahedron::mesh(1))?;
    Ok(AssemblyRequest {
        input: AssemblyInput::Glb(path),
        preserve: false,
        output: dir.join("constructed.glb"),
        triangles: 1200,
        remesh: 64,
        postprocess: Postprocess::None,
        contour: Contour::Tetrahedra,
        reduction: Reduction::Quadric,
        uv_mode: UvMode::Planar,
        texture: 512,
    })
}

#[test]
fn real_command_generates_a_welded_manifold_and_two_embedded_maps() -> Result<()> {
    let dir = tempdir()?;
    let mut request = setup(dir.path())?;
    let invocation = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
        .args(["--output-format", "json", "model", "assemble", "--glb"])
        .arg(dir.path().join("source.glb"))
        .args([
            "--remesh",
            "64",
            "--texture",
            "512",
            "--triangles",
            "1200",
            "--output",
        ])
        .arg(&request.output)
        .output()?;
    assert!(
        invocation.status.success(),
        "{}",
        String::from_utf8_lossy(&invocation.stderr)
    );
    let report: AssemblyReport = facet_json::from_slice(&invocation.stdout)?;
    assert_eq!(report.source_triangles, 4);
    assert!(report.extracted_triangles > 1200);
    assert_eq!(report.progress.items_done, 1200);
    assert_eq!(report.progress.items_total, Some(1200));
    assert_eq!(
        report.progress.bytes_done,
        fs::metadata(&request.output)?.len()
    );
    assert_eq!(
        report.progress.bytes_total,
        Some(report.progress.bytes_done)
    );
    let inspection = &report.inspection;
    assert_eq!(inspection.triangles, 1200);
    assert_eq!(inspection.vertices, 3600);
    assert_eq!(inspection.welded_vertices, 602);
    assert_eq!(inspection.euler_characteristic, 2);
    assert_eq!(inspection.texture_size, [512, 512]);
    assert_eq!(inspection.embedded_maps.len(), 2);
    assert!(inspection.review.is_empty(), "{inspection:?}");
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let saved = fs::read(&request.output)?;
        let reopened = Asset::decode(&saved, &scope)?;
        assert_eq!(reopened.inspect(&scope)?, *inspection);
        let _ = request.assemble(|_| {}, &scope).expect_err("existing file");
        assert_eq!(fs::read(&request.output)?, saved);
        request.output = dir.path().join("again.glb");
        let mut indexing = Vec::new();
        let repeated = request.assemble(
            |event| {
                if event.phase == "Indexing source triangles" {
                    indexing.push((event.items_done, event.items_total));
                }
            },
            &scope,
        )?;
        assert_eq!(indexing, [(0, Some(4)), (4, Some(4))]);
        assert_eq!(report.sha256, repeated.sha256);
        assert_eq!(fs::read(&request.output)?, saved);
        Ok(())
    })
}

#[test]
fn cancellation_during_reduction_and_baking_preserves_destination() -> Result<()> {
    for stage in [
        "Reducing surface",
        "Indexing source triangles",
        "Baking materials",
    ] {
        let dir = tempdir()?;
        let request = setup(dir.path())?;
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut reached = false;
            let result = request.assemble(
                |p| {
                    if p.phase.starts_with(stage)
                        && (stage == "Reducing surface" || p.items_done > 0)
                    {
                        reached = true;
                        scope.request_cancel("Stop at a real inner export stage");
                    }
                },
                &scope,
            );
            assert!(reached, "{result:?}");
            let _ = result.expect_err("cancelled before export");
            assert!(!request.output.exists());
            Ok(())
        })?;
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    Ok(())
}

#[test]
fn reject_unsafe_budgets_before_reading_input() -> Result<()> {
    let dir = tempdir()?;
    let mut request = setup(dir.path())?;
    for count in [0, 3, 65537, u32::MAX] {
        request.triangles = count;
        assert!(request.validate().is_err());
    }
    request.triangles = 65536;
    request.validate()?;
    request.texture = 64;
    assert!(request.validate().is_err());
    request.texture = 1024;
    request.remesh = 129;
    assert!(request.validate().is_err());
    Ok(())
}

#[test]
fn preserve_rebakes_materials_without_replacing_the_geometry() -> Result<()> {
    let dir = tempdir()?;
    let mut request = setup(dir.path())?;
    request.preserve = true;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let report = request.assemble(|_| {}, &scope)?;
        assert_eq!(report.requested_triangles, None);
        assert_eq!(report.remesh, None);
        assert_eq!(report.inspection.triangles, 4);
        assert_eq!(report.inspection.welded_vertices, 4);
        assert!(
            report.inspection.review.is_empty(),
            "{:?}",
            report.inspection
        );
        Ok(())
    })
}

fn geometry(bytes: &mut [u8]) -> Result<&mut [u8]> {
    let start = 28 + usize::try_from(u32::from_le_bytes(bytes[12..16].try_into()?))?;
    Ok(&mut bytes[start..])
}

#[test]
fn meshing_uses_local_coordinates_and_restores_small_world_units() -> Result<()> {
    let dir = tempdir()?;
    let request = setup(dir.path())?;
    let mut data = tetrahedron::mesh(1);
    for word in geometry(&mut data)?[..48].as_chunks_mut::<4>().0 {
        *word = (f32::from_le_bytes(*word) * 0.00001 + 0.0002).to_le_bytes();
    }
    fs::write(dir.path().join("source.glb"), data)?;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let audit = request.assemble(|_| {}, &scope)?.inspection;
        assert_eq!(audit.triangles, 1200);
        assert_eq!(audit.components, 1);
        assert!(audit.review.is_empty(), "{audit:?}");
        assert!((audit.bounds[0][0] - 0.00019).abs() < 0.000_003);
        assert!((audit.bounds[1][0] - 0.00021).abs() < 0.000_003);
        Ok(())
    })
}

#[test]
fn reject_tiling_and_out_of_range_accessors_before_export() -> Result<()> {
    let mut tiled = tetrahedron::mesh(1);
    geometry(&mut tiled)?[96..100].copy_from_slice(&1.7_f32.to_le_bytes());
    let large = tetrahedron::custom(1, |json| {
        *json = json.replace("\"count\":4", "\"count\":2000001");
    });
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let issue = Asset::decode(&tiled, &scope).expect_err("tiled UV");
        assert!(issue.to_string().contains("atlas"));
        let issue = Asset::decode(&large, &scope).expect_err("vertex count");
        assert!(issue.to_string().contains("two million"));
        Ok(())
    })
}

#[test]
fn bake_keeps_the_target_indices_and_rejects_ambiguous_sources() -> Result<()> {
    let dir = tempdir()?;
    let frame = setup(dir.path())?;
    let input = dir.path().join("source.glb");
    let data = fs::read(&input)?;
    let invoke = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"));
        command
            .args(["--output-format", "json", "model", "bake", "--glb"])
            .arg(&input)
            .arg("--onto")
            .arg(&input)
            .arg("--output")
            .arg(&frame.output);
        command
    };
    let bad = invoke().arg("--surface").arg(dir.path()).output()?;
    assert!(!bad.status.success());
    assert!(!frame.output.exists());
    let result = invoke().output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: BakeReport = facet_json::from_slice(&result.stdout)?;
    assert_eq!(report.source_triangles, 4);
    assert_eq!(report.inspection.triangles, 4);
    assert_eq!(report.inspection.vertices, 4);
    assert_eq!(report.inspection.texture_size, [2, 2]);
    assert_eq!(report.covered.texels, 4);
    assert_eq!(report.filled.texels, 0);
    let check = || {
        Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
            .args([
                "--output-format",
                "json",
                "model",
                "compare-bake",
                "--reference",
            ])
            .arg(&input)
            .arg("--native")
            .arg(&frame.output)
            .output()
    };
    let audit = check()?;
    assert!(
        audit.status.success(),
        "{}",
        String::from_utf8_lossy(&audit.stderr)
    );
    let compared: BakeComparison = facet_json::from_slice(&audit.stdout)?;
    assert_eq!(compared.covered, report.covered);
    assert_eq!(compared.filled, report.filled);
    assert_eq!(compared.reference_sha256, report.target_sha256);
    assert_eq!(compared.native_sha256, report.sha256);
    assert_eq!(
        report.progress.bytes_done,
        fs::metadata(&frame.output)?.len()
    );
    let saved = fs::read(&frame.output)?;
    assert!(!invoke().output()?.status.success());
    assert_eq!(fs::read(&frame.output)?, saved);
    assert_eq!(fs::read(&input)?, data);
    let mut changed = data;
    geometry(&mut changed)?[0] ^= 1;
    fs::write(&input, changed)?;
    assert!(!check()?.status.success());
    Ok(())
}

#[test]
fn cancelling_bake_during_projection_does_not_publish() -> Result<()> {
    let dir = tempdir()?;
    let frame = setup(dir.path())?;
    let request = BakeRequest {
        input: frame.input,
        onto: dir.path().join("source.glb"),
        output: frame.output,
    };
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let outcome = request.bake(
            |p| {
                if p.phase == "Projecting target texels" {
                    cancel.request_cancel("Cancel synthetic material transfer");
                }
            },
            &cancel,
        );
        assert!(cancel.is_cancelled());
        let _ = outcome.expect_err("Cancelled material bake");
        assert!(!request.output.exists());
        Ok(())
    })
}

#[test]
fn surface_reuse_is_tied_to_a_successful_export_and_the_exact_recipe() -> Result<()> {
    let root = tempdir()?;
    let mut request = setup(root.path())?;
    let mut session = AssemblySession::default();
    let cancelled = |request: &AssemblyRequest, session: &mut AssemblySession, phase: &str| {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let result = request.assemble_with(
                session,
                |p| {
                    if p.phase == phase {
                        scope.request_cancel("Cancel a synthetic revision");
                    }
                },
                &scope,
            );
            assert!(scope.is_cancelled());
            let _ = result.expect_err("interrupted surface");
            assert!(!request.output.exists());
            Ok(())
        })
    };
    cancelled(&request, &mut session, "Packing texture charts")?;
    cancelled(&request, &mut session, "Writing GLB")?;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let cold = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(cold.reused_index);
        assert!(!cold.reused_surface);
        request.output = root.path().join("larger.glb");
        request.texture = 1024;
        request.uv_mode = UvMode::Pec;
        cancelled(&request, &mut session, "Reusing reduced surface")?;
        let hot = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(hot.reused_index && hot.reused_surface);
        assert!(hot.postprocess.uv.is_some());
        assert_ne!(hot.sha256, cold.sha256);
        request.output = root.path().join("independent.glb");
        let independent = request.assemble(|_| {}, &scope)?;
        assert_eq!(hot.sha256, independent.sha256);
        assert_eq!(hot.postprocess, independent.postprocess);
        request.output = root.path().join("smaller.glb");
        request.triangles /= 2;
        request.texture = 512;
        request.uv_mode = UvMode::Planar;
        let changed = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(changed.reused_index && !changed.reused_surface);
        assert!(changed.postprocess.uv.is_none());
        request.output = root.path().join("cleaned.glb");
        request.postprocess = Postprocess::TrimSmooth;
        let cleaned = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(cleaned.reused_index && !cleaned.reused_surface);
        request.output = root.path().join("rescaled.glb");
        let mut data = tetrahedron::mesh(1);
        for word in geometry(&mut data)?[..48].as_chunks_mut::<4>().0 {
            *word = (f32::from_le_bytes(*word) * 0.5).to_le_bytes();
        }
        fs::write(root.path().join("source.glb"), data)?;
        let rescaled = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(!rescaled.reused_index && !rescaled.reused_surface);
        assert_ne!(cleaned.sha256, rescaled.sha256);
        Ok(())
    })
}

#[test]
fn reuse_requires_identical_source_bytes_and_coordinate_space() -> Result<()> {
    let dir = tempdir()?;
    let mut request = setup(dir.path())?;
    let mut session = AssemblySession::default();
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let cold = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(!cold.reused_index && !cold.reused_surface);
        request.output = dir.path().join("warm.glb");
        let mut phases = Vec::new();
        let hot = request.assemble_with(&mut session, |p| phases.push(p.phase.clone()), &scope)?;
        assert!(hot.reused_index && hot.reused_surface);
        assert!(hot.export_timing.consistent() && cold.export_timing.consistent());
        assert_eq!(
            hot.export_timing.elapsed_us / 1_000,
            hot.progress.elapsed_ms
        );
        phases.dedup();
        assert_eq!(phases.pop().as_deref(), Some("Complete"));
        assert_eq!(
            hot.export_timing
                .phases
                .iter()
                .map(|part| part.name.as_str())
                .collect::<Vec<_>>(),
            phases
        );
        assert_eq!(cold.sha256, hot.sha256);
        assert!(phases.iter().any(|s| s == "Reusing source index"));
        assert!(phases.iter().any(|s| s == "Reusing reduced surface"));
        assert!(!phases.iter().any(|s| s == "Filling volume"));
        assert!(!phases.iter().any(|s| s == "Indexing source triangles"));
        request.preserve = true;
        request.output = dir.path().join("world.glb");
        let world = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(!world.reused_index && !world.reused_surface);
        request.output = dir.path().join("changed.glb");
        let mut data = tetrahedron::mesh(1);
        for word in geometry(&mut data)?[..48].as_chunks_mut::<4>().0 {
            *word = (f32::from_le_bytes(*word) * 0.5).to_le_bytes();
        }
        fs::write(dir.path().join("source.glb"), data)?;
        let changed = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(!changed.reused_index && !changed.reused_surface);
        assert_ne!(world.sha256, changed.sha256);
        fs::write(dir.path().join("source.glb"), b"invalid")?;
        request.output = dir.path().join("invalid.glb");
        let _ = request
            .assemble_with(&mut session, |_| {}, &scope)
            .expect_err("corrupt GLB");
        assert!(!request.output.exists());
        Ok(())
    })
}

#[test]
fn cancelled_index_is_never_reused() -> Result<()> {
    let dir = tempdir()?;
    let request = setup(dir.path())?;
    let mut session = AssemblySession::default();
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let err = request.assemble_with(
            &mut session,
            |p| {
                if p.phase == "Indexing source triangles" && p.items_done > 0 {
                    scope.request_cancel("Stop before committing a new index");
                }
            },
            &scope,
        );
        assert!(scope.is_cancelled());
        let _ = err.expect_err("cancelled index");
        assert!(!request.output.exists());
        Ok(())
    })?;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let resumed = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(!resumed.reused_index);
        Ok(())
    })
}

#[test]
fn postprocess_is_explicit_and_never_changes_a_preserved_source() -> Result<()> {
    let dir = tempdir()?;
    let mut request = setup(dir.path())?;
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
            .args(["--output-format", "json", "model", "assemble", "--glb"])
            .arg(dir.path().join("source.glb"))
            .args([
                "--remesh",
                "64",
                "--postprocess",
                "trim-smooth",
                "--triangles",
                "1200",
                "--texture",
                "512",
                "--output",
            ])
            .arg(&request.output)
            .output()
    };
    let data = run()?;
    assert!(
        data.status.success(),
        "{}",
        String::from_utf8_lossy(&data.stderr)
    );
    let report: AssemblyReport = facet_json::from_slice(&data.stdout)?;
    assert_eq!(report.postprocess.mode, Postprocess::TrimSmooth);
    assert_eq!(
        report.postprocess.input_triangles,
        report.extracted_triangles
    );
    assert_eq!(report.postprocess.smoothing_pairs, 20);
    request.preserve = true;
    request.postprocess = Postprocess::Trim;
    request.output = dir.path().join("preserve.glb");
    let _ = request
        .validate()
        .expect_err("cannot modify preserved geometry");
    Ok(())
}

#[test]
fn dual_cli_reports_the_chosen_recipe_without_changing_the_default() -> Result<()> {
    let root = tempdir()?;
    let mut request = setup(root.path())?;
    assert_eq!(request.contour, Contour::Tetrahedra);
    let result = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
        .args(["--output-format", "json", "model", "assemble", "--glb"])
        .arg(root.path().join("source.glb"))
        .args([
            "--remesh",
            "64",
            "--triangles",
            "1200",
            "--texture",
            "512",
            "--contour",
            "dual",
            "--postprocess",
            "trim-smooth",
            "--output",
        ])
        .arg(&request.output)
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: AssemblyReport = facet_json::from_slice(&result.stdout)?;
    assert_eq!(report.postprocess.contour, Some(Contour::Dual));
    assert_eq!(report.postprocess.reduction, Some(Reduction::Quadric));
    assert_eq!(report.postprocess.midpoint_rounds, None);
    assert_eq!(report.postprocess.smoothing_pairs, 20);
    assert_eq!(report.inspection.euler_characteristic, 2);
    assert_eq!(report.inspection.welded_vertices, 602);
    assert_eq!(report.inspection.triangles, 1200);
    assert_eq!(report.inspection.embedded_maps.len(), 2);
    request.preserve = true;
    request.output = root.path().join("preserved.glb");
    request.contour = Contour::Dual;
    let _ = request
        .validate()
        .expect_err("cannot preserve and re-extract simultaneously");
    Ok(())
}

#[test]
fn closing_keeps_the_distance_recipe_separate_and_reuses_the_index() -> Result<()> {
    let root = tempdir()?;
    let mut request = setup(root.path())?;
    request.contour = Contour::Closing;
    request.postprocess = Postprocess::TrimSmooth;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let mut session = AssemblySession::default();
        let mut distances = None;
        let mut erosion = None;
        let first = request.assemble_with(
            &mut session,
            |p| match p.phase.as_str() {
                "Sampling surface distances" => distances = Some((p.items_done, p.items_total)),
                "Eroding the offset shell" => erosion = Some((p.items_done, p.items_total)),
                _ => {}
            },
            &scope,
        )?;
        assert!(!first.reused_index);
        assert_eq!(first.postprocess.contour, Some(Contour::Closing));
        assert_eq!(first.postprocess.smoothing_pairs, 20);
        assert_eq!(distances, Some((65 * 65 * 65, Some(65 * 65 * 65))));
        assert_eq!(erosion, distances);
        assert_eq!(first.inspection.euler_characteristic, 2);
        assert_eq!(first.inspection.embedded_maps.len(), 2);
        request.output = root.path().join("closing-replay.glb");
        let second = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(second.reused_index && second.reused_surface);
        assert_eq!(second.sha256, first.sha256);
        Ok(())
    })
}

#[test]
fn midpoint_cli_keeps_one_component_after_reduction() -> Result<()> {
    let root = tempdir()?;
    let mut request = setup(root.path())?;
    let result = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
        .args(["--output-format", "json", "model", "assemble", "--glb"])
        .arg(root.path().join("source.glb"))
        .args([
            "--remesh",
            "64",
            "--triangles",
            "1200",
            "--texture",
            "512",
            "--contour",
            "closing",
            "--postprocess",
            "trim-smooth",
            "--reduction",
            "midpoint",
            "--output",
        ])
        .arg(&request.output)
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: AssemblyReport = facet_json::from_slice(&result.stdout)?;
    assert_eq!(report.postprocess.reduction, Some(Reduction::Midpoint));
    assert!(report.postprocess.midpoint_rounds.is_some_and(|n| n > 0));
    assert_eq!(report.inspection.components, 1);
    assert_eq!(report.inspection.euler_characteristic, 2);
    assert_eq!(report.inspection.triangles, 1200);
    assert_eq!(report.inspection.review, [] as [String; 0]);
    request.reduction = Reduction::Midpoint;
    request.preserve = true;
    assert!(request.validate().is_err());
    Ok(())
}

#[test]
fn indexed_copy_checks_native_shape_and_preserves_every_rendered_corner() -> Result<()> {
    use teamy_mesh::asset::ExportPart;
    use teamy_mesh::asset::ExportReceipt;

    let dir = tempdir()?;
    let request = setup(dir.path())?;
    let indexed = dir.path().join("indexed.glb");
    let rejected = dir.path().join("rejected.glb");
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let assembly = request.assemble(|_| {}, &scope)?;
        assert!(assembly.inspection.supports_indexing());
        let source = fs::read(&request.output)?;
        let args = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
            .args([
                "--output-format",
                "json",
                "export",
                "--part",
                "indexed",
                "--glb",
            ])
            .arg(&request.output)
            .arg("--output")
            .arg(&indexed)
            .output()?;
        assert!(
            args.status.success(),
            "{}",
            String::from_utf8_lossy(&args.stderr)
        );
        let receipt: ExportReceipt = facet_json::from_slice(&args.stdout)?;
        assert_eq!(receipt.part, ExportPart::Indexed);
        assert!(receipt.bytes < source.len());
        assert_eq!(fs::read(&request.output)?, source);
        let data = fs::read(&indexed)?;
        assert_eq!(data.len(), receipt.bytes);
        let original = Asset::decode(&source, &scope)?;
        let compact = Asset::decode(&data, &scope)?;
        let mut inspection = compact.inspect(&scope)?;
        assert!(!inspection.supports_indexing());
        assert!(inspection.vertices > assembly.inspection.welded_vertices);
        assert!(inspection.vertices < assembly.inspection.vertices);
        inspection.bytes = assembly.inspection.bytes;
        inspection.vertices = assembly.inspection.vertices;
        assert_eq!(inspection, assembly.inspection);
        assert_eq!(original.maps(), compact.maps());
        let export = |path: &Path, output: &Path| {
            ExportReceipt::export(path, output, ExportPart::Indexed, &scope)
        };
        let _ = export(&request.output, &indexed).expect_err("no overwrite");
        assert_eq!(fs::read(&indexed)?, data);
        let _ = export(&indexed, &rejected).expect_err("already indexed");
        let _ = export(&dir.path().join("source.glb"), &rejected).expect_err("third-party input");

        // A native-looking file with a changed sampler is outside the canonical layout.
        let mut other = source;
        let offset = other
            .windows(4)
            .position(|v| v == b"9729")
            .ok_or_else(|| eyre::eyre!("Native sampler not found"))?;
        other[offset + 3] = b'8';
        let altered = dir.path().join("altered.glb");
        fs::write(&altered, other)?;
        assert!(
            Asset::open(&altered, &scope)?
                .inspect(&scope)?
                .supports_indexing()
        );
        let _ = export(&altered, &rejected).expect_err("different native sampler");
        scope.request_cancel("Cancel a new compact export");
        let _ = export(&request.output, &rejected).expect_err("cancelled");
        assert!(!rejected.exists());
        Ok(())
    })
}

#[test]
fn overlap_audit_is_optional_and_cancellable() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let mesh = Asset::decode(&tetrahedron::mesh(1), &scope)?;
        assert!(mesh.inspect(&scope)?.overlaps.is_none());
        let mut events = Vec::new();
        let report = mesh.inspect_overlaps(|p| events.push(p.clone()), &scope)?;
        let extra = report
            .overlaps
            .ok_or_else(|| eyre::eyre!("Missing optional audit"))?;
        assert!(extra.uv.complete && extra.geometry.complete);
        assert_eq!(extra.geometry.overlapping_pairs, 0);
        assert_eq!(extra.uv.examples, [[0, 1], [0, 3], [1, 2], [2, 3]]);
        assert_eq!(extra.uv.affected_triangles, 4);
        assert_eq!(report.review, ["uv_overlap"]);
        assert_eq!(
            events
                .last()
                .map(|p| (p.items_done, p.items_total, p.bytes_total)),
            Some((4, Some(4), None))
        );
        let duplicate = Asset::decode(&tetrahedron::mesh(2), &scope)?;
        let twice = duplicate.inspect_overlaps(|_| {}, &scope)?;
        let extra = twice
            .overlaps
            .ok_or_else(|| eyre::eyre!("Missing duplicate audit"))?;
        assert!(twice.review.iter().any(|v| v == "geometry_overlap"));
        assert_eq!(extra.geometry.overlapping_pairs, 4);
        assert_eq!(extra.geometry.coplanar_pairs, 4);
        assert_eq!(extra.geometry.examples, [[0, 4], [1, 5], [2, 6], [3, 7]]);
        let err = mesh.inspect_overlaps(
            |p| {
                if p.phase == "Checking UV overlap" {
                    scope.request_cancel("Stop during UV checks");
                }
            },
            &scope,
        );
        let _ = err.expect_err("cancelled before UV completion");
        Ok(())
    })
}

#[test]
fn checked_reduction_reports_rejections_and_rechecks_the_encoded_mesh() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let dir = tempdir()?;
        let mut request = setup(dir.path())?;
        request.reduction = Reduction::Checked;
        let result = request.assemble(|_| {}, &scope)?;
        assert_eq!(result.postprocess.reduction, Some(Reduction::Checked));
        assert!(result.postprocess.rejected_contacts.is_some());
        let open = Asset::open(&request.output, &scope)?.inspect_overlaps(|_| {}, &scope)?;
        assert_eq!(result.inspection, open);
        let checks = open
            .overlaps
            .ok_or_else(|| eyre::eyre!("Missing crossing counts"))?;
        assert!(checks.geometry.complete && checks.uv.complete);
        assert_eq!(checks.geometry.overlapping_pairs, 0);
        assert_eq!(checks.uv.overlapping_pairs, 0);
        assert_eq!(open.triangles, 1200);
        assert_eq!(open.review, [] as [String; 0]);
        Ok(())
    })
}

#[test]
fn solid_reconstruction_reports_the_graph_partition_and_replays_after_cancel() -> Result<()> {
    let root = tempdir()?;
    let mut request = setup(root.path())?;
    request.contour = Contour::Solid;
    request.postprocess = Postprocess::TrimSmooth;
    let mut session = AssemblySession::default();
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let mut seen = false;
        let result = request.assemble_with(
            &mut session,
            |p| {
                if p.phase == "Building Delaunay cells" {
                    seen = true;
                    scope.request_cancel("stop the partition");
                }
            },
            &scope,
        );
        assert!(seen);
        let _ = result.expect_err("cancel Delaunay insertion");
        assert!(!request.output.exists());
        Ok(())
    })?;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let first = request.assemble_with(&mut session, |_| {}, &scope)?;
        let details = first
            .postprocess
            .solid
            .ok_or_else(|| eyre!("Missing solid counts"))?;
        assert!(details.sites > 10 && details.sites < details.shell_points);
        assert!(details.boundary_triangles > 4 && details.solid_cells >= details.shell_cells);
        assert_eq!(
            details.shell_cells + details.free_cells + details.exterior_cells,
            details.tetrahedra
        );
        assert_eq!(first.postprocess.contour, Some(Contour::Solid));
        assert_eq!(first.inspection.euler_characteristic, 2);
        assert_eq!(first.inspection.embedded_maps.len(), 2);
        request.output = root.path().join("band.glb");
        request.contour = Contour::Band;
        let alternate = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(alternate.reused_index && !alternate.reused_surface);
        assert_eq!(alternate.postprocess.contour, Some(Contour::Band));
        assert!(alternate.postprocess.solid.is_some());
        assert_eq!(alternate.inspection.embedded_maps.len(), 2);
        request.contour = Contour::Solid;
        request.output = root.path().join("replay-solid.glb");
        let second = request.assemble_with(&mut session, |_| {}, &scope)?;
        assert!(second.reused_index && !second.reused_surface);
        assert_eq!(second.postprocess.solid, Some(details));
        assert_eq!(second.sha256, first.sha256);
        Ok(())
    })
}

#[test]
fn pec_layout_round_trips_through_cli_and_sdk_and_reports_its_coverage() -> Result<()> {
    let root = tempdir()?;
    let mut request = setup(root.path())?;
    request.uv_mode = UvMode::Pec;
    let invocation = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
        .args(["--output-format", "json", "model", "assemble", "--glb"])
        .arg(root.path().join("source.glb"))
        .args([
            "--remesh",
            "64",
            "--texture",
            "512",
            "--triangles",
            "1200",
            "--uv-mode",
            "pec",
            "--output",
        ])
        .arg(&request.output)
        .output()?;
    assert!(
        invocation.status.success(),
        "{}",
        String::from_utf8_lossy(&invocation.stderr)
    );
    let report: AssemblyReport = facet_json::from_slice(&invocation.stdout)?;
    let uv = report
        .postprocess
        .uv
        .ok_or_else(|| eyre!("Missing UV counts"))?;
    assert_eq!(uv.regions + uv.splits, report.charts);
    assert_eq!(uv.projected + uv.conformal, report.charts);
    assert!(uv.projected > 0 && uv.covered_texels > 0 && uv.filled_texels > 0);
    assert_eq!(uv.covered_texels + uv.filled_texels, 512 * 512);
    assert_eq!(report.inspection.embedded_maps.len(), 2);
    let checks = report
        .inspection
        .overlaps
        .ok_or_else(|| eyre!("Missing UV checks"))?;
    assert!(checks.uv.complete);
    assert_eq!(checks.uv.overlapping_pairs, 0);
    request.output = root.path().join("repeat-pec.glb");
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let again = request.assemble(|_| {}, &scope)?;
        assert_eq!(again.sha256, report.sha256);
        assert_eq!(again.postprocess.uv, Some(uv));
        Ok(())
    })
}

#[test]
fn cancelled_pec_packing_creates_no_output() -> Result<()> {
    let root = tempdir()?;
    let mut request = setup(root.path())?;
    request.uv_mode = UvMode::Pec;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let mut seen = false;
        let stopped = request.assemble(
            |progress| {
                if progress.phase == "Packing texture charts" {
                    seen = true;
                    scope.request_cancel("cancel PEC");
                }
            },
            &scope,
        );
        let _ = stopped.expect_err("numbered atlas should not be published");
        assert!(seen && !request.output.exists());
        Ok(())
    })
}
