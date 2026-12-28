use eyre::Result;
use std::fs;
use std::path::Path;
use std::process::Command;
use teamy_cancellation::CancellationToken;
use teamy_mesh::asset::Asset;
use teamy_mesh::reconstruction::AssemblyInput;
use teamy_mesh::reconstruction::AssemblyReport;
use teamy_mesh::reconstruction::AssemblyRequest;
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
