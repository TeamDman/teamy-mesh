use eyre::Result;
use sha2::Digest;
use sha2::Sha256;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use teamy_cancellation::CancellationToken;
use teamy_mesh::model::DecodeComparison;
use teamy_mesh::model::DecodeReport;
use teamy_mesh::model::DecodeTarget;
use teamy_mesh::model::LatentMatch;
use teamy_mesh::model::Precision;
use teamy_mesh::model::Role;
use teamy_mesh::model::WeightReport;
use teamy_mesh::sdk::Progress;
use tempfile::tempdir;

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_pair(dir: &Path, paint_latent: &[u8], value: f32) -> Result<()> {
    let mask = hash(b"four leaves");
    let mut guide = b"MSHDIV01".to_vec();
    guide.extend_from_slice(mask.as_bytes());
    for flags in [1, 1, 1, 15] {
        guide.extend_from_slice(&1_u32.to_le_bytes());
        guide.push(flags);
    }
    guide.extend_from_slice(&Sha256::digest(&guide));
    let faces = [0_u32, 1, 2, 0, 2, 3]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let mut materials = [0_u8; 96];
    materials[68..72].copy_from_slice(&value.to_le_bytes());
    let positions = [0_u8; 48];
    for (target, role, name) in [
        (DecodeTarget::Surface, Role::Shape, "shape"),
        (DecodeTarget::Texture, Role::Texture, "paint"),
    ] {
        let out = dir.join(name);
        fs::create_dir_all(&out)?;
        let weight = hash(name.as_bytes());
        let mut files = BTreeMap::new();
        let mut save = |name: &str, data: &[u8]| -> Result<()> {
            fs::write(out.join(name), data)?;
            files.insert(name.to_owned(), hash(data));
            Ok(())
        };
        let shape = target == DecodeTarget::Surface;
        if shape {
            save("vertices.f32", &positions)?;
            save("subdivisions.bin", &guide)?;
            save("triangles.u32", &faces)?;
        } else {
            save("materials.f32", &materials)?;
        }
        let record = DecodeReport {
            target,
            precision: Precision::F32,
            weights: WeightReport {
                role,
                repository: "fixture".into(),
                revision: "test".into(),
                expected_sha256: weight.clone(),
                verified_sha256: Some(weight),
                file_bytes: 0,
                header_bytes: 0,
                tensors: 0,
                elements: 0,
                dtype: "BF16".into(),
                selected: Vec::new(),
                progress: Progress::default(),
            },
            occupancy_sha256: mask.clone(),
            latent_sha256: hash(if shape { b"same" } else { paint_latent }),
            guide_sha256: Some(hash(&guide)),
            grid_counts: vec![1, 1, 1, 1, 4],
            output_cells: 4,
            triangles: shape.then_some(2),
            output: out.clone(),
            files,
            progress: Progress::default(),
            gpu_stage: None,
            host_page_rows: None,
            batch: None,
            cached_source_bytes: None,
            layers: None,
        };
        fs::write(out.join("decode.json"), facet_json::to_string(&record)?)?;
    }
    Ok(())
}

#[test]
fn distinguish_changed_input_from_changed_output_and_corruption() -> Result<()> {
    let dir = tempdir()?;
    let a = dir.path().join("a");
    let b = dir.path().join("b");
    write_pair(&a, b"original", 0.)?;
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let compare = || {
            DecodeComparison::peers(
                &a.join("shape"),
                &a.join("paint"),
                &b.join("shape"),
                &b.join("paint"),
                &cancel,
            )
        };
        write_pair(&b, b"original", 0.)?;
        let equal = compare()?;
        assert!(equal.passed && equal.outputs_match && equal.torch_version.is_none());
        assert_eq!(equal.matching_pairs, 1);
        assert_eq!(equal.materials.peak_index, None);
        write_pair(&b, b"different", 0.)?;
        let input = compare()?;
        assert!(
            input.outputs_match
                && !input.passed
                && input.matching_latents == LatentMatch::ShapeOnly
        );
        write_pair(&b, b"original", 0.01)?;
        let output = compare()?;
        assert!(!output.passed && !output.outputs_match);
        assert_eq!(output.materials.peak_index, Some([2, 2, 5]));
        assert_eq!(output.materials.above_limit, 1);
        fs::write(b.join("paint/materials.f32"), [0_u8; 96])?;
        let _ = compare().expect_err("Receipt mismatch");
        Ok(())
    })
}

#[test]
fn peer_command_requires_both_folders_and_a_single_comparison_mode() -> Result<()> {
    let dir = tempdir()?;
    write_pair(dir.path(), b"sample", 0.)?;
    let compare = |tail: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
            .current_dir(dir.path())
            .args([
                "--output-format",
                "json",
                "model",
                "compare",
                "--surface",
                "shape",
                "--appearance",
                "paint",
            ])
            .args(tail)
            .output()
    };
    let pair = compare(&["--peer-surface", "shape", "--peer-appearance", "paint"])?;
    assert!(
        pair.status.success(),
        "{}",
        String::from_utf8_lossy(&pair.stderr)
    );
    let result: DecodeComparison = facet_json::from_slice(&pair.stdout)?;
    assert!(result.passed && result.reference_device.is_none());
    for args in [
        &[][..],
        &["--peer-surface", "shape"],
        &["--capture", "capture", "--reference", "sample.bin"],
        &[
            "--capture",
            "capture",
            "--peer-surface",
            "shape",
            "--peer-appearance",
            "paint",
        ],
        &[
            "--reference",
            "sample.bin",
            "--peer-surface",
            "shape",
            "--peer-appearance",
            "paint",
        ],
    ] {
        let refused = compare(args)?;
        assert!(!refused.status.success());
        assert!(String::from_utf8_lossy(&refused.stderr).contains("Choose --capture"));
    }
    Ok(())
}
