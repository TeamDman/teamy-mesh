use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::process::Output;
use uuid::Uuid;

fn inspect(path: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
        .args(["--output-format", "json", "inspect", "--glb"])
        .arg(path)
        .output()
        .unwrap()
}

#[test]
fn invalid_glb_is_rejected_by_command() {
    let path = env::temp_dir().join(format!("mesh-{}.glb", Uuid::new_v4()));
    fs::write(&path, b"glTF").unwrap();
    let response = inspect(&path);
    fs::remove_file(&path).unwrap();
    assert!(!response.status.success());
    assert_eq!(response.stdout, [] as [u8; 0]);
    assert!(
        String::from_utf8_lossy(&response.stderr).contains("GLB header"),
        "{response:?}"
    );
}

#[test]
fn inspect_help_is_safe() {
    let response = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
        .args(["inspect", "--help"])
        .output()
        .unwrap();
    assert!(response.status.success());
    assert!(String::from_utf8_lossy(&response.stdout).contains("--glb"));
}

#[path = "support/tetrahedron.rs"]
mod tetrahedron;

#[test]
fn inspection_rejects_appearance_or_buffer_features_not_rendered() {
    use teamy_cancellation::CancellationToken;
    use teamy_mesh::asset::Asset;
    CancellationToken::new()
        .with_scope(|scope| -> eyre::Result<()> {
            let good = tetrahedron::mesh(1);
            assert_eq!(Asset::decode(&good, &scope)?.inspect(&scope)?.triangles, 4);
            for (key, substitute) in [
                (r#""mesh":0"#, r#""mesh":0,"translation":[0,0,1]"#),
                (r#""NORMAL":1"#, r#""NORMAL":1,"COLOR_0":0"#),
                (
                    r#""generator":"test tetrahedron""#,
                    r#""uri":"external.bin""#,
                ),
                (r#""byteOffset":48"#, r#""byteOffset":49"#),
                (r#""byteOffset":128"#, r#""byteOffset":127"#),
                (
                    r#""pbrMetallicRoughness":"#,
                    r#""normalTexture":{"index":0},"pbrMetallicRoughness":"#,
                ),
                (
                    r#""pbrMetallicRoughness":"#,
                    r#""emissiveFactor":[1,1,1],"pbrMetallicRoughness":"#,
                ),
                (r#""count":4"#, r#""count":99999"#),
            ] {
                let altered = tetrahedron::custom(1, |text| *text = text.replace(key, substitute));
                let _ = Asset::decode(&altered, &scope).expect_err(substitute);
            }
            Ok(())
        })
        .unwrap();
}
