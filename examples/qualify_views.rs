//! Compare the real preview CLI with three archived, identically framed RGBA views.
//! Supplying a third argument measures a separately reconstructed GLB without a parity claim.
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::env;
use std::fs;
use std::io::Write;
use std::io::stdout;
use std::path::PathBuf;
use std::process::Command;
use uuid::Uuid;

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let exe = args
        .next()
        .ok_or_else(|| eyre!("Pass the built Mesh executable path"))?;
    let root = PathBuf::from(
        args.next()
            .ok_or_else(|| eyre!("Pass a reference run folder"))?,
    );
    let candidate = args.next().map(PathBuf::from);
    ensure!(
        args.next().is_none(),
        "Expected Mesh binary, reference directory and optional candidate GLB"
    );
    let glb = ["model.glb", "review.glb", "control.glb"]
        .iter()
        .map(|name| root.join(name))
        .find(|p| p.is_file())
        .ok_or_else(|| eyre!("No GLB found"))?;
    let dir = env::temp_dir().join(format!("teamy-mesh-views-{}", Uuid::new_v4().simple()));
    fs::create_dir(&dir)?;
    for (view, angle) in [("front", "0"), ("side", "90"), ("rear", "180")] {
        let out = dir.join(format!("{view}.png"));
        let result = Command::new(&exe)
            .args(["preview", "--glb"])
            .arg(candidate.as_ref().unwrap_or(&glb))
            .args(["--output"])
            .arg(&out)
            .args([
                "--shading",
                "diffuse",
                "--yaw",
                angle,
                "--pitch",
                "14",
                "--width",
                "384",
                "--height",
                "384",
            ])
            .output()?;
        ensure!(
            result.status.success(),
            "Preview failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let image = image::open(&out)?.into_rgba8();
        let expected = image::open(root.join(format!("{view}.png")))?.into_rgba8();
        ensure!(
            image.dimensions() == expected.dimensions(),
            "View dimensions changed"
        );
        let mut shared = 0_u32;
        let mut union = 0_u32;
        let mut differences = 0_u32;
        let mut sum = 0_u32;
        for (a, b) in image.pixels().zip(expected.pixels()) {
            if a[3] > 0 || b[3] > 0 {
                union += 1;
            }
            if a != b {
                differences += 1;
            }
            if a[3] > 0 && b[3] > 0 {
                shared += 1;
                for i in 0..3 {
                    sum += u32::from(a[i].abs_diff(b[i]));
                }
            }
        }
        ensure!(shared > 0, "No shared silhouette pixels");
        let iou = f64::from(shared) / f64::from(union);
        let mae = f64::from(sum) / f64::from(3 * shared);
        writeln!(
            stdout(),
            "{view}  silhouette IoU {iou:.7}   mean absolute RGB error {mae:.6}/255   different pixels {differences}"
        )?;
        // An explicitly supplied candidate is a measurement of a distinct reconstruction.
        // Keep strict renderer parity checks for the original archived GLB.
        if candidate.is_none() {
            ensure!(
                iou >= 0.999 && mae <= 0.1,
                "View diverged from the reference"
            );
        }
        fs::remove_file(out)?;
    }
    fs::remove_dir(dir)?;
    Ok(())
}
