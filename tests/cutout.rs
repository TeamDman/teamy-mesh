use eyre::Result;
use image::Rgb;
use image::RgbImage;
use std::fs;
use std::path::Path;
use std::process::Command;
use teamy_cancellation::CancellationToken;
use teamy_mesh::asset::ColorKey;
use teamy_mesh::asset::Cutout;
use teamy_mesh::asset::CutoutReport;
use teamy_mesh::asset::SourceImage;
use teamy_mesh::sdk::Client;
use teamy_mesh::studio::Action;
use teamy_mesh::studio::CutoutChange;
use teamy_mesh::studio::Page;
use tempfile::tempdir;

fn matte(path: &Path) -> Result<()> {
    let mut rgb = RgbImage::from_pixel(7, 7, Rgb([255; 3]));
    for y in 2..5 {
        for x in 2..5 {
            if (x, y) != (3, 3) {
                rgb.put_pixel(x, y, Rgb([80, 10, 50]));
            }
        }
    }
    rgb.put_pixel(2, 1, Rgb([235, 255, 255]));
    rgb.save(path)?;
    Ok(())
}

#[test]
fn key_only_reaches_border_connected_colors_and_saves_one_new_png() -> Result<()> {
    let root = tempdir()?;
    let file = root.path().join("solid background.png");
    let output = root.path().join("transparent.png");
    matte(&file)?;
    let original = fs::read(&file)?;
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"));
        cmd.args(["--output-format", "json", "cutout", "--image"])
            .arg(&file)
            .args([
                "--corner",
                "top-left",
                "--tolerance",
                "12",
                "--feather",
                "16",
            ]);
        cmd
    };
    let preview = command().output()?;
    assert!(
        preview.status.success(),
        "{}",
        String::from_utf8_lossy(&preview.stderr)
    );
    let report: CutoutReport = facet_json::from_slice(&preview.stdout)?;
    assert_eq!((report.removed_pixels, report.softened_pixels), (39, 1));
    assert!(report.usable && report.output.is_none() && !output.exists());
    let result = command().arg("--output").arg(&output).output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: CutoutReport = facet_json::from_slice(&result.stdout)?;
    let image = image::open(&output)?.into_rgba8();
    assert_eq!(image.get_pixel(0, 0).0, [0; 4]);
    assert_eq!(image.get_pixel(2, 1).0, [215, 255, 255, 128]);
    assert_eq!(image.get_pixel(2, 2).0, [80, 10, 50, 255]);
    assert_eq!(image.get_pixel(3, 3).0, [255; 4]);
    assert_eq!(report.output_bytes, Some(fs::read(&output)?.len()));
    assert!(
        !command()
            .arg("--output")
            .arg(&output)
            .output()?
            .status
            .success()
    );
    assert_eq!(fs::read(&file)?, original);
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let selected = SourceImage::open(&output, &scope)?;
        assert_eq!(Some(selected.sha256()), report.output_sha256.as_deref());
        let _ = SourceImage::open(&file, &scope).expect_err("original stays opaque");
        Ok(())
    })
}

#[test]
fn empty_subject_invalid_distance_and_cancellation_never_publish() -> Result<()> {
    let root = tempdir()?;
    let file = root.path().join("single.png");
    let output = root.path().join("empty.png");
    RgbImage::from_pixel(2, 2, Rgb([110; 3])).save(&file)?;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let key = ColorKey::default();
        let draft = Cutout::open(&file, key, &scope)?;
        assert!(!draft.report().usable);
        let _ = draft.save(&output, &scope).expect_err("no subject");
        let invalid = ColorKey {
            tolerance: 255,
            feather: 1,
            ..key
        };
        let _ = Cutout::open(&file, invalid, &scope).expect_err("invalid combined distance");
        scope.request_cancel("Stop before reading");
        let _ = Cutout::open(&file, key, &scope).expect_err("cancelled");
        assert!(!output.exists());
        Ok(())
    })
}

#[test]
fn stale_session_or_changed_preview_cannot_save_a_different_image() -> Result<()> {
    let root = tempdir()?;
    let file = root.path().join("subject.png");
    let output = root.path().join("selected.png");
    let client = Client::at(root.path().join("profile"))?;
    matte(&file)?;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let prepare = || {
            Action::Cutout(CutoutChange {
                image: Some(file.clone()),
                ..CutoutChange::default()
            })
        };
        let save = || {
            Action::Cutout(CutoutChange {
                output: Some(output.clone()),
                ..CutoutChange::default()
            })
        };
        let preview = client.edit_studio(prepare(), None, &scope)?.studio;
        assert_eq!(preview.current().page, Page::Cutout);
        assert!(preview.current().resource.image.is_none());
        let revision = preview.revision;
        let _ = client
            .edit_studio(save(), Some(revision - 1), &scope)
            .expect_err("stale revision");
        assert!(!output.try_exists()?);
        let mut changed = image::open(&file)?.into_rgb8();
        changed.put_pixel(3, 2, Rgb([100, 10, 50]));
        changed.save(&file)?;
        let _ = client
            .edit_studio(save(), Some(revision), &scope)
            .expect_err("preview digest mismatch");
        assert_eq!(client.saved_studio()?, preview);
        assert!(!output.try_exists()?);
        let next = client
            .edit_studio(prepare(), Some(revision), &scope)?
            .studio;
        let selected = client
            .edit_studio(save(), Some(next.revision), &scope)?
            .studio;
        assert_eq!(selected.current().page, Page::Viewport);
        assert_eq!(selected.tabs.len(), 2);
        assert!(selected.tabs[0].resource.image.is_none());
        assert_eq!(selected.tabs[0].cutout, next.current().cutout);
        assert_eq!(selected.current().settings, next.current().settings);
        assert_eq!(
            image::open(output)?.into_rgba8().get_pixel(3, 2).0,
            [100, 10, 50, 255]
        );
        Ok(())
    })
}
