use image::Rgba;
use image::RgbaImage;
use std::path::Path;
use std::process::Command;
use teamy_cancellation::CancellationToken;
use teamy_mesh::asset::SourceImage;
use teamy_mesh::conditioning::Preparation;

fn run(source: &Path, destination: &Path, resolution: u32) -> Preparation {
    let command = Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
        .args(["--output-format", "json", "prepare", "--image"])
        .arg(source)
        .arg("--output")
        .arg(destination)
        .args(["--resolution", &resolution.to_string()])
        .output()
        .unwrap();
    assert!(command.status.success(), "{command:?}");
    facet_json::from_slice(&command.stdout).unwrap()
}
#[test]
fn positive_mask_off_center_and_padding_are_preserved() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("vessel.png");
    let output = temp.path().join("composite.png");
    let mut image = RgbaImage::from_pixel(12, 6, Rgba([222, 123, 5, 0]));
    for y in 1..5 {
        for x in 0..2 {
            image.put_pixel(x, y, Rgba([4, 126, 180, 255]));
        }
    }
    image.save(&input).unwrap();
    let result = run(&input, &output, 512);
    assert_eq!(result.crop, [-1, 0, 3, 4]);
    assert_eq!(result.resolution, 512);
    assert!(!result.inverted);
    let resized = image::open(output).unwrap().into_rgb8();
    assert_eq!(resized.dimensions(), (512, 512));
    assert_eq!(resized.get_pixel(0, 0).0, [0; 3]);
    assert!(resized.get_pixel(260, 300)[2] > 151);
}

#[test]
fn reversed_alpha_and_all_opaque_rejection() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("inverted.png");
    let mut image = RgbaImage::from_pixel(8, 8, Rgba([33, 75, 83, 255]));
    image.save(&file).unwrap();
    CancellationToken::new()
        .with_scope(|scope| -> eyre::Result<()> {
            let _ = SourceImage::open(&file, &scope).expect_err("opaque image");
            for y in 2..6 {
                for x in 2..6 {
                    image.put_pixel(x, y, Rgba([33, 75, 83, 0]));
                }
            }
            image.save(&file)?;
            let source = SourceImage::open(&file, &scope)?;
            let _ = source
                .prepare(768, &scope)
                .expect_err("unknown conditioning pass");
            let prepared = source.prepare(1024, &scope)?;
            assert!(prepared.report.inverted);
            assert_eq!(prepared.report.crop, [1, 1, 5, 5]);
            assert_eq!(prepared.pixels.dimensions(), (1024, 1024));
            Ok(())
        })
        .unwrap();
}
