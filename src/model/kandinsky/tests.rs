use super::Flow;
use super::coarse_positions;
use crate::file_io;
use eyre::Result;
use half::f16;
use teamy_cancellation::CancellationToken;

#[test]
fn farthest_points_match_ordered_greedy_search_including_ties() -> Result<()> {
    CancellationToken::new().with_scope(|scope| {
        let cells: Vec<_> = (0..512)
            .filter(|n| n % 7 != 1)
            .map(|n| [n / 64, n / 8 % 8, n % 8])
            .collect();
        let actual = super::farthest_indices(&cells, cells.len(), &scope)?;
        let mut best = vec![i32::MAX; cells.len()];
        let mut next = 0;
        for i in actual {
            assert_eq!(i, next);
            for (j, p) in cells.iter().enumerate() {
                let d = (0..3).map(|k| (cells[i][k] - p[k]).pow(2)).sum();
                best[j] = best[j].min(d);
            }
            let largest = best.iter().copied().max();
            next = best
                .iter()
                .position(|x| Some(*x) == largest)
                .ok_or_else(|| eyre::eyre!("empty distance list"))?;
        }
        let _ = super::farthest_indices(&[[0; 3]; 2], 1, &scope).expect_err("Reject invalid input");
        let _ = super::farthest_indices(&[[128; 3]], 1, &scope).expect_err("Reject invalid input");
        let _ = super::farthest_indices(&cells, 0, &scope).expect_err("Reject invalid input");
        Ok(())
    })
}

#[test]
fn coarse_grid_matches_reference_order() -> Result<()> {
    CancellationToken::new().with_scope(|scope| {
        let points = coarse_positions();
        assert_eq!(points.len(), 7471);
        let data: Vec<_> = points
            .into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            file_io::digest(&data, &scope)?,
            "6a14581e2bc37b7b54a9ae0a88b822e1edcf7e7e85218a1440be267f8d5536bf"
        );
        Ok(())
    })
}

#[test]
fn both_euler_paths_match_every_reference_step() -> Result<()> {
    CancellationToken::new().with_scope(|scope| {
        let positive = [0.125, -0.5, 2.5, 1.25].map(f16::from_f32);
        let negative = [-0.5, 2., 1., 0.].map(f16::from_f32);
        for (flow, schedule, states, guided) in [
            (
                Flow::Coarse,
                "acef7cee872f06e6f2a8f88c092e9d5b827ea91f33ed2f9c37636b61aa5b5643",
                "2fbaee7b79066bb5b427e460902e92c8c59d2a284579162d9e275a714e0483a1",
                38,
            ),
            (
                Flow::Detail,
                "0b8bf82a517ac3d9c2eef697ccddfd8ab5c8a18ea1136efc1ad94e9deb7f015b",
                "c72aed58fcd0ff662058d6e6454f0e76f21091733a7587ed28cb68fad4fbd667",
                23,
            ),
        ] {
            let sigmas = flow.sigmas();
            let bytes: Vec<_> = sigmas.iter().copied().flat_map(f32::to_le_bytes).collect();
            assert_eq!(
                file_io::digest(&bytes, &scope)?,
                schedule,
                "{flow:?} schedule"
            );
            assert_eq!(sigmas.iter().filter(|&&v| v >= 0.5).count(), guided);
            let mut state = [1., -0.75, 4., 0.125];
            let mut trajectory = Vec::new();
            for (i, sigma) in sigmas[..sigmas.len() - 1].iter().enumerate() {
                flow.advance(
                    i,
                    &mut state,
                    &positive,
                    (*sigma >= 0.5).then_some(&negative[..]),
                    &scope,
                )?;
                trajectory.extend(state.into_iter().flat_map(f32::to_le_bytes));
            }
            assert_eq!(
                file_io::digest(&trajectory, &scope)?,
                states,
                "{flow:?} trajectory"
            );
            let _ = flow
                .advance(0, &mut state, &positive, None, &scope)
                .expect_err("Missing guidance");
        }
        Ok(())
    })
}

#[test]
fn conditioning_matches_offline_reference_on_rgba_patterns() -> Result<()> {
    use super::Inputs;
    use crate::asset::SourceImage;
    use crate::json::Node;
    use facet_value::Value;
    use image::Rgba;
    use image::RgbaImage;
    let golden: Value = facet_json::from_str(include_str!(
        "../../../reference/kandinsky/probes/inputs.json"
    ))?;
    let mut failures = Vec::new();
    for (name, w, h, left, top) in [
        ("interior", 37, 23, 5, 4),
        ("edge", 95, 64, 0, 4),
        ("shrink", 1024, 1024, 2, 4),
        ("large", 1317, 869, 107, 20),
    ] {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Synthetic colors are defined modulo 256"
        )]
        let rgba = RgbaImage::from_fn(w, h, |x, y| {
            let a = if x >= left && x < w - 3 && y >= top && y < h - 2 {
                1 + (x + 7 * y) % 255
            } else {
                0
            };
            Rgba([(x * 23 + y * 17) as u8, x as u8, (3 * y) as u8, a as u8])
        });
        let source = SourceImage {
            rgba,
            bytes: vec![],
            digest: String::new(),
        };
        let input =
            CancellationToken::new().with_scope(|scope| Inputs::prepare(&source, &scope))?;
        let report = &input.report;
        let reference = golden.field("images")?.field(name)?;
        let got: Value = facet_json::from_str(&facet_json::to_string(report)?)?;
        for key in ["canvas_sha256", "half_sha256"] {
            if reference.field(key)?.string()? != got.field(key)?.string()? {
                failures.push(format!("{name} {key}"));
            }
        }
        for stage in ["coarse", "detail"] {
            let a = reference.field(stage)?;
            let b = got.field(stage)?;
            for key in ["size", "tokens"] {
                if a.index(key)? != b.index(key)? {
                    failures.push(format!("{name} {stage} {key} got {}", b.index(key)?));
                }
            }
            for key in ["luma_sha256", "positions_sha256"] {
                if a.field(key)?.string()? != b.field(key)?.string()? {
                    failures.push(format!("{name} {stage} {key}"));
                }
            }
        }
        assert_eq!(report.recentered, name != "edge");
    }
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}
